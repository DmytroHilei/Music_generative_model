# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Text encoder for text control (context/text/text_control.md): captions / prompts -> one vector each (T1) or
token states (T2 prefix). LaBSE (frozen) is the default and what every checkpoint before 2026-12 was trained with;
MusicConfig.text_encoder names the encoder of newer ones, and checkpoints whose top encoder layers were trained carry
those layers as 'text_encoder_state' (train.py text_train_layers)."""

import os
from pathlib import Path

import torch

LABSE = 'sentence-transformers/LaBSE'
TEXT_DIM = 768  # LaBSE's width (older code paths; text_dim_of gives any encoder's)

# CLaMP 3, C2 checkpoint (symbolic music + text; arXiv 2502.10362): its text tower is XLM-R base trained
# contrastively against MIDI / ABC. Only the text tower is used, extracted once from the full checkpoint.
CLAMP3 = 'clamp3'
CLAMP3_REPO = 'sander-wood/clamp3'
CLAMP3_FILE = ('weights_clamp3_c2_h_size_768_t_model_FacebookAI_xlm-roberta-base_t_length_128_a_size_768_a_layers_12_'
               'a_length_128_s_size_768_s_layers_12_p_size_64_p_length_512.pth')
CLAMP3_BASE = 'FacebookAI/xlm-roberta-base'
CACHE = Path(os.environ.get('MUSICAR_CACHE', Path.home() / '.cache' / 'musicar'))


def encoder_name(config):
    """The text encoder of a model config (checkpoints that predate the field: LaBSE)."""
    return getattr(config, 'text_encoder', '') or LABSE


def text_dim_of(name):
    """Width of the token states / vectors of encoder `name`, from its config only (no weights)."""
    if name == CLAMP3:
        return 768
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(name)
    return getattr(cfg, 'hidden_size', None) or cfg.d_model


def _clamp3_text_state():
    """CLaMP 3 C2's text tower as an XLM-R state dict, extracted once to CACHE (the full checkpoint is 2.5 GB:
    text, symbolic and audio towers + optimizer state). Looks for the checkpoint in checkpoints/baselines/clamp3
    (the head-to-head's copy) or MUSICAR_CLAMP3_PTH, else downloads it from the Hub."""
    out = CACHE / 'clamp3_c2_text.pt'
    if not out.exists():
        src = os.environ.get('MUSICAR_CLAMP3_PTH') or str(Path('checkpoints/baselines/clamp3') / CLAMP3_FILE)
        if not Path(src).exists():
            from huggingface_hub import hf_hub_download
            src = hf_hub_download(CLAMP3_REPO, CLAMP3_FILE)
        ck = torch.load(src, map_location='cpu', weights_only=False, mmap=True)
        sd = ck['model'] if 'model' in ck else ck
        text = {k[len('text_model.'):]: v.clone() for k, v in sd.items() if k.startswith('text_model.')}
        assert text, f'{src}: no text_model weights'
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(text, str(out) + '.tmp')
        os.replace(str(out) + '.tmp', out)
    return torch.load(out, map_location='cpu', weights_only=True)


def _layers(model):
    """The encoder's stack of transformer layers (BERT / XLM-R: encoder.layer, Qwen / Llama: layers, T5: block)."""
    for path in ('encoder.layer', 'layers', 'block', 'encoder.block'):
        m = model
        try:
            for part in path.split('.'):
                m = getattr(m, part)
        except AttributeError:
            continue
        if isinstance(m, torch.nn.ModuleList):
            return m
    raise ValueError(f'no layer stack found in {type(model).__name__}')


def caption_mean(encoder, dataset, n=4096, seed=0):
    """Mean caption vector of n training windows of `dataset` (a NoteWindowDataset with captions; empty captions
    skipped), the center of MusicConfig.text_center."""
    import random
    rng = random.Random(seed)
    caps = []
    while len(caps) < n:
        cap = dataset[rng.randrange(len(dataset))][0][-1]
        if cap:
            caps.append(cap)
    vecs = torch.cat([encoder.encode(caps[i:i + 256]) for i in range(0, n, 256)])
    return vecs.mean(0)


class TextEncoder:
    """A pretrained text encoder: list of strings -> (B, dim) unit vectors (T1) or (B, L, dim) token states (T2).

    name: LaBSE (default; vector = the BERT pooler output, i.e. sentence-transformers' CLS + Dense + tanh), 'clamp3'
    (CLaMP 3 C2's XLM-R text tower; vector = mean over tokens, as CLaMP pools), or any Hugging Face encoder / embedding
    model (e.g. Qwen/Qwen3-Embedding-0.6B: decoder states, right-padded; vector = the last token, as it pools; T5:
    the encoder only; others: mean). An empty string -> zero vector / all-zero states = 'no caption' (what caption
    dropout trains). Weights in `dtype` on `device`; the output is float32 on `out_device` (default `device`).

    train_layers > 0: the top train_layers layers (+ a final norm after them, if the model has one) stay trainable,
    with float32 weights and bf16 autocast on CUDA; encode() then builds a graph when grad mode is on (training) and
    runs without one otherwise. Their weights travel in checkpoints as trained_state() / load_trained()."""

    def __init__(self, name=LABSE, device='cpu', dtype=torch.float32, max_length=128, out_device=None,
                 train_layers=0, base_state=None):
        from transformers import AutoModel, AutoTokenizer
        self.name = name or LABSE
        self.train_layers = int(train_layers)
        dtype = torch.float32 if self.train_layers else dtype
        if self.name == CLAMP3:
            from transformers import AutoConfig
            self.tokenizer = AutoTokenizer.from_pretrained(CLAMP3_BASE)
            model = AutoModel.from_config(AutoConfig.from_pretrained(CLAMP3_BASE))
            base = base_state if base_state is not None else _clamp3_text_state()  # a bundled tower: no download
            missing, unexpected = model.load_state_dict(base, strict=False)
            assert not unexpected and all(k.startswith('pooler.') for k in missing), (missing, unexpected)
            self.pool = 'mean'
        else:
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(self.name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.name)
            if cfg.is_encoder_decoder:  # T5-style: the encoder alone
                from transformers import T5EncoderModel
                model = T5EncoderModel.from_pretrained(self.name, dtype=dtype)
                self.pool = 'mean'
            else:
                model = AutoModel.from_pretrained(self.name, dtype=dtype)
                self.pool = 'pooler' if self.name == LABSE else 'last' if 'qwen' in self.name.lower() else 'mean'
            self.tokenizer.padding_side = 'right'  # zero rows after the tokens, like every T2 model was trained with
        self.model = model.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.device = torch.device(device)
        self.out_device = torch.device(out_device) if out_device is not None else self.device
        self.max_length = max_length
        cfg = self.model.config
        self.dim = getattr(cfg, 'hidden_size', None) or cfg.d_model
        self.trainable = []  # (name, parameter) of the trained layers
        if self.train_layers:
            layers = _layers(self.model)
            assert self.train_layers <= len(layers), f'{self.name} has {len(layers)} layers'
            for p in layers[len(layers) - self.train_layers:].parameters():
                p.requires_grad_(True)
            for norm in ('norm', 'final_layer_norm', 'encoder.final_layer_norm'):  # Qwen / T5: a norm after the stack
                m = self.model
                for part in norm.split('.'):
                    m = getattr(m, part, None)
                if isinstance(m, torch.nn.Module):
                    m.requires_grad_(True)
            self.trainable = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]

    # ---------------------------------------------------------------- trained layers
    def parameters(self):
        return [p for _, p in self.trainable]

    def trained_state(self, dtype=None):
        """The trained layers' weights (CPU; `dtype`, default their own float32), {} for a frozen encoder."""
        return {n: p.detach().to('cpu', dtype or p.dtype).clone() for n, p in self.trainable}

    def load_trained(self, state):
        """Load trained_state() of a checkpoint (any dtype; cast to the encoder's)."""
        if not state:
            return
        params = dict(self.model.named_parameters())
        unknown = sorted(set(state) - set(params))
        assert not unknown, f'text_encoder_state names unknown to {self.name}: {unknown[:4]}'
        with torch.no_grad():
            for n, v in state.items():
                params[n].copy_(v.to(params[n].dtype))

    # ---------------------------------------------------------------- encoding
    def _context(self):
        """Grad only for a trainable encoder in grad mode; bf16 autocast for float32 weights on CUDA."""
        grad = bool(self.trainable) and torch.is_grad_enabled()
        auto = torch.autocast('cuda', dtype=torch.bfloat16) \
            if self.device.type == 'cuda' and next(self.model.parameters()).dtype == torch.float32 else None
        return grad, auto

    def _run(self, texts, max_length):
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                               return_tensors='pt').to(self.device)
        grad, auto = self._context()
        with torch.set_grad_enabled(grad):
            if auto is not None:
                with auto:
                    out = self.model(**batch)
            else:
                out = self.model(**batch)
        return out, batch['attention_mask']

    def encode(self, texts, tokens=False, max_length=None):
        """tokens=True (T2 prefix models): (B, max_length, dim) last-layer token states, padded to max_length with
        zero rows (fixed shape for torch.compile); '' -> all zero = no caption. max_length: tokens kept per text
        (default: the encoder's; section captions are short). tokens=False: (B, dim) unit vectors."""
        texts = list(texts)
        if tokens:
            return self._tokens(texts, max_length or self.max_length)
        out = torch.zeros(len(texts), self.dim, device=self.device)
        idx = [i for i, t in enumerate(texts) if t]
        if idx:
            res, mask = self._run([texts[i] for i in idx], self.max_length)
            if self.pool == 'pooler':
                vec = res.pooler_output.float()
            elif self.pool == 'last':
                last = mask.sum(1) - 1  # right padding: the last real token
                vec = res.last_hidden_state.float()[torch.arange(len(idx), device=self.device), last]
            else:
                m = mask[..., None].float()
                vec = (res.last_hidden_state.float() * m).sum(1) / m.sum(1)
            out = out.index_put((torch.tensor(idx, device=self.device),), torch.nn.functional.normalize(vec, dim=-1))
        return out.to(self.out_device)

    def _tokens(self, texts, max_length):
        out = torch.zeros(len(texts), max_length, self.dim, device=self.device)
        idx = [i for i, t in enumerate(texts) if t]
        if idx:
            # padded to the longest text only (masked positions change nothing), then zero rows up to max_length
            res, mask = self._run([texts[i] for i in idx], max_length)
            states = res.last_hidden_state.float() * mask[..., None].float()
            states = torch.nn.functional.pad(states, (0, 0, 0, max_length - states.shape[1]))
            out = out.index_put((torch.tensor(idx, device=self.device),), states)  # out of place: keeps the graph
        return out.to(self.out_device)


_ENCODERS = {}


def bundled_state(name, state):
    """`state` when it holds a whole CLaMP 3 text tower (a release that bundles it in text_encoder.safetensors,
    tools/checkpoints/export_hub.py --bundle-encoder), so the 2.5 GB C2 checkpoint is not downloaded; else None."""
    return state if name == CLAMP3 and state and 'embeddings.word_embeddings.weight' in state else None


def get_encoder(name=LABSE, device='cpu', dtype=torch.float32, state=None):
    """A frozen encoder for inference, loaded once per (name, device, dtype, trained layers) and process; `state` =
    a checkpoint's text_encoder_state (trained top layers), or None."""
    key = (name or LABSE, str(device), dtype, None if not state else
           tuple((k, float(v.float().sum()), tuple(v.shape)) for k, v in sorted(state.items())))
    if key not in _ENCODERS:
        enc = TextEncoder(name or LABSE, device=device, dtype=dtype, base_state=bundled_state(name, state))
        enc.load_trained(state)
        _ENCODERS[key] = enc
    return _ENCODERS[key]


def model_encoder(model, device, dtype=torch.float32):
    """The encoder a loaded model was trained with: MusicConfig.text_encoder (LaBSE before the field) with the
    checkpoint's trained layers (load_model keeps them as model.text_encoder_state)."""
    return get_encoder(encoder_name(model.config), device, dtype, getattr(model, 'text_encoder_state', None))


def release_encoders():
    """Drop the cached encoders (an eval that moves on to the next checkpoint frees the GPU)."""
    _ENCODERS.clear()
