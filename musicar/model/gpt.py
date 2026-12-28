# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Parts from nanoGPT (MIT, Copyright (c) 2022 Andrej Karpathy), see THIRD_PARTY_LICENSES.md
# Transformer architecture inspired by nanoGPT (Karpathy, 2022)
# https://github.com/karpathy/nanoGPT
# Adapted for symbolic music generation


import math
from dataclasses import dataclass
from functools import partial

import torch.nn as nn
import torch
import torch.utils.checkpoint
from torch.nn import functional as F

from musicar.data.v1 import UNKNOWN as GRID_UNKNOWN, parse_grid, table_size as grid_table_size
from musicar.model.linear_attn import GatedDeltaNet, linear_layers
from musicar.training.memory import sac_context


class LayerNorm(nn.Module):
    def __init__(self, features, bias, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features)) if bias else None
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


class RMSNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(features))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, self.weight.shape, self.weight, self.eps)


def block_norm(config, features=None):
    """The norm used inside the transformer trunk (blocks, ln_f); the output heads keep LayerNorm."""
    features = features or config.n_embd
    return RMSNorm(features) if config.norm == 'rmsnorm' else LayerNorm(features, bias=config.bias)


def rope_tables(positions, head_size, base):
    """RoPE (Su et al. 2021): cos/sin of the angle pos * theta_i for the head_size/2 rotation pairs, (T, head_size)
    each (the angles repeated for both halves, matching apply_rope's rotate-half layout). fp32, cast by the caller."""
    inv_freq = base ** (-torch.arange(0, head_size, 2, dtype=torch.float32, device=positions.device) / head_size)
    angles = positions.float()[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate pair i = (x[..., i], x[..., i + hs/2]) by its angle. q·k of two rotated vectors then depends only on the
    distance of their positions. x: (B, nh, T, hs), cos/sin: (T, hs)."""
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos.to(x.dtype) + rotated * sin.to(x.dtype)


def rope_pair_table(cos, sin):
    """rope_pair's factors for one position: [cos, -sin | sin] twice (for q and k), (T, 4 * hs)."""
    s1, s2 = sin.chunk(2, dim=-1)
    return torch.cat([cos, -s1, s2, cos, -s1, s2], dim=-1)


def rope_pair(q, k, table):
    """apply_rope on q and k (same shape) at once, bit for bit the same result, in 3 GPU kernels instead of 14: in the
    one-note step a kernel's launch costs more than its work. x cos + rotated sin with rotated = [-x2, x1] is the sum
    of the halves of [x, x2, x1] * [cos, -sin, sin]."""
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    z = torch.cat([q, q2, q1, k, k2, k1], dim=-1) * table.to(q.dtype)
    z = z.unflatten(-1, (2, 2, q.size(-1)))
    return (z[..., 0, :] + z[..., 1, :]).unbind(-2)


# torch.bmm(..., out_dtype=torch.float32): bf16 / fp16 inputs, float32 output (CUDA only; checked by schema, no CUDA call)
BMM_FP32_OUT = 'dtype' in torch.ops.aten.bmm.overloads()


def one_query_attention(q, k, v, mask):
    """Attention of the one-note step (one query row per head) as two batched matmuls instead of SDPA: q k^T with
    float32 scores, masked softmax in float32, then p v. SDPA's memory-efficient kernel with a mask over the whole
    cache is latency-bound here (few thread blocks per row: 3.7-4.4 ms of a 7.8 ms trunk step on an RTX 5060, no
    faster on an RTX 5090); the matmuls read the cache at bandwidth. Error vs exact attention on real inputs 1.9e-3
    (SDPA 1.7e-3; bf16 scores would give 7.5e-3). q: (B, nh, 1, hs), k / v: (B, nh, S, hs), mask: broadcastable to
    (B, nh, 1, S), bool with at least one slot True, or the same as float32 (0 = attend, -inf = not: KVCache.bias),
    which scales and masks the scores in one GPU kernel instead of three, with the same bits. Returns (B, nh, 1, hs)
    in v's dtype."""
    B, H, _, D = q.shape
    q2, k2 = q.to(k.dtype).reshape(B * H, 1, D), k.reshape(B * H, -1, D).transpose(1, 2)
    if q.is_cuda and BMM_FP32_OUT and k.dtype in (torch.bfloat16, torch.float16):
        s = torch.bmm(q2, k2, out_dtype=torch.float32)
    else:  # CPU / float32: the same math on float32 copies
        s = torch.bmm(q2.float(), k2.float())
    s = s.view(B, H, 1, -1)
    if mask.dtype == torch.bool:
        s = (s * D ** -0.5).masked_fill(~mask, float('-inf'))
    else:
        s = torch.add(mask, s, alpha=D ** -0.5)
    return torch.matmul(torch.softmax(s, dim=-1).to(v.dtype), v)


class SlotLoRA(nn.Module):
    """Low-rank weights of the caption slots' own (plan R0 arm C1, the CogVLM idea): x -> b(a(x)), added to a trunk
    linear layer's output at the slot positions only. b starts at zero, so the model starts as the one without."""

    def __init__(self, n_in, n_out, rank):
        super().__init__()
        self.a = nn.Parameter(torch.randn(rank, n_in) / n_in ** 0.5)
        self.b = nn.Parameter(torch.zeros(n_out, rank))

    def forward(self, x):
        return (x @ self.a.to(x.dtype).t()) @ self.b.to(x.dtype).t()


def slot_delta(lora, x, out, n):
    """out + lora(x) on the first n positions (the caption slots of a prefix forward), out unchanged for n = 0."""
    if lora is None or not n or x.size(1) < n:
        return out
    return out + F.pad(lora(x[:, :n]), (0, 0, 0, x.size(1) - n))


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_kv_head = config.kv_heads
        self.head_size = config.n_embd // config.n_head
        # query, key, value projections for all heads, but in a batch; GQA (n_kv_head < n_head): n_kv_head key / value
        # heads, each shared by n_head // n_kv_head consecutive query heads
        self.c_attn = nn.Linear(config.n_embd, config.n_embd + 2 * self.n_kv_head * self.head_size, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # QK-norm: RMSNorm over each head's q and k (before RoPE), keeps attention logits bounded at high LR
        self.q_norm = RMSNorm(config.n_embd // config.n_head) if config.qk_norm else None
        self.k_norm = RMSNorm(config.n_embd // config.n_head) if config.qk_norm else None
        self.kv_bits = 0  # > 0: keys / values rounded as an int8 KV cache would hold them (musicar.model.quant)
        self.teacher = None  # GQA conversion stage 1 (musicar.model.gqa): [frozen full attention] (not a submodule)
        self.transfer_loss = None
        # the caption slots' own low-rank q / k / v and output weights (MusicConfig.slot_lora)
        r = getattr(config, 'slot_lora', 0)
        self.lora_qkv = SlotLoRA(config.n_embd, self.c_attn.out_features, r) if r else None
        self.lora_proj = SlotLoRA(config.n_embd, config.n_embd, r) if r else None

    def forward(self, x, cache=None, layer=0, rope=None, n_slots=0):
        """n_slots: the first n_slots positions are caption slots that take the slot LoRA (a prefix forward).
        cache (inference only): a KVCache with preallocated k/v buffers. x is either a prefill from position 0
        (T > 1, causal) or one new position at cache.pos that attends to positions <= cache.pos (T == 1).
        Shapes never change, so the one-position step can be captured in a CUDA graph.
        rope: (cos, sin) tables of x's positions (pos_emb='rope'), in a one-note step also their rope_pair_table; keys
        are cached already rotated."""
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        hs, nkv = self.head_size, self.n_kv_head
        q, k, v = slot_delta(self.lora_qkv, x, self.c_attn(x), n_slots).split([self.n_embd, nkv * hs, nkv * hs],
                                                                                 dim=2)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2) # (B, nh, T, hs)
        k = k.view(B, T, nkv, hs).transpose(1, 2)         # (B, n_kv_head, T, hs)
        v = v.view(B, T, nkv, hs).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None and len(rope) == 3 and nkv == self.n_head:
            q, k = rope_pair(q, k, rope[2])
        elif rope is not None:
            q, k = apply_rope(q, *rope[:2]), apply_rope(k, *rope[:2])
        if self.kv_bits:
            from musicar.model.quant import quantize_symmetric
            k, v = quantize_symmetric(k, self.kv_bits), quantize_symmetric(v, self.kv_bits)
        causal, mask, step = True, None, False
        if cache is not None and cache.chunk_start is not None:
            # a chunk appended at slots s..s+T-1 (inserted section vectors): attends to everything before + causal
            s = cache.chunk_start
            ck, cv = cache.k[layer], cache.v[layer]
            ck[:, :, s:s + T] = k
            cv[:, :, s:s + T] = v
            k, v, causal = ck[:, :, :s + T], cv[:, :, :s + T], False
            mask = (torch.arange(s + T, device=x.device)[None, :] <= s + torch.arange(T, device=x.device)[:, None])
        elif cache is not None:
            ck, cv = cache.k[layer], cache.v[layer]
            if T > 1:
                ck[:, :, :T] = k
                cv[:, :, :T] = v
            else:
                ck.index_copy_(2, cache.pos, k.to(ck.dtype))  # under autocast QK-norm returns fp32
                cv.index_copy_(2, cache.pos, v.to(cv.dtype))
                k, v, causal, mask, step = ck, cv, False, cache.mask, True  # attend to every filled position

        # causal self-attention (fused SDPA kernels: flash / cuDNN / memory-efficient)
        if step and nkv == self.n_head and q.is_cuda and BMM_FP32_OUT:
            y = one_query_attention(q, k, v, cache.bias)  # the one-note step on a GPU: matmuls, not SDPA (see there)
        elif T == 1 and nkv != self.n_head:
            # GQA one-note step: each group's query heads attend as query rows of their KV head, so the cache is read
            # once (with a mask, SDPA's enable_gqa path expands K / V to n_head heads: 107M at B = 64, 4 KV heads,
            # 4.7k -> 10.6k notes/s on the laptop)
            y = F.scaled_dot_product_attention(q.reshape(B, nkv, self.n_head // nkv, hs), k, v, attn_mask=mask,
                                               dropout_p=self.dropout if self.training else 0,
                                               is_causal=False).reshape(B, self.n_head, 1, hs)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0,
                                               is_causal=causal, enable_gqa=nkv != self.n_head)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(slot_delta(self.lora_proj, y, self.c_proj(y), n_slots))
        if self.teacher is not None:  # stage 1: learn the teacher's output, pass the teacher's on (training only)
            self.transfer_loss = None
            if self.training and cache is None:
                with torch.no_grad():
                    y_t = self.teacher[0](x, None, layer, rope)
                self.transfer_loss = (y.float() - y_t.float()).pow(2).mean() / y_t.float().pow(2).mean().clamp(min=1e-8)
                return y_t
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class SwiGLU(nn.Module):
    """Gated MLP (Shazeer 2020): c_proj(silu(c_gate x) * c_fc x). Hidden 8/3 * n_embd (rounded up to 64) keeps the
    parameter count of the 4x GELU MLP."""

    def __init__(self, config):
        super().__init__()
        H = (8 * config.n_embd // 3 + 63) // 64 * 64
        self.c_fc = nn.Linear(config.n_embd, H, bias=config.bias)
        self.c_gate = nn.Linear(config.n_embd, H, bias=config.bias)
        self.c_proj = nn.Linear(H, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
        r = getattr(config, 'slot_lora', 0)  # the caption slots' own low-rank weights (MusicConfig.slot_lora)
        self.lora_fc = SlotLoRA(config.n_embd, H, r) if r else None
        self.lora_gate = SlotLoRA(config.n_embd, H, r) if r else None
        self.lora_proj = SlotLoRA(H, config.n_embd, r) if r else None

    def forward(self, x, n_slots=0):
        if self.lora_fc is None or not n_slots:
            return self.dropout(self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x)))
        s = n_slots
        h = F.silu(slot_delta(self.lora_gate, x, self.c_gate(x), s)) * slot_delta(self.lora_fc, x, self.c_fc(x), s)
        return self.dropout(slot_delta(self.lora_proj, h, self.c_proj(h), s))


class Block(nn.Module):

    def __init__(self, config, layer=0):
        super().__init__()
        self.ln_1 = block_norm(config)
        if layer in linear_layers(config.linear_attn, config.n_layer):
            self.attn = GatedDeltaNet(config)
        else:
            self.attn = CausalSelfAttention(config)
        self.ln_2 = block_norm(config)
        self.mlp = SwiGLU(config) if config.mlp == 'swiglu' else MLP(config)

    def forward(self, x, cache=None, layer=0, rope=None, n_slots=0):
        """n_slots > 0 (models with slot_lora, a prefix forward): the first n_slots positions take the slot LoRA."""
        if not n_slots:
            x = x + self.attn(self.ln_1(x), cache, layer, rope)
            return x + self.mlp(self.ln_2(x))
        x = x + self.attn(self.ln_1(x), cache, layer, rope, n_slots)
        return x + self.mlp(self.ln_2(x), n_slots)


@dataclass
class MusicConfig:
    block_size: int = 512

    pitch_size: int = 128
    velocity_size: int = 32
    duration_size: int = 512
    delta_time_size: int = 512

    n_layer: int = 6
    n_head: int = 8
    # grouped-query attention: key / value heads per attention layer, each shared by n_head // n_kv_head query heads
    # (0 = n_head, plain multi-head). A finetune from more KV heads mean-pools each group's K / V projections
    # (Ainslie et al. 2023, musicar.model.checkpoint.load_expanded)
    n_kv_head: int = 0
    n_embd: int = 256   # must be divisible by 4 (embeddings) and n_head
    dropout: float = 0.2
    bias: bool = False
    label_smoothing: float = 0.1
    # cascade heads (CascadeHeads): h after ln_f has ~unit scale, 0.02 made the conditioning invisible
    cond_emb_init_std: float = 0.5
    # conditioning: a learned style embedding (genre / artist, index 0 = none) added at every position; 0 = off.
    # pitch_size 130 = special tokens: pitch 128 = BOS (start of piece), 129 = EOS (end of piece)
    n_styles: int = 0
    # window conditioning (architecture.md B2), both added at every position like the style, zero-init, dropped in
    # training (cond_dropout) so 'none' stays usable: cond_inst = the set of instruments in the window (multi-hot over
    # n_programs, via a linear map), n_density = notes-per-second levels of the window (0 = off; 16 = 15 + 'none')
    cond_inst: bool = False
    n_density: int = 0
    # per-file attribute tables (pilot A4, 2026-12-20): one vector of n_tab numbers per file, the concatenation of its
    # tables (e.g. genre probabilities, key probabilities, a one-hot quality level; the loader's `tables`), times a
    # zero-init matrix, added at every position. A zero block = that attribute is unknown. 0 = off
    n_tab: int = 0
    # token format v1 (plan B1, musicar/data/v1.py): per-note grid columns as inputs, comma-separated in input order
    # (e.g. 'beat,bar,tempo,meter,pedal'), each from its own zero-init table (values + specials of the locked
    # vocabulary) added at its note's position; 'unknown' where a file has no credible grid. '' = off
    grid: str = ''
    # the 16 caption slots' own low-rank weights (plan R0 arm C1, the CogVLM idea): rank of a LoRA on every block's
    # q / k / v, attention output and MLP (SwiGLU) weights, used only at the caption-slot positions of a prefix forward
    # (the slots' keys / values are cached with it); b starts at zero = the model without it. 0 = off
    slot_lora: int = 0
    # gated transformer layers over the caption's token states inside the T2 adapter (TextPrefix), before its queries
    # read them (plan R0 arm C3b: more trainable depth on top of the text encoder); gates start at 0. 0 = off
    text_prefix_layers: int = 0
    # length control (roadmap item 11): the seconds from each note's onset to the end of its piece, as a log-scaled
    # level per position (musicar.data.loader.remain_level: 0 = none, 1 = at the end, then log steps up to ~20 min),
    # added at that position from a zero-init table; 0 = off. Generation feeds the requested length minus the time so far
    n_remain: int = 0
    # with n_remain: the share of the piece played at each note's onset (elapsed / length; musicar.data.loader.
    # progress_level: 0 = none, then equal steps, the last one also past the end) from a second zero-init table; the
    # length input is then (B, T, 2) levels (remain, progress). 0 = off
    n_progress: int = 0
    # multi-instrument: a 5th note attribute, the instrument (GM program 0-127, DRUM_PROGRAM = drums); 0 = off.
    # Added to the input embedding (zero init, like the style table) and predicted by a cascade head after dt.
    n_programs: int = 0
    # output heads (heads A/B, todo 657cfb1c): 'cascade' = residual heads, each reading the values chosen before;
    # 'independent' = the same residual heads without the chain (each reads the trunk state alone); 'linear' = one
    # linear layer per attribute on the trunk state (rejected.IndependentHeads, the 2026-09-28 baseline)
    heads: str = 'cascade'
    # positions: 'learned' = absolute table wpe (block_size rows, added to the input; old checkpoints), 'rope' = rotary
    # embedding of q/k in every attention layer (relative, no parameters, so block_size can change after training)
    pos_emb: str = 'learned'
    rope_base: float = 10000.0
    # trunk block variants (architecture.md A2-A4); the defaults are the original nanoGPT block
    norm: str = 'layernorm'     # 'layernorm' | 'rmsnorm' (blocks and ln_f)
    mlp: str = 'gelu'           # 'gelu' (4x) | 'swiglu' (8/3x, same params)
    qk_norm: bool = False
    # text control (context/archive/text_control.md, T1): a frozen text encoder's caption vector (text_dim wide, 0 =
    # off) -> Linear (zero init) -> added at every position like the style; the zero vector = no caption
    text_dim: int = 0
    # the text encoder's name (musicar.text.encoder.TextEncoder): '' = LaBSE, what every checkpoint before 2026-12 used
    text_encoder: str = ''
    # text_center: captions enter centered on the stored mean caption vector (buffer text_mean, set from training
    # captions) and rescaled to norm sqrt(text_dim), so text_proj sees what tells captions apart, not 'a caption is
    # present' (P1: 39% of LaBSE caption energy sat in the common direction); the zero vector stays 'no caption'
    text_center: bool = False
    # T2 'prefix' (text_control.md): text_prefix > 0 = the caption's token states (B, L, text_dim; zero rows =
    # padding, all zero = no caption) -> TextPrefix -> text_prefix vectors in front of the notes (no loss on them),
    # instead of the T1 vector
    text_prefix: int = 0
    # with text_prefix: prefix position 0 is a learned caption-independent sink vector (init from a BOS note's
    # embedding, the base's position 0), the caption takes the other text_prefix - 1 slots (attention-sink A/B)
    text_sink: bool = False
    # with text_prefix: the prefix sits after the window's first token instead of in front of it, so that token keeps
    # position 0, where the base's attention sink lives (the 450M moved its sink from the prefix back onto the first
    # note and stopped attending to the prefix, 2026-10-25); the first note's prediction then never sees the caption.
    # Not with section captions (their layout puts the prefix in front)
    text_prefix_after: bool = False
    # section captions (text_control.md "Where the caption acts"): a caption per section_len notes of the piece, from
    # that section's own notes (0 = off; needs text_prefix). The caption of section k arrives section_lead notes
    # before the section starts (0 = with its first note, section_len = a whole section ahead). Its token states ->
    # a second TextPrefix -> section_slots vectors, used per section_mode: 'prefix' = inserted into the sequence where
    # the caption arrives (no loss on them), 'xattn' = every section_xattn_every-th block is followed by a gated
    # cross-attention from each position to the vectors of its latest section caption
    section_len: int = 0
    section_lead: int = 0
    section_slots: int = 4
    section_mode: str = 'prefix'
    section_xattn_every: int = 2
    # section_repeat > 0: the caption of a section arrives again every section_repeat notes inside it (the same
    # vectors, inserted again in 'prefix' mode), so it is never far back in the context; 0 = once per section
    section_repeat: int = 0
    # linear attention (musicar/model/linear_attn.py): blocks whose attention is a Gated DeltaNet ('' = none,
    # 'hybrid4' = every layer but each 4th and the last, as Qwen3-Next's 3 : 1, or comma-separated block indices)
    linear_attn: str = ''

    @property
    def kv_heads(self):
        """Key / value heads per attention layer (n_kv_head, 0 = n_head)."""
        kv = self.n_kv_head or self.n_head
        assert self.n_head % kv == 0, f'n_head {self.n_head} is not a multiple of n_kv_head {kv}'
        return kv


# order in which attributes of the next note are decided by CascadeHeads
CASCADE_ORDER = ('delta_time', 'pitch', 'duration', 'velocity')
# with n_programs: the instrument is chosen right after the onset, so pitch/duration/velocity are conditioned on it
CASCADE_ORDER_PROGRAMS = ('delta_time', 'program', 'pitch', 'duration', 'velocity')
# order of the attribute streams everywhere else (inputs, targets, datasets)
STREAM_ORDER = ('pitch', 'velocity', 'duration', 'delta_time')


class ResidualHead(nn.Module):
    """out(LN(z + MLP(LN(z)))): a direct linear path from z (like independent linear heads) plus a small MLP
    that can mix in the conditioning non-linearly. c_proj gets the small residual init in GPT.__init__."""

    def __init__(self, C, vocab, bias):
        super().__init__()
        self.ln = LayerNorm(C, bias=bias)
        self.c_fc = nn.Linear(C, C, bias=bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(C, C, bias=bias)
        self.ln_out = LayerNorm(C, bias=bias)
        self.out = nn.Linear(C, vocab, bias=False)

    def forward(self, z):
        z = z + self.c_proj(self.gelu(self.c_fc(self.ln(z))))
        return self.out(self.ln_out(z))


class CascadeHeads(nn.Module):
    """
    Factorizes P(next note | context) with the chain rule instead of 4 independent heads:
        P(dt|h) * P(pitch|h,dt) * P(dur|h,dt,pitch) * P(vel|h,dt,pitch,dur)
    Each head is a ResidualHead over h plus the embeddings of the attributes already decided.
    Training uses the true values (teacher forcing), generation feeds back the sampled ones.
    """

    def __init__(self, config):
        super().__init__()
        sizes = dict(pitch=config.pitch_size, velocity=config.velocity_size,
                     duration=config.duration_size, delta_time=config.delta_time_size, program=config.n_programs)
        C = config.n_embd
        self.order = CASCADE_ORDER_PROGRAMS if config.n_programs else CASCADE_ORDER
        # the last attribute is never used as a condition, so it needs no embedding
        self.cond_emb = nn.ModuleDict({} if config.heads == 'independent' else {
            name: nn.Embedding(sizes[name], C) for name in self.order[:-1]
        })
        self.heads = nn.ModuleDict({name: ResidualHead(C, sizes[name], config.bias) for name in self.order})

    def forward(self, h, targets):
        # h: (B, T, C), targets: dict name -> (B, T), -1 = ignore
        logits = {}
        cond = h
        for name in self.order:
            logits[name] = self.heads[name](cond)
            if name in self.cond_emb:
                cond = cond + self.cond_emb[name](targets[name].clamp(min=0))
        return logits

    def sample(self, h, sample_fn):
        # h: (B, 1, C) -> dict name -> (B, 1); sample_fn(logits, head_name)
        out = {}
        cond = h
        for name in self.order:
            out[name] = sample_fn(self.heads[name](cond), name)
            if name in self.cond_emb:
                cond = cond + self.cond_emb[name](out[name])
        return out


class MusicEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % 4 == 0
        emb_each = config.n_embd // 4

        self.pitch = nn.Embedding(config.pitch_size, emb_each)
        self.velocity = nn.Embedding(config.velocity_size, emb_each)
        self.duration = nn.Embedding(config.duration_size, emb_each)
        self.delta_time = nn.Embedding(config.delta_time_size, emb_each)


        self.proj = nn.Linear(config.n_embd, config.n_embd)

    def forward(self, pitch, velocity, duration, delta_time):
        pitch_embedding = self.pitch(pitch)
        velocity_embedding = self.velocity(velocity)
        duration_embedding = self.duration(duration)
        delta_time_embedding = self.delta_time(delta_time)

        x = torch.cat([pitch_embedding, velocity_embedding, duration_embedding, delta_time_embedding], dim=-1)

        assert x.size(-1) == self.proj.in_features, \
            f"x last dim = {x.size(-1)}, proj expects {self.proj.in_features}"

        x = self.proj(x)
        return x


class TextPrefix(nn.Module):
    """T2: caption token states (B, L, D) -> (B, K, n_embd). K learned queries attend once over the tokens (padding
    = zero rows, masked), then a 2-layer MLP; the output passes a small-init gate (per channel, 0.01). Captions without
    tokens (all zero) get K learned null vectors instead (init like an embedding), the 'no caption' of dropout and
    guidance. Neither starts at exactly zero: all-zero prefix rows gave NaN gradients in the trunk (2026-10-18)."""

    def __init__(self, text_dim, n_embd, k, n_head=12, hidden=2048, sink=False, n_layers=0):
        super().__init__()
        # n_layers: gated transformer layers over the token states first (x + gate * (layer(x) - x), gate 0 = off)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(text_dim, n_head, 4 * text_dim, dropout=0.0,
                                                                activation='gelu', batch_first=True, norm_first=True)
                                     for _ in range(n_layers)])
        self.layer_gates = nn.Parameter(torch.zeros(n_layers)) if n_layers else None
        # sink: the first of the k vectors is a learned constant (the same with and without a caption), a place for the
        # trunk's attention sink in front of the caption vectors
        self.sink = nn.Parameter(torch.randn(1, n_embd) * 0.02) if sink else None
        k = k - 1 if sink else k
        self.queries = nn.Parameter(torch.randn(k, text_dim) * 0.02)
        self.kv_norm = nn.LayerNorm(text_dim)
        self.attn = nn.MultiheadAttention(text_dim, n_head, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, n_embd))
        self.gate = nn.Parameter(torch.zeros(n_embd))
        self.null = nn.Parameter(torch.zeros(k, n_embd))

    def forward(self, states):
        b = states.size(0)
        tok = states.abs().sum(-1) > 0                      # (B, L) real tokens
        has = tok.any(1)                                    # (B,) rows with a caption
        tok = tok | ~has[:, None]                           # caption-less rows attend to padding (output discarded)
        q = self.queries.to(states.dtype).expand(b, -1, -1)
        for layer, g in zip(self.layers, self.layer_gates if self.layers else ()):
            states = states + g.to(states.dtype) * (layer(states, src_key_padding_mask=~tok) - states)
        kv = self.kv_norm(states)
        z, _ = self.attn(q, kv, kv, key_padding_mask=~tok, need_weights=False)
        p = self.mlp(z + q) * self.gate
        out = torch.where(has[:, None, None], p, self.null.to(p.dtype).expand(b, -1, -1))
        if self.sink is not None:
            out = torch.cat([self.sink.to(out.dtype).expand(b, -1, -1), out], 1)
        return out


class SectionCrossAttention(nn.Module):
    """Section arm 'xattn': x + tanh(gate) * proj(attention from x to the section vectors), gate init 0 (starts as the
    model without it, like Flamingo's gated cross-attention). mem: (B, M, C); mask: (B, 1, N, M) bool, True = may
    attend, or None (every position sees all of mem: the one-note step)."""

    def __init__(self, config):
        super().__init__()
        C = config.n_embd
        self.n_head = config.n_head
        self.ln = block_norm(config)
        self.ln_mem = block_norm(config)
        self.q = nn.Linear(C, C, bias=config.bias)
        self.kv = nn.Linear(C, 2 * C, bias=config.bias)
        self.proj = nn.Linear(C, C, bias=config.bias)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, mem, mask=None):
        B, N, C = x.shape
        hs = C // self.n_head
        q = self.q(self.ln(x)).view(B, N, self.n_head, hs).transpose(1, 2)
        k, v = self.kv(self.ln_mem(mem.to(x.dtype))).split(C, dim=2)
        k = k.view(B, -1, self.n_head, hs).transpose(1, 2)
        v = v.view(B, -1, self.n_head, hs).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return x + torch.tanh(self.gate).to(x.dtype) * self.proj(y.transpose(1, 2).reshape(B, N, C))


def section_layout(pos, t, k_pre, slots):
    """Where notes and section vectors go when the vectors are inserted into the sequence (section_mode 'prefix').
    pos: (B, E) note index (in the window) each section caption comes before, ascending; pos > t = unused slot (its
    vectors go after everything and are never read). Every window has a caption at 0 (the one in force).
    Returns (dest (B, k_pre + t + E * slots): sequence index of [prefix, notes, section vectors], read (B, t): the
    sequence index whose output predicts note i + 1, i.e. the slot just before note i + 1 (the last vector of a
    caption that comes before it, else note i itself))."""
    B, E = pos.shape
    i = torch.arange(t + 1, device=pos.device)
    before = (pos[:, None, :] <= i[None, :, None]).sum(-1)               # (B, t + 1) captions before note i
    note_dest = k_pre + i + slots * before                              # note t = the one after the window
    ev_dest = k_pre + pos.clamp(max=t) + slots * torch.arange(E, device=pos.device)  # (B, E) first vector
    ev_dest = (ev_dest[:, :, None] + torch.arange(slots, device=pos.device)).flatten(1)
    pre = torch.arange(k_pre, device=pos.device).expand(B, -1)
    return torch.cat([pre, note_dest[:, :t], ev_dest], 1), note_dest[:, 1:] - 1


def section_query_index(pos, n_query, k_pre):
    """Section arm 'xattn': for each sequence position (k_pre prefix slots, then notes), the index of its latest
    section caption: note i predicts note i + 1, so it reads the last caption with pos <= i + 1; prefix slots read
    the caption in force at the window start. (B, n_query)."""
    i = torch.arange(n_query - k_pre, device=pos.device)
    idx = (pos[:, None, :] <= (i + 1)[None, :, None]).sum(-1) - 1
    return torch.cat([torch.zeros(pos.size(0), k_pre, dtype=idx.dtype, device=pos.device), idx], 1)


class KVCache:
    """Preallocated keys/values for all layers (inference). pos = position of the next single-note step (a device
    tensor, so a captured CUDA graph reads it at replay time); mask = which cache slots that step may attend to, bias =
    the same as float32 to add to the scores (0 / -inf)."""

    def __init__(self, n_layer, batch, n_head, block_size, head_size, device, dtype):
        shape = (n_layer, batch, n_head, block_size, head_size)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)
        self.slots = torch.arange(block_size, device=device)
        self.mask = torch.zeros(1, 1, 1, block_size, dtype=torch.bool, device=device)
        self.bias = torch.zeros(1, 1, 1, block_size, dtype=torch.float32, device=device)
        self.chunk_start = None  # set by GPT.encode_chunk: append a chunk at this slot
        self.lin = {}            # layer -> state of a linear attention layer (musicar.model.linear_attn.GatedDeltaNet)


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.pitch_size is not None
        assert config.velocity_size is not None
        assert config.duration_size is not None
        assert config.delta_time_size is not None
        assert config.block_size is not None

        self.config = config
        # activation checkpointing (training only, not saved): the first act_ckpt blocks (-1 = all) keep only their
        # input and recompute their forward during backward (~1.33x compute, activations of those blocks ~gone).
        # act_ckpt_save: selective checkpointing, the checkpointed blocks keep the outputs of these op groups
        # (musicar.training.memory.SAC_OPS: 'attn' = attention output, ~16 MB per block at 4 x 2048 x 1024; 'attn,mm' = also the matmuls)
        self.act_ckpt = 0
        self.act_ckpt_save = ''
        # pad_multiple (training only, not saved): the trunk's sequence is padded at the end to a multiple of this
        # (fp8 matmuls need rows x positions divisible by 16, e.g. one counterfactual row of 1,124 positions); causal
        # attention keeps the padding out of every real position, and it is cut off before the output
        self.pad_multiple = 0

        assert config.pos_emb in ('learned', 'rope'), config.pos_emb
        assert config.kv_heads == config.n_head or not config.linear_attn, 'GQA with linear attention layers: not supported'
        self.transformer = nn.ModuleDict(dict(
            music_embeddings = MusicEmbeddings(config),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
            ln_f = block_norm(config),
        ))
        if config.pos_emb == 'learned':
            self.transformer['wpe'] = nn.Embedding(config.block_size, config.n_embd)
        if config.n_styles:
            self.transformer['style'] = nn.Embedding(config.n_styles, config.n_embd)
        if config.cond_inst:
            assert config.n_programs, 'cond_inst needs n_programs'
            self.transformer['cond_inst'] = nn.Linear(config.n_programs, config.n_embd, bias=False)
        if config.n_density:
            self.transformer['cond_density'] = nn.Embedding(config.n_density, config.n_embd)
        if config.n_tab:
            self.transformer['cond_tab'] = nn.Linear(config.n_tab, config.n_embd, bias=False)
        if config.n_remain:
            self.transformer['cond_remain'] = nn.Embedding(config.n_remain, config.n_embd)
        if config.n_progress:
            assert config.n_remain, 'n_progress needs n_remain (one length input)'
            self.transformer['cond_progress'] = nn.Embedding(config.n_progress, config.n_embd)
        if config.n_programs:
            self.transformer['program'] = nn.Embedding(config.n_programs, config.n_embd)
        self.grid_columns = parse_grid(config.grid)
        for c in self.grid_columns:
            self.transformer[f'grid_{c}'] = nn.Embedding(grid_table_size(c), config.n_embd)
        # the 'unknown' value of each grid column, on the model's device: building it per step would copy from the CPU,
        # which CUDA-graph capture (generation) refuses; not saved with the weights
        self.register_buffer('grid_unknown', torch.tensor([GRID_UNKNOWN[c] for c in self.grid_columns], dtype=torch.long),
                             persistent=False)
        if config.text_prefix:
            assert config.text_dim and not config.text_center, 'text_prefix needs text_dim (and replaces T1)'
            assert config.pos_emb == 'rope', 'text_prefix shifts the notes by K positions: RoPE only'
            # the adapters attend over the text encoder's width: the trunk's head count if it divides it (12 at 107M),
            # else the largest one below that does (450M: 18 heads, LaBSE 768 -> 16); weight shapes don't depend on it
            text_heads = max(h for h in range(1, config.n_head + 1) if config.text_dim % h == 0)
            assert not config.text_sink or config.text_prefix >= 2, 'text_sink needs a caption slot after the sink'
            assert not config.slot_lora or (config.mlp == 'swiglu' and not config.linear_attn
                                            and not config.text_prefix_after), \
                'slot_lora: SwiGLU blocks, no linear attention, the prefix in front'
            assert not (config.text_prefix_after and config.section_len), 'section captions need the prefix in front'
            self.transformer['text_prefix'] = TextPrefix(config.text_dim, config.n_embd, config.text_prefix,
                                                         n_head=text_heads, sink=config.text_sink,
                                                         n_layers=config.text_prefix_layers)
            if config.section_len:
                assert config.section_mode in ('prefix', 'xattn'), config.section_mode
                assert 0 <= config.section_lead <= config.section_len
                self.transformer['section_prefix'] = TextPrefix(config.text_dim, config.n_embd,
                                                                config.section_slots, n_head=text_heads)
                if config.section_mode == 'xattn':
                    self.transformer['section_xattn'] = nn.ModuleDict({
                        str(i): SectionCrossAttention(config) for i in range(config.n_layer)
                        if (i + 1) % config.section_xattn_every == 0})
        elif config.text_dim:
            assert not config.section_len, 'section captions need text_prefix'
            self.transformer['text_proj'] = nn.Linear(config.text_dim, config.n_embd, bias=False)
            if config.text_center:
                self.register_buffer('text_mean', torch.zeros(config.text_dim))

        if config.heads == 'linear':
            from musicar.model.rejected import IndependentHeads
            self.cascade = IndependentHeads(config)
        else:
            assert config.heads in ('cascade', 'independent'), config.heads
            self.cascade = CascadeHeads(config)

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))
        for emb in self.cascade.cond_emb.values():
            torch.nn.init.normal_(emb.weight, mean=0.0, std=config.cond_emb_init_std)
        if config.n_styles:
            # zero = no effect at the start of a fine-tune: the model begins exactly where the pretrained one was
            torch.nn.init.zeros_(self.transformer['style'].weight)
        if config.n_programs:
            # zero: a piano model grown to programs starts with exactly its old input embedding
            torch.nn.init.zeros_(self.transformer['program'].weight)
        for name in ('cond_inst', 'cond_density', 'cond_tab', 'cond_remain', 'cond_progress', 'text_proj') + tuple(
                f'grid_{c}' for c in self.grid_columns):
            if name in self.transformer:
                torch.nn.init.zeros_(self.transformer[name].weight)  # starts as the unconditioned model
        if config.text_prefix:  # _init_weights re-drew its Linears; small gate, embedding-like null prefix
            torch.nn.init.constant_(self.transformer['text_prefix'].gate, 0.01)
            torch.nn.init.normal_(self.transformer['text_prefix'].null, std=0.02)
        if config.section_len:
            torch.nn.init.constant_(self.transformer['section_prefix'].gate, 0.01)
            torch.nn.init.normal_(self.transformer['section_prefix'].null, std=0.02)
            for xa in self.transformer['section_xattn'].values() if config.section_mode == 'xattn' else ():
                torch.nn.init.zeros_(xa.gate)
        for m in self.linear_attn_layers():  # _init_weights re-drew their conv / gates
            m.reset_parameters()

    def linear_attn_layers(self):
        return [b.attn for b in self.transformer.h if isinstance(b.attn, GatedDeltaNet)]

    def attach_attn_teachers(self, teacher_state=None):
        """Stage 1 of an attention conversion: each converted layer keeps a frozen copy of the attention layer it
        starts from and learns that layer's output; forward's loss is then their summed relative MSE instead of the CE.
        Linear-attention layers (linear_attn.py) copy their own c_attn / c_proj; GQA layers (fewer key / value heads
        than query heads, musicar.model.gqa) get the checkpoint's full-attention weights from teacher_state
        ({layer: (c_attn, c_proj) state dicts}, gqa.teacher_weights). Returns the parameter-name prefixes that should
        train."""
        from musicar.model.gqa import gqa_layers, teacher_attention
        prefixes = []
        cfg = self.config
        gqa = gqa_layers(self)
        for i, block in enumerate(self.transformer.h):
            if i in gqa:
                assert teacher_state and i in teacher_state, \
                    f"GQA layer {i}: the teacher needs the checkpoint's full-attention weights (a finetune that lowers " \
                    "n_kv_head; a resume has only the converted ones)"
                block.attn.teacher = [teacher_attention(cfg, *teacher_state[i], block.attn.c_attn.weight.device)]
                prefixes.append(f'transformer.h.{i}.attn.')
            elif isinstance(block.attn, GatedDeltaNet):
                attn = CausalSelfAttention(cfg).to(block.attn.c_attn.weight.device)
                attn.c_attn.load_state_dict(block.attn.c_attn.state_dict())
                attn.c_proj.load_state_dict(block.attn.c_proj.state_dict())
                if cfg.qk_norm:
                    raise NotImplementedError('attention transfer from a QK-norm model: copy q_norm / k_norm too')
                block.attn.attach_teacher(attn.eval())
                prefixes.append(f'transformer.h.{i}.attn.')
        return prefixes

    def detach_attn_teachers(self):
        for block in self.transformer.h:
            block.attn.teacher, block.attn.transfer_loss = None, None

    @property
    def head_names(self):
        """The attributes the model predicts, in STREAM_ORDER (+ 'program'): the order of `targets` in forward()."""
        return STREAM_ORDER + (('program',) if self.config.n_programs else ())

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding and 'wpe' in self.transformer:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def encode(self, pitch, velocity, duration, delta_time, style=None, program=None, cache=None, cond=None,
               text=None, step=None, sections=None, remain=None, tab=None, grid=None):
        """The trunk: notes -> hidden states after ln_f, (B, T, C).
        tab (n_tab models): (B, n_tab) attribute vector of each row's file, or (B, T, n_tab) per position; None or
        zeros = every attribute unknown.
        grid (MusicConfig.grid models): (B, T, len(grid columns)) v1 column ids of each input note; None = 'unknown'.
        cache=None: plain forward. With a KVCache: T > 1 = prefill from position 0, T == 1 = one step at cache.pos.
        text: (B, text_dim) caption vectors for models with text_dim (zeros / None = no caption); text_prefix models:
        (B, L, text_dim) token states (None = no caption), whose prefix goes in front of the notes (positions 0..K-1,
        the notes from K; only the notes' states are returned) in every call but a one-note step.
        step: whether a T == 1 call with a cache is a one-note step (default) or a prefill (text_prefix models).
        cond (cond_inst / n_density models): (instrument multi-hot (B, n_programs), density level (B,)); None = the
        trained 'none' (empty set, density level 0), as window_conditions gives a dropped window.
        remain (n_remain models): (B, T) remain_level of each input note (0 = none; None = none everywhere, the
        trained 'none' row, not nothing); n_progress models: (B, T, 2) = (remain_level, progress_level).
        sections (section_len models): (vectors (B, E, section_slots, C) from section_vectors, pos (B, E)): the
        window's section captions and the note index each one comes before (ascending, pos[:, 0] = 0, pos > T =
        unused); None = every caption is the null one. 'prefix': the vectors are inserted into the sequence (a cache
        prefill stores them too), and the returned state of note i is read from the slot just before note i + 1;
        'xattn': position i cross-attends to its latest caption. In a one-note step 'xattn' takes (vectors
        (B, 1, section_slots, C), None) = the caption of the note being predicted; 'prefix' ignores it (generation
        appends the vectors with encode_chunk)."""
        device = pitch.device
        b, t = pitch.size()
        assert t <= self.config.block_size
        step = cache is not None and t == 1 if step is None else step
        k_pre = 0 if step else self.config.text_prefix
        if step:
            seq_pos = cache.pos
            cache.mask.copy_((cache.slots <= cache.pos).view(1, 1, 1, -1))
            cache.bias.fill_(float('-inf')).masked_fill_(cache.mask, 0.0)
        else:
            seq_pos = torch.arange(0, t, dtype=torch.long, device=device)
        x = self.transformer.music_embeddings(pitch, velocity, duration, delta_time)
        rope = None
        if self.config.pos_emb == 'rope':
            rope = rope_tables(seq_pos, self.config.n_embd // self.config.n_head, self.config.rope_base)
            if step:  # converted once here, not in every layer
                rope = (*rope, rope_pair_table(*rope).to(self.transformer.music_embeddings.proj.weight.dtype))
        else:
            x = x + self.transformer.wpe(seq_pos)
        if self.config.n_programs:
            # program: (B, T) instrument of each input note; models with programs need it (piano stores send 0)
            x = x + self.transformer['program'](program)
        if style is not None and self.config.n_styles:
            x = x + self.transformer['style'](style).unsqueeze(1)  # style: (B,) -> added at every position
        if cond is not None:  # (instrument multi-hot (B, n_programs), density level (B,)) -> every position
            inst, density = cond
            if self.config.cond_inst:
                x = x + self.transformer['cond_inst'](inst.to(x.dtype)).unsqueeze(1)
            if self.config.n_density:
                x = x + self.transformer['cond_density'](density).unsqueeze(1)
        elif self.config.n_density:  # None = 'none' as trained: the empty instrument set adds 0, density level 0 its row
            x = x + self.transformer['cond_density'](torch.zeros(b, dtype=torch.long, device=device)).unsqueeze(1)
        if self.grid_columns:
            if grid is None:
                grid = self.grid_unknown.expand(b, t, -1)
            for j, c in enumerate(self.grid_columns):
                x = x + self.transformer[f'grid_{c}'](grid[..., j])
        if tab is not None and self.config.n_tab:  # no bias: a zero vector (unknown) adds nothing
            v = self.transformer['cond_tab'](tab.to(x.dtype))
            x = x + (v.unsqueeze(1) if v.dim() == 2 else v)
        if self.config.n_remain:
            if remain is None:
                remain = torch.zeros(b, t, dtype=torch.long, device=device)
            if self.config.n_progress:
                if remain.dim() == 2:  # remain levels only: progress 'none'
                    remain = torch.stack([remain, torch.zeros_like(remain)], -1)
                x = x + self.transformer['cond_remain'](remain[..., 0]) + self.transformer['cond_progress'](remain[..., 1])
            else:
                x = x + self.transformer['cond_remain'](remain)
        if text is not None and self.config.text_dim and not self.config.text_prefix:
            if self.config.text_center:
                has = text.abs().sum(-1, keepdim=True) > 0
                centered = F.normalize(text.float() - self.text_mean.float(), dim=-1) * math.sqrt(text.size(-1))
                text = torch.where(has, centered, torch.zeros_like(centered))
            x = x + self.transformer['text_proj'](text.to(x.dtype)).unsqueeze(1)
        hs = self.config.n_embd // self.config.n_head
        S = self.config.section_len
        if S and sections is None and not (step and self.config.section_mode == 'prefix'):
            null = self.section_vectors(torch.zeros(b, 1, 1, self.config.text_dim, device=device)).to(x.dtype)
            sections = (null, None if step else torch.zeros(b, 1, dtype=torch.long, device=device))
        read = mem = mask = None
        if k_pre:
            if text is None:
                text = torch.zeros(b, 1, self.config.text_dim, device=device)
            pre = self.transformer['text_prefix'](text.to(x.dtype)).to(x.dtype)
            if self.config.text_prefix_after:  # [first token, prefix, the other notes]: position 0 stays a note
                x = torch.cat([x[:, :1], pre, x[:, 1:]], dim=1)
            else:
                x = torch.cat([pre, x], dim=1)
            n_seq = k_pre + t
            if S and self.config.section_mode == 'prefix':
                vecs, pos = sections
                dest, read = section_layout(pos, t, k_pre, self.config.section_slots)
                src = torch.cat([x, vecs.to(x.dtype).flatten(1, 2)], 1)
                x = torch.zeros_like(src).scatter(1, dest[..., None].expand_as(src), src)
                n_seq = src.size(1)
            rope = rope_tables(torch.arange(n_seq, device=device), hs, self.config.rope_base)
        if S and self.config.section_mode == 'xattn':
            vecs, pos = sections
            mem = vecs.to(x.dtype).flatten(1, 2)                                 # (B, E * slots, C)
            if pos is not None:
                q_ev = section_query_index(pos, x.size(1), k_pre)                # (B, N)
                k_ev = torch.arange(mem.size(1), device=device) // self.config.section_slots
                mask = (q_ev[:, :, None] == k_ev[None, None, :])[:, None]       # (B, 1, N, E * slots)
        x = self.transformer.drop(x)
        n_real = x.size(1)
        pad = (-n_real) % self.pad_multiple if self.pad_multiple and cache is None and mem is None else 0
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
            if rope is not None:
                rope = rope_tables(torch.arange(n_real + pad, device=device), hs, self.config.rope_base)
        # the caption slots' own low-rank weights (slot_lora) act on the prefix positions of a prefix forward
        n_slots = k_pre if self.config.slot_lora and k_pre and not self.config.text_prefix_after else 0
        n_ckpt = len(self.transformer.h) if self.act_ckpt < 0 else self.act_ckpt
        ckpt_kw = dict(context_fn=partial(sac_context, self.act_ckpt_save)) if self.act_ckpt_save else {}
        for i, block in enumerate(self.transformer.h):
            if i < n_ckpt and self.training and cache is None and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(block, x, None, i, rope, n_slots, use_reentrant=False,
                                                      respect_saved_tensors_hooks=True, **ckpt_kw)
            else:
                x = block(x, cache, i, rope, n_slots)
            if mem is not None and str(i) in self.transformer['section_xattn']:
                x = self.transformer['section_xattn'][str(i)](x, mem, mask)
        if pad:
            x = x[:, :n_real]
        if read is not None:
            return self.transformer.ln_f(x.gather(1, read[..., None].expand(-1, -1, x.size(-1))))
        if k_pre and self.config.text_prefix_after:
            x = torch.cat([x[:, :1], x[:, k_pre + 1:]], dim=1)  # the notes' states, in order
        elif k_pre:
            x = x[:, k_pre:]
        return self.transformer.ln_f(x)

    @staticmethod
    def opening_mask(pitch, n, section_pos=None):
        """(B, T) bool: the positions less than n notes after the window's last BOS (pitch BOS_PITCH), and, with
        section_pos (B, E) = the note index each section caption comes before (> T = unused), less than n notes after
        a section caption event: the notes a caption explains most."""
        from musicar.data.loader import BOS_PITCH
        pos = torch.arange(pitch.size(1), device=pitch.device)
        bos = torch.where(pitch == BOS_PITCH, pos, -1).cummax(1).values      # (B, T) index of the last BOS
        opening = (bos >= 0) & (pos - bos < n)
        if section_pos is not None:
            d = pos[None, None, :] - section_pos[:, :, None]                  # (B, E, T) notes since each event
            opening = opening | ((d >= 0) & (d < n)).any(1)
        return opening

    def section_vectors(self, states):
        """Section caption token states (..., L, text_dim) -> (..., section_slots, n_embd); all-zero = the null
        caption."""
        lead = states.shape[:-2]
        prefix = self.transformer['section_prefix']
        out = prefix(states.reshape(-1, *states.shape[-2:]).to(prefix.queries.dtype))
        return out.view(*lead, *out.shape[1:])

    def encode_chunk(self, vectors, cache, start):
        """Section arm 'prefix' in generation: append the section vectors (B, section_slots, C) to the KV cache at
        slots start.. (RoPE positions = slots) and return the hidden state after the last one, (B, 1, C): what
        predicts the next note."""
        cache.chunk_start = start
        try:
            x = vectors.to(cache.k.dtype)
            rope = rope_tables(torch.arange(start, start + x.size(1), device=x.device),
                               self.config.n_embd // self.config.n_head, self.config.rope_base)
            for i, block in enumerate(self.transformer.h):
                x = block(x, cache, i, rope)
        finally:
            cache.chunk_start = None
        return self.transformer.ln_f(x[:, -1:])

    @torch.no_grad()
    def init_text_sink(self):
        """text_sink: the sink vector = the input embedding of a BOS note (pitch BOS_PITCH, the rest 0, instrument 0),
        what the base model saw at position 0 of every piece start."""
        from musicar.data.loader import BOS_PITCH
        dev = self.transformer['text_prefix'].sink.device
        z = torch.zeros(1, 1, dtype=torch.long, device=dev)
        x = self.transformer.music_embeddings(z + BOS_PITCH, z, z, z)
        if self.config.n_programs:
            x = x + self.transformer['program'](z)
        self.transformer['text_prefix'].sink.copy_(x[0].to(self.transformer['text_prefix'].sink.dtype))

    def add_section_cls(self):
        """Training-only section recognition head (forward cf): does a section's notes match its caption? A
        linear map of the mean hidden state over the section's first notes; its keys start with 'aux_' (load_model
        drops them)."""
        self.aux_section_cls = nn.Linear(self.config.n_embd, 1)

    def forward(self, pitch, velocity, duration, delta_time, style=None, program=None, targets=None, cond=None,
                text=None, sections=None, late_from=0, cf=None, remain=None, early_notes=0, open_weight=1.0,
                open_notes=0, tab=None, grid=None):
        """
        Returns (parts, loss). loss = sum of the per-head CEs with label smoothing (what we optimize),
        parts = dict name -> CE without label smoothing (detached, for honest logging / comparing runs).
        targets: one (B, T) tensor per head in head_names order, -1 = ignore.
        style: (B,) style ids when the model has n_styles (0 = none).
        program: (B, T) instrument per input note when the model has n_programs; targets then has a 5th entry, the
        next note's program (see head_names). Duration targets of drum notes are expected as -1 (masked).
        cond: (instrument multi-hot (B, n_programs), density level (B,)) for models with cond_inst / n_density.
        remain: (B, T) seconds-to-the-end levels for models with n_remain (see encode).
        text: (B, text_dim) caption vectors for models with text_dim.
        sections: (token states (B, E, L, text_dim), pos (B, E)) of the window's section captions (see encode).
        late_from > 0: parts also has 'late_<head>' = the CE over positions >= late_from only (validation).
        early_notes > 0: parts also has 'early_sum_<head>' / 'early_n_<head>' = the CE summed over, and the count of,
          the positions less than early_notes notes after the window's last BOS (validation: where captions act;
          a sum and a count, since many windows have none - summed_ce divides the totals).
        open_weight != 1 (training): the loss is the weighted mean over the targets, the opening notes (the first
          open_notes after a BOS, and after each section caption event of `sections`) weighing open_weight, the rest
          1 (opening_mask); parts stay the plain CE. The notes a caption explains are a small share of a long window,
          and the 450M only learned to read captions when that share was large (2026-10-25).
        cf (training, sections): counterfactual loss with the previous section caption, a dict of
          rows (R,) batch rows to compare (a fixed number, so the compiled shapes stay put), states (R, E, L,
          text_dim) their section captions with the changed section's replaced by the one before it, start (R,)
          window index of the changed section's first note (-1 = row not used), notes, eta, weight, cls_weight.
          Loss += weight * mean over used rows of max(0, eta - (NLL_prev - NLL_true)), NLL = per-note CE summed over
          the heads, averaged over the section's first `notes` notes; with cls_weight > 0 and add_section_cls() also
          cls_weight * BCE of aux_section_cls on the mean hidden state of those notes (true caption 1, previous 0).
          parts: cf_margin (mean NLL_prev - NLL_true), cf_hinge, cf_used, cls_bce, cls_acc.
        """
        if sections is not None:
            sections = (self.section_vectors(sections[0]), sections[1])
        x = self.encode(pitch, velocity, duration, delta_time, style=style, program=program, cond=cond, text=text,
                        sections=sections, remain=remain, tab=tab, grid=grid)
        assert len(targets) == len(self.head_names), f"{len(targets)} targets for heads {self.head_names}"
        tgt = dict(zip(self.head_names, targets))
        logits = self.cascade(x, tgt)
        ls = self.config.label_smoothing
        loss = 0.0
        parts = {}
        early = None
        if early_notes:
            early = self.opening_mask(pitch, early_notes)
        w = None
        if open_weight != 1.0 and open_notes:
            opening = self.opening_mask(pitch, open_notes, sections[1] if sections is not None else None)
            w = torch.where(opening, float(open_weight), 1.0).reshape(-1)
        for name in self.head_names:
            lg = logits[name].view(-1, logits[name].size(-1))
            t = tgt[name].reshape(-1)
            # mean over the unmasked targets, 0 (not NaN = 0/0) when there are none, e.g. the duration head
            # of a drums-only window; no data-dependent branch, so no sync / graph break under compile
            n_valid = (t != -1).sum().clamp(min=1)
            if w is None:
                loss = loss + F.cross_entropy(lg, t, ignore_index=-1, label_smoothing=ls, reduction='sum') / n_valid
            else:  # weighted mean: ignored targets give CE 0 and weight 0
                ce = F.cross_entropy(lg, t, ignore_index=-1, label_smoothing=ls, reduction='none')
                wv = w.to(ce.dtype) * (t != -1).to(ce.dtype)
                loss = loss + (ce * wv).sum() / wv.sum().clamp(min=1)
            with torch.no_grad():
                parts[name] = F.cross_entropy(lg.float(), t, ignore_index=-1, reduction='sum') / n_valid
                if late_from:
                    lt = tgt[name][:, late_from:]
                    parts[f'late_{name}'] = F.cross_entropy(
                        logits[name][:, late_from:].reshape(-1, lg.size(-1)).float(), lt.reshape(-1),
                        ignore_index=-1, reduction='sum') / (lt != -1).sum().clamp(min=1)
                if early is not None:
                    et = torch.where(early, tgt[name], -1).reshape(-1)
                    parts[f'early_sum_{name}'] = F.cross_entropy(lg.float(), et, ignore_index=-1, reduction='sum')
                    parts[f'early_n_{name}'] = (et != -1).sum().float()
        transfer = [b.attn.transfer_loss for b in self.transformer.h if getattr(b.attn, 'transfer_loss', None) is not None]
        if transfer:  # stage 1 of an attention conversion: only the layers' match to their attention
            loss = sum(transfer)
            parts['transfer'] = loss.detach()
        if cf is not None:
            loss = loss + self._counterfactual(cf, x, logits, tgt, parts, pitch, velocity, duration, delta_time,
                                               style, program, cond, text, sections, remain)
        return parts, loss

    def _counterfactual(self, cf, x, logits, tgt, parts, pitch, velocity, duration, delta_time, style, program,
                        cond, text, sections, remain=None):
        """The cf part of forward (see there); returns the loss term."""
        r = cf['rows']
        sub = lambda t: None if t is None else t[r]  # noqa: E731
        cond_r = None if cond is None else tuple(sub(c) for c in cond)
        x_cf = self.encode(pitch[r], velocity[r], duration[r], delta_time[r], style=sub(style), program=sub(program),
                           cond=cond_r, text=sub(text), sections=(self.section_vectors(cf['states']), sections[1][r]),
                           remain=sub(remain))
        tgt_r = {n: t[r] for n, t in tgt.items()}
        logits_cf = self.cascade(x_cf, tgt_r)

        def nll(lg):  # (R, T) per-note CE summed over the heads (masked targets 0)
            return sum(F.cross_entropy(lg[n].float().transpose(1, 2), tgt_r[n], ignore_index=-1, reduction='none')
                       for n in self.head_names)

        nll_true = nll({n: v[r] for n, v in logits.items()})
        T = x.size(1)
        i = torch.arange(T, device=x.device)[None]
        lo = cf['start'][:, None] - 1  # output position i predicts note i + 1
        mask = (cf['start'][:, None] >= 0) & (i >= lo) & (i < lo + cf['notes']) & (tgt_r['pitch'] != -1)
        n_mask = mask.sum(1)
        used = n_mask > 0
        n_used = used.sum().clamp(min=1)
        margin = ((nll(logits_cf) - nll_true) * mask).sum(1) / n_mask.clamp(min=1)
        hinge = (F.relu(cf['eta'] - margin) * used).sum() / n_used
        parts['cf_margin'] = ((margin * used).sum() / n_used).detach()
        parts['cf_hinge'] = hinge.detach()
        parts['cf_used'] = used.float().mean().detach()
        term = cf['weight'] * hinge
        if cf.get('cls_weight') and hasattr(self, 'aux_section_cls'):
            w = mask[..., None].to(x.dtype)
            pooled = torch.cat([(x[r] * w).sum(1), (x_cf * w).sum(1)]) / n_mask.clamp(min=1).repeat(2)[:, None]
            logit = self.aux_section_cls(pooled).squeeze(-1).float()
            label = torch.cat([torch.ones_like(margin), torch.zeros_like(margin)])
            keep = used.repeat(2).float()
            bce = (F.binary_cross_entropy_with_logits(logit, label, reduction='none') * keep).sum() / (2 * n_used)
            parts['cls_bce'] = bce.detach()
            parts['cls_acc'] = (((logit > 0).float() == label).float() * keep).sum().detach() / (2 * n_used)
            term = term + cf['cls_weight'] * bce
        return term

    def crop_block_size(self, block_size):
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        if 'wpe' in self.transformer:
            self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
