# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Text control checks (CPU, tiny models, synthetic stores): python tests/text/test_text.py  (or pytest tests/)."""

import json
import random
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from musicar.text.captions import StoreCaptions, instrument_name  # noqa: E402
from musicar.model.checkpoint import load_expanded, merge_model_args  # noqa: E402
from musicar.data.loader import NoteWindowDataset, collate_windows  # noqa: E402
from musicar.model.gpt import GPT, MusicConfig  # noqa: E402
from musicar.training.optim import build_optimizer, freeze_params  # noqa: E402
from musicar.generation.sampling import generate  # noqa: E402

TINY = dict(n_layer=2, n_head=2, n_embd=32, block_size=64, dropout=0.0, pitch_size=130, n_programs=129,
            pos_emb='rope')


def tiny(**kw):
    torch.manual_seed(0)
    return GPT(MusicConfig(**{**TINY, **kw})).eval()


def batch(B=3, T=16):
    g = torch.Generator().manual_seed(1)
    streams = [torch.randint(0, n, (B, T), generator=g) for n in (128, 32, 512, 512)]
    program = torch.randint(0, 129, (B, T), generator=g)
    targets = [torch.randint(0, n, (B, T), generator=g) for n in (130, 32, 512, 512, 129)]
    return streams, program, targets


def test_zero_init_is_function_preserving():
    old = tiny()
    new = tiny(text_dim=8)
    grown = load_expanded(new, old.state_dict())
    assert grown == ['transformer.text_proj.weight'], grown
    streams, program, targets = batch()
    text = torch.randn(3, 8)
    with torch.no_grad():
        _, l_old = old(*streams, program=program, targets=targets)
        _, l_new = new(*streams, program=program, targets=targets, text=text)
    assert torch.allclose(l_old, l_new), (l_old, l_new)


def test_text_changes_output_once_trained():
    m = tiny(text_dim=8)
    torch.nn.init.normal_(m.transformer['text_proj'].weight)
    streams, program, _ = batch()
    with torch.no_grad():
        h0 = m.encode(*streams, program=program, text=torch.zeros(3, 8))
        h1 = m.encode(*streams, program=program, text=torch.randn(3, 8))
        hn = m.encode(*streams, program=program)
    assert torch.allclose(h0, hn) and not torch.allclose(h0, h1)


def test_text_center():
    old = tiny()
    m = tiny(text_dim=8, text_center=True)
    grown = load_expanded(m, old.state_dict())
    assert sorted(grown) == ['text_mean', 'transformer.text_proj.weight'], grown
    m.text_mean.copy_(torch.full((8,), 0.3))
    torch.nn.init.normal_(m.transformer['text_proj'].weight)
    streams, program, _ = batch()
    t = torch.randn(3, 8)
    with torch.no_grad():
        hn = m.encode(*streams, program=program)
        h0 = m.encode(*streams, program=program, text=torch.zeros(3, 8))
        h1 = m.encode(*streams, program=program, text=t)
        h2 = m.encode(*streams, program=program, text=2 * (t - 0.3) + 0.3)  # same direction from the mean
    assert torch.allclose(h0, hn), 'the zero vector must stay no caption'
    assert not torch.allclose(h0, h1) and torch.allclose(h1, h2, atol=1e-5)


def prefix_model():
    m = tiny(text_dim=8, text_prefix=4)
    torch.nn.init.normal_(m.transformer['text_prefix'].gate)
    torch.nn.init.normal_(m.transformer['text_prefix'].null)
    return m


def test_text_prefix_forward():
    m = prefix_model()
    assert 'text_proj' not in m.transformer
    streams, program, targets = batch()
    states = torch.randn(3, 5, 8)
    states[0, 3:] = 0  # padding
    states[2] = 0      # no caption
    with torch.no_grad():
        h = m.encode(*streams, program=program, text=states)
        hn = m.encode(*streams, program=program)
        h_null = m.encode(*streams, program=program, text=torch.zeros(3, 5, 8))
        h_pad = m.encode(*streams, program=program, text=torch.cat([states, torch.zeros(3, 2, 8)], 1))
    assert h.shape == (3, 16, 32)
    assert torch.allclose(h[2], hn[2], atol=1e-5) and torch.allclose(hn, h_null, atol=1e-5), 'zero = null prefix'
    assert not torch.allclose(h[0], hn[0])
    assert torch.allclose(h, h_pad, atol=1e-5), 'padding rows must not matter'
    parts, loss = m(*streams, program=program, targets=targets, text=states)
    loss.backward()
    assert m.transformer['text_prefix'].queries.grad.abs().sum() > 0


def test_text_prefix_head_count():
    """A trunk head count that does not divide the text width (450M: 18 heads, LaBSE 768) still builds; the adapters
    use the largest head count <= the trunk's that does."""
    m = tiny(n_head=6, n_embd=48, pos_emb='rope', text_dim=8, text_prefix=2, section_len=16)
    assert m.transformer['text_prefix'].attn.num_heads == 4
    assert m.transformer['section_prefix'].attn.num_heads == 4
    assert tiny(n_head=2, pos_emb='rope', text_dim=8, text_prefix=2).transformer['text_prefix'].attn.num_heads == 2


def test_text_prefix_cache_matches_forward():
    from musicar.model.gpt import KVCache
    m = prefix_model()
    streams, program, _ = batch(B=2, T=10)
    states = torch.randn(2, 5, 8)
    with torch.no_grad():
        full = m.encode(*streams, program=program, text=states)
        for n0 in (1, 4):  # a 1-note prefill (BOS only) must not be taken for a one-note step
            cache = KVCache(2, 2, 2, 4 + 10, 16, 'cpu', torch.float32)
            h = m.encode(*(t[:, :n0] for t in streams), program=program[:, :n0], cache=cache, text=states,
                         step=False)
            assert torch.allclose(h, full[:, :n0], atol=1e-5), n0
            for i in range(n0, 10):
                cache.pos.fill_(4 + i)
                h = m.encode(*(t[:, i:i + 1] for t in streams), program=program[:, i:i + 1], cache=cache)
                assert torch.allclose(h[:, 0], full[:, i], atol=1e-4), (n0, i)


def test_text_sink():
    """text_sink: prefix slot 0 is one learned vector for every row (caption or not), the caption fills the other
    slots; KV-cache decoding matches the full forward; init_text_sink copies a BOS note's input embedding; a finetune
    adds the sink only together with a new prefix."""
    from musicar.data.loader import BOS_PITCH
    from musicar.model.checkpoint import ARCH_KEYS, merge_model_args
    from musicar.model.gpt import KVCache
    m = tiny(text_dim=8, text_prefix=4, text_sink=True)
    tp = m.transformer['text_prefix']
    assert tp.queries.shape == (3, 8) and tp.null.shape == (3, 32) and tp.sink.shape == (1, 32)
    torch.nn.init.normal_(tp.gate)
    torch.nn.init.normal_(tp.null)
    states = torch.randn(2, 5, 8)
    states[1] = 0  # no caption
    with torch.no_grad():
        out = tp(states)
    assert out.shape == (2, 4, 32) and torch.equal(out[0, 0], tp.sink[0]) and torch.equal(out[1, 0], tp.sink[0])
    assert torch.allclose(out[1, 1:], tp.null) and not torch.allclose(out[0, 1:], tp.null)
    streams, program, _ = batch(B=2, T=10)
    with torch.no_grad():
        full = m.encode(*streams, program=program, text=states)
        cache = KVCache(2, 2, 2, 4 + 10, 16, 'cpu', torch.float32)
        h = m.encode(*(t[:, :3] for t in streams), program=program[:, :3], cache=cache, text=states, step=False)
        assert torch.allclose(h, full[:, :3], atol=1e-5)
        for i in range(3, 10):
            cache.pos.fill_(4 + i)
            h = m.encode(*(t[:, i:i + 1] for t in streams), program=program[:, i:i + 1], cache=cache)
            assert torch.allclose(h[:, 0], full[:, i], atol=1e-4), i
    m.init_text_sink()
    z = torch.zeros(1, 1, dtype=torch.long)
    with torch.no_grad():
        bos = m.transformer.music_embeddings(z + BOS_PITCH, z, z, z)[0]
    assert torch.allclose(tp.sink, bos)
    wanted = {k: getattr(m.config, k) for k in ARCH_KEYS}
    plain = {**wanted, 'text_prefix': 0, 'text_sink': False}
    assert merge_model_args(plain, wanted, True, 64)['text_sink'], 'a new prefix may come with its sink'
    old = {**wanted, 'text_sink': False}
    assert not merge_model_args(old, wanted, True, 64)['text_sink'], 'an existing prefix keeps its layout'


def test_open_weight():
    """open_weight: the training loss is the weighted mean over the targets, the first open_notes notes after a BOS
    (and after a section caption event) weighing open_weight; open_weight 1 = the plain loss; parts stay the plain
    CE; opening_mask covers BOS openings and section events."""
    from musicar.data.loader import BOS_PITCH
    m = tiny()
    streams, program, targets = batch(B=2, T=16)
    streams[0][0, 3] = BOS_PITCH  # row 0: a piece starts at note 3 -> notes 3..6 are its opening (open_notes 4)
    streams[0][1, :] = streams[0][1].clamp(max=BOS_PITCH - 1)  # row 1: no BOS
    mask = m.opening_mask(streams[0], 4)
    assert mask[0].tolist() == [False] * 3 + [True] * 4 + [False] * 9 and not mask[1].any()
    sec = torch.tensor([[0, 10, 99], [5, 99, 99]])  # section caption events (> T = unused)
    mask_sec = m.opening_mask(streams[0], 4, sec)
    assert mask_sec[0].tolist() == [True] * 7 + [False] * 3 + [True] * 4 + [False] * 2
    assert mask_sec[1].tolist() == [False] * 5 + [True] * 4 + [False] * 7
    with torch.no_grad():
        parts1, loss1 = m(*streams, program=program, targets=targets)
        parts1b, loss1b = m(*streams, program=program, targets=targets, open_weight=1.0, open_notes=4)
        parts8, loss8 = m(*streams, program=program, targets=targets, open_weight=8.0, open_notes=4)
        # the weighted mean by hand: the loss over the opening targets only and over the rest only
        inside = [torch.where(mask, t, -1) for t in targets]
        outside = [torch.where(mask, -1, t) for t in targets]
        _, l_in = m(*streams, program=program, targets=inside)
        _, l_out = m(*streams, program=program, targets=outside)
    assert torch.allclose(loss1, loss1b)
    assert all(torch.allclose(parts1[k], parts8[k]) for k in parts1), 'parts stay the plain CE'
    n_in, n_out = mask.sum().item(), (~mask).sum().item()
    want = (8.0 * n_in * l_in + n_out * l_out) / (8.0 * n_in + n_out)
    assert torch.allclose(loss8, want, atol=1e-5), (loss8, want)
    assert not torch.allclose(loss8, loss1)


def test_text_prefix_after():
    """text_prefix_after: the sequence is [first note, prefix, the other notes]: the first note's state cannot see the
    caption, the later ones can; the notes' states come back in order; KV-cache decoding matches the full forward;
    a finetune may pick the layout only together with a new prefix; no section captions with it."""
    from musicar.model.checkpoint import ARCH_KEYS, merge_model_args
    from musicar.model.gpt import KVCache
    m = tiny(text_dim=8, text_prefix=4, text_prefix_after=True)
    tp = m.transformer['text_prefix']
    torch.nn.init.normal_(tp.gate)
    torch.nn.init.normal_(tp.null)
    streams, program, _ = batch(B=2, T=10)
    states = torch.randn(2, 5, 8)
    with torch.no_grad():
        full = m.encode(*streams, program=program, text=states)
        other = m.encode(*streams, program=program, text=torch.randn(2, 5, 8))
        none = m.encode(*streams, program=program)
        front = tiny(text_dim=8, text_prefix=4).encode(*streams, program=program, text=states)
    assert full.shape == (2, 10, 32)
    assert torch.allclose(full[:, 0], other[:, 0]) and torch.allclose(full[:, 0], none[:, 0])
    assert not torch.allclose(full[:, 1:], other[:, 1:]) and not torch.allclose(full[:, 1:], none[:, 1:])
    assert not torch.allclose(full, front)
    with torch.no_grad():
        for n0 in (1, 4):  # a 1-note prefill = [note, prefix]
            cache = KVCache(2, 2, 2, 4 + 10, 16, 'cpu', torch.float32)
            h = m.encode(*(t[:, :n0] for t in streams), program=program[:, :n0], cache=cache, text=states,
                         step=False)
            assert torch.allclose(h, full[:, :n0], atol=1e-5), n0
            for i in range(n0, 10):
                cache.pos.fill_(4 + i)
                h = m.encode(*(t[:, i:i + 1] for t in streams), program=program[:, i:i + 1], cache=cache)
                assert torch.allclose(h[:, 0], full[:, i], atol=1e-4), (n0, i)
    wanted = {k: getattr(m.config, k) for k in ARCH_KEYS}
    plain = {**wanted, 'text_prefix': 0, 'text_prefix_after': False}
    assert merge_model_args(plain, wanted, True, 64)['text_prefix_after'], 'a new prefix may take the layout'
    old = {**wanted, 'text_prefix_after': False}
    assert not merge_model_args(old, wanted, True, 64)['text_prefix_after'], 'an existing prefix keeps its layout'
    try:
        tiny(text_dim=8, text_prefix=4, text_prefix_after=True, section_len=8, section_slots=2)
        assert False, 'section captions need the prefix in front'
    except AssertionError as e:
        assert 'in front' in str(e)


def test_text_prefix_generate():
    m = prefix_model()
    start = [torch.full((2, 1), 128)] + [torch.zeros(2, 1, dtype=torch.long)] * 3
    kw = dict(max_new_tokens=20, program=None, cuda_graph=False, return_programs=True)
    torch.manual_seed(5)
    plain = generate(m, *start, **kw)
    torch.manual_seed(5)
    zero = generate(m, *start, text=torch.zeros(5, 8), **kw)
    assert all(torch.equal(a, b) for a, b in zip(plain, zero)), 'a zero caption must equal no caption'
    torch.manual_seed(5)
    guided = generate(m, *start, text=torch.randn(5, 8), cfg_scale=2.0, slide=16, **kw)
    assert guided[0].shape == (2, 21)
    torch.manual_seed(5)  # past block_size: the cache is refilled (prefix rebuilt)
    long = generate(m, *start, text=torch.randn(5, 8), **{**kw, 'max_new_tokens': 100})
    assert long[0].shape == (2, 101)


def test_merge_model_args_adds_text():
    saved = {k: v for k, v in TINY.items() if k != 'dropout'}
    wanted = {**saved, 'text_dim': 768, 'text_center': False, 'text_prefix': 0, 'n_styles': 0, 'rope_base': 10000.0, 'norm': 'layernorm', 'mlp': 'gelu',
              'qk_norm': False, 'cond_inst': False, 'n_density': 0, 'bias': False, 'velocity_size': 32,
              'duration_size': 512, 'delta_time_size': 512}
    assert merge_model_args(saved, wanted, True, 64)['text_dim'] == 768
    assert merge_model_args(saved, wanted, False, 64)['text_dim'] == 0  # resume keeps the checkpoint's
    assert merge_model_args(saved, {**wanted, 'text_center': True}, True, 64)['text_center']


def test_freeze_trunk_and_text_group():
    m = tiny(text_dim=8)
    freeze_params(m, '*', except_prefixes='transformer.text_proj')
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable == ['transformer.text_proj.weight'], trainable
    opt = build_optimizer('adamw', m, 0.1, 1e-3, (0.9, 0.95), 'cpu', text_lr_mult=10.0)
    assert [g.get('lr_mult', 1.0) for g in opt.param_groups] == [10.0]


def test_generate_with_text_and_guidance():
    m = tiny(text_dim=8)
    torch.nn.init.normal_(m.transformer['text_proj'].weight)
    start = [torch.full((2, 1), 128)] + [torch.zeros(2, 1, dtype=torch.long)] * 3
    kw = dict(max_new_tokens=20, program=None, cuda_graph=False, return_programs=True)
    torch.manual_seed(5)
    plain = generate(m, *start, **kw)
    torch.manual_seed(5)
    zero = generate(m, *start, text=torch.zeros(8), **kw)
    assert all(torch.equal(a, b) for a, b in zip(plain, zero)), 'a zero caption must equal no caption'
    torch.manual_seed(5)
    guided = generate(m, *start, text=torch.randn(8), cfg_scale=2.0, **kw)
    assert guided[0].shape == (2, 21)


def make_store(root, n_files=6, notes=80):
    """A tiny multi-instrument store <root>/cache/toy_train + label tables for files 0 and 3."""
    store = root / 'cache' / 'toy_train'
    store.mkdir(parents=True)
    rng = np.random.default_rng(0)
    tokens = np.stack([rng.integers(40, 80, n_files * notes), rng.integers(0, 32, n_files * notes),
                       rng.integers(1, 50, n_files * notes), rng.integers(0, 20, n_files * notes)], 1)
    tokens.astype(np.uint16).tofile(store / 'tokens.u16')
    np.full(n_files * notes, 33, np.uint8).tofile(store / 'programs.u8')
    np.save(store / 'offsets.npy', np.arange(0, (n_files + 1) * notes, notes, dtype=np.int64))
    (store / 'meta.json').write_text(json.dumps(dict(n_files=n_files, n_notes=n_files * notes, programs=True)))
    labels = root / 'labels'
    labels.mkdir()
    rows = [dict(file=0, md5='a', midicaps=dict(caption='A sad jazz piece.', genre=['jazz'], mood=['sad'],
                                                key='D minor', tempo_word='Slow', instrument_summary=['Piano'])),
            dict(file=3, md5='b', xmidi=[['happy', 'pop']])]
    (labels / 'toy_train.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    bits = np.zeros((n_files, 136), np.uint8)
    bits[:, 33] = 1
    feats = dict(programs=np.packbits(bits, axis=1, bitorder='little'), seconds=np.full(n_files, 60.0, np.float32),
                 ops=np.linspace(1, 10, n_files).astype(np.float32), vel_mean=np.full(n_files, 21.0, np.float32),
                 pitch_mean=np.full(n_files, 60.0, np.float32), key=np.full(n_files, 14, np.int16),
                 key_conf=np.full(n_files, 0.2, np.float32), drums=np.zeros(n_files, np.float32))
    np.savez(labels / 'toy_train.features.npz', **feats)
    return root


def test_captions_and_dataset():
    with tempfile.TemporaryDirectory() as d:
        root = make_store(Path(d))
        c = StoreCaptions('toy_train', root / 'labels')
        assert c.labeled(0) and c.labeled(3) and not c.labeled(1)
        rng = random.Random(0)
        caps = [c.caption(i, rng, 'en') for i in range(6) for _ in range(5)]
        assert all(caps), caps
        assert any('bass' in x for x in caps[5:]), caps  # program 33 from the features
        uk = [c.caption(i, rng, 'uk') for i in range(6) for _ in range(20)]
        assert all(uk) and not any(re.search('[A-Za-z]', x) for x in uk), [x for x in uk if re.search('[A-Za-z]', x)]
        assert any('бас' in x for x in uk), uk
        assert instrument_name(80) == 'synth lead' and instrument_name(89) == 'synth pad'
        kw = dict(root_dir=d, split='train', block_size=32, special_tokens=True, programs=True,
                  captions=str(root / 'labels'), cache_dir=str(root / 'cache'))
        src = f"store:{root / 'cache' / 'toy'}"
        ds = NoteWindowDataset(src + '#labeled', augment=True, caption_dropout=0.0, **kw)
        assert sorted(ds.file_ids.tolist()) == [0, 3]
        (streams, extra), y = collate_windows([ds[i] for i in range(4)], extra_names=('program', 'text'))
        assert isinstance(extra['text'], list) and all(isinstance(t, str) and t for t in extra['text'])
        assert NoteWindowDataset(src + '#unlabeled', **kw).file_ids.tolist() == [1, 2, 4, 5]
        val = {mode: NoteWindowDataset(src, eval_stride=32, caption_mode=mode, **kw)
               for mode in ('true', 'shuffled', 'none')}
        true = [val['true'][i][0][-1] for i in range(len(val['true']))]
        assert true == [val['true'][i][0][-1] for i in range(len(val['true']))], 'val captions must be fixed'
        shuffled = [val['shuffled'][i][0][-1] for i in range(len(val['shuffled']))]
        assert shuffled != true
        assert all(val['none'][i][0][-1] == '' for i in range(len(val['none'])))


def test_key_follows_transposition():
    """A transposed training window names the transposed key; a full MidiCaps caption keeps the window untransposed."""
    from musicar.text import vocab as V
    from musicar.text.captions import shift_key
    assert shift_key(('C', 'major'), 2) == ('D', 'major') and shift_key(('A', 'minor'), -1) == ('G#', 'minor')
    assert shift_key(('Bb', 'major'), 3) == ('C#', 'major') and shift_key(('Db', 'major'), 1) == ('D', 'major')
    assert shift_key(('E', 'minor'), -5) == ('B', 'minor') and shift_key(('G#', 'minor'), 5) == ('C#', 'minor')
    assert shift_key(('F#', 'minor'), 12) == ('F#', 'minor') and shift_key(('Ab', 'minor'), 0) == ('Ab', 'minor')
    with tempfile.TemporaryDirectory() as d:
        root = make_store(Path(d))  # every file: D minor (features key 14), file 0 also a MidiCaps caption
        c = StoreCaptions('toy_train', root / 'labels')
        for i in range(6):
            for seed in range(30):  # the same draws for any shift, and shift 0 is caption() itself
                a, b = random.Random(seed), random.Random(seed)
                assert c.caption_shifted(i, 0, a) == (c.caption(i, b), 0) and a.random() == b.random()
                a, b = random.Random(seed), random.Random(seed)
                c.caption_shifted(i, 4, a), c.caption(i, b)
                assert a.random() == b.random()
        kw = dict(root_dir=d, split='train', block_size=32, special_tokens=True, programs=True,
                  captions=str(root / 'labels'), cache_dir=str(root / 'cache'))
        src = f"store:{root / 'cache' / 'toy'}"
        aug = NoteWindowDataset(src, augment=True, caption_dropout=0.0, caption_uk=0.5, **kw)
        raw = NoteWindowDataset(src, augment=False, caption_uk=0.5, **kw)
        named, full = set(), 0
        for t in range(600):
            i = t % len(aug)
            random.seed(t)  # the window position is drawn first: the same window in both
            x, _ = aug[i]
            random.seed(t)
            r, _ = raw[i]
            notes = r[0] < 128
            diff = set((x[0] - r[0])[notes].tolist())
            assert len(diff) == 1 and torch.equal(x[0][~notes], r[0][~notes]), diff
            shift, cap = diff.pop(), x[-1]
            if cap in ('A sad jazz piece.',):
                assert shift == 0, cap
                full += 1
                continue
            tonic = shift_key(('D', 'minor'), shift)[0]
            en = re.findall(r'\b([A-G][#b]?) minor\b', cap)
            uk = [k for k in re.findall(r'(\S+) мінор', cap) if k in V.KEY_UK.values()]  # not 'у мінорі'
            assert all(k == tonic for k in en) and all(k == V.KEY_UK[tonic] for k in uk), (cap, shift)
            if en or uk:
                named.add(shift)
        assert full > 10 and len(named) >= 8, (full, named)


def test_free_captions(monkeypatch):
    """data/captions/<store>.free.jsonl (Haiku / Qwen): off at free_share 0 (the same draws as without the file); at 1 a
    file that has one always gets it, in the drawn language, untransposed; files without one draw as before."""
    with tempfile.TemporaryDirectory() as d:
        root = make_store(Path(d))
        caps = root / 'captions'
        caps.mkdir()
        free = {f: {lang: {n: f'{lang} {n} caption of file {f}' for n in ('short', 'medium', 'long')}
                    for lang in ('en', 'uk')} for f in (1, 4)}
        (caps / 'toy_train.free.jsonl').write_text(''.join(json.dumps(dict(file=f, **v, by='haiku')) + '\n'
                                                           for f, v in free.items()))
        base = StoreCaptions('toy_train', root / 'labels', captions_dir=caps)
        off = StoreCaptions('toy_train', root / 'labels', captions_dir=caps, free_share=0.0)
        on = StoreCaptions('toy_train', root / 'labels', captions_dir=caps, free_share=1.0)
        assert not off.free and sorted(on.free) == [1, 4]
        for i in range(6):
            for seed in range(20):
                a, b, c = random.Random(seed), random.Random(seed), random.Random(seed)
                assert off.caption_shifted(i, 3, a) == base.caption_shifted(i, 3, b) and a.random() == b.random()
                text, shift = on.caption_shifted(i, 3, c)
                if i in free:
                    lang = text.split()[0]
                    assert text in free[i][lang].values() and shift == 0, text
                else:
                    assert (text, shift) == base.caption_shifted(i, 3, random.Random(seed))
        langs = {on.caption(1, random.Random(s)).split()[0] for s in range(50)}
        lengths = {on.caption(4, random.Random(s)).split()[1] for s in range(50)}
        assert langs == {'en', 'uk'} and lengths == {'short', 'medium', 'long'}
        monkeypatch.chdir(d)  # the loader reads data/captions under the working directory
        (Path(d) / 'data').mkdir()
        (Path(d) / 'data' / 'captions').symlink_to(caps)
        kw = dict(root_dir=d, split='train', block_size=32, special_tokens=True, programs=True,
                  captions=str(root / 'labels'), cache_dir=str(root / 'cache'))
        src = f"store:{root / 'cache' / 'toy'}"
        aug = NoteWindowDataset(src, augment=True, caption_dropout=0.0, caption_free=1.0, **kw)
        raw = NoteWindowDataset(src, augment=False, **kw)
        seen = set()
        for t in range(300):
            i = t % len(aug)
            random.seed(t)
            x, _ = aug[i]
            random.seed(t)
            r, _ = raw[i]
            if x[-1].endswith(('of file 1', 'of file 4')):
                seen.add(x[-1].split()[-1])
                notes = r[0] < 128
                assert torch.equal(x[0][notes], r[0][notes]), 'a free caption keeps the window untransposed'
        assert seen == {'1', '4'}, seen


def test_window_captions(monkeypatch):
    """caption_window: a file that starts with 60 bass notes and goes on with 140 piano notes and drums. Training captions of
    a window name only what plays in it; the full caption (piano) and the free texts are used where they hold, the long one
    never; whole-file windows, validation and the default draw as before."""
    from musicar.generation.caption_match import parse_caption
    from musicar.text.captions import _keys_clash
    major, minor = 'major', 'minor'
    assert not any(_keys_clash((0, major), k) for k in [None, (0, major), (7, major), (5, major), (9, minor), (0, minor)])
    assert all(_keys_clash((0, major), k) for k in [(2, major), (6, major), (4, minor), (3, minor)])
    assert not _keys_clash((9, minor), (0, major)) and _keys_clash((9, minor), (5, major))
    with tempfile.TemporaryDirectory() as d:
        root = make_store(Path(d), n_files=2, notes=200)
        prog = np.concatenate([np.full(60, 33), np.tile([0, 0, 0, 128], 35)] * 2).astype(np.uint8)
        prog.tofile(root / 'cache' / 'toy_train' / 'programs.u8')
        labels = root / 'labels'
        (labels / 'toy_train.jsonl').write_text(json.dumps(dict(file=0, md5='a', midicaps=dict(
            caption='A sad jazz piece with piano and drums.', genre=['jazz'], mood=['sad'], key='D minor'))) + '\n')
        z = dict(np.load(labels / 'toy_train.features.npz'))
        bits = np.zeros((2, 136), np.uint8)
        bits[:, [0, 33, 128]] = 1
        np.savez(labels / 'toy_train.features.npz', **{**z, 'programs': np.packbits(bits, axis=1, bitorder='little')})
        caps = root / 'captions'
        caps.mkdir()
        texts = dict(short='Short text with bass.', medium='Medium text with piano.', long='Long text with bass.')
        (caps / 'toy_train.free.jsonl').write_text(json.dumps(dict(file=1, en=texts, uk=texts)) + '\n')
        monkeypatch.chdir(d)
        (Path(d) / 'data').mkdir()
        (Path(d) / 'data' / 'captions').symlink_to(caps)
        kw = dict(root_dir=d, split='train', special_tokens=True, programs=True, captions=str(labels),
                  cache_dir=str(root / 'cache'))
        src = f"store:{root / 'cache' / 'toy'}"
        fit = NoteWindowDataset(src, block_size=48, augment=True, caption_dropout=0.0, caption_free=0.5, caption_window=True,
                                boundary_start=0.5, boundary_end=0.25, **kw)
        plain = NoteWindowDataset(src, block_size=48, augment=True, caption_dropout=0.0, caption_free=0.5,
                                  boundary_start=0.5, boundary_end=0.25, **kw)
        seen, wrong = set(), 0
        for t in range(1500):
            random.seed(t)
            x, _ = fit[t % len(fit)]
            here = {p for p, n in zip(*np.unique(x[4][x[0] < 128].numpy(), return_counts=True)) if n >= 1}
            text = x[-1]
            assert text and not text.startswith('Long'), text
            w = parse_caption(text)
            assert all(ps & here for _, ps in w['instruments']) and (not w['drums'] or 128 in here), (text, here)
            assert not w['solo'] and not (w['no_drums'] and 128 in here), text  # the file has more than one instrument
            seen.add(text)
            random.seed(t)
            w = parse_caption(plain[t % len(plain)][0][-1])
            wrong += any(not ps & here for _, ps in w['instruments'])
        assert {'A sad jazz piece with piano and drums.', texts['short'], texts['medium']} <= seen and wrong > 100, wrong
        c = StoreCaptions('toy_train', labels, captions_dir=caps, free_share=0.5)
        tok, whole = np.zeros((200, 4), np.int64), prog[:200].astype(np.int64)
        for i in range(2):
            for seed in range(60):  # a window of the whole file (or no window): the file's caption, the same draws
                a, b = random.Random(seed), random.Random(seed)
                assert c.caption_shifted(i, 2, a) == c.caption_shifted(i, 2, b, window=(tok, whole, 0.95))
                assert a.random() == b.random()
        val = [NoteWindowDataset(src, block_size=48, eval_stride=48, caption_window=on, **kw) for on in (True, False)]
        assert [val[0][i][0][-1] for i in range(len(val[0]))] == [val[1][i][0][-1] for i in range(len(val[1]))]


def test_named_block_and_rare_weights():
    """The 'named' block of a window = named_table of the caption it is given (zeros without one), after the file tables; caption_rare names
    the rarer instrument more often; rare_files draws its files more often, every window start still possible."""
    from musicar.text.table_head import NAMED, named_table
    with tempfile.TemporaryDirectory() as d:
        root = make_store(Path(d), n_files=12, notes=200)
        prog = np.tile(np.repeat([0, 48, 33, 25, 61, 56, 73], [30, 30, 30, 30, 30, 30, 20]), 12).reshape(12, 200)
        prog[1:, 180:] = 0  # the flute (73) only in file 0
        rng = np.random.default_rng(0)
        for row in prog:
            rng.shuffle(row)
        prog.astype(np.uint8).tofile(root / 'cache' / 'toy_train' / 'programs.u8')
        labels = root / 'labels'
        bits = np.zeros((12, 136), np.uint8)
        bits[:, [0, 48, 33, 25, 61, 56]] = 1
        bits[0, 73] = 1
        z = dict(np.load(labels / 'toy_train.features.npz'))
        np.savez(labels / 'toy_train.features.npz', **{**z, 'programs': np.packbits(bits, axis=1, bitorder='little')})
        np.savez(labels / 'toy_train.tables.npz', key=np.full((12, 24), 1 / 24, np.float32))
        kw = dict(root_dir=d, split='train', block_size=100, special_tokens=True, programs=True, captions=str(labels), caption_window=True,
                  cache_dir=str(root / 'cache'))
        src = f"store:{root / 'cache' / 'toy'}"
        ds = NoteWindowDataset(src, augment=True, caption_dropout=0.3, tables=str(labels), table_names=('key', 'named'), **kw)
        assert ds.tab_width == 24 + NAMED
        empty = 0
        for s in range(200):
            random.seed(s)
            x, _ = ds[s % len(ds)]
            tab, text = x[-2].numpy(), x[-1]
            assert np.allclose(tab[24:], named_table([text], typos=False)[0]) and np.isclose(tab[:24].sum(), 1), text
            empty += not text and not tab[24:].any()
        assert empty > 20
        for mode, on in (('true', True), ('none', False), ('shuffled', True)):
            val = NoteWindowDataset(src, eval_stride=100, tables=str(labels), table_names=('key', 'named'), table_mode=mode, **kw)
            assert any(val[i][0][-2][24:].any() for i in range(len(val))) == on, mode
        share = []
        for rare in (False, True):
            c = StoreCaptions('toy_train', labels, rare=rare)
            share.append(np.mean(['flute' in c.caption(0, random.Random(s), 'en') for s in range(400)]))
        assert share[1] > 1.5 * share[0] > 0, share
        plain, more = [NoteWindowDataset(src, augment=True, rare_files=r, **kw) for r in (0.0, 1.5)]
        assert plain.file_weight is None and more.file_weight[0] > 10 and (more.file_weight[1:] == 10).all()
        random.seed(0)
        starts = []
        read = more._read
        more._read = lambda f, v: starts.append((f, v)) or read(f, v)
        for _ in range(3000):
            more[0]
        f0 = [v for f, v in starts if f == 0]
        want = more.file_weight[0] / more.file_weight.sum()
        assert abs(len(f0) / len(starts) - want) < 0.03 and {v for _, v in starts} == set(range(202 - 100)), (len(f0), want)


def test_caption_vocab_and_uk_rendering():
    from musicar.text import vocab as V
    from musicar.text.captions import render_uk
    words = set()

    def walk(o):
        if isinstance(o, str):
            words.update(re.findall(r"[\w'-]+", o))
        elif isinstance(o, dict):
            [walk(x) for x in o.values()]
        elif isinstance(o, (list, tuple)):
            [walk(x) for x in o]
    for name in dir(V):
        walk(getattr(V, name))
    mixed = {w for w in words if re.search('[а-яіїєґА-ЯІЇЄҐ]', w) and re.search('[a-zA-Z]', w)}
    assert not mixed, mixed
    rng = random.Random(0)
    for _ in range(200):  # feminine nouns get feminine adjectives, masculine nouns masculine ones
        text = render_uk({'mood': ['x_sad'], 'genre': ['jazz']}, rng).lower().rstrip('.')
        if text.startswith(('сумний, ', 'меланхолійний, ')):
            continue  # tags
        for noun in ('композиці', 'мелоді', 'пісн', "п'єс", 'музик'):
            if noun in text:
                assert re.search('(сумн|меланхолійн)(а|у) джазов(а|у)', text), text
        for noun in ('твір', 'трек'):
            if noun in text:
                assert re.search('(сумний|меланхолійний) джазовий', text), text


def test_length_words_v2():
    """length_words 'v2': five buckets for every file length; each renders in EN and UK as an adjective, a phrase
    after the noun (minutes filled in) or a tag, the UK ones without Latin letters; StoreCaptions keeps 'v1' by
    default."""
    from musicar.text import vocab as V
    from musicar.text.captions import length_v2, render_en, render_uk
    assert [length_v2(s)[0] for s in (5, 29.9, 30, 89, 90, 239, 240, 479, 480, 900)] == \
        ['short', 'short', 'minute', 'minute', 'few', 'few', 'long', 'long', 'very_long', 'very_long']
    assert length_v2(150) == ('few', 2) and length_v2(300) == ('long', 5)
    rng = random.Random(0)
    for secs in (12, 55, 150, 300, 700):
        a = {'length': length_v2(secs), 'genre': ['jazz']}
        bucket, m = a['length']
        e = V.LENGTH_V2[bucket]
        en_words = e['en'] + [x.format(m=m) for x in e['en_post']] + [e['tag'][0]]
        uk_words = [w[:-2] for pair in e['uk'] for w in pair] + [x.format(m=m) for x in e['uk_post']] + [e['tag'][1]]
        en = [render_en(dict(a), rng).lower() for _ in range(60)]
        uk = [render_uk(dict(a), rng).lower() for _ in range(60)]
        assert all(any(w in t for w in en_words) for t in en), (secs, en)
        assert all(any(w in t for w in uk_words) for t in uk), (secs, uk)
        assert not any('{m}' in t for t in en + uk) and not any(re.search('[A-Za-z]', t) for t in uk), uk
    assert 'an one' not in ' '.join(render_en({'length': ('minute', 1)}, rng) for _ in range(40))
    with tempfile.TemporaryDirectory() as d:
        root = make_store(Path(d))
        assert StoreCaptions('toy_train', root / 'labels').length_words == 'v1'
        c = StoreCaptions('toy_train', root / 'labels', length_words='v2')
        assert all('length' in c._attributes(i, c.labels.get(i, {}), random.Random(0)) for i in range(6))


def test_fix_uk_captions():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from data_prep.captions.fix_uk_captions import fix
    assert fix('Мелодійний поп-пісня')[0] == 'Мелодійна поп-пісня'
    assert fix('Щасливий і мотиваційний поп-пісня')[0] == 'Щаслива і мотиваційна поп-пісня'
    assert fix('цей різдвяний пісня')[0] == 'ця різдвяна пісня'
    assert fix('акустичний фортепіано')[0] == 'акустичне фортепіано'
    assert fix('у модератному темпі, з модерним темпом')[0] == 'у помірному темпі, з помірним темпом'
    assert fix('кінematографічним')[0] == 'кінематографічним'
    assert fix('захоплюючу мелодію')[0] == 'захопливу мелодію'
    assert fix('Класичний твір, який')[0] == 'Класичний твір, який'


def test_no_bare_captions():
    """Kept attributes that say nothing alone ('solo' without its instrument, a length word next to 'music') must not
    leave a bare noun ('Трек', 'a piece')."""
    with tempfile.TemporaryDirectory() as d:
        bits = np.zeros((2, 136), np.uint8)
        bits[0, 0] = 1  # file 0: solo piano and nothing else to say; file 1: no instruments, long
        feats = dict(programs=np.packbits(bits, axis=1, bitorder='little'), seconds=np.array([60, 300], np.float32),
                     ops=np.full(2, 5.0, np.float32), vel_mean=np.full(2, 21.0, np.float32),
                     pitch_mean=np.full(2, 60.0, np.float32), key=np.full(2, -1, np.int16),
                     key_conf=np.zeros(2, np.float32), drums=np.zeros(2, np.float32))
        np.savez(Path(d) / 'toy.features.npz', **feats)
        c = StoreCaptions('toy', d)
        rng = random.Random(0)
        for lang, piano, long in (('en', 'piano', 'long|lengthy'), ('uk', 'фортепіано|піаніно', 'довг')):
            for i, word in ((0, piano), (1, long)):
                caps = [c.caption(i, rng, lang) for _ in range(300)]
                assert all(re.search(word, x.lower()) for x in caps), [x for x in caps if not re.search(word, x.lower())]


def test_gigamidi_styles():
    from musicar.text import vocab as V
    from musicar.text.captions import gigamidi_ids
    for key, ids in [*V.GIGAMIDI_STYLE.items(), *V.GIGAMIDI_ARTIST.items()]:
        assert ids and all((i in V.GENRE) != (i in V.MOOD) for i in ids), key
    assert not set(V.GIGAMIDI_STYLE) & V.GIGAMIDI_SKIP and (V.ERAS | V.DECADES) <= set(V.GENRE)
    for g, e in V.GENRE.items():
        assert e['en'] and e['uk_tag'] and (e.get('uk') or e.get('prefix') or e.get('uk_post')), g
    assert gigamidi_ids({'styles': ['classical', 'baroque']}) == {'genre': ['baroque']}
    assert gigamidi_ids({'styles': ['rock', 'hits of the 1970s', 'christmas festive']}) == \
        {'genre': ['70s', 'rock'], 'use': ['christmas']}
    assert gigamidi_ids({'styles': ['love songs'], 'artist': 'Video Games'}) == {'mood': ['love'], 'use': ['game']}
    assert gigamidi_ids({'styles': ['midi karaoke'], 'artist': 'Queen'}) == {}
    with tempfile.TemporaryDirectory() as d:
        rows = [dict(file=0, md5='a', gigamidi=dict(styles=['classical', 'baroque'])),
                dict(file=1, md5='b', gigamidi=dict(artist='Sysmoebius, Z Q', title='Fugue 3')),
                dict(file=2, md5='c', gigamidi=dict(styles=['hits of the 1980s', 'pop', 'rock']))]
        (Path(d) / 'toy.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
        c = StoreCaptions('toy', d)
        assert c.labeled(0) and not c.labeled(1) and c.labeled(2)
        rng = random.Random(0)
        bach = [c.caption(0, rng, 'en') for _ in range(100)]
        assert all('baroque' in x.lower() for x in bach) and not any('classical' in x for x in bach), bach
        pop = [c.caption(2, rng, 'en') for _ in range(200)]
        assert any("an '80s" in x for x in pop), pop
        assert not any(re.search(r"\ba '80s|'80s and", x, re.I) for x in pop), pop
        uk = [c.caption(i, rng, 'uk') for i in (0, 2) for _ in range(100)]
        assert not any(re.search('[A-Za-z]', x) for x in uk), uk
        assert any('барок' in x for x in uk) and any('80-х' in x for x in uk), uk
        assert c.caption(1, rng, 'en') == ''


def test_artists():
    from musicar.text import artists as A
    assert A.resolve('Bach, Johann Sebastian') == A.resolve('bach', 'aria') == A.resolve('Iogann Sebastyan Bah') == 'bach'
    assert A.resolve('Aleksandr Nikolaevich Skryabin (1872-1915)') == A.resolve('scriabin', 'aria') \
        == A.resolve('Scriabin, Aleksandr') == 'scriabin'
    assert A.resolve('Beatles (The)') == A.resolve('Beatles, The') == A.resolve('beatles', 'aria') == 'beatles'
    assert A.resolve('williams', 'aria') == 'john_williams' and A.resolve('Williams') is None
    assert A.resolve('nazareth', 'aria') == 'nazareth' and A.resolve('Nazareth') is None
    assert A.resolve('händel', 'aria') == 'handel' and A.resolve('Trad.') is None and A.resolve(None) is None
    for i, a in A.ARTISTS.items():
        assert a['en'] and not any(re.search('[а-яіїєґА-ЯІЇЄҐ]', n) for n in a['en']), i
        assert not any(re.search('[A-Za-z]', w) for pair in a['uk'] for w in pair), i
        assert not (a['band'] and a['uk']), i


def test_artist_captions():
    with tempfile.TemporaryDirectory() as d:
        rows = [dict(file=0, md5='a', gigamidi=dict(artist='Chopin, Frédéric')),
                dict(file=1, md5='b', gigamidi=dict(artist='Queen', styles=['rock'])),
                dict(file=2, aria=dict(genre='ragtime', composer='joplin')),
                dict(file=3, md5='d', gigamidi=dict(artist='Thomas Weelkes')),
                dict(file=4, md5='e', gigamidi=dict(artist='Sysmoebius, Z Q'))]
        (Path(d) / 'toy.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n')
        c = StoreCaptions('toy', d)
        assert [c.labeled(i) for i in range(5)] == [True, True, True, True, False]
        rng = random.Random(0)
        en = [c.caption(0, rng, 'en') for _ in range(100)]  # the artist is the only attribute
        assert all('Chopin' in x for x in en) and any('by Chopin' in x or 'by Frédéric' in x for x in en), en
        uk = [c.caption(0, rng, 'uk') for _ in range(100)]
        assert all('Шопен' in x for x in uk) and any('Шопена' in x for x in uk), uk
        queen = [c.caption(1, rng, 'uk') for _ in range(100)]
        assert any('гурту Queen' in x for x in queen), queen
        joplin = [c.caption(2, rng, 'en') for _ in range(100)]
        assert any('Joplin' in x for x in joplin) and any('ragtime' in x for x in joplin), joplin
        assert all('Weelkes' in c.caption(3, rng, 'en') for _ in range(20))
        assert c.caption(3, rng, 'uk') == '' and c.caption(4, rng, 'en') == ''  # English-only name; unknown artist


def test_aria_rows():
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from data_prep.labels.source.aria_labels import aria_rows
    meta = pd.DataFrame(dict(genre=['classical', '', ''], composer=['chopin', '', 'satie'], n_notes=['10', '5', '7']))
    assert aria_rows(meta, np.array([0, 10, 15, 22])) == [{'file': 0, 'aria': {'genre': 'classical', 'composer': 'chopin'}},
                                                         {'file': 2, 'aria': {'composer': 'satie'}}]
    try:
        aria_rows(meta, np.array([0, 10, 16, 22]))
        aligned = True
    except AssertionError:
        aligned = False
    assert not aligned, 'a store whose note counts differ from the CSV must be rejected'


def test_gigamidi_meta_styles():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from data_prep.labels.source.gigamidi_meta import _clean, styles_of
    row = {'music_styles_curated': float('nan'), 'music_style_scraped': 'italian%2cfrench%2cspanish,midi karaoke',
           'music_style_audio_text_Discogs': 'HEAVY_METAL', 'music_style_audio_text_Lastfm': 'HEAVY_METAL'}
    assert styles_of(row) == ['italian,french,spanish', 'midi karaoke', 'heavy metal']
    assert _clean('Pink\nFloyd ') == 'Pink Floyd' and _clean('  ') is None and _clean(float('nan')) is None


def test_text_encoder():
    try:
        from musicar.text.encoder import TextEncoder
        enc = TextEncoder()
    except Exception as e:  # LaBSE not downloaded
        print(f'  skipped: {e}')
        return
    v = enc.encode(['a sad slow piano ballad', 'сумна повільна фортепіанна балада', 'a fast happy drum beat', ''])
    assert v.shape == (4, 768) and torch.all(v[3] == 0)
    assert torch.allclose(v[:3].norm(dim=1), torch.ones(3), atol=1e-4)
    assert v[0] @ v[1] > v[0] @ v[2], 'the Ukrainian translation must be nearer than another prompt'


def test_text_encoder_trained_layers():
    """text_train_layers: the top layers build a graph in grad mode only, and their weights travel in checkpoints
    (trained_state -> get_encoder(state=...)); a model's encoder comes from MusicConfig.text_encoder."""
    name = 'hf-internal-testing/tiny-random-BertModel'
    try:
        from musicar.text.encoder import TextEncoder, get_encoder, model_encoder, release_encoders
        enc = TextEncoder(name, train_layers=1)
    except Exception as e:  # offline
        print(f'  skipped: {e}')
        return
    assert enc.trainable and all(n.startswith('encoder.layer.') for n, _ in enc.trainable)
    st = enc.encode(['a sad piano', ''], tokens=True, max_length=8)
    assert st.shape == (2, 8, enc.dim) and st.requires_grad and not st[1].any()
    st.sum().backward()
    assert all(p.grad is not None for p in enc.parameters())
    with torch.no_grad():
        assert not enc.encode(['a sad piano'], tokens=True, max_length=8).requires_grad
        for p in enc.parameters():
            p.add_(0.1)
    state = enc.trained_state(torch.bfloat16)
    m = tiny(text_dim=enc.dim, text_encoder=name)
    m.text_encoder_state = state
    frozen = model_encoder(m, 'cpu')
    assert frozen is get_encoder(name, state=state) and not frozen.trainable
    params = dict(frozen.model.named_parameters())
    assert all(torch.allclose(params[k], v.float()) for k, v in state.items())
    release_encoders()


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'ok  {name}')
