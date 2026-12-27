# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Plan R0 caption paths (CPU, tiny models): the caption slots' own LoRA (MusicConfig.slot_lora, arm C1) and the gated
adapter layers (text_prefix_layers, arm C3b) start as the model without them, act only where they should, survive the
generation cache, grow from an old checkpoint and train in the text adapter's optimizer group.
Run: python tests/model/test_slot_paths.py (or pytest tests/)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers import batch, run, tiny  # noqa: E402
from musicar.model.checkpoint import ARCH_KEYS, load_expanded, merge_model_args  # noqa: E402
from musicar.model.gpt import KVCache  # noqa: E402

K, D = 4, 16  # caption slots, text width
BASE = dict(pos_emb='rope', mlp='swiglu', text_dim=D, text_prefix=K)


def states(B=2, L=6, seed=5, empty_row=None):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(B, L, D, generator=g)
    s[:, L - 2:] = 0  # padding tokens
    if empty_row is not None:
        s[empty_row] = 0  # a row without a caption
    return s


def twin(**extra):
    """(plain caption model, the same weights + the extra parts at their initial values)."""
    a, b = tiny(**BASE), tiny(**BASE, **extra)
    load_expanded(b, a.state_dict())
    return a.eval(), b.eval()


def loss(m, text):
    streams, _, targets = batch(B=2, T=16)
    with torch.no_grad():
        return m(*streams, targets=targets, text=text)[1]


def test_slot_lora_starts_as_the_old_model():
    a, b = twin(slot_lora=2)
    t = states()
    assert torch.equal(loss(a, t), loss(b, t))
    lora = [n for n, _ in b.named_parameters() if '.lora_' in n]
    assert len(lora) == 2 * 5 * 2  # 2 layers x (qkv, attn out, fc, gate, mlp out) x (a, b)


def test_slot_lora_acts_on_the_slots_only():
    """With b != 0 the output changes; the change reaches the notes only through the slots: notes-only positions
    computed by the slot weights would show up even without a caption prefix, so a model without text_prefix and the
    same LoRA tensors is unchanged."""
    _, b = twin(slot_lora=2)
    t = states()
    before = loss(b, t)
    with torch.no_grad():
        for n, p in b.named_parameters():
            if n.endswith('.b'):
                p.normal_(0, 0.5)
    assert not torch.equal(loss(b, t), before)
    # the step path (one note, no prefix) never uses the LoRA: n_slots = 0
    streams, _, _ = batch(B=2, T=1)
    with torch.no_grad():
        x = b.transformer.music_embeddings(*streams)
        blk = b.transformer.h[0]
        assert torch.equal(blk(x, None, 0, None, 0), blk(x, None, 0, None))


def test_slot_lora_cache_matches_full_forward():
    """Prefill (prefix + notes) then one-note steps = the full forward: the slots' keys / values are cached with the
    LoRA applied."""
    _, m = twin(slot_lora=2)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith('.b'):
                p.normal_(0, 0.5)
    streams, _, _ = batch(B=2, T=12)
    t = states()
    with torch.no_grad():
        full = m.encode(*streams, text=t)
        for n0 in (1, 5):
            cache = KVCache(2, 2, 2, K + 12, 16, 'cpu', torch.float32)
            h = m.encode(*(s[:, :n0] for s in streams), cache=cache, text=t, step=False)  # a prefill, also for 1 note
            assert torch.allclose(h, full[:, :n0], atol=1e-5), n0
            for i in range(n0, 12):
                cache.pos.fill_(K + i)
                h = m.encode(*(s[:, i:i + 1] for s in streams), cache=cache)
                assert torch.allclose(h[:, 0], full[:, i], atol=1e-4), (n0, i)


def test_adapter_layers_gated():
    a, b = twin(text_prefix_layers=2)
    t = states(empty_row=1)
    assert torch.equal(loss(a, t), loss(b, t))
    with torch.no_grad():
        b.transformer['text_prefix'].layer_gates.fill_(1.0)
    l2 = loss(b, t)
    assert torch.isfinite(l2) and not torch.equal(l2, loss(a, t))
    n = sum(p.numel() for p in b.transformer['text_prefix'].layers.parameters())
    assert n == 2 * (4 * D * D + 4 * D + 2 * 4 * D * D + 5 * D + 4 * D), n  # attention, MLP 4x, two norms


def test_growth_from_an_old_checkpoint():
    """merge_model_args lets a finetune add n_tab / slot_lora / text_prefix_layers / more caption slots; the old
    model's weights load and the loss at step 0 is the old one (except more slots: the notes move back)."""
    old = tiny(**BASE).eval()
    saved = {k: getattr(old.config, k) for k in ARCH_KEYS if hasattr(old.config, k)}
    for extra in (dict(slot_lora=2), dict(text_prefix_layers=1), dict(n_tab=5)):
        want = dict(saved, **extra)
        args = merge_model_args(dict(saved), want, True, old.config.block_size)
        assert all(args[k] == v for k, v in extra.items()), (extra, args)
    want = dict(saved, text_prefix=2 * K)
    assert merge_model_args(dict(saved), want, True, old.config.block_size)['text_prefix'] == 2 * K
    big = tiny(**dict(BASE, text_prefix=2 * K))
    load_expanded(big, old.state_dict())
    q_old, q_new = old.transformer['text_prefix'].queries, big.transformer['text_prefix'].queries
    assert torch.equal(q_new[:K], q_old) and q_new.shape[0] == 2 * K
    assert torch.isfinite(loss(big.eval(), states()))


def test_lora_in_the_text_group():
    from musicar.training.optim import build_adamw, build_muon_optimizer
    m = tiny(**BASE, slot_lora=2)
    lora = {id(p) for n, p in m.named_parameters() if '.lora_' in n}
    opt = build_adamw(m, 0.1, 1e-4, (0.9, 0.95), 'cpu', text_lr_mult=10.0)
    groups = [g for g in opt.param_groups if lora & {id(p) for p in g['params']}]
    assert len(groups) == 1 and groups[0].get('lr_mult') == 10.0 and groups[0]['weight_decay'] == 0.0
    assert lora <= {id(p) for p in groups[0]['params']}
    muon = build_muon_optimizer(m, 0.1, 1e-3, (0.9, 0.95), 'cpu', text_lr_mult=10.0)
    in_muon = {id(p) for g in muon.optimizers[0].param_groups for p in g['params']}  # (Muon, AdamW)
    assert not lora & in_muon


if __name__ == '__main__':
    run(globals())
