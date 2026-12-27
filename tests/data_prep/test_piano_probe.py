# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Neighbour votes, blending and the prior-corrected label of data_prep/labels/pseudo/piano_probe.py."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'data_prep' / 'labels' / 'pseudo'))
import piano_probe as pp  # noqa: E402


def test_neighbour_votes_brute_force():
    g = torch.Generator().manual_seed(0)
    bank = torch.nn.functional.normalize(torch.randn(50, 8, generator=g), dim=1)
    q = torch.nn.functional.normalize(torch.randn(7, 8, generator=g), dim=1)
    y = torch.randint(0, 3, (50,), generator=g)
    p, top = pp.neighbour_votes(bank, y, q, 5, 3, 0.1, chunk=3)
    for j in range(7):
        s = (bank @ q[j]).numpy()
        o = np.argsort(-s)[:5]
        w = np.exp(s[o] / 0.1)
        ref = [w[y.numpy()[o] == c].sum() / w.sum() for c in range(3)]
        np.testing.assert_allclose(p[j].numpy(), ref, atol=1e-5)
        assert abs(top[j].item() - s.max()) < 1e-6


def test_blend_sums_to_one():
    p, v = torch.tensor([[0.7, 0.2, 0.1]]), torch.tensor([[0.0, 1.0, 0.0]])
    prior = torch.tensor([0.6, 0.3, 0.1])
    b = pp.blend(p, v, 0.3, prior)
    assert abs(b.sum().item() - 1) < 1e-6 and (b > 0).all()
    torch.testing.assert_close(pp.blend(p, v, 0.0, prior), p)
    sharp = pp.blend(p, v, 0.3, prior, 1.5)
    assert abs(sharp.sum().item() - 1) < 1e-6 and sharp.max() > b.max()


def test_prior_label():
    p, prior = np.array([[0.5, 0.4], [0.9, 0.1]]), np.array([0.95, 0.05])
    assert pp.prior_label(p, prior, 0).tolist() == [0, 0]
    assert pp.prior_label(p, prior, 0.25).tolist() == [1, 0]


def test_predict_old_and_new_heads():
    torch.manual_seed(0)
    st = pp.build(4, 2).state_dict()
    ck = dict(mu=np.zeros(4, np.float32), sd=np.ones(4, np.float32), temp=1.0, classes=['a', 'b'], layers=['14'])
    x = np.random.default_rng(0).normal(size=(6, 4)).astype(np.float16)
    old, top = pp.predict(dict(ck, state=st), x, 'cpu')
    assert top is None
    new, _ = pp.predict(dict(ck, states=[st, st]), x, 'cpu')
    np.testing.assert_allclose(old, new, atol=1e-6)
    vec = x / np.linalg.norm(x.astype(np.float32), axis=1, keepdims=True)
    bank = dict(vec=vec.astype(np.float32), label=np.array([0, 1, 0, 1, 0, 1], np.uint8), proj=np.eye(4, dtype=np.float32))
    p, top = pp.predict(dict(ck, states=[st], k=1, knn_temp=0.1, knn_weight=1.0, power=1.0,
                              prior=np.array([0.5, 0.5])), x, 'cpu', bank)
    assert p.argmax(1).tolist() == [0, 1, 0, 1, 0, 1]
    np.testing.assert_allclose(top, 1, atol=1e-3)
