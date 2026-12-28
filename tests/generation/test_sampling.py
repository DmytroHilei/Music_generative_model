# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Sampling checks (CPU, tiny untrained models): python tests/generation/test_sampling.py  (or pytest tests/)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers import batch, run, tiny  # noqa: E402
from musicar.data.loader import BOS_PITCH, DRUM_PROGRAM, EOS_PITCH, progress_level, remain_level  # noqa: E402
from musicar.generation.sampling import draw, generate, keep_first, prompt_inputs, with_bos  # noqa: E402
from musicar.model.gpt import STREAM_ORDER  # noqa: E402

KW = dict(cuda_graph=False)


def greedy_reference(m, streams, n_new):
    """Greedy decoding with a full forward per note (no cache): the ground truth for top_k=1."""
    out = [s.clone() for s in streams]
    for _ in range(n_new):
        with torch.no_grad():
            h = m.encode(*out)[:, [-1]]
            nxt = m.cascade.sample(h, lambda logits, name: logits[:, -1].argmax(-1, keepdim=True))
        out = [torch.cat([o, nxt[name]], 1) for o, name in zip(out, STREAM_ORDER)]
    return out


def test_greedy_matches_full_forward():
    for kw in (dict(), dict(pos_emb='rope', norm='rmsnorm', mlp='swiglu', qk_norm=True),
               dict(pos_emb='rope', n_head=4, n_kv_head=2)):  # GQA: the cache holds the 2 KV heads
        m = tiny(**kw)
        streams, _, _ = batch(B=2, T=5)
        got = generate(m, *streams, max_new_tokens=30, top_k=1, **KW)
        want = greedy_reference(m, streams, 30)
        assert all(torch.equal(a, b) for a, b in zip(got, want)), kw


def test_length_seconds_matches_full_forward():
    """length_seconds: every note gets the level of length - its onset; cached greedy decoding = a full forward with
    those levels. Refilled windows keep running."""
    m = tiny(pos_emb='rope', n_remain=33)
    torch.nn.init.normal_(m.transformer['cond_remain'].weight)
    streams, _, _ = batch(B=2, T=5)
    got = generate(m, *streams, max_new_tokens=30, top_k=1, length_seconds=[3.0, 40.0], **KW)
    out = [s.clone() for s in streams]
    for _ in range(30):
        onset = out[3].cumsum(1).float() * 0.02
        level = remain_level((torch.tensor([[3.0], [40.0]]) - onset).clamp(min=0), 33)
        with torch.no_grad():
            h = m.encode(*out, remain=level)[:, [-1]]
            nxt = m.cascade.sample(h, lambda logits, name: logits[:, -1].argmax(-1, keepdim=True))
        out = [torch.cat([o, nxt[name]], 1) for o, name in zip(out, STREAM_ORDER)]
    assert all(torch.equal(a, b) for a, b in zip(got, out))
    other = generate(m, *streams, max_new_tokens=30, top_k=1, length_seconds=600.0, **KW)
    assert not all(torch.equal(a, b) for a, b in zip(got, other)), 'the length changes the notes'
    small = tiny(pos_emb='rope', n_remain=33, block_size=32)
    out = generate(small, *streams, max_new_tokens=80, slide=8, length_seconds=10.0, **KW)
    assert all(o.shape == (2, 85) for o in out)


def test_progress_levels_match_full_forward():
    """n_progress models: every note also gets the level of its onset / length_seconds; cached greedy decoding = a
    full forward with the (remain, progress) levels."""
    m = tiny(pos_emb='rope', n_remain=33, n_progress=17)
    torch.nn.init.normal_(m.transformer['cond_remain'].weight)
    torch.nn.init.normal_(m.transformer['cond_progress'].weight)
    streams, _, _ = batch(B=2, T=5)
    got = generate(m, *streams, max_new_tokens=30, top_k=1, length_seconds=[3.0, 40.0], **KW)
    length = torch.tensor([[3.0], [40.0]])
    out = [s.clone() for s in streams]
    for _ in range(30):
        onset = out[3].cumsum(1).float() * 0.02
        level = torch.stack([remain_level((length - onset).clamp(min=0), 33),
                             progress_level(onset, length.expand_as(onset), 17)], -1)
        with torch.no_grad():
            h = m.encode(*out, remain=level)[:, [-1]]
            nxt = m.cascade.sample(h, lambda logits, name: logits[:, -1].argmax(-1, keepdim=True))
        out = [torch.cat([o, nxt[name]], 1) for o, name in zip(out, STREAM_ORDER)]
    assert all(torch.equal(a, b) for a, b in zip(got, out))


def first_eos_onsets(out):
    """Per row: (the onset in seconds of the note before the first EOS, of the one before that) or None."""
    res = []
    for r in range(out[0].size(0)):
        eos = (out[0][r] == EOS_PITCH).nonzero()
        if len(eos) == 0:
            res.append(None)
            continue
        e = int(eos[0])
        onset = out[3][r, :e].cumsum(0).float() * 0.02
        res.append((float(onset[-1]), float(onset[-2]) if e >= 2 else 0.0))
    return res


def test_eos_ramp_and_length_stop():
    """Greedy decoding of an untrained model never picks EOS; with a large eos_ramp or length_stop 1 every row ends
    right after its latest note passes length_seconds (models without the length input too: a time limit)."""
    m = tiny(pitch_size=130, pos_emb='rope')
    streams, _ = with_bos([torch.zeros(3, 0, dtype=torch.long)] * 4)
    plain = generate(m, *streams, max_new_tokens=60, top_k=1, **KW)
    assert all(e is None for e in first_eos_onsets(plain)), 'the untrained model ends by itself'
    for kw in (dict(eos_ramp=1e4), dict(length_stop=1.0)):
        out = generate(m, *streams, max_new_tokens=60, top_k=1, length_seconds=[0.5, 1.0, 2.0], **KW, **kw)
        for (last, before), length in zip(first_eos_onsets(out), (0.5, 1.0, 2.0)):
            assert last >= length > before, (kw, last, before)


def test_eos_floor():
    """A model that would end at once: without eos_floor the rows end within their first notes; with it, no row
    ends before eos_floor x its length (and each still ends soon after)."""
    m = tiny(pitch_size=130, pos_emb='rope')
    boost = 50 * torch.nn.functional.one_hot(torch.tensor(EOS_PITCH), 130).float()  # EOS by far the likeliest pitch
    m.cascade.heads['pitch'].out.register_forward_hook(lambda mod, inp, out: out + boost)
    streams, _ = with_bos([torch.zeros(3, 0, dtype=torch.long)] * 4)
    lengths = [0.5, 1.0, 2.0]
    early = first_eos_onsets(generate(m, *streams, max_new_tokens=200, top_k=1, length_seconds=lengths, **KW))
    assert all(e is not None and e[0] < 0.4 * L for e, L in zip(early, lengths)), early
    out = generate(m, *streams, max_new_tokens=200, top_k=1, length_seconds=lengths, eos_floor=0.85, **KW)
    for e, L in zip(first_eos_onsets(out), lengths):
        assert e is not None and e[0] >= 0.85 * L > e[1], (e, L)


def test_stop_at_end():
    """stop_at_end: generation stops soon after every row has an EOS; each row's notes up to its first EOS are the
    ones of the full run with the same seed, the notes not generated stay 0."""
    m = tiny(pitch_size=130, pos_emb='rope')
    streams, _ = with_bos([torch.zeros(3, 0, dtype=torch.long)] * 4)
    kw = dict(max_new_tokens=300, temperature=1.0, length_seconds=[0.5, 1.0, 2.0], length_stop=1.0, **KW)
    torch.manual_seed(7)
    full = generate(m, *streams, **kw)
    torch.manual_seed(7)
    short = generate(m, *streams, stop_at_end=True, **kw)
    assert all(a.shape == b.shape for a, b in zip(full, short))
    ends = [int((full[0][r] == EOS_PITCH).nonzero()[0]) for r in range(3)]
    assert max(ends) < 250, ends
    for r, e in enumerate(ends):
        assert all(torch.equal(a[r, :e + 1], b[r, :e + 1]) for a, b in zip(full, short)), r
    stop = max(ends) + 16  # checked every notes_every = 16 notes
    assert (short[0][:, stop + 1:] == 0).all() and not (full[0][:, stop + 1:] == 0).all()


def test_top_p_heads():
    """top_p_heads: None = every head (as before); an empty set = no head (as top_p None); a tiny top_p on one head
    makes only that head greedy; a string splits at ',' or '+'; unknown heads raise."""
    m = tiny()
    streams, _, _ = batch(B=4, T=4)

    def run_with(seed, **kw):
        torch.manual_seed(seed)
        return generate(m, *streams, max_new_tokens=24, temperature=1.5, **KW, **kw)
    for a, b in zip(run_with(3, top_p=0.5), run_with(3, top_p=0.5, top_p_heads=None)):
        assert torch.equal(a, b)
    for a, b in zip(run_with(3), run_with(3, top_p=0.5, top_p_heads=())):
        assert torch.equal(a, b)
    # top_p 1e-6 on delta_time only (the cascade's first head): the first new time shift is the argmax given the
    # prompt whatever the seed; the other heads still sample
    one = [run_with(s, top_p=1e-6, top_p_heads='delta_time') for s in (1, 2)]
    order = STREAM_ORDER  # generate returns pitch, velocity, duration, delta_time
    dt, p = order.index('delta_time'), order.index('pitch')
    assert torch.equal(one[0][dt][:, 4], one[1][dt][:, 4])
    assert not torch.equal(one[0][p][:, 4:], one[1][p][:, 4:])
    both = [run_with(s, top_p=1e-6) for s in (1, 2)]  # every head greedy: the same notes for both seeds
    assert all(torch.equal(a, b) for a, b in zip(*both))
    assert torch.equal(run_with(5, top_p=0.5, top_p_heads='pitch+duration')[0],
                       run_with(5, top_p=0.5, top_p_heads=['pitch', 'duration'])[0])
    try:
        run_with(1, top_p=0.5, top_p_heads='pitch,tempo')
        raise AssertionError('accepted an unknown head')
    except AssertionError as e:
        assert 'tempo' in str(e), e


def test_top_p_head_values():
    """'head=value' gives a head its own top_p; with top_p None only the named heads are cut."""
    m = tiny()
    streams, _, _ = batch(B=4, T=4)

    def run_with(seed, **kw):
        torch.manual_seed(seed)
        return generate(m, *streams, max_new_tokens=24, temperature=1.5, **KW, **kw)
    dt, p = STREAM_ORDER.index('delta_time'), STREAM_ORDER.index('pitch')
    one = [run_with(s, top_p_heads='delta_time=1e-6') for s in (1, 2)]  # top_p None: only delta_time is cut
    assert torch.equal(one[0][dt][:, 4], one[1][dt][:, 4]) and not torch.equal(one[0][p][:, 4:], one[1][p][:, 4:])
    # a head's own value wins over top_p; a bare head name takes top_p
    for a, b in zip(run_with(6, top_p=0.5, top_p_heads='pitch=0.5,duration'), run_with(6, top_p=0.5,
                                                                                       top_p_heads='pitch,duration')):
        assert torch.equal(a, b)


def test_runaway_guard():
    """runaway_nps: off when never reached (the same notes as without it); on a row forced dense (dt_bias -6 favours
    the shortest gaps) it thins the notes after the 32nd; it runs with guidance (target_nps does not)."""
    m = tiny(n_styles=4)
    torch.nn.init.normal_(m.transformer['style'].weight)
    streams, _, _ = batch(B=4, T=4)

    def run_with(seed, **kw):
        torch.manual_seed(seed)
        return generate(m, *streams, max_new_tokens=160, temperature=1.0, **KW, **kw)
    for a, b in zip(run_with(2), run_with(2, runaway_nps=1e9)):
        assert torch.equal(a, b)
    dt = STREAM_ORDER.index('delta_time')

    def late_secs(res):  # seconds covered by the notes after the guard starts (32 new notes in), summed over rows
        return float(res[dt][:, 4 + 48:].sum()) * 0.02
    dense = run_with(3, dt_bias=-6.0)
    guarded = run_with(3, dt_bias=-6.0, runaway_nps=5.0)
    assert late_secs(guarded) > 2 * late_secs(dense) + 0.1, (late_secs(dense), late_secs(guarded))
    assert torch.equal(dense[dt][:, :4 + 32], guarded[dt][:, :4 + 32]), 'the first 32 new notes are untouched'
    g = run_with(3, style=2, cfg_scale=3.0, dt_bias=-6.0, runaway_nps=5.0)
    assert late_secs(g) > late_secs(run_with(3, style=2, cfg_scale=3.0, dt_bias=-6.0))


def test_past_block_size_refills():
    m = tiny(block_size=32)
    streams, _, _ = batch(B=2, T=4)
    out = generate(m, *streams, max_new_tokens=80, slide=8, anchor=2, **KW)
    assert all(o.shape == (2, 84) for o in out)
    assert all(torch.equal(o[:, :4], s) for o, s in zip(out, streams)), 'the prompt is kept'


def test_special_tokens():
    m = tiny(pitch_size=130)
    with torch.no_grad():  # make BOS and EOS the likeliest pitches
        m.cascade.heads['pitch'].out.weight[BOS_PITCH:] = 0
        m.cascade.heads['pitch'].out.bias = None
        m.cascade.heads['pitch'].out.weight[BOS_PITCH:] += 3 * m.cascade.heads['pitch'].out.weight[:BOS_PITCH].std()
    start = [torch.full((4, 1), BOS_PITCH)] + [torch.zeros(4, 1, dtype=torch.long)] * 3
    torch.manual_seed(0)
    pitch = generate(m, *start, max_new_tokens=40, min_new=10, temperature=1.0, **KW)[0][:, 1:]
    assert not (pitch == BOS_PITCH).any(), 'BOS is never sampled'
    assert not (pitch[:, :10] == EOS_PITCH).any(), 'no EOS before min_new'


def test_programs():
    m = tiny(n_programs=129)
    streams, program, _ = batch(B=2, T=4, n_programs=129)
    out = generate(m, *streams, max_new_tokens=20, program=33, programs=program, return_programs=True, **KW)
    assert torch.all(out[4][:, 4:] == 33) and torch.equal(out[4][:, :4], program)
    allowed = [0, 33, DRUM_PROGRAM]
    out = generate(m, *streams, max_new_tokens=40, program=None, programs=program, allowed_programs=allowed,
                   return_programs=True, temperature=1.0, **KW)
    assert set(out[4][:, 4:].unique().tolist()) <= set(allowed)
    # with guidance the mask goes on after the mix (masked logits in both halves would give NaN)
    m = tiny(n_programs=129, n_styles=4)
    torch.nn.init.normal_(m.transformer['style'].weight)
    out = generate(m, *streams, max_new_tokens=40, program=None, programs=program, allowed_programs=allowed,
                   return_programs=True, temperature=1.0, style=2, cfg_scale=3.0, **KW)
    assert set(out[4][:, 4:].unique().tolist()) <= set(allowed)


def test_drum_durations_zero():
    # drum notes are trained with duration 0 as input: sampled drums and prompt drums both get it
    m = tiny(n_programs=129)
    streams, program, _ = batch(B=2, T=4, n_programs=129)
    program[:, 1] = DRUM_PROGRAM
    streams[2][:, 1] = 7
    torch.manual_seed(0)
    out = generate(m, *streams, max_new_tokens=60, program=None, programs=program, allowed_programs=[0, DRUM_PROGRAM],
                   return_programs=True, temperature=1.0, **KW)
    drums = out[4] == DRUM_PROGRAM
    assert drums[:, 4:].any() and (~drums[:, 4:]).any()
    assert torch.all(out[2][drums] == 0) and torch.all(out[2][:, 1] == 0)
    assert (out[2][:, 4:][~drums[:, 4:]] != 0).any(), 'other instruments keep their sampled durations'


def test_dt_bias_and_density_target():
    m = tiny()
    streams, _, _ = batch(B=4, T=4)
    torch.manual_seed(0)
    slow = generate(m, *streams, max_new_tokens=60, dt_bias=3.0, **KW)[3][:, 4:].float().mean()
    torch.manual_seed(0)
    fast = generate(m, *streams, max_new_tokens=60, dt_bias=-1.0, **KW)[3][:, 4:].float().mean()
    assert slow > 2 * fast, (slow, fast)
    torch.manual_seed(0)
    out = generate(m, *streams, max_new_tokens=200, target_nps=[2.0, 2.0, 50.0, 50.0], **KW)[3][:, -64:]
    nps = 64 / (out.sum(1).float() * 0.02).clamp(min=1e-3)
    assert nps[:2].max() < nps[2:].min(), nps


def test_style_guidance():
    m = tiny(n_styles=4)
    torch.nn.init.normal_(m.transformer['style'].weight)
    streams, _, _ = batch(B=2, T=4)
    torch.manual_seed(0)
    a = generate(m, *streams, max_new_tokens=20, style=2, **KW)
    torch.manual_seed(0)
    b = generate(m, *streams, max_new_tokens=20, style=2, cfg_scale=1.0, **KW)
    assert all(torch.equal(x, y) for x, y in zip(a, b)), 'cfg_scale 1 = plain conditional sampling'
    g = generate(m, *streams, max_new_tokens=20, style=2, cfg_scale=3.0, top_p=0.9, **KW)
    assert g[0].shape == (2, 24)


def test_guidance_tables():
    """Attribute tables (n_tab) under guidance: the conditional rows get the caption's tables, the unconditional rows zeros
    ('unknown'), in the prefill and in every step; without guidance every row gets them; cfg_scale 1 = no guidance."""
    m = tiny(n_tab=5, n_styles=4)
    torch.nn.init.normal_([p for n, p in m.named_parameters() if 'tab' in n][0])
    streams, _, _ = batch(B=2, T=4)
    v = torch.tensor([[0.0, 1.0, 0.0, 0.5, 0.5]])
    seen, encode = [], m.encode

    def spy(*a, tab=None, **kw):
        seen.append(tab.clone())
        return encode(*a, tab=tab, **kw)
    m.encode = spy
    out = {}
    for scale in (None, 1.0, 3.0):
        seen.clear()
        torch.manual_seed(0)
        out[scale] = generate(m, *streams, max_new_tokens=6, style=2, tab=v, **({} if scale is None else {'cfg_scale': scale}), **KW)
        assert len(seen) >= 6
        for tab in seen:
            assert torch.equal(tab[:2], v.expand(2, -1)), scale
            assert len(tab) == (4 if scale == 3.0 else 2) and not tab[2:].any(), scale
    assert all(torch.equal(x, y) for x, y in zip(out[None], out[1.0]))
    m.encode = encode
    a, b = [generate(m, *streams, max_new_tokens=6, top_k=1, style=2, tab=x, cfg_scale=3.0, **KW) for x in (v, 0 * v)]
    assert not all(torch.equal(x, y) for x, y in zip(a, b)), 'the tables steer the guided rows'


def test_prompt_helpers():
    streams = tuple(torch.ones(2, 3, dtype=torch.long) for _ in range(4))
    s, p = with_bos(streams, torch.full((2, 3), 33))
    assert s[0][:, 0].tolist() == [BOS_PITCH] * 2 and all(t[:, 0].sum() == 0 for t in s[1:]) and p[:, 0].sum() == 0
    tokens = torch.ones(2, 3, 4, dtype=torch.long)
    s, p, cond = prompt_inputs(tiny(), tokens, None)
    assert s[0].shape == (2, 3) and cond is None, 'no BOS for a model without special tokens'
    s, p, cond = prompt_inputs(tiny(pitch_size=130, n_programs=129, cond_inst=True), tokens,
                               torch.full((2, 3), 33), band=True)
    assert s[0].shape == (2, 4) and cond[0][:, 33].tolist() == [1.0, 1.0] and cond[1].sum() == 0


def _prefix_model():
    m = tiny(text_dim=8, text_prefix=4, pitch_size=130, pos_emb='rope')
    torch.nn.init.normal_(m.transformer['text_prefix'].gate)
    torch.nn.init.normal_(m.transformer['text_prefix'].null)
    return m


def test_draw_is_multinomial():
    """draw: torch.multinomial's values for the same seed; invalid probabilities raise in generate."""
    probs = torch.softmax(torch.randn(64, 130) * 3, -1)
    probs[:, ::3] = 0
    for seed in range(5):
        torch.manual_seed(seed)
        want = torch.multinomial(probs, 1)
        torch.manual_seed(seed)
        value, score = draw(probs)
        assert torch.equal(value, want) and (score > 0).all()
    m = tiny()
    streams, _, _ = batch(B=2, T=4)
    for bad in (float('nan'), -float('inf')):  # NaN logits; no value left
        head = m.cascade.heads['pitch'].forward
        m.cascade.heads['pitch'].forward = lambda z: torch.full_like(head(z), bad)
        for kw in (dict(), dict(on_notes=lambda a, notes: None, notes_every=4)):
            try:
                generate(m, *streams, max_new_tokens=8, **KW, **kw)
                raise AssertionError('invalid probabilities went through')
            except RuntimeError as e:
                assert 'invalid probabilities' in str(e)
        m.cascade.heads['pitch'].forward = head


def test_guidance_schedule():
    """guidance_scale: constant, a step (the opening only), an anneal and a warm-up."""
    from musicar.generation.sampling import guidance_scale
    assert [guidance_scale(i, 2.0) for i in range(3)] == [2.0, 2.0, 2.0]
    assert [guidance_scale(i, 3.0, 2, 1.0) for i in range(4)] == [3.0, 3.0, 1.0, 1.0]
    assert [guidance_scale(i, 3.0, 4, 1.0, True) for i in range(6)] == [3.0, 2.5, 2.0, 1.5, 1.0, 1.0]
    assert [guidance_scale(i, 1.0, 2, 3.0, True) for i in range(4)] == [1.0, 2.0, 3.0, 3.0]


def test_min_p_filter():
    from musicar.generation.sampling import min_p_filter
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    kept = min_p_filter(logits, 0.25).isfinite()
    assert kept.tolist() == [[True, True, True, False]]  # 0.15 >= 0.125, 0.05 < 0.125
    assert min_p_filter(logits, 1.0).isfinite().tolist() == [[True, False, False, False]]
    assert torch.equal(min_p_filter(logits, 0.0), logits)


def test_cfg_schedule_and_min_p_in_generate():
    """cfg_notes: the first notes of the step schedule are those of constant guidance, the rest those of no guidance
    (greedy, so the paths are comparable while they share a prefix); a warm-up with cfg_scale 1 still runs guided;
    min_p 1 equals greedy."""
    m = _prefix_model()
    streams, _, _ = batch(B=2, T=1)
    streams[0][:] = BOS_PITCH
    text = torch.randn(3, 8)
    kw = dict(top_k=1, text=text, **KW)
    const = generate(m, *streams, max_new_tokens=12, cfg_scale=3.0, **kw)
    plain = generate(m, *streams, max_new_tokens=12, **kw)
    sched = generate(m, *streams, max_new_tokens=12, cfg_scale=3.0, cfg_notes=5, **kw)
    assert all(torch.equal(a[:, :6], b[:, :6]) for a, b in zip(sched, const)), 'the opening follows cfg 3'
    assert not all(torch.equal(a, b) for a, b in zip(const, plain)), 'guidance changes the notes'
    # after the step the scale is 1: the next note is what no guidance picks given the same prefix
    with torch.no_grad():
        h = m.encode(*(t[:, :6] for t in sched), text=text.expand(2, 3, 8))[:, [-1]]
        nxt = m.cascade.sample(h, lambda logits, name: logits[:, -1].argmax(-1, keepdim=True))
    assert all(torch.equal(nxt[name], t[:, 6:7]) for name, t in zip(STREAM_ORDER, sched))
    warm = generate(m, *streams, max_new_tokens=12, cfg_scale=1.0, cfg_notes=4, cfg_end=3.0, cfg_linear=True, **kw)
    assert all(o.shape == (2, 13) for o in warm)
    assert not all(torch.equal(a, b) for a, b in zip(warm, plain)), 'a warm-up to 3 is guided'
    minp = generate(m, *streams, max_new_tokens=12, min_p=1.0, text=text, **KW)
    assert all(torch.equal(a, b) for a, b in zip(minp, plain)), 'min_p 1 keeps only the top value'


def test_guidance_rows_dropped():
    """Once the schedule ends at scale 1 the unconditional rows leave the batch, and the notes stay those of both rows
    run to the end (cfg_end a hair above 1 keeps them): caption prefix, section captions in both modes, style,
    instruments, length, refilled windows. Guidance that never ends, or a cfg_section, keeps every row."""
    prefix = dict(pos_emb='rope', text_dim=8, text_prefix=3)
    sec = dict(prefix, section_len=8, section_slots=2)
    states = torch.randn(1, 3, 8)
    cases = {
        'prefix': (prefix, dict(text=states)),
        'refill': (dict(prefix, block_size=16), dict(text=states, slide=4)),
        'length': (dict(prefix, n_remain=33, n_programs=129, pitch_size=130),
                   dict(text=states, length_seconds=20.0, program=None, return_programs=True, stop_at_end=True)),
        'sections': (sec, dict(text=states, sections=torch.randn(3, 1, 4, 8))),
        'xattn': (dict(sec, section_mode='xattn'), dict(text=states, sections=torch.randn(3, 1, 4, 8))),
        'style': (dict(n_styles=4), dict(style=[1, 2]))}
    for name, (model_kw, kw) in cases.items():
        m = tiny(**model_kw)
        for k, p in m.named_parameters():  # the zero-init conditioning paths must matter
            if any(w in k for w in ('gate', 'null', 'style', 'cond_remain')):
                torch.nn.init.normal_(p, std=0.5)
        streams, _, _ = batch(B=2, T=4)
        rows, encode = [], m.encode

        def spy(pitch, *a, **k):
            rows.append(pitch.size(0))
            return encode(pitch, *a, **k)
        m.encode = spy

        def go(**extra):
            rows.clear()
            torch.manual_seed(3)
            return generate(m, *streams, max_new_tokens=30, temperature=1.0, **{'cfg_scale': 3.0, 'cfg_notes': 6, **kw},
                            **extra, **KW), list(rows)
        got, used = go()
        both, kept = go(cfg_end=1.0 + 1e-9)
        assert all(torch.equal(a, b) for a, b in zip(got, both)), name
        assert set(kept) == {4} and used[:7] == [4] * 7 and set(used[7:]) == {2}, (name, used)  # prefill + 6 notes
        assert set(go(cfg_end=2.0)[1]) == {4}, name
    m, streams = tiny(**sec), batch(B=1, T=4)[0]
    generate(m, *streams, max_new_tokens=12, text=states, sections=torch.randn(2, 1, 4, 8), cfg_scale=2.0, cfg_section=3.0,
             cfg_notes=4, **KW)


if __name__ == '__main__':
    run(globals())


def test_tempo_lock():
    """tempo_lock: off without a bpm or a strength; on, every onset of new notes 2..tempo_notes lands on the grid
    (125 bpm in 16ths = 0.12 s = 6 bins of 20 ms, one bpm per row works too); later notes are free; with guidance."""
    m = tiny(n_styles=4)
    torch.nn.init.normal_(m.transformer['style'].weight)
    streams, _, _ = batch(B=4, T=4)
    dt = STREAM_ORDER.index('delta_time')

    def run_with(seed, **kw):
        torch.manual_seed(seed)
        return generate(m, *streams, max_new_tokens=48, temperature=1.0, **KW, **kw)
    base = run_with(1)
    for kw in (dict(tempo_bpm=125.0), dict(tempo_lock=5.0)):
        assert all(torch.equal(a, b) for a, b in zip(base, run_with(1, **kw))), kw
    assert not (base[dt][:, 5:34].cumsum(1) % 6 == 0).all()
    locked = run_with(1, tempo_bpm=125.0, tempo_lock=50.0, tempo_notes=30)
    assert (locked[dt][:, 5:34].cumsum(1) % 6 == 0).all()  # new notes 1..29 (0 = the origin)
    assert not (locked[dt][:, 5:52].cumsum(1) % 6 == 0).all()  # free after 30 new notes
    rows = run_with(1, tempo_bpm=torch.tensor([125.0, 150.0, 125.0, 150.0]), tempo_lock=50.0, tempo_notes=30)
    grid = torch.tensor([6, 5, 6, 5])[:, None]
    assert (rows[dt][:, 5:34].cumsum(1) % grid == 0).all()
    g = run_with(1, style=2, cfg_scale=3.0, tempo_bpm=125.0, tempo_lock=50.0, tempo_notes=30)
    assert (g[dt][:, 5:34].cumsum(1) % 6 == 0).all()


def test_program_push():
    """program_push: off at 0; on, every pushed family reaches push_until notes early and the push stops there (the
    rest is not all pushed families); with guidance."""
    m = tiny(n_programs=129, n_styles=4)
    streams, program, _ = batch(B=4, T=4, n_programs=129)

    def run_with(seed, **kw):
        torch.manual_seed(seed)
        return generate(m, *streams, max_new_tokens=48, program=None, programs=program, return_programs=True,
                        temperature=1.0, **KW, **kw)
    base = run_with(1)
    assert all(torch.equal(a, b) for a, b in zip(base, run_with(1, push_programs=[{40}], program_push=0.0)))
    fams = [{40, 41}, {DRUM_PROGRAM}]
    pushed = run_with(1, push_programs=fams, program_push=30.0, push_notes=48, push_until=4)
    prog = pushed[-1][:, 4:]
    in40, drums = torch.isin(prog, torch.tensor([40, 41])), prog == DRUM_PROGRAM
    assert (in40[:, :16].sum(1) >= 4).all() and (drums[:, :16].sum(1) >= 4).all()
    assert not (in40 | drums).all()
    assert ((base[-1][:, 4:] == DRUM_PROGRAM).sum(1) < 4).any()  # not what the model does anyway
    short = run_with(1, push_programs=fams, program_push=30.0, push_notes=2)  # the push covers 2 notes only
    assert not ((torch.isin(short[-1][:, 4:], torch.tensor([40, 41])).sum(1) >= 4)
                & ((short[-1][:, 4:] == DRUM_PROGRAM).sum(1) >= 4)).all()
    g = run_with(1, style=2, cfg_scale=3.0, push_programs=fams, program_push=30.0)
    assert (torch.isin(g[-1][:, 4:20], torch.tensor([40, 41])).sum(1) >= 4).all()


def test_keep_first():
    """keep_first: value 0 keeps its probability, the others follow logits - pen and share the rest; -inf stays."""
    g = torch.Generator().manual_seed(0)
    logits, pen = torch.randn(3, 9, generator=g) * 3, torch.rand(3, 9, generator=g) * 10
    logits[1, 4] = -float('Inf')
    out = keep_first(logits, pen)
    p, q = logits.softmax(-1), out.softmax(-1)
    assert torch.allclose(q[:, 0], p[:, 0], atol=1e-6) and torch.allclose(q.sum(-1), torch.ones(3))
    want = (logits[:, 1:] - pen[:, 1:]).softmax(-1) * (1 - p[:, :1])
    assert torch.allclose(q[:, 1:], want, atol=1e-6) and q[1, 4] == 0
    assert torch.equal(keep_first(logits, torch.zeros_like(pen)).softmax(-1).argmax(-1), logits.argmax(-1))


def test_tempo_beat():
    """tempo_beat: a strong beat weight puts every new onset of the locked span on a beat (125 bpm: 24 bins)."""
    m = tiny()
    streams, _, _ = batch(B=4, T=4)
    dt = STREAM_ORDER.index('delta_time')
    torch.manual_seed(1)
    out = generate(m, *streams, max_new_tokens=40, temperature=1.0, tempo_bpm=125.0, tempo_lock=50.0,
                   tempo_beat=50.0, tempo_notes=30, **KW)
    assert (out[dt][:, 5:34].cumsum(1) % 24 == 0).all()
    torch.manual_seed(1)
    no_beat = generate(m, *streams, max_new_tokens=40, temperature=1.0, tempo_bpm=125.0, tempo_lock=50.0,
                       tempo_notes=30, **KW)
    assert not (no_beat[dt][:, 5:34].cumsum(1) % 24 == 0).all()


def test_steering_per_row():
    """One tempo, instrument push and instrument mask per row: every row gets its own; a row with tempo 0, no families or a
    None mask keeps the notes of the unsteered run (same seed); shared lists give what the same list per row gives."""
    m = tiny(n_programs=129)
    streams, program, _ = batch(B=4, T=4, n_programs=129)
    dt = STREAM_ORDER.index('delta_time')

    def run_with(**kw):
        torch.manual_seed(1)
        return generate(m, *streams, max_new_tokens=40, program=None, programs=program, return_programs=True,
                        temperature=1.0, **KW, **kw)
    same = lambda a, b, r: all(torch.equal(x[r], y[r]) for x, y in zip(a, b))  # noqa: E731
    base = run_with()
    rows = run_with(tempo_bpm=[125.0, 0.0, 150.0, 0.0], tempo_lock=50.0, tempo_notes=30)
    assert (rows[dt][0, 5:34].cumsum(0) % 6 == 0).all() and (rows[dt][2, 5:34].cumsum(0) % 5 == 0).all()
    assert same(base, rows, 1) and same(base, rows, 3) and not same(base, rows, 0)
    push = run_with(push_programs=[[{40, 41}], [], [{DRUM_PROGRAM}, {0}], []], program_push=30.0)
    prog = push[-1][:, 4:20]
    assert torch.isin(prog[0], torch.tensor([40, 41])).sum() >= 4 and (prog[2] == DRUM_PROGRAM).sum() >= 4
    assert (prog[2] == 0).sum() >= 4 and same(base, push, 1) and same(base, push, 3)
    fams = [{40, 41}, {DRUM_PROGRAM}]
    a, b = (run_with(push_programs=f, program_push=30.0) for f in (fams, [fams] * 4))
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    masked = run_with(allowed_programs=[[0], None, [40, DRUM_PROGRAM], None])
    assert (masked[-1][0, 4:] == 0).all() and torch.isin(masked[-1][2, 4:], torch.tensor([40, DRUM_PROGRAM])).all()
    assert same(base, masked, 1) and same(base, masked, 3)
    a, b = run_with(allowed_programs=[0, 40]), run_with(allowed_programs=[[0, 40]] * 4)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_push_from():
    """push_from: the notes before it are the unpushed run's (same seed), the push starts there."""
    m = tiny(n_programs=129)
    streams, program, _ = batch(B=4, T=4, n_programs=129)

    def run_with(**kw):
        torch.manual_seed(1)
        return generate(m, *streams, max_new_tokens=40, program=None, programs=program, return_programs=True,
                        temperature=1.0, **KW, **kw)
    base = run_with()
    late = run_with(push_programs=[{DRUM_PROGRAM}], program_push=30.0, push_from=8)
    assert all(torch.equal(a[:, :4 + 8], b[:, :4 + 8]) for a, b in zip(base, late))
    assert ((late[-1][:, 4:4 + 20] == DRUM_PROGRAM).sum(1) >= 4).all()  # counted from the first new note
    assert (late[-1][:, 4 + 8] == DRUM_PROGRAM).all()  # pushed from note 8 on


def test_first_gap_and_max_gap():
    """first_gap caps the first new note's time shift in rows whose prompt ends with BOS only; max_gap caps every new
    time shift; both off by default. dt_bias +6 makes the tiny model prefer the longest gaps."""
    m = tiny(pitch_size=130)
    streams, _, _ = batch(B=4, T=4)
    dt = STREAM_ORDER.index('delta_time')
    bos = [s.clone() for s in streams]
    bos[0][:2, -1] = BOS_PITCH  # rows 0 and 1 end with the start token

    def run_with(s, **kw):
        torch.manual_seed(2)
        return generate(m, *s, max_new_tokens=40, temperature=1.0, dt_bias=6.0, **KW, **kw)
    free = run_with(bos)
    assert (free[dt][:, 4] > 50).any()  # without a cap the first gap runs long
    capped = run_with(bos, first_gap=1.0)  # 1 s = 50 bins
    assert (capped[dt][:2, 4] <= 50).all()
    assert torch.equal(capped[dt][2:, 4], free[dt][2:, 4])  # rows without BOS: untouched
    every = run_with(bos, max_gap=2.0)  # 100 bins
    assert (every[dt][:, 4:] <= 100).all() and (free[dt][:, 4:] > 100).any()


def test_guard_gap_tent():
    """The runaway guard's push peaks at guard_gap: forced dense rows thin out without long silences."""
    m = tiny(n_styles=4)
    streams, _, _ = batch(B=4, T=4)
    dt = STREAM_ORDER.index('delta_time')
    torch.manual_seed(3)
    g = generate(m, *streams, max_new_tokens=200, temperature=1.0, dt_bias=-6.0, runaway_nps=5.0, **KW)
    late = g[dt][:, 4 + 64:].float() * 0.02
    assert late.mean() > 0.1  # thinned: far above the forced near-zero gaps
    assert (late > 4.0).float().mean() < 0.02, (late > 4.0).float().mean()  # no long silences
