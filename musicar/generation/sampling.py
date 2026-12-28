# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Sampling from a GPT: batched generation with a KV cache and a CUDA-graph one-note step."""

import numbers
import re

import torch
from torch.nn import functional as F

from musicar.data.loader import BOS_PITCH, DRUM_PROGRAM, EOS_PITCH, progress_level, remain_level, window_conditions
from musicar.generation.repetition import PitchClassPenalty, RepeatPenalty
from musicar.model.gpt import CASCADE_ORDER_PROGRAMS, KVCache, STREAM_ORDER

# one side stream per device for the CUDA-graph warm-up and capture: cuBLAS keeps a workspace for every
# stream it has run on (~32 MB each, never freed), so a new stream per call grew the memory of every evaluation
_SIDE_STREAMS = {}



def with_bos(streams, programs=None):
    """A BOS note (pitch BOS_PITCH, other attributes 0, instrument 0) in front of every row of 4 prompt streams
    (B, T), T may be 0, and of their programs (B, T) if given. Returns (streams, programs)."""
    rows = streams[0].size(0)
    bos = [streams[0].new_full((rows, 1), BOS_PITCH if j == 0 else 0) for j in range(4)]
    streams = tuple(torch.cat([b, s], 1) for b, s in zip(bos, streams))
    return streams, None if programs is None else torch.cat([programs.new_zeros(rows, 1), programs], 1)


def prompt_inputs(model, tokens, programs, band=False, density=False):
    """generate()'s inputs for prompt rows: tokens (B, T, 4) and programs (B, T) on the model's device -> (4 streams,
    programs, cond). Models with BOS/EOS get BOS in front (the prompts start at their piece's beginning). Conditioned
    models (cond_inst / n_density) get the prompt's own instrument set if `band` and its density level if `density`,
    else 'none'; cond is None for unconditioned models."""
    cfg = model.config
    streams = tuple(tokens[:, :, j] for j in range(4))
    if cfg.pitch_size > BOS_PITCH:
        streams, programs = with_bos(streams, programs)
    if not (cfg.cond_inst or cfg.n_density):
        return streams, programs, None
    inst, dens = window_conditions(streams[0], streams[3], programs, cfg.n_programs, cfg.n_density or 16)
    return streams, programs, (inst if band else torch.zeros_like(inst), dens if density else torch.zeros_like(dens))


def guidance_scale(i, cfg_scale, cfg_notes=0, cfg_end=1.0, cfg_linear=False):
    """The guidance scale for new note i (0 = the first generated note) under the schedule: cfg_notes 0 = cfg_scale
    throughout; else cfg_scale for the first cfg_notes notes and cfg_end after (a step: guidance on the opening only,
    TokenSynth), or with cfg_linear a straight line from cfg_scale at note 0 to cfg_end at note cfg_notes (an anneal
    like MAGNeT's, or a warm-up like Aria's when cfg_end > cfg_scale)."""
    if not cfg_notes:
        return cfg_scale
    if cfg_linear:
        return cfg_scale + (cfg_end - cfg_scale) * min(1.0, i / cfg_notes)
    return cfg_scale if i < cfg_notes else cfg_end


def keep_first(logits, pen):
    """(B, V) logits minus pen on values 1.. only, renormalized so value 0 keeps its probability (log-probabilities
    out): the tempo lock reshapes when the next onset comes without changing the odds of a chord note (shift 0)."""
    logp0 = F.log_softmax(logits, dim=-1)[:, :1]
    rest = F.log_softmax(logits[:, 1:] - pen[:, 1:], dim=-1) + torch.log(-torch.expm1(logp0))
    return torch.cat([logp0, torch.nan_to_num(rest, nan=-float('inf'), neginf=-float('inf'))], dim=-1)


def min_p_filter(logits, min_p):
    """min-p truncation (Nguyen et al. 2024): values whose probability is below min_p x the largest one are dropped
    (-inf), on tempered logits before the softmax."""
    probs = F.softmax(logits, dim=-1)
    keep = probs >= min_p * probs.max(dim=-1, keepdim=True).values
    return logits.masked_fill(~keep, -float('Inf'))


def draw(probs):
    """One value per row of probs (B, V): (values (B, 1), scores (B, 1)). torch.multinomial's own draw for one sample,
    with the same random numbers (argmax of p / Exp(1) noise), without its two checks: those take 9 of its 12 GPU
    kernels. A score is > 0 unless the row had a NaN or no value left (valid_draws)."""
    score, value = (probs / torch.empty_like(probs).exponential_()).max(dim=-1, keepdim=True)
    return value, score


def valid_draws(worst):
    """Raise if a draw had invalid probabilities. worst: the lowest score so far (NaN stays NaN); waits for the GPU."""
    if not bool(worst > 0):
        raise RuntimeError('sampling: a head has invalid probabilities (NaN, or no value left to choose)')


@torch.no_grad()
def generate(model, pitch, velocity, duration, delta_time, max_new_tokens, temperature=0.85, top_k=None,
             anchor=0, slide=None, progress=None, dt_bias=0.0, target_nps=None, dt_seconds=0.02,
             cuda_graph=True, style=None, min_new=0, program=0, top_p=None, cfg_scale=1.0,
             eos_t1=False, programs=None, allowed_programs=None, return_programs=False, program_temperature=None,
             cond=None, text=None, sections=None, text_neg=None, sections_neg=None, cfg_section=None,
             cfg_boost=0.0, cfg_boost_notes=32, length_seconds=None, eos_ramp=0.0, length_stop=0.0, eos_floor=0.0,
             dry_multiplier=0.0, dry_base=1.15, dry_allowed=16, dry_key='notes', cfg_notes=0, cfg_end=1.0,
             cfg_linear=False, min_p=None, on_notes=None, notes_every=16, hold=None, hold_at=None,
             stop_at_end=False, top_p_heads=None, runaway_nps=None, tempo_bpm=None, tempo_lock=0.0, tempo_notes=64,
             tempo_div=4, tempo_beat=0.0, push_programs=None, program_push=0.0, push_notes=128, push_until=4,
             push_from=0, first_gap=None, max_gap=None, guard_gap=1.0, tab=None):
    """
    tab (n_tab models, pilot A4): (B, n_tab) attribute vector of each row (e.g. a requested key), added at every
    position as in training; None = every attribute unknown. With guidance the unconditional rows get zeros.
    Batched sampling (B rows, same prompt length) with a preallocated KV cache: each new note costs one position
    through the model, not a full re-run. On CUDA the one-note transformer step is captured once as a CUDA graph
    and replayed (cuda_graph=True), which removes the per-kernel launch cost that dominates small-batch decode.
    Positions are learned up to block_size, so the window can't roll one note at a time with a cache (every
    cached position would shift). When the cache is full it is refilled from a shorter window, making room
    for `slide` new notes (default block_size // 4, so the context stays between 3/4 and all of block_size).
    anchor > 0 (optional, off by default): the first `anchor` notes of the sequence (e.g. the prompt's theme)
    stay pinned at the start of every refilled window, in front of the most recent notes.
    progress: optional callback(n_generated) after every note (e.g. a jobstatus.JobStatus update).
    on_notes: optional callback(a, notes) every notes_every new notes and after the last one: notes a..n-1 of the asked
      rows (prompt included, so the first call starts at 0) as CPU tensors (pitch, velocity, duration, delta_time,
      program), each (B, n - a); notes after a row's EOS are junk, as in the output. Each call waits for the GPU once;
      an exception raised in it stops the generation (a cancel). Returning True stops it too, keeping the output
      (every row has ended): the notes not generated stay 0.
    stop_at_end: models with EOS, without on_notes: stop once every asked row has an EOS (checked every notes_every
      notes, one GPU wait each); the notes not generated stay 0, the notes before each row's EOS are the same.
    Density control (no retraining; only the delta_time head is touched, every other choice stays the model's):
      dt_bias: fixed logit bias b * log(max(bin, 1)) on delta_time; b > 0 favours longer gaps = fewer notes/s.
      target_nps: notes per second to track (a float, or one per row). A controller nudges each row's bias after
        every note from the density of its last 64 notes, starting at dt_bias. dt_seconds = seconds per bin.
    style: (B,) style ids (models with n_styles; 0 = none/unconditional).
    program: models with n_programs: an int = every new note is played by this instrument (0 = piano) and its
      head isn't sampled; None = the instrument head is sampled per note (dt -> instrument -> pitch -> ...).
    programs: (B, T) instruments of the prompt notes (default: all `program`, or 0 when sampling).
    allowed_programs: with program=None, only these instruments can be sampled (e.g. [0, 33, 128]); or one such list per
      row, None = every instrument.
    return_programs: also return the (B, T) instrument of every note as a fifth tensor.
    cond: models with cond_inst / n_density: (instrument multi-hot (B, n_programs), density level (B,)), see
      window_conditions; None = 'none' for both.
    program_temperature: temperature of the instrument head only (default: temperature). Lower = fewer switches to
      new instruments; at 0.9 the instrument choice drifted to dozens of rare instruments.
    top_p: nucleus sampling, keep the smallest set of values whose probability reaches top_p (after top_k).
    top_p_heads: the heads top_p applies to (names from CASCADE_ORDER_PROGRAMS: delta_time, program, pitch, duration,
      velocity); None = all. Cutting the time-shift tail drops the rare long gaps (denser pieces), cutting the
      instrument tail drops rarely chosen instruments, named ones included. A string is split at ',' or '+'; an
      entry 'head=value' gives that head its own top_p (e.g. 'program,pitch,delta_time=0.98').
    runaway_nps: a runaway guard (works with guidance): from the 32nd new note on, a row whose last 64 new notes run
      faster than this many notes per second gets a growing delta_time bias toward longer gaps (the target_nps
      controller, one-sided: never below dt_bias), which decays once it is back under. None = off. 40 = caption_match's
      runaway line; real songs rarely pass it, so ordinary and fast pieces are left alone. The guard's bias favours gaps
      up to guard_gap seconds and disfavours longer ones (a tent in log(bin) peaking at guard_gap): with the plain
      log(bin) shape it grew all the way to 10 s and left silences of up to 10 s in 14% of pieces (musicar 0.3.9).
    first_gap: the longest time shift (seconds) of the first new note in rows whose prompt ends with BOS (None = any):
      from the start token the model often opens with a near-maximal rest (~10 s; training files that start late).
    max_gap: the longest time shift (seconds) of any new note (None = any): a ceiling on silences between notes.
    tempo_bpm / tempo_lock: a tempo lock. For new notes 2..tempo_notes (0 = all), every time-shift value whose onset
      would land off the grid of tempo_div steps per beat at tempo_bpm (a float, or one per row; counted from the
      first new note's onset) loses up to tempo_lock in logits: tempo_lock * (2 * distance to the grid / step)^2, 0 on
      the grid and tempo_lock halfway. Time shift 0 (a chord note) keeps the model's own probability: the lock moves
      mass only among the shifts > 0, so it picks when the next onset comes, not whether the note joins the chord
      (penalizing the others alone made shift 0 the way out: chords of hundreds of notes). tempo_beat: grid points
      off the beat lose this much more (the 8th offbeat half of it), so notes group in beats of tempo_bpm rather than
      in 3-step figures that sound 2/3 as fast. The opening sets the tempo, the model keeps it from its own context.
      tempo_lock 0 or tempo_bpm None = off; a row whose tempo is 0 is not locked.
    push_programs / program_push: an instrument push. push_programs = the families a caption names (iterables of
      program numbers, e.g. all 8 guitars, {128} = drums), or one such list per row; while a family has fewer than
      push_until real notes, its programs get +program_push on the instrument head, for new notes push_from..push_notes
      - 1 (notes are counted from the first; push_from > 0 leaves the guided opening, where the key is set, to the
      caption). Once a family has played, it is left to the model. program_push 0 = off; needs a multi-instrument model.
    text: models with text_dim: caption vectors (text_dim,) or (B, text_dim) from musicar.text.encoder.TextEncoder; text_prefix
      models: token states (L, text_dim) or (B, L, text_dim) (encode(..., tokens=True)), whose prefix occupies the
      first text_prefix cache slots and is rebuilt with every refill.
    sections: section_len models: token states of the section captions, (n, L, text_dim) or (n, B, L, text_dim): one
      per section of section_len notes counted from the first prompt note (BOS), the last one repeated for the rest;
      all-zero = the null caption, None = all null. Section k's caption comes before note max(0, k * section_len -
      section_lead) like in training; refilled windows start with the caption in force. Guidance drops them too.
    cfg_scale != 1 (needs a style, a text or sections): classifier-free guidance. The batch runs twice, with the style / text
      and with style 0 / no text (none, which style and caption dropout trained), and every head samples from
      uncond + s * (cond - uncond); both halves are fed the same note. Not combined with target_nps.
    text_neg / sections_neg: with guidance, what the unconditional half gets instead of no caption (shaped like text /
      sections, same number of sections; all-zero entries = null): e.g. the file caption in both halves so only the
      section captions are guided, or the previous section caption after a switch (contrastive guidance: the new
      caption against the old one instead of against none).
    cfg_section (section_len models, with text and sections): separate scales for the file and the section captions
      (InstructPix2Pix-style double guidance). The batch runs three times: file + section captions (c), file caption +
      null sections (f; sections_neg instead of null when given), no captions (u; text_neg instead of none when
      given), and every head samples from u + cfg_scale * (f - u) + cfg_section * (c - f).
    cfg_boost: a guidance schedule (YuE: higher at a section start): the section scale (cfg_section, else cfg_scale)
      is raised by cfg_boost at each section's first note, falling linearly to its base over cfg_boost_notes notes.
    cfg_notes / cfg_end / cfg_linear: a guidance schedule over the generated notes (guidance_scale): the (section)
      scale is cfg_scale for the first cfg_notes new notes and cfg_end (default 1 = off) after; cfg_linear: a line
      from cfg_scale to cfg_end over cfg_notes notes (anneal, or warm-up with cfg_end > cfg_scale). Guidance runs
      when either end of the schedule is not 1. cfg_boost adds to the scheduled scale. With cfg_end 1 (and no
      cfg_boost / cfg_section) the unconditional rows leave the batch after cfg_notes notes: at scale 1 the mix is
      the conditional rows alone.
    min_p: values below min_p x the most likely one are dropped (after temperature and top_k, before top_p; Aria uses
      0.035). A truncation that adapts to how peaked the distribution is, unlike top_p.
    length_seconds: the length of the piece in seconds (a float, or one per row), counted from the first prompt note.
      n_remain models: every note gets the level of length_seconds minus its onset (0 s past the end), as the
      seconds-to-the-end input was trained (n_progress: and the level of onset / length_seconds). None = 'none'.
      Any model with BOS/EOS: the time limit for eos_ramp / length_stop.
    eos_ramp: models with EOS and length_seconds: + eos_ramp x (seconds past length_seconds at the latest note) on the
      EOS logit (before temperature), so a row that runs over ends soon after its length.
    eos_floor: > 0, models with EOS and length_seconds: no EOS while the latest note's onset is below eos_floor x
      length_seconds, so a row can't end far too early (F1 ends ~1 in 6 rows of 120 s before half the length).
    length_stop: > 0: rows still going at length_stop x length_seconds (the latest note's onset) get EOS (a hard limit;
      generate.py fades such rows out).
    eos_t1: EOS keeps its probability at temperature 1 (and outside top-k/top-p); the other pitches use the
      tempered distribution, rescaled to the remaining mass. Lower temperatures otherwise starve the rare EOS.
    dry_multiplier > 0: repetition penalty on verbatim copies of pitched passages (musicar/generation/repetition.py,
      the DRY sampler on chords = the pitched notes of one onset as a set, dry_key 'notes' (instrument + pitch) or
      'pitch_class'): when the last m >= dry_allowed chords repeat an earlier passage, the pitches that would continue
      it lose dry_multiplier * dry_base^(m - dry_allowed) logits (after guidance, before temperature). Prompt notes
      count as earlier passages.
    hold: a callable run once, when the sequence reaches hold_at notes (default section_len: the first section is
      written), with the Bo rows' notes so far on the CPU (pitch, velocity, duration, delta_time, programs; prompt
      included). It returns (states, allowed): states = token states (Bo, L, text_dim) of a section caption that every
      later section of each row gets (section_len models; all-zero = null; None = no change), allowed = per row the
      instruments left for the rest (a list, or None = no change; within allowed_programs; ignored without sampled
      instruments). Guidance drops the section caption as usual. The call syncs the GPU once.
    Special tokens (pitch vocab 130): BOS is never sampled; EOS (end of piece) not before min_new notes. Rows keep
    running after their EOS (batch shapes stay fixed); cut them at the first EOS when writing MIDI.
    Nothing here syncs the GPU with the CPU inside the loop (except the one hold call).
    """
    L = model.config.block_size
    slide = slide or L // 4
    assert 0 <= anchor and anchor + slide < L, "need anchor + slide < block_size"
    device = pitch.device
    Bo = pitch.size(0)  # rows asked for; with guidance the model runs 2 * Bo (conditional, then unconditional)
    double = cfg_section is not None
    assert not double or (text is not None and model.config.section_len), 'cfg_section needs text and sections'
    guided = double or ((cfg_scale != 1.0 or cfg_boost or (cfg_notes and cfg_end != 1.0)) and
                        (style is not None or text is not None or sections is not None))
    n_br = 3 if double else 2 if guided else 1  # batch copies: conditional, (file only,) unconditional
    # the new note from which guidance is off for good, so the unconditional rows are dropped there (None = never;
    # linear attention layers keep a running state that recording the step again would advance)
    drop_at = cfg_notes if (guided and not double and cfg_notes and cfg_end == 1.0 and not cfg_boost
                            and not model.config.linear_attn) else None
    assert not (guided and target_nps is not None), "guidance with a density target isn't supported"
    if programs is not None:  # prompt drum notes as in training: duration 0 (MIDI-tokenized prompts keep theirs)
        duration = torch.where(programs == DRUM_PROGRAM, 0, duration)
    if guided:
        pitch, velocity, duration, delta_time = (t.repeat(n_br, 1) for t in (pitch, velocity, duration, delta_time))
    B, n0 = pitch.shape
    total = n0 + max_new_tokens
    # output buffers, filled in place (no growing torch.cat)
    n_prog = model.config.n_programs
    notes = torch.zeros(5 if n_prog else 4, B, total, dtype=torch.long, device=device)
    out = list(notes[:4])  # views: a new note is written to every stream in one copy
    for o, s in zip(out, (pitch, velocity, duration, delta_time)):
        o[:, :n0] = s

    # log(bin), with bins 0 and 1 unbiased: longer gaps get likelier, but "same onset" (bin 0 = chord notes)
    # keeps its odds against the shortest gap, so chords aren't broken up into arpeggios
    dt_shape = torch.log(torch.arange(model.config.delta_time_size, dtype=torch.float32,
                                      device=device).clamp(min=1))
    bias = torch.full((Bo, 1), float(dt_bias), device=device)
    target = None
    if target_nps is not None:
        target = torch.as_tensor(target_nps, dtype=torch.float32, device=device).reshape(-1, 1).expand(B, 1)

    specials = model.config.pitch_size > BOS_PITCH
    if isinstance(top_p_heads, str):
        top_p_heads = [h for h in re.split(r'[,+\s]+', top_p_heads) if h]
    if top_p_heads is not None:  # head -> its own top_p, or None = top_p
        heads = {}
        for h in top_p_heads:
            head, _, value = str(h).partition('=')
            heads[head.strip()] = float(value) if value.strip() else None
        unknown = set(heads) - set(CASCADE_ORDER_PROGRAMS)
        assert not unknown, f"top_p_heads: unknown heads {sorted(unknown)} (heads: {', '.join(CASCADE_ORDER_PROGRAMS)})"
        top_p_heads = heads
    guard = None if not runaway_nps else float(runaway_nps)
    if guard is not None:  # a tent in log(bin): rises to guard_gap, falls after it (bins 0 and 1 stay unbiased)
        peak = float(torch.log(torch.tensor(max(guard_gap / dt_seconds, 1.0))))
        guard_shape = torch.minimum(dt_shape, (2 * peak - dt_shape).clamp(min=0.0))
    dt_bins = torch.arange(model.config.delta_time_size, device=device)

    def guard_step(bins, w):
        """The guard's bias change after w notes that span `bins` delta-time bins."""
        secs = bins.float() * dt_seconds
        nps = torch.where(secs > 0, w / secs.clamp(min=1e-6), torch.full_like(secs, 1e3))
        return 0.05 * torch.log(nps.clamp(min=1e-3) / guard)
    if guard is not None:  # for the usual 64 notes: every possible span once, then one lookup per note
        guard_steps = guard_step(torch.arange(64 * (model.config.delta_time_size - 1) + 1, device=device), 64)
    dt_free = bool(dt_bias) or guard is None  # False: the delta-time bias is the guard's alone
    first_cap = None if first_gap is None else int(round(first_gap / dt_seconds))
    too_long = None if max_gap is None else dt_bins > int(round(max_gap / dt_seconds))
    if first_cap is not None:  # rows starting from the start token (or a bare one-note prompt without special tokens)
        bos_rows = (out[0][:Bo, n0 - 1] == BOS_PITCH) if specials else torch.full((Bo,), n0 == 1, device=device)
    eos_hot = {}  # vocab size -> one-hot of EOS, built once (torch.tensor(..., device=...) per note waits for the GPU)

    def eos_onehot(size):
        if size not in eos_hot:
            eos_hot[size] = F.one_hot(torch.tensor(EOS_PITCH, device=device), size).float()
        return eos_hot[size]
    step_i = [0]
    if style is not None:
        style = torch.as_tensor(style, dtype=torch.long, device=device).reshape(-1).expand(Bo).contiguous()
        if guided:
            style = torch.cat([style] * (n_br - 1) + [torch.zeros_like(style)])
    if cond is not None and guided:
        cond = tuple(c.repeat(n_br, *[1] * (c.dim() - 1)) for c in cond)
    k_pre = model.config.text_prefix  # cache slots of the T2 prefix in front of the notes
    if text is not None:
        text = torch.as_tensor(text, dtype=torch.float32, device=device)
        text = text.reshape((-1,) + text.shape[-2 if k_pre else -1:])
        text = text.expand(Bo, *text.shape[1:]).contiguous()
        if guided:
            neg = torch.zeros_like(text)
            if text_neg is not None:
                neg = torch.as_tensor(text_neg, dtype=torch.float32, device=device)
                neg = neg.reshape(-1, *text.shape[1:]).expand_as(text)
            text = torch.cat([text] * (n_br - 1) + [neg])
    if tab is not None and model.config.n_tab:  # a static tensor: prefill and the captured step read it
        tab = torch.as_tensor(tab, dtype=torch.float32, device=device)
        tab = tab.reshape(-1, tab.shape[-1]).expand(Bo, -1)
        if guided:  # like the caption: conditional (and file-only) rows keep it, unconditional rows get zeros
            tab = torch.cat([tab] * (n_br - 1) + [torch.zeros_like(tab)])
        tab = tab.contiguous()
    S = model.config.section_len
    sec_vecs = None
    if S:
        assert anchor == 0, 'section captions: no anchor'
        if sections is None:
            sections = torch.zeros(1, 1, model.config.text_dim)
        sections = torch.as_tensor(sections, dtype=torch.float32, device=device)
        sections = sections.reshape(sections.size(0), -1, *sections.shape[-2:])
        sections = sections.expand(-1, Bo, -1, -1).contiguous()
        if guided:
            neg = torch.zeros_like(sections)
            if sections_neg is not None:
                neg = torch.as_tensor(sections_neg, dtype=torch.float32, device=device)
                neg = neg.reshape(neg.size(0), -1, *neg.shape[-2:]).expand(-1, Bo, -1, -1)
                assert neg.shape == sections.shape, (neg.shape, sections.shape)
            sections = torch.cat([sections, neg] + ([torch.zeros_like(neg)] if double else []), 1)
        sec_vecs = model.section_vectors(sections)  # (n, B, slots, C)
        sec_at = lambda k: max(0, k * S - model.config.section_lead)  # noqa: E731
        sec_vec = lambda k: sec_vecs[min(k, sec_vecs.size(0) - 1)]  # noqa: E731
        R = model.config.section_repeat or S
        n_sec = total // S + 2
        # (note index, section) of every caption arrival: each section's first, then every R notes until the next
        # section's (section_repeat), as the loader lays them out
        sec_arrive = sorted((sec_at(k) + j * R, k) for k in range(n_sec) for j in range(-(-S // R))
                            if j == 0 or k + 1 >= n_sec or sec_at(k) + j * R < sec_at(k + 1))
        sec_starts = {}  # note index -> section whose caption comes before it
        for p, k in sec_arrive:
            sec_starts[p] = k  # k * S - lead clamps to 0 for the first sections: the latest wins

        def sec_now(n):
            """The section whose caption is in force for predicting note n."""
            return max((p, k) for p, k in sec_arrive if p <= n)[1]
    prefix_sec = S and model.config.section_mode == 'prefix'
    n_remain, n_progress = model.config.n_remain, model.config.n_progress
    length = None  # (B, 1) requested seconds; onsets come from the cumulative delta_time of out[3]
    if length_seconds is not None:
        length = torch.as_tensor(length_seconds, dtype=torch.float32, device=device).reshape(-1, 1).expand(Bo, 1)
        length = length.repeat(n_br, 1)
    length_levels = bool(n_remain) and length is not None
    if length is not None:  # the asked rows' seconds before which EOS can't come, and from which it has to
        eos_from, eos_at = eos_floor * length[:Bo], length_stop * length[:Bo]

    def remain_at(onset):
        """length levels of notes at these onsets (seconds, (B, n)): remain levels; (B, n, 2) with the progress
        level for n_progress models."""
        level = remain_level((length - onset).clamp(min=0), n_remain)
        if n_progress:
            level = torch.stack([level, progress_level(onset, length.expand_as(onset), n_progress)], -1)
        return level
    sample_programs = bool(n_prog) and program is None
    fixed_program = torch.full((B, 1), int(program), dtype=torch.long, device=device) \
        if n_prog and not sample_programs else None
    prog_out = None
    if n_prog:  # the instrument of every note, like the 4 note streams
        prog_out = notes[4]
        if programs is not None:
            prog_out[:, :n0] = programs.repeat(n_br, 1)
        elif fixed_program is not None:
            prog_out[:, :n0] = fixed_program
    rep = None
    if dry_multiplier > 0:
        args = (Bo, total, dry_multiplier, dry_base, dry_allowed, device)
        rep = PitchClassPenalty(*args) if dry_key == 'pitch_class' else RepeatPenalty(*args, key=dry_key)
        rep.prime(out[0][:Bo, :n0], out[3][:Bo, :n0],
                  prog_out[:Bo, :n0] if prog_out is not None else torch.zeros_like(out[0][:Bo, :n0]))
        if fixed_program is not None:
            rep.prog.fill_(int(program))
    prog_mask = None
    if sample_programs and allowed_programs is not None:
        if all(isinstance(q, numbers.Integral) for q in allowed_programs):
            allowed_programs = [allowed_programs] * Bo
        allowed_programs = [None if a is None else sorted({int(q) for q in a}) for a in allowed_programs]
        assert len(allowed_programs) == Bo, f'allowed_programs: {len(allowed_programs)} lists for {Bo} rows'
        prog_mask = torch.zeros(Bo, n_prog)
        for r, a in enumerate(allowed_programs):
            if a is not None:
                prog_mask[r] = -float('Inf')
                prog_mask[r, a] = 0.0
        prog_mask = prog_mask.to(device)

    lock_bpm = None
    if tempo_lock and tempo_bpm is not None:
        lock_bpm = torch.as_tensor(tempo_bpm, dtype=torch.float32, device=device).reshape(-1, 1).expand(Bo, 1)
        lock_on = lock_bpm > 0  # rows without a tempo keep their time shifts
        lock_grid = 60.0 / lock_bpm.clamp(min=1.0) / tempo_div  # seconds between grid points, (Bo, 1)
        lock_dt = torch.arange(model.config.delta_time_size, dtype=torch.float32, device=device) * dt_seconds
        lock_t = torch.zeros(Bo, 1, device=device)  # seconds since the first new note's onset
        lock_metric = torch.ones(tempo_div, device=device)  # extra cost by grid position within the beat
        lock_metric[0] = 0.0
        if tempo_div % 2 == 0:
            lock_metric[tempo_div // 2] = 0.5
    push_groups = None
    if program_push and push_programs and sample_programs:
        shared = all(isinstance(q, numbers.Integral) for f in push_programs for q in f)
        row_families = [[sorted({int(q) for q in f}) for f in fams if f]
                        for fams in ([push_programs] * Bo if shared else push_programs)]
        assert len(row_families) == Bo, f'push_programs: {len(row_families)} lists for {Bo} rows'
        n_fam = max(1, max(map(len, row_families)))  # rows with fewer families: empty groups, which push nothing
        push_groups = torch.zeros(Bo, n_fam, n_prog, dtype=torch.bool)
        for r, fams in enumerate(row_families):
            for g, f in enumerate(fams):
                push_groups[r, g, f] = True
        push_groups = push_groups.to(device)
        push_count = torch.zeros(Bo, n_fam, dtype=torch.long, device=device)

    hold_at = hold_at or S
    assert hold is None or hold_at, 'hold needs hold_at (or a section_len model)'

    def held(n):
        """(sec_vecs, prog_mask) after the hold call at note n: the returned section caption for sections >= 1, the
        returned instruments as a per-row mask on top of allowed_programs."""
        so_far = [o[:Bo, :n].cpu() for o in out] + [
            prog_out[:Bo, :n].cpu() if prog_out is not None else torch.zeros_like(out[0][:Bo, :n]).cpu()]
        states, allowed = hold(so_far)
        vecs, mask = sec_vecs, prog_mask
        if states is not None and S:
            st = torch.as_tensor(states, dtype=torch.float32, device=device).reshape(1, Bo, *states.shape[-2:])
            st = torch.cat([st] + [torch.zeros_like(st)] * (n_br - 1), 1)  # guided halves: null sections
            vecs = torch.cat([sec_vecs[:1], model.section_vectors(st)])
        if allowed is not None and sample_programs:
            mask = torch.zeros(Bo, n_prog, device=device)
            for r, a in enumerate(allowed):
                left = allowed_programs[r] if prog_mask is not None else None
                base = set(range(n_prog)) if left is None else set(left)
                keep = sorted(set(a) & base) if a is not None else []
                if keep:  # a row the lock would leave without an instrument keeps the old mask
                    mask[r] = -float('Inf')
                    mask[r, keep] = 0.0
            mask = mask if prog_mask is None else mask + prog_mask
        return vecs, mask

    scores = [torch.ones(Bo, 1, device=device)]  # the draws' scores since the last look, after the lowest one before

    def lowest_score():
        scores[:] = [torch.cat(scores, 1).amin(1, keepdim=True)]  # amin keeps a NaN
        return scores[0].amin()
    note_program = [None]  # the instrument just sampled for the note being decided (the cascade samples it first)
    base_scale = cfg_section if double else cfg_scale
    scale = [base_scale]  # the section (or only) guidance scale for the note being decided (cfg_boost schedule)

    def set_scale(n):
        """The guidance scale for predicting note n: the schedule's scale for new note n - n0 (guidance_scale),
        + cfg_boost at a section's first note, linearly back to the base over cfg_boost_notes notes."""
        base = guidance_scale(n - n0, base_scale, cfg_notes, cfg_end, cfg_linear)
        if cfg_boost and S:
            since = n - sec_at(sec_now(n))
            base += cfg_boost * max(0.0, 1.0 - since / cfg_boost_notes)
        scale[0] = base

    def sample(logits, name=None):  # (B, 1, vocab) → (B, 1)
        if name == 'program' and not sample_programs:
            note_program[0] = fixed_program
            return fixed_program
        logits = logits[:, -1, :].float()
        if double:
            c, f, u = logits.split(Bo)
            logits = u + cfg_scale * (f - u) + scale[0] * (c - f)
        elif guided:
            logits = logits[Bo:] + scale[0] * (logits[:Bo] - logits[Bo:])
        if name == 'program' and prog_mask is not None:  # after the guidance mix: -inf - -inf there would be NaN
            logits = logits + prog_mask
        if name == 'program' and push_groups is not None and push_from <= step_i[0] < push_notes:
            short = (push_count < push_until).float()  # (Bo, families) not played enough yet
            logits = logits + program_push * (short[:, None] @ push_groups.float())[:, 0].clamp(max=1.0)
        if name == 'pitch' and rep is not None:
            logits = rep.penalize(logits)
        if name == 'pitch' and specials and length is not None:
            eos = logits[:, EOS_PITCH:EOS_PITCH + 1]  # a view: only EOS changes
            if eos_ramp:  # running over: EOS ever more likely with the seconds past the length
                eos += eos_ramp * (step_onset[:Bo] - length[:Bo]).clamp(min=0)
            if eos_floor:  # too early: no EOS yet
                eos.masked_fill_(step_onset[:Bo] < eos_from, -float('Inf'))
        p_eos = None
        if name == 'pitch' and specials and eos_t1 and step_i[0] >= min_new:
            p_eos = F.softmax(logits, dim=-1)[:, [EOS_PITCH]]  # the model's own chance of ending here
        logits = logits / (program_temperature if name == 'program' and program_temperature else temperature)
        if name == 'pitch' and specials:
            logits[:, BOS_PITCH] = -float('Inf')
            if step_i[0] < min_new:
                logits[:, EOS_PITCH] = -float('Inf')
        if name == 'delta_time' and (dt_bias != 0.0 or target is not None or guard is not None):
            if guard is not None and target is None:  # dt_bias on log(bin), the guard's own push (>= 0) on the tent
                logits = logits + dt_bias * dt_shape + (bias - dt_bias) * guard_shape if dt_free else \
                    logits + bias * guard_shape
            else:
                logits = logits + bias * dt_shape
        if name == 'delta_time' and lock_bpm is not None and step_i[0] >= 1 and (
                not tempo_notes or step_i[0] < tempo_notes):
            phase = (lock_t + lock_dt) / lock_grid  # (Bo, values) in grid steps
            near = phase.round()
            pen = tempo_lock * ((phase - near).abs() * 2).square()
            if tempo_beat:
                pen = pen + tempo_beat * lock_metric[near.remainder(tempo_div).long()]
            logits = torch.where(lock_on, keep_first(logits, pen), logits)
        if name == 'delta_time' and too_long is not None:
            logits = logits.masked_fill_(too_long, -float('Inf'))
        if name == 'delta_time' and first_cap is not None and step_i[0] == 0:
            logits = logits.masked_fill((dt_bins > first_cap) & bos_rows[:, None], -float('Inf'))
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
        if min_p:
            logits = min_p_filter(logits, min_p)
        probs = F.softmax(logits, dim=-1)
        head_p = top_p if top_p_heads is None else (
            None if name not in top_p_heads else top_p if top_p_heads[name] is None else top_p_heads[name])
        if head_p is not None:
            sorted_p, order = torch.sort(probs, dim=-1, descending=True)
            drop = sorted_p.cumsum(-1) - sorted_p > head_p  # mass before this value already reaches head_p
            probs = probs.scatter_(-1, order, sorted_p.masked_fill_(drop, 0.0))
        if p_eos is not None:
            probs[:, EOS_PITCH] = 0.0
            probs = probs / probs.sum(-1, keepdim=True).clamp(min=1e-12) * (1 - p_eos)
            probs[:, EOS_PITCH] = p_eos.squeeze(-1)
        if name == 'pitch' and specials and length_stop and length is not None:  # the hard limit
            probs = torch.where(step_onset[:Bo] >= eos_at, eos_onehot(probs.size(-1)), probs)
        nxt, score = draw(probs)
        scores.append(score)
        if rep is not None and name in ('delta_time', 'program'):  # what the pitch penalty compares with
            setattr(rep, 'dt' if name == 'delta_time' else 'prog', nxt[:, 0])
        if n_br > 1:
            nxt = nxt.repeat(n_br, 1)
        if name == 'program':
            note_program[0] = nxt
        elif name == 'duration' and note_program[0] is not None:
            # drum notes are trained with duration 0 as input (and as the cascade condition: masked target -> 0);
            # the duration head never learned them, so a sampled value would feed the model unseen inputs
            nxt = nxt * (note_program[0] != DRUM_PROGRAM)
        return nxt

    dtype = next(model.parameters()).dtype
    if device.type == 'cuda' and torch.is_autocast_enabled():
        dtype = torch.get_autocast_gpu_dtype()  # fp32 master weights under autocast: a bf16 cache is enough
    C = model.config.n_embd
    # a sequence that fits the context never refills the cache, so it only needs prompt + new slots (less memory,
    # and the one-note step attends over fewer slots)
    # inserted section vectors: the caption in force + the arrivals in the sections a window touches
    sec_slots = model.config.section_slots * (1 + (1 + -(-L // S)) * -(-S // R)) if prefix_sec else 0
    slots = min(L, total) + k_pre + sec_slots
    if device.type == 'cuda' and 1800 < slots <= 2048:
        # up to 2048 values PyTorch's softmax takes a kernel whose time grows with the length (6.8 us on an RTX 5060,
        # 2.1 us above): a few empty slots cost less, down to about 1750
        slots = 2052
    cache = KVCache(model.config.n_layer, B, model.config.kv_heads, slots, C // model.config.n_head, device, dtype)
    extra = [0]  # cache slots taken by inserted section vectors

    def prefill(n):
        """Refill the cache from the window ending at note n; returns (last hidden state, cache fill)."""
        if n <= L:
            window = [o[:, :n] for o in out]
        else:
            recent = L - slide - anchor
            window = [torch.cat([o[:, :anchor], o[:, n - recent:n]], dim=1) for o in out]
        w = window[0].size(1)
        if w == 1 and not k_pre:
            cache.pos.fill_(0)  # a 1-note window goes through the single-step path at slot 0
        prog = None
        if prog_out is not None:
            prog = prog_out[:, :n] if n <= L else torch.cat([prog_out[:, :anchor],
                                                             prog_out[:, n - (L - slide - anchor):n]], dim=1)
        kw = dict(step=False) if k_pre else {}  # prefix + window: a prefill even for a 1-note window
        if length is not None:  # the onsets of the window's notes, counted from the first note of the sequence
            onset = out[3][:, :n].cumsum(1).float() * dt_seconds
            idx = torch.arange(n, device=device) if n <= L else torch.cat(
                [torch.arange(anchor, device=device), torch.arange(n - (L - slide - anchor), n, device=device)])
            if length_levels:
                kw['remain'] = remain_at(onset[:, idx])
            step_onset.copy_(onset[:, n - 1:n])
        if S:  # the caption in force at the window start, then those arriving up to note n (incl. before note n)
            a = n - w
            later = [(p, k) for p, k in sec_arrive if a < p <= n and sec_starts[p] == k]
            ks = [sec_now(a)] + [k for _, k in later]
            pos = torch.tensor([0] + [p - a for p, _ in later], device=device).expand(B, -1)
            kw['sections'] = (torch.stack([sec_vec(k) for k in ks], 1), pos)
            extra[0] = model.config.section_slots * len(ks) if prefix_sec else 0
        return model.encode(*window, style=style, program=prog, cache=cache, cond=cond, text=text, tab=tab,
                            **kw)[:, [-1], :], w

    # the one-note step: static inputs -> static output, optionally captured as a CUDA graph
    step_note = torch.zeros(notes.size(0), B, 1, dtype=torch.long, device=device)
    step_in, step_prog = list(step_note[:4]), step_note[4] if n_prog else None  # views; the new note's instrument
    step_style = style  # constant during generation, so the graph can read it directly
    # length control: the onset of the latest note (seconds) and the step's remain level, a static buffer
    step_onset = torch.zeros(B, 1, device=device)
    step_remain = torch.zeros(B, 1, *((2,) if n_progress else ()), dtype=torch.long, device=device) \
        if length_levels else None
    # 'xattn' sections: the caption of the note being predicted, copied in before every step
    step_sec = (sec_vecs[0][:, None].clone(), None) if S and not prefix_sec else None

    def capture():
        """The one-note step for the current rows as a CUDA graph: (graph, its output). Runs the step, which leaves junk
        in the cache slot at cache.pos: a slot the next prefill or step overwrites."""
        if str(device) not in _SIDE_STREAMS:
            _SIDE_STREAMS[str(device)] = torch.cuda.Stream(device)
        stream = _SIDE_STREAMS[str(device)]
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):  # warm-up outside the graph (allocator, kernel selection)
            for _ in range(2):
                model.encode(*step_in, style=step_style, program=step_prog, cache=cache, cond=cond, text=text, tab=tab,
                             sections=step_sec, remain=step_remain)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step_out = model.encode(*step_in, style=step_style, program=step_prog, cache=cache, cond=cond, text=text, tab=tab,
                                    sections=step_sec, remain=step_remain)
        return graph, step_out

    graph = step_out = None
    if cuda_graph and device.type == 'cuda':
        graph, step_out = capture()  # writes slot 0; prefill below overwrites every slot it uses

    def step(new, pos, n=None):
        """The note new (streams and instrument, stacked) at window index pos (cache slot pos + prefix + inserted
        section vectors); n = the index of the note it predicts (picks the 'xattn' section caption)."""
        step_note.copy_(new)
        if step_sec is not None:
            step_sec[0].copy_(sec_vec(sec_now(n))[:, None])
        if length is not None:  # the new note's onset = the previous one's + its delta_time
            step_onset.add_(new[3].float() * dt_seconds)
        if step_remain is not None:
            step_remain.copy_(remain_at(step_onset))
        cache.pos.fill_(pos + k_pre + extra[0])
        if graph is not None:
            graph.replay()
            return step_out
        return model.encode(*step_in, style=step_style, program=step_prog, cache=cache, cond=cond, text=text, tab=tab,
                            sections=step_sec, remain=step_remain)

    if hold is not None and n0 >= hold_at:  # the prompt covers the first section already
        sec_vecs, prog_mask = held(n0)
    h, filled = prefill(n0)
    sent = 0  # on_notes: notes handed over so far
    # stop_at_end: which asked rows have an EOS (on the GPU; read every notes_every notes)
    ended = torch.zeros(Bo, dtype=torch.bool, device=device) if stop_at_end and specials and on_notes is None else None
    for i in range(max_new_tokens):
        if i == drop_at:  # guidance is over: every per-row tensor keeps its conditional rows only
            guided, n_br, B, h = False, 1, Bo, h[:Bo].clone()
            notes, step_note = notes[:, :Bo], step_note[:, :Bo]
            out, step_in = list(notes[:4]), list(step_note[:4])
            prog_out, step_prog = (notes[4], step_note[4]) if n_prog else (None, None)
            fixed_program, style, text, tab, length, step_onset, step_remain = (
                None if t is None else t[:Bo]
                for t in (fixed_program, style, text, tab, length, step_onset, step_remain))
            step_style = style
            cond = None if cond is None else tuple(c[:Bo] for c in cond)
            sec_vecs = None if sec_vecs is None else sec_vecs[:, :Bo]
            step_sec = None if step_sec is None else (step_sec[0][:Bo], None)
            cache.k, cache.v = cache.k[:, :Bo], cache.v[:, :Bo]
            if graph is not None:  # the recorded step has the old batch size: record it again, at the next free slot
                cache.pos.fill_(min(filled + k_pre + extra[0], cache.k.size(3) - 1))
                graph = step_out = None
                graph, step_out = capture()
        set_scale(n0 + i)
        nxt = model.cascade.sample(h, sample)
        new = [nxt[name] for name in STREAM_ORDER] + ([nxt.get('program', fixed_program)] if n_prog else [])
        new = torch.stack(new)
        n = n0 + i
        notes[:, :, n:n + 1] = new
        if rep is not None:
            rep.push(new[0][:Bo, 0], new[3][:Bo, 0], new[4][:Bo, 0] if n_prog else rep.prog)
        if lock_bpm is not None and (not tempo_notes or i < tempo_notes):  # the first new note is the grid's origin
            lock_t.zero_() if i == 0 else lock_t.add_(new[3][:Bo].float() * dt_seconds)
        if push_groups is not None and i < push_notes:
            real = new[0][:Bo, 0] < BOS_PITCH if specials else torch.ones(Bo, dtype=torch.bool, device=device)
            played = push_groups.gather(2, prog_out[:Bo, n].reshape(-1, 1, 1).expand(-1, push_groups.size(1), 1))
            push_count += (played[:, :, 0] & real[:, None]).long()
        n += 1
        if hold is not None and n == hold_at:  # before section hold_at's caption arrives (below)
            sec_vecs, prog_mask = held(n)
        if target is not None:
            # per-row integral controller on log density, bias kept in [-2, 6]; stays on the GPU
            w = min(n, 64)
            secs = out[3][:, n - w:n].sum(dim=1, keepdim=True).float() * dt_seconds
            nps = torch.where(secs > 0, w / secs.clamp(min=1e-6), torch.full_like(secs, 1e3))
            bias.add_(0.05 * torch.log(nps.clamp(min=1e-3) / target)).clamp_(-2.0, 6.0)
        if guard is not None and n - n0 >= 32:
            # runaway guard: the same controller on the asked rows' last 64 new notes, never below dt_bias
            w = min(n - n0, 64)
            bins = out[3][:Bo, n - w:n].sum(dim=1, keepdim=True)
            bias.add_(guard_steps[bins] if w == 64 else guard_step(bins, w)).clamp_(float(dt_bias), 6.0)
        step_i[0] = i + 1
        if progress is not None:
            progress(i + 1)
        if on_notes is not None and ((i + 1) % notes_every == 0 or i == max_new_tokens - 1):
            prog = prog_out[:Bo, sent:n] if prog_out is not None else torch.zeros_like(out[0][:Bo, sent:n])
            valid_draws(lowest_score())
            stop = on_notes(sent, [o[:Bo, sent:n].cpu() for o in out] + [prog.cpu()])
            sent = n
            if stop:
                break
        if ended is not None:
            ended |= new[0][:Bo, 0] == EOS_PITCH
            if (i + 1) % notes_every == 0 and bool(ended.all()):
                break
        if (i + 1) % notes_every == 0:
            lowest_score()  # keeps the list short, without waiting for the GPU
        if i == max_new_tokens - 1:
            break
        if filled < L:
            h = step(new, filled, n)
            filled += 1
            if prefix_sec and n in sec_starts and sec_starts[n] == sec_now(n) and n > 0:
                h = model.encode_chunk(sec_vec(sec_starts[n]), cache, k_pre + filled + extra[0])
                extra[0] += model.config.section_slots
        else:
            h, filled = prefill(n)

    valid_draws(lowest_score())
    result = tuple(o[:Bo] for o in out)
    if return_programs:
        result += (prog_out[:Bo] if prog_out is not None else torch.zeros_like(result[0]),)
    return result
