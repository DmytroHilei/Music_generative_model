# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""musicar/hub.py and musicar/cli.py (CPU, tiny random models, no network): Hub names, device / dtype choice,
from_pretrained + generate on models saved as the Hub repos hold them (model.safetensors + config.json), the
musicar-generate command line. Run: python tests/generation/test_hub.py (or pytest tests/)."""

import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers import ROOT, run, tiny  # noqa: E402
import pretty_midi  # noqa: E402
import torch  # noqa: E402
import musicar  # noqa: E402
from musicar import hub  # noqa: E402
from musicar.data.loader import BOS_PITCH, DRUM_PROGRAM  # noqa: E402
from musicar.generation.piece import GenerationError, pick_device, pick_dtype  # noqa: E402
from generation.test_generate_prompt import prompt_file  # noqa: E402


def save_hub_format(model, d, iter_num=7):
    """model.safetensors (bf16) + config.json (model_args with dropout, iter_num, dtype), as on the Hub."""
    from safetensors.torch import save_file
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()},
              str(d / 'model.safetensors'))
    (d / 'config.json').write_text(json.dumps(dict(model_args=vars(model.config), dtype='bfloat16', iter_num=iter_num)))
    return d


def programs(midi):
    return {DRUM_PROGRAM if i.is_drum else i.program for i in midi.instruments if i.notes}


def expect_error(fn, error=GenerationError):
    try:
        fn()
    except error:
        return
    raise AssertionError('no error')


def test_names():
    # short names -> the project's repos, user/repo ids as they are; a local path wins; a missing path that is no Hub
    # name fails before any download
    assert hub.repo_id('musicar-S') == 'Dimitri-206265/musicar-S'
    assert hub.repo_id('musicar-L-caption') == 'Dimitri-206265/musicar-L-caption'
    assert hub.repo_id('musicar-S-caption') == 'Dimitri-206265/musicar-S-caption'
    assert hub.repo_id('someone/my-model.v2') == 'someone/my-model.v2'
    assert hub.repo_id('musicar-XL') is None and hub.repo_id('/a/b/c') is None
    with tempfile.TemporaryDirectory() as d:
        assert hub.resolve(d) == Path(d)
        for missing in ('musicar-XL', str(Path(d) / 'no' / 'model_bf16.pt')):
            expect_error(lambda: hub.resolve(missing), FileNotFoundError)
    # names meant as local paths never reach the Hub (no network here): FileNotFoundError at once
    for name in ('./missing.pt', '../m.pt', '~/nope', 'runs/best.pt', 'a/-b', 'x--y/z', 'tests/no_such_run'):
        assert hub.looks_local(name) or hub.repo_id(name) is None, name
        expect_error(lambda: hub.resolve(name), FileNotFoundError)


def test_device_dtype():
    assert pick_device('auto') == ('cuda' if torch.cuda.is_available() else 'cpu') and pick_device('cpu') == 'cpu'
    assert pick_dtype('cpu') == torch.float32 and pick_dtype('mps') == torch.float32
    assert pick_dtype('cuda') == torch.bfloat16 and pick_dtype('cuda:1') == torch.bfloat16
    assert pick_dtype('cpu', 'bf16') == torch.bfloat16 and pick_dtype('cuda', 'fp32') == torch.float32
    assert pick_dtype('cuda', torch.float16) == torch.float16
    expect_error(lambda: pick_dtype('cpu', 'int8'), ValueError)
    # a GPU without native bf16 (compute capability < 8, e.g. Colab's T4 = 7.5) gets float32
    real = torch.cuda.is_available, torch.cuda.get_device_capability
    try:
        torch.cuda.is_available, torch.cuda.get_device_capability = (lambda: True), (lambda d=None: (7, 5))
        assert pick_dtype('cuda') == torch.float32 and pick_dtype('cuda', 'bf16') == torch.bfloat16
        torch.cuda.get_device_capability = lambda d=None: (8, 0)
        assert pick_dtype('cuda:0') == torch.bfloat16
    finally:
        torch.cuda.is_available, torch.cuda.get_device_capability = real


def test_import_is_light():
    # import musicar loads no torch; the API names resolve on first use
    out = subprocess.run([sys.executable, '-c', "import sys, musicar; print('torch' in sys.modules); "
                          "print(musicar.from_pretrained.__module__, musicar.generate.__module__, musicar.Generator)"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout.split('\n')
    assert out[0] == 'False' and out[1].startswith('musicar.hub musicar.hub'), out


def test_from_pretrained_and_generate():
    """A multi-instrument model with BOS/EOS in the Hub format: loaded in eval mode with its (bf16) weights, then
    generate(): the same notes for the same seed, num_samples, the instrument choices, presets and options, text only
    for text models."""
    with tempfile.TemporaryDirectory() as d:
        m = tiny(n_programs=129, pitch_size=BOS_PITCH + 2, pos_emb='rope')
        model = musicar.from_pretrained(str(save_hub_format(m, Path(d) / 'repo')), device='cpu')
        assert model.dtype == torch.float32 and model.iter == 7 and not model.model.training
        assert model.config.dropout == 0.0 and model.checkpoint.name == 'model.safetensors'
        w = m.state_dict()
        assert all(torch.equal(v, w[k].to(torch.bfloat16).float()) for k, v in model.model.state_dict().items())

        midi = musicar.generate(model, n_notes=40, seed=1)
        assert isinstance(midi, pretty_midi.PrettyMIDI) and sum(len(i.notes) for i in midi.instruments) > 0
        again = musicar.generate(model, n_notes=40, seed=1)
        assert [(i.program, i.is_drum, [(n.pitch, n.start, n.velocity) for n in i.notes]) for i in midi.instruments] \
            == [(i.program, i.is_drum, [(n.pitch, n.start, n.velocity) for n in i.notes]) for i in again.instruments]
        many = musicar.generate(model, n_notes=40, seed=1, num_samples=2, best_of=2, temperature=1.0)
        assert isinstance(many, list) and len(many) == 2
        assert len(programs(many[0]) | programs(many[1])) > 2, 'an untrained head samples many instruments'
        assert programs(musicar.generate(model, n_notes=40, seed=1, instruments=[0, 33], temperature=1.0)) <= {0, 33}
        assert programs(musicar.generate(model, n_notes=40, seed=1, instruments='piano')) == {0}
        prompt = Path(d) / 'prompt.mid'
        prompt_file(prompt)  # piano, bass, drums
        assert programs(musicar.generate(model, n_notes=40, prompt=prompt, prompt_notes=24, instruments='prompt',
                                         temperature=1.0)) <= {0, 33, DRUM_PROGRAM}

        # presets, then the named arguments, then options (dashes or underscores)
        preset = Path(d) / 'p.toml'
        preset.write_text('temperature = 0.5\ntop-k = 3\nbest-of = 2\n')
        seen, run_ = [], model.run
        model.run = lambda args, **kw: seen.append(args) or run_(args, **kw)
        musicar.generate(model, n_notes=20, preset=str(preset), top_k=5, **{'dry-multiplier': 1.0})
        a = seen[-1]
        assert (a.temperature, a.top_k, a.best_of, a.max_new_tokens, a.dry_multiplier) == (0.5, 5, 2, 20, 1.0)
        # None = the preset's value, else generate()'s own default: 1000 notes, a random seed, prompt notes by the
        # command line's rule (64, 128 with retrieve); a preset's seed is kept
        model.run = lambda args, **kw: seen.append(args) or (_ for _ in ()).throw(StopIteration)
        for kw in (dict(), dict(), dict(preset=str(preset))):
            expect_error(lambda: musicar.generate(model, **kw), StopIteration)
        a, b, c = seen[-3:]
        assert a.max_new_tokens == b.max_new_tokens == 1000 and a.seed != b.seed and a.prompt_notes is None
        long_preset = Path(d) / 'long.toml'
        long_preset.write_text('max-new-tokens = 77\nseed = 5\n')
        expect_error(lambda: musicar.generate(model, preset=str(long_preset)), StopIteration)
        assert (seen[-1].max_new_tokens, seen[-1].seed) == (77, 5)
        expect_error(lambda: musicar.generate(model, n_notes=9, seed=3, preset=str(long_preset)), StopIteration)
        assert (seen[-1].max_new_tokens, seen[-1].seed) == (9, 3)
        model.run = run_
        # a pathlib.Path works as a preset; options generate() has no use for are refused with a hint
        assert isinstance(musicar.generate(model, n_notes=8, seed=1, preset=preset), pretty_midi.PrettyMIDI)
        for key in ('device', 'output', 'no_mp3', 'checkpoint', 'config', 'threads'):
            expect_error(lambda: musicar.generate(model, n_notes=8, **{key: 'x'}))
        # instruments='prompt' on a model with BOS: the BOS row's instrument 0 is not one of the prompt's
        no_piano = Path(d) / 'bass_drums.mid'
        pm = pretty_midi.PrettyMIDI()
        for program, drum, pitch in ((33, False, 40), (0, True, 36)):
            inst = pretty_midi.Instrument(program=program, is_drum=drum)
            inst.notes = [pretty_midi.Note(90, pitch + k % 5, 0.25 * k, 0.25 * k + 0.2) for k in range(32)]
            pm.instruments.append(inst)
        pm.write(str(no_piano))
        got = programs(musicar.generate(model, n_notes=60, prompt=no_piano, prompt_notes=24, instruments='prompt',
                                        temperature=1.0, seed=2))
        assert got <= {33, DRUM_PROGRAM} and got, got
        expect_error(lambda: musicar.generate(model, n_notes=20, dry_multipler=1.0))
        expect_error(lambda: musicar.generate(model, n_notes=20, text='a sad piano ballad'))
        expect_error(lambda: musicar.generate(model, n_notes=20, instruments='prompt'))
        expect_error(lambda: musicar.generate(model, n_notes=20, instruments=[0, 200]))


def test_export_hub_round_trip():
    """tools/checkpoints/export_hub.py: model.safetensors + config.json + text_encoder.safetensors (the trained encoder
    layers) read back by read_checkpoint as the training checkpoint held them."""
    import importlib.util
    from musicar.model.checkpoint import read_checkpoint
    spec = importlib.util.spec_from_file_location('export_hub', ROOT / 'tools' / 'checkpoints' / 'export_hub.py')
    export = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export)
    model = tiny(text_dim=8, text_prefix=2, text_encoder='clamp3', pos_emb='rope')
    enc = {'encoder.layer.11.output.dense.weight': torch.randn(4, 4)}
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / 'run' / 'model_bf16.pt'
        src.parent.mkdir()
        state = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
        torch.save(dict(model=state, model_args=vars(model.config), iter_num=11, text_encoder_state=enc), src)
        out = Path(d) / 'hub'
        export.main(src, out)
        assert sorted(f.name for f in out.iterdir()) == ['config.json', 'model.safetensors', 'model_bf16.pt',
                                                         'text_encoder.safetensors']
        cfg = json.loads((out / 'config.json').read_text())
        assert cfg['text_encoder'] == 'clamp3' and cfg['iter_num'] == 11 and cfg['model_args']['dropout'] == 0.0
        assert cfg['requires_musicar'] == export.NEEDS  # older packages would load LaBSE in its place
        cfg['requires_musicar'] = '99.0'
        (out / 'config.json').write_text(json.dumps(cfg))
        expect_error(lambda: read_checkpoint(out / 'model.safetensors'), RuntimeError)
        cfg['requires_musicar'] = musicar.__version__
        (out / 'config.json').write_text(json.dumps(cfg))
        ck = read_checkpoint(out / 'model.safetensors')
        assert all(torch.equal(ck['model'][k], v) for k, v in state.items()) and set(ck['model']) == set(state)
        assert torch.equal(ck['text_encoder_state'][next(iter(enc))], next(iter(enc.values())).to(torch.bfloat16))
        torch.save(dict(model=state, model_args=vars(model.config), iter_num=12), src)  # frozen encoder: no file
        export.main(src, out)
        assert not (out / 'text_encoder.safetensors').exists() and 'text_encoder_state' not in \
            read_checkpoint(out / 'model.safetensors')
    from musicar.text.encoder import bundled_state  # only a whole CLaMP 3 tower replaces the C2 download
    whole = {'embeddings.word_embeddings.weight': torch.zeros(2, 2), **enc}
    assert bundled_state('clamp3', whole) is whole and bundled_state('clamp3', enc) is None
    assert bundled_state('sentence-transformers/LaBSE', whole) is None and bundled_state('clamp3', None) is None


def test_tables_from_the_hub():
    """A model with attribute tables: export_hub.py writes the caption -> table head without pickle, from_pretrained fetches it
    and the tables come out as from the training file; no connection is an error, a repo without the file only a notice."""
    import importlib.util
    import huggingface_hub
    from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError
    from musicar.text.table_head import CaptionTableHead, HEAD_FILE, HUB_FILE, attach, for_checkpoint
    spec = importlib.util.spec_from_file_location('export_hub', ROOT / 'tools' / 'checkpoints' / 'export_hub.py')
    export = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export)
    names, widths = ['genre', 'key', 'tempo', 'named'], [10, 24, 24, 129]
    model = tiny(n_tab=sum(widths), text_dim=8, text_prefix=2, text_encoder='clamp3', pos_emb='rope')
    fetched, broken = [], {}
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / 'run' / 'model_bf16.pt', Path(d) / 'hub'
        src.parent.mkdir()
        torch.save(dict(model=model.state_dict(), model_args=vars(model.config), iter_num=3), src)
        expect_error(lambda: export.main(src, out), AssertionError)  # no head next to the checkpoint
        attach(CaptionTableHead(dim=16, hidden=8, genres=[f'g{i}' for i in range(10)], templates=torch.rand(24, 24)),
               src.parent, names, widths, {'expression': 1})
        export.main(src, out)
        assert (out / HUB_FILE).exists() and not (out / HEAD_FILE).exists()
        assert json.loads((out / 'config.json').read_text())['requires_musicar'] == export.NEEDS_TABLES

        def download(repo, file, revision=None):
            fetched.append((file, revision))
            if file in broken:
                raise broken[file]
            if not (out / file).exists():
                raise EntryNotFoundError(f'no {file}')
            return str(out / file)
        original, version = huggingface_hub.hf_hub_download, musicar.__version__
        huggingface_hub.hf_hub_download = download
        try:
            musicar.__version__ = '0.3.10'  # an older package says so instead of running without the tables
            expect_error(lambda: musicar.from_pretrained('someone/tables', device='cpu'), RuntimeError)
            musicar.__version__ = export.NEEDS_TABLES
            fetched.clear()
            gen = musicar.from_pretrained('someone/tables', device='cpu', revision='v3')
            assert (HUB_FILE, 'v3') in fetched and not any(f.endswith('.pt') for f, _ in fetched)
            (a, *layout), (b, *layout_b) = gen.table_head, for_checkpoint(src, sum(widths))
            assert layout == layout_b == [names, widths] and a.defaults == b.defaults == {'expression': 1}
            assert a.genres == b.genres and a.encoder_name == b.encoder_name
            assert set(a.state_dict()) == set(b.state_dict())
            assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
            vec = torch.randn(4, 16)
            assert torch.equal(a.table(vec, names, widths), b.table(vec, names, widths))
            broken[HUB_FILE] = LocalEntryNotFoundError('offline')
            expect_error(lambda: hub.resolve('someone/tables'), FileNotFoundError)
            broken.clear()
            (out / HUB_FILE).unlink()
            assert musicar.from_pretrained('someone/tables', device='cpu').table_head is None
        finally:
            huggingface_hub.hf_hub_download, musicar.__version__ = original, version


def test_table_encoder_from_the_bundle():
    """The caption -> table head reads the original text tower: rebuilt from the bundled (trained) one and the original weights
    of the trained layers, so the 2.5 GB C2 checkpoint is not downloaded; without either part there is nothing to rebuild."""
    from safetensors.torch import save_file
    from musicar.text import encoder as text_encoder
    from musicar.text.table_head import ENCODER_FILE, head_encoder, original_tower
    original = {'embeddings.word_embeddings.weight': torch.rand(4, 2), 'encoder.layer.0.w': torch.rand(2),
                'encoder.layer.1.w': torch.rand(2)}
    bundled = {**original, 'encoder.layer.1.w': torch.rand(2)}
    with tempfile.TemporaryDirectory() as d:
        ck = Path(d) / 'model.safetensors'
        assert original_tower(ck, bundled) is None
        save_file({'encoder.layer.1.w': original['encoder.layer.1.w']}, str(Path(d) / ENCODER_FILE))
        got = original_tower(ck, bundled)
        assert set(got) == set(original) and all(torch.equal(got[k], v) for k, v in original.items())
        assert original_tower(ck, None) is None and original_tower(ck, {'encoder.layer.1.w': torch.rand(2)}) is None
        save_file({'other': torch.rand(2)}, str(Path(d) / ENCODER_FILE))
        expect_error(lambda: original_tower(ck, bundled), AssertionError)
    seen, get = [], text_encoder.get_encoder
    text_encoder.get_encoder = lambda name, state=None: seen.append((name, state))
    try:
        head_encoder(types.SimpleNamespace(encoder_name='clamp3', encoder_state=got))
        head_encoder(types.SimpleNamespace(encoder_name='clamp3'))
    finally:
        text_encoder.get_encoder = get
    assert seen[0] == ('clamp3', got) and seen[1] == ('clamp3', None)


def test_piano_model():
    # a piano model without BOS (as the earlier piano model): 'sample' = piano; instrument lists are refused
    with tempfile.TemporaryDirectory() as d:
        model = musicar.from_pretrained(str(save_hub_format(tiny(), Path(d))), device='cpu')
        assert programs(musicar.generate(model, n_notes=30, seed=0, temperature=1.0)) == {0}
        expect_error(lambda: musicar.generate(model, n_notes=30, instruments=[0, 33]))


def test_cli():
    """musicar-generate (musicar.cli.main) with --model on Hub-format directories: the files hold the notes generate()
    returns for the same options and seed, also when generate() stops early because every row has ended (rows of the
    BOS/EOS model forced to end by --length-stop after 0.3 s)."""
    import contextlib
    import io
    from musicar import cli
    with tempfile.TemporaryDirectory() as d:
        for name, kw, extra in (('plain', dict(n_programs=129), {}),
                                ('eos', dict(n_programs=129, pitch_size=BOS_PITCH + 2),
                                 dict(length_seconds=0.3, length_stop=1.0))):
            repo = save_hub_format(tiny(**kw), Path(d) / name)
            cli.main(['--model', str(repo), '--output', str(repo / 'g.mid'), '--num-samples', '2',
                      '--max-new-tokens', '30', '--no-mp3', '--device', 'cpu',
                      *[x for k, v in extra.items() for x in (f"--{k.replace('_', '-')}", str(v))]])
            files = sorted(repo.glob('g_*.mid'))
            assert len(files) == 2
            if name == 'plain':  # no EOS: every row has its 30 notes
                assert all(len(pretty_midi.PrettyMIDI(str(f)).instruments[0].notes) == 30 for f in files)
            model = musicar.from_pretrained(str(repo), device='cpu')
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                midis = musicar.generate(model, n_notes=30, num_samples=2, instruments='piano', seed=42, **extra)
            assert (name == 'eos') == ('every row ended' in log.getvalue()), log.getvalue()
            for k, midi in enumerate(midis):
                midi.write(str(repo / f'api_{k}.mid'))
                assert (repo / f'api_{k}.mid').read_bytes() == files[k].read_bytes(), (name, k)


if __name__ == '__main__':
    run(globals())
