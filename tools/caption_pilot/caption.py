# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Caption pilot, step 2: send the facts to a captioner in batches and store six captions per file (EN / UK x short /
medium / long). Both captioners get the same system prompt (prompt.md), the same batches and the same JSON schema.

    # Claude Haiku through Claude Code (your Max subscription; ANTHROPIC_API_KEY must be unset or it bills the API)
    .venv/bin/python tools/caption_pilot/caption.py haiku --limit 1000

    # a local Qwen behind an OpenAI-compatible server (llama-server, vLLM, LM Studio) or Ollama's own API
    .venv/bin/python tools/caption_pilot/caption.py qwen --url http://localhost:8080/v1 --model qwen --limit 1000
    .venv/bin/python tools/caption_pilot/caption.py qwen --backend ollama --url http://localhost:11434 --model <tag>

Resumable: ids already in the output file are skipped, so rerun the same command after a stop or a rate limit. A
last line cut short by a kill is removed at the next start; only batches that were in flight are done again.
Two captioners on one folder: give each the other's name in --also-done (its rows count as done, also the ones it
writes during the run) and start one of them with --reverse, so they work towards each other.
Output: <dir>/<name>.jsonl, one row per file: id, en {short, medium, long}, uk {...}, batch, seconds per file, usage.
Failed batches: <dir>/<name>.errors.jsonl (raw text kept); they are retried one file at a time at the end of the run.
"""

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEVELS = ('short', 'medium', 'long')
MAX_WORDS = dict(short=12, medium=35, long=90)        # prompt.md's upper word counts
MAX_CHARS = dict(short=200, medium=500, long=1200)    # qwen grammar caps, ~1.5 x the word range in Ukrainian


class RateLimited(Exception):
    """The subscription's 5-hour or weekly cap; .reset = epoch seconds when it resets, or None if not given."""

    def __init__(self, msg, reset=None):
        super().__init__(msg)
        self.reset = reset


class Transient(Exception):
    """Overloaded / 429 / 5xx / network / timeout: retry the same batch after a backoff."""


USAGE = re.compile(r'usage limit|limit reached|hit your limit|reached your limit|5-hour limit|weekly limit|'
                   r'session limit|out of extra usage', re.I)
TRANSIENT = re.compile(r'overloaded|rate.?limit|\b429\b|\b529\b|\b50[0-4]\b|timed? ?out|ECONNRESET|socket hang up|'
                       r'network|fetch failed|EAI_AGAIN', re.I)
RESET_EPOCH = re.compile(r'\|(\d{10})\b')
RESET_CLOCK = re.compile(r'resets?\s+(?:at\s+)?(?:([A-Z][a-z]{2})\s+(\d{1,2}),?\s+(?:at\s+)?)?(\d{1,2})(?::(\d{2}))?\s*'
                         r'(am|pm)?', re.I)
MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']


def reset_time(msg):
    """Epoch seconds of the reset a limit message names ('...|1765990800' or 'resets 3am' / 'resets Dec 17, 3pm',
    local time), or None."""
    m = RESET_EPOCH.search(msg)
    if m:
        return int(m.group(1))
    m = RESET_CLOCK.search(msg)
    if not m:
        return None
    mon, day, hour, minute, ampm = m.groups()
    hour, minute = int(hour), int(minute or 0)
    if ampm:
        hour = hour % 12 + (12 if ampm.lower() == 'pm' else 0)
    if hour > 23 or minute > 59:
        return None
    now = time.localtime()
    month = MONTHS.index(mon.lower()) + 1 if mon and mon.lower() in MONTHS else now.tm_mon
    t = time.mktime((now.tm_year, month, int(day) if day else now.tm_mday, hour, minute, 0, 0, 0, -1))
    if t <= time.time() and not day:
        t += 86400
    return int(t)


def classify(msg, what):
    if USAGE.search(msg):
        raise RateLimited(msg, reset_time(msg))
    if TRANSIENT.search(msg):
        raise Transient(f'{what}: {msg}')
    raise RuntimeError(f'{what}: {msg}')


def load_jsonl(path):
    """Rows of a JSONL file; an incomplete last line (a file still being written) is skipped."""
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return rows


def drop_partial_tail(path):
    """Cuts an unfinished last line off an output file (a run killed in the middle of a write), so that the next row
    starts on its own line; returns the bytes removed. That file's row is captioned again."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return 0
    with open(p, 'rb+') as f:
        size = f.seek(0, 2)
        back = min(size, 1 << 20)
        f.seek(size - back)
        tail = f.read()
        if tail.endswith(b'\n'):
            return 0
        cut = tail.rfind(b'\n') + 1
        f.truncate(size - back + cut)
        return back - cut


class OtherDone:
    """Ids in other output files of the folder (another captioner's rows); refresh() reads what was appended."""

    def __init__(self, paths):
        self.paths, self.pos, self.ids = [Path(p) for p in paths], {}, set()

    def refresh(self):
        for p in self.paths:
            if not p.exists():
                continue
            if p.stat().st_size < self.pos.get(p, 0):   # rewritten shorter (rows taken out to be redone): read anew
                self.pos[p] = 0
            with open(p, 'rb') as f:
                f.seek(self.pos.get(p, 0))
                data = f.read()
            end = data.rfind(b'\n') + 1                 # complete lines only
            for line in data[:end].splitlines():
                try:
                    self.ids.add(json.loads(line)['id'])
                except (ValueError, KeyError, TypeError):      # also a read that starts inside a character
                    pass
            self.pos[p] = self.pos.get(p, 0) + end
        return self.ids


def user_message(batch, compact=False):
    return ('Write the captions for these files:\n```json\n'
            + json.dumps([{'id': r['id'], 'facts': r['facts']} for r in batch], ensure_ascii=False,
                         separators=(',', ':') if compact else None) + '\n```')


def parse_captions(text):
    """{'captions': [...]} from a model's text answer (code fences and <think> blocks removed)."""
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    m = re.search(r'```(?:json)?\s*(.*?)```', text, flags=re.S)
    if m:
        text = m.group(1)
    start = text.find('{')
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def parse_lines(text, file_id):
    """--plain: the three captions of one file from a 'short: / medium: / long:' answer."""
    got = dict((m[0].lower(), m[1].strip()) for m in re.findall(r'^\W*(short|medium|long)\W*:[ *]*(.+)$', text, flags=re.M | re.I))
    if set(got) != set(LEVELS):
        raise ValueError(f'not three labelled captions: {text[:200]!r}')
    return {'captions': [{'id': file_id, 'en': got}]}


def looped(text):
    """A caption that repeats itself: a 6-word sequence 3 or more times or a 10-word sequence twice (time phrases
    such as 'and a half minutes' recur in good long captions, so shorter repeats don't count)."""
    w = re.findall(r"[\w'’-]+", text.lower())
    for n, times in ((6, 3), (10, 2)):
        grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
        if any(grams.count(g) >= times for g in set(grams)):
            return True
    return False


def valid(row, langs=('en', 'uk')):
    if not all(isinstance(row.get(lang), dict) and all(isinstance(row[lang].get(k), str) and row[lang][k].strip()
                                                        for k in LEVELS) for lang in langs):
        return False
    return not any(looped(row[lang][k]) or len(row[lang][k].split()) > 1.6 * MAX_WORDS[k]
                   for lang in langs for k in LEVELS)


# ---------------------------------------------------------------- backends: (batch) -> (obj, usage dict)

def call_haiku(args, system, schema, batch):
    cmd = [args.claude, '-p', '--model', args.model, '--output-format', 'json', '--system-prompt', system,
           '--tools', '', '--strict-mcp-config', '--disable-slash-commands', '--no-session-persistence',
           '--json-schema', json.dumps(schema)]
    if args.effort:
        cmd += ['--effort', args.effort]
    env = {k: v for k, v in os.environ.items() if k != 'ANTHROPIC_API_KEY'}
    if args.max_thinking is not None:
        env['MAX_THINKING_TOKENS'] = str(args.max_thinking)
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        r = subprocess.run(cmd, input=user_message(batch), capture_output=True, text=True, timeout=args.timeout,
                           cwd=workdir, env=env)
    except subprocess.TimeoutExpired as e:
        raise Transient(f'claude timed out after {args.timeout} s') from e
    try:
        env_obj = json.loads(r.stdout)
    except json.JSONDecodeError:
        classify((r.stdout + r.stderr)[-2000:], f'claude exit {r.returncode}')
    if env_obj.get('is_error'):
        classify(str(env_obj.get('result', ''))[-2000:] + ' ' + json.dumps(env_obj.get('errors', ''))[:500],
                 'claude error')
    usage = dict(env_obj.get('usage') or {}, duration_ms=env_obj.get('duration_ms'),
                 total_cost_usd=env_obj.get('total_cost_usd'), model=args.model)
    obj = env_obj.get('structured_output')
    if not isinstance(obj, dict):
        obj = parse_captions(str(env_obj.get('result', '')))
    return obj, usage


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        msg = f'server {e.code}: {e.read().decode(errors="replace")[:500]}'
        raise (Transient if e.code in (429, 502, 503, 504) else RuntimeError)(msg) from e
    except urllib.error.URLError as e:              # refused / reset: the server is down or restarting
        if isinstance(e.reason, TimeoutError):
            raise
        raise Transient(f'server unreachable: {e.reason}') from e
    except ConnectionError as e:
        raise Transient(f'server connection lost: {e}') from e


# a character of a Ukrainian caption: Ukrainian letters, digits and punctuation ('"' and '\\' would break the JSON
# string). The first version only shut out Latin and Russian-only letters, and the model went to other scripts for
# the names it could not write: 'у стилі 皇后' for Queen, 'оकारीною'; 63 of 2,631 files of set 4.
UK_CHAR = "[А-ЩЬЮЯа-щьюяЄІЇєіїҐґ0-9 .,;:!?()'’ʼ«»/#%&+=№…♯♭–—-]"
NOTE = re.compile(r'(?<![A-Za-z#])[A-G][b#]?-?[0-9](?![0-9])')      # 'A4', 'F#5' in "high (mostly A4-F#5)"


def pattern_literal(text):
    """text as a literal of llama.cpp's schema-pattern subset; None for a text it cannot hold."""
    if not text or re.search(r'["\\^$\x00-\x1f]', text):
        return None
    return ''.join('[.]' if c == '.' else '\\' + c if c in '[](){}|*+?' else c for c in text)


def uk_latin(facts):
    """The Latin pieces a Ukrainian caption of this file may hold: its chord symbols, the note names of its register,
    and its artist name when that has no Cyrillic form ('the Beatles' also as 'Beatles' / 'The Beatles')."""
    allowed = set(map(str, facts.get('chords') or [])) | set(NOTE.findall(str(facts.get('register') or '')))
    name, name_uk = facts.get('composer_or_artist'), facts.get('composer_or_artist_uk')
    if name and (not name_uk or re.search('[A-Za-z]', str(name_uk))):
        for x in {str(name), str(name_uk or name)}:
            bare = re.sub(r'^the\s+', '', x, flags=re.I)
            allowed |= {x, bare} | ({'The ' + bare, 'the ' + bare} if bare != x else set())
    return allowed


def uk_pattern(batch, n):
    """Regex for one Ukrainian caption of up to n characters: UK_CHAR text plus the Latin pieces of the batch's files
    (uk_latin). Without the artist names 4 in 10 of them came out mangled ('у стилі Gайтвейш', 'зьотлз'), and note
    names were built from other files' chord symbols ('між Ab4 та Ab5' for A4-A5)."""
    allowed = set().union(*(uk_latin(r['facts']) for r in batch))
    lits = sorted({x for x in map(pattern_literal, allowed) if x}, key=lambda x: (-len(x), x))
    return f"^({'|'.join([UK_CHAR] + lits)}){{1,{n}}}$" if lits else f'^{UK_CHAR}{{1,{n}}}$'


def uk_clean(facts, row):
    """The file's Ukrainian captions hold only UK_CHAR text and the file's own Latin pieces (uk_latin), and none is
    under 0.4 of its English caption. The grammar allows the Latin pieces of the whole batch, and a Latin word that
    starts like one of them is forced to end as it: 'Тиха Radioheadthe Alan Parsons Project' / 'A' / 'A' for an
    R&B track of Take That. Such a file is captioned again, at the end of the run on its own."""
    lits = sorted(uk_latin(facts), key=len, reverse=True)
    for k in LEVELS:
        text = row['uk'][k]
        if len(text) < 0.4 * len(row['en'][k]):
            return False
        for x in lits:
            text = text.replace(x, ' ')
        if not re.fullmatch(UK_CHAR + '*', text):
            return False
    return True


def qwen_schema(schema, batch, uk_cyrillic=False, langs=('en', 'uk')):
    """The shared schema tightened for grammar-constrained decoding: exactly one caption per file of the batch (ids
    limited to the batch) and a length cap per string. 2026-12-16 run: one batch returned 1 of 10 captions with a
    normal stop, another looped inside a caption until the 12,000-token cap (425 s).
    uk_cyrillic: the Ukrainian strings also get uk_pattern. 2026-12-19, solo piano files: 27 of 69 had Latin pieces
    in a Ukrainian caption without it ('soli фортепіано', 'passage'), 0 of 5 of those with it."""
    s = copy.deepcopy(schema)
    arr = s['properties']['captions']
    arr['minItems'] = arr['maxItems'] = len(batch)
    item = arr['items']['properties']
    item['id'] = {'type': 'string', 'enum': [r['id'] for r in batch]}
    for lang in {'en', 'uk'} - set(langs):
        del item[lang]
        arr['items']['required'].remove(lang)
    for lang in langs:
        for lv, n in MAX_CHARS.items():
            if lang == 'uk' and uk_cyrillic:
                item[lang]['properties'][lv]['pattern'] = uk_pattern(batch, n)
            else:
                item[lang]['properties'][lv]['maxLength'] = n
    return s


def english_facts(facts):
    """The facts without their Ukrainian names, for --langs en."""
    out = {k: v for k, v in facts.items() if not k.endswith('_uk')}
    return dict(out, instruments=[{k: v for k, v in i.items() if k != 'uk'} for i in facts.get('instruments', [])])


def call_qwen(args, system, schema, batch):
    if 'uk' not in args.langs:
        batch = [dict(r, facts=english_facts(r['facts'])) for r in batch]
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user_message(batch, args.compact)}]
    extra = json.loads(args.extra_body) if args.extra_body else {}
    schema = qwen_schema(schema, batch, args.uk_cyrillic, args.langs)
    if args.backend == 'ollama':
        body = dict(model=args.model, messages=messages, stream=False, think=False,
                    options=dict(temperature=args.temperature, num_ctx=args.num_ctx, num_predict=args.max_tokens))
        if not args.no_schema:
            body['format'] = schema
        body.update(extra)
        out = post(args.url.rstrip('/') + '/api/chat', body, args.timeout)
        msg = out['message']
        usage = dict(prompt_tokens=out.get('prompt_eval_count'), completion_tokens=out.get('eval_count'),
                     prompt_s=(out.get('prompt_eval_duration') or 0) / 1e9, decode_s=(out.get('eval_duration') or 0) / 1e9,
                     thinking_chars=len(msg.get('thinking') or ''))
        return parse_captions(msg.get('content') or ''), usage
    body = dict(model=args.model, messages=messages, temperature=args.temperature, max_tokens=args.max_tokens,
                chat_template_kwargs={'enable_thinking': False})
    if not args.no_schema and not args.plain:
        body['response_format'] = {'type': 'json_schema',
                                   'json_schema': {'name': 'captions', 'schema': schema, 'strict': True}}
    body.update(extra)
    out = post(args.url.rstrip('/') + '/chat/completions', body, args.timeout)
    msg = out['choices'][0]['message']
    content = msg.get('content') or ''
    think = (msg.get('reasoning_content') or '') + ''.join(re.findall(r'<think>(.*?)</think>', content, flags=re.S))
    usage = dict(out.get('usage') or {}, thinking_chars=len(think), finish=out['choices'][0].get('finish_reason'))
    t = out.get('timings')
    if t:   # llama-server
        usage.update(prompt_tps=t.get('prompt_per_second'), decode_tps=t.get('predicted_per_second'),
                     cached_tokens=t.get('cache_n'))
    return parse_lines(content, batch[0]['id']) if args.plain else parse_captions(content), usage


# ---------------------------------------------------------------- run

def parse_stop_at(s):
    """Epoch seconds of 'HH:MM' (the next such time) or 'YYYY-MM-DD HH:MM', local time; None for None."""
    if not s:
        return None
    if re.fullmatch(r'\d{1,2}:\d{2}', s):
        h, m = map(int, s.split(':'))
        now = time.localtime()
        t = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, h, m, 0, 0, 0, -1))
        return t + 86400 if t <= time.time() else t
    return time.mktime(time.strptime(s, '%Y-%m-%d %H:%M'))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('captioner', choices=['haiku', 'qwen'])
    p.add_argument('--dir', default='results/caption_pilot', help='folder with facts.jsonl; outputs go here too')
    p.add_argument('--name', default=None, help='output name (default: the captioner)')
    p.add_argument('--prompt', default=str(HERE / 'prompt.md'), help='system prompt file (same for both captioners)')
    p.add_argument('--langs', nargs='+', default=['en', 'uk'], choices=['en', 'uk'],
                   help='qwen: languages to write; en alone goes with --prompt prompt_en.md, clean.py then writes the Ukrainian')
    p.add_argument('--limit', type=int, default=1000, help='first N files of facts.jsonl (the pilot = 1000)')
    p.add_argument('--batch', type=int, default=10, help='files per request (same for both captioners)')
    p.add_argument('--parallel', type=int, default=1, help='requests at once')
    p.add_argument('--timeout', type=int, default=900, help='seconds per request')
    p.add_argument('--model', default=None, help='haiku: Claude model alias (default haiku); qwen: server model name')
    p.add_argument('--claude', default='claude', help='haiku: path of the claude CLI')
    p.add_argument('--workdir', default=os.path.expanduser('~/.cache/caption_pilot_cwd'),
                   help='haiku: empty folder the CLI runs in (no CLAUDE.md, no project memory)')
    p.add_argument('--effort', default='low', help='haiku: Claude Code effort level ("" = CLI default)')
    p.add_argument('--max-thinking', type=int, default=None, help='haiku: MAX_THINKING_TOKENS for the CLI (0 = off)')
    p.add_argument('--backend', choices=['openai', 'ollama'], default='openai', help='qwen: server API')
    p.add_argument('--url', default='http://localhost:8080/v1', help='qwen: base URL (openai: .../v1; ollama: host)')
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--max-tokens', type=int, default=8192, help='qwen: output token cap per request')
    p.add_argument('--num-ctx', type=int, default=32768, help='qwen + ollama: context')
    p.add_argument('--no-schema', action='store_true', help='qwen: no JSON-schema constrained output')
    p.add_argument('--plain', action='store_true',
                   help='qwen, --langs en: one file per request, three labelled lines instead of JSON (--prompt prompt_en_plain.md); '
                        "without a grammar llama-server can pick the tokens on the GPU (-bs, no --reasoning-budget)")
    p.add_argument('--compact', action='store_true', help='qwen: the facts without spaces after , and : (fewer prompt tokens)')
    p.add_argument('--extra-body', default=None, help='qwen: JSON merged into the request body')
    p.add_argument('--uk-cyrillic', action='store_true',
                   help="qwen: the grammar keeps Latin letters out of the Ukrainian captions, except the batch's chord "
                        "symbols and artist names without a Ukrainian form")
    p.add_argument('--wait-on-limit', action='store_true',
                   help='haiku: at the 5-hour / weekly cap pause until it resets (time from the message, else probe '
                        'every 20 min) instead of stopping')
    p.add_argument('--stop-at', default=None, help="no new requests after this local time: 'HH:MM' (next one) or "
                                                   "'YYYY-MM-DD HH:MM'")
    p.add_argument('--stop-file', default=None,
                   help='no new requests once this file exists; the requests in flight finish and are written')
    p.add_argument('--pause-file', default=None,
                   help='no new requests while this file exists; the run goes on when it is removed (usage_hold.sh)')
    p.add_argument('--follow', default=None,
                   help="prepare.py's log: facts.jsonl is still growing; keep taking new rows until the log has its "
                        "'exit' line")
    p.add_argument('--also-done', nargs='*', default=[], metavar='NAME',
                   help="other outputs of the folder whose files count as done (e.g. 'haiku' for a qwen run), also "
                        "rows they get during this run")
    p.add_argument('--reverse', action='store_true', help='last batches first (the other captioner takes the front)')
    p.add_argument('--status', action='store_true',
                   help="print '<fact rows> <captioned, --also-done included> <1 if the facts are complete>' and stop")
    p.add_argument('--dry-run', action='store_true', help='print the first request and stop')
    args = p.parse_args()
    if args.plain:
        if args.captioner != 'qwen' or args.langs != ['en']:
            p.error('--plain needs qwen and --langs en')
        args.batch = 1
    args.model = args.model or ('haiku' if args.captioner == 'haiku' else 'qwen')
    name = args.name or args.captioner
    d = Path(args.dir)
    out_path, err_path = d / f'{name}.jsonl', d / f'{name}.errors.jsonl'

    system = Path(args.prompt).read_text()
    schema = json.loads((HERE / 'schema.json').read_text())
    facts = load_jsonl(d / 'facts.jsonl')[:args.limit]
    other = OtherDone([d / f'{n}.jsonl' for n in args.also_done if n != name])
    own = OtherDone([out_path]).refresh()
    if args.status:
        log = d / 'prepare.log'
        fin = not log.exists() or any(line.startswith('exit') for line in log.read_text().splitlines())
        print(len(facts), len({r['id'] for r in facts} & (own | other.refresh())), int(fin))
        return
    if not facts:
        sys.exit(f'no {d}/facts.jsonl: run tools/caption_pilot/prepare.sh first')
    if not args.dry_run:
        for path in (out_path, err_path):
            cut = drop_partial_tail(path)
            if cut:
                print(f'{path}: unfinished last line removed ({cut} bytes)', flush=True)
        own = OtherDone([out_path]).refresh()
    done = own | other.refresh()
    todo = [r for r in facts if r['id'] not in done]
    if args.captioner == 'haiku' and os.environ.get('ANTHROPIC_API_KEY'):
        print('note: ANTHROPIC_API_KEY is set; it is removed for the claude calls so they use the subscription')
    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    if args.dry_run:
        print('SYSTEM:\n' + system[:600] + '...\n\nUSER:\n' + user_message(batches[0] if batches else facts[:1]))
        return
    by_other = f" ({len(other.ids - own)} by {' / '.join(args.also_done)})" if other.paths else ''
    print(f'{name}: {len(facts)} files, {len(done)} done{by_other}, {len(todo)} to do in {len(batches)} batches of '
          f'{args.batch}, {args.parallel} at a time{", last first" if args.reverse else ""} -> {out_path}', flush=True)
    call = call_haiku if args.captioner == 'haiku' else call_qwen
    lock = threading.Lock()
    stop = threading.Event()
    stats = dict(files=0, failed=0, skipped=0, t0=time.time(), pause_until=0.0, paused_s=0.0)
    stop_at = parse_stop_at(args.stop_at)
    stop_file = Path(args.stop_file) if args.stop_file else None
    pause_file = Path(args.pause_file) if args.pause_file else None
    hold = dict(on=False, t0=0.0)
    uk_check = args.captioner == 'qwen' and args.uk_cyrillic and 'uk' in args.langs
    if stop_at:
        print(f'no new requests after {time.strftime("%a %H:%M", time.localtime(stop_at))}', flush=True)

    def past_stop():
        if stop_at and time.time() >= stop_at and not stop.is_set():
            stop.set()
            print(f'\nstop time {time.strftime("%H:%M", time.localtime(stop_at))} reached: no new requests '
                  f'(rerun the same command to resume)', flush=True)
        if stop_file and not stop.is_set() and stop_file.exists():
            stop.set()
            print(f'\n{time.strftime("%H:%M")} {stop_file} exists: no new requests, the ones in flight finish '
                  f'(rerun the same command to resume)', flush=True)
        return stop.is_set()

    def held():
        """True while the pause file exists; the time on hold counts as paused."""
        on = bool(pause_file and pause_file.exists())
        with lock:
            if on and not hold['on']:
                hold.update(on=True, t0=time.time())
                print(f'\n{time.strftime("%H:%M")} {pause_file} exists: no new requests until it is removed',
                      flush=True)
            elif hold['on'] and not on:
                hold['on'] = False
                stats['paused_s'] += time.time() - hold['t0']
                print(f'\n{time.strftime("%H:%M")} {pause_file} removed: going on', flush=True)
        return on

    def wait_pause():
        while not past_stop():
            left = stats['pause_until'] - time.time()
            if held():
                time.sleep(15)
            elif left > 0:
                time.sleep(min(left, 60))
            else:
                return

    def run(batch, k):
        attempt = 0
        while True:
            wait_pause()
            if stop.is_set():
                return
            if other.paths:                         # files the other captioner has finished in the meantime
                with lock:
                    taken = other.refresh()
                    n = len(batch)
                    batch = [r for r in batch if r['id'] not in taken]
                    stats['skipped'] += n - len(batch)
                if not batch:
                    return
            t = time.time()
            try:
                obj, usage = call(args, system, schema, batch)
                rows = {str(c.get('id')): c for c in obj.get('captions', []) if isinstance(c, dict)}
                err = None
                break
            except RateLimited as e:
                if not args.wait_on_limit:
                    stop.set()
                    print(f'\nusage limit hit, stopping (rerun the same command later to resume):\n{e}', flush=True)
                    return
                until = (e.reset + 90) if e.reset and e.reset > time.time() else time.time() + 20 * 60
                until = min(until, time.time() + 6 * 3600)
                with lock:
                    if until > stats['pause_until'] + 30:
                        stats['paused_s'] += until - max(time.time(), stats['pause_until'])
                        stats['pause_until'] = until
                        print(f"\n{time.strftime('%H:%M')} usage limit: pausing until "
                              f"{time.strftime('%a %H:%M', time.localtime(until))}"
                              f"{'' if e.reset else ' (no reset time in the message; then probing again)'}\n"
                              f"  {str(e)[:300]}", flush=True)
            except Transient as e:
                attempt += 1
                if attempt > 6:
                    rows, usage, err = {}, {}, repr(e)[:3000]
                    break
                delay = min(30 * 2 ** (attempt - 1), 900)
                print(f'  batch {k}: temporary error, retry {attempt}/6 in {delay} s: {str(e)[:200]}', flush=True)
                time.sleep(delay)
            except Exception as e:  # noqa: BLE001 -- any other failure: log it, retry the files one by one later
                rows, usage, err = {}, {}, repr(e)[:3000]
                break
        secs = (time.time() - t) / len(batch)
        with lock:
            missing = []
            with open(out_path, 'a') as fo:
                for r in batch:
                    c = rows.get(r['id'])
                    if c and valid(c, args.langs) and (not uk_check or uk_clean(r['facts'], c)):
                        fo.write(json.dumps(dict(id=r['id'], **{g: {x: c[g][x].strip() for x in LEVELS} for g in args.langs}, batch=k,
                                                 seconds=round(secs, 2), usage=usage, captioner=name),
                                            ensure_ascii=False) + '\n')
                        stats['files'] += 1
                    else:
                        missing.append(r['id'])
            if missing:
                stats['failed'] += len(missing)
                with open(err_path, 'a') as fe:
                    fe.write(json.dumps(dict(batch=k, missing=missing, error=err, usage=usage)) + '\n')
            el = time.time() - stats['t0']
            work = max(el - stats['paused_s'], 1)
            left = ((len(todo) - stats['files'] - stats['failed'] - stats['skipped']) * work
                    / max(stats['files'] + stats['failed'], 1))
            print(f"  {time.strftime('%H:%M')} batch {k}: {len(batch) - len(missing)}/{len(batch)} ok, "
                  f"{secs:.1f} s/file | total {stats['files']} ok, {stats['failed']} failed, {el / 60:.0f} min "
                  f"({stats['paused_s'] / 60:.0f} paused), ~{left / 60:.0f} min of work left", flush=True)
            return missing

    def prepare_finished():
        p = Path(args.follow)
        return p.exists() and any(line.startswith('exit') for line in p.read_text().splitlines())

    retry, rnd = [], 0
    while True:
        prefix = f'{rnd}-' if rnd else ''
        with ThreadPoolExecutor(args.parallel) as ex:
            order = list(enumerate(batches))[::-1 if args.reverse else 1]
            for f in as_completed([ex.submit(run, b, f'{prefix}{k}' if rnd else k) for k, b in order]):
                retry += f.result() or []
        if stop.is_set() or not args.follow:
            break
        # --follow: facts.jsonl is still being written by prepare.py; take the new rows, wait while there are none
        finished = prepare_finished()
        facts = load_jsonl(d / 'facts.jsonl')[:args.limit]
        have = {r['id'] for r in load_jsonl(out_path)} | set(retry) | other.refresh()
        new = [r for r in facts if r['id'] not in have]
        if not new:
            if finished:
                break
            for _ in range(6):                      # 60 s, checking the stop time
                if past_stop():
                    break
                time.sleep(10)
            batches = []
            continue
        rnd += 1
        todo = todo + new
        batches = [new[i:i + args.batch] for i in range(0, len(new), args.batch)]
        print(f'{time.strftime("%H:%M")} {len(new)} new files in facts.jsonl (round {rnd})', flush=True)
    if retry and not stop.is_set():
        print(f'retrying {len(retry)} files one at a time', flush=True)
        by_id = {r['id']: r for r in facts}
        with ThreadPoolExecutor(args.parallel) as ex:
            list(ex.map(lambda kr: run([by_id[kr[1]]], f'r{kr[0]}'), enumerate(retry)))
    ids = {r['id'] for r in facts}
    n_done = len({r['id'] for r in load_jsonl(out_path)} & ids)
    n_other = len(other.refresh() & ids) if other.paths else 0
    print(f'{name}: {n_done}/{len(facts)} files captioned -> {out_path}'
          + (f"; {n_other} more by {' / '.join(args.also_done)}" if other.paths else ''))


if __name__ == '__main__':
    main()
