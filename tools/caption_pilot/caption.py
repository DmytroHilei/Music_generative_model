"""
Caption pilot, step 2: send the facts to a captioner in batches and store six captions per file (EN / UK x short /
medium / long). Both captioners get the same system prompt (prompt.md), the same batches and the same JSON schema.

    # Claude Haiku through Claude Code (your Max subscription; ANTHROPIC_API_KEY must be unset or it bills the API)
    .venv/bin/python tools/caption_pilot/caption.py haiku --limit 1000

    # a local Qwen behind an OpenAI-compatible server (llama-server, vLLM, LM Studio) or Ollama's own API
    .venv/bin/python tools/caption_pilot/caption.py qwen --url http://localhost:8080/v1 --model qwen --limit 1000
    .venv/bin/python tools/caption_pilot/caption.py qwen --backend ollama --url http://localhost:11434 --model <tag>

Resumable: ids already in the output file are skipped, so rerun the same command after a stop or a rate limit.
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


def user_message(batch):
    return ('Write the captions for these files:\n```json\n'
            + json.dumps([{'id': r['id'], 'facts': r['facts']} for r in batch], ensure_ascii=False) + '\n```')


def parse_captions(text):
    """{'captions': [...]} from a model's text answer (code fences and <think> blocks removed)."""
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    m = re.search(r'```(?:json)?\s*(.*?)```', text, flags=re.S)
    if m:
        text = m.group(1)
    start = text.find('{')
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def looped(text):
    """A caption that repeats itself: a 6-word sequence 3 or more times or a 10-word sequence twice (time phrases
    such as 'and a half minutes' recur in good long captions, so shorter repeats don't count)."""
    w = re.findall(r"[\w'’-]+", text.lower())
    for n, times in ((6, 3), (10, 2)):
        grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
        if any(grams.count(g) >= times for g in set(grams)):
            return True
    return False


def valid(row):
    if not all(isinstance(row.get(lang), dict) and all(isinstance(row[lang].get(k), str) and row[lang][k].strip()
                                                        for k in LEVELS) for lang in ('en', 'uk')):
        return False
    return not any(looped(row[lang][k]) or len(row[lang][k].split()) > 1.6 * MAX_WORDS[k]
                   for lang in ('en', 'uk') for k in LEVELS)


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
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def qwen_schema(schema, batch):
    """The shared schema tightened for grammar-constrained decoding: exactly one caption per file of the batch (ids
    limited to the batch) and a length cap per string. 2026-12-16 run: one batch returned 1 of 10 captions with a
    normal stop, another looped inside a caption until the 12,000-token cap (425 s)."""
    s = copy.deepcopy(schema)
    arr = s['properties']['captions']
    arr['minItems'] = arr['maxItems'] = len(batch)
    item = arr['items']['properties']
    item['id'] = {'type': 'string', 'enum': [r['id'] for r in batch]}
    for lang in ('en', 'uk'):
        for lv, n in MAX_CHARS.items():
            item[lang]['properties'][lv]['maxLength'] = n
    return s


def call_qwen(args, system, schema, batch):
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user_message(batch)}]
    extra = json.loads(args.extra_body) if args.extra_body else {}
    schema = qwen_schema(schema, batch)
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
    if not args.no_schema:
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
    return parse_captions(content), usage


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
    p.add_argument('--extra-body', default=None, help='qwen: JSON merged into the request body')
    p.add_argument('--wait-on-limit', action='store_true',
                   help='haiku: at the 5-hour / weekly cap pause until it resets (time from the message, else probe '
                        'every 20 min) instead of stopping')
    p.add_argument('--stop-at', default=None, help="no new requests after this local time: 'HH:MM' (next one) or "
                                                   "'YYYY-MM-DD HH:MM'")
    p.add_argument('--follow', default=None,
                   help="prepare.py's log: facts.jsonl is still growing; keep taking new rows until the log has its "
                        "'exit' line")
    p.add_argument('--dry-run', action='store_true', help='print the first request and stop')
    args = p.parse_args()
    args.model = args.model or ('haiku' if args.captioner == 'haiku' else 'qwen')
    name = args.name or args.captioner
    d = Path(args.dir)
    out_path, err_path = d / f'{name}.jsonl', d / f'{name}.errors.jsonl'

    system = Path(args.prompt).read_text()
    schema = json.loads((HERE / 'schema.json').read_text())
    facts = load_jsonl(d / 'facts.jsonl')[:args.limit]
    if not facts:
        sys.exit(f'no {d}/facts.jsonl: run tools/caption_pilot/prepare.sh first')
    done = {r['id'] for r in load_jsonl(out_path)}
    todo = [r for r in facts if r['id'] not in done]
    if args.captioner == 'haiku' and os.environ.get('ANTHROPIC_API_KEY'):
        print('note: ANTHROPIC_API_KEY is set; it is removed for the claude calls so they use the subscription')
    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    if args.dry_run:
        print('SYSTEM:\n' + system[:600] + '...\n\nUSER:\n' + user_message(batches[0] if batches else facts[:1]))
        return
    print(f'{name}: {len(facts)} files, {len(done)} done, {len(todo)} to do in {len(batches)} batches of {args.batch}, '
          f'{args.parallel} at a time -> {out_path}', flush=True)
    call = call_haiku if args.captioner == 'haiku' else call_qwen
    lock = threading.Lock()
    stop = threading.Event()
    stats = dict(files=0, failed=0, t0=time.time(), pause_until=0.0, paused_s=0.0)
    stop_at = parse_stop_at(args.stop_at)
    if stop_at:
        print(f'no new requests after {time.strftime("%a %H:%M", time.localtime(stop_at))}', flush=True)

    def past_stop():
        if stop_at and time.time() >= stop_at and not stop.is_set():
            stop.set()
            print(f'\nstop time {time.strftime("%H:%M", time.localtime(stop_at))} reached: no new requests '
                  f'(rerun the same command to resume)', flush=True)
        return stop.is_set()

    def wait_pause():
        while not past_stop():
            left = stats['pause_until'] - time.time()
            if left <= 0:
                return
            time.sleep(min(left, 60))

    def run(batch, k):
        attempt = 0
        while True:
            wait_pause()
            if stop.is_set():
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
                    if c and valid(c):
                        fo.write(json.dumps(dict(id=r['id'], en={x: c['en'][x].strip() for x in LEVELS},
                                                 uk={x: c['uk'][x].strip() for x in LEVELS}, batch=k,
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
            left = (len(todo) - stats['files'] - stats['failed']) * work / max(stats['files'] + stats['failed'], 1)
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
            for f in as_completed([ex.submit(run, b, f'{prefix}{k}' if rnd else k) for k, b in enumerate(batches)]):
                retry += f.result() or []
        if stop.is_set() or not args.follow:
            break
        # --follow: facts.jsonl is still being written by prepare.py; take the new rows, wait while there are none
        finished = prepare_finished()
        facts = load_jsonl(d / 'facts.jsonl')[:args.limit]
        have = {r['id'] for r in load_jsonl(out_path)} | set(retry)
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
    n_done = len({r['id'] for r in load_jsonl(out_path)} & {r['id'] for r in facts})
    print(f'{name}: {n_done}/{len(facts)} files captioned -> {out_path}')


if __name__ == '__main__':
    main()
