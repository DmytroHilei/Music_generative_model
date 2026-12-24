# musicar web

The chat page for musicar (design: `context/inference/app.md` "UI decisions" and "Browser audio"; look: the design canvas of 2026-10-28).
Next.js 15, App Router, plain CSS; chats in the browser's IndexedDB. Every engine call is in `lib/engine.ts`.

## Run

```bash
cd web
npm install
npm run dev            # http://localhost:3000, mock engine by default
```

Settings (sidebar) picks the engine:

- **Mock**: replays the `docs/listen` pieces (`public/listen/*.json`) at the laptop's speed. No GPU.
- **Laptop engine**: `python -m musicar.serve` on 127.0.0.1:8000. `next dev` forwards this site's `/v1` there
  (`next.config.ts`), so no CORS is needed. `ENGINE_URL=http://127.0.0.1:8011 npm run dev` forwards elsewhere.
- **Engine URL**: an engine on another address (Tailscale later); the engine must then send CORS headers.

`NEXT_PUBLIC_ENGINE=` (empty) makes the laptop engine the default instead of the mock.

## Sound

Pieces play with the MuseScore_General GM SoundFont v0.2 (`MuseScore_General.sf3`, 39.9 MB, MIT; FluidR3Mono with
the weakest instruments replaced) through spessasynth_lib in an AudioWorklet, then a gentle compressor
(`master` in `lib/sound.ts`) so dense passages don't clip. FluidR3 in stereo (the laptop's MP3s) sounded best in a
side-by-side test (2026-10-28) but is 148 MB. `scripts/assets.mjs` runs before
`dev` and `build`: it copies spessasynth's worklet processor into `public/` and downloads the soundfont into
`public/soundfont/` (checked against its SHA-256); both are gitignored. The browser fetches the soundfont once, on
the first play or Compose. If it can't load, playback falls back to a small built-in synth.

**MP3**: rendered in the browser with the same soundfont and compressor in an OfflineAudioContext, the peak
normalised to -1 dBFS, then encoded with LAME (wasm-media-encoders, VBR quality 2). A 1-minute piece takes about 2 s.

Versions are pinned (`spessasynth_lib` 4.3.14 with `spessasynth_core` 4.3.20 through `overrides`, as the lib asks for
`latest`).

## Deploy (Vercel)

1. vercel.com → Add New → Project → import the GitHub repository.
2. **Root Directory: `web`**. Vercel detects Next.js; the default build command runs `prebuild`, which fetches the
   soundfont.
3. Production deploys come from `main`; another branch deploys as a preview (or set it under Settings → Git →
   Production Branch).
4. Optional, Settings → Git → Ignored Build Step: `git diff --quiet HEAD^ HEAD -- .` skips builds for commits that
   don't touch `web/`.

On Vercel the page works with the mock engine. The laptop engine needs to be reachable (Tailscale Funnel) and to
send CORS headers for the Vercel origin; then set `NEXT_PUBLIC_ENGINE=https://<laptop>.ts.net` in the project's
environment variables. The `/v1` forwarding in `next.config.ts` is for `next dev` only.

## Layout

| path | what |
|---|---|
| `app/page.tsx` | home: prompt box (typing examples, Tab, dice), ingredient chips, sample cards |
| `app/chat/[id]/page.tsx` | a chat: prompts and their pieces; `/chat/new` is an empty chat |
| `lib/app.tsx` | settings, chats and the runner (generate → event stream → piece), kept across pages |
| `lib/engine.ts` | the `/v1` client (fetch + streamed server-sent events) and the engine choice |
| `lib/mock.ts` | the mock engine |
| `lib/sound.ts` | the SoundFont and the page's one synthesizer (spessasynth_lib) |
| `lib/synth.ts` | the player: schedules notes ahead of the playhead, also while they stream; fallback synth |
| `lib/render.ts` | MP3: offline render + LAME |
| `lib/midi.ts` | MIDI file, written in the browser |
| `scripts/assets.mjs` | worklet processor + soundfont into `public/` (runs before dev and build) |
| `lib/vocab.ts` | caption vocabulary: random prompts, chips, composer checks |
| `components/Roll.tsx` | the canvas piano roll (piece card and thumbnails) |
| `scripts/listen_to_json.py` | `docs/listen` MIDI → `public/listen` (run from the repository root with `.venv/bin/python`) |

## The private V3 server (2026-12-24)

V3 (`r0_pfinh`) learned from captions written by Claude Haiku, so it stays off the Hub, the Space and the Vercel page. It runs on the
laptop, reachable only from the owner's tailnet devices, and the engine also wants an invite token:

| piece | what |
|---|---|
| `musicar-engine-v3.service` (user unit) | `python -m musicar.serve --config config/serve/engine_v3.toml --port 8001` on `.venv-cuda`, MemoryMax 7G; own token store (`~/.local/share/musicar/serve_v3/`), no GitHub sign-in route |
| `musicar-web-v3.service` (user unit) | `next start -p 3001` of this folder, built with `NEXT_PUBLIC_PRESET_SET=v3 NEXT_PUBLIC_ENGINE= ENGINE_URL=http://127.0.0.1:8001 npm run build` (the rewrite is fixed at build time) |
| Tailscale Serve, tailnet only (2026-12-24, was Funnel) | `tailscale serve --bg --https=10000 http://127.0.0.1:3001` (off: `tailscale serve --https=10000 off`); both units are enabled, so they start at boot |

The `v3` preset set shows two presets the engine resolves by name: **tuned** (default; the V3 search's winner f1,
`config/generate/caption_v3.toml`) and **previous** (`caption_v2` as shipped). A new invite:
`.venv/bin/python -m musicar.serve.tokens add <name> --config config/serve/engine_v3.toml`, then send
`https://<laptop>.ts.net:10000/?invite=<token>` (the page takes the token out of the address bar).

The blind test of the two presets is at `/blind` on the same server: `tools/listen/blind_v3.py make` (both settings on V3,
`samples/blind_v3_tuned/`), then `tools/listen/blind_v3.py page` (into `public/blind/`, git-ignored), then rebuild. The page
has no access check of its own (only the tailnet), and its clips and key are not in the repository.
