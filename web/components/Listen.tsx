// Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
'use client';

// The home page's sample cards (docs/listen) and the faint piano-roll bars behind the headline.

import { useEffect, useState } from 'react';
import Roll from './Roll';
import { Pause, Play } from './Icons';
import { useApp } from '@/lib/app';
import { translateAny } from '@/lib/i18n';
import { familyOf, type Note } from '@/lib/notes';
import { Player } from '@/lib/synth';

type Sample = { name: string; prompt: string; instruments: string; n_notes: number; duration_s: number; notes?: Note[] };

const THUMB_S = 12;

// one card per prompt, with its first seconds as the thumbnail
export function useSamples(): Sample[] {
  const [samples, setSamples] = useState<Sample[]>([]);
  useEffect(() => {
    let live = true;
    void (async () => {
      const index: Sample[] = await (await fetch('/listen/index.json')).json();
      const loaded = await Promise.all(index.map(async (s) => ({ ...s, notes: await (await fetch(`/listen/${s.name}.json`)).json() as Note[] })));
      if (live) setSamples(loaded);
    })().catch(() => {});
    return () => { live = false; };
  }, []);
  return samples;
}

// skip a sparse opening: start a second before the 9th note
const startOf = (notes: Note[]) => Math.max(0, (notes[Math.min(8, notes.length - 1)]?.[0] ?? 0) - 1);
const PREVIEW_S = 30;

function SampleCard({ s, onUse }: { s: Sample; onUse: (p: string) => void }) {
  const [playing, setPlaying] = useState(false);
  const [player] = useState(() => new Player(
    () => s.notes ?? [], () => setPlaying(false), () => startOf(s.notes ?? []) + PREVIEW_S, () => setPlaying(false),
  ));
  useEffect(() => () => player.stop(), [player]);
  const start = startOf(s.notes ?? []);
  const thumb = (s.notes ?? []).filter((n) => n[0] >= start && n[0] < start + THUMB_S).map((n) => [n[0] - start, n[1], n[2], n[3], n[4]] as Note);
  const { lang, t } = useApp();
  return (
    <div className="card">
      <Roll notes={thumb} duration={THUMB_S} thumb />
      <div className="prompt">{s.prompt}</div>
      <div className="foot">
        <span>{s.instruments.split(' · ').map((x) => translateAny(lang, x)).join(' · ')}</span>
        <div className="card-actions">
          <button type="button" className="act ctl icon" aria-label={playing ? t('Stop') : t('Play {prompt}', { prompt: s.prompt })}
            onClick={() => { if (player.playing) { player.stop(0); setPlaying(false); } else { void player.play(start); setPlaying(true); } }}>
            {playing ? <Pause size={14} /> : <Play size={14} />}
          </button>
          <button type="button" className="act" onClick={() => onUse(s.prompt)}>{t('Use prompt')}</button>
        </div>
      </div>
    </div>
  );
}

export function ListenFirst({ samples, onUse }: { samples: Sample[]; onUse: (p: string) => void }) {
  const { t } = useApp();
  return (
    <section className="listen" aria-labelledby="listen-title">
      <div className="listen-head">
        <h2 id="listen-title">{t('Listen first')}</h2>
        <span>{t('Written by musicar-L v3 from the prompt alone. Use one as a starting point.')}</span>
      </div>
      <div className="cards">
        {samples.map((s) => <SampleCard key={s.name} s={s} onUse={onUse} />)}
      </div>
    </section>
  );
}

// eight seconds of the jazz piece, stretched across the hero: the piano's top voice above the headline, the bass below
// the text
const HERO_FROM = 8;
const HERO_S = 8;
export function HeroBars({ samples }: { samples: Sample[] }) {
  const notes = samples.find((s) => s.name === 'jazz')?.notes ?? [];
  const part = notes.filter((n) => n[1] !== 128 && n[0] >= HERO_FROM && n[0] < HERO_FROM + HERO_S);
  const bars = part.filter((n) => familyOf(n[1]) === 'bass'
    || (n[2] >= 60 && !part.some((o) => o[2] > n[2] && Math.abs(o[0] - n[0]) < 0.06)));
  return (
    <div className="hero-bars" aria-hidden="true">
      {bars.map(([on, program, pitch, dur], i) => (
        <div key={i} style={{
          left: `${2 + ((on - HERO_FROM) / HERO_S) * 96}%`, top: familyOf(program) === 'bass' ? 218 + (45 - pitch) * 1.2 : 34 + (80 - pitch) * 2.5,
          width: `${Math.max((dur / HERO_S) * 96, 0.6)}%`, background: `var(--${familyOf(program)})`,
        }} />
      ))}
    </div>
  );
}
