import React from 'react';
import {Easing, interpolate, random, useCurrentFrame, useVideoConfig} from 'remotion';
import {Props, Stage, c, mono} from './ui';
const TOTAL = 128, SLOTS = 43, USED = 8, TICKS = 24, EVERY = 0.3, BEGIN = 1.4;
// Illustration of the cache. The share of loaded experts follows workshop-moe.json:
// 25,546 uploads for 283,840 selections, or 9%. The positions are arbitrary.
const LOADS_PER_TOKEN = (25546 / 283840) * USED;
const shuffled = (items: number[], seed: string) => items.map((e) => [random(`${seed}-${e}`), e]).sort((a, b) => a[0] - b[0]).map(([, e]) => e);
const history = (() => {
  const all = Array.from({length: TOTAL}, (_, i) => i);
  let cache = shuffled(all, 'start').slice(0, SLOTS);
  return Array.from({length: TICKS}, (_, tick) => {
    const loads = Math.floor((tick + 1) * LOADS_PER_TOKEN) - Math.floor(tick * LOADS_PER_TOKEN);
    const loaded = shuffled(all.filter((e) => !cache.includes(e)), `load-${tick}`).slice(0, loads);
    const used = new Set([...loaded, ...shuffled(cache, `use-${tick}`).slice(0, USED - loads)]);
    cache = [...used, ...cache.filter((e) => !used.has(e))].slice(0, SLOTS);
    return {used, loaded: new Set(loaded), cache: new Set(cache)};
  });
})();
export const Experts: React.FC<Props> = ({lang}) => {
  const {fps} = useVideoConfig();
  const t = useCurrentFrame() / fps;
  const fr = lang === 'fr';
  const shrink = interpolate(t, [0.6, BEGIN], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: Easing.inOut(Easing.cubic)});
  const state = history[Math.min(TICKS - 1, Math.max(0, Math.floor((t - BEGIN) / EVERY)))];
  const live = t >= BEGIN;
  const gib = 16.28 + (6.19 - 16.28) * shrink;
  const legend: [string, string][] = fr ? [[c.hot, 'utilisé'], [c.mint, 'lu sur le disque'], [c.violet, 'gardé en mémoire']] : [[c.hot, 'used by this token'], [c.mint, 'loaded from disk'], [c.violet, 'kept in memory']];
  return (
    <Stage title={fr ? 'Un modèle 30B dans 6 Gio' : 'A 30B model in 6 GiB'} note={fr ? 'Illustration d’une couche. Mémoire mesurée sur Qwen3 30B-A3B, avec 27 tokens/s au lieu de 113.' : 'Illustration of one layer. Memory measured on Qwen3 30B-A3B, at 27 tokens/s instead of 113.'}>
      <div style={{display: 'grid', gridTemplateColumns: '596px 1fr', gap: 56, alignItems: 'center'}}>
        <div>
          <div style={{display: 'grid', gridTemplateColumns: 'repeat(16, 31px)', gap: 6}}>
            {Array.from({length: TOTAL}, (_, i) => {
              const kept = state.cache.has(i);
              const color = live && state.loaded.has(i) ? c.mint : live && state.used.has(i) ? c.hot : c.violet;
              const opacity = kept ? (live && state.used.has(i) ? 1 : 0.55) : 0.55 * (1 - shrink);
              return <div key={i} style={{height: 22, borderRadius: 4, border: `1px solid ${c.line}`, background: c.panel}}><div style={{height: '100%', borderRadius: 3, background: color, opacity}} /></div>;
            })}
          </div>
          <div style={{display: 'flex', gap: 24, marginTop: 18, whiteSpace: 'nowrap', fontSize: 18, color: c.muted}}>
            {legend.map(([color, text]) => <div key={text} style={{display: 'flex', alignItems: 'center', gap: 8}}><div style={{width: 14, height: 14, borderRadius: 3, background: color}} />{text}</div>)}
          </div>
        </div>
        <div>
          <div style={{fontSize: 21, color: c.muted}}>{fr ? 'Mémoire du processus' : 'Process memory'}</div>
          <div style={{fontSize: 66, fontWeight: 500, letterSpacing: '-0.04em', color: c.ink, fontVariantNumeric: 'tabular-nums'}}>{gib.toFixed(2).replace('.', fr ? ',' : '.')}<span style={{fontSize: 26, color: c.muted, letterSpacing: 0}}> {fr ? 'Gio' : 'GiB'}</span></div>
          <div style={{height: 14, borderRadius: 7, background: c.panel, border: `1px solid ${c.line}`, marginTop: 10}}><div style={{height: '100%', borderRadius: 7, width: `${(gib / 16.28) * 100}%`, background: c.violet}} /></div>
          <div style={{fontFamily: mono, fontSize: 20, color: c.muted, marginTop: 18}}>{shrink < 0.5 ? TOTAL : SLOTS} / {TOTAL} {fr ? 'experts par couche' : 'experts per layer'}</div>
        </div>
      </div>
    </Stage>
  );
};
