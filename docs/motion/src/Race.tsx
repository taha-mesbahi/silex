import React from 'react';
import {interpolate, useCurrentFrame, useVideoConfig} from 'remotion';
import {Props, Stage, c, mono} from './ui';
// Medians from benchmarks/v0.5/prompt-4b.json, 2,000-token prompt. Played in real time.
const lanes = [
  {name: 'Silex 0.4', seconds: 4.148, color: c.muted},
  {name: 'Silex 0.5', seconds: 2.089, color: c.hot},
  {name: 'MLX-LM', seconds: 0.743, color: c.violet},
];
export const START = 0.5;
export const Race: React.FC<Props> = ({lang}) => {
  const {fps} = useVideoConfig();
  const t = Math.max(0, useCurrentFrame() / fps - START);
  const fr = lang === 'fr';
  const show = (v: number) => v.toFixed(2).replace('.', fr ? ',' : '.') + ' s';
  return (
    <Stage
      title={fr ? 'Lire un prompt de 2 000 tokens' : 'Reading a 2,000-token prompt'}
      aside={<div style={{fontFamily: mono, fontSize: 28, color: c.mint}}>{show(Math.min(t, lanes[0].seconds))}</div>}
      note={fr ? 'Temps réel · Apple M5 Pro · poids aléatoires aux dimensions de Qwen3 4B · médianes de 4 mesures' : 'Real time · Apple M5 Pro · random weights with Qwen3 4B dimensions · medians of 4 runs'}
    >
      <div style={{display: 'grid', gap: 30}}>
        {lanes.map((lane) => {
          const done = t >= lane.seconds;
          const pop = interpolate(t - lane.seconds, [0, 0.25], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
          return (
            <div key={lane.name} style={{display: 'grid', gridTemplateColumns: '170px 1fr 250px', alignItems: 'center', gap: 26}}>
              <div style={{fontSize: 28, fontWeight: 600, color: lane.name === 'Silex 0.5' ? c.hot : c.ink}}>{lane.name}</div>
              <div style={{height: 30, borderRadius: 6, background: c.panel, border: `1px solid ${c.line}`, overflow: 'hidden'}}>
                <div style={{height: '100%', width: `${100 * Math.min(1, t / lane.seconds)}%`, background: lane.color}} />
              </div>
              <div style={{opacity: done ? pop : 0, transform: `translateX(${(1 - pop) * -14}px)`, whiteSpace: 'nowrap'}}>
                <span style={{fontFamily: mono, fontSize: 30, color: c.ink}}>{show(lane.seconds)}</span>
                <span style={{fontSize: 19, color: c.muted, marginLeft: 12}}>{fr ? 'premier token' : 'first token'}</span>
              </div>
            </div>
          );
        })}
      </div>
    </Stage>
  );
};
