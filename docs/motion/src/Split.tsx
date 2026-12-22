import React from 'react';
import {Easing, interpolate, useCurrentFrame, useVideoConfig} from 'remotion';
import {Props, Stage, c, mono} from './ui';
const clamp = {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'} as const;
const CELL = 26, GAP = 5, BITS = 22;
const bits = [1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1];
export const Split: React.FC<Props> = ({lang}) => {
  const {fps} = useVideoConfig();
  const t = useCurrentFrame() / fps;
  const fr = lang === 'fr';
  const ease = (a: number, b: number) => interpolate(t, [a, b], [0, 1], {...clamp, easing: Easing.inOut(Easing.cubic)});
  const part = ease(1.1, 1.9), enter = ease(2.5, 3.3), sum = ease(4.3, 5);
  const step = t < 1.1 ? 0 : t < 2.5 ? 1 : t < 4.3 ? 2 : 3;
  const steps = fr
    ? ['Une activation du modèle, en 32 bits', 'Coupée en deux moitiés de 16 bits', 'Chaque moitié passe dans les unités matricielles du M5', 'La somme se fait en 32 bits']
    : ['One activation of the model, in 32 bits', 'Split into two 16-bit halves', 'Each half goes through the matrix units of the M5', 'The sum is computed in 32 bits'];
  return (
    <Stage title={fr ? 'Rapide et précis' : 'Fast and precise'} note={fr ? 'Erreur relative mesurée sur une matrice de 2 560 × 2 560 et 64 positions' : 'Relative error measured on a 2,560 × 2,560 matrix and 64 positions'}>
      <div style={{position: 'relative', height: 244}}>
        <div style={{fontSize: 25, color: c.ink}}>{steps[step]}</div>
        {bits.map((bit, i) => {
          const low = i >= BITS / 2;
          const x = i * (CELL + GAP) + (low ? 24 : 0) * part + (low ? -(BITS / 2) * (CELL + GAP) - 24 : 0) * part;
          const y = 104 + (low ? 1 : -1) * 38 * part;
          return (
            <div key={i} style={{position: 'absolute', left: x + 40 * enter, top: y, width: CELL, height: CELL, borderRadius: 4, display: 'grid', placeItems: 'center', fontFamily: mono, fontSize: 15,
              color: bit ? c.ground : c.muted, background: bit ? (low ? c.violet : c.hot) : c.panel, border: `1px solid ${bit ? 'transparent' : c.line}`}}>{bit}</div>
          );
        })}
        <svg width={1088} height={230} style={{position: 'absolute', left: 0, top: 38}}>
          <g opacity={ease(2, 2.6)}>
            {Array.from({length: 64}, (_, i) => {
              const col = i % 8, row = Math.floor(i / 8), lit = (Math.floor(t * 8) - col - row + 64) % 6 < 2;
              return <rect key={i} x={470 + col * 20} y={6 + row * 20} width={16} height={16} rx={3} fill={c.mint} opacity={lit && enter === 1 ? (sum === 1 ? 0.45 : 0.95) : 0.2} />;
            })}
            <text x={548} y={192} textAnchor="middle" fill={c.muted} fontFamily="Space" fontSize={19}>{fr ? 'poids 4 bits' : '4-bit weights'}</text>
          </g>
          <g opacity={sum}>
            <path d="M650 44H700M650 122H700" stroke={c.line} strokeWidth={3} />
            <text x={716} y={98} fill={c.ink} fontFamily="system-ui, sans-serif" fontSize={44} fontWeight={600}>Σ</text>
          </g>
        </svg>
        <div style={{position: 'absolute', left: 780, top: 40, opacity: sum, transform: `translateY(${(1 - sum) * 12}px)`}}>
          <div style={{fontSize: 19, color: c.muted}}>{fr ? 'Erreur, deux moitiés' : 'Error, two halves'}</div>
          <div style={{fontFamily: mono, fontSize: 32, color: c.mint}}>{fr ? '0,00000019' : '0.00000019'}</div>
          <div style={{fontSize: 19, color: c.muted, marginTop: 16}}>{fr ? 'Erreur, une seule moitié' : 'Error, one half only'}</div>
          <div style={{fontFamily: mono, fontSize: 32, color: c.ink}}>{fr ? '0,00028' : '0.00028'}</div>
        </div>
      </div>
    </Stage>
  );
};
