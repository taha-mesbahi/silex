import React from 'react';
import {AbsoluteFill} from 'remotion';
import {Font, Mark, c, mono} from './ui';
export const Social: React.FC = () => (
  <AbsoluteFill style={{background: c.ground, color: c.ink, fontFamily: 'Space', padding: '76px 84px', justifyContent: 'space-between'}}>
    <Font />
    <div style={{display: 'flex', alignItems: 'center', gap: 28}}><Mark size={92} /><div style={{fontSize: 96, fontWeight: 600, letterSpacing: '-0.04em'}}>Silex</div></div>
    <div style={{fontSize: 58, fontWeight: 550, letterSpacing: '-0.035em', lineHeight: 1.12, maxWidth: 1000}}>Local LLM inference for Apple Silicon, in Rust and Metal</div>
    <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'end', borderTop: `2px solid ${c.line}`, paddingTop: 34}}>
      <div style={{display: 'flex', gap: 56, whiteSpace: 'nowrap'}}>
        {[['2×', 'faster first token than 0.4 on M5', c.hot], ['6.2 GiB', 'to run a 30B model', c.violet], ['0', 'telemetry', c.mint]].map(([n, text, color]) => (
          <div key={n}><div style={{fontSize: 52, fontWeight: 550, color, letterSpacing: '-0.03em'}}>{n}</div><div style={{fontSize: 24, color: c.muted}}>{text}</div></div>
        ))}
      </div>
      <div style={{fontFamily: mono, fontSize: 20, color: c.muted, whiteSpace: 'nowrap'}}>Taha MESBAHI · MIT</div>
    </div>
  </AbsoluteFill>
);
