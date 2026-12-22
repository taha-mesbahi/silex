import React, {useEffect, useState} from 'react';
import {AbsoluteFill, continueRender, delayRender, staticFile} from 'remotion';
export const c = {hot: '#ff8659', mint: '#6be0c2', violet: '#b8abff', ground: '#12131b', panel: '#1a1c27', line: '#303341', ink: '#f2f3f7', muted: '#a6a9bc'};
export const mono = 'ui-monospace, SFMono-Regular, Menlo, monospace';
export type Lang = 'en' | 'fr';
export type Props = {lang: Lang};
// Loaded by the visible composition. A module-level delay never ends in Remotion's hidden page.
export const Font: React.FC = () => {
  const [wait] = useState(() => delayRender('font'));
  useEffect(() => {document.fonts.load('600 16px Space').then(() => continueRender(wait));}, [wait]);
  return <style>{`@font-face {font-family: Space; font-weight: 300 700; src: url(${staticFile('space-grotesk.woff2')})}`}</style>;
};
export const Mark: React.FC<{size: number}> = ({size}) => (
  <svg width={size} height={(size * 40) / 42} viewBox="0 0 42 40"><path fill={c.hot} d="M13 1h29l-7 9H6zm-8 13h29l-7 9H0zm2 13h29l-7 9H0z" /></svg>
);
export const Stage: React.FC<{title: string; aside?: React.ReactNode; note: string; children: React.ReactNode}> = ({title, aside, note, children}) => (
  <AbsoluteFill style={{background: c.ground, color: c.ink, fontFamily: 'Space', padding: '44px 56px', justifyContent: 'space-between'}}>
    <Font />
    <div style={{display: 'flex', alignItems: 'center', gap: 20}}>
      <Mark size={40} />
      <div style={{fontSize: 36, fontWeight: 600, letterSpacing: '-0.025em', flex: 1}}>{title}</div>
      {aside}
    </div>
    {children}
    <div style={{fontSize: 19, color: c.muted}}>{note}</div>
  </AbsoluteFill>
);
