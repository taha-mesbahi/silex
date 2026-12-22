import React from 'react';
import {Composition, Still, registerRoot} from 'remotion';
import {Experts} from './Experts';
import {Race} from './Race';
import {Social} from './Social';
import {Split} from './Split';
const size = {width: 1200, height: 460, fps: 25, defaultProps: {lang: 'en' as const}};
registerRoot(() => (
  <>
    <Composition id="first-token" component={Race} durationInFrames={175} {...size} />
    <Composition id="split" component={Split} durationInFrames={200} {...size} />
    <Composition id="experts" component={Experts} durationInFrames={200} {...size} />
    <Still id="social" component={Social} width={1280} height={640} />
  </>
));
