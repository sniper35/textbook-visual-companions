// The label of the Play button is written only when it changes. Safari drops a click when the text under the pointer is
// replaced between press and release: a label written on every frame made Pause dead while a scene played.
// Run: node tests/engine_label.mjs   (also run by tests/test_engine.py)
import { load, check, finish } from './engine_dom.mjs';

const s = load().scene();
const a = s.cell({ x: 0, y: 0, w: 10, h: 10 });
for (const x of [50, 100]) s.step('A step', { hold: 1 }, t => { t.to(a, { x }, { dur: 1 }); });
s.done();

const written = [];
let label = 'Play';
Object.defineProperty(s.playBtn, 'textContent', { configurable: true, get: () => label, set: v => { label = v; written.push(v); } });

s.playing = true;
for (let i = 1; i <= 20; i++) { s.T = i / 20; s._sync(); }
check(written.join() === 'Pause', `twenty frames of playing write the label once (written: ${written.length} times)`);
s.pause();
check(label === 'Play', `a paused scene offers Play (label: ${label})`);
s.seek(s.dur);
check(label === 'Replay', `a scene at its end offers Replay (label: ${label})`);
finish();
