// Play must not sit through the reading pause of a step the reader has already seen, and
// goStep (the numbered buttons under the timeline) must show the finished picture of its step.
// Run: node tests/engine_play.mjs   (also run by tests/test_engine.py)
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const fake = () => new Proxy({ style: {}, dataset: {}, children: [], classList: { add() {}, toggle() {} } }, {
  get(o, k) {
    if (k in o) return o[k];
    if (k === 'querySelector') return () => fake();
    if (k === 'querySelectorAll') return () => [];
    if (k === 'getContext') return () => new Proxy({}, { get: () => () => ({ width: 0 }) });
    if (k === 'clientWidth' || k === 'width') return 0;
    return () => {};
  },
  set(o, k, v) { o[k] = v; return true; },
});
let frame = null;
const window = {
  devicePixelRatio: 1,
  matchMedia: () => ({ matches: false }),
  ResizeObserver: class { observe() {} },
  location: { search: '' },
  document: { querySelector: () => fake(), createElement: () => fake(), getElementById: () => null },
  performance: { now: () => 0 },
  requestAnimationFrame: f => { frame = f; return 0; },
  addEventListener: () => {},
  URLSearchParams,
};
window.window = window;
const src = readFileSync((process.env.ENGINE_DIR || fileURLToPath(new URL('../engine', import.meta.url))) + '/scene.js', 'utf8');
vm.runInNewContext(src, Object.assign(Object.create(window), window));
const { Scene } = window.Companion;

let failures = 0;
const check = (cond, msg) => { if (!cond) { failures++; console.log('FAIL ' + msg); } else console.log('ok   ' + msg); };
const near = (a, b) => Math.abs(a - b) < 1e-6;

const s = new Scene(fake());
const a = s.cell({ x: 0, y: 0, w: 10, h: 10 });
for (const [k, x] of [[0, 50], [1, 100], [2, 200]]) s.step(`Step ${k + 1}`, { hold: 6 }, t => { t.to(a, { x }, { dur: 1 }); });
s.done();
const [s1, s2, s3] = s.steps;

check(near(s.T, s1.tEnd), 'a scene opens on the finished first step');
s.toggle();
check(s.playing && near(s.T, s2.t0), `the first Play starts step 2 at once (T = ${s.T.toFixed(2)}, step 2 starts at ${s2.t0.toFixed(2)})`);
frame(100);
check(s.T > s2.t0 && a.tracks.x.length === 3 && s._value(a, 'x') > 50, 'the picture moves on the first frame');

s.pause(); s.seek(s2.t0 + 0.5); s.toggle();
check(near(s.T, s2.t0 + 0.5), 'Play resumes in place when paused inside an animation');

s.goStep(2);
check(!s.playing && near(s.T, s3.tEnd) && s.stepIndex() === 2, 'goStep(2) pauses on the finished third step');
check(s.playBtn.textContent === 'Replay', 'after the last step the button says Replay');
s.toggle();
check(s.playing && near(s.T, 0), 'Replay starts from the beginning');

check(s.stepBtns.map(b => b.textContent).join() === '1,2,3', 'there is one button per step');
s.stepBtns[1].onclick();
check(!s.playing && near(s.T, s2.tEnd), 'the button for step 2 shows step 2');

// A new speed applies from the next frame, without stopping or moving the scene.
s.seek(s2.t0); s.playTo(s.dur);
frame(200);
const t1 = s.T;
s.rateSel.value = '4'; s.rateSel.onchange();
check(s.playing && near(s.T, t1), 'changing the speed neither stops nor moves the scene');
frame(250);
check(near(s.T - t1, 0.2), `at 4x the next 50 ms frame advances 200 ms (${((s.T - t1) * 1000).toFixed(0)} ms)`);

if (failures) { console.log(`${failures} failed`); process.exit(1); }
console.log('all passed');
