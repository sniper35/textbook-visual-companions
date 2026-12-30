// Next and Back must stop on every step, including a step whose only actions are t.set and
// t.mark (its end equals its start) and a step that opens with t.set then t.mark.
// Run: node tests/engine_next.mjs   (also run by tests/test_engine.py)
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
const window = {
  devicePixelRatio: 1,
  matchMedia: () => ({ matches: true }),          // reduced motion: playTo jumps straight to its stop
  ResizeObserver: class { observe() {} },
  location: { search: '' },
  document: { querySelector: () => fake(), createElement: () => fake(), getElementById: () => null },
  performance: { now: () => 0 },
  requestAnimationFrame: () => 0,
  addEventListener: () => {},
  URLSearchParams,
};
window.window = window;
const src = readFileSync((process.env.ENGINE_DIR || fileURLToPath(new URL('../engine', import.meta.url))) + '/scene.js', 'utf8');
vm.runInNewContext(src, Object.assign(Object.create(window), window));
const { Scene } = window.Companion;

let failures = 0;
const check = (cond, msg) => { if (!cond) { failures++; console.log('FAIL ' + msg); } else console.log('ok   ' + msg); };

const s = new Scene(fake());
const a = s.cell({ x: 0, y: 0, w: 10, h: 10, opacity: 0 });
s.step('A', t => { t.fadeIn(a); });
s.step('B only set and mark', t => { t.set(a, { x: 50 }); t.mark(); });
s.step('C', t => { t.to(a, { x: 100 }); });
s.step('D set, mark, then move', t => { t.set(a, { x: 0 }); t.mark(); t.to(a, { x: 200 }); });
s.step('E', t => { t.to(a, { y: 40 }); });
s.done();

const visited = [];
s.seek(s.steps[0].tEnd);
visited.push(s.stepIndex());
for (let k = 0; k < 12 && s.T < s.steps[s.steps.length - 1].tEnd - 1e-6; k++) {
  s.next();
  visited.push(`${s.stepIndex()}@${s.T.toFixed(2)}`);
}
console.log('stops visited by Next:', visited.join(' '));
const stepsSeen = new Set(visited.map(v => String(v).split('@')[0]));
check(stepsSeen.has('1'), 'Next stops on step B (only t.set and t.mark)');
const dStops = visited.filter(v => String(v).startsWith('3@'));
check(dStops.length === 2, `Next stops twice in step D (after its set, then at its end): ${dStops.join(' ')}`);
check(stepsSeen.size === 5, 'Next visits all five steps');

// Back walks the same stops in reverse.
const back = [];
for (let k = 0; k < 12 && s.T > 1e-6; k++) { s.back(); back.push(`${s.stepIndex()}@${s.T.toFixed(2)}`); }
check(back.some(v => v.startsWith('1@')), `Back stops on step B: ${back.join(' ')}`);

if (failures) { console.log(`${failures} failed`); process.exit(1); }
console.log('all passed');
