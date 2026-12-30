// A pulse (indicate, pulse) lies over whatever else moves the same property: neither hides the other.
// Run: node tests/engine_pulse.mjs   (also run by tests/test_engine.py)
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

const at = (s, ob, prop, t) => { s.T = t; return s._value(ob, prop); };
const near = (a, b) => Math.abs(a - b) < 1e-9;

// to and pulse together: the value starts at the old one, moves on under the pulse, and ends at the new one.
let s = new Scene(fake());
let a = s.cell({ x: 0, y: 0, w: 10, h: 10 });
let from = a.p0.x;
s.step('move and pulse', t => { t.to(a, { x: 100 }, { dur: 1, ease: 'linear' }).pulse(a, { x: 200 }, { dur: 0.5 }); });
s.done();
let t0 = s.steps[0].t0;
check(near(at(s, a, 'x', t0), from), 'at the start the old value still shows');
check(near(at(s, a, 'x', t0 + 0.25), 200), 'the pulse reaches its peak');
check(near(at(s, a, 'x', t0 + 0.75), from + 0.75 * (100 - from)), 'after the pulse the tween is where it would be without it');
check(near(at(s, a, 'x', s.steps[0].tEnd), 100), 'the step rests at the new value');

// indicate, then a set at the same moment: the new value is there at once and the pulse still shows.
s = new Scene(fake());
a = s.cell({ x: 0, y: 0, w: 10, h: 10, stroke: '#444444' });
s.step('pulse and set', t => { t.indicate(a, { color: '#FFFF00', dur: 1 }).set(a, { stroke: '#83C167' }); });
s.done(); t0 = s.steps[0].t0;
check(at(s, a, 'stroke', t0).toLowerCase() === '#83c167', 'the set colour shows from the start');
check(at(s, a, 'stroke', t0 + 0.5).toLowerCase() === '#ffff00', 'the pulse still reaches its colour');
check(at(s, a, 'stroke', s.steps[0].tEnd) === '#83C167', 'the step rests at the set colour');

// A pulse called with a delay first, one that starts at once after it: the early one shows from its start.
s = new Scene(fake());
a = s.cell({ x: 0, y: 0, w: 10, h: 10 }); from = a.p0.x;
s.step('late call first', t => { t.pulse(a, { x: 100 }, { dur: 1, delay: 1 }).pulse(a, { x: 200 }, { dur: 0.5 }); });
s.done(); t0 = s.steps[0].t0;
check(near(at(s, a, 'x', t0 + 0.25), 200), 'an early pulse shows although a later one was called before it');
check(near(at(s, a, 'x', t0 + 1.5), 100), 'the later pulse shows too');

// Two pulses at once: when the short one ends, the long one goes on, and after both the value rests.
s = new Scene(fake());
a = s.cell({ x: 0, y: 0, w: 10, h: 10 }); from = a.p0.x;
s.step('two pulses', t => { t.pulse(a, { x: 100 }, { dur: 1 }).pulse(a, { x: 200 }, { dur: 0.3 }); });
s.done(); t0 = s.steps[0].t0;
check(Math.abs(at(s, a, 'x', t0 + 0.3 - 1e-6) - at(s, a, 'x', t0 + 0.3)) < 0.01, 'no jump when the short pulse ends');
check(near(at(s, a, 'x', t0 + 0.5), 100), 'the long pulse reaches its peak');
check(near(at(s, a, 'x', t0 + 1), from), 'the value rests after both');

console.log(failures ? `${failures} failed` : 'all passed');
process.exit(failures ? 1 : 0);
