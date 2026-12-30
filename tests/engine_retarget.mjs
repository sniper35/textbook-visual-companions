// A second movement of the same property starts from where the first one is, so nothing jumps.
import { load, check, near, finish } from './engine_dom.mjs';
const { scene } = load();
const at = (s, ob, p, t) => { s.T = t; return s._value(ob, p); };
const biggest = (s, ob, p) => { const st = s.steps[s.steps.length - 1]; let m = 0; for (let t = st.t0, v = at(s, ob, p, t); t <= st.tEnd; t += 0.002) { const w = at(s, ob, p, t); m = Math.max(m, Math.abs(w - v)); v = w; } return m; };

let s = scene(), a = s.cell({ x: 0 });
s.step('both at once', t => { t.to(a, { x: 100 }, { dur: 1 }).to(a, { x: 200 }, { dur: 1 }); });
s.done();
check(near(at(s, a, 'x', s.steps[0].t0), 0), 'two movements at once start from the old value');
check(biggest(s, a, 'x') < 3, 'and move without a jump');
check(near(at(s, a, 'x', s.steps[0].tEnd), 200), 'and rest at the value called last');

s = scene(); a = s.text({ text: 'q', opacity: 0 });
s.step('fade in, then dim', t => { t.fadeIn(a, { dur: 1 }).to(a, { opacity: 0.4 }, { dur: 1 }); });
s.done();
check(at(s, a, 'opacity', s.steps[0].t0 + 0.01) < 0.1, 'fadeIn(x).to(x, { opacity: 0.4 }) does not flash');

s = scene(); a = s.cell({ x: 0 });
s.step('cut off half-way', t => { t.to(a, { x: 100 }, { dur: 1, ease: 'linear' }).to(a, { x: 0 }, { dur: 1, delay: 0.5, ease: 'linear' }); });
s.done();
check(near(at(s, a, 'x', s.steps[0].t0 + 0.5), 50, 0.5), 'a movement that is cut off hands over its place');
check(biggest(s, a, 'x') < 3, 'and nothing jumps');

s = scene(); a = s.cell({ x: 0 });
s.step('one after the other', t => { t.to(a, { x: 100 }, { dur: 1 }).then().to(a, { x: 300 }, { dur: 1 }); });
s.step('set and move', t => { t.set(a, { x: 10 }).to(a, { x: 20 }, { dur: 1 }); });
s.done();
check(near(at(s, a, 'x', s.steps[0].t0 + 1), 100), 'movements in turn are unchanged');
check(near(at(s, a, 'x', s.steps[1].t0), 10) && near(at(s, a, 'x', s.steps[1].tEnd), 20), 'set, then to, starts at the set value');
finish();
