// The engine owns an object's opacity: a drawing that sets ctx.globalAlpha itself still fades with its object.
import { load, drawn, check, near, finish } from './engine_dom.mjs';
const { scene } = load();
const half = draw => {
  const s = scene(), ob = s.custom(draw, { opacity: 0 });
  s.step('fade in', t => { t.fadeIn(ob, { dur: 1, ease: 'linear' }); });
  s.done();
  const t0 = s.steps[0].t0;
  return [drawn(s, t0 + 0.5), drawn(s, t0 + 1)].map(l => l.map(q => q.a));
};
const is = (got, want) => got.length === want.length && got.every((v, i) => near(v, want[i]));
let [mid, end] = half(ctx => { ctx.fillRect(0, 0, 1, 1); ctx.globalAlpha = 0.4; ctx.fillRect(0, 0, 1, 1); ctx.globalAlpha = 1; ctx.fillRect(0, 0, 1, 1); });
check(is(mid, [0.5, 0.2, 0.5]), `globalAlpha = x inside a fading drawing is a share of its opacity (${mid})`);
check(is(end, [1, 0.4, 1]), 'at rest the drawing has the values it set');
[mid, end] = half((ctx, p) => { ctx.globalAlpha = p.opacity * 0.4; ctx.fillRect(0, 0, 1, 1); });
check(is(mid, [0.2]) && is(end, [0.4]), `a drawing that multiplies by p.opacity itself is not faded twice (${mid})`);
[mid, end] = half(ctx => { ctx.save(); ctx.globalAlpha *= 0.5; ctx.fillRect(0, 0, 1, 1); ctx.restore(); ctx.fillRect(0, 0, 1, 1); });
check(is(mid, [0.25, 0.5]) && is(end, [0.5, 1]), `globalAlpha *= x and save/restore work as before (${mid})`);
const s = scene(); s.cell({ x: 0, fill: '#ffffff', fillOpacity: 0.5, strokeOpacity: 0.8, opacity: 0.5 }); s.step('still', () => {}); s.done();
check(is(drawn(s, 0).map(q => q.a), [0.25, 0.4]), 'cells keep their fill and stroke opacity');
// an object that rests dimmed may draw a part of it brighter: that part keeps its strength at rest, and fades in with the rest
const d = scene(), ob = d.custom(ctx => { ctx.fillRect(0, 0, 1, 1); ctx.globalAlpha = 0.9; ctx.fillRect(0, 0, 1, 1); }, { opacity: 0 });
d.step('to 0.3', t => { t.fadeIn(ob, { dur: 1, ease: 'linear', to: 0.3 }); }); d.step('to 1', t => { t.to(ob, { opacity: 1 }, { dur: 1, ease: 'linear' }); });
d.step('to 0.5 and out', t => { t.to(ob, { opacity: 0.5 }, { dur: 1, ease: 'linear' }).then().fadeOut(ob, { dur: 1, ease: 'linear' }); }); d.done();
const at = t => drawn(d, t).map(q => q.a), [s1, s2, s3] = d.steps.map(q => q.t0);
check(is(at(s1 + 0.5), [0.15, 0.45]) && is(at(s1 + 1), [0.3, 0.9]), `a brighter part of a dimmed object: ${at(s1 + 0.5)} on the way in, ${at(s1 + 1)} at rest`);
check(is(at(s2 + 0.5), [0.65, 0.9]) && is(at(s3 + 0.5), [0.75, 0.9]), 'between two visible strengths only the object changes');
const l = d.steps[2].tEnd, out = at(l - 0.5); check(out.length === 2 && near(out[1] / out[0], 1.8), `on the way out both fade together (${out})`);
[mid, end] = half(ctx => { ctx.globalAlpha = 0.4; ctx.globalAlpha = NaN; ctx.fillRect(0, 0, 1, 1); ctx.globalAlpha = 1.5; ctx.fillRect(0, 0, 1, 1); });
check(is(end, [0.4, 0.4]) && is(mid, [0.2, 0.2]), `NaN and values above 1 are ignored, as a plain canvas does (${end})`);
[mid, end] = half(ctx => { ctx.globalAlpha = 0.3; ctx.globalAlpha = 1 + 1e-12; ctx.fillRect(0, 0, 1, 1); });
check(is(end, [1]) && is(mid, [0.5]), `*= x and then /= x may end a hair above 1, which means 1 (${end})`);
// a pulse of the opacity on the way in, and of a hidden object: the drawing stays relative to what the object shows
const q = scene(), qb = q.custom(ctx => { ctx.globalAlpha *= 0.3; ctx.fillRect(0, 0, 1, 1); }, { opacity: 0 }), hid = q.custom(ctx => { ctx.globalAlpha = 0.8; ctx.fillRect(0, 0, 2, 2); }, { opacity: 0 });
q.step('x', t => { t.fadeIn(qb, { dur: 1, ease: 'linear' }).pulse(qb, { opacity: 1 }, { dur: 1 }); }); q.step('y', t => { t.pulse(hid, { opacity: 0.5 }, { dur: 1 }); }); q.done();
let top = 0; for (let f = 0.02; f < 1; f += 0.02) top = Math.max(top, drawn(q, q.steps[0].t0 + f)[0].a);
check(top <= 0.3 + 1e-9, `globalAlpha *= 0.3 stays at most 0.3 while the opacity pulses (${top})`);
const faint = drawn(q, q.steps[1].t0 + 0.02).find(r => r.w === 2); check(faint && faint.a < 0.05, `a pulse of a hidden object starts from nothing (${faint && faint.a})`);
finish();
