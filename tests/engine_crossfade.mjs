// Two labels that change places are never drawn over each other: the old one goes out before the new one comes in.
import { load, drawn, shown, check, near, finish } from './engine_dom.mjs';
const { Companion, scene } = load();
const swap = (one, two, x2 = 100) => {
  const s = scene(), ob = s.custom((ctx, p) => {
    ctx.save(); ctx.globalAlpha *= 1 - p.v; Companion.drawRich(ctx, one, 100, 100, { font: 'sans', size: 20 }); ctx.restore();
    ctx.save(); ctx.globalAlpha *= p.v; Companion.drawRich(ctx, two, x2, 100, { font: 'sans', size: 20 }); ctx.restore();
  }, { v: 0 });
  s.step('swap', t => { t.to(ob, { v: 1 }, { dur: 1, ease: 'linear' }); });
  s.done();
  const t0 = s.steps[0].t0;
  return f => Object.fromEntries(shown(s, t0 + f).map(q => [q.s, q.a]));
};
let at = swap('before', 'after');
check(near(at(0.25).before, 0.5) && near(at(0.25).after, 0), 'a quarter of the way only the old label shows');
check(near(at(0.5).before, 0) && near(at(0.5).after, 0), 'half-way neither covers the other');
check(near(at(0.75).before, 0) && near(at(0.75).after, 0.5), 'three quarters of the way only the new label shows');
check(near(at(1).after, 1) && !(at(1).before > 0), 'at rest the new label shows in full');
let last = null, jump = 0; for (let f = 0; f <= 1.0001; f += 0.01) { const v = at(Math.min(1, f)).after; if (last !== null) jump = Math.max(jump, Math.abs(v - last)); last = v; }
check(jump < 0.05, 'the change is smooth');
at = swap('before', 'after', 400);
check(near(at(0.5).before, 0.5) && near(at(0.5).after, 0.5), 'labels in different places still cross-fade');
at = swap('same', 'same');
check(near(at(0.5).same, 0.5), 'a label that stays does not blink');
// both come, or one rests: nothing to separate
const pair = (fa, fb, turn, o = {}) => {
  const s = scene(), label = (text, x) => (ctx, p) => { if (turn) { ctx.translate(x, 300); ctx.rotate(-0.7); ctx.translate(-x, -300); } Companion.drawRich(ctx, text, x, 300, { font: 'sans', size: 20 }); };
  const c = s.custom(label('elsewhere', 600), { opacity: 0 }), a = s.custom(label('first label', 100), { opacity: o.a ?? 0 }), b = s.custom(label('second label', 104), { opacity: o.b ?? 0 });   // c is drawn first
  s.step('x', t => { fa(t, a); fb(t, b); if (o.late) t.fadeIn(c, { dur: 1, delay: o.late, ease: 'linear' }); else t.fadeIn(c, { dur: 1, ease: 'linear' }); }); s.done();
  return f => Object.fromEntries(shown(s, s.steps[0].t0 + f).map(q => [q.s, q.a]));
};
const come = (t, ob) => t.fadeIn(ob, { dur: 1, ease: 'linear' }), go = (t, ob) => t.fadeOut(ob, { dur: 1, ease: 'linear' }), rest = () => {};
at = pair(come, come); check(near(at(0.5)['first label'], 0.5) && near(at(0.5)['second label'], 0.5), 'two labels that fade in together both show on the way (a title and its shadow)');
at = pair(rest, rest, false, { a: 0.4, b: 0.4 }); check(near(at(0.5)['first label'], 0.4) && near(at(0.5)['second label'], 0.4), 'dimmed labels at rest do not blink while something else moves');
at = pair(go, come, true, { a: 1 }); check(near(at(0.5)['first label'], 0.5) && near(at(0.5)['second label'], 0.5), 'turned neighbours, whose upright boxes overlap, are left alone');
at = pair(go, come, false, { a: 1 }); check(!(at(0.5)['first label'] > 1e-6) && near(at(0.75)['second label'], 0.5), 'two objects on one spot take turns');
at = pair(go, come, false, { a: 1, late: 0.4 }); let both = 0; for (let f = 0.02; f < 1; f += 0.0025) both = Math.max(both, Math.min(at(f)['first label'] || 0, at(f)['second label'] || 0));
check(both < 1e-6, `also in the frame in which another label appears (${both})`);
// a counter, whose text changes while it fades: in with its caption both show in every frame, over an old label the two never show together
const count = (other, o) => {
  const s = scene(), n = s.custom((ctx, p) => Companion.drawRich(ctx, 'n = ' + Math.round(p.v), 100, 100, { font: 'sans', size: 20 }), { v: 0, opacity: 0 });
  const l = s.custom(ctx => Companion.drawRich(ctx, 'caption', 104, 104, { font: 'sans', size: 20 }), { opacity: o });
  s.step('x', t => { t.fadeIn(n, { dur: 1, ease: 'linear' }).to(n, { v: 40 }, { dur: 1, ease: 'linear' }); other(t, l); }); s.done();
  const out = []; for (let f = 0.1; f < 0.9; f += 1 / 60) { const q = shown(s, s.steps[0].t0 + f); out.push([f, ...['n', 'c'].map(k => q.filter(r => r.s.startsWith(k)).reduce((m, r) => Math.max(m, r.a), 0))]); } return out;
};
check(count(come, 0).every(([f, n, c]) => near(n, f, 1e-3) && near(c, f, 1e-3)), 'a counter and its caption fade in without a flicker');
check(count(go, 1).every(([, n, c]) => Math.min(n, c) < 1e-6), 'a counter that replaces a label never shows together with it');
// one drawing that rolls its text on (line 1 to line 2, line 2 to line 3), and in which a further label turns up half-way
{
  const s = scene(), R = (c, t, x = 100) => Companion.drawRich(c, t, x, 100, { font: 'sans', size: 20 }), ob = s.custom((ctx, p) => {
    const k = Math.floor(p.v), f = p.v - k; if (f > 0.4) R(ctx, 'further', 500);
    ctx.save(); ctx.globalAlpha *= 1 - f; R(ctx, 'line ' + k); ctx.restore(); ctx.save(); ctx.globalAlpha *= f; R(ctx, 'line ' + (k + 1)); ctx.restore();
  }, { v: 0 });
  s.step('x', t => { t.to(ob, { v: 3 }, { dur: 3, ease: 'linear' }); }); s.done();
  let most = 0, at = 0; for (let f = 0.02; f < 2.98; f += 0.0025) { const l = shown(s, f).filter(q => q.s.startsWith('line')).map(q => q.a); if (l.length === 2 && Math.min(...l) > most) { most = Math.min(...l); at = f; } }
  check(most < 0.02, `rolling lines take turns in every frame (${most.toFixed(3)} at ${at.toFixed(3)})`);
}
// at a stopping point, where a reader rests, the picture is the one that was designed, even while something moves
{
  const s = scene(), a = s.custom(ctx => Companion.drawRich(ctx, 'old', 100, 100, { font: 'sans', size: 20 })), b = s.custom(ctx => Companion.drawRich(ctx, 'new', 100, 100, { font: 'sans', size: 20 }), { opacity: 0 });
  s.step('x', t => { t.fadeOut(a, { dur: 1, ease: 'linear' }).fadeIn(b, { dur: 1, ease: 'linear' }); }); s.stops.push(0.5); s.done();
  check(shown(s, 0.5).length === 2 && shown(s, 0.5).every(q => near(q.a, 0.5)), 'at a stopping point nothing is changed');
}
// a short movement after a mark still counts as movement while it runs
const s = scene(), a = s.custom(ctx => Companion.drawRich(ctx, 'old', 100, 100, { font: 'sans', size: 20 })), b = s.custom(ctx => Companion.drawRich(ctx, 'new', 100, 100, { font: 'sans', size: 20 }), { opacity: 0 });
s.step('x', t => { t.wait(1).mark(); t.fadeOut(a, { dur: 0.3, ease: 'linear' }).fadeIn(b, { dur: 0.3, ease: 'linear' }); }); s.done();
const m = s.stops[0], l = shown(s, m + 0.4 + 0.15);
check(!l.some(q => q.a > 1e-6), `a short movement after a mark counts as movement (${l.map(q => q.s + ' ' + q.a)})`);
finish();
