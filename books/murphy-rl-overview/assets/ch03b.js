/* Murphy RL overview, Chapter 3, Sections 3.3 to 3.5: the animated scenes. Numbers come from ch03b-data.js
 * (checks/ch03b_checks.py) or from LOOP.solve below, the closed form of the same three-state loop.
 *
 * Every scene has one drawing layer whose only moving property is `st`, the step number. G(p, k) is 1 from step k on,
 * W(p, k) is 1 at step k alone, at(p, list) moves between the values a quantity has at whole steps. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, G, W, tx, fade, seg, vec, dot, node, link, panel, lerp, clamp } = F;
  const D = window.CH03B;
  const near = p => Math.round(p.st);
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const at = (p, list) => {
    const i = Math.min(list.length - 1, Math.floor(p.st)), j = Math.min(list.length - 1, i + 1);
    return lerp(list[i], list[j], p.st - Math.floor(p.st));
  };
  const math = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'mono', size: 14 }, o));
  const minus = str => String(str).replace(/-/g, '−');
  const fx = (v, k) => minus((Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k));
  const signed = (v, k = 3) => (v > 0.5 * 10 ** -k ? '+' : '') + fx(v, k);

  // The loop in closed form: x1, x2 = probability of stay in s1, s2.
  const solve = (x1, x2, g = 0.9) => {
    const k = (1 - x1) * g / (1 - x1 * g), V2 = x2 / (1 - x2 * g - (1 - x2) * g * g * k), V1 = k * V2, V3 = g * V1;
    const c = g * (1 - x1) / (1 - g * x2), p1 = (1 - g) / (1 - g * x1 - g * g * (1 - x2) * c), p2 = c * p1;
    const Q = [[g * V2, g * V1], [g * V3, 1 + g * V2]];
    return { V: [V1, V2, V3], p: [p1, p2, g * (1 - x2) * p2], Q, adv: [[Q[0][0] - V1, Q[0][1] - V1], [Q[1][0] - V2, Q[1][1] - V2]] };
  };
  window.LOOP03 = { solve };
  const COIN = solve(0.5, 0.5);
  const meanAdv = (b, x1, x2) => [(1 - x1) * b.adv[0][0] + x1 * b.adv[0][1], (1 - x2) * b.adv[1][0] + x2 * b.adv[1][1], 0];

  // The loop as a graph. o: x (stay probabilities), V, hi (node index), hiEdge ('go1','stay1','go2','stay2','back'), names
  function loop(ctx, x, y, o = {}) {
    const N = [[x, y + 60], [x + 220, y + 60], [x + 110, y + 230]], r = 27, e = k => (o.hiEdge && o.hiEdge.includes(k));
    const col = (k, c) => (e(k) ? K.hi : c), wd = k => (e(k) ? 3.4 : 2);
    const self = (i, k) => {
      const [cx, cy] = N[i];
      ctx.save(); ctx.strokeStyle = ctx.fillStyle = col(k, K.act); ctx.lineWidth = wd(k);
      ctx.beginPath(); ctx.arc(cx, cy - 40, 19, 0.72 * Math.PI, 2.2 * Math.PI); ctx.stroke();
      const a = 2.2 * Math.PI, hx = cx + 19 * Math.cos(a), hy = cy - 40 + 19 * Math.sin(a), d = a + Math.PI / 2 + 0.25;
      ctx.beginPath(); ctx.moveTo(hx + 5 * Math.cos(d), hy + 5 * Math.sin(d)); ctx.lineTo(hx - 7 * Math.cos(d - 0.5), hy - 7 * Math.sin(d - 0.5)); ctx.lineTo(hx - 7 * Math.cos(d + 0.5), hy - 7 * Math.sin(d + 0.5)); ctx.closePath(); ctx.fill();
      ctx.restore();
    };
    self(0, 'stay1'); self(1, 'stay2');
    link(ctx, ...N[0], ...N[1], { r1: r, r2: r, color: col('go1', K.act), width: wd('go1') });
    link(ctx, ...N[1], ...N[2], { r1: r, r2: r, color: col('go2', K.act), width: wd('go2') });
    link(ctx, ...N[2], ...N[0], { r1: r, r2: r, color: col('back', C.GREY_B), width: wd('back') });
    const pr = o.x ? [1 - o.x[0], o.x[0], 1 - o.x[1], o.x[1]].map(v => ' ' + fx(v, 2)) : ['', '', '', ''];
    tx(ctx, 'go' + pr[0], x + 110, y + 44, { size: 14, color: col('go1', K.act) });
    tx(ctx, 'stay' + pr[1], x, y - 16, { size: 14, color: col('stay1', K.act) });
    tx(ctx, 'go' + pr[2], x + 186, y + 156, { size: 14, color: col('go2', K.act), align: 'left' });
    tx(ctx, 'stay' + pr[3] + (o.noReward ? '' : ', reward 1'), x + 220, y - 16, { size: 14, color: col('stay2', o.noReward ? K.act : K.rew) });
    N.forEach(([cx, cy], i) => node(ctx, cx, cy, `s_{${i + 1}}`, { r, size: 17, color: o.hi === i ? K.hi : K.state }));
    if (o.V) [[N[0][0] - 36, N[0][1] + 6, 'right'], [N[1][0] + 36, N[1][1] + 6, 'left'], [N[2][0] + 36, N[2][1] + 6, 'left']].forEach(([a, b, al], i) => mono(ctx, fx(o.V[i], 3), a, b, { color: K.val, size: 15, align: al }));
  }
  const bar = (ctx, x, y0, w, h, color, al = 0.75) => { ctx.save(); ctx.globalAlpha *= al; ctx.fillStyle = color; ctx.fillRect(x, Math.min(y0, y0 - h), w, Math.abs(h)); ctx.restore(); };
  const pts = (xs, ys) => xs.map((v, i) => [v, ys[i]]);
  const clipTo = (ctx, A, fn) => { ctx.save(); ctx.beginPath(); ctx.rect(A.x, A.y, A.w, A.h); ctx.clip(); fn(); ctx.restore(); };

  // ------------------------------------------------------------------ Scene 1: the loop
  (function world() {
    const s = new Scene('#s-loop', { height: 440 });
    const A = F.axes({ x: 550, y: 60, w: 360, h: 280, xr: [0, 1], yr: [0, 3.5], xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 1, 2, 3], xlab: 'x, the probability of stay in s_{1} and in s_{2}', ylab: 'J, the value of the start', ylabDx: 34 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      loop(ctx, 120, 90, { x: k >= 1 ? (k === 5 ? [0, 1] : k === 4 ? null : [0.5, 0.5]) : null, V: k >= 1 && k <= 3 ? COIN.V : k === 5 ? [9, 10, 8.1] : null });
      fade(ctx, W(p, 0), () => ['The walk starts in s_{1}.', 'go moves on, stay repeats the state.', 'From s_{3} the only way is back to s_{1}.', 'Staying in s_{2} pays 1. Nothing else pays.', 'The discount factor is γ = 0.9.'].forEach((l, i) => tx(ctx, l, 520, 120 + 40 * i, { size: 16, align: 'left', color: i === 3 ? K.rew : C.GREY_A })));
      fade(ctx, W(p, 1), () => {
        panel(ctx, 530, 90, 390, 210, { color: K.val, title: 'the values of the coin policy' });
        ['V(s_{1}) = 0.9 (½ V(s_{1}) + ½ V(s_{2}))', 'V(s_{2}) = ½ (1 + 0.9 V(s_{2})) + ½ · 0.9 V(s_{3})', 'V(s_{3}) = 0.9 V(s_{1})'].forEach((l, i) => math(ctx, l, 725, 145 + 34 * i, { size: 16 }));
        mono(ctx, 'V(s1) = 900/481 = 1.871', 725, 268, { size: 15, color: K.val });
      });
      fade(ctx, W(p, 2), () => {
        tx(ctx, 'Adv of go', 690, 110, { size: 15, color: K.adv }); tx(ctx, 'Adv of stay', 820, 110, { size: 15, color: K.adv });
        COIN.adv.forEach((a, i) => { math(ctx, `s_{${i + 1}}`, 580, 160 + 50 * i, { color: K.state }); a.forEach((v, j) => mono(ctx, signed(v), 690 + 130 * j, 160 + 50 * i, { size: 17, color: K.adv, bold: v > 0 })); });
        tx(ctx, 'the two entries of a row average to 0 under the coin', 725, 275, { size: 14 });
      });
      fade(ctx, W(p, 3), () => {
        tx(ctx, 'p(s), the share of discounted time in each state', 725, 82, { size: 15 });
        seg(ctx, 580, 320, 870, 320, C.GREY_C);
        COIN.p.forEach((v, i) => { bar(ctx, 600 + 95 * i, 320, 60, v * 400, K.state); mono(ctx, fx(v, 3), 630 + 95 * i, 320 - v * 400 - 13, { size: 15, color: K.state }); math(ctx, `s_{${i + 1}}`, 630 + 95 * i, 340); });
      });
      fade(ctx, W(p, 4), () => {
        A.draw(ctx); F.polyline(ctx, A, pts(D.world.x, D.world.J), K.rew);
        dot(ctx, A.X(0.5), A.Y(COIN.V[0]), K.pol, 6); tx(ctx, 'coin 1.871', A.X(0.5) + 12, A.Y(COIN.V[0]) + 14, { size: 14, color: K.pol, align: 'left' });
        dot(ctx, A.X(D.world.best[0]), A.Y(D.world.best[1]), K.hi, 6); tx(ctx, 'best: x = 0.839, J = 2.959', A.X(D.world.best[0]) + 20, A.Y(D.world.best[1]) - 20, { size: 14, color: K.hi, align: 'right' });
      });
      fade(ctx, W(p, 5), () => {
        panel(ctx, 540, 110, 370, 190, { color: K.pol, title: 'one number for each state' });
        tx(ctx, 'go in s_{1}, stay in s_{2}', 725, 165, { size: 17 });
        math(ctx, 'J = 0.9 (1 + 0.9 + 0.81 + …) = 9', 725, 205, { size: 18, color: K.rew });
        tx(ctx, 'three times the best shared policy', 725, 255, { size: 14 });
      });
    }, { st: 0 });
    s.step('The world of this page, small enough to solve exactly. Good behaviour is clear: leave s_{1} at once, then stay in s_{2} for ever.');
    s.step('**The current policy** π_{k} tosses a fair coin in s_{1} and s_{2}. Three equations give its values. The start is worth 1.871, and we call that number J.', t => go(t, L, 1));
    s.step('**The advantages.** In s_{1} going is better than average by 0.187. In s_{2} staying is better by 0.771. The same action, stay, is bad in one state and good in the other.', t => go(t, L, 2));
    s.step('**The visits.** Weight the visit at time t by 0.9^{t} and normalise. Under the coin the walk spends a share 0.457 of its discounted time in s_{1} and 0.374 in s_{2}.', t => go(t, L, 3));
    s.step('Now give the policy one single parameter: the same probability x of stay in both states. This stands for a network that cannot tell them apart. The best compromise is x = 0.839, and both extremes earn nothing.', t => go(t, L, 4));
    s.step('With **one parameter for each state** the conflict is gone and the best policy earns 9. We keep both versions, since sharing is what makes large steps dangerous here.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: the performance difference lemma
  (function lemma() {
    const s = new Scene('#s-pdl', { height: 450 });
    const M = D.pdl, one = solve(1, 1), m1 = meanAdv(COIN, 1, 1);
    const col = { m: 250, pn: 440, tn: 580, po: 740, to: 880 }, Y = i => 145 + 62 * i;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), last = k === 4, m = last ? m1 : M.m, pn = last ? one.p : M.pnew, po = M.pold;
      tx(ctx, last ? 'old policy: coin. New policy: always stay, x = 1' : 'old policy: coin. New policy: stay with x = 0.8', 480, 28, { size: 16, color: K.pol });
      tx(ctx, 'mean old advantage', col.m, 72, { size: 14, color: K.adv }); tx(ctx, 'of the new actions', col.m, 92, { size: 14, color: K.adv });
      [0, 1, 2].forEach(i => { math(ctx, `s_{${i + 1}}`, 90, Y(i), { size: 19, color: K.state }); mono(ctx, signed(m[i]), col.m, Y(i), { size: 17, color: K.adv }); seg(ctx, 60, Y(i) - 31, 940, Y(i) - 31, K.grid, { width: 1.2 }); });
      if (k === 0) fade(ctx, W(p, 0), () => { tx(ctx, 'in s_{1}:  0.2 · (+0.187) + 0.8 · (−0.187) = −0.112', 640, Y(0), { size: 15 }); tx(ctx, 'in s_{2}:  0.2 · (−0.771) + 0.8 · (+0.771) = +0.463', 640, Y(1), { size: 15 }); tx(ctx, 'no choice, no advantage', 640, Y(2), { size: 15 }); });
      fade(ctx, G(p, 1), () => {
        tx(ctx, 'visits of the', col.pn, 72, { size: 14, color: K.state }); tx(ctx, 'new policy', col.pn, 92, { size: 14, color: K.state, bold: true });
        tx(ctx, 'product × 10', col.tn, 82, { size: 14 });
        [0, 1, 2].forEach(i => { mono(ctx, fx(pn[i], 3), col.pn, Y(i), { size: 16, color: K.state }); mono(ctx, signed(10 * pn[i] * m[i]), col.tn, Y(i), { size: 16 }); });
        const sum = 10 * (pn[0] * m[0] + pn[1] * m[1]);
        seg(ctx, 530, 304, 632, 304, C.GREY_B); mono(ctx, signed(sum), col.tn, 326, { size: 19, color: K.rew });
        tx(ctx, last ? 'J falls from 1.871 to 0' : 'true gain: 2.924 − 1.871', col.tn, 354, { size: 14, color: K.rew });
      });
      fade(ctx, G(p, 3), () => {
        tx(ctx, 'visits of the', col.po, 72, { size: 14, color: K.off }); tx(ctx, 'old policy', col.po, 92, { size: 14, color: K.off, bold: true });
        tx(ctx, 'product × 10', col.to, 82, { size: 14 });
        [0, 1, 2].forEach(i => { mono(ctx, fx(po[i], 3), col.po, Y(i), { size: 16, color: K.off }); mono(ctx, signed(10 * po[i] * m[i]), col.to, Y(i), { size: 16 }); });
        seg(ctx, 830, 304, 932, 304, C.GREY_B); mono(ctx, signed(10 * (po[0] * m[0] + po[1] * m[1])), col.to, 326, { size: 19, color: K.adv });
        tx(ctx, 'surrogate L / (1 − γ)', col.to - 14, 354, { size: 14, color: K.adv });
      });
      const line = ['', '10 = 1/(1 − γ) turns shares of time into discounted visits', 'to know these visits we must run the new policy, once for every candidate', 'the old visits are already in the data: 1.218 for a true 1.053', 'the new policy never leaves s_{1}, and the old visits do not know it'][k];
      if (line) fade(ctx, W(p, k), () => tx(ctx, line, 480, 408, { size: 16, color: K.hi }));
    }, { st: 0 });
    s.step('How much better is a new policy than the old one? Start from the old advantages, which are known. Average them over the actions of the new policy. The new policy stays more often, which hurts in s_{1} and helps in s_{2}.');
    s.step('**The performance difference lemma.** Weight each state by the visits of the new policy, add up, and the result is exactly the gain in J. No approximation is involved.', t => go(t, L, 1));
    s.step('The catch is the weights. The blue column belongs to the new policy. An optimiser that tries many candidates cannot collect new data for each of them.', t => go(t, L, 2));
    s.step('**The surrogate** uses the visits of the old policy. Under the new policy the walk spends more time in s_{1}, 0.569 against 0.457, and the surrogate misses that. It promises 1.218 and the truth is 1.053.', t => go(t, L, 3));
    s.step('Take the step to its end, x = 1. The surrogate promises +2.031. In truth the walk is stuck in s_{1} and everything is lost. The surrogate is an honest guide only while the visits stay similar.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: the lower bound
  (function lowerBound() {
    const s = new Scene('#s-bound', { height: 460 });
    const B = D.bound;
    const A = F.axes({ x: 110, y: 50, w: 560, h: 320, xr: [0.3, 1], yr: [-3, 3], xt: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], yt: [-3, -2, -1, 0, 1, 2, 3], fy: v => minus(v), xlab: 'x of the new policy (the old one has x = 0.5)', ylab: 'change of J' });
    const Z = F.axes({ x: 110, y: 50, w: 560, h: 320, xr: [0.49, 0.53], yr: [-0.1, 0.15], xt: [0.49, 0.5, 0.51, 0.52, 0.53], yt: [-0.1, -0.05, 0, 0.05, 0.1, 0.15], fy: v => fx(v, 2), xlab: 'x of the new policy, magnified', ylab: 'change of J', ylabDx: 56 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2]), () => {
        A.draw(ctx); seg(ctx, A.X(0.3), A.Y(0), A.X(1), A.Y(0), C.GREY_C);
        clipTo(ctx, A, () => {
          fade(ctx, G(p, 2), () => F.polyline(ctx, A, B.x.map((x, i) => [x, B.wide[1][i] - B.wide[2][i]]).filter(q => q[1] > -6), C.WHITE));
          fade(ctx, G(p, 1), () => F.polyline(ctx, A, pts(B.x, B.wide[1]), K.adv, { dash: [7, 5] }));
          F.polyline(ctx, A, pts(B.x, B.wide[0]), K.rew, { width: 3 });
        });
        dot(ctx, A.X(0.5), A.Y(0), K.pol, 6);
        tx(ctx, 'true change', A.X(0.84), A.Y(0.72), { size: 15, color: K.rew, align: 'center' });
        fade(ctx, G(p, 1), () => tx(ctx, 'surrogate', A.X(0.8) - 8, A.Y(1.75), { size: 15, color: K.adv, align: 'right' }));
        fade(ctx, G(p, 2), () => tx(ctx, 'lower bound', A.X(0.63), A.Y(-2.3), { size: 15, color: C.WHITE, align: 'left' }));
      });
      fade(ctx, W(p, 3), () => {
        Z.draw(ctx); seg(ctx, Z.X(0.49), Z.Y(0), Z.X(0.53), Z.Y(0), C.GREY_C);
        const x = B.d.map(d => 0.5 + d);
        clipTo(ctx, Z, () => { F.polyline(ctx, Z, x.map((v, i) => [v, B.fine[1][i] - B.fine[2][i]]), C.WHITE); F.polyline(ctx, Z, pts(x, B.fine[0]), K.rew, { width: 3 }); });
        const xs = 0.5 + B.step;
        seg(ctx, Z.X(xs), Z.Y(0), Z.X(xs), Z.Y(B.gain), K.hi, { dash: [4, 4], width: 1.6 });
        dot(ctx, Z.X(xs), Z.Y(B.guar), K.hi, 6); dot(ctx, Z.X(xs), Z.Y(B.gain), K.rew, 5); dot(ctx, Z.X(0.5), Z.Y(0), K.pol, 6);
        tx(ctx, 'true change', Z.X(0.5235), Z.Y(0.118), { size: 15, color: K.rew, align: 'right' }); tx(ctx, 'lower bound', Z.X(0.5205), Z.Y(-0.055), { size: 15, color: C.WHITE, align: 'right' });
      });
      fade(ctx, W(p, 0), () => F.facts(ctx, 710, 110, 220, [['x = 0.6', '+0.403'], ['x = 0.8', '+1.053'], ['x = 1', '−1.871']], { title: 'true change of J', titleColor: K.rew, size: 15, lh: 28 }));
      fade(ctx, W(p, 1), () => F.facts(ctx, 710, 110, 220, [['x = 0.6', '+0.406'], ['x = 0.8', '+1.218'], ['x = 1', '+2.031']], { title: 'surrogate', titleColor: K.adv, size: 15, lh: 28 }));
      fade(ctx, W(p, 2), () => F.facts(ctx, 710, 110, 220, [['x = 0.51', '+0.018'], ['x = 0.6', '−1.903'], ['x = 0.8', '−19.56'], ['x = 1', '−55.70']], { title: 'lower bound', titleColor: C.WHITE, size: 15, lh: 28 }));
      fade(ctx, W(p, 3), () => F.facts(ctx, 700, 110, 240, [['best x', '0.5088'], ['guaranteed', '+0.0179'], ['true change', '+0.0357'], ['bound 0 at', '0.5176']], { title: 'largest guarantee', titleColor: K.hi, size: 15, lh: 28 }));
      fade(ctx, W(p, 4), () => {
        tx(ctx, 'for the step to x = 0.6: how much could the surrogate be wrong?', 480, 60, { size: 16 });
        [['the real error of the surrogate', B.links[0], K.rew, 4], ['if every changed visit cost the largest mean advantage', B.links[1], K.adv, 3], ['and if the visits moved as far as the theorem allows', B.links[2], C.WHITE, 3]].forEach(([l, v, c, d], i) => {
          const y = 120 + 88 * i;
          tx(ctx, l, 120, y, { size: 15, align: 'left', color: c });
          bar(ctx, 120, y + 40, Math.max(v / B.links[2] * 620, 1.5), 22, c); mono(ctx, v.toFixed(d), 120 + v / B.links[2] * 620 + 10, y + 29, { size: 16, color: c, align: 'left' });
        });
        tx(ctx, 'last bar: the penalty term of (3.85)', 480, 392, { size: 14 });
      });
      fade(ctx, W(p, 5), () => {
        tx(ctx, 'updates until J is within 1 % of the best shared policy, always maximising the bound', 480, 60, { size: 16 });
        [[0.5, 6], [0.9, 61], [0.95, 137], [0.99, 836]].forEach(([g, n], i) => {
          const y = 125 + 58 * i;
          math(ctx, `γ = ${g}`, 180, y, { align: 'right', size: 18 });
          bar(ctx, 200, y + 13, n / 836 * 600, 26, K.pol); mono(ctx, String(n), 212 + n / 836 * 600, y, { size: 17, color: K.pol, align: 'left' });
        });
        tx(ctx, 'exact expectations, no sampling error, every single update guaranteed to improve', 480, 380, { size: 15, color: K.hi });
      });
    }, { st: 0 });
    s.step('The coin policy sits at the dot. The gold curve is the exact change of J when the shared probability moves to x. It rises, turns at 0.839, and falls below zero shortly before x = 1.');
    s.step('**The surrogate** is a straight line here. It touches the truth at the old policy with the same slope. Near 0.5 the two agree, and far away it promises gains that do not exist.', t => go(t, L, 1));
    s.step('**Subtract the penalty** of (3.85). The result is never above the gold curve, so wherever it is positive the new policy is surely better. It leaves the picture almost at once.', t => go(t, L, 2));
    s.step('Magnify the region around 0.5. The bound has its top at x = 0.5088 and is negative again from 0.5176 on. It certifies steps of less than two hundredths.', t => go(t, L, 3));
    s.step('**Where is it loose?** At x = 0.6 the surrogate is wrong by 0.0026. The theorem allows for 2.309, about 900 times as much. It must cover the worst world with these numbers, and the loop is not that world.', t => go(t, L, 4));
    s.step('Safety has a price. Repeating the best guaranteed step climbs steadily, and it takes 61 exact updates at γ = 0.9 and 836 at γ = 0.99. Practical methods keep the idea and drop the constant.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: TRPO
  (function trpo() {
    const s = new Scene('#s-trpo', { height: 480 });
    const T = D.trpo, gx = T.gx, gy = T.gy, dx = gx[1] - gx[0], dy = gy[1] - gy[0];
    const A = F.axes({ x: 180, y: 34, w: 310, h: 372, xr: [gx[0], gx[gx.length - 1]], yr: [gy[0], gy[gy.length - 1]], fx: v => minus(v), xt: [-1, 0, 1, 2, 3, 4], yt: [-4, -3, -2, -1, 0, 1], fy: v => minus(v), xlab: 'θ_{1}, log-odds of stay in s_{1}', ylab: 'θ_{2}, log-odds of stay in s_{2}' });
    const Z = F.axes({ x: 130, y: 60, w: 700, h: 300, xr: [0, 6.3], yr: [0, 10], xt: [0, 1, 2, 3, 4, 5, 6], yt: [0, 3, 6, 9], xlab: 'TRPO updates', ylab: 'J' });
    const P0 = T.th, full = T.tries[0], half = T.tries[1];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2, 3, 4, 5]), () => {
        clipTo(ctx, A, () => T.J.forEach((row, i) => row.forEach((v, j) => {
          ctx.save(); ctx.globalAlpha *= 0.04 + 0.42 * clamp(v / 5); ctx.fillStyle = K.rew;
          const xa = Math.round(A.X(gx[j] - dx / 2)), xb = Math.round(A.X(gx[j] + dx / 2)), ya = Math.round(A.Y(gy[i] + dy / 2)), yb = Math.round(A.Y(gy[i] - dy / 2));
          ctx.fillRect(xa, ya, xb - xa, yb - ya); ctx.restore();
        })));
        A.draw(ctx);
        fade(ctx, G(p, 2), () => { F.polyline(ctx, A, T.quad, C.WHITE, { dash: [6, 5], width: 2 }); });
        fade(ctx, G(p, 4), () => clipTo(ctx, A, () => F.polyline(ctx, A, T.true, K.pol, { width: 2.6 })));
        fade(ctx, only(p, [1, 2]), () => {
          const arrow = (v, c, name, oy, al) => { const n = Math.hypot(...v), q = [P0[0] + 1.15 * v[0] / n, P0[1] + 1.15 * v[1] / n]; vec(ctx, A.X(P0[0]), A.Y(P0[1]), A.X(q[0]), A.Y(q[1]), c, { width: 3 }); tx(ctx, name, A.X(P0[0] + 0.62 * (q[0] - P0[0])) + (al === 'left' ? 11 : -11), A.Y(P0[1] + 0.62 * (q[1] - P0[1])) + oy, { size: 15, color: c, align: al }); };
          arrow(T.g, C.WHITE, 'g', 2, 'right'); arrow(T.v, K.hi, 'v', 0, 'left');
        });
        fade(ctx, only(p, [3, 4]), () => { vec(ctx, A.X(P0[0]), A.Y(P0[1]), A.X(full[0]), A.Y(full[1]), K.hi, { width: 3 }); });
        fade(ctx, only(p, [3, 4, 5]), () => { dot(ctx, A.X(full[0]), A.Y(full[1]), k >= 4 ? K.bad : K.hi, 6); });
        fade(ctx, W(p, 5), () => { vec(ctx, A.X(P0[0]), A.Y(P0[1]), A.X(half[0]), A.Y(half[1]), K.hi, { width: 3 }); dot(ctx, A.X(half[0]), A.Y(half[1]), K.hi, 6); });
        dot(ctx, A.X(P0[0]), A.Y(P0[1]), K.pol, 7);
        tx(ctx, 'π_{k}', A.X(P0[0]) + 14, A.Y(P0[1]) + 14, { size: 17, font: 'math', align: 'left' });
      });
      const facts = { 0: [['stay in s_{1}', '0.8'], ['stay in s_{2}', '0.2'], ['J', '0.319', K.rew]], 1: [['g', '(−0.019, 0.030)'], ['F, diagonal', '0.116, 0.026'], ['v = F^{−1}g', '(−0.159, 1.188)', K.hi], ['angle', '23.8°']],
        2: [['δ', '0.05'], ['model of KL', '½ dᵀF d']], 3: [['η = √(2δ / vᵀF v)', '1.603'], ['model of KL', '0.0500'], ['stay in s_{2}', '0.2 → 0.627']], 4: [['δ', '0.0500'], ['model of KL', '0.0500'], ['true KL', '0.0647', K.bad]], 5: [['step × 0.8', '1.282'], ['true KL', '0.0402', K.hi], ['stay in s_{2}', '0.534'], ['J', '0.319 → 1.378', K.rew]] }[k];
      if (facts) fade(ctx, W(p, k), () => F.facts(ctx, 620, 70, 316, facts, { size: 14.5, lh: 32, title: ['the starting policy', 'two directions', 'the trust region', 'a step to the edge', 'the check', 'after one backtrack'][k] }));
      fade(ctx, only(p, [0, 1, 2, 3, 4, 5]), () => {
        const it = [{ label: 'brighter: higher true J', color: K.rew, swatch: true }];
        if (k >= 2) it.push({ label: 'quadratic model of KL = δ', color: C.WHITE, dash: [6, 5] });
        if (k >= 4) it.push({ label: 'true KL = δ', color: K.pol });
        F.legend(ctx, 626, 300, it, { vertical: true, size: 14.5, rowH: 28 });
      });
      fade(ctx, W(p, 6), () => {
        Z.draw(ctx); seg(ctx, Z.X(0), Z.Y(9), Z.X(6.3), Z.Y(9), K.hi, { dash: [6, 5] }); tx(ctx, 'the best policy, J = 9', Z.X(0.1), Z.Y(9) - 13, { size: 14, color: K.hi, align: 'left' });
        F.polyline(ctx, Z, T.pathJ.map((v, i) => [i, v]), K.rew, { dots: true });
        T.pathJ.forEach((v, i) => mono(ctx, v.toFixed(2), Z.X(i) + 12, Z.Y(v) + (i ? 18 : -24), { size: 14, color: K.rew, align: 'left' }));
      });
    }, { st: 0 });
    s.step('One log-odds for each state, so the policy is a point in this plane. The start is a poor policy: it lingers in s_{1} and leaves s_{2}. Staying in s_{2} is the thing to learn, which means moving up.');
    s.step('The gradient g of the surrogate also leans left, since s_{1} is visited more. The **natural gradient** v measures a step by how much the policy changes where the walk goes, and it points nearly straight up. (The arrows show directions, not lengths.)', t => go(t, L, 1));
    s.step('**The trust region.** The mean KL from the old policy may be at most δ = 0.05. TRPO replaces the KL by a quadratic, and the allowed steps d form an ellipse. It is long upwards because s_{2} is visited rarely.', t => go(t, L, 2));
    s.step('Maximise the linear surrogate inside the ellipse. The solution goes along v and stops at the edge. That fixes the length: no learning rate has to be chosen, but δ has to be.', t => go(t, L, 3));
    s.step('The quadratic is only a model. The green curve is where the true KL equals δ. The full step lies outside it, with a KL of 0.0647, and is rejected.', t => go(t, L, 4));
    s.step('**Backtracking.** Shrink the step by 0.8 and test again. Now the KL is 0.0402 and the surrogate has grown, so the step is accepted.', t => go(t, L, 5));
    s.step('Repeat with exact expectations. Six updates bring J within one percent of the optimum. Each update had a KL of at most 0.05, wherever it started.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: the clip, sample by sample
  (function clip() {
    const s = new Scene('#s-clip', { height: 520 });
    const X = [0.5, 0.55, 0.6, 0.7, 0.7, 0.7], eps = 0.2;
    const cell = [['s_{1}, go', 0, 0, COIN.adv[0][0]], ['s_{2}, stay', 1, 1, COIN.adv[1][1]], ['s_{1}, stay', 0, 1, COIN.adv[0][1]], ['s_{2}, go', 1, 0, COIN.adv[1][0]]];
    const place = [[60, 44], [330, 44], [60, 272], [330, 272]];
    const val = (rho, adv) => Math.min(rho * adv, clamp(rho, 1 - eps, 1 + eps) * adv);
    const T = F.axes({ x: 660, y: 84, w: 270, h: 300, xr: [0.4, 1], yr: [-1, 2.2], xt: [0.4, 0.6, 0.8, 1], yt: [-1, 0, 1, 2], fy: v => minus(v), xlab: 'x', ylab: 'change', ylabDx: 34 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), x = at(p, X), show5 = k === 5;
      cell.forEach(([name, st, a, adv], i) => {
        const [px, py] = place[i], w = 236, h = 168, rho = a ? x / 0.5 : (1 - x) / 0.5;
        const RX = r => px + 14 + (r - 0.4) / 1.2 * (w - 28), scale = 88 / Math.abs(adv), RY = v => py + 34 + (adv > 0 ? 1.6 * Math.abs(adv) - v : -0.4 * Math.abs(adv) - v) * scale;
        const dead = adv > 0 ? rho > 1 + eps + 1e-9 : rho < 1 - eps - 1e-9, lit = (k === 3 && dead) || (k === 4 && !dead);
        panel(ctx, px, py, w, h, { color: lit ? K.hi : C.GREY_D, width: lit ? 2.6 : 1.4 });
        tx(ctx, `${name}:  Adv ${signed(adv)}`, px + 12, py + 16, { size: 14.5, align: 'left', color: K.adv });
        [1 - eps, 1, 1 + eps].forEach(r => seg(ctx, RX(r), py + 32, RX(r), py + h - 24, K.grid, { width: 1.2 }));
        [['0.8', 0.8], ['1', 1], ['1.2', 1.2]].forEach(([l, r]) => mono(ctx, l, RX(r), py + h - 12, { size: 13, color: C.GREY_C }));
        ctx.save(); ctx.beginPath(); ctx.rect(px + 4, py + 28, w - 8, h - 52); ctx.clip();
        F.seg(ctx, RX(0.4), RY(0.4 * adv), RX(1.6), RY(1.6 * adv), K.adv, { dash: [5, 5], width: 1.8 });
        const q = [0.4, 0.8, 1.2, 1.6].map(r => [RX(r), RY(val(r, adv))]);
        q.slice(1).forEach((b, j) => seg(ctx, ...q[j], ...b, K.pol, { width: 3 }));
        ctx.restore();
        dot(ctx, RX(rho), RY(val(rho, adv)), dead ? C.GREY_B : K.hi, 7);
        const words = k === 0 ? 'ratio 1' : `ratio ${rho.toFixed(2)}` + (k >= 3 ? (dead ? ', slope 0' : ', slope ' + signed(adv)) : '');
        tx(ctx, words, px + w / 2, py + h + 17, { size: 14.5, color: dead ? C.GREY_B : K.hi });
      });
      tx(ctx, 'across: ratio π / π_{k}.  up: the sample’s term', 313, 20, { size: 14 });
      fade(ctx, only(p, [0, 1, 2, 3, 4]), () => {
        math(ctx, `x = ${x.toFixed(2)}`, 780, 84, { size: 24, color: K.pol });
        F.legend(ctx, 650, 126, [{ label: 'without the clip', color: K.adv, dash: [5, 5] }, { label: 'min of both, equation (3.92)', color: K.pol }], { vertical: true, size: 14.5, rowH: 26 });
      });
      const note = ['All four samples sit where\nboth curves are the same.', 'Every sample still pulls. The\nstep is a policy gradient step.', 'Both samples of s_{2} reach\nthe corner of their curve.', 'Both samples of s_{2} have got\nwhat they asked for. They are\nflat and ask for nothing more.', 'Both samples of s_{1} have moved\nthe wrong way. The min keeps\ntheir full slope, so they pull x\nback, with nothing against them.'][k];
      if (note) fade(ctx, W(p, k), () => note.split('\n').forEach((l, i) => tx(ctx, l, 780, 220 + 26 * i, { size: 15.5, color: k >= 3 ? K.hi : C.GREY_A })));
      fade(ctx, W(p, 5), () => {
        T.draw(ctx); seg(ctx, T.X(0.4), T.Y(0), T.X(1), T.Y(0), C.GREY_C, { width: 1 });
        clipTo(ctx, T, () => { F.polyline(ctx, T, pts(D.clip.x, D.clip.sur), K.adv, { dash: [5, 5] }); F.polyline(ctx, T, pts(D.clip.x, D.clip.clip), K.pol, { width: 3 }); });
        dot(ctx, T.X(0.6), T.Y(0.4061), K.hi, 6);
        tx(ctx, 'top: 0.6', T.X(0.6) - 6, T.Y(0.4061) - 20, { size: 14, color: K.hi, align: 'right' });
        tx(ctx, 'surrogate', T.X(0.8) - 8, T.Y(1.5), { size: 14, color: K.adv, align: 'right' }); tx(ctx, 'clipped', T.X(0.9), T.Y(-0.36), { size: 14, color: K.pol, align: 'right' });
        tx(ctx, 'all samples together', 795, 56, { size: 15 });
      });
    }, { st: 0 });
    s.step('The shared policy again, starting at the coin. Its samples come in four kinds. Each has a ratio of new to old probability and a term in the objective. The corner of each curve is where the clip begins, with ϵ = 0.2.');
    s.step('**Small step, x = 0.55.** The ratios are 1.1 for stay and 0.9 for go. Both curves still agree everywhere, so the clip has done nothing at all yet.', t => go(t, L, 1));
    s.step('**x = 0.6.** The ratio of stay is now 1.2 and the ratio of go is 0.8. This is the edge of the allowed band.', t => go(t, L, 2));
    s.step('**x = 0.7, gradient zero.** A positive advantage with a ratio above 1.2, and a negative advantage with a ratio below 0.8. These samples have already moved in the right direction by more than ϵ.', t => go(t, L, 3));
    s.step('**x = 0.7, gradient alive.** A positive advantage with a ratio of 0.6, and a negative advantage with a ratio of 1.4. They are outside the band too, on the wrong side, and the clip does not touch them.', t => go(t, L, 4));
    s.step('**The sum.** Up to 0.6 the clipped objective equals the surrogate. Beyond it only the samples of s_{1} have a slope, and they point back. The objective has a top at 0.6 although the surrogate climbs on.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: epochs, with Algorithm 9
  (function epochs() {
    const s = new Scene('#s-epochs', { width: 660, height: 430, code: { title: 'Algorithm 9: PPO with GAE', lang: 'py',
      lines: [['2', 'for k in iterations:'], ['3', '    old = φ'], ['4', '    s, a, r = rollout(π[old], T)'], ['5', '    v = V[φ](s)'], ['6', '    A, y = gae(r, v, γ, λ)'], ['7', '    for m in range(M):'], ['8', '        ρ = π[φ](a|s) / π[old](a|s)'], ['9', '        ρc = clip(ρ, 1-ϵ, 1+ϵ)'], ['10', '        L = (V[φ](s)-y)**2 - min(ρ*A, ρc*A)'], ['11', '        φ -= η * grad(mean(L))']],
      vars: { φ: K.pol, π: K.pol, old: K.off, s: K.state, a: K.act, r: K.rew, V: K.val, v: K.val, A: K.adv, y: K.rew, ρ: K.off, ρc: K.off, m: C.GREY_A } } });
    const E = D.epochs, idx = m => E.marks.indexOf(m);
    const A = F.axes({ x: 78, y: 46, w: 550, h: 290, xr: [0, 200], yr: [-1.5, 1.5], xt: [0, 50, 100, 150, 200], yt: [-1.5, -1, -0.5, 0, 0.5, 1, 1.5], fy: v => fx(v, 1), xlab: 'epochs on the same batch', ylab: 'change of the true J' });
    const N = F.axes({ x: 78, y: 46, w: 550, h: 290, xr: [0, 10], yr: [-1.5, 1.5], xt: [0, 2, 4, 6, 8, 10], yt: [-1.5, -1, -0.5, 0, 0.5, 1, 1.5], fy: v => fx(v, 1), xlab: 'epochs on the same batch', ylab: 'change of the true J' });
    const upTo = (c, m) => pts(E.marks, c).filter(q => q[0] <= m);
    const T = D.ppo;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, W(p, 0), () => {
        tx(ctx, 'one batch: 256 steps of the coin policy', 330, 50, { size: 16 });
        const rows = [['s', ['1', '2', '2', '2', '3', '1', '1', '2'], K.state], ['a', ['go', 'stay', 'stay', 'go', '·', 'stay', 'go', 'go'], K.act], ['r', ['0', '1', '1', '0', '0', '0', '0', '0'], K.rew]];
        rows.forEach(([n, vals, c], i) => { math(ctx, n, 62, 110 + 46 * i, { color: c, size: 19 }); vals.forEach((v, j) => { panel(ctx, 90 + 62 * j, 92 + 46 * i, 56, 36, { color: c, radius: 5 }); mono(ctx, v, 118 + 62 * j, 110 + 46 * i, { size: 15, color: C.WHITE }); }); mono(ctx, '…', 604, 110 + 46 * i, { size: 17 }); });
        tx(ctx, 'after each step the walk returns to s_{1} with probability 0.1,', 330, 270, { size: 14.5 }); tx(ctx, 'so that states appear as often as p(s) of (3.22) says', 330, 292, { size: 14.5 });
        tx(ctx, 'next: averages over 400 such batches', 330, 340, { size: 14.5, color: K.hi });
      });
      fade(ctx, W(p, 1), () => {
        tx(ctx, 'exact advantages, which GAE estimates from the batch', 330, 60, { size: 16 });
        [['s_{1}, go', 0, 0], ['s_{1}, stay', 0, 1], ['s_{2}, go', 1, 0], ['s_{2}, stay', 1, 1]].forEach(([n, i, a], j) => {
          const v = COIN.adv[i][a], y = 120 + 46 * j;
          tx(ctx, n, 150, y, { size: 16, align: 'right' }); bar(ctx, v > 0 ? 380 : 380 + v * 170, y + 12, Math.abs(v) * 170, 24, K.adv); mono(ctx, signed(v), v > 0 ? 390 + v * 170 : 370 + v * 170, y, { size: 15, color: K.adv, align: v > 0 ? 'left' : 'right' });
        });
        seg(ctx, 380, 98, 380, 282, C.GREY_C);
        tx(ctx, 'here the critic is the exact V of the coin, and λ = 0.95', 330, 330, { size: 14.5 });
      });
      fade(ctx, only(p, [2, 3]), () => {
        N.draw(ctx); seg(ctx, N.X(0), N.Y(0), N.X(10), N.Y(0), C.GREY_C, { width: 1.2 });
        const m = k <= 2 ? 1 : 5, y = E.clip.mean[idx(m)];
        F.polyline(ctx, N, upTo(E.clip.mean, m), K.pol, { dots: true, width: 3 });
        tx(ctx, `after ${m} epoch${m > 1 ? 's' : ''}: ${signed(y)}`, N.X(m) + 14, N.Y(y) - 4, { size: 15, color: K.pol, align: 'left' });
        tx(ctx, 'mean of 400 batches', N.X(10), N.Y(1.34), { size: 14, color: C.GREY_B, align: 'right' });
      });
      fade(ctx, only(p, [4, 5]), () => {
        A.draw(ctx); seg(ctx, A.X(0), A.Y(0), A.X(200), A.Y(0), C.GREY_C, { width: 1.2 });
        const m = 200;
        fade(ctx, W(p, 5), () => { F.polyline(ctx, A, pts(E.marks, E.free.mean), K.bad, { dots: true, dash: [6, 5] }); tx(ctx, 'without the clip', A.X(88), A.Y(-0.42), { size: 14.5, color: K.bad, align: 'left' }); });
        F.polyline(ctx, A, upTo(E.clip.mean, m), K.pol, { dots: true, width: 3 });
        const y = E.clip.mean[idx(m)];
        if (k < 5) tx(ctx, `after ${m} epochs: ${signed(y)}`, A.X(200), A.Y(y) - 20, { size: 15, color: K.pol, align: 'right' });
        else tx(ctx, 'with the clip', A.X(200), A.Y(y) - 20, { size: 14.5, color: K.pol, align: 'right' });
        tx(ctx, 'mean of 400 batches', A.X(200), A.Y(1.34), { size: 14, color: C.GREY_B, align: 'right' });
      });
      fade(ctx, W(p, 6), () => {
        tx(ctx, '150 iterations of the whole algorithm, 40 seeds', 330, 50, { size: 16 });
        [['one shared number', T.shared_clip, D.world.best[1], 3], ['two numbers', T.table_clip, 9, 9]].forEach(([n, v, best, top], i) => {
          const y = 120 + 118 * i;
          tx(ctx, n, 60, y - 20, { size: 15, align: 'left' });
          bar(ctx, 60, y + 24, v[0] / 9 * 430, 26, K.rew); mono(ctx, `${v[0].toFixed(4)} ± ${v[1].toFixed(4)}`, 72 + v[0] / 9 * 430, y + 11, { size: 15, color: K.rew, align: 'left' });
          bar(ctx, 60, y + 56, best / 9 * 430, 26, K.hi, 0.35); mono(ctx, `best ${best.toFixed(3)}`, 72 + best / 9 * 430, y + 43, { size: 15, color: K.hi, align: 'left' });
        });
        tx(ctx, 'mean ± standard error of the final J, exactly evaluated', 330, 370, { size: 14 });
      });
    }, { st: 0 });
    s.step('Algorithm 9 collects a batch with the current policy, frozen under the name `old`. We follow it on the loop with one shared parameter.', { hl: ['3', '4'], tok: ['old', 's', 'a', 'r'], watch: { T: 256, ϵ: 0.2 } });
    s.step('GAE turns rewards and values into one advantage and one critic target per step. How it works is on the previous page.', { hl: ['5', '6'], tok: ['v', 'A', 'y'], watch: { T: 256, λ: 0.95 } }, t => go(t, L, 1));
    s.step('**The first epoch.** Every ratio is 1, so nothing is clipped, and the gradient of ρA is A∇log π. This is one plain actor-critic step. J rises by 0.206 on average.', { hl: ['7', '8', '9', '10', '11'], tok: ['ρ', 'ρc', 'A', 'φ', 'm'], watch: { m: 1, x: E.clip.x[1].toFixed(3), clipped: '0 %' }, trace: 'ρ = 1, so min(ρ*A, ρc*A) = A' }, t => go(t, L, 2));
    s.step(`**The fifth epoch** on the same data. The ratio is close to 1.2 and ${Math.round(100 * E.clip.dead[4])} percent of the samples have gone silent. J is up by 0.394 for one batch of experience.`, { hl: ['7', '8', '9', '10', '11'], tok: ['ρ', 'ρc', 'A', 'φ', 'm'], watch: { m: 5, x: E.clip.x[4].toFixed(3), clipped: `${Math.round(100 * E.clip.dead[4])} %` }, trace: '' }, t => go(t, L, 3));
    s.step('**Two hundred epochs.** The policy hangs around x = 0.6 and J stays where it was. More passes add nothing, and they do no harm.', { hl: ['7', '8', '9', '10', '11'], tok: ['ρ', 'ρc', 'A', 'φ', 'm'], watch: { m: 200, x: E.clip.x[14].toFixed(3), clipped: `${Math.round(100 * E.clip.dead[14])} %` } }, t => go(t, L, 4));
    s.step('**The same batches without the clip.** After 10 epochs J has gained more, 1.045. Then the policy runs on toward x = 1. After 50 epochs J is below the start in 79 percent of the runs, and after 200 in all of them.', { hl: ['9', '10'], tok: ['ρ', 'ρc', 'A'], watch: { m: 200, 'x, no clip': E.free.x[14].toFixed(3) }, trace: '' }, t => go(t, L, 5));
    s.step('**The outer loop.** New data, new centre for the ratios. After 150 iterations with M = 10 and a critic learned from zero, PPO is close to the best policy of each class, which we know exactly.', { hl: ['2', '3', '4', '5', '6', '7'], tok: ['old', 'φ'], watch: { iterations: 150, M: 10 } }, t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: two KLs
  (function kls() {
    const s = new Scene('#s-kl', { height: 440 });
    const Q = D.kl, bw = 38, X0 = 82, Y0 = 330, H = 1100;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2]), () => {
        seg(ctx, X0, Y0, X0 + 21 * bw, Y0, C.GREY_C);
        Q.pk.forEach((v, i) => { bar(ctx, X0 + i * bw + 4, Y0, bw - 8, v * H, K.off, 0.6); if (i % 5 === 0) mono(ctx, String(i), X0 + (i + 0.5) * bw, Y0 + 17, { size: 13, color: C.GREY_C }); });
        tx(ctx, 'action', X0 + 10.5 * bw, Y0 + 40, { size: 14 });
        tx(ctx, 'bars: the old policy π_{k}', X0 + 10.5 * bw, 30, { size: 15, color: K.off });
        const line = (q, c) => q.forEach((v, i) => { const a = [X0 + (i + 0.5) * bw, Y0 - v * H]; if (i) { const b = [X0 + (i - 0.5) * bw, Y0 - q[i - 1] * H]; seg(ctx, ...b, ...a, c, { width: 3 }); } });
        fade(ctx, W(p, 1), () => { line(Q.first, K.pol); tx(ctx, 'smallest KL(π || π_{k}) = 0.692', X0 + 10 * bw, 80, { size: 16, color: K.pol }); });
        fade(ctx, W(p, 2), () => { line(Q.second, K.pol); tx(ctx, 'smallest KL(π_{k} || π) = 0.484', X0 + 10.5 * bw, 80, { size: 16, color: K.pol }); });
      });
      fade(ctx, W(p, 3), () => {
        const f = Q.four, B0 = 320, S = 230, set = [['old policy π_{k}', f.pk, K.off, 40], ['KL(π || π_{k}) ≤ 0.5', f.one, K.pol, 350], ['KL(π_{k} || π) ≤ 0.5', f.two, K.pol, 660]];
        set.forEach(([n, q, c, x], j) => {
          tx(ctx, n, x + 125, 46, { size: 16, color: c }); seg(ctx, x, B0, x + 250, B0, C.GREY_C);
          q.forEach((v, i) => { bar(ctx, x + 62 * i + 10, B0, 42, v * S, c); mono(ctx, v.toFixed(3), x + 62 * i + 31, B0 - v * S - 12, { size: 14, color: c }); mono(ctx, signed(f.A[i], 1), x + 62 * i + 31, B0 + 18, { size: 14, color: K.adv }); });
          mono(ctx, `entropy ${f.H[j].toFixed(3)}`, x + 125, B0 + 82, { size: 14.5 });
        });
        tx(ctx, 'under each bar: the advantage of that action', 480, B0 + 48, { size: 14, color: K.adv });
      });
      fade(ctx, W(p, 4), () => {
        const V = D.vmpo, n = ['s_{1}, go', 's_{1}, stay', 's_{2}, go', 's_{2}, stay', 's_{3}'];
        tx(ctx, 'weight w = exp(Adv/λ)/Z', 230, 46, { size: 16, color: K.off }); seg(ctx, 40, 320, 430, 320, C.GREY_C);
        V.w.forEach((v, i) => { bar(ctx, 52 + 78 * i, 320, 50, v * 120, K.off); mono(ctx, v.toFixed(3), 77 + 78 * i, 320 - v * 120 - 12, { size: 14, color: K.off }); tx(ctx, n[i], 77 + 78 * i, 340, { size: 14 }); });
        tx(ctx, 'δ = 0.1 gives λ = 1.074', 230, 380, { size: 14.5 });
        tx(ctx, 'share of each state', 690, 46, { size: 16, color: K.state }); seg(ctx, 500, 320, 890, 320, C.GREY_C);
        V.before.forEach((v, i) => { bar(ctx, 520 + 130 * i, 320, 46, v * 480, K.state, 0.35); bar(ctx, 570 + 130 * i, 320, 46, V.after[i] * 480, K.state); mono(ctx, v.toFixed(3), 540 + 130 * i, 320 - v * 480 - (i === 1 ? 12 : 12), { size: 13, color: C.GREY_B }); mono(ctx, V.after[i].toFixed(3), 597 + 130 * i, 320 - V.after[i] * 480 - (Math.abs(v - V.after[i]) < 0.045 && v > V.after[i] ? 12 : 12), { size: 13, color: K.state }); math(ctx, `s_{${i + 1}}`, 568 + 130 * i, 340); });
        tx(ctx, 'pale: before, bright: after the E step', 690, 380, { size: 14.5 });
      });
    }, { st: 0 });
    s.step('An old policy with two favourite regions among 21 actions, around 5 and around 15. We approximate it by a policy that can only make one bump, and ask which bump is closest.');
    s.step('**KL(π || π_{k})**, the order that VMPO uses. It punishes π for putting probability where π_{k} has almost none. The best bump sits on one mode and ignores the other. This is called mode-seeking.', t => go(t, L, 1));
    s.step('**KL(π_{k} || π)**, the order of TRPO. It punishes π for missing places where π_{k} acts. The best bump spreads over both modes and over the gap. This is mode-covering.', t => go(t, L, 2));
    s.step('Without the restriction to one bump: maximise the expected advantage inside each trust region, four actions, δ = 0.5. VMPO’s order pushes the worst action down to 0.039, TRPO’s to 0.086. Here VMPO’s policy also has less entropy.', t => go(t, L, 3));
    s.step('**The E step on the loop.** Each pair is reweighted by the exponential of its advantage. The weights also shift probability between states: s_{2}, where the best action is, goes from 0.374 to 0.429.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 8: importance weights along a path
  (function weights() {
    const s = new Scene('#s-is', { height: 440 });
    const S = ['s_{1}', 's_{2}', 's_{2}', 's_{2}', 's_{3}'], A = ['go', 'stay', 'stay', 'go'], Rr = [0, 1, 1, 0], rat = [1.8, 1.8, 1.8, 0.2], w = D.is.path.w, X = i => 170 + 180 * i, tgt = [0.9, 0.9, 0.9, 0.1];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      S.forEach((n, i) => { if (i < 4) { link(ctx, X(i), 70, X(i + 1), 70, { r1: 23, r2: 23, color: K.act }); tx(ctx, A[i], X(i) + 90, 52, { size: 15, color: K.act }); } node(ctx, X(i), 70, n, { r: 23, size: 17 }); });
      const lab = (t, y, c) => tx(ctx, t, 118, y, { size: 14.5, color: c, align: 'right' });
      lab('reward', 128, K.rew); Rr.forEach((v, i) => mono(ctx, String(v), X(i) + 90, 128, { size: 17, color: K.rew }));
      fade(ctx, G(p, 1), () => {
        lab('ratio', 178, K.off);
        rat.forEach((v, i) => mono(ctx, k === 1 ? `${tgt[i]}/0.5 = ${v}` : String(v), X(i) + 90, 178, { size: 15.5, color: K.off }));
      });
      fade(ctx, G(p, 2), () => { lab('product', 228, K.off); w.forEach((v, i) => mono(ctx, String(+v.toFixed(4)), X(i) + 90, 228, { size: 16, color: (k === 2 && i === 3) || (k === 3 && (i === 1 || i === 2)) ? K.hi : K.off })); });
      fade(ctx, W(p, 0), () => { tx(ctx, 'data: a coin in s_{1} and s_{2}.', 480, 230, { size: 16, color: K.off }); tx(ctx, 'question: how good is the policy that stays with 0.1 in s_{1} and 0.9 in s_{2}?', 480, 266, { size: 16, color: K.pol }); mono(ctx, 'return of this path: 0.9 + 0.81 = 1.71', 480, 320, { size: 16, color: K.rew }); });
      fade(ctx, W(p, 1), () => { tx(ctx, 'ratio = probability under the target / probability under the coin', 480, 260, { size: 16 }); tx(ctx, 'the step out of s_{3} would have ratio 1, since both policies have no choice there', 480, 296, { size: 14.5 }); });
      fade(ctx, W(p, 2), () => { tx(ctx, 'ordinary importance sampling (3.105): the last product weights the whole return', 480, 300, { size: 16 }); mono(ctx, '1.1664 · 1.71 = 1.995', 480, 340, { size: 19, color: K.hi }); });
      fade(ctx, W(p, 3), () => { tx(ctx, 'per decision (3.108): every reward gets the product up to its own time', 480, 300, { size: 16 }); mono(ctx, '3.24 · 0.9 + 5.832 · 0.81 = 7.640', 480, 340, { size: 19, color: K.hi }); });
      fade(ctx, W(p, 4), () => {
        const i4 = D.is.T.indexOf(4);
        [['ordinary', 0, K.off], ['per decision', 1, K.val], ['run the target itself', 2, K.pol]].forEach(([n, j, c], i) => { const y = 290 + 36 * i; tx(ctx, n, 330, y, { size: 15.5, align: 'right', color: c }); bar(ctx, 346, y + 11, D.is.sd[j][i4] * 55, 22, c); mono(ctx, D.is.sd[j][i4].toFixed(3), 356 + D.is.sd[j][i4] * 55, y, { size: 15, align: 'left', color: c }); });
        tx(ctx, 'standard deviation of one trajectory’s estimate, T = 4. All three have the mean 1.922', 480, 402, { size: 15 });
      });
    }, { st: 0 });
    s.step('Off-policy evaluation. The data come from one policy and the question is about another. Here is one trajectory of four steps from the coin-tossing behaviour policy.');
    s.step('**The ratio of each step.** How much more often would the target policy have chosen this action? Going in s_{1} and staying in s_{2} count 1.8 times, the last go only 0.2 times. The dynamics of the world cancel.', t => go(t, L, 1));
    s.step('**One weight for the trajectory.** The product of all four ratios multiplies the whole return. The last ratio of 0.2 shrinks rewards that were earned before that action was taken.', t => go(t, L, 2));
    s.step('**One weight per reward.** The reward at time t depends on the actions up to t. Later ratios average to 1 whatever happened before, so they can be left out.', t => go(t, L, 3));
    s.step('Over all trajectories both estimators have the right mean. On this problem the per-decision weights cut the standard deviation from 6.146 to 3.971. Running the target policy would give 0.817.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: the horizon
  (function horizon() {
    const s = new Scene('#s-horizon', { height: 460 });
    const I = D.is, sup = ['1', '10', '100', '1,000', '10,000'];
    const A = F.axes({ x: 110, y: 50, w: 540, h: 320, xr: [0, 30], yr: [0.1, 100000], logy: true, xt: [2, 5, 10, 15, 20, 25, 30], yt: [0.1, 1, 10, 100, 1000, 10000, 100000], fy: v => (v < 1 ? '0.1' : v.toLocaleString('en-US')), xlab: 'horizon T', ylab: 'standard deviation of one estimate (log scale)', ylabDx: 76 });
    const cut = j => pts(I.T, I.sd[j]).filter(q => q[0] >= 2);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2]), () => {
        A.draw(ctx);
        F.polyline(ctx, A, pts(I.T, I.J).filter(q => q[0] >= 2), K.rew, { dash: [6, 5], width: 2 }); F.polyline(ctx, A, cut(2), K.pol, { dots: true });
        tx(ctx, 'J itself, for scale', 672, A.Y(6.48) - 2, { size: 14.5, color: K.rew, align: 'left' }); tx(ctx, 'on-policy', 672, A.Y(1.375) + 4, { size: 14.5, color: K.pol, align: 'left' });
        fade(ctx, G(p, 1), () => { F.polyline(ctx, A, cut(1), K.val, { dots: true }); tx(ctx, 'per decision', 672, A.Y(I.sd[1][I.sd[1].length - 1]), { size: 14.5, color: K.val, align: 'left' }); });
        fade(ctx, G(p, 2), () => { F.polyline(ctx, A, cut(0), K.off, { dots: true }); tx(ctx, 'ordinary', 672, A.Y(I.sd[0][I.sd[0].length - 1]), { size: 14.5, color: K.off, align: 'left' }); });
      });
      const box = { 0: [['T = 5', '0.960'], ['T = 20', '1.361'], ['T = 30', '1.375']], 1: [['T = 5', '5.53'], ['T = 20', '75.9'], ['T = 30', '310']], 2: [['T = 5', '10.2'], ['T = 20', '1,030'], ['T = 30', '13,140']] }[k];
      if (box) fade(ctx, W(p, k), () => F.facts(ctx, 782, 60, 160, box, { size: 14, lh: 26, title: ['on-policy', 'per decision', 'ordinary'][k], titleColor: [K.pol, K.val, K.off][k] }));
      fade(ctx, W(p, 3), () => {
        tx(ctx, 'trajectories needed for a standard error of 10 % of J, at T = 20', 480, 80, { size: 17 });
        [['run the target policy', '6', K.pol], ['per-decision weights', '16,600', K.val], ['ordinary weights', '3,060,000', K.off]].forEach(([n, v, c], i) => { tx(ctx, n, 440, 160 + 70 * i, { size: 17, align: 'right', color: c }); mono(ctx, v, 500, 160 + 70 * i, { size: 24, align: 'left', color: c }); });
      });
      fade(ctx, W(p, 4), () => {
        const S20 = I.sets['20'], J20 = S20.J, X0 = 120, w = 24, XX = v => X0 + v / (3 * J20) * 30 * w;
        [[0, K.off, 'ordinary', 190], [1, K.val, 'per decision', 372]].forEach(([j, c, n, y0]) => {
          seg(ctx, X0, y0, X0 + 30 * w, y0, C.GREY_C);
          S20.hist[j].forEach((h, i) => bar(ctx, X0 + i * w + 1.5, y0, w - 3, h * 0.46, c));
          seg(ctx, XX(J20), y0 - 128, XX(J20), y0, K.rew, { dash: [5, 4], width: 2 });
          tx(ctx, `${n}: half of the estimates are below ${S20.med[j].toFixed(2)}`, X0 + 30 * w, y0 - 100, { size: 15, color: c, align: 'right' });
        });
        tx(ctx, 'truth, J = 5.89', XX(J20), 48, { size: 14.5, color: K.rew });
        [0, 5, 10, 15].forEach(v => mono(ctx, String(v), XX(v), 390, { size: 13, color: C.GREY_C }));
        tx(ctx, 'estimate from 1,000 trajectories, 1,000 repetitions. The last bar holds everything above 17', X0 + 15 * w, 420, { size: 14 });
      });
    }, { st: 0 });
    s.step('How do the estimates behave when trajectories get longer? All curves are computed exactly, by a recursion over the horizon. Running the target policy is the reference: its spread settles near 1.4.');
    s.step('**Per-decision weights** from coin data. The spread keeps growing. In the long run every further step multiplies the second moment by 1.32, and the line becomes straight on this logarithmic axis.', t => go(t, L, 1));
    s.step('**Ordinary weights.** The mean squared weight grows by 1.63 per step, close to the 1.64 that a single choice contributes. The gap to the per-decision weights widens with every step.', t => go(t, L, 2));
    s.step('In terms of data: for the same precision at T = 20 the behaviour policy must supply thousands of trajectories with per-decision weights, and millions with ordinary ones.', t => go(t, L, 3));
    s.step('An unbiased estimate can be wrong nearly always. With 1,000 trajectories the ordinary estimate usually falls far below the truth, because the few trajectories with huge weights are usually absent from the data.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 10: V-trace
  (function vtrace() {
    const s = new Scene('#s-vtrace', { height: 460 });
    const V = D.vtrace, S = 300, B0 = 340;
    const A = F.axes({ x: 110, y: 50, w: 560, h: 310, xr: [0, 2], yr: [0, 8], xt: [0, 0.5, 1, 1.5, 2], yt: [0, 2, 4, 6, 8], xlab: 'ρ̄, the cap on the ratios', ylab: 'value of s_{1} that V-trace finds' });
    const Z = F.axes({ x: 110, y: 50, w: 560, h: 310, xr: [0, 40], yr: [0, 8], xt: [0, 10, 20, 30, 40], yt: [0, 2, 4, 6, 8], xlab: 'sweeps of the expected update', ylab: 'V(s_{1})' });
    // go and stay in s1, go and stay in s2
    const pi = [0.9, 0.1, 0.1, 0.9], cap = [0.5, 0.1, 0.1, 0.5], nrm = [5 / 6, 1 / 6, 1 / 6, 5 / 6], names = ['go', 'stay', 'go', 'stay'], X = i => 90 + 100 * i + (i > 1 ? 60 : 0);
    const L = F.layer(s, (ctx, p) => {
      const now = near(p), k = Math.min(now, 2);   // the bars keep their last labels while they fade
      fade(ctx, only(p, [0, 1, 2]), () => {
        seg(ctx, 70, B0, 560, B0, C.GREY_C); math(ctx, 's_{1}', X(0) + 86, B0 + 46, { color: K.state, size: 19 }); math(ctx, 's_{2}', X(2) + 86, B0 + 46, { color: K.state, size: 19 });
        const h = i => at(p, [pi[i], cap[i], nrm[i]]);
        pi.forEach((v, i) => {
          if (k >= 1) { ctx.save(); ctx.strokeStyle = K.pol; ctx.setLineDash([4, 4]); ctx.strokeRect(X(i), B0 - v * S, 70, v * S); ctx.restore(); }
          bar(ctx, X(i), B0, 70, h(i) * S, k === 0 ? K.pol : K.hi, k === 0 ? 0.75 : 0.6);
          tx(ctx, names[i], X(i) + 35, B0 + 18, { size: 15, color: K.act });
          const lab = [v, cap[i], nrm[i]][k].toFixed(k === 2 ? 3 : 1), top = Math.max([v, cap[i], nrm[i]][k], k === 2 ? v : 0);
          mono(ctx, lab, X(i) + 35, B0 - top * S - 13, { size: 15 });
        });
        [0, 2].forEach(i => { seg(ctx, X(i) - 12, B0 - 0.5 * S, X(i) + 182, B0 - 0.5 * S, K.off, { width: 2, dash: k === 0 ? [] : [7, 5] }); });
        tx(ctx, k === 0 ? 'π_{b} = 0.5' : 'ρ̄ π_{b}', X(3) + 88, B0 - 0.5 * S, { size: 15, color: K.off, align: 'left' });
      });
      const words = { 0: ['ratios π / π_{b}:', 'go in s_{1}: 1.8,  stay: 0.2', 'go in s_{2}: 0.2,  stay: 1.8'], 1: ['a ratio is capped at ρ̄ = 1.', 'Then π_{b} times the capped ratio', 'is min(ρ̄ π_{b}, π), the yellow bars.', 'In each state they add to 0.6.'], 2: ['divide by 0.6:', 'stay with 1/6 in s_{1}', 'and with 5/6 in s_{2}.', 'This policy lies between', 'the coin and the target.'] }[now];
      if (words) fade(ctx, W(p, now), () => words.forEach((l, i) => tx(ctx, l, 690, 130 + 32 * i, { size: 16, align: 'left', color: i ? C.GREY_A : C.WHITE })));
      fade(ctx, W(p, 3), () => {
        const P = v => 110 + v / 8 * 740; seg(ctx, P(0), 230, P(8), 230, C.GREY_C, { width: 2 });
        for (let v = 0; v <= 8; v += 2) { seg(ctx, P(v), 226, P(v), 236, C.GREY_C); mono(ctx, String(v), P(v), 254, { size: 14, color: C.GREY_C }); }
        [[V.Vb[0], 'the coin, π_{b}', K.off], [V.one[0], 'V-trace, ρ̄ = 1', K.hi], [V.V[0], 'the target, π', K.pol]].forEach(([v, n, c], i) => { dot(ctx, P(v), 230, c, 9); mono(ctx, v.toFixed(3), P(v), 200, { size: 17, color: c }); tx(ctx, n, P(v), 172, { size: 14.5, color: c }); });
        vec(ctx, P(V.V[0]), 300, P(V.one[0]), 300, K.bad, { width: 3 }); tx(ctx, 'bias −1.177', (P(V.V[0]) + P(V.one[0])) / 2, 326, { size: 16, color: K.bad });
        tx(ctx, 'exact values of s_{1}', 480, 90, { size: 16 });
      });
      fade(ctx, W(p, 4), () => {
        A.draw(ctx);
        seg(ctx, A.X(0), A.Y(V.V[0]), A.X(2), A.Y(V.V[0]), K.pol, { dash: [6, 5] }); seg(ctx, A.X(0), A.Y(V.Vb[0]), A.X(2), A.Y(V.Vb[0]), K.off, { dash: [6, 5] });
        F.polyline(ctx, A, V.grid, K.hi, { width: 3 }); dot(ctx, A.X(1), A.Y(V.one[0]), K.hi, 6);
        tx(ctx, 'target 6.795', A.X(0.05), A.Y(V.V[0]) - 13, { size: 15, color: K.pol, align: 'left' }); tx(ctx, 'coin 1.871', A.X(1.95), A.Y(V.Vb[0]) + 16, { size: 15, color: K.off, align: 'right' }); tx(ctx, 'ρ̄ = 1: 5.618', A.X(1) + 12, A.Y(V.one[0]) + 18, { size: 15, color: K.hi, align: 'left' });
        F.facts(ctx, 700, 90, 230, [['ρ̄ ≤ 0.2', 'the coin'], ['ρ̄ = 0.5', '3.941'], ['ρ̄ = 1.5', '6.463'], ['ρ̄ ≥ 1.8', 'the target']], { size: 14.5, lh: 30, valueFont: 'sans' });
      });
      fade(ctx, W(p, 5), () => {
        Z.draw(ctx); seg(ctx, Z.X(0), Z.Y(V.one[0]), Z.X(40), Z.Y(V.one[0]), K.hi, { dash: [6, 5] });
        [['0.0', C.GREY_C, 71, '0'], ['0.5', C.GREY_A, 48, '0.5'], ['1.0', C.WHITE, 30, '1']].forEach(([key, c]) => F.polyline(ctx, Z, V.curves[key].map((v, i) => [i, v]), c));
        tx(ctx, 'fixed point 5.618 for ρ̄ = 1', Z.X(0.5), Z.Y(V.one[0]) - 14, { size: 15, color: K.hi, align: 'left' });
        tx(ctx, 'c̄ = 1', Z.X(6) - 8, Z.Y(V.curves['1.0'][6]) - 12, { size: 15, color: C.WHITE, align: 'right' }); tx(ctx, 'c̄ = 0', Z.X(14) + 8, Z.Y(V.curves['0.0'][14]) + 20, { size: 15, color: C.GREY_B, align: 'left' });
        tx(ctx, 'sweeps to 1 % error', 700, 110, { size: 15, align: 'left' });
        F.legend(ctx, 700, 146, [{ label: 'c̄ = 1:  30', color: C.WHITE }, { label: 'c̄ = 0.5:  48', color: C.GREY_A }, { label: 'c̄ = 0:  71', color: C.GREY_C }], { vertical: true, size: 15, rowH: 30 });
      });
    }, { st: 0 });
    s.step('The same target policy as in the last two scenes, green bars, and the coin that made the data, pink line. The ratio of the two reaches 1.8. Products of such ratios are what made the variance explode.');
    s.step('**V-trace caps the ratio** in front of each TD error, here at ρ̄ = 1. The dashed outlines show what was cut off. In expectation the data now look like the yellow bars.', t => go(t, L, 1));
    s.step('Normalise the yellow bars and they are a policy. V-trace converges to the value function of this policy. The cap has changed the question, and more data will not change it back.', t => go(t, L, 2));
    s.step('So the bias can be computed exactly. The target policy is worth 6.795 in s_{1}, the coin 1.871, and V-trace with ρ̄ = 1 answers 5.618.', t => go(t, L, 3));
    s.step('**Move the cap.** Up to ρ̄ = 0.2 every action is capped and V-trace evaluates the coin. From ρ̄ = 1.8 on nothing is capped and it evaluates the target. In between, the bias shrinks steadily.', t => go(t, L, 4));
    s.step('**The second cap** c̄ limits how far a TD error travels back. It does not move the fixed point, it changes the speed: 71, 48 or 30 expected sweeps for c̄ = 0, 0.5 and 1.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: the off-policy actor
  (function actor() {
    const s = new Scene('#s-actor', { height: 450 });
    const Q = D.actor, bx = D.world.best;
    const A = F.axes({ x: 100, y: 50, w: 580, h: 300, xr: [0.5, 1], yr: [0, 3.5], xt: [0.5, 0.6, 0.7, 0.8, 0.9, 1], yt: [0, 1, 2, 3], xlab: 'x of the learned policy (the data always come from x = 0.5)', ylab: 'true J', ylabDx: 34 });
    const mark = (ctx, x, J, c, label, dx, dy, al) => { dot(ctx, A.X(x), A.Y(J), c, 6.5); tx(ctx, label, A.X(x) + dx, A.Y(J) + dy, { size: 15, color: c, align: al }); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), dim = j => (k === j ? 1 : 0.45);
      A.draw(ctx); F.polyline(ctx, A, pts(D.world.x, D.world.J).filter(q => q[0] >= 0.5), K.rew, { width: 3 });
      dot(ctx, A.X(0.5), A.Y(COIN.V[0]), K.off, 7); tx(ctx, 'coin 1.871', A.X(0.5) + 12, A.Y(COIN.V[0]) + 16, { size: 15, color: K.off, align: 'left' });
      mark(ctx, bx[0], bx[1], C.WHITE, 'best 2.959', 0, -18, 'center');
      fade(ctx, G(p, 1) * dim(1), () => mark(ctx, Q.z[1], Q.Jz[1], K.val, '(3.116)', -14, 10, 'right'));
      fade(ctx, G(p, 2) * dim(2), () => { mark(ctx, Q.z[0], Q.Jz[0], K.hi, '(3.117)', -14, 12, 'right'); });
      fade(ctx, W(p, 2), () => seg(ctx, A.X(0.5), A.Y(COIN.V[0]), A.X(Q.z[0]), A.Y(COIN.V[0]), K.hi, { dash: [5, 5], width: 1.6 }));
      fade(ctx, G(p, 3) * dim(3), () => mark(ctx, Q.printed[0], Q.printed[4], K.bad, 'plain critic', -14, -12, 'right'));
      fade(ctx, W(p, 4), () => mark(ctx, Q.weighted[0], Q.weighted[4], K.pol, 'weighted critic', -14, 36, 'right'));
      const f = { 0: ['the data', [['policy', 'coin'], ['p(s_{1}), p(s_{2})', '0.457, 0.374'], ['refreshed', 'never']]], 1: ['maximum of (3.116)', [['x', '0.950'], ['J', '2.218', K.rew]]], 2: ['zero of (3.117)', [['x', '0.964'], ['J', '1.871', K.rew], ['J of the coin', '1.871', K.rew]]],
        3: ['24 seeds, plain critic', [['x', '0.999'], ['critic V(s_{1})', '1.878 ± 0.017'], ['J', '0.088', K.bad]]], 4: ['24 seeds, weighted critic', [['x', '0.966'], ['critic V(s_{1})', '1.836 ± 0.036'], ['J', '1.827 ± 0.022', K.rew]]] }[k];
      fade(ctx, W(p, k), () => F.facts(ctx, 706, 90, 240, f[1], { title: f[0], size: 14.5, lh: 30 }));
    }, { st: 0 });
    s.step('An actor with the one shared parameter learns from a replay buffer that only the coin has filled. The gold curve is what we care about, the value of the start under the learned policy.');
    s.step('**The objective (3.116)** averages the value over the states that the coin visited, not over the start. Its best policy has x = 0.950. The price of the changed goal is 0.74 in J.', t => go(t, L, 1));
    s.step('**The approximation (3.117)** leaves out how the action values change with the policy. Its gradient vanishes at x = 0.964. There J is exactly the J of the coin, and the lemma of Scene 2 explains why.', t => go(t, L, 2));
    s.step('**Algorithm 10 as printed** trains the critic without importance weights. On these data the critic learns the values of the coin, whatever the actor does. The actor sees a constant slope, runs to x = 1, and loses almost everything.', t => go(t, L, 3));
    s.step('Multiply the critic’s TD error by ρ_{t} as well. Now the critic follows the current policy, and the actor settles near the zero of (3.117), as the theory says.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 12: the cross-entropy method
  (function shop() {
    const s = new Scene('#s-cem', { height: 480 });
    const Q = D.shop, n = Q.G.length, c = 26, X0 = 90, Y0 = 36, rounds = [null, 0, 1, 7], CX = h => X0 + (h + 0.5) * c, CY = l => Y0 + (l + 0.5) * c;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      Q.G.forEach((row, l) => row.forEach((v, h) => { ctx.save(); ctx.globalAlpha *= 0.05 + 0.6 * clamp(v / Q.bestv) ** 3; ctx.fillStyle = K.rew; ctx.fillRect(X0 + h * c + 1, Y0 + l * c + 1, c - 2, c - 2); ctx.restore(); }));
      for (let i = 0; i < n; i += 2) { mono(ctx, String(i), CX(i), Y0 + n * c + 14, { size: 13, color: C.GREY_C }); mono(ctx, String(i), X0 - 14, CY(i), { size: 13, color: C.GREY_C }); }
      tx(ctx, 'order up to', X0 + n * c / 2, Y0 + n * c + 34, { size: 14.5 });
      ctx.save(); ctx.translate(X0 - 44, Y0 + n * c / 2); ctx.rotate(-Math.PI / 2); tx(ctx, 'when stock is at most', 0, 0, { size: 14.5 }); ctx.restore();
      if (k > 0) fade(ctx, W(p, k), () => {
        const r = Q.rounds[rounds[k]], seen = {};
        r.pts.forEach(([l, h], i) => { const key = l + ',' + h, m = (seen[key] = (seen[key] || 0) + 1) - 1, on = r.top.includes(i), dx = [0, 6, -6, 0, 6, -6, 0][m % 7], dy = [0, 4, 4, -7, -5, -5, 8][m % 7]; dot(ctx, CX(h) + dx, CY(l) + dy, on ? K.hi : K.pol, on ? 5.5 : 4); });
      });
      ctx.save(); ctx.strokeStyle = C.WHITE; ctx.lineWidth = 2.6; ctx.strokeRect(X0 + Q.best[1] * c, Y0 + Q.best[0] * c, c, c); ctx.restore();
      const f = [['best program', [['when stock ≤', '1'], ['order up to', '10'], ['profit per day', '1.956', K.rew]]], ['round 1', [['sampler mean', '7.0, 7.0'], ['spread', '4.0, 4.0']]], ['round 2', [['sampler mean', '3.3, 8.2'], ['spread', '3.3, 2.6']]], ['round 8', [['sampler mean', '−0.2, 10.2'], ['answer', '0, 10'], ['profit per day', '1.939', K.rew]]]][k];
      fade(ctx, W(p, k), () => F.facts(ctx, 560, 60, 340, f[1], { title: f[0], size: 15, lh: 32 }));
      const it = [{ label: 'brighter: more profit (exact)', color: K.rew, swatch: true }, { label: 'white frame: the best of all 225 programs', color: C.WHITE, swatch: true }];
      if (k > 0) it.push({ label: 'a sampled program', color: K.pol, swatch: true }, { label: 'one of the best five of its round', color: K.hi, swatch: true });
      F.legend(ctx, 566, 250, it, { vertical: true, size: 14.5, rowH: 30 });
    }, { st: 0 });
    s.step('A small shop decides each day how much to order. The policy is a program with two whole numbers: when stock is at most this, order up to that. Its profit has no slope anywhere, only jumps from square to square.');
    s.step('**Sample.** Draw 20 programs from a broad normal distribution around (7, 7), rounded to whole numbers. Simulate 200 days with each. Keep the best five.', t => go(t, L, 1));
    s.step('**Refit.** The mean and spread of those five define the next distribution. The second round still tries some poor programs further down, and all five that it keeps lie in the top three rows.', t => go(t, L, 2));
    s.step('After eight rounds, 160 simulated runs in all, the mean rounds to 0 and 10. That earns 1.939 a day where the best program earns 1.956. No derivative was used at any point.', t => go(t, L, 3));
    s.done();
  })();
})();
