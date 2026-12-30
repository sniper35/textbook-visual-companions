/* Rigollet, High-Dimensional Statistics (2015), Chapter 5 (minimax lower bounds): scenes.
 * Data: window.CH05 (assets/ch05-data.js, written by checks/ch05_minimax.py). Drawing helpers: assets/fig.js (HdsFig). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = HdsFig, K = F.K, D = window.CH05;
  const { seg, dot, tx, fade, layer, axes, polyline, fn, band, scatter, hist, legend, facts, vec, panel, W, G, R, Bt, fx, sciC, sciH, lerp, clamp } = F;
  const go = (t, L, k, dur = 0.9) => t.to(L, { st: k }, { dur });
  const pct = (v, d = 1) => `${fx(100 * v, d)}%`;
  // chi-square survival for even degrees of freedom k: e^{-x/2} sum_{j < k/2} (x/2)^j / j!
  const chi2sf = (x, k) => { let s = 0, term = 1; for (let j = 0; j < k / 2; j++) { if (j) term *= (x / 2) / j; s += term; } return Math.exp(-x / 2) * s; };
  const circle = (ctx, x, y, rad, color, o = {}) => {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, rad, 0, 2 * Math.PI);
    if (o.fill) { ctx.globalAlpha *= o.alpha ?? 0.15; ctx.fillStyle = o.fill; ctx.fill(); ctx.globalAlpha /= o.alpha ?? 0.15; }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
  };

  // Two contents of one place: the old one is gone before the new one comes in, at the change to step k.
  const gone = (p, k) => clamp(1 - 2 * (p.st - k + 1)), come = (p, k) => clamp(2 * (p.st - k + 1) - 1);
  // facts() and legend() whose rows carry their own opacity as a last entry, so that a new row fades in.
  const factsIn = (ctx, x, y, w, items, o) => {
    facts(ctx, x, y, w, [], o);
    const lh = o.lh ?? 23, top = o.title ? 34 : 14;
    items.forEach(([lab, val, col, a], i) => fade(ctx, a ?? 1, () => {
      const yy = y + top + i * lh + lh / 2 - 4;
      tx(ctx, lab, x + 12, yy, { size: 14, color: C.GREY_B, align: 'left' });
      tx(ctx, val, x + w - 12, yy, { size: 14, color: col, align: 'right' });
    }));
  };
  const legendIn = (ctx, x, y, items, o) => items.forEach((it, i) => fade(ctx, it[4] ?? 1, () => legend(ctx, x, y + i * o.lh, [it], o)));
  const lab = (ctx, str, x, y, o) => {   // text on a black backing, for a label that a curve would cross
    const w = F.tw(ctx, str, o) + 8, h = (o.size ?? 14) + 6, a = o.align || 'center';
    ctx.save(); ctx.fillStyle = '#000'; ctx.fillRect(a === 'left' ? x - 4 : a === 'right' ? x - w + 4 : x - w / 2, y - h / 2, w, h); ctx.restore();
    tx(ctx, str, x, y, o);
  };

  // ================================================================== Scene 1: risk functions and the worst case
  function sceneRisk() {
    const s = new Scene('#s-risk');
    const Rk = D.risk, s2n = Rk.s2n, cs = Rk.cstar, rad = Rk.rad;
    const P = axes({ x: 90, y: 50, w: 500, h: 370, xr: [-0.6, 0.6], yr: [0, 0.1], xt: [-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6], yt: [0, 0.02, 0.04, 0.06, 0.08, 0.1], xlab: 'true parameter θ*', ylab: 'risk 𝔼(θ̂ − θ*)^{2}', fx: v => fx(v, 1), fy: v => fx(v, 2), ylabDx: 52 });
    const ests = [
      { k: 'Y', f: () => s2n, dash: [] },
      { k: 'half', f: th => 0.25 * s2n + 0.25 * th * th, dash: [8, 5] },
      { k: 'zero', f: th => th * th, dash: [2, 4] },
    ];
    const rC = th => cs * cs * s2n + (1 - cs) * (1 - cs) * th * th;
    const L = layer(s, (ctx, p) => {
      fade(ctx, G(p, 4), () => band(ctx, P, () => 0, () => 0.1, K.setFill, { a: -rad, b: rad, alpha: 0.6 }));
      P.draw(ctx);
      ests.forEach((e, i) => fade(ctx, G(p, i), () => {
        fn(ctx, P, e.f, K.err, { width: 2.6, dash: e.dash, u: R(p, i - 1, i) });
        Rk.rows.filter(r => r.est === e.k && r.mc <= 0.1).forEach(r => dot(ctx, P.X(r.theta), P.Y(r.mc), K.focus, 4.2));
      }));
      fade(ctx, G(p, 3), () => {
        seg(ctx, P.X(-0.6), P.Y(s2n), P.X(0.6), P.Y(s2n), K.bound, { width: 2, dash: [5, 5] });
        tx(ctx, 'σ^{2}/n', P.X(-0.59), P.Y(s2n) + 15, { size: 14, color: K.bound, align: 'left' });
      });
      fade(ctx, G(p, 4), () => {
        fn(ctx, P, rC, K.err, { width: 2.6, dash: [10, 3, 2, 3], u: R(p, 3, 4) });
        tx(ctx, 'Θ = [−0.1, 0.1]', P.X(0), P.y + 14, { size: 14, color: C.GREY_A });
      });
      const sup = Rk.sups, nR = 'worst-case risk over Θ = ℝ', nI = 'worst-case risk over Θ = [−0.1, 0.1]', g3 = G(p, 3);
      const s0 = ['σ^{2}/n', fx(s2n, 2), K.size];
      fade(ctx, gone(p, 4), () => factsIn(ctx, 640, 60, 290, [s0, ['θ̂ = Y', fx(s2n, 4), K.err, g3], ['θ̂ = Y/2', '∞', K.err, g3], ['θ̂ = 0', '∞', K.err, g3]], { title: nR, h: 172 }));
      fade(ctx, come(p, 4), () => factsIn(ctx, 640, 60, 290, [s0, ['θ̂ = Y', fx(sup.Y, 4), K.err], ['θ̂ = Y/2', fx(sup.half, 4), K.err], ['θ̂ = 0', fx(sup.zero, 4), K.err], [`θ̂ = ${fx(cs, 1)}Y`, fx(sup.cstar, 4), K.err]], { title: nI, h: 172 }));
      legendIn(ctx, 650, 262, [['Monte Carlo, 200,000 draws', K.focus, 'dot'], ['risk of θ̂ = Y', K.err, [], K.est], ['risk of θ̂ = Y/2', K.err, [8, 5], K.est, G(p, 1)],
        ['risk of θ̂ = 0', K.err, [2, 4], K.est, G(p, 2)], ['σ^{2}/n, the worst case of Y over ℝ', K.bound, [5, 5], C.GREY_A, g3], [`risk of θ̂ = ${fx(cs, 1)}Y`, K.err, [10, 3, 2, 3], K.est, G(p, 4)]], { lh: 26, w: 36 });
    }, { st: 0 });
    const row = (e, th) => Rk.rows.find(r => r.est === e && Math.abs(r.theta - th) < 1e-9);
    s.step(`One coordinate of the Gaussian sequence model: <span class="c-e"><i>Y</i></span> = <span class="c-t">θ*</span> + ε with ε ∼ N(0, σ²/<i>n</i>) and σ²/<i>n</i> = ${fx(s2n, 2)}. The estimator <span class="c-q">θ̂ = <i>Y</i></span> has the same <span class="c-bad">risk</span> σ²/<i>n</i> at every θ*; the <span class="c-a">dots</span> are Monte Carlo checks (${fx(row('Y', 0.4).mc, 4)} at θ* = 0.4).`, t => { t.mark(); });
    s.step(`Shrinking by half, <span class="c-q">θ̂ = <i>Y</i>/2</span>, has risk σ²/(4<i>n</i>) + θ*²/4: four times smaller at 0, larger once |θ*| exceeds ${fx(Math.sqrt(3 * s2n), 3)}.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`The constant <span class="c-q">θ̂ = 0</span> is perfect at θ* = 0 and its risk θ*² grows without limit (the curve leaves the frame at |θ*| = 0.32). None of the three is best at every θ*, and no estimator can be: to match θ̂ = 0 at θ* = 0 it would have to be that constant, so the risk curves have to be compared by one number.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Definition 5.1 uses the worst case over Θ. Over Θ = ℝ only <span class="c-q"><i>Y</i></span>, of these three, has a finite worst case, <span class="c-r">σ²/<i>n</i></span>; the other two are unbounded. The minimax risk inf<sub>θ̂</sub> sup<sub>θ*</sub> asks for the estimator whose worst case is lowest.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`The answer depends on Θ. On the grey interval Θ = [−${fx(rad, 1)}, ${fx(rad, 1)}] the worst cases are ${fx(Rk.sups.Y, 4)}, ${fx(Rk.sups.half, 4)} and ${fx(Rk.sups.zero, 4)}, and the best linear rule <span class="c-q">θ̂ = ${fx(cs, 1)}<i>Y</i></span> gets ${fx(Rk.sups.cstar, 4)}, five times below σ²/<i>n</i>. A lower bound over ℝ therefore says nothing about this smaller Θ, which needs its own.`, t => { go(t, L, 4, 1.2); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 2: Markov, expectation from probability
  function sceneMarkov() {
    const s = new Scene('#s-markov');
    const Mk = D.markov, dd = Mk.d;
    const pdf = w => { const x = dd * w; return dd * Math.pow(x, dd / 2 - 1) * Math.exp(-x / 2) / (Math.pow(2, dd / 2) * 24); };
    const P = axes({ x: 80, y: 60, w: 430, h: 330, xr: [0, 3], yr: [0, 1.2], xt: [0, 0.5, 1, 1.5, 2, 2.5, 3], yt: [0, 0.4, 0.8, 1.2], xlab: 'W = |θ̂ − θ*|^{2} / φ  for θ̂ = Y, d = 10', ylab: 'density', fx: v => fx(v, 1), fy: v => fx(v, 1) });
    const Q = axes({ x: 640, y: 60, w: 280, h: 330, xr: [0, 3], yr: [0, 1.1], xt: [0, 1, 2, 3], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'level A', ylab: 'A · ℙ(W > A)', fx: v => fx(v, 0), fy: v => fx(v, 2), ylabDx: 50 });
    const A0 = 0.5, tA = Mk.tail[1];
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      fade(ctx, G(p, 2), () => band(ctx, P, () => 0, x => pdf(x), K.dial, { a: A0, b: 3, alpha: 0.28 }));
      hist(ctx, P, Mk.edges, Mk.dens, K.err, { alpha: 0.55 });
      fn(ctx, P, pdf, K.noise, { width: 2.4, a: 0.001 });
      fade(ctx, G(p, 1), () => {
        seg(ctx, P.X(1), P.y + 10, P.X(1), P.y + P.h, K.focus, { width: 2.6 });
        tx(ctx, `mean of the draws ${fx(Mk.mean, 4)}`, P.X(1) + 8, P.y + 18, { size: 14.5, color: K.focus, align: 'left' });
      });
      fade(ctx, G(p, 2), () => {
        seg(ctx, P.X(A0), P.y + 40, P.X(A0), P.y + P.h, K.dial, { width: 2.4, dash: [6, 4] });
        tx(ctx, 'A = 0.5', P.X(A0) - 6, P.y + 48, { size: 14.5, color: K.dial, align: 'right' });
        tx(ctx, `ℙ(W > A) = ${fx(tA, 4)}`, P.X(2.25), P.Y(0.62), { size: 14.5, color: K.dial });
        tx(ctx, `𝔼W ≥ A ℙ(W > A) = ${fx(A0 * tA, 4)}`, P.X(2.2), P.Y(0.5), { size: 14.5, color: C.WHITE });
      });
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        seg(ctx, Q.X(0), Q.Y(1), Q.X(3), Q.Y(1), K.focus, { width: 2, dash: [5, 4] });
        tx(ctx, '𝔼W = 1', Q.X(3) - 4, Q.Y(1) - 12, { size: 14, color: K.focus, align: 'right' });
        fn(ctx, Q, a => a * chi2sf(dd * a, dd), K.dial, { width: 2.6, a: 0.001, u: R(p, 2, 3) });
        dot(ctx, Q.X(A0), Q.Y(A0 * tA), K.dial, 5);
        dot(ctx, Q.X(Mk.Abest), Q.Y(Mk.best), K.focus, 5);
        tx(ctx, `max ${fx(Mk.best, 3)} at A = ${fx(Mk.Abest, 2)}`, Q.X(Mk.Abest) + 10, Q.Y(Mk.best) - 14, { size: 13.5, color: K.focus, align: 'left' });
      });
      legend(ctx, 92, 470, [['histogram of 200,000 draws', K.err, 'box'], ['χ^{2}_{10}/10 density', K.noise]], { lh: 24 });
    }, { st: 0 });
    s.step(`For θ̂ = <i>Y</i> in dimension <i>d</i> = 10, the scaled loss <i>W</i> = |θ̂ − θ*|²<sub>2</sub>/φ with φ = σ²<i>d</i>/<i>n</i> has the law χ²<sub>10</sub>/10. The <span class="c-bad">histogram</span> is 200,000 seeded draws, on the exact <span class="c-pi">density</span>.`, t => { t.mark(); });
    s.step(`Definition 5.1 bounds the <span class="c-a">mean</span> from below: here 𝔼<i>W</i> = 1, and the draws average ${fx(Mk.mean, 4)} ± ${fx(Mk.se, 4)} (standard error).`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Definition 5.2 bounds a probability instead. Markov's inequality (5.5) links them: 𝔼<i>W</i> ≥ <span class="c-u"><i>A</i></span>ℙ(<i>W</i> &gt; <span class="c-u"><i>A</i></span>). At <span class="c-u"><i>A</i></span> = 0.5 the shaded tail has mass ${fx(tA, 4)}, so a lower bound on that probability already gives 𝔼<i>W</i> ≥ ${fx(A0 * tA, 4)}.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Every level <span class="c-u"><i>A</i></span> gives such a bound, and none exceeds the mean: the best is ${fx(Mk.best, 3)} at <i>A</i> = ${fx(Mk.Abest, 2)}. So proving inf<sub>θ̂</sub> sup<sub>θ</sub> ℙ(|θ̂ − θ|² &gt; φ) ≥ <i>C</i>′ is enough for both definitions, and the rest of the chapter proves only that.`, t => { go(t, L, 3, 1.2); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 3: reduction to a testing problem
  function sceneReduce() {
    const s = new Scene('#s-reduce');
    const Rd = D.reduce, H = Rd.H, rp = Rd.rphi;
    const cx = 290, cy = 275, sc = 50;
    const X = v => cx + v * sc, Y = v => cy - v * sc;
    const ex = Rd.pts[Rd.ex], ek = Rd.exk;
    const wrongC = Rd.rows[0].wrong, farC = Rd.rows[0].far;
    const outer = Rd.rows.slice(1).map(r => r.wrong);
    const L = layer(s, (ctx, p) => {
      ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.strokeRect(X(-5.2), Y(5.2), 10.4 * sc, 10.4 * sc); ctx.restore();
      H.forEach((h, j) => circle(ctx, X(h[0]), Y(h[1]), rp * sc, j === 0 ? K.focus : K.setLine, { fill: K.setFill, alpha: 0.35, width: j === 0 ? 2 : 1.3 }));
      fade(ctx, G(p, 2), () => {
        ctx.save(); ctx.strokeStyle = K.focus; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]); ctx.beginPath();
        for (let i = 0; i <= 6; i++) { const a = Math.PI / 6 + i * Math.PI / 3, rr = rp / Math.cos(Math.PI / 6); const px = X(rr * Math.cos(a)), py = Y(rr * Math.sin(a)); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
        ctx.stroke(); ctx.restore();
      });
      fade(ctx, G(p, 1), () => Rd.pts.forEach((q, i) => {
        const red = Rd.psi[i] !== 0 ? G(p, 2) : 0;
        fade(ctx, 1 - red, () => dot(ctx, X(q[0]), Y(q[1]), K.est, 2.6));
        fade(ctx, red, () => dot(ctx, X(q[0]), Y(q[1]), K.err, 2.6));
      }));
      H.forEach((h, j) => { dot(ctx, X(h[0]), Y(h[1]), K.size, 6); tx(ctx, `θ_{${j + 1}}`, X(h[0]) + 10, Y(h[1]) - 12, { size: 14, color: K.size, align: 'left', font: 'math' }); });
      fade(ctx, G(p, 0), () => {
        seg(ctx, X(0), Y(0), X(rp), Y(0), K.bound, { width: 2.4 });
        tx(ctx, '√φ', X(rp / 2), Y(0) + 16, { size: 14, color: K.bound });
      });
      fade(ctx, W(p, 3) + G(p, 4) * 0.35, () => {
        const hk = H[ek];
        seg(ctx, X(0), Y(0), X(hk[0]), Y(hk[1]), K.size, { width: 2.4, dash: [6, 4] });
        seg(ctx, X(ex[0]), Y(ex[1]), X(0), Y(0), K.err, { width: 2.6 });
        seg(ctx, X(ex[0]), Y(ex[1]), X(hk[0]), Y(hk[1]), K.est, { width: 2.6 });
        dot(ctx, X(ex[0]), Y(ex[1]), K.focus, 6);
        tx(ctx, 'θ̂', X(ex[0]) - 12, Y(ex[1]) + 4, { size: 16, color: K.focus, align: 'right' });
      });
      // right column
      const items = [['hypotheses M', '7', K.size], ['|θ_{j} − θ_{k}|_{2} ≥ 2√φ', `2√φ = ${fx(2 * rp, 1)}`, K.size], ['noise per coordinate', 'N(0, 1)', K.noise]];
      const g4 = G(p, 4);
      items.push(['draws of θ_{1} with ψ ≠ 1', pct(wrongC), K.err, g4], ['draws of θ_{1} with |θ̂ − θ_{1}|^{2} ≥ φ', pct(farC), K.err, g4], ['ψ ≠ j, each of the outer six', `${pct(Math.min(...outer))} to ${pct(Math.max(...outer))}`, K.err, g4]);
      factsIn(ctx, 600, 50, 330, items, { title: 'Section 5.2 on seven points', h: 200 });
      fade(ctx, W(p, 3), () => {
        tx(ctx, `|θ̂ − θ_{1}| = ${fx(Rd.exd[0], 2)}`, 612, 300, { size: 15, color: K.err, align: 'left' });
        tx(ctx, `|θ̂ − θ_{${ek + 1}}| = ${fx(Rd.exd[1], 2)}`, 612, 326, { size: 15, color: K.est, align: 'left' });
        tx(ctx, `|θ_{1} − θ_{${ek + 1}}| = ${fx(2 * rp, 2)}`, 612, 352, { size: 15, color: K.size, align: 'left' });
        tx(ctx, `so |θ̂ − θ_{1}| ≥ ${fx(2 * rp, 1)}/2 = √φ`, 612, 388, { size: 15, color: C.WHITE, align: 'left' });
      });
      legendIn(ctx, 612, 440, [['ball of radius √φ', K.setLine], ['θ̂ = Y when the truth is θ_{1}', K.est, 'dot', C.GREY_A, G(p, 1)], ['the minimum distance test errs', K.err, 'dot', C.GREY_A, G(p, 2)]], { lh: 24 });
    }, { st: 0 });
    s.step(`Step 1 of the reduction picks <span class="c-n">hypotheses</span> θ<sub>1</sub>, …, θ<sub><i>M</i></sub> in Θ at pairwise distance at least 2√φ, constraint (5.7). Here seven points in the plane, ${fx(2 * rp, 1)} apart with √φ = ${fx(rp, 1)}, so the balls of radius √φ touch but do not overlap: a packing.`, t => { t.mark(); });
    s.step(`Let the truth be θ<sub>1</sub> and take any estimator; here <span class="c-q">θ̂ = <i>Y</i></span>, shown for 300 seeded draws with unit noise in each coordinate.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Step 2 turns θ̂ into a test: ψ(θ̂) is the index of the nearest hypothesis. The test is wrong exactly when θ̂ leaves the <span class="c-a">dashed cell</span> of θ<sub>1</sub>; those draws are <span class="c-bad">red</span>. Every red draw lies outside the ball of radius √φ.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Why: if θ̂ is closer to θ<sub>${ek + 1}</sub> than to θ<sub>1</sub>, the triangle inequality gives |θ̂ − θ<sub>1</sub>| ≥ |θ<sub>1</sub> − θ<sub>${ek + 1}</sub>| − |θ̂ − θ<sub>${ek + 1}</sub>| ≥ |θ<sub>1</sub> − θ<sub>${ek + 1}</sub>| − |θ̂ − θ<sub>1</sub>|, so |θ̂ − θ<sub>1</sub>| ≥ ½|θ<sub>1</sub> − θ<sub>${ek + 1}</sub>| ≥ √φ. In this <span class="c-a">draw</span> the three sides are ${fx(Rd.exd[0], 2)}, ${fx(Rd.exd[1], 2)} and ${fx(2 * rp, 2)}.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`So {ψ ≠ <i>j</i>} ⊂ {|θ̂ − θ<sub><i>j</i></sub>|² ≥ φ}, and it held in all 280,000 checked draws. Of the 40,000 with truth θ<sub>1</sub>, the test errs in ${pct(wrongC)} and the squared loss reaches φ in ${pct(farC)}. So if every test errs with probability at least <i>C</i>′ under some θ<sub><i>j</i></sub>, then every estimator has, under some θ<sub><i>j</i></sub>, a loss of at least φ with probability at least <i>C</i>′.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 4: Neyman-Pearson
  function sceneNP() {
    const s = new Scene('#s-np');
    const N = D.np, mu = N.mu;
    const p0 = x => F.phi(x), p1 = x => F.phi(x - mu);
    const P = axes({ x: 70, y: 60, w: 520, h: 320, xr: [-3, 4.5], yr: [0, 0.45], xt: [-3, -2, -1, 0, 1, 2, 3, 4], yt: [0, 0.1, 0.2, 0.3, 0.4], xlab: 'observation Z', ylab: 'density', fx: v => fx(v, 0), fy: v => fx(v, 1) });
    const Q = axes({ x: 680, y: 60, w: 250, h: 320, xr: [-1.5, 3], yr: [0.4, 1], xt: [-1, 0, 1, 2, 3], yt: [0.4, 0.6, 0.8, 1], xlab: 'threshold t', ylab: 'type I + type II', fx: v => fx(v, 0), fy: v => fx(v, 1), ylabDx: 48 });
    const errT = t => 1 - F.Phi(t) + F.Phi(t - mu);
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      const t = p.t;
      fade(ctx, G(p, 1), () => {
        band(ctx, P, () => 0, x => (x >= t ? p0(x) : 0), K.err, { alpha: 0.45, n: 400 });
        band(ctx, P, () => 0, x => (x < t ? p1(x) : 0), K.err, { alpha: 0.45, n: 400 });
        seg(ctx, P.X(t), P.y + 4, P.X(t), P.y + P.h, K.dial, { width: 2.4, dash: [6, 4] });
        tx(ctx, `ψ = 1 when Z ≥ ${fx(t, 2)}`, P.X(t) + 8, P.y + 6, { size: 14, color: K.dial, align: 'left' });
        tx(ctx, `errors: ${fx(errT(t), 4)}`, P.X(t), P.y + P.h + 56, { size: 15, color: K.err });
      });
      fade(ctx, Bt(p, 2, 2) + G(p, 4), () => {
        ctx.save(); ctx.strokeStyle = K.focus; ctx.lineWidth = 2.4; ctx.beginPath();
        for (let i = 0; i <= 300; i++) { const x = -3 + 7.5 * i / 300; const y = Math.min(p0(x), p1(x)); i ? ctx.lineTo(P.X(x), P.Y(y)) : ctx.moveTo(P.X(x), P.Y(y)); }
        ctx.stroke(); ctx.restore();
        tx(ctx, `∫ min(p_{0}, p_{1}) = ${fx(N.errLR, 4)}`, P.X(-1.8), P.Y(0.385), { size: 15, color: K.focus });
      });
      fn(ctx, P, p0, K.truth, { width: 2.8 });
      fn(ctx, P, p1, K.size, { width: 2.8 });
      tx(ctx, 'p_{0}: N(0, 1)', P.X(-2.1), P.Y(0.2) - 30, { size: 15, color: K.truth });
      tx(ctx, `p_{1}: N(${fx(mu, 1)}, 1)`, P.X(3.6), P.Y(0.2) - 30, { size: 15, color: K.size });
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        fn(ctx, Q, errT, K.err, { width: 2.6 });
        dot(ctx, Q.X(mu / 2), Q.Y(N.errLR), K.focus, 5.5);
        dot(ctx, Q.X(t), Q.Y(errT(t)), K.dial, 5, { hollow: true, width: 2.2 });
        tx(ctx, `minimum ${fx(N.errLR, 4)} at t = μ/2`, Q.X(mu / 2), Q.y + 12, { size: 13.5, color: K.focus });
      });
      fade(ctx, G(p, 4), () => {
        facts(ctx, 660, 430, 270, [['1 − ∫ min(p_{0}, p_{1})', fx(N.tv, 4), K.err], ['= TV(ℙ_{0}, ℙ_{1})', '(iv) = (v)', C.GREY_B]], { h: 72 });
      });
    }, { st: 0, t: mu / 2 });
    const t14 = N.tests['1.40'];
    s.step(`Two simple hypotheses, <i>H</i><sub>0</sub>: <i>Z</i> ∼ <span class="c-t">ℙ<sub>0</sub> = N(0, 1)</span> against <i>H</i><sub>1</sub>: <i>Z</i> ∼ <span class="c-n">ℙ<sub>1</sub> = N(${fx(mu, 1)}, 1)</span>. A test ψ(<i>Z</i>) ∈ {0, 1} errs of type I when ψ = 1 under ℙ<sub>0</sub> and of type II when ψ = 0 under ℙ<sub>1</sub>.`, t => { t.mark(); });
    s.step(`The likelihood ratio test ψ* = 𝟙(<i>p</i><sub>1</sub> ≥ <i>p</i><sub>0</sub>) rejects to the right of the crossing, here <span class="c-u"><i>Z</i> ≥ μ/2 = ${fx(mu / 2, 2)}</span>. Its two errors are the <span class="c-bad">shaded tails</span>, total ${fx(N.errLR, 4)}.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Lemma 5.3: that total is the area under <span class="c-a">min(<i>p</i><sub>0</sub>, <i>p</i><sub>1</sub>)</span>, ${fx(N.errLR, 4)} by quadrature. On {<i>p</i><sub>1</sub> ≥ <i>p</i><sub>0</sub>} the type I integrand <i>p</i><sub>0</sub> is the smaller density, and on the rest the type II integrand <i>p</i><sub>1</sub> is.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`No test does better. Moving the cut to <span class="c-u"><i>t</i> = 1.4</span> gives ${fx(t14.pred, 4)} (Monte Carlo ${fx(t14.mc, 4)}); the curve on the right is the total error of every threshold test, lowest at μ/2. The lemma covers all tests, not only thresholds: the proof writes the error as 1 + ∫|<i>p</i><sub>0</sub> − <i>p</i><sub>1</sub>|(𝟙<sub><i>R</i>∖<i>R</i>*</sub> − 𝟙<sub><i>R</i>∩<i>R</i>*</sub>), minimal at <i>R</i> = <i>R</i>*.`, t => { t.to(L, { st: 3, t: 1.4 }, { dur: 1.4 }); t.then(); t.mark(); });
    s.step(`So the best achievable total error is 1 − TV(ℙ<sub>0</sub>, ℙ<sub>1</sub>), with <span class="c-bad">TV</span> = 1 − ∫min(<i>p</i><sub>0</sub>, <i>p</i><sub>1</sub>) = ${fx(N.tv, 4)} here. A lower bound for all tests therefore needs hypotheses close in total variation.`, t => { t.to(L, { st: 4, t: mu / 2 }, { dur: 1.2 }); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 5: Definition-Proposition 5.4 on eight points
  function sceneTV() {
    const s = new Scene('#s-tv');
    const T = D.tv, p0 = T.p0, p1 = T.p1, tv = T.tv;
    const mx = Math.max(...p0, ...p1);
    const P = axes({ x: 70, y: 60, w: 500, h: 320, xr: [0.5, 8.5], yr: [0, mx * 1.18], xt: [1, 2, 3, 4, 5, 6, 7, 8], yt: [0, 0.1, 0.2, 0.3, 0.4].filter(v => v <= mx * 1.18), xlab: 'point x of an eight-point space', ylab: 'probability', fx: v => String(v), fy: v => fx(v, 1) });
    const sorted = T.vals.slice().sort((a, b) => a - b);
    const Q = axes({ x: 660, y: 60, w: 270, h: 320, xr: [0, 256], yr: [-0.42, 0.42], xt: [0, 128, 256], yt: [-0.4, -0.2, 0, 0.2, 0.4], xlab: 'the 256 sets R, sorted', ylab: 'ℙ_{0}(R) − ℙ_{1}(R)', fx: v => String(v), fy: v => fx(v, 1), zero: true, ylabDx: 48 });
    const bw = 0.32;
    const rect = (ctx, x0, x1, y0, y1, col, a) => { ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = col; ctx.fillRect(P.X(x0), P.Y(y1), P.X(x1) - P.X(x0), P.Y(y0) - P.Y(y1)); ctx.restore(); };
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      p0.forEach((v, i) => {
        const x = i + 1, star = v > p1[i];
        fade(ctx, Bt(p, 1, 1), () => { if (star) rect(ctx, x - 0.45, x + 0.45, 0, mx * 1.12, K.focus, 0.16); });
        rect(ctx, x - bw - 0.02, x - 0.02, 0, v, K.truth, 0.8);
        rect(ctx, x + 0.02, x + bw + 0.02, 0, p1[i], K.size, 0.8);
        fade(ctx, Bt(p, 2, 2), () => {
          const lo = Math.min(v, p1[i]), hi = Math.max(v, p1[i]);
          rect(ctx, x - bw - 0.02, x + bw + 0.02, lo, hi, K.err, 0.75);
        });
        fade(ctx, Bt(p, 3, 3), () => rect(ctx, x - bw - 0.02, x + bw + 0.02, 0, Math.min(v, p1[i]), C.GREY_B, 0.55));
      });
      legend(ctx, 90, 470, [['ℙ_{0}', K.truth, 'box'], ['ℙ_{1}', K.size, 'box']], { lh: 24 });
      const lines = [
        [`(i)  sup over sets |ℙ_{0}(R) − ℙ_{1}(R)| = ${fx(T.e[0], 6)}`, 1],
        [`(iii)  ½ Σ |p_{0} − p_{1}| = ${fx(T.e[1], 6)}`, 2],
        [`(iv)  1 − Σ min(p_{0}, p_{1}) = ${fx(T.e[2], 6)}`, 3],
        [`(v)  1 − min over tests of the two errors = ${fx(T.e[3], 6)}`, 4],
      ];
      lines.forEach(([str, k], i) => {
        fade(ctx, G(p, k) - W(p, k), () => tx(ctx, str, 300, 440 + 22 * i, { size: 14.5, color: C.GREY_A, align: 'left' }));
        fade(ctx, W(p, k), () => tx(ctx, str, 300, 440 + 22 * i, { size: 14.5, color: K.focus, align: 'left' }));
      });
      fade(ctx, G(p, 4), () => {
        Q.draw(ctx);
        sorted.forEach((v, i) => dot(ctx, Q.X(i + 0.5), Q.Y(v), K.err, 1.9));
        seg(ctx, Q.X(0), Q.Y(tv), Q.X(256), Q.Y(tv), K.focus, { width: 1.6, dash: [5, 4] });
        seg(ctx, Q.X(0), Q.Y(-tv), Q.X(256), Q.Y(-tv), K.focus, { width: 1.6, dash: [5, 4] });
        tx(ctx, `± TV = ± ${fx(tv, 4)}`, Q.X(128), Q.Y(tv) - 12, { size: 13.5, color: K.focus });
      });
    }, { st: 0 });
    s.step(`Definition-Proposition 5.4 on a case small enough to check by hand: two laws <span class="c-t">ℙ<sub>0</sub></span> and <span class="c-n">ℙ<sub>1</sub></span> on eight points, drawn from a seeded Dirichlet. Here ν is counting measure and <i>p</i><sub>0</sub>, <i>p</i><sub>1</sub> are the bar heights.`, t => { t.mark(); });
    s.step(`(i), the same as (ii) here: the largest gap |ℙ<sub>0</sub>(<i>R</i>) − ℙ<sub>1</sub>(<i>R</i>)| over sets is attained on the <span class="c-a">points where <i>p</i><sub>0</sub> &gt; <i>p</i><sub>1</sub></span> (or their complement): ${fx(T.e[0], 6)}.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`(iii) Half the total of the <span class="c-bad">red gaps</span> |<i>p</i><sub>0</sub> − <i>p</i><sub>1</sub>| gives the same number, because the gaps where <i>p</i><sub>0</sub> wins and where <i>p</i><sub>1</sub> wins have equal totals (both laws sum to 1).`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`(iv) What the two laws share, the <span style="color:#BBBBBB">grey overlap</span> Σmin(<i>p</i><sub>0</sub>, <i>p</i><sub>1</sub>), is the rest: 1 − Σmin = ${fx(T.e[2], 6)}. By Lemma 5.3 the overlap is the best test's total error, which is (v).`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`The check enumerates all 256 sets <i>R</i>, each also a test ψ = 𝟙<sub><i>R</i></sub>. Their values of ℙ<sub>0</sub>(<i>R</i>) − ℙ<sub>1</sub>(<i>R</i>) run from −TV to TV and reach both ends; the four computed expressions agree to ${sciH(Math.max(...T.e) - Math.min(...T.e) || 1e-16, 0)}.`, t => { go(t, L, 4, 1.2); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 6: Kullback-Leibler, Example 5.7, Pinsker
  function sceneKL() {
    const s = new Scene('#s-kl');
    const Kd = D.kl, d5 = Kd.d5, B = Kd.ber;
    const P = axes({ x: 80, y: 50, w: 410, h: 340, xr: [0, 3], yr: [0, 1.6], xt: [0, 0.5, 1, 1.5, 2, 2.5, 3], yt: [0, 0.4, 0.8, 1.2, 1.6], xlab: 'mean gap g = |θ − θ′| / σ', ylab: 'divergence', fx: v => fx(v, 1), fy: v => fx(v, 1) });
    const Q = axes({ x: 610, y: 250, w: 310, h: 190, xr: [0, 1], yr: [0, 1.2], xt: [0, 0.3, 0.5, 1], yt: [0, 0.5, 1], xlab: 'b', ylab: 'KL', fx: v => fx(v, 1), fy: v => fx(v, 1), ylabDx: 36 });
    const contrib = d5.th.map((v, i) => (v - d5.thp[i]) ** 2 / (2 * d5.sd ** 2));
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      fn(ctx, P, g => g * g / 2, K.err, { width: 2.8 });
      Kd.rows.filter(r => r.exact <= 1.6).forEach(r => dot(ctx, P.X(r.g), P.Y(r.mc), K.focus, 4.5));
      tx(ctx, 'KL = g^{2}/2', P.X(1.62), P.Y(1.45), { size: 15, color: K.err, align: 'right' });
      fade(ctx, G(p, 2), () => {
        fn(ctx, P, g => 2 * F.Phi(g / 2) - 1, K.err, { width: 2.6, dash: [7, 5], u: R(p, 1, 2) });
        tx(ctx, 'TV = 2Φ(g/2) − 1', P.X(2.5), P.Y(0.58), { size: 14.5, color: K.err });
      });
      fade(ctx, G(p, 3), () => {
        fn(ctx, P, g => g / Math.SQRT2, K.bound, { width: 2.2, dash: [3, 4], u: R(p, 2, 3) });
        fn(ctx, P, g => g / 2, K.bound, { width: 2.4, u: R(p, 2, 3) });
        tx(ctx, '√KL (Lemma 5.8)', P.X(2.32), P.Y(1.58), { size: 14, color: K.bound, align: 'left' });
        tx(ctx, '√(KL/2)', P.X(2.1), P.Y(1.0) + 18, { size: 14, color: K.bound, align: 'left' });
      });
      // product rule panel
      fade(ctx, G(p, 1), () => {
        const x0 = 560, y0 = 70, wd = 360, tot = d5.exact, sc = wd / 0.85;
        tx(ctx, `d = 5, σ = ${fx(d5.sd, 1)}: one term per coordinate`, x0, y0, { size: 14.5, color: C.GREY_A, align: 'left' });
        let x = x0;
        contrib.forEach((c, i) => {
          ctx.save(); ctx.globalAlpha *= 0.45 + 0.1 * i; ctx.fillStyle = K.err; ctx.fillRect(x, y0 + 18, c * sc - 1.5, 28); ctx.restore();
          if (c * sc > 26) tx(ctx, `i=${i + 1}`, x + c * sc / 2, y0 + 32, { size: 12.5, color: C.WHITE });
          x += c * sc;
        });
        seg(ctx, x0 + d5.mc * sc, y0 + 12, x0 + d5.mc * sc, y0 + 52, K.focus, { width: 2.4 });
        tx(ctx, `Σ (θ_{i} − θ′_{i})^{2}/(2σ^{2}) = ${fx(tot, 4)}`, x0, y0 + 72, { size: 14.5, color: K.err, align: 'left' });
        tx(ctx, `Monte Carlo ${fx(d5.mc, 4)} ± ${fx(d5.se, 4)}`, x0, y0 + 96, { size: 14.5, color: K.focus, align: 'left' });
      });
      fade(ctx, G(p, 4), () => {
        Q.draw(ctx);
        const pts = (arr) => B.b.map((b, i) => [b, arr[i]]);
        polyline(ctx, Q, pts(B.fwd), K.err, { width: 2.4, u: R(p, 3, 4) });
        polyline(ctx, Q, pts(B.rev), K.err, { width: 2.2, dash: [6, 4], u: R(p, 3, 4) });
        tx(ctx, 'KL(Ber 0.3, Ber b)', Q.X(0.47), Q.Y(1.12), { size: 13, color: K.err });
        tx(ctx, 'dashed: KL(Ber b, Ber 0.3)', Q.X(0.47), Q.Y(0.94), { size: 13, color: K.err });
      });
      legend(ctx, 92, 470, [['exact', K.err], ['Monte Carlo mean of the log likelihood ratio', K.focus, 'dot']], { lh: 24 });
    }, { st: 0 });
    const r2 = Kd.rows.find(r => r.g === 1.5);
    s.step(`Definition 5.5: KL(ℙ, ℚ) = ∫log(dℙ/dℚ) dℙ. For N(θ, σ²) against N(θ′, σ²), Example 5.7 states the value <i>g</i>²/2 with <i>g</i> = |θ − θ′|/σ. Each <span class="c-a">dot</span> averages the log ratio over 200,000 draws from ℙ: ${fx(r2.mc, 4)} at <i>g</i> = 1.5 against 1.125. Larger gaps leave the frame.`, t => { t.mark(); });
    s.step(`Proposition 5.6: for product measures KL adds over coordinates. In <i>d</i> = 5 with σ = ${fx(d5.sd, 1)} the five terms sum to |θ − θ′|²<sub>2</sub>/(2σ²) = ${fx(d5.exact, 4)}, Example 5.7, and the Monte Carlo mean of the joint log ratio is ${fx(d5.mc, 4)} ± ${fx(d5.se, 4)}. In the GSM the noise variance is σ²/<i>n</i>, so there KL = <i>n</i>|θ − θ′|²/(2σ²).`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`The <span class="c-bad">total variation</span> of the same pair is 2Φ(<i>g</i>/2) − 1, the dashed curve. It never exceeds 1, while KL grows like <i>g</i>²; for small gaps TV grows linearly and KL quadratically.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Pinsker's inequality connects them. The notes prove the weaker <span class="c-r">TV ≤ √KL</span> (Lemma 5.8, dotted); the sharp form <span class="c-r">TV ≤ √(KL/2)</span> (Tsybakov's Lemma 2.5, cited by the notes) is the solid gold line. Both lie above TV at every positive gap; the check tests 601 gaps from 0 to 6.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`KL is not symmetric. For Bernoulli laws KL(Ber 0.3, Ber 0.05) = ${fx(Kd.berEx.a3b05, 4)} but KL(Ber 0.05, Ber 0.3) = ${fx(Kd.berEx.a05b3, 4)}. So the order of the arguments matters: in KL(ℙ, ℚ) the average is taken under ℙ.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 7: Theorem 5.9 (Le Cam's two points)
  function sceneLeCam() {
    const s = new Scene('#s-lecam');
    const Lc = D.lecam, rows = Lc.rows, mc = Lc.mc;
    const P = axes({ x: 80, y: 50, w: 480, h: 340, xr: [0, 0.5], yr: [0, 1], xt: [0, 0.1, 0.2, 0.3, 0.4, 0.5], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'α, where |θ_{0} − θ_{1}|^{2} = 8α^{2}σ^{2}/n', ylab: 'probability', fx: v => fx(v, 1), fy: v => fx(v, 2) });
    // inset: the two hypotheses on a line, units of sigma / sqrt(n)
    const ix = 640, iy = 130, sdPx = 48;
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      fade(ctx, G(p, 0), () => fn(ctx, P, a => F.Phi(-Math.SQRT2 * a), K.err, { width: 2.8 }));
      fade(ctx, G(p, 1), () => fn(ctx, P, a => 0.5 - a, K.bound, { width: 2.6, a: 0, b: 0.5, u: R(p, 0, 1) }));
      fade(ctx, G(p, 2), () => fn(ctx, P, a => 2 * F.Phi(-Math.SQRT2 * a), K.err, { width: 2.4, dash: [7, 5] }));
      fade(ctx, G(p, 3), () => {
        fn(ctx, P, a => 2 * F.Phi(-Math.sqrt(2 * a)), K.err, { width: 2, dash: [2, 4] });
        seg(ctx, P.X(0), P.Y(0) - 2, P.X(0.5), P.Y(0) - 2, K.err, { width: 4 });
        tx(ctx, 'midpoint θ̂, printed threshold: 0', P.X(0.36), P.Y(0) - 16, { size: 13.5, color: K.err, align: 'right' });
      });
      const al = 0.2, dl = Math.sqrt(8) * al;
      // inset
      fade(ctx, 1, () => {
        seg(ctx, ix - 20, iy, ix + 280, iy, C.GREY_C, { width: 1.2 });
        const x0 = ix + 130 - dl * sdPx / 2, x1 = x0 + dl * sdPx;
        [[x0, K.truth, 'θ_{0}'], [x1, K.size, 'θ_{1}']].forEach(([x, col, lab]) => {
          ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
          for (let i = 0; i <= 80; i++) { const z = -3 + 6 * i / 80; const px = x + z * sdPx, py = iy - 70 * Math.exp(-z * z / 2); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
          ctx.stroke(); ctx.restore();
          dot(ctx, x, iy, col, 4.5); tx(ctx, lab, x + (col === K.truth ? -9 : 9), iy + 18, { size: 14, color: col, font: 'math' });
        });
        fade(ctx, G(p, 3), () => {
          const xm = (x0 + x1) / 2;
          dot(ctx, xm, iy, K.est, 4.5);
          tx(ctx, 'θ̂ = midpoint', xm, iy + 40, { size: 13.5, color: K.est });
        });
        tx(ctx, `α = ${fx(al, 1)}: the gap is ${fx(dl, 2)} σ/√n`, ix + 130, iy + 68, { size: 13.5, color: C.GREY_B });
      });
      fade(ctx, G(p, 4), () => facts(ctx, 610, 270, 320, [
        ['n', String(mc.n), K.size],
        ['Y, threshold 2α^{2}σ^{2}/n', fx(mc.Yc, 4), K.err],
        ['Y, threshold 2ασ^{2}/n', fx(mc.Yp, 4), K.err],
        ['midpoint, threshold 2α^{2}σ^{2}/n', fx(mc.Mc, 0), K.err],
        ['midpoint, threshold 2ασ^{2}/n', fx(mc.Mp, 0), K.err],
        ['1/2 − α', fx(0.5 - mc.alpha, 2), K.bound],
      ], { title: `α = ${fx(mc.alpha, 1)}, d = 1, 200,000 draws` }));
      legendIn(ctx, 92, 460, [['best test: max of the two errors', K.err], ['Le Cam: 1/2 − α', K.bound, [], C.GREY_A, G(p, 1)], ['θ̂ = Y: ℙ(|θ̂ − θ|^{2} ≥ 2α^{2}σ^{2}/n)', K.err, [7, 5], C.GREY_A, G(p, 2)], ['θ̂ = Y at the printed threshold 2ασ^{2}/n', K.err, [2, 4], C.GREY_A, G(p, 3)]], { lh: 22 });
    }, { st: 0 });
    const r2 = rows.find(r => Math.abs(r.alpha - 0.2) < 1e-9);
    s.step(`Theorem 5.9 uses two hypotheses at squared distance 8α²σ²/<i>n</i>, which the inset draws at α = 0.2. The test with the smallest maximal error cuts at the midpoint; both its errors are Φ(−√2 α), the <span class="c-bad">red curve</span>, ${fx(r2.best, 4)} at α = 0.2.`, t => { t.mark(); });
    s.step(`The proof bounds that from below without knowing it: max error ≥ ½(1 − TV) ≥ ½(1 − √KL) = <span class="c-r">½ − α</span>, since KL = <i>n</i>·8α²σ²/<i>n</i>/(2σ²) = 4α². The gold line stays below the red curve, as it must.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Through the reduction, every estimator has sup<sub>θ</sub> ℙ(|θ̂ − θ|² ≥ φ) ≥ ½ − α with φ = 2α²σ²/<i>n</i>, a quarter of the squared gap. For <span class="c-q">θ̂ = <i>Y</i></span> in dimension <i>d</i> = 1 that probability is 2Φ(−√2 α), the dashed curve, ${fx(r2.pY, 4)} at α = 0.2.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`The notes print the threshold as 2ασ²/<i>n</i>, larger than 2α²σ²/<i>n</i> when α &lt; 1. That version is false: with Θ = {θ<sub>0</sub>, θ<sub>1</sub>}, the <span class="c-q">midpoint estimator</span> always misses by exactly 2α²σ²/<i>n</i>, so its probability of missing by 2ασ²/<i>n</i> is 0 for every α in (0, ½).`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`Measured at α = ${fx(mc.alpha, 1)} and <i>n</i> = ${mc.n}: the midpoint misses by 2α²σ²/<i>n</i> with probability ${fx(mc.Mc, 0)} and by 2ασ²/<i>n</i> with probability ${fx(mc.Mp, 0)}, below ½ − α = ${fx(0.5 - mc.alpha, 2)}. The corrected bound is of order σ²/<i>n</i> whatever <i>d</i> is: two points cannot see the dimension.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 8: Fano's inequality and Theorem 5.11
  function sceneFano() {
    const s = new Scene('#s-fano');
    const Fd = D.fano, rows = Fd.rows;
    const P = axes({ x: 90, y: 50, w: 500, h: 360, xr: [3, 10000], yr: [0, 1], logx: true, xt: [3, 10, 100, 1000, 10000], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'number of hypotheses M', ylab: 'error probability', fx: v => (v >= 1000 ? `10^{${Math.round(Math.log10(v))}}` : String(v)), fy: v => fx(v, 2) });
    // Fano's bound as a function of M, drawn where it is positive (below that it says nothing)
    const fano = kl => M => 1 - ((1 - 1 / M) * kl(M) + Math.log(2)) / Math.log(M - 1);
    const posCurve = f => { let a = 3, b = 1e4; for (let i = 0; i < 60; i++) { const m = Math.sqrt(a * b); if (f(m) > 0) b = m; else a = m; } return Array.from({ length: 121 }, (_, i) => { const m = b * Math.pow(1e4 / b, i / 120); return [m, f(m)]; }); };
    const c1 = posCurve(fano(() => Fd.dfix ** 2)), c2 = posCurve(fano(M => Fd.alpha * Math.log(M))), M0 = Math.ceil(c1[0][0]);
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      fade(ctx, G(p, 3), () => {
        seg(ctx, P.X(5), P.y, P.X(5), P.y + P.h, K.focus, { width: 1.8, dash: [4, 4] });
        tx(ctx, 'M = 5', P.X(5) + 6, P.y + 12, { size: 13.5, color: K.focus, align: 'left' });
      });
      fade(ctx, 1 - 0.6 * G(p, 2), () => {
        polyline(ctx, P, rows.map(r => [r.M, r.pe]), K.err, { width: 1.6, dots: true, r: 4.5 });
        fade(ctx, G(p, 1), () => polyline(ctx, P, c1, K.bound, { width: 2.6, u: R(p, 0, 1) }));
      });
      fade(ctx, G(p, 2), () => {
        polyline(ctx, P, rows.map(r => [r.M, r.pe2]), K.err, { width: 1.6, dash: [6, 4] });
        rows.forEach(r => dot(ctx, P.X(r.M), P.Y(r.pe2), K.err, 4.5, { hollow: true, width: 2 }));
        polyline(ctx, P, c2, K.bound, { width: 2.4, dash: [7, 4] });
        seg(ctx, P.X(5), P.Y(0.3), P.X(10000), P.Y(0.3), K.bound, { width: 1.6, dash: [2, 4] });
        tx(ctx, '1/2 − 2α = 0.3', P.X(9000), P.Y(0.3) + 15, { size: 13.5, color: K.bound, align: 'right' });
      });
      // inset: M equidistant hypotheses (a regular simplex), drawn schematically
      const cx = 780, cy = 140, rr = 70, M = 8;
      const pts = Array.from({ length: M }, (_, i) => [cx + rr * Math.cos(2 * Math.PI * i / M - Math.PI / 2), cy + rr * Math.sin(2 * Math.PI * i / M - Math.PI / 2)]);
      for (let i = 0; i < M; i++) for (let j = i + 1; j < M; j++) seg(ctx, pts[i][0], pts[i][1], pts[j][0], pts[j][1], C.GREY_D, { width: 1 });
      pts.forEach((q, i) => dot(ctx, q[0], q[1], i === 0 ? K.focus : K.size, 5.5));
      tx(ctx, 'θ_{j} = δ e_{j} in ℝ^{M}: every pair at distance √2 δ', cx, cy + rr + 24, { size: 13.5, color: C.GREY_A });
      tx(ctx, '(sketch for M = 8, lengths not to scale)', cx, cy + rr + 42, { size: 12.5, color: C.GREY_B });
      tx(ctx, 'test: ψ = argmax_{j} Y_{j}', cx, cy + rr + 62, { size: 13.5, color: K.est });
      fade(ctx, gone(p, 2), () => factsIn(ctx, 630, 292, 300, [['δ (noise sd 1)', fx(Fd.dfix, 1), K.size], ['error at M = 10', fx(rows.find(r => r.M === 10).pe, 4), K.err], ['error at M = 10^{4}', fx(rows[rows.length - 1].pe, 4), K.err], ['Fano at M = 10^{4}', fx(rows[rows.length - 1].fano, 4), K.bound, G(p, 1)]], { h: 112 }));
      fade(ctx, come(p, 2), () => factsIn(ctx, 630, 292, 300, [['δ^{2} = α log M, α', fx(Fd.alpha, 1), K.size], ['smallest error, M ≥ 5', fx(Math.min(...rows.filter(r => r.M >= 5).map(r => r.pe2)), 4), K.err], ['Fano at M = 5', fx(rows.find(r => r.M === 5).fano2, 4), K.bound], ['step at M = 4, α = 0.01', `${fx(Fd.fail4, 3)} > 0.52`, K.focus, G(p, 3)]], { h: 112 }));
    }, { st: 0 });
    const r10 = rows.find(r => r.M === 10), rl = rows[rows.length - 1];
    s.step(`Many hypotheses: <i>M</i> points θ<sub><i>j</i></sub> = δ<i>e<sub>j</sub></i> in ℝ<sup><i>M</i></sup>, every pair at the same distance, with unit noise and δ = ${fx(Fd.dfix, 0)}. The best test picks the largest coordinate; its <span class="c-bad">error</span>, computed exactly by quadrature, rises from ${fx(rows[0].pe, 4)} at <i>M</i> = 3 to ${fx(rl.pe, 4)} at <i>M</i> = 10<sup>4</sup>, although each pair is as easy to separate as before.`, t => { t.mark(); });
    s.step(`Fano's inequality (Theorem 5.10) bounds every test's worst error by 1 − (<i>M</i><sup>−2</sup>ΣKL(<i>P<sub>j</sub></i>, <i>P<sub>k</sub></i>) + log 2)/log(<i>M</i> − 1). Here KL(<i>P<sub>j</sub></i>, <i>P<sub>k</sub></i>) = δ² = ${fx(Fd.dfix ** 2, 0)} for <i>j</i> ≠ <i>k</i>, so the <span class="c-r">bound</span> is negative, and says nothing, below <i>M</i> = ${M0}; it then climbs to ${fx(rl.fano, 4)} at 10<sup>4</sup>, under the exact ${fx(rl.pe, 4)}.`, t => { go(t, L, 1, 1.2); t.then(); t.mark(); });
    s.step(`Theorem 5.11 lets the separation grow with <i>M</i>: condition (ii) with α = ${fx(Fd.alpha, 1)} allows δ² = α log <i>M</i>. Then every KL is at most α log <i>M</i>, for <i>M</i> ≥ 5 the Fano bound (dashed gold) stays above <span class="c-r">½ − 2α = 0.3</span>, and the best test's error (hollow) is ${fx(rows.find(r => r.M === 5).pe2, 3)} at <i>M</i> = 5 and larger after that.`, t => { go(t, L, 2, 1.2); t.then(); t.mark(); });
    s.step(`The proof's last step needs (α log <i>M</i> + log 2)/log(<i>M</i> − 1) ≤ 2α + ½, which holds for <span class="c-a"><i>M</i> ≥ 5</span> (log 2/log 4 = ½ and log <i>M</i> ≤ 2 log(<i>M</i> − 1)). At <i>M</i> = 4 and α = 0.01 the left side is ${fx(Fd.fail4, 3)}, above 0.52: this step of the proof needs <i>M</i> ≥ 5.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 9: Varshamov-Gilbert, gamma = 1/4
  function sceneVG() {
    const s = new Scene('#s-vg');
    const V = D.vg, pic = V.pic, dd = pic.d, M = pic.M, rows = V.rows;
    const cs = 5, hx = 50, hy = 90;
    const hmax = Math.max(...pic.hist);
    const P = axes({ x: 470, y: 60, w: 450, h: 330, xr: [8, 56], yr: [0, hmax * 1.25], xt: [10, 16, 20, 30, 40, 50], yt: [0, 50, 100, 150].filter(v => v <= hmax * 1.25), xlab: 'Hamming distance ρ(ω_{j}, ω_{k})', ylab: 'pairs', fx: v => String(v), fy: v => String(v) });
    const Q = axes({ x: 470, y: 60, w: 450, h: 330, xr: [10, 150], yr: [0, 0.5], xt: [16, 48, 80, 112, 144], yt: [0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5], xlab: 'dimension d (M = ⌊e^{d/16}⌋ points)', ylab: 'smallest ρ / d', fx: v => String(v), fy: v => fx(v, 2) });
    const up2 = v => `${fx(Math.ceil(v * 1e4) / 100, 2)}%`;   // an upper bound is rounded up
    // exact Bin(d, 1/2) pmf times the number of pairs
    const pmf = []; { let c = Math.pow(0.5, dd); for (let k = 0; k <= dd; k++) { pmf.push(c); c = c * (dd - k) / (k + 1); } }
    const L = layer(s, (ctx, p) => {
      // the matrix
      for (let i = 0; i < M; i++) for (let j = 0; j < dd; j++) {
        if (pic.rows[i][j] === '1') { ctx.save(); ctx.globalAlpha *= 0.85; ctx.fillStyle = K.size; ctx.fillRect(hx + j * cs, hy + i * cs, cs - 0.6, cs - 0.6); ctx.restore(); }
      }
      ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.strokeRect(hx - 1, hy - 1, dd * cs + 1, M * cs + 1); ctx.restore();
      tx(ctx, `${M} rows ω_{j} ∈ {0, 1}^{${dd}}, fair coin flips`, hx + dd * cs / 2, hy - 18, { size: 14, color: K.size });
      fade(ctx, Math.min(G(p, 1), gone(p, 4)), () => {
        P.draw(ctx);
        const edges = [], counts = [];
        for (let k = 8; k <= 56; k++) { edges.push(k - 0.5); counts.push(pic.hist[k] || 0); }
        edges.push(56.5);
        hist(ctx, P, edges, counts, K.err, { alpha: 0.6 });
        fade(ctx, G(p, 2), () => F.fn(ctx, P, x => pic.pairs * pmf[Math.round(x)], K.noise, { width: 2.2, a: 8, b: 56, n: 48 }));
        fade(ctx, G(p, 3), () => {
          seg(ctx, P.X(dd / 4), P.y + 20, P.X(dd / 4), P.y + P.h, K.bound, { width: 2.6 });
          tx(ctx, `d/4 = ${dd / 4}`, P.X(dd / 4) + 8, P.y + 26, { size: 14, color: K.bound, align: 'left' });
          dot(ctx, P.X(pic.min), P.Y(0) - 8, K.focus, 5);
          tx(ctx, `min ${pic.min}`, P.X(dd / 4) - 8, P.Y(0) - 12, { size: 14, color: K.focus, align: 'right' });
        });
      });
      fade(ctx, come(p, 4), () => {
        Q.draw(ctx);
        seg(ctx, Q.X(10), Q.Y(0.25), Q.X(150), Q.Y(0.25), K.bound, { width: 2.4 });
        tx(ctx, '1/2 − γ = 1/4', Q.X(148), Q.Y(0.25) + 16, { size: 14, color: K.bound, align: 'right' });
        polyline(ctx, Q, rows.map(r => [r.d, r.minMean]), K.err, { width: 1.6, dots: true, r: 4.5, u: R(p, 3, 4) });
        rows.forEach(r => dot(ctx, Q.X(r.d), Q.Y(r.minMin), K.err, 4, { hollow: true, width: 1.8 }));
        rows.forEach((r, i) => lab(ctx, up2(r.ub), Q.X(r.d) + ([26, 18, 14][i] ?? 0), Q.Y(r.minMean) - (i ? 16 : 0), { size: 12.5, color: K.bound }));
      });
      const q64 = rows.find(r => r.d === 64);
      fade(ctx, gone(p, 4), () => factsIn(ctx, 60, 400, 330, [['d, γ', `${dd}, 1/4`, K.size], ['M = ⌊e^{γ²d}⌋', String(M), K.size], ['pairs', String(pic.pairs), K.size], ['mean ρ', fx(pic.mean, 2), K.err, G(p, 1)]], { h: 112 }));
      fade(ctx, come(p, 4), () => factsIn(ctx, 60, 400, 330, [['seeds for d ≤ 96 / above', '2000 / 300 to 30', K.size], ['seeds that fail at d = 64', pct(q64.fail, 2), K.err], ['union bound at d = 64, exact tail', up2(q64.ub), K.bound], ['the same with Hoeffding', fx(q64.hoef, 3), K.bound]], { h: 112 }));
      fade(ctx, come(p, 4), () => legend(ctx, 480, 450, [['mean over seeds of the smallest ρ/d (hollow: worst seed)', K.err, 'dot'], ['labels: bound on the chance that some ρ < d/4', K.bound, 'dot']], { lh: 24 }));
    }, { st: 0 });
    const r64 = rows.find(r => r.d === 64), rl = rows[rows.length - 1];
    s.step(`Lemma 5.12 builds hypotheses from coin flips. With γ = 1/4 and <i>d</i> = ${dd}, draw <i>M</i> = ⌊e<sup>γ²<i>d</i></sup>⌋ = ${M} <span class="c-n">binary vectors</span> with independent fair entries (one seeded draw, one row each).`, t => { t.mark(); });
    s.step(`Their ${pic.pairs} pairwise <span class="c-bad">Hamming distances</span> ρ(ω<sub><i>j</i></sub>, ω<sub><i>k</i></sub>) = Σ<sub><i>i</i></sub>𝟙(ω<sub><i>j,i</i></sub> ≠ ω<sub><i>k,i</i></sub>) bunch around <i>d</i>/2 = 32; the mean is ${fx(pic.mean, 2)}.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`For one pair, <i>d</i> − ρ ∼ Bin(<i>d</i>, ½): the <span class="c-pi">curve</span> is the exact binomial law times ${pic.pairs}. The proof needs only its lower tail.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`The proof shows that with positive probability every pair has ρ ≥ (½ − γ)<i>d</i> = <span class="c-r">${dd / 4}</span>; this draw's <span class="c-a">smallest distance</span> is ${pic.min}. Over 2000 seeds, ${pct(r64.fail, 2)} ± ${pct(Math.sqrt(r64.fail * (1 - r64.fail) / r64.seeds), 2)} of draws fail, within noise of the union bound ${up2(r64.ub)} computed with the exact binomial tail, and far below ${fx(r64.hoef, 3)}, the union bound with Hoeffding's inequality that the proof uses.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`From <i>d</i> = 16 to 144 (<i>M</i> = ${rows[0].M} to ${rl.M}) the smallest distance divided by <i>d</i>, averaged over seeds, falls from ${fx(rows[0].minMean, 2)} to ${fx(rl.minMean, 3)}; its limit is ${fx(V.limit, 3)}, just above the <span class="c-r">promised ¼</span>. The union bound with the exact binomial tail (labels) stays between 0.8% and 2.3%, and with Hoeffding's inequality it is below ½ at every <i>d</i>. Any value below 1 proves the lemma.`, t => { go(t, L, 4, 1.2); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 13: packing a Euclidean ball (in the answer to Problem 5.3)
  function scenePack() {
    const s = new Scene('#s-pack');
    const Pk = D.pack, pts = Pk.pic, eps = Pk.picEps;
    const cx = 250, cy = 275, ru = 190;
    const row = Pk.rows.find(r => Math.abs(r.eps - eps) < 1e-9);
    const Q = axes({ x: 600, y: 60, w: 320, h: 330, xr: [0.04, 0.5], yr: [1, 600], logx: true, logy: true, xt: [0.05, 0.1, 0.2, 0.4], yt: [1, 10, 100], xlab: 'ε', ylab: 'packing size N(ε)', fx: v => String(v), fy: v => String(v) });
    const L = layer(s, (ctx, p) => {
      fade(ctx, G(p, 1), () => circle(ctx, cx, cy, ru * (1 + eps), K.bound, { width: 2.2, dash: [6, 4] }));
      circle(ctx, cx, cy, ru, K.setLine, { fill: K.setFill, alpha: 0.35, width: 2 });
      fade(ctx, G(p, 2), () => pts.forEach(q => circle(ctx, cx + q[0] * ru, cy - q[1] * ru, 2 * eps * ru, K.dial, { fill: K.dial, alpha: 0.06, width: 1.1 })));
      pts.forEach(q => circle(ctx, cx + q[0] * ru, cy - q[1] * ru, eps * ru, K.size, { fill: K.size, alpha: 0.18, width: 1.4 }));
      pts.forEach(q => dot(ctx, cx + q[0] * ru, cy - q[1] * ru, K.size, 3));
      tx(ctx, `B_{2}(0, 1), ε = ${eps}: N = ${row.N} centres 2ε apart`, cx, 30, { size: 14.5, color: C.GREY_A });
      fade(ctx, G(p, 1), () => tx(ctx, `radius 1 + ε: N ≤ ((1 + ε)/ε)^{2} = ${fx(row.upper, 1)}`, 820, 515, { size: 14, color: K.bound }));
      fade(ctx, G(p, 2), () => tx(ctx, `2ε disks cover: N ≥ (1/(2ε))^{2} = ${fx(row.lowerExact, 1)}`, 820, 540 - 50, { size: 14, color: K.dial }));
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        F.fn(ctx, Q, e => ((1 + e) / e) ** 2, K.bound, { width: 2.4, a: 0.04, b: 0.5 });
        F.fn(ctx, Q, e => 1 / (2 * e) ** 2, K.dial, { width: 2.4, a: 0.04, b: 0.5 });
        polyline(ctx, Q, Pk.rows.map(r => [r.eps, r.N]), K.size, { width: 1.6, dots: true, r: 4.5 });
        tx(ctx, `greedy, slope ${fx(Pk.slope, 2)}`, Q.X(0.18), Q.Y(180), { size: 14, color: K.size, align: 'left' });
      });
    }, { st: 0 });
    s.step(`Theorem 5.11 needs many hypotheses at pairwise distance at least 2√φ inside a ball. A greedy pass over a fine grid of the unit disk, seeded, keeps every point at distance at least 2ε from those already kept; at ε = ${eps} it keeps <span class="c-n">${row.N} centres</span>, and their ε disks do not overlap.`, t => { t.mark(); });
    s.step(`The ε disks all sit inside the disk of radius 1 + ε, so comparing areas gives <i>N</i>ε² ≤ (1 + ε)², that is <i>N</i> ≤ <span class="c-r">${fx(row.upper, 1)}</span> here. This is part (a).`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Greedy stops only when no grid point is 2ε or more from every centre, so the <span class="c-u">2ε disks</span> cover the grid, and the unit disk up to the grid spacing. For a packing of largest size they cover it all, part (b), and then <i>N</i>(2ε)² ≥ 1, part (c): <i>N</i> ≥ ${fx(row.lowerExact, 1)} here.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`For ε from 0.4 to 0.05 the greedy counts stay between the two curves, and the log-log slope over the smaller ε is ${fx(Pk.slope, 2)}, on its way to −<i>d</i> = −2 (the upper curve is itself flatter than −2 at these ε). In ℝ<sup><i>d</i></sup> both bounds are constants to the power <i>d</i> times ε<sup>−<i>d</i></sup>.`, t => { go(t, L, 3, 1.2); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 10: the rate sigma^2 d / n, from both sides
  function sceneRate() {
    const s = new Scene('#s-rate');
    const Rt = D.rate, n = Rt.n, js = Rt.js, dx = Rt.lbLecam / Rt.lbFano;   // dx: where the two lower bounds cross
    const P = axes({ x: 100, y: 50, w: 520, h: 360, xr: [2, 1024], yr: [1e-6, 20], logx: true, logy: true, xt: [2, 8, 32, 128, 512], yt: [1e-6, 1e-4, 1e-2, 1], xlab: 'dimension d', ylab: 'risk', fx: v => String(v), fy: v => sciC(v, 0), ylabDx: 56 });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      F.fn(ctx, P, d => d / n, K.bound, { width: 2.4 });
      Rt.rows.forEach(r => dot(ctx, P.X(r.d), P.Y(r.mc), K.err, 4.5));
      tx(ctx, 'σ^{2}d/n (least squares θ̂ = Y)', P.X(100), P.Y(256 / n * 2.6), { size: 14, color: K.bound, align: 'right' });
      fade(ctx, G(p, 1), () => {
        seg(ctx, P.X(2), P.Y(Rt.lbLecam), P.X(1024), P.Y(Rt.lbLecam), K.bound, { width: 2.2, dash: [6, 4] });
        tx(ctx, 'two points: σ^{2}/(27n)', P.X(3), P.Y(Rt.lbLecam) - 12, { size: 14, color: K.bound, align: 'left' });
      });
      fade(ctx, G(p, 2), () => {
        F.fn(ctx, P, d => d * Rt.lbFano, K.bound, { width: 2.4, dash: [2, 4], a: Rt.dmin, u: R(p, 1, 2) });
        dot(ctx, P.X(dx), P.Y(Rt.lbLecam), K.focus, 4.5);
        tx(ctx, `d ≈ ${Math.round(dx)}`, P.X(dx) + 4, P.Y(Rt.lbLecam) - 14, { size: 13.5, color: K.focus, align: 'right' });
        tx(ctx, 'Fano + VG: σ^{2}d/(8192n)', P.X(1000), P.Y(45 * Rt.lbFano) + 24, { size: 14, color: K.bound, align: 'right' });
        seg(ctx, P.X(Rt.dmin), P.Y(Rt.dmin * Rt.lbFano) - 10, P.X(Rt.dmin), P.Y(Rt.dmin * Rt.lbFano) + 10, K.focus, { width: 2 });
        tx(ctx, `d ≥ ${Rt.dmin}`, P.X(Rt.dmin), P.Y(Rt.dmin * Rt.lbFano) + 24, { size: 13.5, color: K.focus });
      });
      fade(ctx, G(p, 3), () => js.rows.forEach(r => dot(ctx, P.X(js.d), P.Y(r.mc), K.est, 4.2, { hollow: true, width: 1.8 })));
      const items = [['n, σ', `${n}, 1`, K.size], ['LS risk / (σ^{2}d/n)', `${fx(Math.min(...Rt.rows.map(r => r.mc * n / r.d)), 3)} to ${fx(Math.max(...Rt.rows.map(r => r.mc * n / r.d)), 3)}`, K.err]];
      items.push(['two-point bound', sciC(Rt.lbLecam, 1), K.bound, G(p, 1)], ['Fano + VG, × σ^{2}d/n', '1/8192', K.bound, G(p, 2)],
        ['James-Stein, max / min', `${fx(js.rows[js.rows.length - 1].mc * n / js.d, 3)} / ${fx(js.rows[0].mc * n / js.d, 3)}`, K.est, G(p, 3)]);
      factsIn(ctx, 650, 60, 290, items, { title: 'Corollary 5.13', h: 172 });
      legendIn(ctx, 660, 270, [['Monte Carlo, 20,000 draws', K.err, 'dot'], ['James-Stein at d = 64, six values of |θ|', K.est, 'dot', C.GREY_A, G(p, 3)]], { lh: 24 });
    }, { st: 0 });
    const lo = Math.min(...Rt.rows.map(r => r.mc * n / r.d)), hi = Math.max(...Rt.rows.map(r => r.mc * n / r.d));
    s.step(`The upper bound: in the Gaussian sequence model with σ = 1 and <i>n</i> = ${n}, θ̂ = <i>Y</i> has risk <span class="c-r">σ²<i>d</i>/<i>n</i></span> at every θ (Theorem 2.2 on <a href="ch02.html">the Chapter 2 page</a>). The <span class="c-bad">dots</span> measure it for <i>d</i> = 2 to 256; their ratio to σ²<i>d</i>/<i>n</i> is ${fx(lo, 3)} to ${fx(hi, 3)}.`, t => { t.mark(); });
    s.step(`Le Cam's two points give, after Markov, sup 𝔼|θ̂ − θ|² ≥ max<sub>α</sub> 2α²(½ − α) σ²/<i>n</i> = σ²/(27<i>n</i>), the flat dashed line. It does not grow with <i>d</i>: as the notes say after Theorem 5.9, with two known candidates the problem has no more than two dimensions.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Fano with the Varshamov-Gilbert packing (γ = ¼, θ<sub><i>j</i></sub> = ω<sub><i>j</i></sub>βσ/√<i>n</i>, β = √α/4) gives ℙ(|θ̂ − θ|² ≥ ασ²<i>d</i>/(256<i>n</i>)) ≥ ½ − 2α, and in expectation σ²<i>d</i>/(8192<i>n</i>) at α = 1/8. It needs <i>M</i> ≥ 5, so <i>d</i> ≥ ${Rt.dmin}, and with these constants it lies below the two-point line up to <i>d</i> = ${Math.floor(dx)}. What counts is the slope, that of the upper bound: σ²<i>d</i>/<i>n</i> is the minimax rate, with a factor 8192 between the two sides.`, t => { go(t, L, 2, 1.2); t.then(); t.mark(); });
    s.step(`Minimax is about the worst case. The positive-part James-Stein estimator at <i>d</i> = ${js.d} beats <i>Y</i> at each of the six θ tried (<span class="c-q">hollow dots</span>, |θ|² from 0 to 64σ²<i>d</i>/<i>n</i>): its risk is ${fx(js.rows[0].mc * n / js.d, 3)} of σ²<i>d</i>/<i>n</i> at θ = 0 but ${fx(js.rows[js.rows.length - 1].mc * n / js.d, 3)} at the far end, and it tends to 1 as |θ| grows. A lower bound speaks of the worst θ in Θ: at a given θ an estimator may do far better.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 11: sparse Varshamov-Gilbert and sparse rates
  function sceneSparse() {
    const s = new Scene('#s-sparse');
    const Sp = D.sparse, d = Sp.d, k = Sp.k, M = Sp.M;
    const gx = 40, gy = 80, cw = 2.2, ch = 5.6;
    const rmax = Math.max(...Sp.rhoHist);
    const P = axes({ x: 560, y: 70, w: 360, h: 300, xr: [0, 34], yr: [0, rmax * 1.15], xt: [0, 8, 16, 24, 32], yt: [0, 500, 1000], xlab: 'ρ between two k-sparse rows', ylab: 'pairs', fx: v => String(v), fy: v => String(v) });
    const Pr = axes({ x: 600, y: 70, w: 320, h: 300, xr: [0.5, 3.5], yr: [1e-16, 1], logy: true, xt: [], yt: [1e-15, 1e-10, 1e-5, 1], fy: v => sciC(v, 0), ylab: 'probability for one pair', ylabDx: 66 });
    const Cr = axes({ x: 600, y: 70, w: 320, h: 300, xr: [1, 60], yr: [-0.4, 0.4], xt: [8, 30, 60], yt: [-0.4, -0.2, 0, 0.2, 0.4], xlab: 'd / k', ylab: 'slack in the exponent, per unit k', fx: v => String(v), fy: v => fx(v, 1), zero: true, ylabDx: 50 });
    const fam = Sp.fam, fmax = Math.max(...fam.map(f => f.mc));
    const Rr = axes({ x: 600, y: 70, w: 320, h: 300, xr: [-0.5, fam.length - 0.5], yr: [0, Math.max(fmax, Sp.rate) * 1.25], xt: [], yt: [0, 0.25, 0.5, 0.75, 1], fy: v => fx(v, 2), ylab: 'risk of the k-sparse least squares', ylabDx: 50 });
    const L = layer(s, (ctx, p) => {
      Sp.sup.forEach((row, i) => row.forEach(j => { ctx.save(); ctx.fillStyle = K.size; ctx.fillRect(gx + j * cw, gy + i * ch, Math.max(cw - 0.3, 1.4), ch - 1.2); ctx.restore(); }));
      ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.strokeRect(gx - 1, gy - 1, d * cw + 2, M * ch + 1); ctx.restore();
      tx(ctx, `${M} rows, each with k = ${k} ones among d = ${d}`, gx + d * cw / 2, gy - 18, { size: 14, color: K.size });
      fade(ctx, Math.min(G(p, 1), gone(p, 2)), () => {
        P.draw(ctx);
        const edges = [], cnt = [];
        for (let r = 0; r <= 33; r++) { edges.push(r - 0.5); cnt.push(Sp.rhoHist[r] || 0); }
        edges.push(33.5);
        hist(ctx, P, edges, cnt, K.err, { alpha: 0.65 });
        seg(ctx, P.X(k / 2), P.y + 20, P.X(k / 2), P.y + P.h, K.bound, { width: 2.4 });
        tx(ctx, `k/2 = ${k / 2}`, P.X(k / 2) + 6, P.y + 26, { size: 14, color: K.bound, align: 'left' });
        tx(ctx, `smallest ${Sp.rhoMin}`, P.X(Sp.rhoMin), P.y + P.h - 60, { size: 14, color: K.focus });
      });
      fade(ctx, Math.min(come(p, 2), gone(p, 3)), () => {
        Pr.draw(ctx);
        const v = [Sp.pExact, Sp.pEvent, Sp.chern], lab = ['ρ < k/2', 'Σ Z_{i} > k/2', 'Chernoff'], col = [K.err, K.err, K.bound];
        v.forEach((q, i) => {
          const x = Pr.X(i + 1);
          ctx.save(); ctx.globalAlpha *= 0.7; ctx.fillStyle = col[i]; ctx.fillRect(x - 28, Pr.Y(q), 56, Pr.Y(1e-16) - Pr.Y(q)); ctx.restore();
          tx(ctx, sciC(q, 1), x, Pr.Y(q) - 12, { size: 13.5, color: col[i] });
          tx(ctx, lab[i], x, Pr.y + Pr.h + 16, { size: 13.5, color: C.GREY_B });
        });
      });
      fade(ctx, Math.min(come(p, 3), gone(p, 4)), () => {
        Cr.draw(ctx);
        F.fn(ctx, Cr, r => 0.25 * Math.log(1 + r / 2) - Math.log(2), K.err, { width: 2.6, a: 1, b: 60 });
        F.fn(ctx, Cr, r => 0.5 * Math.log(1 + r / 2) - Math.log(2), K.bound, { width: 2.6, a: 1, b: 60 });
        lab(ctx, 'with ρ = 2(k − Σ Z_{i})', Cr.X(15), Cr.Y(0.29), { size: 13.5, color: K.bound, align: 'left' });
        lab(ctx, 'the notes: ρ ≥ k − Σ Z_{i}', Cr.X(58), Cr.Y(-0.1), { size: 13.5, color: K.err, align: 'right' });
        seg(ctx, Cr.X(8), Cr.y, Cr.X(8), Cr.y + Cr.h, C.GREY_C, { width: 1.2, dash: [4, 4] });
        dot(ctx, Cr.X(8), Cr.Y(Sp.gap8s), K.focus, 5.5);
        dot(ctx, Cr.X(8), Cr.Y(Sp.gap8), K.focus, 5.5);
        tx(ctx, `at d = 8k: ${fx(Sp.gap8, 3)}`, Cr.X(8) + 12, Cr.Y(Sp.gap8) + 10, { size: 13.5, color: K.focus, align: 'left' });
        tx(ctx, `at d = 8k: ${fx(Sp.gap8s, 3)}`, Cr.X(8) + 12, Cr.Y(Sp.gap8s) + 16, { size: 13.5, color: K.focus, align: 'left' });
        dot(ctx, Cr.X(Sp.cross), Cr.Y(0), K.err, 5.5);
        tx(ctx, `${Sp.cross}k`, Cr.X(Sp.cross) + 8, Cr.Y(0) + 14, { size: 13.5, color: K.err, align: 'left' });
      });
      fade(ctx, come(p, 4), () => {
        Rr.draw(ctx);
        fam.forEach((f, i) => {
          const x = Rr.X(i);
          ctx.save(); ctx.globalAlpha *= 0.7; ctx.fillStyle = K.err; ctx.fillRect(x - 15, Rr.Y(f.mc), 30, Rr.Y(0) - Rr.Y(f.mc)); ctx.restore();
          tx(ctx, fx(f.c, 1), x, Rr.y + Rr.h + 16, { size: 13, color: C.GREY_B });
        });
        tx(ctx, 'signal level, in units of σ√(2 log(d/k)/n)', Rr.x + Rr.w / 2, Rr.y + Rr.h + 38, { size: 13.5, color: C.GREY_B });
        seg(ctx, Rr.x, Rr.Y(Sp.rate), Rr.x + Rr.w, Rr.Y(Sp.rate), K.bound, { width: 2.4 });
        tx(ctx, `line: σ^{2}k log(ed/k)/n = ${fx(Sp.rate, 3)}`, Rr.x + Rr.w - 4, Rr.Y(0.95), { size: 13.5, color: K.bound, align: 'right' });
      });
    }, { st: 0 });
    s.step(`The packing for sparse vectors (Lemma 5.14) draws each row as a uniformly random <i>k</i>-subset of {1, …, <i>d</i>}. With <i>d</i> = ${d} and <i>k</i> = ${k} the lemma's count is log <i>M</i> ≥ (<i>k</i>/8) log(1 + <i>d</i>/2<i>k</i>), so <span class="c-n"><i>M</i> = ${M}</span> rows, one seeded draw.`, t => { t.mark(); });
    s.step(`Two <i>k</i>-sparse rows at Hamming distance ρ share <i>k</i> − ρ/2 ones, so ρ is even. The lemma needs ρ ≥ <span class="c-r"><i>k</i>/2 = ${k / 2}</span> for every pair; here ${Sp.rhoHist[2 * k]} of the ${M * (M - 1) / 2} pairs share nothing (ρ = ${2 * k}), ${Sp.rhoHist[2 * k - 2]} share one coordinate (ρ = ${2 * k - 2}), and the smallest distance is ${Sp.rhoMin}.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`For one pair the exact chance of ρ &lt; <i>k</i>/2 is a hypergeometric tail, ${sciH(Sp.pExact, 1)}. The proof bounds a larger event, more than <i>k</i>/2 shared ones (${sciH(Sp.pEvent, 1)}), and then uses a Chernoff bound, 2<sup><i>k</i></sup>(1 + <i>d</i>/2<i>k</i>)<sup>−<i>k</i>/2</sup> = ${sciH(Sp.chern, 1)}. A union over all pairs multiplies this by <i>M</i>(<i>M</i> − 1)/2 = ${M * (M - 1) / 2}, which gives ${fx(Sp.chern * M * (M - 1) / 2, 1)} and proves nothing here; the notes multiply by <i>M</i> only.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`The proof then drops <i>k</i> log 2 by claiming <i>k</i> log 2 ≤ (<i>k</i>/4) log(1 + <i>d</i>/2<i>k</i>) "for <i>d</i> ≥ 8<i>k</i>". That <span class="c-bad">difference</span> is negative at <span class="c-a"><i>d</i> = 8<i>k</i></span> and positive only beyond <i>d</i> = ${Sp.cross}<i>k</i>. The lemma is right all the same: ρ equals 2(<i>k</i> − Σ<i>Z<sub>i</sub></i>), so ρ &lt; <i>k</i>/2 takes more than 3<i>k</i>/4 shared ones, and the same steps leave the <span class="c-r">slack ½ log(1 + <i>d</i>/2<i>k</i>) − log 2</span>, positive beyond <i>d</i> = 6<i>k</i>.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`On the upper side, least squares over <i>k</i>-sparse vectors keeps the <i>k</i> largest |<i>Y<sub>i</sub></i>|. Its measured <span class="c-bad">risk</span>, for seven signals with <i>k</i> equal entries, is at most ${fx(Sp.worst, 3)}, ${fx(Sp.worst / Sp.rate, 2)} times <span class="c-r">σ²<i>k</i> log(<i>ed</i>/<i>k</i>)/<i>n</i></span> = ${fx(Sp.rate, 3)} with <i>n</i> = ${Sp.n}. Corollary 5.15: up to constants no estimator has a smaller worst case over 𝔅<sub>0</sub>(<i>k</i>).`, t => { go(t, L, 4, 1.1); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 12: l1 balls (Corollary 5.16)
  function sceneL1() {
    const s = new Scene('#s-l1');
    const Ld = D.l1, sq = Ld.sq, rows = Ld.rows;
    const P = axes({ x: 100, y: 50, w: 520, h: 370, xr: [0.01, 10], yr: [5e-5, 150], logx: true, logy: true, xt: [0.01, 0.1, 1, 10], yt: [1e-4, 1e-2, 1, 100], xlab: 'radius R of the ℓ_{1} ball', ylab: 'worst-case risk', fx: v => String(v), fy: v => sciC(v, 0), ylabDx: 56 });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      F.fn(ctx, P, Rr => Rr * Rr, K.est, { width: 2, dash: [2, 4] });
      tx(ctx, 'θ̂ = 0: R^{2}', P.X(3.2), P.Y(3.2 * 3.2) - 14, { size: 14, color: K.est, align: 'right' });
      fade(ctx, G(p, 1), () => {
        F.fn(ctx, P, Rr => Rr * sq, K.bound, { width: 2, dash: [7, 5], u: R(p, 0, 1) });
        tx(ctx, 'Rσ√(log d/n)', P.X(10), P.Y(10 * sq) + 54, { size: 14, color: K.bound, align: 'right' });
      });
      fade(ctx, G(p, 2), () => {
        F.fn(ctx, P, Rr => Math.min(Rr * Rr, Rr * sq), K.bound, { width: 3.2 });
        seg(ctx, P.X(sq), P.y + 10, P.X(sq), P.y + P.h, K.focus, { width: 1.6, dash: [4, 4] });
        tx(ctx, `R = σ√(log d/n) = ${fx(sq, 3)}`, P.X(sq) + 6, P.y + 16, { size: 13.5, color: K.focus, align: 'left' });
      });
      fade(ctx, G(p, 3), () => rows.forEach(r => dot(ctx, P.X(r.R), P.Y(r.sup), K.err, 4.8)));
      const items = [['d, n, σ', `${Ld.d}, ${Ld.n}, 1`, K.size], ['σ√(log d/n)', fx(sq, 4), K.bound]];
      const g3 = G(p, 3);
      items.push(['measured / rate', `${fx(Math.min(...rows.map(r => r.ratio)), 2)} to ${fx(Math.max(...rows.map(r => r.ratio)), 2)}`, K.err, g3], ['worst θ at R = 0.1', '1 nonzero entry', K.err, g3], ['worst θ at R = 10', `${rows.find(r => r.R === 10).k} equal entries`, K.err, g3]);
      factsIn(ctx, 650, 60, 290, items, { title: 'Corollary 5.16', h: 172 });
      legendIn(ctx, 660, 270, [['the rate min(R^{2}, Rσ√(log d/n))', K.bound, [], C.GREY_A, G(p, 2)], ['ℓ_{1} projection of Y, worst of 10 θ', K.err, 'dot', C.GREY_A, g3]], { lh: 24 });
    }, { st: 0 });
    const r01 = rows.find(r => r.R === 0.1);
    s.step(`Over the ℓ<sub>1</sub> ball 𝔅<sub>1</sub>(<i>R</i>) in <i>d</i> = ${Ld.d} with <i>n</i> = ${Ld.n}, the trivial estimator <span class="c-q">θ̂ = 0</span> has worst-case risk sup|θ|²<sub>2</sub> = <i>R</i>², attained at a single spike, because |θ|<sub>2</sub> ≤ |θ|<sub>1</sub>.`, t => { t.mark(); });
    s.step(`Constrained least squares over 𝔅<sub>1</sub>(<i>R</i>) has the slow rate <span class="c-r"><i>R</i>σ√(log <i>d</i>/<i>n</i>)</span> of Theorem 2.4 (Table 5.1 with <i>R</i> = 1). For <i>R</i> below the crossing this bound is larger than <i>R</i>², the risk of doing nothing.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`The minimum of the two, with its kink at <i>R</i> = σ√(log <i>d</i>/<i>n</i>) = ${fx(sq, 3)}, is the minimax rate of Corollary 5.16. The lower bound packs vectors with <i>k</i> equal entries <i>R</i>/<i>k</i>, <i>k</i> ≈ (<i>R</i>/βσ)√(<i>n</i>/log(<i>ed</i>/√<i>n</i>)), from the sparse lemma. The notes print the rate without the square root; Table 5.1 and the proof's own condition (ii) have it. The formula cannot hold for every large <i>R</i>: beyond <i>R</i> = ${fx(Ld.d / Ld.n / sq, 1)} here it exceeds σ²<i>d</i>/<i>n</i> = ${fx(Ld.d / Ld.n, 0)}, the risk of <i>Y</i>.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Measured: the Euclidean projection of <i>Y</i> onto 𝔅<sub>1</sub>(<i>R</i>), which is constrained least squares, over ten vectors with <i>k</i> = 1 to 500 equal entries <i>R</i>/<i>k</i> (1,000 draws each). Its worst case divided by the rate stays between ${fx(Math.min(...rows.map(r => r.ratio)), 2)} and ${fx(Math.max(...rows.map(r => r.ratio)), 2)} across three decades of <i>R</i>. At <i>R</i> = 0.1 the worst of them is a single spike (<i>k</i> = ${r01.k}), and there the projection does worse than θ̂ = 0.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 14: the hint of Problem 5.5
  function sceneSob() {
    const s = new Scene('#s-sob');
    const Sb = D.sob, pic = Sb.pic, N = pic.N, f = pic.f;
    const ymax = Math.max(...f.flat().map(Math.abs)) * 1.1;
    const P = axes({ x: 90, y: 50, w: 560, h: 280, xr: [0, 1], yr: [-ymax, ymax], xt: [0, 0.25, 0.5, 0.75, 1], yt: [-Math.floor(ymax), 0, Math.floor(ymax)], xlab: 'x', ylab: 'f_{j}(x) × 10^{3}', fx: v => fx(v, 2), fy: v => fx(v, 0), zero: true });
    const cols = [K.size, C.GREEN_E, K.focus];
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      f.forEach((fj, j) => fade(ctx, G(p, 1), () => polyline(ctx, P, fj.map((v, i) => [i / (fj.length - 1), v]), cols[j], { width: j === 2 ? 1.6 : 2, u: R(p, 0, 1) })));
      // the coefficient strips
      const sx = 90, sy = 395, cw = 560 / N;
      pic.om.forEach((om, j) => {
        om.forEach((b, i) => { if (b) { ctx.save(); ctx.globalAlpha *= 0.85; ctx.fillStyle = cols[j]; ctx.fillRect(sx + i * cw, sy + j * 22, cw - 1, 16); ctx.restore(); } });
        ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.strokeRect(sx, sy + j * 22, 560, 16); ctx.restore();
        tx(ctx, `ω_{${j + 1}}`, sx - 10, sy + j * 22 + 8, { size: 14, color: cols[j], align: 'right', font: 'math' });
      });
      tx(ctx, `coefficient i = 1, …, N = ${N} of the trigonometric basis`, sx + 280, sy + 80, { size: 13.5, color: C.GREY_B });
      fade(ctx, G(p, 2), () => facts(ctx, 690, 60, 250, [
        ['n', '10^{6}', K.size], ['N', String(N), K.size], ['C^{2}', `1/${Math.round(1 / Sb.C2)}`, K.size],
        ['ρ(ω_{1}, ω_{2})', String(pic.rho[0][1]), K.size], ['ρ(ω_{1}, ω_{3})', String(pic.rho[0][2]), K.size], ['ρ(ω_{2}, ω_{3})', String(pic.rho[1][2]), K.size],
      ], { title: '‖f_{j} − f_{k}‖^{2} = C^{2}ρ/n' }));
    }, { st: 0 });
    s.step(`The hint's hypotheses are trigonometric polynomials with <i>N</i> coefficients, each 0 or <i>C</i>/√<i>n</i>: the strips show three seeded <span class="c-n">binary words</span> ω<sub><i>j</i></sub> ∈ {0, 1}<sup><i>N</i></sup> for <i>n</i> = 10<sup>6</sup> and <i>N</i> = ${N}.`, t => { t.mark(); });
    s.step(`Each word gives one function <i>f<sub>j</sub></i> = (<i>C</i>/√<i>n</i>)Σ<sub><i>i</i>≤<i>N</i></sub> ω<sub><i>ji</i></sub>φ<sub><i>i</i></sub>, with values between ${fx(Math.min(...f.flat()), 1)} and ${fx(Math.max(...f.flat()), 1)} times 10<sup>−3</sup>: close together in L<sub>2</sub>, yet smooth enough to lie in the Sobolev ellipsoid Θ(β, <i>Q</i>) of Chapter 3.`, t => { go(t, L, 1, 1.4); t.then(); t.mark(); });
    s.step(`Because the basis is orthonormal, ‖<i>f<sub>j</sub></i> − <i>f<sub>k</sub></i>‖² = <i>C</i>²ρ(ω<sub><i>j</i></sub>, ω<sub><i>k</i></sub>)/<i>n</i>: the Hamming distances of the words become squared L<sub>2</sub> distances, ${pic.rho[0][1]}, ${pic.rho[0][2]} and ${pic.rho[1][2]} units of <i>C</i>²/<i>n</i> here (the check integrates them numerically). The rest is the Varshamov-Gilbert argument of Section 5.5 with <i>N</i> in place of <i>d</i>.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.done();
  }

  [sceneRisk, sceneMarkov, sceneReduce, sceneNP, sceneTV, sceneKL, sceneLeCam, sceneFano, sceneVG, sceneRate, sceneSparse, sceneL1, scenePack, sceneSob].forEach(fnc => {
    try { fnc(); } catch (e) { console.error(fnc.name, e); }
  });
  Companion.applyOnly();
}());
