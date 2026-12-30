/* Rigollet, High-Dimensional Statistics (2015), Chapter 2, Linear regression model: scenes.
 * Data: window.CH02 (assets/ch02-data.js, written by checks/ch02_linreg.py). Drawing helpers: assets/fig.js (HdsFig).
 * One layer per scene whose prop st is the step index (see fig.js). Helpers defined here: img16 (a 16 x 16 USPS
 * image), P3 (an oblique view of R^3), lfac (log factorial), and legendF and factsF, a key and a fact panel whose rows
 * come in: on(w, item) gives an item the weight w in [0, 1], its share of a row's height; its text fades in once w > 1/2. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = HdsFig, K = F.K, D = window.CH02;
  const { seg, dot, tx, fade, layer, axes, polyline, fn, scatter, hist, legend, facts, brace, vec, panel, W, G, R, Bt, fx, sciH, sciC, lerp, clamp, rows } = F;
  const go = (t, L, k, dur = 0.9) => t.to(L, { st: k }, { dur });
  const nx = (L, k, dur) => t => { if (k > 0) { go(t, L, k, dur); t.then(); } t.mark(); };
  const sum = a => a.reduce((x, y) => x + y, 0);
  const lfac = n => { let s = 0; for (let i = 2; i <= n; i++) s += Math.log(i); return s; };
  const lchoose = (n, k) => lfac(n) - lfac(k) - lfac(n - k);
  const pct = (v, d = 0) => `${(100 * v).toFixed(d)}%`;

  // A 16 x 16 grey image from values in [-1, 1] (USPS ink at +1 drawn light), cell size cs.
  function img16(ctx, x, y, v, cs, o = {}) {
    for (let i = 0; i < 16; i++) for (let j = 0; j < 16; j++) {
      const b = clamp((v[i * 16 + j] + 1) / 2), g = Math.round(16 + 236 * b);
      ctx.fillStyle = `rgb(${g},${g},${g})`;
      ctx.fillRect(x + j * cs, y + i * cs, cs + 0.4, cs + 0.4);
    }
    ctx.save(); ctx.strokeStyle = o.frame || C.GREY_C; ctx.lineWidth = o.fw || 1.6; ctx.strokeRect(x - 1.5, y - 1.5, 16 * cs + 3, 16 * cs + 3); ctx.restore();
  }
  function ring(ctx, x, y, r, color, w = 2.2) { dot(ctx, x, y, color, r, { hollow: true, width: w }); }
  function poly(ctx, pts, color, o = {}) {
    ctx.save(); ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.closePath();
    if (o.fill) { ctx.globalAlpha *= o.alpha ?? 0.3; ctx.fillStyle = o.fill; ctx.fill(); ctx.globalAlpha /= o.alpha ?? 0.3; }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.8; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
  }

  const on = (w, it) => ({ w, it }), late = w => clamp(2 * w - 1);
  const weigh = items => items.map(q => (q.it ? q : { w: 1, it: q })).filter(q => q.w > 0.003);
  function legendF(ctx, x, y, items, o = {}) {
    let yy = y;
    weigh(items).forEach(({ w, it }) => {
      fade(ctx, late(w), () => {
        if (it[2] === 'ring') { ring(ctx, x + 11, yy, 6, it[1], 1.8); tx(ctx, it[0], x + 30, yy, { size: o.size ?? 13.5, color: C.GREY_A, align: 'left' }); }
        else legend(ctx, x, yy, [it], o);
      });
      yy += (o.lh ?? 22) * w;
    });
  }
  function factsF(ctx, x, y, w, items, o = {}) {
    const q = weigh(items), lh = o.lh ?? 23, size = o.size ?? 14, top = o.title ? 34 : 14;
    panel(ctx, x, y, w, top + lh * sum(q.map(v => v.w)) + 6, { color: C.GREY_D, title: o.title, titleColor: C.GREY_A });
    let yy = y + top + lh / 2 - 4;
    q.forEach(({ w: a, it }) => {
      fade(ctx, late(a), () => { tx(ctx, it[0], x + 12, yy, { size, color: C.GREY_B, align: 'left' }); tx(ctx, it[1], x + w - 12, yy, { size, color: it[2] || C.WHITE, align: 'right' }); });
      yy += lh * a;
    });
  }

  // ================================================================== Scene 1: Figure 2.1, the USPS digit
  function sceneFig21() {
    const s = new Scene('#s-fig21');
    const Z = D.fig21, B2 = D.fig21b, cs = 8, Wd = 128, xs = [36, 222, 408, 594, 780], y0 = 74;
    const best = Z.rows.find(r => r.d === Z.dbest), full = Z.rows[Z.rows.length - 1];
    const titles = ['μ*: the original', 'Y = μ* + ε', `least squares, d = ${Z.dbest}`, `Lasso, d = ${Z.dfull}`, 'refit on its support'];
    const imgs = [Z.mu, Z.Y, Z.ls, Z.lasso, Z.ref], cols = [K.truth, K.obs, K.est, K.est, K.est];
    const mses = [null, Z.mse_noisy, Z.mse_ls, Z.mse_lasso, Z.mse_ref], when = [0, 1, 3, 4, 5];
    const L = layer(s, (ctx, p) => {
      imgs.forEach((im, i) => {
        ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.setLineDash([4, 4]); ctx.strokeRect(xs[i] - 2, y0 - 2, Wd + 4, Wd + 4); ctx.restore();
        fade(ctx, G(p, when[i]), () => {
          img16(ctx, xs[i], y0, im, cs, { frame: cols[i] });
          tx(ctx, titles[i], xs[i] + Wd / 2, y0 - 22, { size: 14.5, color: cols[i] });
          if (mses[i] != null) tx(ctx, `MSE ${fx(mses[i], 3)}`, xs[i] + Wd / 2, y0 + Wd + 22, { size: 14.5, color: K.err });
        });
      });
      fade(ctx, G(p, 2) * (1 - F.R(p, 3, 3.45)), () => {
        tx(ctx, 'the library: training images of zip.train in file order, the columns x_{1}, x_{2}, … of 𝕏', 480, 290, { size: 14.5, color: C.GREY_A });
        Z.lib.forEach((im, j) => {
          const xx = 42 + j * 75;
          img16(ctx, xx, 312, im, 4, { frame: C.GREY_C, fw: 1.2 });
          tx(ctx, `x_{${j + 1}}: ${Z.lib_lab[j]}`, xx + 32, 394, { size: 13.5, color: C.GREY_B });
        });
      });
      fade(ctx, F.R(p, 3.55, 4), () => {
        tx(ctx, `the eight largest Lasso weights, with each image's label (${Z.nnz} images used, ${Z.nnz6} of them sixes)`, 480, 290, { size: 14.5, color: K.est });
        Z.top.forEach((im, j) => {
          const xx = 92 + j * 100;
          img16(ctx, xx, 312, im, 4, { frame: K.est, fw: 1.2 });
          tx(ctx, `${Z.top_lab[j]}: ${fx(Z.top_w[j], 3)}`, xx + 32, 394, { size: 13.5, color: C.GREY_A });
        });
      });
      rows(ctx, [[`n = 256 pixels, noise σ = ${Z.sigma}, so σ² = ${fx(Z.sigma ** 2, 2)}; the library holds ${Z.dfull} of the ${Z.ntrain} training images (${Z.count6} are sixes)`, C.GREY_B]],
        480, 440, { align: 'center', size: 14 });
      fade(ctx, G(p, 3), () => tx(ctx, `averaged over ${Z.reps} noise draws: least squares on ${Z.dbest} images ${fx(best.mse, 3)}, on the first 256 ${fx(full.mse, 3)}`, 480, 466, { size: 14, color: C.GREY_B }));
      fade(ctx, G(p, 4), () => tx(ctx, `averaged over 30 draws: Lasso ${fx(Z.lasso_mean, 3)}`, 440, 492, { size: 14, color: C.GREY_B }));
      fade(ctx, G(p, 5), () => tx(ctx, `; refit ${fx(Z.ref_mean, 3)}`, 604, 492, { size: 14, color: C.GREY_B }));
    }, { st: 0 });
    s.step(`Figure 2.1 of the notes denoises a handwritten "6" of 16 × 16 = 256 pixels. Here is a real one: the first image of the USPS training file that ESL distributes, read as a vector <span class="c-t">μ*</span> ∈ ℝ<sup>256</sup>, so <i>n</i> = 256.`, nx(L, 0));
    s.step(`Add Gaussian noise with σ = ${Z.sigma} to every pixel: the <span class="c-e">observation <i>Y</i> = μ* + ε</span>. Its MSE, (1/<i>n</i>)|<i>Y</i> − μ*|²<sub>2</sub>, is ${fx(Z.mse_noisy, 3)}, close to σ² = ${fx(Z.sigma ** 2, 2)}.`, nx(L, 1));
    s.step(`The notes recover μ* from linear combinations of a library of images <i>x</i><sub>1</sub>, …, <i>x<sub>d</sub></i>. Stack them as the columns of a design 𝕏 ∈ ℝ<sup>256×<i>d</i></sup>; the model is <i>Y</i> = 𝕏θ* + ε when μ* is in their span. Our library is the other training images, digits of every kind.`, nx(L, 2));
    s.step(`Least squares on the first ${Z.dbest} library images projects <i>Y</i> onto their span. This <span class="c-q">reconstruction</span> has MSE ${fx(Z.mse_ls, 3)} on this draw, ${fx(best.mse, 3)} on average. With 256 images the span is everything and the fit returns <i>Y</i>, noise included: average MSE ${fx(full.mse, 3)}.`, nx(L, 3));
    s.step(`The Lasso of Section 2.4 searches all ${Z.dfull} images at once, more columns than pixels, each rescaled to norm √<i>n</i>, with τ = ${fx(Z.tau, 3)} from (2.16). It keeps ${Z.nnz} images, ${Z.nnz6} of them sixes. On this draw its MSE ${fx(Z.mse_lasso, 3)} is above least squares' ${fx(Z.mse_ls, 3)}; over 30 draws it averages ${fx(Z.lasso_mean, 3)} ± ${fx(Z.lasso_se, 3)}, below ${fx(best.mse, 3)}.`, nx(L, 4));
    s.step(`The Lasso shrinks the weights it keeps. Refitting least squares on the ${Z.nnz} images it chose gives MSE ${fx(Z.mse_ref, 3)} here and ${fx(Z.ref_mean, 3)} ± ${fx(Z.ref_se, 3)} over 30 draws. One digit proves little: on 20 others drawn at random the averages are ${fx(B2.ls, 3)} for least squares at its best <i>d</i>, ${fx(B2.lasso, 3)} for the Lasso and ${fx(B2.refit, 3)} for the refit, which is lowest on ${B2.refit_beats_ls} of the 20, while the Lasso itself beats least squares on ${B2.lasso_wins}.`, nx(L, 5));
    s.done();
  }

  // ================================================================== Scene 2: the digit's error against the library size
  function sceneSweep() {
    const s = new Scene('#s-sweep');
    const Z = D.fig21, rw = Z.rows, sg2 = Z.sigma ** 2, best = rw.find(r => r.d === Z.dbest);
    const ap = Z.approx_all.map((v, i) => [i + 1, v]).filter(q => q[0] >= 5), risk = ap.map(q => q[1] + sg2 * q[0] / Z.n);
    const near = ap.filter((q, i) => risk[i] <= 1.1 * Math.min(...risk)).map(q => q[0]);
    const P = axes({ x: 90, y: 40, w: 520, h: 390, xr: [0, 260], yr: [0, 0.6], xt: [0, 50, 100, 150, 200, 256], yt: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], xlab: 'library size d (here the rank r equals d)', ylab: 'MSE', fy: v => fx(v, 1) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      polyline(ctx, P, ap.map(q => [q[0], q[1]]), K.err, { width: 2.6, dash: [8, 5] });
      fade(ctx, G(p, 1), () => polyline(ctx, P, rw.map(r => [r.d, r.var]), K.bound, { width: 2.6, u: R(p, 0, 1) }));
      fade(ctx, G(p, 2), () => {
        polyline(ctx, P, ap.map(q => [q[0], q[1] + sg2 * q[0] / Z.n]), C.WHITE, { width: 2.2 });
        rw.forEach(r => dot(ctx, P.X(r.d), P.Y(r.mse), K.err, 4.5));
      });
      fade(ctx, G(p, 3), () => {
        ring(ctx, P.X(best.d), P.Y(best.mse), 10, K.focus);
        tx(ctx, `d = ${best.d}: ${fx(best.mse, 3)}`, P.X(best.d) + 14, P.Y(best.mse) - 46, { size: 14, color: K.focus });
        tx(ctx, `d = 256: σ² = ${fx(sg2, 2)}`, P.X(256) - 6, P.Y(sg2) - 20, { size: 14, color: K.focus, align: 'right' });
      });
      legendF(ctx, 650, 70, [['approximation |(I − Π)μ*|^{2}/n', K.err, [8, 5]], on(G(p, 1), ['σ^{2} r/n, Theorem 2.2', K.bound]),
        on(G(p, 2), ['their sum', C.WHITE]), on(G(p, 2), [`measured, ${Z.reps} noise draws`, K.err, 'dot'])], { lh: 26, size: 14 });
      fade(ctx, G(p, 2), () => facts(ctx, 650, 200, 280, [10, 40, best.d, 120, 240].map(d => {
        const r = rw.find(q => q.d === d);
        return [`d = ${d}`, `${fx(r.approx, 3)} + ${fx(r.var, 3)} → ${fx(r.mse, 3)}`, K.err];
      }), { title: 'approx + variance → measured', size: 14 }));
    }, { st: 0 });
    s.step(`Why ${Z.dbest} images? With <i>d</i> library images the part of <span class="c-t">μ*</span> outside their span, Π being the projection onto it, can never be recovered. That <span class="c-bad">approximation error</span> falls from ${fx(rw[0].approx, 3)} at <i>d</i> = 5 to 0 at <i>d</i> = 256.`, nx(L, 0));
    s.step(`Theorem 2.2 prices the other part: least squares fits the noise inside an <i>r</i>-dimensional span, and 𝔼 MSE grows like <span class="c-r">σ²<i>r</i>/<i>n</i></span>. For this noise, N(0, σ²<i>I<sub>n</sub></i>), the identity is exact: the projection of ε keeps <i>r</i> of its <i>n</i> directions.`, nx(L, 1));
    s.step(`The sum predicts the measured average at the ${rw.length} sizes tried: the largest gap is ${fx(Math.max(...rw.map(r => Math.abs(r.mse - r.pred) / r.se)), 1)} standard errors over ${Z.reps} noise draws.`, nx(L, 2));
    s.step(`The best library size balances the two: <i>d</i> = ${best.d} with MSE ${fx(best.mse, 3)}. The curve is flat there, ${near.length} sizes between ${near[0]} and ${near[near.length - 1]} are within 10% of the best. At <i>d</i> = 256 the span is all of ℝ<sup>256</sup>, least squares returns <i>Y</i> itself, and the MSE is the noise level σ² = ${fx(sg2, 2)}. This choice of <i>d</i> looked at μ*; Chapter 3 chooses from the data.`, nx(L, 3));
    s.done();
  }

  // ================================================================== Scene 3: least squares is a projection
  function sceneProj() {
    const s = new Scene('#s-proj');
    const Gm = D.geom, S = 165, ox = 150, oy = 420;
    const P3 = ([x, y, z]) => [ox + S * x + 0.62 * S * y, oy - 0.42 * S * y - S * z];
    const X1 = Gm.X.map(r => r[0]), X2 = Gm.X.map(r => r[1]);
    const mu = Gm.mu, Y = Gm.Y, mh = Gm.muh;
    const L = layer(s, (ctx, p) => {
      const corners = [[-0.2, -0.25, 0], [2.1, -0.25, 0], [2.1, 1.45, 0], [-0.2, 1.45, 0]].map(P3);
      poly(ctx, corners, C.GREY_A, { fill: C.GREY_D, alpha: 0.35, width: 1.4 });
      const o = P3([0, 0, 0]);
      tx(ctx, 'span(𝕏): the plane of all 𝕏θ', 330, 528, { size: 14, color: C.GREY_A });
      vec(ctx, o[0], o[1], ...P3(X1), C.WHITE, { width: 2 });
      vec(ctx, o[0], o[1], ...P3(X2), C.WHITE, { width: 2 });
      tx(ctx, '𝕏_{1}', P3(X1)[0] + 6, P3(X1)[1] + 16, { size: 15, color: C.WHITE });
      tx(ctx, '𝕏_{2}', P3(X2)[0] - 16, P3(X2)[1] - 8, { size: 15, color: C.WHITE });
      const pm = P3(mu), pY = P3(Y), ph = P3(mh);
      vec(ctx, o[0], o[1], pm[0], pm[1], K.truth, { width: 2.8 });
      dot(ctx, pm[0], pm[1], K.truth, 5);
      tx(ctx, 'μ* = 𝕏θ*', pm[0] - 46, pm[1] - 14, { size: 15, color: K.truth });
      fade(ctx, G(p, 1), () => {
        vec(ctx, pm[0], pm[1], pY[0], pY[1], K.noise, { width: 2.4, u: R(p, 0, 1) });
        dot(ctx, pY[0], pY[1], K.obs, 6);
        tx(ctx, 'Y = μ* + ε', pY[0] + 12, pY[1] - 8, { size: 15, color: K.obs, align: 'left' });
        tx(ctx, 'ε', (pm[0] + pY[0]) / 2 - 14, (pm[1] + pY[1]) / 2, { size: 16, color: K.noise });
      });
      fade(ctx, G(p, 2), () => {
        seg(ctx, pY[0], pY[1], ph[0], ph[1], C.GREY_B, { width: 1.8, dash: [6, 4] });
        dot(ctx, ph[0], ph[1], K.est, 6);
        tx(ctx, 'μ̂ = 𝕏θ̂', ph[0] - 6, ph[1] + 22, { size: 15, color: K.est });
        ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.2; ctx.beginPath();
        ctx.moveTo(ph[0], ph[1] - 12); ctx.lineTo(ph[0] + 10, ph[1] - 16); ctx.lineTo(ph[0] + 10, ph[1] - 4); ctx.stroke(); ctx.restore();
      });
      fade(ctx, G(p, 3), () => vec(ctx, pm[0], pm[1], ph[0], ph[1], K.err, { width: 3.2 }));
      const items = [
        ['n = 3, d = 2, θ*', `(${fx(Gm.theta[0], 1)}, ${fx(Gm.theta[1], 1)})`, K.truth],
        on(G(p, 1), ['|ε|^{2}_{2}', fx(Gm.eps2, 4), K.noise]),
        on(G(p, 2), ['|𝕏^{⊤}(Y − μ̂)|_{∞}', sciC(Gm.ne, 1), K.est]),
        on(G(p, 3), ['|μ̂ − μ*|^{2}_{2} = |Πε|^{2}_{2}', fx(Gm.err, 4), K.err]),
        on(G(p, 4), ['𝔼|Πε|^{2}_{2} for N(0, σ^{2}I_{n})', 'σ^{2} r', K.bound]),
      ];
      factsF(ctx, 610, 60, 320, items, { title: 'the numbers of this picture', size: 14 });
      fade(ctx, G(p, 4), () => rows(ctx, [['Π keeps r = rank(𝕏) of the n noise', K.bound], ['directions and drops the rest.', K.bound],
        ['Dividing by n gives σ^{2} r/n.', K.bound]], 660, 440, { size: 14.5, lh: 24 }));
    }, { st: 0 });
    s.step(`The fixed design case in ℝ<sup><i>n</i></sup> with <i>n</i> = 3: the two columns of 𝕏 span a plane, and every 𝕏θ lies in it, including the <span class="c-t">truth μ* = 𝕏θ*</span>.`, nx(L, 0));
    s.step(`The <span class="c-e">observation <i>Y</i></span> is μ* plus <span class="c-pi">noise ε</span>, which points out of the plane.`, nx(L, 1));
    s.step(`Minimising |<i>Y</i> − 𝕏θ|²<sub>2</sub> drops <i>Y</i> perpendicularly onto the plane: <span class="c-q">μ̂ = 𝕏θ̂</span> is the orthogonal projection, and the residual is orthogonal to every column, 𝕏<sup>⊤</sup>(<i>Y</i> − μ̂) = 0. That is Proposition 2.1; here the largest entry of 𝕏<sup>⊤</sup>(<i>Y</i> − μ̂) is ${sciH(Gm.ne, 1)}, rounding.`, nx(L, 2));
    s.step(`The <span class="c-bad">error μ̂ − μ*</span> is the projection Πε of the noise onto the plane: |μ̂ − μ*|² = ${fx(Gm.err, 4)} while |ε|² = ${fx(Gm.eps2, 4)}. Only the part of the noise that lies along the plane hurts.`, nx(L, 3));
    s.step(`That is the whole of Theorem 2.2 for Gaussian noise: the plane has dimension <i>r</i> = rank(𝕏), so 𝔼|Πε|² = <span class="c-r">σ²<i>r</i></span> and 𝔼 MSE = σ²<i>r</i>/<i>n</i> exactly. The notes' proof bounds sup<sub><i>u</i></sub>(ε̃<sup>⊤</sup><i>u</i>)² over the unit ball for sub-Gaussian ε, which costs constants.`, nx(L, 4));
    s.done();
  }

  // ================================================================== Scene 4: Theorem 2.2 measured
  function sceneThm22() {
    const s = new Scene('#s-thm22');
    const T = D.thm22, H = T.hist10, r10 = T.rows.find(r => r.r === 10);
    const P = axes({ x: 80, y: 50, w: 340, h: 340, xr: [0, 36], yr: [0, 480], xt: [0, 10, 20, 30], yt: [0, 100, 200, 300, 400], xlab: 'n MSE / σ^{2} for r = 10', ylab: 'count' });
    const Q = axes({ x: 560, y: 50, w: 360, h: 340, xr: [0.8, 64], yr: [0.5, 5000], logx: true, logy: true, xt: [1, 2, 5, 10, 20, 60], yt: [1, 10, 100, 1000], xlab: 'rank r', ylab: 'n MSE / σ^{2}', ylabDx: 50, fy: v => String(v) });
    const chi = x => T.reps * Math.pow(x, 4) * Math.exp(-x / 2) / 768;
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      hist(ctx, P, H.edges, H.counts, K.err, { alpha: 0.6 });
      fade(ctx, G(p, 1), () => {
        fn(ctx, P, chi, C.WHITE, { width: 2.2, a: 0.2, b: 36, u: R(p, 0, 1) });
        seg(ctx, P.X(r10.gauss), P.y, P.X(r10.gauss), P.y + P.h, K.err, { width: 2.6 });
        tx(ctx, `mean ${fx(r10.gauss, 2)}`, P.X(r10.gauss) + 6, P.y + 10, { size: 14, color: K.err, align: 'left' });
        tx(ctx, 'χ^{2}_{10} density', P.X(24), P.Y(120), { size: 14, color: C.WHITE, align: 'left' });
      });
      fade(ctx, G(p, 2), () => {
        Q.draw(ctx);
        fn(ctx, Q, x => x, C.WHITE, { width: 1.8, dash: [5, 4] });
        T.rows.forEach(r => { dot(ctx, Q.X(r.r), Q.Y(r.gauss), K.err, 4.5); ring(ctx, Q.X(r.r), Q.Y(r.rad), 7, K.err, 1.6); });
      });
      fade(ctx, G(p, 3), () => { fn(ctx, Q, x => 16 * x, K.bound, { width: 2.4 }); tx(ctx, '16 r', Q.X(40), Q.Y(16 * 40) - 14, { size: 14, color: K.bound }); });
      fade(ctx, G(p, 4), () => {
        fn(ctx, Q, x => 32 * Math.log(6) * x + 32 * Math.log(20), K.bound, { width: 2.4, dash: [7, 5] });
        T.rows.forEach(r => dot(ctx, Q.X(r.r), Q.Y(r.q95), K.focus, 4));
        tx(ctx, '32 log 6 r + 32 log 20', Q.X(0.9), Q.Y(1000), { size: 14, color: K.bound, align: 'left' });
      });
      fade(ctx, G(p, 2), () => legendF(ctx, 570, 455, [['mean, Gaussian ε', K.err, 'dot'], ['mean, Rademacher ε', K.err, 'ring'], ['the line n MSE/σ^{2} = r', C.WHITE, [5, 4]]], { lh: 24, size: 13.5 }));
      fade(ctx, G(p, 4), () => legend(ctx, 90, 455, [['95% quantile, Gaussian ε', K.focus, 'dot'], ['the notes’ bound with probability 0.95', K.bound, [7, 5]]], { lh: 24, size: 13.5 }));
    }, { st: 0 });
    s.step(`Theorem 2.2 measured. Fix <i>n</i> = ${T.n} and a design with <i>d</i> = ${T.d} columns of rank <i>r</i> = 10. Over ${T.reps} Gaussian noise draws, <i>n</i>·MSE/σ² = |Πε|²/σ² has this <span class="c-bad">histogram</span>.`, nx(L, 0));
    s.step(`It is a χ² variable with <i>r</i> = 10 degrees of freedom: the curve is that density, and the measured mean is ${fx(r10.gauss, 2)} ± ${fx(r10.gse, 2)}. Note that <i>d</i> = ${T.d} plays no part, only the rank does.`, nx(L, 1));
    s.step(`Across ranks 1 to 60 the mean sits on the line <i>r</i>, for Gaussian noise and for Rademacher noise (±1, sub-Gaussian with σ² = 1): at <i>r</i> = 60 the two means are ${fx(T.rows[7].gauss, 2)} and ${fx(T.rows[7].rad, 2)}.`, nx(L, 2));
    s.step(`The notes' proof gives 𝔼|𝕏θ̂ − 𝕏θ*|² ≤ 4𝔼 sup(ε̃<sup>⊤</sup><i>u</i>)² ≤ <span class="c-r">16σ²<i>r</i></span>: the factor 4 comes from (2.5) and another 4 from Lemma 1.4. The truth is σ²<i>r</i> for these two noises, and at most σ²<i>r</i> for every sub-Gaussian ε, whose variance in any direction is at most σ². So 16 is the price of the proof, and the rate <i>r</i>/<i>n</i> is right.`, nx(L, 3));
    s.step(`With probability 0.95 the proof gives 32 log(6) σ²<i>r</i> + 32σ² log 20, from an ε-net of 6<sup><i>r</i></sup> points. The measured <span class="c-a">95% quantile</span> at <i>r</i> = 10 is ${fx(r10.q95, 2)} (the χ² quantile is ${fx(r10.chi95, 2)}) against the bound's ${fx(r10.hp_book, 0)}.`, nx(L, 4));
    s.done();
  }

  // ================================================================== Scene 5: Remark 2.3
  function sceneRem23() {
    const s = new Scene('#s-rem23');
    const Rm = D.rem23, rw = Rm.rows;
    const Q = axes({ x: 470, y: 50, w: 440, h: 330, xr: [-0.5, 3.5], yr: [0.02, 10], logy: true, xt: [], yt: [0.05, 0.1, 0.5, 1, 5, 10], ylab: 'average over 4000 draws', ylabDx: 50, fy: v => String(v) });
    const L = layer(s, (ctx, p) => {
      // left: the ellipse {(θ − θ*)ᵀ B (θ − θ*) ≤ m} for the 2 x 2 equicorrelated B with the current ρ
      const i = Math.min(2, Math.floor(p.st)), rho = lerp(rw[i].rho, rw[i + 1].rho, clamp(p.st - i));
      const cx = 220, cy = 230, a1 = 18.5 / Math.sqrt(1 + rho), a2 = 18.5 / Math.sqrt(1 - rho);   // half axes in px: 185 at ρ = 0.99
      seg(ctx, cx - 160, cy, cx + 160, cy, C.GREY_D, { width: 1 }); seg(ctx, cx, cy - 175, cx, cy + 175, C.GREY_D, { width: 1 });
      ctx.save(); ctx.translate(cx, cy); ctx.rotate(Math.PI / 4);     // canvas y points down: the long axis is (1, −1), eigenvalue 1 − ρ
      ctx.beginPath(); ctx.ellipse(0, 0, a2, a1, 0, 0, 2 * Math.PI);
      ctx.save(); ctx.globalAlpha *= 0.18; ctx.fillStyle = K.err; ctx.fill(); ctx.restore(); ctx.strokeStyle = K.err; ctx.lineWidth = 2.2; ctx.stroke(); ctx.restore();
      dot(ctx, cx, cy, K.truth, 4);
      tx(ctx, 'θ*', cx + 24, cy - 24, { size: 15, color: K.truth });
      tx(ctx, 'θ_{1}', cx + 154, cy + 16, { size: 14, color: C.GREY_B }); tx(ctx, 'θ_{2}', cx - 18, cy - 168, { size: 14, color: C.GREY_B });
      tx(ctx, `a two-column design, correlation ρ = ${fx(rho, 2)}`, cx, 24, { size: 14.5, color: K.dial });
      tx(ctx, 'the θ with one fixed value of |𝕏(θ − θ*)|^{2}/n', cx, 450, { size: 14, color: K.err });
      tx(ctx, 'long axis ∝ 1/√λ_{min}(B)', cx, 474, { size: 14, color: K.spec });
      // right: MSE, |θ̂ − θ*|² and the bound per ρ
      Q.draw(ctx);
      rw.forEach((r, j) => fade(ctx, G(p, j), () => {
        const x = Q.X(j);
        tx(ctx, `ρ = ${r.rho}`, x, Q.y + Q.h + 18, { size: 14, color: K.dial });
        tx(ctx, `λ_{min} = ${fx(r.lmin, 3)}`, x, Q.y + Q.h + 40, { size: 13.5, color: K.spec });
        dot(ctx, x - 14, Q.Y(r.mse), K.err, 5);
        ring(ctx, x + 14, Q.Y(r.est), 6, K.err);
        seg(ctx, x - 26, Q.Y(r.bound), x + 26, Q.Y(r.bound), K.bound, { width: 3 });
      }));
      legendF(ctx, 480, 470, [['MSE(𝕏θ̂)', K.err, 'dot'], ['|θ̂ − θ*|^{2}_{2}', K.err, 'ring'], ['MSE / λ_{min}(B), Remark 2.3', K.bound]], { lh: 22, size: 13.5 });
    }, { st: 0 });
    const r = i => rw[i];
    s.step(`Remark 2.3 turns a small MSE into a small parameter error when B = 𝕏<sup>⊤</sup>𝕏/<i>n</i> is well conditioned. Here <i>n</i> = ${Rm.n}, <i>d</i> = ${Rm.d}, independent columns, averages over 4000 noise draws: MSE ${fx(r(0).mse, 3)}, |θ̂ − θ*|² ${fx(r(0).est, 3)}, bound ${fx(r(0).bound, 3)}.`, nx(L, 0));
    s.step(`Correlate the columns with ρ = 0.5. The MSE hardly moves, ${fx(r(1).mse, 3)}, since its mean is σ²<i>d</i>/<i>n</i> = 0.05 whatever ρ is; the smallest eigenvalue of B falls to ${fx(r(1).lmin, 3)} and |θ̂ − θ*|² rises to ${fx(r(1).est, 3)}.`, nx(L, 1));
    s.step(`At ρ = 0.9, λ<sub>min</sub> = ${fx(r(2).lmin, 3)}. The ellipse of parameters that predict equally well stretches along the direction B barely sees, and |θ̂ − θ*|² = ${fx(r(2).est, 3)} stays under the bound ${fx(r(2).bound, 3)}.`, nx(L, 2));
    s.step(`At ρ = 0.99 the prediction error is still ${fx(r(3).mse, 3)} while |θ̂ − θ*|² = ${fx(r(3).est, 2)}, matching σ² tr(B<sup>−1</sup>)/<i>n</i> = ${fx(r(3).exact, 2)}. Remark 2.3 holds draw by draw, and it is no help here: a small MSE alone says little about θ̂ − θ*.`, nx(L, 3));
    s.done();
  }

  // ================================================================== Scene 6: l1-constrained least squares and the elbow
  function sceneL1() {
    const s = new Scene('#s-l1');
    const B = D.l1, Pg = B.poly, cols = Pg.cols, pts = cols.concat(cols.map(c => [-c[0], -c[1]]));
    const cx = 215, cy = 260, sc = 118;
    const toS = v => [cx + sc * v[0], cy - sc * v[1]];
    const ang = 0.62, e = [Math.cos(ang), Math.sin(ang)];
    const proj = pts.map(v => v[0] * e[0] + v[1] * e[1]), jmax = proj.indexOf(Math.max(...proj));
    const Q = axes({ x: 520, y: 50, w: 400, h: 330, xr: [3, 1280], yr: [0.02, 2], logx: true, logy: true, xt: [3, 10, 40, 160, 640], yt: [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2], xlab: 'dimension d (n = 100)', ylab: 'average MSE', ylabDx: 50, fy: v => String(v) });
    const L = layer(s, (ctx, p) => {
      seg(ctx, cx - 200, cy, cx + 200, cy, C.GREY_D, { width: 1 }); seg(ctx, cx, cy - 200, cx, cy + 200, C.GREY_D, { width: 1 });
      poly(ctx, Pg.hull.map(i => toS(pts[i])), C.GREY_A, { fill: C.GREY_D, alpha: 0.4, width: 2 });
      pts.forEach((v, i) => {
        const j = i % 5, w = toS(v), inside = Pg.inside.includes(j);
        const pt = (col, a) => fade(ctx, a, () => {
          dot(ctx, w[0], w[1], col, inside ? 5.5 : 4.5);
          if (i < 5) tx(ctx, `𝕏_{${j + 1}}`, w[0] + 22 * v[0] / Math.hypot(...v), w[1] - 22 * v[1] / Math.hypot(...v), { size: 14, color: col });
        });
        pt(C.WHITE, 1); if (inside) pt(K.focus, G(p, 1));
      });
      tx(ctx, '𝕏B_{1} = conv{±𝕏_{1}, …, ±𝕏_{5}} ⊂ ℝ^{2}', cx, 40, { size: 14.5, color: C.GREY_A });
      fade(ctx, G(p, 2), () => {
        const v = pts[jmax], w = toS(v);
        vec(ctx, cx, cy, cx + 95 * e[0], cy - 95 * e[1], K.noise, { width: 2.6 });
        tx(ctx, 'ε', cx + 104 * e[0] + 6, cy - 104 * e[1], { size: 16, color: K.noise, align: 'left' });
        const nrm = [-e[1], e[0]];
        seg(ctx, w[0] - 105 * nrm[0], w[1] + 105 * nrm[1], w[0] + 105 * nrm[0], w[1] - 105 * nrm[1], K.noise, { width: 1.6, dash: [6, 4] });
        ring(ctx, w[0], w[1], 11, K.focus);
        tx(ctx, 'the sup of ε^{⊤}v is at a vertex', cx, 486, { size: 14, color: K.focus });
      });
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        fn(ctx, Q, d => Math.min(d, 100) / 100, K.bound, { width: 2.4, n: 300 });
        B.rows.forEach(r => dot(ctx, Q.X(r.d), Q.Y(r.ls), C.GREY_B, 4));
      });
      fade(ctx, G(p, 4), () => {
        fn(ctx, Q, d => Math.sqrt(Math.log(d) / 100), K.bound, { width: 2.4, dash: [7, 5], a: 3, n: 200 });
        polyline(ctx, Q, B.rows.map(r => [r.d, r.l1]), K.err, { width: 2.2, dots: true, r: 4.5, u: R(p, 3, 4) });
        ring(ctx, Q.X(10), Q.Y(0.1), 12, K.focus);
        tx(ctx, 'ring: r = √n = 10', Q.X(8.5), Q.Y(0.031), { size: 14, color: K.focus, align: 'left' });
      });
      fade(ctx, G(p, 3), () => legendF(ctx, 530, 445, [['σ^{2} r/n, r = min(d, n)', K.bound], ['least squares, measured', C.GREY_B, 'dot'],
        on(G(p, 4), ['σ√((log d)/n)', K.bound, [7, 5]]), on(G(p, 4), ['least squares on B_{1}, measured', K.err, 'dot'])], { lh: 22, size: 13.5 }));
    }, { st: 0 });
    const r = d => B.rows.find(w => w.d === d);
    s.step(`Constrained least squares over the ℓ<sub>1</sub> ball B<sub>1</sub>. The image 𝕏B<sub>1</sub> is a polytope whose vertices are among the ±𝕏<sub><i>j</i></sub>. Drawn in ℝ² with five columns, normalised as Theorem 2.4 asks.`, nx(L, 0));
    s.step(`Not every column is a vertex: the short <span class="c-a">column 𝕏<sub>${Pg.inside[0] + 1}</sub></span> sits inside, as the notes warn when they say the set of ±𝕏<sub><i>j</i></sub> may be a strict superset of the vertices.`, nx(L, 1));
    s.step(`The proof needs sup over 𝕏B<sub>1</sub> of ε<sup>⊤</sup><i>v</i>. A linear function on a polytope peaks at a vertex, so the sup is the largest of 2<i>d</i> sub-Gaussian variables ±ε<sup>⊤</sup>𝕏<sub><i>j</i></sub>, of order σ√(2<i>n</i> log 2<i>d</i>) by Theorem 1.16.`, nx(L, 2));
    s.step(`Now measured, with <i>n</i> = 100, σ = 1 and θ* = (0.5, −0.3, 0.2, 0, …) ∈ B<sub>1</sub>, one Gaussian design per <i>d</i> and ${B.reps} noise draws. Unconstrained least squares follows <span class="c-r">σ²<i>r</i>/<i>n</i></span> with <i>r</i> = min(<i>d</i>, <i>n</i>): ${fx(r(10).ls, 3)} at <i>d</i> = 10, ${fx(r(1280).ls, 3)} once <i>d</i> ≥ <i>n</i>.`, nx(L, 3));
    s.step(`The <span class="c-bad">constrained estimator</span> tracks σ²<i>r</i>/<i>n</i> for small <i>d</i> and then bends: ${fx(r(40).l1, 3)} at <i>d</i> = 40 and ${fx(r(1280).l1, 3)} at <i>d</i> = 1280, nearly flat, like σ√((log <i>d</i>)/<i>n</i>). That is the notes' elbow, the minimum of the two rates. They place it at <i>r</i> ≃ √<i>n</i> = 10; with the logarithm the two gold curves cross at <i>d</i> ≈ 17.`, nx(L, 4));
    s.done();
  }

  // ================================================================== Scene 7: l0-constrained least squares
  function sceneL0() {
    const s = new Scene('#s-l0');
    const Z = D.l0, rw = Z.rows, sg = D.l0s.rows, dd = 16, cs = 15, gx = 60, gy = 90;
    const Q = axes({ x: 470, y: 50, w: 440, h: 330, xr: [4, 128], yr: [0, 0.4], logx: true, xt: [4, 8, 16, 32, 64, 128], yt: [0, 0.1, 0.2, 0.3, 0.4], xlab: 'dimension d (n = 50, k = 2)', ylab: 'average MSE', ylabDx: 46, fy: v => fx(v, 1) });
    const L = layer(s, (ctx, p) => {
      tx(ctx, `all C(${dd}, 2) = ${dd * (dd - 1) / 2} supports of size 2 when d = ${dd}`, gx + dd * cs / 2, gy - 34, { size: 14.5, color: C.GREY_A });
      for (let i = 0; i < dd; i++) for (let j = i + 1; j < dd; j++) {
        const tru = i === 0 && j === 1;
        ctx.save(); ctx.globalAlpha *= tru ? 0.95 : 0.35; ctx.fillStyle = tru ? K.truth : K.size;
        ctx.fillRect(gx + j * cs, gy + i * cs, cs - 2, cs - 2); ctx.restore();
      }
      tx(ctx, 'true support {1, 2}', gx, gy + 9 * cs, { size: 14, color: K.truth, align: 'left' });
      seg(ctx, gx + cs + 6, gy + cs + 2, gx + cs + 6, gy + 8.3 * cs, K.truth, { width: 1.2 });
      tx(ctx, 'row i, column j: the support {i, j}', gx + dd * cs / 2, gy + dd * cs + 22, { size: 13.5, color: C.GREY_B });
      fade(ctx, G(p, 4), () => facts(ctx, 40, 380, 370, [
        ['Corollary 2.9, d = 128', `${fx(rw[5].book, 1)}`, K.bound], ['measured, d = 128', fx(rw[5].best, 3), K.err],
        ['ratio', `${fx(rw[5].book / rw[5].best, 0)}`, C.WHITE]], { title: 'H + 32σ^{2}/n against the measurement', size: 14 }));
      fade(ctx, G(p, 1), () => {
        Q.draw(ctx);
        seg(ctx, Q.X(4), Q.Y(2 / 50), Q.X(128), Q.Y(2 / 50), K.truth, { width: 2.4, dash: [8, 5] });
        rw.forEach(r => dot(ctx, Q.X(r.d), Q.Y(r.oracle), K.truth, 4));
      });
      fade(ctx, G(p, 2), () => {
        polyline(ctx, Q, rw.map(r => [r.d, r.best]), K.err, { width: 2.4, dots: true, r: 4.5, u: R(p, 1, 2) });
        rw.forEach((r, i) => tx(ctx, pct(r.hit), Q.X(r.d) + (i ? 0 : 18), Q.Y(r.best) - (i ? 18 : 34), { size: 13, color: C.GREY_B }));
      });
      fade(ctx, G(p, 3), () => fn(ctx, Q, d => 2 * Math.log(Math.E * d / 2) / 50, K.bound, { width: 2.4, a: 4, b: 128 }));
      fade(ctx, G(p, 5), () => polyline(ctx, Q, sg.map(r => [r.d, r.strong]), K.focus, { width: 2.2, dots: true, r: 4 }));
      fade(ctx, G(p, 1), () => legendF(ctx, 480, 440, [['oracle: least squares on {1, 2}, σ^{2}k/n', K.truth, [8, 5]],
        on(G(p, 2), ['best subset, θ* = (0.3, −0.3, 0, …); how often it finds {1, 2}', K.err, 'dot']), on(G(p, 3), ['σ^{2}k log(ed/k)/n', K.bound]),
        on(G(p, 5), ['best subset, θ* = (1, −1, 0, …)', K.focus, 'dot'])], { lh: 23, size: 13.5 }));
    }, { st: 0 });
    s.step(`The ℓ<sub>0</sub>-constrained estimator θ̂<sup>ls</sup><sub>B<sub>0</sub>(<i>k</i>)</sub> fits least squares on every support of size <i>k</i> and keeps the best: C(<i>d</i>, <i>k</i>) fits, exponential in <i>k</i>. With <i>d</i> = 16 and <i>k</i> = 2 there are already 120.`, nx(L, 0));
    s.step(`A benchmark first: the oracle that knows the support has 𝔼 MSE = σ²<i>k</i>/<i>n</i> = 0.04 by Theorem 2.2 with <i>r</i> = <i>k</i>, whatever <i>d</i> is. Measured with σ = 1, one Gaussian design per <i>d</i> and ${Z.reps} noise draws: ${fx(rw[0].oracle, 3)} to ${fx(rw[5].oracle, 3)}.`, nx(L, 1));
    s.step(`Best subset must also find the support. With a weak signal θ* = (0.3, −0.3, 0, …) it finds {1, 2} in ${pct(rw[0].hit)} of draws at <i>d</i> = 4 and ${pct(rw[5].hit)} at <i>d</i> = 128, and its MSE grows from ${fx(rw[0].best, 3)} to ${fx(rw[5].best, 3)}: the more supports to choose from, the better some wrong one fits the noise.`, nx(L, 2));
    s.step(`Corollary 2.9 predicts growth like <span class="c-r">σ²<i>k</i> log(<i>ed</i>/<i>k</i>)/<i>n</i></span>: the price of knowing only the size of the support is a logarithmic factor. The measured MSE is ${fx(Math.min(...Z.ratio), 2)} to ${fx(Math.max(...Z.ratio), 2)} times that curve across the sweep.`, nx(L, 3));
    s.step(`The constants of the proof are generous. Corollary 2.9 integrates the tail (2.6), with its 6<sup>2<i>k</i></sup> net points and the 32σ² in the exponent, and gives 𝔼 MSE ≤ <i>H</i> + 32σ²/<i>n</i> = ${fx(rw[5].book, 1)} at <i>d</i> = 128, ${fx(rw[5].book / rw[5].best, 0)} times the measured ${fx(rw[5].best, 3)}.`, nx(L, 4));
    s.step(`The logarithm is a worst-case price, paid when the signal is hard to find. With θ* = (1, −1, 0, …) best subset finds {1, 2} in at least ${pct(Math.min(...sg.map(r => r.stronghit)), 1)} of ${D.l0s.reps} draws (a new design each) at every <i>d</i>, and its <span class="c-a">MSE</span> stays between ${fx(Math.min(...sg.map(r => r.strong)), 3)} and ${fx(Math.max(...sg.map(r => r.strong)), 3)}, about the oracle's 0.04.`, nx(L, 5));
    s.done();
  }

  // ================================================================== Scene 8: Lemma 2.7
  function sceneLemma() {
    const s = new Scene('#s-lemma');
    const Z = D.l0, N = 50;
    const P = axes({ x: 90, y: 50, w: 470, h: 360, xr: [0, 50], yr: [0, 52], xt: [0, 10, 20, 30, 40, 50], yt: [0, 10, 20, 30, 40, 50], xlab: 'k (n = 50)', ylab: 'logarithm', ylabDx: 40 });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      const pts = []; for (let k = 1; k <= N; k++) pts.push([k, lchoose(N, k)]);
      polyline(ctx, P, pts, K.size, { width: 2.6, dots: true, r: 2.6 });
      fade(ctx, G(p, 1), () => fn(ctx, P, k => k * Math.log(Math.E * N / k), K.bound, { width: 2.6, a: 1, b: 50, u: R(p, 0, 1) }));
      fade(ctx, G(p, 2), () => {
        const k = 5; ring(ctx, P.X(k), P.Y(lchoose(N, k)), 9, K.focus); ring(ctx, P.X(k), P.Y(k * Math.log(Math.E * N / k)), 9, K.focus);
        fn(ctx, P, k => k * Math.log(N / k), C.GREY_B, { width: 1.8, dash: [6, 4], a: 1, b: 50 });
      });
      legendF(ctx, 600, 70, [['log C(n, k)', K.size, 'dot'], on(G(p, 1), ['k log(en/k), Lemma 2.7', K.bound]), on(G(p, 2), ['k log(n/k), a lower bound', C.GREY_B, [6, 4]])], { lh: 26, size: 14 });
      fade(ctx, G(p, 2), () => facts(ctx, 600, 170, 320, Z.lemma.map(w => [`n = ${w.n}, k = ${w.k}`, `${fx(w.logC, 2)} ≤ ${fx(w.bound, 2)}`, K.size]), { title: 'log C(n, k) ≤ k log(en/k), checked', size: 14 }));
    }, { st: 0 });
    s.step(`How large is log C(<i>d</i>, 2<i>k</i>), the price of the union bound in Theorem 2.6? The <span class="c-n">dots</span> are log C(50, <i>k</i>) for <i>k</i> = 1, …, 50: they rise, peak at <i>k</i> = 25 and fall back to 0.`, nx(L, 0));
    s.step(`Lemma 2.7 bounds them by <span class="c-r"><i>k</i> log(<i>en</i>/<i>k</i>)</span>. The induction in the notes multiplies C(<i>n</i>, <i>k</i>) by (<i>n</i> − <i>k</i>)/(<i>k</i> + 1) ≤ <i>n</i>/(<i>k</i> + 1) and uses (1 + 1/<i>k</i>)<sup><i>k</i></sup> ≤ <i>e</i>.`, nx(L, 1));
    s.step(`The bound is tight up to the <i>e</i>: since C(<i>n</i>, <i>k</i>) ≥ (<i>n</i>/<i>k</i>)<sup><i>k</i></sup>, the logarithm lies between <i>k</i> log(<i>n</i>/<i>k</i>) and <i>k</i> log(<i>en</i>/<i>k</i>), which differ by <i>k</i>. At the <span class="c-a">ringed</span> <i>k</i> = 5 the lemma reads ${fx(lchoose(N, 5), 2)} ≤ ${fx(5 * Math.log(Math.E * N / 5), 2)}. So in Theorem 2.6 log C(<i>d</i>, 2<i>k</i>) is of the order of 2<i>k</i> log(<i>ed</i>/2<i>k</i>) when <i>k</i> is small against <i>d</i>: an unknown support costs a logarithm per nonzero coordinate.`, nx(L, 2));
    s.done();
  }

  // ================================================================== Scene 9: Figure 2.2, the thresholding maps
  function sceneFig22() {
    const s = new Scene('#s-fig22');
    const mk = x0 => axes({ x: x0, y: 70, w: 320, h: 320, xr: [-2, 2], yr: [-2, 2], xt: [-2, -1, 0, 1, 2], yt: [-2, -1, 0, 1, 2], xlab: 'y_{j}', ylab: 'estimate', ylabDx: 34, zero: false });
    const A = mk(110), B = mk(560), t2 = 0.5;           // 2 tau = 1, as in the notes
    const hrd = y => (Math.abs(y) > 2 * t2 ? y : 0), sft = y => Math.sign(y) * Math.max(Math.abs(y) - 2 * t2, 0);
    const L = layer(s, (ctx, p) => {
      [A, B].forEach((P, i) => {
        P.draw(ctx);
        fn(ctx, P, y => y, C.GREY_C, { width: 1.4, dash: [5, 5] });
        tx(ctx, i ? 'Soft' : 'Hard', P.x + P.w / 2, P.y - 26, { size: 16, color: K.est, bold: true });
        P.clip(ctx, () => { ctx.save(); ctx.globalAlpha *= 0.12; ctx.fillStyle = K.dial; ctx.fillRect(P.X(-1), P.y, P.X(1) - P.X(-1), P.h); ctx.restore(); });
      });
      fn(ctx, A, hrd, K.est, { width: 3, a: -2, b: -1.0001, n: 60 }); fn(ctx, A, hrd, K.est, { width: 3, a: -1, b: 1, n: 60 }); fn(ctx, A, hrd, K.est, { width: 3, a: 1.0001, b: 2, n: 60 });
      fade(ctx, G(p, 0.999), () => { seg(ctx, A.X(-1), A.Y(-1), A.X(-1), A.Y(0), K.est, { width: 1.4, dash: [3, 3] }); seg(ctx, A.X(1), A.Y(0), A.X(1), A.Y(1), K.est, { width: 1.4, dash: [3, 3] }); });
      fade(ctx, G(p, 1), () => fn(ctx, B, sft, K.est, { width: 3, u: R(p, 0, 1) }));
      tx(ctx, '−2τ', A.X(-1), A.Y(-2) - 14, { size: 14, color: K.dial }); tx(ctx, '2τ', A.X(1), A.Y(-2) - 14, { size: 14, color: K.dial });
      fade(ctx, G(p, 1), () => { tx(ctx, '−2τ', B.X(-1), B.Y(-2) - 14, { size: 14, color: K.dial }); tx(ctx, '2τ', B.X(1), B.Y(-2) - 14, { size: 14, color: K.dial }); });
      fade(ctx, Bt(p, 2, 2), () => {
        const y = -1.8 + 3.6 * R(p, 1.15, 2);
        [[A, hrd], [B, sft]].forEach(([P, g]) => { seg(ctx, P.X(y), P.Y(-2), P.X(y), P.Y(g(y)), K.obs, { width: 1.4, dash: [4, 3] }); dot(ctx, P.X(y), P.Y(g(y)), K.focus, 6); });
      });
      fade(ctx, G(p, 3), () => {
        brace(ctx, B.X(1.6) + 6, B.Y(1.6), B.Y(sft(1.6)), K.err, 'bias 2τ', { size: 14 });
        brace(ctx, A.X(1) + 6, A.Y(1), A.Y(0), K.err, 'jump 2τ', { size: 14 });
      });
    }, { st: 0 });
    s.step(`Figure 2.2 of the notes, redrawn with 2τ = 1. Hard thresholding keeps <i>y<sub>j</sub></i> when |<i>y<sub>j</sub></i>| &gt; 2τ and returns 0 inside the <span class="c-u">band</span>: the map jumps at ±2τ. The dashed diagonal is least squares, θ̂ = <i>y</i>.`, nx(L, 0));
    s.step(`Soft thresholding, θ̂<sub><i>j</i></sub> = (1 − 2τ/|<i>y<sub>j</sub></i>|)<sub>+</sub><i>y<sub>j</sub></i>, also kills the band but then shifts every survivor toward 0 by 2τ. It is continuous.`, nx(L, 1));
    s.step(`Run an observation <i>y<sub>j</sub></i> from −1.8 to 1.8 through both maps. Inside the band both return 0; outside, hard returns <i>y<sub>j</sub></i> itself and soft returns <i>y<sub>j</sub></i> ∓ 2τ.`, nx(L, 2, 2.4));
    s.step(`The two prices: soft thresholding pays a <span class="c-bad">bias of 2τ</span> on every large coordinate, and hard thresholding is discontinuous, so a coordinate near ±2τ can flip between 0 and about ±2τ. Problem 2.5 shows both are penalised least squares.`, nx(L, 3));
    s.done();
  }

  // ================================================================== Scene 10: Theorem 2.11, hard thresholding on the event A
  function sceneSeq() {
    const s = new Scene('#s-seq');
    const Z = D.seq, O = Z.one, tau = Z.tau, d = Z.d;
    const P = axes({ x: 80, y: 40, w: 600, h: 400, xr: [0, d + 1], yr: [-2.7, 2.7], xt: [1, 25, 50, 75, 100], yt: [-2, -1, 0, 1, 2], xlab: 'coordinate j', ylab: 'value', zero: true });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      fade(ctx, G(p, 2), () => P.clip(ctx, () => { ctx.save(); ctx.globalAlpha *= 0.25; ctx.fillStyle = K.noise; ctx.fillRect(P.x, P.Y(tau), P.w, P.Y(-tau) - P.Y(tau)); ctx.restore(); }));
      fade(ctx, G(p, 3), () => [2 * tau, -2 * tau, 3 * tau, -3 * tau].forEach((v, i) => seg(ctx, P.x, P.Y(v), P.x + P.w, P.Y(v), i < 2 ? K.dial : C.GREY_B, { width: 1.6, dash: [7, 5] })));
      O.theta.forEach((v, j) => { if (v !== 0) { seg(ctx, P.X(j + 1), P.Y(0), P.X(j + 1), P.Y(v), K.truth, { width: 2.4 }); dot(ctx, P.X(j + 1), P.Y(v), K.truth, 4.5); } });
      fade(ctx, G(p, 1), () => O.y.forEach((v, j) => dot(ctx, P.X(j + 1), P.Y(v), K.obs, 2.8)));
      fade(ctx, G(p, 3), () => O.hard.forEach((v, j) => { if (v !== 0) ring(ctx, P.X(j + 1), P.Y(v), 7, K.est, 2.2); }));
      fade(ctx, G(p, 2), () => tx(ctx, '±τ', P.x + P.w + 6, P.Y(tau), { size: 14, color: K.noise, align: 'left' }));
      fade(ctx, G(p, 3), () => { tx(ctx, '±2τ', P.x + P.w + 6, P.Y(2 * tau), { size: 14, color: K.dial, align: 'left' }); tx(ctx, '±3τ', P.x + P.w + 6, P.Y(3 * tau), { size: 14, color: C.GREY_B, align: 'left' }); });
      const items = [['d, n, k', `${d}, ${Z.n}, ${Z.k}`, K.size], ['τ of (2.11), δ = 0.05', fx(tau, 3), K.dial],
        on(G(p, 2), ['max_{j} |ξ_{j}| (event A: ≤ τ)', fx(O.maxxi, 3), K.noise]),
        on(G(p, 3), ['support recovered', O.supp_ok ? 'yes' : 'no', K.est]),
        on(G(p, 4), ['|θ̂^{hrd} − θ*|^{2}_{2}', fx(O.err_h, 3), K.err]),
        on(G(p, 4), ['|θ̂^{sft} − θ*|^{2}_{2}', fx(O.err_s, 3), K.err]),
        on(G(p, 4), ['|y − θ*|^{2}_{2} (least squares)', fx(O.err_ls, 3), K.err])];
      factsF(ctx, 720, 50, 225, items, { title: 'this draw', size: 13.5, lh: 24 });
      legendF(ctx, 730, 300, [['θ*', K.truth, 'dot'], on(G(p, 1), ['y = θ* + ξ', K.obs, 'dot']), on(G(p, 3), ['θ̂^{hrd}', K.est, 'ring'])], { lh: 24, size: 14 });
    }, { st: 0 });
    s.step(`The sequence model <i>y</i> = θ* + ξ with ξ<sub><i>j</i></sub> ∼ N(0, σ²/<i>n</i>), which least squares under ORT reduces to. Here <i>d</i> = ${d}, σ²/<i>n</i> = 0.01, and θ* has <i>k</i> = ${Z.k} <span class="c-t">nonzero coordinates</span>, each above 3τ in absolute value.`, nx(L, 0));
    s.step(`The <span class="c-e">observations</span>: ${d} noisy coordinates. Least squares keeps them all and pays |ξ|² ≈ σ²<i>d</i>/<i>n</i> = 1 (this draw: ${fx(O.err_ls, 3)}), most of it on the ${d - Z.k} coordinates that are truly zero.`, nx(L, 1));
    s.step(`The event A = {max<sub><i>j</i></sub>|ξ<sub><i>j</i></sub>| ≤ τ} with τ = σ√(2 log(2<i>d</i>/δ)/<i>n</i>) = ${fx(tau, 3)} has probability at least 1 − δ by Theorem 1.14. In this draw the largest noise is ${fx(O.maxxi, 3)}, so every zero coordinate stays inside the <span class="c-pi">band ±τ</span>. Over ${Z.reps} draws A held in ${pct(Z.pA, 2)} of them.`, nx(L, 2));
    s.step(`Threshold at <span class="c-u">2τ</span> = ${fx(2 * tau, 3)}. On A a zero coordinate cannot pass, and a coordinate with |θ*<sub><i>j</i></sub>| &gt; 3τ cannot fall below, so the <span class="c-q">estimate</span> has exactly the true support: Theorem 2.11 (ii). Over the ${Z.reps} draws the support was recovered in ${pct(Z.supp, 2)}.`, nx(L, 3));
    s.step(`Errors: hard ${fx(O.err_h, 3)}, least squares ${fx(O.err_ls, 3)}, soft ${fx(O.err_s, 3)}. On average, hard ${fx(Z.Eh, 3)} ≈ σ²<i>k</i>/<i>n</i>, the oracle's error, against the bound 16<i>k</i>τ² = ${fx(Z.b16, 1)} of (i). Soft, at the same threshold 2τ, pays about (2τ)² on each of the ${Z.k} survivors, ${fx(Z.Es, 2)} on average in total.`, nx(L, 4));
    s.done();
  }

  // ================================================================== Scene 11: thresholding risk against amplitude and sparsity
  function sceneThr() {
    const s = new Scene('#s-thr');
    const Z = D.thr, tau = Z.tau;
    const A = axes({ x: 80, y: 50, w: 360, h: 340, xr: [0, 6], yr: [0, 72], xt: [0, 1, 2, 3, 4, 5, 6], yt: [0, 10, 20, 30, 40, 50, 60, 70], xlab: 'amplitude a / τ of the k = 20 nonzero coordinates', ylab: 'average squared error', ylabDx: 40 });
    const B = axes({ x: 560, y: 50, w: 360, h: 340, xr: [1, 1000], yr: [0.005, 5000], logx: true, logy: true, xt: [1, 10, 100, 1000], yt: [0.01, 0.1, 1, 10, 100, 1000], xlab: 'sparsity k (amplitude 6τ)', ylab: 'average squared error', ylabDx: 52, fy: v => String(v) });
    const T2 = D.thr2, E = axes({ x: 560, y: 50, w: 360, h: 340, xr: [0, 6], yr: [0, 1.3], xt: [0, 1, 2, 3, 4, 5, 6], yt: [0, 0.2, 0.4, 0.6, 0.8, 1, 1.2], xlab: 'amplitude a / τ (k = 20)', ylab: 'exact risk, best threshold', ylabDx: 46, fy: v => fx(v, 1) });
    const L = layer(s, (ctx, p) => {
      A.draw(ctx);
      seg(ctx, A.X(0), A.Y(Z.ls), A.X(6), A.Y(Z.ls), C.GREY_B, { width: 2, dash: [6, 4] });
      tx(ctx, `least squares σ^{2}d/n = ${fx(Z.ls, 0)}`, A.X(6) - 4, A.Y(Z.ls) - 14, { size: 13.5, color: C.GREY_B, align: 'right' });
      polyline(ctx, A, Z.amp.map(w => [w.a / tau, w.hard]), K.err, { width: 2.6, dots: true, r: 3, u: R(p, -1, 0) + 1 });
      fade(ctx, G(p, 1), () => polyline(ctx, A, Z.amp.map(w => [w.a / tau, w.soft]), K.est, { width: 2.6, dots: true, r: 3, u: R(p, 0, 1) }));
      fade(ctx, G(p, 2), () => {
        polyline(ctx, A, Z.amp.map(w => [w.a / tau, w.bound]), K.bound, { width: 2.4 });
        seg(ctx, A.X(2), A.y, A.X(2), A.y + A.h, K.dial, { width: 1.4, dash: [5, 4] });
        tx(ctx, '2τ', A.X(2) + 4, A.y + 10, { size: 14, color: K.dial, align: 'left' });
        tx(ctx, `16k min(a^{2}, τ^{2}) reaches ${fx(16 * Z.k * tau * tau, 1)}`, A.X(1.2), A.y - 14, { size: 13.5, color: K.bound, align: 'left' });
      });
      legendF(ctx, 90, 455, [['hard thresholding at 2τ', K.err, 'dot'], on(G(p, 1), ['soft thresholding at 2τ', K.est, 'dot'])], { lh: 24, size: 13.5 });
      fade(ctx, late(G(p, 4)), () => {
        E.draw(ctx);
        polyline(ctx, E, T2.rows.map(w => [w.m, w.h]), K.err, { width: 2.6 });
        polyline(ctx, E, T2.rows.map(w => [w.m, w.s]), K.est, { width: 2.6 });
        legend(ctx, 570, 455, [['hard, its best threshold for each a', K.err], ['soft, its best threshold for each a', K.est]], { lh: 22, size: 13.5 });
      });
      fade(ctx, p.st < 3 ? G(p, 3) : late(W(p, 3)), () => {
        B.draw(ctx);
        fn(ctx, B, x => Z.ls, C.GREY_B, { width: 2, dash: [6, 4] });
        polyline(ctx, B, Z.spars.map(w => [w.k, w.hard]), K.err, { width: 2.4, dots: true, r: 3.5 });
        polyline(ctx, B, Z.spars.map(w => [w.k, w.soft]), K.est, { width: 2.4, dots: true, r: 3.5 });
        polyline(ctx, B, Z.spars.map(w => [w.k, w.bound]), K.bound, { width: 2.2 });
        polyline(ctx, B, Z.spars.map(w => [w.k, w.k * 0.01]), K.truth, { width: 1.8, dash: [6, 4] });
        legend(ctx, 570, 445, [['16kτ^{2}, Theorem 2.11 (i)', K.bound], ['σ^{2}k/n, the oracle', K.truth, [6, 4]]], { lh: 22, size: 13.5 });
      });
    }, { st: 0 });
    const pk = Z.peak;
    s.step(`Risk of thresholding in the sequence model, <i>d</i> = ${Z.d}, σ²/<i>n</i> = 0.01, threshold 2τ = ${fx(2 * tau, 3)}, averaged over ${Z.reps} draws. Put <i>k</i> = 20 coordinates at amplitude <i>a</i> and slide <i>a</i>. <span class="c-bad">Hard thresholding</span> is perfect at <i>a</i> = 0 and nearly so for large <i>a</i>, and worst at <i>a</i> = ${fx(pk.a / tau, 1)}τ with error ${fx(pk.hard, 1)}, more than least squares' ${fx(Z.ls, 0)}.`, nx(L, 0));
    s.step(`<span class="c-q">Soft thresholding</span> never jumps, but at this same threshold that does not help: its error is not visibly below hard's at any amplitude, and it keeps growing, to about <i>k</i>(2τ)² for large <i>a</i>: ${fx(Z.amp[Z.amp.length - 1].soft, 1)} at <i>a</i> = 6τ against hard's ${fx(Z.amp[Z.amp.length - 1].hard, 2)}.`, nx(L, 1));
    s.step(`The proof of Theorem 2.11 bounds each coordinate's error by 4 min(|θ*<sub><i>j</i></sub>|, τ), so on A the total is at most <span class="c-r">16 Σ min(θ*<sub><i>j</i></sub>², τ²)</span>, the gold curve. It is far above the measurement and has the right shape: small coordinates cost their own size, large ones cost τ².`, nx(L, 2));
    s.step(`Against <i>k</i> at amplitude 6τ, hard thresholding follows the oracle <span class="c-t">σ²<i>k</i>/<i>n</i></span> (${fx(Z.spars[4].hard, 3)} at <i>k</i> = 20) and beats least squares' ${fx(Z.ls, 0)} until <i>k</i> = <i>d</i>. The bound's shape <i>k</i> log(2<i>d</i>/δ)/<i>n</i> adapts to the unknown <i>k</i>: no one told the estimator how sparse θ* is.`, nx(L, 3));
    const t2 = m => T2.rows.find(w => w.m === m);
    s.step(`One shared threshold is not a fair contest. Give each rule its own best threshold at every amplitude, which needs <i>a</i> and is no estimator: now <span class="c-q">soft</span> has the smaller risk up to <i>a</i> = ${fx(T2.last_soft, 1)}τ (${fx(t2(0.5).s, 2)} against ${fx(t2(0.5).h, 2)} at 0.5τ) and <span class="c-bad">hard</span> beyond it (${fx(t2(6).h, 2)} against ${fx(t2(6).s, 2)} at 6τ). Both are far below least squares' ${fx(Z.ls, 0)}.`, nx(L, 4));
    s.done();
  }

  // ================================================================== Scene 12: the BIC estimator
  function sceneBic() {
    const s = new Scene('#s-bic');
    const Z = D.bic, Rs = Z.res;
    const A = axes({ x: 90, y: 50, w: 340, h: 340, xr: [4, 40], yr: [1, 1e17], logy: true, xt: [4, 8, 16, 24, 32, 40], yt: [1, 1e4, 1e8, 1e12, 1e16], xlab: 'dimension d', ylab: 'count', ylabDx: 52, fy: v => sciC(v, 0) });
    const bars = [['oracle', Z.oracle, K.truth], ['BIC, τ^{2} of (2.14)', Rs.book.mse, K.err], ['Lasso, τ of (2.16)', Rs.lasso.mse, K.est], ['Lasso, best τ', Rs.lassobest.mse, K.est], ['BIC, τ^{2} = 2 log(ed)/n', Rs.small.mse, K.err]];
    const bw0 = [1, 1, 2, 2, 3];
    const L = layer(s, (ctx, p) => {
      A.draw(ctx);
      const cnt = Z.count;
      polyline(ctx, A, cnt.map(w => [w.d, w.subsets]), K.size, { width: 2.4, dots: true, r: 4 });
      fade(ctx, G(p, 1), () => {
        polyline(ctx, A, cnt.map(w => [w.d, w.work]), K.err, { width: 2.2, dots: true, r: 3.5 });
        polyline(ctx, A, cnt.map(w => [w.d, w.bound]), K.bound, { width: 2.2, dash: [6, 4] });
      });
      legendF(ctx, 100, 455, [['2^{d} supports', K.size, 'dot'], on(G(p, 1), ['Σ C(d, k) k^{3} = 2^{d−3}d^{2}(d + 3)', K.err, 'dot']), on(G(p, 1), ['d^{3}2^{d}, the notes’ count', K.bound, [6, 4]])], { lh: 22, size: 13.5 });
      fade(ctx, G(p, 1), () => {
        const bx = 520, by = 70, bh = 290, bw = 70, mx = 2.2;
        seg(ctx, bx, by + bh, bx + 5 * (bw + 14) + 10, by + bh, C.GREY_C, { width: 1.3 });
        bars.forEach((b, i) => fade(ctx, G(p, bw0[i]), () => {
          const x = bx + 10 + i * (bw + 14), h = bh * Math.min(b[1], mx) / mx;
          ctx.save(); ctx.globalAlpha *= 0.75; ctx.fillStyle = b[2]; ctx.fillRect(x, by + bh - h, bw, h); ctx.restore();
          tx(ctx, fx(b[1], 3), x + bw / 2, by + bh - h - 14, { size: 14, color: b[2] });
          F.wrap(ctx, b[0], x - 5, by + bh + 18, bw + 10, { size: 13, color: C.GREY_A });
        }));
        tx(ctx, `average MSE, n = ${Z.n}, d = ${Z.d}, k = ${Z.k}, ${Z.reps} draws`, bx + 220, by - 20, { size: 14, color: C.GREY_A });
      });
      fade(ctx, G(p, 3), () => facts(ctx, 520, 452, 410, [['Theorem 2.14’s bound, δ = 0.05', fx(Z.bound, 1), K.bound], ['measured BIC (2.14)', fx(Rs.book.mse, 3), K.err]], { size: 14, lh: 22 }));
    }, { st: 0 });
    s.step(`The BIC estimator penalises the number of nonzero coefficients, (1/<i>n</i>)|<i>Y</i> − 𝕏θ|² + τ²|θ|<sub>0</sub>. Remark 2.13: computing it means a least squares fit on every support, <span class="c-n">2<sup><i>d</i></sup></span> of them, with total work Σ C(<i>d</i>, <i>k</i>)<i>k</i>³. At <i>d</i> = 40 that is ${sciH(Z.count[5].work, 1)}.`, nx(L, 0));
    s.step(`The notes write the sum as <i>Cd</i>³2<sup><i>d</i></sup>; exactly it is 2<sup><i>d</i>−3</sup><i>d</i>²(<i>d</i> + 3), for large <i>d</i> an eighth of <i>d</i>³2<sup><i>d</i></sup>. At <i>d</i> = ${Z.d} brute force is easy, ${2 ** Z.d} supports. With τ² from (2.14), ${fx(Z.tau2, 2)}, BIC found the true support in ${pct(Rs.book.exact)} of ${Z.reps} draws and its MSE ${fx(Rs.book.mse, 3)} matches the <span class="c-t">oracle</span> σ²<i>k</i>/<i>n</i> = ${fx(Z.oracle, 3)}.`, nx(L, 1));
    s.step(`The <span class="c-q">Lasso</span> on the same data, with the τ of (2.16), has MSE ${fx(Rs.lasso.mse, 2)}: its ℓ<sub>1</sub> penalty shrinks the three large coefficients (2.5 in size). Theory chose that τ. With the best τ for these draws, ${fx(Z.taubest, 3)}, the MSE is ${fx(Rs.lassobest.mse, 3)}, still ${fx(Rs.lassobest.mse - Rs.book.mse, 3)} above BIC (standard error of the paired difference ${fx(Z.lbdse, 3)}).`, nx(L, 2));
    s.step(`Theorem 2.14 bounds the MSE by 224|θ*|<sub>0</sub>σ² log(<i>ed</i>)/<i>n</i> + 32σ² log(1/δ)/<i>n</i> = ${fx(Z.bound, 1)} here, about ${fx(Z.bound / Rs.book.mse, 0)} times the measured ${fx(Rs.book.mse, 3)}. The rate with no condition on 𝕏 is the point. BIC does well here because the coefficients are large: with ±1 coefficients the same τ² returned θ̂ = 0, or close to it. A smaller τ² = ${fx(Z.tau2s, 3)} picks ${fx(Rs.small.size, 2)} variables on average, MSE ${fx(Rs.small.mse, 3)}.`, nx(L, 3));
    s.done();
  }

  // ================================================================== Scene 13: the Lasso path
  function scenePath() {
    const s = new Scene('#s-path');
    const Z = D.lasso, al = Z.alphas, cf = Z.coefs, tmax = Z.tmax;
    const nullIn = al[al.findIndex((_, i) => cf.slice(3).some(c => Math.abs(c[i]) > 1e-9)) - 1];      // the first null coordinate leaves 0 at this knot
    const P = axes({ x: 90, y: 50, w: 560, h: 380, xr: [tmax * 1.04, 0], yr: [-1.2, 1.7], xt: [1.2, 1, 0.8, 0.6, 0.4, 0.2, 0], yt: [-1, -0.5, 0, 0.5, 1, 1.5], xlab: 'τ (decreasing to the right)', ylab: 'coefficient', zero: true, fx: v => fx(v, 1), fy: v => fx(v, 1) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      const tcut = p.st <= 0 ? tmax : p.st <= 1 ? lerp(tmax, 0.6, p.st) : p.st <= 2 ? lerp(0.6, 0, p.st - 1) : 0;
      cf.forEach((c, j) => {
        const pts = al.map((a, i) => [a, c[i]]).filter(q => q[0] >= tcut - 1e-12);
        const last = al.findIndex(a => a < tcut);
        if (last > 0) { const a0 = al[last - 1], a1 = al[last], u = (a0 - tcut) / (a0 - a1); pts.push([tcut, lerp(c[last - 1], c[last], u)]); }
        polyline(ctx, P, pts, j < 3 ? K.est : C.GREY_B, { width: j < 3 ? 2.8 : 1.6 });
      });
      fade(ctx, G(p, 1), () => al.forEach(a => fade(ctx, clamp((a - tcut) / 0.02 + 1), () => seg(ctx, P.X(a), P.Y(0) - 4, P.X(a), P.Y(0) + 4, K.size, { width: 2 }))));
      fade(ctx, G(p, 3), () => {
        seg(ctx, P.X(Z.tau), P.y, P.X(Z.tau), P.y + P.h, K.dial, { width: 2, dash: [6, 4] });
        tx(ctx, `τ = ${Z.tau}`, P.X(Z.tau) - 6, P.y + 12, { size: 14, color: K.dial, align: 'right' });
      });
      fade(ctx, G(p, 4), () => Z.ls.forEach((v, j) => dot(ctx, P.X(0), P.Y(v), K.focus, 4.5)));
      Z.theta.slice(0, 3).forEach(v => { seg(ctx, P.X(tmax * 1.04), P.Y(v), P.X(tmax * 0.98), P.Y(v), K.truth, { width: 3 }); });
      legendF(ctx, 690, 70, [['θ̂^{L}_{j}, j in the true support', K.est], ['the other seven coordinates', C.GREY_B], ['θ*_{j} (ticks at the left edge)', K.truth],
        on(G(p, 1), ['knots of the path', K.size]), on(G(p, 4), ['least squares at τ = 0', K.focus, 'dot'])], { lh: 26, size: 13.5 });
      fade(ctx, G(p, 3), () => facts(ctx, 690, 240, 250, [['scikit-learn α = τ vs CD', sciC(Z.diff, 0), K.est], ['KKT residual', sciC(Z.kkt, 0), K.est],
        ['ORT: Lasso vs soft at τ', sciC(Z.ort, 0), K.est], ['LARS knot vs Lasso', sciC(Z.pathchk, 0), K.est]], { title: 'checks, max |difference|', size: 13.5 }));
    }, { st: 0 });
    s.step(`The Lasso minimises (1/<i>n</i>)|<i>Y</i> − 𝕏θ|² + <span class="c-u">2τ</span>|θ|<sub>1</sub>. For τ ≥ |𝕏<sup>⊤</sup><i>Y</i>|<sub>∞</sub>/<i>n</i> = ${fx(tmax, 3)} the answer is θ̂ = 0. Here <i>n</i> = ${Z.n}, <i>d</i> = ${Z.d} and θ* = (1.5, −1, 0.7, 0, …).`, nx(L, 0));
    s.step(`Lower τ and the coordinate whose correlation with the residual first reaches τ enters. Between <span class="c-n">knots</span> the solution moves along a straight line: the path is piecewise linear in τ, which is what LARS exploits.`, nx(L, 1, 1.6));
    s.step(`Coordinate 1 (θ*<sub>1</sub> = 1.5) enters first, then coordinate 3 (0.7), then coordinate 2 (−1). The seven null coordinates enter only from τ = ${fx(nullIn, 3)} down, and none grows past ${fx(Math.max(...cf.slice(3).map(c => Math.max(...c.map(Math.abs)))), 2)} in size. The whole path has ${al.length} knots, computed by LARS in one pass.`, nx(L, 2, 1.8));
    s.step(`At a fixed <span class="c-u">τ</span> = ${Z.tau}, coordinate descent from scratch and scikit-learn's Lasso with α = τ agree to ${sciH(Z.diff, 0)}: scikit-learn minimises (1/(2<i>n</i>))|<i>y</i> − <i>Xw</i>|² + α|<i>w</i>|<sub>1</sub>, which is the notes' objective halved. The KKT conditions |𝕏<sub><i>j</i></sub><sup>⊤</sup>(<i>Y</i> − 𝕏θ̂)|/<i>n</i> ≤ τ hold to ${sciH(Z.kkt, 0)}.`, nx(L, 3));
    s.step(`At τ = 0 the path ends at <span class="c-a">least squares</span>. Under ORT the Lasso with penalty 2τ is soft thresholding of <i>y</i> = 𝕏<sup>⊤</sup><i>Y</i>/<i>n</i> at τ (checked to ${sciH(Z.ort, 0)}), and the notes' θ̂<sup>sft</sup> with penalty 4τ thresholds at 2τ: the factor 2 is the "change of constant" of Definition 2.12.`, nx(L, 4));
    s.done();
  }

  // ================================================================== Scene 14: the slow rate
  function sceneSlow() {
    const s = new Scene('#s-slow');
    const Z = D.slow, rw = Z.rows, S2 = D.slow2, lsl = i => Math.log(rw[i + 1].mse / rw[i].mse) / Math.log(rw[i + 1].n / rw[i].n);
    const P = axes({ x: 100, y: 50, w: 520, h: 370, xr: [20, 8000], yr: [0.05, 8], logx: true, logy: true, xt: [25, 100, 400, 1600, 6400], yt: [0.05, 0.1, 0.2, 0.5, 1, 2, 5], xlab: 'sample size n (d = 200)', ylab: 'MSE', ylabDx: 50, fy: v => String(v) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      polyline(ctx, P, rw.map(w => [w.n, w.bound]), K.bound, { width: 2.6, u: R(p, -1, 0) + 1 });
      fade(ctx, G(p, 1), () => polyline(ctx, P, rw.map(w => [w.n, w.mse]), K.err, { width: 2.4, dots: true, r: 4.5, u: R(p, 0, 1) }));
      fade(ctx, G(p, 2), () => polyline(ctx, P, rw.map(w => [w.n, w.null]), K.truth, { width: 2, dash: [7, 5] }));
      fade(ctx, G(p, 4), () => {
        polyline(ctx, P, S2.rows.map(w => [w.n, 4 * w.tau]), K.bound, { width: 2, dash: [3, 4] });
        polyline(ctx, P, S2.rows.map(w => [w.n, w.mse]), K.focus, { width: 2.4, dots: true, r: 4.5, u: R(p, 3, 4) });
      });
      legendF(ctx, 660, 70, [['4|θ*|_{1} τ, Theorem 2.15', K.bound], on(G(p, 1), ['Lasso, this θ*, measured', K.err, 'dot']),
        on(G(p, 2), ['MSE of θ̂ = 0, that is |𝕏θ*|^{2}/n', K.truth, [7, 5]]), on(G(p, 4), ['Lasso, a new θ* for every n', K.focus, 'dot'])], { lh: 24, size: 13.5 });
      fade(ctx, G(p, 1), () => facts(ctx, 660, 190, 270, rw.map(w => [`n = ${w.n}`, `${fx(w.mse, 3)} ≤ ${fx(w.bound, 2)}`, K.err]), { title: 'measured ≤ bound', size: 13.5, lh: 22 }));
    }, { st: 0 });
    s.step(`Theorem 2.15 needs nothing of 𝕏 but normalised columns. With τ from (2.16) and probability 1 − δ, MSE ≤ <span class="c-r">4|θ*|<sub>1</sub>τ</span>, of order |θ*|<sub>1</sub>σ√((log <i>d</i>)/<i>n</i>): the slow rate. Here <i>d</i> = ${Z.d}, δ = 0.05, |θ*|<sub>1</sub> = ${fx(Z.l1, 0)} spread over four coordinates.`, nx(L, 0));
    s.step(`Measured over ${Z.reps} draws, the <span class="c-bad">Lasso's MSE</span> is under the bound at every <i>n</i>, and the event |𝕏<sup>⊤</sup>ε|<sub>∞</sub> ≤ <i>n</i>τ of the proof held in every draw.`, nx(L, 1));
    s.step(`At <i>n</i> = 25 and 50 the penalty is so large that θ̂ = 0 in every draw and the MSE is exactly <span class="c-t">|𝕏θ*|²/<i>n</i></span>; at <i>n</i> = 100 it is still within 0.3% of it. Here θ* = (0.4, −0.3, 0.2, 0.1, 0, …), coefficients of the order of τ (${fx(rw[4].tau, 2)} at <i>n</i> = 400), and the Lasso pays for them with bias: it sets them to zero or shrinks them by about τ.`, nx(L, 2));
    s.step(`For one fixed θ* the curve is no power law. It is flat while θ̂ ≈ 0, then falls as τ drops below the coefficients: its slope is ${fx(lsl(3), 2)} from <i>n</i> = 200 to 400 and ${fx(lsl(5), 2)} from 800 to 1600, past the slow rate's −1/2. The bound promises 4τ for every θ* with |θ*|<sub>1</sub> = 1 at once, so its rate shows only against the hardest θ* at each <i>n</i>.`, nx(L, 3));
    const q = S2.rows.map(w => w.ratio);
    s.step(`So let <span class="c-a">θ* change with <i>n</i></span>: spread |θ*|<sub>1</sub> = 1 evenly over about 1/τ coordinates, each then close to τ in size. Over ${S2.reps} draws at each <i>n</i> from 100 to 6400 the MSE is ${fx(Math.min(...q), 2)}τ to ${fx(Math.max(...q), 2)}τ, slope ${fx(S2.slope, 2)}. For this estimator with this τ the slow rate is real, and the bound's 4τ is within a factor of about ${fx(4 / Math.min(...q), 0)}.`, nx(L, 4));
    s.done();
  }

  // ================================================================== Scene 15: incoherence of a Rademacher design
  function sceneInc() {
    const s = new Scene('#s-inc');
    const Z = D.inc, rw = Z.rows, need = Z.need;
    const ov = rw.map(w => w.hoef / w.q95);
    const r100 = v => (Math.round(v / 100) * 100).toLocaleString('en-US');
    const Q = axes({ x: 500, y: 50, w: 420, h: 340, xr: [200, 70000], yr: [0.012, 0.4], logx: true, logy: true, xt: [250, 1000, 4000, 16000, 64000], yt: [0.02, 0.05, 0.1, 0.2], xlab: 'n (d = 100)', ylab: '95% quantile of |𝕏^{⊤}𝕏/n − I_{d}|_{∞}', ylabDx: 52, fy: v => String(v) });
    const L = layer(s, (ctx, p) => {
      F.heat(ctx, 60, 110, Z.heat, 12, { vmax: 0.25, pos: K.spec, neg: K.noise, label: `𝕏^{⊤}𝕏/n − I for a ±1 design, n = ${Z.heat_n}, d = 24` });
      tx(ctx, 'diagonal exactly 0; off-diagonal of order 1/√n', 60 + 144, 420, { size: 13.5, color: C.GREY_B });
      fade(ctx, G(p, 1), () => {
        Q.draw(ctx);
        polyline(ctx, Q, rw.map(w => [w.n, w.q95]), K.err, { width: 2.4, dots: true, r: 4.5, u: R(p, 0, 1) });
      });
      fade(ctx, G(p, 2), () => polyline(ctx, Q, rw.map(w => [w.n, w.hoef]), K.bound, { width: 2.2, dash: [7, 5] }));
      fade(ctx, G(p, 3), () => [1, 2, 3].forEach(k => {
        const y = 1 / (14 * k);
        seg(ctx, Q.x, Q.Y(y), Q.x + Q.w, Q.Y(y), K.size, { width: 1.4, dash: [4, 4] });
        tx(ctx, `1/(14·${k})`, Q.x + 6, Q.Y(y) - 10, { size: 13, color: K.size, align: 'left' });
        dot(ctx, Q.X(need[k].emp), Q.Y(y), K.focus, 5);
        ring(ctx, Q.X(need[k].book), Q.Y(y), 6, K.bound);
      }));
      fade(ctx, G(p, 1), () => legendF(ctx, 510, 455, [['measured, 200 designs per n', K.err, 'dot'], on(G(p, 2), ['√(2 log(d^{2}/δ)/n), union and Hoeffding', K.bound, [7, 5]])], { lh: 22, size: 13.5 }));
      fade(ctx, G(p, 3), () => legend(ctx, 510, 500, [['n where INC(k) holds 95% of the time; ring: Proposition 2.16', K.focus, 'dot']], { lh: 22, size: 13.5 }));
    }, { st: 0 });
    s.step(`Assumption INC(<i>k</i>) asks |𝕏<sup>⊤</sup>𝕏/<i>n</i> − <i>I<sub>d</sub></i>|<sub>∞</sub> ≤ 1/(14<i>k</i>): columns of norm √<i>n</i> that are nearly orthogonal. For a design of independent ±1 entries the diagonal is exactly 1, and the <span class="c-h">heat map</span> shows the off-diagonal entries, sums of <i>n</i> random signs over <i>n</i>.`, nx(L, 0));
    s.step(`The largest off-diagonal entry shrinks like 1/√<i>n</i>. Measured with <i>d</i> = 100: its 95% quantile is ${fx(rw[0].q95, 3)} at <i>n</i> = ${rw[0].n} and ${fx(rw[rw.length - 1].q95, 4)} at <i>n</i> = ${rw[rw.length - 1].n}.`, nx(L, 1));
    s.step(`Proposition 2.16's proof is a union bound over the pairs with Hoeffding's inequality, ℙ(|·|<sub>∞</sub> &gt; <i>t</i>) ≤ <i>d</i>²<i>e</i><sup>−<i>nt</i>²/2</sup>. Its <span class="c-r">quantile</span> √(2 log(<i>d</i>²/δ)/<i>n</i>) is only ${fx(100 * Math.min(...ov) - 100, 0)} to ${fx(100 * Math.max(...ov) - 100, 0)}% above the measurement over the whole range.`, nx(L, 2));
    s.step(`Setting <i>t</i> = 1/(14<i>k</i>) gives the proposition's <i>n</i> ≥ 392<i>k</i>² log(1/δ) + 784<i>k</i>² log <i>d</i>: ${fx(need['1'].book, 0)}, ${fx(need['2'].book, 0)} and ${fx(need['3'].book, 0)} for <i>k</i> = 1, 2, 3. Measured, INC(<i>k</i>) holds with probability 0.95 from <i>n</i> ≈ ${r100(need['1'].emp)}, ${r100(need['2'].emp)} and ${r100(need['3'].emp)}. Both grow like <i>k</i>²: incoherence is expensive.`, nx(L, 3));
    s.done();
  }

  // ================================================================== Scene 16: Lemma 2.17, the cone
  function sceneCone() {
    const s = new Scene('#s-cone');
    const Z = D.inc.re, c2 = n => D.cone2.rows.find(w => w.n === n), cx = 230, cy = 270, sc = 55;
    const L = layer(s, (ctx, p) => {
      seg(ctx, cx - 200, cy, cx + 200, cy, C.GREY_C, { width: 1.2 }); seg(ctx, cx, cy - 200, cx, cy + 200, C.GREY_C, { width: 1.2 });
      tx(ctx, 'θ_{S}', cx + 205, cy + 4, { size: 15, color: C.GREY_A, align: 'left' });
      tx(ctx, 'θ_{Sᶜ}', cx + 8, cy - 205, { size: 15, color: C.GREY_A, align: 'left' });
      const e = 3.4 * sc;                                            // |t_2| <= 3|t_1|: two wedges around the theta_S axis
      poly(ctx, [[cx, cy], [cx + e / 3, cy - e], [cx + e, cy - e], [cx + e, cy + e], [cx + e / 3, cy + e]], C.GREY_A, { fill: K.size, alpha: 0.16 });
      poly(ctx, [[cx, cy], [cx - e / 3, cy - e], [cx - e, cy - e], [cx - e, cy + e], [cx - e / 3, cy + e]], C.GREY_A, { fill: K.size, alpha: 0.16 });
      tx(ctx, '|θ_{Sᶜ}|_{1} ≤ 3|θ_{S}|_{1}', cx + 120, cy - 150, { size: 14.5, color: C.GREY_A });
      fade(ctx, G(p, 1), () => {
        const v = [1.6, -2.2];
        vec(ctx, cx, cy, cx + sc * v[0], cy - sc * v[1], K.err, { width: 2.6 });
        tx(ctx, 'θ̂^{L} − θ*', cx + sc * v[0] + 8, cy - sc * v[1] + 12, { size: 15, color: K.err, align: 'left' });
      });
      fade(ctx, G(p, 2), () => {
        const bx = 560, by = 80, bh = 300, bw = 110;
        seg(ctx, bx, by + bh, bx + 300, by + bh, C.GREY_C, { width: 1.3 });
        const yy = v => by + bh - bh * v / 1.1;
        seg(ctx, bx, yy(0.5), bx + 300, yy(0.5), K.bound, { width: 2.2, dash: [7, 5] });
        tx(ctx, 'κ = 1/2', bx + 302, yy(0.5), { size: 14, color: K.bound, align: 'left' });
        [['5000', 'n = 5000'], ['200', 'n = 200']].forEach(([key, lab], i) => fade(ctx, i === 0 ? G(p, 2) : G(p, 3), () => {
          const v = Z[key].min, x = bx + 30 + i * (bw + 40);
          ctx.save(); ctx.globalAlpha *= 0.75; ctx.fillStyle = K.spec; ctx.fillRect(x, yy(v), bw, yy(0) - yy(v)); ctx.restore();
          tx(ctx, fx(v, 3), x + bw / 2, yy(v) - 14, { size: 14.5, color: K.spec });
          tx(ctx, lab, x + bw / 2, by + bh + 18, { size: 14, color: C.GREY_A });
          tx(ctx, `|𝕏^{⊤}𝕏/n − I|_{∞} = ${fx(Z[key].inc, 3)}`, x + bw / 2, by + bh + 40, { size: 13, color: Z[key].holds1 ? K.size : K.err });
        }));
        tx(ctx, 'smallest |𝕏θ|^{2}/(n|θ_{S}|^{2}) over the cone, |S| = 1', bx + 150, by - 26, { size: 14, color: C.GREY_A });
      });
    }, { st: 0 });
    s.step(`Lemma 2.17 works on a cone, not on all of ℝ<sup><i>d</i></sup>. For a support <i>S</i>, the cone holds the θ with |θ<sub><i>S</i><sup>c</sup></sub>|<sub>1</sub> ≤ 3|θ<sub><i>S</i></sub>|<sub>1</sub>: at least a quarter of their ℓ<sub>1</sub> mass sits on <i>S</i>. Drawn for one coordinate on each side.`, nx(L, 0));
    s.step(`Why this cone: the proof of Theorem 2.18 shows that on its good event the <span class="c-bad">error θ̂<sup>L</sup> − θ*</span> satisfies the cone condition (2.17) with <i>S</i> the support of θ* (the arrow is a sketch). So the design only needs to behave well on the cone.`, nx(L, 1));
    s.step(`Under INC(<i>k</i>) the lemma gives |𝕏θ|²/<i>n</i> ≥ |θ<sub><i>S</i></sub>|²/2 on the cone. Measured for <i>k</i> = 1 on a ±1 design with <i>n</i> = 5000 that satisfies INC(1): the smallest ratio over all 100 supports, minimising numerically over θ<sub><i>S</i><sup>c</sup></sub>, is ${fx(Z['5000'].min, 3)}.`, nx(L, 2));
    s.step(`At <i>n</i> = 200, incoherence fails badly (|𝕏<sup>⊤</sup>𝕏/<i>n</i> − <i>I</i>|<sub>∞</sub> = ${fx(Z['200'].inc, 2)}), yet the restricted ratio is still ${fx(Z['200'].min, 3)} ≥ 1/2: the restricted eigenvalue condition (2.19) for <i>k</i> = 1, weaker than incoherence and all the proof uses. On eight more designs it was ${fx(c2(200).min, 3)} to ${fx(c2(200).max, 3)}; at <i>n</i> = 150 it drops to ${fx(c2(150).min, 3)} to ${fx(c2(150).max, 3)}, below 1/2.`, nx(L, 3));
    s.done();
  }

  // ================================================================== Scene 17: the fast rate
  function sceneFast() {
    const s = new Scene('#s-fast');
    const Z = D.fast, rw = Z.rows, A0 = Z.A;
    const P = axes({ x: 90, y: 50, w: 380, h: 340, xr: [90, 1800], yr: [0.01, 15], logx: true, logy: true, xt: [100, 200, 400, 800, 1600], yt: [0.01, 0.1, 1, 10], xlab: 'n (d = 500)', ylab: 'MSE', ylabDx: 46, fy: v => String(v) });
    const Q = axes({ x: 590, y: 50, w: 330, h: 340, xr: [0.008, 3], yr: [0.05, 8], logx: true, logy: true, xt: [0.01, 0.03, 0.1, 0.3, 1, 3], yt: [0.1, 0.5, 1, 5], xlab: 'τ (k = 5, n = 400)', ylab: 'MSE', ylabDx: 40, fy: v => String(v), fx: v => String(v) });
    const ks = [2, 5, 10], dash = { 2: [], 5: [8, 4], 10: [3, 3] };
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      ks.forEach(k => {
        const r = rw.filter(w => w.k === k);
        polyline(ctx, P, r.map(w => [w.n, w.fast]), K.err, { width: 2.2, dots: true, r: 3.5, dash: dash[k] });
        fade(ctx, G(p, 1), () => polyline(ctx, P, r.map(w => [w.n, w.rate]), K.bound, { width: 2, dash: dash[k] }));
        fade(ctx, G(p, 2), () => polyline(ctx, P, r.map(w => [w.n, w.slowtau]), K.est, { width: 2.2, dots: true, r: 3.5, dash: dash[k] }));
        const last = r[r.length - 1];
        tx(ctx, `k = ${k}`, P.X(last.n) + 8, P.Y(last.fast), { size: 13.5, color: K.err, align: 'left' });
      });
      tx(ctx, 'line style: solid k = 2, dashed k = 5, dotted k = 10', P.x + P.w / 2, 26, { size: 13.5, color: C.GREY_B });
      legendF(ctx, 100, 450, [['Lasso, τ of Theorem 2.18', K.err, 'dot'], on(G(p, 1), ['kσ^{2} log(2d/δ)/n', K.bound]), on(G(p, 2), ['Lasso, τ of (2.16)', K.est, 'dot'])], { lh: 22, size: 13.5 });
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        polyline(ctx, Q, Z.curve.map(c => [c.tau, c.mse]), K.err, { width: 2.4, dots: true, r: 3.5 });
        const tS = rw.find(w => w.k === 5 && w.n === 400).tauS;
        [[Z.tauF, 'Thm 2.18', K.err], [tS, '(2.16)', K.est], [Z.best.tau, 'best', K.focus]].forEach(([t, lab, col], i) => {
          seg(ctx, Q.X(t), Q.y, Q.X(t), Q.y + Q.h, col, { width: 1.6, dash: [5, 4] });
          tx(ctx, lab, Q.X(t) + (i === 2 ? -6 : 6), Q.y + 12 + 20 * i, { size: 13.5, color: col, align: i === 2 ? 'right' : 'left' });
        });
      });
      fade(ctx, G(p, 4), () => facts(ctx, 590, 440, 340, [['MSE, Rademacher n = 16000, INC(2)', sciC(A0.mse, 1), K.err], ['bound 32kτ^{2}', fx(A0.b_mse, 2), K.bound]], { size: 13.5, lh: 22 }));
    }, { st: 0 });
    const r = (k, n) => rw.find(w => w.k === k && w.n === n);
    s.step(`Theorem 2.18: if |θ*|<sub>0</sub> ≤ <i>k</i> and 𝕏 is incoherent, the Lasso with 2τ = 8σ√(log(2<i>d</i>)/<i>n</i>) + 8σ√(log(1/δ)/<i>n</i>) has MSE of order <i>k</i>σ² log(2<i>d</i>/δ)/<i>n</i>, the BIC rate. Measured with <i>d</i> = 500, ±1 coefficients and a Gaussian design, 40 draws each: <span class="c-bad">MSE against <i>n</i></span> for <i>k</i> = 2, 5, 10.`, nx(L, 0));
    s.step(`From <i>n</i> = 400 on, the curves fall like 1/<i>n</i> (fitted slopes ${fx(Z.slopes['2'], 2)}, ${fx(Z.slopes['5'], 2)}, ${fx(Z.slopes['10'], 2)}) and scale with <i>k</i>, parallel to <span class="c-r"><i>k</i>σ² log(2<i>d</i>/δ)/<i>n</i></span>, about ${fx(r(5, 1600).fast / r(5, 1600).rate, 0)} times above it. These designs are far from INC(<i>k</i>), which would need <i>n</i> in the tens of thousands; the theorem does not cover them, and whether (2.19) holds for them was not checked.`, nx(L, 1));
    s.step(`The 8 in the theorem's τ is there for the proof. With the slow-rate τ of (2.16), 2.8 times smaller, the <span class="c-q">MSE</span> is about 8 times smaller (${fx(r(5, 1600).slowtau, 3)} against ${fx(r(5, 1600).fast, 3)} at <i>k</i> = 5, <i>n</i> = 1600), as an error dominated by shrinkage, of order <i>k</i>τ², would be: 2.8² ≈ 8.`, nx(L, 2));
    s.step(`Sweep τ at <i>k</i> = 5, <i>n</i> = 400. The MSE is U-shaped: small τ lets noise in (<i>n</i> &lt; <i>d</i>, so τ → 0 interpolates), large τ shrinks the signal away. The best τ, ${fx(Z.best.tau, 3)}, is ${fx(Z.best.tau / Z.tauF, 2)} times the theorem's ${fx(Z.tauF, 3)}, with MSE ${fx(Z.best.mse, 3)} (30 draws, this one setting). In practice τ is chosen by cross-validation.`, nx(L, 3));
    s.step(`Where the theorem's hypotheses hold exactly (a ±1 design with <i>n</i> = ${A0.n}, <i>d</i> = ${A0.d}, checked INC(2), <i>k</i> = 2), the bounds of the proof are met with room: MSE ${sciH(A0.mse, 1)} against 32<i>k</i>τ² = ${fx(A0.b_mse, 2)}, and |θ̂ − θ*|<sub>1</sub> = ${fx(A0.l1, 3)} against 32<i>k</i>τ = ${fx(A0.b_l1, 2)}.`, nx(L, 4));
    s.done();
  }

  // ================================================================== Problem scenes
  function sceneP21() {
    const s = new Scene('#s-p21', { height: 420 });
    const Z = D.p21, rw = Z.rows;
    const P = axes({ x: 100, y: 40, w: 560, h: 290, xr: [1e-4, 100], yr: [0, 1.8], logx: true, xt: [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100], yt: [0, 0.5, 1, 1.5], xlab: 'τ', ylab: 'size', fx: v => sciC(v, 0), fy: v => fx(v, 1) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      seg(ctx, P.x, P.Y(Z.norm), P.x + P.w, P.Y(Z.norm), K.bound, { width: 2.4 });
      polyline(ctx, P, rw.map(w => [w.tau, w.bias]), K.err, { width: 2.6, u: R(p, -1, 0) + 1 });
      fade(ctx, G(p, 1), () => seg(ctx, P.x, P.Y(Z.lim0), P.x + P.w, P.Y(Z.lim0), K.truth, { width: 1.8, dash: [6, 4] }));
      fade(ctx, G(p, 2), () => polyline(ctx, P, rw.map(w => [w.tau, Math.sqrt(w.var)]), K.noise, { width: 2.4 }));
      legendF(ctx, 690, 60, [['|θ*|_{2}', K.bound], ['|bias|_{2}', K.err], on(G(p, 1), ['|Π_{ker}θ*|_{2}', K.truth, [6, 4]]), on(G(p, 2), ['√(trace of the covariance)', K.noise])], { lh: 26, size: 13.5 });
    }, { st: 0 });
    s.step(`Ridge on a design of rank 4 with <i>d</i> = 6, <i>n</i> = ${Z.n}. The <span class="c-bad">bias</span> −<i>n</i>τ(𝕏<sup>⊤</sup>𝕏 + <i>n</i>τ<i>I</i>)<sup>−1</sup>θ* stays under <span class="c-r">|θ*|<sub>2</sub> = ${fx(Z.norm, 3)}</span> for every τ and tends to it as τ grows.`, nx(L, 0));
    s.step(`As τ → 0 the bias does not vanish: it tends to the part of θ* in the kernel of 𝕏, of size ${fx(Z.lim0, 3)}, which no amount of data on this design can reveal.`, nx(L, 1));
    s.step(`The <span class="c-pi">noise part</span> falls as τ grows: ridge trades variance for bias. A Monte Carlo of 20,000 draws at τ = 0.1 matches the bias formula, largest |<i>z</i>| = ${fx(Z.z, 2)}.`, nx(L, 2));
    s.done();
  }

  function sceneP22() {
    const s = new Scene('#s-p22', { height: 420 });
    const Z = D.p22.rows;
    const P = axes({ x: 110, y: 40, w: 520, h: 290, xr: [1, 10], yr: [1e-16, 3], logy: true, xt: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], yt: [1e-12, 1e-8, 1e-4, 1], xlab: 'd', ylab: 'λ_{min}(𝔼XX^{⊤})', ylabDx: 78, fy: v => sciC(v, 0) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      polyline(ctx, P, Z.map(w => [w.d, w.unif]), K.est, { width: 2.4, dots: true, r: 4, u: R(p, -1, 0) + 1 });
      fade(ctx, G(p, 1), () => polyline(ctx, P, Z.map(w => [w.d, w.gauss]), K.truth, { width: 2.4, dots: true, r: 4 }));
      fade(ctx, G(p, 2), () => {
        polyline(ctx, P, Z.filter(w => w.d <= 3).map(w => [w.d, w.disc]), K.err, { width: 2.4, dots: true, r: 4 });
        Z.filter(w => w.d >= 4).forEach(w => tx(ctx, '0', P.X(w.d), P.Y(1e-16) - 12, { size: 14, color: K.err }));
      });
      legendF(ctx, 660, 60, [['Z uniform on [0, 1]', K.est, 'dot'], on(G(p, 1), ['Z standard Gaussian', K.truth, 'dot']), on(G(p, 2), ['Z uniform on {0, 1, 2}', K.err, 'dot'])], { lh: 26, size: 13.5 });
    }, { st: 0 });
    s.step(`𝔼(<i>XX</i><sup>⊤</sup>) for <i>X</i> = (1, <i>Z</i>, …, <i>Z</i><sup><i>d</i>−1</sup>) is the matrix of moments 𝔼<i>Z</i><sup><i>i</i>+<i>j</i>−2</sup>, <i>i</i>, <i>j</i> = 1, …, <i>d</i>. For <i>Z</i> uniform on [0, 1] it is the Hilbert matrix: its smallest eigenvalue, in 80-digit arithmetic, stays positive but falls to ${sciH(Z[9].unif, 1)} at <i>d</i> = 10.`, nx(L, 0));
    s.step(`For a Gaussian <i>Z</i> it falls slowly, ${fx(Z[9].gauss, 3)} at <i>d</i> = 10. Positive in both cases, as the problem claims for any density.`, nx(L, 1));
    s.step(`Without a density the claim fails: for <i>Z</i> uniform on three points the matrix has rank 3, so λ<sub>min</sub> = 0 from <i>d</i> = 4 on (computed values of size at most 2 × 10<sup>−76</sup>). A polynomial of degree 3 can vanish on all three atoms.`, nx(L, 2));
    s.done();
  }

  function sceneP23() {
    const s = new Scene('#s-p23', { height: 420 });
    const Z = D.p23, H = Z.hist;
    const lc = H.counts.map(c => Math.log10(1 + c));
    const P = axes({ x: 100, y: 40, w: 560, h: 290, xr: [0, 4.2], yr: [0, 6.2], xt: [0, 1, 2, 3, 4], yt: [0, 2, 4, 6], xlab: '|θ̂^{hrd}_{j} − θ*_{j}| / min(|θ*_{j}|, τ) on the event A', ylab: 'coordinates (log scale)', ylabDx: 66, fy: v => (v ? sciC(10 ** v, 0) : '1') });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      hist(ctx, P, H.edges, lc, K.err, { alpha: 0.65 });
      fade(ctx, G(p, 1), () => { seg(ctx, P.X(4), P.y, P.X(4), P.y + P.h, K.bound, { width: 2.2, dash: [7, 5] }); tx(ctx, 'the notes: 4', P.X(4) - 6, P.y + 12, { size: 14, color: K.bound, align: 'right' }); });
      fade(ctx, G(p, 2), () => { seg(ctx, P.X(3), P.y, P.X(3), P.y + P.h, K.bound, { width: 2.6 }); tx(ctx, `Problem 2.3: 3`, P.X(3) - 6, P.y + 36, { size: 14, color: K.bound, align: 'right' }); tx(ctx, `largest seen ${fx(Z.max, 3)}`, P.X(3) - 6, P.y + 58, { size: 14, color: K.err, align: 'right' }); });
    }, { st: 0 });
    s.step(`Every coordinate of every draw on the event A (${Z.onA} draws, 100 coordinates from −5τ to 5τ): the ratio of the hard-thresholding error to min(|θ*<sub><i>j</i></sub>|, τ), counted on a log scale. The tall bar at 1 is the small coordinates that are killed, whose error is exactly |θ*<sub><i>j</i></sub>|.`, nx(L, 0));
    s.step(`The proof of Theorem 2.11 bounds the ratio by 4.`, nx(L, 1));
    s.step(`It never exceeds 3: the largest value is ${fx(Z.max, 3)}, reached at θ*<sub><i>j</i></sub> = ${fx(Z.at, 2)}τ, just under the 3τ where the bound is attained.`, nx(L, 2));
    s.done();
  }

  function sceneP24() {
    const s = new Scene('#s-p24', { height: 420 });
    const Z = D.p24;
    const A = axes({ x: 80, y: 40, w: 330, h: 290, xr: [0.5, 20.5], yr: [0, 1.1], xt: [1, 5, 10, 15, 20], yt: [0, 0.5, 1], xlab: 'rank j after sorting', ylab: '|θ_{[j]}|', ylabDx: 50, fy: v => fx(v, 1) });
    const B = axes({ x: 540, y: 40, w: 370, h: 290, xr: [3e-6, 0.2], yr: [1e-4, 3], logx: true, logy: true, xt: [1e-5, 1e-4, 1e-3, 1e-2, 0.1], yt: [1e-4, 1e-3, 1e-2, 0.1, 1], xlab: 'σ^{2} log(2d)/n', ylab: '𝔼|θ̂^{hrd} − θ*|^{2}', ylabDx: 66, fx: v => sciC(v, 0), fy: v => sciC(v, 0) });
    const vals = Array.from({ length: 20 }, (_, i) => 0.9 * Math.pow(i + 1, -1.15));     // an example inside the ball: 0.9 j^{-1.15} <= 1/j
    const L = layer(s, (ctx, p) => {
      A.draw(ctx);
      vals.forEach((v, i) => { ctx.save(); ctx.globalAlpha *= 0.7; ctx.fillStyle = K.truth; ctx.fillRect(A.X(i + 1) - 6, A.Y(v), 12, A.Y(0) - A.Y(v)); ctx.restore(); });
      fn(ctx, A, j => 1 / j, K.bound, { width: 2.4, a: 0.9, b: 20.5 });
      tx(ctx, 'R j^{−1/q}, R = 1, q = 1', A.X(11), A.Y(0.5), { size: 14, color: K.bound });
      fade(ctx, G(p, 1), () => {
        B.draw(ctx);
        [['0.5', K.est], ['1.0', K.err]].forEach(([q, col]) => polyline(ctx, B, Z.q[q].rows.map(w => [w.x, w.mse]), col, { width: 2.4, dots: true, r: 4 }));
        legend(ctx, 560, 60, [[`q = 0.5, slope ${fx(Z.q['0.5'].slope, 2)}`, K.est, 'dot'], [`q = 1, slope ${fx(Z.q['1.0'].slope, 2)}`, K.err, 'dot']], { lh: 22, size: 13.5 });
      });
      fade(ctx, G(p, 2), () => [['0.5', 0.75], ['1.0', 0.5]].forEach(([q, e]) => { const w = Z.q[q].rows[2]; fn(ctx, B, x => w.mse * Math.pow(x / w.x, e), K.bound, { width: 1.6, dash: [5, 4] }); }));
    }, { st: 0 });
    s.step(`A vector in the weak ℓ<sub>1</sub> ball of radius 1: after sorting, its coordinates stay under <span class="c-r">1/<i>j</i></span>. Unlike the ℓ<sub>1</sub> ball, the sum of these envelopes diverges like log <i>d</i>.`, nx(L, 0));
    s.step(`Hard thresholding on θ*<sub><i>j</i></sub> = <i>j</i><sup>−1/<i>q</i></sup>, <i>d</i> = ${Z.d}, over a range of <i>n</i>: the error falls with slope ${fx(Z.q['1.0'].slope, 2)} for <i>q</i> = 1 and ${fx(Z.q['0.5'].slope, 2)} for <i>q</i> = 0.5 on the log scale.`, nx(L, 1));
    s.step(`The dashed lines have the slopes 1 − <i>q</i>/2 of part (d), 0.5 and 0.75. The fit for <i>q</i> = 0.5 is steeper because of the small <i>n</i>: the exact risk has local slope ${D.p24s['0.5'].map(v => fx(v, 2)).slice(0, 2).join(' and ')} below <i>n</i> = 10<sup>4</sup> and ${fx(D.p24s['0.5'][3], 2)} from 10<sup>5</sup> on.`, nx(L, 2));
    s.done();
  }

  function sceneP26() {
    const s = new Scene('#s-p26', { height: 420 });
    const Z = D.p26, rw = Z.rows, T = D.p26t, A1 = T.amp['1'], A5 = T.amp['0.5'];
    const P = axes({ x: 100, y: 40, w: 520, h: 290, xr: [0.5, 10.5], yr: [0.02, 5], logy: true, xt: [1, 2, 4, 6, 8, 10], yt: [0.05, 0.1, 0.5, 1, 5], xlab: 'k = |θ*|_{0}', ylab: 'average MSE', ylabDx: 46, fy: v => String(v) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      polyline(ctx, P, rw.map(w => [w.k, w.rate]), K.bound, { width: 2.2 });
      const wA = late(Math.max(W(p, 0), W(p, 2))), wB = late(W(p, 1));
      const set = (arr, a) => fade(ctx, a, () => {
        polyline(ctx, P, arr.map(w => [w.k, w.bic]), K.err, { width: 2.2, dots: true, r: 3.5 });
        polyline(ctx, P, arr.map(w => [w.k, w.mod]), K.est, { width: 2.2, dots: true, r: 3.5 });
      });
      set(A1, wA); set(A5, wB);
      fade(ctx, G(p, 2), () => {
        polyline(ctx, P, rw.map(w => [w.k, w.bic8]), K.err, { width: 2.2, dots: true, r: 3.5, dash: [7, 4] });
        polyline(ctx, P, rw.map(w => [w.k, w.mod8]), K.est, { width: 2.2, dots: true, r: 3.5, dash: [7, 4] });
      });
      legendF(ctx, 650, 40, [['k log(ed/k)/n', K.bound], ['BIC, best c for each k', K.err, 'dot'], ['modified BIC, best c for each k', K.est, 'dot'],
        on(G(p, 2), ['BIC, c = 8', K.err, [7, 4]]), on(G(p, 2), ['modified BIC, c = 8', K.est, [7, 4]])], { lh: 22, size: 13.5 });
      const best = (arr, a, t) => fade(ctx, a, () => facts(ctx, 660, 172, 270, arr.map(w => [`k = ${w.k}`, `${fx(w.cb, 1)} | ${fx(w.cm, 1)}`, C.WHITE]), { title: t, size: 13.5, lh: 21 }));
      best(A1, wA, 'best c, θ* of ±1: BIC | modified'); best(A5, wB, 'best c, θ* of ±0.5: BIC | modified');
    }, { st: 0 });
    const k8 = rw.find(w => w.k === 8), a10 = A1.find(w => w.k === 10), h10 = A5.find(w => w.k === 10), h1 = A5[0];
    s.step(`Both by exhaustive search, <i>n</i> = ${T.n}, <i>d</i> = ${T.d}, σ = 1, ${T.reps} draws per <i>k</i>, the penalty constant <i>c</i> tuned for each estimator at each <i>k</i>. With coefficients ±1 the <span class="c-q">modified BIC</span> gains nothing: at <i>k</i> = 10 it has ${fx(a10.mod, 3)} against <span class="c-bad">BIC</span>'s ${fx(a10.bic, 3)}, and it is no better at any smaller <i>k</i>.`, nx(L, 0));
    s.step(`With coefficients ±0.5 BIC is better for small <i>k</i> (${fx(h1.bic, 3)} against ${fx(h1.mod, 3)} at <i>k</i> = 1), and at <i>k</i> = 10 the modified BIC is barely ahead, by ${fx(h10.diff, 4)} with standard error ${fx(h10.dse, 4)}. The best <i>c</i> moves with <i>k</i> for both.`, nx(L, 1));
    s.step(`Fix one <i>c</i> = 8 for both, coefficients ±1 again: BIC drops true variables of a dense θ* and its MSE reaches ${fx(k8.bic8, 2)} at <i>k</i> = 8, while the modified BIC has ${fx(k8.mod8, 3)}, near <span class="c-r"><i>k</i> log(<i>ed</i>/<i>k</i>)/<i>n</i></span>. That is what its lighter penalty for large models buys: it tolerates the large constants of a proof.`, nx(L, 2));
    s.done();
  }

  function sceneP25() {
    const s = new Scene('#s-p25', { height: 420 });
    const Z = D.p25, tau = Z.tau, pen = 4 * tau * tau;
    const ax = x0 => axes({ x: x0, y: 40, w: 360, h: 280, xr: [-0.6, 1.8], yr: [0, 2.2], xt: [-0.4, 0, 0.4, 0.8, 1.2, 1.6], yt: [0, 0.5, 1, 1.5, 2], xlab: 't', ylab: 'objective', ylabDx: 40, fx: v => fx(v, 1), fy: v => fx(v, 1) });
    const A = ax(90), B = ax(570);
    const hO = (y, t) => (y - t) ** 2 + pen, sO = (y, t) => (y - t) ** 2 + 4 * tau * Math.abs(t);
    const L = layer(s, (ctx, p) => {
      const y = lerp(1.2, 0.6, R(p, 0, 1));
      A.draw(ctx);
      tx(ctx, 'ℓ_{0} penalty: (y − t)^{2} + 4τ^{2}·1(t ≠ 0)', A.x + A.w / 2, 22, { size: 14, color: C.GREY_A });
      seg(ctx, A.X(2 * tau), A.y, A.X(2 * tau), A.y + A.h, K.dial, { width: 1.4, dash: [5, 4] });
      tx(ctx, '2τ', A.X(2 * tau) + 4, A.y + 10, { size: 13.5, color: K.dial, align: 'left' });
      seg(ctx, A.X(y), A.Y(0), A.X(y), A.Y(0) - 10, K.obs, { width: 3 });
      tx(ctx, 'y', A.X(y), A.Y(0) - 20, { size: 14, color: K.obs });
      fn(ctx, A, t => hO(y, t), K.est, { width: 2.6 });
      ring(ctx, A.X(0), A.Y(hO(y, 0)), 5, K.est, 2);
      dot(ctx, A.X(0), A.Y(y * y), K.err, 5.5);
      const keep = y * y > pen, tm = keep ? y : 0, vm = keep ? pen : y * y;
      ring(ctx, A.X(tm), A.Y(vm), 9, K.focus, 2.4);
      tx(ctx, `minimiser t = ${fx(tm, 2)}`, A.X(0.9), A.Y(0.3), { size: 14, color: K.focus, align: 'left' });
      fade(ctx, G(p, 2), () => {
        B.draw(ctx);
        tx(ctx, 'ℓ_{1} penalty: (y − t)^{2} + 4τ|t|', B.x + B.w / 2, 22, { size: 14, color: C.GREY_A });
        seg(ctx, B.X(2 * tau), B.y, B.X(2 * tau), B.y + B.h, K.dial, { width: 1.4, dash: [5, 4] });
        [[1.2, [], 'solid'], [0.6, [7, 4], 'dashed']].forEach(([yy, dash, nm], i) => {
          fn(ctx, B, t => sO(yy, t), K.est, { width: 2.4, dash });
          const tm2 = Math.sign(yy) * Math.max(Math.abs(yy) - 2 * tau, 0);
          ring(ctx, B.X(tm2), B.Y(sO(yy, tm2)), 8, K.focus, 2.2);
          tx(ctx, `y = ${fx(yy, 1)} (${nm}): t = ${fx(tm2, 2)}`, B.X(0.84), B.Y(0.45 - 0.22 * i), { size: 13, color: K.focus, align: 'left' });
        });
      });
    }, { st: 0 });
    s.step(`Problem 2.5, one coordinate, τ = ${fx(tau, 1)}. With <span class="c-e"><i>y</i></span> = 1.2 &gt; 2τ = ${fx(2 * tau, 1)}, the ℓ<sub>0</sub> objective is (<i>y</i> − <i>t</i>)² + 4τ² for <i>t</i> ≠ 0 (the curve) and <i>y</i>² = 1.44 at <i>t</i> = 0 (the <span class="c-bad">red dot</span>). Its value 4τ² = ${fx(pen, 2)} at <i>t</i> = <i>y</i> wins: keep <i>y</i>.`, nx(L, 0));
    s.step(`Slide <i>y</i> down to 0.6 &lt; 2τ. Now <i>y</i>² = 0.36 at <i>t</i> = 0 is below 4τ² = ${fx(pen, 2)} and the <span class="c-a">minimiser</span> jumps to 0. The switch is at <i>y</i>² = 4τ², that is |<i>y</i>| = 2τ: hard thresholding, jump included.`, nx(L, 1, 1.6));
    s.step(`The ℓ<sub>1</sub> objective (<i>y</i> − <i>t</i>)² + 4τ|<i>t</i>| is convex with a kink at 0. Its minimiser is <i>y</i> − 2τ = 0.4 for <i>y</i> = 1.2 and 0 for <i>y</i> = 0.6: soft thresholding. A grid search over 2,000 values of <i>y</i> agrees with both maps to ${sciH(Z.eh, 0)}, half the grid spacing.`, nx(L, 2));
    s.done();
  }

  function sceneP27() {
    const s = new Scene('#s-p27', { height: 420 });
    const Z = D.p27, x0 = 1 / (2 * Math.SQRT2);
    const P = axes({ x: 100, y: 40, w: 520, h: 280, xr: [0, 0.8], yr: [0, 9.5], xt: [0, 0.2, 0.4, 0.6, 0.8], yt: [0, 2, 4, 6, 8], xlab: 'x = m/(nτ), with m = |𝕏^{⊤}ε|_{∞}', ylab: 'bound on |θ̂^{L}|_{1}/|θ*|_{1}', ylabDx: 40, fx: v => fx(v, 1) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      fade(ctx, G(p, 1), () => P.clip(ctx, () => { ctx.save(); ctx.globalAlpha *= 0.14; ctx.fillStyle = K.dial; ctx.fillRect(P.X(0), P.y, P.X(x0) - P.X(0), P.h); ctx.restore(); }));
      fn(ctx, P, x => (1 + x) / (1 - x), K.bound, { width: 2.6, b: 0.8 });
      fade(ctx, G(p, 1), () => {
        seg(ctx, P.X(x0), P.y, P.X(x0), P.y + P.h, K.dial, { width: 1.6, dash: [6, 4] });
        tx(ctx, '1/(2√2)', P.X(x0) + 6, P.y + 12, { size: 13.5, color: K.dial, align: 'left' });
        dot(ctx, P.X(x0), P.Y(Z.C), K.bound, 6);
        tx(ctx, `C = ${fx(Z.C, 3)}`, P.X(x0) - 10, P.Y(Z.C) - 18, { size: 14, color: K.bound, align: 'right' });
      });
      fade(ctx, G(p, 2), () => {
        const v = Z.res.strong.rmax;
        seg(ctx, P.X(0), P.Y(v), P.X(x0), P.Y(v), K.err, { width: 2.6 });
        tx(ctx, `largest measured, strong θ*: ${fx(v, 3)}`, P.X(x0) + 10, P.Y(v) + 4, { size: 13.5, color: K.err, align: 'left' });
      });
      legendF(ctx, 660, 70, [['(1 + x)/(1 − x)', K.bound], on(G(p, 1), ['the event, probability ≥ 1 − 1/(2d)', K.dial, 'box']), on(G(p, 2), ['measured ratio, 2,000 draws', K.err])], { lh: 26, size: 13.5 });
    }, { st: 0 });
    s.step(`Problem 2.7. The proof of Theorem 2.15 gives, in every draw with <i>m</i> &lt; <i>n</i>τ, |θ̂<sup>L</sup>|<sub>1</sub> ≤ (<i>n</i>τ + <i>m</i>)/(<i>n</i>τ − <i>m</i>) · |θ*|<sub>1</sub>: the <span class="c-r">gold curve</span>, which blows up as <i>m</i> approaches <i>n</i>τ.`, nx(L, 0));
    s.step(`With 2τ = 8σ√(2 log(2<i>d</i>)/<i>n</i>), the union bound keeps <i>m</i> ≤ <i>n</i>τ/(2√2) with probability 1 − 1/(2<i>d</i>): the <span class="c-u">shaded event</span>. At its edge the curve is <i>C</i> = (2√2 + 1)/(2√2 − 1) = ${fx(Z.C, 4)}.`, nx(L, 1));
    s.step(`Measured with <i>n</i> = ${Z.n}, <i>d</i> = ${Z.d}: the event held in every draw, and the <span class="c-bad">largest ratio</span> was ${fx(Z.res.strong.rmax, 3)} for θ* = (3, −2, 1, 0, …) and ${fx(Z.res.weak.rmax, 1)} for a weak θ*, where this large τ returns θ̂ = 0. The bound holds with a wide margin.`, nx(L, 2));
    s.done();
  }

  [sceneFig21, sceneSweep, sceneProj, sceneThm22, sceneRem23, sceneL1, sceneL0, sceneLemma, sceneFig22, sceneSeq, sceneThr, sceneBic, scenePath,
    sceneSlow, sceneInc, sceneCone, sceneFast, sceneP21, sceneP22, sceneP23, sceneP24, sceneP25, sceneP26, sceneP27].forEach(fnc => {
    try { fnc(); } catch (e) { console.error(fnc.name, e); }
  });
  Companion.applyOnly();
}());
