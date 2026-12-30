/* Rigollet, High-Dimensional Statistics (2015), Introduction: scenes. Data: window.CH00 (assets/ch00-data.js,
 * written by checks/ch00_intro.py). Drawing helpers: assets/fig.js (HdsFig). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = HdsFig, K = F.K, D = window.CH00;
  const { seg, dot, tx, fade, layer, axes, polyline, fn, band, scatter, hist, legend, stems, sideBell, heat, facts, brace, vec, W, G, R, Bt, fx, lerp, clamp } = F;
  const f = x => Math.sin(3 * Math.PI * x);
  const grid = (arr, a = 0, b = 1) => arr.map((v, i) => [a + (b - a) * i / (arr.length - 1), v]);
  const go = (t, L, k, dur = 0.9) => t.to(L, { st: k }, { dur });
  // In(p, k): enters during the second half of the move to step k and stays. Only(p, k): also leaves in the first half of the move to k + 1,
  // so that two pictures at the same place never overlap.
  const In = (p, k) => R(p, k - 0.5, k), Only = (p, k) => Math.min(In(p, k), 1 - R(p, k, k + 0.5));
  // Key and fact panel whose rows fade in one by one: items [label, colour, dash, alpha] and [label, value, colour, alpha].
  const key = (ctx, x, y, items, o = {}) => items.forEach((it, i) => fade(ctx, it[3] ?? 1, () => legend(ctx, x, y + i * (o.lh ?? 22), [[it[0], it[1], it[2]]], o)));
  const factRows = (ctx, x, y, w, items, o) => { facts(ctx, x, y, w, [], o); items.forEach((it, i) => fade(ctx, it[3] ?? 1, () => {
    const yy = y + 34 + i * 23 + 7.5;
    tx(ctx, it[0], x + 12, yy, { size: 14, color: C.GREY_B, align: 'left' }); tx(ctx, it[1], x + w - 12, yy, { size: 14, color: it[2], align: 'right' });
  })); };

  // ================================================================== Scene 1: the regression function
  function sceneRegfn() {
    const s = new Scene('#s-regfn');
    const P = axes({ x: 90, y: 50, w: 560, h: 400, xr: [0, 1], yr: [-2.2, 2.2], xt: [0, 0.2, 0.4, 0.6, 0.8, 1], yt: [-2, -1, 0, 1, 2], xlab: 'feature x', ylab: 'response y' });
    const J = D.joint, B = J.binned, sl = [0.2, 0.5, 0.8], sdPx = 0.4 * P.h / 4.4;
    const worst = J.worst;
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      scatter(ctx, P, J.x, J.y, K.obs, { r: 2.6, alpha: 0.75 - 0.35 * G(p, 1) });
      fade(ctx, G(p, 1), () => sl.forEach(x0 => {
        seg(ctx, P.X(x0), P.y, P.X(x0), P.y + P.h, C.GREY_D, { width: 1, dash: [4, 4] });
        sideBell(ctx, P.X(x0), P.Y(f(x0)), sdPx, 60, K.noise);
        dot(ctx, P.X(x0), P.Y(f(x0)), K.focus, 6);
      }));
      fade(ctx, G(p, 2), () => fn(ctx, P, f, K.truth, { width: 3, u: R(p, 1, 2) }));
      fade(ctx, G(p, 3), () => B.forEach(b => {
        seg(ctx, P.X(b[0] - 0.05), P.Y(b[1]), P.X(b[0] + 0.05), P.Y(b[1]), K.est, { width: 3 });
      }));
      const rowsR = [
        ['300 of the 400 pairs (X, Y)', K.obs, 'dot'],
        ['law of Y given X = x', K.noise, [], G(p, 1)],
        ['f(x) = 𝔼[Y | X = x]', K.truth, [], G(p, 2)],
        ['mean of Y in each tenth', K.est, [], G(p, 3)],
      ];
      key(ctx, 690, 80, rowsR, { lh: 28, size: 14 });
      fade(ctx, G(p, 3), () => facts(ctx, 690, 220, 250, [
        ['bins', '10', K.size], ['points', '400', K.size], ['worst gap', `${fx(worst, 2)} s.e.`, K.err]], { title: 'binned means against f' }));
    }, { st: 0 });
    s.step(`The model of Scenes 1 to 6, our own because the notes give no data: <i>X</i> is uniform on [0, 1] and <span class="c-e"><i>Y</i></span> = sin(3π<i>X</i>) + ε with ε ∼ N(0, 0.4²). Of 400 <span class="c-e">pairs</span> drawn, 300 are shown. For a given <i>x</i> the response is still random.`, t => { t.mark(); });
    s.step(`Fix <i>x</i> and look only at the vertical slice above it. The <span class="c-pi">sideways bells</span> are the conditional law of <i>Y</i> given <i>X</i> = <i>x</i> at <i>x</i> = 0.2, 0.5 and 0.8, and the <span class="c-a">yellow dots</span> are their means.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Join the conditional means for every <i>x</i> and you get the regression function <span class="c-t"><i>f</i>(<i>x</i>) = 𝔼[<i>Y</i> | <i>X</i> = <i>x</i>]</span>, the summary of the conditional law that the course sets out to estimate.`, t => { go(t, L, 2, 1.2); t.then(); t.mark(); });
    s.step(`A statistician sees only the sample. Averaging <i>Y</i> over each tenth of [0, 1], with all 400 pairs, gives the <span class="c-q">blue bars</span>. The largest distance from the mean of <span class="c-t"><i>f</i></span> on the same tenth is ${fx(worst, 2)} standard errors, an ordinary size for the largest of ten.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 2: best prediction
  function sceneRisk() {
    const s = new Scene('#s-risk');
    const P = axes({ x: 80, y: 50, w: 420, h: 330, xr: [0, 1], yr: [-1.6, 1.6], xt: [0, 0.5, 1], yt: [-1, 0, 1], xlab: 'x', ylab: 'value' });
    const Rw = D.risk, gs = [f, x => 0, x => f(x) + 0.3, x => 1 - 2 * x], names = ['g = f', 'g = 0', 'g = f + 0.3', 'g = 1 − 2x'];
    const bx = 560, bw = 360, by = 70, bh = 320, rmax = 1.1, BY = v => by + bh - v / rmax * bh;
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      fn(ctx, P, f, K.truth, { width: 3 });
      gs.forEach((g, i) => fade(ctx, Only(p, i), () => {
        band(ctx, P, x => Math.min(f(x), g(x)), x => Math.max(f(x), g(x)), K.err, { alpha: 0.28 });
        fn(ctx, P, g, K.est, { width: 2.6, dash: i === 0 ? [9, 9] : [] });
        tx(ctx, names[i], P.x + P.w - 6, P.y + 12, { size: 15, color: K.est, align: 'right', font: 'math' });
      }));
      fade(ctx, In(p, 4), () => {
        gs.forEach(g => fn(ctx, P, g, K.est, { width: 1.4, dash: [5, 5] }));
        fn(ctx, P, f, K.truth, { width: 3 });
      });
      // bars: noise + gap
      seg(ctx, bx, by + bh, bx + bw, by + bh, C.GREY_C, { width: 1.3 });
      seg(ctx, bx, by, bx, by + bh, C.GREY_C, { width: 1.3 });
      [0, 0.5, 1].forEach(v => { tx(ctx, fx(v, 1), bx - 7, BY(v), { size: 13, color: C.GREY_C, align: 'right' }); seg(ctx, bx, BY(v), bx + bw, BY(v), K.grid, { width: 1 }); });
      const cw = bw / 4;
      Rw.forEach((r, i) => fade(ctx, G(p, i), () => {
        const x0 = bx + i * cw + 16, w = cw - 32;
        ctx.save(); ctx.globalAlpha *= 0.75; ctx.fillStyle = K.noise; ctx.fillRect(x0, BY(r.noise), w, BY(0) - BY(r.noise));
        ctx.fillStyle = K.err; ctx.fillRect(x0, BY(r.pred), w, BY(r.noise) - BY(r.pred)); ctx.restore();
        dot(ctx, x0 + w / 2, BY(r.mc), K.focus, 4.5);
        tx(ctx, fx(r.mc, 3), x0 + w / 2, BY(r.pred) - 14, { size: 13.5, color: C.WHITE });
        tx(ctx, names[i], x0 + w / 2, by + bh + 16, { size: 13, color: K.est, font: 'math' });
      }));
      tx(ctx, 'R(g) = 𝔼[Y − g(X)]^{2}', bx + bw / 2, by - 22, { size: 15, color: C.GREY_A, font: 'math' });
      legend(ctx, 560, 455, [['noise part 𝔼[Y − f(X)]^{2} = 0.16', K.noise, 'box'], ['gap ‖f − g‖^{2}_{2}', K.err, 'box'], ['Monte Carlo, 2 million draws', K.focus, 'dot']], { lh: 24 });
      legend(ctx, 90, 455, [['f, the regression function', K.truth], ['a predictor g', K.est]], { lh: 24 });
    }, { st: 0 });
    const r = Rw;
    s.step(`Predict <i>Y</i> by <span class="c-t"><i>f</i></span> itself. Its L<sub>2</sub> risk is the <span class="c-pi">noise variance</span> 0.4² = 0.16 and nothing more; two million fresh draws give ${fx(r[0].mc, 4)}.`, t => { t.mark(); });
    s.step(`Predict 0 everywhere. The risk is 0.16 plus the <span class="c-bad">squared L<sub>2</sub> distance</span> ‖<i>f</i> − <i>g</i>‖² = ${fx(r[1].gap, 2)}, the mean square of the shaded gap: ${fx(r[1].pred, 3)} predicted, ${fx(r[1].mc, 4)} measured.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Shift <i>f</i> up by 0.3. The gap is 0.3² = 0.09 at every <i>x</i>, so the risk is 0.16 + 0.09 = ${fx(r[2].pred, 2)}; measured ${fx(r[2].mc, 4)}.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`A straight line, <i>g</i>(<i>x</i>) = 1 − 2<i>x</i>, misses <i>f</i> badly: ‖<i>f</i> − <i>g</i>‖² = ${fx(r[3].gap, 3)} and the risk is ${fx(r[3].pred, 3)}, measured ${fx(r[3].mc, 4)}.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`In every case <i>R</i>(<i>g</i>) = 𝔼[<i>Y</i> − <i>f</i>(<i>X</i>)]² + ‖<i>f</i> − <i>g</i>‖²<sub>2</sub>, because the cross term has mean zero once you condition on <i>X</i>. The <span class="c-pi">first part</span> is the same for every <i>g</i> and the second is never negative, so no <i>g</i> has a smaller risk than <span class="c-t"><i>f</i></span>: the best prediction property.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 3: bounds in expectation and with high probability
  function sceneBounds() {
    const s = new Scene('#s-bounds');
    const Bd = D.bounds, H = Bd.hist50, r50 = Bd.rows.find(r => r.n === 50);
    const cmax = Math.max(...H.counts), xmax = H.edges[H.edges.length - 1];
    const P = axes({ x: 80, y: 60, w: 400, h: 320, xr: [0, xmax], yr: [0, cmax * 1.08], xt: [0, 0.04, 0.08, 0.12].filter(v => v <= xmax), yt: [0, 100, 200, 300, 400].filter(v => v <= cmax * 1.08), xlab: '‖f̂_{n} − f‖^{2}_{2} over 4000 samples of n = 50', ylab: 'count', fx: v => fx(v, 2) });
    const rows = Bd.rows.filter(r => r.n >= 50);
    const Q = axes({ x: 620, y: 60, w: 300, h: 320, xr: [40, 1000], yr: [0.003, 0.05], logx: true, logy: true, xt: [50, 100, 200, 400, 800], yt: [0.005, 0.01, 0.02, 0.04], xlab: 'sample size n', ylab: '𝔼‖f̂_{n} − f‖^{2}_{2}', ylabDx: 56, fy: v => String(v) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      hist(ctx, P, H.edges, H.counts, K.err, { alpha: 0.65, u: R(p, -1, 0) + 1 });
      fade(ctx, G(p, 1), () => {
        seg(ctx, P.X(r50.mean), P.y, P.X(r50.mean), P.y + P.h, K.bound, { width: 3 });
        tx(ctx, `mean ${fx(r50.mean, 4)}`, P.X(r50.mean) + 6, P.y + 8, { size: 14, color: K.bound, align: 'left' });
      });
      fade(ctx, G(p, 2), () => {
        [[r50.q90, 'δ = 0.10', 40], [r50.q95, 'δ = 0.05', 66]].forEach(([q, lab, dy]) => {
          seg(ctx, P.X(q), P.y + 20, P.X(q), P.y + P.h, K.dial, { width: 2.4, dash: [6, 4] });
          tx(ctx, `${lab}: ${fx(q, 4)}`, P.X(r50.q95) + 10, P.y + dy, { size: 14, color: K.dial, align: 'left' });
        });
      });
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        const curve = []; for (let n = 45; n <= 1000; n *= 1.05) curve.push([n, Bd.bias + Bd.sandwich / n]);
        polyline(ctx, Q, curve, K.bound, { width: 2.4, u: R(p, 2, 3) });
        polyline(ctx, Q, rows.map(r => [r.n, r.mean]), K.err, { width: 0.001, dots: true, r: 4.5 });
        fade(ctx, G(p, 4), () => {
          seg(ctx, Q.X(40), Q.Y(Bd.bias), Q.X(1000), Q.Y(Bd.bias), K.truth, { width: 2, dash: [6, 5] });
          tx(ctx, `floor ‖f̄ − f‖^{2} = ${fx(Bd.bias, 4)}`, Q.X(1000) - 4, Q.Y(Bd.bias) + 15, { size: 13.5, color: K.truth, align: 'right' });
        });
        tx(ctx, `${fx(Bd.bias, 4)} + ${fx(Bd.sandwich, 2)}/n`, Q.X(1000) - 4, Q.y + 12, { size: 14, color: K.bound, align: 'right', font: 'math' });
      });
    }, { st: 0 });
    s.step(`The estimator is least squares on the span of the first seven cosines, the constant included, fitted to <i>n</i> = 50 pairs. Its error ‖<i>f̂<sub>n</sub></i> − <i>f</i>‖² is random: the <span class="c-bad">histogram</span> shows it over 4000 independent samples, of which the ${Bd.beyond} largest errors lie beyond the right edge.`, t => { t.mark(); });
    s.step(`A bound in expectation controls the <span class="c-r">average</span>: 𝔼‖<i>f̂<sub>n</sub></i> − <i>f</i>‖² ≈ ${fx(r50.mean, 4)} here. About single samples it says little: by Markov's inequality, at most one in ten exceeds ten times the average.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`A bound with high probability names a level φ<sub><i>n</i></sub>(<span class="c-u">δ</span>) exceeded with probability at most <span class="c-u">δ</span>. The smallest such levels, measured on the 4000 samples, are ${fx(r50.q90, 4)} for <span class="c-u">δ</span> = 0.1 and ${fx(r50.q95, 4)} for <span class="c-u">δ</span> = 0.05, far below Markov's ${fx(10 * r50.mean, 2)} for <span class="c-u">δ</span> = 0.1.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`On the right, the mean error over 4000 samples at each <i>n</i> from 50 to 800. The <span class="c-r">gold curve</span> is ${fx(Bd.bias, 4)} + ${fx(Bd.sandwich, 3)}/<i>n</i>, the large-<i>n</i> formula computed in the check, and the <span class="c-bad">red dots</span> approach it as <i>n</i> grows. At <i>n</i> = 50 the measured mean ${fx(r50.mean, 4)} is still above the formula's ${fx(Bd.bias + Bd.sandwich / 50, 4)}, because the formula is only the large-<i>n</i> limit.`, t => { go(t, L, 3, 1.4); t.then(); t.mark(); });
    s.step(`The part that shrinks like 1/<i>n</i> is the price of estimating seven coefficients. The <span class="c-t">dashed floor</span> ${fx(Bd.bias, 4)} is what seven cosines cannot express of <i>f</i>; it stays however large <i>n</i> is, unless the class grows with <i>n</i>, as in the nonparametric part below.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 4: other measures of error
  function sceneMeasures() {
    const s = new Scene('#s-measures');
    const M = D.measures, fh = grid(M.fhat), fhx = x => { const i = Math.min(99, Math.floor(x * 100)), u = x * 100 - i; return lerp(M.fhat[i], M.fhat[i + 1], u); };
    const P = axes({ x: 80, y: 50, w: 520, h: 380, xr: [0, 1], yr: [-2, 2], xt: [0, 0.25, 0.5, 0.75, 1], yt: [-2, -1, 0, 1, 2], xlab: 'x', ylab: 'value' });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      scatter(ctx, P, M.x, M.y, K.obs, { r: 2.6, alpha: 0.45 });
      fade(ctx, Bt(p, 3, 4), () => band(ctx, P, x => Math.min(f(x), fhx(x)), x => Math.max(f(x), fhx(x)), K.err, { alpha: 0.35 }));
      fn(ctx, P, f, K.truth, { width: 3 });
      polyline(ctx, P, fh, K.est, { width: 2.8 });
      fade(ctx, G(p, 1), () => {
        const y0 = f(M.x0), y1 = fhx(M.x0);
        seg(ctx, P.X(M.x0), P.Y(y0), P.X(M.x0), P.Y(y1), K.err, { width: 4 });
        dot(ctx, P.X(M.x0), P.Y(y0), K.focus, 5);
        tx(ctx, 'x_{0} = 0.5', P.X(M.x0), P.y + P.h - 14, { size: 14, color: K.focus });
      });
      fade(ctx, G(p, 2), () => {
        const y0 = f(M.xsup), y1 = fhx(M.xsup);
        seg(ctx, P.X(M.xsup) + 3, P.Y(y0), P.X(M.xsup) + 3, P.Y(y1), K.err, { width: 5 });
        tx(ctx, 'largest gap', P.X(M.xsup) + 8, P.Y(-0.42), { size: 14, color: K.err, align: 'left' });
      });
      const items = [
        ['pointwise d_{0} at x_{0} = 0.5', fx(M.d0, 4), G(p, 1)],
        ['sup-norm d_{∞}', fx(M.dinf, 4), G(p, 2)],
        ['L_{1} error d_{1}', fx(M.d1, 4), G(p, 3)],
        ['L_{2} error d_{2} = ‖f̂_{n} − f‖^{2}_{2}', fx(M.d2sq, 4), G(p, 4)],
      ].map(r => [r[0], r[1], K.err, r[2]]);
      factRows(ctx, 640, 70, 290, items, { title: 'distances from f̂_{n} to f, one sample', h: 150 });
      legend(ctx, 650, 260, [['f', K.truth], ['f̂_{n}: seven-cosine least squares', K.est], ['the 50 pairs it saw', K.obs, 'dot']], { lh: 26 });
      fade(ctx, G(p, 4), () => tx(ctx, `d_{1} ≤ d_{2}^{1/2} ≤ d_{∞}:  ${fx(M.d1, 3)} ≤ ${fx(M.d2, 3)} ≤ ${fx(M.dinf, 3)}`, 785, 380, { size: 15, color: C.WHITE, font: 'math' }));
    }, { st: 0 });
    s.step(`One sample of 50 pairs and its fitted <span class="c-q"><i>f̂<sub>n</sub></i></span> beside the truth <span class="c-t"><i>f</i></span>. The notes list three kinds of distance between them, and the squared L<sub>2</sub> distance is one case of the third.`, t => { t.mark(); });
    s.step(`The <b>pointwise error</b> at a fixed <i>x</i><sub>0</sub> = 0.5 looks only there: <i>d</i><sub>0</sub> = |<i>f̂<sub>n</sub></i>(<i>x</i><sub>0</sub>) − <i>f</i>(<i>x</i><sub>0</sub>)| = ${fx(M.d0, 4)}. It is a local measure.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`The <b>sup-norm error</b> is the largest gap anywhere, for this sample at the left end <i>x</i> = ${fx(M.xsup, 0)}: <i>d</i><sub>∞</sub> = ${fx(M.dinf, 4)}.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`The <b>L<sub><i>p</i></sub> error</b> of the notes is <i>d<sub>p</sub></i> = ∫|<i>f̂<sub>n</sub></i> − <i>f</i>|<sup><i>p</i></sup> d<i>P<sub>X</sub></i>, an average under the law of <i>X</i>, with no <i>p</i>-th root. With <i>p</i> = 1 it is the mean height of the <span class="c-bad">shaded gap</span>: <i>d</i><sub>1</sub> = ${fx(M.d1, 4)}.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`With <i>p</i> = 2 it is the error the course uses, <i>d</i><sub>2</sub> = ‖<i>f̂<sub>n</sub></i> − <i>f</i>‖²<sub>2</sub> = ${fx(M.d2sq, 4)}. After taking <i>p</i>-th roots the errors cannot fall as <i>p</i> grows, because <i>P<sub>X</sub></i> has total mass 1, and the sup-norm caps them all: ${fx(M.d1, 3)} ≤ ${fx(M.d2, 3)} ≤ ${fx(M.dinf, 3)}.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 5: Figure 1, ERM and interpolation
  function sceneFig1() {
    const s = new Scene('#s-fig1');
    const M = D.measures, E = D.erm, ord = M.x.map((x, i) => [x, M.y[i]]).sort((a, b) => a[0] - b[0]), ic = [[0, ord[0][1]], ...ord, [1, ord[ord.length - 1][1]]], sm = grid(M.fhat);
    const mk = x0 => axes({ x: x0, y: 60, w: 250, h: 300, xr: [0, 1], yr: [-2, 2], xt: [0, 0.5, 1], yt: [-2, -1, 0, 1, 2], xlab: 'x', ylabDx: 34 });
    const A = [mk(70), mk(380), mk(690)];
    const L = layer(s, (ctx, p) => {
      A.forEach((P, i) => fade(ctx, i === 0 ? 1 : G(p, i), () => { P.draw(ctx); scatter(ctx, P, M.x, M.y, K.obs, { r: 2.8 }); }));
      tx(ctx, 'the data', A[0].x + 125, 40, { size: 15, color: C.GREY_A });
      fade(ctx, G(p, 1), () => {
        polyline(ctx, A[1], ic, K.est, { width: 2, u: R(p, 0, 1) });
        tx(ctx, 'f̂_{n}(X_{i}) = Y_{i} for every i', A[1].x + 125, 40, { size: 15, color: K.est });
      });
      fade(ctx, G(p, 2), () => {
        polyline(ctx, A[2], sm, K.est, { width: 2.6, u: R(p, 1, 2) });
        tx(ctx, 'least squares on seven cosines', A[2].x + 125, 40, { size: 15, color: K.est });
      });
      fade(ctx, G(p, 3), () => [A[1], A[2]].forEach(P => fn(ctx, P, f, K.truth, { width: 2.2, dash: [7, 5] })));
      const y0 = 420;
      fade(ctx, G(p, 1), () => tx(ctx, `empirical risk R_{n} = 0`, A[1].x + 125, y0, { size: 15, color: K.err }));
      fade(ctx, G(p, 2), () => tx(ctx, `empirical risk R_{n} = ${fx(E.smooth.emp, 4)}`, A[2].x + 125, y0, { size: 15, color: K.err }));
      fade(ctx, G(p, 3), () => {
        tx(ctx, `true risk R = ${fx(E.interp.risk, 4)}`, A[1].x + 125, y0 + 26, { size: 15, color: K.err });
        tx(ctx, `true risk R = ${fx(E.smooth.risk, 4)}`, A[2].x + 125, y0 + 26, { size: 15, color: K.err });
        tx(ctx, `R(f) = σ^{2} = 0.16`, A[0].x + 125, y0 + 26, { size: 15, color: K.noise });
      });
      fade(ctx, G(p, 4), () => {
        tx(ctx, `over 2000 samples: 𝔼‖f̂ − f‖^{2} = ${fx(E.avg.interp.mean, 4)}`, A[1].x + 125, y0 + 54, { size: 14.5, color: K.err });
        tx(ctx, `over 2000 samples: 𝔼‖f̂ − f‖^{2} = ${fx(E.avg.smooth.mean, 4)}`, A[2].x + 125, y0 + 54, { size: 14.5, color: K.err });
      });
    }, { st: 0 });
    s.step(`Figure 1 of the notes, redrawn with this page's model: 50 <span class="c-e">observations</span>. The notes do not publish the data behind their figure, so these points are a seeded sample of our own.`, t => { t.mark(); });
    s.step(`Minimise the empirical risk <i>R<sub>n</sub></i>(<i>g</i>) = (1/<i>n</i>)Σ(<i>Y<sub>i</sub></i> − <i>g</i>(<i>X<sub>i</sub></i>))² over all functions and any <span class="c-q">curve through every point</span> wins with <i>R<sub>n</sub></i> = 0. The middle panel joins the points in order and stays level beyond the outermost ones.`, t => { go(t, L, 1, 1.4); t.then(); t.mark(); });
    s.step(`Restrict <i>g</i> to a small class instead, the span of seven cosines, and minimise <i>R<sub>n</sub></i> there. The <span class="c-q">fit</span> no longer passes through the points; its empirical risk is ${fx(E.smooth.emp, 4)}.`, t => { go(t, L, 2, 1.4); t.then(); t.mark(); });
    s.step(`Now score both on 400,000 fresh pairs. The interpolant's true risk comes out at ${fx(E.interp.risk, 4)} and the cosine fit's at ${fx(E.smooth.risk, 4)}, against the floor <span class="c-pi">σ² = 0.16</span> that even <span class="c-t"><i>f</i></span> pays.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`Averaged over 2000 samples the estimation error is ${fx(E.avg.interp.mean, 4)} for the interpolant and ${fx(E.avg.smooth.mean, 4)} for the constrained fit, ${fx(E.avg.interp.mean / E.avg.smooth.mean, 1)} times smaller. The class must suit <i>f</i>: we chose seven cosines knowing it. With three, no fit has an error below ${fx(E.bias3, 4)}, more than the interpolant's average.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 6: misspecified linear model, Pythagoras, oracle
  function scenePythag() {
    const s = new Scene('#s-pythag');
    const M = D.measures, O = D.oracle;
    const P = axes({ x: 80, y: 50, w: 420, h: 340, xr: [0, 1], yr: [-2, 2], xt: [0, 0.5, 1], yt: [-2, -1, 0, 1, 2], xlab: 'x', ylab: 'value' });
    const fbar = x => O.fbar[0] + (O.fbar[1] - O.fbar[0]) * x, fhat = x => O.fhat[0] + (O.fhat[1] - O.fhat[0]) * x;
    const Q = axes({ x: 620, y: 300, w: 300, h: 140, xr: [20, 1000], yr: [0.44, 0.52], logx: true, xt: [25, 100, 400], yt: [0.44, 0.48, 0.52], xlab: 'n', ylab: '𝔼‖f̂ − f‖^{2}', ylabDx: 52, fy: v => fx(v, 2) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      scatter(ctx, P, M.x, M.y, K.obs, { r: 2.6, alpha: 0.5 });
      fn(ctx, P, f, K.truth, { width: 3 });
      fade(ctx, G(p, 1), () => { band(ctx, P, x => Math.min(f(x), fbar(x)), x => Math.max(f(x), fbar(x)), K.err, { alpha: 0.22 }); fn(ctx, P, fbar, K.truth, { width: 2.6, dash: [8, 6] }); });
      fade(ctx, G(p, 2), () => fn(ctx, P, fhat, K.est, { width: 2.6 }));
      key(ctx, 90, 470, [['f', K.truth], ['f̄: best line, the oracle', K.truth, [8, 6], G(p, 1)]], { lh: 24 });
      fade(ctx, G(p, 2), () => legend(ctx, 330, 470, [['f̂: least squares line', K.est]], { lh: 24 }));
      // right triangle: legs sqrt(stoch) and sqrt(approx), scaled
      fade(ctx, G(p, 3), () => {
        const sc = 300, ax = 640, ay = 230, a = Math.sqrt(O.approx) * sc, b = Math.sqrt(O.stoch) * sc;
        const ex = ax + a, ey = ay - b;
        seg(ctx, ax, ay, ex, ay, K.err, { width: 3 });
        seg(ctx, ex, ay, ex, ey, K.est, { width: 3 });
        seg(ctx, ax, ay, ex, ey, C.WHITE, { width: 2.4 });
        ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1; ctx.strokeRect(ex - 10, ay - 10, 10, 10); ctx.restore();
        dot(ctx, ax, ay, K.truth, 5); dot(ctx, ex, ay, K.truth, 5); dot(ctx, ex, ey, K.est, 5);
        tx(ctx, 'f', ax - 12, ay, { size: 16, color: K.truth });
        tx(ctx, 'f̄', ex + 14, ay + 4, { size: 16, color: K.truth });
        tx(ctx, 'f̂', ex + 14, ey - 4, { size: 16, color: K.est });
        tx(ctx, `‖f̄ − f‖^{2} = ${fx(O.approx, 5)}`, ax + a / 2, ay + 20, { size: 14, color: K.err });
        tx(ctx, `‖f̂ − f̄‖^{2} = ${fx(O.stoch, 5)}`, ex - 8, ey - 26, { size: 14, color: K.est, align: 'right' });
        tx(ctx, `longest side: ‖f̂ − f‖^{2} = ${fx(O.total, 5)}`, 780, 70, { size: 15, color: C.WHITE });
        tx(ctx, 'labels are the squares of the side lengths', 780, 96, { size: 13.5, color: C.GREY_B });
      });
      fade(ctx, G(p, 4), () => {
        Q.draw(ctx);
        seg(ctx, Q.X(20), Q.Y(O.approx), Q.X(1000), Q.Y(O.approx), K.truth, { width: 2, dash: [8, 6] });
        polyline(ctx, Q, O.rows.map(r => [r.n, r.mean]), K.err, { width: 2, dots: true, r: 4 });
      });
    }, { st: 0 });
    s.step(`The linear class <i>g</i>(<i>x</i>) = <i>a</i> + <i>bx</i> cannot hold sin(3π<i>x</i>): the model is misspecified. Start from the <span class="c-t">truth</span> and the same 50 <span class="c-e">pairs</span> as in Scenes 4 and 5.`, t => { t.mark(); });
    s.step(`The <span class="c-t">oracle <i>f̄</i></span> is the projection of <i>f</i> onto the class in L<sub>2</sub>(<i>P<sub>X</sub></i>), the best line for someone who knows <i>f</i> and <i>P<sub>X</sub></i>. Its <span class="c-bad">approximation error</span> ‖<i>f̄</i> − <i>f</i>‖² = ${fx(O.approx, 4)} is the systematic part no sample size removes.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`The statistician's <span class="c-q">least squares line</span> <i>f̂</i> is fitted to the data and lies close to the oracle: ‖<i>f̂</i> − <i>f̄</i>‖² = ${fx(O.stoch, 4)}.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Because <i>f̂</i> − <i>f̄</i> lies in the class and <i>f̄</i> − <i>f</i> is orthogonal to it, the squared lengths add as in a right triangle: ${fx(O.total, 5)} = ${fx(O.stoch, 5)} + ${fx(O.approx, 5)}.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`Averaged over 2000 samples at each <i>n</i>, the <span class="c-bad">error</span> falls from ${fx(O.rows[0].mean, 4)} at <i>n</i> = 25 to ${fx(O.rows[O.rows.length - 1].mean, 4)} at <i>n</i> = 800, toward the <span class="c-t">oracle's floor</span> ${fx(O.approx, 4)}. An oracle inequality is a proved bound of this shape: the floor plus a term φ<sub><i>n</i></sub> that tends to 0.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 7: Figure 2, structured vectors
  function sceneFig2() {
    const s = new Scene('#s-fig2');
    const Z = D.fig2;
    const mk = (x, y, yr) => axes({ x, y, w: 360, h: 150, xr: [0, 51], yr, xt: [1, 25, 50], yt: [], xlab: '', ylab: 'θ_{j}', ylabDx: 22, labFont: 'math' });
    const A = [mk(110, 60, [0, 1.05]), mk(540, 60, [-0.05, 1.05]), mk(110, 300, [-0.05, 1.05]), axes({ x: 540, y: 300, w: 360, h: 150, xr: [0, 51], yr: [-1.75, 1.6], xt: [1, 25, 50], yt: [], xlab: '', ylab: '' })];
    const side = (ctx, P, str) => { ctx.save(); ctx.translate(P.x - 22, P.y + P.h / 2); ctx.rotate(-Math.PI / 2); tx(ctx, str, 0, 0, { size: 14, color: C.GREY_B, font: 'math' }); ctx.restore(); };
    const titles = ['Monotone', 'Smooth', 'Piecewise constant', 'Smooth in a different basis'];
    const L = layer(s, (ctx, p) => {
      [Z.mono, Z.smooth, Z.pc, Z.other].forEach((v, i) => fade(ctx, G(p, i), () => {
        const P = A[i];
        P.draw(ctx);
        tx(ctx, titles[i], P.x + P.w / 2, P.y - 18, { size: 15, color: C.GREY_A });
        if (i < 3) stems(ctx, P, v, K.truth, { stem: false, hollow: true, r: 3.3, color: j => (i === 2 && j > 0 && v[j] !== v[j - 1]) ? K.focus : K.truth });
        else {      // θ = Ψμ leaves before μ = Ψ^⊤θ comes in, on the same scale
          fade(ctx, 1 - R(p, 3, 3.5), () => { side(ctx, P, 'θ_{j}'); stems(ctx, P, v, K.truth, { stem: false, hollow: true, r: 3.3 }); });
          fade(ctx, In(p, 4), () => { side(ctx, P, 'μ_{j}'); stems(ctx, P, Z.smooth, K.truth, { stem: false, hollow: true, r: 3.3 }); });
        }
        tx(ctx, 'j', P.x + P.w / 2, P.y + P.h + 30, { size: 14, color: C.GREY_B, font: 'math' });
      }));
      fade(ctx, In(p, 4), () => tx(ctx, 'Ψ^{⊤}θ = μ', A[3].x + A[3].w - 10, A[3].y + A[3].h - 14, { size: 15, color: K.focus, align: 'right', font: 'math' }));
    }, { st: 0 });
    s.step(`Figure 2 of the notes, redrawn with vectors of our own: θ ∈ ℝ<sup>50</sup> with structure, plotted coordinate by coordinate, each panel on its own scale. A <b>monotone</b> vector satisfies θ<sub>1</sub> ≥ θ<sub>2</sub> ≥ … ≥ θ<sub>50</sub>; this one is θ<sub><i>j</i></sub> = 1/<i>j</i>.`, t => { t.mark(); });
    s.step(`A <b>smooth</b> vector changes little between neighbours, |θ<sub><i>i</i></sub> − θ<sub><i>j</i></sub>| ≤ <i>C</i>|<i>i</i> − <i>j</i>|<sup>α</sup> for some α &gt; 0 and a small <i>C</i>: here a sampled cosine.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`A <b>piecewise constant</b> vector has few jumps, Σ<sub><i>j</i></sub> 𝟙(θ<sub><i>j</i>+1</sub> ≠ θ<sub><i>j</i></sub>) ≤ <i>k</i>. This one has ${Z.jumps} jumps, marked in <span class="c-a">yellow</span>: its increments are ${Z.jumps}-sparse.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`The fourth vector is θ = Ψμ, the smooth vector μ rotated by a random 50 × 50 orthogonal matrix Ψ. Coordinate by coordinate its order shows no pattern.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`Rotate back with Ψ<sup>⊤</sup> and the smooth vector μ returns (to within 7 × 10<sup>−16</sup> in the check). The notes add that structure often becomes sparsity in a suitable basis: a piecewise constant vector has sparse increments, and a smooth function has few large trigonometric coefficients.`, t => { go(t, L, 4, 1.6); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 8: the price of not knowing the support
  function sceneCount() {
    const s = new Scene('#s-count');
    const Cn = D.count['1000'], k5 = Cn[4], k20 = Cn[19], Sm = D.count_small;
    const P = axes({ x: 560, y: 60, w: 360, h: 330, xr: [0, 20], yr: [0, 110], xt: [0, 5, 10, 15, 20], yt: [0, 25, 50, 75, 100], xlab: 'sparsity k', ylab: 'log of a count', ylabDx: 40 });
    const theta = [0, 0, 0.9, 0, 0, 0, 0, -0.6, 0, 0, 0, 0, 0, 0.75, 0, 0, 0, 0, 0, 0];
    const S = axes({ x: 70, y: 110, w: 380, h: 150, xr: [0, 21], yr: [-1, 1], xt: [1, 10, 20], yt: [], zero: true });
    const L = layer(s, (ctx, p) => {
      S.draw(ctx);
      stems(ctx, S, theta, K.truth, { color: j => theta[j] !== 0 ? K.focus : C.GREY_C, r: 3.6 });
      tx(ctx, 'a 3-sparse θ ∈ ℝ^{20}: |θ|_{0} = 3', S.x + S.w / 2, 80, { size: 15, color: C.GREY_A });
      fade(ctx, G(p, 1), () => {
        tx(ctx, 'possible supports with at most 3 coordinates:', 260, 330, { size: 14.5, color: C.GREY_A });
        tx(ctx, `${Sm.terms.join(' + ')} = ${Sm.total}`, 260, 360, { size: 17, color: K.size });
        tx(ctx, `log ${Sm.total} = ${fx(Sm.log, 2)} ≤ 3 log(e·20/3) = ${fx(Sm.bound, 2)}`, 260, 392, { size: 15, color: K.bound });
      });
      fade(ctx, G(p, 2), () => {
        P.draw(ctx);
        polyline(ctx, P, Cn.map(r => [r.k, r.logsum]), K.size, { width: 3, u: R(p, 1, 2) });
        tx(ctx, 'd = 1000', P.x + 8, P.y + 12, { size: 14, color: C.GREY_B, align: 'left' });
      });
      fade(ctx, G(p, 3), () => polyline(ctx, P, Cn.map(r => [r.k, r.bound]), K.bound, { width: 2.4, dash: [7, 5], u: R(p, 2, 3) }));
      fade(ctx, G(p, 2), () => key(ctx, 570, 460, [['log Σ_{j ≤ k} C(d, j)', K.size], ['k log(ed/k)', K.bound, [7, 5], G(p, 3)]], { lh: 26 }));
      fade(ctx, G(p, 4), () => {
        [k5, k20].forEach(r => { dot(ctx, P.X(r.k), P.Y(r.logsum), K.focus, 5); tx(ctx, `${fx(r.logsum, 2)} ≤ ${fx(r.bound, 2)}`, P.X(r.k) + (r.k > 10 ? -2 : 12), P.Y(r.logsum) + (r.k > 10 ? 74 : 18), { size: 13.5, color: K.focus, align: r.k > 10 ? 'right' : 'left' }); });
      });
    }, { st: 0 });
    s.step(`A vector is <i>k</i>-sparse when at most <span class="c-n"><i>k</i></span> of its coordinates are nonzero; |θ|<sub>0</sub> counts them. Here <i>d</i> = 20 and the <span class="c-a">three nonzero coordinates</span> are the support.`, t => { t.mark(); });
    s.step(`If the support were known you would fit <i>k</i> coefficients, and the bound (1) would be of order <i>k</i>/<i>n</i> instead of <i>d</i>/<i>n</i>. It is not known, and there are Σ<sub><i>j</i>≤3</sub> C(20, <i>j</i>) = ${Sm.total} candidate supports to search.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`For <span class="c-n"><i>d</i> = 1000</span> the natural log of the number of supports grows with <i>k</i> as the <span class="c-n">green curve</span>. The search adds a term of the order of that log divided by <i>n</i>.`, t => { go(t, L, 2, 1.2); t.then(); t.mark(); });
    s.step(`The notes replace it by <span class="c-r"><i>k</i> log(<i>ed</i>/<i>k</i>)</span>, from Σ<sub><i>j</i>≤<i>k</i></sub> C(<i>d</i>, <i>j</i>) ≤ (<i>ed</i>/<i>k</i>)<sup><i>k</i></sup>. For <i>k</i> from 1 to 20 the two curves differ by less than 2.6.`, t => { go(t, L, 3, 1.2); t.then(); t.mark(); });
    s.step(`At <i>k</i> = 5 the exact log count is ${fx(k5.logsum, 2)} and the bound ${fx(k5.bound, 2)}; at <i>k</i> = 20, ${fx(k20.logsum, 2)} and ${fx(k20.bound, 2)}. So not knowing the support turns <i>k</i>/<i>n</i> into <i>k</i> log(<i>ed</i>/<i>k</i>)/<i>n</i>, up to constants. The extra factor is a logarithm, ${fx(k5.bound / 5, 1)} at <i>k</i> = 5, and the result is still far below <i>d</i>/<i>n</i>.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 9: nonparametric bias-variance
  function sceneNonpar() {
    const s = new Scene('#s-nonpar');
    const N = D.nonpar, rows = N.rows, best = rows.find(r => r.k0 === N.best), r5 = rows.find(r => r.k0 === 5);
    const S = axes({ x: 70, y: 70, w: 400, h: 280, xr: [-21, 21], yr: [0, 1.2], xt: [-20, -10, 0, 10, 20], yt: [0, 0.5, 1], xlab: 'frequency k', ylab: '|α_{k}|', ylabDx: 38 });
    const P = axes({ x: 580, y: 70, w: 340, h: 280, xr: [0, 40], yr: [0, 1.2], xt: [0, 10, 20, 30, 40], yt: [0, 0.4, 0.8, 1.2], xlab: 'cut-off k_{0}', ylab: 'risk', ylabDx: 40 });
    const alpha = k => (k === 0 ? 1 : 1 / Math.abs(k));
    const L = layer(s, (ctx, p) => {
      S.draw(ctx);
      const k0 = p.k0, kc = Math.round(k0);
      for (let k = -20; k <= 20; k++) {
        const kept = Math.abs(k) <= kc;
        const col = G(p, 1) > 0.5 ? (kept ? K.truth : K.err) : K.truth;
        seg(ctx, S.X(k), S.Y(0), S.X(k), S.Y(alpha(k)), col, { width: 2.2 });
        dot(ctx, S.X(k), S.Y(alpha(k)), col, 3.4);
        if (kept && G(p, 2) > 0.01) fade(ctx, G(p, 2), () => {
          const e = 0.0707 * S.h / 1.2, y = S.Y(alpha(k));
          seg(ctx, S.X(k) + 4, y - e, S.X(k) + 4, y + e, K.noise, { width: 2 });
          seg(ctx, S.X(k) + 1, y - e, S.X(k) + 7, y - e, K.noise, { width: 1.5 });
          seg(ctx, S.X(k) + 1, y + e, S.X(k) + 7, y + e, K.noise, { width: 1.5 });
        });
      }
      fade(ctx, G(p, 1), () => {
        ctx.save(); ctx.globalAlpha *= 0.12; ctx.fillStyle = K.dial; ctx.fillRect(S.X(-k0 - 0.5), S.y, S.X(k0 + 0.5) - S.X(-k0 - 0.5), S.h); ctx.restore();
        tx(ctx, `k_{0} = ${kc}`, S.X(0), S.y - 14, { size: 15, color: K.dial });
      });
      fade(ctx, G(p, 3), () => {
        P.draw(ctx);
        polyline(ctx, P, rows.map(r => [r.k0, r.approx]), K.err, { width: 2.2, dash: [7, 5], u: R(p, 2, 3) });
        polyline(ctx, P, rows.map(r => [r.k0, r.stoch]), K.noise, { width: 2.2, u: R(p, 2, 3) });
        polyline(ctx, P, rows.map(r => [r.k0, r.total]), K.err, { width: 3, u: R(p, 2, 3) });
        dot(ctx, P.X(best.k0), P.Y(best.total), K.focus, 6);
        tx(ctx, `best k₀ = ${best.k0}, risk ${fx(best.total, 4)}`, P.X(best.k0) - 8, P.Y(0.6), { size: 14, color: K.focus, align: 'left' });
      });
      fade(ctx, G(p, 4), () => polyline(ctx, P, rows.filter(r => r.k0 >= 1).map(r => [r.k0, Math.pow(r.k0, 1 - 2 * N.gamma)]), K.bound, { width: 2.2, dash: [3, 4] }));
      fade(ctx, 1 - R(p, 0, 0.5), () => legend(ctx, 70, 430, [['the coefficients with |k| ≤ 20', K.truth]], { lh: 25 }));
      key(ctx, 70, 430, [['kept and estimated', K.truth, [], In(p, 1)], ['discarded: approximation error', K.err, [], In(p, 1)], ['noise level ±σ/√n of a kept coefficient', K.noise, [], G(p, 2)]], { lh: 25 });
      fade(ctx, G(p, 3), () => key(ctx, 590, 430, [['total risk', K.err], ['Σ_{|k| > k₀} α_{k}^{2}', K.err, [7, 5]], ['(2k₀ + 1)σ^{2}/n', K.noise], ['k₀^{1−2γ}: too small a constant', K.bound, [3, 4], G(p, 4)]], { lh: 24, size: 13 }));
    }, { st: 0, k0: 20 });
    s.step(`A function is its sequence of coefficients α<sub><i>k</i></sub> in an orthonormal basis. Take α<sub>0</sub> = 1 and |α<sub><i>k</i></sub>| = <i>C</i>|<i>k</i>|<sup>−γ</sup> for <i>k</i> ≠ 0 with <i>C</i> = 1 and γ = 1, the kind of decay the notes use for smoothness, and observe each coefficient with noise of level σ/√<i>n</i>, σ = 1 and <i>n</i> = 200.`, t => { t.mark(); });
    s.step(`Keep the 2<i>k</i><sub>0</sub> + 1 coefficients with |<i>k</i>| ≤ <span class="c-u"><i>k</i><sub>0</sub></span> and set the rest to zero. With <i>k</i><sub>0</sub> = 5 the <span class="c-bad">discarded tail</span> costs Σ<sub>|<i>k</i>|&gt;5</sub> α<sub><i>k</i></sub>² = ${fx(r5.approx, 4)}.`, t => { t.to(L, { st: 1, k0: 5 }, { dur: 1.2 }); t.then(); t.mark(); });
    s.step(`Each kept coefficient is estimated with variance σ²/<i>n</i>, so the stochastic term has mean (2<i>k</i><sub>0</sub> + 1)σ²/<i>n</i> = 11/200 = ${fx(r5.stoch, 3)}. More coefficients mean less bias and more variance.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`On the right, <span class="c-u"><i>k</i><sub>0</sub></span> runs from 0 to 40 (the total at 0, ${fx(rows[0].total, 2)}, is off the top). The <span class="c-bad">total</span> is smallest at <i>k</i><sub>0</sub> = ${best.k0}, risk ${fx(best.total, 4)}: the bias and variance trade-off. With the noise simulated 20,000 times the risk there is ${fx(N.mc[String(best.k0)].mc, 4)}, standard error ${fx(N.mc[String(best.k0)].se, 4)}.`, t => { t.to(L, { st: 3, k0: best.k0 }, { dur: 1.4 }); t.then(); t.mark(); });
    s.step(`The notes bound the tail by <i>Ck</i><sub>0</sub><sup>1−2γ</sup>, where <i>C</i> is a new constant. Reuse the old one, <i>C</i> = 1, and you get the <span class="c-r">dotted curve</span> <i>k</i><sub>0</sub><sup>1−2γ</sup> = 1/<i>k</i><sub>0</sub>, which has the right shape but lies below the dashed tail. How large the second <i>C</i> must be is the exercise of footnote 4, worked in the fold below.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 10: matrix model
  function sceneMatrix() {
    const s = new Scene('#s-matrix');
    const Mx = D.matrix, cs = 6.5, vm = 2.2;
    const add = (A, B) => A.map((r, i) => r.map((v, j) => v + B[i][j]));
    const Mm = add(Mx.S, Mx.N);
    const P = axes({ x: 640, y: 320, w: 280, h: 130, xr: [0, 21], yr: [0, 13], xt: [1, 5, 10, 15, 20], yt: [0, 4, 8, 12], xlab: 'index j', ylab: 'λ_{j}(M)', ylabDx: 34 });
    const L = layer(s, (ctx, p) => {
      heat(ctx, 40, 70, Mx.S, cs, { vmax: vm, label: 'S: rank 2', labelColor: K.truth });
      fade(ctx, G(p, 1), () => {
        tx(ctx, '+', 197, 167, { size: 26, color: C.GREY_A });
        heat(ctx, 225, 70, Mx.N, cs, { vmax: vm, pos: K.noise, neg: C.MAROON, label: 'N: noise, σ = 0.5', labelColor: K.noise });
        tx(ctx, '=', 382, 167, { size: 26, color: C.GREY_A });
        heat(ctx, 410, 70, Mm, cs, { vmax: vm, pos: K.obs, neg: C.MAROON, label: 'M = S + N, observed', labelColor: K.obs });
      });
      fade(ctx, G(p, 2), () => {
        P.draw(ctx);
        Mx.sv.forEach((v, i) => { const x = P.X(i + 1); seg(ctx, x, P.Y(0), x, P.Y(v), i < 2 && G(p, 3) > 0.5 ? K.focus : K.spec, { width: 5, cap: 'butt' }); });
        Mx.svS.forEach((v, i) => seg(ctx, P.X(i + 1) - 7, P.Y(v), P.X(i + 1) + 7, P.Y(v), K.truth, { width: 2.5 }));
        seg(ctx, P.X(0), P.Y(Mx.nop), P.X(21), P.Y(Mx.nop), K.bound, { width: 1.8, dash: [6, 4] });
        tx(ctx, `‖N‖_{op} = ${fx(Mx.nop, 2)}`, P.X(21), P.Y(Mx.nop) - 12, { size: 13.5, color: K.bound, align: 'right' });
        vec(ctx, 545, 272, 632, 308, C.GREY_C, { width: 1.6 });
        tx(ctx, 'singular values of M', 590, 318, { size: 13.5, color: C.GREY_B, align: 'right' });
      });
      fade(ctx, G(p, 3), () => {
        vec(ctx, 548, 160, 590, 160, C.GREY_B, { width: 1.8 });
        heat(ctx, 600, 70, Mx.Shat, cs, { vmax: vm, pos: K.est, neg: C.MAROON, label: 'Ŝ: keep the top two', labelColor: K.est, u: R(p, 2, 3) });
      });
      fade(ctx, G(p, 4), () => facts(ctx, 40, 330, 360, [
        ['‖M − S‖^{2}_{F}, use M as is', fx(Mx.errM, 2), K.err],
        ['‖Ŝ − S‖^{2}_{F}, truncated SVD', fx(Mx.errS, 2), K.err],
        ['the same, mean of 2000 noise draws', fx(Mx.avgS, 2), K.err],
        ['r(m_{1} + m_{2} − r)σ^{2} = 96·0.25', '24', K.bound],
      ], { title: 'squared Frobenius error', lw: 220 }));
    }, { st: 0 });
    s.step(`Matrix models observe <i>M</i> = <i>S</i> + <i>N</i>. Here the <span class="c-t">signal <i>S</i></span> is a 30 × 20 matrix of rank 2, drawn as a heat map: teal positive, rose negative, full colour from 2.2 on. Rank 2 means that each row is a mix of the same two profiles, as in the notes' Netflix example.`, t => { t.mark(); });
    s.step(`Add <span class="c-pi">noise</span> with independent N(0, 0.5²) entries. In the <span class="c-e">observation <i>M</i></span> the two profiles are hard to see.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`The <span class="c-h">singular values</span> of <i>M</i> show the structure: two stand out, at ${fx(Mx.sv[0], 2)} and ${fx(Mx.sv[1], 2)}, against 12 and 7 for the signal (teal ticks). The rest lie below the noise level <span class="c-r">‖<i>N</i>‖<sub>op</sub> = ${fx(Mx.nop, 2)}</span>, as they must when <i>S</i> has rank 2 (Weyl's inequality).`, t => { go(t, L, 2, 1.2); t.then(); t.mark(); });
    s.step(`Keep the top two singular triples and drop the rest: the <span class="c-q">estimate Ŝ</span>. We use the fact that the rank is 2; the singular directions are learned from <i>M</i>.`, t => { go(t, L, 3, 1.2); t.then(); t.mark(); });
    s.step(`Using <i>M</i> as is costs ‖<i>M</i> − <i>S</i>‖²<sub>F</sub> = ${fx(Mx.errM, 2)}, about σ² for each of the 600 entries. The truncated estimate costs ${fx(Mx.errS, 2)}, and ${fx(Mx.avgS, 2)} on average over 2000 noise draws. A 30 × 20 matrix of rank 2 has 2(30 + 20 − 2) = 96 free parameters, and 96σ² = 24. Chapter 4 proves upper bounds of the order rank × max(<i>m</i><sub>1</sub>, <i>m</i><sub>2</sub>) × σ².`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 11: testing and minimax lower bounds
  function sceneTest() {
    const s = new Scene('#s-test');
    const T = D.test, n = T.n, sd = 1 / Math.sqrt(n);
    const P = axes({ x: 70, y: 70, w: 440, h: 300, xr: [-0.6, 1.4], yr: [0, 3.0], xt: [-0.5, 0, 0.5, 1], yt: [0, 1, 2, 3], xlab: 'sample mean X̄ of n = 50 draws', ylab: 'density', fx: v => fx(v, 1) });
    const Q = axes({ x: 620, y: 70, w: 300, h: 300, xr: [0, 0.85], yr: [0, 1.05], xt: [0, 0.2, 0.4, 0.6, 0.8], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'separation |θ − θ′|', ylab: 'type I + type II error', ylabDx: 46, fx: v => fx(v, 1), fy: v => fx(v, 2) });
    const dens = (x, m) => F.phi((x - m) / sd) / sd;
    const row = dl => T.rows.find(r => Math.abs(r.delta - dl) < 1e-9);
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      const dl = p.delta, c = dl / 2;
      band(ctx, P, () => 0, x => (x > c ? dens(x, 0) : 0), K.err, { alpha: 0.45, n: 300 });
      band(ctx, P, () => 0, x => (x <= c ? dens(x, dl) : 0), K.err, { alpha: 0.45, n: 300 });
      fn(ctx, P, x => dens(x, 0), K.truth, { width: 2.6, n: 300 });
      fn(ctx, P, x => dens(x, dl), K.est, { width: 2.6, n: 300 });
      seg(ctx, P.X(c), P.y + 10, P.X(c), P.y + P.h, K.dial, { width: 2, dash: [6, 4] });
      tx(ctx, 'N(θ, 1/n), θ = 0', P.x + 6, P.y - 18, { size: 14, color: K.truth, align: 'left' });
      tx(ctx, `N(θ′, 1/n), θ′ = ${fx(dl, 2)}`, P.x + P.w - 6, P.y - 18, { size: 14, color: K.est, align: 'right' });
      const err = 2 * F.Phi(-Math.sqrt(n) * dl / 2);
      tx(ctx, `type I + type II error: ${fx(err, 4)}`, P.X(c), P.y + P.h + 58, { size: 15, color: K.err });
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        fn(ctx, Q, x => 2 * F.Phi(-Math.sqrt(n) * x / 2), K.err, { width: 2.6, a: 0, b: 0.85, u: R(p, 2, 3) });
        T.rows.forEach(r => dot(ctx, Q.X(r.delta), Q.Y(r.mc), K.focus, 4));
        dot(ctx, Q.X(dl), Q.Y(err), K.dial, 6, { hollow: true, width: 2.2 });
      });
      fade(ctx, G(p, 4), () => {
        [1, 2, 4].forEach(z => {
          const x1 = z / Math.sqrt(n);
          seg(ctx, Q.X(x1), Q.y + 2, Q.X(x1), Q.y + Q.h, K.bound, { width: 2, dash: [5, 4] });
          tx(ctx, `${z}/√n`, Q.X(x1), Q.y - 10, { size: 14, color: K.bound });
        });
      });
    }, { st: 0, delta: 0.8 });
    const r8 = row(0.8), r4 = row(0.4), r1 = row(0.1);
    s.step(`Can any estimator beat <i>d</i>/<i>n</i>? Lower bounds come from tests. Take <i>n</i> = 50 draws from N(<span class="c-t">θ</span>, 1) or from N(<span class="c-q">θ′</span>, 1); the sample mean has spread 1/√50. At distance 0.8 the two laws barely overlap: for the test that cuts at the midpoint, the type I and type II error probabilities add up to ${fx(r8.theory, 4)}.`, t => { t.mark(); });
    s.step(`Halve the distance to 0.4. The <span class="c-bad">overlap</span> is the smallest sum of type I and type II error that any test can reach, and the midpoint test reaches it. It grows to ${fx(r4.theory, 4)}.`, t => { t.to(L, { st: 1, delta: 0.4 }, { dur: 1.3 }); t.then(); t.mark(); });
    s.step(`At 0.1 the two laws nearly coincide and the best sum is ${fx(r1.theory, 4)}; a coin flip has sum 1. So for any estimator, one of the two values makes it err by at least half their distance with probability at least 0.36.`, t => { t.to(L, { st: 2, delta: 0.1 }, { dur: 1.3 }); t.then(); t.mark(); });
    s.step(`The whole curve is 2Φ(−√<i>n</i>|θ − θ′|/2); the <span class="c-a">yellow dots</span> are 200,000 simulated tests at each distance and fall on it, and the ring marks the pair on the left, now at distance 0.4. The curve depends on the distance only through √<i>n</i>|θ − θ′|.`, t => { t.to(L, { st: 3, delta: 0.4 }, { dur: 1.3 }); t.then(); t.mark(); });
    s.step(`At distance <span class="c-r">1/√<i>n</i></span> the best sum of errors is still ${fx(T.unit['1'], 2)}, at 2/√<i>n</i> it is ${fx(T.unit['2'], 2)}, at 4/√<i>n</i> only ${fx(T.unit['4'], 2)}. In ℝ<sup><i>d</i></sup> Chapter 5 takes a number of hypotheses exponential in <i>d</i>, all at mutual distances of order √(<i>d</i>/<i>n</i>) with a small constant. Two of them alone may be easy to tell apart, but no test picks the right one among so many reliably. That gives the lower bound <i>c</i> <i>d</i>/<i>n</i>.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  [sceneRegfn, sceneRisk, sceneBounds, sceneMeasures, sceneFig1, scenePythag, sceneFig2, sceneCount, sceneNonpar, sceneMatrix, sceneTest].forEach(fnc => {
    try { fnc(); } catch (e) { console.error(fnc.name, e); }
  });
  Companion.applyOnly();
}());
