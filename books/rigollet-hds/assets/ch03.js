/* Rigollet, High-Dimensional Statistics (2015), Chapter 3: scenes. Data: window.CH03 (assets/ch03-data.js,
 * written by checks/ch03_misspec.py). Drawing helpers: assets/fig.js (HdsFig). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = HdsFig, K = F.K, D = window.CH03;
  const { seg, dot, tx, fade, layer, axes, polyline, legend, facts, heat, panel, G, R, fx, sciC, sciH, lerp, clamp } = F;
  const go = (t, L, k, dur = 0.9) => t.to(L, { st: k }, { dur });
  const zip = (xs, ys) => xs.map((x, i) => [x, ys[i]]);
  const f4 = v => fx(v, 4), f5 = v => fx(v, 5);
  // Scientific form with the mantissa rounded first, so that 9.97e-4 prints as 1.0 × 10^-3 and not as 10.0 × 10^-4.
  const sciParts = (v, d) => { const [m, e] = v.toExponential(d).split('e'); return [m, F.minus(String(+e))]; };
  const eH = (v, d = 1) => { const [m, e] = sciParts(v, d); return `${m} × 10<sup>${e}</sup>`; };
  const eC = (v, d = 1) => { const [m, e] = sciParts(v, d); return `${m}×10^{${e}}`; };
  // On at step k only, and gone half-way to the neighbouring steps: two texts at one place never overlap.
  // A legend whose rows fade one by one: items [[label, color, dash, opacity]].
  const key = (ctx, x, y, items, o = {}) => items.forEach((it, i) => fade(ctx, it[3] ?? 1, () => legend(ctx, x, y + i * (o.lh ?? 22), [[it[0], it[1], it[2]]], o)));
  // One picture replaced by another in the same place: Out finishes before the new one starts, In starts after it.
  const Out = (p, k) => 1 - clamp(2.2 * (p.st - k + 1)), In = (p, k) => clamp(1 - 2.2 * (k - p.st));
  const Only = (p, k) => clamp(1 - 2.2 * Math.abs(p.st - k));
  // A label on a dark plate, so a curve passing behind it cannot cross the letters.
  function lab(ctx, str, x, y, o = {}) {
    const size = o.size ?? 14, w = F.tw(ctx, str, o) + 8, al = o.align ?? 'center';
    const x0 = al === 'left' ? x - 4 : al === 'right' ? x - w + 4 : x - w / 2;
    ctx.save(); ctx.fillStyle = 'rgba(0, 0, 0, 0.88)'; ctx.fillRect(x0, y - size * 0.75, w, size * 1.3); ctx.restore();
    tx(ctx, str, x, y, o);
  }
  // A step function on [0, 1] with equal cells, values vals, on axes P.
  function stepFn(ctx, P, vals, color, o = {}) {
    const m = vals.length, pts = [];
    vals.forEach((v, i) => { pts.push([i / m, v]); pts.push([(i + 1) / m, v]); });
    polyline(ctx, P, pts, color, o);
  }
  // A Haar function psi_jk drawn on axes P (support [k 2^-j, (k+1) 2^-j)).
  function haarPts(j, k, a, b) {
    const h = Math.pow(2, j / 2), l = k / Math.pow(2, j), m = (k + 0.5) / Math.pow(2, j), r = (k + 1) / Math.pow(2, j);
    return [[a, 0], [l, 0], [l, h], [m, h], [m, -h], [r, -h], [r, 0], [b, 0]];
  }

  // ================================================================== Scene 1: dictionary, oracle, least squares
  function sceneOracle() {
    const s = new Scene('#s-oracle');
    const A = D.A, g = A.grid;
    const P = axes({ x: 80, y: 40, w: 470, h: 370, xr: [0, 1], yr: [-2.7, 2.7], xt: [0, 0.25, 0.5, 0.75, 1], yt: [-2, -1, 0, 1, 2], xlab: 'x', ylab: 'value', fx: v => String(v) });
    const Q = axes({ x: 640, y: 50, w: 280, h: 150, xr: [0, 1], yr: [-3, 3], xt: [0, 0.5, 1], yt: [-2, 0, 2], fx: v => String(v) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      F.scatter(ctx, P, A.x, A.y, K.obs, { r: 3, alpha: 0.85 });
      polyline(ctx, P, zip(g, A.f), K.truth, { width: 3 });
      fade(ctx, G(p, 1), () => {
        Q.draw(ctx);
        tx(ctx, `dictionary ϕ_{1}, …, ϕ_{${A.M1}}: Legendre on [0, 1]`, Q.x + Q.w / 2, Q.y - 16, { size: 14, color: C.GREY_A });
        for (let j = 0; j < A.M1; j++) polyline(ctx, Q, zip(g, A.dict[j]), C.WHITE, { width: 1.6, u: R(p, 0, 1) });
      });
      fade(ctx, G(p, 2), () => polyline(ctx, P, zip(g, A.fbar), K.truth, { width: 2.6, dash: [9, 6] }));
      fade(ctx, G(p, 3), () => polyline(ctx, P, zip(g, A.fhat), K.est, { width: 2.8 }));
      fade(ctx, G(p, 4), () => {
        const sc = 520, ax = 650, ay = 430, a = Math.sqrt(A.app) * sc, b = Math.sqrt(A.sto) * sc;
        const ex = ax + a, ey = ay - b;
        seg(ctx, ax, ay, ex, ay, K.err, { width: 3 });
        seg(ctx, ex, ay, ex, ey, K.est, { width: 3 });
        seg(ctx, ax, ay, ex, ey, C.WHITE, { width: 2.2 });
        ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1; ctx.strokeRect(ex - 10, ay - 10, 10, 10); ctx.restore();
        dot(ctx, ax, ay, K.truth, 5); dot(ctx, ex, ay, K.truth, 5); dot(ctx, ex, ey, K.est, 5);
        tx(ctx, 'f', ax - 12, ay + 2, { size: 16, color: K.truth, font: 'math' });
        tx(ctx, 'f̄', ex + 10, ay + 14, { size: 16, color: K.truth, align: 'left' });
        tx(ctx, 'f̂', ex + 10, ey - 6, { size: 16, color: K.est, align: 'left' });
        tx(ctx, `oracle ${f5(A.app)}`, ax + a / 2, ay + 22, { size: 14, color: K.err });
        tx(ctx, `+ ${f5(A.sto)}`, ex + 10, (ay + ey) / 2, { size: 14, color: K.est, align: 'left' });
        tx(ctx, `= ${f5(A.tot)}`, (ax + ex) / 2 - 12, (ay + ey) / 2 - 12, { size: 14, color: C.WHITE, align: 'right' });
        tx(ctx, 'MSE splits like a right triangle in ℝ^{n}', 780, 250, { size: 14, color: C.GREY_B });
      });
      legend(ctx, 90, 470, [['observations Y_{i}', K.obs, 'dot'], ['f, the regression function', K.truth]], { lh: 24 });
      key(ctx, 360, 470, [['oracle f̄ (needs f)', K.truth, [9, 6], G(p, 2)], ['least squares f̂', K.est, null, G(p, 3)]], { lh: 24 });
    }, { st: 0 });
    s.step(`Chapter 3 no longer assumes <i>f</i> is linear. Here <span class="c-t"><i>f</i>(<i>x</i>) = 1.2 tanh(10(<i>x</i> − 0.45))</span>, a near-step, is observed at <span class="c-n"><i>n</i> = ${A.n}</span> fixed design points with noise σ = ${A.sigma}: the <span class="c-e">pink points</span>.`, t => { t.mark(); });
    s.step(`The estimator may only use combinations <i>ϕ</i><sub>θ</sub> = Σθ<sub><i>j</i></sub><i>ϕ</i><sub><i>j</i></sub> of a dictionary. Here it is the first <span class="c-n"><i>M</i> = ${A.M1}</span> Legendre polynomials, orthonormal on [0, 1], drawn in white at the top right. No combination of them is a step.`, t => { go(t, L, 1, 1.2); t.then(); t.mark(); });
    s.step(`The <span class="c-t">oracle</span> <i>ϕ</i><sub>θ̄</sub>, written <i>f̄</i> in the picture, is the projection of <i>f</i> onto their span on the design, the best the dictionary can do. Computing it needs <i>f</i>. Its error MSE(<i>ϕ</i><sub>θ̄</sub>) = ${f5(A.app)} is the price of the dictionary on these points, and it would remain without any noise.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`<span class="c-q">Least squares</span> (3.2), <i>f̂</i> = <i>ϕ</i><sub>θ̂</sub>, uses the data only. On this sample MSE(<i>ϕ</i><sub>θ̂</sub>) = (1/<i>n</i>)|<i>ϕ</i><sub>θ̂</sub> − <i>f</i>|² = ${f5(A.tot)}.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`Since <i>ϕ</i><sub>θ̂</sub> − <i>ϕ</i><sub>θ̄</sub> lies in the span and <i>f</i> − <i>ϕ</i><sub>θ̄</sub> is orthogonal to it, the errors add: ${f5(A.tot)} = ${f5(A.app)} + ${f5(A.sto)}, residual ${sciH(A.resid)}. The second leg is pure noise projected onto ${A.M1} directions. That identity is where Theorem 3.3 starts.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 2: Theorem 3.3 measured
  function sceneLsOracle() {
    const s = new Scene('#s-lsoracle');
    const A = D.A, rows = A.rows, n = A.n, s2 = A.sigma * A.sigma, best = rows.find(r => r.M === A.best);
    const ymax = 0.18;
    const P = axes({ x: 80, y: 50, w: 450, h: 350, xr: [0.4, 16.6], yr: [0, ymax], xt: [1, 4, 8, 12, 16], yt: [0, 0.05, 0.1, 0.15], xlab: 'dictionary size M', ylab: 'MSE', fy: v => fx(v, 2) });
    const Q = axes({ x: 640, y: 50, w: 280, h: 350, xr: [0.4, 16.6], yr: [0, 0.16], xt: [1, 4, 8, 12, 16], yt: [0, 0.05, 0.1, 0.15], xlab: 'M', ylab: 'excess, 95% quantile', ylabDx: 48, fy: v => fx(v, 2) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      const bw = P.w / 17 * 0.62;
      rows.forEach(r => {
        const x = P.X(r.M), top = Math.min(r.oracle, ymax);
        ctx.save(); ctx.globalAlpha *= 0.7; ctx.fillStyle = K.truth; ctx.fillRect(x - bw / 2, P.Y(top), bw, P.Y(0) - P.Y(top)); ctx.restore();
        if (r.oracle > ymax) { tx(ctx, `${fx(r.oracle, 2)} ↑`, x, P.y - 12, { size: 13, color: K.truth }); }
        fade(ctx, G(p, 1), () => {
          const v = s2 * r.M / n, lo = Math.min(r.oracle, ymax), hi = Math.min(r.oracle + v * R(p, 0, 1), ymax);
          ctx.save(); ctx.globalAlpha *= 0.75; ctx.fillStyle = K.noise; ctx.fillRect(x - bw / 2, P.Y(hi), bw, P.Y(lo) - P.Y(hi)); ctx.restore();
        });
        if (r.mean <= ymax) fade(ctx, G(p, 2), () => { dot(ctx, x, P.Y(r.mean), K.err, 4.5); });
      });
      fade(ctx, G(p, 3), () => {
        const x = P.X(best.M);
        ctx.save(); ctx.strokeStyle = K.focus; ctx.lineWidth = 2; ctx.strokeRect(x - bw / 2 - 4, P.Y(best.mean) - 8, bw + 8, P.Y(0) - P.Y(best.mean) + 8); ctx.restore();
        tx(ctx, `best M = ${best.M}`, x, P.Y(best.mean) - 22, { size: 14, color: K.focus });
      });
      key(ctx, 90, 470, [['oracle error, best fit in the class', K.truth, 'box'], ['+ σ^{2}M/n', K.noise, 'box', G(p, 1)]], { lh: 24 });
      key(ctx, 330, 470, [[`mean MSE over ${A.reps.toLocaleString('en-US')} samples`, K.err, 'dot', G(p, 2)]], { lh: 24 });
      fade(ctx, G(p, 4), () => {
        Q.draw(ctx);
        polyline(ctx, Q, rows.map(r => [r.M, r.q95x]), K.bound, { width: 2.4 });
        polyline(ctx, Q, rows.map(r => [r.M, r.lm]), K.bound, { width: 2, dash: [6, 5] });
        rows.forEach(r => dot(ctx, Q.X(r.M), Q.Y(r.q95), K.err, 4, { hollow: true, width: 2 }));
        legend(ctx, 640, 455, [['measured 95% quantile', K.err, 'dot'], ['σ^{2}χ^{2}_{M, 0.95}/n exactly', K.bound], ['Laurent–Massart bound', K.bound, [6, 5]]], { lh: 22, size: 13 });
      });
    }, { st: 0 });
    const r6 = rows[5];
    s.step(`Fit the near-step with <span class="c-n"><i>M</i></span> = 1, …, 16 Legendre polynomials. The <span class="c-t">teal bars</span> are the oracle errors inf<sub>θ</sub> MSE(<i>ϕ</i><sub>θ</sub>): ${fx(rows[0].oracle, 2)} with one constant, ${f4(r6.oracle)} with six, almost 0 with sixteen. The bar for <i>M</i> = 1 runs off the scale. Each dictionary contains the smaller ones, so its oracle error cannot be larger.`, t => { t.mark(); });
    s.step(`Theorem 3.3 adds a stochastic price that grows with <i>M</i>. The <span class="c-pi">rose layer</span> has the height <span class="c-pi">σ²<i>M</i>/<i>n</i></span> = ${fx(s2, 2)} · <i>M</i>/${n}, the theorem's remainder without its constant and its logarithm.`, t => { go(t, L, 1, 1.2); t.then(); t.mark(); });
    s.step(`The <span class="c-bad">red dots</span> are the mean MSE of least squares over ${A.reps.toLocaleString('en-US')} samples at each <i>M</i>, with Gaussian noise. At <i>M</i> = 6 the stack is ${f4(r6.oracle)} + ${f4(s2 * 6 / n)} = ${f4(r6.pred)} high and the mean is ${f4(r6.mean)} ± ${f4(r6.se)}. The oracle's error enters once, as the theorem says, with no factor in front.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`The two terms pull in opposite directions, and their sum is smallest at <span class="c-a"><i>M</i> = ${best.M}</span>, mean MSE ${f4(best.mean)}, for this <i>f</i>, σ and <i>n</i>. Least squares cannot find that <i>M</i> by itself: the teal part needs <i>f</i>.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`The theorem is stated with probability 1 − δ. On the right, the <span class="c-bad">95% quantile</span> of the excess MSE − MSE(<i>ϕ</i><sub>θ̄</sub>) follows the <span class="c-r">exact σ²χ²<sub><i>M</i></sub> quantile</span> over <i>n</i>, under the <span class="c-r">dashed bound</span> σ²(<i>M</i> + 2√(<i>M</i> log 20) + 2 log 20)/<i>n</i>. That bound has the size of <i>M</i> + log(1/δ), a sum, where the notes print a product.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 3: BIC as hard thresholding
  function sceneBic() {
    const s = new Scene('#s-bic');
    const B = D.B, J = B.theta.length, tu = B.tau_u, tb = B.tau_bic;
    const P = axes({ x: 70, y: 50, w: 470, h: 340, xr: [0, J + 1], yr: [-0.6, 0.65], xt: [1, 12, 24, 36, 48, 60, 72], yt: [-0.5, -0.25, 0, 0.25, 0.5], xlab: 'coefficient index j', ylab: 'value', fy: v => fx(v, 2), zero: true });
    const Q = axes({ x: 650, y: 50, w: 270, h: 340, xr: [0, 40], yr: [0.003, 3], logy: true, xt: [0, 10, 20, 30, 40], yt: [0.01, 0.1, 1], xlab: 'sparsity k', ylab: 'risk', ylabDx: 44, fy: v => String(v) });
    const kept = B.y.map(v => Math.abs(v) > tu);
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      fade(ctx, G(p, 1), () => {
        ctx.save(); ctx.globalAlpha *= 0.16; ctx.fillStyle = K.dial; ctx.fillRect(P.x, P.Y(tu), P.w, P.Y(-tu) - P.Y(tu)); ctx.restore();
        seg(ctx, P.x, P.Y(tu), P.x + P.w, P.Y(tu), K.dial, { width: 1.5, dash: [5, 4] });
        seg(ctx, P.x, P.Y(-tu), P.x + P.w, P.Y(-tu), K.dial, { width: 1.5, dash: [5, 4] });
        tx(ctx, `±τ = ±${fx(tu, 4)}`, P.x + P.w - 4, P.Y(tu) - 10, { size: 13.5, color: K.dial, align: 'right' });
      });
      B.theta.forEach((v, i) => { const x = P.X(i + 1); seg(ctx, x, P.Y(0), x, P.Y(v), K.truth, { width: 2 }); });
      B.y.forEach((v, i) => dot(ctx, P.X(i + 1), P.Y(v), K.obs, 3));
      fade(ctx, G(p, 2), () => B.y.forEach((v, i) => { if (kept[i]) dot(ctx, P.X(i + 1), P.Y(v), K.est, 6.5, { hollow: true, width: 2.2 }); }));
      legend(ctx, 80, 470, [['θ*_{j}: six harmonics and a sawtooth tail', K.truth], ['y_{j} = (1/n)ϕ_{j}^{⊤}Y', K.obs, 'dot']], { lh: 24 });
      fade(ctx, G(p, 2), () => legend(ctx, 400, 470, [['kept by BIC (hard threshold)', K.est, 'dot']], { lh: 24 }));
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        const ks = [...Array(41).keys()];
        polyline(ctx, Q, ks.map(k => [k, 2 * B.tails[k]]), K.truth, { width: 2.2, dash: [7, 5] });
        polyline(ctx, Q, ks.slice(1).map(k => [k, B.cplx[k]]), K.noise, { width: 2.2 });
        polyline(ctx, Q, ks.map(k => [k, 2 * B.tails[k] + B.cplx[k]]), K.bound, { width: 3 });
        dot(ctx, Q.X(B.kbest), Q.Y(B.bracket), K.focus, 6);
        seg(ctx, Q.X(B.kbest) + 3, Q.Y(B.bracket) - 9, Q.X(B.kbest) + 22, Q.Y(0.11) + 11, K.focus, { width: 1.2 });
        lab(ctx, `min ${f4(B.bracket)} at k = ${B.kbest}`, Q.X(B.kbest) + 16, Q.Y(0.11), { size: 13.5, color: K.focus, align: 'left' });
        legend(ctx, 650, 455, [['2 · best k-term error', K.truth, [7, 5]], ['σ^{2}k log(eM)/n', K.noise], ['their sum: the bracket', K.bound]], { lh: 21, size: 13 });
      });
      fade(ctx, G(p, 4), () => {
        const u = B.at.univ.hard, b = B.at.bic.hard;
        dot(ctx, Q.X(u[2]), Q.Y(u[0]), K.err, 6); dot(ctx, Q.X(b[2]), Q.Y(b[0]), K.err, 6);
        lab(ctx, `τ universal: ${f4(u[0])}`, Q.X(u[2]) + 28, Q.Y(u[0]) - 1, { size: 13.5, color: K.err, align: 'left' });
        lab(ctx, `τ of (3.5): ${f4(b[0])}`, Q.X(b[2]) + 12, Q.Y(b[0]) - 4, { size: 13.5, color: K.err, align: 'left' });
      });
    }, { st: 0 });
    const nk = kept.filter(Boolean).length, saw = B.theta.map((v, i) => [i + 1, Math.abs(v)]).filter(q => q[1] > 0 && ![4, 7, 12, 21, 34, 55].includes(q[0]));
    const sawKept = saw.filter(q => kept[q[0] - 1]).map(q => q[0]), sawMax = Math.max(...saw.filter(q => !kept[q[0] - 1]).map(q => q[1]));
    s.step(`The regular design with <span class="c-n"><i>n</i> = ${B.n}</span> and the trigonometric dictionary <i>ϕ</i><sub>1</sub>, …, <i>ϕ</i><sub>${B.M}</sub> satisfies ORT (Lemma 3.13, residual ${sciH(B.ort_err)}), so <span class="c-e"><i>y<sub>j</sub></i></span> = θ*<sub><i>j</i></sub> + noise of level σ/√<i>n</i> = ${fx(B.sigma / Math.sqrt(B.n), 4)}. The <span class="c-t">truth</span> has six strong harmonics and a sawtooth tail: no exactly sparse θ fits it. The first ${J} coefficients are shown.`, t => { t.mark(); });
    s.step(`Under ORT the BIC objective splits coordinate by coordinate into (<i>y<sub>j</sub></i> − θ<sub><i>j</i></sub>)² + τ²𝟙(θ<sub><i>j</i></sub> ≠ 0), so BIC keeps <i>y<sub>j</sub></i> exactly when |<i>y<sub>j</sub></i>| &gt; <span class="c-u">τ</span>. Take the universal level <span class="c-u">τ</span> = σ√(2 log <i>M</i>/<i>n</i>) = ${fx(tu, 4)}.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`BIC keeps the <span class="c-q">${nk} circled coefficients</span> in this window: the six harmonics and the first sawtooth coefficients, <i>j</i> = ${sawKept.join(' and ')}. It zeroes the rest. The sawtooth coefficients it drops are at most ${fx(sawMax, 3)}, all below <span class="c-u">τ</span>.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Theorem 3.4 with α = 1/3 compares BIC with the best trade-off: 2 × the error of the best <i>k</i>-term approximation plus σ²<i>k</i> log(e<i>M</i>)/<i>n</i>. Its <span class="c-r">minimum</span> is ${f4(B.bracket)}, at <i>k</i> = ${B.kbest}.`, t => { go(t, L, 3, 1.2); t.then(); t.mark(); });
    s.step(`Measured over ${B.reps} samples, BIC at the universal τ keeps ${fx(B.at.univ.hard[2], 1)} coefficients on average and has MSE ${f4(B.at.univ.hard[0])}, ${fx(B.cuniv, 2)} times the bracket. With the notes' τ of (3.5), ${fx(tb, 4)}, it keeps ${fx(B.at.bic.hard[2], 1)} and pays ${f4(B.at.bic.hard[0])}, ${fx(B.cbic, 1)} times the bracket: no contradiction, since the theorem leaves its <i>C</i> unnamed, but its τ is chosen to make the proof work.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 4: hard against soft
  function sceneLasso() {
    const s = new Scene('#s-lasso');
    const B = D.B, tshow = 0.3;
    const M = axes({ x: 70, y: 60, w: 260, h: 260, xr: [-1, 1], yr: [-1, 1], xt: [-1, 0, 1], yt: [-1, 0, 1], xlab: 'y_{j}', ylab: 'estimate of θ_{j}', ylabDx: 34, zero: true });
    const P = axes({ x: 470, y: 50, w: 450, h: 350, xr: [0.02, 0.8], yr: [0.004, 1.3], logx: true, logy: true, xt: [0.02, 0.05, 0.1, 0.2, 0.5], yt: [0.01, 0.1, 1], xlab: 'threshold τ', ylab: '𝔼 MSE', fx: v => String(v), fy: v => String(v) });
    const taus = B.taus;
    const L = layer(s, (ctx, p) => {
      M.draw(ctx);
      seg(ctx, M.X(-1), M.Y(-1), M.X(1), M.Y(1), C.GREY_C, { width: 1.2, dash: [4, 4] });
      polyline(ctx, M, [[-1, -1], [-tshow, -tshow], [-tshow, 0], [tshow, 0], [tshow, tshow], [1, 1]], K.est, { width: 3 });
      polyline(ctx, M, [[-1, -1 + tshow], [-tshow, 0], [tshow, 0], [1, 1 - tshow]], K.est, { width: 2.6, dash: [8, 5] });
      tx(ctx, `τ = ${tshow}`, M.X(tshow) + 4, M.Y(0) + 16, { size: 13, color: K.dial, align: 'left' });
      legend(ctx, 70, 380, [['hard: BIC under ORT', K.est], ['soft: Lasso under ORT', K.est, [8, 5]], ['identity, no threshold', C.GREY_C, [4, 4]]], { lh: 24 });
      P.draw(ctx);
      fade(ctx, G(p, 1), () => {
        fade(ctx, 0.55, () => polyline(ctx, P, zip(taus, B.mh_exact), K.bound, { width: 9 }));
        polyline(ctx, P, zip(taus, B.mh), K.err, { width: 2.2, u: R(p, 0, 1) });
      });
      fade(ctx, G(p, 2), () => polyline(ctx, P, zip(taus, B.ms), K.err, { width: 2.6, dash: [8, 5], u: R(p, 1, 2) }));
      fade(ctx, G(p, 3), () => {
        [[B.tau_u, 'universal'], [B.tau_bic, '(3.5)'], [B.tau_las, '(3.6)']].forEach(([t, lab], i) => {
          seg(ctx, P.X(t), P.y, P.X(t), P.y + P.h, K.dial, { width: 1.8, dash: [5, 4] });
          tx(ctx, lab, P.X(t) + (i === 2 ? 6 : -6), P.y + 12 + 18 * (i === 1 ? 1 : 0), { size: 13.5, color: K.dial, align: i === 2 ? 'left' : 'right' });
        });
      });
      fade(ctx, G(p, 4), () => {
        seg(ctx, P.x, P.Y(B.ideal), P.x + P.w, P.Y(B.ideal), K.truth, { width: 2, dash: [8, 6] });
        tx(ctx, `ideal risk ${f4(B.ideal)}`, P.X(0.075), P.Y(B.ideal) - 11, { size: 13.5, color: K.truth, align: 'left' });
        dot(ctx, P.X(taus[B.ih]), P.Y(B.mh[B.ih]), K.focus, 5.5);
        dot(ctx, P.X(taus[B.is]), P.Y(B.ms[B.is]), K.focus, 5.5);
      });
      key(ctx, 480, 470, [['hard, measured', K.err, null, G(p, 1)], ['hard, exact risk: gold band under the red', K.bound, 'box', G(p, 1)]], { lh: 22, size: 13 });
      key(ctx, 720, 470, [['soft, measured', K.err, [8, 5], G(p, 2)]], { lh: 22, size: 13 });
    }, { st: 0 });
    const at = B.at;
    s.step(`Under ORT both estimators act on each <i>y<sub>j</sub></i> alone. BIC is <span class="c-q">hard thresholding</span>: keep or kill. The Lasso, minimising (<i>y<sub>j</sub></i> − θ<sub><i>j</i></sub>)² + 2τ|θ<sub><i>j</i></sub>|, is <span class="c-q">soft thresholding</span>: kill below <span class="c-u">τ</span> and shrink everything else by <span class="c-u">τ</span>.`, t => { t.mark(); });
    s.step(`Sweep <span class="c-u">τ</span> over ${taus.length} values on the signal of Scene 3. The <span class="c-bad">measured</span> risk of hard thresholding, ${B.reps} samples per τ, lies on its <span class="c-r">exact Gaussian risk</span> computed coordinate by coordinate, within ${fx(B.zmax, 2)} standard errors everywhere. Too small a τ keeps noise; too large kills signal.`, t => { go(t, L, 1, 1.4); t.then(); t.mark(); });
    s.step(`<span class="c-bad">Soft thresholding</span> also shrinks the large coefficients it keeps by τ, a squared bias of about τ² each. At the universal τ it has MSE ${f4(at.univ.soft[0])} against hard's ${f4(at.univ.hard[0])}. Below τ ≈ ${fx(B.tau_cross, 3)} the order turns round: there many pure-noise coefficients pass the threshold, and soft thresholding shrinks those too.`, t => { go(t, L, 2, 1.4); t.then(); t.mark(); });
    s.step(`The notes' parameters sit far to the right: <span class="c-u">τ</span> of (3.5) is ${fx(B.tau_bic, 4)} and of (3.6), with δ = ${B.delta}, ${fx(B.tau_las, 4)}, against the universal ${fx(B.tau_u, 4)}. There BIC has MSE ${f4(at.bic.hard[0])} and the Lasso ${f4(at.lasso.soft[0])}: the theorems hold, with constants written for the proof, not for use.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`The best τ on the grid is ${fx(B.taus[B.ih], 3)} for hard (${f4(B.mh[B.ih])}) and ${fx(B.taus[B.is], 3)} for soft (${f4(B.ms[B.is])}). Neither reaches the <span class="c-t">ideal risk</span> Σ min(θ*<sub><i>j</i></sub>², σ²/<i>n</i>) = ${f4(B.ideal)} of an oracle that knows which coefficients exceed the noise. They cost ${fx(B.mh[B.ih] / B.ideal, 1)} and ${fx(B.ms[B.is] / B.ideal, 1)} times as much; the price per coefficient in Theorem 3.4 allows a factor log(e<i>M</i>) = ${fx(B.logeM, 1)} and a constant.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 5: Maurey's sampler
  function sceneMaurey() {
    const s = new Scene('#s-maurey');
    const Cd = D.C, kP = Cd.kP, R0 = Cd.R, Mx = Cd.M, rows = Cd.rows;
    const show = 50;
    const mags = Cd.theta.map((v, i) => [Cd.rank[i] + 1, Math.abs(v), i]).sort((a, b) => a[0] - b[0]);
    const P = axes({ x: 70, y: 50, w: 440, h: 210, xr: [0, show + 1], yr: [0, 0.3], xt: [1, 10, 20, 30, 40, 50], yt: [0, 0.1, 0.2, 0.3], xlab: 'coordinate, sorted by |θ̄_{j}|', ylab: '|θ̄_{j}|', ylabDx: 40, fy: v => fx(v, 1) });
    const Q = axes({ x: 640, y: 50, w: 280, h: 330, xr: [1, 80], yr: [1e-5, 1.5], logx: true, logy: true, xt: [1, 2, 5, 10, 20, 50], yt: [1e-4, 1e-3, 1e-2, 0.1, 1], xlab: 'k', ylab: 'MSE of a 2k-sparse fit', ylabDx: 64, fy: v => sciC(v, 0) });
    const draw0 = Cd.draws[0];
    const tailL1 = rows.find(r => r.k === kP).tail_l1;
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      mags.slice(0, show).forEach(([r, v]) => {
        const stick = col => seg(ctx, P.X(r), P.Y(0), P.X(r), P.Y(v), col, { width: 3 });
        stick(K.truth);
        if (r <= kP) fade(ctx, G(p, 1), () => stick(K.focus));
      });
      fade(ctx, G(p, 1), () => {
        seg(ctx, P.X(kP + 0.5), P.y, P.X(kP + 0.5), P.y + P.h, K.dial, { width: 1.6, dash: [5, 4] });
        tx(ctx, `head: ${kP} largest, kept`, P.X(kP + 1), P.y + 12, { size: 13.5, color: K.focus, align: 'left' });
        tx(ctx, `tail θ^{(2)}: |θ^{(2)}|_{1} = ${fx(tailL1, 3)}, sampled`, P.X(14), P.y + 36, { size: 13.5, color: K.truth, align: 'left' });
      });
      // the draws: rows of k cells
      fade(ctx, G(p, 2), () => {
        const x0 = 90, y0 = 372, cw = 52, ch = 21;
        tx(ctx, `six draws of k = ${kP} atoms: sorted position of the atom, or 0`, x0, y0 - 16, { size: 13.5, color: C.GREY_A, align: 'left' });
        Cd.draws.forEach((row, r) => {
          row.forEach((idx, c) => {
            const cx = x0 + c * cw, cy = y0 + r * ch;
            const lab = idx >= Mx ? '0' : String(Cd.rank[idx] + 1);
            const col = idx >= Mx ? C.GREY_C : K.dial;
            F.box(ctx, cx, cy, cw - 6, ch - 4, lab, col, { size: 13, fillAlpha: 0.12 });
          });
          const mse = color => tx(ctx, `MSE ${f4(Cd.drawErr[r])}`, x0 + kP * cw + 8, y0 + r * ch + 9, { size: 13.5, color, align: 'left' });
          mse(K.err);
          if (r === 0) fade(ctx, G(p, 3), () => mse(K.focus));
        });
      });
      fade(ctx, G(p, 3), () => {
        const hgt = R0 / kP;
        draw0.forEach(idx => { if (idx < Mx) { const x = P.X(Cd.rank[idx] + 1); seg(ctx, x + 3, P.Y(0), x + 3, P.Y(hgt), K.est, { width: 3 }); dot(ctx, x + 3, P.Y(hgt), K.est, 4); } });
        tx(ctx, `first draw: atoms of weight R/k = ${fx(hgt, 2)}`, P.X(show) - 2, P.Y(hgt) - 12, { size: 13.5, color: K.est, align: 'right' });
      });
      fade(ctx, G(p, 4), () => {
        Q.draw(ctx);
        polyline(ctx, Q, rows.map(r => [r.k, r.bound]), K.bound, { width: 2.6 });
        polyline(ctx, Q, rows.map(r => [r.k, r.exact]), K.err, { width: 2.6, dots: true, r: 3.5 });
        fade(ctx, G(p, 5), () => {
          polyline(ctx, Q, rows.map(r => [r.k, r.trunc]), K.truth, { width: 2.2, dash: [7, 5] });
          polyline(ctx, Q, rows.filter(r => 2 * r.k < Cd.n).map(r => [r.k, r.omp]), K.est, { width: 2.2 });
        });
        key(ctx, 640, 440, [['bound D^{2}R^{2}/k', K.bound], ['Maurey, exact 𝔼', K.err], ['keep the 2k largest', K.truth, [7, 5], G(p, 5)], ['orthogonal matching pursuit', K.est, null, G(p, 5)]], { lh: 21, size: 13 });
      });
    }, { st: 0 });
    const far0 = draw0.filter(idx => idx < Mx && Cd.rank[idx] + 1 > show).map(idx => Cd.rank[idx] + 1);
    const r5 = rows.find(r => r.k === kP), r20 = rows.find(r => r.k === 20);
    s.step(`The setting of Theorem 3.6: a dictionary of <span class="c-n"><i>M</i> = ${Mx}</span> random ±1 columns in ℝ<sup>${Cd.n}</sup>, so |<i>ϕ</i><sub><i>j</i></sub>|<sub>2</sub> = √<i>n</i> and <i>D</i> = 1, and an <span class="c-t">ℓ<sub>1</sub>-ball oracle</span> θ̄ with |θ̄|<sub>1</sub> = <i>R</i> = ${R0} whose sorted magnitudes decay like <i>j</i><sup>−1.25</sup>. It has no zero coordinate. Here <i>f</i> = <i>ϕ</i><sub>θ̄</sub>, so the oracle's MSE is 0.`, t => { t.mark(); });
    s.step(`Keep the <span class="c-a">${kP} largest</span> coordinates as θ<sup>(1)</sup>. The <span class="c-t">tail</span> θ<sup>(2)</sup> has ℓ<sub>1</sub> mass ${fx(tailL1, 3)} spread over ${Mx - kP} small coordinates.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Draw <i>k</i> = ${kP} independent atoms: <i>R</i> sign(θ<sub><i>j</i></sub>)<i>ϕ</i><sub><i>j</i></sub> with probability |θ<sub><i>j</i></sub><sup>(2)</sup>|/<i>R</i>, the zero vector otherwise, which happens ${fx(100 * (1 - tailL1 / R0), 0)}% of the time. The average <i>Ū</i> is unbiased for <i>ϕ</i><sub>θ<sup>(2)</sup></sub> and uses at most ${kP} dictionary elements.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`The <span class="c-q">first draw</span> as a vector: θ<sup>(1)</sup> plus atoms of weight <i>R</i>/<i>k</i> on the tail, at most ${2 * kP} nonzeros${far0.length ? ` (the atom at position ${far0.join(', ')} lies beyond the ${show} drawn)` : ''}. Its MSE is ${f4(Cd.drawErr[0])}; the six draws range from ${f4(Math.min(...Cd.drawErr))} to ${f4(Math.max(...Cd.drawErr))}. The average over all draws is what the proof controls.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`The <span class="c-bad">exact expectation</span> (<i>R</i>|θ<sup>(2)</sup>|<sub>1</sub> − |<i>ϕ</i><sub>θ<sup>(2)</sup></sub>|²/<i>n</i>)/<i>k</i>, checked against 3000 draws at each <i>k</i>, stays under the <span class="c-r">bound <i>R</i>²/<i>k</i></span>: ${f4(r5.exact)} against ${fx(r5.bound, 3)} at <i>k</i> = ${kP}, ${f4(r20.exact)} against ${fx(r20.bound, 3)} at <i>k</i> = 20. Some draw is at least as good as the average, which proves the theorem.`, t => { go(t, L, 4, 1.2); t.then(); t.mark(); });
    s.step(`For this vector, simply <span class="c-t">keeping the 2<i>k</i> largest</span> gives ${sciH(r5.trunc)} at <i>k</i> = ${kP}, and <span class="c-q">orthogonal matching pursuit</span> ${sciH(r5.omp)}, ${fx(r5.exact / r5.trunc, 0)} and ${fx(r5.exact / r5.omp, 0)} times better than Maurey's average. The argument is an existence proof for every θ̄ and every dictionary; it uses only the norms of the columns.`, t => { go(t, L, 5); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 6: Corollary 3.7
  function sceneCor37() {
    const s = new Scene('#s-cor37');
    const C7 = D.C37, cv = C7.curve, rows = C7.rows, r1 = rows.find(r => r.l1 === 1);
    const sum = cv.k.map((k, i) => cv.a[i] + cv.b[i]);
    const P = axes({ x: 80, y: 50, w: 420, h: 340, xr: [1, 80], yr: [0.004, 1.2], logx: true, logy: true, xt: [1, 2, 5, 10, 20, 50], yt: [0.01, 0.1, 1], xlab: 'sparsity k', ylab: 'bound', fy: v => String(v), fx: v => String(v) });
    const Q = axes({ x: 640, y: 50, w: 280, h: 340, xr: [0.03, 50], yr: [0.004, 12], logx: true, logy: true, xt: [0.1, 1, 10], yt: [0.01, 0.1, 1, 10], xlab: '|θ|_{1}', ylab: 'min over k of the sum', ylabDx: 50, fy: v => String(v), fx: v => String(v) });
    const kb = r1.kbar;
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      polyline(ctx, P, zip(cv.k, cv.a), K.truth, { width: 2.4, dash: [7, 5] });
      polyline(ctx, P, zip(cv.k, cv.b), K.noise, { width: 2.4 });
      fade(ctx, G(p, 1), () => {
        polyline(ctx, P, zip(cv.k, sum), K.bound, { width: 3, u: R(p, 0, 1) });
        seg(ctx, P.X(kb), P.y, P.X(kb), P.y + P.h, K.dial, { width: 1.6, dash: [5, 4] });
        lab(ctx, `k̄ = ${fx(kb, 1)}`, P.X(kb) + 8, P.y + 12, { size: 14, color: K.dial, align: 'left' });
        dot(ctx, P.X(r1.kmin), P.Y(r1.min), K.focus, 6);
        lab(ctx, `min ${f4(r1.min)}`, P.X(r1.kmin) + 10, P.Y(r1.min) + 20, { size: 13.5, color: K.focus, align: 'left' });
      });
      legend(ctx, 90, 460, [['|θ|_{1}^{2}/k: Maurey with 2k terms', K.truth, [7, 5]], ['σ^{2}k log(eM)/n: price of k terms', K.noise]], { lh: 23, size: 13.5 });
      fade(ctx, G(p, 1), () => legend(ctx, 400, 460, [['the sum', K.bound]], { lh: 23, size: 13.5 }));
      fade(ctx, G(p, 2), () => {
        Q.draw(ctx);
        const xs = []; for (let v = 0.03; v <= 50; v *= 1.1) xs.push(v);
        polyline(ctx, Q, xs.map(v => [v, 2 * C7.sigma * v * Math.sqrt(Math.log(Math.E * C7.M) / C7.n)]), K.bound, { width: 2.2, dash: [7, 5] });
        seg(ctx, Q.X(0.03), Q.Y(2 * rows[0].one), Q.X(50), Q.Y(2 * rows[0].one), K.noise, { width: 1.8, dash: [3, 4] });
        rows.forEach(r => dot(ctx, Q.X(r.l1), Q.Y(r.min), K.focus, 5.5));
        legend(ctx, 640, 440, [['min over k', K.focus, 'dot'], ['2σ|θ|_{1}√(log(eM)/n)', K.bound, [7, 5]], ['2σ^{2}log(eM)/n', K.noise, [3, 4]]], { lh: 21, size: 13 });
      });
      fade(ctx, G(p, 3), () => {
        const r0 = rows[0];
        seg(ctx, Q.X(r0.l1) + 5, Q.Y(r0.min) + 7, Q.X(r0.l1) + 15, Q.Y(r0.min) + 21, K.dial, { width: 1.4 });
        lab(ctx, `k̄ = ${fx(r0.kbar, 1)} < 1`, Q.X(r0.l1) + 18, Q.Y(r0.min) + 28, { size: 13, color: K.dial, align: 'left' });
        const rl = rows[rows.length - 1];
        lab(ctx, `k̄ = ${fx(rl.kbar, 0)}`, Q.X(rl.l1) - 12, Q.Y(rl.min) + 4, { size: 13, color: K.dial, align: 'right' });
      });
    }, { st: 0 });
    s.step(`Corollary 3.7 starts from Maurey with any θ′: a 2<i>k</i>-sparse θ loses at most <span class="c-t">|θ′|<sub>1</sub>²/<i>k</i></span> in MSE, and BIC charges <span class="c-pi">σ²<i>k</i> log(e<i>M</i>)/<i>n</i></span> for it, up to a constant that this scene sets to 1. Here σ = ${C7.sigma}, <i>n</i> = ${C7.n}, <i>M</i> = ${C7.M} and |θ′|<sub>1</sub> = 1.`, t => { t.mark(); });
    s.step(`Their <span class="c-r">sum</span> is smallest near <span class="c-u"><i>k̄</i></span> = |θ′|<sub>1</sub>/(σ√(log(e<i>M</i>)/<i>n</i>)) = ${fx(kb, 1)}, with value ${f4(r1.min)}, twice the slow rate σ|θ′|<sub>1</sub>√(log(e<i>M</i>)/<i>n</i>) = ${f4(r1.slow)} up to rounding <i>k</i> to an integer.`, t => { go(t, L, 1, 1.2); t.then(); t.mark(); });
    s.step(`Repeat for |θ′|<sub>1</sub> from ${rows[0].l1} to ${rows[rows.length - 1].l1}. When 1 ≤ <i>k̄</i> ≤ <i>M</i> the minimum follows the <span class="c-r">ℓ<sub>1</sub> rate</span>, linear in |θ′|<sub>1</sub>; when <i>k̄</i> &lt; 1 one term is best and the price is the <span class="c-pi">floor</span> σ² log(e<i>M</i>)/<i>n</i>, up to the factor 2. For that case the text above this scene gives a cheaper draw.`, t => { go(t, L, 2, 1.2); t.then(); t.mark(); });
    s.step(`So the BIC enjoys the better of two rates at once: σ²|θ|<sub>0</sub> log(e<i>M</i>)/<i>n</i> when θ is sparse, σ|θ|<sub>1</sub>√(log(e<i>M</i>)/<i>n</i>) when it is only small in ℓ<sub>1</sub>, up to constants. The proof never uses the estimator beyond its ℓ<sub>0</sub> oracle inequality, so any estimator with one inherits this.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 7: Fourier decomposition
  function sceneFourier() {
    const s = new Scene('#s-fourier');
    const D1 = D.D1, xs = D1.x, Ms = ['1', '3', '5', '9'];
    const small = [0, 1, 2, 3, 4].map(j => axes({ x: 60, y: 40 + j * 84, w: 190, h: 62, xr: [0, 1], yr: [-1.6, 1.6], xt: j === 4 ? [0, 0.5, 1] : [], yt: [], fx: v => String(v) }));
    const P = axes({ x: 480, y: 40, w: 440, h: 270, xr: [0, 1], yr: [0, 3], xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 1, 2, 3], xlab: 'x', ylab: 'value', fx: v => String(v) });
    const S = axes({ x: 480, y: 395, w: 440, h: 75, xr: [0, 25], yr: [0, 1.4], xt: [1, 5, 10, 15, 20, 24], yt: [0, 1], fy: v => String(v) });
    const names = ['ϕ_{1} ≡ 1', 'ϕ_{2} = √2 cos 2πx', 'ϕ_{3} = √2 sin 2πx', 'ϕ_{4} = √2 cos 4πx', 'ϕ_{5} = √2 sin 4πx'];
    const L = layer(s, (ctx, p) => {
      small.forEach((A, j) => {
        seg(ctx, A.x, A.Y(0), A.x + A.w, A.Y(0), C.GREY_D, { width: 1 });
        polyline(ctx, A, zip(xs, D1.basis[j]), C.WHITE, { width: 1.8 });
        tx(ctx, names[j], A.x + A.w + 8, A.y + A.h / 2, { size: 13.5, color: C.GREY_A, align: 'left' });
        fade(ctx, G(p, [1, 2, 2, 3, 3][j]), () => dot(ctx, A.x - 10, A.y + A.h / 2, K.focus, 4));
      });
      P.draw(ctx);
      polyline(ctx, P, zip(xs, D1.f), K.truth, { width: 3 });
      Ms.forEach((m, i) => fade(ctx, Only(p, i + 1), () => polyline(ctx, P, zip(xs, D1.partial[m]), K.est, { width: 2.6 })));
      Ms.forEach((m, i) => fade(ctx, Only(p, i + 1), () => tx(ctx, `M = ${m}: ‖ϕ^{M}_{θ*} − f‖^{2} = ${D1.l2err[m] < 0.01 ? eC(D1.l2err[m]) : fx(D1.l2err[m], 4)}`, P.x + P.w - 6, P.y + 14, { size: 14, color: K.est, align: 'right' })));
      S.draw(ctx);
      tx(ctx, '|θ*_{j}|', S.x - 10, S.y - 8, { size: 13.5, color: C.GREY_B, align: 'right' });
      D1.coef.forEach((v, i) => {
        const stick = col => seg(ctx, S.X(i + 1), S.Y(0), S.X(i + 1), S.Y(Math.min(Math.abs(v), 1.4)), col, { width: 3 });
        const at = [1, 3, 5, 9].findIndex(M => i < M) + 1;                                // the step whose partial sum first uses it
        stick(K.truth);
        if (at) fade(ctx, G(p, at), () => stick(K.est));
      });
      key(ctx, 480, 350, [['f(x) = exp(sin 2πx)', K.truth], ['partial sum ϕ^{M}_{θ*}', K.est, null, G(p, 1)]], { lh: 22, size: 13.5 });
    }, { st: 0 });
    const e = D1.l2err;
    s.step(`Example 3.8, the trigonometric basis: a constant, then a cosine and a sine at each frequency <i>k</i> = 1, 2, …, scaled by √2 so each has ∫<i>ϕ</i><sub><i>j</i></sub>² = 1. On the right, the smooth periodic <span class="c-t"><i>f</i>(<i>x</i>) = exp(sin 2π<i>x</i>)</span> and, below it, its Fourier coefficients θ*<sub><i>j</i></sub> = ∫<i>fϕ</i><sub><i>j</i></sub>.`, t => { t.mark(); });
    s.step(`<i>M</i> = 1 keeps only the mean, θ*<sub>1</sub> = ${fx(D1.coef[0], 4)}. The squared L<sub>2</sub> error is the energy left out, Σ<sub><i>j</i>&gt;1</sub> θ*<sub><i>j</i></sub>² = ${f4(e['1'])}.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`<i>M</i> = 3 adds frequency 1. The graph of <i>f</i> is symmetric about <i>x</i> = 1/4 and cos 2π<i>x</i> is antisymmetric there, so θ*<sub>2</sub> is 0 and the sine does all the work: the error drops to ${f4(e['3'])}.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`<i>M</i> = 5 adds frequency 2: error ${eH(e['5'])}. Here the cosine does the work and θ*<sub>5</sub> is 0.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`<i>M</i> = 9: error ${eH(e['9'])}, invisible at this scale. The coefficients of this analytic function fall off faster than any power of <i>j</i>, and Parseval, ∫<i>f</i>² = Σθ*<sub><i>j</i></sub>², holds to ${sciH(D1.pars, 1)} in the check. How fast the coefficients fall is how the next subsection measures smoothness.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 8: Haar, Figure 3.1
  function sceneHaar() {
    const s = new Scene('#s-haar');
    const D2 = D.D2, A = D.A;
    const P = axes({ x: 80, y: 50, w: 360, h: 300, xr: [-0.4, 1.4], yr: [-2.4, 2.4], xt: [0, 0.5, 1], yt: [-2, -1, 0, 1, 2], xlab: 'x', ylab: 'ψ(x)', ylabDx: 34, fx: v => fx(v, 1) });
    const Q = axes({ x: 560, y: 50, w: 360, h: 300, xr: [0, 1], yr: [-1.6, 1.6], xt: [0, 0.25, 0.5, 0.75, 1], yt: [-1, 0, 1], xlab: 'x', ylab: 'value', fx: v => String(v) });
    const S = axes({ x: 560, y: 420, w: 360, h: 70, xr: [-0.5, 6.5], yr: [0, 1.1], xt: [0, 1, 2, 3, 4, 5, 6], yt: [0, 1], fy: v => String(v) });
    const gridA = A.grid, fAx = A.f;
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      fade(ctx, 1 - 0.6 * G(p, 1), () => polyline(ctx, P, haarPts(0, 0, -0.4, 1.4), C.WHITE, { width: 3 }));
      fade(ctx, Math.min(G(p, 1), Out(p, 2)), () => {
        polyline(ctx, P, haarPts(1, 0, -0.4, 1.4), K.focus, { width: 2.6 });
        polyline(ctx, P, haarPts(1, 1, -0.4, 1.4), K.dial, { width: 2.6, dash: [7, 4] });
        tx(ctx, 'ψ_{1,0}', P.X(0.25), P.Y(Math.SQRT2) - 14, { size: 14, color: K.focus });
        tx(ctx, 'ψ_{1,1}', P.X(0.625), P.Y(Math.SQRT2) - 14, { size: 14, color: K.dial });
      });
      fade(ctx, In(p, 2), () => [0, 1, 2, 3].forEach(k => polyline(ctx, P, haarPts(2, k, k / 4, (k + 1) / 4), [K.focus, K.dial, K.focus, K.dial][k], { width: 2.4 })));
      fade(ctx, In(p, 2), () => tx(ctx, 'ψ_{2,k}, k = 0, …, 3: height 2, width 1/4', P.x + P.w / 2, P.y + 4, { size: 13.5, color: C.GREY_A }));
      Q.draw(ctx);
      polyline(ctx, Q, zip(gridA, fAx), K.truth, { width: 3 });
      fade(ctx, G(p, 3), () => {
        const lev = Math.round(clamp(p.lev, 0, 6));
        stepFn(ctx, Q, D2.approx[String(lev)], K.est, { width: 2.4 });
        tx(ctx, `J = ${lev}: ${2 ** lev} cells, ‖f_{J} − f‖^{2} = ${fx(D2.err[String(lev)], 4)}`, Q.x + Q.w - 4, Q.y + 14, { size: 14, color: K.est, align: 'right' });
      });
      fade(ctx, G(p, 4), () => {
        S.draw(ctx);
        tx(ctx, 'largest |θ_{jk}| at level j', S.x - 8, S.y - 10, { size: 13.5, color: C.GREY_B, align: 'left' });
        for (let j = 0; j <= 6; j++) {
          const m = Math.max(...D2.coef[String(j)].map(Math.abs));
          ctx.save(); ctx.globalAlpha *= 0.75; ctx.fillStyle = K.truth; ctx.fillRect(S.X(j) - 12, S.Y(m), 24, S.Y(0) - S.Y(m)); ctx.restore();
        }
      });
      fade(ctx, Out(p, 1), () => legend(ctx, 90, 410, [['left: ψ, the Haar mother wavelet', C.WHITE]], { lh: 22, size: 13 }));
      key(ctx, 90, 410, [['left: ψ, faded to grey', C.GREY_B, null, In(p, 1)], ['ψ_{1,0}', K.focus, null, Math.min(In(p, 1), Out(p, 2))], ['ψ_{1,1}', K.dial, [7, 4], Math.min(In(p, 1), Out(p, 2))]], { size: 13 });
      key(ctx, 90, 432, [['ψ_{2,0}, ψ_{2,2}', K.focus, null, In(p, 2)], ['ψ_{2,1}, ψ_{2,3}', K.dial, null, In(p, 2)]], { size: 13 });
      key(ctx, 90, 482, [['right: near-step f of Scene 1', K.truth], ['right: its Haar approximation f_{J}', K.est, null, G(p, 3)]], { lh: 22, size: 13 });
    }, { st: 0, lev: 0 });
    s.step(`Figure 3.1 of the notes, redrawn: the Haar mother wavelet ψ, equal to 1 on [0, 1/2), −1 on [1/2, 1] and 0 elsewhere. It integrates to 0 and has ∫ψ² = 1. On the right, the near-step <span class="c-t"><i>f</i></span> of Scene 1, about to be approximated.`, t => { t.mark(); });
    s.step(`Dilation and translation: ψ<sub><i>jk</i></sub>(<i>x</i>) = 2<sup><i>j</i>/2</sup>ψ(2<sup><i>j</i></sup><i>x</i> − <i>k</i>). At level <i>j</i> = 1 the two functions live on [0, 1/2) and [1/2, 1), with height √2 so that the squared integral stays 1.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`At level 2 there are four, each on a quarter of [0, 1] and of height 2. In general level <i>j</i> has 2<sup><i>j</i></sup> functions of width 2<sup>−<i>j</i></sup> and height 2<sup><i>j</i>/2</sup>.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`The constant plus all ψ<sub><i>jk</i></sub> with <i>j</i> &lt; <i>J</i> span the functions constant on 2<sup><i>J</i></sup> equal cells, so the projection of <i>f</i> is its mean on each cell. The <span class="c-q">approximation</span> sharpens from ${fx(D2.err['0'], 4)} at <i>J</i> = 0 to ${fx(D2.err['6'], 4)} at <i>J</i> = 6.`, t => { t.to(L, { st: 3, lev: 6 }, { dur: 2.6 }); t.then(); t.mark(); });
    const top = j => Math.max(...D2.coef[String(j)].map(Math.abs)), kt = D2.kterm, i16 = kt.k.indexOf(16);
    s.step(`The largest wavelet coefficient of <span class="c-t"><i>f</i></span> at each level: ${fx(top(0), 2)}, then ${fx(top(1), 2)} and ${fx(top(2), 2)}, falling from there. At the fine levels only the few ψ<sub><i>jk</i></sub> near the rise at 0.45 matter. The best 16 terms leave a squared error of ${f4(kt.f.haar[i16])} in the Haar basis and ${f4(kt.f.trig[i16])} in the trigonometric one, which also has to bridge <i>f</i>(0) ≠ <i>f</i>(1). For a periodic function with the same slope the order turns round: ${f4(kt.g.haar[i16])} for Haar, below 10<sup>−12</sup> for the trigonometric basis.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 9: Sobolev ellipsoids
  function sceneSobolev() {
    const s = new Scene('#s-sobolev');
    const D1 = D.D1, D4 = D.D4;
    const E = axes({ x: 90, y: 50, w: 320, h: 320, xr: [-0.62, 0.62], yr: [-0.62, 0.62], xt: [-0.5, 0, 0.5], yt: [-0.5, 0, 0.5], xlab: 'θ_{2}', ylab: 'θ_{4}', ylabDx: 38, fx: v => fx(v, 1), fy: v => fx(v, 1) });
    const Dc = axes({ x: 90, y: 50, w: 320, h: 320, xr: [1.5, 45], yr: [5e-5, 1], logx: true, logy: true, xt: [2, 5, 10, 20, 40], yt: [1e-4, 1e-3, 1e-2, 0.1, 1], xlab: 'j', ylab: '|θ_{j}|', ylabDx: 46, fy: v => sciC(v, 0) });
    const Wt = axes({ x: 540, y: 50, w: 380, h: 200, xr: [0, 13], yr: [0, 150], xt: [1, 4, 8, 12], yt: [0, 50, 100, 150], xlab: 'j', ylab: 'a_{j}', ylabDx: 40 });
    const aj = (j, b) => Math.pow(j % 2 === 0 ? j : j - 1, b);
    function ellipse(ctx, b, Q, alpha) {
      const a2 = Math.pow(2, b), a4 = Math.pow(4, b), rx = Math.sqrt(Q) / a2, ry = Math.sqrt(Q) / a4;
      ctx.save(); ctx.beginPath();
      ctx.ellipse(E.X(0), E.Y(0), rx * E.w / 1.24, ry * E.h / 1.24, 0, 0, 2 * Math.PI);
      ctx.globalAlpha *= alpha; ctx.fillStyle = K.setFill; ctx.fill(); ctx.globalAlpha /= alpha;
      ctx.strokeStyle = K.setLine; ctx.lineWidth = 2; ctx.stroke(); ctx.restore();
      if (b === 3) {                                                  // the smallest slice: label outside slice 2, with a leader
        seg(ctx, E.X(0), E.Y(ry) - 1, E.X(0), E.Y(0) - 26, K.setLine, { width: 1.2 });
        tx(ctx, 'β = 3', E.X(0), E.Y(0) - 36, { size: 13.5, color: K.setLine });
      } else tx(ctx, `β = ${b}`, E.X(rx) + 6, E.Y(0) + { 1: -10, 2: 22 }[b], { size: 13.5, color: K.setLine, align: 'left' });
    }
    const L = layer(s, (ctx, p) => {
      fade(ctx, Out(p, 4), () => {
        E.draw(ctx);
        ellipse(ctx, 1, 1, 0.5);
        fade(ctx, G(p, 1), () => { ellipse(ctx, 2, 1, 0.6); ellipse(ctx, 3, 1, 0.8); });
      });
      fade(ctx, In(p, 4), () => {
        Dc.draw(ctx);
        const t1 = D4.theta1.map((v, i) => [i + 1, Math.abs(v)]).filter(q => q[0] >= 2);
        const t2 = D4.theta2.map((v, i) => [i + 1, Math.abs(v)]).filter(q => q[0] >= 2);
        polyline(ctx, Dc, t1, K.truth, { width: 0.001, dots: true, r: 3.2 });
        t2.forEach(q => dot(ctx, Dc.X(q[0]), Dc.Y(q[1]), K.truth, 3.4, { hollow: true }));
        const ref = (b) => { const pts = []; for (let j = 2; j <= 45; j *= 1.1) pts.push([j, Math.pow(j, -b)]); return pts; };
        polyline(ctx, Dc, ref(1), K.bound, { width: 2, dash: [6, 5] });
        polyline(ctx, Dc, ref(2), K.bound, { width: 2, dash: [2, 4] });
        legend(ctx, 100, 420, [['f_{1}: β = 1 (dots); f_{2}: β = 2 (rings)', K.truth, 'dot'], ['j^{−1} (dashed) and j^{−2} (dotted)', K.bound, [6, 5]]], { lh: 22, size: 13 });
      });
      fade(ctx, G(p, 2), () => {
        Wt.draw(ctx);
        for (let j = 1; j <= 12; j++) {
          [[1, -6, C.GREY_A], [2, 6, C.WHITE]].forEach(([b, dx, col]) => {
            const v = Math.min(aj(j, b), 150);
            ctx.save(); ctx.globalAlpha *= 0.7; ctx.fillStyle = col; ctx.fillRect(Wt.X(j) + dx - 5, Wt.Y(v), 10, Wt.Y(0) - Wt.Y(v)); ctx.restore();
          });
        }
        legend(ctx, 560, 290, [['β = 1', C.GREY_A, 'box'], ['β = 2', C.WHITE, 'box']], { lh: 22, size: 13 });
      });
      fade(ctx, G(p, 3), () => facts(ctx, 540, 340, 380, D1.ident.map(r => [`β = ${r.beta}: ∫(f^{(β)})^{2} vs π^{2β}Σa_{j}^{2}θ_{j}^{2}`, `${fx(r.lhs, 2)} = ${fx(r.rhs, 2)}`, K.bound]), { title: 'Theorem 3.11 for f = exp(sin 2πx)', lh: 26, size: 13.5 }));
    }, { st: 0 });
    const id = D1.ident;
    s.step(`A Sobolev ellipsoid Θ(β, <i>Q</i>) bounds Σ<i>a<sub>j</sub></i>²θ<sub><i>j</i></sub>² by <i>Q</i>. Cut it by the plane where only θ<sub>2</sub> and θ<sub>4</sub> are nonzero, with <i>Q</i> = 1: an ellipse with semi-axes 1/<i>a</i><sub>2</sub> = 2<sup>−β</sup> and 1/<i>a</i><sub>4</sub> = 4<sup>−β</sup>. For β = 1 that is 0.5 by 0.25.`, t => { t.mark(); });
    s.step(`Raise β to 2 and 3: the slices shrink and nest, Θ(β, <i>Q</i>) ⊂ Θ(β′, <i>Q</i>) for β′ &lt; β, which is Proposition 3.12(i). Higher frequencies are squeezed hardest: smoother means smaller high-frequency coefficients.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`The weights (3.9): <i>a<sub>j</sub></i> = <i>j</i><sup>β</sup> for even <i>j</i> and (<i>j</i> − 1)<sup>β</sup> for odd <i>j</i>, so the cosine and sine of the same frequency <i>k</i> share the weight (2<i>k</i>)<sup>β</sup>, and <i>a</i><sub>1</sub> = 0 leaves the mean free.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`The proof of Theorem 3.11 shows ∫(<i>f</i><sup>(β)</sup>)² = π<sup>2β</sup>Σ<i>a<sub>j</sub></i>²θ<sub><i>j</i></sub>². Checked by two routes for <i>f</i> = exp(sin 2π<i>x</i>), derivatives in closed form against Fourier coefficients by FFT: relative gaps ${sciH(id[0].rel, 1)}, ${sciH(id[1].rel, 1)}, ${sciH(id[2].rel, 1)} for β = 1, 2, 3.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`The two functions used below have |θ<sub><i>j</i></sub>| = 2<i>j</i><sup>−β−1/2</sup>(1 + log <i>j</i>)<sup>−0.6</sup> for 2 ≤ <i>j</i> ≤ 4096 and 0 beyond, so Σ<i>a<sub>j</sub></i>²θ<sub><i>j</i></sub>² is <i>Q</i> = ${fx(D4.Q['1'], 2)} for β = 1 (dots) and ${fx(D4.Q['2'], 2)} for β = 2 (rings). Both fall faster than the gold lines <i>j</i><sup>−β</sup>, as |θ<sub><i>j</i></sub>| = o(<i>j</i><sup>−β</sup>) requires. Without the logarithm Σ<i>a<sub>j</sub></i>²θ<sub><i>j</i></sub>² would diverge as more terms are added.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 10: Lemma 3.13
  function sceneGram() {
    const s = new Scene('#s-gram');
    const D3 = D.D3, m = D3.n - 1, cs = 8;
    const toM = flat => { const out = []; for (let i = 0; i < m; i++) out.push(flat.slice(i * m, (i + 1) * m)); return out; };
    const Greg = toM(D3.Greg), Gran = toM(D3.Gran);
    const Gn = []; for (let i = 0; i <= m; i++) { const r = []; for (let j = 0; j <= m; j++) r.push(i === j ? (i === m ? D3.gnn : 1) : 0); Gn.push(r); }
    const xs = [50, 356, 662], y0 = 90;
    const L = layer(s, (ctx, p) => {
      heat(ctx, xs[0], y0, Greg, cs, { pos: C.WHITE, neg: K.noise, vmax: 1, label: `regular design, M = n − 1 = ${m}` });
      fade(ctx, G(p, 1), () => heat(ctx, xs[1], y0, Gran, cs, { pos: C.WHITE, neg: K.noise, vmax: 1, label: `uniform random design, M = ${m}` }));
      fade(ctx, G(p, 2), () => {
        heat(ctx, xs[2], y0, Gn, cs * m / (m + 1), { pos: C.WHITE, neg: K.noise, vmax: 1, label: `regular design, M = n = ${D3.n}` });
        const xe = xs[2] + m * cs * m / (m + 1), ye = y0 + m * cs * m / (m + 1);
        ctx.save(); ctx.strokeStyle = K.focus; ctx.lineWidth = 2.2; ctx.strokeRect(xe - 3, ye - 3, cs + 4, cs + 4); ctx.restore();
        tx(ctx, `entry ${fx(D3.gnn, 1)}`, xe - 4, ye + 26, { size: 13.5, color: K.focus, align: 'right' });
      });
      fade(ctx, G(p, 3), () => {
        tx(ctx, `max |G − I| = ${sciC(D3.lem_err, 1)}`, xs[0] + 124, y0 + 290, { size: 14, color: K.err });
        tx(ctx, `max |G − I| = ${fx(D3.ran_max, 3)}`, xs[1] + 124, y0 + 290, { size: 14, color: K.err });
        tx(ctx, `ϕ_{${D3.n}} = √2 cos(πs): norm^{2} 2n`, xs[2] + 124, y0 + 290, { size: 14, color: K.err });
      });
      legend(ctx, 50, 470, [['Gram entry (1/n)ϕ_{j}^{⊤}ϕ_{l}: white positive, rose negative, faint near 0', C.GREY_B, 'box']], { lh: 22, size: 13.5 });
    }, { st: 0 });
    s.step(`Lemma 3.13 on <span class="c-n"><i>n</i> = ${D3.n}</span> points <i>X<sub>i</sub></i> = (<i>i</i> − 1)/<i>n</i>: the Gram matrix (1/<i>n</i>)Φ<sup>⊤</sup>Φ of the first ${m} trigonometric functions is the identity, a white diagonal on black. Under ORT, least squares is just (1/<i>n</i>)Φ<sup>⊤</sup><i>Y</i>.`, t => { t.mark(); });
    s.step(`The same ${m} functions at ${D3.n} uniform random points: the off-diagonal entries are as large as ${fx(D3.ran_max, 2)}. Orthogonality in L<sub>2</sub>([0, 1]) does not survive a random design, and least squares has to solve a real linear system.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Why <i>M</i> ≤ <i>n</i> − 1: with <i>M</i> = <i>n</i> the last column is <i>ϕ</i><sub>${D3.n}</sub>, the cosine at frequency <i>n</i>/2, which on the grid is √2 cos(π<i>s</i>) = ±√2. Its squared norm is 2<i>n</i>, and its sine partner vanishes: frequency <i>n</i>/2 aliases.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`The numbers: max |<i>G</i> − <i>I</i>| is ${sciH(D3.lem_err, 1)} on the regular grid, rounding error, against ${fx(D3.ran_max, 3)} on the random one. The roots-of-unity argument of the proof is exact arithmetic; the check also confirms it at <i>n</i> = ${D.B.n}.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 11: integrated squared error
  function sceneIse() {
    const s = new Scene('#s-ise');
    const D5 = D.D5, rows = D5.rows, Q1 = D.D4.Q['1'];
    const lo = Math.min(...D5.Y) - 0.1, hi = Math.max(...D5.Y) + 0.1;
    const P = axes({ x: 70, y: 50, w: 400, h: 330, xr: [0, 1], yr: [lo, hi], xt: [0, 0.25, 0.5, 0.75, 1], yt: [-2, -1, 0, 1, 2].filter(v => v > lo && v < hi), xlab: 'x', ylab: 'value', fx: v => String(v) });
    const U = axes({ x: 590, y: 50, w: 330, h: 330, xr: [1, 60], yr: [0.0015, 1], logy: true, xt: [1, 10, 20, 30, 40, 50, 60], yt: [0.002, 0.01, 0.1, 1], xlab: 'cut-off M', ylab: '𝔼‖f̂ − f‖^{2}', ylabDx: 50, fy: v => String(v) });
    const Ms = ['3', String(D5.Mth), '40'];
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      F.scatter(ctx, P, D5.X, D5.Y, K.obs, { r: 1.8, alpha: 0.5 });
      polyline(ctx, P, zip(D5.x, D5.f), K.truth, { width: 3 });
      Ms.forEach((m, i) => fade(ctx, Only(p, i + 1), () => polyline(ctx, P, zip(D5.x, D5.fits[m]), K.est, { width: 2.6 })));
      U.draw(ctx);
      polyline(ctx, U, rows.map(r => [r.M, r.bias]), K.truth, { width: 2.2, dash: [7, 5] });
      polyline(ctx, U, rows.map(r => [r.M, Q1 * Math.pow(r.M, -2)]), K.bound, { width: 2, dash: [2, 4] });
      polyline(ctx, U, rows.map(r => [r.M, r.var]), K.noise, { width: 2.2 });
      [3, D5.Mth, 40].forEach((m, i) => fade(ctx, Only(p, i + 1), () => { seg(ctx, U.X(m), U.y, U.X(m), U.y + U.h, K.dial, { width: 2, dash: [5, 4] }); tx(ctx, `M = ${m}`, U.X(m) + 5, U.y + 12, { size: 14, color: K.dial, align: 'left' }); }));
      fade(ctx, G(p, 4), () => {
        polyline(ctx, U, rows.map(r => [r.M, r.pred]), K.bound, { width: 3 });
        rows.filter(r => r.mc).forEach(r => dot(ctx, U.X(r.M), U.Y(r.mc), K.err, 4.5));
        const b = rows.find(r => r.M === D5.bestM);
        dot(ctx, U.X(b.M), U.Y(b.pred), K.focus, 6);
        lab(ctx, `best M = ${b.M}`, U.X(15), U.Y(0.055), { size: 13.5, color: K.focus, align: 'left' });
      });
      key(ctx, 80, 450, [['data, n = 512, σ = 0.5', K.obs, 'dot'], ['f_{1}, the β = 1 function', K.truth], ['projection estimate', K.est, null, Math.min(G(p, 1), clamp(4 - p.st))]], { lh: 22, size: 13 });
      key(ctx, 600, 445, [['bias Σ_{j>M}θ_{j}^{2}', K.truth, [7, 5]], ['Lemma 3.14: QM^{−2}', K.bound, [2, 4]], ['variance σ^{2}M/n', K.noise], ['exact total, and Monte Carlo', K.bound, null, G(p, 4)]], { lh: 21, size: 13 });
    }, { st: 0 });
    const r = M => rows.find(q => q.M === M);
    s.step(`The β = 1 function, observed at the regular design with <span class="c-n"><i>n</i> = ${D5.n}</span> and σ = ${D5.sigma}. On the right, its <span class="c-t">truncation error</span> Σ<sub><i>j</i>&gt;<i>M</i></sub> θ<sub><i>j</i></sub>² stays under <span class="c-r">Lemma 3.14's <i>QM</i><sup>−2β</sup></span> with <i>Q</i> = ${fx(Q1, 2)}, and the <span class="c-pi">variance</span> σ²<i>M</i>/<i>n</i> rises linearly.`, t => { t.mark(); });
    s.step(`<span class="c-u"><i>M</i> = 3</span>: the projection estimator keeps three coefficients. It is smooth and misses the shape: 𝔼 error ${f4(r(3).pred)}, almost all bias.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`<span class="c-u"><i>M</i> = ⌈<i>n</i><sup>1/3</sup>⌉ = ${D5.Mth}</span>, the choice of Theorem 3.15 for β = 1: 𝔼 error ${f4(r(D5.Mth).pred)}.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`<span class="c-u"><i>M</i> = 40</span>: the fit follows the noise. Bias is negligible, and the variance ${f4(r(40).var)} dominates: 𝔼 error ${f4(r(40).pred)}.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`The <span class="c-r">exact expected error</span>, bias plus variance plus a small aliasing term from frequencies above <i>n</i>/2, agrees with ${D.D5.rows.filter(q => q.mc).length} <span class="c-bad">Monte Carlo</span> points within 5 standard errors. Its minimum is at <span class="c-a"><i>M</i> = ${D5.bestM}</span>, ${f4(r(D5.bestM).pred)}; the theorem's <i>M</i> = ${D5.Mth} costs ${fx(100 * (r(D5.Mth).pred / r(D5.bestM).pred - 1), 0)}% more here. The theorem promises the rate, not the best constant.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 12: the rate
  function sceneRate() {
    const s = new Scene('#s-rate');
    const R1 = D.D6['1'], R2 = D.D6['2'];
    const P = axes({ x: 90, y: 50, w: 470, h: 350, xr: [40, 2e6], yr: [3e-6, 0.1], logx: true, logy: true, xt: [1e2, 1e3, 1e4, 1e5, 1e6], yt: [1e-5, 1e-4, 1e-3, 1e-2, 0.1], xlab: 'sample size n', ylab: '𝔼‖f̂ − f‖^{2}', ylabDx: 68, fx: v => sciC(v, 0), fy: v => sciC(v, 0) });
    const Q = axes({ x: 680, y: 50, w: 240, h: 350, xr: [40, 2e6], yr: [0, 0.8], logx: true, xt: [1e2, 1e4, 1e6], yt: [0, 0.2, 0.4, 0.6, 0.8], xlab: 'n', ylab: 'n^{2β/(2β+1)} × error', ylabDx: 44, fx: v => sciC(v, 0), fy: v => fx(v, 1) });
    const ref = (Rr) => { const r0 = Rr.rows[Rr.rows.length - 1]; return [[40, r0.mc * Math.pow(40 / r0.n, Rr.theory)], [2e6, r0.mc * Math.pow(2e6 / r0.n, Rr.theory)]]; };
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      R1.rows.forEach(r => dot(ctx, P.X(r.n), P.Y(r.mc), K.err, 4.5));
      fade(ctx, G(p, 1), () => {
        polyline(ctx, P, R1.rows.map(r => [r.n, r.pred]), K.bound, { width: 1.6 });
        polyline(ctx, P, ref(R1), K.bound, { width: 2, dash: [7, 5] });
        tx(ctx, 'slope −2/3', P.X(2e4), P.Y(ref(R1)[0][1] * Math.pow(2e4 / 40, R1.theory)) - 30, { size: 13.5, color: K.bound, align: 'left' });
      });
      fade(ctx, G(p, 2), () => {
        R2.rows.forEach(r => dot(ctx, P.X(r.n), P.Y(r.mc), K.err, 4.5, { hollow: true, width: 2 }));
        polyline(ctx, P, R2.rows.map(r => [r.n, r.pred]), K.bound, { width: 1.6 });
        polyline(ctx, P, ref(R2), K.bound, { width: 2, dash: [2, 4] });
        tx(ctx, 'slope −4/5', P.X(3e3), P.Y(ref(R2)[0][1] * Math.pow(3e3 / 40, R2.theory)) + 34, { size: 13.5, color: K.bound, align: 'right' });
      });
      key(ctx, 100, 470, [['β = 1, measured', K.err, 'dot'], ['β = 2, measured (rings)', K.err, 'dot', G(p, 2)]], { lh: 22, size: 13 });
      key(ctx, 330, 470, [['exact 𝔼 for this f', K.bound, null, G(p, 1)], ['C n^{−2β/(2β+1)}', K.bound, [7, 5], G(p, 1)]], { lh: 22, size: 13 });
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        polyline(ctx, Q, R1.rows.map((r, i) => [r.n, R1.const[i]]), K.err, { width: 2, dots: true, r: 3.5 });
        polyline(ctx, Q, R2.rows.map((r, i) => [r.n, R2.const[i]]), K.err, { width: 2, dash: [5, 4] });
        R2.rows.forEach((r, i) => dot(ctx, Q.X(r.n), Q.Y(R2.const[i]), K.err, 3.5, { hollow: true }));
        tx(ctx, 'β = 1', Q.X(1e3), Q.Y(Math.max(...R1.const)) - 16, { size: 13, color: K.err });
        tx(ctx, 'β = 2', Q.X(1e3), Q.Y(Math.min(...R2.const)) + 24, { size: 13, color: K.err });
      });
    }, { st: 0 });
    const n0 = R1.rows[0].n, n1 = R1.rows[R1.rows.length - 1].n;
    s.step(`Theorem 3.15 measured. For the β = 1 function, the projection estimator with <i>M</i> = ⌈<i>n</i><sup>1/3</sup>⌉ is run at <span class="c-n"><i>n</i> = ${n0}</span> to ${n1.toLocaleString('en-US')}, 300 samples at each size; the <span class="c-bad">mean error</span> falls from ${sciH(R1.rows[0].mc, 2)} to ${sciH(R1.rows[R1.rows.length - 1].mc, 2)}.`, t => { t.mark(); });
    s.step(`On log axes the fitted slope is ${fx(R1.slope, 3)} ± ${fx(R1.sse, 3)} (standard error of the fit); the <span class="c-r">exact expectation</span> for this <i>f</i>, fitted the same way, gives ${fx(R1.slope_pred, 3)}, and the theorem's exponent is −2/3 = ${fx(R1.theory, 3)}. So the fitted slope is not the rate. It belongs to this <i>f</i> and this range: without the factor (1 + log <i>j</i>)<sup>−0.6</sup> in the coefficients the same formula gives ${fx(R1.slope_nolog, 3)}, and for <i>n</i> from 2<sup>40</sup> to 2<sup>50</sup> it gives ${fx(R1.slope_far, 3)} with the factor.`, t => { go(t, L, 1, 1.2); t.then(); t.mark(); });
    s.step(`For β = 2 with <i>M</i> = ⌈<i>n</i><sup>1/5</sup>⌉, only ${R2.rows[0].M} to ${R2.rows[R2.rows.length - 1].M} coefficients: fitted slope ${fx(R2.slope, 3)} ± ${fx(R2.sse, 3)}, exact ${fx(R2.slope_pred, 3)}, theory −4/5 = ${fx(R2.theory, 3)}. The agreement is partly luck, since the same formula gives ${fx(R2.slope_mid, 3)} for <i>n</i> from 2<sup>20</sup> to 2<sup>40</sup>. A smoother class has a faster rate, but for no β is the bound as small as the parametric 1/<i>n</i>.`, t => { go(t, L, 2, 1.2); t.then(); t.mark(); });
    s.step(`What "≲" claims is that <i>n</i><sup>2β/(2β+1)</sup> × error stays bounded, with one constant for the whole class Θ(β, <i>Q</i>). For these two functions it lies between ${fx(Math.min(...R1.const), 2)} and ${fx(Math.max(...R1.const), 2)} for β = 1 and between ${fx(Math.min(...R2.const), 2)} and ${fx(Math.max(...R2.const), 2)} for β = 2 across a factor ${(n1 / n0).toLocaleString('en-US')} in <i>n</i>. The wiggles of the β = 1 curve come from rounding <i>M</i> up to an integer: the closed form has none when <i>M</i> is left unrounded.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 13: adaptive estimation
  function sceneAdapt() {
    const s = new Scene('#s-adapt');
    const Pc = D.D7pic, A1 = D.D7['1'], A2 = D.D7['2'], J = Pc.y.length;
    const S = axes({ x: 70, y: 50, w: 370, h: 300, xr: [0, J + 1], yr: [-0.6, 0.35], xt: [1, 10, 20, 30, 40, 50, 60], yt: [-0.5, -0.25, 0, 0.25], xlab: 'j', ylab: 'coefficient', ylabDx: 52, zero: true, fy: v => fx(v, 2) });
    const P = axes({ x: 570, y: 50, w: 350, h: 330, xr: [40, 2e6], yr: [2e-6, 0.2], logx: true, logy: true, xt: [1e2, 1e3, 1e4, 1e5, 1e6], yt: [1e-5, 1e-4, 1e-3, 1e-2, 0.1], xlab: 'n', ylab: '𝔼‖f̂ − f‖^{2}', ylabDx: 66, fx: v => sciC(v, 0), fy: v => sciC(v, 0) });
    const keptSet = new Set(Pc.kept);
    const series = (Ad, key) => Ad.rows.map(r => [r.n, r[key]]);
    const L = layer(s, (ctx, p) => {
      S.draw(ctx);
      ctx.save(); ctx.globalAlpha *= 0.14; ctx.fillStyle = K.dial; ctx.fillRect(S.x, S.Y(Pc.tau), S.w, S.Y(-Pc.tau) - S.Y(Pc.tau)); ctx.restore();
      Pc.theta.forEach((v, i) => seg(ctx, S.X(i + 1), S.Y(0), S.X(i + 1), S.Y(v), K.truth, { width: 2 }));
      Pc.y.forEach((v, i) => dot(ctx, S.X(i + 1), S.Y(v), K.obs, 2.8));
      Pc.y.forEach((v, i) => { if (keptSet.has(i + 1)) dot(ctx, S.X(i + 1), S.Y(v), K.est, 6.5, { hollow: true, width: 2.2 }); });
      seg(ctx, S.X(Pc.Mk + 0.5), S.y, S.X(Pc.Mk + 0.5), S.y + S.h, K.dial, { width: 1.8, dash: [5, 4] });
      tx(ctx, `projection keeps j ≤ ${Pc.Mk}`, S.X(Pc.Mk + 1), S.y + 14, { size: 13.5, color: K.dial, align: 'left' });
      legend(ctx, 80, 420, [['θ_{j}, β = 1 function', K.truth], ['y_{j}, n = 1024', K.obs, 'dot'], ['kept by hard thresholding', K.est, 'dot']], { lh: 22, size: 13 });
      fade(ctx, G(p, 1), () => P.draw(ctx));
      const drawSet = (Ad, a) => fade(ctx, a, () => {
        polyline(ctx, P, series(Ad, 'known'), K.truth, { width: 2.4, dash: [8, 6] });
        polyline(ctx, P, series(Ad, 'wrong'), K.err, { width: 2.4 });
        fade(ctx, G(p, 2), () => {
          polyline(ctx, P, series(Ad, 'hard'), K.est, { width: 2.6 });
          polyline(ctx, P, series(Ad, 'soft'), K.est, { width: 2.2, dash: [6, 4] });
        });
        fade(ctx, G(p, 4), () => polyline(ctx, P, series(Ad, 'hard_book'), K.est, { width: 2, dash: [2, 4] }));
      });
      fade(ctx, G(p, 1), () => { drawSet(A1, Out(p, 3)); drawSet(A2, In(p, 3)); });
      [[1, Math.min(G(p, 1), Out(p, 3))], [2, In(p, 3)]].forEach(([b, a]) => fade(ctx, a, () => tx(ctx, `truth: β = ${b}`, P.x + P.w - 6, P.y + 14, { size: 14, color: K.truth, align: 'right' })));
      key(ctx, 570, 448, [['projection, knows β', K.truth, [8, 6], G(p, 1)], ['projection, wrong β', K.err, null, G(p, 1)]], { lh: 21, size: 13 });
      key(ctx, 760, 448, [['hard, universal τ', K.est, null, G(p, 2)], ['soft, universal τ', K.est, [6, 4], G(p, 2)], ['hard, τ of (3.5)', K.est, [2, 4], G(p, 4)]], { lh: 21, size: 13 });
    }, { st: 0 });
    const l1 = A1.rows[A1.rows.length - 1], l2 = A2.rows[A2.rows.length - 1], nL = l1.n.toLocaleString('en-US');
    s.step(`Thresholding over all <i>n</i> − 1 coefficients, on one sample of the β = 1 function at <i>n</i> = ${Pc.n}: the <span class="c-q">kept coefficients</span> are those above <span class="c-u">τ</span> = σ√(2 log <i>n</i>/<i>n</i>) = ${fx(Pc.tau, 4)}, here <i>j</i> = ${Pc.kept.join(', ')}. The projection estimator would keep every <i>j</i> ≤ ${Pc.Mk} instead, chosen from β. Thresholding needs σ, but no β.`, t => { t.mark(); });
    s.step(`Error against <i>n</i> when the truth has β = 1. The <span class="c-t">projection that knows β</span> uses <i>M</i> = ⌈<i>n</i><sup>1/3</sup>⌉; one built for β = 2 uses ⌈<i>n</i><sup>1/5</sup>⌉, too few, and its <span class="c-bad">bias</span> dominates: at <i>n</i> = ${nL}, ${sciH(l1.wrong, 2)} against ${sciH(l1.known, 2)}, slope ${fx(A1.slopes.wrong, 2)} against ${fx(A1.slopes.known, 2)} (fits over <i>n</i> ≥ 1024).`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`<span class="c-q">Hard thresholding</span> at the universal τ, which never sees β, reaches ${sciH(l1.hard, 2)}, ${fx(l1.hard / l1.known, 1)} times the known-β error where log <i>n</i> = ${fx(Math.log(l1.n), 1)}. <span class="c-q">Soft thresholding</span> pays its shrinkage bias: ${sciH(l1.soft, 2)}. Slopes ${fx(A1.slopes.hard, 2)} and ${fx(A1.slopes.soft, 2)}, while (log <i>n</i>/<i>n</i>)<sup>2/3</sup>, the rate in Corollary 3.16, has the slope ${fx(A1.slope_log, 2)} over the same sizes.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Now the truth has β = 2. The projection built for β = 1 keeps ⌈<i>n</i><sup>1/3</sup>⌉ coefficients, too many, and pays variance: ${sciH(l2.wrong, 2)} at <i>n</i> = ${nL} against ${sciH(l2.known, 2)}. The same hard-thresholding estimator, unchanged, gets ${sciH(l2.hard, 2)}, slope ${fx(A2.slopes.hard, 2)} against ${fx(A2.slopes.wrong, 2)}. Adaptation pays late here: hard thresholding is clearly below the wrong projection only from <i>n</i> = ${A2.ahead[0].toLocaleString('en-US')} on, and above it for <i>n</i> up to ${A2.behind[A2.behind.length - 1].toLocaleString('en-US')}.`, t => { t.to(L, { st: 3 }, { dur: 1.4 }); t.then(); t.mark(); });
    s.step(`With the notes' τ of (3.5), α = 1/2, hard thresholding has nearly the same slope, ${fx(A2.slopes.hard_book, 2)}, but sits higher: ${sciH(l2.hard_book, 2)} at <i>n</i> = ${nL}, ${fx(l2.hard_book / l2.hard, 1)} times the error at the universal τ. Corollary 3.16 is a statement about rates; the constants in its τ are the price of a clean proof.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  [sceneOracle, sceneLsOracle, sceneBic, sceneLasso, sceneMaurey, sceneCor37, sceneFourier, sceneHaar, sceneSobolev, sceneGram, sceneIse, sceneRate, sceneAdapt].forEach(fnc => {
    try { fnc(); } catch (e) { console.error(fnc.name, e); }
  });
  Companion.applyOnly();
}());
