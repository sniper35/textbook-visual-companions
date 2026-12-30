/* Rigollet, High-Dimensional Statistics (2015), Chapter 4 (matrix estimation): scenes. Data: window.CH04
 * (assets/ch04-data.js, written by checks/ch04_matrix.py). Drawing helpers: assets/fig.js (HdsFig). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = HdsFig, K = F.K, D = window.CH04;
  const { seg, dot, tx, fade, layer, axes, polyline, scatter, hist, legend, stems, heat, facts, vec, panel, lqBall, W, G, R, Bt, fx, lerp, clamp } = F;
  const go = (t, L, k, dur = 0.9) => t.to(L, { st: k }, { dur });
  const sub = i => String(i).split('').map(c => '₀₁₂₃₄₅₆₇₈₉'[+c]).join('');
  const GREYPOS = '#c9ccd6', GREYNEG = '#5f6375';

  // Vertical bars at integer positions 1..m on axes P. o: { color(i), w, alpha, u }
  function vbars(ctx, P, vals, color, o = {}) {
    const bw = o.w ?? 14;
    vals.forEach((v, i) => {
      const x = P.X(i + 1 + (o.dx || 0)), col = typeof color === 'function' ? color(i) : color;
      const top = P.Y(Math.max(P.yr[0], v * (o.u ?? 1))), base = P.Y(P.yr[0]);
      ctx.save(); ctx.globalAlpha *= o.alpha ?? 0.8; ctx.fillStyle = col; ctx.fillRect(x - bw / 2, top, bw, base - top); ctx.restore();
    });
  }
  // Legend whose rows fade in one by one: items [alpha, label, color, dash].
  function legf(ctx, x, y, items, o = {}) { items.forEach((it, i) => fade(ctx, it[0], () => legend(ctx, x, y + i * (o.lh ?? 22), [it.slice(1)], o))); }
  // The value of row i of a facts() panel at (x, y, w) with a title, drawn again in the focus colour with weight a.
  function factHi(ctx, x, y, w, i, value, a) { fade(ctx, a, () => tx(ctx, value, x + w - 12, y + 34 + i * 23 + 7.5, { size: 14, color: K.focus, align: 'right' })); }
  // Two texts that share a place: the old one is gone at half of the step into k, the new one starts there.
  const oldA = (p, k) => clamp(1 - 2 * R(p, k - 1, k)), newA = (p, k) => clamp(2 * R(p, k - 1, k) - 1);
  function hline(ctx, P, y, color, o = {}) { seg(ctx, P.x, P.Y(y), P.x + P.w, P.Y(y), color, { width: o.width ?? 2, dash: o.dash ?? [7, 5] }); }

  // ================================================================== Scene 1: SVD as circle to ellipse
  function sceneSvd() {
    const s = new Scene('#s-svd');
    const S = D.svd, A = S.A, lam = S.lam, k = 86;
    const u = j => [S.U[0][j], S.U[1][j]], v = j => [S.V[0][j], S.V[1][j]];
    const cL = [215, 280], cR = [655, 280];
    const Ax = x => [A[0][0] * x[0] + A[0][1] * x[1], A[1][0] * x[0] + A[1][1] * x[1]];
    const P = (c, x) => [c[0] + k * x[0], c[1] - k * x[1]];
    const L = layer(s, (ctx, p) => {
      // frames
      seg(ctx, cL[0] - 150, cL[1], cL[0] + 150, cL[1], K.grid, { width: 1 }); seg(ctx, cL[0], cL[1] - 150, cL[0], cL[1] + 150, K.grid, { width: 1 });
      seg(ctx, cR[0] - 215, cR[1], cR[0] + 215, cR[1], K.grid, { width: 1 }); seg(ctx, cR[0], cR[1] - 215, cR[0], cR[1] + 215, K.grid, { width: 1 });
      ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(cL[0], cL[1], k, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
      ctx.save(); ctx.strokeStyle = K.design; ctx.lineWidth = 2.4; ctx.beginPath();
      for (let i = 0; i <= 240; i++) { const a = 2 * Math.PI * i / 240, q = P(cR, Ax([Math.cos(a), Math.sin(a)])); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); }
      ctx.stroke(); ctx.restore();
      for (let i = 0; i < 8; i++) {
        const a = Math.PI * i / 4, x = [Math.cos(a), Math.sin(a)], q = P(cL, x), r = P(cR, Ax(x));
        dot(ctx, q[0], q[1], C.GREY_B, 4); dot(ctx, r[0], r[1], C.GREY_B, 4);
      }
      tx(ctx, 'unit circle: |x|_{2} = 1', cL[0], 60, { size: 15, color: C.GREY_A });
      tx(ctx, 'its image {Ax : |x|_{2} = 1}', cR[0], 60, { size: 15, color: C.GREY_A });
      vec(ctx, 385, 280, 450, 280, C.GREY_B, { width: 2 });
      tx(ctx, 'A', 417, 264, { size: 17, color: K.design, font: 'math' });
      tx(ctx, `A = [[${A[0].map(z => fx(z, 1)).join(', ')}], [${A[1].map(z => fx(z, 1)).join(', ')}]]`, cL[0], 470, { size: 14, color: C.GREY_A, font: 'math' });
      // step 1: singular vectors and values
      fade(ctx, G(p, 1), () => {
        [0, 1].forEach(j => {
          const a = P(cL, v(j)), b = P(cR, [lam[j] * u(j)[0], lam[j] * u(j)[1]]);
          vec(ctx, cL[0], cL[1], a[0], a[1], K.spec, { width: 2.6 });
          vec(ctx, cR[0], cR[1], b[0], b[1], K.spec, { width: 2.6 });
          tx(ctx, `v_{${j + 1}}`, a[0] + (j ? -16 : 14), a[1] + (j ? 14 : -8), { size: 16, color: K.spec, font: 'math' });
          tx(ctx, `λ_{${j + 1}}u_{${j + 1}}`, b[0] + (j ? -10 : 26), b[1] + (j ? 22 : -10), { size: 16, color: K.spec, font: 'math' });
        });
        tx(ctx, `λ₁ = ${fx(lam[0], 4)},  λ₂ = ${fx(lam[1], 4)}`, cR[0], 500, { size: 15, color: K.spec });
      });
      // step 2-3: sweep x around the circle
      fade(ctx, Bt(p, 2, 3), () => {
        const a = p.ang * Math.PI / 180, x = [Math.cos(a), Math.sin(a)], q = P(cL, x), y = Ax(x), r = P(cR, y);
        vec(ctx, cL[0], cL[1], q[0], q[1], K.focus, { width: 2.4 });
        vec(ctx, cR[0], cR[1], r[0], r[1], K.focus, { width: 2.4 });
        tx(ctx, `|Ax|_{2} = ${fx(Math.hypot(y[0], y[1]), 4)}`, cR[0] + 110, 100, { size: 15, color: K.focus });
      });
      fade(ctx, G(p, 3), () => tx(ctx, `maximum at x = v₁ (${fx(S.argmax_deg, 2)}°): λ_{max}(A) = λ₁`, cL[0], 500, { size: 15, color: K.focus }));
    }, { st: 0, ang: 0 });
    s.step(`A 2 × 2 matrix <i>A</i> sends the unit circle to an ellipse. The grey dots are eight points <i>x</i> on the circle and their images <i>Ax</i>.`, t => { t.mark(); });
    s.step(`The SVD names the ellipse. The right singular vectors <span class="c-h"><i>v</i><sub>1</sub>, <i>v</i><sub>2</sub></span> are orthonormal inputs whose images <i>Av<sub>j</sub></i> = <span class="c-h">λ<sub><i>j</i></sub><i>u<sub>j</sub></i></span> are the ellipse's semi-axes: <span class="c-h">λ<sub>1</sub> = ${fx(D.svd.lam[0], 4)}</span> and <span class="c-h">λ<sub>2</sub> = ${fx(D.svd.lam[1], 4)}</span>. These are the singular values; this book writes them λ, never σ.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Sweep a <span class="c-a">unit vector <i>x</i></span> once around the circle and watch the length of <i>Ax</i>. It never exceeds λ<sub>1</sub> and never drops below λ<sub>2</sub>.`, t => { t.to(L, { st: 2, ang: 360 }, { dur: 3.2 }); t.then(); t.mark(); });
    s.step(`The longest image is at <i>x</i> = <i>v</i><sub>1</sub>, which is the variational formula λ<sub>max</sub>(<i>A</i>) = max |<i>Ax</i>|<sub>2</sub>/|<i>x</i>|<sub>2</sub>. On a grid of 7200 directions the maximum of |<i>Ax</i>|<sub>2</sub> is ${fx(D.svd.grid_max, 6)}, equal to λ<sub>1</sub> to within the grid's resolution.`, t => { t.to(L, { st: 3, ang: 360 + D.svd.argmax_deg }, { dur: 1.2 }); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 2: entrywise norms and Schatten norms
  function sceneNorms() {
    const s = new Scene('#s-norms');
    const N = D.norms, B = N.B, lam = N.lam, cs = 44;
    const P = axes({ x: 360, y: 80, w: 230, h: 200, xr: [0.4, 5.6], yr: [0, 5.5], xt: [], yt: [0, 1, 2, 3, 4, 5] });
    const L = layer(s, (ctx, p) => {
      heat(ctx, 60, 80, B, cs, { pos: GREYPOS, neg: GREYNEG, vmax: 2.6, label: 'B, a 6 × 5 matrix', labelColor: C.GREY_A });
      B.forEach((row, i) => row.forEach((b, j) => tx(ctx, fx(b, 2), 60 + j * cs + cs / 2, 80 + i * cs + cs / 2 + 1, { size: 13, color: C.WHITE })));
      const e = N.ent, sc = N.sch;
      facts(ctx, 640, 60, 290, [
        ['|B|_{1} = Σ|b_{ij}|', fx(e.l1, 4)],
        ['|B|_{2} (Frobenius)', fx(e.l2, 4)],
        ['|B|_{∞} = max |b_{ij}|', fx(e.linf, 4)],
        ['|B|_{0}, nonzero entries', String(e.l0)],
      ], { title: 'entrywise: B as a vector' });
      factHi(ctx, 640, 60, 290, 1, fx(e.l2, 4), G(p, 2)); factHi(ctx, 640, 60, 290, 3, String(e.l0), G(p, 3));
      fade(ctx, G(p, 1), () => {
        P.draw(ctx);
        vbars(ctx, P, lam, K.spec, { w: 26, u: R(p, 0, 1) });
        lam.forEach((l, i) => { tx(ctx, `λ${sub(i + 1)}`, P.X(i + 1), P.y + P.h + 16, { size: 14, color: K.spec }); tx(ctx, fx(l, 2), P.X(i + 1), P.Y(l) - 12, { size: 13, color: K.spec }); });
        tx(ctx, 'singular values of B', P.x + P.w / 2, P.y - 16, { size: 15, color: K.spec });
        facts(ctx, 640, 230, 290, [
          ['‖B‖_{1} = Σλ_{j}, nuclear', fx(sc.S1, 4)],
          ['‖B‖_{2} = |λ|_{2}, Frobenius', fx(sc.S2, 4)],
          ['‖B‖_{∞} = λ_{max}, operator', fx(sc.Sinf, 4)],
          ['rank B = |λ|_{0}', String(sc.rank)],
        ], { title: 'Schatten: vector norms of λ', color: K.spec, titleColor: K.spec });
        factHi(ctx, 640, 230, 290, 1, fx(sc.S2, 4), G(p, 2)); factHi(ctx, 640, 230, 290, 3, String(sc.rank), G(p, 3));
        // unit balls of the Schatten norms on diagonal 2 x 2 matrices
        const cx = 520, cy = 440;
        lqBall(ctx, cx, cy, 52, 1, K.spec, { width: 2 });
        lqBall(ctx, cx, cy, 52, 2, K.spec, { width: 1.6, dash: [5, 4] });
        lqBall(ctx, cx, cy, 52, Infinity, K.spec, { width: 1.2, dash: [2, 4] });
        tx(ctx, 'diag(λ₁, λ₂): balls of ‖·‖₁, ‖·‖₂, ‖·‖_{∞}', cx + 70, cy - 40, { size: 13.5, color: C.GREY_B, align: 'left' });
        tx(ctx, 'are the ℓ₁, ℓ₂, ℓ_{∞} balls of λ', cx + 70, cy - 18, { size: 13.5, color: C.GREY_B, align: 'left' });
      });
      fade(ctx, G(p, 2), () => tx(ctx, `|B|₂ = ‖B‖₂ = ${fx(sc.S2, 6)}: the one norm both views share`, 40, 374, { size: 15, color: K.focus, align: 'left' }));
      fade(ctx, G(p, 3), () => tx(ctx, `all ${e.l0} entries nonzero, yet rank ${sc.rank}: sparsity of λ, not of B`, 40, 520, { size: 15, color: K.focus, align: 'left' }));
    }, { st: 0 });
    const e = D.norms.ent, sc = D.norms.sch;
    s.step(`Treat a matrix as a long vector and the ℓ<sub><i>q</i></sub> norms carry over entry by entry: |<i>B</i>|<sub>1</sub> = ${fx(e.l1, 4)}, |<i>B</i>|<sub>2</sub> = ${fx(e.l2, 4)}, |<i>B</i>|<sub>∞</sub> = ${fx(e.linf, 4)}, and |<i>B</i>|<sub>0</sub> = ${e.l0} counts nonzero entries.`, t => { t.mark(); });
    s.step(`Schatten norms apply the same vector norms to the <span class="c-h">singular values</span> instead: ‖<i>B</i>‖<sub><i>q</i></sub> = |λ|<sub><i>q</i></sub>. The nuclear norm ‖<i>B</i>‖<sub>1</sub> = ${fx(sc.S1, 4)} is the sum of the λ<sub><i>j</i></sub>, the operator norm ‖<i>B</i>‖<sub>∞</sub> = ${fx(sc.Sinf, 4)} the largest. On diagonal matrices the unit balls are the familiar ℓ<sub><i>q</i></sub> balls.`, t => { go(t, L, 1, 1.2); t.then(); t.mark(); });
    s.step(`One norm is the same in both views: Σλ<sub><i>j</i></sub>² = Tr(<i>B</i><sup>⊤</sup><i>B</i>) = Σ<i>b<sub>ij</sub></i>², so the Frobenius norm |<i>B</i>|<sub>2</sub> = ‖<i>B</i>‖<sub>2</sub> = ${fx(sc.S2, 6)}, the Hilbert–Schmidt norm of the inner product ⟨<i>A</i>, <i>B</i>⟩ = Tr(<i>A</i><sup>⊤</sup><i>B</i>).`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`The two "zero norms" differ sharply. Every one of the ${e.l0} entries of <i>B</i> is nonzero, but only ${sc.rank} singular values are: |λ|<sub>0</sub> = rank <i>B</i> = ${sc.rank}. Low rank is sparsity in an unknown basis, and that is the structure this chapter exploits.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 3: Weyl, Hoffman-Wielandt, Hoelder
  function sceneIneq() {
    const s = new Scene('#s-ineq');
    const I = D.ineq, ex = I.ex, sa = ex.sa, sb = ex.sb;
    const P = axes({ x: 80, y: 70, w: 380, h: 290, xr: [0.4, 6.6], yr: [0, Math.ceil(sa[0] + 1)], xt: [1, 2, 3, 4, 5, 6], yt: [0, 2, 4, 6], xlab: 'index k', ylab: 'singular value', fx: v => `${v}` });
    const edges = Array.from({ length: 21 }, (_, i) => i / 20);
    const mxH = Math.max(...I.hist_weyl, ...I.hist_hw);
    const QW = axes({ x: 590, y: 70, w: 320, h: 120, xr: [0, 1.08], yr: [0, mxH * 1.15], xt: [0, 0.5, 1], yt: [], fx: v => fx(v, 1) });
    const QH = axes({ x: 590, y: 270, w: 320, h: 120, xr: [0, 1.08], yr: [0, mxH * 1.15], xt: [0, 0.5, 1], yt: [], fx: v => fx(v, 1) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      vbars(ctx, P, sa, K.spec, { w: 16, dx: -0.14 });
      vbars(ctx, P, sb, C.GREY_A, { w: 16, dx: 0.14, alpha: 0.55 });
      legend(ctx, 300, 92, [['λ_{k}(A)', K.spec, 'box'], ['λ_{k}(B), B = A + noise', C.GREY_A, 'box']], { lh: 24 });
      fade(ctx, G(p, 1), () => sa.forEach((a, i) => seg(ctx, P.X(i + 1), P.Y(a), P.X(i + 1), P.Y(sb[i]), K.err, { width: 3 })));
      const rows = [];
      rows.push([`max_{k} |λ_{k}(A) − λ_{k}(B)| = ${fx(ex.weyl_lhs, 4)} ≤ ‖A − B‖_{op} = ${fx(ex.op, 4)}`, K.err, G(p, 1)]);
      rows.push([`Σ_{k} (λ_{k}(A) − λ_{k}(B))^{2} = ${fx(ex.hw_lhs, 4)} ≤ ‖A − B‖^{2}_{F} = ${fx(ex.fro2, 4)}`, K.err, G(p, 2)]);
      rows.push([`⟨A, B⟩ = ${fx(ex.inner, 3)} ≤ ‖A‖_{1}‖B‖_{∞} = ${fx(ex.holder, 3)}`, K.err, G(p, 4)]);
      rows.forEach((r, i) => fade(ctx, r[2], () => tx(ctx, r[0], 80, 430 + i * 28, { size: 15, color: r[1], align: 'left' })));
      fade(ctx, G(p, 3), () => {
        [[QW, I.hist_weyl, 'Weyl: gap / ‖A − B‖_{op}', I.max.weyl], [QH, I.hist_hw, 'Hoffman–Wielandt: Σ gaps² / ‖A − B‖^{2}_{F}', I.max.hw]].forEach(([Q, h, lab, m]) => {
          Q.draw(ctx);
          hist(ctx, Q, edges, h, K.err, { alpha: 0.7, u: R(p, 2, 3) });
          seg(ctx, Q.X(1), Q.y - 4, Q.X(1), Q.y + Q.h, K.bound, { width: 2.4 });
          tx(ctx, lab, Q.x + Q.w / 2, Q.y - 16, { size: 14, color: C.GREY_A });
          tx(ctx, `largest ${fx(m, 4)}`, Q.X(1) - 6, Q.y + 12, { size: 13.5, color: K.bound, align: 'right' });
        });
        tx(ctx, `ratios over ${I.trials} random pairs`, QH.x + QH.w / 2, QH.y + QH.h + 36, { size: 14, color: C.GREY_B });
      });
    }, { st: 0 });
    s.step(`Two 8 × 6 matrices: a Gaussian <i>A</i> and <i>B</i> = <i>A</i> + 0.45<i>G</i>. Their singular values, side by side in decreasing order, move much less than the matrix did.`, t => { t.mark(); });
    s.step(`<b>Weyl</b>: no singular value moves by more than the operator norm of the perturbation. Here the largest <span class="c-bad">gap</span> is ${fx(I.ex.weyl_lhs, 4)} against ‖<i>A</i> − <i>B</i>‖<sub>op</sub> = ${fx(I.ex.op, 4)}. This is the step in Theorem 4.3 that keeps noise from moving λ<sub><i>j</i></sub> by more than τ.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`<b>Hoffman–Wielandt</b>: the squared gaps add up to at most ‖<i>A</i> − <i>B</i>‖²<sub>F</sub>, here ${fx(I.ex.hw_lhs, 4)} against ${fx(I.ex.fro2, 4)}. The notes use it to show that a truncated SVD is the best low-rank approximation in Frobenius norm (book p. 90).`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Over ${I.trials} random pairs, of shapes from 2 × 2 to 11 × 11, half of them a matrix and its perturbation and half unrelated, no ratio crosses the <span class="c-r">gold line at 1</span>: the largest are ${fx(I.max.weyl, 4)} for Weyl and ${fx(I.max.hw, 4)} for Hoffman–Wielandt.`, t => { go(t, L, 3, 1.3); t.then(); t.mark(); });
    s.step(`<b>Hölder</b> for Schatten norms, ⟨<i>A</i>, <i>B</i>⟩ ≤ ‖<i>A</i>‖<sub><i>q</i></sub>‖<i>B</i>‖<sub><i>p</i></sub> with 1/<i>p</i> + 1/<i>q</i> = 1: for the pair above, ${fx(I.ex.inner, 3)} ≤ ‖<i>A</i>‖<sub>1</sub>‖<i>B</i>‖<sub>∞</sub> = ${fx(I.ex.holder, 3)}. Over the random pairs with <i>q</i> ∈ {1, 2, ∞} the largest ratio is ${fx(I.max.holder, 4)}. Equality does occur: take <i>B</i> = <i>A</i> and <i>q</i> = <i>p</i> = 2.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 4: the multivariate regression model
  function sceneModel() {
    const s = new Scene('#s-model');
    const M = D.model, cs = 11, y0 = 110;
    const P = axes({ x: 640, y: 110, w: 270, h: 200, xr: [0.4, 8.6], yr: [0, 5.5], xt: [], yt: [0, 1, 2, 3, 4, 5] });
    const L = layer(s, (ctx, p) => {
      const sw = clamp(R(p, 2, 3) * 2 - 1), so = clamp(1 - 2 * R(p, 2, 3));   // the first matrix leaves before the second comes
      fade(ctx, so, () => heat(ctx, 40, y0, M.Y, cs, { pos: K.obs, neg: C.MAROON, vmax: 3, label: '𝕐: n × T', labelColor: K.obs }));
      fade(ctx, sw, () => heat(ctx, 40, y0, M.YL, cs, { pos: K.obs, neg: C.MAROON, vmax: 3, label: '𝕐: n × T', labelColor: K.obs }));
      tx(ctx, '=', 150, y0 + 110, { size: 24, color: C.GREY_A });
      heat(ctx, 172, y0, M.X, cs, { pos: GREYPOS, neg: GREYNEG, vmax: 2.2, label: '𝕏: n × d', labelColor: K.design });
      fade(ctx, so, () => heat(ctx, 318, y0, M.Th, cs, { vmax: 1.4, label: 'Θ*: d × T', labelColor: K.truth }));
      fade(ctx, sw, () => heat(ctx, 318, y0, M.L, cs, { vmax: 2.2, label: 'Θ*: d × T', labelColor: K.truth }));
      tx(ctx, '+', 428, y0 + 110, { size: 24, color: C.GREY_A });
      heat(ctx, 450, y0, M.E, cs, { pos: K.noise, neg: C.MAROON, vmax: 1.2, label: 'E: noise', labelColor: K.noise });
      fade(ctx, Math.min(G(p, 1), so), () => M.rows.forEach(r => {
        ctx.save(); ctx.strokeStyle = K.focus; ctx.lineWidth = 2; ctx.strokeRect(316, y0 + r * cs - 2, M.T * cs + 3, cs + 3); ctx.restore();
      }));
      fade(ctx, G(p, 2), () => {
        P.draw(ctx);
        fade(ctx, so, () => vbars(ctx, P, M.svTh, K.spec, { w: 18 }));
        fade(ctx, sw, () => vbars(ctx, P, M.svL, K.spec, { w: 18 }));
        M.svTh.forEach((v, i) => tx(ctx, `λ${sub(i + 1)}`, P.X(i + 1), P.y + P.h + 16, { size: 13, color: K.spec }));
        tx(ctx, 'singular values of Θ*', P.x + P.w / 2, P.y - 18, { size: 15, color: K.spec });
        [[so, 3], [sw, 2]].forEach(([a, rk]) => fade(ctx, a, () => tx(ctx, `rank Θ* = ${rk}`, P.x + P.w / 2, P.y + P.h + 48, { size: 16, color: K.focus })));
      });
      tx(ctx, `n = ${M.n} observations, d = ${M.d} covariates, T = ${M.T} tasks`, 300, 380, { size: 15, color: K.size });
      fade(ctx, Math.min(G(p, 1), so), () => tx(ctx, `rows ${M.rows.map(r => r + 1).join(', ')} of Θ* are nonzero: the same variables matter in every task`, 300, 410, { size: 14.5, color: K.focus }));
      fade(ctx, sw, () => tx(ctx, 'dense but of rank 2: every column mixes the same two profiles', 300, 410, { size: 14.5, color: K.focus }));
    }, { st: 0 });
    s.step(`Model (4.1): <span class="c-e">𝕐</span> = 𝕏<span class="c-t">Θ*</span> + <span class="c-pi"><i>E</i></span>. Each of the <span class="c-n"><i>T</i> = ${M.T}</span> columns of 𝕐 is its own linear regression on the same design 𝕏 with <span class="c-n"><i>n</i> = ${M.n}</span> rows and <span class="c-n"><i>d</i> = ${M.d}</span> columns: <i>T</i> tasks, like the notes' restaurants each reporting its own sales.`, t => { t.mark(); });
    s.step(`The notes' first structure: <span class="c-t">Θ*</span> is row sparse, with the same few nonzero rows in every column (here rows ${M.rows.map(r => r + 1).join(', ')}). The same variables drive sales in every restaurant, with different weights.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`A matrix with three nonzero rows has rank at most three. Its <span class="c-h">singular values</span> are ${M.svTh.slice(0, 3).map(v => fx(v, 3)).join(', ')} and then zeros. The chapter uses this rank structure rather than the sparsity.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Rank is the more general structure. This second <span class="c-t">Θ*</span>, shown with its own responses <span class="c-e">𝕐</span>, has no zero entry at all, yet rank 2: its columns live in a two-dimensional space, a few canonical profiles that every task mixes. The notes estimate such matrices by thresholding singular values.`, t => { go(t, L, 3, 1.2); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 5: the sub-Gaussian matrix model and Lemma 4.2
  function sceneLemma() {
    const s = new Scene('#s-lemma');
    const Lm = D.lemma, mx = Math.max(...Lm.counts);
    const P = axes({ x: 90, y: 60, w: 540, h: 300, xr: [0.7, 1.0], yr: [0, mx * 1.18], xt: [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0], yt: [], xlab: '‖F‖_{op} over 4000 draws of the noise', fx: v => fx(v, 2) });
    const Z = axes({ x: 90, y: 482, w: 540, h: 10, xr: [0, 3.5], yr: [0, 1], xt: [0, 1, 2, 3], yt: [], fx: v => fx(v, 0) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      hist(ctx, P, Lm.edges, Lm.counts, K.err, { alpha: 0.7 });
      seg(ctx, P.X(Lm.mean), P.y, P.X(Lm.mean), P.y + P.h, K.err, { width: 2.4 });
      tx(ctx, `mean ${fx(Lm.mean, 4)}`, P.X(Lm.mean) - 6, P.y + 10, { size: 14, color: K.err, align: 'right' });
      fade(ctx, G(p, 1), () => {
        seg(ctx, P.X(Lm.gordon), P.y + 24, P.X(Lm.gordon), P.y + P.h, K.bound, { width: 2.4, dash: [7, 5] });
        tx(ctx, `(√d + √T)/√n = ${fx(Lm.gordon, 4)}`, P.X(Lm.gordon) + 6, P.y + 34, { size: 14, color: K.bound, align: 'left' });
      });
      fade(ctx, G(p, 2), () => {
        seg(ctx, P.X(Lm.q95), P.y + 54, P.X(Lm.q95), P.y + P.h, K.dial, { width: 2.2, dash: [4, 4] });
        tx(ctx, `95% quantile ${fx(Lm.q95, 4)}`, P.X(Lm.q95) + 6, P.y + 64, { size: 14, color: K.dial, align: 'left' });
        tx(ctx, `largest of 4000: ${fx(Lm.max, 4)}`, P.X(Lm.q95) + 6, P.y + 88, { size: 14, color: K.err, align: 'left' });
      });
      fade(ctx, G(p, 3), () => {
        Z.draw(ctx);
        ctx.save(); ctx.globalAlpha *= 0.75; ctx.fillStyle = K.err; ctx.fillRect(Z.X(Lm.edges[0]), Z.y - 8, Z.X(Lm.max) - Z.X(Lm.edges[0]), 18); ctx.restore();
        seg(ctx, Z.X(Lm.lemma), Z.y - 16, Z.X(Lm.lemma), Z.y + 12, K.bound, { width: 3 });
        tx(ctx, `Lemma 4.2, δ = 0.05: ${fx(Lm.lemma, 4)}`, Z.X(Lm.lemma), Z.y - 28, { size: 14, color: K.bound });
        tx(ctx, 'all 4000 draws', Z.X(0.82), Z.y - 28, { size: 13.5, color: K.err });
        tx(ctx, 'the same values on a scale that reaches the bound', Z.x + Z.w / 2, 422, { size: 13.5, color: C.GREY_B });
      });
      facts(ctx, 680, 70, 250, [
        ['n', String(Lm.n), K.size], ['d', String(Lm.d), K.size], ['T', String(Lm.T), K.size], ['σ', '1', K.noise], ['design', '𝕏^{⊤}𝕏 = nI_{d}', C.WHITE]
      ], { title: 'the sub-Gaussian matrix model' });
      tx(ctx, 'y = 𝕏^{⊤}𝕐/n = Θ* + F', 805, 250, { size: 16, color: C.GREY_A, font: 'math' });
      tx(ctx, 'F = 𝕏^{⊤}E/n ∼ subG_{d×T}(σ^{2}/n)', 805, 278, { size: 15, color: K.noise, font: 'math' });
    }, { st: 0 });
    s.step(`Under ORT, 𝕏<sup>⊤</sup>𝕏 = <i>n</i>I<sub><i>d</i></sub>, the model becomes <i>y</i> = Θ* + <span class="c-pi"><i>F</i></span>, the sub-Gaussian matrix model (4.2). Thresholding needs to know how large <span class="c-pi"><i>F</i></span> is in operator norm. The histogram is ‖<i>F</i>‖<sub>op</sub> for ${Lm.reps} draws of Gaussian noise with <i>n</i> = ${Lm.n}, <i>d</i> = ${Lm.d}, <i>T</i> = ${Lm.T}: mean ${fx(Lm.mean, 4)}.`, t => { t.mark(); });
    s.step(`For Gaussian entries Gordon's inequality gives 𝔼‖<i>F</i>‖<sub>op</sub> ≤ <span class="c-r">(√<i>d</i> + √<i>T</i>)σ/√<i>n</i> = ${fx(Lm.gordon, 4)}</span>, a little above the measured mean. The operator norm grows like √(<i>d</i> ∨ <i>T</i>), far below the Frobenius norm's √(<i>dT</i>).`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`The fluctuations are small: 95% of the draws fall below <span class="c-u">${fx(Lm.q95, 4)}</span> and the largest of ${Lm.reps} is ${fx(Lm.max, 4)}.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Lemma 4.2 bounds the same quantity for any sub-Gaussian noise: ‖<i>F</i>‖<sub>op</sub> ≤ 4σ′√(log(12)(<i>d</i> ∨ <i>T</i>)) + 2σ′√(2 log(1/δ)) with σ′ = σ/√<i>n</i>. At δ = 0.05 that is <span class="c-r">${fx(Lm.lemma, 4)}</span>, ${fx(Lm.lemma / Lm.q95, 1)} times the measured 95% quantile: right in shape, generous in its constants from the 1/4-net.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 6: singular value thresholding, Theorem 4.3
  function sceneSvt() {
    const s = new Scene('#s-svt');
    const V = D.svt, ex = V.ex, sw = V.sweep;
    const lamFull = ex.lam.concat(Array(12 - ex.lam.length).fill(0));
    const P = axes({ x: 70, y: 60, w: 380, h: 300, xr: [0.3, 12.7], yr: [0, 7], xt: [1, 4, 8, 12], yt: [0, 2, 4, 6], xlab: 'index j', ylab: 'singular value', fx: v => `${v}` });
    const Q = axes({ x: 580, y: 60, w: 340, h: 300, xr: [0, 17], yr: [0.1, 5000], logy: true, xt: [1, 4, 8, 12, 16], yt: [0.1, 1, 10, 100, 1000], xlab: 'rank r of Θ*', ylab: '‖Θ̂^{svt} − Θ*‖^{2}_{F}', ylabDx: 50, fy: v => (v < 1 ? fx(v, 1) : String(v)) });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      ctx.save(); ctx.globalAlpha *= 0.14; ctx.fillStyle = K.noise; ctx.fillRect(P.x, P.Y(ex.Fop), P.w, P.Y(0) - P.Y(ex.Fop)); ctx.restore();
      tx(ctx, `‖F‖_{op} = ${fx(ex.Fop, 3)}`, P.x + P.w - 6, P.Y(ex.Fop) - 10, { size: 13.5, color: K.noise, align: 'right' });
      const g2 = G(p, 2), kept = ex.sy.slice(0, 12).map(v => (v > 2 * ex.tau_p ? v : 0));
      vbars(ctx, P, ex.sy.slice(0, 12).map((v, i) => (kept[i] ? 0 : v)), K.spec, { w: 14 });
      vbars(ctx, P, kept, K.spec, { w: 14, alpha: 0.8 * (1 - g2) });
      vbars(ctx, P, kept, K.est, { w: 14, alpha: 0.8 * g2 });
      lamFull.forEach((l, i) => seg(ctx, P.X(i + 1) - 11, P.Y(l), P.X(i + 1) + 11, P.Y(l), K.truth, { width: 3 }));
      fade(ctx, G(p, 1), () => { hline(ctx, P, 2 * ex.tau_book, K.bound, { width: 2.4 }); tx(ctx, `2τ from (4.3) = ${fx(2 * ex.tau_book, 3)}`, P.x + P.w - 6, P.Y(2 * ex.tau_book) - 12, { size: 14, color: K.bound, align: 'right' }); });
      fade(ctx, G(p, 2), () => { hline(ctx, P, 2 * ex.tau_p, K.dial, { width: 2.4 }); tx(ctx, `2τ = ${fx(2 * ex.tau_p, 3)}`, P.x + P.w - 6, P.Y(2 * ex.tau_p) - 12, { size: 14, color: K.dial, align: 'right' }); });
      legend(ctx, 80, 440, [['λ̂_{j}: singular values of y', K.spec, 'box'], ['λ_{j}: singular values of Θ*', K.truth]], { lh: 24 });
      fade(ctx, g2, () => legend(ctx, 300, 440, [['kept by 2τ', K.est, 'box']], { lh: 24 }));
      const rows = [];
      rows.push([`keeps ${ex.kept_book}: error ‖Θ̂ − Θ*‖^{2}_{F} = ${fx(ex.err_book, 3)}`, K.bound, G(p, 1) * oldA(p, 2)]);
      rows.push([`keeps ${ex.kept_p}: error ${fx(ex.err_p, 3)}, against ${fx(ex.err_y, 3)} for y itself`, K.dial, newA(p, 2)]);
      rows.forEach(r => fade(ctx, r[2], () => tx(ctx, r[0], 80, 504, { size: 14.5, color: r[1], align: 'left' })));
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        polyline(ctx, Q, sw.map(r => [r.r, r.pred]), K.bound, { width: 2.4, u: R(p, 2, 3) });
        polyline(ctx, Q, sw.map(r => [r.r, r.mean]), K.err, { width: 0.001, dots: true, r: 4.5 });
        legend(ctx, 590, 440, [['measured mean over 150 draws, all λ_{j} = 5', K.err, 'dot']]);
        tx(ctx, 'σ^{2}r(d + T − r)/n', Q.X(16) - 4, Q.Y(sw[sw.length - 1].pred) + 22, { size: 14, color: K.bound, align: 'right' });
      });
      fade(ctx, G(p, 4), () => {
        polyline(ctx, Q, sw.map(r => [r.r, r.bound]), K.bound, { width: 2, dash: [7, 5] });
        tx(ctx, '144 r τ^{2}', Q.X(16) - 4, Q.Y(sw[sw.length - 1].bound) - 14, { size: 14, color: K.bound, align: 'right' });
        seg(ctx, Q.x, Q.Y(V.ls), Q.x + Q.w, Q.Y(V.ls), C.GREY_B, { width: 1.6, dash: [3, 4] });
        tx(ctx, `y itself: σ^{2}dT/n = ${fx(V.ls, 1)}`, Q.x + 8, Q.Y(V.ls) - 12, { size: 13.5, color: C.GREY_B, align: 'left' });
      });
    }, { st: 0 });
    const r16 = sw[sw.length - 1];
    s.step(`Observe <i>y</i> = <span class="c-t">Θ*</span> + <i>F</i> with Θ* of rank 4 and singular values <span class="c-t">${ex.lam.join(', ')}</span>, under the noise of Scene 5. By Weyl each <span class="c-h">λ̂<sub><i>j</i></sub></span> sits within ‖<i>F</i>‖<sub>op</sub> = ${fx(ex.Fop, 3)} of its <span class="c-t">λ<sub><i>j</i></sub></span>, and the noise alone fills the shaded band.`, t => { t.mark(); });
    s.step(`Definition 4.1 keeps the singular triples with λ̂<sub><i>j</i></sub> &gt; 2τ. With τ from (4.3) at δ = 0.05, <span class="c-r">2τ = ${fx(2 * ex.tau_book, 3)}</span>: nothing survives and the error is ‖Θ*‖²<sub>F</sub> = ${fx(ex.err_book, 3)}. The theorem only needs τ ≥ ‖<i>F</i>‖<sub>op</sub>; the constants of Lemma 4.2 place τ about four times higher than that.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Put τ just above the noise instead, <span class="c-u">τ = 1.1(√<i>d</i> + √<i>T</i>)σ/√<i>n</i> = ${fx(ex.tau_p, 3)}</span>. Two <span class="c-q">singular triples</span> are kept, the two signal directions that stand clear of 2τ, and the error drops to ${fx(ex.err_p, 3)}, half of what <i>y</i> itself costs (${fx(ex.err_y, 3)}). The rule cuts at 2τ, twice the noise level, and so drops the third signal value 1.4. Cutting at ${fx(ex.tau_p, 3)} itself would keep three and err ${fx(ex.err_1, 3)}.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Theorem 4.3 bounds the error by a multiple of rank(Θ*)τ² ≍ σ² rank(Θ*)(<i>d</i> ∨ <i>T</i>)/<i>n</i>, at fixed δ. With every λ<sub><i>j</i></sub> = 5 the <span class="c-bad">measured mean</span> over 150 draws follows <span class="c-r">σ²<i>r</i>(<i>d</i> + <i>T</i> − <i>r</i>)/<i>n</i></span>, the number of free parameters in a rank-<i>r</i> matrix times σ²/<i>n</i>: ${fx(r16.mean, 3)} against ${fx(r16.pred, 3)} at <i>r</i> = 16.`, t => { go(t, L, 3, 1.3); t.then(); t.mark(); });
    s.step(`The theorem's bound <span class="c-r">144 <i>r</i>τ²</span> held in every one of the ${sw.reduce((a, r) => a + r.held, 0)} draws, as it must whenever ‖<i>F</i>‖<sub>op</sub> ≤ τ, but it sits ${Math.round(sw[0].bound / sw[0].mean)} (<i>r</i> = 1) to ${Math.round(r16.bound / r16.mean)} (<i>r</i> = 16) times above the mean error. The grey line is the price of ignoring rank: <i>y</i> itself costs σ²<i>dT</i>/<i>n</i> = ${fx(V.ls, 1)} at every <i>r</i>.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 7: penalisation by rank, Theorem 4.4, Remark 4.5
  function sceneRank() {
    const s = new Scene('#s-rank');
    const Rk = D.rank, sv = Rk.sv2n.slice(0, 12), crit = Rk.crit;
    const P = axes({ x: 70, y: 60, w: 370, h: 300, xr: [0.3, 12.7], yr: [0, 9.6], xt: [1, 4, 8, 12], yt: [0, 2, 4, 6, 8], xlab: 'index j', ylab: 'λ_{j}(Ȳ)^{2}/n', fx: v => `${v}` });
    const cmin = Math.min(...crit), cmax = Math.max(...crit);
    const Q = axes({ x: 560, y: 60, w: 360, h: 300, xr: [-0.5, 20.5], yr: [Math.floor(cmin - 8), Math.ceil(cmax + 2)], xt: [0, 5, 10, 15, 20], yt: [25, 35, 45, 55, 65].filter(v => v >= cmin - 8 && v <= cmax + 2), xlab: 'rank k', ylab: 'criterion', ylabDx: 42, fx: v => `${v}` });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      vbars(ctx, P, sv.map((v, i) => (i < Rk.k ? 0 : v)), K.spec, { w: 16 });
      vbars(ctx, P, sv.slice(0, Rk.k), K.spec, { w: 16, alpha: 0.8 * (1 - G(p, 2)) });
      vbars(ctx, P, sv.slice(0, Rk.k), K.est, { w: 16, alpha: 0.8 * G(p, 2) });
      fade(ctx, G(p, 2), () => { hline(ctx, P, 2 * Rk.tau ** 2, K.dial, { width: 2.4 }); tx(ctx, `2τ^{2} = ${fx(2 * Rk.tau ** 2, 3)}`, P.x + P.w - 6, P.Y(2 * Rk.tau ** 2) - 12, { size: 14, color: K.dial, align: 'right' }); });
      tx(ctx, 'Ȳ = 𝕏(𝕏^{⊤}𝕏)^{†}𝕏^{⊤}𝕐: projection of 𝕐 on the columns of 𝕏', P.x, 428, { size: 14, color: C.GREY_A, align: 'left' });
      fade(ctx, G(p, 1), () => {
        Q.draw(ctx);
        polyline(ctx, Q, crit.map((c, k) => [k, c]), K.err, { width: 2.4, dots: true, r: 3, u: R(p, 0, 1) });
        dot(ctx, Q.X(Rk.k), Q.Y(crit[Rk.k]), K.focus, 6);
        tx(ctx, `minimum at k = ${Rk.k}`, Q.X(Rk.k) + 10, Q.Y(crit[Rk.k]) + 22, { size: 14, color: K.focus, align: 'left' });
        tx(ctx, '(1/n)‖𝕐 − Ȳ‖^{2} + Σ_{j>k} λ_{j}^{2}/n + 2τ^{2}k', Q.x + Q.w / 2, Q.y - 16, { size: 14, color: C.GREY_A, font: 'math' });
      });
      const rows = [];
      rows.push([`one draw: (1/n)‖𝕏Θ̂^{rk} − 𝕏Θ*‖^{2} = ${fx(Rk.err, 4)}; bound 8 r τ^{2} = ${fx(Rk.bound, 2)}`, K.err, G(p, 3)]);
      rows.push([`30 draws: k = 3 chosen ${Rk.k_count3} times, mean error ${fx(Rk.mean_rk, 4)}`, K.err, G(p, 3)]);
      rows.push([`12 draws: nuclear norm ${fx(Rk.mean_nuc, 4)} at τ = ${fx(Rk.tau_nuc, 3)}, ${fx(Rk.nuc_best, 4)} at the best τ = ${fx(Rk.nuc_best_tau, 1)}; rank penalty ${fx(Rk.mean_rk12, 4)}`, K.err, G(p, 4)]);
      rows.forEach((r, i) => fade(ctx, r[2], () => tx(ctx, r[0], 70, 464 + i * 26, { size: 14.5, color: r[1], align: 'left' })));
    }, { st: 0 });
    s.step(`Now drop ORT: a Gaussian design with <span class="c-n"><i>n</i> = ${Rk.n}, <i>d</i> = ${Rk.d}, <i>T</i> = ${Rk.T}</span> and Θ* of rank 3. Project 𝕐 onto the column span of 𝕏 to get 𝕐̄. The bars are its <span class="c-h">squared singular values over <i>n</i></span>: three stand out.`, t => { t.mark(); });
    s.step(`The rank-penalised criterion splits by Pythagoras: ‖𝕐 − 𝕏Θ‖² = ‖𝕐 − 𝕐̄‖² + ‖𝕐̄ − 𝕏Θ‖², and among rank-<i>k</i> matrices the truncated SVD of 𝕐̄ minimises the second term (Hoffman–Wielandt). What is left is a function of <i>k</i> alone, minimised at <i>k</i> = ${Rk.k}.`, t => { go(t, L, 1, 1.3); t.then(); t.mark(); });
    s.step(`Adding the <i>k</i>-th direction lowers the fit term by λ<sub><i>k</i></sub>²/<i>n</i> and costs 2τ², so the rule is: keep <i>j</i> when λ<sub><i>j</i></sub>²/<i>n</i> &gt; <span class="c-u">2τ²</span>. Rank penalisation is hard singular value thresholding of 𝕐̄ at √(2<i>n</i>)τ, one projection and one SVD, where BIC has to search over supports.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Theorem 4.4 bounds the error by 8 rank(Θ*)τ² = ${fx(Rk.bound, 2)} with no assumption on 𝕏, as soon as √<i>n</i>τ exceeds the noise ‖Φ<sup>⊤</sup><i>E</i>‖<sub>op</sub> inside the column span. The <span class="c-bad">measured error</span> is ${fx(Rk.err, 4)} here, and over 30 draws the rank is right ${Rk.k_count3} times with mean error ${fx(Rk.mean_rk, 4)}.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`Remark 4.5's convex relaxation replaces rank by the nuclear norm. At τ = ${fx(Rk.tau_nuc, 3)}, just above the mean of (2/<i>n</i>)‖𝕏<sup>⊤</sup><i>E</i>‖<sub>op</sub> (${fx(Rk.lvl_mean, 3)}), it errs ${fx(Rk.mean_nuc, 4)} against ${fx(Rk.mean_rk12, 4)} for the rank penalty on the same 12 draws. The penalty shrinks what it keeps: a least squares refit inside the same row and column spaces errs ${fx(Rk.nuc_deshrunk, 4)}. With τ chosen in hindsight, ${fx(Rk.nuc_best_tau, 1)}, the nuclear norm errs ${fx(Rk.nuc_best, 4)}.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 8: covariance estimation, Theorem 4.6
  function sceneCov() {
    const s = new Scene('#s-cov');
    const rows = D.cov.rows, ds = [10, 40, 160];
    const P = axes({ x: 100, y: 50, w: 500, h: 380, xr: [16, 6400], yr: [0.04, 20], logx: true, logy: true, xt: [20, 80, 320, 1280, 5120], yt: [0.1, 0.3, 1, 3, 10], xlab: 'sample size n', ylab: '‖Σ̂ − Σ‖_{op} / ‖Σ‖_{op}', ylabDx: 56, fy: v => String(v) });
    const ser = dd => rows.filter(r => r.d === dd);
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      fade(ctx, G(p, 4), () => { ctx.save(); ctx.globalAlpha *= 0.14; ctx.fillStyle = K.err; ctx.fillRect(P.x, P.y, P.w, P.Y(1) - P.y); ctx.restore();
        tx(ctx, 'error above ‖Σ‖_{op}: worse than guessing 0', P.x + P.w - 8, P.y + 16, { size: 13.5, color: K.err, align: 'right' }); });
      ds.forEach((dd, i) => {
        const a = dd === 40 ? 1 : G(p, 1);
        fade(ctx, a, () => {
          const sr = ser(dd);
          fade(ctx, G(p, 2), () => polyline(ctx, P, sr.map(r => [r.n, r.rate]), K.bound, { width: 1.8, dash: [6, 5] }));
          fade(ctx, G(p, 3), () => polyline(ctx, P, sr.map(r => [r.n, r.pred]), K.truth, { width: 1.8 }));
          polyline(ctx, P, sr.map(r => [r.n, r.mean]), K.err, { width: 2, dots: true, r: 4 });
          const last = sr[sr.length - 1];
          tx(ctx, `d = ${dd}`, P.X(last.n) + 8, P.Y(last.mean), { size: 14, color: K.size, align: 'left' });
        });
      });
      legf(ctx, 660, 80, [[1, 'measured mean over 60 samples', K.err, 'dot'], [G(p, 2), '√(d/n) ∨ d/n: Theorem 4.6, no constant', K.bound, [6, 5]], [G(p, 3), '(1 + √(d/n))^{2} − 1: spectrum edge', K.truth]], { lh: 28, size: 13 });
      fade(ctx, G(p, 2), () => facts(ctx, 660, 190, 270, [['measured / rate, lowest', fx(D.cov.cmin, 2), K.bound], ['measured / rate, highest', fx(D.cov.cmax, 2), K.bound]], { title: 'the hidden constant' }));
      facts(ctx, 660, 320, 270, [['Σ', 'I_{d}', K.truth], ['X_{i}', 'N(0, I_{d})', K.obs], ['n', '20 to 5120', K.size]], { title: 'setting' });
    }, { st: 0 });
    const r40 = rows.filter(r => r.d === 40), a = r40.find(r => r.n === 640), b = r40.find(r => r.n === 40);
    s.step(`Estimate Σ = I<sub>40</sub> by the empirical covariance Σ̂ = (1/<i>n</i>)Σ<i>X<sub>i</sub>X<sub>i</sub></i><sup>⊤</sup>. The <span class="c-bad">operator-norm error</span>, averaged over 60 samples, falls with <i>n</i>: ${fx(b.mean, 3)} at <i>n</i> = 40, ${fx(a.mean, 3)} at <i>n</i> = 640.`, t => { t.mark(); });
    s.step(`Repeat for <span class="c-n"><i>d</i> = 10</span> and <span class="c-n"><i>d</i> = 160</span>. At every <i>n</i> the error grows with the dimension: <i>n</i> must grow with <i>d</i> for Σ̂ to be close to Σ.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Theorem 4.6 predicts ‖Σ̂ − Σ‖<sub>op</sub> ≲ ‖Σ‖<sub>op</sub>(<span class="c-r">√(<i>d</i>/<i>n</i>) ∨ <i>d</i>/<i>n</i></span>), with δ fixed. Across all 27 settings the measured error is between ${fx(D.cov.cmin, 2)} and ${fx(D.cov.cmax, 2)} times that shape. For this Σ the bound has the right shape to within a factor of ${fx(D.cov.cmax / D.cov.cmin, 1)}.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`For Gaussian data with Σ = I the limit is known. As <i>n</i> and <i>d</i> grow with <i>d</i>/<i>n</i> fixed, the largest eigenvalue of Σ̂ approaches (1 + √(<i>d</i>/<i>n</i>))², so the error approaches <span class="c-t">2√(<i>d</i>/<i>n</i>) + <i>d</i>/<i>n</i></span>. The measured means lie below it, by at most ${Math.ceil(100 * D.cov.dev.d40)}% for <i>d</i> = 40 and 160 and up to ${Math.ceil(100 * D.cov.dev.d10)}% for <i>d</i> = 10.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`The limit passes 1 at <i>n</i> ≈ 5.8<i>d</i>. Well below that the <span class="c-bad">error exceeds ‖Σ‖<sub>op</sub></span>, the error of guessing the zero matrix, and Σ̂ says little about Σ in operator norm. The notes' cure is structure: sparsity in Σ, or in its top eigenvector, which is where sparse PCA comes in.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 9: Figure 4.1 stand-in, PCA of the NCI60 microarray
  function sceneNci() {
    const s = new Scene('#s-nci');
    const Nc = D.nci, pc = Nc.pc, lab = Nc.labels;
    const grp = l => (l.startsWith('LEUK') || l.startsWith('K562') ? 'LEUKEMIA' : l.startsWith('MCF7') ? 'BREAST' : l);
    const COL = { LEUKEMIA: C.ORANGE, MELANOMA: C.PURPLE_A, COLON: C.GREEN, RENAL: C.TEAL, CNS: C.BLUE, BREAST: C.PINK, NSCLC: C.GOLD, OVARIAN: C.MAROON_A, PROSTATE: C.GREY_B, UNKNOWN: C.GREY_B };
    const xs = pc.map(r => r[0]), ys = pc.map(r => r[1]);
    const pad = 8, xr = [Math.min(...xs) - pad, Math.max(...xs) + pad], yr = [Math.min(...ys) - pad, Math.max(...ys) + pad];
    const P = axes({ x: 70, y: 50, w: 450, h: 400, xr, yr, xt: [], yt: [], xlab: 'PC1', ylab: 'PC2', ylabDx: 22 });
    const B = axes({ x: 600, y: 60, w: 320, h: 150, xr: [0.4, 10.6], yr: [0, 0.16], xt: [1, 5, 10], yt: [0, 0.05, 0.1, 0.15], ylab: 'share', ylabDx: 46, fx: v => `${v}`, fy: v => fx(v, 2) });
    const T = axes({ x: 600, y: 300, w: 320, h: 150, xr: [8, 8000], yr: [0, 1], logx: true, xt: [10, 100, 1000, 6830], yt: [0, 0.5, 1], xlab: 'genes kept, k', ylab: 'share of λ₁', ylabDx: 46, fx: v => String(v), fy: v => fx(v, 1) });
    const groups = [...new Set(lab.map(grp))];
    const cent = g => { const id = lab.map((l, i) => (grp(l) === g ? i : -1)).filter(i => i >= 0); return [id.reduce((a, i) => a + xs[i], 0) / id.length, id.reduce((a, i) => a + ys[i], 0) / id.length, id.length]; };
    const focusG = ['LEUKEMIA', 'MELANOMA', 'COLON'];
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      const f2 = G(p, 2);
      pc.forEach((q, i) => {
        const g = grp(lab[i]), dim = focusG.includes(g) ? 1 : 1 - 0.7 * f2;
        ctx.save(); ctx.globalAlpha *= dim; dot(ctx, P.X(q[0]), P.Y(q[1]), COL[g], 5.5); ctx.restore();
      });
      // the three separated clusters get a label beside their box; every tissue is in the key
      const box = g => { const id = lab.map((l, i) => (grp(l) === g ? i : -1)).filter(i => i >= 0);
        return { x0: Math.min(...id.map(i => xs[i])), x1: Math.max(...id.map(i => xs[i])), y0: Math.min(...id.map(i => ys[i])), y1: Math.max(...id.map(i => ys[i])) }; };
      const bl = box('LEUKEMIA'), bm = box('MELANOMA'), bc = box('COLON');
      tx(ctx, 'leukemia', P.X((bl.x0 + bl.x1) / 2), P.Y(bl.y1) - 18, { size: 14, color: COL.LEUKEMIA });
      tx(ctx, 'melanoma', P.X(bm.x0) - 12, P.Y((bm.y0 + bm.y1) / 2), { size: 14, color: COL.MELANOMA, align: 'right' });
      tx(ctx, 'colon', P.X((bc.x0 + bc.x1) / 2), P.Y(bc.y0) + 20, { size: 14, color: COL.COLON });
      const keyG = groups.filter(g => g !== 'UNKNOWN');
      fade(ctx, 1 - 0.6 * f2, () => legend(ctx, 380, 70, keyG.map(g => [g.toLowerCase(), COL[g], 'dot']), { lh: 19, size: 13 }));
      fade(ctx, G(p, 1), () => {
        B.draw(ctx);
        vbars(ctx, B, Nc.frac.slice(0, 10), i => (i < 2 ? K.spec : C.GREY_C), { w: 18 });
        tx(ctx, 'share of variance, eigenvalues 1 to 10', B.x + B.w / 2, B.y - 16, { size: 14, color: K.spec });
      });
      fade(ctx, G(p, 3), () => {
        T.draw(ctx);
        polyline(ctx, T, Nc.trunc.map(r => [r.k, r.ratio]), K.est, { width: 2.4, dots: true, r: 3.5, u: R(p, 2, 3) });
        tx(ctx, 'PC1 cut to its k largest loadings', T.x + T.w / 2, T.y - 16, { size: 14, color: K.est });
      });
    }, { st: 0 });
    const tk = k => Nc.trunc.find(r => r.k === k).ratio;
    s.step(`Figure 4.1 of the notes projects 1,387 Europeans onto two principal directions and recovers a map of Europe. Its data are not public, and nothing below tests that figure. This page runs the same method on a real stand-in: the NCI60 microarray, <span class="c-n">${Nc.n} cancer cell lines × ${Nc.d.toLocaleString('en-US')} genes</span>, projected on its first two principal directions. The colours here mark tissue types, not the page's key.`, t => { t.mark(); });
    s.step(`The <span class="c-h">eigenvalues</span> of the centred sample covariance decay slowly: PC1 carries ${fx(100 * Nc.frac[0], 1)}% of the variance and PC2 ${fx(100 * Nc.frac[1], 1)}%. With <i>d</i>/<i>n</i> = ${fx(Nc.d / Nc.n, 1)} this is far from the notes' low-dimensional regime.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Two directions out of ${Nc.d.toLocaleString('en-US')} still separate some tissues. The 8 leukaemia lines stand alone on the right, 7 of the 8 melanomas form the upper group together with 2 breast lines, and the 7 colon lines share the lower right with 4 breast lines. The plane holds only ${fx(100 * (Nc.frac[0] + Nc.frac[1]), 1)}% of the variance, so the points are not close to it.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`The notes then ask whether a few genes could do the job. For NCI60, cutting PC1 to its largest loadings keeps ${fx(tk(100), 3)} of λ<sub>1</sub> with 100 genes, ${fx(tk(1000), 3)} with 1,000 and ${fx(tk(3000), 3)} with 3,000. That is only a lower bound on the <i>k</i>-sparse leading eigenvalue; Sparse PCA below asks for the best such direction.`, t => { go(t, L, 3, 1.3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 10: Figure 4.2 and the spiked model in the plane
  function sceneFig42() {
    const s = new Scene('#s-fig42');
    const Fg = D.fig42, v = Fg.v, a = Fg.a, z = Fg.z, rws = Fg.rows;
    const P = axes({ x: 60, y: 50, w: 560, h: 420, xr: [-3.5, 3.5], yr: [-2.8, 2.45], xt: [-3, -2, -1, 0, 1, 2, 3], yt: [-2, -1, 0, 1, 2], zero: true });
    const topVec = sg => {   // top eigenvector of Σ̂ for the sample at noise level sg, signed towards v
      let A = 0, B = 0, D2 = 0;
      a.forEach((ai, i) => { const x = ai * v[0] + sg * z[i][0], y = ai * v[1] + sg * z[i][1]; A += x * x; B += x * y; D2 += y * y; });
      const th = Math.atan2(2 * B, A - D2) / 2, w = [Math.cos(th), Math.sin(th)];
      return w[0] * v[0] + w[1] * v[1] < 0 ? [-w[0], -w[1]] : w;
    };
    const ist = a.reduce((b, x, i) => (Math.abs(x) > Math.abs(a[b]) ? i : b), 0);
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      const sg = p.sig;
      P.clip(ctx, () => seg(ctx, P.X(-4 * v[0]), P.Y(-4 * v[1]), P.X(4 * v[0]), P.Y(4 * v[1]), K.truth, { width: 1.8, dash: [7, 5] }));
      vec(ctx, P.X(0), P.Y(0), P.X(1.4 * v[0]), P.Y(1.4 * v[1]), K.truth, { width: 3 });
      tx(ctx, 'v', P.X(1.4 * v[0]) + 4, P.Y(1.4 * v[1]) - 16, { size: 17, color: K.truth, font: 'math' });
      P.clip(ctx, () => a.forEach((ai, i) => dot(ctx, P.X(ai * v[0] + sg * z[i][0]), P.Y(ai * v[1] + sg * z[i][1]), K.obs, 6)));
      fade(ctx, Bt(p, 1, 1), () => {
        const ax = a[ist] * v[0], ay = a[ist] * v[1], X = ax + sg * z[ist][0], Y = ay + sg * z[ist][1];
        vec(ctx, P.X(0), P.Y(0), P.X(ax), P.Y(ay), K.truth, { width: 3 });
        vec(ctx, P.X(ax), P.Y(ay), P.X(X), P.Y(Y), K.noise, { width: 3, head: 7 });
        dot(ctx, P.X(X), P.Y(Y), K.focus, 7);
        tx(ctx, '(v^{⊤}Y_{i})v', P.X(ax / 2), P.Y(ay / 2) + 22, { size: 15, color: K.truth });
        tx(ctx, 'Z_{i}', P.X(X) + 14, P.Y(Y) - 8, { size: 15, color: K.noise, align: 'left' });
      });
      // v̂ and its angle are computed for the σ on screen; the 4000-sample mean is shown only at a computed σ
      const w = topVec(sg), deg = Math.acos(Math.min(1, w[0] * v[0] + w[1] * v[1])) * 180 / Math.PI, a2 = G(p, 2);
      const rr = rws.reduce((b, r) => (Math.abs(r.sigma - sg) < Math.abs(b.sigma - sg) ? r : b)), am = clamp(1 - Math.abs(rr.sigma - sg) / 0.03) * (rr.sigma === 0.3 ? 0 : 1) * a2;
      fade(ctx, a2, () => {
        P.clip(ctx, () => seg(ctx, P.X(-4 * w[0]), P.Y(-4 * w[1]), P.X(4 * w[0]), P.Y(4 * w[1]), K.est, { width: 2.4 }));
        tx(ctx, 'v̂', P.X(2.9 * w[0]), P.Y(2.9 * w[1]) - 16, { size: 17, color: K.est });
      });
      const items = [['σ', fx(sg, 2), K.noise], ['θ = 1/σ^{2}', fx(1 / sg ** 2, 1), K.dial]];
      facts(ctx, 660, 70, 270, items, { title: 'n = 20 points in the plane', h: 150 });
      [[a2, '∠(v̂, v), this sample', `${fx(deg, 2)}°`], [am, 'mean over 4000 samples', `${fx(rr.mean_deg, 2)}°`]].forEach(([al, lab, val], i) => fade(ctx, al, () => {
        tx(ctx, lab, 672, 157.5 + i * 23, { size: 14, color: C.GREY_B, align: 'left' }); tx(ctx, val, 918, 157.5 + i * 23, { size: 14, color: K.err, align: 'right' }); }));
      legf(ctx, 670, 270, [[1, 'X_{i} = (v^{⊤}Y_{i})v + Z_{i}', K.obs, 'dot'], [1, 'span(v), the spike', K.truth, [7, 5]], [a2, 'v̂: top eigenvector of Σ̂', K.est]], { lh: 28 });
      tx(ctx, 'Σ = vv^{⊤} + σ^{2}I_{2}', 800, 400, { size: 16, color: C.GREY_A, font: 'math' });
    }, { st: 0, sig: rws[0].sigma });
    const rw = s2 => rws.find(r => r.sigma === s2);
    s.step(`Figure 4.2 of the notes, redrawn: <span class="c-n">20</span> <span class="c-e">points</span> close to the one-dimensional space spanned by <span class="c-t"><i>v</i></span>. Here σ = ${rws[0].sigma}, so they lie almost on the line.`, t => { t.mark(); });
    s.step(`Each point is <i>X<sub>i</sub></i> = <span class="c-t">(<i>v</i><sup>⊤</sup><i>Y<sub>i</sub></i>)<i>v</i></span> + <span class="c-pi"><i>Z<sub>i</sub></i></span>: a standard Gaussian amount along <i>v</i> plus isotropic noise of size σ. Raise σ to ${rw(0.15).sigma} and the <span class="c-a">marked point</span> shows the two pieces. The covariance is Σ = <i>vv</i><sup>⊤</sup> + σ²I, the spiked model with θ = 1/σ² after rescaling.`, t => { t.to(L, { st: 1, sig: 0.15 }, { dur: 1.2 }); t.then(); t.mark(); });
    s.step(`Estimate <i>v</i> by the <span class="c-q">top eigenvector v̂</span> of the empirical covariance. At σ = 0.15 it is ${fx(rw(0.15).deg, 2)}° from <i>v</i>; only the line matters, so the angle is taken between spans, ∠(<i>u</i>, <i>v</i>) = arccos |<i>u</i><sup>⊤</sup><i>v</i>|.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`At σ = 0.6, θ = ${fx(1 / 0.36, 2)}, the cloud thickens and v̂ drifts to ${fx(rw(0.6).deg, 2)}° (mean ${fx(rw(0.6).mean_deg, 2)}° over 4000 fresh samples).`, t => { t.to(L, { st: 3, sig: 0.6 }, { dur: 1.4 }); t.then(); t.mark(); });
    s.step(`At σ = 1, θ = 1: the spike is as strong as the noise and the angle is ${fx(rw(1).deg, 2)}° here, ${fx(rw(1).mean_deg, 2)}° on average. Theorem 4.8 bounds the sine of the angle by (2/θ)‖Σ̂ − Σ‖<sub>op</sub>, with Σ and Σ̂ rescaled by 1/σ².`, t => { t.to(L, { st: 4, sig: 1.0 }, { dur: 1.4 }); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 11: Davis-Kahan, Theorem 4.8 and Corollary 4.9
  function sceneDk() {
    const s = new Scene('#s-dk');
    const Dk = D.dk, rows = Dk.rows, r200 = rows.find(r => r.n === 200);
    const P = axes({ x: 500, y: 50, w: 400, h: 310, xr: [20, 4000], yr: [0.01, 10], logx: true, logy: true, xt: [25, 100, 400, 1600], yt: [0.01, 0.1, 1, 10], xlab: 'sample size n', ylab: 'sin ∠(v̂, v)', ylabDx: 50, fy: v => String(v) });
    const phi = Math.asin(Math.sqrt(r200.sin2)), c = [210, 300], rad = 170, a0 = 0.25;
    const L = layer(s, (ctx, p) => {
      // geometry
      const ua = [Math.cos(a0), Math.sin(a0)], ub = [Math.cos(a0 + phi), Math.sin(a0 + phi)];
      const Pt = q => [c[0] + rad * q[0], c[1] - rad * q[1]];
      ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(c[0], c[1], rad, -Math.PI * 0.85, 0.15); ctx.stroke(); ctx.restore();
      const A = Pt(ua), Bp = Pt(ub);
      vec(ctx, c[0], c[1], A[0], A[1], K.truth, { width: 3 });
      vec(ctx, c[0], c[1], Bp[0], Bp[1], K.est, { width: 3 });
      tx(ctx, 'v', A[0] + 14, A[1] + 4, { size: 17, color: K.truth, font: 'math' });
      tx(ctx, 'v̂', Bp[0] + 8, Bp[1] - 14, { size: 17, color: K.est });
      ctx.save(); ctx.strokeStyle = K.focus; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(c[0], c[1], 48, -a0 - phi, -a0); ctx.stroke(); ctx.restore();
      tx(ctx, '∠', c[0] + 62 * Math.cos(a0 + phi / 2) + 6, c[1] - 62 * Math.sin(a0 + phi / 2), { size: 16, color: K.focus });
      const cs = Math.cos(phi), foot = Pt([cs * ua[0], cs * ua[1]]);
      seg(ctx, Bp[0], Bp[1], foot[0], foot[1], K.err, { width: 2.6, dash: [5, 4] });
      tx(ctx, `sin ∠ = ${fx(Math.sin(phi), 3)}`, foot[0] + 4, foot[1] + 26, { size: 14, color: K.err });
      fade(ctx, G(p, 0), () => seg(ctx, A[0], A[1], Bp[0], Bp[1], K.dial, { width: 2 }));
      tx(ctx, `|v̂ − v|_{2}^{2} = 2 − 2cos ∠ ≤ 2 sin^{2} ∠`, 210, 70, { size: 14.5, color: K.dial });
      tx(ctx, '‖v̂v̂^{⊤} − vv^{⊤}‖_{F} = √2 sin ∠', 210, 96, { size: 14.5, color: C.GREY_A });
      tx(ctx, `d = ${Dk.d}, θ = ${fx(Dk.theta, 0)}, n = 200`, 210, 470, { size: 14.5, color: K.size });
      // plot
      fade(ctx, G(p, 1), () => {
        P.draw(ctx);
        polyline(ctx, P, rows.map(r => [r.n, Math.sqrt(r.sin2)]), K.err, { width: 2.2, dots: true, r: 4, u: R(p, 0, 1) });
        fade(ctx, G(p, 2), () => polyline(ctx, P, rows.map(r => [r.n, r.bound]), K.bound, { width: 2.4 }));
        fade(ctx, G(p, 3), () => polyline(ctx, P, rows.map(r => [r.n, Math.sqrt(r.bbp)]), K.truth, { width: 2, dash: [3, 3] }));
        fade(ctx, G(p, 4), () => polyline(ctx, P, rows.map(r => [r.n, r.cor]), K.bound, { width: 1.8, dash: [8, 5] }));
legf(ctx, 520, 446, [[1, 'measured, root mean square of sin ∠', K.err, 'dot'], [G(p, 2), '(2/θ)‖Σ̂ − Σ‖_{op}, mean over samples', K.bound], [G(p, 3), 'limit as n, d → ∞ (BBP)', K.truth, [3, 3]], [G(p, 4), '(1 + θ)/θ · √(d/n)', K.bound, [8, 5]]], { lh: 22, size: 13.5 });
      });
    }, { st: 0 });
    const r = n => rows.find(q => q.n === n);
    s.step(`The quantity of Theorem 4.8. The sign of an eigenvector is arbitrary, so the notes measure <span class="c-q">v̂</span> against <span class="c-t"><i>v</i></span> by the principal angle; min<sub>ε=±1</sub>|εv̂ − <i>v</i>|²<sub>2</sub> ≤ 2 sin²∠ converts it back to a distance. The angle drawn is the root mean square of sin ∠ at <i>n</i> = 200 in the setting of the next step.`, t => { t.mark(); });
    s.step(`Spiked model Σ = θ<i>vv</i><sup>⊤</sup> + I<sub>100</sub> with θ = ${fx(Dk.theta, 0)}, 80 samples at each <i>n</i>. The <span class="c-bad">measured angle</span> falls from sin ∠ ≈ ${fx(Math.sqrt(r(25).sin2), 2)} at <i>n</i> = 25 to ${fx(Math.sqrt(r(3200).sin2), 3)} at <i>n</i> = 3200.`, t => { go(t, L, 1, 1.3); t.then(); t.mark(); });
    s.step(`Davis–Kahan: sin ∠(v̂, <i>v</i>) ≤ <span class="c-r">(2/θ)‖Σ̂ − Σ‖<sub>op</sub></span>, a deterministic inequality. It held in all 640 samples. Its mean is ${fx(r(3200).bound / r(3200).sin, 1)} times the mean angle at <i>n</i> = 3200, and it stays above 1, which says nothing about a sine, up to <i>n</i> = 400.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`For Gaussian data the angle has a known limit as <i>n</i>, <i>d</i> → ∞ with <i>d</i>/<i>n</i> = γ: sin²∠ → 1 − (1 − γ/θ²)/(1 + γ/θ) when γ &lt; θ², and 1 otherwise. The <span class="c-t">dotted curve</span> matches from <i>n</i> = 50 on: at <i>n</i> = 200, ${fx(r(200).sin2, 3)} measured against ${fx(r(200).bbp, 3)}. For <i>n</i> ≤ <i>d</i>/θ² = 25 the limit is sin²∠ = 1: in the limit PCA finds nothing. At <i>d</i> = 100 the change is gradual, and the measured value at <i>n</i> = 25 is ${fx(r(25).sin2, 3)}.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`Corollary 4.9 combines Davis–Kahan with Theorem 4.6: |εv̂ − <i>v</i>|<sub>2</sub> ≲ <span class="c-r">((1 + θ)/θ)√(<i>d</i>/<i>n</i>)</span> for <i>d</i> ≤ <i>n</i> and fixed δ. The dashed line draws it with constant 1. Its slope is right for large <i>n</i>; it says nothing once <i>d</i> ≫ <i>n</i>.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 12: sparse PCA, Theorem 4.10
  function sceneSpca() {
    const s = new Scene('#s-spca');
    const Sp = D.spca, ex = Sp.ex, rows = Sp.rows;
    const S = axes({ x: 70, y: 60, w: 840, h: 170, xr: [0, 101], yr: [-0.7, 0.7], xt: [1, 25, 50, 75, 100], yt: [-0.5, 0, 0.5], zero: true, fy: v => fx(v, 1) });
    const Q = axes({ x: 100, y: 310, w: 440, h: 170, xr: [8, 400], yr: [0.002, 14], logx: true, logy: true, xt: [10, 20, 40, 80, 160, 320], yt: [0.01, 0.1, 1, 10], xlab: 'sample size n', ylab: 'min_{ε} |εv̂ − v|^{2}_{2}', ylabDx: 56, fy: v => String(v) });
    const L = layer(s, (ctx, p) => {
      S.draw(ctx);
      tx(ctx, 'coordinate j of a vector in ℝ^{100}', S.x + S.w / 2, S.y + S.h + 36, { size: 14, color: C.GREY_B });
      stems(ctx, S, Sp.v, K.truth, { color: j => (Sp.v[j] !== 0 ? K.truth : C.GREY_D), r: 3.4 });
      fade(ctx, G(p, 1), () => stems(ctx, S, ex.pca, K.est, { stem: false, hollow: true, r: 3.4 }));
      fade(ctx, G(p, 2), () => stems(ctx, S, ex.sp, K.est, { stem: false, r: 4.2 }));
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        polyline(ctx, Q, rows.map(r => [r.n, r.pca]), K.err, { width: 2, dash: [6, 4], dots: true, r: 3.5, u: R(p, 2, 3) });
        polyline(ctx, Q, rows.map(r => [r.n, r.sp]), K.err, { width: 2.4, dots: true, r: 4, u: R(p, 2, 3) });
      });
      fade(ctx, G(p, 4), () => {
        polyline(ctx, Q, rows.map(r => [r.n, r.rate_d]), K.bound, { width: 1.8, dash: [3, 4] });
        polyline(ctx, Q, rows.map(r => [r.n, r.rate_k]), K.bound, { width: 1.8, dash: [10, 5] });
      });
      legf(ctx, 600, 320, [[1, 'the spike v: 3 nonzero coordinates', K.truth], [0, ''], [G(p, 2), 'k-sparse leading eigenvector (filled)', K.est, 'dot'],
        [G(p, 3), 'error of PCA (dashed), of sparse PCA (solid)', K.err], [G(p, 4), 'd/n', K.bound, [3, 4]], [G(p, 4), 'k log(ed/k)/n', K.bound, [10, 5]]], { lh: 26, size: 13.5 });
      fade(ctx, G(p, 1), () => { dot(ctx, 611, 346, K.est, 4, { hollow: true }); tx(ctx, 'PCA: top eigenvector of Σ̂ (hollow)', 630, 346, { size: 13.5, color: C.GREY_A, align: 'left' }); });
    }, { st: 0 });
    const r = n => Sp.rows.find(q => q.n === n);
    s.step(`Sparse spiked model: Σ = θ<i>vv</i><sup>⊤</sup> + I<sub>100</sub> with θ = ${fx(Sp.theta, 0)} and a spike <span class="c-t"><i>v</i></span> with <span class="c-n"><i>k</i> = ${Sp.k}</span> nonzero coordinates (${Sp.supp.map(j => j + 1).join(', ')}). The three stand for the few genes that the notes hope would explain Figure 4.1.`, t => { t.mark(); });
    s.step(`With <i>n</i> = ${ex.n} &lt; <i>d</i> = ${Sp.d} samples, plain PCA's <span class="c-q">top eigenvector</span> (hollow) spreads its mass over all 100 coordinates: min<sub>ε</sub>|εv̂ − <i>v</i>|² = ${fx(ex.e_pca, 3)}, where 2 means orthogonal.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`The <i>k</i>-sparse leading eigenvector maximises <i>u</i><sup>⊤</sup>Σ̂<i>u</i> over unit vectors with |<i>u</i>|<sub>0</sub> = ${Sp.k}, by searching all ${Sp.nsupp.toLocaleString('en-US')} supports for the 3 × 3 submatrix of Σ̂ with the largest top eigenvalue. On this sample it finds the support, with error ${fx(ex.e_sp, 4)}; at <i>n</i> = ${ex.n} it does so in ${r(40).hit} of 40 samples.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Over 40 samples per <i>n</i>, the <span class="c-bad">sparse estimator's error</span> has the smaller mean at every <i>n</i>, ${fx(r(40).sp, 3)} against ${fx(r(40).pca, 3)} at <i>n</i> = 40 and ${fx(r(80).sp, 3)} against ${fx(r(80).pca, 3)} at <i>n</i> = 80. At <i>n</i> = 10 both are close to useless: the support is found in ${r(10).hit} of 40 samples.`, t => { go(t, L, 3, 1.3); t.then(); t.mark(); });
    s.step(`Theorem 4.10 replaces <i>d</i> by <span class="c-r"><i>k</i> log(<i>ed</i>/<i>k</i>)</span> = ${fx(Sp.k * Math.log(Math.E * Sp.d / Sp.k), 1)} in the rate, against <span class="c-r"><i>d</i></span> = ${Sp.d} for PCA. The gold lines are the squares of √(·/<i>n</i>), without constants. The price is computation: the search grows like (<i>ed</i>/<i>k</i>)<sup><i>k</i></sup>, and no polynomial-time method is known that attains the same rate in every regime.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 13: Problem 4.2, what thresholding Y sees
  function sceneP42() {
    const s = new Scene('#s-p42');
    const Pq = D.p42;
    const mk = x0 => axes({ x: x0, y: 70, w: 330, h: 300, xr: [0.3, 10.7], yr: [0, 55], xt: [1, 5, 10], yt: [0, 10, 20, 30, 40, 50], xlab: 'index j', fx: v => `${v}` });
    const A = mk(90), B = mk(560);
    const L = layer(s, (ctx, p) => {
      A.draw(ctx);
      ctx.save(); ctx.globalAlpha *= 0.14; ctx.fillStyle = K.noise; ctx.fillRect(A.x, A.Y(Pq.op_E0), A.w, A.Y(0) - A.Y(Pq.op_E0)); ctx.restore();
      vbars(ctx, A, Pq.sv_Y, K.spec, { w: 16 });
      tx(ctx, 'singular values of 𝕐 (n × T)', A.x + A.w / 2, A.y - 22, { size: 15, color: K.obs });
      tx(ctx, `‖E‖_{op} = ${fx(Pq.op_E0, 2)}`, A.x + A.w - 6, A.Y(Pq.op_E0) - 12, { size: 14, color: K.noise, align: 'right' });
      fade(ctx, G(p, 1), () => {
        B.draw(ctx);
        ctx.save(); ctx.globalAlpha *= 0.14; ctx.fillStyle = K.noise; ctx.fillRect(B.x, B.Y(Pq.op_PE0), B.w, B.Y(0) - B.Y(Pq.op_PE0)); ctx.restore();
        vbars(ctx, B, Pq.sv_PY, K.spec, { w: 16 });
        tx(ctx, 'singular values of P𝕐, P = 𝕏(𝕏^{⊤}𝕏)^{†}𝕏^{⊤}', B.x + B.w / 2, B.y - 22, { size: 15, color: K.obs });
        tx(ctx, `‖PE‖_{op} = ${fx(Pq.op_PE0, 2)}`, B.x + B.w - 6, B.Y(Pq.op_PE0) - 12, { size: 14, color: K.noise, align: 'right' });
      });
      fade(ctx, G(p, 2), () => [A, B].forEach(Q => [1, 2].forEach(j => seg(ctx, Q.X(j) - 12, Q.Y(40), Q.X(j) + 12, Q.Y(40), K.truth, { width: 3 }))));
      tx(ctx, `n = 400, d = 10, T = 10, rank 𝕏Θ* = 2`, 480, 450, { size: 15, color: K.size });
    }, { st: 0 });
    s.step(`Problem 4.2's setting with <span class="c-n"><i>n</i> = 400</span> rows and <span class="c-n"><i>d</i> = <i>T</i> = 10</span>: the estimator <i>M̂</i> thresholds the singular values of 𝕐 itself. The noise matrix <i>E</i> is 400 × 10, and its operator norm is <span class="c-pi">${fx(Pq.op_E0, 2)}</span> on this draw, near √<i>n</i> + √<i>T</i> = ${fx(Pq.tau_n, 2)}.`, t => { t.mark(); });
    s.step(`Projecting onto the column span of 𝕏 removes every noise direction outside it. P<i>E</i> has operator norm <span class="c-pi">${fx(Pq.op_PE0, 2)}</span>, near √<i>d</i> + √<i>T</i> = ${fx(Pq.tau_d, 2)}, and the signal is untouched because 𝕏Θ* already lies in that span.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`The <span class="c-t">teal ticks</span> mark the two singular values of the signal 𝕏Θ*, both 40. Here a threshold can separate signal from noise in either picture, but the noise on the left is about ${Math.round(Pq.op_E0 / Pq.op_PE0)} times as large. As the signal gets weaker it sinks into the noise on the left first.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.done();
  }

  [sceneSvd, sceneNorms, sceneIneq, sceneModel, sceneLemma, sceneSvt, sceneRank, sceneCov, sceneNci, sceneFig42, sceneDk, sceneSpca, sceneP42].forEach(fnc => {
    try { fnc(); } catch (e) { console.error(fnc.name, e); }
  });
  Companion.applyOnly();
}());
