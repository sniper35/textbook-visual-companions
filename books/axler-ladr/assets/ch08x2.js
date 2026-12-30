/* Axler, Linear Algebra Done Right 4e, ch08x2 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, lerp, clamp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI;

  // ---------------------------------------------------------------- small helpers
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // Oblique projection of R^3: e_1 toward the viewer (down-left), e_2 to the right, e_3 up.
  function proj3(ox, oy, k) {
    return (x, y, z) => [ox + k * (-0.55 * x + 0.95 * y), oy + k * (0.42 * x + 0.18 * y - z)];
  }
  // A filled polygon (a piece of a plane) with outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // A cross drawn up to fraction u (two strokes one after the other).
  function cross(ctx, x, y, r, color, u = 1) {
    if (u <= 0) return;
    const a = clamp(2 * u), b = clamp(2 * u - 1);
    seg(ctx, x - r, y - r, x - r + 2 * r * a, y - r + 2 * r * a, color, { width: 2.6 });
    if (b > 0) seg(ctx, x + r, y - r, x + r - 2 * r * b, y - r + 2 * r * b, color, { width: 2.6 });
  }
  // A shaded rounded box standing for a subspace region.
  function region(ctx, x, y, w, h, color, fa = 0.16) {
    panel(ctx, x, y, w, h, { color, fill: color, fillAlpha: fa, width: 1.6, radius: 12 });
  }
  // A labelled dot of a chain diagram; label above (o.below puts it under the dot).
  function node(ctx, x, y, lab, color, o = {}) {
    dot(ctx, x, y, color, o.r ?? 6);
    if (lab) tx(ctx, lab, x, y + (o.below ? 19 : -17), { size: o.size ?? 15, color });
  }
  // An operator arrow between two chain nodes.
  function link(ctx, x1, y1, x2, y2, color, o = {}) {
    const d = Math.hypot(x2 - x1, y2 - y1) || 1, g = o.gap ?? 11;
    vec(ctx, x1 + (x2 - x1) / d * g, y1 + (y2 - y1) / d * g, x2 - (x2 - x1) / d * g, y2 - (y2 - y1) / d * g, color,
      { width: o.width ?? 2.2, head: 8, u: o.u ?? 1, dash: o.dash });
  }
  // Graph of f over [a, b] in plane G (clipped to its box).
  function curve(ctx, G, f, a, b, color, o = {}) {
    clipP(ctx, G, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.setLineDash(o.dash || []); ctx.beginPath();
      for (let i = 0; i <= 120; i++) { const x = a + (b - a) * i / 120, X = G.X(x), Y = G.Y(f(x)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.restore();
    });
  }
  // A filled bar from 0 to height h at abscissa x (half-width hw, data units) in plane G.
  function bar(ctx, G, x, h, hw, color, o = {}) {
    if (h <= 0) return;
    const x0 = G.X(x - hw), x1 = G.X(x + hw), y0 = G.Y(0), y1 = G.Y(h);
    ctx.save();
    if (!o.hollow) { ctx.globalAlpha *= o.fa ?? 0.55; ctx.fillStyle = color; ctx.fillRect(x0, y1, x1 - x0, y0 - y1); ctx.globalAlpha /= o.fa ?? 0.55; }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []);
    ctx.strokeRect(x0, y1, x1 - x0, y0 - y1);
    ctx.restore();
  }

  // ---------------------------------------------------------------- Scene 1: 8A.14-8A.17
  (function () {
    if (!document.getElementById('s-8a14-8a17-diag-commuting-and-neumann')) return;
    const s = new Scene('#s-8a14-8a17-diag-commuting-and-neumann');
    F.title(s, 'Exercises 8A.14-8A.17: nilpotent and diagonalizable, sums of nilpotents, and (I - T)^{-1}');
    // 8A.14 contrast: N = [[0, 1], [0, 0]] has Ne_2 = e_1, Ne_1 = 0, eigenvectors only on span(e_1)
    const PN = plane({ x: 36, y: 196, w: 120, h: 92, xr: [-0.4, 1.4], yr: [-0.3, 1.3], grid: false });
    // 8A.16(a): S e_2 = e_1, T e_1 = e_2
    const PB = plane({ x: 340, y: 82, w: 112, h: 122, xr: [-0.45, 1.45], yr: [-0.45, 1.45], grid: false });
    // 8A.16(b): lattice of monomials S^k T^j, m = 2, n = 3, m + n - 1 = 4
    const PL = plane({ x: 352, y: 246, w: 130, h: 130, xr: [-0.6, 4.6], yr: [-0.6, 4.6], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- 8A.14 and 8A.15
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 300, 422, { title: '8A.14-8A.15  nilpotent vs diagonalizable', color: K.bad });
        matrix(ctx, 42, 90, [['λ_{1}', '0', '0'], ['0', 'λ_{2}', '0'], ['0', '0', 'λ_{3}']],
          { cw: 34, ch: 24, size: 14, color: (r, c) => (r === c ? K.e : C.GREY_B), bg: (r, c) => (r === c ? K.e : null) });
        vec(ctx, 152, 126, 196, 126, K.hi, { width: 2.2, head: 9 });
        tx(ctx, 'λ_{k} = 0', 174, 110, { size: 13, color: K.e });
        matrix(ctx, 204, 90, [['0', '0', '0'], ['0', '0', '0'], ['0', '0', '0']],
          { cw: 34, ch: 24, size: 14, color: () => K.bad, bg: (r, c) => (r === c ? K.bad : null) });
        tx(ctx, 'eigenbasis: λ_{k} ∈ eig T = {0}', 93, 178, { size: 13, color: K.e });
        tx(ctx, 'M(T) = 0 ⇒ T = 0', 255, 178, { size: 13, color: K.bad });
        // the nonzero nilpotent N
        const N = (x, y) => [PN.X(x), PN.Y(y)];
        clipP(ctx, PN, () => seg(ctx, ...N(-0.4, 0), ...N(1.4, 0), K.bad, { width: 3 }));
        seg(ctx, ...N(0, -0.3), ...N(0, 1.3), C.GREY_C, { width: 1.2 });
        vec(ctx, ...N(0, 0), ...N(0, 1), K.v, { width: 3 });
        vec(ctx, ...N(0, 0), ...N(1, 0), K.w, { width: 3 });
        bow(ctx, ...N(0, 1), N(1, 0)[0] - 3, N(1, 0)[1] - 6, K.T, { bend: -16, width: 2 });
        dot(ctx, ...N(0, 0), K.bad, 5);
        tx(ctx, 'e_{2}', N(0, 1)[0] - 7, N(0, 1)[1] + 2, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'e_{1}', N(1, 0)[0] + 4, N(1, 0)[1] + 15, { size: 14, color: K.w });
        tx(ctx, 'N', N(0.62, 0.66)[0] + 6, N(0.62, 0.66)[1] - 4, { size: 14, color: K.T, align: 'left' });
        tx(ctx, 'N =', 196, 216, { size: 14, color: K.T, align: 'right' });
        matrix(ctx, 202, 198, [['0', '1'], ['0', '0']], { cw: 24, ch: 19, size: 13.5, color: () => K.T });
        tx(ctx, 'Ne_{2} = e_{1}', 206, 256, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, 'Ne_{1} = 0', 206, 276, { size: 13.5, color: K.bad, align: 'left' });
        tx(ctx, 'N ≠ 0: eigenvectors fill one line only', 172, 304, { size: 13, color: K.bad });
        // 8A.15
        seg(ctx, 34, 316, 310, 316, C.GREY_D, { width: 1 });
        fade(ctx, 0.5 + 0.5 * p.b, () => {
          tx(ctx, '8A.15  eigenbasis v_{1}, .., v_{4},  (T - 2I)^{2}v = 0', 172, 330, { size: 13, color: C.GREY_A });
          const X0 = 132, row = (y, lab, vals, col, tcol) => {
            tx(ctx, lab, X0 - 8, y + 12, { size: 13.5, color: tcol || col, align: 'right' });
            slots(ctx, X0, y, vals, { cw: 40, ch: 24, gap: 5, size: 13.5, color: col, textColor: tcol || C.WHITE });
          };
          row(342, 'λ_{j}', ['2', '2', '3', '5'], K.e, K.e);
          row(370, '(λ_{j} - 2)^{2}', ['0', '0', '1', '9'], K.s, K.s);
          row(398, 'c_{j}', ['c_{1}', 'c_{2}', 'c_{3}', 'c_{4}'], K.v);
          [2, 3].forEach(j => cross(ctx, X0 + j * 45 + 20, 410, 7, K.bad, p.b));
        });
        fade(ctx, p.b, () => {
          tx(ctx, '(λ_{j} - 2)^{2}c_{j} = 0  ⇒  c_{3} = c_{4} = 0', 172, 440, { size: 13.5, color: K.bad });
          tx(ctx, 'v ∈ span(v_{1}, v_{2}),  so  Tv = 2v', 172, 462, { size: 13.5, color: K.hi, bold: true });
        });
      });
      // ---- 8A.16
      fade(ctx, 0.55 + 0.45 * p.B, () => {
        panel(ctx, 330, 50, 300, 422, { title: '8A.16  sums and products of nilpotents', color: K.T });
        const P = (x, y) => [PB.X(x), PB.Y(y)];
        seg(ctx, ...P(-0.45, 0), ...P(1.45, 0), C.GREY_C, { width: 1.2 });
        seg(ctx, ...P(0, -0.45), ...P(0, 1.45), C.GREY_C, { width: 1.2 });
        fade(ctx, p.c, () => {
          seg(ctx, ...P(-0.4, -0.4), ...P(1.35, 1.35), K.hi, { width: 1.6, dash: [5, 4] });
          tx(ctx, 'S + T', P(-0.3, -0.36)[0] + 10, P(-0.3, -0.36)[1], { size: 13.5, color: K.hi, align: 'left' });
        });
        vec(ctx, ...P(0, 0), ...P(1, 0), K.v, { width: 3 });
        vec(ctx, ...P(0, 0), ...P(0, 1), K.v, { width: 3 });
        bow(ctx, P(0, 1)[0] + 6, P(0, 1)[1], P(1, 0)[0], P(1, 0)[1] - 7, K.T, { bend: -26, width: 2 });
        bow(ctx, P(1, 0)[0] - 7, P(1, 0)[1] + 2, P(0, 1)[0] + 2, P(0, 1)[1] + 7, K.T, { bend: -8, width: 2, dash: [5, 3] });
        tx(ctx, 'S', P(0.86, 0.86)[0] + 4, P(0.86, 0.86)[1], { size: 15, color: K.T, align: 'left' });
        tx(ctx, 'T', P(0.38, 0.38)[0] - 2, P(0.38, 0.38)[1] + 4, { size: 15, color: K.T, align: 'right' });
        tx(ctx, 'e_{1}', P(1, 0)[0], P(1, 0)[1] + 15, { size: 14, color: K.v });
        tx(ctx, 'e_{2}', P(0, 1)[0] - 8, P(0, 1)[1], { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'S =', 498, 104, { size: 14, color: K.T, align: 'right' });
        matrix(ctx, 502, 86, [['0', '1'], ['0', '0']], { cw: 22, ch: 18, size: 13.5, color: () => K.T });
        tx(ctx, 'T =', 576, 104, { size: 14, color: K.T, align: 'right' });
        matrix(ctx, 580, 86, [['0', '0'], ['1', '0']], { cw: 22, ch: 18, size: 13.5, color: () => K.T });
        tx(ctx, 'S^{2} = 0,  T^{2} = 0', 550, 140, { size: 13.5, color: K.s });
        fade(ctx, p.c, () => {
          tx(ctx, 'S + T =', 506, 178, { size: 13.5, color: K.hi, align: 'right' });
          matrix(ctx, 510, 160, [['0', '1'], ['1', '0']], { cw: 20, ch: 18, size: 13.5, color: () => K.hi });
          tx(ctx, 'ST =', 584, 178, { size: 13.5, color: K.bad, align: 'right' });
          matrix(ctx, 588, 160, [['1', '0'], ['0', '0']], { cw: 18, ch: 18, size: 13.5, color: () => K.bad });
          tx(ctx, '(S + T)^{2} = I,   (ST)^{k} = ST ≠ 0', 480, 214, { size: 13.5, color: K.bad });
        });
        seg(ctx, 342, 226, 618, 226, C.GREY_D, { width: 1 });
        // 8A.16(b): the lattice of S^k T^j
        fade(ctx, 0.45 + 0.55 * p.d, () => {
          tx(ctx, '8A.16(b)  ST = TS,  S^{2} = 0,  T^{3} = 0', 480, 240, { size: 13.5, color: C.GREY_A });
          const Q = (x, y) => [PL.X(x), PL.Y(y)];
          ctx.save(); ctx.globalAlpha *= 0.2; ctx.fillStyle = K.s;
          ctx.fillRect(PL.X(-0.4), PL.Y(2.4), PL.X(1.4) - PL.X(-0.4), PL.Y(-0.4) - PL.Y(2.4)); ctx.restore();
          ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 1.6;
          ctx.strokeRect(PL.X(-0.4), PL.Y(2.4), PL.X(1.4) - PL.X(-0.4), PL.Y(-0.4) - PL.Y(2.4)); ctx.restore();
          seg(ctx, ...Q(1.5, -0.6), ...Q(1.5, 4.6), K.bad, { width: 1.5, dash: [5, 4] });
          seg(ctx, ...Q(-0.6, 2.5), ...Q(4.6, 2.5), K.bad, { width: 1.5, dash: [5, 4] });
          seg(ctx, ...Q(-0.6, -0.6), ...Q(4.6, -0.6), C.GREY_C, { width: 1.2 });
          seg(ctx, ...Q(-0.6, -0.6), ...Q(-0.6, 4.6), C.GREY_C, { width: 1.2 });
          for (let i = 0; i <= 4; i++) {
            tx(ctx, String(i), PL.X(i), PL.Y(-0.6) + 11, { size: 13, font: 'sans', color: C.GREY_C });
            tx(ctx, String(i), PL.X(-0.6) - 8, PL.Y(i), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
            for (let j = 0; j <= 4; j++) dot(ctx, ...Q(i, j), C.GREY_C, 2.2);
          }
          tx(ctx, 'k', PL.X(4.6) + 8, PL.Y(-0.6), { size: 14, color: C.GREY_B, align: 'left' });
          tx(ctx, 'j', PL.X(-0.6), PL.Y(4.6) - 10, { size: 14, color: C.GREY_B });
          fade(ctx, p.d, () => {
            seg(ctx, ...Q(-0.3, 4.3), ...Q(4.3, -0.3), K.hi, { width: 1.8 });
            for (let k = 0; k <= 4; k++) dot(ctx, ...Q(k, 4 - k), K.bad, 5);
          });
          tx(ctx, 'term S^{k}T^{j}', 556, 262, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'k ≥ 2:  S^{k} = 0', 556, 284, { size: 13, color: K.bad });
          tx(ctx, 'j ≥ 3:  T^{j} = 0', 556, 304, { size: 13, color: K.bad });
          tx(ctx, 'box: k ≤ 1, j ≤ 2', 556, 324, { size: 13, color: K.s });
          fade(ctx, p.d, () => {
            tx(ctx, 'line k + j = 4', 556, 346, { size: 13, color: K.hi });
            tx(ctx, '(S + T)^{4} = Σ_{k} C(4, k) S^{k}T^{4-k}', 480, 404, { size: 13.5, color: C.GREY_A });
            tx(ctx, 'C(4, k) = 1, 4, 6, 4, 1: every term is 0', 480, 424, { size: 13.5, color: K.bad });
            tx(ctx, 'in the box k + j ≤ 1 + 2 = 3 < 4', 480, 444, { size: 13.5, color: K.s });
            tx(ctx, '(ST)^{2} = S^{2}T^{2} = 0', 480, 464, { size: 13.5, color: K.s, bold: true });
          });
        });
      });
      // ---- 8A.17
      fade(ctx, 0.55 + 0.45 * p.C, () => {
        panel(ctx, 638, 50, 300, 422, { title: '8A.17  (I - T)^{-1} for nilpotent T', color: K.s });
        tx(ctx, '1/(1 - x) = 1 + x + x^{2} + x^{3} + ..', 788, 88, { size: 14, color: K.p });
        slots(ctx, 650, 102, ['I', 'T', 'T^{2}', 'T^{3}', 'T^{4}', '..'], { cw: 42, ch: 28, gap: 5, size: 14,
          color: i => (i < 3 ? K.s : K.bad), textColor: i => (i < 3 ? C.WHITE : K.bad) });
        [3, 4].forEach(i => cross(ctx, 650 + i * 47 + 21, 116, 10, K.bad, p.e));
        tx(ctx, 'T =', 676, 176, { size: 14, color: K.T, align: 'right' });
        matrix(ctx, 680, 152, [['0', '1', '0'], ['0', '0', '1'], ['0', '0', '0']], { cw: 20, ch: 16, size: 13, color: () => K.T });
        tx(ctx, 'T^{2} =', 790, 176, { size: 14, color: K.T, align: 'right' });
        matrix(ctx, 794, 152, [['0', '0', '1'], ['0', '0', '0'], ['0', '0', '0']], { cw: 20, ch: 16, size: 13, color: () => K.T });
        tx(ctx, 'T^{3} = 0', 866, 176, { size: 14, color: K.bad, align: 'left' });
        tx(ctx, 'I - T', 691, 220, { size: 13.5, color: K.T });
        tx(ctx, 'I + T + T^{2}', 785, 220, { size: 13.5, color: K.s });
        tx(ctx, 'I', 885, 220, { size: 13.5, color: C.WHITE });
        matrix(ctx, 658, 232, [['1', '-1', '0'], ['0', '1', '-1'], ['0', '0', '1']], { cw: 22, ch: 18, size: 13, color: () => K.T });
        tx(ctx, '·', 738, 259, { size: 18 });
        matrix(ctx, 752, 232, [['1', '1', '1'], ['0', '1', '1'], ['0', '0', '1']], { cw: 22, ch: 18, size: 13, color: () => K.s });
        tx(ctx, '=', 836, 259, { size: 17 });
        fade(ctx, 0.35 + 0.65 * p.e, () => matrix(ctx, 852, 232, [['1', '0', '0'], ['0', '1', '0'], ['0', '0', '1']], { cw: 22, ch: 18, size: 13 }));
        seg(ctx, 650, 298, 926, 298, C.GREY_D, { width: 1 });
        tx(ctx, '(I - T)(I + T + T^{2}), term by term:', 788, 312, { size: 13.5, color: C.GREY_A });
        const X0 = 708, row = (y, lab, vals, col) => {
          tx(ctx, lab, X0 - 8, y + 14, { size: 13.5, color: col, align: 'right' });
          slots(ctx, X0, y, vals, { cw: 52, ch: 28, gap: 4, size: 14, color: i => (vals[i] ? col : C.GREY_D) });
        };
        row(326, 'I ·', ['I', 'T', 'T^{2}', ''], K.s);
        row(360, '-T ·', ['', '-T', '-T^{2}', '-T^{3}'], K.T);
        fade(ctx, p.e, () => {
          [1, 2].forEach(i => seg(ctx, X0 + i * 56 + 6, 330, X0 + i * 56 + 46, 384, K.hi, { width: 2 }));
          row(398, 'sum', ['I', '0', '0', '-T^{3}'], K.s);
          tx(ctx, '= 0', X0 + 3 * 56 + 26, 438, { size: 13.5, color: K.bad });
          tx(ctx, '(I - T)^{-1} = I + T + T^{2}', 772, 446, { size: 14, color: K.s, bold: true });
          tx(ctx, 'in general I + T + .. + T^{m-1}', 788, 466, { size: 13.5, color: K.s });
        });
      });
    }, { a: 1, b: 0, B: 0, c: 0, d: 0, C: 0, e: 0 });
    const n = F.note(s, 'Hence M(T) = 0 ⇒ T = 0 (alternatively by 5.62 + 8.18b, min poly z^{m} has distinct zeros only if m = 1).');
    s.step('8A.14 Suppose T is nilpotent and diagonalizable: in an eigenbasis, the diagonal entries are eigenvalues of T, so they are all 0 (8.17).', t => {
      F.say(t, n, 'Hence M(T) = 0 ⇒ T = 0 (alternatively by 5.62 + 8.18b, min poly z^{m} has distinct zeros only if m = 1).');
    });
    s.step('8A.15 (F = C) (⇒) Eigbasis v<sub>1</sub>, …, v<sub>n</sub>: if (T-λ I)<sup>k</sup> v = 0, write v = sum c<sub>j</sub> v<sub>j</sub> (Tv<sub>j</sub> = λ<sub>j</sub> v<sub>j</sub>); then (λ<sub>j</sub> − λ)<sup>k</sup> c<sub>j</sub> = 0 for each j, so c<sub>j</sub> = 0 unless λ<sub>j</sub> = λ, and Tv = λ v.', t => {
      t.to(L, { b: 1 }, { dur: 1.2 });
      F.say(t, n, '(⇐) By 8.9, V has a basis of generalized eigenvectors; by hypothesis these are eigenvectors, so T is diagonalizable.');
    });
    s.step('8A.16(a) Take S = [[0, 1], [0, 0]] and T = [[0, 0], [1, 0]] on F<sup>2</sup>: S<sup>2</sup> = 0 and T<sup>2</sup> = 0, so both are nilpotent.', t => {
      t.to(L, { a: 0, B: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { c: 1 }, { dur: 1 });
      F.say(t, n, 'Yet S + T = [[0, 1], [1, 0]] satisfies (S + T)^{2} = I (not nilpotent) and ST = [[1, 0], [0, 0]] has (ST)^{k} = ST ≠ 0.');
    });
    s.step('8A.16(b) When ST = TS with S<sup>m</sup> = 0 and T<sup>n</sup> = 0: (ST)<sup>m</sup> = S<sup>m</sup> T<sup>m</sup> = 0, and in the binomial expansion of (S + T)<sup>m+n−1</sup>:', t => {
      t.to(L, { d: 1 }, { dur: 1.2 });
      F.say(t, n, 'Every term C(m+n-1, k) S^{k} T^{m+n−1−k} has either k ≥ m (S^{k} = 0) or m+n-1-k ≥ n (T^{m+n−1−k} = 0).');
    });
    s.step('8A.17 Geometric-series motivation 1/(1 − x) = 1 + x + x<sup>2</sup> + … truncated at T<sup>m</sup> = 0:', t => {
      t.to(L, { B: 0, C: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { e: 1 }, { dur: 1.3 });
      F.say(t, n, '(I − T)(I + T + ⋯ + T^{m−1}) = I − T^{m} = I = (I + T + ⋯ + T^{m−1})(I − T).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 8A.18-8A.20
  (function () {
    if (!document.getElementById('s-8a18-8a20-rank-bound-nminus1-and-normal')) return;
    const s = new Scene('#s-8a18-8a20-rank-bound-nminus1-and-normal');
    F.title(s, 'Exercises 8A.18-8A.20: T^{1 + dim range T} = 0, the split at power n - 1, and normal nilpotent T = 0');
    // 8A.18: T on F^4 with Te_3 = e_2, Te_2 = e_1, Te_1 = 0, Te_4 = 0: range T = span(e_1, e_2), r = 2, T^3 = 0, T^2 ≠ 0
    const XC = [62, 132, 202, 272], YC = 152, YD = 214;
    // 8A.19: T = J_3(0) ⊕ (2) on F^4: d_k = dim null T^k = 0, 1, 2, 3, 3
    const PS = plane({ x: 356, y: 104, w: 170, h: 160, xr: [-0.6, 4.6], yr: [0, 4.5], equal: false, grid: false });
    const dk = [0, 1, 2, 3, 3];
    const L = F.layer(s, (ctx, p) => {
      // ---- 8A.18
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 300, 422, { title: '8A.18  T^{1 + dim range T} = 0', color: K.v });
        tx(ctx, 'T on F^{4}:  Te_{3} = e_{2},  Te_{2} = e_{1},', 172, 86, { size: 13.5, color: K.T });
        tx(ctx, 'Te_{1} = 0,  Te_{4} = 0', 172, 105, { size: 13.5, color: K.T });
        region(ctx, 106, 128, 122, 58, K.U, 0.18);
        tx(ctx, 'U = range T', 160, 198, { size: 13.5, color: K.U });
        link(ctx, XC[0], YC, XC[1], YC, K.T); link(ctx, XC[1], YC, XC[2], YC, K.T); link(ctx, XC[2], YC, XC[3], YC, K.T);
        link(ctx, XC[2], YD, XC[3], YD, K.T);
        node(ctx, XC[0], YC, 'e_{3}', K.v, { below: true });
        node(ctx, XC[1], YC, 'e_{2}', K.v, { below: true });
        node(ctx, XC[2], YC, 'e_{1}', K.v, { below: true });
        node(ctx, XC[3], YC, '0', K.bad, { below: true });
        node(ctx, XC[2], YD, 'e_{4}', K.v, { below: true });
        node(ctx, XC[3], YD, '0', K.bad, { below: true });
        // the travelling vector v -> Tv -> T^2 v -> T^3 v = 0
        if (p.run > 0.001) {
          const i = Math.min(2, Math.floor(p.run)), f = p.run - i;
          const x = lerp(XC[i], XC[i + 1], Math.min(1, f)), labs = ['v', 'Tv', 'T^{2}v', 'T^{3}v = 0'];
          dot(ctx, x, YC, K.hi, 8, { hollow: true });
          tx(ctx, labs[Math.min(3, Math.round(p.run))], x, YC - 22, { size: 14, color: K.hi });
        }
        tx(ctx, 'M(T)', 82, 248, { size: 13.5, color: K.T });
        matrix(ctx, 36, 258, [['0', '1', '0', '0'], ['0', '0', '1', '0'], ['0', '0', '0', '0'], ['0', '0', '0', '0']],
          { cw: 23, ch: 19, size: 13, color: () => K.T, bg: (r, c) => (r < 2 && c === r + 1 ? K.U : null) });
        tx(ctx, 'r = dim range T = 2', 148, 266, { size: 13.5, color: K.s, align: 'left' });
        tx(ctx, 'T|_{U}: e_{2} → e_{1} → 0', 148, 290, { size: 13.5, color: K.U, align: 'left' });
        tx(ctx, '(T|_{U})^{2} = 0  (8.16 on U)', 148, 314, { size: 13.5, color: K.U, align: 'left' });
        seg(ctx, 34, 344, 310, 344, C.GREY_D, { width: 1 });
        tx(ctx, 'r = 0:  range T = {0},  so  T^{1} = T = 0', 172, 362, { size: 13.5, color: C.GREY_A });
        fade(ctx, p.q, () => {
          tx(ctx, 'r ≥ 1:  for v ∈ V,  Tv ∈ U', 172, 390, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'T^{1+r}v = (T|_{U})^{r}(Tv) = 0', 172, 412, { size: 13.5, color: K.U });
          tx(ctx, 'T^{3} = 0, sharper than 8.16 (T^{4} = 0)', 172, 436, { size: 13.5, color: K.s, bold: true });
          tx(ctx, 'and sharp here: T^{2}e_{3} = e_{1} ≠ 0', 172, 458, { size: 13.5, color: K.hi });
        });
      });
      // ---- 8A.19
      fade(ctx, 0.55 + 0.45 * p.B, () => {
        panel(ctx, 330, 50, 300, 422, { title: '8A.19  not nilpotent: split at n - 1', color: K.U });
        tx(ctx, 'T = J_{3}(0) ⊕ (2) on F^{4},  n = 4', 480, 86, { size: 13.5, color: K.T });
        const G = (x, y) => [PS.X(x), PS.Y(y)];
        seg(ctx, ...G(-0.6, 0), ...G(4.6, 0), C.GREY_C, { width: 1.3 });
        seg(ctx, ...G(-0.6, 0), ...G(-0.6, 4.5), C.GREY_C, { width: 1.3 });
        seg(ctx, ...G(-0.6, 4), ...G(4.6, 4), K.s, { width: 1.5, dash: [5, 4] });
        tx(ctx, 'dim V = 4', PS.X(4.6), PS.Y(4) - 11, { size: 13, color: K.s, align: 'right' });
        for (let k = 0; k <= 4; k++) {
          bar(ctx, PS, k, dk[k], 0.26, K.U);
          tx(ctx, String(k), PS.X(k), PS.Y(0) + 12, { size: 13, font: 'sans', color: C.GREY_C });
          tx(ctx, String(k), PS.X(-0.6) - 7, PS.Y(k), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
        }
        tx(ctx, 'k', PS.X(4.6) + 8, PS.Y(0), { size: 14, color: C.GREY_B, align: 'left' });
        tx(ctx, 'd_{k}', PS.X(-0.6) + 6, PS.Y(4.5) - 4, { size: 14, color: K.U, align: 'left' });
        fade(ctx, p.s3 * (1 - 0.55 * p.s4), () => {
          for (let k = 1; k <= 4; k++) bar(ctx, PS, k, k, 0.34, K.bad, { hollow: true, dash: [4, 3], width: 1.8 });
        });
        fade(ctx, p.s4, () => {
          ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2.4;
          ctx.strokeRect(PS.X(2.6), PS.Y(3) - 8, PS.X(4.4) - PS.X(2.6), PS.Y(0) - PS.Y(3) + 8); ctx.restore();
          tx(ctx, 'd_{3} = d_{4}', PS.X(3.5), PS.Y(3) - 18, { size: 13.5, color: K.hi });
        });
        matrix(ctx, 538, 108, [['0', '1', '0', '0'], ['0', '0', '1', '0'], ['0', '0', '0', '0'], ['0', '0', '0', '2']],
          { cw: 20, ch: 19, size: 13, color: (r, c) => (r === 3 && c === 3 ? K.e : K.T) });
        tx(ctx, 'T^{k}e_{4} = 2^{k}e_{4} ≠ 0', 578, 206, { size: 13, color: K.e });
        tx(ctx, 'not nilpotent', 578, 226, { size: 13, color: K.bad });
        tx(ctx, 'd_{k} = dim null T^{k} = 0, 1, 2, 3, 3', 480, 290, { size: 13.5, color: K.U });
        fade(ctx, p.s3, () => {
          tx(ctx, 'if null T^{3} ≠ null T^{4}: all 4 steps strict,', 480, 314, { size: 13, color: K.bad });
          tx(ctx, 'd_{4} ≥ 4 = n  ⇒  T^{4} = 0,  impossible', 480, 334, { size: 13, color: K.bad });
        });
        fade(ctx, p.s4, () => {
          tx(ctx, 'null T^{3} = null T^{4},  range T^{3} = range T^{4}', 480, 360, { size: 13, color: K.hi });
          slots(ctx, 384, 376, ['e_{1}', 'e_{2}', 'e_{3}'], { cw: 44, ch: 28, gap: 5, size: 14, color: K.U, fill: K.U });
          slots(ctx, 546, 376, ['e_{4}'], { cw: 44, ch: 28, size: 14, color: K.w, fill: K.w });
          tx(ctx, '⊕', 535, 390, { size: 16, color: C.GREY_A });
          tx(ctx, 'null T^{3}', 455, 420, { size: 13.5, color: K.U });
          tx(ctx, 'range T^{3}', 568, 420, { size: 13.5, color: K.w });
          tx(ctx, 'V = null T^{3} ⊕ range T^{3}:  3 + 1 = 4', 480, 452, { size: 13.5, color: K.s, bold: true });
        });
      });
      // ---- 8A.20
      fade(ctx, 0.55 + 0.45 * p.C, () => {
        panel(ctx, 638, 50, 300, 422, { title: '8A.20  normal and nilpotent ⇒ T = 0', color: K.s });
        const cx = 788, cy = 168, f = p.f;
        const rings = [[132, 74, 'V = null T^{m}', C.GREY_A], [lerp(92, 132, f), lerp(52, 74, f), 'null T^{2}', K.bad], [lerp(50, 132, f), lerp(28, 74, f), 'null T', K.bad]];
        rings.forEach(([rx, ry, lab, col], i) => {
          F.blob(ctx, cx, cy, rx, ry, col, { fillAlpha: i ? 0.12 : 0.05, width: i ? 2 : 1.6, dash: i === 1 ? [6, 4] : [] });
          fade(ctx, i ? 1 - f : 1, () => tx(ctx, lab, cx, i === 2 ? cy : cy - ry + 13, { size: 13.5, color: col }));
        });
        tx(ctx, '..', cx + 112, cy - 4, { size: 15, color: C.GREY_B });
        fade(ctx, f, () => {
          tx(ctx, 'null T = null T^{2} = .. = V', cx, cy + 8, { size: 14, color: K.bad, bold: true });
        });
        tx(ctx, 'normal: ||Tu|| = ||T^{*}u||, so null T = null T^{*}', 788, 264, { size: 13, color: C.GREY_A });
        tx(ctx, 'u ∈ null T^{2}  ⇒  Tu ∈ null T = null T^{*}', 788, 286, { size: 13, color: C.GREY_A });
        tx(ctx, '||Tu||^{2} = ⟨T^{*}Tu, u⟩ = 0  ⇒  null T^{2} = null T', 788, 308, { size: 13, color: K.bad });
        fade(ctx, p.f, () => {
          tx(ctx, 'by 8.2, null T^{k} = null T for every k', 788, 332, { size: 13, color: K.bad });
          tx(ctx, 'V = null T^{m} = null T  ⇒  T = 0', 788, 356, { size: 14, color: K.s, bold: true });
        });
        seg(ctx, 650, 374, 926, 374, C.GREY_D, { width: 1 });
        tx(ctx, 'normality matters: N = [[0, 1], [0, 0]]', 788, 390, { size: 13, color: C.GREY_B });
        tx(ctx, 'NN^{*} =', 712, 422, { size: 13.5, color: K.T, align: 'right' });
        matrix(ctx, 716, 404, [['1', '0'], ['0', '0']], { cw: 22, ch: 18, size: 13, color: () => K.T });
        tx(ctx, '≠', 784, 422, { size: 15, color: K.bad });
        tx(ctx, 'N^{*}N =', 852, 422, { size: 13.5, color: K.T, align: 'right' });
        matrix(ctx, 856, 404, [['0', '0'], ['0', '1']], { cw: 22, ch: 18, size: 13, color: () => K.T });
        tx(ctx, 'null N = span(e_{1}) ≠ F^{2} = null N^{2}', 788, 458, { size: 13, color: K.bad });
      });
    }, { a: 1, run: 0, q: 0, B: 0, s3: 0, s4: 0, C: 0, f: 0 });
    const n = F.note(s, 'If r = 0, then T = 0 so T^{1+0} = T^{1} = 0 holds immediately.');
    s.step('8A.18 Let U = range T (T-invariant subspace of dimension r = dim range T):', t => {
      F.say(t, n, 'If r = 0, then T = 0 so T^{1+0} = T^{1} = 0 holds immediately.');
    });
    s.step('8A.18 If r ≥ 1, T|<sub>U</sub> in L(U) is nilpotent on r-dimensional U, so Theorem 8.16 applied to T|<sub>U</sub> gives (T|<sub>U</sub>)<sup>r</sup> = 0.', t => {
      t.to(L, { q: 1 }, { dur: 0.8 });
      t.to(L, { run: 3 }, { dur: 2 });
      F.say(t, n, 'For every v ∈ V, Tv lies in U = range T, hence T^{1+r} v = (T|_{U})^{r} (Tv) = 0, so T^{1+r} = 0.');
    });
    s.step('8A.19 Let n = dim V and suppose T is not nilpotent (so T<sup>n</sup> ≠ 0, i.e., dim null T<sup>n</sup> ≤ n − 1).', t => {
      t.to(L, { a: 0, B: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { s3: 1 }, { dur: 1 });
      F.say(t, n, 'If null T^{n−1} ≠ null T^{n}, then by 8.2 all n steps {0} ≠ null T^{1} ≠ … ≠ null T^{n} are strict: dim null T^{n} ≥ n.');
    });
    s.step('8A.19 Therefore null T<sup>n−1</sup> = null T<sup>n</sup> (and by 8A.9, range T<sup>n−1</sup> = range T<sup>n</sup>):', t => {
      t.to(L, { s4: 1 }, { dur: 1.2 });
      F.say(t, n, 'Substituting into Theorem 8.4 (V = null T^{n} ⊕ range T^{n}) gives V = null T^{n−1} ⊕ range T^{n−1}.');
    });
    s.step('8A.20 Suppose V is an inner product space and T ∈ L(V) is both normal and nilpotent (T<sup>m</sup> = 0 for some m ≥ 1).', t => {
      t.to(L, { B: 0, C: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { f: 1 }, { dur: 1.4 });
      F.say(t, n, 'By Exercise 7A.27, normality gives null T^{k} = null T for all k ≥ 1 ⇒ V = null T^{m} = null T, so T = 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 8A.21-8A.23
  (function () {
    if (!document.getElementById('s-8a21-8a23-maximal-chain-and-real-trap')) return;
    const s = new Scene('#s-8a21-8a23-maximal-chain-and-real-trap');
    F.title(s, 'Exercises 8A.21-8A.23: a strict null chain forces dim null T^{k} = k, and a real trap for 8.17(b)');
    // 8A.21-8A.22: n = 5, shift Te_1 = 0, Te_k = e_{k-1}: d_k = k, r_k = 5 - k
    const PG = plane({ x: 56, y: 100, w: 262, h: 214, xr: [-0.7, 5.7], yr: [0, 5.7], equal: false, grid: false });
    // 8A.23: T(x, y, z) = (0, -z, y) on R^3
    const P3 = proj3(738, 236, 84);
    const L = F.layer(s, (ctx, p) => {
      // ---- 8A.21-8A.22
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 452, 422, { title: '8A.21-8A.22  n = 5 and null T^{4} ≠ null T^{5}', color: K.U });
        const G = (x, y) => [PG.X(x), PG.Y(y)];
        seg(ctx, ...G(-0.7, 0), ...G(5.7, 0), C.GREY_C, { width: 1.3 });
        seg(ctx, ...G(-0.7, 0), ...G(-0.7, 5.7), C.GREY_C, { width: 1.3 });
        seg(ctx, ...G(-0.7, 5), ...G(5.7, 5), K.s, { width: 1.5, dash: [5, 4] });
        tx(ctx, 'n = 5', PG.X(-0.7) + 6, PG.Y(5) - 11, { size: 13, color: K.s, align: 'left' });
        const sh = 0.16 * p.r;
        for (let k = 0; k <= 5; k++) {
          bar(ctx, PG, k - sh, k, 0.15, K.U);
          fade(ctx, p.r, () => bar(ctx, PG, k + 0.16, 5 - k, 0.15, K.w));
          tx(ctx, String(k), PG.X(k), PG.Y(0) + 12, { size: 13, font: 'sans', color: C.GREY_C });
          if (k > 0) tx(ctx, String(k), PG.X(-0.7) - 7, PG.Y(k), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
        }
        tx(ctx, 'k', PG.X(5.7) + 8, PG.Y(0), { size: 14, color: C.GREY_B, align: 'left' });
        // risers: each strict step adds at least 1
        for (let k = 0; k < 5; k++) {
          const x = PG.X(k + 0.5);
          vec(ctx, x, PG.Y(k) - 1, x, PG.Y(k + 1) + 1, K.hi, { width: 1.8, head: 7 });
          seg(ctx, PG.X(k - sh), PG.Y(k), x, PG.Y(k), K.hi, { width: 1, dash: [2, 3] });
        }
        fade(ctx, p.sq, () => {
          seg(ctx, ...G(-0.2, -0.2), ...G(5.35, 5.35), K.hi, { width: 2, dash: [7, 4] });
          tx(ctx, 'd_{k} = k', PG.X(5.05) - 8, PG.Y(5.45), { size: 14, color: K.hi, align: 'right' });
        });
        fade(ctx, p.r, () => {
          ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2.2;
          ctx.strokeRect(PG.X(3.55), PG.Y(5) - 6, PG.X(5.45) - PG.X(3.55), PG.Y(0) - PG.Y(5) + 6); ctx.restore();
        });
        tx(ctx, 'd_{k} = dim null T^{k}', 396, 122, { size: 13.5, color: K.U });
        tx(ctx, '↑: a strict step, ≥ 1', 396, 144, { size: 13.5, color: K.hi });
        tx(ctx, 'd_{0} = 0,  d_{5} ≤ 5', 396, 166, { size: 13.5, color: K.s });
        fade(ctx, p.sq, () => {
          tx(ctx, '5 steps, total ≤ 5', 396, 196, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'so every step is 1', 396, 218, { size: 13.5, color: K.hi, bold: true });
          tx(ctx, 'd_{5} = 5  ⇒  T^{5} = 0', 396, 240, { size: 13.5, color: K.s });
        });
        fade(ctx, p.r, () => {
          tx(ctx, 'r_{k} = dim range T^{k}', 396, 272, { size: 13.5, color: K.w });
          tx(ctx, 'r_{k} = 5 - d_{k}', 396, 294, { size: 13.5, color: K.w });
        });
        // the shift chain e_5 -> e_4 -> .. -> e_1 -> 0
        const xs = [60, 114, 168, 222, 276, 330], y = 350;
        for (let i = 0; i < 5; i++) link(ctx, xs[i], y, xs[i + 1], y, K.T, { width: 2 });
        ['e_{5}', 'e_{4}', 'e_{3}', 'e_{2}', 'e_{1}'].forEach((l, i) => node(ctx, xs[i], y, l, K.v, { size: 14, below: true }));
        node(ctx, xs[5], y, '0', K.bad, { size: 14, below: true });
        tx(ctx, 'shift on C^{5}', 350, y, { size: 13.5, color: K.T, align: 'left' });
        tx(ctx, 'null T^{k} = span(e_{1}, .., e_{k}),  d_{k} = k', 248, 396, { size: 13.5, color: K.U });
        fade(ctx, p.r, () => {
          tx(ctx, 'range T^{4} ≠ range T^{5}:  r_{4} = 1 ≠ 0 = r_{5}', 248, 420, { size: 13.5, color: K.w });
          tx(ctx, '⇔  d_{4} ≠ d_{5}  (8A.9, rank-nullity)', 248, 442, { size: 13.5, color: C.GREY_A });
          tx(ctx, '8A.21 with n = 5:  T is nilpotent', 248, 464, { size: 13.5, color: K.s, bold: true });
        });
      });
      // ---- 8A.23
      fade(ctx, 0.55 + 0.45 * p.B, () => {
        panel(ctx, 486, 50, 452, 422, { title: '8A.23  T(x, y, z) = (0, -z, y) on R^{3}', color: K.bad });
        const c = 1.3;
        poly(ctx, [P3(0, c, c), P3(0, -c, c), P3(0, -c, -c), P3(0, c, -c)], K.U, { fa: 0.1, width: 1.2 });
        seg(ctx, ...P3(0, -1.6, 0), ...P3(0, 1.6, 0), C.GREY_C, { width: 1.2 });
        seg(ctx, ...P3(0, 0, -1.6), ...P3(0, 0, 1.6), C.GREY_C, { width: 1.2 });
        seg(ctx, ...P3(-1.6, 0, 0), ...P3(1.9, 0, 0), K.bad, { width: 3 });
        tx(ctx, 'x-axis: T = 0', P3(1.9, 0, 0)[0] - 10, P3(1.9, 0, 0)[1] + 4, { size: 13.5, color: K.bad, align: 'right' });
        tx(ctx, 'y', P3(0, 1.6, 0)[0] + 8, P3(0, 1.6, 0)[1], { size: 14, color: C.GREY_B, align: 'left' });
        tx(ctx, 'z', P3(0, 0, 1.6)[0], P3(0, 0, 1.6)[1] - 10, { size: 14, color: C.GREY_B });
        tx(ctx, 'yz-plane: rotation by 90°', 926, P3(0, c, -c)[1] + 14, { size: 13.5, color: K.U, align: 'right' });
        // unit circle in the yz-plane
        ctx.save(); ctx.strokeStyle = K.U; ctx.lineWidth = 1.4; ctx.setLineDash([4, 4]); ctx.beginPath();
        for (let i = 0; i <= 96; i++) { const th = 2 * PI * i / 96, q = P3(0, Math.cos(th), Math.sin(th)); i ? ctx.lineTo(...q) : ctx.moveTo(...q); }
        ctx.stroke(); ctx.restore();
        const O = P3(0, 0, 0), pts = [[0, 1, 0], [0, 0, 1], [0, -1, 0], [0, 0, -1]];
        const labs = ['(0, 1, 0)', '(0, 0, 1)', '(0, -1, 0)', '(0, 0, -1)'];
        const off = [[-4, 18, 'left'], [10, -8, 'left'], [-8, 16, 'right'], [10, 12, 'left']];
        pts.forEach((q, i) => {
          const P = P3(...q);
          dot(ctx, ...P, K.v, 4.5);
          tx(ctx, labs[i], P[0] + off[i][0], P[1] + off[i][1], { size: 13.5, color: K.v, align: off[i][2] });
        });
        // the orbit T^m (0, 1, 0): angle m * 90 degrees
        const th = p.cyc * PI / 2;
        if (p.cyc > 0.01) {
          ctx.save(); ctx.strokeStyle = K.T; ctx.lineWidth = 3; ctx.beginPath();
          for (let i = 0; i <= 80; i++) { const a = th * i / 80, q = P3(0, 0.82 * Math.cos(a), 0.82 * Math.sin(a)); i ? ctx.lineTo(...q) : ctx.moveTo(...q); }
          ctx.stroke(); ctx.restore();
        }
        vec(ctx, ...O, ...P3(0, Math.cos(th), Math.sin(th)), K.v, { width: 3.2 });
        vec(ctx, ...O, ...P3(1, 0, 0), K.v, { width: 2.6 });
        tx(ctx, 'e_{1}', P3(1, 0, 0)[0] + 10, P3(1, 0, 0)[1] + 8, { size: 14, color: K.v, align: 'left' });
        dot(ctx, ...O, K.bad, 4);
        fade(ctx, p.cyc > 0.01 ? 1 : 0, () => {
          const m = Math.min(4, Math.round(p.cyc));
          tx(ctx, 'blue: T^{' + m + '}(0, 1, 0)', 498, 98, { size: 14, color: K.v, align: 'left' });
        });
        fade(ctx, clamp(p.cyc - 3), () => tx(ctx, 'over C: eig T = {0, i, -i}', 498, 362, { size: 13.5, color: K.e, align: 'left' }));
        tx(ctx, 'M(T)', 528, 382, { size: 13.5, color: K.T });
        matrix(ctx, 500, 392, [['0', '0', '0'], ['0', '0', '-1'], ['0', '1', '0']], { cw: 20, ch: 18, size: 13, color: () => K.T });
        fade(ctx, 0.4 + 0.6 * p.ev, () => {
          tx(ctx, 'Tv = λv:  -z = λy,  y = λz', 584, 398, { size: 13.5, color: C.GREY_A, align: 'left' });
          tx(ctx, '(λ^{2} + 1)z = 0  ⇒  z = y = 0 over R', 584, 420, { size: 13.5, color: C.GREY_A, align: 'left' });
          tx(ctx, 'then λx = 0 with x ≠ 0:  eig T = {0}', 584, 442, { size: 13.5, color: K.e, align: 'left' });
        });
        fade(ctx, clamp(p.cyc / 4), () => tx(ctx, 'T^{4} = I on the yz-plane:  T^{m} ≠ 0, not nilpotent', 712, 464, { size: 13.5, color: K.bad, bold: true }));
      });
    }, { a: 1, sq: 0, r: 0, B: 0, ev: 0, cyc: 0 });
    const n = F.note(s, 'Let d_{k} = dim null T^{k}: 0 = d_{0} < d_{1} < d_{2} < ⋯ < d_{n} ≤ n.');
    s.step('8A.21 Let n = dim V; if null T<sup>n−1</sup> ≠ null T<sup>n</sup>, then by 8.2 every step in {0} = null T<sup>0</sup> ≠ null T<sup>1</sup> ≠ … ≠ null T<sup>n</sup> is a strict inclusion.', t => {
      F.say(t, n, 'Let d_{k} = dim null T^{k}: 0 = d_{0} < d_{1} < d_{2} < ⋯ < d_{n} ≤ n.');
    });
    s.step('8A.21 The only sequence of n + 1 strictly increasing integers in {0, 1, …, n} is d<sub>k</sub> = k.', t => {
      t.to(L, { sq: 1 }, { dur: 1.2 });
      F.say(t, n, 'Hence dim null T^{k} = k for 0 ≤ k ≤ n, and in particular dim null T^{n} = n, so T^{n} = 0.');
    });
    s.step('8A.22 On C<sup>5</sup> (dim V = 5), assume range T<sup>4</sup> ≠ range T<sup>5</sup>:', t => {
      t.to(L, { r: 1 }, { dur: 1.2 });
      F.say(t, n, 'By Exercise 8A.9 (contrapositive), null T^{4} ≠ null T^{5}; applying Exercise 8A.21 with n = 5, T is nilpotent.');
    });
    s.step('8A.23 Define T ∈ L(R<sup>3</sup>) by T(x, y, z) = (0, −z, y) (0 on the x-axis ⊕ a 90-degree rotation on the yz-plane).', t => {
      t.to(L, { a: 0, B: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { ev: 1 }, { dur: 0.9 });
      F.say(t, n, 'T(x, y, z) = λ(x, y, z) ⇒ −z = λ y, y = λ z ⇒ (λ^{2} + 1)z = 0 ⇒ y = z = 0 ⇒ λ x = 0, so λ = 0.');
    });
    s.step('8A.23 Yet T<sup>m</sup>(0, 1, 0) cycles through (0,0,1), (0,−1,0), (0,0,−1), (0,1,0) ≠ (0,0,0), so T<sup>m</sup> ≠ 0 for every m and T is not nilpotent.', t => {
      t.to(L, { cyc: 4 }, { dur: 3 });
      F.say(t, n, 'Official Erratum Note (13 Aug 2026): confirms Proposition 8.17(b) fails without the hypothesis F = C.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 8A.24
  (function () {
    if (!document.getElementById('s-8a24-example-815-strictly-ut-bases')) return;
    const s = new Scene('#s-8a24-example-815-strictly-ut-bases');
    F.title(s, 'Exercise 8A.24: bases that make the three nilpotent operators of Example 8.15 strictly upper triangular');
    // 8.15(c) with m = 3: p = x^3 and its derivatives
    const GC = plane({ x: 656, y: 80, w: 172, h: 150, xr: [-1.4, 1.4], yr: [-4, 7.5], equal: false, grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- 8.15(a)
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 300, 422, { title: 'Example 8.15(a) on F^{4}', color: K.v });
        tx(ctx, 'z', 80, 98, { size: 15, color: K.v, align: 'right' });
        slots(ctx, 90, 84, ['z_{1}', 'z_{2}', 'z_{3}', 'z_{4}'], { cw: 46, ch: 28, gap: 6, size: 14, color: K.v });
        tx(ctx, 'Tz', 80, 158, { size: 15, color: K.w, align: 'right' });
        slots(ctx, 90, 144, ['0', '0', 'z_{1}', 'z_{2}'], { cw: 46, ch: 28, gap: 6, size: 14, color: i => (i < 2 ? K.bad : K.w) });
        vec(ctx, 113, 114, 217, 142, K.T, { width: 1.8, head: 8 });
        vec(ctx, 165, 114, 269, 142, K.T, { width: 1.8, head: 8 });
        region(ctx, 148, 192, 48, 100, K.U, 0.16);
        tx(ctx, 'null T', 172, 304, { size: 13.5, color: K.U });
        [[212, 'e_{1}', 'e_{3}'], [262, 'e_{2}', 'e_{4}']].forEach(([y, a, b]) => {
          link(ctx, 82, y, 172, y, K.T); link(ctx, 172, y, 252, y, K.T);
          node(ctx, 82, y, a, K.v, { below: true }); node(ctx, 172, y, b, K.v, { below: true }); node(ctx, 252, y, '0', K.bad, { below: true });
        });
        tx(ctx, 'basis B_{a} = (e_{3}, e_{4}, e_{1}, e_{2})', 172, 326, { size: 13.5, color: K.v });
        const hd = ['e_{3}', 'e_{4}', 'e_{1}', 'e_{2}'];
        hd.forEach((h, i) => {
          tx(ctx, h, 82 + i * 34 + 17, 346, { size: 13.5, color: K.v });
          tx(ctx, h, 74, 368 + i * 22, { size: 13.5, color: K.v, align: 'right' });
        });
        matrix(ctx, 82, 358, [['0', '0', '1', '0'], ['0', '0', '0', '1'], ['0', '0', '0', '0'], ['0', '0', '0', '0']],
          { cw: 34, ch: 22, size: 13.5, color: (r, c) => (c > r ? K.T : C.GREY_C), bg: (r, c) => ((r === 0 && c === 2) || (r === 1 && c === 3) ? K.hi : (c <= r ? C.GREY_D : null)) });
        tx(ctx, 'M(T, B_{a})', 228, 402, { size: 14, color: K.T, align: 'left' });
        tx(ctx, 'Te_{1} = e_{3}: entry (1, 3),  Te_{2} = e_{4}: (2, 4)', 172, 458, { size: 13, color: K.hi });
      });
      // ---- 8.15(b)
      fade(ctx, 0.55 + 0.45 * p.B, () => {
        panel(ctx, 330, 50, 300, 422, { title: 'Example 8.15(b) on F^{3}', color: K.T });
        tx(ctx, 'M =', 366, 116, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 370, 84, [['-3', '9', '0'], ['-7', '9', '6'], ['4', '0', '-6']], { cw: 30, ch: 22, size: 13.5, color: () => K.T });
        tx(ctx, 'M^{2} =', 530, 116, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 534, 84, [['-54', '54', '54'], ['-18', '18', '18'], ['-36', '36', '36']], { cw: 31, ch: 22, size: 13, color: () => K.T });
        tx(ctx, 'M^{2} ≠ 0,   M^{3} = 0', 480, 168, { size: 13.5, color: K.s });
        const cols = [[1, 0, 0], [-3, -7, 4], [-54, -18, -36], [0, 0, 0]], xs = [346, 422, 500, 578];
        const heads = ['u = e_{1}', 'Tu', 'T^{2}u', 'T^{3}u'], cc = [K.v, K.w, K.w, K.bad];
        cols.forEach((v, i) => {
          fade(ctx, clamp(p.ch - i + 1), () => {
            tx(ctx, heads[i], xs[i] + 19, 194, { size: 13.5, color: cc[i] });
            matrix(ctx, xs[i], 206, v.map(z => [String(z)]), { cw: 38, ch: 22, size: 13.5, color: () => cc[i] });
            if (i > 0) {
              vec(ctx, xs[i - 1] + 42, 239, xs[i] - 4, 239, K.T, { width: 1.8, head: 7 });
              tx(ctx, 'M', (xs[i - 1] + 42 + xs[i] - 4) / 2, 228, { size: 13, color: K.T });
            }
          });
        });
        fade(ctx, p.b3, () => {
          ['v_{3}', 'v_{2}', 'v_{1}'].forEach((l, i) => tx(ctx, l, xs[i] + 19, 286, { size: 14, color: K.v }));
          tx(ctx, 'B_{b} = (v_{1}, v_{2}, v_{3}) = (T^{2}u, Tu, u)', 480, 312, { size: 13.5, color: K.v });
          tx(ctx, 'det[v_{1} v_{2} v_{3}] = -324 ≠ 0', 480, 334, { size: 13.5, color: K.s });
          tx(ctx, 'M(T, B_{b}) =', 452, 382, { size: 13.5, color: K.T, align: 'right' });
          matrix(ctx, 458, 350, [['0', '1', '0'], ['0', '0', '1'], ['0', '0', '0']],
            { cw: 30, ch: 22, size: 13.5, color: (r, c) => (c === r + 1 ? K.T : C.GREY_C), bg: (r, c) => (c === r + 1 ? K.hi : (c <= r ? C.GREY_D : null)) });
          tx(ctx, 'Tv_{1} = 0,  Tv_{2} = v_{1},  Tv_{3} = v_{2}', 480, 436, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'J_{3}(0): 1s just above the diagonal', 480, 458, { size: 13.5, color: K.s });
        });
      });
      // ---- 8.15(c)
      fade(ctx, 0.55 + 0.45 * p.C, () => {
        panel(ctx, 638, 50, 300, 422, { title: 'Example 8.15(c): D on P_{m}(R)', color: K.s });
        seg(ctx, GC.x, GC.Y(0), GC.x + GC.w, GC.Y(0), C.GREY_C, { width: 1.2 });
        seg(ctx, GC.X(0), GC.y, GC.X(0), GC.y + GC.h, C.GREY_C, { width: 1.2 });
        curve(ctx, GC, x => x * x * x, -1.4, 1.4, K.p, { width: 2.8 });
        curve(ctx, GC, x => 3 * x * x, -1.4, 1.4, K.p, { width: 2.2, dash: [7, 4] });
        curve(ctx, GC, x => 6 * x, -1.4, 1.4, K.p, { width: 2, dash: [2, 4] });
        curve(ctx, GC, () => 6, -1.4, 1.4, K.p, { width: 1.4 });
        seg(ctx, GC.x, GC.Y(0), GC.x + GC.w, GC.Y(0), K.bad, { width: 2.2, dash: [3, 3] });
        const leg = [['p = x^{3}', [], 2.8, K.p], ['Dp = 3x^{2}', [7, 4], 2.2, K.p], ['D^{2}p = 6x', [2, 4], 2, K.p], ['D^{3}p = 6', [], 1.4, K.p], ['D^{4}p = 0', [3, 3], 2.2, K.bad]];
        leg.forEach(([l, d, w, col], i) => {
          const y = 98 + i * 26;
          seg(ctx, 838, y, 856, y, col, { width: w, dash: d });
          tx(ctx, l, 860, y, { size: 13, color: col, align: 'left' });
        });
        fade(ctx, 0.4 + 0.6 * p.c4, () => {
          const sx = [700, 758, 816, 874], cx = sx.map(x => x + 22);
          slots(ctx, 700, 280, ['1', 'x', 'x^{2}', 'x^{3}'], { cw: 44, ch: 28, gap: 14, size: 14, color: K.v });
          for (let k = 1; k <= 3; k++) {
            bow(ctx, cx[k], 278, cx[k - 1] + 4, 278, K.T, { bend: 18, width: 1.8, head: 7, u: clamp(p.c4 * 1.2) });
            tx(ctx, '×' + k, (cx[k] + cx[k - 1]) / 2, 254, { size: 13, color: K.T });
          }
          vec(ctx, 698, 294, 674, 294, K.T, { width: 1.8, head: 7 });
          tx(ctx, '0', 666, 294, { size: 15, color: K.bad });
          tx(ctx, 'B_{c} = (1, x, .., x^{m}),  here m = 3', 788, 328, { size: 13.5, color: K.v });
        });
        fade(ctx, p.c5, () => {
          tx(ctx, 'M(D, B_{c}) =', 754, 390, { size: 13.5, color: K.T, align: 'right' });
          matrix(ctx, 760, 346, [['0', '1', '0', '0'], ['0', '0', '2', '0'], ['0', '0', '0', '3'], ['0', '0', '0', '0']],
            { cw: 32, ch: 22, size: 13.5, color: (r, c) => (c === r + 1 ? K.T : C.GREY_C), bg: (r, c) => (c === r + 1 ? K.hi : (c <= r ? C.GREY_D : null)) });
          tx(ctx, 'D(x^{k}) = k x^{k-1}: entry k at (k, k + 1)', 788, 450, { size: 13.5, color: K.hi });
          tx(ctx, 'strictly above the diagonal', 788, 468, { size: 13, color: K.s });
        });
      });
    }, { a: 1, B: 0, ch: 1, b3: 0, C: 0, c4: 0, c5: 0 });
    const n = F.note(s, 'Order basis as B_{a} = (e_{3}, e_{4}, e_{1}, e_{2}): Te_{3} = 0, Te_{4} = 0, Te_{1} = e_{3}, Te_{2} = e_{4}, all above the diagonal.');
    s.step('8A.24(a) Example 8.15(a): T(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>, z<sub>4</sub>) = (0, 0, z<sub>1</sub>, z<sub>2</sub>) on F<sup>4</sup> has null T = span(e<sub>3</sub>, e<sub>4</sub>), with Te<sub>1</sub> = e<sub>3</sub> and Te<sub>2</sub> = e<sub>4</sub>.', t => {
      F.say(t, n, 'Order basis as B_{a} = (e_{3}, e_{4}, e_{1}, e_{2}): Te_{3} = 0, Te_{4} = 0, Te_{1} = e_{3}, Te_{2} = e_{4}, all above the diagonal.');
    });
    s.step('8A.24(b) Example 8.15(b): T on F<sup>3</sup> with standard matrix M = [[−3, 9, 0], [−7, 9, 6], [4, 0, −6]] satisfies T<sup>3</sup> = 0.', t => {
      t.to(L, { a: 0, B: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { ch: 4 }, { dur: 1.8 });
      F.say(t, n, 'Test u = e_{1} = (1, 0, 0): Tu = (−3, −7, 4) and T^{2} u = (−54, −18, −36) ≠ 0, while T^{3} u = 0.');
    });
    s.step('8A.24(b) Order cycle backwards as B<sub>b</sub> = (v<sub>1</sub>, v<sub>2</sub>, v<sub>3</sub>) = ((−54, −18, −36), (−3, −7, 4), (1, 0, 0)), a basis by Exercise 8A.2.', t => {
      t.to(L, { b3: 1 }, { dur: 1.2 });
      F.say(t, n, 'Tv_{1} = 0, Tv_{2} = v_{1}, Tv_{3} = v_{2} ⇒ M(T, B_{b}) = [[0, 1, 0], [0, 0, 1], [0, 0, 0]].');
    });
    s.step("8A.24(c) Example 8.15(c): Differentiation operator D(p) = p′ on P<sub>m</sub>(R) (dim = m + 1):", t => {
      t.to(L, { B: 0, C: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { c4: 1 }, { dur: 1.1 });
      F.say(t, n, 'Choose standard monomial basis B_{c} = (1, x, x^{2}, …, x^{m}).');
    });
    s.step('8A.24(c) Check action of D on B<sub>c</sub>: D(1) = 0, and for 1 ≤ k ≤ m, D(x<sup>k</sup>) = k x<sup>k−1</sup> (a multiple of the previous basis vector).', t => {
      t.to(L, { c5: 1 }, { dur: 1.2 });
      F.say(t, n, 'Every nonzero entry k of M(D, B_{c}) sits at position (k, k + 1), strictly above the diagonal.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 8A.25
  (function () {
    if (!document.getElementById('s-8a25-orthonormal-strictly-ut-basis')) return;
    const s = new Scene('#s-8a25-orthonormal-strictly-ut-basis');
    F.title(s, 'Exercise 8A.25: Gram-Schmidt turns a strictly upper-triangular basis into an orthonormal one');
    // v_1 = (2, 0, 0), v_2 = (1, 2, 0), v_3 = (1, 0, 1); Tv_1 = 0, Tv_2 = v_1, Tv_3 = v_2.
    // Gram-Schmidt gives e_1, e_2, e_3 = the standard basis, and M(T, (e_1, e_2, e_3)) = [[0, 1, 1], [0, 0, 2], [0, 0, 0]].
    const P3 = proj3(268, 292, 94);
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 22, 50, 520, 422, { title: 'T on R^{3}:  Tv_{1} = 0,  Tv_{2} = v_{1},  Tv_{3} = v_{2}', color: K.v });
      const O = P3(0, 0, 0), V1 = P3(2, 0, 0), V2 = P3(1, 2, 0), V3 = P3(1, 0, 1);
      const E1 = P3(1, 0, 0), E2 = P3(0, 1, 0), E3 = P3(0, 0, 1);
      // the flag: the floor span(v_1, v_2) and the line span(v_1)
      poly(ctx, [P3(2.5, -0.8, 0), P3(2.5, 2.3, 0), P3(-0.8, 2.3, 0), P3(-0.8, -0.8, 0)], K.U, { fa: 0.12, width: 1.2 });
      tx(ctx, p.g > 0.5 ? 'span(v_{1}, v_{2}) = span(e_{1}, e_{2})' : 'span(v_{1}, v_{2})', P3(-0.8, 2.3, 0)[0] - 4, P3(-0.8, 2.3, 0)[1] + 24, { size: 13.5, color: K.U, align: 'right' });
      seg(ctx, ...P3(-0.9, 0, 0), ...P3(2.8, 0, 0), K.hi, { width: 1.8 });
      tx(ctx, p.g > 0.5 ? 'span(v_{1}) = span(e_{1})' : 'span(v_{1})', P3(2.8, 0, 0)[0] + 4, P3(2.8, 0, 0)[1] + 18, { size: 13.5, color: K.hi });
      seg(ctx, ...O, ...P3(0, 0, 1.55), C.GREY_C, { width: 1.1, dash: [4, 4] });
      // Gram-Schmidt: drop the projections, then the unit vectors
      fade(ctx, p.g, () => {
        seg(ctx, ...V2, ...E1, K.s, { width: 1.4, dash: [4, 3] });
        seg(ctx, ...V3, ...E1, K.s, { width: 1.4, dash: [4, 3] });
        vec(ctx, ...O, ...E2, K.s, { width: 3.4 });
        vec(ctx, ...O, ...E3, K.s, { width: 3.4 });
        tx(ctx, 'e_{2}', E2[0] + 4, E2[1] - 13, { size: 15, color: K.s });
        tx(ctx, 'e_{3}', E3[0] - 8, E3[1] - 4, { size: 15, color: K.s, align: 'right' });
      });
      vec(ctx, ...O, ...V1, K.v, { width: 3 });
      vec(ctx, ...O, ...V2, K.v, { width: 3 });
      vec(ctx, ...O, ...V3, K.v, { width: 3 });
      fade(ctx, p.g, () => {
        vec(ctx, ...O, ...E1, K.s, { width: 4.2 });
        tx(ctx, 'e_{1}', E1[0] + 10, E1[1] + 4, { size: 15, color: K.s, align: 'left' });
      });
      tx(ctx, 'v_{1}', V1[0] - 8, V1[1] + 8, { size: 15, color: K.v, align: 'right' });
      tx(ctx, 'v_{2}', V2[0] + 8, V2[1] - 8, { size: 15, color: K.v, align: 'left' });
      tx(ctx, 'v_{3}', V3[0] - 8, V3[1] - 6, { size: 15, color: K.v, align: 'right' });
      // T on the v basis
      fade(ctx, 1 - 0.6 * p.k2, () => {
        bow(ctx, V3[0] + 6, V3[1] + 2, V2[0] - 6, V2[1] - 8, K.T, { bend: -40, width: 2, dash: [6, 4] });
        bow(ctx, V2[0] - 8, V2[1] + 6, V1[0] + 8, V1[1] + 6, K.T, { bend: -30, width: 2, dash: [6, 4] });
        bow(ctx, V1[0] + 2, V1[1] - 10, O[0] - 8, O[1] - 2, K.T, { bend: -18, width: 2, dash: [6, 4] });
      });
      fade(ctx, 1 - p.k2, () => {
        tx(ctx, 'T', 342, 258, { size: 15, color: K.T });
        tx(ctx, 'T', (V2[0] + V1[0]) / 2, 412, { size: 15, color: K.T });
        tx(ctx, 'T', 190, 316, { size: 15, color: K.T });
      });
      dot(ctx, ...O, K.bad, 5);
      fade(ctx, p.k1, () => tx(ctx, 'Te_{1} = 0', O[0] - 60, O[1] - 8, { size: 14, color: K.bad, align: 'right' }));
      fade(ctx, p.k2, () => {
        vec(ctx, ...O, ...V2, K.T, { width: 4.4 });
        vec(ctx, ...O, ...E1, K.T, { width: 2.4 });
        tx(ctx, 'Te_{3} = v_{2} = e_{1} + 2e_{2}', V2[0] + 2, V2[1] + 22, { size: 14, color: K.T });
        tx(ctx, 'Te_{2} = e_{1}', E1[0] - 22, E1[1] + 4, { size: 14, color: K.T, align: 'right' });
      });
      // ---- right: coordinates and matrices
      panel(ctx, 552, 50, 386, 422, { title: '8A.25  Gram-Schmidt keeps the flag', color: K.U });
      tx(ctx, 'v_{1} = (2, 0, 0),  v_{2} = (1, 2, 0),  v_{3} = (1, 0, 1)', 745, 88, { size: 13.5, color: K.v });
      tx(ctx, 'M(T, (v_{1}, v_{2}, v_{3})) =', 762, 137, { size: 13.5, color: K.T, align: 'right' });
      matrix(ctx, 768, 104, [['0', '1', '0'], ['0', '0', '1'], ['0', '0', '0']],
        { cw: 30, ch: 22, size: 13.5, color: (r, c) => (c > r ? K.T : C.GREY_C), bg: (r, c) => (c <= r ? C.GREY_D : null) });
      fade(ctx, 0.3 + 0.7 * p.g, () => {
        tx(ctx, 'e_{1} = v_{1}/||v_{1}|| = (1, 0, 0)', 745, 192, { size: 13.5, color: K.s });
        tx(ctx, 'v_{2} - ⟨v_{2}, e_{1}⟩e_{1} = (0, 2, 0),  e_{2} = (0, 1, 0)', 745, 214, { size: 13.5, color: K.s });
        tx(ctx, 'v_{3} - ⟨v_{3}, e_{1}⟩e_{1} - ⟨v_{3}, e_{2}⟩e_{2} = e_{3} = (0, 0, 1)', 745, 236, { size: 13, color: K.s });
        tx(ctx, 'span(e_{1}, .., e_{j}) = span(v_{1}, .., v_{j})', 745, 260, { size: 13.5, color: K.U });
      });
      fade(ctx, 0.3 + 0.7 * p.k1, () => tx(ctx, 'k = 1:  e_{1} = v_{1}/2,  Te_{1} = 0', 745, 288, { size: 13.5, color: K.bad }));
      fade(ctx, 0.3 + 0.7 * p.k2, () => {
        tx(ctx, 'e_{2} = -v_{1}/4 + v_{2}/2  ⇒  Te_{2} = v_{1}/2 = e_{1}', 745, 310, { size: 13.5, color: K.T });
        tx(ctx, 'e_{3} = -v_{1}/2 + v_{3}  ⇒  Te_{3} = v_{2} = e_{1} + 2e_{2}', 745, 332, { size: 13.5, color: K.T });
      });
      tx(ctx, 'M(T, (e_{1}, e_{2}, e_{3})) =', 762, 386, { size: 13.5, color: K.T, align: 'right' });
      const Mv = [['0', '1', '1'], ['0', '0', '2'], ['0', '0', '0']];
      const shown = c => (c === 0 ? p.k1 : p.k2) > 0.5;
      matrix(ctx, 768, 353, Mv.map((row, r) => row.map((v, c) => (shown(c) ? v : '?'))),
        { cw: 30, ch: 22, size: 13.5, color: (r, c) => (!shown(c) ? C.GREY_C : c > r ? K.T : K.bad),
          bg: (r, c) => (c <= r && p.fin > 0.5 ? K.bad : (c === 0 && p.k1 > 0.5 && p.k2 < 0.5 ? K.hi : null)) });
      fade(ctx, p.fin, () => {
        tx(ctx, 'every entry on and below the diagonal is 0', 745, 436, { size: 13.5, color: K.bad });
        tx(ctx, 'orthonormal and strictly upper triangular', 745, 460, { size: 14, color: K.s, bold: true });
      });
    }, { g: 0, k1: 0, k2: 0, fin: 0 });
    const n = F.note(s, 'Equivalently, Tv_{1} = 0 and Tv_{j} lies in span(v_{1}, …, v_{j−1}) for every j = 2, …, n.');
    s.step('8A.25 By Theorem 8.18(a)⇒(d), choose a basis v<sub>1</sub>, …, v<sub>n</sub> of V in which M(T, (v<sub>1</sub>, …, v<sub>n</sub>)) is strictly upper-triangular.', t => {
      F.say(t, n, 'Equivalently, Tv_{1} = 0 and Tv_{j} lies in span(v_{1}, …, v_{j−1}) for every j = 2, …, n.');
    });
    s.step('8A.25 Apply the Gram-Schmidt Procedure (Theorem 6.32) to v<sub>1</sub>, …, v<sub>n</sub> to obtain an orthonormal basis e<sub>1</sub>, …, e<sub>n</sub> of V.', t => {
      t.to(L, { g: 1 }, { dur: 1.4 });
      F.say(t, n, 'By Theorem 6.32(b), span(v_{1}, …, v_{j}) = span(e_{1}, …, e_{j}) for every j = 1, …, n.');
    });
    s.step('8A.25 Check k = 1: since e<sub>1</sub> ∈ span(v<sub>1</sub>) and Tv<sub>1</sub> = 0, linearity gives Te<sub>1</sub> = 0.', t => {
      t.to(L, { k1: 1 }, { dur: 1 });
      F.say(t, n, 'First column of M(T, (e_{1}, …, e_{n})) is all 0s.');
    });
    s.step('8A.25 Check 2 ≤ k ≤ n: e<sub>k</sub> lies in span(e<sub>1</sub>, …, e<sub>k</sub>) = span(v<sub>1</sub>, …, v<sub>k</sub>), so e<sub>k</sub> = a<sub>1</sub> v<sub>1</sub> + ⋯ + a<sub>k</sub> v<sub>k</sub>.', t => {
      t.to(L, { k2: 1 }, { dur: 1.2 });
      F.say(t, n, 'Applying T sends v_{1} to 0 and each v_{j} (2 ≤ j ≤ k) into span(v_{1}, …, v_{j−1}) = span(e_{1}, …, e_{j−1}).');
    });
    s.step('8A.25 Thus Te<sub>1</sub> = 0 and Te<sub>k</sub> lies in span(e<sub>1</sub>, …, e<sub>k−1</sub>) for all 2 ≤ k ≤ n:', t => {
      t.to(L, { fin: 1 }, { dur: 1 });
      F.say(t, n, 'Every entry of M(T, (e_{1}, …, e_{n})) on and below the diagonal is 0: the matrix is strictly upper-triangular.');
    });
    s.done();
  })();
})();
