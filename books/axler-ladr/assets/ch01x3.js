/* Axler, Linear Algebra Done Right 4e, ch01x3 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, fade, clamp } = F;
  // Colour key of the book: vector blue, codomain teal, scalar green, subspace purple, bad red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, s: C.GREEN, U: C.PURPLE_A, T: C.GOLD, e: C.PINK, bad: C.RED, hi: C.YELLOW };

  // ---------------------------------------------------------------- local helpers
  // Oblique projection of R^3: x_1 toward the viewer (lower left), x_2 to the right, x_3 up.
  const proj3 = (cx, cy, s) => (a, b, c) => [cx + s * (b - 0.5 * a), cy + s * (0.55 * a - c)];
  const add3 = (p, q) => [p[0] + q[0], p[1] + q[1], p[2] + q[2]];
  const mul3 = (k, p) => [k * p[0], k * p[1], k * p[2]];
  const norm3 = p => { const l = Math.hypot(...p); return mul3(1 / l, p); };
  const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  // Corners of the patch o + (±Re)e + (±Rf)f of a plane.
  const patch = (e, f, Re, Rf, o = [0, 0, 0]) => [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([i, j]) => add3(o, add3(mul3(i * Re, e), mul3(j * Rf, f))));

  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.closePath();
    if (o.fill !== false) { ctx.save(); ctx.globalAlpha *= o.fillAlpha ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  function axes3(ctx, Q, r) {
    const ends = [[[r[0][0], 0, 0], [r[0][1], 0, 0], 'x_{1}'], [[0, r[1][0], 0], [0, r[1][1], 0], 'x_{2}'], [[0, 0, r[2][0]], [0, 0, r[2][1]], 'x_{3}']];
    for (const [a, b, lab] of ends) {
      const A = Q(...a), B = Q(...b);
      vec(ctx, A[0], A[1], B[0], B[1], C.GREY_C, { width: 1.4, head: 8 });
      const d = Math.hypot(B[0] - A[0], B[1] - A[1]);
      tx(ctx, lab, B[0] + (B[0] - A[0]) / d * 16, B[1] + (B[1] - A[1]) / d * 16, { size: 14, color: C.GREY_B });
    }
  }
  // Graph of f on [a, b] in a plane P, clipped to its box.
  function graph(ctx, P, f, a, b, color, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    const n = o.n ?? 240;
    for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n, X = P.X(x), Y = P.Y(f(x)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
    ctx.stroke(); ctx.restore();
  }
  // Signed area between f and the axis on [a, b].
  function area(ctx, P, f, a, b, color, alpha = 0.3) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); ctx.globalAlpha *= alpha; ctx.fillStyle = color;
    ctx.beginPath(); ctx.moveTo(P.X(a), P.Y(0));
    for (let i = 0; i <= 80; i++) { const x = a + (b - a) * i / 80; ctx.lineTo(P.X(x), P.Y(f(x))); }
    ctx.lineTo(P.X(b), P.Y(0)); ctx.closePath(); ctx.fill(); ctx.restore();
  }
  // A drawn check mark or cross (no font glyph needed).
  function mark(ctx, x, y, ok, color) {
    ctx.save(); ctx.strokeStyle = color || (ok ? K.s : K.bad); ctx.lineWidth = 2.6; ctx.lineCap = 'round'; ctx.beginPath();
    if (ok) { ctx.moveTo(x - 7, y); ctx.lineTo(x - 2, y + 6); ctx.lineTo(x + 8, y - 7); }
    else { ctx.moveTo(x - 6, y - 6); ctx.lineTo(x + 6, y + 6); ctx.moveTo(x + 6, y - 6); ctx.lineTo(x - 6, y + 6); }
    ctx.stroke(); ctx.restore();
  }
  const view = (v, k) => clamp(1 - Math.abs(v - k));
  // A two-line heading: words in sans, then the formula in math type.
  function head(ctx, words, formula, x, y) {
    tx(ctx, words, x, y, { size: 14.5, font: 'sans', bold: true, color: C.GREY_A });
    tx(ctx, formula, x, y + 23, { size: 15, color: C.WHITE });
  }
  const L14 = { size: 14, align: 'left' };
  // A left-aligned line mixing math (m) and sans (s) runs: segs = [['0 ∈ V_{i}', 'm'], [' for every ', 's'], ...].
  function mix(ctx, x, y, segs, color, size = 14) {
    for (const [str, kind] of segs) x += tx(ctx, str, x, y, { size, color, align: 'left', font: kind === 's' ? 'sans' : 'math' });
    return x;
  }
  const S13 = { size: 13.5, font: 'sans' };

  // ---------------------------------------------------------------- Scene 1: 1C.1-1C.4
  (function () {
    if (!document.getElementById('s-1c1-1c4-coordinate-and-calculus')) return;
    const s = new Scene('#s-1c1-1c4-coordinate-and-calculus');
    F.title(s, 'Exercises 1C.1-1C.4: four subsets of F^{3}, then subspaces of function spaces');
    const Q = proj3(268, 262, 44);
    // (a) x1 + 2x2 + 3x3 = 0 and (d) x1 = 5x3, as patches through 0.
    const nA = [1, 2, 3], eA = norm3([2, -1, 0]), fA = norm3(cross3(nA, eA));
    const nD = [1, 0, -5], eD = [0, 1, 0], fD = norm3(cross3(nD, eD));
    const PA = patch(eA, fA, 2.7, 2.1).map(p => Q(...p));
    const PD = patch(eD, fD, 2.6, 2.8).map(p => Q(...p));
    const O = Q(0, 0, 0);
    const u = [1, 1, -1], w = [-2, 1, 0], uw = [-1, 2, -1];
    // view B: two small frames, (b) on the left and (c) on the right
    const Qb = proj3(140, 300, 34), Qc = proj3(380, 300, 62);
    const PAb = patch(eA, fA, 2.2, 1.8).map(p => Qb(...p));
    const TRI = [[4, 0, 0], [0, 2, 0], [0, 0, 4 / 3]].map(p => Qb(...p));
    const G1 = plane({ x: 540, y: 116, w: 360, h: 128, xr: [0, 3], yr: [-1.6, 1.6], equal: false, ticks: { x: [1, 2, 3] } });
    const G2 = plane({ x: 540, y: 318, w: 360, h: 96, xr: [0, 12.6], yr: [-1.1, 1.1], equal: false, grid: false });
    const G3 = plane({ x: 540, y: 116, w: 360, h: 210, xr: [-4, 4], yr: [-4.5, 4.5], equal: false, ticks: { x: [-4, -1, 2, 4] } });
    const G4 = plane({ x: 530, y: 142, w: 176, h: 168, xr: [0, 1], yr: [-0.8, 2.2], equal: false, grid: false, ticks: { x: [1], y: [1, 2] } });
    const G5 = plane({ x: 730, y: 142, w: 176, h: 168, xr: [0, 1], yr: [-0.8, 2.2], equal: false, grid: false, ticks: { x: [1], y: [1, 2] } });
    const f3 = x => x - 5 / 3, g3 = x => x * x / 4 - 7 / 6, h3 = x => f3(x) + g3(x);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: F^3 drawn over R
      fade(ctx, 1 - 0.5 * clamp(p.v), () => {
        panel(ctx, 30, 52, 470, 418, { title: '1C.1: four subsets of F^{3} (drawn in R^{3})', color: K.U });
        // view A: the two homogeneous planes
        fade(ctx, 1 - p.b, () => {
          axes3(ctx, Q, [[-3.2, 4.4], [-3.4, 3.6], [-2.6, 3.0]]);
          poly(ctx, PD, C.PURPLE, { fillAlpha: 0.12, dash: [6, 4] });
          poly(ctx, PA, K.U, { fillAlpha: 0.16 });
          tx(ctx, 'U_{a}: x_{1} + 2x_{2} + 3x_{3} = 0', 52, 150, { size: 14, color: K.U, align: 'left' });
          tx(ctx, 'U_{d}: x_{1} = 5x_{3}', PD[3][0] + 2, PD[3][1] + 20, { size: 14, color: C.PURPLE, align: 'left' });
          const [U1, U2] = Q(...u), [W1, W2] = Q(...w), [S1, S2] = Q(...uw);
          vec(ctx, ...O, U1, U2, K.v); tx(ctx, 'u = (1, 1, -1)', U1 + 8, U2 + 14, { size: 14, color: K.v, align: 'left' });
          vec(ctx, ...O, W1, W2, K.w); tx(ctx, 'w = (-2, 1, 0)', W1 + 8, W2 - 10, { size: 14, color: K.w, align: 'left' });
          seg(ctx, U1, U2, F.lerp(U1, S1, p.grow), F.lerp(U2, S2, p.grow), K.w, { dash: [4, 4], width: 1.6 });
          vec(ctx, ...O, S1, S2, K.hi, { u: p.grow });
          fade(ctx, (p.grow - 0.7) * 3.3, () => tx(ctx, 'u + w = (-1, 2, -1)', S1 + 10, S2 + 4, { size: 14, color: K.hi, align: 'left' }));
          dot(ctx, ...O, K.hi, 5.5);
          tx(ctx, 'both planes pass through 0', 265, 446, { ...S13, color: K.U });
        });
        // view B: the translate (b) misses 0; (c) is the union of the coordinate planes
        fade(ctx, p.b, () => {
          axes3(ctx, Qb, [[-1.2, 4.6], [-1.6, 3.0], [-1.4, 2.6]]);
          poly(ctx, PAb, K.U, { fillAlpha: 0.05, dash: [4, 4], width: 1.2 });
          poly(ctx, TRI, K.bad, { fillAlpha: 0.22, width: 2 });
          [['4', 10, 10], ['2', 4, -14], ['4/3', -12, 0]].forEach(([l, dx, dy], i) => { dot(ctx, ...TRI[i], K.bad, 4); tx(ctx, l, TRI[i][0] + dx, TRI[i][1] + dy, { size: 14, color: K.bad, align: dx < 0 ? 'right' : 'left' }); });
          dot(ctx, ...Qb(0, 0, 0), K.bad, 6, { hollow: true });
          tx(ctx, 'U_{b}: x_{1} + 2x_{2} + 3x_{3} = 4', 150, 420, { size: 14, color: K.bad });
          tx(ctx, 'parallel to U_{a}, misses 0', 150, 444, { ...S13, color: K.bad });
          axes3(ctx, Qc, [[-0.6, 2.0], [-0.6, 1.8], [-0.6, 1.8]]);
          const sq = [[[0, 0, 0], [1.5, 0, 0], [1.5, 1.5, 0], [0, 1.5, 0]], [[0, 0, 0], [0, 1.5, 0], [0, 1.5, 1.5], [0, 0, 1.5]], [[0, 0, 0], [1.5, 0, 0], [1.5, 0, 1.5], [0, 0, 1.5]]];
          for (const q of sq) poly(ctx, q.map(r => Qc(...r)), K.U, { fillAlpha: 0.1, width: 1 });
          const cube = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]].map(q => Qc(...q));
          for (const [i, j] of [[1, 5], [2, 6], [3, 7], [4, 5], [5, 6], [6, 7], [7, 4]]) seg(ctx, ...cube[i], ...cube[j], C.GREY_C, { dash: [3, 4], width: 1.2 });
          const Oc = Qc(0, 0, 0);
          vec(ctx, ...Oc, ...cube[2], K.v, { width: 2.6, head: 9 });
          vec(ctx, ...Oc, ...cube[4], K.w, { width: 2.6, head: 9 });
          dot(ctx, ...cube[6], K.bad, 6.5);
          tx(ctx, '(1, 1, 0)', cube[2][0] + 6, cube[2][1] + 16, { size: 14, color: K.v, align: 'left' });
          tx(ctx, '(0, 0, 1)', cube[4][0] - 8, cube[4][1] - 6, { size: 14, color: K.w, align: 'right' });
          tx(ctx, '(1, 1, 1)', cube[6][0] + 10, cube[6][1] - 8, { size: 14, color: K.bad, align: 'left' });
          tx(ctx, 'U_{c}: x_{1}x_{2}x_{3} = 0', 380, 420, { size: 14, color: K.bad });
          tx(ctx, 'the 3 coordinate planes', 380, 444, { ...S13, color: K.U });
        });
      });
      // ---- right: the checklist (steps 1-2), then 1C.2, 1C.3, 1C.4
      const x0 = 515;
      panel(ctx, x0, 52, 415, 418, { color: C.GREY_D });
      fade(ctx, view(p.v, 0), () => {
        tx(ctx, 'Result 1.34, row by row', x0 + 207, 74, { size: 14.5, font: 'sans', bold: true, color: C.GREY_A });
        const cols = [745, 800, 855, 902];
        ['0 ∈ U', 'u + w', 'au', 'verdict'].forEach((h, i) => tx(ctx, h, cols[i], 104, { size: 13.5, font: i === 3 ? 'sans' : 'math', color: C.GREY_B }));
        const rows = [
          ['(a)', 'x_{1} + 2x_{2} + 3x_{3} = 0', [1, 1, 1], 'yes', 1 - p.b * 0.55],
          ['(d)', 'x_{1} = 5x_{3}', [1, 1, 1], 'yes', 1 - p.b * 0.55],
          ['(b)', 'x_{1} + 2x_{2} + 3x_{3} = 4', [0, 0, 0], 'no', 0.4 + 0.6 * p.b],
          ['(c)', 'x_{1}x_{2}x_{3} = 0', [1, 0, 1], 'no', 0.4 + 0.6 * p.b]
        ];
        rows.forEach(([k, eq, ok, verd, a], i) => fade(ctx, a, () => {
          const y = 136 + i * 34, good = verd === 'yes';
          tx(ctx, k, x0 + 16, y, { size: 14, color: good ? K.U : K.bad, align: 'left' });
          tx(ctx, eq, x0 + 44, y, { size: 14, color: C.GREY_A, align: 'left' });
          ok.forEach((o, j) => mark(ctx, cols[j], y, !!o));
          tx(ctx, verd, cols[3], y, { size: 14, font: 'sans', bold: true, color: good ? K.s : K.bad });
        }));
        fade(ctx, 0.4 + 0.6 * (1 - p.b), () => {
          tx(ctx, 'u + w = (-1, 2, -1): -1 + 4 - 3 = 0', x0 + 207, 290, { size: 14, color: K.hi });
          tx(ctx, 'au = (a, a, -a): a + 2a - 3a = 0', x0 + 207, 314, { size: 14, color: K.U });
          tx(ctx, 'each of U_{a}, U_{d} is a plane through 0', x0 + 207, 338, { ...S13, color: C.GREY_A });
        });
        fade(ctx, 0.4 + 0.6 * p.b, () => {
          tx(ctx, 'U_{b}: 0 + 2·0 + 3·0 = 0 ≠ 4', x0 + 207, 378, { size: 14, color: K.bad });
          tx(ctx, 'U_{c}: (1, 1, 0) + (0, 0, 1) = (1, 1, 1)', x0 + 207, 404, { size: 14, color: C.GREY_A });
          tx(ctx, '1 · 1 · 1 = 1 ≠ 0', x0 + 207, 428, { size: 14, color: K.bad });
        });
      });
      // 1C.2: Example 1.35
      fade(ctx, view(p.v, 1), () => {
        head(ctx, '1C.2, Example 1.35(d): f on (0, 3), b = 1', 'W_{b} = {f : f\'(2) = b}', x0 + 207, 74);
        G1.draw(ctx);
        seg(ctx, G1.X(0), G1.Y(0), G1.X(3), G1.Y(0), K.hi, { width: 3.4 });
        graph(ctx, G1, x => x - 1.5, 0, 3, K.v);
        seg(ctx, G1.X(2), G1.Y(-1.6), G1.X(2), G1.Y(1.6), C.GREY_C, { dash: [3, 4], width: 1.2 });
        dot(ctx, G1.X(2), G1.Y(0.5), K.v, 5); dot(ctx, G1.X(2), G1.Y(0), K.hi, 5);
        tx(ctx, 'f = x - 1.5: f\'(2) = 1 = b', G1.X(0.08), G1.Y(1.25), { ...L14, color: K.v });
        tx(ctx, '0\'(2) = 0 ≠ 1 = b: 0 ∉ W_{1}', x0 + 207, 272, { size: 14, color: K.bad });
        tx(ctx, 'c_{0}: z_{k} = 1/k, w_{k} = (-1)^{k}/k', x0 + 207, 300, { size: 14, color: C.GREY_A });
        seg(ctx, G2.X(0), G2.Y(0), G2.X(12.6), G2.Y(0), C.GREY_C, { width: 1.2 });
        for (let k = 1; k <= 12; k++) {
          dot(ctx, G2.X(k - 0.22), G2.Y(1 / k), K.v, 3.6);
          dot(ctx, G2.X(k), G2.Y((k % 2 ? -1 : 1) / k), K.w, 3.6);
          dot(ctx, G2.X(k + 0.22), G2.Y((k % 2 ? 0 : 2) / k), K.hi, 3.6);
        }
        tx(ctx, 'the sum z_{k} + w_{k} (yellow) also tends to 0', x0 + 207, 436, { ...S13, color: K.hi });
      });
      // 1C.3
      fade(ctx, view(p.v, 2), () => {
        head(ctx, '1C.3, differentiable f on (-4, 4)', 'U = {f : f\'(-1) = 3f(2)}', x0 + 207, 74);
        G3.draw(ctx);
        for (const xv of [-1, 2]) seg(ctx, G3.X(xv), G3.y, G3.X(xv), G3.y + G3.h, C.GREY_C, { dash: [3, 4], width: 1.2 });
        seg(ctx, G3.X(-4), G3.Y(0), G3.X(4), G3.Y(0), K.hi, { width: 3.4 });
        const fns = [[f3, 1, K.v], [g3, -0.5, K.w], [h3, 0.5, K.U]];
        for (const [fn, sl, col] of fns) {
          graph(ctx, G3, fn, -4, 4, col, { width: 2.2 });
          const y1 = fn(-1);
          seg(ctx, G3.X(-1.7), G3.Y(y1 - 0.7 * sl), G3.X(-0.3), G3.Y(y1 + 0.7 * sl), col, { width: 3.6 });
          dot(ctx, G3.X(2), G3.Y(fn(2)), col, 4.5);
        }
        tx(ctx, 'f', G3.X(0.45), G3.Y(-2.0), { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'g', G3.X(-3.4), G3.Y(2.9), { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'f + g', G3.X(-3.5), G3.Y(-2.5), { size: 15, color: K.U, align: 'left' });
        tx(ctx, '0', G3.X(3.8), G3.Y(0.45), { size: 15, color: K.hi });
        const lines = [['0: 0\'(-1) = 0 = 3 · 0(2)', K.hi], ['f = x - 5/3: f\'(-1) = 1 = 3f(2)', K.v], ['g = x^{2}/4 - 7/6: g\'(-1) = -1/2 = 3g(2)', K.w], ['f + g: (f + g)\'(-1) = 1/2 = 3(f + g)(2)', K.U]];
        lines.forEach(([t, col], i) => fade(ctx, i === 3 ? 0.4 + 0.6 * p.sum : 1, () => tx(ctx, t, x0 + 30, 352 + i * 26, { ...L14, color: col })));
      });
      // 1C.4
      fade(ctx, view(p.v, 3), () => {
        head(ctx, '1C.4, continuous f on [0, 1]', 'U_{b} = {f : ∫_{0}^{1} f = b}', x0 + 207, 74);
        tx(ctx, 'b = 1', G4.x + G4.w / 2, 128, { ...S13, color: K.bad, bold: true });
        tx(ctx, 'b = 0', G5.x + G5.w / 2, 128, { ...S13, color: K.s, bold: true });
        G4.draw(ctx); G5.draw(ctx);
        area(ctx, G4, x => 2 * x, 0, 1, K.v, 0.3);
        graph(ctx, G4, x => 2 * x, 0, 1, K.v);
        seg(ctx, G4.X(0), G4.Y(0), G4.X(1), G4.Y(0), K.hi, { width: 3.4 });
        tx(ctx, 'f = 2x', G4.X(0.62), G4.Y(1.75), { size: 14, color: K.v, align: 'right' });
        fade(ctx, 0.3 + 0.7 * p.zero, () => {
          area(ctx, G5, x => 3 * (x - 0.5), 0, 1, K.U, 0.18 * p.zero);
          graph(ctx, G5, x => 3 * (x - 0.5), 0, 1, K.U, { dash: [5, 4], width: 2 });
          tx(ctx, '3g', G5.X(0.98), G5.Y(1.75), { size: 14, color: K.U, align: 'right' });
        });
        area(ctx, G5, x => x - 0.5, 0.5, 1, K.s, 0.35); area(ctx, G5, x => x - 0.5, 0, 0.5, K.bad, 0.35);
        graph(ctx, G5, x => x - 0.5, 0, 1, K.w);
        tx(ctx, 'g = x - 1/2', G5.X(0.05), G5.Y(1.0), { ...L14, color: K.w });
        tx(ctx, '∫ 2x = 1: f ∈ U_{1}', G4.x + 88, 324, { size: 14, color: K.v });
        tx(ctx, '∫ 0 = 0 ≠ 1: 0 ∉ U_{1}', G4.x + 88, 348, { size: 14, color: K.bad });
        tx(ctx, '∫ g = 1/8 - 1/8 = 0', G5.x + 88, 324, { size: 14, color: K.w });
        fade(ctx, 0.3 + 0.7 * p.zero, () => tx(ctx, '∫ 3g = 3 · 0 = 0', G5.x + 88, 348, { size: 14, color: K.U }));
        tx(ctx, 'a subspace contains 0, which forces b = ∫ 0 = 0', x0 + 207, 394, { ...S13, color: K.hi });
        fade(ctx, 0.3 + 0.7 * p.zero, () => tx(ctx, 'and for b = 0 linearity of ∫ keeps sums and multiples', x0 + 207, 420, { ...S13, color: K.s }));
      });
    }, { b: 0, grow: 1, v: 0, sum: 1, zero: 1 });
    const n = F.note(s, 'And stay preserved under u + w and a·u → both are 2D subspaces of F^{3}.');
    s.step('1C.1(a,d): Homogeneous linear constraints x<sub>1</sub>+2x<sub>2</sub>+3x<sub>3</sub> = 0 and x<sub>1</sub> − 5x<sub>3</sub> = 0 contain (0, 0, 0)', t => {
      t.set(L, { grow: 0 }); t.to(L, { grow: 1 }, { dur: 1.1 });
      F.say(t, n, 'And stay preserved under u + w and a·u → both are 2D subspaces of F^{3}.');
    });
    s.step('1C.1(b,c): x<sub>1</sub>+2x<sub>2</sub>+3x<sub>3</sub> = 4 misses (0,0,0); x<sub>1</sub> x<sub>2</sub> x<sub>3</sub> = 0 contains (1,1,0) & (0,0,1)', t => {
      t.to(L, { b: 1 }, { dur: 1 });
      F.say(t, n, 'Yet their sum (1, 1, 1) has product 1 ≠ 0 → neither (b) nor (c) is a subspace of F^{3}.');
    });
    s.step("1C.2 verifies 1.35(a-e): b ≠ 0 shifts hyperplanes & f′(2)=b off the zero vector;", t => {
      t.to(L, { v: 1 }, { dur: 1 });
      F.say(t, n, 'Continuity, differentiability, and lim_{k→∞} z_{k} = 0 all hold for 0 and survive sums and scalar multiples.');
    });
    s.step("1C.3: U = {f diffble on (−4,4) : f′(−1) = 3 f(2)} contains 0 (0 = 3·0)", t => {
      t.set(L, { sum: 0 }); t.to(L, { v: 2 }, { dur: 1 }); t.then(); t.to(L, { sum: 1 }, { dur: 0.7 });
      F.say(t, n, "(f+g)′(−1) = f′(−1)+g′(−1) = 3(f(2)+g(2)) and (af)′(−1) = a f′(−1) = 3(af)(2), so U is a subspace.");
    });
    s.step('1C.4: If U<sub>b</sub> = {f ∈ C[0,1] : ∫<sub>0</sub><sup>1</sup> f = b} is a subspace, 0 ∈ U<sub>b</sub> forces b = ∫<sub>0</sub><sup>1</sup> 0 = 0', t => {
      t.set(L, { zero: 0 }); t.to(L, { v: 3 }, { dur: 1 }); t.then(); t.to(L, { zero: 1 }, { dur: 0.7 });
      F.say(t, n, 'Conversely when b = 0, integral linearity int(f+g) = 0+0 and int(af) = a·0 = 0 makes U_{0} a subspace.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 1C.5-1C.6
  (function () {
    if (!document.getElementById('s-1c5-1c6-field-sensitivity-r-vs-c')) return;
    const s = new Scene('#s-1c5-1c6-field-sensitivity-r-vs-c');
    F.title(s, 'Exercises 1C.5-1C.6: the scalar field F decides whether a subset is a subspace');
    const Z1 = plane({ x: 44, y: 96, w: 262, h: 150, xr: [-1.7, 1.8], yr: [-0.5, 1.5] });
    const Z2 = plane({ x: 44, y: 290, w: 262, h: 110, xr: [-1.7, 1.8], yr: [-0.7, 0.9], ticks: { x: [1] } });
    const T = plane({ x: 350, y: 84, w: 262, h: 226, xr: [-1.7, 1.7], yr: [-4.2, 4.2], equal: false, ticks: { x: [-1, 1], y: [-4, 4] } });
    const B = plane({ x: 650, y: 80, w: 268, h: 240, xr: [-1.6, 2.45], yr: [-1.95, 1.95] });
    const r3 = Math.sqrt(3) / 2, om = [-0.5, r3], om2 = [-0.5, -r3];
    const L = F.layer(s, (ctx, p) => {
      // ---- 1C.5
      fade(ctx, 0.55 + 0.45 * p.A, () => {
        panel(ctx, 30, 52, 290, 418, { title: '1C.5: is R^{2} a subspace of C^{2}?', color: K.bad });
        Z1.draw(ctx); Z2.draw(ctx);
        tx(ctx, 'first coordinate z_{1} ∈ C', 175, 262, { ...S13, color: C.GREY_B });
        tx(ctx, 'second coordinate z_{2} ∈ C', 175, 414, { ...S13, color: C.GREY_B });
        for (const Z of [Z1, Z2]) seg(ctx, Z.x, Z.Y(0), Z.x + Z.w, Z.Y(0), K.s, { width: 4 });
        tx(ctx, 'R', Z1.x + 6, Z1.Y(0) - 12, { size: 15, color: K.s, align: 'left' });
        vec(ctx, Z1.X(0), Z1.Y(0), Z1.X(1), Z1.Y(0), K.v, { width: 3.2 });
        dot(ctx, Z2.X(0), Z2.Y(0), K.v, 5.5);
        tx(ctx, 'u = (1, 0)', Z1.X(1) + 4, Z1.Y(0) + 18, { ...L14, color: K.v });
        vec(ctx, Z1.X(0), Z1.Y(0), Z1.X(0), Z1.Y(1), K.bad, { u: p.rot, width: 3.2 });
        ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 2; ctx.beginPath();
        ctx.arc(Z1.X(0), Z1.Y(0), Z1.k * 0.62, 0, -Math.PI / 2 * p.rot, true); ctx.stroke(); ctx.restore();
        fade(ctx, (p.rot - 0.6) * 2.5, () => {
          tx(ctx, '× i', Z1.X(0.5), Z1.Y(0.62), { size: 15, color: K.s, align: 'left' });
          tx(ctx, 'iu = (i, 0)', Z1.X(0) - 8, Z1.Y(1.15), { size: 14, color: K.bad, align: 'right' });
          tx(ctx, 'i ∉ R ⇒ iu ∉ R^{2}', 175, 446, { size: 14, color: K.bad });
        });
      });
      // ---- 1C.6(a)
      fade(ctx, 0.55 + 0.45 * p.R, () => {
        panel(ctx, 335, 52, 290, 418, { title: '1C.6(a): a^{3} = b^{3} over R', color: K.s });
        T.draw(ctx);
        graph(ctx, T, x => x * x * x, -1.7, 1.7, C.ORANGE, { width: 2.6 });
        tx(ctx, 'y = t^{3}', T.X(1.3), T.Y(3.6), { size: 14, color: C.ORANGE, align: 'right' });
        const yb = 1.2 ** 3;
        seg(ctx, T.x, T.Y(yb), T.x + T.w, T.Y(yb), K.s, { dash: [5, 4], width: 1.6 });
        seg(ctx, T.X(1.2), T.Y(yb), T.X(1.2), T.Y(0), K.s, { dash: [3, 3], width: 1.4 });
        dot(ctx, T.X(1.2), T.Y(yb), K.hi, 5.5);
        tx(ctx, 'height b^{3}: one crossing', T.X(-1.65), T.Y(yb) - 13, { ...S13, align: 'left', color: K.s });
        tx(ctx, 't = b', T.X(1.2) + 6, T.Y(0) + 14, { ...L14, color: K.hi });
        fade(ctx, 1, () => {
          tx(ctx, 'strictly increasing, so a^{3} = b^{3} gives a = b', 480, 336, { ...S13, color: C.GREY_A });
          tx(ctx, 'U = {(a, a, c) : a, c ∈ R}', 480, 362, { size: 14.5, color: K.U });
          F.slots(ctx, 410, 380, ['a', 'a', 'c'], { cw: 42, ch: 32, color: i => (i < 2 ? K.U : C.GREY_B) });
          tx(ctx, 'a plane through 0: a subspace of R^{3}', 480, 440, { ...S13, color: K.s });
        });
      });
      // ---- 1C.6(b): the b coordinate in C
      fade(ctx, 0.55 + 0.45 * Math.max(p.Cf, p.uw, p.sum), () => {
        panel(ctx, 640, 52, 290, 418, { title: '1C.6(b): a^{3} = b^{3} over C', color: K.bad });
        B.draw(ctx);
        tx(ctx, 'the b-plane', B.x + B.w - 4, B.y + 12, { ...S13, color: C.GREY_B, align: 'right' });
        ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.3; ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.arc(B.X(0), B.Y(0), B.k, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
        fade(ctx, 0.3 + 0.7 * p.Cf, () => {
          for (const [q, lab, dx, dy] of [[[1, 0], '1', 8, -12], [om, 'ω', -10, -8], [om2, 'ω^{2}', -10, 8]]) {
            dot(ctx, B.X(q[0]), B.Y(q[1]), K.e, 5.5);
            tx(ctx, lab, B.X(q[0]) + dx, B.Y(q[1]) + dy, { size: 15, color: K.e, align: dx > 0 ? 'left' : 'right' });
          }
        });
        fade(ctx, p.Cf, () => {
          tx(ctx, 'a = 1: b ∈ {1, ω, ω^{2}}', 785, 336, { size: 14, color: K.e });
          tx(ctx, 'U: b = a, b = ωa, b = ω^{2}a', 785, 358, { size: 14, color: K.e });
        });
        fade(ctx, p.uw, () => {
          vec(ctx, B.X(0), B.Y(0), B.X(1), B.Y(0), K.v, { width: 2.6 });
          vec(ctx, B.X(0), B.Y(0), B.X(om[0]), B.Y(om[1]), K.w, { width: 2.6 });
          tx(ctx, 'u = (1, 1, 0),', 782, 386, { size: 14, color: K.v, align: 'right' });
          tx(ctx, 'w = (1, ω, 0)', 790, 386, { size: 14, color: K.w, align: 'left' });
          tx(ctx, 'both in U (a = 1)', 785, 408, { ...S13, color: C.GREY_A });
        });
        fade(ctx, p.sum, () => {
          for (const [q, lab, dx, dy] of [[[2, 0], '2', 0, -15], [[2 * om[0], 2 * om[1]], '2ω', 10, 0], [[2 * om2[0], 2 * om2[1]], '2ω^{2}', 10, 0]]) {
            dot(ctx, B.X(q[0]), B.Y(q[1]), K.e, 5.5, { hollow: true });
            tx(ctx, lab, B.X(q[0]) + dx, B.Y(q[1]) + dy, { size: 14, color: K.e, align: dx ? 'left' : 'center' });
          }
          seg(ctx, B.X(1), B.Y(0), B.X(0.5), B.Y(r3), K.w, { dash: [4, 4], width: 1.4 });
          seg(ctx, B.X(om[0]), B.Y(om[1]), B.X(0.5), B.Y(r3), K.v, { dash: [4, 4], width: 1.4 });
          vec(ctx, B.X(0), B.Y(0), B.X(0.5), B.Y(r3), K.hi, { u: p.sum, width: 3 });
          tx(ctx, '1 + ω', B.X(0.5) + 8, B.Y(r3) - 10, { size: 14, color: K.hi, align: 'left' });
          tx(ctx, 'u + w = (2, 1 + ω, 0): 2^{3} = 8, (1 + ω)^{3} = -1', 785, 434, { size: 13.5, color: K.hi });
          tx(ctx, 'a = 2, b = 1 + ω ∉ {2, 2ω, 2ω^{2}}', 785, 456, { size: 13.5, color: K.bad });
        });
      });
    }, { A: 1, rot: 1, R: 0, Cf: 0, uw: 0, sum: 0 });
    const n = F.note(s, 'Pick u = (1, 0) in R^{2} and scalar a = i in C → a·u = (i, 0) is not in R^{2}, so R^{2} is not a subspace of C^{2}.');
    s.step('1C.5: C<sup>2</sup> is given as a complex vector space (so scalar closure requires all a ∈ C)', t => {
      t.set(L, { rot: 0 }); t.to(L, { rot: 1 }, { dur: 1.1 });
      F.say(t, n, 'Pick u = (1, 0) in R^{2} and scalar a = i in C → a·u = (i, 0) is not in R^{2}, so R^{2} is not a subspace of C^{2}.');
    });
    s.step('1C.6(a) Over F = R: real function t → t<sup>3</sup> is strictly increasing on (-∞, ∞)', t => {
      t.to(L, { A: 0, R: 1 }, { dur: 0.9 });
      F.say(t, n, 'Therefore a^{3} = b^{3} in R iff a = b, reducing U to the plane {(a, a, c) : a, c ∈ R}, a subspace of R^{3}.');
    });
    s.step('1C.6(b) Over F = C: a<sup>3</sup> − b<sup>3</sup> = (a − b)(a − ω b)(a − ω<sup>2</sup> b) where ω = (−1 + √(3)i)/2', t => {
      t.to(L, { R: 0, Cf: 1 }, { dur: 0.9 });
      F.say(t, n, 'Over C^{3}, U is the union of three distinct complex planes: b = a, b = ω·a, and b = ω^{2}*a.');
    });
    s.step("Explicit 1C.6(b) counterexample using 1A.7's cube root of unity ω:", t => {
      t.to(L, { uw: 1 }, { dur: 0.9 });
      F.say(t, n, 'u = (1, 1, 0) has 1^{3} = 1^{3}, and w = (1, ω, 0) has 1^{3} = 1 = ω^{3}, so both u and w lie in U.');
    });
    s.step('Sum u + w = (2, 1 + ω, 0): its first coordinate cubed is 2<sup>3</sup> = 8, while (1 + ω)<sup>3</sup> = (−ω<sup>2</sup>)<sup>3</sup> = −ω<sup>6</sup> = −1 ≠ 8, so U fails closure under addition.', t => {
      t.to(L, { sum: 1 }, { dur: 1.1 });
      F.say(t, n, '');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 1C.7-1C.9
  (function () {
    if (!document.getElementById('s-1c7-1c9-partial-closure-traps')) return;
    const s = new Scene('#s-1c7-1c9-partial-closure-traps');
    F.title(s, 'Exercises 1C.7-1C.9: closed under some operations, still not subspaces');
    const ZP = plane({ x: 42, y: 84, w: 266, h: 250, xr: [-2.5, 3.4], yr: [-2.6, 2.9] });
    const XP = plane({ x: 347, y: 84, w: 266, h: 250, xr: [-2.7, 2.7], yr: [-2.6, 2.9], ticks: { x: [1, 2], y: [1, 2] } });
    const fP = plane({ x: 660, y: 106, w: 260, h: 62, xr: [-2.6, 2.6], yr: [-1.2, 1.2], equal: false, grid: false });
    const gP = plane({ x: 660, y: 192, w: 260, h: 62, xr: [-2.6, 2.6], yr: [-1.2, 1.2], equal: false, grid: false });
    const hP = plane({ x: 660, y: 282, w: 260, h: 110, xr: [-2.6, 2.6], yr: [-2.2, 2.3], equal: false, grid: false, ticks: { x: [-2, -1, 1, 2] } });
    const fq = x => Math.cos(2 * Math.PI * x), gq = x => Math.cos(2 * Math.PI * Math.SQRT2 * x);
    const L = F.layer(s, (ctx, p) => {
      // ---- 1C.7: Z^2
      fade(ctx, 0.55 + 0.45 * p.Z, () => {
        panel(ctx, 30, 52, 290, 418, { title: '1C.7: U = Z^{2} inside R^{2}', color: K.bad });
        ZP.draw(ctx);
        for (let m = -2; m <= 3; m++) for (let k = -2; k <= 2; k++) dot(ctx, ZP.X(m), ZP.Y(k), C.GREY_A, 3.2);
        vec(ctx, ZP.X(0), ZP.Y(0), ZP.X(1), ZP.Y(0), K.v, { width: 3 });
        vec(ctx, ZP.X(0), ZP.Y(0), ZP.X(1), ZP.Y(2), K.w, { width: 2.6 });
        vec(ctx, ZP.X(0), ZP.Y(0), ZP.X(-1), ZP.Y(-2), K.w, { width: 2, dash: [5, 4] });
        seg(ctx, ZP.X(1), ZP.Y(0), ZP.X(2), ZP.Y(2), K.w, { dash: [3, 4], width: 1.3 });
        vec(ctx, ZP.X(0), ZP.Y(0), ZP.X(2), ZP.Y(2), K.hi, { width: 2.6 });
        tx(ctx, 'u', ZP.X(1) + 4, ZP.Y(0) + 17, { size: 15, color: K.v });
        tx(ctx, 'w', ZP.X(1) - 12, ZP.Y(2) - 6, { size: 15, color: K.w });
        tx(ctx, 'u + w', ZP.X(2) + 6, ZP.Y(2) - 12, { size: 14, color: K.hi, align: 'left' });
        tx(ctx, '-w', ZP.X(-1) - 8, ZP.Y(-2) + 4, { size: 14, color: K.w, align: 'right' });
        tx(ctx, 'u = (1, 0), w = (1, 2), u + w = (2, 2)', 175, 352, { size: 14, color: C.GREY_A });
        tx(ctx, '-w = (-1, -2): sums and negatives stay', 175, 376, { ...S13, color: K.s });
        fade(ctx, p.half, () => {
          for (const xv of [0.5, Math.SQRT2]) { dot(ctx, ZP.X(xv), ZP.Y(0), K.bad, 6, { hollow: true }); }
          tx(ctx, '½u', ZP.X(0.5), ZP.Y(0) + 20, { size: 15, color: K.bad });
          tx(ctx, '√2u', ZP.X(Math.SQRT2) + 2, ZP.Y(0) - 17, { size: 15, color: K.bad, align: 'left' });
          tx(ctx, '½u = (1/2, 0) ∉ Z^{2}', 175, 410, { size: 14.5, color: K.bad });
          tx(ctx, 'no closure under real scalars', 175, 434, { ...S13, color: K.bad });
        });
      });
      // ---- 1C.8: the two axes
      fade(ctx, 0.55 + 0.45 * Math.max(p.X, p.sum), () => {
        panel(ctx, 335, 52, 290, 418, { title: '1C.8: U = {(x, y) : xy = 0}', color: K.bad });
        XP.draw(ctx);
        seg(ctx, XP.x, XP.Y(0), XP.x + XP.w, XP.Y(0), K.U, { width: 4.5 });
        seg(ctx, XP.X(0), XP.y, XP.X(0), XP.y + XP.h, K.U, { width: 4.5 });
        tx(ctx, 'U = x-axis ∪ y-axis', 480, 352, { ...S13, color: K.U });
        fade(ctx, p.X, () => {
          vec(ctx, XP.X(0), XP.Y(0) - 7, XP.X(2), XP.Y(0) - 7, K.s, { width: 2.2, head: 9 });
          vec(ctx, XP.X(0), XP.Y(0) + 7, XP.X(-1.5), XP.Y(0) + 7, K.s, { width: 2.2, head: 9 });
          vec(ctx, XP.X(0) + 7, XP.Y(0), XP.X(0) + 7, XP.Y(-2), K.s, { width: 2.2, head: 9 });
          tx(ctx, '2(1, 0)', XP.X(2), XP.Y(0) - 22, { size: 14, color: K.s });
          tx(ctx, '-1.5(1, 0)', XP.X(-1.5), XP.Y(0) + 24, { size: 14, color: K.s });
          tx(ctx, '-2(0, 1)', XP.X(0) + 14, XP.Y(-2) + 4, { ...L14, color: K.s });
          tx(ctx, '(ax)(ay) = a^{2}(xy) = 0', 480, 376, { size: 14, color: K.s });
        });
        vec(ctx, XP.X(0), XP.Y(0), XP.X(1), XP.Y(0), K.v, { width: 3 });
        vec(ctx, XP.X(0), XP.Y(0), XP.X(0), XP.Y(1), K.w, { width: 3 });
        fade(ctx, p.sum, () => {
          seg(ctx, XP.X(1), XP.Y(0), XP.X(1), XP.Y(1), K.w, { dash: [4, 4], width: 1.4 });
          seg(ctx, XP.X(0), XP.Y(1), XP.X(1), XP.Y(1), K.v, { dash: [4, 4], width: 1.4 });
          dot(ctx, XP.X(1), XP.Y(1), K.bad, 6.5);
          tx(ctx, '(1, 1)', XP.X(1) + 9, XP.Y(1) - 10, { size: 15, color: K.bad, align: 'left' });
          tx(ctx, '(1, 0) + (0, 1) = (1, 1), 1 · 1 = 1 ≠ 0', 480, 410, { size: 14, color: K.bad });
          tx(ctx, 'closed under scaling, not under +', 480, 434, { ...S13, color: K.bad });
        });
      });
      // ---- 1C.9: periodic functions
      fade(ctx, 0.55 + 0.45 * p.per, () => {
        panel(ctx, 640, 52, 290, 418, { title: '1C.9: periodic functions R -> R', color: K.bad });
        for (const [P, fn, col, lab] of [[fP, fq, K.v, 'f = cos(2πx), period 1'], [gP, gq, K.w, 'g = cos(2π√2x), period 1/√2']]) {
          seg(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), C.GREY_D, { width: 1 });
          graph(ctx, P, fn, -2.6, 2.6, col, { width: 2 });
          tx(ctx, lab, P.x + P.w / 2, P.y - 6, { ...S13, color: col });
        }
        seg(ctx, hP.x, hP.Y(0), hP.x + hP.w, hP.Y(0), C.GREY_D, { width: 1 });
        hP.draw(ctx);
        seg(ctx, hP.x, hP.Y(2), hP.x + hP.w, hP.Y(2), C.GREY_C, { dash: [4, 4], width: 1.2 });
        tx(ctx, 'f + g', hP.x + hP.w, hP.y - 12, { size: 14, color: K.hi, align: 'right' });
        tx(ctx, '2', hP.x - 6, hP.Y(2), { size: 13, color: C.GREY_C, align: 'right' });
        graph(ctx, hP, x => fq(x) + gq(x), -2.6, 2.6, K.hi, { width: 2.2, n: 400 });
        fade(ctx, p.per, () => {
          dot(ctx, hP.X(0), hP.Y(2), K.s, 6);
          for (const xv of [-2, -1, 1, 2]) dot(ctx, hP.X(xv), hP.Y(fq(xv) + gq(xv)), K.bad, 4.5, { hollow: true });
          tx(ctx, 'f + g = 2 needs x ∈ Z and √2x ∈ Z,', 785, 418, { size: 14, font: 'sans', color: K.hi });
          tx(ctx, 'so only at x = 0: f + g has no period', 785, 442, { size: 14, font: 'sans', color: K.bad });
        });
      });
    }, { Z: 1, half: 0, X: 0, sum: 0, per: 0 });
    const n = F.note(s, 'Z^{2} is nonempty ((0,0) in Z^{2}) and closed under vector addition and additive inverses.');
    s.step('1C.7 Counterexample: U = Z<sup>2</sup> = {(m, n) : m, n ∈ Z} ⊆ R<sup>2</sup>', t => {
      F.say(t, n, 'Z^{2} is nonempty ((0,0) in Z^{2}) and closed under vector addition and additive inverses.');
    });
    s.step('Yet for u = (1, 0) in Z<sup>2</sup> and scalar a = 1/2 (or √(2)) in R, a·u = (1/2, 0) is not in Z<sup>2</sup>', t => {
      t.to(L, { half: 1 }, { dur: 0.8 });
      F.say(t, n, 'So closure under addition and inverses does not imply closure under real scalar multiplication.');
    });
    s.step('1C.8 Example: U = {(x, y) in R<sup>2</sup> : x·y = 0} (union of x-axis and y-axis)', t => {
      t.to(L, { Z: 0, X: 1 }, { dur: 0.9 });
      F.say(t, n, 'For any a ∈ R and (x,y) in U, (ax)(ay) = a^{2}(xy) = 0 → U is closed under scalar multiplication.');
    });
    s.step('Yet (1, 0) in U and (0, 1) in U sum to (1, 1) with 1·1 = 1 ≠ 0 → not a subspace', t => {
      t.to(L, { X: 0.35, sum: 1 }, { dur: 0.9 });
      F.say(t, n, '(The quadrant {(x,y): x≥0, y≥0} fails −1 scaling; xy = 0 passes all scalings but fails addition.)');
    });
    s.step('1C.9 Periodic functions on R: f(x) = cos(2·π·x) has period 1 and g(x) = cos(2·π·√(2)·x) has period 1/√(2)', t => {
      t.to(L, { sum: 0.3, X: 0, per: 1 }, { dur: 0.9 });
      F.say(t, n, 'Peak f(x)+g(x) = 2 occurs only when x ∈ Z and √(2)·x in Z → x = 0, so f + g has no period p > 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 1C.10-1C.11
  (function () {
    if (!document.getElementById('s-1c10-1c11-arbitrary-intersections')) return;
    const s = new Scene('#s-1c10-1c11-arbitrary-intersections');
    F.title(s, 'Exercises 1C.10-1C.11: any intersection of subspaces is a subspace');
    const Q = proj3(262, 270, 50);
    // V_i = span{(cos θ, sin θ, 0), (0, 0, 1)}: planes that all contain the x_3-axis.
    const ths = [0.15, 1.15, 2.2], cols = [K.U, C.PURPLE, C.MAROON_A];
    const pages = ths.map(th => patch([Math.cos(th), Math.sin(th), 0], [0, 0, 1], 2.5, 2.2).map(q => Q(...q)));
    const top = Q(0, 0, 2.6), bot = Q(0, 0, -2.6), O = Q(0, 0, 0);
    const u = 1, w = -1.6, a = 2;
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 52, 480, 418, { title: 'Planes V_{1}, V_{2}, V_{3}, ... in R^{3} sharing one line', color: K.U });
      pages.forEach((pg, i) => fade(ctx, i < 2 ? 1 : p.more, () => {
        poly(ctx, pg, cols[i], { fillAlpha: 0.1, dash: i < 2 ? [] : [6, 4] });
        const lp = i === 0 ? Q(2.4 * Math.cos(ths[0]), 2.4 * Math.sin(ths[0]), -1.7) : null;
        if (lp) tx(ctx, 'V_{1}', lp[0] - 10, lp[1], { size: 16, color: cols[i], align: 'right' });
        else tx(ctx, `V_{${i + 1}}`, pg[0][0] + (i === 2 ? -14 : 8), pg[0][1] + (i === 2 ? 4 : -6), { size: 16, color: cols[i], align: i === 2 ? 'right' : 'left' });
      }));
      seg(ctx, ...bot, ...top, K.hi, { width: 4 });
      tx(ctx, '∩ V_{i}', top[0] + 10, top[1] + 6, { size: 16, color: K.hi, align: 'left' });
      fade(ctx, p.more, () => tx(ctx, 'more planes: any index set I', 400, 452, { ...S13, color: C.GREY_B }));
      fade(ctx, p.zero, () => { dot(ctx, ...O, K.s, 7); tx(ctx, '0', O[0] - 44, O[1] + 4, { size: 16, color: K.s, align: 'right' }); });
      const X0 = O[0];
      fade(ctx, p.uw, () => {
        vec(ctx, X0 + 9, O[1], X0 + 9, Q(0, 0, u)[1], K.v, { width: 3, head: 9 });
        vec(ctx, X0 - 9, O[1], X0 - 9, Q(0, 0, w)[1], K.w, { width: 3, head: 9 });
        tx(ctx, 'u', X0 + 18, Q(0, 0, u)[1] + 6, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'w', X0 - 18, Q(0, 0, w)[1] - 6, { size: 15, color: K.w, align: 'right' });
      });
      fade(ctx, p.sum, () => {
        vec(ctx, X0 + 24, O[1], X0 + 24, Q(0, 0, u)[1], K.v, { width: 1.8, head: 7, dash: [4, 3] });
        vec(ctx, X0 + 24, Q(0, 0, u)[1], X0 + 24, Q(0, 0, u + w)[1], K.w, { width: 1.8, head: 7, dash: [4, 3] });
        vec(ctx, X0 + 36, O[1], X0 + 36, Q(0, 0, u + w)[1], K.hi, { width: 3, head: 9, u: p.sum });
        tx(ctx, 'u + w', X0 + 46, Q(0, 0, u + w)[1] + 4, { size: 15, color: K.hi, align: 'left' });
      });
      fade(ctx, p.sc, () => {
        vec(ctx, X0 - 26, O[1], X0 - 26, Q(0, 0, a * u)[1], K.s, { width: 3, head: 9, u: p.sc });
        tx(ctx, '2u', X0 - 36, Q(0, 0, a * u)[1] + 8, { size: 15, color: K.s, align: 'right' });
      });
      // ---- right: the three checks of Result 1.34
      const x0 = 525, lx = x0 + 22, ix = x0 + 40, ev = [[' for every ', 's'], ['i', 'm']];
      panel(ctx, x0, 52, 405, 418, { title: 'Result 1.34 for U = ∩_{i ∈ I} V_{i}', color: C.GREY_C });
      fade(ctx, 0.5 + 0.5 * p.more, () => {
        mix(ctx, lx, 104, [['I = {1, 2}: V_{1} ∩ V_{2}', 'm'], ['   (1C.10)', 's']], C.GREY_A);
        mix(ctx, lx, 128, [['any ', 's'], ['I: ∩_{i ∈ I} V_{i}', 'm'], ['   (1C.11)', 's']], C.GREY_A);
      });
      fade(ctx, 0.3 + 0.7 * p.zero, () => {
        mix(ctx, lx, 168, [['1.  ', 's'], ['0 ∈ V_{i}', 'm'], ...ev], K.s);
        mix(ctx, ix, 194, [['⇒ 0 ∈ ∩ V_{i}', 'm']], C.GREY_A);
        if (p.zero > 0.5) mark(ctx, x0 + 378, 181, true);
      });
      fade(ctx, 0.3 + 0.7 * p.uw, () => {
        mix(ctx, lx, 236, [['2.  ', 's'], ['u, w ∈ V_{i}', 'm'], ...ev], K.U);
        mix(ctx, ix, 262, [['⇒ u + w ∈ V_{i}', 'm'], ...ev], C.GREY_A);
      });
      fade(ctx, 0.3 + 0.7 * p.sum, () => {
        mix(ctx, ix, 288, [['⇒ u + w ∈ ∩ V_{i}', 'm']], K.hi);
        if (p.sum > 0.5) mark(ctx, x0 + 378, 262, true);
      });
      fade(ctx, 0.3 + 0.7 * p.sc, () => {
        mix(ctx, lx, 330, [['3.  ', 's'], ['a ∈ F, u ∈ V_{i}', 'm'], ...ev], K.v);
        mix(ctx, ix, 356, [['⇒ au ∈ V_{i}', 'm'], ...ev], C.GREY_A);
        mix(ctx, ix, 382, [['⇒ au ∈ ∩ V_{i}', 'm']], K.s);
        if (p.sc > 0.5) mark(ctx, x0 + 378, 356, true);
      });
      fade(ctx, p.sc, () => {
        mix(ctx, lx, 418, [['so ', 's'], ['∩ V_{i}', 'm'], [' is a subspace of ', 's'], ['V', 'm']], K.hi, 15);
        tx(ctx, 'a span is the ∩ of all subspaces containing the list', x0 + 202, 446, { size: 13, font: 'sans', color: C.GREY_B });
      });
    }, { more: 1, zero: 0, uw: 0, sum: 0, sc: 0 });
    const n = F.note(s, '(For the empty index set I = {}, the intersection taken inside V is V itself, also a subspace.)');
    s.step("1C.10 is the 2-subspace special case I = {1, 2} of 1C.11's arbitrary collection {V<sub>i</sub>}<sub>i in I</sub>", t => {
      t.set(L, { more: 0 }); t.to(L, { more: 1 }, { dur: 1 });
      F.say(t, n, '(For the empty index set I = {}, the intersection taken inside V is V itself, also a subspace.)');
    });
    s.step('Check 1 of Result 1.34 (0 ∈ U): because each V<sub>i</sub> is a subspace of V, 0 ∈ V<sub>i</sub> for every i', t => {
      t.to(L, { zero: 1 }, { dur: 0.7 });
      F.say(t, n, 'By definition of set intersection, 0 belongs to cap_{i in I} V_{i}.');
    });
    s.step('Check 2 (Closed under addition): let u, w in cap<sub>i in I</sub> V<sub>i</sub>', t => {
      t.to(L, { uw: 1 }, { dur: 0.8 });
      F.say(t, n, 'Then for every i ∈ I, u ∈ V_{i} and w ∈ V_{i}; since V_{i} is a subspace, u + w ∈ V_{i}.');
    });
    s.step('Hence u + w belongs to cap<sub>i in I</sub> V<sub>i</sub>', t => {
      t.to(L, { sum: 1 }, { dur: 0.9 });
      F.say(t, n, 'Check 3 (Closed under scalar multiplication): let a ∈ F and u in cap_{i in I} V_{i}.');
    });
    s.step('For every i ∈ I, u ∈ V<sub>i</sub> implies a·u in V<sub>i</sub> → hence a·u in cap<sub>i in I</sub> V<sub>i</sub>', t => {
      t.to(L, { sc: 1 }, { dur: 0.9 });
      F.say(t, n, 'By Result 1.34, cap_{i in I} V_{i} is a subspace of V (so a span is the ∩ of all subspaces containing the list).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 1C.12
  (function () {
    if (!document.getElementById('s-1c12-two-subspace-union')) return;
    const s = new Scene('#s-1c12-two-subspace-union');
    F.title(s, 'Exercise 1C.12: U_{1} ∪ U_{2} is a subspace exactly when one contains the other');
    const Q = proj3(270, 280, 52);
    const pl = patch([1, 0, 0], [0, 1, 0], 2.6, 2.8).map(q => Q(...q));
    const dir1 = norm3([1, 1.2, 0]);
    const l1a = Q(...mul3(-3.2, dir1)), l1b = Q(...mul3(3.2, dir1));
    const P = plane({ x: 44, y: 76, w: 456, h: 384, xr: [-3, 3.6], yr: [-2.4, 3.4], ticks: { x: [1, 2, 3], y: [1, 2, 3] } });
    const u = [2, 1], w = [-0.8, 1.8], uw = [1.2, 2.8];
    const line = (ctx, d, col) => { const k = 5; ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); seg(ctx, P.X(-k * d[0]), P.Y(-k * d[1]), P.X(k * d[0]), P.Y(k * d[1]), col, { width: 4 }); ctx.restore(); };
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 52, 484, 418, { color: C.GREY_D });
      // view 0: U_1 (a line) inside U_2 (a plane) in R^3
      fade(ctx, 1 - p.v, () => {
        tx(ctx, 'In R^{3}: U_{1} is a line inside the plane U_{2}', 272, 76, { size: 14.5, font: 'sans', bold: true, color: C.GREY_A });
        axes3(ctx, Q, [[-3.4, 3.6], [-3.4, 3.6], [-2, 2.4]]);
        poly(ctx, pl, K.w, { fillAlpha: 0.16 });
        tx(ctx, 'U_{2}', pl[1][0] - 10, pl[1][1] - 12, { size: 17, color: K.w, align: 'right' });
        seg(ctx, ...l1a, ...l1b, K.U, { width: 4 });
        tx(ctx, 'U_{1}', l1b[0] + 8, l1b[1] - 10, { size: 17, color: K.U, align: 'left' });
        mix(ctx, 120, 440, [['U_{1} ∪ U_{2} = U_{2}', 'm'], [', already a subspace', 's']], K.hi, 15);
      });
      // view 1: two lines in R^2, neither containing the other
      fade(ctx, p.v, () => {
        P.draw(ctx);
        line(ctx, u, K.U); line(ctx, w, K.w);
        tx(ctx, 'U_{1}', P.X(3.35), P.Y(1.675) + 18, { size: 17, color: K.U });
        tx(ctx, 'U_{2}', P.X(-1.42) - 12, P.Y(3.2), { size: 17, color: K.w, align: 'right' });
        fade(ctx, p.uw, () => {
          vec(ctx, P.X(0), P.Y(0), P.X(u[0]), P.Y(u[1]), K.v, { width: 3 });
          vec(ctx, P.X(0), P.Y(0), P.X(w[0]), P.Y(w[1]), K.w, { width: 3 });
          tx(ctx, 'u ∈ U_{1} \\ U_{2}', P.X(u[0]) + 8, P.Y(u[1]) + 14, { ...L14, color: K.v });
          tx(ctx, 'w ∈ U_{2} \\ U_{1}', P.X(w[0]) - 10, P.Y(w[1]) + 10, { size: 14, color: K.w, align: 'right' });
          fade(ctx, 1 - p.cases, () => {
            seg(ctx, P.X(u[0]), P.Y(u[1]), P.X(uw[0]), P.Y(uw[1]), K.w, { dash: [4, 4], width: 1.3 });
            seg(ctx, P.X(w[0]), P.Y(w[1]), P.X(uw[0]), P.Y(uw[1]), K.v, { dash: [4, 4], width: 1.3 });
          });
          vec(ctx, P.X(0), P.Y(0), P.X(uw[0]), P.Y(uw[1]), K.hi, { width: 3, u: p.uw });
          tx(ctx, 'u + w', P.X(uw[0]) + 10, P.Y(uw[1]) - 2, { ...L14, color: K.hi });
        });
        fade(ctx, p.cases, () => {
          vec(ctx, P.X(uw[0]) - 4, P.Y(uw[1]) + 2, P.X(w[0]) + 4, P.Y(w[1]) - 2, K.bad, { width: 2.2, dash: [6, 4], head: 9 });
          vec(ctx, P.X(uw[0]) + 3, P.Y(uw[1]) + 5, P.X(u[0]) + 1, P.Y(u[1]) - 6, K.bad, { width: 2.2, dash: [6, 4], head: 9 });
          tx(ctx, '-u', P.X(0.15), P.Y(2.55), { size: 15, color: K.bad });
          tx(ctx, '-w', P.X(1.85), P.Y(2.0), { size: 15, color: K.bad, align: 'left' });
        });
        fade(ctx, p.end, () => {
          ctx.save(); ctx.strokeStyle = K.bad; ctx.lineWidth = 2.4;
          ctx.beginPath(); ctx.arc(P.X(uw[0]), P.Y(uw[1]), 12, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
          tx(ctx, 'u + w is on neither line', P.X(1.0), P.Y(-1.7), { size: 14.5, font: 'sans', color: K.bad, align: 'left' });
        });
      });
      // ---- right: the proof, line by line
      const x0 = 530, lx = x0 + 18;
      panel(ctx, x0, 52, 400, 418, { title: 'The proof of 1C.12', color: C.GREY_C });
      const ix = lx + 34;
      const rows = [
        [1, K.s, lx, [['(⇐)  ', 's'], ['U_{1} ⊆ U_{2} ⇒ U_{1} ∪ U_{2} = U_{2}', 'm']], 104],
        [1, K.s, ix, [['U_{2} ⊆ U_{1} ⇒ U_{1} ∪ U_{2} = U_{1}', 'm']], 128],
        [p.v, C.GREY_A, lx, [['(⇒)  assume ', 's'], ['U_{1} ∪ U_{2}', 'm'], [' is a subspace,', 's']], 168],
        [p.v, C.GREY_A, ix, [['but ', 's'], ['U_{1} ⊄ U_{2}', 'm'], [' and ', 's'], ['U_{2} ⊄ U_{1}', 'm']], 192],
        [p.uw, K.v, lx, [['pick ', 's'], ['u ∈ U_{1} \\ U_{2}', 'm'], [' and ', 's'], ['w ∈ U_{2} \\ U_{1}', 'm']], 232],
        [p.uw, K.hi, lx, [['u + w ∈ U_{1} ∪ U_{2}', 'm'], [', so in ', 's'], ['U_{1}', 'm'], [' or in ', 's'], ['U_{2}', 'm']], 256],
        [p.cases, K.bad, lx, [['A:  ', 's'], ['u + w ∈ U_{1} ⇒ w = (u + w) + (-u) ∈ U_{1}', 'm']], 296],
        [p.cases, K.bad, lx, [['B:  ', 's'], ['u + w ∈ U_{2} ⇒ u = (u + w) + (-w) ∈ U_{2}', 'm']], 320],
        [p.end, K.hi, lx, [['both contradict the choice of ', 's'], ['u, w', 'm'], [',', 's']], 360],
        [p.end, K.hi, lx, [['so ', 's'], ['U_{1} ⊆ U_{2}', 'm'], [' or ', 's'], ['U_{2} ⊆ U_{1}', 'm']], 384]
      ];
      rows.forEach(([a1, col, x, segs, y]) => fade(ctx, 0.25 + 0.75 * a1, () => mix(ctx, x, y, segs, col)));
      fade(ctx, p.end, () => tx(ctx, 'no field facts used: true over F_{2} as well', x0 + 200, 432, { ...S13, color: C.GREY_B }));
    }, { v: 0, uw: 0, cases: 0, end: 0 });
    const n = F.note(s, 'Symmetrically, if U_{2} ⊆ U_{1} then U_{1} ∪ U_{2} = U_{1} (already a subspace).');
    s.step('Reverse direction (⇐): if U<sub>1</sub> ⊆ U<sub>2</sub> then U<sub>1</sub> ∪ U<sub>2</sub> = U<sub>2</sub> (already a subspace)', t => {
      F.say(t, n, 'Symmetrically, if U_{2} ⊆ U_{1} then U_{1} ∪ U_{2} = U_{1} (already a subspace).');
    });
    s.step('Forward direction (⇒) by contrapositive/contradiction: assume U<sub>1</sub> ∪ U<sub>2</sub> is a subspace, and suppose neither U<sub>1</sub> ⊆ U<sub>2</sub> nor U<sub>2</sub> ⊆ U<sub>1</sub>.', t => {
      t.to(L, { v: 1 }, { dur: 1 });
      F.say(t, n, '');
    });
    s.step('Then there exist vectors u ∈ U<sub>1</sub> ∖ U<sub>2</sub> and w ∈ U<sub>2</sub> ∖ U<sub>1</sub>', t => {
      t.to(L, { uw: 1 }, { dur: 1 });
      F.say(t, n, 'Both u and w lie in U_{1} ∪ U_{2}; since U_{1} ∪ U_{2} is closed under +, u + w lies in U_{1} or in U_{2}.');
    });
    s.step('Case A: if u + w ∈ U<sub>1</sub>, then since −u in U<sub>1</sub>, w = (u + w) + (−u) lies in U<sub>1</sub> (contradiction)', t => {
      t.to(L, { cases: 1 }, { dur: 0.9 });
      F.say(t, n, 'Case B: if u + w ∈ U_{2}, then since −w in U_{2}, u = (u + w) + (−w) lies in U_{2} (contradiction).');
    });
    s.step('Both cases contradict our choice of u, w → hence U<sub>1</sub> ⊆ U<sub>2</sub> or U<sub>2</sub> ⊆ U<sub>1</sub>', t => {
      t.to(L, { end: 1 }, { dur: 0.8 });
      F.say(t, n, '(Notice 1C.12 holds over every field, even F_{2}, unlike 3 subspaces in 1C.13).');
    });
    s.done();
  })();
})();
