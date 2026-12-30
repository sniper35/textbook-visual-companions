/* Axler, Linear Algebra Done Right 4e, ch05x9 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, eig: C.PINK, p: C.ORANGE, f: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 2.6 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 2.6 });
  }
  function ring(ctx, x, y, r, color) { dot(ctx, x, y, color, r, { hollow: true }); }
  // Lines of text: rows = [[str, color, extra opts], ...] starting at y0, dy apart.
  function rowsAt(ctx, rows, x, y0, dy, o = {}) {
    rows.forEach((r, i) => {
      if (!r) return;
      tx(ctx, r[0], x, y0 + i * dy, Object.assign({ size: 13.5, font: 'sans', color: r[1] || C.GREY_A }, o, r[2] || {}));
    });
  }
  // An arrow from the origin of plane P to the data point (a, b).
  const arr = (ctx, P, a, b, color, o = {}) => vec(ctx, P.X(0), P.Y(0), P.X(a), P.Y(b), color, Object.assign({ width: 2.8 }, o));
  // The line through the origin of P in direction (a, b), clipped to P.
  function line(ctx, P, a, b, color, o = {}) {
    clipP(ctx, P, () => seg(ctx, P.X(-20 * a), P.Y(-20 * b), P.X(20 * a), P.Y(20 * b), color, Object.assign({ width: 2 }, o)));
  }
  // A lightly filled rectangle (a highlight behind text or a block).
  function tint(ctx, x, y, w, h, color, a = 0.16) {
    ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore();
  }
  // An arc arrow around the origin of P at data radius R from angle a0 to a1 (radians, either way).
  function arcAround(ctx, P, R, a0, a1, color, o = {}) {
    const pt = a => [P.X(R * Math.cos(a)), P.Y(R * Math.sin(a))], n = 40, sg = Math.sign(a1 - a0), back = 0.22 * sg;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.8; ctx.beginPath();
    for (let i = 0; i <= n; i++) { const [x, y] = pt(a0 + (a1 - back - a0) * i / n); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }
    ctx.stroke(); ctx.restore();
    vec(ctx, ...pt(a1 - back), ...pt(a1), color, { width: o.width ?? 1.8, head: o.head ?? 8 });
  }
  // An emphasised panel: dim at 0.55 until its key k is 1.
  const emph = (ctx, k, fn) => fade(ctx, 0.55 + 0.45 * k, fn);

  // ---------------------------------------------------------------- Scene 1: 5E.1-5E.4
  (function () {
    if (!document.getElementById('s-5e1-5e4-unshared-subspaces-infinite-diag')) return;
    const s = new Scene('#s-5e1-5e4-unshared-subspaces-infinite-diag');
    F.title(s, 'Exercises 5E.1-5E.4: commuting operators, the subspaces they share, and a pair that does not commute');
    // 5E.1: the e1-e2 coordinate plane and the e3-e4 coordinate plane of F^4
    const PA = plane({ x: 24, y: 128, w: 136, h: 136, xr: [-0.5, 2.5], yr: [-0.5, 2.5] });
    const PB = plane({ x: 172, y: 128, w: 136, h: 136, xr: [-0.5, 3.5], yr: [-0.5, 3.5] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5E.1
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.U });
        tx(ctx, '5E.1:  diagonal S and T on F^{4}', 166, 70, { size: 14.5, font: 'sans', color: K.U, bold: true });
        tx(ctx, 'S = diag(1, 1, 2, 3)', 166, 94, { size: 14.5, color: K.T });
        tx(ctx, 'T = diag(1, 2, 3, 3)', 166, 116, { size: 14.5, color: K.T });
        // plane A: span(e1, e2) = E(1, S), where S = I and T = diag(1, 2)
        tint(ctx, PA.x, PA.y, PA.w, PA.h, K.eig, 0.08);
        PA.draw(ctx);
        line(ctx, PA, 1, 1, K.U, { dash: [6, 4], width: 2.2 });
        tx(ctx, 'U', PA.X(2.35), PA.Y(2.05), { size: 15, color: K.U });
        arr(ctx, PA, 1, 2, K.w);
        ring(ctx, PA.X(1), PA.Y(2), 8, K.bad);
        tx(ctx, 'Tu', PA.X(1) - 12, PA.Y(2) - 2, { size: 14.5, color: K.w, align: 'right' });
        arr(ctx, PA, 1, 1, K.v, { width: 3 });
        ring(ctx, PA.X(1), PA.Y(1), 8, K.eig);
        tx(ctx, 'u = Su', PA.X(1) + 10, PA.Y(1) + 12, { size: 14, color: K.v, align: 'left' });
        // plane B: span(e3, e4) = E(3, T), where T = 3I and S = diag(2, 3)
        tint(ctx, PB.x, PB.y, PB.w, PB.h, K.eig, 0.08);
        PB.draw(ctx);
        line(ctx, PB, 1, 1, K.U, { dash: [6, 4], width: 2.2 });
        tx(ctx, 'W', PB.X(3.25), PB.Y(3.4) + 4, { size: 15, color: K.U, align: 'right' });
        arr(ctx, PB, 3, 3, K.eig, { width: 2.4 });
        tx(ctx, 'Tw = 3w', PB.X(3.45), PB.Y(2.35), { size: 14, color: K.eig, align: 'right' });
        arr(ctx, PB, 2, 3, K.w, { width: 2.4 });
        ring(ctx, PB.X(2), PB.Y(3), 8, K.bad);
        tx(ctx, 'Sw', PB.X(2) - 10, PB.Y(3) - 4, { size: 14.5, color: K.w, align: 'right' });
        arr(ctx, PB, 1, 1, K.v, { width: 3 });
        tx(ctx, 'w', PB.X(1) + 10, PB.Y(1) + 8, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'span(e_{1}, e_{2})', PA.x + PA.w / 2, 278, { size: 13, font: 'sans', color: C.GREY_B });
        tx(ctx, 'span(e_{3}, e_{4})', PB.x + PB.w / 2, 278, { size: 13, font: 'sans', color: C.GREY_B });
        tx(ctx, '= E(1, S)', PA.x + PA.w / 2, 296, { size: 13, font: 'sans', color: K.eig });
        tx(ctx, '= E(3, T)', PB.x + PB.w / 2, 296, { size: 13, font: 'sans', color: K.eig });
        rowsAt(ctx, [
          ['u = e_{1} + e_{2}:  Su = u ∈ U', K.U, { font: 'math', size: 14 }],
          ['Tu = e_{1} + 2e_{2} ∉ U', K.bad, { font: 'math', size: 14 }],
          ['w = e_{3} + e_{4}:  Tw = 3w ∈ W', K.U, { font: 'math', size: 14 }],
          ['Sw = 2e_{3} + 3e_{4} ∉ W', K.bad, { font: 'math', size: 14 }],
          ['ST = TS = diag(1, 2, 6, 9)', C.GREY_A, { font: 'math', size: 14 }]
        ], 166, 320, 23);
        tx(ctx, 'T keeps E(1, S) but not U inside it', 166, 438, { size: 14, font: 'sans', color: K.eig, bold: true });
        tx(ctx, 'S keeps E(3, T) but not W inside it', 166, 459, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      // ---- middle: 5E.2
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.s });
        tx(ctx, '5E.2:  any commuting family E', 480, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
        rowsAt(ctx, [
          ['every member of E is diagonalizable', C.GREY_A],
          ['all S = cI:  any basis works', C.GREY_B],
          ['else S_{0} = diag(1, 1, 2, 3) splits V = F^{4}', C.GREY_A]
        ], 480, 94, 23);
        const sx = 367, cw = 52, g = 6, sy = 176;
        slots(ctx, sx, sy, ['e_{1}', 'e_{2}', 'e_{3}', 'e_{4}'], { cw, ch: 34, gap: g, color: K.v, size: 15 });
        const blocks = [[0, 1, 'V_{1}', 'λ = 1'], [2, 2, 'V_{2}', 'λ = 2'], [3, 3, 'V_{3}', 'λ = 3']];
        blocks.forEach(([a, b, nm, lam]) => {
          const x1 = sx + a * (cw + g) + 2, x2 = sx + b * (cw + g) + cw - 2, yb = sy + 44;
          seg(ctx, x1, yb - 5, x1, yb, K.U, { width: 2 }); seg(ctx, x1, yb, x2, yb, K.U, { width: 2 }); seg(ctx, x2, yb - 5, x2, yb, K.U, { width: 2 });
          tx(ctx, nm, (x1 + x2) / 2, yb + 15, { size: 15, color: K.U });
          tx(ctx, lam, (x1 + x2) / 2, yb + 35, { size: 13.5, color: K.eig });
          fade(ctx, p.b3, () => bow(ctx, x1 + 6, sy - 4, x2 - 6, sy - 4, K.T, { bend: b > a ? -22 : -16, width: 2, head: 7 }));
        });
        tx(ctx, 'V_{k} = E(λ_{k}, S_{0})', 480, 278, { size: 13.5, color: K.eig });
        fade(ctx, p.b3, () => {
          tx(ctx, 'T', sx + 4 * (cw + g) + 4, sy - 12, { size: 14, color: K.T, align: 'left' });
          tx(ctx, 'every T ∈ E maps V_{k} into V_{k}', 480, 302, { size: 13.5, font: 'sans', color: K.T });
          tx(ctx, 'dim V_{k} < 4: induct inside each block', 480, 322, { size: 13.5, font: 'sans', color: K.s });
          tx(ctx, 'on V_{1}, T = diag(1, 2) splits it again', 480, 342, { size: 13.5, font: 'sans', color: C.GREY_A });
          slots(ctx, sx, 356, ['e_{1}', 'e_{2}', 'e_{3}', 'e_{4}'], { cw, ch: 34, gap: g, color: K.hi, size: 15 });
          ['(1, 1)', '(1, 2)', '(2, 3)', '(3, 3)'].forEach((q, i) => tx(ctx, q, sx + i * (cw + g) + cw / 2, 406, { size: 13.5, color: K.eig }));
          tx(ctx, '(eigenvalue of S, eigenvalue of T)', 480, 426, { size: 13, font: 'sans', color: K.eig });
          tx(ctx, 'one basis: every member of E diagonal', 480, 452, { size: 14, font: 'sans', color: K.hi, bold: true });
        });
      });
      // ---- right top: 5E.3
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 206, { color: K.p });
        tx(ctx, '5E.3:  ST = TS  ⇒  Tp(S) = p(S)T', 794, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        blob(ctx, 794, 148, 140, 54, K.v, { fillAlpha: 0.06 });
        tx(ctx, 'V', 670, 148, { size: 15, color: K.v });
        [[738, 'null p(S)'], [856, 'range p(S)']].forEach(([cx, nm], k) => {
          blob(ctx, cx, 148, 54, 36, K.U, { fillAlpha: 0.14 });
          tx(ctx, nm, cx, 126, { size: 13, color: K.U });
          const ux = cx - 22, uy = 160;
          dot(ctx, ux, uy, K.v, 4.5); dot(ctx, cx + 20, uy - 4, K.w, 4.5);
          bow(ctx, ux + 4, uy - 2, cx + 15, uy - 5, K.T, { bend: -14, width: 1.8, head: 7 });
          tx(ctx, 'u', ux - 9, uy + 3, { size: 14, color: K.v });
          tx(ctx, 'Tu', cx + 21, uy + 12, { size: 13.5, color: K.w });
          if (k === 0) tx(ctx, 'T', cx, uy - 20, { size: 13.5, color: K.T });
          else tx(ctx, 'T', cx, uy - 20, { size: 13.5, color: K.T });
        });
        rowsAt(ctx, [
          ['p(S)u = 0  ⇒  p(S)(Tu) = T(p(S)u) = 0', C.GREY_A, { font: 'math' }],
          ['u = p(S)v  ⇒  Tu = p(S)(Tv)', C.GREY_A, { font: 'math' }]
        ], 794, 216, 24);
      });
      // ---- right bottom: 5E.4
      emph(ctx, p.e4, () => {
        panel(ctx, 644, 266, 300, 206, { color: K.bad });
        tx(ctx, '5E.4:  false in general', 794, 286, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        const m = (x, y, cells, bg) => matrix(ctx, x, y, cells, { cw: 28, ch: 22, size: 14.5, bg });
        tx(ctx, 'A =', 712, 328, { size: 15, color: K.T, align: 'right' });
        m(718, 306, [['1', '0'], ['0', '2']], (r, c) => (r === c ? K.eig : null));
        tx(ctx, 'B =', 842, 328, { size: 15, color: K.T, align: 'right' });
        m(848, 306, [['0', '1'], ['0', '0']], (r, c) => (r > c ? K.s : null));
        tx(ctx, 'AB =', 712, 384, { size: 15, color: K.T, align: 'right' });
        m(718, 362, [['0', '1'], ['0', '0']], (r, c) => (r === 0 && c === 1 ? K.hi : null));
        tx(ctx, 'BA =', 842, 384, { size: 15, color: K.T, align: 'right' });
        m(848, 362, [['0', '2'], ['0', '0']], (r, c) => (r === 0 && c === 1 ? K.bad : null));
        tx(ctx, 'diagonal A, upper-triangular B', 794, 424, { size: 13.5, font: 'sans', color: C.GREY_B });
        tx(ctx, 'AB ≠ BA:  entry (1, 2) is 1 against 2', 794, 450, { size: 14, font: 'sans', color: K.bad, bold: true });
      });
    }, { e1: 1, e2: 0, b3: 0, e3: 0, e4: 0 });
    const n = F.note(s, 'On F^{4}, S = diag(1,1,2,3) and T = diag(1,2,3,3) commute; U = span(e_{1}+e_{2}) is S-invariant, not T-invariant.');
    s.step('5E.1 Caution on Lemma 5.75: T preserves full eigenspaces E(λ, S), yet need not preserve every S-invariant subspace.', t => {
      F.say(t, n, 'On F^{4}, S = diag(1,1,2,3) and T = diag(1,2,3,3) commute; U = span(e_{1}+e_{2}) is S-invariant, not T-invariant.');
    });
    s.step('5E.2 Induct on n = dim V (works even when E is uncountably infinite): if every S ∈ E is a scalar multiple of I, any basis works.', t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 1.0 });
      F.say(t, n, 'Otherwise pick S_{0} ∈ E with m ≥ 2 distinct eigenvalues, so V = V_{1} ⊕ ⋯ ⊕ V_{m}, V_{k} = E(λ_{k}, S_{0}).');
    });
    s.step('5E.2 Every T ∈ E preserves V<sub>k</sub> (5.75) and T|<sub>V<sub>k</sub></sub> is diagonalizable (5.65) and pairwise commuting, while dim V<sub>k</sub> &lt; n.', t => {
      t.to(L, { b3: 1 }, { dur: 1.2 });
      F.say(t, n, 'Inductive eigenbases on V_{1}, …, V_{m} concatenate to a single simultaneous eigenbasis of V for all of E.');
    });
    s.step('5E.3 Induction shows T S<sup>k</sup> = S<sup>k</sup> T ⇒ T p(S) = p(S) T for every p ∈ P(F)', t => {
      t.to(L, { e2: 0, e3: 1 }, { dur: 1.0 });
      F.say(t, n, 'Hence u ∈ null p(S) ⇒ p(S)(Tu) = T(p(S)u) = 0, and u = p(S)v ⇒ Tu = p(S)(Tv) lies in range p(S).');
    });
    s.step('5E.4 Verdict: false: take A = [[1, 0], [0, 2]] (diagonal) and B = [[0, 1], [0, 0]] (upper-triangular).', t => {
      t.to(L, { e3: 0, e4: 1 }, { dur: 1.0 });
      F.say(t, n, 'AB = [[0, 1], [0, 0]] whereas BA = [[0, 2], [0, 0]] ≠ AB (also follows from Ex 5D.13, as B is not diagonal).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 5E.5-5E.7
  (function () {
    if (!document.getElementById('s-5e5-5e7-duality-joint-range-mixed-basis')) return;
    const s = new Scene('#s-5e5-5e7-duality-joint-range-mixed-basis');
    F.title(s, "Exercises 5E.5-5E.7: dual operators commute too, a functional killing both ranges, S diagonal with T triangular");
    // 5E.6 example on C^2: S = [[1, 1], [0, 2]], T = S + 2I, phi(x, y) = y
    const PD = plane({ x: 346, y: 150, w: 60, h: 182, xr: [-0.8, 0.8], yr: [-0.4, 4.4] });
    const PV = plane({ x: 470, y: 150, w: 152, h: 152, xr: [-1.5, 1.5], yr: [-0.7, 2.3] });
    // 5E.7 example: S = diag(1, 1, 2), T = [[3, 1, 0], [-1, 1, 0], [0, 0, 5]] on C^3; plane V_1 = span(e1, e2)
    const P7 = plane({ x: 656, y: 166, w: 276, h: 148, xr: [-0.5, 3.5], yr: [-2.3, 1.3] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5E.5
      emph(ctx, p.e5, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.f });
        tx(ctx, '5E.5:  dualizing reverses products', 166, 70, { size: 14.5, font: 'sans', color: K.f, bold: true });
        [56, 166, 276].forEach(x => { tx(ctx, 'V', x, 108, { size: 17, color: K.v }); tx(ctx, "V'", x, 176, { size: 17, color: K.f }); });
        vec(ctx, 72, 108, 150, 108, K.T, { width: 2.2, head: 8 }); tx(ctx, 'T', 111, 94, { size: 15, color: K.T });
        vec(ctx, 182, 108, 260, 108, K.T, { width: 2.2, head: 8 }); tx(ctx, 'S', 221, 94, { size: 15, color: K.T });
        vec(ctx, 260, 176, 182, 176, K.f, { width: 2.2, head: 8 }); tx(ctx, "S'", 221, 162, { size: 15, color: K.f });
        vec(ctx, 150, 176, 72, 176, K.f, { width: 2.2, head: 8 }); tx(ctx, "T'", 111, 162, { size: 15, color: K.f });
        tx(ctx, 'ST: first T, then S', 166, 130, { size: 13, font: 'sans', color: C.GREY_B });
        tx(ctx, "(ST)' = T'S': first S', then T'", 166, 198, { size: 13.5, color: K.f });
        tx(ctx, 'example: S = A, T = B of 5E.4', 166, 230, { size: 13, font: 'sans', color: C.GREY_B });
        tx(ctx, 'M(ST - TS) =', 168, 270, { size: 14.5, color: C.GREY_A, align: 'right' });
        matrix(ctx, 176, 248, [['0', '-1'], ['0', '0']], { cw: 32, ch: 22, size: 14.5, bg: (r, c) => (r === 0 && c === 1 ? K.hi : null) });
        tx(ctx, "M(T'S' - S'T') =", 168, 330, { size: 14.5, color: K.f, align: 'right' });
        matrix(ctx, 176, 308, [['0', '0'], ['-1', '0']], { cw: 32, ch: 22, size: 14.5, bg: (r, c) => (r === 1 && c === 0 ? K.hi : null) });
        bow(ctx, 250, 262, 250, 322, K.f, { bend: -22, width: 1.8, head: 7 });
        tx(ctx, 'M^{t}', 288, 292, { size: 14, color: K.f });
        rowsAt(ctx, [
          ["(ST - TS)' = T'S' - S'T'  (3.120)", K.f, { font: 'math', size: 14 }],
          ["A = 0  ⇔  A' = 0  (Ex 3F.15)", C.GREY_A, { font: 'math', size: 14 }]
        ], 166, 376, 26);
        tx(ctx, "ST = TS  ⇔  S'T' = T'S'", 166, 444, { size: 15, color: K.f, bold: true });
      });
      // ---- middle: 5E.6
      emph(ctx, p.e6, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.w });
        tx(ctx, "5E.6:  a common eigenvector of S', T'", 480, 70, { size: 14.5, font: 'sans', color: K.w, bold: true });
        tx(ctx, 'S =', 384, 108, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 390, 86, [['1', '1'], ['0', '2']], { cw: 26, ch: 22, size: 14.5 });
        tx(ctx, 'T = S + 2I =', 546, 108, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 552, 86, [['3', '1'], ['0', '4']], { cw: 26, ch: 22, size: 14.5 });
        // dual space: phi = e2* is an eigenvector of S' (2) and T' (4)
        fade(ctx, 0.5 + 0.5 * p.d6, () => {
          tx(ctx, "in V'", PD.X(0), 144, { size: 13, font: 'sans', color: K.f });
          PD.draw(ctx);
          line(ctx, PD, 0, 1, K.eig, { dash: [5, 4], width: 2 });
          arr(ctx, PD, 0, 1, K.f, { width: 3.2 });
          dot(ctx, PD.X(0), PD.Y(2), K.eig, 5.5); dot(ctx, PD.X(0), PD.Y(4), K.eig, 5.5);
          tx(ctx, 'φ', PD.X(0) + 9, PD.Y(1) + 2, { size: 15, color: K.f, align: 'left' });
          tx(ctx, "S'φ = 2φ", PD.X(0) + 9, PD.Y(2), { size: 14, color: K.eig, align: 'left' });
          tx(ctx, "T'φ = 4φ", PD.X(0) + 9, PD.Y(4), { size: 14, color: K.eig, align: 'left' });
        });
        // V: phi(x, y) = y vanishes exactly on span(e1) = both ranges
        fade(ctx, 0.5 + 0.5 * p.r6, () => {
          tx(ctx, 'in V = C^{2}', PV.x + PV.w / 2, 144, { size: 13, font: 'sans', color: K.v });
          PV.draw(ctx);
          [1, 2].forEach(c => {
            clipP(ctx, PV, () => seg(ctx, PV.x, PV.Y(c), PV.x + PV.w, PV.Y(c), K.f, { width: 1.6, dash: [5, 4] }));
            tx(ctx, 'φ = ' + c, PV.x + PV.w - 4, PV.Y(c) - 10, { size: 13, color: K.f, align: 'right' });
          });
          clipP(ctx, PV, () => seg(ctx, PV.x, PV.Y(0), PV.x + PV.w, PV.Y(0), K.U, { width: 4 }));
          tx(ctx, 'U', PV.x + PV.w - 6, PV.Y(0) + 13, { size: 15, color: K.U, align: 'right' });
          arr(ctx, PV, 1, 0, K.v, { width: 2.6 });
          tx(ctx, 'φ = 0', PV.X(-1.45), PV.Y(0) - 10, { size: 13, color: K.f, align: 'left' });
          arr(ctx, PV, 0, 1, K.bad, { width: 2.8 });
          tx(ctx, 'e_{2}', PV.X(0) + 8, PV.Y(1) + 12, { size: 14.5, color: K.bad, align: 'left' });
        });
        fade(ctx, 0.5 + 0.5 * p.d6, () => rowsAt(ctx, [
          ["φ(x, y) = y:  S'φ = φ∘S = 2φ,  T'φ = 4φ", K.eig, { font: 'math', size: 13.5 }],
          ['so α = 2 and λ = 4', K.eig, { font: 'math', size: 13.5 }]
        ], 480, 346, 23));
        fade(ctx, 0.4 + 0.6 * p.r6, () => {
          rowsAt(ctx, [
            ['range(S - 2I) = range(T - 4I) = span(e_{1})', K.U, { font: 'math', size: 13.5 }],
            ['φ vanishes on U = span(e_{1})', K.f, { font: 'math', size: 13.5 }]
          ], 480, 398, 23);
          tx(ctx, 'U ≠ V:  φ(e_{2}) = 1, so e_{2} ∉ U', 480, 450, { size: 14.5, color: K.bad, bold: true });
        });
      });
      // ---- right: 5E.7
      emph(ctx, p.e7, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.T });
        tx(ctx, '5E.7:  S diagonal, T upper-triangular', 794, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
        tx(ctx, 'S = diag(1, 1, 2)', 730, 104, { size: 14.5, color: K.T });
        tx(ctx, 'ST = TS', 730, 128, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'T =', 838, 117, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 844, 84, [['3', '1', '0'], ['-1', '1', '0'], ['0', '0', '5']], { cw: 30, ch: 22, size: 14, bg: (r, c) => ((r < 2 && c < 2) || (r === 2 && c === 2) ? K.U : null) });
        tx(ctx, 'V_{1} = E(1, S) = span(e_{1}, e_{2})', 794, 156, { size: 13.5, color: K.U });
        tint(ctx, P7.x, P7.y, P7.w, P7.h, K.U, 0.07);
        P7.draw(ctx);
        // before the triangular basis: T maps e1, e2 inside V_1
        fade(ctx, 1 - p.tri, () => {
          arr(ctx, P7, 3, -1, K.w, { width: 2.4 }); arr(ctx, P7, 1, 1, K.w, { width: 2.4 });
          arr(ctx, P7, 1, 0, K.v); arr(ctx, P7, 0, 1, K.v);
          tx(ctx, 'e_{1}', P7.X(1) + 2, P7.Y(0) - 11, { size: 14, color: K.v });
          tx(ctx, 'e_{2}', P7.X(0) - 6, P7.Y(1) + 2, { size: 14, color: K.v, align: 'right' });
          tx(ctx, 'Te_{1}', P7.X(3) + 6, P7.Y(-1) + 4, { size: 14, color: K.w, align: 'left' });
          tx(ctx, 'Te_{2}', P7.X(1) + 7, P7.Y(1) - 2, { size: 14, color: K.w, align: 'left' });
        });
        // the triangular basis u1 = (1, -1), u2 = e1 of V_1
        fade(ctx, p.tri, () => {
          line(ctx, P7, 1, -1, K.eig, { dash: [5, 4] });
          seg(ctx, P7.X(0), P7.Y(0), P7.X(2), P7.Y(0), K.v, { width: 1.6, dash: [4, 4] });
          seg(ctx, P7.X(2), P7.Y(0), P7.X(3), P7.Y(-1), K.eig, { width: 1.6, dash: [4, 4] });
          arr(ctx, P7, 3, -1, K.w, { width: 2.4 });
          arr(ctx, P7, 2, -2, K.eig, { width: 2.2 });
          arr(ctx, P7, 1, -1, K.eig, { width: 3.2 });
          arr(ctx, P7, 1, 0, K.v, { width: 3 });
          tx(ctx, 'u_{2} = e_{1}', P7.X(1) - 4, P7.Y(0) - 12, { size: 14, color: K.v });
          tx(ctx, 'u_{1}', P7.X(1) - 9, P7.Y(-1) + 9, { size: 14, color: K.eig, align: 'right' });
          tx(ctx, 'Tu_{1} = 2u_{1}', P7.X(2) - 10, P7.Y(-2) + 6, { size: 14, color: K.eig, align: 'right' });
          tx(ctx, 'Tu_{2} = u_{1} + 2u_{2}', P7.X(3.5), P7.Y(-1.65), { size: 13.5, color: K.w, align: 'right' });
        });
        // V_2 = E(2, S) = span(e3): T e3 = 5 e3
        const nx = z => 714 + z * 26, ny = 330;
        tx(ctx, 'V_{2}', 694, ny, { size: 14.5, color: K.U, align: 'right' });
        seg(ctx, nx(-0.4), ny, nx(5.4), ny, K.U, { width: 2 });
        vec(ctx, nx(0), ny, nx(5), ny, K.eig, { width: 2.4 });
        vec(ctx, nx(0), ny, nx(1), ny, K.v, { width: 3.4 });
        tx(ctx, 'e_{3}', nx(0.5), ny + 15, { size: 13.5, color: K.v });
        tx(ctx, 'Te_{3} = 5e_{3}', nx(5.3), ny - 1, { size: 13.5, color: K.eig, align: 'left' });
        fade(ctx, 1 - p.tri, () => {
          tx(ctx, 'T(V_{1}) ⊆ V_{1},  T(V_{2}) ⊆ V_{2}  (5.75)', 794, 378, { size: 14, color: K.T });
          tx(ctx, 'blocks of T match the eigenspaces of S', 794, 406, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
        fade(ctx, p.tri, () => {
          const bg = (r, c) => (r > c ? K.s : null);
          tx(ctx, 'M(S, B) =', 714, 388, { size: 14, color: K.T, align: 'right' });
          matrix(ctx, 718, 358, [['1', '0', '0'], ['0', '1', '0'], ['0', '0', '2']], { cw: 24, ch: 20, size: 13.5, color: (r, c) => (r === c ? K.eig : C.GREY_C) });
          tx(ctx, 'M(T, B) =', 862, 388, { size: 14, color: K.T, align: 'right' });
          matrix(ctx, 866, 358, [['2', '1', '0'], ['0', '2', '0'], ['0', '0', '5']], { cw: 24, ch: 20, size: 13.5, bg });
          tx(ctx, 'B = (u_{1}, u_{2}, e_{3}),  u_{1} = (1, -1, 0)', 794, 437, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'diagonal and upper-triangular', 794, 459, { size: 14, font: 'sans', color: K.T, bold: true });
        });
      });
    }, { e5: 1, e6: 0, d6: 0, r6: 0, e7: 0, tri: 0 });
    const n = F.note(s, "By Ex 3F.15 (dim V < ∞), ST − TS = 0 ⇔ T′S′ − S′T′ = 0, i.e., ST = TS ⇔ S′T′ = T′S′.");
    s.step("5E.5 By Theorem 3.120, (ST − TS)′ = (ST)′ − (TS)′ = T′S′ − S′T′", t => {
      F.say(t, n, "By Ex 3F.15 (dim V < ∞), ST − TS = 0 ⇔ T′S′ − S′T′ = 0, i.e., ST = TS ⇔ S′T′ = T′S′.");
    });
    s.step("5E.6 Let dim<sub>C</sub> V &gt; 0 and ST = TS: by Ex 5E.5, S′ and T′ commute on nonzero complex V′ (dim V′ = dim V).", t => {
      t.to(L, { e5: 0, e6: 1, d6: 1 }, { dur: 1.1 });
      F.say(t, n, "By Theorem 5.78, S′ and T′ share a common eigenvector φ ∈ V′ ∖ {0}: S′ φ = α φ, T′ φ = λ φ.");
    });
    s.step("5E.6 Thus φ ∈ null(S − α I)′ = (range(S − α I))<sup>0</sup> and φ ∈ null(T − λ I)′ = (range(T − λ I))<sup>0</sup>.", t => {
      t.to(L, { r6: 1 }, { dur: 1.1 });
      F.say(t, n, 'So nonzero φ vanishes on U = range(S − α I) + range(T − λ I), forcing U ≠ V.');
    });
    s.step('5E.7 Over C, diagonalizable S splits V = E(λ<sub>1</sub>, S) ⊕ ⋯ ⊕ E(λ<sub>m</sub>, S) (5.55c)', t => {
      t.to(L, { e6: 0, e7: 1 }, { dur: 1.0 });
      F.say(t, n, 'By Lemma 5.75, each block V_{k} = E(λ_{k}, S) is invariant under commuting T.');
    });
    s.step('5E.7 Apply Theorem 5.47 to T|<sub>V<sub>k</sub></sub> on each block V<sub>k</sub> to get an upper-triangular basis B<sub>k</sub> of V<sub>k</sub>.', t => {
      t.to(L, { tri: 1 }, { dur: 1.3 });
      F.say(t, n, 'Concatenating B_{1}, …, B_{m} gives a basis of V of S-eigenvectors in which M(T) is upper-triangular, block by block.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 5E.8
  (function () {
    if (!document.getElementById('s-5e8-bivariate-p3-partial-derivatives')) return;
    const s = new Scene('#s-5e8-bivariate-p3-partial-derivatives');
    F.title(s, 'Exercise 5E.8: the monomials of P_{3}(R^{2}) ordered by total degree make D_{x} and D_{y} upper-triangular');
    // exponents (j, k) of x^j y^k, in the order of the basis
    const B = [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2], [3, 0], [2, 1], [1, 2], [0, 3]];
    const NM = ['1', 'x', 'y', 'x^{2}', 'xy', 'y^{2}', 'x^{3}', 'x^{2}y', 'xy^{2}', 'y^{3}'];
    const DEG = [C.BLUE, C.TEAL, C.GREEN, C.PURPLE_A];
    const idx = (j, k) => B.findIndex(b => b[0] === j && b[1] === k);
    // M[row][col]: column r holds the coordinates of D v_r
    const mat = which => {
      const M = B.map(() => B.map(() => 0));
      B.forEach(([j, k], c) => {
        if (which === 'x' && j > 0) M[idx(j - 1, k)][c] = j;
        if (which === 'y' && k > 0) M[idx(j, k - 1)][c] = k;
      });
      return M;
    };
    const MX = mat('x'), MY = mat('y');
    const PL = plane({ x: 40, y: 92, w: 280, h: 264, xr: [-0.7, 3.7], yr: [-0.7, 3.7] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the exponent lattice
      panel(ctx, 16, 50, 330, 422, { color: K.v });
      tx(ctx, 'monomial x^{j}y^{k} at the point (j, k)', 181, 70, { size: 14.5, font: 'sans', color: K.v, bold: true });
      PL.draw(ctx);
      tx(ctx, 'j', PL.x + PL.w - 4, PL.Y(0) + 14, { size: 14, color: C.GREY_B, align: 'right' });
      tx(ctx, 'k', PL.X(0) - 10, PL.y + 10, { size: 14, color: C.GREY_B });
      for (let d = 0; d <= 3; d++) {
        clipP(ctx, PL, () => seg(ctx, PL.X(d + 0.6), PL.Y(-0.6), PL.X(-0.6), PL.Y(d + 0.6), DEG[d], { width: 1.4, dash: [4, 5] }));
      }
      // D_x arrows (left) and D_y arrows (down)
      const arrows = (dir, u, col) => B.forEach(([j, k]) => {
        const has = dir === 'x' ? j > 0 : k > 0;
        if (!has) return;
        const [a, b] = dir === 'x' ? [j - 1, k] : [j, k - 1];
        const x1 = PL.X(j), y1 = PL.Y(k), x2 = PL.X(a), y2 = PL.Y(b), L2 = Math.hypot(x2 - x1, y2 - y1);
        const ox = (x2 - x1) / L2, oy = (y2 - y1) / L2;
        vec(ctx, x1 + ox * 13, y1 + oy * 13, x2 - ox * 14, y2 - oy * 14, col, { width: 2.2, head: 8, u });
        const c = dir === 'x' ? j : k;
        if (c > 1) fade(ctx, u, () => tx(ctx, String(c), (x1 + x2) / 2 + (dir === 'y' ? 9 : 0), (y1 + y2) / 2 - (dir === 'x' ? 9 : 0), { size: 13.5, color: col }));
      });
      fade(ctx, 1 - 0.65 * p.dy, () => arrows('x', p.dx, K.T));
      arrows('y', p.dy, C.GOLD_E);
      B.forEach(([j, k], i) => {
        dot(ctx, PL.X(j), PL.Y(k), DEG[j + k], 5);
        tx(ctx, NM[i], PL.X(j) + 9, PL.Y(k) - 13, { size: 14.5, color: C.WHITE, align: 'left' });
      });
      ['deg 0', 'deg 1', 'deg 2', 'deg 3'].forEach((g, d) => tx(ctx, g, PL.X(d + 0.62) - 2, PL.Y(-0.5), { size: 13, font: 'sans', color: DEG[d], align: 'left' }));
      tx(ctx, '1 + 2 + 3 + 4 = 10 = dim P_{3}(R^{2})', 181, 384, { size: 14.5, color: K.s, bold: true });
      fade(ctx, Math.max(p.dx, p.dy), () => {
        tx(ctx, 'D_{x}: one step left,  D_{y}: one step down', 181, 412, { size: 13.5, font: 'sans', color: K.T });
        tx(ctx, 'each arrow ends on a lower diagonal', 181, 436, { size: 13.5, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, p.z, () => tx(ctx, 'D_{x}^{4} = 0 ≠ D_{x}^{3}:  minpoly = z^{4}', 181, 458, { size: 13.5, color: K.p }));
      // ---- right: the ordered basis and the two matrices
      panel(ctx, 360, 50, 584, 422, { color: K.T });
      const sx = 404, cw = 46, g = 4;
      NM.forEach((m, i) => tx(ctx, 'v_{' + (i + 1) + '}', sx + i * (cw + g) + cw / 2, 68, { size: 13, color: C.GREY_B }));
      slots(ctx, sx, 80, NM, { cw, ch: 32, gap: g, size: 14.5, color: i => DEG[B[i][0] + B[i][1]] });
      // phase text under the list
      fade(ctx, (1 - p.ind) * (1 - p.dx), () => {
        tx(ctx, 'ordered by total degree j + k:  0, 1, 1, 2, 2, 2, 3, 3, 3, 3', 652, 136, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'the 10 monomials span P_{3}(R^{2})', 652, 160, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, p.ind * (1 - p.dx), () => {
        tx(ctx, 'p = Σ a_{j,k}x^{j}y^{k} = 0  ⇒  (D_{x}^{j}D_{y}^{k}p)(0, 0) = c a_{j,k} = 0,  c > 0', 652, 136, { size: 13.5, color: K.v });
        tx(ctx, 'for example D_{x}D_{y}^{2}(xy^{2}) = 2, while the other monomials give 0 at (0, 0)', 652, 160, { size: 13, color: C.GREY_B });
      });
      fade(ctx, p.dx * (1 - p.dy), () => {
        tx(ctx, 'D_{x}(x^{j}y^{k}) = j x^{j-1}y^{k}:  degree j + k - 1, an earlier v', 652, 136, { size: 13.5, color: K.T });
        tx(ctx, 'D_{x}x^{2}y = 2xy:  column 8 has 2 in row 5', 652, 160, { size: 13, color: C.GREY_B });
      });
      fade(ctx, p.dy * (1 - p.z), () => {
        tx(ctx, 'D_{y}(x^{j}y^{k}) = k x^{j}y^{k-1}:  degree j + k - 1, an earlier v', 652, 136, { size: 13.5, color: C.GOLD_E });
        tx(ctx, 'D_{y}xy^{2} = 2xy:  column 9 has 2 in row 5', 652, 160, { size: 13, color: C.GREY_B });
      });
      fade(ctx, p.z, () => {
        tx(ctx, 'Theorem 5.39 (c) ⇒ (a): both matrices are upper-triangular', 652, 136, { size: 13.5, color: K.s });
        tx(ctx, 'every entry on or below the diagonal is 0', 652, 160, { size: 13, color: C.GREY_B });
      });
      const mx = [400, 680], my = 206, c2 = 24, r2 = 23;
      [[MX, 'M(D_{x})', K.T, p.dx], [MY, 'M(D_{y})', C.GOLD_E, p.dy]].forEach(([M, nm, col, u], q) => {
        const x0 = mx[q];
        tx(ctx, nm, x0 + 5 * c2, my - 14, { size: 15, color: col });
        fade(ctx, p.z, () => {
          for (let r = 0; r < 10; r++) for (let c = 0; c <= r; c++) tint(ctx, x0 + c * c2 + 1, my + r * r2 + 1, c2 - 2, r2 - 2, K.bad, 0.22);
        });
        // reveal columns left to right as u grows
        const cells = M.map((row, r) => row.map((v, c) => (u * 10 > c + 0.01 ? String(v) : '·')));
        matrix(ctx, x0, my, cells, {
          cw: c2, ch: r2, size: 13,
          color: (r, c) => (M[r][c] && u * 10 > c + 0.01 ? K.hi : C.GREY_D),
          bg: (r, c) => (M[r][c] && u * 10 > c + 0.01 ? col : null)
        });
      });
    }, { ind: 0, dx: 0, dy: 0, z: 0 });
    const n = F.note(s, 'Order by nondecreasing total degree: (1,  x, y,  x^{2}, xy, y^{2},  x^{3}, x^{2} y, x y^{2}, y^{3}).');
    s.step('5E.8 Count monomials x<sup>j</sup> y<sup>k</sup> with j, k ≥ 0 and j + k ≤ 3: 1 + 2 + 3 + 4 = 10 monomials', t => {
      F.say(t, n, 'Order by nondecreasing total degree: (1,  x, y,  x^{2}, xy, y^{2},  x^{3}, x^{2} y, x y^{2}, y^{3}).');
    });
    s.step('5E.8 Verify this 10-list is a basis of P<sub>3</sub>(R<sup>2</sup>): spans P<sub>3</sub>(R<sup>2</sup>) by Definition 5.72/5.73', t => {
      t.to(L, { ind: 1 }, { dur: 0.9 });
      F.say(t, n, 'Linear independence: if p(x,y) = sum a_{j,k} x^{j} y^{k} = 0 on R^{2}, (D_{x}^{j} D_{y}^{k} p)(0, 0) = j! k! a_{j,k} = 0.');
    });
    s.step('5E.8 Check D<sub>x</sub> on the r-th basis vector v<sub>r</sub> = x<sup>j</sup> y<sup>k</sup>: if j = 0, D<sub>x</sub>(y<sup>k</sup>) = 0; if j ≥ 1, D<sub>x</sub>(x<sup>j</sup> y<sup>k</sup>) = j x<sup>j−1</sup> y<sup>k</sup>.', t => {
      t.to(L, { dx: 1 }, { dur: 1.6 });
      F.say(t, n, 'Total degree of x^{j−1} y^{k} is (j + k) − 1 < j + k, so x^{j−1} y^{k} appears earlier in the list.');
    });
    s.step('5E.8 Check D<sub>y</sub> on v<sub>r</sub> = x<sup>j</sup> y<sup>k</sup>: if k = 0, D<sub>y</sub>(x<sup>j</sup>) = 0; if k ≥ 1, D<sub>y</sub>(x<sup>j</sup> y<sup>k</sup>) = k x<sup>j</sup> y<sup>k−1</sup>.', t => {
      t.to(L, { dy: 1 }, { dur: 1.6 });
      F.say(t, n, 'Total degree of x^{j} y^{k−1} is also (j + k) − 1 < j + k, so it also appears earlier in the list.');
    });
    s.step('5E.8 By Theorem 5.39 (c) ⇒ (a), both M(D<sub>x</sub>) and M(D<sub>y</sub>) are upper-triangular (with all diagonal entries 0).', t => {
      t.to(L, { z: 1 }, { dur: 1.0 });
      F.say(t, n, 'Notice this basis works over R (not just C) because minpoly(D_{x}) = z^{4} splits over R.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 5E.9
  (function () {
    if (!document.getElementById('s-5e9-infinite-commuting-common-eig-tri')) return;
    const s = new Scene('#s-5e9-infinite-commuting-common-eig-tri');
    F.title(s, 'Exercise 5E.9: a commuting family over C has a common eigenvector and a common triangular basis');
    // concrete family on C^2: S = [[1, 1], [0, 2]], T = S + 2I = [[3, 1], [0, 4]]
    const PM = plane({ x: 340, y: 150, w: 280, h: 190, xr: [-1.4, 3.4], yr: [-0.8, 2.4] });
    const PR = plane({ x: 660, y: 90, w: 270, h: 238, xr: [-2.2, 2.2], yr: [-0.4, 4.4] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the abstract argument of (a)
      emph(ctx, p.ea, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.U });
        tx(ctx, '5E.9(a):  a smallest E-invariant U', 166, 70, { size: 14.5, font: 'sans', color: K.U, bold: true });
        blob(ctx, 166, 196, 140, 106, K.v, { fillAlpha: 0.05 });
        tx(ctx, 'V', 74, 140, { size: 16, color: K.v });
        blob(ctx, 150, 214, 104, 70, K.U, { fillAlpha: 0.07, dash: [6, 4] });
        tx(ctx, 'W', 214, 166, { size: 15, color: K.U });
        const uc = [126, 226], ur = [56, 42];
        // E(lambda_S, S): moves onto U and swallows it as g3 grows
        const ec = [F.lerp(200, uc[0], p.g3), 226], er = [F.lerp(60, 68, p.g3), F.lerp(32, 50, p.g3)];
        fade(ctx, p.g2, () => {
          ctx.save();
          ctx.beginPath(); ctx.ellipse(uc[0], uc[1], ur[0], ur[1], 0, 0, 2 * Math.PI); ctx.clip();
          ctx.beginPath(); ctx.ellipse(ec[0], ec[1], er[0], er[1], 0, 0, 2 * Math.PI);
          ctx.globalAlpha *= 0.35; ctx.fillStyle = K.eig; ctx.fill();
          ctx.restore();
        });
        blob(ctx, uc[0], uc[1], ur[0], ur[1], K.U, { fillAlpha: 0.12, width: 2.6 });
        blob(ctx, uc[0], uc[1], ur[0] + 4, ur[1] + 4, K.hi, { fillAlpha: 0.001, width: 1.2, dash: [3, 4] });
        tx(ctx, 'U', uc[0] - 34, uc[1] - 6, { size: 16, color: K.U });
        fade(ctx, p.g2, () => {
          blob(ctx, ec[0], ec[1], er[0], er[1], K.eig, { fillAlpha: 0.001, dash: [5, 4] });
          tx(ctx, 'E(λ_{S}, S)', F.lerp(268, 214, p.g3), F.lerp(196, 290, p.g3), { size: 13.5, color: K.eig });
          fade(ctx, 1 - p.g3, () => {
            tx(ctx, 'U_{S}', 158, 214, { size: 14, color: K.eig });
            dot(ctx, 150, 238, K.v, 4); dot(ctx, 170, 232, K.w, 4);
            bow(ctx, 153, 240, 166, 235, K.T, { bend: 10, width: 1.6, head: 6 });
          });
          fade(ctx, p.g3, () => tx(ctx, 'U_{S} = U', uc[0] + 4, uc[1] + 16, { size: 14, color: K.eig }));
        });
        rowsAt(ctx, [
          ['nonzero subspaces invariant under all of E', K.U],
          ['U: one of smallest dimension (V qualifies)', C.GREY_A]
        ], 166, 330, 23);
        fade(ctx, p.g2, () => tx(ctx, 'U_{S} = U ∩ E(λ_{S}, S) ≠ {0} is E-invariant', 166, 382, { size: 13.5, color: K.eig }));
        fade(ctx, p.g3, () => {
          tx(ctx, 'minimal:  U_{S} = U,  so  S|_{U} = λ_{S}I', 166, 412, { size: 14, color: K.eig, bold: true });
          tx(ctx, 'every v_{1} ∈ U, v_{1} ≠ 0, is a common eigenvector', 166, 440, { size: 13, font: 'sans', color: K.hi });
        });
      });
      // ---- middle: a concrete family
      emph(ctx, p.ea, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.eig });
        tx(ctx, 'example over C:  E = {S, T}', 480, 70, { size: 14.5, font: 'sans', color: K.eig, bold: true });
        tx(ctx, 'S =', 384, 108, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 390, 86, [['1', '1'], ['0', '2']], { cw: 26, ch: 22, size: 14.5 });
        tx(ctx, 'T = S + 2I =', 546, 108, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 552, 86, [['3', '1'], ['0', '4']], { cw: 26, ch: 22, size: 14.5 });
        PM.draw(ctx);
        line(ctx, PM, 0, 1, K.bad, { dash: [5, 4], width: 1.8 });
        line(ctx, PM, 1, 0, K.U, { width: 2.6 });
        line(ctx, PM, 1, 1, K.U, { width: 2.6 });
        tx(ctx, 'span(e_{1})', PM.X(3.35), PM.Y(0) + 14, { size: 13.5, color: K.U, align: 'right' });
        tx(ctx, 'span((1, 1))', PM.X(3.38), PM.Y(1.4), { size: 13.5, color: K.U, align: 'right' });
        // (1, 1) is an eigenvector of S: S(1, 1) = (2, 2) stays on its line
        arr(ctx, PM, 2, 2, K.eig, { width: 2.2 });
        arr(ctx, PM, 1, 1, K.v, { width: 2.8 });
        tx(ctx, 'S(1, 1) = (2, 2)', PM.X(2) + 8, PM.Y(2) + 6, { size: 13, color: K.eig, align: 'left' });
        // e2 is not: S e2 = (1, 2)
        arr(ctx, PM, 1, 2, K.w, { width: 2.2 });
        ring(ctx, PM.X(1), PM.Y(2), 7, K.bad);
        arr(ctx, PM, 0, 1, K.v, { width: 2.6 });
        tx(ctx, 'e_{2}', PM.X(0) - 8, PM.Y(1), { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'Se_{2}', PM.X(1) - 10, PM.Y(2) - 4, { size: 14, color: K.w, align: 'right' });
        fade(ctx, p.g3, () => {
          arr(ctx, PM, 3, 0, K.eig, { width: 2.4 });
          arr(ctx, PM, 1, 0, K.hi, { width: 3.4 });
          tx(ctx, 'v_{1}', PM.X(1) - 2, PM.Y(0) + 14, { size: 14.5, color: K.hi });
          tx(ctx, 'Tv_{1} = 3v_{1}', PM.X(3) - 2, PM.Y(0) - 12, { size: 13.5, color: K.eig, align: 'right' });
        });
        rowsAt(ctx, [
          ['E-invariant lines:  span(e_{1}),  span((1, 1))', K.U],
          ['span(e_{2}) is not:  Se_{2} = (1, 2)', K.bad],
          ['U = span(e_{1}) has the smallest dimension, 1', C.GREY_A]
        ], 480, 356, 23);
        fade(ctx, p.g3, () => tx(ctx, 'Sv_{1} = v_{1},  Tv_{1} = 3v_{1}', 480, 440, { size: 14.5, color: K.eig, bold: true }));
      });
      // ---- right: part (b)
      emph(ctx, p.eb, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.T });
        tx(ctx, '5E.9(b):  project onto W, then induct', 794, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
        PR.draw(ctx);
        line(ctx, PR, 1, 0, K.eig, { dash: [6, 4], width: 2 });
        clipP(ctx, PR, () => seg(ctx, PR.X(0), PR.Y(-1), PR.X(0), PR.Y(5), K.U, { width: 3.4 }));
        tx(ctx, 'span(v_{1})', PR.x + PR.w - 2, PR.Y(0) + 14, { size: 13, color: K.eig, align: 'right' });
        tx(ctx, 'W', PR.X(0) + 8, PR.y + 10, { size: 15, color: K.U, align: 'left' });
        arr(ctx, PR, 0, 1, K.v, { width: 3 });
        tx(ctx, 'e_{2}', PR.X(0) - 8, PR.Y(1), { size: 14, color: K.v, align: 'right' });
        fade(ctx, 0.35 + 0.65 * p.pj, () => {
          [[2, 'Se_{2}', '2e_{2}'], [4, 'Te_{2}', '4e_{2}']].forEach(([h, a, b]) => {
            arr(ctx, PR, 1, h, K.w, { width: 2.4 });
            tx(ctx, a, PR.X(1) + 8, PR.Y(h), { size: 14, color: K.w, align: 'left' });
            fade(ctx, p.pj, () => {
              vec(ctx, PR.X(1) - 3, PR.Y(h), PR.X(0) + 6, PR.Y(h), K.T, { width: 1.6, head: 7, dash: [4, 3] });
              dot(ctx, PR.X(0), PR.Y(h), K.U, 5.5);
              tx(ctx, 'P: ' + b, PR.X(0) - 8, PR.Y(h) - 1, { size: 13.5, color: K.U, align: 'right' });
            });
          });
        });
        fade(ctx, p.pj, () => tx(ctx, 'Se_{2} = (1, 2),  Te_{2} = (1, 4);  P kills span(v_{1})', 794, 350, { size: 13, color: C.GREY_A }));
        fade(ctx, 0.35 + 0.65 * p.mt, () => {
          const bg = (r, c) => (r === c ? K.eig : r > c ? K.s : null);
          tx(ctx, 'M(S) =', 724, 394, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 730, 372, [['1', '1'], ['0', '2']], { cw: 28, ch: 22, size: 14.5, bg });
          tx(ctx, 'M(T) =', 860, 394, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 866, 372, [['3', '1'], ['0', '4']], { cw: 28, ch: 22, size: 14.5, bg });
        });
        fade(ctx, p.mt, () => tx(ctx, 'basis v_{1}, v_{2} = e_{1}, e_{2}: both upper-triangular', 794, 446, { size: 13.5, font: 'sans', color: K.T, bold: true }));
      });
    }, { ea: 1, eb: 0, g2: 0, g3: 0, pj: 0, mt: 0 });
    const n = F.note(s, 'This collection is nonempty (V itself is in it since dim V > 0); pick U in it of smallest dimension.');
    s.step('5E.9(a) Elegant infinite-family trick: consider all nonzero subspaces W ≤ V that are invariant under every element of E.', t => {
      F.say(t, n, 'This collection is nonempty (V itself is in it since dim V > 0); pick U in it of smallest dimension.');
    });
    s.step('5E.9(a) Take any S ∈ E: because U is S-invariant and 0 &lt; dim<sub>C</sub> U &lt; ∞, Theorem 5.19 gives an eigenvalue λ<sub>S</sub> of S|<sub>U</sub>; set U<sub>S</sub> = U ∩ E(λ<sub>S</sub>, S) ≠ {0}.', t => {
      t.to(L, { g2: 1 }, { dur: 1.0 });
      F.say(t, n, 'Check U_{S} is invariant under every T ∈ E: if u ∈ U_{S}, Tu in U (U is E-invariant) and Tu in E(λ_{S}, S).');
    });
    s.step('5E.9(a) Thus U<sub>S</sub> is a nonzero E-invariant subspace inside U; minimality of dim U forces U<sub>S</sub> = U, so S|<sub>U</sub> = λ<sub>S</sub> I.', t => {
      t.to(L, { g3: 1 }, { dur: 1.4 });
      F.say(t, n, 'That means every v_{1} ∈ U ∖ {0} satisfies Sv_{1} = λ_{S} v_{1} for every S ∈ E: a common eigenvector.');
    });
    s.step('5E.9(b) Simultaneous upper-triangularization by induction on n = dim V (n = 1 trivial; assume the result for smaller dimensions).', t => {
      t.to(L, { ea: 0, eb: 1, pj: 1 }, { dur: 1.3 });
      F.say(t, n, 'Pick common eigenvector v_{1} (part a), split V = span(v_{1}) ⊕ W (2.34), and let P project onto W along span(v_{1}).');
    });
    s.step('5E.9(b) Define S^ w = P(Sw) on W for each S ∈ E: as in 5.80, (S^ T^)w = P(STw) = P(TSw) = (T^ S^)w, so E^ commutes on W.', t => {
      t.to(L, { mt: 1 }, { dur: 1.0 });
      F.say(t, n, 'Inductive basis v_{2}, …, v_{n} of W makes v_{1}, v_{2}, …, v_{n} a basis in which every S ∈ E is upper-triangular.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 5E.10
  (function () {
    if (!document.getElementById('s-5e10-real-counterexample-theorem-581')) return;
    const s = new Scene('#s-5e10-real-counterexample-theorem-581');
    F.title(s, 'Exercise 5E.10: on R^{2}, S + T and ST have eigenvalues although S and T have none');
    const P1 = plane({ x: 26, y: 86, w: 280, h: 214, xr: [-2.6, 2.6], yr: [-2.6, 2.6] });
    const P2 = plane({ x: 340, y: 86, w: 280, h: 214, xr: [-2.6, 2.6], yr: [-2.6, 2.6] });
    const P3 = plane({ x: 656, y: 82, w: 276, h: 150, xr: [-2.4, 2.4], yr: [-2.4, 2.4] });
    const PC = plane({ x: 660, y: 286, w: 270, h: 128, xr: [-1.7, 1.7], yr: [-1.35, 1.35] });
    const v = [2, 1], Sv = [-1, 2], Tv = [1, -2];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: S and T
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.v });
        tx(ctx, '5E.10:  S turns by 90°,  T = -S', 166, 70, { size: 14.5, font: 'sans', color: K.v, bold: true });
        P1.draw(ctx);
        fade(ctx, p.c2, () => {
          line(ctx, P1, v[0], v[1], K.bad, { dash: [6, 4], width: 1.8 });
          tx(ctx, 'span(v)', P1.X(-2.5), P1.Y(-1.25) + 14, { size: 13, color: K.bad, align: 'left' });
          cross(ctx, P1.X(Sv[0]), P1.Y(Sv[1]), 7, K.bad); cross(ctx, P1.X(Tv[0]), P1.Y(Tv[1]), 7, K.bad);
        });
        const av = Math.atan2(1, 2);
        arcAround(ctx, P1, 1.25, av + 0.08, av + Math.PI / 2 - 0.08, K.T);
        arcAround(ctx, P1, 1.25, av - 0.08, av - Math.PI / 2 + 0.08, K.T);
        tx(ctx, 'S', P1.X(1.45 * Math.cos(av + 0.8)), P1.Y(1.45 * Math.sin(av + 0.8)), { size: 15, color: K.T });
        tx(ctx, 'T', P1.X(1.5 * Math.cos(av - 0.8)), P1.Y(1.5 * Math.sin(av - 0.8)), { size: 15, color: K.T });
        arr(ctx, P1, ...Sv, K.w); arr(ctx, P1, ...Tv, K.w); arr(ctx, P1, ...v, K.v, { width: 3.2 });
        tx(ctx, 'v = (2, 1)', P1.X(2.55), P1.Y(1) - 18, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'Sv = (-1, 2)', P1.X(-1) - 8, P1.Y(2) + 4, { size: 14, color: K.w, align: 'right' });
        tx(ctx, 'Tv = (1, -2)', P1.X(1) - 10, P1.Y(-2) + 2, { size: 14, color: K.w, align: 'right' });
        rowsAt(ctx, [
          ['S(x, y) = (-y, x),  T(x, y) = (y, -x)', C.GREY_A, { font: 'math', size: 14 }],
          ['ST = TS = -S^{2} = I', K.T, { font: 'math', size: 14 }]
        ], 166, 322, 24);
        fade(ctx, p.c2, () => {
          rowsAt(ctx, [
            ['no line through 0 is mapped into itself', K.bad],
            ['S^{2} = T^{2} = -I, and λ^{2} = -1 has no real λ', K.bad, { font: 'math' }]
          ], 166, 378, 24);
          tx(ctx, 'eig(S) = eig(T) = ∅  over R', 166, 444, { size: 15, color: K.bad, bold: true });
        });
      });
      // ---- middle: S + T = 0
      emph(ctx, p.e3, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.eig });
        tx(ctx, 'the sum:  S + T = S + (-S) = 0', 480, 70, { size: 14.5, font: 'sans', color: K.eig, bold: true });
        P2.draw(ctx);
        arr(ctx, P2, ...Sv, K.w); arr(ctx, P2, ...v, K.v, { width: 3.2 });
        // Tv drawn from the tip of Sv: the sum returns to 0
        vec(ctx, P2.X(Sv[0]), P2.Y(Sv[1]), P2.X(0) + 5, P2.Y(0) - 10, K.w, { width: 2.4, dash: [6, 4] });
        tx(ctx, 'v', P2.X(2) + 8, P2.Y(1) + 2, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'Sv', P2.X(-1) - 8, P2.Y(2), { size: 14.5, color: K.w, align: 'right' });
        tx(ctx, '+ Tv', P2.X(-0.5) - 10, P2.Y(1) + 6, { size: 14.5, color: K.w, align: 'right' });
        fade(ctx, 0.3 + 0.7 * p.e3, () => {
          ring(ctx, P2.X(0), P2.Y(0), 9, K.eig);
          tx(ctx, '(S + T)v = 0 = 0v', P2.X(0.25), P2.Y(-0.55), { size: 14, color: K.eig, align: 'left' });
        });
        rowsAt(ctx, [
          ['every v ≠ 0:  (S + T)v = 0v', K.eig, { font: 'math', size: 14 }],
          ['0 ∈ eig(S + T)', K.eig, { font: 'math', size: 14 }]
        ], 480, 322, 24);
        fade(ctx, p.f4, () => {
          rowsAt(ctx, [
            ['0 = λ + μ needs λ ∈ eig(S), μ ∈ eig(T)', C.GREY_A, { font: 'math' }],
            ['but both sets are empty', K.bad]
          ], 480, 378, 24);
          tx(ctx, 'the sum law of 5.81 fails over R', 480, 444, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        });
      });
      // ---- right: ST = I, then the view over C
      emph(ctx, p.e4, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.T });
        tx(ctx, 'the product:  ST = -S^{2} = I', 794, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
        P3.draw(ctx);
        arr(ctx, P3, ...Tv, K.w, { width: 2.4 }); arr(ctx, P3, ...v, K.v, { width: 3 });
        const a3 = Math.atan2(1, 2);
        arcAround(ctx, P3, 0.95, a3 - 0.08, a3 - Math.PI / 2 + 0.08, K.T, { head: 7 });
        arcAround(ctx, P3, 1.6, a3 - Math.PI / 2 + 0.08, a3 - 0.08, K.T, { head: 7 });
        tx(ctx, 'T', P3.X(0.62 * Math.cos(a3 - 0.8)), P3.Y(0.62 * Math.sin(a3 - 0.8)), { size: 14, color: K.T });
        tx(ctx, 'S', P3.X(1.95 * Math.cos(a3 - 0.8)), P3.Y(1.95 * Math.sin(a3 - 0.8)), { size: 14, color: K.T });
        ring(ctx, P3.X(2), P3.Y(1), 9, K.eig);
        tx(ctx, 'STv = v', P3.X(2) - 12, P3.Y(1) - 14, { size: 14, color: K.eig, align: 'right' });
        tx(ctx, 'Tv', P3.X(1) - 8, P3.Y(-2), { size: 14, color: K.w, align: 'right' });
        rowsAt(ctx, [
          ['1 ∈ eig(ST), yet 1 = λμ has no λ, μ', K.bad, { font: 'math', size: 13.5 }]
        ], 794, 254, 22);
        fade(ctx, 0.3 + 0.7 * p.c5, () => {
          PC.draw(ctx);
          tx(ctx, 'over C', PC.x + 4, PC.y + 10, { size: 13, font: 'sans', color: C.GREY_B, align: 'left' });
          dot(ctx, PC.X(0), PC.Y(1), K.eig, 5.5); dot(ctx, PC.X(0), PC.Y(-1), K.eig, 5.5);
          tx(ctx, 'i', PC.X(0) + 10, PC.Y(1), { size: 15, color: K.eig, align: 'left' });
          tx(ctx, '-i', PC.X(0) + 10, PC.Y(-1), { size: 15, color: K.eig, align: 'left' });
          fade(ctx, p.c5, () => {
            ring(ctx, PC.X(0), PC.Y(0), 8, K.hi); dot(ctx, PC.X(1), PC.Y(0), K.hi, 5.5);
            tx(ctx, 'i + (-i) = 0', PC.X(0) - 12, PC.Y(0) + 16, { size: 13.5, color: K.hi, align: 'right' });
            tx(ctx, 'i(-i) = 1', PC.X(1), PC.Y(0) + 16, { size: 13.5, color: K.hi });
          });
        });
        fade(ctx, p.c5, () => tx(ctx, 'eig(S) = eig(T) = {i, -i}: 5.81 holds over C', 794, 448, { size: 13.5, font: 'sans', color: K.eig, bold: true }));
      });
    }, { e1: 1, c2: 0, e3: 0, f4: 0, e4: 0, c5: 0 });
    const n = F.note(s, 'First check commutativity: S(−S) = −S^{2} = (−S)S, so S and T commute.');
    s.step('5E.10 Define S ∈ L(R<sup>2</sup>) by S(x, y) = (−y, x) and T = −S in L(R<sup>2</sup>) by T(x, y) = (y, −x)', t => {
      F.say(t, n, 'First check commutativity: S(−S) = −S^{2} = (−S)S, so S and T commute.');
    });
    s.step('5E.10 Check individual real eigenvalues: as shown in Example 5.9(a), S has no real eigenvalues.', t => {
      t.to(L, { c2: 1 }, { dur: 1.0 });
      F.say(t, n, 'And T = −S satisfies T^{2} = −I, so T also has no real eigenvalues (eig(S) = eig(T) = ∅).');
    });
    s.step('5E.10 Now inspect the sum S + T = S + (−S) = 0 on R<sup>2</sup>:', t => {
      t.to(L, { e1: 0, e3: 1 }, { dur: 1.0 });
      F.say(t, n, 'Every nonzero vector in R^{2} is an eigenvector of S + T = 0 with real eigenvalue 0.');
    });
    s.step('5E.10 Because eig(S) and eig(T) are empty, 0 cannot equal an eigenvalue of S plus an eigenvalue of T.', t => {
      t.to(L, { f4: 1, e4: 1 }, { dur: 1.0 });
      F.say(t, n, 'Simultaneously inspect the product ST = −S^{2} = −(−I) = I on R^{2}:');
    });
    s.step('5E.10 ST = I has real eigenvalue 1, which cannot equal an eigenvalue of S times an eigenvalue of T.', t => {
      t.to(L, { e3: 0, c5: 1 }, { dur: 1.1 });
      F.say(t, n, '(Over C, eig(S) = {i, −i} and eig(T) = {−i, i} pair as i + (−i) = 0 and i(−i) = 1, as 5.81 predicts.)');
    });
    s.done();
  })();
})();
