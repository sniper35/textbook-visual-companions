/* Axler, Linear Algebra Done Right 4e, ch05x6 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, eig: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // The line through 0 in direction (a, b), dashed, clipped to P.
  function line0(ctx, P, a, b, color, o = {}) {
    clipP(ctx, P, () => seg(ctx, P.X(-9 * a), P.Y(-9 * b), P.X(9 * a), P.Y(9 * b), color, { width: o.width ?? 2, dash: o.dash || [6, 5] }));
  }
  function ring(ctx, x, y, r, color) { dot(ctx, x, y, color, r, { hollow: true }); }
  // Lines of text: rows = [[str, color, extra opts], ...] starting at y0, dy apart.
  function rowsAt(ctx, rows, x, y0, dy, o = {}) {
    rows.forEach((r, i) => {
      if (!r) return;
      tx(ctx, r[0], x, y0 + i * dy, Object.assign({ size: 13.5, font: 'sans', color: r[1] || C.GREY_A }, o, r[2] || {}));
    });
  }
  // Graph of f on plane P over [a, b], drawn up to fraction u.
  function curve(ctx, P, f, a, b, color, o = {}) {
    const u = o.u ?? 1;
    if (u <= 0.001) return;
    clipP(ctx, P, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.6; ctx.beginPath();
      const n = 160, e = a + (b - a) * u;
      for (let i = 0; i <= n; i++) { const z = a + (e - a) * i / n; const X = P.X(z), Y = P.Y(f(z)); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.restore();
    });
  }
  // A counterclockwise arc arrow around (cx, cy) of radius R from angle a0 to a1 (radians, math convention).
  function arcArrow(ctx, cx, cy, R, a0, a1, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.beginPath();
    ctx.arc(cx, cy, R, -a0, -(a1 - 0.3), true); ctx.stroke(); ctx.restore();
    const b = a1 - 0.34;
    vec(ctx, cx + R * Math.cos(b), cy - R * Math.sin(b), cx + R * Math.cos(a1), cy - R * Math.sin(a1), color, { width: o.width ?? 2, head: o.head ?? 8 });
  }
  // A rounded chip with text in it (a factor of a polynomial, a basis vector).
  function chip(ctx, x, y, w, h, str, color, o = {}) {
    panel(ctx, x, y, w, h, { color, radius: 7, fill: color, fillAlpha: o.fillAlpha ?? 0.14, width: o.width ?? 1.6, dash: o.dash });
    tx(ctx, str, x + w / 2, y + h / 2 + 1, { size: o.size ?? 14, color: o.textColor || C.WHITE });
  }
  // A short horizontal arrow with a label above it.
  function harrow(ctx, x1, x2, y, color, label) {
    vec(ctx, x1, y, x2, y, color, { width: 2, head: 8 });
    if (label) tx(ctx, label, (x1 + x2) / 2, y - 12, { size: 13.5, color });
  }
  // An emphasised panel: dim at 0.55 until its key k is 1.
  const emph = (ctx, k, fn) => fade(ctx, 0.55 + 0.45 * k, fn);

  // ---------------------------------------------------------------- Scene 1: 5C.1-5C.5
  (function () {
    if (!document.getElementById('s-5c1-5c5-algebra-and-traps')) return;
    const s = new Scene('#s-5c1-5c5-algebra-and-traps');
    F.title(s, 'Exercises 5C.1-5C.5: a real counterexample, diagonals of A + B, AB, T^{-1}, and two diagonal traps');
    const P1 = plane({ x: 30, y: 84, w: 272, h: 176, xr: [-1.6, 1.6], yr: [-1.35, 1.35] });
    const P4 = plane({ x: 658, y: 84, w: 272, h: 168, xr: [-1.5, 1.5], yr: [-1.3, 1.3] });
    const P5 = plane({ x: 658, y: 84, w: 272, h: 168, xr: [-1.4, 2.4], yr: [-1.3, 2.3] });
    const A = [['2', '1', '3'], ['0', '-1', '4'], ['0', '0', '5']];
    const B = [['1', '2', '0'], ['0', '3', '1'], ['0', '0', '2']];
    const ApB = [['3', '3', '3'], ['0', '2', '5'], ['0', '0', '7']];
    const AB = [['2', '7', '7'], ['0', '-3', '7'], ['0', '0', '10']];
    const Ainv = [['1/2', '1/2', '-7/10'], ['0', '-1', '4/5'], ['0', '0', '1/5']];
    const triCol = (r, c) => (r === c ? K.s : r > c ? C.GREY_C : C.WHITE);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5C.1, the rotation on R^2
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.bad });
        tx(ctx, '5C.1 over R:  T(x, y) = (-y, x)', 166, 70, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        P1.draw(ctx);
        const V0 = [1.2, 0.5], V1 = [-0.5, 1.2], V2 = [-1.2, -0.5], o = [P1.X(0), P1.Y(0)];
        line0(ctx, P1, V0[0], V0[1], K.U);
        line0(ctx, P1, V1[0], V1[1], K.w, { dash: [3, 5] });
        tx(ctx, 'span(v)', P1.X(0.8), P1.Y(0.33) + 16, { size: 13.5, color: K.U, align: 'left' });
        tx(ctx, 'T(span v)', P1.X(0.5) + 8, P1.Y(-1.2), { size: 13.5, color: K.w, align: 'left' });
        const th = Math.atan2(0.5, 1.2), R0 = 0.5 * P1.k;
        arcArrow(ctx, ...o, R0, th + 0.12, th + Math.PI / 2 - 0.12, K.T);
        arcArrow(ctx, ...o, R0, th + Math.PI / 2 + 0.12, th + Math.PI - 0.12, K.T);
        vec(ctx, ...o, P1.X(V0[0]), P1.Y(V0[1]), K.v, { width: 3 });
        tx(ctx, 'v', P1.X(V0[0]) + 9, P1.Y(V0[1]) - 6, { size: 15, color: K.v, align: 'left' });
        vec(ctx, ...o, P1.X(V1[0]), P1.Y(V1[1]), K.w, { width: 3 });
        tx(ctx, 'Tv', P1.X(V1[0]) + 10, P1.Y(V1[1]) + 2, { size: 15, color: K.w, align: 'left' });
        vec(ctx, ...o, P1.X(V2[0]), P1.Y(V2[1]), K.bad, { width: 3 });
        tx(ctx, 'T^{2}v = -v', P1.X(V2[0]) + 2, P1.Y(V2[1]) + 18, { size: 14.5, color: K.bad, align: 'left' });
        tx(ctx, 'M(T)', 82, 282, { size: 14.5, color: K.T });
        matrix(ctx, 52, 294, [['0', '-1'], ['1', '0']], { cw: 30, ch: 24, size: 14.5 });
        tx(ctx, 'M(T^{2}) = -I', 232, 282, { size: 14.5, color: K.T });
        matrix(ctx, 202, 294, [['-1', '0'], ['0', '-1']], { cw: 30, ch: 24, size: 14.5, color: (r, c) => (r === c ? K.s : C.GREY_C), bg: (r, c) => (r === c ? K.s : null) });
        tx(ctx, 'diagonal', 232, 356, { size: 13, font: 'sans', color: K.s });
        rowsAt(ctx, [
          ['so M(T^{2}) is upper-triangular', C.GREY_A],
          ['an upper-triangular M(T) needs Tv_{1} = λ_{1}v_{1}', C.GREY_A, { font: 'math' }],
          ['but T turns every line through 0 by 90°', K.U]
        ], 166, 380, 23);
        tx(ctx, 'no basis works: the claim is false', 166, 450, { size: 14.5, font: 'sans', color: K.bad, bold: true });
      });
      // ---- middle: 5C.2, then 5C.3
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.T });
        fade(ctx, 1 - p.s3, () => {
          tx(ctx, '5C.2:  A, B upper-triangular, n = 3', 480, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
          tx(ctx, 'A', 410, 92, { size: 15, color: K.T });
          matrix(ctx, 368, 102, A, { cw: 28, ch: 22, size: 14, color: triCol });
          tx(ctx, 'B', 550, 92, { size: 15, color: K.T });
          matrix(ctx, 508, 102, B, { cw: 28, ch: 22, size: 14, color: triCol });
          const bgLow = (r, c) => (r > c ? K.bad : r === c ? K.s : null);
          tx(ctx, 'A + B', 410, 186, { size: 15, color: K.T });
          matrix(ctx, 368, 196, ApB, { cw: 28, ch: 22, size: 14, color: triCol, bg: bgLow });
          tx(ctx, 'AB', 550, 186, { size: 15, color: K.T });
          matrix(ctx, 508, 196, AB, { cw: 28, ch: 22, size: 14, color: triCol, bg: bgLow });
          rowsAt(ctx, [
            ['diag(A + B) = (2 + 1, -1 + 3, 5 + 2)', K.s, { font: 'math' }],
            ['diag(AB) = (2·1, (-1)·3, 5·2)', K.s, { font: 'math' }]
          ], 480, 286, 22);
          fade(ctx, 0.3 + 0.7 * p.q, () => {
            tx(ctx, '(AB)_{3,1} = Σ_{r} A_{3,r} B_{r,1}', 480, 338, { size: 14, color: C.GREY_A });
            ['r = 1', 'r = 2', 'r = 3'].forEach((h, i) => tx(ctx, h, 438 + i * 40 + 17, 360, { size: 12.5, font: 'sans', color: C.GREY_C }));
            tx(ctx, 'A_{3,r}', 430, 383, { size: 14, color: C.GREY_A, align: 'right' });
            slots(ctx, 438, 371, ['0', '0', '5'], { cw: 34, ch: 24, gap: 6, size: 14, color: i => (i < 2 ? K.bad : C.GREY_C), fill: i => (i < 2 ? K.bad : null) });
            tx(ctx, 'B_{r,1}', 430, 413, { size: 14, color: C.GREY_A, align: 'right' });
            slots(ctx, 438, 401, ['1', '0', '0'], { cw: 34, ch: 24, gap: 6, size: 14, color: i => (i === 2 ? K.bad : C.GREY_C), fill: i => (i === 2 ? K.bad : null) });
            tx(ctx, 'r < 3 kills A_{3,r};  r = 3 > 1 kills B_{3,1}', 480, 442, { size: 13.5, color: K.bad });
            tx(ctx, '(AB)_{3,1} = 0·1 + 0·0 + 5·0 = 0', 480, 462, { size: 13.5, color: C.GREY_A });
          });
        });
        fade(ctx, p.s3, () => {
          tx(ctx, '5C.3:  T^{-1} in the same basis', 480, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
          tx(ctx, 'A = M(T)', 390, 92, { size: 14.5, color: K.T });
          matrix(ctx, 348, 102, A, { cw: 28, ch: 24, size: 14, color: triCol });
          tx(ctx, 'B = M(T^{-1})', 555, 92, { size: 14.5, color: K.T });
          matrix(ctx, 492, 102, Ainv, { cw: 42, ch: 24, size: 13.5, color: triCol, bg: (r, c) => (r === c ? K.s : null) });
          rowsAt(ctx, [
            ['BA = I, so B_{k,k}λ_{k} = 1 by 5C.2(b):', C.GREY_A, { font: 'math' }],
            ['(1/2)·2 = 1,  (-1)·(-1) = 1,  (1/5)·5 = 1', K.s, { font: 'math' }]
          ], 480, 196, 22);
          const cx = 470, cy = 312;
          blob(ctx, cx, cy, 140, 62, K.U, { fillAlpha: 0.05 });
          blob(ctx, cx - 10, cy + 4, 108, 48, K.U, { fillAlpha: 0.07 });
          blob(ctx, cx - 30, cy + 8, 66, 32, K.U, { fillAlpha: 0.1 });
          tx(ctx, 'U_{1}', cx + 14, cy + 8, { size: 14, color: K.U });
          tx(ctx, 'U_{2}', cx + 68, cy + 6, { size: 14, color: K.U });
          tx(ctx, 'U_{3} = V', cx + 92, cy - 34, { size: 14, color: K.U });
          dot(ctx, cx - 74, cy + 22, K.v, 4); dot(ctx, cx - 66, cy - 6, K.w, 4);
          bow(ctx, cx - 74, cy + 22, cx - 67, cy - 1, K.T, { bend: -10, width: 1.8, head: 7 });
          bow(ctx, cx - 66, cy - 6, cx - 73, cy + 17, K.T, { bend: -10, width: 1.8, head: 7, dash: [4, 3] });
          tx(ctx, 'T', cx - 52, cy + 22, { size: 13.5, color: K.T, align: 'left' });
          tx(ctx, 'T^{-1}', cx - 52, cy - 4, { size: 13.5, color: K.T, align: 'left' });
          rowsAt(ctx, [
            ['T|_{U_{k}} is injective on a k-dim space,', C.GREY_A, { font: 'math' }],
            ['so it maps U_{k} onto U_{k} (3.65)', C.GREY_A, { font: 'math' }],
            ['T^{-1}(U_{k}) = U_{k}: B is upper-triangular (5.39)', K.U, { font: 'math' }]
          ], 480, 400, 23);
        });
      });
      // ---- right: 5C.4, then 5C.5
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.eig });
        fade(ctx, 1 - p.s5, () => {
          tx(ctx, '5C.4:  swap T(x, y) = (y, x)', 794, 70, { size: 14.5, font: 'sans', color: K.eig, bold: true });
          P4.draw(ctx);
          line0(ctx, P4, 1, 1, K.eig); line0(ctx, P4, 1, -1, K.eig);
          tx(ctx, 'λ = 1', P4.X(1.25) + 6, P4.Y(1.25) + 4, { size: 13.5, color: K.eig, align: 'left' });
          tx(ctx, 'λ = -1', P4.X(1.25) + 6, P4.Y(-1.25) - 4, { size: 13.5, color: K.eig, align: 'left' });
          const o = [P4.X(0), P4.Y(0)];
          vec(ctx, ...o, P4.X(1), P4.Y(0), K.v, { width: 2.2 });
          tx(ctx, 'e_{1}', P4.X(1) + 4, P4.Y(0) + 15, { size: 14, color: K.v, align: 'left' });
          vec(ctx, ...o, P4.X(0), P4.Y(1), K.w, { width: 2.2 });
          tx(ctx, 'Te_{1} = e_{2}', P4.X(0) - 6, P4.Y(1) - 2, { size: 14, color: K.w, align: 'right' });
          vec(ctx, ...o, P4.X(0.9), P4.Y(0.9), K.eig, { width: 3.4 });
          tx(ctx, 'a = Ta', P4.X(0.9) + 8, P4.Y(0.9) + 14, { size: 14, color: K.eig, align: 'left' });
          vec(ctx, ...o, P4.X(0.9), P4.Y(-0.9), K.eig, { width: 3.4 });
          tx(ctx, 'b', P4.X(0.9) + 8, P4.Y(-0.9) - 4, { size: 14, color: K.eig, align: 'left' });
          vec(ctx, ...o, P4.X(-0.9), P4.Y(0.9), K.eig, { width: 3, dash: [5, 4] });
          tx(ctx, 'Tb = -b', P4.X(-0.9) - 4, P4.Y(0.9) + 16, { size: 14, color: K.eig, align: 'right' });
          tx(ctx, 'M(T) =', 744, 292, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 752, 268, [['0', '1'], ['1', '0']], { cw: 30, ch: 24, size: 14.5, color: (r, c) => (r === c ? K.bad : C.WHITE), bg: (r, c) => (r === c ? K.bad : null) });
          tx(ctx, 'T^{2} = I', 870, 292, { size: 14.5, color: K.T });
          rowsAt(ctx, [
            ['diagonal entries: 0 and 0', K.bad],
            ['T^{2} = I, so T is invertible with T^{-1} = T', C.GREY_A, { font: 'math' }],
            ['a = (1, 1), b = (1, -1) stay on their lines', K.eig],
            ['M(T) is not upper-triangular: 5.41 is silent', C.GREY_B]
          ], 794, 338, 23);
          tx(ctx, 'zero diagonal, yet invertible', 794, 450, { size: 14.5, font: 'sans', color: K.eig, bold: true });
        });
        fade(ctx, p.s5, () => {
          tx(ctx, '5C.5:  T(x, y) = (x + y, x + y)', 794, 70, { size: 14.5, font: 'sans', color: K.eig, bold: true });
          P5.draw(ctx);
          line0(ctx, P5, 1, 1, K.eig); line0(ctx, P5, 1, -1, K.bad);
          tx(ctx, 'range T', P5.X(1.6) + 8, P5.Y(1.35), { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, 'null T', P5.X(-1.0) + 6, P5.Y(1.25), { size: 13.5, color: K.bad, align: 'left' });
          const o = [P5.X(0), P5.Y(0)];
          vec(ctx, ...o, P5.X(2), P5.Y(2), K.eig, { width: 3, dash: [6, 4] });
          vec(ctx, ...o, P5.X(1), P5.Y(1), K.eig, { width: 3.4 });
          tx(ctx, 'a', P5.X(1) + 9, P5.Y(1) + 6, { size: 14, color: K.eig, align: 'left' });
          tx(ctx, 'Ta = 2a', P5.X(2) + 6, P5.Y(2) + 4, { size: 14, color: K.eig, align: 'left' });
          vec(ctx, ...o, P5.X(1), P5.Y(-1), K.bad, { width: 3 });
          tx(ctx, 'b', P5.X(1) + 8, P5.Y(-1) + 4, { size: 14, color: K.bad, align: 'left' });
          ring(ctx, ...o, 7, K.bad);
          tx(ctx, 'Tb = 0', P5.X(0) - 12, P5.Y(0) - 2, { size: 14, color: K.bad, align: 'right' });
          tx(ctx, 'M(T) =', 744, 292, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 752, 268, [['1', '1'], ['1', '1']], { cw: 30, ch: 24, size: 14.5, color: (r, c) => (r === c ? K.s : C.WHITE), bg: (r, c) => (r === c ? K.s : null) });
          rowsAt(ctx, [
            ['diagonal entries: 1 and 1, both nonzero', K.s],
            ['T(1, -1) = (0, 0), so null T ≠ {0}', K.bad, { font: 'math' }],
            ['T(1, 1) = (2, 2): eigenvalues 2 and 0', K.eig, { font: 'math' }],
            ['a = (1, 1) and b = (1, -1) on their lines', C.GREY_B]
          ], 794, 338, 23);
          tx(ctx, 'nonzero diagonal, yet not invertible', 794, 450, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        });
      });
    }, { e1: 1, e2: 0, e3: 0, s3: 0, s5: 0, q: 0 });
    const n = F.note(s, 'T^{2} = −I has diagonal (hence upper-triangular) matrix [[−1,0],[0,−1]], yet T has no eigenvalues, so no basis works.');
    s.step('5C.1 Verdict: false (over F = R): let T(x, y) = (−y, x) on R<sup>2</sup>', t => {
      F.say(t, n, 'T^{2} = −I has diagonal (hence upper-triangular) matrix [[−1,0],[0,−1]], yet T has no eigenvalues, so no basis works.');
    });
    s.step('5C.2(a)-(b): For j &gt; k, (A+B)<sub>j,k</sub> = 0+0 = 0; in (AB)<sub>j,k</sub> = Σ<sub>r</sub> A<sub>j,r</sub>B<sub>r,k</sub>, either r &lt; j (so A<sub>j,r</sub> = 0) or r ≥ j &gt; k (so B<sub>r,k</sub> = 0).', t => {
      t.to(L, { e1: 0, e2: 1, q: 1 }, { dur: 1.1 });
      F.say(t, n, 'On diagonal j = k, only r = k survives: (AB)_{k,k} = A_{k,k} B_{k,k} = α_{k} β_{k}.');
    });
    s.step('5C.3 T invertible ⇒ T|<sub>span(v<sub>1</sub>, …, v<sub>k</sub>)</sub> injective on dim-k space ⇒ surjective (3.65) ⇒ T<sup>−1</sup> maps span(v<sub>1</sub>, …, v<sub>k</sub>) into itself.', t => {
      t.to(L, { s3: 1 }, { dur: 1.1 });
      F.say(t, n, 'By 5.39, B = M(T^{−1}) is upper-triangular; since B M(T) = I_{n} (3.86), B_{k,k} λ_{k} = 1 (5C.2b).');
    });
    s.step("5C.4 Swap T(x, y) = (y, x) on F<sup>2</sup> has standard matrix [[0, 1], [1, 0]] with only 0's on the diagonal.", t => {
      t.to(L, { e2: 0, e3: 1 }, { dur: 1.1 });
      F.say(t, n, 'Yet T^{2} = I, so T is invertible (its eigenvalues are 1 and −1, not 0: 5.41 needs an upper-triangular matrix).');
    });
    s.step('5C.5 T(x, y) = (x + y, x + y) on F<sup>2</sup> has standard matrix [[1, 1], [1, 1]] with only nonzero entries on the diagonal.', t => {
      t.to(L, { s5: 1 }, { dur: 1.1 });
      F.say(t, n, 'Yet T(1, −1) = (0, 0), so T is not injective and not invertible.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 5C.6-5C.8
  (function () {
    if (!document.getElementById('s-5c6-5c8-flags-and-local-minpoly')) return;
    const s = new Scene('#s-5c6-5c8-flags-and-local-minpoly');
    F.title(s, 'Exercises 5C.6-5C.8: invariant subspaces of every dimension, the local minimal polynomial p_{v}');
    const P8 = plane({ x: 658, y: 84, w: 272, h: 166, xr: [-2.6, 1.6], yr: [-2.4, 1.5] });
    const PQ = plane({ x: 676, y: 286, w: 236, h: 90, xr: [-3.2, 1.2], yr: [-0.4, 5.2], equal: false });
    const PC = plane({ x: 672, y: 84, w: 244, h: 166, xr: [-2.3, 1.1], yr: [-1.55, 1.55] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5C.6, the flag of an upper-triangular basis
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.U });
        tx(ctx, '5C.6 over C, n = 4:  the flag U_{k}', 166, 70, { size: 14.5, font: 'sans', color: K.U, bold: true });
        const cells = [['λ_{1}', '*', '*', '*'], ['0', 'λ_{2}', '*', '*'], ['0', '0', 'λ_{3}', '*'], ['0', '0', '0', 'λ_{4}']];
        ['Tv_{1}', 'Tv_{2}', 'Tv_{3}', 'Tv_{4}'].forEach((h, i) => tx(ctx, h, 106 + i * 38 + 19, 94, { size: 13.5, color: K.w }));
        ['v_{1}', 'v_{2}', 'v_{3}', 'v_{4}'].forEach((h, i) => tx(ctx, h, 96, 120 + i * 26, { size: 13.5, color: K.v, align: 'right' }));
        matrix(ctx, 106, 106, cells, { cw: 38, ch: 26, size: 14, color: (r, c) => (r === c ? K.eig : r > c ? C.GREY_C : C.WHITE), bg: (r, c) => (r <= c ? K.U : null) });
        tx(ctx, 'M(T)', 288, 158, { size: 14.5, color: K.T });
        // nested flag U_1 in U_2 in U_3 in U_4 = V
        const R = [[66, 116, 252, 352], [56, 176, 240, 362], [46, 236, 228, 372], [36, 296, 216, 382]];
        R.slice().reverse().forEach((r, j) => {
          const k = 4 - j;
          panel(ctx, r[0], r[2], r[1] - r[0], r[3] - r[2], { color: K.U, fill: K.U, fillAlpha: 0.06, width: 1.6 });
          tx(ctx, k === 4 ? 'U_{4} = V' : 'U_{' + k + '}', r[1] - 6, r[2] + 13, { size: 13.5, color: K.U, align: 'right' });
        });
        [91, 146, 206, 266].forEach((x, i) => {
          vec(ctx, x - 8, 340, x + 4, 306, K.v, { width: 2.4, head: 8 });
          tx(ctx, 'v_{' + (i + 1) + '}', x + 8, 334, { size: 13.5, color: K.v, align: 'left' });
        });
        rowsAt(ctx, [
          ['column k of M(T):  Tv_{k} ∈ U_{k}', C.GREY_A, { font: 'math' }],
          ['so every U_{k} is T-invariant (5.39)', C.GREY_A, { font: 'math' }]
        ], 166, 404, 23);
        tx(ctx, 'dim U_{k} = k for k = 1, …, n', 166, 452, { size: 14.5, color: K.U, bold: true });
      });
      // ---- middle: 5C.7, the local minimal polynomial
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.p });
        tx(ctx, '5C.7:  T = diag(1, 2, 3),  v = (1, 1, 0)', 480, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        const rows = [['v', ['1', '1', '0'], K.v], ['Tv', ['1', '2', '0'], K.w], ['T^{2}v', ['1', '4', '0'], K.w]];
        rows.forEach((r, k) => {
          tx(ctx, r[0], 420, 102 + k * 28, { size: 14.5, color: r[2], align: 'right' });
          slots(ctx, 428, 90 + k * 28, r[1], { cw: 36, ch: 24, gap: 4, size: 14, color: r[2] });
        });
        tx(ctx, 'Tv ≠ λv', 560, 116, { size: 14, color: K.bad, align: 'left' });
        tx(ctx, 'T^{2}v - 3Tv + 2v', 480, 186, { size: 14, color: K.p });
        slots(ctx, 428, 198, ['0', '0', '0'], { cw: 36, ch: 24, gap: 4, size: 14, color: K.s, fill: K.s });
        rowsAt(ctx, [
          ['no monic degree-1 q has q(T)v = 0', C.GREY_A],
          ['p_{v} = z^{2} - 3z + 2 = (z - 1)(z - 2)', K.p, { font: 'math', bold: true, size: 14.5 }],
          ['two such q_{1}, q_{2}:  deg(q_{1} - q_{2}) < 2', C.GREY_B, { font: 'math' }]
        ], 480, 242, 24);
        fade(ctx, p.d, () => {
          seg(ctx, 350, 320, 610, 320, C.GREY_D, { width: 1 });
          rowsAt(ctx, [
            ['p = minpoly(T) = (z - 1)(z - 2)(z - 3)', K.p, { font: 'math' }],
            ['p = p_{v}·s + r,   s = z - 3,   r = 0', K.p, { font: 'math' }],
            ['0 = p(T)v = s(T)(p_{v}(T)v) + r(T)v', C.GREY_A, { font: 'math' }],
            ['so r(T)v = 0 with deg r < deg p_{v}', C.GREY_A, { font: 'math' }]
          ], 480, 340, 24);
          tx(ctx, 'r = 0, so p_{v} divides p', 480, 452, { size: 14.5, color: K.p, bold: true });
        });
      });
      // ---- right: 5C.8 over R, then over C
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.eig });
        fade(ctx, 1 - p.c, () => {
          tx(ctx, '5C.8 over R:  T^{2}v + 2Tv = -2v', 794, 70, { size: 14.5, font: 'sans', color: K.eig, bold: true });
          P8.draw(ctx);
          const o = [P8.X(0), P8.Y(0)];
          vec(ctx, ...o, P8.X(1), P8.Y(0), K.v, { width: 3 });
          tx(ctx, 'v', P8.X(1) + 4, P8.Y(0) - 10, { size: 15, color: K.v, align: 'left' });
          vec(ctx, ...o, P8.X(-1), P8.Y(1), K.w, { width: 3 });
          tx(ctx, 'Tv', P8.X(-1) - 6, P8.Y(1) - 4, { size: 15, color: K.w, align: 'right' });
          vec(ctx, ...o, P8.X(0), P8.Y(-2), K.w, { width: 3 });
          tx(ctx, 'T^{2}v', P8.X(0) + 8, P8.Y(-2) + 6, { size: 15, color: K.w, align: 'left' });
          vec(ctx, P8.X(0), P8.Y(-2), P8.X(-2), P8.Y(0), K.T, { width: 2.4, dash: [6, 4] });
          tx(ctx, '+ 2Tv', P8.X(-1.15) - 8, P8.Y(-1.15) + 8, { size: 14, color: K.T, align: 'right' });
          vec(ctx, ...o, P8.X(-2), P8.Y(0), K.hi, { width: 3 });
          tx(ctx, '-2v', P8.X(-2), P8.Y(0) - 14, { size: 15, color: K.hi });
          tx(ctx, 'T(x, y) = (-x - y, x - y)', 794, 268, { size: 13.5, color: C.GREY_B });
          PQ.draw(ctx);
          curve(ctx, PQ, z => z * z + 2 * z + 2, -3.2, 1.2, K.p);
          dot(ctx, PQ.X(-1), PQ.Y(1), K.p, 5);
          seg(ctx, PQ.X(-1), PQ.Y(1), PQ.X(-1), PQ.Y(0), K.p, { width: 1.2, dash: [3, 3] });
          tx(ctx, '(z + 1)^{2} + 1 ≥ 1', PQ.X(-1), PQ.Y(2.6), { size: 13.5, color: K.p });
          tx(ctx, 'z^{2} + 2z + 2', PQ.X(-1), PQ.Y(4.4), { size: 13.5, color: K.p });
          rowsAt(ctx, [
            ['no real zeros, so p_{v} = z^{2} + 2z + 2', K.p, { font: 'math' }],
            ['divides minpoly(T), which cannot split', C.GREY_A]
          ], 794, 398, 23);
          tx(ctx, 'no upper-triangular matrix over R', 794, 452, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        });
        fade(ctx, p.c, () => {
          tx(ctx, '5C.8 over C:  zeros -1 + i and -1 - i', 794, 70, { size: 14.5, font: 'sans', color: K.eig, bold: true });
          PC.draw(ctx);
          tx(ctx, 'Re', PC.x + PC.w - 4, PC.Y(0) - 12, { size: 13, font: 'sans', color: C.GREY_B, align: 'right' });
          tx(ctx, 'Im', PC.X(0) + 8, PC.y + 10, { size: 13, font: 'sans', color: C.GREY_B, align: 'left' });
          [1, -1].forEach(sg => {
            dot(ctx, PC.X(-1), PC.Y(sg), K.eig, 6.5);
            tx(ctx, sg > 0 ? '-1 + i' : '-1 - i', PC.X(-1) - 12, PC.Y(sg) + (sg > 0 ? -2 : 2), { size: 14.5, color: K.eig, align: 'right' });
          });
          ring(ctx, PC.X(-1), PC.Y(0), 5, K.p);
          tx(ctx, '-1', PC.X(-1), PC.Y(0) + 16, { size: 13, color: K.p });
          tx(ctx, '(z - (-1 + i))(z - (-1 - i)) = z^{2} + 2z + 2', 794, 270, { size: 13, color: K.p });
          tx(ctx, 'basis u_{1} = (1, -i),  u_{2} = (0, 1)', 794, 294, { size: 13.5, color: K.v });
          tx(ctx, 'M(T) =', 720, 330, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 728, 306, [['-1 + i', '-1'], ['0', '-1 - i']], { cw: 62, ch: 24, size: 14, color: (r, c) => (r === c ? K.eig : r > c ? C.GREY_C : C.WHITE), bg: (r, c) => (r === c ? K.eig : null) });
          rowsAt(ctx, [
            ['p_{v} has -1 + i or -1 - i as a zero', K.p, { font: 'math' }],
            ['a zero of minpoly(T): an eigenvalue', C.GREY_A, { font: 'math' }]
          ], 794, 386, 23);
          tx(ctx, 'it sits on the diagonal of A (5.41)', 794, 452, { size: 14.5, font: 'sans', color: K.eig, bold: true });
        });
      });
    }, { e1: 1, e2: 0, e3: 0, d: 0, c: 0 });
    const n = F.note(s, 'By Theorem 5.39, U_{k} = span(v_{1}, …, v_{k}) is T-invariant for every k ∈ {1, …, n}, and dim U_{k} = k.');
    s.step('5C.6 Upgrade of Ex 5B.29 when F = C: by Theorem 5.47, pick basis v<sub>1</sub>, …, v<sub>n</sub> of V where M(T) is upper-triangular.', t => {
      F.say(t, n, 'By Theorem 5.39, U_{k} = span(v_{1}, …, v_{k}) is T-invariant for every k ∈ {1, …, n}, and dim U_{k} = k.');
    });
    s.step('5C.7(a) Since minpoly(T)(T)v = 0, monic annihilators of v exist; pick monic p<sub>v</sub> of smallest degree with p<sub>v</sub>(T)v = 0.', t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 1.1 });
      F.say(t, n, 'If monic q_{1}, q_{2} of the least degree both kill v, (q_{1} − q_{2})(T)v = 0 with lower degree, forcing q_{1} = q_{2}.');
    });
    s.step('5C.7(b) Divide p = minpoly(T) by p<sub>v</sub> (4.9): p = p<sub>v</sub> s + r with deg r &lt; deg p<sub>v</sub>', t => {
      t.to(L, { d: 1 }, { dur: 1.1 });
      F.say(t, n, 'Evaluate on v (using 5.17b): 0 = p(T)v = s(T)(p_{v}(T)v) + r(T)v = r(T)v ⇒ r = 0 by minimality, so p_{v} | p.');
    });
    s.step('5C.8(a) Given v ≠ 0 (so deg p<sub>v</sub> ≥ 1) and (T<sup>2</sup> + 2T + 2I)v = 0: the same division argument shows p<sub>v</sub> divides z<sup>2</sup> + 2z + 2.', t => {
      t.to(L, { e2: 0, e3: 1 }, { dur: 1.1 });
      F.say(t, n, 'Over R, (z+1)^{2} + 1 has no real zeros, so p_{v} = z^{2}+2z+2 divides minpoly(T), which then cannot split (5.44).');
    });
    s.step('5C.8(b) Over C, z<sup>2</sup> + 2z + 2 = (z − (−1+i))(z − (−1-i)); since p<sub>v</sub> | z<sup>2</sup>+2z+2 and deg p<sub>v</sub> ≥ 1, p<sub>v</sub> has −1+i or −1-i as a zero.', t => {
      t.to(L, { c: 1 }, { dur: 1.1 });
      F.say(t, n, 'That zero of p_{v} is a zero of minpoly(T) (5C.7b), hence an eigenvalue, so it is on the diagonal of A (5.41).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 5C.9-5C.11
  (function () {
    if (!document.getElementById('s-5c9-5c11-similarity-and-lower-tri')) return;
    const s = new Scene('#s-5c9-5c11-similarity-and-lower-tri');
    F.title(s, 'Exercises 5C.9-5C.11: A^{-1}BA upper-triangular, and lower-triangular matrices from reversed bases');
    const P = plane({ x: 30, y: 82, w: 272, h: 200, xr: [-0.9, 2.7], yr: [-2.4, 2.3] });
    const triCol = (r, c) => (r === c ? K.eig : C.WHITE);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the example B = [[3, 1], [-1, 1]]
      emph(ctx, Math.max(p.e1, p.r), () => {
        panel(ctx, 16, 50, 300, 422, { color: K.T });
        tx(ctx, 'example on C^{2}:  Tx = Bx', 166, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
        P.draw(ctx);
        line0(ctx, P, 1, -1, K.eig);
        const o = [P.X(0), P.Y(0)];
        // Tu_2 = u_1 + 2u_2 as a parallelogram path
        seg(ctx, P.X(1), P.Y(-1), P.X(1), P.Y(1), K.w, { width: 1.4, dash: [4, 4] });
        seg(ctx, P.X(0), P.Y(2), P.X(1), P.Y(1), K.w, { width: 1.4, dash: [4, 4] });
        vec(ctx, ...o, P.X(0), P.Y(2), K.v, { width: 1.6, dash: [4, 4] });
        vec(ctx, ...o, P.X(2), P.Y(-2), K.w, { width: 3 });
        vec(ctx, ...o, P.X(1), P.Y(-1), K.v, { width: 3.4 });
        vec(ctx, ...o, P.X(0), P.Y(1), K.v, { width: 3.4 });
        vec(ctx, ...o, P.X(1), P.Y(1), K.w, { width: 3 });
        const lab = (a, b, str, col, dx, dy, al) => tx(ctx, str, P.X(a) + dx, P.Y(b) + dy, { size: 14.5, color: col, align: al || 'left' });
        fade(ctx, 1 - p.r, () => {
          lab(1, -1, 'u_{1}', K.v, 8, -8);
          lab(0, 1, 'u_{2}', K.v, -8, -2, 'right');
          lab(2, -2, 'Tu_{1} = 2u_{1}', K.w, -4, 18, 'right');
          lab(1, 1, 'Tu_{2}', K.w, 8, 0);
          lab(0, 2, '2u_{2}', K.v, -8, 2, 'right');
        });
        fade(ctx, p.r, () => {
          lab(1, -1, 'v_{2} = u_{1}', K.v, 8, -8);
          lab(0, 1, 'v_{1} = u_{2}', K.v, -8, -2, 'right');
          lab(2, -2, 'Tv_{2} = 2v_{2}', K.w, -4, 18, 'right');
          lab(1, 1, 'Tv_{1}', K.w, 8, 0);
          lab(0, 2, '2v_{1}', K.v, -8, 2, 'right');
        });
        tx(ctx, 'λ = 2', P.X(1.5) + 10, P.Y(-1.5) + 2, { size: 13.5, color: K.eig, align: 'left' });
        tx(ctx, 'B =', 58, 326, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 64, 302, [['3', '1'], ['-1', '1']], { cw: 30, ch: 24, size: 14.5 });
        fade(ctx, 1 - p.r, () => {
          tx(ctx, 'M(T, u) =', 210, 326, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 216, 302, [['2', '1'], ['0', '2']], { cw: 30, ch: 24, size: 14.5, color: (r, c) => (r === c ? K.eig : r > c ? C.GREY_C : C.WHITE) });
          rowsAt(ctx, [
            ['Tu_{1} = (2, -2) = 2u_{1}: stays on its line', K.eig, { font: 'math' }],
            ['Tu_{2} = (1, 1) = u_{1} + 2u_{2}', K.w, { font: 'math' }],
            ['so M(T, u) is upper-triangular', C.GREY_A]
          ], 166, 384, 24);
        });
        fade(ctx, p.r, () => {
          tx(ctx, 'M(T, v) =', 210, 326, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 216, 302, [['2', '0'], ['1', '2']], { cw: 30, ch: 24, size: 14.5, color: (r, c) => (r === c ? K.eig : r < c ? C.GREY_C : C.WHITE), bg: (r, c) => (r < c ? K.U : null) });
          rowsAt(ctx, [
            ['Tv_{1} = 2v_{1} + v_{2} ∈ span(v_{1}, v_{2})', K.w, { font: 'math' }],
            ['Tv_{2} = 2v_{2} ∈ span(v_{2})', K.eig, { font: 'math' }],
            ['so M(T, v) is lower-triangular', K.U]
          ], 166, 384, 24);
        });
      });
      // ---- middle: 5C.9, the similarity A^{-1}BA
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.T });
        tx(ctx, '5C.9:  A = M(I, u, e)', 480, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
        tx(ctx, 'A =', 382, 116, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 388, 92, [['1', '0'], ['-1', '1']], { cw: 30, ch: 24, size: 14.5, color: () => K.v });
        tx(ctx, 'u_{1}', 403, 158, { size: 13.5, color: K.v }); tx(ctx, 'u_{2}', 433, 158, { size: 13.5, color: K.v });
        tx(ctx, 'A^{-1} =', 540, 116, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 546, 92, [['1', '0'], ['1', '1']], { cw: 30, ch: 24, size: 14.5 });
        // coordinates of u_2 through A, B, A^{-1}
        const cols = [[['0', '1'], K.v, 'in u'], [['0', '1'], K.v, 'in e'], [['1', '1'], K.w, 'in e'], [['1', '2'], K.w, 'in u']];
        const xs = [356, 432, 508, 584];
        tx(ctx, 'follow u_{2} through the product', 480, 190, { size: 13.5, font: 'sans', color: C.GREY_B });
        cols.forEach((c, i) => {
          fade(ctx, F.clamp(p.c * 4 - i + 0.999), () => {
            c[0].forEach((v, j) => slots(ctx, xs[i], 214 + j * 26, [v], { cw: 32, ch: 24, color: c[1], size: 14 }));
            tx(ctx, c[2], xs[i] + 16, 280, { size: 13, font: 'sans', color: C.GREY_B });
          });
        });
        ['A', 'B', 'A^{-1}'].forEach((m, i) => fade(ctx, F.clamp(p.c * 4 - i - 0.001), () => harrow(ctx, xs[i] + 36, xs[i + 1] - 4, 239, K.T, m)));
        tx(ctx, 'A^{-1}BA =', 474, 330, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 480, 306, [['2', '1'], ['0', '2']], { cw: 30, ch: 24, size: 14.5, color: (r, c) => (r === c ? K.eig : r > c ? C.GREY_C : C.WHITE), bg: (r, c) => (c === 1 ? K.hi : null) });
        rowsAt(ctx, [
          ['A is invertible (3.82): columns form a basis', C.GREY_A],
          ['A^{-1}BA = M(T, u) by change of basis (3.84)', C.GREY_A, { font: 'math' }]
        ], 480, 384, 24);
        tx(ctx, 'B is similar to an upper-triangular matrix', 480, 452, { size: 14.5, font: 'sans', color: K.T, bold: true });
      });
      // ---- right: 5C.10 and 5C.11
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.U });
        tx(ctx, '5C.10:  lower-triangular, suffix flag', 794, 70, { size: 14.5, font: 'sans', color: K.U, bold: true });
        ['Tv_{1}', 'Tv_{2}', 'Tv_{3}'].forEach((h, i) => tx(ctx, h, 688 + i * 36 + 18, 92, { size: 13, color: K.w }));
        ['v_{1}', 'v_{2}', 'v_{3}'].forEach((h, i) => tx(ctx, h, 680, 116 + i * 24, { size: 13, color: K.v, align: 'right' }));
        matrix(ctx, 688, 104, [['*', '0', '0'], ['*', '*', '0'], ['*', '*', '*']], { cw: 36, ch: 24, size: 14, color: (r, c) => (r < c ? K.bad : C.WHITE), bg: (r, c) => (r < c ? K.bad : K.U) });
        rowsAt(ctx, [
          ['Tv_{1} ∈ span(v_{1}, v_{2}, v_{3})', C.GREY_A, { font: 'math' }],
          ['Tv_{2} ∈ span(v_{2}, v_{3})', C.GREY_A, { font: 'math' }],
          ['Tv_{3} ∈ span(v_{3})', C.GREY_A, { font: 'math' }]
        ], 868, 116, 24, { align: 'center', size: 13 });
        tx(ctx, 'A_{r,k} = 0 for r < k', 794, 200, { size: 14, color: K.bad });
        tx(ctx, 'each span(v_{k}, …, v_{n}) is T-invariant', 794, 224, { size: 13.5, color: K.U });
        fade(ctx, p.u, () => {
          seg(ctx, 664, 244, 924, 244, C.GREY_D, { width: 1 });
          tx(ctx, '5C.11:  reverse the basis, n = 3', 794, 262, { size: 14, font: 'sans', color: K.U, bold: true });
          tx(ctx, 'M(T, u)', 711, 284, { size: 13.5, color: K.T });
          matrix(ctx, 666, 294, [['1', '4', '5'], ['0', '2', '6'], ['0', '0', '3']], { cw: 30, ch: 22, size: 14, color: (r, c) => (r === c ? K.eig : r > c ? C.GREY_C : C.WHITE) });
          harrow(ctx, 764, 820, 327, K.U, '');
          tx(ctx, 'M(T, v)', 877, 284, { size: 13.5, color: K.T });
          matrix(ctx, 832, 294, [['3', '0', '0'], ['6', '2', '0'], ['5', '4', '1']], { cw: 30, ch: 22, size: 14, color: (r, c) => (r === c ? K.eig : r < c ? C.GREY_C : C.WHITE), bg: (r, c) => (r >= c && p.w > 0.5 ? K.U : null) });
          const sx = 700, cw = 44, g = 16;
          tx(ctx, 'u', sx - 10, 388, { size: 14, color: K.v, align: 'right' });
          tx(ctx, 'v', sx - 10, 448, { size: 14, color: K.v, align: 'right' });
          slots(ctx, sx, 376, ['u_{1}', 'u_{2}', 'u_{3}'], { cw, ch: 24, gap: g, size: 14, color: K.v });
          slots(ctx, sx, 436, ['v_{1}', 'v_{2}', 'v_{3}'], { cw, ch: 24, gap: g, size: 14, color: K.v });
          for (let k = 0; k < 3; k++) {
            const xa = sx + (2 - k) * (cw + g) + cw / 2, xb = sx + k * (cw + g) + cw / 2;
            vec(ctx, xa, 402, xb, 434, k === 1 ? K.U : K.T, { width: 1.8, head: 7 });
          }
          tx(ctx, 'v_{k} = u_{4-k}', 870, 418, { size: 13, color: K.T, align: 'left' });
        });
      });
    }, { e1: 1, e2: 0, e3: 0, c: 0, u: 0, r: 0, w: 0 });
    const n = F.note(s, 'By Theorem 5.47, C^{n} has a basis u = (u_{1}, …, u_{n}) such that U = M(T, u) is upper-triangular.');
    s.step('5C.9 Let B ∈ C<sup>n,n</sup> and define T ∈ L(C<sup>n</sup>) by Tx = Bx, so M(T, e) = B in the standard basis e.', t => {
      F.say(t, n, 'By Theorem 5.47, C^{n} has a basis u = (u_{1}, …, u_{n}) such that U = M(T, u) is upper-triangular.');
    });
    s.step('5C.9 Set A = M(I, u, e) in C<sup>n,n</sup>: by Theorem 3.82 and Theorem 3.84, A is invertible and A<sup>−1</sup>BA = M(T, u) is upper-triangular.', t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 0.9 });
      t.to(L, { c: 1 }, { dur: 1.6 });
      F.say(t, n, 'Translates coordinate-free Theorem 5.47 directly into matrix similarity.');
    });
    s.step('5C.10 Mirror of Theorem 5.39: M(T) is lower-triangular ⇔ A<sub>r,k</sub> = 0 for all r &lt; k', t => {
      t.to(L, { e2: 0, e3: 1 }, { dur: 1.1 });
      F.say(t, n, '⇔ Tv_{k} in span(v_{k}, …, v_{n}) for all k = 1, …, n ⇔ every suffix span(v_{k}, …, v_{n}) is T-invariant.');
    });
    s.step('5C.11 Let F = C and dim V = n (if n = 0, empty basis works): pick basis u<sub>1</sub>, …, u<sub>n</sub> of V giving T an upper-triangular matrix (5.47).', t => {
      t.to(L, { u: 1 }, { dur: 1.2 });
      F.say(t, n, 'Define reversed basis v_{1}, …, v_{n} by v_{k} = u_{n + 1 − k} (so v_{1} = u_{n}, …, v_{n} = u_{1}).');
    });
    s.step('5C.11 Check 5C.10(c): for each k, Tv<sub>k</sub> = Tu<sub>n+1−k</sub> lies in span(u<sub>1</sub>, …, u<sub>n+1−k</sub>) = span(v<sub>k</sub>, …, v<sub>n</sub>).', t => {
      t.to(L, { r: 1, w: 1 }, { dur: 1.2 });
      F.say(t, n, 'By Exercise 5C.10, M(T, (v_{1}, …, v_{n})) is lower-triangular.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 5C.12-5C.13
  (function () {
    if (!document.getElementById('s-5c12-5c13-restriction-quotient-iff')) return;
    const s = new Scene('#s-5c12-5c13-restriction-quotient-iff');
    F.title(s, 'Exercises 5C.12-5C.13: T has an upper-triangular matrix iff both T|_{U} and T/U do');
    const M4 = [['2', '1', '1', '1'], ['0', '3', '0', '1'], ['0', '0', '1', '1'], ['0', '0', '0', '2']];
    const blockBg = (r, c) => (r < 2 && c < 2 ? K.U : r >= 2 && c >= 2 ? K.w : r >= 2 ? null : K.T);
    const cx = i => 370 + i * 60;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the example on F^4
      emph(ctx, Math.max(p.e1, 0.4 * p.b), () => {
        panel(ctx, 16, 50, 300, 422, { color: K.T });
        tx(ctx, 'example on F^{4}:  U = span(u_{1}, u_{2})', 166, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
        ['Tu_{1}', 'Tu_{2}', 'Tw_{1}', 'Tw_{2}'].forEach((h, i) => tx(ctx, h, 94 + i * 38 + 19, 96, { size: 13, color: K.w }));
        ['u_{1}', 'u_{2}', 'w_{1}', 'w_{2}'].forEach((h, i) => tx(ctx, h, 86, 121 + i * 26, { size: 13.5, color: i < 2 ? K.U : K.w, align: 'right' }));
        matrix(ctx, 94, 108, M4, { cw: 38, ch: 26, size: 14.5, color: (r, c) => (r === c ? K.eig : r > c ? C.GREY_C : C.WHITE), bg: blockBg });
        tx(ctx, 'M(T)', 280, 160, { size: 14.5, color: K.T });
        fade(ctx, 0.6 + 0.4 * p.b, () => {
          tx(ctx, 'M(T|_{U})', 86, 240, { size: 14, color: K.U });
          matrix(ctx, 56, 252, [['2', '1'], ['0', '3']], { cw: 30, ch: 24, size: 14.5, color: (r, c) => (r === c ? K.eig : C.WHITE), bg: () => K.U });
          tx(ctx, 'M(T/U)', 246, 240, { size: 14, color: K.w });
          matrix(ctx, 216, 252, [['1', '1'], ['0', '2']], { cw: 30, ch: 24, size: 14.5, color: (r, c) => (r === c ? K.eig : C.WHITE), bg: () => K.w });
        });
        rowsAt(ctx, [
          ['p_{1} = minpoly(T|_{U}) = (z - 2)(z - 3)', K.U, { font: 'math' }],
          ['p_{2} = minpoly(T/U) = (z - 1)(z - 2)', K.w, { font: 'math' }],
          ['p = minpoly(T) = (z - 1)(z - 2)^{2}(z - 3)', K.p, { font: 'math' }]
        ], 166, 330, 26);
        tx(ctx, '(z - 1)(z - 2)(z - 3) does not kill T', 166, 412, { size: 13, color: C.GREY_B });
        tx(ctx, 'all three split over F', 166, 450, { size: 14.5, font: 'sans', color: K.p, bold: true });
      });
      // ---- middle: factor chips
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.p });
        tx(ctx, 'minimal polynomials as factor chips', 480, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        const fac = ['z - 1', 'z - 2', 'z - 2', 'z - 3'];
        tx(ctx, 'p', 360, 106, { size: 15, color: K.p, align: 'right' });
        fac.forEach((f, i) => chip(ctx, cx(i), 92, 54, 28, f, K.p));
        tx(ctx, 'p_{1}', 360, 152, { size: 15, color: K.U, align: 'right' });
        tx(ctx, 'p_{2}', 360, 192, { size: 15, color: K.w, align: 'right' });
        [[1, K.U, 138], [3, K.U, 138], [0, K.w, 178], [2, K.w, 178]].forEach(([i, col, y]) => {
          seg(ctx, cx(i) + 27, 121, cx(i) + 27, y - 1, col, { width: 1.3, dash: [3, 3] });
          chip(ctx, cx(i), y, 54, 28, fac[i], col);
        });
        rowsAt(ctx, [
          ['5C.12:  p_{1} | p (5.31),  p_{2} | p (5B.25a)', C.GREY_A, { font: 'math' }],
          ['so p_{1}, p_{2} are products of chips of p', C.GREY_A, { font: 'math' }]
        ], 480, 228, 22);
        fade(ctx, p.m, () => {
          seg(ctx, 350, 262, 610, 262, C.GREY_D, { width: 1 });
          tx(ctx, '5C.13:  start from split p_{1}, p_{2}', 480, 280, { size: 14, font: 'sans', color: K.p, bold: true });
          tx(ctx, 'p_{1}p_{2}', 360, 312, { size: 14.5, color: C.GREY_A, align: 'right' });
          const prod = [['z - 2', K.U], ['z - 3', K.U], ['z - 1', K.w], ['z - 2', K.w]];
          prod.forEach((f, i) => chip(ctx, cx(i), 298, 54, 28, f[0], f[1]));
          tx(ctx, 'p', 360, 372, { size: 15, color: K.p, align: 'right' });
          [[2, 0], [0, 1], [3, 2], [1, 3]].forEach(([j, i]) => {
            seg(ctx, cx(j) + 27, 327, cx(i) + 27, 357, K.p, { width: 1.3, dash: [3, 3] });
            chip(ctx, cx(i), 358, 54, 28, fac[i], K.p);
          });
          rowsAt(ctx, [
            ['p | p_{1}p_{2} (5B.25b): each chip of p is one of these', C.GREY_A, { font: 'math', size: 13 }]
          ], 480, 410, 22);
          tx(ctx, 'p splits, so 5.44 applies to T', 480, 450, { size: 14.5, font: 'sans', color: K.p, bold: true });
        });
      });
      // ---- right: the explicit basis splice
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.U });
        tx(ctx, '5C.13 proof 2:  splice the bases', 794, 70, { size: 14.5, font: 'sans', color: K.U, bold: true });
        slots(ctx, 683, 90, ['u_{1}', 'u_{2}', 'w_{1}', 'w_{2}'], { cw: 50, ch: 28, gap: 6, size: 14.5, color: i => (i < 2 ? K.U : K.w), fill: i => (i < 2 ? K.U : K.w) });
        tx(ctx, 'basis of U', 736, 134, { size: 13, font: 'sans', color: K.U });
        tx(ctx, 'lifts', 848, 134, { size: 13, font: 'sans', color: K.w });
        rowsAt(ctx, [
          ['Tu_{1} = 2u_{1},   Tu_{2} = u_{1} + 3u_{2}', K.U, { font: 'math' }],
          ['(T/U)(w_{1} + U) = w_{1} + U', K.w, { font: 'math' }],
          ['(T/U)(w_{2} + U) = (w_{1} + U) + 2(w_{2} + U)', K.w, { font: 'math', size: 13 }]
        ], 794, 164, 24);
        fade(ctx, 0.25 + 0.75 * p.k, () => {
          tx(ctx, 'coordinates of Tw_{k} in u_{1}, u_{2}, w_{1}, w_{2}', 794, 250, { size: 13, color: C.GREY_B });
          tx(ctx, 'Tw_{1}', 706, 280, { size: 14, color: K.w, align: 'right' });
          slots(ctx, 714, 268, ['1', '0', '1', '0'], { cw: 36, ch: 24, gap: 6, size: 14, color: i => (i < 2 ? K.U : K.w), fill: i => (i < 2 && p.k > 0.5 ? K.U : null) });
          tx(ctx, 'Tw_{2}', 706, 312, { size: 14, color: K.w, align: 'right' });
          slots(ctx, 714, 300, ['1', '1', '1', '2'], { cw: 36, ch: 24, gap: 6, size: 14, color: i => (i < 2 ? K.U : K.w), fill: i => (i < 2 && p.k > 0.5 ? K.U : null) });
          rowsAt(ctx, [
            ['Tw_{1} - w_{1} = u_{1} ∈ U', K.U, { font: 'math' }],
            ['Tw_{2} - w_{1} - 2w_{2} = u_{1} + u_{2} ∈ U', K.U, { font: 'math' }],
            ['Tw_{k} ∈ span(u_{1}, u_{2}, w_{1}, …, w_{k})', C.GREY_A, { font: 'math' }]
          ], 794, 352, 24);
          tx(ctx, 'M(T) is upper-triangular (5.39)', 794, 450, { size: 14.5, font: 'sans', color: K.U, bold: true });
        });
      });
    }, { e1: 1, e2: 1, e3: 0, b: 0, m: 0, k: 0 });
    const n = F.note(s, 'By 5.31, p_{1} = minpoly(T|_{U}) divides p; by Ex 5B.25(a), p_{2} = minpoly(T/U) divides p too.');
    s.step('5C.12 Suppose T has an upper-triangular matrix: by Theorem 5.44, p = minpoly(T) = (z − λ<sub>1</sub>)…(z − λ<sub>m</sub>).', t => {
      F.say(t, n, 'By 5.31, p_{1} = minpoly(T|_{U}) divides p; by Ex 5B.25(a), p_{2} = minpoly(T/U) divides p too.');
    });
    s.step('5C.12 By unique factorization (4.13 / 4.16), any monic divisor in P(F) of a split polynomial is itself a product of degree-1 factors.', t => {
      t.to(L, { e1: 0, b: 1 }, { dur: 1.1 });
      F.say(t, n, 'Applying Theorem 5.44 to T|_{U} and T/U immediately gives upper-triangular matrices for both.');
    });
    s.step('5C.13 Converse Proof 1 (4 lines via 5.44 + Ex 5B.25b): T|<sub>U</sub> and T/U upper-triangular ⇒ p<sub>1</sub> and p<sub>2</sub> split into degree-1 factors.', t => {
      t.to(L, { b: 0, m: 1 }, { dur: 1.2 });
      F.say(t, n, 'By Ex 5B.25(b), p = minpoly(T) divides p_{1} * p_{2} (a product of degree-1 factors), so p splits and 5.44 applies.');
    });
    s.step('5C.13 Converse Proof 2 (Explicit basis construction): splice upper-tri basis u<sub>1</sub>, …, u<sub>m</sub> of U with lifts w<sub>1</sub>, …, w<sub>r</sub> of an upper-tri basis w<sub>1</sub> + U, …, w<sub>r</sub> + U of V/U.', t => {
      t.to(L, { e2: 0, e3: 1 }, { dur: 1.1 });
      F.say(t, n, 'By Ex 3E.14, u_{1}, …, u_{m}, w_{1}, …, w_{r} is a basis of V, with Tu_{j} in span(u_{1}, …, u_{j}).');
    });
    s.step('5C.13 And (T/U)(w<sub>k</sub> + U) in span(w<sub>1</sub> + U, …, w<sub>k</sub> + U) means Tw<sub>k</sub> − Σ<sub>i≤k</sub> c<sub>i</sub> w<sub>i</sub> in U = span(u<sub>1</sub>, …, u<sub>m</sub>).', t => {
      t.to(L, { k: 1, e1: 1 }, { dur: 1.2 });
      F.say(t, n, 'So Tw_{k} in span(u_{1}, …, u_{m}, w_{1}, …, w_{k}) → M(T) is upper-triangular in the basis u_{1}, …, u_{m}, w_{1}, …, w_{r} by 5.39.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 5C.14
  (function () {
    if (!document.getElementById('s-5c14-dual-upper-triangular')) return;
    const s = new Scene('#s-5c14-dual-upper-triangular');
    F.title(s, "Exercise 5C.14: T has an upper-triangular matrix iff the dual map T' does");
    const A = [['1', '2', '4'], ['0', '3', '5'], ['0', '0', '2']];
    const At = [['1', '0', '0'], ['2', '3', '0'], ['4', '5', '2']];
    const Rv = [['2', '5', '4'], ['0', '3', '2'], ['0', '0', '1']];
    const up = (r, c) => (r === c ? K.eig : r > c ? C.GREY_C : C.WHITE);
    const low = (r, c) => (r === c ? K.eig : r < c ? C.GREY_C : C.WHITE);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: Method 1
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.p });
        tx(ctx, 'Method 1:  the same minimal polynomial', 166, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        tx(ctx, 'M(T, v)', 91, 96, { size: 14, color: K.T });
        matrix(ctx, 46, 108, A, { cw: 30, ch: 24, size: 14.5, color: up });
        tx(ctx, "M(T', φ) = A^{t}", 241, 96, { size: 14, color: K.phi });
        matrix(ctx, 196, 108, At, { cw: 30, ch: 24, size: 14.5, color: low });
        tx(ctx, "minpoly(T) = minpoly(T')", 166, 214, { size: 14.5, color: K.p });
        ['z - 1', 'z - 2', 'z - 3'].forEach((f, i) => chip(ctx, 64 + i * 70, 230, 60, 28, f, K.p));
        rowsAt(ctx, [
          ["p(T') = (p(T))' (5B.28)", C.GREY_A, { font: 'math' }],
          ['5.44: upper-triangular ⇔ minpoly splits', C.GREY_A],
          ["T: splits  ⇔  T': splits", K.p, { font: 'math' }]
        ], 166, 296, 26);
        tx(ctx, 'eigenvalues 1, 3, 2 on both diagonals', 166, 404, { size: 13.5, font: 'sans', color: K.eig });
        tx(ctx, "T works  ⇔  T' works", 166, 450, { size: 14.5, color: K.p, bold: true });
      });
      // ---- middle: Method 2, transpose then reverse
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.phi });
        tx(ctx, 'Method 2:  transpose, then reverse', 480, 70, { size: 14.5, font: 'sans', color: K.phi, bold: true });
        tx(ctx, 'A = M(T, v)', 401, 96, { size: 14, color: K.T });
        matrix(ctx, 356, 108, A, { cw: 30, ch: 24, size: 14.5, color: up });
        harrow(ctx, 452, 508, 144, K.phi, 't');
        tx(ctx, "M(T', φ)", 559, 96, { size: 14, color: K.phi });
        matrix(ctx, 514, 108, At, { cw: 30, ch: 24, size: 14.5, color: low, bg: (r, c) => (r < c ? K.bad : null) });
        tx(ctx, 'A^{t} is lower-triangular (3.132)', 480, 204, { size: 13.5, color: K.phi });
        fade(ctx, p.r, () => {
          const sx = 398, cw = 44, g = 16;
          slots(ctx, sx, 222, ['φ_{1}', 'φ_{2}', 'φ_{3}'], { cw, ch: 24, gap: g, size: 14, color: K.phi });
          slots(ctx, sx, 276, ['ψ_{1}', 'ψ_{2}', 'ψ_{3}'], { cw, ch: 24, gap: g, size: 14, color: K.phi });
          for (let k = 0; k < 3; k++) {
            const xa = sx + (2 - k) * (cw + g) + cw / 2, xb = sx + k * (cw + g) + cw / 2;
            vec(ctx, xa, 248, xb, 274, K.T, { width: 1.8, head: 7 });
          }
          tx(ctx, 'ψ_{k} = φ_{4-k}', 568, 262, { size: 13, color: K.T, align: 'left' });
          tx(ctx, "M(T', ψ) =", 470, 354, { size: 14.5, color: K.phi, align: 'right' });
          matrix(ctx, 476, 318, Rv, { cw: 30, ch: 24, size: 14.5, color: up, bg: (r, c) => (r <= c ? K.U : null) });
          tx(ctx, "T'ψ_{k} ∈ span(ψ_{1}, …, ψ_{k})", 480, 418, { size: 13.5, color: C.GREY_A });
          tx(ctx, "upper-triangular for T' on V'", 480, 450, { size: 14.5, font: 'sans', color: K.phi, bold: true });
        });
      });
      // ---- right: the annihilator flag, then double duality
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.U });
        tx(ctx, 'annihilators of the flag', 794, 70, { size: 14.5, font: 'sans', color: K.U, bold: true });
        const kk = p.k < 1.5 ? 1 : 2, nk = 3 - kk;
        tx(ctx, 'φ_{j}(v_{i})', 702, 96, { size: 13, color: C.GREY_B, align: 'right' });
        ['v_{1}', 'v_{2}', 'v_{3}'].forEach((h, i) => tx(ctx, h, 730 + i * 40 + 20, 96, { size: 13.5, color: i < nk ? K.U : K.v }));
        ['φ_{1}', 'φ_{2}', 'φ_{3}'].forEach((h, i) => tx(ctx, h, 722, 120 + i * 26, { size: 13.5, color: i >= 3 - kk ? K.phi : C.GREY_B, align: 'right' }));
        const id = [['1', '0', '0'], ['0', '1', '0'], ['0', '0', '1']];
        matrix(ctx, 730, 106, id, { cw: 40, ch: 26, size: 14.5, color: (r, c) => (r >= 3 - kk && c < nk ? K.hi : r === c ? C.WHITE : C.GREY_C), bg: (r, c) => (r >= 3 - kk && c < nk ? K.hi : c < nk ? K.U : null) });
        fade(ctx, 0.5 + 0.5 * F.clamp(2 - p.k), () => tx(ctx, 'k = 1:  span(φ_{3}) = (span(v_{1}, v_{2}))^{0}', 794, 212, { size: 13.5, color: K.phi }));
        fade(ctx, 0.5 + 0.5 * F.clamp(p.k - 1), () => tx(ctx, 'k = 2:  span(φ_{3}, φ_{2}) = (span(v_{1}))^{0}', 794, 236, { size: 13.5, color: K.phi }));
        rowsAt(ctx, [
          ['span(v_{1}, …, v_{n-k}) is T-invariant,', K.U, { font: 'math' }],
          ["so its annihilator is T'-invariant", C.GREY_A],
          ['it is span(ψ_{1}, …, ψ_{k}), of dimension k', K.phi, { font: 'math' }]
        ], 794, 266, 23);
        fade(ctx, 0.3 + 0.7 * p.d, () => {
          seg(ctx, 664, 336, 924, 336, C.GREY_D, { width: 1 });
          blob(ctx, 704, 392, 32, 22, K.v);
          tx(ctx, 'V', 704, 392, { size: 15, color: K.v });
          blob(ctx, 794, 392, 32, 22, K.phi);
          tx(ctx, "V'", 794, 392, { size: 15, color: K.phi });
          blob(ctx, 884, 392, 32, 22, K.v, { dash: [5, 4] });
          tx(ctx, "V''", 884, 392, { size: 15, color: K.v });
          vec(ctx, 738, 392, 760, 392, C.GREY_B, { width: 1.8, head: 7 });
          vec(ctx, 828, 392, 850, 392, C.GREY_B, { width: 1.8, head: 7 });
          tx(ctx, 'T', 704, 356, { size: 14, color: K.T });
          tx(ctx, "T'", 794, 356, { size: 14, color: K.T });
          tx(ctx, "T''", 884, 356, { size: 14, color: K.T });
          tx(ctx, "identify V'' with V: then T'' is T", 794, 428, { size: 13, color: C.GREY_B });
          tx(ctx, "T upper-tri on V  ⇔  T' upper-tri on V'", 794, 454, { size: 14, color: K.U, bold: true });
        });
      });
    }, { e1: 1, e2: 0, e3: 0, r: 0, k: 1, d: 0 });
    const n = F.note(s, "By Theorem 5.44, T upper-triangularizes ⇔ minpoly(T) splits over F ⇔ minpoly(T′) splits ⇔ T′ does.");
    s.step("5C.14 Method 1 (Shortest: 3 lines): by Exercise 5B.28, minpoly(T′) equals minpoly(T) as polynomials in P(F).", t => {
      F.say(t, n, "By Theorem 5.44, T upper-triangularizes ⇔ minpoly(T) splits over F ⇔ minpoly(T′) splits ⇔ T′ does.");
    });
    s.step("5C.14 Method 2 (Constructive basis of V′): suppose M(T, (v<sub>1</sub>, …, v<sub>n</sub>)) = A is upper-triangular.", t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 1.1 });
      F.say(t, n, "Let φ_{1}, …, φ_{n} be the dual basis of V′; by Theorem 3.132, M(T′, (φ_{1}, …, φ_{n})) = A^{t} is lower-triangular.");
    });
    s.step('5C.14 Now reverse the dual basis to ψ<sub>1</sub>, …, ψ<sub>n</sub> where ψ<sub>k</sub> = φ<sub>n + 1 − k</sub> (as in Ex 5C.11).', t => {
      t.to(L, { r: 1 }, { dur: 1.2 });
      F.say(t, n, "Because A^{t} satisfies T′ φ_{j} ∈ span(φ_{j}, …, φ_{n}), we get T′ ψ_{k} ∈ span(ψ_{1}, …, ψ_{k}).");
    });
    s.step('5C.14 Geometric meaning of ψ<sub>1</sub>, …, ψ<sub>k</sub> = φ<sub>n</sub>, …, φ<sub>n+1−k</sub>:', t => {
      t.to(L, { e2: 0, e3: 1 }, { dur: 1.0 });
      t.to(L, { k: 2 }, { dur: 1.4 });
      F.say(t, n, "span(φ_{n}, …, φ_{n+1−k}) is precisely the annihilator (span(v_{1}, …, v_{n−k}))^{0}, which is T′-invariant.");
    });
    s.step("5C.14 Converse by double duality or applying the same reversal to a basis of V′ → V", t => {
      t.to(L, { d: 1, e1: 1, e2: 1 }, { dur: 1.2 });
      F.say(t, n, "Both methods confirm T upper-triangularizes on V iff T′ upper-triangularizes on V′.");
    });
    s.done();
  })();
})();
