/* Axler, Linear Algebra Done Right 4e, ch05x4 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, eig: C.PINK, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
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
  // A vertical column of slots (a vector in F^n written as a column).
  function colSlots(ctx, x, y, vals, color, o = {}) {
    const cw = o.cw ?? 40, ch = o.ch ?? 24, gap = o.gap ?? 2;
    vals.forEach((v, i) => slots(ctx, x, y + i * (ch + gap), [v], { cw, ch, color, size: o.size ?? 14, fill: o.fill }));
  }
  // A counterclockwise arc arrow around (cx, cy) of radius R from angle a0 to a1 (radians, math convention).
  function arcArrow(ctx, cx, cy, R, a0, a1, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.beginPath();
    ctx.arc(cx, cy, R, -a0, -(a1 - 0.3), true); ctx.stroke(); ctx.restore();
    const b = a1 - 0.34;
    vec(ctx, cx + R * Math.cos(b), cy - R * Math.sin(b), cx + R * Math.cos(a1), cy - R * Math.sin(a1), color, { width: o.width ?? 2, head: o.head ?? 8 });
  }
  // An emphasised panel: dim at 0.55 until its key k is 1.
  const emph = (ctx, k, fn) => fade(ctx, 0.55 + 0.45 * k, fn);

  // ---------------------------------------------------------------- Scene 1: 5B.1-5B.5
  (function () {
    if (!document.getElementById('s-5b1-5b5-spectral-mapping-all-ones')) return;
    const s = new Scene('#s-5b1-5b5-spectral-mapping-all-ones');
    F.title(s, 'Exercises 5B.1-5B.5: eigenvalues of p(T) from eigenvalues of T, over C and over R, and J_{n}');
    // 5B.1 example: T(x, y) = (9y, x), so T^2 = 9I, eigenvectors (3, 1) for 3 and (3, -1) for -3
    const PL = plane({ x: 30, y: 82, w: 272, h: 170, xr: [-1.2, 4.2], yr: [-1.6, 1.6] });
    // 5B.4 example: T = diag(1, i) on C^2, p(z) = z^2, alpha = -1
    const PC = plane({ x: 30, y: 82, w: 272, h: 170, xr: [-1.8, 1.8], yr: [-1.35, 1.35] });
    // 5B.5: rotation by 90 degrees on R^2
    const PR = plane({ x: 342, y: 82, w: 276, h: 160, xr: [-1.6, 1.6], yr: [-1.3, 1.3] });
    // 5B.3: graph of z(z - 3)
    const PJ = plane({ x: 662, y: 250, w: 266, h: 126, xr: [-0.9, 3.9], yr: [-2.6, 1.7], equal: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- left panel: 5B.1, then 5B.4
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.eig });
        fade(ctx, 1 - p.s4, () => {
          tx(ctx, '5B.1 example:  T(x, y) = (9y, x)', 166, 70, { size: 14.5, font: 'sans', color: K.eig, bold: true });
          PL.draw(ctx);
          clipP(ctx, PL, () => {
            seg(ctx, PL.X(-6), PL.Y(-2), PL.X(6), PL.Y(2), K.eig, { width: 2, dash: [6, 5] });
            seg(ctx, PL.X(-6), PL.Y(2), PL.X(6), PL.Y(-2), K.eig, { width: 2, dash: [6, 5] });
          });
          tx(ctx, 'λ = 3', PL.X(4.1), PL.Y(1.37) - 4, { size: 14, color: K.eig, align: 'right' });
          tx(ctx, 'λ = -3', PL.X(4.1), PL.Y(-1.37) + 4, { size: 14, color: K.eig, align: 'right' });
          const o = [PL.X(0), PL.Y(0)];
          vec(ctx, ...o, PL.X(3), PL.Y(1), K.w, { width: 3 });
          tx(ctx, 'w = (3, 1)', PL.X(2.0), PL.Y(0.67) + 18, { size: 14, color: K.w, align: 'left' });
          vec(ctx, ...o, PL.X(1), PL.Y(0), K.v, { width: 3 });
          tx(ctx, 'v', PL.X(1) + 10, PL.Y(0) + 1, { size: 15, color: K.v, align: 'left' });
          rowsAt(ctx, [
            ['T^{2}(x, y) = T(9y, x) = (9x, 9y)', C.GREY_A, { font: 'math' }],
            ['so (T - 3I)(T + 3I) = T^{2} - 9I = 0', C.GREY_A, { font: 'math' }],
            ['v = (1, 0) lies on neither eigenline', K.v],
            ['w = (T + 3I)v = (0, 1) + (3, 0) = (3, 1)', K.w, { font: 'math' }],
            ['(T - 3I)w = (9, 3) - (9, 3) = 0', C.GREY_A, { font: 'math' }]
          ], 166, 274, 26);
          tx(ctx, 'w ≠ 0 and Tw = 3w, so 3 ∈ eig(T)', 166, 410, { size: 14.5, font: 'sans', color: K.eig, bold: true });
          tx(ctx, 'if w = 0 instead, Tv = -3v', 166, 438, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
        fade(ctx, p.s4, () => {
          tx(ctx, '5B.4 over C:  T = diag(1, i),  p(z) = z^{2}', 166, 70, { size: 14.5, font: 'sans', color: K.eig, bold: true });
          PC.draw(ctx);
          tx(ctx, 'Re', PC.x + PC.w - 4, PC.Y(0) - 12, { size: 13, font: 'sans', color: C.GREY_B, align: 'right' });
          ring(ctx, PC.X(0), PC.Y(1), 10, K.p); ring(ctx, PC.X(0), PC.Y(-1), 10, K.p);
          dot(ctx, PC.X(1), PC.Y(0), K.eig, 6); dot(ctx, PC.X(0), PC.Y(1), K.eig, 6);
          tx(ctx, '1', PC.X(1), PC.Y(0) + 17, { size: 14.5, color: K.eig });
          tx(ctx, 'i = μ_{1}', PC.X(0) + 16, PC.Y(1) - 2, { size: 14.5, color: K.eig, align: 'left' });
          tx(ctx, '-i = μ_{2}', PC.X(0) + 16, PC.Y(-1), { size: 14.5, color: K.p, align: 'left' });
          dot(ctx, PC.X(-1), PC.Y(0), K.hi, 6);
          tx(ctx, 'α = -1', PC.X(-1), PC.Y(0) + 18, { size: 14.5, color: K.hi });
          bow(ctx, PC.X(0) - 8, PC.Y(1) + 6, PC.X(-1) + 4, PC.Y(0) - 9, K.p, { bend: 18 });
          tx(ctx, 'p', PC.X(-0.68), PC.Y(0.68) - 6, { size: 15, color: K.p });
          rowsAt(ctx, [
            ['p(T) = diag(1, -1):  α = -1 ∈ eig(p(T))', C.GREY_A, { font: 'math' }],
            ['p(z) - α = z^{2} + 1 = (z - i)(z + i)', K.p, { font: 'math' }],
            ['v = e_{2}:  (T - iI)(T + iI)v = 0', C.GREY_A, { font: 'math' }],
            ['-i ∉ eig(T), so T + iI is injective', C.GREY_A],
            ['so T - iI is not: μ_{1} = i ∈ eig(T)', K.eig]
          ], 166, 274, 26);
          tx(ctx, 'α = -1 = p(i) with i ∈ eig(T)', 166, 410, { size: 14.5, font: 'sans', color: K.eig, bold: true });
          tx(ctx, 'works for any p and α, even if dim V = ∞', 166, 438, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
      });
      // ---- middle panel: 5B.2, then 5B.5
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.bad });
        fade(ctx, 1 - p.s5, () => {
          tx(ctx, '5B.2 example:  Tp = xp on P(C)', 480, 70, { size: 14.5, font: 'sans', color: K.bad, bold: true });
          const sx = 420;
          ['1', 'x', 'x^{2}', 'x^{3}', 'x^{4}'].forEach((h, i) => tx(ctx, h, sx + 18 + i * 40, 96, { size: 14, color: C.GREY_B }));
          const rows = [['p', ['1', '1', '0', '0', '0'], K.v], ['Tp', ['0', '1', '1', '0', '0'], K.w], ['T^{2}p', ['0', '0', '1', '1', '0'], K.w]];
          rows.forEach((r, k) => {
            tx(ctx, r[0], sx - 10, 122 + k * 32, { size: 14.5, color: r[2], align: 'right' });
            slots(ctx, sx, 109 + k * 32, r[1], { cw: 36, ch: 26, gap: 4, size: 14, color: i => (r[1][i] === '1' ? r[2] : C.GREY_D), textColor: i => (r[1][i] === '1' ? C.WHITE : C.GREY_C) });
          });
          tx(ctx, 'p = 1 + x', 372, 98, { size: 13.5, color: K.v });
          rowsAt(ctx, [
            ['deg Tp = deg p + 1, so Tp = λp is impossible', C.GREY_A],
            ['eig(T) = ∅', K.bad, { bold: true }]
          ], 480, 220, 24);
          blob(ctx, 480, 320, 136, 46, K.v, { fillAlpha: 0.08 });
          tx(ctx, 'V,  dim V = ∞', 400, 320, { size: 14, color: K.v });
          blob(ctx, 548, 320, 50, 26, K.U, { dash: [5, 4], fillAlpha: 0.15 });
          tx(ctx, 'U', 548, 320, { size: 15, color: K.U });
          cross(ctx, 548, 320, 22, K.bad);
          rowsAt(ctx, [
            ['T-invariant U with 0 < dim U < ∞:', K.U],
            ['T|_{U} has an eigenvalue (5.19), and so would T', K.bad]
          ], 480, 386, 24);
          tx(ctx, 'invariant U is {0} or infinite-dimensional', 480, 446, { size: 14, font: 'sans', color: K.U, bold: true });
        });
        fade(ctx, p.s5, () => {
          tx(ctx, '5B.5 over R:  T(x, y) = (-y, x),  p = z^{2}', 480, 70, { size: 14.5, font: 'sans', color: K.bad, bold: true });
          PR.draw(ctx);
          const o = [PR.X(0), PR.Y(0)];
          const V0 = [1.2, 0.5], V1 = [-0.5, 1.2], V2 = [-1.2, -0.5];
          const th = Math.atan2(0.5, 1.2), R0 = 0.55 * PR.k;
          arcArrow(ctx, ...o, R0, th + 0.12, th + Math.PI / 2 - 0.12, K.T);
          arcArrow(ctx, ...o, R0, th + Math.PI / 2 + 0.12, th + Math.PI - 0.12, K.T);
          tx(ctx, 'T', PR.X(0.62 * Math.cos(th + Math.PI / 4)) + 6, PR.Y(0.62 * Math.sin(th + Math.PI / 4)) - 6, { size: 14, color: K.T });
          tx(ctx, 'T', PR.X(0.62 * Math.cos(th + 3 * Math.PI / 4)) - 6, PR.Y(0.62 * Math.sin(th + 3 * Math.PI / 4)) - 6, { size: 14, color: K.T });
          vec(ctx, ...o, PR.X(V0[0]), PR.Y(V0[1]), K.v, { width: 3 });
          tx(ctx, 'v', PR.X(V0[0]) + 10, PR.Y(V0[1]) + 4, { size: 15, color: K.v, align: 'left' });
          vec(ctx, ...o, PR.X(V1[0]), PR.Y(V1[1]), K.w, { width: 3 });
          tx(ctx, 'Tv', PR.X(V1[0]) + 8, PR.Y(V1[1]) - 4, { size: 15, color: K.w, align: 'left' });
          vec(ctx, ...o, PR.X(V2[0]), PR.Y(V2[1]), K.bad, { width: 3 });
          tx(ctx, 'T^{2}v = -v', PR.X(V2[0]) + 4, PR.Y(V2[1]) + 18, { size: 14.5, color: K.bad, align: 'left' });
          // the real line and p(R) = [0, inf)
          const nl = z => 370 + (z + 2) * 48, ny = 282;
          seg(ctx, nl(-2.2), ny, nl(3.3), ny, C.GREY_C, { width: 1.4 });
          for (let z = -2; z <= 3; z++) { seg(ctx, nl(z), ny - 4, nl(z), ny + 4, C.GREY_C, { width: 1.2 }); tx(ctx, String(z), nl(z), ny + 16, { size: 12.5, font: 'sans', color: C.GREY_C }); }
          seg(ctx, nl(0), ny, nl(3.3), ny, K.p, { width: 6 });
          tx(ctx, 'p(R) = [0, ∞)', nl(1.6), ny - 16, { size: 14, color: K.p });
          ring(ctx, nl(-1), ny, 7, K.bad);
          tx(ctx, '-1', nl(-1), ny - 17, { size: 14, color: K.bad });
          rowsAt(ctx, [
            ['p(T) = T^{2} = -I has eigenvalue -1', C.GREY_A],
            ['no line through 0 is mapped to itself:', C.GREY_A],
            ['eig(T) = ∅ over R', K.bad],
            ['λ^{2} ≥ 0 for real λ, so -1 ≠ p(λ)', K.p]
          ], 480, 330, 25);
          tx(ctx, 'the spectral mapping of 5B.4 fails over R', 480, 446, { size: 14, font: 'sans', color: K.bad, bold: true });
        });
      });
      // ---- right panel: 5B.3
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.p });
        tx(ctx, '5B.3 with n = 3:  every entry of J is 1', 794, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        const ones = [['1', '1', '1'], ['1', '1', '1'], ['1', '1', '1']], threes = [['3', '3', '3'], ['3', '3', '3'], ['3', '3', '3']];
        tx(ctx, 'J =', 694, 126, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 700, 90, ones, { cw: 26, ch: 24, size: 14.5 });
        tx(ctx, 'J^{2} =', 838, 126, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 844, 90, threes, { cw: 26, ch: 24, size: 14.5 });
        tx(ctx, '= 3J', 794, 176, { size: 15, color: K.T });
        fade(ctx, 0.5 + 0.5 * p.j, () => {
          rowsAt(ctx, [
            ['J(1, -1, 0) = (0, 0, 0):  eigenvalue 0', K.eig, { font: 'math' }],
            ['J(1, 1, 1) = (3, 3, 3):  eigenvalue 3', K.eig, { font: 'math' }],
            ['J^{2} = 3J,  so  J(J - 3I) = 0', C.GREY_A, { font: 'math' }]
          ], 794, 204, 24);
        });
        PJ.draw(ctx);
        fade(ctx, 0.5 + 0.5 * p.j, () => curve(ctx, PJ, z => z * (z - 3), -0.9, 3.9, K.p));
        fade(ctx, p.j, () => {
          dot(ctx, PJ.X(0), PJ.Y(0), K.eig, 6); dot(ctx, PJ.X(3), PJ.Y(0), K.eig, 6);
          tx(ctx, '0', PJ.X(0) - 12, PJ.Y(0) + 15, { size: 14, color: K.eig });
          tx(ctx, '3', PJ.X(3) + 12, PJ.Y(0) + 15, { size: 14, color: K.eig });
          tx(ctx, 'z(z - 3)', PJ.X(1.5), PJ.Y(-2.25) - 14, { size: 14, color: K.p });
        });
        fade(ctx, 0.5 + 0.5 * p.j, () => {
          rowsAt(ctx, [
            ['0 and 3 are zeros of minpoly(J) (5.27a)', C.GREY_A],
            ['minpoly(J) = z(z - 3) = z^{2} - 3z', K.p, { bold: true, size: 14.5 }],
            ['general n:  z(z - n) = z^{2} - nz', C.GREY_B]
          ], 794, 398, 26);
        });
      });
    }, { e1: 1, e2: 0, e3: 0, s4: 0, s5: 0, j: 0 });
    const n = F.note(s, 'Either w = (T + 3I)v = 0 (giving Tv = −3v) or w ≠ 0 with (T − 3I)w = 0, so Tw = 3w.');
    s.step('5B.1: If Tv = +-3v (v ≠ 0), T<sup>2</sup> v = 9v; conversely if (T<sup>2</sup> − 9I)v = (T − 3I)(T + 3I)v = 0 with v ≠ 0, set w = (T + 3I)v.', t => {
      F.say(t, n, 'Either w = (T + 3I)v = 0 (giving Tv = −3v) or w ≠ 0 with (T − 3I)w = 0, so Tw = 3w.');
    });
    s.step('5B.2: If U ≤ V is T-invariant and 0 &lt; dim<sub>C</sub> U &lt; ∞, applying Theorem 5.19 to T|<sub>U</sub> gives an eigenvalue of T|<sub>U</sub>, hence of T.', t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 1.0 });
      F.say(t, n, 'This contradicts eig(T) = ∅, so every T-invariant U is {0} or infinite-dimensional.');
    });
    s.step('5B.3 All-ones T on F<sup>n</sup> (n &gt; 1): T<sup>2</sup> x = n Tx ⇒ T(T − nI) = 0, while both 0 (eigenvector e<sub>1</sub> − e<sub>2</sub>) and n (eigenvector (1, …, 1)) are eigenvalues.', t => {
      t.to(L, { e2: 0, e3: 1, j: 1 }, { dur: 1.3 });
      F.say(t, n, 'By 5.27a both 0 and n are zeros of minpoly(T), so minpoly(T) = z(z − n) = z^{2} − nz.');
    });
    s.step('5B.4 Over C (valid even if dim V = ∞): factor nonconstant p(z) − α = c(z − μ<sub>1</sub>)…(z − μ<sub>m</sub>) with c ≠ 0.', t => {
      t.to(L, { e3: 0, e1: 1, s4: 1 }, { dur: 1.2 });
      F.say(t, n, 'If (p(T) − α I)v = 0 (v ≠ 0), not all T − μ_{k} I are injective → some μ_{k} is an eigenvalue, p(μ_{k}) = α.');
    });
    s.step('5B.5 Failure over R: let T(x, y) = (−y, x) on R<sup>2</sup> and p(z) = z<sup>2</sup>; then p(T) = −I has eigenvalue −1.', t => {
      t.to(L, { e1: 0, e2: 1, s5: 1 }, { dur: 1.2 });
      F.say(t, n, 'Yet eig(T) = ∅ over R, so −1 ≠ p(λ) for any real eigenvalue λ of T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 5B.6-5B.8
  (function () {
    if (!document.getElementById('s-5b6-5b8-rotations-and-st-vs-ts')) return;
    const s = new Scene('#s-5b6-5b8-rotations-and-st-vs-ts');
    F.title(s, 'Exercises 5B.6-5B.8: the 90-degree rotation, minpoly(ST) against minpoly(TS), the 1-degree rotation');
    const P6 = plane({ x: 30, y: 82, w: 272, h: 186, xr: [-1.5, 1.5], yr: [-1.35, 1.35] });
    const P8 = plane({ x: 656, y: 80, w: 276, h: 132, xr: [-1.3, 1.3], yr: [-0.25, 1.15] });
    const deg = Math.PI / 180;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5B.6
      emph(ctx, p.e6, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.p });
        tx(ctx, '5B.6:  T(w, z) = (-z, w) on F^{2}', 166, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        P6.draw(ctx);
        clipP(ctx, P6, () => seg(ctx, P6.X(-2), P6.Y(0), P6.X(2), P6.Y(0), K.v, { width: 2, dash: [6, 5] }));
        tx(ctx, 'dashed:  span((1, 0))', P6.x + 4, P6.Y(-1.15), { size: 13, color: K.v, align: 'left' });
        const o = [P6.X(0), P6.Y(0)];
        bow(ctx, P6.X(1) - 2, P6.Y(0) - 8, P6.X(0) + 8, P6.Y(1) + 2, K.T, { bend: 20, width: 1.8, head: 7 });
        bow(ctx, P6.X(0) - 8, P6.Y(1) + 2, P6.X(-1) + 2, P6.Y(0) - 8, K.T, { bend: 20, width: 1.8, head: 7 });
        tx(ctx, 'T', P6.X(0.78), P6.Y(0.78), { size: 15, color: K.T });
        tx(ctx, 'T', P6.X(-0.78), P6.Y(0.78), { size: 15, color: K.T });
        vec(ctx, ...o, P6.X(1), P6.Y(0), K.v, { width: 3 });
        tx(ctx, '(1, 0)', P6.X(1), P6.Y(0) + 17, { size: 14, color: K.v });
        vec(ctx, ...o, P6.X(0), P6.Y(1), K.w, { width: 3 });
        tx(ctx, 'T(1, 0) = (0, 1)', P6.X(0) + 10, P6.Y(1.12), { size: 14, color: K.w, align: 'left' });
        vec(ctx, ...o, P6.X(-1), P6.Y(0), K.w, { width: 3, dash: [6, 4] });
        tx(ctx, 'T^{2}(1, 0) = (-1, 0)', P6.X(-1.4), P6.Y(0) + 18, { size: 14, color: K.w, align: 'left' });
        rowsAt(ctx, [
          ['T^{2}(w, z) = T(-z, w) = (-w, -z)', C.GREY_A, { font: 'math' }],
          ['so T^{2} = -I and T^{2} + I = 0', C.GREY_A, { font: 'math' }],
          ['(0, 1) is no multiple of (1, 0): T ≠ cI', K.w],
          ['so deg minpoly(T) = 2', K.s]
        ], 166, 292, 26);
        tx(ctx, 'minpoly(T) = z^{2} + 1', 166, 406, { size: 15.5, color: K.p, bold: true });
        rowsAt(ctx, [['irreducible over R;  over C:  (z - i)(z + i)', C.GREY_B, { size: 13 }]], 166, 436, 24);
      });
      // ---- middle: 5B.7
      emph(ctx, p.e7, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.T });
        tx(ctx, '5B.7:  minpoly(ST) against minpoly(TS)', 480, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
        fade(ctx, 1 - 0.45 * p.b7, () => {
          tx(ctx, '(a)', 348, 100, { size: 14, font: 'sans', color: C.GREY_B, align: 'left' });
          const z2 = [['0', '0'], ['0', '0']];
          tx(ctx, 'S =', 416, 112, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 422, 88, [['0', '1'], ['0', '0']], { cw: 28, ch: 24, size: 14.5 });
          tx(ctx, 'T =', 532, 112, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 538, 88, [['1', '0'], ['0', '0']], { cw: 28, ch: 24, size: 14.5 });
          tx(ctx, 'ST =', 416, 172, { size: 15, color: K.bad, align: 'right' });
          matrix(ctx, 422, 148, z2, { cw: 28, ch: 24, size: 14.5, color: () => K.bad });
          tx(ctx, 'TS =', 532, 172, { size: 15, color: K.w, align: 'right' });
          matrix(ctx, 538, 148, [['0', '1'], ['0', '0']], { cw: 28, ch: 24, size: 14.5, bg: (r, c) => (r === 0 && c === 1 ? K.w : null) });
          rowsAt(ctx, [
            ['ST = 0:  minpoly(ST) = z', K.bad, { font: 'math' }],
            ['TS: e_{2} ↦ e_{1} ↦ 0,  TS ≠ 0 = (TS)^{2}', K.w, { font: 'math' }],
            ['so minpoly(TS) = z^{2}', K.w, { font: 'math' }]
          ], 480, 216, 24);
        });
        seg(ctx, 346, 290, 614, 290, C.GREY_D, { width: 1.2 });
        fade(ctx, 0.45 + 0.55 * p.b7, () => {
          tx(ctx, '(b)  S invertible', 348, 308, { size: 14, font: 'sans', color: C.GREY_B, align: 'left' });
          const TL = [420, 336], TR = [560, 336], BL = [420, 404], BR = [560, 404];
          [TL, TR, BL, BR].forEach(q => tx(ctx, 'V', q[0], q[1], { size: 16, color: K.v }));
          vec(ctx, TL[0] + 14, TL[1], TR[0] - 14, TR[1], K.w, { width: 2.4, u: 0.4 + 0.6 * p.b7 });
          tx(ctx, 'TS', 490, TL[1] - 13, { size: 14.5, color: K.w });
          vec(ctx, TL[0], TL[1] + 12, BL[0], BL[1] - 12, K.T, { width: 2.2 });
          tx(ctx, 'S', TL[0] - 10, 370, { size: 14.5, color: K.T, align: 'right' });
          vec(ctx, BL[0] + 14, BL[1], BR[0] - 14, BR[1], K.bad, { width: 2.4 });
          tx(ctx, 'ST', 490, BL[1] + 14, { size: 14.5, color: K.bad });
          vec(ctx, BR[0], BR[1] - 12, TR[0], TR[1] + 12, K.T, { width: 2.2 });
          tx(ctx, 'S^{-1}', BR[0] + 10, 370, { size: 14.5, color: K.T, align: 'left' });
          rowsAt(ctx, [
            ['TS = S^{-1}(ST)S,  p(TS) = S^{-1}p(ST)S', C.GREY_A, { font: 'math' }],
            ['p(TS) = 0 ⇔ p(ST) = 0:  same minpoly', K.hi, { bold: true }]
          ], 480, 432, 24);
        });
      });
      // ---- right: 5B.8
      emph(ctx, p.e8, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.v });
        tx(ctx, '5B.8:  rotation by 1° on R^{2}', 794, 70, { size: 14.5, font: 'sans', color: K.v, bold: true });
        P8.draw(ctx);
        for (let k = 0; k <= 180; k += 2) dot(ctx, P8.X(Math.cos(k * deg)), P8.Y(Math.sin(k * deg)), C.GREY_C, 1.3);
        const o = [P8.X(0), P8.Y(0)];
        vec(ctx, ...o, P8.X(1), P8.Y(0), K.v, { width: 2.8 });
        vec(ctx, ...o, P8.X(Math.cos(deg)), P8.Y(Math.sin(deg)), K.w, { width: 2, head: 8 });
        tx(ctx, '(1, 0)', P8.X(1), P8.Y(0) + 15, { size: 13.5, color: K.v });
        tx(ctx, 'T(1, 0)', P8.X(1.02), P8.Y(0.1) - 6, { size: 13.5, color: K.w, align: 'left' });
        fade(ctx, 0.4 + 0.6 * p.e8, () => {
          vec(ctx, ...o, P8.X(-1), P8.Y(0), K.w, { width: 2.8 });
          tx(ctx, 'T^{180}(1, 0) = (-1, 0)', P8.X(-1.25), P8.Y(0) + 15, { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, 'grey dots:  T^{k}(1, 0),  k = 0, .., 180', 794, 228, { size: 13, color: C.GREY_B });
        });
        tx(ctx, 'M(T) =', 732, 270, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 738, 244, [['cos 1°', '-sin 1°'], ['sin 1°', 'cos 1°']], { cw: 72, ch: 26, size: 14.5 });
        rowsAt(ctx, [
          ['T^{180} = -I:  z^{180} + 1 annihilates T', C.GREY_A, { font: 'math' }],
          ['but deg minpoly(T) ≤ dim R^{2} = 2 (5.22)', K.s]
        ], 794, 318, 25);
        fade(ctx, p.fin, () => {
          rowsAt(ctx, [
            ['trace = 2 cos 1° ≈ 1.99970', C.GREY_A, { font: 'math' }],
            ['det = cos^{2} 1° + sin^{2} 1° = 1', C.GREY_A, { font: 'math' }],
            ['T(1, 0) ∉ span((1, 0)), so T ≠ cI', K.w]
          ], 794, 370, 25);
          tx(ctx, 'minpoly = z^{2} - 2(cos 1°)z + 1', 794, 450, { size: 15.5, color: K.p, bold: true });
        });
      });
    }, { e6: 1, e7: 0, b7: 0, e8: 0, fin: 0 });
    const n = F.note(s, 'Holds for both F = R (irreducible) and F = C (factors as (z − i)(z + i)).');
    s.step('5B.6: T<sup>2</sup>(w, z) = (−w, −z) = −I(w, z) ⇒ T<sup>2</sup> + I = 0; since T(1,0) = (0,1) ≠ c(1,0), deg minpoly(T) = 2 and minpoly(T) = z<sup>2</sup> + 1.', t => {
      F.say(t, n, 'Holds for both F = R (irreducible) and F = C (factors as (z − i)(z + i)).');
    });
    s.step('5B.7(a) Explicit counterexample on F<sup>2</sup>: S(z<sub>1</sub>, z<sub>2</sub>) = (z<sub>2</sub>, 0) and T(z<sub>1</sub>, z<sub>2</sub>) = (z<sub>1</sub>, 0)', t => {
      t.to(L, { e6: 0, e7: 1 }, { dur: 1.0 });
      F.say(t, n, 'Then ST = 0 has minpoly z, whereas (TS)(z_{1}, z_{2}) = (z_{2}, 0) ≠ 0 with (TS)^{2} = 0, so minpoly(TS) = z^{2}.');
    });
    s.step('5B.7(b) Rescue when S is invertible: notice TS = S<sup>−1</sup>(ST)S, so Ex 5A.40 gives p(TS) = S<sup>−1</sup> p(ST) S.', t => {
      t.to(L, { b7: 1 }, { dur: 1.1 });
      F.say(t, n, 'Thus p(TS) = 0 ⇔ p(ST) = 0 → minpoly(TS) = minpoly(ST) (if T is invertible, swap the roles of S and T).');
    });
    s.step('5B.8 Counterclockwise rotation by 1 deg on R<sup>2</sup>: M(T) = [[cos 1 deg, −sin 1 deg], [sin 1 deg, cos 1 deg]].', t => {
      t.to(L, { e7: 0, e8: 1 }, { dur: 1.1 });
      F.say(t, n, 'Even though T^{180} + I = 0, Theorem 5.22 bounds deg minpoly(T) ≤ dim R^{2} = 2.');
    });
    s.step('5B.8 Apply Ex 5B.11 (or direct trig check): trace = 2 cos 1 deg, det = cos<sup>2</sup> 1 deg + sin<sup>2</sup> 1 deg = 1.', t => {
      t.to(L, { fin: 1 }, { dur: 1.0 });
      F.say(t, n, 'Hence T ≠ cI and T^{2} − 2(cos 1 deg)T + I = 0 → minpoly(T) = z^{2} − 2(cos 1 deg)z + 1.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 5B.9, 5B.10, 5B.13
  (function () {
    if (!document.getElementById('s-5b9-5b10-5b13-rational-krylov-remainder')) return;
    const s = new Scene('#s-5b9-5b10-5b13-rational-krylov-remainder');
    F.title(s, 'Exercises 5B.9-5B.10 and 5B.13: rational coefficients, Krylov spans that stop growing, the remainder');
    // A = [[1, 2], [3, 4]] has minpoly z^2 - 5z - 2; T(x, y, z) = (z, x, y) has minpoly z^3 - 1
    const kry = [['2', '1', '0'], ['0', '2', '1'], ['1', '0', '2'], ['2', '1', '0'], ['0', '2', '1']];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5B.9
      emph(ctx, p.e9, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.s });
        tx(ctx, '5B.9 example:  A ∈ Q^{2,2}', 166, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
        tx(ctx, 'A = M(T) =', 150, 112, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 156, 88, [['1', '2'], ['3', '4']], { cw: 30, ch: 24, size: 15 });
        const pw = [['I', [['1', '0'], ['0', '1']], 44], ['A', [['1', '2'], ['3', '4']], 126], ['A^{2}', [['7', '10'], ['15', '22']], 208]];
        pw.forEach(q => {
          tx(ctx, q[0], q[2] + 32, 150, { size: 14.5, color: K.T });
          matrix(ctx, q[2], 162, q[1], { cw: 32, ch: 24, size: 14.5, color: () => K.s });
        });
        rowsAt(ctx, [
          ['m = 2:  c_{0}I + c_{1}A = -A^{2}', C.GREY_A, { font: 'math', size: 14 }],
          ['I, A independent: one solution over F', C.GREY_B]
        ], 166, 234, 24);
        fade(ctx, 0.3 + 0.7 * p.rref, () => {
          tx(ctx, 'entries as 4 equations', 166, 286, { size: 13, font: 'sans', color: C.GREY_B });
          const aug = [['1', '1', '-7'], ['0', '2', '-10'], ['0', '3', '-15'], ['1', '4', '-22']];
          const red = [['1', '0', '-2'], ['0', '1', '-5'], ['0', '0', '0'], ['0', '0', '0']];
          matrix(ctx, 34, 300, aug, { cw: 32, ch: 21, size: 14, color: (r, c) => (c === 2 ? K.T : C.WHITE) });
          vec(ctx, 140, 342, 188, 342, K.s, { width: 2.2, u: 0.2 + 0.8 * p.rref });
          tx(ctx, 'RREF', 164, 328, { size: 13, font: 'sans', color: K.s });
          fade(ctx, p.rref, () => matrix(ctx, 196, 300, red, { cw: 32, ch: 21, size: 14, color: (r, c) => (c === 2 && r < 2 ? K.s : C.WHITE), bg: (r, c) => (c === 2 && r < 2 ? K.s : null) }));
        });
        fade(ctx, p.rref, () => {
          rowsAt(ctx, [
            ['c_{0} = -2,  c_{1} = -5,  both in Q', K.s, { font: 'math', size: 14 }],
            ['only field operations of Q were used', C.GREY_B]
          ], 166, 404, 24);
          tx(ctx, 'minpoly(T) = z^{2} - 5z - 2', 166, 452, { size: 15, color: K.p, bold: true });
        });
      });
      // ---- middle: 5B.10
      emph(ctx, p.e10, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.v });
        tx(ctx, '5B.10:  Krylov lists in R^{3}', 480, 70, { size: 14.5, font: 'sans', color: K.v, bold: true });
        tx(ctx, 'T(x, y, z) = (z, x, y),  v = (2, 1, 0)', 480, 94, { size: 14, color: C.GREY_A });
        const cx = i => 372 + i * 54;
        ['v', 'Tv', 'T^{2}v', 'T^{3}v', 'T^{4}v'].forEach((h, i) => {
          const late = i >= 3;
          tx(ctx, h, cx(i), 118, { size: 14, color: late ? K.w : K.v });
          colSlots(ctx, cx(i) - 20, 130, kry[i], late ? K.w : K.v, { fill: late && p.stab > 0.5 ? K.w : null });
        });
        fade(ctx, p.stab, () => {
          bow(ctx, cx(3), 210, cx(0) + 6, 210, K.hi, { bend: -20, width: 2, head: 8, u: p.stab });
          bow(ctx, cx(4), 210, cx(1) + 6, 210, K.hi, { bend: -12, width: 2, head: 8, u: p.stab });
        });
        const base = 318, unit = 20, dims = [1, 2, 3, 3, 3];
        seg(ctx, 346, base, 614, base, C.GREY_C, { width: 1.4 });
        seg(ctx, 346, base - 3 * unit, 614, base - 3 * unit, K.s, { width: 1.4, dash: [5, 4] });
        tx(ctx, 'n = 3', 350, base - 3 * unit - 10, { size: 13, font: 'sans', color: K.s, align: 'left' });
        dims.forEach((d, i) => {
          ctx.save(); ctx.fillStyle = K.s; ctx.globalAlpha *= (i >= 3 ? 0.35 + 0.4 * p.stab : 0.75);
          ctx.fillRect(cx(i) - 14, base - d * unit, 28, d * unit); ctx.restore();
          tx(ctx, 'm = ' + i, cx(i), base + 13, { size: 13, font: 'sans', color: C.GREY_B });
        });
        tx(ctx, 'bars:  dim span(v, .., T^{m}v)', 480, base + 36, { size: 13.5, color: K.s });
        fade(ctx, 0.3 + 0.7 * Math.max(p.rel, p.stab), () => rowsAt(ctx, [
          ['minpoly(T) = z^{3} - 1:  d = n = 3', K.p, { font: 'math' }],
          ['T^{3} = I:  c_{0} = -1,  c_{1} = c_{2} = 0', C.GREY_A, { font: 'math' }]
        ], 480, 382, 24));
        fade(ctx, p.stab, () => {
          tx(ctx, 'T^{3}v = v,  T^{4}v = Tv: nothing new', 480, 430, { size: 13.5, color: K.hi });
          tx(ctx, 'the span stops growing at power n - 1 = 2', 480, 455, { size: 14, font: 'sans', color: K.U, bold: true });
        });
      });
      // ---- right: 5B.13
      emph(ctx, p.e13, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.p });
        tx(ctx, '5B.13:  divide p by q = minpoly(A)', 794, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        rowsAt(ctx, [
          ['q = z^{2} - 5z - 2,   p = z^{3}', K.p, { font: 'math', size: 14.5 }],
          ['z^{3} = q · (z + 5) + (27z + 10)', K.p, { font: 'math', size: 14.5 }],
          ['r = 27z + 10,  deg r = 1 < 2 = deg q', K.hi, { font: 'math' }],
          ['p(A) = q(A)s(A) + r(A) = 0 + r(A)', C.GREY_A, { font: 'math' }]
        ], 794, 100, 25);
        tx(ctx, 'A^{3} =', 694, 232, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 698, 208, [['37', '54'], ['81', '118']], { cw: 32, ch: 24, size: 14 });
        tx(ctx, '= 27', 782, 232, { size: 15, color: K.hi });
        matrix(ctx, 802, 208, [['1', '2'], ['3', '4']], { cw: 24, ch: 24, size: 14 });
        tx(ctx, '+ 10', 870, 232, { size: 15, color: K.hi });
        matrix(ctx, 890, 208, [['1', '0'], ['0', '1']], { cw: 24, ch: 24, size: 14 });
        tx(ctx, '37 = 27 + 10,   118 = 108 + 10', 794, 278, { size: 13.5, color: C.GREY_B });
        fade(ctx, 0.35 + 0.65 * p.e13, () => {
          rowsAt(ctx, [
            ['uniqueness: r_{1}(A) = r_{2}(A), deg r_{j} < 2', C.GREY_A, { font: 'math' }],
            ['then (r_{1} - r_{2})(A) = 0 with degree < deg q', C.GREY_A, { font: 'math' }],
            ['only the zero polynomial does that', K.bad]
          ], 794, 320, 26);
          tx(ctx, 'A^{3} = r(A) for the one r = 27z + 10', 794, 432, { size: 15, color: K.hi, bold: true });
        });
      });
    }, { e9: 1, rref: 0, e10: 0, rel: 0, stab: 0, e13: 0 });
    const n = F.note(s, 'Because I, A, …, A^{m−1} is linearly independent over F, c_{0} I + ⋯ + c_{m−1}A^{m−1} = −A^{m} has one solution.');
    s.step('5B.9 Let m = deg minpoly(T) and A = M(T) in Q<sup>n,n</sup>: all powers I, A, …, A<sup>m</sup> have rational entries.', t => {
      F.say(t, n, 'Because I, A, …, A^{m−1} is linearly independent over F, c_{0} I + ⋯ + c_{m−1}A^{m−1} = −A^{m} has one solution.');
    });
    s.step('5B.9 Gaussian elimination (RREF) on the n<sup>2</sup> × (m+1) rational augmented matrix uses only field operations in Q.', t => {
      t.to(L, { rref: 1 }, { dur: 1.2 });
      F.say(t, n, 'Consistency over F prevents 0 = 1, and full column rank m leaves zero free variables, so every c_{k} is rational.');
    });
    s.step('5B.10 Let n = dim V ≥ 1 and d = deg minpoly(T) ≤ n, with T<sup>d</sup> = −c<sub>0</sub> I − … − c<sub>d−1</sub>T<sup>d−1</sup>.', t => {
      t.to(L, { e9: 0, e10: 1, rel: 1 }, { dur: 1.1 });
      F.say(t, n, 'Induct on m ≥ n − 1: for m + 1 ≥ n ≥ d, multiply by T^{m+1−d}v so T^{m+1}v = −Σ_{j} c_{j} T^{m+1−d+j}v.');
    });
    s.step('5B.10 Every exponent m + 1 − d + j lies in {0, …, m}, so T<sup>m+1</sup>v lies in span(v, …, T<sup>m</sup> v) = span(v, …, T<sup>n−1</sup>v).', t => {
      t.to(L, { stab: 1 }, { dur: 1.2 });
      F.say(t, n, 'Proves Krylov subspace K_{m+1}(T, v) stops growing no later than power dim V − 1.');
    });
    s.step('5B.13 Let q = minpoly(T): Division Algorithm 4.9 writes p = q s + r with deg r &lt; deg q, so p(T) = q(T)s(T) + r(T) = r(T).', t => {
      t.to(L, { e10: 0, e13: 1 }, { dur: 1.1 });
      F.say(t, n, 'Uniqueness: if r_{1}(T) = r_{2}(T) with deg r_{1}, deg r_{2} < deg q, then (r_{1} − r_{2})(T) = 0 forces r_{1} = r_{2}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 5B.11-5B.12
  (function () {
    if (!document.getElementById('s-5b11-5b12-2x2-and-diagonal-minpoly')) return;
    const s = new Scene('#s-5b11-5b12-2x2-and-diagonal-minpoly');
    F.title(s, 'Exercises 5B.11-5B.12: the minimal polynomial of a 2 × 2 matrix and of diag(1, 2, .., n)');
    const Pa = plane({ x: 330, y: 92, w: 212, h: 132, xr: [-0.5, 2.5], yr: [-0.5, 2.5] });
    const Pb = plane({ x: 330, y: 272, w: 212, h: 126, xr: [-0.5, 2.5], yr: [-0.5, 3.4] });
    const PG = plane({ x: 592, y: 208, w: 336, h: 160, xr: [0.4, 4.6], yr: [-1.3, 1.6], equal: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5B.11
      emph(ctx, p.eL, () => {
        panel(ctx, 16, 50, 540, 422, { color: K.T });
        tx(ctx, '5B.11:  dim V = 2,  A = M(T)', 286, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
        tx(ctx, 'A =', 70, 116, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 76, 92, [['a', 'c'], ['b', 'd']], { cw: 30, ch: 24, size: 15 });
        tx(ctx, 'example', 200, 116, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'right' });
        matrix(ctx, 208, 92, [['1', '2'], ['3', '4']], { cw: 30, ch: 24, size: 15 });
        const diag = (r, c) => (r === c);
        tx(ctx, 'A^{2} =', 112, 176, { size: 15, color: C.GREY_A, align: 'right' });
        matrix(ctx, 118, 152, [['a^{2} + bc', 'ac + cd'], ['ab + bd', 'bc + d^{2}']], { cw: 90, ch: 24, size: 14.5, color: (r, c) => (diag(r, c) ? C.WHITE : K.w) });
        tx(ctx, '(a + d)A =', 112, 236, { size: 15, color: C.GREY_A, align: 'right' });
        matrix(ctx, 118, 212, [['a^{2} + ad', 'ac + cd'], ['ab + bd', 'ad + d^{2}']], { cw: 90, ch: 24, size: 14.5, color: (r, c) => (diag(r, c) ? C.WHITE : K.w) });
        tx(ctx, 'A^{2} - (a + d)A =', 112, 296, { size: 14, color: C.GREY_A, align: 'right' });
        matrix(ctx, 118, 272, [['bc - ad', '0'], ['0', 'bc - ad']], { cw: 90, ch: 24, size: 14.5, color: (r, c) => (diag(r, c) ? K.hi : C.GREY_C), bg: (r, c) => (diag(r, c) ? K.hi : null) });
        tx(ctx, 'off-diagonal terms cancel', 208, 334, { size: 13, font: 'sans', color: K.w });
        tx(ctx, 'A^{2} - (a + d)A + (ad - bc)I = 0', 160, 362, { size: 15, color: K.hi, bold: true });
        tx(ctx, 'example:  A^{2} - 5A - 2I = 0', 160, 386, { size: 13.5, color: C.GREY_B });
        fade(ctx, 0.3 + 0.7 * p.split, () => rowsAt(ctx, [
          ['deg minpoly(T) ∈ {1, 2} (5.22)', K.s],
          ['deg 1 ⇔ T = λI ⇔ b = c = 0, a = d', K.s]
        ], 160, 414, 22));
        fade(ctx, p.fin, () => tx(ctx, 'else z^{2} - (a + d)z + (ad - bc)', 160, 460, { size: 14.5, color: K.p, bold: true }));
        // mini planes
        fade(ctx, 0.35 + 0.65 * p.split, () => {
          seg(ctx, 312, 84, 312, 460, C.GREY_D, { width: 1 });
          Pa.draw(ctx);
          const oa = [Pa.X(0), Pa.Y(0)];
          [[1, 0], [0, 1], [0.7, 0.7]].forEach(q => {
            vec(ctx, ...oa, Pa.X(2 * q[0]), Pa.Y(2 * q[1]), K.w, { width: 2, dash: [5, 4], head: 8 });
            vec(ctx, ...oa, Pa.X(q[0]), Pa.Y(q[1]), K.v, { width: 2.6, head: 9 });
          });
          tx(ctx, 'b = c = 0, a = d = 2:  T = 2I', 436, 238, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'minpoly z - 2', 436, 258, { size: 14, color: K.p });
          Pb.draw(ctx);
          const ob = [Pb.X(0), Pb.Y(0)];
          clipP(ctx, Pb, () => seg(ctx, Pb.X(-1), Pb.Y(0), Pb.X(3), Pb.Y(0), K.v, { width: 2, dash: [6, 5] }));
          vec(ctx, ...ob, Pb.X(1), Pb.Y(3), K.w, { width: 2.6 });
          vec(ctx, ...ob, Pb.X(1), Pb.Y(0), K.v, { width: 2.6 });
          tx(ctx, 'A(1, 0) = (1, 3)', Pb.X(1) + 8, Pb.Y(3) + 6, { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, '(1, 0)', Pb.X(1) + 6, Pb.Y(0) + 14, { size: 13.5, color: K.v, align: 'left' });
          tx(ctx, '(1, 3) ∉ span((1, 0)): degree 2', 436, 418, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, p.fin, () => tx(ctx, 'minpoly z^{2} - 5z - 2', 436, 444, { size: 14.5, color: K.p, bold: true }));
      });
      // ---- right: 5B.12
      emph(ctx, p.e12, () => {
        panel(ctx, 570, 50, 374, 422, { color: K.eig });
        tx(ctx, '5B.12 with n = 4:  T = diag(1, 2, 3, 4)', 757, 70, { size: 14.5, font: 'sans', color: K.eig, bold: true });
        const D = [['1', '0', '0', '0'], ['0', '2', '0', '0'], ['0', '0', '3', '0'], ['0', '0', '0', '4']];
        matrix(ctx, 596, 90, D, { cw: 28, ch: 23, size: 14, color: (r, c) => (r === c ? K.eig : C.GREY_C) });
        rowsAt(ctx, ['1', '2', '3', '4'].map(k => ['Te_{' + k + '} = ' + k + 'e_{' + k + '}', K.eig, { font: 'math', size: 14.5 }]), 800, 101, 23, { align: 'center' });
        PG.draw(ctx);
        for (let k = 1; k <= 4; k++) tx(ctx, String(k), PG.X(k), PG.Y(0) + 14, { size: 12.5, font: 'sans', color: C.GREY_C });
        fade(ctx, 0.4 + 0.6 * p.e12, () => curve(ctx, PG, z => (z - 1) * (z - 2) * (z - 3) * (z - 4), 0.4, 4.6, K.p));
        fade(ctx, p.e12, () => {
          for (let k = 1; k <= 4; k++) dot(ctx, PG.X(k), PG.Y(0), K.eig, 6);
          tx(ctx, '(z - 1)(z - 2)(z - 3)(z - 4)', PG.X(2.5), PG.Y(1.4), { size: 14, color: K.p });
        });
        fade(ctx, 0.3 + 0.7 * p.e12, () => tx(ctx, 'zeros 1, 2, 3, 4 of p = minpoly(T) (5.27a)', 757, 386, { size: 13.5, font: 'sans', color: K.eig }));
        fade(ctx, p.deg, () => {
          rowsAt(ctx, [
            ['so (z - 1)(z - 2)(z - 3)(z - 4) divides p;', C.GREY_A],
            ['deg p ≤ dim F^{4} = 4 and p is monic', K.s]
          ], 757, 410, 22);
          tx(ctx, 'minpoly(T) = (z - 1)(z - 2)(z - 3)(z - 4)', 757, 458, { size: 14.5, color: K.p, bold: true });
        });
      });
    }, { eL: 1, split: 0, fin: 0, e12: 0, deg: 0 });
    const n = F.note(s, 'Gives [[bc − ad, 0], [0, bc − ad]] = −(ad − bc)I_{2} → M(T^{2} − (a+d)T + (ad − bc)I) = 0.');
    s.step('5B.11(a) Multiply A<sup>2</sup> = [[a<sup>2</sup> + bc, ac + cd], [ab + bd, bc + d<sup>2</sup>]] and subtract (a + d)A.', t => {
      F.say(t, n, 'Gives [[bc − ad, 0], [0, bc − ad]] = −(ad − bc)I_{2} → M(T^{2} − (a+d)T + (ad − bc)I) = 0.');
    });
    s.step('5B.11(b) Since dim V = 2 &gt; 0, Theorem 5.22 restricts deg minpoly(T) to {1, 2}', t => {
      t.to(L, { split: 1 }, { dur: 1.1 });
      F.say(t, n, 'deg minpoly(T) = 1 iff T − λ I = 0 for some λ iff b = c = 0 and a = d = λ.');
    });
    s.step('5B.11(b) When b = c = 0 and a = d, T = aI has minpoly z − a; otherwise deg minpoly(T) = 2', t => {
      t.to(L, { fin: 1 }, { dur: 1.0 });
      F.say(t, n, 'Uniqueness of monic degree-2 annihilator (5.22) immediately pins down z^{2} − (a + d)z + (ad − bc).');
    });
    s.step('5B.12 T(x<sub>1</sub>, …, x<sub>n</sub>) = (x<sub>1</sub>, 2x<sub>2</sub>, …, nx<sub>n</sub>) on F<sup>n</sup>: Te<sub>k</sub> = k e<sub>k</sub> shows 1, 2, …, n are n distinct eigenvalues.', t => {
      t.to(L, { eL: 0, e12: 1 }, { dur: 1.3 });
      F.say(t, n, 'By Theorem 5.27(a), 1, 2, …, n are all zeros of p = minpoly(T), so (z − 1)(z − 2)…(z − n) divides p.');
    });
    s.step('5B.12 Meanwhile Theorem 5.22 gives deg p ≤ dim F<sup>n</sup> = n, and p is monic', t => {
      t.to(L, { deg: 1 }, { dur: 1.0 });
      F.say(t, n, 'A monic multiple of (z-1)…(z-n) with degree ≤ n equals (z-1)…(z-n), so that product is minpoly(T).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 5B.14-5B.15
  (function () {
    if (!document.getElementById('s-5b14-5b15-inverse-minpoly-discontinuity')) return;
    const s = new Scene('#s-5b14-5b15-inverse-minpoly-discontinuity');
    F.title(s, 'Exercises 5B.14-5B.15: the minimal polynomial of T^{-1}, and the jump of dim range(T - λI)');
    const PZ = plane({ x: 500, y: 84, w: 236, h: 168, xr: [-0.3, 3.0], yr: [-1.2, 1.2] });
    const PF = plane({ x: 520, y: 292, w: 404, h: 118, xr: [-0.3, 3.1], yr: [0, 3.5], equal: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5B.14
      emph(ctx, p.eL, () => {
        panel(ctx, 16, 50, 460, 422, { color: K.p });
        tx(ctx, '5B.14:  p = minpoly(T),  coefficients of 1, z, .., z^{5}', 246, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        const sx = 124, cw = 52, gap = 6, cx = i => sx + i * (cw + gap) + cw / 2;
        ['1', 'z', 'z^{2}', 'z^{3}', 'z^{4}', 'z^{5}'].forEach((h, i) => tx(ctx, h, cx(i), 98, { size: 14, color: C.GREY_B }));
        tx(ctx, 'p', 110, 128, { size: 15, color: K.p, align: 'right' });
        slots(ctx, sx, 112, ['4', '5', '-6', '-7', '2', '1'], { cw, ch: 32, gap, size: 15, color: i => (i === 0 ? K.s : K.p), fill: i => (i === 0 ? K.s : null) });
        tx(ctx, 'p(0) = 4 ≠ 0, so T is invertible (5.32)', 246, 166, { size: 14, color: K.s });
        fade(ctx, 0.25 + 0.75 * p.rev, () => {
          for (let i = 0; i < 6; i++) vec(ctx, cx(i), 180, cx(5 - i), 214, K.p, { width: 1.4, head: 6, u: p.rev });
          tx(ctx, 'z^{5}p(1/z)', 110, 234, { size: 14, color: K.p, align: 'right' });
          slots(ctx, sx, 218, ['1', '2', '-7', '-6', '5', '4'], { cw, ch: 32, gap, size: 15, color: K.p });
          tx(ctx, '÷ 4', 104, 270, { size: 14.5, color: K.s, align: 'right' });
          for (let i = 0; i < 6; i++) vec(ctx, cx(i), 254, cx(i), 278, K.s, { width: 1.4, head: 6, u: p.rev });
          tx(ctx, 'q', 110, 298, { size: 15, color: K.p, align: 'right' });
          slots(ctx, sx, 282, ['1/4', '1/2', '-7/4', '-3/2', '5/4', '1'], { cw, ch: 32, gap, size: 14.5, color: i => (i === 5 ? K.hi : K.p), fill: i => (i === 5 ? K.hi : null) });
        });
        fade(ctx, p.rev, () => {
          tx(ctx, 'q(T^{-1}) = (1/4)(T^{-1})^{5}p(T) = 0,  q monic of degree 5', 246, 334, { size: 14, color: C.GREY_A });
        });
        fade(ctx, p.mn, () => {
          rowsAt(ctx, [
            ['s = minpoly(T^{-1}) of degree d has s(0) ≠ 0 (5.32)', C.GREY_A, { font: 'math' }],
            ['(1/s(0))T^{d}s(T^{-1}) is a monic annihilator of T of degree d', C.GREY_A, { font: 'math' }],
            ['d < 5 would contradict deg minpoly(T) = 5', K.bad]
          ], 246, 368, 25);
          tx(ctx, 'minpoly(T^{-1}) = q', 246, 452, { size: 15.5, color: K.p, bold: true });
        });
      });
      // ---- right: 5B.15
      emph(ctx, p.eR, () => {
        panel(ctx, 490, 50, 454, 422, { color: K.bad });
        tx(ctx, '5B.15 example:  T = diag(1, 2, 2) on C^{3}', 717, 70, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        PZ.draw(ctx);
        tx(ctx, 'λ ∈ C', PZ.x + PZ.w - 4, PZ.y + 12, { size: 13.5, color: C.GREY_B, align: 'right' });
        fade(ctx, p.disk, () => {
          ctx.save(); ctx.beginPath(); ctx.arc(PZ.X(1), PZ.Y(0), PZ.k, 0, 2 * Math.PI);
          ctx.globalAlpha *= 0.16; ctx.fillStyle = K.s; ctx.fill(); ctx.restore();
          ctx.save(); ctx.beginPath(); ctx.arc(PZ.X(1), PZ.Y(0), PZ.k, 0, 2 * Math.PI);
          ctx.strokeStyle = K.s; ctx.lineWidth = 1.8; ctx.setLineDash([5, 4]); ctx.stroke(); ctx.restore();
          tx(ctx, 'δ = 1', PZ.X(1 + Math.cos(1)) + 6, PZ.Y(Math.sin(1)) - 2, { size: 13.5, color: K.s, align: 'left' });
          seg(ctx, PZ.X(1), PZ.Y(0), PZ.X(1 + Math.cos(1)), PZ.Y(Math.sin(1)), K.s, { width: 1.4 });
        });
        dot(ctx, PZ.X(1), PZ.Y(0), K.eig, 6); dot(ctx, PZ.X(2), PZ.Y(0), K.eig, 6);
        tx(ctx, 'α = 1', PZ.X(1), PZ.Y(0) + 17, { size: 14, color: K.eig });
        tx(ctx, '2', PZ.X(2) + 10, PZ.Y(0) + 15, { size: 14, color: K.eig });
        rowsAt(ctx, [
          ['n = 3', C.GREY_A, { font: 'math' }],
          ['f(λ) = dim range(T - λI)', K.s, { font: 'math' }]
        ], 750, 102, 24, { align: 'left' });
        fade(ctx, p.fa, () => rowsAt(ctx, [
          ['f(1) = 2 ≤ n - 1', K.bad, { font: 'math' }],
          ['f(2) = 1', C.GREY_B, { font: 'math' }]
        ], 750, 160, 24, { align: 'left' }));
        fade(ctx, p.disk, () => rowsAt(ctx, [
          ['f(λ) = 3 for', K.s],
          ['0 < |λ - 1| < 1', K.s, { font: 'math' }]
        ], 750, 218, 24, { align: 'left' }));
        // the graph of f along real λ
        PF.draw(ctx);
        tx(ctx, 'f', PF.X(0) + 10, PF.y + 4, { size: 14, color: K.s, align: 'left' });
        tx(ctx, 'real λ', PF.x + PF.w, PF.Y(0) - 12, { size: 13, color: C.GREY_B, align: 'right' });
        for (let k = 1; k <= 3; k++) {
          tx(ctx, String(k), PF.X(k), PF.Y(0) + 13, { size: 12.5, font: 'sans', color: C.GREY_C });
          tx(ctx, String(k), PF.x - 6, PF.Y(k), { size: 12.5, font: 'sans', color: C.GREY_C, align: 'right' });
        }
        fade(ctx, 0.35 + 0.65 * p.disk, () => {
          const gap = 7;
          [[-0.3, 1], [1, 2], [2, 3.1]].forEach(([a, b]) => seg(ctx, PF.X(a) + (a > 0 ? gap : 0), PF.Y(3), PF.X(b) - (b < 3 ? gap : 0), PF.Y(3), K.s, { width: 3 }));
          ring(ctx, PF.X(1), PF.Y(3), 6, K.s); ring(ctx, PF.X(2), PF.Y(3), 6, K.s);
        });
        fade(ctx, p.fa, () => {
          dot(ctx, PF.X(1), PF.Y(2), K.bad, 6); dot(ctx, PF.X(2), PF.Y(1), C.GREY_B, 6);
          seg(ctx, PF.X(1), PF.Y(2) - 8, PF.X(1), PF.Y(3) + 8, K.bad, { width: 1.4, dash: [3, 3] });
        });
        fade(ctx, p.disk, () => {
          tx(ctx, 'f(λ) → 3 ≠ 2 = f(α) as λ → α', 717, 444, { size: 15, color: K.bad, bold: true });
          tx(ctx, 'f drops exactly at the eigenvalues of T', 717, 466, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
      });
    }, { eL: 1, rev: 0, mn: 0, eR: 0, fa: 0, disk: 0 });
    const n = F.note(s, 'Apply (1/4)(T^{−1})^{5} to 4I + 5T − 6T^{2} − 7T^{3} + 2T^{4} + T^{5} = 0.');
    s.step('5B.14 Constant term p(0) = 4 ≠ 0 confirms T is invertible (Theorem 5.32)', t => {
      F.say(t, n, 'Apply (1/4)(T^{−1})^{5} to 4I + 5T − 6T^{2} − 7T^{3} + 2T^{4} + T^{5} = 0.');
    });
    s.step('5B.14 Term-by-term: (T<sup>−1</sup>)<sup>5</sup> + (5/4)(T<sup>−1</sup>)<sup>4</sup> − (6/4)(T<sup>−1</sup>)<sup>3</sup> − (7/4)(T<sup>−1</sup>)<sup>2</sup> + (2/4)T<sup>−1</sup> + (1/4)I = 0.', t => {
      t.to(L, { rev: 1 }, { dur: 1.3 });
      F.say(t, n, 'Gives monic degree-5 annihilator q(z) = 1/4 + (1/2)z − (7/4)z^{2} − (3/2)z^{3} + (5/4)z^{4} + z^{5}.');
    });
    s.step('5B.14 Why deg minpoly(T<sup>−1</sup>) cannot be d &lt; 5: s = minpoly(T<sup>−1</sup>) of degree d has s(0) ≠ 0 because T<sup>−1</sup> is invertible (5.32).', t => {
      t.to(L, { mn: 1 }, { dur: 1.0 });
      F.say(t, n, 'Reversing s via (1/s(0)) T^{d} s(T^{−1}) = 0 would annihilate T in degree d < 5 = deg minpoly(T).');
    });
    s.step('5B.15 Let n = dim<sub>C</sub> V &gt; 0: by Theorem 5.19, T has at least one eigenvalue α ∈ C', t => {
      t.to(L, { eL: 0, eR: 1, fa: 1 }, { dur: 1.2 });
      F.say(t, n, 'By Theorem 5.7, T − α I is not surjective, so f(α) = dim range(T − α I) ≤ n − 1.');
    });
    s.step('5B.15 By Exercise 5A.11, there exists δ &gt; 0 such that T − λ I is invertible (hence surjective) whenever 0 &lt; |α − λ| &lt; δ.', t => {
      t.to(L, { disk: 1 }, { dur: 1.2 });
      F.say(t, n, 'On that punctured disk f(λ) = n, so lim_{λ → α} f(λ) = n ≠ f(α): f is not continuous.');
    });
    s.done();
  })();
})();
