/* Axler, Linear Algebra Done Right 4e, ch05x8 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, matrix, fade } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, eig: C.PINK, p: C.ORANGE, f: C.MAROON, bad: C.RED, hi: C.YELLOW };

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
  // Graph of f on plane P over [a, b].
  function curve(ctx, P, f, a, b, color, o = {}) {
    clipP(ctx, P, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.setLineDash(o.dash || []); ctx.beginPath();
      const n = 160;
      for (let i = 0; i <= n; i++) { const z = a + (b - a) * i / n; const X = P.X(z), Y = P.Y(f(z)); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.restore();
    });
  }
  // The line through the origin of P in direction (dx, dy), clipped to P.
  function line(ctx, P, dx, dy, color, o = {}) {
    clipP(ctx, P, () => seg(ctx, P.X(-20 * dx), P.Y(-20 * dy), P.X(20 * dx), P.Y(20 * dy), color, { width: o.width ?? 2, dash: o.dash ?? [6, 5] }));
  }
  // An arrow in plane P from data point a to data point b.
  const pv = (ctx, P, a, b, color, o = {}) => vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, Object.assign({ width: 3 }, o));
  // An emphasised panel: dim at 0.55 until its key k is 1.
  const emph = (ctx, k, fn) => fade(ctx, 0.55 + 0.45 * k, fn);

  // ---------------------------------------------------------------- Scene 1: 5D.13-5D.15
  (function () {
    if (!document.getElementById('s-5d13-5d15-commutant-powers-gcd')) return;
    const s = new Scene('#s-5d13-5d15-commutant-powers-gcd');
    F.title(s, "Exercises 5D.13-5D.15: the commutant of diag(a_{1}, .., a_{n}), invertible powers T^{k}, and gcd(p, p′) = 1");
    // 5D.14(a): T(z1, z2) = (z2, 0); 5D.14(b): roots of z^3 = 8 and z^3 = -1
    const PA = plane({ x: 344, y: 84, w: 272, h: 170, xr: [-1.5, 1.7], yr: [-0.7, 1.4] });
    const PB = plane({ x: 344, y: 84, w: 272, h: 190, xr: [-2.5, 2.5], yr: [-2.2, 2.2] });
    // 5D.15: p = z^3 - z (distinct zeros) and p = (z - 1)^2 (z + 1) (repeated zero)
    const PG1 = plane({ x: 664, y: 84, w: 260, h: 112, xr: [-1.6, 1.6], yr: [-1.2, 1.2], equal: false });
    const PG2 = plane({ x: 664, y: 262, w: 260, h: 112, xr: [-1.6, 1.8], yr: [-1.2, 1.8], equal: false });
    const r3 = Math.sqrt(3);
    const roots8 = [[2, 0], [-1, r3], [-1, -r3]], rootsm1 = [[-1, 0], [0.5, r3 / 2], [0.5, -r3 / 2]];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5D.13 with A = diag(1, 2, 3)
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.T });
        tx(ctx, '5D.13 example:  A = diag(1, 2, 3)', 166, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
        tx(ctx, 'A =', 56, 128, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 62, 92, [['1', '0', '0'], ['0', '2', '0'], ['0', '0', '3']], { cw: 24, ch: 24, size: 14.5, color: (r, c) => (r === c ? K.T : C.GREY_C) });
        tx(ctx, 'B =', 172, 128, { size: 15, color: K.v, align: 'right' });
        matrix(ctx, 178, 92, [['b_{11}', 'b_{12}', 'b_{13}'], ['b_{21}', 'b_{22}', 'b_{23}'], ['b_{31}', 'b_{32}', 'b_{33}']], { cw: 40, ch: 24, size: 14, color: () => K.v });
        tx(ctx, '(AB - BA)_{j,k} = (a_{j} - a_{k})B_{j,k}', 166, 188, { size: 14.5 });
        tx(ctx, 'AB - BA =', 114, 245, { size: 14.5, align: 'right' });
        matrix(ctx, 120, 206, [['0', '-b_{12}', '-2b_{13}'], ['b_{21}', '0', '-b_{23}'], ['2b_{31}', 'b_{32}', '0']], {
          cw: 54, ch: 26, size: 14, color: (r, c) => (r === c ? C.GREY_C : C.WHITE), bg: (r, c) => (r === c ? null : K.bad)
        });
        rowsAt(ctx, [
          ['each factor a_{j} - a_{k} with j ≠ k is nonzero,', C.GREY_A],
          ['so AB = BA forces every off-diagonal b_{jk} = 0', K.bad]
        ], 166, 306, 22);
        tx(ctx, 'AB = BA  ⇔  B =', 140, 388, { size: 14.5, align: 'right' });
        matrix(ctx, 146, 352, [['b_{11}', '0', '0'], ['0', 'b_{22}', '0'], ['0', '0', 'b_{33}']], { cw: 40, ch: 24, size: 14, color: (r, c) => (r === c ? K.v : K.bad) });
        tx(ctx, 'only diagonal B commute with A', 166, 450, { size: 14.5, font: 'sans', color: K.T, bold: true });
      });
      // ---- middle: 5D.14(a), then 5D.14(b)
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.s });
        fade(ctx, 1 - p.b, () => {
          tx(ctx, '5D.14(a):  T(z_{1}, z_{2}) = (z_{2}, 0)', 480, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
          PA.draw(ctx);
          line(ctx, PA, 1, 0, K.eig, { width: 2.4 });
          tx(ctx, 'E(0, T)', PA.X(1.66), PA.Y(0) + 16, { size: 14, color: K.eig, align: 'right' });
          const o = [0, 0];
          pv(ctx, PA, o, [0, 1], K.v);
          tx(ctx, 'e_{2}', PA.X(0) - 10, PA.Y(1), { size: 15, color: K.v, align: 'right' });
          pv(ctx, PA, o, [1, 0], K.w);
          tx(ctx, 'Te_{2} = e_{1}', PA.X(1) + 4, PA.Y(0) - 16, { size: 14, color: K.w, align: 'left' });
          bow(ctx, PA.X(0) + 8, PA.Y(1) + 2, PA.X(1) - 2, PA.Y(0) - 9, K.T, { bend: -22, width: 1.8, head: 7 });
          tx(ctx, 'T', PA.X(0.62), PA.Y(0.72), { size: 15, color: K.T });
          bow(ctx, PA.X(1) - 6, PA.Y(0) + 8, PA.X(0) + 8, PA.Y(0) + 8, K.bad, { bend: -22, width: 1.8, head: 7 });
          dot(ctx, PA.X(0), PA.Y(0), K.bad, 5);
          tx(ctx, 'Te_{1} = 0', PA.X(0.5), PA.Y(0) + 44, { size: 14, color: K.bad });
          rowsAt(ctx, [
            ['T^{2}(z_{1}, z_{2}) = T(z_{2}, 0) = (0, 0)', C.GREY_A, { font: 'math' }],
            ['T^{2} = 0 has the diagonal matrix 0', K.s],
            ['minpoly(T) = z^{2}: a repeated factor', K.bad],
            ['the only eigenvectors lie on E(0, T)', K.eig],
            ['T is not invertible: Te_{1} = 0', K.bad]
          ], 480, 290, 26);
          tx(ctx, 'T^{2} diagonalizable, T is not', 480, 446, { size: 14.5, font: 'sans', color: K.s, bold: true });
        });
        fade(ctx, p.b, () => {
          tx(ctx, '5D.14(b):  k = 3,  μ_{1} = 8,  μ_{2} = -1', 480, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
          PB.draw(ctx);
          tx(ctx, 'Re', PB.x + PB.w - 4, PB.Y(0) - 12, { size: 13, font: 'sans', color: C.GREY_B, align: 'right' });
          ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.setLineDash([4, 4]);
          [2, 1].forEach(r => { ctx.beginPath(); ctx.arc(PB.X(0), PB.Y(0), r * PB.k, 0, 2 * Math.PI); ctx.stroke(); });
          ctx.restore();
          roots8.forEach(z => dot(ctx, PB.X(z[0]), PB.Y(z[1]), K.eig, 6));
          rootsm1.forEach(z => ring(ctx, PB.X(z[0]), PB.Y(z[1]), 6, K.eig));
          tx(ctx, '2', PB.X(2) + 6, PB.Y(0) + 15, { size: 14, color: K.eig, align: 'left' });
          tx(ctx, '-1', PB.X(-1) - 6, PB.Y(0) + 15, { size: 14, color: K.eig, align: 'right' });
          tx(ctx, 'z^{3} = 8', PB.X(-1) - 10, PB.Y(r3) - 2, { size: 14, color: K.eig, align: 'right' });
          tx(ctx, 'z^{3} = -1', PB.X(0.62), PB.Y(1.3), { size: 14, color: K.eig, align: 'left' });
          rowsAt(ctx, [
            ['e.g. T = diag(2, -1),  T^{3} = diag(8, -1)', C.GREY_A, { font: 'math' }],
            ['Q(z) = (z^{3} - 8)(z^{3} + 1),  Q(T) = 0', K.p, { font: 'math' }],
            ['μ_{j} ≠ 0, so each z^{3} - μ_{j} has 3 distinct zeros', C.GREY_A],
            ['6 = deg Q distinct zeros in all', K.eig]
          ], 480, 300, 26);
          tx(ctx, 'minpoly(T) | Q: no repeated zero', 480, 446, { size: 14.5, font: 'sans', color: K.s, bold: true });
        });
      });
      // ---- right: 5D.15
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.p });
        tx(ctx, "5D.15:  p and p′ decide diagonalizability", 794, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        fade(ctx, 0.7 + 0.3 * p.g1, () => {
          PG1.draw(ctx);
          curve(ctx, PG1, z => z * z * z - z, -1.6, 1.6, K.p);
          curve(ctx, PG1, z => 3 * z * z - 1, -1.6, 1.6, K.p, { dash: [5, 4], width: 1.8 });
          [-1, 0, 1].forEach(z => dot(ctx, PG1.X(z), PG1.Y(0), K.eig, 5.5));
          [-1, 1].forEach(sg => ring(ctx, PG1.X(sg / r3), PG1.Y(0), 5, K.p));
          tx(ctx, 'p solid, p′ dashed', PG1.x + PG1.w - 4, PG1.Y(-0.95), { size: 13, font: 'sans', color: C.GREY_B, align: 'right' });
          rowsAt(ctx, [
            ['p = z^{3} - z = (z + 1)z(z - 1)', K.p, { font: 'math' }],
            ['remainders -2z/3, then -1:  gcd(p, p′) = 1', K.s]
          ], 794, 214, 22);
        });
        fade(ctx, 0.7 + 0.3 * p.g2, () => {
          PG2.draw(ctx);
          curve(ctx, PG2, z => (z - 1) * (z - 1) * (z + 1), -1.6, 1.8, K.p);
          curve(ctx, PG2, z => 3 * z * z - 2 * z - 1, -1.6, 1.8, K.p, { dash: [5, 4], width: 1.8 });
          dot(ctx, PG2.X(-1), PG2.Y(0), K.eig, 5.5);
          ring(ctx, PG2.X(-1 / 3), PG2.Y(0), 5, K.p);
          ring(ctx, PG2.X(1), PG2.Y(0), 9, K.bad);
          dot(ctx, PG2.X(1), PG2.Y(0), K.eig, 5.5);
          tx(ctx, 'common zero 1', PG2.X(1.42), PG2.Y(-0.8), { size: 13.5, color: K.bad });
          rowsAt(ctx, [
            ['p = (z - 1)^{2}(z + 1),  p(1) = p′(1) = 0', K.p, { font: 'math' }],
            ['remainders -(8/9)(z - 1), then 0', C.GREY_A],
            ['gcd(p, p′) = z - 1 ≠ 1: not diagonalizable', K.bad, { bold: true }]
          ], 794, 394, 24);
        });
      });
    }, { e1: 1, e2: 0, e3: 0, b: 0, g1: 0, g2: 0 });
    const n = F.note(s, 'AB = BA ⇔ (a_{j} − a_{k})B_{j,k} = 0 for all j, k ⇔ B_{j,k} = 0 for all j ≠ k ⇔ B is diagonal.');
    s.step('5D.13 Let A = diag(a<sub>1</sub>, …, a<sub>n</sub>) with a<sub>j</sub> ≠ a<sub>k</sub> for j ≠ k: entry (j, k) of AB − BA is (a<sub>j</sub> − a<sub>k</sub>)B<sub>j,k</sub>.', t => {
      F.say(t, n, 'AB = BA ⇔ (a_{j} − a_{k})B_{j,k} = 0 for all j, k ⇔ B_{j,k} = 0 for all j ≠ k ⇔ B is diagonal.');
    });
    s.step('5D.14(a) Non-invertible counterexample: T(z<sub>1</sub>, z<sub>2</sub>) = (z<sub>2</sub>, 0) on C<sup>2</sup> has T<sup>2</sup> = 0 (diagonal) but minpoly(T) = z<sup>2</sup>, so T is not diagonalizable.', t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 1.0 });
      F.say(t, n, '5D.14(b) When T is invertible over C: T diag ⇒ T^{k} diag in same eigenbasis.');
    });
    s.step('5D.14(b) Converse (T<sup>k</sup> diag & T inv ⇒ T diag): minpoly(T<sup>k</sup>) = Π<sub>j=1</sub><sup>m</sup> (z − μ<sub>j</sub>) with distinct μ<sub>j</sub> ≠ 0.', t => {
      t.to(L, { b: 1 }, { dur: 1.1 });
      F.say(t, n, 'Set Q(z) = Π_{j} (z^{k} − μ_{j}); then Q(T) = 0, and since μ_{j} ≠ 0 are distinct, Q has deg Q distinct zeros.');
    });
    s.step('5D.15 Over C, p = minpoly(T) splits as prod(z − λ<sub>j</sub>) (5.27b): (a) T diag ⇔ distinct λ<sub>j</sub> (5.62) ⇔ (b).', t => {
      t.to(L, { e2: 0, e3: 1, g1: 1 }, { dur: 1.1 });
      F.say(t, n, "(b) ⇔ (c): By Exercise 4.8, p has deg p distinct zeros in C iff p and p′ have no common zero.");
    });
    s.step("5D.15 (c) ⇔ (d): Common zero λ ⇔ (z − λ) divides both p and p′ (4.6) ⇔ gcd(p, p′) ≠ 1, since over C every nonconstant gcd has a zero.", t => {
      t.to(L, { g1: 0, g2: 1 }, { dur: 1.0 });
      F.say(t, n, 'Lets Euclidean division decide diagonalizability without ever approximating a root.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 5D.16-5D.17
  (function () {
    if (!document.getElementById('s-5d16-5d17-subspace-split-lv-basis')) return;
    const s = new Scene('#s-5d16-5d17-subspace-split-lv-basis');
    F.title(s, 'Exercises 5D.16-5D.17: invariant subspaces split along eigenspaces, and a diagonalizable basis of L(V)');
    // 5D.16 in R^3: T = diag(2, 2, 3), U = span((1, 1, 0), (0, 0, 1)); oblique projection
    const O = [166, 250], EX = [-40, 26], EY = [72, 0], EZ = [0, -72];
    const P3 = (x, y, z) => [O[0] + x * EX[0] + y * EY[0], O[1] + x * EX[1] + z * EZ[1]];
    const poly = (ctx, pts, color, o = {}) => {
      ctx.save(); ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]))); ctx.closePath();
      ctx.globalAlpha *= o.fillAlpha ?? 0.12; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.12;
      ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.5; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
    };
    const v3 = (ctx, a, b, color, o = {}) => { const A = P3(...a), B = P3(...b); vec(ctx, A[0], A[1], B[0], B[1], color, Object.assign({ width: 3 }, o)); };
    const s3 = (ctx, a, b, color, o = {}) => { const A = P3(...a), B = P3(...b); seg(ctx, A[0], A[1], B[0], B[1], color, o); };
    // 5D.17 with n = 2
    const PE = plane({ x: 344, y: 172, w: 272, h: 170, xr: [-0.7, 1.7], yr: [-0.35, 1.35] });
    const PT = plane({ x: 658, y: 80, w: 272, h: 184, xr: [-1.3, 1.9], yr: [-0.5, 1.5] });
    const unit = (j, k) => [0, 1].map(r => [0, 1].map(c => (r === j && c === k ? '1' : '0')));
    const mini = (ctx, x, y, cells, col, lab) => {
      matrix(ctx, x, y, cells, { cw: 22, ch: 22, size: 14, color: (r, c) => (cells[r][c] === '0' ? C.GREY_C : col) });
      tx(ctx, lab, x + 22, y + 60, { size: 14, color: col });
    };
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5D.16
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.U });
        tx(ctx, '5D.16 example:  T = diag(2, 2, 3) on R^{3}', 166, 70, { size: 14.5, font: 'sans', color: K.U, bold: true });
        // E(2, T) = the xy-plane
        poly(ctx, [P3(1.15, -1.15, 0), P3(1.15, 1.15, 0), P3(-1.15, 1.15, 0), P3(-1.15, -1.15, 0)], K.eig, { fillAlpha: 0.06, dash: [5, 4], width: 1.4 });
        tx(ctx, 'E(2, T)', P3(-1.15, 1.15, 0)[0] - 4, P3(-1.15, 1.15, 0)[1] - 12, { size: 14, color: K.eig, align: 'right' });
        // U = span((1, 1, 0), (0, 0, 1))
        poly(ctx, [P3(-1.15, -1.15, -0.3), P3(1.15, 1.15, -0.3), P3(1.15, 1.15, 1.45), P3(-1.15, -1.15, 1.45)], K.U, { fillAlpha: 0.16, width: 1.6 });
        tx(ctx, 'U', P3(-1.15, -1.15, 1.45)[0] + 10, P3(-1.15, -1.15, 1.45)[1] + 18, { size: 16, color: K.U, align: 'left' });
        // E(3, T) = the z-axis
        s3(ctx, [0, 0, -0.55], [0, 0, 1.75], K.eig, { width: 2, dash: [6, 5] });
        tx(ctx, 'E(3, T)', P3(0, 0, 1.75)[0] + 8, P3(0, 0, 1.75)[1] + 4, { size: 14, color: K.eig, align: 'left' });
        // U_1 and U_2
        fade(ctx, 0.5 + 0.5 * p.i, () => {
          s3(ctx, [-1.15, -1.15, 0], [1.15, 1.15, 0], K.U, { width: 4.5 });
          s3(ctx, [0, 0, -0.3], [0, 0, 1.45], K.U, { width: 4.5 });
          tx(ctx, 'U_{1}', P3(-1.15, -1.15, 0)[0] - 8, P3(-1.15, -1.15, 0)[1] - 8, { size: 15, color: K.U, align: 'right' });
          tx(ctx, 'U_{2}', P3(0, 0, -0.3)[0] - 8, P3(0, 0, -0.3)[1] + 4, { size: 15, color: K.U, align: 'right' });
        });
        // u = u1 + u2 and Tu = 2u1 + 3u2
        const u1 = [0.6, 0.6, 0], u2 = [0, 0, 0.45], u = [0.6, 0.6, 0.45];
        const Tu1 = [1.2, 1.2, 0], Tu2 = [0, 0, 1.35], Tu = [1.2, 1.2, 1.35];
        s3(ctx, u1, u, C.GREY_C, { width: 1, dash: [3, 3] }); s3(ctx, u2, u, C.GREY_C, { width: 1, dash: [3, 3] });
        s3(ctx, Tu1, Tu, C.GREY_C, { width: 1, dash: [3, 3] }); s3(ctx, Tu2, Tu, C.GREY_C, { width: 1, dash: [3, 3] });
        v3(ctx, [0, 0, 0], Tu1, K.w, { width: 2.4 }); v3(ctx, [0, 0, 0], Tu2, K.w, { width: 2.4 });
        v3(ctx, [0, 0, 0], u1, K.v); v3(ctx, [0, 0, 0], u2, K.v);
        v3(ctx, [0, 0, 0], Tu, K.w); v3(ctx, [0, 0, 0], u, K.v);
        tx(ctx, 'u', P3(...u)[0] + 8, P3(...u)[1] + 2, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'Tu', P3(...Tu)[0] + 8, P3(...Tu)[1] - 2, { size: 15, color: K.w, align: 'left' });
        tx(ctx, '2u_{1}', P3(...Tu1)[0] + 6, P3(...Tu1)[1] + 14, { size: 14, color: K.w, align: 'left' });
        tx(ctx, '3u_{2}', P3(...Tu2)[0] - 8, P3(...Tu2)[1], { size: 14, color: K.w, align: 'right' });
        rowsAt(ctx, [
          ['U = span((1, 1, 0), (0, 0, 1)) is T-invariant', K.U],
          ['u = u_{1} + u_{2},  Tu = 2u_{1} + 3u_{2} ∈ U', K.w, { font: 'math' }],
          null,
          ['U_{1} = U ∩ E(2, T) = span((1, 1, 0))', K.U, { font: 'math' }],
          ['U_{2} = U ∩ E(3, T) = span((0, 0, 1))', K.U, { font: 'math' }]
        ], 166, 322, 24);
        fade(ctx, p.i, () => tx(ctx, 'eigenvectors of T|_{U} lie in some U_{k}', 166, 370, { size: 13.5, font: 'sans', color: K.eig }));
        tx(ctx, 'U = U_{1} ⊕ U_{2}', 166, 448, { size: 15, font: 'sans', color: K.U, bold: true });
      });
      // ---- middle: 5D.17 matrix units
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.v });
        tx(ctx, '5D.17 with n = 2:  matrix units E_{j,k}', 480, 70, { size: 14.5, font: 'sans', color: K.v, bold: true });
        [[0, 0], [0, 1], [1, 0], [1, 1]].forEach((jk, i) => {
          const col = jk[0] === 0 && jk[1] === 1 ? K.bad : K.T;
          mini(ctx, 352 + i * 70, 92, unit(jk[0], jk[1]), col, 'E_{' + (jk[0] + 1) + ',' + (jk[1] + 1) + '}');
        });
        PE.draw(ctx);
        line(ctx, PE, 1, 0, K.eig, { width: 2.2 });
        tx(ctx, 'E(0, E_{1,2})', PE.X(1.68), PE.Y(0) + 18, { size: 13.5, color: K.eig, align: 'right' });
        pv(ctx, PE, [0, 0], [0, 1], K.v);
        tx(ctx, 'v_{2}', PE.X(0) - 10, PE.Y(1), { size: 15, color: K.v, align: 'right' });
        pv(ctx, PE, [0, 0], [1, 0], K.v);
        tx(ctx, 'v_{1}', PE.X(1) + 6, PE.Y(0) - 14, { size: 15, color: K.v, align: 'left' });
        bow(ctx, PE.X(0) + 8, PE.Y(1) + 2, PE.X(1) - 2, PE.Y(0) - 9, K.T, { bend: -24, width: 1.8, head: 7 });
        tx(ctx, 'E_{1,2}', PE.X(0.78), PE.Y(0.78), { size: 14, color: K.T, align: 'left' });
        bow(ctx, PE.X(1) - 6, PE.Y(0) + 8, PE.X(0) + 8, PE.Y(0) + 8, K.bad, { bend: -20, width: 1.8, head: 7 });
        dot(ctx, PE.X(0), PE.Y(0), K.bad, 5);
        rowsAt(ctx, [
          ['E_{j,k}v_{k} = v_{j},  E_{j,k}v_{i} = 0 for i ≠ k', C.GREY_A, { font: 'math' }],
          ['E_{1,2}v_{2} = v_{1},  E_{1,2}v_{1} = 0', K.T, { font: 'math' }],
          ['E_{1,2}^{2} = 0 and E_{1,2} ≠ 0', K.bad, { font: 'math' }],
          ['only one eigenline: not diagonalizable', K.bad]
        ], 480, 362, 22);
        tx(ctx, 'n^{2} units span L(V), not all diagonalizable', 480, 452, { size: 14, font: 'sans', color: K.v, bold: true });
      });
      // ---- right: 5D.17 idempotents T_{j,k} and the new basis
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.s });
        tx(ctx, '5D.17:  T_{1,2} = E_{1,2} + E_{2,2}', 794, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
        PT.draw(ctx);
        line(ctx, PT, 1, 0, K.eig, { width: 2.2 });
        line(ctx, PT, 1, 1, K.eig, { width: 2.2 });
        tx(ctx, 'λ = 0', PT.X(-1.25), PT.Y(0) + 16, { size: 14, color: K.eig, align: 'left' });
        tx(ctx, 'λ = 1', PT.X(1.42) + 8, PT.Y(1.42), { size: 14, color: K.eig, align: 'left' });
        pv(ctx, PT, [0, 0], [0, 1], K.v);
        tx(ctx, 'v_{2}', PT.X(0) - 10, PT.Y(1), { size: 15, color: K.v, align: 'right' });
        pv(ctx, PT, [0, 0], [1, 0], K.v);
        tx(ctx, 'v_{1}', PT.X(1), PT.Y(0) + 16, { size: 15, color: K.v });
        pv(ctx, PT, [0, 0], [1, 1], K.w);
        tx(ctx, 'Tv_{2} = v_{1} + v_{2}', PT.X(1) + 10, PT.Y(1) + 14, { size: 14, color: K.w, align: 'left' });
        seg(ctx, PT.X(0), PT.Y(1), PT.X(1), PT.Y(1), K.T, { width: 1.6, dash: [4, 4] });
        seg(ctx, PT.X(1), PT.Y(0), PT.X(1), PT.Y(1), C.GREY_C, { width: 1, dash: [3, 3] });
        // T fixes v1 + v2: a small loop at its tip
        ctx.save(); ctx.strokeStyle = K.T; ctx.lineWidth = 1.6; ctx.beginPath();
        ctx.arc(PT.X(1) + 9, PT.Y(1) - 9, 7, 0.2, 2 * Math.PI - 0.6); ctx.stroke(); ctx.restore();
        fade(ctx, 0.55 + 0.45 * (1 - p.c), () => rowsAt(ctx, [
          ['Tv_{1} = 0,  T(v_{1} + v_{2}) = v_{1} + v_{2}', C.GREY_A, { font: 'math' }],
          ['T^{2}v_{2} = Tv_{1} + Tv_{2} = v_{1} + v_{2} = Tv_{2}', C.GREY_A, { font: 'math' }],
          ['T^{2} = T, minpoly z(z - 1): diagonalizable', K.eig]
        ], 794, 282, 22));
        fade(ctx, 0.3 + 0.7 * p.c, () => {
          mini(ctx, 664, 340, [['1', '0'], ['0', '0']], K.T, 'E_{1,1}');
          mini(ctx, 734, 340, [['0', '0'], ['0', '1']], K.T, 'E_{2,2}');
          mini(ctx, 804, 340, [['0', '1'], ['0', '1']], K.s, 'T_{1,2}');
          mini(ctx, 874, 340, [['1', '0'], ['1', '0']], K.s, 'T_{2,1}');
          rowsAt(ctx, [
            ['n + n(n - 1) = 4 = n^{2} = dim L(V)', K.s, { font: 'math' }],
            ['E_{1,2} = T_{1,2} - E_{2,2}:  a basis of L(V)', K.s, { bold: true }]
          ], 794, 428, 22);
        });
      });
    }, { e1: 1, e2: 0, e3: 0, i: 0, c: 0 });
    const n = F.note(s, '5D.16 (⇒): Suppose U ≤ V is T-invariant; by Corollary 5.65, T|_{U} is diagonalizable.');
    s.step('5D.16 (⇐): If U = U<sub>1</sub> ⊕ ⋯ ⊕ U<sub>m</sub> with U<sub>k</sub> ≤ E(λ<sub>k</sub>, T), then T(sum u<sub>k</sub>) = sum λ<sub>k</sub> u<sub>k</sub> lies in U.', t => {
      F.say(t, n, '5D.16 (⇒): Suppose U ≤ V is T-invariant; by Corollary 5.65, T|_{U} is diagonalizable.');
    });
    s.step('5D.16 By 5.55(b), U is spanned by eigenvectors of T|<sub>U</sub>; each such eigenvector lies in U ∩ E(λ<sub>k</sub>, T) for some k.', t => {
      t.to(L, { i: 1 }, { dur: 1.0 });
      F.say(t, n, 'Set U_{k} = U ∩ E(λ_{k}, T): then U = U_{1} + ⋯ + U_{m}, which is a direct sum by 5.54.');
    });
    s.step('5D.17 Fix basis v<sub>1</sub>, …, v<sub>n</sub> of V (dim V = n ≥ 1) and standard matrix-unit operators E<sub>j,k</sub>, with E<sub>j,k</sub>v<sub>k</sub> = v<sub>j</sub> and E<sub>j,k</sub>v<sub>i</sub> = 0 for i ≠ k.', t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 1.0 });
      F.say(t, n, 'Note E_{j,k} for j ≠ k is nilpotent (E_{j,k}^{2} = 0) and nonzero, so it is not diagonalizable.');
    });
    s.step('5D.17 Define T<sub>j,k</sub> = E<sub>j,k</sub> + E<sub>k,k</sub> for j ≠ k: check T<sub>j,k</sub>(v<sub>k</sub>) = v<sub>j</sub> + v<sub>k</sub> and T<sub>j,k</sub>(v<sub>i</sub>) = 0 for i ≠ k.', t => {
      t.to(L, { e2: 0, e3: 1 }, { dur: 1.0 });
      F.say(t, n, 'Then T_{j,k}^{2}(v_{k}) = T_{j,k}(v_{j} + v_{k}) = 0 + (v_{j} + v_{k}) = T_{j,k}(v_{k}), so T_{j,k}^{2} = T_{j,k}.');
    });
    s.step('5D.17 Count & span: {E<sub>k,k</sub>} union {T<sub>j,k</sub> : j ≠ k} has n + n(n-1) = n<sup>2</sup> = dim L(V) operators.', t => {
      t.to(L, { c: 1 }, { dur: 1.0 });
      F.say(t, n, 'Since E_{j,k} = T_{j,k} − E_{k,k}, their span contains all n^{2} basis units, so they form a basis of L(V).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 5D.18-5D.20
  (function () {
    if (!document.getElementById('s-5d18-5d20-quotient-counterex-dual')) return;
    const s = new Scene('#s-5d18-5d20-quotient-counterex-dual');
    F.title(s, "Exercises 5D.18-5D.20: T/U and T′ stay diagonalizable, but T|_{U} and T/U cannot lift it to T");
    const P1 = plane({ x: 30, y: 84, w: 272, h: 196, xr: [-0.9, 3.0], yr: [-0.5, 3.6] });
    const P2 = plane({ x: 344, y: 84, w: 272, h: 196, xr: [-1.3, 1.7], yr: [-0.5, 1.7] });
    const P3 = plane({ x: 664, y: 162, w: 260, h: 136, xr: [-0.6, 4.2], yr: [-0.3, 3.4], equal: false });
    const D = [['2', '0'], ['0', '3']];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5D.18 with T = diag(2, 3), U = span(e1)
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.w });
        tx(ctx, '5D.18:  T = diag(2, 3),  U = span(e_{1})', 166, 70, { size: 14.5, font: 'sans', color: K.w, bold: true });
        P1.draw(ctx);
        line(ctx, P1, 0, 1, K.eig, { width: 2 });
        tx(ctx, 'E(3, T)', P1.X(0) + 8, P1.Y(2.2), { size: 14, color: K.eig, align: 'left' });
        clipP(ctx, P1, () => {
          seg(ctx, P1.X(-1), P1.Y(1), P1.X(3.2), P1.Y(1), K.w, { width: 1.8, dash: [7, 5] });
          seg(ctx, P1.X(-1), P1.Y(3), P1.X(3.2), P1.Y(3), K.w, { width: 1.8, dash: [7, 5] });
          seg(ctx, P1.X(-1), P1.Y(0), P1.X(3.2), P1.Y(0), K.U, { width: 4.5 });
        });
        tx(ctx, 'U = E(2, T)', P1.X(2.95), P1.Y(0) + 16, { size: 14, color: K.U, align: 'right' });
        tx(ctx, 'v + U', P1.X(2.95), P1.Y(1) - 12, { size: 14, color: K.w, align: 'right' });
        tx(ctx, 'Tv + U', P1.X(2.95), P1.Y(3) + 16, { size: 14, color: K.w, align: 'right' });
        pv(ctx, P1, [0, 0], [0, 3], K.w, { width: 2.4 });
        pv(ctx, P1, [0, 0], [0, 1], K.v);
        tx(ctx, '3e_{2}', P1.X(0) - 8, P1.Y(2.6), { size: 14, color: K.w, align: 'right' });
        tx(ctx, 'e_{2}', P1.X(0) - 8, P1.Y(0.6), { size: 14, color: K.v, align: 'right' });
        pv(ctx, P1, [0, 0], [2, 3], K.w);
        pv(ctx, P1, [0, 0], [1, 1], K.v);
        tx(ctx, 'v = (1, 1)', P1.X(1) + 8, P1.Y(1) + 15, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'Tv = (2, 3)', P1.X(2) - 10, P1.Y(3) - 12, { size: 14, color: K.w, align: 'right' });
        rowsAt(ctx, [
          ['(T/U)(v + U) = Tv + U:  line y = 1 to line y = 3', K.w],
          ['T/U = 3I on the 1D space F^{2}/U', K.w],
          ['minpoly(T) = (z - 2)(z - 3)', K.p, { font: 'math' }],
          ['minpoly(T/U) = z - 3 divides it', K.p, { font: 'math' }]
        ], 166, 312, 26);
        tx(ctx, 'distinct linear factors pass down to T/U', 166, 446, { size: 14, font: 'sans', color: K.w, bold: true });
      });
      // ---- middle: 5D.19 counterexample
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.bad });
        tx(ctx, '5D.19:  T(x, y) = (y, 0),  U = span(e_{1})', 480, 70, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        P2.draw(ctx);
        clipP(ctx, P2, () => seg(ctx, P2.X(-2), P2.Y(0), P2.X(2), P2.Y(0), K.U, { width: 4.5 }));
        tx(ctx, 'U', P2.X(1.62), P2.Y(0) - 14, { size: 15, color: K.U, align: 'right' });
        pv(ctx, P2, [0, 0], [1, 0], K.v);
        tx(ctx, 'e_{1}', P2.X(1), P2.Y(0) + 17, { size: 15, color: K.v });
        bow(ctx, P2.X(1) - 6, P2.Y(0) + 8, P2.X(0) + 8, P2.Y(0) + 8, K.bad, { bend: -20, width: 1.8, head: 7 });
        dot(ctx, P2.X(0), P2.Y(0), K.bad, 5);
        tx(ctx, 'Te_{1} = 0', P2.X(0.5), P2.Y(0) + 42, { size: 14, color: K.bad });
        fade(ctx, 0.3 + 0.7 * p.q, () => {
          clipP(ctx, P2, () => seg(ctx, P2.X(-2), P2.Y(1), P2.X(2), P2.Y(1), K.w, { width: 1.8, dash: [7, 5] }));
          tx(ctx, 'e_{2} + U', P2.X(1.62), P2.Y(1) - 12, { size: 14, color: K.w, align: 'right' });
          pv(ctx, P2, [0, 0], [0, 1], K.v);
          tx(ctx, 'e_{2}', P2.X(0) - 8, P2.Y(0.78), { size: 15, color: K.v, align: 'right' });
          bow(ctx, P2.X(-0.9), P2.Y(1) + 6, P2.X(-0.9), P2.Y(0) - 6, K.T, { bend: 18, width: 1.8, head: 7 });
          tx(ctx, 'T/U', P2.X(-0.9) + 22, P2.Y(0.5), { size: 14, color: K.T, align: 'left' });
          bow(ctx, P2.X(0) + 8, P2.Y(1) + 2, P2.X(1) - 2, P2.Y(0) - 9, K.T, { bend: -22, width: 1.8, head: 7 });
          tx(ctx, 'Te_{2} = e_{1}', P2.X(0.78) + 6, P2.Y(0.78), { size: 14, color: K.T, align: 'left' });
        });
        rowsAt(ctx, [
          ['Te_{1} = 0 ∈ U:  T|_{U} = 0, diagonalizable', K.U, { font: 'math' }],
          ['(T/U)(ye_{2} + U) = ye_{1} + U = 0 + U', p.q > 0.5 ? K.w : C.GREY_C, { font: 'math' }],
          ['T/U = 0, diagonalizable', p.q > 0.5 ? K.w : C.GREY_C],
          ['Te_{2} = e_{1} ≠ 0,  T^{2} = 0:  minpoly(T) = z^{2}', p.q > 0.5 ? K.bad : C.GREY_C, { font: 'math' }]
        ], 480, 312, 26);
        tx(ctx, 'both pieces pass, T itself fails', 480, 446, { size: 14.5, font: 'sans', color: K.bad, bold: true });
      });
      // ---- right: 5D.20 dual T'
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.f });
        tx(ctx, "5D.20:  the dual map T′ on V′", 794, 70, { size: 14.5, font: 'sans', color: K.f, bold: true });
        tx(ctx, 'M(T, e) =', 706, 118, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 712, 94, D, { cw: 26, ch: 24, size: 14.5, color: (r, c) => (r === c ? K.eig : C.GREY_C) });
        tx(ctx, 'M(T′, φ) = D^{t} =', 868, 118, { size: 14.5, color: K.f, align: 'right' });
        matrix(ctx, 872, 94, D, { cw: 26, ch: 24, size: 14.5, color: (r, c) => (r === c ? K.eig : C.GREY_C) });
        fade(ctx, 0.35 + 0.65 * p.d, () => {
          P3.draw(ctx);
          clipP(ctx, P3, () => [1, 2, 3].forEach(c => seg(ctx, P3.X(-1), P3.Y(c), P3.X(4.3), P3.Y(c), K.f, { width: 1.5, dash: [6, 5] })));
          [1, 2, 3].forEach(c => tx(ctx, 'φ_{2} = ' + c, P3.X(4.15), P3.Y(c) - 9, { size: 13, color: K.f, align: 'right' }));
          pv(ctx, P3, [0, 0], [1, 1], K.v);
          pv(ctx, P3, [0, 0], [2, 3], K.w);
          tx(ctx, 'v', P3.X(1) + 8, P3.Y(1) + 8, { size: 15, color: K.v, align: 'left' });
          tx(ctx, 'Tv', P3.X(2) - 8, P3.Y(3) + 2, { size: 15, color: K.w, align: 'right' });
          rowsAt(ctx, [
            ['(T′φ_{2})(v) = φ_{2}(Tv) = 3 = 3φ_{2}(v)', K.f, { font: 'math' }],
            ['T′φ_{1} = 2φ_{1},  T′φ_{2} = 3φ_{2}', K.eig, { font: 'math' }]
          ], 794, 318, 22);
        });
        rowsAt(ctx, [
          ['minpoly(T′) = minpoly(T) = (z - 2)(z - 3)', K.p, { font: 'math' }]
        ], 794, 382, 22);
        tx(ctx, 'the dual basis of an eigenbasis', 794, 424, { size: 14, font: 'sans', color: K.f, bold: true });
        tx(ctx, 'is an eigenbasis of T′', 794, 446, { size: 14, font: 'sans', color: K.f, bold: true });
      });
    }, { e1: 1, e2: 0, e3: 0, q: 0, d: 0 });
    const n = F.note(s, 'By Ex 5B.25(a), minpoly(T/U) divides minpoly(T) → minpoly(T/U) also has distinct linear factors.');
    s.step('5D.18 T diagonalizable ⇒ minpoly(T) = (z − λ<sub>1</sub>)…(z − λ<sub>m</sub>) with distinct λ<sub>k</sub> (5.62).', t => {
      F.say(t, n, 'By Ex 5B.25(a), minpoly(T/U) divides minpoly(T) → minpoly(T/U) also has distinct linear factors.');
    });
    s.step('5D.19 Verdict: false (contrast Ex 5C.13, where upper-triangularity did lift): let V = F<sup>2</sup>, T(x, y) = (y, 0) and U = span(e<sub>1</sub>).', t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 1.0 });
      F.say(t, n, 'Check U: Te_{1} = 0 in U (T-invariant), and T|_{U} = 0 on 1D U is diagonalizable.');
    });
    s.step('5D.19 Check quotient T/U on 1D F<sup>2</sup>/U: (T/U)(y e<sub>2</sub> + U) = y e<sub>1</sub> + U = 0 + U, so T/U = 0 is diagonalizable.', t => {
      t.to(L, { q: 1 }, { dur: 1.0 });
      F.say(t, n, 'Yet on F^{2}, T ≠ 0 and T^{2} = 0, so minpoly(T) = z^{2} has a repeated factor: T is not diagonalizable.');
    });
    s.step("5D.20 By Exercise 5B.28, minpoly(T′) equals minpoly(T) for every T ∈ L(V) on finite-dimensional V.", t => {
      t.to(L, { e2: 0, e3: 1 }, { dur: 1.0 });
      F.say(t, n, "Apply Theorem 5.62 to both T and T′: T diag ⇔ minpoly(T) has distinct linear factors ⇔ T′ diag.");
    });
    s.step("5D.20 Constructive check: if M(T, v) = D is diagonal, then in the dual basis φ of V′, M(T′, φ) = D<sup>t</sup> = D is diagonal.", t => {
      t.to(L, { d: 1 }, { dur: 1.0 });
      F.say(t, n, "Dual basis of an eigenbasis of T is automatically an eigenbasis of T′.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 5D.21
  (function () {
    if (!document.getElementById('s-5d21-fibonacci-golden-ratio-proof')) return;
    const s = new Scene('#s-5d21-fibonacci-golden-ratio-proof');
    F.title(s, 'Exercise 5D.21: the front-cover Fibonacci formula by diagonalizing T(x, y) = (y, x + y)');
    const r5 = Math.sqrt(5), phi = (1 + r5) / 2, psi = (1 - r5) / 2;
    const Fib = [0, 1]; for (let i = 0; i < 12; i++) Fib.push(Fib[Fib.length - 1] + Fib[Fib.length - 2]);
    const PF = plane({ x: 26, y: 82, w: 280, h: 250, xr: [-1.6, 5.8], yr: [-1.2, 8.6] });
    const PE = plane({ x: 340, y: 82, w: 280, h: 220, xr: [-1.1, 1.9], yr: [-0.9, 2.8] });
    const PR = plane({ x: 676, y: 96, w: 250, h: 170, xr: [-0.6, 8.6], yr: [0, 0.62], equal: false, grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: (a) the orbit T^n(0, 1) and (b) the eigenlines
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.v });
        tx(ctx, '(a)-(b):  T^{n}(0, 1) = (F_{n}, F_{n+1})', 166, 70, { size: 14.5, font: 'sans', color: K.v, bold: true });
        PF.draw(ctx);
        fade(ctx, 0.15 + 0.85 * p.l, () => {
          line(ctx, PF, 1, phi, K.eig, { width: 2 });
          line(ctx, PF, 1, psi, K.eig, { width: 2 });
          tx(ctx, 'y = φx', PF.X(4.6), PF.Y(8.3), { size: 14, color: K.eig, align: 'right' });
          tx(ctx, 'y = ψx', PF.X(1.75), PF.Y(-0.8), { size: 14, color: K.eig, align: 'left' });
        });
        for (let k = 0; k < 5; k++) {
          bow(ctx, PF.X(Fib[k]) + 3, PF.Y(Fib[k + 1]) - 3, PF.X(Fib[k + 1]) - 3, PF.Y(Fib[k + 2]) + 3, K.T, { bend: 10, width: 1.6, head: 6 });
        }
        for (let k = 0; k <= 5; k++) dot(ctx, PF.X(Fib[k]), PF.Y(Fib[k + 1]), K.v, 5);
        const lab = ['(0, 1)', '(1, 1)', '(1, 2)', '(2, 3)', '(3, 5)', '(5, 8)'];
        const off = [[0, -14, 'center'], [9, 12, 'left'], [9, 2, 'left'], [9, 4, 'left'], [9, 4, 'left'], [-9, 2, 'right']];
        lab.forEach((l, k) => tx(ctx, l, PF.X(Fib[k]) + off[k][0], PF.Y(Fib[k + 1]) + off[k][1], { size: 13, color: K.v, align: off[k][2] }));
        rowsAt(ctx, [
          ['T(F_{n}, F_{n+1}) = (F_{n+1}, F_{n} + F_{n+1})', K.T, { font: 'math' }],
          ['Tv = λv:  y = λx,  x + y = λy', C.GREY_A, { font: 'math' }],
          ['λ^{2} - λ - 1 = 0', K.p, { font: 'math' }],
          ['φ = (1 + √5)/2 ≈ 1.618,  ψ = (1 - √5)/2 ≈ -0.618', K.eig, { font: 'math' }]
        ], 166, 352, 24);
        tx(ctx, 'the points hug the line y = φx', 166, 452, { size: 14, font: 'sans', color: K.v, bold: true });
      });
      // ---- middle: (c) eigenvectors stay on their lines, (d) expand (0, 1)
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.T });
        tx(ctx, '(c)-(d):  eigenbasis v_{1}, v_{2}', 480, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
        PE.draw(ctx);
        line(ctx, PE, 1, phi, K.eig, { width: 2 });
        line(ctx, PE, 1, psi, K.eig, { width: 2 });
        const o = [0, 0], v1 = [1, phi], v2 = [1, psi], Tv1 = [phi, phi * phi], Tv2 = [psi, psi * psi];
        fade(ctx, 1 - 0.8 * p.dd, () => {
          pv(ctx, PE, o, Tv1, K.w, { width: 2.6 });
          pv(ctx, PE, o, v1, K.v);
          pv(ctx, PE, o, Tv2, K.w, { width: 2.6 });
          pv(ctx, PE, o, v2, K.v);
          tx(ctx, 'v_{1} = (1, φ)', PE.X(1) + 8, PE.Y(phi) + 10, { size: 14, color: K.v, align: 'left' });
          tx(ctx, 'Tv_{1} = φv_{1}', PE.X(phi) - 10, PE.Y(phi * phi) + 2, { size: 14, color: K.w, align: 'right' });
          tx(ctx, 'v_{2} = (1, ψ)', PE.X(1) + 8, PE.Y(psi) + 6, { size: 14, color: K.v, align: 'left' });
          tx(ctx, 'Tv_{2} = ψv_{2}', PE.X(psi) - 4, PE.Y(psi * psi) + 18, { size: 14, color: K.w, align: 'right' });
        });
        fade(ctx, p.dd, () => {
          const a = [1 / r5, phi / r5], b = [-1 / r5, -psi / r5];
          seg(ctx, PE.X(a[0]), PE.Y(a[1]), PE.X(0), PE.Y(1), C.GREY_B, { width: 1.2, dash: [4, 4] });
          seg(ctx, PE.X(b[0]), PE.Y(b[1]), PE.X(0), PE.Y(1), C.GREY_B, { width: 1.2, dash: [4, 4] });
          pv(ctx, PE, o, a, K.eig, { width: 2.8 });
          pv(ctx, PE, o, b, K.eig, { width: 2.8 });
          pv(ctx, PE, o, [0, 1], K.hi, { width: 3 });
          tx(ctx, '(0, 1)', PE.X(0) + 6, PE.Y(1) - 12, { size: 14, color: K.hi, align: 'left' });
          tx(ctx, 'v_{1}/√5', PE.X(a[0]) + 8, PE.Y(a[1]) + 4, { size: 14, color: K.eig, align: 'left' });
          tx(ctx, '-v_{2}/√5', PE.X(b[0]) - 2, PE.Y(b[1]) + 16, { size: 14, color: K.eig, align: 'right' });
        });
        rowsAt(ctx, [
          ['each v_{k} stays on its own line under T', K.eig],
          ['c_{1} + c_{2} = 0,  c_{1}(φ - ψ) = c_{1}√5 = 1', C.GREY_A, { font: 'math' }],
          ['(0, 1) = (v_{1} - v_{2})/√5', K.hi, { font: 'math' }],
          ['T^{n}(0, 1) = (φ^{n}v_{1} - ψ^{n}v_{2})/√5', K.w, { font: 'math' }]
        ], 480, 324, 26);
        tx(ctx, 'slot 1:  F_{n} = (φ^{n} - ψ^{n})/√5', 480, 448, { size: 15, color: K.T, font: 'math' });
      });
      // ---- right: (e) the error |psi|^n / sqrt(5) < 1/2
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.s });
        tx(ctx, '(e):  F_{n} is the integer closest to φ^{n}/√5', 794, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
        PR.draw(ctx);
        seg(ctx, PR.x, PR.Y(0), PR.x + PR.w, PR.Y(0), C.GREY_C, { width: 1.4 });
        seg(ctx, PR.x, PR.y, PR.x, PR.Y(0), C.GREY_C, { width: 1.4 });
        seg(ctx, PR.x, PR.Y(0.5), PR.x + PR.w, PR.Y(0.5), K.hi, { width: 1.6, dash: [6, 4] });
        tx(ctx, '1/2', PR.x - 6, PR.Y(0.5), { size: 13, color: K.hi, align: 'right' });
        tx(ctx, '0', PR.x - 6, PR.Y(0), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
        for (let k = 0; k <= 8; k++) {
          const e = Math.pow(Math.abs(psi), k) / r5, bx = PR.X(k);
          ctx.save(); ctx.globalAlpha *= 0.75; ctx.fillStyle = K.s; ctx.fillRect(bx - 9, PR.Y(e), 18, PR.Y(0) - PR.Y(e)); ctx.restore();
          tx(ctx, String(k), bx, PR.Y(0) + 13, { size: 13, font: 'sans', color: C.GREY_B });
        }
        tx(ctx, 'n', PR.x + PR.w + 4, PR.Y(0) + 13, { size: 14, color: C.GREY_B, align: 'left' });
        tx(ctx, '|F_{n} - φ^{n}/√5| = |ψ|^{n}/√5', PR.X(5.2), PR.Y(0.36), { size: 14, color: K.s });
        rowsAt(ctx, [
          ['n = 5:  φ^{5}/√5 ≈ 4.960,  F_{5} = 5', C.GREY_A, { font: 'math' }],
          ['n = 6:  φ^{6}/√5 ≈ 8.025,  F_{6} = 8', C.GREY_A, { font: 'math' }],
          ['n = 8:  φ^{8}/√5 ≈ 21.009,  F_{8} = 21', C.GREY_A, { font: 'math' }],
          ['|ψ| = (√5 - 1)/2 ≈ 0.618 < 1', K.eig, { font: 'math' }],
          ['|ψ|^{n}/√5 ≤ 1/√5 ≈ 0.447 < 1/2', K.s, { font: 'math' }]
        ], 794, 300, 26);
        tx(ctx, 'round(φ^{n}/√5) = F_{n}', 794, 446, { size: 15, color: K.s, font: 'math' });
      });
    }, { e1: 1, e2: 0, e3: 0, l: 0, dd: 0 });
    const n = F.note(s, 'Turns linear recurrence F_{n} = F_{n−2} + F_{n−1} into matrix power T^{n}.');
    s.step('5D.21(a) Induction on n ≥ 0: T<sup>0</sup>(0,1) = (0,1) = (F<sub>0</sub>, F<sub>1</sub>); T<sup>n+1</sup>(0,1) = T(F<sub>n</sub>, F<sub>n+1</sub>) = (F<sub>n+1</sub>, F<sub>n</sub> + F<sub>n+1</sub>) = (F<sub>n+1</sub>, F<sub>n+2</sub>).', t => {
      F.say(t, n, 'Turns linear recurrence F_{n} = F_{n−2} + F_{n−1} into matrix power T^{n}.');
    });
    s.step('5D.21(b) Solve T(x, y) = λ(x, y): y = λ x and x + y = λ y ⇒ (λ<sup>2</sup> − λ − 1)x = 0 with x ≠ 0.', t => {
      t.to(L, { l: 1 }, { dur: 1.0 });
      F.say(t, n, 'Quadratic formula gives two distinct real eigenvalues φ = (1 + √(5))/2 and ψ = (1 − √(5))/2.');
    });
    s.step('5D.21(c) Setting x = 1 gives y = λ → eigenvectors v<sub>1</sub> = (1, φ) and v<sub>2</sub> = (1, ψ)', t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 1.0 });
      F.say(t, n, 'By Theorem 5.11 and Theorem 2.38 (dim R^{2} = 2), v_{1}, v_{2} is a basis of R^{2}.');
    });
    s.step('5D.21(d) Expand (0, 1) = c<sub>1</sub>(1, φ) + c<sub>2</sub>(1, ψ): c<sub>1</sub> + c<sub>2</sub> = 0 and c<sub>1</sub>(φ − ψ) = 1, so c<sub>1</sub> = −c<sub>2</sub> = 1/√(5).', t => {
      t.to(L, { dd: 1 }, { dur: 1.0 });
      F.say(t, n, 'Apply T^{n}: T^{n}(0, 1) = (φ^{n} v_{1} − ψ^{n} v_{2})/√(5) → slot 1 gives F_{n} = (φ^{n} − ψ^{n})/√(5).');
    });
    s.step('5D.21(e) Since 2 &lt; √(5) &lt; 3, |ψ| = (√(5) − 1)/2 &lt; 1 ⇒ |ψ|<sup>n</sup> ≤ 1 for all n ≥ 0.', t => {
      t.to(L, { e2: 0, e3: 1 }, { dur: 1.0 });
      F.say(t, n, 'Thus |F_{n} − φ^{n}/√(5)| = |ψ|^{n}/√(5) < 1/2 → F_{n} is the integer closest to φ^{n}/√(5).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 5D.22-5D.23
  (function () {
    if (!document.getElementById('s-5d22-5d23-diagonal-dominance-col-disks')) return;
    const s = new Scene('#s-5d22-5d23-diagonal-dominance-col-disks');
    F.title(s, 'Exercises 5D.22-5D.23: strict diagonal dominance keeps 0 out of every disk; column disks come from T′');
    // A = [[5, -2, 1], [-1, -4, 0], [1, 1, 3]]: row radii 3, 1, 2; column radii 2, 3, 1;
    // eigenvalues -4.2351, 2.6759, 5.5591 (all real).
    const A = [['5', '-2', '1'], ['-1', '-4', '0'], ['1', '1', '3']];
    const At = [['5', '-1', '1'], ['-2', '-4', '1'], ['1', '0', '3']];
    const cen = [5, -4, 3], Rr = [3, 1, 2], Rc = [2, 3, 1], eig = [-4.2351, 2.6759, 5.5591];
    const PG = plane({ x: 30, y: 80, w: 562, h: 236, xr: [-8.2, 9.2], yr: [-3.6, 3.6], ticks: { x: [-8, -6, -4, -2, 2, 4, 6, 8] } });
    const disk = (ctx, c, r, color, o = {}) => {
      ctx.save(); ctx.beginPath(); ctx.arc(PG.X(c), PG.Y(0), r * PG.k, 0, 2 * Math.PI);
      if (o.fill) { ctx.globalAlpha *= o.fill; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha /= o.fill; }
      ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
    };
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the complex plane with the row disks (and, later, the column disks)
      panel(ctx, 16, 50, 590, 422, { color: K.T });
      tx(ctx, 'Row Gershgorin disks of A in C', 311, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
      PG.draw(ctx);
      tx(ctx, 'Re', PG.x + PG.w - 4, PG.Y(0) - 12, { size: 13, font: 'sans', color: C.GREY_B, align: 'right' });
      fade(ctx, 1 - 0.55 * p.c, () => cen.forEach((c, j) => disk(ctx, c, Rr[j], K.T, { fill: 0.13, width: 2.2 })));
      fade(ctx, p.c, () => cen.forEach((c, j) => disk(ctx, c, Rc[j], K.f, { fill: 0.1, width: 2.2, dash: [7, 5] })));
      cen.forEach((c, j) => {
        dot(ctx, PG.X(c), PG.Y(0), K.T, 3.5);
        const lp = j === 2 ? [PG.X(1.45), PG.Y(-1.65), 'right'] : [PG.X(c), PG.Y(Rr[j]) - 10, 'center'];
        tx(ctx, 'A_{' + (j + 1) + ',' + (j + 1) + '} = ' + c, lp[0], lp[1], { size: 13.5, color: K.T, align: lp[2] });
      });
      eig.forEach(l => dot(ctx, PG.X(l), PG.Y(0), K.eig, 6));
      tx(ctx, 'eigenvalues', PG.X(-4.235), PG.Y(-1.6), { size: 13.5, font: 'sans', color: K.eig });
      // 0 under suspicion
      ring(ctx, PG.X(0), PG.Y(0), 8, K.bad);
      tx(ctx, '0', PG.X(0) - 12, PG.Y(0) - 14, { size: 14, color: K.bad, align: 'right' });
      fade(ctx, p.dz, () => {
        const yy = [-0.45, -0.45, 0.45];
        cen.forEach((c, j) => {
          seg(ctx, PG.X(0), PG.Y(yy[j]), PG.X(c), PG.Y(yy[j]), K.hi, { width: 1.8, dash: [5, 4] });
          tx(ctx, String(Math.abs(c)), PG.X(c / 2), PG.Y(yy[j]) + (yy[j] > 0 ? -11 : 12), { size: 14, color: K.hi });
        });
      });
      fade(ctx, p.x, () => cross(ctx, PG.X(0), PG.Y(0), 11, K.bad));
      // text under the plane
      fade(ctx, 1 - p.c, () => rowsAt(ctx, [
        ['disk j:  |z - A_{j,j}| ≤ R_{j} = Σ_{k ≠ j} |A_{j,k}|,  radii R = 3, 1, 2', K.T, { font: 'math' }],
        ['0 ∈ eig(T) would need |0 - A_{j,j}| = |A_{j,j}| ≤ R_{j} for some j', p.dz > 0.5 ? K.hi : C.GREY_C, { font: 'math' }],
        ['but  5 > 3,  4 > 1,  3 > 2:  0 lies in no row disk, so T is invertible', p.x > 0.5 ? K.bad : C.GREY_C, { font: 'math' }]
      ], 311, 352, 30));
      fade(ctx, p.c, () => rowsAt(ctx, [
        ['dashed column disks:  |z - A_{k,k}| ≤ Σ_{j ≠ k} |A_{j,k}|,  radii 2, 3, 1', K.f, { font: 'math' }],
        ['every eigenvalue lies in a row disk and in a column disk', K.eig],
        ['so eig(T) sits in the intersection of the two unions', C.GREY_A]
      ], 311, 352, 30));
      tx(ctx, 'strictly diagonally dominant A', 311, 450, { size: 14.5, font: 'sans', color: K.s, bold: true });
      // ---- right: A, then A^t
      panel(ctx, 620, 50, 324, 422, { color: K.f });
      tx(ctx, 'A = M(T, (v_{1}, v_{2}, v_{3}))', 782, 72, { size: 14.5, color: K.T });
      matrix(ctx, 690, 104, A, { cw: 40, ch: 28, size: 15, color: (r, c) => (r === c ? K.T : C.WHITE), bg: (r, c) => (r === c ? K.T : null) });
      tx(ctx, 'R_{j}', 846, 94, { size: 14, color: K.T });
      Rr.forEach((r, j) => tx(ctx, String(r), 846, 118 + 28 * j, { size: 15, color: K.T }));
      fade(ctx, 0.35 + 0.65 * p.e2, () => {
        tx(ctx, "M(T′, (φ_{1}, φ_{2}, φ_{3})) = A^{t}", 782, 214, { size: 14.5, color: K.f });
        matrix(ctx, 690, 246, At, { cw: 40, ch: 28, size: 15, color: (r, c) => (r === c ? K.T : C.WHITE), bg: (r, c) => (r === 1 ? K.f : null) });
        tx(ctx, 'radius', 846, 236, { size: 14, color: K.f });
        Rc.forEach((r, j) => tx(ctx, String(r), 846, 260 + 28 * j, { size: 15, color: K.f }));
        rowsAt(ctx, [
          ['row k of A^{t} is column k of A', K.f],
          ['eig(T′) = eig(T)  (Ex 5A.15)', K.eig, { font: 'math' }],
          ['row disks of A^{t} = column disks of A', K.f]
        ], 782, 356, 24);
      });
      tx(ctx, 'R_{j} < |A_{j,j}| in every row', 782, 446, { size: 14, font: 'sans', color: K.s, bold: true });
    }, { dz: 0, x: 0, e2: 0, c: 0 });
    const n = F.note(s, 'By Theorem 5.7 (d) ⇔ (a), 0 would be an eigenvalue of T.');
    s.step('5D.22 Suppose for contradiction T were not invertible on n-dimensional V', t => {
      F.say(t, n, 'By Theorem 5.7 (d) ⇔ (a), 0 would be an eigenvalue of T.');
    });
    s.step("5D.22 By Gershgorin's Disk Theorem (5.67), 0 must belong to the j-th Gershgorin disk of A for some j.", t => {
      t.to(L, { dz: 1 }, { dur: 1.0 });
      F.say(t, n, 'Plugging z = 0 into Definition 5.66 gives |0 − A_{j,j}| = |A_{j,j}| ≤ Σ_{k ≠ j} |A_{j,k}|.');
    });
    s.step('5D.22 That directly contradicts the strict dominance hypothesis |A<sub>j,j</sub>| &gt; Σ<sub>k ≠ j</sub> |A<sub>j,k</sub>|.', t => {
      t.to(L, { x: 1 }, { dur: 0.8 });
      F.say(t, n, 'Therefore 0 cannot be an eigenvalue of T, proving T is invertible (5.7).');
    });
    s.step("5D.23 Let v<sub>1</sub>, …, v<sub>n</sub> be the basis of V with A = M(T), and let φ<sub>1</sub>, …, φ<sub>n</sub> be the dual basis of V′.", t => {
      t.to(L, { e2: 1 }, { dur: 1.0 });
      F.say(t, n, "By Theorem 3.132, the matrix of T′ ∈ L(V′) with respect to φ_{1}, …, φ_{n} is A^{t}.");
    });
    s.step("5D.23 If λ in eig(T), then λ in eig(T′) by Ex 5A.15; apply Theorem 5.67 (row disks) to T′ and A<sup>t</sup>.", t => {
      t.to(L, { c: 1, dz: 0 }, { dur: 1.2 });
      F.say(t, n, 'Exists k ∈ {1, …, n} with |λ − (A^{t})_{k,k}| ≤ Σ_{j ≠ k} |(A^{t})_{k,j}| = Σ_{j ≠ k} |A_{j,k}|.');
    });
    s.done();
  })();
})();
