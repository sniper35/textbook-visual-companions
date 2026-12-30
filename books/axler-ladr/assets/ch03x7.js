/* Axler, Linear Algebra Done Right 4e, ch03x7 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, clamp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // An r-by-c grid of empty cells: the shape of a matrix. o.fill tints it.
  function cellsBox(ctx, x, y, r, c, cs, col, o = {}) {
    ctx.save();
    if (o.fill) { ctx.globalAlpha *= 0.16; ctx.fillStyle = o.fill; ctx.fillRect(x, y, c * cs, r * cs); ctx.globalAlpha /= 0.16; }
    ctx.strokeStyle = col; ctx.lineWidth = 1.2;
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) ctx.strokeRect(x + j * cs, y + i * cs, cs, cs);
    ctx.lineWidth = 2; ctx.strokeRect(x, y, c * cs, r * cs);
    ctx.restore();
  }
  // A product of matrix shapes laid out on the line y = ym, centred at cx.
  // items: an operator string, or { r, c, col, name, dimCol, fill }. Returns the boxes of the shapes.
  function shapeRow(ctx, cx, ym, items, cs) {
    const wOf = it => (typeof it === 'string' ? 10 + 8 * it.length : it.c * cs), gap = 6;
    const W = items.reduce((a, it) => a + wOf(it), 0) + gap * (items.length - 1);
    let x = cx - W / 2;
    const pos = [];
    items.forEach(it => {
      const w = wOf(it);
      if (typeof it === 'string') { tx(ctx, it, x + w / 2, ym, { size: 18, color: C.GREY_B }); pos.push(null); }
      else {
        const h = it.r * cs;
        cellsBox(ctx, x, ym - h / 2, it.r, it.c, cs, it.col, it);
        if (it.name) tx(ctx, it.name, x + w / 2, ym - h / 2 - 12, { size: 14.5, color: it.col });
        tx(ctx, it.r + '×' + it.c, x + w / 2, ym + h / 2 + 12, { size: 13, font: 'sans', color: it.dimCol || C.GREY_B });
        pos.push({ x, y: ym - h / 2, w, h });
      }
      x += w + gap;
    });
    return pos;
  }
  // A square bracket spanning x1..x2 at height y, opening down (dir 1) or up (dir -1), with a label.
  function brace(ctx, x1, x2, y, dir, label, col) {
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.8; ctx.beginPath();
    ctx.moveTo(x1, y + 6 * dir); ctx.lineTo(x1, y); ctx.lineTo(x2, y); ctx.lineTo(x2, y + 6 * dir); ctx.stroke(); ctx.restore();
    tx(ctx, label, (x1 + x2) / 2, y - 12 * dir, { size: 13.5, font: 'sans', color: col });
  }
  // A labelled rounded node of the logic diagram (scene 5).
  function node(ctx, x, y, w, text, col, on) {
    panel(ctx, x - w / 2, y - 18, w, 36, { color: col, fill: on > 0.5 ? col : null, fillAlpha: 0.18, width: on > 0.5 ? 2.2 : 1.4, radius: 8 });
    tx(ctx, text, x, y + 1, { size: 14, font: 'sans', color: on > 0.5 ? C.WHITE : col });
  }
  // A double-headed arrow between two points, shortened by g at both ends.
  function iff(ctx, x1, y1, x2, y2, col, g, u) {
    const L = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / L, uy = (y2 - y1) / L;
    const a = [x1 + ux * g, y1 + uy * g], b = [x2 - ux * g, y2 - uy * g], m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    vec(ctx, ...m, ...b, col, { width: 2.2, head: 9, u: u ?? 1 });
    vec(ctx, ...m, ...a, col, { width: 2.2, head: 9, u: u ?? 1 });
  }

  // ---------------------------------------------------------------- Scene 1: 3C.10-3C.12
  (function () {
    if (!document.getElementById('s-3c10-3c12-artin-matrix-free-assoc')) return;
    const s = new Scene('#s-3c10-3c12-artin-matrix-free-assoc');
    F.title(s, 'Exercises 3C.10-3C.12: AB ≠ BA, sizes for distributivity, and associativity with the matrices thrown out');
    const PE = plane({ x: 44, y: 254, w: 260, h: 146, xr: [-0.35, 1.55], yr: [-0.35, 1.45], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3C.10
      fade(ctx, 0.55 + 0.45 * p.e10, () => {
        panel(ctx, 24, 50, 300, 422, { title: '3C.10:  a 2-by-2 pair with AB ≠ BA', color: K.T });
        const cw = 34, ch = 28;
        tx(ctx, 'A =', 76, 112, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 84, 84, [['0', '1'], ['0', '0']], { cw, ch, size: 16, color: (r, c) => (r === 0 && c === 1 ? C.WHITE : C.GREY_C) });
        tx(ctx, 'B =', 222, 112, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 230, 84, [['0', '0'], ['1', '0']], { cw, ch, size: 16, color: (r, c) => (r === 1 && c === 0 ? C.WHITE : C.GREY_C) });
        const dg = (r, c) => (r === c ? (r === 0 ? K.hi : K.bad) : null);
        tx(ctx, 'AB =', 76, 190, { size: 15, color: C.GREY_A, align: 'right' });
        matrix(ctx, 84, 162, [['1', '0'], ['0', '0']], { cw, ch, size: 16, bg: dg, color: (r, c) => (r === c ? C.WHITE : C.GREY_C) });
        tx(ctx, 'BA =', 222, 190, { size: 15, color: C.GREY_A, align: 'right' });
        matrix(ctx, 230, 162, [['0', '0'], ['0', '1']], { cw, ch, size: 16, bg: dg, color: (r, c) => (r === c ? C.WHITE : C.GREY_C) });
        tx(ctx, 'entries (1, 1) and (2, 2) differ', 174, 238, { size: 13.5, font: 'sans', color: K.hi });
        // the maps on F^2: B sends e_1 to e_2, A sends e_2 to e_1
        PE.draw(ctx);
        const o = [PE.X(0), PE.Y(0)], e1 = [PE.X(1), PE.Y(0)], e2 = [PE.X(0), PE.Y(1)];
        vec(ctx, ...o, ...e1, K.v, { width: 3 }); tx(ctx, 'e_{1}', e1[0] + 4, e1[1] + 16, { size: 15, color: K.v });
        vec(ctx, ...o, ...e2, K.v, { width: 3 }); tx(ctx, 'e_{2}', e2[0] - 8, e2[1] + 2, { size: 15, color: K.v, align: 'right' });
        bow(ctx, e1[0] + 4, e1[1] - 10, e2[0] + 10, e2[1] - 2, K.T, { bend: 34 });
        tx(ctx, 'B', PE.X(0.86), PE.Y(0.92), { size: 15, color: K.T });
        bow(ctx, e2[0] + 12, e2[1] + 12, e1[0] - 10, e1[1] - 10, K.T, { bend: 22 });
        tx(ctx, 'A', PE.X(0.32), PE.Y(0.36), { size: 15, color: K.T });
        tx(ctx, 'Be_{1} = e_{2},  Ae_{2} = e_{1},  Ae_{1} = Be_{2} = 0', 174, 420, { size: 14, color: C.GREY_A });
        tx(ctx, 'ABe_{1} = e_{1}  but  BAe_{1} = 0', 174, 448, { size: 14.5, color: K.hi });
      });
      // ---- right top: shape checks for 3C.11 and 3C.12
      const eTop = 0.55 + 0.45 * Math.max(p.d, p.sh) * (1 - p.ar);
      fade(ctx, eTop, () => {
        panel(ctx, 340, 50, 596, 200, { color: K.s });
        fade(ctx, 1 - p.sh, () => {
          tx(ctx, '3C.11:  sizes for A(B + C) = AB + AC   (m = 2, n = 3, p = 4)', 638, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
          const nC = p.d > 0.5 ? K.s : C.GREY_B;
          shapeRow(ctx, 638, 128, [
            { r: 2, c: 3, col: K.T, name: 'A', dimCol: nC }, '(', { r: 3, c: 4, col: K.v, name: 'B', dimCol: nC }, '+',
            { r: 3, c: 4, col: K.v, name: 'C', dimCol: nC }, ')', '=', { r: 2, c: 4, col: C.GREY_A, name: 'AB' }, '+', { r: 2, c: 4, col: C.GREY_A, name: 'AC' }
          ], 15);
          tx(ctx, 'B, C are n×p, A is m×n, so AB and AC are both m×p', 638, 194, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, '(A(B + C))_{j,k} = Σ_{r} A_{j,r}(B_{r,k} + C_{r,k}) = (AB)_{j,k} + (AC)_{j,k}', 638, 224, { size: 14.5, color: p.d > 0.5 ? K.hi : C.GREY_A });
        });
        fade(ctx, p.sh, () => {
          tx(ctx, '3C.12:  sizes for (AB)C and A(BC)   (m = 2, n = 3, p = 4, q = 2)', 638, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
          const b = shapeRow(ctx, 590, 138, [
            { r: 2, c: 3, col: K.T, name: 'A' }, { r: 3, c: 4, col: K.v, name: 'B' }, { r: 4, c: 2, col: K.w, name: 'C' }, '=', { r: 2, c: 2, col: C.GREY_A, name: '' }
          ], 14);
          brace(ctx, b[0].x, b[1].x + b[1].w, 88, 1, '', K.hi);
          tx(ctx, 'AB is 2×4', b[0].x - 10, 88, { size: 13.5, font: 'sans', color: K.hi, align: 'right' });
          brace(ctx, b[1].x, b[2].x + b[2].w, 194, -1, '', K.s);
          tx(ctx, 'BC is 3×2', b[2].x + b[2].w + 10, 194, { size: 13.5, font: 'sans', color: K.s, align: 'left' });
          tx(ctx, 'both orders give', b[4].x + b[4].w + 16, 128, { size: 13.5, font: 'sans', color: C.GREY_A, align: 'left' });
          tx(ctx, 'm×q = 2×2', b[4].x + b[4].w + 16, 148, { size: 13.5, font: 'sans', color: C.GREY_A, align: 'left' });
          tx(ctx, 'A is m×n, B is n×p, C is p×q:  (AB)C and A(BC) are both m×q', 638, 226, { size: 14, font: 'sans', color: C.GREY_A });
        });
      });
      // ---- right bottom: Artin's proof
      fade(ctx, 0.55 + 0.45 * p.ar, () => {
        panel(ctx, 340, 262, 596, 210, { title: "3C.12, Artin's way: turn A, B, C into linear maps", color: K.T });
        const xs = [404, 572, 740, 892], yb = 372, names = ['F^{q}', 'F^{p}', 'F^{n}', 'F^{m}'];
        xs.forEach((x, i) => { blob(ctx, x, yb, 40, 24, K.v, { fillAlpha: 0.12 }); tx(ctx, names[i], x, yb + 1, { size: 16, color: K.v }); });
        const maps = [['T', 'C'], ['S', 'B'], ['R', 'A']];
        maps.forEach(([m, M], i) => {
          vec(ctx, xs[i] + 44, yb, xs[i + 1] - 44, yb, K.T, { width: 2.6, u: 0.25 + 0.75 * p.ar });
          const mx = (xs[i] + xs[i + 1]) / 2;
          tx(ctx, m, mx, yb - 14, { size: 15, color: K.T });
          fade(ctx, p.ar, () => tx(ctx, 'M(' + m + ') = ' + M, mx, yb + 16, { size: 13.5, color: C.GREY_A }));
        });
        fade(ctx, p.z, () => {
          bow(ctx, xs[1] + 8, yb - 26, xs[3] - 8, yb - 26, K.hi, { bend: -30, u: p.z });
          tx(ctx, 'RS,  M(RS) = AB', (xs[1] + xs[3]) / 2, yb - 56, { size: 13.5, color: K.hi });
          bow(ctx, xs[0] + 8, yb + 26, xs[2] - 8, yb + 26, K.s, { bend: 30, u: p.z });
          tx(ctx, 'ST,  M(ST) = BC', (xs[0] + xs[2]) / 2, yb + 54, { size: 13.5, color: K.s });
          tx(ctx, '(RS)T = R(ST)  (3.8)', 470, 316, { size: 14, color: K.T });
          tx(ctx, '(AB)C = M((RS)T) = M(R(ST)) = A(BC)', 800, 444, { size: 14.5, color: K.hi });
        });
      });
    }, { e10: 1, d: 0, sh: 0, ar: 0, z: 0 });
    const n = F.note(s, 'AB = [[1, 0], [0, 0]] whereas BA = [[0, 0], [0, 1]] → they differ in both diagonal entries, so AB ≠ BA.');
    s.step('3C.10 Minimal 0-1 witness: A = [[0, 1], [0, 0]] and B = [[0, 0], [1, 0]]', t => {
      F.say(t, n, 'AB = [[1, 0], [0, 0]] whereas BA = [[0, 0], [0, 1]] → they differ in both diagonal entries, so AB ≠ BA.');
    });
    s.step('3C.11 Shape check: A(B+C) needs B, C same size n-by-p and A size m-by-n', t => {
      t.to(L, { e10: 0, d: 1 }, { dur: 1.0 });
      F.say(t, n, 'Then AB and AC are both m-by-p, so AB + AC is defined; distributivity in F, entry by entry, gives A(B+C) = AB + AC.');
    });
    s.step('3C.12 Shape check: (AB)C makes sense ⇔ A is m-by-n, B is n-by-p, C is p-by-q', t => {
      t.to(L, { sh: 1 }, { dur: 1.0 });
      F.say(t, n, 'Then BC is n-by-q, so A(BC) (m-by-n times n-by-q → m-by-q) also makes sense.');
    });
    s.step("3C.12 Emil Artin's matrix-free proof: define linear maps T : F<sup>q</sup> → F<sup>p</sup>, S : F<sup>p</sup> → F<sup>n</sup> and R : F<sup>n</sup> → F<sup>m</sup>.", t => {
      t.to(L, { ar: 1 }, { dur: 1.1 });
      F.say(t, n, 'Whose matrices wrt standard bases are M(R) = A, M(S) = B, M(T) = C.');
    });
    s.step('3C.12 Invoke Result 3.8 ((RS)T = R(ST)) and Theorem 3.43 (M(XY) = M(X)M(Y)) twice', t => {
      t.to(L, { z: 1 }, { dur: 1.2 });
      F.say(t, n, '(AB)C = (M(R)M(S))M(T) = M(RS)M(T) = M((RS)T) = M(R(ST)) = M(R)M(ST) = M(R)(M(S)M(T)) = A(BC).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3C.13
  (function () {
    if (!document.getElementById('s-3c13-matrix-cube-walk-sum')) return;
    const s = new Scene('#s-3c13-matrix-cube-walk-sum');
    F.title(s, 'Exercise 3C.13: entry (j, k) of A^{3} adds A_{j,p}A_{p,r}A_{r,k} over walks j → p → r → k  (n = 3, j = 1, k = 3)');
    const A = [[1, 1, 0], [0, 1, 1], [1, 0, 1]];
    const A2 = [[1, 2, 1], [1, 1, 2], [2, 1, 1]], A3 = [[2, 3, 3], [3, 2, 3], [3, 3, 2]];
    const str = M => M.map(r => r.map(String));
    const LX = [470, 600, 730, 860], NY = [134, 204, 274], LAB = ['j', 'p', 'r', 'k'];
    const walks = [[0, 0, 1, 2], [0, 1, 1, 2], [0, 1, 2, 2]];        // 1→1→2→3, 1→2→2→3, 1→2→3→3 (0-based)
    const WC = [K.v, K.w, C.PINK];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the matrices
      panel(ctx, 24, 50, 330, 422, { title: 'A, A^{2} = AA, A^{3} = (AA)A', color: K.T });
      const cw = 36, ch = 26, mx = 176;
      const bgA = (r, c) => {
        if (p.st < 0.5 && p.outer > 0.5 && c === 2) return K.T;
        if (p.st < 0.5 && p.inner > 0.5 && r === 0) return K.v;
        return null;
      };
      tx(ctx, 'A =', mx - 10, 130, { size: 15, color: K.T, align: 'right' });
      matrix(ctx, mx, 92, str(A), { cw, ch, size: 15.5, bg: bgA, color: (r, c) => (A[r][c] ? C.WHITE : C.GREY_C) });
      tx(ctx, 'A^{2} = AA =', mx - 10, 232, { size: 15, color: K.s, align: 'right' });
      matrix(ctx, mx, 194, str(A2), { cw, ch, size: 15.5, bg: (r, c) => (r === 0 && p.outer > 0.5 ? (p.inner > 0.5 && c > 0 && p.st < 0.5 ? K.v : K.s) : null) });
      tx(ctx, 'A^{3} = (AA)A =', mx - 10, 334, { size: 15, color: K.hi, align: 'right' });
      matrix(ctx, mx, 296, str(A3), { cw, ch, size: 15.5, bg: (r, c) => (r === 0 && c === 2 ? K.hi : null) });
      tx(ctx, 'all three are n×n = 3×3', 189, 404, { size: 13.5, font: 'sans', color: C.GREY_B });
      tx(ctx, '(A^{3})_{1,3} = 3', 189, 438, { size: 16, color: K.hi });
      // ---- right: walks through four layers
      panel(ctx, 370, 50, 566, 422, { title: 'an edge a → b for each A_{a,b} = 1', color: K.v });
      LAB.forEach((l, i) => tx(ctx, l, LX[i], 92, { size: 16, color: i === 0 || i === 3 ? K.hi : C.GREY_A }));
      for (let i = 0; i < 3; i++) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++)
        if (A[a][b]) seg(ctx, LX[i] + 15, NY[a], LX[i + 1] - 15, NY[b], '#3a3f4c', { width: 1.4 });
      const edge = (i, a, b, col, w, off) => seg(ctx, LX[i] + 15, NY[a] + (off || 0), LX[i + 1] - 15, NY[b] + (off || 0), col, { width: w });
      // step 2: the last hop r → 3
      fade(ctx, p.outer * (1 - p.full), () => { edge(2, 1, 2, K.T, 3); edge(2, 2, 2, K.T, 3); });
      // step 3: the first two hops 1 → p → r with r = 2, 3
      fade(ctx, p.inner * (1 - p.full), () => {
        [[0, 0, 1], [0, 1, 1], [0, 1, 2]].forEach(([a, b, c]) => { edge(0, a, b, K.v, 2.6); edge(1, b, c, K.v, 2.6); });
      });
      // step 4: the three whole walks
      fade(ctx, p.full, () => {
        walks.forEach((w, q) => { for (let i = 0; i < 3; i++) edge(i, w[i], w[i + 1], WC[q], 2.8, (q - 1) * 4); });
      });
      for (let i = 0; i < 4; i++) for (let a = 0; a < 3; a++) {
        const end = (i === 0 && a === 0) || (i === 3 && a === 2);
        dot(ctx, LX[i], NY[a], '#000000', 14);
        dot(ctx, LX[i], NY[a], end ? K.hi : C.GREY_B, 14, { hollow: true });
        tx(ctx, String(a + 1), LX[i], NY[a] + 1, { size: 14.5, font: 'sans', color: end ? K.hi : C.GREY_A });
      }
      // (A^2)_{1,r} beside the r layer
      fade(ctx, p.outer * (1 - p.st), () => {
        tx(ctx, '(A^{2})_{1,r}', LX[2], 306, { size: 13.5, color: K.s });
        A2[0].forEach((v, r) => tx(ctx, String(v), LX[2] + 22, NY[r] - 14, { size: 14, font: 'sans', color: K.s, align: 'left' }));
      });
      // walks grouped by p
      fade(ctx, p.st, () => {
        ['1 walk', '2 walks', '0 walks'].forEach((w, a) => {
          ctx.save(); ctx.fillStyle = '#000000'; ctx.fillRect(LX[1] - 30, NY[a] + 20, 60, 19); ctx.restore();
          tx(ctx, w, LX[1], NY[a] + 30, { size: 13.5, font: 'sans', color: K.s });
        });
      });
      // formulas
      const fx = 653, f1 = 342, f2 = 372, f3 = 402, f4 = 436;
      fade(ctx, 1 - p.outer, () => {
        tx(ctx, 'A^{3} = AAA = (AA)A by 3C.12', fx, f1, { size: 15, color: C.GREY_A });
        tx(ctx, 'each hop of a walk multiplies by one entry of A', fx, f2, { size: 14, font: 'sans', color: C.GREY_B });
        tx(ctx, 'walks 1 → p → r → 3 will add up to (A^{3})_{1,3}', fx, f3, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, p.outer * (1 - p.inner), () => {
        tx(ctx, 'last hop r → 3:  (A^{3})_{1,3} = Σ_{r} (A^{2})_{1,r}A_{r,3}', fx, f1, { size: 15, color: K.T });
        tx(ctx, '= 1·0 + 2·1 + 1·1 = 3', fx, f2, { size: 15, color: C.GREY_A });
        tx(ctx, 'row 1 of A^{2} against column 3 of A', fx, f3, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, p.inner * (1 - p.full), () => {
        tx(ctx, 'first two hops 1 → p → r:  (A^{2})_{1,r} = Σ_{p} A_{1,p}A_{p,r}', fx, f1, { size: 14.5, color: K.v });
        tx(ctx, '(A^{2})_{1,2} = 1·1 + 1·1 + 0·0 = 2', fx, f2, { size: 14.5, color: C.GREY_A });
        tx(ctx, '(A^{2})_{1,3} = 1·0 + 1·1 + 0·1 = 1', fx, f3, { size: 14.5, color: C.GREY_A });
      });
      fade(ctx, p.full * (1 - p.st), () => {
        tx(ctx, 'Σ_{r} Σ_{p} A_{1,p}A_{p,r}A_{r,3}: one term per walk', fx, f1, { size: 15, color: C.GREY_A });
        ['1 → 1 → 2 → 3', '1 → 2 → 2 → 3', '1 → 2 → 3 → 3'].forEach((w, q) => tx(ctx, w, fx - 150 + q * 150, f2, { size: 14.5, color: WC[q] }));
        tx(ctx, 'each nonzero term is 1·1·1, so the sum is 3', fx, f3, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, p.st, () => {
        tx(ctx, 'grouped by p:  Σ_{p} Σ_{r} A_{1,p}A_{p,r}A_{r,3}', fx, f1, { size: 15, color: K.s });
        tx(ctx, '= 1 + 2 + 0 = 3', fx, f2, { size: 15, color: C.GREY_A });
        tx(ctx, 'the same finite set of terms, added in another order', fx, f3, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, p.full, () => tx(ctx, '= (A^{3})_{1,3}', fx, f4, { size: 16, color: K.hi }));
    }, { outer: 0, inner: 0, full: 0, st: 0 });
    const n = F.note(s, 'Both AA and AAA are n-by-n matrices.');
    s.step('3C.13 By Exercise 3C.12, matrix multiplication is associative, so A<sup>3</sup> = AAA = (AA)A.', t => {
      F.say(t, n, 'Both AA and AAA are n-by-n matrices.');
    });
    s.step('3C.13 Step 1: apply Definition 3.41 to the product of (AA) and A at row j, column k', t => {
      t.to(L, { outer: 1 }, { dur: 1.0 });
      F.say(t, n, '((AA)A)_{j,k} = Σ_{r=1}^{n} (AA)_{j,r} A_{r,k}.');
    });
    s.step('3C.13 Step 2: apply Definition 3.41 to entry (j, r) of AA using dummy index p', t => {
      t.to(L, { inner: 1 }, { dur: 1.0 });
      F.say(t, n, '(AA)_{j,r} = Σ_{p=1}^{n} A_{j,p} A_{p,r}.');
    });
    s.step('3C.13 Step 3: substitute Step 2 into Step 1 and distribute scalar A<sub>r,k</sub> ∈ F', t => {
      t.to(L, { full: 1 }, { dur: 1.1 });
      F.say(t, n, '(A^{3})_{j,k} = Σ_{r=1}^{n} (Σ_{p=1}^{n} A_{j,p} A_{p,r}) A_{r,k} = Σ_{r=1}^{n} Σ_{p=1}^{n} A_{j,p} A_{p,r} A_{r,k}.');
    });
    s.step('3C.13 Step 4: finite double sums in F commute (re-order summation indices p and r)', t => {
      t.to(L, { st: 1 }, { dur: 1.0 });
      F.say(t, n, 'Equals Σ_{p=1}^{n} Σ_{r=1}^{n} A_{j,p} A_{p,r} A_{r,k} (a weighted count of paths j → p → r → k).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3C.14-3C.15
  (function () {
    if (!document.getElementById('s-3c14-3c15-transpose-reverse-law')) return;
    const s = new Scene('#s-3c14-3c15-transpose-reverse-law');
    F.title(s, 'Exercises 3C.14-3C.15: transpose is linear, and (AC)^{t} = C^{t}A^{t} reverses the order');
    const A = [[1, 2, 0], [3, -1, 4]], B = [[0, 1, 1], [2, 0, -2]], Cm = [[1, 0, 2, 1], [0, 1, 1, -1], [2, 1, 0, 1]];
    const T = M => M[0].map((_, k) => M.map(r => r[k]));
    const add = (X, Y) => X.map((r, i) => r.map((v, j) => v + Y[i][j]));
    const mul = (X, Y) => X.map(r => Y[0].map((_, k) => r.reduce((a, v, i) => a + v * Y[i][k], 0)));
    const str = M => M.map(r => r.map(String));
    const AC = mul(A, Cm);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3C.14 with m = 2, n = 3
      fade(ctx, 0.55 + 0.45 * p.e14, () => {
        panel(ctx, 24, 50, 380, 422, { title: '3C.14:  T(A) = A^{t},  F^{2,3} → F^{3,2}', color: K.T });
        const cw = 32, ch = 26, hi23 = (r, c) => (r === 1 && c === 2 ? K.hi : null), hi32 = (r, c) => (r === 2 && c === 1 ? K.hi : null);
        tx(ctx, 'A =', 70, 112, { size: 15, color: K.v, align: 'right' });
        matrix(ctx, 78, 86, str(A), { cw, ch, size: 15, bg: hi23 });
        tx(ctx, 'B =', 250, 112, { size: 15, color: K.v, align: 'right' });
        matrix(ctx, 258, 86, str(B), { cw, ch, size: 15, bg: hi23 });
        tx(ctx, '(A^{t})_{k,j} = A_{j,k}:  row j of A becomes column j of A^{t}', 214, 162, { size: 13.5, color: C.GREY_B });
        // additivity
        const yA = 222, c2 = 30;
        fade(ctx, 1 - 0.5 * p.hom, () => {
          tx(ctx, 'additivity', 214, 196, { size: 14, font: 'sans', color: K.w, bold: true });
          tx(ctx, '(A + B)^{t} =', 96, yA + 39, { size: 14.5, color: K.w, align: 'right' });
          matrix(ctx, 104, yA, str(T(add(A, B))), { cw: c2, ch, size: 15, bg: hi32 });
          tx(ctx, '=', 182, yA + 39, { size: 16, color: C.GREY_B });
          matrix(ctx, 196, yA, str(T(A)), { cw: c2, ch, size: 15, bg: hi32 });
          tx(ctx, '+', 274, yA + 39, { size: 16, color: C.GREY_B });
          matrix(ctx, 288, yA, str(T(B)), { cw: c2, ch, size: 15, bg: hi32 });
          tx(ctx, 'A^{t}', 226, yA + 92, { size: 14, color: C.GREY_A }); tx(ctx, 'B^{t}', 318, yA + 92, { size: 14, color: C.GREY_A });
          tx(ctx, 'entry (3, 2):  4 + (-2) = 2', 120, yA + 92, { size: 13.5, font: 'sans', color: K.hi });
        });
        // homogeneity with lambda = 2
        const yH = 360;
        fade(ctx, 0.35 + 0.65 * p.hom, () => {
          tx(ctx, 'homogeneity, λ = 2', 214, 340, { size: 14, font: 'sans', color: K.s, bold: true });
          tx(ctx, '(2A)^{t} =', 96, yH + 39, { size: 14.5, color: K.s, align: 'right' });
          matrix(ctx, 104, yH, str(T(A.map(r => r.map(v => 2 * v)))), { cw: c2, ch, size: 15, bg: hi32 });
          tx(ctx, '= 2 ·', 190, yH + 39, { size: 16, color: C.GREY_B });
          matrix(ctx, 214, yH, str(T(A)), { cw: c2, ch, size: 15, bg: hi32 });
          tx(ctx, 'entry (3, 2):', 340, yH + 28, { size: 13.5, font: 'sans', color: K.hi });
          tx(ctx, '8 = 2 · 4', 340, yH + 50, { size: 14, color: K.hi });
        });
      });
      // ---- right: 3C.15 with m = 2, n = 3, p = 4
      fade(ctx, 0.55 + 0.45 * p.e15, () => {
        panel(ctx, 420, 50, 516, 422, { title: '3C.15:  A is 2×3, C is 3×4  (m = 2, n = 3, p = 4)', color: K.w });
        const cw = 30, ch = 24, dimC = p.shp > 0.5 ? K.s : C.GREY_B;
        const rowA = (r, c) => (p.ent > 0.5 && p.rev < 0.5 && r === 1 ? K.v : null);
        const colC = (r, c) => (p.ent > 0.5 && p.rev < 0.5 && c === 2 ? K.w : null);
        // top: A C = AC
        const y1 = 104;
        tx(ctx, 'A', 497, y1 - 12, { size: 14.5, color: K.v });
        matrix(ctx, 452, y1 + 12, str(A), { cw, ch, size: 14.5, bg: rowA });
        tx(ctx, '·', 556, y1 + 36, { size: 18, color: C.GREY_B });
        tx(ctx, 'C', 632, y1 - 12, { size: 14.5, color: K.w });
        matrix(ctx, 572, y1, str(Cm), { cw, ch, size: 14.5, bg: colC });
        tx(ctx, '=', 708, y1 + 36, { size: 18, color: C.GREY_B });
        tx(ctx, 'AC', 784, y1 - 12, { size: 14.5, color: C.GREY_A });
        matrix(ctx, 724, y1 + 12, str(AC), { cw, ch, size: 14.5, bg: (r, c) => (p.ent > 0.5 && r === 1 && c === 2 ? K.hi : null) });
        tx(ctx, '2×3', 497, y1 + 84, { size: 13, font: 'sans', color: dimC });
        tx(ctx, '3×4', 632, y1 + 84, { size: 13, font: 'sans', color: dimC });
        tx(ctx, '2×4', 784, y1 + 84, { size: 13, font: 'sans', color: dimC });
        // bottom: C^t A^t = (AC)^t
        const y2 = 230;
        const rowCt = (r, c) => (p.rev > 0.5 && r === 2 ? K.w : null);
        const colAt = (r, c) => (p.rev > 0.5 && c === 1 ? K.v : null);
        tx(ctx, 'C^{t}', 497, y2 - 12, { size: 14.5, color: K.w });
        matrix(ctx, 452, y2, str(T(Cm)), { cw, ch, size: 14.5, bg: rowCt });
        tx(ctx, '·', 556, y2 + 48, { size: 18, color: C.GREY_B });
        tx(ctx, 'A^{t}', 602, y2 - 12, { size: 14.5, color: K.v });
        matrix(ctx, 572, y2 + 12, str(T(A)), { cw, ch, size: 14.5, bg: colAt });
        tx(ctx, '=', 656, y2 + 48, { size: 18, color: C.GREY_B });
        tx(ctx, '(AC)^{t}', 702, y2 - 12, { size: 14.5, color: C.GREY_A });
        matrix(ctx, 672, y2, str(T(AC)), { cw, ch, size: 14.5, bg: (r, c) => (p.ent > 0.5 && r === 2 && c === 1 ? K.hi : null) });
        tx(ctx, '4×3', 497, y2 + 110, { size: 13, font: 'sans', color: dimC });
        tx(ctx, '3×2', 602, y2 + 98, { size: 13, font: 'sans', color: dimC });
        tx(ctx, '4×2', 702, y2 + 110, { size: 13, font: 'sans', color: dimC });
        fade(ctx, p.shp, () => {
          tx(ctx, 'A^{t}C^{t}:', 846, y2 + 26, { size: 14.5, color: K.bad });
          tx(ctx, '3×2 times 4×3', 846, y2 + 50, { size: 13.5, font: 'sans', color: K.bad });
          tx(ctx, '2 ≠ 4: undefined', 846, y2 + 72, { size: 13.5, font: 'sans', color: K.bad });
        });
        // formulas
        const fx = 678;
        fade(ctx, p.shp * (1 - p.ent), () => {
          tx(ctx, 'C^{t} is p×n and A^{t} is n×m: inner sizes n = 3 agree', fx, 384, { size: 14, font: 'sans', color: K.s });
          tx(ctx, '(AC)^{t} and C^{t}A^{t} are both p×m = 4×2', fx, 414, { size: 14.5, font: 'sans', color: C.GREY_A });
        });
        fade(ctx, p.ent * (1 - p.rev), () => {
          tx(ctx, '((AC)^{t})_{3,2} = (AC)_{2,3}:  row 2 of A against column 3 of C', fx, 384, { size: 14, color: C.GREY_A });
          tx(ctx, '= 3·2 + (-1)·1 + 4·0 = 5', fx, 414, { size: 15, color: K.hi });
        });
        fade(ctx, p.rev, () => {
          tx(ctx, '(C^{t}A^{t})_{3,2}:  row 3 of C^{t} against column 2 of A^{t}', fx, 384, { size: 14, color: C.GREY_A });
          tx(ctx, '= 2·3 + 1·(-1) + 0·4 = 5,  the same products', fx, 414, { size: 15, color: K.hi });
          tx(ctx, 'A_{2,r}C_{r,3} = C_{r,3}A_{2,r} = (C^{t})_{3,r}(A^{t})_{r,2}', fx, 446, { size: 14.5, color: C.GREY_A });
        });
      });
    }, { e14: 1, e15: 0, hom: 0, shp: 0, ent: 0, rev: 0 });
    const n = F.note(s, 'Additivity: ((A+B)^{t})_{k,j} = (A+B)_{j,k} = A_{j,k} + B_{j,k} = (A^{t} + B^{t})_{k,j}.');
    s.step('3C.14 Let T : F<sup>m,n</sup> → F<sup>n,m</sup> be T(A) = A<sup>t</sup>, where (A<sup>t</sup>)<sub>k,j</sub> = A<sub>j,k</sub> (1 ≤ k ≤ n, 1 ≤ j ≤ m).', t => {
      F.say(t, n, 'Additivity: ((A+B)^{t})_{k,j} = (A+B)_{j,k} = A_{j,k} + B_{j,k} = (A^{t} + B^{t})_{k,j}.');
    });
    s.step('3C.14 Homogeneity: ((λ A)<sup>t</sup>)<sub>k,j</sub> = (λ A)<sub>j,k</sub> = λ A<sub>j,k</sub> = λ (A<sup>t</sup>)<sub>k,j</sub>.', t => {
      t.to(L, { hom: 1 }, { dur: 1.0 });
      F.say(t, n, 'Thus A → A^{t} belongs to L(F^{m,n}, F^{n,m}).');
    });
    s.step('3C.15 Why the order reverses: C<sup>t</sup> is p-by-n and A<sup>t</sup> is n-by-m, so C<sup>t</sup> A<sup>t</sup> is defined (p-by-m).', t => {
      t.to(L, { e14: 0, e15: 1, shp: 1 }, { dur: 1.0 });
      F.say(t, n, 'Whereas A^{t} C^{t} (n-by-m times p-by-n) is not even defined when m ≠ p.');
    });
    s.step('3C.15 Fix 1 ≤ k ≤ p and 1 ≤ j ≤ m; expand entry (k, j) of (AC)<sup>t</sup> via Definitions 3.54 and 3.41.', t => {
      t.to(L, { ent: 1 }, { dur: 1.0 });
      F.say(t, n, '((AC)^{t})_{k,j} = (AC)_{j,k} = Σ_{r=1}^{n} A_{j,r} C_{r,k}.');
    });
    s.step('3C.15 Rewrite each factor via 3.54 and commute scalars in F: A<sub>j,r</sub> C<sub>r,k</sub> = C<sub>r,k</sub> A<sub>j,r</sub> = (C<sup>t</sup>)<sub>k,r</sub> (A<sup>t</sup>)<sub>r,j</sub>.', t => {
      t.to(L, { rev: 1 }, { dur: 1.0 });
      F.say(t, n, 'Summing over r = 1, …, n gives (C^{t} A^{t})_{k,j} → (AC)^{t} = C^{t} A^{t}, entry by entry.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3C.16
  (function () {
    if (!document.getElementById('s-3c16-rank-one-outer-product')) return;
    const s = new Scene('#s-3c16-rank-one-outer-product');
    F.title(s, 'Exercise 3C.16: a nonzero A has rank 1 exactly when A_{j,k} = c_{j}d_{k}  (m = 2, n = 3 shown)');
    const c = [2, 1], d = [2, -1, -2];
    const P = plane({ x: 516, y: 84, w: 404, h: 260, xr: [-4.8, 4.8], yr: [-2.6, 2.6] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: A = CR as a multiplication table
      panel(ctx, 24, 50, 460, 422, { title: 'A = CR:  column C times row R', color: K.T });
      const x0 = 190, y0 = 166, cw = 64, chh = 44;
      tx(ctx, 'R (1×3)', x0 - 48, 120, { size: 14, font: 'sans', color: K.s, align: 'right' });
      tx(ctx, 'C (2×1)', 92, y0 - 18, { size: 14, font: 'sans', color: K.v });
      const hiE = (j, k) => p.ent > 0.5 && p.col < 0.5 && j === 1 && k === 0;
      slots(ctx, x0, 102, d.map(String), { cw: cw - 6, ch: 36, gap: 6, size: 14.5, color: () => K.s, textColor: () => K.s });
      d.forEach((v, k) => tx(ctx, 'd_{' + (k + 1) + '}', x0 + k * cw + (cw - 6) / 2, 90, { size: 13.5, color: (hiE(1, k) ? K.hi : K.s) }));
      slots(ctx, 62, y0, ['2'], { cw: 58, ch: 38, color: K.v, textColor: K.v });
      slots(ctx, 62, y0 + chh + 6, ['1'], { cw: 58, ch: 38, color: K.v, textColor: K.v });
      tx(ctx, 'c_{1}', 52, y0 + 19, { size: 13.5, color: K.v, align: 'right' });
      tx(ctx, 'c_{2}', 52, y0 + chh + 25, { size: 13.5, color: hiE(1, 0) ? K.hi : K.v, align: 'right' });
      for (let j = 0; j < 2; j++) for (let k = 0; k < 3; k++) {
        const bx = x0 + k * cw, by = y0 + j * (chh + 6), on = hiE(j, k);
        const colOn = p.col > 0.5;
        ctx.save(); ctx.strokeStyle = on ? K.hi : colOn ? K.w : C.GREY_B; ctx.lineWidth = on ? 2.4 : 1.5;
        ctx.strokeRect(bx, by, cw - 6, 38);
        if (on || colOn) { ctx.globalAlpha *= 0.16; ctx.fillStyle = on ? K.hi : K.w; ctx.fillRect(bx, by, cw - 6, 38); }
        ctx.restore();
        tx(ctx, String(c[j] * d[k]), bx + (cw - 6) / 2, by + 20, { size: 16, color: on ? K.hi : C.WHITE });
      }
      tx(ctx, 'A', x0 + 1.5 * cw - 3, y0 + 2 * chh + 30, { size: 15, color: K.T });
      fade(ctx, p.col, () => ['= 2C', '= -C', '= -2C'].forEach((h, k) => tx(ctx, h, x0 + k * cw + (cw - 6) / 2, y0 + 2 * chh + 54, { size: 14, color: K.w })));
      // formulas
      const fx = 254, f1 = 344, f2 = 374, f3 = 404, f4 = 438;
      fade(ctx, 1 - p.ent, () => {
        tx(ctx, 'rank A = 1: Theorem 3.56 with c = 1', fx, f1, { size: 14.5, font: 'sans', color: K.s });
        tx(ctx, 'A = CR with C 2×1 (m×1) and R 1×3 (1×n)', fx, f2, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'here c = (2, 1), d = (2, -1, -2)', fx, f3, { size: 14.5, color: C.GREY_A });
      });
      fade(ctx, p.ent * (1 - p.col), () => {
        tx(ctx, 'inner size 1: each entry is one product', fx, f1, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'A_{2,1} = C_{2,1}R_{1,1} = c_{2}d_{1} = 1·2 = 2', fx, f2, { size: 15, color: K.hi });
        tx(ctx, 'A_{j,k} = c_{j}d_{k} for every j, k', fx, f3, { size: 15, color: C.GREY_A });
      });
      fade(ctx, p.col * (1 - p.sp), () => {
        tx(ctx, '(⇐)  A_{j,k} = c_{j}d_{k} with A ≠ 0', fx, f1, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'column k of A is d_{k}C', fx, f2, { size: 15, color: K.w });
        tx(ctx, 'C = (c_{1}, c_{2})^{t} = (2, 1)^{t} in F^{2,1}', fx, f3, { size: 14.5, color: K.v });
      });
      fade(ctx, p.sp * (1 - p.nz), () => {
        tx(ctx, 'span(A_{·,1}, A_{·,2}, A_{·,3}) ⊆ span(C)', fx, f1, { size: 15, color: K.U });
        tx(ctx, 'span(C) is spanned by a list of length 1', fx, f2, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'so column rank A ≤ 1', fx, f3, { size: 15, font: 'sans', color: K.s });
      });
      fade(ctx, p.nz, () => {
        tx(ctx, 'A ≠ 0: column 1 = (4, 2)^{t} ≠ 0', fx, f1, { size: 15, color: K.hi });
        tx(ctx, 'span of the columns ≠ {0}, so rank A ≥ 1', fx, f2, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, '1 ≤ rank A ≤ 1, so rank A = 1', fx, f4 - 4, { size: 16, font: 'sans', color: K.s });
      });
      // ---- right: the columns in F^{2,1} = R^2
      panel(ctx, 500, 50, 436, 422, { title: 'columns of A in F^{2,1}', color: K.w });
      P.draw(ctx);
      const o = [P.X(0), P.Y(0)], pt = (k) => [P.X(k * c[0]), P.Y(k * c[1])];
      clipP(ctx, P, () => seg(ctx, P.X(-5.2), P.Y(-2.6), P.X(5.2), P.Y(2.6), K.U, { width: 3 + 3 * p.sp }));
      fade(ctx, 0.5 + 0.5 * p.sp, () => tx(ctx, 'span(C)', P.X(4.75), P.Y(1.3), { size: 15, color: K.U, align: 'right' }));
      // multiples of C along the line, ticked across it
      const nx = 1 / Math.sqrt(5), ny = 2 / Math.sqrt(5);
      fade(ctx, p.col, () => {
        for (let k = -2; k <= 2; k++) if (k) { const q = pt(k); seg(ctx, q[0] - 8 * nx, q[1] - 8 * ny, q[0] + 8 * nx, q[1] + 8 * ny, K.U, { width: 2.2 }); }
      });
      [-2, -1, 2].forEach(k => {
        const q = pt(k), hi = p.nz > 0.5 && k === 2;
        vec(ctx, ...o, ...q, hi ? K.hi : K.w, { width: hi ? 3.6 : 2.6 });
        dot(ctx, ...q, hi ? K.hi : K.w, 4);
      });
      tx(ctx, 'A_{·,1} = (4, 2)', P.X(4) - 4, P.Y(2) - 16, { size: 14.5, color: p.nz > 0.5 ? K.hi : K.w, align: 'right' });
      tx(ctx, 'A_{·,2} = (-2, -1)', P.X(-2) - 6, P.Y(-1) - 16, { size: 14.5, color: K.w, align: 'right' });
      tx(ctx, 'A_{·,3} = (-4, -2)', P.X(-4) + 10, P.Y(-2) + 18, { size: 14.5, color: K.w, align: 'left' });
      vec(ctx, ...o, ...pt(1), K.v, { width: 3.4 });
      tx(ctx, 'C = (2, 1)', P.X(2) + 8, P.Y(1) + 18, { size: 14.5, color: K.v, align: 'left' });
      fade(ctx, p.col * (1 - p.sp), () => tx(ctx, 'ticks at -2C, -C, C, 2C:  column k = d_{k}C', 718, 392, { size: 14.5, color: K.w }));
      fade(ctx, p.sp, () => {
        tx(ctx, 'every column lies on the line span(C)', 718, 380, { size: 14.5, font: 'sans', color: K.U });
        tx(ctx, 'dim span(columns) = 1 at most', 718, 408, { size: 14.5, font: 'sans', color: K.s });
      });
      fade(ctx, p.nz, () => tx(ctx, 'and = 1, since column 1 ≠ 0', 718, 436, { size: 14.5, font: 'sans', color: K.hi }));
    }, { ent: 0, col: 0, sp: 0, nz: 0 });
    const n = F.note(s, 'Theorem 3.56 gives an m-by-1 matrix C and a 1-by-n matrix R such that A = CR.');
    s.step('3C.16 (⇒): Suppose rank A = 1 (so column rank c = 1 ≥ 1 by Definition 3.58)', t => {
      F.say(t, n, 'Theorem 3.56 gives an m-by-1 matrix C and a 1-by-n matrix R such that A = CR.');
    });
    s.step('3C.16 (⇒): Set c<sub>j</sub> = C<sub>j,1</sub> (j = 1, …, m) and d<sub>k</sub> = R<sub>1,k</sub> (k = 1, …, n)', t => {
      t.to(L, { ent: 1 }, { dur: 1.0 });
      F.say(t, n, 'By Definition 3.41 with inner dimension 1, A_{j,k} = (CR)_{j,k} = C_{j,1} R_{1,k} = c_{j} d_{k}.');
    });
    s.step('3C.16 (⇐): Suppose A ≠ 0 and A<sub>j,k</sub> = c<sub>j</sub> d<sub>k</sub> for some (c<sub>1</sub>, …, c<sub>m</sub>) in F<sup>m</sup> and (d<sub>1</sub>, …, d<sub>n</sub>) in F<sup>n</sup>.', t => {
      t.to(L, { col: 1 }, { dur: 1.0 });
      F.say(t, n, 'Let C be the m-by-1 column [c_{1}, …, c_{m}]^{t} in F^{m,1}; then col k of A equals d_{k} C.');
    });
    s.step('3C.16 (⇐): Therefore span(A<sub>.,1</sub>, …, A<sub>.,n</sub>) ⊆ span(C) in F<sup>m,1</sup>', t => {
      t.to(L, { sp: 1 }, { dur: 1.0 });
      F.say(t, n, 'Since span(C) is spanned by a list of length 1, Theorem 2.22/2.37 gives column rank(A) ≤ 1.');
    });
    s.step('3C.16 (⇐): Because A ≠ 0, at least one column A<sub>.,k</sub> ≠ 0, so span(cols) ≠ {0} ⇒ rank A ≥ 1.', t => {
      t.to(L, { nz: 1 }, { dur: 1.0 });
      F.say(t, n, 'Combining 1 ≤ rank A ≤ 1 forces rank A = 1.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3C.17
  (function () {
    if (!document.getElementById('s-3c17-five-way-operator-rank')) return;
    const s = new Scene('#s-3c17-five-way-operator-rank');
    F.title(s, 'Exercise 3C.17: T injective ⇔ columns of M(T) independent ⇔ they span ⇔ rows span ⇔ rows independent');
    const A = [[2, 1], [0, 1]];
    const PC = plane({ x: 590, y: 80, w: 220, h: 150, xr: [-0.5, 3.2], yr: [-0.5, 1.6] });
    const PR = plane({ x: 600, y: 290, w: 220, h: 166, xr: [-0.6, 3.0], yr: [-0.4, 2.3] });
    // A parallelogram spanned by two vectors in plane P, filled.
    function para(ctx, P, a, b, col, fa) {
      ctx.save(); ctx.beginPath();
      ctx.moveTo(P.X(0), P.Y(0)); ctx.lineTo(P.X(a[0]), P.Y(a[1])); ctx.lineTo(P.X(a[0] + b[0]), P.Y(a[1] + b[1])); ctx.lineTo(P.X(b[0]), P.Y(b[1]));
      ctx.closePath(); ctx.globalAlpha *= fa; ctx.fillStyle = col; ctx.fill(); ctx.restore();
    }
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the logic diagram
      panel(ctx, 24, 50, 544, 422, { title: 'A = M(T, (u_{1}, .., u_{n}), (v_{1}, .., v_{n})) is n×n', color: K.T });
      const top = 110, h1 = 214, h2 = 314, bot = 416;
      const ea = p.a, ec = p.bc, er = p.rr, ed = p.de;
      // edges
      const eg = (on, col) => (on > 0.5 ? col : C.GREY_D);
      iff(ctx, 116, top, 296, h1, eg(ea, K.v), 22);
      iff(ctx, 296, top, 296, h1, eg(ec, K.w), 20);
      iff(ctx, 476, top, 296, h1, eg(ec, K.w), 22);
      iff(ctx, 296, h1, 296, h2, eg(er, K.s), 20);
      iff(ctx, 296, h2, 176, bot, eg(ed, K.phi), 22);
      iff(ctx, 296, h2, 416, bot, eg(ed, K.phi), 22);
      fade(ctx, 0.4 + 0.6 * ea, () => tx(ctx, '3.15, 3.21', 170, 168, { size: 13, font: 'sans', color: K.v, align: 'right' }));
      fade(ctx, 0.4 + 0.6 * ec, () => tx(ctx, '2.38, 2.42', 402, 168, { size: 13, font: 'sans', color: K.w, align: 'left' }));
      fade(ctx, 0.4 + 0.6 * er, () => tx(ctx, '3.57: column rank = row rank', 312, 264, { size: 13.5, font: 'sans', color: K.s, align: 'left' }));
      fade(ctx, 0.4 + 0.6 * ed, () => tx(ctx, '2.42, 2.38', 200, 352, { size: 13, font: 'sans', color: K.phi, align: 'right' }));
      // nodes
      node(ctx, 116, top, 160, '(a) T injective', K.v, ea);
      node(ctx, 296, top, 176, '(b) columns independent', K.w, ec);
      node(ctx, 476, top, 160, '(c) columns span F^{n,1}', K.w, ec);
      node(ctx, 296, h1, 190, 'column rank A = n', K.s, Math.max(p.st, ea, ec, er));
      node(ctx, 296, h2, 170, 'row rank A = n', K.s, er);
      node(ctx, 176, bot, 172, '(d) rows span F^{1,n}', K.phi, ed);
      node(ctx, 416, bot, 190, '(e) rows independent', K.phi, ed);
      // side notes
      fade(ctx, p.st * (1 - ea), () => {
        tx(ctx, 'dim range T', 110, 206, { size: 14, color: K.w });
        tx(ctx, '= column rank A', 110, 228, { size: 14, color: K.w });
      });
      fade(ctx, ea, () => {
        tx(ctx, 'null T = {0}', 110, 206, { size: 14, color: K.bad });
        tx(ctx, '⇔ dim range T = n', 110, 228, { size: 14, color: K.w });
      });
      fade(ctx, ec, () => {
        tx(ctx, 'n columns', 480, 206, { size: 14, font: 'sans', color: K.w });
        tx(ctx, 'in F^{n,1}, dim n', 480, 228, { size: 14, color: K.w });
      });
      fade(ctx, ed, () => {
        tx(ctx, 'n rows in F^{1,n},', 480, 306, { size: 14, color: K.phi });
        tx(ctx, 'dim n', 480, 328, { size: 14, font: 'sans', color: K.phi });
      });
      // ---- right: the example A = [[2, 1], [0, 1]] with n = 2
      panel(ctx, 584, 50, 352, 205, { title: 'columns of A in F^{2,1}', color: K.w });
      panel(ctx, 584, 263, 352, 209, { title: 'rows of A in F^{1,2}', color: K.phi });
      const cOn = 0.55 + 0.45 * Math.max(p.st, ea, ec) * (1 - 0.5 * ed), rOn = 0.45 + 0.55 * Math.max(er, ed);
      fade(ctx, cOn, () => {
        PC.draw(ctx);
        fade(ctx, ec, () => para(ctx, PC, [2, 0], [1, 1], K.w, 0.22));
        const o = [PC.X(0), PC.Y(0)];
        vec(ctx, ...o, PC.X(2), PC.Y(0), K.w, { width: 3 }); tx(ctx, '(2, 0)', PC.X(2), PC.Y(0) + 16, { size: 13.5, color: K.w });
        vec(ctx, ...o, PC.X(1), PC.Y(1), K.w, { width: 3 }); tx(ctx, '(1, 1)', PC.X(1) - 8, PC.Y(1) - 4, { size: 13.5, color: K.w, align: 'right' });
        matrix(ctx, 846, 96, [['2', '1'], ['0', '1']], { cw: 34, ch: 28, size: 15.5, bg: () => K.w });
        tx(ctx, 'A', 880, 172, { size: 15, color: K.T });
        fade(ctx, ec, () => tx(ctx, 'area 2 ≠ 0', 880, 204, { size: 13.5, font: 'sans', color: K.w }));
        fade(ctx, ec, () => tx(ctx, 'basis', 880, 226, { size: 13.5, font: 'sans', color: K.w }));
      });
      fade(ctx, rOn, () => {
        PR.draw(ctx);
        fade(ctx, ed, () => para(ctx, PR, [2, 1], [0, 1], K.phi, 0.25));
        const o = [PR.X(0), PR.Y(0)];
        vec(ctx, ...o, PR.X(2), PR.Y(1), K.phi, { width: 3 }); tx(ctx, '(2, 1)', PR.X(2) + 8, PR.Y(1), { size: 13.5, color: K.phi, align: 'left' });
        vec(ctx, ...o, PR.X(0), PR.Y(1), K.phi, { width: 3 }); tx(ctx, '(0, 1)', PR.X(0) - 8, PR.Y(1), { size: 13.5, color: K.phi, align: 'right' });
        matrix(ctx, 846, 310, [['2', '1'], ['0', '1']], { cw: 34, ch: 28, size: 15.5, bg: () => K.phi });
        tx(ctx, 'A', 880, 386, { size: 15, color: K.T });
        fade(ctx, er, () => tx(ctx, 'row rank 2', 880, 418, { size: 13.5, font: 'sans', color: K.s }));
        fade(ctx, ed, () => tx(ctx, 'basis', 880, 440, { size: 13.5, font: 'sans', color: K.phi }));
      });
    }, { st: 1, a: 0, bc: 0, rr: 0, de: 0 });
    const n = F.note(s, 'Bridge: dim range T = column rank(A), as the coordinate map V → F^{n,1} sends range T onto span(cols).');
    s.step('3C.17 Setup: dim V = n, bases u<sub>1</sub>, …, u<sub>n</sub> and v<sub>1</sub>, …, v<sub>n</sub> of V, A = M(T, (u<sub>1</sub>, …, u<sub>n</sub>), (v<sub>1</sub>, …, v<sub>n</sub>)) is n-by-n.', t => {
      F.say(t, n, 'Bridge: dim range T = column rank(A), as the coordinate map V → F^{n,1} sends range T onto span(cols).');
    });
    s.step('3C.17 (a) ⇔ col rank(A) = n: T injective ⇔ dim null T = 0 (3.15) ⇔ dim range T = n (3.21).', t => {
      t.to(L, { a: 1 }, { dur: 1.0 });
      F.say(t, n, 'Which holds iff column rank(A) = n.');
    });
    s.step('3C.17 (b) ⇔ (c) ⇔ col rank(A) = n: A has n columns in F<sup>n,1</sup>, and dim F<sup>n,1</sup> = n (3.40).', t => {
      t.to(L, { bc: 1 }, { dur: 1.0 });
      F.say(t, n, 'By 2.38 & 2.42, a length-n list in an n-dim space is independent ⇔ basis ⇔ spanning (col rank n).');
    });
    s.step('3C.17 Invoke Theorem 3.57 (column rank equals row rank): col rank(A) = n ⇔ row rank(A) = n.', t => {
      t.to(L, { rr: 1 }, { dur: 1.0 });
      F.say(t, n, 'Connects column statements (b),(c) directly to row statements (d),(e).');
    });
    s.step('3C.17 (d) ⇔ (e) ⇔ row rank(A) = n: A has n rows in F<sup>1,n</sup>, and dim F<sup>1,n</sup> = n (3.40)', t => {
      t.to(L, { de: 1 }, { dur: 1.0 });
      F.say(t, n, 'By 2.42 & 2.38, a length-n list in F^{1,n} spans F^{1,n} ⇔ basis ⇔ independent (row rank n).');
    });
    s.done();
  })();
})();
