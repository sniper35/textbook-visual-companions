/* Axler, Linear Algebra Done Right 4e, ch08 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, matrix, fade, clamp, lerp, bow, slots } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/dim green, subspace purple,
  // eigenvalue pink, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, f: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Every scene animates one prop st = 0, 1, .., 4 (the step index). W(p, k) is 1 only at step k,
  // R(p, a, b) is 1 for steps a..b, G(p, k) switches on at step k and stays on.
  const W = (p, k) => clamp(1 - Math.abs(p.st - k));
  const R = (p, a, b) => clamp(Math.min(p.st - a + 1, b + 1 - p.st));
  const G = (p, k) => clamp(p.st - k + 1);

  const head = (ctx, str, x, y, color) => tx(ctx, str, x, y, { size: 15, font: 'sans', color: color || C.GREY_A, bold: true });
  const sans = (ctx, str, x, y, color, o = {}) => tx(ctx, str, x, y, Object.assign({ size: 14, font: 'sans', color: color || C.GREY_B }, o));
  const mt = (ctx, str, x, y, color, o = {}) => tx(ctx, str, x, y, Object.assign({ size: 15, color: color || C.GREY_A }, o));
  // Lines of text, one per row: [text, color, size, font].
  function rows(ctx, arr, x, y0, o = {}) {
    const lh = o.lh ?? 28;
    arr.forEach((r, i) => {
      if (!r) return;
      tx(ctx, r[0], x, y0 + i * lh, { size: r[2] || 15, color: r[1] || C.GREY_A, font: r[3] || 'math', align: o.align || 'center' });
    });
  }
  const LP = (ctx, color) => panel(ctx, 30, 52, 440, 420, { color: color || C.GREY_D });
  const RP = (ctx, color) => panel(ctx, 490, 52, 440, 420, { color: color || C.GREY_D });
  const lx = 250, rx = 710;
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  function clipBox(ctx, x, y, w, h, fn) { ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip(); fn(); ctx.restore(); }
  function fillPoly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    if (o.stroke !== false) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  }
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.2; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore();
    if (o.stroke) { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.5; ctx.setLineDash(o.dash || []); ctx.strokeRect(x, y, w, h); ctx.restore(); }
  }

  // ---- a linear picture of R^3 (the real points of C^3): e_1 toward the viewer, e_2 right, e_3 up.
  function view3(ox, oy, k) {
    return (x, y, z) => [ox + k * (-0.5 * x + y), oy + k * (0.36 * x - z)];
  }
  // A general linear picture: column k of M is where e_k goes (stage units per unit length / k).
  function view3m(ox, oy, k, M) {
    return (x, y, z) => [ox + k * (M[0][0] * x + M[0][1] * y + M[0][2] * z), oy + k * (M[1][0] * x + M[1][1] * y + M[1][2] * z)];
  }
  // The view used for Example 8.24, where (10, 2, 1) is close to e_1: e_1 is foreshortened so the two separate.
  const view824 = (ox, oy, k) => view3m(ox, oy, k, [[-0.129, 1, 0], [0.153, 0, -1]]);
  const V3 = (ctx, Pj, a, b, color, o) => vec(ctx, ...Pj(...a), ...Pj(...b), color, o);
  const S3 = (ctx, Pj, a, b, color, o) => seg(ctx, ...Pj(...a), ...Pj(...b), color, o);
  const T3 = (ctx, Pj, at, str, color, dx = 0, dy = 0, o = {}) => { const [x, y] = Pj(...at); tx(ctx, str, x + dx, y + dy, Object.assign({ size: 14.5, color }, o)); };
  const D3 = (ctx, Pj, at, color, r = 5, o) => { const [x, y] = Pj(...at); dot(ctx, x, y, color, r, o); };
  const add = (a, b, s = 1) => a.map((c, i) => c + s * b[i]);
  const mul = (a, s) => a.map(c => c * s);
  // The parallelogram c + s u + t v, |s|, |t| <= 1.
  function patch(ctx, Pj, c, u, v, color, o = {}) {
    const pts = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([s, t]) => Pj(...add(add(c, u, s), v, t)));
    fillPoly(ctx, pts, color, o);
  }
  // A line through the origin along d, from t0 d to t1 d.
  const line3 = (ctx, Pj, d, t0, t1, color, o) => S3(ctx, Pj, mul(d, t0), mul(d, t1), color, o);
  function axes3(ctx, Pj, r, o = {}) {
    const [x0, x1, y0, y1, z0, z1] = r;
    S3(ctx, Pj, [x0, 0, 0], [x1, 0, 0], C.GREY_D, { width: 1.3 });
    S3(ctx, Pj, [0, y0, 0], [0, y1, 0], C.GREY_D, { width: 1.3 });
    S3(ctx, Pj, [0, 0, z0], [0, 0, z1], C.GREY_D, { width: 1.3 });
    if (o.labels !== false) {
      T3(ctx, Pj, [x1, 0, 0], 'z_{1}', C.GREY_C, -12, 4, { size: 14 });
      T3(ctx, Pj, [0, y1, 0], 'z_{2}', C.GREY_C, 6, -12, { size: 14 });
      if (o.z3) T3(ctx, Pj, [0, 0, z1], 'z_{3}', C.GREY_C, 14, 6, { size: 14 });
    }
  }
  // A bar chart of dim null A^k for k = k0, k0 + 1, ..: bars of width bw from x0, bottom yb, hu per dimension,
  // with the ceiling dim V = n.
  function stair(ctx, x0, yb, dims, o = {}) {
    const bw = o.bw ?? 58, hu = o.hu ?? 40, n = o.n ?? 3, k0 = o.k0 ?? 0, col = o.color || K.bad, u = o.u ?? 1;
    const xe = x0 + dims.length * bw;
    seg(ctx, x0 - 6, yb, xe + 4, yb, C.GREY_C, { width: 1.3 });
    if (o.ceil !== false) {
      seg(ctx, x0 - 6, yb - n * hu, xe + 4, yb - n * hu, K.s, { dash: [6, 4], width: 1.6 });
      sans(ctx, 'dim V = ' + n, xe + 10, yb - n * hu, K.s, { align: 'left', size: 13.5 });
    }
    dims.forEach((d, i) => {
      const x = x0 + i * bw + 8, w = bw - 16, h = d * hu * u;
      if (d > 0) box(ctx, x, yb - h, w, h, (o.colors && o.colors[i]) || col, { fa: 0.35, stroke: true });
      mt(ctx, String(d), x + w / 2, yb - h - 12, (o.colors && o.colors[i]) || col, { size: 14.5 });
      mt(ctx, o.lab ? o.lab(i + k0) : 'T^{' + (i + k0) + '}', x + w / 2, yb + 16, C.GREY_B, { size: 14 });
    });
    if (o.title) sans(ctx, o.title, (x0 + xe) / 2, yb + 40, o.tcol || C.GREY_B, { size: 13.5 });
  }
  // A chain v -> Av -> A^2 v -> .. drawn as columns of slots joined by arrows.
  function chain(ctx, x, y, cols, o = {}) {
    const cw = o.cw ?? 40, ch = o.ch ?? 26, gap = o.gap ?? 66, w = o.w ?? cw;
    let cx = x;
    cols.forEach((c, i) => {
      const col = c.color || K.v;
      if (c.vals) c.vals.forEach((v, r) => slots(ctx, cx, y + r * (ch + 4), [v], { cw: w, ch, size: 14, color: col, textColor: col }));
      else mt(ctx, c.zero || '0', cx + w / 2, y + 1.5 * (ch + 4), K.bad, { size: 20 });
      if (c.lab) tx(ctx, c.lab, cx + w / 2, y - 16, { size: 14.5, color: col });
      if (i < cols.length - 1) {
        const ax = cx + w + 8, ay = y + 1.5 * (ch + 4) - 2;
        if (o.rev) vec(ctx, ax + gap - 18, ay, ax, ay, o.map || K.T, { width: 2.2, head: 9, u: o.u ?? 1 });
        else vec(ctx, ax, ay, ax + gap - 18, ay, o.map || K.T, { width: 2.2, head: 9, u: o.u ?? 1 });
        if (o.mlab) tx(ctx, o.mlab, ax + (gap - 18) / 2, ay - 14, { size: 14, color: o.map || K.T });
      }
      cx += w + gap;
    });
  }
  const sq = ['0', '0', '0'];

  // ---------------------------------------------------------------- Scene 1: 8.1-8.6
  (function () {
    if (!document.getElementById('s-null-chain-and-direct-sum-801-806')) return;
    const s = new Scene('#s-null-chain-and-direct-sum-801-806');
    F.title(s, 'Sections 8.1-8.6: the chain null T ⊆ null T^{2} ⊆ .. stops growing, and V splits as null T^{n} plus range T^{n}');
    // Example 8.6: T(z_1, z_2, z_3) = (4z_2, 0, 5z_3); null T = span(e_1), null T^2 = null T^3 = {z_3 = 0}.
    const PL = view3(270, 290, 56), P4 = view3(262, 300, 46), PR = view3(724, 300, 46);
    const AX = [-0.8, 4.5, -1.4, 2.9, -1.2, 3];
    // the plane {z_3 = 0} and the line span(e_3) in a view
    const plane12 = (ctx, Pj, color, a = 1) => fade(ctx, a, () => patch(ctx, Pj, [1.7, 0.55, 0], [2.5, 0, 0], [0, 1.95, 0], color, { fa: 0.16 }));
    const plane13 = (ctx, Pj, color, a = 1) => fade(ctx, a, () => patch(ctx, Pj, [1.7, 0, 1.0], [2.5, 0, 0], [0, 0, 1.6], color, { fa: 0.16 }));
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- left, steps 0-1: the chain for T, e_2 -> 4e_1 -> 0
      fade(ctx, R(p, 0, 1), () => {
        head(ctx, 'T(z_{1}, z_{2}, z_{3}) = (4z_{2}, 0, 5z_{3})', lx, 76, K.T);
        axes3(ctx, PL, AX);
        plane12(ctx, PL, K.U);
        line3(ctx, PL, [1, 0, 0], -0.8, 4.5, K.bad, { width: 3 });
        line3(ctx, PL, [0, 0, 1], 0, 3, K.w, { width: 2, dash: [6, 4] });
        V3(ctx, PL, [0, 0, 0], [0, 1, 0], K.v, { width: 3.2 });
        T3(ctx, PL, [0, 1, 0], 'e_{2}', K.v, 4, -14);
        bow(ctx, ...PL(0, 1, 0), ...PL(4, 0, 0), K.T, { bend: -34 });
        T3(ctx, PL, [2.2, 0.8, 0], 'T', K.T, 6, 24, { size: 16 });
        bow(ctx, ...PL(4, 0, 0), ...PL(0, 0, 0), K.T, { bend: -40, dash: [5, 4] });
        T3(ctx, PL, [2.0, -0.2, 0], 'T', K.T, -12, -26, { size: 16 });
        dot(ctx, ...PL(4, 0, 0), K.T, 6);
        T3(ctx, PL, [4, 0, 0], 'Te_{2} = 4e_{1}', K.T, -12, -12, { align: 'right' });
        dot(ctx, ...PL(0, 0, 0), K.hi, 5);
        T3(ctx, PL, [0, 0, 0], '0', K.hi, 10, 12, { size: 15 });
        mt(ctx, 'e_{2} ↦ 4e_{1} ↦ 0,   e_{3} ↦ 5e_{3} ↦ 25e_{3} ↦ ..', lx, 102, C.GREY_A, { size: 14.5 });
        mt(ctx, 'null T^{2} = null T^{3} = {z_{3} = 0}', 232, 398, K.U, { size: 14, align: 'left' });
        mt(ctx, 'null T = span(e_{1})', 130, 398, K.bad, { size: 14 });
        T3(ctx, PL, [0, 0, 3], 'T^{k}e_{3} = 5^{k}e_{3} ≠ 0', K.w, -10, 2, { align: 'right', size: 14 });
        sans(ctx, 'real points of C^{3} drawn', 456, 452, C.GREY_C, { size: 13, align: 'right' });
      });
      // ---- right, steps 0-1: dim null T^k
      fade(ctx, R(p, 0, 1), () => {
        head(ctx, 'dim null T^{k} climbs, then stops', rx, 76);
        stair(ctx, 548, 262, [0, 1, 2, 2, 2], { hu: 46, colors: [K.bad, K.bad, K.U, K.U, K.U] });
        fade(ctx, W(p, 0), () => {
          ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 1.8; ctx.strokeRect(548 + 2 * 58 + 2, 262 - 2 * 46 - 26, 3 * 58 - 4, 2 * 46 + 30); ctx.restore();
          sans(ctx, 'null T^{2} = null T^{3}: equal from m = 2 on', rx, 300, K.hi, { size: 13.5 });
          rows(ctx, [
            ['T^{k}u = 0  ⇒  T^{k+1}u = T(0) = 0', K.v],
            ['u ∈ null T^{m+2}  ⇒  T^{m+1}(Tu) = 0', C.GREY_A],
            ['⇒  Tu ∈ null T^{m+1} = null T^{m}', C.GREY_A],
            ['⇒  T^{m}(Tu) = 0  ⇒  u ∈ null T^{m+1}', K.hi]], rx, 342, { lh: 30 });
        });
        fade(ctx, W(p, 1), () => {
          // worst case: the shift (z_1, z_2, z_3) -> (z_2, z_3, 0) climbs 0, 1, 2, 3
          [0, 1, 2, 3, 3].forEach((d, i) => {
            const x = 548 + i * 58 + 8, h = d * 46;
            if (d) { ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]); ctx.strokeRect(x - 3, 262 - h, 48, h); ctx.restore(); }
          });
          sans(ctx, 'dashed: shift (z_{2}, z_{3}, 0), dims 0, 1, 2, 3', rx, 300, K.s, { size: 13.5 });
          rows(ctx, [
            ['{0} ⊊ null T ⊊ .. ⊊ null T^{m}', K.bad],
            ['each ⊊ adds at least 1 to the dimension', C.GREY_B, 14, 'sans'],
            ['m ≤ dim null T^{m} ≤ dim V = n', K.s],
            ['so the chain is constant from T^{n} on', K.hi, 14, 'sans']], rx, 342, { lh: 30 });
        });
      });
      // ---- left, steps 2-3: null T^3 and range T^3 meet only at 0
      fade(ctx, R(p, 2, 3), () => {
        head(ctx, 'n = dim V = 3: the two subspaces meet only in 0', lx, 76);
        mt(ctx, 'null T^{3} ∩ range T^{3} = {0}', lx, 104, K.hi);
        axes3(ctx, PL, AX);
        plane12(ctx, PL, K.U);
        line3(ctx, PL, [0, 0, 1], -1.2, 3, K.w, { width: 3.2 });
        T3(ctx, PL, [4.2, 2.5, 0], 'null T^{3} = {(z_{1}, z_{2}, 0)}', K.U, -50, 24, { size: 14 });
        T3(ctx, PL, [0, 0, 3], 'range T^{3} = {(0, 0, z_{3})}', K.w, 10, 0, { align: 'left', size: 14 });
        dot(ctx, ...PL(0, 0, 0), K.hi, 7);
        fade(ctx, W(p, 2), () => T3(ctx, PL, [0, 0, 0], 'the only common point', K.hi, -12, 2, { align: 'right', size: 14 }));
        fade(ctx, W(p, 3), () => {
          const v = [2, 1.6, 1.8], a = [2, 1.6, 0], b = [0, 0, 1.8];
          S3(ctx, PL, a, v, K.w, { dash: [5, 4], width: 1.5 });
          S3(ctx, PL, b, v, K.U, { dash: [5, 4], width: 1.5 });
          V3(ctx, PL, [0, 0, 0], a, K.U, { width: 3 });
          V3(ctx, PL, [0, 0, 0], b, K.w, { width: 3 });
          V3(ctx, PL, [0, 0, 0], v, K.v, { width: 3.4 });
          T3(ctx, PL, v, 'v = (2, 1.6, 1.8)', K.v, 8, -12, { align: 'left' });
          T3(ctx, PL, a, '(2, 1.6, 0)', K.U, 6, 18, { align: 'left' });
          T3(ctx, PL, b, '(0, 0, 1.8)', K.w, -10, 0, { align: 'right' });
        });
      });
      // ---- right, step 2: the proof of 8.4(a)
      fade(ctx, W(p, 2), () => {
        head(ctx, 'why the intersection is {0}', rx, 76);
        rows(ctx, [
          ['v ∈ null T^{n} ∩ range T^{n}', K.hi],
          ['v = T^{n}u  for some u ∈ V', K.w],
          ['T^{2n}u = T^{n}(T^{n}u) = T^{n}v = 0', K.bad],
          ['u ∈ null T^{2n} = null T^{n}   (8.3)', K.U],
          ['v = T^{n}u = 0', K.hi, 17]], rx, 128, { lh: 36 });
        sans(ctx, 'in the example: (z_{1}, z_{2}, 0) = (0, 0, z_{3}) forces v = 0', rx, 330, C.GREY_B);
        mt(ctx, 'M(T^{3}) = ', 660, 400, K.T, { align: 'right' });
        matrix(ctx, 668, 370, [['0', '0', '0'], ['0', '0', '0'], ['0', '0', '125']], { cw: 44, ch: 22, color: (r, c) => (r === 2 && c === 2 ? K.w : C.GREY_B) });
      });
      // ---- right, step 3: the dimension count
      fade(ctx, W(p, 3), () => {
        head(ctx, 'Fundamental Theorem (3.21) for T^{n}', rx, 76);
        const x0 = 560, y = 150, u = 100;
        box(ctx, x0, y, 2 * u, 40, K.U, { fa: 0.35, stroke: true });
        box(ctx, x0 + 2 * u, y, u, 40, K.w, { fa: 0.35, stroke: true });
        mt(ctx, 'dim null T^{3} = 2', x0 + u, y + 20, K.U, { size: 14.5 });
        mt(ctx, '1', x0 + 2.5 * u, y + 20, K.w);
        mt(ctx, 'dim range T^{3}', x0 + 2.5 * u, y + 58, K.w, { size: 14 });
        seg(ctx, x0, y + 86, x0 + 3 * u, y + 86, K.s, { width: 2 });
        seg(ctx, x0, y + 78, x0, y + 94, K.s, { width: 2 }); seg(ctx, x0 + 3 * u, y + 78, x0 + 3 * u, y + 94, K.s, { width: 2 });
        mt(ctx, 'dim V = 3', x0 + 1.5 * u, y + 108, K.s);
        rows(ctx, [
          ['intersection {0}: the sum is direct', C.GREY_B, 14, 'sans'],
          ['dim(null T^{n} ⊕ range T^{n}) = dim V', K.s],
          ['V = null T^{n} ⊕ range T^{n}', K.hi, 17],
          ['v = (2, 1.6, 0) + (0, 0, 1.8)', K.v]], rx, 312, { lh: 34 });
      });
      // ---- step 4: power 1 against power 3
      fade(ctx, W(p, 4), () => {
        head(ctx, 'power 1: null T lies inside range T', lx, 76, K.bad);
        mt(ctx, 'null T ∩ range T = null T ≠ {0}', lx, 106, K.bad);
        axes3(ctx, P4, AX);
        plane13(ctx, P4, K.w);
        line3(ctx, P4, [1, 0, 0], -0.8, 4.5, K.bad, { width: 3.4 });
        T3(ctx, P4, [-0.8, 0, 2.6], 'range T = {(z_{1}, 0, z_{3})}', K.w, 8, -12, { align: 'left', size: 14 });
        T3(ctx, P4, [4.5, 0, 0], 'null T = span((1, 0, 0))', K.bad, 40, 40, { size: 14 });
        sans(ctx, 'so C^{3} is not null T plus range T', lx, 452, C.GREY_B);
        head(ctx, 'power 3: the split works', rx, 76, K.s);
        mt(ctx, 'C^{3} = null T^{3} ⊕ range T^{3}', rx, 106, K.s);
        axes3(ctx, PR, AX);
        plane12(ctx, PR, K.U);
        line3(ctx, PR, [0, 0, 1], -1.2, 3, K.w, { width: 3.2 });
        dot(ctx, ...PR(0, 0, 0), K.hi, 6);
        T3(ctx, PR, [4.2, 2.5, 0], 'null T^{3} = {(z_{1}, z_{2}, 0)}', K.U, -50, 24, { size: 14 });
        T3(ctx, PR, [0, 0, 3], 'range T^{3} = {(0, 0, z_{3})}', K.w, 10, 0, { align: 'left', size: 14 });
        sans(ctx, 'T^{3}(z_{1}, z_{2}, z_{3}) = (0, 0, 125z_{3})', rx, 452, C.GREY_B);
      });
    }, { st: 0 });
    const n = F.note(s, 'If u ∈ null T^{m+2}, then T^{m+1}(Tu) = 0 ⇒ Tu in null T^{m+1} = null T^{m} ⇒ u ∈ null T^{m+1}.');
    s.step('8.1-8.2 T<sup>k</sup> u = 0 ⇒ T<sup>k+1</sup> u = T(0) = 0, so null T<sup>k</sup> ≤ null T<sup>k+1</sup>; suppose null T<sup>m</sup> = null T<sup>m+1</sup> for some m.', t => {
      F.say(t, n, 'If u ∈ null T^{m+2}, then T^{m+1}(Tu) = 0 ⇒ Tu in null T^{m+1} = null T^{m} ⇒ u ∈ null T^{m+1}.');
    });
    s.step('8.3 Suppose stabilization has not yet occurred at step m: {0} ≠ null T<sup>1</sup> ≠ … ≠ null T<sup>m</sup>', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Each strict subspace inclusion increases dimension by ≥ 1, so m ≤ dim null T^{m} ≤ dim V.');
    });
    s.step('8.4 Proof that null T<sup>n</sup> ∩ range T<sup>n</sup> = {0} (n = dim V): let v ∈ null T<sup>n</sup> ∩ range T<sup>n</sup>, so v = T<sup>n</sup> u for some u ∈ V.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Then T^{2n} u = T^{n} v = 0 ⇒ u ∈ null T^{2n} = null T^{n} (by 8.3) ⇒ v = T^{n} u = 0.');
    });
    s.step('8.4 Combine null T<sup>n</sup> ∩ range T<sup>n</sup> = {0} with the Fundamental Theorem dim null T<sup>n</sup> + dim range T<sup>n</sup> = dim V:', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'dim(null T^{n} ⊕ range T^{n}) = dim V ⇒ V = null T^{dim V} ⊕ range T^{dim V}.');
    });
    s.step('8.6 Worked 3D example T(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>) = (4z<sub>2</sub>, 0, 5z<sub>3</sub>): null T = span((1,0,0)) overlaps range T = {(z<sub>1</sub>, 0, z<sub>3</sub>)}, so C<sup>3</sup> is not null T ⊕ range T.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'At power n = 3: null T^{3} = {(z_{1}, z_{2}, 0)} and range T^{3} = {(0, 0, z_{3})}, so C^{3} = null T^{3} ⊕ range T^{3}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 8.8-8.18
  (function () {
    if (!document.getElementById('s-gen-eigenvectors-and-nilpotent-808-818')) return;
    const s = new Scene('#s-gen-eigenvectors-and-nilpotent-808-818');
    F.title(s, 'Sections 8.8-8.18: generalized eigenvectors, their independence, and nilpotent operators');
    // T = M^{-1}.. of Example 8.24: M(T) = [[6, 3, 4], [0, 6, 2], [0, 0, 7]], eigenvalues 6 and 7.
    const PA = view824(250, 250, 90);
    // Example 8.15(b): N = [[-3, 9, 0], [-7, 9, 6], [4, 0, -6]], N^3 = 0.
    const PN = view3m(196, 334, 45, [[0.5, 1, 0], [-0.36, 0, -1]]);   // e_1 points into the page here
    const Gp = (ctx, Pj) => patch(ctx, Pj, [0.8, 0.35, 0], [3.8, 0, 0], [0, 1.55, 0], K.U, { fa: 0.14 });
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- left, steps 0-2: C^3 for T of Example 8.24
      fade(ctx, R(p, 0, 2), () => {
        head(ctx, 'M(T) = [[6, 3, 4], [0, 6, 2], [0, 0, 7]]', lx, 76, K.T);
        axes3(ctx, PA, [-3, 4.6, -1.5, 2.25, -1, 1.7]);
        Gp(ctx, PA);
        line3(ctx, PA, [10, 2, 1], -0.35, 0, K.w, { width: 2, dash: [5, 4] });
        line3(ctx, PA, [10, 2, 1], 0, 1.4, K.w, { width: 2.4 });
        S3(ctx, PA, [10, 2, 1], [10, 2, 0], K.w, { width: 1.4, dash: [3, 3] });
        S3(ctx, PA, [0, 0, 0], [10, 2, 0], K.U, { width: 1.2, dash: [3, 4] });
        dot(ctx, ...PA(10, 2, 0), K.w, 3);
        mt(ctx, 'null(T - 6I)^{3} = {z_{3} = 0}', 456, 172, K.U, { size: 14, align: 'right' });
        mt(ctx, 'U = range(T - 6I)^{3} = span((10, 2, 1))', 50, 452, K.w, { size: 14, align: 'left' });
        fade(ctx, W(p, 0), () => {
          V3(ctx, PA, [0, 0, 0], [10, 2, 1], K.w, { width: 3.2 });
          mt(ctx, 'T(10, 2, 1) = (70, 14, 7) = 7(10, 2, 1)', 50, 428, K.w, { size: 14, align: 'left' });
          dot(ctx, ...PA(0, 0, 0), K.hi, 5);
          sans(ctx, 'U is invariant: T maps U into U', lx, 106, K.w, { size: 13.5 });
        });
        fade(ctx, R(p, 1, 2), () => {
          V3(ctx, PA, [0, 0, 0], [10, 2, 1], K.v, { width: 3 });
          T3(ctx, PA, [10, 2, 1], 'v_{2} = (10, 2, 1)', K.v, 10, -14, { align: 'left' });
          V3(ctx, PA, [0, 0, 0], [0, 1, 0], K.v, { width: 3.2 });
          T3(ctx, PA, [0, 1, 0], 'v_{1} = e_{2}', K.v, 6, -16);
        });
        fade(ctx, W(p, 1), () => {
          V3(ctx, PA, [0, 0, 0], [3, 0, 0], K.e, { width: 3.2 });
          T3(ctx, PA, [3, 0, 0], 'w = (3, 0, 0)', K.e, -14, -4, { align: 'right', size: 14 });
          bow(ctx, ...PA(0, 1, 0), ...PA(3, 0, 0), K.T, { bend: 30, dash: [5, 4] });
          sans(ctx, 'v_{1} is a generalized eigenvector for 6, v_{2} an eigenvector for 7', lx, 106, C.GREY_B, { size: 13.5 });
        });
        fade(ctx, W(p, 2), () => {
          V3(ctx, PA, [0, 0, 0], [-3, 0, 0], K.hi, { width: 3.4 });
          T3(ctx, PA, [-3, 0, 0], 'Pv_{1} = -w', K.hi, 8, -14, { align: 'left' });
          bow(ctx, ...PA(0, 1, 0), ...PA(-3, 0, 0), K.T, { bend: 26, dash: [5, 4] });
          cross(ctx, ...PA(10, 2, 1), 9, K.bad);
          T3(ctx, PA, [10, 2, 1], 'Pv_{2} = 0', K.bad, -16, 12, { align: 'right' });
          sans(ctx, 'P = (T - 6I)(T - 7I)^{3} kills v_{2}, not v_{1}', lx, 106, K.hi, { size: 13.5 });
        });
      });
      // ---- right, step 0: 8.4 applied to T - 6I
      fade(ctx, W(p, 0), () => {
        head(ctx, '8.4 for T - 6I, with n = dim V = 3', rx, 76);
        mt(ctx, 'M((T - 6I)^{3}) =', 650, 140, K.T, { align: 'right' });
        matrix(ctx, 658, 104, [['0', '0', '10'], ['0', '0', '2'], ['0', '0', '1']], { cw: 40, ch: 24, color: (r, c) => (c === 2 ? K.w : C.GREY_B), bg: (r, c) => (c === 2 ? K.w : null) });
        rows(ctx, [
          ['null(T - 6I)^{3} = {(z_{1}, z_{2}, 0)}', K.U],
          ['U = range(T - 6I)^{3} = span((10, 2, 1))', K.w],
          ['V = null(T - 6I)^{3} ⊕ U', K.hi, 16],
          ['T commutes with (T - 6I)^{3}, so TU ⊆ U', C.GREY_A, 14],
          ['dim U = 1 < 3: induction on T|_{U}', K.s],
          ['every nonzero (z_{1}, z_{2}, 0) is a gen. eigvec for 6', C.GREY_B, 13.5, 'sans']], rx, 216, { lh: 36 });
      });
      // ---- right, step 1: the chain of v_1 and the top vector w
      fade(ctx, W(p, 1), () => {
        head(ctx, 'the chain of v_{1} under T - 6I', rx, 76);
        chain(ctx, 540, 120, [{ lab: 'v_{1}', vals: ['0', '1', '0'] }, { lab: 'w', vals: ['3', '0', '0'], color: K.e }, {}], { mlab: 'T - 6I', gap: 80 });
        rows(ctx, [
          ['k = 1 is the largest j with (T - 6I)^{j}v_{1} ≠ 0', C.GREY_A, 14],
          ['w = (T - 6I)v_{1} = (3, 0, 0)', K.e],
          ['Tw = (18, 0, 0) = 6w', K.e],
          ['suppose  a_{1}v_{1} + a_{2}v_{2} = 0', K.hi, 16]], rx, 284, { lh: 38 });
      });
      // ---- right, step 2: the commuting product
      fade(ctx, W(p, 2), () => {
        head(ctx, 'apply P = (T - λ_{1}I)^{k}(T - λ_{2}I)^{n}', rx, 76);
        rows(ctx, [
          ['here k = 1, n = 3:  P = (T - 6I)(T - 7I)^{3}', K.T],
          ['Pv_{2} = (T - 6I)(T - 7I)^{2}(T - 7I)v_{2} = 0', K.bad],
          ['Pv_{1} = (T - 7I)^{3}w = (6 - 7)^{3}w', K.hi],
          ['= -w = (-3, 0, 0) ≠ 0', K.hi],
          ['0 = P(a_{1}v_{1} + a_{2}v_{2}) = -a_{1}w', C.GREY_A],
          ['so a_{1} = 0, and then a_{2}v_{2} = 0 gives a_{2} = 0', K.s]], rx, 124, { lh: 40 });
        sans(ctx, 'checked numerically: P(0, 1, 0) = (-3, 0, 0), P(10, 2, 1) = 0', rx, 446, C.GREY_C, { size: 13 });
      });
      // ---- step 3: the nilpotent matrix of 8.15(b)
      fade(ctx, W(p, 3), () => {
        head(ctx, 'a chain under N ends at 0 after 3 steps', lx, 76);
        chain(ctx, 58, 128, [{ lab: 'v = e_{1}', vals: ['1', '0', '0'] }, { lab: 'Nv', vals: ['-3', '-7', '4'] }, { lab: 'N^{2}v', vals: ['-54', '-18', '-36'], color: K.bad }, { zero: '0' }], { mlab: 'N', gap: 56, w: 44 });
        stair(ctx, 120, 400, [1, 2, 3], { k0: 1, hu: 36, bw: 70, lab: k => 'N^{' + k + '}', colors: [K.bad, K.U, K.s], title: 'dim null N^{k} reaches dim V at k = 3' });
        sans(ctx, 'N^{2}v = -18(3, 1, 2) spans null N', lx, 260, K.bad, { size: 13.5 });
        head(ctx, 'Example 8.15(b)', rx, 76, K.T);
        mt(ctx, 'N =', 600, 140, K.T, { align: 'right' });
        matrix(ctx, 608, 106, [['-3', '9', '0'], ['-7', '9', '6'], ['4', '0', '-6']], { cw: 44, ch: 24, color: () => K.T });
        mt(ctx, 'N^{2} =', 600, 232, K.T, { align: 'right' });
        matrix(ctx, 608, 198, [['-54', '54', '54'], ['-18', '18', '18'], ['-36', '36', '36']], { cw: 52, ch: 24, color: () => K.T });
        mt(ctx, 'N^{3} =', 600, 324, K.T, { align: 'right' });
        matrix(ctx, 608, 290, [['0', '0', '0'], ['0', '0', '0'], ['0', '0', '0']], { cw: 44, ch: 24, color: () => K.bad });
        rows(ctx, [['null N^{3} = C^{3}, so N^{dim V} = N^{3} = 0', K.s], ['(8.16: every nilpotent N has N^{dim V} = 0)', C.GREY_B, 13.5, 'sans']], rx, 410, { lh: 28 });
      });
      // ---- step 4: the flag null N ⊆ null N^2 ⊆ C^3 and a strictly upper-triangular matrix
      fade(ctx, W(p, 4), () => {
        head(ctx, 'null N ⊆ null N^{2} ⊆ null N^{3} = C^{3}', lx, 76);
        axes3(ctx, PN, [-1.2, 3.6, -1.6, 3.2, -1.2, 2.4], { labels: false });
        patch(ctx, PN, [1.5, 0.5, 1], [1.6, 1.6, 0], [1.6, 0, 1.6], K.U, { fa: 0.16 });
        line3(ctx, PN, [3, 1, 2], -0.35, 1.15, K.bad, { width: 3 });
        V3(ctx, PN, [0, 0, 0], [3, 1, 2], K.bad, { width: 3.4 });
        V3(ctx, PN, [0, 0, 0], [1, 1, 0], K.U, { width: 3.4 });
        V3(ctx, PN, [0, 0, 0], [1, 0, 0], K.v, { width: 3.4 });
        T3(ctx, PN, [3, 1, 2], 'b_{1} = (3, 1, 2)', K.bad, -8, -14, { align: 'right' });
        T3(ctx, PN, [1, 1, 0], 'b_{2} = (1, 1, 0)', K.U, 8, 4, { align: 'left' });
        T3(ctx, PN, [1, 0, 0], 'b_{3} = (1, 0, 0)', K.v, -10, 16, { align: 'right' });
        mt(ctx, 'null N^{2}:  -z_{1} + z_{2} + z_{3} = 0', lx, 430, K.U, { size: 14.5 });
        mt(ctx, 'null N = span(b_{1})', lx, 454, K.bad, { size: 14.5 });
        head(ctx, 'extend a basis of null N, then null N^{2}, ..', rx, 76);
        mt(ctx, 'M(N, (b_{1}, b_{2}, b_{3})) =', 700, 150, K.T, { align: 'right' });
        matrix(ctx, 708, 114, [['0', '2', '2'], ['0', '0', '-9'], ['0', '0', '0']], { cw: 40, ch: 24, color: (r, c) => (c > r ? K.T : K.s), bg: (r, c) => (c <= r ? K.s : null) });
        rows(ctx, [
          ['Nb_{1} = 0', K.bad],
          ['Nb_{2} = (6, 2, 4) = 2b_{1}', K.U],
          ['Nb_{3} = (-3, -7, 4) = 2b_{1} - 9b_{2}', K.v],
          ['zeros on and below the diagonal', K.s, 14, 'sans'],
          ['N^{2} ≠ 0 = N^{3}: minimal polynomial z^{3}', K.p]], rx, 232, { lh: 40 });
      });
    }, { st: 0 });
    const n = F.note(s, 'If U = {0}, every nonzero v ∈ V is a gen eigvec; if dim U > 0, dim U < n and induction on T|_{U} finishes.');
    s.step('8.8-8.9 Over C, pick eigenvalue λ of T (5.19) and apply 8.4 to T − λ I: V = null(T − λ I)<sup>n</sup> ⊕ U, where U = range(T − λ I)<sup>n</sup> is invariant under T.', t => {
      F.say(t, n, 'If U = {0}, every nonzero v ∈ V is a gen eigvec; if dim U > 0, dim U < n and induction on T|_{U} finishes.');
    });
    s.step('8.12 Linear independence of gen eigvecs v<sub>1</sub>, …, v<sub>m</sub> for distinct λ<sub>1</sub>, …, λ<sub>m</sub>: suppose a<sub>1</sub> v<sub>1</sub> + ⋯ + a<sub>m</sub> v<sub>m</sub> = 0.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Let k maximize {j : (T − λ_{1} I)^{j} v_{1} ≠ 0}, set w = (T − λ_{1} I)^{k} v_{1}, so Tw = λ_{1} w.');
    });
    s.step('8.12 The commuting product (T − λ<sub>1</sub> I)<sup>k</sup> (T − λ<sub>2</sub> I)<sup>n</sup> … (T − λ<sub>m</sub> I)<sup>n</sup> annihilates v<sub>2</sub>, …, v<sub>m</sub> while mapping v<sub>1</sub> to (λ<sub>1</sub> − λ<sub>2</sub>)<sup>n</sup> … (λ<sub>1</sub> − λ<sub>m</sub>)<sup>n</sup> w ≠ 0, so a<sub>1</sub> = 0, and likewise every a<sub>j</sub> = 0.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Hence generalized eigenvectors for distinct eigenvalues are always linearly independent.');
    });
    s.step('8.14-8.16 T is nilpotent if T<sup>m</sup> = 0 for some m ≥ 1; then null T<sup>m</sup> = V, and stabilization by n = dim V (8.3) gives null T<sup>dim V</sup> = V.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Every nilpotent operator satisfies T^{dim V} = 0 (e.g. the 3x3 matrix of 8.15b has cube 0).');
    });
    s.step('8.18 Nilpotent equivalences: T nilpotent ⇔ min poly = z<sup>m</sup> for some m ⇔ M(T) is strictly upper-triangular in some basis.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Build basis by extending basis of null T to null T^{2}, …, to null T^{m} = V: M(T) is strictly upper-triangular.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 8.19-8.25
  (function () {
    if (!document.getElementById('s-generalized-eigenspace-decomp-819-825')) return;
    const s = new Scene('#s-generalized-eigenspace-decomp-819-825');
    F.title(s, 'Sections 8.19-8.25: generalized eigenspaces G(λ, T) fill V, and multiplicity d = dim G(λ, T)');
    // Example 8.21: T(z_1, z_2, z_3) = (4z_2, 0, 5z_3), eigenvalues 0 and 5.
    const PL = view3(270, 290, 56);
    const AX = [-0.8, 4.5, -1.4, 2.9, -1.2, 3];
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- left: C^3 split into G(0, T) and G(5, T), in every step
      head(ctx, 'T(z_{1}, z_{2}, z_{3}) = (4z_{2}, 0, 5z_{3}):  eigenvalues 0, 5', lx, 76, K.T);
      axes3(ctx, PL, AX);
      const eh = W(p, 3);
      fade(ctx, 0.55 + 0.45 * (1 - W(p, 1) * 0.5), () => patch(ctx, PL, [1.7, 0.55, 0], [2.5, 0, 0], [0, 1.95, 0], K.U, { fa: 0.16 + 0.12 * eh }));
      line3(ctx, PL, [1, 0, 0], -0.8, 4.5, K.bad, { width: 2.4 + 1.6 * eh });
      line3(ctx, PL, [0, 0, 1], -1.2, 3, K.w, { width: 3 });
      dot(ctx, ...PL(0, 0, 0), K.hi, 5);
      mt(ctx, 'G(0, T) = {(z_{1}, z_{2}, 0)}', 232, 398, K.U, { size: 14, align: 'left' });
      mt(ctx, 'E(0, T) = span(e_{1})', 126, 398, K.bad, { size: 14 });
      T3(ctx, PL, [0, 0, 3], 'G(5, T) = E(5, T) = span(e_{3})', K.w, 10, 0, { align: 'left', size: 14 });
      sans(ctx, 'real points of C^{3} drawn', 456, 452, C.GREY_C, { size: 13, align: 'right' });
      fade(ctx, W(p, 1), () => {
        const v = [1.5, 1.8, 2], a = [1.5, 1.8, 0], b = [0, 0, 2];
        S3(ctx, PL, a, v, K.w, { dash: [5, 4], width: 1.5 });
        S3(ctx, PL, b, v, K.U, { dash: [5, 4], width: 1.5 });
        V3(ctx, PL, [0, 0, 0], a, K.U, { width: 3.2 });
        V3(ctx, PL, [0, 0, 0], b, K.w, { width: 3.2 });
        V3(ctx, PL, [0, 0, 0], v, K.v, { width: 3.4 });
        T3(ctx, PL, v, 'v = (1.5, 1.8, 2)', K.v, 8, -12, { align: 'left' });
        T3(ctx, PL, a, 'u_{0} = (1.5, 1.8, 0)', K.U, 8, 14, { align: 'left' });
        T3(ctx, PL, b, 'u_{5} = (0, 0, 2)', K.w, -10, 0, { align: 'right' });
      });
      fade(ctx, W(p, 2), () => {
        V3(ctx, PL, [0, 0, 0], [0, 1, 0], K.v, { width: 3.2 });
        T3(ctx, PL, [0, 1, 0], 'e_{2}', K.v, 4, -14);
        bow(ctx, ...PL(0, 1, 0), ...PL(4, 0, 0), K.T, { bend: -34 });
        T3(ctx, PL, [2.2, 0.8, 0], 'T - 0I', K.T, 12, 24, { size: 15 });
        dot(ctx, ...PL(4, 0, 0), K.T, 6);
        T3(ctx, PL, [4, 0, 0], '4e_{1}', K.T, -12, -12, { align: 'right' });
        bow(ctx, ...PL(4, 0, 0), ...PL(0, 0, 0), K.T, { bend: -40, dash: [5, 4] });
        V3(ctx, PL, [0, 0, 0], [0, 0, 1.6], K.v, { width: 3.2 });
        T3(ctx, PL, [0, 0, 1.6], 'e_{3} ↦ (T - 5I)e_{3} = 0', K.v, -10, 0, { align: 'right', size: 14 });
      });
      // ---- right, step 0: G(lambda, T) = null(T - lambda I)^{dim V}
      fade(ctx, W(p, 0), () => {
        head(ctx, 'the chains null(T - λI)^{k} stop by k = dim V = 3', rx, 76);
        stair(ctx, 520, 236, [1, 2, 2], { k0: 1, bw: 52, hu: 34, colors: [K.bad, K.U, K.U], lab: k => 'k = ' + k, ceil: false });
        stair(ctx, 740, 236, [1, 1, 1], { k0: 1, bw: 52, hu: 34, colors: [K.w, K.w, K.w], lab: k => 'k = ' + k, ceil: false });
        mt(ctx, 'dim null T^{k}', 598, 280, K.U, { size: 14 });
        mt(ctx, 'dim null(T - 5I)^{k}', 818, 280, K.w, { size: 14 });
        rows(ctx, [
          ['(T - λI)^{j}v = 0 for some j  ⇒  (T - λI)^{3}v = 0', C.GREY_A, 14.5],
          ['G(0, T) = null T^{3} = {(z_{1}, z_{2}, 0)}', K.U],
          ['G(5, T) = null(T - 5I)^{3} = span(e_{3})', K.w],
          ['a null space, hence a subspace of V', K.s, 14, 'sans']], rx, 326, { lh: 34 });
      });
      // ---- right, step 1: the sum is direct and is all of V
      fade(ctx, W(p, 1), () => {
        head(ctx, '8.22(a): the generalized eigenspaces fill V', rx, 76);
        mt(ctx, 'V = G(0, T) ⊕ G(5, T)', rx, 104, K.hi, { size: 16 });
        rows(ctx, [
          ['suppose u_{0} + u_{5} = 0,  u_{k} ∈ G(k, T)', C.GREY_A],
          ['nonzero u_{0}, u_{5} would be gen. eigenvectors', C.GREY_B, 14, 'sans'],
          ['for distinct eigenvalues: independent (8.12)', C.GREY_B, 14, 'sans'],
          ['so u_{0} = u_{5} = 0: the sum is direct (1.45)', K.s],
          ['8.9: a basis of gen. eigenvectors, so the sum is V', C.GREY_B, 14, 'sans'],
          ['(1.5, 1.8, 2) = (1.5, 1.8, 0) + (0, 0, 2)', K.v]], rx, 150, { lh: 42 });
      });
      // ---- right, step 2: the restrictions are nilpotent
      fade(ctx, W(p, 2), () => {
        head(ctx, '8.22(c): (T - λI) restricted to G(λ, T) is nilpotent', rx, 76);
        mt(ctx, 'M((T - 0I)|_{G(0, T)}) =', 706, 140, K.T, { align: 'right' });
        matrix(ctx, 714, 116, [['0', '4'], ['0', '0']], { cw: 40, ch: 24, color: (r, c) => (r === 0 && c === 1 ? K.T : C.GREY_B) });
        mt(ctx, 'its square = ', 706, 198, K.T, { align: 'right' });
        matrix(ctx, 714, 174, [['0', '0'], ['0', '0']], { cw: 40, ch: 24, color: () => K.bad });
        sans(ctx, 'basis e_{1}, e_{2}:  e_{2} ↦ 4e_{1} ↦ 0', rx, 244, C.GREY_B);
        mt(ctx, 'M((T - 5I)|_{G(5, T)}) = [0]', rx, 288, K.w);
        rows(ctx, [
          ['v ∈ G(λ_{k}, T)  ⇒  (T - λ_{k}I)^{dim V}v = 0  (8.20)', K.hi, 14.5],
          ['so T - λ_{k}I restricted to G(λ_{k}, T) is nilpotent', K.s]], rx, 350, { lh: 34 });
      });
      // ---- right, step 3: multiplicity against geometric dimension
      fade(ctx, W(p, 3), () => {
        head(ctx, 'multiplicity d = dim G(λ, T)  ≥  dim E(λ, T)', rx, 76);
        const bx = 600, u = 70, yy = [112, 148, 236, 272];
        [['E(0, T)', 1, K.bad], ['G(0, T)', 2, K.U], ['E(5, T)', 1, K.w], ['G(5, T)', 1, K.w]].forEach(([lab, d, col], i) => {
          mt(ctx, lab, bx - 12, yy[i] + 12, col, { align: 'right', size: 14.5 });
          box(ctx, bx, yy[i], d * u, 24, col, { fa: 0.35, stroke: true });
          mt(ctx, 'dim ' + d, bx + d * u + 10, yy[i] + 12, col, { align: 'left', size: 14 });
        });
        mt(ctx, 'λ = 0:  d_{0} = 2 > 1 = dim E(0, T)', rx, 202, K.U, { size: 14.5 });
        mt(ctx, 'λ = 5:  d_{5} = 1 = dim E(5, T)', rx, 326, K.w, { size: 14.5 });
        rows(ctx, [
          ['0 has multiplicity 2 but only one eigenvector line', C.GREY_B, 14, 'sans'],
          ['so this T is not diagonalizable', K.bad, 14, 'sans'],
          ['diagonalizable ⇔ E(λ, T) = G(λ, T) for every λ', K.s]], rx, 370, { lh: 32 });
      });
      // ---- right, step 4: the multiplicities add up to dim V
      fade(ctx, W(p, 4), () => {
        head(ctx, '8.25: d_{1} + .. + d_{m} = dim V', rx, 76);
        const x0 = 560, u = 100, y = 150;
        box(ctx, x0, y, 2 * u, 44, K.U, { fa: 0.35, stroke: true });
        box(ctx, x0 + 2 * u, y, u, 44, K.w, { fa: 0.35, stroke: true });
        mt(ctx, 'd_{0} = dim G(0, T) = 2', x0 + u, y + 22, K.U, { size: 14.5 });
        mt(ctx, 'd_{5} = 1', x0 + 2.5 * u, y + 22, K.w, { size: 14.5 });
        seg(ctx, x0, y + 70, x0 + 3 * u, y + 70, K.s, { width: 2 });
        seg(ctx, x0, y + 62, x0, y + 78, K.s, { width: 2 }); seg(ctx, x0 + 3 * u, y + 62, x0 + 3 * u, y + 78, K.s, { width: 2 });
        mt(ctx, 'dim C^{3} = 3', x0 + 1.5 * u, y + 94, K.s);
        rows(ctx, [
          ['take dimensions in V = G(λ_{1}, T) ⊕ .. ⊕ G(λ_{m}, T)', C.GREY_A, 14.5],
          ['(3.78: dimensions of a direct sum add)', C.GREY_B, 13.5, 'sans'],
          ['2 + 1 = 3 = dim V', K.hi, 17]], rx, 320, { lh: 36 });
      });
    }, { st: 0 });
    const n = F.note(s, 'Thus G(λ, T) = null(T − λ I)^{dim V}, proving G(λ, T) is a subspace of V.');
    s.step('8.19-8.20 If (T − λ I)<sup>j</sup> v = 0, stabilizing null(T − λ I)<sup>k</sup> at n = dim V (8.3) forces (T − λ I)<sup>dim V</sup> v = 0.', t => {
      F.say(t, n, 'Thus G(λ, T) = null(T − λ I)^{dim V}, proving G(λ, T) is a subspace of V.');
    });
    s.step('8.22(a) Proof of V = G(λ<sub>1</sub>, T) ⊕ ⋯ ⊕ G(λ<sub>m</sub>, T) when F = C: by 8.12, u<sub>1</sub> + ⋯ + u<sub>m</sub> = 0 with each u<sub>k</sub> ∈ G(λ<sub>k</sub>, T) forces every u<sub>k</sub> = 0.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'So G(λ_{1}, T) + ⋯ + G(λ_{m}, T) is a direct sum (1.45), and by 8.9 V has a basis of gen eigvecs, so the sum is V.');
    });
    s.step('8.22(c) For every v ∈ G(λ<sub>k</sub>, T), (T − λ<sub>k</sub> I)<sup>dim V</sup> v = 0 by 8.20:', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Hence the restricted shift (T − λ_{k} I)|_{G(λk, T)} is nilpotent on G(λ_{k}, T).');
    });
    s.step('8.23-8.25 Multiplicity of eigenvalue λ is defined determinant-freely as d = dim G(λ, T) = dim null(T − λ I)<sup>dim V</sup>.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Compare geometric eigenspace dim E(λ, T) ≤ dim G(λ, T) (equality for every λ when T is diagonalizable).');
    });
    s.step('8.25 Taking dimensions across V = G(λ<sub>1</sub>, T) ⊕ ⋯ ⊕ G(λ<sub>m</sub>, T) (3.78) when F = C:', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Sum of multiplicities of all eigenvalues of T equals dim V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 8.26-8.37
  (function () {
    if (!document.getElementById('s-char-poly-cayley-hamilton-blocks-826-838')) return;
    const s = new Scene('#s-char-poly-cayley-hamilton-blocks-826-838');
    F.title(s, 'Sections 8.26-8.37: the characteristic polynomial q, Cayley-Hamilton q(T) = 0, and block matrices');
    // Example of 8.21 again: T(z_1, z_2, z_3) = (4z_2, 0, 5z_3), q(z) = z^2 (z - 5).
    const PQ = plane({ x: 56, y: 110, w: 390, h: 290, xr: [-1.6, 6.4], yr: [-24, 24], equal: false, grid: false });
    const q = x => x * x * (x - 5);
    // A lane: a box for G(lambda, T) with a chain of labelled stops joined by arrows.
    function lane(ctx, y, title, col, stops, mlab, u = 1) {
      panel(ctx, 50, y - 40, 400, 96, { color: col });
      tx(ctx, title, 64, y - 22, { size: 14.5, color: col, align: 'left' });
      const x0 = 96, gap = (400 - 92) / Math.max(1, stops.length - 1);
      stops.forEach((st, i) => {
        const x = x0 + i * gap;
        if (st === '0') mt(ctx, '0', x, y + 16, K.bad, { size: 20 });
        else { dot(ctx, x, y + 16, col, 5); mt(ctx, st, x, y + 38, col, { size: 14.5 }); }
        if (i < stops.length - 1) {
          vec(ctx, x + 10, y + 16, x + gap - 12, y + 16, K.T, { width: 2.2, u });
          mt(ctx, mlab, x + gap / 2, y, K.T, { size: 14 });
        }
      });
    }
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0: the graph of q on the real line
      fade(ctx, W(p, 0), () => {
        head(ctx, 'q(x) = x^{2}(x - 5) on the real line', lx, 76, K.p);
        PQ.draw(ctx, {});
        clipBox(ctx, PQ.x, PQ.y, PQ.w, PQ.h, () => {
          ctx.save(); ctx.strokeStyle = K.p; ctx.lineWidth = 2.6; ctx.beginPath();
          for (let i = 0; i <= 240; i++) { const x = -1.6 + 8 * i / 240; i ? ctx.lineTo(PQ.X(x), PQ.Y(q(x))) : ctx.moveTo(PQ.X(x), PQ.Y(q(x))); }
          ctx.stroke(); ctx.restore();
        });
        [0, 5].forEach(z => { dot(ctx, PQ.X(z), PQ.Y(0), K.e, 6); });
        mt(ctx, 'λ = 0: touches, d = 2', PQ.X(0) + 8, PQ.Y(0) - 18, K.e, { size: 14, align: 'left' });
        mt(ctx, 'λ = 5: crosses, d = 1', PQ.X(5) + 8, PQ.Y(0) + 22, K.e, { size: 14, align: 'left' });
        [-1, 1, 2, 3, 4, 6].forEach(v => mt(ctx, String(v), PQ.X(v), PQ.Y(0) + 14, C.GREY_C, { size: 13 }));
        mt(ctx, 'q(10/3) = -500/27', PQ.X(10 / 3), PQ.Y(q(10 / 3)) + 16, K.p, { size: 13.5 });
        head(ctx, '8.26: q(z) = (z - λ_{1})^{d1} .. (z - λ_{m})^{dm}', rx, 76);
        mt(ctx, 'M(T) =', 680, 140, K.T, { align: 'right' });
        matrix(ctx, 688, 110, [['0', '4', '0'], ['0', '0', '0'], ['0', '0', '5']], { cw: 40, ch: 22, color: (r, c) => (r === c ? K.e : C.GREY_B) });
        slots(ctx, 596, 196, ['z', 'z', 'z - 5'], { cw: 70, ch: 36, color: i => (i < 2 ? K.U : K.w), textColor: i => (i < 2 ? K.U : K.w), size: 16 });
        mt(ctx, 'd_{0} = dim G(0, T) = 2', 668, 254, K.U, { size: 14 });
        mt(ctx, 'd_{5} = 1', 825, 254, K.w, { size: 14 });
        rows(ctx, [
          ['q(z) = z^{2}(z - 5) = z^{3} - 5z^{2}', K.p, 16],
          ['deg q = d_{0} + d_{5} = 3 = dim V', K.s],
          ['zeros of q: 0 and 5, the eigenvalues of T', K.e]], rx, 310, { lh: 38 });
      });
      // ---- steps 1-2: each factor kills its own generalized eigenspace
      fade(ctx, R(p, 1, 2), () => {
        head(ctx, 'each G(λ_{k}, T) is killed by (T - λ_{k}I)^{dk}', lx, 76);
        lane(ctx, 150, 'G(0, T), d_{0} = 2:  apply T - 0I twice', K.U, ['e_{2}', '4e_{1}', '0'], 'T');
        lane(ctx, 290, 'G(5, T), d_{5} = 1:  apply T - 5I once', K.w, ['e_{3}', '0'], 'T - 5I');
        fade(ctx, W(p, 1), () => rows(ctx, [
          ['8.16: a nilpotent N on a space of', C.GREY_B, 14, 'sans'],
          ['dimension d satisfies N^{d} = 0', K.s]], lx, 410, { lh: 26 }));
        fade(ctx, W(p, 2), () => rows(ctx, [
          ['v = v_{0} + v_{5}:  q(T)v = T^{2}(T - 5I)v_{5} + (T - 5I)T^{2}v_{0}', C.GREY_A, 14],
          ['both terms are 0, so q(T) = 0', K.hi]], lx, 410, { lh: 28 }));
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, '8.29: restrict to G(λ_{k}, T), dim d_{k}', rx, 76);
        mt(ctx, 'M(T|_{G(0, T)}) =', 700, 146, K.T, { align: 'right' });
        matrix(ctx, 708, 122, [['0', '4'], ['0', '0']], { cw: 40, ch: 24, color: () => K.T });
        mt(ctx, 'squared =', 700, 206, K.T, { align: 'right' });
        matrix(ctx, 708, 182, [['0', '0'], ['0', '0']], { cw: 40, ch: 24, color: () => K.bad });
        rows(ctx, [
          ['T - 0I is nilpotent on G(0, T) (8.22c)', C.GREY_B, 14, 'sans'],
          ['dim G(0, T) = 2, so (T - 0I)^{2} = 0 there', K.U],
          ['(T - 5I) = 0 on G(5, T), and d_{5} = 1', K.w]], rx, 290, { lh: 40 });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, 'q(T) = T^{2}(T - 5I) = 0  (8.29)', rx, 76, K.hi);
        matrix(ctx, 516, 108, [['0', '0', '0'], ['0', '0', '0'], ['0', '0', '25']], { cw: 40, ch: 22, color: (r, c) => (r === 2 && c === 2 ? K.w : C.GREY_B) });
        mt(ctx, '·', 646, 142, C.GREY_A, { size: 20 });
        matrix(ctx, 656, 108, [['-5', '4', '0'], ['0', '-5', '0'], ['0', '0', '0']], { cw: 40, ch: 22, color: (r, c) => (r === 2 ? K.w : C.GREY_B) });
        mt(ctx, '= 0', 812, 142, K.hi, { size: 16, align: 'left' });
        sans(ctx, 'T^{2}', 576, 192, C.GREY_B); sans(ctx, 'T - 5I', 716, 192, C.GREY_B);
        rows(ctx, [
          ['the factors commute, so apply the one for G(λ_{k}, T) first', C.GREY_B, 13.5, 'sans'],
          ['T(T - 5I) has matrix [[0, -20, 0], [0, 0, 0], [0, 0, 0]] ≠ 0', K.bad, 14],
          ['the minimal polynomial p divides q (5.29)', K.p],
          ['here p = q = z^{2}(z - 5)', K.p]], rx, 250, { lh: 40 });
      });
      // ---- step 3: any upper-triangular matrix shows each eigenvalue d times on its diagonal
      fade(ctx, W(p, 3), () => {
        head(ctx, 'three upper-triangular matrices of the same T', lx, 76);
        const mats = [
          ['basis e_{1}, e_{2}, e_{3}', [['0', '4', '0'], ['0', '0', '0'], ['0', '0', '5']]],
          ['basis e_{1}, e_{2}, e_{1} + e_{3}', [['0', '4', '-5'], ['0', '0', '0'], ['0', '0', '5']]],
          ['basis e_{3}, e_{1}, e_{2}', [['5', '0', '0'], ['0', '0', '4'], ['0', '0', '0']]]];
        mats.forEach(([lab, M], i) => {
          const y = 108 + i * 122;
          sans(ctx, lab, 140, y + 40, C.GREY_B, { size: 13.5 });
          matrix(ctx, 260, y + 6, M, { cw: 46, ch: 24, color: (r, c) => (r === c ? K.e : C.GREY_B), bg: (r, c) => (r === c ? K.e : null) });
        });
        sans(ctx, 'T(e_{1} + e_{3}) = 5e_{3} = -5e_{1} + 5(e_{1} + e_{3})', lx, 456, C.GREY_C, { size: 13 });
        head(ctx, '8.31: count λ on the diagonal', rx, 76);
        const bx = 610, u = 60;
        [['λ = 0', 2, K.U], ['λ = 5', 1, K.w]].forEach(([lab, d, col], i) => {
          const y = 120 + i * 60;
          mt(ctx, lab, bx - 14, y + 14, K.e, { align: 'right' });
          for (let j = 0; j < d; j++) box(ctx, bx + j * (u + 6), y, u, 28, col, { fa: 0.35, stroke: true });
          mt(ctx, 'appears ' + d + (d > 1 ? ' times' : ' time') + ' = dim G', bx + d * (u + 6) + 8, y + 14, col, { align: 'left', size: 14 });
        });
        rows(ctx, [
          ['in every upper-triangular M(T), λ occurs', C.GREY_B, 14, 'sans'],
          ['exactly dim G(λ, T) times on the diagonal', C.GREY_B, 14, 'sans'],
          ['q(z) = (z - 0)(z - 0)(z - 5): read off the diagonal', K.p]], rx, 300, { lh: 36 });
      });
      // ---- step 4: block diagonal form
      fade(ctx, W(p, 4), () => {
        head(ctx, '8.37: M(T) = diag(A_{1}, .., A_{m})', lx, 76);
        const x0 = 90, y0 = 106, c = 52, sz = [3, 2, 1], lam = ['λ_{1}', 'λ_{2}', 'λ_{3}'], cols = [K.U, K.w, K.e];
        let o = 0;
        sz.forEach((d, b) => {
          box(ctx, x0 + o * c, y0 + o * c, d * c, d * c, cols[b], { fa: 0.22, stroke: true });
          for (let r = 0; r < d; r++) for (let k = 0; k < d; k++) {
            const t = r === k ? lam[b] : k > r ? '*' : '0';
            mt(ctx, t, x0 + (o + k) * c + c / 2, y0 + (o + r) * c + c / 2, r === k ? K.e : k > r ? C.GREY_A : C.GREY_C, { size: 15 });
          }
          mt(ctx, 'A_{' + (b + 1) + '}', x0 + (o + d) * c + 16, y0 + o * c + 14, cols[b], { size: 15, align: 'left' });
          o += d;
        });
        ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.6; ctx.strokeRect(x0, y0, 6 * c, 6 * c); ctx.restore();
        sans(ctx, 'blank entries are 0;  d_{1} = 3, d_{2} = 2, d_{3} = 1', lx, 444, C.GREY_B, { size: 13.5 });
        head(ctx, 'concatenate bases of the G(λ_{k}, T)', rx, 76);
        rows(ctx, [
          ['basis of G(λ_{k}, T) with T - λ_{k}I strictly', C.GREY_B, 14, 'sans'],
          ['upper-triangular there (8.18)', C.GREY_B, 14, 'sans'],
          ['A_{k} = λ_{k}I + (strictly upper-triangular)', K.e]], rx, 116, { lh: 28 });
        sans(ctx, 'our T with basis e_{1}, e_{2} | e_{3}:', rx, 230, C.GREY_B);
        matrix(ctx, 646, 252, [['0', '4', '0'], ['0', '0', '0'], ['0', '0', '5']], { cw: 44, ch: 30, color: (r, c) => (r < 2 && c < 2 ? K.U : r === 2 && c === 2 ? K.w : C.GREY_C), bg: (r, c) => (r < 2 && c < 2 ? K.U : r === 2 && c === 2 ? K.w : null) });
        rows(ctx, [['A_{1} = [[0, 4], [0, 0]] for λ = 0,   A_{2} = [5]', K.T, 14.5], ['G(λ_{k}, T) invariant: the off-block entries are 0', K.s, 14, 'sans']], rx, 384, { lh: 30 });
      });
    }, { st: 0 });
    const n = F.note(s, 'By 8.25, deg q = d_{1} + ⋯ + d_{m} = dim V, and the zeros of q are precisely the eigenvalues of T.');
    s.step('8.26-8.28 Over C, define the characteristic polynomial q(z) = (z − λ<sub>1</sub>)<sup>d<sub>1</sub></sup> … (z − λ<sub>m</sub>)<sup>d<sub>m</sub></sup>, where d<sub>k</sub> is the multiplicity of λ<sub>k</sub>.', t => {
      F.say(t, n, 'By 8.25, deg q = d_{1} + ⋯ + d_{m} = dim V, and the zeros of q are precisely the eigenvalues of T.');
    });
    s.step('8.29 Proof of Cayley-Hamilton q(T) = 0: fix k ∈ {1, …, m}; on G(λ<sub>k</sub>, T), T − λ<sub>k</sub> I is nilpotent (8.22c) and dim G(λ<sub>k</sub>, T) = d<sub>k</sub>.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'By Theorem 8.16, ((T − λ_{k} I)|_{G(λk, T)})^{dk} = 0.');
    });
    s.step('8.29-8.30 Because the factors (T − λ<sub>j</sub> I)<sup>d<sub>j</sub></sup> commute, q(T) restricted to G(λ<sub>k</sub>, T) can apply (T − λ<sub>k</sub> I)<sup>d<sub>k</sub></sup> first, so q(T) vanishes on G(λ<sub>k</sub>, T).', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Since V = G(λ_{1}, T) ⊕ ⋯ ⊕ G(λ_{m}, T) (8.22a), q(T) = 0 on all of V, so the minimal polynomial divides q.');
    });
    s.step('8.31 In any basis where M(T) is upper-triangular, the diagonal count of λ equals dim G(λ, T), the multiplicity of λ.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Thus the characteristic polynomial can be read directly off the diagonal of any upper-triangular M(T).');
    });
    s.step('8.35-8.37 Choose a basis of each G(λ<sub>k</sub>, T) in which (T − λ<sub>k</sub> I)|<sub>G(λ<sub>k</sub>, T)</sub> is strictly upper-triangular (8.18d).', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Concatenating bases gives block diagonal M(T) = diag(A_{1}, …, A_{m}), each A_{k} upper-triangular with λ_{k} on its diagonal.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: Examples 8.24, 8.27, 8.38
  (function () {
    if (!document.getElementById('s-worked-block-upper-tri-824-838')) return;
    const s = new Scene('#s-worked-block-upper-tri-824-838');
    F.title(s, 'Examples 8.24, 8.27 and 8.38: G(6, T), G(7, T) and a block diagonal matrix on C^{3}');
    const PA = view824(250, 250, 90);
    const v7 = [10, 2, 1];
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- left: C^3 with E(6, T), G(6, T) and G(7, T)
      head(ctx, 'T(z) = (6z_{1} + 3z_{2} + 4z_{3}, 6z_{2} + 2z_{3}, 7z_{3})', lx, 76, K.T);
      axes3(ctx, PA, [-3, 4.6, -1.5, 2.25, -1, 1.7]);
      fade(ctx, G(p, 1), () => {
        patch(ctx, PA, [0.8, 0.35, 0], [3.8, 0, 0], [0, 1.55, 0], K.U, { fa: 0.16 });
        mt(ctx, 'G(6, T) = {(z_{1}, z_{2}, 0)}', 456, 172, K.U, { size: 14, align: 'right' });
      });
      line3(ctx, PA, [1, 0, 0], -3, 4.6, K.e, { width: 2.6 });
      fade(ctx, W(p, 0), () => mt(ctx, 'E(6, T) = span(e_{1})', 184, 334, K.e, { size: 14, align: 'right' }));
      line3(ctx, PA, v7, -0.35, 0, K.w, { width: 2, dash: [5, 4] });
      line3(ctx, PA, v7, 0, 1.4, K.w, { width: 2.4 + 1.2 * W(p, 2) });
      S3(ctx, PA, v7, [10, 2, 0], K.w, { width: 1.4, dash: [3, 3] });
      S3(ctx, PA, [0, 0, 0], [10, 2, 0], K.U, { width: 1.2, dash: [3, 4] });
      dot(ctx, ...PA(10, 2, 0), K.w, 3);
      mt(ctx, 'G(7, T) = E(7, T) = span((10, 2, 1))', 50, 452, K.w, { size: 14, align: 'left' });
      dot(ctx, ...PA(0, 0, 0), K.hi, 4);
      fade(ctx, W(p, 1), () => {
        V3(ctx, PA, [0, 0, 0], [0, 1, 0], K.v, { width: 3.2 });
        T3(ctx, PA, [0, 1, 0], 'e_{2}', K.v, 4, -14);
        V3(ctx, PA, [0, 0, 0], [3, 0, 0], K.e, { width: 3.2 });
        T3(ctx, PA, [3, 0, 0], '(T - 6I)e_{2} = 3e_{1}', K.e, -14, -16, { align: 'right', size: 14 });
        bow(ctx, ...PA(0, 1, 0), ...PA(3, 0, 0), K.T, { bend: 30, dash: [5, 4] });
        sans(ctx, 'e_{2} ↦ 3e_{1} ↦ 0 under T - 6I', lx, 106, K.T, { size: 13.5 });
      });
      fade(ctx, W(p, 2), () => {
        V3(ctx, PA, [0, 0, 0], v7, K.v, { width: 3.2 });
        T3(ctx, PA, v7, 'v = (10, 2, 1)', K.v, 10, -14, { align: 'left' });
        sans(ctx, 'Tv = (70, 14, 7) = 7v', lx, 106, K.w, { size: 13.5 });
      });
      fade(ctx, R(p, 3, 4), () => {
        V3(ctx, PA, [0, 0, 0], [1, 0, 0], K.v, { width: 3.4 });
        V3(ctx, PA, [0, 0, 0], [0, 1, 0], K.v, { width: 3.4 });
        V3(ctx, PA, [0, 0, 0], v7, K.v, { width: 3.4 });
        T3(ctx, PA, [1, 0, 0], 'b_{1}', K.v, -12, 4, { align: 'right' });
        T3(ctx, PA, [0, 1, 0], 'b_{2}', K.v, 4, -14);
        T3(ctx, PA, v7, 'b_{3} = (10, 2, 1)', K.v, 10, -20, { align: 'left' });
        sans(ctx, 'B = (e_{1}, e_{2}, (10, 2, 1)):  2 + 1 = 3 vectors', lx, 106, K.v, { size: 13.5 });
      });
      // ---- right, step 0: the eigenvalues off the diagonal
      fade(ctx, W(p, 0), () => {
        head(ctx, 'upper-triangular, diagonal 6, 6, 7', rx, 76);
        mt(ctx, 'M(T) =', 660, 152, K.T, { align: 'right' });
        matrix(ctx, 668, 112, [['6', '3', '4'], ['0', '6', '2'], ['0', '0', '7']], { cw: 48, ch: 28, size: 17, color: (r, c) => (r === c ? K.e : (r === 0 && c === 2) || (r === 1 && c === 2) ? K.bad : C.GREY_A), bg: (r, c) => (r === c ? K.e : null) });
        rows(ctx, [
          ['eigenvalues: 6 and 7', K.e],
          ['8.31: mult(6) = 2,  mult(7) = 1', K.s],
          ['red entries 4, 2 couple z_{3} to z_{1}, z_{2}', K.bad, 14, 'sans'],
          ['goal: a basis that makes them 0', C.GREY_B, 14, 'sans']], rx, 252, { lh: 40 });
      });
      // ---- right, step 1: G(6, T)
      fade(ctx, W(p, 1), () => {
        head(ctx, 'G(6, T) = null(T - 6I)^{3}', rx, 76);
        mt(ctx, 'M(T - 6I) =', 668, 138, K.T, { align: 'right' });
        matrix(ctx, 676, 106, [['0', '3', '4'], ['0', '0', '2'], ['0', '0', '1']], { cw: 40, ch: 22, color: () => K.T });
        chain(ctx, 556, 210, [{ lab: 'e_{2}', vals: ['0', '1', '0'] }, { lab: '3e_{1}', vals: ['3', '0', '0'], color: K.e }, {}], { mlab: 'T - 6I', gap: 82 });
        rows(ctx, [
          ['(T - 6I)e_{1} = 0,  (T - 6I)^{2}e_{2} = 0', K.e],
          ['mult(6) = 2, so G(6, T) = span(e_{1}, e_{2})', K.U],
          ['E(6, T) = span(e_{1}) is only one line', C.GREY_B, 14, 'sans']], rx, 350, { lh: 36 });
      });
      // ---- right, step 2: G(7, T) = E(7, T)
      fade(ctx, W(p, 2), () => {
        head(ctx, 'mult(7) = 1, so G(7, T) = E(7, T)', rx, 76);
        rows(ctx, [
          ['solve Tv = 7v,  v = (z_{1}, z_{2}, z_{3})', C.GREY_A],
          ['6z_{1} + 3z_{2} + 4z_{3} = 7z_{1}', K.T],
          ['6z_{2} + 2z_{3} = 7z_{2}   ⇒   z_{2} = 2z_{3}', K.T],
          ['z_{1} = 3z_{2} + 4z_{3} = 6z_{3} + 4z_{3} = 10z_{3}', K.T],
          ['v = z_{3}(10, 2, 1)', K.w, 17],
          ['check: T(10, 2, 1) = (60 + 6 + 4, 12 + 2, 7) = 7(10, 2, 1)', K.s, 14]], rx, 124, { lh: 44 });
      });
      // ---- right, step 3: the block diagonal matrix
      fade(ctx, W(p, 3), () => {
        head(ctx, '8.38: the matrix in the basis B', rx, 76);
        matrix(ctx, 520, 116, [['6', '3', '4'], ['0', '6', '2'], ['0', '0', '7']], { cw: 40, ch: 28, color: (r, c) => ((r < 2 && c === 2) ? K.bad : C.GREY_A) });
        vec(ctx, 652, 158, 724, 158, K.T, { width: 2.4 });
        sans(ctx, 'change basis', 688, 140, K.T, { size: 13 });
        matrix(ctx, 740, 116, [['6', '3', '0'], ['0', '6', '0'], ['0', '0', '7']], { cw: 40, ch: 28, color: (r, c) => (r < 2 && c < 2 ? K.U : r === 2 && c === 2 ? K.w : K.s), bg: (r, c) => (r < 2 && c < 2 ? K.U : r === 2 && c === 2 ? K.w : null) });
        sans(ctx, 'M(T)', 580, 220, C.GREY_B); sans(ctx, 'M(T, B)', 800, 220, C.GREY_B);
        rows(ctx, [
          ['Tb_{1} = 6b_{1},  Tb_{2} = (3, 6, 0) = 3b_{1} + 6b_{2}', C.GREY_A, 14.5],
          ['Tb_{3} = 7b_{3}: third column (0, 0, 7)', K.w, 14.5],
          ['the entries 4, 2 are gone', K.s],
          ['M(T, B) = diag([[6, 3], [0, 6]], [7])', K.hi, 16]], rx, 276, { lh: 40 });
      });
      // ---- right, step 4: characteristic and minimal polynomial
      fade(ctx, W(p, 4), () => {
        head(ctx, '8.27 and 8.30: q and the minimal polynomial', rx, 76);
        mt(ctx, '(T - 6I)(T - 7I) =', 690, 132, K.p, { align: 'right' });
        matrix(ctx, 698, 102, [['0', '-3', '6'], ['0', '0', '0'], ['0', '0', '0']], { cw: 40, ch: 21, color: (r, c) => (r === 0 && c > 0 ? K.bad : C.GREY_B) });
        mt(ctx, '≠ 0', 828, 132, K.bad, { align: 'left' });
        mt(ctx, '(T - 6I)^{2}(T - 7I) =', 690, 212, K.p, { align: 'right' });
        matrix(ctx, 698, 182, [['0', '0', '0'], ['0', '0', '0'], ['0', '0', '0']], { cw: 40, ch: 21, color: () => K.s });
        rows(ctx, [
          ['q(z) = (z - 6)^{2}(z - 7) = z^{3} - 19z^{2} + 120z - 252', K.p, 14.5],
          ['the minimal polynomial divides q and has zeros 6, 7', C.GREY_B, 14, 'sans'],
          ['(z - 6)(z - 7) fails, so it is (z - 6)^{2}(z - 7) = q', K.p],
          ['tr T = 19 = 6 + 6 + 7', K.s]], rx, 300, { lh: 40 });
      });
    }, { st: 0 });
    const n = F.note(s, 'By 8.31, multiplicities are read off the diagonal: mult(6) = 2 and mult(7) = 1.');
    s.step('8.24 Start with T(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>) = (6z<sub>1</sub> + 3z<sub>2</sub> + 4z<sub>3</sub>, 6z<sub>2</sub> + 2z<sub>3</sub>, 7z<sub>3</sub>): its matrix is upper-triangular with diagonal 6, 6, 7, so the eigenvalues are 6 and 7.', t => {
      F.say(t, n, 'By 8.31, multiplicities are read off the diagonal: mult(6) = 2 and mult(7) = 1.');
    });
    s.step('8.24 Compute G(6, T) = null(T − 6I)<sup>3</sup>: (T − 6I)(1,0,0) = 0 and (T − 6I)<sup>2</sup>(0,1,0) = (T − 6I)(3,0,0) = 0.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Since dim G(6, T) = 2, G(6, T) = {(z_{1}, z_{2}, 0)} = span((1, 0, 0), (0, 1, 0)).');
    });
    s.step('8.24 Compute G(7, T) = null(T − 7I)<sup>3</sup> (dim 1, so G(7, T) = E(7, T)): solve Tv = 7v', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, '(6z_{1} + 3z_{2} + 4z_{3}, 6z_{2} + 2z_{3}, 7z_{3}) = (7z_{1}, 7z_{2}, 7z_{3}) ⇒ z_{2} = 2z_{3} and z_{1} = 10z_{3}, so v = z_{3}(10, 2, 1).');
    });
    s.step('8.38 Form basis B = ((1,0,0), (0,1,0), (10,2,1)) of C<sup>3</sup> by concatenating bases of G(6, T) and G(7, T):', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Off-diagonal cross terms (4, 2) vanish completely: M(T, B) = diag([[6, 3], [0, 6]], [7]).');
    });
    s.step('8.27 & 8.30 The characteristic polynomial is q(z) = (z − 6)<sup>2</sup> (z − 7); since (T − 6I)(T − 7I) ≠ 0, the minimal polynomial is also (z − 6)<sup>2</sup> (z − 7).', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Listing 8.1 verifies ‖(M − 6I)^{2} (M − 7I)‖_{F} = 0.0 identically.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 6: 8.39-8.41
  (function () {
    if (!document.getElementById('s-nilpotent-sqrt-and-invertible-sqrt-839-841')) return;
    const s = new Scene('#s-nilpotent-sqrt-and-invertible-sqrt-839-841');
    F.title(s, 'Sections 8.39-8.41: a polynomial square root of I + N, then a square root of every invertible T');
    const PT = plane({ x: 58, y: 98, w: 384, h: 300, xr: [-1.2, 2.4], yr: [-0.3, 2.1], equal: false, grid: false, ticks: { x: [-1, 1, 2], y: [1, 2] } });
    const PC = plane({ x: 56, y: 104, w: 388, h: 300, xr: [-2.6, 5], yr: [-2.4, 2.4] });
    const f = x => Math.sqrt(1 + x);
    const tay = [1, 1 / 2, -1 / 8, 1 / 16, -5 / 128];
    const Pk = k => x => tay.slice(0, k + 1).reduce((acc, c, i) => acc + c * Math.pow(x, i), 0);
    const curve = (ctx, P, g, a, b, color, o = {}) => clipBox(ctx, P.x, P.y, P.w, P.h, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.setLineDash(o.dash || []); ctx.beginPath();
      for (let i = 0; i <= 200; i++) { const x = a + (b - a) * i / 200; i ? ctx.lineTo(P.X(x), P.Y(g(x))) : ctx.moveTo(P.X(x), P.Y(g(x))); }
      ctx.stroke(); ctx.restore();
    });
    const A = ['1', '1/2', '-1/8', '1/16'];
    const prod = [['1', '1/2', '-1/8', '1/16'], ['1/2', '1/4', '-1/16', '1/32'], ['-1/8', '-1/16', '1/64', '-1/128'], ['1/16', '1/32', '-1/128', '1/256']];
    const pc = [C.GREY_A, K.v, K.U, K.w];
    // The table of products a_i a_j N^(i + j) for m = 4.
    function table(ctx, p, num) {
      const x0 = 120, y0 = 132, c = 74, h = 56;
      for (let i = 0; i < 4; i++) {
        mt(ctx, num ? A[i] : 'a_{' + i + '}N^{' + i + '}', x0 - 12, y0 + i * h + h / 2, C.GREY_B, { size: 14, align: 'right' });
        mt(ctx, num ? A[i] : 'a_{' + i + '}N^{' + i + '}', x0 + i * c + c / 2, y0 - 14, C.GREY_B, { size: 14 });
        for (let j = 0; j < 4; j++) {
          const k = i + j, x = x0 + j * c, y = y0 + i * h, dead = k >= 4;
          box(ctx, x + 2, y + 2, c - 4, h - 4, dead ? K.bad : pc[k], { fa: dead ? 0.12 : 0.22, stroke: true, width: 1 });
          if (dead) { mt(ctx, num ? '0' : 'N^{' + k + '} = 0', x + c / 2, y + h / 2, K.bad, { size: 13.5 }); continue; }
          mt(ctx, num ? prod[i][j] : 'N^{' + k + '}', x + c / 2, y + h / 2, pc[k], { size: num ? 15 : 15 });
        }
      }
      sans(ctx, 'colour = power of N;  anti-diagonals collect N^{k}', lx, 368, C.GREY_B, { size: 13.5 });
    }
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0: the Taylor series of sqrt(1 + x)
      fade(ctx, W(p, 0), () => {
        head(ctx, 'y = √(1 + x) and its Taylor polynomials', lx, 76);
        ctx.save(); ctx.fillStyle = K.s; ctx.globalAlpha *= 0.08; ctx.fillRect(PT.X(-1), PT.y, PT.X(1) - PT.X(-1), PT.h); ctx.restore();
        PT.draw(ctx);
        [[1, 0.35], [2, 0.55], [3, 0.75], [4, 1]].forEach(([k, a]) => fade(ctx, a, () => curve(ctx, PT, Pk(k), -1.2, 2.4, K.p, { width: 1.8, dash: k === 4 ? [] : [5, 4] })));
        curve(ctx, PT, f, -1, 2.4, C.WHITE, { width: 3 });
        mt(ctx, '√(1 + x)', PT.X(2.35), PT.Y(f(2.35)) + 18, C.WHITE, { size: 14.5, align: 'right' });
        mt(ctx, 'degree 4', PT.X(1.75), PT.Y(Pk(4)(1.75)) + 20, K.p, { size: 14, align: 'right' });
        sans(ctx, '|x| < 1: the series converges', lx, 422, K.s, { size: 13.5 });
        head(ctx, 'coefficients of the series', rx, 76);
        slots(ctx, 512, 110, ['1', '1/2', '-1/8', '1/16', '-5/128'], { cw: 76, ch: 36, size: 15, color: i => (i < 3 ? K.p : K.bad), textColor: i => (i < 3 ? K.p : K.bad) });
        ['x^{0}', 'x^{1}', 'x^{2}', 'x^{3}', 'x^{4}'].forEach((t, i) => mt(ctx, t, 512 + i * 82 + 38, 164, C.GREY_B, { size: 14 }));
        cross(ctx, 512 + 3 * 82 + 38, 128, 22, K.bad); cross(ctx, 512 + 4 * 82 + 38, 128, 22, K.bad);
        rows(ctx, [
          ['put x = N with N^{3} = 0:', C.GREY_B, 14, 'sans'],
          ['every term N^{k} with k ≥ 3 is 0', K.bad],
          ['R = I + N/2 - N^{2}/8, a finite sum', K.p, 16],
          ['the series is only a guide; 8.39 proves', C.GREY_B, 14, 'sans'],
          ['R^{2} = I + N by pure algebra', K.s]], rx, 222, { lh: 40 });
      });
      // ---- steps 1-2: the table of products for m = 4
      fade(ctx, R(p, 1, 2), () => {
        head(ctx, p.st < 1.5 ? '(I + a_{1}N + a_{2}N^{2} + a_{3}N^{3})^{2},  N^{4} = 0' : 'with a_{1} = 1/2, a_{2} = -1/8, a_{3} = 1/16', lx, 76);
        fade(ctx, W(p, 1), () => table(ctx, p, false));
        fade(ctx, W(p, 2), () => table(ctx, p, true));
        fade(ctx, W(p, 2), () => rows(ctx, [['N^{1}: 1/2 + 1/2 = 1,   N^{2}: -1/8 + 1/4 - 1/8 = 0', C.GREY_A, 14], ['N^{3}: 1/16 - 1/16 - 1/16 + 1/16 = 0', C.GREY_A, 14]], lx, 404, { lh: 26 }));
        fade(ctx, W(p, 1), () => rows(ctx, [['a_{0} = 1;  cells with i + j ≥ 4 vanish', K.bad, 14]], lx, 410));
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, 'collect the anti-diagonals', rx, 76);
        rows(ctx, [
          ['I', C.GREY_A],
          ['+ 2a_{1} N', K.v],
          ['+ (2a_{2} + a_{1}^{2}) N^{2}', K.U],
          ['+ (2a_{3} + 2a_{1}a_{2}) N^{3}', K.w],
          ['general k:  2a_{k} + Σ a_{j}a_{k-j}  (1 ≤ j ≤ k - 1)', C.GREY_B, 14],
          ['the last power kept is N^{m-1}', C.GREY_B, 14, 'sans']], rx, 130, { lh: 42 });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, 'match with I + N, one power at a time', rx, 76);
        rows(ctx, [
          ['2a_{1} = 1   ⇒   a_{1} = 1/2', K.v],
          ['2a_{2} + a_{1}^{2} = 0   ⇒   a_{2} = -1/8', K.U],
          ['2a_{3} + 2a_{1}a_{2} = 0   ⇒   a_{3} = 1/16', K.w]], rx, 116, { lh: 34 });
        sans(ctx, 'the 4 × 4 shift N (N^{4} = 0):  R = I + N/2 - N^{2}/8 + N^{3}/16', rx, 228, C.GREY_B, { size: 13.5 });
        mt(ctx, 'R =', 554, 304, K.p, { align: 'right' });
        matrix(ctx, 560, 252, [['1', '1/2', '-1/8', '1/16'], ['0', '1', '1/2', '-1/8'], ['0', '0', '1', '1/2'], ['0', '0', '0', '1']], { cw: 44, ch: 26, size: 13.5, color: () => K.p });
        mt(ctx, 'R^{2} =', 802, 304, K.s, { align: 'right' });
        matrix(ctx, 808, 252, [['1', '1', '0', '0'], ['0', '1', '1', '0'], ['0', '0', '1', '1'], ['0', '0', '0', '1']], { cw: 28, ch: 26, size: 13.5, color: (r, c) => (c === r + 1 ? K.s : C.GREY_B) });
        sans(ctx, '= I + N', 864, 380, K.s, { size: 14 });
      });
      // ---- steps 3-4: an invertible T on C^3 and its square root
      fade(ctx, R(p, 3, 4), () => {
        head(ctx, 'eigenvalues of T in C:  4 and -1, never 0', lx, 76);
        PC.draw(ctx);
        sans(ctx, 'Re', PC.x + PC.w - 4, PC.Y(0) - 12, C.GREY_C, { align: 'right', size: 13 });
        sans(ctx, 'Im', PC.X(0) + 8, PC.y + 12, C.GREY_C, { align: 'left', size: 13 });
        [-2, -1, 1, 2, 3, 4].forEach(v => mt(ctx, String(v), PC.X(v), PC.Y(0) + 14, C.GREY_C, { size: 13 }));
        mt(ctx, 'i', PC.X(0) - 10, PC.Y(1), C.GREY_C, { size: 13 }); mt(ctx, '-i', PC.X(0) - 12, PC.Y(-1), C.GREY_C, { size: 13 });
        dot(ctx, PC.X(4), PC.Y(0), K.e, 7); dot(ctx, PC.X(-1), PC.Y(0), K.e, 7);
        mt(ctx, 'λ_{1} = 4', PC.X(4), PC.Y(0) - 18, K.e);
        mt(ctx, 'λ_{2} = -1', PC.X(-1) - 6, PC.Y(0) - 18, K.e, { align: 'right' });
        dot(ctx, PC.X(0), PC.Y(0), K.bad, 6, { hollow: true });
        fade(ctx, W(p, 3), () => sans(ctx, '0 is not an eigenvalue: T is invertible', lx, 446, K.bad, { size: 13.5 }));
        fade(ctx, W(p, 4), () => {
          dot(ctx, PC.X(2), PC.Y(0), K.s, 7); dot(ctx, PC.X(0), PC.Y(1), K.s, 7);
          dot(ctx, PC.X(-2), PC.Y(0), K.s, 5, { hollow: true }); dot(ctx, PC.X(0), PC.Y(-1), K.s, 5, { hollow: true });
          bow(ctx, PC.X(4) - 4, PC.Y(0) + 8, PC.X(2) + 6, PC.Y(0) + 8, K.s, { bend: -36 });
          bow(ctx, PC.X(-1) + 4, PC.Y(0) - 8, PC.X(0) - 6, PC.Y(1) + 4, K.s, { bend: -18 });
          mt(ctx, '√4 = 2', PC.X(3), PC.Y(0) + 58, K.s);
          mt(ctx, '√(-1) = i', PC.X(0) + 10, PC.Y(1) - 16, K.s, { align: 'left' });
          sans(ctx, 'hollow: the other choices -2 and -i also work', lx, 446, C.GREY_B, { size: 13.5 });
        });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, 'split C^{3} into G(4, T) and G(-1, T)', rx, 76);
        mt(ctx, 'M(T) =', 660, 146, K.T, { align: 'right' });
        matrix(ctx, 668, 110, [['4', '1', '0'], ['0', '4', '0'], ['0', '0', '-1']], { cw: 44, ch: 26, color: (r, c) => (r < 2 && c < 2 ? K.U : r === 2 && c === 2 ? K.w : C.GREY_C), bg: (r, c) => (r < 2 && c < 2 ? K.U : r === 2 && c === 2 ? K.w : null) });
        rows(ctx, [
          ['G(4, T) = span(e_{1}, e_{2}),   G(-1, T) = span(e_{3})', C.GREY_A, 14.5],
          ['T|_{G(4, T)} = 4(I + N_{1}),  N_{1} = (T - 4I)/4', K.U],
          ['M(N_{1}) = [[0, 1/4], [0, 0]],   N_{1}^{2} = 0', K.U],
          ['T|_{G(-1, T)} = -1(I + N_{2}),  N_{2} = 0', K.w]], rx, 236, { lh: 44 });
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, 'glue S = √λ_{k} R_{k} on each G(λ_{k}, T)', rx, 76);
        rows(ctx, [
          ['R_{1} = I + N_{1}/2 = [[1, 1/8], [0, 1]],   R_{2} = I', K.p, 14.5],
          ['S = 2R_{1} on G(4, T),   S = i on G(-1, T)', K.s, 14.5]], rx, 112, { lh: 30 });
        mt(ctx, 'M(S) =', 600, 224, K.s, { align: 'right' });
        matrix(ctx, 606, 190, [['2', '1/4', '0'], ['0', '2', '0'], ['0', '0', 'i']], { cw: 40, ch: 24, color: () => K.s });
        mt(ctx, 'M(S^{2}) =', 790, 224, K.T, { align: 'right' });
        matrix(ctx, 796, 190, [['4', '1', '0'], ['0', '4', '0'], ['0', '0', '-1']], { cw: 38, ch: 24, color: () => K.T });
        rows(ctx, [
          ['2^{2} R_{1}^{2} = 4(I + N_{1}) = T on G(4, T)', K.U],
          ['i^{2} = -1 = T on G(-1, T)', K.w],
          ['S^{2} = T on each piece, hence on C^{3}', K.hi, 16]], rx, 318, { lh: 40 });
      });
    }, { st: 0 });
    const n = F.note(s, 'When x is replaced by nilpotent N (N^{m} = 0), all terms N^{k} with k ≥ m vanish, leaving a finite sum.');
    s.step('8.40 Taylor series motivation: √(1 + x) = 1 + (1/2)x − (1/8)x<sup>2</sup> + (1/16)x<sup>3</sup> − (5/128)x<sup>4</sup> + … for |x| &lt; 1.', t => {
      F.say(t, n, 'When x is replaced by nilpotent N (N^{m} = 0), all terms N^{k} with k ≥ m vanish, leaving a finite sum.');
    });
    s.step('8.39 Rigorous algebraic proof: expand (I + a<sub>1</sub> N + a<sub>2</sub> N<sup>2</sup> + ⋯ + a<sub>m−1</sub> N<sup>m−1</sup>)<sup>2</sup> using N<sup>m</sup> = 0:', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, '= I + 2 a_{1} N + (2 a_{2} + a_{1}^{2}) N^{2} + ⋯ + (2 a_{m−1} + Σ_{j=1}^{m−2} a_{j} a_{m−1−j}) N^{m−1}.');
    });
    s.step('8.39 Match coefficients of I + N sequentially (dividing by 2 at each step): a<sub>1</sub> = 1/2, then 2 a<sub>k</sub> = −Σ<sub>j=1</sub><sup>k−1</sup> a<sub>j</sub> a<sub>k−j</sub> for k = 2, …, m-1.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Thus (I + a_{1} N + ⋯ + a_{m−1} N^{m−1})^{2} = I + N for every nilpotent N ∈ L(V) with N^{m} = 0.');
    });
    s.step('8.41 Let F = C and T ∈ L(V) invertible: split V = G(λ<sub>1</sub>, T) ⊕ ⋯ ⊕ G(λ<sub>m</sub>, T) (8.22), where every λ<sub>k</sub> ≠ 0 because T is invertible.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'On G(λ_{k}, T), define N_{k} = (T|_{G(λk, T)} − λ_{k} I) / λ_{k}, a nilpotent operator (8.22c).');
    });
    s.step('8.41 Pick a complex √(λ<sub>k</sub>) and a square root R<sub>k</sub> of I + N<sub>k</sub> (8.39), so R<sub>k</sub><sup>2</sup> = I + N<sub>k</sub>, and glue: S u<sub>k</sub> = √(λ<sub>k</sub>) R<sub>k</sub> u<sub>k</sub> for u<sub>k</sub> ∈ G(λ<sub>k</sub>, T).', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'S^{2} u_{k} = λ_{k} R_{k}^{2} u_{k} = λ_{k} (I + N_{k}) u_{k} = T u_{k} ⇒ S^{2} = T on each G(λ_{k}, T), hence on V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 7: 8.42-8.46
  (function () {
    if (!document.getElementById('s-nilpotent-cycles-and-jordan-form-842-846')) return;
    const s = new Scene('#s-nilpotent-cycles-and-jordan-form-842-846');
    F.title(s, 'Sections 8.42-8.46: chains give Jordan blocks, a nilpotent T splits as U plus W, and Jordan form');
    // 8.45 example: T(x_1, x_2, x_3) = (x_2, 0, 0), m = 2, u = e_2, Tu = e_1, phi(x) = x_1 + x_3.
    const PJ = view3(262, 286, 74);
    const AX = [-1.2, 2.4, -1.4, 2.4, -1.4, 1.9];
    const Uplane = (ctx, a = 1) => fade(ctx, a, () => patch(ctx, PJ, [0.6, 0.5, 0], [1.6, 0, 0], [0, 1.7, 0], K.U, { fa: 0.16 }));
    const Wline = (ctx, wd = 3) => line3(ctx, PJ, [1, 0, -1], -1.3, 1.3, K.w, { width: wd });
    function lane(ctx, y, title, col, stops, mlab) {
      panel(ctx, 50, y - 40, 400, 100, { color: col });
      tx(ctx, title, 64, y - 22, { size: 14.5, color: col, align: 'left' });
      const x0 = 110, gap = (400 - 120) / Math.max(1, stops.length - 1);
      stops.forEach((st, i) => {
        const x = x0 + i * gap;
        if (st === '0') mt(ctx, '0', x, y + 16, K.bad, { size: 20 });
        else { dot(ctx, x, y + 16, col, 5); mt(ctx, st, x, y + 40, col, { size: 14.5 }); }
        if (i < stops.length - 1) {
          vec(ctx, x + gap - 12, y + 16, x + 12, y + 16, K.T, { width: 2.2 });
          mt(ctx, mlab, x + gap / 2, y, K.T, { size: 14 });
        }
      });
    }
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0: one chain is one Jordan block
      fade(ctx, W(p, 0), () => {
        head(ctx, 'the chain of u = e_{1} under N of 8.15(b)', lx, 76);
        chain(ctx, 50, 150, [{ zero: '0' }, { lab: 'N^{2}u', vals: ['-54', '-18', '-36'], color: K.bad }, { lab: 'Nu', vals: ['-3', '-7', '4'] }, { lab: 'u', vals: ['1', '0', '0'] }], { mlab: 'N', gap: 70, w: 46, rev: true });
        sans(ctx, 'basis in the order (N^{2}u, Nu, u)', lx, 284, C.GREY_B);
        rows(ctx, [
          ['N(N^{2}u) = N^{3}u = 0', K.bad],
          ['N(Nu) = N^{2}u: 1 in row 1 of column 2', C.GREY_A],
          ['N(u) = Nu: 1 in row 2 of column 3', C.GREY_A]], lx, 330, { lh: 34 });
        head(ctx, '8.43-8.44: zeros on the diagonal, 1s above', rx, 76);
        mt(ctx, 'M(N) =', 650, 148, K.T, { align: 'right' });
        matrix(ctx, 658, 110, [['0', '1', '0'], ['0', '0', '1'], ['0', '0', '0']], { cw: 44, ch: 26, color: (r, c) => (c === r + 1 ? K.hi : C.GREY_C), bg: (r, c) => (c === r + 1 ? K.hi : null) });
        mt(ctx, 'add λI:', 650, 290, K.e, { align: 'right' });
        matrix(ctx, 658, 252, [['λ', '1', '0'], ['0', 'λ', '1'], ['0', '0', 'λ']], { cw: 44, ch: 26, color: (r, c) => (r === c ? K.e : c === r + 1 ? K.hi : C.GREY_C) });
        sans(ctx, 'a Jordan block for λ', rx, 364, K.e);
        sans(ctx, 'checked in numpy: B^{-1}NB = M(N) for B = (N^{2}u, Nu, u)', rx, 446, C.GREY_C, { size: 13 });
      });
      // ---- steps 1-3: the 8.45 construction for T(x_1, x_2, x_3) = (x_2, 0, 0)
      fade(ctx, R(p, 1, 3), () => {
        head(ctx, 'T(x_{1}, x_{2}, x_{3}) = (x_{2}, 0, 0),  T^{2} = 0,  m = 2', lx, 76, K.T);
        axes3(ctx, PJ, AX, { labels: false });
        Uplane(ctx, 1);
        mt(ctx, 'U = span(u, Tu)', 410, 364, K.U, { size: 14 });
        dot(ctx, ...PJ(0, 0, 0), K.hi, 5);
      });
      fade(ctx, R(p, 1, 2), () => {
        V3(ctx, PJ, [0, 0, 0], [0, 1, 0], K.v, { width: 3.2 });
        V3(ctx, PJ, [0, 0, 0], [1, 0, 0], K.v, { width: 3.2 });
        T3(ctx, PJ, [0, 1, 0], 'u = e_{2}', K.v, 8, -14);
        T3(ctx, PJ, [1, 0, 0], 'Tu = e_{1}', K.v, -10, 8, { align: 'right' });
        bow(ctx, ...PJ(0, 1, 0), ...PJ(1, 0, 0), K.T, { bend: -30 });
      });
      fade(ctx, R(p, 2, 3), () => Wline(ctx, 3.2));
      fade(ctx, W(p, 2), () => {
        patch(ctx, PJ, [0, 0, 0], [1.1, 0, -1.1], [0, 1.5, 0], C.MAROON, { fa: 0.12, dash: [5, 4] });
        T3(ctx, PJ, [1.3, 0, -1.3], 'W = span((1, 0, -1))', K.w, 10, 10, { align: 'left', size: 14 });
        mt(ctx, 'maroon: φ = 0, i.e. x_{1} + x_{3} = 0', lx, 446, C.MAROON_A, { size: 14 });
      });
      fade(ctx, W(p, 3), () => {
        const v = [1, 1, 1], a = [2, 1, 0], b = [-1, 0, 1];
        S3(ctx, PJ, a, v, K.w, { dash: [5, 4], width: 1.5 });
        S3(ctx, PJ, b, v, K.U, { dash: [5, 4], width: 1.5 });
        V3(ctx, PJ, [0, 0, 0], a, K.U, { width: 3 });
        V3(ctx, PJ, [0, 0, 0], b, K.w, { width: 3 });
        V3(ctx, PJ, [0, 0, 0], v, K.v, { width: 3.4 });
        T3(ctx, PJ, v, 'v = (1, 1, 1)', K.v, 8, -12, { align: 'left' });
        T3(ctx, PJ, a, '(2, 1, 0) ∈ U', K.U, -6, 16, { align: 'right' });
        T3(ctx, PJ, b, '(-1, 0, 1) ∈ W', K.w, -8, -6, { align: 'right' });
        T3(ctx, PJ, [1.3, 0, -1.3], 'W', K.w, 10, 10, { align: 'left', size: 15 });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, '8.45: start the induction', rx, 76);
        rows(ctx, [
          ['m = 2 is the smallest power with T^{m} = 0', C.GREY_A],
          ['u = e_{2}:  T^{m-1}u = Tu = e_{1} ≠ 0', K.v],
          ['(Tu, u) = (e_{1}, e_{2}) is linearly independent', C.GREY_B, 14, 'sans'],
          ['U = span(u, Tu) = {(x_{1}, x_{2}, 0)}', K.U],
          ['T maps U into U: e_{2} ↦ e_{1} ↦ 0', K.T],
          ['needed: a T-invariant W with V = U ⊕ W', K.hi]], rx, 124, { lh: 44 });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, 'a functional φ chooses W', rx, 76, C.MAROON_A);
        rows(ctx, [
          ['on U:  φ(Tu) = φ(e_{1}) = 1,  φ(u) = φ(e_{2}) = 0', C.MAROON_A, 14.5],
          ['extend to V:  φ(e_{3}) = 1,  so φ(x) = x_{1} + x_{3}', C.MAROON_A, 14.5],
          ['W = {v : φ(v) = 0 and φ(Tv) = 0}', K.w],
          ['φ(Tv) = φ(x_{2}, 0, 0) = x_{2}', C.GREY_A],
          ['W = {x_{1} + x_{3} = 0, x_{2} = 0} = span((1, 0, -1))', K.w, 14.5],
          ['T(1, 0, -1) = (0, 0, 0) ∈ W: invariant', K.s]], rx, 124, { lh: 44 });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, 'U and W meet only in 0, and dim W ≥ 3 - 2', rx, 76);
        rows(ctx, [
          ['v = c_{0}u + c_{1}Tu = (c_{1}, c_{0}, 0) in W:', C.GREY_A],
          ['φ(Tv) = c_{0} = 0,  then φ(v) = c_{1} = 0', K.bad],
          ['W = null L,  Lv = (φ(v), φ(Tv)) ∈ F^{2}', C.MAROON_A],
          ['so V = U ⊕ W; T|_{W} = 0 is a 1 × 1 block', K.hi]], rx, 124, { lh: 42 });
        sans(ctx, 'basis (Tu, u, w) = (e_{1}, e_{2}, (1, 0, -1)):', rx, 316, C.GREY_B, { size: 13.5 });
        matrix(ctx, 646, 334, [['0', '1', '0'], ['0', '0', '0'], ['0', '0', '0']], { cw: 44, ch: 24, color: (r, c) => (r === 0 && c === 1 ? K.hi : C.GREY_C), bg: (r, c) => (r < 2 && c < 2 ? K.U : r === 2 && c === 2 ? K.w : null) });
      });
      // ---- step 4: Jordan form of the operator of Example 8.24
      fade(ctx, W(p, 4), () => {
        head(ctx, 'Example 8.24: one chain in each G(λ, T)', lx, 76);
        lane(ctx, 150, 'G(6, T):  T - 6I, chain of length 2', K.U, ['0', '3e_{1}', 'e_{2}'], 'T - 6I');
        lane(ctx, 300, 'G(7, T):  T - 7I, chain of length 1', K.w, ['0', '(10, 2, 1)'], 'T - 7I');
        sans(ctx, 'Jordan basis ((3, 0, 0), (0, 1, 0), (10, 2, 1))', lx, 440, K.v);
        head(ctx, '8.46: concatenate, then add λ_{k}I', rx, 76);
        mt(ctx, 'M(T) =', 646, 170, K.T, { align: 'right' });
        matrix(ctx, 654, 122, [['6', '1', '0'], ['0', '6', '0'], ['0', '0', '7']], { cw: 52, ch: 32, size: 17, color: (r, c) => (r === c ? K.e : r === 0 && c === 1 ? K.hi : C.GREY_C), bg: (r, c) => (r < 2 && c < 2 ? K.U : r === 2 && c === 2 ? K.w : null) });
        rows(ctx, [
          ['Jordan blocks [[6, 1], [0, 6]] and [7]', K.e],
          ['T(0, 1, 0) = (3, 6, 0) = 1 · (3, 0, 0) + 6 · (0, 1, 0)', C.GREY_A, 14],
          ['every T on a complex V has such a basis', K.s, 14, 'sans']], rx, 290, { lh: 40 });
      });
    }, { st: 0 });
    const n = F.note(s, 'Adding λ I puts λ on diagonal and 1s on superdiagonal (a Jordan block for λ).');
    s.step('8.42-8.44 A single cycle basis (T<sup>m−1</sup>u, T<sup>m−2</sup>u, …, Tu, u) with T<sup>m</sup> u = 0 maps the 1st vector to 0 and each later vector to the one before it, so M(T) has 0s on the diagonal and 1s on the superdiagonal.', t => {
      F.say(t, n, 'Adding λ I puts λ on diagonal and 1s on superdiagonal (a Jordan block for λ).');
    });
    s.step('8.45 Proof that nilpotent T has a Jordan basis (induct on dim V): let m be the smallest integer with T<sup>m</sup> = 0, and pick u ∈ V with T<sup>m−1</sup>u ≠ 0.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'By Ex 8A.2, (T^{m−1}u, …, Tu, u) is a basis of T-invariant U = span(u, Tu, …, T^{m−1}u).');
    });
    s.step("8.45 Define φ ∈ U′ by φ(T<sup>m−1</sup>u) = 1 and φ(T<sup>k</sup> u) = 0 for 0 ≤ k &lt; m-1; extend φ to V′ and set W = {v ∈ V : φ(T<sup>k</sup> v) = 0 for k = 0, …, m-1}.", t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Since T^{m} = 0 on V, v ∈ W ⇒ φ(T^{k}(Tv)) = φ(T^{k+1}v) = 0 for all 0 ≤ k ≤ m-1, so W is T-invariant.');
    });
    s.step('8.45 Direct sum check V = U ⊕ W: if v = c<sub>0</sub> u + ⋯ + c<sub>m−1</sub> T<sup>m−1</sup>u in U ∩ W, testing φ(T<sup>m−1</sup>v), φ(T<sup>m−2</sup>v), … in turn gives c<sub>0</sub> = c<sub>1</sub> = ⋯ = c<sub>m−1</sub> = 0.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'And W = null L for Lv = (φ(v), φ(Tv), …, φ(T^{m−1}v)) in F^{m}, so dim W ≥ dim V − m and V = U ⊕ W.');
    });
    s.step('8.46 Proof of Complex Jordan Form: split V = G(λ<sub>1</sub>, T) ⊕ ⋯ ⊕ G(λ<sub>m</sub>, T) (8.22) and apply 8.45 to each nilpotent (T − λ<sub>k</sub> I)|<sub>G(λ<sub>k</sub>, T)</sub>.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Adding λ_{k} I on each G(λ_{k}, T) and concatenating bases produces a Jordan basis for T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 8: 8.47-8.55
  (function () {
    if (!document.getElementById('s-trace-cyclic-and-eigensum-847-855')) return;
    const s = new Scene('#s-trace-cyclic-and-eigensum-847-855');
    F.title(s, 'Sections 8.47-8.55: tr(AB) = tr(BA), so tr T is basis free and equals the sum of the eigenvalues');
    const PB = plane({ x: 60, y: 100, w: 380, h: 300, xr: [-0.8, 3.6], yr: [-0.6, 3.4] });
    const PC = plane({ x: 60, y: 96, w: 380, h: 320, xr: [-0.8, 5.8], yr: [-3.6, 3.6] });
    const PO = plane({ x: 60, y: 100, w: 380, h: 300, xr: [-0.9, 3.2], yr: [-0.5, 2.6] });
    const c30 = Math.cos(Math.PI / 6), s30 = Math.sin(Math.PI / 6);
    const e1 = [c30, s30], e2 = [-s30, c30], Te1 = [2 * c30 + s30, c30 + 2 * s30], Te2 = [-2 * s30 + c30, -s30 + 2 * c30];
    const arr = (ctx, P, a, b, color, o) => vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o);
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0: the products A_{j,k} B_{k,j}
      fade(ctx, W(p, 0), () => {
        head(ctx, 'all products A_{j,k}B_{k,j}', lx, 76);
        mt(ctx, 'A =', 90, 128, K.v, { align: 'right' });
        matrix(ctx, 96, 106, [['1', '2', '1'], ['3', '1', '2']], { cw: 34, ch: 22, color: () => K.v });
        mt(ctx, 'B =', 300, 136, K.w, { align: 'right' });
        matrix(ctx, 306, 102, [['2', '1'], ['1', '1'], ['1', '2']], { cw: 34, ch: 22, color: () => K.w });
        const g = [[2, 2, 1], [3, 1, 4]], gx = 120, gy = 214, c = 62, h = 48;
        for (let j = 0; j < 2; j++) for (let k = 0; k < 3; k++) {
          box(ctx, gx + k * c + 2, gy + j * h + 2, c - 4, h - 4, C.GREY_B, { fa: 0.12, stroke: true, width: 1 });
          mt(ctx, String(g[j][k]), gx + k * c + c / 2, gy + j * h + h / 2, C.WHITE, { size: 17 });
          if (j === 0) mt(ctx, 'k = ' + (k + 1), gx + k * c + c / 2, gy - 14, C.GREY_C, { size: 13.5 });
        }
        mt(ctx, 'j = 1', gx - 10, gy + h / 2, C.GREY_C, { size: 13.5, align: 'right' });
        mt(ctx, 'j = 2', gx - 10, gy + 1.5 * h, C.GREY_C, { size: 13.5, align: 'right' });
        [5, 8].forEach((v, j) => { vec(ctx, gx + 3 * c + 4, gy + j * h + h / 2, gx + 3 * c + 32, gy + j * h + h / 2, K.v, { width: 2, head: 8 }); mt(ctx, String(v), gx + 3 * c + 44, gy + j * h + h / 2, K.v, { size: 17 }); });
        [5, 3, 5].forEach((v, k) => { vec(ctx, gx + k * c + c / 2, gy + 2 * h + 4, gx + k * c + c / 2, gy + 2 * h + 30, K.w, { width: 2, head: 8 }); mt(ctx, String(v), gx + k * c + c / 2, gy + 2 * h + 44, K.w, { size: 17 }); });
        sans(ctx, 'row sums: diagonal of AB', 458, gy + 2 * h + 24, K.v, { size: 13.5, align: 'right' });
        sans(ctx, 'column sums: diagonal of BA', lx, 432, K.w, { size: 13.5 });
        mt(ctx, '5 + 8 = 13 = 5 + 3 + 5', lx, 456, K.s);
        head(ctx, 'two different products, one trace', rx, 76);
        mt(ctx, 'AB =', 560, 150, K.v, { align: 'right' });
        matrix(ctx, 568, 126, [['5', '5'], ['9', '8']], { cw: 40, ch: 24, color: (r, c) => (r === c ? K.v : C.GREY_C), bg: (r, c) => (r === c ? K.v : null) });
        mt(ctx, 'tr(AB) = 5 + 8 = 13', 790, 150, K.v, { size: 15 });
        mt(ctx, 'BA =', 560, 250, K.w, { align: 'right' });
        matrix(ctx, 568, 214, [['5', '5', '4'], ['4', '3', '3'], ['7', '4', '5']], { cw: 40, ch: 24, color: (r, c) => (r === c ? K.w : C.GREY_C), bg: (r, c) => (r === c ? K.w : null) });
        mt(ctx, 'tr(BA) = 5 + 3 + 5 = 13', 806, 250, K.w, { size: 15 });
        rows(ctx, [
          ['both traces add up the same six products', C.GREY_B, 14, 'sans'],
          ['Σ_{j} Σ_{k} A_{j,k}B_{k,j} = Σ_{k} Σ_{j} B_{k,j}A_{j,k}', K.s]], rx, 350, { lh: 34 });
      });
      // ---- step 1: change of basis does not change the trace
      fade(ctx, W(p, 1), () => {
        head(ctx, 'T with M(T) = [[2, 1], [1, 2]], new basis u_{1}, u_{2}', lx, 76);
        PB.draw(ctx);
        arr(ctx, PB, [0, 0], [1, 0], K.v, { width: 3.2 });
        arr(ctx, PB, [0, 0], [1, 1], K.v, { width: 3.2 });
        arr(ctx, PB, [0, 0], [2, 1], K.w, { width: 3 });
        arr(ctx, PB, [0, 0], [3, 3], K.w, { width: 2.4 });
        seg(ctx, PB.X(1), PB.Y(0), PB.X(2), PB.Y(1), K.w, { dash: [4, 4], width: 1.4 });
        mt(ctx, 'u_{1} = (1, 0)', PB.X(1), PB.Y(0) + 18, K.v, { size: 14.5 });
        mt(ctx, 'u_{2} = (1, 1)', PB.X(1) - 8, PB.Y(1) - 2, K.v, { size: 14.5, align: 'right' });
        mt(ctx, 'Tu_{1} = (2, 1) = u_{1} + u_{2}', PB.X(2) + 8, PB.Y(1) + 14, K.w, { size: 14.5, align: 'left' });
        mt(ctx, 'Tu_{2} = (3, 3) = 3u_{2}', PB.X(3) - 8, PB.Y(3) - 4, K.w, { size: 14.5, align: 'right' });
        head(ctx, 'M(T, (u_{k})) = A^{-1} M A', rx, 76);
        const y = 120;
        matrix(ctx, 512, y, [['1', '-1'], ['0', '1']], { cw: 36, ch: 26, color: () => C.GREY_A });
        matrix(ctx, 594, y, [['2', '1'], ['1', '2']], { cw: 36, ch: 26, color: (r, c) => (r === c ? K.v : C.GREY_C), bg: (r, c) => (r === c ? K.v : null) });
        matrix(ctx, 676, y, [['1', '1'], ['0', '1']], { cw: 36, ch: 26, color: () => C.GREY_A });
        mt(ctx, '=', 768, y + 26, C.GREY_A, { size: 18 });
        matrix(ctx, 790, y, [['1', '0'], ['1', '3']], { cw: 36, ch: 26, color: (r, c) => (r === c ? K.w : C.GREY_C), bg: (r, c) => (r === c ? K.w : null) });
        sans(ctx, 'A^{-1}', 548, y + 72, C.GREY_B); sans(ctx, 'M', 630, y + 72, K.v); sans(ctx, 'A', 712, y + 72, C.GREY_B); sans(ctx, 'columns: Tu_{1}, Tu_{2}', 826, y + 72, K.w, { size: 13 });
        rows(ctx, [
          ['tr((A^{-1}M)A) = tr(A(A^{-1}M)) = tr M', K.s],
          ['2 + 2 = 4 = 1 + 3', K.hi, 17],
          ['tr T := tr M(T) is the same in every basis', C.GREY_B, 14, 'sans']], rx, 290, { lh: 44 });
      });
      // ---- step 2: upper-triangular matrices show the eigenvalues d_k times
      fade(ctx, W(p, 2), () => {
        head(ctx, 'Example 8.24: an upper-triangular M(T)', lx, 76);
        matrix(ctx, 160, 110, [['6', '3', '4'], ['0', '6', '2'], ['0', '0', '7']], { cw: 52, ch: 32, size: 17, color: (r, c) => (r === c ? K.e : C.GREY_C), bg: (r, c) => (r === c ? K.e : null) });
        const bx = 90, by = 290, u = 14;
        [[6, K.U], [6, K.U], [7, K.w]].forEach(([v, col], i) => {
          const xs = bx + (i === 0 ? 0 : i === 1 ? 6 * u : 12 * u);
          box(ctx, xs, by, v * u, 34, col, { fa: 0.35, stroke: true });
          mt(ctx, String(v), xs + v * u / 2, by + 17, col, { size: 16 });
        });
        seg(ctx, bx, by + 50, bx + 19 * u, by + 50, K.s, { width: 2 });
        mt(ctx, 'tr T = 6 + 6 + 7 = 2 · 6 + 1 · 7 = 19', lx, by + 74, K.s);
        mt(ctx, 'q(z) = (z - 6)^{2}(z - 7) = z^{3} - 19z^{2} + 120z - 252', lx, by + 112, K.p, { size: 14 });
        sans(ctx, 'the z^{2} coefficient is -tr T', lx, by + 140, K.p, { size: 13.5 });
        head(ctx, '8.52-8.54: tr T = d_{1}λ_{1} + .. + d_{m}λ_{m}', rx, 76);
        rows(ctx, [
          ['F = C: pick a basis with M(T) upper-triangular (5.44)', C.GREY_B, 14, 'sans'],
          ['λ_{k} appears d_{k} = dim G(λ_{k}, T) times (8.31)', K.e],
          ['tr T = sum of the diagonal = Σ d_{k}λ_{k}', K.s],
          ['q(z) = Π (z - λ_{k}) over the diagonal', K.p],
          ['the z^{n-1} coefficient of q is -(sum of the λ\'s)', K.p, 14.5],
          ['so tr T = -(coefficient of z^{n-1} in q)', K.hi]], rx, 130, { lh: 44 });
      });
      // ---- step 3: the 3 x 3 example with complex eigenvalues
      fade(ctx, W(p, 3), () => {
        head(ctx, 'eigenvalues of M in C, added head to tail', lx, 76);
        PC.draw(ctx);
        sans(ctx, 'Re', PC.x + PC.w - 4, PC.Y(0) - 12, C.GREY_C, { align: 'right', size: 13 });
        sans(ctx, 'Im', PC.X(0) + 8, PC.y + 12, C.GREY_C, { align: 'left', size: 13 });
        [1, 2, 3, 4, 5].forEach(v => mt(ctx, String(v), PC.X(v), PC.Y(0) + 14, C.GREY_C, { size: 13 }));
        [3, -3].forEach(v => mt(ctx, (v > 0 ? '' : '-') + '3i', PC.X(0) - 14, PC.Y(v), C.GREY_C, { size: 13 }));
        [[1, 0], [2, 3], [2, -3]].forEach(([a, b]) => dot(ctx, PC.X(a), PC.Y(b), K.e, 6));
        mt(ctx, '1', PC.X(1), PC.Y(0) - 16, K.e);
        mt(ctx, '2 + 3i', PC.X(2) - 8, PC.Y(3), K.e, { align: 'right' });
        mt(ctx, '2 - 3i', PC.X(2) - 8, PC.Y(-3), K.e, { align: 'right' });
        arr(ctx, PC, [0, 0], [1, 0], K.s, { width: 3 });
        arr(ctx, PC, [1, 0], [3, 3], K.s, { width: 3 });
        arr(ctx, PC, [3, 3], [5, 0], K.s, { width: 3 });
        dot(ctx, PC.X(5), PC.Y(0), K.hi, 7);
        mt(ctx, 'sum = 5', PC.X(5) - 4, PC.Y(0) + 34, K.hi, { size: 15.5 });
        head(ctx, '8.53: M = [[3, -1, -2], [3, 2, -3], [1, 2, 0]]', rx, 76);
        matrix(ctx, 640, 104, [['3', '-1', '-2'], ['3', '2', '-3'], ['1', '2', '0']], { cw: 46, ch: 28, size: 16, color: (r, c) => (r === c ? K.hi : C.GREY_C), bg: (r, c) => (r === c ? K.hi : null) });
        rows(ctx, [
          ['q(z) = z^{3} - 5z^{2} + 17z - 13', K.p],
          ['= (z - 1)(z^{2} - 4z + 13),  zeros 1, 2 ± 3i', K.e],
          ['diagonal: 3 + 2 + 0 = 5', K.hi],
          ['eigenvalues: 1 + (2 + 3i) + (2 - 3i) = 5', K.s],
          ['the imaginary parts cancel', C.GREY_B, 14, 'sans']], rx, 242, { lh: 40 });
      });
      // ---- step 4: an orthonormal basis
      fade(ctx, W(p, 4), () => {
        head(ctx, 'orthonormal e_{1}, e_{2} at 30°;  M(T) = [[2, 1], [1, 2]]', lx, 76);
        PO.draw(ctx);
        const ln = (d, col) => clipBox(ctx, PO.x, PO.y, PO.w, PO.h, () => seg(ctx, PO.X(-4 * d[0]), PO.Y(-4 * d[1]), PO.X(4 * d[0]), PO.Y(4 * d[1]), col, { dash: [4, 5], width: 1.1 }));
        ln(e1, K.v); ln(e2, K.v);
        const k1 = 2 + 2 * s30 * c30, k2 = 2 - 2 * s30 * c30;
        seg(ctx, PO.X(Te1[0]), PO.Y(Te1[1]), PO.X(k1 * e1[0]), PO.Y(k1 * e1[1]), K.s, { dash: [3, 3], width: 1.4 });
        seg(ctx, PO.X(Te2[0]), PO.Y(Te2[1]), PO.X(k2 * e2[0]), PO.Y(k2 * e2[1]), K.s, { dash: [3, 3], width: 1.4 });
        arr(ctx, PO, [0, 0], [k1 * e1[0], k1 * e1[1]], K.s, { width: 5, head: 0.1 });
        arr(ctx, PO, [0, 0], [k2 * e2[0], k2 * e2[1]], K.s, { width: 5, head: 0.1 });
        arr(ctx, PO, [0, 0], Te1, K.w, { width: 2.6 });
        arr(ctx, PO, [0, 0], Te2, K.w, { width: 2.6 });
        arr(ctx, PO, [0, 0], e1, K.v, { width: 3.2 });
        arr(ctx, PO, [0, 0], e2, K.v, { width: 3.2 });
        mt(ctx, 'e_{1}', PO.X(e1[0]) + 4, PO.Y(e1[1]) + 16, K.v);
        mt(ctx, 'e_{2}', PO.X(e2[0]) - 14, PO.Y(e2[1]), K.v);
        mt(ctx, 'Te_{1}', PO.X(Te1[0]) + 8, PO.Y(Te1[1]) - 4, K.w, { align: 'left' });
        mt(ctx, 'Te_{2}', PO.X(Te2[0]) + 8, PO.Y(Te2[1]) - 10, K.w, { align: 'left' });
        mt(ctx, '⟨Te_{1}, e_{1}⟩ = 2 + √3/2 ≈ 2.866', lx, 428, K.s, { size: 14.5 });
        mt(ctx, '⟨Te_{2}, e_{2}⟩ = 2 - √3/2 ≈ 1.134', lx, 452, K.s, { size: 14.5 });
        head(ctx, '8.55: diagonal entries are ⟨Te_{k}, e_{k}⟩', rx, 76);
        rows(ctx, [
          ['Te_{k} = ⟨Te_{k}, e_{1}⟩e_{1} + .. + ⟨Te_{k}, e_{n}⟩e_{n}', C.GREY_A, 14.5],
          ['so entry (k, k) of M(T, (e_{1}, .., e_{n})) is ⟨Te_{k}, e_{k}⟩', C.GREY_A, 14.5]], rx, 116, { lh: 30 });
        mt(ctx, 'M(T, (e_{1}, e_{2})) ≈', 700, 222, K.T, { align: 'right' });
        matrix(ctx, 708, 196, [['2.866', '0.5'], ['0.5', '1.134']], { cw: 66, ch: 26, color: (r, c) => (r === c ? K.s : C.GREY_C), bg: (r, c) => (r === c ? K.s : null) });
        rows(ctx, [
          ['2.866 + 1.134 = 4 = 2 + 2', K.hi, 17],
          ['any orthonormal basis gives the same sum', C.GREY_B, 14, 'sans'],
          ['tr T = ⟨Te_{1}, e_{1}⟩ + .. + ⟨Te_{n}, e_{n}⟩', K.s]], rx, 320, { lh: 40 });
      });
    }, { st: 0 });
    const n = F.note(s, 'Interchanging finite sums gives tr(AB) = Σ_{j=1}^{m} Σ_{k=1}^{n} A_{j,k} B_{k,j} = tr(BA).');
    s.step('8.47-8.49 For A ∈ F<sup>m,n</sup> and B ∈ F<sup>n,m</sup>, (AB)<sub>j,j</sub> = Σ<sub>k=1</sub><sup>n</sup> A<sub>j,k</sub> B<sub>k,j</sub> while (BA)<sub>k,k</sub> = Σ<sub>j=1</sub><sup>m</sup> B<sub>k,j</sub> A<sub>j,k</sub>.', t => {
      F.say(t, n, 'Interchanging finite sums gives tr(AB) = Σ_{j=1}^{m} Σ_{k=1}^{n} A_{j,k} B_{k,j} = tr(BA).');
    });
    s.step('8.50-8.51 Change of basis (3.84) gives M(T, (u<sub>k</sub>)) = A<sup>−1</sup> M(T, (v<sub>k</sub>)) A; apply 8.49 to the matrices A<sup>−1</sup> M and A:', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'tr((A^{−1} M) A) = tr(A (A^{−1} M)) = tr M → tr T := tr M(T) does not depend on the basis.');
    });
    s.step('8.52-8.54 When F = C, pick an upper-triangular basis for T (5.44): each eigenvalue λ<sub>k</sub> appears d<sub>k</sub> times on the diagonal (8.31).', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Hence tr T = Σ_{k=1}^{m} d_{k} λ_{k}, which equals −(coeff of z^{n−1}) in the characteristic polynomial.');
    });
    s.step('8.53 Worked 3x3 M = [[3,−1,−2],[3,2,−3],[1,2,0]] on C<sup>3</sup>: eigs are 1, 2 + 3i, 2 − 3i (each with multiplicity 1).', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Diagonal sum 3 + 2 + 0 = 5 matches eigenvalue sum 1 + (2 + 3i) + (2 − 3i) = 5.');
    });
    s.step('8.55 On any inner product space with ONB e<sub>1</sub>, …, e<sub>n</sub>, the k-th diagonal entry of M(T, (e<sub>1</sub>, …, e<sub>n</sub>)) is ⟨Te<sub>k</sub>, e<sub>k</sub>⟩.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Therefore tr T = ⟨Te_{1}, e_{1}⟩ + ⋯ + ⟨Te_{n}, e_{n}⟩ for every orthonormal basis e_{1}, …, e_{n} of V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 9: 8.56-8.57, Ex 8D.13
  (function () {
    if (!document.getElementById('s-commutator-obstruction-856-857')) return;
    const s = new Scene('#s-commutator-obstruction-856-857');
    F.title(s, 'Sections 8.56-8.57 and Exercise 8D.13: tr(ST) = tr(TS), so ST - TS = I needs infinite dimension');
    const PC = plane({ x: 70, y: 110, w: 360, h: 290, xr: [-1.6, 1.6], yr: [-0.6, 3.6] });
    const MX = (ctx, x, y, cells, lab, col, o = {}) => {
      mt(ctx, lab, x - 6, y + cells.length * (o.ch ?? 26) / 2 + 1, col, { align: 'right', size: 15 });
      matrix(ctx, x, y, cells, Object.assign({ cw: 36, ch: 26, color: (r, c) => (r === c ? col : C.GREY_C), bg: (r, c) => (r === c && cells[r][c] !== '0' ? col : null) }, o));
    };
    // The monomials 1, z, .., z^4 as nodes, with T = M_z forward (top) and S = D backward (bottom).
    function ladder(ctx, y, o = {}) {
      const xs = [80, 160, 240, 320, 400], lab = ['1', 'z', 'z^{2}', 'z^{3}', 'z^{4}'];
      xs.forEach((x, k) => { dot(ctx, x, y, K.v, 6); mt(ctx, lab[k], x, y + (o.labDown ? 22 : -22), K.v, { size: 16 }); });
      mt(ctx, '..', 448, y, K.v, { size: 18 });
      if (o.T) for (let k = 0; k < 4; k++) bow(ctx, xs[k] + 8, y - 6, xs[k + 1] - 8, y - 6, K.T, { bend: -26, head: 8 });
      if (o.S) for (let k = 0; k < 4; k++) {
        bow(ctx, xs[k + 1] - 8, y + 8, xs[k] + 8, y + 8, K.w, { bend: -26, head: 8 });
        mt(ctx, '× ' + (k + 1), (xs[k] + xs[k + 1]) / 2, y + 44, K.w, { size: 14 });
      }
      if (o.S) bow(ctx, xs[0] + 2, y + 8, xs[0] - 36, y + 8, K.bad, { bend: -22, head: 8 });
      if (o.S) mt(ctx, '0', xs[0] - 46, y + 8, K.bad, { size: 16 });
    }
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- steps 0-1: two 2 x 2 matrices
      fade(ctx, R(p, 0, 1), () => {
        head(ctx, 'S e_{2} = e_{1}, S e_{1} = 0;  T e_{1} = e_{2}, T e_{2} = 0', lx, 76);
        MX(ctx, 110, 110, [['0', '1'], ['0', '0']], 'M(S) =', K.v);
        MX(ctx, 300, 110, [['0', '0'], ['1', '0']], 'M(T) =', K.w);
        MX(ctx, 110, 200, [['1', '0'], ['0', '0']], 'M(ST) =', K.T);
        MX(ctx, 300, 200, [['0', '0'], ['0', '1']], 'M(TS) =', K.T);
        mt(ctx, 'ST ≠ TS,  but  tr(ST) = 1 = tr(TS)', lx, 290, K.hi);
      });
      fade(ctx, W(p, 0), () => {
        rows(ctx, [
          ['ST projects onto span(e_{1}), TS onto span(e_{2})', C.GREY_B, 14, 'sans'],
          ['different operators, equal traces', C.GREY_B, 14, 'sans']], lx, 340, { lh: 28 });
        head(ctx, '8.56: trace is linear and cyclic', rx, 76);
        rows(ctx, [
          ['fix a basis of V:', C.GREY_B, 14, 'sans'],
          ['M(S + T) = M(S) + M(T),   M(cT) = cM(T)', C.GREY_A],
          ['M(ST) = M(S)M(T)', C.GREY_A],
          ['tr(S + T) = tr S + tr T', K.s],
          ['tr(cT) = c tr T', K.s],
          ['tr(ST) = tr(TS)   (8.49)', K.hi],
          ['tr I = 1 + .. + 1 = dim V', K.s]], rx, 120, { lh: 42 });
      });
      fade(ctx, W(p, 1), () => {
        // number line of traces
        const NX = v => 110 + v * 100;
        seg(ctx, NX(-0.5), 400, NX(3.2), 400, C.GREY_B, { width: 1.5 });
        [0, 1, 2, 3].forEach(v => { seg(ctx, NX(v), 394, NX(v), 406, C.GREY_B, { width: 1.3 }); mt(ctx, String(v), NX(v), 420, C.GREY_C, { size: 13 }); });
        dot(ctx, NX(0), 400, K.bad, 7); mt(ctx, 'tr(ST - TS)', NX(0), 376, K.bad, { size: 14.5 });
        dot(ctx, NX(2), 400, K.s, 7); mt(ctx, 'tr I = dim V', NX(2), 376, K.s, { size: 14.5 });
        mt(ctx, 'always 0', NX(0), 444, K.bad, { size: 14 }); mt(ctx, 'here 2', NX(2), 444, K.s, { size: 14 });
        sans(ctx, 'different traces, so different operators', lx, 330, C.GREY_B, { size: 14 });
        head(ctx, '8.57: ST - TS = I is impossible', rx, 76, K.bad);
        MX(ctx, 600, 110, [['1', '0'], ['0', '-1']], 'ST - TS =', K.T);
        MX(ctx, 820, 110, [['1', '0'], ['0', '1']], 'I =', K.s);
        mt(ctx, 'trace 1 - 1 = 0', 618, 184, K.T, { size: 14.5 });
        mt(ctx, 'trace 2', 838, 184, K.s, { size: 14.5 });
        rows(ctx, [
          ['for every S, T in L(V):', C.GREY_B, 14, 'sans'],
          ['tr(ST - TS) = tr(ST) - tr(TS) = 0', K.T],
          ['tr I = dim V ≥ 1', K.s],
          ['so ST - TS ≠ I, whatever S and T are', K.bad, 16]], rx, 250, { lh: 42 });
      });
      // ---- step 2: the canonical commutation relation
      fade(ctx, W(p, 2), () => {
        head(ctx, 'traces in C: 0 against tr(iħI) = iħ · dim V', lx, 76);
        PC.draw(ctx);
        sans(ctx, 'Re', PC.x + PC.w - 4, PC.Y(0) - 12, C.GREY_C, { align: 'right', size: 13 });
        sans(ctx, 'Im', PC.X(0) + 8, PC.y + 12, C.GREY_C, { align: 'left', size: 13 });
        dot(ctx, PC.X(0), PC.Y(0), K.bad, 8);
        mt(ctx, 'tr(XP - PX) = 0', PC.X(0) + 12, PC.Y(0) + 20, K.bad, { align: 'left', size: 14.5 });
        [1, 2, 3].forEach(n => { dot(ctx, PC.X(0), PC.Y(n), K.s, 6); mt(ctx, 'dim V = ' + n + ':  ' + (n === 1 ? '' : n) + 'iħ', PC.X(0) + 14, PC.Y(n), K.s, { align: 'left', size: 14.5 }); });
        sans(ctx, '(ħ drawn as 1)', lx, 440, C.GREY_C, { size: 13 });
        head(ctx, 'Heisenberg: [X, P] = XP - PX = iħI', rx, 76);
        rows(ctx, [
          ['X = position, P = momentum', C.GREY_B, 14, 'sans'],
          ['on a finite-dimensional V the trace gives', C.GREY_B, 14, 'sans'],
          ['0 = tr(XP - PX) = tr(iħI) = iħ dim V', K.bad],
          ['impossible, since ħ ≠ 0 and dim V ≥ 1', K.bad, 14, 'sans'],
          ['so X and P must act on an infinite-', C.GREY_B, 14, 'sans'],
          ['dimensional space of states', C.GREY_B, 14, 'sans']], rx, 130, { lh: 40 });
      });
      // ---- steps 3-4: polynomials, D and multiplication by z
      fade(ctx, W(p, 3), () => {
        head(ctx, 'V = P(F), basis 1, z, z^{2}, ..', lx, 76);
        ladder(ctx, 170, { T: true });
        mt(ctx, 'T = M_{z}: z^{k} ↦ z^{k+1}', lx, 234, K.T);
        ladder(ctx, 330, { S: true, labDown: false });
        mt(ctx, 'S = D: z^{k} ↦ kz^{k-1}', lx, 430, K.w);
        head(ctx, 'two operators on the infinite-dimensional P(F)', rx, 76);
        rows(ctx, [
          ['Sp = p′  (differentiation)', K.w],
          ['(Tp)(z) = z p(z)  (multiplication by z)', K.T],
          ['T raises every degree by 1, so no P_{m}(F)', C.GREY_B, 14, 'sans'],
          ['is invariant under T: there is no finite', C.GREY_B, 14, 'sans'],
          ['matrix of T to take a trace of', C.GREY_B, 14, 'sans'],
          ['example: p = 1 + 2z + z^{2}', K.v],
          ['Sp = 2 + 2z,   Tp = z + 2z^{2} + z^{3}', C.GREY_A]], rx, 124, { lh: 40 });
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, 'ST z^{k} = (k + 1)z^{k},  TS z^{k} = kz^{k}', lx, 76);
        const labs = ['1', 'z', 'z^{2}', 'z^{3}', 'z^{4}'];
        mt(ctx, 'z^{k}:', 104, 128, C.GREY_B, { align: 'right' });
        slots(ctx, 116, 110, labs, { cw: 56, ch: 34, color: K.v, textColor: K.v, gap: 8 });
        mt(ctx, 'ST:', 104, 184, K.T, { align: 'right' });
        slots(ctx, 116, 166, ['1', '2', '3', '4', '5'], { cw: 56, ch: 34, color: K.T, textColor: K.T, gap: 8 });
        mt(ctx, 'TS:', 104, 240, K.T, { align: 'right' });
        slots(ctx, 116, 222, ['0', '1', '2', '3', '4'], { cw: 56, ch: 34, color: K.T, textColor: K.T, gap: 8 });
        mt(ctx, 'ST - TS:', 104, 296, K.s, { align: 'right' });
        slots(ctx, 116, 278, ['1', '1', '1', '1', '1'], { cw: 56, ch: 34, color: K.s, textColor: K.s, gap: 8, fill: K.s });
        rows(ctx, [
          ['p = 1 + 2z + z^{2}:', K.v, 15],
          ['(zp)′ = 1 + 4z + 3z^{2},   zp′ = 2z + 2z^{2}', C.GREY_A, 14.5],
          ['difference 1 + 2z + z^{2} = p', K.s, 15]], lx, 350, { lh: 34 });
        head(ctx, 'cut off at P_{3}(F): the trace pushes back', rx, 76);
        sans(ctx, 'matrices on 1, z, z^{2}, z^{3} with z · z^{3} dropped:', rx, 108, C.GREY_B, { size: 13.5 });
        mt(ctx, 'DM - MD =', 650, 186, K.T, { align: 'right' });
        matrix(ctx, 658, 132, [['1', '0', '0', '0'], ['0', '1', '0', '0'], ['0', '0', '1', '0'], ['0', '0', '0', '-3']], { cw: 40, ch: 26, color: (r, c) => (r === c ? (r === 3 ? K.bad : K.s) : C.GREY_C) });
        rows(ctx, [
          ['trace 1 + 1 + 1 - 3 = 0, as 8.57 demands', K.bad, 14.5],
          ['on all of P(F) there is no last corner:', C.GREY_B, 14, 'sans'],
          ['ST - TS = I', K.hi, 17],
          ['so 8.57 really needs dim V < ∞', K.s]], rx, 296, { lh: 40 });
      });
    }, { st: 0 });
    const n = F.note(s, 'Applying 8.48-8.49 immediately gives tr(S + T) = tr S + tr T, tr(cT) = c tr T, and tr(ST) = tr(TS).');
    s.step('8.56 Fix any basis of V: M(S + T) = M(S) + M(T), M(cT) = c M(T), and M(ST) = M(S) M(T).', t => {
      F.say(t, n, 'Applying 8.48-8.49 immediately gives tr(S + T) = tr S + tr T, tr(cT) = c tr T, and tr(ST) = tr(TS).');
    });
    s.step('8.57 Proof that ST − TS = I is impossible on finite-dimensional nonzero V:', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'For any S, T ∈ L(V), tr(ST − TS) = tr(ST) − tr(TS) = 0, whereas tr I = dim V ≥ 1, so ST − TS ≠ I.');
    });
    s.step("Book p. 329 Quantum-mechanical context: Heisenberg's canonical commutation relation [X, P] = XP − PX = i hbar I.", t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Corollary 8.57 shows position and momentum operators cannot satisfy it on a finite-dimensional space.');
    });
    s.step('Ex 8D.13 Explicit infinite-dimensional realization on polynomial space V = P(F):', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, "Let S = D (differentiation Sp = p′) and T = M_{z} (multiplication (Tp)(z) = z p(z)).");
    });
    s.step("Ex 8D.13 Product rule gives (ST)(p)(z) = (z p(z))′ = p(z) + z p′(z) = p(z) + (TS)(p)(z):", t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Hence ST − TS = I on P(F), showing that 8.57 needs V to be finite-dimensional.');
    });
    s.done();
  })();
})();
