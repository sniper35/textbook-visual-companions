/* Axler, Linear Algebra Done Right 4e, ch02x4 (exercises 2C) - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C, drawRich } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, slots, fade, clamp, lerp } = F;
  // Colour key of the book: vector blue, codomain teal, scalar/dim green, map gold, subspace purple,
  // polynomial orange, bad red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, s: C.GREEN, U: C.PURPLE_A, T: C.GOLD, bad: C.RED, hi: C.YELLOW, po: C.ORANGE };
  // Four tones of polynomial orange, one per drawn polynomial.
  const PO = [C.ORANGE, '#FFC18A', '#E0661A', '#FFE0C2'];

  // Opacity of page i while a numeric prop pg crossfades between pages 0, 1, 2, ...
  const pageA = (pg, i) => clamp(1 - Math.abs(pg - i));

  // Width of rich text without drawing it.
  function measure(ctx, str, o) {
    ctx.save(); ctx.globalAlpha = 0;
    const w = drawRich(ctx, str, 0, -100, Object.assign({ size: 15, font: 'math', align: 'left' }, o));
    ctx.restore();
    return w;
  }
  // One line made of coloured pieces [[text, colour], ...], centred on cx unless o.align = 'left'.
  function rowc(ctx, parts, cx, y, o = {}) {
    const ws = parts.map(([s]) => measure(ctx, s, o));
    const W = ws.reduce((a, b) => a + b, 0);
    let x = o.align === 'left' ? cx : cx - W / 2;
    const xs = [];
    parts.forEach(([s, col], i) => { xs.push(x); tx(ctx, s, x, y, Object.assign({}, o, { align: 'left', color: col || C.GREY_A })); x += ws[i]; });
    return { W, xs, ws };
  }
  // A row of boxed terms of varying width, centred on cx; returns the centre x of each chip.
  function chips(ctx, terms, cx, y, o = {}) {
    const size = o.size ?? 15, pad = o.pad ?? 9, gap = o.gap ?? 8, h = o.h ?? 32;
    const ws = terms.map(([s]) => measure(ctx, s, { size }) + 2 * pad);
    const W = ws.reduce((a, b) => a + b, 0) + gap * (terms.length - 1);
    let x = cx - W / 2;
    const cs = [];
    terms.forEach(([s, col, a], i) => {
      fade(ctx, a ?? 1, () => {
        ctx.save();
        ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.rect(x, y - h / 2, ws[i], h); ctx.stroke();
        ctx.globalAlpha *= 0.14; ctx.fillStyle = col; ctx.fillRect(x, y - h / 2, ws[i], h);
        ctx.restore();
        tx(ctx, s, x + ws[i] / 2, y + 1, { size, color: col });
      });
      cs.push(x + ws[i] / 2); x += ws[i] + gap;
    });
    return cs;
  }
  // Clip drawing to the box of frame P.
  function clipP(ctx, P, fn) { ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore(); }
  // The graph of f over [a, b] in frame P (clipped to the frame).
  function graph(ctx, P, f, a, b, col, o = {}) {
    clipP(ctx, P, () => {
      ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 2.6; ctx.setLineDash(o.dash || []);
      ctx.beginPath();
      const e = a + (b - a) * (o.u ?? 1);
      for (let i = 0; i <= 200; i++) {
        const x = a + (e - a) * i / 200, y = clamp(f(x), -1e3, 1e3);
        if (i) ctx.lineTo(P.X(x), P.Y(y)); else ctx.moveTo(P.X(x), P.Y(y));
      }
      ctx.stroke();
    });
  }
  // Shade the signed area between f and the x-axis on [a, b]: positive part in cp, negative in cn.
  function area(ctx, P, f, a, b, cp, cn, al = 0.35) {
    for (const [sgn, col] of [[1, cp], [-1, cn]]) {
      ctx.save(); ctx.globalAlpha *= al; ctx.fillStyle = col; ctx.beginPath();
      ctx.moveTo(P.X(a), P.Y(0));
      for (let i = 0; i <= 160; i++) { const x = a + (b - a) * i / 160, y = f(x); ctx.lineTo(P.X(x), P.Y(sgn > 0 ? Math.max(y, 0) : Math.min(y, 0))); }
      ctx.lineTo(P.X(b), P.Y(0)); ctx.closePath(); ctx.fill(); ctx.restore();
    }
  }
  // A filled polygon.
  function poly(ctx, pts, col, o = {}) {
    ctx.save(); ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.closePath();
    ctx.globalAlpha *= o.fillAlpha ?? 0.14; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.14;
    ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
  }
  // A faint yellow band behind a highlighted row or column.
  function band(ctx, x, y, w, h, a, col = K.hi) {
    fade(ctx, a, () => { ctx.save(); ctx.globalAlpha *= 0.16; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.restore(); });
  }
  // A ring around a point.
  function ring(ctx, x, y, r, col, a = 1) {
    fade(ctx, a, () => { ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke(); ctx.restore(); });
  }
  // A red cross over a point.
  function cross(ctx, x, y, r, a = 1) {
    fade(ctx, a, () => { seg(ctx, x - r, y - r, x + r, y + r, K.bad, { width: 2.6 }); seg(ctx, x - r, y + r, x + r, y - r, K.bad, { width: 2.6 }); });
  }

  // ---------------------------------------------------------------- Scene 1: subspaces of R^2 and R^3
  (function () {
    if (!document.getElementById('s-2c1-2c2-r2-r3-subspaces')) return;
    const s = new Scene('#s-2c1-2c2-r2-r3-subspaces');
    F.title(s, 'Exercises 2C.1-2C.2: every subspace of R^{2} and of R^{3}, sorted by its dimension');
    const P = plane({ x: 44, y: 88, w: 392, h: 270, xr: [-3, 3], yr: [-2.1, 2.1], xlab: 'x', ylab: 'y' });
    // Oblique picture of R^3: x toward the viewer (down-left), y to the right, z up.
    const O3 = [700, 225], E = [[-30, 22], [48, 0], [0, -48]];
    const q3 = (x, y, z) => [O3[0] + x * E[0][0] + y * E[1][0] + z * E[2][0], O3[1] + x * E[0][1] + y * E[1][1] + z * E[2][1]];
    const v = [2, 1], d3 = [1, -1, 2], u3 = [2, 0, 1], w3 = [0, 2, 1];
    const comb = (a, b) => q3(a * u3[0] + b * w3[0], a * u3[1] + b * w3[1], a * u3[2] + b * w3[2]);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: R^2
      panel(ctx, 30, 52, 420, 420, { title: 'Subspaces of R^{2}', color: K.v });
      fade(ctx, p.g3, () => { ctx.save(); ctx.globalAlpha *= 0.16; ctx.fillStyle = K.U; ctx.fillRect(P.x, P.y, P.w, P.h); ctx.restore(); });
      P.draw(ctx);
      const O = [P.X(0), P.Y(0)];
      fade(ctx, 0.35 + 0.65 * p.g1, () => {
        clipP(ctx, P, () => seg(ctx, P.X(-3 * v[0]), P.Y(-3 * v[1]), P.X(3 * v[0]), P.Y(3 * v[1]), K.U, { width: 3.4 }));
        vec(ctx, ...O, P.X(v[0]), P.Y(v[1]), K.v, { width: 3 });
      });
      fade(ctx, clamp(2 * p.g1 - 1), () => {
        tx(ctx, 'v = (2, 1)', P.X(2) + 6, P.Y(1) + 16, { color: K.v, size: 14.5, align: 'left' });
        tx(ctx, 'U = {tv : t ∈ R}', P.X(-2.9), P.Y(-1.25) + 22, { color: K.U, size: 14.5, align: 'left' });
      });
      fade(ctx, p.g3, () => tx(ctx, 'U = R^{2}', P.X(-1.6), P.Y(1.6), { color: K.U, size: 17 }));
      dot(ctx, ...O, K.hi, 4 + 2 * p.g0);
      ring(ctx, ...O, 12, K.hi, p.g0);
      fade(ctx, clamp(2 * p.g0 - 1), () => tx(ctx, '{0} = span( )', P.X(0) - 14, P.Y(0) + 26, { color: K.hi, size: 14.5, align: 'right' }));
      // ---- right: R^3
      panel(ctx, 470, 52, 460, 420, { title: 'Subspaces of R^{3}', color: K.v });
      fade(ctx, p.g3, () => { ctx.save(); ctx.globalAlpha *= 0.16; ctx.fillStyle = K.U; ctx.fillRect(482, 84, 436, 284); ctx.restore(); });
      [[[-2.8, 0, 0], [2.8, 0, 0], 'x'], [[0, -2.8, 0], [0, 2.8, 0], 'y'], [[0, 0, -2.6], [0, 0, 2.6], 'z']].forEach(([a, b, nm]) => {
        seg(ctx, ...q3(...a), ...q3(...b), C.GREY_C, { width: 1.4 });
        const e = q3(...b); tx(ctx, nm, e[0] + (nm === 'x' ? -10 : 10), e[1] + (nm === 'z' ? 4 : 12), { size: 14, color: C.GREY_B });
      });
      fade(ctx, 0.3 + 0.7 * p.g2, () => {
        poly(ctx, [comb(1.1, 1.1), comb(1.1, -1.1), comb(-1.1, -1.1), comb(-1.1, 1.1)], K.U, { fillAlpha: 0.22, width: 1.8 });
        vec(ctx, ...O3, ...q3(...u3), K.v, { width: 2.6 });
        vec(ctx, ...O3, ...q3(...w3), K.v, { width: 2.6 });
      });
      fade(ctx, clamp(2 * p.g2 - 1), () => {
        const a = q3(...u3), b = q3(...w3);
        tx(ctx, 'u = (2, 0, 1)', a[0] - 2, a[1] - 16, { color: K.v, size: 14, align: 'right' });
        tx(ctx, 'w = (0, 2, 1)', b[0] + 8, b[1] - 12, { color: K.v, size: 14, align: 'left' });
        tx(ctx, 'U = {au + bw}:  x + y - 2z = 0', 700, 352, { color: K.U, size: 15 });
      });
      fade(ctx, 0.35 + 0.65 * p.g1, () => {
        seg(ctx, ...q3(...d3.map(c => -1.55 * c)), ...q3(...d3.map(c => 1.55 * c)), K.U, { width: 3.4 });
        vec(ctx, ...O3, ...q3(...d3), K.v, { width: 3 });
      });
      fade(ctx, clamp(2 * p.g1 - 1), () => { const e = q3(...d3); tx(ctx, 'd = (1, -1, 2)', e[0] - 10, e[1] + 4, { color: K.v, size: 14, align: 'right' }); });
      fade(ctx, p.g3, () => tx(ctx, 'U = R^{3}', 860, 110, { color: K.U, size: 17 }));
      dot(ctx, ...O3, K.hi, 4 + 2 * p.g0);
      ring(ctx, ...O3, 12, K.hi, p.g0);
      // ---- dimension ladders under each picture
      const ladder = (xs, names, h, bound) => {
        seg(ctx, xs[0], 396, xs[xs.length - 1], 396, C.GREY_C, { width: 1.5 });
        xs.forEach((x, d) => {
          const hd = h[d];
          seg(ctx, x, 390, x, 402, C.GREY_B, { width: 1.5 });
          ring(ctx, x, 396, 9, K.hi, hd);
          dot(ctx, x, 396, K.s, 4);
          tx(ctx, String(d), x, 378, { size: 15, color: K.s });
          tx(ctx, names[d], x, 420, { size: 14, color: hd > 0.5 ? K.hi : K.U, font: 'sans' });
        });
        fade(ctx, 0.55 + 0.45 * p.bnd, () => tx(ctx, bound, (xs[0] + xs[xs.length - 1]) / 2, 452, { size: 15, color: K.s }));
      };
      const H = [p.h0, p.h1, p.h2, p.h3];
      ladder([120, 240, 360], ['{0}', 'lines', 'R^{2}'], [H[0], H[1], H[3]], '0 ≤ dim U ≤ dim R^{2} = 2');
      ladder([550, 650, 750, 850], ['{0}', 'lines', 'planes', 'R^{3}'], H, '0 ≤ dim U ≤ dim R^{3} = 3');
    }, { g0: 0, g1: 0, g2: 0, g3: 0, h0: 0, h1: 0, h2: 0, h3: 0, bnd: 1 });
    const n = F.note(s, 'In R^{2}, dim U ∈ {0, 1, 2}; in R^{3}, dim U ∈ {0, 1, 2, 3}.');
    const off = { g0: 0, g1: 0, g2: 0, g3: 0, h0: 0, h1: 0, h2: 0, h3: 0, bnd: 0.2 };
    s.step('Master engine: by 2.25 and 2.37, any subspace U of R<sup>n</sup> has an integer dimension 0 ≤ dim U ≤ n', t => {
      t.set(L, { bnd: 0 }); t.to(L, { bnd: 1 }, { dur: 0.8 });
      F.say(t, n, 'In R^{2}, dim U ∈ {0, 1, 2}; in R^{3}, dim U ∈ {0, 1, 2, 3}.');
    });
    s.step('Case dim U = 0: basis has length 0 → () → U = span(()) = {0}', t => {
      t.to(L, Object.assign({}, off, { g0: 1, h0: 1 }), { dur: 0.8 });
      F.say(t, n, 'Conversely {0} is always a subspace of R^{n}.');
    });
    s.step('Case dim U = 1: basis is a single nonzero vector v ≠ 0 → U = {t v : t ∈ R}', t => {
      t.to(L, Object.assign({}, off, { g1: 1, h1: 1 }), { dur: 0.9 });
      F.say(t, n, 'Geometrically, {t v : t ∈ R} is precisely a line through the origin 0 in direction v.');
    });
    s.step('Case dim U = 2 in R<sup>3</sup>: basis u, w (non-collinear) → U = {a u + b w : a, b ∈ R}', t => {
      t.to(L, Object.assign({}, off, { g2: 1, h2: 1 }), { dur: 0.9 });
      F.say(t, n, 'Geometrically, a plane through 0 (equivalently, a normal equation n_{1} x + n_{2} y + n_{3} z = 0 with n ≠ 0).');
    });
    s.step('Case dim U = n (dim 2 ∈ R<sup>2</sup>, dim 3 ∈ R<sup>3</sup>): Theorem 2.39 forces U = R<sup>n</sup>', t => {
      t.to(L, Object.assign({}, off, { g3: 1, h3: 1, g0: 0.3, g1: 0.3, g2: 0.3 }), { dur: 0.9 });
      F.say(t, n, 'No proper subspace has full dimension n → the subspaces are {0}, lines through 0, planes through 0 (R^{3}), and R^{n}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: p(6) = 0 and p''(6) = 0 in P_4
  (function () {
    if (!document.getElementById('s-2c3-2c4-taylor-point-subspaces')) return;
    const s = new Scene('#s-2c3-2c4-taylor-point-subspaces');
    F.title(s, 'Exercises 2C.3-2C.4: bases built from powers of (z - 6) for two subspaces of P_{4}');
    const P = plane({ x: 44, y: 60, w: 420, h: 340, xr: [3.6, 8.4], yr: [-2.5, 2.5], equal: false, ticks: { x: [4, 5, 7, 8], y: [-2, -1, 1, 2] } });
    const pw = k => z => Math.pow(z - 6, k);
    const one = () => 1;
    const L = F.layer(s, (ctx, p) => {
      const A = 1 - p.pg, B = p.pg;
      // ---- left: graphs
      P.draw(ctx);
      tx(ctx, '6', P.X(6) + 8, P.Y(0) + 14, { size: 13, font: 'sans', color: K.hi, align: 'left' });
      seg(ctx, P.X(6), P.y, P.X(6), P.y + P.h, C.GREY_D, { width: 1.2, dash: [4, 4] });
      // 2C.3: (z-6)^k, k = 1..4, all through (6, 0); the constant 1 misses
      fade(ctx, A, () => {
        [1, 2, 3, 4].forEach((k, i) => graph(ctx, P, pw(k), 3.6, 8.4, PO[i], { width: 2.4 }));
        fade(ctx, p.one, () => {
          graph(ctx, P, one, 3.6, 8.4, K.bad, { width: 2.6, dash: [7, 5] });
          dot(ctx, P.X(6), P.Y(1), K.bad, 5);
          tx(ctx, '1(6) = 1 ≠ 0', P.X(6) + 10, P.Y(1) - 14, { size: 14.5, color: K.bad, align: 'left' });
        });
        rowc(ctx, [['z - 6', PO[0]], ['    (z - 6)^{2}', PO[1]], ['    (z - 6)^{3}', PO[2]], ['    (z - 6)^{4}', PO[3]]], 254, 432, { size: 15 });
        tx(ctx, 'all four pass through (6, 0)', 254, 458, { size: 13.5, font: 'sans', color: K.hi });
      });
      // 2C.4: 1, x-6, (x-6)^3, (x-6)^4 have p''(6) = 0; (x-6)^2 has p'' = 2
      fade(ctx, B, () => {
        [one, pw(1), pw(3), pw(4)].forEach((f, i) => graph(ctx, P, f, 3.6, 8.4, PO[i], { width: 2.4 }));
        fade(ctx, 0.35 + 0.65 * p.sq, () => graph(ctx, P, pw(2), 3.6, 8.4, K.U, { width: 2.8, dash: [7, 5] }));
        rowc(ctx, [['1', PO[0]], ['    x - 6', PO[1]], ['    (x - 6)^{3}', PO[2]], ['    (x - 6)^{4}', PO[3]], ['    (x - 6)^{2}', K.U]], 254, 432, { size: 15 });
        tx(ctx, "p''(6) = 0 for the first four, p''(6) = 2 for (x - 6)^{2}", 254, 458, { size: 14, color: K.hi });
      });
      dot(ctx, P.X(6), P.Y(0), K.hi, 6);
      // ---- right panel
      const x0 = 490, cx = 710;
      fade(ctx, A, () => {
        panel(ctx, x0, 52, 440, 420, { title: 'U = {p ∈ P_{4}(F) : p(6) = 0}', color: K.U });
        tx(ctx, 'in U, with degrees 1, 2, 3, 4:', cx, 96, { size: 14, font: 'sans', color: C.GREY_A });
        chips(ctx, [['z - 6', PO[0]], ['(z - 6)^{2}', PO[1]], ['(z - 6)^{3}', PO[2]], ['(z - 6)^{4}', PO[3]]], cx, 128, { size: 15 });
        tx(ctx, 'peel z^{4}, z^{3}, z^{2}, z: independent, so 4 ≤ dim U', cx, 166, { size: 14, color: K.s });
        // dimension squeeze on a number line 0..5
        const nx = d => 540 + d * 68, ny = 216;
        seg(ctx, nx(0), ny, nx(5), ny, C.GREY_C, { width: 1.5 });
        for (let d = 0; d <= 5; d++) { seg(ctx, nx(d), ny - 6, nx(d), ny + 6, C.GREY_B, { width: 1.5 }); tx(ctx, String(d), nx(d), ny + 20, { size: 14, color: K.s }); }
        tx(ctx, 'dim U', nx(0) - 10, ny - 18, { size: 13.5, font: 'sans', color: K.s, align: 'left' });
        ctx.save(); ctx.globalAlpha *= 0.28; ctx.fillStyle = K.s; ctx.fillRect(nx(4), ny - 8, nx(5) - nx(4), 16); ctx.restore();
        fade(ctx, p.one, () => {
          cross(ctx, nx(5), ny, 8);
          ring(ctx, nx(4), ny, 11, K.hi);
          tx(ctx, '1 ∉ U, so U ≠ P_{4}(F) and dim U ≠ 5 (2.39)', cx, 262, { size: 14, color: K.bad });
          tx(ctx, 'dim U = 4: the four form a basis of U (2.38)', cx, 288, { size: 14, color: K.hi });
        });
        fade(ctx, p.bas, () => {
          seg(ctx, x0 + 20, 312, x0 + 420, 312, C.GREY_D, { width: 1 });
          tx(ctx, 'adjoin 1: a basis of P_{4}(F)', cx, 334, { size: 14, font: 'sans', color: C.GREY_A });
          chips(ctx, [['z - 6', K.U], ['(z - 6)^{2}', K.U], ['(z - 6)^{3}', K.U], ['(z - 6)^{4}', K.U], ['1', K.w]], cx, 368, { size: 14.5, gap: 6 });
          tx(ctx, 'P_{4}(F) = U ⊕ W,   W = span(1)', cx, 414, { size: 16, color: C.WHITE });
          tx(ctx, 'dim 4 + dim 1 = 5', cx, 442, { size: 14.5, color: K.s });
        });
      });
      fade(ctx, B, () => {
        panel(ctx, x0, 52, 440, 420, { title: "U = {p ∈ P_{4}(R) : p''(6) = 0}", color: K.U });
        const cxs = [580, 730, 860];
        tx(ctx, 'p', cxs[0], 96, { size: 15, color: C.GREY_B }); tx(ctx, "p''(x)", cxs[1], 96, { size: 15, color: C.GREY_B }); tx(ctx, "p''(6)", cxs[2], 96, { size: 15, color: C.GREY_B });
        seg(ctx, x0 + 20, 110, x0 + 420, 110, C.GREY_D, { width: 1 });
        const rows = [['1', '0', '0', PO[0]], ['x - 6', '0', '0', PO[1]], ['(x - 6)^{3}', '6(x - 6)', '0', PO[2]], ['(x - 6)^{4}', '12(x - 6)^{2}', '0', PO[3]]];
        rows.forEach(([a, b, c, col], i) => {
          const y = 132 + i * 28;
          tx(ctx, a, cxs[0], y, { size: 15, color: col }); tx(ctx, b, cxs[1], y, { size: 15, color: C.GREY_A }); tx(ctx, c, cxs[2], y, { size: 15, color: K.hi });
        });
        tx(ctx, '(x - 6)^{2}', cxs[0], 252, { size: 15, color: K.U }); tx(ctx, '2', cxs[1], 252, { size: 15, color: C.GREY_A }); tx(ctx, '2 ≠ 0', cxs[2], 252, { size: 15, color: K.bad });
        tx(ctx, 'degrees 0, 1, 3, 4: 4 ≤ dim U < 5, so dim U = 4', cx, 284, { size: 14, color: K.s });
        fade(ctx, p.bas2, () => {
          seg(ctx, x0 + 20, 306, x0 + 420, 306, C.GREY_D, { width: 1 });
          chips(ctx, [['1', K.U], ['x - 6', K.U], ['(x - 6)^{3}', K.U], ['(x - 6)^{4}', K.U], ['(x - 6)^{2}', K.w]], cx, 338, { size: 14.5, gap: 6 });
          tx(ctx, 'P_{4}(R) = U ⊕ W,   W = span((x - 6)^{2})', cx, 380, { size: 15.5, color: C.WHITE });
          rowc(ctx, [['p = ', C.GREY_A], ["[p - ½p''(6)(x - 6)^{2}]", K.U], [' + ', C.GREY_A], ["½p''(6)(x - 6)^{2}", K.w]], cx, 414, { size: 14.5 });
          tx(ctx, "the bracket has second derivative 0 at 6", cx, 442, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
      });
    }, { pg: 0, one: 0, bas: 0, sq: 0, bas2: 0 });
    const n = F.note(s, 'Peeling top powers z^{4}, z^{3}, z^{2}, z^{1} proves linear independence → 4 ≤ dim U.');
    s.step('2C.3(a): z − 6, (z − 6)<sup>2</sup>, (z − 6)<sup>3</sup>, (z − 6)<sup>4</sup> all vanish at z = 6 (so lie in U)', t => {
      F.say(t, n, 'Peeling top powers z^{4}, z^{3}, z^{2}, z^{1} proves linear independence → 4 ≤ dim U.');
    });
    s.step('2C.3(a): Constant 1 has 1(6) = 1 ≠ 0 → 1 ∉ U → U ≠ P<sub>4</sub>(F) → dim U ≠ 5 (2.39) → dim U = 4', t => {
      t.to(L, { one: 1 }, { dur: 0.8 });
      F.say(t, n, 'By Theorem 2.38, our length-4 independent list in U is automatically a basis of U.');
    });
    s.step('2C.3(b,c): Since 1 ∉ U = span(u<sub>1</sub>.u<sub>4</sub>), Exercise 2A.13 + Theorem 2.38 make u<sub>1</sub>.u<sub>4</sub>, 1 a basis of P<sub>4</sub>(F)', t => {
      t.to(L, { bas: 1 }, { dur: 0.8 });
      F.say(t, n, 'And Theorem 2.33 gives P_{4}(F) = U ⊕ W with W = span(1).');
    });
    s.step("2C.4(a): Check 2nd derivatives at x = 6: for 1, x-6, (x-6)<sup>3</sup>, (x-6)<sup>4</sup>, p″(6) = 0, 0, 0, 0", t => {
      t.to(L, { pg: 1 }, { dur: 1 });
      F.say(t, n, 'Degrees 0, 1, 3, 4 are distinct → independent → 4 ≤ dim U < 5 (since x^{2} ∉ U), so dim U = 4.');
    });
    s.step('2C.4(b,c): dim U = 4 ⇒ basis of U; adjoin (x − 6)<sup>2</sup> (∉ U) → basis of P<sub>4</sub>(R) & W = span((x − 6)<sup>2</sup>)', t => {
      t.to(L, { sq: 1, bas2: 1 }, { dur: 0.9 });
      F.say(t, n, "Every p ∈ P_{4}(R) splits uniquely as [p(x) − (p″(6)/2)(x-6)^{2}] + (p″(6)/2)(x-6)^{2}.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: p(2) = p(5), p(2) = p(5) = p(6), zero integral
  (function () {
    if (!document.getElementById('s-2c5-2c7-multipoint-and-integral')) return;
    const s = new Scene('#s-2c5-2c7-multipoint-and-integral');
    F.title(s, 'Exercises 2C.5-2C.7: three subspaces of P_{4} cut out by equal values or a zero integral');
    const P = plane({ x: 44, y: 62, w: 410, h: 352, xr: [0.6, 6.6], yr: [-3, 6], equal: false, ticks: { x: [1, 2, 3, 4, 5, 6], y: [-2, 2, 4] } });
    const Q = plane({ x: 44, y: 62, w: 410, h: 352, xr: [0.5, 7], yr: [-7, 2], equal: false, ticks: { x: [1, 2, 3, 4, 5, 6], y: [-6, -4, -2] } });
    const g = z => (z - 2) * (z - 5);
    const U5 = [() => 1, g, z => z * g(z) / 4, z => z * z * g(z) / 16];
    const U6 = [() => 1, z => g(z) * (z - 6) / 2, z => z * g(z) * (z - 6) / 8];
    const quad = z => 0.5 * z * z - 3.5 * z;
    const ints = [[x => x, 'x'], [x => x * x * x, 'x^{3}'], [x => x * x - 1 / 3, 'x^{2} - 1/3'], [x => x ** 4 - 0.2, 'x^{4} - 1/5']];
    const minis = [[40, 62], [250, 62], [40, 262], [250, 262]].map(([x, y]) => plane({ x, y: y + 8, w: 200, h: 176, xr: [-1.25, 1.25], yr: [-1.1, 1.15], equal: false }));
    const vline = (ctx, P0, z, col, o = {}) => seg(ctx, P0.X(z), P0.y, P0.X(z), P0.y + P0.h, col, Object.assign({ width: 1.4, dash: [4, 4] }, o));
    const L = F.layer(s, (ctx, p) => {
      // ---- left: views 0 (U_5 basis), 1 (U_6 basis), 2 (the quadratic argument), 3 (integrals)
      const a0 = pageA(p.lv, 0), a1 = pageA(p.lv, 1), a2 = pageA(p.lv, 2), a3 = pageA(p.lv, 3);
      fade(ctx, a0 + a1, () => {
        P.draw(ctx);
        vline(ctx, P, 2, K.hi); vline(ctx, P, 5, K.hi);
        fade(ctx, Math.max(p.six, a1), () => vline(ctx, P, 6, C.PINK));
      });
      fade(ctx, a0, () => {
        U5.forEach((f, i) => graph(ctx, P, f, 0.6, 6.6, PO[i], { width: 2.4 }));
        graph(ctx, P, z => z, 0.6, 6.6, K.bad, { width: 2.2, dash: [7, 5] });
        dot(ctx, P.X(2), P.Y(2), K.bad, 4.5); dot(ctx, P.X(5), P.Y(5), K.bad, 4.5);
        tx(ctx, 'z', P.X(5.4) + 8, P.Y(5.4) + 6, { size: 15, color: K.bad, align: 'left' });
        for (const z of [2, 5]) { dot(ctx, P.X(z), P.Y(1), PO[0], 5); dot(ctx, P.X(z), P.Y(0), K.hi, 5.5); }
        tx(ctx, 'equal values at 2 and 5', P.X(3.5), P.Y(5.55), { size: 13.5, font: 'sans', color: K.hi });
        fade(ctx, p.six, () => {
          dot(ctx, P.X(6), P.Y(4), C.PINK, 6);
          tx(ctx, '(z - 2)(z - 5) = 4 at z = 6', P.X(3.4), P.Y(4.85), { size: 14, color: C.PINK });
          seg(ctx, P.X(4.5), P.Y(4.75), P.X(6) - 7, P.Y(4) - 4, C.PINK, { width: 1.2, dash: [3, 3] });
        });
        tx(ctx, 'drawn as z(z - 2)(z - 5)/4 and z^{2}(z - 2)(z - 5)/16', 249, 438, { size: 13.5, font: 'sans', color: C.GREY_B });
        tx(ctx, '(scaling keeps a polynomial in U)', 249, 460, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, a1, () => {
        U6.forEach((f, i) => graph(ctx, P, f, 0.6, 6.6, PO[i], { width: 2.4 }));
        for (const z of [2, 5, 6]) { dot(ctx, P.X(z), P.Y(1), PO[0], 5); dot(ctx, P.X(z), P.Y(0), K.hi, 5.5); }
        tx(ctx, 'equal values at 2, 5 and 6', P.X(3.6), P.Y(5.6), { size: 13.5, font: 'sans', color: K.hi });
        tx(ctx, 'drawn as (z - 2)(z - 5)(z - 6)/2 and z(z - 2)(z - 5)(z - 6)/8', 249, 438, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, a2, () => {
        Q.draw(ctx);
        [2, 5].forEach(z => seg(ctx, Q.X(z), Q.y, Q.X(z), Q.y + Q.h, K.hi, { width: 1.4, dash: [4, 4] }));
        seg(ctx, Q.X(6), Q.y, Q.X(6), Q.y + Q.h, C.PINK, { width: 1.4, dash: [4, 4] });
        seg(ctx, Q.x, Q.Y(-5), Q.x + Q.w, Q.Y(-5), K.w, { width: 2, dash: [7, 5] });
        tx(ctx, 'common value -5', Q.X(3.5), Q.Y(-5) - 14, { size: 14, color: K.w });
        graph(ctx, Q, quad, 0.5, 7, PO[0], { width: 2.8 });
        tx(ctx, '0.5z^{2} - 3.5z', Q.X(6.9), Q.Y(0.8), { size: 15, color: PO[0], align: 'right' });
        dot(ctx, Q.X(2), Q.Y(-5), K.hi, 6); dot(ctx, Q.X(5), Q.Y(-5), K.hi, 6);
        dot(ctx, Q.X(6), Q.Y(-3), K.bad, 6);
        seg(ctx, Q.X(6), Q.Y(-3), Q.X(6), Q.Y(-5), K.bad, { width: 2.4 });
        tx(ctx, '-3 ≠ -5', Q.X(6) + 8, Q.Y(-4), { size: 14, color: K.bad, align: 'left' });
        tx(ctx, 'a quadratic meets a level line at most twice:', 249, 438, { size: 13.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'three equal values force b = a = 0', 249, 460, { size: 13.5, font: 'sans', color: K.hi });
      });
      fade(ctx, a3, () => {
        minis.forEach((M, i) => {
          const [f, nm] = ints[i];
          panel(ctx, M.x - 4, M.y - 6, M.w + 8, M.h + 12, { color: C.GREY_D, radius: 6 });
          area(ctx, M, f, -1, 1, K.s, K.bad);
          M.draw(ctx);
          seg(ctx, M.X(-1), M.Y(0) - 5, M.X(-1), M.Y(0) + 5, C.GREY_B, { width: 1.4 }); seg(ctx, M.X(1), M.Y(0) - 5, M.X(1), M.Y(0) + 5, C.GREY_B, { width: 1.4 });
          graph(ctx, M, f, -1.2, 1.2, PO[i], { width: 2.4 });
          tx(ctx, nm, M.X(0) + 8, M.y + 12, { size: 14.5, color: PO[i], align: 'left' });
        });
        tx(ctx, 'on [-1, 1]: green area = red area in each panel', 249, 460, { size: 13.5, font: 'sans', color: C.GREY_A });
      });
      // ---- right panel pages
      const x0 = 480, cx = 705, pg = p.pg;
      panel(ctx, x0, 52, 450, 420, { color: C.GREY_D });
      const head = (str, a) => fade(ctx, a, () => tx(ctx, str, cx, 76, { size: 15.5, color: K.U }));
      // page 0: 2C.5
      fade(ctx, pageA(pg, 0), () => {
        head('U = {p ∈ P_{4}(F) : p(2) = p(5)}', 1);
        const c = [590, 730, 790, 860];
        [['p', c[0]], ['p(2)', c[1]], ['p(5)', c[2]], ['deg', c[3]]].forEach(([h, x]) => tx(ctx, h, x, 108, { size: 14.5, color: C.GREY_B }));
        seg(ctx, x0 + 20, 122, x0 + 430, 122, C.GREY_D, { width: 1 });
        const r = [['1', '1', '1', '0'], ['(z - 2)(z - 5)', '0', '0', '2'], ['z(z - 2)(z - 5)', '0', '0', '3'], ['z^{2}(z - 2)(z - 5)', '0', '0', '4']];
        r.forEach((row, i) => { const y = 144 + i * 30; row.forEach((e, j) => tx(ctx, e, c[j], y, { size: 15, color: j === 0 ? PO[i] : j === 3 ? K.s : K.hi })); });
        ['z', '2', '5', '1'].forEach((e, j) => tx(ctx, e, c[j], 270, { size: 15, color: K.bad }));
        tx(ctx, 'z ∉ U', c[0] - 50, 270, { size: 13.5, font: 'sans', color: K.bad, align: 'right' });
        tx(ctx, 'distinct degrees 0, 2, 3, 4: independent', cx, 310, { size: 14, color: K.s });
        tx(ctx, '4 ≤ dim U < 5, so dim U = 4', cx, 338, { size: 14.5, color: K.s });
        tx(ctx, 'P_{4}(F) = U ⊕ span(z)', cx, 386, { size: 17, color: C.WHITE });
      });
      // page 1: U_6 inside U_5
      fade(ctx, pageA(pg, 1), () => {
        head('U_{6} = {p(2) = p(5) = p(6)} inside U_{5} = {p(2) = p(5)}', 1);
        blob(ctx, 705, 250, 200, 140, C.GREY_B, { fillAlpha: 0.05 });
        tx(ctx, 'P_{4}(F),  dim 5', 705, 128, { size: 15, color: C.GREY_A });
        blob(ctx, 680, 272, 150, 100, K.U, { fillAlpha: 0.1 });
        tx(ctx, 'U_{5},  dim 4', 680, 194, { size: 15, color: K.U });
        blob(ctx, 640, 292, 74, 52, C.PINK, { fillAlpha: 0.14 });
        tx(ctx, 'U_{6}', 640, 292, { size: 16, color: C.PINK });
        dot(ctx, 760, 300, PO[1], 6);
        tx(ctx, '(z - 2)(z - 5)', 760, 280, { size: 14, color: PO[1] });
        tx(ctx, 'values 0, 0, 4', 760, 322, { size: 13.5, font: 'sans', color: PO[1] });
        tx(ctx, 'U_{6} ≠ U_{5}, so dim U_{6} < dim U_{5} = 4', cx, 420, { size: 15, color: K.s });
      });
      // page 2: basis of U_6
      fade(ctx, pageA(pg, 2), () => {
        head('U_{6} = {p ∈ P_{4}(F) : p(2) = p(5) = p(6)}', 1);
        const c = [595, 726, 778, 830, 886];
        [['p', c[0]], ['p(2)', c[1]], ['p(5)', c[2]], ['p(6)', c[3]], ['deg', c[4]]].forEach(([h, x]) => tx(ctx, h, x, 108, { size: 14.5, color: C.GREY_B }));
        seg(ctx, x0 + 20, 122, x0 + 430, 122, C.GREY_D, { width: 1 });
        const r = [['1', '1', '1', '1', '0'], ['(z - 2)(z - 5)(z - 6)', '0', '0', '0', '3'], ['z(z - 2)(z - 5)(z - 6)', '0', '0', '0', '4']];
        r.forEach((row, i) => { const y = 146 + i * 32; row.forEach((e, j) => tx(ctx, e, c[j], y, { size: 15, color: j === 0 ? PO[i] : j === 4 ? K.s : K.hi })); });
        tx(ctx, 'distinct degrees 0, 3, 4: independent', cx, 260, { size: 14, color: K.s });
        tx(ctx, '3 ≤ dim U_{6} ≤ 3, so dim U_{6} = 3', cx, 292, { size: 15, color: K.s });
        tx(ctx, 'these three form a basis of U_{6}', cx, 330, { size: 14, font: 'sans', color: K.hi });
      });
      // page 3: extend by z, z^2
      fade(ctx, pageA(pg, 3), () => {
        head('Extend the basis of U_{6} to P_{4}(F)', 1);
        chips(ctx, [['1', K.U], ['(z - 2)(z - 5)(z - 6)', K.U], ['z(z - 2)(z - 5)(z - 6)', K.U]], cx, 124, { size: 14 });
        chips(ctx, [['z', K.w], ['z^{2}', K.w]], cx, 170, { size: 15 });
        tx(ctx, 'if u + az + bz^{2} = 0 with u ∈ U_{6},', cx, 222, { size: 15, color: C.GREY_A });
        tx(ctx, 'then bz^{2} + az = -u has equal values at 2, 5, 6', cx, 250, { size: 15, color: C.GREY_A });
        tx(ctx, 'so a = b = 0, and then u = 0', cx, 284, { size: 15, color: K.hi });
        tx(ctx, 'P_{4}(F) = U_{6} ⊕ W,   W = span(z, z^{2})', cx, 340, { size: 16, color: C.WHITE });
        tx(ctx, 'dim 3 + dim 2 = 5', cx, 372, { size: 15, color: K.s });
      });
      // page 4: 2C.7 integrals
      fade(ctx, pageA(pg, 4), () => {
        head('U = {p ∈ P_{4}(R) : ∫_{-1}^{1} p = 0}', 1);
        const r = [['x', '0'], ['x^{3}', '0'], ['x^{2} - 1/3', '2/3 - 2/3 = 0'], ['x^{4} - 1/5', '2/5 - 2/5 = 0']];
        tx(ctx, 'p', 600, 108, { size: 14.5, color: C.GREY_B }); tx(ctx, '∫_{-1}^{1} p', 790, 108, { size: 14.5, color: C.GREY_B });
        seg(ctx, x0 + 20, 124, x0 + 430, 124, C.GREY_D, { width: 1 });
        r.forEach(([a, b], i) => { const y = 148 + i * 30; tx(ctx, a, 600, y, { size: 15, color: PO[i] }); tx(ctx, b, 790, y, { size: 15, color: K.hi }); });
        tx(ctx, '1', 600, 274, { size: 15, color: K.bad }); tx(ctx, '2 ≠ 0, so 1 ∉ U', 790, 274, { size: 15, color: K.bad });
        tx(ctx, 'degrees 1, 3, 2, 4: independent, dim U = 4', cx, 320, { size: 14.5, color: K.s });
        tx(ctx, 'P_{4}(R) = U ⊕ span(1)', cx, 372, { size: 17, color: C.WHITE });
      });
    }, { lv: 0, pg: 0, six: 0 });
    const n = F.note(s, 'Degrees 0, 2, 3, 4 → indep; z ∉ U (2 ≠ 5) → dim U = 4; extend + z, W = span(z).');
    s.step('2C.5(a-c): 1, (z-2)(z-5), z(z-2)(z-5), z<sup>2</sup>(z-2)(z-5) take equal values (1,0,0,0) at z=2 and z=5', t => {
      F.say(t, n, 'Degrees 0, 2, 3, 4 → indep; z ∉ U (2 ≠ 5) → dim U = 4; extend + z, W = span(z).');
    });
    s.step('2C.6(a) Nested dimension squeeze: U<sub>6</sub> = {p(2)=p(5)=p(6)} is a proper subspace of U<sub>5</sub> = {p(2)=p(5)}', t => {
      t.to(L, { six: 1, pg: 1 }, { dur: 0.9 });
      F.say(t, n, 'Because (z-2)(z-5) in U_{5} takes value 0 at 2,5 vs (4)(1)=4 ≠ 0 at 6 → dim U_{6} < dim U_{5} = 4.');
    });
    s.step('2C.6(a): 1, (z-2)(z-5)(z-6), z(z-2)(z-5)(z-6) lie in U<sub>6</sub> with distinct degrees 0, 3, 4', t => {
      t.to(L, { lv: 1, pg: 2 }, { dur: 0.9 });
      F.say(t, n, 'So 3 ≤ dim U_{6} ≤ 3 ⇒ dim U_{6} = 3, and those 3 polynomials form a basis of U_{6}.');
    });
    s.step('2C.6(b,c): Adjoin z, z<sup>2</sup>; if u(z) + a z + b z<sup>2</sup> = 0 (u ∈ U<sub>6</sub>), then b z<sup>2</sup> + a z takes one common value at 2, 5, 6', t => {
      t.to(L, { lv: 2, pg: 3 }, { dur: 0.9 });
      F.say(t, n, 'Quadratic b z^{2} + a z + c = 0 at 3 distinct points 2, 5, 6 ⇒ a = b = c = 0.');
    });
    s.step('2C.7(a-c): ∫<sub>−1</sub><sup>1</sup> x dx = ∫<sub>−1</sub><sup>1</sup> x<sup>3</sup> dx = 0; ∫<sub>−1</sub><sup>1</sup> (x<sup>2</sup>−1/3) = 2/3-2/3 = 0; ∫<sub>−1</sub><sup>1</sup> (x<sup>4</sup>−1/5) = 2/5-2/5 = 0', t => {
      t.to(L, { lv: 3, pg: 4 }, { dur: 0.9 });
      F.say(t, n, 'Degrees 1, 3, 2, 4 → indep; 1 ∉ U (int 1 = 2 ≠ 0) → dim U = 4, and P_{4}(R) = U ⊕ span(1).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: dim span(v_k + w) >= m - 1
  (function () {
    if (!document.getElementById('s-2c8-shift-span-lower-bound')) return;
    const s = new Scene('#s-2c8-shift-span-lower-bound');
    F.title(s, 'Exercise 2C.8: shifting an independent list by w loses at most one dimension');
    const P = plane({ x: 40, y: 72, w: 420, h: 360, xr: [-3, 4.2], yr: [-1.6, 4.4], ticks: { x: [-2, 2, 4], y: [2, 4] } });
    const v1 = [2, 0.5], v2 = [0.5, 2], w0 = [1, 1.5];
    const add = (a, b) => [a[0] + b[0], a[1] + b[1]];
    const L = F.layer(s, (ctx, p) => {
      const w = [lerp(w0[0], -v1[0], p.wk), lerp(w0[1], -v1[1], p.wk)];
      const a1 = add(v1, w), a2 = add(v2, w), d = [v2[0] - v1[0], v2[1] - v1[1]];
      const A = q => [P.X(q[0]), P.Y(q[1])], O = A([0, 0]);
      // S: all of R^2 while v_1 + w, v_2 + w are independent; the line span(v_2 - v_1) when w = -v_1
      fade(ctx, (1 - p.wk) * (0.4 + 0.6 * p.sS), () => { ctx.save(); ctx.globalAlpha *= 0.12; ctx.fillStyle = K.U; ctx.fillRect(P.x, P.y, P.w, P.h); ctx.restore(); });
      P.draw(ctx);
      fade(ctx, Math.max(p.diff, p.wk), () => clipP(ctx, P, () => seg(ctx, P.X(-4 * d[0]), P.Y(-4 * d[1]), P.X(4 * d[0]), P.Y(4 * d[1]), K.U, { width: 3 })));
      fade(ctx, (1 - p.wk) * (0.4 + 0.6 * p.sS), () => { tx(ctx, 'S = R^{2}', P.X(-2.9), P.Y(4.1), { size: 14.5, color: K.U, align: 'left' }); tx(ctx, 'dim S = 2 = m', P.X(-2.9), P.Y(3.7), { size: 14.5, color: K.U, align: 'left' }); });
      fade(ctx, p.wk, () => { tx(ctx, 'S = span(v_{2} - v_{1})', P.X(-2.9), P.Y(4.1), { size: 14.5, color: K.U, align: 'left' }); tx(ctx, 'dim S = 1 = m - 1', P.X(-2.9), P.Y(3.7), { size: 14.5, color: K.U, align: 'left' }); });
      // v_1, v_2 and the shift w
      vec(ctx, ...O, ...A(v1), K.v); tx(ctx, 'v_{1}', P.X(v1[0]) + 8, P.Y(v1[1]) + 12, { size: 15, color: K.v, align: 'left' });
      vec(ctx, ...O, ...A(v2), K.v); tx(ctx, 'v_{2}', P.X(v2[0]) - 8, P.Y(v2[1]) - 6, { size: 15, color: K.v, align: 'right' });
      vec(ctx, ...O, ...A(w), K.w, { width: 2.4 });
      if (p.wk > 0.5) tx(ctx, 'w = -v_{1}', P.X(w[0]), P.Y(w[1]) + 18, { size: 15, color: K.w });
      else tx(ctx, 'w', P.X(w[0]) + 8, P.Y(w[1]), { size: 15, color: K.w, align: 'left' });
      // the shifted vectors
      fade(ctx, 0.35 + 0.65 * (1 - p.wk), () => {
        vec(ctx, ...A(v1), ...A(a1), K.w, { width: 1.6, dash: [4, 4], head: 7 });
        vec(ctx, ...A(v2), ...A(a2), K.w, { width: 1.6, dash: [4, 4], head: 7 });
      });
      if (p.wk < 0.97) { vec(ctx, ...O, ...A(a1), K.hi, { width: 3 }); }
      else dot(ctx, ...O, K.hi, 6);
      if (p.wk > 0.97) tx(ctx, 'v_{1} + w = 0', P.X(0) - 8, P.Y(-1.15), { size: 15, color: K.hi, align: 'right' });
      else tx(ctx, 'v_{1} + w', P.X(a1[0]) + 8, P.Y(a1[1]) + 2, { size: 15, color: K.hi, align: 'left' });
      vec(ctx, ...O, ...A(a2), K.hi, { width: 3 });
      tx(ctx, 'v_{2} + w', P.X(a2[0]) + 8, P.Y(a2[1]) - 6, { size: 15, color: K.hi, align: 'left' });
      // the difference: from the tip of v_1 + w to the tip of v_2 + w, and the same vector from 0
      fade(ctx, p.diff * (1 - p.wk), () => {
        vec(ctx, ...A(a1), ...A(a2), K.U, { width: 2.6, u: p.diffU });
        tx(ctx, 'v_{2} - v_{1}', (P.X(a1[0]) + P.X(a2[0])) / 2 + 10, (P.Y(a1[1]) + P.Y(a2[1])) / 2 + 2, { size: 14.5, color: K.U, align: 'left' });
      });
      fade(ctx, p.diff, () => {
        vec(ctx, ...O, ...A(d), K.U, { width: 3 });
        tx(ctx, 'v_{2} - v_{1} ∈ S', P.X(-2.45), P.Y(2.95), { size: 14.5, color: K.U, align: 'left' });
      });
      tx(ctx, 'drawn with m = 2 in R^{2}', P.X(4.1), P.Y(-1.35), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
      // ---- right: the argument for general m
      const x0 = 480, cx = 705;
      panel(ctx, x0, 52, 450, 420, { title: 'S = span(v_{1} + w, .., v_{m} + w)', color: K.U });
      const blk = (a, fn) => fade(ctx, 0.3 + 0.7 * a, fn);
      blk(p.base, () => {
        rowc(ctx, [['m = 0: ', C.GREY_A], ['dim S = 0 ≥ -1', K.s]], cx, 102, { size: 15 });
        rowc(ctx, [['m = 1: ', C.GREY_A], ['dim S ≥ 0 = m - 1', K.s]], cx, 128, { size: 15 });
      });
      seg(ctx, x0 + 20, 146, x0 + 430, 146, C.GREY_D, { width: 1 });
      blk(p.diff, () => {
        const r = rowc(ctx, [['(v_{k} + ', K.v], ['w', K.bad], [')  -  (v_{1} + ', K.v], ['w', K.bad], [')  =  ', K.v], ['v_{k} - v_{1}', K.U]], cx, 172, { size: 16 });
        fade(ctx, p.diffU, () => { [1, 3].forEach(i => seg(ctx, r.xs[i] - 2, 179, r.xs[i] + r.ws[i] + 2, 165, K.bad, { width: 2 })); });
        tx(ctx, 'k = 2, .., m: all m - 1 differences lie in S', cx, 200, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      seg(ctx, x0 + 20, 218, x0 + 430, 218, C.GREY_D, { width: 1 });
      blk(p.ind, () => {
        rowc(ctx, [['a_{2}', K.s], ['(v_{2} - v_{1}) + .. + ', K.U], ['a_{m}', K.s], ['(v_{m} - v_{1}) = 0', K.U]], cx, 244, { size: 15.5 });
        rowc(ctx, [['(-a_{2} - .. - a_{m})', K.hi], ['v_{1} + ', K.v], ['a_{2}', K.hi], ['v_{2} + .. + ', K.v], ['a_{m}', K.hi], ['v_{m} = 0', K.v]], cx, 276, { size: 15.5 });
      });
      seg(ctx, x0 + 20, 296, x0 + 430, 296, C.GREY_D, { width: 1 });
      blk(p.force, () => {
        tx(ctx, 'v_{1}, .., v_{m} independent: every coefficient is 0', cx, 318, { size: 14.5, color: K.v });
        tx(ctx, 'a_{2} = a_{3} = .. = a_{m} = 0', cx, 344, { size: 16, color: K.hi });
        tx(ctx, 'm - 1 independent vectors in S:  dim S ≥ m - 1', cx, 372, { size: 15, color: K.s });
      });
      seg(ctx, x0 + 20, 392, x0 + 430, 392, C.GREY_D, { width: 1 });
      blk(p.wk, () => {
        tx(ctx, 'w = -v_{1}:  v_{1} + w = 0,  dim S = m - 1', cx, 414, { size: 15, color: K.w });
        tx(ctx, 'w ∉ span(v_{1}, .., v_{m}):  dim S = m', cx, 442, { size: 15, color: K.w });
      });
    }, { base: 1, diff: 0, diffU: 0, ind: 0, force: 0, wk: 0, sS: 0 });
    const n = F.note(s, 'Now fix m ≥ 2 and let S = span(v_{1} + w, v_{2} + w, …, v_{m} + w).');
    s.step('2C.8 Trivial base cases: m = 0 gives 0 ≥ −1; m = 1 gives dim span(v<sub>1</sub> + w) ≥ 0', t => {
      t.set(L, { sS: 0 }); t.to(L, { sS: 1 }, { dur: 0.8 });
      F.say(t, n, 'Now fix m ≥ 2 and let S = span(v_{1} + w, v_{2} + w, …, v_{m} + w).');
    });
    s.step('2C.8 Key cancellation: for each k = 2, …, m, form (v<sub>k</sub> + w) − (v<sub>1</sub> + w) = v<sub>k</sub> − v<sub>1</sub>', t => {
      t.to(L, { base: 0, diff: 1, sS: 0.3 }, { dur: 0.6 });
      t.to(L, { diffU: 1 }, { dur: 1 });
      F.say(t, n, 'Because S is a subspace containing each v_{j} + w, every difference v_{2} − v_{1}, …, v_{m} − v_{1} lies in S.');
    });
    s.step('2C.8 Prove the length-(m-1) list v<sub>2</sub> − v<sub>1</sub>, …, v<sub>m</sub> − v<sub>1</sub> is linearly independent', t => {
      t.to(L, { diff: 0.45, ind: 1 }, { dur: 0.8 });
      F.say(t, n, 'Suppose a_{2}(v_{2} − v_{1}) + ⋯ + a_{m}(v_{m} − v_{1}) = 0; regroup as (−a_{2} − … − a_{m})v_{1} + a_{2} v_{2} + ⋯ + a_{m} v_{m} = 0.');
    });
    s.step('2C.8 Independence of v<sub>1</sub>, v<sub>2</sub>, …, v<sub>m</sub> forces a<sub>2</sub> = a<sub>3</sub> = ⋯ = a<sub>m</sub> = 0', t => {
      t.to(L, { ind: 0.45, force: 1 }, { dur: 0.8 });
      F.say(t, n, 'By Theorem 2.22 (or 2.37/2.32 inside S), dim S ≥ length of any independent list in S, so dim S ≥ m − 1.');
    });
    s.step('2C.8 Sharpness check: choosing w = −v<sub>1</sub> makes v<sub>1</sub> + w = 0 and dim S = m − 1 exactly', t => {
      t.to(L, { force: 0.45, wk: 1 }, { dur: 1.4 });
      F.say(t, n, 'Whereas w ∉ span(v_{1}.v_{m}) gives full dim S = m by Exercise 2A.12.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: graded and Bernstein bases of P_m
  (function () {
    if (!document.getElementById('s-2c9-2c10-graded-and-bernstein')) return;
    const s = new Scene('#s-2c9-2c10-graded-and-bernstein');
    F.title(s, 'Exercises 2C.9-2C.10: two bases of P_{m}(F), proved by peeling coefficient columns');
    const G = plane({ x: 528, y: 356, w: 370, h: 92, xr: [0, 1], yr: [0, 1.05], equal: false });
    const bern = k => x => Math.pow(x, k) * Math.pow(1 - x, 3 - k);
    // Coefficient matrices for m = 3: row k lists the coefficients of p_k on 1, z, z^2, z^3.
    const grad = [['c_{0}', '0', '0', '0'], ['*', 'c_{1}', '0', '0'], ['*', '*', 'c_{2}', '0'], ['*', '*', '*', 'c_{3}']];
    const bmat = [['1', '-3', '3', '-1'], ['0', '1', '-2', '1'], ['0', '0', '1', '-1'], ['0', '0', '0', '1']];
    const L = F.layer(s, (ctx, p) => {
      // ---- top: the length shortcut
      fade(ctx, 0.5 + 0.5 * p.sh, () => {
        const e = slots(ctx, 108, 58, ['p_{0}', 'p_{1}', '...', 'p_{m}'], { color: C.ORANGE, cw: 50, ch: 32 });
        tx(ctx, 'length m + 1  =  dim P_{m}(F)  (2.36)', e + 22, 74, { size: 15.5, color: K.s, align: 'left' });
        tx(ctx, 'so: basis  ⇔  linearly independent  (2.38)', 905, 74, { size: 15, color: K.hi, align: 'right' });
      });
      // a coefficient matrix whose rows peel away: done(k) in 0..1, col(j) highlight in 0..1
      const mat = (x, y, cells, colHead, rowName, done, col, ttl, tcol, tcx) => {
        const cw = 62, ch = 36;
        fade(ctx, 1, () => tx(ctx, ttl, tcx, y - 52, { size: 15, color: tcol, font: 'sans', bold: true }));
        colHead.forEach((h, j) => {
          band(ctx, x + j * cw + 2, y - 30, cw - 4, 4 * ch + 30, col(j));
          tx(ctx, h, x + j * cw + cw / 2, y - 14, { size: 15, color: C.GREY_B });
        });
        F.matrix(ctx, x, y, cells, {
          cw, ch, size: 15.5,
          color: (r, c) => {
            const d = done(r);
            const base = cells[r][c] === '0' ? C.GREY_C : (c === r ? K.hi : C.WHITE);
            return d > 0.5 ? C.GREY_D : (col(c) > 0.3 && cells[r][c] !== '0' ? K.hi : base);
          }
        });
        for (let r = 0; r < 4; r++) {
          const d = done(r), yy = y + r * ch + ch / 2 + 1;
          tx(ctx, rowName(r), x - 12, yy, { size: 15, color: C.ORANGE, align: 'right' });
          fade(ctx, 1 - d, () => tx(ctx, `a_{${r}}`, x - 70, yy, { size: 15, color: K.s, align: 'right' }));
          fade(ctx, d, () => tx(ctx, `a_{${r}} = 0`, x - 52, yy, { size: 15, color: K.hi, align: 'right' }));
          fade(ctx, d * 0.8, () => seg(ctx, x + 6, yy, x + 4 * cw - 6, yy, C.GREY_C, { width: 1.4 }));
        }
      };
      const cHi = (q, j) => clamp(q - j) * (1 - clamp(q - j - 1));
      // ---- left: 2C.9, deg p_k = k, peel the top power first
      fade(ctx, 0.55 + 0.45 * p.g, () => {
        panel(ctx, 30, 104, 440, 368, { color: C.ORANGE });
        mat(170, 186, grad, ['1', 'z', 'z^{2}', 'z^{3}'], r => `p_{${r}}`, r => clamp(p.tp - (3 - r)), j => cHi(p.tp, 3 - j), '2C.9: deg p_{k} = k  (m = 3)', C.ORANGE, 250);
        tx(ctx, 'c_{k} ≠ 0 is the leading coefficient,  * is anything', 250, 350, { size: 13.5, font: 'sans', color: C.GREY_B });
        fade(ctx, clamp(p.tp), () => tx(ctx, 'z^{3} column: only a_{3}c_{3}, so a_{3} = 0', 250, 386, { size: 15, color: K.hi }));
        fade(ctx, clamp(p.tp - 1), () => tx(ctx, 'then z^{2}: a_{2} = 0, z: a_{1} = 0, 1: a_{0} = 0', 250, 414, { size: 15, color: K.hi }));
        fade(ctx, clamp(p.tp - 3), () => tx(ctx, 'independent, hence a basis of P_{m}(F)', 250, 444, { size: 14.5, font: 'sans', color: K.s }));
      });
      // ---- right: 2C.10, Bernstein p_k = x^k (1 - x)^{m-k}, peel the lowest power first
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 490, 104, 440, 368, { color: K.v });
        mat(668, 186, bmat, ['1', 'x', 'x^{2}', 'x^{3}'], r => `p_{${r}}`, r => clamp(p.bp - r), j => cHi(p.bp, j), '2C.10: Bernstein p_{k} = x^{k}(1 - x)^{m-k}  (m = 3)', K.v, 710);
        fade(ctx, p.b, () => tx(ctx, 'row k: zeros before x^{k}, then 1, then -(m - k) on x^{k+1}', 710, 340, { size: 13.5, font: 'sans', color: C.GREY_B }));
        fade(ctx, 1 - clamp(p.bp), () => {
          G.draw(ctx);
          [0, 1, 2, 3].forEach(k => graph(ctx, G, bern(k), 0, 1, PO[k], { width: 2.2 }));
          tx(ctx, 'p_{0}', G.X(0.02) + 10, G.Y(0.9), { size: 14, color: PO[0], align: 'left' });
          seg(ctx, G.X(1 / 3), G.Y(4 / 27) - 3, G.X(1 / 3), G.Y(0.5), PO[1], { width: 1, dash: [2, 3] }); tx(ctx, 'p_{1}', G.X(1 / 3), G.Y(0.5) - 9, { size: 14, color: PO[1] });
          seg(ctx, G.X(2 / 3), G.Y(4 / 27) - 3, G.X(2 / 3), G.Y(0.5), PO[2], { width: 1, dash: [2, 3] }); tx(ctx, 'p_{2}', G.X(2 / 3), G.Y(0.5) - 9, { size: 14, color: PO[2] });
          tx(ctx, 'p_{3}', G.X(0.98) - 10, G.Y(0.9), { size: 14, color: PO[3], align: 'right' });
          tx(ctx, '0', G.X(0), G.Y(0) + 13, { size: 13, font: 'sans', color: C.GREY_C }); tx(ctx, '1', G.X(1), G.Y(0) + 13, { size: 13, font: 'sans', color: C.GREY_C });
        });
        fade(ctx, clamp(p.bp), () => tx(ctx, '1 column: only a_{0} · 1, so a_{0} = 0', 710, 386, { size: 15, color: K.hi }));
        fade(ctx, clamp(p.bp - 1), () => tx(ctx, 'then x: a_{1} = 0, x^{2}: a_{2} = 0, x^{3}: a_{3} = 0', 710, 414, { size: 15, color: K.hi }));
        fade(ctx, clamp(p.bp - 3), () => tx(ctx, 'independent, hence a basis of P_{m}(F)', 710, 444, { size: 14.5, font: 'sans', color: K.s }));
      });
    }, { sh: 1, g: 0, tp: 0, b: 0, bp: 0 });
    const n = F.note(s, "Since dim P_{m}(F) = m + 1 (2.36), Theorem 2.38 reduces 'is a basis' to 'is linearly independent'.");
    s.step('Shared architecture for 2C.9 & 2C.10: p<sub>0</sub>, p<sub>1</sub>, …, p<sub>m</sub> lies in P<sub>m</sub>(F) and has length m + 1', t => {
      t.set(L, { sh: 0 }); t.to(L, { sh: 1 }, { dur: 0.8 });
      F.say(t, n, "Since dim P_{m}(F) = m + 1 (2.36), Theorem 2.38 reduces 'is a basis' to 'is linearly independent'.");
    });
    s.step('2C.9 Top-degree peel: suppose a<sub>0</sub> p<sub>0</sub> + a<sub>1</sub> p<sub>1</sub> + ⋯ + a<sub>m</sub> p<sub>m</sub> = 0 where deg p<sub>k</sub> = k (leading coefficient c<sub>k</sub> ≠ 0)', t => {
      t.to(L, { sh: 0, g: 1 }, { dur: 0.5 });
      t.to(L, { tp: 1 }, { dur: 1 });
      F.say(t, n, 'Only p_{m} contains a z^{m} term (a_{m} c_{m} z^{m}), so uniqueness of coefficients gives a_{m} c_{m} = 0, hence a_{m} = 0.');
    });
    s.step('2C.9 Repeat downward: with a<sub>m</sub> = 0, only a<sub>m−1</sub> p<sub>m−1</sub> has z<sup>m−1</sup> ⇒ a<sub>m−1</sub> = 0 ⇒ … ⇒ a<sub>0</sub> = 0', t => {
      t.to(L, { tp: 4 }, { dur: 2.4 });
      F.say(t, n, 'By Theorem 2.38, p_{0}, p_{1}, …, p_{m} is a basis of P_{m}(F).');
    });
    s.step('2C.10 Bernstein lowest-power structure: p<sub>k</sub>(x) = x<sup>k</sup> (1 − x)<sup>m−k</sup> = x<sup>k</sup> − (m-k)x<sup>k+1</sup> + (higher powers of x)', t => {
      t.to(L, { g: 0, b: 1 }, { dur: 0.8 });
      F.say(t, n, 'Crucially, p_{k}(x) has coefficient 1 on x^{k} and coefficient 0 on 1, x, …, x^{k−1}.');
    });
    s.step('2C.10 Upward peel on Σ<sub>k=0</sub><sup>m</sup> a<sub>k</sub> p<sub>k</sub>(x) = 0: coeff of x<sup>0</sup> is a<sub>0</sub> = 0; then coeff of x<sup>1</sup> gives a<sub>1</sub> = 0, and so on up to a<sub>m</sub> = 0', t => {
      t.to(L, { bp: 4 }, { dur: 2.4 });
      F.say(t, n, 'By Theorem 2.38, the Bernstein polynomials p_{0}, …, p_{m} form a basis of P_{m}(F).');
    });
    s.done();
  })();
})();
