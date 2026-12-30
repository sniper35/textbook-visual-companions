/* Axler, Linear Algebra Done Right 4e, ch07a - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, matrix, fade, clamp, lerp, blob, bow } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green, subspace purple,
  // eigenvalue pink, polynomial orange, functional/adjoint maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, f: C.MAROON, fa: C.MAROON_A, bad: C.RED, hi: C.YELLOW };
  const R2 = Math.SQRT2, R5 = Math.sqrt(5), PHI = (1 + R5) / 2;

  // Every scene animates one prop st = 0, 1, .., 4 (the step index). W(p, k) is 1 only at step k,
  // G(p, k) switches on at step k and stays on.
  const W = (p, k) => clamp(1 - Math.abs(p.st - k));
  const G = (p, k) => clamp(p.st - k + 1);

  // Lines of text, one per row: [text, color, size, font].
  function rows(ctx, arr, x, y0, o = {}) {
    const lh = o.lh ?? 28;
    arr.forEach((r, i) => {
      if (!r) return;
      tx(ctx, r[0], x, y0 + i * lh, { size: r[2] || 15, color: r[1] || C.GREY_A, font: r[3] || 'math', align: o.align || 'center' });
    });
  }
  const head = (ctx, str, x, y, color) => tx(ctx, str, x, y, { size: 15, font: 'sans', color, bold: true });
  const sans = (ctx, str, x, y, color, o = {}) => tx(ctx, str, x, y, Object.assign({ size: 14, font: 'sans', color: color || C.GREY_B }, o));
  const mt = (ctx, str, x, y, color, o = {}) => tx(ctx, str, x, y, Object.assign({ size: 15, color: color || C.GREY_A }, o));

  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // A full line through data point q with direction d, clipped to the plane's box.
  function line(ctx, P, q, d, color, o = {}) {
    clipP(ctx, P, () => seg(ctx, P.X(q[0] - 60 * d[0]), P.Y(q[1] - 60 * d[1]), P.X(q[0] + 60 * d[0]), P.Y(q[1] + 60 * d[1]), color, o));
  }
  const arr = (ctx, P, a, b, color, o) => vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o);
  const O2 = [0, 0];
  function poly(ctx, pts, color, alpha = 0.18, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.globalAlpha *= alpha; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha /= alpha;
    if (o.stroke) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  }
  // Right-angle mark at stage point (x, y) between stage directions d1 and d2.
  function ra(ctx, x, y, d1, d2, r = 12, color = C.YELLOW_D) {
    const n1 = Math.hypot(d1[0], d1[1]) || 1, n2 = Math.hypot(d2[0], d2[1]) || 1;
    const a = [d1[0] / n1 * r, d1[1] / n1 * r], b = [d2[0] / n2 * r, d2[1] / n2 * r];
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.beginPath();
    ctx.moveTo(x + a[0], y + a[1]); ctx.lineTo(x + a[0] + b[0], y + a[1] + b[1]); ctx.lineTo(x + b[0], y + b[1]); ctx.stroke(); ctx.restore();
  }
  const raP = (ctx, P, at, d1, d2, r, color) => ra(ctx, P.X(at[0]), P.Y(at[1]), [d1[0], -d1[1]], [d2[0], -d2[1]], r, color);
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A circle of data radius rad about data point c in plane P.
  function circ(ctx, P, c, rad, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.arc(P.X(c[0]), P.Y(c[1]), rad * P.k, 0, 2 * Math.PI);
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.1; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.stroke(); ctx.restore();
  }
  // The image M(unit circle) of the unit circle under the real 2x2 matrix M, in plane P.
  function imgC(ctx, P, M, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    for (let i = 0; i <= 160; i++) {
      const t = 2 * Math.PI * i / 160, c = Math.cos(t), s = Math.sin(t);
      const x = M[0][0] * c + M[0][1] * s, y = M[1][0] * c + M[1][1] * s;
      i ? ctx.lineTo(P.X(x), P.Y(y)) : ctx.moveTo(P.X(x), P.Y(y));
    }
    ctx.closePath();
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.1; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.stroke(); ctx.restore();
  }
  // Graph of f on [a, b] in plane P (clipped).
  function curve(ctx, P, f, a, b, color, o = {}) {
    clipP(ctx, P, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.setLineDash(o.dash || []); ctx.beginPath();
      const n = o.n ?? 200;
      for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n, X = P.X(x), Y = P.Y(f(x)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.restore();
    });
  }
  // Re and Im labels on a complex plane.
  function reim(ctx, P) {
    sans(ctx, 'Re', P.x + P.w - 4, P.Y(0) - 12, C.GREY_C, { align: 'right' });
    sans(ctx, 'Im', P.X(0) + 8, P.y + 12, C.GREY_C, { align: 'left' });
  }
  // A horizontal bar of length val * sc from x at height y.
  function bar(ctx, x, y, val, sc, color, o = {}) {
    ctx.save(); ctx.fillStyle = color; ctx.globalAlpha *= o.alpha ?? 0.75; ctx.fillRect(x, y - (o.h ?? 16) / 2, Math.max(0, val * sc), o.h ?? 16); ctx.restore();
  }
  // A linear view of R^3 on the stage.
  function projM(ox, oy, k, M) {
    const f = (x, y, z) => [ox + k * (M[0][0] * x + M[0][1] * y + M[0][2] * z), oy + k * (M[1][0] * x + M[1][1] * y + M[1][2] * z)];
    f.ra = (ctx, at, d1, d2, r, color) => {
      const n1 = Math.hypot(...d1), n2 = Math.hypot(...d2), s = r / k;
      const a = d1.map(c => c / n1 * s), b = d2.map(c => c / n2 * s);
      const P1 = f(at[0] + a[0], at[1] + a[1], at[2] + a[2]), P2 = f(at[0] + a[0] + b[0], at[1] + a[1] + b[1], at[2] + a[2] + b[2]), P3 = f(at[0] + b[0], at[1] + b[1], at[2] + b[2]);
      ctx.save(); ctx.strokeStyle = color || C.YELLOW_D; ctx.lineWidth = 1.6; ctx.beginPath();
      ctx.moveTo(...P1); ctx.lineTo(...P2); ctx.lineTo(...P3); ctx.stroke(); ctx.restore();
    };
    return f;
  }
  const proj3 = (ox, oy, k) => projM(ox, oy, k, [[-0.5, 1, 0], [0.36, 0, -1]]);
  const v3 = (ctx, Pj, a, b, color, o) => vec(ctx, ...Pj(...a), ...Pj(...b), color, o);
  const s3 = (ctx, Pj, a, b, color, o) => seg(ctx, ...Pj(...a), ...Pj(...b), color, o);
  function axes3(ctx, Pj, r = 1.6) {
    for (const d of [[1, 0, 0], [0, 1, 0], [0, 0, 1]]) s3(ctx, Pj, d.map(c => -c * r * 0.6), d.map(c => c * r), C.GREY_D, { width: 1.2 });
  }
  const LP = (ctx, color) => panel(ctx, 30, 52, 440, 420, { color: color || C.GREY_D });
  const RP = (ctx, color) => panel(ctx, 490, 52, 440, 420, { color: color || C.GREY_D });
  const cx = 710;

  // ---------------------------------------------------------------- Scene 1: 7.1-7.9
  (function () {
    if (!document.getElementById('s-adjoint-definition-and-four-subspaces-71-79')) return;
    const s = new Scene('#s-adjoint-definition-and-four-subspaces-71-79');
    F.title(s, 'Sections 7.1-7.9: the adjoint T^{*} defined by ⟨Tv, w⟩ = ⟨v, T^{*}w⟩, and its matrix');
    const PV = plane({ x: 50, y: 92, w: 400, h: 330, xr: [-1.2, 4.6], yr: [-1.1, 3.6] });
    const PW = plane({ x: 520, y: 90, w: 380, h: 150, xr: [-0.6, 4.8], yr: [-0.5, 1.6] });
    const Q1 = plane({ x: 50, y: 92, w: 400, h: 270, xr: [-2.2, 2.2], yr: [-1.8, 1.8] });
    const Q2 = plane({ x: 510, y: 92, w: 400, h: 270, xr: [-2.2, 2.2], yr: [-1.8, 1.8] });
    const PM = plane({ x: 50, y: 100, w: 400, h: 300, xr: [-0.6, 3.4], yr: [-0.5, 2.2] });
    const PB = plane({ x: 50, y: 92, w: 400, h: 330, xr: [-2.6, 2.6], yr: [-0.6, 3.6] });
    const L = F.layer(s, (ctx, p) => {
      // ---- step 0: Riesz picture for T = [[1, 2], [0, 1]], w = (1, 0)
      fade(ctx, W(p, 0), () => {
        LP(ctx); RP(ctx);
        head(ctx, 'V = R^{2}: level lines of v ↦ ⟨Tv, w⟩', 250, 74, C.GREY_A);
        PV.draw(ctx);
        for (const c of [-2, 0, 2, 4, 6, 8]) {
          line(ctx, PV, [c, 0], [2, -1], K.fa, { width: c === 4 ? 2.2 : 1.2, dash: c === 4 ? [] : [5, 5] });
        }
        tx(ctx, 'φ = 4', PV.X(3.7), PV.Y(0.15) - 14, { size: 14.5, color: K.fa });
        tx(ctx, 'φ = 0', PV.X(-0.95), PV.Y(0.47) - 16, { size: 14.5, color: K.fa });
        tx(ctx, 'φ = 8', PV.X(4.45), PV.Y(1.5), { size: 14.5, color: K.fa, align: 'right' });
        raP(ctx, PV, O2, [2, -1], [1, 2], 12);
        arr(ctx, PV, O2, [1, 2], K.f, { width: 3.2 });
        tx(ctx, 'T^{*}w = (1, 2)', PV.X(1) - 2, PV.Y(2.38), { size: 15, color: K.f, align: 'right' });
        arr(ctx, PV, O2, [2, 1], K.v, { width: 3.2 });
        tx(ctx, 'v = (2, 1)', PV.X(1.95), PV.Y(0.42), { size: 15, color: K.v });
        sans(ctx, 'level lines φ = -2, 0, 2, .., 8', PV.X(3.1), PV.Y(3.3), K.fa, { size: 13.5 });
        tx(ctx, '⟨v, T^{*}w⟩ = 2 · 1 + 1 · 2 = 4', 250, 448, { size: 15.5, color: K.s });
        head(ctx, 'W = R^{2}', 560, 74, C.GREY_A);
        PW.draw(ctx);
        arr(ctx, PW, O2, [4, 1], K.w, { width: 3 });
        tx(ctx, 'Tv = (4, 1)', PW.X(4) - 4, PW.Y(1) - 14, { size: 15, color: K.w, align: 'right' });
        arr(ctx, PW, O2, [1, 0], C.TEAL_E, { width: 3 });
        tx(ctx, 'w = (1, 0)', PW.X(1), PW.Y(0) + 18, { size: 15, color: C.TEAL_E });
        rows(ctx, [
          ['T(x, y) = (x + 2y, y),  fixed w = (1, 0)', K.T],
          ['φ(v) = ⟨Tv, w⟩ = x + 2y  is in V′', K.f],
          ['Riesz (6.42): φ(v) = ⟨v, T^{*}w⟩, T^{*}w = (1, 2)', K.f],
          ['⟨Tv, w⟩ = ⟨(4, 1), (1, 0)⟩ = 4 = ⟨v, T^{*}w⟩', K.s],
          ['linear (7.4):  ⟨Tv, aw⟩ = conj(a)⟨Tv, w⟩', C.GREY_A],
          ['= conj(a)⟨v, T^{*}w⟩ = ⟨v, aT^{*}w⟩', C.GREY_A]], cx, 282, { lh: 30 });
      });
      // ---- step 1: rules; adjoints run backwards
      fade(ctx, W(p, 1), () => {
        LP(ctx); RP(ctx);
        head(ctx, 'maps forward, adjoints backward', 250, 74, C.GREY_A);
        const X = [100, 250, 400], Y = 250;
        blob(ctx, X[0], Y, 34, 52, K.v); blob(ctx, X[1], Y, 34, 52, K.w); blob(ctx, X[2], Y, 34, 52, C.GREY_B);
        mt(ctx, 'V', X[0], Y, K.v, { size: 18 }); mt(ctx, 'W', X[1], Y, K.w, { size: 18 }); mt(ctx, 'U', X[2], Y, C.GREY_B, { size: 18 });
        bow(ctx, X[0] + 30, Y - 22, X[1] - 30, Y - 22, K.T, { bend: -24 });
        bow(ctx, X[1] + 30, Y - 22, X[2] - 30, Y - 22, K.T, { bend: -24 });
        bow(ctx, X[1] - 30, Y + 22, X[0] + 30, Y + 22, K.f, { bend: -24 });
        bow(ctx, X[2] - 30, Y + 22, X[1] + 30, Y + 22, K.f, { bend: -24 });
        mt(ctx, 'T', (X[0] + X[1]) / 2, Y - 60, K.T, { size: 16 }); mt(ctx, 'S', (X[1] + X[2]) / 2, Y - 60, K.T, { size: 16 });
        mt(ctx, 'T^{*}', (X[0] + X[1]) / 2, Y + 62, K.f, { size: 16 }); mt(ctx, 'S^{*}', (X[1] + X[2]) / 2, Y + 62, K.f, { size: 16 });
        bow(ctx, X[0], Y - 56, X[2], Y - 56, K.T, { bend: -62, dash: [6, 4] });
        bow(ctx, X[2], Y + 56, X[0], Y + 56, K.f, { bend: -62, dash: [6, 4] });
        mt(ctx, 'ST', X[1], Y - 132, K.T, { size: 16 });
        mt(ctx, '(ST)^{*} = T^{*}S^{*}', X[1], Y + 134, K.f, { size: 16 });
        rows(ctx, [['⟨STv, u⟩ = ⟨Tv, S^{*}u⟩ = ⟨v, T^{*}S^{*}u⟩', K.s]], 250, 446);
        head(ctx, '7.5: algebra of adjoints', cx, 82, K.hi);
        rows(ctx, [
          ['(S + T)^{*} = S^{*} + T^{*}', C.GREY_A],
          ['(λT)^{*} = conj(λ) T^{*}', K.f],
          ['(T^{*})^{*} = T,   I^{*} = I', C.GREY_A],
          ['(ST)^{*} = T^{*}S^{*}  (order reverses)', K.f],
          ['(T^{-1})^{*} = (T^{*})^{-1}', C.GREY_A]], cx, 118, { lh: 30 });
        sans(ctx, 'with T(x, y) = (x + 2y, y) and λ = i:', cx, 278, C.GREY_B);
        mt(ctx, 'M(iT) = ', 590, 322, K.T, { align: 'right' });
        matrix(ctx, 596, 302, [['i', '2i'], ['0', 'i']], { cw: 40, ch: 22, color: () => K.T });
        mt(ctx, 'M((iT)^{*}) = ', 790, 322, K.f, { align: 'right' });
        matrix(ctx, 796, 302, [['-i', '0'], ['-2i', '-i']], { cw: 44, ch: 22, color: () => K.f });
        tx(ctx, '= -i M(T^{*}):  conj(i) = -i', cx, 376, { size: 15, color: K.f });
        sans(ctx, 'T ↦ T^{*} is conjugate-linear over C', cx, 412, C.GREY_B);
      });
      // ---- step 2: four subspaces of the rank one map T(x, y) = (x + y)(2, 1)
      fade(ctx, W(p, 2), () => {
        LP(ctx); RP(ctx);
        head(ctx, 'V:  null T ⊥ range T^{*}', 250, 74, C.GREY_A);
        Q1.draw(ctx);
        line(ctx, Q1, O2, [1, -1], K.bad, { width: 2.6 });
        line(ctx, Q1, O2, [1, 1], K.U, { width: 2.6 });
        raP(ctx, Q1, O2, [1, -1], [1, 1], 14);
        tx(ctx, 'null T = span(1, -1)', Q1.X(1.1), Q1.Y(-1.5), { size: 14.5, color: K.bad, align: 'left' });
        tx(ctx, 'range T^{*} = span(1, 1)', Q1.X(0), Q1.Y(1.55), { size: 14.5, color: K.U });
        arr(ctx, Q1, O2, [1, 0], K.v, { width: 3 });
        tx(ctx, 'v = (1, 0)', Q1.X(1) + 6, Q1.Y(0) + 16, { size: 14.5, color: K.v, align: 'left' });
        rows(ctx, [['M(T) = [[2, 2], [1, 1]],  M(T^{*}) = [[2, 1], [2, 1]]', K.T, 14.5],
          ['range T^{*} = (null T)^{⊥}', K.U], ['null T = (range T^{*})^{⊥}', K.bad]], 250, 392, { lh: 26 });
        head(ctx, 'W:  null T^{*} ⊥ range T', cx, 74, C.GREY_A);
        Q2.draw(ctx);
        line(ctx, Q2, O2, [2, 1], K.w, { width: 2.6 });
        line(ctx, Q2, O2, [1, -2], K.bad, { width: 2.6, dash: [7, 5] });
        raP(ctx, Q2, O2, [2, 1], [1, -2], 14);
        tx(ctx, 'range T = span(2, 1)', Q2.X(-2.1), Q2.Y(-1.5), { size: 14.5, color: K.w, align: 'left' });
        tx(ctx, 'null T^{*} = span(1, -2)', Q2.X(0.95), Q2.Y(-1.55), { size: 14.5, color: K.bad, align: 'left' });
        arr(ctx, Q2, O2, [2, 1], K.w, { width: 3 });
        tx(ctx, 'Tv = (2, 1)', Q2.X(1.3), Q2.Y(1.3), { size: 14.5, color: K.w });
        rows(ctx, [['w ∈ null T^{*} ⇔ ⟨Tv, w⟩ = 0 for all v', K.f, 14.5],
          ['null T^{*} = (range T)^{⊥}', K.bad], ['range T = (null T^{*})^{⊥}', K.w]], cx, 392, { lh: 26 });
      });
      // ---- step 3: matrix entries are inner products in orthonormal bases
      fade(ctx, W(p, 3), () => {
        LP(ctx); RP(ctx);
        head(ctx, 'Te_{2} in the orthonormal basis f_{1}, f_{2}', 250, 74, C.GREY_A);
        PM.draw(ctx);
        seg(ctx, PM.X(2), PM.Y(1), PM.X(2), PM.Y(0), K.s, { dash: [5, 4], width: 1.6 });
        seg(ctx, PM.X(2), PM.Y(1), PM.X(0), PM.Y(1), K.s, { dash: [5, 4], width: 1.6 });
        arr(ctx, PM, O2, [1, 0], C.GREY_A, { width: 3 }); arr(ctx, PM, O2, [0, 1], C.GREY_A, { width: 3 });
        tx(ctx, 'f_{1}', PM.X(1) - 4, PM.Y(0) + 18, { size: 15, color: C.GREY_A });
        tx(ctx, 'f_{2}', PM.X(0) - 16, PM.Y(1) - 6, { size: 15, color: C.GREY_A });
        arr(ctx, PM, O2, [2, 1], K.w, { width: 3.2 });
        tx(ctx, 'Te_{2} = (2, 1)', PM.X(2) + 8, PM.Y(1) - 8, { size: 15, color: K.w, align: 'left' });
        dot(ctx, PM.X(2), PM.Y(0), K.s, 5); dot(ctx, PM.X(0), PM.Y(1), K.s, 5);
        tx(ctx, '⟨Te_{2}, f_{1}⟩ = 2', PM.X(2), PM.Y(0) + 20, { size: 14.5, color: K.s });
        tx(ctx, '⟨Te_{2}, f_{2}⟩ = 1', PM.X(0) + 70, PM.Y(1) - 16, { size: 14.5, color: K.s });
        tx(ctx, 'Te_{2} = ⟨Te_{2}, f_{1}⟩f_{1} + ⟨Te_{2}, f_{2}⟩f_{2}', 250, 432, { size: 15, color: K.w });
        sans(ctx, 'coordinates are inner products only because f_{1}, f_{2} is orthonormal', 250, 456, C.GREY_B, { size: 13 });
        head(ctx, '7.9: M(T^{*}) = (M(T))^{*}', cx, 82, K.hi);
        mt(ctx, 'M(T) =', 600, 132, K.T, { align: 'right' });
        matrix(ctx, 608, 106, [['1', '2'], ['0', '1']], { cw: 40, ch: 26, color: (r, c) => (c === 1 ? K.w : C.GREY_A), bg: (r, c) => (c === 1 ? K.w : null) });
        mt(ctx, 'M(T^{*}) =', 790, 132, K.f, { align: 'right' });
        matrix(ctx, 798, 106, [['1', '0'], ['2', '1']], { cw: 40, ch: 26, color: (r, c) => (r === 1 ? K.f : C.GREY_A), bg: (r, c) => (r === 1 ? K.f : null) });
        sans(ctx, 'column 2 of M(T) becomes row 2 of M(T^{*})', cx, 184, C.GREY_B);
        mt(ctx, 'M(T^{*})_{j,k} = ⟨T^{*}f_{k}, e_{j}⟩ = ⟨f_{k}, Te_{j}⟩', cx, 220, K.f);
        mt(ctx, '= conj(⟨Te_{j}, f_{k}⟩) = conj(M(T)_{k,j})', cx, 248, K.f);
        sans(ctx, 'a complex example: conjugate and transpose', cx, 292, C.GREY_B);
        matrix(ctx, 540, 312, [['1', '2 + i'], ['3i', '4']], { cw: 62, ch: 28, color: (r, c) => (r !== c ? K.T : C.GREY_A) });
        mt(ctx, '↦', 685, 340, C.GREY_A, { size: 18 });
        matrix(ctx, 716, 312, [['1', '-3i'], ['2 - i', '4']], { cw: 62, ch: 28, color: (r, c) => (r !== c ? K.f : C.GREY_A) });
        tx(ctx, 'entry (1, 2) = conj(entry (2, 1)) = conj(3i) = -3i', cx, 400, { size: 14.5, color: K.f });
      });
      // ---- step 4: the rule fails in the basis b_1 = (1, 0), b_2 = (1, 1)
      fade(ctx, W(p, 4), () => {
        LP(ctx); RP(ctx);
        head(ctx, 'the basis b_{1} = (1, 0), b_{2} = (1, 1) is not orthonormal', 250, 74, C.GREY_A);
        PB.draw(ctx, { axis: C.GREY_D });
        clipP(ctx, PB, () => {
          for (let k = -6; k <= 6; k++) {
            line(ctx, PB, [k, 0], [1, 1], C.GREY_D, { width: 1 });
          }
        });
        arr(ctx, PB, O2, [1, 0], K.v, { width: 3.2 }); arr(ctx, PB, O2, [1, 1], K.v, { width: 3.2 });
        tx(ctx, 'b_{1}', PB.X(1) + 4, PB.Y(0) + 18, { size: 15, color: K.v });
        tx(ctx, 'b_{2}', PB.X(1) + 14, PB.Y(1) + 4, { size: 15, color: K.v });
        arr(ctx, PB, O2, [-2, 0], K.fa, { width: 2, dash: [5, 4] });
        arr(ctx, PB, [-2, 0], [1, 3], K.fa, { width: 2, dash: [5, 4] });
        arr(ctx, PB, O2, [1, 3], K.f, { width: 3.2 });
        tx(ctx, 'T^{*}b_{2} = (1, 3)', PB.X(1) + 8, PB.Y(3), { size: 15, color: K.f, align: 'left' });
        tx(ctx, '-2b_{1}', PB.X(-1), PB.Y(0) + 18, { size: 14.5, color: K.fa });
        tx(ctx, '+3b_{2}', PB.X(-0.5) - 10, PB.Y(1.5), { size: 14.5, color: K.fa, align: 'right' });
        tx(ctx, 'T^{*}b_{2} = -2b_{1} + 3b_{2}', 250, 446, { size: 15.5, color: K.f });
        head(ctx, 'Caution (p. 232, Ex 7A.14)', cx, 82, K.bad);
        sans(ctx, 'same T(x, y) = (x + 2y, y), basis b_{1}, b_{2}:', cx, 112, C.GREY_B);
        mt(ctx, 'M(T) =', 600, 160, K.T, { align: 'right' });
        matrix(ctx, 608, 136, [['1', '2'], ['0', '1']], { cw: 40, ch: 26, color: () => K.T });
        mt(ctx, 'M(T)^{*} =', 800, 160, K.T, { align: 'right' });
        matrix(ctx, 808, 136, [['1', '0'], ['2', '1']], { cw: 40, ch: 26, color: () => K.T });
        mt(ctx, 'M(T^{*}) =', 680, 232, K.f, { align: 'right' });
        matrix(ctx, 688, 208, [['-1', '-2'], ['2', '3']], { cw: 44, ch: 26, color: () => K.f });
        mt(ctx, '≠ M(T)^{*}', 790, 232, K.bad, { align: 'left' });
        tx(ctx, 'since ⟨b_{1}, b_{2}⟩ = 1 ≠ 0, the entries', cx, 296, { size: 15, color: C.GREY_A });
        tx(ctx, 'of M(T) are not the numbers ⟨Tb_{k}, b_{j}⟩', cx, 322, { size: 15, color: C.GREY_A });
        tx(ctx, 'Riesz V ↔ V′ (6.58):', cx, 370, { size: 15, color: K.f });
        tx(ctx, 'U^{⊥} ↔ U^{0},   T^{*} ↔ dual map T′', cx, 398, { size: 15, color: K.f });
      });
    }, { st: 0 });
    const n = F.note(s, 'Linearity of T^{∗} ∈ L(W, V) follows because ⟨Tv, a w⟩ = conj(a)⟨Tv, w⟩ = conj(a)⟨v, T^{∗} w⟩ = ⟨v, a T^{∗} w⟩.');
    s.step("7.1 & 7.4 For fixed w ∈ W, v ↦ ⟨Tv, w⟩ is in V′, so Riesz (6.42) defines a unique T<sup>∗</sup> w in V with ⟨Tv, w⟩ = ⟨v, T<sup>∗</sup> w⟩ for every v ∈ V.", t => {
      F.say(t, n, 'Linearity of T^{∗} ∈ L(W, V) follows because ⟨Tv, a w⟩ = conj(a)⟨Tv, w⟩ = conj(a)⟨v, T^{∗} w⟩ = ⟨v, a T^{∗} w⟩.');
    });
    s.step('7.5 Algebraic rules: (S+T)<sup>∗</sup> = S<sup>∗</sup> + T<sup>∗</sup>, (λ T)<sup>∗</sup> = conj(λ) T<sup>∗</sup>, (T<sup>∗</sup>)<sup>∗</sup> = T, I<sup>∗</sup> = I, (ST)<sup>∗</sup> = T<sup>∗</sup> S<sup>∗</sup>, and (T<sup>−1</sup>)<sup>∗</sup> = (T<sup>∗</sup>)<sup>−1</sup> when T is invertible.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Note T ↦ T^{∗} is R-linear when F = R, and conjugate-linear when F = C because (λ T)^{∗} = conj(λ) T^{∗}.');
    });
    s.step('7.6(a)-(d) w ∈ null T<sup>∗</sup> ⇔ ⟨v, T<sup>∗</sup> w⟩ = 0 for all v ⇔ ⟨Tv, w⟩ = 0 for all v ⇔ w ∈ (range T)<sup>⊥</sup>, so null T<sup>∗</sup> = (range T)<sup>⊥</sup>.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Taking ⊥ via 6.52 and replacing T by T^{∗} gives range T = (null T^{∗})^{⊥} and range T^{∗} = (null T)^{⊥}.');
    });
    s.step('7.9 In orthonormal bases e<sub>1</sub>, …, e<sub>n</sub> of V and f<sub>1</sub>, …, f<sub>m</sub> of W, M(T)<sub>j,k</sub> = ⟨Te<sub>k</sub>, f<sub>j</sub>⟩, because Te<sub>k</sub> = ⟨Te<sub>k</sub>, f<sub>1</sub>⟩ f<sub>1</sub> + ⋯ + ⟨Te<sub>k</sub>, f<sub>m</sub>⟩ f<sub>m</sub>.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Thus M(T^{∗})_{j,k} = ⟨T^{∗} f_{k}, e_{j}⟩ = ⟨f_{k}, Te_{j}⟩ = conj(⟨Te_{j}, f_{k}⟩) = conj(M(T)_{k,j}), so M(T^{∗}) = (M(T))^{∗}.');
    });
    s.step('Book p. 232 Caution & Ex 7A.14: M(T<sup>∗</sup>) = (M(T))<sup>∗</sup> can fail in bases that are not orthonormal, where the entries of M(T) are no longer the inner products ⟨Te<sub>k</sub>, f<sub>j</sub>⟩.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, "And under Riesz V ↔ V′ (6.58), U^{⊥} corresponds to U^{0} and T^{∗} corresponds to the dual map T′.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7.10-7.17
  (function () {
    if (!document.getElementById('s-self-adjoint-quadratic-forms-710-717')) return;
    const s = new Scene('#s-self-adjoint-quadratic-forms-710-717');
    F.title(s, 'Sections 7.10-7.17: self-adjoint operators behave like real numbers');
    const PE = plane({ x: 50, y: 88, w: 400, h: 340, xr: [-3.3, 3.3], yr: [-3.1, 3.1] });
    const Pz = plane({ x: 600, y: 96, w: 220, h: 116, xr: [-2.2, 2.2], yr: [-1.5, 1.5] });
    const PC = plane({ x: 50, y: 92, w: 400, h: 320, xr: [-0.6, 5.8], yr: [-2.7, 2.7] });
    const PR = plane({ x: 50, y: 92, w: 400, h: 330, xr: [-2.1, 2.1], yr: [-1.9, 1.9] });
    const PN = plane({ x: 50, y: 96, w: 400, h: 300, xr: [-0.3, 3.3], yr: [-1.5, 1.5] });
    const PQ = plane({ x: 50, y: 92, w: 400, h: 330, xr: [-2.3, 2.3], yr: [-2.0, 2.0] });
    const Tsa = [[2, 1], [1, 2]];
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0: real eigenvalues
      fade(ctx, W(p, 0), () => {
        head(ctx, 'T = [[2, 1], [1, 2]] = T^{*} maps the unit circle', 250, 74, C.GREY_A);
        PE.draw(ctx);
        line(ctx, PE, O2, [1, 1], K.U, { width: 1.2, dash: [4, 5] }); line(ctx, PE, O2, [1, -1], K.U, { width: 1.2, dash: [4, 5] });
        circ(ctx, PE, O2, 1, K.v, { dash: [5, 4], width: 1.8 });
        imgC(ctx, PE, Tsa, K.w, { fill: K.w, fa: 0.08 });
        const a = 1 / R2;
        arr(ctx, PE, O2, [3 * a, 3 * a], K.w, { width: 3 });
        arr(ctx, PE, O2, [a, -a], K.w, { width: 3 });
        arr(ctx, PE, O2, [a, a], K.v, { width: 3.4 });
        raP(ctx, PE, O2, [1, 1], [1, -1], 12);
        tx(ctx, 'Te_{1} = 3e_{1}', PE.X(3 * a) + 4, PE.Y(3 * a) - 12, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'e_{1}', PE.X(a) - 10, PE.Y(a) - 6, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'Te_{2} = e_{2}', PE.X(a) + 8, PE.Y(-a) + 16, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'eigenvalues 3 and 1 are real', 250, 448, { size: 15.5, color: K.e });
        head(ctx, '7.10-7.12: T = T^{*} mirrors z = conj(z)', cx, 82, K.hi);
        Pz.draw(ctx, {});
        seg(ctx, Pz.x, Pz.Y(0), Pz.x + Pz.w, Pz.Y(0), K.T, { width: 3 });
        dot(ctx, Pz.X(1.2), Pz.Y(0.9), K.v, 5); dot(ctx, Pz.X(1.2), Pz.Y(-0.9), K.v, 5, { hollow: true });
        seg(ctx, Pz.X(1.2), Pz.Y(0.9), Pz.X(1.2), Pz.Y(-0.9), K.v, { dash: [3, 4], width: 1.2 });
        tx(ctx, 'z', Pz.X(1.2) + 10, Pz.Y(0.9), { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'conj(z)', Pz.X(1.2) + 10, Pz.Y(-0.9), { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'z = conj(z) on R', Pz.X(-2.1), Pz.Y(0) - 14, { size: 14, color: K.T, align: 'left' });
        rows(ctx, [
          ['Tv = λv, v ≠ 0:', C.GREY_B, 14.5, 'sans'],
          ['λ||v||^{2} = ⟨λv, v⟩ = ⟨Tv, v⟩', C.GREY_A],
          ['= ⟨v, Tv⟩ = ⟨v, λv⟩ = conj(λ)||v||^{2}', C.GREY_A],
          ['λ = conj(λ), so λ ∈ R', K.e]], cx, 256, { lh: 32 });
        tx(ctx, 'here e_{1}, e_{2} = (1, ±1)/√2 are orthogonal', cx, 400, { size: 14.5, color: K.v });
      });
      // ---- step 1: polarization over C, T = [[1, 2], [0, 2]], u = e_2, w = e_1
      fade(ctx, W(p, 1), () => {
        head(ctx, 'q(x) = ⟨Tx, x⟩ at four points, in C', 250, 74, C.GREY_A);
        PC.draw(ctx); reim(ctx, PC);
        const q = [[5, 0], [1, 0], [3, -2], [3, 2]];
        arr(ctx, PC, q[1], q[0], K.s, { width: 2, dash: [6, 4] });
        arr(ctx, PC, q[3], q[2], K.s, { width: 2, dash: [6, 4] });
        q.forEach(z => dot(ctx, PC.X(z[0]), PC.Y(z[1]), K.s, 6));
        tx(ctx, 'q(u + w) = 5', PC.X(5), PC.Y(0) + 22, { size: 14.5, color: K.s });
        tx(ctx, 'q(u - w) = 1', PC.X(1), PC.Y(0) - 16, { size: 14.5, color: K.s });
        tx(ctx, 'q(u + iw) = 3 - 2i', PC.X(3) + 10, PC.Y(-2) + 4, { size: 14.5, color: K.s, align: 'left' });
        tx(ctx, 'q(u - iw) = 3 + 2i', PC.X(3) + 10, PC.Y(2) + 4, { size: 14.5, color: K.s, align: 'left' });
        sans(ctx, '4', PC.X(4), PC.Y(0) - 14, K.s);
        sans(ctx, '-4i', PC.X(3) - 8, PC.Y(1), K.s, { align: 'right' });
        dot(ctx, PC.X(2), PC.Y(0), K.hi, 7);
        tx(ctx, '⟨Tu, w⟩ = 2', PC.X(2), PC.Y(0) + 34, { size: 15, color: K.hi });
        tx(ctx, 'T = [[1, 2], [0, 2]],  u = e_{2},  w = e_{1}', 250, 448, { size: 15, color: K.T });
        head(ctx, '7.13: polarization over C', cx, 82, K.hi);
        rows(ctx, [
          ['⟨Tu, w⟩ = (q(u + w) - q(u - w))/4', C.GREY_A],
          ['+ i(q(u + iw) - q(u - iw))/4', C.GREY_A],
          ['= (5 - 1)/4 + i((3 - 2i) - (3 + 2i))/4', K.s],
          ['= 1 + i(-4i)/4 = 1 + 1 = 2', K.s]], cx, 120, { lh: 32 });
        tx(ctx, 'check: Te_{2} = (2, 2), ⟨Te_{2}, e_{1}⟩ = 2', cx, 268, { size: 15, color: K.T });
        sans(ctx, 'so if q(v) = ⟨Tv, v⟩ = 0 for every v,', cx, 320, C.GREY_A);
        sans(ctx, 'then ⟨Tu, w⟩ = 0 for all u, w, and T = 0', cx, 344, C.GREY_A);
        sans(ctx, 'no self-adjoint hypothesis is needed over C', cx, 388, C.GREY_B);
      });
      // ---- step 2: rotation over R
      fade(ctx, W(p, 2), () => {
        head(ctx, 'T(x, y) = (-y, x): every Tv is perpendicular to v', 250, 74, C.GREY_A);
        PR.draw(ctx);
        circ(ctx, PR, O2, 1.5, C.GREY_D, { dash: [4, 4] });
        [30, 200].forEach((deg, i) => {
          const a = deg * Math.PI / 180, v = [1.5 * Math.cos(a), 1.5 * Math.sin(a)], Tv = [-v[1], v[0]];
          arr(ctx, PR, O2, v, K.v, { width: 2.8 });
          arr(ctx, PR, O2, Tv, K.w, { width: 2.2, dash: [6, 4] });
          raP(ctx, PR, O2, v, Tv, 11);
          const sg = i ? -1 : 1;
          tx(ctx, i ? 'v′' : 'v', PR.X(v[0] * 1.12), PR.Y(v[1] * 1.12) - 4 * sg, { size: 15.5, color: K.v });
          tx(ctx, i ? 'Tv′' : 'Tv', PR.X(Tv[0] * 1.14), PR.Y(Tv[1] * 1.14), { size: 15.5, color: K.w });
        });
        tx(ctx, '⟨Tv, v⟩ = 0 for every v in R^{2}, yet T ≠ 0', 250, 448, { size: 15, color: K.bad });
        head(ctx, 'Counterexample over R (p. 234)', cx, 82, K.bad);
        rows(ctx, [
          ['⟨T(x, y), (x, y)⟩ = -yx + xy = 0', K.s],
          ['but T(1, 0) = (0, 1) ≠ 0', K.bad]], cx, 120, { lh: 32 });
        sans(ctx, 'polarization over R only reaches the symmetric part:', cx, 198, C.GREY_B);
        tx(ctx, '(q(u + w) - q(u - w))/4 = 0 ≠ 1 = ⟨Te_{1}, e_{2}⟩', cx, 226, { size: 14.5, color: K.bad });
        sans(ctx, 'over C the same matrix has the eigenvector (1, -i):', cx, 280, C.GREY_B);
        tx(ctx, 'T(1, -i) = (i, 1) = i(1, -i)', cx, 310, { size: 15, color: K.w });
        tx(ctx, '⟨T(1, -i), (1, -i)⟩ = i · 2 = 2i ≠ 0', cx, 340, { size: 15, color: K.s });
        sans(ctx, 'the ±i terms of 7.13 are unavailable over R', cx, 392, C.GREY_A);
      });
      // ---- step 3: values <Tv, v> for unit v; self-adjoint means real
      fade(ctx, W(p, 3), () => {
        head(ctx, 'all values ⟨Tv, v⟩ with ||v|| = 1, in C', 250, 74, C.GREY_A);
        PN.draw(ctx); reim(ctx, PN);
        ctx.save(); ctx.beginPath(); ctx.ellipse(PN.X(1.5), PN.Y(0), R5 / 2 * PN.k, PN.k, 0, 0, 2 * Math.PI);
        ctx.globalAlpha *= 0.14; ctx.fillStyle = K.fa; ctx.fill(); ctx.globalAlpha /= 0.14;
        ctx.strokeStyle = K.fa; ctx.lineWidth = 2; ctx.stroke(); ctx.restore();
        seg(ctx, PN.X(1.5 - R5 / 2), PN.Y(0), PN.X(1.5 + R5 / 2), PN.Y(0), K.T, { width: 4 });
        dot(ctx, PN.X(1), PN.Y(0), K.e, 5); dot(ctx, PN.X(2), PN.Y(0), K.e, 5);
        dot(ctx, PN.X(1.5), PN.Y(-1), K.v, 6); dot(ctx, PN.X(1.5), PN.Y(1), K.f, 6);
        vec(ctx, PN.X(1.5), PN.Y(1), PN.X(1.5), PN.Y(-1) - 7, K.bad, { width: 2.2 });
        tx(ctx, 'z = ⟨Tv, v⟩ = 1.5 - i', PN.X(1.5) + 12, PN.Y(-1) + 4, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'conj(z) = ⟨T^{*}v, v⟩', PN.X(1.5) + 12, PN.Y(1) - 4, { size: 14.5, color: K.f, align: 'left' });
        tx(ctx, 'z - conj(z) = -2i', PN.X(1.5) - 10, PN.Y(0.45), { size: 14.5, color: K.bad, align: 'right' });
        tx(ctx, 'eigenvalues 1, 2', PN.X(1.5), PN.Y(0) + 46, { size: 14, color: K.e });
        rows(ctx, [['T = [[1, 2], [0, 2]]: an ellipse of values', K.fa, 14.5],
          ['(T + T^{*})/2 = [[1, 1], [1, 2]]: only the gold segment', K.T, 14.5]], 250, 422, { lh: 24 });
        head(ctx, '7.14-7.15: self-adjoint ⇔ ⟨Tv, v⟩ real', cx, 82, K.hi);
        rows(ctx, [
          ['⟨T^{*}v, v⟩ = ⟨v, Tv⟩ = conj(⟨Tv, v⟩)', K.f],
          ['⟨(T - T^{*})v, v⟩ = ⟨Tv, v⟩ - conj(⟨Tv, v⟩)', C.GREY_A],
          ['= 2i Im⟨Tv, v⟩', K.bad]], cx, 120, { lh: 32 });
        tx(ctx, 'v = (i, 1)/√2:  Tv = (2 + i, 2)/√2', cx, 236, { size: 15, color: K.v });
        tx(ctx, '⟨Tv, v⟩ = (3 - 2i)/2 = 1.5 - i', cx, 266, { size: 15, color: K.v });
        sans(ctx, 'by 7.13 applied to T - T^{*} (over C):', cx, 318, C.GREY_B);
        tx(ctx, 'T = T^{*} ⇔ Im⟨Tv, v⟩ = 0 for every v', cx, 348, { size: 15.5, color: K.T });
        sans(ctx, 'the value set collapses onto the real axis', cx, 384, C.GREY_B);
      });
      // ---- step 4: real polarization for T = T^*
      fade(ctx, W(p, 4), () => {
        head(ctx, 'q(v) = ⟨Tv, v⟩ = 2x^{2} + 2xy + 2y^{2},  T = T^{*}', 250, 74, C.GREY_A);
        PQ.draw(ctx);
        // level sets q = 2 and q = 6: v = sqrt(c) T^(-1/2) (cos, sin)
        for (const [c, col] of [[2, K.s], [6, K.s]]) {
          const a = Math.sqrt(c / 3), b = Math.sqrt(c / 1);
          ctx.save(); ctx.translate(PQ.X(0), PQ.Y(0)); ctx.rotate(-Math.PI / 4);
          ctx.beginPath(); ctx.ellipse(0, 0, a * PQ.k, b * PQ.k, 0, 0, 2 * Math.PI);
          ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.setLineDash([5, 4]); ctx.stroke(); ctx.restore();
        }
        arr(ctx, PQ, O2, [1, 0], K.v, { width: 3 }); arr(ctx, PQ, O2, [0, 1], K.v, { width: 3 });
        arr(ctx, PQ, O2, [1, 1], C.BLUE_D, { width: 2.6 }); arr(ctx, PQ, O2, [1, -1], C.BLUE_D, { width: 2.6 });
        tx(ctx, 'u = e_{1}', PQ.X(0.5), PQ.Y(0) + 18, { size: 14.5, color: K.v });
        tx(ctx, 'w = e_{2}', PQ.X(0) - 8, PQ.Y(1), { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'u + w: q = 6', PQ.X(1) + 8, PQ.Y(1) - 8, { size: 14.5, color: C.BLUE_D, align: 'left' });
        tx(ctx, 'u - w: q = 2', PQ.X(1) + 8, PQ.Y(-1) + 10, { size: 14.5, color: C.BLUE_D, align: 'left' });
        sans(ctx, 'q = 6', PQ.X(-1.7), PQ.Y(1.8), K.s); sans(ctx, 'q = 2', PQ.X(-0.6), PQ.Y(-1.25), K.s);
        tx(ctx, 'T = [[2, 1], [1, 2]]', 250, 448, { size: 15, color: K.T });
        head(ctx, '7.16-7.17: real polarization', cx, 82, K.hi);
        rows(ctx, [
          ['T = T^{*} over R:  ⟨Tw, u⟩ = ⟨w, Tu⟩ = ⟨Tu, w⟩', C.GREY_A, 14.5],
          ['⟨Tu, w⟩ = (q(u + w) - q(u - w))/4', K.s],
          ['= (6 - 2)/4 = 1 = ⟨Te_{1}, e_{2}⟩', K.s]], cx, 120, { lh: 32 });
        sans(ctx, 'q determines every ⟨Tu, w⟩, so for self-adjoint T', cx, 238, C.GREY_A);
        tx(ctx, '⟨Tv, v⟩ = 0 for all v  ⇒  T = 0', cx, 268, { size: 16, color: K.T });
        sans(ctx, 'over R and over C', cx, 296, C.GREY_A);
        sans(ctx, 'the rotation of step 3 escapes only because', cx, 348, C.GREY_B);
        sans(ctx, 'it is not self-adjoint: ⟨Te_{1}, e_{2}⟩ = 1 ≠ ⟨Te_{2}, e_{1}⟩ = -1', cx, 372, C.GREY_B);
      });
    }, { st: 0 });
    const n = F.note(s, 'λ ‖v‖^{2} = ⟨Tv, v⟩ = ⟨v, Tv⟩ = conj(λ) ‖v‖^{2} ⇒ λ = conj(λ), so λ is in R.');
    s.step('7.10-7.12 Analogy with C: T = T<sup>∗</sup> mirrors z = conj(z) (real numbers); if Tv = λ v with v ≠ 0, then λ is real.', t => {
      F.say(t, n, 'λ ‖v‖^{2} = ⟨Tv, v⟩ = ⟨v, Tv⟩ = conj(λ) ‖v‖^{2} ⇒ λ = conj(λ), so λ is in R.');
    });
    s.step('7.13 Over F = C, polarization recovers ⟨Tu, w⟩ from four diagonal values ⟨T(u +- w), u +- w⟩ and ⟨T(u +- iw), u +- iw⟩.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Hence over C (with no self-adjoint hypothesis), ⟨Tv, v⟩ = 0 for all v ⇔ T = 0.');
    });
    s.step('Book p. 234 Counterexample over R: 90-deg rotation T(x, y) = (−y, x) on R<sup>2</sup> has ⟨T(x,y), (x,y)⟩ = 0 for every (x, y), yet T ≠ 0.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'The +-i polarization terms in 7.13 are essential, and over R they are unavailable.');
    });
    s.step('7.14-7.15 Over F = C, ⟨T<sup>∗</sup> v, v⟩ = conj(⟨Tv, v⟩), so ⟨(T − T<sup>∗</sup>)v, v⟩ = ⟨Tv, v⟩ − conj(⟨Tv, v⟩) = 2i Im⟨Tv, v⟩.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Applying 7.13 to T − T^{∗} gives: T = T^{∗} ⇔ ⟨Tv, v⟩ in R for every v ∈ V (when F = C).');
    });
    s.step('7.16-7.17 If T is self-adjoint over R, ⟨Tw, u⟩ = ⟨Tu, w⟩, so real polarization gives ⟨Tu, w⟩ = (⟨T(u + w), u + w⟩ − ⟨T(u − w), u − w⟩)/4.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Thus for self-adjoint T over both R and C, ⟨Tv, v⟩ = 0 for all v ⇔ T = 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7.18-7.25
  (function () {
    if (!document.getElementById('s-normal-operators-equal-norms-orth-eigs-718-725')) return;
    const s = new Scene('#s-normal-operators-equal-norms-orth-eigs-718-725');
    F.title(s, 'Sections 7.18-7.25: normal operators, ||Tv|| = ||T^{*}v||, and orthogonal eigenvectors');
    const PA = plane({ x: 50, y: 88, w: 400, h: 340, xr: [-4, 4], yr: [-3.9, 3.9] });
    const PS = plane({ x: 50, y: 92, w: 400, h: 330, xr: [-2.0, 2.0], yr: [-1.75, 1.75] });
    const Gr = plane({ x: 540, y: 110, w: 340, h: 150, xr: [0, Math.PI], yr: [0, 3], equal: false, grid: false, ticks: { y: [1, 2, 3] } });
    const Pj = proj3(250, 290, 95);
    const PNs = plane({ x: 600, y: 300, w: 220, h: 110, xr: [-1.6, 1.6], yr: [-0.6, 1.3] });
    const PL = plane({ x: 50, y: 88, w: 400, h: 350, xr: [-1.2, 4.4], yr: [-4.1, 4.1] });
    const Pa = plane({ x: 48, y: 118, w: 196, h: 230, xr: [-1.15, 1.15], yr: [-1.2, 1.2] });
    const Pb = plane({ x: 258, y: 118, w: 196, h: 230, xr: [-1.15, 1.15], yr: [-1.2, 1.2] });
    const N = [[2, -3], [3, 2]], Ns = [[2, 3], [-3, 2]], Sh = [[1, 1], [0, 1]], Shs = [[1, 0], [1, 1]];
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0
      fade(ctx, W(p, 0), () => {
        head(ctx, 'T = [[2, -3], [3, 2]]: T and T^{*} on the unit circle', 250, 74, C.GREY_A);
        PA.draw(ctx);
        circ(ctx, PA, O2, 1, K.v, { dash: [5, 4], width: 1.8 });
        imgC(ctx, PA, N, K.w, { fill: K.w, fa: 0.06 });
        arr(ctx, PA, O2, [1, 0], K.v, { width: 3.2 });
        arr(ctx, PA, O2, [2, 3], K.w, { width: 3 });
        arr(ctx, PA, O2, [2, -3], K.f, { width: 3 });
        tx(ctx, 'v = (1, 0)', PA.X(1) + 4, PA.Y(0) + 18, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'Tv = (2, 3)', PA.X(2) + 8, PA.Y(3) - 6, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'T^{*}v = (2, -3)', PA.X(2) + 8, PA.Y(-3) + 8, { size: 15, color: K.f, align: 'left' });
        tx(ctx, 'both land on the circle of radius √13', 250, 452, { size: 15, color: K.s });
        head(ctx, '7.18-7.19: normal means TT^{*} = T^{*}T', cx, 82, K.hi);
        mt(ctx, 'TT^{*} =', 560, 136, C.GREY_A, { align: 'right' });
        matrix(ctx, 566, 112, [['2', '-3'], ['3', '2']], { cw: 34, ch: 24, color: () => K.T });
        matrix(ctx, 646, 112, [['2', '3'], ['-3', '2']], { cw: 34, ch: 24, color: () => K.f });
        mt(ctx, '=', 730, 136, C.GREY_A);
        matrix(ctx, 744, 112, [['13', '0'], ['0', '13']], { cw: 38, ch: 24, color: () => K.s });
        mt(ctx, '= T^{*}T', 862, 136, C.GREY_A);
        rows(ctx, [
          ['T^{*}T - TT^{*} is self-adjoint, and', C.GREY_B, 14, 'sans'],
          ['⟨(T^{*}T - TT^{*})v, v⟩ = ⟨Tv, Tv⟩ - ⟨T^{*}v, T^{*}v⟩', C.GREY_A, 14.5],
          ['= ||Tv||^{2} - ||T^{*}v||^{2}', K.s]], cx, 200, { lh: 30 });
        tx(ctx, '||Tv||^{2} = 4 + 9 = 13 = ||T^{*}v||^{2}', cx, 316, { size: 15.5, color: K.s });
        sans(ctx, 'T is a rotation by 56.31° times √13;', cx, 362, C.GREY_B);
        sans(ctx, 'T^{*} rotates by -56.31° with the same scale', cx, 386, C.GREY_B);
      });
      // ---- step 1: equal norms; the shear trap of Ex 7A.29
      fade(ctx, W(p, 1), () => {
        head(ctx, 'shear S = [[1, 1], [0, 1]]: S and S^{*} images differ', 250, 74, C.GREY_A);
        PS.draw(ctx);
        circ(ctx, PS, O2, 1, K.v, { dash: [5, 4], width: 1.6 });
        imgC(ctx, PS, Sh, K.w, { width: 2.2 });
        imgC(ctx, PS, Shs, K.f, { width: 2.2, dash: [7, 4] });
        const a = 1 / R2;
        arr(ctx, PS, O2, [a, a], K.v, { width: 3 }); arr(ctx, PS, O2, [a, -a], K.v, { width: 3 });
        arr(ctx, PS, O2, [0, 1], C.BLUE_D, { width: 2.4 });
        tx(ctx, 'u', PS.X(a) - 10, PS.Y(a) + 2, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'u′', PS.X(a) - 10, PS.Y(-a) + 8, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'e_{2}', PS.X(0) - 8, PS.Y(1) - 8, { size: 15, color: C.BLUE_D, align: 'right' });
        sans(ctx, 'S(circle)', PS.X(1.5), PS.Y(1.45), K.w); sans(ctx, 'S^{*}(circle)', PS.X(1.55), PS.Y(-0.4), K.f);
        rows(ctx, [['u = (1, 1)/√2:  ||Su||^{2} = 5/2 = ||S^{*}u||^{2}', K.s, 14.5],
          ['u′ = (1, -1)/√2:  ||Su′||^{2} = 1/2 = ||S^{*}u′||^{2}', K.s, 14.5],
          ['e_{2}:  ||Se_{2}||^{2} = 2 ≠ 1 = ||S^{*}e_{2}||^{2}', K.bad, 14.5]], 250, 404, { lh: 24 });
        head(ctx, '7.20: normal ⇔ ||Tv|| = ||T^{*}v|| for all v', cx, 82, K.hi);
        Gr.draw(ctx);
        const f1 = th => 1 + Math.sin(2 * th) + Math.sin(th) ** 2, f2 = th => 1 + Math.sin(2 * th) + Math.cos(th) ** 2;
        curve(ctx, Gr, f1, 0, Math.PI, K.w, { width: 2.4 });
        curve(ctx, Gr, f2, 0, Math.PI, K.f, { width: 2.4, dash: [7, 4] });
        dot(ctx, Gr.X(Math.PI / 4), Gr.Y(2.5), K.s, 5); dot(ctx, Gr.X(3 * Math.PI / 4), Gr.Y(0.5), K.s, 5);
        sans(ctx, 'π/4', Gr.X(Math.PI / 4), Gr.y + Gr.h + 14, C.GREY_C, { size: 13 });
        sans(ctx, '3π/4', Gr.X(3 * Math.PI / 4), Gr.y + Gr.h + 14, C.GREY_C, { size: 13 });
        sans(ctx, 'θ', Gr.x + Gr.w + 10, Gr.y + Gr.h, C.GREY_C, { size: 13 });
        tx(ctx, '||Sv||^{2}', Gr.X(1.3), Gr.Y(2.85), { size: 14, color: K.w });
        tx(ctx, '||S^{*}v||^{2}', Gr.X(2.6), Gr.Y(1.95), { size: 14, color: K.f, align: 'left' });
        sans(ctx, 'v = (cos θ, sin θ); the curves differ by cos 2θ', cx, 300, C.GREY_B);
        sans(ctx, 'Caution (Ex 7A.29): equal on the orthonormal basis', cx, 346, K.bad);
        sans(ctx, 'u, u′ is not enough; S is not normal', cx, 370, K.bad);
        tx(ctx, 'SS^{*} = [[2, 1], [1, 1]] ≠ [[1, 1], [1, 2]] = S^{*}S', cx, 410, { size: 14.5, color: K.bad });
      });
      // ---- step 2: null T = null T^*, V = null T (+) range T
      fade(ctx, W(p, 2), () => {
        head(ctx, 'T = [[2, -3, 0], [3, 2, 0], [0, 0, 0]] on R^{3}', 250, 74, C.GREY_A);
        const sq = [[-1.4, -1.4, 0], [1.4, -1.4, 0], [1.4, 1.4, 0], [-1.4, 1.4, 0]].map(q => Pj(...q));
        poly(ctx, sq, K.w, 0.12, { stroke: true, width: 1.2 });
        s3(ctx, Pj, [0, 0, -1.2], [0, 0, 1.8], K.bad, { width: 3 });
        axes3(ctx, Pj, 1.5);
        Pj.ra(ctx, [0, 0, 0], [0, 0, 1], [1, 0, 0], 13);
        v3(ctx, Pj, [0, 0, 0], [1, 0, 0], K.v, { width: 3 });
        v3(ctx, Pj, [0, 0, 0], [0.4, 0.6, 0], K.w, { width: 3 });
        tx(ctx, 'v = e_{1}', ...Pj(1.05, 0, 0).map((c, i) => c + (i ? 16 : -6)), { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'Tv = (2, 3, 0), drawn at 1/5', ...Pj(0.4, 0.6, 0).map((c, i) => c + (i ? -12 : 8)), { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'null T = null T^{*} = z-axis', ...Pj(0, 0, 1.75).map((c, i) => c + (i ? 0 : 10)), { size: 14.5, color: K.bad, align: 'left' });
        tx(ctx, 'range T = range T^{*} = xy-plane', ...Pj(1.4, 1.4, 0).map((c, i) => c + (i ? 22 : -30)), { size: 14.5, color: K.w });
        tx(ctx, 'V = null T ⊕ range T, the two parts orthogonal', 250, 448, { size: 15, color: K.s });
        head(ctx, '7.21(a)-(c)', cx, 82, K.hi);
        rows(ctx, [
          ['||Tv|| = ||T^{*}v||, so Tv = 0 ⇔ T^{*}v = 0', C.GREY_A],
          ['null T = null T^{*}', K.bad],
          ['range T = (null T^{*})^{⊥} = (null T)^{⊥}', K.w],
          ['= range T^{*}', K.w]], cx, 118, { lh: 30 });
        sans(ctx, 'not normal: N = [[0, 1], [0, 0]]', cx, 264, C.GREY_B);
        PNs.draw(ctx);
        seg(ctx, PNs.x, PNs.Y(0), PNs.x + PNs.w, PNs.Y(0), K.bad, { width: 3 });
        seg(ctx, PNs.x, PNs.Y(0) + 4, PNs.x + PNs.w, PNs.Y(0) + 4, K.w, { width: 3, dash: [6, 5] });
        tx(ctx, 'null N = range N = span(e_{1})', cx, 290, { size: 14.5, color: K.bad });
        tx(ctx, 'N^{*}e_{1} = e_{2}:  null N ≠ null N^{*}', cx, 436, { size: 14.5, color: K.bad });
      });
      // ---- step 3: same eigenvectors, conjugate eigenvalues
      fade(ctx, W(p, 3), () => {
        head(ctx, 'eigenvalues of T and of T^{*} in C', 250, 74, C.GREY_A);
        PL.draw(ctx); reim(ctx, PL);
        dot(ctx, PL.X(2), PL.Y(3), K.e, 7); dot(ctx, PL.X(2), PL.Y(-3), K.e, 7);
        dot(ctx, PL.X(2), PL.Y(3), K.f, 12, { hollow: true }); dot(ctx, PL.X(2), PL.Y(-3), K.f, 12, { hollow: true });
        bow(ctx, PL.X(2) + 16, PL.Y(3) + 8, PL.X(2) + 16, PL.Y(-3) - 8, K.f, { bend: -50 });
        bow(ctx, PL.X(2) - 16, PL.Y(-3) - 8, PL.X(2) - 16, PL.Y(3) + 8, K.f, { bend: -50 });
        tx(ctx, 'λ_{1} = 2 + 3i', PL.X(2) + 18, PL.Y(3) - 18, { size: 15, color: K.e, align: 'left' });
        tx(ctx, 'λ_{2} = 2 - 3i', PL.X(2) + 18, PL.Y(-3) + 20, { size: 15, color: K.e, align: 'left' });
        tx(ctx, 'on v_{1}', PL.X(3.35), PL.Y(0.7), { size: 14.5, color: K.f });
        tx(ctx, 'on v_{2}', PL.X(0.65), PL.Y(0.7), { size: 14.5, color: K.f });
        tx(ctx, 'T^{*}v_{1} = conj(λ_{1})v_{1} = λ_{2}v_{1}', 250, 452, { size: 15, color: K.f });
        head(ctx, '7.21(d)-(e) for T = [[2, -3], [3, 2]]', cx, 82, K.hi);
        rows(ctx, [
          ['(T - λI)^{*} = T^{*} - conj(λ)I, and T - λI is normal', C.GREY_A, 14.5],
          ['||(T - λI)v|| = ||(T^{*} - conj(λ)I)v||', K.s]], cx, 116, { lh: 30 });
        tx(ctx, 'v_{1} = (i, 1)/√2,  λ_{1} = 2 + 3i:', cx, 196, { size: 15, color: K.v });
        mt(ctx, 'T - λ_{1}I =', 620, 242, C.GREY_A, { align: 'right' });
        matrix(ctx, 628, 218, [['-3i', '-3'], ['3', '-3i']], { cw: 44, ch: 24, color: () => K.T });
        tx(ctx, '(i, 1) ↦ (3 - 3, 3i - 3i) = 0', 840, 242, { size: 14.5, color: K.s });
        mt(ctx, 'T^{*} - λ_{2}I =', 620, 300, C.GREY_A, { align: 'right' });
        matrix(ctx, 628, 276, [['3i', '3'], ['-3', '3i']], { cw: 44, ch: 24, color: () => K.f });
        tx(ctx, '(i, 1) ↦ (-3 + 3, -3i + 3i) = 0', 840, 300, { size: 14.5, color: K.s });
        tx(ctx, 'Tv = λv  ⇔  T^{*}v = conj(λ)v', cx, 364, { size: 16, color: K.f });
        sans(ctx, 'normal T and T^{*} share every eigenvector', cx, 396, C.GREY_B);
      });
      // ---- step 4: orthogonal eigenvectors
      fade(ctx, W(p, 4), () => {
        head(ctx, 'eigenvectors for distinct eigenvalues', 250, 74, C.GREY_A);
        Pa.draw(ctx); Pb.draw(ctx);
        sans(ctx, 'normal [[2, 1], [1, 2]]', 149, 102, K.s, { size: 13.5 });
        sans(ctx, 'not normal [[2, 1], [0, 1]]', 357, 102, K.bad, { size: 13.5 });
        const a = 1 / R2;
        line(ctx, Pa, O2, [1, 1], K.U, { width: 1.2, dash: [4, 4] }); line(ctx, Pa, O2, [1, -1], K.U, { width: 1.2, dash: [4, 4] });
        arr(ctx, Pa, O2, [a, a], K.v, { width: 3 }); arr(ctx, Pa, O2, [a, -a], K.v, { width: 3 });
        raP(ctx, Pa, O2, [1, 1], [1, -1], 12);
        tx(ctx, 'u: α = 3', Pa.X(a) + 4, Pa.Y(a) - 12, { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'v: β = 1', Pa.X(a) + 4, Pa.Y(-a) + 14, { size: 14, color: K.e, align: 'left' });
        line(ctx, Pb, O2, [1, 0], K.U, { width: 1.2, dash: [4, 4] }); line(ctx, Pb, O2, [1, -1], K.U, { width: 1.2, dash: [4, 4] });
        arr(ctx, Pb, O2, [1, 0], K.v, { width: 3 }); arr(ctx, Pb, O2, [a, -a], K.v, { width: 3 });
        ctx.save(); ctx.strokeStyle = K.bad; ctx.lineWidth = 1.8; ctx.beginPath(); ctx.arc(Pb.X(0), Pb.Y(0), 30, 0, Math.PI / 4); ctx.stroke(); ctx.restore();
        tx(ctx, '45°', Pb.X(0) + 44, Pb.Y(0) + 14, { size: 14, color: K.bad, align: 'left' });
        tx(ctx, 'λ = 2', Pb.X(1), Pb.Y(0) - 14, { size: 14, color: K.e });
        tx(ctx, 'λ = 1', Pb.X(a) + 4, Pb.Y(-a) + 14, { size: 14, color: K.e, align: 'left' });
        tx(ctx, '⟨u, v⟩ = 0', 149, 372, { size: 15, color: K.s });
        tx(ctx, '⟨(1, 0), (1, -1)/√2⟩ = 1/√2 ≠ 0', 357, 372, { size: 14, color: K.bad });
        sans(ctx, 'normality is what forces the right angle', 250, 430, C.GREY_B);
        head(ctx, '7.22: (α - β)⟨u, v⟩ = 0', cx, 82, K.hi);
        rows(ctx, [
          ['Tu = αu, Tv = βv, so T^{*}v = conj(β)v (7.21)', C.GREY_A, 14.5],
          ['(α - β)⟨u, v⟩ = ⟨αu, v⟩ - ⟨u, conj(β)v⟩', C.GREY_A],
          ['= ⟨Tu, v⟩ - ⟨u, T^{*}v⟩ = 0', K.s],
          ['α ≠ β  ⇒  ⟨u, v⟩ = 0', K.s]], cx, 116, { lh: 30 });
        head(ctx, '7.23-7.25 over C: T = A + iB', cx, 260, K.hi);
        rows(ctx, [
          ['A = (T + T^{*})/2,  B = (T - T^{*})/(2i), both self-adjoint', C.GREY_A, 14],
          ['T = [[2, -3], [3, 2]]:  A = 2I,  B = [[0, 3i], [-3i, 0]]', K.T, 14.5],
          ['AB = BA, matching T normal', K.s]], cx, 294, { lh: 30 });
        sans(ctx, 'in general: T normal ⇔ AB = BA', cx, 410, C.GREY_B);
      });
    }, { st: 0 });
    const n = F.note(s, 'Notice T^{∗} T − T T^{∗} is always self-adjoint, with ⟨(T^{∗} T − T T^{∗})v, v⟩ = ‖Tv‖^{2} − ‖T^{∗} v‖^{2}.');
    s.step('7.18-7.19 T ∈ L(V) is normal if TT<sup>∗</sup> = T<sup>∗</sup> T (e.g. [[2,−3],[3,2]] has TT<sup>∗</sup> = T<sup>∗</sup> T = 13I).', t => {
      F.say(t, n, 'Notice T^{∗} T − T T^{∗} is always self-adjoint, with ⟨(T^{∗} T − T T^{∗})v, v⟩ = ‖Tv‖^{2} − ‖T^{∗} v‖^{2}.');
    });
    s.step('7.20 Applying Theorem 7.16 to self-adjoint T<sup>∗</sup> T − T T<sup>∗</sup> gives the key metric test for normality.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'T is normal ⇔ ‖Tv‖ = ‖T^{∗} v‖ for every v ∈ V (caution Ex 7A.29: equality on one basis is not enough).');
    });
    s.step('7.21(a)-(c) ‖Tv‖ = ‖T<sup>∗</sup> v‖ forces null T = null T<sup>∗</sup>, hence range T = (null T<sup>∗</sup>)<sup>⊥</sup> = (null T)<sup>⊥</sup> = range T<sup>∗</sup>.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'And V = null T ⊕ (null T)^{⊥} becomes the orthogonal direct sum V = null T ⊕ range T.');
    });
    s.step('7.21(d)-(e) Since T − λ I is also normal with adjoint T<sup>∗</sup> − conj(λ) I, ‖(T − λ I)v‖ = ‖(T<sup>∗</sup> − conj(λ) I)v‖ for every v.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Hence Tv = λ v ⇔ T^{∗} v = conj(λ) v: normal T and T^{∗} have the same eigenvectors.');
    });
    s.step('7.22-7.25 If Tu = α u and Tv = β v (α ≠ β), then T<sup>∗</sup> v = conj(β) v ⇒ (α − β)⟨u, v⟩ = ⟨Tu, v⟩ − ⟨u, T<sup>∗</sup> v⟩ = 0, so ⟨u, v⟩ = 0.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'And over C, T = A + iB with self-adjoint A = (T+T^{∗})/2, B = (T-T^{∗})/(2i); T is normal ⇔ AB = BA.');
    });
    s.done();
  })();

  // A bracketed grid of cells; fn(r, c) returns [text, color, bg, alpha].
  function mat(ctx, x, y, R, Cn, cw, ch, fn, o = {}) {
    const Wd = Cn * cw, H = R * ch;
    if (o.table) { ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(x, y + ch); ctx.lineTo(x + Wd, y + ch); ctx.stroke(); ctx.restore(); }
    else { ctx.save(); ctx.strokeStyle = o.bracket || C.GREY_B; ctx.lineWidth = 1.8; ctx.beginPath();
    ctx.moveTo(x + 7, y); ctx.lineTo(x, y); ctx.lineTo(x, y + H); ctx.lineTo(x + 7, y + H);
    ctx.moveTo(x + Wd - 7, y); ctx.lineTo(x + Wd, y); ctx.lineTo(x + Wd, y + H); ctx.lineTo(x + Wd - 7, y + H);
    ctx.stroke(); ctx.restore(); }
    for (let r = 0; r < R; r++) for (let c = 0; c < Cn; c++) {
      const [str, col, bg, a] = fn(r, c);
      if (bg) { ctx.save(); ctx.globalAlpha *= 0.2; ctx.fillStyle = bg; ctx.fillRect(x + c * cw + 3, y + r * ch + 2, cw - 6, ch - 4); ctx.restore(); }
      fade(ctx, a ?? 1, () => tx(ctx, str, x + c * cw + cw / 2, y + r * ch + ch / 2 + 1, { size: o.size ?? 15, color: col || C.WHITE }));
    }
    return { W: Wd, H };
  }

  // ---------------------------------------------------------------- Scene 4: 7.26-7.30
  (function () {
    if (!document.getElementById('s-invertible-quadratic-and-real-spectral-726-730')) return;
    const s = new Scene('#s-invertible-quadratic-and-real-spectral-726-730');
    F.title(s, 'Sections 7.26-7.30: invertible quadratics and the Real Spectral Theorem');
    const Gp = plane({ x: 70, y: 100, w: 370, h: 290, xr: [-0.6, 3.8], yr: [-0.6, 6.2], equal: false, ticks: { x: [1, 2, 3], y: [1, 5] } });
    const Gq = plane({ x: 70, y: 96, w: 370, h: 250, xr: [-0.4, 3.8], yr: [-3.2, 6.2], equal: false, ticks: { x: [1, 2, 3], y: [-2, 2, 4] } });
    const PE = plane({ x: 50, y: 88, w: 400, h: 340, xr: [-3.3, 3.3], yr: [-3.1, 3.1] });
    const Pj = projM(250, 250, 165, [[0.1736, -0.9848, 0], [-0.171, -0.0301, -0.9848]]);
    const pz = x => x * x - 2 * x + 2, mz = x => (x - 1) * (x - 3);
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0: completing the square
      fade(ctx, W(p, 0), () => {
        head(ctx, 'p(x) = x^{2} - 2x + 2 = (x - 1)^{2} + 1 > 0', 250, 74, C.GREY_A);
        Gp.draw(ctx);
        curve(ctx, Gp, pz, -0.6, 3.8, K.p, { width: 2.8 });
        for (const [lam, val] of [[1, 1], [3, 5]]) {
          seg(ctx, Gp.X(lam), Gp.Y(0), Gp.X(lam), Gp.Y(val), K.s, { dash: [4, 4], width: 1.5 });
          dot(ctx, Gp.X(lam), Gp.Y(0), K.e, 6); dot(ctx, Gp.X(lam), Gp.Y(val), K.s, 6);
        }
        tx(ctx, 'p(1) = 1', Gp.X(1) + 10, Gp.Y(1) + 18, { size: 14.5, color: K.s, align: 'left' });
        tx(ctx, 'p(3) = 5', Gp.X(3) - 10, Gp.Y(5) - 2, { size: 14.5, color: K.s, align: 'right' });
        tx(ctx, 'eigenvalues 1, 3 of T', Gp.X(2), Gp.Y(0) + 32, { size: 14.5, color: K.e });
        tx(ctx, 'b = -2, c = 2:  b^{2} = 4 < 8 = 4c', 250, 434, { size: 15, color: K.s });
        sans(ctx, 'minimum value c - b^{2}/4 = 1 > 0', 250, 458, C.GREY_B, { size: 13.5 });
        head(ctx, '7.26: T = T^{*}, b^{2} < 4c ⇒ T^{2} + bT + cI invertible', cx, 82, K.hi);
        rows(ctx, [
          ['⟨(T^{2} + bT + cI)v, v⟩', C.GREY_A],
          ['= ||Tv||^{2} + b⟨Tv, v⟩ + c||v||^{2}', C.GREY_A],
          ['≥ ||Tv||^{2} - |b| ||Tv|| ||v|| + c||v||^{2}', C.GREY_A],
          ['= (||Tv|| - |b| ||v||/2)^{2} + (c - b^{2}/4)||v||^{2}', K.s],
          ['> 0  for v ≠ 0', K.s]], cx, 118, { lh: 30 });
        sans(ctx, '⟨Tv, v⟩ = ⟨v, Tv⟩ uses T = T^{*};  ≥ is Cauchy-Schwarz', cx, 272, C.GREY_B, { size: 13.5 });
        sans(ctx, 'so (T^{2} + bT + cI)v ≠ 0: injective, hence invertible', cx, 300, C.GREY_A);
        tx(ctx, 'T = [[2, 1], [1, 2]]:  p(T) = [[3, 2], [2, 3]]', cx, 352, { size: 15, color: K.T });
        tx(ctx, 'eigenvalues p(1) = 1 and p(3) = 5, never 0', cx, 382, { size: 15, color: K.s });
      });
      // ---- step 1: quadratic factors drop out of the minimal polynomial
      fade(ctx, W(p, 1), () => {
        head(ctx, 'a quadratic factor with b^{2} < 4c never vanishes', 250, 74, C.GREY_A);
        Gq.draw(ctx);
        curve(ctx, Gq, pz, -0.4, 3.8, C.GREY_B, { width: 1.8, dash: [3, 4] });
        curve(ctx, Gq, x => mz(x) * pz(x), -0.4, 3.8, K.p, { width: 2.2, dash: [7, 5] });
        curve(ctx, Gq, mz, -0.4, 3.8, K.p, { width: 3 });
        dot(ctx, Gq.X(1), Gq.Y(0), K.e, 6); dot(ctx, Gq.X(3), Gq.Y(0), K.e, 6);
        const lg = (y, col, dash, w, str) => { seg(ctx, 110, y, 150, y, col, { dash, width: w }); tx(ctx, str, 162, y, { size: 14.5, color: col, align: 'left' }); };
        lg(376, C.GREY_B, [3, 4], 1.8, 'z^{2} - 2z + 2 = (z - 1)^{2} + 1:  no real zero');
        lg(402, K.p, [7, 5], 2.2, '(z - 1)(z - 3)(z^{2} - 2z + 2):  zeros 1, 3');
        lg(428, K.p, [], 3, '(z - 1)(z - 3):  the same zeros, lower degree');
        tx(ctx, 'only the linear factors have real zeros', 250, 456, { size: 14.5, color: K.e });
        head(ctx, '7.27: the minimal polynomial splits', cx, 82, K.hi);
        rows(ctx, [
          ['4.16 over R:  minpoly(T) = (z - λ_{1})..(z - λ_{m})', K.p, 14.5],
          ['· (z^{2} + b_{1}z + c_{1})..(z^{2} + b_{N}z + c_{N}),  b_{k}^{2} < 4c_{k}', K.p, 14],
          ['if N > 0:  0 = minpoly(T) = q(T)(T^{2} + b_{N}T + c_{N}I)', C.GREY_A, 14.5],
          ['multiply by (T^{2} + b_{N}T + c_{N}I)^{-1} (7.26):', C.GREY_A, 14.5],
          ['q(T) = 0 with deg q < deg minpoly(T)', K.bad],
          ['contradiction, so N = 0', K.s]], cx, 118, { lh: 32 });
        tx(ctx, 'minpoly(T) = (z - λ_{1})..(z - λ_{m}),  λ_{k} ∈ R', cx, 330, { size: 15.5, color: K.e });
        sans(ctx, '7.28: every self-adjoint T has an eigenvalue, even over R', cx, 372, C.GREY_B);
      });
      // ---- step 2: upper triangular and equal to its transpose
      fade(ctx, W(p, 2), () => {
        head(ctx, 'upper triangular and equal to its transpose', 250, 74, C.GREY_A);
        const off = (r, c) => r !== c;
        mt(ctx, 'M(T) =', 104, 150, K.T, { align: 'right' });
        mat(ctx, 112, 108, 3, 3, 62, 30, (r, c) => (c < r ? ['0', C.GREY_C] : [`a_{${r + 1},${c + 1}}`, off(r, c) ? K.bad : K.T, off(r, c) ? K.bad : null]));
        mt(ctx, 'M(T)^{t} =', 104, 250, K.f, { align: 'right' });
        mat(ctx, 112, 208, 3, 3, 62, 30, (r, c) => (c > r ? ['0', C.GREY_C] : [`a_{${c + 1},${r + 1}}`, off(r, c) ? K.bad : K.f, off(r, c) ? K.bad : null]));
        sans(ctx, 'equal matrices:', 380, 150, C.GREY_B);
        sans(ctx, 'a_{j,k} = 0 above', 380, 174, K.bad);
        sans(ctx, 'and below', 380, 198, K.bad);
        vec(ctx, 205, 312, 205, 342, K.s, { width: 2.4 });
        mt(ctx, 'M(T) =', 104, 390, K.T, { align: 'right' });
        mat(ctx, 112, 348, 3, 3, 62, 30, (r, c) => (r === c ? [`λ_{${r + 1}}`, K.e] : ['0', C.GREY_C]));
        sans(ctx, 'diagonal', 380, 392, K.s);
        head(ctx, '7.29 (a ⇒ b): F = R, T = T^{*}', cx, 82, K.hi);
        rows(ctx, [
          ['7.27 + 6.37: an ONB e_{1}, .., e_{n} with', C.GREY_A],
          ['M(T) upper triangular', K.T],
          ['7.9 over R:  M(T^{*}) = M(T)^{*} = M(T)^{t}', K.f],
          ['T = T^{*}:  M(T)^{t} = M(T)', K.f],
          ['entry (j, k) = entry (k, j) = 0 for j < k', K.bad],
          ['so M(T) = diag(λ_{1}, .., λ_{n})', K.e],
          ['and Te_{k} = λ_{k}e_{k}: an ONB of eigenvectors', K.s]], cx, 120, { lh: 34 });
      });
      // ---- step 3: the converse, picture for [[2, 1], [1, 2]]
      fade(ctx, W(p, 3), () => {
        head(ctx, 'ONB of eigenvectors e_{1}, e_{2} of [[2, 1], [1, 2]]', 250, 74, C.GREY_A);
        PE.draw(ctx);
        circ(ctx, PE, O2, 1, K.v, { dash: [5, 4], width: 1.8 });
        imgC(ctx, PE, [[2, 1], [1, 2]], K.w, { fill: K.w, fa: 0.08 });
        const a = 1 / R2;
        arr(ctx, PE, O2, [3 * a, 3 * a], K.w, { width: 3 }); arr(ctx, PE, O2, [a, -a], K.w, { width: 3 });
        arr(ctx, PE, O2, [a, a], K.v, { width: 3.4 });
        raP(ctx, PE, O2, [1, 1], [1, -1], 12);
        tx(ctx, 'Te_{1} = 3e_{1}', PE.X(3 * a) + 4, PE.Y(3 * a) - 12, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'e_{1}', PE.X(a) - 10, PE.Y(a) - 6, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'Te_{2} = e_{2}', PE.X(a) + 8, PE.Y(-a) + 16, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'semi-axes 3 and 1 along e_{1} and e_{2}', 250, 448, { size: 15, color: K.e });
        head(ctx, '7.29 (b ⇒ a) and (b ⇔ c)', cx, 82, K.hi);
        mt(ctx, 'M(T, (e_{1}, e_{2})) =', 720, 140, K.T, { align: 'right' });
        matrix(ctx, 730, 116, [['3', '0'], ['0', '1']], { cw: 40, ch: 26, color: (r, c) => (r === c ? K.e : C.GREY_C) });
        rows(ctx, [
          ['a real diagonal matrix equals its transpose:', C.GREY_A, 14.5, 'sans'],
          ['M(T^{*}) = M(T)^{t} = M(T), so T = T^{*}', K.f],
          ['M(T) diagonal in e_{1}, .., e_{n}', K.T],
          ['⇔ Te_{k} = λ_{k}e_{k} for every k', K.s],
          ['⇔ e_{1}, .., e_{n} is an ONB of eigenvectors', K.s]], cx, 204, { lh: 34 });
      });
      // ---- step 4: Example 7.30
      fade(ctx, W(p, 4), () => {
        head(ctx, 'Example 7.30: an orthonormal eigenbasis of R^{3}', 250, 74, C.GREY_A);
        axes3(ctx, Pj, 1.1);
        for (const [d, l] of [[[1.25, 0, 0], 'x'], [[0, 1.15, 0], 'y'], [[0, 0, 1.15], 'z']]) { const q = Pj(...d); sans(ctx, l, q[0] + 8, q[1], C.GREY_C); }
        const e1 = [1 / R2, -1 / R2, 0], e2 = [1, 1, 1].map(c => c / Math.sqrt(3)), e3 = [1, 1, -2].map(c => c / Math.sqrt(6));
        Pj.ra(ctx, [0, 0, 0], e1, e2, 12); Pj.ra(ctx, [0, 0, 0], e2, e3, 12); Pj.ra(ctx, [0, 0, 0], e1, e3, 12);
        v3(ctx, Pj, [0, 0, 0], e1, K.v, { width: 3.2 }); v3(ctx, Pj, [0, 0, 0], e2, K.v, { width: 3.2 }); v3(ctx, Pj, [0, 0, 0], e3, K.v, { width: 3.2 });
        const lab = (e, str, dx, dy) => { const q = Pj(...e); tx(ctx, str, q[0] + dx, q[1] + dy, { size: 15, color: K.e }); };
        lab(e1, 'e_{1}:  λ = 27', 10, -20); lab(e2, 'e_{2}:  λ = 9', -10, -18); lab(e3, 'e_{3}:  λ = -15', -6, 20);
        sans(ctx, 'e_{1} = (1, -1, 0)/√2,  e_{2} = (1, 1, 1)/√3,  e_{3} = (1, 1, -2)/√6', 250, 420, K.v, { size: 13.5 });
        sans(ctx, 'pairwise orthogonal unit vectors', 250, 446, C.GREY_B, { size: 13.5 });
        head(ctx, 'A = A^{t}, so 7.29 applies', cx, 82, K.hi);
        mt(ctx, 'A =', 630, 148, K.T, { align: 'right' });
        matrix(ctx, 640, 108, [['14', '-13', '8'], ['-13', '14', '8'], ['8', '8', '-7']], { cw: 46, ch: 26, color: () => K.T });
        rows(ctx, [
          ['A(1, -1, 0) = (27, -27, 0) = 27(1, -1, 0)', K.s],
          ['A(1, 1, 1) = (9, 9, 9) = 9(1, 1, 1)', K.s],
          ['A(1, 1, -2) = (-15, -15, 30) = -15(1, 1, -2)', K.s]], cx, 226, { lh: 32 });
        mt(ctx, 'M(A, (e_{1}, e_{2}, e_{3})) = diag(27, 9, -15)', cx, 346, K.e, { size: 15.5 });
        sans(ctx, 'real eigenvalues, orthogonal eigenvectors', cx, 384, C.GREY_B);
      });
    }, { st: 0 });
    const n = F.note(s, 'For v ≠ 0, ⟨(T^{2}+bT+cI)v, v⟩ ≥ (‖Tv‖ − |b| ‖v‖/2)^{2} + (c − b^{2}/4)‖v‖^{2} > 0, by Cauchy-Schwarz.');
    s.step('7.26 Why b<sup>2</sup> &lt; 4c makes T<sup>2</sup> + bT + cI invertible for self-adjoint T (without determinants): completing the square shows it is injective.', t => {
      F.say(t, n, 'For v ≠ 0, ⟨(T^{2}+bT+cI)v, v⟩ ≥ (‖Tv‖ − |b| ‖v‖/2)^{2} + (c − b^{2}/4)‖v‖^{2} > 0, by Cauchy-Schwarz.');
    });
    s.step('7.27-7.28 Factor minpoly(T) over R (4.16) into (z − λ<sub>1</sub>)…(z − λ<sub>m</sub>)(z<sup>2</sup> + b<sub>1</sub> z + c<sub>1</sub>)…(z<sup>2</sup> + b<sub>N</sub> z + c<sub>N</sub>) with each b<sub>k</sub><sup>2</sup> &lt; 4c<sub>k</sub>.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'If N > 0, multiplying p(T) = 0 by (T^{2} + b_{N} T + c_{N} I)^{−1} (7.26) drops a factor, contradicting minimality; so N = 0.');
    });
    s.step('7.29 Proof of Real Spectral Theorem (a ⇒ b): for F = R and T = T<sup>∗</sup>, 7.27 + Theorem 6.37 give an ONB e<sub>1</sub>, …, e<sub>n</sub> in which M(T) is upper triangular.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'By 7.9, M(T)^{t} = M(T^{∗}) = M(T); an upper-triangular matrix equal to its transpose is diagonal.');
    });
    s.step('7.29 Converse (b ⇒ a & b ⇔ c): a real diagonal matrix equals its transpose, so M(T<sup>∗</sup>) = M(T)<sup>t</sup> = M(T) and T = T<sup>∗</sup>.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'And M(T) is diagonal in an ONB e_{1}, …, e_{n} iff e_{1}, …, e_{n} is an ONB of eigenvectors of T.');
    });
    s.step('7.30 Worked 3x3 example: A = [[14,−13,8],[−13,14,8],[8,8,−7]] equals A<sup>t</sup>, so R<sup>3</sup> has an ONB of eigenvectors of A.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'e_{1} = (1,−1,0)/√(2) (λ=27), e_{2} = (1,1,1)/√(3) (λ=9), e_{3} = (1,1,−2)/√(6) (λ=−15).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7.31-7.33
  (function () {
    if (!document.getElementById('s-complex-spectral-schur-peeling-731-733')) return;
    const s = new Scene('#s-complex-spectral-schur-peeling-731-733');
    F.title(s, 'Sections 7.31-7.33: the Complex Spectral Theorem by peeling rows of a Schur matrix');
    const PD = plane({ x: 50, y: 100, w: 400, h: 300, xr: [-2.2, 3.0], yr: [-1.6, 1.6] });
    const PX = plane({ x: 50, y: 88, w: 400, h: 350, xr: [-4.2, 4.2], yr: [-4.1, 4.1] });
    const sq = [3, 1.6, 2.2, 1.2];   // schematic |a_{1,k}|^2 bar lengths (no values shown)
    const sq2 = [2.6, 1.4, 1.8];
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      const z1 = p.z1, z2 = p.z2;
      // ---- steps 0-2: the Schur matrix and its adjoint
      fade(ctx, 1 - G(p, 3), () => {
        const row = p.st < 1.5 ? 0 : 1;
        head(ctx, p.st < 0.5 ? 'Schur (6.38): upper triangular in an ONB' : `peeling row ${row + 1} of M(T)`, 250, 74, C.GREY_A);
        const cell = (r, c) => {
          if (c < r) return ['0', C.GREY_C];
          if (r === c) return [`a_{${r + 1},${r + 1}}`, K.e];
          const gone = r === 0 ? z1 : (r === 1 ? z2 : 0);
          const hiRow = (p.st > 0.5 && r === row) ? K.hi : null;
          return [gone > 0.5 ? '0' : `a_{${r + 1},${c + 1}}`, gone > 0.5 ? K.s : K.T, p.st < 0.5 && c === 0 ? K.v : hiRow];
        };
        mt(ctx, 'M(T) =', 98, 166, K.T, { align: 'right' });
        mat(ctx, 106, 104, 4, 4, 78, 32, (r, c) => {
          const v = cell(r, c);
          return [v[0], v[1], p.st < 0.5 ? (c === 0 ? K.v : null) : v[2]];
        });
        mt(ctx, 'M(T^{*}) =', 98, 330, K.f, { align: 'right' });
        mat(ctx, 106, 268, 4, 4, 78, 32, (r, c) => {
          if (c > r) return ['0', C.GREY_C];
          if (r === c) return [`ā_{${r + 1},${r + 1}}`, K.e, p.st < 0.5 && c === 0 ? K.f : null];
          const gone = c === 0 ? z1 : (c === 1 ? z2 : 0);
          const hiCol = p.st < 0.5 ? (c === 0 ? K.f : null) : (c === row ? K.hi : null);
          return [gone > 0.5 ? '0' : `ā_{${c + 1},${r + 1}}`, gone > 0.5 ? K.s : K.f, hiCol];
        });
        sans(ctx, 'ā means conj(a); M(T^{*}) = M(T)^{*} (7.9)', 250, 430, C.GREY_B, { size: 13.5 });
      });
      fade(ctx, W(p, 0), () => {
        head(ctx, '7.31-7.32: F = C, T normal', cx, 82, K.hi);
        rows(ctx, [
          ['column 1 of M(T) has only a_{1,1}:', C.GREY_B, 14, 'sans'],
          ['Te_{1} = a_{1,1}e_{1}', K.v],
          ['column 1 of M(T^{*}) = M(T)^{*} is row 1 conjugated:', C.GREY_B, 14, 'sans'],
          ['T^{*}e_{1} = ā_{1,1}e_{1} + ā_{1,2}e_{2} + .. + ā_{1,n}e_{n}', K.f]], cx, 124, { lh: 32 });
        sans(ctx, 'normality (7.20) says these have equal norms', cx, 290, C.GREY_A);
        tx(ctx, '||Te_{1}|| = ||T^{*}e_{1}||', cx, 322, { size: 16, color: K.s });
      });
      // bars of squared norms
      const bars = (k, vals, z, y0) => {
        const x0 = 600, sc = 34;
        tx(ctx, `||Te_{${k}}||^{2}`, x0 - 10, y0, { size: 15, color: K.v, align: 'right' });
        bar(ctx, x0, y0, vals[0], sc, K.e);
        tx(ctx, `||T^{*}e_{${k}}||^{2}`, x0 - 10, y0 + 40, { size: 15, color: K.f, align: 'right' });
        let xx = x0;
        vals.forEach((v, i) => {
          const len = i === 0 ? v : v * (1 - z);
          bar(ctx, xx, y0 + 40, len, sc, i === 0 ? K.e : K.bad, { alpha: i === 0 ? 0.75 : 0.6 });
          if (i > 0 && len > 0.4) tx(ctx, `|a_{${k},${k + i}}|^{2}`, xx + len * sc / 2, y0 + 64, { size: 13, color: K.bad });
          xx += len * sc;
        });
        tx(ctx, `|a_{${k},${k}}|^{2}`, x0 + vals[0] * sc / 2, y0 - 22, { size: 13, color: K.e });
      };
      fade(ctx, W(p, 1), () => {
        head(ctx, '7.31: compare norms on e_{1}', cx, 82, K.hi);
        bars(1, sq, z1, 150);
        rows(ctx, [
          ['||Te_{1}||^{2} = |a_{1,1}|^{2}', K.v],
          ['||T^{*}e_{1}||^{2} = |a_{1,1}|^{2} + |a_{1,2}|^{2} + .. + |a_{1,n}|^{2}', K.f, 14.5],
          ['equal norms force |a_{1,2}|^{2} + .. + |a_{1,n}|^{2} = 0', K.s, 14.5],
          ['a_{1,2} = .. = a_{1,n} = 0', K.s]], cx, 290, { lh: 30 });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, '7.31: now column 2 of M(T) is a_{2,2} alone', cx, 82, K.hi);
        bars(2, sq2, z2, 150);
        rows(ctx, [
          ['||Te_{2}||^{2} = |a_{2,2}|^{2}  (a_{1,2} = 0)', K.v],
          ['||T^{*}e_{2}||^{2} = |a_{2,2}|^{2} + .. + |a_{2,n}|^{2}', K.f],
          ['so a_{2,3} = .. = a_{2,n} = 0', K.s],
          ['rows 3, .., n peel the same way: M(T) diagonal', K.s, 14.5]], cx, 290, { lh: 30 });
      });
      // ---- step 3: diagonal matrices commute
      fade(ctx, W(p, 3), () => {
        head(ctx, 'λ_{k}, conj(λ_{k}) and λ_{k}conj(λ_{k}) = |λ_{k}|^{2}', 250, 74, C.GREY_A);
        PD.draw(ctx); reim(ctx, PD);
        const lams = [[1, 1], [-1.5, 0.5], [0.5, -1]];
        lams.forEach(([a, b], i) => {
          seg(ctx, PD.X(a), PD.Y(b), PD.X(a), PD.Y(-b), K.fa, { dash: [3, 4], width: 1.2 });
          dot(ctx, PD.X(a), PD.Y(b), K.e, 6); dot(ctx, PD.X(a), PD.Y(-b), K.f, 6, { hollow: true });
          tx(ctx, `λ_{${i + 1}}`, PD.X(a) + 10, PD.Y(b) - 10, { size: 14.5, color: K.e, align: 'left' });
          dot(ctx, PD.X(a * a + b * b), PD.Y(0), K.s, 5);
        });
        tx(ctx, '|λ|^{2}: 2, 2.5, 1.25', PD.X(1.9), PD.Y(0) + 22, { size: 14, color: K.s });
        tx(ctx, 'λ = 1 + i, -1.5 + 0.5i, 0.5 - i', 250, 430, { size: 15, color: K.e });
        sans(ctx, 'hollow dots: conj(λ_{k}), the eigenvalues of T^{*}', 250, 456, K.f, { size: 13.5 });
        head(ctx, '7.31 (b ⇒ a)', cx, 82, K.hi);
        rows(ctx, [['M(T) = diag(λ_{1}, .., λ_{n}) in an ONB', K.e],
          ['M(T^{*}) = M(T)^{*} = diag(conj(λ_{1}), .., conj(λ_{n}))', K.f, 14.5]], cx, 118, { lh: 30 });
        mat(ctx, 520, 196, 3, 3, 52, 30, (r, c) => (r === c ? [['λ_{1}', 'λ_{2}', 'λ_{3}'][r], K.e] : ['0', C.GREY_C]));
        mat(ctx, 686, 196, 3, 3, 52, 30, (r, c) => (r === c ? [`conj(λ_{${r + 1}})`, K.f] : ['0', C.GREY_C]), { size: 12.5 });
        tx(ctx, '= diag(|λ_{1}|^{2}, |λ_{2}|^{2}, |λ_{3}|^{2}), in either order', cx, 324, { size: 15, color: K.s });
        tx(ctx, 'TT^{*} = T^{*}T, so T is normal', cx, 362, { size: 15.5, color: K.T });
        sans(ctx, 'products of diagonal matrices multiply entrywise', cx, 398, C.GREY_B);
      });
      // ---- step 4: Example 7.33
      fade(ctx, W(p, 4), () => {
        head(ctx, 'T = [[2, -3], [3, 2]]: eigenvalues 2 ± 3i', 250, 74, C.GREY_A);
        PX.draw(ctx); reim(ctx, PX);
        circ(ctx, PX, O2, Math.sqrt(13), K.s, { dash: [5, 4], width: 1.4 });
        seg(ctx, PX.X(0), PX.Y(0), PX.X(2), PX.Y(3), K.e, { width: 1.6, dash: [4, 4] });
        seg(ctx, PX.X(0), PX.Y(0), PX.X(2), PX.Y(-3), K.e, { width: 1.6, dash: [4, 4] });
        dot(ctx, PX.X(2), PX.Y(3), K.e, 7); dot(ctx, PX.X(2), PX.Y(-3), K.e, 7);
        tx(ctx, '2 + 3i', PX.X(2) + 12, PX.Y(3) - 8, { size: 15, color: K.e, align: 'left' });
        tx(ctx, '2 - 3i', PX.X(2) + 12, PX.Y(-3) + 10, { size: 15, color: K.e, align: 'left' });
        ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.arc(PX.X(0), PX.Y(0), 36, -Math.atan2(3, 2), 0); ctx.stroke(); ctx.restore();
        tx(ctx, '56.31°', PX.X(0) + 42, PX.Y(0) - 22, { size: 14, color: K.hi, align: 'left' });
        tx(ctx, '|λ| = √13', PX.X(-2.6), PX.Y(3.2), { size: 14.5, color: K.s });
        tx(ctx, 'no real eigenvalue: no ONB of R^{2} diagonalizes T', 250, 452, { size: 14.5, color: K.bad });
        head(ctx, '7.33: an ONB of C^{2} that diagonalizes T', cx, 82, K.hi);
        rows(ctx, [
          ['e_{1} = (i, 1)/√2,  e_{2} = (-i, 1)/√2', K.v],
          ['⟨e_{1}, e_{2}⟩ = (i · conj(-i) + 1 · 1)/2 = (-1 + 1)/2 = 0', K.v, 14],
          ['T(i, 1) = (2i - 3, 3i + 2) = (2 + 3i)(i, 1)', K.w, 14.5],
          ['T(-i, 1) = (-2i - 3, -3i + 2) = (2 - 3i)(-i, 1)', K.w, 14.5]], cx, 120, { lh: 32 });
        mt(ctx, 'M(T, (e_{1}, e_{2})) =', 700, 290, K.T, { align: 'right' });
        matrix(ctx, 708, 266, [['2 + 3i', '0'], ['0', '2 - 3i']], { cw: 66, ch: 26, color: (r, c) => (r === c ? K.e : C.GREY_C) });
        sans(ctx, 'T is normal (TT^{*} = 13I) but not self-adjoint:', cx, 362, C.GREY_A);
        sans(ctx, 'diagonalizable by an ONB over C, not over R', cx, 386, C.GREY_A);
      });
    }, { st: 0, z1: 0, z2: 0 });
    const n = F.note(s, 'Column 1 of M(T) has only a_{1,1}, whereas column 1 of M(T^{∗}) = M(T)^{∗} is (conj(a_{1,1}), conj(a_{1,2}), …, conj(a_{1,n})).');
    s.step('7.31-7.32 Assume F = C and T is normal; apply Schur\'s Theorem (6.38) to get an ONB e<sub>1</sub>, …, e<sub>n</sub> in which M(T) = (a<sub>j,k</sub>) is upper triangular.', t => {
      F.say(t, n, 'Column 1 of M(T) has only a_{1,1}, whereas column 1 of M(T^{∗}) = M(T)^{∗} is (conj(a_{1,1}), conj(a_{1,2}), …, conj(a_{1,n})).');
    });
    s.step('7.31 Compare norms on e<sub>1</sub> via 7.20: ‖Te<sub>1</sub>‖<sup>2</sup> = |a<sub>1,1</sub>|<sup>2</sup>, while ‖T<sup>∗</sup> e<sub>1</sub>‖<sup>2</sup> = |a<sub>1,1</sub>|<sup>2</sup> + |a<sub>1,2</sub>|<sup>2</sup> + ⋯ + |a<sub>1,n</sub>|<sup>2</sup>.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      t.to(L, { z1: 1 }, { dur: 1.6, delay: 0.6 });
      F.say(t, n, 'Normality ‖Te_{1}‖ = ‖T^{∗} e_{1}‖ forces |a_{1,2}|^{2} + ⋯ + |a_{1,n}|^{2} = 0, so a_{1,2} = ⋯ = a_{1,n} = 0.');
    });
    s.step('7.31 Now column 2 of M(T) has only a<sub>2,2</sub> (since a<sub>1,2</sub> = 0), so ‖Te<sub>2</sub>‖<sup>2</sup> = |a<sub>2,2</sub>|<sup>2</sup>, while ‖T<sup>∗</sup> e<sub>2</sub>‖<sup>2</sup> = |a<sub>2,2</sub>|<sup>2</sup> + ⋯ + |a<sub>2,n</sub>|<sup>2</sup>.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      t.to(L, { z2: 1 }, { dur: 1.6, delay: 0.6 });
      F.say(t, n, 'Forces a_{2,3} = ⋯ = a_{2,n} = 0; peeling rows 1, …, n in turn makes M(T) diagonal.');
    });
    s.step('7.31 Converse (b ⇒ a): if M(T) = diag(λ<sub>1</sub>, …, λ<sub>n</sub>) in an ONB, then M(T<sup>∗</sup>) = diag(conj(λ<sub>1</sub>), …, conj(λ<sub>n</sub>)).', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Diagonal matrices always commute, so TT^{∗} = T^{∗} T (T is normal).');
    });
    s.step('7.33 Example [[2, −3], [3, 2]] on C<sup>2</sup> (not diagonalizable over R, normal over both R and C) has eigenvalues 2 + 3i and 2 − 3i.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'ONB e_{1} = (i, 1)/√(2), e_{2} = (−i, 1)/√(2) diagonalizes M(T) to diag(2 + 3i, 2 − 3i).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 6: 7B synthesis
  (function () {
    if (!document.getElementById('s-spectral-dictionary-and-fuglede-7b')) return;
    const s = new Scene('#s-spectral-dictionary-and-fuglede-7b');
    F.title(s, 'Section 7B exercises: eigenvalue dictionary, T^{*} = p(T), Fuglede, simultaneous spectra');
    const PZ = plane({ x: 50, y: 92, w: 400, h: 320, xr: [-2.4, 2.4], yr: [-1.9, 1.9] });
    const PL = plane({ x: 50, y: 88, w: 400, h: 340, xr: [-0.8, 4.8], yr: [-3.8, 3.8] });
    const PF = plane({ x: 50, y: 92, w: 400, h: 330, xr: [-0.8, 6.0], yr: [-3.8, 2.2] });
    const Pj = projM(250, 262, 150, [[0.1736, -0.9848, 0], [-0.171, -0.0301, -0.9848]]);
    const NL = plane({ x: 540, y: 330, w: 340, h: 60, xr: [1.5, 5.5], yr: [-0.5, 0.5], equal: false, grid: false, ticks: { x: [2, 3, 4, 5] } });
    const PS = plane({ x: 50, y: 88, w: 400, h: 340, xr: [-3.3, 3.3], yr: [-3.1, 3.1] });
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0: dictionary
      fade(ctx, W(p, 0), () => {
        head(ctx, 'where the eigenvalues of normal T sit in C', 250, 74, C.GREY_A);
        PZ.draw(ctx); reim(ctx, PZ);
        seg(ctx, PZ.x, PZ.Y(0), PZ.x + PZ.w, PZ.Y(0), K.T, { width: 4 });
        seg(ctx, PZ.X(0), PZ.y, PZ.X(0), PZ.y + PZ.h, K.U, { width: 4 });
        for (const x of [-1.6, 0.55, 1.9]) dot(ctx, PZ.X(x), PZ.Y(0), K.T, 6);
        for (const y of [1.2, -0.8]) dot(ctx, PZ.X(0), PZ.Y(y), K.U, 6);
        dot(ctx, PZ.X(0), PZ.Y(0), K.hi, 8, { hollow: true }); dot(ctx, PZ.X(1), PZ.Y(0), K.hi, 8, { hollow: true });
        for (const [a, b] of [[1.3, 1.1], [-1.2, -1.2], [-1.7, 0.9]]) dot(ctx, PZ.X(a), PZ.Y(b), K.e, 6);
        tx(ctx, 'self-adjoint: on R', PZ.X(-2.3), PZ.Y(0) + 22, { size: 14.5, color: K.T, align: 'left' });
        tx(ctx, 'skew: on iR', PZ.X(0) + 12, PZ.Y(1.4), { size: 14.5, color: K.U, align: 'left' });
        tx(ctx, 'projection: {0, 1}', PZ.X(0.95), PZ.Y(0.4), { size: 14.5, color: K.hi, align: 'left' });
        tx(ctx, 'normal: anywhere in C', PZ.X(1.3), PZ.Y(1.1) + 20, { size: 14.5, color: K.e });
        tx(ctx, 'T^{*}e_{k} = conj(λ_{k})e_{k} turns each property into one about λ_{k}', 250, 446, { size: 14, color: C.GREY_B });
        head(ctx, 'Ex 7B.1-7B.4: complex normal T', cx, 82, K.hi);
        rows(ctx, [
          ['ONB e_{1}, .., e_{n},  Te_{k} = λ_{k}e_{k}', K.v],
          ['T^{*}e_{k} = conj(λ_{k})e_{k}', K.f]], cx, 118, { lh: 30 });
        rows(ctx, [
          ['T = T^{*} ⇔ λ_{k} = conj(λ_{k}) ⇔ λ_{k} ∈ R', K.T],
          ['T^{*} = -T ⇔ conj(λ_{k}) = -λ_{k} ⇔ λ_{k} ∈ iR', K.U],
          ['T = P_{U} ⇔ λ_{k}^{2} = λ_{k} = conj(λ_{k})', K.hi],
          ['⇔ λ_{k} ∈ {0, 1}', K.hi]], cx, 204, { lh: 34 });
        sans(ctx, 'each test runs on n numbers instead of operators', cx, 372, C.GREY_B);
      });
      // ---- step 1: T^* = p(T)
      fade(ctx, W(p, 1), () => {
        head(ctx, 'p(z) = 4 - z sends each λ_{k} to conj(λ_{k})', 250, 74, C.GREY_A);
        PL.draw(ctx); reim(ctx, PL);
        dot(ctx, PL.X(2), PL.Y(3), K.e, 7); dot(ctx, PL.X(2), PL.Y(-3), K.e, 7);
        dot(ctx, PL.X(2), PL.Y(0), K.hi, 5);
        vec(ctx, PL.X(2) - 6, PL.Y(3) + 12, PL.X(2) - 6, PL.Y(-3) - 12, K.p, { width: 2.2, dash: [6, 4] });
        vec(ctx, PL.X(2) + 6, PL.Y(-3) - 12, PL.X(2) + 6, PL.Y(3) + 12, K.p, { width: 2.2, dash: [6, 4] });
        tx(ctx, 'λ_{1} = 2 + 3i', PL.X(2) + 14, PL.Y(3) - 4, { size: 15, color: K.e, align: 'left' });
        tx(ctx, 'λ_{2} = 2 - 3i', PL.X(2) + 14, PL.Y(-3) + 6, { size: 15, color: K.e, align: 'left' });
        tx(ctx, 'centre 2', PL.X(2) + 12, PL.Y(0) + 18, { size: 14, color: K.hi, align: 'left' });
        tx(ctx, 'p', PL.X(2) - 20, PL.Y(1.5), { size: 16, color: K.p });
        tx(ctx, 'p(λ_{1}) = 4 - (2 + 3i) = 2 - 3i = conj(λ_{1})', 250, 452, { size: 14.5, color: K.p });
        head(ctx, 'Ex 7B.9: normal ⇔ T^{*} = p(T)', cx, 82, K.hi);
        rows(ctx, [
          ['Lagrange: p(z) = conj(λ_{1})(z - λ_{2})/(λ_{1} - λ_{2})', K.p, 14.5],
          ['+ conj(λ_{2})(z - λ_{1})/(λ_{2} - λ_{1})', K.p, 14.5],
          ['for λ = 2 ± 3i this is p(z) = 4 - z', K.p]], cx, 118, { lh: 30 });
        mt(ctx, 'p(T) = 4I - T =', 690, 252, K.p, { align: 'right' });
        matrix(ctx, 700, 228, [['2', '3'], ['-3', '2']], { cw: 40, ch: 26, color: () => K.f });
        mt(ctx, '= T^{*}', 800, 252, K.f, { align: 'left' });
        sans(ctx, 'p(T)e_{k} = p(λ_{k})e_{k} = conj(λ_{k})e_{k} = T^{*}e_{k}', cx, 326, C.GREY_A);
        sans(ctx, 'conversely, any p(T) commutes with T, so T^{*} = p(T) makes T normal', cx, 356, C.GREY_B, { size: 13 });
      });
      // ---- step 2: Fuglede
      fade(ctx, W(p, 2), () => {
        head(ctx, 'S = [[1, -1], [1, 1]] commutes with T and with T^{*}', 250, 74, C.GREY_A);
        PF.draw(ctx);
        const v = [1, 0], a1 = [2, -3], b1 = [1, 1], e = [5, -1];
        arr(ctx, PF, O2, v, K.v, { width: 3.2 });
        bow(ctx, PF.X(v[0]), PF.Y(v[1]), PF.X(a1[0]), PF.Y(a1[1]), K.f, { bend: -14 });
        bow(ctx, PF.X(a1[0]), PF.Y(a1[1]), PF.X(e[0]), PF.Y(e[1]), K.T, { bend: -14 });
        bow(ctx, PF.X(v[0]), PF.Y(v[1]), PF.X(b1[0]), PF.Y(b1[1]), K.T, { bend: 14 });
        bow(ctx, PF.X(b1[0]), PF.Y(b1[1]), PF.X(e[0]), PF.Y(e[1]), K.f, { bend: 14 });
        [v, a1, b1].forEach(q => dot(ctx, PF.X(q[0]), PF.Y(q[1]), C.GREY_A, 5));
        dot(ctx, PF.X(e[0]), PF.Y(e[1]), K.hi, 7);
        tx(ctx, 'v = (1, 0)', PF.X(0.5), PF.Y(0) + 18, { size: 14.5, color: K.v });
        tx(ctx, 'T^{*}v = (2, -3)', PF.X(2) - 8, PF.Y(-3) + 18, { size: 14.5, color: K.f, align: 'right' });
        tx(ctx, 'Sv = (1, 1)', PF.X(1), PF.Y(1) - 16, { size: 14.5, color: K.T });
        tx(ctx, 'ST^{*}v = T^{*}Sv = (5, -1)', PF.X(5.2), PF.Y(-1) + 26, { size: 14.5, color: K.hi, align: 'right' });
        tx(ctx, 'two routes, one endpoint', 250, 446, { size: 15, color: K.s });
        head(ctx, 'Ex 7B.12: Fuglede from 7B.9', cx, 82, K.hi);
        rows(ctx, [
          ['T normal on complex V, ST = TS', C.GREY_A],
          ['S commutes with every p(T)', C.GREY_A],
          ['T^{*} = p(T)  ⇒  ST^{*} = T^{*}S', K.s]], cx, 118, { lh: 30 });
        sans(ctx, 'here T = [[2, -3], [3, 2]], T^{*} = 4I - T:', cx, 228, C.GREY_B);
        tx(ctx, 'ST^{*} = 4S - ST = 4S - TS = T^{*}S', cx, 258, { size: 15, color: K.T });
        mt(ctx, 'ST^{*} = T^{*}S =', 720, 314, K.s, { align: 'right' });
        matrix(ctx, 730, 290, [['5', '1'], ['-1', '5']], { cw: 40, ch: 26, color: () => K.s });
        sans(ctx, 'ST = TS = [[-1, -5], [5, -1]]', cx, 384, C.GREY_B);
      });
      // ---- step 3: orthogonal eigenspaces, backward error
      fade(ctx, W(p, 3), () => {
        head(ctx, 'T = [[3, 1, 1], [1, 3, 1], [1, 1, 3]] on R^{3}', 250, 74, C.GREY_A);
        // plane x + y + z = 0 spanned by f1 = (1, -1, 0)/√2 and f2 = (1, 1, -2)/√6
        const f1 = [1 / R2, -1 / R2, 0], f2 = [1, 1, -2].map(c => c / Math.sqrt(6)), nrm = [1, 1, 1].map(c => c / Math.sqrt(3));
        const pt = (a, b) => [0, 1, 2].map(i => a * f1[i] + b * f2[i]);
        poly(ctx, [pt(-1.1, -0.95), pt(1.1, -0.95), pt(1.1, 0.95), pt(-1.1, 0.95)].map(q => Pj(...q)), K.U, 0.16, { stroke: true, width: 1.2 });
        s3(ctx, Pj, nrm.map(c => -c * 1.0), nrm.map(c => c * 1.45), C.PURPLE, { width: 3.2 });
        Pj.ra(ctx, [0, 0, 0], nrm, f1, 13);
        v3(ctx, Pj, [0, 0, 0], nrm, K.v, { width: 3 });
        v3(ctx, Pj, [0, 0, 0], f1, K.v, { width: 2.6 }); v3(ctx, Pj, [0, 0, 0], f2, K.v, { width: 2.6 });
        const q1 = Pj(...nrm.map(c => c * 1.45)), q2 = Pj(...pt(1.1, -0.95));
        tx(ctx, 'E(5, T) = span(1, 1, 1)', q1[0] + 10, q1[1] - 6, { size: 14.5, color: C.PURPLE, align: 'left' });
        tx(ctx, 'E(2, T): x + y + z = 0', 300, 404, { size: 14.5, color: K.U, align: 'left' });
        tx(ctx, 'R^{3} = E(2, T) ⊕ E(5, T),  E(2, T) ⊥ E(5, T)', 250, 446, { size: 14.5, color: K.s });
        head(ctx, 'Ex 7B.14-7B.15 and 7B.23', cx, 82, K.hi);
        rows(ctx, [
          ['V = E(λ_{1}, T) ⊕ .. ⊕ E(λ_{m}, T)', K.U],
          ['distinct eigenspaces are orthogonal (7.22)', C.GREY_A, 14.5, 'sans'],
          ['here: eigenvalues 2, 2, 5', K.e]], cx, 118, { lh: 30 });
        sans(ctx, 'backward error: v = (1, 1, 1)/√3, λ = 4.9', cx, 236, C.GREY_A);
        tx(ctx, '||Tv - 4.9v|| = ||5v - 4.9v|| = 0.1 < ε = 0.15', cx, 266, { size: 15, color: K.s });
        sans(ctx, 'so T has an eigenvalue within 0.15 of 4.9', cx, 296, C.GREY_A);
        NL.draw(ctx);
        seg(ctx, NL.X(4.75), NL.Y(0), NL.X(5.05), NL.Y(0), K.s, { width: 7 });
        dot(ctx, NL.X(2), NL.Y(0), K.e, 6); dot(ctx, NL.X(5), NL.Y(0), K.e, 6);
        dot(ctx, NL.X(4.9), NL.Y(0), K.hi, 4);
        tx(ctx, '4.9 ± 0.15', NL.X(4.9), NL.Y(0) - 18, { size: 13.5, color: K.s });
      });
      // ---- step 4: simultaneous diagonalization
      fade(ctx, W(p, 4), () => {
        head(ctx, 'S and T share the orthonormal eigenbasis e_{1}, e_{2}', 250, 74, C.GREY_A);
        PS.draw(ctx);
        line(ctx, PS, O2, [1, 1], K.U, { width: 1.2, dash: [4, 5] }); line(ctx, PS, O2, [1, -1], K.U, { width: 1.2, dash: [4, 5] });
        circ(ctx, PS, O2, 1, K.v, { dash: [5, 4], width: 1.6 });
        imgC(ctx, PS, [[2, 1], [1, 2]], K.T, { width: 2.4 });
        imgC(ctx, PS, [[2, -1], [-1, 2]], K.w, { width: 2.4, dash: [7, 4] });
        const a = 1 / R2;
        arr(ctx, PS, O2, [a, a], K.v, { width: 3.2 }); arr(ctx, PS, O2, [a, -a], K.v, { width: 3.2 });
        raP(ctx, PS, O2, [1, 1], [1, -1], 12);
        tx(ctx, 'e_{1}', PS.X(a) - 8, PS.Y(a) - 8, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'e_{2}', PS.X(a) - 8, PS.Y(-a) + 14, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'S(circle)', PS.X(2.3), PS.Y(2.6), { size: 14.5, color: K.T });
        tx(ctx, 'T(circle)', PS.X(2.3), PS.Y(-2.6), { size: 14.5, color: K.w });
        tx(ctx, 'both ellipses have their axes on e_{1} and e_{2}', 250, 448, { size: 14.5, color: K.s });
        head(ctx, 'Ex 7B.16-7B.17: simultaneous spectral', cx, 82, K.hi);
        rows(ctx, [
          ['S = [[2, 1], [1, 2]],  T = [[2, -1], [-1, 2]]', K.T],
          ['ST = TS = 3I, both self-adjoint', K.s],
          ['M(S, (e_{1}, e_{2})) = diag(3, 1)', K.T],
          ['M(T, (e_{1}, e_{2})) = diag(1, 3)', K.w]], cx, 118, { lh: 32 });
        sans(ctx, 'a family is diagonal in one ONB iff its members commute', cx, 286, C.GREY_A);
        sans(ctx, 'and are normal (F = C) or self-adjoint (F = R)', cx, 310, C.GREY_A);
        sans(ctx, 'contrast: diag(2, 1) does not commute with S,', cx, 360, C.GREY_B);
        sans(ctx, 'and its axes e_{1} = (1, 0), (0, 1) differ', cx, 384, C.GREY_B);
      });
    }, { st: 0 });
    const n = F.note(s, 'Self-adjoint (T^{∗}=T) ⇔ λ_{k} ∈ R; skew (T^{∗}=−T) ⇔ λ_{k} in iR; orthogonal projection ⇔ λ_{k} ∈ {0, 1}.');
    s.step('Ex 7B.1-7B.4 In an ONB of eigenvectors e<sub>1</sub>, …, e<sub>n</sub> of complex normal T, properties of T reduce to properties of its eigenvalues λ<sub>1</sub>, …, λ<sub>n</sub>.', t => {
      F.say(t, n, 'Self-adjoint (T^{∗}=T) ⇔ λ_{k} ∈ R; skew (T^{∗}=−T) ⇔ λ_{k} in iR; orthogonal projection ⇔ λ_{k} ∈ {0, 1}.');
    });
    s.step('Ex 7B.9 Over F = C, T is normal iff T<sup>∗</sup> = p(T) for some polynomial p ∈ P(C):', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Choose a Lagrange interpolating polynomial p with p(λ_{k}) = conj(λ_{k}) on the distinct eigenvalues; then p(T) = T^{∗}.');
    });
    s.step('Ex 7B.12 Fuglede\'s Theorem in two lines from 7B.9: suppose T is normal on complex V and S ∈ L(V) commutes with T.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Since S commutes with T, S commutes with every polynomial p(T), including T^{∗} = p(T), so ST^{∗} = T^{∗} S.');
    });
    s.step('Ex 7B.14-7B.15 Geometric restatement of 7.29 & 7.31: V = E(λ<sub>1</sub>, T) ⊕ ⋯ ⊕ E(λ<sub>m</sub>, T), with distinct eigenspaces orthogonal.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'And backward-error stability (Ex 7B.23): for self-adjoint T and ‖v‖=1, ‖Tv − λ v‖ < ε ⇒ T has an eigenvalue within ε of λ.');
    });
    s.step('Ex 7B.16-7B.17 Simultaneous Spectral Theorem: a family E ≤ L(V) is diagonalizable with respect to one ONB of V', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'iff every pair S, T ∈ E commutes and consists of normal operators (when F = C) or self-adjoint operators (when F = R).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 7: 7.34-7.38
  (function () {
    if (!document.getElementById('s-positive-operators-six-equivalences-734-738')) return;
    const s = new Scene('#s-positive-operators-six-equivalences-734-738');
    F.title(s, 'Sections 7.34-7.38: positive operators and six equivalent conditions');
    const PT = plane({ x: 50, y: 88, w: 400, h: 340, xr: [-3.0, 3.0], yr: [-2.6, 2.6] });
    const NLp = plane({ x: 540, y: 300, w: 340, h: 60, xr: [-0.6, 3.2], yr: [-0.5, 0.5], equal: false, grid: false, ticks: { x: [0, 1, 2, 3] } });
    const l1 = (3 + R5) / 2, l2 = (3 - R5) / 2, u1 = [0.8507, -0.5257], u2 = [0.5257, 0.8507];
    const Tm = [[2, -1], [-1, 1]], Rm = [[3 / R5, -1 / R5], [-1 / R5, 2 / R5]], Fm = [[1, 0], [1, -1]];
    // the level curve <Tv, v> = c
    function level(ctx, c, color, o = {}) {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.setLineDash(o.dash || []); ctx.beginPath();
      for (let i = 0; i <= 160; i++) {
        const t = 2 * Math.PI * i / 160, a = Math.sqrt(c / l1) * Math.cos(t), b = Math.sqrt(c / l2) * Math.sin(t);
        const x = a * u1[0] + b * u2[0], y = a * u1[1] + b * u2[1];
        i ? ctx.lineTo(PT.X(x), PT.Y(y)) : ctx.moveTo(PT.X(x), PT.Y(y));
      }
      ctx.closePath(); ctx.stroke(); ctx.restore();
    }
    const eig = (ctx, sc1, sc2, col) => {
      arr(ctx, PT, O2, u1, K.v, { width: 3.2 }); arr(ctx, PT, O2, u2, K.v, { width: 3.2 });
      raP(ctx, PT, O2, u1, u2, 12);
      if (sc1) arr(ctx, PT, O2, [sc1 * u1[0], sc1 * u1[1]], col, { width: 2.4, dash: [6, 4] });
      if (sc2) arr(ctx, PT, O2, [sc2 * u2[0], sc2 * u2[1]], col, { width: 2.4, dash: [6, 4] });
      tx(ctx, 'e_{1}', PT.X(u1[0]) + 2, PT.Y(u1[1]) + 18, { size: 15, color: K.v });
      tx(ctx, 'e_{2}', PT.X(u2[0]) - 16, PT.Y(u2[1]) - 2, { size: 15, color: K.v });
    };
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0: definition, level curves of the form
      fade(ctx, W(p, 0), () => {
        head(ctx, 'level curves ⟨Tv, v⟩ = 1 and 2 of T = [[2, -1], [-1, 1]]', 250, 74, C.GREY_A);
        PT.draw(ctx);
        level(ctx, 1, K.s, { width: 2.4 }); level(ctx, 2, K.s, { width: 1.8, dash: [6, 4] });
        dot(ctx, PT.X(1), PT.Y(1), K.v, 6); dot(ctx, PT.X(1), PT.Y(2), K.v, 6);
        tx(ctx, '(1, 1): 0 + 1 = 1', PT.X(1) + 14, PT.Y(1) + 12, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, '(1, 2): 1 + 1 = 2', PT.X(1) + 14, PT.Y(2) - 2, { size: 14.5, color: K.v, align: 'left' });
        dot(ctx, PT.X(0), PT.Y(0), K.hi, 5);
        tx(ctx, '⟨Tv, v⟩ = 0 only at v = 0', PT.X(2.9), PT.Y(-2.3), { size: 14.5, color: K.hi, align: 'right' });
        tx(ctx, '⟨T(w, z), (w, z)⟩ = |w - z|^{2} + |w|^{2} ≥ 0', 250, 448, { size: 15, color: K.s });
        head(ctx, '7.34-7.35: positive operators', cx, 82, K.hi);
        rows(ctx, [
          ['T positive:  T = T^{*}  and  ⟨Tv, v⟩ ≥ 0 for all v', K.s],
          ['over C, ⟨Tv, v⟩ ≥ 0 is real, so T = T^{*} by 7.14', C.GREY_A, 14.5],
          ['over R, T = T^{*} must be assumed', C.GREY_A, 14.5]], cx, 118, { lh: 30 });
        rows(ctx, [
          ['[[2, -1], [-1, 1]]:  2|w|^{2} - 2Re(w conj(z)) + |z|^{2}', K.T, 14.5],
          ['= |w - z|^{2} + |w|^{2} ≥ 0', K.s],
          ['P_{U}:  ⟨P_{U}v, v⟩ = ⟨P_{U}v, P_{U}v⟩ = ||P_{U}v||^{2} ≥ 0', K.U, 14.5]], cx, 240, { lh: 32 });
        sans(ctx, 'every level curve is an ellipse around 0', cx, 372, C.GREY_B);
      });
      // ---- step 1: eigenvalues >= 0 and an ONB of eigenvectors
      fade(ctx, W(p, 1), () => {
        head(ctx, 'T(unit circle): semi-axes λ_{1} = 2.618, λ_{2} = 0.382', 250, 74, C.GREY_A);
        PT.draw(ctx);
        circ(ctx, PT, O2, 1, K.v, { dash: [5, 4], width: 1.6 });
        imgC(ctx, PT, Tm, K.w, { fill: K.w, fa: 0.08 });
        eig(ctx, l1, l2, K.w);
        tx(ctx, 'Te_{1} = 2.618e_{1}', PT.X(l1 * u1[0]) - 4, PT.Y(l1 * u1[1]) + 22, { size: 14.5, color: K.w });
        tx(ctx, 'Te_{2} = 0.382e_{2}', PT.X(u2[0]) + 14, PT.Y(u2[1]) - 14, { size: 14.5, color: K.w, align: 'left' });
        tx(ctx, 'e_{1} ∝ (1, -0.618),  e_{2} ∝ (1, 1.618)', 250, 448, { size: 15, color: K.v });
        head(ctx, '7.38 (a ⇒ b ⇒ c)', cx, 82, K.hi);
        rows(ctx, [
          ['Tv = λv, v ≠ 0:  0 ≤ ⟨Tv, v⟩ = λ||v||^{2}', C.GREY_A],
          ['so every eigenvalue λ ≥ 0', K.e],
          ['T = T^{*}: Spectral Theorem (7.29, 7.31) gives', C.GREY_A, 14.5],
          ['an ONB e_{1}, .., e_{n} with Te_{k} = λ_{k}e_{k}, λ_{k} ≥ 0', K.s, 14.5]], cx, 118, { lh: 32 });
        tx(ctx, 'λ = (3 ± √5)/2 = 2.618, 0.382', cx, 270, { size: 15.5, color: K.e });
        NLp.draw(ctx);
        seg(ctx, NLp.X(0), NLp.Y(0), NLp.X(3.2), NLp.Y(0), K.s, { width: 5 });
        dot(ctx, NLp.X(l2), NLp.Y(0), K.e, 6); dot(ctx, NLp.X(l1), NLp.Y(0), K.e, 6);
        sans(ctx, '[0, ∞)', NLp.X(1.6), NLp.Y(0) - 16, K.s);
        tx(ctx, 'M(T, (e_{1}, e_{2})) = diag(2.618, 0.382)', cx, 410, { size: 15, color: K.T });
      });
      // ---- step 2: the positive square root
      fade(ctx, W(p, 2), () => {
        head(ctx, 'R(unit circle): semi-axes √λ_{1} = 1.618, √λ_{2} = 0.618', 250, 74, C.GREY_A);
        PT.draw(ctx);
        circ(ctx, PT, O2, 1, K.v, { dash: [5, 4], width: 1.6 });
        imgC(ctx, PT, Tm, K.w, { width: 1.2, dash: [3, 4] });
        imgC(ctx, PT, Rm, K.T, { fill: K.T, fa: 0.1 });
        eig(ctx, PHI, 1 / PHI, K.T);
        tx(ctx, 'Re_{1} = 1.618e_{1}', PT.X(PHI * u1[0]) + 4, PT.Y(PHI * u1[1]) + 22, { size: 14.5, color: K.T });
        tx(ctx, 'Re_{2} = 0.618e_{2}', PT.X(u2[0]) + 14, PT.Y(u2[1]) - 14, { size: 14.5, color: K.T, align: 'left' });
        tx(ctx, 'dotted: T(unit circle) from the step before', 250, 448, { size: 14.5, color: K.w });
        head(ctx, '7.38 (c ⇒ d ⇒ e): Re_{k} = √λ_{k} e_{k}', cx, 82, K.hi);
        rows(ctx, [
          ['M(R, (e_{1}, .., e_{n})) = diag(√λ_{1}, .., √λ_{n})', K.T],
          ['nonnegative real diagonal: R is positive', K.s, 14.5, 'sans'],
          ['R^{2}e_{k} = λ_{k}e_{k} = Te_{k}, so R^{2} = T', K.s]], cx, 118, { lh: 32 });
        tx(ctx, '√2.618 = 1.618 = (1 + √5)/2,  √0.382 = 0.618', cx, 236, { size: 15, color: K.e });
        mt(ctx, 'R =', 650, 300, K.T, { align: 'right' });
        matrix(ctx, 660, 276, [['3', '-1'], ['-1', '2']], { cw: 40, ch: 26, color: () => K.T });
        mt(ctx, '/ √5', 750, 300, K.T, { align: 'left' });
        tx(ctx, 'R^{2} = [[10, -5], [-5, 5]]/5 = [[2, -1], [-1, 1]] = T', cx, 370, { size: 14.5, color: K.s });
        sans(ctx, 'a positive and hence self-adjoint square root', cx, 404, C.GREY_B);
      });
      // ---- step 3: T = RR = R^*R
      fade(ctx, W(p, 3), () => {
        head(ctx, 'apply R twice: v ↦ Rv ↦ R^{2}v = Tv', 250, 74, C.GREY_A);
        PT.draw(ctx);
        circ(ctx, PT, O2, 1, K.v, { dash: [5, 4], width: 1.6 });
        imgC(ctx, PT, Rm, K.T, { width: 2 });
        imgC(ctx, PT, Tm, K.w, { width: 2.2 });
        const Rv = [3 / R5, -1 / R5];
        arr(ctx, PT, O2, [1, 0], K.v, { width: 3.2 });
        arr(ctx, PT, O2, Rv, K.T, { width: 3 });
        arr(ctx, PT, O2, [2, -1], K.w, { width: 3 });
        tx(ctx, 'v = (1, 0)', PT.X(-2.9), PT.Y(2.35), { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'Rv = (3, -1)/√5', PT.X(-2.9), PT.Y(2.35) + 24, { size: 14.5, color: K.T, align: 'left' });
        tx(ctx, 'R^{2}v = Tv = (2, -1)', PT.X(-2.9), PT.Y(2.35) + 48, { size: 14.5, color: K.w, align: 'left' });
        tx(ctx, 'R(3, -1)/√5 = (10, -5)/5 = (2, -1)', 250, 448, { size: 15, color: K.s });
        head(ctx, '7.38 (e ⇒ f)', cx, 82, K.hi);
        rows(ctx, [
          ['R^{*} = R and R^{2} = T', C.GREY_A],
          ['T = RR = R^{*}R', K.s]], cx, 118, { lh: 32 });
        head(ctx, 'the number analogy', cx, 214, K.hi);
        rows(ctx, [
          ['z ∈ [0, ∞)  ⇔  z = r^{2}, r ∈ R', K.e],
          ['⇔  z = conj(w)w, w ∈ C', K.e],
          ['T positive  ⇔  T = R^{2}, R = R^{*}', K.T],
          ['⇔  T = R^{*}R, R ∈ L(V)', K.T]], cx, 250, { lh: 32 });
      });
      // ---- step 4: R^*R is positive for every R
      fade(ctx, W(p, 4), () => {
        head(ctx, 'R = [[1, 0], [1, -1]] is not self-adjoint, yet R^{*}R = T', 250, 74, C.GREY_A);
        PT.draw(ctx);
        level(ctx, 2, K.s, { width: 2, dash: [6, 4] });
        arr(ctx, PT, O2, [1, 2], K.v, { width: 3.2 });
        arr(ctx, PT, O2, [1, -1], K.w, { width: 3.2 });
        tx(ctx, 'v = (1, 2)', PT.X(1) + 10, PT.Y(2) - 4, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'Rv = (1, -1)', PT.X(1) + 10, PT.Y(-1) + 12, { size: 15, color: K.w, align: 'left' });
        tx(ctx, '⟨Tv, v⟩ = 2 on this curve', PT.X(-2.9), PT.Y(-2.3), { size: 14.5, color: K.s, align: 'left' });
        tx(ctx, '||Rv||^{2} = 1 + 1 = 2 = ⟨Tv, v⟩', 250, 448, { size: 15, color: K.s });
        head(ctx, '7.38 (f ⇒ a): any R ∈ L(V)', cx, 82, K.hi);
        rows(ctx, [
          ['(R^{*}R)^{*} = R^{*}(R^{*})^{*} = R^{*}R', K.f],
          ['⟨R^{*}Rv, v⟩ = ⟨Rv, Rv⟩ = ||Rv||^{2} ≥ 0', K.s],
          ['so T = R^{*}R is positive', K.s]], cx, 118, { lh: 32 });
        rows(ctx, [
          ['R^{*}R = [[1, 1], [0, -1]][[1, 0], [1, -1]]', K.T, 14.5],
          ['= [[2, -1], [-1, 1]] = T', K.T],
          ['R(w, z) = (w, w - z):  ||R(w, z)||^{2} = |w|^{2} + |w - z|^{2}', K.w, 14]], cx, 242, { lh: 32 });
        sans(ctx, 'this is the formula of the first step', cx, 362, C.GREY_B);
        sans(ctx, 'many R give the same R^{*}R; only √T is positive', cx, 392, C.GREY_B);
      });
    }, { st: 0 });
    const n = F.note(s, 'Examples: [[2,−1],[−1,1]] (|w-z|^{2} + |w|^{2} ≥ 0), P_{U} (⟨P_{U} v, v⟩ = ‖P_{U} v‖^{2} ≥ 0).');
    s.step('7.34-7.35 T ∈ L(V) is positive if T = T<sup>∗</sup> and ⟨Tv, v⟩ ≥ 0 for all v (over C, ⟨Tv, v⟩ ≥ 0 for all v already forces T = T<sup>∗</sup> by 7.14).', t => {
      F.say(t, n, 'Examples: [[2,−1],[−1,1]] (|w-z|^{2} + |w|^{2} ≥ 0), P_{U} (⟨P_{U} v, v⟩ = ‖P_{U} v‖^{2} ≥ 0).');
    });
    s.step('7.38 (a ⇒ b ⇒ c): If T is positive and Tv = λ v (v ≠ 0), then 0 ≤ ⟨Tv, v⟩ = λ ‖v‖<sup>2</sup>, so λ ≥ 0.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'By the Spectral Theorem (7.29 & 7.31), V has an ONB e_{1}, …, e_{n} of eigenvectors of T, with eigenvalues λ_{k} ≥ 0.');
    });
    s.step('7.38 (c ⇒ d ⇒ e): Define R ∈ L(V) on that ONB by R e<sub>k</sub> = √(λ<sub>k</sub>) e<sub>k</sub> (possible since λ<sub>k</sub> ≥ 0).', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'R has diagonal nonnegative matrix diag(√(λ_{k})), so R is positive (hence self-adjoint) and R^{2} = T.');
    });
    s.step('7.38 (e ⇒ f): If R is a self-adjoint square root of T (R<sup>∗</sup> = R and R<sup>2</sup> = T), then T = RR = R<sup>∗</sup> R.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Matches z in [0, ∞) ⇔ z = r^{2} (r ∈ R) ⇔ z = conj(w) w (w ∈ C).');
    });
    s.step('7.38 (f ⇒ a): Conversely, for any R ∈ L(V), T = R<sup>∗</sup> R satisfies T<sup>∗</sup> = (R<sup>∗</sup> R)<sup>∗</sup> = R<sup>∗</sup> (R<sup>∗</sup>)<sup>∗</sup> = R<sup>∗</sup> R = T.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'And ⟨Tv, v⟩ = ⟨R^{∗} R v, v⟩ = ⟨Rv, Rv⟩ = ‖Rv‖^{2} ≥ 0 for every v ∈ V, so T is positive.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 8: 7.39-7.43
  (function () {
    if (!document.getElementById('s-unique-positive-square-root-739-743')) return;
    const s = new Scene('#s-unique-positive-square-root-739-743');
    F.title(s, 'Sections 7.39-7.43: the unique positive square root √T');
    const PR = plane({ x: 50, y: 92, w: 400, h: 330, xr: [-1.9, 1.9], yr: [-1.6, 1.6] });
    const PU = plane({ x: 50, y: 92, w: 400, h: 330, xr: [-2.1, 2.1], yr: [-1.75, 1.75] });
    const Gs = plane({ x: 80, y: 104, w: 350, h: 280, xr: [0, 3.2], yr: [0, 2], equal: false, ticks: { x: [1, 2, 3], y: [1] } });
    const a = 1 / R2;
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0: many self-adjoint square roots of I
      fade(ctx, W(p, 0), () => {
        head(ctx, 'reflections square to I', 250, 74, C.GREY_A);
        PR.draw(ctx);
        for (const deg of [0, 60, 120]) {
          const r = deg * Math.PI / 180;
          line(ctx, PR, O2, [Math.cos(r), Math.sin(r)], C.GREY_D, { width: 1.4, dash: [4, 5] });
        }
        const m = Math.PI / 6;
        line(ctx, PR, O2, [Math.cos(m), Math.sin(m)], K.U, { width: 2.6 });
        const v = [1.3, -0.2], Rv = [0.4768, 1.2258];
        seg(ctx, PR.X(v[0]), PR.Y(v[1]), PR.X(Rv[0]), PR.Y(Rv[1]), C.GREY_B, { dash: [3, 4], width: 1.4 });
        arr(ctx, PR, O2, v, K.v, { width: 3.2 });
        arr(ctx, PR, O2, Rv, K.w, { width: 3.2 });
        tx(ctx, 'v', PR.X(v[0]) + 10, PR.Y(v[1]) + 4, { size: 15.5, color: K.v, align: 'left' });
        tx(ctx, 'R_{t}v', PR.X(Rv[0]) + 10, PR.Y(Rv[1]) - 6, { size: 15.5, color: K.w, align: 'left' });
        tx(ctx, 'mirror at 30°', PR.X(-1.85), PR.Y(-1.28), { size: 14.5, color: K.U, align: 'left' });
        sans(ctx, 'R_{t} reflects in the line at angle t/2;  R_{t}(R_{t}v) = v', 250, 440, K.s);
        head(ctx, 'Ex 7C.19: I on F^{2}', cx, 82, K.hi);
        tx(ctx, 'R_{t} = [[cos t, sin t], [sin t, -cos t]] = R_{t}^{*}', cx, 118, { size: 15, color: K.T });
        tx(ctx, 'R_{t}^{2} = [[cos^{2}t + sin^{2}t, 0], [0, sin^{2}t + cos^{2}t]] = I', cx, 150, { size: 14, color: K.s });
        tx(ctx, 't = 60°:  R_{t} = [[1/2, √3/2], [√3/2, -1/2]]', cx, 186, { size: 15, color: K.T });
        tx(ctx, 'eigenvalues 1 (on the mirror) and -1', cx, 222, { size: 15, color: K.e });
        sans(ctx, 'so R_{t} is self-adjoint but not positive;', cx, 258, C.GREY_A);
        sans(ctx, 'the only positive square root of I is I', cx, 282, C.GREY_A);
        head(ctx, '7.39: plan of the uniqueness proof', cx, 332, K.hi);
        sans(ctx, 'let R be any positive square root of T, with', cx, 364, C.GREY_A);
        tx(ctx, 'ONB e_{1}, .., e_{n},  Re_{k} = √λ_{k} e_{k}', cx, 392, { size: 15, color: K.T });
      });
      // ---- step 1: expanding an eigenvector of T in the eigenbasis of R
      fade(ctx, W(p, 1), () => {
        head(ctx, 'T = [[1, 1], [1, 1]], R = √T, v = (1, 1)', 250, 74, C.GREY_A);
        PU.draw(ctx);
        line(ctx, PU, O2, [1, 1], K.U, { width: 1.4, dash: [5, 4] }); line(ctx, PU, O2, [1, -1], K.U, { width: 1.4, dash: [5, 4] });
        arr(ctx, PU, O2, [a, a], K.v, { width: 3.2 }); arr(ctx, PU, O2, [a, -a], K.v, { width: 3.2 });
        raP(ctx, PU, O2, [1, 1], [1, -1], 12);
        arr(ctx, PU, O2, [1, 1], C.BLUE_D, { width: 2.4, dash: [7, 4] });
        tx(ctx, 'e_{1}: Re_{1} = √2 e_{1}', PU.X(a) + 12, PU.Y(a) + 10, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}: Re_{2} = 0', PU.X(a) + 12, PU.Y(-a) + 10, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'v = √2 e_{1} + 0 e_{2}', PU.X(1) + 12, PU.Y(1) - 8, { size: 14.5, color: C.BLUE_D, align: 'left' });
        tx(ctx, 'Tv = 2v,  Rv = √2 v', 250, 446, { size: 15, color: K.s });
        head(ctx, '7.39: Tv = λv, v = Σ a_{k}e_{k}', cx, 82, K.hi);
        rows(ctx, [
          ['Σ a_{k}λ e_{k} = λv = Tv = R^{2}v = Σ a_{k}λ_{k}e_{k}', C.GREY_A, 14.5],
          ['so a_{k}(λ - λ_{k}) = 0 for each k', K.s]], cx, 118, { lh: 32 });
        mat(ctx, 560, 196, 3, 3, 100, 32, (r, c) => [[['k', 'a_{k}', 'λ - λ_{k}'], ['1', '√2', '2 - 2 = 0'], ['2', '0', '2 - 0 = 2']][r][c],
          r === 0 ? C.GREY_B : (c === 2 && r === 2 ? K.bad : K.s)], { table: true });
        sans(ctx, 'a_{k} ≠ 0 only where λ_{k} = λ, so', cx, 324, C.GREY_A);
        tx(ctx, 'Rv = Σ a_{k}√λ_{k} e_{k} = √λ v', cx, 354, { size: 15.5, color: K.T });
        tx(ctx, 'here: Rv = √2 · √2 e_{1} = 2e_{1} = √2 v', cx, 388, { size: 15, color: K.T });
      });
      // ---- step 2: R is pinned down on an eigenbasis of T; sqrt(T) = p(T)
      fade(ctx, W(p, 2), () => {
        head(ctx, '√x and the line p(x) = x/√2 agree at x = 0 and 2', 250, 74, C.GREY_A);
        Gs.draw(ctx);
        curve(ctx, Gs, Math.sqrt, 0, 3.2, C.GREY_B, { width: 2.2 });
        curve(ctx, Gs, x => x / R2, 0, 3.2, K.p, { width: 2.8 });
        dot(ctx, Gs.X(0), Gs.Y(0), K.e, 6); dot(ctx, Gs.X(2), Gs.Y(R2), K.e, 6);
        seg(ctx, Gs.X(2), Gs.Y(0), Gs.X(2), Gs.Y(R2), K.e, { dash: [4, 4], width: 1.4 });
        tx(ctx, '(2, √2)', Gs.X(2) - 8, Gs.Y(R2) - 18, { size: 14.5, color: K.e, align: 'right' });
        tx(ctx, '√x', Gs.X(0.5), Gs.Y(0.71) - 16, { size: 15, color: C.GREY_B });
        tx(ctx, 'p(x) = x/√2', Gs.X(1.0), Gs.Y(1.75), { size: 15, color: K.p });
        tx(ctx, 'eigenvalues 0 and 2 of T = [[1, 1], [1, 1]]', 250, 420, { size: 14.5, color: K.e });
        tx(ctx, '√T = p(T) = T/√2', 250, 448, { size: 15.5, color: K.T });
        head(ctx, '7.39-7.40: exactly one positive square root', cx, 82, K.hi);
        rows(ctx, [
          ['V has a basis of eigenvectors of T,', C.GREY_A, 14.5, 'sans'],
          ['and Rv = √λ v on each of them', K.T],
          ['so R is the same for every positive R with R^{2} = T', K.s, 14.5],
          ['notation: √T', K.T]], cx, 120, { lh: 32 });
        head(ctx, 'Ex 7C.17: √T is a polynomial in T', cx, 270, K.hi);
        rows(ctx, [
          ['choose real p with p(λ) = √λ at each eigenvalue', K.p, 14.5],
          ['then p(T)e_{k} = √λ_{k} e_{k} = √T e_{k}', K.p],
          ['here p(0) = 0, p(2) = √2: p(x) = x/√2', K.p]], cx, 304, { lh: 32 });
      });
      // ---- step 3: Example 7.41-7.42
      fade(ctx, W(p, 3), () => {
        head(ctx, 'the unit circle collapses onto span(e_{1})', 250, 74, C.GREY_A);
        PU.draw(ctx);
        line(ctx, PU, O2, [1, -1], K.U, { width: 1.2, dash: [4, 5] });
        circ(ctx, PU, O2, 1, K.v, { dash: [5, 4], width: 1.6 });
        seg(ctx, PU.X(-R2), PU.Y(-R2), PU.X(R2), PU.Y(R2), K.w, { width: 6 });
        seg(ctx, PU.X(-1), PU.Y(-1), PU.X(1), PU.Y(1), K.T, { width: 3 });
        arr(ctx, PU, O2, [a, -a], K.v, { width: 3 });
        dot(ctx, PU.X(0), PU.Y(0), K.bad, 6);
        tx(ctx, 'T(circle): segment of half-length 2', PU.X(R2) - 4, PU.Y(R2) - 14, { size: 14.5, color: K.w, align: 'right' });
        tx(ctx, '√T(circle): half-length √2', PU.X(1.05), PU.Y(1.22), { size: 14.5, color: K.T, align: 'right' });
        tx(ctx, 'e_{2} ↦ 0', PU.X(a) + 8, PU.Y(-a) + 12, { size: 14.5, color: K.bad, align: 'left' });
        tx(ctx, 'endpoints ±√2(1, 1) and ±(1, 1)', 250, 446, { size: 15, color: K.s });
        head(ctx, '7.41-7.42 on R^{2}', cx, 82, K.hi);
        rows(ctx, [
          ['e_{1} = (1, 1)/√2:  Te_{1} = 2e_{1}', K.e],
          ['e_{2} = (1, -1)/√2:  Te_{2} = 0', K.e],
          ['√T e_{1} = √2 e_{1},  √T e_{2} = 0', K.T]], cx, 118, { lh: 32 });
        mt(ctx, '√T =', 660, 260, K.T, { align: 'right' });
        matrix(ctx, 670, 236, [['1', '1'], ['1', '1']], { cw: 40, ch: 26, color: () => K.T });
        mt(ctx, '/ √2', 760, 260, K.T, { align: 'left' });
        tx(ctx, '(√T)^{2} = [[2, 2], [2, 2]]/2 = T', cx, 330, { size: 15, color: K.s });
        sans(ctx, 'also 7.41: √diag(1, 2) = diag(1, √2)', cx, 372, C.GREY_B);
      });
      // ---- step 4: <Tv, v> = 0 => Tv = 0
      fade(ctx, W(p, 4), () => {
        head(ctx, '⟨Tv, v⟩ = (x + y)^{2} for T = [[1, 1], [1, 1]]', 250, 74, C.GREY_A);
        PU.draw(ctx);
        for (const c of [-2, -1, 1, 2]) line(ctx, PU, [c, 0], [1, -1], K.s, { width: 1.4, dash: [5, 4] });
        line(ctx, PU, O2, [1, -1], K.bad, { width: 3 });
        arr(ctx, PU, O2, [1, -1], K.v, { width: 3.2 });
        tx(ctx, 'v = (1, -1)', PU.X(1) + 8, PU.Y(-1) + 4, { size: 15, color: K.v, align: 'left' });
        for (const [c, q] of [[1, '1'], [2, '4']]) tx(ctx, q, PU.X(c - 1.6) + 10, PU.Y(1.6), { size: 15, color: K.s, align: 'left' });
        tx(ctx, '0', PU.X(-1.6) + 10, PU.Y(1.6), { size: 15, color: K.bad, align: 'left' });
        tx(ctx, '⟨Tv, v⟩ = 0, 1, 4 on the lines x + y = 0, ±1, ±2', 250, 440, { size: 14.5, color: K.s });
        tx(ctx, 'red zero set = null T;  ⟨Tv, v⟩ = 0 and Tv = (0, 0)', 250, 463, { size: 14.5, color: K.bad });
        head(ctx, '7.43: T positive, ⟨Tv, v⟩ = 0 ⇒ Tv = 0', cx, 82, K.hi);
        rows(ctx, [
          ['0 = ⟨Tv, v⟩ = ⟨√T √T v, v⟩ = ⟨√T v, √T v⟩', C.GREY_A, 14.5],
          ['= ||√T v||^{2}, so √T v = 0', K.s],
          ['Tv = √T(√T v) = 0', K.s]], cx, 118, { lh: 32 });
        sans(ctx, 'one vector suffices; 7.16 needs every v', cx, 228, C.GREY_A);
        head(ctx, 'positivity is needed', cx, 278, K.bad);
        rows(ctx, [
          ['S = diag(1, -1) is self-adjoint, not positive', K.bad, 14.5],
          ['v = (1, 1):  ⟨Sv, v⟩ = 1 - 1 = 0', C.GREY_A],
          ['but Sv = (1, -1) ≠ 0', K.bad]], cx, 312, { lh: 32 });
      });
    }, { st: 0 });
    const n = F.note(s, 'Let R be any positive square root of T; pick an ONB e_{1}, …, e_{n} of eigenvectors of R, with R e_{k} = √(λ_{k}) e_{k}.');
    s.step('7.39 Note I on F<sup>2</sup> has infinitely many self-adjoint square roots [[cos t, sin t],[sin t, −cos t]], while its only positive square root is I.', t => {
      F.say(t, n, 'Let R be any positive square root of T; pick an ONB e_{1}, …, e_{n} of eigenvectors of R, with R e_{k} = √(λ_{k}) e_{k}.');
    });
    s.step('7.39 Expand any T-eigenvector v (Tv = λ v, λ ≥ 0) as v = sum a<sub>k</sub> e<sub>k</sub>:', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'sum a_{k} λ e_{k} = λ v = Tv = R^{2} v = sum a_{k} λ_{k} e_{k} ⇒ a_{k}(λ − λ_{k}) = 0 for each k, so Rv = √(λ) v.');
    });
    s.step('7.39-7.40 Since V has a basis of eigenvectors of T, R is uniquely determined on V by T, so T has exactly one positive square root.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Furthermore, Ex 7C.17 shows √(T) = p(T) for a real interpolating polynomial p with p(λ) = √(λ) at each eigenvalue.');
    });
    s.step('7.41-7.42 For T = [[1, 1], [1, 1]] on R<sup>2</sup>, ONB e<sub>1</sub> = (1,1)/√(2) (λ=2), e<sub>2</sub> = (1,−1)/√(2) (λ=0).', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, '√(T) maps e_{1} ↦ √(2) e_{1} and e_{2} ↦ 0, giving M(√(T)) = [[1, 1], [1, 1]] / √(2).');
    });
    s.step('7.43 Clean payoff of √(T): if T is positive and ⟨Tv, v⟩ = 0 for a single vector v (compare 7.16, which needs every v), then Tv = 0.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, '0 = ⟨Tv, v⟩ = ⟨√(T) √(T) v, v⟩ = ‖√(T) v‖^{2} ⇒ √(T) v = 0 ⇒ Tv = √(T)(√(T) v) = 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 9: 7C applications
  (function () {
    if (!document.getElementById('s-hilbert-and-poisson-positivity-7c2-7c21')) return;
    const s = new Scene('#s-hilbert-and-poisson-positivity-7c2-7c21');
    F.title(s, 'Section 7C exercises: Poisson and Hilbert matrices, T = A - B, and all inner products');
    const GP = plane({ x: 70, y: 100, w: 370, h: 280, xr: [-0.4, 5.4], yr: [-1.8, 3.6], equal: false, grid: false, ticks: { x: [0, 1, 2, 3, 4, 5], y: [-1, 1, 2, 3] } });
    const GH = plane({ x: 80, y: 100, w: 350, h: 280, xr: [0, 1], yr: [0, 1.08], equal: false, ticks: { x: [0, 1], y: [1] } });
    const GB = plane({ x: 80, y: 100, w: 350, h: 290, xr: [0.3, 8.7], yr: [0, 11], equal: false, grid: false, ticks: { y: [2, 4, 6, 8, 10] } });
    const PJ = plane({ x: 50, y: 88, w: 400, h: 340, xr: [-3.3, 3.3], yr: [-3.1, 3.1] });
    const NJ = plane({ x: 560, y: 250, w: 300, h: 50, xr: [-1.6, 3.6], yr: [-0.5, 0.5], equal: false, grid: false, ticks: { x: [-1, 0, 1, 2, 3] } });
    const PI2 = plane({ x: 50, y: 100, w: 400, h: 300, xr: [-1.9, 1.9], yr: [-1.25, 1.25] });
    const z = [0, 1, 3, 2, -1, 0];
    const lc = [0, 1.2852, 2.7194, 4.1907, 5.6782, 7.1747, 8.6770, 10.1835];
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0: Poisson matrix
      fade(ctx, W(p, 0), () => {
        head(ctx, 'z = (1, 3, 2, -1) with z_{0} = z_{5} = 0', 250, 74, C.GREY_A);
        GP.draw(ctx);
        ctx.save(); ctx.strokeStyle = K.v; ctx.lineWidth = 2.4; ctx.beginPath();
        z.forEach((v, k) => (k ? ctx.lineTo(GP.X(k), GP.Y(v)) : ctx.moveTo(GP.X(k), GP.Y(v)))); ctx.stroke(); ctx.restore();
        const sqs = ['1', '4', '1', '9', '1'];
        for (let k = 0; k < 5; k++) {
          seg(ctx, GP.X(k + 0.5), GP.Y(z[k]), GP.X(k + 0.5), GP.Y(z[k + 1]), K.s, { width: 4 });
          tx(ctx, sqs[k], GP.X(k + 0.5) + 12, GP.Y((z[k] + z[k + 1]) / 2), { size: 15, color: K.s, align: 'left' });
        }
        z.forEach((v, k) => dot(ctx, GP.X(k), GP.Y(v), k === 0 || k === 5 ? C.GREY_C : K.v, 5));
        sans(ctx, 'green bars: jumps; numbers: squared jumps', 250, 410, K.s, { size: 13.5 });
        tx(ctx, '1 + 4 + 1 + 9 + 1 = 16', 250, 440, { size: 15.5, color: K.s });
        head(ctx, 'Ex 7C.2: the 4 × 4 second difference', cx, 82, K.hi);
        mt(ctx, 'T =', 616, 162, K.T, { align: 'right' });
        matrix(ctx, 626, 108, [['2', '-1', '0', '0'], ['-1', '2', '-1', '0'], ['0', '-1', '2', '-1'], ['0', '0', '-1', '2']], { cw: 40, ch: 27, color: (r, c) => (r === c ? K.T : (Math.abs(r - c) === 1 ? K.T : C.GREY_C)) });
        tx(ctx, 'T = T^{t};  Tz = (-1, 3, 2, -4)', cx, 244, { size: 15, color: K.T });
        tx(ctx, '⟨Tz, z⟩ = -1 + 9 + 4 + 4 = 16', cx, 274, { size: 15, color: K.s });
        rows(ctx, [['⟨Tz, z⟩ = |z_{1}|^{2} + |z_{1} - z_{2}|^{2} + |z_{2} - z_{3}|^{2}', K.s, 14.5],
          ['+ |z_{3} - z_{4}|^{2} + |z_{4}|^{2} ≥ 0', K.s, 14.5]], cx, 318, { lh: 26 });
        tx(ctx, 'eigenvalues 2 - 2cos(kπ/5):', cx, 380, { size: 14.5, color: K.e });
        tx(ctx, '0.382, 1.382, 2.618, 3.618', cx, 406, { size: 14.5, color: K.e });
      });
      // ---- step 1: Gram matrices and the Hilbert matrix
      fade(ctx, W(p, 1), () => {
        head(ctx, 'v_{k} = x^{k-1} on [0, 1]:  H_{2,3} = ∫ x^{2} · x dx', 250, 74, C.GREY_A);
        GH.draw(ctx);
        clipP(ctx, GH, () => {
          ctx.save(); ctx.beginPath(); ctx.moveTo(GH.X(0), GH.Y(0));
          for (let i = 0; i <= 100; i++) { const x = i / 100; ctx.lineTo(GH.X(x), GH.Y(x * x * x)); }
          ctx.lineTo(GH.X(1), GH.Y(0)); ctx.closePath(); ctx.globalAlpha *= 0.25; ctx.fillStyle = K.s; ctx.fill(); ctx.restore();
        });
        curve(ctx, GH, () => 1, 0, 1, K.p, { width: 2.4 });
        curve(ctx, GH, x => x, 0, 1, K.p, { width: 2.4, dash: [7, 4] });
        curve(ctx, GH, x => x * x, 0, 1, K.p, { width: 2.4, dash: [2, 4] });
        curve(ctx, GH, x => x * x * x, 0, 1, K.s, { width: 2 });
        tx(ctx, '1', GH.X(0.08), GH.Y(1) - 12, { size: 14.5, color: K.p });
        tx(ctx, 'x', GH.X(0.45), GH.Y(0.45) - 14, { size: 14.5, color: K.p });
        tx(ctx, 'x^{2}', GH.X(0.5), GH.Y(0.25) - 14, { size: 14.5, color: K.p });
        tx(ctx, 'x^{3}', GH.X(0.62), GH.Y(0.238) + 16, { size: 14.5, color: K.s });
        tx(ctx, 'area 1/4', GH.X(0.86), GH.Y(0.12), { size: 14.5, color: K.s });
        tx(ctx, '⟨x^{2}, x⟩ = ∫_{0}^{1} x^{3} dx = 1/4 = H_{2,3}', 250, 430, { size: 15, color: K.s });
        head(ctx, 'Ex 7C.20-7C.21: Gram matrices are positive', cx, 82, K.hi);
        rows(ctx, [
          ['Se_{k} = v_{k}:  ⟨S^{*}Se_{k}, e_{j}⟩ = ⟨Se_{k}, Se_{j}⟩ = ⟨v_{k}, v_{j}⟩', C.GREY_A, 14],
          ['Gram matrix = M(S^{*}S): positive by 7.38(f)', K.s, 14.5]], cx, 116, { lh: 30 });
        mt(ctx, 'H_{3} =', 640, 230, K.T, { align: 'right' });
        mat(ctx, 650, 186, 3, 3, 50, 30, (r, c) => [['1', '1/2', '1/3'], ['1/2', '1/3', '1/4'], ['1/3', '1/4', '1/5']][r][c] && [`1/${r + c + 1}`.replace(/^1\/1$/, '1'), r + c === 3 ? K.s : K.T, r + c === 3 ? K.s : null]);
        tx(ctx, 'eigenvalues 1.408, 0.122, 0.00269 > 0', cx, 316, { size: 15, color: K.e });
        sans(ctx, '1, x, x^{2} are independent, so S is injective', cx, 350, C.GREY_A);
        sans(ctx, 'and H_{n} is positive and invertible for every n', cx, 374, C.GREY_A);
      });
      // ---- step 2: condition numbers
      fade(ctx, W(p, 2), () => {
        head(ctx, 'log_{10} cond(H_{n}) = log_{10}(λ_{max}/λ_{min})', 250, 74, C.GREY_A);
        GB.draw(ctx);
        lc.forEach((v, i) => {
          const n0 = i + 1;
          ctx.save(); ctx.globalAlpha *= 0.75; ctx.fillStyle = K.bad;
          ctx.fillRect(GB.X(n0) - 14, GB.Y(v), 28, GB.Y(0) - GB.Y(v)); ctx.restore();
          tx(ctx, String(n0), GB.X(n0), GB.Y(0) + 14, { size: 13.5, color: C.GREY_B, font: 'sans' });
        });
        sans(ctx, 'n', GB.X(8.6), GB.Y(0) + 14, C.GREY_C, { size: 13 });
        tx(ctx, '≈ 1.5 more digits lost per step of n', 250, 430, { size: 15, color: K.bad });
        head(ctx, 'Listing 7.2: positive, yet badly conditioned', cx, 82, K.hi);
        mat(ctx, 560, 110, 5, 3, 112, 30, (r, c) => [[['n', 'λ_{min}', 'cond'], ['2', '0.0657', '19.3'], ['4', '9.67e-5', '1.55e4'], ['6', '1.08e-7', '1.50e7'], ['8', '1.11e-10', '1.53e10']][r][c],
          r === 0 ? C.GREY_B : (c === 2 ? K.bad : K.e)], { table: true });
        tx(ctx, 'det(H_{4}) = 1/6048000 > 0', cx, 296, { size: 15, color: K.s });
        sans(ctx, 'never invert monomial Gram matrices numerically:', cx, 342, C.GREY_A);
        sans(ctx, 'orthonormalize first with Gram-Schmidt (6.32)', cx, 366, C.GREY_A);
      });
      // ---- step 3: T = A - B
      fade(ctx, W(p, 3), () => {
        head(ctx, 'T = [[1, 2], [2, 1]]: e_{1} stretched by 3, e_{2} flipped', 250, 74, C.GREY_A);
        PJ.draw(ctx);
        line(ctx, PJ, O2, [1, 1], K.U, { width: 1.2, dash: [4, 5] }); line(ctx, PJ, O2, [1, -1], K.U, { width: 1.2, dash: [4, 5] });
        circ(ctx, PJ, O2, 1, K.v, { dash: [5, 4], width: 1.6 });
        imgC(ctx, PJ, [[1, 2], [2, 1]], K.w, { width: 2, fill: K.w, fa: 0.06 });
        const a = 1 / R2;
        arr(ctx, PJ, O2, [3 * a, 3 * a], K.s, { width: 3 });
        arr(ctx, PJ, O2, [-a, a], K.bad, { width: 3 });
        arr(ctx, PJ, O2, [a, a], K.v, { width: 3.2 }); arr(ctx, PJ, O2, [a, -a], K.v, { width: 3.2 });
        tx(ctx, 'Te_{1} = 3e_{1} = Ae_{1}', PJ.X(3 * a) + 2, PJ.Y(3 * a) - 14, { size: 14.5, color: K.s });
        tx(ctx, 'Te_{2} = -e_{2} = -Be_{2}', PJ.X(-a) - 6, PJ.Y(a) - 14, { size: 14.5, color: K.bad, align: 'right' });
        tx(ctx, 'e_{1}', PJ.X(a) + 14, PJ.Y(a) + 4, { size: 15, color: K.v });
        tx(ctx, 'e_{2}', PJ.X(a) + 8, PJ.Y(-a) + 16, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'A acts on span(e_{1}), B on span(e_{2})', 250, 448, { size: 15, color: C.GREY_A });
        head(ctx, 'Ex 7C.15: T = A - B, A, B ≥ 0, AB = BA = 0', cx, 82, K.hi);
        tx(ctx, 'eigenvalues λ = 3, -1', cx, 118, { size: 15, color: K.e });
        sans(ctx, 'A takes max(λ, 0) = 3, 0;  B takes max(-λ, 0) = 0, 1', cx, 146, C.GREY_A);
        NJ.draw(ctx);
        dot(ctx, NJ.X(3), NJ.Y(0), K.s, 6); dot(ctx, NJ.X(-1), NJ.Y(0), K.bad, 6);
        vec(ctx, NJ.X(-1), NJ.Y(0) - 10, NJ.X(1) - 4, NJ.Y(0) - 10, K.bad, { width: 1.6, head: 7 });
        sans(ctx, '-λ', NJ.X(0), NJ.Y(0) - 24, K.bad, { size: 13 });
        mt(ctx, 'A =', 600, 350, K.s, { align: 'right' });
        matrix(ctx, 608, 326, [['1.5', '1.5'], ['1.5', '1.5']], { cw: 46, ch: 26, color: () => K.s });
        mt(ctx, 'B =', 780, 350, K.bad, { align: 'right' });
        matrix(ctx, 788, 326, [['0.5', '-0.5'], ['-0.5', '0.5']], { cw: 50, ch: 26, color: () => K.bad });
        tx(ctx, 'A - B = [[1, 2], [2, 1]] = T,   AB = BA = 0', cx, 412, { size: 14.5, color: K.T });
      });
      // ---- step 4: every inner product is <Tu, v>
      fade(ctx, W(p, 4), () => {
        head(ctx, 'unit circles of [u, v] = ⟨Tu, v⟩ on R^{2}', 250, 74, C.GREY_A);
        PI2.draw(ctx);
        circ(ctx, PI2, O2, 1, C.GREY_C, { dash: [4, 4], width: 1.4 });
        ctx.save(); ctx.beginPath(); ctx.ellipse(PI2.X(0), PI2.Y(0), PI2.k, 0.5 * PI2.k, 0, 0, 2 * Math.PI);
        ctx.strokeStyle = K.s; ctx.lineWidth = 2.6; ctx.stroke(); ctx.restore();
        for (const x of [-1, 1]) seg(ctx, PI2.X(x), PI2.y, PI2.X(x), PI2.y + PI2.h, K.bad, { width: 2, dash: [7, 5] });
        arr(ctx, PI2, O2, [0, 0.5], K.s, { width: 3 });
        dot(ctx, PI2.X(0), PI2.Y(1), C.GREY_B, 5);
        tx(ctx, '(0, 1/2)', PI2.X(0) + 8, PI2.Y(0.5) - 12, { size: 14.5, color: K.s, align: 'left' });
        tx(ctx, 'T = diag(1, 4): x^{2} + 4y^{2} = 1', PI2.X(0), PI2.Y(-0.5) + 22, { size: 14.5, color: K.s });
        tx(ctx, 'T = diag(1, 0): x^{2} = 1', PI2.X(1) + 8, PI2.Y(1.05), { size: 14.5, color: K.bad, align: 'left' });
        tx(ctx, 'diag(1, 0): [e_{2}, e_{2}] = 0 with e_{2} ≠ 0, not definite', 250, 430, { size: 14.5, color: K.bad });
        sans(ctx, 'grey dashed: the usual unit circle (T = I)', 250, 456, C.GREY_B, { size: 13.5 });
        head(ctx, 'Ex 7C.23: all inner products on V', cx, 82, K.hi);
        rows(ctx, [
          ['[u, v] = ⟨Tu, v⟩ is an inner product', C.GREY_A],
          ['⇔ T is positive and invertible', K.s]], cx, 118, { lh: 30 });
        rows(ctx, [
          ['conjugate symmetry  ⇔  T = T^{*}', K.f, 14.5],
          ['positivity  ⇔  ⟨Tv, v⟩ ≥ 0', K.s, 14.5],
          ['definiteness  ⇔  ⟨Tv, v⟩ = 0 only for v = 0', K.s, 14.5],
          ['⇔  T invertible (by 7.43, ⟨Tv, v⟩ = 0 ⇒ Tv = 0)', K.s, 14.5]], cx, 196, { lh: 30 });
        sans(ctx, 'and T is unique: M(T)_{j,k} = [e_{k}, e_{j}] in an ONB', cx, 342, C.GREY_A);
        sans(ctx, 'diag(1, 4) is weighted inner product 6.3(b) with c = (1, 4)', cx, 380, C.GREY_B, { size: 13.5 });
      });
    }, { st: 0 });
    const n = F.note(s, '⟨Tz, z⟩ = |z_{1}|^{2} + |z_{1} − z_{2}|^{2} + |z_{2} − z_{3}|^{2} + |z_{3} − z_{4}|^{2} + |z_{4}|^{2} ≥ 0.');
    s.step('Ex 7C.2 4x4 discrete Laplacian [2,−1,0,0; −1,2,−1,0; 0,−1,2,−1; 0,0,−1,2] is self-adjoint and positive.', t => {
      F.say(t, n, '⟨Tz, z⟩ = |z_{1}|^{2} + |z_{1} − z_{2}|^{2} + |z_{2} − z_{3}|^{2} + |z_{3} − z_{4}|^{2} + |z_{4}|^{2} ≥ 0.');
    });
    s.step('Ex 7C.20-7C.21 Gram characterization: M(T)<sub>j,k</sub> = ⟨Te<sub>k</sub>, e<sub>j</sub>⟩ = ⟨v<sub>k</sub>, v<sub>j</sub>⟩ ⇔ T = S<sup>∗</sup> S with S e<sub>k</sub> = v<sub>k</sub>, so every Gram matrix is positive.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'For Hilbert H_{j,k} = 1/(j+k-1) = ∫_{0}^{1} x^{k−1} x^{j−1} dx, monomials are linearly independent, so H_{n} is positive and invertible.');
    });
    s.step('Numerical warning (Listing 7.2): although H<sub>n</sub> is positive and invertible for every n, its condition number grows exponentially with n.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Never use monomial Gram matrices numerically; orthonormalize first via Gram-Schmidt.');
    });
    s.step('Ex 7C.15 Operator Jordan decomposition: every self-adjoint T splits as T = A − B with positive A, B and AB = BA = 0.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Simply set A e_{k} = max(λ_{k}, 0) e_{k} and B e_{k} = max(−λ_{k}, 0) e_{k} on an ONB of eigenvectors of T.');
    });
    s.step('Ex 7C.23 Complete classification of inner products on V: [u, v] is an inner product on V', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'iff [u, v] = ⟨Tu, v⟩ for a unique invertible positive operator T ∈ L(V).');
    });
    s.done();
  })();
})();
