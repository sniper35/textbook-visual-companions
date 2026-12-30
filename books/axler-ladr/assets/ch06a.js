/* Axler, Linear Algebra Done Right 4e, ch06a - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, slots, matrix, fade, clamp, lerp } = F;
  // Colour key of the book: vector blue, image teal, map gold, scalar/norm green, subspace purple,
  // eigenvalue pink, polynomial orange, functional maroon, failure red, highlight yellow.
  // Here a second vector v is teal, a projection cv green, and an orthogonal residual w light maroon.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, f: C.MAROON, r: C.MAROON_A, bad: C.RED, hi: C.YELLOW };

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

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // The graph of f on [a, b] in plane P, clipped to the plane's box.
  function curve(ctx, P, f, a, b, color, o = {}) {
    clipP(ctx, P, () => {
      ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.lineJoin = 'round';
      ctx.setLineDash(o.dash || []);
      ctx.beginPath();
      const n = o.n ?? 200;
      for (let i = 0; i <= n; i++) {
        const x = a + (b - a) * i / n, y = f(x);
        if (i === 0) ctx.moveTo(P.X(x), P.Y(y)); else ctx.lineTo(P.X(x), P.Y(y));
      }
      ctx.stroke();
    });
  }
  // Shade between the graph of f and the x axis on [a, b]: positive part in cp, negative part in cn.
  function area(ctx, P, f, a, b, cp, cn, alpha = 0.28) {
    clipP(ctx, P, () => {
      for (const [sgn, col] of [[1, cp], [-1, cn]]) {
        ctx.beginPath(); ctx.moveTo(P.X(a), P.Y(0));
        const n = 200;
        for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n, y = f(x); ctx.lineTo(P.X(x), P.Y(sgn > 0 ? Math.max(0, y) : Math.min(0, y))); }
        ctx.lineTo(P.X(b), P.Y(0)); ctx.closePath();
        ctx.save(); ctx.globalAlpha *= alpha; ctx.fillStyle = col; ctx.fill(); ctx.restore();
      }
    });
  }
  // A full line through q with direction d, clipped to the plane's box.
  function line(ctx, P, q, d, color, o = {}) {
    clipP(ctx, P, () => seg(ctx, P.X(q[0] - 40 * d[0]), P.Y(q[1] - 40 * d[1]), P.X(q[0] + 40 * d[0]), P.Y(q[1] + 40 * d[1]), color, o));
  }
  // An arrow between two data points of plane P.
  const arr = (ctx, P, a, b, color, o) => vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o);
  // A filled polygon in stage units.
  function poly(ctx, pts, color, alpha = 0.18, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.globalAlpha *= alpha; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha /= alpha;
    if (o.stroke) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  }
  // A right-angle mark at stage point (x, y) between stage directions d1 and d2, r units on a side.
  function ra(ctx, x, y, d1, d2, r = 12, color = C.YELLOW_D) {
    const n1 = Math.hypot(d1[0], d1[1]) || 1, n2 = Math.hypot(d2[0], d2[1]) || 1;
    const a = [d1[0] / n1 * r, d1[1] / n1 * r], b = [d2[0] / n2 * r, d2[1] / n2 * r];
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.beginPath();
    ctx.moveTo(x + a[0], y + a[1]); ctx.lineTo(x + a[0] + b[0], y + a[1] + b[1]); ctx.lineTo(x + b[0], y + b[1]); ctx.stroke(); ctx.restore();
  }
  // The same mark in the data coordinates of an equal-scale plane P.
  const raP = (ctx, P, at, d1, d2, r, color) => ra(ctx, P.X(at[0]), P.Y(at[1]), [d1[0], -d1[1]], [d2[0], -d2[1]], r, color);
  // An angle arc at data point `at` of plane P from direction angle a0 to a1 (radians, counterclockwise).
  function ang(ctx, P, at, a0, a1, rad, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.8; ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.arc(P.X(at[0]), P.Y(at[1]), rad, -a0, -a1, a1 > a0); ctx.stroke(); ctx.restore();
  }
  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A circle of data radius rad about data point c in plane P.
  function circ(ctx, P, c, rad, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.arc(P.X(c[0]), P.Y(c[1]), rad * P.k, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
  }
  // A linear view of R^3 on the stage: (x, y, z) -> (ox + k(M00 x + M01 y + M02 z), oy + k(M10 x + M11 y + M12 z)).
  function projM(ox, oy, k, M) {
    const f = (x, y, z) => [ox + k * (M[0][0] * x + M[0][1] * y + M[0][2] * z), oy + k * (M[1][0] * x + M[1][1] * y + M[1][2] * z)];
    // right-angle mark at 3D point at between 3D directions d1, d2
    f.ra = (ctx, at, d1, d2, r, color) => {
      const n1 = Math.hypot(...d1), n2 = Math.hypot(...d2), s = r / k;
      const a = d1.map(c => c / n1 * s), b = d2.map(c => c / n2 * s);
      const P1 = f(at[0] + a[0], at[1] + a[1], at[2] + a[2]), P2 = f(at[0] + a[0] + b[0], at[1] + a[1] + b[1], at[2] + a[2] + b[2]), P3 = f(at[0] + b[0], at[1] + b[1], at[2] + b[2]);
      ctx.save(); ctx.strokeStyle = color || C.YELLOW_D; ctx.lineWidth = 1.6; ctx.beginPath();
      ctx.moveTo(...P1); ctx.lineTo(...P2); ctx.lineTo(...P3); ctx.stroke(); ctx.restore();
    };
    return f;
  }
  // Oblique view of R^3: e_1 toward the viewer (down left), e_2 right, e_3 up.
  const proj3 = (ox, oy, k) => projM(ox, oy, k, [[-0.5, 1, 0], [0.36, 0, -1]]);
  const v3 = (ctx, Pj, a, b, color, o) => vec(ctx, ...Pj(...a), ...Pj(...b), color, o);
  // A horizontal bar of length val * sc from x at height y, with a label on its left.
  function bar(ctx, x, y, val, sc, color, lab, o = {}) {
    ctx.save(); ctx.fillStyle = color; ctx.globalAlpha *= o.alpha ?? 0.75; ctx.fillRect(x, y - 8, Math.max(0, val * sc), 16); ctx.restore();
    if (lab) tx(ctx, lab, x - 10, y, { size: o.size ?? 14.5, color, align: 'right' });
  }
  const LP = (ctx, title, color) => panel(ctx, 30, 52, 440, 420, { color: color || C.GREY_D, title });
  const RP = (ctx, title, color) => panel(ctx, 490, 52, 440, 420, { color: color || C.GREY_D, title });

  // ---------------------------------------------------------------- Scene 1: 6.1-6.9
  (function () {
    if (!document.getElementById('s-inner-product-axioms-norms-601-609')) return;
    const s = new Scene('#s-inner-product-axioms-norms-601-609');
    F.title(s, 'Sections 6.1-6.9: from the dot product to complex inner products and the norms they induce');
    const Pc = plane({ x: 60, y: 92, w: 380, h: 350, xr: [-2.4, 2.8], yr: [-1.7, 2.6] });
    const Pu = plane({ x: 60, y: 92, w: 380, h: 330, xr: [-1.7, 1.7], yr: [-1.5, 1.5] });
    const Pl = plane({ x: 60, y: 92, w: 380, h: 350, xr: [-1.8, 2.8], yr: [-2.5, 2.5] });
    const Pn = plane({ x: 60, y: 92, w: 380, h: 350, xr: [-3.3, 3.3], yr: [-3.2, 3.2] });
    const Pa = plane({ x: 60, y: 96, w: 380, h: 300, xr: [-0.6, 3.6], yr: [-0.5, 2.6] });
    const cx = 710;
    const L = F.layer(s, (ctx, p) => {
      LP(ctx, null, C.GREY_D); RP(ctx, null, C.GREY_D);
      const O = [0, 0];
      // ---- step 0: squares are not lengths in C
      fade(ctx, W(p, 0), () => {
        head(ctx, 'coordinates of z in the complex plane', 250, 74, C.GREY_A);
        Pc.draw(ctx);
        sans(ctx, 'Re', Pc.X(2.7), Pc.Y(0) - 12, C.GREY_C, { align: 'right' });
        sans(ctx, 'Im', Pc.X(0) + 8, Pc.Y(2.5), C.GREY_C, { align: 'left' });
        arr(ctx, Pc, O, [1, 1], K.v, { width: 3 });
        tx(ctx, 'z_{1} = 1 + i', Pc.X(1) + 8, Pc.Y(1) + 2, { size: 15, color: K.v, align: 'left' });
        arr(ctx, Pc, O, [1, -1], K.v, { width: 1.8, dash: [5, 4] });
        tx(ctx, 'conj(z_{1}) = 1 - i', Pc.X(1) + 8, Pc.Y(-1) + 4, { size: 14.5, color: K.v, align: 'left' });
        arr(ctx, Pc, O, [0, 1], C.BLUE_D, { width: 3 });
        tx(ctx, 'z_{2} = i', Pc.X(0) - 8, Pc.Y(1) - 2, { size: 15, color: C.BLUE_D, align: 'right' });
        dot(ctx, Pc.X(0), Pc.Y(2), K.bad, 6);
        tx(ctx, 'z_{1}^{2} = 2i', Pc.X(0) + 10, Pc.Y(2) - 2, { size: 15, color: K.bad, align: 'left' });
        dot(ctx, Pc.X(-1), Pc.Y(0), K.bad, 6);
        tx(ctx, 'z_{2}^{2} = -1', Pc.X(-1), Pc.Y(0) - 16, { size: 15, color: K.bad });
        dot(ctx, Pc.X(2), Pc.Y(0), K.s, 6);
        tx(ctx, '|z_{1}|^{2} = 2', Pc.X(2), Pc.Y(0) + 18, { size: 15, color: K.s });
        dot(ctx, Pc.X(1), Pc.Y(0), K.s, 5);
        tx(ctx, '|z_{2}|^{2} = 1', Pc.X(1), Pc.Y(0) - 16, { size: 14, color: K.s });
        sans(ctx, 'z^{2} lands anywhere in C;  z conj(z) = |z|^{2} lands on [0, ∞)', 250, 456, C.GREY_B, { size: 13.5 });
        head(ctx, 'z = (1 + i, i) in C^{2}', cx, 82, K.v);
        tx(ctx, 'z_{1}^{2} + z_{2}^{2} = 2i - 1', cx, 116, { size: 16, color: K.bad });
        sans(ctx, 'not real, so not a squared length', cx, 140, K.bad);
        tx(ctx, 'z_{1}conj(z_{1}) + z_{2}conj(z_{2}) = 2 + 1 = 3', cx, 174, { size: 16, color: K.s });
        tx(ctx, '||z|| = √3', cx, 202, { size: 16, color: K.s });
        tx(ctx, '⟨w, z⟩ = w_{1}conj(z_{1}) + .. + w_{n}conj(z_{n})', cx, 238, { size: 15.5, color: C.GREY_A });
        head(ctx, '6.2: the five axioms', cx, 280, K.hi);
        rows(ctx, [['positivity:  ⟨v, v⟩ ≥ 0', K.s], ['definiteness:  ⟨v, v⟩ = 0 ⇔ v = 0', K.s], ['additivity:  ⟨u + v, w⟩ = ⟨u, w⟩ + ⟨v, w⟩', C.GREY_A],
          ['homogeneity:  ⟨λu, v⟩ = λ⟨u, v⟩', C.GREY_A], ['conjugate symmetry:  ⟨u, v⟩ = conj(⟨v, u⟩)', C.GREY_A]], cx, 312, { lh: 28 });
      });
      // ---- step 1: five models; two unit spheres on R^2
      fade(ctx, W(p, 1), () => {
        head(ctx, 'unit spheres ||v|| = 1 on R^{2}', 250, 74, C.GREY_A);
        Pu.draw(ctx);
        circ(ctx, Pu, O, 1, K.v, { width: 2.6 });
        ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 2.6; ctx.beginPath();
        ctx.ellipse(Pu.X(0), Pu.Y(0), Pu.k, 0.5 * Pu.k, 0, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
        arr(ctx, Pu, O, [0, 0.5], K.s, { width: 2.6 });
        dot(ctx, Pu.X(0), Pu.Y(1), K.v, 5);
        tx(ctx, '(0, 1)', Pu.X(0) + 8, Pu.Y(1) - 12, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, '(0, 1/2)', Pu.X(0) + 8, Pu.Y(0.5) - 10, { size: 14.5, color: K.s, align: 'left' });
        tx(ctx, '(a): x^{2} + y^{2} = 1', Pu.X(-1.65), Pu.Y(1.3), { size: 15, color: K.v, align: 'left' });
        tx(ctx, '(b), c = (1, 4): x^{2} + 4y^{2} = 1', Pu.X(-1.65), Pu.Y(-1.3), { size: 15, color: K.s, align: 'left' });
        sans(ctx, 'in (b) the vector (0, 1/2) already has norm 1', 250, 446, K.s, { size: 13.5 });
        head(ctx, '6.3: five inner products', cx, 82, K.hi);
        rows(ctx, [
          ['(a)  w_{1}conj(z_{1}) + .. + w_{n}conj(z_{n})  on F^{n}', K.v],
          ['(b)  c_{1}w_{1}conj(z_{1}) + .. + c_{n}w_{n}conj(z_{n}),  c_{k} > 0', K.s],
          ['(c)  ∫_{-1}^{1} fg  on real continuous f, g on [-1, 1]', C.GREY_A],
          ['(d)  p(0)q(0) + ∫_{-1}^{1} p′q′  on P(R)', K.p],
          ['(e)  ∫_{0}^{∞} p(x)q(x)e^{-x} dx  on P(R)', K.p]], cx, 124, { lh: 38 });
        tx(ctx, '(d) on p = q = 1:  ⟨1, 1⟩ = 1 · 1 + ∫_{-1}^{1} 0 = 1', cx, 340, { size: 15, color: K.s });
        sans(ctx, 'without the term p(0)q(0), the constant 1 would get norm 0', cx, 370, K.bad);
        sans(ctx, 'and definiteness (6.2) would fail', cx, 392, K.bad);
      });
      // ---- step 2: slot 2 is conjugate-linear (λ = i)
      fade(ctx, W(p, 2), () => {
        head(ctx, 'λ = i acting through slot 1 and through slot 2', 250, 74, C.GREY_A);
        Pl.draw(ctx);
        const g = [2, 1], a1 = Math.atan2(1, 2);
        ang(ctx, Pl, O, a1, a1 + Math.PI / 2, 0.9 * Pl.k, K.w, { dash: [5, 4] });
        ang(ctx, Pl, O, a1 - Math.PI / 2, a1, 0.9 * Pl.k, K.r, { dash: [5, 4] });
        arr(ctx, Pl, O, g, K.s, { width: 3 });
        arr(ctx, Pl, O, [-1, 2], K.w, { width: 3 });
        arr(ctx, Pl, O, [1, -2], K.r, { width: 3 });
        raP(ctx, Pl, O, g, [-1, 2], 12); raP(ctx, Pl, O, g, [1, -2], 12);
        tx(ctx, '⟨u, v⟩ = 2 + i', Pl.X(2) + 4, Pl.Y(1) - 16, { size: 15, color: K.s });
        tx(ctx, '⟨λu, v⟩ = -1 + 2i', Pl.X(-1) + 16, Pl.Y(2) + 4, { size: 15, color: K.w, align: 'left' });
        tx(ctx, '⟨u, λv⟩ = 1 - 2i', Pl.X(1) + 10, Pl.Y(-2) + 4, { size: 15, color: K.r, align: 'left' });
        sans(ctx, '+90°', Pl.X(0) - 34, Pl.Y(0) - 38, K.w);
        sans(ctx, '-90°', Pl.X(0) + 80, Pl.Y(0) + 22, K.r);
        head(ctx, '6.6: λ leaves slot 2 as conj(λ)', cx, 82, K.hi);
        rows(ctx, [['⟨u, λv⟩ = conj(⟨λv, u⟩)', C.GREY_A], ['= conj(λ⟨v, u⟩)', C.GREY_A], ['= conj(λ) conj(⟨v, u⟩)', C.GREY_A], ['= conj(λ)⟨u, v⟩', K.r]], cx, 118, { lh: 30 });
        tx(ctx, 'λ = i:  ⟨λu, v⟩ = i(2 + i) = -1 + 2i', cx, 250, { size: 15.5, color: K.w });
        tx(ctx, '⟨u, λv⟩ = -i(2 + i) = 1 - 2i', cx, 280, { size: 15.5, color: K.r });
        tx(ctx, '⟨u, v + w⟩ = ⟨u, v⟩ + ⟨u, w⟩', cx, 326, { size: 15.5, color: C.GREY_A });
        tx(ctx, '⟨0, v⟩ = 0  (u ↦ ⟨u, v⟩ is linear)', cx, 362, { size: 15.5, color: C.GREY_A });
        tx(ctx, '⟨v, 0⟩ = conj(⟨0, v⟩) = 0', cx, 392, { size: 15.5, color: C.GREY_A });
      });
      // ---- step 3: norms and homogeneity
      fade(ctx, W(p, 3), () => {
        head(ctx, 'v = (1.2, 0.9) and two multiples', 250, 74, C.GREY_A);
        Pn.draw(ctx);
        circ(ctx, Pn, O, 1.5, K.s, { dash: [5, 5], width: 1.4 });
        circ(ctx, Pn, O, 3, K.s, { dash: [5, 5], width: 1.4 });
        circ(ctx, Pn, O, 2.25, K.s, { dash: [2, 5], width: 1.4 });
        arr(ctx, Pn, O, [2.4, 1.8], C.BLUE_D, { width: 2.6 });
        arr(ctx, Pn, O, [-1.8, -1.35], C.BLUE_D, { width: 2.6 });
        arr(ctx, Pn, O, [1.2, 0.9], K.v, { width: 3.4 });
        tx(ctx, 'v', Pn.X(1.2) - 4, Pn.Y(0.9) - 14, { size: 16, color: K.v });
        tx(ctx, '2v', Pn.X(2.4) + 6, Pn.Y(1.8) - 8, { size: 16, color: C.BLUE_D, align: 'left' });
        tx(ctx, '-1.5v', Pn.X(-1.8) - 6, Pn.Y(-1.35) + 12, { size: 16, color: C.BLUE_D, align: 'right' });
        tx(ctx, 'r = 1.5', Pn.X(0.1), Pn.Y(-1.5) + 14, { size: 14, color: K.s, align: 'left' });
        tx(ctx, 'r = 2.25', Pn.X(0.6), Pn.Y(-2.25) + 2, { size: 14, color: K.s, align: 'left' });
        tx(ctx, 'r = 3', Pn.X(-0.4), Pn.Y(-3) - 12, { size: 14, color: K.s, align: 'right' });
        head(ctx, '6.7-6.9: ||v|| = √⟨v, v⟩', cx, 82, K.s);
        tx(ctx, 'work with ||v||^{2} = ⟨v, v⟩: no square roots', cx, 112, { size: 14.5, font: 'sans', color: C.GREY_A });
        rows(ctx, [['||λv||^{2} = ⟨λv, λv⟩', C.GREY_A], ['= λ conj(λ) ⟨v, v⟩', C.GREY_A], ['= |λ|^{2} ||v||^{2}', K.s]], cx, 150, { lh: 30 });
        tx(ctx, 'take square roots:  ||λv|| = |λ| ||v||', cx, 248, { size: 15.5, color: K.s });
        tx(ctx, '||v||^{2} = 1.44 + 0.81 = 2.25,  ||v|| = 1.5', cx, 292, { size: 15, color: K.v });
        tx(ctx, '||2v|| = 2 · 1.5 = 3,  ||-1.5v|| = 1.5 · 1.5 = 2.25', cx, 322, { size: 15, color: C.BLUE_D });
        tx(ctx, '6.9(a):  ||v|| = 0 ⇔ ⟨v, v⟩ = 0 ⇔ v = 0', cx, 366, { size: 15, color: C.GREY_A });
      });
      // ---- step 4: conventions
      fade(ctx, W(p, 4), () => {
        head(ctx, 'over R the inner product is symmetric', 250, 74, C.GREY_A);
        Pa.draw(ctx);
        ang(ctx, Pa, O, Math.atan2(1, 3), Math.atan2(2, 1), 62, K.s);
        arr(ctx, Pa, O, [3, 1], K.v, { width: 3 });
        arr(ctx, Pa, O, [1, 2], K.w, { width: 3 });
        tx(ctx, 'u = (3, 1)', Pa.X(3) + 4, Pa.Y(1) + 34, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'v = (1, 2)', Pa.X(1) + 10, Pa.Y(2), { size: 15, color: K.w, align: 'left' });
        tx(ctx, '45°', Pa.X(0) + 74, Pa.Y(0) - 50, { size: 15, color: K.s });
        tx(ctx, '⟨u, v⟩ = 3 · 1 + 1 · 2 = 5 = ⟨v, u⟩', 250, 420, { size: 15.5, color: K.s });
        tx(ctx, '= ||u|| ||v|| cos 45° = √10 √5 / √2', 250, 448, { size: 15, color: K.s });
        head(ctx, 'two conventions for scalars', cx, 82, K.hi);
        const c1 = 608, c2 = 818;
        head(ctx, 'Axler (math)', c1, 120, K.v); head(ctx, 'Dirac (physics)', c2, 120, K.w);
        rows(ctx, [['⟨λu, v⟩ = λ⟨u, v⟩', K.v], ['⟨u, λv⟩ = conj(λ)⟨u, v⟩', K.v], ['linear in slot 1', K.v, 14, 'sans']], c1, 156, { lh: 32 });
        rows(ctx, [['⟨λu|v⟩ = conj(λ)⟨u|v⟩', K.w], ['⟨u|λv⟩ = λ⟨u|v⟩', K.w], ['linear in slot 2', K.w, 14, 'sans']], c2, 156, { lh: 32 });
        seg(ctx, cx, 104, cx, 236, C.GREY_D, { width: 1.2 });
        tx(ctx, 'over F = R:  conj(λ) = λ', cx, 284, { size: 16, color: K.s });
        tx(ctx, '⟨u, v⟩ = ⟨v, u⟩', cx, 316, { size: 16, color: K.s });
        sans(ctx, 'symmetric and linear in both slots', cx, 344, K.s);
        sans(ctx, 'the two conventions agree on real spaces', cx, 380, C.GREY_B);
      });
    }, { st: 0 });
    const n = F.note(s, 'Setting ⟨w, z⟩ = sum w_{k} conj(z_{k}) makes ⟨z, z⟩ = sum |z_{k}|^{2} ≥ 0 real, so ‖z‖ = √(⟨z, z⟩) makes sense.');
    s.step('6.1-6.2 Why complex spaces conjugate slot 2: on C<sup>n</sup>, z<sub>1</sub><sup>2</sup> + ⋯ + z<sub>n</sub><sup>2</sup> can be negative or nonreal, so it cannot serve as a squared length.', t => {
      F.say(t, n, 'Setting ⟨w, z⟩ = sum w_{k} conj(z_{k}) makes ⟨z, z⟩ = sum |z_{k}|^{2} ≥ 0 real, so ‖z‖ = √(⟨z, z⟩) makes sense.');
    });
    s.step('6.3 Five inner product models: Euclidean F<sup>n</sup> (a), positive weights c<sub>k</sub> &gt; 0 (b), the L<sup>2</sup> integral ∫<sub>−1</sub><sup>1</sup> fg on continuous real functions (c), and two on P(R) (d, e).', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, "Plus (d) p(0)q(0) + ∫_{−1}^{1} p'q′ on P(R), where the p(0)q(0) term gives nonzero constants a positive norm.");
    });
    s.step('6.6 Conjugate-linearity in second slot: ⟨u, λ v⟩ = conj(⟨λ v, u⟩) = conj(λ) conj(⟨v, u⟩) = conj(λ)⟨u, v⟩.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, "Also ⟨0, v⟩ = 0 because u ↦ ⟨u, v⟩ is a linear functional in V′, and then ⟨v, 0⟩ = conj(⟨0, v⟩) = 0.");
    });
    s.step('6.7-6.9 Norm squared principle: working with ‖v‖<sup>2</sup> = ⟨v, v⟩ avoids square roots in algebraic proofs about norms.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Proof of 6.9(b): ‖λ v‖^{2} = ⟨λ v, λ v⟩ = λ conj(λ)⟨v, v⟩ = |λ|^{2} ‖v‖^{2}.');
    });
    s.step('Note on conventions (Book p. 184): mathematicians put linearity in slot 1; physicists using Dirac notation put it in slot 2.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Over F = R, conjugation is the identity so ⟨u, v⟩ = ⟨v, u⟩ is symmetric and linear in both slots.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 6.10-6.13
  (function () {
    if (!document.getElementById('s-orthogonality-pythagorean-decomp-610-613')) return;
    const s = new Scene('#s-orthogonality-pythagorean-decomp-610-613');
    F.title(s, 'Sections 6.10-6.13: orthogonality, the Pythagorean theorem, and the split u = cv + w');
    const A = plane({ x: 50, y: 88, w: 400, h: 372, xr: [-2.2, 4.2], yr: [-0.8, 5] });
    const B = plane({ x: 50, y: 88, w: 400, h: 330, xr: [-1.0, 3.6], yr: [-0.6, 3.5] });
    const Pc = plane({ x: 60, y: 90, w: 380, h: 330, xr: [-1.5, 2.1], yr: [-1.5, 1.8] });
    const G6 = plane({ x: 560, y: 250, w: 300, h: 130, xr: [0, 1.4], yr: [-8.5, 6.5], equal: false, grid: false, ticks: { x: [0.6, 1.2] } });
    const cx = 710, O = [0, 0];
    const L = F.layer(s, (ctx, p) => {
      LP(ctx, null, C.GREY_D); RP(ctx, null, C.GREY_D);
      // ---- step 0: right angles
      fade(ctx, W(p, 0), () => {
        head(ctx, 'u ⊥ v in R^{2}', 250, 74, C.GREY_A);
        A.draw(ctx);
        arr(ctx, A, O, [1, 2], C.GREY_C, { width: 2, dash: [6, 4] });
        ang(ctx, A, O, Math.atan2(1, 3), Math.atan2(2, 1), 44, C.GREY_B);
        tx(ctx, 'v′ = (1, 2):  45°', A.X(1) + 8, A.Y(2) - 8, { size: 14.5, color: C.GREY_B, align: 'left' });
        arr(ctx, A, O, [3, 1], K.v, { width: 3.2 });
        arr(ctx, A, O, [-1, 3], K.w, { width: 3.2 });
        raP(ctx, A, O, [3, 1], [-1, 3], 16);
        tx(ctx, 'u = (3, 1)', A.X(3.1), A.Y(0.35), { size: 15.5, color: K.v, align: 'right' });
        tx(ctx, 'v = (-1, 3)', A.X(-1) - 6, A.Y(3) - 12, { size: 15.5, color: K.w });
        dot(ctx, A.X(0), A.Y(0), K.hi, 5);
        tx(ctx, '0', A.X(0) - 10, A.Y(0) + 14, { size: 15, color: K.hi });
        tx(ctx, '⟨u, v⟩ = 3 · (-1) + 1 · 3 = 0', 250, 446, { size: 15.5, color: K.hi });
        head(ctx, '6.10: orthogonal means ⟨u, v⟩ = 0', cx, 82, K.hi);
        tx(ctx, 'on R^{2}:  ⟨u, v⟩ = ||u|| ||v|| cos θ', cx, 118, { size: 16, color: C.GREY_A });
        tx(ctx, 'u = (3, 1), v = (-1, 3):  ⟨u, v⟩ = 0,  θ = 90°', cx, 154, { size: 15, color: K.w });
        tx(ctx, 'u = (3, 1), v′ = (1, 2):  cos θ = 5 / (√10 √5)', cx, 186, { size: 15, color: C.GREY_B });
        tx(ctx, '= 1/√2,  θ = 45°', cx, 212, { size: 15, color: C.GREY_B });
        tx(ctx, '⟨u, v⟩ = 0 ⇔ ⟨v, u⟩ = conj(⟨u, v⟩) = 0', cx, 252, { size: 15, color: C.GREY_A });
        head(ctx, '6.11: the vector 0', cx, 298, K.hi);
        tx(ctx, '(a) ⟨0, v⟩ = 0: 0 is orthogonal to every v', cx, 332, { size: 15, color: C.GREY_A });
        tx(ctx, '(b) v ⊥ v means ⟨v, v⟩ = 0, so v = 0', cx, 364, { size: 15, color: C.GREY_A });
        sans(ctx, 'definiteness: 0 is the only vector orthogonal to itself', cx, 396, K.s);
      });
      // ---- step 1: Pythagoras
      fade(ctx, W(p, 1), () => {
        head(ctx, 'right triangle with legs u and v', 250, 74, C.GREY_A);
        A.draw(ctx);
        poly(ctx, [O, [3, 1], [2, 4]].map(q => [A.X(q[0]), A.Y(q[1])]), K.s, 0.12);
        arr(ctx, A, O, [3, 1], K.v, { width: 3.2 });
        arr(ctx, A, [3, 1], [2, 4], K.w, { width: 3.2 });
        arr(ctx, A, O, [2, 4], C.WHITE, { width: 3 });
        raP(ctx, A, [3, 1], [-3, -1], [-1, 3], 16);
        tx(ctx, 'u', A.X(1.5) + 4, A.Y(0.5) + 16, { size: 16, color: K.v });
        tx(ctx, 'v', A.X(2.5) + 14, A.Y(2.5), { size: 16, color: K.w });
        tx(ctx, 'u + v = (2, 4)', A.X(1) - 10, A.Y(2) - 4, { size: 15.5, color: C.WHITE, align: 'right' });
        tx(ctx, '||u||^{2} = 10,  ||v||^{2} = 10,  ||u + v||^{2} = 20', 250, 446, { size: 15, color: K.s });
        head(ctx, '6.12: Pythagoras in any inner product space', cx, 82, K.s);
        rows(ctx, [['||u + v||^{2} = ⟨u + v, u + v⟩', C.GREY_A], ['= ⟨u, u⟩ + ⟨u, v⟩ + ⟨v, u⟩ + ⟨v, v⟩', C.GREY_A]], cx, 118, { lh: 30 });
        tx(ctx, '= ||u||^{2}', 612, 178, { size: 15.5, color: K.v, align: 'left' });
        tx(ctx, '+ 0 + 0', 690, 178, { size: 15.5, color: K.hi, align: 'left' });
        tx(ctx, '+ ||v||^{2}', 752, 178, { size: 15.5, color: K.w, align: 'left' });
        sans(ctx, 'the cross terms vanish because ⟨u, v⟩ = 0', cx, 208, K.hi);
        const x0 = 640, sc = 12;
        bar(ctx, x0, 262, 10, sc, K.v, '||u||^{2} = 10');
        bar(ctx, x0 + 10 * sc, 262, 10, sc, K.w, null);
        tx(ctx, '||v||^{2} = 10', x0 + 15 * sc, 288, { size: 14.5, color: K.w });
        bar(ctx, x0, 322, 20, sc, C.WHITE, '||u + v||^{2} = 20', { alpha: 0.55 });
        sans(ctx, 'same proof for polynomials, functions, F^{n}', cx, 380, C.GREY_B);
      });
      // ---- step 2: a complex warning
      fade(ctx, W(p, 2), () => {
        head(ctx, 'C^{1} drawn as the plane: u = 1, v = i', 250, 74, C.GREY_A);
        Pc.draw(ctx);
        sans(ctx, 'Re', Pc.X(2.05), Pc.Y(0) - 12, C.GREY_C, { align: 'right' });
        sans(ctx, 'Im', Pc.X(0) + 8, Pc.Y(1.72), C.GREY_C, { align: 'left' });
        seg(ctx, Pc.X(1), Pc.Y(0), Pc.X(1), Pc.Y(1), C.GREY_C, { dash: [4, 4], width: 1.4 });
        seg(ctx, Pc.X(0), Pc.Y(1), Pc.X(1), Pc.Y(1), C.GREY_C, { dash: [4, 4], width: 1.4 });
        arr(ctx, Pc, O, [1, 1], C.WHITE, { width: 2.8 });
        arr(ctx, Pc, O, [1, 0], K.v, { width: 3.2 });
        arr(ctx, Pc, O, [0, 1], K.w, { width: 3.2 });
        tx(ctx, 'u = 1', Pc.X(1) + 4, Pc.Y(0) + 18, { size: 15.5, color: K.v });
        tx(ctx, 'v = i = i · u', Pc.X(0) - 8, Pc.Y(1) - 2, { size: 15.5, color: K.w, align: 'right' });
        tx(ctx, 'u + v = 1 + i', Pc.X(1) + 8, Pc.Y(1) - 10, { size: 15.5, color: C.WHITE, align: 'left' });
        dot(ctx, Pc.X(0), Pc.Y(-1), K.bad, 6);
        tx(ctx, '⟨u, v⟩ = 1 · conj(i) = -i', Pc.X(0) + 12, Pc.Y(-1), { size: 15.5, color: K.bad, align: 'left' });
        sans(ctx, 'the picture looks like a right angle, yet v is a multiple of u', 250, 444, K.bad, { size: 13.5 });
        head(ctx, 'Caution over F = C', cx, 82, K.bad);
        tx(ctx, '||u + v||^{2} = ||u||^{2} + ||v||^{2} + 2 Re⟨u, v⟩', cx, 120, { size: 15.5, color: C.GREY_A });
        tx(ctx, 'Pythagoras holds ⇔ Re⟨u, v⟩ = 0', cx, 154, { size: 15.5, color: C.GREY_A });
        tx(ctx, '|1 + i|^{2} = 2 = 1 + 1', cx, 204, { size: 16, color: K.s });
        tx(ctx, '⟨1, i⟩ = conj(i) = -i ≠ 0', cx, 236, { size: 16, color: K.bad });
        tx(ctx, 'Re⟨1, i⟩ = 0 but Im⟨1, i⟩ = -1', cx, 268, { size: 15.5, color: C.GREY_A });
        sans(ctx, 'over C the converse of 6.12 fails;', cx, 318, C.GREY_B);
        sans(ctx, 'over R, Re⟨u, v⟩ = ⟨u, v⟩ and it holds', cx, 342, C.GREY_B);
      });
      // ---- steps 3-4: the decomposition u = cv + w with u = (1, 3), v = (3, 1)
      fade(ctx, G(p, 3), () => {
        const c = p.c, cv = [3 * c, c], u = [1, 3], last = G(p, 4);
        head(ctx, last > 0.5 ? 'u = cv + w with w ⊥ v' : 'slide cv along span(v)', 250, 74, C.GREY_A);
        B.draw(ctx);
        line(ctx, B, O, [3, 1], K.U, { width: 2.4 });
        tx(ctx, 'span(v)', B.X(-0.95), B.Y(-0.32) + 16, { size: 14.5, color: K.U, align: 'left' });
        arr(ctx, B, O, [3, 1], K.w, { width: 2.6 });
        arr(ctx, B, O, u, K.v, { width: 3.2 });
        tx(ctx, 'u = (1, 3)', B.X(1) + 8, B.Y(3) - 6, { size: 15.5, color: K.v, align: 'left' });
        tx(ctx, 'v = (3, 1)', B.X(3) + 2, B.Y(1) + 22, { size: 15.5, color: K.w, align: 'right' });
        arr(ctx, B, O, cv, K.s, { width: 3.6 });
        dot(ctx, B.X(cv[0]), B.Y(cv[1]), K.s, 5);
        arr(ctx, B, cv, u, K.r, { width: 2.6, dash: [7, 5] });
        tx(ctx, 'cv', B.X(cv[0]) + 6, B.Y(cv[1]) + 18, { size: 15.5, color: K.s });
        tx(ctx, last > 0.5 ? 'w' : 'u - cv', B.X((cv[0] + 1) / 2) - 10, B.Y((cv[1] + 3) / 2), { size: 15.5, color: K.r, align: 'right' });
        fade(ctx, last, () => {
          raP(ctx, B, cv, [3, 1], [-0.8, 2.4], 15);
          arr(ctx, B, O, [-0.8, 2.4], K.r, { width: 2.4 });
          tx(ctx, 'w', B.X(-0.4) - 8, B.Y(1.2), { size: 16, color: K.r, align: 'right' });
        });
        const gc = 6 - 10 * c;
        tx(ctx, `c = ${c.toFixed(2)}:  ⟨u - cv, v⟩ = ${gc.toFixed(2)}`, 250, 446, { size: 15.5, color: Math.abs(gc) < 0.05 ? K.s : K.r });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, '6.13: choose c with ⟨u - cv, v⟩ = 0', cx, 82, K.hi);
        tx(ctx, '⟨u - cv, v⟩ = ⟨u, v⟩ - c||v||^{2}', cx, 118, { size: 16, color: C.GREY_A });
        tx(ctx, 'here ⟨u, v⟩ = 3 + 3 = 6,  ||v||^{2} = 10', cx, 150, { size: 15, color: C.GREY_B });
        tx(ctx, '⟨u - cv, v⟩ = 6 - 10c', cx, 182, { size: 16, color: K.r });
        G6.draw(ctx);
        sans(ctx, 'c', G6.X(1.4) + 10, G6.Y(0), C.GREY_C);
        seg(ctx, G6.X(0), G6.Y(6), G6.X(1.4), G6.Y(-8), K.r, { width: 2.4 });
        dot(ctx, G6.X(p.c), G6.Y(6 - 10 * p.c), K.r, 6);
        dot(ctx, G6.X(0.6), G6.Y(0), K.s, 5, { hollow: true });
        tx(ctx, '0 = 6 - 10c  ⇒  c = ⟨u, v⟩ / ||v||^{2} = 0.6', cx, 410, { size: 15.5, color: K.s });
        sans(ctx, 'slot order matters over C: ⟨u, v⟩, not ⟨v, u⟩', cx, 440, C.GREY_B);
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, '6.13 verified', cx, 82, K.s);
        tx(ctx, 'cv = 0.6 (3, 1) = (1.8, 0.6)', cx, 118, { size: 16, color: K.s });
        tx(ctx, 'w = u - cv = (-0.8, 2.4)', cx, 150, { size: 16, color: K.r });
        tx(ctx, '⟨w, v⟩ = -2.4 + 2.4 = 0', cx, 182, { size: 16, color: K.hi });
        tx(ctx, 'in general:  ⟨w, v⟩ = ⟨u, v⟩ - (⟨u, v⟩/||v||^{2})⟨v, v⟩ = 0', cx, 222, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'and Pythagoras on cv ⊥ w:', cx, 266, { size: 14.5, font: 'sans', color: C.GREY_B });
        const x0 = 600, sc = 22;
        bar(ctx, x0, 304, 3.6, sc, K.s, null); bar(ctx, x0 + 3.6 * sc, 304, 6.4, sc, K.r, null);
        tx(ctx, '||cv||^{2} = 3.6', x0 + 1.8 * sc, 330, { size: 14.5, color: K.s });
        tx(ctx, '||w||^{2} = 6.4', x0 + 6.8 * sc, 330, { size: 14.5, color: K.r });
        bar(ctx, x0, 364, 10, sc, K.v, null);
        tx(ctx, '||u||^{2} = 10', x0 + 5 * sc, 390, { size: 14.5, color: K.v });
        sans(ctx, 'this split drives 6.14 and 6.17', cx, 432, C.GREY_B);
      });
    }, { st: 0, c: 1.3 });
    const n = F.note(s, '0 is orthogonal to every vector (6.11a), and by definiteness 0 is the only vector orthogonal to itself (6.11b).');
    s.step('6.10-6.11 Orthogonal means right-angled (Greek orthogonios): in R<sup>2</sup>, ⟨u, v⟩ = ‖u‖ ‖v‖ cos(θ), so nonzero u, v are orthogonal exactly when θ is a right angle.', t => {
      F.say(t, n, '0 is orthogonal to every vector (6.11a), and by definiteness 0 is the only vector orthogonal to itself (6.11b).');
    });
    s.step('6.12 Algebraic proof of Pythagoras in any inner product space (polynomials, functions, F<sup>n</sup>): expand ‖u + v‖<sup>2</sup> and use ⟨u, v⟩ = 0.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, '‖u + v‖^{2} = ⟨u+v, u+v⟩ = ⟨u,u⟩ + ⟨u,v⟩ + ⟨v,u⟩ + ⟨v,v⟩ = ‖u‖^{2} + 0 + 0 + ‖v‖^{2}.');
    });
    s.step('Caution over F = C: ‖u + v‖<sup>2</sup> = ‖u‖<sup>2</sup> + ‖v‖<sup>2</sup> holds iff Re⟨u, v⟩ = 0, which does not force ⟨u, v⟩ = 0.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'For example in C^{1}, u = 1 and v = i satisfy |1 + i|^{2} = 2 = 1 + 1 even though ⟨1, i⟩ = conj(i) = −i ≠ 0.');
    });
    s.step('6.13 Discovering the projection scalar c for v ≠ 0: write u = cv + (u − cv) and demand ⟨u − cv, v⟩ = 0.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      t.to(L, { c: 0.6 }, { dur: 1.8, delay: 0.6 });
      F.say(t, n, '0 = ⟨u, v⟩ − c ‖v‖^{2} uniquely forces c = ⟨u, v⟩ / ‖v‖^{2} (note the slot order: u first, v second).');
    });
    s.step('6.13 Verification: setting w = u − (⟨u, v⟩/‖v‖<sup>2</sup>)v gives u = cv + w and ⟨w, v⟩ = ⟨u, v⟩ − (⟨u, v⟩/‖v‖<sup>2</sup>)⟨v, v⟩ = 0.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'This single rank-1 orthogonal split drives Cauchy-Schwarz (6.14) and, through it, the triangle inequality (6.17).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 6.14-6.16
  (function () {
    if (!document.getElementById('s-cauchy-schwarz-pythagorean-proof-614-616')) return;
    const s = new Scene('#s-cauchy-schwarz-pythagorean-proof-614-616');
    F.title(s, 'Sections 6.14-6.16: Cauchy-Schwarz from one right triangle, u = cv + w');
    const A = plane({ x: 50, y: 88, w: 400, h: 340, xr: [-1.1, 3.7], yr: [-0.5, 3.5] });
    const Pg = plane({ x: 70, y: 262, w: 360, h: 170, xr: [-1.15, 1.15], yr: [-0.15, 1.2], equal: false, ticks: { x: [-1, 1] } });
    const cx = 710, O = [0, 0], th0 = Math.atan2(3, 1), thv = Math.atan2(1, 3), R = Math.sqrt(10);
    const L = F.layer(s, (ctx, p) => {
      LP(ctx, null, C.GREY_D); RP(ctx, null, C.GREY_D);
      // u rotates toward v in step 3
      const th = lerp(th0, thv, p.rot), u = [R * Math.cos(th), R * Math.sin(th)];
      const ip = 3 * u[0] + u[1], c = ip / 10, cv = [3 * c, c], w = [u[0] - cv[0], u[1] - cv[1]], w2 = w[0] * w[0] + w[1] * w[1];
      fade(ctx, 1 - G(p, 4), () => {
        head(ctx, p.st < 0.5 ? 'u = (1, 3), v = (3, 1):  u = cv + w' : 'right triangle: legs cv and w', 250, 74, C.GREY_A);
        A.draw(ctx);
        line(ctx, A, O, [3, 1], K.U, { width: 2.2 });
        tx(ctx, 'span(v)', A.X(-1.05), A.Y(-0.35) + 16, { size: 14.5, color: K.U, align: 'left' });
        fade(ctx, 0.35 + 0.65 * G(p, 1) * (1 - W(p, 2) * 0.5), () => poly(ctx, [O, cv, u].map(q => [A.X(q[0]), A.Y(q[1])]), K.s, 0.14));
        arr(ctx, A, O, [3, 1], K.w, { width: 2.4 });
        tx(ctx, 'v', A.X(3) + 10, A.Y(1) + 6, { size: 16, color: K.w, align: 'left' });
        if (w2 > 0.004) {
          arr(ctx, A, cv, u, K.r, { width: 2.8, dash: W(p, 2) > 0.5 ? [4, 5] : [] });
          raP(ctx, A, cv, [3, 1], w, 14);
          tx(ctx, 'w', A.X((cv[0] + u[0]) / 2) + 10, A.Y((cv[1] + u[1]) / 2), { size: 16, color: K.r, align: 'left' });
        }
        arr(ctx, A, O, cv, K.s, { width: 3.6 });
        arr(ctx, A, O, u, K.v, { width: 3 });
        tx(ctx, 'cv', A.X(cv[0] / 2) + 4, A.Y(cv[1] / 2) + 18, { size: 16, color: K.s });
        tx(ctx, 'u', A.X(u[0] / 2) - 12, A.Y(u[1] / 2) - 4, { size: 16, color: K.v, align: 'right' });
        fade(ctx, W(p, 1) + W(p, 2), () => {
          tx(ctx, '||u||^{2} = 10', A.X(0.2) - 6, A.Y(2.6), { size: 15, color: K.v, align: 'right' });
          tx(ctx, '||w||^{2} = 6.4', A.X(1.9), A.Y(2.4), { size: 15, color: K.r, align: 'left' });
          tx(ctx, '||cv||^{2} = 3.6', A.X(1.8), A.Y(0) + 26, { size: 15, color: K.s });
        });
        fade(ctx, W(p, 3), () => {
          ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.setLineDash([3, 5]);
          ctx.beginPath(); ctx.arc(A.X(0), A.Y(0), R * A.k, -th0, -thv); ctx.stroke(); ctx.restore();
          sans(ctx, 'u turns on the circle ||u|| = √10 until w = 0', 250, 452, K.hi);
        });
        fade(ctx, 1 - W(p, 3), () => tx(ctx, 'c = ⟨u, v⟩/||v||^{2} = 6/10,  cv = (1.8, 0.6),  w = (-0.8, 2.4)', 250, 452, { size: 14, color: C.GREY_A }));
      });
      // ---- right panel
      fade(ctx, W(p, 0), () => {
        head(ctx, '6.14: the case v = 0 first', cx, 82, K.hi);
        const ox = 600, oy = 200;
        vec(ctx, ox, oy, ox + 50, oy - 80, K.v, { width: 3 });
        tx(ctx, 'u', ox + 58, oy - 82, { size: 16, color: K.v, align: 'left' });
        dot(ctx, ox, oy, K.w, 6);
        tx(ctx, 'v = 0', ox - 10, oy + 4, { size: 15, color: K.w, align: 'right' });
        rows(ctx, [['|⟨u, 0⟩| = 0', C.GREY_A], ['||u|| ||0|| = 0', C.GREY_A], ['equality, and 0 = 0 · u', K.s]], 770, 132, { lh: 30 });
        head(ctx, 'then v ≠ 0: split u by 6.13', cx, 262, K.hi);
        tx(ctx, 'u = cv + w,  c = ⟨u, v⟩/||v||^{2},  ⟨w, v⟩ = 0', cx, 298, { size: 15, color: C.GREY_A });
        tx(ctx, 'example u = (1, 3), v = (3, 1):', cx, 340, { size: 14.5, font: 'sans', color: C.GREY_B });
        tx(ctx, '⟨u, v⟩ = 6,  ||v||^{2} = 10,  c = 0.6', cx, 370, { size: 15, color: K.s });
        tx(ctx, 'cv = (1.8, 0.6),  w = (-0.8, 2.4)', cx, 400, { size: 15, color: K.r });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, '6.15: Pythagoras on cv ⊥ w', cx, 82, K.s);
        rows(ctx, [['||u||^{2} = ||cv||^{2} + ||w||^{2}', C.GREY_A], ['= |c|^{2} ||v||^{2} + ||w||^{2}', C.GREY_A],
          ['= (|⟨u, v⟩|^{2}/||v||^{4}) ||v||^{2} + ||w||^{2}', C.GREY_A], ['= |⟨u, v⟩|^{2}/||v||^{2} + ||w||^{2}', K.s]], cx, 120, { lh: 32 });
        tx(ctx, '6.9(b) gives ||cv|| = |c| ||v||', cx, 260, { size: 14.5, font: 'sans', color: C.GREY_B });
        tx(ctx, '10 = 36/10 + 6.4', cx, 310, { size: 18, color: K.hi });
        sans(ctx, 'the whole proof is this one right triangle', cx, 360, C.GREY_B);
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, '6.15: drop ||w||^{2} ≥ 0', cx, 82, K.s);
        const x0 = 560, sc = 30;
        bar(ctx, x0, 124, 3.6, sc, K.s, null); bar(ctx, x0 + 3.6 * sc, 124, 6.4, sc, K.r, null, { alpha: 0.35 });
        tx(ctx, '|⟨u, v⟩|^{2}/||v||^{2} = 3.6', x0, 150, { size: 14.5, color: K.s, align: 'left' });
        tx(ctx, '||w||^{2} = 6.4', x0 + 10 * sc, 150, { size: 14.5, color: K.r, align: 'right' });
        seg(ctx, x0, 172, x0 + 10 * sc, 172, K.v, { width: 3 });
        tx(ctx, '||u||^{2} = 10', x0 + 5 * sc, 188, { size: 14.5, color: K.v });
        rows(ctx, [['|⟨u, v⟩|^{2}/||v||^{2} ≤ ||u||^{2}', C.GREY_A], ['|⟨u, v⟩|^{2} ≤ ||u||^{2} ||v||^{2}', C.GREY_A], ['|⟨u, v⟩| ≤ ||u|| ||v||', K.s, 17]], cx, 236, { lh: 34 });
        tx(ctx, '6 ≤ √10 · √10 = 10', cx, 350, { size: 16, color: K.hi });
        sans(ctx, 'no discriminant; the same over R and over C', cx, 396, C.GREY_B);
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, '6.14: equality ⇔ w = 0', cx, 82, K.hi);
        tx(ctx, `|⟨u, v⟩| = ${Math.abs(ip).toFixed(2)}`, 640, 124, { size: 16, color: K.s });
        tx(ctx, '||u|| ||v|| = 10', 800, 124, { size: 16, color: K.v });
        const x0 = 560, sc = 30;
        bar(ctx, x0, 168, w2, sc, K.r, null);
        seg(ctx, x0, 156, x0, 180, C.GREY_C, { width: 1.2 });
        tx(ctx, `||w||^{2} = ${w2.toFixed(2)}`, x0 + 6 * sc + 14, 168, { size: 15, color: K.r, align: 'left' });
        rows(ctx, [['||w||^{2} = 0 ⇔ w = 0  (6.9a)', C.GREY_A], ['⇔ u = cv  (or v = 0 = 0 · u)', C.GREY_A], ['⇔ u, v is linearly dependent', K.s]], cx, 236, { lh: 32 });
        sans(ctx, 'at the end u = v = (3, 1): |⟨u, v⟩| = 10', cx, 360, K.hi);
      });
      // ---- step 4: the two classical special cases
      fade(ctx, G(p, 4), () => {
        head(ctx, 'Cauchy 1821 in R^{3} and Schwarz on [-1, 1]', 250, 74, C.GREY_A);
        tx(ctx, 'x', 84, 116, { size: 16, color: K.v, align: 'right' });
        slots(ctx, 96, 98, ['1', '2', '3'], { cw: 44, ch: 34, gap: 6, color: K.v });
        tx(ctx, 'y', 84, 160, { size: 16, color: K.w, align: 'right' });
        slots(ctx, 96, 142, ['4', '5', '6'], { cw: 44, ch: 34, gap: 6, color: K.w });
        tx(ctx, 'x_{k}y_{k}', 84, 204, { size: 15, color: K.s, align: 'right' });
        slots(ctx, 96, 186, ['4', '10', '18'], { cw: 44, ch: 34, gap: 6, color: K.s });
        rows(ctx, [['Σ x_{k}y_{k} = 32', K.s], ['Σ x_{k}^{2} = 14', K.v], ['Σ y_{k}^{2} = 77', K.w]], 340, 116, { lh: 30 });
        Pg.draw(ctx);
        curve(ctx, Pg, () => 1, -1, 1, K.v, { width: 2.6 });
        area(ctx, Pg, x => x * x, -1, 1, K.s, K.bad, 0.22);
        curve(ctx, Pg, x => x * x, -1, 1, K.w, { width: 2.6 });
        tx(ctx, 'f = 1', Pg.X(-0.95), Pg.Y(1) - 12, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'g = x^{2}', Pg.X(0.62), Pg.Y(0.38) - 12, { size: 15, color: K.w, align: 'right' });
        tx(ctx, 'shaded area ∫ fg = 2/3', Pg.X(-0.5), Pg.Y(0.62), { size: 14.5, color: K.s });
        head(ctx, '6.16: two instant special cases', cx, 82, K.s);
        tx(ctx, '(Σ x_{k}y_{k})^{2} ≤ (Σ x_{k}^{2})(Σ y_{k}^{2})', cx, 120, { size: 16, color: C.GREY_A });
        tx(ctx, '32^{2} = 1024 ≤ 14 · 77 = 1078', cx, 154, { size: 16, color: K.s });
        tx(ctx, '(∫_{-1}^{1} fg)^{2} ≤ (∫_{-1}^{1} f^{2})(∫_{-1}^{1} g^{2})', cx, 222, { size: 16, color: C.GREY_A });
        tx(ctx, '(2/3)^{2} = 4/9 ≈ 0.44 ≤ 2 · (2/5) = 0.8', cx, 258, { size: 16, color: K.s });
        sans(ctx, 'R^{n} with the dot product, and continuous real', cx, 316, C.GREY_B);
        sans(ctx, 'functions with 6.3(c): one theorem, two classics', cx, 340, C.GREY_B);
        sans(ctx, 'equality in both only for dependent pairs', cx, 384, K.hi);
      });
    }, { st: 0, rot: 0 });
    const n = F.note(s, 'Now assume v ≠ 0 and write u = (⟨u, v⟩/‖v‖^{2})v + w with ⟨w, v⟩ = 0 by 6.13.');
    s.step('6.14 Handle v = 0 first: both |⟨u, 0⟩| and ‖u‖ ‖0‖ equal 0 (and 0 = 0·u is a scalar multiple of u), so equality holds.', t => {
      F.say(t, n, 'Now assume v ≠ 0 and write u = (⟨u, v⟩/‖v‖^{2})v + w with ⟨w, v⟩ = 0 by 6.13.');
    });
    s.step('6.15 Since cv and w are orthogonal, apply Pythagoras (6.12) and norm homogeneity (6.9b):', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, '‖u‖^{2} = ‖(⟨u,v⟩/‖v‖^{2})v‖^{2} + ‖w‖^{2} = (|⟨u,v⟩|^{2} / ‖v‖^{4})‖v‖^{2} + ‖w‖^{2} = |⟨u,v⟩|^{2}/‖v‖^{2} + ‖w‖^{2}.');
    });
    s.step('6.15 Drop ‖w‖<sup>2</sup> ≥ 0, multiply by ‖v‖<sup>2</sup>, and take square roots: |⟨u, v⟩| ≤ ‖u‖ ‖v‖.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'No discriminants or quadratic-polynomial tricks are required, and the proof works the same over R and over C.');
    });
    s.step('6.14 Exact equality criterion: equality holds in 6.15 iff ‖w‖<sup>2</sup> = 0 iff w = 0 (6.9a)', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      t.to(L, { rot: 1 }, { dur: 2, delay: 0.6 });
      F.say(t, n, 'And w = 0 iff u = cv (or v = 0 = 0·u), i.e. iff u, v is linearly dependent.');
    });
    s.step('6.16 Instant special cases: (sum x<sub>k</sub> y<sub>k</sub>)<sup>2</sup> ≤ (sum x<sub>k</sub><sup>2</sup>)(sum y<sub>k</sub><sup>2</sup>) on R<sup>n</sup> (Cauchy 1821)', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'And (∫_{−1}^{1} fg)^{2} ≤ (∫_{−1}^{1} f^{2})(∫_{−1}^{1} g^{2}) for continuous real f, g on [−1, 1] (Schwarz).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 6.17-6.21
  (function () {
    if (!document.getElementById('s-triangle-and-parallelogram-laws-617-621')) return;
    const s = new Scene('#s-triangle-and-parallelogram-laws-617-621');
    F.title(s, 'Sections 6.17-6.21: the triangle inequality, its equality case, and the parallelogram equality');
    const A = plane({ x: 50, y: 86, w: 400, h: 300, xr: [-0.4, 5.4], yr: [-1.3, 3.3] });
    const Pb = plane({ x: 80, y: 90, w: 340, h: 330, xr: [-1.6, 1.6], yr: [-1.55, 1.55] });
    const cx = 710, O = [0, 0], u = [3, 1], Ru = Math.sqrt(10), Rv = Math.sqrt(5);
    const thv0 = Math.atan2(2, 1), thu = Math.atan2(1, 3);
    const L = F.layer(s, (ctx, p) => {
      LP(ctx, null, C.GREY_D); RP(ctx, null, C.GREY_D);
      const th = lerp(thv0, thu, p.al), v = [Rv * Math.cos(th), Rv * Math.sin(th)], sum = [u[0] + v[0], u[1] + v[1]];
      const ip = u[0] * v[0] + u[1] * v[1], ns = Math.hypot(sum[0], sum[1]);
      fade(ctx, 1 - G(p, 4), () => {
        const par = W(p, 3);
        head(ctx, par > 0.5 ? 'the parallelogram on u and v' : 'u then v: the path and the shortcut u + v', 250, 74, C.GREY_A);
        A.draw(ctx);
        fade(ctx, par, () => {
          poly(ctx, [O, u, sum, v].map(q => [A.X(q[0]), A.Y(q[1])]), K.U, 0.1, { stroke: true, width: 1.2 });
          arr(ctx, A, O, v, K.w, { width: 2.6 });
          arr(ctx, A, v, u, K.hi, { width: 2.8 });
          tx(ctx, 'u - v = (2, -1)', A.X(2.4) + 6, A.Y(0) + 12, { size: 15, color: K.hi, align: 'left' });
        });
        fade(ctx, 1 - par, () => poly(ctx, [O, u, sum].map(q => [A.X(q[0]), A.Y(q[1])]), K.s, 0.1));
        arr(ctx, A, O, u, K.v, { width: 3.2 });
        arr(ctx, A, u, sum, K.w, { width: 3.2 });
        arr(ctx, A, O, sum, C.WHITE, { width: 3 });
        tx(ctx, 'u = (3, 1)', A.X(1.8), A.Y(0.6) + 20, { size: 15.5, color: K.v });
        tx(ctx, p.al > 0.98 ? 'v = 0.707u' : (p.al > 0.01 ? 'v' : 'v = (1, 2)'), A.X((u[0] + sum[0]) / 2) + 10, A.Y((u[1] + sum[1]) / 2) + 14, { size: 15.5, color: K.w, align: 'left' });
        tx(ctx, 'u + v', A.X(sum[0]) - 6, A.Y(sum[1]) - 12, { size: 15.5, color: C.WHITE, align: 'right' });
        // the path laid straight: ||u|| + ||v|| against ||u + v||
        fade(ctx, G(p, 1) * (1 - par), () => {
          const x0 = 150, sc = 48, y1 = 418, y2 = 446;
          seg(ctx, x0, y1, x0 + Ru * sc, y1, K.v, { width: 5 });
          seg(ctx, x0 + Ru * sc, y1, x0 + (Ru + Rv) * sc, y1, K.w, { width: 5 });
          seg(ctx, x0, y2, x0 + ns * sc, y2, C.WHITE, { width: 5 });
          sans(ctx, '||u|| + ||v||', x0 - 8, y1, K.w, { align: 'right', size: 13.5 });
          sans(ctx, '||u + v||', x0 - 8, y2, C.WHITE, { align: 'right', size: 13.5 });
          tx(ctx, (Ru + Rv).toFixed(2), x0 + (Ru + Rv) * sc + 8, y1, { size: 14, color: K.w, align: 'left' });
          tx(ctx, ns.toFixed(2), x0 + ns * sc + 8, y2, { size: 14, color: C.WHITE, align: 'left' });
        });
        fade(ctx, W(p, 0), () => tx(ctx, '||u + v||^{2} = 25,  ||u||^{2} = 10,  ||v||^{2} = 5', 250, 430, { size: 15, color: K.s }));
        fade(ctx, par, () => tx(ctx, '||u + v||^{2} = 25,   ||u - v||^{2} = 5', 250, 430, { size: 15, color: K.s }));
      });
      // ---- right panel
      fade(ctx, W(p, 0), () => {
        head(ctx, '6.17: expand the square', cx, 82, K.hi);
        rows(ctx, [['||u + v||^{2} = ⟨u + v, u + v⟩', C.GREY_A], ['= ||u||^{2} + ||v||^{2} + ⟨u, v⟩ + ⟨v, u⟩', C.GREY_A]], cx, 120, { lh: 32 });
        tx(ctx, '⟨u, v⟩ + ⟨v, u⟩ = ⟨u, v⟩ + conj(⟨u, v⟩) = 2 Re⟨u, v⟩', cx, 196, { size: 15, color: K.s });
        tx(ctx, '||u + v||^{2} = ||u||^{2} + ||v||^{2} + 2 Re⟨u, v⟩', cx, 236, { size: 16, color: C.WHITE });
        tx(ctx, 'u = (3, 1), v = (1, 2):  ⟨u, v⟩ = 5', cx, 290, { size: 15.5, color: C.GREY_B });
        tx(ctx, '25 = 10 + 5 + 2 · 5', cx, 326, { size: 18, color: K.hi });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, '6.18-6.19: two estimates', cx, 82, K.hi);
        tx(ctx, 'Re⟨u, v⟩ ≤ |⟨u, v⟩| ≤ ||u|| ||v||', cx, 120, { size: 16.5, color: C.GREY_A });
        tx(ctx, '5 ≤ 5 ≤ √10 √5 ≈ 7.07', cx, 152, { size: 16, color: K.s });
        rows(ctx, [['||u + v||^{2} ≤ ||u||^{2} + ||v||^{2} + 2||u|| ||v||', C.GREY_A], ['= (||u|| + ||v||)^{2}', C.GREY_A]], cx, 200, { lh: 32 });
        tx(ctx, '25 ≤ 29.14', cx, 280, { size: 16, color: K.s });
        tx(ctx, '||u + v|| ≤ ||u|| + ||v||', cx, 326, { size: 18, color: K.hi });
        tx(ctx, '5 ≤ 3.16 + 2.24 = 5.40', cx, 360, { size: 16, color: K.s });
        sans(ctx, 'the shortcut u + v is never longer than the path', cx, 404, C.GREY_B);
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, '6.20: when is the path straight?', cx, 82, K.hi);
        rows(ctx, [['equality ⇔ Re⟨u, v⟩ = |⟨u, v⟩| = ||u|| ||v||', C.GREY_A], ['⇔ ⟨u, v⟩ = ||u|| ||v||', C.GREY_A], ['⇔ v = cu (or u = cv) with c ≥ 0', K.s]], cx, 120, { lh: 32 });
        tx(ctx, `⟨u, v⟩ = ${ip.toFixed(2)},   ||u|| ||v|| = 7.07`, cx, 240, { size: 16, color: p.al > 0.98 ? K.s : K.r });
        tx(ctx, `||u + v|| = ${ns.toFixed(2)},   ||u|| + ||v|| = 5.40`, cx, 274, { size: 16, color: p.al > 0.98 ? K.s : K.r });
        sans(ctx, 'v turns onto the ray through u; then v = (1/√2)u', cx, 322, C.GREY_B);
        sans(ctx, 'with v = -u instead: ⟨u, v⟩ = -10 < 0, and', cx, 366, K.bad);
        sans(ctx, '||u + v|| = 0 < 2√10: a negative c is not enough', cx, 390, K.bad);
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, '6.21: the parallelogram equality', cx, 82, K.hi);
        tx(ctx, '||u + v||^{2} = ||u||^{2} + ||v||^{2} + 2 Re⟨u, v⟩', cx, 120, { size: 15.5, color: C.WHITE });
        tx(ctx, '||u - v||^{2} = ||u||^{2} + ||v||^{2} - 2 Re⟨u, v⟩', cx, 152, { size: 15.5, color: K.hi });
        seg(ctx, 540, 174, 880, 174, C.GREY_C, { width: 1.2 });
        tx(ctx, '||u + v||^{2} + ||u - v||^{2} = 2(||u||^{2} + ||v||^{2})', cx, 198, { size: 15.5, color: K.s });
        sans(ctx, 'diagonals squared  =  the four sides squared', cx, 232, C.GREY_B);
        tx(ctx, '25 + 5 = 30 = 2(10 + 5)', cx, 284, { size: 18, color: K.s });
        sans(ctx, 'the cross terms ±2 Re⟨u, v⟩ cancel', cx, 330, K.hi);
      });
      // ---- step 4: norms that fail 6.21
      fade(ctx, G(p, 4), () => {
        head(ctx, 'unit spheres of three norms on R^{2}', 250, 74, C.GREY_A);
        Pb.draw(ctx);
        poly(ctx, [[1, 0], [0, 1], [-1, 0], [0, -1]].map(q => [Pb.X(q[0]), Pb.Y(q[1])]), K.bad, 0.06, { stroke: true, width: 2.2 });
        poly(ctx, [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(q => [Pb.X(q[0]), Pb.Y(q[1])]), K.p, 0.04, { stroke: true, width: 2.2 });
        circ(ctx, Pb, O, 1, K.s, { width: 2.4 });
        arr(ctx, Pb, O, [1, 0], K.v, { width: 3 }); arr(ctx, Pb, O, [0, 1], K.w, { width: 3 });
        arr(ctx, Pb, O, [1, 1], C.WHITE, { width: 2.2 }); arr(ctx, Pb, O, [1, -1], K.hi, { width: 2.2 });
        tx(ctx, 'u', Pb.X(0.55), Pb.Y(0) + 14, { size: 15, color: K.v });
        tx(ctx, 'v', Pb.X(0) - 10, Pb.Y(0.55), { size: 15, color: K.w });
        tx(ctx, 'u + v', Pb.X(1) + 6, Pb.Y(1) - 10, { size: 15, color: C.WHITE, align: 'left' });
        tx(ctx, 'u - v', Pb.X(1) + 6, Pb.Y(-1) + 12, { size: 15, color: K.hi, align: 'left' });
        tx(ctx, 'p = 1', Pb.X(-0.62) - 4, Pb.Y(0.62) - 18, { size: 14.5, color: K.bad, align: 'right' });
        tx(ctx, 'p = 2', Pb.X(-0.6), Pb.Y(-0.85) + 4, { size: 14.5, color: K.s, align: 'right' });
        tx(ctx, 'max', Pb.X(-1) - 8, Pb.Y(-1.2), { size: 14.5, color: K.p, align: 'left' });
        head(ctx, 'test 6.21 with u = (1, 0), v = (0, 1)', cx, 82, K.hi);
        const c1 = 590, c2 = 720, c3 = 850;
        sans(ctx, 'norm', c1, 120, C.GREY_A); sans(ctx, '||u + v||^{2} + ||u - v||^{2}', c2, 120, C.GREY_A); sans(ctx, '2(||u||^{2} + ||v||^{2})', c3, 120, C.GREY_A);
        [['|x| + |y|', '4 + 4 = 8', '4', K.bad], ['√(x^{2} + y^{2})', '2 + 2 = 4', '4', K.s], ['max{|x|, |y|}', '1 + 1 = 2', '4', K.p]].forEach(([a, b, c, col], i) => {
          const y = 156 + i * 34;
          tx(ctx, a, c1, y, { size: 15, color: col }); tx(ctx, b, c2, y, { size: 15, color: col }); tx(ctx, c, c3, y, { size: 15, color: col });
        });
        sans(ctx, 'all three satisfy every norm property, triangle included,', cx, 284, C.GREY_A);
        sans(ctx, 'but only p = 2 passes the parallelogram test', cx, 308, K.s);
        sans(ctx, 'Jordan-von Neumann (6A.28): a norm comes from', cx, 356, K.hi);
        sans(ctx, 'an inner product exactly when 6.21 holds', cx, 380, K.hi);
      });
    }, { st: 0, al: 0 });
    const n = F.note(s, '‖u + v‖^{2} = ‖u‖^{2} + ‖v‖^{2} + 2 Re⟨u, v⟩.');
    s.step('6.17 Expand norm squared using ⟨v, u⟩ = conj(⟨u, v⟩), so ⟨u, v⟩ + ⟨v, u⟩ = 2 Re⟨u, v⟩:', t => {
      F.say(t, n, '‖u + v‖^{2} = ‖u‖^{2} + ‖v‖^{2} + 2 Re⟨u, v⟩.');
    });
    s.step('6.18-6.19 Bound Re⟨u, v⟩ ≤ |⟨u, v⟩| (6.18) and |⟨u, v⟩| ≤ ‖u‖ ‖v‖ by Cauchy-Schwarz (6.19).', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, '‖u + v‖^{2} ≤ ‖u‖^{2} + ‖v‖^{2} + 2‖u‖ ‖v‖ = (‖u‖ + ‖v‖)^{2} → ‖u + v‖ ≤ ‖u‖ + ‖v‖.');
    });
    s.step('6.20 Sharp equality condition: both 6.18 and 6.19 are equalities iff Re⟨u, v⟩ = |⟨u, v⟩| = ‖u‖ ‖v‖.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      t.to(L, { al: 1 }, { dur: 2, delay: 0.6 });
      F.say(t, n, '⇔ ⟨u, v⟩ = ‖u‖ ‖v‖ ⇔ u = c v (or v = c u) with c ≥ 0 real (same direction).');
    });
    s.step('6.21 Parallelogram equality: add ‖u + v‖<sup>2</sup> = ‖u‖<sup>2</sup> + ‖v‖<sup>2</sup> + 2 Re⟨u, v⟩ and ‖u − v‖<sup>2</sup> = ‖u‖<sup>2</sup> + ‖v‖<sup>2</sup> − 2 Re⟨u, v⟩.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      t.to(L, { al: 0 }, { dur: 0.8 });
      F.say(t, n, 'Cross terms cancel: sum of squared diagonals ‖u+v‖^{2} + ‖u-v‖^{2} equals 2(‖u‖^{2} + ‖v‖^{2}), the squared sides.');
    });
    s.step('Hilbert-space fingerprint (Ex 6A.24-6A.28): l<sup>p</sup> norms (p ≠ 2) and max{|x|,|y|} satisfy every norm property, the triangle inequality included.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Yet they violate 6.21: Jordan-von Neumann (6A.28) proves 6.21 characterizes norms that come from inner products.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 6.22-6.31
  (function () {
    if (!document.getElementById('s-orthonormal-bessel-parseval-622-631')) return;
    const s = new Scene('#s-orthonormal-bessel-parseval-622-631');
    F.title(s, 'Sections 6.22-6.31: orthonormal lists, Bessel\'s inequality, and Parseval\'s identity');
    const A = plane({ x: 50, y: 86, w: 400, h: 350, xr: [-1.5, 2.6], yr: [-0.9, 2.5] });
    const cx = 710, O = [0, 0], e1 = [0.6, 0.8], e2 = [-0.8, 0.6];
    const mul = (a, e) => [a * e[0], a * e[1]], add = (a, b) => [a[0] + b[0], a[1] + b[1]];
    const H = [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, -1, 1], [-1, 1, -1, 1]];
    const L = F.layer(s, (ctx, p) => {
      LP(ctx, null, C.GREY_D); RP(ctx, null, C.GREY_D);
      fade(ctx, 1 - G(p, 4), () => {
        head(ctx, ['an orthonormal basis of R^{2}', 'a_{1}e_{1} + a_{2}e_{2} has length √(a_{1}^{2} + a_{2}^{2})', 'Bessel with the list e_{1} alone', 'Parseval with the basis e_{1}, e_{2}'][Math.min(3, Math.round(p.st))], 250, 74, C.GREY_A);
        A.draw(ctx);
        circ(ctx, A, O, 1, C.GREY_C, { dash: [4, 5], width: 1.2 });
        fade(ctx, 0.4 + 0.6 * (W(p, 0) + W(p, 1) + W(p, 3)), () => { line(ctx, A, O, e1, C.GREY_D, { width: 1.2 }); line(ctx, A, O, e2, C.GREY_D, { width: 1.2 }); });
        arr(ctx, A, O, e1, K.hi, { width: 3.4 });
        fade(ctx, 1 - W(p, 2), () => { arr(ctx, A, O, e2, K.hi, { width: 3.4 }); raP(ctx, A, O, e1, e2, 13); });
        tx(ctx, 'e_{1}', A.X(0.6) + 10, A.Y(0.8) + 2, { size: 16, color: K.hi, align: 'left' });
        fade(ctx, 1 - W(p, 2), () => tx(ctx, 'e_{2}', A.X(-0.8) - 8, A.Y(0.6) - 6, { size: 16, color: K.hi, align: 'right' }));
        // step 0: v = 2e_1 + e_2
        fade(ctx, W(p, 0), () => {
          const a = mul(2, e1), v = add(a, e2);
          arr(ctx, A, O, a, K.s, { width: 2.6, dash: [6, 4] });
          arr(ctx, A, a, v, K.s, { width: 2.6, dash: [6, 4] });
          raP(ctx, A, a, [-e1[0], -e1[1]], e2, 12);
          arr(ctx, A, O, v, K.v, { width: 3.2 });
          tx(ctx, '2e_{1}', A.X(1.2) + 10, A.Y(1.6) + 8, { size: 15, color: K.s, align: 'left' });
          tx(ctx, 'v = 2e_{1} + e_{2} = (0.4, 2.2)', A.X(0.4) + 8, A.Y(2.2) - 6, { size: 15, color: K.v, align: 'left' });
          tx(ctx, '||v||^{2} = 0.16 + 4.84 = 5 = 2^{2} + 1^{2}', 250, 452, { size: 15, color: K.s });
        });
        // step 1: equal-length mixes on the circle of radius √5
        fade(ctx, W(p, 1), () => {
          clipP(ctx, A, () => circ(ctx, A, O, Math.sqrt(5), K.s, { dash: [6, 5], width: 1.6 }));
          [[2, 1, '2e_{1} + e_{2}'], [1, 2, 'e_{1} + 2e_{2}'], [2, -1, '2e_{1} - e_{2}']].forEach(([a1, a2, lab], i) => {
            const v = add(mul(a1, e1), mul(a2, e2));
            arr(ctx, A, O, v, K.v, { width: 2.8 });
            tx(ctx, lab, A.X(v[0]) + [8, -6, 8][i], A.Y(v[1]) + [-6, -10, 14][i], { size: 15, color: K.v, align: ['left', 'right', 'left'][i] });
          });
          dot(ctx, A.X(0), A.Y(0), K.bad, 6);
          tx(ctx, '0 only for a_{1} = a_{2} = 0', A.X(0) + 10, A.Y(0) + 18, { size: 14.5, color: K.bad, align: 'left' });
          tx(ctx, 'radius √5 = √(a_{1}^{2} + a_{2}^{2}) for all three', 250, 452, { size: 15, color: K.s });
        });
        // step 2: Bessel with the list e_1
        fade(ctx, W(p, 2), () => {
          const v = [2, 1], uu = mul(2, e1);
          line(ctx, A, O, e1, K.U, { width: 2.4 });
          tx(ctx, 'span(e_{1})', A.X(1.55), A.Y(2.4), { size: 14.5, color: K.U, align: 'right' });
          arr(ctx, A, O, uu, K.s, { width: 3.4 });
          arr(ctx, A, uu, v, K.r, { width: 2.8 });
          raP(ctx, A, uu, [-e1[0], -e1[1]], [0.8, -0.6], 13);
          arr(ctx, A, O, v, K.v, { width: 3.2 });
          tx(ctx, 'v = (2, 1)', A.X(2) + 4, A.Y(1) + 20, { size: 15, color: K.v });
          tx(ctx, 'u = ⟨v, e_{1}⟩e_{1} = 2e_{1}', A.X(1.2) - 8, A.Y(1.6) - 8, { size: 15, color: K.s, align: 'right' });
          tx(ctx, 'w', A.X(1.6) + 10, A.Y(1.3) - 4, { size: 16, color: K.r, align: 'left' });
          tx(ctx, '||v||^{2} = 5 ≥ |⟨v, e_{1}⟩|^{2} = 4', 250, 452, { size: 15, color: K.s });
        });
        // step 3: both coordinates
        fade(ctx, W(p, 3), () => {
          const v = [2, 1], a = mul(2, e1), b = mul(-1, e2);
          poly(ctx, [O, a, v, b].map(q => [A.X(q[0]), A.Y(q[1])]), K.s, 0.1);
          arr(ctx, A, O, a, K.s, { width: 3 }); arr(ctx, A, O, b, K.s, { width: 3 });
          seg(ctx, A.X(a[0]), A.Y(a[1]), A.X(v[0]), A.Y(v[1]), K.s, { dash: [4, 4], width: 1.4 });
          seg(ctx, A.X(b[0]), A.Y(b[1]), A.X(v[0]), A.Y(v[1]), K.s, { dash: [4, 4], width: 1.4 });
          raP(ctx, A, a, [-e1[0], -e1[1]], e2.map(c => -c), 12);
          arr(ctx, A, O, v, K.v, { width: 3.2 });
          tx(ctx, 'v = (2, 1)', A.X(2) + 8, A.Y(1) + 2, { size: 15, color: K.v, align: 'left' });
          tx(ctx, '⟨v, e_{1}⟩ = 2', A.X(1.2) - 8, A.Y(1.6) - 8, { size: 15, color: K.s, align: 'right' });
          tx(ctx, '⟨v, e_{2}⟩ = -1', A.X(0.8) + 8, A.Y(-0.6) + 10, { size: 15, color: K.s, align: 'left' });
          tx(ctx, 'v = 2e_{1} - e_{2},  ||v||^{2} = 4 + 1 = 5', 250, 452, { size: 15, color: K.s });
        });
      });
      // ---- right panel
      fade(ctx, W(p, 0), () => {
        head(ctx, '6.22-6.24: orthonormal: ⟨e_{j}, e_{k}⟩ = δ_{j,k}', cx, 82, K.hi);
        tx(ctx, 'e_{1} = (0.6, 0.8),  e_{2} = (-0.8, 0.6)', cx, 118, { size: 16, color: K.hi });
        tx(ctx, 'Gram matrix', 640, 170, { size: 14, font: 'sans', color: C.GREY_B, align: 'right' });
        matrix(ctx, 660, 146, [['1', '0'], ['0', '1']], { cw: 44, ch: 26, color: (r, c) => (r === c ? K.s : K.hi) });
        tx(ctx, '⟨e_{1}, e_{2}⟩ = -0.48 + 0.48 = 0', 760, 170, { size: 14.5, color: K.hi, align: 'left' });
        tx(ctx, '6.24: ||a_{1}e_{1} + .. + a_{m}e_{m}||^{2} = |a_{1}|^{2} + .. + |a_{m}|^{2}', cx, 236, { size: 15, color: K.s });
        sans(ctx, 'by Pythagoras (6.12), one term at a time', cx, 264, C.GREY_B);
        tx(ctx, '||2e_{1} + e_{2}||^{2} = 2^{2} + 1^{2} = 5', cx, 310, { size: 16, color: K.s });
        tx(ctx, 'check: (0.4, 2.2) gives 0.16 + 4.84 = 5', cx, 342, { size: 15, color: K.v });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, '6.25: orthonormal ⇒ linearly independent', cx, 82, K.hi);
        tx(ctx, 'a_{1}e_{1} + .. + a_{m}e_{m} = 0', cx, 122, { size: 16, color: C.GREY_A });
        tx(ctx, '⇒ |a_{1}|^{2} + .. + |a_{m}|^{2} = ||0||^{2} = 0', cx, 154, { size: 16, color: C.GREY_A });
        tx(ctx, '⇒ a_{1} = .. = a_{m} = 0', cx, 186, { size: 16, color: K.s });
        sans(ctx, 'length is read off the coefficients, so only', cx, 230, C.GREY_B);
        sans(ctx, 'the zero coefficient list can give the zero vector', cx, 252, C.GREY_B);
        head(ctx, '6.28: right length ⇒ basis', cx, 312, K.hi);
        tx(ctx, 'orthonormal, length dim V  ⇒  basis (2.38)', cx, 346, { size: 15.5, color: C.GREY_A });
        tx(ctx, 'e_{1}, e_{2} in R^{2}: an orthonormal basis', cx, 378, { size: 15.5, color: K.hi });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, '6.26: Bessel for e_{1}, .., e_{m}', cx, 82, K.hi);
        tx(ctx, 'v = u + w,  u = Σ ⟨v, e_{k}⟩e_{k},  w = v - u', cx, 118, { size: 15.5, color: C.GREY_A });
        tx(ctx, '⟨w, e_{j}⟩ = ⟨v, e_{j}⟩ - ⟨v, e_{j}⟩ = 0', cx, 150, { size: 15.5, color: K.r });
        tx(ctx, 'here m = 1, v = (2, 1):  ⟨v, e_{1}⟩ = 1.2 + 0.8 = 2', cx, 194, { size: 15, color: K.s });
        tx(ctx, 'u = (1.2, 1.6),  w = (0.8, -0.6)', cx, 224, { size: 15, color: C.GREY_A });
        const x0 = 600, sc = 40;
        bar(ctx, x0, 268, 4, sc, K.s, null); bar(ctx, x0 + 4 * sc, 268, 1, sc, K.r, null);
        tx(ctx, '||u||^{2} = 4', x0 + 2 * sc, 292, { size: 14.5, color: K.s });
        tx(ctx, '||w||^{2} = 1', x0 + 4.5 * sc, 314, { size: 14.5, color: K.r });
        tx(ctx, '||v||^{2} = ||u||^{2} + ||w||^{2} ≥ Σ |⟨v, e_{k}⟩|^{2}', cx, 358, { size: 16, color: K.hi });
        tx(ctx, '5 = 4 + 1 ≥ 4', cx, 392, { size: 16, color: K.s });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, '6.30: with a basis, w = 0', cx, 82, K.hi);
        tx(ctx, '(a) v = Σ ⟨v, e_{k}⟩e_{k}', cx, 120, { size: 16, color: C.GREY_A });
        tx(ctx, '(2, 1) = 2e_{1} - e_{2}', cx, 150, { size: 16, color: K.v });
        tx(ctx, '(b) ||v||^{2} = Σ |⟨v, e_{k}⟩|^{2}', cx, 196, { size: 16, color: C.GREY_A });
        tx(ctx, '5 = 2^{2} + (-1)^{2}', cx, 226, { size: 16, color: K.s });
        tx(ctx, '(c) ⟨u, v⟩ = Σ ⟨u, e_{k}⟩ conj(⟨v, e_{k}⟩)', cx, 272, { size: 16, color: C.GREY_A });
        tx(ctx, 'u = (1, 2): ⟨u, e_{1}⟩ = 2.2, ⟨u, e_{2}⟩ = 0.4', cx, 304, { size: 15, color: C.GREY_B });
        tx(ctx, '2.2 · 2 + 0.4 · (-1) = 4 = ⟨u, v⟩', cx, 334, { size: 16, color: K.s });
        sans(ctx, 'n inner products recover the whole vector', cx, 380, C.GREY_B);
      });
      // ---- step 4: the Hadamard basis of F^4
      fade(ctx, G(p, 4), () => {
        head(ctx, '6.29: e_{k} = (1/2)(± 1, ± 1, ± 1, ± 1)', 250, 74, C.GREY_A);
        const x0 = 150, cw = 40;
        H.forEach((r, k) => {
          const y = 98 + k * 44;
          tx(ctx, `e_{${k + 1}} = (1/2) ·`, x0 - 10, y + 17, { size: 15, color: K.hi, align: 'right' });
          slots(ctx, x0, y, r.map(x => (x > 0 ? '+1' : '-1')), { cw, ch: 34, gap: 6, color: i => (r[i] > 0 ? K.v : K.bad), fill: i => (r[i] > 0 ? K.v : K.bad), size: 14.5 });
          const c = [7, -4, 1, 2][k];
          tx(ctx, `⟨v, e_{${k + 1}}⟩ = ${c}`, 342, y + 17, { size: 15, color: K.s, align: 'left' });
        });
        tx(ctx, 'v', x0 - 12, 297, { size: 16, color: K.v, align: 'right' });
        slots(ctx, x0, 280, ['1', '2', '4', '7'], { cw, ch: 34, gap: 6, color: K.v, size: 15 });
        sans(ctx, '⟨v, e_{2}⟩ = (1 + 2 - 4 - 7)/2 = -4', 250, 344, C.GREY_A);
        tx(ctx, 'v = 7e_{1} - 4e_{2} + e_{3} + 2e_{4}', 250, 384, { size: 16, color: K.v });
        sans(ctx, 'no elimination: four inner products', 250, 420, C.GREY_B);
        head(ctx, '6.31: Parseval on F^{4}', cx, 82, K.hi);
        const bx = 620, sc = 3.6;
        [[49, '7^{2}'], [16, '(-4)^{2}'], [1, '1^{2}'], [4, '2^{2}']].forEach(([val, lab], i) => {
          bar(ctx, bx, 128 + i * 32, val, sc, K.s, lab);
          tx(ctx, String(val), bx + val * sc + 8, 128 + i * 32, { size: 14.5, color: K.s, align: 'left' });
        });
        seg(ctx, bx, 246, bx + 70 * sc, 246, C.GREY_C, { width: 1.2 });
        let acc = 0;
        [49, 16, 1, 4].forEach(v => { bar(ctx, bx + acc * sc, 272, v, sc, K.s, null, { alpha: 0.4 + 0.12 * (acc % 3) }); acc += v; });
        tx(ctx, 'sum = 70', bx - 10, 272, { size: 14.5, color: K.s, align: 'right' });
        bar(ctx, bx, 304, 70, sc, K.v, '||v||^{2} = 70');
        tx(ctx, '1 + 4 + 16 + 49 = 70', cx, 350, { size: 16, color: K.v });
        tx(ctx, '49 + 16 + 1 + 4 = 70', cx, 380, { size: 16, color: K.s });
        sans(ctx, 'length squared is kept coordinate by coordinate', cx, 424, C.GREY_B);
      });
    }, { st: 0 });
    const n = F.note(s, 'Repeated Pythagoras (6.12) gives ‖a_{1} e_{1} + ⋯ + a_{m} e_{m}‖^{2} = |a_{1}|^{2} + ⋯ + |a_{m}|^{2} (6.24).');
    s.step('6.22-6.24 Orthonormal means unit norm ‖e<sub>k</sub>‖ = 1 and mutually orthogonal ⟨e<sub>j</sub>, e<sub>k</sub>⟩ = 0 for j ≠ k, that is ⟨e<sub>j</sub>, e<sub>k</sub>⟩ = δ<sub>j,k</sub>.', t => {
      F.say(t, n, 'Repeated Pythagoras (6.12) gives ‖a_{1} e_{1} + ⋯ + a_{m} e_{m}‖^{2} = |a_{1}|^{2} + ⋯ + |a_{m}|^{2} (6.24).');
    });
    s.step('6.25 Instant linear independence: if sum a<sub>k</sub> e<sub>k</sub> = 0, then sum |a<sub>k</sub>|<sup>2</sup> = ‖0‖<sup>2</sup> = 0 ⇒ every a<sub>k</sub> = 0.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'And by 2.38, any orthonormal list of length dim V in finite-dim V is an orthonormal basis of V (6.28).');
    });
    s.step("6.26 Bessel's inequality for any orthonormal list e<sub>1</sub>, …, e<sub>m</sub>: split v = u + w with u = sum ⟨v, e<sub>k</sub>⟩ e<sub>k</sub> and w = v − u.", t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Check ⟨w, e_{j}⟩ = ⟨v, e_{j}⟩ − ⟨v, e_{j}⟩ = 0 for all j ⇒ ⟨w, u⟩ = 0 ⇒ ‖v‖^{2} ≥ ‖u‖^{2} = sum |⟨v, e_{k}⟩|^{2}.');
    });
    s.step('6.30 When e<sub>1</sub>, …, e<sub>n</sub> is an orthonormal basis (so w = 0), every vector of the n-dimensional space is recovered from its n inner products ⟨v, e<sub>k</sub>⟩.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, '(a) v = sum ⟨v, e_{k}⟩ e_{k}, (b) ‖v‖^{2} = sum |⟨v, e_{k}⟩|^{2} (Parseval 1799), (c) ⟨u, v⟩ = sum ⟨u, e_{k}⟩ conj(⟨v, e_{k}⟩).');
    });
    s.step('6.29 & 6.31 Hadamard basis of F<sup>4</sup>: expanding (1, 2, 4, 7) needs no Gaussian elimination, only four inner products.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Coefficients (⟨v, e_{1}⟩, …, ⟨v, e_{4}⟩) = (7, −4, 1, 2), with 7^{2} + (−4)^{2} + 1^{2} + 2^{2} = 70 = ‖(1, 2, 4, 7)‖^{2}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 6: 6.32-6.34
  (function () {
    if (!document.getElementById('s-gram-schmidt-procedure-legendre-632-634')) return;
    const s = new Scene('#s-gram-schmidt-procedure-legendre-632-634');
    F.title(s, 'Sections 6.32-6.34: Gram-Schmidt in R^{3}, one perpendicular at a time, then the Legendre basis');
    const Pj = proj3(215, 380, 105);
    const PL = plane({ x: 70, y: 96, w: 360, h: 330, xr: [-1.15, 1.15], yr: [-1.35, 1.8], equal: false, ticks: { x: [-1, 1], y: [1] } });
    const cx = 710, O = [0, 0, 0];
    const V1 = [0, 2, 0], V2 = [0, 1.2, 1.6], V3 = [1.5, -0.8, 1.2], p21 = [0, 1.2, 0], p3 = [0, -0.8, 1.2];
    const s2 = Math.sqrt(0.5), s3 = Math.sqrt(1.5), s45 = Math.sqrt(45 / 8);
    const L = F.layer(s, (ctx, p) => {
      LP(ctx, null, C.GREY_D); RP(ctx, null, C.GREY_D);
      const T = (q, str, dx, dy, col, o = {}) => { const [x, y] = Pj(...q); tx(ctx, str, x + dx, y + dy, Object.assign({ size: 15.5, color: col, align: 'left' }, o)); };
      fade(ctx, 1 - G(p, 4), () => {
        head(ctx, ['base step: e_{1} = v_{1}/||v_{1}||', 'k = 2: subtract the shadow of v_{2} on f_{1}', 'k = 3: subtract the shadow on span(f_{1}, f_{2})', 'the flag of prefix spans'][Math.min(3, Math.round(p.st))], 250, 74, C.GREY_A);
        for (const [a, b] of [[[-0.3, 0, 0], [1.9, 0, 0]], [[0, -1.1, 0], [0, 2.2, 0]], [[0, 0, -0.3], [0, 0, 2.3]]]) seg(ctx, ...Pj(...a), ...Pj(...b), C.GREY_D, { width: 1.4 });
        // the plane span(f_1, f_2) = span(e_1, e_2)
        fade(ctx, 0.25 * W(p, 2) + W(p, 3), () => poly(ctx, [[0, -1.1, -0.3], [0, 2.2, -0.3], [0, 2.2, 2.0], [0, -1.1, 2.0]].map(q => Pj(...q)), K.U, 0.12, { stroke: true, width: 1.2 }));
        fade(ctx, 1 - 0.5 * G(p, 3), () => seg(ctx, ...Pj(0, -1.1, 0), ...Pj(0, 2.2, 0), K.U, { width: 2.4 }));
        // inputs, faint until their step
        fade(ctx, 0.2 + 0.8 * (1 - G(p, 3)), () => {
          const lab = 1 - G(p, 3);
          v3d(V1, K.v, 3); fade(ctx, lab, () => T(V1, 'v_{1}', -6, 20, K.v));
          fade(ctx, 0.35 + 0.65 * G(p, 1), () => { v3d(V2, K.v, 3); fade(ctx, lab, () => T(V2, 'v_{2}', 8, -6, K.v)); });
          fade(ctx, 0.35 + 0.65 * G(p, 2), () => { v3d(V3, K.v, 3); fade(ctx, lab, () => T(V3, 'v_{3}', -4, -16, K.v, { align: 'right' })); });
        });
        // k = 2
        fade(ctx, W(p, 1) + W(p, 2), () => {
          v3d(p21, K.s, 3.6, O);
          T(p21, '0.6f_{1}', 0, 20, K.s, { align: 'center' });
          v3d(V2, K.r, 2.4, p21, [6, 4]);
          Pj.ra(ctx, p21, [0, -1, 0], [0, 0, 1], 12);
          v3d([0, 0, 1.6], C.TEAL, 3.2);
          T([0, 0, 1.6], 'f_{2}', -30, -2, C.TEAL);
        });
        // k = 3
        fade(ctx, W(p, 2), () => {
          v3d(p3, K.s, 3, O);
          T(p3, 'shadow', 8, -12, K.s, { size: 14.5 });
          v3d(V3, K.r, 2.4, p3, [6, 4]);
          Pj.ra(ctx, p3, [1, 0, 0], [0, 0.8, -1.2], 11);
          v3d([1.5, 0, 0], C.TEAL, 3.2);
          T([1.5, 0, 0], 'f_{3}', 8, 12, C.TEAL);
        });
        // outputs e_k
        v3d([0, 1, 0], K.hi, 4); T([0, 1, 0], 'e_{1}', -16, -14, K.hi);
        fade(ctx, G(p, 1), () => { v3d([0, 0, 1], K.hi, 4); T([0, 0, 1], 'e_{2}', 8, 4, K.hi); });
        fade(ctx, G(p, 2), () => { v3d([1, 0, 0], K.hi, 4); T([1, 0, 0], 'e_{3}', -12, -10, K.hi, { align: 'right' }); });
        fade(ctx, W(p, 3), () => {
          Pj.ra(ctx, O, [1, 0, 0], [0, 1, 0], 10); Pj.ra(ctx, O, [1, 0, 0], [0, 0, 1], 10); Pj.ra(ctx, O, [0, 1, 0], [0, 0, 1], 10);
          T([0, 2.2, 0], 'span(v_{1}) = span(e_{1})', -10, 22, K.U, { align: 'right', size: 14.5 });
          T([0, 2.2, 2.0], 'span(v_{1}, v_{2}) = span(e_{1}, e_{2})', 0, -14, K.U, { align: 'right', size: 14.5 });
          sans(ctx, 'and span(v_{1}, v_{2}, v_{3}) = R^{3} = span(e_{1}, e_{2}, e_{3})', 250, 456, K.U, { size: 13.5 });
        });
      });
      function v3d(q, col, w, from, dash) { v3(ctx, Pj, from || O, q, col, { width: w, dash }); }
      // ---- right panel
      fade(ctx, W(p, 0), () => {
        head(ctx, '6.32: input v_{1}, v_{2}, v_{3} independent', cx, 82, K.hi);
        rows(ctx, [['v_{1} = (0, 2, 0)', K.v], ['v_{2} = (0, 1.2, 1.6)', K.v], ['v_{3} = (1.5, -0.8, 1.2)', K.v]], cx, 116, { lh: 28 });
        head(ctx, 'base step', cx, 222, K.hi);
        rows(ctx, [['f_{1} = v_{1} ≠ 0,  ||f_{1}|| = 2', C.TEAL], ['e_{1} = f_{1}/||f_{1}|| = (0, 1, 0)', K.hi], ['||e_{1}|| = 1,  span(v_{1}) = span(e_{1})', K.U]], cx, 256, { lh: 30 });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, 'inductive step k = 2', cx, 82, K.hi);
        tx(ctx, 'f_{k} = v_{k} - Σ_{j<k} (⟨v_{k}, f_{j}⟩/||f_{j}||^{2}) f_{j}', cx, 118, { size: 16, color: C.GREY_A });
        rows(ctx, [['f_{2} = v_{2} - (⟨v_{2}, f_{1}⟩/||f_{1}||^{2}) f_{1}', C.TEAL], ['= v_{2} - (2.4/4) f_{1}', C.TEAL], ['= (0, 1.2, 1.6) - (0, 1.2, 0) = (0, 0, 1.6)', C.TEAL]], cx, 168, { lh: 30 });
        sans(ctx, 'v_{2} ∉ span(f_{1}), so f_{2} ≠ 0', cx, 278, K.s);
        tx(ctx, 'e_{2} = f_{2}/||f_{2}|| = (0, 0, 1)', cx, 314, { size: 16, color: K.hi });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, 'k = 3, and why ⟨f_{k}, f_{j}⟩ = 0', cx, 82, K.hi);
        rows(ctx, [['f_{3} = v_{3} - (-1.6/4) f_{1} - (1.92/2.56) f_{2}', C.TEAL], ['= v_{3} - (0, -0.8, 0) - (0, 0, 1.2)', C.TEAL], ['= (1.5, 0, 0)', C.TEAL]], cx, 118, { lh: 30 });
        sans(ctx, 'for j < k only the i = j term of the sum survives:', cx, 228, C.GREY_A);
        tx(ctx, '⟨f_{k}, f_{j}⟩ = ⟨v_{k}, f_{j}⟩', cx, 262, { size: 16, color: C.GREY_A });
        tx(ctx, '- (⟨v_{k}, f_{j}⟩/||f_{j}||^{2}) ||f_{j}||^{2} = 0', cx, 292, { size: 16, color: C.GREY_A });
        tx(ctx, '⟨f_{3}, f_{1}⟩ = -1.6 - (-0.4) · 4 = 0', cx, 334, { size: 15.5, color: K.s });
        tx(ctx, '⟨f_{3}, f_{2}⟩ = 1.92 - 0.75 · 2.56 = 0', cx, 364, { size: 15.5, color: K.s });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, '6.33: span(v_{1}, .., v_{k}) = span(e_{1}, .., e_{k})', cx, 82, K.hi);
        rows(ctx, [['v_{k} = f_{k} + (a combination of f_{1}, .., f_{k-1})', C.GREY_A], ['so v_{k} ∈ span(e_{1}, .., e_{k})', C.GREY_A], ['both spans have dimension k: equal', K.U]], cx, 120, { lh: 32 });
        head(ctx, 'uniqueness (Ex 6B.9-10)', cx, 250, K.hi);
        tx(ctx, '⟨v_{k}, e_{k}⟩ = ||f_{k}|| > 0', cx, 284, { size: 16, color: K.s });
        tx(ctx, 'here 2, 1.6, 1.5', cx, 314, { size: 16, color: K.s });
        sans(ctx, 'prefix spans plus these signs fix e_{1}, .., e_{m}', cx, 358, C.GREY_B);
      });
      // ---- step 4: Legendre on P_2(R)
      fade(ctx, G(p, 4), () => {
        head(ctx, 'Gram-Schmidt on 1, x, x^{2} in P_{2}(R)', 250, 74, C.GREY_A);
        PL.draw(ctx);
        curve(ctx, PL, x => x * x, -1, 1, K.p, { width: 1.8, dash: [6, 5] });
        curve(ctx, PL, () => 1 / 3, -1, 1, K.s, { width: 1.6, dash: [3, 5] });
        curve(ctx, PL, () => s2, -1, 1, K.hi, { width: 2.6 });
        curve(ctx, PL, x => s3 * x, -1, 1, C.TEAL, { width: 2.6 });
        curve(ctx, PL, x => s45 * (x * x - 1 / 3), -1, 1, K.v, { width: 2.8 });
        tx(ctx, 'e_{1} = √(1/2)', PL.X(-0.62), PL.Y(s2) - 14, { size: 14.5, color: K.hi, align: 'left' });
        tx(ctx, 'e_{2} = √(3/2) x', PL.X(-0.68), PL.Y(-1.2), { size: 14.5, color: C.TEAL, align: 'left' });
        tx(ctx, 'e_{3}', PL.X(-0.92) + 8, PL.Y(s45 * (0.92 * 0.92 - 1 / 3)) - 4, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'x^{2}', PL.X(0.18), PL.Y(-0.17), { size: 14.5, color: K.p, align: 'left' });
        tx(ctx, '1/3', PL.X(-0.3), PL.Y(1 / 3) + 12, { size: 14.5, color: K.s });
        sans(ctx, 'e_{3} = √(45/8)(x^{2} - 1/3): x^{2} minus its shadow 1/3', 250, 452, K.v, { size: 13.5 });
        head(ctx, '6.34: ⟨p, q⟩ = ∫_{-1}^{1} pq', cx, 82, K.hi);
        rows(ctx, [['f_{1} = 1,  ||f_{1}||^{2} = 2', K.hi], ['⟨x, 1⟩ = 0,  so f_{2} = x,  ||f_{2}||^{2} = 2/3', C.TEAL],
          ['⟨x^{2}, 1⟩ = 2/3,  ⟨x^{2}, x⟩ = 0', C.GREY_A], ['f_{3} = x^{2} - (1/2)(2/3) · 1 - (3/2)(0) · x', K.v], ['= x^{2} - 1/3,  ||f_{3}||^{2} = 2/5 - 2/9 = 8/45', K.v]], cx, 118, { lh: 32 });
        head(ctx, 'orthonormal basis of P_{2}(R)', cx, 296, K.hi);
        tx(ctx, '√(1/2),  √(3/2) x,  √(45/8)(x^{2} - 1/3)', cx, 330, { size: 16, color: C.GREY_A });
        sans(ctx, 'the first three Legendre polynomials, normalized', cx, 366, C.GREY_B);
      });
    }, { st: 0 });
    const n = F.note(s, 'Clearly ‖e_{1}‖ = 1 and span(v_{1}) = span(e_{1}).');
    s.step('6.32 Input: linearly independent v<sub>1</sub>, …, v<sub>m</sub> ∈ V; base step f<sub>1</sub> = v<sub>1</sub> ≠ 0, e<sub>1</sub> = f<sub>1</sub> / ‖f<sub>1</sub>‖.', t => {
      F.say(t, n, 'Clearly ‖e_{1}‖ = 1 and span(v_{1}) = span(e_{1}).');
    });
    s.step('6.32-6.33 Inductive step k: assume e<sub>1</sub>, …, e<sub>k−1</sub> is orthonormal with span(v<sub>1</sub>, …, v<sub>k−1</sub>) = span(e<sub>1</sub>, …, e<sub>k−1</sub>), and set f<sub>k</sub> = v<sub>k</sub> − Σ<sub>j&lt;k</sub> (⟨v<sub>k</sub>, f<sub>j</sub>⟩/‖f<sub>j</sub>‖<sup>2</sup>) f<sub>j</sub>.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Because v_{1}, …, v_{m} is independent, v_{k} ∉ span(f_{1}, …, f_{k−1}), so f_{k} ≠ 0 and e_{k} = f_{k} / ‖f_{k}‖ is defined.');
    });
    s.step('6.32 Check orthogonality for j &lt; k: because ⟨f<sub>i</sub>, f<sub>j</sub>⟩ = 0 for i ≠ j, only the i = j term of the sum survives in ⟨f<sub>k</sub>, f<sub>j</sub>⟩.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, '⟨f_{k}, f_{j}⟩ = ⟨v_{k}, f_{j}⟩ − (⟨v_{k}, f_{j}⟩/‖f_{j}‖^{2})‖f_{j}‖^{2} = 0 → e_{1}, …, e_{k} is orthonormal.');
    });
    s.step('6.33 Prefix span equality: v<sub>k</sub> ∈ span(e<sub>1</sub>, …, e<sub>k</sub>) gives span(v<sub>1</sub>, …, v<sub>k</sub>) ⊆ span(e<sub>1</sub>, …, e<sub>k</sub>), and both spans have dimension k, so they are equal.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'By Ex 6B.9-10, e_{1}, …, e_{m} is the unique orthonormal list with these prefix spans and every ⟨v_{k}, e_{k}⟩ > 0.');
    });
    s.step('6.34 Example on P<sub>2</sub>(R) with ⟨p, q⟩ = ∫<sub>−1</sub><sup>1</sup> pq: f<sub>1</sub> = 1 (‖f<sub>1</sub>‖<sup>2</sup> = 2), f<sub>2</sub> = x (‖f<sub>2</sub>‖<sup>2</sup> = 2/3) because ⟨x, 1⟩ = 0.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'f_{3} = x^{2} − (1/2)(2/3)·1 − (3/2)(0)·x = x^{2} − 1/3 (‖f_{3}‖^{2} = 8/45) → e_{3} = √(45/8)(x^{2} − 1/3).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 7: 6.35-6.38
  (function () {
    if (!document.getElementById('s-orthonormal-extension-schur-635-638')) return;
    const s = new Scene('#s-orthonormal-extension-schur-635-638');
    F.title(s, 'Sections 6.35-6.38: orthonormal bases exist and extend, and Schur\'s theorem');
    const A = plane({ x: 50, y: 88, w: 400, h: 350, xr: [-1.2, 2.6], yr: [-0.6, 2.5] });
    const Pj = projM(200, 360, 105, [[1, 0.5, 0], [0, -0.32, -1]]);   // e_1 right, e_2 into the page, e_3 up
    const S = plane({ x: 50, y: 88, w: 400, h: 350, xr: [-1.6, 2.6], yr: [-0.6, 4.6] });
    const Rr = plane({ x: 60, y: 92, w: 380, h: 210, xr: [-2.6, 2.6], yr: [-1.4, 1.4] });
    const Cz = plane({ x: 150, y: 318, w: 200, h: 140, xr: [-2, 2], yr: [-2, 2] });
    const cx = 710, O = [0, 0];
    const r2 = Math.SQRT1_2, s2 = Math.SQRT2;
    const L = F.layer(s, (ctx, p) => {
      LP(ctx, null, C.GREY_D); RP(ctx, null, C.GREY_D);
      // ---- step 0: Gram-Schmidt turns any basis of R^2 into an orthonormal one
      fade(ctx, W(p, 0), () => {
        head(ctx, 'basis v_{1}, v_{2} of R^{2}  ↦  orthonormal e_{1}, e_{2}', 250, 74, C.GREY_A);
        A.draw(ctx);
        clipP(ctx, A, () => circ(ctx, A, O, 1, C.GREY_C, { dash: [4, 5], width: 1.2 }));
        const e1 = [0.970, 0.243], e2 = [-0.243, 0.970];
        arr(ctx, A, O, [2, 0.5], K.v, { width: 3 }); arr(ctx, A, O, [1, 2], K.v, { width: 3 });
        tx(ctx, 'v_{1} = (2, 0.5)', A.X(2.1), A.Y(0.5) + 30, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'v_{2} = (1, 2)', A.X(1) + 8, A.Y(2) - 6, { size: 15, color: K.v, align: 'left' });
        arr(ctx, A, O, e1, K.hi, { width: 3.6 }); arr(ctx, A, O, e2, K.hi, { width: 3.6 });
        raP(ctx, A, O, e1, e2, 13);
        tx(ctx, 'e_{1}', A.X(e1[0]) + 2, A.Y(e1[1]) - 14, { size: 15.5, color: K.hi });
        tx(ctx, 'e_{2}', A.X(e2[0]) - 10, A.Y(e2[1]) + 2, { size: 15.5, color: K.hi, align: 'right' });
        sans(ctx, 'span(v_{1}) = span(e_{1}),  span(v_{1}, v_{2}) = span(e_{1}, e_{2})', 250, 452, K.U, { size: 13.5 });
        head(ctx, '6.35: every finite-dim V has an ONB', cx, 82, K.hi);
        rows(ctx, [['any basis v_{1}, .., v_{n} (2.31)', C.GREY_A], ['Gram-Schmidt (6.32) ↦ orthonormal e_{1}, .., e_{n}', K.hi], ['orthonormal of length dim V ⇒ basis (6.28)', K.s]], cx, 118, { lh: 30 });
        tx(ctx, 'e_{1} = (0.970, 0.243),  e_{2} = (-0.243, 0.970)', cx, 222, { size: 15, color: K.hi });
        head(ctx, '6.36: extending an orthonormal list', cx, 276, K.hi);
        rows(ctx, [['e_{1}, .., e_{m} orthonormal ⇒ independent (6.25)', C.GREY_A], ['extend to a basis e_{1}, .., e_{m}, v_{1}, .., v_{n} (2.32)', C.GREY_A], ['then run Gram-Schmidt on the longer list', K.s]], cx, 310, { lh: 30 });
      });
      // ---- step 1: extension in R^3
      fade(ctx, W(p, 1), () => {
        head(ctx, 'e_{1}, e_{2} given; v_{1} extends them to a basis of R^{3}', 250, 74, C.GREY_A);
        for (const [a, b] of [[[-1, 0, 0], [2.0, 0, 0]], [[0, -1.2, 0], [0, 1.6, 0]], [[0, 0, -0.3], [0, 0, 2.1]]]) seg(ctx, ...Pj(...a), ...Pj(...b), C.GREY_D, { width: 1.4 });
        poly(ctx, [[-0.8, -1.1, 0], [1.6, -1.1, 0], [1.6, 1.3, 0], [-0.8, 1.3, 0]].map(q => Pj(...q)), K.U, 0.1, { stroke: true, width: 1.2 });
        const e1 = [0.6, 0.8, 0], e2 = [-0.8, 0.6, 0], w = [1, 0.5, 1.5], sh = [1, 0.5, 0];
        v3(ctx, Pj, [0, 0, 0], e1, K.hi, { width: 3.6 }); v3(ctx, Pj, [0, 0, 0], e2, K.hi, { width: 3.6 });
        Pj.ra(ctx, [0, 0, 0], e1, e2, 12);
        const T = (q, str, dx, dy, col, al) => { const [x, y] = Pj(...q); tx(ctx, str, x + dx, y + dy, { size: 15.5, color: col, align: al || 'left' }); };
        T(e1, 'e_{1}', -6, -12, K.hi); T(e2, 'e_{2}', -8, 6, K.hi, 'right');
        v3(ctx, Pj, [0, 0, 0], sh, K.s, { width: 2.6 });
        v3(ctx, Pj, sh, w, K.r, { width: 2.4, dash: [6, 4] });
        Pj.ra(ctx, sh, [0, 0, 1], [-1, -0.5, 0], 11);
        v3(ctx, Pj, [0, 0, 0], w, K.v, { width: 3 });
        T(w, 'v_{1} = (1, 0.5, 1.5)', 8, -6, K.v);
        T(sh, 'e_{1} - 0.5e_{2}', 8, 12, K.s);
        v3(ctx, Pj, [0, 0, 0], [0, 0, 1], K.hi, { width: 3.6 });
        T([0, 0, 1], 'e_{3}', -10, 0, K.hi, 'right');
        sans(ctx, 'span(e_{1}, e_{2}) is the shaded floor', 250, 456, K.U, { size: 13.5 });
        head(ctx, '6.36: Gram-Schmidt keeps e_{1}, .., e_{m}', cx, 82, K.hi);
        rows(ctx, [['k = 1:  f_{1} = e_{1},  ||f_{1}|| = 1', K.hi], ['k = 2:  ⟨e_{2}, e_{1}⟩ = 0, so f_{2} = e_{2}', K.hi]], cx, 120, { lh: 30 });
        sans(ctx, 'for k ≤ m nothing is subtracted: ⟨e_{k}, e_{j}⟩ = 0, j < k', cx, 186, C.GREY_B);
        rows(ctx, [['k = 3:  ⟨v_{1}, e_{1}⟩ = 1,  ⟨v_{1}, e_{2}⟩ = -0.5', K.s], ['f_{3} = v_{1} - e_{1} + 0.5e_{2} = (0, 0, 1.5)', K.r], ['e_{3} = (0, 0, 1)', K.hi]], cx, 236, { lh: 32 });
        sans(ctx, 'output: e_{1}, e_{2} unchanged, then a new e_{3}', cx, 356, K.s);
      });
      // ---- steps 2-3: an upper-triangular operator on R^2
      fade(ctx, W(p, 2) + W(p, 3), () => {
        const gs = W(p, 3);
        head(ctx, gs > 0.5 ? 'after Gram-Schmidt: the ONB e_{1}, e_{2}' : 'Tv_{1} = 2v_{1},  Tv_{2} = v_{1} + 3v_{2}', 250, 74, C.GREY_A);
        S.draw(ctx);
        line(ctx, S, O, [1, 1], K.U, { width: 2.6 });
        tx(ctx, gs > 0.5 ? 'span(e_{1})' : 'span(v_{1})', S.X(2.55), S.Y(0.75), { size: 14.5, color: K.U, align: 'right' });
        fade(ctx, 1 - gs, () => {
          arr(ctx, S, O, [2, 2], K.w, { width: 2.6 }); arr(ctx, S, O, [1, 4], K.w, { width: 2.6 });
          arr(ctx, S, O, [1, 1], K.v, { width: 3.4 }); arr(ctx, S, O, [0, 1], K.v, { width: 3.4 });
          tx(ctx, 'v_{1}', S.X(1) + 10, S.Y(1) + 6, { size: 15.5, color: K.v, align: 'left' });
          tx(ctx, 'v_{2}', S.X(0) - 10, S.Y(1), { size: 15.5, color: K.v, align: 'right' });
          tx(ctx, 'Tv_{1} = (2, 2)', S.X(2) - 8, S.Y(2) - 10, { size: 15, color: K.w, align: 'right' });
          tx(ctx, 'Tv_{2} = (1, 4)', S.X(1) + 8, S.Y(4), { size: 15, color: K.w, align: 'left' });
        });
        fade(ctx, gs, () => {
          arr(ctx, S, O, [s2, s2], K.w, { width: 2.6 }); arr(ctx, S, O, [0, 3 * s2], K.w, { width: 2.6 });
          arr(ctx, S, O, [r2, r2], K.hi, { width: 3.6 }); arr(ctx, S, O, [-r2, r2], K.hi, { width: 3.6 });
          raP(ctx, S, O, [1, 1], [-1, 1], 13);
          tx(ctx, 'e_{1}', S.X(r2) + 10, S.Y(r2) + 6, { size: 15.5, color: K.hi, align: 'left' });
          tx(ctx, 'e_{2}', S.X(-r2) - 8, S.Y(r2), { size: 15.5, color: K.hi, align: 'right' });
          tx(ctx, 'Te_{1} = 2e_{1}', S.X(s2) + 10, S.Y(s2) + 4, { size: 15, color: K.w, align: 'left' });
          tx(ctx, 'Te_{2} = (0, 3√2) = 3e_{1} + 3e_{2}', S.X(0) + 10, S.Y(3 * s2), { size: 15, color: K.w, align: 'left' });
        });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, '6.37 (from 5.44): upper-triangular in some basis', cx, 82, K.T);
        tx(ctx, 'M(T, (v_{1}, v_{2})) =', 680, 136, { size: 16, color: K.T, align: 'right' });
        matrix(ctx, 692, 108, [['2', '1'], ['0', '3']], { cw: 46, ch: 28, color: (r, c) => (r === 1 && c === 0 ? K.s : r === c ? K.e : C.WHITE), bg: (r, c) => (r === 1 && c === 0 ? K.s : null) });
        rows(ctx, [['Tv_{1} = 2v_{1} ∈ span(v_{1})', K.w], ['Tv_{2} = v_{1} + 3v_{2} = (1, 4)', K.w]], cx, 196, { lh: 30 });
        tx(ctx, 'span(v_{1}) is T-invariant (5.39)', cx, 264, { size: 15.5, color: K.U });
        tx(ctx, 'minimal polynomial (z - 2)(z - 3)', cx, 300, { size: 15.5, color: K.p });
        sans(ctx, 'but v_{1}, v_{2} is not orthonormal: ⟨v_{1}, v_{2}⟩ = 1', cx, 346, K.bad);
        sans(ctx, 'standard matrix of T: rows (1, 1) and (-2, 4)', cx, 380, C.GREY_B);
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, '6.37: Gram-Schmidt keeps the flag', cx, 82, K.T);
        tx(ctx, 'e_{1} = (1, 1)/√2,  e_{2} = (-1, 1)/√2', cx, 118, { size: 15.5, color: K.hi });
        tx(ctx, 'M(T, (e_{1}, e_{2})) =', 680, 170, { size: 16, color: K.T, align: 'right' });
        matrix(ctx, 692, 142, [['2', '3'], ['0', '3']], { cw: 46, ch: 28, color: (r, c) => (r === 1 && c === 0 ? K.s : r === c ? K.e : C.WHITE), bg: (r, c) => (r === 1 && c === 0 ? K.s : null) });
        rows(ctx, [['span(e_{1}) = span(v_{1}) (6.33): still invariant', K.U], ['⟨Te_{2}, e_{1}⟩ = 3,  ⟨Te_{2}, e_{2}⟩ = 3', K.w]], cx, 236, { lh: 30 });
        sans(ctx, 'still upper-triangular, now in an orthonormal basis;', cx, 312, K.s);
        sans(ctx, 'the diagonal 2, 3 (the eigenvalues) is unchanged', cx, 336, K.s);
      });
      // ---- step 4: Schur over C
      fade(ctx, G(p, 4), () => {
        head(ctx, 'T(x, y) = (-2y, x): no invariant line in R^{2}', 250, 74, C.GREY_A);
        Rr.draw(ctx);
        [[1, 0], [0.6, 0.8], [-0.6, 0.8]].forEach(q => {
          const Tq = [-2 * q[1], q[0]];
          line(ctx, Rr, O, q, C.GREY_C, { width: 1, dash: [3, 5] });
          arr(ctx, Rr, O, Tq, K.w, { width: 2.2 });
          arr(ctx, Rr, O, q, K.v, { width: 2.6 });
        });
        tx(ctx, 'v', Rr.X(1) + 4, Rr.Y(0) + 14, { size: 15, color: K.v });
        tx(ctx, 'Tv ∉ span(v)', Rr.X(2.55), Rr.Y(-1.15), { size: 14.5, color: K.w, align: 'right' });
        Cz.draw(ctx);
        dot(ctx, Cz.X(0), Cz.Y(s2), K.e, 6); dot(ctx, Cz.X(0), Cz.Y(-s2), K.e, 6);
        tx(ctx, 'i√2', Cz.X(0) + 10, Cz.Y(s2), { size: 15, color: K.e, align: 'left' });
        tx(ctx, '-i√2', Cz.X(0) + 10, Cz.Y(-s2), { size: 15, color: K.e, align: 'left' });
        sans(ctx, 'eigenvalues in C', Cz.X(-2) - 6, Cz.Y(0) - 12, K.e, { align: 'right', size: 13.5 });
        head(ctx, '6.38 Schur: F = C, any T ∈ L(V)', cx, 82, K.e);
        rows(ctx, [['over R: z^{2} + 2 has no real root', K.bad], ['over C: z^{2} + 2 = (z - i√2)(z + i√2)  (4.13)', K.p], ['so 6.37 applies to every complex T', K.s, 14.5, 'sans']], cx, 118, { lh: 30 });
        tx(ctx, 'e_{1} = (i√2, 1)/√3,  e_{2} = (1, i√2)/√3', cx, 222, { size: 15.5, color: K.hi });
        tx(ctx, '⟨e_{1}, e_{2}⟩ = (i√2 · 1 + 1 · conj(i√2))/3 = 0', cx, 252, { size: 14.5, color: K.hi });
        tx(ctx, 'M(T, (e_{1}, e_{2})) =', 680, 306, { size: 16, color: K.T, align: 'right' });
        matrix(ctx, 692, 278, [['i√2', '-1'], ['0', '-i√2']], { cw: 54, ch: 28, color: (r, c) => (r === 1 && c === 0 ? K.s : r === c ? K.e : C.WHITE), bg: (r, c) => (r === 1 && c === 0 ? K.s : null) });
        sans(ctx, 'upper-triangular in an orthonormal basis of C^{2}', cx, 372, K.s);
        sans(ctx, 'Te_{1} = i√2 e_{1}:  span(e_{1}) is invariant', cx, 400, K.U);
      });
    }, { st: 0 });
    const n = F.note(s, '6.36 Extension: given orthonormal e_{1}, …, e_{m}, it is independent (6.25), so it extends to a basis e_{1}, …, e_{m}, v_{1}, …, v_{n} of V.');
    s.step('6.35 Existence: pick any basis of finite-dim V (2.31) and run Gram-Schmidt (6.32); the output is an orthonormal list of length dim V, hence a basis.', t => {
      F.say(t, n, '6.36 Extension: given orthonormal e_{1}, …, e_{m}, it is independent (6.25), so it extends to a basis e_{1}, …, e_{m}, v_{1}, …, v_{n} of V.');
    });
    s.step('6.36 Why Gram-Schmidt leaves e<sub>1</sub>, …, e<sub>m</sub> untouched: for k ≤ m, ⟨e<sub>k</sub>, e<sub>j</sub>⟩ = 0 for all j &lt; k, so f<sub>k</sub> = e<sub>k</sub> and ‖f<sub>k</sub>‖ = 1.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'So the first m outputs of 6.32 are literally e_{1}, …, e_{m}, followed by new vectors that complete an orthonormal basis.');
    });
    s.step('6.37 Upgrading Theorem 5.44 from arbitrary bases to orthonormal bases:', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Suppose M(T) is upper-triangular wrt basis v_{1}, …, v_{n}, meaning span(v_{1}, …, v_{k}) is T-invariant for each k (5.39).');
    });
    s.step('6.37 Run Gram-Schmidt on v<sub>1</sub>, …, v<sub>n</sub> to get ONB e<sub>1</sub>, …, e<sub>n</sub>: because span(e<sub>1</sub>, …, e<sub>k</sub>) = span(v<sub>1</sub>, …, v<sub>k</sub>) for each k (6.33), the invariant subspaces are unchanged.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Every prefix span(e_{1}, …, e_{k}) is also T-invariant → M(T, (e_{1}, …, e_{n})) is upper-triangular (5.39).');
    });
    s.step('6.38 Schur\'s Theorem (1909): over F = C, FTA (4.13) splits every minpoly(T) into degree-1 factors, so the hypothesis of 6.37 always holds.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'By 6.37, every complex operator is unitarily upper-triangularizable: M(T) is upper-triangular in some ONB.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 8: 6.39-6.43
  (function () {
    if (!document.getElementById('s-riesz-representation-theorem-639-643')) return;
    const s = new Scene('#s-riesz-representation-theorem-639-643');
    F.title(s, 'Sections 6.39-6.43: every linear functional is ⟨·, v⟩: the Riesz representation theorem');
    const A = plane({ x: 50, y: 88, w: 400, h: 340, xr: [-1.6, 2.9], yr: [-1.2, 2.6] });
    const Pt = plane({ x: 66, y: 100, w: 368, h: 300, xr: [-1.1, 1.1], yr: [-0.12, 1.15], equal: false, ticks: { x: [-1, -0.5, 0.5, 1], y: [1] } });
    const cx = 710, O = [0, 0], e1 = [0.6, 0.8], e2 = [-0.8, 0.6], v = [2, 1], u = [1, 2];
    const phi = q => 2 * q[0] + q[1];
    const L = F.layer(s, (ctx, p) => {
      LP(ctx, null, C.GREY_D); RP(ctx, null, C.GREY_D);
      fade(ctx, 1 - G(p, 4), () => {
        head(ctx, ['level lines of φ(x, y) = 2x + y', 'φ on an orthonormal basis', 'v = conj(φ(e_{1}))e_{1} + conj(φ(e_{2}))e_{2}', 'a second representer would differ by 0'][Math.min(3, Math.round(p.st))], 250, 74, C.GREY_A);
        A.draw(ctx);
        // level lines 2x + y = c, all perpendicular to v
        clipP(ctx, A, () => {
          for (let c = -3; c <= 6; c++) {
            const hi = (c === 4 && W(p, 0) > 0.5) || ((c === 2 || c === -1) && W(p, 1) > 0.5);
            seg(ctx, A.X(-3), A.Y(c + 6), A.X(4), A.Y(c - 8), hi ? K.f : C.MAROON, { width: hi ? 2.4 : 1, dash: hi ? [] : [5, 5] });
          }
        });
        [0, 2, 4].forEach(c => {
          const y = 2.45, x = (c - y) / 2;
          if (x > -1.5 && x < 2.8) tx(ctx, 'φ = ' + c, A.X(x) + 4, A.Y(y), { size: 13, color: C.MAROON_A, align: 'left' });
        });
        // the representer v, normal to the level lines
        fade(ctx, 1 - W(p, 1) * 0.6, () => {
          arr(ctx, A, O, v, K.v, { width: 3.6 });
          tx(ctx, W(p, 3) > 0.5 ? 'v_{1} = (2, 1)' : 'v = (2, 1)', A.X(2) + 6, A.Y(1) + 18, { size: 15.5, color: K.v, align: 'left' });
        });
        fade(ctx, W(p, 0), () => {
          arr(ctx, A, O, u, C.WHITE, { width: 2.6 });
          tx(ctx, 'u = (1, 2)', A.X(1) - 8, A.Y(2) - 8, { size: 15.5, color: C.WHITE, align: 'right' });
          const f = [1.6, 0.8];   // foot of u on span(v): (4/5)v
          seg(ctx, A.X(f[0]), A.Y(f[1]), A.X(1), A.Y(2), C.GREY_B, { dash: [4, 4], width: 1.4 });
          raP(ctx, A, f, [-2, -1], [-1, 2], 11);
          tx(ctx, 'φ(u) = ⟨u, v⟩ = 2 + 2 = 4', 250, 452, { size: 15.5, color: K.f });
        });
        fade(ctx, W(p, 1) + W(p, 2), () => {
          arr(ctx, A, O, e1, K.hi, { width: 3.4 }); arr(ctx, A, O, e2, K.hi, { width: 3.4 });
          raP(ctx, A, O, e1, e2, 12);
          tx(ctx, 'e_{1}', A.X(0.6) - 8, A.Y(0.8) - 10, { size: 15.5, color: K.hi, align: 'right' });
          tx(ctx, 'e_{2}', A.X(-0.8) - 8, A.Y(0.6) + 6, { size: 15.5, color: K.hi, align: 'right' });
        });
        fade(ctx, W(p, 1), () => {
          dot(ctx, A.X(0.6), A.Y(0.8), K.f, 5); dot(ctx, A.X(-0.8), A.Y(0.6), K.f, 5);
          tx(ctx, 'φ(e_{1}) = 1.2 + 0.8 = 2,  φ(e_{2}) = -1.6 + 0.6 = -1', 250, 452, { size: 15, color: K.f });
        });
        fade(ctx, W(p, 2), () => {
          const a = [1.2, 1.6];
          arr(ctx, A, O, a, K.s, { width: 2.8, dash: [6, 4] });
          arr(ctx, A, a, v, K.s, { width: 2.8, dash: [6, 4] });
          raP(ctx, A, a, [-0.6, -0.8], [0.8, -0.6], 11);
          tx(ctx, '2e_{1}', A.X(1.2) - 2, A.Y(1.6) - 12, { size: 15, color: K.s });
          tx(ctx, '-e_{2}', A.X(1.6) + 10, A.Y(1.3) - 4, { size: 15, color: K.s, align: 'left' });
          tx(ctx, 'v = 2e_{1} - e_{2} = (2, 1): the same v', 250, 452, { size: 15, color: K.v });
        });
        fade(ctx, W(p, 3), () => {
          const v2 = [1.4, 1.8], d = [0.6, -0.8];
          arr(ctx, A, O, v2, K.bad, { width: 3, dash: [7, 5] });
          tx(ctx, 'v_{2} = (1.4, 1.8)', A.X(1.4) - 8, A.Y(1.8) - 8, { size: 15.5, color: K.bad, align: 'right' });
          arr(ctx, A, v2, v, K.hi, { width: 2.6 });
          arr(ctx, A, O, d, K.hi, { width: 2.6 });
          tx(ctx, 'v_{1} - v_{2} = (0.6, -0.8)', A.X(0.6) + 8, A.Y(-0.8) + 6, { size: 15, color: K.hi, align: 'left' });
          tx(ctx, 'u = v_{1} - v_{2}:  ⟨u, v_{1}⟩ = 0.4,  ⟨u, v_{2}⟩ = -0.6', 250, 452, { size: 14.5, color: K.hi });
        });
      });
      // ---- right panel
      fade(ctx, W(p, 0), () => {
        head(ctx, '6.39-6.41: u ↦ ⟨u, v⟩ is in V′ = L(V, F)', cx, 82, K.f);
        sans(ctx, 'linear in u by 6.6(a); its level sets are lines ⊥ v', cx, 112, C.GREY_A);
        tx(ctx, 'R^{2}:  φ(x, y) = 2x + y = ⟨(x, y), (2, 1)⟩', cx, 150, { size: 15.5, color: K.f });
        tx(ctx, 'R^{3}:  2z_{1} - 5z_{2} + z_{3} = ⟨z, (2, -5, 1)⟩', cx, 190, { size: 15.5, color: K.f });
        head(ctx, 'caution over C', cx, 246, K.bad);
        tx(ctx, 'φ(z) = 2z_{1} - 5i z_{2} + z_{3} = ⟨z, (2, 5i, 1)⟩', cx, 280, { size: 15.5, color: C.GREY_A });
        tx(ctx, 'since ⟨z, v⟩ = z_{1}conj(v_{1}) + z_{2}conj(v_{2}) + z_{3}conj(v_{3})', cx, 312, { size: 14, color: C.GREY_B });
        tx(ctx, 'and conj(5i) = -5i', cx, 340, { size: 15, color: K.bad });
        sans(ctx, 'v = (2, -5i, 1) would give 2z_{1} + 5i z_{2} + z_{3}', cx, 380, C.GREY_B);
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, '6.42 existence: take an ONB', cx, 82, K.hi);
        tx(ctx, 'e_{1} = (0.6, 0.8),  e_{2} = (-0.8, 0.6)', cx, 116, { size: 15.5, color: K.hi });
        tx(ctx, 'u = ⟨u, e_{1}⟩e_{1} + .. + ⟨u, e_{n}⟩e_{n}  (6.30a)', cx, 156, { size: 15.5, color: C.GREY_A });
        tx(ctx, 'φ(u) = ⟨u, e_{1}⟩φ(e_{1}) + .. + ⟨u, e_{n}⟩φ(e_{n})', cx, 190, { size: 15.5, color: K.f });
        tx(ctx, 'here φ(e_{1}) = 2,  φ(e_{2}) = -1', cx, 236, { size: 16, color: K.f });
        tx(ctx, 'u = (1, 2):  ⟨u, e_{1}⟩ = 2.2,  ⟨u, e_{2}⟩ = 0.4', cx, 278, { size: 15, color: C.GREY_B });
        tx(ctx, 'φ(u) = 2.2 · 2 + 0.4 · (-1) = 4', cx, 310, { size: 16, color: K.f });
        sans(ctx, 'e_{1} lies on the line φ = 2, e_{2} on φ = -1', cx, 356, C.GREY_B);
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, '6.43: move φ(e_{k}) into slot 2', cx, 82, K.hi);
        tx(ctx, 'c⟨u, e_{k}⟩ = ⟨u, conj(c) e_{k}⟩', cx, 118, { size: 16, color: C.GREY_A });
        rows(ctx, [['φ(u) = ⟨u, conj(φ(e_{1}))e_{1} + .. + conj(φ(e_{n}))e_{n}⟩', K.f], ['= ⟨u, v⟩', K.v, 16]], cx, 160, { lh: 30 });
        tx(ctx, 'v = 2e_{1} - e_{2}', cx, 240, { size: 16, color: K.s });
        tx(ctx, '= (1.2 + 0.8, 1.6 - 0.6) = (2, 1)', cx, 270, { size: 16, color: K.v });
        sans(ctx, 'the formula rebuilds the normal vector of the level lines', cx, 318, C.GREY_B);
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, '6.42 uniqueness', cx, 82, K.hi);
        rows(ctx, [['⟨u, v_{1}⟩ = ⟨u, v_{2}⟩ for all u', C.GREY_A], ['⇒ ⟨u, v_{1} - v_{2}⟩ = 0 for all u', C.GREY_A], ['u = v_{1} - v_{2}:  ||v_{1} - v_{2}||^{2} = 0', K.hi], ['⇒ v_{1} = v_{2}', K.s]], cx, 118, { lh: 30 });
        tx(ctx, 'the candidate v_{2}: ⟨u, v_{1}⟩ - ⟨u, v_{2}⟩ = 1 ≠ 0', cx, 256, { size: 15, color: K.bad });
        head(ctx, 'basis-free', cx, 306, K.hi);
        tx(ctx, 'standard basis: φ(1, 0) = 2,  φ(0, 1) = 1', cx, 340, { size: 15, color: K.f });
        tx(ctx, 'v = 2(1, 0) + 1(0, 1) = (2, 1) again', cx, 370, { size: 15, color: K.v });
      });
      // ---- step 4: point evaluation on C[-1, 1]
      fade(ctx, G(p, 4), () => {
        head(ctx, 'tent spikes f_{m}(x) = max(0, 1 - m|x|)', 250, 74, C.GREY_A);
        Pt.draw(ctx);
        [[2, K.v], [4, K.w], [8, K.s], [16, K.hi]].forEach(([m, col]) => {
          curve(ctx, Pt, x => Math.max(0, 1 - m * Math.abs(x)), -1, 1, col, { width: 2.4, n: 400 });
        });
        [[2, K.v], [4, K.w], [8, K.s], [16, K.hi]].forEach(([m, col], i) => {
          seg(ctx, Pt.X(0.5), Pt.Y(0.95 - 0.12 * i), Pt.X(0.6), Pt.Y(0.95 - 0.12 * i), col, { width: 3 });
          tx(ctx, 'm = ' + m, Pt.X(0.64), Pt.Y(0.95 - 0.12 * i), { size: 14.5, color: col, align: 'left' });
        });
        dot(ctx, Pt.X(0), Pt.Y(1), K.f, 6);
        tx(ctx, 'f_{m}(0) = 1 for every m', Pt.X(-0.08), Pt.Y(1) - 2, { size: 14.5, color: K.f, align: 'right' });
        sans(ctx, 'the spikes keep height 1 while their area shrinks', 250, 452, C.GREY_B, { size: 13.5 });
        head(ctx, 'Ex 6B.22: φ(f) = f(0) on C[-1, 1]', cx, 82, K.bad);
        tx(ctx, '||f_{m}||^{2} = ∫_{-1}^{1} f_{m}^{2} = 2/(3m)', cx, 118, { size: 16, color: C.GREY_A });
        const c1 = 620, c2 = 710, c3 = 810;
        sans(ctx, 'm', c1, 156, C.GREY_A); sans(ctx, '||f_{m}||', c2, 156, C.GREY_A); sans(ctx, 'f_{m}(0)', c3, 156, C.GREY_A);
        [[2, '0.577'], [4, '0.408'], [8, '0.289'], [16, '0.204']].forEach(([m, nm], i) => {
          const y = 186 + i * 26;
          tx(ctx, String(m), c1, y, { size: 15, color: C.GREY_A }); tx(ctx, nm, c2, y, { size: 15, color: K.s }); tx(ctx, '1', c3, y, { size: 15, color: K.f });
        });
        rows(ctx, [['if f(0) = ⟨f, g⟩ for some g:', C.GREY_A, 14.5, 'sans'], ['1 = f_{m}(0) ≤ ||f_{m}|| ||g|| → 0', K.bad, 16]], cx, 316, { lh: 30 });
        sans(ctx, 'impossible: φ has no representer in C[-1, 1]', cx, 386, K.bad);
        sans(ctx, 'finite dimension is what 6.42 needs', cx, 414, C.GREY_B);
      });
    }, { st: 0 });
    const n = F.note(s, 'Caution on conjugation: in C^{3}, φ(z) = 2z_{1} − 5i z_{2} + z_{3} = ⟨z, v⟩ with v = (2, 5i, 1), since slot 2 is conjugated.');
    s.step('6.39-6.41 Every fixed v ∈ V defines a linear functional u ↦ ⟨u, v⟩ in V′ (by 6.6a)', t => {
      F.say(t, n, 'Caution on conjugation: in C^{3}, φ(z) = 2z_{1} − 5i z_{2} + z_{3} = ⟨z, v⟩ with v = (2, 5i, 1), since slot 2 is conjugated.');
    });
    s.step('6.42 Existence proof: pick an orthonormal basis e<sub>1</sub>, …, e<sub>n</sub> of finite-dimensional V (6.35).', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Expand u = ⟨u, e_{1}⟩e_{1} + ⋯ + ⟨u, e_{n}⟩e_{n} (6.30a) and apply linear φ: φ(u) = sum ⟨u, e_{k}⟩ φ(e_{k}).');
    });
    s.step('6.43 Pull scalars φ(e<sub>k</sub>) into the second slot of the inner product using ⟨u, conj(c) e<sub>k</sub>⟩ = c⟨u, e<sub>k</sub>⟩.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'φ(u) = ⟨u, conj(φ(e_{1}))e_{1} + ⋯ + conj(φ(e_{n}))e_{n}⟩ → defines v ∈ V.');
    });
    s.step('6.42 Uniqueness proof: if ⟨u, v<sub>1</sub>⟩ = ⟨u, v<sub>2</sub>⟩ for all u ∈ V, then ⟨u, v<sub>1</sub> − v<sub>2</sub>⟩ = 0 for all u ∈ V.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Substitute u = v_{1} − v_{2} to get ‖v_{1} − v_{2}‖^{2} = 0 ⇒ v_{1} = v_{2} (so v does not depend on the chosen ONB).');
    });
    s.step('Ex 6B.22 Why finite-dimensionality is essential: on infinite-dim C[−1, 1] with ⟨f, g⟩ = ∫<sub>−1</sub><sup>1</sup> fg, some linear functionals have no representer.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Point evaluation φ(f) = f(0) has no representer g ∈ C[−1, 1]: tent spikes f_{m} have f_{m}(0) = 1 but ‖f_{m}‖ → 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 9: 6.44-6.45, Ex 6B.11-12
  (function () {
    if (!document.getElementById('s-riesz-polynomial-projection-644-645')) return;
    const s = new Scene('#s-riesz-polynomial-projection-644-645');
    F.title(s, 'Example 6.44 and Exercise 6B.11: computing Riesz representers in spaces of polynomials');
    const PI = Math.PI, P2 = PI * PI;
    const cosp = t => Math.cos(PI * t);
    const q2 = x => 15 / (2 * P2) * (1 - 3 * x * x);
    const q5 = x => 105 / (8 * P2 * P2) * ((27 - 2 * P2) + (24 * P2 - 270) * x * x + (315 - 30 * P2) * x ** 4);
    const qh = x => -1.5 + 15 * x - 15 * x * x;
    const PF = plane({ x: 66, y: 96, w: 368, h: 330, xr: [-1.1, 1.1], yr: [-1.75, 1.3], equal: false, ticks: { x: [-1, 1], y: [-1, 1] } });
    const Pa = plane({ x: 66, y: 98, w: 368, h: 160, xr: [-1.1, 1.1], yr: [-1.15, 1.15], equal: false, ticks: { x: [-1, 1] } });
    const Pb = plane({ x: 66, y: 290, w: 368, h: 150, xr: [-1.1, 1.1], yr: [-1.1, 1.1], equal: false, ticks: { x: [-1, 1] } });
    const PH = plane({ x: 76, y: 96, w: 348, h: 330, xr: [-0.08, 1.08], yr: [-1.8, 2.6], equal: false, ticks: { x: [0.5, 1], y: [-1, 1, 2] } });
    const cx = 710;
    const L = F.layer(s, (ctx, p) => {
      LP(ctx, null, C.GREY_D); RP(ctx, null, C.GREY_D);
      const key = (P, i, str, col) => {
        seg(ctx, P.X(-1.02), P.Y(1.15 - 0.2 * i), P.X(-0.9), P.Y(1.15 - 0.2 * i), col, { width: 3 });
        tx(ctx, str, P.X(-0.86), P.Y(1.15 - 0.2 * i), { size: 14.5, color: col, align: 'left' });
      };
      // ---- steps 0, 2, 3: cos(πt) and its representers on [-1, 1]
      fade(ctx, W(p, 0) + W(p, 2) + W(p, 3), () => {
        head(ctx, p.st < 1 ? 'the kernel cos(πt) is not a polynomial' : (p.st < 2.5 ? 'q ∈ P_{2}(R) against cos(πt)' : 'q_{5} ∈ P_{5}(R) hugs cos(πt)'), 250, 74, C.GREY_A);
        PF.draw(ctx);
        curve(ctx, PF, cosp, -1, 1, K.f, { width: 3 });
        key(PF, 0, 'cos(πt)', K.f);
        fade(ctx, W(p, 0), () => {
          tx(ctx, 'φ(p) = ∫_{-1}^{1} p(t) cos(πt) dt', 250, 418, { size: 15.5, color: K.f });
          sans(ctx, 'cos(πt) ∉ P_{2}(R): it cannot be the representer', 250, 452, K.bad, { size: 13.5 });
        });
        fade(ctx, W(p, 2) + W(p, 3), () => {
          curve(ctx, PF, q2, -1, 1, K.p, { width: 2.8 });
          dot(ctx, PF.X(0), PF.Y(q2(0)), K.p, 5);
          tx(ctx, 'q(0) = 0.760', PF.X(0.3), PF.Y(1.0), { size: 14.5, color: K.p, align: 'left' });
          key(PF, 1, 'q ∈ P_{2}(R)', K.p);
          tx(ctx, 'q(±1) = -1.520', PF.X(0.95), PF.Y(-1.52) + 4, { size: 14.5, color: K.p, align: 'right' });
          fade(ctx, W(p, 3), () => {
            curve(ctx, PF, q5, -1, 1, K.hi, { width: 2.4, dash: [7, 4] });
            key(PF, 2, 'q_{5} ∈ P_{5}(R)', K.hi);
          });
          sans(ctx, W(p, 3) > 0.5 ? 'q_{5}(0) = 0.978,  q_{5}(±1) = -0.937' : 'cos(πt) - q is orthogonal to all of P_{2}(R)', 250, 452, W(p, 3) > 0.5 ? K.hi : K.p, { size: 13.5 });
        });
      });
      // ---- step 1: the odd and zero-mean integrals vanish
      fade(ctx, W(p, 1), () => {
        head(ctx, 'two integrals that vanish', 250, 74, C.GREY_A);
        Pa.draw(ctx); Pb.draw(ctx);
        area(ctx, Pa, cosp, -1, 1, K.s, K.bad, 0.3);
        curve(ctx, Pa, cosp, -1, 1, K.f, { width: 2.6 });
        tx(ctx, 'cos(πt):  ∫ = 0', Pa.X(0.45), Pa.Y(0.8), { size: 14.5, color: K.f, align: 'left' });
        const g = t => t * cosp(t);
        area(ctx, Pb, g, -1, 1, K.s, K.bad, 0.3);
        curve(ctx, Pb, g, -1, 1, K.f, { width: 2.6 });
        tx(ctx, 't cos(πt) is odd:  ∫ = 0', Pb.X(0.2), Pb.Y(0.75), { size: 14.5, color: K.f, align: 'left' });
        sans(ctx, 'green and red areas cancel in each panel', 250, 456, C.GREY_B, { size: 13.5 });
      });
      // ---- step 4: point evaluation on [0, 1]
      fade(ctx, G(p, 4), () => {
        head(ctx, 'on [0, 1]: q represents p ↦ p(1/2)', 250, 74, C.GREY_A);
        PH.draw(ctx);
        seg(ctx, PH.X(0.5), PH.Y(-1.8), PH.X(0.5), PH.Y(2.6), C.GREY_C, { dash: [4, 4], width: 1.2 });
        curve(ctx, PH, qh, 0, 1, K.p, { width: 3 });
        curve(ctx, PH, x => x * x, 0, 1, K.v, { width: 2.2, dash: [6, 4] });
        dot(ctx, PH.X(0.5), PH.Y(2.25), K.p, 5);
        tx(ctx, 'q(1/2) = 2.25', PH.X(0.5) + 10, PH.Y(2.25) - 12, { size: 14.5, color: K.p, align: 'left' });
        tx(ctx, 'q(0) = q(1) = -1.5', PH.X(0.53), PH.Y(-1.55), { size: 14.5, color: K.p, align: 'left' });
        tx(ctx, 'p = x^{2}', PH.X(0.98), PH.Y(0.96) - 8, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, '∫_{0}^{1} x^{2} q = 1/4 = p(1/2)', 250, 452, { size: 15, color: K.s });
      });
      // ---- right panel
      fade(ctx, W(p, 0), () => {
        head(ctx, '6.44: V = P_{2}(R),  ⟨p, q⟩ = ∫_{-1}^{1} pq', cx, 82, K.hi);
        tx(ctx, 'φ(p) = ∫_{-1}^{1} p(t) cos(πt) dt', cx, 120, { size: 16, color: K.f });
        sans(ctx, 'φ is linear on the finite-dimensional V,', cx, 160, C.GREY_A);
        sans(ctx, 'so 6.42 gives one q ∈ P_{2}(R) with φ(p) = ⟨p, q⟩', cx, 184, C.GREY_A);
        tx(ctx, 'q = cos(πt) is not allowed: cos(πt) ∉ V', cx, 232, { size: 16, color: K.bad });
        sans(ctx, 'the representer must lie in V itself', cx, 262, K.bad);
        sans(ctx, 'next: build q from the Legendre ONB (6.34)', cx, 320, C.GREY_B);
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, '6.43 with the Legendre ONB of 6.34', cx, 82, K.hi);
        rows(ctx, [['e_{1} = √(1/2),  e_{2} = √(3/2) x', K.hi], ['e_{3} = √(45/8)(x^{2} - 1/3)', K.hi]], cx, 116, { lh: 28 });
        tx(ctx, 'q = φ(e_{1})e_{1} + φ(e_{2})e_{2} + φ(e_{3})e_{3}', cx, 186, { size: 16, color: K.p });
        sans(ctx, '(real scalars: conj does nothing)', cx, 212, C.GREY_B);
        tx(ctx, 'φ(e_{1}) = √(1/2) ∫_{-1}^{1} cos(πt) dt = 0', cx, 256, { size: 15.5, color: K.s });
        tx(ctx, 'φ(e_{2}) = √(3/2) ∫_{-1}^{1} t cos(πt) dt = 0', cx, 290, { size: 15.5, color: K.s });
        sans(ctx, 'the second integrand is odd on [-1, 1]', cx, 320, C.GREY_B);
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, 'only e_{3} survives', cx, 82, K.hi);
        tx(ctx, '∫_{-1}^{1} (t^{2} - 1/3) cos(πt) dt = -4/π^{2}', cx, 118, { size: 16, color: K.f });
        tx(ctx, 'q = φ(e_{3})e_{3} = (45/8)(-4/π^{2})(x^{2} - 1/3)', cx, 158, { size: 15.5, color: K.p });
        tx(ctx, '= (15/(2π^{2}))(1 - 3x^{2})', cx, 190, { size: 17, color: K.p });
        tx(ctx, '-4/π^{2} = -0.405,  15/(2π^{2}) = 0.760', cx, 236, { size: 15, color: C.GREY_B });
        sans(ctx, 'check: ∫ t^{k} q = ∫ t^{k} cos(πt) for k = 0, 1, 2', cx, 280, K.s);
        sans(ctx, 'preview of 6C: q is the orthogonal projection', cx, 324, C.GREY_A);
        sans(ctx, 'of cos(πt) onto P_{2}(R)', cx, 346, C.GREY_A);
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, 'the same on P_{5}(R)', cx, 82, K.hi);
        sans(ctx, 'the odd terms e_{2}, e_{4}, e_{6} still give 0', cx, 114, C.GREY_A);
        tx(ctx, 'q_{5}(x) = (105/(8π^{4})) [ (27 - 2π^{2})', cx, 156, { size: 15.5, color: K.hi });
        tx(ctx, '+ (24π^{2} - 270)x^{2} + (315 - 30π^{2})x^{4} ]', cx, 186, { size: 15.5, color: K.hi });
        tx(ctx, 'q_{5}(x) ≈ 0.978 - 4.464x^{2} + 2.548x^{4}', cx, 230, { size: 15.5, color: C.GREY_B });
        sans(ctx, 'Listing 6.2: ∫ t^{k} q_{5} = ∫ t^{k} cos(πt), k = 0, .., 5', cx, 276, K.s);
        sans(ctx, 'largest gap |q_{5} - cos(πt)| on [-1, 1]: 0.063', cx, 310, C.GREY_B);
      });
      fade(ctx, G(p, 4), () => {
        head(ctx, 'Ex 6B.11: ⟨p, q⟩ = ∫_{0}^{1} pq on P_{2}(R)', cx, 82, K.hi);
        sans(ctx, 'shifted Legendre ONB on [0, 1]:', cx, 114, C.GREY_A);
        tx(ctx, '1,  √12 (x - 1/2),  √180 (x^{2} - x + 1/6)', cx, 142, { size: 15.5, color: K.hi });
        tx(ctx, 'values at 1/2:  1,  0,  -√180/12', cx, 176, { size: 15.5, color: K.f });
        rows(ctx, [['q = 1 · 1 + 0 + (-√180/12)√180 (x^{2} - x + 1/6)', K.p], ['= 1 - 15(x^{2} - x + 1/6)', K.p], ['= -3/2 + 15x - 15x^{2}', K.p, 17]], cx, 218, { lh: 30 });
        tx(ctx, '∫_{0}^{1} q = 1,  ∫_{0}^{1} xq = 1/2,  ∫_{0}^{1} x^{2}q = 1/4', cx, 330, { size: 15, color: K.s });
        sans(ctx, 'exactly p(1/2) for p = 1, x, x^{2}', cx, 360, K.s);
        sans(ctx, 'a reproducing kernel for the point 1/2', cx, 396, C.GREY_B);
      });
    }, { st: 0 });
    const n = F.note(s, 'You cannot take q(t) = cos(π t) because cos(π t) is not in V = P_{2}(R); the representer has to lie in V.');
    s.step('6.44 Subtlety: on V = P<sub>2</sub>(R) with ⟨p, q⟩ = ∫<sub>−1</sub><sup>1</sup> pq, φ(p) = ∫<sub>−1</sub><sup>1</sup> p(t)cos(π t)dt is linear, so Riesz gives a unique q ∈ P<sub>2</sub>(R).', t => {
      F.say(t, n, 'You cannot take q(t) = cos(π t) because cos(π t) is not in V = P_{2}(R); the representer has to lie in V.');
    });
    s.step('6.44 Plug Legendre ONB e<sub>1</sub> = √(1/2), e<sub>2</sub> = √(3/2)x, e<sub>3</sub> = √(45/8)(x<sup>2</sup> − 1/3) from 6.34 into formula 6.43.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'φ(e_{1}) = 0 (∫_{−1}^{1} cos(π t)dt = 0) and φ(e_{2}) = 0 (odd integrand t cos(π t) on [−1, 1]).');
    });
    s.step('6.44 Only e<sub>3</sub> survives: ∫<sub>−1</sub><sup>1</sup> (t<sup>2</sup> − 1/3)cos(π t)dt = −4/π<sup>2</sup> → q(x) = (45/8)(−4/π<sup>2</sup>)(x<sup>2</sup> − 1/3) = (15/(2 π<sup>2</sup>))(1 − 3x<sup>2</sup>).', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Preview of Section 6C: q is literally the L^{2} orthogonal projection of cos(π t) onto P_{2}(R).');
    });
    s.step('6.44 On P<sub>5</sub>(R), odd terms e<sub>2</sub>, e<sub>4</sub>, e<sub>6</sub> still vanish and 6.43 yields q<sub>5</sub>(x) = (105/(8 π<sup>4</sup>))((27 − 2 π<sup>2</sup>) + (24 π<sup>2</sup> − 270)x<sup>2</sup> + (315 − 30 π<sup>2</sup>)x<sup>4</sup>).', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Verified numerically in Listing 6.2: int t^{k} q_{5} matches int t^{k} cos(π t) for every k = 0, …, 5.');
    });
    s.step('Ex 6B.11 Reproducing kernel in finite dim: on P<sub>2</sub>(R) with ⟨p, q⟩ = ∫<sub>0</sub><sup>1</sup> pq, point evaluation p ↦ p(1/2) is represented by q(x) = −3/2 + 15x − 15x<sup>2</sup>.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Formula 6.43 on shifted Legendre ONB 1, √(12)(x-1/2), √(180)(x^{2}-x+1/6) gives q = −3/2 + 15x − 15x^{2}.');
    });
    s.done();
  })();
})();
