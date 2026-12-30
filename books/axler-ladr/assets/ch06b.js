/* Axler, Linear Algebra Done Right 4e, ch06b - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, lerp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  // On this page a subspace U is purple and its orthogonal complement U^perp is teal.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, Up: C.TEAL, f: C.MAROON, poly: C.ORANGE, bad: C.RED, hi: C.YELLOW };

  // Left-aligned text line.
  function lt(ctx, str, x, y, color, size) { tx(ctx, str, x, y, { size: size || 14.5, color: color || C.GREY_A, align: 'left' }); }
  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) { ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore(); }
  // The line through point (px, py) with direction (dx, dy) in plane P, clipped to the box.
  function lineP(ctx, P, dx, dy, color, o = {}) {
    const px = o.px || 0, py = o.py || 0, T = 40;
    clipP(ctx, P, () => seg(ctx, P.X(px - T * dx), P.Y(py - T * dy), P.X(px + T * dx), P.Y(py + T * dy), color, o));
  }
  // Right-angle mark at stage point (x, y) between stage directions d1 and d2, side s.
  function ra(ctx, x, y, d1, d2, color, s = 11) {
    const n1 = Math.hypot(d1[0], d1[1]) || 1, n2 = Math.hypot(d2[0], d2[1]) || 1;
    const a = [d1[0] / n1 * s, d1[1] / n1 * s], b = [d2[0] / n2 * s, d2[1] / n2 * s];
    ctx.save(); ctx.strokeStyle = color || C.GREY_A; ctx.lineWidth = 1.6; ctx.beginPath();
    ctx.moveTo(x + a[0], y + a[1]); ctx.lineTo(x + a[0] + b[0], y + a[1] + b[1]); ctx.lineTo(x + b[0], y + b[1]); ctx.stroke(); ctx.restore();
  }
  // Right-angle mark in plane P at data point q between data directions d1 and d2.
  function raP(ctx, P, q, d1, d2, color, s) { ra(ctx, P.X(q[0]), P.Y(q[1]), [d1[0], -d1[1]], [d2[0], -d2[1]], color, s); }
  // Arrow between data points of plane P.
  function vP(ctx, P, a, b, color, o) { vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o); }
  function dP(ctx, P, a, color, r, o) { dot(ctx, P.X(a[0]), P.Y(a[1]), color, r || 5, o); }
  function tP(ctx, P, a, str, dx, dy, color, o = {}) { tx(ctx, str, P.X(a[0]) + dx, P.Y(a[1]) + dy, Object.assign({ size: 15, color }, o)); }
  // Oblique projection of R^3: e_1 toward the viewer (down-left), e_2 to the right, e_3 up.
  function proj3(ox, oy, k) { return (x, y, z) => [ox + k * (-0.55 * x + 0.95 * y), oy + k * (0.42 * x + 0.18 * y - z)]; }
  // A filled polygon with outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The graph of f on [a, b] in plane P, drawn up to fraction u of the interval.
  function curve(ctx, P, f, a, b, color, o = {}) {
    const u = o.u ?? 1, n = o.n || 300;
    if (u <= 0.001) return;
    clipP(ctx, P, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.6; ctx.setLineDash(o.dash || []); ctx.beginPath();
      for (let i = 0; i <= n; i++) { const x = a + (b - a) * u * i / n; const X = P.X(x), Y = P.Y(f(x)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.restore();
    });
  }
  // Shade the region between the graphs of f and g on [a, b].
  function band(ctx, P, f, g, a, b, color, alpha) {
    clipP(ctx, P, () => {
      ctx.save(); ctx.globalAlpha *= alpha ?? 0.3; ctx.fillStyle = color; ctx.beginPath();
      const n = 240;
      for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n; i ? ctx.lineTo(P.X(x), P.Y(f(x))) : ctx.moveTo(P.X(x), P.Y(f(x))); }
      for (let i = n; i >= 0; i--) { const x = a + (b - a) * i / n; ctx.lineTo(P.X(x), P.Y(g(x))); }
      ctx.closePath(); ctx.fill(); ctx.restore();
    });
  }
  // A small loop arrow above (x, y): "maps to itself".
  function loop(ctx, x, y, color) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y - 17, 10, 0.75 * Math.PI, 2.35 * Math.PI); ctx.stroke(); ctx.restore();
    const ex = x + 10 * Math.cos(2.35 * Math.PI), ey = y - 17 + 10 * Math.sin(2.35 * Math.PI);
    vec(ctx, ex - 3, ey - 4, ex, ey, color, { head: 7, width: 2 });
  }
  const sqrt = Math.sqrt;

  // ---------------------------------------------------------------- Scene 1: 6.46-6.54
  (function () {
    if (!document.getElementById('s-orthogonal-complement-direct-sum-646-654')) return;
    const s = new Scene('#s-orthogonal-complement-direct-sum-646-654');
    F.title(s, '6.46-6.54: the orthogonal complement U^{⊥} in R^{3}, the direct sum of U and U^{⊥}, and (U^{⊥})^{⊥} = U');
    const Q = proj3(262, 300, 54);
    const O = Q(0, 0, 0);
    const v = [1.5, 2, 2], u = [1.5, 2, 0];
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 24, 50, 476, 422, { title: 'V = R^{3} with the dot product', color: C.GREY_C });
      // faint coordinate axes for e_1, e_2
      seg(ctx, ...Q(-2.6, 0, 0), ...Q(3, 0, 0), C.GREY_D, { width: 1.2 });
      seg(ctx, ...Q(0, -2.6, 0), ...Q(0, 3, 0), C.GREY_D, { width: 1.2 });
      tx(ctx, 'x_{1}', ...Q(3.25, 0, 0), { size: 13.5, color: C.GREY_C });
      tx(ctx, 'x_{2}', ...Q(0, 3.25, 0), { size: 13.5, color: C.GREY_C });
      // step 2 on: the subspace U = span(e_1, e_2)
      fade(ctx, p.U, () => {
        poly(ctx, [Q(-2.6, -2.6, 0), Q(2.6, -2.6, 0), Q(2.6, 2.6, 0), Q(-2.6, 2.6, 0)], K.U, { fa: 0.13 + 0.1 * p.dd });
        if (p.dd > 0.01) fade(ctx, p.dd, () => poly(ctx, [Q(-2.6, -2.6, 0), Q(2.6, -2.6, 0), Q(2.6, 2.6, 0), Q(-2.6, 2.6, 0)], K.hi, { fa: 0, width: 2.4 }));
        if (p.zero < 0.5) tx(ctx, p.dd > 0.5 ? '(U^{⊥})^{⊥} = U' : 'U = span(e_{1}, e_{2})', ...Q(2.2, -2.5, 0), { size: 15, color: p.dd > 0.5 ? K.hi : K.U, align: 'left' });
      });
      // step 1: the subset {a, b} and the plane {a}^perp
      fade(ctx, 1 - p.U, () => {
        const n = [-1 / sqrt(5), 2 / sqrt(5), 0], P = (s1, z) => Q(s1 * n[0], s1 * n[1], z);
        poly(ctx, [P(-2.3, -1.5), P(2.3, -1.5), P(2.3, 2.6), P(-2.3, 2.6)], K.Up, { fa: 0.06, dash: [5, 4], width: 1.2 });
        tx(ctx, '{a}^{⊥}', P(2.3, -1.5)[0] + 6, P(2.3, -1.5)[1] - 12, { size: 15, color: K.Up, align: 'left' });
        vec(ctx, ...O, ...Q(2, 1, 0), K.U, { width: 3.2 });
        vec(ctx, ...O, ...Q(1, 2, 0), K.U, { width: 3.2 });
        tx(ctx, 'a', Q(2, 1, 0)[0] - 12, Q(2, 1, 0)[1] + 6, { size: 16, color: K.U });
        tx(ctx, 'b', Q(1, 2, 0)[0] + 12, Q(1, 2, 0)[1] + 4, { size: 16, color: K.U });
        ra(ctx, ...O, [Q(2, 1, 0)[0] - O[0], Q(2, 1, 0)[1] - O[1]], [0, -1], C.GREY_A, 10);
        ra(ctx, ...O, [Q(1, 2, 0)[0] - O[0], Q(1, 2, 0)[1] - O[1]], [0, -1], C.GREY_A, 10);
      });
      // U^perp: the x_3 axis (shrinks to {0} in step 5)
      const zl = 1 - p.zero;
      if (zl > 0.01) {
        seg(ctx, ...Q(0, 0, -2.1 * zl), ...Q(0, 0, 2.9 * zl), K.Up, { width: 3 + 1.5 * p.hl });
        tx(ctx, p.U > 0.5 ? 'U^{⊥} = span(e_{3})' : 'U^{⊥} = {a, b}^{⊥} = span(e_{3})', Q(0, 0, 2.9)[0] - 10, Q(0, 0, 2.9)[1] + 6, { size: 15, color: K.Up, align: 'right' });
      }
      fade(ctx, p.zero, () => {
        dot(ctx, ...O, K.Up, 7);
        tx(ctx, 'U^{⊥} = {0}', O[0] - 40, O[1] - 26, { size: 15, color: K.Up, align: 'right' });
        vec(ctx, ...O, ...Q(0, 0, 1), K.U, { width: 3.4 });
        tx(ctx, 'e_{3}', Q(0, 0, 1)[0] + 14, Q(0, 0, 1)[1], { size: 15, color: K.U });
        // the cube [-2, 2]^3 standing for all of V
        const c = (x, y, z) => Q(2 * x, 2 * y, 2 * z), E = [[0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]];
        ctx.save(); ctx.globalAlpha *= 0.7;
        for (const a of [-1, 1]) for (const b of [-1, 1]) {
          seg(ctx, ...c(-1, a, b), ...c(1, a, b), K.U, { width: 1.2, dash: [4, 4] });
          seg(ctx, ...c(a, -1, b), ...c(a, 1, b), K.U, { width: 1.2, dash: [4, 4] });
          seg(ctx, ...c(a, b, -1), ...c(a, b, 1), K.U, { width: 1.2, dash: [4, 4] });
        }
        ctx.restore(); void E;
        tx(ctx, 'U = span(e_{1}, e_{2}, e_{3}) = V', 262, 90, { size: 15, color: K.U, bold: true });
      });
      // step 2: ONB of U, v, u, w
      fade(ctx, p.U * (1 - 0.6 * p.zero), () => {
        vec(ctx, ...O, ...Q(1, 0, 0), K.U, { width: 3.4 });
        vec(ctx, ...O, ...Q(0, 1, 0), K.U, { width: 3.4 });
        tx(ctx, 'e_{1}', Q(1, 0, 0)[0] - 18, Q(1, 0, 0)[1] + 4, { size: 15, color: K.U });
        tx(ctx, 'e_{2}', Q(0, 1, 0)[0] - 2, Q(0, 1, 0)[1] + 16, { size: 15, color: K.U });
        // components of u along e_1 and e_2
        seg(ctx, ...Q(1.5, 0, 0), ...Q(1.5, 2, 0), C.GREY_B, { width: 1.3, dash: [4, 4] });
        seg(ctx, ...Q(0, 2, 0), ...Q(1.5, 2, 0), C.GREY_B, { width: 1.3, dash: [4, 4] });
        tx(ctx, '1.5', Q(1.5, 0, 0)[0] - 16, Q(1.5, 0, 0)[1] + 6, { size: 13.5, color: C.GREY_B });
        tx(ctx, '2', Q(0, 2, 0)[0] + 2, Q(0, 2, 0)[1] - 12, { size: 13.5, color: C.GREY_B });
        vec(ctx, ...O, ...Q(...v), K.v, { width: 3.2 });
        tx(ctx, 'v', Q(...v)[0] - 4, Q(...v)[1] - 14, { size: 16, color: K.v });
        vec(ctx, ...O, ...Q(...u), K.U, { width: 3.2 });
        tx(ctx, 'u', Q(...u)[0] + 12, Q(...u)[1] + 10, { size: 16, color: K.U });
        vec(ctx, ...Q(...u), ...Q(...v), K.Up, { width: 3.2 });
        tx(ctx, 'w', Q(1.5, 2, 1)[0] + 14, Q(1.5, 2, 1)[1], { size: 16, color: K.Up });
      });
      // step 3: right angles between w and e_1, e_2 at u
      fade(ctx, p.perp * (1 - p.zero), () => {
        const U0 = Q(...u), up = [0, -1];
        ra(ctx, ...U0, [Q(2.5, 2, 0)[0] - U0[0], Q(2.5, 2, 0)[1] - U0[1]], up, K.hi, 11);
        ra(ctx, ...U0, [Q(1.5, 3, 0)[0] - U0[0], Q(1.5, 3, 0)[1] - U0[1]], up, K.hi, 11);
      });
      // step 4: (U^perp)^perp = U, right angles at 0 between e_3 and the plane
      fade(ctx, p.dd * (1 - p.zero), () => {
        ra(ctx, ...O, [Q(1, 0, 0)[0] - O[0], Q(1, 0, 0)[1] - O[1]], [0, -1], K.hi, 12);
        ra(ctx, ...O, [Q(0, 1, 0)[0] - O[0], Q(0, 1, 0)[1] - O[1]], [0, -1], K.hi, 12);
      });
      // ---- right: the algebra, one block per step
      panel(ctx, 516, 50, 420, 422, { title: 'U^{⊥} = {v ∈ V : ⟨u, v⟩ = 0 for every u ∈ U}', color: K.Up });
      const X0 = 532;
      fade(ctx, 1 - 0.45 * p.U, () => {
        lt(ctx, 'subset U = {a, b}:  a = (2, 1, 0),  b = (1, 2, 0)', X0, 102, K.U);
        lt(ctx, 'U^{⊥}: 2x + y = 0 and x + 2y = 0, so v = (0, 0, z)', X0, 126);
        lt(ctx, 'U^{⊥} = span(e_{3}) is a subspace (6.46-6.47)', X0, 150, K.Up);
        lt(ctx, 'G = {a} ⊆ H = {a, b}  ⇒  H^{⊥} ⊆ G^{⊥} = {a}^{⊥}', X0, 174);
        lt(ctx, 'u ∈ U ∩ U^{⊥}  ⇒  ⟨u, u⟩ = 0  ⇒  u = 0', X0, 198);
      });
      fade(ctx, p.U, () => {
        lt(ctx, 'U = span(e_{1}, e_{2}),  v = (1.5, 2, 2)', X0, 232, K.U);
        lt(ctx, 'u = ⟨v, e_{1}⟩e_{1} + ⟨v, e_{2}⟩e_{2} = (1.5, 2, 0)', X0, 256);
        lt(ctx, 'w = v - u = (0, 0, 2)', X0, 280, K.Up);
      });
      fade(ctx, p.perp, () => {
        lt(ctx, '⟨w, e_{1}⟩ = 1.5 - 1.5 = 0,  ⟨w, e_{2}⟩ = 2 - 2 = 0', X0, 312);
        lt(ctx, 'V = U ⊕ U^{⊥},  dim U^{⊥} = 3 - 2 = 1', X0, 336, K.s);
      });
      fade(ctx, p.dd, () => {
        lt(ctx, '(U^{⊥})^{⊥} = span(e_{3})^{⊥} = span(e_{1}, e_{2}) = U', X0, 368, K.hi);
        lt(ctx, 'v ∈ (U^{⊥})^{⊥}: ⟨w, w⟩ = ⟨v, w⟩ - ⟨u, w⟩ = 0, so v = u', X0, 392);
      });
      fade(ctx, p.zero, () => {
        lt(ctx, 'U = V = R^{3}  ⇔  U^{⊥} = V^{⊥} = {0}', X0, 424, K.Up);
        lt(ctx, 'U^{⊥} = {0}  ⇒  U = {0}^{⊥} = V', X0, 448, K.Up);
      });
    }, { U: 0, perp: 0, dd: 0, hl: 0, zero: 0 });
    const n = F.note(s, 'And u ∈ U ∩ U^{⊥} implies ⟨u, u⟩ = 0 ⇒ u = 0 (6.48d), while G ⊆ H implies H^{⊥} ⊆ G^{⊥} (6.48e).');
    s.step('6.46-6.48 Even if U is just an arbitrary subset of V, U<sup>⊥</sup> = {v ∈ V : ⟨u, v⟩ = 0 for all u ∈ U} is a subspace of V.', t => {
      F.say(t, n, 'And u ∈ U ∩ U^{⊥} implies ⟨u, u⟩ = 0 ⇒ u = 0 (6.48d), while G ⊆ H implies H^{⊥} ⊆ G^{⊥} (6.48e).');
    });
    s.step('6.49-6.50 Crucial hypothesis: U is a finite-dimensional subspace of (possibly infinite-dimensional) V; then V = U ⊕ U<sup>⊥</sup>.', t => {
      t.to(L, { U: 1 }, { dur: 1.2 });
      F.say(t, n, 'Pick ONB e_{1}, …, e_{m} of U (6.35) and split v = u + w with u = sum ⟨v, e_{k}⟩e_{k} in U and w = v − u.');
    });
    s.step('6.50 Because ⟨w, e<sub>k</sub>⟩ = ⟨v, e<sub>k</sub>⟩ − ⟨v, e<sub>k</sub>⟩ = 0 for all k, w lies in U<sup>⊥</sup> → V = U + U<sup>⊥</sup>, and U ∩ U<sup>⊥</sup> = {0} makes the sum direct.', t => {
      t.to(L, { perp: 1 }, { dur: 0.9 });
      F.say(t, n, 'When dim V < ∞, Theorem 3.94 immediately gives dim U^{⊥} = dim V − dim U (6.51).');
    });
    s.step('6.52-6.53 Proving (U<sup>⊥</sup>)<sup>⊥</sup> = U for finite-dimensional U: U ⊆ (U<sup>⊥</sup>)<sup>⊥</sup> because each u ∈ U is orthogonal to every vector of U<sup>⊥</sup>.', t => {
      t.to(L, { hl: 1 }, { dur: 0.6 });
      t.then();
      t.to(L, { dd: 1 }, { dur: 1 });
      F.say(t, n, 'Conversely, for v ∈ (U^{⊥})^{⊥}, write v = u + w (u ∈ U, w ∈ U^{⊥}); then ⟨w, w⟩ = ⟨v − u, w⟩ = 0, so v = u.');
    });
    s.step('6.54 Testing whether finite-dim U equals V: U<sup>⊥</sup> = {0} ⇒ U = (U<sup>⊥</sup>)<sup>⊥</sup> = {0}<sup>⊥</sup> = V, and U = V gives U<sup>⊥</sup> = V<sup>⊥</sup> = {0}.', t => {
      t.to(L, { hl: 0, dd: 0, zero: 1 }, { dur: 1.3 });
      F.say(t, n, 'Used in Ex 6C.4 to prove unit vectors with ‖v‖^{2} = sum |⟨v, e_{k}⟩|^{2} for all v form an orthonormal basis.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 6.55-6.57
  (function () {
    if (!document.getElementById('s-orthogonal-projection-properties-655-657')) return;
    const s = new Scene('#s-orthogonal-projection-properties-655-657');
    F.title(s, '6.55-6.57: the orthogonal projection P_{U} onto U = span((2, 1)) in R^{2}');
    const P = plane({ x: 30, y: 58, w: 500, h: 410, xr: [-3.4, 4.6], yr: [-2.4, 4.4], ticks: { x: [-2, 2, 4], y: [-2, 2, 4] } });
    const v = [1, 3], u = [2, 1], w = [-1, 2], e = [2 / sqrt(5), 1 / sqrt(5)];
    const L = F.layer(s, (ctx, p) => {
      P.draw(ctx);
      const orth = 1 - 0.9 * p.obl;
      // U and U^perp
      lineP(ctx, P, 2, 1, K.U, { width: 2.6 });
      lineP(ctx, P, -1, 2, p.fix > 0.5 && p.obl < 0.5 ? K.bad : K.Up, { width: 1.8, dash: [7, 5] });
      tP(ctx, P, [4.1, 2.05], p.fix > 0.5 ? 'U = range P_{U}' : 'U', 0, -16, K.U, { align: 'right' });
      tP(ctx, P, [-1.7, 3.4], p.fix > 0.5 ? 'U^{⊥} = null P_{U}' : 'U^{⊥}', 8, 0, p.fix > 0.5 && p.obl < 0.5 ? K.bad : K.Up, { align: 'left' });
      // step 3: squares on the sides of the right triangle 0, P_U v, v
      fade(ctx, p.sq * orth, () => {
        const S = pts => pts.map(q => [P.X(q[0]), P.Y(q[1])]);
        poly(ctx, S([[0, 0], [2, 1], [3, -1], [1, -2]]), K.U, { fa: 0.18 });
        poly(ctx, S([[2, 1], [1, 3], [3, 4], [4, 2]]), K.Up, { fa: 0.18 });
        poly(ctx, S([[0, 0], [1, 3], [-2, 4], [-3, 1]]), K.v, { fa: 0.14 });
        tP(ctx, P, [1.5, -0.5], '5', 0, 0, K.U, { size: 17, bold: true });
        tP(ctx, P, [2.5, 2.5], '5', 0, 0, K.Up, { size: 17, bold: true });
        tP(ctx, P, [-1, 2], '10', 0, 0, K.v, { size: 17, bold: true });
      });
      fade(ctx, orth, () => {
        vP(ctx, P, [0, 0], v, K.v, { width: 3.2 });
        tP(ctx, P, v, 'v = (1, 3)', 8, -12, K.v, { align: 'left' });
        vP(ctx, P, [0, 0], u, K.U, { width: 4 });
        tP(ctx, P, u, 'P_{U}v = u = (2, 1)', 12, 14, K.U, { align: 'left' });
        vP(ctx, P, u, v, K.Up, { width: 3.2 });
        tP(ctx, P, [1.5, 2], 'w', 10, 4, K.Up, { align: 'left' });
        raP(ctx, P, u, [-2, -1], [-1, 2], C.GREY_A, 11);
      });
      // step 2: a vector of U is fixed, a vector of U^perp goes to 0
      fade(ctx, p.fix * orth, () => {
        dP(ctx, P, [3.6, 1.8], K.hi, 5);
        loop(ctx, P.X(3.6), P.Y(1.8), K.hi);
        tP(ctx, P, [3.6, 1.8], 'P_{U}u = u', 0, 20, K.hi);
        vP(ctx, P, [0, 0], w, K.Up, { width: 2.2, dash: [5, 4] });
        bow(ctx, P.X(-1) - 4, P.Y(2), P.X(0) - 5, P.Y(0) - 3, K.T, { bend: 26, width: 2 });
        tP(ctx, P, [-1, 1], 'P_{U}w = 0', -24, 0, K.T, { align: 'right' });
      });
      // step 3: P_U applied twice
      fade(ctx, p.sq * orth, () => {
        loop(ctx, P.X(2), P.Y(1) - 2, K.T);
        tP(ctx, P, u, 'P_{U}(P_{U}v) = P_{U}v', 30, -22, K.T, { align: 'left', size: 14.5 });
      });
      // step 4: an oblique projection onto U along span((1, -1))
      fade(ctx, p.obl, () => {
        lineP(ctx, P, 1, -1, K.bad, { width: 2.2, dash: [7, 5] });
        tP(ctx, P, [-1.8, 1.8], 'null P = span((1, -1))', -6, -16, K.bad, { align: 'right', size: 14 });
        clipP(ctx, P, () => {
          ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 1.8; ctx.setLineDash([5, 4]); ctx.beginPath();
          ctx.arc(P.X(0), P.Y(0), P.k * sqrt(4.5), 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
        });
        vP(ctx, P, [0, 0], [1.5, 1.5], K.v, { width: 3.2 });
        tP(ctx, P, [1.5, 1.5], 'x = (1.5, 1.5)', -10, -12, K.v, { align: 'right' });
        vP(ctx, P, [1.5, 1.5], [2, 1], K.bad, { width: 2, dash: [4, 3], head: 8 });
        vP(ctx, P, [0, 0], [2, 1], K.T, { width: 3.6 });
        tP(ctx, P, [2, 1], 'Px = (2, 1)', 10, 16, K.T, { align: 'left' });
        tP(ctx, P, [0, -2.12], 'circle ‖y‖ = ‖x‖', 0, 16, K.s, { size: 14 });
      });
      // step 5: an orthonormal basis e of U (and -e)
      fade(ctx, p.onb, () => {
        vP(ctx, P, [0, 0], e, K.hi, { width: 4.5 });
        vP(ctx, P, [0, 0], [-e[0], -e[1]], K.hi, { width: 3, dash: [5, 4] });
        tP(ctx, P, e, 'e', -4, -16, K.hi, { size: 16 });
        tP(ctx, P, [-e[0], -e[1]], '-e', -8, 14, K.hi, { size: 15 });
      });
      // ---- right panel
      panel(ctx, 548, 50, 388, 422, { title: 'P_{U}v = u  where  v = u + w,  u ∈ U, w ∈ U^{⊥}', color: K.U });
      const X0 = 562;
      lt(ctx, 'U = span((2, 1)),  U^{⊥} = span((-1, 2))', X0, 90, K.U);
      lt(ctx, 'v = (1, 3) = (2, 1) + (-1, 2)', X0, 114, K.v);
      lt(ctx, 'u = (2, 1) ∈ U,  w = (-1, 2) ∈ U^{⊥}', X0, 138);
      fade(ctx, p.k2, () => {
        lt(ctx, 'P_{U}u = u for u ∈ U:  range P_{U} = U', X0, 172, K.hi);
        lt(ctx, 'P_{U}w = 0 for w ∈ U^{⊥}:  null P_{U} = U^{⊥}', X0, 196, K.bad);
        lt(ctx, 'v - P_{U}v = (-1, 2) ∈ U^{⊥}', X0, 220, K.Up);
      });
      fade(ctx, p.k3, () => {
        lt(ctx, 'P_{U}(P_{U}v) = P_{U}(2, 1) = (2, 1):  P_{U}^{2} = P_{U}', X0, 254, K.T);
        lt(ctx, '‖v‖^{2} = 10 = 5 + 5 = ‖P_{U}v‖^{2} + ‖w‖^{2}', X0, 278, K.s);
      });
      fade(ctx, p.k4, () => {
        lt(ctx, 'oblique P onto U along span((1, -1)): P^{2} = P', X0, 312, K.bad);
        lt(ctx, 'x = (1.5, 1.5) = (2, 1) - 0.5(1, -1) ↦ Px = (2, 1)', X0, 336, C.GREY_A, 14);
        lt(ctx, '‖Px‖ = √5 ≈ 2.236 > ‖x‖ = √4.5 ≈ 2.121', X0, 360, K.s);
      });
      fade(ctx, p.k5, () => {
        lt(ctx, 'e = (2, 1)/√5:  ⟨v, e⟩ = 5/√5 = √5', X0, 394, K.hi);
        lt(ctx, 'P_{U}v = ⟨v, e⟩e = (2, 1) = ⟨v, -e⟩(-e)', X0, 418, K.hi);
      });
    }, { fix: 0, sq: 0, obl: 0, onb: 0, k2: 0, k3: 0, k4: 0, k5: 0 });
    const n = F.note(s, 'Setting P_{U} v = u defines a linear operator P_{U} ∈ L(V) (6.57a), with P_{U} v the U-component of v.');
    s.step('6.55 Well-definedness: for finite-dimensional U ≤ V, V = U ⊕ U<sup>⊥</sup> (6.49) writes each v ∈ V uniquely as v = u + w with u ∈ U and w ∈ U<sup>⊥</sup>.', t => {
      F.say(t, n, 'Setting P_{U} v = u defines a linear operator P_{U} ∈ L(V) (6.57a), with P_{U} v the U-component of v.');
    });
    s.step('6.57(b)-(f) Fixed points and kernel: P<sub>U</sub> u = u on U (range P<sub>U</sub> = U), P<sub>U</sub> w = 0 on U<sup>⊥</sup> (null P<sub>U</sub> = U<sup>⊥</sup>).', t => {
      t.to(L, { fix: 1, k2: 1 }, { dur: 1 });
      F.say(t, n, 'And the residual error v − P_{U} v = w always lies in U^{⊥} (6.57f).');
    });
    s.step('6.57(g)-(h) Applying P<sub>U</sub> twice: P<sub>U</sub>(P<sub>U</sub> v) = P<sub>U</sub> u = u = P<sub>U</sub> v ⇒ P<sub>U</sub><sup>2</sup> = P<sub>U</sub>', t => {
      t.to(L, { fix: 0, sq: 1, k3: 1 }, { dur: 1.1 });
      F.say(t, n, 'And Pythagoras on v = u + w gives ‖v‖^{2} = ‖P_{U} v‖^{2} + ‖w‖^{2} ≥ ‖P_{U} v‖^{2} (6.57h).');
    });
    s.step('Ex 6C.9-10 Converse theorem: an idempotent P<sup>2</sup> = P in L(V) is an orthogonal projection when every vector in null P is orthogonal to every vector in range P.', t => {
      t.to(L, { obl: 1, sq: 0, k4: 1 }, { dur: 1.2 });
      F.say(t, n, 'Equivalently, iff P^{2} = P and ‖Pv‖ ≤ ‖v‖ for all v (oblique projections stretch some vector).');
    });
    s.step('6.57(i) Explicit computation: pick any orthonormal basis e<sub>1</sub>, …, e<sub>m</sub> of U', t => {
      t.to(L, { obl: 0, sq: 0, fix: 0 }, { dur: 0.9 });
      t.then();
      t.to(L, { onb: 1, k5: 1 }, { dur: 0.9 });
      F.say(t, n, 'Then P_{U} v = ⟨v, e_{1}⟩e_{1} + ⋯ + ⟨v, e_{m}⟩e_{m} (the result does not depend on which ONB of U is chosen).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 6.58-6.60
  (function () {
    if (!document.getElementById('s-riesz-revisited-null-perp-658-660')) return;
    const s = new Scene('#s-riesz-revisited-null-perp-658-660');
    F.title(s, '6.58-6.60: for φ(x, y) = 3x + 4y the Riesz vector v lies on the line (null φ)^{⊥}');
    const P = plane({ x: 30, y: 56, w: 520, h: 414, xr: [-3.2, 5.6], yr: [-3.4, 5.2], ticks: { x: [-2, 2, 4], y: [-2, 2, 4] } });
    const L = F.layer(s, (ctx, p) => {
      P.draw(ctx);
      lineP(ctx, P, 4, -3, K.bad, { width: 2.6 });
      tP(ctx, P, [-3, 2.25], 'null φ:  3x + 4y = 0', 6, -16, K.bad, { align: 'left', size: 14.5 });
      lineP(ctx, P, 3, 4, K.U, { width: 2.6 });
      tP(ctx, P, [3.6, 4.8], '(null φ)^{⊥}', -10, 0, K.U, { align: 'right' });
      raP(ctx, P, [0, 0], [4, -3], [3, 4], C.GREY_A, 12);
      // step 1: where v must be
      fade(ctx, 1 - p.w, () => {
        vP(ctx, P, [0, 0], [2.4, 3.2], K.v, { width: 2.4, dash: [6, 5] });
        tP(ctx, P, [2.4, 3.2], 'v must lie on this line', 12, 4, K.v, { align: 'left', size: 14.5 });
        tP(ctx, P, [3.4, -1.55], '⟨u, v⟩ = φ(u) = 0 on null φ', 0, 0, K.bad, { size: 14 });
      });
      // step 3: level line phi = 25 through v
      fade(ctx, p.v, () => {
        lineP(ctx, P, 4, -3, K.f, { px: 3, py: 4, width: 1.6, dash: [6, 5] });
        tP(ctx, P, [5.4, 2.2], 'φ = 25', -2, -14, K.f, { align: 'right', size: 14 });
      });
      fade(ctx, p.u, () => {
        lineP(ctx, P, 4, -3, K.f, { px: 4, py: 1, width: 1.6, dash: [6, 5] });
        tP(ctx, P, [5.4, -0.05], 'φ = 16', -2, 14, K.f, { align: 'right', size: 14 });
      });
      // step 2: w on the line
      fade(ctx, p.w * (1 - 0.5 * p.v), () => {
        vP(ctx, P, [0, 0], [1.5, 2], K.v, { width: 4 });
        tP(ctx, P, [1.5, 2], 'w = (1.5, 2)', -14, 4, K.v, { align: 'right' });
      });
      // step 3: v = 2w
      fade(ctx, p.v, () => {
        vP(ctx, P, [0, 0], [3, 4], K.v, { width: 3, u: p.v });
        dP(ctx, P, [3, 4], K.v, 5);
        tP(ctx, P, [3, 4], 'v = 2w = (3, 4)', -14, -6, K.v, { align: 'right' });
        clipP(ctx, P, () => {
          ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 1.5; ctx.setLineDash([4, 5]); ctx.globalAlpha *= 0.7;
          ctx.beginPath(); ctx.arc(P.X(0), P.Y(0), 5 * P.k, -Math.PI * 0.42, -Math.PI * 0.12); ctx.stroke(); ctx.restore();
        });
        tP(ctx, P, [4.75, 1.4], '‖v‖ = 5', 10, 0, K.s, { align: 'left', size: 14 });
      });
      // step 4: u = (u - 0.64 v) + 0.64 v
      fade(ctx, p.u, () => {
        const a = [1.92, 2.56];
        vP(ctx, P, [0, 0], a, K.U, { width: 3.2 });
        vP(ctx, P, a, [4, 1], K.bad, { width: 3 });
        vP(ctx, P, [0, 0], [4, 1], C.WHITE, { width: 2.4 });
        raP(ctx, P, a, [-1.92, -2.56], [2.08, -1.56], C.GREY_A, 10);
        tP(ctx, P, [4, 1], 'u = (4, 1)', 8, 14, C.WHITE, { align: 'left' });
        tP(ctx, P, a, '0.64v', -10, 4, K.U, { align: 'right' });
        tP(ctx, P, [3.15, 1.98], '∈ null φ', 6, 0, K.bad, { size: 14, align: 'left' });
      });
      // ---- right panel
      panel(ctx, 566, 50, 370, 422, { title: 'φ(u) = ⟨u, v⟩ for every u', color: K.f });
      const X0 = 580;
      lt(ctx, 'φ(x, y) = 3x + 4y on V = R^{2},  n = 2', X0, 88, K.f);
      lt(ctx, 'dim null φ = 2 - 1 = 1', X0, 110, K.bad);
      lt(ctx, '(null φ)^{⊥} = span((3, 4)), a line', X0, 132, K.U);
      fade(ctx, p.w, () => {
        lt(ctx, 'φ(w) = 4.5 + 8 = 12.5 ≠ 0,  ‖w‖^{2} = 6.25', X0, 162, K.v);
        lt(ctx, 'v = (12.5 / 6.25) w = 2w = (3, 4)', X0, 184, K.v);
      });
      fade(ctx, p.v, () => {
        lt(ctx, '‖v‖ = |φ(w)| / ‖w‖ = 12.5 / 2.5 = 5', X0, 214, K.s);
        lt(ctx, 'φ(v) = 9 + 16 = 25 = ‖v‖^{2}', X0, 236, K.s);
      });
      fade(ctx, p.u, () => {
        lt(ctx, 'u = (4, 1):  φ(u) = 16,  φ(u)/φ(v) = 0.64', X0, 266);
        lt(ctx, 'u = (2.08, -1.56) + (1.92, 2.56)', X0, 288);
        lt(ctx, '⟨u, v⟩ = 0 + 0.64 · 25 = 16 = φ(u)', X0, 310, K.hi);
      });
      // step 5: over C, phi_{lambda v} = conj(lambda) phi_v
      fade(ctx, p.c, () => {
        seg(ctx, 580, 326, 922, 326, C.GREY_D, { width: 1 });
        lt(ctx, 'V = C,  ⟨z, v⟩ = z conj(v),  v = 1,  u = 1,  λ = i', X0, 342, C.GREY_A, 13.5);
        const CP = plane({ x: 586, y: 356, w: 170, h: 110, xr: [-1.6, 1.6], yr: [-1.35, 1.35] });
        CP.draw(ctx);
        dP(ctx, CP, [1, 0], K.f, 5); tP(ctx, CP, [1, 0], 'φ_{v}(u) = 1', 4, -12, K.f, { size: 13 });
        const [ix, iy] = [CP.X(0), CP.Y(1)];
        seg(ctx, ix - 6, iy - 6, ix + 6, iy + 6, K.bad, { width: 2.6 }); seg(ctx, ix - 6, iy + 6, ix + 6, iy - 6, K.bad, { width: 2.6 });
        tP(ctx, CP, [0, 1], 'i', 12, 0, K.bad, { size: 14 });
        dP(ctx, CP, [0, -1], K.hi, 5.5); tP(ctx, CP, [0, -1], '-i', 14, 0, K.hi, { size: 14 });
        lt(ctx, 'φ_{iv}(u) = ⟨1, i⟩ = conj(i) = -i', 770, 382, K.hi, 13.5);
        lt(ctx, 'not iφ_{v}(u) = i', 770, 406, K.bad, 13.5);
        lt(ctx, 'so v ↦ φ_{v} is', 770, 432, C.GREY_A, 13.5);
        lt(ctx, 'conjugate-linear', 770, 454, C.GREY_A, 13.5);
      });
    }, { w: 0, v: 0, u: 0, c: 0 });
    const n = F.note(s, 'For φ ≠ 0 on dim-n V, Rank-Nullity (3.21) gives dim(null φ) = n − 1, so (null φ)^{⊥} is a line (6.51).');
    s.step('6.58 Geometric intuition: if φ(u) = ⟨u, v⟩ for all u, then ⟨u, v⟩ = 0 for all u ∈ null φ, so v has to lie on the line (null φ)<sup>⊥</sup>.', t => {
      F.say(t, n, 'For φ ≠ 0 on dim-n V, Rank-Nullity (3.21) gives dim(null φ) = n − 1, so (null φ)^{⊥} is a line (6.51).');
    });
    s.step('6.59 Pick any nonzero vector w in the 1D line (null φ)<sup>⊥</sup> (note w ∉ null φ since null φ ∩ (null φ)<sup>⊥</sup> = {0}, so φ(w) ≠ 0).', t => {
      t.to(L, { w: 1 }, { dur: 0.9 });
      F.say(t, n, 'Set v = (conj(φ(w)) / ‖w‖^{2}) w ≠ 0 in (null φ)^{⊥}.');
    });
    s.step('6.60 Compute ‖v‖ and φ(v): ‖v‖ = |φ(w)| / ‖w‖, and φ(v) = (conj(φ(w)) / ‖w‖<sup>2</sup>) φ(w) = |φ(w)|<sup>2</sup> / ‖w‖<sup>2</sup> = ‖v‖<sup>2</sup>.', t => {
      t.to(L, { v: 1 }, { dur: 1.1 });
      F.say(t, n, 'Calibration achieved: φ(v) equals ‖v‖^{2}.');
    });
    s.step('6.58 For arbitrary u ∈ V, split u = (u − (φ(u)/φ(v))v) + (φ(u)/‖v‖<sup>2</sup>)v:', t => {
      t.to(L, { u: 1 }, { dur: 1.1 });
      F.say(t, n, 'First term lies in null φ (orthogonal to v), so ⟨u, v⟩ = 0 + (φ(u)/‖v‖^{2})⟨v, v⟩ = φ(u).');
    });
    s.step("Book p. 216 Caution: v ↦ φ<sub>v</sub> is a linear isomorphism V → V′ when F = R (see also Ex 6C.13), and only a conjugate-linear bijection when F = C.", t => {
      t.to(L, { c: 1 }, { dur: 0.9 });
      F.say(t, n, 'Over F = C, φ_{λ v}(u) = ⟨u, λ v⟩ = conj(λ)⟨u, v⟩ = conj(λ) φ_{v}(u).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 6.61-6.62
  (function () {
    if (!document.getElementById('s-subspace-distance-minimization-661-662')) return;
    const s = new Scene('#s-subspace-distance-minimization-661-662');
    F.title(s, '6.61-6.62: the closest point of the plane U to v is P_{U}v, by Pythagoras');
    const Q = proj3(282, 300, 85);
    const v = [1, 1, 1.5], Pv = [1, 1, 0], u0 = [2.2, -0.6, 0];
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 24, 50, 516, 422, { title: 'V = R^{3},  U = span(e_{1}, e_{2})', color: C.GREY_C });
      poly(ctx, [Q(-1, -1.2, 0), Q(2.8, -1.2, 0), Q(2.8, 2.2, 0), Q(-1, 2.2, 0)], K.U, { fa: 0.13 });
      tx(ctx, 'U', ...Q(2.55, 1.95, 0), { size: 17, color: K.U });
      dot(ctx, ...Q(0, 0, 0), C.GREY_B, 3.5);
      tx(ctx, '0', Q(0, 0, 0)[0] - 10, Q(0, 0, 0)[1] + 4, { size: 14, color: C.GREY_B });
      const uu = [lerp(u0[0], Pv[0], p.slide), lerp(u0[1], Pv[1], p.slide), 0];
      const cand = 1 - 0.88 * p.gs;
      fade(ctx, cand, () => {
        vec(ctx, ...Q(0, 0, 0), ...Q(...v), K.v, { width: 2.6 });
        dot(ctx, ...Q(...v), K.v, 6);
        tx(ctx, 'v = (1, 1, 1.5)', Q(...v)[0] + 12, Q(...v)[1] - 8, { size: 15, color: K.v, align: 'left' });
        // the distance ||v - u|| and its two orthogonal pieces
        const d = sqrt(2.25 + (1 - p.slide) ** 2 * 4);
        if (p.slide < 0.995) seg(ctx, ...Q(...uu), ...Q(...v), K.s, { width: 3, dash: [7, 4] });
        if (p.slide < 0.97) tx(ctx, `‖v - u‖ = ${d.toFixed(2)}`, (Q(...uu)[0] + Q(...v)[0]) / 2 - 12, (Q(...uu)[1] + Q(...v)[1]) / 2 - 12, { size: 14.5, color: K.s, align: 'right' });
        else tx(ctx, `‖v - u‖ = ${d.toFixed(2)}`, Q(1, 1, 0.75)[0] + 10, Q(1, 1, 0.75)[1] + 22, { size: 14.5, color: K.s, align: 'left' });
        vec(ctx, ...Q(...Pv), ...Q(...v), K.Up, { width: 3.2 });
        tx(ctx, 'v - P_{U}v', Q(1, 1, 0.75)[0] + 10, Q(1, 1, 0.75)[1], { size: 14.5, color: K.Up, align: 'left' });
        if (p.slide < 0.97) vec(ctx, ...Q(...uu), ...Q(...Pv), K.U, { width: 3 });
        dot(ctx, ...Q(...Pv), K.U, 6);
        tx(ctx, 'P_{U}v = (1, 1, 0)', Q(...Pv)[0] + 12, Q(...Pv)[1] + 14, { size: 14.5, color: K.U, align: 'left' });
        dot(ctx, ...Q(...uu), C.WHITE, 5.5);
        if (p.slide < 0.9) {
          tx(ctx, p.slide < 0.01 ? 'u = (2.2, -0.6, 0)' : 'u', Q(...uu)[0] - 10, Q(...uu)[1] + 16, { size: 14.5, color: C.WHITE, align: 'right' });
          tx(ctx, 'P_{U}v - u', (Q(...uu)[0] + Q(...Pv)[0]) / 2 + 8, (Q(...uu)[1] + Q(...Pv)[1]) / 2 + 16, { size: 14.5, color: K.U, align: 'left' });
        }
      });
      // step 2: the right angle at P_U v
      fade(ctx, p.perp * (1 - p.slide) * cand, () => {
        const A = Q(...Pv), B = Q(...uu), Z = Q(1, 1, 1);
        ra(ctx, ...A, [B[0] - A[0], B[1] - A[1]], [Z[0] - A[0], Z[1] - A[1]], K.hi, 12);
      });
      // step 5: Gram-Schmidt in U
      fade(ctx, p.gs, () => {
        const O = Q(0, 0, 0);
        vec(ctx, ...O, ...Q(2, 1, 0), C.GREY_B, { width: 2 });
        vec(ctx, ...O, ...Q(-0.5, 2, 0), C.GREY_B, { width: 2 });
        tx(ctx, 'b_{1}', Q(2, 1, 0)[0] - 4, Q(2, 1, 0)[1] + 16, { size: 14.5, color: C.GREY_B });
        tx(ctx, 'b_{2}', Q(-0.5, 2, 0)[0] + 4, Q(-0.5, 2, 0)[1] - 14, { size: 14.5, color: C.GREY_B });
        seg(ctx, ...Q(-0.5, 2, 0), ...Q(0.4, 0.2, 0), C.GREY_B, { width: 1.3, dash: [4, 4] });
        const A = Q(0.4, 0.2, 0);
        ra(ctx, ...A, [O[0] - A[0], O[1] - A[1]], [Q(-0.5, 2, 0)[0] - A[0], Q(-0.5, 2, 0)[1] - A[1]], K.hi, 9);
        const e1 = [2 / sqrt(5), 1 / sqrt(5), 0], e2 = [-1 / sqrt(5), 2 / sqrt(5), 0];
        vec(ctx, ...O, ...Q(...e1), K.hi, { width: 3.6 });
        vec(ctx, ...O, ...Q(...e2), K.hi, { width: 3.6 });
        tx(ctx, 'e_{1}', Q(...e1)[0] - 6, Q(...e1)[1] + 15, { size: 15, color: K.hi });
        tx(ctx, 'e_{2}', Q(...e2)[0] + 2, Q(...e2)[1] - 14, { size: 15, color: K.hi });
        // u* = (3/sqrt5) e_1 + (1/sqrt5) e_2
        seg(ctx, ...Q(1.2, 0.6, 0), ...Q(1, 1, 0), K.hi, { width: 1.6, dash: [4, 3] });
        seg(ctx, ...O, ...Q(1.2, 0.6, 0), K.hi, { width: 1.6, dash: [4, 3] });
        dot(ctx, ...Q(1, 1, 0), K.hi, 6);
      });
      // ---- right panel
      panel(ctx, 556, 50, 380, 422, { title: 'minimize ‖v - u‖ over u ∈ U', color: K.s });
      const X0 = 570;
      lt(ctx, 'v - u = (v - P_{U}v) + (P_{U}v - u)', X0, 88);
      lt(ctx, '= (0, 0, 1.5) + (-1.2, 1.6, 0)', X0, 110);
      fade(ctx, p.perp, () => {
        lt(ctx, 'v - P_{U}v = (0, 0, 1.5) ∈ U^{⊥}', X0, 140, K.Up);
        lt(ctx, 'P_{U}v - u = (-1.2, 1.6, 0) ∈ U', X0, 162, K.U);
        lt(ctx, 'their inner product is 0', X0, 184, K.hi);
      });
      fade(ctx, p.pyth, () => {
        lt(ctx, '‖v - u‖^{2} = 1.5^{2} + 2^{2} = 2.25 + 4 = 6.25', X0, 214, K.s);
        const bx = 700, sc = 30, rows = [['‖v - u‖^{2}', 6.25, K.s, 0], ['‖v - P_{U}v‖^{2}', 2.25, K.Up, 0], ['‖P_{U}v - u‖^{2}', 4, K.U, 2.25]];
        rows.forEach(([lab, val, col, off], i) => {
          const y = 230 + i * 24;
          tx(ctx, lab, bx - 8, y + 8, { size: 14, color: col, align: 'right' });
          ctx.save(); ctx.fillStyle = col; ctx.globalAlpha *= 0.7; ctx.fillRect(bx + off * sc, y, val * sc * p.pyth, 15); ctx.restore();
        });
        lt(ctx, '‖v - P_{U}v‖ = 1.5 ≤ 2.5 = ‖v - u‖', X0, 316, K.s);
      });
      fade(ctx, p.slide, () => {
        lt(ctx, 'move u toward P_{U}v:  ‖P_{U}v - u‖ → 0', X0, 346);
        lt(ctx, 'equality ⇔ ‖P_{U}v - u‖ = 0 ⇔ u = P_{U}v', X0, 368, K.hi);
      });
      fade(ctx, p.gs, () => {
        lt(ctx, 'b_{1} = (2, 1, 0),  b_{2} = (-0.5, 2, 0)', X0, 398, C.GREY_B, 14);
        lt(ctx, 'e_{1} = (2, 1, 0)/√5,  e_{2} = (-1, 2, 0)/√5', X0, 420, K.hi, 14);
        lt(ctx, 'u* = (3/√5)e_{1} + (1/√5)e_{2} = (1, 1, 0)', X0, 442, K.hi, 14);
      });
    }, { perp: 0, pyth: 0, slide: 0, gs: 0 });
    const n = F.note(s, 'Insert and subtract P_{U} v: write v − u = (v − P_{U} v) + (P_{U} v − u).');
    s.step('6.61 Problem: given finite-dimensional subspace U ≤ V and target v ∈ V, minimize ‖v − u‖ over all u ∈ U.', t => {
      F.say(t, n, 'Insert and subtract P_{U} v: write v − u = (v − P_{U} v) + (P_{U} v − u).');
    });
    s.step('6.62 Why the two summands are orthogonal: v − P<sub>U</sub> v lies in U<sup>⊥</sup> by 6.57(f)', t => {
      t.to(L, { perp: 1 }, { dur: 0.9 });
      F.say(t, n, 'While both P_{U} v and u lie in the subspace U, so their difference P_{U} v − u lies in U, orthogonal to v − P_{U} v.');
    });
    s.step('6.62 Apply Pythagorean Theorem (6.12): ‖v − u‖<sup>2</sup> = ‖v − P<sub>U</sub> v‖<sup>2</sup> + ‖P<sub>U</sub> v − u‖<sup>2</sup>', t => {
      t.to(L, { pyth: 1 }, { dur: 1.2 });
      F.say(t, n, 'Because ‖P_{U} v − u‖^{2} ≥ 0, we get ‖v − P_{U} v‖^{2} ≤ ‖v − u‖^{2} → ‖v − P_{U} v‖ ≤ ‖v − u‖ for all u ∈ U.');
    });
    s.step('6.61 Strict uniqueness of the minimizer: equality ‖v − P<sub>U</sub> v‖ = ‖v − u‖ holds iff ‖P<sub>U</sub> v − u‖ = 0.', t => {
      t.to(L, { slide: 1 }, { dur: 1.8 });
      F.say(t, n, 'By norm definiteness (6.9a), ‖P_{U} v − u‖ = 0 ⇔ u = P_{U} v.');
    });
    s.step('Practical recipe (6.61 + 6.57i): run Gram-Schmidt on a basis of U → ONB e<sub>1</sub>, …, e<sub>m</sub> → u* = ⟨v, e<sub>1</sub>⟩e<sub>1</sub> + ⋯ + ⟨v, e<sub>m</sub>⟩e<sub>m</sub>.', t => {
      t.to(L, { gs: 1 }, { dur: 1.2 });
      F.say(t, n, 'Applies equally to vectors in R^{4} (Ex 6C.15) and continuous functions on [−π, π] (6.63-6.65).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 6.63-6.66
  (function () {
    if (!document.getElementById('s-sine-l2-projection-vs-taylor-663-666')) return;
    const s = new Scene('#s-sine-l2-projection-vs-taylor-663-666');
    F.title(s, '6.63-6.66: the best L^{2} approximation of sin x in P_{5}(R) beats the Taylor polynomial');
    const PI = Math.PI;
    const P = plane({ x: 40, y: 58, w: 560, h: 410, xr: [-3.45, 3.45], yr: [-1.3, 1.3], equal: false, grid: false, ticks: { x: [-3, -2, -1, 1, 2, 3], y: [-1, 1] } });
    const sin = Math.sin, uf = x => 0.987862 * x - 0.155271 * x ** 3 + 0.00564312 * x ** 5;
    const pf = x => x - x ** 3 / 6 + x ** 5 / 120, qf = x => 0.6 * x - 0.06 * x ** 3;
    const Z = plane({ x: 64, y: 82, w: 228, h: 158, xr: [2.72, 3.16], yr: [0.05, 0.6], equal: false, grid: false });
    const L = F.layer(s, (ctx, p) => {
      P.draw(ctx);
      // the interval [-pi, pi]
      seg(ctx, P.X(-PI), P.Y(-1.25), P.X(-PI), P.Y(1.25), C.GREY_D, { width: 1.2, dash: [3, 4] });
      seg(ctx, P.X(PI), P.Y(-1.25), P.X(PI), P.Y(1.25), C.GREY_D, { width: 1.2, dash: [3, 4] });
      tx(ctx, '-π', P.X(-PI), P.Y(-1.25) + 4, { size: 13.5, color: C.GREY_C });
      tx(ctx, 'π', P.X(PI) + 10, P.Y(-1.25) + 4, { size: 13.5, color: C.GREY_C });
      // step 4: where Taylor drifts, |x| > 2
      fade(ctx, p.p * 0.8, () => {
        ctx.save(); ctx.fillStyle = K.bad; ctx.globalAlpha *= 0.08;
        ctx.fillRect(P.X(-PI), P.y, P.X(-2) - P.X(-PI), P.h); ctx.fillRect(P.X(2), P.y, P.X(PI) - P.X(2), P.h); ctx.restore();
        tx(ctx, '|x| > 2', P.X(2.57), P.Y(-1.15), { size: 13.5, color: K.bad });
      });
      // step 1: a candidate q in U and the gap |sin - q|^2 that the norm measures
      fade(ctx, 1 - p.u, () => {
        band(ctx, P, sin, qf, -PI, PI, K.s, 0.28);
        curve(ctx, P, qf, -PI, PI, C.GREY_B, { width: 2.2, dash: [6, 4] });
        tx(ctx, 'q = 0.6x - 0.06x^{3} ∈ U', P.X(0.25), P.Y(-0.5), { size: 14.5, color: C.GREY_B, align: 'left' });
        tx(ctx, 'shaded gap: ‖sin - q‖^{2} = ∫ |sin x - q(x)|^{2} dx', P.X(0.15), P.Y(-1.06), { size: 14, color: K.s, align: 'left' });
      });
      curve(ctx, P, sin, -PI, PI, K.v, { width: 4.5 });
      tx(ctx, 'v = sin x', P.X(1.57), P.Y(1) - 16, { size: 15, color: K.v });
      // step 3: the projection u = P_U(sin)
      fade(ctx, p.u, () => {
        curve(ctx, P, uf, -PI, PI, K.poly, { width: 2, u: p.u });
        tx(ctx, 'u = P_{U}(sin)', P.X(-1.57), P.Y(-1) + 18, { size: 15, color: K.poly });
      });
      // step 4: Taylor p
      fade(ctx, p.p, () => {
        curve(ctx, P, pf, -PI, PI, K.bad, { width: 2.4, u: p.p, dash: [8, 4] });
        tx(ctx, 'Taylor p', P.X(2.4), P.Y(1.05), { size: 14.5, color: K.bad });
      });
      // step 5: x = 3 and a zoom of [2.72, 3.16]
      fade(ctx, p.z, () => {
        seg(ctx, P.X(3), P.Y(-0.1), P.X(3), P.Y(0.62), K.hi, { width: 1.4, dash: [3, 3] });
        dP(ctx, P, [3, sin(3)], K.v, 4); dP(ctx, P, [3, pf(3)], K.bad, 4.5);
        ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 1.3; ctx.strokeRect(P.X(2.72), P.Y(0.6), P.X(3.16) - P.X(2.72), P.Y(0.05) - P.Y(0.6)); ctx.restore();
        seg(ctx, P.X(2.72), P.Y(0.6), Z.x + Z.w, Z.y, K.hi, { width: 1, dash: [2, 4] });
        ctx.save(); ctx.fillStyle = '#000'; ctx.fillRect(Z.x - 4, Z.y - 22, Z.w + 8, Z.h + 26); ctx.restore();
        panel(ctx, Z.x - 4, Z.y - 22, Z.w + 8, Z.h + 26, { color: K.hi, radius: 6 });
        tx(ctx, 'zoom near x = 3', Z.x + Z.w / 2, Z.y - 10, { size: 13.5, font: 'sans', color: K.hi });
        curve(ctx, Z, sin, 2.72, 3.16, K.v, { width: 3.5 });
        curve(ctx, Z, uf, 2.72, 3.16, K.poly, { width: 2 });
        curve(ctx, Z, pf, 2.72, 3.16, K.bad, { width: 2.2, dash: [6, 3] });
        seg(ctx, Z.X(3), Z.y, Z.X(3), Z.y + Z.h, K.hi, { width: 1, dash: [3, 3] });
        dP(ctx, Z, [3, sin(3)], K.v, 4); dP(ctx, Z, [3, uf(3)], K.poly, 3);
        dP(ctx, Z, [3, pf(3)], K.bad, 4);
        tx(ctx, 'p(3) = 0.525', Z.X(3) - 8, Z.Y(pf(3)) + 16, { size: 13.5, color: K.bad, align: 'right' });
        tx(ctx, 'sin 3 ≈ u(3) ≈ 0.141', Z.X(2.74), Z.Y(0.09), { size: 13.5, color: K.poly, align: 'left' });
      });
      // ---- right panel
      panel(ctx, 616, 50, 320, 422, { title: 'V = C[-π, π],  ⟨f, g⟩ = ∫ fg', color: K.v });
      const X0 = 630;
      lt(ctx, 'U = P_{5}(R),  v = sin', X0, 88, K.poly);
      lt(ctx, 'best u ∈ U minimizes ‖v - u‖', X0, 110);
      // Legendre coefficients <sin, e_k>
      const BY = 214, sc = 34, co = [0, 1.381977, 0, -1.097337, 0, 0.165734];
      fade(ctx, 0.35 + 0.65 * p.leg, () => {
        lt(ctx, '⟨sin, e_{k}⟩, orthonormal Legendre e_{k}', X0, 138, C.GREY_A, 13.5);
        seg(ctx, X0 + 18, BY, X0 + 290, BY, C.GREY_C, { width: 1.2 });
      });
      fade(ctx, p.leg, () => {
        co.forEach((c, k) => {
          const bx = X0 + 34 + k * 44, h = c * sc * p.leg;
          if (Math.abs(c) > 0) { ctx.save(); ctx.fillStyle = K.poly; ctx.globalAlpha *= 0.75; ctx.fillRect(bx - 11, Math.min(BY, BY - h), 22, Math.abs(h)); ctx.restore(); }
          else dot(ctx, bx, BY, K.bad, 4);
          tx(ctx, `e_{${k + 1}}`, bx, c < 0 ? BY - 12 : BY + 14, { size: 13.5, color: c === 0 ? K.bad : C.GREY_A });
          if (c !== 0) tx(ctx, c.toFixed(3), bx, c < 0 ? BY - h + 12 : BY - h - 10, { size: 12.5, color: K.poly });
        });
        lt(ctx, 'e_{1}, e_{3}, e_{5} are even: coefficient 0', X0, 284, K.bad, 13.5);
      });
      fade(ctx, p.u, () => {
        lt(ctx, 'u(x) = 0.987862x', X0, 314, K.poly);
        lt(ctx, '   - 0.155271x^{3} + 0.00564312x^{5}', X0, 336, K.poly);
      });
      fade(ctx, p.p, () => {
        lt(ctx, 'p(x) = x - x^{3}/6 + x^{5}/120', X0, 364, K.bad);
        lt(ctx, '   = x - 0.166667x^{3} + 0.00833333x^{5}', X0, 386, K.bad, 14);
      });
      fade(ctx, p.z, () => {
        lt(ctx, 'x = 3:  |err u| = 0.001416,  |err p| = 0.383880', X0, 412, K.hi, 13.5);
        lt(ctx, '0.383880 / 0.001416 ≈ 271', X0, 432, K.hi, 13.5);
        lt(ctx, '‖sin - u‖ = 0.011,  ‖sin - p‖ = 0.345', X0, 452, K.s, 13.5);
      });
    }, { leg: 0, u: 0, p: 0, z: 0 });
    const n = F.note(s, 'By Theorem 6.61 + 6.57(i), unique best approximation is u = P_{U}(sin x) = sum ⟨sin, e_{k}⟩ e_{k} over an ONB of P_{5}(R).');
    s.step('6.63-6.64 Reformulate min<sub>u in P<sub>5</sub>(R)</sub> ∫<sub>−π</sub><sup>π</sup> |sin x − u(x)|<sup>2</sup> dx as min<sub>u in U</sub> ‖v − u‖ with v = sin in V = C[−π, π] and U = P<sub>5</sub>(R).', t => {
      F.say(t, n, 'By Theorem 6.61 + 6.57(i), unique best approximation is u = P_{U}(sin x) = sum ⟨sin, e_{k}⟩ e_{k} over an ONB of P_{5}(R).');
    });
    s.step('Ex 6C.18 Symbolic derivation (Listing 6.3): even Legendre modes e<sub>1</sub>, e<sub>3</sub>, e<sub>5</sub> vanish by symmetry, because sin x is odd.', t => {
      t.to(L, { leg: 1 }, { dur: 1.2 });
      F.say(t, n, 'Odd modes yield c_{1} = 105(π^{4}-153π^{2}+1485)/(8π^{6}), c_{3} = −315(π^{4}-125π^{2}+1155)/(4π^{8}), and c_{5}.');
    });
    s.step('6.65 Evaluating to 6 significant digits reproduces Book eq. 6.65 verbatim:', t => {
      t.to(L, { u: 1 }, { dur: 1.5 });
      F.say(t, n, 'u(x) = 0.987862 x − 0.155271 x^{3} + 0.00564312 x^{5} (graphs of sin x and u look identical on [−π, π]).');
    });
    s.step('6.66 Contrast calculus degree-5 Taylor polynomial p(x) = x − x<sup>3</sup>/6 + x<sup>5</sup>/120 = 1.000000x − 0.166667x<sup>3</sup> + 0.00833333x<sup>5</sup>.', t => {
      t.to(L, { p: 1 }, { dur: 1.5 });
      F.say(t, n, 'Taylor matches derivatives at x = 0 only, drifting badly once |x| > 2.');
    });
    s.step('Re-measured comparison at x = 3 (Book p. 219): sin 3 = 0.141120, u(3) = 0.142536 (err 0.001416), Taylor p(3) = 0.525000 (err 0.383880).', t => {
      t.to(L, { z: 1 }, { dur: 1 });
      F.say(t, n, 'Taylor error at x = 3 is 271x larger, and global L^{2} norm error ‖sin − p‖ = 0.345 dwarfs ‖sin − u‖ = 0.011.');
    });
    s.done();
  })();

  // Two planes for scenes 6 and 7: the domain V = R^2 and the codomain W = R^2 of T(x, y) = (x + y)(1, 1/2).
  // null T = span((1, -1)), (null T)^perp = span((1, 1)), range T = span((2, 1)), (range T)^perp = span((-1, 2)).
  function pinvPlanes() {
    const PV = plane({ x: 36, y: 64, w: 390, h: 320, xr: [-2.3, 2.7], yr: [-1.7, 2.3], ticks: { x: [-2, 2], y: [-1, 1, 2] } });
    const PW = plane({ x: 532, y: 64, w: 400, h: 320, xr: [-1.7, 3.3], yr: [-1.3, 3.4], ticks: { x: [-1, 1, 2, 3], y: [-1, 1, 2, 3] } });
    function draw(ctx) {
      PV.draw(ctx); PW.draw(ctx);
      tx(ctx, 'domain V = R^{2}', PV.x + 4, PV.y + 12, { size: 14.5, font: 'sans', color: K.v, align: 'left', bold: true });
      tx(ctx, 'codomain W = R^{2}', PW.x + PW.w - 4, PW.y + PW.h - 12, { size: 14.5, font: 'sans', color: K.w, align: 'right', bold: true });
      lineP(ctx, PV, 1, -1, K.bad, { width: 2.4 });
      lineP(ctx, PV, 1, 1, K.U, { width: 2.4 });
      raP(ctx, PV, [0, 0], [1, -1], [1, 1], C.GREY_A, 10);
      tP(ctx, PV, [-1.55, 1.55], 'null T', -4, -12, K.bad, { align: 'left', size: 14.5 });
      tP(ctx, PV, [1.9, 2.1], '(null T)^{⊥}', 6, 0, K.U, { align: 'left', size: 14.5 });
      lineP(ctx, PW, 2, 1, K.w, { width: 2.4 });
      lineP(ctx, PW, -1, 2, K.bad, { width: 1.8, dash: [7, 5] });
      raP(ctx, PW, [0, 0], [2, 1], [-1, 2], C.GREY_A, 10);
      tP(ctx, PW, [-1.6, -0.8], 'range T', 4, -24, K.w, { align: 'left', size: 14.5 });
      tP(ctx, PW, [-1.55, 3.25], '(range T)^{⊥}', 12, 0, K.bad, { align: 'left', size: 14.5 });
      tx(ctx, 'T = [[1, 1], [1/2, 1/2]]', 479, 395, { size: 14, color: K.T });
    }
    // a curved arrow from a point of V to a point of W (or back)
    const thin = (ctx, fn) => { ctx.save(); ctx.globalAlpha *= 0.75; fn(); ctx.restore(); };
    const toW = (ctx, a, b, color, o) => thin(ctx, () => bow(ctx, PV.X(a[0]), PV.Y(a[1]), PW.X(b[0]), PW.Y(b[1]), color, Object.assign({ bend: -40, width: 1.5, head: 8 }, o)));
    const toV = (ctx, b, a, color, o) => thin(ctx, () => bow(ctx, PW.X(b[0]), PW.Y(b[1]), PV.X(a[0]), PV.Y(a[1]), color, Object.assign({ bend: -40, width: 1.5, head: 8, dash: [6, 4] }, o)));
    // the maps themselves, drawn in the gap between the planes
    const gapT = (ctx, u) => { vec(ctx, 434, 96, 550, 96, K.T, { width: 3, u }); tx(ctx, 'T', 492, 80, { size: 17, color: K.T }); };
    const gapD = (ctx, u) => { vec(ctx, 550, 360, 434, 360, K.T, { width: 3, u, dash: [7, 4] }); tx(ctx, 'T^{†}', 492, 344, { size: 17, color: K.T }); };
    return { PV, PW, draw, toW, toV, gapT, gapD };
  }

  // ---------------------------------------------------------------- Scene 6: 6.67-6.69
  (function () {
    if (!document.getElementById('s-four-subspace-bijection-pinv-667-669')) return;
    const s = new Scene('#s-four-subspace-bijection-pinv-667-669');
    F.title(s, '6.67-6.69: T maps (null T)^{⊥} onto range T bijectively, and T^{†} inverts that piece');
    const G = pinvPlanes(), { PV, PW } = G;
    const L = F.layer(s, (ctx, p) => {
      G.draw(ctx);
      G.gapT(ctx, 1);
      // step 1: null T goes to 0
      fade(ctx, 1 - 0.7 * p.onto, () => {
        dP(ctx, PV, [-0.9, 0.9], K.bad, 5); dP(ctx, PV, [1.2, -1.2], K.bad, 5);
        G.toW(ctx, [1.2, -1.2], [0, 0], K.bad, { bend: 30 });
        dP(ctx, PW, [0, 0], K.bad, 5);
        tP(ctx, PW, [0, 0], 'T(null T) = 0', 8, 16, K.bad, { align: 'left', size: 14 });
      });
      // step 2: v = u + x, Tv = Tx = (2, 1)
      fade(ctx, p.onto * (1 - 0.65 * p.inv), () => {
        seg(ctx, PV.X(1), PV.Y(-1), PV.X(2), PV.Y(0), C.GREY_C, { width: 1.2, dash: [4, 4] });
        seg(ctx, PV.X(1), PV.Y(1), PV.X(2), PV.Y(0), C.GREY_C, { width: 1.2, dash: [4, 4] });
        vP(ctx, PV, [0, 0], [1, -1], K.bad, { width: 3 });
        vP(ctx, PV, [0, 0], [2, 0], K.v, { width: 3 });
        tP(ctx, PV, [2, 0], 'v = (2, 0)', 2, 16, K.v, { align: 'left', size: 14.5 });
        tP(ctx, PV, [1, -1], 'u', 12, 4, K.bad);
        G.toW(ctx, [2, 0], [2, 1], K.T, { bend: 50 });
      });
      fade(ctx, p.onto, () => {
        vP(ctx, PV, [0, 0], [1, 1], K.U, { width: 3.6 });
        tP(ctx, PV, [1, 1], 'x = (1, 1)', -10, -12, K.U, { align: 'right', size: 14.5 });
        G.toW(ctx, [1, 1], [2, 1], K.T, { bend: -50 });
        vP(ctx, PW, [0, 0], [2, 1], K.w, { width: 3.6 });
        tP(ctx, PW, [2, 1], 'Tv = Tx = (2, 1)', 8, 16, K.w, { align: 'left', size: 14.5 });
      });
      // step 3: T^dagger w = (T|)^{-1} P_range w
      fade(ctx, p.inv, () => {
        vP(ctx, PW, [0, 0], [1, 3], K.w, { width: 2.6 });
        tP(ctx, PW, [1, 3], 'w = (1, 3)', 8, -6, K.w, { align: 'left', size: 14.5 });
        vP(ctx, PW, [1, 3], [2, 1], K.hi, { width: 1.8, dash: [5, 4], head: 8 });
        raP(ctx, PW, [2, 1], [-2, -1], [-1, 2], K.hi, 10);
        dP(ctx, PW, [2, 1], K.hi, 5);
        G.toV(ctx, [2, 1], [1, 1], K.T, { bend: 100, u: p.inv });
        G.gapD(ctx, p.inv);
        dP(ctx, PV, [1, 1], K.hi, 5.5);
        tP(ctx, PV, [1, 1], 'T^{†}w = (1, 1)', 10, 4, K.hi, { align: 'left', size: 14.5 });
      });
      // step 4: T T^dagger on (range T)^perp gives 0
      fade(ctx, p.tt, () => {
        vP(ctx, PW, [0, 0], [-1, 2], K.bad, { width: 3 });
        bow(ctx, PW.X(-1) + 6, PW.Y(2) + 4, PW.X(0) - 4, PW.Y(0) - 6, K.T, { bend: -22, width: 2 });
        loop(ctx, PW.X(2), PW.Y(1) - 6, K.T);
      });
      // step 5: T^dagger T = P_{(null T)^perp}
      fade(ctx, p.tt2, () => {
        vP(ctx, PV, [2, 0], [1, 1], K.hi, { width: 1.8, dash: [5, 4], head: 8 });
        raP(ctx, PV, [1, 1], [-1, -1], [1, -1], K.hi, 9);
        tP(ctx, PV, [1.5, 0.5], 'P_{(null T)⊥}', 10, -4, K.hi, { align: 'left', size: 14 });
      });
      // ---- text under the planes, one block per step
      const blocks = [
        [['V = null T ⊕ (null T)^{⊥}:  v ∈ (null T)^{⊥} and Tv = 0  ⇒  v ∈ null T ∩ (null T)^{⊥} = {0}', C.GREY_A],
          ['so T is injective on the line (null T)^{⊥}', K.U]],
        [['v = (2, 0) = u + x,  u = (1, -1) ∈ null T,  x = (1, 1) ∈ (null T)^{⊥}:  Tv = Tx = (2, 1)', C.GREY_A],
          ['T|_{(null T)⊥} : (null T)^{⊥} → range T is onto, hence a bijection', K.U]],
        [['P_{range T}(1, 3) = (⟨(1, 3), (2, 1)⟩ / 5)(2, 1) = (2, 1),  and T(1, 1) = (2, 1)', C.GREY_A],
          ['T^{†}(1, 3) = (1, 1);  T^{†} = (1/5)[[2, 1], [2, 1]]', K.hi]],
        [['T invertible would give (null T)^{⊥} = V, P_{range T} = I and T^{†} = T^{-1}; this T is not', C.GREY_A],
          ['TT^{†} = P_{range T}:  (2, 1) ↦ (2, 1),  (-1, 2) ↦ 0', K.T]],
        [['T^{†}T(2, 0) = T^{†}(2, 1) = (1, 1) = P_{(null T)⊥}(2, 0),   T^{†}T(1, -1) = 0', C.GREY_A],
          ['TT^{†}T = T  and  T^{†}TT^{†} = T^{†}', K.hi]]
      ];
      const ks = [p.b1, p.b2, p.b3, p.b4, p.b5];
      blocks.forEach((b, i) => fade(ctx, ks[i], () => b.forEach(([str, col], j) => tx(ctx, str, 480, 426 + j * 24, { size: 14.5, color: col }))));
    }, { onto: 0, inv: 0, tt: 0, tt2: 0, b1: 1, b2: 0, b3: 0, b4: 0, b5: 0 });
    const n = F.note(s, 'If v ∈ (null T)^{⊥} has Tv = 0, then v ∈ null T ∩ (null T)^{⊥} = {0}, so T is injective on (null T)^{⊥}.');
    s.step('6.67 Split finite-dimensional domain V = null T ⊕ (null T)<sup>⊥</sup> (6.49) for any T ∈ L(V, W).', t => {
      F.say(t, n, 'If v ∈ (null T)^{⊥} has Tv = 0, then v ∈ null T ∩ (null T)^{⊥} = {0}, so T is injective on (null T)^{⊥}.');
    });
    s.step('6.67 And for any w = Tv in range T, writing v = u + x (u ∈ null T, x ∈ (null T)<sup>⊥</sup>) gives w = Tx, so the restriction maps onto range T.', t => {
      t.to(L, { onto: 1, b1: 0, b2: 1 }, { dur: 1.2 });
      F.say(t, n, 'Thus T|_{(null T)⊥} is an invertible bijection from (null T)^{⊥} onto range T.');
    });
    s.step('6.68 Definition of T<sup>†</sup> ∈ L(W, V): first project w ∈ W onto range T via P<sub>range T</sub>.', t => {
      t.to(L, { inv: 1, b2: 0, b3: 1 }, { dur: 1.4 });
      F.say(t, n, 'Then pull back to (null T)^{⊥} via (T|_{(null T)⊥})^{−1}: T^{†} w = (T|_{(null T)⊥})^{−1} P_{range T} w.');
    });
    s.step('6.69(a)-(b) If T is invertible, (null T)<sup>⊥</sup> = V and P<sub>range T</sub> = I<sub>W</sub> ⇒ T<sup>†</sup> = T<sup>−1</sup>.', t => {
      t.to(L, { tt: 1, b3: 0, b4: 1 }, { dur: 1 });
      F.say(t, n, 'In general, T T^{†} agrees with P_{range T} on range T (giving w) and on (range T)^{⊥} (giving 0).');
    });
    s.step('6.69(c) Similarly, T<sup>†</sup> T agrees with P<sub>(null T)<sup>⊥</sup></sub> on (null T)<sup>⊥</sup> (giving v) and on null T (giving 0).', t => {
      t.to(L, { tt: 0, inv: 0.35, tt2: 1, b4: 0, b5: 1 }, { dur: 1 });
      F.say(t, n, 'Immediately yields T T^{†} T = T and T^{†} T T^{†} = T^{†} (Ex 6C.22).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 7: 6.70
  (function () {
    if (!document.getElementById('s-pinv-min-norm-least-squares-670')) return;
    const s = new Scene('#s-pinv-min-norm-least-squares-670');
    F.title(s, '6.70: T^{†}w = (1, 1) is the shortest v with ‖Tv - w‖ smallest, for w = (1, 3)');
    const G = pinvPlanes(), { PV, PW } = G;
    const L = F.layer(s, (ctx, p) => {
      G.draw(ctx);
      G.gapT(ctx, 1);
      // W: w, T T^dagger w and a general Tv
      vP(ctx, PW, [0, 0], [1, 3], K.w, { width: 2.6 });
      tP(ctx, PW, [1, 3], 'w = (1, 3)', 8, -6, K.w, { align: 'left', size: 14.5 });
      dP(ctx, PW, [2, 1], K.hi, 5.5);
      tP(ctx, PW, [2, 1], 'TT^{†}w = (2, 1)', 12, 22, K.hi, { align: 'left', size: 14.5 });
      dP(ctx, PV, [1, 1], K.hi, 5.5);
      tP(ctx, PV, [1, 1], 'T^{†}w = (1, 1)', -12, -12, K.hi, { align: 'right', size: 14.5 });
      fade(ctx, 1 - p.min, () => {
        vP(ctx, PV, [0, 0], [2, 0.5], K.v, { width: 3 });
        tP(ctx, PV, [2, 0.5], 'v = (2, 0.5)', 0, -14, K.v, { size: 14.5 });
        G.toW(ctx, [2, 0.5], [2.5, 1.25], K.T, { bend: 30 });
        dP(ctx, PW, [2.5, 1.25], K.v, 5);
        tP(ctx, PW, [2.5, 1.25], 'Tv', 2, -14, K.v);
        seg(ctx, PW.X(1), PW.Y(3), PW.X(2.5), PW.Y(1.25), K.s, { width: 2.6, dash: [7, 4] });
        tP(ctx, PW, [1.75, 2.12], 'Tv - w', 12, -4, K.s, { align: 'left', size: 14.5 });
        seg(ctx, PW.X(1), PW.Y(3), PW.X(2), PW.Y(1), K.bad, { width: 3 });
        seg(ctx, PW.X(2), PW.Y(1), PW.X(2.5), PW.Y(1.25), K.w, { width: 3.4 });
        raP(ctx, PW, [2, 1], [-1, 2], [2, 1], K.hi, 10);
      });
      // step 3: all least-squares minimizers T^dagger w + null T map to (2, 1)
      fade(ctx, p.set, () => {
        lineP(ctx, PV, 1, -1, K.hi, { px: 1, py: 1, width: 2, dash: [8, 5] });
        tP(ctx, PV, [2.3, -0.3], 'T^{†}w + null T', -8, 18, K.hi, { align: 'right', size: 14.5 });
        G.toW(ctx, [-0.2, 2.2], [2, 1], K.T, { bend: -36, dash: [4, 4] });
        G.toW(ctx, [1.8, 0.2], [2, 1], K.T, { bend: 22, dash: [4, 4] });
      });
      // step 4: a minimizer v = (1.8, 0.2) split along null T and (null T)^perp
      fade(ctx, p.min, () => {
        vP(ctx, PV, [0, 0], [1.8, 0.2], K.v, { width: 3 });
        tP(ctx, PV, [1.8, 0.2], 'v = (1.8, 0.2)', 4, 18, K.v, { align: 'left', size: 14.5 });
        vP(ctx, PV, [0, 0], [1, 1], K.U, { width: 3 });
        vP(ctx, PV, [1, 1], [1.8, 0.2], K.bad, { width: 3 });
        tP(ctx, PV, [1.4, 0.6], 'v - T^{†}w', 8, -6, K.bad, { align: 'left', size: 14 });
        raP(ctx, PV, [1, 1], [-1, -1], [1, -1], C.GREY_A, 9);
      });
      // step 5: circle of radius ||T^dagger w|| = sqrt 2 touches the minimizer line at (1, 1)
      fade(ctx, p.circ, () => {
        clipP(ctx, PV, () => {
          ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 2; ctx.setLineDash([5, 4]); ctx.beginPath();
          ctx.arc(PV.X(0), PV.Y(0), PV.k * sqrt(2), 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
        });
        tP(ctx, PV, [-1, -1], '‖y‖ = √2', -6, 18, K.s, { align: 'right', size: 14 });
      });
      const blocks = [
        [['Tv - w = (1.5, -1.75) = (0.5, 0.25) + (1, -2)', C.GREY_A],
          ['T(v - T^{†}w) = (0.5, 0.25) ∈ range T,   TT^{†}w - w = (1, -2) ∈ (range T)^{⊥}', C.GREY_A]],
        [['‖Tv - w‖^{2} = 5.3125 = 0.3125 + 5 = ‖T(v - T^{†}w)‖^{2} + ‖TT^{†}w - w‖^{2}', K.s],
          ['‖T(T^{†}w) - w‖ = √5 ≈ 2.236 ≤ ‖Tv - w‖ ≈ 2.305', K.s]],
        [['equality ⇔ T(v - T^{†}w) = 0 ⇔ v ∈ T^{†}w + null T = {(1 + t, 1 - t)}', K.hi],
          ['every point of that line maps to TT^{†}w = (2, 1)', C.GREY_A]],
        [['v = (1.8, 0.2) = (0.8, -0.8) + (1, 1),  (0.8, -0.8) ∈ null T,  (1, 1) ∈ (null T)^{⊥}', C.GREY_A],
          ['Tv = (2, 1), so v is a least-squares minimizer too', C.GREY_A]],
        [['‖v‖^{2} = 3.28 = 1.28 + 2 = ‖v - T^{†}w‖^{2} + ‖T^{†}w‖^{2} ≥ 2', K.s],
          ['the line touches the circle ‖y‖ = √2 only at T^{†}w = (1, 1)', K.hi]]
      ];
      const ks = [p.b1, p.b2, p.b3, p.b4, p.b5];
      blocks.forEach((b, i) => fade(ctx, ks[i], () => b.forEach(([str, col], j) => tx(ctx, str, 480, 426 + j * 24, { size: 14.5, color: col }))));
    }, { set: 0, min: 0, circ: 0, b1: 1, b2: 0, b3: 0, b4: 0, b5: 0 });
    const n = F.note(s, 'First term T(v − T^{†} w) lies in range T; since T T^{†} = P_{range T}, the second lies in (range T)^{⊥}.');
    s.step('6.70(a) Split residual Tv − w = (Tv − T T<sup>†</sup> w) + (T T<sup>†</sup> w − w) in codomain W:', t => {
      F.say(t, n, 'First term T(v − T^{†} w) lies in range T; since T T^{†} = P_{range T}, the second lies in (range T)^{⊥}.');
    });
    s.step('6.70(a) Apply Pythagorean Theorem (6.12) in W: ‖Tv − w‖<sup>2</sup> = ‖T(v − T<sup>†</sup> w)‖<sup>2</sup> + ‖T T<sup>†</sup> w − w‖<sup>2</sup>.', t => {
      t.to(L, { b1: 0, b2: 1 }, { dur: 0.8 });
      F.say(t, n, 'Proves ‖T(T^{†} w) − w‖ ≤ ‖Tv − w‖ (overdetermined best fit when w ∉ range T).');
    });
    s.step('6.70(a) Equality in ‖T(T<sup>†</sup> w) − w‖ ≤ ‖Tv − w‖ holds iff ‖T(v − T<sup>†</sup> w)‖ = 0.', t => {
      t.to(L, { set: 1, b2: 0, b3: 1 }, { dur: 1.1 });
      F.say(t, n, '⇔ v − T^{†} w ∈ null T ⇔ v ∈ T^{†} w + null T (the entire set of least-squares minimizers).');
    });
    s.step('6.70(b) Now pick any minimizer v ∈ T<sup>†</sup> w + null T (underdetermined tie-breaking when null T ≠ {0}).', t => {
      t.to(L, { min: 1, b3: 0, b4: 1 }, { dur: 1.1 });
      F.say(t, n, 'Split v = (v − T^{†} w) + T^{†} w in domain V, where v − T^{†} w ∈ null T, T^{†} w ∈ (null T)^{⊥}.');
    });
    s.step('6.70(b) Apply Pythagorean Theorem (6.12) in V: ‖v‖<sup>2</sup> = ‖v − T<sup>†</sup> w‖<sup>2</sup> + ‖T<sup>†</sup> w‖<sup>2</sup> ≥ ‖T<sup>†</sup> w‖<sup>2</sup>.', t => {
      t.to(L, { circ: 1, b4: 0, b5: 1 }, { dur: 1.1 });
      F.say(t, n, 'Equality ‖T^{†} w‖ = ‖v‖ holds iff v − T^{†} w = 0 ⇔ v = T^{†} w (the unique minimum-norm minimizer).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 8: 6.71-6.72, Ex 6C.21
  (function () {
    if (!document.getElementById('s-pinv-worked-example-671-672')) return;
    const s = new Scene('#s-pinv-worked-example-671-672');
    F.title(s, '6.71-6.72: computing T^{†} for T(a, b, c, d) = (a + b + c, 2c + d, 0)');
    const L = F.layer(s, (ctx, p) => {
      // ---- left column: T, its range and null space (replaced by Ex 6C.21 in step 5)
      fade(ctx, 1 - p.ex, () => {
        panel(ctx, 24, 50, 450, 214, { title: '6.71  T ∈ L(F^{4}, F^{3})', color: K.T });
        lt(ctx, 'M(T) =', 40, 134, K.T, 15);
        matrix(ctx, 100, 92, [['1', '1', '1', '0'], ['0', '0', '2', '1'], ['0', '0', '0', '0']], { cw: 38, ch: 28, size: 15, color: (r) => (r === 2 ? K.bad : C.WHITE) });
        lt(ctx, 'rank 2', 268, 104, K.s);
        lt(ctx, 'dim null T = 4 - 2 = 2', 268, 128, K.bad);
        lt(ctx, 'range T = {(x, y, 0)}', 268, 152, K.w);
        lt(ctx, 'P_{range T}', 40, 216, K.w);
        slots(ctx, 132, 200, ['x', 'y', 'z'], { cw: 40, ch: 30, color: K.w });
        tx(ctx, '↦', 282, 216, { size: 18, color: K.w });
        slots(ctx, 302, 200, ['x', 'y', '0'], { cw: 40, ch: 30, color: i => (i === 2 ? K.bad : K.w), textColor: i => (i === 2 ? K.bad : C.WHITE) });
        seg(ctx, 222, 202, 250, 228, K.bad, { width: 2.2 });
        tx(ctx, 'drop z', 380, 246, { size: 13.5, color: K.bad });
      });
      fade(ctx, (1 - p.ex) * (0.55 + 0.45 * p.nul), () => {
        panel(ctx, 24, 276, 450, 196, { title: 'basis of null T:  a + b + c = 0,  2c + d = 0', color: K.bad });
        fade(ctx, p.nul, () => {
          lt(ctx, '(a, b, c, d) = (-b - c, b, c, -2c)', 40, 322);
          lt(ctx, 'n_{1}', 40, 366, K.bad, 15);
          slots(ctx, 76, 350, ['-1', '1', '0', '0'], { cw: 40, ch: 30, color: K.bad });
          lt(ctx, 'b = 1, c = 0', 260, 366, C.GREY_B, 14);
          lt(ctx, 'n_{2}', 40, 410, K.bad, 15);
          slots(ctx, 76, 394, ['-1', '0', '1', '-2'], { cw: 40, ch: 30, color: K.bad });
          lt(ctx, 'b = 0, c = 1', 260, 410, C.GREY_B, 14);
          lt(ctx, 'Tn_{1} = Tn_{2} = (0, 0, 0)', 40, 452, K.bad, 14);
        });
      });
      // step 5: Ex 6C.21
      fade(ctx, p.ex, () => {
        panel(ctx, 24, 50, 450, 422, { title: 'Ex 6C.21  T(a, b, c) = (a + b + c, 2b + 3c)', color: K.T });
        lt(ctx, 'M(T) =', 40, 110, K.T, 15);
        matrix(ctx, 100, 82, [['1', '1', '1'], ['0', '2', '3']], { cw: 38, ch: 28, size: 15 });
        lt(ctx, 'rank 2: surjective onto F^{2}', 236, 98, K.s, 14);
        lt(ctx, 'null T = span((1, -3, 2))', 236, 122, K.bad, 14);
        lt(ctx, 'T^{†} =  (1/14)', 40, 204, K.hi, 15);
        matrix(ctx, 150, 162, [['13', '-5'], ['3', '1'], ['-2', '4']], { cw: 44, ch: 28, size: 15, color: () => K.hi });
        lt(ctx, 'columns ⊥ (1, -3, 2):', 268, 176, C.GREY_B, 14);
        lt(ctx, '13 - 9 - 4 = 0,  -5 - 3 + 8 = 0', 268, 200, C.GREY_B, 14);
        lt(ctx, 'TT^{†} = (1/14)', 40, 300, K.s, 15);
        matrix(ctx, 150, 272, [['14', '0'], ['0', '14']], { cw: 44, ch: 28, size: 15, color: () => K.s });
        tx(ctx, '= I on F^{2}', 270, 300, { size: 15, color: K.s, align: 'left' });
        lt(ctx, 'row 1: 13 + 3 - 2 = 14,  -5 + 1 + 4 = 0', 40, 360, C.GREY_A, 14);
        lt(ctx, 'row 2: 2·3 + 3·(-2) = 0,  2·1 + 3·4 = 14', 40, 384, C.GREY_A, 14);
        lt(ctx, 'T^{†}(x, y) = (1/14)(13x - 5y, 3x + y, -2x + 4y)', 40, 430, K.hi, 14.5);
      });
      // ---- right column: the 4 x 4 system and its solution
      fade(ctx, 0.55 + 0.45 * Math.max(p.sys, p.ex), () => {
        panel(ctx, 490, 50, 446, 422, { title: '6.72  T^{†}(x, y, z): solve inside (null T)^{⊥}', color: K.hi });
      });
      // poster: the dimension picture F^4 = null T + (null T)^perp -> F^3 = range T + (range T)^perp
      fade(ctx, 1 - p.sys, () => {
        lt(ctx, 'F^{4} = null T ⊕ (null T)^{⊥}', 512, 104, C.GREY_A);
        slots(ctx, 512, 122, ['n_{1}', 'n_{2}', '', ''], { cw: 44, ch: 34, color: i => (i < 2 ? K.bad : K.U), textColor: () => K.bad });
        lt(ctx, 'F^{3} = range T ⊕ (range T)^{⊥}', 636, 286, C.GREY_A);
        slots(ctx, 636, 304, ['x', 'y', 'z'], { cw: 44, ch: 34, color: i => (i < 2 ? K.w : K.bad) });
        vec(ctx, 659, 162, 685, 270, K.T, { width: 2.6 });
        tx(ctx, 'T, a bijection', 684, 212, { size: 14.5, color: K.T, align: 'left' });
        vec(ctx, 559, 162, 559, 262, K.bad, { width: 2.6 });
        tx(ctx, 'T', 548, 212, { size: 14.5, color: K.bad, align: 'right' });
        tx(ctx, '0', 559, 280, { size: 16, color: K.bad });
        lt(ctx, 'dim (null T)^{⊥} = 4 - 2 = 2 = dim range T', 512, 410, K.s, 14);
        lt(ctx, 'T^{†}(x, y, z) depends on x, y only', 512, 434, K.hi, 14);
      });
      fade(ctx, p.sys, () => {
        const cells = [['1', '1', '1', '0', 'x'], ['0', '0', '2', '1', 'y'], ['-1', '1', '0', '0', '0'], ['-1', '0', '1', '-2', '0']];
        matrix(ctx, 520, 92, cells, { cw: 42, ch: 30, size: 15, color: (r, c) => (c === 4 ? K.w : r < 2 ? K.T : K.bad), bg: (r) => (r < 2 ? K.T : K.bad) });
        seg(ctx, 520 + 4 * 42, 94, 520 + 4 * 42, 92 + 118, C.GREY_C, { width: 1.2 });
        lt(ctx, 'T(a, b, c, d) = (x, y, 0)', 748, 122, K.T, 14);
        lt(ctx, '⟨v, n_{1}⟩ = 0', 748, 167, K.bad, 14);
        lt(ctx, '⟨v, n_{2}⟩ = 0', 748, 197, K.bad, 14);
      });
      fade(ctx, p.sol, () => {
        lt(ctx, 'b = a,  c = x - 2a,  d = y - 2c = y - 2x + 4a', 506, 246, C.GREY_A, 14);
        lt(ctx, '-a + (x - 2a) - 2(y - 2x + 4a) = 5x - 2y - 11a = 0', 506, 270, C.GREY_A, 14);
        lt(ctx, 'T^{†}(x, y, z) = (1/11)', 506, 320, K.hi, 15);
        matrix(ctx, 680, 290, [['5x - 2y'], ['5x - 2y'], ['x + 4y'], ['-2x + 3y']], { cw: 92, ch: 26, size: 14.5, color: () => K.hi });
        lt(ctx, 'check w = (11, 0, 5):', 506, 414, C.GREY_B, 14);
        slots(ctx, 662, 400, ['5', '5', '1', '-2'], { cw: 36, ch: 28, color: K.hi, size: 14.5 });
        lt(ctx, 'T(5, 5, 1, -2) = (11, 0, 0),  ⊥ n_{1}, n_{2}', 506, 448, K.s, 14);
      });
    }, { nul: 0, sys: 0, sol: 0, ex: 0 });
    const n = F.note(s, 'range T = {(x, y, 0)}, so P_{range T}(x, y, z) = (x, y, 0) simply drops z.');
    s.step('6.71 Given T(a, b, c, d) = (a + b + c, 2c + d, 0) in L(F<sup>4</sup>, F<sup>3</sup>): neither injective (dim null T = 2) nor surjective (range T = {(x, y, 0)}).', t => {
      F.say(t, n, 'range T = {(x, y, 0)}, so P_{range T}(x, y, z) = (x, y, 0) simply drops z.');
    });
    s.step('6.71 Find a basis of null T = {a + b + c = 0, 2c + d = 0}: parameterize (a, b, c, d) = (−b − c, b, c, −2c) with b, c free.', t => {
      t.to(L, { nul: 1 }, { dur: 1 });
      F.say(t, n, 'Gives basis n_{1} = (−1, 1, 0, 0) and n_{2} = (−1, 0, 1, −2) of 2D null T.');
    });
    s.step('6.72 By 6.68, T<sup>†</sup>(x, y, z) is the unique (a, b, c, d) in (null T)<sup>⊥</sup> with T(a, b, c, d) = (x, y, 0).', t => {
      t.to(L, { sys: 1 }, { dur: 1 });
      F.say(t, n, '4 equations: a + b + c = x,  2c + d = y,  −a + b = 0 (⟨v, n_{1}⟩ = 0),  and −a + c − 2d = 0 (⟨v, n_{2}⟩ = 0).');
    });
    s.step('6.72 Substitute b = a and c = x − 2a, d = y − 2x + 4a into −a + (x − 2a) − 2(y − 2x + 4a) = 0.', t => {
      t.to(L, { sol: 1 }, { dur: 1.1 });
      F.say(t, n, '5x − 2y − 11a = 0 ⇒ a = b = (5x − 2y)/11, c = (x + 4y)/11, d = (−2x + 3y)/11.');
    });
    s.step('Ex 6C.21 Same recipe on T(a,b,c) = (a+b+c, 2b+3c) in L(F<sup>3</sup>, F<sup>2</sup>) (surjective, null T = span((1, −3, 2))).', t => {
      t.to(L, { ex: 1 }, { dur: 1.1 });
      F.say(t, n, 'Yields T^{†}(x, y) = (1/14)(13x − 5y, 3x + y, −2x + 4y) with T T^{†} = I on F^{2}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 9: Ex 6C.16
  (function () {
    if (!document.getElementById('s-infinite-dim-complement-caution-6c16')) return;
    const s = new Scene('#s-infinite-dim-complement-caution-6c16');
    F.title(s, 'Ex 6C.16: in C[-1, 1] the subspace U = {f : f(0) = 0} has U^{⊥} = {0}');
    const P = plane({ x: 40, y: 58, w: 540, h: 410, xr: [-1.12, 1.12], yr: [-1.15, 1.55], equal: false, grid: false, ticks: { x: [-1, -0.5, 0.5, 1], y: [-1, 1] } });
    const g = x => 0.6 - 0.3 * x;
    const tent = (m, x) => Math.max(0, 1 - m * Math.abs(x));
    const L = F.layer(s, (ctx, p) => {
      P.draw(ctx);
      // step 1: members of U pass through (0, 0); the constant 1 does not
      fade(ctx, 1 - 0.75 * Math.max(p.g, p.m2), () => {
        curve(ctx, P, x => x, -1, 1, K.U, { width: 2.2 });
        curve(ctx, P, x => 0.8 * x * x + 0.3 * x, -1, 1, K.U, { width: 2.2 });
        curve(ctx, P, x => -0.7 * Math.sin(2.5 * x), -1, 1, K.U, { width: 2.2 });
        tP(ctx, P, [1, 1.1], 'f ∈ U', -4, -10, K.U, { align: 'right' });
      });
      curve(ctx, P, () => 1, -1, 1, K.bad, { width: 2.6 + 1.6 * p.one });
      tP(ctx, P, [-1, 1], '1 ∉ U', 4, -14, K.bad, { align: 'left' });
      dP(ctx, P, [0, 0], K.hi, 5.5);
      // steps 2-3: g in U^perp, f = x^2 g, integrand x^2 g^2 >= 0
      const a = 1 - p.kill;
      fade(ctx, p.g * (1 - p.m2), () => {
        band(ctx, P, x => x * x * (a * g(x)) ** 2, () => 0, -1, 1, K.s, 0.45);
        curve(ctx, P, x => x * (a * g(x)) ** 2, -1, 1, C.GREY_B, { width: 1.8, dash: [4, 4] });
        curve(ctx, P, x => x * x * a * g(x), -1, 1, K.U, { width: 2.8 });
        curve(ctx, P, x => a * g(x), -1, 1, K.v, { width: 3.4 });
        // legend above the line y = 1
        const ly1 = P.Y(1.46), ly2 = P.Y(1.28), lx = P.X(-1.05);
        seg(ctx, lx, ly1, lx + 22, ly1, K.v, { width: 3.4 }); lt(ctx, 'g ∈ U^{⊥}', lx + 30, ly1, K.v, 14);
        seg(ctx, lx + 130, ly1, lx + 152, ly1, K.U, { width: 2.8 }); lt(ctx, 'f = x^{2}g ∈ U', lx + 160, ly1, K.U, 14);
        ctx.save(); ctx.fillStyle = K.s; ctx.globalAlpha *= 0.45; ctx.fillRect(lx, ly2 - 6, 22, 12); ctx.restore();
        lt(ctx, 'x^{2}g(x)^{2} ≥ 0', lx + 30, ly2, K.s, 14);
        seg(ctx, lx + 130, ly2, lx + 152, ly2, C.GREY_B, { width: 1.8, dash: [4, 4] }); lt(ctx, 'x g(x)^{2}: changes sign', lx + 160, ly2, C.GREY_B, 14);
        if (a < 0.3) tP(ctx, P, [-0.75, 0], 'g = 0', 0, -16, K.v, { size: 16 });
      });
      // step 5: g - g(0) f_m in U approaches g
      fade(ctx, p.m2, () => {
        const mi = Math.min(3, Math.floor(p.m * 3.999)), m = 2 ** (1 + mi);
        curve(ctx, P, g, -1, 1, K.v, { width: 4.5 });
        curve(ctx, P, x => g(0) * tent(m, x), -1, 1, C.GREY_B, { width: 1.6, dash: [4, 4], n: 800 });
        curve(ctx, P, x => g(x) - g(0) * tent(m, x), -1, 1, K.U, { width: 2.6, n: 800 });
        tP(ctx, P, [-0.9, g(-0.9)], 'g', 0, 18, K.v, { size: 16 });
        tP(ctx, P, [0.62, g(0.62)], 'g - g(0)f_{m} ∈ U', 6, 22, K.U, { size: 14.5, align: 'left' });
        tP(ctx, P, [0.06, 0.6], 'g(0)f_{m}', 10, 0, C.GREY_B, { size: 14, align: 'left' });
        tx(ctx, `m = ${m}:  ‖g - (g - g(0)f_{m})‖ = 0.6·√(2/(3m)) = ${(0.6 * sqrt(2 / (3 * m))).toFixed(3)}`, P.X(0), P.Y(-0.95), { size: 14.5, color: K.s });
      });
      // ---- right panel
      panel(ctx, 596, 50, 340, 422, { title: 'V = C[-1, 1],  ⟨f, g⟩ = ∫_{-1}^{1} fg', color: K.v });
      const X0 = 610;
      lt(ctx, 'U = {f ∈ V : f(0) = 0} = null φ', X0, 88, K.U);
      lt(ctx, 'φ(f) = f(0);  infinite-dimensional', X0, 110, C.GREY_B, 14);
      fade(ctx, p.g, () => {
        lt(ctx, 'g ∈ U^{⊥},  f = x^{2}g ∈ U', X0, 140, K.v);
        lt(ctx, '0 = ⟨f, g⟩ = ∫ x^{2}g(x)^{2} dx', X0, 162, K.s);
      });
      fade(ctx, p.kill, () => {
        lt(ctx, 'x^{2}g^{2} ≥ 0 continuous ⇒ g(x) = 0, x ≠ 0', X0, 192, C.GREY_A, 14);
        lt(ctx, 'continuity ⇒ g(0) = 0:  U^{⊥} = {0}', X0, 214, K.Up);
      });
      fade(ctx, p.one, () => {
        lt(ctx, 'U ⊕ U^{⊥} = U ≠ V  (1 is missed)', X0, 244, K.bad);
        lt(ctx, '(U^{⊥})^{⊥} = {0}^{⊥} = V ≠ U', X0, 266, K.bad);
        lt(ctx, '6.49, 6.52 and 6.54 all fail', X0, 288, K.bad);
      });
      fade(ctx, p.m2, () => {
        lt(ctx, 'tent f_{m}(x) = max(0, 1 - m|x|)', X0, 320, C.GREY_B);
        lt(ctx, 'g - g(0)f_{m} ∈ U → g in the norm', X0, 342, K.U);
        lt(ctx, 'so U is not closed', X0, 364, K.U);
        lt(ctx, 'finite-dimensional subspaces are', X0, 400, K.s);
        lt(ctx, 'closed, and 6.49-6.54 hold for them', X0, 422, K.s);
      });
    }, { g: 0, kill: 0, one: 0, m: 0, m2: 0 });
    const n = F.note(s, 'U is an infinite-dimensional proper subspace of V (e.g. the constant function 1 is not in U).');
    s.step('6C.16 Consider infinite-dimensional V = C[−1, 1] with ⟨f, g⟩ = ∫<sub>−1</sub><sup>1</sup> fg, and U = {f ∈ V : f(0) = 0}.', t => {
      F.say(t, n, 'U is an infinite-dimensional proper subspace of V (e.g. the constant function 1 is not in U).');
    });
    s.step('6C.16(a) Suppose g ∈ U<sup>⊥</sup>: define f(x) = x<sup>2</sup> g(x) (the choice x g(x) would give int x g(x)<sup>2</sup>, whose sign can cancel).', t => {
      t.to(L, { g: 1 }, { dur: 1.1 });
      F.say(t, n, 'Since f is continuous and f(0) = 0, f lies in U → 0 = ⟨f, g⟩ = ∫_{−1}^{1} x^{2} g(x)^{2} dx.');
    });
    s.step('6C.16(a) Nonnegativity + continuity of x<sup>2</sup> g(x)<sup>2</sup> gives g(x) = 0 for all x ≠ 0, and continuity of g gives g(0) = 0.', t => {
      t.to(L, { kill: 1 }, { dur: 1.5 });
      F.say(t, n, 'Hence U^{⊥} = {0}.');
    });
    s.step('6C.16(b) Theorem 6.49 fails: U + U<sup>⊥</sup> = U + {0} = U ≠ C[−1, 1]', t => {
      t.to(L, { one: 1 }, { dur: 1 });
      F.say(t, n, 'Theorems 6.52 & 6.54 also fail: (U^{⊥})^{⊥} = {0}^{⊥} = C[−1, 1] ≠ U even though U^{⊥} = {0}.');
    });
    s.step('Connection to Ex 6B.22 & 6B.23: U = null φ for φ(f) = f(0) is not closed in the L<sup>2</sup> norm, since g − g(0)f<sub>m</sub> lies in U and tends to g for tent spikes f<sub>m</sub>.', t => {
      t.to(L, { m2: 1, one: 0.3 }, { dur: 0.8 });
      t.then();
      t.to(L, { m: 1 }, { dur: 2 });
      F.say(t, n, 'Finite-dimensional subspaces are always closed and complete (6B.23c), so this breakdown cannot happen for them.');
    });
    s.done();
  })();
})();
