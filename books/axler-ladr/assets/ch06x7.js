/* Axler, Linear Algebra Done Right 4e, ch06x7 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, lerp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/norm green,
  // subspace and projection purple, polynomial orange, functional maroon, null space/residual red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, f: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // Right-angle mark at corner (x, y) between the directions toward (ax, ay) and (bx, by).
  function ra(ctx, x, y, ax, ay, bx, by, color, s = 10) {
    const l1 = Math.hypot(ax - x, ay - y) || 1, l2 = Math.hypot(bx - x, by - y) || 1;
    const ux = (ax - x) / l1 * s, uy = (ay - y) / l1 * s, vx = (bx - x) / l2 * s, vy = (by - y) / l2 * s;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    ctx.moveTo(x + ux, y + uy); ctx.lineTo(x + ux + vx, y + uy + vy); ctx.lineTo(x + vx, y + vy); ctx.stroke();
    ctx.restore();
  }
  // A filled polygon with outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    if (o.width !== 0) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  }
  // Graph of f on [a, a + u (b - a)] in plane P, clipped to the plane box.
  function curve(ctx, P, f, a, b, color, o = {}) {
    const u = o.u ?? 1, n = o.n ?? 240;
    if (u <= 0.001) return;
    const e = a + (b - a) * u;
    clipP(ctx, P, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.lineJoin = 'round';
      ctx.setLineDash(o.dash || []);
      ctx.beginPath();
      for (let i = 0; i <= n; i++) { const x = a + (e - a) * i / n, X = P.X(x), Y = P.Y(f(x)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.restore();
    });
  }
  // Shade between the graphs of f and g on [a, b] in plane P.
  function area(ctx, P, f, g, a, b, color, fa = 0.25) {
    const n = 200, pts = [];
    for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n; pts.push([P.X(x), P.Y(f(x))]); }
    for (let i = n; i >= 0; i--) { const x = a + (b - a) * i / n; pts.push([P.X(x), P.Y(g(x))]); }
    clipP(ctx, P, () => poly(ctx, pts, color, { fa, width: 0 }));
  }
  // A full line through the point (px, py) with direction (dx, dy), clipped to plane P.
  function line(ctx, P, px, py, dx, dy, color, o = {}) {
    clipP(ctx, P, () => seg(ctx, P.X(px - 20 * dx), P.Y(py - 20 * dy), P.X(px + 20 * dx), P.Y(py + 20 * dy), color, o));
  }
  // A short legend line (solid or dashed) followed by text.
  function legend(ctx, x, y, color, str, o = {}) {
    seg(ctx, x, y, x + 22, y, color, { width: o.width ?? 2.6, dash: o.dash });
    tx(ctx, str, x + 30, y, { size: o.size ?? 13.5, color: o.tc || color, align: 'left' });
  }
  const ZERO = () => 0;

  // ---------------------------------------------------------------- Scene 1: 6C.13-6C.15
  (function () {
    if (!document.getElementById('s-6c13-6c15-real-riesz-self-dual-r4-fit')) return;
    const s = new Scene('#s-6c13-6c15-real-riesz-self-dual-r4-fit');
    F.title(s, 'Exercises 6C.13-6C.15: Φ(v) = φ_{v} is an isomorphism, orthonormal bases are self-dual, a best fit in R^{4}');
    // 6C.13 sample: V = R^2, v = (2, 1), level lines of phi_v(u) = 2x + y
    const PA = plane({ x: 34, y: 86, w: 190, h: 184, xr: [-1.2, 2.8], yr: [-1.4, 2.4] });
    // 6C.14 sample: e_1 at 25 degrees, e_2 at 115 degrees
    const PB = plane({ x: 34, y: 318, w: 210, h: 146, xr: [-0.75, 1.35], yr: [-0.3, 1.25] });
    const a25 = 25 * Math.PI / 180, E1 = [Math.cos(a25), Math.sin(a25)], E2 = [-Math.sin(a25), Math.cos(a25)];
    // 6C.15: U in its orthonormal coordinates e_1 = u_1/sqrt2, e_2 = (u_2 - u_1)/sqrt5
    const PU = plane({ x: 486, y: 84, w: 184, h: 372, xr: [-0.45, 2.75], yr: [-0.45, 5.75] });
    const r2 = Math.SQRT2, r5 = Math.sqrt(5), ua = 3 / r2, ub = 11 / r5;
    const L = F.layer(s, (ctx, p) => {
      // ---- 6C.13
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 440, 230, { title: '6C.13  F = R:  Φ(v) = φ_{v},  φ_{v}(u) = ⟨u, v⟩', color: K.f });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        line(ctx, PA, 0, 0, 1, -2, K.f, { width: 1.8, dash: [6, 4] });
        line(ctx, PA, 2, 1, 1, -2, K.f, { width: 2.2 });
        tx(ctx, 'φ_{v} = 0', A(-0.75, 2.15)[0], A(-0.75, 2.15)[1], { size: 13.5, color: K.f, align: 'left' });
        tx(ctx, 'φ_{v} = 5', A(2.2, -1.1)[0], A(2.2, -1.1)[1], { size: 13.5, color: K.f, align: 'right' });
        ra(ctx, ...A(0, 0), ...A(2, 1), ...A(-0.5, 1), K.hi, 9);
        vec(ctx, ...A(0, 0), ...A(2, 1), K.v, { width: 3.2 });
        dot(ctx, ...A(2, 1), K.f, 4);
        tx(ctx, 'v = (2, 1)', A(1.1, 0.55)[0] + 6, A(1.1, 0.55)[1] + 14, { size: 14, color: K.v, align: 'left' });
        // V and V' with the map Phi
        const vx = 284, wx = 420, cy = 140;
        fade(ctx, 1, () => {
          blob(ctx, vx, cy, 34, 44, K.v);
          blob(ctx, wx, cy, 34, 44, K.f, { fillAlpha: 0.1 + 0.3 * p.dim });
          tx(ctx, 'V', vx - 40, 102, { size: 15, color: K.v, align: 'right' });
          tx(ctx, 'V′', wx + 40, 102, { size: 15, color: K.f, align: 'left' });
          bow(ctx, vx + 38, 120, wx - 38, 120, K.T, { bend: -16 });
          tx(ctx, 'Φ', (vx + wx) / 2, 98, { size: 15, color: K.T });
          dot(ctx, vx + 8, 122, K.v, 4); tx(ctx, 'v', vx - 2, 122, { size: 14, color: K.v, align: 'right' });
          dot(ctx, vx, 160, C.GREY_A, 4); tx(ctx, '0', vx + 8, 160, { size: 14, align: 'left' });
          dot(ctx, wx + 8, 122, K.f, 4); tx(ctx, 'φ_{v}', wx - 2, 122, { size: 14, color: K.f, align: 'right' });
          dot(ctx, wx, 160, C.GREY_A, 4); tx(ctx, '0', wx + 8, 160, { size: 14, align: 'left' });
          seg(ctx, vx + 10, 160, wx - 8, 160, C.GREY_C, { width: 1.2, dash: [3, 4] });
        });
        const cx = 351;
        tx(ctx, 'Φ(v) = 0  ⇒  φ_{v}(v) = ‖v‖^{2} = 0', cx, 202, { size: 13.5, color: K.s });
        tx(ctx, '⇒  v = 0:  null Φ = {0}, Φ injective', cx, 224, { size: 13.5, color: K.s });
        fade(ctx, 0.25 + 0.75 * p.dim, () => {
          tx(ctx, 'dim V′ = dim V = 2:  injective ⇒ onto', cx, 248, { size: 13.5, color: K.f });
          tx(ctx, 'Φ : V → V′ is an isomorphism', cx, 270, { size: 14, color: K.hi, bold: true });
        });
      });
      // ---- 6C.14
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 24, 290, 440, 182, { title: '6C.14  ⟨e_{j}, e_{k}⟩ = δ_{j,k}:  dual basis φ_{k} ↔ e_{k}', color: K.f });
        PB.draw(ctx);
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        line(ctx, PB, 0, 0, ...E2, K.f, { width: 1.8 });
        line(ctx, PB, ...E1, ...E2, K.f, { width: 1.8 });
        line(ctx, PB, 0, 0, ...E1, C.MAROON_A, { width: 1.6, dash: [5, 4] });
        line(ctx, PB, ...E2, ...E1, C.MAROON_A, { width: 1.6, dash: [5, 4] });
        ra(ctx, ...B(0, 0), ...B(...E1), ...B(...E2), K.hi, 9);
        vec(ctx, ...B(0, 0), ...B(...E1), K.v, { width: 3 });
        vec(ctx, ...B(0, 0), ...B(...E2), K.v, { width: 3 });
        dot(ctx, ...B(...E1), K.hi, 3.5 + 1.5 * p.eB);
        dot(ctx, ...B(...E2), K.hi, 3.5 + 1.5 * p.eB);
        tx(ctx, 'e_{1}', B(...E1)[0] + 10, B(...E1)[1] + 5, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', B(...E2)[0] - 12, B(...E2)[1] - 2, { size: 15, color: K.v, align: 'right' });
        const mx = 330, my = 352;
        tx(ctx, 'e_{1}', mx + 22, my - 12, { size: 14, color: K.v });
        tx(ctx, 'e_{2}', mx + 66, my - 12, { size: 14, color: K.v });
        tx(ctx, '⟨·, e_{1}⟩', mx - 8, my + 15, { size: 14, color: K.f, align: 'right' });
        tx(ctx, '⟨·, e_{2}⟩', mx - 8, my + 45, { size: 14, color: C.MAROON_A, align: 'right' });
        matrix(ctx, mx, my, [['1', '0'], ['0', '1']], { cw: 44, ch: 30, size: 16,
          color: (r, c) => (r === c ? K.s : C.GREY_A), bg: (r, c) => (r === c && p.eB > 0.5 ? K.s : null) });
        legend(ctx, 268, 436, K.f, '⟨u, e_{1}⟩ = 0 and 1', { width: 1.8 });
        legend(ctx, 268, 458, C.MAROON_A, '⟨u, e_{2}⟩ = 0 and 1', { width: 1.6, dash: [5, 4] });
      });
      // ---- 6C.15
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 476, 50, 460, 422, { title: '6C.15  U = span(u_{1}, u_{2}) in R^{4},  v = (1, 2, 3, 4)', color: K.U });
        const U = (x, y) => [PU.X(x), PU.Y(y)];
        poly(ctx, [U(-0.45, -0.45), U(2.75, -0.45), U(2.75, 5.75), U(-0.45, 5.75)], K.U, { fa: 0.08, width: 1 });
        PU.draw(ctx);
        tx(ctx, 'e_{1}', PU.x + PU.w - 4, PU.Y(0) + 14, { size: 14, color: K.U, align: 'right' });
        tx(ctx, 'e_{2}', PU.X(0) - 8, PU.y + 10, { size: 14, color: K.U, align: 'right' });
        tx(ctx, 'U', PU.x + PU.w - 10, PU.Y(2.6), { size: 16, color: K.U, align: 'right' });
        tx(ctx, 'U in coordinates e_{1}, e_{2}', PU.x + PU.w / 2, PU.y + PU.h + 13, { size: 13, color: C.GREY_B });
        vec(ctx, ...U(0, 0), ...U(r2, 0), K.v, { width: 3 });
        vec(ctx, ...U(0, 0), ...U(r2, r5), K.v, { width: 3 });
        vec(ctx, ...U(r2, 0), ...U(r2, r5), K.v, { width: 2.2, dash: [6, 4] });
        ra(ctx, ...U(r2, 0), ...U(0, 0), ...U(r2, r5), K.hi, 9);
        tx(ctx, 'u_{1}', U(0.7, 0)[0], U(0.7, 0)[1] + 14, { size: 14.5, color: K.v });
        tx(ctx, 'u_{2}', U(0.88, 0.8)[0], U(0.88, 0.8)[1], { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'u_{2} - u_{1}', U(r2, 1.5)[0] + 6, U(r2, 1.5)[1], { size: 14, color: K.v, align: 'left' });
        fade(ctx, p.fit, () => {
          seg(ctx, ...U(ua, ub), ...U(ua, 0), K.U, { width: 1.4, dash: [4, 4] });
          seg(ctx, ...U(ua, ub), ...U(0, ub), K.U, { width: 1.4, dash: [4, 4] });
          vec(ctx, ...U(0, 0), ...U(ua, ub), K.U, { width: 3.4 });
          dot(ctx, ...U(ua, ub), K.U, 5);
          tx(ctx, 'u = P_{U}v', U(ua, ub)[0] - 6, U(ua, ub)[1] - 14, { size: 14.5, color: K.U, align: 'right' });
          tx(ctx, '3/√2', U(ua, 0)[0] - 4, U(ua, 0)[1] + 14, { size: 13.5, color: K.s, align: 'right' });
          tx(ctx, '11/√5', U(0, ub)[0] + 6, U(0, ub)[1] - 11, { size: 13.5, color: K.s, align: 'left' });
        });
        // coordinates in R^4
        const sx = 752, row = (y, lab, vals, col, tc) => {
          tx(ctx, lab, sx - 10, y + 14, { size: 14.5, color: tc || col, align: 'right' });
          slots(ctx, sx, y, vals, { cw: 40, ch: 28, gap: 5, size: 13.5, color: col, textColor: tc || C.WHITE });
        };
        row(86, 'u_{1}', ['1', '1', '0', '0'], K.v);
        row(122, 'u_{2}', ['1', '1', '1', '2'], K.v);
        row(158, 'u_{2} - u_{1}', ['0', '0', '1', '2'], K.v);
        tx(ctx, '⟨u_{1}, u_{2} - u_{1}⟩ = 0 + 0 + 0 + 0 = 0', 805, 206, { size: 13.5, color: K.s });
        tx(ctx, 'e_{1} = u_{1}/√2,   e_{2} = (u_{2} - u_{1})/√5', 805, 228, { size: 13.5, color: K.U });
        fade(ctx, p.fit, () => {
          row(246, 'v', ['1', '2', '3', '4'], K.v);
          row(282, 'u', ['3/2', '3/2', '11/5', '22/5'], K.U, K.U);
          row(318, 'v - u', ['-1/2', '1/2', '4/5', '-2/5'], K.bad, K.bad);
          tx(ctx, '‖v - u‖ = √(13/10) ≈ 1.14,  v - u ⊥ U', 805, 366, { size: 13.5, color: K.bad });
          // the plane through 0, u, v drawn to scale
          const ox = 696, oy = 450, k = 36, ux = ox + 5.357 * k, vy = oy - 1.140 * k;
          seg(ctx, ox, oy, ux, oy, K.U, { width: 3 });
          vec(ctx, ox, oy, ux, vy, K.v, { width: 2.6 });
          seg(ctx, ux, oy, ux, vy, K.bad, { width: 2.6, dash: [5, 3] });
          ra(ctx, ux, oy, ox, oy, ux, vy, K.hi, 8);
          dot(ctx, ox, oy, C.GREY_A, 3);
          tx(ctx, 'u,  ‖u‖ = √28.7', (ox + ux) / 2, oy + 13, { size: 13, color: K.U });
          tx(ctx, 'v,  ‖v‖ = √30', (ox + ux) / 2 - 10, (oy + vy) / 2 - 14, { size: 13, color: K.v });
          tx(ctx, 'v - u', ux + 6, (oy + vy) / 2, { size: 13, color: K.bad, align: 'left' });
          tx(ctx, 'plane of 0, u, v to scale', 790, 392, { size: 13, color: C.GREY_B });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, dim: 0, fit: 0 });
    const n = F.note(s, "Thus Φ(v) = φ_{v} belongs to L(V, V′); if Φ(v) = 0, then 0 = φ_{v}(v) = ‖v‖^{2}, so v = 0 and Φ is injective.");
    s.step('6C.13(a) Over F = R, second slot ⟨u, av + bw⟩ = a⟨u, v⟩ + b⟨u, w⟩ is linear (no complex conjugates appear), so Φ : v ↦ φ<sub>v</sub> is linear.', t => {
      F.say(t, n, "Thus Φ(v) = φ_{v} belongs to L(V, V′); if Φ(v) = 0, then 0 = φ_{v}(v) = ‖v‖^{2}, so v = 0 and Φ is injective.");
    });
    s.step("6C.13(b) By Theorem 3.111, dim V′ = dim V &lt; ∞; by the fundamental theorem (3.21), an injective linear map between spaces of equal finite dimension is surjective.", t => {
      t.to(L, { dim: 1 }, { dur: 1.2 });
      F.say(t, n, "Φ : V → V′ is an isomorphism: proving real Riesz representation without choosing an orthonormal basis.");
    });
    s.step('6C.14 Under Riesz 6.58 (v ↔ φ<sub>v</sub> where φ<sub>v</sub>(u) = ⟨u, v⟩), test φ<sub>e<sub>k</sub></sub> on every basis vector e<sub>j</sub>.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      F.say(t, n, 'φ_{ek}(e_{j}) = ⟨e_{j}, e_{k}⟩ = δ_{j,k} (1 if j = k, 0 if j ≠ k): the dual basis functional φ_{k} is φ_{ek}.');
    });
    s.step('6C.15 In R<sup>4</sup>, U = span(u<sub>1</sub>, u<sub>2</sub>) with u<sub>1</sub> = (1, 1, 0, 0) and u<sub>2</sub> = (1, 1, 1, 2): notice u<sub>2</sub> − u<sub>1</sub> = (0, 0, 1, 2) is orthogonal to u<sub>1</sub>.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 1 });
      F.say(t, n, 'So e_{1} = (1, 1, 0, 0)/√(2) and e_{2} = (0, 0, 1, 2)/√(5) is an orthonormal basis of U.');
    });
    s.step('6C.15 By Theorem 6.61 + 6.57(i), unique closest u ∈ U to v = (1, 2, 3, 4) is P<sub>U</sub> v = ⟨v, e<sub>1</sub>⟩e<sub>1</sub> + ⟨v, e<sub>2</sub>⟩e<sub>2</sub>.', t => {
      t.to(L, { fit: 1 }, { dur: 1.3 });
      F.say(t, n, 'u = (3/2)(1, 1, 0, 0) + (11/5)(0, 0, 1, 2) = (3/2, 3/2, 11/5, 22/5) (min distance ‖v − u‖ = √(13/10)).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 6C.16-6C.17
  (function () {
    if (!document.getElementById('s-6c16-6c17-inf-dim-trap-and-cubic-fit')) return;
    const s = new Scene('#s-6c16-6c17-inf-dim-trap-and-cubic-fit');
    F.title(s, 'Exercises 6C.16-6C.17: U^{⊥} = {0} inside C[-1, 1], and the best cubic with p(0) = p′(0) = 0');
    // 6C.16 sample g(x) = 1/2 + x, f = x^2 g in U, integrand f g = x^2 g^2 (integral 17/30)
    const P1 = plane({ x: 44, y: 80, w: 416, h: 200, xr: [-1.1, 1.1], yr: [-0.6, 2.35], equal: false, ticks: { x: [-1, 1], y: [1, 2] } });
    const g = x => 0.5 + x, fU = x => x * x * g(x), h = x => x * x * g(x) * g(x);
    // 6C.17: target 2 + 3x, p = 24x^2 - (203/10)x^3 on [0, 1]
    const P2 = plane({ x: 524, y: 84, w: 250, h: 214, xr: [-0.06, 1.08], yr: [-0.4, 5.4], equal: false, ticks: { x: [1], y: [1, 2, 3, 4, 5] } });
    const tgt = x => 2 + 3 * x, pp = x => 24 * x * x - 20.3 * x * x * x;
    const L = F.layer(s, (ctx, p) => {
      // ---- 6C.16
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 452, 422, { color: K.bad });
        tx(ctx, '6C.16  U = {f ∈ C[-1, 1] : f(0) = 0},  ⟨f, g⟩ = ∫_{-1}^{1} fg', 250, 66, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        P1.draw(ctx);
        area(ctx, P1, h, ZERO, -1, 1, K.s, 0.28);
        curve(ctx, P1, h, -1, 1, K.s, { width: 1.6 });
        curve(ctx, P1, g, -1, 1, K.v, { width: 2.8 });
        curve(ctx, P1, fU, -1, 1, K.U, { width: 2.8 });
        dot(ctx, P1.X(0), P1.Y(0), K.U, 5);
        tx(ctx, 'g = 1/2 + x', P1.X(-0.75), P1.Y(0.42), { size: 14, color: K.v });
        tx(ctx, 'f = x^{2}g ∈ U', P1.X(0.55), P1.Y(-0.3), { size: 14, color: K.U });
        tx(ctx, 'fg = x^{2}g^{2} ≥ 0', P1.X(0.5), P1.Y(1.95), { size: 14, color: K.s });
        tx(ctx, 'f(0) = 0', P1.X(0) + 8, P1.Y(0) + 13, { size: 13, color: K.U, align: 'left' });
        fade(ctx, p.b, () => {
          clipP(ctx, P1, () => seg(ctx, P1.x, P1.Y(1), P1.x + P1.w, P1.Y(1), K.bad, { width: 2.4, dash: [7, 4] }));
          dot(ctx, P1.X(0), P1.Y(1), K.bad, 5.5);
          tx(ctx, '1(0) = 1 ≠ 0', P1.X(0) - 8, P1.Y(1) - 13, { size: 13.5, color: K.bad, align: 'right' });
        });
        fade(ctx, 1 - p.b, () => {
          tx(ctx, '⟨f, g⟩ = ∫_{-1}^{1} x^{2}g(x)^{2} dx = 17/30 ≠ 0 for this g, so g ∉ U^{⊥}', 250, 298, { size: 13.5, color: K.s });
          tx(ctx, 'g ∈ U^{⊥} forces x^{2}g^{2} = 0 on [-1, 1]:  g = 0,  U^{⊥} = {0}', 250, 320, { size: 13.5, color: K.hi });
        });
        fade(ctx, p.b, () => {
          tx(ctx, 'U ⊕ U^{⊥} = U + {0} = U ≠ C[-1, 1]:  6.49 fails', 250, 298, { size: 13.5, color: K.bad });
          fade(ctx, p.bb, () => tx(ctx, '(U^{⊥})^{⊥} = {0}^{⊥} = C[-1, 1] ≠ U:  6.52 fails', 250, 320, { size: 13.5, color: K.bad }));
        });
        // sets
        blob(ctx, 250, 404, 205, 58, K.v, { fillAlpha: 0.08 + 0.3 * p.bb, width: 2 + p.bb });
        blob(ctx, 206, 404, 142, 42, K.U, { fillAlpha: 0.14 });
        fade(ctx, p.b * (1 - 0.6 * p.bb), () => blob(ctx, 206, 404, 142, 42, K.hi, { fillAlpha: 0, width: 2.6 }));
        tx(ctx, 'C[-1, 1]', 404, 390, { size: 14, color: K.v });
        tx(ctx, 'U', 96, 404, { size: 16, color: K.U });
        dot(ctx, 206, 404, K.bad, 5);
        tx(ctx, 'U^{⊥} = {0}', 206, 422, { size: 13.5, color: K.bad });
        fade(ctx, p.b, () => {
          dot(ctx, 404, 410, K.bad, 5);
          tx(ctx, '1 ∉ U', 404, 430, { size: 13.5, color: K.bad });
        });
        fade(ctx, p.bb, () => tx(ctx, '{0}^{⊥} = everything', 250, 452, { size: 13, color: K.hi }));
      });
      // ---- 6C.17
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 488, 50, 448, 422, { title: '6C.17  minimize ∫_{0}^{1} |2 + 3x - p(x)|^{2} dx', color: K.U });
        P2.draw(ctx);
        tx(ctx, 'x', P2.x + P2.w + 2, P2.Y(0) - 12, { size: 13.5, color: C.GREY_B, align: 'right' });
        fade(ctx, p.sol, () => {
          area(ctx, P2, tgt, pp, 0, 1, K.bad, 0.22);
          curve(ctx, P2, pp, 0, 1, K.U, { width: 3.4, u: p.sol });
        });
        curve(ctx, P2, x => x * x, 0, 1, K.U, { width: 1.6 + 0.8 * p.u3, dash: [6, 4] });
        curve(ctx, P2, x => x * x * x, 0, 1, K.U, { width: 1.6 + 0.8 * p.u3, dash: [2, 3] });
        curve(ctx, P2, tgt, 0, 1, K.v, { width: 2.8 });
        dot(ctx, P2.X(0), P2.Y(0), K.U, 4);
        const lx = 790;
        legend(ctx, lx, 108, K.v, '2 + 3x');
        legend(ctx, lx, 132, K.U, 'x^{2}', { dash: [6, 4], width: 2 });
        legend(ctx, lx, 156, K.U, 'x^{3}', { dash: [2, 3], width: 2 });
        fade(ctx, p.sol, () => {
          legend(ctx, lx, 180, K.U, 'p = P_{U}(2 + 3x)', { width: 3.4 });
          legend(ctx, lx, 204, K.bad, 'residual', { width: 8 });
          tx(ctx, 'p(1) = 3.7', lx + 2, 236, { size: 13, color: K.U, align: 'left' });
          tx(ctx, 'max p ≈ 4.97 at 0.79', lx + 2, 256, { size: 13, color: K.U, align: 'left' });
        });
        fade(ctx, 0.35 + 0.65 * p.u3, () => {
          tx(ctx, 'p(0) = p′(0) = 0  ⇔  p = ax^{2} + bx^{3}:  U = span(x^{2}, x^{3})', 712, 330, { size: 13.5, color: K.U });
          tx(ctx, '⟨x^{j}, x^{k}⟩ = ∫_{0}^{1} x^{j+k} dx = 1/(j + k + 1)', 712, 352, { size: 13.5, color: K.s });
        });
        fade(ctx, 0.3 + 0.7 * p.gram, () => {
          tx(ctx, 'Gram matrix', 562, 372, { size: 13, color: K.s });
          matrix(ctx, 516, 384, [['1/5', '1/6'], ['1/6', '1/7']], { cw: 46, ch: 30, size: 15, color: () => K.s });
          matrix(ctx, 620, 384, [['a'], ['b']], { cw: 30, ch: 30, size: 15, color: () => K.U });
          tx(ctx, '=', 666, 414, { size: 17 });
          matrix(ctx, 684, 384, [['17/12'], ['11/10']], { cw: 58, ch: 30, size: 15, color: () => K.v });
          tx(ctx, '⟨2 + 3x, x^{k}⟩', 713, 372, { size: 13, color: K.v });
        });
        fade(ctx, p.sol, () => {
          const cx = 846;
          tx(ctx, 'det = 1/35 - 1/36', cx, 384, { size: 13.5, color: K.s });
          tx(ctx, '= 1/1260', cx, 404, { size: 13.5, color: K.s });
          tx(ctx, 'a = 24,  b = -203/10', cx, 430, { size: 14, color: K.U, bold: true });
          tx(ctx, 'p(x) = 24x^{2} - (203/10)x^{3},   ‖2 + 3x - p‖^{2} = 133/100', 712, 458, { size: 13.5, color: K.U });
        });
      });
    }, { eL: 1, eR: 0, b: 0, bb: 0, u3: 0, gram: 0, sol: 0 });
    const n = F.note(s, 'Thus 0 = ⟨f, g⟩ = ∫_{−1}^{1} x^{2} (g(x))^{2} dx ⇒ x^{2} g(x)^{2} = 0 everywhere on [−1, 1], hence g = 0.');
    s.step('6C.16(a) Let g ∈ U<sup>⊥</sup> in C[−1, 1]: define f(x) = x<sup>2</sup> g(x); since f is continuous and f(0) = 0, f lies in U.', t => {
      F.say(t, n, 'Thus 0 = ⟨f, g⟩ = ∫_{−1}^{1} x^{2} (g(x))^{2} dx ⇒ x^{2} g(x)^{2} = 0 everywhere on [−1, 1], hence g = 0.');
    });
    s.step('6C.16(b) Because constant function 1 has 1(0) = 1 ≠ 0, U ≠ C[−1, 1]; yet U + U<sup>⊥</sup> = U + {0} = U, so 6.49 fails.', t => {
      t.to(L, { b: 1 }, { dur: 1 });
      t.then(0.2);
      t.to(L, { bb: 1 }, { dur: 1 });
      F.say(t, n, 'And (U^{⊥})^{⊥} = {0}^{⊥} = C[−1, 1] ≠ U (6.52 & 6.54 fail without finite-dimensionality).');
    });
    s.step("6C.17 Recognize U = {p ∈ P<sub>3</sub>(R) : p(0) = 0 and p′(0) = 0} = span(x<sup>2</sup>, x<sup>3</sup>) as a 2D subspace, with ⟨p, q⟩ = ∫<sub>0</sub><sup>1</sup> pq.", t => {
      t.to(L, { eL: 0, eR: 1, u3: 1 }, { dur: 1 });
      F.say(t, n, 'By Theorem 6.61, unique minimizer p ∈ U of ‖(2 + 3x) − p‖^{2} is p = P_{U}(2 + 3x) = a x^{2} + b x^{3}.');
    });
    s.step('6C.17 Impose ⟨2 + 3x − a x<sup>2</sup> − b x<sup>3</sup>, x<sup>2</sup>⟩ = 0 and ⟨2 + 3x − a x<sup>2</sup> − b x<sup>3</sup>, x<sup>3</sup>⟩ = 0:', t => {
      t.to(L, { gram: 1 }, { dur: 1 });
      F.say(t, n, '(1/5)a + (1/6)b = 2/3 + 3/4 = 17/12,  and  (1/6)a + (1/7)b = 2/4 + 3/5 = 11/10.');
    });
    s.step('6C.17 Invert 2x2 Gram matrix (det = 1/35 − 1/36 = 1/1260): a = 1260(17/84 − 11/60) = 255 − 231 = 24.', t => {
      t.to(L, { sol: 1 }, { dur: 1.5 });
      F.say(t, n, 'And b = 1260(−17/72 + 11/50) = −595/2 + 2772/10 = −203/10 → p(x) = 24 x^{2} − (203/10) x^{3}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 6C.18
  (function () {
    if (!document.getElementById('s-6c18-exact-symbolic-sine-projection')) return;
    const s = new Scene('#s-6c18-exact-symbolic-sine-projection');
    F.title(s, 'Exercise 6C.18: projecting sin x onto P_{5}(R) with ⟨f, g⟩ = ∫_{-π}^{π} fg, exactly in Q(π)');
    const PI = Math.PI;
    const PS = plane({ x: 44, y: 80, w: 540, h: 248, xr: [-3.4, 3.4], yr: [-1.4, 1.4], equal: false });
    const PP = plane({ x: 44, y: 348, w: 540, h: 92, xr: [-3.4, 3.4], yr: [-0.35, 0.35], equal: false, grid: false });
    const PE = plane({ x: 44, y: 348, w: 540, h: 92, xr: [-3.4, 3.4], yr: [-0.02, 0.02], equal: false, grid: false });
    const PX = plane({ x: 640, y: 104, w: 272, h: 120, xr: [-3.4, 3.4], yr: [-0.3, 2.0], equal: false, grid: false });
    const t_ = x => x / PI;
    const e = [
      t => Math.sqrt(1 / (2 * PI)),
      t => Math.sqrt(3 / (2 * PI)) * t,
      t => Math.sqrt(5 / (2 * PI)) * (3 * t * t - 1) / 2,
      t => Math.sqrt(7 / (2 * PI)) * (5 * t ** 3 - 3 * t) / 2,
      t => Math.sqrt(9 / (2 * PI)) * (35 * t ** 4 - 30 * t * t + 3) / 8,
      t => Math.sqrt(11 / (2 * PI)) * (63 * t ** 5 - 70 * t ** 3 + 15 * t) / 8];
    const k2 = x => 3 / PI ** 2 * x;
    const k4 = x => 7 / (2 * PI ** 6) * (PI ** 2 - 15) * (5 * x ** 3 - 3 * PI ** 2 * x);
    const k6 = x => 11 / (8 * PI ** 10) * (PI ** 4 - 105 * PI ** 2 + 945) * (63 * x ** 5 - 70 * PI ** 2 * x ** 3 + 15 * PI ** 4 * x);
    const c1 = 105 * (PI ** 4 - 153 * PI ** 2 + 1485) / (8 * PI ** 6);
    const c3 = -315 * (PI ** 4 - 125 * PI ** 2 + 1155) / (4 * PI ** 8);
    const c5 = 693 * (PI ** 4 - 105 * PI ** 2 + 945) / (8 * PI ** 10);
    const pfit = x => c1 * x + c3 * x ** 3 + c5 * x ** 5;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the graphs
      panel(ctx, 24, 50, 580, 422, { color: K.v });
      tx(ctx, 'sin x on [-π, π] and the odd orthonormal polynomials', 314, 66, { size: 14.5, font: 'sans', color: K.v, bold: true });
      PS.draw(ctx);
      [-PI, -PI / 2, PI / 2, PI].forEach(v => seg(ctx, PS.X(v), PS.Y(0) - 4, PS.X(v), PS.Y(0) + 4, C.GREY_C, { width: 1.2 }));
      [[-PI, '-π'], [-PI / 2, '-π/2'], [PI / 2, 'π/2'], [PI, 'π']].forEach(([v, l]) =>
        tx(ctx, l, PS.X(v), PS.Y(0) + 14, { size: 13, font: 'sans', color: C.GREY_C }));
      tx(ctx, '1', PS.X(0) - 6, PS.Y(1), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
      tx(ctx, '-1', PS.X(0) - 6, PS.Y(-1), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
      const bas = 1 - p.cm;
      fade(ctx, bas * (0.5 + 0.5 * (1 - p.mo * 0.4)), () => {
        curve(ctx, PS, x => e[1](t_(x)), -PI, PI, K.U, { width: 2 });
        curve(ctx, PS, x => e[3](t_(x)), -PI, PI, K.U, { width: 2, dash: [7, 4] });
        curve(ctx, PS, x => e[5](t_(x)), -PI, PI, K.U, { width: 2, dash: [2, 3] });
      });
      fade(ctx, p.cm * (1 - 0.5 * p.sum), () => {
        curve(ctx, PS, k2, -PI, PI, K.p, { width: 2 });
        curve(ctx, PS, k4, -PI, PI, K.p, { width: 2, dash: [7, 4] });
        curve(ctx, PS, k6, -PI, PI, K.p, { width: 2, dash: [2, 3] });
      });
      curve(ctx, PS, Math.sin, -PI, PI, K.v, { width: 3.4 });
      fade(ctx, p.sum, () => curve(ctx, PS, pfit, -PI, PI, K.p, { width: 2.4, dash: [10, 5], u: p.sum }));
      // legends (top left, above the curves there)
      const lx = 56;
      legend(ctx, lx, 96, K.v, 'sin x', { width: 3.4 });
      fade(ctx, bas, () => {
        legend(ctx, lx, 118, K.U, 'e_{2}', { width: 2 });
        legend(ctx, lx + 82, 118, K.U, 'e_{4}', { width: 2, dash: [7, 4] });
        legend(ctx, lx + 164, 118, K.U, 'e_{6}', { width: 2, dash: [2, 3] });
      });
      fade(ctx, p.cm * (1 - p.sum), () => {
        legend(ctx, lx, 118, K.p, '⟨sin, e_{2}⟩e_{2}', { width: 2 });
        legend(ctx, lx + 140, 118, K.p, '⟨sin, e_{4}⟩e_{4}', { width: 2, dash: [7, 4] });
        legend(ctx, lx, 140, K.p, '⟨sin, e_{6}⟩e_{6}', { width: 2, dash: [2, 3] });
      });
      fade(ctx, p.sum, () => legend(ctx, lx, 118, K.p, 'p = c_{1}x + c_{3}x^{3} + c_{5}x^{5}  (on top of sin x)', { width: 2.4, dash: [10, 5] }));
      // bottom strip: an even e_k times sin integrates to 0, then the error of p
      fade(ctx, 1 - p.err, () => {
        area(ctx, PP, x => Math.max(0, Math.sin(x) * e[2](t_(x))), ZERO, -PI, PI, K.s, 0.4);
        area(ctx, PP, x => Math.min(0, Math.sin(x) * e[2](t_(x))), ZERO, -PI, PI, K.bad, 0.4);
        seg(ctx, PP.x, PP.Y(0), PP.x + PP.w, PP.Y(0), C.GREY_C, { width: 1.2 });
        curve(ctx, PP, x => Math.sin(x) * e[2](t_(x)), -PI, PI, K.U, { width: 1.8 });
        tx(ctx, 'sin x · e_{3}(x) is odd: the areas cancel, ⟨sin, e_{3}⟩ = 0 (same for e_{1}, e_{5})', 314, 456, { size: 13, color: C.GREY_B });
      });
      fade(ctx, p.err, () => {
        seg(ctx, PE.x, PE.Y(0), PE.x + PE.w, PE.Y(0), C.GREY_C, { width: 1.2 });
        seg(ctx, PE.x, PE.Y(0.016), PE.x + PE.w, PE.Y(0.016), C.GREY_D, { width: 1, dash: [3, 4] });
        seg(ctx, PE.x, PE.Y(-0.016), PE.x + PE.w, PE.Y(-0.016), C.GREY_D, { width: 1, dash: [3, 4] });
        curve(ctx, PE, x => Math.sin(x) - pfit(x), -PI, PI, K.bad, { width: 2.2 });
        tx(ctx, '±0.016', PE.x + 4, PE.Y(0.016) - 9, { size: 13, font: 'sans', color: C.GREY_B, align: 'left' });
        tx(ctx, 'sin x - p(x), magnified: never more than 0.016', 314, 456, { size: 13, color: K.bad });
      });
      // ---- right: the algebra, one block per step
      panel(ctx, 616, 50, 320, 422, { color: K.p });
      const cx = 776;
      fade(ctx, p.r1, () => {
        tx(ctx, 'odd orthonormal basis, t = x/π', cx, 70, { size: 14.5, font: 'sans', color: K.U, bold: true });
        tx(ctx, 'e_{2} = √(3/(2π)) t', cx, 110, { size: 14, color: K.U });
        tx(ctx, 'e_{4} = √(7/(2π)) (5t^{3} - 3t)/2', cx, 140, { size: 14, color: K.U });
        tx(ctx, 'e_{6} = √(11/(2π))', cx, 170, { size: 14, color: K.U });
        tx(ctx, '× (63t^{5} - 70t^{3} + 15t)/8', cx, 192, { size: 14, color: K.U });
        tx(ctx, 'Legendre on [-1, 1], rescaled:', cx, 236, { size: 13.5, color: C.GREY_B });
        tx(ctx, '∫_{-π}^{π} e_{j}e_{k} dx = δ_{j,k}', cx, 258, { size: 14, color: K.s });
        tx(ctx, 'e_{1}, e_{3}, e_{5} are even, sin is odd:', cx, 302, { size: 13.5, color: C.GREY_B });
        tx(ctx, '⟨sin, e_{1}⟩ = ⟨sin, e_{3}⟩ = ⟨sin, e_{5}⟩ = 0', cx, 324, { size: 13.5, color: K.s });
        tx(ctx, 'so P_{U} sin = Σ_{k = 2, 4, 6} ⟨sin, e_{k}⟩e_{k}', cx, 366, { size: 14, color: K.p });
      });
      fade(ctx, p.r2, () => {
        tx(ctx, 'odd moments I_{k} = ∫_{-π}^{π} x^{k} sin x dx', cx, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
        PX.draw(ctx);
        area(ctx, PX, x => x * Math.sin(x), ZERO, -PI, PI, K.s, 0.3);
        curve(ctx, PX, x => x * Math.sin(x), -PI, PI, K.s, { width: 2.2 });
        tx(ctx, 'x sin x', PX.X(2.0) + 20, PX.Y(1.82) - 2, { size: 13, color: K.s, align: 'left' });
        tx(ctx, 'area 2π', PX.X(0), PX.Y(0.45), { size: 13.5, color: C.WHITE });
        tx(ctx, '-π', PX.X(-PI), PX.Y(0) + 13, { size: 13, font: 'sans', color: C.GREY_C });
        tx(ctx, 'π', PX.X(PI), PX.Y(0) + 13, { size: 13, font: 'sans', color: C.GREY_C });
        tx(ctx, 'I_{1} = 2π ≈ 6.283', cx, 268, { size: 14, color: K.s });
        tx(ctx, 'I_{3} = 2π^{3} - 6I_{1} = 2π^{3} - 12π ≈ 24.313', cx, 298, { size: 13.5, color: K.s });
        tx(ctx, 'I_{5} = 2π^{5} - 20I_{3}', cx, 328, { size: 13.5, color: K.s });
        tx(ctx, '= 2π^{5} - 40π^{3} + 240π ≈ 125.771', cx, 350, { size: 13.5, color: K.s });
        tx(ctx, 'each by parts twice:  [-x^{k} cos x] = 2π^{k}', cx, 392, { size: 13, color: C.GREY_B });
      });
      fade(ctx, p.r3, () => {
        tx(ctx, 'the three projections', cx, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        const bx = 830, sc = 50;
        [['⟨sin, e_{2}⟩ = 1.382', 1.382], ['⟨sin, e_{4}⟩ = -1.097', -1.097], ['⟨sin, e_{6}⟩ = 0.166', 0.166]].forEach(([lab, v], i) => {
          const y = 104 + i * 30;
          tx(ctx, lab, 630, y, { size: 13.5, color: K.s, align: 'left' });
          ctx.save(); ctx.globalAlpha *= 0.8; ctx.fillStyle = v < 0 ? K.bad : K.s;
          ctx.fillRect(v < 0 ? bx + v * sc : bx, y - 7, Math.abs(v) * sc, 14); ctx.restore();
        });
        seg(ctx, bx, 90, bx, 176, C.GREY_C, { width: 1.2 });
        tx(ctx, '⟨sin, e_{2}⟩e_{2} = (3/π^{2})x', cx, 214, { size: 14, color: K.p });
        tx(ctx, '⟨sin, e_{4}⟩e_{4} = (7/(2π^{6}))(π^{2} - 15)', cx, 254, { size: 13.5, color: K.p });
        tx(ctx, '× (5x^{3} - 3π^{2}x)', cx, 276, { size: 13.5, color: K.p });
        tx(ctx, '⟨sin, e_{6}⟩e_{6} = (11/(8π^{10}))', cx, 316, { size: 13.5, color: K.p });
        tx(ctx, '× (π^{4} - 105π^{2} + 945)', cx, 338, { size: 13.5, color: K.p });
        tx(ctx, '× (63x^{5} - 70π^{2}x^{3} + 15π^{4}x)', cx, 360, { size: 13.5, color: K.p });
        tx(ctx, 'at x = π: 0.955, -1.158, 0.219', cx, 400, { size: 13, color: C.GREY_B });
      });
      fade(ctx, p.r4, () => {
        tx(ctx, 'collect powers of x', cx, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        tx(ctx, 'p(x) = c_{1}x + c_{3}x^{3} + c_{5}x^{5}', cx, 108, { size: 14.5, color: K.p });
        tx(ctx, 'c_{1} = 105(π^{4} - 153π^{2} + 1485)/(8π^{6})', cx, 156, { size: 13.5, color: K.s });
        tx(ctx, 'c_{3} = -315(π^{4} - 125π^{2} + 1155)/(4π^{8})', cx, 192, { size: 13.5, color: K.s });
        tx(ctx, 'c_{5} = 693(π^{4} - 105π^{2} + 945)/(8π^{10})', cx, 228, { size: 13.5, color: K.s });
        tx(ctx, 'c_{5} comes only from e_{6}; c_{3} from e_{4}, e_{6};', cx, 280, { size: 13, color: C.GREY_B });
        tx(ctx, 'c_{1} from all three', cx, 300, { size: 13, color: C.GREY_B });
        tx(ctx, 'the dashed p lies on top of sin x', cx, 344, { size: 13.5, color: K.p });
      });
      fade(ctx, p.r5, () => {
        tx(ctx, 'check against equation 6.65', cx, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
        tx(ctx, 'exact value', 742, 106, { size: 13, color: C.GREY_B });
        tx(ctx, '6.65', 878, 106, { size: 13, color: C.GREY_B });
        [['c_{1}', '0.98786214', '0.987862'], ['c_{3}', '-0.15527141', '-0.155271'], ['c_{5}', '0.00564312', '0.00564312']].forEach(([a, b, c], i) => {
          const y = 136 + i * 30;
          tx(ctx, a, 652, y, { size: 14.5, color: K.p });
          tx(ctx, b, 742, y, { size: 14, color: K.s });
          tx(ctx, c, 878, y, { size: 14, color: K.s });
        });
        seg(ctx, 630, 120, 924, 120, C.GREY_D, { width: 1 });
        tx(ctx, 'every printed digit agrees', cx, 244, { size: 14, color: K.hi, bold: true });
        tx(ctx, '‖sin - p‖^{2} ≈ 1.16 × 10^{-4}  vs  ‖sin‖^{2} = π', cx, 290, { size: 13.5, color: K.bad });
        tx(ctx, 'max |sin x - p(x)| ≈ 0.016, at x = ±π', cx, 320, { size: 13.5, color: K.bad });
      });
    }, { r1: 1, r2: 0, r3: 0, r4: 0, r5: 0, mo: 0, cm: 0, sum: 0, err: 0 });
    const n = F.note(s, 'Odd ONB elements: e_{2} = √(3/(2π)) t, e_{4} = √(7/(2π))(5t^{3} − 3t)/2, e_{6} = √(11/(2π))(63t^{5} − 70t^{3} + 15t)/8.');
    s.step('6C.18 Rescale [−1, 1] Legendre polynomials via t = x / π: even basis elements e<sub>1</sub>, e<sub>3</sub>, e<sub>5</sub> are orthogonal to the odd function sin x.', t => {
      F.say(t, n, 'Odd ONB elements: e_{2} = √(3/(2π)) t, e_{4} = √(7/(2π))(5t^{3} − 3t)/2, e_{6} = √(11/(2π))(63t^{5} − 70t^{3} + 15t)/8.');
    });
    s.step('6C.18 Compute odd sine moments by integration by parts: I<sub>1</sub> = ∫<sub>−π</sub><sup>π</sup> x sin x dx = 2 π.', t => {
      t.to(L, { r1: 0, r2: 1, mo: 1 }, { dur: 1 });
      F.say(t, n, 'I_{3} = 2 π^{3} − 6 I_{1} = 2 π^{3} − 12 π;  I_{5} = 2 π^{5} − 20 I_{3} = 2 π^{5} − 40 π^{3} + 240 π.');
    });
    s.step('6C.18 Inner products: ⟨sin, e<sub>2</sub>⟩e<sub>2</sub> = (3/π<sup>2</sup>)x; ⟨sin, e<sub>4</sub>⟩e<sub>4</sub> = (7/(2 π<sup>6</sup>))(π<sup>2</sup> − 15)(5x<sup>3</sup> − 3 π<sup>2</sup> x).', t => {
      t.to(L, { r2: 0, r3: 1, cm: 1 }, { dur: 1.2 });
      F.say(t, n, 'And ⟨sin, e_{6}⟩e_{6} = (11/(8 π^{10}))(π^{4} − 105 π^{2} + 945)(63x^{5} − 70 π^{2} x^{3} + 15 π^{4} x).');
    });
    s.step('6C.18 Collect powers of x to obtain p(x) = c<sub>1</sub> x + c<sub>3</sub> x<sup>3</sup> + c<sub>5</sub> x<sup>5</sup> in exact Q(π):', t => {
      t.to(L, { r3: 0, r4: 1 }, { dur: 0.8 });
      t.to(L, { sum: 1 }, { dur: 1.6 });
      F.say(t, n, 'c_{1} = 105(π^{4} − 153 π^{2} + 1485) / (8 π^{6}),  c_{3} = −315(π^{4} − 125 π^{2} + 1155) / (4 π^{8}), and c_{5} likewise.');
    });
    s.step('6C.18 Numerical check against Axler eq. 6.65: c<sub>1</sub> = 0.98786214, c<sub>3</sub> = −0.15527141, c<sub>5</sub> = 0.00564312.', t => {
      t.to(L, { r4: 0, r5: 1, err: 1 }, { dur: 1.2 });
      F.say(t, n, 'Reproduces every printed digit of 0.987862x − 0.155271x^{3} + 0.00564312x^{5}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 6C.19-6C.21
  (function () {
    if (!document.getElementById('s-6c19-6c21-pinv-subspaces-and-f3-f2')) return;
    const s = new Scene('#s-6c19-6c21-pinv-subspaces-and-f3-f2');
    F.title(s, 'Exercises 6C.19-6C.21: P^{†} = P, null T^{†} and range T^{†}, and T^{†} for T(a, b, c) = (a + b + c, 2b + 3c)');
    // 6C.19: U = span((2, 1)) in R^2, v = (1, 2), P_U v = (8/5, 4/5)
    const PP = plane({ x: 36, y: 78, w: 276, h: 156, xr: [-1.7, 2.7], yr: [-0.5, 2.3] });
    // 6C.20 sample: T(x, y) = (x + y, 2x + 2y) on R^2; T^dagger = (1/10)[[1, 2], [1, 2]]
    const PV = plane({ x: 352, y: 80, w: 156, h: 156, xr: [-2.2, 2.2], yr: [-2.2, 2.2] });
    const PW = plane({ x: 768, y: 80, w: 156, h: 156, xr: [-2.2, 2.2], yr: [-2.2, 2.2] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 6C.19
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 300, 240, { title: '6C.19  P = P_{U}:  P^{†} = P', color: K.U });
        PP.draw(ctx);
        const A = (x, y) => [PP.X(x), PP.Y(y)];
        line(ctx, PP, 0, 0, 2, 1, K.U, { width: 3 });
        line(ctx, PP, 0, 0, -1, 2, K.bad, { width: 2.2, dash: [6, 4] });
        tx(ctx, 'U = range P', A(2.3, 1.85)[0], A(2.3, 1.85)[1], { size: 13.5, color: K.U });
        tx(ctx, 'null P = U^{⊥}', A(-0.35, 0.45)[0], A(-0.35, 0.45)[1], { size: 13.5, color: K.bad, align: 'right' });
        seg(ctx, ...A(1, 2), ...A(1.6, 0.8), C.GREY_B, { width: 1.4, dash: [4, 4] });
        ra(ctx, ...A(1.6, 0.8), ...A(0, 0), ...A(1, 2), K.hi, 8);
        vec(ctx, ...A(0, 0), ...A(1, 2), K.v, { width: 2.8 });
        vec(ctx, ...A(0, 0), ...A(1.6, 0.8), K.U, { width: 3.2 });
        tx(ctx, 'v', A(1, 2)[0] + 6, A(1, 2)[1] - 4, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'Pv', A(1.6, 0.8)[0] + 2, A(1.6, 0.8)[1] + 16, { size: 14.5, color: K.U, align: 'left' });
        tx(ctx, '(null P)^{⊥} = (U^{⊥})^{⊥} = U,  P|_{U} = I_{U}', 174, 252, { size: 13.5, color: K.U });
        tx(ctx, 'P^{†} = (I_{U})^{-1}P_{range P} = P_{U} = P', 174, 274, { size: 14, color: K.s, bold: true });
      });
      // ---- 6C.20
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 336, 50, 600, 240, { title: '6C.20  example T(x, y) = (x + y, 2x + 2y),  T^{†} = L ∘ P_{range T}', color: K.T });
        PV.draw(ctx); PW.draw(ctx);
        const V = (x, y) => [PV.X(x), PV.Y(y)], W = (x, y) => [PW.X(x), PW.Y(y)];
        tx(ctx, 'V', PV.x + 6, PV.Y(-0.5), { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'W', PW.x + 4, PW.y + 10, { size: 15, color: K.w, align: 'left' });
        line(ctx, PV, 0, 0, 1, -1, K.bad, { width: 2.2, dash: [6, 4] });
        line(ctx, PV, 0, 0, 1, 1, K.U, { width: 2.6 + 2.4 * p.rng });
        line(ctx, PW, 0, 0, 1, 2, K.w, { width: 2.6 });
        line(ctx, PW, 0, 0, 2, -1, K.bad, { width: 2.2 + 1.6 * p.nul, dash: [6, 4] });
        tx(ctx, 'null T', V(-1.2, 1.9)[0], V(-1.2, 1.9)[1], { size: 13, color: K.bad, align: 'left' });
        tx(ctx, '(null T)^{⊥}', V(-0.95, -1.75)[0], V(-0.95, -1.75)[1], { size: 13, color: K.U, align: 'left' });
        tx(ctx, 'range T', W(1.05, 2.1)[0] - 6, W(1.05, 2.1)[1] + 4, { size: 13, color: K.w, align: 'right' });
        tx(ctx, '(range T)^{⊥}', W(-1.25, -0.5)[0], W(-1.25, -0.5)[1], { size: 13, color: K.bad });
        // T maps (null T)^perp onto range T; T^dagger sends (1, 2) to (1/2, 1/2)
        vec(ctx, ...W(0, 0), ...W(1, 2), K.w, { width: 2.8 });
        vec(ctx, ...V(0, 0), ...V(0.5, 0.5), K.v, { width: 3.2 });
        tx(ctx, '(1, 2)', W(1, 2)[0] + 6, W(1, 2)[1] + 8, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, '(1/2, 1/2)', V(0.5, 0.5)[0] + 6, V(0.5, 0.5)[1] + 10, { size: 13.5, color: K.v, align: 'left' });
        bow(ctx, 522, 118, 754, 118, K.T, { bend: -18 });
        tx(ctx, 'T', 638, 92, { size: 15, color: K.T });
        bow(ctx, 754, 176, 522, 176, K.T, { bend: -18 });
        tx(ctx, 'T^{†}', 638, 206, { size: 15, color: K.T });
        tx(ctx, 'L = inverse of T on (null T)^{⊥}', 638, 148, { size: 13, color: C.GREY_A });
        fade(ctx, p.nul, () => {
          vec(ctx, ...W(0, 0), ...W(2, -1), K.bad, { width: 3 });
          tx(ctx, 'w = (2, -1)', W(2, -1)[0] - 4, W(2, -1)[1] + 14, { size: 13.5, color: K.bad, align: 'right' });
          dot(ctx, ...V(0, 0), K.bad, 6);
          tx(ctx, 'null T^{†} = (range T)^{⊥}:  P_{range T}w = 0,  so T^{†}w = 0', 636, 256, { size: 13.5, color: K.bad });
        });
        fade(ctx, p.rng, () => tx(ctx, 'range T^{†} = L(range T) = (null T)^{⊥}, the line y = x', 636, 278, { size: 13.5, color: K.U }));
      });
      // ---- 6C.21
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 24, 300, 912, 172, { title: '6C.21  T(a, b, c) = (a + b + c, 2b + 3c),  F^{3} onto F^{2}', color: K.T });
        tx(ctx, 'M(T)', 96, 344, { size: 14.5, color: K.T });
        matrix(ctx, 42, 360, [['1', '1', '1'], ['0', '2', '3']], { cw: 36, ch: 30, size: 15.5, color: () => K.T });
        tx(ctx, 'range T = F^{2}', 96, 444, { size: 13.5, color: K.w });
        tx(ctx, 'null T', 214, 344, { size: 14.5, color: K.bad });
        matrix(ctx, 196, 356, [['1'], ['-3'], ['2']], { cw: 36, ch: 26, size: 15.5, color: () => K.bad });
        tx(ctx, 'n', 254, 395, { size: 15, color: K.bad, align: 'left' });
        tx(ctx, '‖n‖^{2} = 14', 214, 452, { size: 13.5, color: K.s });
        fade(ctx, 0.3 + 0.7 * p.pinv, () => {
          tx(ctx, 'M(T^{†}) = (1/14) ×', 390, 344, { size: 14.5, color: K.T });
          matrix(ctx, 350, 356, [['13', '-5'], ['3', '1'], ['-2', '4']], { cw: 42, ch: 26, size: 15.5, color: () => K.T });
          tx(ctx, 'columns ⊥ n:', 518, 366, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, '13 - 9 - 4 = 0', 518, 390, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, '-5 - 3 + 8 = 0', 518, 414, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, 'range T^{†} = (null T)^{⊥}', 412, 452, { size: 13.5, color: K.U });
        });
        fade(ctx, p.prod, () => {
          tx(ctx, 'TT^{†}', 700, 344, { size: 14.5, color: K.w });
          matrix(ctx, 672, 370, [['1', '0'], ['0', '1']], { cw: 30, ch: 28, size: 15.5, color: (r, c) => (r === c ? K.s : C.GREY_B) });
          tx(ctx, '= P_{range T}', 700, 444, { size: 13.5, color: K.w });
          tx(ctx, 'T^{†}T = (1/14) ×', 846, 344, { size: 14.5, color: K.U });
          matrix(ctx, 790, 356, [['13', '3', '-2'], ['3', '5', '6'], ['-2', '6', '10']], { cw: 38, ch: 26, size: 15, color: () => K.U });
          tx(ctx, '= I - nn^{t}/14 = P_{(null T)⊥}', 846, 452, { size: 13.5, color: K.U });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, nul: 0, rng: 0, pinv: 0, prod: 0 });
    const n = F.note(s, 'By 6.57(b), P|_{(null P)⊥} = P|_{U} = I_{U}, so its inverse is I_{U} → P^{†} = I_{U} P_{range P} = P_{U} = P.');
    s.step('6C.19 Let P = P<sub>U</sub>: by 6.57(d)-(e) and 6.52, range P = U and (null P)<sup>⊥</sup> = (U<sup>⊥</sup>)<sup>⊥</sup> = U.', t => {
      F.say(t, n, 'By 6.57(b), P|_{(null P)⊥} = P|_{U} = I_{U}, so its inverse is I_{U} → P^{†} = I_{U} P_{range P} = P_{U} = P.');
    });
    s.step('6C.20 Write T<sup>†</sup> = L ∘ P<sub>range T</sub> where L = (T|<sub>(null T)<sup>⊥</sup></sub>)<sup>−1</sup> : range T → (null T)<sup>⊥</sup> is a bijection.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      t.to(L, { nul: 1 }, { dur: 1.2 });
      F.say(t, n, 'T^{†} w = 0 ⇔ L(P_{range T}w) = 0 ⇔ P_{range T}w = 0 ⇔ w ∈ (range T)^{⊥} (6.57e).');
    });
    s.step('6C.20 Range of T<sup>†</sup>: because range(P<sub>range T</sub>) = range T (6.57d) and L maps range T onto (null T)<sup>⊥</sup>.', t => {
      t.to(L, { rng: 1 }, { dur: 1.2 });
      F.say(t, n, 'range(T^{†}) = L(range T) = (null T)^{⊥}.');
    });
    s.step('6C.21(a) T(a,b,c) = (a+b+c, 2b+3c) is surjective onto F<sup>2</sup> (P<sub>range T</sub> = I<sub>F<sup>2</sup></sub>) with null T = span((1, −3, 2)).', t => {
      t.to(L, { eB: 0, eC: 1, pinv: 1 }, { dur: 1.1 });
      F.say(t, n, 'Solve a + b + c = x, 2b + 3c = y, a − 3b + 2c = 0 → T^{†}(x, y) = (13x − 5y, 3x + y, −2x + 4y)/14.');
    });
    s.step('6C.21(b)-(c) Check T(T<sup>†</sup>(x,y)) = ((13+3-2)x + (−5+1+4)y, (6-6)x + (2+12)y)/14 = (x, y), so T T<sup>†</sup> = I = P<sub>range T</sub>.', t => {
      t.to(L, { prod: 1 }, { dur: 1.2 });
      F.say(t, n, 'And T^{†}(T(a,b,c)) = (a,b,c) − ((a − 3b + 2c)/14)(1, −3, 2) = (I − P_{null T})(a, b, c).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 6C.22-6C.23
  (function () {
    if (!document.getElementById('s-6c22-6c23-moore-penrose-and-involution')) return;
    const s = new Scene('#s-6c22-6c23-moore-penrose-and-involution');
    F.title(s, 'Exercises 6C.22-6C.23: TT^{†}T = T, T^{†}TT^{†} = T^{†} and (T^{†})^{†} = T, on T(x, y) = (x + y, 2x + 2y)');
    // T = [[1, 1], [2, 2]], T^dagger = (1/10)[[1, 2], [1, 2]]; null T = span(1, -1), range T = span(1, 2)
    const PV = plane({ x: 24, y: 56, w: 320, h: 330, xr: [-2.2, 3.0], yr: [-2.2, 3.0] });
    const PW = plane({ x: 616, y: 56, w: 320, h: 330, xr: [-2.4, 3.6], yr: [-1.4, 4.6] });
    const L = F.layer(s, (ctx, p) => {
      PV.draw(ctx); PW.draw(ctx);
      const V = (x, y) => [PV.X(x), PV.Y(y)], W = (x, y) => [PW.X(x), PW.Y(y)];
      tx(ctx, 'V = R^{2}', PV.x + 6, PV.y + 12, { size: 15, color: K.v, align: 'left' });
      tx(ctx, 'W = R^{2}', PW.x + 6, PW.y + 12, { size: 15, color: K.w, align: 'left' });
      line(ctx, PV, 0, 0, 1, -1, K.bad, { width: 2.2, dash: [6, 4] });
      line(ctx, PV, 0, 0, 1, 1, K.U, { width: 2.6 + 1.6 * p.o5 });
      line(ctx, PW, 0, 0, 1, 2, K.w, { width: 2.6 + 2.4 * p.o3 });
      line(ctx, PW, 0, 0, 2, -1, K.bad, { width: 2 + 2 * p.o3, dash: [6, 4] });
      tx(ctx, 'null T', V(1.85, -1.85)[0] - 6, V(1.85, -1.85)[1], { size: 13.5, color: K.bad, align: 'right' });
      tx(ctx, '(null T)^{⊥}', V(2.7, 2.7)[0] - 10, V(2.7, 2.7)[1] + 4, { size: 13.5, color: K.U, align: 'right' });
      tx(ctx, 'range T', W(2.2, 4.4)[0] + 6, W(2.2, 4.4)[1] + 4, { size: 13.5, color: K.w, align: 'left' });
      tx(ctx, '(range T)^{⊥}', W(-1.5, 0.2)[0], W(-1.5, 0.2)[1], { size: 13.5, color: K.bad });
      // the maps
      fade(ctx, 1 - p.o4, () => {
        bow(ctx, 352, 100, 608, 100, K.T, { bend: -22 });
        tx(ctx, 'T', 480, 74, { size: 16, color: K.T });
        bow(ctx, 608, 140, 352, 140, K.T, { bend: -22 });
        tx(ctx, 'T^{†}', 480, 172, { size: 16, color: K.T });
      });
      const cx = 480, mid = (lines, col) => lines.forEach((l, i) => tx(ctx, l, cx, 214 + i * 26, { size: 14, color: i === lines.length - 1 ? col : C.GREY_A }));
      const foot = (a, b, col) => { tx(ctx, a, 480, 414, { size: 15, color: col }); tx(ctx, b, 480, 442, { size: 14, color: C.GREY_B }); };
      // step 1: T T^dagger T v = T v
      fade(ctx, p.o1, () => {
        seg(ctx, ...V(2, 0), ...V(1, 1), C.GREY_B, { width: 1.4, dash: [4, 4] });
        ra(ctx, ...V(1, 1), ...V(0, 0), ...V(2, 0), K.hi, 8);
        vec(ctx, ...V(0, 0), ...V(2, 0), K.v, { width: 3 });
        vec(ctx, ...V(0, 0), ...V(1, 1), K.U, { width: 3.2 });
        tx(ctx, 'v = (2, 0)', V(2, 0)[0], V(2, 0)[1] + 16, { size: 14, color: K.v });
        tx(ctx, '(1, 1)', V(1, 1)[0] - 8, V(1, 1)[1] - 6, { size: 14, color: K.U, align: 'right' });
        vec(ctx, ...W(0, 0), ...W(2, 4), K.w, { width: 3.2 });
        tx(ctx, 'Tv = T(1, 1) = (2, 4)', W(2, 4)[0] - 8, W(2, 4)[1] - 2, { size: 14, color: K.w, align: 'right' });
        mid(['T^{†}Tv = P_{(null T)⊥}v = (1, 1)', 'T(1, 1) = (2, 4) = T(2, 0)', 'T kills the null T part (1, -1)'], K.s);
        foot('TT^{†}T = TP_{(null T)⊥} = T', 'T^{†}T = P_{(null T)⊥} (6.69c), then Exercise 6C.6', K.s);
      });
      // step 2: T^dagger T T^dagger = T^dagger
      fade(ctx, p.o2, () => {
        seg(ctx, ...W(3, 1), ...W(1, 2), C.GREY_B, { width: 1.4, dash: [4, 4] });
        ra(ctx, ...W(1, 2), ...W(0, 0), ...W(3, 1), K.hi, 8);
        vec(ctx, ...W(0, 0), ...W(3, 1), K.w, { width: 3 });
        vec(ctx, ...W(0, 0), ...W(1, 2), K.w, { width: 2.4, dash: [5, 3] });
        tx(ctx, 'w = (3, 1)', W(3, 1)[0] - 4, W(3, 1)[1] + 16, { size: 14, color: K.w });
        tx(ctx, '(1, 2)', W(1, 2)[0] - 8, W(1, 2)[1] - 4, { size: 14, color: K.w, align: 'right' });
        vec(ctx, ...V(0, 0), ...V(0.5, 0.5), K.v, { width: 3.4 });
        dot(ctx, ...V(0.5, 0.5), K.hi, 9, { hollow: true });
        tx(ctx, 'T^{†}w = (1/2, 1/2)', V(0.5, 0.5)[0] + 12, V(0.5, 0.5)[1] + 8, { size: 14, color: K.v, align: 'left' });
        mid(['P_{range T}w = (1, 2),  T^{†}w = (1/2, 1/2)', 'T^{†}w lies on (null T)^{⊥}', 'P_{(null T)⊥} leaves it fixed'], K.s);
        foot('T^{†}TT^{†} = P_{(null T)⊥}T^{†} = T^{†}', 'range T^{†} = (null T)^{⊥} (6C.20), then 6.57(b)', K.s);
      });
      // step 3: S = T^dagger, null S and its complement
      fade(ctx, p.o3, () => {
        tx(ctx, 'null S', W(2.2, -1.1)[0] - 4, W(2.2, -1.1)[1] + 14, { size: 14, color: K.bad, align: 'right' });
        tx(ctx, '(null S)^{⊥}', W(0.95, 1.9)[0] + 10, W(0.95, 1.9)[1] + 10, { size: 14, color: K.w, align: 'left' });
        mid(['S = T^{†} ∈ L(W, V)', 'null S = (range T)^{⊥}  (6C.20)', '(null S)^{⊥} = ((range T)^{⊥})^{⊥} = range T'], K.w);
        foot('(null S)^{⊥} = range T', 'Theorem 6.52 applies since range T ⊆ W is finite-dimensional', K.w);
      });
      // step 4: S on range T inverts T on (null T)^perp
      fade(ctx, p.o4, () => {
        vec(ctx, ...W(0, 0), ...W(1, 2), K.w, { width: 3.2 });
        vec(ctx, ...V(0, 0), ...V(0.5, 0.5), K.v, { width: 3.4 });
        tx(ctx, '(1, 2)', W(1, 2)[0] + 8, W(1, 2)[1] + 6, { size: 14, color: K.w, align: 'left' });
        tx(ctx, '(1/2, 1/2)', V(0.5, 0.5)[0] + 8, V(0.5, 0.5)[1] + 12, { size: 14, color: K.v, align: 'left' });
        bow(ctx, ...W(1, 2), ...V(0.5, 0.5), K.hi, { bend: 60, width: 2 });
        bow(ctx, ...V(0.5, 0.5), ...W(1, 2), K.T, { bend: -150, width: 2, dash: [5, 4] });
        tx(ctx, 'S = T^{†}', 480, 194, { size: 15, color: K.hi });
        tx(ctx, 'T', 480, 116, { size: 15, color: K.T });
        mid(['S(1, 2) = (1/2, 1/2)', 'T(1/2, 1/2) = (1, 2)', 'S|_{range T} = (T|_{(null T)⊥})^{-1}'], K.hi);
        foot('S w = (T|_{(null T)⊥})^{-1} w  for w ∈ range T', 'because P_{range T}w = w there', K.hi);
      });
      // step 5: (T^dagger)^dagger v = T v
      fade(ctx, p.o5, () => {
        seg(ctx, ...V(2, 0), ...V(1, 1), C.GREY_B, { width: 1.4, dash: [4, 4] });
        ra(ctx, ...V(1, 1), ...V(0, 0), ...V(2, 0), K.hi, 8);
        vec(ctx, ...V(0, 0), ...V(2, 0), K.v, { width: 3 });
        vec(ctx, ...V(0, 0), ...V(1, 1), K.U, { width: 3.2 });
        tx(ctx, 'v = (2, 0)', V(2, 0)[0], V(2, 0)[1] + 16, { size: 14, color: K.v });
        tx(ctx, 'P_{range S}v = (1, 1)', V(1, 1)[0] - 8, V(1, 1)[1] - 8, { size: 14, color: K.U, align: 'right' });
        vec(ctx, ...W(0, 0), ...W(2, 4), K.w, { width: 3.2 });
        tx(ctx, '(T^{†})^{†}v = (2, 4)', W(2, 4)[0] - 8, W(2, 4)[1] - 2, { size: 14, color: K.w, align: 'right' });
        mid(['range S = (null T)^{⊥}', 'P_{range S}v = (1, 1)', '(S|_{range T})^{-1}(1, 1) = T(1, 1) = (2, 4)'], K.s);
        foot('(T^{†})^{†}v = TP_{(null T)⊥}v = Tv', 'so (T^{†})^{†} = T  (Exercise 6C.6)', K.s);
      });
    }, { o1: 1, o2: 0, o3: 0, o4: 0, o5: 0 });
    const n = F.note(s, 'Multiply on the left by T and apply Exercise 6C.6: T(T^{†} T) = T P_{(null T)⊥} = T.');
    s.step('6C.22 First identity T T<sup>†</sup> T = T: by Theorem 6.69(c), T<sup>†</sup> T = P<sub>(null T)<sup>⊥</sup></sub>.', t => {
      F.say(t, n, 'Multiply on the left by T and apply Exercise 6C.6: T(T^{†} T) = T P_{(null T)⊥} = T.');
    });
    s.step('6C.22 Second identity T<sup>†</sup> T T<sup>†</sup> = T<sup>†</sup>: by 6.69(c), (T<sup>†</sup> T)T<sup>†</sup> = P<sub>(null T)<sup>⊥</sup></sub> T<sup>†</sup>.', t => {
      t.to(L, { o1: 0, o2: 1 }, { dur: 1.1 });
      F.say(t, n, 'Since T^{†} w lies in (null T)^{⊥} (6.68 / Ex 6C.20), Theorem 6.57(b) gives P_{(null T)⊥} T^{†} w = T^{†} w.');
    });
    s.step('6C.23 Assume both V and W are finite-dimensional, and apply Definition 6.68 to S = T<sup>†</sup> in L(W, V).', t => {
      t.to(L, { o2: 0, o3: 1 }, { dur: 1.1 });
      F.say(t, n, 'By Ex 6C.20 + Theorem 6.52 on finite-dim range T ≤ W, (null S)^{⊥} = ((range T)^{⊥})^{⊥} = range T.');
    });
    s.step('6C.23 Check the restriction S|<sub>(null S)<sup>⊥</sup></sub> = T<sup>†</sup>|<sub>range T</sub> : range T → (null T)<sup>⊥</sup>, the inverse of T|<sub>(null T)<sup>⊥</sup></sub>.', t => {
      t.to(L, { o3: 0, o4: 1 }, { dur: 1.1 });
      F.say(t, n, 'For every w ∈ range T, P_{range T}w = w, so T^{†} w = (T|_{(null T)⊥})^{−1} w.');
    });
    s.step('6C.23 Assemble Definition 6.68 for S<sup>†</sup> = (T<sup>†</sup>)<sup>†</sup> on any v ∈ V:', t => {
      t.to(L, { o4: 0, o5: 1 }, { dur: 1.1 });
      F.say(t, n, '(T^{†})^{†} v = (T^{†}|_{range T})^{−1} P_{range Tdagger} v = T P_{(null T)⊥} v = Tv (6C.6).');
    });
    s.done();
  })();
})();
