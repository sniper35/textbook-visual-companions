/* Axler, Linear Algebra Done Right 4e, ch07x14 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, slots, matrix, fade, lerp, clamp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, polynomial orange, functional/adjoint maroon, residual red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI, H = Math.SQRT1_2;

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // A circle (stage units); o: { fill, fa, dash, width }.
  function circ(ctx, x, y, r, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, Math.max(r, 0.01), 0, 2 * PI);
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The image of the unit circle under the 2 x 2 matrix M (rows), centred at data point o.c, in plane P.
  function ell(ctx, P, M, color, o = {}) {
    const [cx, cy] = o.c || [0, 0];
    ctx.save(); ctx.beginPath();
    for (let i = 0; i <= 160; i++) {
      const t = 2 * PI * i / 160, c = Math.cos(t), s = Math.sin(t);
      const X = P.X(cx + M[0][0] * c + M[0][1] * s), Y = P.Y(cy + M[1][0] * c + M[1][1] * s);
      i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
    }
    ctx.closePath();
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The 2 x 2 matrix a1 f1 e1^T + a2 f2 e2^T (an SVD with the given vectors).
  function svd2(a1, f1, e1, a2, f2, e2) {
    return [[a1 * f1[0] * e1[0] + a2 * f2[0] * e2[0], a1 * f1[0] * e1[1] + a2 * f2[0] * e2[1]],
      [a1 * f1[1] * e1[0] + a2 * f2[1] * e2[0], a1 * f1[1] * e1[1] + a2 * f2[1] * e2[1]]];
  }
  // The line through 0 in direction (dx, dy), clipped to the box of plane P.
  function line(ctx, P, dx, dy, color, o = {}) {
    const n = Math.hypot(dx, dy), Lr = 40;
    clipP(ctx, P, () => seg(ctx, P.X(-Lr * dx / n), P.Y(-Lr * dy / n), P.X(Lr * dx / n), P.Y(Lr * dy / n), color, o));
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
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // An outlined box.
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []);
    ctx.strokeRect(x, y, w, h); ctx.restore();
  }
  // A circular arc of radius r (stage units) about (x, y) from math angle a0 to a1 (radians, counterclockwise
  // positive as seen on the page), drawn up to fraction u, with an arrowhead at its end.
  function arcArrow(ctx, x, y, r, a0, a1, color, o = {}) {
    const u = o.u ?? 1;
    if (u <= 0.01) return;
    const b0 = -a0, b1 = -(a0 + (a1 - a0) * u), ccw = b1 < b0;
    ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = o.width ?? 1.8; ctx.setLineDash(o.dash || [5, 3]);
    ctx.beginPath(); ctx.arc(x, y, r, b0, b1, ccw); ctx.stroke(); ctx.setLineDash([]);
    const ex = x + r * Math.cos(b1), ey = y + r * Math.sin(b1), tang = b1 + (ccw ? -PI / 2 : PI / 2);
    ctx.beginPath(); ctx.moveTo(ex, ey);
    ctx.lineTo(ex - 9 * Math.cos(tang - 0.45), ey - 9 * Math.sin(tang - 0.45));
    ctx.lineTo(ex - 9 * Math.cos(tang + 0.45), ey - 9 * Math.sin(tang + 0.45));
    ctx.closePath(); ctx.fill(); ctx.restore();
  }
  // Short label of a 2 x 2 matrix with a caption on its left.
  function mat2(ctx, label, x, y, cells, o = {}) {
    tx(ctx, label, x - 6, y + (o.ch ?? 22), { size: o.ls ?? 14.5, color: o.lc || K.T, align: 'right' });
    return matrix(ctx, x, y, cells, { cw: o.cw ?? 48, ch: o.ch ?? 22, size: o.size ?? 14, color: o.color || (() => C.WHITE), bg: o.bg });
  }

  // ---------------------------------------------------------------- Scene 1: 7F.23-7F.25
  (function () {
    if (!document.getElementById('s-7f23-7f25-lipschitz-cond1-and-rank1-modulus')) return;
    const s = new Scene('#s-7f23-7f25-lipschitz-cond1-and-rank1-modulus');
    F.title(s, 'Exercises 7F.23-7F.25: Lipschitz bound, the case ‖T^{-1}‖ = ‖T‖^{-1}, and the rank-1 modulus');
    // 7F.23: T = [[2, -1], [1, -2]] (s_1 = 3, s_2 = 1), eps = 1, delta = 1/4, u = (0.4, 0.2), v = (0.55, 0.3).
    const PV = plane({ x: 32, y: 112, w: 104, h: 112, xr: [-0.15, 1.05], yr: [-0.45, 0.85], grid: false });
    const PW = plane({ x: 142, y: 80, w: 176, h: 178, xr: [-0.45, 1.65], yr: [-1.08, 1.08], grid: false });
    // 7F.24: same T, e_1 = (1, -1)/√2, e_2 = (1, 1)/√2, f_1 = (1, 1)/√2, f_2 = (1, -1)/√2.
    const PB = plane({ x: 342, y: 78, w: 276, h: 226, xr: [-3.35, 3.35], yr: [-3.35, 3.35] });
    // 7F.25: u = (1.6, 1.2), x = (0, 1), v = (0.8, -0.6).
    const PC = plane({ x: 650, y: 78, w: 276, h: 226, xr: [-1.9, 1.9], yr: [-1.25, 1.55] });
    const T = [[2, -1], [1, -2]];
    const e1 = [H, -H], e2 = [H, H], f1 = [H, H], f2 = [H, -H];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7F.23
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 300, 422, { title: '7F.23  uniform continuity', color: K.v });
        const A = (x, y) => [PV.X(x), PV.Y(y)], B = (x, y) => [PW.X(x), PW.Y(y)];
        PV.draw(ctx); PW.draw(ctx);
        tx(ctx, 'V', PV.x + 4, PV.y - 8, { size: 15, color: K.v, align: 'left', bold: true });
        tx(ctx, 'W', PW.x + PW.w - 4, PW.y + 10, { size: 15, color: K.w, align: 'right', bold: true });
        circ(ctx, ...A(0.4, 0.2), 0.25 * PV.k, K.v, { fill: K.v, fa: 0.16, dash: [4, 3] });
        dot(ctx, ...A(0.4, 0.2), K.v, 4); dot(ctx, ...A(0.55, 0.3), K.v, 4);
        seg(ctx, ...A(0.4, 0.2), ...A(0.55, 0.3), K.s, { width: 2 });
        tx(ctx, 'u', A(0.4, 0.2)[0] - 5, A(0.4, 0.2)[1] + 12, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'v', A(0.55, 0.3)[0] + 4, A(0.55, 0.3)[1] - 9, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'δ = 1/4', A(0.4, 0.2)[0], A(0.4, 0.2)[1] + 40, { size: 13.5, color: K.s });
        F.bow(ctx, PV.x + 70, PV.y - 12, PW.x + 30, PW.y + 26, K.T, { bend: -16, width: 2 });
        tx(ctx, 'T', PV.x + 96, PV.y - 22, { size: 15, color: K.T, bold: true });
        circ(ctx, ...B(0.6, 0), PW.k, K.hi, { dash: [5, 4], width: 1.4 });
        circ(ctx, ...B(0.6, 0), 0.75 * PW.k, K.s, { dash: [4, 3], width: 1.6 });
        ell(ctx, PW, [[0.5, -0.25], [0.25, -0.5]], K.w, { c: [0.6, 0], fill: K.w, fa: 0.2, width: 2 });
        dot(ctx, ...B(0.6, 0), K.w, 4); dot(ctx, ...B(0.8, -0.05), K.w, 4);
        seg(ctx, ...B(0.6, 0), ...B(0.8, -0.05), K.s, { width: 2 });
        tx(ctx, 'Tu', B(0.6, 0)[0] - 6, B(0.6, 0)[1] - 10, { size: 14, color: K.w, align: 'right' });
        tx(ctx, 'Tv', B(0.8, -0.05)[0] + 4, B(0.8, -0.05)[1] + 14, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'ε = 1', B(0.6, 0.85)[0] + 30, B(0.6, 0.85)[1] - 4, { size: 13.5, color: K.hi, align: 'left' });
        tx(ctx, 'T = [[2, -1], [1, -2]],  ‖T‖ = s_{1} = 3', 172, 284, { size: 14, color: K.T });
        tx(ctx, 'δ = ε/(‖T‖ + 1) = 1/4 for every u, v', 172, 308, { size: 14, color: K.s });
        tx(ctx, '‖u - v‖ = 0.18 < δ', 172, 334, { size: 14, color: K.v });
        tx(ctx, '‖Tu - Tv‖ = ‖T(u - v)‖ = 0.21', 172, 358, { size: 14, color: K.w });
        tx(ctx, '≤ 3(0.18) = 0.54 < ε', 172, 380, { size: 14, color: K.w });
        tx(ctx, 'T(δ-disk) lies in the disk of', 172, 412, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'radius ‖T‖δ = 3/4 < ε', 172, 432, { size: 13.5, color: K.s });
        tx(ctx, 'δ does not depend on u, v', 172, 456, { size: 13.5, color: K.hi });
      });
      // ---- 7F.24
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 330, 50, 300, 422, { title: '7F.24  ‖T^{-1}‖ = ‖T‖^{-1} ?', color: K.T });
        PB.draw(ctx);
        const A = (x, y) => [PB.X(x), PB.Y(y)];
        circ(ctx, ...A(0, 0), PB.k, K.s, { dash: [5, 4], width: 1.4 });
        const sc = 1 / (1 + 2 * p.sc);   // T scaled by 1/||T|| = 1/3 as p.sc runs to 1
        ell(ctx, PB, [[T[0][0] * sc, T[0][1] * sc], [T[1][0] * sc, T[1][1] * sc]], K.w, { fill: K.w, fa: 0.1 });
        fade(ctx, p.inv * (1 - p.sc), () => {
          ell(ctx, PB, [[2 / 3, -1 / 3], [1 / 3, -2 / 3]], K.T, { dash: [6, 4], width: 2 });
          dot(ctx, ...A(H, H), K.T, 4.5);
          tx(ctx, 'T^{-1}(circle)', A(0.75, -1.95)[0], A(0.75, -1.95)[1], { size: 13.5, color: K.T, align: 'left' });
        });
        vec(ctx, ...A(0, 0), ...A(3 * sc * H, 3 * sc * H), K.w, { width: 2.6, head: 9 });
        vec(ctx, ...A(0, 0), ...A(H, -H), K.v, { width: 2.6, head: 8 });
        tx(ctx, 'e_{1}', A(H, -H)[0] - 4, A(H, -H)[1] + 14, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, p.sc > 0.5 ? '(T/3)e_{1} = f_{1}' : 'Te_{1} = 3f_{1}', A(3 * sc * H, 3 * sc * H)[0] + 6, A(3 * sc * H, 3 * sc * H)[1] - 6, { size: 14, color: K.w, align: p.sc > 0.5 ? 'left' : 'right' });
        fade(ctx, 1 - p.sc, () => tx(ctx, 'T(circle)', A(-2.2, -1.5)[0], A(-2.2, -1.5)[1] + 12, { size: 13.5, color: K.w, align: 'center' }));
        fade(ctx, p.sc, () => tx(ctx, '(T/3)(circle)', A(-1.3, -0.75)[0] - 8, A(-1.3, -0.75)[1] + 4, { size: 13.5, color: K.w, align: 'right' }));
        tx(ctx, 'unit circle', A(-2.1, 2.75)[0], A(-2.1, 2.75)[1], { size: 13.5, color: K.s });
        tx(ctx, 's_{1} = 3, s_{2} = 1:  ‖T‖ = s_{1} = 3', 480, 330, { size: 14, color: K.e });
        fade(ctx, 0.3 + 0.7 * p.inv, () => {
          tx(ctx, '‖T^{-1}‖ = 1/s_{2} = 1 ≠ 1/3 = ‖T‖^{-1}', 480, 354, { size: 14, color: K.bad });
          tx(ctx, 'equality needs 1/s_{n} = 1/s_{1}, so s_{1} = s_{n}', 480, 378, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, p.sc, () => {
          tx(ctx, 'T/3 has singular values 1, 1/3: not unitary', 480, 404, { size: 13.5, color: K.w });
          tx(ctx, 'U = [[2, -1], [1, 2]]: s_{1} = s_{2} = √5,', 480, 430, { size: 13.5, color: K.hi });
          tx(ctx, 'U/√5 is a rotation and ‖U^{-1}‖ = 1/√5 = ‖U‖^{-1}', 480, 452, { size: 13.5, color: K.hi });
        });
      });
      // ---- 7F.25
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 638, 50, 300, 422, { title: '7F.25  Tv = ⟨v, u⟩x', color: K.s });
        PC.draw(ctx);
        const A = (x, y) => [PC.X(x), PC.Y(y)];
        line(ctx, PC, 1.6, 1.2, K.U, { width: 2.2 });
        line(ctx, PC, -0.6, 0.8, K.bad, { width: 1.8, dash: [6, 4] });
        line(ctx, PC, 0, 1, K.w, { width: 2.4 });
        tx(ctx, 'null T = u^{⊥}', A(-1.05, 1.38)[0] - 16, A(-1.05, 1.38)[1], { size: 13.5, color: K.bad, align: 'right' });
        tx(ctx, 'range T', A(0, 1.45)[0] + 8, A(0, 1.45)[1], { size: 13.5, color: K.w, align: 'left' });
        circ(ctx, ...A(0, 0), PC.k, K.s, { dash: [5, 4], width: 1.3 });
        fade(ctx, 0.4 * p.r, () => seg(ctx, ...A(-1.6, -1.2), ...A(1.6, 1.2), K.T, { width: 10 }));
        vec(ctx, ...A(0, 0), ...A(1.6, 1.2), K.v, { width: 2.4, head: 9 });
        tx(ctx, 'u', A(1.6, 1.2)[0] + 2, A(1.6, 1.2)[1] + 16, { size: 15, color: K.v, align: 'left' });
        vec(ctx, ...A(0, 0), ...A(0.8, -0.6), K.v, { width: 2.8 });
        tx(ctx, 'v', A(0.8, -0.6)[0] + 6, A(0.8, -0.6)[1] + 6, { size: 15, color: K.v, align: 'left' });
        fade(ctx, p.ts, () => {
          vec(ctx, ...A(0, 0), ...A(0, 0.56), K.w, { width: 2.8 });
          tx(ctx, 'Tv', A(0, 0.56)[0] - 6, A(0, 0.56)[1] + 2, { size: 14, color: K.w, align: 'right' });
          vec(ctx, ...A(0, 0), ...A(0.896, 0.672), K.phi, { width: 3.4 });
          tx(ctx, 'T^{*}Tv', A(0.896, 0.672)[0] - 10, A(0.896, 0.672)[1] - 16, { size: 14, color: K.phi, align: 'right' });
        });
        fade(ctx, p.r, () => {
          vec(ctx, ...A(0, 0), ...A(0.448, 0.336), K.T, { width: 3.2 });
          tx(ctx, 'Rv', A(0.448, 0.336)[0] + 10, A(0.448, 0.336)[1] + 10, { size: 14, color: K.T, align: 'left' });
          tx(ctx, 'R(circle)', A(-0.2, -1.1)[0], A(-0.2, -1.1)[1], { size: 13.5, color: K.T, align: 'right' });
        });
        tx(ctx, 'u = (1.6, 1.2), ‖u‖ = 2;  x = (0, 1), ‖x‖ = 1', 788, 330, { size: 13.5, color: K.v });
        tx(ctx, 'v = (0.8, -0.6):  ⟨v, u⟩ = 0.56,  Tv = 0.56x', 788, 352, { size: 13.5, color: K.w });
        fade(ctx, 0.3 + 0.7 * p.ts, () => {
          tx(ctx, 'T^{*}w = ⟨w, x⟩u,  T^{*}Tv = 0.56u', 788, 376, { size: 13.5, color: K.phi });
        });
        fade(ctx, 0.3 + 0.7 * p.r, () => {
          tx(ctx, 'R = (‖x‖/‖u‖)⟨·, u⟩u:  Rv = 0.28u', 788, 402, { size: 13.5, color: K.T });
          tx(ctx, '⟨Rv, v⟩ = 0.28(0.56) = 0.1568 ≥ 0', 788, 426, { size: 13.5, color: K.s });
          tx(ctx, 'R^{2}v = 0.28⟨u, u⟩(0.5)u = 0.56u = T^{*}Tv', 788, 450, { size: 13.5, color: K.hi });
        });
      });
    }, { a: 1, b: 0, c: 0, inv: 0, sc: 0, ts: 0, r: 0 });
    const n = F.note(s, 'Given ε > 0, choose δ = ε / (‖T‖ + 1) > 0: ‖u − v‖ < δ ⇒ ‖Tu − Tv‖ ≤ ‖T‖ δ < ε.');
    s.step('7F.23 By linearity and 7.86, ‖Tu − Tv‖ = ‖T(u − v)‖ ≤ ‖T‖ ‖u − v‖ for all u, v ∈ V.', t => {
      F.say(t, n, 'Given ε > 0, choose δ = ε / (‖T‖ + 1) > 0: ‖u − v‖ < δ ⇒ ‖Tu − Tv‖ ≤ ‖T‖ δ < ε.');
    });
    s.step('7F.24 T ∈ L(V) invertible ⇒ singular values s<sub>1</sub> ≥ ⋯ ≥ s<sub>n</sub> &gt; 0 (7.68a); by 7.88(a) and Ex 7E.10, ‖T‖ = s<sub>1</sub> and ‖T<sup>−1</sup>‖ = 1/s<sub>n</sub>.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { inv: 1 }, { dur: 1 });
      F.say(t, n, 'Hence ‖T^{−1}‖ = ‖T‖^{−1} ⇔ 1/s_{n} = 1/s_{1} ⇔ s_{1} = s_{n} ⇔ s_{1} = ⋯ = s_{n}.');
    });
    s.step('7F.24 Scaling T by 1/‖T‖ = 1/s<sub>1</sub> scales all singular values by 1/s<sub>1</sub>, so s<sub>1</sub> = ⋯ = s<sub>n</sub> ⇔ every singular value of T/‖T‖ equals 1.', t => {
      t.to(L, { sc: 1 }, { dur: 1.6 });
      F.say(t, n, 'By Theorem 7.69 and 7.53(a)-(b), all SVs of T/‖T‖ equal 1 ⇔ T/‖T‖ is an isometry, hence unitary.');
    });
    s.step('7F.25 For Tv = ⟨v, u⟩x (u ≠ 0): ⟨Tv, w⟩ = ⟨v, u⟩⟨x, w⟩ = ⟨v, ⟨w, x⟩u⟩ ⇒ T<sup>∗</sup> w = ⟨w, x⟩u, so T<sup>∗</sup> Tv = ‖x‖<sup>2</sup> ⟨v, u⟩ u.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { ts: 1 }, { dur: 1 });
      F.say(t, n, 'Define R ∈ L(V) by Rv = (‖x‖ / ‖u‖) ⟨v, u⟩ u.');
    });
    s.step('7F.25 Check R is positive: ⟨Rv, w⟩ = (‖x‖/‖u‖)⟨v,u⟩⟨u,w⟩ = ⟨v, Rw⟩ & ⟨Rv,v⟩ = (‖x‖/‖u‖)|⟨v,u⟩|<sup>2</sup> ≥ 0.', t => {
      t.to(L, { r: 1 }, { dur: 1.2 });
      F.say(t, n, 'And R^{2} v = (‖x‖^{2} / ‖u‖^{2})⟨v, u⟩⟨u, u⟩u = ‖x‖^{2} ⟨v, u⟩u = T^{∗} Tv ⇒ R = √(T^{∗} T) by 7.39.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7F.26-7F.27
  (function () {
    if (!document.getElementById('s-7f26-7f27-polar-uniqueness-and-closest-unitary')) return;
    const s = new Scene('#s-7f26-7f27-polar-uniqueness-and-closest-unitary');
    F.title(s, 'Exercises 7F.26-7F.27: when the polar unitary factor is unique, and why it is the closest unitary');
    // 7F.26: e_1 = (0.8, 0.6), e_2 = (-0.6, 0.8), S = [[0.6, -0.8], [0.8, 0.6]], f_k = Se_k, s_1 = 2, s_2 = 1 then 0.
    const PA = plane({ x: 30, y: 76, w: 232, h: 240, xr: [-2.3, 2.3], yr: [-2.3, 2.3] });
    // 7F.27: e_1, e_2, f_1 = (0, 1), f_2 = (-1, 0) as above, s = 1.8, 0.6.
    const PB = plane({ x: 430, y: 78, w: 250, h: 250, xr: [-2.05, 2.05], yr: [-2.05, 2.05] });
    const PD = plane({ x: 706, y: 92, w: 222, h: 222, xr: [-1.75, 1.75], yr: [-1.75, 1.75] });
    const e1 = [0.8, 0.6], e2 = [-0.6, 0.8], f1 = [0, 1], f2 = [-1, 0];
    const g1 = f1, g2 = f2;
    const T27 = svd2(1.8, g1, e1, 0.6, g2, e2);       // [[0.36, -0.48], [1.44, 1.08]]
    const L = F.layer(s, (ctx, p) => {
      // ---- 7F.26
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 390, 422, { title: '7F.26  is S in T = S√(T^{*}T) unique?', color: K.v });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        const s2 = 1 - p.sing;
        fade(ctx, p.sing, () => {
          line(ctx, PA, e2[0], e2[1], K.bad, { width: 2, dash: [6, 4] });
          tx(ctx, 'null T', A(1.4, -1.9)[0] + 8, A(1.4, -1.9)[1], { size: 13.5, color: K.bad, align: 'left' });
        });
        circ(ctx, ...A(0, 0), PA.k, K.s, { dash: [5, 4], width: 1.3 });
        ell(ctx, PA, svd2(2, e1, e1, s2, e2, e2), K.T, { dash: [6, 4], width: 2 });
        ell(ctx, PA, svd2(2, f1, e1, s2, f2, e2), K.w, { fill: K.w, fa: 0.1, width: 2.2 });
        arcArrow(ctx, ...A(0, 0), 2 * PA.k + 8, Math.atan2(0.6, 0.8) + 0.06, PI / 2 - 0.06, K.T);
        tx(ctx, 'S', A(1.15, 2.05)[0] + 4, A(1.15, 2.05)[1] - 4, { size: 15, color: K.T, bold: true });
        vec(ctx, ...A(0, 0), ...A(2 * e1[0], 2 * e1[1]), K.T, { width: 2.2, head: 8, dash: [5, 3] });
        vec(ctx, ...A(0, 0), ...A(2 * f1[0], 2 * f1[1]), K.w, { width: 2.6, head: 9 });
        vec(ctx, ...A(0, 0), ...A(...e1), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(...e2), K.v, { width: 3 });
        tx(ctx, 'e_{1}', A(...e1)[0] + 10, A(...e1)[1] + 8, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', A(...e2)[0] + 6, A(...e2)[1] - 8, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, '√(T^{*}T)e_{1}', A(1.6, 1.2)[0] + 2, A(1.6, 1.2)[1] + 16, { size: 13.5, color: K.T, align: 'left' });
        tx(ctx, 'Te_{1}', A(0, 2)[0] - 8, A(0, 2)[1] + 4, { size: 14, color: K.w, align: 'right' });
        fade(ctx, p.sing, () => {
          vec(ctx, ...A(0, 0), ...A(...f2), K.T, { width: 2.8 });
          vec(ctx, ...A(0, 0), ...A(-f2[0], -f2[1]), K.bad, { width: 2.8 });
          tx(ctx, 'S_{1}e_{2} = f_{2}', A(...f2)[0] - 4, A(...f2)[1] - 12, { size: 13.5, color: K.T, align: 'center' });
          tx(ctx, 'S_{2}e_{2} = -f_{2}', A(-f2[0], -f2[1])[0] - 2, A(-f2[0], -f2[1])[1] + 22, { size: 13.5, color: K.bad, align: 'left' });
        });
        // matrices on the right
        const mx = 316;
        fade(ctx, 1 - p.sing, () => {
          mat2(ctx, 'T =', mx, 84, [['0.6', '-0.8'], ['1.6', '1.2']], { color: () => K.w });
          mat2(ctx, '√(T^{*}T) =', mx, 150, [['1.64', '0.48'], ['0.48', '1.36']], { color: () => K.T });
          tx(ctx, 'invertible', mx + 48, 208, { size: 13, color: K.s });
          mat2(ctx, 'S =', mx, 226, [['0.6', '-0.8'], ['0.8', '0.6']], { color: () => K.T });
          tx(ctx, 'only choice', mx + 48, 284, { size: 13, color: K.hi });
        });
        fade(ctx, p.sing, () => {
          mat2(ctx, 'T =', mx, 84, [['0', '0'], ['1.6', '1.2']], { color: () => K.w });
          mat2(ctx, '√(T^{*}T) =', mx, 144, [['1.28', '0.96'], ['0.96', '0.72']], { color: () => K.T });
          mat2(ctx, 'S_{1} =', mx, 204, [['0.6', '-0.8'], ['0.8', '0.6']], { color: () => K.T });
          mat2(ctx, 'S_{2} =', mx, 264, [['-0.6', '0.8'], ['0.8', '0.6']], { color: () => K.bad, lc: K.bad });
        });
        tx(ctx, 'e_{1} = (0.8, 0.6), e_{2} = (-0.6, 0.8),  f_{k} = Se_{k}', 217, 344, { size: 13.5, color: K.v });
        fade(ctx, 1 - p.sing, () => {
          tx(ctx, 's_{1} = 2, s_{2} = 1:  null √(T^{*}T) = null T = {0}', 217, 370, { size: 13.5, color: K.e });
          tx(ctx, 'S = T(√(T^{*}T))^{-1} = rotation by 53.13°', 217, 396, { size: 14, color: K.T });
          tx(ctx, 'no other unitary S satisfies T = S√(T^{*}T)', 217, 420, { size: 13.5, color: K.hi });
        });
        fade(ctx, p.sing, () => {
          tx(ctx, 's_{1} = 2, s_{2} = 0:  √(T^{*}T)e_{2} = 0, e_{2} ∈ null T', 217, 370, { size: 13.5, color: K.bad });
          tx(ctx, 'S_{1}, S_{2} agree on span(e_{1}) = range √(T^{*}T)', 217, 396, { size: 13.5, color: K.T });
          tx(ctx, 'S_{1}√(T^{*}T) = T = S_{2}√(T^{*}T),  S_{1} ≠ S_{2}', 217, 420, { size: 13.5, color: K.hi });
          tx(ctx, 'both ellipses collapse to the segments shown', 217, 446, { size: 13, color: C.GREY_B });
        });
      });
      // ---- 7F.27
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 420, 50, 518, 422, { title: '7F.27  S is the closest unitary operator to T', color: K.T });
        PB.draw(ctx);
        const A = (x, y) => [PB.X(x), PB.Y(y)];
        circ(ctx, ...A(0, 0), PB.k, K.T, { dash: [5, 4], width: 1.6 });
        ell(ctx, PB, T27, K.w, { fill: K.w, fa: 0.1 });
        vec(ctx, ...A(0, 0), ...A(...e1), K.v, { width: 2.6, head: 8 });
        vec(ctx, ...A(0, 0), ...A(...e2), K.v, { width: 2.6, head: 8 });
        tx(ctx, 'e_{1}', A(...e1)[0] + 6, A(...e1)[1] + 10, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', A(...e2)[0] - 8, A(...e2)[1] + 4, { size: 14, color: K.v, align: 'right' });
        vec(ctx, ...A(0, 0), ...A(1.8 * g1[0], 1.8 * g1[1]), K.w, { width: 2.4, head: 9 });
        vec(ctx, ...A(0, 0), ...A(0.6 * g2[0], 0.6 * g2[1]), K.w, { width: 2.4, head: 8 });
        dot(ctx, ...A(...g1), K.T, 4.5); dot(ctx, ...A(...g2), K.T, 4.5);
        seg(ctx, ...A(...g1), ...A(1.8 * g1[0], 1.8 * g1[1]), K.bad, { width: 4 });
        seg(ctx, ...A(...g2), ...A(0.6 * g2[0], 0.6 * g2[1]), K.bad, { width: 4 });
        tx(ctx, 'f_{1}', A(...g1)[0] + 8, A(...g1)[1] + 14, { size: 14, color: K.T, align: 'left' });
        tx(ctx, 'f_{2}', A(...g2)[0] - 6, A(...g2)[1] - 18, { size: 14, color: K.T, align: 'center' });
        tx(ctx, 'Te_{1} = 1.8f_{1}', A(0, 1.8)[0] + 10, A(0, 1.8)[1] + 2, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, '0.8', A(0, 1.4)[0] - 9, A(0, 1.4)[1] + 2, { size: 13.5, color: K.bad, align: 'right' });
        tx(ctx, '0.4', A(-0.8, 0)[0], A(-0.8, 0)[1] + 16, { size: 13.5, color: K.bad, align: 'center' });
        tx(ctx, 'S(circle)', A(1.1, -0.75)[0] + 4, A(1.1, -0.75)[1] + 6, { size: 13.5, color: K.T, align: 'left' });
        tx(ctx, 'T(circle)', A(0.5, -1.55)[0], A(0.5, -1.55)[1], { size: 13.5, color: K.w, align: 'left' });
        fade(ctx, p.E, () => {
          seg(ctx, ...A(...e1), ...A(0, 1.8), K.phi, { width: 2.4, dash: [5, 3] });
          tx(ctx, 'Ee_{1} = e_{1}', A(...e1)[0] + 10, A(...e1)[1] + 26, { size: 13.5, color: K.phi, align: 'left' });
        });
        // the error operator on the right
        fade(ctx, 0.3 + 0.7 * p.err, () => {
          PD.draw(ctx);
          const D = (x, y) => [PD.X(x), PD.Y(y)];
          tx(ctx, '(T - S)(circle)', D(-0.85, -1.4)[0], D(-0.85, -1.4)[1], { size: 13.5, color: K.bad });
          circ(ctx, ...D(0, 0), 0.8 * PD.k, K.s, { dash: [5, 4], width: 1.6 });
          ell(ctx, PD, svd2(0.8, g1, e1, -0.4, g2, e2), K.bad, { fill: K.bad, fa: 0.14 });
          dot(ctx, ...D(0, 0.8), K.hi, 5);
          tx(ctx, '(T - S)e_{1}', D(0, 0.8)[0] + 8, D(0, 0.8)[1] - 10, { size: 13.5, color: K.hi, align: 'left' });
          tx(ctx, 'radius 0.8', D(0.2, -0.8)[0] + 36, D(0.2, -0.8)[1] + 6, { size: 13.5, color: K.s, align: 'left' });
          fade(ctx, p.E, () => {
            ell(ctx, PD, [[T27[0][0] - 1, T27[0][1]], [T27[1][0], T27[1][1] - 1]], K.phi, { dash: [6, 4], width: 2 });
            tx(ctx, '(T - E)(circle)', D(-0.3, 1.0)[0], D(-0.3, 1.0)[1] + 4, { size: 13.5, color: K.phi, align: 'right' });
          });
        });
        tx(ctx, 'T = [[0.36, -0.48], [1.44, 1.08]],  s = 1.8, 0.6', 679, 348, { size: 13.5, color: K.w });
        tx(ctx, 'S = [[0.6, -0.8], [0.8, 0.6]]: Se_{k} = f_{k}, so S is unitary', 679, 372, { size: 13.5, color: K.T });
        fade(ctx, 0.3 + 0.7 * p.err, () => {
          tx(ctx, '‖(T - S)v‖^{2} = 0.64|⟨v, e_{1}⟩|^{2} + 0.16|⟨v, e_{2}⟩|^{2} ≤ 0.64‖v‖^{2}', 679, 398, { size: 13.5, color: K.bad });
          tx(ctx, 'equality at v = e_{1}:  ‖T - S‖ = max |s_{k} - 1| = 0.8', 679, 422, { size: 13.5, color: K.hi });
        });
        fade(ctx, p.E, () => {
          tx(ctx, 'E = I:  ‖(T - E)e_{1}‖ = 1.44 ≥ |1.8 - 1|,  ‖T - E‖ = 1.6 ≥ 0.8', 679, 448, { size: 13.5, color: K.phi });
        });
      });
    }, { a: 1, b: 0, sing: 0, err: 0, E: 0 });
    const n = F.note(s, 'Existence of unitary S comes from 7.93, and T = S √(T^{∗} T) forces S = T (√(T^{∗} T))^{−1}, so S is unique.');
    s.step('7F.26 (⇒) If T is invertible, null √(T<sup>∗</sup> T) = null T = {0} (eq. 7.94), so √(T<sup>∗</sup> T) is invertible.', t => {
      F.say(t, n, 'Existence of unitary S comes from 7.93, and T = S √(T^{∗} T) forces S = T (√(T^{∗} T))^{−1}, so S is unique.');
    });
    s.step('7F.26 (⇐) If T is not invertible, m = dim range T &lt; n = dim V; in the proof of 7.93, e<sub>n</sub> then lies in null T (s<sub>n</sub> = 0).', t => {
      t.to(L, { sing: 1 }, { dur: 1.6 });
      F.say(t, n, 'Define S_{1} e_{k} = f_{k} (all k) vs S_{2} e_{k} = f_{k} (k < n), S_{2} e_{n} = −f_{n}: both unitary, S_{1} ≠ S_{2}, both give T = S √(T^{∗} T).');
    });
    s.step('7F.27(a) Given Tv = Σ<sub>k=1</sub><sup>n</sup> s<sub>k</sub> ⟨v,e<sub>k</sub>⟩ f<sub>k</sub> and Sv = Σ<sub>k=1</sub><sup>n</sup> ⟨v,e<sub>k</sub>⟩ f<sub>k</sub> (e<sub>k</sub>, f<sub>k</sub> ONBs of V from the SVD of T), Se<sub>k</sub> = f<sub>k</sub> maps ONB to ONB ⇒ S unitary (7.53d), and (T − S)v = Σ<sub>k=1</sub><sup>n</sup> (s<sub>k</sub> − 1) ⟨v, e<sub>k</sub>⟩ f<sub>k</sub>.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.9 });
      F.say(t, n, '');
    });
    s.step('7F.27(a) By Pythagoras on f<sub>1</sub>, …, f<sub>n</sub>, ‖(T − S)v‖<sup>2</sup> = Σ<sub>k=1</sub><sup>n</sup> |s<sub>k</sub> − 1|<sup>2</sup> |⟨v, e<sub>k</sub>⟩|<sup>2</sup> ≤ (max<sub>j</sub> |s<sub>j</sub> − 1|)<sup>2</sup> ‖v‖<sup>2</sup>.', t => {
      t.to(L, { err: 1 }, { dur: 1.2 });
      F.say(t, n, 'Equality holds at v = e_{j0} achieving max_{j} |s_{j} − 1|, proving ‖T − S‖ = max_{j} |s_{j} − 1|.');
    });
    s.step('7F.27(b) Let E ∈ L(V) be any unitary operator: for every k ∈ {1, …, n}, ‖Te<sub>k</sub>‖ = ‖s<sub>k</sub> f<sub>k</sub>‖ = s<sub>k</sub> and ‖Ee<sub>k</sub>‖ = 1.', t => {
      t.to(L, { E: 1 }, { dur: 1.2 });
      F.say(t, n, 'Reverse triangle inequality on V gives ‖T − E‖ ≥ ‖(T − E)e_{k}‖ ≥ |s_{k} − 1| for every k, so ‖T − E‖ ≥ ‖T − S‖.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7F.28-7F.30
  (function () {
    if (!document.getElementById('s-7f28-7f30-left-polar-conjugacy-and-unique-r')) return;
    const s = new Scene('#s-7f28-7f30-left-polar-conjugacy-and-unique-r');
    F.title(s, 'Exercises 7F.28-7F.30: left polar form, T T^{*} = S(T^{*}T)S^{*}, and the unique positive factor');
    // T = [[0.6, -0.8], [1.6, 1.2]] = S√(T^*T) = √(TT^*)S, S = [[0.6, -0.8], [0.8, 0.6]],
    // e_1 = (0.8, 0.6), e_2 = (-0.6, 0.8), f_k = Se_k = (0, 1), (-1, 0), singular values 2, 1.
    const PA = plane({ x: 34, y: 76, w: 276, h: 236, xr: [-2.3, 2.3], yr: [-2.3, 2.65] });
    const PB = plane({ x: 342, y: 76, w: 276, h: 236, xr: [-4.45, 4.45], yr: [-4.45, 4.45], step: 2 });
    const e1 = [0.8, 0.6], e2 = [-0.6, 0.8], f1 = [0, 1], f2 = [-1, 0];
    const a1 = Math.atan2(0.6, 0.8), b1 = PI / 2;
    const L = F.layer(s, (ctx, p) => {
      // ---- 7F.28
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 300, 422, { title: '7F.28  left polar form', color: K.v });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        circ(ctx, ...A(0, 0), PA.k, K.s, { dash: [5, 4], width: 1.3 });
        ell(ctx, PA, svd2(2, f1, f1, 1, f2, f2), K.w, { fill: K.w, fa: 0.1 });
        tx(ctx, '√(TT^{*})(circle) = T(circle)', 172, PA.Y(2.42), { size: 13.5, color: K.w });
        fade(ctx, 1 - p.adj, () => {
          ell(ctx, PA, svd2(2, e1, e1, 1, e2, e2), K.phi, { dash: [6, 4], width: 2 });
          arcArrow(ctx, ...A(0, 0), 2 * PA.k + 8, b1 - 0.06, a1 + 0.06, K.T);
          tx(ctx, 'S_{1}', A(1.15, 2.05)[0] + 6, A(1.15, 2.05)[1] - 4, { size: 15, color: K.T, bold: true });
          tx(ctx, 'T^{*}(circle)', A(1.6, 1.2)[0] + 4, A(1.6, 1.2)[1] + 18, { size: 13.5, color: K.phi, align: 'center' });
        });
        fade(ctx, p.adj, () => {
          vec(ctx, ...A(0, 0), ...A(...e1), K.v, { width: 3 });
          arcArrow(ctx, ...A(0, 0), PA.k, a1 + 0.08, b1 - 0.08, K.T, { width: 1.6 });
          vec(ctx, ...A(0, 0), ...A(2 * f1[0], 2 * f1[1]), K.w, { width: 2.6, head: 9 });
          vec(ctx, ...A(0, 0), ...A(...f1), K.T, { width: 3 });
          tx(ctx, 'e_{1}', A(...e1)[0] + 8, A(...e1)[1] + 6, { size: 14.5, color: K.v, align: 'left' });
          tx(ctx, 'Se_{1} = f_{1}', A(...f1)[0] - 8, A(...f1)[1] + 2, { size: 13.5, color: K.T, align: 'right' });
          tx(ctx, 'Te_{1} = 2f_{1}', A(0, 2)[0] - 8, A(0, 2)[1] + 4, { size: 13.5, color: K.w, align: 'right' });
        });
        mat2(ctx, '√(TT^{*}) =', 196, 324, [['1', '0'], ['0', '2']], { color: () => K.T });
        fade(ctx, 1 - p.adj, () => {
          tx(ctx, 'T^{*} = S_{1}√(TT^{*}),  S_{1} = rotation by -53.13°', 172, 398, { size: 13.5, color: K.phi });
          tx(ctx, 'S_{1} turns the major axis 2f_{1} onto 2e_{1}', 172, 422, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, p.adj, () => {
          tx(ctx, 'T = √(TT^{*})S,  S = S_{1}^{*} = rotation by 53.13°', 172, 398, { size: 13.5, color: K.hi });
          tx(ctx, 'e_{1} ↦ Se_{1} = f_{1} ↦ √(TT^{*})f_{1} = 2f_{1} = Te_{1}', 172, 422, { size: 13.5, color: K.w });
          tx(ctx, 'S is unitary as the adjoint of a unitary S_{1}', 172, 446, { size: 13.5, color: C.GREY_A });
        });
      });
      // ---- 7F.29
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 330, 50, 300, 422, { title: '7F.29  TT^{*} = S(T^{*}T)S^{*}', color: K.T });
        PB.draw(ctx);
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        fade(ctx, p.eig, () => {
          line(ctx, PB, ...e1, K.U, { width: 2.4 });
          line(ctx, PB, ...f1, K.U, { width: 2.4 });
          tx(ctx, 'E(4, T^{*}T)', B(-1.5, -3.45)[0], B(-1.5, -3.45)[1], { size: 13.5, color: K.U, align: 'right' });
          tx(ctx, 'E(4, TT^{*})', B(0, -3.7)[0] + 8, B(0, -3.7)[1], { size: 13.5, color: K.U, align: 'left' });
        });
        ell(ctx, PB, svd2(4, e1, e1, 1, e2, e2), K.v, { fill: K.v, fa: 0.08, width: 2 });
        ell(ctx, PB, svd2(4, f1, f1, 1, f2, f2), K.w, { fill: K.w, fa: 0.08, width: 2 });
        arcArrow(ctx, ...B(0, 0), 4 * PB.k + 8, a1 + 0.05, b1 - 0.05, K.T, { u: 0.25 + 0.75 * p.arc });
        tx(ctx, 'S', B(2.05, 3.95)[0] + 6, B(2.05, 3.95)[1] - 4, { size: 15, color: K.T, bold: true });
        vec(ctx, ...B(0, 0), ...B(4 * e1[0], 4 * e1[1]), K.v, { width: 2.6, head: 9 });
        vec(ctx, ...B(0, 0), ...B(4 * f1[0], 4 * f1[1]), K.w, { width: 2.6, head: 9 });
        tx(ctx, 'T^{*}Te_{1} = 4e_{1}', B(3.2, 2.4)[0] - 4, B(3.2, 2.4)[1] + 30, { size: 13.5, color: K.v, align: 'center' });
        tx(ctx, 'TT^{*}f_{1} = 4f_{1}', B(0, 4)[0] - 10, B(0, 4)[1] + 12, { size: 13.5, color: K.w, align: 'right' });
        tx(ctx, 'T^{*}T = [[2.92, 1.44], [1.44, 2.08]]', 480, 334, { size: 13.5, color: K.v });
        tx(ctx, 'TT^{*} = [[1, 0], [0, 4]]', 480, 356, { size: 13.5, color: K.w });
        tx(ctx, 'T^{*} = √(T^{*}T)S^{*},  T T^{*} = S(√(T^{*}T))^{2}S^{*}', 480, 380, { size: 13.5, color: K.T });
        fade(ctx, p.eig, () => {
          tx(ctx, 'S maps E(λ, T^{*}T) onto E(λ, TT^{*})', 480, 406, { size: 13.5, color: K.U });
          tx(ctx, 'eigenvalues 4, 1 for both, each with dim 1', 480, 428, { size: 13.5, color: K.e });
          tx(ctx, 'sv(T) = sv(T^{*}) = 2, 1', 480, 452, { size: 14, color: K.hi, bold: true });
        });
      });
      // ---- 7F.30
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 638, 50, 300, 422, { title: '7F.30  T = SR with R ≥ 0 forces R', color: K.s });
        tx(ctx, 'T^{*}T = R^{*}S^{*}SR = R I R = R^{2}', 788, 98, { size: 14, color: K.hi });
        tx(ctx, 'square roots of T^{*}T = [[2.92, 1.44], [1.44, 2.08]]:', 788, 124, { size: 13.5, color: C.GREY_A });
        const rows = [
          { lab: 'R =', m: [['1.64', '0.48'], ['0.48', '1.36']], ev: 'eigenvalues 2, 1', ok: true },
          { lab: 'Q =', m: [['0.92', '1.44'], ['1.44', '0.08']], ev: 'eigenvalues 2, -1', ok: false },
          { lab: '-R =', m: [['-1.64', '-0.48'], ['-0.48', '-1.36']], ev: 'eigenvalues -2, -1', ok: false },
        ];
        rows.forEach((r, i) => {
          const y = 144 + i * 76, col = r.ok ? K.s : K.bad;
          fade(ctx, r.ok ? 1 : 0.35 + 0.65 * p.c, () => {
            mat2(ctx, r.lab, 700, y, r.m, { color: () => (r.ok ? K.T : C.GREY_A), lc: r.ok ? K.T : C.GREY_A, cw: 56 });
            tx(ctx, r.ev, 868, y + 14, { size: 13.5, color: K.e });
            tx(ctx, r.ok ? 'positive' : 'not positive', 868, y + 34, { size: 13.5, color: col, bold: true });
          });
        });
        fade(ctx, p.c, () => {
          box(ctx, 652, 138, 272, 58, K.hi, { width: 2 });
          tx(ctx, 'each squares to T^{*}T; only R is positive', 788, 380, { size: 13.5, color: C.GREY_A });
          tx(ctx, '7.39: a positive operator has exactly one', 788, 406, { size: 13.5, color: K.s });
          tx(ctx, 'positive square root, so R = √(T^{*}T)', 788, 428, { size: 13.5, color: K.s });
          tx(ctx, 'S = TR^{-1} = rotation by 53.13° here', 788, 452, { size: 13.5, color: K.T });
        });
      });
    }, { a: 1, b: 0, c: 0, adj: 0, eig: 0, arc: 0 });
    const n = F.note(s, 'There exists a unitary operator S_{1} ∈ L(V) such that T^{∗} = S_{1} √((T^{∗})^{∗} T^{∗}) = S_{1} √(T T^{∗}).');
    s.step('7F.28 Apply Polar Decomposition (Theorem 7.93) to the operator T<sup>∗</sup> ∈ L(V):', t => {
      F.say(t, n, 'There exists a unitary operator S_{1} ∈ L(V) such that T^{∗} = S_{1} √((T^{∗})^{∗} T^{∗}) = S_{1} √(T T^{∗}).');
    });
    s.step('7F.28 Take adjoints of both sides using (T<sup>∗</sup>)<sup>∗</sup> = T, (AB)<sup>∗</sup> = B<sup>∗</sup> A<sup>∗</sup> (7.5c,d), and self-adjointness of √(T T<sup>∗</sup>):', t => {
      t.to(L, { adj: 1 }, { dur: 1.4 });
      F.say(t, n, 'T = (√(T T^{∗}))^{∗} S_{1}^{∗} = √(T T^{∗}) S, where S = S_{1}^{∗} is unitary by 7.53.');
    });
    s.step('7F.29(a) By 7.93, pick unitary S ∈ L(V) with T = S √(T<sup>∗</sup> T); then T<sup>∗</sup> = (√(T<sup>∗</sup> T))<sup>∗</sup> S<sup>∗</sup> = √(T<sup>∗</sup> T) S<sup>∗</sup>.', t => {
      t.to(L, { a: 0, b: 1, arc: 1 }, { dur: 1.2 });
      F.say(t, n, 'Multiplying gives T T^{∗} = S (√(T^{∗} T))^{2} S^{∗} = S (T^{∗} T) S^{∗}.');
    });
    s.step('7F.29(b) Since S<sup>∗</sup> = S<sup>−1</sup>, (T T<sup>∗</sup>)(Sv) = S(T<sup>∗</sup> T)v, so v ↦ Sv maps E(λ, T<sup>∗</sup> T) isomorphically onto E(λ, T T<sup>∗</sup>).', t => {
      t.to(L, { eig: 1 }, { dur: 1.2 });
      F.say(t, n, 'Thus T^{∗} T and (T^{∗})^{∗} T^{∗} = T T^{∗} share all eigenvalues & eigenspace dimensions, so sv(T) = sv(T^{∗}).');
    });
    s.step('7F.30 Suppose T = S R with S unitary (S<sup>∗</sup> S = I) and R positive (so R<sup>∗</sup> = R):', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 1.2 });
      F.say(t, n, 'T^{∗} T = (S R)^{∗} (S R) = R^{∗} (S^{∗} S) R = R I R = R^{2}; since R is positive, 7.39 forces R = √(T^{∗} T).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7F.31
  (function () {
    if (!document.getElementById('s-7f31-normal-simultaneous-diagonal-polar')) return;
    const s = new Scene('#s-7f31-normal-simultaneous-diagonal-polar');
    F.title(s, 'Exercise 7F.31: for complex normal T, both polar factors are diagonal in one ONB');
    // Normal T on C^3 with Te_k = lam_k e_k: lam = 1.2 + 1.6i, -1.5, 0.
    const P = plane({ x: 36, y: 80, w: 392, h: 360, xr: [-2.1, 2.9], yr: [-2.05, 2.15], ticks: { x: [-2] } });
    const lam = [[1.2, 1.6], [-1.5, 0], [0, 0]];
    const L = F.layer(s, (ctx, p) => {
      fade(ctx, 1, () => {
        panel(ctx, 22, 50, 420, 422, { title: 'eigenvalues λ_{k} = c_{k}|λ_{k}| in C', color: K.e });
        P.draw(ctx);
        const A = (x, y) => [P.X(x), P.Y(y)];
        tx(ctx, 'Re', P.x + P.w - 6, P.Y(0) - 12, { size: 13.5, color: C.GREY_B, align: 'right' });
        tx(ctx, 'Im', P.X(0) + 8, P.y + 10, { size: 13.5, color: C.GREY_B, align: 'left' });
        circ(ctx, ...A(0, 0), P.k, K.s, { dash: [5, 4], width: 1.4 });
        // conj(lam_1), the eigenvalue of T^* on e_1
        fade(ctx, p.a * (1 - 0.6 * p.c), () => {
          seg(ctx, ...A(1.2, 1.6), ...A(1.2, -1.6), K.phi, { width: 1.2, dash: [3, 4] });
          dot(ctx, ...A(1.2, -1.6), K.phi, 5.5);
          tx(ctx, 'conj(λ_{1}) = 1.2 - 1.6i', A(1.2, -1.6)[0] - 2, A(1.2, -1.6)[1] + 20, { size: 13.5, color: K.phi });
          tx(ctx, 'λ_{1} conj(λ_{1}) = |λ_{1}|^{2} = 4', A(1.2, -1.6)[0] - 2, A(1.2, -1.6)[1] + 40, { size: 13.5, color: K.phi });
        });
        // the moduli on the positive real axis
        fade(ctx, p.r, () => {
          dot(ctx, ...A(2, 0), K.s, 6); dot(ctx, ...A(1.5, 0), K.s, 6);
          tx(ctx, '|λ_{1}| = 2', A(2, 0)[0] + 8, A(2, 0)[1] + 18, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, '|λ_{2}| = 1.5', A(1.5, 0)[0], A(1.5, 0)[1] + 20, { size: 13.5, color: K.s, align: 'center' });
        });
        // the phases on the unit circle
        fade(ctx, p.c, () => {
          seg(ctx, ...A(0, 0), ...A(1.2, 1.6), K.T, { width: 1.4, dash: [5, 4] });
          [[0.6, 0.8], [-1, 0], [1, 0]].forEach(([x, y], i) => {
            ctx.save(); ctx.translate(...A(x, y)); ctx.rotate(PI / 4);
            ctx.fillStyle = K.T; ctx.fillRect(-5, -5, 10, 10); ctx.restore();
            const lb = ['c_{1} = 0.6 + 0.8i', 'c_{2} = -1', 'c_{3} = 1'][i];
            const off = [[12, 4, 'left'], [8, -14, 'left'], [-8, 18, 'right']][i];
            tx(ctx, lb, A(x, y)[0] + off[0], A(x, y)[1] + off[1], { size: 13.5, color: K.T, align: off[2] });
          });
        });
        // rotating each modulus by its phase lands on lam_k
        fade(ctx, p.m, () => {
          arcArrow(ctx, ...A(0, 0), 2 * P.k, 0.04, Math.atan2(1.6, 1.2) - 0.05, K.hi, { u: p.m, width: 2 });
          arcArrow(ctx, ...A(0, 0), 1.5 * P.k, 0.04, PI - 0.05, K.hi, { u: p.m, width: 2 });
        });
        lam.forEach(([x, y], i) => {
          dot(ctx, ...A(x, y), K.e, 6.5);
        });
        tx(ctx, 'λ_{1} = 1.2 + 1.6i', A(1.2, 1.6)[0] - 10, A(1.2, 1.6)[1] - 12, { size: 14, color: K.e, align: 'right' });
        tx(ctx, 'λ_{2} = -1.5', A(-1.5, 0)[0] - 4, A(-1.5, 0)[1] + 34, { size: 14, color: K.e, align: 'center' });
        tx(ctx, 'λ_{3} = 0', A(0, 0)[0] - 8, A(0, 0)[1] + 16, { size: 14, color: K.e, align: 'right' });
      });
      // ---- the table of diagonal entries in the ONB e_1, e_2, e_3
      panel(ctx, 450, 50, 488, 422, { title: 'diagonal entries in the ONB e_{1}, e_{2}, e_{3}', color: K.v });
      const cx = 652, cw = 86, gap = 8, ch = 34;
      ['e_{1}', 'e_{2}', 'e_{3}'].forEach((h, i) => tx(ctx, h, cx + i * (cw + gap) + cw / 2, 90, { size: 15, color: K.v }));
      const rows = [
        { lab: 'M(T): λ_{k}', vals: ['1.2 + 1.6i', '-1.5', '0'], col: K.e, a: 1 },
        { lab: 'M(T^{*}T): |λ_{k}|^{2}', vals: ['4', '2.25', '0'], col: K.phi, a: 0.25 + 0.75 * p.a },
        { lab: 'M(√(T^{*}T)): |λ_{k}|', vals: ['2', '1.5', '0'], col: K.s, a: p.r },
        { lab: 'c_{k} (|c_{k}| = 1)', vals: ['0.6 + 0.8i', '-1', '1'], col: K.T, a: p.c },
        { lab: 'M(S): c_{k}', vals: ['0.6 + 0.8i', '-1', '1'], col: K.T, a: p.s },
        { lab: 'c_{k}|λ_{k}| = λ_{k}', vals: ['1.2 + 1.6i', '-1.5', '0'], col: K.hi, a: p.m },
      ];
      rows.forEach((r, i) => {
        const y = 106 + i * 46;
        fade(ctx, r.a, () => {
          tx(ctx, r.lab, cx - 12, y + ch / 2 + 1, { size: 14, color: r.col, align: 'right' });
          slots(ctx, cx, y, r.vals, { cw, ch, gap, size: 14.5, color: r.col, textColor: () => C.WHITE, fill: r.col });
        });
      });
      fade(ctx, p.c * (1 - p.s), () => box(ctx, cx + 2 * (cw + gap) - 3, 106 + 3 * 46 - 3, cw + 6, ch + 6, K.hi));
      fade(ctx, p.c * (1 - p.s), () => tx(ctx, 'λ_{3} = 0, so c_{3} = 1 by the convention', 694, 400, { size: 13.5, color: K.hi }));
      fade(ctx, p.s * (1 - p.m), () => {
        tx(ctx, 'all off-diagonal entries are 0: S and √(T^{*}T)', 694, 400, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'are diagonal; |c_{k}| = 1 makes S unitary (7.55)', 694, 422, { size: 13.5, color: K.T });
      });
      fade(ctx, p.m, () => {
        tx(ctx, 'S√(T^{*}T)e_{k} = c_{k}|λ_{k}|e_{k} = λ_{k}e_{k} = Te_{k}', 694, 400, { size: 13.5, color: K.hi });
        tx(ctx, 'for k = 1, 2, 3, so T = S√(T^{*}T)', 694, 422, { size: 13.5, color: K.hi });
      });
      fade(ctx, 1 - p.c, () => tx(ctx, 'T^{*}e_{k} = conj(λ_{k})e_{k} (7.21e), so T^{*}Te_{k} = |λ_{k}|^{2}e_{k}', 694, 400, { size: 13.5, color: K.phi }));
      fade(ctx, p.r * (1 - p.c), () => tx(ctx, 'Re_{k} = |λ_{k}|e_{k} ≥ 0 and R^{2} = T^{*}T, so R = √(T^{*}T)', 694, 424, { size: 13.5, color: K.s }));
    }, { a: 1, r: 0, c: 0, s: 0, m: 0 });
    const n = F.note(s, 'By 7.21(e), T^{∗} e_{k} = conj(λ_{k}) e_{k}, so (T^{∗} T) e_{k} = |λ_{k}|^{2} e_{k} for every k.');
    s.step('7F.31 Assume F = C and T ∈ L(V) is normal: by Complex Spectral Theorem (7.31), pick ONB e<sub>1</sub>, …, e<sub>n</sub> with Te<sub>k</sub> = λ<sub>k</sub> e<sub>k</sub>.', t => {
      F.say(t, n, 'By 7.21(e), T^{∗} e_{k} = conj(λ_{k}) e_{k}, so (T^{∗} T) e_{k} = |λ_{k}|^{2} e_{k} for every k.');
    });
    s.step('7F.31 The diagonal operator R e<sub>k</sub> = |λ<sub>k</sub>| e<sub>k</sub> is positive and satisfies R<sup>2</sup> = T<sup>∗</sup> T, so R = √(T<sup>∗</sup> T) by 7.39.', t => {
      t.to(L, { r: 1 }, { dur: 1.2 });
      F.say(t, n, 'In particular, M(√(T^{∗} T), (e_{1}, …, e_{n})) = diag(|λ_{1}|, …, |λ_{n}|) is diagonal.');
    });
    s.step('7F.31 For each k = 1, …, n, define c<sub>k</sub> = λ<sub>k</sub> / |λ<sub>k</sub>| if λ<sub>k</sub> ≠ 0, and c<sub>k</sub> = 1 if λ<sub>k</sub> = 0.', t => {
      t.to(L, { c: 1 }, { dur: 1.2 });
      F.say(t, n, 'Note |c_{k}| = 1 and c_{k} |λ_{k}| = λ_{k} in both cases (λ_{k} ≠ 0 and λ_{k} = 0).');
    });
    s.step('7F.31 Define S ∈ L(V) on the ONB e<sub>1</sub>, …, e<sub>n</sub> by Se<sub>k</sub> = c<sub>k</sub> e<sub>k</sub> for k = 1, …, n:', t => {
      t.to(L, { s: 1 }, { dur: 1.2 });
      F.say(t, n, 'M(S, (e_{1}, …, e_{n})) = diag(c_{1}, …, c_{n}) is diagonal, and every eigenvalue c_{k} has |c_{k}| = 1, so S is unitary (7.55).');
    });
    s.step('7F.31 Finally, for every k = 1, …, n: S(√(T<sup>∗</sup> T) e<sub>k</sub>) = S(|λ<sub>k</sub>| e<sub>k</sub>) = c<sub>k</sub> |λ<sub>k</sub>| e<sub>k</sub> = λ<sub>k</sub> e<sub>k</sub> = Te<sub>k</sub>.', t => {
      t.to(L, { m: 1 }, { dur: 1.6 });
      F.say(t, n, 'Thus T = S √(T^{∗} T) with S unitary and both S and √(T^{∗} T) diagonal in the same ONB e_{1}, …, e_{n}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7F.32
  (function () {
    if (!document.getElementById('s-7f32-ellipsoid-preimage-of-range-unit-ball')) return;
    const s = new Scene('#s-7f32-ellipsoid-preimage-of-range-unit-ball');
    F.title(s, 'Exercise 7F.32: T maps the ellipsoid E(e_{1}/s_{1}, .., e_{m}/s_{m}) onto the unit ball of range T');
    // T: R^3 -> R^2, Tv = 2<v, e_1>f_1 + 1<v, e_2>f_2, e_k standard, f_1 = (0.6, 0.8), f_2 = (-0.8, 0.6).
    const O3 = [270, 262], k3 = 128;
    const pr = (x, y, z) => [O3[0] + k3 * (y - 0.36 * x), O3[1] - k3 * (z - 0.46 * x)];
    const PW = plane({ x: 556, y: 82, w: 356, h: 262, xr: [-1.32, 1.32], yr: [-1.32, 1.32] });
    const f1 = [0.6, 0.8], f2 = [-0.8, 0.6];
    const L = F.layer(s, (ctx, p) => {
      // ---- V = R^3
      panel(ctx, 22, 50, 500, 422, { title: 'V = R^{3}', color: K.v });
      const q = 1.35;
      poly(ctx, [pr(q, -q, 0), pr(q, q, 0), pr(-q, q, 0), pr(-q, -q, 0)], K.U, { fa: 0.05 + 0.12 * p.U, width: 1 + 0.8 * p.U });
      fade(ctx, 0.35 + 0.65 * p.U, () => {
        seg(ctx, ...pr(0, 0, -0.75), ...pr(0, 0, 1.3), K.bad, { width: 2.4, dash: [7, 4] });
        tx(ctx, 'null T = span(e_{3})', pr(0, 0, 1.3)[0] + 10, pr(0, 0, 1.3)[1] + 4, { size: 13.5, color: K.bad, align: 'left' });
        tx(ctx, 'U = (null T)^{⊥}', pr(-q, q, 0)[0] - 4, pr(-q, q, 0)[1] - 12, { size: 14, color: K.U, align: 'right' });
      });
      // the ellipse E = {4u_1^2 + u_2^2 < 1} in U
      fade(ctx, p.E, () => {
        ctx.save(); ctx.beginPath();
        for (let i = 0; i <= 120; i++) {
          const t = 2 * PI * i / 120, [X, Y] = pr(0.5 * Math.cos(t), Math.sin(t), 0);
          i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
        }
        ctx.closePath(); ctx.save(); ctx.globalAlpha *= 0.22; ctx.fillStyle = K.v; ctx.fill(); ctx.restore();
        ctx.strokeStyle = K.v; ctx.lineWidth = 2.4; ctx.stroke(); ctx.restore();
        tx(ctx, 'E', pr(-0.4, -0.75, 0)[0] - 10, pr(-0.4, -0.75, 0)[1] + 8, { size: 16, color: K.v, bold: true });
        dot(ctx, ...pr(0.5, 0, 0), K.e, 5); dot(ctx, ...pr(0, 1, 0), K.e, 5);
        tx(ctx, 'e_{1}/s_{1}', pr(0.5, 0, 0)[0] + 6, pr(0.5, 0, 0)[1] + 16, { size: 13.5, color: K.e, align: 'left' });
        tx(ctx, 'e_{2}/s_{2}', pr(0, 1, 0)[0] + 4, pr(0, 1, 0)[1] + 18, { size: 13.5, color: K.e, align: 'left' });
      });
      vec(ctx, ...pr(0, 0, 0), ...pr(1, 0, 0), K.v, { width: 2.8 });
      vec(ctx, ...pr(0, 0, 0), ...pr(0, 1, 0), K.v, { width: 2.8 });
      vec(ctx, ...pr(0, 0, 0), ...pr(0, 0, 1), K.v, { width: 2.8 });
      tx(ctx, 'e_{1}', pr(1, 0, 0)[0] - 10, pr(1, 0, 0)[1] + 8, { size: 15, color: K.v, align: 'right' });
      tx(ctx, 'e_{2}', pr(0, 1, 0)[0] + 6, pr(0, 1, 0)[1] - 12, { size: 15, color: K.v, align: 'left' });
      tx(ctx, 'e_{3}', pr(0, 0, 1)[0] - 10, pr(0, 0, 1)[1], { size: 15, color: K.v, align: 'right' });
      // v = (0.3, 0.5, 0.7) and its component u = (0.3, 0.5, 0) in U
      fade(ctx, 1 - 0.7 * p.w, () => {
        fade(ctx, 1 - p.E, () => {
          dot(ctx, ...pr(0.3, 0.5, 0.7), K.v, 5);
          tx(ctx, 'v', pr(0.3, 0.5, 0.7)[0] + 8, pr(0.3, 0.5, 0.7)[1] - 6, { size: 15, color: K.v, align: 'left' });
          fade(ctx, p.U, () => seg(ctx, ...pr(0.3, 0.5, 0.7), ...pr(0.3, 0.5, 0), K.bad, { width: 1.6, dash: [4, 3] }));
        });
        fade(ctx, p.U, () => {
          dot(ctx, ...pr(0.3, 0.5, 0), K.hi, 5.5);
          tx(ctx, 'u', pr(0.3, 0.5, 0)[0] + 8, pr(0.3, 0.5, 0)[1] + 12, { size: 15, color: K.hi, align: 'left' });
        });
      });
      fade(ctx, p.w, () => {
        dot(ctx, ...pr(-0.25, 0.6, 0), K.hi, 5.5);
        tx(ctx, 'u\'', pr(-0.25, 0.6, 0)[0] + 8, pr(-0.25, 0.6, 0)[1] - 10, { size: 15, color: K.hi, align: 'left' });
      });
      tx(ctx, 's_{1} = 2 ≥ s_{2} = 1 > 0 (m = 2),  e_{1}, e_{2} ONB of U', 272, 394, { size: 13.5, color: K.e });
      fade(ctx, (0.3 + 0.7 * p.U) * (1 - p.E), () => tx(ctx, 'Tv = Tu: the e_{3} part of v lies in null T', 272, 418, { size: 13.5, color: K.bad }));
      fade(ctx, p.E * (1 - p.w), () => {
        tx(ctx, 'E = {u ∈ U : 4|⟨u, e_{1}⟩|^{2} + |⟨u, e_{2}⟩|^{2} < 1}', 272, 418, { size: 13.5, color: K.v });
        fade(ctx, p.T, () => tx(ctx, 'u = (0.3, 0.5, 0):  4(0.09) + 0.25 = 0.61 < 1', 272, 442, { size: 13.5, color: K.hi }));
      });
      fade(ctx, p.w, () => {
        tx(ctx, 'u\' = (-0.5/2)e_{1} + (0.6/1)e_{2} = (-0.25, 0.6, 0)', 272, 418, { size: 13.5, color: K.hi });
        tx(ctx, '4(0.0625) + 0.36 = 0.61 < 1, so u\' ∈ E', 272, 442, { size: 13.5, color: K.v });
      });
      // the map T between the panels
      vec(ctx, 500, 214, 552, 214, K.T, { width: 2.6 });
      tx(ctx, 'T', 526, 200, { size: 16, color: K.T, bold: true });
      fade(ctx, p.w, () => {
        vec(ctx, 552, 244, 500, 244, K.hi, { width: 2.2, dash: [5, 3] });
        tx(ctx, 'u\'', 526, 262, { size: 14, color: K.hi });
      });
      // ---- W = range T = R^2
      panel(ctx, 530, 50, 408, 422, { title: 'W = range T = R^{2}', color: K.w });
      PW.draw(ctx);
      const B = (x, y) => [PW.X(x), PW.Y(y)];
      circ(ctx, ...B(0, 0), PW.k, K.s, { dash: [6, 4], width: 1.6, fill: K.w, fa: 0.05 + 0.2 * p.T });
      tx(ctx, 'B_{1}(range T)', B(0.72, -0.98)[0] + 6, B(0.72, -0.98)[1] + 8, { size: 13.5, color: K.s, align: 'left' });
      fade(ctx, p.T, () => {
        tx(ctx, 'T(E)', B(-0.62, -0.62)[0], B(-0.62, -0.62)[1], { size: 16, color: K.w, bold: true });
        dot(ctx, ...B(...f1), K.e, 5); dot(ctx, ...B(...f2), K.e, 5);
      });
      vec(ctx, ...B(0, 0), ...B(...f1), K.w, { width: 2.8 });
      vec(ctx, ...B(0, 0), ...B(...f2), K.w, { width: 2.8 });
      tx(ctx, p.T > 0.5 ? 'f_{1} = T(e_{1}/s_{1})' : 'f_{1}', B(...f1)[0] + 8, B(...f1)[1] + 2, { size: 14, color: K.w, align: 'left' });
      tx(ctx, p.T > 0.5 ? 'f_{2} = T(e_{2}/s_{2})' : 'f_{2}', B(...f2)[0] - 8, B(...f2)[1] - 10, { size: 14, color: K.w, align: 'right' });
      fade(ctx, 1 - 0.7 * p.w, () => {
        dot(ctx, ...B(-0.04, 0.78), K.hi, 5.5);
        tx(ctx, p.U > 0.5 ? 'Tu = Tv' : 'Tv', B(-0.04, 0.78)[0] - 8, B(-0.04, 0.78)[1] - 10, { size: 14, color: K.hi, align: 'right' });
      });
      fade(ctx, p.w, () => {
        dot(ctx, ...B(-0.78, -0.04), K.hi, 5.5);
        tx(ctx, 'w = Tu\'', B(-0.78, -0.04)[0] + 8, B(-0.78, -0.04)[1] + 16, { size: 14, color: K.hi, align: 'left' });
      });
      tx(ctx, 'f_{1} = (0.6, 0.8), f_{2} = (-0.8, 0.6): ONB of range T', 734, 370, { size: 13.5, color: K.w });
      fade(ctx, (0.3 + 0.7 * p.T) * (1 - p.w), () => {
        tx(ctx, 'Tu = 2(0.3)f_{1} + 1(0.5)f_{2} = (-0.04, 0.78)', 734, 396, { size: 13.5, color: K.hi });
        tx(ctx, '‖Tu‖^{2} = 0.36 + 0.25 = 0.61 < 1', 734, 420, { size: 13.5, color: K.s });
      });
      fade(ctx, p.w, () => {
        tx(ctx, 'w = -0.5f_{1} + 0.6f_{2} = (-0.78, -0.04)', 734, 396, { size: 13.5, color: K.hi });
        tx(ctx, '‖w‖^{2} = 0.25 + 0.36 = 0.61 < 1', 734, 420, { size: 13.5, color: K.s });
        tx(ctx, 'every w in the ball is hit: T(E) = B_{1}(range T)', 734, 446, { size: 13.5, color: K.w });
      });
    }, { U: 0, E: 0, T: 0, w: 0 });
    const n = F.note(s, '');
    s.step('7F.32 Let T ∈ L(V, W), T ≠ 0, have positive singular values s<sub>1</sub> ≥ ⋯ ≥ s<sub>m</sub> &gt; 0, and SVD orthonormal lists e<sub>1</sub>, …, e<sub>m</sub> ∈ V and f<sub>1</sub>, …, f<sub>m</sub> ∈ W with Tv = s<sub>1</sub> ⟨v, e<sub>1</sub>⟩ f<sub>1</sub> + ⋯ + s<sub>m</sub> ⟨v, e<sub>m</sub>⟩ f<sub>m</sub> for all v ∈ V.', t => {
      F.say(t, n, '');
    });
    s.step('7F.32 By Exercise 7E.8(a)-(b), e<sub>1</sub>, …, e<sub>m</sub> is an ONB of U = (null T)<sup>⊥</sup> and f<sub>1</sub>, …, f<sub>m</sub> is an ONB of range T.', t => {
      t.to(L, { U: 1 }, { dur: 1.2 });
      F.say(t, n, 'Take the inner product space U = (null T)^{⊥} (subspace of V): e_{1}, …, e_{m} is an ONB of U, so dim U = m.');
    });
    s.step('7F.32 By Definition 7.95 applied inside U = (null T)<sup>⊥</sup>, the ellipsoid with principal axes e<sub>1</sub>/s<sub>1</sub>, …, e<sub>m</sub>/s<sub>m</sub> is E = E(e<sub>1</sub>/s<sub>1</sub>, …, e<sub>m</sub>/s<sub>m</sub>) = {u ∈ (null T)<sup>⊥</sup> : Σ<sub>k=1</sub><sup>m</sup> s<sub>k</sub><sup>2</sup> |⟨u, e<sub>k</sub>⟩|<sup>2</sup> &lt; 1}.', t => {
      t.to(L, { E: 1 }, { dur: 1.2 });
      F.say(t, n, '');
    });
    s.step('7F.32 For any u ∈ E, Tu in range T satisfies ‖Tu‖<sup>2</sup> = Σ<sub>k=1</sub><sup>m</sup> s<sub>k</sub><sup>2</sup> |⟨u, e<sub>k</sub>⟩|<sup>2</sup> &lt; 1.', t => {
      t.to(L, { T: 1 }, { dur: 1.2 });
      F.say(t, n, 'Thus T(E) is contained in B_{1}(range T) = {w ∈ range T : ‖w‖ < 1}.');
    });
    s.step('7F.32 Conversely, for any w ∈ range T with ‖w‖ &lt; 1, write w = Σ<sub>k=1</sub><sup>m</sup> ⟨w,f<sub>k</sub>⟩ f<sub>k</sub> (ONB of range T).', t => {
      t.to(L, { w: 1 }, { dur: 1.2 });
      F.say(t, n, 'Set u = Σ_{k=1}^{m} (⟨w,f_{k}⟩/s_{k}) e_{k} ∈ U: sum s_{k}^{2} |⟨u,e_{k}⟩|^{2} = sum |⟨w,f_{k}⟩|^{2} = ‖w‖^{2} < 1 and Tu = w.');
    });
    s.done();
  })();
})();
