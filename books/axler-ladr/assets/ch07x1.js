/* Axler, Linear Algebra Done Right 4e, ch07x1 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, slots, matrix, fade, lerp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, polynomial orange, adjoint/functional maroon,
  // null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, a: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // The whole line through the origin of plane P in direction (dx, dy), clipped to P.
  function lineP(ctx, P, dx, dy, color, o = {}) {
    clipP(ctx, P, () => seg(ctx, P.X(-20 * dx), P.Y(-20 * dy), P.X(20 * dx), P.Y(20 * dy), color, o));
  }
  // A circle (stage units); o: { fill, fa, dash, width }.
  function circ(ctx, x, y, r, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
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
  // A circular arc arrow around (x, y) of radius r from stage angle a0 to a1 (canvas orientation).
  function arcArrow(ctx, x, y, r, a0, a1, color, o = {}) {
    const u = o.u ?? 1;
    if (u <= 0.001) return;
    const a2 = a0 + (a1 - a0) * u;
    ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = o.width ?? 2;
    ctx.beginPath(); ctx.arc(x, y, r, a0, a2, a2 < a0); ctx.stroke();
    const ex = x + r * Math.cos(a2), ey = y + r * Math.sin(a2), dir = a2 > a0 ? 1 : -1;
    const tang = a2 + dir * Math.PI / 2, h = 9;
    ctx.beginPath(); ctx.moveTo(ex, ey);
    ctx.lineTo(ex - h * Math.cos(tang - 0.42), ey - h * Math.sin(tang - 0.42));
    ctx.lineTo(ex - h * Math.cos(tang + 0.42), ey - h * Math.sin(tang + 0.42));
    ctx.closePath(); ctx.fill(); ctx.restore();
  }
  // Text that starts at x (left aligned); returns its width.
  const txl = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ align: 'left' }, o));

  // ---------------------------------------------------------------- Scene 1: 7A.1-7A.4
  (function () {
    if (!document.getElementById('s-7a1-7a4-shift-zero-eigs-invariance')) return;
    const s = new Scene('#s-7a1-7a4-shift-zero-eigs-invariance');
    F.title(s, 'Exercises 7A.1-7A.4: the shift adjoint, T^{*}T = 0, conjugate eigenvalues, invariant U^{⊥}');
    // 7A.2: T(x, y) = (x + y, y), v = (1, 1)
    const PB = plane({ x: 34, y: 266, w: 158, h: 186, xr: [-0.5, 3.1], yr: [-0.5, 3.4], ticks: { x: [1, 2], y: [1, 2, 3] } });
    // 7A.3: T = [2 1; 0 3], lambda = 2
    const PC = plane({ x: 350, y: 262, w: 136, h: 124, xr: [-1.6, 1.8], yr: [-1.6, 1.8] });
    const PZ = plane({ x: 498, y: 262, w: 134, h: 124, xr: [-0.7, 2.7], yr: [-1.7, 1.7], grid: false });
    // 7A.4: the same T, U = x-axis
    const PD = plane({ x: 654, y: 268, w: 136, h: 184, xr: [-0.6, 3.0], yr: [-0.6, 3.6] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7A.1: n = 4, z = (1, 2, 3, 4), w = (5, 6, 7, 8)
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 912, 176, { color: K.a });
        const cw = 40, ch = 26, g = 8, cx = (x0, i) => x0 + i * (cw + g) + cw / 2;
        const block = (x0, top, mid, bot, colTop, colMid, colBot, labs, shift, prods, total, map) => {
          slots(ctx, x0, 64, top, { cw, ch, gap: g, color: colTop, textColor: colTop, size: 15 });
          slots(ctx, x0, 110, mid, { cw, ch, gap: g, color: colMid, textColor: colMid, size: 15 });
          slots(ctx, x0, 150, bot, { cw, ch, gap: g, color: colBot, textColor: colBot, size: 15 });
          tx(ctx, labs[0], x0 - 12, 77, { size: 15, color: colTop, align: 'right' });
          tx(ctx, labs[1], x0 - 12, 123, { size: 15, color: colMid, align: 'right' });
          tx(ctx, labs[2], x0 - 12, 163, { size: 15, color: colBot, align: 'right' });
          for (let i = 0; i < 4; i++) {
            const j = i + shift;
            if (j >= 0 && j < 4) vec(ctx, cx(x0, i), 91, cx(x0, j), 109, K.T, { width: 1.8, head: 7 });
          }
          tx(ctx, map, x0 + 4 * (cw + g) + 6, 100, { size: 14, color: K.T, align: 'left' });
          prods.forEach((v, i) => {
            tx(ctx, v, cx(x0, i), 200, { size: 15, color: K.s });
            tx(ctx, i < 3 ? '+' : '=', cx(x0, i) + (cw + g) / 2, 200, { size: 15, color: C.GREY_B });
          });
          tx(ctx, total, x0 + 4 * (cw + g) + 6, 200, { size: 15, color: K.s, align: 'left', bold: true });
          for (let i = 0; i < 4; i++) seg(ctx, cx(x0, i), 177, cx(x0, i), 187, C.GREY_C, { width: 1.2, dash: [2, 2] });
        };
        block(110, ['1', '2', '3', '4'], ['0', '1', '2', '3'], ['5', '6', '7', '8'], K.v, K.w, C.GREY_A,
          ['z', 'Tz', 'w'], 1, ['0', '6', '14', '24'], '44 = ⟨Tz, w⟩', 'T shifts right');
        block(580, ['5', '6', '7', '8'], ['6', '7', '8', '0'], ['1', '2', '3', '4'], C.GREY_A, K.a, K.v,
          ['w', 'T^{*}w', 'z'], -1, ['6', '14', '24', '0'], '44 = ⟨z, T^{*}w⟩', 'T^{*} shifts left');
        seg(ctx, 480, 62, 480, 214, C.GREY_D, { width: 1.2, dash: [4, 4] });
      });
      // ---- 7A.2
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 24, 236, 312, 236, { title: '7A.2  ⟨T^{*}Tv, v⟩ = ‖Tv‖^{2}', color: K.s });
        PB.draw(ctx);
        const A = (x, y) => [PB.X(x), PB.Y(y)];
        lineP(ctx, PB, 1, 1, C.GREY_C, { width: 1.2, dash: [4, 4] });
        seg(ctx, ...A(2, 3), ...A(2.5, 2.5), K.hi, { width: 1.5, dash: [4, 3] });
        ra(ctx, ...A(2.5, 2.5), ...A(2, 3), ...A(0, 0), K.hi, 7);
        seg(ctx, ...A(0, 0), ...A(2.5, 2.5), K.s, { width: 4 });
        vec(ctx, ...A(0, 0), ...A(2, 3), K.a, { width: 2.6 });
        vec(ctx, ...A(0, 0), ...A(2, 1), K.w, { width: 2.6 });
        vec(ctx, ...A(0, 0), ...A(1, 1), K.v, { width: 3 });
        tx(ctx, 'v', A(1, 1)[0] - 10, A(1, 1)[1] - 6, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'Tv', A(2, 1)[0] + 6, A(2, 1)[1] + 6, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'T^{*}Tv', A(2, 3)[0] - 6, A(2, 3)[1] - 8, { size: 14.5, color: K.a, align: 'right' });
        const cx = 268;
        tx(ctx, 'T =', 220, 290, { size: 14.5, color: K.T });
        matrix(ctx, 238, 270, [['1', '1'], ['0', '1']], { cw: 24, ch: 20, size: 14, color: () => K.T });
        tx(ctx, 'v = (1, 1)', cx, 334, { size: 14, color: K.v });
        tx(ctx, 'Tv = (2, 1)', cx, 356, { size: 14, color: K.w });
        tx(ctx, 'T^{*}Tv = (2, 3)', cx, 378, { size: 14, color: K.a });
        tx(ctx, '⟨T^{*}Tv, v⟩ = 2 + 3', cx, 402, { size: 14 });
        tx(ctx, '= 5 = 4 + 1 = ‖Tv‖^{2}', cx, 424, { size: 14, color: K.s });
        fade(ctx, p.eB, () => tx(ctx, 'T^{*}T = 0 ⇒ Tv = 0 ⇒ T = 0', 180, 456, { size: 14, color: K.bad, bold: true }));
      });
      // ---- 7A.3
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 344, 236, 296, 236, { title: '7A.3  eig T^{*} = conj(eig T)', color: K.e });
        PC.draw(ctx);
        const A = (x, y) => [PC.X(x), PC.Y(y)];
        lineP(ctx, PC, 1, 1, K.w, { width: 2.6 });
        lineP(ctx, PC, 1, -1, K.a, { width: 2.6 });
        ra(ctx, ...A(0, 0), ...A(1, 1), ...A(1, -1), K.hi, 9);
        vec(ctx, ...A(0, 0), ...A(1.2, -1.2), K.a, { width: 2, dash: [5, 4] });
        vec(ctx, ...A(0, 0), ...A(0.6, -0.6), K.a, { width: 3.2 });
        tx(ctx, 'x', A(0.6, -0.6)[0] + 8, A(0.6, -0.6)[1] - 8, { size: 14.5, color: K.a, align: 'left' });
        tx(ctx, 'T^{*}x = 2x', A(1.0, -1.38)[0], A(1.0, -1.38)[1], { size: 13.5, color: K.a, align: 'right' });
        // complex plane for T = [i 1; 0 2]
        PZ.draw(ctx);
        const Z = (x, y) => [PZ.X(x), PZ.Y(y)];
        seg(ctx, ...Z(0, 1), ...Z(0, -1), C.GREY_B, { width: 1.2, dash: [3, 3] });
        dot(ctx, ...Z(0, 1), K.e, 5.5); dot(ctx, ...Z(2, 0), K.e, 5.5);
        dot(ctx, ...Z(0, -1), K.a, 6.5, { hollow: true }); dot(ctx, ...Z(2, 0), K.a, 8.5, { hollow: true });
        tx(ctx, 'i', Z(0, 1)[0] + 9, Z(0, 1)[1], { size: 14.5, color: K.e, align: 'left' });
        tx(ctx, '-i', Z(0, -1)[0] + 10, Z(0, -1)[1], { size: 14.5, color: K.a, align: 'left' });
        tx(ctx, '2', Z(2, 0)[0], Z(2, 0)[1] - 16, { size: 14.5, color: K.e });
        tx(ctx, 'C', PZ.x + PZ.w - 4, PZ.y + 10, { size: 14, color: C.GREY_B, align: 'right' });
        tx(ctx, 'T = [2, 1; 0, 3],  λ = 2', 418, 398, { size: 13.5, color: K.T });
        tx(ctx, 'T = [i, 1; 0, 2]', 565, 398, { size: 13.5, color: K.T });
        tx(ctx, 'range(T - 2I) = span((1, 1))', 492, 420, { size: 13.5, color: K.w });
        tx(ctx, 'its ⊥ is null(T^{*} - 2I) = span((1, -1))', 492, 441, { size: 13.5, color: K.a });
        tx(ctx, 'over C:  eig T = {i, 2},  eig T^{*} = {-i, 2}', 492, 462, { size: 13.5, color: K.e });
      });
      // ---- 7A.4
      fade(ctx, 0.55 + 0.45 * p.eD, () => {
        panel(ctx, 648, 236, 288, 236, { title: '7A.4  T-invariant U, T^{*}-invariant U^{⊥}', color: K.U });
        PD.draw(ctx);
        const A = (x, y) => [PD.X(x), PD.Y(y)];
        seg(ctx, PD.x, PD.Y(0), PD.x + PD.w, PD.Y(0), K.U, { width: 4 });
        seg(ctx, PD.X(0), PD.y, PD.X(0), PD.y + PD.h, K.U, { width: 3, dash: [7, 4] });
        tx(ctx, 'U', PD.x + PD.w - 4, PD.Y(0) + 14, { size: 15, color: K.U, align: 'right' });
        tx(ctx, 'U^{⊥}', PD.X(0) - 6, PD.y + 10, { size: 15, color: K.U, align: 'right' });
        ra(ctx, ...A(0, 0), ...A(1, 0), ...A(0, 1), K.hi, 9);
        fade(ctx, p.d5, () => {
          vec(ctx, ...A(0, 0), ...A(1, 3), K.bad, { width: 2, dash: [5, 4] });
          tx(ctx, 'Tw', A(1, 3)[0] + 6, A(1, 3)[1] + 12, { size: 14, color: K.bad, align: 'left' });
          vec(ctx, ...A(0, 0), ...A(0, 3), K.a, { width: 3.4 });
          tx(ctx, 'T^{*}w', A(0, 3)[0] + 6, A(0, 3)[1] - 12, { size: 14.5, color: K.a, align: 'left' });
        });
        vec(ctx, ...A(0, 0), ...A(2, 0), K.w, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3.4 });
        vec(ctx, ...A(0, 0), ...A(0, 1), C.GREY_A, { width: 3 });
        tx(ctx, 'u', A(0.7, 0)[0], A(0, 0)[1] - 12, { size: 15, color: K.v });
        tx(ctx, 'Tu', A(1.8, 0)[0], A(0, 0)[1] - 12, { size: 15, color: K.w });
        tx(ctx, 'w', A(0, 1)[0] + 8, A(0, 1)[1] + 6, { size: 15, color: C.GREY_A, align: 'left' });
        const cx = 864;
        tx(ctx, 'T =', 836, 286, { size: 14, color: K.T });
        matrix(ctx, 852, 268, [['2', '1'], ['0', '3']], { cw: 24, ch: 19, size: 13.5, color: () => K.T });
        tx(ctx, 'Tu = (2, 0) ∈ U', cx, 330, { size: 13.5, color: K.w });
        tx(ctx, '⟨Tu, w⟩ = 0', cx, 352, { size: 13.5, color: K.s });
        fade(ctx, p.d5, () => {
          tx(ctx, 'T^{*} = [2, 0; 1, 3]', cx, 380, { size: 13.5, color: K.a });
          tx(ctx, 'T^{*}w = (0, 3) ∈ U^{⊥}', cx, 402, { size: 13.5, color: K.a });
          tx(ctx, '⟨u, T^{*}w⟩ = 0', cx, 424, { size: 13.5, color: K.s });
          tx(ctx, 'Tw = (1, 3) ∉ U^{⊥}', cx, 450, { size: 13.5, color: K.bad });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, eD: 0, d5: 0 });
    const n = F.note(s, 'Rewrite as ⟨(z_{1}, …, z_{n}), (w_{2}, …, w_{n}, 0)⟩, so T^{∗}(w_{1}, …, w_{n}) = (w_{2}, …, w_{n}, 0).');
    s.step('7A.1 Compute ⟨T(z<sub>1</sub>, …, z<sub>n</sub>), (w<sub>1</sub>, …, w<sub>n</sub>)⟩ = ⟨(0, z<sub>1</sub>, …, z<sub>n−1</sub>), (w<sub>1</sub>, …, w<sub>n</sub>)⟩ = z<sub>1</sub> conj(w<sub>2</sub>) + ⋯ + z<sub>n−1</sub> conj(w<sub>n</sub>).', t => {
      F.say(t, n, 'Rewrite as ⟨(z_{1}, …, z_{n}), (w_{2}, …, w_{n}, 0)⟩, so T^{∗}(w_{1}, …, w_{n}) = (w_{2}, …, w_{n}, 0).');
    });
    s.step('7A.2 T = 0 ⇒ T<sup>∗</sup> = 0 ⇒ T<sup>∗</sup> T = 0; if T<sup>∗</sup> T = 0, then ‖Tv‖<sup>2</sup> = ⟨Tv, Tv⟩ = ⟨T<sup>∗</sup> T v, v⟩ = 0 for every v, so T = 0.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      F.say(t, n, 'Applying the equivalence to T^{∗} (using (T^{∗})^{∗} = T) gives T^{∗} = 0 ⇔ T T^{∗} = 0.');
    });
    s.step('7A.3 On finite-dim V, λ in eig(T) ⇔ T − λ I not injective ⇔ T − λ I not surjective', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.9 });
      F.say(t, n, '⇔ range(T − λ I) ≠ V ⇔ (range(T − λ I))^{⊥} ≠ {0} (6.54) ⇔ null(T^{∗} − conj(λ) I) ≠ {0} ⇔ conj(λ) in eig(T^{∗}).');
    });
    s.step('7A.4 Key bridge via 6.52 ((U<sup>⊥</sup>)<sup>⊥</sup> = U): a vector x lies in U iff ⟨x, w⟩ = 0 for all w ∈ U<sup>⊥</sup>.', t => {
      t.to(L, { eC: 0, eD: 1 }, { dur: 0.9 });
      F.say(t, n, 'Thus Tu in U for all u ∈ U ⇔ ⟨Tu, w⟩ = 0 for all u ∈ U, w ∈ U^{⊥}.');
    });
    s.step('7A.4 Rewrite ⟨Tu, w⟩ = 0 as ⟨u, T<sup>∗</sup> w⟩ = 0 for all u ∈ U, w ∈ U<sup>⊥</sup>:', t => {
      t.to(L, { d5: 1 }, { dur: 1.1 });
      F.say(t, n, 'By definition of U^{⊥} (6.46), that holds iff T^{∗} w ∈ U^{⊥} for all w ∈ U^{⊥}, so U^{⊥} is invariant under T^{∗}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7A.5
  (function () {
    if (!document.getElementById('s-7a5-frobenius-norm-invariance')) return;
    const s = new Scene('#s-7a5-frobenius-norm-invariance');
    F.title(s, 'Exercise 7A.5: Σ ‖Te_{k}‖^{2} = Σ ‖T^{*}f_{j}‖^{2} for T = [2, 1; 0, 1] and rotated orthonormal bases');
    // T(x, y) = (2x + y, y); e_1 = (0.8, 0.6), e_2 = (-0.6, 0.8); f_1 = (0.6, 0.8), f_2 = (-0.8, 0.6).
    // M_{jk} = <Te_k, f_j> = <e_k, T^* f_j>: [[1.8, 0.4], [-1.4, 0.8]].
    const PV = plane({ x: 36, y: 84, w: 266, h: 210, xr: [-1.9, 1.7], yr: [-1.0, 1.75] });
    const PW = plane({ x: 658, y: 82, w: 266, h: 216, xr: [-1.15, 2.5], yr: [-1.0, 1.65] });
    const e = [[0.8, 0.6], [-0.6, 0.8]], f = [[0.6, 0.8], [-0.8, 0.6]];
    const Te = [[2.2, 0.6], [-0.4, 0.8]], Tsf = [[1.2, 1.4], [-1.6, -0.2]];
    const M = [[1.8, 0.4], [-1.4, 0.8]];
    const sq = [['3.24', '0.16'], ['1.96', '0.64']];
    const L = F.layer(s, (ctx, p) => {
      // ---- W: f_j and Te_k
      fade(ctx, 0.6 + 0.4 * Math.max(p.eW, 1 - p.adj), () => {
        panel(ctx, 648, 50, 288, 422, { title: 'W = R^{2}:  f_{j} and Te_{k}', color: K.w });
        PW.draw(ctx);
        const A = (x, y) => [PW.X(x), PW.Y(y)];
        f.forEach(d => lineP(ctx, PW, d[0], d[1], C.GREY_D, { width: 1.2 }));
        // projections of Te_1 (and, from step 2, Te_2) onto the f-lines
        [0, 1].forEach(k => fade(ctx, k === 0 ? 1 : p.k2, () => {
          [0, 1].forEach(j => {
            const c = M[j][k], fx = c * f[j][0], fy = c * f[j][1];
            seg(ctx, ...A(Te[k][0], Te[k][1]), ...A(fx, fy), K.hi, { width: 1.3, dash: [4, 3] });
            seg(ctx, ...A(0, 0), ...A(fx, fy), K.s, { width: k === 0 ? 4 : 3 });
            dot(ctx, ...A(fx, fy), K.s, 3.5);
          });
        }));
        f.forEach((d, j) => vec(ctx, ...A(0, 0), ...A(d[0], d[1]), K.w, { width: 2.6 }));
        Te.forEach((d, k) => vec(ctx, ...A(0, 0), ...A(d[0], d[1]), K.T, { width: 2.8 }));
        tx(ctx, 'f_{1}', A(0.6, 0.8)[0] - 8, A(0.6, 0.8)[1] - 8, { size: 15, color: K.w, align: 'right' });
        tx(ctx, 'f_{2}', A(-0.8, 0.6)[0] - 4, A(-0.8, 0.6)[1] - 12, { size: 15, color: K.w });
        tx(ctx, 'Te_{1}', A(2.2, 0.6)[0] - 2, A(2.2, 0.6)[1] - 14, { size: 15, color: K.T });
        tx(ctx, 'Te_{2}', A(-0.4, 0.8)[0] + 2, A(-0.4, 0.8)[1] - 14, { size: 15, color: K.T });
        tx(ctx, '1.8', A(1.25, 1.55)[0], A(1.25, 1.55)[1], { size: 13.5, color: K.s });
        tx(ctx, '-1.4', A(1.12, -0.84)[0] + 22, A(1.12, -0.84)[1] + 2, { size: 13.5, color: K.s });
        const cx = 792;
        tx(ctx, 'Te_{1} = (2.2, 0.6),  Te_{2} = (-0.4, 0.8)', cx, 320, { size: 13.5, color: K.T });
        tx(ctx, '‖Te_{1}‖^{2} = 1.8^{2} + (-1.4)^{2}', cx, 350, { size: 14 });
        tx(ctx, '= 3.24 + 1.96 = 5.2', cx, 372, { size: 14, color: K.s });
        fade(ctx, p.k2, () => {
          tx(ctx, '‖Te_{2}‖^{2} = 0.4^{2} + 0.8^{2}', cx, 402, { size: 14 });
          tx(ctx, '= 0.16 + 0.64 = 0.8', cx, 424, { size: 14, color: K.s });
        });
        tx(ctx, 'Parseval in W (6.30b)', cx, 454, { size: 13.5, color: C.GREY_B });
      });
      // ---- V: e_k and T^* f_j
      fade(ctx, 0.6 + 0.4 * p.adj, () => {
        panel(ctx, 24, 50, 288, 422, { title: 'V = R^{2}:  e_{k} and T^{*}f_{j}', color: K.v });
        PV.draw(ctx);
        const A = (x, y) => [PV.X(x), PV.Y(y)];
        e.forEach(d => lineP(ctx, PV, d[0], d[1], C.GREY_D, { width: 1.2 }));
        fade(ctx, p.adj, () => {
          [0, 1].forEach(j => fade(ctx, j === 0 ? 1 : p.rw, () => {
            [0, 1].forEach(k => {
              const c = M[j][k], ex = c * e[k][0], ey = c * e[k][1];
              seg(ctx, ...A(Tsf[j][0], Tsf[j][1]), ...A(ex, ey), K.hi, { width: 1.3, dash: [4, 3] });
              seg(ctx, ...A(0, 0), ...A(ex, ey), K.s, { width: j === 0 ? 4 : 3 });
              dot(ctx, ...A(ex, ey), K.s, 3.5);
            });
          }));
        });
        e.forEach(d => vec(ctx, ...A(0, 0), ...A(d[0], d[1]), K.v, { width: 2.6 }));
        fade(ctx, 0.45 + 0.55 * p.adj, () => Tsf.forEach(d => vec(ctx, ...A(0, 0), ...A(d[0], d[1]), K.a, { width: 2.8 })));
        tx(ctx, 'e_{1}', A(0.8, 0.6)[0] + 8, A(0.8, 0.6)[1] + 8, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', A(-0.6, 0.8)[0] - 6, A(-0.6, 0.8)[1] - 6, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'T^{*}f_{1}', A(1.2, 1.4)[0] + 2, A(1.2, 1.4)[1] - 14, { size: 15, color: K.a });
        tx(ctx, 'T^{*}f_{2}', A(-1.6, -0.2)[0] + 4, A(-1.6, -0.2)[1] + 16, { size: 15, color: K.a, align: 'left' });
        const cx = 168;
        tx(ctx, 'T^{*} = [2, 0; 1, 1]', cx, 320, { size: 13.5, color: K.a });
        tx(ctx, 'T^{*}f_{1} = (1.2, 1.4),  T^{*}f_{2} = (-1.6, -0.2)', cx, 342, { size: 13, color: K.a });
        fade(ctx, p.adj, () => {
          tx(ctx, '⟨T^{*}f_{1}, e_{1}⟩ = 1.8,  ⟨T^{*}f_{1}, e_{2}⟩ = 0.4', cx, 372, { size: 13.5, color: K.s });
        });
        fade(ctx, p.rw, () => {
          tx(ctx, '‖T^{*}f_{1}‖^{2} = 1.44 + 1.96 = 3.4', cx, 402, { size: 14, color: K.s });
          tx(ctx, '‖T^{*}f_{2}‖^{2} = 2.56 + 0.04 = 2.6', cx, 424, { size: 14, color: K.s });
        });
        tx(ctx, 'Parseval in V (6.30b)', cx, 454, { size: 13.5, color: C.GREY_B });
      });
      // ---- middle: the table of |<Te_k, f_j>|^2
      panel(ctx, 324, 50, 312, 422, { title: '|⟨Te_{k}, f_{j}⟩|^{2},  row j, column k', color: K.s });
      tx(ctx, 'M(T, e, f) =', 410, 112, { size: 14.5, color: K.T });
      matrix(ctx, 466, 92, [['1.8', '0.4'], ['-1.4', '0.8']], { cw: 46, ch: 22, size: 14.5,
        color: (r, c) => (p.adj > 0.5 && r === 0 && c === 0 ? K.hi : K.T) });
      tx(ctx, '= ⟨Te_{k}, f_{j}⟩ = ⟨e_{k}, T^{*}f_{j}⟩', 480, 156, { size: 14, color: K.s });
      fade(ctx, p.adj, () => tx(ctx, '|conj(z)| = |z|  (6.2c)', 480, 180, { size: 13.5, color: K.a }));
      const gx = 368, gy = 206, cw = 74, ch = 46;
      const colHi = k => (k === 0 ? 1 : p.k2) * (1 - p.rw);
      for (let j = 0; j < 2; j++) for (let k = 0; k < 2; k++) {
        const x = gx + k * cw, y = gy + j * ch;
        ctx.save();
        const hiC = colHi(k), hiR = p.rw;
        ctx.globalAlpha *= 0.1 + 0.18 * Math.max(hiC, hiR);
        ctx.fillStyle = hiR > hiC ? K.a : K.T; ctx.fillRect(x, y, cw, ch);
        ctx.restore();
        ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.strokeRect(x, y, cw, ch); ctx.restore();
        tx(ctx, sq[j][k], x + cw / 2, y + ch / 2 + 1, { size: 16, color: C.WHITE });
      }
      tx(ctx, 'k = 1', gx + cw / 2, gy - 10, { size: 13, color: K.v });
      tx(ctx, 'k = 2', gx + cw * 1.5, gy - 10, { size: 13, color: K.v });
      tx(ctx, 'j = 1', gx - 26, gy + ch / 2, { size: 13, color: K.w });
      tx(ctx, 'j = 2', gx - 26, gy + ch * 1.5, { size: 13, color: K.w });
      // column sums
      fade(ctx, 1 - 0.65 * p.rw + 0.65 * p.fin, () => {
        seg(ctx, gx, gy + 2 * ch + 6, gx + 2 * cw, gy + 2 * ch + 6, K.T, { width: 1.4 });
        tx(ctx, '5.2', gx + cw / 2, gy + 2 * ch + 22, { size: 16, color: K.T, bold: true });
        fade(ctx, p.k2, () => tx(ctx, '0.8', gx + cw * 1.5, gy + 2 * ch + 22, { size: 16, color: K.T, bold: true }));
        tx(ctx, '‖Te_{k}‖^{2}', gx + cw, gy + 2 * ch + 44, { size: 14, color: K.T });
      });
      // row sums
      fade(ctx, 0.25 + 0.75 * p.rw, () => {
        seg(ctx, gx + 2 * cw + 6, gy, gx + 2 * cw + 6, gy + 2 * ch, K.a, { width: 1.4 });
        tx(ctx, '3.4', gx + 2 * cw + 30, gy + ch / 2 + 1, { size: 16, color: K.a, bold: true });
        tx(ctx, '2.6', gx + 2 * cw + 30, gy + ch * 1.5 + 1, { size: 16, color: K.a, bold: true });
        tx(ctx, '‖T^{*}f_{j}‖^{2}', gx + 2 * cw + 30, gy - 10, { size: 13.5, color: K.a });
      });
      // totals
      fade(ctx, p.k2, () => tx(ctx, 'Σ_{k} ‖Te_{k}‖^{2} = 5.2 + 0.8 = 6', 480, 380, { size: 14.5, color: K.T }));
      fade(ctx, p.rw, () => tx(ctx, 'Σ_{j} ‖T^{*}f_{j}‖^{2} = 3.4 + 2.6 = 6', 480, 406, { size: 14.5, color: K.a }));
      fade(ctx, p.fin, () => tx(ctx, 'both = 6 = 2^{2} + 1^{2} + 0^{2} + 1^{2}', 480, 440, { size: 14.5, color: K.hi, bold: true }));
    }, { k2: 0, adj: 0, rw: 0, fin: 0, eW: 1 });
    const n = F.note(s, "Apply Parseval's identity 6.30(b) in W to each vector Te_{k}: ‖Te_{k}‖^{2} = Σ_{j=1}^{m} |⟨Te_{k}, f_{j}⟩|^{2}.");
    s.step('7A.5 Fix any orthonormal basis e<sub>1</sub>, …, e<sub>n</sub> of V and any orthonormal basis f<sub>1</sub>, …, f<sub>m</sub> of W', t => {
      F.say(t, n, "Apply Parseval's identity 6.30(b) in W to each vector Te_{k}: ‖Te_{k}‖^{2} = Σ_{j=1}^{m} |⟨Te_{k}, f_{j}⟩|^{2}.");
    });
    s.step('7A.5 Sum over k = 1, …, n: Σ<sub>k=1</sub><sup>n</sup> ‖Te<sub>k</sub>‖<sup>2</sup> = Σ<sub>k=1</sub><sup>n</sup> Σ<sub>j=1</sub><sup>m</sup> |⟨Te<sub>k</sub>, f<sub>j</sub>⟩|<sup>2</sup>', t => {
      t.to(L, { k2: 1 }, { dur: 1 });
      F.say(t, n, 'Notice this equals the sum of squared moduli of all entries of M(T, (e_{1}, …, e_{n}), (f_{1}, …, f_{m})).');
    });
    s.step('7A.5 Use Definition 7.1 and conjugate symmetry (6.2c) on each term:', t => {
      t.to(L, { adj: 1, eW: 0 }, { dur: 1 });
      F.say(t, n, '|⟨Te_{k}, f_{j}⟩|^{2} = |⟨e_{k}, T^{∗} f_{j}⟩|^{2} = |conj(⟨T^{∗} f_{j}, e_{k}⟩)|^{2} = |⟨T^{∗} f_{j}, e_{k}⟩|^{2}.');
    });
    s.step('7A.5 Interchange the finite sums over k and j:', t => {
      t.to(L, { rw: 1 }, { dur: 1 });
      F.say(t, n, 'Σ_{j=1}^{m} (Σ_{k=1}^{n} |⟨T^{∗} f_{j}, e_{k}⟩|^{2}).');
    });
    s.step("7A.5 Apply Parseval's identity 6.30(b) in V to each vector T<sup>∗</sup> f<sub>j</sub>:", t => {
      t.to(L, { fin: 1, eW: 1 }, { dur: 0.9 });
      F.say(t, n, 'The inner sum equals ‖T^{∗} f_{j}‖^{2}, giving Σ_{k=1}^{n} ‖Te_{k}‖^{2} = Σ_{j=1}^{m} ‖T^{∗} f_{j}‖^{2}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7A.6-7A.8
  (function () {
    if (!document.getElementById('s-7a6-7a8-duality-and-row-col-rank')) return;
    const s = new Scene('#s-7a6-7a8-duality-and-row-col-rank');
    F.title(s, 'Exercises 7A.6-7A.8: T(x, y) = (x + 2y)(1, 1, 1) from R^{2} to R^{3}, its four subspaces and ranks');
    const PV = plane({ x: 40, y: 80, w: 270, h: 190, xr: [-2.3, 2.3], yr: [-1.6, 2.1] });
    // An orthographic view of R^3 tilted so that the plane x_1 + x_2 + x_3 = 0 is seen from 25 degrees above.
    const r2 = Math.SQRT2, r3 = Math.sqrt(3), r6 = Math.sqrt(6);
    const a = [1 / r2, -1 / r2, 0], b = [1 / r6, 1 / r6, -2 / r6], nn = [1 / r3, 1 / r3, 1 / r3];
    const ph = 0.5, el = 30 * Math.PI / 180;
    const ar = a.map((v, i) => Math.cos(ph) * v + Math.sin(ph) * b[i]), br = a.map((v, i) => -Math.sin(ph) * v + Math.cos(ph) * b[i]);
    const dt = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const OX = 500, OY = 170, KS = 46;
    const Q = (x, y, z) => { const q = [x, y, z]; return [OX + KS * dt(q, ar), OY - KS * (Math.cos(el) * dt(q, nn) - Math.sin(el) * dt(q, br))]; };
    const pl = (s1, s2) => Q(...a.map((v, i) => s1 * v + s2 * b[i]));
    const L = F.layer(s, (ctx, p) => {
      // ---- V = R^2: null T and range T^* = (null T)^perp
      fade(ctx, 0.55 + 0.45 * p.eV, () => {
        panel(ctx, 24, 50, 300, 250, { title: 'V = R^{2}  (n = 2)', color: K.v });
        PV.draw(ctx);
        const A = (x, y) => [PV.X(x), PV.Y(y)];
        lineP(ctx, PV, 2, -1, K.bad, { width: 3.2 });
        lineP(ctx, PV, 1, 2, K.a, { width: 3.2 });
        ra(ctx, ...A(0, 0), ...A(2, -1), ...A(1, 2), K.hi, 10);
        vec(ctx, ...A(0, 0), ...A(2, -1), K.bad, { width: 2.2 });
        dot(ctx, ...A(0, 0), C.WHITE, 4);
        tx(ctx, 'null T = span((2, -1))', A(-0.3, -1.42)[0], A(-0.3, -1.42)[1], { size: 13.5, color: K.bad, align: 'left' });
        tx(ctx, 'range T^{*} = span((1, 2))', A(0.55, 1.9)[0] - 8, A(0.55, 1.9)[1], { size: 13.5, color: K.a, align: 'right' });
        fade(ctx, p.eV, () => tx(ctx, 'null T ≠ {0} and range T^{*} ≠ V', 174, 288, { size: 13.5, color: K.hi }));
      });
      // ---- W = R^3: range T and null T^* = (range T)^perp
      fade(ctx, 0.55 + 0.45 * p.eW, () => {
        panel(ctx, 336, 50, 340, 250, { title: 'W = R^{3}  (m = 3)', color: K.w });
        // faint coordinate axes x_1, x_2, x_3
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach(([x, y, z]) => {
          seg(ctx, ...Q(-1.3 * x, -1.3 * y, -1.3 * z), ...Q(1.5 * x, 1.5 * y, 1.5 * z), C.GREY_D, { width: 1.2 });
        });
        // the line below the plane, then the plane, then the line above it
        seg(ctx, ...Q(0, 0, 0), ...Q(...nn.map(v => -1.9 * v)), K.w, { width: 2.4, dash: [5, 4] });
        poly(ctx, [pl(-1.6, -1.6), pl(1.6, -1.6), pl(1.6, 1.6), pl(-1.6, 1.6)], K.bad, { fa: 0.16, width: 1.6 });
        seg(ctx, ...Q(0, 0, 0), ...Q(...nn.map(v => 2.0 * v)), K.w, { width: 3.4 });
        ra(ctx, ...Q(0, 0, 0), ...Q(...nn), ...pl(1, 0), K.hi, 10);
        vec(ctx, ...Q(0, 0, 0), ...Q(1, 1, 1), K.w, { width: 2.6 });
        dot(ctx, ...Q(0, 0, 0), C.WHITE, 4);
        const t1 = Q(1, 1, 1), t2 = Q(...nn.map(v => 1.95 * v));
        tx(ctx, 'T(1, 0) = (1, 1, 1)', t1[0] + 10, t1[1] + 4, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, 'range T', t2[0] - 10, t2[1] + 4, { size: 13.5, color: K.w, align: 'right' });
        tx(ctx, 'null T^{*} = (range T)^{⊥}:  x_{1} + x_{2} + x_{3} = 0', 506, 266, { size: 13.5, color: K.bad });
        fade(ctx, p.eW, () => tx(ctx, 'range T ≠ W and null T^{*} ≠ {0}', 506, 288, { size: 13.5, color: K.hi }));
      });
      // ---- 7A.7: dimension counts
      fade(ctx, 0.55 + 0.45 * Math.max(p.eB, p.eA), () => {
        panel(ctx, 688, 50, 248, 422, { title: '7A.7  dimensions', color: K.s });
        const bw = 52, bh = 30;
        const blk = (x, y, color, lab, hi) => {
          ctx.save(); ctx.globalAlpha *= 0.22 + 0.25 * hi; ctx.fillStyle = color; ctx.fillRect(x, y, bw, bh); ctx.restore();
          ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.strokeRect(x, y, bw, bh); ctx.restore();
          if (lab) tx(ctx, lab, x + bw / 2, y + bh / 2 + 1, { size: 13, color: C.WHITE });
        };
        tx(ctx, 'dim V = 2', 812, 94, { size: 14, color: K.v });
        blk(758, 106, K.bad, 'null T', 0);
        blk(814, 106, K.a, 'rg T^{*}', p.eB);
        tx(ctx, 'dim W = 3', 812, 166, { size: 14, color: K.w });
        blk(730, 178, K.w, 'rg T', p.eB);
        blk(786, 178, K.bad, '', p.eA); blk(842, 178, K.bad, '', p.eA);
        tx(ctx, 'null T^{*}', 840, 222, { size: 13.5, color: K.bad });
        fade(ctx, 0.5 + 0.5 * p.eB, () => {
          tx(ctx, '(b)  dim range T^{*}', 812, 244, { size: 14, color: K.a });
          tx(ctx, '= dim (null T)^{⊥} = 2 - 1', 812, 266, { size: 14 });
          tx(ctx, '= 1 = dim range T', 812, 288, { size: 14, color: K.s, bold: true });
        });
        fade(ctx, 0.5 + 0.5 * p.eA, () => {
          tx(ctx, '(a)  dim null T^{*}', 812, 330, { size: 14, color: K.bad });
          tx(ctx, '= dim W - dim range T^{*}', 812, 352, { size: 14 });
          tx(ctx, '= 3 - 1 = 2', 812, 374, { size: 14 });
          tx(ctx, '= dim null T + m - n', 812, 404, { size: 14, color: K.s });
          tx(ctx, '= 1 + 3 - 2', 812, 426, { size: 14, color: K.s, bold: true });
        });
      });
      // ---- 7A.8: row rank = column rank
      fade(ctx, 0.55 + 0.45 * p.eM, () => {
        panel(ctx, 24, 312, 652, 160, { title: '7A.8  A = M(T) in the standard orthonormal bases', color: K.T });
        tx(ctx, 'A =', 66, 392, { size: 15, color: K.T });
        matrix(ctx, 86, 350, [['1', '2'], ['1', '2'], ['1', '2']], { cw: 34, ch: 28, size: 15,
          color: (r, c) => (c === 1 ? K.hi : K.T), bg: r => (p.eM > 0.5 && r === 0 ? K.a : null) });
        tx(ctx, 'A^{*} =', 214, 392, { size: 15, color: K.a });
        matrix(ctx, 244, 364, [['1', '1', '1'], ['2', '2', '2']], { cw: 34, ch: 28, size: 15,
          color: () => K.a, bg: (r, c) => (p.eM > 0.5 && c === 0 ? K.a : null) });
        const x0 = 370;
        txl(ctx, 'columns of A: (1, 1, 1) and 2(1, 1, 1)', x0, 356, { size: 14, color: K.T });
        txl(ctx, 'column rank A = dim range T = 1', x0, 380, { size: 14, color: K.s });
        fade(ctx, 0.5 + 0.5 * p.eM, () => {
          txl(ctx, 'columns of A^{*} = conjugated rows of A', x0, 410, { size: 14, color: K.a });
          txl(ctx, 'column rank A^{*} = dim range T^{*} = 1', x0, 434, { size: 14, color: K.a });
          txl(ctx, 'row rank A = 1 = column rank A', x0, 458, { size: 14, color: K.hi, bold: true });
        });
      });
    }, { eV: 1, eW: 0, eB: 0, eA: 0, eM: 0 });
    const n = F.note(s, 'By Theorem 7.6(b), range T^{∗} = (null T)^{⊥}, so T injective ⇔ range T^{∗} = V ⇔ T^{∗} surjective.');
    s.step('7A.6(a) T injective ⇔ null T = {0} (3.15) ⇔ (null T)<sup>⊥</sup> = V (6.48b, 6.54)', t => {
      F.say(t, n, 'By Theorem 7.6(b), range T^{∗} = (null T)^{⊥}, so T injective ⇔ range T^{∗} = V ⇔ T^{∗} surjective.');
    });
    s.step('7A.6(b) Replace T by T<sup>∗</sup> ∈ (a) and use (T<sup>∗</sup>)<sup>∗</sup> = T (7.5c): T<sup>∗</sup> injective ⇔ T surjective', t => {
      t.to(L, { eV: 0, eW: 1 }, { dur: 0.9 });
      F.say(t, n, 'Or directly: T surjective ⇔ range T = W ⇔ null T^{∗} = (range T)^{⊥} = {0} ⇔ T^{∗} injective.');
    });
    s.step('7A.7(b) First prove (b): by 7.6(b), 6.51, and Rank-Nullity (3.21), dim range T<sup>∗</sup> = dim (null T)<sup>⊥</sup> = dim V − dim null T = dim range T.', t => {
      t.to(L, { eW: 0, eB: 1 }, { dur: 0.9 });
      F.say(t, n, '');
    });
    s.step('7A.7(a) Now apply Rank-Nullity (3.21) to T<sup>∗</sup> ∈ L(W, V) and substitute (b):', t => {
      t.to(L, { eB: 0, eA: 1 }, { dur: 0.9 });
      F.say(t, n, 'dim null T^{∗} = dim W − dim range T^{∗} = dim W − dim range T = dim W − (dim V − dim null T) = dim null T + m − n.');
    });
    s.step('7A.8 Define T ∈ L(F<sup>n</sup>, F<sup>m</sup>) by M(T) = A in standard ONBs → M(T<sup>∗</sup>) = A<sup>∗</sup> (7.9); dim range T is the column rank of A.', t => {
      t.to(L, { eA: 0, eM: 1 }, { dur: 0.9 });
      F.say(t, n, 'By 7A.7(b), col rank(A) = dim range T = dim range T^{∗} = col rank(A^{∗}) = row rank(A).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7A.9-7A.10
  (function () {
    if (!document.getElementById('s-7a9-7a10-selfadjoint-products-and-forms')) return;
    const s = new Scene('#s-7a9-7a10-selfadjoint-products-and-forms');
    F.title(s, 'Exercises 7A.9-7A.10: when ST is self-adjoint, and ⟨Tv, v⟩ = ⟨T^{*}v, v⟩ over C');
    const PS = plane({ x: 38, y: 196, w: 210, h: 210, xr: [-0.4, 3.5], yr: [-0.4, 3.5], ticks: { x: [1, 2, 3], y: [1, 2, 3] } });
    const PQ = plane({ x: 500, y: 150, w: 228, h: 248, xr: [-0.6, 4.6], yr: [-2.7, 2.7], grid: false, ticks: { x: [1, 2, 4] } });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7A.9
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 448, 422, { title: '7A.9  S, T self-adjoint:  (ST)^{*} = T^{*}S^{*} = TS', color: K.T });
        const c = p.c;
        const sets = [
          { S: [['2', '0'], ['0', '1']], ST: [['2', '2'], ['1', '1']], TS: [['2', '1'], ['2', '1']] },
          { S: [['2', '1'], ['1', '2']], ST: [['3', '3'], ['3', '3']], TS: [['3', '3'], ['3', '3']] }];
        const mo = { cw: 26, ch: 22, size: 14.5 };
        tx(ctx, 'T =', 150, 108, { size: 14.5, color: K.T });
        matrix(ctx, 168, 86, [['1', '1'], ['1', '1']], Object.assign({ color: () => K.T }, mo));
        sets.forEach((d, i) => fade(ctx, i ? c : 1 - c, () => {
          tx(ctx, 'S =', 52, 108, { size: 14.5, color: K.T });
          matrix(ctx, 70, 86, d.S, Object.assign({ color: () => K.T }, mo));
          tx(ctx, 'ST =', 250, 108, { size: 14.5, color: K.w });
          matrix(ctx, 270, 86, d.ST, Object.assign({ color: (r, k) => (r !== k ? (i ? K.s : K.bad) : C.WHITE) }, mo));
          tx(ctx, 'TS =', 352, 108, { size: 14.5, color: K.a });
          matrix(ctx, 372, 86, d.TS, Object.assign({ color: (r, k) => (r !== k ? (i ? K.s : K.bad) : C.WHITE) }, mo));
        }));
        fade(ctx, 1 - c, () => tx(ctx, 'TS is the transpose of ST, and ST ≠ TS', 248, 150, { size: 14, color: K.bad }));
        fade(ctx, c, () => tx(ctx, 'now S commutes with T:  ST = TS', 248, 150, { size: 14, color: K.s }));
        tx(ctx, 'self-adjoint test on ST:  ⟨STe_{1}, e_{2}⟩ vs ⟨e_{1}, STe_{2}⟩', 248, 176, { size: 13.5, color: C.GREY_B });
        PS.draw(ctx);
        const A = (x, y) => [PS.X(x), PS.Y(y)];
        const u1 = [lerp(2, 3, c), lerp(1, 3, c)], u2 = [lerp(2, 3, c), lerp(2, 3, c)];
        seg(ctx, ...A(u1[0], u1[1]), ...A(0, u1[1]), K.w, { width: 1.4, dash: [4, 3] });
        seg(ctx, ...A(u2[0], u2[1]), ...A(u2[0], 0), K.a, { width: 1.4, dash: [4, 3] });
        dot(ctx, ...A(0, u1[1]), K.w, 6);
        dot(ctx, ...A(u2[0], 0), K.a, 6);
        vec(ctx, ...A(0, 0), ...A(u2[0], u2[1]), K.a, { width: 2.8 });
        vec(ctx, ...A(0, 0), ...A(u1[0], u1[1]), K.w, { width: 2.8 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 3.2 });
        tx(ctx, 'e_{1}', A(1, 0)[0] - 2, A(1, 0)[1] + 28, { size: 14, color: K.v });
        tx(ctx, 'e_{2}', A(0, 0.55)[0] + 8, A(0, 0.55)[1], { size: 14, color: K.v, align: 'left' });
        fade(ctx, 1 - c, () => {
          tx(ctx, 'STe_{1}', A(2, 1)[0] + 8, A(2, 1)[1] + 4, { size: 14, color: K.w, align: 'left' });
          tx(ctx, 'STe_{2}', A(2, 2)[0] + 8, A(2, 2)[1] - 4, { size: 14, color: K.a, align: 'left' });
        });
        fade(ctx, c, () => tx(ctx, 'STe_{1} = STe_{2}', A(3, 3)[0] - 4, A(3, 3)[1] - 14, { size: 14, color: K.s }));
        const cx = 362;
        fade(ctx, 1 - c, () => {
          tx(ctx, 'STe_{1} = (2, 1)', cx, 236, { size: 14, color: K.w });
          tx(ctx, 'STe_{2} = (2, 2)', cx, 258, { size: 14, color: K.a });
          tx(ctx, '⟨STe_{1}, e_{2}⟩ = 1', cx, 296, { size: 14, color: K.w });
          tx(ctx, '⟨e_{1}, STe_{2}⟩ = 2', cx, 318, { size: 14, color: K.a });
          tx(ctx, '1 ≠ 2:  ST ≠ (ST)^{*}', cx, 352, { size: 14.5, color: K.bad, bold: true });
        });
        fade(ctx, c, () => {
          tx(ctx, 'STe_{1} = (3, 3)', cx, 236, { size: 14, color: K.w });
          tx(ctx, 'STe_{2} = (3, 3)', cx, 258, { size: 14, color: K.a });
          tx(ctx, '⟨STe_{1}, e_{2}⟩ = 3', cx, 296, { size: 14, color: K.w });
          tx(ctx, '⟨e_{1}, STe_{2}⟩ = 3', cx, 318, { size: 14, color: K.a });
          tx(ctx, 'ST = TS = (ST)^{*}', cx, 352, { size: 14.5, color: K.s, bold: true });
        });
        tx(ctx, 'ST self-adjoint  ⇔  ST = TS', 248, 448, { size: 15, color: K.hi, bold: true });
      });
      // ---- 7A.10
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 488, 50, 448, 422, { title: '7A.10  F = C,  T = [1, 2; 0, 1],  T^{*} = [1, 0; 2, 1]', color: K.v });
        tx(ctx, 'values ⟨Tv, v⟩ in C, and ⟨T^{*}v, v⟩ = conj⟨Tv, v⟩  (7.15)', 712, 92, { size: 13.5, color: C.GREY_B });
        PQ.draw(ctx);
        const Z = (x, y) => [PQ.X(x), PQ.Y(y)];
        tx(ctx, 'Re', PQ.x + PQ.w - 2, PQ.Y(0) + 14, { size: 13, color: C.GREY_C, align: 'right' });
        tx(ctx, 'Im', PQ.X(0) + 8, PQ.y + 6, { size: 13, color: C.GREY_C, align: 'left' });
        // real axis: where a value equals its conjugate
        seg(ctx, PQ.x, PQ.Y(0), PQ.x + PQ.w, PQ.Y(0), K.s, { width: 3 });
        seg(ctx, ...Z(2, 2), ...Z(2, -2), C.GREY_B, { width: 1.2, dash: [3, 3] });
        fade(ctx, p.dd, () => {
          vec(ctx, ...Z(2, -2), ...Z(2, 2), K.bad, { width: 3, u: Math.min(1, p.dd * 1.2) });
          tx(ctx, '4i', Z(2, 0.4)[0] + 8, Z(2, 0.4)[1], { size: 15, color: K.bad, align: 'left', bold: true });
        });
        dot(ctx, ...Z(2, 2), K.v, 6.5);
        dot(ctx, ...Z(2, -2), K.a, 7.5, { hollow: true });
        dot(ctx, ...Z(1, 0), K.s, 6); dot(ctx, ...Z(4, 0), K.s, 6);
        tx(ctx, '2 + 2i', Z(2, 2)[0] + 10, Z(2, 2)[1] - 2, { size: 14, color: K.v, align: 'left' });
        tx(ctx, '2 - 2i', Z(2, -2)[0] + 11, Z(2, -2)[1] + 2, { size: 14, color: K.a, align: 'left' });
        const cx = 840;
        tx(ctx, 'v = (1, i):', cx, 166, { size: 14 });
        tx(ctx, '⟨Tv, v⟩ = 2 + 2i', cx, 188, { size: 14, color: K.v });
        tx(ctx, '⟨T^{*}v, v⟩ = 2 - 2i', cx, 210, { size: 14, color: K.a });
        tx(ctx, 'v = (1, 0), (1, 1):', cx, 240, { size: 14 });
        tx(ctx, 'values 1, 4 are real', cx, 262, { size: 14, color: K.s });
        fade(ctx, p.dd, () => {
          tx(ctx, '⟨(T - T^{*})v, v⟩', cx, 296, { size: 14, color: K.bad });
          tx(ctx, '= (2 + 2i) - (2 - 2i)', cx, 318, { size: 14 });
          tx(ctx, '= 4i ≠ 0', cx, 340, { size: 14, color: K.bad, bold: true });
        });
        fade(ctx, p.cc, () => {
          tx(ctx, 'T - T^{*} =', 770, 384, { size: 14, color: K.bad });
          matrix(ctx, 812, 364, [['0', '2'], ['-2', '0']], { cw: 28, ch: 20, size: 14, color: () => K.bad });
          tx(ctx, '7.13: all ⟨(T - T^{*})v, v⟩ = 0  ⇒  T - T^{*} = 0,  so T = T^{*}', 712, 428, { size: 13.5, color: K.hi });
          tx(ctx, 'over R this fails: real v = (x, y) gives 2xy - 2xy = 0 though T ≠ T^{*}', 712, 452, { size: 13.5, color: C.GREY_B });
        });
        fade(ctx, 1 - p.cc, () => tx(ctx, 'T = T^{*} would put every ⟨Tv, v⟩ on the real axis', 712, 440, { size: 13.5, color: K.s }));
      });
    }, { eL: 1, eR: 0, c: 0, dd: 0, cc: 0 });
    const n = F.note(s, 'By Theorem 7.5(d), the adjoint of their product is always (ST)^{∗} = T^{∗} S^{∗} = TS.');
    s.step('7A.9 Let S, T ∈ L(V) be self-adjoint, so S<sup>∗</sup> = S and T<sup>∗</sup> = T', t => {
      F.say(t, n, 'By Theorem 7.5(d), the adjoint of their product is always (ST)^{∗} = T^{∗} S^{∗} = TS.');
    });
    s.step('7A.9 Compare (ST)<sup>∗</sup> with ST:', t => {
      t.to(L, { c: 1 }, { dur: 1.4 });
      F.say(t, n, 'ST is self-adjoint ⇔ (ST)^{∗} = ST ⇔ TS = ST (i.e., S and T commute).');
    });
    s.step('7A.10 Assume F = C and T ∈ L(V); if T = T<sup>∗</sup>, then trivially ⟨Tv, v⟩ = ⟨T<sup>∗</sup> v, v⟩ for every v ∈ V.', t => {
      t.to(L, { eL: 0, eR: 1 }, { dur: 0.9 });
      F.say(t, n, 'Conversely, suppose ⟨Tv, v⟩ = ⟨T^{∗} v, v⟩ for all v ∈ V.');
    });
    s.step('7A.10 Subtract right side from left side using linearity in slot 1:', t => {
      t.to(L, { dd: 1 }, { dur: 1.1 });
      F.say(t, n, '⟨(T − T^{∗})v, v⟩ = ⟨Tv, v⟩ − ⟨T^{∗} v, v⟩ = 0 for every v ∈ V.');
    });
    s.step('7A.10 Because F = C, apply Theorem 7.13 directly to the operator T − T<sup>∗</sup>:', t => {
      t.to(L, { cc: 1 }, { dur: 0.9 });
      F.say(t, n, '⟨(T − T^{∗})v, v⟩ = 0 for all v ⇒ T − T^{∗} = 0 ⇒ T = T^{∗} (or note ⟨Tv,v⟩ = conj(⟨Tv,v⟩) is real and use 7.14).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7A.11
  (function () {
    if (!document.getElementById('s-7a11-ninety-degree-rotation-archetype')) return;
    const s = new Scene('#s-7a11-ninety-degree-rotation-archetype');
    F.title(s, 'Exercise 7A.11: S(w, z) = (-z, w) rotates by 90 degrees, S^{*} = -S rotates back');
    const P = plane({ x: 40, y: 78, w: 440, h: 384, xr: [-1.75, 1.75], yr: [-1.55, 1.55] });
    const PG = plane({ x: 528, y: 252, w: 180, h: 188, xr: [-2.2, 2.2], yr: [-0.6, 5.4], equal: false, grid: false, ticks: { x: [-2, -1, 1, 2], y: [1, 5] } });
    const PZ = plane({ x: 738, y: 256, w: 186, h: 186, xr: [-1.6, 1.6], yr: [-1.6, 1.6], grid: false, ticks: { x: [-1, 1] } });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the rotation on R^2
      panel(ctx, 24, 50, 472, 422, { title: 'R^{2}:  v,  Sv (+90°),  S^{*}v = -Sv (-90°)', color: K.T });
      P.draw(ctx);
      const A = (x, y) => [P.X(x), P.Y(y)];
      const o = A(0, 0), R = P.k;
      circ(ctx, o[0], o[1], R, K.s, { dash: [5, 4], width: 1.4 });
      const th = (p.th + 360 * p.sw) * Math.PI / 180, cs = Math.cos(th), sn = Math.sin(th);
      const v = [cs, sn], Sv = [-sn, cs], Ssv = [sn, -cs];
      fade(ctx, p.eg, () => {
        lineP(ctx, P, v[0], v[1], K.e, { width: 2, dash: [7, 5] });
        ra(ctx, ...o, ...A(v[0], v[1]), ...A(Sv[0], Sv[1]), K.hi, 14);
        const q = A(1.45 * v[0], 1.45 * v[1]);
        tx(ctx, 'span(v)', q[0] + (v[0] < -0.3 ? -8 : 8), q[1] - 12, { size: 14, color: K.e, align: v[0] < -0.3 ? 'right' : 'left' });
      });
      // rotation arcs: v to Sv (+90) and v to S^*v (-90); canvas angles are negated
      const a0 = -th;
      arcArrow(ctx, ...o, 0.42 * R, a0, a0 - Math.PI / 2 + 0.06, K.T, { width: 2 });
      fade(ctx, 1 - p.eg, () => arcArrow(ctx, ...o, 0.32 * R, a0, a0 + Math.PI / 2 - 0.06, K.a, { width: 2 }));
      fade(ctx, p.ss * (1 - p.eg), () => {
        // S S^* v: down to S^* v, then back up to v
        arcArrow(ctx, ...o, 0.62 * R, a0 + Math.PI / 2, a0 + 0.08, K.s, { width: 2.4 });
        tx(ctx, 'S(S^{*}v) = v', A(0.75 * Math.cos(th - 0.7), 0.75 * Math.sin(th - 0.7))[0] + 4,
          A(0.75 * Math.cos(th - 0.7), 0.75 * Math.sin(th - 0.7))[1], { size: 14, color: K.s, align: 'left' });
      });
      fade(ctx, 1 - p.eg, () => vec(ctx, ...o, ...A(Ssv[0], Ssv[1]), K.a, { width: 3 }));
      vec(ctx, ...o, ...A(Sv[0], Sv[1]), K.T, { width: 3 });
      vec(ctx, ...o, ...A(v[0], v[1]), K.v, { width: 3.4 });
      dot(ctx, ...o, C.WHITE, 3.5);
      // a label beside the arrow d, on the side given by sg (+1: counterclockwise, -1: clockwise)
      const lab = (d, str, color, sg) => {
        const q = A(0.92 * d[0], 0.92 * d[1]), px = -sg * d[1], py = sg * d[0];
        const al = px > 0.35 ? 'left' : px < -0.35 ? 'right' : 'center';
        tx(ctx, str, q[0] + 14 * px, q[1] - 14 * py + (al === 'center' ? -4 * Math.sign(py) : 0), { size: 15, color, align: al });
      };
      lab(v, p.sw > 0.001 && p.sw < 0.999 ? 'v' : (p.th > 10 ? 'v = (w, z)' : 'v = (1, 0)'), K.v, -1);
      lab(Sv, p.sw > 0.001 && p.sw < 0.999 ? 'Sv' : (p.th > 10 ? 'Sv = (-z, w)' : 'Sv = (0, 1)'), K.T, 1);
      fade(ctx, 1 - p.eg, () => lab(Ssv, p.th > 10 ? 'S^{*}v = (z, -w)' : 'S^{*}v = (0, -1)', K.a, -1));
      fade(ctx, p.eg, () => tx(ctx, '⟨Sv, v⟩ = -zw + wz = 0:  Sv ⟂ v,  never Sv = λv', 260, 452, { size: 14, color: K.hi }));
      // ---- right: formulas, lambda^2 + 1 on R, and the eigenvalues in C
      panel(ctx, 508, 50, 428, 422, { color: K.e });
      const mo = { cw: 28, ch: 21, size: 14 };
      tx(ctx, 'S =', 548, 92, { size: 15, color: K.T });
      matrix(ctx, 568, 71, [['0', '-1'], ['1', '0']], Object.assign({ color: () => K.T }, mo));
      tx(ctx, 'S^{*} =', 662, 92, { size: 15, color: K.a });
      matrix(ctx, 690, 71, [['0', '1'], ['-1', '0']], Object.assign({ color: () => K.a }, mo));
      tx(ctx, '= -S', 776, 92, { size: 15, color: K.a });
      fade(ctx, 0.4 + 0.6 * Math.max(p.ss, p.eg), () => {
        tx(ctx, 'SS^{*} = S^{*}S = I:  normal,  S ≠ S^{*}', 722, 140, { size: 14.5, color: K.s });
      });
      fade(ctx, 0.4 + 0.6 * p.eg, () => {
        tx(ctx, '-z = λw,  w = λz  ⇒  (λ^{2} + 1)z = 0', 722, 172, { size: 14.5, color: K.e });
        tx(ctx, 'z = 0 would force w = 0, so λ^{2} + 1 = 0', 722, 196, { size: 13.5, color: C.GREY_B });
      });
      fade(ctx, p.cx, () => {
        tx(ctx, 'S(i, 1) = (-1, i) = i(i, 1)', 722, 222, { size: 14, color: K.e });
      });
      // graph of lambda^2 + 1 on R
      fade(ctx, 0.45 + 0.55 * p.gr, () => {
        PG.draw(ctx);
        ctx.save(); ctx.strokeStyle = K.p; ctx.lineWidth = 2.6; ctx.beginPath();
        for (let i = 0; i <= 60; i++) { const x = -2.1 + 4.2 * i / 60, y = x * x + 1; i ? ctx.lineTo(PG.X(x), PG.Y(y)) : ctx.moveTo(PG.X(x), PG.Y(y)); }
        ctx.stroke(); ctx.restore();
        seg(ctx, PG.x, PG.Y(0), PG.x + PG.w, PG.Y(0), K.bad, { width: 2.6 });
        dot(ctx, PG.X(0), PG.Y(1), K.p, 4.5);
        tx(ctx, 'λ^{2} + 1 ≥ 1', PG.X(0.15), PG.Y(3.4), { size: 14, color: K.p, align: 'left' });
        tx(ctx, 'F = R: no zero, no eigenvalue', 618, 462, { size: 13.5, color: K.bad });
      });
      // eigenvalues in C
      fade(ctx, 0.45 + 0.55 * p.cx, () => {
        PZ.draw(ctx);
        circ(ctx, PZ.X(0), PZ.Y(0), PZ.k, C.GREY_D, { dash: [3, 3], width: 1.2 });
        tx(ctx, 'C', PZ.x + PZ.w - 4, PZ.y + 10, { size: 14, color: C.GREY_B, align: 'right' });
        fade(ctx, p.cx, () => {
          dot(ctx, PZ.X(0), PZ.Y(1), K.e, 7); dot(ctx, PZ.X(0), PZ.Y(-1), K.e, 7);
          tx(ctx, 'λ = i', PZ.X(0) + 12, PZ.Y(1), { size: 15, color: K.e, align: 'left' });
          tx(ctx, 'λ = -i', PZ.X(0) + 12, PZ.Y(-1), { size: 15, color: K.e, align: 'left' });
          tx(ctx, 'F = C: eigenvalues ±i', 831, 462, { size: 13.5, color: K.e });
        });
      });
    }, { th: 36.87, ss: 0, eg: 0, sw: 0, gr: 0, cx: 0 });
    const n = F.note(s, 'Hence S^{∗}(w, z) = (z, −w) = −S(w, z) (skew and unitary).');
    s.step('7A.11(a) Compute ⟨S(w, z), (u, v)⟩ = ⟨(−z, w), (u, v)⟩ = −z conj(u) + w conj(v) = w conj(v) + z conj(−u) = ⟨(w, z), (v, −u)⟩.', t => {
      F.say(t, n, 'Hence S^{∗}(w, z) = (z, −w) = −S(w, z) (skew and unitary).');
    });
    s.step('7A.11(b) Evaluate at (1, 0): S(1, 0) = (0, 1) whereas S<sup>∗</sup>(1, 0) = (0, −1) ≠ (0, 1) → S is not self-adjoint.', t => {
      t.to(L, { th: 0 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { ss: 1 }, { dur: 0.8 });
      F.say(t, n, 'Yet SS^{∗}(w, z) = S(z, −w) = (w, z) and S^{∗}S(w, z) = S^{∗}(−z, w) = (w, z), so S is normal.');
    });
    s.step('7A.11(c) Solve S(w, z) = λ(w, z) for (w, z) ≠ (0, 0): −z = λ w and w = λ z', t => {
      t.to(L, { eg: 1 }, { dur: 0.9 });
      F.say(t, n, 'Substitute w = λ z into −z = λ w: −z = λ^{2} z ⇒ (λ^{2} + 1)z = 0, and z ≠ 0 since otherwise w = 0 too.');
    });
    s.step('7A.11(c) Case 1 (F = R): λ<sup>2</sup> + 1 = 0 has no solution in R → S has no eigenvalues on R<sup>2</sup>', t => {
      t.to(L, { gr: 1 }, { dur: 0.6 });
      t.to(L, { sw: 1 }, { dur: 2.6, ease: 'linear' });
      F.say(t, n, 'Explains why Real Spectral Theorem (7.29) restricts to self-adjoint operators: this normal S has no real eigenvalues.');
    });
    s.step('7A.11(c) Case 2 (F = C): λ<sup>2</sup> + 1 = 0 ⇔ λ = i or λ = −i', t => {
      t.to(L, { cx: 1 }, { dur: 0.9 });
      F.say(t, n, 'Check eigenvectors: S(i, 1) = (−1, i) = i(i, 1) and S(−i, 1) = (−1, −i) = −i(−i, 1).');
    });
    s.done();
  })();
})();
