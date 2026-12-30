/* Axler, Linear Algebra Done Right 4e, ch06x6 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, lerp } = F;
  // Colour key of the book: vector blue, image teal, map gold, scalar/norm green, subspace U purple,
  // functional maroon, null space/failure/residual red, highlight yellow. On this page U^perp is teal.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, Up: C.TEAL, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Number with at most d decimals, trailing zeros dropped.
  function fmt(x, d = 2) {
    let r = Math.round(x * Math.pow(10, d)) / Math.pow(10, d);
    if (Math.abs(r) < 1e-9) r = 0;
    return String(r);
  }
  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // The whole line through the origin of P in direction (dx, dy), clipped to P's box.
  function line(ctx, P, dx, dy, color, o = {}) {
    const n = Math.hypot(dx, dy), L = 40;
    clipP(ctx, P, () => seg(ctx, P.X(-L * dx / n), P.Y(-L * dy / n), P.X(L * dx / n), P.Y(L * dy / n), color, o));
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
  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A horizontal bar of value v at scale k (stage units per unit), starting at x.
  function bar(ctx, x, y, v, k, color, h = 14, a = 0.8) {
    if (v <= 0.0005) return;
    ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(x, y - h / 2, v * k, h); ctx.restore();
  }
  // Oblique picture of R^3: x to the right and slightly down, y receding up-right, z up.
  function proj3(ox, oy, k) {
    const f = (x, y, z) => [ox + k * (0.95 * x + 0.5 * y), oy + k * (0.22 * x - 0.3 * y - z)];
    // right-angle mark at data point c between data directions d1, d2 (s in data units)
    f.ra = (ctx, c, d1, d2, color, s = 0.22) => {
      const n1 = Math.hypot(...d1) || 1, n2 = Math.hypot(...d2) || 1;
      const a = c.map((v, i) => v + s * d1[i] / n1), b = c.map((v, i) => v + s * d2[i] / n2);
      const m = c.map((v, i) => v + s * d1[i] / n1 + s * d2[i] / n2);
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
      ctx.moveTo(...f(...a)); ctx.lineTo(...f(...m)); ctx.lineTo(...f(...b)); ctx.stroke(); ctx.restore();
    };
    return f;
  }
  // Text helper: size 13.5 unless given.
  function T(ctx, str, x, y, color, o = {}) {
    return tx(ctx, str, x, y, Object.assign({ size: 13.5, color: color || C.GREY_A }, o));
  }
  // A 2 x 2 matrix with a label on its left; returns the right edge.
  function m2(ctx, label, x, y, cells, o = {}) {
    const lw = label ? tx(ctx, label, x, y + (o.ch ?? 26), { size: 14, color: o.lc || C.GREY_A, align: 'left' }) + 8 : 0;
    const r = matrix(ctx, x + lw, y + (o.ch ?? 26) / 2 - 3, cells, { cw: o.cw ?? 34, ch: o.ch ?? 26, size: o.size ?? 14.5, color: o.color, bg: o.bg });
    return x + lw + r.W;
  }

  // ---------------------------------------------------------------- Scene 1: 6C.1-6C.4
  (function () {
    if (!document.getElementById('s-6c1-6c4-gs-split-and-parseval-converse')) return;
    const s = new Scene('#s-6c1-6c4-gs-split-and-parseval-converse');
    F.title(s, 'Exercises 6C.1-6C.4: complements of a span, Gram-Schmidt splitting, and the Parseval converse');
    const QA = proj3(140, 200, 58);
    const QB = proj3(560, 205, 68);
    const PD = plane({ x: 500, y: 300, w: 186, h: 160, xr: [-0.35, 1.35], yr: [-0.25, 1.3], grid: false });
    const QD = proj3(545, 410, 70);
    const L = F.layer(s, (ctx, p) => {
      // ---- 6C.1: a vector orthogonal to each v_k is orthogonal to their span
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 448, 206, { title: '6C.1  {v_{1}, .., v_{m}}^{⊥} = (span(v_{1}, .., v_{m}))^{⊥}', color: K.U });
        const q = QA;
        poly(ctx, [q(-1.1, -1.1, 0), q(1.5, -1.1, 0), q(1.5, 1.5, 0), q(-1.1, 1.5, 0)], K.U, { fa: 0.12 });
        T(ctx, 'span(v_{1}, v_{2})', q(-1.1, -1.1, 0)[0] + 4, q(-1.1, -1.1, 0)[1] + 18, K.U, { align: 'left' });
        seg(ctx, ...q(0, 0, -0.55), ...q(0, 0, 1.9), K.Up, { width: 1.6, dash: [6, 5] });
        T(ctx, '{v_{1}, v_{2}}^{⊥}', q(0, 0, 1.9)[0] + 8, q(0, 0, 1.9)[1] + 4, K.Up, { align: 'left' });
        const v1 = [1.2, -0.6, 0], v2 = [-0.4, 1.3, 0], th = 3.6 + 5.5 * p.ph, cv = [1.05 * Math.cos(th), 1.05 * Math.sin(th), 0];
        q.ra(ctx, [0, 0, 0], v1, [0, 0, 1], C.GREY_B, 0.16);
        q.ra(ctx, [0, 0, 0], v2, [0, 0, 1], C.GREY_B, 0.16);
        q.ra(ctx, [0, 0, 0], cv, [0, 0, 1], K.hi, 0.28);
        vec(ctx, ...q(0, 0, 0), ...q(...cv), K.U, { width: 2.6 });
        vec(ctx, ...q(0, 0, 0), ...q(...v1), K.v, { width: 3 });
        vec(ctx, ...q(0, 0, 0), ...q(...v2), K.v, { width: 3 });
        vec(ctx, ...q(0, 0, 0), ...q(0, 0, 1.35), K.Up, { width: 3.2 });
        T(ctx, 'v_{1}', q(...v1)[0] + 6, q(...v1)[1] + 8, K.v, { size: 15, align: 'left' });
        T(ctx, 'v_{2}', q(...v2)[0] + 4, q(...v2)[1] - 10, K.v, { size: 15 });
        T(ctx, 'w', q(0, 0, 1.35)[0] - 8, q(0, 0, 1.35)[1] + 4, K.Up, { size: 15, align: 'right' });
        const ce = q(...cv.map(c => c * 1.25));
        T(ctx, 'a_{1}v_{1} + a_{2}v_{2}', ce[0], ce[1] - 12, K.U, { size: 13 });
        const cx = 372;
        T(ctx, '⟨v_{1}, w⟩ = 0,  ⟨v_{2}, w⟩ = 0', cx, 100, K.Up);
        T(ctx, '⟨a_{1}v_{1} + a_{2}v_{2}, w⟩', cx, 128);
        T(ctx, '= a_{1}⟨v_{1}, w⟩ + a_{2}⟨v_{2}, w⟩', cx, 150);
        T(ctx, '= a_{1}·0 + a_{2}·0 = 0', cx, 172, K.s);
        T(ctx, 'span ⊇ list reverses: (span)^{⊥} ⊆ list^{⊥}', cx, 204, C.GREY_B, { size: 13 });
        T(ctx, 'slot-1 linearity: list^{⊥} ⊆ (span)^{⊥}', cx, 226, K.hi, { size: 13 });
      });
      // ---- 6C.2: Gram-Schmidt on u_1, u_2, v_1 in R^3
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 488, 50, 448, 206, { title: '6C.2  Gram-Schmidt on u_{1}, .., u_{m}, v_{1}, .., v_{n}', color: K.v });
        const q = QB, u1 = [1.6, 0, 0], u2 = [0.9, 1.4, 0], v1 = [0.5, 0.6, 1.4];
        poly(ctx, [q(-0.5, -0.5, 0), q(2.0, -0.5, 0), q(2.0, 1.9, 0), q(-0.5, 1.9, 0)], K.U, { fa: 0.12 });
        T(ctx, 'U', q(2.0, 1.9, 0)[0] - 14, q(2.0, 1.9, 0)[1] + 12, K.U, { size: 15, align: 'right' });
        seg(ctx, ...q(0, 0, -0.45), ...q(0, 0, 1.6), K.Up, { width: 1.6, dash: [6, 5] });
        T(ctx, 'U^{⊥}', q(0, 0, 1.6)[0] - 8, q(0, 0, 1.6)[1] + 4, K.Up, { align: 'right' });
        fade(ctx, p.gs, () => {
          seg(ctx, ...q(...v1), ...q(0.5, 0.6, 0), K.bad, { width: 1.6, dash: [4, 4] });
          dot(ctx, ...q(0.5, 0.6, 0), K.U, 3.5);
          q.ra(ctx, [0.5, 0.6, 0], [0, 0, 1], [1, 0, 0], K.hi, 0.18);
        });
        vec(ctx, ...q(0, 0, 0), ...q(...u1), C.GREY_B, { width: 2.4 });
        vec(ctx, ...q(0, 0, 0), ...q(...u2), C.GREY_B, { width: 2.4 });
        vec(ctx, ...q(0, 0, 0), ...q(...v1), K.v, { width: 2.6 });
        T(ctx, 'u_{1}', q(...u1)[0] + 4, q(...u1)[1] + 14, C.GREY_B, { align: 'left' });
        T(ctx, 'u_{2}', q(...u2)[0] + 8, q(...u2)[1] + 2, C.GREY_B, { align: 'left' });
        T(ctx, 'v_{1}', q(...v1)[0] + 6, q(...v1)[1] - 4, K.v, { size: 15, align: 'left' });
        fade(ctx, p.gs, () => {
          vec(ctx, ...q(0, 0, 0), ...q(1, 0, 0), K.U, { width: 4, u: p.gs });
          vec(ctx, ...q(0, 0, 0), ...q(0, 1, 0), K.U, { width: 4, u: p.gs });
          vec(ctx, ...q(0, 0, 0), ...q(0, 0, 1), K.Up, { width: 4, u: p.gs });
          q.ra(ctx, [0, 0, 0], [1, 0, 0], [0, 1, 0], K.hi, 0.16);
          T(ctx, 'e_{1}', q(0.55, 0, 0)[0] + 2, q(0.55, 0, 0)[1] + 16, K.U, { size: 14.5 });
          T(ctx, 'e_{2}', q(0, 1, 0)[0] - 6, q(0, 1, 0)[1] - 8, K.U, { size: 14.5, align: 'right' });
          T(ctx, 'f_{1}', q(0, 0, 1)[0] + 8, q(0, 0, 1)[1] + 2, K.Up, { size: 14.5, align: 'left' });
        });
        const cx = 852;
        T(ctx, 'u_{1} = (1.6, 0, 0)', cx, 96, C.GREY_B, { size: 13 });
        T(ctx, 'u_{2} = (0.9, 1.4, 0)', cx, 116, C.GREY_B, { size: 13 });
        T(ctx, 'v_{1} = (0.5, 0.6, 1.4)', cx, 136, K.v, { size: 13 });
        fade(ctx, 0.25 + 0.75 * p.gs, () => {
          T(ctx, 'e_{1}, e_{2} = (1, 0, 0), (0, 1, 0)', cx, 164, K.U, { size: 13 });
          T(ctx, 'f_{1} = (0, 0, 1) ⊥ e_{1}, e_{2}', cx, 184, K.Up, { size: 13 });
          T(ctx, 'span(e_{1}, e_{2}) = U', cx, 208, K.U);
          T(ctx, 'f_{1} ∈ U^{⊥},  dim U^{⊥} = 3 - 2 = 1', cx, 232, K.s);
        });
      });
      // ---- 6C.3: explicit orthogonal rows in R^4
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 24, 266, 448, 206, { color: K.U });
        T(ctx, '6C.3  U = span((1, 2, 3, -4), (-5, 4, 3, 2)) in R^{4}', 248, 286, K.U, { size: 14.5, font: 'sans', bold: true });
        const rows = [
          ['u_{1}', ['1', '2', '3', '-4'], K.U],
          ['u_{2}', ['-5', '4', '3', '2'], C.GREY_C],
          ['15g', ['-77', '56', '39', '38'], K.U],
          ['n_{1}', ['1', '0', '1', '1'], K.Up],
          ['n_{2}', ['13', '27', '-17', '4'], K.Up]
        ];
        rows.forEach(([lab, vals, col], i) => {
          const y = 302 + i * 28;
          T(ctx, lab, 66, y + 11, col, { size: 14, align: 'right' });
          slots(ctx, 74, y, vals, { cw: 37, ch: 22, gap: 4, size: 13.5, color: col, textColor: col === C.GREY_C ? C.GREY_B : C.WHITE });
        });
        T(ctx, '15g = 15u_{2} - 2u_{1},  ⟨u_{2}, u_{1}⟩ = 4', 136, 452, C.GREY_B, { size: 13 });
        // Gram matrix of the four kept rows
        const G = [['30', '0', '0', '0'], ['0', '12030', '0', '0'], ['0', '0', '3', '0'], ['0', '0', '0', '1203']];
        fade(ctx, 0.3 + 0.7 * p.gr, () => {
          T(ctx, '⟨r_{i}, r_{j}⟩ for u_{1}, 15g, n_{1}, n_{2}', 356, 310, C.GREY_B, { size: 13 });
          matrix(ctx, 254, 324, G, { cw: 50, ch: 26, size: 13.5,
            color: (r, c) => (r === c ? (r < 2 ? K.U : K.Up) : K.s),
            bg: (r, c) => (r !== c && ((r < 2) !== (c < 2)) && p.gr > 0.5 ? K.hi : null) });
          T(ctx, 'U block ⊥ U^{⊥} block: all zero', 356, 446, K.hi, { size: 13 });
        });
      });
      // ---- 6C.4: the converse to Parseval
      fade(ctx, 0.55 + 0.45 * p.eD, () => {
        panel(ctx, 488, 266, 448, 206, { title: '6C.4  ‖e_{k}‖ = 1 and ‖v‖^{2} = Σ |⟨v, e_{k}⟩|^{2} for all v', color: K.s });
        fade(ctx, 1 - p.d5, () => {
          const A = (x, y) => [PD.X(x), PD.Y(y)];
          const th = (60 + 30 * p.th) * Math.PI / 180, c = Math.cos(th);
          ctx.save(); ctx.beginPath(); ctx.arc(PD.X(0), PD.Y(0), PD.k, -Math.PI / 2 - 0.15, 0.15); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.3; ctx.stroke(); ctx.restore();
          seg(ctx, PD.X(-0.3), PD.Y(0), PD.X(1.3), PD.Y(0), C.GREY_D, { width: 1.2 });
          seg(ctx, PD.X(0), PD.Y(-0.2), PD.X(0), PD.Y(1.25), C.GREY_D, { width: 1.2 });
          seg(ctx, ...A(Math.cos(th), Math.sin(th)), ...A(c, 0), C.GREY_B, { width: 1.3, dash: [3, 3] });
          if (c > 0.02) {
            seg(ctx, ...A(0, -0.03), ...A(c, -0.03), K.bad, { width: 4 });
            ra(ctx, ...A(c, 0), ...A(0, 0), ...A(c, 1), K.hi, 7);
            T(ctx, '⟨e_{1}, e_{2}⟩ = ' + fmt(c), A(c / 2, 0)[0] + 8, A(0, -0.03)[1] + 16, K.bad, { size: 13 });
          } else ra(ctx, ...A(0, 0), ...A(1, 0), ...A(0, 1), K.hi, 10);
          ctx.save(); ctx.beginPath(); ctx.arc(PD.X(0), PD.Y(0), 22, -th, 0); ctx.strokeStyle = K.s; ctx.lineWidth = 1.5; ctx.stroke(); ctx.restore();
          T(ctx, fmt(60 + 30 * p.th, 0) + '°', PD.X(0) + 26, PD.Y(0) - 16, K.s, { size: 13, align: 'left' });
          vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3 });
          vec(ctx, ...A(0, 0), ...A(Math.cos(th), Math.sin(th)), K.v, { width: 3 });
          T(ctx, 'e_{1}', A(1, 0)[0] - 2, A(1, 0)[1] - 14, K.v, { size: 15 });
          T(ctx, 'e_{2}', A(Math.cos(th), Math.sin(th))[0] + 10, A(Math.cos(th), Math.sin(th))[1] + 2, K.v, { size: 15, align: 'left' });
          // bars for v = e_1
          const bx = 790, k = 110;
          T(ctx, 'test v = e_{1} (V = R^{2}, n = 2):', 812, 314, C.GREY_A);
          T(ctx, '‖e_{1}‖^{2}', bx - 8, 344, K.s, { align: 'right' });
          bar(ctx, bx, 344, 1, k, K.s);
          T(ctx, 'Σ|⟨e_{1}, e_{k}⟩|^{2}', bx - 8, 374, C.GREY_A, { align: 'right' });
          bar(ctx, bx, 374, 1, k, K.s, 14, 0.55);
          bar(ctx, bx + k, 374, c * c, k, K.bad, 14, 0.9);
          seg(ctx, bx + k, 330, bx + k, 388, K.hi, { width: 1.4, dash: [4, 3] });
          T(ctx, '1 = 1 + |⟨e_{1}, e_{2}⟩|^{2}', 812, 408, C.GREY_A);
          fade(ctx, 1 - p.th, () => T(ctx, 'at 60°: 1 + 0.25 = 1.25 ≠ 1', 812, 432, K.bad));
          fade(ctx, p.th, () => T(ctx, 'so ⟨e_{1}, e_{2}⟩ = 0: orthonormal', 812, 432, K.s, { bold: true }));
        });
        fade(ctx, p.d5, () => {
          const q = QD, h = 1.3 * (1 - p.wk);
          poly(ctx, [q(-0.4, -0.5, 0), q(1.5, -0.5, 0), q(1.5, 1.6, 0), q(-0.4, 1.6, 0)], K.U, { fa: 0.12 });
          T(ctx, 'U = span(e_{1}, e_{2})', q(1.5, -0.5, 0)[0] - 4, q(1.5, -0.5, 0)[1] + 14, K.U, { align: 'right' });
          vec(ctx, ...q(0, 0, 0), ...q(1, 0, 0), K.v, { width: 3 });
          vec(ctx, ...q(0, 0, 0), ...q(0, 1, 0), K.v, { width: 3 });
          T(ctx, 'e_{1}', q(1, 0, 0)[0] + 8, q(1, 0, 0)[1] - 4, K.v, { size: 15, align: 'left' });
          T(ctx, 'e_{2}', q(0, 1, 0)[0] + 10, q(0, 1, 0)[1] - 2, K.v, { size: 15, align: 'left' });
          if (h > 0.05) {
            q.ra(ctx, [0, 0, 0], [1, 0, 0], [0, 0, 1], K.hi, 0.16);
            vec(ctx, ...q(0, 0, 0), ...q(0, 0, h), K.bad, { width: 3.2 });
            T(ctx, 'w ∈ U^{⊥}', q(0, 0, h)[0] - 8, q(0, 0, h)[1] + 4, K.bad, { align: 'right' });
          } else dot(ctx, ...q(0, 0, 0), K.hi, 5.5);
          const cx = 812;
          T(ctx, '⟨w, e_{1}⟩ = ⟨w, e_{2}⟩ = 0', cx, 318, K.bad);
          T(ctx, '‖w‖^{2} = Σ |⟨w, e_{k}⟩|^{2} = 0', cx, 344);
          T(ctx, 'so w = 0:  U^{⊥} = {0}', cx, 372, K.s);
          T(ctx, 'U is finite-dimensional,', cx, 404, C.GREY_B);
          T(ctx, 'so U = V by 6.54', cx, 426, K.s, { bold: true });
          T(ctx, 'e_{1}, .., e_{n}: orthonormal basis of V', cx, 452, K.hi, { size: 13 });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, eD: 0, ph: 0, gs: 0, gr: 0, th: 0, d5: 0, wk: 0 });
    const n = F.note(s, 'Conversely, if ⟨v_{k}, w⟩ = 0 for all k, 1st-slot linearity gives ⟨sum a_{k} v_{k}, w⟩ = 0, so w is in (span)^{⊥}.');
    s.step('6C.1 {v<sub>1</sub>, …, v<sub>m</sub>} ⊆ span(v<sub>1</sub>, …, v<sub>m</sub>) gives (span)<sup>⊥</sup> ⊆ {v<sub>1</sub>, …, v<sub>m</sub>}<sup>⊥</sup> by 6.48(e)', t => {
      t.to(L, { ph: 1 }, { dur: 2.2 });
      F.say(t, n, 'Conversely, if ⟨v_{k}, w⟩ = 0 for all k, 1st-slot linearity gives ⟨sum a_{k} v_{k}, w⟩ = 0, so w is in (span)^{⊥}.');
    });
    s.step('6C.2 GS (6.32) gives ONB e<sub>1</sub>, …, e<sub>m</sub>, f<sub>1</sub>, …, f<sub>n</sub> of V with span(e<sub>1</sub>, …, e<sub>m</sub>) = span(u<sub>1</sub>, …, u<sub>m</sub>) = U (6.33).', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { gs: 1 }, { dur: 1.4 });
      F.say(t, n, 'Each f_{j} ⊥ e_{1}, …, e_{m} ⇒ f_{j} ∈ U^{⊥} (6C.1); f_{1}, …, f_{n} has length n = dim U^{⊥} (6.51), so it is an ONB.');
    });
    s.step('6C.3 In R<sup>4</sup>, u<sub>1</sub> = (1,2,3,−4) (‖u<sub>1</sub>‖<sup>2</sup>=30), u<sub>2</sub> = (−5,4,3,2) (⟨u<sub>2</sub>,u<sub>1</sub>⟩=4): 15 f = 15 u<sub>2</sub> − 2 u<sub>1</sub> = (−77, 56, 39, 38).', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { gr: 1 }, { dur: 1.2 });
      F.say(t, n, 'Solve U^{⊥}: w+2x+3y-4z=0, −5w+4x+3y+2z=0 → n_{1} = (1,0,1,1) and n_{2} = (13,27,−17,4), which is orthogonal to n_{1}.');
    });
    s.step('6C.4 First fix j ∈ {1, …, n} and plug v = e<sub>j</sub> (with ‖e<sub>j</sub>‖ = 1) into ‖v‖<sup>2</sup> = Σ<sub>k=1</sub><sup>n</sup> |⟨v, e<sub>k</sub>⟩|<sup>2</sup>.', t => {
      t.to(L, { eC: 0, eD: 1 }, { dur: 0.9 });
      t.then(0.2);
      t.to(L, { th: 1 }, { dur: 1.6 });
      F.say(t, n, '1 = ‖e_{j}‖^{2} = 1^{2} + Σ_{k ≠ j} |⟨e_{j}, e_{k}⟩|^{2} ⇒ ⟨e_{j}, e_{k}⟩ = 0 for all k ≠ j.');
    });
    s.step('6C.4 Next let U = span(e<sub>1</sub>, …, e<sub>n</sub>) (finite-dim.): if w ∈ U<sup>⊥</sup>, ‖w‖<sup>2</sup> = sum |⟨w, e<sub>k</sub>⟩|<sup>2</sup> = 0, so U<sup>⊥</sup> = {0}.', t => {
      t.to(L, { d5: 1 }, { dur: 1 });
      t.then(0.2);
      t.to(L, { wk: 1 }, { dur: 1.4 });
      F.say(t, n, 'By Theorem 6.54, U = V, so orthonormal e_{1}, …, e_{n} spans V and is an orthonormal basis of V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 6C.5-6C.8
  (function () {
    if (!document.getElementById('s-6c5-6c8-projection-algebra-and-riesz')) return;
    const s = new Scene('#s-6c5-6c8-projection-algebra-and-riesz');
    F.title(s, 'Exercises 6C.5-6C.8: P_{U⊥} = I - P_{U}, factoring T, P_{X}P_{Y} = 0, and P_{U}v as a Riesz vector');
    const PA = plane({ x: 34, y: 78, w: 236, h: 172, xr: [-1.6, 2.7], yr: [-0.3, 3.3] });
    const PB1 = plane({ x: 500, y: 76, w: 186, h: 112, xr: [-0.5, 2.6], yr: [-1.3, 1.5], grid: false });
    const PB2 = plane({ x: 748, y: 76, w: 180, h: 112, xr: [-0.5, 4.9], yr: [-0.4, 2.8], grid: false });
    const PC = plane({ x: 34, y: 292, w: 220, h: 172, xr: [-0.9, 3.5], yr: [-1.5, 2.5] });
    const QD = proj3(556, 426, 44);
    const L = F.layer(s, (ctx, p) => {
      // ---- 6C.5
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 448, 206, { title: '6C.5  P_{U⊥} = I - P_{U}', color: K.U });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        line(ctx, PA, 2, 1, K.U, { width: 2.4 });
        line(ctx, PA, -1, 2, K.Up, { width: 2, dash: [6, 5] });
        T(ctx, 'U', A(2.55, 1.28)[0], A(2.55, 1.28)[1] - 12, K.U, { size: 15 });
        T(ctx, 'U^{⊥}', A(-1.45, 2.9)[0] + 10, A(-1.45, 2.9)[1], K.Up, { size: 14, align: 'left' });
        ra(ctx, ...A(0, 0), ...A(2, 1), ...A(-1, 2), K.hi, 9);
        seg(ctx, ...A(2, 1), ...A(1, 3), C.GREY_C, { width: 1.3, dash: [4, 4] });
        seg(ctx, ...A(-1, 2), ...A(1, 3), C.GREY_C, { width: 1.3, dash: [4, 4] });
        vec(ctx, ...A(0, 0), ...A(2, 1), K.U, { width: 3.4 });
        vec(ctx, ...A(0, 0), ...A(-1, 2), K.Up, { width: 3.4 });
        vec(ctx, ...A(0, 0), ...A(1, 3), K.v, { width: 3 });
        // the residual v - P_U v slides from P_U v down onto w
        const sx = 2 * (1 - p.sl), sy = 1 * (1 - p.sl);
        vec(ctx, ...A(sx, sy), ...A(sx - 1, sy + 2), K.bad, { width: 2.2, dash: [6, 4] });
        T(ctx, 'v', A(1, 3)[0] + 8, A(1, 3)[1] + 4, K.v, { size: 15, align: 'left' });
        T(ctx, 'u = P_{U}v', A(2, 1)[0] - 2, A(2, 1)[1] + 24, K.U, { size: 13.5, align: 'left' });
        T(ctx, 'w', A(-1, 2)[0] - 8, A(-1, 2)[1] + 2, K.Up, { size: 15, align: 'right' });
        fade(ctx, 1 - p.sl, () => T(ctx, 'v - P_{U}v', A(1.5, 2)[0] + 8, A(1.5, 2)[1] + 4, K.bad, { size: 13, align: 'left' }));
        const cx = 374;
        T(ctx, 'U = span((2, 1)),  v = (1, 3)', cx, 96);
        T(ctx, 'P_{U}v = (5/5)(2, 1) = (2, 1)', cx, 122, K.U);
        T(ctx, 'v - P_{U}v = (-1, 2) = w', cx, 146, K.bad);
        T(ctx, 'v = w + u,  w ∈ U^{⊥}', cx, 176, K.Up);
        T(ctx, 'u ∈ U = (U^{⊥})^{⊥}  (6.52)', cx, 198, K.U);
        fade(ctx, 0.3 + 0.7 * p.sl, () => T(ctx, 'P_{U⊥}v = w = (I - P_{U})v', cx, 230, K.s, { size: 14, bold: true }));
      });
      // ---- 6C.6
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 488, 50, 448, 206, { color: K.T });
        T(ctx, '6C.6  T = TP_{(null T)⊥} = P_{range T}T', 712, 68, K.T, { size: 14.5, font: 'sans', bold: true });
        const A = (x, y) => [PB1.X(x), PB1.Y(y)], B = (x, y) => [PB2.X(x), PB2.Y(y)];
        PB1.draw(ctx); PB2.draw(ctx);
        line(ctx, PB1, 1, -1, K.bad, { width: 2.6 });
        line(ctx, PB1, 1, 1, K.U, { width: 2, dash: [6, 4] });
        line(ctx, PB2, 2, 1, K.w, { width: 2.6 });
        T(ctx, 'null T', A(1.3, -1.3)[0] + 6, A(1.3, -1.3)[1] - 4, K.bad, { size: 13, align: 'left' });
        T(ctx, '(null T)^{⊥}', A(1.4, 1.4)[0] + 4, A(1.4, 1.4)[1] + 4, K.U, { size: 13, align: 'left' });
        T(ctx, 'range T', B(2.2, 1.1)[0] + 6, B(2.2, 1.1)[1] + 14, K.w, { size: 13, align: 'left' });
        T(ctx, 'V', PB1.x + 4, PB1.y + 8, C.GREY_B, { size: 14, align: 'left' });
        T(ctx, 'W', PB2.x + 4, PB2.y + 8, C.GREY_B, { size: 14, align: 'left' });
        seg(ctx, ...A(2, 0), ...A(1, 1), K.bad, { width: 1.6, dash: [4, 3] });
        ra(ctx, ...A(1, 1), ...A(0, 0), ...A(2, 0), K.hi, 7);
        vec(ctx, ...A(0, 0), ...A(2, 0), K.v, { width: 2.8 });
        vec(ctx, ...A(0, 0), ...A(1, 1), K.U, { width: 2.8 });
        T(ctx, 'v', A(2, 0)[0] + 2, A(2, 0)[1] + 13, K.v, { size: 14.5 });
        T(ctx, 'Pv', A(1, 1)[0] - 6, A(1, 1)[1] - 8, K.U, { size: 14, align: 'right' });
        fade(ctx, 0.3 + 0.7 * p.t6, () => {
          bow(ctx, 690, 112, 744, 112, K.T, { bend: -16, u: 0.2 + 0.8 * p.t6, width: 2 });
          T(ctx, 'T', 717, 134, K.T, { size: 15 });
          vec(ctx, ...B(0, 0), ...B(4, 2), K.w, { width: 3, u: p.t6 });
          if (p.t6 > 0.9) {
            ctx.save(); ctx.beginPath(); ctx.arc(B(4, 2)[0] + 2, B(4, 2)[1] - 12, 8, 0.9, 2 * Math.PI + 0.3); ctx.strokeStyle = K.U; ctx.lineWidth = 1.5; ctx.stroke(); ctx.restore();
            T(ctx, 'Tv = T(Pv)', B(4, 2)[0] - 14, B(4, 2)[1] - 8, K.w, { size: 13, align: 'right' });
          }
        });
        T(ctx, 'T(x, y) = (2x + 2y, x + y),  v = (2, 0),  Pv = (1, 1)', 712, 206, C.GREY_A, { size: 13 });
        T(ctx, 'v - Pv = (1, -1) ∈ null T,  so Tv = T(Pv) = (4, 2)', 712, 226, K.bad, { size: 13 });
        T(ctx, '(4, 2) ∈ range T = span((2, 1)):  P_{range T}Tv = Tv', 712, 246, K.w, { size: 13 });
      });
      // ---- 6C.7
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 24, 266, 448, 206, { title: '6C.7  P_{X}P_{Y} = 0  ⇔  ⟨x, y⟩ = 0 on X × Y', color: K.U });
        PC.draw(ctx);
        const A = (x, y) => [PC.X(x), PC.Y(y)];
        line(ctx, PC, 1, 2, K.U, { width: 2.4 });
        line(ctx, PC, 2, -1, K.Up, { width: 2.4 });
        T(ctx, 'X', A(1.15, 2.3)[0] + 8, A(1.15, 2.3)[1], K.U, { size: 15, align: 'left' });
        T(ctx, 'Y', A(3.0, -1.5)[0] + 4, A(3.0, -1.5)[1] - 10, K.Up, { size: 15, align: 'left' });
        ra(ctx, ...A(0, 0), ...A(1, 2), ...A(2, -1), K.hi, 9);
        vec(ctx, ...A(0, 0), ...A(3, 1), K.v, { width: 3 });
        T(ctx, 'v', A(3, 1)[0] + 6, A(3, 1)[1] - 6, K.v, { size: 15, align: 'left' });
        const u1 = Math.min(1, p.c7 * 2), u2 = Math.max(0, p.c7 * 2 - 1);
        seg(ctx, ...A(3, 1), ...A(lerp(3, 2, u1), lerp(1, -1, u1)), C.GREY_B, { width: 1.4, dash: [4, 3] });
        fade(ctx, u1, () => {
          vec(ctx, ...A(0, 0), ...A(2, -1), K.Up, { width: 3.2 });
          ra(ctx, ...A(2, -1), ...A(0, 0), ...A(3, 1), K.hi, 7);
          T(ctx, 'P_{Y}v', A(2, -1)[0] + 6, A(2, -1)[1] + 12, K.Up, { size: 13.5, align: 'left' });
        });
        fade(ctx, u2, () => {
          seg(ctx, ...A(2, -1), ...A(lerp(2, 0, u2), lerp(-1, 0, u2)), K.bad, { width: 1.6, dash: [4, 3] });
          dot(ctx, ...A(0, 0), K.bad, 5);
          T(ctx, 'P_{X}P_{Y}v = 0', A(0, 0)[0] + 4, A(0, 0)[1] + 38, K.bad, { size: 13 });
        });
        const cx = 362;
        T(ctx, 'X = span((1, 2))', cx, 306, K.U);
        T(ctx, 'Y = span((2, -1))', cx, 328, K.Up);
        T(ctx, '⟨(1, 2), (2, -1)⟩ = 2 - 2 = 0', cx, 352);
        T(ctx, 'Y ⊆ X^{⊥} = null P_{X}  (6.57e)', cx, 376, K.bad);
        T(ctx, 'v = (3, 1):  P_{Y}v = (2, -1)', cx, 404, K.Up);
        T(ctx, 'P_{X}(2, -1) = 0', cx, 426, K.bad);
        T(ctx, 'so P_{X}P_{Y} = 0', cx, 450, K.s, { bold: true });
      });
      // ---- 6C.8
      fade(ctx, 0.55 + 0.45 * p.eD, () => {
        panel(ctx, 488, 266, 448, 206, { title: '6C.8  φ(u) = ⟨u, v⟩ on U is represented by P_{U}v', color: K.phi });
        const q = QD, v = [1, 2, 2], pv = [1, 2, 0], u = [2, -0.5, 0];
        poly(ctx, [q(-0.5, -0.8, 0), q(2.6, -0.8, 0), q(2.6, 2.6, 0), q(-0.5, 2.6, 0)], K.U, { fa: 0.12 });
        T(ctx, 'U', q(2.6, 2.6, 0)[0] - 14, q(2.6, 2.6, 0)[1] + 12, K.U, { size: 15, align: 'right' });
        fade(ctx, 0.25 + 0.75 * p.r8, () => {
          seg(ctx, ...q(...v), ...q(1, 2, 2 - 2 * (0.15 + 0.85 * p.r8)), K.bad, { width: 2, dash: [5, 4] });
          T(ctx, 'v - P_{U}v', q(1, 2, 1)[0] + 8, q(1, 2, 1)[1], K.bad, { size: 13, align: 'left' });
        });
        fade(ctx, p.r8, () => {
          q.ra(ctx, pv, [0, 0, 1], [1, 0, 0], K.hi, 0.22);
          q.ra(ctx, pv, [0, 0, 1], [0, 1, 0], K.hi, 0.22);
        });
        vec(ctx, ...q(0, 0, 0), ...q(...u), K.U, { width: 2.6 });
        T(ctx, 'u', q(...u)[0] + 4, q(...u)[1] + 13, K.U, { size: 15 });
        vec(ctx, ...q(0, 0, 0), ...q(...pv), K.U, { width: 3.2 });
        vec(ctx, ...q(0, 0, 0), ...q(...v), K.v, { width: 3 });
        T(ctx, 'v', q(...v)[0] + 6, q(...v)[1] + 2, K.v, { size: 15, align: 'left' });
        T(ctx, p.wq > 0.9 ? 'w = P_{U}v' : 'P_{U}v', q(...pv)[0] + 8, q(...pv)[1] + 8, p.wq > 0.9 ? K.s : K.U, { size: 13.5, align: 'left' });
        // a candidate representer w in U slides to P_U v
        fade(ctx, p.w5, () => {
          const w = [lerp(2.3, 1, p.wq), lerp(0.7, 2, p.wq), 0];
          if (p.wq < 0.97) vec(ctx, ...q(...pv), ...q(...w), K.bad, { width: 2, head: 7 });
          vec(ctx, ...q(0, 0, 0), ...q(...w), K.phi, { width: 2.6 });
          if (p.wq < 0.9) T(ctx, 'w', q(...w)[0] + 6, q(...w)[1] + 12, K.phi, { size: 15, align: 'left' });
        });
        const cx = 840;
        T(ctx, 'U = {z = 0},  v = (1, 2, 2)', cx, 306, K.v, { size: 13 });
        T(ctx, 'P_{U}v = (1, 2, 0)', cx, 328, K.U, { size: 13 });
        T(ctx, 'v - P_{U}v = (0, 0, 2) ∈ U^{⊥}', cx, 350, K.bad, { size: 13 });
        fade(ctx, 1 - p.w5, () => {
          T(ctx, 'u = (2, -1/2, 0) ∈ U:', cx, 380, K.U, { size: 13 });
          T(ctx, '⟨u, v⟩ = 2 - 1 + 0 = 1', cx, 402, C.GREY_A, { size: 13 });
          T(ctx, '⟨u, P_{U}v⟩ = 2 - 1 = 1', cx, 424, C.GREY_A, { size: 13 });
          T(ctx, 'φ(u) = ⟨u, P_{U}v⟩ on U', cx, 450, K.phi, { bold: true });
        });
        fade(ctx, p.w5, () => {
          T(ctx, 'if also φ(u) = ⟨u, w⟩, w ∈ U:', cx, 380, K.phi, { size: 13 });
          T(ctx, '⟨u, w - P_{U}v⟩ = 0 for all u ∈ U', cx, 402, C.GREY_A, { size: 13 });
          T(ctx, 'u = w - P_{U}v gives norm 0', cx, 424, K.bad, { size: 13 });
          T(ctx, 'w = P_{U}v', cx, 450, K.s, { bold: true });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, eD: 0, sl: 0, t6: 0, c7: 0, r8: 0, w5: 0, wq: 0 });
    const n = F.note(s, 'Write v = u + w = w + u (w ∈ U^{⊥}, u ∈ U = (U^{⊥})^{⊥}): P_{U⊥}v = w = v − P_{U} v.');
    s.step('6C.5 Since dim V &lt; ∞, dim U<sup>⊥</sup> &lt; ∞ (6.51) and (U<sup>⊥</sup>)<sup>⊥</sup> = U (6.52)', t => {
      t.to(L, { sl: 1 }, { dur: 1.6 });
      F.say(t, n, 'Write v = u + w = w + u (w ∈ U^{⊥}, u ∈ U = (U^{⊥})^{⊥}): P_{U⊥}v = w = v − P_{U} v.');
    });
    s.step('6C.6 For any v ∈ V, v − P<sub>(null T)<sup>⊥</sup></sub>v lies in ((null T)<sup>⊥</sup>)<sup>⊥</sup> = null T (6.57f, 6.52), so Tv = T P<sub>(null T)<sup>⊥</sup></sub> v.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { t6: 1 }, { dur: 1.5 });
      F.say(t, n, 'And for any v ∈ V, Tv lies in range T (finite-dim since dim V < ∞), so P_{range T} Tv = Tv (6.57b).');
    });
    s.step('6C.7 (⇐): If ⟨x, y⟩ = 0 for all x ∈ X, y ∈ Y, then Y ⊆ X<sup>⊥</sup> = null P<sub>X</sub> (6.57e), so P<sub>X</sub> P<sub>Y</sub> = 0.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { c7: 1 }, { dur: 1.8 });
      F.say(t, n, '6C.7 (⇒): If P_{X} P_{Y} = 0, then for every y ∈ Y, P_{Y} y = y (6.57b) ⇒ 0 = P_{X} y, so y ∈ null P_{X} = X^{⊥}.');
    });
    s.step('6C.8 Notice P<sub>U</sub> v lies in U, and by Theorem 6.57(f) v − P<sub>U</sub> v lies in U<sup>⊥</sup>', t => {
      t.to(L, { eC: 0, eD: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { r8: 1 }, { dur: 1.3 });
      F.say(t, n, 'Thus for every u ∈ U, ⟨u, v − P_{U} v⟩ = 0 ⇒ φ(u) = ⟨u, v⟩ = ⟨u, P_{U} v⟩.');
    });
    s.step('6C.8 By uniqueness in the Riesz Representation Theorem (6.42) applied on U:', t => {
      t.to(L, { w5: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { wq: 1 }, { dur: 1.6 });
      F.say(t, n, 'Since both w ∈ U and P_{U} v ∈ U satisfy φ(u) = ⟨u, w⟩ = ⟨u, P_{U} v⟩ for all u ∈ U, uniqueness gives w = P_{U} v.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 6C.9-6C.10
  (function () {
    if (!document.getElementById('s-6c9-6c10-recognizing-orthogonal-projections')) return;
    const s = new Scene('#s-6c9-6c10-recognizing-orthogonal-projections');
    F.title(s, 'Exercises 6C.9-6C.10: when is an idempotent P^{2} = P an orthogonal projection?');
    const P9 = plane({ x: 34, y: 78, w: 428, h: 222, xr: [-2.6, 3.8], yr: [-0.6, 3.0] });
    const P10 = plane({ x: 498, y: 78, w: 428, h: 222, xr: [-2.6, 3.8], yr: [-0.6, 3.0] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 6C.9: P(x, y) = (x + s y, 0), range P = x-axis, null P = span((-s, 1))
      fade(ctx, 0.55 + 0.45 * p.e9, () => {
        panel(ctx, 24, 50, 448, 422, { title: '6C.9  P^{2} = P and null P ⊥ range P  ⇒  P = P_{U}', color: K.U });
        P9.draw(ctx);
        const A = (x, y) => [P9.X(x), P9.Y(y)], sv = p.s9;
        line(ctx, P9, 1, 0, K.U, { width: 3 });
        line(ctx, P9, -sv, 1, K.bad, { width: 2.2 });
        T(ctx, 'U = range P', A(-2.5, 0)[0], A(-2.5, 0)[1] - 14, K.U, { align: 'left' });
        T(ctx, 'null P', A(-2.6 * sv, 2.6)[0] + 10, A(-2.6 * sv, 2.6)[1], K.bad, { align: 'left' });
        // ghost of the oblique split, kept once the hypothesis turns null P upright
        fade(ctx, 0.35 * Math.min(1, (1 - sv) * 3), () => {
          vec(ctx, ...A(0, 0), ...A(3, 0), C.GREY_B, { width: 2 });
          seg(ctx, ...A(3, 0), ...A(1, 2), C.GREY_B, { width: 1.4, dash: [4, 4] });
          T(ctx, 'oblique s = 1', A(3, 0)[0], A(3, 0)[1] + 16, C.GREY_B, { size: 13 });
        });
        const px = 1 + 2 * sv;
        seg(ctx, ...A(px, 0), ...A(1, 2), K.bad, { width: 2.2, dash: [6, 4] });
        if (sv < 0.03) ra(ctx, ...A(1, 0), ...A(3, 0), ...A(1, 2), K.hi, 10);
        vec(ctx, ...A(0, 0), ...A(px, 0), K.U, { width: 3.6 });
        vec(ctx, ...A(0, 0), ...A(1, 2), K.v, { width: 3 });
        T(ctx, 'v', A(1, 2)[0] + 8, A(1, 2)[1] - 4, K.v, { size: 16, align: 'left' });
        T(ctx, 'Pv', A(px, 0)[0] - 4, A(px, 0)[1] + 16, K.U, { size: 15, align: 'right' });
        T(ctx, 'v - Pv', A((px + 1) / 2, 1)[0] + 10, A((px + 1) / 2, 1)[1], K.bad, { size: 14, align: 'left' });
        fade(ctx, p.u9, () => {
          dot(ctx, ...A(1, 0), K.hi, 6);
          T(ctx, 'P_{U}v', A(1, 0)[0] + 8, A(1, 0)[1] + 18, K.hi, { size: 14, align: 'left' });
        });
        T(ctx, 'P =', 76, 348, C.GREY_A, { size: 15, align: 'right' });
        matrix(ctx, 84, 322, [['1', fmt(sv)], ['0', '0']], { cw: 40, ch: 26, size: 15, color: (r, c) => (r === 0 && c === 1 ? (sv > 0.02 ? K.bad : K.s) : C.WHITE) });
        T(ctx, 'P^{2} = P for every s', 110, 392, K.T);
        const cx = 320;
        T(ctx, 'v = (1, 2):  Pv = (' + fmt(px) + ', 0) ∈ U', cx, 322, K.U);
        T(ctx, 'v - Pv = (' + fmt(-2 * sv) + ', 2) ∈ null P', cx, 346, K.bad);
        T(ctx, 'P(v - Pv) = Pv - P^{2}v = 0', cx, 370);
        fade(ctx, 0.25 + 0.75 * (1 - sv), () => {
          T(ctx, 's = 0: null P ⊥ range P,', cx, 398, K.s);
          T(ctx, 'so v - Pv ∈ U^{⊥}', cx, 418, K.s);
        });
        fade(ctx, 0.25 + 0.75 * p.u9, () => T(ctx, 'Pv + (v - Pv) splits v in U ⊕ U^{⊥}:  Pv = P_{U}v', 248, 450, K.hi, { size: 14, bold: true }));
      });
      // ---- 6C.10: u in range P, w in null P, the line u + aw
      fade(ctx, 0.55 + 0.45 * p.e10, () => {
        panel(ctx, 488, 50, 448, 422, { title: '6C.10  P^{2} = P and ‖Pv‖ ≤ ‖v‖  ⇒  P = P_{U}', color: K.s });
        P10.draw(ctx);
        const B = (x, y) => [P10.X(x), P10.Y(y)], sv = p.s10;
        line(ctx, P10, 1, 0, K.U, { width: 3 });
        line(ctx, P10, -sv, 1, K.bad, { width: 1.6, dash: [3, 4] });
        clipP(ctx, P10, () => circ(ctx, P10.X(0), P10.Y(0), 2 * P10.k, K.s, { fill: K.s, fa: 0.08, dash: [5, 4] }));
        T(ctx, 'radius ‖u‖ = 2', B(-1.45, 1.55)[0], B(-1.45, 1.55)[1] - 4, K.s, { size: 13, align: 'right' });
        T(ctx, 'null P', B(-2.6 * sv, 2.75)[0] + 8, B(-2.6 * sv, 2.75)[1], K.bad, { size: 13, align: 'left' });
        fade(ctx, p.l10, () => {
          clipP(ctx, P10, () => seg(ctx, ...B(2 + 1.2 * sv, -1.2), ...B(2 - 4 * sv, 4), K.T, { width: 2.2 }));
          T(ctx, 'u + aw', B(2 - 2.8 * sv, 2.8)[0] + 8, B(2 - 2.8 * sv, 2.8)[1], K.T, { size: 14, align: 'left' });
          [1, 2].forEach(a => {
            const x = 2 - a * sv, y = a;
            dot(ctx, ...B(x, y), K.T, 4);
            bow(ctx, ...B(x, y), B(2, 0)[0] + 3, B(2, 0)[1] - 6, K.T, { bend: -14 - 8 * a, width: 1.4, head: 7, dash: [4, 3] });
          });
          T(ctx, 'P', B(2.55, 1.1)[0], B(2.55, 1.1)[1], K.T, { size: 14 });
        });
        // the closest point of the line to 0 when the line is oblique
        fade(ctx, p.mn * Math.min(1, sv * 1.5), () => {
          const a = 2 * sv / (1 + sv * sv), mx = 2 - a * sv, my = a;
          vec(ctx, ...B(0, 0), ...B(mx, my), K.bad, { width: 3 });
          ra(ctx, ...B(mx, my), ...B(0, 0), ...B(2, 0), K.hi, 8);
          T(ctx, sv > 0.99 ? '√2' : fmt(Math.hypot(mx, my)), B(mx / 2, my / 2)[0] - 8, B(mx / 2, my / 2)[1] - 6, K.bad, { size: 14, align: 'right' });
        });
        if (sv < 0.03 && p.mn > 0.5) ra(ctx, ...B(2, 0), ...B(0, 0), ...B(2, 1), K.hi, 10);
        vec(ctx, ...B(0, 0), ...B(-sv, 1), K.bad, { width: 3 });
        vec(ctx, ...B(0, 0), ...B(2, 0), K.U, { width: 3.6 });
        T(ctx, 'u', B(2, 0)[0] + 6, B(2, 0)[1] + 14, K.U, { size: 16, align: 'left' });
        T(ctx, 'w', B(-sv, 1)[0] - 8, B(-sv, 1)[1] + 2, K.bad, { size: 16, align: 'right' });
        const cx = 712;
        T(ctx, 'u = (2, 0) ∈ range P,  w = (' + fmt(-sv) + ', 1) ∈ null P', cx, 322);
        fade(ctx, 0.3 + 0.7 * p.l10, () => T(ctx, 'P(u + aw) = Pu + aPw = u for every a', cx, 346, K.T));
        fade(ctx, p.mn * Math.min(1, sv * 1.5), () => {
          T(ctx, 's = 1, a = 1:  ‖P(u + w)‖ = 2 > √2 = ‖u + w‖', cx, 376, K.bad);
          T(ctx, 'this oblique P is not a contraction', cx, 400, K.bad);
        });
        fade(ctx, p.mn * (1 - Math.min(1, sv * 1.5)), () => {
          T(ctx, '‖u‖ ≤ ‖u + aw‖ for all a: the line', cx, 376, K.s);
          T(ctx, 'stays outside the open disk, tangent at u', cx, 400, K.s);
        });
        fade(ctx, 0.25 + 0.75 * p.mn * (1 - sv), () => T(ctx, '6A.6:  ⟨u, w⟩ = 0,  then 6C.9:  P = P_{range P}', cx, 444, K.hi, { size: 14, bold: true }));
      });
    }, { e9: 1, e10: 0, s9: 1, u9: 0, l10: 0, mn: 0, s10: 1 });
    const n = F.note(s, 'For every v ∈ V, write v = Pv + (v − Pv); clearly Pv in range P = U.');
    s.step('6C.9 Let U = range P (a subspace of finite-dimensional V, hence finite-dimensional)', t => {
      F.say(t, n, 'For every v ∈ V, write v = Pv + (v − Pv); clearly Pv in range P = U.');
    });
    s.step('6C.9 Check v − Pv lies in null P: P(v − Pv) = Pv − P<sup>2</sup> v = Pv − Pv = 0 (since P<sup>2</sup> = P)', t => {
      t.to(L, { s9: 0 }, { dur: 1.8 });
      F.say(t, n, 'By hypothesis of 6C.9, every vector in null P is orthogonal to every vector in range P, so v − Pv is in U^{⊥}.');
    });
    s.step('6C.9 Thus v = Pv + (v − Pv) is the unique U ⊕ U<sup>⊥</sup> decomposition of v → by Definition 6.55, Pv = P<sub>U</sub> v.', t => {
      t.to(L, { u9: 1 }, { dur: 1 });
      F.say(t, n, 'Now use 6C.9 to prove 6C.10 cleanly.');
    });
    s.step('6C.10 Assume P<sup>2</sup> = P and ‖Pv‖ ≤ ‖v‖ for all v ∈ V; pick any u ∈ range P (so Pu = u) and any w ∈ null P.', t => {
      t.to(L, { e9: 0, e10: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { l10: 1 }, { dur: 1.2 });
      F.say(t, n, 'For every scalar a ∈ F, P(u + a w) = Pu + a Pw = u + 0 = u.');
    });
    s.step('6C.10 Apply contraction hypothesis to v = u + a w: ‖u‖ = ‖P(u + a w)‖ ≤ ‖u + a w‖ for every a ∈ F.', t => {
      t.to(L, { mn: 1 }, { dur: 1 });
      t.then(0.4);
      t.to(L, { s10: 0 }, { dur: 1.8 });
      F.say(t, n, 'By Exercise 6A.6, ‖u‖ ≤ ‖u + a w‖ for all a ∈ F implies ⟨u, w⟩ = 0, so 6C.9 gives P = P_{range P}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 6C.11
  (function () {
    if (!document.getElementById('s-6c11-invariant-subspace-identity')) return;
    const s = new Scene('#s-6c11-invariant-subspace-identity');
    F.title(s, 'Exercise 6C.11: U is invariant under T exactly when P_{U}TP_{U} = TP_{U}');
    const P = plane({ x: 34, y: 92, w: 428, h: 280, xr: [-0.6, 4.6], yr: [-0.7, 2.6] });
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 24, 50, 448, 422, { color: K.U });
      T(ctx, 'picture: V = R^{2},  U = x-axis,  T(x, y) = (2x + y, y)', 248, 72, K.T, { size: 14, font: 'sans', bold: true });
      P.draw(ctx);
      const A = (x, y) => [P.X(x), P.Y(y)];
      line(ctx, P, 1, 0, K.U, { width: 3 });
      line(ctx, P, 0, 1, K.Up, { width: 1.8, dash: [6, 5] });
      T(ctx, 'U', A(4.5, 0)[0], A(4.5, 0)[1] - 12, K.U, { size: 15 });
      T(ctx, 'U^{⊥}', A(0, 2.5)[0] + 8, A(0, 2.5)[1], K.Up, { size: 14, align: 'left' });
      // forward direction: v, P_U v, T P_U v
      fade(ctx, 1 - 0.85 * p.cv, () => {
        seg(ctx, ...A(1, 2), ...A(1, 0), C.GREY_B, { width: 1.4, dash: [4, 4] });
        ra(ctx, ...A(1, 0), ...A(2, 0), ...A(1, 2), K.hi, 8);
        vec(ctx, ...A(0, 0), ...A(1, 2), K.v, { width: 3 });
        T(ctx, 'v', A(1, 2)[0] + 8, A(1, 2)[1] - 2, K.v, { size: 16, align: 'left' });
        fade(ctx, p.fw, () => {
          vec(ctx, ...A(0, 0), ...A(1 + p.fw, 0), K.w, { width: 4 });
          vec(ctx, ...A(0, 0), ...A(1, 0), K.U, { width: 3.4 });
          T(ctx, 'P_{U}v', A(0.5, 0)[0], A(0.5, 0)[1] + 16, K.U, { size: 14 });
          T(ctx, 'TP_{U}v', A(2, 0)[0], A(2, 0)[1] + 16, K.w, { size: 14 });
          if (p.fw > 0.95 && p.cv < 0.05 && p.bk < 0.05) {
            ctx.save(); ctx.beginPath(); ctx.arc(A(2, 0)[0] + 4, A(2, 0)[1] - 14, 10, 0.9, 2 * Math.PI + 0.1); ctx.strokeStyle = K.U; ctx.lineWidth = 1.6; ctx.stroke(); ctx.restore();
            T(ctx, 'P_{U} fixes it', A(2, 0)[0] + 18, A(2, 0)[1] - 26, K.U, { size: 13, align: 'left' });
          }
        });
      });
      // converse: u = (1.5, 0), Tu = (3, 0)
      fade(ctx, p.cv, () => {
        vec(ctx, A(0, 0)[0], A(0, 0)[1] - 5, A(3, 0)[0], A(0, 0)[1] - 5, K.w, { width: 3.4, u: p.tu });
        vec(ctx, A(0, 0)[0], A(0, 0)[1] - 5, A(1.5, 0)[0], A(0, 0)[1] - 5, K.U, { width: 3.4 });
        T(ctx, 'u = P_{U}u', A(0.75, 0)[0], A(0, 0)[1] - 20, K.U, { size: 14 });
        fade(ctx, p.tu, () => T(ctx, 'Tu = (3, 0) ∈ U', A(3, 0)[0], A(0, 0)[1] - 20, K.w, { size: 14 }));
      });
      // the block view: Tv and its two shadows on U
      fade(ctx, p.bk, () => {
        seg(ctx, ...A(4, 2), ...A(4, 0), C.GREY_B, { width: 1.3, dash: [4, 4] });
        vec(ctx, ...A(0, 0), ...A(4, 2), K.w, { width: 2.6 });
        T(ctx, 'Tv = (4, 2)', A(4, 2)[0] - 8, A(4, 2)[1] - 8, K.w, { size: 14, align: 'right' });
        dot(ctx, ...A(4, 0), K.bad, 5.5);
        T(ctx, 'P_{U}Tv = (4, 0)', A(4, 0)[0] - 4, A(4, 0)[1] + 18, K.bad, { size: 13.5 });
        dot(ctx, ...A(2, 0), K.s, 5.5);
        T(ctx, 'P_{U}TP_{U}v = (2, 0)', A(2, 0)[0], A(2, 0)[1] - 16, K.s, { size: 13.5 });
      });
      const cx = 248;
      fade(ctx, (1 - p.cv) * (1 - p.bk), () => {
        T(ctx, 'v = (1, 2):  P_{U}v = (1, 0),  TP_{U}v = (2, 0) ∈ U', cx, 408, C.GREY_A);
        fade(ctx, 0.3 + 0.7 * p.fw, () => T(ctx, 'P_{U}(TP_{U}v) = TP_{U}v  for every v', cx, 436, K.s, { bold: true }));
      });
      fade(ctx, p.cv * (1 - p.bk), () => {
        T(ctx, 'u ∈ U:  u = P_{U}u  (6.57b)', cx, 408, K.U);
        fade(ctx, 0.3 + 0.7 * p.tu, () => T(ctx, 'Tu = P_{U}(TP_{U}u) ∈ range P_{U} = U', cx, 436, K.s, { bold: true }));
      });
      fade(ctx, p.bk, () => {
        T(ctx, 'P_{U}T ≠ P_{U}TP_{U} here: Te_{2} = (1, 1)', cx, 408, K.bad);
        T(ctx, 'has a U-part, so U^{⊥} is not T-invariant', cx, 432, K.bad);
      });

      // ---- right: block matrices on U ⊕ U^perp
      panel(ctx, 488, 50, 448, 422, { title: 'Block matrices on V = U ⊕ U^{⊥}', color: K.T });
      const cc = (r, c, m) => m[r][c] === '0' ? C.GREY_C : (m[r][c] === 'C' ? K.bad : C.WHITE);
      const M = [['A', 'B'], ['C', 'D']];
      T(ctx, 'M(T) =', 560, 118, K.T, { size: 15, align: 'right' });
      matrix(ctx, 568, 92, M, { cw: 40, ch: 28, size: 16, color: (r, c) => cc(r, c, M), bg: (r, c) => (r === 1 && c === 0 && p.bk > 0.4 ? K.hi : null) });
      T(ctx, 'U', 588, 82, K.U, { size: 13 }); T(ctx, 'U^{⊥}', 628, 82, K.Up, { size: 13 });
      T(ctx, 'C = P_{U⊥}TP_{U}: the U^{⊥}-part of T on U', 800, 106, K.bad, { size: 13 });
      T(ctx, 'B = P_{U}TP_{U⊥}', 800, 130, C.GREY_B, { size: 13 });
      fade(ctx, 0.45 + 0.55 * Math.max(1 - p.cv, p.tu), () => {
        const a = [['A', '0'], ['C', '0']], b = [['A', '0'], ['0', '0']];
        const e1 = m2(ctx, 'TP_{U} =', 512, 168, a, { color: (r, c) => cc(r, c, a), lc: K.w });
        const e2 = m2(ctx, 'P_{U}TP_{U} =', e1 + 30, 168, b, { color: (r, c) => cc(r, c, b), lc: K.s });
        T(ctx, '?', e1 + 15, 194, K.hi, { size: 16 });
        T(ctx, 'equal  ⇔  C = 0  ⇔  T maps U into U', 712, 248, K.hi, { size: 14, bold: true });
        void e2;
      });
      fade(ctx, 0.45 + 0.55 * p.fw * (1 - p.cv), () => T(ctx, '(⇒)  U invariant: C = 0, both sides are [A 0; 0 0]', 712, 282, K.s, { size: 13 }));
      fade(ctx, 0.45 + 0.55 * p.tu, () => T(ctx, '(⇐)  equal: Tu = P_{U}(Tu) for u ∈ U', 712, 306, K.s, { size: 13 }));
      // numeric example
      const N = [['2', '1'], ['0', '1']];
      T(ctx, 'here:', 540, 360, C.GREY_B, { size: 14, align: 'right' });
      matrix(ctx, 548, 336, N, { cw: 36, ch: 26, size: 15, color: (r, c) => (r === 1 && c === 0 ? K.s : r === 0 && c === 1 ? (p.bk > 0.4 ? K.bad : C.WHITE) : C.WHITE) });
      T(ctx, 'C = 0: U is T-invariant', 700, 350, K.s, { size: 13.5, align: 'left' });
      fade(ctx, 0.35 + 0.65 * p.bk, () => {
        T(ctx, 'B = 1 ≠ 0', 700, 372, K.bad, { size: 13.5, align: 'left' });
        const c1 = [['A', 'B'], ['0', '0']];
        m2(ctx, 'P_{U}T =', 540, 398, c1, { cw: 32, ch: 24, size: 14, color: (r, c) => cc(r, c, c1), lc: K.bad });
        T(ctx, '≠ P_{U}TP_{U} unless B = 0', 778, 422, K.bad, { size: 13.5 });
      });
    }, { fw: 0, cv: 0, tu: 0, bk: 0 });
    const n = F.note(s, 'Forward (⇒): Suppose U is invariant under T, and let v ∈ V be arbitrary.');
    s.step('6C.11 Note V need not be finite-dimensional: only U is assumed finite-dimensional so P<sub>U</sub> is defined (6.55).', t => {
      F.say(t, n, 'Forward (⇒): Suppose U is invariant under T, and let v ∈ V be arbitrary.');
    });
    s.step('6C.11 By 6.57(d), P<sub>U</sub> v lies in U; by T-invariance of U, T(P<sub>U</sub> v) also lies in U', t => {
      t.to(L, { fw: 1 }, { dur: 1.6 });
      F.say(t, n, 'By 6.57(b) (P_{U} fixes every vector in U), P_{U}(T P_{U} v) = T P_{U} v → P_{U} T P_{U} = T P_{U}.');
    });
    s.step('6C.11 Converse (⇐): Suppose P<sub>U</sub> T P<sub>U</sub> = T P<sub>U</sub>, and let u ∈ U be arbitrary', t => {
      t.to(L, { cv: 1 }, { dur: 1.2 });
      F.say(t, n, 'By 6.57(b), u = P_{U} u.');
    });
    s.step('6C.11 Apply T and substitute the operator identity: Tu = T(P<sub>U</sub> u) = (T P<sub>U</sub>)u = (P<sub>U</sub> T P<sub>U</sub>)u = P<sub>U</sub>(T P<sub>U</sub> u).', t => {
      t.to(L, { tu: 1 }, { dur: 1.5 });
      F.say(t, n, 'Because range P_{U} = U (6.57d), Tu lies in U, proving U is invariant under T.');
    });
    s.step('6C.11 Geometric view: (I − P<sub>U</sub>) T P<sub>U</sub> = 0 says T maps U with zero component in U<sup>⊥</sup> (the lower-left block of M(T) vanishes).', t => {
      t.to(L, { cv: 0, tu: 0, fw: 1, bk: 1 }, { dur: 1.4 });
      F.say(t, n, 'Notice P_{U} T need not equal P_{U} T P_{U}; for finite-dim V they agree exactly when U^{⊥} is also T-invariant (6C.12).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 6C.12
  (function () {
    if (!document.getElementById('s-6c12-reducing-subspace-commutator')) return;
    const s = new Scene('#s-6c12-reducing-subspace-commutator');
    F.title(s, 'Exercise 6C.12: U and U^{⊥} are both T-invariant exactly when P_{U}T = TP_{U}');
    const P = plane({ x: 34, y: 80, w: 428, h: 280, xr: [-0.6, 3.3], yr: [-0.6, 1.8] });
    const L = F.layer(s, (ctx, p) => {
      const b = 1 - p.mt;   // T(x, y) = (2x + b y, y)
      panel(ctx, 24, 50, 448, 422, { color: K.U });
      T(ctx, 'T(x, y) = (2x + by, y) on R^{2} with b = ' + fmt(b) + ',  U = x-axis', 248, 70, K.T, { size: 14, font: 'sans', bold: true });
      P.draw(ctx);
      const A = (x, y) => [P.X(x), P.Y(y)];
      line(ctx, P, 1, 0, K.U, { width: 3 });
      line(ctx, P, 0, 1, K.Up, { width: 2.6 });
      T(ctx, 'U', A(2.9, 0)[0], A(2.9, 0)[1] - 12, K.U, { size: 15 });
      T(ctx, 'U^{⊥}', A(0, 1.7)[0] - 8, A(0, 1.7)[1], K.Up, { size: 14, align: 'right' });
      // unit square and its image
      poly(ctx, [A(0, 0), A(1, 0), A(1, 1), A(0, 1)], C.GREY_C, { fa: 0.06, dash: [4, 4] });
      poly(ctx, [A(0, 0), A(2, 0), A(2 + b, 1), A(b, 1)], K.T, { fa: 0.14 });
      vec(ctx, ...A(0, 0), ...A(2, 0), K.U, { width: 3.4 });
      vec(ctx, ...A(0, 0), ...A(1, 0), C.GREY_A, { width: 2.4 });
      vec(ctx, ...A(0, 0), ...A(0, 1), C.GREY_A, { width: 2.4 });
      const ok = b < 0.03;
      vec(ctx, ...A(0, 0), ...A(b, 1), ok ? K.Up : K.bad, { width: 3.4 });
      T(ctx, 'Te_{1} = (2, 0) ∈ U', A(2, 0)[0] - 4, A(2, 0)[1] + 18, K.U, { size: 13.5 });
      T(ctx, 'e_{1}', A(1, 0)[0] - 6, A(1, 0)[1] - 12, C.GREY_A, { size: 14 });
      T(ctx, 'e_{2}', A(0, 1)[0] - 8, A(0, 1)[1] + 14, C.GREY_A, { size: 14, align: 'right' });
      T(ctx, 'Te_{2} = (' + fmt(b) + ', 1)', A(b, 1)[0] + 10, A(b, 1)[1] - 10, ok ? K.Up : K.bad, { size: 13.5, align: 'left' });
      if (!ok) seg(ctx, ...A(0, 1), ...A(b, 1), K.bad, { width: 1.6, dash: [3, 3] });
      fade(ctx, p.x2 * (1 - p.mt), () => T(ctx, 'leaves U^{⊥}', A(b, 1)[0] + 10, A(b, 1)[1] + 10, K.bad, { size: 13, align: 'left' }));
      T(ctx, 'M(T) =', 110, 412, K.T, { size: 15, align: 'right' });
      matrix(ctx, 118, 386, [['2', fmt(b)], ['0', '1']], { cw: 40, ch: 26, size: 15,
        color: (r, c) => (r !== c ? (r === 0 && !ok ? K.bad : K.s) : C.WHITE),
        bg: (r, c) => (r !== c && p.bd > 0.4 ? K.hi : null) });
      const cx = 330;
      fade(ctx, 1 - p.mt, () => {
        T(ctx, 'C = 0: U is invariant', cx, 396, K.s);
        T(ctx, 'B = 1: U^{⊥} is not', cx, 420, K.bad);
      });
      fade(ctx, p.mt, () => {
        T(ctx, 'B = C = 0: block diagonal', cx, 396, K.s);
        T(ctx, 'U and U^{⊥} both invariant', cx, 420, K.s, { bold: true });
      });

      // ---- right: the algebra
      panel(ctx, 488, 50, 448, 422, { title: 'P_{U⊥} = I - P_{U} turns invariance of U^{⊥} into algebra', color: K.T });
      const g0 = (r, c, m) => (m[r][c] === '0' ? C.GREY_C : C.WHITE);
      fade(ctx, 0.45 + 0.55 * p.a1, () => {
        const PU = [['1', '0'], ['0', '0']], PP = [['0', '0'], ['0', '1']];
        const e = m2(ctx, 'P_{U} =', 512, 76, PU, { color: (r, c) => g0(r, c, PU), lc: K.U });
        m2(ctx, 'P_{U⊥} = I - P_{U} =', e + 34, 76, PP, { color: (r, c) => g0(r, c, PP), lc: K.Up });
        T(ctx, '6C.11 on U^{⊥}:  (I - P_{U})T(I - P_{U}) = T(I - P_{U})', 712, 154, K.Up);
      });
      fade(ctx, 0.45 + 0.55 * p.a2, () => {
        // T - TP_U - P_U T + P_U T P_U = T - TP_U, the common terms struck
        const y = 180, o = { size: 14, align: 'left' };
        let x = 512;
        const piece = (str, col, strike) => {
          const w = tx(ctx, str, x, y, Object.assign({}, o, { color: col }));
          if (strike) seg(ctx, x - 1, y, x + w + 1, y, K.hi, { width: 1.6 });
          x += w;
        };
        piece('T - TP_{U}', C.GREY_C, true); piece(' - ', C.GREY_A); piece('P_{U}T', K.bad); piece(' + ', C.GREY_A);
        piece('P_{U}TP_{U}', K.s); piece('  =  ', C.GREY_A); piece('T - TP_{U}', C.GREY_C, true);
        T(ctx, '⇔  P_{U}T = P_{U}TP_{U}  ⇔  U^{⊥} is T-invariant', 712, 206, K.hi, { size: 14, bold: true });
      });
      fade(ctx, 0.45 + 0.55 * Math.max(p.a2, p.a3), () => {
        const m1 = [['2', fmt(b)], ['0', '0']], m3 = [['2', '0'], ['0', '0']];
        const col = (r, c, m) => (r === 0 && c === 1 && b > 0.03 ? K.bad : g0(r, c, m));
        const e1 = m2(ctx, 'P_{U}T =', 512, 228, m1, { cw: 32, ch: 24, size: 14, color: (r, c) => col(r, c, m1), lc: K.bad });
        const e2 = m2(ctx, 'TP_{U} =', e1 + 22, 228, m3, { cw: 32, ch: 24, size: 14, color: (r, c) => g0(r, c, m3), lc: K.U });
        m2(ctx, 'P_{U}TP_{U} =', e2 + 22, 228, m3, { cw: 32, ch: 24, size: 14, color: (r, c) => g0(r, c, m3), lc: K.s });
        fade(ctx, 1 - p.mt, () => T(ctx, 'b = 1:  P_{U}T ≠ P_{U}TP_{U} = TP_{U}', 712, 300, K.bad));
        fade(ctx, p.mt, () => T(ctx, '(⇒)  TP_{U} = P_{U}TP_{U} = P_{U}T', 712, 300, K.s, { bold: true }));
      });
      fade(ctx, 0.35 + 0.65 * p.a4, () => {
        T(ctx, '(⇐)  P_{U}TP_{U} = (P_{U}T)P_{U} = (TP_{U})P_{U}', 712, 336, K.U);
        T(ctx, '= TP_{U}^{2} = TP_{U}:  U is T-invariant', 712, 358, K.U);
      });
      fade(ctx, 0.35 + 0.65 * p.a5, () => {
        T(ctx, '(I - P_{U})T = T - P_{U}T = T - TP_{U} = T(I - P_{U})', 712, 392, K.Up);
        T(ctx, 'times P_{U⊥} on the right:  P_{U⊥}TP_{U⊥} = TP_{U⊥}', 712, 414, K.Up);
        T(ctx, 'so U^{⊥} is T-invariant too (6C.11)', 712, 440, K.s, { bold: true });
      });
    }, { mt: 0, x2: 0, a1: 1, a2: 0, a3: 0, a4: 0, a5: 0, bd: 0 });
    const n = F.note(s, 'Apply Exercise 6C.11 to U^{⊥}: U^{⊥} is T-invariant ⇔ (I − P_{U}) T (I − P_{U}) = T (I − P_{U}).');
    s.step('6C.12 Because dim V &lt; ∞, U<sup>⊥</sup> is also finite-dimensional and P<sub>U<sup>⊥</sup></sub> = I − P<sub>U</sub> by Exercise 6C.5.', t => {
      F.say(t, n, 'Apply Exercise 6C.11 to U^{⊥}: U^{⊥} is T-invariant ⇔ (I − P_{U}) T (I − P_{U}) = T (I − P_{U}).');
    });
    s.step('6C.12 Expand both sides of (I − P<sub>U</sub>) T (I − P<sub>U</sub>) = T (I − P<sub>U</sub>):', t => {
      t.to(L, { a1: 0, a2: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { x2: 1 }, { dur: 0.8 });
      F.say(t, n, 'T − T P_{U} − P_{U} T + P_{U} T P_{U} = T − T P_{U}  ⇔  P_{U} T = P_{U} T P_{U} (cancel T − T P_{U} from both sides).');
    });
    s.step('6C.12 (⇒) Assume both U and U<sup>⊥</sup> are T-invariant:', t => {
      t.to(L, { a2: 0, a3: 1 }, { dur: 0.6 });
      t.to(L, { mt: 1 }, { dur: 1.8 });
      F.say(t, n, 'U T-invariant gives T P_{U} = P_{U} T P_{U} (6C.11), and U^{⊥} T-invariant gives P_{U} T = P_{U} T P_{U}, so P_{U} T = T P_{U}.');
    });
    s.step('6C.12 (⇐) Assume P<sub>U</sub> T = T P<sub>U</sub>: multiply on the right by P<sub>U</sub> (using P<sub>U</sub><sup>2</sup> = P<sub>U</sub>, 6.57g):', t => {
      t.to(L, { a3: 0, a4: 1 }, { dur: 1 });
      F.say(t, n, 'P_{U} T P_{U} = (P_{U} T) P_{U} = (T P_{U}) P_{U} = T P_{U}^{2} = T P_{U} (so U is T-invariant by 6C.11).');
    });
    s.step('6C.12 And from P<sub>U</sub> T = T P<sub>U</sub> we also get (I − P<sub>U</sub>)T = T(I − P<sub>U</sub>), that is P<sub>U<sup>⊥</sup></sub> T = T P<sub>U<sup>⊥</sup></sub>.', t => {
      t.to(L, { a4: 0, a5: 1, bd: 1 }, { dur: 1 });
      F.say(t, n, 'Multiplying on the right by P_{U⊥} gives P_{U⊥} T P_{U⊥} = T P_{U⊥}, so U^{⊥} is T-invariant.');
    });
    s.done();
  })();
})();
