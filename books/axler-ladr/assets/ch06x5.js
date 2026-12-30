/* Axler, Linear Algebra Done Right 4e, ch06x5 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, matrix, fade, lerp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, f: C.MAROON, bad: C.RED, hi: C.YELLOW };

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
  // A circle (stage units); o: { fill, fa, dash, width }.
  function circ(ctx, x, y, r, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // An axis-parallel ellipse (stage units).
  function ell(ctx, x, y, rx, ry, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.ellipse(x, y, rx, ry, 0, 0, 2 * Math.PI);
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.8; ctx.setLineDash(o.dash || []); ctx.stroke();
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
  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A filled polygon with outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    if (o.width !== 0) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  }
  // The graph of f over [a, b] in plane P, drawn up to fraction u of the interval.
  function graph(ctx, P, f, a, b, color, o = {}) {
    const u = o.u ?? 1, n = 160, e = a + (b - a) * u;
    if (u <= 0.001) return;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    for (let i = 0; i <= n; i++) { const x = a + (e - a) * i / n, X = P.X(x), Y = P.Y(f(x)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
    ctx.stroke(); ctx.restore();
  }
  // The region between the graph of f and the x-axis over [a, b], shaded.
  function area(ctx, P, f, a, b, color, fa = 0.3) {
    const n = 160, pts = [[P.X(a), P.Y(0)]];
    for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n; pts.push([P.X(x), P.Y(f(x))]); }
    pts.push([P.X(b), P.Y(0)]);
    poly(ctx, pts, color, { fa, width: 0 });
  }
  // Tick labels at least 13 units tall along the x-axis (at y = y0) and y-axis (at x = x0) of P.
  function ticks(ctx, P, xs, ys, x0 = 0, y0 = 0) {
    for (const v of xs) { seg(ctx, P.X(v), P.Y(y0) - 3, P.X(v), P.Y(y0) + 3, C.GREY_C, { width: 1.2 }); tx(ctx, String(v), P.X(v), P.Y(y0) + 14, { size: 13, font: 'sans', color: C.GREY_C }); }
    for (const v of ys) { seg(ctx, P.X(x0) - 3, P.Y(v), P.X(x0) + 3, P.Y(v), C.GREY_C, { width: 1.2 }); tx(ctx, String(v), P.X(x0) - 7, P.Y(v), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' }); }
  }
  // A short legend line (solid or dashed) followed by text.
  function legend(ctx, x, y, color, str, o = {}) {
    seg(ctx, x, y, x + 22, y, color, { width: 2.6, dash: o.dash });
    tx(ctx, str, x + 30, y, { size: o.size ?? 13.5, color: o.tc || color, align: 'left' });
  }
  // A horizontal bar of value v at scale k (stage units per unit).
  function bar(ctx, x, y, v, k, color, h = 10) {
    ctx.save(); ctx.globalAlpha *= 0.8; ctx.fillStyle = color; ctx.fillRect(x, y - h / 2, v * k, h); ctx.restore();
  }

  // ---------------------------------------------------------------- Scene 1: 6B.13-6B.16
  (function () {
    if (!document.getElementById('s-6b13-6b16-gs-dependence-inner-products')) return;
    const s = new Scene('#s-6b13-6b16-gs-dependence-inner-products');
    F.title(s, 'Exercises 6B.13-6B.16: f_{3} = 0 flags dependence, 2^{m} sign choices, proportional inner products, norm equivalence');
    // 6B.13: v_1 = (3, 1), v_2 = (1, 2), v_3 = (2, 3) in R^2; f_2 = (-0.5, 1.5), v_3 = 0.9 f_1 + 1.4 f_2, f_3 = 0
    const PA = plane({ x: 32, y: 78, w: 222, h: 174, xr: [-1.0, 3.4], yr: [-0.3, 3.3] });
    // 6B.15: u = (2, 1), v = (-1, 2): orthogonal, ||u||_2 = ||v||_2 = sqrt(5)
    const PB = plane({ x: 496, y: 78, w: 196, h: 176, xr: [-1.6, 3.3], yr: [-0.4, 3.4] });
    // 6B.16: <x, y>_1 = 4 x_1 y_1 + x_2 y_2, standard e_1, e_2, v = (0.6, 0.8)
    const PC = plane({ x: 500, y: 294, w: 168, h: 170, xr: [-1.25, 1.25], yr: [-1.2, 1.2], grid: false });
    const g1 = [3 / Math.sqrt(10), 1 / Math.sqrt(10)], g2 = [-1 / Math.sqrt(10), 3 / Math.sqrt(10)];
    const L = F.layer(s, (ctx, p) => {
      // ---- 6B.13
      fade(ctx, 0.55 + 0.45 * p.eT, () => {
        panel(ctx, 24, 50, 448, 208, { title: '6B.13  Gram-Schmidt on v_{1}, v_{2}, v_{3} in R^{2}', color: K.v });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        clipP(ctx, PA, () => seg(ctx, ...A(-1.0, -1 / 3), ...A(3.4, 3.4 / 3), K.U, { width: 1.6 }));
        tx(ctx, 'span(v_{1})', A(3.4, 1.13)[0] - 2, A(3.4, 1.13)[1] - 12, { size: 13, color: K.U, align: 'right' });
        seg(ctx, ...A(1, 2), ...A(1.5, 0.5), C.GREY_B, { width: 1.3, dash: [4, 4] });
        ra(ctx, ...A(1.5, 0.5), ...A(3, 1), ...A(1, 2), C.GREY_B, 8);
        vec(ctx, ...A(0, 0), ...A(3, 1), K.v);
        vec(ctx, ...A(0, 0), ...A(1, 2), K.v);
        vec(ctx, ...A(0, 0), ...A(2, 3), K.v);
        vec(ctx, ...A(0, 0), ...A(-0.5, 1.5), K.w, { width: 3 });
        ra(ctx, ...A(0, 0), ...A(3, 1), ...A(-0.5, 1.5), K.hi, 9);
        fade(ctx, p.g3, () => {
          vec(ctx, ...A(0, 0), ...A(2.7, 0.9), K.w, { width: 1.6, dash: [5, 4], head: 8 });
          vec(ctx, ...A(2.7, 0.9), ...A(2, 3), K.w, { width: 1.6, dash: [5, 4], head: 8 });
        });
        tx(ctx, 'v_{1} = f_{1}', A(2.5, 0.83)[0] + 4, A(2.5, 0.83)[1] + 16, { size: 14, color: K.v });
        tx(ctx, 'v_{2}', A(1, 2)[0] - 6, A(1, 2)[1] - 6, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'v_{3}', A(2, 3)[0] + 4, A(2, 3)[1] - 8, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'f_{2}', A(-0.5, 1.5)[0] - 6, A(-0.5, 1.5)[1] - 4, { size: 14.5, color: K.w, align: 'right' });
        dot(ctx, ...A(0, 0), K.bad, 5.5);
        tx(ctx, 'f_{3} = 0', A(0, 0)[0] - 8, A(0, 0)[1] + 12, { size: 14, color: K.bad, align: 'right' });
        const x0 = 270;
        tx(ctx, 'f_{1} = v_{1} = (3, 1)', x0, 92, { size: 13.5, align: 'left' });
        tx(ctx, 'f_{2} = v_{2} - ½f_{1} = (-0.5, 1.5)', x0, 116, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, 'f_{2} ⊥ f_{1}:  -1.5 + 1.5 = 0', x0, 140, { size: 13.5, color: C.GREY_B, align: 'left' });
        fade(ctx, p.g3, () => {
          tx(ctx, 'v_{3} = 0.9 f_{1} + 1.4 f_{2}', x0, 166, { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, 'f_{3} = v_{3} - 0.9 f_{1} - 1.4 f_{2} = 0', x0, 190, { size: 13.5, color: K.bad, align: 'left' });
          tx(ctx, 'first zero at k = 3, so', x0, 216, { size: 13.5, color: K.hi, align: 'left' });
          tx(ctx, 'v_{3} ∈ span(v_{1}, v_{2}): dependent', x0, 238, { size: 13.5, color: K.hi, align: 'left' });
        });
      });
      // ---- 6B.14
      fade(ctx, 0.55 + 0.45 * p.eS, () => {
        panel(ctx, 24, 266, 448, 206, { title: '6B.14  e_{k} = ±g_{k}:  2^{2} = 4 orthonormal lists', color: K.w });
        const r = 38, signs = [[1, 1], [1, -1], [-1, 1], [-1, -1]], labs = ['(g_{1}, g_{2})', '(g_{1}, -g_{2})', '(-g_{1}, g_{2})', '(-g_{1}, -g_{2})'];
        signs.forEach(([s1, s2], i) => {
          const cx = 86 + i * 108, cy = 344;
          circ(ctx, cx, cy, r, C.GREY_C, { dash: [3, 4], width: 1.2 });
          seg(ctx, cx - 1.35 * r * g1[0], cy + 1.35 * r * g1[1], cx + 1.35 * r * g1[0], cy - 1.35 * r * g1[1], K.U, { width: 1.6 });
          const e1 = [cx + s1 * r * g1[0], cy - s1 * r * g1[1]], e2 = [cx + s2 * r * g2[0], cy - s2 * r * g2[1]];
          vec(ctx, cx, cy, ...e1, K.w, { width: 2.6, head: 8 });
          vec(ctx, cx, cy, ...e2, K.w, { width: 2.6, head: 8 });
          ra(ctx, cx, cy, ...e1, ...e2, K.hi, 7);
          tx(ctx, 'e_{1}', e1[0] + (s1 > 0 ? 6 : -6), e1[1] + (s1 > 0 ? -8 : 10), { size: 13, color: K.w, align: s1 > 0 ? 'left' : 'right' });
          tx(ctx, 'e_{2}', e2[0] + (s2 > 0 ? -6 : 6), e2[1] + (s2 > 0 ? -6 : 8), { size: 13, color: K.w, align: s2 > 0 ? 'right' : 'left' });
          fade(ctx, p.pm, () => {
            dot(ctx, cx + r * g1[0], cy - r * g1[1], K.hi, 3.6);
            dot(ctx, cx - r * g1[0], cy + r * g1[1], K.hi, 3.6);
          });
          tx(ctx, labs[i], cx, 400, { size: 13, color: C.GREY_A });
        });
        tx(ctx, 'g_{1} = (3, 1)/√10,  g_{2} = (-1, 3)/√10;  span(e_{1}) = span(v_{1}) in all four', 248, 430, { size: 13.5, color: C.GREY_B });
        fade(ctx, p.pm, () => tx(ctx, 'unit circle ∩ span(g_{1}) = {g_{1}, -g_{1}}: two choices for each k', 248, 455, { size: 13.5, color: K.hi }));
      });
      // ---- 6B.15
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 488, 50, 448, 208, { title: '6B.15  same orthogonal pairs  ⇒  ⟨·, ·⟩_{1} = c⟨·, ·⟩_{2}', color: K.s });
        PB.draw(ctx);
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        fade(ctx, p.q1, () => clipP(ctx, PB, () => circ(ctx, ...B(0, 0), Math.sqrt(5) * PB.k, K.s, { dash: [6, 5], width: 1.8 })));
        seg(ctx, ...B(2, 1), ...B(1, 3), C.GREY_C, { width: 1.3, dash: [4, 4] });
        seg(ctx, ...B(-1, 2), ...B(1, 3), C.GREY_C, { width: 1.3, dash: [4, 4] });
        vec(ctx, ...B(0, 0), ...B(1, 3), K.w, { width: 2.4 });
        vec(ctx, ...B(-1, 2), ...B(2, 1), K.U, { width: 2.4 });
        vec(ctx, ...B(0, 0), ...B(2, 1), K.v, { width: 3 });
        vec(ctx, ...B(0, 0), ...B(-1, 2), K.v, { width: 3 });
        ra(ctx, ...B(0, 0), ...B(2, 1), ...B(-1, 2), K.hi, 9);
        ra(ctx, ...B(0.5, 1.5), ...B(1, 3), ...B(2, 1), K.hi, 8);
        tx(ctx, 'u', B(2, 1)[0] + 6, B(2, 1)[1] + 6, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'v', B(-1, 2)[0] - 6, B(-1, 2)[1] + 4, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'u + v', B(1, 3)[0] + 6, B(1, 3)[1] - 4, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'u - v', B(1.25, 1.62)[0] + 8, B(1.25, 1.62)[1] - 2, { size: 14, color: K.U, align: 'left' });
        fade(ctx, p.q1, () => tx(ctx, '‖x‖_{1} = √15', B(-1.5, 0.5)[0], B(-1.5, 0.5)[1] - 4, { size: 13.5, color: K.s, align: 'left' }));
        const xc = 816;
        tx(ctx, 'u = (2, 1),  v = (-1, 2)', xc, 92, { size: 13.5, color: K.v });
        tx(ctx, '⟨u, v⟩_{2} = 0,  ‖u‖_{2}^{2} = ‖v‖_{2}^{2} = 5', xc, 116, { size: 13.5 });
        tx(ctx, '⟨u + v, u - v⟩_{2} = 5 - 5 = 0', xc, 140, { size: 13.5, color: K.hi });
        fade(ctx, p.q1, () => {
          tx(ctx, 'same pairs are ⟨·, ·⟩_{1}-orthogonal:', xc, 170, { size: 13.5, color: C.GREY_B });
          tx(ctx, '0 = ⟨u + v, u - v⟩_{1} = ‖u‖_{1}^{2} - ‖v‖_{1}^{2}', xc, 194, { size: 13.5, color: K.s });
          tx(ctx, 'e.g. ⟨·, ·⟩_{1} = 3⟨·, ·⟩_{2}:  ‖u‖_{1} = ‖v‖_{1} = √15', xc, 220, { size: 13.5, color: K.s });
          tx(ctx, 'then c = ‖v‖_{1}^{2}/‖v‖_{2}^{2} = 3', xc, 244, { size: 13.5, color: K.s, bold: true });
        });
      });
      // ---- 6B.16
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 488, 266, 448, 206, { title: '6B.16  ‖v‖_{1} ≤ c‖v‖_{2},  c^{2} = Σ ‖e_{k}‖_{1}^{2}', color: K.s });
        PC.draw(ctx);
        const D = (x, y) => [PC.X(x), PC.Y(y)], k = PC.k;
        circ(ctx, ...D(0, 0), k, C.GREY_A, { width: 1.6 });
        ell(ctx, ...D(0, 0), 0.5 * k, k, K.s, { fill: K.s, fa: 0.12 });
        circ(ctx, ...D(0, 0), k / Math.sqrt(5), K.hi, { dash: [4, 4], width: 1.4 });
        vec(ctx, ...D(0, 0), ...D(1, 0), K.w, { width: 2, head: 8 });
        vec(ctx, ...D(0, 0), ...D(0, 1), K.w, { width: 2, head: 8 });
        seg(ctx, ...D(0.6, 0), ...D(0.6, 0.8), C.GREY_B, { width: 1.2, dash: [3, 3] });
        seg(ctx, ...D(0, 0.8), ...D(0.6, 0.8), C.GREY_B, { width: 1.2, dash: [3, 3] });
        vec(ctx, ...D(0, 0), ...D(0.6, 0.8), K.v, { width: 3 });
        tx(ctx, 'v', D(0.6, 0.8)[0] + 6, D(0.6, 0.8)[1] - 4, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'e_{1}', D(1, 0)[0] + 3, D(1, 0)[1] + 13, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, 'e_{2}', D(0, 1)[0] - 8, D(0, 1)[1] - 2, { size: 13.5, color: K.w, align: 'right' });
        legend(ctx, 684, 308, C.GREY_A, '‖x‖_{2} = 1', { tc: C.GREY_A });
        legend(ctx, 812, 308, K.s, '‖x‖_{1} = 1');
        legend(ctx, 684, 330, K.hi, '‖x‖_{2} = 1/c lies inside', { dash: [4, 4] });
        tx(ctx, '⟨x, y⟩_{1} = 4x_{1}y_{1} + x_{2}y_{2}:  ‖e_{1}‖_{1} = 2, ‖e_{2}‖_{1} = 1', 810, 354, { size: 13, color: C.GREY_A });
        const rows = [['‖v‖_{1} = (4 · 0.36 + 0.64)^{1/2} = 1.44', 1.4422, K.v],
          ['triangle:  0.6 · 2 + 0.8 · 1 = 2', 2.0, K.T],
          ['Cauchy-Schwarz:  c‖v‖_{2} = √5 · 1 = 2.24', Math.sqrt(5), K.s]];
        rows.forEach(([lab, val, col], i) => {
          const y = 378 + i * 30;
          tx(ctx, lab, 686, y, { size: 13.5, color: col, align: 'left' });
          bar(ctx, 686, y + 13, val * p.br, 100, col, 7);
        });
      });
    }, { eT: 1, eS: 0, eB: 0, eC: 0, g3: 1, pm: 0, q1: 0, br: 0 });
    const n = F.note(s, '6B.13 (⇒): If dependent, let k be smallest index with v_{k} ∈ span(v_{1}, …, v_{k−1}) = span(f_{1}, …, f_{k−1}); then f_{k} = 0.');
    s.step('6B.13 (⇐): If f<sub>k</sub> = 0 (take smallest such k), then f<sub>1</sub>, …, f<sub>k−1</sub> ≠ 0 so v<sub>k</sub> = Σ<sub>j&lt;k</sub> (⟨v<sub>k</sub>, f<sub>j</sub>⟩/‖f<sub>j</sub>‖<sup>2</sup>) f<sub>j</sub> lies in span(v<sub>1</sub>, …, v<sub>k−1</sub>).', t => {
      F.say(t, n, '6B.13 (⇒): If dependent, let k be smallest index with v_{k} ∈ span(v_{1}, …, v_{k−1}) = span(f_{1}, …, f_{k−1}); then f_{k} = 0.');
    });
    s.step('6B.14 Over F = R, let g<sub>1</sub>, …, g<sub>m</sub> be the Gram-Schmidt list (6.32); for any signs s<sub>k</sub> ∈ {1, −1}, s<sub>1</sub> g<sub>1</sub>, …, s<sub>m</sub> g<sub>m</sub> is orthonormal with the same prefix spans.', t => {
      t.to(L, { eT: 0, eS: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { pm: 1 }, { dur: 0.9 });
      F.say(t, n, 'Conversely, by induction: e_{k} lies in span(g_{1}, …, g_{k}) and is orthogonal to span(e_{1}, …, e_{k−1}) = span(g_{1}, …, g_{k−1}), which forces e_{k} = +-g_{k}.');
    });
    s.step('6B.15 (If V = {0}, c = 1 works; assume V ≠ {0}.) For any u, v with ⟨u, v⟩<sub>2</sub> = 0 and ‖u‖<sub>2</sub> = ‖v‖<sub>2</sub>, compare u + v with u − v.', t => {
      t.to(L, { eS: 0, eB: 1 }, { dur: 1 });
      F.say(t, n, '⟨u+v, u-v⟩_{2} = ‖u‖_{2}^{2} − ‖v‖_{2}^{2} + ⟨v,u⟩_{2} − ⟨u,v⟩_{2} = 0, even over C, as both cross terms vanish.');
    });
    s.step('6B.15 Hypothesis ⇒ ⟨u+v, u-v⟩<sub>1</sub> = 0; since ⟨u, v⟩<sub>1</sub> = 0 too, 0 = ‖u‖<sub>1</sub><sup>2</sup> − ‖v‖<sub>1</sub><sup>2</sup>, so ‖u‖<sub>1</sub> = ‖v‖<sub>1</sub>.', t => {
      t.to(L, { q1: 1 }, { dur: 1.1 });
      F.say(t, n, 'Decompose arbitrary w = (⟨w,v⟩_{2}/‖v‖_{2}^{2})v + z (⟨z,v⟩_{2} = 0 ⇒ ⟨z,v⟩_{1} = 0): ⟨w,v⟩_{1} = (⟨w,v⟩_{2}/‖v‖_{2}^{2})‖v‖_{1}^{2}.');
    });
    s.step('6B.16 Pick a ⟨., .⟩<sub>2</sub>−orthonormal basis e<sub>1</sub>, …, e<sub>n</sub> of V (6.35); for any v = sum ⟨v, e<sub>k</sub>⟩<sub>2</sub> e<sub>k</sub>, apply the triangle inequality in ‖.‖<sub>1</sub>.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { br: 1 }, { dur: 1.2 });
      F.say(t, n, '‖v‖_{1} ≤ sum |⟨v, e_{k}⟩_{2}| ‖e_{k}‖_{1} ≤ √(sum ‖e_{k}‖_{1}^{2}) √(sum |⟨v, e_{k}⟩_{2}|^{2}) = c ‖v‖_{2}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 6B.17-6B.19
  (function () {
    if (!document.getElementById('s-6b17-6b19-contraction-and-biorthogonal')) return;
    const s = new Scene('#s-6b17-6b19-contraction-and-biorthogonal');
    F.title(s, 'Exercises 6B.17-6B.19: a contraction with sole eigenvalue 1 is I, and vectors from Riesz representation');
    // 6B.17 example, n = 2: A = [[1, c], [0, 1]], Te_2 = c e_1 + e_2, ||Te_2||^2 = c^2 + 1
    const PL = plane({ x: 34, y: 230, w: 240, h: 236, xr: [-1.3, 1.7], yr: [-1.25, 1.6] });
    // 6B.18: u_1 = (2, 0), u_2 = (1, 2) in orthonormal coordinates on U; v = (0.5, 0.25)
    const PU = plane({ x: 496, y: 80, w: 196, h: 172, xr: [-0.5, 2.8], yr: [-0.4, 2.4] });
    // 6B.19: v_1 = (2, 1), v_2 = (0.5, 1.5); u_1 = (0.6, -0.2), u_2 = (-0.4, 0.8)
    const PV = plane({ x: 496, y: 300, w: 206, h: 166, xr: [-0.8, 2.4], yr: [-0.5, 1.8] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 6B.17
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 448, 422, { title: '6B.17  Schur basis: M(T) upper triangular, eig(T) = {1}', color: K.T });
        const cells = [['1', 'A_{1,2}', 'A_{1,3}'], ['0', '1', 'A_{2,3}'], ['0', '0', '1']];
        const z = p.z, my = 90;
        matrix(ctx, 44, my, cells.map((r, i) => r.map((c, j) => (j > i ? '' : c))), { cw: 62, ch: 34, size: 15,
          color: (r, c) => (r === c ? K.e : C.GREY_C), bg: (r, c) => (r === c ? K.e : null) });
        fade(ctx, 1 - z, () => [[0, 1], [0, 2], [1, 2]].forEach(([r, c]) => tx(ctx, cells[r][c], 44 + c * 62 + 31, my + r * 34 + 18, { size: 15, color: K.T })));
        fade(ctx, z, () => [[0, 1], [0, 2], [1, 2]].forEach(([r, c]) => tx(ctx, '0', 44 + c * 62 + 31, my + r * 34 + 18, { size: 15, color: K.s })));
        tx(ctx, 'A = M(T, (e_{1}, e_{2}, e_{3}))', 248, 98, { size: 13.5, color: K.T, align: 'left' });
        tx(ctx, 'e_{1}, e_{2}, e_{3} orthonormal (6.38)', 248, 122, { size: 13.5, align: 'left' });
        tx(ctx, 'diagonal = eigenvalues (5.41)', 248, 146, { size: 13.5, align: 'left' });
        tx(ctx, 'eig(T) = {1}: every A_{k,k} = 1', 248, 170, { size: 13.5, color: K.e, align: 'left' });
        fade(ctx, z, () => tx(ctx, 'all A_{j,k} = 0 for j < k:  T = I', 248, 200, { size: 14, color: K.s, align: 'left', bold: true }));
        seg(ctx, 36, 222, 460, 222, C.GREY_D, { width: 1 });
        PL.draw(ctx);
        const A = (x, y) => [PL.X(x), PL.Y(y)], c = 0.75 * (1 - z), nn = c * c + 1;
        circ(ctx, ...A(0, 0), PL.k, K.s, { fill: K.s, fa: 0.1, dash: [5, 4] });
        tx(ctx, '‖x‖ ≤ 1', A(-0.72, -0.98)[0], A(-0.72, -0.98)[1], { size: 13.5, color: K.s });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 3 });
        if (c > 0.02) {
          seg(ctx, ...A(0, 1), ...A(c, 1), K.T, { width: 1.5, dash: [4, 3] });
          ra(ctx, ...A(0, 1), ...A(0, 0), ...A(c, 1), K.hi, 8);
          tx(ctx, 'A_{1,2}', A(c / 2, 1)[0], A(c / 2, 1)[1] - 12, { size: 13.5, color: K.T });
        }
        vec(ctx, ...A(0, 0), ...A(c, 1), K.T, { width: 2.6 });
        if (c > 0.2) cross(ctx, ...A(c, 1), 6, K.bad);
        tx(ctx, 'Te_{2}', A(c, 1)[0] + 10, A(c, 1)[1] + 4, { size: 14.5, color: K.T, align: 'left' });
        tx(ctx, 'e_{2}', A(0, 1)[0] - 8, A(0, 1)[1] + 16, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'e_{1} = Te_{1}', A(1, 0)[0] - 4, A(1, 0)[1] + 16, { size: 14, color: K.v, align: 'left' });
        const x0 = 296;
        tx(ctx, 'n = 2 example', x0, 250, { size: 13.5, color: C.GREY_B, align: 'left' });
        tx(ctx, 'Te_{2} = A_{1,2}e_{1} + 1 · e_{2}', x0, 276, { size: 13.5, color: K.T, align: 'left' });
        tx(ctx, 'A_{1,2} = ' + fmt(c), x0, 302, { size: 13.5, color: K.T, align: 'left' });
        tx(ctx, '‖Te_{2}‖^{2} = |A_{1,2}|^{2} + 1^{2}', x0, 334, { size: 13.5, align: 'left' });
        tx(ctx, '= ' + fmt(nn, 4), x0 + 52, 358, { size: 13.5, align: 'left' });
        fade(ctx, 1 - z, () => {
          tx(ctx, '> 1 = ‖e_{2}‖^{2}', x0, 388, { size: 13.5, color: K.bad, align: 'left' });
          tx(ctx, 'violates ‖Tv‖ ≤ ‖v‖', x0, 410, { size: 13.5, color: K.bad, align: 'left' });
        });
        fade(ctx, z, () => {
          tx(ctx, '≤ 1 forces A_{1,2} = 0', x0, 388, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, 'Te_{2} = e_{2}', x0, 410, { size: 13.5, color: K.s, align: 'left' });
        });
      });
      // ---- 6B.18
      fade(ctx, 0.55 + 0.45 * p.eU, () => {
        panel(ctx, 488, 50, 448, 208, { title: '6B.18  Riesz on U = span(u_{1}, u_{2}):  ⟨u_{k}, v⟩ = 1', color: K.f });
        PU.draw(ctx);
        const B = (x, y) => [PU.X(x), PU.Y(y)];
        tx(ctx, 'U', PU.x + 8, PU.y + 12, { size: 15, color: K.U, align: 'left' });
        clipP(ctx, PU, () => seg(ctx, ...B(2.2, -0.4), ...B(0.8, 2.4), K.f, { width: 2, dash: [7, 5] }));
        tx(ctx, 'φ = 1', B(0.85, 2.2)[0] + 10, B(0.85, 2.2)[1], { size: 14, color: K.f, align: 'left' });
        seg(ctx, ...B(0, 0), ...B(1.6, 0.8), C.GREY_B, { width: 1.3, dash: [3, 4] });
        ra(ctx, ...B(1.6, 0.8), ...B(0, 0), ...B(1, 2), K.hi, 9);
        vec(ctx, ...B(0, 0), ...B(2, 0), K.v);
        vec(ctx, ...B(0, 0), ...B(1, 2), K.v);
        vec(ctx, ...B(0, 0), ...B(0.5, 0.25), K.f, { width: 3.4, head: 9 });
        tx(ctx, 'u_{1}', B(2, 0)[0] - 6, B(2, 0)[1] + 13, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'u_{2}', B(1, 2)[0] - 8, B(1, 2)[1] - 2, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'v', B(0.5, 0.25)[0] - 2, B(0.5, 0.25)[1] - 12, { size: 15, color: K.f });
        const xc = 818;
        tx(ctx, 'V may be infinite-dimensional', xc, 92, { size: 13, color: C.GREY_B });
        tx(ctx, 'u_{1} = (2, 0),  u_{2} = (1, 2)', xc, 114, { size: 13.5, color: K.v });
        tx(ctx, '(orthonormal coordinates on U)', xc, 134, { size: 13, color: C.GREY_B });
        tx(ctx, 'φ ∈ U′,  φ(u_{1}) = φ(u_{2}) = 1  (3.4)', xc, 160, { size: 13.5, color: K.f });
        tx(ctx, 'Riesz (6.42):  φ(u) = ⟨u, v⟩', xc, 184, { size: 13.5, color: K.f });
        tx(ctx, 'v = (0.5, 0.25) ⊥ u_{1} - u_{2}', xc, 208, { size: 13.5, color: C.GREY_A });
        tx(ctx, '⟨u_{1}, v⟩ = 1 = ⟨u_{2}, v⟩', xc, 234, { size: 14, color: K.s, bold: true });
      });
      // ---- 6B.19
      fade(ctx, 0.55 + 0.45 * p.eV, () => {
        panel(ctx, 488, 266, 448, 206, { title: '6B.19  biorthogonal basis:  ⟨v_{j}, u_{k}⟩ = δ_{j,k}', color: K.s });
        PV.draw(ctx);
        const D = (x, y) => [PV.X(x), PV.Y(y)];
        vec(ctx, ...D(0, 0), ...D(2, 1), K.v);
        vec(ctx, ...D(0, 0), ...D(0.5, 1.5), K.v);
        vec(ctx, ...D(0, 0), ...D(0.6, -0.2), K.f, { width: 3 });
        vec(ctx, ...D(0, 0), ...D(-0.4, 0.8), K.f, { width: 3 });
        ra(ctx, ...D(0, 0), ...D(0.6, -0.2), ...D(0.5, 1.5), K.hi, 9);
        ra(ctx, ...D(0, 0), ...D(2, 1), ...D(-0.4, 0.8), C.GREY_A, 15);
        tx(ctx, 'v_{1}', D(2, 1)[0] + 4, D(2, 1)[1] + 12, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'v_{2}', D(0.5, 1.5)[0] + 6, D(0.5, 1.5)[1], { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'u_{1}', D(0.6, -0.2)[0] + 6, D(0.6, -0.2)[1] + 4, { size: 14.5, color: K.f, align: 'left' });
        tx(ctx, 'u_{2}', D(-0.4, 0.8)[0] - 6, D(-0.4, 0.8)[1], { size: 14.5, color: K.f, align: 'right' });
        const xc = 820;
        tx(ctx, 'v_{1} = (2, 1),  v_{2} = (0.5, 1.5)', xc, 306, { size: 13.5, color: K.v });
        tx(ctx, 'φ_{k}(w) = ⟨w, u_{k}⟩,  φ_{k}(v_{j}) = δ_{j,k}', xc, 330, { size: 13.5, color: K.f });
        tx(ctx, 'u_{1} = (0.6, -0.2) ⊥ v_{2}', xc, 354, { size: 13.5, color: K.f });
        tx(ctx, 'u_{2} = (-0.4, 0.8) ⊥ v_{1}', xc, 376, { size: 13.5, color: K.f });
        fade(ctx, p.gm, () => {
          tx(ctx, '⟨v_{j}, u_{k}⟩ =', 790, 418, { size: 14, align: 'right' });
          matrix(ctx, 798, 396, [['1', '0'], ['0', '1']], { cw: 34, ch: 22, size: 14.5, color: (r, c) => (r === c ? K.s : C.GREY_A) });
          tx(ctx, 'Σ c_{k}u_{k} = 0:  0 = ⟨v_{j}, Σ c_{k}u_{k}⟩ = conj(c_{j})', xc, 456, { size: 13.5, color: K.s });
        });
      });
    }, { eL: 1, eU: 0, eV: 0, z: 0, gm: 0 });
    const n = F.note(s, 'By Theorem 5.41, the diagonal entries of A are the eigenvalues of T; since 1 is the only eigenvalue, each A_{k,k} = 1.');
    s.step("6B.17 By Schur's Theorem (6.38), choose an orthonormal basis e<sub>1</sub>, …, e<sub>n</sub> of complex V with A = M(T) upper-triangular.", t => {
      F.say(t, n, 'By Theorem 5.41, the diagonal entries of A are the eigenvalues of T; since 1 is the only eigenvalue, each A_{k,k} = 1.');
    });
    s.step('6B.17 Compute ‖Te<sub>k</sub>‖<sup>2</sup> using Theorem 6.24 on Te<sub>k</sub> = A<sub>1,k</sub>e<sub>1</sub> + ⋯ + A<sub>k−1,k</sub>e<sub>k−1</sub> + 1·e<sub>k</sub>.', t => {
      t.to(L, { z: 1 }, { dur: 1.6 });
      F.say(t, n, '1 = ‖e_{k}‖^{2} ≥ ‖Te_{k}‖^{2} = |A_{1,k}|^{2} + ⋯ + |A_{k−1,k}|^{2} + 1 ⇒ A_{j,k} = 0 for j < k, so T = I.');
    });
    s.step('6B.18 Notice V need not be finite-dimensional: restrict to the finite-dimensional inner product space U = span(u<sub>1</sub>, …, u<sub>m</sub>).', t => {
      t.to(L, { eL: 0, eU: 1 }, { dur: 1 });
      F.say(t, n, "Because u_{1}, …, u_{m} is a basis of U, Theorem 3.4 defines φ ∈ U′ with each φ(u_{k}) = 1; Riesz (6.42) then gives v.");
    });
    s.step('6B.19 Since v<sub>1</sub>, …, v<sub>n</sub> is a basis of V, V is finite-dimensional (dim V = n); let φ<sub>1</sub>, …, φ<sub>n</sub> be the dual basis, φ<sub>k</sub>(v<sub>j</sub>) = δ<sub>j,k</sub>.', t => {
      t.to(L, { eU: 0, eV: 1 }, { dur: 1 });
      F.say(t, n, 'By Riesz Representation (6.42), for each k = 1, …, n there is a unique u_{k} ∈ V with φ_{k}(w) = ⟨w, u_{k}⟩ for all w.');
    });
    s.step('6B.19 Prove u<sub>1</sub>, …, u<sub>n</sub> is a basis of V: if c<sub>1</sub> u<sub>1</sub> + ⋯ + c<sub>n</sub> u<sub>n</sub> = 0, take the inner product of each v<sub>j</sub> with this sum.', t => {
      t.to(L, { gm: 1 }, { dur: 1 });
      F.say(t, n, '0 = ⟨v_{j}, sum c_{k} u_{k}⟩ = sum conj(c_{k}) ⟨v_{j}, u_{k}⟩ = conj(c_{j}) ⇒ c_{j} = 0, so u_{1}, …, u_{n} is a basis.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 6B.20-6B.21
  (function () {
    if (!document.getElementById('s-6b20-6b21-simultaneous-schur-power-decay')) return;
    const s = new Scene('#s-6b20-6b21-simultaneous-schur-power-decay');
    F.title(s, 'Exercises 6B.20-6B.21: one orthonormal basis triangularizes a commuting family, and powers decay when |λ| < 1');
    // 6B.20 real slice: v_1 = (2, 1), v_2 = (1, 2); M_v(T) = [[2, 1], [0, 1]], S = T^2
    const PE = plane({ x: 40, y: 80, w: 420, h: 196, xr: [-1.3, 4.4], yr: [-0.4, 2.4] });
    // 6B.21: M(T) = [[0.8, 2], [0, 0.6]] in an orthonormal basis; r = 0.8
    const PD = plane({ x: 830, y: 92, w: 96, h: 96, xr: [-1.15, 1.15], yr: [-1.15, 1.15], grid: false });
    const PP = plane({ x: 536, y: 262, w: 384, h: 166, xr: [0, 24], yr: [0, 5.6], equal: false, grid: false });
    const e1n = m => Math.pow(0.8, m);
    const e2n = m => Math.hypot(10 * (Math.pow(0.8, m) - Math.pow(0.6, m)), Math.pow(0.6, m));
    const bnd = m => 2.5 * (m + 1) * Math.pow(0.8, m);
    const L = F.layer(s, (ctx, p) => {
      // ---- 6B.20
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 448, 422, { title: '6B.20  flags of v_{1}, v_{2} and of e_{1}, e_{2} are the same', color: K.T });
        PE.draw(ctx);
        const A = (x, y) => [PE.X(x), PE.Y(y)];
        clipP(ctx, PE, () => seg(ctx, ...A(-1.3, -0.65), ...A(4.4, 2.2), K.U, { width: 2 }));
        tx(ctx, 'span(v_{1}) = span(e_{1})', A(2.55, 0.95)[0], A(2.55, 0.95)[1] + 14, { size: 13.5, color: K.U, align: 'left' });
        vec(ctx, ...A(0, 0), ...A(4, 2), K.T, { width: 5.5, head: 13 });
        tx(ctx, 'Tv_{1} = 2v_{1}', A(4, 2)[0] - 14, A(4, 2)[1] - 10, { size: 14, color: K.T, align: 'right' });
        vec(ctx, ...A(0, 0), ...A(2, 1), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(1, 2), K.v, { width: 3 });
        tx(ctx, 'v_{1}', A(2, 1)[0] + 2, A(2, 1)[1] + 16, { size: 14.5, color: K.v });
        tx(ctx, 'v_{2}', A(1, 2)[0] + 8, A(1, 2)[1] + 2, { size: 14.5, color: K.v, align: 'left' });
        fade(ctx, p.gs, () => {
          seg(ctx, ...A(1, 2), ...A(1.6, 0.8), C.GREY_B, { width: 1.3, dash: [4, 4] });
          ra(ctx, ...A(1.6, 0.8), ...A(4, 2), ...A(1, 2), C.GREY_B, 8);
          const s5 = Math.sqrt(5);
          vec(ctx, ...A(0, 0), ...A(2 / s5, 1 / s5), K.w, { width: 3.2 });
          vec(ctx, ...A(0, 0), ...A(-1 / s5, 2 / s5), K.w, { width: 3.2 });
          ra(ctx, ...A(0, 0), ...A(2, 1), ...A(-1, 2), K.hi, 9);
          tx(ctx, 'e_{1}', A(2 / s5, 1 / s5)[0] + 2, A(2 / s5, 1 / s5)[1] + 16, { size: 14.5, color: K.w });
          tx(ctx, 'e_{2}', A(-1 / s5, 2 / s5)[0] - 6, A(-1 / s5, 2 / s5)[1], { size: 14.5, color: K.w, align: 'right' });
        });
        const my = 314, gs = p.gs;
        const MT = [[['2', '1'], ['0', '1']], [['2', '1/3'], ['0', '1']]], MS = [[['4', '3'], ['0', '1']], [['4', '1'], ['0', '1']]];
        const zcol = (r, c) => (r === 1 && c === 0 ? K.s : r === c ? K.e : C.WHITE);
        const zbg = (r, c) => (r === 1 && c === 0 ? K.s : null);
        fade(ctx, 1 - gs, () => tx(ctx, 'in the basis v_{1}, v_{2}', 248, 298, { size: 13.5, color: K.v }));
        fade(ctx, gs, () => tx(ctx, 'in the orthonormal basis e_{1}, e_{2} (Gram-Schmidt)', 248, 298, { size: 13.5, color: K.w }));
        [0, 1].forEach(b => fade(ctx, b ? gs : 1 - gs, () => {
          tx(ctx, 'M(T) =', 96, my + 30, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 104, my, MT[b], { cw: 46, ch: 30, size: 15, color: zcol, bg: zbg });
          tx(ctx, 'M(S) =', 290, my + 30, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 298, my, MS[b], { cw: 46, ch: 30, size: 15, color: zcol, bg: zbg });
        }));
        tx(ctx, 'T(x, y) = ((5x + 2y)/3, (x + 4y)/3),  S = T^{2},  ST = TS', 248, 396, { size: 13.5, color: K.T });
        tx(ctx, 'Tv_{1} = 2v_{1},  Sv_{1} = 4v_{1}:  span(v_{1}) invariant under T and S', 248, 420, { size: 13.5, color: K.U });
        fade(ctx, gs, () => tx(ctx, 'span(e_{1}, .., e_{k}) = span(v_{1}, .., v_{k}): the zero below the diagonal stays', 248, 448, { size: 13.5, color: K.s }));
      });
      // ---- 6B.21
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 488, 50, 448, 422, { title: '6B.21  all |λ_{k}| < 1  ⇒  ‖T^{m}v‖ ≤ ε‖v‖ for large m', color: K.T });
        tx(ctx, 'M(T), basis e_{1}, e_{2}', 560, 94, { size: 13.5, color: K.T });
        matrix(ctx, 512, 108, [['0.8', '2'], ['0', '0.6']], { cw: 48, ch: 32, size: 15,
          color: (r, c) => (r === c ? K.e : r < c ? K.T : C.GREY_C) });
        tx(ctx, 'λ_{1} = 0.8,  λ_{2} = 0.6', 626, 118, { size: 13.5, color: K.e, align: 'left' });
        tx(ctx, 'r = 0.8 < 1', 626, 142, { size: 13.5, color: K.s, align: 'left' });
        // eigenvalues in the complex plane
        const D = (x, y) => [PD.X(x), PD.Y(y)];
        seg(ctx, PD.x, PD.Y(0), PD.x + PD.w, PD.Y(0), C.GREY_D, { width: 1 });
        seg(ctx, PD.X(0), PD.y, PD.X(0), PD.y + PD.h, C.GREY_D, { width: 1 });
        circ(ctx, ...D(0, 0), PD.k, C.GREY_A, { width: 1.4 });
        circ(ctx, ...D(0, 0), 0.8 * PD.k, K.s, { dash: [4, 3], width: 1.4 });
        dot(ctx, ...D(0.8, 0), K.e, 4.5); dot(ctx, ...D(0.6, 0), K.e, 4.5);
        tx(ctx, '|z| = 1', PD.x - 6, PD.Y(0.75), { size: 13, color: C.GREY_A, align: 'right' });
        tx(ctx, '|z| = r', PD.x - 6, PD.Y(-0.75), { size: 13, color: K.s, align: 'right' });
        fade(ctx, p.c1, () => tx(ctx, 'Te_{2} = λ_{2}e_{2} + u_{2},  u_{2} = 2e_{1} ∈ span(e_{1})', 712, 216, { size: 13.5, color: K.v }));
        fade(ctx, p.c2, () => tx(ctx, 'T^{m}e_{2} = 0.6^{m}e_{2} + 10(0.8^{m} - 0.6^{m})e_{1}', 712, 240, { size: 13.5, color: K.w }));
        // the plot of m -> ||T^m e_k||
        seg(ctx, PP.x, PP.Y(0), PP.x + PP.w, PP.Y(0), C.GREY_C, { width: 1.4 });
        seg(ctx, PP.x, PP.y, PP.x, PP.Y(0), C.GREY_C, { width: 1.4 });
        ticks(ctx, PP, [0, 5, 10, 15, 20], [1, 2, 3, 4, 5], 0, 0);
        tx(ctx, 'm', PP.X(24), PP.Y(0) + 14, { size: 14, color: C.GREY_B });
        const stems = (f, col, u, w) => {
          const N = Math.floor(24 * u + 1e-6);
          graph(ctx, PP, f, 0, 24, col, { u, width: w });
          for (let m = 0; m <= N; m++) dot(ctx, PP.X(m), PP.Y(f(m)), col, 2.6);
        };
        fade(ctx, p.c1, () => {
          stems(e1n, K.v, p.c1, 2);
          legend(ctx, 742, 276, K.v, '‖T^{m}e_{1}‖ = 0.8^{m}');
        });
        fade(ctx, p.c2, () => {
          graph(ctx, PP, bnd, 0, 24, K.s, { u: p.c2, width: 1.8, dash: [6, 4] });
          stems(e2n, K.w, p.c2, 2.2);
          legend(ctx, 742, 298, K.w, '‖T^{m}e_{2}‖');
          legend(ctx, 742, 320, K.s, '2.5(m + 1)0.8^{m}', { dash: [6, 4] });
          const ey = 0.5 / Math.SQRT2;
          seg(ctx, PP.x, PP.Y(ey), PP.x + PP.w, PP.Y(ey), K.hi, { width: 1.4, dash: [3, 4] });
          tx(ctx, 'ε/√2 = 0.354', PP.X(7.5), PP.Y(ey) - 11, { size: 13, color: K.hi });
          seg(ctx, PP.X(15), PP.Y(0), PP.X(15), PP.Y(1.2), K.hi, { width: 1.6 });
          dot(ctx, PP.X(15), PP.Y(e2n(15)), K.hi, 4.5);
          tx(ctx, 'm = 15', PP.X(15), PP.Y(1.2) - 10, { size: 13.5, color: K.hi });
          tx(ctx, 'ε = 0.5, n = 2:  ‖T^{15}e_{2}‖ = 0.347 ≤ ε/√2 = 0.354, so ‖T^{15}v‖ ≤ 0.5‖v‖', 712, 460, { size: 13.5, color: K.hi });
        });
      });
    }, { eL: 1, eR: 0, gs: 0, c1: 0, c2: 0 });
    const n = F.note(s, 'By Theorem 5.39, every prefix subspace span(v_{1}, …, v_{k}) (k = 1, …, n) is invariant under every T ∈ E.');
    s.step('6B.20 By Exercise 5E.9(b), there exists a basis v<sub>1</sub>, …, v<sub>n</sub> of complex V wrt which every element of E has an upper-triangular matrix.', t => {
      F.say(t, n, 'By Theorem 5.39, every prefix subspace span(v_{1}, …, v_{k}) (k = 1, …, n) is invariant under every T ∈ E.');
    });
    s.step('6B.20 Apply Gram-Schmidt (6.32) to v<sub>1</sub>, …, v<sub>n</sub> to obtain an orthonormal basis e<sub>1</sub>, …, e<sub>n</sub> of V.', t => {
      t.to(L, { gs: 1 }, { dur: 1.4 });
      F.say(t, n, 'Because span(e_{1}, …, e_{k}) = span(v_{1}, …, v_{k}) for every k = 1, …, n, Theorem 5.39 makes each M(T) upper-triangular.');
    });
    s.step("6B.21 (If dim V = 0, m = 1 works.) By Schur's Theorem (6.38), pick ONB e<sub>1</sub>, …, e<sub>n</sub> of V where M(T) is upper-triangular.", t => {
      t.to(L, { eL: 0, eR: 1 }, { dur: 1 });
      F.say(t, n, 'By 5.41, diagonal entries λ_{1}, …, λ_{n} satisfy max_{k} |λ_{k}| < 1; fix r with max_{k} |λ_{k}| ≤ r < 1, r > 0.');
    });
    s.step('6B.21 Prove by induction on k = 1, …, n that ‖T<sup>m</sup> e<sub>k</sub>‖ → 0 as m → ∞: for k = 1, ‖T<sup>m</sup> e<sub>1</sub>‖ = |λ<sub>1</sub>|<sup>m</sup> → 0.', t => {
      t.to(L, { c1: 1 }, { dur: 1.6 });
      F.say(t, n, 'Te_{k} = λ_{k} e_{k} + u_{k}, u_{k} ∈ span(e_{1}, …, e_{k−1}), so T^{m} e_{k} = λ_{k}^{m} e_{k} + Σ_{i<m} λ_{k}^{m−1−i} T^{i} u_{k}.');
    });
    s.step("6B.21 Inductive polynomial-geometric bound ‖T<sup>i</sup> u<sub>k</sub>‖ ≤ C (i+1)<sup>k−2</sup> r<sup>i</sup> gives ‖T<sup>m</sup> e<sub>k</sub>‖ ≤ C′ (m+1)<sup>k−1</sup> r<sup>m</sup> → 0, since r &lt; 1.", t => {
      t.to(L, { c2: 1 }, { dur: 1.8 });
      F.say(t, n, 'Choose m so ‖T^{m} e_{k}‖ ≤ ε / √(n) for all k; by Parseval + CS, ‖T^{m} v‖ ≤ ε ‖v‖ for every v.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 6B.22
  (function () {
    if (!document.getElementById('s-6b22-infinite-dim-riesz-failure')) return;
    const s = new Scene('#s-6b22-infinite-dim-riesz-failure');
    F.title(s, 'Exercise 6B.22: no g ∈ C[-1, 1] gives f(0) = ∫_{-1}^{1} f(x)g(x) dx for every f');
    // a sample candidate g (any continuous g fails the same way): g(x) = 0.5 + 0.6x - 0.5x^2
    const g0 = x => 0.5 + 0.6 * x - 0.5 * x * x;
    const PL = plane({ x: 52, y: 82, w: 400, h: 260, xr: [-1.12, 1.12], yr: [-0.9, 1.3], equal: false, grid: false });
    const PR = plane({ x: 516, y: 156, w: 400, h: 186, xr: [-1.12, 1.12], yr: [-0.05, 0.4], equal: false, grid: false });
    const axes = (ctx, P, ys) => {
      seg(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), C.GREY_C, { width: 1.4 });
      seg(ctx, P.X(0), P.y, P.X(0), P.y + P.h, C.GREY_C, { width: 1.4 });
      ticks(ctx, P, [-1, 1], ys, 0, 0);
      tx(ctx, 'x', P.x + P.w + 4, P.Y(0) - 10, { size: 14, color: C.GREY_B, align: 'right' });
    };
    const L = F.layer(s, (ctx, p) => {
      const k = 1 - p.z, g = x => k * g0(x);
      // ---- left: g, x^2, f = x^2 g, h = 1
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 448, 312, { title: 'candidate g and the test function f(x) = x^{2}g(x)', color: K.f });
        axes(ctx, PL, [-0.5, 1]);
        graph(ctx, PL, x => x * x, -1, 1, C.GREY_C, { width: 1.4, dash: [4, 4] });
        tx(ctx, 'x^{2}', PL.X(-0.82) - 4, PL.Y(0.58), { size: 14, color: C.GREY_B, align: 'right' });
        graph(ctx, PL, g, -1, 1, K.f, { width: 2.6 });
        dot(ctx, PL.X(0), PL.Y(g(0)), K.f, 4.5);
        fade(ctx, k, () => {
          tx(ctx, 'g (assumed)', PL.X(0.62), PL.Y(g0(0.62)) - 16, { size: 14.5, color: K.f });
          tx(ctx, 'g(0)', PL.X(0) - 8, PL.Y(g0(0)) - 10, { size: 13.5, color: K.f, align: 'right' });
        });
        fade(ctx, p.z, () => tx(ctx, 'g = 0', PL.X(0.62), PL.Y(0) - 14, { size: 14.5, color: K.bad }));
        fade(ctx, p.f, () => {
          graph(ctx, PL, x => x * x * g(x), -1, 1, K.v, { width: 2.6, u: p.f });
          dot(ctx, PL.X(0), PL.Y(0), K.hi, 5.5);
          tx(ctx, 'f(0) = 0', PL.X(0) + 10, PL.Y(0) + 16, { size: 14, color: K.hi, align: 'left' });
          fade(ctx, k, () => tx(ctx, 'f = x^{2}g', PL.X(-0.88), PL.Y(-0.62) + 18, { size: 14.5, color: K.v, align: 'left' }));
        });
        fade(ctx, p.h, () => {
          graph(ctx, PL, () => 1, -1, 1, K.w, { width: 2.6, u: p.h });
          dot(ctx, PL.X(0), PL.Y(1), K.w, 5);
          tx(ctx, 'h = 1,  h(0) = 1', PL.X(0) + 10, PL.Y(1) - 14, { size: 14, color: K.w, align: 'left' });
        });
      });
      // ---- right: the integrand x^2 g(x)^2
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 488, 50, 448, 312, { title: 'f(x)g(x) = x^{2}g(x)^{2} ≥ 0 on [-1, 1]', color: K.s });
        axes(ctx, PR, [0.1, 0.2, 0.3]);
        const q = x => x * x * g(x) * g(x);
        fade(ctx, p.i, () => area(ctx, PR, q, -1, 1, K.s, 0.3));
        graph(ctx, PR, q, -1, 1, K.s, { width: 2.4 });
        fade(ctx, p.i, () => {
          tx(ctx, 'area = ∫_{-1}^{1} x^{2}g(x)^{2} dx = ' + fmt(0.18209524 * k * k, 3), 712, 96, { size: 14, color: K.s });
          tx(ctx, 'must equal f(0) = 0', 712, 118, { size: 14, color: K.hi });
          fade(ctx, k, () => tx(ctx, 'this candidate fails: 0.182 ≠ 0', 712, 140, { size: 14, color: K.bad }));
        });
        fade(ctx, p.h, () => {
          seg(ctx, PR.X(-1), PR.Y(0), PR.X(1), PR.Y(0), K.bad, { width: 3 });
          tx(ctx, 'h(x)g(x) = 1 · 0 = 0:  ∫ h g dx = 0', 712, 140, { size: 14, color: K.bad });
        });
      });
      // ---- bottom: the chain of the proof
      panel(ctx, 24, 372, 912, 100, { color: C.GREY_D });
      const lines = [
        [40, 394, 'Assume f(0) = ∫_{-1}^{1} f(x)g(x) dx for every f ∈ C[-1, 1]', p.a1, K.f],
        [40, 420, 'f = x^{2}g is continuous and f(0) = 0^{2} · g(0) = 0', p.f, K.v],
        [40, 446, '0 = f(0) = ∫_{-1}^{1} x^{2}g(x)^{2} dx', p.i, K.s],
        [500, 394, 'continuous, ≥ 0, integral 0  ⇒  x^{2}g(x)^{2} = 0 on [-1, 1]', p.z, K.s],
        [500, 420, 'g(x) = 0 for x ≠ 0;  continuity at 0:  g = 0', p.z, K.bad],
        [500, 446, 'h = 1:  1 = h(0) = ∫_{-1}^{1} 1 · 0 dx = 0,  contradiction', p.h, K.bad]];
      lines.forEach(([x, y, str, a, col]) => fade(ctx, 0.3 + 0.7 * a, () => tx(ctx, str, x, y, { size: 13.5, color: col, align: 'left' })));
      fade(ctx, p.h, () => cross(ctx, 916, 446, 6, K.bad));
    }, { eL: 1, eR: 0, a1: 1, f: 0, i: 0, z: 0, h: 0 });
    const n = F.note(s, 'We exhibit a clean 4-line algebraic test function (plus the classic tent-spike argument in the lab).');
    s.step('6B.22 Suppose for contradiction there exists g ∈ C[−1, 1] such that f(0) = ∫<sub>−1</sub><sup>1</sup> f(x)g(x) dx for every f ∈ C[−1, 1].', t => {
      F.say(t, n, 'We exhibit a clean 4-line algebraic test function (plus the classic tent-spike argument in the lab).');
    });
    s.step('6B.22 Define f(x) = x<sup>2</sup> g(x) for x in [−1, 1]: because x<sup>2</sup> and g(x) are continuous on [−1, 1], so is f.', t => {
      t.to(L, { f: 1 }, { dur: 1.4 });
      F.say(t, n, 'Note that f(0) = 0^{2} * g(0) = 0.');
    });
    s.step('6B.22 Substitute this f into f(0) = ∫<sub>−1</sub><sup>1</sup> f(x)g(x) dx:', t => {
      t.to(L, { eL: 0, eR: 1, i: 1 }, { dur: 1.2 });
      F.say(t, n, '0 = f(0) = ∫_{−1}^{1} x^{2} (g(x))^{2} dx.');
    });
    s.step('6B.22 Because x<sup>2</sup> (g(x))<sup>2</sup> ≥ 0 is continuous on [−1, 1] and integrates to 0, x<sup>2</sup> (g(x))<sup>2</sup> = 0 for every x in [−1, 1].', t => {
      t.to(L, { eL: 1, z: 1 }, { dur: 1.6 });
      F.say(t, n, 'Thus g(x) = 0 for every x ≠ 0; by continuity of g at x = 0, g(0) = 0 as well, so g = 0.');
    });
    s.step('6B.22 Final contradiction: now test the constant function h(x) = 1 in C[−1, 1]', t => {
      t.to(L, { h: 1 }, { dur: 1.3 });
      F.say(t, n, '1 = h(0) = ∫_{−1}^{1} 1 · 0 dx = 0, contradiction: no such g ∈ C[−1, 1] exists.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 6B.23
  (function () {
    if (!document.getElementById('s-6b23-metric-completeness-closed-subspace')) return;
    const s = new Scene('#s-6b23-metric-completeness-closed-subspace');
    F.title(s, 'Exercise 6B.23: d(u, v) = ‖u - v‖ is a metric, finite-dimensional V is complete, and its subspaces are closed');
    // (a): u = (0.5, 0.8), v = (3.4, 1.4), w = (1.6, 3.4)
    const PA = plane({ x: 36, y: 80, w: 272, h: 232, xr: [-0.2, 4.2], yr: [-0.2, 4.0] });
    // (b): u^(m) = u + 0.72^m (2cos(1.1m), 2sin(1.1m)), limit u = (2.2, 2.0)
    const PB = plane({ x: 344, y: 80, w: 272, h: 232, xr: [-0.3, 3.6], yr: [-0.2, 3.7] });
    // (c): U = span((3, 2)); points s_m (3, 2)/sqrt(13) with s_m -> |(2.4, 1.6)|
    const PC = plane({ x: 652, y: 80, w: 272, h: 232, xr: [-0.3, 3.8], yr: [-0.3, 3.6] });
    const lim = [2.2, 2.0];
    const seq = m => [lim[0] + Math.pow(0.72, m) * 2 * Math.cos(1.1 * m), lim[1] + Math.pow(0.72, m) * 2 * Math.sin(1.1 * m)];
    const L = F.layer(s, (ctx, p) => {
      // ---- (a)
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 296, 422, { title: '6B.23(a)  d(u, v) = ‖u - v‖', color: K.s });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        const u = [0.5, 0.8], v = [3.4, 1.4], w = [1.6, 3.4];
        // u - v and v - u: opposite arrows of the same length, drawn side by side
        const dx = v[0] - u[0], dy = v[1] - u[1], ln = Math.hypot(dx, dy), ox = -dy / ln * 0.13, oy = dx / ln * 0.13;
        vec(ctx, ...A(v[0] + ox, v[1] + oy), ...A(u[0] + ox, u[1] + oy), K.v, { width: 2, head: 8 });
        vec(ctx, ...A(u[0] - ox, u[1] - oy), ...A(v[0] - ox, v[1] - oy), K.w, { width: 2, head: 8 });
        tx(ctx, 'u - v', A(1.9, 1.38)[0], A(1.9, 1.38)[1] - 8, { size: 13.5, color: K.v });
        tx(ctx, 'v - u', A(2.15, 0.93)[0], A(2.15, 0.93)[1] + 12, { size: 13.5, color: K.w });
        fade(ctx, p.tri, () => {
          seg(ctx, ...A(...v), ...A(...w), K.s, { width: 2.4 });
          seg(ctx, ...A(...u), ...A(...w), K.hi, { width: 2.4 });
          tx(ctx, '2.69', A(2.65, 2.5)[0] + 8, A(2.65, 2.5)[1], { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, '2.82', A(0.95, 2.15)[0] - 8, A(0.95, 2.15)[1], { size: 13.5, color: K.hi, align: 'right' });
          dot(ctx, ...A(...w), C.WHITE, 5);
          tx(ctx, 'w', A(...w)[0], A(...w)[1] - 13, { size: 15 });
        });
        dot(ctx, ...A(...u), C.WHITE, 5); dot(ctx, ...A(...v), C.WHITE, 5);
        tx(ctx, 'u', A(...u)[0] - 9, A(...u)[1] + 4, { size: 15, align: 'right' });
        tx(ctx, 'v', A(...v)[0] + 9, A(...v)[1] + 4, { size: 15, align: 'left' });
        tx(ctx, 'd(u, v) = 2.96', A(2.6, 0.55)[0], A(2.6, 0.55)[1] + 14, { size: 13.5, color: K.s });
        const xc = 172;
        tx(ctx, 'd(u, v) ≥ 0, and = 0 only if u = v', xc, 336, { size: 13.5 });
        tx(ctx, 'd(v, u) = ‖(-1)(u - v)‖ = d(u, v)', xc, 360, { size: 13.5, color: K.w });
        fade(ctx, p.tri, () => {
          tx(ctx, 'u - w = (u - v) + (v - w), then 6.17:', xc, 392, { size: 13.5, color: C.GREY_B });
          tx(ctx, 'd(u, w) ≤ d(u, v) + d(v, w)', xc, 416, { size: 13.5, color: K.s });
          tx(ctx, '2.82 ≤ 2.96 + 2.69 = 5.65', xc, 442, { size: 14, color: K.hi, bold: true });
        });
      });
      // ---- (b)
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 332, 50, 296, 422, { title: '6B.23(b)  dim V < ∞  ⇒  V complete', color: K.v });
        PB.draw(ctx);
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        vec(ctx, ...B(0, 0), ...B(1, 0), K.w, { width: 2.6, head: 8 });
        vec(ctx, ...B(0, 0), ...B(0, 1), K.w, { width: 2.6, head: 8 });
        tx(ctx, 'e_{1}', B(1, 0)[0] - 2, B(1, 0)[1] + 14, { size: 13.5, color: K.w });
        tx(ctx, 'e_{2}', B(0, 1)[0] + 6, B(0, 1)[1] + 4, { size: 13.5, color: K.w, align: 'left' });
        const N = 16;
        ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.beginPath();
        for (let m = 1; m <= N; m++) { const q = B(...seq(m)); m > 1 ? ctx.lineTo(...q) : ctx.moveTo(...q); }
        ctx.stroke(); ctx.restore();
        for (let m = 1; m <= N; m++) {
          const [a, b] = seq(m), r = Math.max(2, 4.5 - 0.2 * m);
          dot(ctx, ...B(a, b), K.v, r);
          seg(ctx, PB.X(a), PB.Y(0) - 4, PB.X(a), PB.Y(0) + 4, K.v, { width: 1.4 });
          seg(ctx, PB.X(0) - 4, PB.Y(b), PB.X(0) + 4, PB.Y(b), K.v, { width: 1.4 });
        }
        tx(ctx, 'u^{(1)}', B(...seq(1))[0] + 8, B(...seq(1))[1] - 4, { size: 13.5, color: K.v, align: 'left' });
        tx(ctx, 'u^{(2)}', B(...seq(2))[0] - 8, B(...seq(2))[1] - 6, { size: 13.5, color: K.v, align: 'right' });
        tx(ctx, 'c_{1}^{(m)}', PB.X(3.2), PB.Y(0) - 12, { size: 13.5, color: K.v });
        tx(ctx, 'c_{2}^{(m)}', PB.X(0) + 8, PB.Y(3.5), { size: 13.5, color: K.v, align: 'left' });
        fade(ctx, p.lim, () => {
          const P1 = B(...seq(1)), P2 = B(...seq(2)), Cn = [P2[0], P1[1]];
          seg(ctx, ...P2, ...P1, K.hi, { width: 2.4 });
          seg(ctx, ...P2, ...Cn, K.s, { width: 1.6, dash: [4, 3] });
          seg(ctx, ...Cn, ...P1, K.s, { width: 1.6, dash: [4, 3] });
          ra(ctx, ...Cn, ...P1, ...P2, K.s, 7);
          circ(ctx, ...B(...lim), 8, K.hi, { width: 2 });
          dot(ctx, ...B(...lim), K.hi, 3);
          tx(ctx, 'u', B(...lim)[0] + 12, B(...lim)[1] + 10, { size: 15, color: K.hi, align: 'left' });
        });
        const xc = 480;
        tx(ctx, 'c_{k}^{(m)} = ⟨u^{(m)}, e_{k}⟩,  e_{1}, e_{2} orthonormal', xc, 336, { size: 13.5 });
        tx(ctx, '(u^{(m)}) Cauchy in V', xc, 360, { size: 13.5, color: K.v });
        fade(ctx, p.lim, () => {
          tx(ctx, '|c_{k}^{(p)} - c_{k}^{(q)}| ≤ ‖u^{(p)} - u^{(q)}‖ (6.30)', xc, 392, { size: 13.5, color: K.s });
          tx(ctx, 'c_{k}^{(m)} → c_{k} in F,  u = Σ c_{k}e_{k}', xc, 416, { size: 13.5, color: K.hi });
          tx(ctx, '‖u^{(m)} - u‖^{2} = Σ |c_{k}^{(m)} - c_{k}|^{2} → 0', xc, 442, { size: 13.5, color: K.hi });
        });
      });
      // ---- (c)
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 640, 50, 296, 422, { title: '6B.23(c)  finite-dim U ⊂ V is closed', color: K.U });
        PC.draw(ctx);
        const D = (x, y) => [PC.X(x), PC.Y(y)], d = [3 / Math.sqrt(13), 2 / Math.sqrt(13)];
        clipP(ctx, PC, () => seg(ctx, ...D(-0.45, -0.3), ...D(3.8 * 1.0, 3.8 * 2 / 3), K.U, { width: 3 }));
        tx(ctx, 'U', D(3.6, 2.4)[0] - 2, D(3.6, 2.4)[1] + 16, { size: 15, color: K.U });
        const sStar = Math.hypot(2.4, 1.6);
        for (let m = 1; m <= 12; m++) {
          const sm = sStar + 1.7 * Math.pow(-0.62, m), r = Math.max(2.2, 4.6 - 0.2 * m);
          dot(ctx, ...D(sm * d[0], sm * d[1]), K.v, r);
        }
        tx(ctx, 'u^{(m)}', D(1.25, 0.83)[0] + 4, D(1.25, 0.83)[1] + 16, { size: 13.5, color: K.v, align: 'left' });
        circ(ctx, ...D(2.4, 1.6), 8, K.hi, { width: 2 });
        tx(ctx, 'v = u ∈ U', D(2.4, 1.6)[0] + 10, D(2.4, 1.6)[1] + 20, { size: 14, color: K.hi, align: 'left' });
        // a point off U: distance delta = 1.55 from U, foot (3, 2) * 7.2 / 13
        const off = [0.8, 2.4], ft = [21.6 / 13, 14.4 / 13];
        seg(ctx, ...D(...off), ...D(...ft), K.bad, { width: 1.6, dash: [4, 3] });
        ra(ctx, ...D(...ft), ...D(...off), ...D(0, 0), K.bad, 7);
        cross(ctx, ...D(...off), 6, K.bad);
        tx(ctx, 'δ = 1.55', D(1.12, 1.6)[0] - 8, D(1.12, 1.6)[1] + 4, { size: 13.5, color: K.bad, align: 'right' });
        const xc = 788;
        tx(ctx, 'u^{(m)} ∈ U and u^{(m)} → v ∈ V', xc, 336, { size: 13.5, color: K.v });
        tx(ctx, '(u^{(m)}) is Cauchy in U', xc, 360, { size: 13.5 });
        tx(ctx, '(b) on U: u^{(m)} → u ∈ U', xc, 384, { size: 13.5, color: K.U });
        tx(ctx, 'unique limits: v = u ∈ U', xc, 408, { size: 13.5, color: K.hi, bold: true });
        tx(ctx, 'a point at distance δ > 0 from U', xc, 436, { size: 13.5, color: K.bad });
        tx(ctx, 'is never a limit of points of U', xc, 458, { size: 13.5, color: K.bad });
      });
    }, { eA: 1, eB: 0, eC: 0, tri: 0, lim: 0 });
    const n = F.note(s, 'Symmetry: d(v, u) = ‖(−1)(u − v)‖ = |−1| ‖u − v‖ = d(u, v) (6.9b).');
    s.step('6B.23(a) Check the 4 metric axioms for d(u, v) = ‖u − v‖: nonnegativity d(u,v) ≥ 0 and d(u, v) = 0 ⇔ u = v (6.9a).', t => {
      F.say(t, n, 'Symmetry: d(v, u) = ‖(−1)(u − v)‖ = |−1| ‖u − v‖ = d(u, v) (6.9b).');
    });
    s.step('6B.23(a) Metric triangle inequality: for u, v, w ∈ V, write u − w = (u − v) + (v − w) and apply 6.17.', t => {
      t.to(L, { tri: 1 }, { dur: 1.2 });
      F.say(t, n, 'd(u, w) = ‖(u − v) + (v − w)‖ ≤ ‖u − v‖ + ‖v − w‖ = d(u, v) + d(v, w).');
    });
    s.step('6B.23(b) Suppose dim V = n &lt; ∞ (if n = 0, V = {0} is trivially complete); pick an orthonormal basis e<sub>1</sub>, …, e<sub>n</sub> of V (6.35).', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      F.say(t, n, 'For any Cauchy sequence (u^{(m)}) in V, expand u^{(m)} = Σ_{k=1}^{n} c_{k}^{(m)} e_{k} with c_{k}^{(m)} = ⟨u^{(m)}, e_{k}⟩.');
    });
    s.step('6B.23(b) By Parseval 6.30(b), |c<sub>k</sub><sup>(p)</sup> − c<sub>k</sub><sup>(q)</sup>| ≤ ‖u<sup>(p)</sup> − u<sup>(q)</sup>‖, so each coordinate sequence is Cauchy in F.', t => {
      t.to(L, { lim: 1 }, { dur: 1.2 });
      F.say(t, n, 'Let c_{k}^{(m)} → c_{k} ∈ F and set u = Σ_{k=1}^{n} c_{k} e_{k} ∈ V; then ‖u^{(m)} − u‖^{2} = sum |c_{k}^{(m)} − c_{k}|^{2} → 0.');
    });
    s.step('6B.23(c) Let U be a finite-dimensional subspace of arbitrary V, and suppose (u<sup>(m)</sup>) in U converges to some v ∈ V.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 1 });
      F.say(t, n, 'Then (u^{(m)}) is Cauchy in U; by (b) applied to finite-dim U, u^{(m)} → u ∈ U, so v = u lies in U.');
    });
    s.done();
  })();
})();
