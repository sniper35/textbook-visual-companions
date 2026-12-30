/* Axler, Linear Algebra Done Right 4e, ch06x4 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, matrix, fade, lerp, clamp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, polynomial orange, functional maroon, residual/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI, R2 = Math.SQRT2;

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
  // An angle arc at (x, y) between stage angles a0 and a1 (canvas orientation).
  function arcA(ctx, x, y, r, a0, a1, color) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, Math.min(a0, a1), Math.max(a0, a1));
    ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.stroke(); ctx.restore();
  }
  // Right-angle mark at corner (x, y) between the directions toward (ax, ay) and (bx, by).
  function ra(ctx, x, y, ax, ay, bx, by, color, s = 10) {
    const l1 = Math.hypot(ax - x, ay - y) || 1, l2 = Math.hypot(bx - x, by - y) || 1;
    const ux = (ax - x) / l1 * s, uy = (ay - y) / l1 * s, vx = (bx - x) / l2 * s, vy = (by - y) / l2 * s;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    ctx.moveTo(x + ux, y + uy); ctx.lineTo(x + ux + vx, y + uy + vy); ctx.lineTo(x + vx, y + vy); ctx.stroke();
    ctx.restore();
  }
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A filled polygon with outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // Graph of f on [a, b] in plane P (clipped to the plane box).
  function curve(ctx, P, f, a, b, color, o = {}) {
    clipP(ctx, P, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.6; ctx.setLineDash(o.dash || []);
      ctx.beginPath();
      const n = o.n ?? 220;
      for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n, X = P.X(x), Y = P.Y(f(x)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.restore();
    });
  }
  // Signed area between f and the x-axis on [a, b]: cp above the axis, cn below.
  function sarea(ctx, P, f, a, b, cp, cn, fa = 0.28) {
    const path = () => {
      ctx.beginPath(); ctx.moveTo(P.X(a), P.Y(0));
      const n = 220;
      for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n; ctx.lineTo(P.X(x), P.Y(f(x))); }
      ctx.lineTo(P.X(b), P.Y(0)); ctx.closePath();
    };
    const y0 = P.Y(0);
    [[P.y, y0 - P.y, cp], [y0, P.y + P.h - y0, cn]].forEach(([ry, rh, col]) => {
      if (!col || rh <= 0) return;
      ctx.save(); ctx.beginPath(); ctx.rect(P.x, ry, P.w, rh); ctx.clip();
      path(); ctx.globalAlpha *= fa; ctx.fillStyle = col; ctx.fill(); ctx.restore();
    });
  }
  // Plain axes of a function plane.
  function axes(ctx, P, o = {}) {
    ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(P.x, P.Y(0)); ctx.lineTo(P.x + P.w, P.Y(0)); ctx.stroke();
    if (o.y0 !== false) { ctx.beginPath(); ctx.moveTo(P.X(o.yAt ?? 0), P.y); ctx.lineTo(P.X(o.yAt ?? 0), P.y + P.h); ctx.stroke(); }
    ctx.restore();
    (o.xt || []).forEach(([v, s]) => {
      seg(ctx, P.X(v), P.Y(0) - 4, P.X(v), P.Y(0) + 4, C.GREY_C, { width: 1.3 });
      tx(ctx, s, P.X(v), P.Y(0) + 15, { size: 13, color: C.GREY_B });
    });
    (o.yt || []).forEach(([v, s]) => {
      seg(ctx, P.X(o.yAt ?? 0) - 4, P.Y(v), P.X(o.yAt ?? 0) + 4, P.Y(v), C.GREY_C, { width: 1.3 });
      tx(ctx, s, P.X(o.yAt ?? 0) - 8, P.Y(v), { size: 13, color: C.GREY_B, align: 'right' });
    });
  }
  // A horizontal bar of value v at scale k (stage units per unit), starting at x.
  function bar(ctx, x, y, v, k, color, h = 13) {
    ctx.save(); ctx.globalAlpha *= 0.85; ctx.fillStyle = color; ctx.fillRect(x, y - h / 2, v * k, h); ctx.restore();
  }

  // ---------------------------------------------------------------- Scene 1: 6B.1-6B.3
  (function () {
    if (!document.getElementById('s-6b1-6b3-norm-converse-r2-bessel')) return;
    const s = new Scene('#s-6b1-6b3-norm-converse-r2-bessel');
    F.title(s, 'Exercises 6B.1-6B.3: a converse of 6.24, the orthonormal bases of R^{2}, and equality in Bessel');
    const PA = plane({ x: 40, y: 78, w: 284, h: 190, xr: [-0.45, 1.75], yr: [-0.3, 1.55] });
    const PZ = plane({ x: 38, y: 330, w: 140, h: 132, xr: [-1.3, 1.3], yr: [-1.3, 1.3], grid: false });
    const PB = plane({ x: 362, y: 76, w: 256, h: 256, xr: [-1.3, 1.3], yr: [-1.3, 1.3] });
    const PC = plane({ x: 652, y: 76, w: 274, h: 214, xr: [-0.9, 2.1], yr: [-0.15, 2.2] });
    const th = 35 * PI / 180, ct = Math.cos(th), st = Math.sin(th);
    const L = F.layer(s, (ctx, p) => {
      // ---- 6B.1
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 316, 422, { title: '6B.1  ‖Σ a_{k}e_{k}‖^{2} = Σ |a_{k}|^{2} for all a', color: K.v });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        clipP(ctx, PA, () => circ(ctx, PA.X(0), PA.Y(0), R2 * PA.k, K.s, { dash: [5, 4], width: 1.4 }));
        tx(ctx, '‖x‖ = √2', A(-0.08, 1.08)[0], A(-0.08, 1.08)[1], { size: 13.5, color: K.s, align: 'right' });
        // a non-right angle for contrast: e_k at 60 degrees gives ||e_j + e_k||^2 = 3
        fade(ctx, 0.75, () => {
          seg(ctx, ...A(0, 0), ...A(0.5, 0.866), K.bad, { width: 1.6, dash: [4, 4] });
          seg(ctx, ...A(0, 0), ...A(1.5, 0.866), K.bad, { width: 1.6, dash: [4, 4] });
          dot(ctx, ...A(1.5, 0.866), K.bad, 3.5);
          tx(ctx, 'at 60°:', A(1.74, 1.4)[0], A(1.74, 1.4)[1], { size: 13, color: K.bad, align: 'right' });
          tx(ctx, '‖·‖^{2} = 3', A(1.74, 1.22)[0], A(1.74, 1.22)[1], { size: 13, color: K.bad, align: 'right' });
        });
        vec(ctx, ...A(0, 0), ...A(1, 1), K.w, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 3.2 });
        seg(ctx, ...A(1, 0), ...A(1, 1), C.GREY_B, { width: 1.2, dash: [4, 4] });
        seg(ctx, ...A(0, 1), ...A(1, 1), C.GREY_B, { width: 1.2, dash: [4, 4] });
        ra(ctx, ...A(0, 0), ...A(1, 0), ...A(0, 1), K.hi, 11);
        tx(ctx, 'e_{j}', A(0.55, 0)[0], A(0.55, 0)[1] + 14, { size: 15, color: K.v });
        tx(ctx, 'e_{k}', A(0, 0.55)[0] - 8, A(0, 0.55)[1], { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'e_{j} + e_{k}', A(1, 1)[0] - 12, A(1, 1)[1] - 16, { size: 14.5, color: K.w, align: 'right' });
        tx(ctx, 'a_{k} = 1:  ‖e_{k}‖^{2} = 1^{2} = 1', 182, 286, { size: 14, color: K.v });
        tx(ctx, '‖e_{j} + e_{k}‖^{2} = 2 + 2 Re⟨e_{j}, e_{k}⟩ = 2', 182, 308, { size: 14 });
        // the complex number z = <e_j, e_k>
        PZ.draw(ctx);
        seg(ctx, PZ.X(0), PZ.y, PZ.X(0), PZ.y + PZ.h, K.U, { width: 4 });
        tx(ctx, 'Re z = 0', PZ.X(0) + 6, PZ.y + 8, { size: 13, color: K.U, align: 'left' });
        fade(ctx, p.im, () => {
          seg(ctx, PZ.x, PZ.Y(0), PZ.x + PZ.w, PZ.Y(0), K.U, { width: 4 });
          tx(ctx, 'Im z = 0', PZ.x + PZ.w - 2, PZ.Y(0) + 14, { size: 13, color: K.U, align: 'right' });
          dot(ctx, PZ.X(0), PZ.Y(0), K.hi, 6.5);
        });
        tx(ctx, 'z = ⟨e_{j}, e_{k}⟩ ∈ C', 190, 344, { size: 14, align: 'left' });
        tx(ctx, 'a_{j} = a_{k} = 1:', 190, 370, { size: 14, align: 'left' });
        tx(ctx, 'Re z = 0', 202, 392, { size: 14.5, color: K.U, align: 'left', bold: true });
        fade(ctx, 0.3 + 0.7 * p.im, () => {
          tx(ctx, 'a_{j} = 1, a_{k} = i:', 190, 418, { size: 14, align: 'left' });
          tx(ctx, 'Im z = 0', 202, 440, { size: 14.5, color: K.U, align: 'left', bold: true });
          tx(ctx, 'so z = 0', 202, 462, { size: 14.5, color: K.hi, align: 'left', bold: true });
        });
      });
      // ---- 6B.2
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 350, 50, 280, 422, { title: '6B.2  orthonormal bases of R^{2}', color: K.w });
        PB.draw(ctx);
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        circ(ctx, PB.X(0), PB.Y(0), PB.k, K.s, { dash: [5, 4], width: 1.5 });
        fade(ctx, p.ab, () => {
          seg(ctx, ...B(1.3 * st, -1.3 * ct), ...B(-1.3 * st, 1.3 * ct), K.U, { width: 2, dash: [6, 4] });
          tx(ctx, 'span(f)', B(1.12 * st, -1.12 * ct)[0] + 8, B(1.12 * st, -1.12 * ct)[1] + 6, { size: 13, color: K.U, align: 'left' });
          vec(ctx, ...B(0, 0), ...B(st, -ct), K.w, { width: 3 });
          dot(ctx, ...B(st, -ct), K.hi, 5);
          tx(ctx, 'c = -1:  -f', B(st, -ct)[0] - 16, B(st, -ct)[1] - 10, { size: 13.5, color: K.hi, align: 'right' });
          dot(ctx, ...B(-st, ct), K.hi, 5);
          tx(ctx, 'c = 1', B(-st, ct)[0] - 12, B(-st, ct)[1] + 16, { size: 13.5, color: K.hi, align: 'right' });
        });
        vec(ctx, ...B(0, 0), ...B(-st, ct), K.w, { width: 3 });
        vec(ctx, ...B(0, 0), ...B(ct, st), K.v, { width: 3.2 });
        ra(ctx, ...B(0, 0), ...B(ct, st), ...B(-st, ct), K.hi, 11);
        arcA(ctx, PB.X(0), PB.Y(0), 30, -th, 0, C.GREY_B);
        tx(ctx, 't = 35°', PB.X(0) + 38, PB.Y(0) - 10, { size: 13.5, color: C.GREY_B, align: 'left' });
        tx(ctx, 'e_{1}', B(ct, st)[0] + 6, B(ct, st)[1] - 12, { size: 15, color: K.v });
        tx(ctx, 'f', B(-st, ct)[0] + 12, B(-st, ct)[1] + 6, { size: 15, color: K.w, align: 'left' });
        tx(ctx, '‖x‖ = 1', B(-0.92, -0.92)[0], B(-0.92, -0.92)[1], { size: 13, color: K.s });
        tx(ctx, 'e_{1} = (cos t, sin t),  f = (-sin t, cos t)', 490, 352, { size: 13.5, color: K.w });
        tx(ctx, 'cos^{2} t + sin^{2} t = 1', 490, 376, { size: 14 });
        tx(ctx, '⟨e_{1}, f⟩ = -cos t sin t + sin t cos t = 0', 490, 398, { size: 13.5 });
        fade(ctx, 0.3 + 0.7 * p.ab, () => {
          tx(ctx, 'e_{2} = ⟨e_{2}, e_{1}⟩e_{1} + ⟨e_{2}, f⟩f = c f', 490, 426, { size: 13.5, color: K.w });
          tx(ctx, '‖e_{2}‖ = |c| = 1,  c ∈ R:  c = ±1', 490, 450, { size: 14, color: K.hi });
        });
      });
      // ---- 6B.3: m = 1, e_1 = (0.8, 0.6), v = u + s w
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 640, 50, 296, 422, { title: '6B.3  equality in Bessel ⇔ v ∈ span', color: K.U });
        PC.draw(ctx);
        const D = (x, y) => [PC.X(x), PC.Y(y)];
        clipP(ctx, PC, () => seg(ctx, ...D(-0.25 * 0.8, -0.25 * 0.6), ...D(3 * 0.8, 3 * 0.6), K.U, { width: 2.4 }));
        tx(ctx, 'span(e_{1})', D(1.25, 0.5)[0], D(1.25, 0.5)[1], { size: 13.5, color: K.U, align: 'left' });
        const vx = 1.6 - 0.6 * p.s, vy = 1.2 + 0.8 * p.s;
        fade(ctx, 1 - p.s, () => {
          vec(ctx, ...D(0, 0), ...D(1, 2), K.v, { width: 1.8, dash: [5, 4], head: 8 });
          tx(ctx, 'old v', D(1, 2)[0] - 8, D(1, 2)[1] + 2, { size: 13, color: C.GREY_B, align: 'right' });
        });
        if (p.s > 0.02) {
          vec(ctx, ...D(1.6, 1.2), ...D(vx, vy), K.bad, { width: 2.6 });
          ra(ctx, ...D(1.6, 1.2), ...D(0, 0), ...D(vx, vy), K.hi, 10);
          tx(ctx, 'w', D(1.6 - 0.3 * p.s, 1.2 + 0.4 * p.s)[0] + 10, D(1.6 - 0.3 * p.s, 1.2 + 0.4 * p.s)[1], { size: 15, color: K.bad, align: 'left' });
        }
        vec(ctx, ...D(0, 0), ...D(1.6, 1.2), K.U, { width: 4.2 });
        vec(ctx, ...D(0, 0), ...D(0.8, 0.6), K.w, { width: 3 });
        vec(ctx, ...D(0, 0), ...D(vx, vy), K.v, { width: 3 });
        tx(ctx, 'e_{1}', D(0.8, 0.6)[0] + 4, D(0.8, 0.6)[1] + 14, { size: 14.5, color: K.w, align: 'left' });
        tx(ctx, 'u', D(1.6, 1.2)[0] + 8, D(1.6, 1.2)[1] + 10, { size: 15, color: K.U, align: 'left' });
        tx(ctx, p.s < 0.05 ? 'v = u' : 'v', D(vx, vy)[0] - 10, D(vx, vy)[1] - 8, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'e_{1} = (0.8, 0.6),  v = u + w', 788, 308, { size: 13.5 });
        const kx = 36, bx = 724;
        tx(ctx, '‖v‖^{2}', bx - 8, 336, { size: 14, color: K.v, align: 'right' });
        bar(ctx, bx, 336, 4, kx, K.s); bar(ctx, bx + 4 * kx, 336, p.s * p.s, kx, K.bad);
        tx(ctx, fmt(4 + p.s * p.s), bx + (4 + p.s * p.s) * kx + 6, 336, { size: 13.5, color: K.v, align: 'left' });
        tx(ctx, '|⟨v, e_{1}⟩|^{2}', bx - 8, 362, { size: 14, color: K.s, align: 'right' });
        bar(ctx, bx, 362, 4, kx, K.s);
        tx(ctx, '4', bx + 4 * kx + 6, 362, { size: 13.5, color: K.s, align: 'left' });
        tx(ctx, '‖w‖^{2}', bx - 8, 388, { size: 14, color: K.bad, align: 'right' });
        bar(ctx, bx, 388, p.s * p.s, kx, K.bad);
        tx(ctx, fmt(p.s * p.s), bx + p.s * p.s * kx + 6, 388, { size: 13.5, color: K.bad, align: 'left' });
        tx(ctx, '‖v‖^{2} = Σ |⟨v, e_{k}⟩|^{2} + ‖w‖^{2}', 788, 418, { size: 14 });
        fade(ctx, 0.3 + 0.7 * p.eC, () => {
          tx(ctx, 'equality ⇔ w = 0 ⇔ v = u ∈ span', 788, 446, { size: 14, color: K.hi, bold: true });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, im: 0, ab: 0, s: 1 });
    const n = F.note(s, 'For j ≠ k, set a_{j} = a_{k} = 1 (others 0): 2 = ‖e_{j} + e_{k}‖^{2} = 1 + 2 Re⟨e_{j}, e_{k}⟩ + 1 ⇒ Re⟨e_{j}, e_{k}⟩ = 0.');
    s.step('6B.1 Set a<sub>k</sub> = 1 and all other a<sub>r</sub> = 0: ‖e<sub>k</sub>‖<sup>2</sup> = 1<sup>2</sup> = 1 ⇒ ‖e<sub>k</sub>‖ = 1 for every k.', t => {
      F.say(t, n, 'For j ≠ k, set a_{j} = a_{k} = 1 (others 0): 2 = ‖e_{j} + e_{k}‖^{2} = 1 + 2 Re⟨e_{j}, e_{k}⟩ + 1 ⇒ Re⟨e_{j}, e_{k}⟩ = 0.');
    });
    s.step('6B.1 Over F = R, Re⟨e<sub>j</sub>, e<sub>k</sub>⟩ = 0 already gives ⟨e<sub>j</sub>, e<sub>k</sub>⟩ = 0; over F = C, also test a<sub>j</sub> = 1, a<sub>k</sub> = i.', t => {
      t.to(L, { im: 1 }, { dur: 1 });
      F.say(t, n, '2 = ‖e_{j} + i e_{k}‖^{2} = 1 + 2 Re(−i⟨e_{j}, e_{k}⟩) + 1 = 2 + 2 Im⟨e_{j}, e_{k}⟩ ⇒ Im⟨e_{j}, e_{k}⟩ = 0.');
    });
    s.step('6B.2(a) Direct check: cos<sup>2</sup> t + sin<sup>2</sup> t = 1 and cos t(−sin t) + sin t(cos t) = 0 → length-2 orthonormal lists in R<sup>2</sup> are ONBs (6.28).', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      F.say(t, n, '6B.2(b) Any unit vector e_{1} = (x_{1}, y_{1}) in R^{2} lies on x_{1}^{2} + y_{1}^{2} = 1, so e_{1} = (cos t, sin t) for some t.');
    });
    s.step('6B.2(b) Notice f = (−sin t, cos t) satisfies e<sub>1</sub>, f is an ONB of R<sup>2</sup>; expand e<sub>2</sub> = ⟨e<sub>2</sub>, e<sub>1</sub>⟩e<sub>1</sub> + ⟨e<sub>2</sub>, f⟩f = c f with c = ⟨e<sub>2</sub>, f⟩.', t => {
      t.to(L, { ab: 1 }, { dur: 1.1 });
      F.say(t, n, '1 = ‖e_{2}‖ = |c| (with c ∈ R) forces c = 1 or c = −1 → either (−sin t, cos t) or (sin t, −cos t).');
    });
    s.step('6B.3 Recall Proof of 6.26: v = u + w with u = Σ<sub>k=1</sub><sup>m</sup> ⟨v, e<sub>k</sub>⟩e<sub>k</sub>, ⟨w, e<sub>k</sub>⟩ = 0, and ‖v‖<sup>2</sup> = sum |⟨v, e<sub>k</sub>⟩|<sup>2</sup> + ‖w‖<sup>2</sup>.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.8 });
      t.then(0.2);
      t.to(L, { s: 0 }, { dur: 1.8 });
      F.say(t, n, 'Equality ⇔ ‖w‖^{2} = 0 ⇔ w = 0 ⇔ v = u in span(e_{1}, …, e_{m}) (any v in the span equals its own u).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 6B.4-6B.5
  (function () {
    if (!document.getElementById('s-6b4-6b5-fourier-trig-bessel-series')) return;
    const s = new Scene('#s-6b4-6b5-fourier-trig-bessel-series');
    F.title(s, 'Exercises 6B.4-6B.5: the trigonometric list is orthonormal, and Bessel bounds the Fourier series');
    const box = { x: 44, y: 82, w: 436, h: 236, equal: false, grid: false };
    const PG = plane(Object.assign({ xr: [-3.45, 3.45], yr: [-1.25, 1.25] }, box));
    const PH = plane(Object.assign({ xr: [-3.45, 3.45], yr: [-0.08, 0.4] }, box));
    const PF = plane(Object.assign({ xr: [-3.45, 3.45], yr: [-3.7, 3.7] }, box));
    const xt = [[-PI, '-π'], [PI, 'π']];
    const Sn = (N, x) => { let r = 0; for (let k = 1; k <= N; k++) r += 2 * Math.pow(-1, k + 1) * Math.sin(k * x) / k; return r; };
    const bk = k => 2 * Math.sqrt(PI) * Math.pow(-1, k + 1) / k;
    const bound = 2 * Math.pow(PI, 3) / 3;
    const names = ['e_{0}', 'c_{1}', 'c_{2}', 's_{1}', 's_{2}'];
    const cat = (r, c) => (r === c ? 3 : r === 0 || c === 0 ? 1 : 2);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the integrands
      panel(ctx, 24, 50, 476, 422, { color: p.g4 > 0.5 ? K.v : K.s });
      fade(ctx, 1 - p.g4, () => tx(ctx, '6B.4  integrals over [-π, π]', 262, 70, { size: 14.5, font: 'sans', color: K.s, bold: true }));
      fade(ctx, p.g4, () => tx(ctx, '6B.5  f(x) = x and its Fourier sum S_{N}', 262, 70, { size: 14.5, font: 'sans', color: K.v, bold: true }));
      fade(ctx, p.g1, () => {
        const f = x => Math.cos(2 * x);
        sarea(ctx, PG, f, -PI, PI, K.s, K.bad);
        axes(ctx, PG, { xt, yt: [[1, '1'], [-1, '-1']] });
        curve(ctx, PG, f, -PI, PI, K.v);
        curve(ctx, PG, x => Math.sin(3 * x), -PI, PI, C.GREY_B, { width: 1.4, dash: [5, 4] });
        tx(ctx, 'cos 2x', PG.X(2.4), PG.Y(1.08), { size: 14.5, color: K.v });
        tx(ctx, 'sin 3x (odd)', PG.X(-2.05), PG.Y(-1.12), { size: 13.5, color: C.GREY_B });
        tx(ctx, '∫_{-π}^{π} cos 2x dx = [sin 2x / 2]_{-π}^{π} = 0', 262, 352, { size: 14.5 });
        tx(ctx, 'green and red areas cancel', 262, 378, { size: 14, color: K.s });
        tx(ctx, 'sin mx is odd:  ∫_{-π}^{π} sin mx dx = 0 for every m', 262, 410, { size: 14 });
        tx(ctx, 'used for ⟨e_{0}, c_{k}⟩ and ⟨e_{0}, s_{k}⟩', 262, 440, { size: 14, color: K.hi });
      });
      fade(ctx, p.g2, () => {
        const f = x => Math.sin(x) * Math.cos(2 * x);
        sarea(ctx, PG, f, -PI, PI, K.s, K.bad);
        axes(ctx, PG, { xt, yt: [[1, '1'], [-1, '-1']] });
        curve(ctx, PG, x => Math.cos(x) * Math.cos(2 * x), -PI, PI, C.GREY_B, { width: 1.4, dash: [5, 4] });
        curve(ctx, PG, f, -PI, PI, K.v);
        tx(ctx, 'sin x cos 2x = (sin(-x) + sin 3x) / 2', 262, 352, { size: 14.5, color: K.v });
        tx(ctx, 'cos x cos 2x = (cos x + cos 3x) / 2', 262, 378, { size: 14.5, color: C.GREY_B });
        tx(ctx, 'each piece is sin mx or cos mx with m ≠ 0,', 262, 410, { size: 14 });
        tx(ctx, 'so every cross integral is 0', 262, 436, { size: 14, color: K.hi });
      });
      fade(ctx, p.g3, () => {
        const f = x => Math.pow(Math.cos(2 * x), 2) / PI;
        sarea(ctx, PH, f, -PI, PI, K.s, null, 0.3);
        axes(ctx, PH, { xt, yt: [[1 / PI, '1/π']] });
        seg(ctx, PH.X(-PI), PH.Y(1 / (2 * PI)), PH.X(PI), PH.Y(1 / (2 * PI)), K.hi, { width: 2, dash: [7, 5] });
        curve(ctx, PH, f, -PI, PI, K.v);
        tx(ctx, 'cos^{2} 2x / π', PH.X(1.75), PH.Y(0.36), { size: 14.5, color: K.v });
        tx(ctx, '1/(2π)', PH.X(2.36), PH.Y(1 / (2 * PI)) - 12, { size: 13.5, color: K.hi });
        tx(ctx, 'cos^{2} 2x / π = (1 + cos 4x) / (2π)', 262, 352, { size: 14.5 });
        tx(ctx, 'average height 1/(2π) over length 2π:  area = 1', 262, 378, { size: 14, color: K.s });
        tx(ctx, '(1/√(2π))^{2} = 1/(2π) is the yellow line itself:  area 1', 262, 410, { size: 14 });
        tx(ctx, 'every vector of the list has norm 1', 262, 436, { size: 14, color: K.hi });
      });
      fade(ctx, p.g4, () => {
        const N = Math.max(1, Math.min(7, Math.floor(p.N + 1e-6)));
        axes(ctx, PF, { xt, yt: [[3, '3'], [-3, '-3']] });
        curve(ctx, PF, x => x, -PI, PI, K.v, { width: 3 });
        curve(ctx, PF, x => Sn(N, x), -PI, PI, K.w, { width: 2.4 });
        tx(ctx, 'f(x) = x', PF.X(-1.6), PF.Y(1.5), { size: 14.5, color: K.v });
        tx(ctx, 'S_{' + N + '}', PF.X(1.6), PF.Y(-1.5), { size: 14.5, color: K.w });
        tx(ctx, 'a_{k} = ⟨f, c_{k}⟩ = 0 and a_{0}/√2 = ⟨f, e_{0}⟩ = 0  (f is odd)', 262, 352, { size: 14 });
        tx(ctx, 'b_{k} = ⟨f, s_{k}⟩ = 2√π (-1)^{k+1} / k', 262, 378, { size: 14.5, color: K.s });
        tx(ctx, 'b_{1} = 3.54,  b_{2} = -1.77,  b_{3} = 1.18', 262, 404, { size: 14, color: K.s });
        tx(ctx, 'S_{N} = Σ_{k ≤ N} b_{k} s_{k}:  N = ' + N, 262, 436, { size: 14.5, color: K.w });
      });
      // ---- right top: Gram matrix of e_0, c_1, c_2, s_1, s_2
      fade(ctx, 0.55 + 0.45 * p.eG, () => {
        panel(ctx, 512, 50, 424, 214, { title: '6B.4  Gram matrix ⟨φ_{i}, φ_{j}⟩ for n = 2', color: K.s });
        const mx = 640, my = 100, cw = 46, ch = 24;
        matrix(ctx, mx, my, [['', '', '', '', ''], ['', '', '', '', ''], ['', '', '', '', ''], ['', '', '', '', ''], ['', '', '', '', '']], { cw, ch });
        names.forEach((nm, i) => {
          tx(ctx, nm, mx - 14, my + i * ch + ch / 2 + 1, { size: 14, color: C.GREY_B, align: 'right' });
          tx(ctx, nm, mx + i * cw + cw / 2, my - 10, { size: 14, color: C.GREY_B });
        });
        for (let r = 0; r < 5; r++) for (let c = 0; c < 5; c++) {
          const k = cat(r, c), shown = [0, p.z1, p.z2, p.d][k];
          const X = mx + c * cw + cw / 2, Y = my + r * ch + ch / 2 + 1;
          fade(ctx, 1 - shown, () => tx(ctx, '?', X, Y, { size: 14, color: C.GREY_D }));
          const col = Math.abs(p.cur - k) < 0.5 ? K.hi : k === 3 ? K.s : C.GREY_A;
          fade(ctx, shown, () => tx(ctx, k === 3 ? '1' : '0', X, Y, { size: 15, color: col, bold: k === 3 }));
        }
        tx(ctx, 'e_{0} = 1/√(2π),  c_{k} = cos kx / √π,  s_{k} = sin kx / √π', 724, 234, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'identity matrix: orthonormal', 724, 254, { size: 13, color: K.s });
      });
      // ---- right bottom: Bessel partial sums for f(x) = x
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 512, 272, 424, 200, { title: '6B.5  S_{N} = Σ_{k ≤ N} b_{k}^{2} ≤ ∫ f^{2} = 2π^{3}/3', color: K.s });
        const bx = 572, kx = 14;
        for (let k = 1; k <= 7; k++) {
          const y = 310 + (k - 1) * 20;
          let S = 0; for (let j = 1; j <= k; j++) S += bk(j) * bk(j);
          tx(ctx, 'N = ' + k, bx - 10, y, { size: 13, color: C.GREY_B, align: 'right' });
          fade(ctx, clamp(p.N - k + 1), () => {
            bar(ctx, bx, y, S, kx, K.s, 12);
            tx(ctx, fmt(S), 928, y, { size: 13, color: K.s, align: 'right' });
          });
        }
        seg(ctx, bx + bound * kx, 296, bx + bound * kx, 446, K.hi, { width: 2, dash: [5, 4] });
        tx(ctx, '20.67', bx + bound * kx - 4, 460, { size: 13, color: K.hi, align: 'right' });
        tx(ctx, 'increasing, bounded:  converges', 690, 460, { size: 13, color: C.GREY_A });
      });
    }, { g1: 1, g2: 0, g3: 0, g4: 0, z1: 1, z2: 0, d: 0, cur: 1, eG: 1, eB: 0, N: 3 });
    const n = F.note(s, 'And for every integer m (including m = 0), ∫_{−π}^{π} sin(mx) dx = 0 because sin(mx) is odd.');
    s.step('6B.4 Fundamental periodic integral: for any nonzero integer m ≠ 0, ∫<sub>−π</sub><sup>π</sup> cos(mx) dx = [sin(mx)/m]<sub>−π</sub><sup>π</sup> = 0.', t => {
      F.say(t, n, 'And for every integer m (including m = 0), ∫_{−π}^{π} sin(mx) dx = 0 because sin(mx) is odd.');
    });
    s.step('6B.4 Cross products: (sin jx)(cos kx) = (sin(j-k)x + sin(j+k)x)/2 integrates to 0 for all integers j, k.', t => {
      t.set(L, { cur: 2 });
      t.to(L, { g1: 0, g2: 1, z2: 1 }, { dur: 1 });
      F.say(t, n, 'For j ≠ k ≥ 1, j − k ≠ 0 and j + k ≠ 0, so (cos jx)(cos kx) and (sin jx)(sin kx) also integrate to 0.');
    });
    s.step('6B.4 Self inner products: ∫<sub>−π</sub><sup>π</sup> (1/√(2π))<sup>2</sup> dx = 2π / (2π) = 1', t => {
      t.set(L, { cur: 3 });
      t.to(L, { g2: 0, g3: 1, d: 1 }, { dur: 1 });
      F.say(t, n, 'For k ≥ 1: ∫_{−π}^{π} cos^{2}(kx)/π dx = ∫_{−π}^{π} (1 + cos(2kx))/(2 π) dx = 1, and likewise for sin^{2}.');
    });
    s.step('6B.5 Connect Fourier coefficients a<sub>k</sub>, b<sub>k</sub> to inner products with the orthonormal list of 6B.4.', t => {
      t.set(L, { cur: 0 });
      t.to(L, { g3: 0, g4: 1, eG: 0, eB: 1 }, { dur: 1 });
      F.say(t, n, '⟨f, 1/√(2π)⟩ = a_{0} / √(2),  ⟨f, cos(kx)/√(π)⟩ = a_{k},  and  ⟨f, sin(kx)/√(π)⟩ = b_{k}.');
    });
    s.step("6B.5 For every integer N ≥ 1, Bessel's Inequality (6.26) gives a<sub>0</sub><sup>2</sup> / 2 + Σ<sub>k=1</sub><sup>N</sup> (a<sub>k</sub><sup>2</sup> + b<sub>k</sub><sup>2</sup>) ≤ ∫<sub>−π</sub><sup>π</sup> f<sup>2</sup>.", t => {
      t.to(L, { N: 7 }, { dur: 2.4, ease: 'linear' });
      F.say(t, n, 'Monotone nondecreasing partial sums bounded above by ∫_{−π}^{π} f^{2} converge, and the limit obeys the same bound.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 6B.6
  (function () {
    if (!document.getElementById('s-6b6-sharp-perturbation-threshold')) return;
    const s = new Scene('#s-6b6-sharp-perturbation-threshold');
    F.title(s, 'Exercise 6B.6: perturbing an orthonormal basis by less than 1/√n keeps a basis, and 1/√n is sharp');
    const P = plane({ x: 40, y: 80, w: 420, h: 384, xr: [-1.0, 1.85], yr: [-1.0, 1.85] });
    const rr = 1 / R2;
    const L = F.layer(s, (ctx, p) => {
      const A = (x, y) => [P.X(x), P.Y(y)];
      panel(ctx, 24, 50, 452, 422, { color: K.v });
      P.draw(ctx);
      tx(ctx, 'n = 2', 60, 94, { size: 14, color: C.GREY_B, align: 'left' });
      // the two disks of radius 1/sqrt(2)
      circ(ctx, P.X(1), P.Y(0), rr * P.k, K.s, { fill: K.s, fa: 0.1, dash: [5, 4] });
      circ(ctx, P.X(0), P.Y(1), rr * P.k, K.s, { fill: K.s, fa: 0.1, dash: [5, 4] });
      tx(ctx, 'radius 1/√2', A(1, 0.78)[0] + 4, A(1, 0.78)[1] - 6, { size: 13.5, color: K.s, align: 'left' });
      const m = p.m;
      const v1 = [lerp(0.8, 0.5, m), lerp(-0.3, -0.5, m)], v2 = [lerp(0.2, -0.5, m), lerp(0.75, 0.5, m)];
      // the line y = -x, tangent to both circles
      fade(ctx, p.ln, () => {
        clipP(ctx, P, () => seg(ctx, ...A(-1.0, 1.0), ...A(1.0, -1.0), K.bad, { width: 2.2, dash: [7, 5] }));
        ra(ctx, ...A(0.5, -0.5), ...A(1, 0), ...A(0, 0), K.hi, 9);
        ra(ctx, ...A(-0.5, 0.5), ...A(0, 1), ...A(0, 0), K.hi, 9);
        tx(ctx, 'v_{1} + v_{2} = 0', A(-0.8, 0.8)[0] + 4, A(-0.8, 0.8)[1] - 16, { size: 14, color: K.bad, align: 'left' });
      });
      // the parallelogram spanned by v_1, v_2
      poly(ctx, [A(0, 0), A(...v1), A(v1[0] + v2[0], v1[1] + v2[1]), A(...v2)], K.U, { fa: 0.16, width: 1 });
      // u and the arrows e_k - v_k
      fade(ctx, p.uu, () => {
        vec(ctx, ...A(0, 0), ...A(0.5, 0.5), K.s, { width: 3.4 });
        tx(ctx, 'u', A(0.5, 0.5)[0] + 6, A(0.5, 0.5)[1] + 10, { size: 15, color: K.s, align: 'left' });
        tx(ctx, '‖u‖ = 1/√2', A(0.5, 0.5)[0] + 6, A(0.5, 0.5)[1] - 12, { size: 13.5, color: K.s, align: 'left' });
      });
      [[v1, [1, 0]], [v2, [0, 1]]].forEach(([v, e]) => {
        fade(ctx, 1 - p.uu, () => seg(ctx, ...A(...v), ...A(...e), K.hi, { width: 1.8, dash: [4, 3] }));
        fade(ctx, p.uu, () => vec(ctx, ...A(...v), ...A(...e), K.s, { width: 2, dash: [5, 4], head: 8 }));
      });
      vec(ctx, ...A(0, 0), ...A(1, 0), K.w, { width: 3 });
      vec(ctx, ...A(0, 0), ...A(0, 1), K.w, { width: 3 });
      vec(ctx, ...A(0, 0), ...A(...v1), K.v, { width: 3.2 });
      vec(ctx, ...A(0, 0), ...A(...v2), K.v, { width: 3.2 });
      tx(ctx, 'e_{1}', A(1, 0)[0] + 8, A(1, 0)[1] - 10, { size: 15, color: K.w, align: 'left' });
      tx(ctx, 'e_{2}', A(0, 1)[0] - 8, A(0, 1)[1] - 10, { size: 15, color: K.w, align: 'right' });
      tx(ctx, 'v_{1}', A(...v1)[0] + 4, A(...v1)[1] + 16, { size: 15, color: K.v, align: 'left' });
      tx(ctx, 'v_{2}', A(...v2)[0] - 8, A(...v2)[1] - 10, { size: 15, color: K.v, align: 'right' });
      const d1 = Math.hypot(1 - v1[0], v1[1]), d2 = Math.hypot(v2[0], 1 - v2[1]);
      fade(ctx, 1 - p.uu, () => {
        tx(ctx, '‖e_{1} - v_{1}‖ = ' + fmt(d1), A(1.2, -0.86)[0], A(1.2, -0.86)[1], { size: 13.5, color: K.hi });
        tx(ctx, '‖e_{2} - v_{2}‖ = ' + fmt(d2), A(0.42, 1.62)[0] + 10, A(0.42, 1.62)[1], { size: 13.5, color: K.hi, align: 'left' });
      });
      fade(ctx, p.uu, () => {
        tx(ctx, '‖e_{k} - v_{k}‖ = ' + fmt(Math.max(d1, d2)), A(1.2, -0.86)[0], A(1.2, -0.86)[1], { size: 13.5, color: K.s });
      });
      // ---- right: the proof
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 488, 50, 448, 300, { title: '6B.6(a)  ‖e_{k} - v_{k}‖ < 1/√n for each k', color: K.v });
        const x = 712, r = [p.r1, p.r2, p.r3];
        fade(ctx, 0.35 + 0.65 * r[0], () => {
          tx(ctx, 'length n = dim V:  independence suffices (2.38)', x, 98, { size: 14 });
          tx(ctx, 'suppose a_{1}v_{1} + .. + a_{n}v_{n} = 0,  some a_{k} ≠ 0', x, 122, { size: 14, color: K.v });
        });
        fade(ctx, 0.35 + 0.65 * r[1], () => {
          tx(ctx, 'Σ a_{k}e_{k} = Σ a_{k}(e_{k} - v_{k})', x, 156, { size: 14.5 });
          tx(ctx, '√(Σ |a_{k}|^{2}) = ‖Σ a_{k}e_{k}‖   (6.24)', x, 182, { size: 14.5, color: K.s });
          tx(ctx, '≤ Σ |a_{k}| ‖e_{k} - v_{k}‖   (triangle)', x, 206, { size: 14.5 });
          tx(ctx, '< (1/√n) Σ |a_{k}|', x, 230, { size: 14.5, color: K.hi });
        });
        fade(ctx, 0.35 + 0.65 * r[2], () => {
          tx(ctx, 'Cauchy-Schwarz on (1, .., 1) and (|a_{1}|, .., |a_{n}|):', x, 262, { size: 14 });
          tx(ctx, 'Σ |a_{k}| ≤ √n √(Σ |a_{k}|^{2})', x, 286, { size: 14.5, color: K.s });
          tx(ctx, 'so √(Σ |a_{k}|^{2}) < √(Σ |a_{k}|^{2}):  impossible', x, 312, { size: 14, color: K.bad });
          tx(ctx, 'all a_{k} = 0,  v_{1}, .., v_{n} is a basis', x, 336, { size: 14, color: K.s, bold: true });
        });
      });
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 488, 358, 448, 114, { title: '6B.6(b)  radius exactly 1/√n can fail', color: K.bad });
        fade(ctx, 0.35 + 0.65 * p.uu, () => {
          tx(ctx, 'u = (e_{1} + .. + e_{n})/n,  ‖u‖^{2} = n (1/n)^{2} = 1/n', 712, 402, { size: 14, color: K.s });
        });
        fade(ctx, 0.35 + 0.65 * p.m, () => {
          tx(ctx, 'v_{k} = e_{k} - u:  v_{1} = (1/2, -1/2),  v_{2} = (-1/2, 1/2)', 712, 428, { size: 14, color: K.v });
          tx(ctx, 'v_{1} + .. + v_{n} = (e_{1} + .. + e_{n}) - nu = 0', 712, 452, { size: 14, color: K.bad });
        });
      });
    }, { eA: 1, eB: 0, r1: 1, r2: 0, r3: 0, uu: 0, m: 0, ln: 0 });
    const n = F.note(s, 'Suppose a_{1} v_{1} + ⋯ + a_{n} v_{n} = 0, and assume for contradiction that some a_{k} ≠ 0.');
    s.step('6B.6(a) Since length(v<sub>1</sub>, …, v<sub>n</sub>) = n = dim V, by 2.38 it suffices to prove v<sub>1</sub>, …, v<sub>n</sub> is linearly independent.', t => {
      F.say(t, n, 'Suppose a_{1} v_{1} + ⋯ + a_{n} v_{n} = 0, and assume for contradiction that some a_{k} ≠ 0.');
    });
    s.step('6B.6(a) Rewrite sum a<sub>k</sub> e<sub>k</sub> = sum a<sub>k</sub> (e<sub>k</sub> − v<sub>k</sub>); take norms using 6.24 on LHS and Triangle Inequality on RHS.', t => {
      t.to(L, { r2: 1 }, { dur: 1 });
      F.say(t, n, '√(sum |a_{k}|^{2}) = ‖sum a_{k} e_{k}‖ ≤ sum |a_{k}| ‖e_{k} − v_{k}‖ < (1 / √(n)) sum |a_{k}|.');
    });
    s.step('6B.6(a) Apply Cauchy-Schwarz (6.16a) in R<sup>n</sup> to (1, …, 1) and (|a<sub>1</sub>|, …, |a<sub>n</sub>|): sum |a<sub>k</sub>| ≤ √(n) √(sum |a<sub>k</sub>|<sup>2</sup>).', t => {
      t.to(L, { r3: 1 }, { dur: 1 });
      F.say(t, n, 'Yields strict contradiction √(sum |a_{k}|^{2}) < √(sum |a_{k}|^{2}) → all a_{k} = 0, so v_{1}, …, v_{n} is a basis.');
    });
    s.step('6B.6(b) Sharp boundary construction at ‖e<sub>k</sub> − v<sub>k</sub>‖ = 1 / √(n): set u = (e<sub>1</sub> + ⋯ + e<sub>n</sub>) / n.', t => {
      t.to(L, { eA: 0, eB: 1, uu: 1 }, { dur: 1.1 });
      F.say(t, n, 'By Theorem 6.24, ‖u‖^{2} = n · (1/n)^{2} = 1/n, so ‖u‖ = 1 / √(n).');
    });
    s.step('6B.6(b) Define v<sub>k</sub> = e<sub>k</sub> − u for k = 1, …, n: then ‖e<sub>k</sub> − v<sub>k</sub>‖ = ‖u‖ = 1 / √(n) for each k.', t => {
      t.to(L, { m: 1 }, { dur: 1.8 });
      t.then(0.1);
      t.to(L, { ln: 1 }, { dur: 0.8 });
      F.say(t, n, 'Yet v_{1} + ⋯ + v_{n} = (e_{1} + ⋯ + e_{n}) − n · u = 0, so v_{1}, …, v_{n} is linearly dependent.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 6B.7-6B.10
  (function () {
    if (!document.getElementById('s-6b7-6b10-gram-schmidt-uniqueness-d-matrix')) return;
    const s = new Scene('#s-6b7-6b10-gram-schmidt-uniqueness-d-matrix');
    F.title(s, 'Exercises 6B.7-6B.10: Gram-Schmidt in R^{3} and on P_{2}([0, 1]), the matrix of D, and uniqueness');
    // small cabinet sketch of R^3 (x_1 toward the viewer) and the true-angle plane e_1^perp = x_2x_3-plane
    const Q = (a, b, c) => [100 + 60 * (b - 0.5 * a), 250 - 60 * (c - 0.35 * a)];
    const h = 1 / R2;
    const P2 = plane({ x: 215, y: 84, w: 255, h: 270, xr: [-0.95, 1.7], yr: [-0.9, 2.15] });
    const PP = plane({ x: 506, y: 82, w: 222, h: 214, xr: [-0.06, 1.06], yr: [-1.6, 2.5], equal: false, grid: false });
    const e1 = x => 1, e2 = x => Math.sqrt(12) * (x - 0.5), e3 = x => Math.sqrt(180) * (x * x - x + 1 / 6);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: R^3
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 456, 422, { title: '6B.7, 6B.9, 6B.10  Gram-Schmidt in R^{3}', color: K.w });
        // the 3D sketch: v_1, v_2, v_3 all have first coordinate 1 = <v_k, e_1>
        poly(ctx, [Q(0, -0.8, 0), Q(0, 1.5, 0), Q(0, 1.5, 2.4), Q(0, -0.8, 2.4)], K.U, { fa: 0.1, width: 1 });
        seg(ctx, ...Q(0, -0.8, 0), ...Q(0, 1.6, 0), C.GREY_C, { width: 1.2 });
        seg(ctx, ...Q(0, 0, 0), ...Q(0, 0, 2.5), C.GREY_C, { width: 1.2 });
        seg(ctx, ...Q(0, 0, 0), ...Q(1.45, 0, 0), C.GREY_C, { width: 1.2 });
        tx(ctx, 'x_{1}', Q(1.45, 0, 0)[0] - 6, Q(1.45, 0, 0)[1] + 4, { size: 13, color: C.GREY_B, align: 'right' });
        tx(ctx, 'x_{2}', Q(0, 1.6, 0)[0] + 4, Q(0, 1.6, 0)[1] + 12, { size: 13, color: C.GREY_B });
        tx(ctx, 'x_{3}', Q(0, 0, 2.5)[0] + 6, Q(0, 0, 2.5)[1] + 2, { size: 13, color: C.GREY_B, align: 'left' });
        [[1, 1, 1], [1, 1, 2]].forEach(v => seg(ctx, ...Q(...v), ...Q(0, v[1], v[2]), C.GREY_B, { width: 1.2, dash: [3, 3] }));
        vec(ctx, ...Q(0, 0, 0), ...Q(1, 1, 1), K.v, { width: 2.4, head: 8 });
        vec(ctx, ...Q(0, 0, 0), ...Q(1, 1, 2), K.v, { width: 2.4, head: 8 });
        vec(ctx, ...Q(0, 0, 0), ...Q(1, 0, 0), K.w, { width: 3, head: 8 });
        tx(ctx, 'v_{1} = e_{1}', Q(1, 0, 0)[0] + 8, Q(1, 0, 0)[1] + 8, { size: 13, color: K.w, align: 'left' });
        tx(ctx, 'v_{2}', Q(1, 1, 1)[0] + 6, Q(1, 1, 1)[1] + 8, { size: 13.5, color: K.v, align: 'left' });
        tx(ctx, 'v_{3}', Q(1, 1, 2)[0] + 6, Q(1, 1, 2)[1] + 4, { size: 13.5, color: K.v, align: 'left' });
        tx(ctx, 'e_{1}^{⊥} = x_{2}x_{3}-plane', 118, 310, { size: 13, color: K.U });
        tx(ctx, '⟨v_{k}, e_{1}⟩ = 1  (k = 1, 2, 3)', 118, 332, { size: 13, color: C.GREY_A });
        tx(ctx, 'remove e_{1}: the rest is in e_{1}^{⊥}', 118, 352, { size: 13, color: C.GREY_A });
        // the plane e_1^perp with coordinates (x_2, x_3), drawn with true angles
        P2.draw(ctx);
        const B = (x, y) => [P2.X(x), P2.Y(y)];
        tx(ctx, 'x_{2}', P2.x + P2.w - 2, P2.Y(0) + 13, { size: 13, color: C.GREY_B, align: 'right' });
        tx(ctx, 'x_{3}', P2.X(0) - 6, P2.y + 8, { size: 13, color: C.GREY_B, align: 'right' });
        clipP(ctx, P2, () => seg(ctx, ...B(-0.9, -0.9), ...B(2.2, 2.2), K.U, { width: 1.8 }));
        tx(ctx, 'span(e_{2})', B(-0.15, -0.7)[0], B(-0.15, -0.7)[1], { size: 13, color: K.U, align: 'left' });
        const fcol = p.pos > 0.5 ? K.hi : K.w;
        // v_3 - e_1 = (1, 2): its projection (3/2, 3/2) on span(e_2) and the residual f_3
        vec(ctx, ...B(0, 0), ...B(1, 2), K.v, { width: 2.6 });
        tx(ctx, 'v_{3} - e_{1}', B(1, 2)[0] - 8, B(1, 2)[1] - 4, { size: 13.5, color: K.v, align: 'right' });
        dot(ctx, ...B(1.5, 1.5), K.U, 4.5);
        vec(ctx, ...B(1.5, 1.5), ...B(1, 2), fcol, { width: 3, head: 9 });
        ra(ctx, ...B(1.5, 1.5), ...B(0, 0), ...B(1, 2), K.hi, 9);
        tx(ctx, 'f_{3}', B(1.3, 1.85)[0] + 8, B(1.3, 1.85)[1] - 6, { size: 14.5, color: fcol, align: 'left' });
        // v_2 - e_1 = (1, 1) = f_2
        vec(ctx, ...B(0, 0), ...B(1, 1), fcol, { width: 3 });
        tx(ctx, 'f_{2} = v_{2} - e_{1}', B(1, 1)[0] + 10, B(1, 1)[1] + 8, { size: 13.5, color: fcol, align: 'left' });
        // outputs e_2, e_3
        vec(ctx, ...B(0, 0), ...B(h, h), K.w, { width: 4 });
        vec(ctx, ...B(0, 0), ...B(-h, h), K.w, { width: 4 });
        ra(ctx, ...B(0, 0), ...B(h, h), ...B(-h, h), K.hi, 10);
        tx(ctx, 'e_{2}', B(h, h)[0] + 4, B(h, h)[1] + 18, { size: 14.5, color: K.w, align: 'left' });
        tx(ctx, 'e_{3}', B(-h, h)[0] - 6, B(-h, h)[1] - 6, { size: 14.5, color: K.w, align: 'right' });
        fade(ctx, p.pos * (1 - p.uq), () => {
          // the component of v_3 - e_1 along e_3 has length ||f_3||
          seg(ctx, ...B(1, 2), ...B(-0.5, 0.5), K.hi, { width: 1.3, dash: [3, 4] });
          ra(ctx, ...B(-0.5, 0.5), ...B(0, 0), ...B(1, 2), K.hi, 8);
          tx(ctx, '1/√2', B(-0.5, 0.5)[0] - 8, B(-0.5, 0.5)[1] + 2, { size: 13.5, color: K.hi, align: 'right' });
        });
        fade(ctx, p.uq, () => {
          vec(ctx, ...B(0, 0), ...B(h, -h), K.bad, { width: 3, dash: [6, 4] });
          cross(ctx, ...B(0.85 * h, -0.85 * h), 6, K.bad);
          tx(ctx, '-e_{3}', B(h, -h)[0] + 10, B(h, -h)[1] + 4, { size: 14.5, color: K.bad, align: 'left' });
        });
        // text under the pictures
        const x = 252;
        fade(ctx, 1 - Math.max(p.pos, p.uq), () => {
          tx(ctx, 'f_{2} = v_{2} - ⟨v_{2}, e_{1}⟩e_{1} = (0, 1, 1),  ‖f_{2}‖ = √2', x, 396, { size: 14 });
          tx(ctx, 'f_{3} = v_{3} - e_{1} - (3/√2)e_{2} = (0, -1/2, 1/2),  ‖f_{3}‖ = 1/√2', x, 420, { size: 14 });
          tx(ctx, 'span(e_{1}, .., e_{k}) = span(v_{1}, .., v_{k}):  T stays upper-triangular', x, 446, { size: 13.5, color: K.hi });
        });
        fade(ctx, p.pos * (1 - p.uq), () => {
          tx(ctx, '⟨v_{1}, e_{1}⟩ = 1 = ‖f_{1}‖ > 0', x, 396, { size: 14, color: K.s });
          tx(ctx, '⟨v_{2}, e_{2}⟩ = 2/√2 = √2 = ‖f_{2}‖ > 0', x, 420, { size: 14, color: K.s });
          tx(ctx, '⟨v_{3}, e_{3}⟩ = (-1 + 2)/√2 = 1/√2 = ‖f_{3}‖ > 0', x, 444, { size: 14, color: K.s });
        });
        fade(ctx, p.uq, () => {
          tx(ctx, 'unit vectors in span(v_{1}, v_{2}, v_{3}) orthogonal to e_{1}, e_{2}:  ±e_{3}', x, 396, { size: 13.5 });
          tx(ctx, '⟨v_{3}, -e_{3}⟩ = -1/√2 < 0:  rejected', x, 420, { size: 14, color: K.bad });
          tx(ctx, "so e'_{3} = e_{3}:  the output is unique", x, 446, { size: 14, color: K.s, bold: true });
        });
      });
      // ---- right: P_2 on [0, 1] and M(D)
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 490, 50, 446, 422, { title: '6B.8  ⟨p, q⟩ = ∫_{0}^{1} pq on P_{2}(R)', color: K.p });
        axes(ctx, PP, { xt: [[0.5, '1/2'], [1, '1']], yt: [[1, '1'], [2, '2'], [-1, '-1']] });
        curve(ctx, PP, e1, 0, 1, K.w, { width: 2.6 });
        curve(ctx, PP, e2, 0, 1, K.v, { width: 2.6 });
        curve(ctx, PP, e3, 0, 1, K.U, { width: 2.6 });
        tx(ctx, 'e_{1}', PP.X(1) + 6, PP.Y(1), { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'e_{2}', PP.X(1) + 6, PP.Y(Math.sqrt(3)), { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'e_{3}', PP.X(1) + 6, PP.Y(Math.sqrt(5)) - 2, { size: 14, color: K.U, align: 'left' });
        const cx = 766;
        tx(ctx, 'f_{2} = x - 1/2', cx, 96, { size: 14, align: 'left' });
        tx(ctx, '‖f_{2}‖^{2} = 1/12', cx, 118, { size: 14, color: K.s, align: 'left' });
        tx(ctx, 'f_{3} = x^{2} - x + 1/6', cx, 146, { size: 14, align: 'left' });
        tx(ctx, '‖f_{3}‖^{2} = 1/180', cx, 168, { size: 14, color: K.s, align: 'left' });
        tx(ctx, 'e_{1} = 1', cx, 202, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'e_{2} = √12 (x - 1/2)', cx, 226, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'e_{3} = √180 (x^{2} - x + 1/6)', cx, 250, { size: 13.5, color: K.U, align: 'left' });
        tx(ctx, 'e_{3}(0) = √5,  e_{3}(1/2) = -√5/2', cx, 278, { size: 13, color: C.GREY_B, align: 'left' });
        fade(ctx, 0.3 + 0.7 * p.md, () => {
          tx(ctx, 'M(D) =', 572, 384, { size: 15, color: K.T, align: 'right' });
          const cells = [['0', '2√3', '0'], ['0', '0', '2√15'], ['0', '0', '0']];
          matrix(ctx, 584, 340, cells, { cw: 56, ch: 30, size: 15, color: (r, c) => (cells[r][c] === '0' ? C.GREY_C : K.T),
            bg: (r, c) => (r >= c && p.md > 0.5 ? K.hi : null) });
          ['De_{1}', 'De_{2}', 'De_{3}'].forEach((s2, i) => tx(ctx, s2, 584 + i * 56 + 28, 328, { size: 13.5, color: C.GREY_B }));
          tx(ctx, 'De_{1} = 0', cx, 352, { size: 14, align: 'left' });
          tx(ctx, 'De_{2} = √12 = 2√3 e_{1}', cx, 376, { size: 14, color: K.T, align: 'left' });
          tx(ctx, 'De_{3} = √180 (2x - 1)', cx, 400, { size: 14, align: 'left' });
          tx(ctx, '= 2√15 e_{2}', cx + 22, 422, { size: 14, color: K.T, align: 'left' });
          tx(ctx, 'zero on and below the diagonal: upper-triangular', 713, 456, { size: 13.5, color: K.hi });
        });
      });
    }, { eL: 1, eR: 0, md: 0, pos: 0, uq: 0 });
    const n = F.note(s, 'e_{1} = (1,0,0); f_{2} = (0,1,1) ⇒ e_{2} = (0, 1/√(2), 1/√(2)); f_{3} = (0, −1/2, 1/2) ⇒ e_{3} = (0, −1, 1)/√(2).');
    s.step('6B.7 Follow Proof of Theorem 6.37: run Gram-Schmidt (6.32) on v<sub>1</sub>=(1,0,0), v<sub>2</sub>=(1,1,1), v<sub>3</sub>=(1,1,2).', t => {
      F.say(t, n, 'e_{1} = (1,0,0); f_{2} = (0,1,1) ⇒ e_{2} = (0, 1/√(2), 1/√(2)); f_{3} = (0, −1/2, 1/2) ⇒ e_{3} = (0, −1, 1)/√(2).');
    });
    s.step('6B.8(a) On P<sub>2</sub>(R) with ⟨p,q⟩ = ∫<sub>0</sub><sup>1</sup> pq: f<sub>1</sub> = 1 (‖f<sub>1</sub>‖=1), f<sub>2</sub> = x − 1/2 (‖f<sub>2</sub>‖<sup>2</sup> = 1/12), so e<sub>2</sub> = √(12)(x − 1/2).', t => {
      t.to(L, { eL: 0, eR: 1 }, { dur: 1 });
      F.say(t, n, 'f_{3} = x^{2} − (1/3)·1 − 12·(1/12)·(x − 1/2) = x^{2} − x + 1/6 (‖f_{3}‖^{2} = 1/180) → e_{3} = √(180)(x^{2}-x+1/6).');
    });
    s.step('6B.8(b) Differentiate: De<sub>1</sub> = 0, De<sub>2</sub> = 2·√(3) e<sub>1</sub>, De<sub>3</sub> = 2·√(180)(x − 1/2) = 2·√(15) e<sub>2</sub>.', t => {
      t.to(L, { md: 1 }, { dur: 1 });
      F.say(t, n, 'Gives strictly upper-triangular M(D) = [[0, 2·√(3), 0], [0, 0, 2·√(15)], [0, 0, 0]].');
    });
    s.step('6B.9 In 6.32, v<sub>k</sub> = f<sub>k</sub> + u<sub>k</sub> where u<sub>k</sub> ∈ span(f<sub>1</sub>, …, f<sub>k−1</sub>) = span(e<sub>1</sub>, …, e<sub>k−1</sub>) is orthogonal to e<sub>k</sub>.', t => {
      t.to(L, { eR: 0, eL: 1, pos: 1 }, { dur: 1 });
      F.say(t, n, 'Thus ⟨v_{k}, e_{k}⟩ = ⟨f_{k}, f_{k} / ‖f_{k}‖⟩ + 0 = ‖f_{k}‖^{2} / ‖f_{k}‖ = ‖f_{k}‖ > 0.');
    });
    s.step("6B.10 Uniqueness by induction on k: if e′<sub>1</sub>, …, e′<sub>k−1</sub> = e<sub>1</sub>, …, e<sub>k−1</sub> and span(e′<sub>1</sub>, …, e′<sub>k</sub>) = span(v<sub>1</sub>, …, v<sub>k</sub>) = span(e<sub>1</sub>, …, e<sub>k</sub>), then e′<sub>k</sub> lies in span(e<sub>1</sub>, …, e<sub>k</sub>).", t => {
      t.to(L, { uq: 1 }, { dur: 1.1 });
      F.say(t, n, "e′_{k} ⊥ e_{1}, …, e_{k−1} forces e′_{k} = c e_{k}; ‖e′_{k}‖=1 gives |c|=1, and 0 < ⟨v_{k}, e′_{k}⟩ = conj(c)⟨v_{k}, e_{k}⟩ gives c = 1.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 6B.11-6B.12
  (function () {
    if (!document.getElementById('s-6b11-6b12-riesz-polynomials-on-01')) return;
    const s = new Scene('#s-6b11-6b12-riesz-polynomials-on-01');
    F.title(s, 'Exercises 6B.11-6B.12: Riesz polynomials q with φ(p) = ⟨p, q⟩ = ∫_{0}^{1} pq on P_{2}(R)');
    const PA = plane({ x: 48, y: 82, w: 404, h: 224, xr: [-0.04, 1.06], yr: [-1.8, 2.6], equal: false, grid: false });
    const PB = plane({ x: 508, y: 82, w: 404, h: 224, xr: [-0.04, 1.06], yr: [-2.0, 2.4], equal: false, grid: false });
    const e1 = x => 1, e2 = x => Math.sqrt(12) * (x - 0.5), e3 = x => Math.sqrt(180) * (x * x - x + 1 / 6);
    const q1 = x => -1.5 + 15 * x - 15 * x * x, q2 = x => 12 / (PI * PI) * (1 - 2 * x);
    const cs = x => Math.cos(PI * x);
    const xt = [[0.5, '1/2'], [1, '1']];
    const L = F.layer(s, (ctx, p) => {
      // ---- 6B.11
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 452, 422, { title: '6B.11  φ(p) = p(1/2)', color: K.phi });
        axes(ctx, PA, { xt, yt: [[1, '1'], [2, '2'], [-1, '-1']] });
        seg(ctx, PA.X(0.5), PA.y, PA.X(0.5), PA.y + PA.h, K.phi, { width: 1.8, dash: [6, 4] });
        fade(ctx, 1 - 0.65 * p.q1, () => {
          curve(ctx, PA, e1, 0, 1, K.w);
          curve(ctx, PA, e2, 0, 1, K.v);
          curve(ctx, PA, e3, 0, 1, K.U);
          tx(ctx, 'e_{1}', PA.X(1) + 6, PA.Y(1), { size: 14, color: K.w, align: 'left' });
          tx(ctx, 'e_{2}', PA.X(1) + 6, PA.Y(Math.sqrt(3)), { size: 14, color: K.v, align: 'left' });
          tx(ctx, 'e_{3}', PA.X(1) + 6, PA.Y(Math.sqrt(5)) - 2, { size: 14, color: K.U, align: 'left' });
          [[1, K.w, '1'], [0, K.v, '0'], [-Math.sqrt(180) / 12, K.U, '-√180/12']].forEach(([v, col, lab]) => {
            dot(ctx, PA.X(0.5), PA.Y(v), col, 5.5);
            if (v === 0) tx(ctx, lab, PA.X(0.5) - 10, PA.Y(v) - 10, { size: 13.5, color: col, align: 'right' });
            else tx(ctx, lab, PA.X(0.5) + 10, PA.Y(v) + (v < 0 ? 15 : -10), { size: 13.5, color: col, align: 'left' });
          });
        });
        fade(ctx, p.q1, () => {
          curve(ctx, PA, q1, 0, 1, K.p, { width: 3.4 });
          dot(ctx, PA.X(0.5), PA.Y(2.25), K.p, 5);
          tx(ctx, 'q', PA.X(0.2), PA.Y(q1(0.2)) - 14, { size: 16, color: K.p });
          tx(ctx, 'q(0) = q(1) = -3/2', PA.X(0.02) + 4, PA.Y(-1.5) + 18, { size: 13, color: K.p, align: 'left' });
        });
        tx(ctx, 'q = φ(e_{1})e_{1} + φ(e_{2})e_{2} + φ(e_{3})e_{3}   (6.43)', 250, 336, { size: 14 });
        tx(ctx, 'φ(e_{1}) = 1,  φ(e_{2}) = 0,  φ(e_{3}) = -√180/12 ≈ -1.118', 250, 360, { size: 14, color: K.phi });
        fade(ctx, 0.3 + 0.7 * p.q1, () => {
          tx(ctx, 'q = 1 - 15(x^{2} - x + 1/6) = -3/2 + 15x - 15x^{2}', 250, 392, { size: 14.5, color: K.p });
          tx(ctx, '∫q = 1,   ∫xq = 1/2,   ∫x^{2}q = 1/4', 250, 420, { size: 14, color: K.s });
          tx(ctx, 'equal to 1, 1/2, (1/2)^{2}:  ⟨p, q⟩ = p(1/2) on 1, x, x^{2}', 250, 446, { size: 13.5, color: K.hi });
        });
      });
      // ---- 6B.12
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 484, 50, 452, 422, { title: '6B.12  φ(p) = ∫_{0}^{1} p(x) cos(πx) dx', color: K.phi });
        axes(ctx, PB, { xt, yt: [[1, '1'], [2, '2'], [-1, '-1']] });
        seg(ctx, PB.X(0.5), PB.y, PB.X(0.5), PB.y + PB.h, C.GREY_B, { width: 1.3, dash: [4, 4] });
        tx(ctx, 'u = 0', PB.X(0.5) + 6, PB.y + 8, { size: 13, color: C.GREY_B, align: 'left' });
        const a3 = 1 - p.r5 * 0.7;
        fade(ctx, (1 - p.r4) * a3, () => sarea(ctx, PB, cs, 0, 1, K.s, K.bad, 0.26));
        fade(ctx, a3, () => {
          curve(ctx, PB, cs, 0, 1, K.phi, { width: 3 });
          tx(ctx, 'cos πx', PB.X(0.62), PB.Y(-1.45), { size: 14, color: K.phi });
        });
        fade(ctx, p.r4 * a3, () => {
          const pe2 = x => e2(x) * cs(x), pe3 = x => e3(x) * cs(x);
          sarea(ctx, PB, pe2, 0, 1, null, K.v, 0.3);
          curve(ctx, PB, pe3, 0, 1, K.U, { width: 2, dash: [6, 4] });
          curve(ctx, PB, pe2, 0, 1, K.v, { width: 2.4 });
          tx(ctx, 'e_{3} cos πx (odd)', PB.X(0.21), PB.Y(2.05), { size: 13.5, color: K.U });
          tx(ctx, 'e_{2} cos πx ≤ 0', PB.X(0.5), PB.Y(-0.9), { size: 13.5, color: K.v });
        });
        fade(ctx, p.r5, () => {
          curve(ctx, PB, q2, 0, 1, K.p, { width: 3.4 });
          tx(ctx, 'q', PB.X(0.86), PB.Y(q2(0.86)) - 14, { size: 16, color: K.p });
          tx(ctx, '12/π^{2}', PB.X(0) + 6, PB.Y(q2(0)) - 12, { size: 13.5, color: K.p, align: 'left' });
        });
        tx(ctx, 'u = x - 1/2:  cos(π(u + 1/2)) = -sin(πu), odd in u', 710, 336, { size: 14, color: K.phi });
        fade(ctx, 0.3 + 0.7 * p.r4, () => {
          tx(ctx, 'e_{1}, e_{3} even in u:  φ(e_{1}) = φ(e_{3}) = 0', 710, 362, { size: 14 });
          tx(ctx, 'φ(e_{2}) = √12 (-2/π^{2}) ≈ -0.702  (blue area)', 710, 386, { size: 14, color: K.v });
        });
        fade(ctx, 0.3 + 0.7 * p.r5, () => {
          tx(ctx, 'q = φ(e_{2})e_{2} = (12/π^{2})(1 - 2x)', 710, 418, { size: 14.5, color: K.p });
          tx(ctx, 'check: ∫q = 0 = ∫cos πx,   ∫xq = -2/π^{2} = ∫x cos πx', 710, 446, { size: 13.5, color: K.s });
        });
      });
    }, { eA: 1, q1: 0, eB: 0, r4: 0, r5: 0 });
    const n = F.note(s, 'For φ(p) = p(1/2): φ(e_{1}) = 1, φ(e_{2}) = √(12)(1/2 − 1/2) = 0, φ(e_{3}) = √(180)(−1/12).');
    s.step('6B.11 Apply Riesz formula 6.43 q = φ(e<sub>1</sub>)e<sub>1</sub> + φ(e<sub>2</sub>)e<sub>2</sub> + φ(e<sub>3</sub>)e<sub>3</sub> using the [0, 1] ONB of 6B.8 (all values real, so no conjugates).', t => {
      F.say(t, n, 'For φ(p) = p(1/2): φ(e_{1}) = 1, φ(e_{2}) = √(12)(1/2 − 1/2) = 0, φ(e_{3}) = √(180)(−1/12).');
    });
    s.step('6B.11 Assemble q(x) = 1·1 + 0 + (−√(180)/12)·√(180)(x<sup>2</sup> − x + 1/6) = 1 − 15(x<sup>2</sup> − x + 1/6).', t => {
      t.to(L, { q1: 1 }, { dur: 1.1 });
      F.say(t, n, 'Simplifies to q(x) = −3/2 + 15x − 15x^{2} (check: ∫_{0}^{1} q = 1, ∫_{0}^{1} × q = 1/2, ∫_{0}^{1} x^{2} q = 1/4).');
    });
    s.step('6B.12 Apply 6.43 to φ(p) = ∫<sub>0</sub><sup>1</sup> p(x) cos(π x) dx on the same [0, 1] ONB e<sub>1</sub>, e<sub>2</sub>, e<sub>3</sub>.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      F.say(t, n, 'Substitute u = x − 1/2 in [−1/2, 1/2]: cos(π(u + 1/2)) = −sin(π u) is odd in u.');
    });
    s.step('6B.12 Because e<sub>1</sub> = 1 and e<sub>3</sub> = √(180)(u<sup>2</sup> − 1/12) are even in u, both φ(e<sub>1</sub>) = 0 and φ(e<sub>3</sub>) = 0.', t => {
      t.to(L, { r4: 1 }, { dur: 1.1 });
      F.say(t, n, 'Only e_{2} = √(12) u survives: ∫_{−1/2}^{1/2} u(−sin(π u)) du = −2/π^{2}, so φ(e_{2}) = −2·√(12)/π^{2}.');
    });
    s.step('6B.12 Assemble q(x) = φ(e<sub>2</sub>) e<sub>2</sub>(x) = (−2·√(12)/π<sup>2</sup>) · √(12)(x − 1/2) = (−24/π<sup>2</sup>)(x − 1/2).', t => {
      t.to(L, { r5: 1 }, { dur: 1.1 });
      F.say(t, n, 'Simplifies to q(x) = (12 / π^{2})(1 − 2x): a degree-1 polynomial, which is allowed in P_{2}(R).');
    });
    s.done();
  })();
})();
