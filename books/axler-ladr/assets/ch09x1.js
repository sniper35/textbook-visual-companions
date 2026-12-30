/* Axler, Linear Algebra Done Right 4e, ch09x1 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, slots, matrix, fade, blob, lerp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // ---------------------------------------------------------------- small helpers
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    if (o.width !== 0) { ctx.strokeStyle = o.stroke || color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  }
  // A parametric curve t -> [x, y] (data units of plane P), t in [a, b], clipped to P.
  function path(ctx, P, fn, a, b, color, o = {}) {
    const n = o.n ?? 160, u = o.u ?? 1;
    if (u <= 0.001) return;
    clipP(ctx, P, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []); ctx.beginPath();
      for (let i = 0; i <= n * u; i++) { const [x, y] = fn(a + (b - a) * i / n); i ? ctx.lineTo(P.X(x), P.Y(y)) : ctx.moveTo(P.X(x), P.Y(y)); }
      if (o.close) ctx.closePath();
      if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
      ctx.stroke(); ctx.restore();
    });
  }
  const graph = (ctx, P, f, a, b, color, o) => path(ctx, P, x => [x, f(x)], a, b, color, o);
  // Shade between the graph of f and the x-axis on [a, b]: colour pos above, neg below.
  function shade(ctx, P, f, a, b, pos, neg, alpha) {
    const n = 200;
    clipP(ctx, P, () => {
      for (const [col, sgn] of [[pos, 1], [neg, -1]]) {
        ctx.save(); ctx.globalAlpha *= alpha; ctx.fillStyle = col; ctx.beginPath(); ctx.moveTo(P.X(a), P.Y(0));
        for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n, y = f(x); ctx.lineTo(P.X(x), P.Y(sgn * y > 0 ? y : 0)); }
        ctx.lineTo(P.X(b), P.Y(0)); ctx.closePath(); ctx.fill(); ctx.restore();
      }
    });
  }
  // The line a x + b y = c across plane P.
  function lineN(ctx, P, a, b, c, color, o = {}) {
    const n = Math.hypot(a, b), x0 = a * c / (n * n), y0 = b * c / (n * n), dx = -b / n, dy = a / n, R = 50;
    clipP(ctx, P, () => seg(ctx, P.X(x0 - R * dx), P.Y(y0 - R * dy), P.X(x0 + R * dx), P.Y(y0 + R * dy), color, o));
  }
  // A right-angle mark at (x, y) between directions a and b (stage units).
  function ra(ctx, x, y, ax, ay, bx, by, color, s = 10) {
    const l1 = Math.hypot(ax, ay) || 1, l2 = Math.hypot(bx, by) || 1;
    const ux = ax / l1 * s, uy = ay / l1 * s, vx = bx / l2 * s, vy = by / l2 * s;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    ctx.moveTo(x + ux, y + uy); ctx.lineTo(x + ux + vx, y + uy + vy); ctx.lineTo(x + vx, y + vy); ctx.stroke();
    ctx.restore();
  }
  function rect(ctx, x, y, w, h, col, a, o = {}) {
    ctx.save();
    if (a > 0) { ctx.globalAlpha *= a; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.globalAlpha /= a; }
    if (o.stroke) { ctx.strokeStyle = o.stroke; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.strokeRect(x, y, w, h); }
    ctx.restore();
  }
  // Arrow from data point a to data point b in plane P.
  const pv = (ctx, P, a, b, col, o) => vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), col, o);
  const T_ = (ctx, s, x, y, col, o = {}) => tx(ctx, s, x, y, Object.assign({ size: 14, color: col }, o));

  // ---------------------------------------------------------------- Scene 1: 9A.1-9A.3
  (function () {
    if (!document.getElementById('s-9a1-9a3-1d-dual-sum-and-linear-zero')) return;
    const s = new Scene('#s-9a1-9a3-1d-dual-sum-and-linear-zero');
    F.title(s, 'Exercises 9A.1-9A.3: forms on F, sums of functional products, bilinear plus linear');
    // 9A.1 example: c = beta(1, 1) = 2, x = 2, y = 1.5, beta(x, y) = 2 * 2 * 1.5 = 6 (level curve xy = 3).
    const PA = plane({ x: 38, y: 82, w: 266, h: 196, xr: [-0.3, 2.75], yr: [-0.3, 1.95], ticks: { x: [1, 2], y: [1] } });
    // 9A.2 example on R^2: beta(x, y) = x_1 y_1 + x_1 y_2 + 2 x_2 y_2, basis e_1 = (1, 0), e_2 = (1, 1).
    // u = (2.5, 1) = 1.5 e_1 + e_2, v = (0.5, 1.5); tau_1(v) = 2, tau_2(v) = 5, beta(u, v) = 1.5 * 2 + 1 * 5 = 8.
    const PB = plane({ x: 344, y: 82, w: 272, h: 186, xr: [-0.35, 3.0], yr: [-0.35, 1.95] });
    // 9A.3: V x V drawn as a plane, first factor across, second factor up; (u, v) = (2, 1.5).
    const PC = plane({ x: 654, y: 82, w: 268, h: 196, xr: [-0.4, 2.8], yr: [-0.4, 2.0], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- 9A.1
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 296, 422, { title: '9A.1  every form on F is cxy', color: K.v });
        PA.draw(ctx);
        const W = lerp(1, 2, p.sx), H = lerp(1, 1.5, p.sy);
        const X0 = PA.X(0), Y0 = PA.Y(0);
        rect(ctx, X0, PA.Y(H), PA.X(W) - X0, Y0 - PA.Y(H), K.v, 0.2, { stroke: K.v, width: 2 });
        rect(ctx, X0, PA.Y(1), PA.X(1) - X0, Y0 - PA.Y(1), K.s, 0.18, { stroke: K.s, width: 2, dash: [5, 3] });
        T_(ctx, 'c = 2', PA.X(0.5), PA.Y(0.5), K.s, { size: 14.5, bold: true });
        graph(ctx, PA, x => 3 / x, 1.5, 2.75, C.GREY_B, { dash: [5, 4], width: 1.6 });
        T_(ctx, 'β = 6', PA.X(2.62), PA.Y(1.36), C.GREY_B, { size: 13.5 });
        T_(ctx, `${W.toFixed(2).replace(/\.?0+$/, '')} × ${H.toFixed(2).replace(/\.?0+$/, '')} box:  β = ${(2 * W * H).toFixed(2).replace(/\.?0+$/, '')}`,
          PA.X(W / 2) + 18, PA.Y(H) - 12, K.v, { size: 13.5, align: 'center' });
        T_(ctx, 'x', PA.X(2), PA.Y(0) + 26, K.v, { size: 14 });
        T_(ctx, 'y', PA.X(0) - 22, PA.Y(1.5), K.v, { size: 14 });
        T_(ctx, 'c = β(1, 1) = 2   (example)', 170, 312, K.s, { size: 14 });
        T_(ctx, 'β(x, y) = β(x · 1, y) = x β(1, y)', 170, 340, C.GREY_A, { size: 14 });
        fade(ctx, 0.35 + 0.65 * p.sy, () => {
          T_(ctx, '= x β(1, y · 1) = xy β(1, 1) = cxy', 170, 364, C.GREY_A, { size: 14 });
        });
        T_(ctx, 'slot 1 stretches the width by x,', 170, 398, C.GREY_B, { size: 13.5, font: 'sans' });
        T_(ctx, 'slot 2 stretches the height by y', 170, 418, C.GREY_B, { size: 13.5, font: 'sans' });
        T_(ctx, 'β(2, 1.5) = 2 · 2 · 1.5 = 6', 170, 450, K.hi, { size: 15, bold: true });
      });
      // ---- 9A.2
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 332, 50, 296, 422, { title: '9A.2  β(u, v) = Σ φ_{k}(u) τ_{k}(v)', color: K.phi });
        PB.draw(ctx);
        const O = [0, 0], e1 = [1, 0], e2 = [1, 1], u = [2.5, 1], v = [0.5, 1.5];
        fade(ctx, p.dec, () => {
          pv(ctx, PB, O, [1.5, 0], K.phi, { width: 2.4, dash: [6, 4], head: 9 });
          pv(ctx, PB, [1.5, 0], u, K.phi, { width: 2.4, dash: [6, 4], head: 9 });
          T_(ctx, '1.5 e_{1}', PB.X(1.25), PB.Y(0) + 17, K.phi, { size: 13.5 });
          T_(ctx, '1 · e_{2}', PB.X(2.0) + 26, PB.Y(0.42), K.phi, { size: 13.5 });
        });
        pv(ctx, PB, O, e1, K.v, { width: 2.2, head: 9 });
        pv(ctx, PB, O, e2, K.v, { width: 2.2, head: 9 });
        T_(ctx, 'e_{1}', PB.X(0.72), PB.Y(0) + 16, K.v, { size: 14 });
        T_(ctx, 'e_{2}', PB.X(0.86) - 6, PB.Y(1) - 12, K.v, { size: 14 });
        pv(ctx, PB, O, u, K.v, { width: 3 });
        T_(ctx, 'u', PB.X(2.5) + 10, PB.Y(1) - 8, K.v, { size: 16 });
        pv(ctx, PB, O, v, C.BLUE_D, { width: 2.6 });
        T_(ctx, 'v', PB.X(0.5) - 12, PB.Y(1.5) - 6, C.BLUE_D, { size: 16 });
        T_(ctx, 'β(x, y) = x_{1}y_{1} + x_{1}y_{2} + 2x_{2}y_{2}', 480, 292, C.GREY_A, { size: 13.5 });
        T_(ctx, 'u = (2.5, 1),   v = (0.5, 1.5)', 480, 314, C.GREY_A, { size: 13.5 });
        const sx = 470;
        T_(ctx, 'φ_{k}(u)', sx - 14, 352, K.phi, { size: 14, align: 'right' });
        slots(ctx, sx, 337, ['1.5', '1'], { cw: 48, ch: 28, color: K.phi, size: 14.5 });
        fade(ctx, p.dec, () => {
          T_(ctx, 'τ_{k}(v)', sx - 14, 390, K.phi, { size: 14, align: 'right' });
          slots(ctx, sx, 375, ['2', '5'], { cw: 48, ch: 28, color: K.phi, size: 14.5 });
          T_(ctx, 'β(e_{k}, v)', sx + 112, 390, C.GREY_B, { size: 13, align: 'left' });
        });
        fade(ctx, p.sum, () => {
          T_(ctx, 'products', sx - 14, 428, K.s, { size: 14, align: 'right' });
          slots(ctx, sx, 413, ['3', '5'], { cw: 48, ch: 28, color: K.s, size: 14.5 });
          T_(ctx, 'β(u, v) = 3 + 5 = 8', 480, 458, K.hi, { size: 15, bold: true });
        });
      });
      // ---- 9A.3
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 638, 50, 300, 422, { title: '9A.3  bilinear and linear on V × V', color: K.bad });
        clipP(ctx, PC, () => rect(ctx, PC.x, PC.y, PC.w, PC.h, K.bad, 0.16 * p.z));
        PC.draw(ctx);
        const O = [PC.X(0), PC.Y(0)], U = [PC.X(2), PC.Y(0)], Vv = [PC.X(0), PC.Y(1.5)], UV = [PC.X(2), PC.Y(1.5)];
        if (p.ax > 0.01) {
          seg(ctx, PC.X(0), PC.Y(0), PC.X(2.8), PC.Y(0), K.bad, { width: 1.4 + 2.6 * p.ax });
          seg(ctx, PC.X(0), PC.Y(0), PC.X(0), PC.Y(2.0), K.bad, { width: 1.4 + 2.6 * p.ax });
        }
        T_(ctx, 'V × {0}', PC.x + PC.w - 4, O[1] + 18, C.GREY_B, { size: 13.5, align: 'right' });
        T_(ctx, '{0} × V', O[0] + 8, PC.y + 8, C.GREY_B, { size: 13.5, align: 'left' });
        fade(ctx, p.ax, () => {
          T_(ctx, 'β = 0', PC.X(1.0), PC.Y(0) + 18, K.bad, { size: 14, bold: true });
          T_(ctx, 'β = 0', PC.X(0) + 30, PC.Y(0.75), K.bad, { size: 14, bold: true });
        });
        seg(ctx, ...U, ...UV, C.GREY_C, { width: 1.2, dash: [4, 4] });
        seg(ctx, ...Vv, ...UV, C.GREY_C, { width: 1.2, dash: [4, 4] });
        dot(ctx, ...U, K.v, 5.5); dot(ctx, ...Vv, K.v, 5.5); dot(ctx, ...UV, K.v, 6);
        T_(ctx, '(u, 0)', U[0], U[1] + 30, K.v, { size: 14 });
        T_(ctx, '(0, v)', Vv[0] - 8, Vv[1] - 14, K.v, { size: 14, align: 'right' });
        T_(ctx, '(u, v)', UV[0] + 8, UV[1] - 14, K.v, { size: 14, align: 'left' });
        vec(ctx, ...O, ...U, K.v, { width: 2.6, u: p.par });
        vec(ctx, ...U, ...UV, K.v, { width: 2.6, u: clampU(p.par * 2 - 1) });
        vec(ctx, ...O, ...UV, K.hi, { width: 2.4, u: clampU(p.par * 2 - 1), dash: [6, 4] });
        T_(ctx, 'two slots, each linear (Def 9.1)', 788, 308, C.GREY_A, { size: 13.5, font: 'sans' });
        fade(ctx, 0.35 + 0.65 * p.ax, () => {
          T_(ctx, 'β(u, 0) = β(u, 0 · 0) = 0 · β(u, 0) = 0', 788, 336, K.bad, { size: 13.5 });
          T_(ctx, 'β(0, v) = 0 likewise', 788, 358, K.bad, { size: 13.5 });
        });
        fade(ctx, 0.35 + 0.65 * p.par, () => {
          T_(ctx, 'linear on V × V:  (u, v) = (u, 0) + (0, v)', 788, 392, C.GREY_A, { size: 13.5 });
          T_(ctx, 'β(u, v) = β(u, 0) + β(0, v) = 0 + 0', 788, 416, C.GREY_A, { size: 13.5 });
        });
        fade(ctx, p.z, () => T_(ctx, 'β = 0 on all of V × V', 788, 450, K.bad, { size: 15, bold: true }));
      });
    }, { a: 1, b: 0, c: 0, sx: 0, sy: 0, dec: 0, sum: 0, ax: 0, par: 0, z: 0 });
    const n = F.note(s, 'β(x, y) = β(x · 1, y) = x β(1, y) = x β(1, y · 1) = x y β(1, 1) = c × y.');
    s.step('9A.1 Set c = β(1, 1) in F; for any x, y ∈ F, homogeneity in slot 1 then slot 2 gives:', t => {
      t.to(L, { sx: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { sy: 1 }, { dur: 1 });
      F.say(t, n, 'β(x, y) = β(x · 1, y) = x β(1, y) = x β(1, y · 1) = x y β(1, 1) = c × y.');
    });
    s.step("9A.2 Let e<sub>1</sub>, …, e<sub>n</sub> be a basis of V with dual basis φ<sub>1</sub>, …, φ<sub>n</sub> ∈ V′ (so u = Σ<sub>k=1</sub><sup>n</sup> φ<sub>k</sub>(u) e<sub>k</sub>).", t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.7 });
      t.then(0.1);
      t.to(L, { dec: 1 }, { dur: 1.1 });
      F.say(t, n, 'For each k = 1, …, n, define τ_{k} : V → F by τ_{k}(v) = β(e_{k}, v) (which lies in V′ by slot-2 linearity).');
    });
    s.step('9A.2 Expand β(u, v) using slot-1 linearity of β:', t => {
      t.to(L, { sum: 1 }, { dur: 1 });
      F.say(t, n, 'β(u, v) = β(Σ_{k=1}^{n} φ_{k}(u) e_{k}, v) = Σ_{k=1}^{n} φ_{k}(u) β(e_{k}, v) = Σ_{k=1}^{n} φ_{k}(u) τ_{k}(v).');
    });
    s.step('9A.3 Suppose β : V × V → F is both a bilinear form on V and a linear functional on V × V.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.7 });
      t.then(0.1);
      t.to(L, { ax: 1 }, { dur: 1 });
      F.say(t, n, 'First, bilinearity implies β(u, 0) = β(u, 0 · 0) = 0 · β(u, 0) = 0, and likewise β(0, v) = 0.');
    });
    s.step('9A.3 Second, in V × V we have (u, v) = (u, 0) + (0, v), so additivity of β on V × V applies.', t => {
      t.to(L, { par: 1 }, { dur: 1.4 });
      t.then(0.1);
      t.to(L, { z: 1 }, { dur: 0.8 });
      F.say(t, n, 'β(u, v) = β((u, 0) + (0, v)) = β(u, 0) + β(0, v) = 0 + 0 = 0, so β = 0.');
    });
    s.done();
  })();
  function clampU(u) { return Math.max(0, Math.min(1, u)); }

  // ---------------------------------------------------------------- Scene 2: 9A.4-9A.5
  (function () {
    if (!document.getElementById('s-9a4-9a5-real-riesz-and-inner-product-test')) return;
    const s = new Scene('#s-9a4-9a5-real-riesz-and-inner-product-test');
    F.title(s, 'Exercises 9A.4-9A.5: the Riesz operator T of a form, and when β is an inner product');
    // 9A.4 example on R^2: beta(u, v) = u^t B v with B = [[2, 1], [0, 1]], so Tv = Bv.
    // v = (1, 1): Tv = (3, 1); level lines beta(u, v) = 3u_1 + u_2 = c.  w = (-1, 0.5): Tw = (-1.5, 0.5);
    // v + 2w = (-1, 2): T(v + 2w) = (0, 2) = Tv + 2Tw.
    const PA = plane({ x: 38, y: 76, w: 416, h: 240, xr: [-3.4, 3.6], yr: [-0.9, 2.7] });
    // 9A.5: T_1 = [[2, 1], [1, 2]] (eigenvalues 3, 1), T_2 = [[1, 2], [2, 1]] (eigenvalues 3, -1);
    // <T_2 x, x> = -2 at x = (1, -1).
    const PB = plane({ x: 500, y: 90, w: 424, h: 200, xr: [-2.1, 2.1], yr: [-1.45, 1.45] });
    const r2 = Math.SQRT2, r3 = Math.sqrt(3);
    const a1 = [1 / r2, 1 / r2], a2 = [1 / r2, -1 / r2];
    const L = F.layer(s, (ctx, p) => {
      // ---- 9A.4
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 448, 422, { title: '9A.4  β(u, v) = <u, Tv> on R^{2}', color: K.v });
        PA.draw(ctx);
        const lv = 1 - 0.75 * p.lin;
        fade(ctx, lv, () => {
          for (const c of [-6, -3, 0, 3, 6, 9]) lineN(ctx, PA, 3, 1, c, K.phi, { width: c === 0 ? 2.2 : 1.4, dash: c === 0 ? [] : [6, 4] });
          [-6, -3, 0, 3, 6, 9].forEach(c => {
            const y = 2.42, x = (c - y) / 3;
            T_(ctx, String(c), PA.X(x) + 7, PA.Y(y), K.phi, { size: 13, align: 'left' });
          });
          ra(ctx, PA.X(0), PA.Y(0), 3, -1, -1, -3, K.phi, 9);
        });
        const O = [0, 0], v = [1, 1], Tv = [3, 1], w = [-1, 0.5], Tw = [-1.5, 0.5], m = [-1, 2], Tm = [0, 2];
        pv(ctx, PA, O, v, K.v, { width: 3 });
        T_(ctx, 'v', PA.X(1) - 4, PA.Y(1) - 14, K.v, { size: 16 });
        pv(ctx, PA, O, Tv, K.w, { width: 3.2 });
        T_(ctx, 'Tv', PA.X(3) + 2, PA.Y(1) - 14, K.w, { size: 16 });
        fade(ctx, p.lin, () => {
          seg(ctx, PA.X(3), PA.Y(1), PA.X(0), PA.Y(2), K.w, { width: 1.2, dash: [4, 4] });
          seg(ctx, PA.X(-3), PA.Y(1), PA.X(0), PA.Y(2), K.w, { width: 1.2, dash: [4, 4] });
          pv(ctx, PA, O, [-3, 1], K.w, { width: 1.8, dash: [5, 4] });
          pv(ctx, PA, O, w, K.v, { width: 2.6 });
          T_(ctx, 'w', PA.X(-1) - 10, PA.Y(0.5) + 12, K.v, { size: 16 });
          pv(ctx, PA, O, Tw, K.w, { width: 2.8 });
          T_(ctx, 'Tw', PA.X(-1.5) - 8, PA.Y(0.5) - 14, K.w, { size: 15 });
          T_(ctx, '2Tw', PA.X(-3) + 2, PA.Y(1) - 14, K.w, { size: 14 });
          pv(ctx, PA, O, m, K.v, { width: 2.4, dash: [6, 4] });
          T_(ctx, 'v + 2w', PA.X(-1) - 8, PA.Y(2) - 4, K.v, { size: 14, align: 'right' });
          pv(ctx, PA, O, Tm, K.hi, { width: 3 });
          T_(ctx, 'T(v + 2w)', PA.X(0) + 8, PA.Y(2) - 12, K.hi, { size: 14, align: 'left' });
        });
        T_(ctx, 'M(β) = B = [[2, 1], [0, 1]],   so Tv = Bv', 246, 338, K.T, { size: 14 });
        fade(ctx, 1 - p.lin, () => {
          T_(ctx, 'v = (1, 1):  β(u, v) = 3u_{1} + u_{2} = <u, (3, 1)>', 246, 366, K.phi, { size: 14 });
          T_(ctx, 'maroon lines: β(u, v) = c, all perpendicular to Tv', 246, 392, C.GREY_A, { size: 13.5, font: 'sans' });
          T_(ctx, 'Riesz (6.58): one and only one Tv = (3, 1)', 246, 424, K.w, { size: 14.5, bold: true });
        });
        fade(ctx, p.lin, () => {
          T_(ctx, 'w = (-1, 0.5):  Tw = (-1.5, 0.5)', 246, 366, K.w, { size: 14 });
          T_(ctx, 'T(v + 2w) = T(-1, 2) = (0, 2)', 246, 392, K.hi, { size: 14 });
          T_(ctx, '= (3, 1) + 2(-1.5, 0.5) = Tv + 2Tw', 246, 418, K.hi, { size: 14 });
          T_(ctx, 'so T is linear:  T ∈ L(V)', 246, 450, K.s, { size: 14.5, bold: true });
        });
      });
      // ---- 9A.5
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 484, 50, 454, 422, { title: '9A.5  β is an inner product  ⇔  T > 0 invertible', color: K.s });
        PB.draw(ctx);
        const E = t => [a1[0] * Math.cos(t) / r3 + a2[0] * Math.sin(t), a1[1] * Math.cos(t) / r3 + a2[1] * Math.sin(t)];
        fade(ctx, 0.3 + 0.7 * p.pos, () => {
          path(ctx, PB, E, 0, 2 * Math.PI, K.s, { width: 2.6, close: true, fill: K.s, fa: 0.1 });
          T_(ctx, '<T_{1}x, x> = 1', PB.X(0.55), PB.Y(0.95), K.s, { size: 13.5, align: 'left' });
        });
        fade(ctx, p.pos, () => {
          for (const sg of [1, -1]) {
            const H = t => [sg * a1[0] * Math.cosh(t) / r3 + a2[0] * Math.sinh(t), sg * a1[1] * Math.cosh(t) / r3 + a2[1] * Math.sinh(t)];
            path(ctx, PB, H, -2.2, 2.2, K.bad, { width: 2.2, dash: [7, 4] });
          }
          T_(ctx, '<T_{2}x, x> = 1', PB.X(1.08), PB.Y(0.3), K.bad, { size: 13.5, align: 'left' });
          pv(ctx, PB, [0, 0], [1, -1], K.bad, { width: 2.8 });
          T_(ctx, 'x', PB.X(1) + 10, PB.Y(-1) + 2, K.bad, { size: 15, align: 'left' });
        });
        fade(ctx, p.eig, () => {
          pv(ctx, PB, [0, 0], [a1[0] / r3, a1[1] / r3], K.e, { width: 2.4, head: 8 });
          T_(ctx, '1/√3', PB.X(0.2) - 8, PB.Y(0.2) - 6, K.e, { size: 13, align: 'right' });
          T_(ctx, 'unit sphere of β', PB.X(-0.75), PB.Y(-0.98), K.s, { size: 13.5 });
        });
        // matrices and criteria
        fade(ctx, 0.4 + 0.6 * p.sym, () => {
          T_(ctx, 'β(v, u) = <v, Tu> = <Tu, v> = <u, T^{*}v>', 711, 310, C.GREY_A, { size: 14 });
          T_(ctx, 'symmetric  ⇔  T = T^{*}', 711, 333, K.s, { size: 14.5, bold: true });
          T_(ctx, 'B of 9A.4:  β(e_{1}, e_{2}) = 1 ≠ 0 = β(e_{2}, e_{1})', 711, 357, K.bad, { size: 13.5 });
        });
        fade(ctx, 0.4 + 0.6 * p.pos, () => {
          T_(ctx, 'T_{1} =', 540, 398, K.s, { size: 15, align: 'right' });
          matrix(ctx, 548, 378, [['2', '1'], ['1', '2']], { cw: 30, ch: 20, size: 14.5, color: () => K.s });
          T_(ctx, 'T_{2} =', 540, 446, K.bad, { size: 15, align: 'right' });
          matrix(ctx, 548, 426, [['1', '2'], ['2', '1']], { cw: 30, ch: 20, size: 14.5, color: () => K.bad });
          T_(ctx, '<T_{1}x, x> > 0 for every x ≠ 0', 624, 388, K.s, { size: 13.5, align: 'left' });
          T_(ctx, '<T_{2}x, x> = -2 at x = (1, -1)', 624, 436, K.bad, { size: 13.5, align: 'left' });
        });
        fade(ctx, p.eig, () => {
          T_(ctx, 'eigenvalues 3, 1 > 0:  invertible, positive', 624, 410, K.s, { size: 13.5, align: 'left' });
          T_(ctx, 'eigenvalues 3, -1:  not positive', 624, 458, K.bad, { size: 13.5, align: 'left' });
        });
      });
    }, { a: 1, b: 0, lin: 0, sym: 0, pos: 0, eig: 0 });
    const n = F.note(s, 'By the Riesz Representation Theorem (6.58), there exists a unique vector Tv in V with β(u, v) = ⟨u, Tv⟩ for all u.');
    s.step('9A.4 Let V be a real IPS and β ∈ V<sup>(2)</sup>; for each fixed v ∈ V, φ<sub>v</sub>(u) := β(u, v) defines a linear functional φ<sub>v</sub> ∈ V′.', t => {
      F.say(t, n, 'By the Riesz Representation Theorem (6.58), there exists a unique vector Tv in V with β(u, v) = ⟨u, Tv⟩ for all u.');
    });
    s.step('9A.4 Check T : V → V is linear: for all u, v, w ∈ V and a, b ∈ R, ⟨u, T(av + bw)⟩ = β(u, av + bw) = a⟨u, Tv⟩ + b⟨u, Tw⟩.', t => {
      t.to(L, { lin: 1 }, { dur: 1.3 });
      F.say(t, n, 'Testing u = T(av + bw) − (a Tv + b Tw) gives ‖u‖^{2} = 0 ⇒ T ∈ L(V); uniqueness of T follows from Riesz.');
    });
    s.step("9A.5 Since β is already bilinear on real V, Definition 6.3 reduces 'β is an inner product' to symmetry plus positivity and definiteness.", t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.7 });
      t.then(0.1);
      t.to(L, { sym: 1 }, { dur: 0.9 });
      F.say(t, n, '(1) Symmetry: β(u, v) = β(v, u) ⇔ ⟨u, Tv⟩ = ⟨v, Tu⟩ = ⟨Tu, v⟩ = ⟨u, T^{∗} v⟩ for all u, v ⇔ T = T^{∗}.');
    });
    s.step('9A.5 (2) Positivity & definiteness: β(v, v) ≥ 0 and (β(v, v) = 0 ⇔ v = 0) ⇔ ⟨Tv, v⟩ &gt; 0 for all v ≠ 0.', t => {
      t.to(L, { pos: 1 }, { dur: 1.3 });
      F.say(t, n, 'Combine (1) T = T^{∗} and (2) ⟨Tv, v⟩ > 0 for all v ≠ 0:');
    });
    s.step('9A.5 By Proposition 7.61, a self-adjoint operator T satisfies ⟨Tv, v⟩ &gt; 0 for all v ≠ 0 if and only if T is invertible and positive.', t => {
      t.to(L, { eig: 1 }, { dur: 1 });
      F.say(t, n, 'Hence β is an inner product on V ⇔ T is an invertible positive operator on V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 9A.6-9A.7
  (function () {
    if (!document.getElementById('s-9a6-9a7-null-cone-and-complex-913-failure')) return;
    const s = new Scene('#s-9a6-9a7-null-cone-and-complex-913-failure');
    F.title(s, 'Exercises 9A.6-9A.7: the cone ρ(v, v) = 0 is not a subspace, and 9.13 needs F = R');
    // 9A.6: rho(v, v) = x_1^2 - x_2^2; Z = lines x_2 = +-x_1; u = (1, 1), w = (1, -1), u + w = (2, 0) with rho = 4.
    const P = plane({ x: 40, y: 92, w: 410, h: 250, xr: [-2.7, 2.7], yr: [-2.2, 2.2] });
    // 9A.7: B = [[1, i], [i, -1]]: B^t = B, B^* = [[1, -i], [-i, -1]], B^2 = 0.
    // C = (1/√2)[[1, i], [i, 1]] is unitary, C^t = C, C^{-1} = C^* = (1/√2)[[1, -i], [-i, 1]];
    // C^t B C = [[0, 0], [0, -2]] but C^{-1} B C = [[0, 2i], [0, 0]].
    const PZ = plane({ x: 858, y: 164, w: 68, h: 68, xr: [-1.4, 1.4], yr: [-1.4, 1.4], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- 9A.6
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 446, 422, { title: '9A.6  ρ(x, y) = x_{1}y_{1} - x_{2}y_{2} on R^{2}', color: K.U });
        P.draw(ctx);
        // level curves rho(v, v) = c
        for (const c of [1, 4, -1, -4]) {
          const r = Math.sqrt(Math.abs(c)), hot = c === 4 && p.sum > 0.5;
          const col = hot ? K.bad : C.GREY_C, wdt = hot ? 2.6 : 1.3;
          for (const sg of [1, -1]) {
            const f = c > 0 ? t => [sg * r * Math.cosh(t), r * Math.sinh(t)] : t => [r * Math.sinh(t), sg * r * Math.cosh(t)];
            path(ctx, P, f, -2.2, 2.2, col, { width: wdt });
          }
        }
        T_(ctx, 'ρ = 4', P.X(2.7) + 5, P.Y(1.55), p.sum > 0.5 ? K.bad : C.GREY_B, { size: 13.5, align: 'left' });
        T_(ctx, '1', P.X(-1) - 8, P.Y(0) + 13, C.GREY_B, { size: 13 });
        T_(ctx, '4', P.X(-2) - 8, P.Y(0) + 13, C.GREY_B, { size: 13 });
        T_(ctx, '-1', P.X(0) + 14, P.Y(1) - 10, C.GREY_B, { size: 13 });
        T_(ctx, '-4', P.X(0) + 14, P.Y(2) - 10, C.GREY_B, { size: 13 });
        // the cone Z
        lineN(ctx, P, 1, -1, 0, K.U, { width: 3 });
        lineN(ctx, P, 1, 1, 0, K.U, { width: 3 });
        T_(ctx, 'Z', P.X(-2.0) - 14, P.Y(-1.75), K.U, { size: 17, bold: true });
        T_(ctx, 'x_{2} = x_{1}', P.X(-1.55) - 6, P.Y(-1.1), K.U, { size: 13.5, align: 'right' });
        T_(ctx, 'x_{2} = -x_{1}', P.X(-1.55) - 6, P.Y(1.1), K.U, { size: 13.5, align: 'right' });
        fade(ctx, p.uw, () => {
          const O = [0, 0], u = [1, 1], w = [1, -1];
          pv(ctx, P, O, u, K.v, { width: 3.2 });
          pv(ctx, P, O, w, K.v, { width: 3.2 });
          T_(ctx, 'u', P.X(1) - 6, P.Y(1) - 14, K.v, { size: 16 });
          T_(ctx, 'w', P.X(1) - 6, P.Y(-1) + 16, K.v, { size: 16 });
        });
        fade(ctx, p.sum, () => {
          seg(ctx, P.X(1), P.Y(1), P.X(2), P.Y(0), K.v, { width: 1.4, dash: [5, 4] });
          seg(ctx, P.X(1), P.Y(-1), P.X(2), P.Y(0), K.v, { width: 1.4, dash: [5, 4] });
          pv(ctx, P, [0, 0], [2, 0], K.bad, { width: 3.4 });
          dot(ctx, P.X(2), P.Y(0), K.bad, 6);
          T_(ctx, 'u + w', P.X(2) + 10, P.Y(0) + 17, K.bad, { size: 14, align: 'left' });
        });
        T_(ctx, 'ρ(v, v) = x_{1}^{2} - x_{2}^{2}:  grey curves ρ(v, v) = ±1, ±4', 245, 358, C.GREY_A, { size: 13.5 });
        T_(ctx, 'Z = {ρ(v, v) = 0} = two lines through 0', 245, 382, K.U, { size: 14 });
        fade(ctx, 0.35 + 0.65 * p.sum, () => {
          T_(ctx, 'u = (1, 1), w = (1, -1) ∈ Z:  1 - 1 = 0,  1 - (-1)^{2} = 0', 245, 410, K.v, { size: 13.5 });
          T_(ctx, 'ρ(u + w, u + w) = 2^{2} - 0^{2} = 4 ≠ 0', 245, 436, K.bad, { size: 14.5, bold: true });
          T_(ctx, 'Z is not closed under addition', 245, 458, K.bad, { size: 13.5, font: 'sans' });
        });
      });
      // ---- 9A.7
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 482, 50, 456, 422, { title: '9A.7  where the proof of 9.13 breaks over C', color: K.T });
        // Break 1, in words
        fade(ctx, 0.35 + 0.65 * p.b1, () => {
          T_(ctx, 'f_{1}, .., f_{n} orthonormal,  B = M(ρ, (f_{1}, .., f_{n})),  B^{t} = B', 710, 98, C.GREY_A, { size: 13.5 });
          T_(ctx, 'over R:  B^{*} = B^{t} = B  ⇒  T = T^{*}  ⇒  spectral theorem', 710, 120, K.s, { size: 13.5 });
          T_(ctx, 'over C:  B^{*} = conj(B)^{t},  equal to B only for real B', 710, 142, K.bad, { size: 13.5 });
        });
        seg(ctx, 500, 158, 920, 158, C.GREY_D, { width: 1 });
        // Break 1 witness
        fade(ctx, 0.3 + 0.7 * p.b2, () => {
          T_(ctx, 'B =', 520, 196, K.T, { size: 15, align: 'right' });
          matrix(ctx, 526, 172, [['1', 'i'], ['i', '-1']], { cw: 36, ch: 24, size: 15, color: (r, c) => (r !== c ? K.v : C.WHITE) });
          T_(ctx, '= B^{t}', 604, 196, K.s, { size: 14.5, align: 'left' });
          T_(ctx, 'B^{*} =', 700, 196, K.T, { size: 15, align: 'right' });
          matrix(ctx, 706, 172, [['1', '-i'], ['-i', '-1']], { cw: 40, ch: 24, size: 15, color: (r, c) => (r !== c ? K.bad : C.WHITE) });
          T_(ctx, '≠ B', 792, 196, K.bad, { size: 14.5, align: 'left' });
          T_(ctx, 'B^{2} = [[1 + i^{2}, i - i], [i - i, i^{2} + 1]] = 0', 672, 244, K.hi, { size: 14 });
          T_(ctx, 'B ≠ 0 nilpotent: T not normal, not diagonalizable', 672, 266, K.bad, { size: 13.5 });
          // conjugation in the complex plane
          PZ.draw(ctx);
          dot(ctx, PZ.X(0), PZ.Y(1), K.v, 5); dot(ctx, PZ.X(0), PZ.Y(-1), K.bad, 5);
          T_(ctx, 'i', PZ.X(0) - 8, PZ.Y(1), K.v, { size: 14, align: 'right' });
          T_(ctx, '-i', PZ.X(0) - 8, PZ.Y(-1), K.bad, { size: 14, align: 'right' });
          F.bow(ctx, PZ.X(0) + 7, PZ.Y(1) + 2, PZ.X(0) + 7, PZ.Y(-1) - 2, K.bad, { bend: -16, width: 1.6, head: 7 });
          T_(ctx, 'conj', PZ.X(0), PZ.Y(-1.4) + 14, K.bad, { size: 13 });
        });
        seg(ctx, 500, 284, 920, 284, C.GREY_D, { width: 1 });
        // Break 2
        fade(ctx, 0.3 + 0.7 * p.b3, () => {
          T_(ctx, 'C = (1/√2)', 584, 324, K.T, { size: 14.5, align: 'right' });
          matrix(ctx, 590, 300, [['1', 'i'], ['i', '1']], { cw: 30, ch: 24, size: 15 });
          T_(ctx, '= C^{t}', 658, 324, C.GREY_A, { size: 14.5, align: 'left' });
          T_(ctx, 'C^{-1} = C^{*} = (1/√2)', 820, 324, K.s, { size: 14.5, align: 'right' });
          matrix(ctx, 826, 300, [['1', '-i'], ['-i', '1']], { cw: 38, ch: 24, size: 15, color: (r, c) => (r !== c ? K.bad : C.WHITE) });
          T_(ctx, 'C^{t}BC =', 572, 390, C.GREY_A, { size: 14.5, align: 'right' });
          matrix(ctx, 580, 366, [['0', '0'], ['0', '-2']], { cw: 34, ch: 24, size: 15 });
          T_(ctx, '≠', 680, 390, K.bad, { size: 20, bold: true });
          T_(ctx, 'C^{-1}BC =', 790, 390, C.GREY_A, { size: 14.5, align: 'right' });
          matrix(ctx, 798, 366, [['0', '2i'], ['0', '0']], { cw: 36, ch: 24, size: 15, color: (r, c) => (r === 0 && c === 1 ? K.bad : C.WHITE) });
          T_(ctx, 'congruence C^{t}BC and similarity C^{-1}BC part ways', 710, 446, K.bad, { size: 13.5 });
        });
      });
    }, { a: 1, b: 0, uw: 1, sum: 0, b1: 0, b2: 0, b3: 0 });
    const n = F.note(s, 'Let Z = {v ∈ F^{2} : ρ(v, v) = 0} = {(x_{1}, x_{2}) : x_{1}^{2} − x_{2}^{2} = 0}, the two lines x_{2} = x_{1} and x_{2} = −x_{1}.');
    s.step('9A.6 Counterexample on V = F<sup>2</sup>: define symmetric bilinear form ρ((x<sub>1</sub>, x<sub>2</sub>), (y<sub>1</sub>, y<sub>2</sub>)) = x<sub>1</sub> y<sub>1</sub> − x<sub>2</sub> y<sub>2</sub>.', t => {
      F.say(t, n, 'Let Z = {v ∈ F^{2} : ρ(v, v) = 0} = {(x_{1}, x_{2}) : x_{1}^{2} − x_{2}^{2} = 0}, the two lines x_{2} = x_{1} and x_{2} = −x_{1}.');
    });
    s.step('9A.6 Both u = (1, 1) and w = (1, −1) lie in Z (1<sup>2</sup> − 1<sup>2</sup> = 0 and 1<sup>2</sup> − (−1)<sup>2</sup> = 0):', t => {
      t.to(L, { sum: 1 }, { dur: 1.3 });
      F.say(t, n, 'Yet u + w = (2, 0) has ρ(u + w, u + w) = 2^{2} − 0^{2} = 4 ≠ 0, so Z is not closed under addition.');
    });
    s.step('9A.7 Inspect the proof of Theorem 9.13 when F = R is dropped (so F = C):', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.7 });
      t.then(0.1);
      t.to(L, { b1: 1 }, { dur: 0.8 });
      F.say(t, n, 'Break 1: B = M(ρ, (f_{1}, …, f_{n})) is symmetric (B^{t} = B), yet over C, T is self-adjoint only when B^{∗} = B.');
    });
    s.step('9A.7 Concrete Break-1 witness: B = [[1, i], [i, −1]] on C<sup>2</sup> has B<sup>t</sup> = B, yet B<sup>2</sup> = 0 (nonzero nilpotent, so T is neither normal nor diagonalizable).', t => {
      t.to(L, { b1: 0.4, b2: 1 }, { dur: 1 });
      F.say(t, n, 'Even if T happened to be normal so Complex Spectral Theorem (7.31) applied, it diagonalizes C^{−1} B C, a similarity.');
    });
    s.step('9A.7 Break 2: the change-of-basis matrix C between complex ONBs is complex unitary, satisfying C<sup>−1</sup> = C<sup>∗</sup>, which differs from C<sup>t</sup> when C has non-real entries.', t => {
      t.to(L, { b2: 0.4, b3: 1 }, { dur: 1 });
      F.say(t, n, 'Thus the final equality M(ρ, (e_{k})) = C^{t} B C = C^{−1} B C in 9.13 fails over C.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 9A.8
  (function () {
    if (!document.getElementById('s-9a8-sym-and-alt-subspace-dimensions')) return;
    const s = new Scene('#s-9a8-sym-and-alt-subspace-dimensions');
    F.title(s, 'Exercise 9A.8: dim V^{(2)}_{sym} = n(n + 1)/2 and dim V^{(2)}_{alt} = n(n - 1)/2');
    // n = 4: 16 = 10 + 6.  Table: n = 1, 2, 3, 4 -> sym 1, 3, 6, 10 and alt 0, 1, 3, 6.
    const N = 4, cs = 52, gx = 140, gy = 102;
    const L = F.layer(s, (ctx, p) => {
      // ---- the matrix grid
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 448, 422, { title: 'M(β) ∈ F^{4,4}  (n = 4),  M(β)_{j,k} = β(e_{j}, e_{k})', color: K.T });
        for (let j = 0; j < N; j++) {
          tx(ctx, `e_{${j + 1}}`, gx - 18, gy + j * cs + cs / 2 + 1, { size: 13.5, color: K.v });
          tx(ctx, `e_{${j + 1}}`, gx + j * cs + cs / 2, gy - 12, { size: 13.5, color: K.v });
        }
        const k = p.k;
        for (let j = 0; j < N; j++) for (let c = 0; c < N; c++) {
          const x = gx + c * cs, y = gy + j * cs, cx = x + cs / 2, cy = y + cs / 2 + 1;
          const diag = j === c, up = c > j;
          const symCol = diag ? K.s : K.T, altCol = diag ? K.bad : K.U;
          const tint = p.cnt * (diag || up ? 1 : 0.35);
          rect(ctx, x, y, cs, cs, diag ? lerp01(K.s, K.bad, k) : (k > 0.5 ? K.U : K.T), 0.06 + 0.16 * tint, { stroke: C.GREY_D, width: 1.2 });
          const a = Math.min(j, c) + 1, b = Math.max(j, c) + 1;
          fade(ctx, 1 - k, () => tx(ctx, diag ? `d_{${a}}` : `s_{${a}${b}}`, cx, cy, { size: 14, color: symCol }));
          fade(ctx, k, () => tx(ctx, diag ? '0' : (up ? `a_{${a}${b}}` : `-a_{${a}${b}}`), cx, cy, { size: 14, color: altCol }));
        }
        // a highlighted basis element: E_{1,3} + E_{3,1} (or K_{1,3} = E_{1,3} - E_{3,1})
        fade(ctx, p.hl, () => {
          for (const [j, c] of [[0, 2], [2, 0]]) rect(ctx, gx + c * cs + 2, gy + j * cs + 2, cs - 4, cs - 4, K.hi, 0, { stroke: K.hi, width: 2.4 });
          F.bow(ctx, gx + 2.5 * cs, gy + 0.5 * cs + 14, gx + 0.5 * cs + 14, gy + 2.5 * cs, K.hi, { bend: -26, width: 1.6, head: 7 });
        });
        // row counts: free entries per row
        for (let j = 0; j < N; j++) {
          const cntS = N - j, cntA = N - j - 1;
          fade(ctx, p.cnt * (1 - k), () => tx(ctx, String(cntS), gx + N * cs + 22, gy + j * cs + cs / 2 + 1, { size: 15, color: K.s, bold: true }));
          fade(ctx, p.cnt * k, () => tx(ctx, String(cntA), gx + N * cs + 22, gy + j * cs + cs / 2 + 1, { size: 15, color: K.U, bold: true }));
        }
        fade(ctx, p.cnt, () => tx(ctx, 'free', gx + N * cs + 22, gy - 12, { size: 13, color: C.GREY_B, font: 'sans' }));
        const ty = gy + N * cs + 32;
        fade(ctx, 1 - k, () => {
          T_(ctx, 'β symmetric  ⇔  A^{t} = A  (9.12)', 246, ty, K.s, { size: 14 });
          fade(ctx, 0.35 + 0.65 * p.cnt, () => {
            T_(ctx, 'free entries j ≤ k:  4 + 3 + 2 + 1 = 10 = n(n + 1)/2', 246, ty + 28, K.s, { size: 14 });
            T_(ctx, 'basis:  E_{j,j}  and  E_{j,k} + E_{k,j}  (j < k)', 246, ty + 56, C.GREY_A, { size: 14 });
          });
          fade(ctx, p.hl, () => T_(ctx, 'yellow: the basis matrix E_{1,3} + E_{3,1}', 246, ty + 84, K.hi, { size: 13.5 }));
        });
        fade(ctx, k, () => {
          T_(ctx, 'β alternating  ⇔  A^{t} = -A  (9.14, 9.16)', 246, ty, K.U, { size: 14 });
          T_(ctx, 'diagonal forced to 0, free entries j < k:', 246, ty + 28, K.U, { size: 14 });
          T_(ctx, '3 + 2 + 1 = 6 = n(n - 1)/2', 246, ty + 52, K.U, { size: 14 });
          T_(ctx, 'basis:  K_{j,k} = E_{j,k} - E_{k,j}  (j < k)', 246, ty + 80, C.GREY_A, { size: 14 });
        });
      });
      // ---- dimensions
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 484, 50, 454, 422, { title: 'Φ(β) = M(β) is an isomorphism (9.5)', color: K.s });
        blob(ctx, 592, 146, 84, 42, K.v, { fillAlpha: 0.08 });
        blob(ctx, 834, 146, 84, 42, K.w, { fillAlpha: 0.08 });
        T_(ctx, 'V^{(2)}', 512, 98, K.v, { size: 14.5, align: 'left' });
        T_(ctx, 'F^{n,n}', 912, 98, K.w, { size: 14.5, align: 'right' });
        T_(ctx, 'V^{(2)}_{sym}', 592, 130, K.s, { size: 14 });
        T_(ctx, 'V^{(2)}_{alt}', 592, 164, K.U, { size: 14 });
        T_(ctx, 'S_{n}:  A^{t} = A', 834, 130, K.s, { size: 14 });
        T_(ctx, 'A^{t} = -A', 834, 164, K.U, { size: 14 });
        vec(ctx, 648, 130, 772, 130, K.T, { width: 2, head: 8 });
        vec(ctx, 648, 164, 790, 164, K.T, { width: 2, head: 8 });
        T_(ctx, 'Φ', 713, 116, K.T, { size: 15 });
        // method 1: n^2 cells split as 10 + 6
        fade(ctx, 0.3 + 0.7 * p.m1, () => {
          const bx = 512, by = 226, w = 22;
          for (let i = 0; i < 16; i++) {
            const col = i < 10 ? K.s : K.U;
            rect(ctx, bx + i * (w + 3), by, w, w, col, 0.45 * Math.min(1, p.m1 * 1.6 - i * 0.03 + 0.4), { stroke: col, width: 1.2 });
          }
          T_(ctx, 'dim V^{(2)} = n^{2} = 16', 711, 212, K.w, { size: 14 });
          T_(ctx, '10 sym', bx + 5 * (w + 3) - 2, by + w + 16, K.s, { size: 13.5 });
          T_(ctx, '6 alt', bx + 13 * (w + 3) - 2, by + w + 16, K.U, { size: 13.5 });
          T_(ctx, 'by 9.17:  dim alt = n^{2} - n(n + 1)/2 = n(n - 1)/2', 711, 294, C.GREY_A, { size: 13.5 });
        });
        // table
        fade(ctx, 0.35 + 0.65 * p.tab, () => {
          const tx0 = 562, ty0 = 330, cw = [56, 70, 86, 86];
          const head = ['n', 'n^{2}', 'sym', 'alt'], cols = [C.GREY_B, K.w, K.s, K.U];
          let x = tx0;
          head.forEach((h, i) => { T_(ctx, h, x + cw[i] / 2, ty0, cols[i], { size: 14, bold: true }); x += cw[i]; });
          seg(ctx, tx0, ty0 + 12, tx0 + 298, ty0 + 12, C.GREY_D, { width: 1 });
          [[1, 1, 1, 0], [2, 4, 3, 1], [3, 9, 6, 3], [4, 16, 10, 6]].forEach((r, i) => {
            const y = ty0 + 30 + 24 * i, hot = i < 2 && p.tab > 0.5;
            if (hot) rect(ctx, tx0 - 4, y - 11, 306, 22, K.hi, 0.12);
            let xx = tx0;
            r.forEach((v, c) => { T_(ctx, String(v), xx + cw[c] / 2, y, cols[c], { size: 14 }); xx += cw[c]; });
          });
        });
        fade(ctx, p.tab, () => {
          T_(ctx, 'n = 1: cxy only (9A.1);  n = 2: alt spanned by x_{1}y_{2} - x_{2}y_{1}', 711, 456, K.hi, { size: 13.5 });
        });
      });
    }, { a: 1, b: 0.6, k: 0, cnt: 0, hl: 0, m1: 0, tab: 0 });
    function lerp01(c1, c2, u) { return u < 0.5 ? c1 : c2; }
    const n = F.note(s, 'By Theorem 9.12(a⇔b), Φ maps V^{(2)}_{sym} isomorphically onto S_{n} = {A ∈ F^{n,n} : A^{t} = A}.');
    s.step('9A.8 Let n = dim V and fix a basis e<sub>1</sub>, …, e<sub>n</sub> of V; by Theorem 9.5, Φ(β) = M(β) is an isomorphism V<sup>(2)</sup> → F<sup>n,n</sup>.', t => {
      F.say(t, n, 'By Theorem 9.12(a⇔b), Φ maps V^{(2)}_{sym} isomorphically onto S_{n} = {A ∈ F^{n,n} : A^{t} = A}.');
    });
    s.step('9A.8 Count a basis of S<sub>n</sub>: for each 1 ≤ j ≤ n, let E<sub>j,j</sub> have 1 at (j, j); for each j &lt; k, take E<sub>j,k</sub> + E<sub>k,j</sub>.', t => {
      t.to(L, { cnt: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { hl: 1 }, { dur: 0.7 });
      F.say(t, n, 'These matrices are linearly independent and span S_{n}; their count is n + n(n − 1)/2 = n(n + 1)/2.');
    });
    s.step('9A.8 Method 1 for dim V<sup>(2)</sup><sub>alt</sub> via Theorem 9.17 (V<sup>(2)</sup> = V<sup>(2)</sup><sub>sym</sub> ⊕ V<sup>(2)</sup><sub>alt</sub>):', t => {
      t.to(L, { a: 0, b: 1, hl: 0 }, { dur: 0.6 });
      t.then(0.1);
      t.to(L, { m1: 1 }, { dur: 1.2 });
      F.say(t, n, 'dim V^{(2)}_{alt} = dim V^{(2)} − dim V^{(2)}_{sym} = n^{2} − n(n + 1)/2 = n(n − 1)/2.');
    });
    s.step('9A.8 Method 2 (Direct skew-symmetric basis): by 9.14 & 9.16, β ∈ V<sup>(2)</sup><sub>alt</sub> ⇔ M(β)<sup>t</sup> = −M(β).', t => {
      t.to(L, { a: 1, b: 0.6 }, { dur: 0.6 });
      t.then(0.1);
      t.to(L, { k: 1 }, { dur: 1.2 });
      t.then(0.1);
      t.to(L, { hl: 1 }, { dur: 0.6 });
      F.say(t, n, 'The n(n − 1)/2 matrices K_{j,k} = E_{j,k} − E_{k,j} (1 ≤ j < k ≤ n) form a basis of the skew-symmetric matrices.');
    });
    s.step('9A.8 Sanity check at n = 1 and n = 2:', t => {
      t.to(L, { a: 0, b: 1, hl: 0 }, { dur: 0.6 });
      t.then(0.1);
      t.to(L, { tab: 1 }, { dur: 1 });
      F.say(t, n, 'At n = 1: sym = 1 (cxy, Ex 9A.1), alt = 0; at n = 2: sym = 3, alt = 1 (spanned by x_{1} y_{2} − x_{2} y_{1}).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 9A.9-9A.10
  (function () {
    if (!document.getElementById('s-9a9-9a10-periodic-polynomial-integrals')) return;
    const s = new Scene('#s-9a9-9a10-periodic-polynomial-integrals');
    F.title(s, 'Exercises 9A.9-9A.10: periodic boundary values make ∫pq′ alternating and ∫pq′′ symmetric');
    // p = 2x^3 - 3x^2 + x + 1: p(0) = p(1) = 1, p'(0) = p'(1) = 1.
    // q = 8x^4 - 14x^3 + 5x^2 + x: q(0) = q(1) = 0, q'(0) = q'(1) = 1.
    // int_0^1 p p' = 0;  int_0^1 p q'' = -1/5 = int_0^1 q p'';  int_0^1 p'q' = 1/5.
    const pf = x => 2 * x ** 3 - 3 * x ** 2 + x + 1, dp = x => 6 * x * x - 6 * x + 1;
    const qf = x => 8 * x ** 4 - 14 * x ** 3 + 5 * x * x + x, dq = x => 32 * x ** 3 - 42 * x * x + 10 * x + 1;
    const G1 = plane({ x: 56, y: 92, w: 396, h: 226, xr: [-0.04, 1.06], yr: [-0.6, 1.75], equal: false, grid: false, ticks: { x: [1], y: [1] } });
    const G2 = plane({ x: 520, y: 88, w: 396, h: 152, xr: [-0.04, 1.06], yr: [-0.25, 1.3], equal: false, grid: false, ticks: { x: [1], y: [1] } });
    const G3 = plane({ x: 520, y: 340, w: 190, h: 110, xr: [-0.04, 1.06], yr: [-0.45, 1.15], equal: false, grid: false, ticks: { x: [1] } });
    const Q = C.MAROON_A;
    const L = F.layer(s, (ctx, p) => {
      // ---- 9A.9
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 446, 422, { title: '9A.9  V = {p ∈ P_{n}(R) : p(0) = p(1)},  α(p, q) = ∫_{0}^{1} pq′', color: K.p });
        G1.draw(ctx);
        fade(ctx, p.alt, () => {
          shade(ctx, G1, x => pf(x) * dp(x), 0, 1, K.s, K.bad, 0.35);
          graph(ctx, G1, x => pf(x) * dp(x), 0, 1, C.GREY_A, { width: 1.6 });
          graph(ctx, G1, x => pf(x) ** 2 / 2, 0, 1, K.T, { width: 2.2, dash: [6, 4] });
          T_(ctx, 'pp′', G1.X(0.08) + 14, G1.Y(0.5), C.GREY_A, { size: 14, align: 'left' });
          T_(ctx, '½p^{2}', G1.X(1.0) - 4, G1.Y(0.5) - 14, K.T, { size: 14, align: 'right' });
          dot(ctx, G1.X(0), G1.Y(0.5), K.T, 4.5); dot(ctx, G1.X(1), G1.Y(0.5), K.T, 4.5);
        });
        fade(ctx, 1 - p.alt, () => {
          graph(ctx, G1, qf, 0, 1, Q, { width: 2.4 });
          graph(ctx, G1, x => pf(x) + qf(x), 0, 1, K.p, { width: 2, dash: [6, 4] });
          T_(ctx, 'q', G1.X(0.5) + 4, G1.Y(qf(0.5)) + 16, Q, { size: 15 });
          T_(ctx, 'p + q', G1.X(0.66), G1.Y(1.45), K.p, { size: 14, align: 'left' });
          dot(ctx, G1.X(0), G1.Y(0), Q, 4.5); dot(ctx, G1.X(1), G1.Y(0), Q, 4.5);
        });
        graph(ctx, G1, pf, 0, 1, K.p, { width: 3 });
        T_(ctx, 'p', G1.X(0.78) + 6, G1.Y(pf(0.78)) + 16, K.p, { size: 16 });
        seg(ctx, G1.X(0), G1.Y(1), G1.X(1), G1.Y(1), K.p, { width: 1, dash: [3, 4] });
        dot(ctx, G1.X(0), G1.Y(1), K.p, 5); dot(ctx, G1.X(1), G1.Y(1), K.p, 5);
        T_(ctx, 'p = 2x^{3} - 3x^{2} + x + 1:  p(0) = p(1) = 1', 245, 340, K.p, { size: 13.5 });
        T_(ctx, 'q = 8x^{4} - 14x^{3} + 5x^{2} + x:  q(0) = q(1) = 0', 245, 362, Q, { size: 13.5 });
        T_(ctx, 'V = null(p ↦ p(1) - p(0)):  p + q ∈ V too', 245, 386, C.GREY_A, { size: 13.5 });
        fade(ctx, 0.35 + 0.65 * p.alt, () => {
          T_(ctx, 'α(p, p) = ∫_{0}^{1} pp′ = [½p^{2}]_{0}^{1} = ½ - ½ = 0', 245, 418, K.hi, { size: 14.5, bold: true });
          T_(ctx, 'green area = red area;  ½p^{2} ends where it starts', 245, 446, C.GREY_A, { size: 13.5, font: 'sans' });
        });
      });
      // ---- 9A.10
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 482, 50, 456, 422, { title: '9A.10  p(0) = p(1),  p′(0) = p′(1),  ρ(p, q) = ∫_{0}^{1} pq′′', color: K.s });
        G2.draw(ctx);
        graph(ctx, G2, pf, 0, 1, K.p, { width: 2.8 });
        graph(ctx, G2, qf, 0, 1, Q, { width: 2.6 });
        T_(ctx, 'p', G2.X(0.5) + 6, G2.Y(1) - 12, K.p, { size: 15 });
        T_(ctx, 'q', G2.X(0.42) + 2, G2.Y(qf(0.42)) - 12, Q, { size: 15 });
        // tangent pieces: slope 1 at both ends for p and q
        fade(ctx, p.tan, () => {
          for (const [x0, y0] of [[0, 1], [1, 1], [0, 0], [1, 0]]) {
            const d = 0.07;
            seg(ctx, G2.X(x0 - d), G2.Y(y0 - d), G2.X(x0 + d), G2.Y(y0 + d), K.hi, { width: 2.2 });
          }
          T_(ctx, 'slope 1 at x = 0 and x = 1 for p and q', 718, 258, K.hi, { size: 13.5 });
        });
        dot(ctx, G2.X(0), G2.Y(1), K.p, 4.5); dot(ctx, G2.X(1), G2.Y(1), K.p, 4.5);
        dot(ctx, G2.X(0), G2.Y(0), Q, 4.5); dot(ctx, G2.X(1), G2.Y(0), Q, 4.5);
        fade(ctx, 0.35 + 0.65 * p.ibp, () => {
          T_(ctx, '∫_{0}^{1} pq′′ = [pq′]_{0}^{1} - ∫_{0}^{1} p′q′', 718, 288, C.GREY_A, { size: 14.5 });
          fade(ctx, 1 - p.bd, () => T_(ctx, '[pq′]_{0}^{1} = p(1)q′(1) - p(0)q′(0) = 1 · 1 - 1 · 1', 718, 314, C.GREY_A, { size: 13.5 }));
        });
        fade(ctx, p.bd, () => {
          T_(ctx, '[pq′]_{0}^{1} = p(1)q′(1) - p(0)q′(0) = 1 · 1 - 1 · 1 = 0', 718, 314, K.bad, { size: 13.5 });
        });
        // p'q' and its area
        fade(ctx, p.ibp, () => {
          G3.draw(ctx);
          shade(ctx, G3, x => dp(x) * dq(x), 0, 1, K.s, K.bad, 0.35);
          graph(ctx, G3, x => dp(x) * dq(x), 0, 1, C.GREY_A, { width: 1.6 });
          T_(ctx, 'p′q′', G3.X(0.1) + 16, G3.Y(1.0), C.GREY_A, { size: 13.5, align: 'left' });
          T_(ctx, '∫_{0}^{1} p′q′ = 1/5', 822, 364, K.s, { size: 14 });
        });
        fade(ctx, p.bd, () => {
          T_(ctx, 'ρ(p, q) = -∫_{0}^{1} p′q′ = -1/5', 822, 396, K.hi, { size: 14 });
          T_(ctx, 'ρ(q, p) = ∫_{0}^{1} qp′′ = -1/5', 822, 422, K.hi, { size: 14 });
          T_(ctx, 'p′q′ = q′p′:  ρ symmetric', 822, 452, K.s, { size: 14.5, bold: true });
        });
      });
    }, { a: 1, b: 0, alt: 0, tan: 0, ibp: 0, bd: 0 });
    const n = F.note(s, "Bilinearity of α(p, q) = ∫_{0}^{1} p q′: linearity of differentiation and integration gives linearity in each slot.");
    s.step('9A.9 First verify V = {p ∈ P<sub>n</sub>(R) : p(0) = p(1)} is a subspace of P<sub>n</sub>(R) (kernel of the linear functional p ↦ p(1) − p(0)).', t => {
      F.say(t, n, "Bilinearity of α(p, q) = ∫_{0}^{1} p q′: linearity of differentiation and integration gives linearity in each slot.");
    });
    s.step("9A.9 Alternating property (Def 9.14): for every p ∈ V, (d/dx)((1/2)(p(x))<sup>2</sup>) = p(x) p′(x).", t => {
      t.to(L, { alt: 1 }, { dur: 1.3 });
      F.say(t, n, "α(p, p) = ∫_{0}^{1} p(x) p′(x) dx = (1/2)((p(1))^{2} − (p(0))^{2}) = 0 since p(0) = p(1).");
    });
    s.step("9A.10 Let V = {p ∈ P<sub>n</sub>(R) : p(0) = p(1) and p′(0) = p′(1)} (nonzero subspace since 1 is in V), with ρ(p, q) = ∫<sub>0</sub><sup>1</sup> p q″.", t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.7 });
      t.then(0.1);
      t.to(L, { tan: 1 }, { dur: 0.9 });
      F.say(t, n, "Linearity of second derivative q ↦ q″ and integration makes ρ a bilinear form on V.");
    });
    s.step('9A.10 Integrate by parts on [0, 1] for any p, q ∈ V:', t => {
      t.to(L, { ibp: 1 }, { dur: 1.1 });
      F.say(t, n, "ρ(p, q) = ∫_{0}^{1} p(x) q″(x) dx = p(1)q′(1) − p(0)q′(0) − ∫_{0}^{1} p′(x) q′(x) dx.");
    });
    s.step("9A.10 Because p(1) = p(0) and q′(1) = q′(0), the boundary term p(1)q′(1) − p(0)q′(0) vanishes.", t => {
      t.to(L, { bd: 1 }, { dur: 1 });
      F.say(t, n, "Hence ρ(p, q) = −∫_{0}^{1} p′(x) q′(x) dx = −∫_{0}^{1} q′(x) p′(x) dx = ρ(q, p), so ρ is symmetric.");
    });
    s.done();
  })();
})();
