/* Axler, Linear Algebra Done Right 4e, ch05x1 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, lerp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A filled polygon with an outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.globalAlpha *= o.fillAlpha ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.14;
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // An oblique view of R^3: e_1 points down-left, e_2 right, e_3 up.
  function proj3(cx, cy, s) {
    return (x, y, z) => [cx + s * (-0.55 * x + y), cy + s * (0.42 * x - z)];
  }
  // One sans text line, centred at x.
  function line(ctx, str, x, y, color, o = {}) {
    tx(ctx, str, x, y, Object.assign({ size: 13.5, font: 'sans', color }, o));
  }
  // The graph of f on plane P over [a, b].
  function graph(ctx, P, f, a, b, color, o = {}) {
    clipP(ctx, P, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.6; ctx.setLineDash(o.dash || []);
      ctx.beginPath();
      for (let i = 0; i <= 120; i++) { const x = a + (b - a) * i / 120, X = P.X(x), Y = P.Y(f(x)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.restore();
    });
  }
  // A labelled box (a statement in a chain of equivalences).
  function chip(ctx, x, y, w, h, str, color, a) {
    ctx.save(); ctx.globalAlpha *= 0.12 + 0.18 * a; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore();
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.4 + 1.2 * a; ctx.strokeRect(x, y, w, h); ctx.restore();
    tx(ctx, str, x + w / 2, y + h / 2 + 1, { size: 13.5, color: a > 0.5 ? C.WHITE : C.GREY_A });
  }

  // ---------------------------------------------------------------- Scene 1: 5A.1-5A.4
  (function () {
    if (!document.getElementById('s-5a1-5a4-invariant-lattice')) return;
    const s = new Scene('#s-5a1-5a4-invariant-lattice');
    F.title(s, 'Exercises 5A.1-5A.4: subspaces inside null T or containing range T, sums, intersections, and every T');
    // 5A.1: T(x, y) = (2x + y, 0); null T is y = -2x, range T is the x-axis
    const PA = plane({ x: 40, y: 84, w: 264, h: 214, xr: [-1.6, 2.4], yr: [-1.3, 2.0] });
    // 5A.2-5A.3: T(x, y, z) = (2x, y/2, -z) on R^3
    const Q = proj3(462, 206, 80);
    // 5A.4: U = span(u_1) with u_1 = (2, 1), w = (-1, 1.5), u_2 = (0, 1)
    const PC = plane({ x: 652, y: 84, w: 272, h: 214, xr: [-1.6, 2.6], yr: [-0.7, 2.0] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 5A.1
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 296, 422, { title: '5A.1:  U ⊆ null T  or  range T ⊆ U', color: K.U });
        PA.draw(ctx);
        const o = [PA.X(0), PA.Y(0)];
        clipP(ctx, PA, () => {
          seg(ctx, PA.X(-1.05), PA.Y(2.1), PA.X(0.7), PA.Y(-1.4), K.bad, { width: 5 });
          seg(ctx, PA.X(-1.05), PA.Y(2.1), PA.X(0.7), PA.Y(-1.4), K.U, { width: 2, dash: [7, 6] });
          seg(ctx, PA.X(-1.6), PA.Y(0), PA.X(2.4), PA.Y(0), K.w, { width: 5 });
          seg(ctx, PA.X(-1.6), PA.Y(0), PA.X(2.4), PA.Y(0), K.U, { width: 2, dash: [7, 6] });
        });
        tx(ctx, 'U_{a} = null T', PA.X(-0.78) + 8, PA.Y(1.85), { size: 14, color: K.bad, align: 'left' });
        tx(ctx, 'U_{b} = range T', PA.X(2.35), PA.Y(0) + 40, { size: 14, color: K.w, align: 'right' });
        // (a) u on null T goes to 0
        vec(ctx, ...o, PA.X(-0.6), PA.Y(1.2), K.v, { width: 2.8 });
        tx(ctx, 'u', PA.X(-0.6) - 10, PA.Y(1.2) + 4, { size: 15, color: K.v, align: 'right' });
        bow(ctx, PA.X(-0.6) + 4, PA.Y(1.2), o[0] + 3, o[1] - 6, K.T, { bend: -42 });
        dot(ctx, ...o, K.hi, 5);
        tx(ctx, 'Tu = 0', o[0] - 8, o[1] + 16, { size: 14, color: K.hi, align: 'right' });
        // (b) u on the x-axis goes to Tu on the x-axis
        vec(ctx, ...o, PA.X(0.8), PA.Y(0), K.v, { width: 3 });
        tx(ctx, 'u', PA.X(0.8), PA.Y(0) + 17, { size: 15, color: K.v });
        bow(ctx, PA.X(0.8), PA.Y(0) - 5, PA.X(1.6), PA.Y(0) - 5, K.T, { bend: -22 });
        dot(ctx, PA.X(1.6), PA.Y(0), K.w, 5);
        tx(ctx, 'Tu', PA.X(1.6), PA.Y(0) + 17, { size: 15, color: K.w });
        line(ctx, 'T(x, y) = (2x + y, 0) on R^{2}', 172, 330, C.GREY_A, { size: 14.5, font: 'math' });
        line(ctx, '(a)  u = (-0.6, 1.2) ∈ U_{a}', 172, 362, K.bad);
        line(ctx, 'Tu = 0, and 0 ∈ U_{a}', 172, 384, C.GREY_A);
        line(ctx, '(b)  u = (0.8, 0) ∈ U_{b}', 172, 416, K.w);
        line(ctx, 'Tu = (1.6, 0) ∈ range T ⊆ U_{b}', 172, 438, C.GREY_A);
      });
      // ---- 5A.2-5A.3
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 332, 50, 296, 422, { title: '5A.2-5A.3:  sums and intersections', color: K.U });
        const ax = (a, b, i, lab) => {
          const P0 = [0, 0, 0], P1 = [0, 0, 0]; P0[i] = a; P1[i] = b;
          seg(ctx, ...Q(...P0), ...Q(...P1), C.GREY_C, { width: 1.3 });
          tx(ctx, lab, ...Q(...P1.map(c => c * 1.1)), { size: 14, color: C.GREY_B });
        };
        // planes first, then axes and vectors on top
        fade(ctx, p.sum * (1 - p.cap), () => poly(ctx, [Q(-1, -0.5, 0), Q(1.8, -0.5, 0), Q(1.8, 1.4, 0), Q(-1, 1.4, 0)], K.U, { fillAlpha: 0.16 }));
        fade(ctx, p.cap, () => {
          poly(ctx, [Q(-1, -0.5, 0), Q(1.8, -0.5, 0), Q(1.8, 1.4, 0), Q(-1, 1.4, 0)], K.U, { fillAlpha: 0.13 });
          poly(ctx, [Q(-1, 0, -0.7), Q(1.8, 0, -0.7), Q(1.8, 0, 1.0), Q(-1, 0, 1.0)], K.U, { fillAlpha: 0.13, dash: [5, 4] });
        });
        ax(-0.6, 2.0, 0, 'x'); ax(-0.6, 1.6, 1, 'y'); ax(-0.9, 1.15, 2, 'z');
        // V_1 and V_2: the x- and y-axes, each invariant
        fade(ctx, 0.35 + 0.65 * p.sum * (1 - p.cap), () => {
          seg(ctx, ...Q(-0.6, 0, 0), ...Q(2.0, 0, 0), K.U, { width: 3 });
          seg(ctx, ...Q(0, -0.6, 0), ...Q(0, 1.6, 0), K.U, { width: 3 });
        });
        fade(ctx, (0.35 + 0.65 * p.sum) * (1 - p.cap), () => {
          tx(ctx, 'V_{1}', Q(-0.45, 0, 0)[0] + 10, Q(-0.45, 0, 0)[1] + 2, { size: 14.5, color: K.U, align: 'left' });
          tx(ctx, 'V_{2}', Q(0, 1.45, 0)[0], Q(0, 1.45, 0)[1] + 17, { size: 14.5, color: K.U });
        });
        fade(ctx, p.sum * (1 - p.cap), () => {
          tx(ctx, 'V_{1} + V_{2}', 556, 188, { size: 14.5, color: K.U });
          const o = Q(0, 0, 0);
          vec(ctx, ...o, ...Q(0.8, 0, 0), K.v, { width: 2.2, head: 8 });
          vec(ctx, ...o, ...Q(0, 1, 0), K.v, { width: 2.2, head: 8 });
          seg(ctx, ...Q(0.8, 0, 0), ...Q(0.8, 1, 0), K.v, { width: 1.4, dash: [4, 4] });
          seg(ctx, ...Q(0, 1, 0), ...Q(0.8, 1, 0), K.v, { width: 1.4, dash: [4, 4] });
          vec(ctx, ...o, ...Q(0.8, 1, 0), K.v, { width: 3 });
          tx(ctx, 'v', Q(0.8, 1, 0)[0] + 8, Q(0.8, 1, 0)[1] + 4, { size: 15, color: K.v, align: 'left' });
          fade(ctx, p.img, () => {
            vec(ctx, ...o, ...Q(1.6, 0, 0), K.w, { width: 2.2, head: 8, u: p.img });
            vec(ctx, ...o, ...Q(1.6, 0.5, 0), K.w, { width: 3, u: p.img });
            seg(ctx, ...Q(1.6, 0, 0), ...Q(1.6, 0.5, 0), K.w, { width: 1.4, dash: [4, 4] });
            tx(ctx, 'Tv', Q(1.6, 0.5, 0)[0] + 8, Q(1.6, 0.5, 0)[1] + 6, { size: 15, color: K.w, align: 'left' });
          });
        });
        fade(ctx, p.cap, () => {
          tx(ctx, 'U_{1}', ...Q(-0.8, 1.25, 0.12), { size: 14.5, color: K.U, align: 'left' });
          tx(ctx, 'U_{2}', ...Q(-0.8, 0.12, 1.12), { size: 14.5, color: K.U, align: 'left' });
          seg(ctx, ...Q(-0.6, 0, 0), ...Q(2.0, 0, 0), K.hi, { width: 4 });
          tx(ctx, 'U_{1} ∩ U_{2}', Q(-0.6, 0, 0)[0] + 10, Q(-0.6, 0, 0)[1] - 8, { size: 14.5, color: K.hi, align: 'left' });
          vec(ctx, ...Q(0, 0, 0), ...Q(0.7, 0, 0), K.v, { width: 3.2 });
          bow(ctx, ...Q(0.7, 0, 0), ...Q(1.4, 0, 0), K.T, { bend: 18 });
          dot(ctx, ...Q(1.4, 0, 0), K.w, 5);
          tx(ctx, 'u', Q(0.7, 0, 0)[0] + 10, Q(0.7, 0, 0)[1] + 14, { size: 15, color: K.v });
          tx(ctx, 'Tu', Q(1.4, 0, 0)[0] + 14, Q(1.4, 0, 0)[1] + 8, { size: 15, color: K.w, align: 'left' });
        });
        line(ctx, 'T(x, y, z) = (2x, y/2, -z) on R^{3}', 480, 330, C.GREY_A, { size: 14.5, font: 'math' });
        fade(ctx, 1 - p.cap, () => {
          line(ctx, 'V_{1} = x-axis, V_{2} = y-axis: T-invariant', 480, 362, K.U);
          line(ctx, 'v = v_{1} + v_{2} = (0.8, 1, 0)', 480, 390, K.v);
          fade(ctx, p.img, () => {
            line(ctx, 'Tv = Tv_{1} + Tv_{2} = (1.6, 0.5, 0)', 480, 416, K.w);
            line(ctx, 'Tv ∈ V_{1} + V_{2}', 480, 442, K.hi, { size: 14.5 });
          });
        });
        fade(ctx, p.cap, () => {
          line(ctx, 'U_{1} = xy-plane, U_{2} = xz-plane: T-invariant', 480, 362, K.U);
          line(ctx, 'U_{1} ∩ U_{2} = x-axis is a subspace', 480, 390, C.GREY_A);
          line(ctx, 'u = (0.7, 0, 0), Tu = (1.4, 0, 0)', 480, 416, K.w);
          line(ctx, 'Tu ∈ every U_{α}, so Tu ∈ ∩ U_{α}', 480, 442, K.hi, { size: 14.5 });
        });
      });
      // ---- 5A.4
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 640, 50, 296, 422, { title: '5A.4:  invariant under every T', color: K.bad });
        PC.draw(ctx);
        const o = [PC.X(0), PC.Y(0)];
        clipP(ctx, PC, () => seg(ctx, PC.X(-1.6), PC.Y(-0.8), PC.X(2.6), PC.Y(1.3), K.U, { width: 4 }));
        tx(ctx, 'U', PC.X(2.45), PC.Y(1.22) - 16, { size: 16, color: K.U, bold: true });
        vec(ctx, ...o, PC.X(2), PC.Y(1), K.v, { width: 3 });
        tx(ctx, 'u_{1}', PC.X(2) + 4, PC.Y(1) + 20, { size: 15, color: K.v });
        fade(ctx, p.ext, () => {
          vec(ctx, ...o, PC.X(-1), PC.Y(1.5), K.w, { width: 3 });
          tx(ctx, 'w ∉ U', PC.X(-1) - 4, PC.Y(1.5) - 12, { size: 15, color: K.w });
          vec(ctx, ...o, PC.X(0), PC.Y(1), K.v, { width: 2.2, dash: [5, 4], head: 8 });
          tx(ctx, 'u_{2}', PC.X(0) + 8, PC.Y(1) - 4, { size: 14.5, color: K.v, align: 'left' });
        });
        fade(ctx, p.map, () => {
          bow(ctx, PC.X(2) - 4, PC.Y(1) - 6, PC.X(-1) + 6, PC.Y(1.5) - 2, K.T, { bend: -34, u: p.map });
          tx(ctx, 'T', PC.X(0.6), PC.Y(1.86), { size: 16, color: K.T });
          cross(ctx, PC.X(-1), PC.Y(1.5) + 22, 7, K.bad);
          dot(ctx, ...o, K.hi, 5);
          tx(ctx, 'Tu_{2} = 0', o[0] + 8, o[1] + 16, { size: 13.5, color: K.hi, align: 'left' });
        });
        fade(ctx, 1 - p.ext, () => {
          line(ctx, 'suppose U ≠ {0} and U ≠ V', 788, 340, C.GREY_A);
          line(ctx, 'here V = R^{2} and U = span(u_{1})', 788, 366, K.U);
          line(ctx, 'u_{1} = (2, 1) ∈ U', 788, 392, K.v);
        });
        fade(ctx, p.ext * (1 - p.map), () => {
          line(ctx, 'u_{1} = (2, 1) ∈ U \\ {0}', 788, 340, K.v);
          line(ctx, 'w = (-1, 1.5) ∈ V \\ U', 788, 366, K.w);
          line(ctx, 'extend: basis u_{1}, u_{2} = (0, 1) of V', 788, 392, C.GREY_A);
        });
        fade(ctx, p.map, () => {
          line(ctx, 'Tu_{1} = w,  Tu_{2} = 0  (Lemma 3.4)', 788, 340, K.T);
          line(ctx, 'u_{1} ∈ U but Tu_{1} = w ∉ U', 788, 366, K.bad);
          line(ctx, 'U is not invariant under this T', 788, 392, K.bad);
          line(ctx, 'so only {0} and V are invariant', 788, 424, K.hi, { size: 14.5 });
          line(ctx, 'under every operator on V', 788, 446, K.hi, { size: 14.5 });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, sum: 0, img: 0, cap: 0, ext: 0, map: 0 });
    const n = F.note(s, '5A.1(b): If range T ≤ U, then for every u ∈ U we have Tu in range T ≤ U, so U is T-invariant.');
    s.step('5A.1(a): If U ≤ null T, then for every u ∈ U we have Tu = 0, and 0 ∈ U because U is a subspace, so U is T-invariant.', t => {
      F.say(t, n, '5A.1(b): If range T ≤ U, then for every u ∈ U we have Tu in range T ≤ U, so U is T-invariant.');
    });
    s.step('5A.2 Finite sum V<sub>1</sub> + ⋯ + V<sub>m</sub>: any v in sum V<sub>k</sub> writes as v = v<sub>1</sub> + ⋯ + v<sub>m</sub> with v<sub>k</sub> ∈ V<sub>k</sub>.', t => {
      t.to(L, { eA: 0, eB: 1, sum: 1 }, { dur: 1.0 });
      t.then(0.1);
      t.to(L, { img: 1 }, { dur: 1.1 });
      F.say(t, n, 'Linearity gives Tv = Tv_{1} + ⋯ + Tv_{m}; since each Tv_{k} in V_{k}, Tv lies in V_{1} + ⋯ + V_{m}.');
    });
    s.step('5A.3 Arbitrary intersection U = bigcap<sub>α in A</sub> U<sub>α</sub>: first check U is a subspace (it contains 0 and is closed under addition and scalar multiplication).', t => {
      t.to(L, { cap: 1 }, { dur: 1.2 });
      F.say(t, n, 'If u ∈ U, then u ∈ U_{α} for every α ⇒ Tu in U_{α} for every α ⇒ Tu in U.');
    });
    s.step('5A.4 Verdict: true: suppose U ≠ {0} and U ≠ V, so pick u<sub>1</sub> ∈ U ∖ {0} and w ∈ V ∖ U', t => {
      t.to(L, { eB: 0, eC: 1, ext: 1 }, { dur: 1.1 });
      F.say(t, n, 'Extend independent list (u_{1}) to a basis u_{1}, u_{2}, …, u_{n} of V (2.32).');
    });
    s.step('5A.4 Define T ∈ L(V) via Lemma 3.4 by Tu<sub>1</sub> = w and Tu<sub>k</sub> = 0 for k ≥ 2', t => {
      t.to(L, { map: 1 }, { dur: 1.2 });
      F.say(t, n, 'Then u_{1} ∈ U yet Tu_{1} = w ∉ U → U is not T-invariant. Hence only {0} and V survive every operator.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 5A.5-5A.8, 5A.12
  (function () {
    if (!document.getElementById('s-5a5-5a8-5a12-explicit-spectra-projections')) return;
    const s = new Scene('#s-5a5-5a8-5a12-explicit-spectra-projections');
    F.title(s, 'Exercises 5A.5-5A.8 and 5A.12: eigenvalues of explicit operators and of projections P^{2} = P');
    const PA = plane({ x: 40, y: 84, w: 264, h: 214, xr: [-2.2, 2.0], yr: [-1.4, 2.0] });
    const Q = proj3(490, 200, 68);
    const PG = plane({ x: 668, y: 82, w: 236, h: 116, xr: [-0.7, 1.7], yr: [-0.4, 1.9], equal: false, ticks: { x: [1] } });
    const PP = plane({ x: 656, y: 240, w: 264, h: 172, xr: [-1.4, 2.4], yr: [-0.5, 1.7] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 5A.5 and 5A.6
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 296, 422, { title: '5A.5-5A.6:  two operators on R^{2}', color: K.v });
        PA.draw(ctx);
        const o = [PA.X(0), PA.Y(0)];
        // 5A.5: T(x, y) = (-3y, x); Tv never lies on span(v)
        fade(ctx, 1 - p.sw, () => {
          clipP(ctx, PA, () => {
            seg(ctx, PA.X(-2.2), PA.Y(-1.32), PA.X(2.0), PA.Y(1.2), K.v, { width: 1.4, dash: [5, 5] });
            seg(ctx, PA.X(-2.2), PA.Y(0.917), PA.X(2.0), PA.Y(-0.833), K.v, { width: 1.4, dash: [5, 5] });
          });
          vec(ctx, ...o, PA.X(1), PA.Y(0.6), K.v, { width: 3 });
          tx(ctx, 'v', PA.X(1) + 6, PA.Y(0.6) - 10, { size: 15, color: K.v, align: 'left' });
          vec(ctx, ...o, PA.X(-1.8), PA.Y(1), K.w, { width: 3 });
          tx(ctx, 'Tv', PA.X(-1.8) + 4, PA.Y(1) - 12, { size: 15, color: K.w });
          vec(ctx, ...o, PA.X(1.2), PA.Y(-0.5), K.v, { width: 2.4 });
          tx(ctx, 'v′', PA.X(1.2) + 6, PA.Y(-0.5) + 10, { size: 15, color: K.v, align: 'left' });
          vec(ctx, ...o, PA.X(1.5), PA.Y(1.2), K.w, { width: 2.4 });
          tx(ctx, 'Tv′', PA.X(1.5) + 6, PA.Y(1.2) - 6, { size: 15, color: K.w, align: 'left' });
          line(ctx, 'T(x, y) = (-3y, x)', 172, 324, C.GREY_A, { size: 14.5, font: 'math' });
          line(ctx, '-3y = λx,  x = λy  ⇒  -3y = λ^{2}y', 172, 352, C.GREY_A, { font: 'math', size: 14 });
          line(ctx, 'y = 0 forces x = 0;  y ≠ 0 forces λ^{2} = -3', 172, 382, K.bad);
          line(ctx, 'Tv never lies on the line span(v)', 172, 412, K.w);
          line(ctx, 'no eigenvalues in R', 172, 440, K.bad, { size: 14.5 });
        });
        // 5A.6: T(w, z) = (z, w), the mirror in the diagonal
        fade(ctx, p.sw, () => {
          clipP(ctx, PA, () => {
            seg(ctx, PA.X(-1.4), PA.Y(-1.4), PA.X(2.0), PA.Y(2.0), K.e, { width: 2.4 });
            seg(ctx, PA.X(-2.0), PA.Y(2.0), PA.X(1.4), PA.Y(-1.4), K.e, { width: 2.4 });
          });
          tx(ctx, 'λ = 1', PA.X(1.5) - 8, PA.Y(1.8), { size: 14.5, color: K.e, align: 'right' });
          tx(ctx, 'λ = -1', PA.X(-1.95), PA.Y(1.85) + 2, { size: 14.5, color: K.e, align: 'left' });
          vec(ctx, ...o, PA.X(1), PA.Y(1), K.v, { width: 3.4 });
          tx(ctx, 'v = Tv', PA.X(1.15), PA.Y(1) + 26, { size: 13.5, color: K.v, align: 'left' });
          vec(ctx, ...o, PA.X(0.9), PA.Y(-0.9), K.v, { width: 2.6 });
          vec(ctx, ...o, PA.X(-0.9), PA.Y(0.9), K.w, { width: 2.6 });
          tx(ctx, 'u', PA.X(0.9) + 6, PA.Y(-0.9) + 6, { size: 15, color: K.v, align: 'left' });
          tx(ctx, 'Tu = -u', PA.X(-0.9) - 4, PA.Y(0.9) + 16, { size: 14, color: K.w, align: 'right' });
          vec(ctx, ...o, PA.X(-1.3), PA.Y(-0.3), C.GREY_B, { width: 2, head: 8 });
          vec(ctx, ...o, PA.X(-0.3), PA.Y(-1.3), C.GREY_B, { width: 2, head: 8, dash: [5, 4] });
          bow(ctx, PA.X(-1.3) + 2, PA.Y(-0.3) + 6, PA.X(-0.3) - 6, PA.Y(-1.3) + 2, K.T, { bend: 22, width: 1.8, head: 8 });
          tx(ctx, 'w', PA.X(1.9), PA.Y(0) + 15, { size: 14, color: C.GREY_B });
          tx(ctx, 'z', PA.X(0) + 8, PA.Y(1.85), { size: 14, color: C.GREY_B, align: 'left' });
          line(ctx, 'T(w, z) = (z, w)', 172, 324, C.GREY_A, { size: 14.5, font: 'math' });
          line(ctx, 'z = λw,  w = λz  ⇒  (λ^{2} - 1)z = 0', 172, 352, C.GREY_A, { font: 'math', size: 14 });
          line(ctx, 'z ≠ 0, so λ = 1 or λ = -1', 172, 382, K.e);
          line(ctx, 'λ = 1: eigenvectors (z, z)', 172, 412, K.e);
          line(ctx, 'λ = -1: eigenvectors (z, -z)', 172, 440, K.e);
        });
      });
      // ---- 5A.7
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 332, 50, 296, 422, { title: '5A.7:  an operator on F^{3}', color: K.e });
        const ax = (i, a, b, lab, col, w) => {
          const P0 = [0, 0, 0], P1 = [0, 0, 0]; P0[i] = a; P1[i] = b;
          seg(ctx, ...Q(...P0), ...Q(...P1), col, { width: w });
          tx(ctx, lab, ...Q(...P1.map(c => c * 1.13)), { size: 14, color: col === C.GREY_C ? C.GREY_B : col });
        };
        const lit = p.eig > 0.5;
        ax(0, -1.0, 2.6, 'z_{1}', lit ? K.e : C.GREY_C, lit ? 3 : 1.3);
        ax(1, -0.8, 1.6, 'z_{2}', C.GREY_C, 1.3);
        ax(2, -0.6, 1.35, 'z_{3}', lit ? K.e : C.GREY_C, lit ? 3 : 1.3);
        const o = Q(0, 0, 0);
        // e_2 is sent to 2e_1, so it is not an eigenvector
        vec(ctx, ...o, ...Q(0, 1, 0), K.v, { width: 3 });
        tx(ctx, 'e_{2}', Q(0, 1, 0)[0], Q(0, 1, 0)[1] + 17, { size: 14.5, color: K.v });
        vec(ctx, ...o, ...Q(2, 0, 0), K.w, { width: 2.6 });
        tx(ctx, 'Te_{2} = 2e_{1}', Q(2, 0, 0)[0] + 14, Q(2, 0, 0)[1] + 22, { size: 14, color: K.w, align: 'left' });
        bow(ctx, ...Q(0, 1, 0), ...Q(2, 0, 0), K.T, { bend: 26, width: 1.8, head: 8 });
        // e_3 is sent to 5e_3 (drawn at a quarter: 0.25e_3 to 1.25e_3)
        vec(ctx, ...o, ...Q(0, 0, 1.25), K.w, { width: 2.6 });
        vec(ctx, ...o, ...Q(0, 0, 0.25), K.v, { width: 3.4, head: 9 });
        tx(ctx, 'T(0, 0, c) = (0, 0, 5c)', Q(0, 0, 1.25)[0] + 8, Q(0, 0, 1.25)[1] + 4, { size: 13.5, color: K.w, align: 'left' });
        fade(ctx, p.eig, () => {
          tx(ctx, 'λ = 0', ...Q(1.75, -0.55, 0), { size: 14.5, color: K.e });
          tx(ctx, 'λ = 5', Q(0, 0, 0.75)[0] - 10, Q(0, 0, 0.75)[1], { size: 14.5, color: K.e, align: 'right' });
        });
        tx(ctx, 'M(T) =', 410, 338, { size: 15, color: K.T, align: 'right' });
        const M = [['0', '2', '0'], ['0', '0', '0'], ['0', '0', '5']];
        matrix(ctx, 418, 310, M, { cw: 36, ch: 20, size: 14.5,
          color: (r, c) => (M[r][c] === '0' ? C.GREY_C : C.WHITE), bg: (r, c) => (p.eig > 0.5 && r === c && (r === 0 || r === 2) ? K.e : null) });
        tx(ctx, '(2z_{2}, 0, 5z_{3})', 540, 338, { size: 14, color: C.GREY_A, align: 'left' });
        line(ctx, '2z_{2} = λz_{1},  0 = λz_{2},  5z_{3} = λz_{3}', 480, 388, C.GREY_A, { font: 'math', size: 14 });
        fade(ctx, p.eig, () => {
          line(ctx, 'λ = 0: z_{2} = z_{3} = 0, eigvecs (z_{1}, 0, 0)', 480, 416, K.e);
          line(ctx, 'λ ≠ 0: z_{1} = z_{2} = 0, so λ = 5', 480, 442, K.e);
        });
      });
      // ---- 5A.8 and 5A.12
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 640, 50, 296, 422, { title: '5A.8 and 5A.12:  P^{2} = P', color: K.U });
        // 5A.8: λ = λ^2 only at 0 and 1
        fade(ctx, 0.55 + 0.45 * p.idem * (1 - 0.5 * p.proj), () => {
          PG.draw(ctx);
          graph(ctx, PG, x => x, -0.7, 1.7, K.s, { width: 2.2 });
          graph(ctx, PG, x => x * x, -0.7, 1.7, K.p, { width: 2.2 });
          tx(ctx, 'λ', PG.X(1.5), PG.Y(1.5) + 14, { size: 14, color: K.s, align: 'left' });
          tx(ctx, 'λ^{2}', PG.X(1.33) - 4, PG.Y(1.77), { size: 14, color: K.p, align: 'right' });
          fade(ctx, p.idem, () => {
            dot(ctx, PG.X(0), PG.Y(0), K.e, 6); dot(ctx, PG.X(1), PG.Y(1), K.e, 6);
            tx(ctx, '0', PG.X(0) - 8, PG.Y(0) - 12, { size: 14, color: K.e, align: 'right' });
            tx(ctx, '1', PG.X(1) - 8, PG.Y(1) - 12, { size: 14, color: K.e, align: 'right' });
          });
          fade(ctx, p.idem, () => line(ctx, 'λv = P^{2}v = λ^{2}v  ⇒  λ ∈ {0, 1}', 788, 220, K.e, { font: 'math', size: 14 }));
        });
        // 5A.12: V = U ⊕ W, P(u + w) = u
        fade(ctx, 0.55 + 0.45 * p.proj, () => {
          PP.draw(ctx);
          const o = [PP.X(0), PP.Y(0)];
          clipP(ctx, PP, () => {
            seg(ctx, PP.X(-1.4), PP.Y(-0.35), PP.X(2.4), PP.Y(0.6), K.U, { width: 4 });
            fade(ctx, 0.6, () => seg(ctx, PP.X(0.25), PP.Y(-0.5), PP.X(-0.85), PP.Y(1.7), K.bad, { width: 8 }));
          });
          tx(ctx, 'U', PP.X(2.3), PP.Y(0.575) - 14, { size: 15, color: K.U, bold: true });
          tx(ctx, 'W', PP.X(-0.8) - 10, PP.Y(1.6), { size: 15, color: K.bad, bold: true, align: 'right' });
          fade(ctx, p.proj, () => {
            tx(ctx, 'λ = 1', PP.X(2.3), PP.Y(0.575) + 16, { size: 13.5, color: K.e });
            tx(ctx, 'λ = 0', PP.X(-0.55) + 10, PP.Y(1.6), { size: 13.5, color: K.e, align: 'left' });
            vec(ctx, ...o, PP.X(1.2), PP.Y(1.2), K.v, { width: 3 });
            tx(ctx, 'v = u + w', PP.X(1.2) + 6, PP.Y(1.2) - 8, { size: 14, color: K.v, align: 'left' });
            seg(ctx, PP.X(1.2), PP.Y(1.2), PP.X(1.6), PP.Y(0.4), K.bad, { width: 1.6, dash: [5, 4] });
            vec(ctx, ...o, PP.X(-0.4), PP.Y(0.8), C.WHITE, { width: 2.2, head: 8 });
            tx(ctx, 'w', PP.X(-0.4) - 12, PP.Y(0.8) + 2, { size: 14.5, color: C.WHITE, align: 'right' });
            vec(ctx, ...o, PP.X(1.6), PP.Y(0.4), K.w, { width: 3.2 });
            tx(ctx, 'Pv = u', PP.X(1.6) + 4, PP.Y(0.4) + 18, { size: 14, color: K.w, align: 'left' });
            line(ctx, 'Pv = v  ⇔  w = 0:  U \\ {0} for 1', 788, 430, K.U);
            line(ctx, 'Pv = 0  ⇔  u = 0:  W \\ {0} for 0', 788, 454, K.bad);
          });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, sw: 0, eig: 0, idem: 0, proj: 0 });
    const n = F.note(s, 'If y = 0 then x = 0 (not eigenvector); if y ≠ 0 then λ^{2} = −3, impossible in R, so T has no eigenvalues.');
    s.step('5A.5 T(x, y) = (−3y, x) on R<sup>2</sup>: −3y = λ x and x = λ y ⇒ −3y = λ<sup>2</sup> y', t => {
      F.say(t, n, 'If y = 0 then x = 0 (not eigenvector); if y ≠ 0 then λ^{2} = −3, impossible in R, so T has no eigenvalues.');
    });
    s.step('5A.6 T(w, z) = (z, w) on F<sup>2</sup>: z = λ w and w = λ z ⇒ (λ<sup>2</sup> − 1)z = 0 (with z ≠ 0, since z = 0 forces w = 0).', t => {
      t.to(L, { sw: 1 }, { dur: 1.2 });
      F.say(t, n, 'Eigenvalue 1: eigenvectors (z, z) (z ≠ 0); eigenvalue −1: eigenvectors (z, −z) (z ≠ 0).');
    });
    s.step('5A.7 T(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>) = (2z<sub>2</sub>, 0, 5z<sub>3</sub>): 2z<sub>2</sub> = λ z<sub>1</sub>, 0 = λ z<sub>2</sub>, 5z<sub>3</sub> = λ z<sub>3</sub>.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { eig: 1 }, { dur: 1.0 });
      F.say(t, n, 'Case λ = 0 forces z_{2} = z_{3} = 0 → (z_{1}, 0, 0) (z_{1} ≠ 0); λ ≠ 0 forces z_{1} = z_{2} = 0, λ = 5.');
    });
    s.step('5A.8 Idempotent P<sup>2</sup> = P: if Pv = λ v (v ≠ 0), then λ v = Pv = P<sup>2</sup> v = P(λ v) = λ<sup>2</sup> v.', t => {
      t.to(L, { eB: 0, eC: 1, idem: 1 }, { dur: 1.1 });
      F.say(t, n, 'Thus (λ^{2} − λ)v = 0; since v ≠ 0, λ(λ − 1) = 0 ⇒ λ = 0 or λ = 1.');
    });
    s.step('5A.12 Direct sum V = U ⊕ W (U, W ≠ {0}), P(u + w) = u: notice P<sup>2</sup> = P so λ ∈ {0, 1} by 5A.8.', t => {
      t.to(L, { proj: 1 }, { dur: 1.2 });
      F.say(t, n, 'Pv = v ⇔ u + w = u ⇔ w = 0 (eigenvectors U ∖ {0} for 1); Pv = 0 ⇔ u = 0 (eigenvectors W ∖ {0} for 0).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 5A.9-5A.10
  (function () {
    if (!document.getElementById('s-5a9-5a10-polynomial-operators')) return;
    const s = new Scene('#s-5a9-5a10-polynomial-operators');
    F.title(s, "Exercises 5A.9-5A.10: differentiation p′ on P(R) against the Euler operator x p′(x) on P_{4}(R)");
    const PG = plane({ x: 48, y: 84, w: 392, h: 224, xr: [-2.2, 2.2], yr: [-2.6, 3.4], equal: false, ticks: { x: [-2, -1, 1, 2] } });
    const A = ['3', '2', '-1', '1', '1'], TA = ['0', '2', '-2', '3', '4'];
    const L = F.layer(s, (ctx, p) => {
      // ---- 5A.9
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 440, 422, { title: "5A.9:  Tp = p′ on P(R)", color: K.p });
        PG.draw(ctx);
        fade(ctx, 1 - 0.75 * p.cst, () => {
          graph(ctx, PG, x => Math.exp(x), -2.2, 1.3, C.GREY_C, { width: 1.8, dash: [6, 5] });
          tx(ctx, 'e^{x} ∈ C^{∞}(R)', PG.X(1.05) - 8, PG.Y(3.0), { size: 13.5, color: C.GREY_B, align: 'right' });
          graph(ctx, PG, x => x * x - 1, -2.2, 2.2, K.p, { width: 2.8 });
          tx(ctx, 'p = x^{2} - 1', PG.X(-2.0) + 26, PG.Y(3.0), { size: 14.5, color: K.p, align: 'left' });
          graph(ctx, PG, x => 0.5 * (x * x - 1), -2.2, 2.2, K.p, { width: 1.6, dash: [4, 4] });
          graph(ctx, PG, x => 2 * x, -2.2, 2.2, K.w, { width: 2.8 });
          tx(ctx, "p′ = 2x", PG.X(-0.95) + 10, PG.Y(-2.1), { size: 14.5, color: K.w, align: 'left' });
        });
        fade(ctx, p.cst, () => {
          graph(ctx, PG, () => 1.5, -2.2, 2.2, K.p, { width: 3 });
          tx(ctx, 'p = c = 1.5', PG.X(-2.0), PG.Y(1.5) - 14, { size: 14.5, color: K.p, align: 'left' });
          graph(ctx, PG, () => 0, -2.2, 2.2, K.e, { width: 4 });
          tx(ctx, "p′ = 0 = 0 · p", PG.X(-2.0), PG.Y(0) - 14, { size: 14.5, color: K.e, align: 'left' });
        });
        // degree ladder
        const sx = 64, y = 322;
        ['deg m', 'deg m - 1'].forEach((h, i) => slots(ctx, sx + i * 196, y, [h], { color: i ? K.w : K.p, cw: 112, ch: 32, size: 14 }));
        vec(ctx, sx + 118, y + 16, sx + 190, y + 16, K.T, { width: 2.2, head: 8 });
        tx(ctx, 'd/dx', sx + 154, y - 4, { size: 13.5, color: K.T });
        tx(ctx, 'p', sx + 56, y + 48, { size: 14, color: K.p });
        tx(ctx, 'p′', sx + 252, y + 48, { size: 14, color: K.w });
        fade(ctx, 1 - p.cst, () => {
          line(ctx, 'λp (dashed: λ = 1/2) has degree m or is 0', 244, 400, K.p);
          line(ctx, 'p′ has degree m - 1: p′ = λp fails for m ≥ 1', 244, 426, K.bad);
          line(ctx, 'on C^{∞}(R), (e^{λx})′ = λe^{λx} for every λ', 244, 452, C.GREY_B);
        });
        fade(ctx, p.cst, () => {
          line(ctx, 'only m = 0 is left: p = c ≠ 0', 244, 400, K.p);
          line(ctx, 'p′ = 0 = 0 · p', 244, 426, K.e);
          line(ctx, 'the only eigenvalue is 0', 244, 452, K.e, { size: 14.5 });
        });
      });
      // ---- 5A.10
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 50, 456, 422, { title: "5A.10:  (Tp)(x) = x p′(x) on P_{4}(R)", color: K.s });
        const sx = 610, cw = 54, gap = 8, X = k => sx + k * (cw + gap) + cw / 2;
        ['1', 'x', 'x^{2}', 'x^{3}', 'x^{4}'].forEach((h, k) => tx(ctx, h, X(k), 90, { size: 14, color: C.GREY_B }));
        tx(ctx, 'p', sx - 12, 119, { size: 15, color: K.p, align: 'right' });
        slots(ctx, sx, 102, A, { color: K.p, cw, gap, ch: 34, size: 15 });
        fade(ctx, p.act, () => {
          for (let k = 0; k < 5; k++) {
            vec(ctx, X(k), 140, X(k), 162, K.T, { width: 2, head: 7, u: p.act });
            tx(ctx, '× ' + k, X(k) + 6, 151, { size: 13, color: K.T, align: 'left' });
          }
          tx(ctx, 'Tp', sx - 12, 181, { size: 15, color: K.w, align: 'right' });
          slots(ctx, sx, 164, TA, { color: K.w, cw, gap, ch: 34, size: 15 });
        });
        fade(ctx, p.eq, () => {
          tx(ctx, 'k - λ', sx - 12, 237, { size: 15, color: K.s, align: 'right' });
          const facs = p.fix > 0.5 ? ['-2', '-1', '0', '1', '2'] : ['-λ', '1 - λ', '2 - λ', '3 - λ', '4 - λ'];
          slots(ctx, sx, 220, facs, { color: k => (p.fix > 0.5 && k === 2 ? K.e : K.s), cw, gap, ch: 34, size: 14,
            fill: k => (p.fix > 0.5 && k === 2 ? K.e : null) });
        });
        fade(ctx, p.fix, () => {
          tx(ctx, 'a_{k}', sx - 12, 293, { size: 15, color: K.e, align: 'right' });
          slots(ctx, sx, 276, ['0', '0', 'c', '0', '0'], { color: k => (k === 2 ? K.e : C.GREY_C), cw, gap, ch: 34, size: 15,
            textColor: k => (k === 2 ? C.WHITE : C.GREY_C) });
        });
        // M(T) in the basis 1, x, x^2, x^3, x^4
        fade(ctx, 0.4 + 0.6 * p.eq, () => {
          tx(ctx, 'M(T) =', 552, 400, { size: 14.5, color: K.T, align: 'right' });
          const D = [0, 1, 2, 3, 4].map(r => [0, 1, 2, 3, 4].map(c => (r === c ? String(r) : '0')));
          matrix(ctx, 560, 340, D, { cw: 26, ch: 24, size: 13.5,
            color: (r, c) => (r === c ? C.WHITE : C.GREY_D), bg: (r, c) => (r === c ? (p.fix > 0.5 && r === 2 ? K.hi : K.e) : null) });
        });
        const cx = 816;
        fade(ctx, 1 - p.act, () => {
          line(ctx, 'p = a_{0} + a_{1}x + .. + a_{4}x^{4}', cx, 356, K.p);
          line(ctx, 'example: a = (3, 2, -1, 1, 1)', cx, 384, C.GREY_A);
          line(ctx, 'T(x^{k}) = x · kx^{k-1} = kx^{k}', cx, 412, K.T);
        });
        fade(ctx, p.act * (1 - p.eq), () => {
          line(ctx, 'T(x^{k}) = kx^{k}: multiply a_{k} by k', cx, 356, K.T);
          line(ctx, 'Tp = 2x - 2x^{2} + 3x^{3} + 4x^{4}', cx, 384, K.w);
          line(ctx, 'for p = 3 + 2x - x^{2} + x^{3} + x^{4}', cx, 412, K.p);
        });
        fade(ctx, p.eq * (1 - p.fix), () => {
          line(ctx, 'Tp = λp:  ka_{k} = λa_{k} (4.8)', cx, 356, C.GREY_A);
          line(ctx, '(k - λ)a_{k} = 0 for k = 0, .., 4', cx, 384, K.s);
          line(ctx, 'some a_{m} ≠ 0, so λ = m', cx, 412, K.e);
        });
        fade(ctx, p.fix, () => {
          line(ctx, 'λ = m = 2: k - 2 ≠ 0 for k ≠ 2', cx, 356, K.s);
          line(ctx, 'so a_{k} = 0 for k ≠ 2', cx, 384, C.GREY_A);
          line(ctx, 'eigenvectors c x^{2}, c ≠ 0', cx, 412, K.e);
          line(ctx, 'eigenvalues 0, 1, 2, 3, 4', cx, 444, K.e, { size: 14.5 });
        });
      });
    }, { eA: 1, eB: 0, cst: 0, act: 0, eq: 0, fix: 0 });
    const n = F.note(s, "For any p ∈ P(R) with deg p = m ≥ 1, deg(p′) = m − 1, whereas λ p has degree m or is 0.");
    s.step("5A.9 Tp = p′ on P(R) (contrast with C<sup>∞</sup>(R), where e<sup>λ x</sup> is an eigenfunction for every λ).", t => {
      F.say(t, n, "For any p ∈ P(R) with deg p = m ≥ 1, deg(p′) = m − 1, whereas λ p has degree m or is 0.");
    });
    s.step("5A.9 Therefore no polynomial of degree ≥ 1 can satisfy p′ = λ p", t => {
      t.to(L, { cst: 1 }, { dur: 1.2 });
      F.say(t, n, "Only degree-0 nonzero constants p(x) = c (c ≠ 0) work, giving p′ = 0 = 0·p, so the only eigenvalue is 0.");
    });
    s.step("5A.10 Euler operator (Tp)(x) = x p′(x) on P<sub>4</sub>(R): write p(x) = a<sub>0</sub> + a<sub>1</sub> x + a<sub>2</sub> x<sup>2</sup> + a<sub>3</sub> x<sup>3</sup> + a<sub>4</sub> x<sup>4</sup>.", t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { act: 1 }, { dur: 1.2 });
      F.say(t, n, 'Then (Tp)(x) = 0·a_{0} + 1·a_{1} x + 2·a_{2} x^{2} + 3·a_{3} x^{3} + 4·a_{4} x^{4}.');
    });
    s.step('5A.10 Equate coefficients in Tp = λ p (by Theorem 4.8 uniqueness): (k − λ) a<sub>k</sub> = 0 for k = 0, 1, 2, 3, 4.', t => {
      t.to(L, { eq: 1 }, { dur: 1.1 });
      F.say(t, n, 'Since p ≠ 0, at least one a_{m} ≠ 0, forcing λ = m in {0, 1, 2, 3, 4}.');
    });
    s.step('5A.10 Once λ = m in {0, 1, 2, 3, 4} is fixed, (k − m)a<sub>k</sub> = 0 forces a<sub>k</sub> = 0 for all k ≠ m.', t => {
      t.to(L, { fix: 1 }, { dur: 1.1 });
      F.say(t, n, 'Thus for each eigenvalue m ∈ {0, 1, 2, 3, 4}, the eigenvectors are c x^{m} with c ∈ R, c ≠ 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 5A.11, 5A.13
  (function () {
    if (!document.getElementById('s-5a11-5a13-isolated-similarity')) return;
    const s = new Scene('#s-5a11-5a13-isolated-similarity');
    F.title(s, 'Exercises 5A.11 and 5A.13: eigenvalues are isolated, and S^{-1}TS has the eigenvalues of T');
    // eig(T) = {1, 2.2 + 0.9i, -0.6 + 1.5i, 1.6 - 1.6i}, alpha = 1; distances 1.5, 2.19, 1.71, so delta = 1.5
    const PC = plane({ x: 44, y: 80, w: 400, h: 300, xr: [-1.3, 3.3], yr: [-2.2, 2.3], xlab: 'Re', ylab: 'Im', ticks: { x: [2, 3], y: [-1, 1, 2] } });
    const al = [1, 0], E = [[2.2, 0.9], [-0.6, 1.5], [1.6, -1.6]], lam = [0.6, -0.8];
    const dist = E.map(m => Math.hypot(m[0] - al[0], m[1] - al[1]));
    const PT = plane({ x: 500, y: 106, w: 196, h: 160, xr: [-1.4, 1.6], yr: [-0.7, 1.5] });
    const PS = plane({ x: 724, y: 106, w: 196, h: 160, xr: [-1.4, 1.6], yr: [-0.7, 1.5] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 5A.11
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 440, 422, { title: '5A.11:  a punctured disk around α', color: K.e });
        PC.draw(ctx);
        const r = dist[0] * PC.k;
        fade(ctx, p.disk, () => {
          ctx.save(); ctx.beginPath(); ctx.arc(PC.X(al[0]), PC.Y(al[1]), r, 0, 2 * Math.PI);
          ctx.globalAlpha *= 0.18; ctx.fillStyle = K.s; ctx.fill(); ctx.restore();
        });
        fade(ctx, p.dl, () => {
          ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 1.8; ctx.setLineDash([6, 5]);
          ctx.beginPath(); ctx.arc(PC.X(al[0]), PC.Y(al[1]), r, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
          E.forEach((m, i) => {
            seg(ctx, PC.X(al[0]), PC.Y(al[1]), PC.X(m[0]), PC.Y(m[1]), i === 0 ? K.s : C.GREY_C, { width: i === 0 ? 2.8 : 1.6, dash: i === 0 ? [] : [4, 4] });
            const mx = PC.X((al[0] + m[0]) / 2), my = PC.Y((al[1] + m[1]) / 2);
            tx(ctx, dist[i].toFixed(2), mx + 10, my + (i === 0 ? -10 : (i === 1 ? 12 : 0)), { size: 13.5, color: i === 0 ? K.s : C.GREY_B, align: 'left' });
          });
        });
        // eigenvalues
        E.forEach(m => dot(ctx, PC.X(m[0]), PC.Y(m[1]), K.e, 6));
        fade(ctx, 1 - p.disk, () => E.forEach(m => dot(ctx, PC.X(m[0]), PC.Y(m[1]), K.e, 11, { hollow: true })));
        tx(ctx, 'μ_{1}', PC.X(2.2) + 10, PC.Y(0.9) - 10, { size: 14.5, color: K.e, align: 'left' });
        tx(ctx, 'μ_{2}', PC.X(-0.6) + 12, PC.Y(1.5) - 10, { size: 14.5, color: K.e, align: 'left' });
        tx(ctx, 'μ_{3}', PC.X(1.6) + 12, PC.Y(-1.6) + 4, { size: 14.5, color: K.e, align: 'left' });
        // alpha, itself an eigenvalue here
        dot(ctx, PC.X(al[0]), PC.Y(al[1]), p.disk > 0.5 ? C.BG : K.e, 6);
        dot(ctx, PC.X(al[0]), PC.Y(al[1]), K.hi, 6, { hollow: true });
        tx(ctx, 'α', PC.X(al[0]) - 10, PC.Y(al[1]) + 16, { size: 16, color: K.hi });
        fade(ctx, p.disk, () => {
          dot(ctx, PC.X(lam[0]), PC.Y(lam[1]), K.v, 5);
          tx(ctx, 'λ', PC.X(lam[0]) - 9, PC.Y(lam[1]) + 4, { size: 16, color: K.v, align: 'right' });
        });
        fade(ctx, 1 - p.dl, () => {
          line(ctx, 'eig(T) = {α, μ_{1}, μ_{2}, μ_{3}}: at most dim V points (5.12)', 244, 408, K.e);
          line(ctx, 'E = eig(T) \\ {α} = {μ_{1}, μ_{2}, μ_{3}} is finite', 244, 436, C.GREY_A);
        });
        fade(ctx, p.dl * (1 - p.disk), () => {
          line(ctx, '|α - μ| = 1.50, 2.19, 1.71 for μ ∈ E', 244, 408, C.GREY_A);
          line(ctx, 'δ = min |α - μ| = 1.5 > 0', 244, 436, K.s, { size: 14.5 });
        });
        fade(ctx, p.disk, () => {
          line(ctx, 'λ = 0.6 - 0.8i:  0 < |α - λ| ≈ 0.89 < δ = 1.5', 244, 408, K.v);
          line(ctx, 'λ ≠ α and λ ∉ E, so T - λI is invertible', 244, 436, K.s);
        });
      });
      // ---- 5A.13
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 50, 456, 422, { title: '5A.13:  S^{-1}TS has the same eigenvalues as T', color: K.T });
        tx(ctx, 'T', PT.x + PT.w / 2, 92, { size: 15, color: K.T });
        tx(ctx, 'S^{-1}TS', PS.x + PS.w / 2, 92, { size: 15, color: K.T });
        [PT, PS].forEach(P => P.draw(ctx));
        // eigenlines: T has the axes, S^{-1}TS has the x-axis and y = -x
        clipP(ctx, PT, () => {
          seg(ctx, PT.X(-1.4), PT.Y(0), PT.X(1.6), PT.Y(0), K.e, { width: 2.2 });
          seg(ctx, PT.X(0), PT.Y(-0.7), PT.X(0), PT.Y(1.5), K.e, { width: 2.2 });
        });
        clipP(ctx, PS, () => {
          seg(ctx, PS.X(-1.4), PS.Y(0), PS.X(1.6), PS.Y(0), K.e, { width: 2.2 });
          seg(ctx, PS.X(-1.6), PS.Y(1.6), PS.X(0.7), PS.Y(-0.7), K.e, { width: 2.2 });
        });
        tx(ctx, 'λ = 2', PT.X(1.55), PT.Y(0) + 15, { size: 13.5, color: K.e, align: 'right' });
        tx(ctx, 'λ = 2', PS.X(1.55), PS.Y(0) + 15, { size: 13.5, color: K.e, align: 'right' });
        const oT = [PT.X(0), PT.Y(0)], oS = [PS.X(0), PS.Y(0)];
        fade(ctx, 0.35 + 0.65 * p.fw, () => {
          vec(ctx, ...oT, PT.X(0), PT.Y(1.2), K.v, { width: 3 });
          tx(ctx, 'v', PT.X(0) + 8, PT.Y(1.2) + 4, { size: 15, color: K.v, align: 'left' });
          vec(ctx, ...oT, PT.X(0), PT.Y(0.6), K.w, { width: 3.4, head: 8 });
          tx(ctx, 'Tv = v/2', PT.X(0) + 8, PT.Y(0.6) + 4, { size: 13.5, color: K.w, align: 'left' });
          vec(ctx, ...oS, PS.X(-1.2), PS.Y(1.2), K.v, { width: 3 });
          tx(ctx, p.bk > 0.5 ? 'w = S^{-1}v' : 'S^{-1}v', PS.X(-1.2) + 12, PS.Y(1.2) - 2, { size: 14, color: K.v, align: 'left' });
          vec(ctx, ...oS, PS.X(-0.6), PS.Y(0.6), K.w, { width: 3.4, head: 8 });
          tx(ctx, 'λ = 1/2', PS.X(-1.35), PS.Y(-0.45), { size: 13.5, color: K.e, align: 'left' });
          tx(ctx, 'λ = 1/2', PT.X(0) + 6, PT.Y(-0.5), { size: 13.5, color: K.e, align: 'left' });
        });
        fade(ctx, p.fw, () => bow(ctx, PT.X(0) + 6, PT.Y(1.2) - 2, PS.X(-1.2) - 6, PS.Y(1.2) - 2, K.T, { bend: -20, u: p.fw, label: 'S^{-1}' }));
        fade(ctx, p.bk, () => bow(ctx, PS.X(-1.2) - 6, PS.Y(1.2) + 8, PT.X(0) + 8, PT.Y(1.2) + 10, K.T, { bend: -18, u: p.bk }));
        fade(ctx, p.bk, () => tx(ctx, 'S', (PT.X(0) + PS.X(-1.2)) / 2, PT.Y(1.2) + 10, { size: 15, color: K.T }));
        // the matrices
        const my = 290;
        tx(ctx, 'M(T)', 540, my, { size: 14, color: K.T });
        matrix(ctx, 508, my + 12, [['2', '0'], ['0', '0.5']], { cw: 34, ch: 24, size: 14 });
        tx(ctx, 'S', 645, my, { size: 14, color: K.T });
        matrix(ctx, 611, my + 12, [['1', '1'], ['0', '1']], { cw: 34, ch: 24, size: 14 });
        tx(ctx, 'M(S^{-1}TS)', 790, my, { size: 14, color: K.T });
        matrix(ctx, 752, my + 12, [['2', '1.5'], ['0', '0.5']], { cw: 40, ch: 24, size: 14 });
        line(ctx, 'eig(T) = {2, 1/2} = eig(S^{-1}TS)', 708, 374, K.e);
        const cx = 708;
        fade(ctx, 1 - p.fw, () => {
          line(ctx, 'S invertible: v ≠ 0  ⇔  S^{-1}v ≠ 0', cx, 404, K.v);
          line(ctx, 'v = (0, 1.2),  S^{-1}v = (-1.2, 1.2)', cx, 430, C.GREY_A);
        });
        fade(ctx, p.fw * (1 - p.bk), () => {
          line(ctx, '(S^{-1}TS)(S^{-1}v) = S^{-1}Tv = λS^{-1}v', cx, 404, K.w, { font: 'math', size: 14 });
          line(ctx, 'here λ = 1/2:  (-1.2, 1.2) ↦ (-0.6, 0.6)', cx, 430, C.GREY_A);
          line(ctx, 'every eigenvalue of T is one of S^{-1}TS', cx, 454, K.e);
        });
        fade(ctx, p.bk, () => {
          line(ctx, '(S^{-1}TS)w = λw  ⇒  T(Sw) = λSw', cx, 404, K.w, { font: 'math', size: 14 });
          line(ctx, 'Sw ≠ 0 because w ≠ 0', cx, 430, C.GREY_A);
          line(ctx, 'w ↦ Sw pairs the eigenvectors for each λ', cx, 454, K.e);
        });
      });
    }, { eA: 1, eB: 0, dl: 0, disk: 0, fw: 0, bk: 0 });
    const n = F.note(s, 'Collect all eigenvalues of T that differ from α into finite set E = {μ in eig(T) : μ ≠ α}.');
    s.step('5A.11 By Theorem 5.12, T on finite-dimensional V has only finitely many distinct eigenvalues (at most dim V).', t => {
      F.say(t, n, 'Collect all eigenvalues of T that differ from α into finite set E = {μ in eig(T) : μ ≠ α}.');
    });
    s.step('5A.11 Choice of δ &gt; 0: if E is empty, set δ = 1; if E is nonempty, set δ = min{|α − μ| : μ ∈ E}.', t => {
      t.to(L, { dl: 1 }, { dur: 1.2 });
      F.say(t, n, '(Minimum of a finite set of strictly positive real numbers is strictly positive, so δ > 0.)');
    });
    s.step('5A.11 Now take any λ ∈ F with 0 &lt; |α − λ| &lt; δ: first λ ≠ α because |α − λ| &gt; 0.', t => {
      t.to(L, { disk: 1 }, { dur: 1.1 });
      F.say(t, n, 'Second λ ∉ E (since |α − λ| < δ ≤ |α − μ| for μ ∈ E), so T − λ I is invertible.');
    });
    s.step('5A.13(b) Bijection of eigenvectors: S invertible implies v ≠ 0 iff S<sup>−1</sup>v ≠ 0 (and w ≠ 0 iff Sw ≠ 0).', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { fw: 1 }, { dur: 1.2 });
      F.say(t, n, 'If Tv = λ v, then (S^{−1}TS)(S^{−1}v) = S^{−1}(Tv) = S^{−1}(λ v) = λ S^{−1}v.');
    });
    s.step('5A.13(a)-(b) Conversely if (S<sup>−1</sup>TS)w = λ w (w ≠ 0), applying S gives T(Sw) = λ Sw with Sw ≠ 0.', t => {
      t.to(L, { bk: 1 }, { dur: 1.2 });
      F.say(t, n, 'So eig(T) = eig(S^{−1}TS), and w is a λ-eigenvector of S^{−1}TS iff Sw is a λ-eigenvector of T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 5A.14-5A.15
  (function () {
    if (!document.getElementById('s-5a14-5a15-r4-no-eigs-and-dual')) return;
    const s = new Scene('#s-5a14-5a15-r4-no-eigs-and-dual');
    F.title(s, "Exercises 5A.14-5A.15: an operator on R^{4} with no eigenvalues, and eig(T) = eig(T′)");
    const P1 = plane({ x: 40, y: 104, w: 196, h: 180, xr: [-1.6, 1.6], yr: [-1.5, 1.5] });
    const P2 = plane({ x: 252, y: 104, w: 196, h: 180, xr: [-1.6, 1.6], yr: [-1.5, 1.5] });
    // v = (1.2, 0.5, 0.4, -1), Tv = (-0.5, 1.2, 1, 0.4), T^2 v = -v
    const parts = [[P1, [1.2, 0.5]], [P2, [0.4, -1.0]]];
    const L = F.layer(s, (ctx, p) => {
      // ---- 5A.14
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 440, 422, { title: '5A.14:  a 90° turn in two planes of R^{4}', color: K.bad });
        tx(ctx, 'x_{1}x_{2}-plane', P1.x + P1.w / 2, 92, { size: 14, color: C.GREY_B });
        tx(ctx, 'x_{3}x_{4}-plane', P2.x + P2.w / 2, 92, { size: 14, color: C.GREY_B });
        parts.forEach(([P, [a, b]]) => {
          P.draw(ctx);
          const o = [P.X(0), P.Y(0)], ang = Math.atan2(b, a), rr = 26;
          vec(ctx, ...o, P.X(a), P.Y(b), K.v, { width: 3 });
          vec(ctx, ...o, P.X(-b), P.Y(a), K.w, { width: 3, u: 0.35 + 0.65 * p.rot });
          ctx.save(); ctx.strokeStyle = K.T; ctx.lineWidth = 2;
          ctx.beginPath(); ctx.arc(...o, rr, -ang, -ang - Math.PI / 2 * p.rot, true); ctx.stroke();
          ctx.globalAlpha *= p.sq; ctx.strokeStyle = K.bad; ctx.beginPath(); ctx.arc(...o, rr + 10, -ang, -ang - Math.PI * p.sq, true); ctx.stroke();
          ctx.restore();
          fade(ctx, p.sq, () => vec(ctx, ...o, P.X(-a), P.Y(-b), K.bad, { width: 3, u: p.sq }));
        });
        tx(ctx, 'v', P1.X(1.2) + 6, P1.Y(0.5) - 8, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'Tv', P1.X(-0.5) - 6, P1.Y(1.2) + 2, { size: 15, color: K.w, align: 'right' });
        tx(ctx, 'v', P2.X(0.4) + 8, P2.Y(-1.0) + 4, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'Tv', P2.X(1.0) + 6, P2.Y(0.4) - 8, { size: 15, color: K.w, align: 'left' });
        fade(ctx, p.sq, () => {
          tx(ctx, 'T^{2}v', P1.X(-1.2) - 2, P1.Y(-0.5) + 18, { size: 14.5, color: K.bad });
          tx(ctx, 'T^{2}v', P2.X(-0.4) - 8, P2.Y(1.0) - 4, { size: 14.5, color: K.bad, align: 'right' });
        });
        // coordinates
        const sx = 132, cw = 58, gap = 6;
        tx(ctx, 'v', sx - 10, 315, { size: 15, color: K.v, align: 'right' });
        slots(ctx, sx, 300, ['1.2', '0.5', '0.4', '-1'], { color: K.v, cw, gap, ch: 30, size: 14.5 });
        tx(ctx, 'Tv', sx - 10, 351, { size: 15, color: K.w, align: 'right' });
        slots(ctx, sx, 336, ['-0.5', '1.2', '1', '0.4'], { color: K.w, cw, gap, ch: 30, size: 14.5 });
        fade(ctx, p.sq, () => {
          tx(ctx, 'T^{2}v', sx - 10, 387, { size: 15, color: K.bad, align: 'right' });
          slots(ctx, sx, 372, ['-1.2', '-0.5', '-0.4', '1'], { color: K.bad, cw, gap, ch: 30, size: 14.5 });
        });
        fade(ctx, 1 - p.sq, () => {
          line(ctx, 'T(x_{1}, x_{2}, x_{3}, x_{4}) = (-x_{2}, x_{1}, -x_{4}, x_{3})', 244, 396, C.GREY_A, { font: 'math', size: 14 });
          line(ctx, 'on R^{1} and R^{3} every operator has an eigenvalue (5.34)', 244, 424, K.bad);
          line(ctx, 'so try even dimension: R^{4} = R^{2} ⊕ R^{2}', 244, 450, C.GREY_A);
        });
        fade(ctx, p.sq, () => {
          line(ctx, 'two quarter turns: T^{2}v = -v, so T^{2} = -I', 244, 424, K.bad);
          line(ctx, 'Tv = λv  ⇒  -v = λ^{2}v  ⇒  λ^{2} = -1: no λ in R', 244, 450, K.e, { font: 'math', size: 14 });
        });
      });
      // ---- 5A.15
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 50, 456, 422, { title: "5A.15:  T and its dual T′ have the same eigenvalues", color: K.phi });
        // (I_V)' = I_{V'}: phi o I_V = phi
        fade(ctx, 0.45 + 0.55 * p.id * (1 - 0.5 * p.inj), () => {
          const y = 100, xs = [560, 700, 840];
          ['V', 'V', 'F'].forEach((h, i) => tx(ctx, h, xs[i], y, { size: 17, color: i === 2 ? K.s : K.v, bold: true }));
          vec(ctx, xs[0] + 14, y, xs[1] - 14, y, K.T, { width: 2.2, head: 8 });
          tx(ctx, 'I_{V}', (xs[0] + xs[1]) / 2, y - 14, { size: 14, color: K.T });
          vec(ctx, xs[1] + 14, y, xs[2] - 14, y, K.phi, { width: 2.2, head: 8 });
          tx(ctx, 'φ', (xs[1] + xs[2]) / 2, y - 14, { size: 15, color: K.phi });
          bow(ctx, xs[0] + 6, y + 12, xs[2] - 6, y + 12, K.phi, { bend: -22, width: 1.8, head: 8 });
          tx(ctx, '(I_{V})′(φ) = φ ∘ I_{V} = φ', 700, 150, { size: 14, color: K.phi });
          line(ctx, "so (I_{V})′ = I_{V′}, and by 3.120: (T - λI_{V})′ = T′ - λI_{V′}", 708, 176, C.GREY_A);
        });
        // example: T = [[2, 1], [0, 3]], lambda = 2
        fade(ctx, 0.45 + 0.55 * p.inj * (1 - 0.4 * p.ch), () => {
          line(ctx, 'example: M(T) = [2 1; 0 3] and M(T′) = M(T)^{t} (3.132)', 708, 198, C.GREY_B, { size: 13 });
          tx(ctx, 'M(T - 2I)', 574, 222, { size: 14, color: K.T });
          matrix(ctx, 540, 232, [['0', '1'], ['0', '1']], { cw: 34, ch: 24, size: 15,
            bg: (r, c) => (p.inj > 0.5 && c === 0 ? K.bad : null) });
          tx(ctx, 'M(T′ - 2I)', 822, 222, { size: 14, color: K.phi });
          matrix(ctx, 788, 232, [['0', '0'], ['1', '1']], { cw: 34, ch: 24, size: 15,
            bg: (r, c) => (p.inj > 0.5 && r === 0 ? K.bad : null) });
          fade(ctx, p.inj, () => {
            line(ctx, '(1, 0) ↦ 0: not injective', 574, 298, K.bad, { size: 13 });
            line(ctx, 'row 1 is 0: range ≠ F^{2}', 822, 298, K.bad, { size: 13 });
          });
        });
        // the chain of equivalences
        const bx = [498, 738], by = [324, 410], bw = 184, bh = 36;
        const A = [p.ch, p.inj, p.inj, p.ch];
        chip(ctx, bx[0], by[0], bw, bh, 'λ ∈ eig(T)', K.e, A[0]);
        chip(ctx, bx[1], by[0], bw, bh, 'T - λI_{V} not injective', K.bad, A[1]);
        chip(ctx, bx[1], by[1], bw, bh, 'T′ - λI_{V′} not surjective', K.phi, A[2]);
        chip(ctx, bx[0], by[1], bw, bh, 'λ ∈ eig(T′)', K.e, A[3]);
        const eqv = (x1, y1, x2, y2, lab, a, o = {}) => fade(ctx, 0.35 + 0.65 * a, () => {
          const col = a > 0.5 ? K.hi : C.GREY_B, xm = (x1 + x2) / 2, ym = (y1 + y2) / 2;
          if (x1 === x2) {
            vec(ctx, xm, ym, xm, y1 + 4, col, { width: 2, head: 8 });
            vec(ctx, xm, ym, xm, y2 - 4, col, { width: 2, head: 8 });
          } else tx(ctx, '⇔', xm, ym, { size: 20, color: col });
          tx(ctx, lab, (x1 + x2) / 2 + (o.dx || 0), (y1 + y2) / 2 + (o.dy || 0), { size: 13, font: 'sans', color: a > 0.5 ? K.hi : C.GREY_B, align: o.align || 'center' });
        });
        eqv(bx[0] + bw, by[0] + bh / 2, bx[1], by[0] + bh / 2, '5.7', p.ch, { dy: -18 });
        eqv(bx[1] + bw / 2, by[0] + bh, bx[1] + bw / 2, by[1], '3.131 and 3.120', p.inj, { dx: -18, align: 'right' });
        eqv(bx[1], by[1] + bh / 2, bx[0] + bw, by[1] + bh / 2, '5.7 on V′', p.ch, { dy: 24 });
        fade(ctx, p.ch, () => tx(ctx, 'dim V′ = dim V', bx[0] + bw / 2, by[0] + bh + 25, { size: 13.5, font: 'sans', color: C.GREY_B }));
      });
    }, { eA: 1, eB: 0, rot: 1, sq: 0, id: 0, inj: 0, ch: 0 });
    const n = F.note(s, 'Define T ∈ L(R^{4}) by T(x_{1}, x_{2}, x_{3}, x_{4}) = (−x_{2}, x_{1}, −x_{4}, x_{3}).');
    s.step('5A.14 Why even dimension 4 matters: Theorem 5.34 forbids eigenvalue-free operators on odd-dimensional real spaces, so an example needs even dimension.', t => {
      F.say(t, n, 'Define T ∈ L(R^{4}) by T(x_{1}, x_{2}, x_{3}, x_{4}) = (−x_{2}, x_{1}, −x_{4}, x_{3}).');
    });
    s.step('5A.14 Cleanest proof T has no real eigenvalues: compute T<sup>2</sup>(x<sub>1</sub>, x<sub>2</sub>, x<sub>3</sub>, x<sub>4</sub>) = (−x<sub>1</sub>, −x<sub>2</sub>, −x<sub>3</sub>, −x<sub>4</sub>), so T<sup>2</sup> = −I.', t => {
      t.to(L, { sq: 1 }, { dur: 1.4 });
      F.say(t, n, 'If Tv = λ v (λ ∈ R, v ≠ 0), then −v = T^{2} v = λ^{2} v ⇒ λ^{2} = −1, impossible in R.');
    });
    s.step("5A.15 Dual of identity: for any φ ∈ V′, (I<sub>V</sub>)′(φ) = φ ∘ I<sub>V</sub> = φ = I<sub>V′</sub>(φ), so (I<sub>V</sub>)′ = I<sub>V′</sub>.", t => {
      t.to(L, { eA: 0, eB: 1, id: 1 }, { dur: 1.1 });
      F.say(t, n, "By 3.120(a)-(b), (T − λ I_{V})′ = T′ − λ I_{V′} ∈ L(V′).");
    });
    s.step("5A.15 Connect T − λ I<sub>V</sub> to (T − λ I<sub>V</sub>)′ using Section 3F Theorem 3.131 (with V finite-dimensional): an operator on V is injective iff its dual is surjective.", t => {
      t.to(L, { inj: 1 }, { dur: 1.1 });
      F.say(t, n, "T − λ I_{V} is not injective ⇔ (T − λ I_{V})′ = T′ − λ I_{V′} is not surjective.");
    });
    s.step("5A.15 Apply Theorem 5.7 on V (for b ⇔ a) and on finite-dimensional V′ (dim V′ = dim V, for c ⇔ a).", t => {
      t.to(L, { ch: 1 }, { dur: 1.1 });
      F.say(t, n, "λ in eig(T) ⇔ T − λ I_{V} not inj ⇔ T′ − λ I_{V′} not surj ⇔ λ in eig(T′).");
    });
    s.done();
  })();
})();
