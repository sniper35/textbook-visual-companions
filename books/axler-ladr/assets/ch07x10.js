/* Axler, Linear Algebra Done Right 4e, ch07x10 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, slots, matrix, fade, clamp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, polynomial orange, functional/adjoint maroon, residual red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI, H = Math.SQRT1_2, R3 = Math.sqrt(3), R5 = Math.sqrt(5), R10 = Math.sqrt(10);

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // A circle (stage units); o: { fill, fa, dash, width }.
  function circ(ctx, x, y, r, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * PI);
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The image of the unit circle under the 2 x 2 matrix M = [[a, b], [c, d]], drawn in plane P.
  function ell(ctx, P, M, color, o = {}) {
    ctx.save(); ctx.beginPath();
    for (let i = 0; i <= 160; i++) {
      const t = 2 * PI * i / 160, c = Math.cos(t), s = Math.sin(t);
      const X = P.X(M[0][0] * c + M[0][1] * s), Y = P.Y(M[1][0] * c + M[1][1] * s);
      if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y);
    }
    ctx.closePath();
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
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
  // An outlined box (for highlighting matrix cells or slots).
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []);
    ctx.strokeRect(x, y, w, h); ctx.restore();
  }
  // A horizontal bar of length v at scale k, starting at x.
  function bar(ctx, x, y, v, k, color, h = 14) {
    if (v <= 0.002) return;
    ctx.save(); ctx.globalAlpha *= 0.85; ctx.fillStyle = color; ctx.fillRect(x, y - h / 2, v * k, h); ctx.restore();
  }
  // The graph of f over [a, b] in plane P, drawn up to fraction u of its length.
  function curve(ctx, P, f, a, b, color, o = {}) {
    const u = o.u ?? 1;
    if (u <= 0.002) return;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.6; ctx.setLineDash(o.dash || []); ctx.beginPath();
    const n = 120;
    for (let i = 0; i <= n; i++) {
      const x = a + (b - a) * u * i / n, X = P.X(x), Y = P.Y(f(x));
      if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y);
    }
    ctx.stroke(); ctx.restore();
  }
  // A thin circular arc of radius r (stage units) from stage angle a0 to a1, with an arrowhead at a1.
  function arcArrow(ctx, x, y, r, a0, a1, color, o = {}) {
    if (Math.abs(a1 - a0) < 0.02) return;
    ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || [4, 3]);
    ctx.beginPath(); ctx.arc(x, y, r, a0, a1, a1 < a0); ctx.stroke(); ctx.setLineDash([]);
    const ex = x + r * Math.cos(a1), ey = y + r * Math.sin(a1), tang = a1 + (a1 < a0 ? -PI / 2 : PI / 2);
    ctx.beginPath(); ctx.moveTo(ex, ey);
    ctx.lineTo(ex - 8 * Math.cos(tang - 0.45), ey - 8 * Math.sin(tang - 0.45));
    ctx.lineTo(ex - 8 * Math.cos(tang + 0.45), ey - 8 * Math.sin(tang + 0.45));
    ctx.closePath(); ctx.fill(); ctx.restore();
  }
  const f2 = x => (Math.abs(x) < 0.005 ? 0 : x).toFixed(2);

  // ---------------------------------------------------------------- Scene 1: 7E.1-7E.3
  (function () {
    if (!document.getElementById('s-7e1-7e3-zero-schmidt-pairs-and-nilpotent-sv')) return;
    const s = new Scene('#s-7e1-7e3-zero-schmidt-pairs-and-nilpotent-sv');
    F.title(s, 'Exercises 7E.1-7E.3: the zero test, a Schmidt pair Tv = sw, T^{*}w = sv, and a nilpotent T');
    // 7E.1: the family T_t = t diag(2, 1) shrinking to 0; its singular values are 2t and t.
    const PA = plane({ x: 32, y: 80, w: 250, h: 190, xr: [-2.6, 2.6], yr: [-1.9, 1.9] });
    // 7E.2: T = (1/√5)[[3, 0], [4, 5]] has s = 3 with v = (1, 1)/√2, w = (1, 3)/√10.
    const PV = plane({ x: 310, y: 84, w: 160, h: 160, xr: [-0.6, 3.1], yr: [-0.6, 3.1] });
    const PW = plane({ x: 502, y: 84, w: 160, h: 160, xr: [-0.6, 3.1], yr: [-0.6, 3.1] });
    // 7E.3: T(z_1, z_2) = (0, 5z_1), drawn on the real slice R^2 of C^2.
    const PC = plane({ x: 690, y: 78, w: 238, h: 234, xr: [-2.4, 2.4], yr: [-5.4, 5.4] });
    const v = [H, H], w = [1 / R10, 3 / R10];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7E.1
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 22, 50, 270, 422, { title: '7E.1  T = 0 ⇔ every s_{k} = 0', color: K.v });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)], t = 1 - p.z;
        circ(ctx, ...A(0, 0), PA.k, K.v, { dash: [5, 4], width: 1.6 });
        ell(ctx, PA, [[2 * t, 0], [0, t]], K.w, { fill: K.w, fa: 0.14 });
        if (t > 0.04) {
          vec(ctx, ...A(0, 0), ...A(2 * t, 0), K.s, { width: 2.4, head: 8 });
          vec(ctx, ...A(0, 0), ...A(0, t), K.s, { width: 2.4, head: 8 });
        }
        tx(ctx, 'unit circle', ...A(-1.55, 1.45), { size: 13.5, color: K.v });
        tx(ctx, 'T_{t}(unit circle)', ...A(1.6, -1.55), { size: 13.5, color: K.w });
        fade(ctx, clamp(p.z * 4 - 3), () => {
          circ(ctx, ...A(0, 0), 7, K.hi, { width: 2.4 });
          tx(ctx, 'range T = {0}', A(0, 0)[0] + 12, A(0, 0)[1] - 14, { size: 14, color: K.hi, align: 'left' });
        });
        tx(ctx, 'T_{t} = t diag(2, 1),  t = ' + t.toFixed(2), 157, 296, { size: 14, color: K.T });
        tx(ctx, 's_{1}', 52, 324, { size: 14, color: K.s, align: 'right' });
        bar(ctx, 60, 324, 2 * t, 60, K.s);
        tx(ctx, f2(2 * t), 66 + 120 * t, 324, { size: 13.5, color: K.s, align: 'left' });
        tx(ctx, 's_{2}', 52, 350, { size: 14, color: K.s, align: 'right' });
        bar(ctx, 60, 350, t, 60, K.s);
        tx(ctx, f2(t), 66 + 60 * t, 350, { size: 13.5, color: K.s, align: 'left' });
        tx(ctx, 's_{k} ≥ 0, and by 7.68(b)', 157, 384, { size: 13.5, color: C.GREY_A });
        tx(ctx, '#{k : s_{k} > 0} = dim range T', 157, 406, { size: 14, color: K.s });
        fade(ctx, 0.3 + 0.7 * clamp(p.z * 2 - 1), () => {
          tx(ctx, 'all s_{k} = 0 ⇔ dim range T = 0', 157, 432, { size: 13.5, color: K.hi });
          tx(ctx, '⇔ range T = {0} ⇔ T = 0', 157, 454, { size: 14, color: K.hi, bold: true });
        });
      });
      // ---- 7E.2
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 300, 50, 372, 422, { title: '7E.2  Schmidt pair:  Tv = sw,  T^{*}w = sv', color: K.e });
        PV.draw(ctx); PW.draw(ctx);
        const V = (x, y) => [PV.X(x), PV.Y(y)], W = (x, y) => [PW.X(x), PW.Y(y)];
        tx(ctx, 'V', PV.X(2.85), PV.Y(-0.38), { size: 15, color: K.v, bold: true });
        tx(ctx, 'W', PW.X(2.85), PW.Y(-0.38), { size: 15, color: K.w, bold: true });
        vec(ctx, 472, 140, 500, 140, K.T, { width: 2.4, head: 8 });
        tx(ctx, 'T', 486, 126, { size: 15, color: K.T });
        fade(ctx, 0.25 + 0.75 * p.fw, () => {
          vec(ctx, 500, 196, 472, 196, K.phi, { width: 2.4, head: 8 });
          tx(ctx, 'T^{*}', 486, 214, { size: 15, color: K.phi });
        });
        fade(ctx, p.cv, () => {
          line(ctx, PV, 1, 1, K.U, { width: 6 });
          tx(ctx, 'E(9, T^{*}T)', V(-0.45, 2.8)[0], V(-0.45, 2.8)[1], { size: 13.5, color: K.U, align: 'left' });
        });
        clipP(ctx, PV, () => circ(ctx, ...V(0, 0), PV.k, C.GREY_C, { dash: [4, 4], width: 1.2 }));
        clipP(ctx, PW, () => circ(ctx, ...W(0, 0), PW.k, C.GREY_C, { dash: [4, 4], width: 1.2 }));
        vec(ctx, ...V(0, 0), ...V(...v), K.v, { width: 3.4 });
        tx(ctx, 'v', V(...v)[0] + 10, V(...v)[1] + 8, { size: 15, color: K.v, align: 'left' });
        vec(ctx, ...W(0, 0), ...W(3 * w[0], 3 * w[1]), K.w, { width: 2.4, head: 9 });
        tx(ctx, 'Tv = 3w', W(3 * w[0], 3 * w[1])[0] + 8, W(3 * w[0], 3 * w[1])[1] + 8, { size: 14, color: K.w, align: 'left' });
        fade(ctx, p.fw, () => {
          vec(ctx, ...W(0, 0), ...W(...w), K.w, { width: 3.6 });
          tx(ctx, 'w', W(...w)[0] - 8, W(...w)[1] + 2, { size: 15, color: K.w, align: 'right' });
          vec(ctx, ...V(0, 0), ...V(3 * v[0], 3 * v[1]), K.phi, { width: 2.4, head: 9 });
          tx(ctx, 'T^{*}w = 3v', V(3 * v[0], 3 * v[1])[0] - 4, V(3 * v[0], 3 * v[1])[1] + 22, { size: 14, color: K.phi, align: 'left' });
        });
        tx(ctx, 'T = (1/√5)[[3, 0], [4, 5]],   s = 3', 486, 276, { size: 14, color: K.T });
        tx(ctx, 'v = (1, 1)/√2,   Tv = (3, 9)/√10', 486, 300, { size: 14, color: K.v });
        fade(ctx, 0.2 + 0.8 * p.fw, () => {
          tx(ctx, 'w = (1/s)Tv = (1, 3)/√10, so Tv = 3w', 486, 324, { size: 14, color: K.w });
          tx(ctx, 'T^{*}w = (1/s)T^{*}Tv = (3, 3)/√2 = 3v', 486, 348, { size: 14, color: K.phi });
          tx(ctx, 'w ≠ 0, since T^{*}w = 3v ≠ 0', 486, 372, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, 0.2 + 0.8 * p.cv, () => {
          tx(ctx, 'T^{*}Tv = T^{*}(3w) = 3T^{*}w = 9v', 486, 404, { size: 14, color: K.hi });
          tx(ctx, 'v ≠ 0, so 9 = s^{2} is an eigenvalue of T^{*}T', 486, 428, { size: 13.5, color: K.e });
          tx(ctx, 'and s = 3 is a singular value of T', 486, 450, { size: 13.5, color: K.s });
        });
      });
      // ---- 7E.3
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 680, 50, 258, 422, { title: '7E.3  T(z_{1}, z_{2}) = (0, 5z_{1})', color: K.T });
        PC.draw(ctx);
        const A = (x, y) => [PC.X(x), PC.Y(y)];
        ctx.save(); ctx.globalAlpha *= 0.35; seg(ctx, ...A(0, -5), ...A(0, 5), K.w, { width: 9 }); ctx.restore();
        circ(ctx, ...A(0, 0), PC.k, K.v, { dash: [4, 3], width: 1.5 });
        vec(ctx, ...A(0, 0), ...A(0, 5), K.T, { width: 2.6, head: 9 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 3 });
        tx(ctx, 'e_{1}', A(1, 0)[0] + 6, A(1, 0)[1] - 10, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', A(0, 1)[0] - 8, A(0, 1)[1] + 2, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'Te_{1} = 5e_{2}', A(0, 5)[0] + 10, A(0, 5)[1] + 8, { size: 14, color: K.T, align: 'left' });
        tx(ctx, 'Te_{2} = 0', A(0, 0)[0] + 12, A(0, -0.9)[1] + 6, { size: 13.5, color: K.bad, align: 'left' });
        tx(ctx, 'range T = null T', A(0, -3)[0] + 10, A(0, -3)[1], { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, '= span(e_{2})', A(0, -3)[0] + 10, A(0, -3)[1] + 18, { size: 13.5, color: K.w, align: 'left' });
        fade(ctx, p.ts, () => {
          tx(ctx, 's_{1} = 5', A(0, 4)[0] - 10, A(0, 4)[1], { size: 14, color: K.s, align: 'right', bold: true });
          tx(ctx, 's_{2} = 0', A(-1.15, 0)[0], A(0, 0)[1] + 16, { size: 14, color: K.s, bold: true, align: 'right' });
        });
        tx(ctx, 'real slice R^{2} of C^{2}', 809, 324, { size: 13, color: C.GREY_C });
        tx(ctx, 'M(T) =', 752, 356, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 760, 338, [['0', '0'], ['5', '0']], { cw: 30, ch: 18, size: 14, color: (r, c) => (r === 1 && c === 0 ? K.T : C.GREY_B) });
        fade(ctx, 0.3 + 0.7 * p.nl, () => {
          tx(ctx, 'T^{2} = 0', 880, 356, { size: 14, color: K.e });
          tx(ctx, 'λ^{2} = 0, so eig(T) = {0}', 809, 432, { size: 14, color: K.e });
        });
        fade(ctx, p.ts, () => {
          tx(ctx, 'M(T^{*}T) =', 752, 398, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 760, 380, [['25', '0'], ['0', '0']], { cw: 30, ch: 18, size: 14, color: (r, c) => (r === c ? K.e : C.GREY_B) });
          tx(ctx, '√25, √0', 880, 398, { size: 14, color: K.s });
          tx(ctx, 'singular values 5, 0', 809, 456, { size: 14, color: K.s, bold: true });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, z: 0, fw: 0, cv: 0, nl: 0, ts: 0 });
    const n = F.note(s, 'By Theorem 7.68(b), (# positive singular values) = dim range T, which is 0 iff range T = {0} iff T = 0.');
    s.step('7E.1 Since singular values are ≥ 0, all singular values of T equal 0 iff T has no positive singular values.', t => {
      t.to(L, { z: 1 }, { dur: 1.8 });
      F.say(t, n, 'By Theorem 7.68(b), (# positive singular values) = dim range T, which is 0 iff range T = {0} iff T = 0.');
    });
    s.step('7E.2 (⇒): Assume s &gt; 0 is a singular value of T → s<sup>2</sup> &gt; 0 is an eigenvalue of T<sup>∗</sup> T → pick v ≠ 0 with T<sup>∗</sup> T v = s<sup>2</sup> v.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { fw: 1 }, { dur: 1.2 });
      F.say(t, n, 'Set w = (1/s) Tv in W; then Tv = s w, T^{∗} w = (1/s) T^{∗} Tv = (1/s)(s^{2} v) = s v, and w ≠ 0 since s v ≠ 0.');
    });
    s.step('7E.2 (⇐): Conversely, if v ≠ 0, w ≠ 0 satisfy Tv = s w and T<sup>∗</sup> w = s v (with s &gt; 0), apply T<sup>∗</sup> to the first equation:', t => {
      t.to(L, { cv: 1 }, { dur: 1 });
      F.say(t, n, 'T^{∗} T v = T^{∗}(s w) = s(T^{∗} w) = s(s v) = s^{2} v (with v ≠ 0) ⇒ s^{2} is an eigenvalue of T^{∗} T, so s is a singular value.');
    });
    s.step('7E.3 On C<sup>2</sup> (standard ONB), define T(z<sub>1</sub>, z<sub>2</sub>) = (0, 5 z<sub>1</sub>), so M(T) = [[0, 0], [5, 0]] and T<sup>2</sup> = 0.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { nl: 1 }, { dur: 0.8 });
      F.say(t, n, 'Since T^{2} = 0, any eigenvalue λ satisfies λ^{2} = 0 ⇒ λ = 0 (and T(0, 1) = 0, so 0 is an eigenvalue).');
    });
    s.step('7E.3 Compute T<sup>∗</sup> T: M(T<sup>∗</sup> T) = M(T)<sup>∗</sup> M(T) = [[0, 5], [0, 0]] [[0, 0], [5, 0]] = [[25, 0], [0, 0]].', t => {
      t.to(L, { ts: 1 }, { dur: 1 });
      F.say(t, n, 'Eigenvalues of T^{∗} T are 25 (dim 1) and 0 (dim 1), so the singular values of T are 5, 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7E.4-7E.5
  (function () {
    if (!document.getElementById('s-7e4-7e5-unit-sphere-interval-and-2x2-sv')) return;
    const s = new Scene('#s-7e4-7e5-unit-sphere-interval-and-2x2-sv');
    F.title(s, 'Exercises 7E.4-7E.5: T(x, y) = (-4y, x) maps the unit circle onto an ellipse with radii from 1 to 4');
    // T(x, y) = (-4y, x): T^*T = diag(1, 16), so e_1 = (0, 1) with s_1 = 4 and e_n = e_2 = (1, 0) with s_n = 1.
    const PA = plane({ x: 34, y: 82, w: 226, h: 226, xr: [-1.45, 1.45], yr: [-1.45, 1.45] });
    const PB = plane({ x: 292, y: 80, w: 376, h: 176, xr: [-4.6, 4.6], yr: [-2.15, 2.15] });
    const aStar = 0.35, thStar = Math.atan2(Math.sqrt(aStar), Math.sqrt(1 - aStar));   // 36.27 degrees
    const th0 = 2.2;
    const N1 = { x0: 312, y: 290, k: 74 };   // number line for ||Tv|| on [0, 4.5]
    const N2 = { x0: 312, y: 350, k: 20.8 }; // number line for ||Tv||^2 on [0, 16]
    const L = F.layer(s, (ctx, p) => {
      const th = p.th, cv = Math.cos(th), sv = Math.sin(th);
      const Tv = [-4 * sv, cv], nT = Math.hypot(...Tv);
      // ---- domain V
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 22, 50, 250, 422, { title: '7E.4  unit circle in V', color: K.v });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        circ(ctx, ...A(0, 0), PA.k, K.v, { dash: [5, 4], width: 1.6 });
        fade(ctx, p.va, () => {
          ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 5; ctx.globalAlpha *= 0.7;
          ctx.beginPath(); ctx.arc(...A(0, 0), PA.k, -PI / 2, 0); ctx.stroke(); ctx.restore();
          seg(ctx, ...A(cv, sv), ...A(cv, 0), C.GREY_C, { width: 1.3, dash: [3, 3] });
          seg(ctx, ...A(cv, sv), ...A(0, sv), C.GREY_C, { width: 1.3, dash: [3, 3] });
          tx(ctx, '√(1 - a)', A(cv / 2, 0)[0], A(0, 0)[1] + 16, { size: 13, color: K.v });
          tx(ctx, '√a', A(0, 0)[0] - 6, A(0, sv / 2)[1], { size: 13, color: K.v, align: 'right' });
        });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 2.4, head: 9 });
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 2.4, head: 9 });
        ra(ctx, ...A(0, 0), ...A(1, 0), ...A(0, 1), C.GREY_B, 9);
        tx(ctx, 'e_{n}', A(1, 0)[0] + 8, A(1, 0)[1] + 14, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'e_{1}', A(0, 1)[0] + 8, A(0, 1)[1] - 10, { size: 14, color: K.v, align: 'left' });
        vec(ctx, ...A(0, 0), ...A(cv, sv), K.hi, { width: 3.2 });
        dot(ctx, ...A(cv, sv), K.hi, 4);
        tx(ctx, 'v', A(cv * 1.18, sv * 1.18)[0], A(cv * 1.18, sv * 1.18)[1] + 5, { size: 15, color: K.hi });
        tx(ctx, 'e_{1} = (0, 1),  e_{n} = e_{2} = (1, 0)', 147, 330, { size: 13.5, color: K.v });
        tx(ctx, 'T^{*}Te_{1} = 16e_{1},  T^{*}Te_{2} = e_{2}', 147, 354, { size: 13.5, color: K.s });
        tx(ctx, '|⟨v, e_{1}⟩|^{2} + |⟨v, e_{2}⟩|^{2} = 1', 147, 378, { size: 14, color: K.v });
        fade(ctx, p.va, () => {
          tx(ctx, 'v = √(1 - a) e_{n} + √a e_{1}', 147, 406, { size: 14, color: K.hi });
          tx(ctx, 'a = 0.35:  v ≈ (0.81, 0.59)', 147, 430, { size: 14, color: K.hi });
          tx(ctx, '‖v‖^{2} = 0.65 + 0.35 = 1', 147, 454, { size: 14, color: K.v });
        });
      });
      // ---- codomain and the interval [s_n, s_1]
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 280, 50, 400, 422, { title: 'Tv in W:  T(unit circle) is an ellipse', color: K.w });
        PB.draw(ctx);
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        clipP(ctx, PB, () => {
          circ(ctx, ...B(0, 0), PB.k, K.s, { dash: [5, 4], width: 1.4 });
          circ(ctx, ...B(0, 0), 4 * PB.k, K.s, { dash: [5, 4], width: 1.4 });
        });
        tx(ctx, 'radius s_{n} = 1', ...B(1.05, 1.15), { size: 13, color: K.s, align: 'left' });
        tx(ctx, 'radius s_{1} = 4', ...B(3.15, 1.92), { size: 13, color: K.s, align: 'right' });
        ell(ctx, PB, [[0, -4], [1, 0]], K.w, { fill: K.w, fa: 0.12 });
        dot(ctx, ...B(-4, 0), K.T, 4.5);
        dot(ctx, ...B(0, 1), K.T, 4.5);
        tx(ctx, 'Te_{1}', B(-4, 0)[0] + 6, B(-4, 0)[1] - 13, { size: 13.5, color: K.T, align: 'left' });
        tx(ctx, 'Te_{2}', B(0, 1)[0] - 6, B(0, 1)[1] - 12, { size: 13.5, color: K.T, align: 'right' });
        fade(ctx, p.ts, () => {
          tx(ctx, '4', ...B(-2, -0.32), { size: 14, color: K.s, bold: true });
          tx(ctx, '1', B(0, 0.5)[0] + 9, B(0, 0.5)[1], { size: 14, color: K.s, bold: true });
        });
        vec(ctx, ...B(0, 0), ...B(...Tv), K.w, { width: 3 });
        tx(ctx, 'Tv', B(Tv[0] * 1.08, Tv[1] * 1.08)[0], B(Tv[0] * 1.08, Tv[1] * 1.08)[1] - 10, { size: 15, color: K.w });
        // number line for ||Tv||
        const X1 = u => N1.x0 + N1.k * u;
        ctx.save(); ctx.globalAlpha *= 0.3; ctx.fillStyle = K.s; ctx.fillRect(X1(1), N1.y - 6, X1(4) - X1(1), 12); ctx.restore();
        seg(ctx, X1(0), N1.y, X1(4.5), N1.y, C.GREY_C, { width: 1.4 });
        [0, 1, 2, 3, 4].forEach(u => { seg(ctx, X1(u), N1.y - 4, X1(u), N1.y + 4, C.GREY_C, { width: 1.3 }); tx(ctx, String(u), X1(u), N1.y + 16, { size: 13, color: C.GREY_B }); });
        tx(ctx, '[s_{n}, s_{1}]', X1(2.5), N1.y - 18, { size: 13.5, color: K.s });
        dot(ctx, X1(nT), N1.y, K.w, 6);
        tx(ctx, '‖Tv‖ = ' + nT.toFixed(2), X1(4.5) + 4, N1.y - 14, { size: 13.5, color: K.w, align: 'right' });
        fade(ctx, p.cm, () => {
          seg(ctx, X1(2.5), N1.y - 11, X1(2.5), N1.y + 11, K.hi, { width: 2.4 });
          tx(ctx, 'c', X1(2.5) + 7, N1.y + 16, { size: 14, color: K.hi, align: 'left' });
        });
        // number line for ||Tv||^2 and the split c^2 = (1 - a)s_n^2 + a s_1^2
        const X2 = u => N2.x0 + N2.k * u;
        fade(ctx, 0.35 + 0.65 * p.cm, () => {
          ctx.save(); ctx.globalAlpha *= 0.3; ctx.fillStyle = K.s; ctx.fillRect(X2(1), N2.y - 6, X2(16) - X2(1), 12); ctx.restore();
          seg(ctx, X2(0), N2.y, X2(16.6), N2.y, C.GREY_C, { width: 1.4 });
          [0, 1, 4, 9, 16].forEach(u => { seg(ctx, X2(u), N2.y - 4, X2(u), N2.y + 4, C.GREY_C, { width: 1.3 }); tx(ctx, String(u), X2(u), N2.y + 16, { size: 13, color: C.GREY_B }); });
          tx(ctx, '[s_{n}^{2}, s_{1}^{2}]', X2(12.5), N2.y - 18, { size: 13.5, color: K.s });
          dot(ctx, X2(nT * nT), N2.y, K.w, 5);
        });
        fade(ctx, p.cm, () => {
          seg(ctx, X2(6.25), N2.y - 11, X2(6.25), N2.y + 11, K.hi, { width: 2.4 });
          tx(ctx, 'c^{2} = 6.25', X2(6.25), N2.y - 18, { size: 13.5, color: K.hi });
          tx(ctx, 'a(16 - 1)', (X2(1) + X2(6.25)) / 2, N2.y + 30, { size: 13, color: K.hi });
        });
        tx(ctx, '‖Tv‖^{2} = ⟨T^{*}Tv, v⟩ = Σ s_{k}^{2}|⟨v, e_{k}⟩|^{2} ∈ [s_{n}^{2}, s_{1}^{2}]', 480, 408, { size: 13.5, color: K.s });
        fade(ctx, p.cm, () => {
          tx(ctx, 'c = 2.5:  c^{2} = 0.65·1 + 0.35·16 = 6.25', 480, 432, { size: 14, color: K.hi });
        });
        fade(ctx, p.va, () => {
          tx(ctx, '‖Tv‖^{2} = 0.65·1 + 0.35·16 = c^{2}, so ‖Tv‖ = c = 2.5', 480, 456, { size: 13.5, color: K.hi, bold: true });
        });
      });
      // ---- 7E.5
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 688, 50, 250, 422, { title: '7E.5  T(x, y) = (-4y, x)', color: K.T });
        const mx = 790;
        tx(ctx, 'M(T) =', mx - 8, 106, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, mx, 84, [['0', '-4'], ['1', '0']], { cw: 36, ch: 22, size: 14.5, color: () => K.T });
        fade(ctx, 0.3 + 0.7 * p.mt, () => {
          tx(ctx, 'M(T^{*}) =', mx - 8, 164, { size: 14.5, color: K.phi, align: 'right' });
          matrix(ctx, mx, 142, [['0', '1'], ['-4', '0']], { cw: 36, ch: 22, size: 14.5, color: () => K.phi });
          tx(ctx, 'M(T^{*}T) =', mx - 8, 222, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, mx, 200, [['1', '0'], ['0', '16']], { cw: 36, ch: 22, size: 14.5, color: (r, c) => (r === c ? K.e : C.GREY_B) });
          tx(ctx, 'T^{*}T(x, y) = (x, 16y)', 813, 268, { size: 14, color: K.T });
        });
        fade(ctx, p.ts, () => {
          tx(ctx, 'eigenvalues of T^{*}T:', 813, 302, { size: 13.5, color: C.GREY_A });
          tx(ctx, '16 on (0, 1),  1 on (1, 0)', 813, 324, { size: 14, color: K.e });
          tx(ctx, 'singular values 4, 1', 813, 352, { size: 15, color: K.s, bold: true });
          tx(ctx, '= the radii of the ellipse', 813, 374, { size: 13.5, color: K.s });
        });
        tx(ctx, 'T^{2} = -4I: eig(T) = ±2i', 813, 418, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'real slice R^{2} of C^{2}', 813, 444, { size: 13, color: C.GREY_C });
      });
    }, { th: th0, eA: 1, eC: 0, cm: 0, va: 0, mt: 0, ts: 0 });
    const n = F.note(s, 'For any unit v (sum |⟨v,e_{k}⟩|^{2} = 1): ‖Tv‖^{2} = ⟨T^{∗}Tv, v⟩ = Σ_{k=1}^{n} s_{k}^{2} |⟨v,e_{k}⟩|^{2}, which lies in [s_{n}^{2}, s_{1}^{2}].');
    s.step('7E.4 Let e<sub>1</sub>, …, e<sub>n</sub> be an ONB of V with T<sup>∗</sup> T e<sub>k</sub> = s<sub>k</sub><sup>2</sup> e<sub>k</sub> (s<sub>1</sub> ≥ ⋯ ≥ s<sub>n</sub> ≥ 0, as in the proof of 7.70).', t => {
      t.to(L, { th: th0 + 2 * PI }, { dur: 4, ease: 'linear' });
      F.say(t, n, 'For any unit v (sum |⟨v,e_{k}⟩|^{2} = 1): ‖Tv‖^{2} = ⟨T^{∗}Tv, v⟩ = Σ_{k=1}^{n} s_{k}^{2} |⟨v,e_{k}⟩|^{2}, which lies in [s_{n}^{2}, s_{1}^{2}].');
    });
    s.step('7E.4 Surjectivity onto [s<sub>n</sub>, s<sub>1</sub>]: if n = 1, s<sub>n</sub> = s<sub>1</sub> and v = e<sub>1</sub> gives ‖Te<sub>1</sub>‖ = s<sub>1</sub>.', t => {
      t.to(L, { cm: 1 }, { dur: 1 });
      F.say(t, n, 'If n ≥ 2, for any c in [s_{n}, s_{1}] we have c^{2} in [s_{n}^{2}, s_{1}^{2}]; write c^{2} = (1 − a) s_{n}^{2} + a s_{1}^{2} with a in [0, 1].');
    });
    s.step('7E.4 Set v = √(1 − a) e<sub>n</sub> + √(a) e<sub>1</sub>: since e<sub>n</sub> ⊥ e<sub>1</sub>, ‖v‖<sup>2</sup> = (1 − a) + a = 1.', t => {
      t.to(L, { th: 2 * PI + thStar }, { dur: 1.6 });
      t.to(L, { va: 1 }, { dur: 1 });
      F.say(t, n, 'And ‖Tv‖^{2} = ⟨T^{∗} T v, v⟩ = (1 − a) s_{n}^{2} + a s_{1}^{2} = c^{2} ⇒ ‖Tv‖ = c, so every c in [s_{n}, s_{1}] is attained.');
    });
    s.step('7E.5 For T ∈ L(C<sup>2</sup>) defined by T(x, y) = (−4y, x), the standard-ONB matrix is M(T) = [[0, −4], [1, 0]].', t => {
      t.to(L, { eA: 0, eC: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { mt: 1 }, { dur: 1 });
      F.say(t, n, 'Hence M(T^{∗}) = [[0, 1], [−4, 0]] and M(T^{∗} T) = [[0, 1], [−4, 0]] [[0, −4], [1, 0]] = [[1, 0], [0, 16]].');
    });
    s.step('7E.5 T<sup>∗</sup> T is diagonalized by standard ONB with eigenvalues 16 (dim 1) and 1 (dim 1):', t => {
      t.to(L, { eA: 0.6, ts: 1 }, { dur: 1 });
      F.say(t, n, 'Listing square roots in decreasing order (7.65) gives singular values 4, 1.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7E.6
  (function () {
    if (!document.getElementById('s-7e6-polynomial-differentiation-singular-values')) return;
    const s = new Scene('#s-7e6-polynomial-differentiation-singular-values');
    F.title(s, 'Exercise 7E.6: D shifts the Legendre ONB of P_{2}(R), so its singular values are 2√15, 2√3, 0');
    const e1 = () => 1, e2 = x => R3 * (2 * x - 1), e3 = x => R5 * (6 * x * x - 6 * x + 1);
    const d3 = x => R5 * (12 * x - 6);
    const col = [C.BLUE, C.ORANGE, C.MAROON_A];
    const PA = plane({ x: 62, y: 84, w: 236, h: 236, xr: [0, 1], yr: [-2.1, 2.5], equal: false, grid: false });
    const PB = plane({ x: 370, y: 84, w: 236, h: 236, xr: [0, 1], yr: [-14.5, 14.5], equal: false, grid: false });
    function axes(ctx, P, yt, ylab) {
      seg(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), C.GREY_C, { width: 1.3 });
      seg(ctx, P.x, P.y, P.x, P.y + P.h, C.GREY_C, { width: 1.3 });
      [0.5, 1].forEach(u => { seg(ctx, P.X(u), P.Y(0) - 4, P.X(u), P.Y(0) + 4, C.GREY_C, { width: 1.3 }); tx(ctx, String(u), P.X(u), P.Y(0) + 15, { size: 13, color: C.GREY_B }); });
      yt.forEach(([u, lab]) => { seg(ctx, P.x - 4, P.Y(u), P.x + 4, P.Y(u), C.GREY_C, { width: 1.3 }); tx(ctx, lab, P.x - 8, P.Y(u), { size: 13, color: C.GREY_B, align: 'right' }); });
      tx(ctx, 'x', P.x + P.w + 4, P.Y(0) - 12, { size: 14, color: C.GREY_B, align: 'right' });
      if (ylab) tx(ctx, ylab, P.x + 8, P.y + 6, { size: 13.5, color: C.GREY_B, align: 'left' });
    }
    const L = F.layer(s, (ctx, p) => {
      // ---- the ONB of Example 6.34
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 22, 50, 300, 422, { title: 'ONB of P_{2}(R),  ⟨p, q⟩ = ∫_{0}^{1} pq', color: K.p });
        axes(ctx, PA, [[-2, '-2'], [-1, '-1'], [1, '1'], [2, '2']]);
        curve(ctx, PA, e1, 0, 1, col[0], { width: 2.8 });
        curve(ctx, PA, e2, 0, 1, col[1], { width: 2.8 });
        curve(ctx, PA, e3, 0, 1, col[2], { width: 2.8 });
        tx(ctx, 'e_{1}', PA.X(0.5), PA.Y(1) - 12, { size: 15, color: col[0] });
        tx(ctx, 'e_{2}', PA.X(0.7) + 10, PA.Y(e2(0.7)) + 14, { size: 15, color: col[1], align: 'left' });
        tx(ctx, 'e_{3}', PA.X(0.08) + 8, PA.Y(e3(0.08)) - 2, { size: 15, color: col[2], align: 'left' });
        tx(ctx, 'e_{1}(x) = 1', 172, 352, { size: 14, color: col[0] });
        tx(ctx, 'e_{2}(x) = √3(2x - 1)', 172, 376, { size: 14, color: col[1] });
        tx(ctx, 'e_{3}(x) = √5(6x^{2} - 6x + 1)', 172, 400, { size: 14, color: col[2] });
        tx(ctx, 'Gram-Schmidt on 1, x, x^{2} (6.34)', 172, 430, { size: 13.5, color: C.GREY_A });
        tx(ctx, '⟨e_{j}, e_{k}⟩ = 0 for j ≠ k,  ‖e_{k}‖ = 1', 172, 454, { size: 13.5, color: K.s });
      });
      // ---- derivatives
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 330, 50, 300, 422, { title: 'D sends each e_{k} to a multiple of e_{k-1}', color: K.T });
        axes(ctx, PB, [[-6 * R5, '-6√5'], [2 * R3, '2√3'], [6 * R5, '6√5']]);
        curve(ctx, PB, x => 2 * R3 * e1(x), 0, 1, col[0], { width: 5, u: p.dv });
        curve(ctx, PB, d3, 0, 1, col[1], { width: 5, u: p.dv });
        curve(ctx, PB, x => 2 * R3, 0, 1, K.w, { width: 1.8, dash: [6, 4], u: clamp(p.dv * 2 - 1) });
        curve(ctx, PB, d3, 0, 1, K.w, { width: 1.8, dash: [6, 4], u: clamp(p.dv * 2 - 1) });
        fade(ctx, p.dv, () => {
          tx(ctx, 'De_{2} = 2√3 = 2√3 e_{1}', PB.X(0.05), PB.Y(2 * R3) - 14, { size: 13.5, color: col[0], align: 'left' });
          tx(ctx, 'De_{3} = √5(12x - 6)', PB.X(0.42), PB.Y(-9.5), { size: 13.5, color: col[1], align: 'left' });
          tx(ctx, '= 2√15 e_{2}', PB.X(0.42), PB.Y(-9.5) + 18, { size: 13.5, color: col[1], align: 'left' });
          tx(ctx, 'De_{1} = 0', PB.X(0.78), PB.Y(0) + 14, { size: 13.5, color: K.bad });
        });
        // the chain e_3 -> e_2 -> e_1 -> 0
        const cy = 400, xs = [368, 458, 548, 612];
        ['e_{3}', 'e_{2}', 'e_{1}'].forEach((lab, i) => tx(ctx, lab, xs[i], cy, { size: 16, color: col[2 - i], bold: true }));
        tx(ctx, '0', xs[3], cy, { size: 16, color: K.bad, bold: true });
        const g = p.dv;
        vec(ctx, xs[0] + 16, cy, xs[1] - 16, cy, K.T, { width: 2.2, head: 8, u: clamp(g * 3) });
        vec(ctx, xs[1] + 16, cy, xs[2] - 16, cy, K.T, { width: 2.2, head: 8, u: clamp(g * 3 - 1) });
        vec(ctx, xs[2] + 16, cy, xs[3] - 12, cy, K.T, { width: 2.2, head: 8, u: clamp(g * 3 - 2) });
        fade(ctx, clamp(g * 3), () => tx(ctx, '×2√15', (xs[0] + xs[1]) / 2, cy - 18, { size: 13.5, color: K.T }));
        fade(ctx, clamp(g * 3 - 1), () => tx(ctx, '×2√3', (xs[1] + xs[2]) / 2, cy - 18, { size: 13.5, color: K.T }));
        tx(ctx, 'D', 480, 360, { size: 15, color: K.T, bold: true });
        tx(ctx, 'dashed teal: De_{2} and De_{3}', 480, 436, { size: 13, color: K.w });
        tx(ctx, 'solid under them: 2√3 e_{1} and 2√15 e_{2}', 480, 456, { size: 13, color: C.GREY_A });
      });
      // ---- matrices and singular values
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 638, 50, 300, 422, { title: 'M(D) and M(D^{*}D) in e_{1}, e_{2}, e_{3}', color: K.T });
        const mx = 752;
        ['De_{1}', 'De_{2}', 'De_{3}'].forEach((h, i) => tx(ctx, h, mx + i * 52 + 26, 96, { size: 13, color: C.GREY_B }));
        tx(ctx, 'M(D) =', mx - 8, 144, { size: 14.5, color: K.T, align: 'right' });
        fade(ctx, 0.25 + 0.75 * p.mD, () => matrix(ctx, mx, 108, [['0', '2√3', '0'], ['0', '0', '2√15'], ['0', '0', '0']], {
          cw: 52, ch: 24, size: 14,
          color: (r, c) => (c === r + 1 ? K.T : C.GREY_C),
          bg: (r, c) => (c === r + 1 && p.mD > 0.5 ? K.T : null),
        }));
        fade(ctx, p.mD, () => tx(ctx, 'real entries, so M(D)^{*} = M(D)^{t}', 788, 200, { size: 13, color: C.GREY_A }));
        fade(ctx, p.mDD, () => {
          tx(ctx, 'M(D^{*}D) =', mx - 8, 252, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, mx, 216, [['0', '0', '0'], ['0', '12', '0'], ['0', '0', '60']], {
            cw: 52, ch: 24, size: 14, color: (r, c) => (r === c ? K.e : C.GREY_C),
          });
          tx(ctx, '(2√3)^{2} = 12,  (2√15)^{2} = 60', 788, 306, { size: 13.5, color: K.e });
        });
        fade(ctx, p.sv, () => {
          const rows = [['s_{1} = √60 = 2√15 ≈ 7.75', 2 * Math.sqrt(15)], ['s_{2} = √12 = 2√3 ≈ 3.46', 2 * R3], ['s_{3} = 0', 0]];
          rows.forEach(([lab, val], i) => {
            const y = 338 + i * 42;
            tx(ctx, lab, 660, y, { size: 14, color: K.s, align: 'left', bold: i === 0 });
            bar(ctx, 660, y + 17, val, 32 * p.sv, K.s, 10);
            if (val === 0) dot(ctx, 662, y + 17, K.s, 3);
          });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, dv: 0, mD: 0, mDD: 0, sv: 0 });
    const n = F.note(s, 'e_{1}(x) = 1,  e_{2}(x) = √(3)(2x − 1),  e_{3}(x) = √(5)(6x^{2} − 6x + 1).');
    s.step('7E.6 Recall Example 6.34 (Book p. 201): on P<sub>2</sub>(R) with ⟨p, q⟩ = ∫<sub>0</sub><sup>1</sup> p(x)q(x) dx, Gram-Schmidt applied to 1, x, x<sup>2</sup> gives the ONB', t => {
      F.say(t, n, 'e_{1}(x) = 1,  e_{2}(x) = √(3)(2x − 1),  e_{3}(x) = √(5)(6x^{2} − 6x + 1).');
    });
    s.step('7E.6 Differentiate each orthonormal basis polynomial directly:', t => {
      t.to(L, { eA: 0.4, eB: 1 }, { dur: 0.7 });
      t.to(L, { dv: 1 }, { dur: 2 });
      F.say(t, n, 'De_{1} = 0;  De_{2} = 2·√(3) = 2·√(3) e_{1};  De_{3} = √(5)(12x − 6) = 2·√(15) e_{2}.');
    });
    s.step('7E.6 Write M(D) in the orthonormal basis (e<sub>1</sub>, e<sub>2</sub>, e<sub>3</sub>):', t => {
      t.to(L, { eA: 0, eB: 0.4, eC: 1 }, { dur: 0.7 });
      t.to(L, { mD: 1 }, { dur: 1 });
      F.say(t, n, 'M(D) = [[0, 2·√(3), 0], [0, 0, 2·√(15)], [0, 0, 0]].');
    });
    s.step('7E.6 Because (e<sub>1</sub>, e<sub>2</sub>, e<sub>3</sub>) is an orthonormal basis of P<sub>2</sub>(R), Theorem 7.9 & 3.41 give M(D<sup>∗</sup> D) = M(D)<sup>∗</sup> M(D):', t => {
      t.to(L, { mDD: 1 }, { dur: 1 });
      F.say(t, n, 'M(D^{∗} D) = [[0,0,0],[2·rt3,0,0],[0,2·rt15,0]] M(D) = diag(0, 12, 60).');
    });
    s.step('7E.6 Read off eigenvalues of D<sup>∗</sup> D: 60 (dim 1), 12 (dim 1), and 0 (dim 1)', t => {
      t.to(L, { sv: 1 }, { dur: 1.2 });
      F.say(t, n, 'Taking square roots in decreasing order yields singular values √(60) = 2·√(15), √(12) = 2·√(3), and 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7E.7
  (function () {
    if (!document.getElementById('s-7e7-normal-singular-values-moduli')) return;
    const s = new Scene('#s-7e7-normal-singular-values-moduli');
    F.title(s, 'Exercise 7E.7: for self-adjoint or normal T, the singular values are the |λ_{k}| in decreasing order');
    // Left: self-adjoint T on R^2 with Te_1 = -3e_1 (e_1 at 30 degrees) and Te_2 = 2e_2 (e_2 at 120 degrees).
    const PA = plane({ x: 34, y: 80, w: 356, h: 262, xr: [-3.6, 3.6], yr: [-3.3, 3.3] });
    const c = Math.cos(PI / 6), sn = Math.sin(PI / 6), u1 = [c, sn], u2 = [-sn, c];
    const TM = [[-3 * c * c + 2 * sn * sn, (-3 - 2) * c * sn], [(-3 - 2) * c * sn, -3 * sn * sn + 2 * c * c]];
    // Right: normal T = diag(3i, -2, -2, 2) on C^4 in the standard ONB.
    const PB = plane({ x: 420, y: 82, w: 252, h: 252, xr: [-3.7, 3.7], yr: [-3.7, 3.7] });
    const lam = [[0, 3, '3i'], [-2, 0, '-2'], [2, 0, '2']];
    const L = F.layer(s, (ctx, p) => {
      // ---- self-adjoint T on R^2
      panel(ctx, 22, 50, 380, 422, { title: 'self-adjoint T on R^{2}:  λ = -3, 2', color: K.v });
      PA.draw(ctx);
      const A = (x, y) => [PA.X(x), PA.Y(y)];
      fade(ctx, 0.25 + 0.75 * p.es, () => {
        line(ctx, PA, ...u1, K.U, { width: 1.8 });
        line(ctx, PA, ...u2, K.U, { width: 1.8 });
      });
      fade(ctx, p.es, () => {
        tx(ctx, 'E(-3, T)', ...A(3.5, 2.6), { size: 13.5, color: K.U, align: 'right' });
        tx(ctx, 'E(2, T)', ...A(-1.55, 3.05), { size: 13.5, color: K.U, align: 'right' });
      });
      circ(ctx, ...A(0, 0), PA.k, K.v, { dash: [5, 4], width: 1.4 });
      ell(ctx, PA, TM, K.w, { fill: K.w, fa: 0.1 });
      vec(ctx, ...A(0, 0), ...A(-3 * u1[0], -3 * u1[1]), K.T, { width: 2.4, head: 9 });
      vec(ctx, ...A(0, 0), ...A(2 * u2[0], 2 * u2[1]), K.T, { width: 2.4, head: 9 });
      vec(ctx, ...A(0, 0), ...A(...u1), K.v, { width: 3.4 });
      vec(ctx, ...A(0, 0), ...A(...u2), K.v, { width: 3.4 });
      ra(ctx, ...A(0, 0), ...A(...u1), ...A(...u2), K.hi, 10);
      tx(ctx, 'e_{1}', A(...u1)[0] + 6, A(...u1)[1] + 12, { size: 15, color: K.v, align: 'left' });
      tx(ctx, 'e_{2}', A(...u2)[0] + 12, A(...u2)[1] + 4, { size: 15, color: K.v, align: 'left' });
      tx(ctx, 'Te_{1} = -3e_{1}', A(-3 * u1[0], -3 * u1[1])[0] + 10, A(-3 * u1[0], -3 * u1[1])[1] + 16, { size: 14, color: K.T, align: 'left' });
      tx(ctx, 'Te_{2} = 2e_{2}', A(2 * u2[0], 2 * u2[1])[0] + 10, A(2 * u2[0], 2 * u2[1])[1] - 4, { size: 14, color: K.T, align: 'left' });
      tx(ctx, 'T(unit circle)', ...A(1.6, -2.4), { size: 13.5, color: K.w });
      fade(ctx, p.so, () => {
        seg(ctx, ...A(0, 0), ...A(3 * u1[0], 3 * u1[1]), K.s, { width: 3.4 });
        seg(ctx, ...A(0, 0), ...A(-2 * u2[0], -2 * u2[1]), K.s, { width: 3.4 });
        tx(ctx, 's_{1} = |-3| = 3', ...A(1.55, 0.1), { size: 14, color: K.s, bold: true, align: 'left' });
        tx(ctx, 's_{2} = |2| = 2', A(-2 * u2[0], -2 * u2[1])[0] + 8, A(-2 * u2[0], -2 * u2[1])[1] + 6, { size: 14, color: K.s, bold: true, align: 'left' });
      });
      tx(ctx, 'ONB e_{1}, e_{2} of eigenvectors (7.29)', 212, 364, { size: 14, color: K.v });
      fade(ctx, p.cj, () => {
        tx(ctx, 'T^{*} = T:  T^{*}Te_{1} = 9e_{1},  T^{*}Te_{2} = 4e_{2}', 212, 392, { size: 14, color: K.phi });
      });
      fade(ctx, p.gp, () => tx(ctx, 'M(T^{*}T) = diag(9, 4) in e_{1}, e_{2}', 212, 418, { size: 14, color: K.e }));
      fade(ctx, p.so, () => tx(ctx, 'radii 3, 2 = |-3|, |2|, not -3, 2', 212, 446, { size: 14, color: K.s, bold: true }));
      // ---- normal T on C^4
      panel(ctx, 410, 50, 528, 422, { title: 'normal T = diag(3i, -2, -2, 2) on C^{4}', color: K.e });
      PB.draw(ctx);
      const B = (x, y) => [PB.X(x), PB.Y(y)];
      tx(ctx, 'Re', PB.x + PB.w - 2, PB.Y(0) - 12, { size: 13, color: C.GREY_B, align: 'right' });
      tx(ctx, 'Im', PB.X(0) - 8, PB.y + 10, { size: 13, color: C.GREY_B, align: 'right' });
      fade(ctx, 0.3 + 0.7 * Math.max(p.sq, p.so), () => {
        circ(ctx, ...B(0, 0), 2 * PB.k, K.s, { dash: [5, 4], width: 1.3 });
        circ(ctx, ...B(0, 0), 3 * PB.k, K.s, { dash: [5, 4], width: 1.3 });
      });
      fade(ctx, p.cj, () => {
        seg(ctx, ...B(0, 2.75), ...B(0, -2.75), K.phi, { width: 1.3, dash: [3, 3] });
        dot(ctx, ...B(0, -3), K.phi, 6, { hollow: true });
        tx(ctx, 'conj(3i) = -3i', B(0, -3)[0] + 10, B(0, -3)[1] + 4, { size: 13.5, color: K.phi, align: 'left' });
      });
      fade(ctx, p.so, () => {
        const O = B(0, 0);
        arcArrow(ctx, O[0], O[1], 3 * PB.k, -PI / 2, -0.06, K.s, { width: 2 });
        arcArrow(ctx, O[0], O[1], 2 * PB.k, PI, 2 * PI - 0.08, K.s, { width: 2 });
        dot(ctx, ...B(3, 0), K.s, 6);
        dot(ctx, ...B(2, 0), K.s, 6);
        tx(ctx, '3', B(3, 0)[0] + 6, B(3, 0)[1] + 16, { size: 14, color: K.s, bold: true, align: 'left' });
      });
      lam.forEach(([x, y, lab]) => {
        dot(ctx, ...B(x, y), K.e, 6.5);
        const off = x < 0 ? [-6, -14, 'right'] : x > 0 ? [8, -14, 'left'] : [10, -6, 'left'];
        tx(ctx, lab, B(x, y)[0] + off[0], B(x, y)[1] + off[1], { size: 14.5, color: K.e, align: off[2], bold: true });
      });
      fade(ctx, p.es, () => tx(ctx, '×2', B(-2, 0)[0] - 6, B(-2, 0)[1] + 16, { size: 13.5, color: K.e, align: 'right' }));
      // slot rows
      const sx = 708, cw = 50;
      const row = (y, lab, vals, color, a, tc) => fade(ctx, a, () => {
        tx(ctx, lab, sx, y, { size: 13.5, color, align: 'left' });
        slots(ctx, sx, y + 12, vals, { cw, ch: 28, gap: 6, size: 14.5, color, textColor: tc || C.WHITE });
      });
      row(92, 'λ_{k}:  Te_{k} = λ_{k}e_{k}', ['3i', '-2', '-2', '2'], K.e, 1);
      row(156, 'T^{*}e_{k} = conj(λ_{k})e_{k}  (7.21e)', ['-3i', '-2', '-2', '2'], K.phi, p.cj);
      row(220, '|λ_{k}|^{2} = λ_{k} conj(λ_{k})', ['9', '4', '4', '4'], K.e, p.sq);
      row(284, 's_{k}: square roots, sorted', ['3', '2', '2', '2'], K.s, p.so);
      fade(ctx, p.gp, () => box(ctx, sx + cw + 6 - 3, 232 - 3, 3 * cw + 2 * 6 + 6, 28 + 6, K.hi, { width: 2.4 }));
      fade(ctx, p.es, () => {
        tx(ctx, 'dim E(3i, T) = 1,  dim E(-2, T) = 2,  dim E(2, T) = 1:', 674, 362, { size: 13.5, color: K.U });
        tx(ctx, 'the list 3i, -2, -2, 2 repeats each eigenvalue dim E times', 674, 384, { size: 13.5, color: K.U });
      });
      fade(ctx, p.gp, () => {
        tx(ctx, 'E(4, T^{*}T) = span(e_{2}, e_{3}, e_{4}):  dim 3 = #{k : |λ_{k}|^{2} = 4}', 674, 412, { size: 13.5, color: K.hi });
      });
      fade(ctx, p.so, () => {
        tx(ctx, 'singular values 3, 2, 2, 2: eigenvalues -2 and 2 both give 2', 674, 440, { size: 14, color: K.s, bold: true });
      });
    }, { es: 0, cj: 0, sq: 0, gp: 0, so: 0 });
    const n = F.note(s, '');
    s.step('7E.7 By the Real Spectral Theorem (7.29, when T = T<sup>∗</sup> over R) or Complex Spectral Theorem (7.31, when T is normal over C), there exists an orthonormal basis e<sub>1</sub>, …, e<sub>n</sub> of V consisting of eigenvectors of T, with Te<sub>k</sub> = λ<sub>k</sub> e<sub>k</sub>.', t => {
      F.say(t, n, '');
    });
    s.step('7E.7 Because V = E(μ<sub>1</sub>, T) ⊕ ⋯ ⊕ E(μ<sub>r</sub>, T) (Ex 7B.14/15), the list of eigenvalues of e<sub>1</sub>, …, e<sub>n</sub> contains each μ<sub>j</sub>', t => {
      t.to(L, { es: 1 }, { dur: 1 });
      F.say(t, n, 'exactly dim E(μ_{j}, T) times, matching the given list λ_{1}, …, λ_{n} up to order.');
    });
    s.step('7E.7 By Theorem 7.21(e) (or M(T<sup>∗</sup>) = M(T)<sup>∗</sup> in ONB e<sub>1</sub>, …, e<sub>n</sub>), T<sup>∗</sup> e<sub>k</sub> = conj(λ<sub>k</sub>) e<sub>k</sub>, so (T<sup>∗</sup> T) e<sub>k</sub> = T<sup>∗</sup>(λ<sub>k</sub> e<sub>k</sub>) = λ<sub>k</sub> conj(λ<sub>k</sub>) e<sub>k</sub> = |λ<sub>k</sub>|<sup>2</sup> e<sub>k</sub>.', t => {
      t.to(L, { cj: 1 }, { dur: 1 });
      t.to(L, { sq: 1 }, { dur: 0.8 });
      F.say(t, n, '');
    });
    s.step('7E.7 Thus M(T<sup>∗</sup> T, (e<sub>1</sub>, …, e<sub>n</sub>)) = diag(|λ<sub>1</sub>|<sup>2</sup>, …, |λ<sub>n</sub>|<sup>2</sup>):', t => {
      t.to(L, { gp: 1 }, { dur: 1 });
      F.say(t, n, 'For any α ≥ 0, (T^{∗} T)(sum c_{k} e_{k}) = α(sum c_{k} e_{k}) ⇔ c_{k} = 0 whenever |λ_{k}|^{2} ≠ α.');
    });
    s.step('7E.7 The nonnegative square roots √(|λ<sub>k</sub>|<sup>2</sup>) = |λ<sub>k</sub>|, with those exact multiplicities and sorted into decreasing order, are by Definition 7.65 the singular values of T.', t => {
      t.to(L, { so: 1 }, { dur: 1.4 });
      F.say(t, n, '');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7E.8-7E.9
  (function () {
    if (!document.getElementById('s-7e8-7e9-converse-svd-uniqueness-and-adjoint-sv')) return;
    const s = new Scene('#s-7e8-7e9-converse-svd-uniqueness-and-adjoint-sv');
    F.title(s, 'Exercises 7E.8-7E.9: Tv = Σ s_{k}⟨v, e_{k}⟩f_{k} fixes range T, (null T)^{⊥} and the singular values');
    // m = 1 on R^2: Tv = 1.5⟨v, e_1⟩f_1 with e_1 at 30 degrees, f_1 at 120 degrees.
    const sv = 1.5, e = [Math.cos(PI / 6), Math.sin(PI / 6)], f = [-0.5, Math.sqrt(3) / 2], nv = [-e[1], e[0]];
    const PV = plane({ x: 34, y: 80, w: 276, h: 262, xr: [-2.6, 2.6], yr: [-2.6, 2.6] });
    const PW = plane({ x: 342, y: 80, w: 276, h: 262, xr: [-2.6, 2.6], yr: [-2.6, 2.6] });
    const w = [0.3, 1.1], wf = w[0] * f[0] + w[1] * f[1];        // <w, f_1> = 0.8026
    const Tsw = [sv * wf * e[0], sv * wf * e[1]];                    // T^*w = (1.043, 0.602)
    const TTw = [sv * sv * wf * f[0], sv * sv * wf * f[1]];          // TT^*w = (-0.903, 1.564)
    const L = F.layer(s, (ctx, p) => {
      const V = (x, y) => [PV.X(x), PV.Y(y)], W = (x, y) => [PW.X(x), PW.Y(y)];
      // ---- V
      panel(ctx, 22, 50, 300, 422, { title: 'V', color: K.v });
      PV.draw(ctx);
      fade(ctx, 0.25 + 0.75 * p.nl, () => {
        line(ctx, PV, ...e, K.U, { width: 2.6 });
        line(ctx, PV, ...nv, K.bad, { width: 2.6, dash: [7, 5] });
      });
      fade(ctx, p.nl, () => {
        tx(ctx, '(null T)^{⊥} = span(e_{1})', V(-2.45, -1.35)[0], V(-2.45, -1.35)[1] + 2, { size: 13.5, color: K.U, align: 'left' });
        tx(ctx, 'null T', ...V(-1.12, 2.35), { size: 13.5, color: K.bad, align: 'right' });
        dot(ctx, ...V(1.2 * nv[0], 1.2 * nv[1]), K.bad, 5);
        tx(ctx, 'n', V(1.2 * nv[0], 1.2 * nv[1])[0] + 8, V(1.2 * nv[0], 1.2 * nv[1])[1], { size: 15, color: K.bad, align: 'left' });
        ra(ctx, ...V(0, 0), ...V(...e), ...V(...nv), K.hi, 10);
      });
      circ(ctx, ...V(0, 0), PV.k, K.v, { dash: [5, 4], width: 1.4 });
      fade(ctx, p.ts, () => {
        ctx.save(); ctx.globalAlpha *= 0.55;
        seg(ctx, ...V(-sv * e[0], -sv * e[1]), ...V(sv * e[0], sv * e[1]), K.phi, { width: 8 });
        ctx.restore();
        tx(ctx, 'T^{*}(unit circle)', V(0.62, -1.95)[0], V(0.62, -1.95)[1], { size: 13.5, color: K.phi, align: 'right' });
      });
      fade(ctx, p.ad * (1 - p.ww), () => {
        vec(ctx, ...V(0, 0), ...V(sv * sv * e[0], sv * sv * e[1]), K.phi, { width: 2.4, head: 9 });
        tx(ctx, 'T^{*}Te_{1} = 2.25e_{1}', V(sv * sv * e[0], sv * sv * e[1])[0] - 12, V(sv * sv * e[0], sv * sv * e[1])[1] - 14, { size: 13.5, color: K.phi, align: 'right' });
      });
      fade(ctx, p.ww, () => {
        vec(ctx, ...V(0, 0), ...V(...Tsw), K.phi, { width: 2.6, head: 9 });
        tx(ctx, 'T^{*}w', V(...Tsw)[0] - 2, V(...Tsw)[1] - 16, { size: 14, color: K.phi, align: 'right' });
      });
      vec(ctx, ...V(0, 0), ...V(...e), K.v, { width: 3.4 });
      tx(ctx, 'e_{1}', V(...e)[0] + 4, V(...e)[1] + 16, { size: 15, color: K.v, align: 'left' });
      // ---- W
      panel(ctx, 330, 50, 300, 422, { title: 'W', color: K.w });
      PW.draw(ctx);
      fade(ctx, 0.25 + 0.75 * p.rg, () => line(ctx, PW, ...f, K.w, { width: 2.2 }));
      circ(ctx, ...W(0, 0), PW.k, C.GREY_D, { dash: [5, 4], width: 1.2 });
      fade(ctx, p.rg, () => {
        ctx.save(); ctx.globalAlpha *= 0.55;
        seg(ctx, ...W(-sv * f[0], -sv * f[1]), ...W(sv * f[0], sv * f[1]), K.w, { width: 8 });
        ctx.restore();
        tx(ctx, 'range T = span(f_{1})', W(-1.05, 2.3)[0], W(-1.05, 2.3)[1], { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, 'T(unit circle)', ...W(0.55, -1.75), { size: 13.5, color: K.w, align: 'left' });
      });
      fade(ctx, p.nl, () => {
        circ(ctx, ...W(0, 0), 7, K.bad, { width: 2.2 });
        tx(ctx, 'Tn = 0', W(0, 0)[0] + 10, W(0, 0)[1] + 16, { size: 13.5, color: K.bad, align: 'left' });
      });
      vec(ctx, ...W(0, 0), ...W(sv * f[0], sv * f[1]), K.T, { width: 2.4, head: 9 });
      fade(ctx, 1 - p.ww, () => tx(ctx, 'Te_{1} = 1.5f_{1}', W(sv * f[0], sv * f[1])[0] - 16, W(sv * f[0], sv * f[1])[1] + 10, { size: 13.5, color: K.T, align: 'right' }));
      vec(ctx, ...W(0, 0), ...W(...f), K.w, { width: 3.4 });
      tx(ctx, 'f_{1}', W(...f)[0] + 10, W(...f)[1] + 6, { size: 15, color: K.w, align: 'left' });
      fade(ctx, p.ww, () => {
        seg(ctx, ...W(...w), ...W(wf * f[0], wf * f[1]), C.GREY_A, { width: 1.6, dash: [4, 3] });
        ra(ctx, ...W(wf * f[0], wf * f[1]), ...W(...w), ...W(0, 0), C.GREY_A, 7);
        vec(ctx, ...W(0, 0), ...W(...w), K.v, { width: 2.8 });
        tx(ctx, 'w', W(...w)[0] + 8, W(...w)[1] - 4, { size: 15, color: K.v, align: 'left' });
        vec(ctx, ...W(0, 0), ...W(...TTw), K.T, { width: 2.4, head: 9, dash: [6, 4] });
        tx(ctx, 'TT^{*}w', W(...TTw)[0] - 10, W(...TTw)[1] + 6, { size: 14, color: K.T, align: 'right' });
      });
      // arrows between V and W
      vec(ctx, 300, 112, 352, 112, K.T, { width: 2.4, head: 8 });
      tx(ctx, 'T', 326, 98, { size: 15, color: K.T, bold: true });
      fade(ctx, 0.25 + 0.75 * Math.max(p.ad, p.ts), () => {
        vec(ctx, 352, 150, 300, 150, K.phi, { width: 2.4, head: 8 });
        tx(ctx, 'T^{*}', 326, 136, { size: 15, color: K.phi, bold: true });
      });
      // text under the planes
      tx(ctx, 'e_{1} at 30°:  T^{*}T = 0 on null T', 172, 372, { size: 13.5, color: C.GREY_A });
      fade(ctx, 0.3 + 0.7 * p.nl, () => {
        tx(ctx, '(b)  Tn = 0 ⇔ ⟨n, e_{1}⟩ = 0', 172, 400, { size: 14, color: K.bad });
        tx(ctx, 'null T = span(e_{1})^{⊥}', 172, 424, { size: 14, color: K.bad });
        tx(ctx, 'e_{1} is an ONB of (null T)^{⊥}', 172, 450, { size: 14, color: K.U, bold: true });
      });
      tx(ctx, 'f_{1} at 120°', 480, 372, { size: 13.5, color: C.GREY_A });
      fade(ctx, 0.3 + 0.7 * p.rg, () => {
        tx(ctx, '(a)  Tv = 1.5⟨v, e_{1}⟩f_{1} ∈ span(f_{1})', 480, 400, { size: 14, color: K.w });
        tx(ctx, 'f_{1} = T(e_{1}/s_{1}) ∈ range T', 480, 424, { size: 14, color: K.w });
        tx(ctx, 'f_{1} is an ONB of range T', 480, 450, { size: 14, color: K.w, bold: true });
      });
      // ---- right column
      panel(ctx, 638, 50, 300, 422, { title: 'what the expansion forces', color: K.s });
      tx(ctx, 'Tv = s_{1}⟨v, e_{1}⟩f_{1},  s_{1} = 1.5,  m = 1', 788, 96, { size: 14, color: K.T });
      tx(ctx, 'M(T) ≈ [[-0.65, -0.38], [1.13, 0.65]]', 788, 120, { size: 13.5, color: K.T });
      fade(ctx, 0.3 + 0.7 * p.ad, () => {
        tx(ctx, '(d)&(c)  T^{*}w = s_{1}⟨w, f_{1}⟩e_{1}', 788, 154, { size: 14, color: K.phi });
        tx(ctx, 'T^{*}Te_{1} = T^{*}(1.5f_{1}) = 2.25e_{1}', 788, 178, { size: 14, color: K.phi });
        tx(ctx, 'T^{*}Tn = 0 on null T', 788, 202, { size: 14, color: K.bad });
        tx(ctx, 'eig(T^{*}T) = 2.25, 0:  s_{1} = √2.25 = 1.5', 788, 226, { size: 14, color: K.s });
      });
      fade(ctx, 0.3 + 0.7 * p.ww, () => {
        tx(ctx, '(e)  w = (0.3, 1.1),  ⟨w, f_{1}⟩ ≈ 0.80', 788, 260, { size: 14, color: K.v });
        tx(ctx, 'T^{*}w ≈ 1.20e_{1} ≈ (1.04, 0.60)', 788, 284, { size: 14, color: K.phi });
        tx(ctx, 'TT^{*}w = 2.25⟨w, f_{1}⟩f_{1}', 788, 308, { size: 14, color: K.T });
        tx(ctx, '≈ 1.81f_{1} ≈ (-0.90, 1.56)', 788, 332, { size: 14, color: K.T });
      });
      fade(ctx, 0.3 + 0.7 * p.ts, () => {
        tx(ctx, '7E.9  T^{*}w = Σ s_{k}⟨w, f_{k}⟩e_{k}  (7.77)', 788, 366, { size: 14, color: K.phi });
        tx(ctx, 'same form with e, f swapped, so', 788, 390, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'positive sv of T^{*}: 1.5 = positive sv of T', 788, 416, { size: 14, color: K.s });
        tx(ctx, 'both lists are s_{1}, .., s_{m}', 788, 446, { size: 14, color: K.hi, bold: true });
      });
    }, { rg: 0, nl: 0, ad: 0, ww: 0, ts: 0 });
    const n = F.note(s, 'Thus range T = span(f_{1}, …, f_{m}); since f_{1}, …, f_{m} is orthonormal, it is an ONB of range T.');
    s.step('7E.8(a) Every Tv = Σ<sub>k=1</sub><sup>m</sup> s<sub>k</sub> ⟨v, e<sub>k</sub>⟩ f<sub>k</sub> lies in span(f<sub>1</sub>, …, f<sub>m</sub>), and f<sub>k</sub> = T(e<sub>k</sub> / s<sub>k</sub>) lies in range T.', t => {
      t.to(L, { rg: 1 }, { dur: 1.2 });
      F.say(t, n, 'Thus range T = span(f_{1}, …, f_{m}); since f_{1}, …, f_{m} is orthonormal, it is an ONB of range T.');
    });
    s.step('7E.8(b) By orthonormality of f<sub>1</sub>, …, f<sub>m</sub> and s<sub>k</sub> &gt; 0, Tv = 0 ⇔ ⟨v, e<sub>k</sub>⟩ = 0 for k = 1, …, m ⇔ v ∈ (span(e<sub>1</sub>, …, e<sub>m</sub>))<sup>⊥</sup>.', t => {
      t.to(L, { nl: 1 }, { dur: 1.2 });
      F.say(t, n, 'Hence null T = (span(e_{1}, …, e_{m}))^{⊥} → taking ⊥ via 6.52 gives (null T)^{⊥} = span(e_{1}, …, e_{m}).');
    });
    s.step('7E.8(d)&(c) Proof of 7.77 (which used only eq. 7.76 and orthonormality) gives T<sup>∗</sup> w = s<sub>1</sub> ⟨w, f<sub>1</sub>⟩ e<sub>1</sub> + ⋯ + s<sub>m</sub> ⟨w, f<sub>m</sub>⟩ e<sub>m</sub>.', t => {
      t.to(L, { ad: 1 }, { dur: 1.2 });
      F.say(t, n, 'T^{∗} T e_{k} = T^{∗}(s_{k} f_{k}) = s_{k}^{2} e_{k} (proving d); extending e_{1}, …, e_{m} by an ONB of null T then proves (c).');
    });
    s.step('7E.8(e) Apply T to T<sup>∗</sup> w = Σ<sub>k=1</sub><sup>m</sup> s<sub>k</sub> ⟨w, f<sub>k</sub>⟩ e<sub>k</sub>:', t => {
      t.to(L, { ww: 1 }, { dur: 1.4 });
      F.say(t, n, 'T(T^{∗} w) = Σ_{k=1}^{m} s_{k} ⟨w, f_{k}⟩ (Te_{k}) = Σ_{k=1}^{m} s_{k}^{2} ⟨w, f_{k}⟩ f_{k}, proving (e).');
    });
    s.step('7E.9 Two-line proof that T and T<sup>∗</sup> have the same positive singular values (if T = 0, then T<sup>∗</sup> = 0 and both lists are empty):', t => {
      t.to(L, { ww: 0, ts: 1 }, { dur: 1.2 });
      F.say(t, n, 'For T ≠ 0, SVD (7.70) gives Tv = Σ_{k=1}^{m} s_{k}⟨v,e_{k}⟩f_{k}, and 7.77 gives T^{∗}w = Σ_{k=1}^{m} s_{k}⟨w,f_{k}⟩e_{k}.');
    });
    s.done();
  })();
})();
