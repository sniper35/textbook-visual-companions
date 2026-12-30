/* Axler, Linear Algebra Done Right 4e, ch07x11 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, matrix, fade, lerp, clamp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue and singular value pink, functional/adjoint maroon, failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI, H = Math.SQRT1_2, D = PI / 180;
  const ang = a => [Math.cos(a * D), Math.sin(a * D)];
  const angP = a => [-Math.sin(a * D), Math.cos(a * D)];
  const mul = (M, v) => [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
  const sc = (k, v) => [k * v[0], k * v[1]];
  const ip = (a, b) => a[0] * b[0] + a[1] * b[1];
  const f2 = x => (Math.abs(x) < 0.005 ? 0 : x).toFixed(2);

  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  function circ(ctx, x, y, r, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * PI);
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The image of the unit circle under the 2 x 2 matrix M, drawn in plane P.
  function ell(ctx, P, M, color, o = {}) {
    ctx.save(); ctx.beginPath();
    for (let i = 0; i <= 160; i++) {
      const t = 2 * PI * i / 160, c = Math.cos(t), s = Math.sin(t);
      const X = P.X(M[0][0] * c + M[0][1] * s), Y = P.Y(M[1][0] * c + M[1][1] * s);
      i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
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
  function ra(ctx, x, y, ax, ay, bx, by, color, s = 10) {
    const l1 = Math.hypot(ax - x, ay - y) || 1, l2 = Math.hypot(bx - x, by - y) || 1;
    const ux = (ax - x) / l1 * s, uy = (ay - y) / l1 * s, vx = (bx - x) / l2 * s, vy = (by - y) / l2 * s;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    ctx.moveTo(x + ux, y + uy); ctx.lineTo(x + ux + vx, y + uy + vy); ctx.lineTo(x + vx, y + vy); ctx.stroke();
    ctx.restore();
  }
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []);
    ctx.strokeRect(x, y, w, h); ctx.restore();
  }
  // A horizontal bar of value v at scale k starting at x, with an optional label inside.
  function bar(ctx, x, y, v, k, color, h = 18, lab) {
    if (v <= 0) return;
    ctx.save(); ctx.globalAlpha *= 0.8; ctx.fillStyle = color; ctx.fillRect(x, y - h / 2, v * k, h); ctx.restore();
    if (lab && v * k > 34) tx(ctx, lab, x + v * k / 2, y + 1, { size: 13, color: '#000000', font: 'sans', bold: true });
  }
  // Small helpers for a plane: stage point of a data point, and a label offset from it.
  const at = P => (x, y) => [P.X(x), P.Y(y)];
  function lab(ctx, P, p, dx, dy, str, color, o = {}) {
    tx(ctx, str, P.X(p[0]) + dx, P.Y(p[1]) + dy, Object.assign({ size: 14.5, color, align: dx > 2 ? 'left' : dx < -2 ? 'right' : 'center' }, o));
  }

  // ---------------------------------------------------------------- Scene 1: 7E.10-7E.11
  (function () {
    if (!document.getElementById('s-7e10-7e11-inverse-sv-and-frobenius-trace-sums')) return;
    const s = new Scene('#s-7e10-7e11-inverse-sv-and-frobenius-trace-sums');
    F.title(s, 'Exercises 7E.10-7E.11: T^{-1} reverses the singular values; two sums that ignore the ONB');
    // T e_1 = 2 f_1, T e_2 = 1 f_2 with e_1 = (1, 1)/√2, e_2 = (-1, 1)/√2, f_1 = (0.6, 0.8), f_2 = (-0.8, 0.6).
    const e1 = [H, H], e2 = [-H, H], g1 = [0.6, 0.8], g2 = [-0.8, 0.6];
    const T = [[2 * g1[0] * e1[0] + g2[0] * e2[0], 2 * g1[0] * e1[1] + g2[0] * e2[1]],
      [2 * g1[1] * e1[0] + g2[1] * e2[0], 2 * g1[1] * e1[1] + g2[1] * e2[1]]];
    // T^{-1} f_1 = e_1 / 2, T^{-1} f_2 = e_2: its matrix sends the unit circle to the ellipse with semi-axes e_1/2, e_2.
    const Ti = [[0.5 * e1[0] * g1[0] + e2[0] * g2[0], 0.5 * e1[0] * g1[1] + e2[0] * g2[1]],
      [0.5 * e1[1] * g1[0] + e2[1] * g2[0], 0.5 * e1[1] * g1[1] + e2[1] * g2[1]]];
    // 7E.11(b): T = [[2.5, 1.5], [1.5, 2.5]] >= 0 (eigenvalues 4, 1), R = √T = [[1.5, 0.5], [0.5, 1.5]].
    const Tp = [[2.5, 1.5], [1.5, 2.5]], R = [[1.5, 0.5], [0.5, 1.5]];
    const PA = plane({ x: 36, y: 82, w: 200, h: 200, xr: [-2.2, 2.2], yr: [-2.2, 2.2] });
    const PB = plane({ x: 244, y: 82, w: 200, h: 200, xr: [-1.5, 1.5], yr: [-1.5, 1.5] });
    const PR = plane({ x: 472, y: 78, w: 236, h: 236, xr: [-2.3, 2.3], yr: [-2.3, 2.3] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7E.10
      fade(ctx, 0.55 + 0.45 * p.l, () => {
        panel(ctx, 22, 50, 432, 422, { title: '7E.10  invertible T with s_{1} = 2, s_{2} = 1', color: K.v });
        PA.draw(ctx); PB.draw(ctx);
        const A = at(PA), B = at(PB);
        // T: unit circle of V to the ellipse in W
        circ(ctx, ...A(0, 0), PA.k, K.s, { dash: [5, 4], width: 1.3 });
        ell(ctx, PA, T, K.w, { fill: K.w, fa: 0.1 });
        vec(ctx, ...A(0, 0), ...A(...sc(2, g1)), K.w, { width: 2.4, head: 9 });
        vec(ctx, ...A(0, 0), ...A(...g2), K.w, { width: 2.4, head: 9 });
        vec(ctx, ...A(0, 0), ...A(...e1), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(...e2), K.v, { width: 3 });
        lab(ctx, PA, e1, 8, 8, 'e_{1}', K.v);
        lab(ctx, PA, e2, 6, -14, 'e_{2}', K.v);
        lab(ctx, PA, sc(2, g1), 8, 4, '2f_{1}', K.w);
        lab(ctx, PA, g2, -8, 10, 'f_{2}', K.w);
        tx(ctx, 'T', PA.x + 14, PA.y + 14, { size: 16, color: K.T, bold: true });
        // T^{-1}: unit circle of W to the ellipse in V
        circ(ctx, ...B(0, 0), PB.k, K.s, { dash: [5, 4], width: 1.3 });
        vec(ctx, ...B(0, 0), ...B(...g1), K.w, { width: 2.6 });
        vec(ctx, ...B(0, 0), ...B(...g2), K.w, { width: 2.6 });
        lab(ctx, PB, g1, 8, -2, 'f_{1}', K.w);
        lab(ctx, PB, g2, -8, -8, 'f_{2}', K.w);
        tx(ctx, 'T^{-1}', PB.x + 22, PB.y + 14, { size: 16, color: K.T, bold: true });
        fade(ctx, p.inv, () => {
          ell(ctx, PB, Ti, K.v, { fill: K.v, fa: 0.12 });
          vec(ctx, ...B(0, 0), ...B(...sc(0.5, e1)), K.v, { width: 3, head: 9 });
          vec(ctx, ...B(0, 0), ...B(...e2), K.v, { width: 3, head: 9 });
          lab(ctx, PB, sc(0.5, e1), 10, 22, '(1/2)e_{1}', K.v);
          lab(ctx, PB, e2, 12, 16, '1e_{2}', K.v);
        });
        tx(ctx, 'Tv = 2⟨v, e_{1}⟩f_{1} + 1⟨v, e_{2}⟩f_{2}', 238, 304, { size: 14.5, color: K.w });
        tx(ctx, 'null T = {0}, range T = W, dim W = dim V = 2', 238, 330, { size: 14, color: K.s });
        tx(ctx, 's_{1} = 2 ≥ s_{2} = 1 > 0', 238, 354, { size: 14, color: K.e });
        fade(ctx, 0.2 + 0.8 * p.inv, () => {
          tx(ctx, 'T^{-1}w = (1/1)⟨w, f_{2}⟩e_{2} + (1/2)⟨w, f_{1}⟩e_{1}', 238, 386, { size: 14.5, color: K.v });
          tx(ctx, 'ONB lists f_{2}, f_{1} of W and e_{2}, e_{1} of V', 238, 410, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'sv(T^{-1}) = 1/s_{2}, 1/s_{1} = 1, 0.5', 238, 438, { size: 15, color: K.e, bold: true });
        });
      });
      // ---- 7E.11
      const phi = 15 + 45 * p.ph + 45 * p.ph2;
      const v1 = ang(phi), v2 = angP(phi);
      fade(ctx, 0.55 + 0.45 * p.r, () => {
        panel(ctx, 462, 50, 476, 422, { title: '7E.11  sums over a rotating ONB v_{1}, v_{2}', color: K.T });
        PR.draw(ctx);
        const A = at(PR);
        circ(ctx, ...A(0, 0), PR.k, K.s, { dash: [5, 4], width: 1.3 });
        const draw = (M, nm, a) => fade(ctx, a, () => {
          ell(ctx, PR, M, K.w, { fill: K.w, fa: 0.08, width: 2 });
          const m1 = mul(M, v1), m2 = mul(M, v2);
          vec(ctx, ...A(0, 0), ...A(...m1), K.w, { width: 2.4, head: 9 });
          vec(ctx, ...A(0, 0), ...A(...m2), K.w, { width: 2.4, head: 9 });
          lab(ctx, PR, m1, m1[0] >= 0 ? 8 : -8, -8, nm + 'v_{1}', K.w);
          lab(ctx, PR, m2, m2[0] >= 0 ? 8 : -8, -8, nm + 'v_{2}', K.w);
        });
        draw(T, 'T', 1 - p.b);
        draw(R, 'R', p.b);
        vec(ctx, ...A(0, 0), ...A(...v1), K.v, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(...v2), K.v, { width: 3.2 });
        ra(ctx, ...A(0, 0), ...A(...v1), ...A(...v2), K.hi, 9);
        // put each v_k label on the side away from its image
        const M0 = p.b > 0.5 ? R : T;
        [[v1, 'v_{1}'], [v2, 'v_{2}']].forEach(([vv, nm]) => {
          const im = mul(M0, vv), cr = vv[0] * im[1] - vv[1] * im[0], sg = cr > 0 ? 1 : -1;
          const q = [vv[0] * 0.78 + sg * vv[1] * 0.34, vv[1] * 0.78 - sg * vv[0] * 0.34];
          lab(ctx, PR, q, 0, 0, nm, K.v, { bold: true });
        });
        // right column
        const cx = 824;
        tx(ctx, 'φ = ' + Math.round(phi) + '°', cx, 96, { size: 15, color: K.v });
        fade(ctx, 1 - p.b, () => {
          tx(ctx, '(a)  T of 7E.10', cx, 128, { size: 14, color: K.T });
          tx(ctx, 'any T ∈ L(V, W)', cx, 150, { size: 13.5, color: C.GREY_B });
          tx(ctx, 'ONB e_{k}: ‖Te_{k}‖^{2} = s_{k}^{2}', cx, 184, { size: 14, color: K.e });
          tx(ctx, '‖Te_{1}‖^{2} = 4, ‖Te_{2}‖^{2} = 1', cx, 208, { size: 14, color: K.e });
          tx(ctx, '7A.5: the sum', cx, 246, { size: 14, color: C.GREY_A });
          tx(ctx, 'does not depend', cx, 268, { size: 14, color: C.GREY_A });
          tx(ctx, 'on the ONB', cx, 290, { size: 14, color: C.GREY_A });
        });
        fade(ctx, p.b, () => {
          tx(ctx, '(b)  T ≥ 0 on V', cx, 128, { size: 14, color: K.T });
          matrix(ctx, 776, 140, [['2.5', '1.5'], ['1.5', '2.5']], { cw: 40, ch: 22, size: 14, color: () => K.T });
          tx(ctx, 'T =', 770, 162, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 776, 196, [['1.5', '0.5'], ['0.5', '1.5']], { cw: 40, ch: 22, size: 14, color: () => K.T });
          tx(ctx, 'R = √T =', 770, 218, { size: 14.5, color: K.T, align: 'right' });
          tx(ctx, 'eigenvalues of T: 4, 1', cx, 262, { size: 14, color: K.e });
          tx(ctx, '= s_{1}, s_{2} (Ex 7E.7)', cx, 284, { size: 14, color: K.e });
          fade(ctx, p.rt, () => tx(ctx, 'sv(R) = √4, √1 = 2, 1', cx, 308, { size: 14, color: K.e, bold: true }));
        });
        // bars
        const M = p.b > 0.5 ? R : T, q1 = ip(mul(M, v1), mul(M, v1)), q2 = ip(mul(M, v2), mul(M, v2));
        const bx = 500, kb = 72;
        tx(ctx, p.b > 0.5 ? '⟨Tv_{k}, v_{k}⟩ = ‖Rv_{k}‖^{2}:' : '‖Tv_{k}‖^{2}:', bx, 340, { size: 14, color: K.w, align: 'left' });
        tx(ctx, f2(q1) + ' + ' + f2(q2) + ' = ' + f2(q1 + q2), bx + 400, 340, { size: 14, color: K.w, align: 'right', bold: true });
        bar(ctx, bx, 366, q1, kb, K.w, 20, f2(q1));
        bar(ctx, bx + q1 * kb, 366, q2, kb, C.TEAL_E, 20, f2(q2));
        tx(ctx, p.b > 0.5 ? 's_{1} + s_{2} of T:' : 's_{1}^{2} + s_{2}^{2}:', bx, 398, { size: 14, color: K.e, align: 'left' });
        bar(ctx, bx, 422, 4, kb, K.e, 20, '4');
        bar(ctx, bx + 4 * kb, 422, 1, kb, C.MAROON_A, 20, '1');
        seg(ctx, bx + 5 * kb, 350, bx + 5 * kb, 436, K.hi, { width: 2, dash: [5, 4] });
        tx(ctx, '5', bx + 5 * kb + 8, 394, { size: 14, color: K.hi, align: 'left', bold: true });
        fade(ctx, p.rt, () => tx(ctx, 'Σ ⟨Tv_{k}, v_{k}⟩ = (√4)^{2} + (√1)^{2} = 4 + 1 = s_{1} + s_{2}', 700, 456, { size: 14, color: K.hi }));
        fade(ctx, (1 - p.b) * p.ph, () => tx(ctx, 'Σ ‖Tv_{k}‖^{2} = 2^{2} + 1^{2} = s_{1}^{2} + s_{2}^{2} for every ONB', 700, 456, { size: 14, color: K.hi }));
      });
    }, { l: 1, inv: 0, r: 0, ph: 0, b: 0, rt: 0, ph2: 0 });
    const n = F.note(s, 'By 6C.15 & 7.78, T^{−1}w = T^{†} w = (1/s_{n})⟨w,f_{n}⟩e_{n} + ⋯ + (1/s_{1})⟨w,f_{1}⟩e_{1}.');
    s.step('7E.10 T invertible ⇒ null T = {0} & range T = W ⇒ dim W = dim V = n and all s<sub>1</sub> ≥ ⋯ ≥ s<sub>n</sub> &gt; 0 (7.68).', t => {
      F.say(t, n, 'By 6C.15 & 7.78, T^{−1}w = T^{†} w = (1/s_{n})⟨w,f_{n}⟩e_{n} + ⋯ + (1/s_{1})⟨w,f_{1}⟩e_{1}.');
    });
    s.step('7E.10 Since f<sub>n</sub>, …, f<sub>1</sub> is an ONB of W and e<sub>n</sub>, …, e<sub>1</sub> is an ONB of V, Ex 7E.8(c) proves 1/s<sub>n</sub> ≥ ⋯ ≥ 1/s<sub>1</sub> are the positive singular values of T<sup>−1</sup>.', t => {
      t.to(L, { inv: 1 }, { dur: 1.2 });
      F.say(t, n, 'Because dim W = n matches the length of this list, no 0 singular values remain: T^{−1} has singular values 1/s_{n}, …, 1/s_{1}.');
    });
    s.step('7E.11(a) By Exercise 7A.5, Σ<sub>k=1</sub><sup>n</sup> ‖Tv<sub>k</sub>‖<sup>2</sup> takes the same value on every ONB v<sub>1</sub>, …, v<sub>n</sub> of V.', t => {
      t.to(L, { l: 0, r: 1 }, { dur: 0.7 });
      t.to(L, { ph: 1 }, { dur: 2.4 });
      F.say(t, n, 'Evaluate on ONB e_{1}, …, e_{n} with T^{∗} T e_{k} = s_{k}^{2} e_{k}: ‖Te_{k}‖^{2} = ⟨T^{∗}Te_{k}, e_{k}⟩ = s_{k}^{2}, so the sum is s_{1}^{2} + ⋯ + s_{n}^{2}.');
    });
    s.step('7E.11(b) If W = V and T ≥ 0, let R = √(T) (positive, self-adjoint, R<sup>2</sup> = T): ⟨Tv<sub>k</sub>, v<sub>k</sub>⟩ = ⟨R<sup>2</sup> v<sub>k</sub>, v<sub>k</sub>⟩ = ‖Rv<sub>k</sub>‖<sup>2</sup>.', t => {
      t.to(L, { b: 1 }, { dur: 1.2 });
      F.say(t, n, 'Because T ≥ 0 is self-adjoint with eigenvalues ≥ 0 (7.38b), Ex 7E.7 says the singular values s_{k} of T are its eigenvalues.');
    });
    s.step('7E.11(b) Therefore R = √(T) has singular values √(s<sub>1</sub>), …, √(s<sub>n</sub>) (Def 7.65), so part (a) applied to R gives Σ<sub>k=1</sub><sup>n</sup> ⟨Tv<sub>k</sub>, v<sub>k</sub>⟩ = Σ<sub>k=1</sub><sup>n</sup> ‖Rv<sub>k</sub>‖<sup>2</sup> = (√(s<sub>1</sub>))<sup>2</sup> + ⋯ + (√(s<sub>n</sub>))<sup>2</sup> = s<sub>1</sub> + ⋯ + s<sub>n</sub>.', t => {
      t.to(L, { rt: 1 }, { dur: 0.8 });
      t.to(L, { ph2: 1 }, { dur: 2.4 });
      F.say(t, n, '');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7E.12
  (function () {
    if (!document.getElementById('s-7e12-normal-vs-nonnormal-squared-sv')) return;
    const s = new Scene('#s-7e12-normal-vs-nonnormal-squared-sv');
    F.title(s, 'Exercise 7E.12: sv(T^{2}) = sv(T)^{2} fails for a nilpotent T, and holds for every normal T');
    const PA = plane({ x: 40, y: 80, w: 268, h: 210, xr: [-1.7, 1.7], yr: [-1.45, 1.45] });
    // (b): T = [[0.5, 1.5], [1.5, 0.5]] = T^*, eigenvalues 2 on (1, 1) and -1 on (1, -1); T^2 = [[2.5, 1.5], [1.5, 2.5]].
    const N = [[0.5, 1.5], [1.5, 0.5]], N2 = [[2.5, 1.5], [1.5, 2.5]];
    const PB = plane({ x: 362, y: 78, w: 290, h: 290, xr: [-4.2, 4.2], yr: [-4.2, 4.2] });
    const L = F.layer(s, (ctx, p) => {
      // ---- (a) the nilpotent counterexample
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 318, 422, { title: '7E.12(a)  T(z_{1}, z_{2}) = (0, z_{1})', color: K.bad });
        PA.draw(ctx);
        const A = at(PA);
        circ(ctx, ...A(0, 0), PA.k, K.s, { dash: [5, 4], width: 1.3 });
        // T(unit circle) is the segment from -e_2 to e_2; T^2 squeezes it to 0
        const sq = 1 - p.sq;
        seg(ctx, ...A(0, -1), ...A(0, 1), K.w, { width: 6 });
        fade(ctx, p.sq, () => {
          seg(ctx, ...A(0.1, -sq), ...A(0.1, sq), K.bad, { width: 4 });
          dot(ctx, ...A(0, 0), K.bad, 7);
          lab(ctx, PA, [0, 0], -10, 18, 'T^{2}(circle) = {0}', K.bad, { bold: true });
        });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 3.2 });
        F.bow(ctx, ...A(1, 0.06), ...A(0.1, 1.02), K.T, { bend: -34, width: 2 });
        lab(ctx, PA, [1, 0], 4, 14, 'e_{1}', K.v);
        lab(ctx, PA, [0, 1], -14, 2, 'e_{2} = Te_{1}', K.v);
        lab(ctx, PA, [0.95, 0.9], 0, 0, 'T', K.T, { bold: true, size: 16 });
        lab(ctx, PA, [0, -1], 10, 6, 'T(circle)', K.w);
        lab(ctx, PA, [0, -1], 10, 24, '= [-e_{2}, e_{2}]', K.w);
        tx(ctx, 'M(T) =', 104, 330, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 110, 308, [['0', '0'], ['1', '0']], { cw: 28, ch: 22, size: 14.5, color: () => K.T });
        tx(ctx, 'M(T^{*}T) =', 254, 330, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 260, 308, [['1', '0'], ['0', '0']], { cw: 28, ch: 22, size: 14.5, color: (r, c) => (r === c ? K.e : C.GREY_B) });
        tx(ctx, 'eigenvalues 1, 0:  sv(T) = 1, 0', 181, 378, { size: 14.5, color: K.e });
        fade(ctx, 0.2 + 0.8 * p.sq, () => {
          tx(ctx, 'T^{2}(z_{1}, z_{2}) = T(0, z_{1}) = (0, 0)', 181, 406, { size: 14, color: K.T });
          tx(ctx, 'sv(T^{2}) = 0, 0  ≠  1, 0 = sv(T)^{2}', 181, 436, { size: 15, color: K.bad, bold: true });
        });
      });
      // ---- (b) a normal T
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 350, 50, 588, 422, { title: '7E.12(b)  a normal T on R^{2}:  T = T^{*}', color: K.v });
        PB.draw(ctx);
        const B = at(PB);
        line(ctx, PB, 1, 1, K.U, { width: 1.6 });
        line(ctx, PB, 1, -1, K.U, { width: 1.6 });
        circ(ctx, ...B(0, 0), PB.k, K.s, { dash: [4, 3], width: 1.3 });
        ell(ctx, PB, N, K.w, { fill: K.w, fa: 0.1 });
        fade(ctx, p.q, () => {
          ell(ctx, PB, N2, K.T, { width: 2, dash: [6, 4] });
          vec(ctx, ...B(0, 0), ...B(4 * H, 4 * H), K.T, { width: 2, head: 8 });
          lab(ctx, PB, [4 * H, 4 * H], -16, -2, '4e_{1}', K.T, { align: 'right' });
          lab(ctx, PB, [-2.4, 3.7], 0, 0, 'T^{2}(circle)', K.T);
        });
        vec(ctx, ...B(0, 0), ...B(2 * H, 2 * H), K.w, { width: 2.4, head: 9 });
        vec(ctx, ...B(0, 0), ...B(H, -H), K.w, { width: 2.4, head: 9 });
        vec(ctx, ...B(0, 0), ...B(H, H), K.v, { width: 3 });
        vec(ctx, ...B(0, 0), ...B(-H, H), K.v, { width: 3 });
        lab(ctx, PB, [2 * H, 2 * H], 12, 16, '2e_{1}', K.w);
        lab(ctx, PB, [H, -H], 8, 10, '-e_{2}', K.w);
        lab(ctx, PB, [-H, H], -8, -8, 'e_{2}', K.v);
        lab(ctx, PB, [H, H], -8, -10, 'e_{1}', K.v);
        lab(ctx, PB, [2.9, -2.1], 0, 0, 'T(circle)', K.w);
        // right column
        const cx = 796;
        tx(ctx, 'T =', 752, 114, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 760, 92, [['0.5', '1.5'], ['1.5', '0.5']], { cw: 40, ch: 22, size: 14, color: () => K.T });
        tx(ctx, 'eigenvalues 2, -1;  sv(T) = 2, 1', cx, 156, { size: 14, color: K.e });
        fade(ctx, 0.2 + 0.8 * p.c, () => {
          tx(ctx, '(T^{2})^{*}T^{2} = T^{*}(T^{*}T)T', cx, 192, { size: 14.5, color: K.T });
          tx(ctx, '= T^{*}(TT^{*})T', cx, 214, { size: 14.5, color: K.hi });
          tx(ctx, '= (T^{*}T)(T^{*}T) = (T^{*}T)^{2}', cx, 236, { size: 14.5, color: K.T });
        });
        fade(ctx, 0.2 + 0.8 * p.q, () => {
          tx(ctx, 'T^{*}Te_{1} = 4e_{1},  T^{*}Te_{2} = 1e_{2}', cx, 272, { size: 14, color: K.e });
          tx(ctx, '(T^{2})^{*}T^{2}e_{1} = 4^{2}e_{1} = 16e_{1}', cx, 296, { size: 14, color: K.e });
          tx(ctx, '(T^{2})^{*}T^{2}e_{2} = 1^{2}e_{2} = 1e_{2}', cx, 320, { size: 14, color: K.e });
        });
        fade(ctx, 0.2 + 0.8 * p.d, () => {
          tx(ctx, 'M((T^{2})^{*}T^{2}) =', 796, 368, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 804, 346, [['16', '0'], ['0', '1']], { cw: 34, ch: 22, size: 14, color: (r, c) => (r === c ? K.e : C.GREY_B) });
          tx(ctx, 'sv(T^{2}) = √16, √1 = 4, 1', cx, 410, { size: 15, color: K.e, bold: true });
          tx(ctx, '= 2^{2}, 1^{2} = sv(T)^{2}', cx, 434, { size: 15, color: K.hi, bold: true });
        });
        tx(ctx, 'e_{1} = (1, 1)/√2,  e_{2} = (-1, 1)/√2', 507, 390, { size: 13.5, color: K.v });
        tx(ctx, 'Te_{1} = 2e_{1},  Te_{2} = -e_{2}', 507, 414, { size: 13.5, color: K.w });
        fade(ctx, p.q, () => tx(ctx, 'T^{2}e_{1} = 4e_{1},  T^{2}e_{2} = e_{2}', 507, 438, { size: 13.5, color: K.T }));
      });
    }, { a: 1, sq: 0, b: 0, c: 0, q: 0, d: 0 });
    const n = F.note(s, 'Then M(T^{∗} T) = [[1, 0], [0, 0]] has eigenvalues 1, 0 ⇒ singular values of T are 1, 0.');
    s.step('7E.12(a) On V = F<sup>2</sup> (standard ONB), define T(z<sub>1</sub>, z<sub>2</sub>) = (0, z<sub>1</sub>), so M(T) = [[0, 0], [1, 0]].', t => {
      F.say(t, n, 'Then M(T^{∗} T) = [[1, 0], [0, 0]] has eigenvalues 1, 0 ⇒ singular values of T are 1, 0.');
    });
    s.step('7E.12(a) Compute T<sup>2</sup>(z<sub>1</sub>, z<sub>2</sub>) = T(0, z<sub>1</sub>) = (0, 0), so T<sup>2</sup> = 0', t => {
      t.to(L, { sq: 1 }, { dur: 1.6 });
      F.say(t, n, 'By Exercise 7E.1, singular values of T^{2} are 0, 0, which differ from the squares 1, 0 of the singular values of T.');
    });
    s.step('7E.12(b) Now assume T ∈ L(V) is normal (T T<sup>∗</sup> = T<sup>∗</sup> T, valid over both R and C):', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.7 });
      t.to(L, { c: 1 }, { dur: 1 });
      F.say(t, n, '(T^{2})^{∗} (T^{2}) = (T^{∗})^{2} T^{2} = T^{∗} (T^{∗} T) T = T^{∗} (T T^{∗}) T = (T^{∗} T)(T^{∗} T) = (T^{∗} T)^{2}.');
    });
    s.step('7E.12(b) Choose ONB e<sub>1</sub>, …, e<sub>n</sub> of V with (T<sup>∗</sup> T)e<sub>k</sub> = s<sub>k</sub><sup>2</sup> e<sub>k</sub> (where s<sub>1</sub> ≥ ⋯ ≥ s<sub>n</sub> ≥ 0 are the singular values of T).', t => {
      t.to(L, { q: 1 }, { dur: 1.4 });
      F.say(t, n, 'Then (T^{2})^{∗} (T^{2}) e_{k} = (T^{∗} T)^{2} e_{k} = (s_{k}^{2})^{2} e_{k} = s_{k}^{4} e_{k} for each k = 1, …, n.');
    });
    s.step('7E.12(b) Hence M((T<sup>2</sup>)<sup>∗</sup> T<sup>2</sup>) = diag(s<sub>1</sub><sup>4</sup>, …, s<sub>n</sub><sup>4</sup>) with s<sub>1</sub><sup>2</sup> ≥ ⋯ ≥ s<sub>n</sub><sup>2</sup> ≥ 0', t => {
      t.to(L, { d: 1 }, { dur: 1 });
      F.say(t, n, 'Taking nonnegative square roots √(s_{k}^{4}) = s_{k}^{2} in decreasing order gives the singular values s_{1}^{2}, …, s_{n}^{2} of T^{2}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7E.13
  (function () {
    if (!document.getElementById('s-7e13-double-unitary-equivalence')) return;
    const s = new Scene('#s-7e13-double-unitary-equivalence');
    F.title(s, 'Exercise 7E.13: same singular values exactly when T_{1} = S_{1}T_{2}S_{2} with S_{1}, S_{2} unitary');
    // s = 2, 1; e_k standard, u_1 at 60°, w_1 at 120°, f_1 at 30°; S_2 = rotation by 60°, S_1 = rotation by -90°.
    const E = [ang(0), angP(0)], Uu = [ang(60), angP(60)], W = [ang(120), angP(120)], Fb = [ang(30), angP(30)];
    const map = (a, b) => [[2 * b[0][0] * a[0][0] + b[1][0] * a[1][0], 2 * b[0][0] * a[0][1] + b[1][0] * a[1][1]],
      [2 * b[0][1] * a[0][0] + b[1][1] * a[1][0], 2 * b[0][1] * a[0][1] + b[1][1] * a[1][1]]];
    const T1 = map(E, Fb), T2 = map(Uu, W);
    const mk = (x, y) => plane({ x, y, w: 150, h: 150, xr: [-2.3, 2.3], yr: [-2.3, 2.3], grid: false });
    const PA = mk(80, 86), PB = mk(424, 86), PD = mk(80, 306), PC = mk(424, 306);
    const L = F.layer(s, (ctx, p) => {
      const basis = (P, Bs, col, names, kk) => {
        const A = at(P);
        Bs.forEach((b, i) => {
          const tip = sc(kk[i], b);
          vec(ctx, ...A(0, 0), ...A(...tip), col, { width: i ? 2.4 : 3, head: 9 });
          const off = [tip[0] >= -0.2 ? 8 : -8, tip[1] > 0.5 ? -6 : 12];
          lab(ctx, P, tip, off[0], off[1], names[i], col, { size: 14 });
        });
      };
      fade(ctx, 0.55 + 0.45 * p.fw, () => {
        panel(ctx, 22, 50, 580, 422, { title: '', color: K.v });
        [PA, PB, PC, PD].forEach(P => { P.draw(ctx); circ(ctx, P.X(0), P.Y(0), P.k, K.s, { dash: [4, 3], width: 1.2 }); });
        fade(ctx, p.es, () => {
          line(ctx, PA, ...E[0], K.U, { width: 2.6 }); line(ctx, PA, ...E[1], K.U, { width: 1.8, dash: [6, 4] });
          line(ctx, PB, ...Uu[0], K.U, { width: 2.6 }); line(ctx, PB, ...Uu[1], K.U, { width: 1.8, dash: [6, 4] });
        });
        ell(ctx, PC, T2, K.w, { fill: K.w, fa: 0.1 });
        ell(ctx, PD, T1, K.w, { fill: K.w, fa: 0.1 });
        basis(PA, E, K.v, ['e_{1}', 'e_{2}'], [1, 1]);
        basis(PB, Uu, K.v, ['u_{1}', 'u_{2}'], [1, 1]);
        basis(PC, W, K.w, ['2w_{1}', 'w_{2}'], [2, 1]);
        basis(PD, Fb, K.w, ['2f_{1}', 'f_{2}'], [2, 1]);
        // the four maps of the square
        vec(ctx, 230, 132, 418, 132, K.T, { width: 2.4, u: 0.15 + 0.85 * p.su });
        vec(ctx, 418, 380, 230, 380, K.T, { width: 2.4, u: 0.15 + 0.85 * p.su });
        vec(ctx, 155, 240, 155, 302, K.T, { width: 2.4 });
        vec(ctx, 499, 240, 499, 302, K.T, { width: 2.4 });
        fade(ctx, 0.25 + 0.75 * p.su, () => {
          tx(ctx, 'S_{2}e_{k} = u_{k}', 324, 116, { size: 14.5, color: K.T });
          tx(ctx, 'S_{1}w_{k} = f_{k}', 324, 400, { size: 14.5, color: K.T });
          tx(ctx, 'rotate by 60°: unitary', 324, 150, { size: 13.5, color: C.GREY_B });
          tx(ctx, 'rotate by -90°: unitary', 324, 364, { size: 13.5, color: C.GREY_B });
        });
        tx(ctx, 'T_{1}e_{k} = s_{k}f_{k}', 146, 271, { size: 14.5, color: K.T, align: 'right' });
        tx(ctx, 'T_{2}u_{k} = s_{k}w_{k}', 508, 271, { size: 14.5, color: K.T, align: 'left' });
        // following e_1 around the square
        const ring = (P, pt, a) => fade(ctx, a, () => circ(ctx, P.X(pt[0]), P.Y(pt[1]), 9, K.hi, { width: 2.6 }));
        ring(PA, E[0], p.t1); ring(PB, Uu[0], p.t1); ring(PC, sc(2, W[0]), p.t2); ring(PD, sc(2, Fb[0]), p.t3);
        fade(ctx, p.t1, () => vec(ctx, 230, 140, 418, 140, K.hi, { width: 1.6, head: 7, dash: [5, 4] }));
        fade(ctx, p.t2, () => vec(ctx, 488, 244, 488, 298, K.hi, { width: 1.6, head: 7, dash: [5, 4] }));
        fade(ctx, p.t3, () => {
          vec(ctx, 418, 372, 230, 372, K.hi, { width: 1.6, head: 7, dash: [5, 4] });
          tx(ctx, 'S_{1}T_{2}S_{2}e_{1} = S_{1}(2w_{1}) = 2f_{1} = T_{1}e_{1}', 312, 452, { size: 14.5, color: K.hi, bold: true });
        });
      });
      // ---- right column
      panel(ctx, 612, 50, 326, 422, { title: 'singular values s_{1} = 2, s_{2} = 1', color: K.e });
      const cx = 775;
      fade(ctx, 1 - p.cv, () => {
        tx(ctx, 'two SVDs on V = R^{2}:', cx, 104, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'e_{1} at 0°,  f_{1} at 30°', cx, 136, { size: 14.5, color: K.v });
        tx(ctx, 'u_{1} at 60°,  w_{1} at 120°', cx, 162, { size: 14.5, color: K.v });
        tx(ctx, 'T_{1} =', 670, 214, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 680, 194, [['1.73', '-0.50'], ['1.00', '0.87']], { cw: 50, ch: 22, size: 13.5, color: () => K.T });
        tx(ctx, 'T_{2} =', 670, 264, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 680, 244, [['0.25', '-1.30'], ['1.30', '1.25']], { cw: 50, ch: 22, size: 13.5, color: () => K.T });
        fade(ctx, 0.2 + 0.8 * p.su, () => {
          tx(ctx, 'S_{2}, S_{1} map an ONB to an ONB', cx, 318, { size: 14, color: K.T });
          tx(ctx, 'so they are unitary (7.53)', cx, 340, { size: 14, color: K.T });
        });
        fade(ctx, p.t3, () => {
          tx(ctx, 'same on e_{2}: S_{1}T_{2}S_{2}e_{2} = f_{2}', cx, 386, { size: 14, color: K.hi });
          tx(ctx, 'linearity:  T_{1} = S_{1}T_{2}S_{2}', cx, 420, { size: 15, color: K.hi, bold: true });
        });
      });
      fade(ctx, p.cv, () => {
        tx(ctx, '(⇐)  T_{1}^{*}T_{1} = S_{2}^{-1}(T_{2}^{*}T_{2})S_{2}', cx, 100, { size: 14, color: K.T });
        tx(ctx, 'T_{1}^{*}T_{1} =', 678, 150, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 688, 128, [['4', '0'], ['0', '1']], { cw: 46, ch: 22, size: 14, color: (r, c) => (r === c ? K.e : C.GREY_B) });
        tx(ctx, 'T_{2}^{*}T_{2} =', 678, 206, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 688, 184, [['1.75', '1.30'], ['1.30', '3.25']], { cw: 46, ch: 22, size: 14, color: () => K.T });
        tx(ctx, 'S_{2}^{-1}(T_{2}^{*}T_{2})S_{2} = diag(4, 1)', cx, 254, { size: 14, color: K.hi });
        fade(ctx, p.es, () => {
          tx(ctx, 'S_{2}: E(4, T_{1}^{*}T_{1}) = span(e_{1})', cx, 300, { size: 14, color: K.U });
          tx(ctx, '→ E(4, T_{2}^{*}T_{2}) = span(u_{1})', cx, 322, { size: 14, color: K.U });
          tx(ctx, 'and E(1, ·): span(e_{2}) → span(u_{2})', cx, 352, { size: 14, color: K.U });
          tx(ctx, 'eigenvalues 4, 1 with equal', cx, 392, { size: 14, color: K.e });
          tx(ctx, 'multiplicities:  sv = 2, 1 for both', cx, 414, { size: 14, color: K.e, bold: true });
        });
      });
    }, { fw: 1, su: 0, t1: 0, t2: 0, t3: 0, cv: 0, es: 0 });
    const n = F.note(s, 'By SVD (7.70) extended via 6.35 to full ONBs of V: T_{1} e_{k} = s_{k} f_{k} and T_{2} u_{k} = s_{k} w_{k} for k = 1, …, n.');
    s.step('7E.13 (⇒) Suppose T<sub>1</sub>, T<sub>2</sub> ∈ L(V) share singular values s<sub>1</sub> ≥ ⋯ ≥ s<sub>n</sub> ≥ 0 (m of them positive).', t => {
      F.say(t, n, 'By SVD (7.70) extended via 6.35 to full ONBs of V: T_{1} e_{k} = s_{k} f_{k} and T_{2} u_{k} = s_{k} w_{k} for k = 1, …, n.');
    });
    s.step('7E.13 (⇒) Define S<sub>2</sub> ∈ L(V) by S<sub>2</sub> e<sub>k</sub> = u<sub>k</sub> and S<sub>1</sub> ∈ L(V) by S<sub>1</sub> w<sub>k</sub> = f<sub>k</sub> for k = 1, …, n.', t => {
      t.to(L, { su: 1 }, { dur: 1.2 });
      F.say(t, n, 'Because each maps an ONB of V to an ONB of V, Theorem 7.53(d) guarantees that S_{1} and S_{2} are unitary.');
    });
    s.step('7E.13 (⇒) Check action on basis e<sub>1</sub>, …, e<sub>n</sub>: (S<sub>1</sub> T<sub>2</sub> S<sub>2</sub>) e<sub>k</sub> = S<sub>1</sub>(T<sub>2</sub> u<sub>k</sub>) = S<sub>1</sub>(s<sub>k</sub> w<sub>k</sub>) = s<sub>k</sub> f<sub>k</sub> = T<sub>1</sub> e<sub>k</sub>.', t => {
      t.to(L, { t1: 1 }, { dur: 0.7 });
      t.to(L, { t2: 1 }, { dur: 0.7 });
      t.to(L, { t3: 1 }, { dur: 0.7 });
      F.say(t, n, 'By linearity, T_{1} = S_{1} T_{2} S_{2}.');
    });
    s.step('7E.13 (⇐) Conversely, assume T<sub>1</sub> = S<sub>1</sub> T<sub>2</sub> S<sub>2</sub> with S<sub>1</sub>, S<sub>2</sub> unitary (so S<sub>1</sub><sup>∗</sup> S<sub>1</sub> = I and S<sub>2</sub><sup>∗</sup> = S<sub>2</sub><sup>−1</sup>).', t => {
      t.to(L, { t1: 0, t2: 0, t3: 0, cv: 1 }, { dur: 1 });
      F.say(t, n, 'T_{1}^{∗} T_{1} = (S_{1} T_{2} S_{2})^{∗} (S_{1} T_{2} S_{2}) = S_{2}^{∗} T_{2}^{∗} (S_{1}^{∗} S_{1}) T_{2} S_{2} = S_{2}^{−1} (T_{2}^{∗} T_{2}) S_{2}.');
    });
    s.step('7E.13 (⇐) For every α ≥ 0, v ↦ S<sub>2</sub> v is a vector space isomorphism from E(α, T<sub>1</sub><sup>∗</sup> T<sub>1</sub>) onto E(α, T<sub>2</sub><sup>∗</sup> T<sub>2</sub>).', t => {
      t.to(L, { es: 1 }, { dur: 1.2 });
      F.say(t, n, 'Hence T_{1}^{∗} T_{1} and T_{2}^{∗} T_{2} have the exact same eigenvalues and multiplicities, so T_{1}, T_{2} have the same singular values.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7E.14-7E.15
  (function () {
    if (!document.getElementById('s-7e14-7e15-lower-stretch-and-eigenvalue-sandwich')) return;
    const s = new Scene('#s-7e14-7e15-lower-stretch-and-eigenvalue-sandwich');
    F.title(s, 'Exercises 7E.14-7E.15: s_{n}‖v‖ ≤ ‖Tv‖, and every eigenvalue obeys s_{1} ≥ |λ| ≥ s_{n}');
    // T = [[2, 1], [0, 1]]: T^*T = [[4, 2], [2, 2]], eigenvalues 3 ± √5, so s_1 = 2.288, s_2 = 0.874;
    // e_1 at 31.72°, e_2 at 121.72°.  v at 100°: <v, e_1> = 0.370, <v, e_2> = 0.929, ‖Tv‖ = 1.173.
    const T = [[2, 1], [0, 1]], s1 = 2.2882, s2 = 0.8740, th = 31.7175;
    const e1 = ang(th), e2 = angP(th), v = ang(100), Tv = mul(T, v);
    const c1 = ip(v, e1), c2 = ip(v, e2);
    const P = plane({ x: 40, y: 76, w: 342, h: 290, xr: [-2.5, 2.5], yr: [-2.45, 2.45] });
    const NX = u => 450 + 175 * u;
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 22, 50, 378, 422, { title: 'T = [[2, 1], [0, 1]]:  s_{1} = 2.29,  s_{2} = 0.87', color: K.T });
      P.draw(ctx);
      const A = at(P);
      // the annulus s_2 ≤ ‖Tw‖ ≤ s_1 for unit w
      ctx.save(); ctx.beginPath(); ctx.arc(...A(0, 0), s1 * P.k, 0, 2 * PI); ctx.arc(...A(0, 0), s2 * P.k, 0, 2 * PI, true);
      ctx.globalAlpha *= 0.1; ctx.fillStyle = K.s; ctx.fill(); ctx.restore();
      circ(ctx, ...A(0, 0), s1 * P.k, K.s, { dash: [5, 4], width: 1.4 });
      circ(ctx, ...A(0, 0), s2 * P.k, K.s, { dash: [5, 4], width: 1.4 });
      circ(ctx, ...A(0, 0), P.k, C.GREY_B, { dash: [2, 3], width: 1.2 });
      ell(ctx, P, T, K.w, { width: 2.2 });
      lab(ctx, P, [-1.95, -1.95], 0, 0, 'radius s_{1}', K.s, { size: 13.5 });
      lab(ctx, P, [1.95, -2.22], 0, 0, 'T(unit circle)', K.w, { size: 13.5 });
      // 7E.14: ONB of T^*T eigenvectors and a unit v
      fade(ctx, 1 - p.eg, () => {
        line(ctx, P, ...e1, K.U, { width: 1.3 });
        line(ctx, P, ...e2, K.U, { width: 1.3 });
        const p1 = sc(c1, e1), p2 = sc(c2, e2);
        seg(ctx, ...A(...v), ...A(...p1), C.GREY_C, { width: 1.2, dash: [3, 3] });
        seg(ctx, ...A(...v), ...A(...p2), C.GREY_C, { width: 1.2, dash: [3, 3] });
        dot(ctx, ...A(...p1), K.s, 4); dot(ctx, ...A(...p2), K.s, 4);
        lab(ctx, P, p1, 8, 10, '0.37', K.s, { size: 13 });
        lab(ctx, P, p2, -8, -6, '0.93', K.s, { size: 13 });
        vec(ctx, ...A(0, 0), ...A(...e1), K.v, { width: 2, head: 8 });
        vec(ctx, ...A(0, 0), ...A(...e2), K.v, { width: 2, head: 8 });
        lab(ctx, P, e1, 8, 8, 'e_{1}', K.v);
        lab(ctx, P, e2, -6, 12, 'e_{2}', K.v);
        fade(ctx, 0.3 + 0.7 * p.tv, () => {
          vec(ctx, ...A(0, 0), ...A(...Tv), K.w, { width: 3 });
          lab(ctx, P, Tv, 8, -6, 'Tv', K.w, { bold: true });
        });
        vec(ctx, ...A(0, 0), ...A(...v), K.v, { width: 3.4 });
        lab(ctx, P, v, -8, -6, 'v', K.v, { bold: true, size: 16 });
        tx(ctx, 'v = 0.37e_{1} + 0.93e_{2},  ‖v‖ = 1', 211, 396, { size: 14, color: K.v });
        fade(ctx, 0.25 + 0.75 * p.tv, () => {
          tx(ctx, '‖Tv‖ = 1.17  ≥  s_{2}‖v‖ = 0.87', 211, 424, { size: 15, color: K.hi, bold: true });
          tx(ctx, 'Tv lies outside the circle of radius s_{2}', 211, 450, { size: 13.5, color: C.GREY_A });
        });
      });
      // 7E.15: a unit eigenvector
      fade(ctx, p.eg, () => {
        line(ctx, P, 1, 0, K.U, { width: 1.3 });
        fade(ctx, p.nm, () => circ(ctx, ...A(0, 0), 2 * P.k, K.e, { dash: [7, 4], width: 2 }));
        vec(ctx, ...A(0, 0), ...A(2, 0), K.w, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3.6 });
        lab(ctx, P, [1, 0], -2, 16, 'v', K.v, { bold: true, size: 16 });
        lab(ctx, P, [2, 0], -4, -14, 'Tv = 2v', K.w, { bold: true });
        tx(ctx, 'u = (3, 0),  v = u/‖u‖ = (1, 0),  λ = 2', 211, 396, { size: 14, color: K.v });
        fade(ctx, 0.25 + 0.75 * p.nm, () => tx(ctx, '‖Tv‖ = ‖2v‖ = |2| ‖v‖ = 2 = |λ|', 211, 424, { size: 15, color: K.e, bold: true }));
        fade(ctx, p.sw, () => tx(ctx, 'circle of radius |λ| inside the annulus', 211, 450, { size: 13.5, color: K.hi }));
      });
      // ---- right: Parseval bars (7E.14)
      panel(ctx, 410, 50, 528, 422, { title: '', color: K.v });
      fade(ctx, 0.5 + 0.5 * (1 - p.eg), () => {
        tx(ctx, '7E.14   ‖Tv‖^{2} = Σ s_{k}^{2} |⟨v, e_{k}⟩|^{2}', 674, 72, { size: 15, color: K.v, bold: true });
        const tc = [520, 640, 760, 870], ty = 102;
        ['', 's_{k}^{2}', '|⟨v, e_{k}⟩|^{2}', 'product'].forEach((h, i) => tx(ctx, h, tc[i], ty, { size: 13.5, color: C.GREY_B }));
        [['k = 1', '5.24', '0.14', '0.72'], ['k = 2', '0.76', '0.86', '0.66']].forEach((r, j) => r.forEach((c, i) => {
          tx(ctx, c, tc[i], ty + 24 * (j + 1), { size: 14, color: [C.GREY_B, K.e, K.v, K.w][i] });
        }));
        tx(ctx, 'Parseval: 0.14 + 0.86 = 1 = ‖v‖^{2}', 760, 174, { size: 13.5, color: K.v });
        const bx = 440, kb = 210;
        fade(ctx, 0.2 + 0.8 * p.tv, () => {
          tx(ctx, '‖Tv‖^{2} = 0.72 + 0.66 = 1.38', bx, 200, { size: 14, color: K.w, align: 'left' });
          bar(ctx, bx, 222, 0.7169, kb, K.w, 18, '0.72');
          bar(ctx, bx + 0.7169 * kb, 222, 0.6593, kb, C.TEAL_E, 18, '0.66');
          tx(ctx, 's_{2}^{2}‖v‖^{2} = 0.10 + 0.66 = 0.76', bx, 252, { size: 14, color: K.s, align: 'left' });
          bar(ctx, bx, 274, 0.1046, kb, K.s, 18);
          bar(ctx, bx + 0.1046 * kb, 274, 0.6593, kb, C.GREEN_E, 18, '0.66');
          seg(ctx, bx + 0.7639 * kb, 212, bx + 0.7639 * kb, 284, K.hi, { width: 1.8, dash: [4, 3] });
          tx(ctx, 's_{1}^{2} ≥ s_{2}^{2} only shrinks', bx + 268, 274, { size: 13.5, color: C.GREY_A, align: 'left' });
          tx(ctx, 'the first term', bx + 268, 292, { size: 13.5, color: C.GREY_A, align: 'left' });
        });
      });
      // ---- right: number line (7E.15)
      seg(ctx, 420, 306, 928, 306, C.GREY_D, { width: 1 });
      fade(ctx, 0.5 + 0.5 * p.eg, () => {
        tx(ctx, '7E.15   where |λ| can sit', 674, 330, { size: 15, color: K.e, bold: true });
        const ny = 392;
        ctx.save(); ctx.globalAlpha *= 0.16 + 0.14 * p.sw; ctx.fillStyle = K.s; ctx.fillRect(NX(s2), ny - 14, NX(s1) - NX(s2), 28); ctx.restore();
        seg(ctx, NX(-0.05), ny, NX(2.65), ny, C.GREY_C, { width: 1.4 });
        [0, 1, 2].forEach(u => { seg(ctx, NX(u), ny - 4, NX(u), ny + 4, C.GREY_C, { width: 1.3 }); tx(ctx, String(u), NX(u), ny + 22, { size: 13, color: C.GREY_B }); });
        seg(ctx, NX(s2), ny - 16, NX(s2), ny + 16, K.s, { width: 2 });
        seg(ctx, NX(s1), ny - 16, NX(s1), ny + 16, K.s, { width: 2 });
        tx(ctx, 's_{2} = 0.87', NX(s2), ny - 30, { size: 13.5, color: K.s });
        tx(ctx, 's_{1} = 2.29', NX(s1), ny - 30, { size: 13.5, color: K.s });
        fade(ctx, p.nm, () => {
          dot(ctx, NX(2), ny, K.e, 7);
          tx(ctx, '|λ| = 2', NX(2), ny + 44, { size: 14, color: K.e, bold: true });
          dot(ctx, NX(1), ny, K.e, 5, { hollow: true });
          tx(ctx, 'other eigenvalue 1', NX(1), ny + 44, { size: 13.5, color: K.e });
        });
        fade(ctx, p.sw, () => tx(ctx, 's_{1} = 2.29 ≥ |λ| = 2 ≥ 0.87 = s_{2}', 674, 458, { size: 15, color: K.hi, bold: true }));
      });
    }, { tv: 0, eg: 0, nm: 0, sw: 0 });
    const n = F.note(s, 'For any v ∈ V, Parseval (6.30b) gives ‖v‖^{2} = Σ_{k=1}^{n} |⟨v, e_{k}⟩|^{2}.');
    s.step('7E.14 Choose ONB e<sub>1</sub>, …, e<sub>n</sub> of V with (T<sup>∗</sup> T)e<sub>k</sub> = s<sub>k</sub><sup>2</sup> e<sub>k</sub> where s<sub>1</sub> ≥ ⋯ ≥ s<sub>n</sub> ≥ 0 (as in the proof of 7.70).', t => {
      F.say(t, n, 'For any v ∈ V, Parseval (6.30b) gives ‖v‖^{2} = Σ_{k=1}^{n} |⟨v, e_{k}⟩|^{2}.');
    });
    s.step('7E.14 Expand ‖Tv‖<sup>2</sup> = ⟨Tv, Tv⟩ = ⟨(T<sup>∗</sup> T)v, v⟩ in the ONB e<sub>1</sub>, …, e<sub>n</sub>:', t => {
      t.to(L, { tv: 1 }, { dur: 1.4 });
      F.say(t, n, '‖Tv‖^{2} = Σ_{k=1}^{n} s_{k}^{2} |⟨v, e_{k}⟩|^{2} ≥ Σ_{k=1}^{n} s_{n}^{2} |⟨v, e_{k}⟩|^{2} = s_{n}^{2} ‖v‖^{2}, so ‖Tv‖ ≥ s_{n} ‖v‖.');
    });
    s.step('7E.15 Let T ∈ L(V) have singular values s<sub>1</sub> ≥ ⋯ ≥ s<sub>n</sub> and let λ ∈ F be an eigenvalue of T.', t => {
      t.to(L, { eg: 1 }, { dur: 1.2 });
      F.say(t, n, 'Pick an eigenvector u ≠ 0 with Tu = λ u, and normalize v = u / ‖u‖ so that ‖v‖ = 1 and Tv = λ v.');
    });
    s.step('7E.15 Compute the norm of Tv using homogeneity:', t => {
      t.to(L, { nm: 1 }, { dur: 1 });
      F.say(t, n, '‖Tv‖ = ‖λ v‖ = |λ| ‖v‖ = |λ|.');
    });
    s.step('7E.15 By Exercise 7E.4, {‖Tw‖ : ‖w‖ = 1} = [s<sub>n</sub>, s<sub>1</sub>] (or combine 7E.14 with ‖Tw‖ ≤ s<sub>1</sub> ‖w‖).', t => {
      t.to(L, { sw: 1 }, { dur: 1 });
      F.say(t, n, 'Since ‖v‖ = 1, |λ| = ‖Tv‖ lies in [s_{n}, s_{1}], proving s_{1} ≥ |λ| ≥ s_{n}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7E.16-7E.17
  (function () {
    if (!document.getElementById('s-7e16-7e17-adjoint-pseudoinverse-commutation')) return;
    const s = new Scene('#s-7e16-7e17-adjoint-pseudoinverse-commutation');
    F.title(s, 'Exercises 7E.16-7E.17: (T^{*})^{†} = (T^{†})^{*}, and T = T^{*} exactly when T^{†} is self-adjoint');
    // T v = 2<v, e_1> f_1 with e_1 = (0.6, 0.8) in V = R^2, f_1 = (1, 0) in W = R^2 (m = 1, s_1 = 2).
    // v = (1, 0.5), w = (1, 1): Tv = (2, 0), T^*w = (1.2, 1.6), T^†w = (0.3, 0.4), (T^*)^†v = (T^†)^*v = (0.5, 0).
    const e1 = [0.6, 0.8], v = [1, 0.5], w = [1, 1];
    const PV = plane({ x: 36, y: 84, w: 206, h: 206, xr: [-2.1, 2.1], yr: [-2.1, 2.1] });
    const PW = plane({ x: 250, y: 84, w: 206, h: 206, xr: [-2.1, 2.1], yr: [-2.1, 2.1] });
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 22, 50, 446, 422, { color: K.v });
      tx(ctx, 'V = R^{2}', PV.x + PV.w / 2, 70, { size: 15, color: K.v, font: 'sans', bold: true });
      tx(ctx, 'W = R^{2}', PW.x + PW.w / 2, 70, { size: 15, color: K.w, font: 'sans', bold: true });
      PV.draw(ctx); PW.draw(ctx);
      const A = at(PV), B = at(PW);
      // V: range T^* = span e_1, null T = its perp
      line(ctx, PV, ...e1, K.U, { width: 2.4 });
      line(ctx, PV, -0.8, 0.6, K.bad, { width: 1.6, dash: [6, 4] });
      line(ctx, PW, 1, 0, K.U, { width: 2.4 });
      line(ctx, PW, 0, 1, K.bad, { width: 1.6, dash: [6, 4] });
      lab(ctx, PV, [-1.35, 1.85], 0, 0, 'null T', K.bad, { size: 13 });
      lab(ctx, PW, [0.62, 1.9], 0, 0, 'null T^{*}', K.bad, { size: 13 });
      lab(ctx, PW, [-1.4, 0.25], 0, 0, 'range T', K.U, { size: 13 });
      vec(ctx, ...A(0, 0), ...A(...e1), K.v, { width: 2.2, head: 8 });
      lab(ctx, PV, e1, -8, -4, 'e_{1}', K.v);
      vec(ctx, ...B(0, 0), ...B(1, 0), K.w, { width: 2.2, head: 8 });
      lab(ctx, PW, [1, 0], -2, 14, 'f_{1}', K.w);
      // v and Tv
      vec(ctx, ...A(0, 0), ...A(...v), K.v, { width: 3.2 });
      lab(ctx, PV, v, 8, 6, 'v', K.v, { bold: true });
      fade(ctx, 1 - 0.6 * p.ad, () => {
        vec(ctx, ...B(0, 0), ...B(2, 0), K.T, { width: 2.6, head: 9 });
        lab(ctx, PW, [2, 0], -4, -14, 'Tv', K.T, { align: 'right' });
      });
      // w, T^*w, T^†w
      fade(ctx, p.ad, () => {
        vec(ctx, ...B(0, 0), ...B(...w), K.w, { width: 3.2 });
        lab(ctx, PW, w, 6, -6, 'w', K.w, { bold: true });
        vec(ctx, ...A(0, 0), ...A(1.2, 1.6), K.phi, { width: 2.4, head: 9 });
        lab(ctx, PV, [1.2, 1.6], 8, 4, 'T^{*}w', K.phi);
        vec(ctx, ...B(0, 0), ...B(0.5, 0), K.phi, { width: 3, head: 9, u: p.ad });
        lab(ctx, PW, [0.5, 0], 0, 34, '(T^{*})^{†}v', K.phi);
      });
      fade(ctx, p.pd, () => {
        vec(ctx, ...A(0, 0), ...A(0.3, 0.4), K.T, { width: 3, head: 8 });
        lab(ctx, PV, [0.3, 0.4], -10, -6, 'T^{†}w', K.T);
      });
      fade(ctx, p.eq, () => {
        circ(ctx, ...B(0.5, 0), 8, K.hi, { width: 2.4 });
        lab(ctx, PW, [0.5, 0], 0, 52, '= (T^{†})^{*}v', K.hi);
      });
      tx(ctx, 'Tv = 2⟨v, e_{1}⟩f_{1}:  m = 1, s_{1} = 2', 245, 310, { size: 14.5, color: K.T });
      tx(ctx, 'T = 0 would give T^{*} = T^{†} = 0', 245, 334, { size: 13, color: C.GREY_B });
      fade(ctx, 0.2 + 0.8 * p.ad, () => {
        tx(ctx, 'T^{*}w = 2⟨w, f_{1}⟩e_{1}:  roles of e, f swap', 245, 362, { size: 14, color: K.phi });
        tx(ctx, '(T^{*})^{†}v = (1/2)⟨v, e_{1}⟩f_{1}', 245, 386, { size: 14, color: K.phi });
      });
      fade(ctx, 0.2 + 0.8 * p.pd, () => {
        tx(ctx, 'T^{†}w = (1/2)⟨w, f_{1}⟩e_{1}', 245, 414, { size: 14, color: K.T });
        tx(ctx, '⟨T^{†}w, v⟩ = 0.3 + 0.2 = 0.5 = ⟨w, (0.5, 0)⟩', 245, 440, { size: 14, color: K.hi });
      });
      // ---- right: the matrices
      panel(ctx, 478, 50, 460, 422, { title: 'the four maps as matrices', color: K.T });
      const cell = (x, y, name, cells, col, a = 1) => fade(ctx, a, () => {
        tx(ctx, name, x, y + 22, { size: 14.5, color: col, align: 'right' });
        matrix(ctx, x + 8, y, cells, { cw: 42, ch: 22, size: 14, color: () => col });
      });
      cell(574, 86, 'M(T) =', [['1.2', '1.6'], ['0', '0']], K.T);
      cell(800, 86, 'M(T^{*}) =', [['1.2', '0'], ['1.6', '0']], K.phi, 0.2 + 0.8 * p.ad);
      cell(574, 156, 'M(T^{†}) =', [['0.3', '0'], ['0.4', '0']], K.T, 0.2 + 0.8 * p.pd);
      cell(800, 156, 'M((T^{*})^{†}) =', [['0.3', '0.4'], ['0', '0']], K.phi, 0.2 + 0.8 * p.ad);
      cell(800, 226, 'M((T^{†})^{*}) =', [['0.3', '0.4'], ['0', '0']], K.T, 0.2 + 0.8 * p.pd);
      fade(ctx, p.pd, () => tx(ctx, 'transpose', 708, 226 + 22, { size: 13.5, color: C.GREY_B }));
      fade(ctx, p.pd, () => vec(ctx, 668, 202, 712, 232, C.GREY_B, { width: 1.4, head: 7 }));
      fade(ctx, p.eq, () => {
        box(ctx, 804, 152, 92, 52, K.hi);
        box(ctx, 804, 222, 92, 52, K.hi);
        tx(ctx, 'equal:  (T^{*})^{†} = (T^{†})^{*}', 708, 300, { size: 15, color: K.hi, bold: true });
      });
      seg(ctx, 492, 322, 924, 322, C.GREY_D, { width: 1 });
      fade(ctx, 0.25 + 0.75 * p.sa, () => {
        tx(ctx, '7E.17  T = T^{*} on R^{2}:', 590, 352, { size: 14.5, color: K.v, align: 'center' });
        cell(560, 372, 'T =', [['1', '1'], ['1', '1']], K.T);
        cell(800, 372, 'T^{†} =', [['0.25', '0.25'], ['0.25', '0.25']], K.T);
        tx(ctx, 'sv(T) = 2, 0;  T^{†} = (1/2)⟨·, e_{1}⟩e_{1},  e_{1} = (1, 1)/√2', 708, 438, { size: 13.5, color: K.e });
        tx(ctx, 'symmetric in, symmetric out: T^{†} is self-adjoint', 708, 460, { size: 14, color: K.hi });
      });
    }, { ad: 0, pd: 0, eq: 0, sa: 0 });
    const n = F.note(s, 'Write SVD (7.70) Tv = Σ_{k=1}^{m} s_{k} ⟨v, e_{k}⟩ f_{k} with s_{1} ≥ ⋯ ≥ s_{m} > 0.');
    s.step('7E.16 If T = 0, then T<sup>∗</sup> = 0 and T<sup>†</sup> = 0, so (T<sup>∗</sup>)<sup>†</sup> = 0 = (T<sup>†</sup>)<sup>∗</sup>; now assume T ≠ 0.', t => {
      F.say(t, n, 'Write SVD (7.70) Tv = Σ_{k=1}^{m} s_{k} ⟨v, e_{k}⟩ f_{k} with s_{1} ≥ ⋯ ≥ s_{m} > 0.');
    });
    s.step('7E.16 By 7.77, T<sup>∗</sup> w = Σ<sub>k=1</sub><sup>m</sup> s<sub>k</sub> ⟨w, f<sub>k</sub>⟩ e<sub>k</sub>; by Ex 7E.8, this is an SVD of T<sup>∗</sup> with the roles of e<sub>k</sub> and f<sub>k</sub> swapped.', t => {
      t.to(L, { ad: 1 }, { dur: 1.4 });
      F.say(t, n, 'Applying Theorem 7.75 (eq. 7.78) to T^{∗} immediately gives (T^{∗})^{†} v = Σ_{k=1}^{m} (1/s_{k}) ⟨v, e_{k}⟩ f_{k}.');
    });
    s.step('7E.16 Next compute (T<sup>†</sup>)<sup>∗</sup> v from T<sup>†</sup> w = Σ<sub>k=1</sub><sup>m</sup> (1/s<sub>k</sub>) ⟨w, f<sub>k</sub>⟩ e<sub>k</sub> (eq. 7.78):', t => {
      t.to(L, { pd: 1 }, { dur: 1.2 });
      F.say(t, n, '⟨T^{†} w, v⟩ = Σ_{k=1}^{m} (1/s_{k})⟨w,f_{k}⟩⟨e_{k},v⟩ = ⟨w, Σ_{k=1}^{m} (1/s_{k})⟨v,e_{k}⟩ f_{k}⟩.');
    });
    s.step('7E.16 Both (T<sup>∗</sup>)<sup>†</sup> and (T<sup>†</sup>)<sup>∗</sup> equal the exact same map v ↦ Σ<sub>k=1</sub><sup>m</sup> (1/s<sub>k</sub>) ⟨v, e<sub>k</sub>⟩ f<sub>k</sub>.', t => {
      t.to(L, { eq: 1 }, { dur: 1 });
      F.say(t, n, 'Hence (T^{∗})^{†} = (T^{†})^{∗}.');
    });
    s.step('7E.17 For T ∈ L(V): if T = T<sup>∗</sup>, Ex 7E.16 gives (T<sup>†</sup>)<sup>∗</sup> = (T<sup>∗</sup>)<sup>†</sup> = T<sup>†</sup>, so T<sup>†</sup> is self-adjoint.', t => {
      t.to(L, { sa: 1 }, { dur: 1 });
      F.say(t, n, 'Conversely, if T^{†} is self-adjoint, applying (⇒) to T^{†} and Ex 6C.23 ((T^{†})^{†} = T) shows T = T^{∗}.');
    });
    s.done();
  })();
})();
