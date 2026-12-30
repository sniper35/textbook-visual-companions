/* Axler, Linear Algebra Done Right 4e, ch07x13 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, matrix, fade, lerp, clamp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue/singular value pink, polynomial orange, functional maroon, bad red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI, R2 = Math.SQRT2;

  // ---------------------------------------------------------------- small helpers
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  function circ(ctx, x, y, r, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * PI);
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The image of the unit circle under the 2 x 2 matrix M (rows), drawn in plane P.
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
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  function bar(ctx, x, y, v, k, color, h = 14) {
    if (v <= 0) return;
    ctx.save(); ctx.globalAlpha *= 0.85; ctx.fillStyle = color; ctx.fillRect(x, y - h / 2, v * k, h); ctx.restore();
  }
  // Graph of f over [a, b] in plane G, drawn up to fraction u.
  function curve(ctx, G, f, a, b, color, o = {}) {
    const u = o.u ?? 1, n = 120;
    if (u <= 0.001) return;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.setLineDash(o.dash || []); ctx.beginPath();
    for (let i = 0; i <= n * u; i++) { const x = a + (b - a) * i / n, X = G.X(x), Y = G.Y(f(x)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
    ctx.stroke(); ctx.restore();
  }
  // Rayleigh quotient <Av, v> of the symmetric 2 x 2 matrix A at v = (cos d, sin d), d in degrees.
  const rq = A => d => { const c = Math.cos(d * PI / 180), s = Math.sin(d * PI / 180); return A[0][0] * c * c + 2 * A[0][1] * c * s + A[1][1] * s * s; };
  // Singular values of a 2 x 2 matrix.
  function sv2(M) {
    const f = M[0][0] ** 2 + M[0][1] ** 2 + M[1][0] ** 2 + M[1][1] ** 2, d = M[0][0] * M[1][1] - M[0][1] * M[1][0];
    const r = Math.sqrt(Math.max(0, f * f - 4 * d * d));
    return [Math.sqrt((f + r) / 2), Math.sqrt(Math.max(0, (f - r) / 2))];
  }
  const mm = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, a, k) => s + a * B[k][j], 0)));
  const mv = (A, x) => A.map(r => r.reduce((s, a, k) => s + a * x[k], 0));

  // An oblique view of R^3: e_1 to the right, e_2 up, e_3 toward the viewer (down and left).
  function view3(O, k) {
    const pr = (x, y, z) => [O[0] + k * (x - 0.45 * z), O[1] - k * (y - 0.33 * z)];
    const Pm = [[k, 0, -0.45 * k], [0, -k, 0.33 * k]];
    return { O, k, pr, Pm, p: a => pr(a[0], a[1], a[2]) };
  }
  // Outline of M(unit ball) in view V (M: 3 x 3 rows).
  function sil(ctx, V, M, color, o = {}) {
    const B = mm(V.Pm, M), G = [[0, 0], [0, 0]];
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) G[i][j] = B[i].reduce((s, a, q) => s + a * B[j][q], 0);
    ctx.save(); ctx.beginPath();
    for (let i = 0; i <= 160; i++) {
      const t = 2 * PI * i / 160, d = [Math.cos(t), Math.sin(t)], g = mv(G, d), n = Math.sqrt(d[0] * g[0] + d[1] * g[1]) || 1;
      const X = V.O[0] + g[0] / n, Y = V.O[1] + g[1] / n;
      i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
    }
    ctx.closePath();
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.1; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The curve cos(t) a + sin(t) b (a, b in R^3) in view V.
  function ring(ctx, V, a, b, color, o = {}) {
    ctx.save(); ctx.beginPath();
    for (let i = 0; i <= 120; i++) {
      const t = 2 * PI * i / 120, c = Math.cos(t), s = Math.sin(t);
      const [X, Y] = V.pr(c * a[0] + s * b[0], c * a[1] + s * b[1], c * a[2] + s * b[2]);
      i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
    }
    ctx.closePath();
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The parallelogram with corners +-r a +-r b in view V (a piece of the plane span(a, b)).
  function sheet(ctx, V, a, b, r, color, o = {}) {
    const P = (s, t) => V.pr(r * (s * a[0] + t * b[0]), r * (s * a[1] + t * b[1]), r * (s * a[2] + t * b[2]));
    poly(ctx, [P(1, 1), P(-1, 1), P(-1, -1), P(1, -1)], color, o);
  }
  const sc = (c, a) => a.map(x => c * x);

  // ---------------------------------------------------------------- Scene 1: 7F.12-7F.14
  (function () {
    if (!document.getElementById('s-7f12-7f14-positive-sandwich-and-projection-gap')) return;
    const s = new Scene('#s-7f12-7f14-positive-sandwich-and-projection-gap');
    F.title(s, 'Exercises 7F.12-7F.14: ||√T|| = √||T||, a norm sandwich for positive S, T, and the projection gap');
    // 7F.12: T = [[3.4, 1.2], [1.2, 1.6]] has Te_1 = 4e_1, Te_2 = e_2 for e_1 = (2, 1)/√5, e_2 = (-1, 2)/√5;
    // its positive square root is [[1.8, 0.4], [0.4, 1.2]] (eigenvalues 2 and 1).
    const PA = plane({ x: 34, y: 82, w: 272, h: 170, xr: [-3.9, 3.9], yr: [-2.4, 2.4] });
    const r5 = Math.sqrt(5), e1 = [2 / r5, 1 / r5], e2 = [-1 / r5, 2 / r5];
    const TA = [[3.4, 1.2], [1.2, 1.6]], RA = [[1.8, 0.4], [0.4, 1.2]];
    // 7F.13: S = diag(3, 1), T = [[1.25, 0.75], [0.75, 1.25]]: eig(S - T) = 2, -0.5 and eig(S + T) = 4.5, 2.
    const GB = plane({ x: 376, y: 84, w: 240, h: 232, xr: [0, 180], yr: [-3.6, 5], equal: false, grid: false });
    const S13 = [[3, 0], [0, 1]], T13 = [[1.25, 0.75], [0.75, 1.25]];
    const qS = rq(S13), qT = rq(T13), qD = d => qS(d) - qT(d), qP = d => qS(d) + qT(d);
    // 7F.14: in R^3, U = span(e_1, e_3) (dim 2), W = span(0, 1, 1)/√2 (dim 1), U ∩ W^⊥ = span(e_1).
    const V = view3([792, 212], 60);
    const L = F.layer(s, (ctx, p) => {
      // ---- 7F.12
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 296, 422, { title: '7F.12  ||√T|| = √||T||', color: K.T });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        circ(ctx, ...A(0, 0), PA.k, K.s, { dash: [5, 4], width: 1.4 });
        ell(ctx, PA, TA, K.w, { fill: K.w, fa: 0.1 });
        ell(ctx, PA, RA, K.T, { dash: [6, 4], width: 2 });
        vec(ctx, ...A(0, 0), ...A(4 * e1[0], 4 * e1[1]), K.w, { width: 2, head: 9 });
        vec(ctx, ...A(0, 0), ...A(2 * e1[0], 2 * e1[1]), K.T, { width: 2.4, head: 9 });
        vec(ctx, ...A(0, 0), ...A(...e1), K.v, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(...e2), K.v, { width: 3.2 });
        ra(ctx, ...A(0, 0), ...A(...e1), ...A(...e2), K.hi, 8);
        dot(ctx, ...A(4 * e1[0], 4 * e1[1]), K.e, 4.5);
        dot(ctx, ...A(2 * e1[0], 2 * e1[1]), K.e, 4.5);
        tx(ctx, 'Te_{1} = 4e_{1}', A(4 * e1[0], 4 * e1[1])[0] - 6, A(4 * e1[0], 4 * e1[1])[1] - 13, { size: 14, color: K.w, align: 'right' });
        tx(ctx, '√T e_{1} = 2e_{1}', A(2 * e1[0], 2 * e1[1])[0] + 6, A(2 * e1[0], 2 * e1[1])[1] + 16, { size: 14, color: K.T, align: 'left' });
        tx(ctx, 'e_{1}', A(...e1)[0] - 4, A(...e1)[1] + 15, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', A(...e2)[0] - 6, A(...e2)[1] - 4, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'T(circle)', PA.x + 4, PA.y + 12, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, '√T(circle)', PA.x + 4, PA.y + 32, { size: 13.5, color: K.T, align: 'left' });
        tx(ctx, 'T =', 70, 286, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 78, 264, [['3.4', '1.2'], ['1.2', '1.6']], { cw: 40, ch: 22, size: 14, color: () => K.T });
        tx(ctx, '√T =', 208, 286, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 216, 264, [['1.8', '0.4'], ['0.4', '1.2']], { cw: 40, ch: 22, size: 14, color: () => K.T });
        tx(ctx, 'e_{1} = (2, 1)/√5,   e_{2} = (-1, 2)/√5', 170, 334, { size: 13.5, color: K.v });
        tx(ctx, 'Te_{1} = 4e_{1},   Te_{2} = 1e_{2}', 170, 358, { size: 14, color: K.w });
        tx(ctx, '√T e_{1} = 2e_{1},   √T e_{2} = 1e_{2}', 170, 382, { size: 14, color: K.T });
        tx(ctx, '(√T)^{2} = T and √T ≥ 0 (7.39)', 170, 406, { size: 13.5, color: C.GREY_A });
        tx(ctx, '||T|| = s_{1} = 4,   ||√T|| = 2 = √4', 170, 438, { size: 15, color: K.s, bold: true });
      });
      // ---- 7F.13
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 328, 50, 302, 422, { title: '7F.13  ⟨Av, v⟩ around the unit circle', color: K.s });
        const G = (x, y) => [GB.X(x), GB.Y(y)];
        ctx.save(); ctx.globalAlpha *= 0.07 + 0.08 * p.d; ctx.fillStyle = K.s;
        ctx.fillRect(GB.x, GB.Y(3), GB.w, GB.Y(-3) - GB.Y(3)); ctx.restore();
        seg(ctx, GB.x, GB.Y(3), GB.x + GB.w, GB.Y(3), K.s, { width: 1.3, dash: [5, 4] });
        seg(ctx, GB.x, GB.Y(-3), GB.x + GB.w, GB.Y(-3), K.s, { width: 1.3, dash: [5, 4] });
        seg(ctx, GB.x, GB.Y(0), GB.x + GB.w, GB.Y(0), C.GREY_C, { width: 1.3 });
        seg(ctx, GB.x, GB.y, GB.x, GB.y + GB.h, C.GREY_C, { width: 1.3 });
        tx(ctx, 'M', GB.x - 6, GB.Y(3), { size: 14, color: K.s, align: 'right' });
        tx(ctx, '-M', GB.x - 6, GB.Y(-3), { size: 14, color: K.s, align: 'right' });
        tx(ctx, '0', GB.x - 6, GB.Y(0), { size: 13, color: C.GREY_B, align: 'right' });
        [[90, '90°'], [180, '180°']].forEach(([d, l]) => tx(ctx, l, GB.X(d), GB.Y(0) + 13, { size: 13, color: C.GREY_B }));
        tx(ctx, 'θ', GB.X(180) - 4, GB.Y(0) - 12, { size: 14, color: C.GREY_B, align: 'right' });
        curve(ctx, GB, qS, 0, 180, K.T, { width: 2.6 });
        curve(ctx, GB, qT, 0, 180, K.T, { width: 2.2, dash: [6, 4] });
        tx(ctx, 'S', ...G(176, qS(176) + 0.45), { size: 14, color: K.T });
        tx(ctx, 'T', ...G(45, qT(45) + 0.42), { size: 14, color: K.T });
        curve(ctx, GB, qD, 0, 180, C.WHITE, { width: 2.4, u: p.d });
        fade(ctx, p.d, () => tx(ctx, 'S - T', ...G(22, qD(22) - 0.55), { size: 14, color: C.WHITE }));
        fade(ctx, p.e, () => {
          curve(ctx, GB, qP, 0, 180, K.w, { width: 2.4 });
          tx(ctx, 'S + T', ...G(56, qP(56) + 0.45), { size: 14, color: K.w });
          const dM = 161.565, dm = 71.565, dP = 18.435;
          dot(ctx, ...G(dM, 2), K.e, 5); dot(ctx, ...G(dm, -0.5), K.e, 5);
          tx(ctx, 'λ = 2', G(dM, 2)[0] - 4, G(dM, 2)[1] + 18, { size: 13.5, color: K.e, align: 'right' });
          tx(ctx, 'λ = -0.5', G(dm, -0.5)[0], G(dm, -0.5)[1] + 16, { size: 13.5, color: K.e });
          dot(ctx, ...G(dP, 4.5), K.e, 5);
          dot(ctx, ...G(0, 4.25), K.hi, 5);
          tx(ctx, '4.5', G(dP, 4.5)[0] + 8, G(dP, 4.5)[1] - 10, { size: 13.5, color: K.e, align: 'left' });
        });
        tx(ctx, 'v = (cos θ, sin θ):  S = diag(3, 1),', 479, 338, { size: 13.5, color: K.T });
        tx(ctx, 'T = [[1.25, 0.75], [0.75, 1.25]] (eig 2, 0.5)', 479, 358, { size: 13.5, color: K.T });
        tx(ctx, '⟨Sv, v⟩, ⟨Tv, v⟩ ∈ [0, M],  M = max{3, 2} = 3', 479, 382, { size: 13.5, color: K.s });
        fade(ctx, p.d, () => tx(ctx, '⟨(S - T)v, v⟩ ∈ [-0.5, 2] ⊂ [-3, 3]', 479, 406, { size: 14, color: C.WHITE }));
        fade(ctx, p.e, () => {
          tx(ctx, 'eig(S - T) = 2, -0.5:  ||S - T|| = 2 ≤ 3', 479, 430, { size: 13.5, color: K.e });
          tx(ctx, 'u = e_{1}: ⟨(S + T)u, u⟩ = 4.25 ≥ 3,  ||S + T|| = 4.5', 479, 452, { size: 13, color: K.w });
        });
      });
      // ---- 7F.14
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 640, 50, 298, 422, { title: '7F.14  dim U = 2 > 1 = dim W in R^{3}', color: K.U });
        const w = [0, 1 / R2, 1 / R2], wp = [0, 1 / R2, -1 / R2];
        sheet(ctx, V, [1, 0, 0], [0, 0, 1], 1.45, K.U, { fa: 0.14, width: 1.6 });
        sheet(ctx, V, [1, 0, 0], wp, 1.45, K.U, { fa: 0.05 + 0.08 * p.g, width: 1.4, dash: [6, 4] });
        seg(ctx, ...V.p(sc(-2.1, w)), ...V.p(sc(2.1, w)), C.PURPLE, { width: 3 });
        tx(ctx, 'U', ...V.pr(-1.35, 0, 1.45), { size: 16, color: K.U, align: 'right' });
        tx(ctx, 'W^{⊥}', V.p(sc(1.5, wp))[0] + 4, V.p(sc(1.5, wp))[1] + 34, { size: 15, color: K.U, align: 'left' });
        tx(ctx, 'W', V.p(sc(2.1, w))[0] - 8, V.p(sc(2.1, w))[1], { size: 16, color: C.PURPLE, align: 'right' });
        fade(ctx, p.g, () => {
          seg(ctx, ...V.pr(-2, 0, 0), ...V.pr(2.1, 0, 0), K.hi, { width: 3.2 });
          tx(ctx, 'U ∩ W^{⊥}', ...V.pr(2.15, -0.28, 0), { size: 14, color: K.hi, align: 'right' });
        });
        fade(ctx, p.h, () => {
          vec(ctx, ...V.pr(0, 0, 0), ...V.pr(1, 0, 0), K.v, { width: 3.6 });
          dot(ctx, ...V.pr(0, 0, 0), K.bad, 5.5);
          tx(ctx, 'u = P_{U}u', V.pr(1, 0, 0)[0] - 4, V.pr(1, 0, 0)[1] - 14, { size: 14, color: K.v, align: 'center' });
          tx(ctx, 'P_{W}u = 0', V.O[0] - 10, V.O[1] + 16, { size: 14, color: K.bad, align: 'right' });
        });
        tx(ctx, 'U = span(e_{1}, e_{3}),  W = span((0, 1, 1)/√2)', 789, 356, { size: 13, color: K.U });
        fade(ctx, 0.35 + 0.65 * p.g, () => {
          tx(ctx, 'dim U + dim W^{⊥} = 2 + 2 = 4 > 3 = dim V', 789, 380, { size: 13.5, color: K.s });
          tx(ctx, 'U ∩ W^{⊥} = span(e_{1}) ≠ {0}  (2.43)', 789, 402, { size: 13.5, color: K.hi });
        });
        fade(ctx, p.h, () => {
          tx(ctx, '(P_{U} - P_{W})u = u - 0 = u,  ||u|| = 1', 789, 426, { size: 13.5, color: K.v });
          tx(ctx, '||P_{U} - P_{W}|| ≥ 1: the gap is never < 1', 789, 450, { size: 13.5, color: K.bad, bold: true });
        });
      });
    }, { a: 1, b: 0, c: 0, d: 0, e: 0, g: 0, h: 0 });
    const n = F.note(s, 'Unique positive root satisfies √(T)e_{k} = √(s_{k})e_{k} ⇒ by 7F.2, ‖√(T)‖ = √(s_{1}) = √(‖T‖).');
    s.step('7F.12 T ≥ 0 ⇒ ONB e<sub>1</sub>, …, e<sub>n</sub> with Te<sub>k</sub> = s<sub>k</sub> e<sub>k</sub> (s<sub>1</sub> ≥ ⋯ ≥ s<sub>n</sub> ≥ 0); by 7F.2, ‖T‖ = s<sub>1</sub>.', t => {
      F.say(t, n, 'Unique positive root satisfies √(T)e_{k} = √(s_{k})e_{k} ⇒ by 7F.2, ‖√(T)‖ = √(s_{1}) = √(‖T‖).');
    });
    s.step('7F.13 Let M = max{‖S‖, ‖T‖} for positive S, T; for any unit v, 0 ≤ ⟨Sv, v⟩ ≤ ‖Sv‖ ‖v‖ ≤ ‖S‖ ≤ M, and likewise 0 ≤ ⟨Tv, v⟩ ≤ M.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { d: 1 }, { dur: 1.4 });
      F.say(t, n, 'Subtracting gives −M ≤ ⟨Sv, v⟩ − ⟨Tv, v⟩ = ⟨(S − T)v, v⟩ ≤ M for every unit v ∈ V.');
    });
    s.step('7F.13 S − T is self-adjoint; every eigenvalue λ of S − T has a unit eigenvector v with λ = ⟨(S − T)v, v⟩, so |λ| ≤ M.', t => {
      t.to(L, { e: 1 }, { dur: 1.2 });
      F.say(t, n, 'By Ex 7F.2, ‖S − T‖ = max |λ| ≤ M; a unit u with Su = ‖S‖u gives ‖S + T‖ ≥ ⟨(S + T)u, u⟩ ≥ ‖S‖; same for T.');
    });
    s.step('7F.14 Suppose ‖P<sub>U</sub> − P<sub>W</sub>‖ &lt; 1; if dim U &gt; dim W, then dim U + dim W<sup>⊥</sup> = dim V + (dim U − dim W) &gt; dim V.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { g: 1 }, { dur: 1 });
      F.say(t, n, 'By dim(U + W^{⊥}) = dim U + dim W^{⊥} − dim(U ∩ W^{⊥}) ≤ dim V, the subspace U ∩ W^{⊥} is nonzero.');
    });
    s.step('7F.14 Pick unit vector u ∈ U ∩ W<sup>⊥</sup>: P<sub>U</sub> u = u and P<sub>W</sub> u = 0 ⇒ (P<sub>U</sub> − P<sub>W</sub>)u = u has norm 1, so ‖P<sub>U</sub> − P<sub>W</sub>‖ ≥ 1, a contradiction.', t => {
      t.to(L, { h: 1 }, { dur: 1 });
      F.say(t, n, 'By symmetry dim W > dim U is also impossible ⇒ dim U = dim W.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7F.15-7F.17
  (function () {
    if (!document.getElementById('s-7f15-7f17-polar-open-positive-and-riesz-isometry')) return;
    const s = new Scene('#s-7f15-7f17-polar-open-positive-and-riesz-isometry');
    F.title(s, 'Exercises 7F.15-7F.17: a polar decomposition on R^{3}, the open positive cone, and ||φ_{u}|| = ||u||');
    // 7F.15: sqrt(T^*T) = diag(2, 3, 1), and S (the cyclic shift) is the rotation by 120° about (1, 1, 1).
    const V = view3([232, 298], 39);
    const a3 = 1 / Math.sqrt(3);
    function rot(th) {   // Rodrigues: rotation by th about (1, 1, 1)/√3
      const c = Math.cos(th), sn = Math.sin(th), Kx = [[0, -a3, a3], [a3, 0, -a3], [-a3, a3, 0]];
      const K2 = mm(Kx, Kx);
      return [0, 1, 2].map(i => [0, 1, 2].map(j => (i === j ? 1 : 0) + sn * Kx[i][j] + (1 - c) * K2[i][j]));
    }
    // 7F.16: S = [[2, 1], [1, 2]] (eigenvalues 3, 1, so δ = 1), T = [[1.4, 1], [1, 2.3]], ||S - T|| = 0.6.
    const G6 = plane({ x: 520, y: 82, w: 222, h: 148, xr: [0, 180], yr: [-0.6, 3.4], equal: false, grid: false });
    const S16 = [[2, 1], [1, 2]], T16 = [[1.4, 1], [1, 2.3]], q6S = rq(S16), q6T = rq(T16);
    // 7F.17: u = (1.2, 1.6), ||u|| = 2.
    const P7 = plane({ x: 494, y: 304, w: 204, h: 162, xr: [-2.3, 2.3], yr: [-2.1, 2.1] });
    const u7 = [1.2, 1.6];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7F.15
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 448, 422, { title: '7F.15  T(z_{1}, z_{2}, z_{3}) = (z_{3}, 2z_{1}, 3z_{2})', color: K.T });
        const cw = 24, ch = 20, my = 110;
        const gold = () => K.T, diag = (r, c) => (r === c ? K.e : C.GREY_C);
        fade(ctx, 1 - p.m, () => {
          tx(ctx, 'M(T)', 98, 98, { size: 14, color: K.T });
          matrix(ctx, 62, my, [['0', '0', '1'], ['2', '0', '0'], ['0', '3', '0']], { cw, ch, size: 14, color: gold });
          tx(ctx, 'M(T^{*}) = M(T)^{t}', 246, 98, { size: 14, color: K.phi });
          matrix(ctx, 210, my, [['0', '2', '0'], ['0', '0', '3'], ['1', '0', '0']], { cw, ch, size: 14, color: () => K.phi });
          tx(ctx, 'M(T^{*}T)', 394, 98, { size: 14, color: K.T });
          matrix(ctx, 358, my, [['4', '0', '0'], ['0', '9', '0'], ['0', '0', '1']], { cw, ch, size: 14, color: diag });
        });
        fade(ctx, p.m, () => {
          tx(ctx, 'M(T)', 98, 98, { size: 14, color: K.T });
          matrix(ctx, 62, my, [['0', '0', '1'], ['2', '0', '0'], ['0', '3', '0']], { cw, ch, size: 14, color: gold });
          tx(ctx, '=', 160, my + 30, { size: 18, color: C.GREY_A });
          tx(ctx, 'M(S)', 220, 98, { size: 14, color: K.T });
          matrix(ctx, 184, my, [['0', '0', '1'], ['1', '0', '0'], ['0', '1', '0']], { cw, ch, size: 14, color: (r, c) => (c === (r + 2) % 3 ? K.hi : C.GREY_C) });
          tx(ctx, '·', 280, my + 30, { size: 20, color: C.GREY_A });
          tx(ctx, 'M(√(T^{*}T))', 340, 98, { size: 14, color: K.T });
          matrix(ctx, 304, my, [['2', '0', '0'], ['0', '3', '0'], ['0', '0', '1']], { cw, ch, size: 14, color: diag });
        });
        // 3D picture: unit ball -> sqrt(T^*T)(ball) -> S sqrt(T^*T)(ball) = T(ball)
        const st = p.st, Dg = [[lerp(1, 2, st), 0, 0], [0, lerp(1, 3, st), 0], [0, 0, 1]];
        const M = mm(rot(2 * PI / 3 * p.rot), Dg);
        seg(ctx, ...V.pr(-2.6, 0, 0), ...V.pr(3, 0, 0), C.GREY_D, { width: 1.2 });
        seg(ctx, ...V.pr(0, -1.6, 0), ...V.pr(0, 3.3, 0), C.GREY_D, { width: 1.2 });
        seg(ctx, ...V.pr(0, 0, -3.3), ...V.pr(0, 0, 3.4), C.GREY_D, { width: 1.2 });
        fade(ctx, 0.25 + 0.75 * p.rot, () => seg(ctx, ...V.pr(-1.6, -1.6, -1.6), ...V.pr(2.6, 2.6, 2.6), K.hi, { width: 1.3, dash: [3, 4] }));
        sil(ctx, V, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], K.s, { dash: [5, 4], width: 1.4 });
        sil(ctx, V, M, K.w, { fill: K.w, fa: 0.1, width: 2.2 });
        const cols = [0, 1, 2].map(j => [M[0][j], M[1][j], M[2][j]]);
        ring(ctx, V, cols[0], cols[1], K.w, { width: 1.2, dash: [4, 4] });
        ring(ctx, V, cols[1], cols[2], K.w, { width: 1.2, dash: [4, 4] });
        ring(ctx, V, cols[0], cols[2], K.w, { width: 1.2, dash: [4, 4] });
        const colr = p.st > 0.02 ? K.w : K.v;
        cols.forEach(c => vec(ctx, ...V.pr(0, 0, 0), ...V.p(c), colr, { width: 3, head: 9 }));
        const lab = (c, str, dx, dy, al) => tx(ctx, str, V.p(c)[0] + dx, V.p(c)[1] + dy, { size: 14, color: colr, align: al });
        if (p.rot < 0.02) {
          lab(cols[0], st > 0.5 ? '2e_{1}' : 'e_{1}', 6, 14, 'left');
          lab(cols[1], st > 0.5 ? '3e_{2}' : 'e_{2}', 8, 2, 'left');
          lab(cols[2], 'e_{3}', -6, 10, 'right');
        } else if (p.rot > 0.98) {
          lab(cols[0], 'Te_{1} = 2e_{2}', -8, -4, 'right');
          lab(cols[1], 'Te_{2} = 3e_{3}', -10, 8, 'right');
          lab(cols[2], 'Te_{3} = e_{1}', 2, 20, 'left');
        }
        fade(ctx, p.rot, () => tx(ctx, 'axis (1, 1, 1)', ...V.pr(2.9, 2.9, 2.9), { size: 13.5, color: K.hi, align: 'left' }));
        fade(ctx, 1 - p.m, () => {
          tx(ctx, 'T^{*}(w_{1}, w_{2}, w_{3}) = (2w_{2}, 3w_{3}, w_{1})', 246, 412, { size: 14, color: K.phi });
          tx(ctx, 'T^{*}T(z_{1}, z_{2}, z_{3}) = (4z_{1}, 9z_{2}, z_{3})', 246, 436, { size: 14, color: K.T });
          tx(ctx, 'unit ball with e_{1}, e_{2}, e_{3}', 246, 458, { size: 13.5, color: K.s });
        });
        fade(ctx, p.m, () => {
          tx(ctx, '√(T^{*}T) stretches the axes by 2, 3, 1;  S = 120° turn', 246, 412, { size: 13.5, color: K.T });
          tx(ctx, 'S(w_{1}, w_{2}, w_{3}) = (w_{3}, w_{1}, w_{2}),  ||Sw|| = ||w||', 246, 436, { size: 13.5, color: K.hi });
          tx(ctx, 'semi-axes 2, 3, 1 = singular values of T', 246, 458, { size: 13.5, color: K.e });
        });
      });
      // ---- 7F.16
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 480, 50, 458, 212, { title: '7F.16  ⟨Sv, v⟩ ≥ δ||v||^{2}: nearby self-adjoint T stay positive', color: K.T });
        const G = (x, y) => [G6.X(x), G6.Y(y)];
        seg(ctx, G6.x, G6.Y(0), G6.x + G6.w, G6.Y(0), C.GREY_C, { width: 1.3 });
        seg(ctx, G6.x, G6.y, G6.x, G6.y + G6.h, C.GREY_C, { width: 1.3 });
        tx(ctx, '0', G6.x - 6, G6.Y(0), { size: 13, color: C.GREY_B, align: 'right' });
        tx(ctx, '3', G6.x - 6, G6.Y(3), { size: 13, color: C.GREY_B, align: 'right' });
        tx(ctx, '180°', G6.X(180), G6.Y(0) + 13, { size: 13, color: C.GREY_B });
        fade(ctx, p.bd, () => {
          ctx.save(); ctx.globalAlpha *= 0.16; ctx.fillStyle = K.hi; ctx.beginPath();
          for (let i = 0; i <= 90; i++) { const d = 2 * i; const [X, Y] = G(d, q6S(d) + 0.6); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
          for (let i = 90; i >= 0; i--) { const d = 2 * i; const [X, Y] = G(d, q6S(d) - 0.6); ctx.lineTo(X, Y); }
          ctx.closePath(); ctx.fill(); ctx.restore();
          curve(ctx, G6, q6T, 0, 180, K.w, { width: 2.2 });
          seg(ctx, G6.x, G6.Y(0.4), G6.x + G6.w, G6.Y(0.4), K.s, { width: 1.4, dash: [5, 4] });
          tx(ctx, '0.4', G6.x - 6, G6.Y(0.4) + 2, { size: 13, color: K.s, align: 'right' });
          tx(ctx, 'T', ...G(118, q6T(118) - 0.45), { size: 14, color: K.w });
        });
        seg(ctx, G6.x, G6.Y(1), G6.x + G6.w, G6.Y(1), K.e, { width: 1.2 + 1.2 * p.dl, dash: [6, 4] });
        tx(ctx, 'δ', G6.x - 6, G6.Y(1), { size: 14, color: K.e, align: 'right' });
        curve(ctx, G6, q6S, 0, 180, K.T, { width: 2.6 });
        tx(ctx, 'S', ...G(112, q6S(112) + 0.45), { size: 14, color: K.T });
        tx(ctx, '⟨Av, v⟩ at v = (cos θ, sin θ)', G6.x + G6.w / 2, 248, { size: 13, color: C.GREY_B });
        tx(ctx, 'S =', 786, 98, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 792, 78, [['2', '1'], ['1', '2']], { cw: 30, ch: 20, size: 14, color: () => K.T });
        tx(ctx, 'eig 3, 1', 868, 98, { size: 13.5, color: K.e, align: 'left' });
        fade(ctx, 0.4 + 0.6 * p.dl, () => tx(ctx, 'δ = λ_{min}(S) = 1 > 0', 842, 136, { size: 14, color: K.e }));
        fade(ctx, p.bd, () => {
          tx(ctx, 'T =', 786, 170, { size: 14.5, color: K.w, align: 'right' });
          matrix(ctx, 792, 150, [['1.4', '1'], ['1', '2.3']], { cw: 34, ch: 20, size: 14, color: () => K.w });
          tx(ctx, '||S - T|| = 0.6 < δ', 842, 210, { size: 13.5, color: K.hi });
          tx(ctx, '⟨Tv, v⟩ ≥ 0.4||v||^{2} ≥ 0', 842, 232, { size: 13.5, color: K.s });
        });
      });
      // ---- 7F.17
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 480, 270, 458, 202, { title: '7F.17  φ_{u}(v) = ⟨v, u⟩ on the unit circle', color: K.phi });
        P7.draw(ctx);
        const A = (x, y) => [P7.X(x), P7.Y(y)];
        circ(ctx, ...A(0, 0), P7.k, K.s, { dash: [5, 4], width: 1.4 });
        const th = lerp(0, Math.atan2(1.6, 1.2), p.op), v = [Math.cos(th), Math.sin(th)], cval = v[0] * u7[0] + v[1] * u7[1];
        const lv = (c, col, o) => { const b = [c * u7[0] / 4, c * u7[1] / 4]; clipP(ctx, P7, () => seg(ctx, ...A(b[0] - 3 * 1.6, b[1] + 3 * 1.2), ...A(b[0] + 3 * 1.6, b[1] - 3 * 1.2), col, o)); };
        lv(2, K.phi, { width: 1.6 });
        lv(-2, K.phi, { width: 1.6 });
        lv(cval, K.phi, { width: 1.6, dash: [5, 4] });
        vec(ctx, ...A(0, 0), ...A(...u7), K.v, { width: 2.6 });
        tx(ctx, 'u', A(...u7)[0] + 8, A(...u7)[1] + 2, { size: 15, color: K.v, align: 'left' });
        vec(ctx, ...A(0, 0), ...A(...v), K.hi, { width: 3 });
        dot(ctx, ...A(...v), K.hi, 4);
        tx(ctx, 'v', A(...v)[0] + 8, A(...v)[1] + 12, { size: 15, color: K.hi, align: 'left' });
        tx(ctx, 'u = (1.2, 1.6),  ||u|| = 2', 818, 318, { size: 14, color: K.v });
        tx(ctx, 'lines ⟨x, u⟩ = ±2 touch the circle', 818, 342, { size: 13.5, color: K.phi });
        tx(ctx, '|⟨v, u⟩| ≤ ||v|| ||u|| = 2  (6.15)', 818, 366, { size: 13.5, color: K.s });
        tx(ctx, 'v = (' + v[0].toFixed(2) + ', ' + v[1].toFixed(2) + '):  ⟨v, u⟩ = ' + cval.toFixed(2), 818, 392, { size: 14, color: K.hi });
        fade(ctx, p.op, () => {
          tx(ctx, 'v = u/||u|| reaches 2', 818, 418, { size: 14, color: K.hi });
          tx(ctx, '||φ_{u}|| = ||u|| = 2', 818, 444, { size: 15, color: K.s, bold: true });
        });
      });
    }, { a: 1, b: 0, c: 0, m: 0, st: 0, rot: 0, dl: 0, bd: 0, op: 0 });
    const n = F.note(s, 'Hence T^{∗}(w_{1}, w_{2}, w_{3}) = (2w_{2}, 3w_{3}, w_{1}) and T^{∗} T(z_{1}, z_{2}, z_{3}) = (4z_{1}, 9z_{2}, z_{3}).');
    s.step('7F.15 For T(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>) = (z<sub>3</sub>, 2z<sub>1</sub>, 3z<sub>2</sub>) on F<sup>3</sup>, ⟨T(z), w⟩ = z<sub>3</sub> conj(w<sub>1</sub>) + 2z<sub>1</sub> conj(w<sub>2</sub>) + 3z<sub>2</sub> conj(w<sub>3</sub>).', t => {
      F.say(t, n, 'Hence T^{∗}(w_{1}, w_{2}, w_{3}) = (2w_{2}, 3w_{3}, w_{1}) and T^{∗} T(z_{1}, z_{2}, z_{3}) = (4z_{1}, 9z_{2}, z_{3}).');
    });
    s.step('7F.15 Unique positive root is √(T<sup>∗</sup> T)(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>) = (2z<sub>1</sub>, 3z<sub>2</sub>, z<sub>3</sub>), and solving T = S √(T<sup>∗</sup> T) needs S(2z<sub>1</sub>, 3z<sub>2</sub>, z<sub>3</sub>) = (z<sub>3</sub>, 2z<sub>1</sub>, 3z<sub>2</sub>).', t => {
      t.to(L, { m: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { st: 1 }, { dur: 1.2 });
      t.then(0.2);
      t.to(L, { rot: 1 }, { dur: 1.8 });
      F.say(t, n, 'Unitary cyclic shift S(w_{1}, w_{2}, w_{3}) = (w_{3}, w_{1}, w_{2}), verifying ‖Sw‖ = ‖w‖ and T = S √(T^{∗} T).');
    });
    s.step('7F.16 S positive invertible ⇒ all eigenvalues of S are &gt; 0 (7.38b & 5.6); let δ &gt; 0 be the smallest eigenvalue of S.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.to(L, { dl: 1 }, { dur: 0.8 });
      F.say(t, n, 'On an ONB e_{1}, …, e_{n} of eigenvectors of S, ⟨Sv, v⟩ = sum λ_{k} |⟨v,e_{k}⟩|^{2} ≥ δ ‖v‖^{2} for every v ∈ V.');
    });
    s.step('7F.16 If T = T<sup>∗</sup> and ‖S − T‖ &lt; δ, Cauchy-Schwarz gives |⟨(S − T)v, v⟩| ≤ ‖(S − T)v‖ ‖v‖ ≤ ‖S − T‖ ‖v‖<sup>2</sup>.', t => {
      t.to(L, { bd: 1 }, { dur: 1.2 });
      F.say(t, n, '⟨Tv, v⟩ = ⟨Sv, v⟩ − ⟨(S − T)v, v⟩ ≥ (δ − ‖S − T‖) ‖v‖^{2} ≥ 0 ⇒ T is positive.');
    });
    s.step('7F.17 For φ<sub>u</sub>(v) = ⟨v, u⟩ in L(V, F): |φ<sub>u</sub>(v)| = |⟨v, u⟩| ≤ ‖u‖ ‖v‖ (6.15) ⇒ ‖φ<sub>u</sub>‖ ≤ ‖u‖.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { op: 1 }, { dur: 1.6 });
      F.say(t, n, 'If u = 0, ‖φ_{0}‖ = 0 = ‖0‖; if u ≠ 0, unit vector v = u/‖u‖ gives |φ_{u}(v)| = ‖u‖, so ‖φ_{u}‖ = ‖u‖.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7F.18-7F.20
  (function () {
    if (!document.getElementById('s-7f18-7f20-frobenius-cstar-and-normal-powers')) return;
    const s = new Scene('#s-7f18-7f20-frobenius-cstar-and-normal-powers');
    F.title(s, 'Exercises 7F.18-7F.20: column norms against ||T||, ||T^{*}T|| = ||T||^{2}, and ||T^{k}|| = ||T||^{k} for normal T');
    // 7F.18: T = [[2, -2], [1, 2]] has singular values 3, 2 and columns of norm √5, √8; the rank-one
    // T_1 = [[2, 2], [1, 1]] has singular values √10, 0 and columns of norm √5, √5.
    const PA = plane({ x: 34, y: 80, w: 226, h: 226, xr: [-3.3, 3.3], yr: [-3.3, 3.3] });
    const TA = [[2, -2], [1, 2]], T1 = [[2, 2], [1, 1]];
    // 7F.19: T^*T = [[5, -2], [-2, 8]], eigenvalues 9 and 4 on (-1, 2)/√5 and (2, 1)/√5.
    const PB = plane({ x: 392, y: 84, w: 230, h: 230, xr: [-9.8, 9.8], yr: [-9.8, 9.8], grid: false });
    // 7F.20: T = [[1.25, 0.25], [0.25, 1.25]] = T^* (normal), eigenvalues 1.5 on (1, 1)/√2 and 1 on (1, -1)/√2.
    const PC = plane({ x: 656, y: 92, w: 270, h: 200, xr: [-3.7, 3.7], yr: [-2.9, 2.9] });
    const TN = [[1.25, 0.25], [0.25, 1.25]];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7F.18
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 352, 422, { title: '7F.18  columns Te_{k} against ||T|| = s_{1}', color: K.w });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        const M = [[lerp(TA[0][0], T1[0][0], p.m), lerp(TA[0][1], T1[0][1], p.m)], [lerp(TA[1][0], T1[1][0], p.m), lerp(TA[1][1], T1[1][1], p.m)]];
        const [s1, s2] = sv2(M), c1 = Math.hypot(M[0][0], M[1][0]), c2 = Math.hypot(M[0][1], M[1][1]);
        circ(ctx, ...A(0, 0), PA.k, K.s, { dash: [5, 4], width: 1.4 });
        circ(ctx, ...A(0, 0), s1 * PA.k, K.e, { dash: [2, 4], width: 1.2 });
        ell(ctx, PA, M, K.w, { fill: K.w, fa: 0.12, width: 2.4 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(M[0][0], M[1][0]), K.w, { width: 2.6, head: 9 });
        vec(ctx, ...A(0, 0), ...A(M[0][1], M[1][1]), K.w, { width: 2.6, head: 9, dash: [6, 4] });
        tx(ctx, 'e_{1}', A(1, 0)[0] - 2, A(1, 0)[1] + 13, { size: 14, color: K.v });
        tx(ctx, 'e_{2}', A(0, 1)[0] - 13, A(0, 1)[1] + 2, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'Te_{1}', A(M[0][0], M[1][0])[0] + 6, A(M[0][0], M[1][0])[1] + 12, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'Te_{2}', A(M[0][1], M[1][1])[0] + (p.m > 0.5 ? 6 : -6), A(M[0][1], M[1][1])[1] - 12, { size: 14, color: K.w, align: p.m > 0.5 ? 'left' : 'right' });
        tx(ctx, 'radius s_{1}', PA.x + 4, PA.y + 12, { size: 13, color: K.e, align: 'left' });
        // matrices
        fade(ctx, 1 - p.m, () => {
          tx(ctx, 'T =', 300, 100, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 306, 80, [['2', '-2'], ['1', '2']], { cw: 30, ch: 22, size: 14, color: () => K.T });
          tx(ctx, 's = 3, 2', 336, 146, { size: 13.5, color: K.e });
        });
        fade(ctx, p.m, () => {
          tx(ctx, 'T =', 300, 100, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 306, 80, [['2', '2'], ['1', '1']], { cw: 30, ch: 22, size: 14, color: () => K.T });
          tx(ctx, 's = √10, 0', 336, 146, { size: 13.5, color: K.e });
          tx(ctx, 'rank 1', 336, 168, { size: 13.5, color: K.hi });
        });
        // bars
        const bx = 160, kb = 48, rows = [
          ['||Te_{1}||', c1, K.w], ['||Te_{2}||', c2, K.w], ['||T|| = s_{1}', s1, K.e], ['(Σ||Te_{k}||^{2})^{1/2}', Math.sqrt(c1 * c1 + c2 * c2), K.s]];
        rows.forEach(([l, v, col], i) => {
          const y = 330 + i * 26;
          tx(ctx, l, bx - 8, y, { size: 13.5, color: col, align: 'right' });
          bar(ctx, bx, y, v, kb, col);
          tx(ctx, v.toFixed(2), bx + v * kb + 5, y, { size: 13, color: col, align: 'left' });
        });
        seg(ctx, bx + s1 * kb, 316, bx + s1 * kb, 418, K.e, { width: 1.4, dash: [3, 3] });
        fade(ctx, 1 - p.m, () => tx(ctx, '√8 ≤ 3 ≤ √(5 + 8) = √13', 198, 446, { size: 14, color: K.s }));
        fade(ctx, p.m, () => tx(ctx, 'equality: s_{2} = 0, √10 = √(5 + 5)', 198, 446, { size: 14, color: K.hi, bold: true }));
      });
      // ---- 7F.19
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 384, 50, 246, 422, { title: '7F.19  ||T^{*}T|| = ||T||^{2}', color: K.T });
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        seg(ctx, PB.x, PB.Y(0), PB.x + PB.w, PB.Y(0), C.GREY_D, { width: 1.2 });
        seg(ctx, PB.X(0), PB.y, PB.X(0), PB.y + PB.h, C.GREY_D, { width: 1.2 });
        const r5 = Math.sqrt(5), v1 = [-1 / r5, 2 / r5], v2 = [2 / r5, 1 / r5];
        circ(ctx, ...B(0, 0), PB.k, K.s, { width: 1.3 });
        ell(ctx, PB, TA, K.w, { dash: [5, 4], width: 1.8 });
        ell(ctx, PB, [[5, -2], [-2, 8]], K.T, { fill: K.T, fa: 0.1, width: 2.4 });
        vec(ctx, ...B(0, 0), ...B(9 * v1[0], 9 * v1[1]), K.e, { width: 2.4, head: 9 });
        vec(ctx, ...B(0, 0), ...B(4 * v2[0], 4 * v2[1]), K.e, { width: 2.4, head: 9 });
        tx(ctx, '9v_{1}', B(9 * v1[0], 9 * v1[1])[0] - 6, B(9 * v1[0], 9 * v1[1])[1] + 4, { size: 14, color: K.e, align: 'right' });
        tx(ctx, '4v_{2}', B(4 * v2[0], 4 * v2[1])[0] + 6, B(4 * v2[0], 4 * v2[1])[1] - 8, { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'T(circle)', PB.x + PB.w - 2, PB.y + PB.h - 26, { size: 13, color: K.w, align: 'right' });
        tx(ctx, 'T^{*}T(circle)', PB.x + PB.w - 2, PB.y + PB.h - 8, { size: 13, color: K.T, align: 'right' });
        tx(ctx, 'same T = [[2, -2], [1, 2]]', 507, 336, { size: 13.5, color: K.T });
        tx(ctx, 'T^{*}T =', 488, 376, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 494, 356, [['5', '-2'], ['-2', '8']], { cw: 30, ch: 20, size: 14, color: () => K.T });
        tx(ctx, 'eig 9 = 3^{2}, 4 = 2^{2}', 507, 418, { size: 14, color: K.e });
        fade(ctx, 0.4 + 0.6 * p.b, () => tx(ctx, '||T^{*}T|| = 9 = 3^{2} = ||T||^{2}', 507, 446, { size: 14.5, color: K.s, bold: true }));
      });
      // ---- 7F.20
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 640, 50, 298, 422, { title: '7F.20  normal T:  ||T^{k}|| = ||T||^{k}', color: K.e });
        PC.draw(ctx);
        const A = (x, y) => [PC.X(x), PC.Y(y)];
        const h = 1 / R2;
        line(ctx, PC, 1, 1, K.U, { width: 1.2 });
        line(ctx, PC, 1, -1, K.U, { width: 1.2 });
        circ(ctx, ...A(0, 0), PC.k, K.s, { dash: [5, 4], width: 1.4 });
        const Tk = [TN, mm(TN, TN), mm(mm(TN, TN), TN)], lam = [1.5, 2.25, 3.375];
        ell(ctx, PC, Tk[0], K.w, { fill: K.w, fa: 0.1, width: 2.2 });
        fade(ctx, p.k2, () => ell(ctx, PC, Tk[1], K.w, { width: 2, dash: [7, 4] }));
        fade(ctx, p.k3, () => ell(ctx, PC, Tk[2], K.w, { width: 1.8, dash: [3, 4] }));
        vec(ctx, ...A(0, 0), ...A(h, h), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(h, -h), K.v, { width: 3 });
        tx(ctx, 'u_{1}', A(h, h)[0] - 6, A(h, h)[1] - 10, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'u_{2}', A(h, -h)[0] - 4, A(h, -h)[1] + 14, { size: 14, color: K.v, align: 'right' });
        [0, 1, 2].forEach(i => {
          const a = [0, p.k2, p.k3][i] + (i === 0 ? 1 : 0);
          fade(ctx, a, () => {
            const P = A(lam[i] * h, lam[i] * h);
            dot(ctx, ...P, K.e, 4.5);
            tx(ctx, ['1.5', '2.25', '3.375'][i], P[0] + 7, P[1] + 10, { size: 13.5, color: K.e, align: 'left' });
          });
        });
        tx(ctx, 'T = T^{*} = [[1.25, 0.25], [0.25, 1.25]]', 789, 314, { size: 14, color: K.T });
        tx(ctx, 'eig 1.5 on u_{1},  1 on u_{2}', 789, 336, { size: 13.5, color: K.e });
        fade(ctx, 0.35 + 0.65 * p.k2, () => tx(ctx, '(T^{k})^{*}T^{k} = (T^{*}T)^{k}:  eig 1.5^{2k}, 1', 789, 360, { size: 13.5, color: K.T }));
        fade(ctx, p.k3, () => {
          const hx = [730, 790, 860];
          tx(ctx, 'k', 676, 384, { size: 14, color: C.GREY_B, align: 'left' });
          tx(ctx, '||T^{k}||', 676, 406, { size: 14, color: K.e, align: 'left' });
          ['1', '2', '3'].forEach((k, i) => tx(ctx, k, hx[i], 384, { size: 14, color: C.GREY_B }));
          ['1.5', '2.25', '3.375'].forEach((k, i) => tx(ctx, k, hx[i], 406, { size: 14, color: K.e }));
          tx(ctx, '= 1.5^{k} = ||T||^{k}', 789, 428, { size: 14.5, color: K.s, bold: true });
          tx(ctx, 'N = [[1, 1], [0, 1]] is not normal:', 789, 450, { size: 13, color: K.bad });
          tx(ctx, '||N^{2}|| ≈ 2.41 < 2.62 ≈ ||N||^{2}', 789, 467 - 2, { size: 13, color: K.bad });
        });
      });
    }, { a: 1, b: 0, c: 0, m: 0, k2: 0, k3: 0 });
    const n = F.note(s, 'By Ex 7E.11(a) and 7.88(a), Σ_{k=1}^{n} ‖Te_{k}‖^{2} = s_{1}^{2} + ⋯ + s_{n}^{2} ≥ s_{1}^{2} = ‖T‖^{2}.');
    s.step('7F.18(a) For ONB e<sub>1</sub>, …, e<sub>n</sub> of V: ‖e<sub>k</sub>‖ = 1 ⇒ ‖Te<sub>k</sub>‖ ≤ ‖T‖ for each k ⇒ max{‖Te<sub>1</sub>‖, …, ‖Te<sub>n</sub>‖} ≤ ‖T‖.', t => {
      F.say(t, n, 'By Ex 7E.11(a) and 7.88(a), Σ_{k=1}^{n} ‖Te_{k}‖^{2} = s_{1}^{2} + ⋯ + s_{n}^{2} ≥ s_{1}^{2} = ‖T‖^{2}.');
    });
    s.step('7F.18(b) Equality ‖T‖ = (sum ‖Te<sub>k</sub>‖<sup>2</sup>)<sup>1/2</sup> ⇔ s<sub>1</sub><sup>2</sup> = s<sub>1</sub><sup>2</sup> + s<sub>2</sub><sup>2</sup> + ⋯ + s<sub>n</sub><sup>2</sup> ⇔ s<sub>2</sub> = ⋯ = s<sub>n</sub> = 0.', t => {
      t.to(L, { m: 1 }, { dur: 1.8 });
      F.say(t, n, 'That holds iff T has at most one positive singular value ⇔ dim range T ≤ 1 (7.68b).');
    });
    s.step('7F.19 Let s<sub>1</sub> ≥ ⋯ ≥ s<sub>n</sub> ≥ 0 be the SVs of T ∈ L(V, W): T<sup>∗</sup> T in L(V) is positive (7.64) with eigenvalues s<sub>1</sub><sup>2</sup> ≥ ⋯ ≥ s<sub>n</sub><sup>2</sup>.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.9 });
      F.say(t, n, 'By Exercise 7F.2 and Theorem 7.88(a), ‖T^{∗} T‖ = s_{1}^{2} = ‖T‖^{2}.');
    });
    s.step('7F.20 Suppose T ∈ L(V) is normal (T<sup>∗</sup> T = T T<sup>∗</sup>); by induction using T<sup>∗</sup> T = T T<sup>∗</sup>, (T<sup>k</sup>)<sup>∗</sup> T<sup>k</sup> = (T<sup>∗</sup> T)<sup>k</sup>.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { k2: 1 }, { dur: 1 });
      F.say(t, n, 'On ONB u_{1}, …, u_{n} of V with (T^{∗} T)u_{j} = s_{j}^{2} u_{j}, we have (T^{k})^{∗} T^{k} u_{j} = (T^{∗} T)^{k} u_{j} = s_{j}^{2k} u_{j}.');
    });
    s.step('7F.20 Applying Ex 7F.19 to T<sup>k</sup> and Ex 7F.2 to self-adjoint (T<sup>∗</sup> T)<sup>k</sup> gives:', t => {
      t.to(L, { k3: 1 }, { dur: 1 });
      F.say(t, n, '‖T^{k}‖^{2} = ‖(T^{k})^{∗} T^{k}‖ = ‖(T^{∗} T)^{k}‖ = s_{1}^{2k} = ‖T‖^{2k} ⇒ ‖T^{k}‖ = ‖T‖^{k}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7F.21
  (function () {
    if (!document.getElementById('s-7f21-parallelogram-failure-operator-norm')) return;
    const s = new Scene('#s-7f21-parallelogram-failure-operator-norm');
    F.title(s, 'Exercise 7F.21: two rank-one maps break the parallelogram equality for the operator norm');
    // V = W = R^2, e_1, e_2 standard, f_1 = (1, 1)/√2, f_2 = (-1, 1)/√2.
    const h = 1 / R2, f1 = [h, h], f2 = [-h, h];
    const maps = [
      { name: 'S', M: [[h, 0], [h, 0]], im: [f1, [0, 0]], lab: ['Se_{1} = f_{1}', 'Se_{2} = 0'] },
      { name: 'T', M: [[0, -h], [0, h]], im: [[0, 0], f2], lab: ['Te_{1} = 0', 'Te_{2} = f_{2}'] },
      { name: 'S + T', M: [[h, -h], [h, h]], im: [f1, f2], lab: ['f_{1}', 'f_{2}'] },
      { name: 'S - T', M: [[h, h], [h, -h]], im: [f1, [h, -h]], lab: ['f_{1}', '-f_{2}'] },
    ];
    const Ps = maps.map((_, i) => plane({ x: 38 + i * 228, y: 82, w: 200, h: 196, xr: [-1.6, 1.6], yr: [-1.55, 1.55] }));
    const L = F.layer(s, (ctx, p) => {
      maps.forEach((mp, i) => {
        const P = Ps[i], A = (x, y) => [P.X(x), P.Y(y)], on = i < 2 ? 1 : p.pm;
        fade(ctx, i < 2 ? 0.55 + 0.45 * p.st : 0.45 + 0.55 * p.pm, () => {
          panel(ctx, 26 + i * 228, 50, 220, 258, { title: mp.name + (i < 2 ? '' : (i === 2 ? ':  rotation' : ':  reflection')), color: i < 2 ? K.T : K.e });
          P.draw(ctx);
          line(ctx, P, ...f1, K.U, { width: 1, dash: [2, 4] });
          line(ctx, P, ...f2, K.U, { width: 1, dash: [2, 4] });
          circ(ctx, ...A(0, 0), P.k, K.s, { dash: [5, 4], width: 1.3 });
          fade(ctx, on, () => {
            if (i < 2) {
              const d = mp.im[i];
              seg(ctx, ...A(-d[0], -d[1]), ...A(d[0], d[1]), K.w, { width: 4 });
              tx(ctx, i ? 'f_{2}' : 'f_{1}', A(d[0], d[1])[0] + (i ? -6 : 6), A(d[0], d[1])[1] - 8, { size: 14, color: K.w, align: i ? 'right' : 'left' });
            } else ell(ctx, P, mp.M, K.w, { fill: K.w, fa: 0.12, width: 2.6 });
            mp.im.forEach((d, j) => {
              if (Math.hypot(...d) > 0.1) vec(ctx, ...A(0, 0), ...A(...d), K.w, { width: 2.6, head: 9, dash: j ? [5, 3] : [] });
            });
          });
          vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 2.4, head: 8 });
          vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 2.4, head: 8, dash: [5, 3] });
          tx(ctx, 'e_{1}', A(1, 0)[0] + 2, A(1, 0)[1] + 13, { size: 13.5, color: K.v });
          tx(ctx, 'e_{2}', A(0, 1)[0] + 6, A(0, 1)[1] + 8, { size: 13.5, color: K.v, align: 'left' });
          fade(ctx, on, () => {
            if (i < 2) {
              fade(ctx, 1 - p.n1, () => tx(ctx, mp.lab[0] + ',  ' + mp.lab[1], 26 + i * 228 + 110, 290, { size: 13.5, color: K.w }));
            } else {
              const q0 = A(...mp.im[0]), q1 = A(...mp.im[1]);
              tx(ctx, mp.lab[0], q0[0] + 4, q0[1] - 10, { size: 13.5, color: K.w, align: 'left' });
              tx(ctx, mp.lab[1], q1[0] - 4, q1[1] + (i === 3 ? 14 : -10), { size: 13.5, color: K.w, align: 'right' });
              tx(ctx, 'SVs 1, 1:  ||' + mp.name + '|| = 1', 26 + i * 228 + 110, 290, { size: 13.5, color: K.s });
            }
          });
          if (i < 2) fade(ctx, p.n1, () => tx(ctx, 'SV 1:  ||' + mp.name + '|| = 1', 26 + i * 228 + 110, 290, { size: 13.5, color: K.s }));
        });
      });
      // ---- the two sides of the parallelogram equality
      panel(ctx, 26, 318, 552, 154, { title: 'Parallelogram equality with ||·|| the operator norm', color: K.s });
      const bx = 196, kb = 80;
      tx(ctx, '2(||S||^{2} + ||T||^{2})', bx - 10, 366, { size: 14, color: K.s, align: 'right' });
      fade(ctx, p.n1, () => {
        bar(ctx, bx, 366, 1, kb, K.T, 18); bar(ctx, bx + kb + 1, 366, 1, kb, K.T, 18);
        bar(ctx, bx + 2 * kb + 2, 366, 1, kb, K.T, 18); bar(ctx, bx + 3 * kb + 3, 366, 1, kb, K.T, 18);
        tx(ctx, '= 4', bx + 4 * kb + 10, 366, { size: 15, color: K.s, align: 'left', bold: true });
      });
      tx(ctx, '||S + T||^{2} + ||S - T||^{2}', bx - 10, 406, { size: 14, color: K.e, align: 'right' });
      fade(ctx, p.n2, () => {
        bar(ctx, bx, 406, 1, kb, K.e, 18); bar(ctx, bx + kb + 1, 406, 1, kb, K.e, 18);
        tx(ctx, '= 1 + 1 = 2', bx + 4, 432, { size: 15, color: K.e, align: 'left', bold: true });
      });
      fade(ctx, p.x, () => {
        poly(ctx, [[bx + 2 * kb + 2, 396], [bx + 4 * kb + 4, 396], [bx + 4 * kb + 4, 416], [bx + 2 * kb + 2, 416]], K.bad, { fa: 0.18, dash: [4, 3] });
        tx(ctx, '2 ≠ 4: missing', bx + 3 * kb + 3, 434, { size: 13.5, color: K.bad });
        tx(ctx, 'So no inner product on L(V, W) has ||·|| as its norm.', 302, 456, { size: 14, color: K.bad, bold: true });
      });
      // ---- what an inner product would force
      fade(ctx, 0.35 + 0.65 * p.x, () => {
        panel(ctx, 588, 318, 350, 154, { title: 'If ||·|| came from an inner product', color: K.bad });
        const O = [650, 440], k = 74, a = [k, 0], b = [k * Math.cos(2 * PI / 3), -k * Math.sin(2 * PI / 3)];
        const P1 = [O[0] + a[0], O[1] + a[1]], P2 = [O[0] + b[0], O[1] + b[1]], P3 = [O[0] + a[0] + b[0], O[1] + a[1] + b[1]];
        seg(ctx, ...O, ...P1, K.T, { width: 2.6 }); seg(ctx, ...O, ...P2, K.T, { width: 2.6 });
        seg(ctx, ...P1, ...P3, K.T, { width: 1.2, dash: [3, 3] }); seg(ctx, ...P2, ...P3, K.T, { width: 1.2, dash: [3, 3] });
        seg(ctx, ...O, ...P3, K.e, { width: 2.6 });
        seg(ctx, ...P1, ...P2, K.bad, { width: 2.6 });
        tx(ctx, 'S', (O[0] + P1[0]) / 2, O[1] + 13, { size: 14, color: K.T });
        tx(ctx, 'T', (O[0] + P2[0]) / 2 - 10, (O[1] + P2[1]) / 2 + 4, { size: 14, color: K.T });
        tx(ctx, 'S + T', P3[0] - 4, P3[1] - 10, { size: 13.5, color: K.e });
        tx(ctx, 'S - T', (P1[0] + P2[0]) / 2 + 56, (P1[1] + P2[1]) / 2 + 6, { size: 13.5, color: K.bad, align: 'left' });
        tx(ctx, 'sides 1, 1 and diagonal 1', 830, 368, { size: 13.5, color: K.e });
        tx(ctx, 'force ⟨S, T⟩ = -1/2', 830, 390, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'and ||S - T|| = √3 ≠ 1', 830, 412, { size: 14, color: K.bad, bold: true });
      });
    }, { st: 1, n1: 0, pm: 0, n2: 0, x: 0 });
    const n = F.note(s, 'Define S, T ∈ L(V, W) by Sv = ⟨v, e_{1}⟩ f_{1} and Tv = ⟨v, e_{2}⟩ f_{2} for all v ∈ V.');
    s.step('7F.21 Assume dim V ≥ 2 and dim W ≥ 2; choose orthonormal lists e<sub>1</sub>, e<sub>2</sub> ∈ V and f<sub>1</sub>, f<sub>2</sub> ∈ W.', t => {
      F.say(t, n, 'Define S, T ∈ L(V, W) by Sv = ⟨v, e_{1}⟩ f_{1} and Tv = ⟨v, e_{2}⟩ f_{2} for all v ∈ V.');
    });
    s.step('7F.21 By Ex 7E.8(c) and 7.88(a), S has unique positive SV 1 and T has unique positive SV 1.', t => {
      t.to(L, { n1: 1 }, { dur: 1 });
      F.say(t, n, 'Hence ‖S‖ = 1 and ‖T‖ = 1, so 2(‖S‖^{2} + ‖T‖^{2}) = 2(1 + 1) = 4.');
    });
    s.step('7F.21 Now examine (S + T)v = 1*⟨v, e<sub>1</sub>⟩ f<sub>1</sub> + 1*⟨v, e<sub>2</sub>⟩ f<sub>2</sub> and (S − T)v = 1*⟨v, e<sub>1</sub>⟩ f<sub>1</sub> + 1*⟨v, e<sub>2</sub>⟩ (−f<sub>2</sub>).', t => {
      t.to(L, { st: 0, pm: 1 }, { dur: 1.2 });
      F.say(t, n, 'Both e_{1}, e_{2} and f_{1}, +-f_{2} are orthonormal lists, so Ex 7E.8(c) gives S + T and S − T positive singular values 1, 1.');
    });
    s.step('7F.21 By Theorem 7.88(a), ‖S + T‖ = 1 and ‖S − T‖ = 1, giving:', t => {
      t.to(L, { n2: 1 }, { dur: 1 });
      F.say(t, n, '‖S + T‖^{2} + ‖S − T‖^{2} = 1^{2} + 1^{2} = 2.');
    });
    s.step('7F.21 Any norm induced by an inner product must satisfy the Parallelogram Equality ‖A + B‖<sup>2</sup> + ‖A − B‖<sup>2</sup> = 2(‖A‖<sup>2</sup> + ‖B‖<sup>2</sup>).', t => {
      t.to(L, { x: 1 }, { dur: 1.2 });
      F.say(t, n, 'Because 2 ≠ 4, the operator norm on L(V, W) does not come from an inner product.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7F.22
  (function () {
    if (!document.getElementById('s-7f22-courant-fischer-subspace-minmax')) return;
    const s = new Scene('#s-7f22-courant-fischer-subspace-minmax');
    F.title(s, 'Exercise 7F.22: Courant-Fischer, min over dim U = k of ||T|_{U}|| is s_{n-k+1}  (here n = 3, k = 2)');
    // T = diag(3, 2, 1) on R^3: s = 3, 2, 1, k = 2, so s_{n-k+1} = s_2 = 2.
    // U_0 = span(e_2, e_3); X = span(e_1, e_2); a sample U with normal (4, 2, -5) has
    // ONB b_1 = (1, -2, 0)/√5, b_2 = (2, 1, 2)/3, U ∩ X = span(b_1), ||Tb_1|| = √5, ||T|_U|| ≈ 2.54.
    const V = view3([292, 300], 58);
    const D = [3, 2, 1], Tv = x => x.map((c, i) => D[i] * c);
    const r5 = Math.sqrt(5), b1 = [1 / r5, -2 / r5, 0], b2 = [2 / 3, 1 / 3, 2 / 3];
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 22, 50, 556, 422, { title: 'T = diag(3, 2, 1):  the unit ball goes to an ellipsoid', color: K.w });
      // axes
      seg(ctx, ...V.pr(-3.5, 0, 0), ...V.pr(3.6, 0, 0), C.GREY_D, { width: 1.2 });
      seg(ctx, ...V.pr(0, -2.7, 0), ...V.pr(0, 2.8, 0), C.GREY_D, { width: 1.2 });
      seg(ctx, ...V.pr(0, 0, -2.4), ...V.pr(0, 0, 2.6), C.GREY_D, { width: 1.2 });
      tx(ctx, 'e_{1}', V.pr(3.6, 0, 0)[0] + 4, V.pr(3.6, 0, 0)[1] - 12, { size: 14, color: C.GREY_B, align: 'right' });
      tx(ctx, 'e_{3}', V.pr(0, 0, 2.6)[0] - 6, V.pr(0, 0, 2.6)[1] + 4, { size: 14, color: C.GREY_B, align: 'right' });
      sil(ctx, V, [[3, 0, 0], [0, 2, 0], [0, 0, 1]], K.w, { fill: K.w, fa: 0.06, width: 1.6 });
      ring(ctx, V, [3, 0, 0], [0, 2, 0], K.w, { width: 1, dash: [3, 4] });
      sil(ctx, V, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], K.s, { dash: [5, 4], width: 1.3 });
      // U_0 = span(e_2, e_3)
      fade(ctx, 1 - 0.65 * p.x, () => {
        sheet(ctx, V, [0, 1, 0], [0, 0, 1], 1.25, K.U, { fa: 0.16, width: 1.5 });
        ring(ctx, V, [0, 2, 0], [0, 0, 1], K.T, { width: 2.6 * (0.4 + 0.6 * p.u0), dash: p.u0 > 0.5 ? [] : [5, 4] });
        tx(ctx, 'U_{0}', ...V.pr(0, 1.25, -1.35), { size: 16, color: K.U, align: 'left' });
        fade(ctx, p.u0, () => {
          vec(ctx, ...V.pr(0, 0, 0), ...V.pr(0, 2, 0), K.e, { width: 3, head: 9 });
          tx(ctx, 'Te_{2} = 2e_{2}', V.pr(0, 2, 0)[0] + 8, V.pr(0, 2, 0)[1] - 6, { size: 14, color: K.e, align: 'left' });
          tx(ctx, 'T(U_{0} ∩ ball)', V.pr(0, -2, 0)[0] + 6, V.pr(0, -2, 0)[1] + 14, { size: 13.5, color: K.T, align: 'left' });
        });
      });
      // X = span(e_1, e_2) and a sample U
      fade(ctx, p.x, () => {
        sheet(ctx, V, [1, 0, 0], [0, 1, 0], 1.1, C.PURPLE, { fa: 0.12, width: 1.4, dash: [6, 4] });
        sheet(ctx, V, b1, b2, 1.25, K.U, { fa: 0.16, width: 1.6 });
        seg(ctx, ...V.p(sc(-1.9, b1)), ...V.p(sc(1.9, b1)), K.hi, { width: 3 });
        tx(ctx, 'X', ...V.pr(1.3, 1.2, 0), { size: 16, color: C.PURPLE, align: 'left' });
        tx(ctx, 'U', V.p(sc(1.25, b2))[0] - 4, V.p(sc(1.25, b2))[1] - 10, { size: 16, color: K.U, align: 'right' });
        tx(ctx, 'U ∩ X', V.p(sc(-1.9, b1))[0] - 4, V.p(sc(-1.9, b1))[1] - 8, { size: 14, color: K.hi, align: 'right' });
      });
      fade(ctx, p.u, () => {
        ring(ctx, V, Tv(b1), Tv(b2), K.T, { width: 2.2 });
        vec(ctx, ...V.pr(0, 0, 0), ...V.p(b1), K.v, { width: 3.6 });
        vec(ctx, ...V.pr(0, 0, 0), ...V.p(Tv(b1)), K.w, { width: 2.8, head: 9 });
        tx(ctx, 'u', V.p(b1)[0] - 10, V.p(b1)[1] + 2, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'Tu', V.p(Tv(b1))[0] + 8, V.p(Tv(b1))[1] + 4, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'T(U ∩ ball)', V.pr(-2.2, 0.6, 0)[0], V.pr(-2.2, 0.6, 0)[1] - 30, { size: 13.5, color: K.T, align: 'right' });
      });
      // ---- right: the numbers
      panel(ctx, 588, 50, 350, 422, { title: 'n = 3, k = 2:  s_{n-k+1} = s_{2} = 2', color: K.e });
      const bx = 640, kb = 70;
      [['s_{1}', 3], ['s_{2}', 2], ['s_{3}', 1]].forEach(([l, v], i) => {
        const y = 92 + i * 26;
        tx(ctx, l, bx - 10, y, { size: 14, color: K.e, align: 'right' });
        bar(ctx, bx, y, v, kb, i === 1 ? K.hi : K.e);
        tx(ctx, String(v), bx + v * kb + 6, y, { size: 13.5, color: K.e, align: 'left' });
      });
      tx(ctx, 'U_{0} = span(e_{2}, e_{3}):  2 vectors, dim U_{0} = 2', 763, 182, { size: 13.5, color: K.U });
      fade(ctx, 0.35 + 0.65 * p.u0, () => {
        tx(ctx, 'u ∈ U_{0}: ||Tu||^{2} = 4|⟨u, e_{2}⟩|^{2} + |⟨u, e_{3}⟩|^{2}', 763, 206, { size: 13, color: K.T });
        tx(ctx, '≤ 4||u||^{2}, equal at u = e_{2}: T has norm 2 on U_{0}', 763, 228, { size: 13, color: K.T });
      });
      fade(ctx, p.x, () => {
        tx(ctx, 'X = span(e_{1}, e_{2}),  dim X = n - k + 1 = 2', 763, 262, { size: 13.5, color: C.PURPLE });
        tx(ctx, 'dim(U ∩ X) ≥ 2 + 2 - 3 = 1  (2.43)', 763, 284, { size: 13.5, color: K.hi });
        tx(ctx, 'sample U ⊥ (4, 2, -5):  U ∩ X = span(1, -2, 0)', 763, 306, { size: 13, color: K.U });
      });
      fade(ctx, p.u, () => {
        tx(ctx, 'u = (1, -2, 0)/√5 ∈ X:  Tu = (3, -4, 0)/√5', 763, 338, { size: 13.5, color: K.v });
        tx(ctx, '||Tu||^{2} = 9·(1/5) + 4·(4/5) = 5 ≥ 4 = s_{2}^{2}', 763, 360, { size: 13.5, color: K.w });
      });
      fade(ctx, p.fin, () => {
        tx(ctx, '||T|_{U}|| ≈ 2.54 ≥ ||Tu|| = √5 ≈ 2.24 ≥ 2', 763, 394, { size: 14, color: K.T });
        tx(ctx, 'every 2-dim U gives ≥ 2, and U_{0} gives 2:', 763, 420, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'min ||T|_{U}|| = 2 = s_{2}', 763, 446, { size: 16, color: K.s, bold: true });
      });
    }, { u0: 0, x: 0, u: 0, fin: 0 });
    const n = F.note(s, 'Define U_{0} = span(e_{n−k+1}, …, e_{n}); since there are n − (n − k + 1) + 1 = k vectors, dim U_{0} = k.');
    s.step('7F.22 Choose ONB e<sub>1</sub>, …, e<sub>n</sub> of V with (T<sup>∗</sup> T)e<sub>j</sub> = s<sub>j</sub><sup>2</sup> e<sub>j</sub> where s<sub>1</sub> ≥ s<sub>2</sub> ≥ ⋯ ≥ s<sub>n</sub> ≥ 0, and fix 1 ≤ k ≤ n.', t => {
      F.say(t, n, 'Define U_{0} = span(e_{n−k+1}, …, e_{n}); since there are n − (n − k + 1) + 1 = k vectors, dim U_{0} = k.');
    });
    s.step('7F.22 For every u ∈ U<sub>0</sub>, ‖Tu‖<sup>2</sup> = Σ<sub>j=n−k+1</sub><sup>n</sup> s<sub>j</sub><sup>2</sup> |⟨u, e<sub>j</sub>⟩|<sup>2</sup> ≤ s<sub>n−k+1</sub><sup>2</sup> ‖u‖<sup>2</sup>, with equality at u = e<sub>n−k+1</sub>.', t => {
      t.to(L, { u0: 1 }, { dur: 1.2 });
      F.say(t, n, 'Hence ‖T|_{U0}‖ = s_{n−k+1}, showing s_{n−k+1} is attained on a k-dimensional subspace.');
    });
    s.step('7F.22 Now let U be any k-dimensional subspace of V, and set X = span(e<sub>1</sub>, …, e<sub>n−k+1</sub>), so dim X = n − k + 1.', t => {
      t.to(L, { x: 1 }, { dur: 1.2 });
      F.say(t, n, 'By Theorem 2.43, dim(U ∩ X) = dim U + dim X − dim(U + X) ≥ k + (n − k + 1) − n = 1.');
    });
    s.step('7F.22 Pick a unit vector u ∈ U ∩ X (‖u‖ = 1); because u ∈ X, u = Σ<sub>j=1</sub><sup>n−k+1</sup> ⟨u, e<sub>j</sub>⟩ e<sub>j</sub>.', t => {
      t.to(L, { u: 1 }, { dur: 1.2 });
      F.say(t, n, '‖Tu‖^{2} = Σ_{j=1}^{n−k+1} s_{j}^{2} |⟨u, e_{j}⟩|^{2} ≥ s_{n−k+1}^{2} Σ_{j=1}^{n−k+1} |⟨u, e_{j}⟩|^{2} = s_{n−k+1}^{2}.');
    });
    s.step('7F.22 Since u ∈ U and ‖u‖ = 1, Definition 7.82 gives ‖T|<sub>U</sub>‖ ≥ ‖Tu‖ ≥ s<sub>n−k+1</sub>:', t => {
      t.to(L, { fin: 1 }, { dur: 1 });
      F.say(t, n, 'Combining ‖T|_{U}‖ ≥ s_{n−k+1} for all dim-k U with ‖T|_{U0}‖ = s_{n−k+1} gives min ‖T|_{U}‖ = s_{n−k+1}.');
    });
    s.done();
  })();
})();
