/* Axler, Linear Algebra Done Right 4e, ch09x4 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, matrix, fade, lerp, clamp, bow } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/det/norm green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, bad/negative red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI;

  // ---------------------------------------------------------------- small helpers
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // A filled polygon through stage points.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    if (o.fa !== 0) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.16; ctx.fillStyle = o.fill || color; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The parallelogram spanned by a and b (data coordinates) in plane P, anchored at the origin.
  function para(ctx, P, a, b, color, o = {}) {
    const A = (x, y) => [P.X(x), P.Y(y)];
    poly(ctx, [A(0, 0), A(a[0], a[1]), A(a[0] + b[0], a[1] + b[1]), A(b[0], b[1])], color, o);
  }
  // Graph of f over [a, b] in plane G.
  function curve(ctx, G, f, a, b, color, o = {}) {
    const n = 160;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.setLineDash(o.dash || []); ctx.beginPath();
    for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n, X = G.X(x), Y = G.Y(f(x)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
    ctx.stroke(); ctx.restore();
  }
  function circ(ctx, x, y, r, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * PI);
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  function rect(ctx, x, y, w, h, col, a, o = {}) {
    ctx.save();
    if (a > 0) { ctx.globalAlpha *= a; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.globalAlpha /= a; }
    if (o.stroke) { ctx.strokeStyle = o.stroke; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.strokeRect(x, y, w, h); }
    ctx.restore();
  }
  // A right-angle mark at (x, y) between the directions to (ax, ay) and (bx, by).
  function ra(ctx, x, y, ax, ay, bx, by, color, s = 9) {
    const l1 = Math.hypot(ax - x, ay - y) || 1, l2 = Math.hypot(bx - x, by - y) || 1;
    const ux = (ax - x) / l1 * s, uy = (ay - y) / l1 * s, vx = (bx - x) / l2 * s, vy = (by - y) / l2 * s;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.4; ctx.beginPath();
    ctx.moveTo(x + ux, y + uy); ctx.lineTo(x + ux + vx, y + uy + vy); ctx.lineTo(x + vx, y + vy); ctx.stroke();
    ctx.restore();
  }
  const det2 = (a, b) => a[0] * b[1] - a[1] * b[0];
  const f2 = v => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2);
  const mm = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, a, k) => s + a * B[k][j], 0)));
  const mv = (A, x) => A.map(r => r.reduce((s, a, k) => s + a * x[k], 0));

  // An oblique view of R^3: e_1 to the right, e_2 up, e_3 toward the viewer (down and left).
  function view3(O, k) {
    const pr = (x, y, z) => [O[0] + k * (x - 0.45 * z), O[1] - k * (y - 0.33 * z)];
    const Pm = [[k, 0, -0.45 * k], [0, -k, 0.33 * k]];
    return { O, k, pr, Pm };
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
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.3; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }

  // ---------------------------------------------------------------- Scene 1: 9C.12-9C.15
  (function () {
    if (!document.getElementById('s-9c12-9c15-pencil-coeffs-sqrt-and-polar')) return;
    const s = new Scene('#s-9c12-9c15-pencil-coeffs-sqrt-and-polar');
    F.title(s, 'Exercises 9C.12-9C.15: the pencil det(zS - T), two coefficients of q, det √T and polar |det T|');
    // 9C.12: S = [[2, 1], [0, 1]] (det 2), T = [[1, 1], [1, 0]]; zS - T has columns (2z - 1, -1), (z - 1, z),
    // so p(z) = det(zS - T) = 2z^2 - 1 = 2 (z^2 - 1/2) = (det S) q_{S^{-1}T}(z).
    const PA = plane({ x: 34, y: 130, w: 276, h: 150, xr: [-2.2, 2.8], yr: [-1.3, 1.75] });
    const GA = plane({ x: 52, y: 296, w: 250, h: 104, xr: [-1.6, 1.6], yr: [-1.3, 4.2], equal: false, grid: false });
    const pz = z => 2 * z * z - 1;
    // 9C.13: eigenvalues 1, 2, 3, 4 (n = 4): q(z) = z^4 - 10z^3 + 35z^2 - 50z + 24.
    const lam = [1, 2, 3, 4];
    const pairs = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
    // 9C.14-9C.15: T = [[3.4, 1.2], [1.2, 1.6]] >= 0 (eigenvalues 4, 1), √T = [[1.8, 0.4], [0.4, 1.2]] (det 2);
    // polar: T' = S √(T'^* T') with S = diag(1, -1), T' = [[1.8, 0.4], [-0.4, -1.2]], det T' = -2.
    const PC = plane({ x: 650, y: 74, w: 276, h: 252, xr: [-0.5, 4.9], yr: [-1.9, 3.05] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 9C.12
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 300, 422, { title: '9C.12  p(z) = det(zS - T)', color: K.T });
        tx(ctx, 'S =', 56, 100, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 62, 80, [['2', '1'], ['0', '1']], { cw: 26, ch: 20, size: 14.5 });
        tx(ctx, 'T =', 172, 100, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 178, 80, [['1', '1'], ['1', '0']], { cw: 26, ch: 20, size: 14.5 });
        tx(ctx, 'det S = 2', 276, 100, { size: 14, color: K.s });
        PA.draw(ctx);
        const z = p.z, c1 = [2 * z - 1, -1], c2 = [z - 1, z], d = det2(c1, c2), col = d >= 0 ? K.s : K.bad;
        clipP(ctx, PA, () => para(ctx, PA, c1, c2, col, { fa: 0.22, width: 1.8 }));
        vec(ctx, PA.X(0), PA.Y(0), PA.X(c1[0]), PA.Y(c1[1]), K.v, { width: 2.6, head: 9 });
        vec(ctx, PA.X(0), PA.Y(0), PA.X(c2[0]), PA.Y(c2[1]), K.v, { width: 2.6, head: 9 });
        tx(ctx, 'columns of zS - T', PA.x + 4, PA.y + 30, { size: 13, color: K.v, align: 'left', font: 'sans' });
        tx(ctx, `signed area ${f2(d)}`, PA.x + PA.w - 4, PA.y + PA.h - 10, { size: 13.5, color: col, align: 'right', font: 'sans' });
        // graph of p
        seg(ctx, GA.x, GA.Y(0), GA.x + GA.w, GA.Y(0), C.GREY_C, { width: 1.2 });
        seg(ctx, GA.X(0), GA.y, GA.X(0), GA.y + GA.h, C.GREY_C, { width: 1.2 });
        curve(ctx, GA, pz, -1.53, 1.53, K.p, { width: 2.4 });
        seg(ctx, GA.X(z), GA.Y(0), GA.X(z), GA.Y(pz(z)), col, { width: 1.3, dash: [4, 3] });
        dot(ctx, GA.X(z), GA.Y(pz(z)), col, 5.5);
        tx(ctx, `z = ${f2(z)}`, GA.X(z), GA.Y(0) + 13, { size: 13, color: C.GREY_A });
        tx(ctx, 'p(z) = 2z^{2} - 1', GA.X(0) + 10, GA.y + 8, { size: 14.5, color: K.p, align: 'left' });
        tx(ctx, 'zS - T = S(zI - S^{-1}T)', 172, 420, { size: 14, color: C.GREY_A });
        tx(ctx, 'p(z) = (det S)(z^{2} - 1/2)', 172, 444, { size: 14.5, color: K.p });
        tx(ctx, 'degree 2 = dim V, leading coeff 2 = det S', 172, 464, { size: 13, color: K.s });
      });
      // ---- 9C.13
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 332, 50, 296, 422, { title: '9C.13  n = 4, eigenvalues 1, 2, 3, 4', color: K.p });
        tx(ctx, 'q(z) = (z - 1)(z - 2)(z - 3)(z - 4)', 480, 96, { size: 14.5, color: K.p });
        // expanded polynomial with the two coefficients coloured
        tx(ctx, '= z^{4} - 10z^{3}', 410, 122, { size: 14.5, color: C.GREY_A, align: 'right' });
        tx(ctx, '+ 35z^{2}', 446, 122, { size: 14.5, color: p.ha > 0.5 ? K.hi : C.GREY_A });
        tx(ctx, '- 50z', 500, 122, { size: 14.5, color: p.hb > 0.5 ? K.hi : C.GREY_A });
        tx(ctx, '+ 24', 542, 122, { size: 14.5, color: C.GREY_A });
        const X = i => 372 + 48 * i;
        for (let i = 0; i < 4; i++) tx(ctx, `z - ${lam[i]}`, X(i), 148, { size: 13.5, color: K.p });
        tx(ctx, 'term', 574, 148, { size: 13.5, color: C.GREY_B, font: 'sans' });
        seg(ctx, 346, 159, 614, 159, C.GREY_D, { width: 1 });
        const cell = (i, y, pick, a) => fade(ctx, a, () => {
          rect(ctx, X(i) - 19, y - 9, 38, 18, pick ? K.e : C.GREY_D, pick ? 0.22 : 0.0, { stroke: pick ? K.e : C.GREY_D, width: 1.2 });
          tx(ctx, pick ? `-${lam[i]}` : 'z', X(i), y + 1, { size: 13.5, color: pick ? K.e : C.GREY_B });
        });
        // part (a): choose -lam_j, -lam_k from two factors
        pairs.forEach(([j, k], r) => {
          const a = 0.18 + 0.82 * clamp(p.ra * 7 - r), y = 174 + 21 * r;
          for (let i = 0; i < 4; i++) cell(i, y, i === j || i === k, a);
          fade(ctx, a, () => tx(ctx, `+${lam[j] * lam[k]}z^{2}`, 574, y + 1, { size: 13.5, color: K.e }));
        });
        fade(ctx, 0.18 + 0.82 * clamp(p.ra * 7 - 6), () => {
          tx(ctx, 'Σ_{j<k} λ_{j}λ_{k} = 2+3+4+6+8+12 = 35', 480, 304, { size: 14, color: K.hi });
        });
        seg(ctx, 346, 320, 614, 320, C.GREY_D, { width: 1 });
        // part (b): choose z from factor k only
        for (let r = 0; r < 4; r++) {
          const a = 0.18 + 0.82 * clamp(p.rb * 5 - r), y = 338 + 21 * r, pr = lam.filter((_, i) => i !== r).reduce((u, v) => u * v, 1);
          for (let i = 0; i < 4; i++) cell(i, y, i !== r, a);
          fade(ctx, a, () => tx(ctx, `-${pr}z`, 574, y + 1, { size: 13.5, color: K.e }));
        }
        fade(ctx, 0.18 + 0.82 * clamp(p.rb * 5 - 4), () => {
          tx(ctx, '(-1)^{3} Σ_{k} Π_{j≠k} λ_{j} = -(24+12+8+6) = -50', 480, 430, { size: 13.5, color: K.hi });
        });
        tx(ctx, 'pick -λ (pink) or z from each factor', 480, 458, { size: 13, color: C.GREY_B, font: 'sans' });
      });
      // ---- 9C.14 and 9C.15
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 638, 50, 300, 422, { title: '9C.14-9C.15  det √T and polar', color: K.s });
        PC.draw(ctx);
        const A = (x, y) => [PC.X(x), PC.Y(y)];
        poly(ctx, [A(0, 0), A(1, 0), A(1, 1), A(0, 1)], C.GREY_B, { fa: 0, dash: [4, 3], width: 1.2 });
        const d = p.d;
        fade(ctx, (1 - d) * (0.35 + 0.65 * p.t2), () => {
          para(ctx, PC, [3.4, 1.2], [1.2, 1.6], K.w, { fa: 0.1, width: 1.8, dash: [6, 4] });
          tx(ctx, '+4', ...A(3.15, 2.0), { size: 14, color: K.w, bold: true });
          tx(ctx, 'T', ...A(4.55, 2.45), { size: 14.5, color: K.w });
        });
        para(ctx, PC, [1.8, 0.4], [0.4, 1.2], K.T, { fa: 0.22, fill: K.s, width: 2 });
        tx(ctx, '+2', ...A(1.1, 0.8), { size: 14, color: K.s, bold: true });
        tx(ctx, '√T', ...A(2.45, 1.6), { size: 14, color: K.T });
        fade(ctx, d, () => {
          seg(ctx, ...A(-0.4, 0), ...A(4.8, 0), K.U, { width: 1.6, dash: [7, 4] });
          para(ctx, PC, [1.8, -0.4], [0.4, -1.2], K.bad, { fa: 0.2, width: 2 });
          tx(ctx, '-2', ...A(1.1, -0.8), { size: 14, color: K.bad, bold: true });
          tx(ctx, 'T = S√(T^{*}T)', ...A(3.4, -1.25), { size: 14, color: K.bad });
          tx(ctx, 'mirror S', ...A(4.2, 0.25), { size: 13, color: K.U });
        });
        fade(ctx, 1 - d, () => {
          tx(ctx, 'T = [[3.4, 1.2], [1.2, 1.6]] ≥ 0', 788, 352, { size: 14, color: K.T });
          tx(ctx, '√T = [[1.8, 0.4], [0.4, 1.2]] ≥ 0', 788, 376, { size: 14, color: K.T });
          tx(ctx, 'det √T = 2 ≥ 0,   det T = 4', 788, 408, { size: 14.5, color: K.s });
          tx(ctx, '(det √T)^{2} = det T,  so  det √T = √(det T)', 788, 436, { size: 13.5, color: K.hi });
        });
        fade(ctx, d, () => {
          tx(ctx, 'S = diag(1, -1) unitary,  |det S| = 1', 788, 352, { size: 14, color: K.U });
          tx(ctx, 'T = [[1.8, 0.4], [-0.4, -1.2]],  det T = -2', 788, 376, { size: 13.5, color: K.bad });
          tx(ctx, 'T^{*}T = [[3.4, 1.2], [1.2, 1.6]],  det = 4', 788, 404, { size: 13.5, color: K.T });
          tx(ctx, '|det T| = 2 = √(det T^{*}T) = √4', 788, 436, { size: 14.5, color: K.hi });
        });
      });
    }, { a: 1, b: 0, c: 0, z: 1, ra: 0, rb: 0, ha: 0, hb: 0, t2: 0, d: 0 });
    const n = F.note(s, 'By 9.49(a), p(z) = (det S) det(zI − S^{−1}T) = (det S) q_{S⁻¹T}(z), a degree-n polynomial with leading coefficient det S.');
    s.step('9C.12 Since S ∈ L(V) is invertible, det S ≠ 0 (9.50) and zS − T = S(zI − S<sup>−1</sup>T) for every z ∈ F.', t => {
      t.to(L, { z: 0 }, { dur: 1.2 });
      t.then(0.15);
      t.to(L, { z: 1.5 }, { dur: 1.6 });
      F.say(t, n, 'By 9.49(a), p(z) = (det S) det(zI − S^{−1}T) = (det S) q_{S⁻¹T}(z), a degree-n polynomial with leading coefficient det S.');
    });
    s.step('9C.13(a) Over C (n = dim V &gt; 2), Theorem 9.62 gives q(z) = (z − λ<sub>1</sub>)(z − λ<sub>2</sub>)…(z − λ<sub>n</sub>), eigenvalues repeated by multiplicity.', t => {
      t.to(L, { a: 0, b: 1, ha: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { ra: 1 }, { dur: 1.8, ease: 'linear' });
      F.say(t, n, 'Picking z from n − 2 factors and (−λ_{j})(−λ_{k}) = +λ_{j} λ_{k} from the other two: coeff(z^{n−2}) = Σ_{j<k} λ_{j} λ_{k}.');
    });
    s.step('9C.13(b) Picking z from 1 factor (index k) and (−λ<sub>j</sub>) from the other n − 1 factors (j ≠ k):', t => {
      t.to(L, { ha: 0, hb: 1 }, { dur: 0.5 });
      t.to(L, { rb: 1 }, { dur: 1.6, ease: 'linear' });
      F.say(t, n, 'Gives coeff(z) = (−1)^{n−1} Σ_{k=1}^{n} (Π_{1 ≤ j ≤ n, j ≠ k} λ_{j}).');
    });
    s.step('9C.14 Let T ≥ 0: then √(T) is a positive operator (7.39), so det(√(T)) ≥ 0 (9.59).', t => {
      t.to(L, { b: 0, c: 1, hb: 0 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { t2: 1 }, { dur: 1 });
      F.say(t, n, 'By 9.49(a), (det √(T))^{2} = det((√(T))^{2}) = det T ⇒ taking unique nonnegative roots, det √(T) = √(det T).');
    });
    s.step('9C.15 Polar Decomposition (7.93) writes T = S √(T<sup>∗</sup> T) with S unitary (|det S| = 1 by 9.58).', t => {
      t.to(L, { d: 1 }, { dur: 1.4 });
      F.say(t, n, 'By 9.49(a), 9.58, 9.59 & 9C.14: |det T| = |det S| |det √(T^{∗} T)| = 1 · √(det(T^{∗} T)).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 9C.16-9C.17
  (function () {
    if (!document.getElementById('s-9c16-9c17-jacobi-derivative-and-ellipsoid')) return;
    const s = new Scene('#s-9c16-9c17-jacobi-derivative-and-ellipsoid');
    F.title(s, "Exercises 9C.16-9C.17: g'(0) = tr T for g(x) = det(I + xT), and the volume of an ellipsoid");
    // 9C.16: T = [[1, 2], [3, 0]], tr T = 1, det T = -6, q(z) = z^2 - z - 6 = (z - 3)(z + 2).
    // I + xT has columns (1 + x, 3x), (2x, 1); g(x) = det(I + xT) = 1 + x - 6x^2 = x^2 q(-1/x).
    // At x = 0.25: -1/x = -4, q(-4) = 14, (0.25)^2 * 14 = 0.875 = g(0.25).
    const PA = plane({ x: 40, y: 118, w: 230, h: 190, xr: [-0.75, 2.0], yr: [-0.95, 1.95] });
    const GA = plane({ x: 318, y: 90, w: 280, h: 214, xr: [-0.45, 0.6], yr: [-0.9, 1.5], equal: false, grid: false });
    const g = x => 1 + x - 6 * x * x;
    // 9C.17: T(u, v, w) = (2u, 1.5v, w); det T = 3, vol T(B) = 3 * 4pi/3 = 4pi = 12.57.
    const V = view3([770, 206], 44);
    const L = F.layer(s, (ctx, p) => {
      // ---- 9C.16
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 588, 422, { title: "9C.16  g(x) = det(I + xT),  g'(0) = tr T", color: K.p });
        tx(ctx, 'T =', 56, 94, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 62, 74, [['1', '2'], ['3', '0']], { cw: 26, ch: 20, size: 14.5 });
        tx(ctx, 'tr T = 1,  det T = -6', 192, 94, { size: 14, color: K.s });
        PA.draw(ctx);
        const x = p.x, A = (u, v) => [PA.X(u), PA.Y(v)];
        const c1 = [1 + x, 3 * x], c2 = [2 * x, 1], d = det2(c1, c2);
        poly(ctx, [A(0, 0), A(1, 0), A(1, 1), A(0, 1)], C.GREY_B, { fa: 0, dash: [4, 3], width: 1.2 });
        para(ctx, PA, c1, c2, d >= 0 ? K.s : K.bad, { fa: 0.22, width: 1.8 });
        vec(ctx, ...A(0, 0), ...A(c1[0], c1[1]), K.v, { width: 2.4, head: 9 });
        vec(ctx, ...A(0, 0), ...A(c2[0], c2[1]), K.v, { width: 2.4, head: 9 });
        tx(ctx, 'I + xT maps the unit square', PA.X(0.65), PA.y + PA.h + 14, { size: 13, color: C.GREY_B, font: 'sans' });
        tx(ctx, `area ${f2(d)}`, PA.X(1.85), PA.Y(-0.5), { size: 14, color: d >= 0 ? K.s : K.bad, align: 'right' });
        // graph of g
        seg(ctx, GA.x, GA.Y(0), GA.x + GA.w, GA.Y(0), C.GREY_C, { width: 1.2 });
        seg(ctx, GA.X(0), GA.y, GA.X(0), GA.y + GA.h, C.GREY_C, { width: 1.2 });
        for (const v of [-0.4, 0.25, 0.5]) { seg(ctx, GA.X(v), GA.Y(0) - 3, GA.X(v), GA.Y(0) + 3, C.GREY_C, { width: 1 }); tx(ctx, String(v), GA.X(v), GA.Y(0) + 13, { size: 13, color: C.GREY_C, font: 'sans' }); }
        seg(ctx, GA.X(0) - 3, GA.Y(1), GA.X(0) + 3, GA.Y(1), C.GREY_C, { width: 1 });
        tx(ctx, '1', GA.X(0) - 8, GA.Y(1), { size: 13, color: C.GREY_C, align: 'right', font: 'sans' });
        tx(ctx, 'x', GA.x + GA.w - 4, GA.Y(0) - 12, { size: 14, color: C.GREY_B });
        fade(ctx, 0.3 + 0.7 * p.gc, () => curve(ctx, GA, g, -0.45, 0.6, K.p, { width: 2.4 }));
        fade(ctx, p.tg, () => {
          clipP(ctx, GA, () => seg(ctx, GA.X(-0.45), GA.Y(0.55), GA.X(0.6), GA.Y(1.6), K.s, { width: 2, dash: [7, 4] }));
          tx(ctx, 'slope tr T = 1', GA.X(0.3), GA.Y(1.38), { size: 14, color: K.s, align: 'right' });
          dot(ctx, GA.X(0), GA.Y(1), K.hi, 5.5);
        });
        seg(ctx, GA.X(x), GA.Y(0), GA.X(x), GA.Y(g(x)), C.GREY_B, { width: 1.2, dash: [4, 3] });
        dot(ctx, GA.X(x), GA.Y(g(x)), d >= 0 ? K.s : K.bad, 5.5);
        tx(ctx, `g(${f2(x)}) = ${f2(g(x))}`, GA.X(x) + 8, GA.Y(g(x)) + (x > 0.15 ? -14 : 18), { size: 13.5, color: C.GREY_A, align: 'left' });
        tx(ctx, 'g(x) = 1 + x - 6x^{2}', GA.x + GA.w - 4, GA.y + GA.h - 12, { size: 14.5, color: K.p, align: 'right' });
        // the four algebra lines, one per step
        const rows = [
          ['q(z) = det(zI - T) = z^{2} - (tr T)z + a_{0} = z^{2} - z - 6', p.l1],
          ['x = 0.25:  I + xT = (-0.25)(-4I - T),  (-0.25)^{2} q(-4) = 14/16 = 0.875', p.l2],
          ['g(x) = (-x)^{2} q(-1/x) = 1 + (tr T)x + a_{0}x^{2} = 1 + x - 6x^{2}', p.l3],
          ["g'(x) = 1 - 12x,   g'(0) = 1 = tr T", p.l4]];
        rows.forEach(([str, a], i) => fade(ctx, 0.25 + 0.75 * a, () => {
          tx(ctx, str, 316, 352 + 30 * i, { size: 14.5, color: a > 0.5 && i === p.cur ? K.hi : C.GREY_A });
        }));
      });
      // ---- 9C.17
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 620, 50, 318, 422, { title: '9C.17  T(unit ball) is an ellipsoid', color: K.w });
        const e = p.e, a = lerp(1, 2, e), b = lerp(1, 1.5, e), c = 1;
        const M = [[a, 0, 0], [0, b, 0], [0, 0, c]];
        const O = V.pr(0, 0, 0);
        seg(ctx, ...O, ...V.pr(2.6, 0, 0), C.GREY_C, { width: 1.2 });
        seg(ctx, ...O, ...V.pr(0, 2.1, 0), C.GREY_C, { width: 1.2 });
        seg(ctx, ...O, ...V.pr(0, 0, 2.2), C.GREY_C, { width: 1.2 });
        sil(ctx, V, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], C.GREY_B, { dash: [5, 4], width: 1.4 });
        sil(ctx, V, M, K.w, { fill: K.w, fa: 0.13, width: 2.2 });
        ring(ctx, V, [a, 0, 0], [0, 0, c], K.w, { width: 1.1, dash: [3, 3] });
        ring(ctx, V, [a, 0, 0], [0, b, 0], K.w, { width: 1.1, dash: [3, 3] });
        vec(ctx, ...O, ...V.pr(a, 0, 0), K.s, { width: 2.4, head: 8 });
        vec(ctx, ...O, ...V.pr(0, b, 0), K.s, { width: 2.4, head: 8 });
        vec(ctx, ...O, ...V.pr(0, 0, c), K.s, { width: 2.4, head: 8 });
        const ta = V.pr(a, 0, 0), tb = V.pr(0, b, 0), tc = V.pr(0, 0, c);
        tx(ctx, 'a', ta[0] - 9, ta[1] - 11, { size: 14.5, color: K.s });
        tx(ctx, 'b', tb[0] + 10, tb[1] + 9, { size: 14.5, color: K.s });
        tx(ctx, 'c', tc[0] - 9, tc[1] + 2, { size: 14.5, color: K.s, align: 'right' });
        tx(ctx, `a = ${f2(a)},  b = ${f2(b)},  c = 1`, 779, 318, { size: 13.5, color: K.s });
        tx(ctx, 'B: u^{2} + v^{2} + w^{2} < 1,  vol B = 4π/3', 779, 344, { size: 13.5, color: C.GREY_B });
        tx(ctx, `T(u, v, w) = (au, bv, cw),  det T = abc = ${f2(a * b * c)}`, 779, 370, { size: 13.5, color: K.T });
        tx(ctx, '(x/a)^{2} + (y/b)^{2} + (z/c)^{2} < 1', 779, 396, { size: 14, color: K.w });
        tx(ctx, `vol T(B) = abc · 4π/3 = ${f2(a * b * c * 4 * PI / 3)}`, 779, 426, { size: 14.5, color: K.hi });
        fade(ctx, e, () => tx(ctx, 'here 3 · 4π/3 = 4π', 779, 452, { size: 13.5, color: K.s }));
      });
    }, { a: 1, b: 0, x: 0.25, gc: 0, tg: 0, l1: 0, l2: 0, l3: 0, l4: 0, cur: 0, e: 1 });
    const n = F.note(s, 'q(z) = z^{n} − (tr T) z^{n−1} + a_{n−2} z^{n−2} + ⋯ + a_{0}.');
    s.step('9C.16 Let n = dim V and let q(z) = det(zI − T) be the characteristic polynomial of T; by 9.65 it has the form:', t => {
      t.set(L, { cur: 0 });
      t.to(L, { l1: 1 }, { dur: 0.8 });
      F.say(t, n, 'q(z) = z^{n} − (tr T) z^{n−1} + a_{n−2} z^{n−2} + ⋯ + a_{0}.');
    });
    s.step('9C.16 For every nonzero x ∈ F, factor I + xT = (−x)((−1/x)I − T) and use det(cS) = c<sup>n</sup> det S:', t => {
      t.set(L, { cur: 1 });
      t.to(L, { l2: 1 }, { dur: 0.8 });
      F.say(t, n, 'g(x) = det(I + xT) = (−x)^{n} det((−1/x)I − T) = (−x)^{n} q(−1/x).');
    });
    s.step('9C.16 Substitute q(−1/x) = (−1/x)<sup>n</sup> − (tr T)(−1/x)<sup>n−1</sup> + a<sub>n−2</sub>(−1/x)<sup>n−2</sup> + ⋯ + a<sub>0</sub>:', t => {
      t.set(L, { cur: 2 });
      t.to(L, { l3: 1, gc: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { x: -0.3 }, { dur: 1.2 });
      t.then(0.1);
      t.to(L, { x: 0.3 }, { dur: 1.6 });
      F.say(t, n, 'g(x) = 1 + (tr T)x + a_{n−2} x^{2} + ⋯ + (−1)^{n} a_{0} x^{n} (which also holds at x = 0, where g(0) = det I = 1).');
    });
    s.step('9C.16 Differentiating the polynomial g(x) = 1 + (tr T)x + a<sub>n−2</sub> x<sup>2</sup> + … at x = 0 immediately gives:', t => {
      t.set(L, { cur: 3 });
      t.to(L, { l4: 1, tg: 1, x: 0.05 }, { dur: 1.4 });
      F.say(t, n, "g′(0) = tr T.");
    });
    s.step('9C.17 Let Ω = B = {(u,v,w) in R<sup>3</sup> : u<sup>2</sup> + v<sup>2</sup> + w<sup>2</sup> &lt; 1} (open unit ball in R<sup>3</sup>, volume 4π/3) and T(u,v,w) = (au,bv,cw) with a, b, c &gt; 0.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.set(L, { e: 0 });
      t.then(0.1);
      t.to(L, { e: 1 }, { dur: 1.8 });
      F.say(t, n, '(x,y,z) = (au,bv,cw) in T(B) ⇔ (x/a)^{2} + (y/b)^{2} + (z/c)^{2} < 1, and det T = abc, so volume = (4/3) π abc.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 9C.18-9C.19
  (function () {
    if (!document.getElementById('s-9c18-9c19-hadamard-equality-and-positive-diag')) return;
    const s = new Scene('#s-9c18-9c19-hadamard-equality-and-positive-diag');
    F.title(s, 'Exercises 9C.18-9C.19: Hadamard equality means orthogonal columns, and det T ≤ Π ⟨Te_k, e_k⟩');
    // 9C.18: A = [[3, 1], [1, 2]], v_1 = (3, 1), v_2 = (1, 2): det A = 5, ||v_1|| = √10, ||v_2|| = √5,
    // R_{1,1} = √10, R_{1,2} = R_{2,2} = 5/√10 = 1.58, product of norms √50 = 7.07.
    // Turning v_2 (length √5) until v_2 ⊥ v_1 ends at (-1, 3)/√2.
    const PA = plane({ x: 34, y: 76, w: 424, h: 226, xr: [-1.4, 4.4], yr: [-0.55, 3.35] });
    const a0 = Math.atan2(2, 1), a1 = Math.atan2(3, -1), r5 = Math.sqrt(5), r10 = Math.sqrt(10);
    // 9C.19: T = [[3.4, 1.2], [1.2, 1.6]], √T = [[1.8, 0.4], [0.4, 1.2]]; ONB e_1 = (cos h, sin h), e_2 = (-sin h, cos h).
    // <Te_1, e_1><Te_2, e_2> = 5.44 at h = 0 and 4 = det T at h = atan(1/2) (eigenbasis).
    const PB = plane({ x: 494, y: 76, w: 430, h: 226, xr: [-1.95, 2.6], yr: [-1.32, 2.5] });
    const TT = [[3.4, 1.2], [1.2, 1.6]], RT = [[1.8, 0.4], [0.4, 1.2]], hE = Math.atan2(1, 2);
    const qf = (M, u) => u[0] * (M[0][0] * u[0] + M[0][1] * u[1]) + u[1] * (M[1][0] * u[0] + M[1][1] * u[1]);
    const L = F.layer(s, (ctx, p) => {
      // ---- 9C.18
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 448, 422, { title: '9C.18  |det A| = Π ||v_k||  ⇔  columns orthogonal', color: K.v });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        const ang = lerp(a0, a1, p.r), v1 = [3, 1], v2 = [r5 * Math.cos(ang), r5 * Math.sin(ang)];
        const q1 = [3 / r10, 1 / r10], R12 = v2[0] * q1[0] + v2[1] * q1[1], R22 = det2(v1, v2) / r10;
        const q2 = [-q1[1], q1[0]];
        // Hadamard box: sides ||v_1|| along q_1 and ||v_2|| along q_2
        const hb = [r5 * q2[0], r5 * q2[1]];
        para(ctx, PA, v1, hb, K.s, { fa: 0.05, width: 1.4, dash: [6, 4] });
        fade(ctx, 1 - p.r, () => tx(ctx, '||v_{1}|| ||v_{2}||', ...A(-0.5, 1.75), { size: 13.5, color: K.s, align: 'right' }));
        para(ctx, PA, v1, v2, K.s, { fa: 0.25, fill: K.s, width: 2 });
        // projection of v_2 onto the line of v_1 and the height R_{2,2}
        const foot = [R12 * q1[0], R12 * q1[1]];
        clipP(ctx, PA, () => seg(ctx, ...A(-1.5 * q1[0] * 1.2, -1.5 * q1[1] * 1.2), ...A(4.4 * q1[0] * 1.05, 4.4 * q1[1] * 1.05), C.GREY_C, { width: 1, dash: [3, 4] }));
        fade(ctx, clamp(Math.abs(R12) * 2), () => {
          seg(ctx, ...A(0, 0), ...A(foot[0], foot[1]), K.U, { width: 4 });
          tx(ctx, `R_{1,2} = ${f2(R12)}`, A(foot[0], foot[1])[0] + 14, A(foot[0], foot[1])[1] + 14, { size: 13.5, color: K.U, align: 'left' });
        });
        seg(ctx, ...A(foot[0], foot[1]), ...A(v2[0], v2[1]), K.hi, { width: 1.8, dash: [5, 3] });
        ra(ctx, ...A(foot[0], foot[1]), ...A(4 * q1[0], 4 * q1[1]), ...A(v2[0], v2[1]), K.hi);
        tx(ctx, `R_{2,2} = ${f2(R22)}`, A(v2[0], v2[1])[0] + (p.r > 0.5 ? -10 : 10), (A(foot[0], foot[1])[1] + A(v2[0], v2[1])[1]) / 2 - 4, { size: 13.5, color: K.hi, align: p.r > 0.5 ? 'right' : 'left' });
        vec(ctx, ...A(0, 0), ...A(3, 1), K.v, { width: 3, head: 10 });
        vec(ctx, ...A(0, 0), ...A(v2[0], v2[1]), K.v, { width: 3, head: 10 });
        tx(ctx, 'v_{1}', ...A(3.3, 0.8), { size: 15, color: K.v });
        tx(ctx, 'v_{2}', A(v2[0], v2[1])[0] + (p.r > 0.5 ? -14 : 14), A(v2[0], v2[1])[1] - 8, { size: 15, color: K.v });
        const dA = det2(v1, v2);
        tx(ctx, `v_{1} = (3, 1),  v_{2} = (${f2(v2[0])}, ${f2(v2[1])})`, 246, 330, { size: 14, color: K.v });
        tx(ctx, `|det A| = R_{1,1}R_{2,2} = √10 · ${f2(R22)} = ${f2(Math.abs(dA))}`, 246, 358, { size: 14, color: K.s });
        tx(ctx, `||v_{1}|| ||v_{2}|| = √10 · √5 = ${f2(r10 * r5)}`, 246, 384, { size: 14, color: K.s });
        tx(ctx, '||v_{2}||^{2} = R_{1,2}^{2} + R_{2,2}^{2},  so  R_{2,2} ≤ ||v_{2}||', 246, 414, { size: 14, color: C.GREY_A });
        fade(ctx, p.r, () => tx(ctx, 'R_{1,2} = 0:  R diagonal, v_{1} ⊥ v_{2}, equality', 246, 444, { size: 14, color: K.hi }));
      });
      // ---- 9C.19
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 480, 50, 458, 422, { title: '9C.19  positive T:  det T ≤ Π ⟨Te_k, e_k⟩', color: K.T });
        PB.draw(ctx);
        const A = (x, y) => [PB.X(x), PB.Y(y)];
        const h = p.h * hE, e1 = [Math.cos(h), Math.sin(h)], e2 = [-Math.sin(h), Math.cos(h)];
        const w1 = mv(RT, e1), w2 = mv(RT, e2), d1 = qf(TT, e1), d2 = qf(TT, e2);
        circ(ctx, ...A(0, 0), PB.k, C.GREY_C, { dash: [4, 4], width: 1.2 });
        // image of the unit circle under √T
        ctx.save(); ctx.beginPath();
        for (let i = 0; i <= 120; i++) { const t = 2 * PI * i / 120, u = mv(RT, [Math.cos(t), Math.sin(t)]); i ? ctx.lineTo(...A(u[0], u[1])) : ctx.moveTo(...A(u[0], u[1])); }
        ctx.strokeStyle = K.T; ctx.lineWidth = 1.3; ctx.setLineDash([5, 4]); ctx.stroke(); ctx.restore();
        fade(ctx, 0.35 + 0.65 * p.w, () => {
          para(ctx, PB, w1, w2, K.s, { fa: 0.22, width: 1.8 });
          tx(ctx, 'area 2', ...A((w1[0] + w2[0]) / 2 + 0.05, (w1[1] + w2[1]) / 2), { size: 13.5, color: K.s, bold: true });
          vec(ctx, ...A(0, 0), ...A(w1[0], w1[1]), K.T, { width: 2.8, head: 10 });
          vec(ctx, ...A(0, 0), ...A(w2[0], w2[1]), K.T, { width: 2.8, head: 10 });
          tx(ctx, 'v_{1} = √Te_{1}', A(w1[0], w1[1])[0] + 6, A(w1[0], w1[1])[1] + 16, { size: 13.5, color: K.T, align: 'left' });
          tx(ctx, 'v_{2} = √Te_{2}', A(w2[0], w2[1])[0] - 8, A(w2[0], w2[1])[1] - 12, { size: 13.5, color: K.T, align: 'right' });
          if (p.h > 0.97) ra(ctx, ...A(0, 0), ...A(w1[0], w1[1]), ...A(w2[0], w2[1]), K.hi, 11);
        });
        vec(ctx, ...A(0, 0), ...A(e1[0], e1[1]), K.v, { width: 2.4, head: 9 });
        vec(ctx, ...A(0, 0), ...A(e2[0], e2[1]), K.v, { width: 2.4, head: 9 });
        tx(ctx, 'e_{1}', A(e1[0], e1[1])[0] + 4, A(e1[0], e1[1])[1] - 12, { size: 14.5, color: K.v });
        tx(ctx, 'e_{2}', A(e2[0], e2[1])[0] - 12, A(e2[0], e2[1])[1] + 12, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'T = [[3.4, 1.2], [1.2, 1.6]],  √T = [[1.8, 0.4], [0.4, 1.2]]', 709, 326, { size: 13.5, color: K.T });
        tx(ctx, `||v_{k}||^{2} = ⟨Te_{k}, e_{k}⟩:   ${f2(d1)},  ${f2(d2)}`, 709, 350, { size: 14, color: C.GREY_A });
        // bars: det T against the diagonal product
        fade(ctx, 0.3 + 0.7 * p.bar, () => {
          const u = 48, x0 = 640;
          tx(ctx, 'det T', x0 - 8, 378, { size: 13.5, color: K.s, align: 'right' });
          rect(ctx, x0, 370, 4 * u, 16, K.s, 0.8);
          tx(ctx, '4.00', x0 + 4 * u + 6, 378, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, 'Π ⟨Te_{k}, e_{k}⟩', x0 - 8, 402, { size: 13.5, color: K.T, align: 'right' });
          rect(ctx, x0, 394, d1 * d2 * u, 16, K.T, 0.8);
          tx(ctx, f2(d1 * d2), x0 + d1 * d2 * u + 6, 402, { size: 13.5, color: K.T, align: 'left' });
          seg(ctx, x0 + 4 * u, 364, x0 + 4 * u, 414, K.hi, { width: 1.4, dash: [3, 3] });
        });
        fade(ctx, 1 - p.h, () => tx(ctx, 'det T = (det √T)^{2} = |det A|^{2} ≤ Π ||v_{k}||^{2}', 709, 438, { size: 14, color: K.hi }));
        fade(ctx, p.h, () => {
          tx(ctx, 'eigenbasis e_{k} = (2, 1)/√5, (-1, 2)/√5', 709, 430, { size: 14, color: K.hi });
          tx(ctx, '⟨Te_{1}, e_{2}⟩ = 0:  product 4 · 1 = det T', 709, 454, { size: 14, color: K.hi });
        });
      });
    }, { a: 1, b: 0, r: 0, w: 0, bar: 0, h: 0 });
    const n = F.note(s, 'In proof of 9.66, |det A| = Π_{k=1}^{n} R_{k,k} ≤ Π_{k=1}^{n} ‖R_{.,k}‖ = Π_{k=1}^{n} ‖v_{k}‖.');
    s.step('9C.18 Let A ∈ F<sup>n,n</sup> be invertible with columns v<sub>1</sub>, …, v<sub>n</sub>, and take QR factorization A = QR with R<sub>k,k</sub> &gt; 0.', t => {
      t.to(L, { a: 1 }, { dur: 0.4 });
      F.say(t, n, 'In proof of 9.66, |det A| = Π_{k=1}^{n} R_{k,k} ≤ Π_{k=1}^{n} ‖R_{.,k}‖ = Π_{k=1}^{n} ‖v_{k}‖.');
    });
    s.step('9C.18 Product of positive numbers equals upper-bound product iff R<sub>k,k</sub> = ‖R<sub>.,k</sub>‖ for every k.', t => {
      t.to(L, { r: 1 }, { dur: 2 });
      F.say(t, n, '⇔ R_{j,k} = 0 for all j < k ⇔ R is diagonal ⇔ v_{k} = R_{k,k} q_{k} ⇔ v_{1}, …, v_{n} are pairwise orthogonal.');
    });
    s.step('9C.19(a) Let T ∈ L(V) be positive, e<sub>1</sub>, …, e<sub>n</sub> an ONB of V, and set A = M(√(T), (e<sub>1</sub>, …, e<sub>n</sub>)) with columns v<sub>1</sub>, …, v<sub>n</sub>.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { w: 1 }, { dur: 1 });
      F.say(t, n, 'Because e_{1}, …, e_{n} is an ONB and √(T) is self-adjoint, ‖v_{k}‖^{2} = ‖√(T)e_{k}‖^{2} = ⟨Te_{k}, e_{k}⟩.');
    });
    s.step('9C.19(a) Apply Hadamard\'s inequality (9.66) to A and square both nonnegative sides (using det T = |det A|<sup>2</sup>):', t => {
      t.to(L, { bar: 1 }, { dur: 1 });
      F.say(t, n, 'det T = |det A|^{2} ≤ (Π_{k=1}^{n} ‖v_{k}‖)^{2} = Π_{k=1}^{n} ‖v_{k}‖^{2} = Π_{k=1}^{n} ⟨Te_{k}, e_{k}⟩.');
    });
    s.step('9C.19(b) When T is invertible, √(T) (hence A) is invertible: equality holds iff |det A| = prod ‖v<sub>k</sub>‖, iff the v<sub>k</sub> are orthogonal (9C.18).', t => {
      t.to(L, { h: 1 }, { dur: 2.2 });
      F.say(t, n, '⇔ 0 = ⟨√(T)e_{j}, √(T)e_{k}⟩ = ⟨Te_{j}, e_{k}⟩ for all j ≠ k ⇔ M(T, (e_{k})) is diagonal ⇔ each e_{k} is an eigenvector.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 9C.20
  (function () {
    if (!document.getElementById('s-9c20-sharp-cn-nn2-hadamard-bound')) return;
    const s = new Scene('#s-9c20-sharp-cn-nn2-hadamard-bound');
    F.title(s, 'Exercise 9C.20: entries bounded by c force |det A| ≤ c^{n} n^{n/2}, and Sylvester matrices attain it');
    // c = 1, n = 2: A = [[0.8, -0.5], [0.6, 0.9]] (columns (0.8, 0.6), (-0.5, 0.9), det 1.02) morphs into
    // H_2 = [[1, 1], [1, -1]] (columns (1, 1), (1, -1), |det| = 2 = 2^{2/2}).
    const PA = plane({ x: 40, y: 78, w: 264, h: 226, xr: [-1.75, 1.75], yr: [-1.75, 1.75] });
    // log10(n!) against log10(n^{n/2}) = (n/2) log10 n for n = 1..100; at n = 100: 157.97 and 100.
    const GB = plane({ x: 380, y: 84, w: 228, h: 214, xr: [0, 100], yr: [0, 165], equal: false, grid: false });
    const lf = n => { let s = 0; for (let k = 2; k <= n; k++) s += Math.log10(k); return s; };
    const lh = n => (n / 2) * Math.log10(n);
    // Sylvester: H_1 = [1], H_{2r} = [[H_r, H_r], [H_r, -H_r]].
    const syl = m => { let H = [[1]]; for (let i = 0; i < m; i++) H = [...H.map(r => [...r, ...r]), ...H.map(r => [...r, ...r.map(x => -x)])]; return H; };
    const H4 = syl(2), H8 = syl(3);
    const L = F.layer(s, (ctx, p) => {
      // ---- the n = 2 picture
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 300, 422, { title: 'c = 1, n = 2:  columns of A', color: K.v });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        poly(ctx, [A(-1, -1), A(1, -1), A(1, 1), A(-1, 1)], K.U, { fa: 0.1, width: 1.6 });
        tx(ctx, '|A_{j,k}| ≤ c', ...A(-1.0, -1.6), { size: 13.5, color: K.U });
        fade(ctx, 0.2 + 0.8 * p.c, () => {
          circ(ctx, ...A(0, 0), Math.SQRT2 * PA.k, K.s, { width: 1.8, dash: [6, 4] });
          tx(ctx, 'radius c√n = √2', ...A(0.95, -1.6), { size: 13.5, color: K.s });
        });
        const h = p.h, v1 = [lerp(0.8, 1, h), lerp(0.6, 1, h)], v2 = [lerp(-0.5, 1, h), lerp(0.9, -1, h)], d = det2(v1, v2);
        fade(ctx, 0.3 + 0.7 * p.d, () => para(ctx, PA, v1, v2, d >= 0 ? K.s : K.bad, { fa: 0.25, width: 1.6 }));
        vec(ctx, ...A(0, 0), ...A(v1[0], v1[1]), K.v, { width: 3, head: 10 });
        vec(ctx, ...A(0, 0), ...A(v2[0], v2[1]), K.v, { width: 3, head: 10 });
        tx(ctx, 'v_{1}', A(v1[0], v1[1])[0] + 14, A(v1[0], v1[1])[1] - 6, { size: 15, color: K.v });
        tx(ctx, 'v_{2}', A(v2[0], v2[1])[0] + (h > 0.5 ? 16 : -14), A(v2[0], v2[1])[1] + (h > 0.5 ? 8 : -6), { size: 15, color: K.v });
        const n1 = Math.hypot(...v1), n2 = Math.hypot(...v2);
        tx(ctx, `A = [[${f2(v1[0])}, ${f2(v2[0])}], [${f2(v1[1])}, ${f2(v2[1])}]]`, 172, 334, { size: 14, color: K.T });
        tx(ctx, `||v_{k}||^{2} ≤ 1 + 1:  ||v_{1}|| = ${f2(n1)},  ||v_{2}|| = ${f2(n2)}`, 172, 362, { size: 13.5, color: K.s });
        fade(ctx, 0.3 + 0.7 * p.d, () => tx(ctx, `|det A| = ${f2(Math.abs(d))} ≤ (√2)^{2} = 2`, 172, 392, { size: 14.5, color: K.hi }));
        fade(ctx, h, () => {
          tx(ctx, 'H_{2} = [[1, 1], [1, -1]]: orthogonal', 172, 424, { size: 14, color: K.hi });
          tx(ctx, 'columns on the circle, |det H_{2}| = 2', 172, 448, { size: 14, color: K.hi });
        });
      });
      // ---- the size comparison
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 332, 50, 296, 422, { title: 'c = 1:  log_{10} of the two bounds', color: K.s });
        const G = GB;
        seg(ctx, G.x, G.Y(0), G.x + G.w, G.Y(0), C.GREY_C, { width: 1.2 });
        seg(ctx, G.x, G.y, G.x, G.y + G.h, C.GREY_C, { width: 1.2 });
        for (const v of [25, 50, 75, 100]) tx(ctx, String(v), G.X(v), G.Y(0) + 13, { size: 13, color: C.GREY_C, font: 'sans' });
        for (const v of [50, 100, 150]) { seg(ctx, G.x, G.Y(v), G.x + G.w, G.Y(v), '#1b1e27', { width: 1 }); tx(ctx, String(v), G.x - 6, G.Y(v), { size: 13, color: C.GREY_C, align: 'right', font: 'sans' }); }
        tx(ctx, 'n', G.x + G.w + 10, G.Y(0), { size: 14, color: C.GREY_B });
        curve(ctx, G, lf, 1, 100, K.bad, { width: 2.4 });
        curve(ctx, G, lh, 1, 100, K.s, { width: 2.4 });
        tx(ctx, 'n!', G.X(62) - 10, G.Y(lf(62)) - 10, { size: 14.5, color: K.bad });
        tx(ctx, 'n^{n/2}', G.X(80), G.Y(lh(80)) + 18, { size: 14.5, color: K.s });
        fade(ctx, p.cmp, () => {
          dot(ctx, G.X(100), G.Y(lf(100)), K.bad, 5); dot(ctx, G.X(100), G.Y(100), K.s, 5);
          vec(ctx, G.X(100) + 10, G.Y(100), G.X(100) + 10, G.Y(lf(100)) + 4, K.hi, { width: 2, head: 8 });
          tx(ctx, 'gap at n = 100:', G.X(36), G.Y(152), { size: 13.5, color: K.hi });
          tx(ctx, '157.97 - 100 = 57.97', G.X(36), G.Y(152) + 18, { size: 13.5, color: K.hi });
        });
        tx(ctx, '100! ≈ 9.33 × 10^{157}', 480, 334, { size: 14.5, color: K.bad });
        tx(ctx, '100^{50} = 10^{100}', 480, 360, { size: 14.5, color: K.s });
        fade(ctx, 0.3 + 0.7 * p.cmp, () => {
          tx(ctx, 'ratio ≈ 9.33 × 10^{57}', 480, 392, { size: 15, color: K.hi });
          tx(ctx, 'Hadamard: |det A| ≤ Π ||v_{k}||', 480, 424, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'naive 9.46: n! terms, each ≤ c^{n}', 480, 448, { size: 13.5, color: C.GREY_A });
        });
      });
      // ---- Sylvester matrices
      fade(ctx, 0.55 + 0.45 * p.e, () => {
        panel(ctx, 638, 50, 300, 422, { title: 'sharp when n = 2^{m}:  Sylvester H_{n}', color: K.T });
        tx(ctx, 'H_{2r} = [[H_{r}, H_{r}], [H_{r}, -H_{r}]]', 788, 88, { size: 14, color: K.T });
        matrix(ctx, 660, 104, H4.map(r => r.map(x => (x > 0 ? '1' : '-1'))), { cw: 30, ch: 26, size: 14.5,
          color: (r, c) => (H4[r][c] > 0 ? K.v : K.bad), bg: (r, c) => (H4[r][c] > 0 ? K.v : K.bad) });
        tx(ctx, 'H_{4}', 802, 126, { size: 15, color: K.T });
        tx(ctx, '|det H_{4}| = 16', 862, 154, { size: 13.5, color: K.s });
        tx(ctx, '= 4^{4/2}', 862, 176, { size: 13.5, color: K.s });
        const cs = 15, gx = 664, gy = 230;
        for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) rect(ctx, gx + c * cs, gy + r * cs, cs - 2, cs - 2, H8[r][c] > 0 ? K.v : K.bad, 0.75);
        tx(ctx, 'H_{8}', 802, 250, { size: 15, color: K.T });
        tx(ctx, 'blue +1, red -1', 862, 280, { size: 13, color: C.GREY_B, font: 'sans' });
        tx(ctx, '|det H_{8}| = 4096', 862, 310, { size: 13.5, color: K.s });
        tx(ctx, '= 8^{8/2}', 862, 332, { size: 13.5, color: K.s });
        fade(ctx, 0.35 + 0.65 * p.e, () => {
          tx(ctx, 'columns pairwise orthogonal,', 788, 384, { size: 14, color: C.GREY_A });
          tx(ctx, 'each of norm √n', 788, 406, { size: 14, color: C.GREY_A });
          tx(ctx, '|det(cH_{n})| = (c√n)^{n} = c^{n}n^{n/2}', 788, 440, { size: 14.5, color: K.hi });
        });
      });
    }, { a: 1, b: 0, e: 0, c: 0, d: 0, h: 0, cmp: 0 });
    const n = F.note(s, 'For each column k = 1, …, n, ‖v_{k}‖^{2} = |A_{1,k}|^{2} + ⋯ + |A_{n,k}|^{2} ≤ c^{2} + ⋯ + c^{2} = n c^{2}.');
    s.step('9C.20 Let A ∈ F<sup>n,n</sup> satisfy |A<sub>j,k</sub>| ≤ c for all 1 ≤ j, k ≤ n (note c ≥ 0 since |A<sub>j,k</sub>| ≥ 0), with columns v<sub>1</sub>, …, v<sub>n</sub>.', t => {
      t.to(L, { a: 1 }, { dur: 0.4 });
      F.say(t, n, 'For each column k = 1, …, n, ‖v_{k}‖^{2} = |A_{1,k}|^{2} + ⋯ + |A_{n,k}|^{2} ≤ c^{2} + ⋯ + c^{2} = n c^{2}.');
    });
    s.step('9C.20 Taking nonnegative square roots gives ‖v<sub>k</sub>‖ ≤ c √(n) = c n<sup>1/2</sup> for every k.', t => {
      t.to(L, { c: 1 }, { dur: 1.2 });
      F.say(t, n, 'Now substitute into Hadamard\'s inequality (Theorem 9.66):');
    });
    s.step('9C.20 Multiply across all n columns:', t => {
      t.to(L, { d: 1 }, { dur: 1.2 });
      F.say(t, n, '|det A| ≤ Π_{k=1}^{n} ‖v_{k}‖ ≤ Π_{k=1}^{n} (c n^{1/2}) = c^{n} n^{n/2}.');
    });
    s.step('Book p. 369 Magnitude comparison at c = 1, n = 100: naive 9.46 bound gives 100! ~ 9.33 x 10<sup>157</sup>.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { cmp: 1 }, { dur: 1.2 });
      F.say(t, n, 'Whereas Hadamard\'s bound gives 100^{50} = 10^{100}: smaller by a factor of about 9.33 x 10^{57}.');
    });
    s.step('Book p. 369 Why sharp when n = 2<sup>m</sup>: Sylvester-Walsh matrices H<sub>2<sup>m</sup></sub> have entries +-1 (and pairwise orthogonal columns).', t => {
      t.to(L, { b: 0, a: 1, e: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { h: 1 }, { dur: 1.6 });
      F.say(t, n, 'By Ex 9C.18, |det(c H_{n})| = Π_{k=1}^{n} (c √(n)) = c^{n} n^{n/2} with every entry of absolute value c.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 9C.21
  (function () {
    if (!document.getElementById('s-9c21-axiomatic-uniqueness-of-determinant')) return;
    const s = new Scene('#s-9c21-axiomatic-uniqueness-of-determinant');
    F.title(s, 'Exercise 9C.21: a multiplicative δ that agrees with det on diagonal matrices is det');
    // Shear S_c = I + cE_{1,2} with c = 1/2, D = diag(2, 1): D S_c D^{-1} = I + E_{1,2} = S_c^2.
    const PB = plane({ x: 348, y: 180, w: 264, h: 140, xr: [-0.25, 2.35], yr: [-0.3, 1.35] });
    // U = [[2, 4, 2], [0, 3, 6], [0, 0, 1]] = diag(2, 3, 1) V, V = [[1, 2, 1], [0, 1, 2], [0, 0, 1]]
    //   = (I - 3E_{1,3})(I + 2E_{1,2})(I + 2E_{2,3}); det U = 6.
    const L = F.layer(s, (ctx, p) => {
      // ---- steps 1-2
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 300, 422, { title: 'similarity invariance, singular A', color: K.T });
        tx(ctx, 'δ(AB) = δ(A)δ(B)', 172, 98, { size: 14.5, color: K.T });
        tx(ctx, 'δ(diag(λ_{1}, .., λ_{n})) = λ_{1} ⋯ λ_{n}', 172, 122, { size: 14, color: K.s });
        tx(ctx, 'δ(P)δ(P^{-1}) = δ(I) = 1', 172, 148, { size: 14, color: C.GREY_A });
        // colour-coded similarity line
        const y = 186;
        tx(ctx, 'δ(P^{-1}AP) =', 146, y, { size: 14.5, color: C.GREY_A, align: 'right' });
        tx(ctx, 'δ(P^{-1})', 154, y, { size: 14.5, color: K.e, align: 'left' });
        tx(ctx, 'δ(A)', 216, y, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'δ(P)', 254, y, { size: 14.5, color: K.e, align: 'left' });
        fade(ctx, p.sim, () => {
          bow(ctx, 180, y + 12, 268, y + 12, K.e, { bend: -16, width: 1.6, head: 7 });
          tx(ctx, 'product 1', 224, y + 38, { size: 13, color: K.e, font: 'sans' });
          tx(ctx, '= δ(A)', 172, y + 62, { size: 15, color: K.hi });
        });
        seg(ctx, 40, 264, 304, 264, C.GREY_D, { width: 1 });
        fade(ctx, 0.3 + 0.7 * p.sg, () => {
          tx(ctx, 'A singular:  A ~ U, U_{1,1} = 0', 172, 286, { size: 14, color: K.bad });
          matrix(ctx, 40, 304, [['0', '2', '1'], ['0', '3', '4'], ['0', '0', '5']], { cw: 26, ch: 22, size: 14,
            color: (r, c) => (c === 0 ? K.bad : C.GREY_A), bg: (r, c) => (c === 0 ? K.bad : null) });
          tx(ctx, '=', 130, 337, { size: 15, color: C.GREY_A });
          matrix(ctx, 144, 304, [['0', '2', '1'], ['0', '3', '4'], ['0', '0', '5']], { cw: 26, ch: 22, size: 14,
            color: (r, c) => (c === 0 ? K.bad : C.GREY_A) });
          matrix(ctx, 230, 304, [['0', '0', '0'], ['0', '1', '0'], ['0', '0', '1']], { cw: 24, ch: 22, size: 14,
            color: (r, c) => (r === c ? (r === 0 ? K.bad : K.s) : C.GREY_C) });
          tx(ctx, 'U = U · diag(0, 1, 1)', 172, 396, { size: 14, color: C.GREY_A });
          tx(ctx, 'δ(U) = δ(U) · 0 = 0', 172, 422, { size: 14.5, color: K.hi });
          tx(ctx, 'δ(A) = δ(U) = 0 = det A', 172, 448, { size: 14.5, color: K.hi });
        });
      });
      // ---- steps 3-4
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 332, 50, 296, 422, { title: 'shears:  δ(S_{c}) = δ(S_{c})^{2}', color: K.v });
        tx(ctx, 'S_{c} = I + cE_{1,2},  here c = 1/2', 480, 98, { size: 14.5, color: K.T });
        tx(ctx, 'D = diag(2, 1),   S_{c}S_{-c} = I', 480, 124, { size: 14, color: C.GREY_A });
        tx(ctx, 'D S_{c} D^{-1} = I + 2cE_{1,2} = S_{c}^{2}', 480, 152, { size: 14.5, color: K.T });
        PB.draw(ctx);
        const A = (x, y) => [PB.X(x), PB.Y(y)];
        poly(ctx, [A(0, 0), A(1, 0), A(1, 1), A(0, 1)], C.GREY_B, { fa: 0.06, dash: [4, 3], width: 1.3 });
        const c1 = 0.5 * p.s1;
        fade(ctx, 0.4 + 0.6 * Math.min(1, p.s1 * 2), () => {
          poly(ctx, [A(0, 0), A(1, 0), A(1 + c1, 1), A(c1, 1)], K.T, { fa: 0.18, width: 2 });
          tx(ctx, 'S_{1/2}', ...A(0.55 + c1 * 0.5, 0.5), { size: 14, color: K.T });
        });
        fade(ctx, p.s2 > 0 ? 1 : 0, () => {
          const c2 = 0.5 + 0.5 * p.s2;
          poly(ctx, [A(0, 0), A(1, 0), A(1 + c2, 1), A(c2, 1)], K.w, { fa: 0.14, width: 2 });
          tx(ctx, 'S_{1/2}^{2} = S_{1}', A(1 + c2, 1)[0] + 4, A(1 + c2, 1)[1] - 14, { size: 14, color: K.w, align: 'right' });
        });
        tx(ctx, 'every shear keeps area 1', 480, 342, { size: 13.5, color: K.s, font: 'sans' });
        fade(ctx, 0.3 + 0.7 * p.s2, () => {
          tx(ctx, 'δ(S_{c}) = δ(D S_{c} D^{-1}) = δ(S_{c}^{2})', 480, 378, { size: 14.5, color: C.GREY_A });
          tx(ctx, '= δ(S_{c})^{2},   δ(S_{c}) ≠ 0', 480, 404, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'so  δ(S_{c}) = 1 = det S_{c}', 480, 436, { size: 15, color: K.hi });
        });
      });
      // ---- step 5
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 638, 50, 300, 422, { title: 'invertible A ~ U = diag(λ) V', color: K.s });
        tx(ctx, 'U =', 700, 126, { size: 15, color: C.GREY_A, align: 'right' });
        matrix(ctx, 708, 94, [['2', '4', '2'], ['0', '3', '6'], ['0', '0', '1']], { cw: 30, ch: 22, size: 14.5,
          color: (r, c) => (r === c ? K.e : C.GREY_A) });
        tx(ctx, 'det U = 6', 868, 126, { size: 14, color: K.s });
        tx(ctx, '=', 662, 196, { size: 15, color: C.GREY_A });
        matrix(ctx, 676, 164, [['2', '0', '0'], ['0', '3', '0'], ['0', '0', '1']], { cw: 28, ch: 22, size: 14.5,
          color: (r, c) => (r === c ? K.e : C.GREY_C) });
        matrix(ctx, 780, 164, [['1', '2', '1'], ['0', '1', '2'], ['0', '0', '1']], { cw: 28, ch: 22, size: 14.5,
          color: (r, c) => (r === c ? C.GREY_A : c > r ? K.T : C.GREY_C) });
        tx(ctx, 'diag(λ)', 718, 246, { size: 13.5, color: K.e });
        tx(ctx, 'V', 822, 246, { size: 14, color: K.T });
        fade(ctx, 0.3 + 0.7 * p.f, () => {
          tx(ctx, 'V = (I - 3E_{1,3})(I + 2E_{1,2})(I + 2E_{2,3})', 788, 280, { size: 13.5, color: K.T });
          const xs = [700, 788, 876], lab = ['-3', '2', '2'], pos = [[0, 2], [0, 1], [1, 2]];
          xs.forEach((x, i) => {
            const cells = [['1', '0', '0'], ['0', '1', '0'], ['0', '0', '1']];
            cells[pos[i][0]][pos[i][1]] = lab[i];
            matrix(ctx, x - 36, 296, cells, { cw: 24, ch: 19, size: 13.5,
              color: (r, c) => (r === pos[i][0] && c === pos[i][1] ? K.hi : C.GREY_C) });
          });
          tx(ctx, 'δ(V) = 1 · 1 · 1', 788, 376, { size: 14.5, color: K.hi });
        });
        fade(ctx, 0.3 + 0.7 * p.f, () => {
          tx(ctx, 'δ(A) = δ(U) = δ(diag(2, 3, 1)) δ(V)', 788, 410, { size: 14, color: C.GREY_A });
          tx(ctx, '= 2 · 3 · 1 = 6 = det A', 788, 436, { size: 15, color: K.hi });
        });
      });
    }, { a: 1, b: 0, c: 0, sim: 0, sg: 0, s1: 0, s2: 0, f: 0 });
    const n = F.note(s, 'Hence δ is similarity-invariant: δ(P^{−1} A P) = δ(P^{−1}) δ(A) δ(P) = δ(A).');
    s.step('9C.21 First note δ(I) = 1*…*1 = 1; for invertible P, 1 = δ(I) = δ(P) δ(P<sup>−1</sup>), so δ(P) ≠ 0.', t => {
      t.to(L, { sim: 1 }, { dur: 1.2 });
      F.say(t, n, 'Hence δ is similarity-invariant: δ(P^{−1} A P) = δ(P^{−1}) δ(A) δ(P) = δ(A).');
    });
    s.step('9C.21 Case 1 (A not invertible): by Theorem 5.44 (or Jordan Form 8.46), A is similar to an upper-triangular matrix U with eigenvalue 0 on its diagonal.', t => {
      t.to(L, { sg: 1 }, { dur: 1.2 });
      F.say(t, n, 'Ordering basis so U_{1,1} = 0 makes column 1 of U all zeros, so U = U · diag(0, 1, …, 1) and δ(A) = δ(U) = 0 = det A.');
    });
    s.step('9C.21 Case 2 (A invertible): first evaluate δ on any elementary upper-triangular shear S<sub>c</sub> = I + c E<sub>j,k</sub> (j &lt; k).', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { s1: 1 }, { dur: 1.2 });
      F.say(t, n, 'Note S_{c} is invertible (S_{c} S_{−c} = I), so δ(S_{c}) ≠ 0; let D = diag with D_{j,j} = 2 and all other diagonal entries 1.');
    });
    s.step('9C.21 Direct multiplication gives D S<sub>c</sub> D<sup>−1</sup> = I + 2c E<sub>j,k</sub> = (I + c E<sub>j,k</sub>)<sup>2</sup> = S<sub>c</sub><sup>2</sup>.', t => {
      t.to(L, { s2: 1 }, { dur: 1.4 });
      F.say(t, n, 'By similarity invariance, δ(S_{c}) = δ(D S_{c} D^{−1}) = δ(S_{c}^{2}) = δ(S_{c})^{2}, so δ(S_{c}) = 1.');
    });
    s.step('9C.21 Finally, invertible A ∈ C<sup>n,n</sup> is similar to upper-triangular U = diag(λ<sub>1</sub>, …, λ<sub>n</sub>) V with V upper-triangular with 1s on the diagonal.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { f: 1 }, { dur: 1.2 });
      F.say(t, n, 'Eliminating entries above diagonal factors V into shears I + c E_{j,k}, so δ(A) = λ_{1} … λ_{n} = det A.');
    });
    s.done();
  })();
})();
