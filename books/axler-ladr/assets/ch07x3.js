/* Axler, Linear Algebra Done Right 4e, ch07x3 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, lerp, clamp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue/singular value pink, polynomial orange, adjoint/functional maroon,
  // null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, adj: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI;

  // Number with at most d decimals, trailing zeros dropped.
  function fmt(x, d = 2) {
    let r = Math.round(x * Math.pow(10, d)) / Math.pow(10, d);
    if (Math.abs(r) < 1e-9) r = 0;
    return String(r);
  }
  // Weight of step i while the step index prop k moves (1 at k = i, 0 one step away).
  const near = (k, i) => clamp(1 - Math.abs(k - i));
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
  function tick(ctx, x, y, r, color) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.lineCap = 'round'; ctx.beginPath();
    ctx.moveTo(x - r, y); ctx.lineTo(x - r * 0.3, y + r * 0.7); ctx.lineTo(x + r, y - r * 0.8); ctx.stroke(); ctx.restore();
  }
  // A filled polygon with outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The whole line through the origin of plane P in direction (dx, dy), clipped to the plane box.
  function line(ctx, P, dx, dy, color, o = {}) {
    const n = Math.hypot(dx, dy) || 1, L = 40;
    clipP(ctx, P, () => seg(ctx, P.X(-L * dx / n), P.Y(-L * dy / n), P.X(L * dx / n), P.Y(L * dy / n), color, o));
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
  // Region between f and the x-axis on [a, b], filled with colour col.
  function area(ctx, P, f, a, b, col, fa = 0.3) {
    ctx.save(); ctx.beginPath(); ctx.moveTo(P.X(a), P.Y(0));
    const n = 220;
    for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n; ctx.lineTo(P.X(x), P.Y(f(x))); }
    ctx.lineTo(P.X(b), P.Y(0)); ctx.closePath();
    ctx.globalAlpha *= fa; ctx.fillStyle = col; ctx.fill(); ctx.restore();
  }
  // A highlight frame around a panel, shown with weight a.
  function glow(ctx, x, y, w, h, a) {
    fade(ctx, a, () => panel(ctx, x, y, w, h, { color: K.hi, width: 2.2 }));
  }

  // ---------------------------------------------------------------- Scene 1: 7A.23-7A.25
  (function () {
    if (!document.getElementById('s-7a23-7a25-pythagoras-and-conjugated-minpoly')) return;
    const s = new Scene('#s-7a23-7a25-pythagoras-and-conjugated-minpoly');
    F.title(s, 'Exercises 7A.23-7A.25: orthogonal eigenvectors give a 6-8-10 triangle, and T^{*} conjugates the minimal polynomial');
    // 7A.23 example: w = (2, 0), v = (0, 2), Tw = 4w = (8, 0), Tv = 3v = (0, 6), T(v + w) = (8, 6)
    const PA = plane({ x: 40, y: 80, w: 412, h: 292, xr: [-0.9, 9.4], yr: [-0.9, 6.9] });
    // 7A.24-7A.25 example: T = diag(i, 2) on C^2, minpoly z^2 - (2 + i)z + 2i = (z - i)(z - 2)
    const PC = plane({ x: 490, y: 288, w: 190, h: 172, xr: [-2.6, 2.7], yr: [-2.4, 2.4], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7A.23
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 440, 422, { title: '7A.23  ‖v‖ = ‖w‖ = 2,  Tv = 3v,  Tw = 4w', color: K.s });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        // eigenvalue labels on the two eigenlines
        tx(ctx, 'λ = 3', A(0, 6.55)[0] + 8, A(0, 6.55)[1], { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'λ = 4', A(9.25, 0)[0], A(9.25, 0)[1] - 13, { size: 14, color: K.e, align: 'right' });
        // the right triangle
        fade(ctx, p.hy, () => {
          seg(ctx, ...A(8, 0), ...A(8, 6), K.w, { width: 2, dash: [6, 4] });
          ra(ctx, ...A(8, 0), ...A(0, 0), ...A(8, 6), K.hi, 11);
          tx(ctx, '‖3v‖ = 6', A(8, 3)[0] - 8, A(8, 3)[1], { size: 14, color: K.s, align: 'right' });
          tx(ctx, '‖4w‖ = 8', A(5.4, 0.45)[0], A(5.4, 0.45)[1], { size: 14, color: K.s });
        });
        vec(ctx, ...A(0, 0), ...A(0, 6), K.w, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(8, 0), K.w, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(0, 2), K.v, { width: 4, head: 12 });
        vec(ctx, ...A(0, 0), ...A(2, 0), K.v, { width: 4, head: 12 });
        ra(ctx, ...A(0, 0), ...A(1, 0), ...A(0, 1), K.hi, 12);
        vec(ctx, ...A(0, 0), ...A(8, 6), K.w, { width: 4, u: p.hy, head: 13 });
        fade(ctx, p.hy, () => {
          tx(ctx, 'T(v + w) = 3v + 4w', A(3.2, 3.55)[0], A(3.2, 3.55)[1], { size: 15, color: K.w, align: 'right' });
          tx(ctx, '‖·‖ = 10', A(4.4, 2.6)[0] + 18, A(4.4, 2.6)[1] + 8, { size: 15, color: K.s, bold: true, align: 'left' });
        });
        tx(ctx, 'v', A(0, 1.1)[0] + 10, A(0, 1.1)[1], { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'Tv = 3v', A(0, 5.9)[0] + 10, A(0, 5.9)[1], { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'w', A(1.1, 0)[0], A(1.1, 0)[1] + 15, { size: 15, color: K.v });
        tx(ctx, 'Tw = 4w', A(6.6, 0)[0], A(6.6, 0)[1] + 15, { size: 15, color: K.w });
        tx(ctx, '3 ≠ 4  ⇒  ⟨v, w⟩ = 0 (7.22)  ⇒  ⟨3v, 4w⟩ = 12⟨v, w⟩ = 0', 244, 398, { size: 14 });
        fade(ctx, 0.3 + 0.7 * p.hy, () => {
          tx(ctx, '‖3v + 4w‖^{2} = 9 · 4 + 16 · 4 = 36 + 64 = 100', 244, 424, { size: 14.5, color: K.s });
          tx(ctx, '‖T(v + w)‖ = 10', 244, 452, { size: 16, color: K.hi, bold: true });
        });
      });
      // ---- 7A.24: coefficients of the minimal polynomial and of its conjugate
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 476, 50, 460, 196, { title: '7A.24  conjugate every coefficient', color: K.p });
        tx(ctx, 'a_{0}', 525, 90, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'a_{1}', 593, 90, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'z^{2}', 661, 90, { size: 13.5, color: C.GREY_B });
        slots(ctx, 494, 100, ['2i', '-2 - i', '1'], { cw: 62, ch: 28, size: 14.5, color: K.p });
        tx(ctx, 'p(z) = z^{2} - (2 + i)z + 2i', 704, 114, { size: 14, color: K.p, align: 'left' });
        [525, 593].forEach(x => vec(ctx, x, 131, x, 145, K.hi, { width: 2, head: 7, u: p.cf }));
        fade(ctx, p.cf, () => {
          slots(ctx, 494, 148, ['-2i', '-2 + i', '1'], { cw: 62, ch: 28, size: 14.5, color: K.p, textColor: i => (i < 2 ? K.hi : C.WHITE) });
          tx(ctx, 'conj(p)(z) = z^{2} - (2 - i)z - 2i', 704, 162, { size: 14, color: K.p, align: 'left' });
        });
        tx(ctx, '(q(T))^{*} = Σ conj(c_{k})(T^{*})^{k} = conj(q)(T^{*})', 706, 196, { size: 14, color: K.adj });
        fade(ctx, 0.35 + 0.65 * p.mp, () => {
          tx(ctx, 'p(T) = 0  ⇔  conj(p)(T^{*}) = 0,  same degree, monic', 706, 224, { size: 14, color: p.mp > 0.5 ? K.hi : C.GREY_A });
        });
      });
      // ---- 7A.24-7A.25 in the complex plane
      fade(ctx, 0.55 + 0.45 * Math.max(p.eB, p.eC), () => {
        panel(ctx, 476, 256, 460, 216, { title: '7A.25  roots reflect across the real axis', color: K.e });
        PC.draw(ctx);
        const Z = (x, y) => [PC.X(x), PC.Y(y)];
        tx(ctx, 'Re', PC.x + PC.w + 2, PC.Y(0) + 13, { size: 13, color: C.GREY_B, align: 'right' });
        tx(ctx, 'Im', PC.X(0) + 6, PC.y + 8, { size: 13, color: C.GREY_B, align: 'left' });
        seg(ctx, PC.x, PC.Y(0), PC.x + PC.w, PC.Y(0), K.hi, { width: 1.2, dash: [3, 4] });
        // coefficients a_0 = 2i, a_1 = -2 - i and their conjugates
        fade(ctx, 1 - 0.75 * p.rt, () => {
          [[0, 2, 'a_{0}'], [-2, -1, 'a_{1}']].forEach(([x, y, l]) => {
            dot(ctx, ...Z(x, y), K.p, 5);
            tx(ctx, l, Z(x, y)[0] - 9, Z(x, y)[1], { size: 13.5, color: K.p, align: 'right' });
            vec(ctx, ...Z(x, y), ...Z(x, -y * 0.86), K.p, { width: 1.4, dash: [3, 3], head: 7, u: p.cf });
            fade(ctx, p.cf, () => dot(ctx, ...Z(x, -y), K.p, 5, { hollow: true }));
          });
        });
        // roots i, 2 and the conjugate roots -i, 2
        fade(ctx, 0.25 + 0.75 * p.rt, () => {
          dot(ctx, ...Z(0, 1), K.e, 6); dot(ctx, ...Z(2, 0), K.e, 6);
          tx(ctx, 'i', Z(0, 1)[0] + 9, Z(0, 1)[1] - 2, { size: 15, color: K.e, align: 'left' });
          tx(ctx, '2', Z(2, 0)[0], Z(2, 0)[1] - 14, { size: 15, color: K.e });
          vec(ctx, ...Z(0, 1), ...Z(0, -0.8), K.e, { width: 1.6, dash: [3, 3], head: 7, u: p.rt });
          fade(ctx, p.rt, () => {
            dot(ctx, ...Z(0, -1), K.e, 6, { hollow: true });
            tx(ctx, '-i', Z(0, -1)[0] + 9, Z(0, -1)[1] + 2, { size: 15, color: K.e, align: 'left' });
            circ(ctx, ...Z(2, 0), 10, K.e, { width: 1.4 });
          });
        });
        tx(ctx, 'T = diag(i, 2),  T^{*} = diag(-i, 2)', 812, 296, { size: 13.5, color: K.T });
        fade(ctx, 0.3 + 0.7 * p.rt, () => {
          tx(ctx, 'minpoly(T) = (z - i)(z - 2)', 812, 330, { size: 13.5, color: K.p });
          tx(ctx, 'minpoly(T^{*}) = (z + i)(z - 2)', 812, 356, { size: 13.5, color: K.p });
          tx(ctx, 'i ≠ 2  ⇒  -i ≠ 2', 812, 390, { size: 14, color: K.e });
          tx(ctx, 'distinct roots stay distinct', 812, 414, { size: 13.5 });
          tx(ctx, 'T diag. ⇔ T^{*} diag. (5.62)', 812, 444, { size: 14, color: K.hi, bold: true });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, hy: 0, cf: 0, mp: 0, rt: 0 });
    const n = F.note(s, 'Hence 3v and 4w are also orthogonal (⟨3v, 4w⟩ = 12⟨v, w⟩ = 0).');
    s.step('7A.23 Because T is normal and Tv = 3v, Tw = 4w have distinct eigenvalues 3 ≠ 4, Theorem 7.22 gives ⟨v, w⟩ = 0.', t => {
      F.say(t, n, 'Hence 3v and 4w are also orthogonal (⟨3v, 4w⟩ = 12⟨v, w⟩ = 0).');
    });
    s.step('7A.23 Apply the Pythagorean Theorem (6.12) with ‖v‖ = ‖w‖ = 2:', t => {
      t.to(L, { hy: 1 }, { dur: 1.4 });
      F.say(t, n, '‖T(v + w)‖^{2} = ‖3v + 4w‖^{2} = ‖3v‖^{2} + ‖4w‖^{2} = 9(4) + 16(4) = 36 + 64 = 100, so ‖T(v + w)‖ = 10.');
    });
    s.step('7A.24 For any polynomial q(z) = Σ<sub>k=0</sub><sup>d</sup> c<sub>k</sub> z<sup>k</sup>, define q̄(z) = Σ<sub>k=0</sub><sup>d</sup> conj(c<sub>k</sub>) z<sup>k</sup>.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { cf: 1 }, { dur: 1.2 });
      F.say(t, n, '(q(T))^{∗} = Σ_{k=0}^{d} conj(c_{k}) (T^{k})^{∗} = Σ_{k=0}^{d} conj(c_{k}) (T^{∗})^{k} = q̄(T^{∗}).');
    });
    s.step('7A.24 By Ex 7A.2, q(T) = 0 ⇔ (q(T))<sup>∗</sup> = 0 ⇔ q̄(T<sup>∗</sup>) = 0; since q ↔ q̄ preserves degree and monic leading terms, the smallest-degree monic polynomial annihilating T<sup>∗</sup> is p̄(z) = conj(a<sub>0</sub>) + conj(a<sub>1</sub>)z + ⋯ + conj(a<sub>m−1</sub>)z<sup>m−1</sup> + z<sup>m</sup>.', t => {
      t.to(L, { mp: 1 }, { dur: 0.8 });
      F.say(t, n, '');
    });
    s.step('7A.25 By Theorem 5.62, T is diagonalizable iff minpoly(T) = (z − λ<sub>1</sub>)…(z − λ<sub>m</sub>) with λ<sub>1</sub>, …, λ<sub>m</sub> distinct.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.7 });
      t.then(0.1);
      t.to(L, { rt: 1 }, { dur: 1.4 });
      F.say(t, n, 'Conjugation is a bijection on F, so conj(λ_{1}), …, conj(λ_{m}) are distinct, and minpoly(T^{∗}) = prod (z − conj(λ_{k})).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7A.26
  (function () {
    if (!document.getElementById('s-7a26-rank-one-selfadjoint-and-normal')) return;
    const s = new Scene('#s-7a26-rank-one-selfadjoint-and-normal');
    F.title(s, 'Exercise 7A.26: Tv = ⟨v, u⟩x and T^{*}v = ⟨v, x⟩u agree, or commute, exactly when x lies on span(u)');
    // u = (1, 0.5); generic x = (0.3, 1); dependent cases x = 1.2u and x = -1.2u; test vector v = (0.5, 1.4)
    const u = [1, 0.5], V = [0.5, 1.4];
    const ip = (a, b) => a[0] * b[0] + a[1] * b[1];
    const sc = (c, a) => [c * a[0], c * a[1]];
    const box = { w: 272, h: 230, xr: [-1.3, 2.4], yr: [-0.9, 1.6] };
    const PT = plane(Object.assign({ x: 36, y: 76 }, box));
    const PS = plane(Object.assign({ x: 344, y: 76 }, box));
    const angG = Math.atan2(1, 0.3), rG = Math.hypot(0.3, 1);
    const angU = Math.atan2(0.5, 1), nU = Math.hypot(1, 0.5);
    const L = F.layer(s, (ctx, p) => {
      const x = [p.r * Math.cos(p.ang), p.r * Math.sin(p.ang)];
      const aligned = clamp(1 - Math.abs(Math.sin(p.ang - angU)) * 6);
      const Tf = a => sc(ip(a, u), x), Sf = a => sc(ip(a, x), u);
      const lab = (P, pt, str, col, dx, dy, al = 'left', size = 14.5) => tx(ctx, str, P.X(pt[0]) + dx, P.Y(pt[1]) + dy, { size, color: col, align: al });
      // ---- the two planes
      [[PT, 'T', 24], [PS, 'T^{*}', 332]].forEach(([P, nm, px], j) => {
        panel(ctx, px, 50, 296, 262, { title: j ? 'T^{*}v = ⟨v, x⟩u' : 'Tv = ⟨v, u⟩x', color: j ? K.adj : K.T });
        P.draw(ctx);
        const nullDir = j ? [-x[1], x[0]] : [-u[1], u[0]];
        const rngDir = j ? u : x;
        line(ctx, P, ...rngDir, j ? K.adj : K.w, { width: 1.6, dash: [6, 5] });
        line(ctx, P, ...nullDir, K.bad, { width: 3 });
        const nd = Math.hypot(...nullDir), tip = [nullDir[0] / nd * 1.45, nullDir[1] / nd * 1.45];
        if (tip[1] < 0) { tip[0] = -tip[0]; tip[1] = -tip[1]; }
        lab(P, tip, j ? 'null T^{*}' : 'null T', K.bad, 8, 2, 'left', 14);
        lab(P, [2.3, 1.48], j ? 'range = span u' : 'range = span x', j ? K.adj : K.w, 0, 0, 'right', 13);
        if (!j) fade(ctx, p.gh, () => {
          line(ctx, P, -x[1], x[0], K.bad, { width: 1.6, dash: [4, 4] });
          const g = Math.hypot(x[0], x[1]), gt = [-x[1] / g * 1.0, x[0] / g * 1.0];
          if (gt[1] < 0) { gt[0] = -gt[0]; gt[1] = -gt[1]; }
          if (aligned < 0.5) lab(P, gt, 'null T^{*}', K.bad, -8, 0, 'right', 13);
          fade(ctx, aligned, () => tick(ctx, P.X(-0.9), P.Y(1.25), 9, K.hi));
        });
        vec(ctx, P.X(0), P.Y(0), P.X(u[0]), P.Y(u[1]), K.v, { width: 3.2 });
        lab(P, u, 'u', K.v, 4, 14);
        vec(ctx, P.X(0), P.Y(0), P.X(x[0]), P.Y(x[1]), K.w, { width: 3.2 });
        const xl = Math.hypot(...x);
        lab(P, x, 'x', K.w, x[0] < 0 ? -12 : 8, x[1] < 0 ? 12 : -10, x[0] < 0 ? 'right' : 'left');
        fade(ctx, (1 - aligned) * (p.r > 1.2 ? 0 : 1) * near(p.k, 1), () => lab(P, x, '(0.3, 1)', C.GREY_B, 8, 8, 'left', 13));
        // step 2: a test vector v with Tv = T^*v
        fade(ctx, p.sv, () => {
          vec(ctx, P.X(0), P.Y(0), P.X(V[0]), P.Y(V[1]), K.v, { width: 2, dash: [5, 4], head: 8 });
          lab(P, V, 'v', K.v, -8, 2, 'right');
          const im = j ? Sf(V) : Tf(V);
          vec(ctx, P.X(0), P.Y(0), P.X(im[0]), P.Y(im[1]), j ? K.adj : K.w, { width: 3.6 });
          lab(P, im, j ? 'T^{*}v' : 'Tv', j ? K.adj : K.w, 6, 12);
        });
        // step 3: Tu and T^*u
        fade(ctx, p.su, () => {
          const im = j ? Sf(u) : Tf(u);
          vec(ctx, P.X(0), P.Y(0), P.X(im[0]), P.Y(im[1]), K.hi, { width: 3.4 });
          lab(P, im, j ? 'T^{*}u' : 'Tu', K.hi, -8, j ? -14 : 2, 'right');
        });
        // step 4: TT^*v and T^*Tv
        fade(ctx, p.sn, () => {
          const im = j ? Sf(Tf(V)) : Tf(Sf(V));
          vec(ctx, P.X(0), P.Y(0), P.X(im[0]), P.Y(im[1]), K.hi, { width: 3.6 });
          lab(P, im, j ? 'T^{*}Tv' : 'TT^{*}v', K.hi, -2, 16, 'left', 14);
        });
        dot(ctx, P.X(0), P.Y(0), C.GREY_A, 3);
      });
      // ---- numbers of the current step
      panel(ctx, 24, 322, 604, 150, { color: C.GREY_D });
      const rows = [
        ['u = (1, 0.5),  x = (0.3, 1):  T ≠ T^{*}', 'null T = (span u)^{⊥},  null T^{*} = (span x)^{⊥}', 'if u = 0 or x = 0:  T = 0 and the list u, x is dependent'],
        ['x = 1.2u:  T^{*}v = ⟨v, 1.2u⟩u = 1.2⟨v, u⟩u = Tv', 'v = (0.5, 1.4):  Tv = T^{*}v = (1.44, 0.72)', 'the two pictures coincide, so T = T^{*}'],
        ['Tu = ⟨u, u⟩x = 1.25x = (0.375, 1.25) on span x', 'T^{*}u = ⟨u, x⟩u = 0.8u = (0.8, 0.4) on span u', 'T = T^{*} forces Tu = T^{*}u, so x ∈ span u'],
        ['x = -1.2u:  TT^{*}v = T^{*}Tv = |c|^{2}‖u‖^{2}⟨v, u⟩u', 'v = (0.5, 1.4):  1.44 · 1.25 · 1.2 u = (2.16, 1.08)', 'T commutes with T^{*}: normal'],
        ['normal  ⇒  null T = null T^{*}  (7.21a)', '(span u)^{⊥} = (span x)^{⊥}  ⇒  span u = span x  (6.52)', 'the two red lines merge only when x ∈ span u']
      ];
      rows.forEach((r, i) => fade(ctx, near(p.k, i + 1), () => {
        tx(ctx, r[0], 326, 356, { size: 14.5, color: i === 2 ? K.hi : K.w });
        tx(ctx, r[1], 326, 392, { size: 14.5, color: i === 0 ? K.bad : K.hi });
        tx(ctx, r[2], 326, 430, { size: 14, color: i === 0 ? C.GREY_B : K.s });
      }));
      // ---- the logic of the exercise
      panel(ctx, 640, 50, 296, 422, { title: 'rank one:  Tv = ⟨v, u⟩x', color: K.T });
      const bx = [[652, 80, 120, near(p.k, 1)], [652, 210, 124, Math.max(near(p.k, 2), near(p.k, 3))], [652, 344, 118, Math.max(near(p.k, 4), near(p.k, 5))]];
      bx.forEach(([x0, y0, h, a]) => { panel(ctx, x0, y0, 272, h, { color: C.GREY_D, radius: 8 }); glow(ctx, x0, y0, 272, h, a); });
      tx(ctx, 'u = 0 or x = 0', 788, 102, { size: 14.5, font: 'sans', bold: true, color: K.bad });
      tx(ctx, 'T = 0: self-adjoint and normal', 788, 130, { size: 13.5 });
      tx(ctx, 'and the list u, x is dependent', 788, 156, { size: 13.5 });
      tx(ctx, 'T^{*}v = ⟨v, x⟩u  (Example 7.3)', 788, 186, { size: 14, color: K.adj });
      tx(ctx, '(a)  F = R', 788, 232, { size: 14.5, font: 'sans', bold: true, color: K.T });
      tx(ctx, 'T = T^{*}  ⇔  u, x dependent', 788, 258, { size: 14 });
      tx(ctx, '⇐  x = cu,  conj(c) = c', 788, 286, { size: 13.5, color: K.s });
      tx(ctx, '⇒  ‖u‖^{2}x = ⟨u, x⟩u', 788, 312, { size: 13.5, color: K.s });
      tx(ctx, '(b)  F = R or C', 788, 366, { size: 14.5, font: 'sans', bold: true, color: K.T });
      tx(ctx, 'T normal  ⇔  u, x dependent', 788, 392, { size: 14 });
      tx(ctx, '⇐  TT^{*} = T^{*}T for x = cu', 788, 420, { size: 13.5, color: K.s });
      tx(ctx, '⇒  null T = null T^{*}', 788, 446, { size: 13.5, color: K.s });
    }, { ang: angG, r: rG, k: 1, sv: 0, su: 0, sn: 0, gh: 0 });
    const n = F.note(s, 'Now assume both u ≠ 0 and x ≠ 0; recall from Example 7.3 that T^{∗} v = ⟨v, x⟩ u.');
    s.step('7A.26 First handle u = 0 or x = 0: then T = 0 (both self-adjoint and normal) and the list u, x is linearly dependent.', t => {
      F.say(t, n, 'Now assume both u ≠ 0 and x ≠ 0; recall from Example 7.3 that T^{∗} v = ⟨v, x⟩ u.');
    });
    s.step('7A.26(a) Assume F = R: (⇐) if u, x is linearly dependent with u ≠ 0, then x = c u for some c ∈ R.', t => {
      t.to(L, { ang: angU, r: 1.2 * nU, k: 2 }, { dur: 1.4 });
      t.then(0.1);
      t.to(L, { sv: 1 }, { dur: 0.8 });
      F.say(t, n, 'Then T^{∗} v = ⟨v, c u⟩ u = c ⟨v, u⟩ u = ⟨v, u⟩(c u) = Tv (using conj(c) = c in R), so T = T^{∗}.');
    });
    s.step('7A.26(a) (⇒) Conversely, if T = T<sup>∗</sup>, evaluate at v = u (where ‖u‖<sup>2</sup> &gt; 0):', t => {
      t.to(L, { sv: 0 }, { dur: 0.4 });
      t.to(L, { ang: angG, r: rG, k: 3 }, { dur: 1.2 });
      t.then(0.1);
      t.to(L, { su: 1 }, { dur: 0.8 });
      F.say(t, n, '‖u‖^{2} x = ⟨u, u⟩ x = Tu = T^{∗} u = ⟨u, x⟩ u ⇒ x = (⟨u, x⟩ / ‖u‖^{2}) u, so u, x is linearly dependent.');
    });
    s.step('7A.26(b) Now F = R or C: (⇐) if x = c u (c ∈ F), then Tv = c ⟨v, u⟩ u and T<sup>∗</sup> v = conj(c) ⟨v, u⟩ u.', t => {
      t.to(L, { su: 0 }, { dur: 0.4 });
      t.to(L, { ang: angU + PI, r: 1.2 * nU, k: 4 }, { dur: 1.4 });
      t.then(0.1);
      t.to(L, { sn: 1 }, { dur: 0.8 });
      F.say(t, n, 'Both TT^{∗} v and T^{∗} Tv equal |c|^{2} ‖u‖^{2} ⟨v, u⟩ u, so T is normal.');
    });
    s.step('7A.26(b) (⇒) Suppose T is normal (with u ≠ 0, x ≠ 0): note null T = (span(u))<sup>⊥</sup> and null T<sup>∗</sup> = (span(x))<sup>⊥</sup>.', t => {
      t.to(L, { sn: 0 }, { dur: 0.4 });
      t.to(L, { ang: angG, r: rG, k: 5, gh: 1 }, { dur: 1.2 });
      t.then(0.3);
      t.to(L, { ang: angU, r: 1.2 * nU }, { dur: 1.6 });
      F.say(t, n, 'By 7.21(a), null T = null T^{∗}, so (span(u))^{⊥} = (span(x))^{⊥} → apply ⊥ (6.52): span(u) = span(x).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7A.27-7A.28
  (function () {
    if (!document.getElementById('s-7a27-7a28-ascent-one-and-squarefree-minpoly')) return;
    const s = new Scene('#s-7a27-7a28-ascent-one-and-squarefree-minpoly');
    F.title(s, 'Exercises 7A.27-7A.28: for normal T, null T ⊥ range T, so powers stabilise at once and minpoly(T) is square-free');
    // normal T = 0.75 [[1, 1], [1, 1]]: T(1, 1) = 1.5(1, 1), T(1, -1) = 0. Non-normal contrast N(x, y) = (y, 0).
    const PA = plane({ x: 40, y: 78, w: 268, h: 232, xr: [-1.1, 1.6], yr: [-1.1, 1.6] });
    const PN = plane({ x: 350, y: 80, w: 258, h: 186, xr: [-0.7, 1.6], yr: [-0.55, 1.4] });
    const v = [1.2, -0.4];
    const L = F.layer(s, (ctx, p) => {
      // ---- normal T
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 300, 422, { title: 'normal T = 0.75 [1 1; 1 1]', color: K.T });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        line(ctx, PA, 1, -1, K.bad, { width: 3.2 });
        line(ctx, PA, 1, 1, K.w, { width: 3.2 });
        ra(ctx, ...A(0, 0), ...A(1, -1), ...A(1, 1), K.hi, 12);
        tx(ctx, 'null T', A(-0.95, 0.95)[0] + 10, A(-0.95, 0.95)[1] - 2, { size: 14, color: K.bad, align: 'left' });
        tx(ctx, 'range T', A(1.0, 1.0)[0] + 12, A(1.0, 1.0)[1] + 8, { size: 14, color: K.w, align: 'left' });
        fade(ctx, 0.45 + 0.55 * near(p.k, 1), () => {
          dot(ctx, ...A(0.75, -0.75), K.bad, 5.5);
          tx(ctx, 'null T ⊆ null T^{k}', A(0.75, -0.75)[0] + 10, A(0.75, -0.75)[1] + 2, { size: 13.5, color: K.bad, align: 'left' });
        });
        // intersection {0}
        fade(ctx, p.iz, () => {
          circ(ctx, ...A(0, 0), 11, K.hi, { width: 2.4 });
          tx(ctx, '{0}', A(0, 0)[0] - 16, A(0, 0)[1], { size: 15, color: K.hi, align: 'right', bold: true });
        });
        // range T^k = range T: Tv, T^2 v, T^3 v
        fade(ctx, p.ch, () => {
          seg(ctx, ...A(1.2, -0.4), ...A(0.4, 0.4), K.v, { width: 1.3, dash: [4, 4] });
          vec(ctx, ...A(0, 0), ...A(1.2, -0.4), K.v, { width: 3 });
          tx(ctx, 'v', A(1.2, -0.4)[0] + 8, A(1.2, -0.4)[1] + 4, { size: 15, color: K.v, align: 'left' });
          [[0.6, 'Tv'], [0.9, 'T^{2}v'], [1.35, 'T^{3}v']].forEach(([c, l], i) => {
            dot(ctx, ...A(c, c), K.w, 5.5);
            tx(ctx, l, A(c, c)[0] - 9, A(c, c)[1] - 4, { size: 13.5, color: K.w, align: 'right' });
          });
        });
        // 7A.28: lambda = 1.5 gives S = T - 1.5I with null S = range T
        fade(ctx, Math.max(near(p.k, 4), near(p.k, 5)), () => {
          tx(ctx, 'null S = null S^{2}', A(1.05, 1.32)[0] - 4, A(1.05, 1.32)[1], { size: 13.5, color: K.hi, align: 'right' });
        });
        const rows = [
          ['always null T ⊆ null T^{k}', 'v ∈ null T^{k}  means  T(T^{k-1}v) = 0', ''],
          ['V = null T ⊕ range T  (7.21c)', 'w = T^{k-1}v ∈ null T ∩ range T = {0}', 'so v ∈ null T^{k-1} = null T'],
          ['v = (1.2, -0.4):  Tv = (0.6, 0.6)', 'T^{2}v = (0.9, 0.9),  T^{3}v = (1.35, 1.35)', 'dim range T^{k} = 2 - 1 = dim range T'],
          ['eigenvalues 0 and 1.5', 'λ = 1.5:  S = T - 1.5I = 0.75 [-1 1; 1 -1]', 'S is normal, S^{2} = -1.5 S'],
          ['λ = 1.5:  null S^{2} = null S = span((1, 1))', 'so (x - 1.5)^{2} cannot divide minpoly(T)', 'minpoly(T) = x(x - 1.5):  square-free']
        ];
        rows.forEach((r, i) => fade(ctx, near(p.k, i + 1), () => {
          tx(ctx, r[0], 174, 362, { size: 13.5, color: K.T });
          tx(ctx, r[1], 174, 392, { size: 13.5, color: K.hi });
          tx(ctx, r[2], 174, 422, { size: 13.5, color: K.s });
        }));
      });
      // ---- contrast: non-normal N
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 334, 50, 290, 422, { title: 'not normal:  N(x, y) = (y, 0)', color: K.bad });
        PN.draw(ctx);
        const B = (x, y) => [PN.X(x), PN.Y(y)];
        seg(ctx, PN.x, PN.Y(0), PN.x + PN.w, PN.Y(0), K.bad, { width: 5 });
        seg(ctx, PN.x, PN.Y(0), PN.x + PN.w, PN.Y(0), K.w, { width: 1.6, dash: [7, 5] });
        tx(ctx, 'null N = range N', PN.x + PN.w - 2, PN.Y(0) + 16, { size: 13.5, color: K.bad, align: 'right' });
        vec(ctx, ...B(0, 0), ...B(0, 1), K.v, { width: 3.2 });
        tx(ctx, 'e_{2}', B(0, 1)[0] - 9, B(0, 1)[1] + 4, { size: 15, color: K.v, align: 'right' });
        vec(ctx, ...B(0, 0), ...B(1, 0), K.w, { width: 3.6 });
        tx(ctx, 'e_{1} = Ne_{2}', B(1, 0)[0] + 4, B(1, 0)[1] - 16, { size: 14, color: K.w, align: 'left' });
        bow(ctx, ...B(0.06, 1.02), ...B(1, 0.08), K.T, { bend: -34 });
        tx(ctx, 'N', B(0.75, 0.82)[0], B(0.75, 0.82)[1], { size: 15, color: K.T });
        tx(ctx, 'Ne_{2} = e_{1},   Ne_{1} = 0', 479, 300, { size: 14 });
        fade(ctx, 0.4 + 0.6 * p.eB, () => {
          tx(ctx, 'null N ∩ range N = span(e_{1})', 479, 332, { size: 14, color: K.bad });
          tx(ctx, 'e_{2} ∈ null N^{2},  e_{2} ∉ null N', 479, 360, { size: 14, color: K.bad });
        });
        tx(ctx, 'range N^{2} = {0} ≠ range N', 479, 396, { size: 14, color: p.k > 2.5 && p.k < 3.5 ? K.hi : C.GREY_B });
        tx(ctx, 'minpoly(N) = z^{2}: repeated root', 479, 430, { size: 14, color: p.k > 3.5 ? K.hi : C.GREY_B });
        tx(ctx, 'NN^{*} ≠ N^{*}N', 479, 456, { size: 13.5, color: C.GREY_B });
      });
      // ---- 7A.28
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 634, 50, 302, 422, { title: '7A.28  minpoly(T) is square-free', color: K.p });
        const NL = x => 672 + (x + 0.4) / 2.3 * 226;
        tx(ctx, 'T:  minpoly = z(z - 1.5)', 785, 94, { size: 14, color: K.p });
        seg(ctx, NL(-0.4), 122, NL(1.9), 122, C.GREY_C, { width: 1.4 });
        [[0, '0'], [1.5, '1.5']].forEach(([x, l]) => { dot(ctx, NL(x), 122, K.e, 6.5); tx(ctx, l, NL(x), 140, { size: 13.5, color: K.e }); });
        tx(ctx, 'simple roots', NL(0.75), 140, { size: 13, color: K.s });
        tx(ctx, 'N:  minpoly = z^{2}', 785, 170, { size: 14, color: K.bad });
        seg(ctx, NL(-0.4), 196, NL(1.9), 196, C.GREY_C, { width: 1.4 });
        dot(ctx, NL(0), 196, K.bad, 6.5); circ(ctx, NL(0), 196, 11, K.bad, { width: 1.6 });
        tx(ctx, 'double root 0', NL(0) + 18, 196, { size: 13, color: K.bad, align: 'left' });
        // step 4
        fade(ctx, 0.3 + 0.7 * p.s4, () => {
          panel(ctx, 648, 222, 274, 76, { color: K.p, radius: 8 });
          tx(ctx, 'suppose minpoly(T) = (x - λ)^{2} q(x)', 785, 246, { size: 13.5, color: K.p });
          tx(ctx, 'S = T - λI is normal  (7.21d)', 785, 274, { size: 13.5, color: K.T });
        });
        // step 5: v -> q(T)v -> 0
        fade(ctx, 0.3 + 0.7 * p.s5, () => {
          tx(ctx, 'v', 664, 328, { size: 15, color: K.v });
          vec(ctx, 676, 328, 716, 328, K.p, { width: 2, head: 8 });
          tx(ctx, 'q(T)', 696, 314, { size: 13, color: K.p });
          tx(ctx, 'q(T)v', 744, 328, { size: 15, color: K.v });
          vec(ctx, 772, 328, 852, 328, K.T, { width: 2, head: 8 });
          tx(ctx, 'S^{2}', 812, 314, { size: 13, color: K.T });
          tx(ctx, '0', 866, 328, { size: 15, color: K.bad });
          tx(ctx, 'q(T)v ∈ null S^{2} = null S  (7A.27)', 785, 358, { size: 13.5, color: K.hi });
          tx(ctx, 'so S q(T)v = 0 for every v', 785, 384, { size: 13.5 });
          const bw = 22;
          tx(ctx, 'deg', 668, 414, { size: 13, color: C.GREY_B });
          for (let i = 0; i < 5; i++) {
            ctx.save(); ctx.globalAlpha *= 0.8; ctx.fillStyle = K.p; ctx.fillRect(690 + i * (bw + 3), 406, bw, 14); ctx.restore();
          }
          tx(ctx, '(x - λ)^{2}q:  m', 822, 413, { size: 13.5, color: K.p, align: 'left' });
          for (let i = 0; i < 4; i++) {
            ctx.save(); ctx.globalAlpha *= 0.8; ctx.fillStyle = K.p; ctx.fillRect(690 + i * (bw + 3), 428, bw, 14); ctx.restore();
          }
          tx(ctx, '(x - λ)q:  m - 1', 822, 435, { size: 13.5, color: K.p, align: 'left' });
          tx(ctx, 'smaller degree also kills T: contradiction', 785, 460, { size: 13.5, color: K.bad });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, k: 1, iz: 0, ch: 0, s4: 0, s5: 0 });
    const n = F.note(s, 'Clearly null T ⊆ null T^{k}; conversely, suppose v ∈ null T^{k}, so T^{k} v = 0.');
    s.step('7A.27 Induct on k ≥ 1 for null T<sup>k</sup> = null T (k = 1 is trivial); assume null T<sup>k−1</sup> = null T for some k ≥ 2.', t => {
      F.say(t, n, 'Clearly null T ⊆ null T^{k}; conversely, suppose v ∈ null T^{k}, so T^{k} v = 0.');
    });
    s.step('7A.27 Then w = T<sup>k−1</sup> v = T(T<sup>k−2</sup> v) lies in both null T and range T', t => {
      t.to(L, { k: 2, iz: 1, eB: 1 }, { dur: 1 });
      F.say(t, n, 'Because T is normal, Theorem 7.21(c) gives V = null T ⊕ range T, so w = 0 and v ∈ null T^{k−1} = null T.');
    });
    s.step('7A.27 For range T<sup>k</sup> = range T: clearly range T<sup>k</sup> = {T(T<sup>k−1</sup>v)} ⊆ range T', t => {
      t.to(L, { k: 3, eB: 0 }, { dur: 0.8 });
      t.to(L, { ch: 1 }, { dur: 1.2 });
      F.say(t, n, 'By Rank-Nullity (3.21), dim range T^{k} = dim V − dim null T^{k} = dim V − dim null T = dim range T, so the ranges are equal.');
    });
    s.step('7A.28 Suppose for contradiction minpoly(T) = (x − λ)<sup>2</sup> q(x) for some λ ∈ F and polynomial q ∈ P(F).', t => {
      t.to(L, { k: 4, eA: 0.5, eC: 1, ch: 0, iz: 0 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { s4: 1 }, { dur: 0.8 });
      F.say(t, n, 'Let S = T − λ I; by Theorem 7.21(d), S is also a normal operator.');
    });
    s.step('7A.28 For every v ∈ V, S<sup>2</sup>(q(T)v) = ((T − λ I)<sup>2</sup> q(T))v = 0, so q(T)v in null S<sup>2</sup> = null S (by 7A.27).', t => {
      t.to(L, { k: 5, s5: 1 }, { dur: 1.2 });
      F.say(t, n, 'Hence ((T − λ I) q(T))v = S(q(T)v) = 0 for all v → (x − λ)q(x) kills T with smaller degree, a contradiction.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7A.29-7A.30
  (function () {
    if (!document.getElementById('s-7a29-7a30-single-onb-trap-and-null-orth')) return;
    const s = new Scene('#s-7a29-7a30-single-onb-trap-and-null-orth');
    F.title(s, 'Exercises 7A.29-7A.30: equal norms on one basis do not make T normal, and null T ⊥ (1, 1, 1)');
    const PA = plane({ x: 34, y: 76, w: 262, h: 236, xr: [-1.8, 2.4], yr: [-1.75, 1.75] });
    const PG = plane({ x: 66, y: 340, w: 334, h: 96, equal: false, grid: false, xr: [0, PI], yr: [0, 1.75] });
    const Tm = ([a, b]) => [a + b, -a], Ts = ([a, b]) => [a - b, a];
    const nT = th => Math.hypot(...Tm([Math.cos(th), Math.sin(th)])), nS = th => Math.hypot(...Ts([Math.cos(th), Math.sin(th)]));
    // 7A.30: normal T = (2/3) J on F^3, z = (2, -1, -1) in null T
    const r2 = Math.SQRT2, r3 = Math.sqrt(3), r6 = Math.sqrt(6);
    const ox = 706, oy = 300, k3 = 50;
    const P3 = (x, y, z) => {
      const pa = (x - y) / r2, pb = (x + y - 2 * z) / r6, pn = (x + y + z) / r3;
      return [ox + k3 * (pa + 0.4 * pb), oy + k3 * (0.5 * pb - pn)];
    };
    const Q = (pa, pb) => [ox + k3 * (pa + 0.4 * pb), oy + k3 * (0.5 * pb)];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7A.29
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 452, 422, { title: '7A.29  M(T) = [1 1; -1 0] on the standard basis', color: K.T });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        circ(ctx, ...A(0, 0), PA.k, K.s, { dash: [5, 4], width: 1.3 });
        // images of the unit circle: same semi-axes s_1, s_2, different directions
        const ell = (f, col) => {
          ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.3; ctx.globalAlpha *= 0.6; ctx.beginPath();
          for (let i = 0; i <= 120; i++) { const th = 2 * PI * i / 120, q = f([Math.cos(th), Math.sin(th)]); i ? ctx.lineTo(...A(...q)) : ctx.moveTo(...A(...q)); }
          ctx.stroke(); ctx.restore();
        };
        ell(Tm, K.w); ell(Ts, K.adj);
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 4.5, head: 12 });
        vec(ctx, ...A(0, 0), ...A(1, -1), K.w, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(1, 1), K.adj, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(-1, 0), K.adj, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 5.5, head: 13 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.w, { width: 2.2, head: 9 });
        tx(ctx, 'e_{1} = Te_{2}', A(1, 0)[0] + 6, A(1, 0)[1] + 14, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, 'e_{2}', A(0, 1)[0] - 8, A(0, 1)[1] + 2, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'Te_{1}', A(1, -1)[0] + 6, A(1, -1)[1] + 8, { size: 14.5, color: K.w, align: 'left' });
        tx(ctx, 'T^{*}e_{1}', A(1, 1)[0] + 2, A(1, 1)[1] - 13, { size: 14.5, color: K.adj, align: 'left' });
        tx(ctx, 'T^{*}e_{2}', A(-1, 0)[0], A(-1, 0)[1] - 14, { size: 14.5, color: K.adj });
        fade(ctx, p.sv, () => {
          vec(ctx, ...A(0, 0), ...A(1, 1), K.v, { width: 1.8, dash: [5, 4], head: 8 });
          vec(ctx, ...A(0, 0), ...A(2, -1), K.w, { width: 3.6 });
          vec(ctx, ...A(0, 0), ...A(0, 1), K.adj, { width: 2.2, head: 9 });
          tx(ctx, 'v = (1, 1)', A(1, 1)[0] - 18, A(1, 1)[1] - 28, { size: 13.5, color: K.v });
          tx(ctx, 'Tv = (2, -1)', A(2, -1)[0] - 4, A(2, -1)[1] + 16, { size: 13.5, color: K.w });
          tx(ctx, 'T^{*}v = e_{2}', A(0, 1)[0] + 8, A(0, 1)[1] - 12, { size: 13.5, color: K.adj, align: 'left' });
        });
        tx(ctx, 'M(T)', 386, 88, { size: 14, color: K.T });
        matrix(ctx, 352, 98, [['1', '1'], ['-1', '0']], { cw: 34, ch: 24, size: 15, color: () => K.T });
        tx(ctx, 'M(T^{*}) = M(T)^{t}', 386, 168, { size: 14, color: K.adj });
        matrix(ctx, 352, 178, [['1', '-1'], ['1', '0']], { cw: 34, ch: 24, size: 15, color: () => K.adj });
        tx(ctx, 'e_{1}:  √2 = √2', 386, 248, { size: 14, color: K.s });
        tx(ctx, 'e_{2}:  1 = 1', 386, 272, { size: 14, color: K.s });
        fade(ctx, 0.25 + 0.75 * p.sv, () => {
          tx(ctx, 'v:  √5 ≠ 1', 386, 296, { size: 14.5, color: K.bad, bold: true });
        });
        // the norms around the unit circle
        fade(ctx, 0.5 + 0.5 * p.sv, () => {
          seg(ctx, PG.x, PG.Y(0), PG.x + PG.w, PG.Y(0), C.GREY_C, { width: 1.3 });
          [[0, '0'], [PI / 4, 'π/4'], [PI / 2, 'π/2'], [3 * PI / 4, '3π/4'], [PI, 'π']].forEach(([x, l]) => {
            seg(ctx, PG.X(x), PG.Y(0) - 3, PG.X(x), PG.Y(0) + 3, C.GREY_C, { width: 1.2 });
            tx(ctx, l, PG.X(x), PG.Y(0) + 14, { size: 13, color: C.GREY_B });
          });
          tx(ctx, 'θ', PG.x + PG.w + 12, PG.Y(0), { size: 14, color: C.GREY_B });
          curve(ctx, PG, nT, 0, PI, K.w, { width: 2.4 });
          curve(ctx, PG, nS, 0, PI, K.adj, { width: 2.4 });
          [0, PI / 2, PI].forEach(x => dot(ctx, PG.X(x), PG.Y(nT(x)), K.hi, 5));
          seg(ctx, PG.X(PI / 4), PG.Y(nS(PI / 4)), PG.X(PI / 4), PG.Y(nT(PI / 4)), K.bad, { width: 2, dash: [3, 3] });
          tx(ctx, '‖Tv‖', PG.X(3 * PI / 4), PG.Y(0.3), { size: 13.5, color: K.w });
          tx(ctx, '‖T^{*}v‖', PG.X(PI / 4) - 26, PG.Y(0.3), { size: 13.5, color: K.adj });
          [[1.618, 's_{1} = 1.62'], [0.618, 's_{2} = 0.62']].forEach(([y, l]) => {
            seg(ctx, PG.x, PG.Y(y), PG.x + PG.w, PG.Y(y), K.e, { width: 1, dash: [2, 4] });
            tx(ctx, l, PG.x + PG.w + 6, PG.Y(y), { size: 13, color: K.e, align: 'left' });
          });
          tx(ctx, 'v = (cos θ, sin θ)', PG.X(PI / 2), PG.y - 6, { size: 13, color: C.GREY_B });
        });
      });
      // ---- 7A.30
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 488, 50, 448, 422, { title: '7A.30  T normal on F^{3},  T(1, 1, 1) = 2(1, 1, 1)', color: K.T });
        const cs = [Q(-2.5, -1.7), Q(2.5, -1.7), Q(2.5, 1.7), Q(-2.5, 1.7)];
        poly(ctx, cs, K.bad, { fa: 0.12, width: 1.4 });
        tx(ctx, 'null T:  z_{1} + z_{2} + z_{3} = 0', Q(-2.5, 1.7)[0] + 4, Q(-2.5, 1.7)[1] + 18, { size: 13.5, color: K.bad, align: 'left' });
        // (1,1,1) and its image
        vec(ctx, ox, oy, ...P3(2, 2, 2), K.w, { width: 2.6, dash: [6, 4] });
        vec(ctx, ox, oy, ...P3(1, 1, 1), K.v, { width: 4, head: 12 });
        tx(ctx, '(1, 1, 1)', P3(1, 1, 1)[0] + 10, P3(1, 1, 1)[1] + 6, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'T(1, 1, 1) = (2, 2, 2)', P3(2, 2, 2)[0] + 10, P3(2, 2, 2)[1] + 4, { size: 14.5, color: K.w, align: 'left' });
        tx(ctx, 'λ = 2', P3(1.5, 1.5, 1.5)[0] - 10, P3(1.5, 1.5, 1.5)[1], { size: 14, color: K.e, align: 'right' });
        // z = 0
        fade(ctx, p.z0, () => {
          circ(ctx, ox, oy, 9, K.hi, { width: 2.2 });
          tx(ctx, 'z = 0:  0 + 0 + 0 = 0', ox - 14, oy + 22, { size: 13.5, color: K.hi, align: 'right' });
        });
        dot(ctx, ox, oy, C.GREY_A, 3.5);
        // z = (2, -1, -1)
        fade(ctx, p.zo, () => {
          const Zt = P3(2, -1, -1);
          vec(ctx, ox, oy, ...Zt, K.bad, { width: 3.6 });
          tx(ctx, 'z = (2, -1, -1)', Zt[0] - 4, Zt[1] + 18, { size: 14.5, color: K.bad });
          tx(ctx, 'Tz = 0,  λ = 0', Zt[0] - 4, Zt[1] + 38, { size: 13.5, color: K.e });
          ra(ctx, ox, oy, ...Zt, ...P3(1, 1, 1), K.hi, 12);
          tx(ctx, '0 ≠ 2  ⇒  z ⊥ (1, 1, 1)  (7.22)', 712, 92, { size: 14, color: K.hi });
        });
        // inner product as slots
        fade(ctx, 0.3 + 0.7 * p.ip, () => {
          tx(ctx, 'z', 592, 404, { size: 15, color: K.bad, align: 'right' });
          slots(ctx, 604, 391, ['2', '-1', '-1'], { cw: 46, ch: 26, color: K.bad, size: 15 });
          tx(ctx, '(1, 1, 1)', 592, 436, { size: 14.5, color: K.v, align: 'right' });
          slots(ctx, 604, 423, ['1', '1', '1'], { cw: 46, ch: 26, color: K.v, size: 15 });
          tx(ctx, '⟨z, (1, 1, 1)⟩ =', 772, 404, { size: 14, color: K.s, align: 'left' });
          tx(ctx, '2 - 1 - 1 = 0', 772, 430, { size: 15, color: K.hi, bold: true, align: 'left' });
          tx(ctx, '= z_{1} + z_{2} + z_{3}', 772, 456, { size: 14, color: K.s, align: 'left' });
        });
      });
    }, { eA: 1, eB: 0, sv: 0, z0: 0, zo: 0, ip: 0 });
    const n = F.note(s, 'By Theorem 7.9, M(T^{∗}) = [[1, −1], [1, 0]], so Te_{1} = (1, −1), T^{∗} e_{1} = (1, 1), Te_{2} = (1, 0), T^{∗} e_{2} = (−1, 0).');
    s.step('7A.29 Claim is false: define T ∈ L(F<sup>2</sup>) in the standard ONB e<sub>1</sub> = (1,0), e<sub>2</sub> = (0,1) by M(T) = [[1, 1], [−1, 0]].', t => {
      F.say(t, n, 'By Theorem 7.9, M(T^{∗}) = [[1, −1], [1, 0]], so Te_{1} = (1, −1), T^{∗} e_{1} = (1, 1), Te_{2} = (1, 0), T^{∗} e_{2} = (−1, 0).');
    });
    s.step('7A.29 Check norms on the basis e<sub>1</sub>, e<sub>2</sub>: ‖Te<sub>1</sub>‖ = √(2) = ‖T<sup>∗</sup> e<sub>1</sub>‖ and ‖Te<sub>2</sub>‖ = 1 = ‖T<sup>∗</sup> e<sub>2</sub>‖.', t => {
      t.to(L, { sv: 1 }, { dur: 1.2 });
      F.say(t, n, 'Yet on v = e_{1} + e_{2} = (1, 1), Tv = (2, −1) (norm √(5)) while T^{∗} v = (0, 1) (norm 1), so T is not normal.');
    });
    s.step('7A.30 Given normal T ∈ L(F<sup>3</sup>) with T(1, 1, 1) = (2, 2, 2) = 2(1, 1, 1) and z = (z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>) in null T, show z<sub>1</sub> + z<sub>2</sub> + z<sub>3</sub> = 0.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.to(L, { z0: 1 }, { dur: 0.8 });
      F.say(t, n, 'If z = (0, 0, 0), then z_{1} + z_{2} + z_{3} = 0 holds trivially.');
    });
    s.step('7A.30 If z ≠ 0, then z is an eigenvector of T for eigenvalue 0, while (1, 1, 1) ≠ 0 is an eigenvector for eigenvalue 2.', t => {
      t.to(L, { z0: 0, zo: 1 }, { dur: 1.2 });
      F.say(t, n, 'Since 0 ≠ 2 and T is normal, Theorem 7.22 proves z and (1, 1, 1) are orthogonal.');
    });
    s.step('7A.30 Evaluate the standard inner product ⟨(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>), (1, 1, 1)⟩ = 0:', t => {
      t.to(L, { ip: 1 }, { dur: 1 });
      F.say(t, n, '0 = z_{1} * conj(1) + z_{2} * conj(1) + z_{3} * conj(1) = z_{1} + z_{2} + z_{3}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7A.31-7A.32
  (function () {
    if (!document.getElementById('s-7a31-7a32-trig-derivatives-and-dual-map-bridge')) return;
    const s = new Scene('#s-7a31-7a32-trig-derivatives-and-dual-map-bridge');
    F.title(s, "Exercises 7A.31-7A.32: D^{*} = -D on trigonometric polynomials, D^{2} is self-adjoint, and T′ matches T^{*}");
    const PF = plane({ x: 44, y: 90, w: 412, h: 150, equal: false, grid: false, xr: [-3.6, 3.6], yr: [-1.3, 1.3] });
    const PP = plane({ x: 44, y: 298, w: 412, h: 112, equal: false, grid: false, xr: [-3.6, 3.6], yr: [-1.1, 1.1] });
    const PB = plane({ x: 500, y: 82, w: 170, h: 170, xr: [-1.45, 1.45], yr: [-1.45, 1.45], grid: false });
    const xt = [[-PI, '-π'], [PI, 'π']];
    const axes = (ctx, P) => {
      seg(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), C.GREY_C, { width: 1.3 });
      seg(ctx, P.X(0), P.y, P.X(0), P.y + P.h, C.GREY_C, { width: 1.3 });
    };
    const L = F.layer(s, (ctx, p) => {
      // ---- 7A.31(a): graphs and integration by parts
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 452, 422, { title: '7A.31(a)  ⟨Df, g⟩ = -⟨f, Dg⟩ on [-π, π]', color: K.T });
        axes(ctx, PF);
        xt.forEach(([x, l]) => {
          seg(ctx, PF.X(x), PF.y, PF.X(x), PF.y + PF.h, C.GREY_D, { width: 1.2, dash: [4, 4] });
          tx(ctx, l, PF.X(x) + (x < 0 ? -10 : 10), PF.Y(0) + 14, { size: 13.5, color: C.GREY_B });
        });
        curve(ctx, PF, Math.sin, -PI, PI, K.v);
        curve(ctx, PF, Math.cos, -PI, PI, K.w);
        tx(ctx, 'f = sin x', PF.X(-1.57), PF.Y(-1) + 14, { size: 14.5, color: K.v });
        tx(ctx, 'Df = cos x = g', PF.X(0) + 8, PF.Y(1) - 12, { size: 14.5, color: K.w, align: 'left' });
        [-PI, PI].forEach(x => { dot(ctx, PF.X(x), PF.Y(Math.sin(x)), K.v, 4.5); dot(ctx, PF.X(x), PF.Y(Math.cos(x)), K.w, 4.5); });
        tx(ctx, 'D cos kx = -k sin kx,  D sin kx = k cos kx:  D maps V to V', 240, 260, { size: 13.5 });
        tx(ctx, '2π-periodic:  [fg]_{-π}^{π} = f(π)g(π) - f(-π)g(-π) = 0', 240, 284, { size: 13.5, color: K.s });
        // products f'g = cos^2 x and f g' = -sin^2 x
        fade(ctx, 0.3 + 0.7 * p.sh, () => {
          seg(ctx, PP.x, PP.Y(0), PP.x + PP.w, PP.Y(0), C.GREY_C, { width: 1.3 });
          xt.forEach(([x, l]) => seg(ctx, PP.X(x), PP.Y(0) - 4, PP.X(x), PP.Y(0) + 4, C.GREY_C, { width: 1.3 }));
          const c2 = x => Math.cos(x) ** 2, s2 = x => -(Math.sin(x) ** 2);
          fade(ctx, p.sh, () => { area(ctx, PP, c2, -PI, PI, K.s, 0.3); area(ctx, PP, s2, -PI, PI, K.bad, 0.3); });
          curve(ctx, PP, c2, -PI, PI, K.s, { width: 2.2 });
          curve(ctx, PP, s2, -PI, PI, K.bad, { width: 2.2 });
          tx(ctx, '(Df)g = cos^{2}x,  ∫ = π', 134, 426, { size: 13.5, color: K.s });
          tx(ctx, 'f(Dg) = -sin^{2}x,  ∫ = -π', 350, 426, { size: 13.5, color: K.bad });
        });
        fade(ctx, 0.3 + 0.7 * p.sh, () => {
          tx(ctx, '⟨Df, g⟩ = π = -⟨f, Dg⟩,  so D^{*} = -D', 240, 452, { size: 15, color: K.hi, bold: true });
        });
      });
      // ---- 7A.31: D on the (cos x, sin x) plane
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 484, 50, 452, 214, { title: 'D on span(cos x, sin x)', color: K.T });
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        axes(ctx, PB);
        circ(ctx, ...B(0, 0), PB.k, K.s, { dash: [5, 4], width: 1.3 });
        tx(ctx, 'cos x', PB.x + PB.w + 4, PB.Y(0) + 13, { size: 13, color: C.GREY_B, align: 'right' });
        tx(ctx, 'sin x', PB.X(0) + 6, PB.y + 4, { size: 13, color: C.GREY_B, align: 'left' });
        // rotation arc of D (clockwise quarter turn)
        ctx.save(); ctx.strokeStyle = K.T; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(...B(0, 0), PB.k * 0.5, -PI / 2 + 0.15, -0.15); ctx.stroke(); ctx.restore();
        tx(ctx, 'D', PB.X(0.5), PB.Y(0.5), { size: 15, color: K.T });
        vec(ctx, ...B(0, 0), ...B(0, 1), K.v, { width: 3.2 });
        tx(ctx, 'f', B(0, 1)[0] - 8, B(0, 1)[1] + 6, { size: 15, color: K.v, align: 'right' });
        vec(ctx, ...B(0, 0), ...B(1, 0), K.w, { width: 3.2 });
        tx(ctx, 'Df', B(1, 0)[0] - 6, B(1, 0)[1] - 13, { size: 14.5, color: K.w });
        fade(ctx, p.ds, () => {
          vec(ctx, ...B(0, 0), ...B(-1, 0), K.adj, { width: 3.2 });
          tx(ctx, 'D^{*}f', B(-1, 0)[0] - 4, B(-1, 0)[1] - 13, { size: 14.5, color: K.adj, align: 'right' });
        });
        fade(ctx, p.d2, () => {
          vec(ctx, ...B(0, 0), ...B(0, -1), K.T, { width: 3.2 });
          tx(ctx, 'D^{2}f = -f', B(0, -1)[0] + 10, B(0, -1)[1] + 10, { size: 14.5, color: K.T, align: 'left' });
        });
        tx(ctx, 'M(D) =', 762, 104, { size: 14, color: K.T, align: 'right' });
        matrix(ctx, 770, 82, [['0', '1'], ['-1', '0']], { cw: 32, ch: 22, size: 14.5, color: () => K.T });
        fade(ctx, 0.3 + 0.7 * p.ds, () => {
          tx(ctx, 'M(D^{*}) =', 762, 160, { size: 14, color: K.adj, align: 'right' });
          matrix(ctx, 770, 138, [['0', '-1'], ['1', '0']], { cw: 32, ch: 22, size: 14.5, color: () => K.adj });
          tx(ctx, '= -M(D)', 844, 160, { size: 14, color: K.adj, align: 'left' });
        });
        fade(ctx, 0.3 + 0.7 * p.d2, () => {
          tx(ctx, 'M(D^{2}) =', 762, 216, { size: 14, color: K.T, align: 'right' });
          matrix(ctx, 770, 194, [['-1', '0'], ['0', '-1']], { cw: 32, ch: 22, size: 14.5, color: () => K.T });
          tx(ctx, 'symmetric', 844, 216, { size: 14, color: K.hi, align: 'left' });
        });
        tx(ctx, 'orthonormal basis cos x/√π, sin x/√π', 810, 250, { size: 13, color: C.GREY_B });
      });
      // ---- 7A.32: the dual map and the adjoint
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 484, 272, 452, 200, { title: '7A.32  T′(φ_{w}) = φ_{T*w}', color: K.adj });
        const N = { a: [562, 316], b: [858, 316], c: [562, 380], d: [858, 380] };
        tx(ctx, 'w ∈ W', ...N.a, { size: 15, color: K.w });
        tx(ctx, 'T^{*}w ∈ V', ...N.b, { size: 15, color: K.v });
        tx(ctx, 'φ_{w} ∈ W′', ...N.c, { size: 15, color: K.adj });
        tx(ctx, 'T′(φ_{w}) ∈ V′', ...N.d, { size: 15, color: K.adj });
        vec(ctx, N.a[0] + 40, N.a[1], N.b[0] - 52, N.b[1], K.adj, { width: 2.2 });
        tx(ctx, 'T^{*}', (N.a[0] + N.b[0]) / 2, N.a[1] + 15, { size: 14, color: K.adj });
        vec(ctx, N.a[0], N.a[1] + 12, N.c[0], N.c[1] - 13, K.adj, { width: 2, u: p.c4, head: 8 });
        vec(ctx, N.c[0] + 44, N.c[1], N.d[0] - 64, N.d[1], K.adj, { width: 2.2, u: p.c4 });
        fade(ctx, p.c4, () => {
          tx(ctx, 'φ_{w}(u) = ⟨u, w⟩', N.a[0] + 12, (N.a[1] + N.c[1]) / 2, { size: 13.5, color: K.adj, align: 'left' });
          tx(ctx, 'T′(φ) = φ ∘ T', (N.c[0] + N.d[0]) / 2, N.c[1] + 16, { size: 14, color: K.adj });
        });
        vec(ctx, N.b[0], N.b[1] + 12, N.d[0], N.d[1] - 13, K.hi, { width: 2, u: p.c5, head: 8 });
        fade(ctx, p.c5, () => {
          tx(ctx, 'φ_{T*w}', N.b[0] + 10, (N.b[1] + N.d[1]) / 2, { size: 14, color: K.hi, align: 'left' });
          tx(ctx, 'T(a, b) = (a + 2b, b),  T^{*}(c, d) = (c, 2c + d)', 710, 422, { size: 13.5, color: K.T });
          tx(ctx, 'w = (1, 1), v = (2, 1):  ⟨Tv, w⟩ = 5 = ⟨v, T^{*}w⟩', 710, 448, { size: 13.5, color: K.hi });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, sh: 0, ds: 0, d2: 0, c4: 0, c5: 0 });
    const n = F.note(s, 'Also every f, g ∈ V is smooth and 2π-periodic, so f(π)g(π) − f(−π)g(−π) = 0.');
    s.step("7A.31 First check D and T map V = span(1, cos kx, sin kx : 1≤k≤n) into V: (cos kx)′ = −k sin kx and (sin kx)′ = k cos kx.", t => {
      F.say(t, n, 'Also every f, g ∈ V is smooth and 2π-periodic, so f(π)g(π) − f(−π)g(−π) = 0.');
    });
    s.step("7A.31(a) Integrate by parts on [−π, π]: ⟨Df, g⟩ = ∫<sub>−π</sub><sup>π</sup> f′(x)g(x) dx = [f(x)g(x)]<sub>−π</sub><sup>π</sup> − ∫<sub>−π</sub><sup>π</sup> f(x)g′(x) dx = -⟨f, Dg⟩.", t => {
      t.to(L, { sh: 1 }, { dur: 1.2 });
      t.then(0.1);
      t.to(L, { eB: 1, ds: 1 }, { dur: 0.9 });
      F.say(t, n, 'Hence D^{∗} = −D → DD^{∗} = −D^{2} = D^{∗} D (normal), while D(sin x) = cos x ≠ −cos x = D^{∗}(sin x), so D ≠ D^{∗}.');
    });
    s.step("7A.31(b) Notice T(f) = f″ is simply T = D<sup>2</sup> in L(V):", t => {
      t.to(L, { eA: 0, d2: 1 }, { dur: 1.1 });
      F.say(t, n, 'By Theorem 7.5(d) and Part (a), T^{∗} = (D^{2})^{∗} = (D^{∗})^{2} = (−D)^{2} = D^{2} = T, so T is self-adjoint.');
    });
    s.step("7A.32 Recall from 6.58 that for w ∈ W, φ<sub>w</sub> ∈ W′ is defined by φ<sub>w</sub>(u) = ⟨u, w⟩ for all u ∈ W.", t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.7 });
      t.to(L, { c4: 1 }, { dur: 1.1 });
      F.say(t, n, "Recall from Definition 3.118 that the dual map T′ : W′ → V′ satisfies T′(φ) = φ ∘ T for every φ ∈ W′.");
    });
    s.step("7A.32 Evaluate T′(φ<sub>w</sub>) at an arbitrary v ∈ V:", t => {
      t.to(L, { c5: 1 }, { dur: 1.1 });
      F.say(t, n, "(T′(φ_{w}))(v) = φ_{w}(Tv) = ⟨Tv, w⟩ = ⟨v, T^{∗} w⟩ = φ_{T* w}(v) ⇒ T′(φ_{w}) = φ_{T* w}.");
    });
    s.done();
  })();
})();
