/* Axler, Linear Algebra Done Right 4e, ch07x12 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, matrix, fade, clamp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, polynomial orange, functional/adjoint maroon, residual red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, d: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI, R2 = Math.SQRT2, H = Math.SQRT1_2;
  const f3 = x => (Math.abs(x) < 0.0005 ? 0 : x).toFixed(3);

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
  // Right-angle mark at corner (x, y) between the directions toward (ax, ay) and (bx, by).
  function ra(ctx, x, y, ax, ay, bx, by, color, s = 10) {
    const l1 = Math.hypot(ax - x, ay - y) || 1, l2 = Math.hypot(bx - x, by - y) || 1;
    const ux = (ax - x) / l1 * s, uy = (ay - y) / l1 * s, vx = (bx - x) / l2 * s, vy = (by - y) / l2 * s;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    ctx.moveTo(x + ux, y + uy); ctx.lineTo(x + ux + vx, y + uy + vy); ctx.lineTo(x + vx, y + vy); ctx.stroke();
    ctx.restore();
  }
  // An outlined box (for highlighting); o.fill tints it.
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save();
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fillRect(x, y, w, h); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []);
    ctx.strokeRect(x, y, w, h); ctx.restore();
  }
  // A horizontal bar of length v at scale k, starting at x.
  function bar(ctx, x, y, v, k, color, h = 10) {
    if (v <= 0) return;
    ctx.save(); ctx.globalAlpha *= 0.85; ctx.fillStyle = color; ctx.fillRect(x, y - h / 2, v * k, h); ctx.restore();
  }
  // The square ball {(a, b) : max(|a - cx|, |b - cy|) < r} of the diagonal slice, drawn in plane P.
  function sq(ctx, P, cx, cy, r, color, o = {}) {
    clipP(ctx, P, () => box(ctx, P.X(cx - r), P.Y(cy + r), 2 * r * P.k, 2 * r * P.k, color,
      { fill: color, fa: o.fa ?? 0.12, dash: o.dash || [6, 4], width: o.width ?? 1.8 }));
  }

  // ---------------------------------------------------------------- Scene 1: 7F.1-7F.2
  (function () {
    if (!document.getElementById('s-7f1-7f2-reverse-triangle-and-normal-norm')) return;
    const s = new Scene('#s-7f1-7f2-reverse-triangle-and-normal-norm');
    F.title(s, 'Exercises 7F.1-7F.2: the reverse triangle inequality, and ‖T‖ = max |λ| for normal T');
    // Left: S = diag(2, 1), T = [[1, 1], [-1, 1]], S - T = [[1, -1], [1, 0]]; norms 2, √2, (1 + √5)/2.
    const P = plane({ x: 36, y: 80, w: 232, h: 232, xr: [-2.3, 2.3], yr: [-2.3, 2.3] });
    // Right: self-adjoint T = [[1, 2], [2, 1]] with eigenvalues 3 on (1, 1)/√2 and -1 on (1, -1)/√2.
    const Q = plane({ x: 488, y: 80, w: 236, h: 236, xr: [-3.4, 3.4], yr: [-3.4, 3.4] });
    const MS = [[2, 0], [0, 1]], MT = [[1, 1], [-1, 1]], MD = [[1, -1], [1, 0]];
    const nS = 2, nT = R2, nD = (1 + Math.sqrt(5)) / 2, dmax = [1.3764, 0.8507];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7F.1
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 444, 422, { title: '7F.1  three images of the unit disk B in R^{2}', color: K.T });
        P.draw(ctx);
        const A = (x, y) => [P.X(x), P.Y(y)];
        circ(ctx, ...A(0, 0), P.k, K.s, { dash: [5, 4], width: 1.3 });
        ell(ctx, P, MS, K.T, { fill: K.T, fa: 0.08 });
        ell(ctx, P, MT, K.w, { width: 2 });
        ell(ctx, P, MD, K.d, { fill: K.d, fa: 0.1 });
        seg(ctx, ...A(0, 0), ...A(2, 0), K.T, { width: 2.6 });
        seg(ctx, ...A(0, 0), ...A(-1, 1), K.w, { width: 2.6 });
        seg(ctx, ...A(0, 0), ...A(...dmax), K.d, { width: 2.6 });
        dot(ctx, ...A(2, 0), K.T, 4); dot(ctx, ...A(-1, 1), K.w, 4); dot(ctx, ...A(...dmax), K.d, 4);
        tx(ctx, '2', A(2, 0)[0] - 6, A(2, 0)[1] + 13, { size: 14, color: K.T });
        tx(ctx, '1.414', A(-1, 1)[0] - 6, A(-1, 1)[1] - 12, { size: 14, color: K.w, align: 'right' });
        tx(ctx, '1.618', A(...dmax)[0] + 4, A(...dmax)[1] - 14, { size: 14, color: K.d, align: 'left' });
        fade(ctx, p.sw, () => {
          vec(ctx, ...A(...dmax), ...A(-dmax[0], -dmax[1]), K.d, { width: 1.6, head: 8, dash: [5, 4] });
          dot(ctx, ...A(-dmax[0], -dmax[1]), K.d, 4);
          tx(ctx, '(T - S)(B) = (S - T)(B)', 44, 300, { size: 13.5, color: K.d, align: 'left' });
        });
        // the three operators and their norms
        const rows = [['S =', MS, K.T, '‖S‖ = 2'], ['T =', MT, K.w, '‖T‖ = √2 ≈ 1.414'], ['S - T =', MD, K.d, '‖S - T‖ ≈ 1.618']];
        rows.forEach(([lab, M, col, nm], i) => {
          const y0 = 86 + i * 74;
          tx(ctx, lab, 338, y0 + 21, { size: 15, color: col, align: 'right' });
          matrix(ctx, 346, y0, M.map(r => r.map(String)), { cw: 30, ch: 20, size: 14, color: () => col });
          tx(ctx, nm, 376, y0 + 56, { size: 14, color: K.s });
        });
        tx(ctx, '‖A‖ = largest radius of the image A(B)', 244, 324, { size: 13.5, color: C.GREY_B });
        const bx = 46, kb = 92;
        // group 1: ‖S‖ <= ‖S - T‖ + ‖T‖
        tx(ctx, '‖S‖ = 2  ≤  ‖S - T‖ + ‖T‖ = 1.618 + 1.414 = 3.032', bx, 344, { size: 13.5, color: C.GREY_A, align: 'left' });
        bar(ctx, bx, 359, nS, kb, K.T);
        bar(ctx, bx, 371, nD, kb, K.d); bar(ctx, bx + nD * kb, 371, nT, kb, K.w);
        // group 2: ‖T‖ <= ‖T - S‖ + ‖S‖
        fade(ctx, 0.12 + 0.88 * p.sw, () => {
          tx(ctx, '‖T‖ = 1.414  ≤  ‖T - S‖ + ‖S‖ = 1.618 + 2 = 3.618', bx, 390, { size: 13.5, color: C.GREY_A, align: 'left' });
          bar(ctx, bx, 405, nT, kb, K.w);
          bar(ctx, bx, 417, nD, kb, K.d); bar(ctx, bx + nD * kb, 417, nS, kb, K.T);
        });
        // group 3: | ‖S‖ - ‖T‖ | <= ‖S - T‖
        fade(ctx, 0.12 + 0.88 * p.g3, () => {
          tx(ctx, '|‖S‖ - ‖T‖| = 0.586  ≤  1.618 = ‖S - T‖', bx, 436, { size: 14, color: K.hi, align: 'left', bold: true });
          bar(ctx, bx, 451, nS - nT, kb, K.s);
          bar(ctx, bx, 463, nD, kb, K.d);
        });
      });
      // ---- 7F.2
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 476, 50, 462, 422, { title: '7F.2  self-adjoint T: the ellipse T(B)', color: K.e });
        Q.draw(ctx);
        const A = (x, y) => [Q.X(x), Q.Y(y)];
        line(ctx, Q, 1, 1, K.U, { width: 2.2 });
        line(ctx, Q, 1, -1, K.U, { width: 2.2 });
        tx(ctx, 'E(3, T)', ...A(-2.4, -3.1), { size: 14, color: K.U, align: 'left' });
        tx(ctx, 'E(-1, T)', ...A(3.3, -2.75), { size: 14, color: K.U, align: 'right' });
        circ(ctx, ...A(0, 0), Q.k, K.s, { dash: [5, 4], width: 1.3 });
        ell(ctx, Q, [[1, 2], [2, 1]], K.w, { fill: K.w, fa: 0.1 });
        vec(ctx, ...A(0, 0), ...A(3 * H, 3 * H), K.T, { width: 2.2, head: 9 });
        vec(ctx, ...A(0, 0), ...A(-H, H), K.T, { width: 2.2, head: 9 });
        vec(ctx, ...A(0, 0), ...A(H, H), K.v, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(H, -H), K.v, { width: 3.2 });
        ra(ctx, ...A(0, 0), ...A(1, 1), ...A(1, -1), K.hi, 9);
        tx(ctx, 'e_{1}', A(H, H)[0] + 10, A(H, H)[1] + 8, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', A(H, -H)[0] - 6, A(H, -H)[1] + 12, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'Te_{1} = 3e_{1}', A(3 * H, 3 * H)[0] + 8, A(3 * H, 3 * H)[1] - 10, { size: 14, color: K.T, align: 'left' });
        tx(ctx, 'Te_{2} = -e_{2}', A(-H, H)[0] - 6, A(-H, H)[1] - 12, { size: 14, color: K.T, align: 'right' });
        fade(ctx, 0.3 + 0.7 * p.b, () => {
          dot(ctx, ...A(3 * H, 3 * H), K.s, 5);
          dot(ctx, ...A(-3 * H, -3 * H), K.s, 5);
        });
        // matrix and spectra
        tx(ctx, 'T =', 802, 104, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 810, 84, [['1', '2'], ['2', '1']], { cw: 32, ch: 22, size: 14.5, color: () => K.T });
        tx(ctx, '= T^{*}', 882, 104, { size: 15, color: K.T, align: 'left' });
        tx(ctx, 'eigenvalues λ:  3,  -1', 834, 156, { size: 14.5, color: K.e });
        tx(ctx, 'singular values:  3,  1', 834, 184, { size: 14.5, color: K.s });
        fade(ctx, 0.3 + 0.7 * p.b, () => {
          tx(ctx, '‖T‖ = s_{1} = 3', 834, 226, { size: 17, color: K.s, bold: true });
        });
        fade(ctx, 0.3 + 0.7 * p.c, () => {
          tx(ctx, '= max{|3|, |-1|}', 834, 254, { size: 15, color: K.hi });
        });
        fade(ctx, 0.3 + 0.7 * p.b, () => {
          tx(ctx, 'ONB e_{1}, e_{2} of eigenvectors (spectral theorem)', 707, 340, { size: 13.5, color: K.v });
          tx(ctx, 'T(B) has semi-axes |λ_{1}| = 3 and |λ_{2}| = 1', 707, 362, { size: 13.5, color: K.w });
          tx(ctx, 'largest semi-axis: ‖T‖ = s_{1} = 3  (7.88(a))', 707, 384, { size: 13.5, color: K.s });
        });
        fade(ctx, p.c, () => {
          tx(ctx, 'singular values are the |λ| (7E.7): s_{1} = max |λ|', 707, 412, { size: 13.5, color: K.hi });
          tx(ctx, 'normal on C^{2}: [[1, -1], [1, 1]], λ = 1 ± i, ‖·‖ = √2', 707, 436, { size: 13.5, color: K.e });
          tx(ctx, 'not normal: [[1, 2], [0, 1]], λ = 1, but ‖·‖ = 1 + √2', 707, 458, { size: 13.5, color: K.bad });
        });
      });
    }, { a: 1, sw: 0, g3: 0, b: 0, c: 0 });
    const n = F.note(s, '‖S‖ = ‖(S − T) + T‖ ≤ ‖S − T‖ + ‖T‖, so ‖S‖ − ‖T‖ ≤ ‖S − T‖.');
    s.step('7F.1 By Theorem 7.87(d) (triangle inequality for the operator norm on L(V, W)) applied to S = (S − T) + T:', t => {
      F.say(t, n, '‖S‖ = ‖(S − T) + T‖ ≤ ‖S − T‖ + ‖T‖, so ‖S‖ − ‖T‖ ≤ ‖S − T‖.');
    });
    s.step('7F.1 Interchanging S and T and using homogeneity ‖T − S‖ = |−1| ‖S − T‖ = ‖S − T‖ gives ‖T‖ − ‖S‖ ≤ ‖T − S‖ = ‖S − T‖.', t => {
      t.to(L, { sw: 1 }, { dur: 1 });
      F.say(t, n, '');
    });
    s.step('7F.1 Combining −(‖S − T‖) ≤ ‖S‖ − ‖T‖ ≤ ‖S − T‖ gives:', t => {
      t.to(L, { g3: 1 }, { dur: 0.9 });
      F.say(t, n, '| ‖S‖ − ‖T‖ | ≤ ‖S − T‖.');
    });
    s.step('7F.2 Assume T ∈ L(V) is self-adjoint (over R or C) or F = C and T is normal', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.9 });
      F.say(t, n, 'By Theorem 7.88(a), ‖T‖ equals the largest singular value s_{1} of T.');
    });
    s.step('7F.2 By Exercise 7E.7, the singular values of T are the moduli |λ| of the eigenvalues of T, so s<sub>1</sub> is the largest |λ|.', t => {
      t.to(L, { c: 1 }, { dur: 0.9 });
      F.say(t, n, 'Therefore ‖T‖ = s_{1} = max{|λ| : λ is an eigenvalue of T}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7F.3-7F.4
  (function () {
    if (!document.getElementById('s-7f3-7f4-maximum-stretch-eigenvectors')) return;
    const s = new Scene('#s-7f3-7f4-maximum-stretch-eigenvectors');
    F.title(s, 'Exercises 7F.3-7F.4: the vectors of maximum stretch form the eigenspace E(‖T‖^{2}, T^{*}T)');
    // T = [[3, 2], [0, 1]], T^*T = [[9, 6], [6, 5]] with eigenvalues 7 ± 2√10 = 13.325, 0.675.
    const TM = [[3, 2], [0, 1]];
    const l1 = 7 + 2 * Math.sqrt(10), l2 = 7 - 2 * Math.sqrt(10), s1 = Math.sqrt(l1), s2 = Math.sqrt(l2);
    const a1 = Math.atan2(l1 - 9, 6);                         // angle of e_1, about 35.78 degrees
    const e1 = [Math.cos(a1), Math.sin(a1)], e2 = [-Math.sin(a1), Math.cos(a1)];
    const Tm = ([x, y]) => [TM[0][0] * x + TM[0][1] * y, TM[1][0] * x + TM[1][1] * y];
    const f1 = Tm(e1).map(c => c / s1), f2 = Tm(e2).map(c => c / s2);
    const P1 = plane({ x: 34, y: 78, w: 248, h: 248, xr: [-1.45, 1.45], yr: [-1.45, 1.45] });
    const P2 = plane({ x: 314, y: 78, w: 612, h: 222, xr: [-4.2, 4.2], yr: [-1.5, 1.5] });
    const L = F.layer(s, (ctx, p) => {
      const th = p.th * PI / 180, v = [Math.cos(th), Math.sin(th)], u = [-v[1], v[0]];
      const c1 = v[0] * e1[0] + v[1] * e1[1], c2 = v[0] * e2[0] + v[1] * e2[1];
      const Tv = Tm(v), Tu = Tm(u), nTv2 = Tv[0] * Tv[0] + Tv[1] * Tv[1], def = l1 - nTv2;
      const atE1 = clamp(1 - Math.abs(p.th - a1 * 180 / PI) / 3);
      // ---- domain
      panel(ctx, 22, 50, 272, 422, { title: 'V = R^{2}: ONB of T^{*}T', color: K.v });
      P1.draw(ctx);
      const A = (x, y) => [P1.X(x), P1.Y(y)];
      line(ctx, P1, ...e1, K.U, { width: 2.4 });
      tx(ctx, 'E(13.325, T^{*}T)', ...A(-1.4, -1.3), { size: 13.5, color: K.U, align: 'left' });
      circ(ctx, ...A(0, 0), P1.k, K.s, { dash: [5, 4], width: 1.3 });
      vec(ctx, ...A(0, 0), ...A(...e1), C.BLUE_D, { width: 2, head: 9 });
      vec(ctx, ...A(0, 0), ...A(...e2), C.BLUE_D, { width: 2, head: 9 });
      ra(ctx, ...A(0, 0), ...A(...e1), ...A(...e2), C.GREY_B, 9);
      fade(ctx, 1 - atE1, () => tx(ctx, 'e_{1}', A(...e1)[0] + 6, A(...e1)[1] + 14, { size: 15, color: C.BLUE_D, align: 'left' }));
      fade(ctx, 1 - p.u * atE1, () => tx(ctx, 'e_{2}', A(...e2)[0] - 8, A(...e2)[1] - 2, { size: 15, color: C.BLUE_D, align: 'right' }));
      // v = <v, e_1> e_1 + <v, e_2> e_2
      fade(ctx, 0.75 * (1 - atE1), () => {
        seg(ctx, ...A(0, 0), ...A(c1 * e1[0], c1 * e1[1]), K.s, { width: 4 });
        vec(ctx, ...A(c1 * e1[0], c1 * e1[1]), ...A(...v), K.bad, { width: 2.2, head: 8 });
        tx(ctx, '⟨v, e_{2}⟩e_{2}', A(c1 * e1[0], c1 * e1[1])[0] + 10, A(c1 * e1[0], c1 * e1[1])[1] + 12, { size: 13.5, color: K.bad, align: 'left' });
      });
      vec(ctx, ...A(0, 0), ...A(...v), K.v, { width: 3.4 });
      tx(ctx, atE1 > 0.5 ? 'v = e_{1}' : 'v', A(...v)[0] + (v[0] >= 0 ? 4 : -10), A(...v)[1] + (v[0] >= 0 ? 14 : -10), { size: 16, color: K.v, align: v[0] >= 0 ? 'left' : 'right', bold: true });
      fade(ctx, p.u, () => {
        vec(ctx, ...A(0, 0), ...A(...u), C.MAROON_A, { width: 3, dash: [6, 4] });
        ra(ctx, ...A(0, 0), ...A(...v), ...A(...u), K.hi, 12);
        tx(ctx, atE1 > 0.5 ? 'u = e_{2}' : 'u', A(...u)[0] - 10, A(...u)[1] - 8, { size: 15, color: C.MAROON_A, align: 'right' });
      });
      tx(ctx, 'T =', 66, 362, { size: 15, color: K.T, align: 'right' });
      matrix(ctx, 72, 342, [['3', '2'], ['0', '1']], { cw: 26, ch: 20, size: 14, color: () => K.T });
      tx(ctx, 'T^{*}T =', 196, 362, { size: 15, color: K.phi, align: 'right' });
      matrix(ctx, 202, 342, [['9', '6'], ['6', '5']], { cw: 26, ch: 20, size: 14, color: () => K.phi });
      tx(ctx, 'e_{1} = (0.811, 0.585)', 158, 402, { size: 14, color: C.BLUE_D });
      tx(ctx, 'e_{2} = (-0.585, 0.811)', 158, 424, { size: 14, color: C.BLUE_D });
      tx(ctx, `⟨v, e_{1}⟩ = ${f3(c1)},  ⟨v, e_{2}⟩ = ${f3(c2)}`, 158, 452, { size: 13.5, color: K.v });
      // ---- codomain
      panel(ctx, 302, 50, 636, 422, { title: 'W = R^{2}: T(B), semi-axes s_{1} = 3.650, s_{2} = 0.822', color: K.w });
      vec(ctx, 254, 58, 352, 58, K.T, { width: 2.2, head: 9 });
      tx(ctx, 'T', 303, 46, { size: 15, color: K.T, bold: true });
      P2.draw(ctx);
      const B = (x, y) => [P2.X(x), P2.Y(y)];
      clipP(ctx, P2, () => circ(ctx, ...B(0, 0), s1 * P2.k, K.s, { dash: [5, 4], width: 1.4 }));
      tx(ctx, 'radius ‖T‖ = s_{1}', P2.x + 6, P2.y + 12, { size: 13.5, color: K.s, align: 'left' });
      ell(ctx, P2, TM, K.w, { fill: K.w, fa: 0.1 });
      seg(ctx, ...B(0, 0), ...B(s1 * f1[0], s1 * f1[1]), K.s, { width: 2, dash: [3, 3] });
      seg(ctx, ...B(0, 0), ...B(-s2 * f2[0], -s2 * f2[1]), K.s, { width: 2, dash: [3, 3] });
      tx(ctx, 's_{2}f_{2}', B(-s2 * f2[0], -s2 * f2[1])[0] + 8, B(-s2 * f2[0], -s2 * f2[1])[1] + 8, { size: 14, color: K.s, align: 'left' });
      fade(ctx, 1 - atE1, () => tx(ctx, 's_{1}f_{1}', B(s1 * f1[0], s1 * f1[1])[0] + 8, B(s1 * f1[0], s1 * f1[1])[1] + 14, { size: 14, color: K.s, align: 'left' }));
      vec(ctx, ...B(0, 0), ...B(...Tv), K.w, { width: 3.2 });
      tx(ctx, atE1 > 0.5 ? 'Tv = s_{1}f_{1}' : 'Tv', B(...Tv)[0] + (atE1 > 0.5 ? -6 : 8), B(...Tv)[1] - 14, { size: 16, color: K.w, align: atE1 > 0.5 ? 'right' : 'left', bold: true });
      fade(ctx, p.w, () => {
        vec(ctx, ...B(0, 0), ...B(...Tu), C.MAROON_A, { width: 2.8, dash: [6, 4] });
        tx(ctx, 'Tu', B(...Tu)[0] + 10, B(...Tu)[1] - 4, { size: 15, color: C.MAROON_A, align: 'left' });
        fade(ctx, atE1, () => ra(ctx, ...B(0, 0), ...B(...Tv), ...B(...Tu), K.hi, 12));
      });
      // the deficit as a sum of nonnegative terms
      tx(ctx, 's_{1}^{2}‖v‖^{2} - ‖Tv‖^{2} = (s_{1}^{2} - s_{1}^{2})|⟨v, e_{1}⟩|^{2} + (s_{1}^{2} - s_{2}^{2})|⟨v, e_{2}⟩|^{2}', 620, 316, { size: 14, color: C.GREY_A });
      tx(ctx, `= 0 + 12.649 × ${f3(c2 * c2)} = ${f3(def)}`, 620, 338, { size: 14, color: K.bad });
      const bx = 334, kb = 40;
      bar(ctx, bx, 362, nTv2, kb, K.w, 14);
      bar(ctx, bx + nTv2 * kb, 362, def, kb, K.bad, 14);
      box(ctx, bx, 355, l1 * kb, 14, K.s, { width: 1.4 });
      tx(ctx, `‖Tv‖^{2} = ${f3(nTv2)}`, bx, 384, { size: 13.5, color: K.w, align: 'left' });
      tx(ctx, `s_{1}^{2}‖v‖^{2} = 13.325`, bx + l1 * kb, 384, { size: 13.5, color: K.s, align: 'right' });
      fade(ctx, 0.15 + 0.85 * p.b, () => {
        tx(ctx, 'each coefficient s_{1}^{2} - s_{k}^{2} ≥ 0, so the sum is 0 only if every term is 0', 620, 410, { size: 13.5, color: K.hi });
      });
      fade(ctx, 0.15 + 0.85 * p.c, () => {
        tx(ctx, '‖Tv‖ = ‖T‖ ‖v‖  ⇔  ⟨v, e_{2}⟩ = 0  ⇔  v ∈ span(e_{1})  ⇔  T^{*}Tv = 13.325 v', 620, 434, { size: 13.5, color: K.U });
      });
      fade(ctx, 0.15 + 0.85 * p.u, () => {
        tx(ctx, `⟨u, v⟩ = 0,  ⟨Tu, Tv⟩ = ⟨u, T^{*}Tv⟩ = 13.325⟨u, v⟩ = ${f3(Tu[0] * Tv[0] + Tu[1] * Tv[1])}`, 620, 458, { size: 13.5, color: p.w > 0.5 ? K.hi : C.GREY_A });
      });
    }, { th: 100, b: 0, c: 0, u: 0, w: 0 });
    const n = F.note(s, 'For v = Σ_{k=1}^{n} ⟨v,e_{k}⟩e_{k}: ‖T‖^{2} ‖v‖^{2} − ‖Tv‖^{2} = Σ_{k=1}^{n} (s_{1}^{2} − s_{k}^{2})|⟨v,e_{k}⟩|^{2}.');
    s.step('7F.3 Choose ONB e<sub>1</sub>, …, e<sub>n</sub> of V with T<sup>∗</sup> T e<sub>k</sub> = s<sub>k</sub><sup>2</sup> e<sub>k</sub> where ‖T‖ = s<sub>1</sub> ≥ s<sub>2</sub> ≥ ⋯ ≥ s<sub>n</sub> ≥ 0.', t => {
      F.say(t, n, 'For v = Σ_{k=1}^{n} ⟨v,e_{k}⟩e_{k}: ‖T‖^{2} ‖v‖^{2} − ‖Tv‖^{2} = Σ_{k=1}^{n} (s_{1}^{2} − s_{k}^{2})|⟨v,e_{k}⟩|^{2}.');
    });
    s.step('7F.3 Every summand (s<sub>1</sub><sup>2</sup> − s<sub>k</sub><sup>2</sup>)|⟨v, e<sub>k</sub>⟩|<sup>2</sup> is ≥ 0 because s<sub>1</sub> ≥ s<sub>k</sub> ≥ 0', t => {
      t.to(L, { b: 1 }, { dur: 0.8 });
      F.say(t, n, 'Hence ‖Tv‖ = ‖T‖ ‖v‖ ⇔ ‖Tv‖^{2} = s_{1}^{2} ‖v‖^{2} ⇔ (s_{1}^{2} − s_{k}^{2})|⟨v, e_{k}⟩|^{2} = 0 for every k.');
    });
    s.step('7F.3 That condition says ⟨v, e<sub>k</sub>⟩ = 0 whenever s<sub>k</sub><sup>2</sup> ≠ s<sub>1</sub><sup>2</sup>, which holds iff T<sup>∗</sup> T v = s<sub>1</sub><sup>2</sup> v.', t => {
      t.to(L, { th: a1 * 180 / PI }, { dur: 2.2 });
      t.to(L, { c: 1 }, { dur: 0.8, delay: 1.4 });
      F.say(t, n, 'Therefore ‖Tv‖ = ‖T‖ ‖v‖ ⇔ (T^{∗} T)v = ‖T‖^{2} v.');
    });
    s.step('7F.4 Suppose ‖Tv‖ = ‖T‖ ‖v‖ and u ∈ V satisfies ⟨u, v⟩ = 0', t => {
      t.to(L, { u: 1 }, { dur: 0.9 });
      F.say(t, n, 'By Exercise 7F.3, (T^{∗} T)v = ‖T‖^{2} v.');
    });
    s.step('7F.4 Move T across the inner product via the adjoint T<sup>∗</sup>:', t => {
      t.to(L, { w: 1 }, { dur: 0.9 });
      F.say(t, n, '⟨Tu, Tv⟩ = ⟨u, (T^{∗} T)v⟩ = ⟨u, ‖T‖^{2} v⟩ = ‖T‖^{2} ⟨u, v⟩ = ‖T‖^{2} (0) = 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7F.5-7F.7
  (function () {
    if (!document.getElementById('s-7f5-7f7-submultiplicativity-and-operator-metric')) return;
    const s = new Scene('#s-7f5-7f7-submultiplicativity-and-operator-metric');
    F.title(s, 'Exercises 7F.5-7F.7: ‖ST‖ ≤ ‖S‖ ‖T‖, an example with ‖ST‖ ≠ ‖TS‖, and the metric d(S, T)');
    // 7F.5: T = [[1, 1], [0, 1]] (norm (1 + √5)/2), S = diag(1.5, 0.5), ST = [[1.5, 1.5], [0, 0.5]] (norm 2.151).
    const PV = plane({ x: 40, y: 88, w: 160, h: 160, xr: [-1.35, 1.35], yr: [-1.35, 1.35] });
    const PU = plane({ x: 262, y: 84, w: 168, h: 168, xr: [-2, 2], yr: [-2, 2] });
    const PW = plane({ x: 484, y: 82, w: 172, h: 172, xr: [-2.7, 2.7], yr: [-2.7, 2.7] });
    const nT = (1 + Math.sqrt(5)) / 2, nS = 1.5;
    const v = [0.6872, 0.7265], Tv = [v[0] + v[1], v[1]], STv = [1.5 * Tv[0], 0.5 * Tv[1]];
    const mini = (x, y) => plane({ x, y, w: 72, h: 72, xr: [-1.35, 1.35], yr: [-1.35, 1.35], grid: false });
    const r1 = [mini(100, 306), mini(222, 306), mini(344, 306)], r2 = [mini(100, 390), mini(222, 390), mini(344, 390)];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7F.5
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 916, 214, { title: '7F.5  S = diag(1.5, 0.5),  T = [[1, 1], [0, 1]]:  V → U → W', color: K.v });
        [[PV, 'V'], [PU, 'U'], [PW, 'W']].forEach(([P, nm]) => { P.draw(ctx); tx(ctx, nm, P.x + 4, P.y + 10, { size: 15, color: C.GREY_B, align: 'left', bold: true }); });
        vec(ctx, 206, 168, 256, 168, K.T, { width: 2.4, head: 9 });
        tx(ctx, 'T', 231, 156, { size: 15, color: K.T, bold: true });
        vec(ctx, 436, 168, 480, 168, K.T, { width: 2.4, head: 9 });
        tx(ctx, 'S', 458, 156, { size: 15, color: K.T, bold: true });
        // V: the unit disk and v
        circ(ctx, PV.X(0), PV.Y(0), PV.k, K.v, { fill: K.v, fa: 0.1, width: 1.6 });
        vec(ctx, PV.X(0), PV.Y(0), PV.X(v[0]), PV.Y(v[1]), K.v, { width: 3 });
        tx(ctx, 'v', PV.X(v[0]) + 6, PV.Y(v[1]) - 8, { size: 15, color: K.v, align: 'left' });
        // U: T(B) inside the circle of radius ‖T‖
        circ(ctx, PU.X(0), PU.Y(0), nT * PU.k, K.s, { dash: [5, 4], width: 1.4 });
        ell(ctx, PU, [[1, 1], [0, 1]], K.w, { fill: K.w, fa: 0.12 });
        vec(ctx, PU.X(0), PU.Y(0), PU.X(Tv[0]), PU.Y(Tv[1]), K.w, { width: 2.8 });
        tx(ctx, 'Tv', PU.X(Tv[0]) + 4, PU.Y(Tv[1]) - 10, { size: 14, color: K.w, align: 'left' });
        // W: ST(B) inside S(‖T‖B), inside the circle of radius ‖S‖ ‖T‖
        circ(ctx, PW.X(0), PW.Y(0), nS * nT * PW.k, K.s, { dash: [5, 4], width: 1.4 + 1.2 * p.m });
        ell(ctx, PW, [[nS * nT, 0], [0, 0.5 * nT]], K.T, { dash: [6, 4], width: 1.8 });
        ell(ctx, PW, [[1.5, 1.5], [0, 0.5]], K.w, { fill: K.w, fa: 0.12 });
        vec(ctx, PW.X(0), PW.Y(0), PW.X(STv[0]), PW.Y(STv[1]), K.w, { width: 2.8 });
        tx(ctx, 'STv', PW.X(STv[0]) - 4, PW.Y(STv[1]) - 12, { size: 14, color: K.w, align: 'right' });
        tx(ctx, 'S(‖T‖B)', PW.X(0), PW.Y(-0.5 * nT) + 13, { size: 13, color: K.T });
        // the chain of estimates
        const x0 = 676;
        tx(ctx, 'v = (0.687, 0.727),  ‖v‖ = 1', x0, 92, { size: 13.5, color: K.v, align: 'left' });
        tx(ctx, 'Tv = (1.414, 0.727),  ‖Tv‖ = 1.589', x0, 114, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, '‖(ST)v‖ = ‖S(Tv)‖ = 2.151', x0, 140, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, '≤ ‖S‖ ‖Tv‖ = 1.5 × 1.589 = 2.384', x0, 162, { size: 13.5, color: K.T, align: 'left' });
        tx(ctx, '≤ ‖S‖ ‖T‖ ‖v‖ = 1.5 × 1.618 = 2.427', x0, 184, { size: 13.5, color: K.s, align: 'left' });
        fade(ctx, 0.15 + 0.85 * p.m, () => {
          box(ctx, x0 - 6, 204, 246, 28, K.hi, { width: 1.8, fill: K.hi, fa: 0.08 });
          tx(ctx, '‖ST‖ = 2.151 ≤ 2.427 = ‖S‖ ‖T‖', x0 + 117, 218, { size: 14, color: K.hi, bold: true });
          tx(ctx, 'v is a maximizer: ‖(ST)v‖ = ‖ST‖', x0 + 117, 246, { size: 13, color: C.GREY_B });
        });
      });
      // ---- 7F.6
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 22, 272, 560, 200, { title: '7F.6  S(z_{1}, z_{2}) = (z_{1}, 0),  T(z_{1}, z_{2}) = (z_{2}, 0)', color: K.bad });
        const rowDraw = (R, y, names, last, hl) => {
          fade(ctx, 0.5 + 0.5 * hl, () => {
            tx(ctx, names[0] + names[1], 58, y, { size: 17, color: K.T, bold: true });
            R.forEach(P => { P.draw(ctx); });
            vec(ctx, 178, y, 218, y, K.T, { width: 2.2, head: 8 });
            tx(ctx, names[1], 198, y - 12, { size: 14, color: K.T, bold: true });
            vec(ctx, 300, y, 340, y, K.T, { width: 2.2, head: 8 });
            tx(ctx, names[0], 320, y - 12, { size: 14, color: K.T, bold: true });
            const [P0, P1, P2] = R;
            circ(ctx, P0.X(0), P0.Y(0), P0.k, K.v, { fill: K.v, fa: 0.1, width: 1.4 });
            const w0 = names[1] === 'T' ? [0, 1] : [1, 0];
            vec(ctx, P0.X(0), P0.Y(0), P0.X(w0[0]), P0.Y(w0[1]), K.hi, { width: 2.2, head: 8 });
            fade(ctx, 0.55, () => seg(ctx, P1.X(-1), P1.Y(0), P1.X(1), P1.Y(0), K.w, { width: 7 }));
            vec(ctx, P1.X(0), P1.Y(0), P1.X(1), P1.Y(0), K.hi, { width: 2.2, head: 8 });
            if (last) {
              fade(ctx, 0.55, () => seg(ctx, P2.X(-1), P2.Y(0), P2.X(1), P2.Y(0), K.w, { width: 7 }));
              vec(ctx, P2.X(0), P2.Y(0), P2.X(1), P2.Y(0), K.hi, { width: 2.2, head: 8 });
            } else {
              dot(ctx, P2.X(0), P2.Y(0), K.bad, 5);
            }
          });
        };
        rowDraw(r1, 342, ['S', 'T'], true, p.st);
        rowDraw(r2, 426, ['T', 'S'], false, p.ts);
        fade(ctx, 0.35 + 0.65 * p.st, () => {
          tx(ctx, 'ST = T', 500, 316, { size: 15, color: K.w, bold: true });
          matrix(ctx, 468, 326, [['0', '1'], ['0', '0']], { cw: 32, ch: 18, size: 13.5, color: () => K.w });
          tx(ctx, '‖ST‖ = 1', 500, 374, { size: 15, color: K.s, bold: true });
        });
        fade(ctx, 0.35 + 0.65 * p.ts, () => {
          tx(ctx, 'TS = 0', 500, 410, { size: 15, color: K.bad, bold: true });
          tx(ctx, '‖TS‖ = 0 ≠ 1', 500, 442, { size: 15, color: K.bad, bold: true });
        });
        fade(ctx, p.st, () => box(ctx, 32, 300, 540, 84, K.hi, { width: 1.6 }));
        fade(ctx, p.ts, () => box(ctx, 32, 384, 540, 84, K.hi, { width: 1.6 }));
      });
      // ---- 7F.7
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 590, 272, 348, 200, { title: '7F.7  d(S, T) = ‖S - T‖ is a metric', color: K.s });
        const Uo = [820, 440], Sp = [910, 440], Tp = [820, 350];
        ctx.save(); ctx.beginPath(); ctx.moveTo(...Uo); ctx.lineTo(...Sp); ctx.lineTo(...Tp); ctx.closePath();
        ctx.globalAlpha *= 0.1; ctx.fillStyle = K.s; ctx.fill(); ctx.restore();
        seg(ctx, ...Uo, ...Sp, K.s, { width: 2.2 });
        seg(ctx, ...Uo, ...Tp, K.s, { width: 2.2 });
        seg(ctx, ...Sp, ...Tp, K.hi, { width: 2.6 });
        ra(ctx, ...Uo, ...Sp, ...Tp, C.GREY_B, 9);
        [[Uo, K.T], [Sp, K.T], [Tp, K.T]].forEach(([q, c]) => dot(ctx, ...q, c, 5));
        tx(ctx, 'U = 0', 820, 458, { size: 14, color: K.T });
        tx(ctx, 'S', 918, 440, { size: 15, color: K.T, align: 'left', bold: true });
        tx(ctx, 'T', 820, 336, { size: 15, color: K.T, bold: true });
        tx(ctx, '1', 865, 452, { size: 14, color: K.s });
        tx(ctx, '1', 810, 395, { size: 14, color: K.s, align: 'right' });
        tx(ctx, '√2', 872, 386, { size: 14, color: K.hi, align: 'left' });
        const x0 = 604;
        tx(ctx, 'S, T of 7F.6 and U = 0:', x0, 312, { size: 13, color: C.GREY_B, align: 'left' });
        tx(ctx, 'd(S, T) = ‖S - T‖ = √2', x0, 334, { size: 13.5, color: K.hi, align: 'left' });
        tx(ctx, '(a) d ≥ 0;  (b) d = 0 ⇔ S = T', x0, 358, { size: 13.5, color: C.GREY_A, align: 'left' });
        tx(ctx, '(c) d(T, S) = ‖-(S - T)‖', x0, 380, { size: 13.5, color: C.GREY_A, align: 'left' });
        tx(ctx, '= d(S, T)', x0 + 22, 400, { size: 13.5, color: C.GREY_A, align: 'left' });
        tx(ctx, '(d) d(S, U) ≤ d(S, T) + d(T, U):', x0, 424, { size: 13.5, color: C.GREY_A, align: 'left' });
        tx(ctx, '1 ≤ √2 + 1', x0 + 22, 446, { size: 13.5, color: K.s, align: 'left' });
      });
    }, { a: 1, m: 0, b: 0, st: 0, ts: 0, c: 0 });
    const n = F.note(s, '‖(ST)v‖ = ‖S(Tv)‖ ≤ ‖S‖ ‖Tv‖ ≤ ‖S‖ (‖T‖ ‖v‖) = (‖S‖ ‖T‖) ‖v‖.');
    s.step('7F.5 Let T ∈ L(V, U) and S ∈ L(U, W); apply 7.86 twice to any v ∈ V:', t => {
      F.say(t, n, '‖(ST)v‖ = ‖S(Tv)‖ ≤ ‖S‖ ‖Tv‖ ≤ ‖S‖ (‖T‖ ‖v‖) = (‖S‖ ‖T‖) ‖v‖.');
    });
    s.step('7F.5 If ‖v‖ ≤ 1, then ‖(ST)v‖ ≤ ‖S‖ ‖T‖, so taking the max over ‖v‖ ≤ 1 (the definition of ‖ST‖) gives ‖ST‖ ≤ ‖S‖ ‖T‖.', t => {
      t.to(L, { m: 1 }, { dur: 0.9 });
      F.say(t, n, '');
    });
    s.step('7F.6 On V = F<sup>2</sup> (std ONB), define S(z<sub>1</sub>, z<sub>2</sub>) = (z<sub>1</sub>, 0) and T(z<sub>1</sub>, z<sub>2</sub>) = (z<sub>2</sub>, 0):', t => {
      t.to(L, { a: 0, b: 1, st: 1 }, { dur: 0.9 });
      F.say(t, n, '(ST)(z_{1}, z_{2}) = S(z_{2}, 0) = (z_{2}, 0) = T(z_{1}, z_{2}), so ST = T, which has ‖ST‖ = ‖T‖ = 1 (singular values 1, 0).');
    });
    s.step('7F.6 Reverse the product: (TS)(z<sub>1</sub>, z<sub>2</sub>) = T(z<sub>1</sub>, 0) = (0, 0), so TS = 0:', t => {
      t.to(L, { st: 0.4, ts: 1 }, { dur: 0.9 });
      F.say(t, n, 'Thus ‖TS‖ = 0 ≠ 1 = ‖ST‖, disproving ‖ST‖ = ‖TS‖.');
    });
    s.step('7F.7 Define d(S, T) = ‖S − T‖ on L(V, W): Theorem 7.87(a)-(d) verifies all four metric axioms.', t => {
      t.to(L, { b: 0, st: 0, ts: 0, c: 1 }, { dur: 0.9 });
      F.say(t, n, 'd(S,T)≥0; d(S,T)=0 ⇔ S-T=0 ⇔ S=T; d(T,S)=‖-(S-T)‖=d(S,T); d(S,U) ≤ d(S,T) + d(T,U).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7F.8-7F.9
  (function () {
    if (!document.getElementById('s-7f8-7f9-open-and-dense-invertible-operators')) return;
    const s = new Scene('#s-7f8-7f9-open-and-dense-invertible-operators');
    F.title(s, 'Exercises 7F.8-7F.9: the invertible operators form an open, dense set (seen on diagonal operators)');
    const D = plane({ x: 40, y: 80, w: 420, h: 290, xr: [-0.5, 2.9], yr: [-0.9, 2.2], ticks: { x: [1, 2], y: [1, 2] }, xlab: 'a', ylab: 'b' });
    const R = plane({ x: 498, y: 80, w: 428, h: 290, xr: [-2.3, 2.3], yr: [-1.55, 1.55] });
    const v60 = [0.5, Math.sqrt(3) / 2];
    const L = F.layer(s, (ctx, p) => {
      // ---- the slice of diagonal operators diag(a, b): ‖·‖ is the max norm, balls are squares
      panel(ctx, 22, 50, 456, 422, { title: 'diagonal slice of L(R^{2}):  ‖diag(a, b)‖ = max(|a|, |b|)', color: K.T });
      D.draw(ctx);
      const A = (x, y) => [D.X(x), D.Y(y)];
      clipP(ctx, D, () => {
        seg(ctx, D.X(-1), D.Y(0), D.X(4), D.Y(0), K.bad, { width: 2.6 });
        seg(ctx, D.X(0), D.Y(-2), D.X(0), D.Y(3), K.bad, { width: 2.6 });
      });
      tx(ctx, 'singular: ab = 0', D.X(0.12), D.Y(2.08), { size: 13.5, color: K.bad, align: 'left' });
      // phase 1: B(I, 1)
      fade(ctx, p.f1, () => {
        sq(ctx, D, 1, 1, 1, K.s, { fa: 0.08 + 0.1 * p.k2 });
        dot(ctx, ...A(1, 1), C.WHITE, 5);
        tx(ctx, 'I', A(1, 1)[0] + 8, A(1, 1)[1] - 8, { size: 15, color: C.WHITE, align: 'left', bold: true });
        tx(ctx, 'B(I, 1)', A(1.95, 1.9)[0], A(1.95, 1.9)[1], { size: 14, color: K.s, align: 'right' });
      });
      fade(ctx, p.f1 * p.q1, () => {
        seg(ctx, ...A(1, 1), ...A(0.6, 1.3), K.d, { width: 1.8, dash: [4, 3] });
        dot(ctx, ...A(0.6, 1.3), K.T, 5.5);
        tx(ctx, 'T', A(0.6, 1.3)[0] - 8, A(0.6, 1.3)[1] - 8, { size: 15, color: K.T, align: 'right', bold: true });
        tx(ctx, '0.4', A(0.82, 1.2)[0] - 2, A(0.82, 1.2)[1] - 12, { size: 13, color: K.d });
      });
      // phase 2: B(S, 1/‖S^{-1}‖) around S = diag(2, 0.5)
      fade(ctx, p.f2, () => {
        sq(ctx, D, 2, 0.5, 0.5, K.T, { fa: 0.14 });
        dot(ctx, ...A(2, 0.5), C.WHITE, 5);
        tx(ctx, 'S', A(2, 0.5)[0] + 8, A(2, 0.5)[1] - 8, { size: 15, color: C.WHITE, align: 'left', bold: true });
        dot(ctx, ...A(1.7, 0.2), K.T, 5.5);
        tx(ctx, 'T', A(1.7, 0.2)[0] - 8, A(1.7, 0.2)[1] - 6, { size: 15, color: K.T, align: 'right', bold: true });
        F.bow(ctx, ...A(1.7, 0.2), A(0.85, 0.4)[0] + 6, A(0.85, 0.4)[1] + 3, K.phi, { bend: -26, width: 1.8 });
        dot(ctx, ...A(0.85, 0.4), K.phi, 5);
        tx(ctx, 'S^{-1}T', A(0.85, 0.4)[0] - 8, A(0.85, 0.4)[1] - 12, { size: 14, color: K.phi, align: 'right' });
        fade(ctx, p.k4, () => {
          circ(ctx, ...A(2, 0), 8, K.bad, { width: 2.2 });
          seg(ctx, A(2, 0.5)[0] + 14, A(2, 0.5)[1], A(2, 0)[0] + 14, A(2, 0)[1], K.s, { width: 2 });
          tx(ctx, '0.5', A(2, 0.25)[0] + 18, A(2, 0.25)[1], { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, 'diag(2, 0)', A(2, 0)[0], A(2, 0)[1] + 20, { size: 13.5, color: K.bad });
        });
      });
      // phase 3: a singular T = diag(0.8, 0) and the invertible S = diag(1.1, 0.3) near it
      fade(ctx, p.f3, () => {
        sq(ctx, D, 0.8, 0, 0.6, K.v, { fa: 0.1 });
        dot(ctx, ...A(0.8, 0), K.T, 5.5);
        tx(ctx, 'T', A(0.8, 0)[0] - 6, A(0.8, 0)[1] + 18, { size: 15, color: K.T, bold: true });
        seg(ctx, ...A(0.8, 0), ...A(1.1, 0.3), K.s, { width: 2, dash: [4, 3] });
        dot(ctx, ...A(1.1, 0.3), K.w, 5.5);
        tx(ctx, 'S', A(1.1, 0.3)[0] + 8, A(1.1, 0.3)[1] - 8, { size: 15, color: K.w, align: 'left', bold: true });
        tx(ctx, 'B(T, ε), ε = 0.6', A(1.38, -0.68)[0], A(1.38, -0.68)[1] + 2, { size: 13.5, color: K.v, align: 'right' });
      });
      const cx = 250;
      fade(ctx, p.q1, () => {
        tx(ctx, 'T = diag(0.6, 1.3):  ‖I - T‖ = max(0.4, 0.3) = 0.4 < 1', cx, 392, { size: 13.5, color: K.T });
        tx(ctx, '‖(I - T)v‖ ≤ 0.4‖v‖ < ‖v‖ if v ≠ 0, so Tv ≠ 0', cx, 414, { size: 13.5, color: K.d });
        fade(ctx, 0.15 + 0.85 * p.k2, () => tx(ctx, 'B(I, 1) is the open square (0, 2)^{2}: it misses ab = 0', cx, 436, { size: 13.5, color: K.s }));
      });
      fade(ctx, p.q2, () => {
        tx(ctx, 'S = diag(2, 0.5):  ‖S^{-1}‖ = 2,  radius 1/2 = s_{2}(S)', cx, 392, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'T = diag(1.7, 0.2):  ‖S - T‖ = 0.3 < 0.5', cx, 414, { size: 13.5, color: K.T });
        tx(ctx, '‖I - S^{-1}T‖ = 0.6 ≤ 2 × 0.3 < 1:  S^{-1}T ∈ B(I, 1)', cx, 436, { size: 13.5, color: K.phi });
        fade(ctx, 0.15 + 0.85 * p.k4, () => tx(ctx, 'B(S, 0.5) just reaches the singular diag(2, 0)', cx, 458, { size: 13.5, color: K.bad }));
      });
      fade(ctx, p.q3, () => {
        tx(ctx, 'T = diag(0.8, 0): singular values 0.8, 0', cx, 392, { size: 13.5, color: K.T });
        tx(ctx, 'S = diag(0.8 + 0.3, 0 + 0.3) = diag(1.1, 0.3)', cx, 414, { size: 13.5, color: K.w });
        tx(ctx, 'every s_{k} + ε/2 > 0;  ‖T - S‖ = 0.3 < 0.6 = ε', cx, 436, { size: 13.5, color: K.s });
      });
      // ---- images of the unit circle
      panel(ctx, 486, 50, 452, 422, { title: 'images of the unit disk B in R^{2}', color: K.w });
      R.draw(ctx);
      const Bq = (x, y) => [R.X(x), R.Y(y)];
      fade(ctx, p.q1, () => {
        circ(ctx, ...Bq(0, 0), R.k, K.v, { dash: [5, 4], width: 1.4 });
        fade(ctx, p.k2, () => {
          ell(ctx, R, [[0.6, 0], [0, 1.3]], K.w, { fill: K.w, fa: 0.12 });
          circ(ctx, ...Bq(0, 0), 0.6 * R.k, K.s, { dash: [3, 3], width: 1.8 });
          vec(ctx, ...Bq(0, 0), ...Bq(0.3, 1.3 * v60[1]), K.w, { width: 2.6 });
          tx(ctx, 'Tv', Bq(0.3, 1.3 * v60[1])[0] + 8, Bq(0.3, 1.3 * v60[1])[1] - 4, { size: 14, color: K.w, align: 'left' });
          tx(ctx, 'T(B)', Bq(-0.62, 1.2)[0], Bq(-0.62, 1.2)[1], { size: 14, color: K.w, align: 'right' });
        });
        circ(ctx, ...Bq(0, 0), 0.4 * R.k, K.s, { width: 1.4, dash: [2, 3] });
        ell(ctx, R, [[0.4, 0], [0, -0.3]], K.d, { fill: K.d, fa: 0.25, width: 2 });
        vec(ctx, ...Bq(0, 0), ...Bq(...v60), K.v, { width: 3 });
        vec(ctx, ...Bq(0, 0), ...Bq(0.4 * v60[0], -0.3 * v60[1]), K.d, { width: 2.4, head: 8 });
        tx(ctx, 'v', Bq(...v60)[0] + 8, Bq(...v60)[1] - 4, { size: 15, color: K.v, align: 'left', bold: true });
        tx(ctx, '(I - T)v', Bq(0.2, -0.26)[0] + 10, Bq(0.2, -0.26)[1] + 10, { size: 14, color: K.d, align: 'left' });
        tx(ctx, '(I - T)(B)', Bq(-0.45, -0.42)[0], Bq(-0.45, -0.42)[1] + 8, { size: 14, color: K.d, align: 'right' });
        tx(ctx, '(I - T)(B) lies in the disk of radius ‖I - T‖ = 0.4', 712, 392, { size: 13.5, color: K.d });
        fade(ctx, 0.15 + 0.85 * p.k2, () => {
          tx(ctx, '‖Tv‖ ≥ ‖v‖ - ‖(I - T)v‖ ≥ 0.6‖v‖', 712, 414, { size: 13.5, color: K.w });
          tx(ctx, 'T(B) contains the disk of radius 1 - 0.4 = 0.6', 712, 436, { size: 13.5, color: K.s });
        });
      });
      fade(ctx, p.q2, () => {
        circ(ctx, ...Bq(0, 0), R.k, K.v, { dash: [5, 4], width: 1.4 });
        ell(ctx, R, [[2, 0], [0, 0.5]], K.T, { dash: [7, 4], width: 2 });
        ell(ctx, R, [[1.7, 0], [0, 0.2]], K.w, { fill: K.w, fa: 0.18 });
        tx(ctx, 'S(B)', Bq(-1.5, 0.5)[0], Bq(-1.5, 0.5)[1] - 6, { size: 14, color: K.T, align: 'right' });
        seg(ctx, ...Bq(1.25, 0.12), ...Bq(1.55, 0.62), K.w, { width: 1.2 });
        tx(ctx, 'T(B)', Bq(1.58, 0.7)[0], Bq(1.58, 0.7)[1], { size: 14, color: K.w, align: 'left' });
        fade(ctx, p.k4, () => {
          seg(ctx, ...Bq(-2, 0), ...Bq(2, 0), K.bad, { width: 3.4 });
          tx(ctx, 'diag(2, 0)(B): a segment', Bq(0, -0.35)[0], Bq(0, -0.35)[1], { size: 14, color: K.bad });
        });
        tx(ctx, 'S(B): semi-axes 2, 0.5;  T(B): semi-axes 1.7, 0.2', 712, 392, { size: 13.5, color: K.w });
        tx(ctx, 'T(B) is still a true ellipse: T is invertible', 712, 414, { size: 13.5, color: K.s });
        fade(ctx, 0.15 + 0.85 * p.k4, () => tx(ctx, 'moving S by 0.5 can flatten S(B) to a segment', 712, 436, { size: 13.5, color: K.bad }));
      });
      fade(ctx, p.q3, () => {
        circ(ctx, ...Bq(0, 0), R.k, K.v, { dash: [5, 4], width: 1.4 });
        ell(ctx, R, [[1.1, 0], [0, 0.3]], K.w, { fill: K.w, fa: 0.18 });
        seg(ctx, ...Bq(-0.8, 0), ...Bq(0.8, 0), K.bad, { width: 3.6 });
        vec(ctx, ...Bq(0, 0), ...Bq(1, 0), K.v, { width: 2, head: 8 });
        vec(ctx, ...Bq(0, 0), ...Bq(0, 1), K.v, { width: 2, head: 8 });
        tx(ctx, 'e_{1} = f_{1}', Bq(1.2, 0.16)[0], Bq(1.2, 0.16)[1], { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'e_{2} = f_{2}', Bq(-0.08, 0.78)[0], Bq(-0.08, 0.78)[1], { size: 14, color: K.v, align: 'right' });
        seg(ctx, ...Bq(-0.45, 0.04), ...Bq(-0.6, 0.5), K.bad, { width: 1.2 });
        tx(ctx, 'T(B)', Bq(-0.62, 0.6)[0], Bq(-0.62, 0.6)[1], { size: 14, color: K.bad, align: 'right' });
        tx(ctx, 'S(B)', Bq(-1.0, -0.42)[0], Bq(-1.0, -0.42)[1], { size: 14, color: K.w, align: 'right' });
        tx(ctx, 'T(B) is a segment: s_{2} = 0', 712, 392, { size: 13.5, color: K.bad });
        tx(ctx, 'S(B) has semi-axes 1.1 and 0.3: S is invertible', 712, 414, { size: 13.5, color: K.w });
      });
    }, { f1: 1, f2: 0, f3: 0, q1: 1, q2: 0, q3: 0, k2: 0, k4: 0 });
    const n = F.note(s, 'Taking norms gives ‖v‖ = ‖(I − T)v‖ ≤ ‖I − T‖ ‖v‖; if v ≠ 0, dividing gives 1 ≤ ‖I − T‖ < 1, a contradiction.');
    s.step('7F.8(a) Suppose ‖I − T‖ &lt; 1; if v ∈ null T, then Tv = 0, so v = v − Tv = (I − T)v', t => {
      F.say(t, n, 'Taking norms gives ‖v‖ = ‖(I − T)v‖ ≤ ‖I − T‖ ‖v‖; if v ≠ 0, dividing gives 1 ≤ ‖I − T‖ < 1, a contradiction.');
    });
    s.step('7F.8(a) Hence null T = {0} (T is injective), which on finite-dimensional V implies T is invertible.', t => {
      t.to(L, { k2: 1 }, { dur: 0.9 });
      F.say(t, n, 'Every operator strictly inside the open ball B(I, 1) is invertible.');
    });
    s.step('7F.8(b) Suppose S ∈ L(V) is invertible and ‖S − T‖ &lt; 1 / ‖S<sup>−1</sup>‖; apply Ex 7F.5 to S<sup>−1</sup>(S − T):', t => {
      t.to(L, { f1: 0.35, q1: 0, f2: 1, q2: 1 }, { dur: 1 });
      F.say(t, n, '‖I − S^{−1} T‖ = ‖S^{−1}(S − T)‖ ≤ ‖S^{−1}‖ ‖S − T‖ < ‖S^{−1}‖ / ‖S^{−1}‖ = 1.');
    });
    s.step('7F.8(b) By part (a), S<sup>−1</sup> T is invertible, so T = S(S<sup>−1</sup> T) is the product of two invertible operators and is invertible.', t => {
      t.to(L, { k4: 1 }, { dur: 0.9 });
      F.say(t, n, 'Note 1 / ‖S^{−1}‖ = s_{n}(S) (Ex 7E.10): the open ball B(S, s_{n}(S)) consists of invertible operators.');
    });
    s.step('7F.9 Given any T ∈ L(V) and ε &gt; 0, extend SVD to full ONBs e<sub>1</sub>, …, e<sub>n</sub>, f<sub>1</sub>, …, f<sub>n</sub> with Te<sub>k</sub> = s<sub>k</sub> f<sub>k</sub> for k = 1, …, n.', t => {
      t.to(L, { f1: 0.12, f2: 0.12, q2: 0, f3: 1, q3: 1 }, { dur: 1 });
      F.say(t, n, 'Set Se_{k} = (s_{k} + ε/2) f_{k}: all SVs s_{k} + ε/2 > 0 ⇒ S invertible, and ‖T − S‖ = ε/2 < ε.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7F.10-7F.11
  (function () {
    if (!document.getElementById('s-7f10-7f11-nonisolated-singular-and-dense-diag')) return;
    const s = new Scene('#s-7f10-7f11-nonisolated-singular-and-dense-diag');
    F.title(s, 'Exercises 7F.10-7F.11: singular operators are not isolated, and diagonalizable ones are dense over C');
    // 7F.10: e_1 at 30 degrees, f_1 at 80 degrees; T = 2<v, e_1>f_1, S = 2.4<v, e_1>f_1 (eps = 0.8).
    const P = plane({ x: 34, y: 80, w: 236, h: 236, xr: [-2.7, 2.7], yr: [-2.7, 2.7] });
    const SL = plane({ x: 284, y: 112, w: 176, h: 176, xr: [-0.3, 3.3], yr: [-1.3, 1.3], ticks: { x: [1, 2, 3] }, xlab: 'x_{1}', ylab: 'x_{2}' });
    const a = 30 * PI / 180, b = 80 * PI / 180;
    const e1 = [Math.cos(a), Math.sin(a)], e2 = [-Math.sin(a), Math.cos(a)], f1 = [Math.cos(b), Math.sin(b)];
    // 7F.11: diagonal entries a_k = 2 move to 2.2, 2 + 0.2i, 1.8 (eps = 0.3).
    const CP = plane({ x: 762, y: 182, w: 166, h: 166, xr: [1.6, 2.4], yr: [-0.4, 0.4], grid: false });
    const dk = [[0.2, 0], [0, 0.2], [-0.2, 0]];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7F.10
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 456, 422, { title: '7F.10  n = 2, ε = 0.8:  T = 2⟨v, e_{1}⟩f_{1} is singular', color: K.e });
        P.draw(ctx);
        const A = (x, y) => [P.X(x), P.Y(y)];
        line(ctx, P, ...f1, K.w, { width: 1.2, dash: [4, 4] });
        circ(ctx, ...A(0, 0), P.k, K.s, { dash: [5, 4], width: 1.3 });
        const along = r => A(r * f1[0], r * f1[1]);
        fade(ctx, p.s, () => seg(ctx, ...along(-2.4), ...along(2.4), K.T, { width: 8 }));
        seg(ctx, ...along(-2), ...along(2), K.w, { width: 4 });
        fade(ctx, p.d, () => {
          seg(ctx, ...along(2), ...along(2.4), K.d, { width: 8 });
          seg(ctx, ...along(-2), ...along(-2.4), K.d, { width: 8 });
        });
        vec(ctx, ...A(0, 0), ...A(...e1), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(...e2), K.bad, { width: 3 });
        ra(ctx, ...A(0, 0), ...A(...e1), ...A(...e2), C.GREY_B, 8);
        tx(ctx, 'e_{1}', A(...e1)[0] + 6, A(...e1)[1] + 8, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'e_{2} ∈ null T', A(...e2)[0] - 6, A(...e2)[1] + 4, { size: 14, color: K.bad, align: 'right' });
        dot(ctx, ...along(2), K.w, 4.5);
        tx(ctx, 'Te_{1} = 2f_{1}', along(2)[0] + 10, along(2)[1] + 8, { size: 14, color: K.w, align: 'left' });
        fade(ctx, p.s, () => {
          dot(ctx, ...along(2.4), K.T, 4.5);
          tx(ctx, 'Se_{1} = 2.4f_{1}', along(2.4)[0] + 10, along(2.4)[1] - 4, { size: 14, color: K.T, align: 'left' });
        });
        // coordinates (x_1, x_2) of operators with Ue_k = x_k f_k
        tx(ctx, 'operators with e_{k} ↦ x_{k}f_{k}', 372, 100, { size: 13.5, color: C.GREY_B });
        SL.draw(ctx);
        clipP(ctx, SL, () => {
          seg(ctx, SL.X(-1), SL.Y(0), SL.X(4), SL.Y(0), K.bad, { width: 2.4 });
          seg(ctx, SL.X(0), SL.Y(-2), SL.X(0), SL.Y(2), K.bad, { width: 2.4 });
        });
        fade(ctx, p.d, () => sq(ctx, SL, 2, 0, 0.8, K.v, { fa: 0.1 }));
        dot(ctx, SL.X(2), SL.Y(0), K.w, 5.5);
        tx(ctx, 'T', SL.X(2) - 4, SL.Y(0) - 12, { size: 15, color: K.w, bold: true });
        fade(ctx, p.s, () => {
          dot(ctx, SL.X(2.4), SL.Y(0), K.T, 5.5);
          tx(ctx, 'S', SL.X(2.4) + 4, SL.Y(0) - 12, { size: 15, color: K.T, bold: true });
        });
        tx(ctx, 'red: x_{1}x_{2} = 0, singular', 372, 276, { size: 13, color: K.bad });
        tx(ctx, 's_{1} = 2, s_{2} = 0:  Te_{2} = 0, so T is not invertible', 250, 338, { size: 13.5, color: K.w });
        fade(ctx, 0.15 + 0.85 * p.s, () => tx(ctx, 'S keeps Se_{2} = Te_{2} = 0: S is singular too', 250, 360, { size: 13.5, color: K.T }));
        fade(ctx, 0.15 + 0.85 * p.d, () => {
          tx(ctx, '(S - T)v = 0.4⟨v, e_{1}⟩f_{1}:  ‖T - S‖ = 0.4 ∈ (0, 0.8)', 250, 382, { size: 13.5, color: K.d });
          tx(ctx, 'n = 1:  L(R) = R, and 0 is its only singular operator', 250, 410, { size: 13.5, color: C.GREY_A });
          seg(ctx, 90, 438, 410, 438, C.GREY_C, { width: 1.6 });
          seg(ctx, 170, 438, 330, 438, K.v, { width: 4 });
          tx(ctx, '(', 170, 438, { size: 18, color: K.v });
          tx(ctx, ')', 330, 438, { size: 18, color: K.v });
          dot(ctx, 250, 438, K.bad, 5.5);
          tx(ctx, '0', 250, 456, { size: 13.5, color: K.bad });
          tx(ctx, '-ε', 170, 456, { size: 13.5, color: K.v });
          tx(ctx, 'ε', 330, 456, { size: 13.5, color: K.v });
          tx(ctx, 'isolated', 380, 456, { size: 13.5, color: K.bad });
        });
      });
      // ---- 7F.11
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 486, 50, 452, 422, { title: '7F.11  F = C, ε = 0.3:  Schur form plus a small diagonal D', color: K.s });
        const diag = (r, c) => (r === c ? K.e : null);
        tx(ctx, 'M(T) =', 556, 124, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 562, 84, [['2', '1', '0'], ['0', '2', '1'], ['0', '0', '2']], { cw: 34, ch: 26, size: 14.5, color: (r, c) => (r === c ? K.e : r < c ? K.T : C.GREY_C), bg: diag });
        fade(ctx, 0.15 + 0.85 * p.b, () => {
          tx(ctx, 'D =', 732, 124, { size: 15, color: K.d, align: 'right' });
          matrix(ctx, 738, 84, [['0.2', '0', '0'], ['0', '0.2i', '0'], ['0', '0', '-0.2']], { cw: 58, ch: 26, size: 14.5, color: (r, c) => (r === c ? K.d : C.GREY_C) });
        });
        fade(ctx, 0.15 + 0.85 * p.f, () => {
          tx(ctx, 'M(S) =', 556, 230, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 562, 190, [['2.2', '1', '0'], ['0', '2 + 0.2i', '1'], ['0', '0', '1.8']], { cw: 62, ch: 26, size: 14.5, color: (r, c) => (r === c ? K.e : r < c ? K.T : C.GREY_C), bg: diag });
          tx(ctx, '= M(T) + M(D)', 655, 286, { size: 14, color: C.GREY_B });
        });
        // diagonal entries in the complex plane
        tx(ctx, 'diagonal entries in C', CP.x + CP.w / 2, 172, { size: 13.5, color: C.GREY_B });
        CP.draw(ctx);
        const Z = (x, y) => [CP.X(x), CP.Y(y)];
        circ(ctx, ...Z(2, 0), 0.3 * CP.k, K.s, { dash: [5, 4], width: 1.6, fill: K.s, fa: 0.06 });
        seg(ctx, CP.X(2), CP.Y(0) - 4, CP.X(2), CP.Y(0) + 4, C.GREY_C, { width: 1.4 });
        tx(ctx, 'ε', ...Z(2.21, -0.27), { size: 14, color: K.s });
        const lab = [['2.2', 0, 16, 'center'], ['2 + 0.2i', 0, -14, 'center'], ['1.8', 0, 16, 'center']];
        dk.forEach(([dx, dy], i) => {
          const u = clamp(p.dk - i);
          if (u <= 0) return;
          const q = Z(2 + dx * u, dy * u);
          seg(ctx, ...Z(2, 0), ...q, K.d, { width: 1.6, dash: [3, 3] });
          dot(ctx, ...q, K.e, 5.5);
          fade(ctx, u, () => tx(ctx, lab[i][0], q[0] + lab[i][1], q[1] + lab[i][2], { size: 13.5, color: K.e, align: lab[i][3] }));
        });
        dot(ctx, ...Z(2, 0), K.e, 6, { hollow: p.dk > 2.5 });
        fade(ctx, 1 - clamp(p.dk), () => tx(ctx, 'a_{1} = a_{2} = a_{3} = 2', Z(2, 0)[0], Z(2, 0)[1] + 20, { size: 13.5, color: K.e }));
        tx(ctx, 'T has the single eigenvalue 2 and E(2, T) = span(e_{1}): not diagonalizable', 712, 372, { size: 13, color: K.bad });
        fade(ctx, 0.15 + 0.85 * p.b, () => tx(ctx, 'choose d_{1}, d_{2}, d_{3} in turn: 0 < |d_{k}| < 0.3, a_{k} + d_{k} all different', 712, 396, { size: 13, color: K.d }));
        fade(ctx, 0.15 + 0.85 * p.f, () => {
          tx(ctx, 'S = T + D: distinct diagonal 2.2, 2 + 0.2i, 1.8, so S is diagonalizable (5.58)', 712, 422, { size: 13, color: K.e });
          tx(ctx, '‖T - S‖ = ‖D‖ = max |d_{k}| = 0.2 ∈ (0, 0.3)', 712, 448, { size: 14, color: K.hi, bold: true });
        });
      });
    }, { a: 1, s: 0, d: 0, b: 0, dk: 0, f: 0 });
    const n = F.note(s, 'Write full-ONB SVD Te_{k} = s_{k} f_{k} (k = 1, …, n); because T is not invertible, s_{n} = 0, so Te_{n} = 0.');
    s.step('7F.10 Assume n = dim V &gt; 1 (so n ≥ 2), T ∈ L(V) is not invertible, and ε &gt; 0', t => {
      F.say(t, n, 'Write full-ONB SVD Te_{k} = s_{k} f_{k} (k = 1, …, n); because T is not invertible, s_{n} = 0, so Te_{n} = 0.');
    });
    s.step('7F.10 Define S ∈ L(V) on ONB e<sub>1</sub>, …, e<sub>n</sub> by Se<sub>1</sub> = (s<sub>1</sub> + ε/2) f<sub>1</sub> and Se<sub>k</sub> = Te<sub>k</sub> for 2 ≤ k ≤ n.', t => {
      t.to(L, { s: 1 }, { dur: 1 });
      F.say(t, n, 'Because n ≥ 2, index n ≥ 2 satisfies Se_{n} = Te_{n} = 0 (with e_{n} ≠ 0), so S is not invertible.');
    });
    s.step('7F.10 Meanwhile (S − T)v = (ε/2) ⟨v, e<sub>1</sub>⟩ f<sub>1</sub> has unique positive singular value ε/2.', t => {
      t.to(L, { d: 1 }, { dur: 1 });
      F.say(t, n, 'Thus ‖T − S‖ = ε/2, which satisfies 0 < ‖T − S‖ < ε (dim V = 1 fails: there 0 is the only non-invertible operator).');
    });
    s.step("7F.11 Assume F = C, T ∈ L(V), ε &gt; 0: by Schur's Theorem (6.38), pick ONB e<sub>1</sub>, …, e<sub>n</sub> of V with M(T) upper triangular.", t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.to(L, { dk: 3 }, { dur: 2.4, delay: 0.6, ease: 'linear' });
      F.say(t, n, 'Let a_{1}, …, a_{n} ∈ C be the diagonal entries of M(T); inductively choose d_{k} with 0 < |d_{k}| < ε and a_{k} + d_{k} distinct.');
    });
    s.step('7F.11 Define D e<sub>k</sub> = d<sub>k</sub> e<sub>k</sub> and S = T + D: M(S) is upper-triangular with n distinct diagonal entries a<sub>k</sub> + d<sub>k</sub>.', t => {
      t.to(L, { f: 1 }, { dur: 0.9 });
      F.say(t, n, 'By Theorem 5.58, S is diagonalizable, and ‖T − S‖ = ‖D‖ = max |d_{k}|, which lies in (0, ε).');
    });
    s.done();
  })();
})();
