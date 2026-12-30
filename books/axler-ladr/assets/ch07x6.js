/* Axler, Linear Algebra Done Right 4e, ch07x6 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, matrix, fade, lerp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, bad: C.RED, hi: C.YELLOW };
  const DEG = Math.PI / 180;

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
  // A polyline through stage points; o: { width, dash, fill (closes to baseline y0), fa }.
  function path(ctx, pts, color, o = {}) {
    if (pts.length < 2) return;
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    if (o.close) ctx.closePath();
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.2; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // A tinted rectangle.
  function tint(ctx, x, y, w, h, color, a = 0.1) {
    ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore();
  }
  // The level set <Mx, x> = c of a positive definite symmetric 2 x 2 matrix [[a, b], [b, d]], in plane P.
  function qell(ctx, P, a, b, d, c, color, o = {}) {
    const m = (a + d) / 2, r = Math.sqrt((a - d) * (a - d) / 4 + b * b), l1 = m + r, l2 = m - r;
    const ph = 0.5 * Math.atan2(2 * b, a - d), r1 = Math.sqrt(c / l1), r2 = Math.sqrt(c / l2);
    const pts = [];
    for (let i = 0; i <= 96; i++) {
      const t = i / 96 * 2 * Math.PI, x = r1 * Math.cos(t), y = r2 * Math.sin(t);
      pts.push([P.X(x * Math.cos(ph) - y * Math.sin(ph)), P.Y(x * Math.sin(ph) + y * Math.cos(ph))]);
    }
    path(ctx, pts, color, Object.assign({ close: true }, o));
  }
  // A filled vertical bar from baseline y0 to value v at scale k (stage units per unit), centred at x.
  function vbar(ctx, x, y0, v, k, color, w = 34) {
    ctx.save(); ctx.globalAlpha *= 0.8; ctx.fillStyle = color;
    const h = v * k; ctx.fillRect(x - w / 2, h >= 0 ? y0 - h : y0, w, Math.abs(h)); ctx.restore();
  }

  // ---------------------------------------------------------------- Scene 1: 7C.1-7C.4
  (function () {
    if (!document.getElementById('s-7c1-7c4-cone-poisson-ones-and-entry-trap')) return;
    const s = new Scene('#s-7c1-7c4-cone-poisson-ones-and-entry-trap');
    F.title(s, 'Exercises 7C.1-7C.4: T and -T positive, a 4x4 sum of squares, the all-ones matrix, and a positive-entry trap');
    // 7C.1: q(θ) = <T u, u> on the unit circle for T = σ diag(1, 0.4)
    const PA = plane({ x: 40, y: 84, w: 250, h: 164, xr: [0, Math.PI], yr: [-1.25, 1.25], equal: false, grid: false });
    // 7C.2: the chain 0, z_1, .., z_4, 0 for z = (1, 2, 2, 1)
    const PB = plane({ x: 690, y: 92, w: 228, h: 92, xr: [-0.2, 5.2], yr: [-0.25, 2.5], equal: false, grid: false });
    // 7C.3: J_2 on R^2, v = (1.5, 0.5), Tv = (2, 2)
    const PC = plane({ x: 40, y: 296, w: 170, h: 168, xr: [-0.5, 2.6], yr: [-0.5, 2.6] });
    // 7C.4: the plane of the first two coordinates, v = (1, -1), Av = (-2, 2)
    const PD = plane({ x: 712, y: 290, w: 212, h: 176, xr: [-2.5, 2.5], yr: [-2.4, 2.4] });
    const Z = [0, 1, 2, 2, 1, 0];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7C.1
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 448, 206, { title: '7C.1  T ≥ 0 and -T ≥ 0 force T = 0', color: K.s });
        tint(ctx, PA.x, PA.y, PA.w, PA.h / 2, K.s, 0.1);
        tint(ctx, PA.x, PA.Y(0), PA.w, PA.h / 2, K.bad, 0.1);
        PA.draw(ctx);
        tx(ctx, 'T ≥ 0: q ≥ 0', PA.X(Math.PI / 2), PA.y + 12, { size: 13, color: K.s });
        tx(ctx, '-T ≥ 0: q ≤ 0', PA.X(Math.PI / 2), PA.y + PA.h - 10, { size: 13, color: K.bad });
        tx(ctx, 'θ', PA.x + PA.w + 10, PA.Y(0), { size: 14, color: C.GREY_B });
        tx(ctx, 'π', PA.X(Math.PI) - 4, PA.Y(0) + 13, { size: 13, color: C.GREY_C });
        const sg = 1 - p.sq, q = th => sg * (Math.cos(th) ** 2 + 0.4 * Math.sin(th) ** 2);
        const pts = [], neg = [];
        for (let i = 0; i <= 80; i++) { const th = i / 80 * Math.PI; pts.push([PA.X(th), PA.Y(q(th))]); neg.push([PA.X(th), PA.Y(-q(th))]); }
        fade(ctx, 0.45 * p.sq, () => {
          const g = [];
          for (let i = 0; i <= 80; i++) { const th = i / 80 * Math.PI; g.push([PA.X(th), PA.Y(Math.cos(th) ** 2 + 0.4 * Math.sin(th) ** 2)]); }
          path(ctx, g, C.GREY_B, { width: 1.4, dash: [3, 4] });
          path(ctx, g.map(([x, y]) => [x, 2 * PA.Y(0) - y]), C.GREY_B, { width: 1.4, dash: [3, 4] });
        });
        path(ctx, neg, K.bad, { width: 2.4, dash: [6, 4] });
        path(ctx, pts, K.s, { width: 2.8 });
        const cx = 384;
        tx(ctx, 'q(θ) = ⟨Tu, u⟩', cx, 96, { size: 14.5, color: K.s });
        tx(ctx, 'u = (cos θ, sin θ)', cx, 118, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'T = σ diag(1, 0.4)', cx, 146, { size: 14, color: K.T });
        tx(ctx, 'σ = ' + fmt(sg), cx, 168, { size: 14, color: K.T });
        tx(ctx, 'dashed: q for -T', cx, 190, { size: 13, color: K.bad });
        fade(ctx, p.sq, () => {
          tx(ctx, 'both: q ≡ 0, T = T^{*}', cx, 214, { size: 14, color: K.hi });
          tx(ctx, '7.16  ⇒  T = 0', cx, 236, { size: 14.5, color: K.hi, bold: true });
        });
      });
      // ---- 7C.2
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 488, 50, 448, 206, { title: '7C.2  the 4 × 4 second-difference matrix', color: K.T });
        const M = [['2', '-1', '0', '0'], ['-1', '2', '-1', '0'], ['0', '-1', '2', '-1'], ['0', '0', '-1', '2']];
        tx(ctx, 'M(T) = M(T)^{t}', 568, 88, { size: 14, color: K.T });
        matrix(ctx, 506, 100, M, { cw: 32, ch: 25, size: 14.5,
          color: (r, c) => (r === c ? K.s : M[r][c] === '-1' ? K.bad : C.GREY_C) });
        tx(ctx, 'eigenvalues 0.38, 1.38,', 568, 220, { size: 13.5, color: K.e });
        tx(ctx, '2.62, 3.62, all > 0', 568, 240, { size: 13.5, color: K.e });
        PB.draw(ctx);
        const A = j => [PB.X(j), PB.Y(Z[j])];
        const u = 1;
        for (let j = 0; j < 5; j++) {
          const [x1, y1] = A(j), [x2, y2] = A(j + 1), d = Z[j + 1] - Z[j];
          seg(ctx, x1, y1, lerp(x1, x2, u), lerp(y1, y2, u), K.v, { width: 2.6 });
          fade(ctx, p.ch, () => tx(ctx, String(d * d), (x1 + x2) / 2 + (d > 0 ? -9 : d < 0 ? 9 : 0), (y1 + y2) / 2 - 12, { size: 13.5, color: K.s }));
        }
        for (let j = 0; j <= 5; j++) dot(ctx, ...A(j), j === 0 || j === 5 ? C.GREY_B : K.v, 4.5);
        tx(ctx, 'z_{0} = 0', PB.X(0) + 2, PB.Y(0) + 14, { size: 13, color: C.GREY_B, align: 'left' });
        tx(ctx, 'z_{5} = 0', PB.X(5) - 2, PB.Y(0) + 14, { size: 13, color: C.GREY_B, align: 'right' });
        tx(ctx, 'z = (1, 2, 2, 1),  Tz = (0, 1, 1, 0)', 804, 206, { size: 13.5, color: K.v });
        fade(ctx, 0.35 + 0.65 * p.ch, () => {
          tx(ctx, '⟨Tz, z⟩ = 1 + 1 + 0 + 1 + 1 = 4', 804, 230, { size: 14, color: K.s });
        });
      });
      // ---- 7C.3
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 24, 266, 448, 206, { title: '7C.3  the all-ones matrix J_{n}', color: K.s });
        PC.draw(ctx);
        const A = (x, y) => [PC.X(x), PC.Y(y)];
        clipP(ctx, PC, () => seg(ctx, ...A(-0.5, -0.5), ...A(2.6, 2.6), K.w, { width: 2, dash: [6, 4] }));
        tx(ctx, 'range', A(2.5, 1.7)[0], A(2.5, 1.7)[1] + 12, { size: 13, color: K.w, align: 'right' });
        seg(ctx, ...A(1.5, 0.5), ...A(1, 1), C.GREY_B, { width: 1.3, dash: [3, 3] });
        ra(ctx, ...A(1, 1), ...A(1.5, 0.5), ...A(2, 2), K.hi, 8);
        vec(ctx, ...A(0, 0), ...A(2, 2), K.w, { width: 3, u: 0.3 + 0.7 * p.jv });
        vec(ctx, ...A(0, 0), ...A(1.5, 0.5), K.v, { width: 3 });
        tx(ctx, 'v', A(1.5, 0.5)[0] + 8, A(1.5, 0.5)[1] + 4, { size: 15, color: K.v, align: 'left' });
        fade(ctx, p.jv, () => tx(ctx, 'Tv', A(2, 2)[0] - 6, A(2, 2)[1] - 10, { size: 15, color: K.w, align: 'right' }));
        const cx = 338;
        tx(ctx, 'J_{2} = [[1, 1], [1, 1]] = J_{2}^{*}', cx, 306, { size: 14, color: K.T });
        tx(ctx, 'Tv = (s, s),  s = v_{1} + v_{2}', cx, 332, { size: 14 });
        tx(ctx, 'v = (1.5, 0.5):  s = 2', cx, 360, { size: 14, color: K.v });
        fade(ctx, 0.35 + 0.65 * p.jv, () => {
          tx(ctx, 'Tv = (2, 2)', cx, 382, { size: 14, color: K.w });
          tx(ctx, '⟨Tv, v⟩ = 2(1.5) + 2(0.5) = 4 = s^{2}', cx, 408, { size: 13.5, color: K.s });
          tx(ctx, 'any n:  ⟨Tz, z⟩ = |z_{1} + .. + z_{n}|^{2}', cx, 434, { size: 13.5, color: K.s });
          tx(ctx, '≥ 0', cx, 454, { size: 14, color: K.s, bold: true });
        });
      });
      // ---- 7C.4
      fade(ctx, 0.55 + 0.45 * p.eD, () => {
        panel(ctx, 488, 266, 448, 206, { title: '7C.4  positive entries, not a positive operator', color: K.bad });
        const M = [['1', '3', '1', '1'], ['3', '1', '1', '1'], ['1', '1', '1', '1'], ['1', '1', '1', '1']];
        tx(ctx, 'A for n = 4', 568, 304, { size: 14, color: K.T });
        matrix(ctx, 506, 316, M, { cw: 32, ch: 25, size: 14.5,
          color: (r, c) => (M[r][c] === '3' ? K.T : C.GREY_A), bg: (r, c) => (M[r][c] === '3' ? K.T : null) });
        tx(ctx, 'every entry in {1, 3}', 568, 436, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'A = A^{*}', 568, 456, { size: 13.5, color: K.T });
        PD.draw(ctx);
        const A = (x, y) => [PD.X(x), PD.Y(y)];
        tx(ctx, 'x_{1}', PD.x + PD.w - 2, PD.Y(0) + 12, { size: 13, color: C.GREY_B, align: 'right' });
        tx(ctx, 'x_{2}', PD.X(0) + 6, PD.y + 8, { size: 13, color: C.GREY_B, align: 'left' });
        fade(ctx, p.av, () => {
          vec(ctx, ...A(0, 0), ...A(-2, 2), K.bad, { width: 3.2, u: p.av });
          tx(ctx, 'Av = -2v', A(-1.1, 1.1)[0] - 8, A(-1.1, 1.1)[1] + 8, { size: 14, color: K.bad, align: 'right' });
          tx(ctx, '⟨Av, v⟩ = -2 - 2 = -4', 818, 456, { size: 14, color: K.bad, bold: true });
        });
        vec(ctx, ...A(0, 0), ...A(1, -1), K.v, { width: 3 });
        tx(ctx, 'v = (1, -1, 0, 0)', A(1, -1)[0] - 4, A(1, -1)[1] + 16, { size: 13.5, color: K.v });
      });
    }, { eA: 1, eB: 0, eC: 0, eD: 0, sq: 0, ch: 0, jv: 0, av: 0 });
    const n = F.note(s, 'Hence ⟨Tv, v⟩ = 0 for all v ∈ V; because T is self-adjoint, Theorem 7.16 gives T = 0.');
    s.step('7C.1 If T and −T are both positive, then T = T<sup>∗</sup> and for all v ∈ V, ⟨Tv, v⟩ ≥ 0 and &lt;-Tv, v&gt; ≥ 0.', t => {
      t.to(L, { sq: 1 }, { dur: 1.4 });
      F.say(t, n, 'Hence ⟨Tv, v⟩ = 0 for all v ∈ V; because T is self-adjoint, Theorem 7.16 gives T = 0.');
    });
    s.step('7C.2 The 4x4 matrix M(T) = [2,−1,0,0; −1,2,−1,0; 0,−1,2,−1; 0,0,−1,2] is real symmetric, so T is self-adjoint.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { ch: 1 }, { dur: 1.2 });
      F.say(t, n, 'Expand ⟨Tz, z⟩ = |z_{1}|^{2} + |z_{1} − z_{2}|^{2} + |z_{2} − z_{3}|^{2} + |z_{3} − z_{4}|^{2} + |z_{4}|^{2} > 0 for every z ≠ 0.');
    });
    s.step('7C.3 For the n × n all-1s matrix J<sub>n</sub> in standard ONB: J<sub>n</sub><sup>∗</sup> = J<sub>n</sub> (self-adjoint), and Tz = (s, s, …, s) with s = z<sub>1</sub> + ⋯ + z<sub>n</sub>.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { jv: 1 }, { dur: 1.2 });
      F.say(t, n, 'Thus ⟨Tz, z⟩ = Σ_{j=1}^{n} s · conj(z_{j}) = s · conj(s) = |z_{1} + ⋯ + z_{n}|^{2} ≥ 0, so T is positive.');
    });
    s.step('7C.4 For any n &gt; 1, define the n × n real symmetric matrix A by A<sub>1,2</sub> = A<sub>2,1</sub> = 3 and A<sub>j,k</sub> = 1 for every other entry.', t => {
      t.to(L, { eC: 0, eD: 1 }, { dur: 0.9 });
      F.say(t, n, 'Every entry of A is strictly positive (in {1, 3}) and A = A^{∗}.');
    });
    s.step('7C.4 Test v = (1, −1, 0, …, 0) in F<sup>n</sup>:', t => {
      t.to(L, { av: 1 }, { dur: 1.2 });
      F.say(t, n, '⟨Av, v⟩ = A_{1,1}(1) + A_{1,2}(−1) + A_{2,1}(−1) + A_{2,2}(1) = 1 − 3 − 3 + 1 = −4 < 0, so A is not positive.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7C.5-7C.7
  (function () {
    if (!document.getElementById('s-7c5-7c7-onb-diagonals-and-invertible-sums')) return;
    const s = new Scene('#s-7c5-7c7-onb-diagonals-and-invertible-sums');
    F.title(s, 'Exercises 7C.5-7C.7: diagonals in every orthonormal basis, sums S + T, and invertibility of S + T');
    // 7C.5: T = [[2, 1], [1, 2]] on R^2, ONB rotated by t
    const PL = plane({ x: 36, y: 78, w: 270, h: 236, xr: [-1.6, 2.6], yr: [-1.2, 2.4], ticks: { x: [1, 2], y: [1, 2] } });
    // 7C.6-7C.7: q_S(θ) and q_T(θ) stacked, S = [[1.5, 0.5], [0.5, 1]], T = [[1, 1], [1, 1]]
    const PR = plane({ x: 534, y: 86, w: 370, h: 210, xr: [0, Math.PI], yr: [0, 4], equal: false, grid: false });
    const qS = th => 1.5 * Math.cos(th) ** 2 + Math.cos(th) * Math.sin(th) + Math.sin(th) ** 2;
    const qT = th => (Math.cos(th) + Math.sin(th)) ** 2;
    const L = F.layer(s, (ctx, p) => {
      // ---- 7C.5
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 448, 422, { title: '7C.5  M(T)_{k,k} = ⟨Te_{k}, e_{k}⟩ in every ONB', color: K.v });
        PL.draw(ctx);
        const A = (x, y) => [PL.X(x), PL.Y(y)];
        const t = (30 + 80 * p.rot) * DEG, c = Math.cos(t), sn = Math.sin(t);
        const e1 = [c, sn], e2 = [-sn, c], Te1 = [2 * c + sn, c + 2 * sn];
        const d11 = 2 + Math.sin(2 * t), d22 = 2 - Math.sin(2 * t), off = Math.cos(2 * t);
        circ(ctx, PL.X(0), PL.Y(0), PL.k, C.GREY_C, { dash: [4, 4], width: 1.2 });
        clipP(ctx, PL, () => seg(ctx, ...A(-3 * c, -3 * sn), ...A(3 * c, 3 * sn), C.GREY_D, { width: 1.4 }));
        // the foot of Te_1 on the line of e_1
        seg(ctx, ...A(...Te1), ...A(d11 * c, d11 * sn), C.GREY_B, { width: 1.3, dash: [3, 3] });
        ra(ctx, ...A(d11 * c, d11 * sn), ...A(...Te1), ...A(0, 0), K.hi, 8);
        seg(ctx, ...A(0, 0), ...A(d11 * c, d11 * sn), K.s, { width: 6 });
        vec(ctx, ...A(0, 0), ...A(...Te1), K.T, { width: 2.8 });
        fade(ctx, p.rot, () => vec(ctx, ...A(0, 0), ...A(1.5 * c, 1.5 * sn), K.v, { width: 2.2, dash: [6, 4] }));
        vec(ctx, ...A(0, 0), ...A(...e1), K.v, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(...e2), K.v, { width: 3.2 });
        tx(ctx, 'e_{1}', A(0.6 * c + 0.25 * sn, 0.6 * sn - 0.25 * c)[0], A(0.6 * c + 0.25 * sn, 0.6 * sn - 0.25 * c)[1], { size: 15, color: K.v });
        tx(ctx, 'e_{2}', A(1.2 * e2[0], 1.2 * e2[1])[0], A(1.2 * e2[0], 1.2 * e2[1])[1], { size: 15, color: K.v });
        tx(ctx, 'Te_{1}', A(...Te1)[0] + 8, A(...Te1)[1] - 8, { size: 15, color: K.T, align: 'left' });
        fade(ctx, p.rot, () => tx(ctx, 'v', A(1.5 * c - 0.2 * sn, 1.5 * sn + 0.2 * c)[0], A(1.5 * c - 0.2 * sn, 1.5 * sn + 0.2 * c)[1], { size: 15, color: K.v }));
        // live matrix in the rotated basis
        const mx = 342;
        tx(ctx, 't = ' + fmt(30 + 80 * p.rot, 0) + '°', mx + 50, 104, { size: 14.5, color: K.v });
        tx(ctx, 'M(T, (e_{1}, e_{2}))', mx + 50, 132, { size: 14, color: K.T });
        matrix(ctx, mx, 146, [[fmt(d11), fmt(off)], [fmt(off), fmt(d22)]], { cw: 52, ch: 30, size: 15,
          color: (r, cc) => (r === cc ? K.s : C.GREY_B), bg: (r, cc) => (r === cc ? K.s : null) });
        tx(ctx, 'diagonal', mx + 52, 224, { size: 13.5, color: K.s });
        tx(ctx, '2 ± sin 2t ≥ 1', mx + 52, 244, { size: 13.5, color: K.s });
        const cx = 248;
        tx(ctx, 'T = [[2, 1], [1, 2]] = T^{*}', cx, 336, { size: 14.5, color: K.T });
        tx(ctx, 'green: ⟨Te_{1}, e_{1}⟩ e_{1}, the foot of Te_{1} on e_{1}', cx, 360, { size: 13.5, color: K.s });
        fade(ctx, 1 - p.rot, () => {
          tx(ctx, 'T ≥ 0  ⇒  every ⟨Te_{k}, e_{k}⟩ ≥ 0', cx, 394, { size: 14.5, color: K.s });
          tx(ctx, 'in every orthonormal basis', cx, 418, { size: 14, color: K.s });
        });
        fade(ctx, p.rot, () => {
          tx(ctx, 'conversely: rotate e_{1} to v/‖v‖, v = 1.5e_{1}', cx, 390, { size: 14, color: K.v });
          tx(ctx, '⟨Tv, v⟩ = ‖v‖^{2}⟨Te_{1}, e_{1}⟩', cx, 414, { size: 14.5 });
          tx(ctx, '= 2.25 · ' + fmt(d11) + ' = ' + fmt(2.25 * d11) + ' ≥ 0', cx, 438, { size: 14.5, color: K.s, bold: true });
        });
      });
      // ---- 7C.6 and 7C.7
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 488, 50, 448, 422, { title: '7C.6-7C.7  ⟨(S + T)v, v⟩ on the unit circle', color: K.T });
        const g = p.st, ptsS = [], ptsT = [], base = [];
        for (let i = 0; i <= 90; i++) {
          const th = i / 90 * Math.PI;
          ptsS.push([PR.X(th), PR.Y(qS(th))]); ptsT.push([PR.X(th), PR.Y(qS(th) + g * qT(th))]); base.push([PR.X(th), PR.Y(0)]);
        }
        path(ctx, ptsT.concat(ptsS.slice().reverse()), K.T, { fill: K.T, fa: 0.35, close: true, width: 1.4 });
        path(ctx, ptsS.concat(base.slice().reverse()), K.s, { fill: K.s, fa: 0.3, close: true, width: 1.4 });
        PR.draw(ctx);
        [[0, '0°'], [Math.PI / 4, '45°'], [Math.PI / 2, '90°'], [3 * Math.PI / 4, '135°'], [Math.PI, '180°']].forEach(([v, l]) =>
          tx(ctx, l, PR.X(v), PR.Y(0) + 14, { size: 12.5, font: 'sans', color: C.GREY_C }));
        [1, 2, 3, 4].forEach(v => tx(ctx, String(v), PR.x - 8, PR.Y(v), { size: 12.5, font: 'sans', color: C.GREY_C, align: 'right' }));
        tx(ctx, 'θ', PR.x + PR.w + 12, PR.Y(0), { size: 14, color: C.GREY_B });
        tx(ctx, '⟨Sv, v⟩', PR.X(0.5), PR.Y(0.6), { size: 14, color: K.s });
        fade(ctx, g, () => tx(ctx, '+ ⟨Tv, v⟩', PR.X(0.62), PR.Y(2.55), { size: 14, color: K.T }));
        fade(ctx, p.nz, () => {
          const th = 3 * Math.PI / 4;
          seg(ctx, PR.X(th), PR.Y(0), PR.X(th), PR.Y(3.6), K.bad, { width: 1.6, dash: [4, 4] });
          dot(ctx, PR.X(th), PR.Y(qS(th)), K.hi, 5.5);
          tx(ctx, 'v ∈ null T', PR.X(th) + 6, PR.Y(3.5), { size: 13.5, color: K.bad, align: 'left' });
          tx(ctx, '⟨Sv, v⟩ = 0.75', PR.X(th) - 8, PR.Y(0.3), { size: 13.5, color: K.hi, align: 'right' });
        });
        const cx = 712;
        tx(ctx, 'v = (cos θ, sin θ)', cx, 326, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'S = [[1.5, 0.5], [0.5, 1]],  T = [[1, 1], [1, 1]]', cx, 348, { size: 13.5, color: K.T });
        fade(ctx, 1 - p.nz, () => {
          tx(ctx, '(S + T)^{*} = S^{*} + T^{*} = S + T', cx, 378, { size: 14.5 });
          tx(ctx, 'two bands ≥ 0 stack to a band ≥ 0', cx, 404, { size: 14, color: K.s });
          tx(ctx, 'so S + T is positive', cx, 430, { size: 14.5, color: K.s, bold: true });
        });
        fade(ctx, p.nz * (1 - p.inj), () => {
          tx(ctx, 'S invertible:  min ⟨Sv, v⟩ = 0.69 > 0', cx, 378, { size: 14, color: K.s });
          tx(ctx, '(S + T)v = 0  ⇒  ⟨Sv, v⟩ = ⟨Tv, v⟩ = 0', cx, 404, { size: 14 });
          tx(ctx, 'but the green band never reaches 0', cx, 430, { size: 14, color: K.hi });
        });
        fade(ctx, p.inj, () => {
          tx(ctx, '7.43:  ⟨Sv, v⟩ = 0  ⇒  Sv = 0', cx, 378, { size: 14.5 });
          tx(ctx, 'S injective  ⇒  v = 0', cx, 404, { size: 14.5 });
          tx(ctx, 'null(S + T) = {0}: S + T invertible', cx, 430, { size: 14.5, color: K.s, bold: true });
        });
      });
    }, { eL: 1, eR: 0, rot: 0, st: 0, nz: 0, inj: 0 });
    const n = F.note(s, '(⇒): If T is positive, ⟨Te_{k}, e_{k}⟩ ≥ 0 for every k and every ONB.');
    s.step('7C.5 Recall from the proof of 7.9 (or 6.30a) that in any ONB e<sub>1</sub>, …, e<sub>n</sub>, the k-th diagonal entry of M(T) is ⟨Te<sub>k</sub>, e<sub>k</sub>⟩.', t => {
      F.say(t, n, '(⇒): If T is positive, ⟨Te_{k}, e_{k}⟩ ≥ 0 for every k and every ONB.');
    });
    s.step('7C.5 (⇐): Assume T = T<sup>∗</sup> and every ONB has nonnegative diagonal; for v = 0, ⟨T0, 0⟩ = 0, so take v ≠ 0 and set e<sub>1</sub> = v/‖v‖.', t => {
      t.to(L, { rot: 1 }, { dur: 1.6 });
      F.say(t, n, 'Extend e_{1} to an ONB e_{1}, …, e_{n} (6.35): M(T)_{1,1} = ⟨Te_{1}, e_{1}⟩ ≥ 0 ⇒ ⟨Tv, v⟩ = ‖v‖^{2} ⟨Te_{1}, e_{1}⟩ ≥ 0.');
    });
    s.step('7C.6 Let S, T ∈ L(V) be positive: (S + T)<sup>∗</sup> = S<sup>∗</sup> + T<sup>∗</sup> = S + T (7.5a), so S + T is self-adjoint.', t => {
      t.to(L, { eL: 0, eR: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { st: 1 }, { dur: 1.3 });
      F.say(t, n, 'And for all v ∈ V, ⟨(S + T)v, v⟩ = ⟨Sv, v⟩ + ⟨Tv, v⟩ ≥ 0 + 0 = 0, so S + T is positive.');
    });
    s.step('7C.7 Suppose S is invertible & positive, T is positive, and v ∈ null(S + T), so (S + T)v = 0.', t => {
      t.to(L, { nz: 1 }, { dur: 1.1 });
      F.say(t, n, 'Then 0 = ⟨(S + T)v, v⟩ = ⟨Sv, v⟩ + ⟨Tv, v⟩; since ⟨Sv, v⟩ ≥ 0 and ⟨Tv, v⟩ ≥ 0, both terms are 0.');
    });
    s.step('7C.7 Apply Proposition 7.43 to positive S: ⟨Sv, v⟩ = 0 ⇒ Sv = 0', t => {
      t.to(L, { inj: 1 }, { dur: 1 });
      F.say(t, n, 'Because S is invertible (injective), Sv = 0 ⇒ v = 0; thus S + T is injective, hence invertible on V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7C.8-7C.9
  (function () {
    if (!document.getElementById('s-7c8-7c9-pseudoinverse-and-congruence-positivity')) return;
    const s = new Scene('#s-7c8-7c9-pseudoinverse-and-congruence-positivity');
    F.title(s, 'Exercises 7C.8-7C.9: T is positive exactly when T^{†} is, and the congruence S^{*}TS is positive');
    // 7C.8: e_1 at 30°, e_2 at 120°, T = diag(2, 0), T^† = diag(1/2, 0) in e_1, e_2
    const PL = plane({ x: 40, y: 82, w: 416, h: 196, xr: [-2.5, 2.5], yr: [-1.45, 1.45] });
    // 7C.9: S(x, y) = (x + y/2, y) from W to V, T = diag(2, 1/2) on V, S^*TS = [[2, 1], [1, 1]]
    const PW = plane({ x: 500, y: 92, w: 196, h: 196, xr: [-2.2, 2.2], yr: [-2.2, 2.2] });
    const PV = plane({ x: 728, y: 92, w: 196, h: 196, xr: [-2.2, 2.2], yr: [-2.2, 2.2] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7C.8
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 448, 422, { title: '7C.8  T ≥ 0  ⇔  T^{†} ≥ 0', color: K.T });
        PL.draw(ctx);
        const A = (x, y) => [PL.X(x), PL.Y(y)];
        const c = Math.cos(30 * DEG), sn = Math.sin(30 * DEG), e1 = [c, sn], e2 = [-sn, c];
        clipP(ctx, PL, () => seg(ctx, ...A(-3 * e2[0], -3 * e2[1]), ...A(3 * e2[0], 3 * e2[1]), K.bad, { width: 2.6 }));
        tx(ctx, 'null T = null T^{†}', A(-1.15 * e2[0], -1.15 * e2[1])[0] + 10, A(-1.15 * e2[0], -1.15 * e2[1])[1] + 6, { size: 13.5, color: K.bad, align: 'left' });
        circ(ctx, PL.X(0), PL.Y(0), PL.k, C.GREY_C, { dash: [4, 4], width: 1.2 });
        seg(ctx, ...A(-2 * c, -2 * sn), ...A(2 * c, 2 * sn), K.T, { width: 7 });
        tx(ctx, 'T(unit circle)', A(-2 * c, -2 * sn)[0] + 12, A(-2 * c, -2 * sn)[1] + 12, { size: 13.5, color: K.T, align: 'left' });
        fade(ctx, p.dg, () => {
          seg(ctx, ...A(-0.5 * c, -0.5 * sn), ...A(0.5 * c, 0.5 * sn), K.w, { width: 3.5 });
          tx(ctx, 'T^{†}(unit circle): half-length 1/2', A(0.95, -0.32)[0], A(0.95, -0.32)[1], { size: 13.5, color: K.w, align: 'left' });
        });
        vec(ctx, ...A(0, 0), ...A(...e1), K.v, { width: 2.4 });
        vec(ctx, ...A(0, 0), ...A(...e2), K.v, { width: 2.4 });
        tx(ctx, 'e_{1}', A(1.05 * c + 0.2 * sn, 1.05 * sn - 0.2 * c)[0], A(1.05 * c + 0.2 * sn, 1.05 * sn - 0.2 * c)[1], { size: 15, color: K.v });
        tx(ctx, 'e_{2}', A(e2[0], e2[1])[0] - 14, A(e2[0], e2[1])[1] + 2, { size: 15, color: K.v });
        // diagonal matrices and the map λ -> 1/λ or 0
        tx(ctx, 'M(T)', 110, 304, { size: 14.5, color: K.T });
        matrix(ctx, 72, 318, [['2', '0'], ['0', '0']], { cw: 38, ch: 30, size: 15,
          color: (r, cc) => (r === cc ? K.e : C.GREY_C) });
        fade(ctx, p.dg, () => {
          tx(ctx, 'M(T^{†})', 360, 304, { size: 14.5, color: K.w });
          matrix(ctx, 322, 318, [['1/2', '0'], ['0', '0']], { cw: 38, ch: 30, size: 15,
            color: (r, cc) => (r === cc ? K.e : C.GREY_C) });
          vec(ctx, 168, 334, 306, 334, K.w, { width: 2.2 });
          tx(ctx, 'λ ↦ 1/λ (λ > 0), 0 ↦ 0', 237, 318, { size: 13.5, color: K.w });
        });
        fade(ctx, p.cv, () => {
          bow(ctx, 340, 384, 128, 384, K.T, { bend: -26 });
          tx(ctx, '(T^{†})^{†} = T  (6C.23)', 236, 424, { size: 14, color: K.T });
        });
        tx(ctx, 'ONB e_{1}, e_{2} of eigenvectors, λ_{k} ≥ 0 on the diagonal', 248, 452, { size: 13.5, color: K.e });
      });
      // ---- 7C.9
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 488, 50, 448, 422, { title: '7C.9  S^{*}TS ≥ 0 for S ∈ L(W, V)', color: K.T });
        PW.draw(ctx); PV.draw(ctx);
        tx(ctx, 'W', PW.x + 10, PW.y + 10, { size: 15, color: C.GREY_B });
        tx(ctx, 'V', PV.x + 10, PV.y + 10, { size: 15, color: C.GREY_B });
        bow(ctx, 690, 120, 740, 120, K.T, { bend: -14 });
        tx(ctx, 'S', 715, 98, { size: 15, color: K.T });
        qell(ctx, PW, 2, 1, 1, 1.25, K.T, { width: 2, dash: [6, 4] });
        qell(ctx, PV, 2, 0, 0.5, 1.25, K.T, { width: 2 });
        const w = [0.5, 0.5], Sw = [0.75, 0.5];
        fade(ctx, p.vw, () => {
          vec(ctx, PW.X(0), PW.Y(0), PW.X(w[0]), PW.Y(w[1]), K.v, { width: 3 });
          tx(ctx, 'w', PW.X(w[0]) + 8, PW.Y(w[1]) - 6, { size: 15, color: K.v, align: 'left' });
          vec(ctx, PV.X(0), PV.Y(0), PV.X(Sw[0]), PV.Y(Sw[1]), K.w, { width: 3 });
          tx(ctx, 'Sw', PV.X(Sw[0]) + 8, PV.Y(Sw[1]) - 6, { size: 15, color: K.w, align: 'left' });
        });
        tx(ctx, '⟨S^{*}TSw, w⟩ = 1.25', PW.X(0), PW.y + PW.h + 14, { size: 13.5, color: K.T });
        tx(ctx, '⟨Tx, x⟩ = 1.25', PV.X(0), PV.y + PV.h + 14, { size: 13.5, color: K.T });
        tx(ctx, 'S = [[1, 1/2], [0, 1]]', 600, 334, { size: 14, color: K.T });
        tx(ctx, 'T = diag(2, 1/2)', 600, 358, { size: 14, color: K.T });
        tx(ctx, 'S^{*}TS', 810, 324, { size: 14, color: K.T });
        matrix(ctx, 774, 334, [['2', '1'], ['1', '1']], { cw: 36, ch: 26, size: 15,
          color: (r, cc) => (r !== cc ? K.hi : C.WHITE), bg: (r, cc) => (r !== cc && p.sa > 0.5 ? K.hi : null) });
        fade(ctx, 0.35 + 0.65 * p.sa, () => {
          tx(ctx, '(S^{*}TS)^{*} = S^{*}T^{*}S = S^{*}TS', 712, 404, { size: 14 });
        });
        fade(ctx, p.vw, () => {
          tx(ctx, 'w = (1/2, 1/2),  Sw = (3/4, 1/2)', 712, 430, { size: 13.5, color: K.v });
          tx(ctx, '⟨S^{*}TSw, w⟩ = ⟨T(Sw), Sw⟩ = 1.25 ≥ 0', 712, 454, { size: 14, color: K.s, bold: true });
        });
      });
    }, { eL: 1, eR: 0, dg: 0, cv: 0, sa: 0, vw: 0 });
    const n = F.note(s, 'In particular, e_{1}, …, e_{n} is an ONB of eigenvectors of T with Te_{k} = λ_{k} e_{k}.');
    s.step('7C.8 (⇒): Suppose T ∈ L(V) is positive; by Theorem 7.38(c), there is an ONB e<sub>1</sub>, …, e<sub>n</sub> of V in which M(T) = diag(λ<sub>1</sub>, …, λ<sub>n</sub>) with every λ<sub>k</sub> ≥ 0.', t => {
      F.say(t, n, 'In particular, e_{1}, …, e_{n} is an ONB of eigenvectors of T with Te_{k} = λ_{k} e_{k}.');
    });
    s.step('7C.8 By Exercise 7B.25, T<sup>†</sup> e<sub>k</sub> = (1/λ<sub>k</sub>)e<sub>k</sub> if λ<sub>k</sub> &gt; 0 and 0 if λ<sub>k</sub> = 0:', t => {
      t.to(L, { dg: 1 }, { dur: 1.3 });
      F.say(t, n, 'Hence M(T^{†}, (e_{1}, …, e_{n})) is diagonal with nonnegative diagonal entries, so T^{†} is positive (7.38).');
    });
    s.step('7C.8 (⇐): Suppose T<sup>†</sup> is positive; applying the forward implication just proved to T<sup>†</sup> shows (T<sup>†</sup>)<sup>†</sup> is positive.', t => {
      t.to(L, { cv: 1 }, { dur: 1.1 });
      F.say(t, n, 'By Exercise 6C.23, (T^{†})^{†} = T, so T is positive.');
    });
    s.step('7C.9 Suppose T ∈ L(V) is positive (so T<sup>∗</sup> = T and ⟨Tv, v⟩ ≥ 0 for all v ∈ V) and S is in L(W, V).', t => {
      t.to(L, { eL: 0, eR: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { sa: 1 }, { dur: 0.9 });
      F.say(t, n, 'First check self-adjointness on W via 7.5(c)-(d): (S^{∗} T S)^{∗} = S^{∗} T^{∗} (S^{∗})^{∗} = S^{∗} T S.');
    });
    s.step('7C.9 Next check nonnegativity on any w ∈ W using Definition 7.1 of S<sup>∗</sup>:', t => {
      t.to(L, { vw: 1 }, { dur: 1.2 });
      F.say(t, n, '⟨(S^{∗} T S)w, w⟩_{W} = ⟨T(Sw), (S^{∗})^{∗} w⟩_{V} = ⟨T(Sw), Sw⟩_{V} ≥ 0 (applying positivity of T to Sw).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7C.10-7C.12
  (function () {
    if (!document.getElementById('s-7c10-7c12-two-cycle-restriction-and-powers')) return;
    const s = new Scene('#s-7c10-7c12-two-cycle-restriction-and-powers');
    F.title(s, 'Exercises 7C.10-7C.12: no positive two-cycles, restrictions T|_{U}, and powers T^{k}');
    // 7C.10: the swap R(x, y) = (y, x) has Rv = w, Rw = v for v = (2, 0.5), w = (0.5, 2)
    const PL = plane({ x: 40, y: 80, w: 416, h: 236, xr: [-2.0, 2.7], yr: [-1.75, 2.45], ticks: { x: [1, 2], y: [1, 2] } });
    // 7C.11: T = 2 e_1 e_1^t + 0.5 e_2 e_2^t with e_1 at 30°, U = span(e_1)
    const PU = plane({ x: 500, y: 82, w: 224, h: 166, xr: [-2.1, 2.1], yr: [-1.35, 1.35] });
    const lam = [1.5, 0.6, 0];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7C.10
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 448, 422, { title: '7C.10  Tv = w and Tw = v force v = w', color: K.bad });
        PL.draw(ctx);
        const A = (x, y) => [PL.X(x), PL.Y(y)];
        clipP(ctx, PL, () => seg(ctx, ...A(-1, -1), ...A(2.6, 2.6), C.GREY_C, { width: 1.3, dash: [4, 4] }));
        tx(ctx, 'mirror y = x', A(2.35, 2.45)[0] - 6, A(2.35, 2.45)[1] + 4, { size: 13, color: C.GREY_C, align: 'right' });
        seg(ctx, ...A(2, 0.5), ...A(0.5, 2), C.GREY_B, { width: 1.2, dash: [3, 3] });
        vec(ctx, ...A(0, 0), ...A(1.5, -1.5), K.bad, { width: 2.8 });
        vec(ctx, ...A(0, 0), ...A(2, 0.5), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(0.5, 2), K.w, { width: 3 });
        tx(ctx, 'v', A(2, 0.5)[0] + 8, A(2, 0.5)[1], { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'w = Tv', A(0.5, 2)[0] + 8, A(0.5, 2)[1] - 4, { size: 15, color: K.w, align: 'left' });
        vec(ctx, ...A(0, 0), ...A(-1.5, 1.5), K.bad, { width: 2.8, dash: [6, 4] });
        tx(ctx, 'T(v - w) = -(v - w)', A(-1.5, 1.5)[0] + 4, A(-1.5, 1.5)[1] - 12, { size: 13.5, color: K.bad });
        tx(ctx, 'v - w', A(1.5, -1.5)[0] + 8, A(1.5, -1.5)[1] + 4, { size: 14, color: K.bad, align: 'left' });
        const cx = 248;
        tx(ctx, 'example: T(x, y) = (y, x),  v = (2, 0.5),  w = (0.5, 2)', cx, 336, { size: 13.5, color: K.T });
        fade(ctx, 1 - p.sq, () => {
          tx(ctx, 'T(v - w) = Tv - Tw = w - v', cx, 362, { size: 14.5 });
          tx(ctx, 'v - w = (1.5, -1.5) has eigenvalue -1', cx, 388, { size: 14, color: K.bad });
          tx(ctx, 'positive T has no negative eigenvalue (7.38b)', cx, 412, { size: 14, color: K.s });
          tx(ctx, 'so v - w = 0, that is v = w', cx, 438, { size: 14.5, color: K.s, bold: true });
        });
        // number line of <T(v - w), v - w>
        fade(ctx, p.sq, () => {
          const y = 392, X = u => 248 + u * 32;
          seg(ctx, X(-6), y, X(6), y, C.GREY_C, { width: 1.4 });
          seg(ctx, X(0), y, X(6), y, K.s, { width: 5 });
          seg(ctx, X(-6), y + 8, X(0), y + 8, K.bad, { width: 5 });
          [-2, 0, 2, 4].forEach(u => tx(ctx, String(u), X(u), y + 24, { size: 12.5, font: 'sans', color: C.GREY_C }));
          tx(ctx, '⟨T(v - w), v - w⟩ ≥ 0', X(3), y - 16, { size: 13.5, color: K.s });
          tx(ctx, '= -‖v - w‖^{2} ≤ 0', X(-3), y - 16, { size: 13.5, color: K.bad });
          dot(ctx, X(-4.5), y + 8, K.bad, 5);
          tx(ctx, 'swap: -4.5', X(-4.5), y + 24, { size: 12.5, color: K.bad });
          dot(ctx, X(0), y, K.hi, 6);
          tx(ctx, 'only 0 fits: ‖v - w‖ = 0, v = w', 248, 450, { size: 14.5, color: K.hi, bold: true });
        });
      });
      // ---- 7C.11
      fade(ctx, 0.55 + 0.45 * p.eU, () => {
        panel(ctx, 488, 50, 448, 206, { title: '7C.11  T|_{U} ≥ 0 on an invariant U', color: K.U });
        PU.draw(ctx);
        const A = (x, y) => [PU.X(x), PU.Y(y)];
        const c = Math.cos(30 * DEG), sn = Math.sin(30 * DEG);
        clipP(ctx, PU, () => seg(ctx, ...A(3 * sn, -3 * c), ...A(-3 * sn, 3 * c), C.GREY_C, { width: 1.4, dash: [5, 4] }));
        tx(ctx, 'U^{⊥}', A(-1.05 * sn, 1.05 * c)[0] - 8, A(-1.05 * sn, 1.05 * c)[1], { size: 14, color: C.GREY_B, align: 'right' });
        clipP(ctx, PU, () => seg(ctx, ...A(-3 * c, -3 * sn), ...A(3 * c, 3 * sn), K.U, { width: 3 }));
        tx(ctx, 'U', A(-1.7 * c, -1.7 * sn)[0], A(-1.7 * c, -1.7 * sn)[1] - 16, { size: 15, color: K.U });
        const k = 0.8 * (1 + p.tu);
        vec(ctx, ...A(0, 0), ...A(k * c, k * sn), K.w, { width: 3, u: p.tu > 0.01 ? 1 : 0 });
        vec(ctx, ...A(0, 0), ...A(0.8 * c, 0.8 * sn), K.v, { width: 3.4 });
        tx(ctx, 'u', A(0.5 * c, 0.5 * sn)[0] - 4, A(0.5 * c, 0.5 * sn)[1] - 12, { size: 15, color: K.v });
        fade(ctx, p.tu, () => tx(ctx, 'Tu = 2u', A(1.6 * c, 1.6 * sn)[0] + 8, A(1.6 * c, 1.6 * sn)[1] + 24, { size: 14, color: K.w, align: 'left' }));
        const cx = 832;
        tx(ctx, 'T: eigenvalues 2 on U,', cx, 98, { size: 13.5, color: K.e });
        tx(ctx, '1/2 on U^{⊥}', cx, 118, { size: 13.5, color: K.e });
        tx(ctx, 'T(U) ⊆ U', cx, 146, { size: 14, color: K.U });
        tx(ctx, 'T|_{U} self-adjoint (7B.19b)', cx, 170, { size: 13.5 });
        fade(ctx, 0.3 + 0.7 * p.tu, () => {
          tx(ctx, '⟨(T|_{U})u, u⟩ = ⟨Tu, u⟩', cx, 198, { size: 14 });
          tx(ctx, '= 2‖u‖^{2} ≥ 0', cx, 222, { size: 14.5, color: K.s, bold: true });
        });
      });
      // ---- 7C.12
      fade(ctx, 0.55 + 0.45 * p.eP, () => {
        panel(ctx, 488, 266, 448, 206, { title: '7C.12  T^{k} ≥ 0 for every k ≥ 1', color: K.e });
        const kk = 1 + 2 * p.pw, y0 = 438, sc = 36;
        seg(ctx, 700, y0, 912, y0, C.GREY_C, { width: 1.4 });
        lam.forEach((l, i) => {
          const x = 734 + i * 68, v = Math.pow(l, kk);
          vbar(ctx, x, y0, v, sc, K.e, 36);
          if (l === 0) dot(ctx, x, y0, K.e, 4);
          tx(ctx, fmt(v, 3), x, y0 - v * sc - 12, { size: 13.5, color: K.e });
          tx(ctx, 'λ_{' + (i + 1) + '}^{k}', x, y0 + 16, { size: 13.5, color: C.GREY_B });
        });
        const cx = 592;
        tx(ctx, 'M(T) = diag(1.5, 0.6, 0)', cx, 304, { size: 14, color: K.T });
        tx(ctx, 'in an ONB (7.38c)', cx, 326, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'k = ' + Math.round(kk), cx, 360, { size: 15, color: K.e, bold: true });
        tx(ctx, 'M(T^{k}) = M(T)^{k}', cx, 390, { size: 14, color: K.T });
        tx(ctx, '= diag(λ_{1}^{k}, λ_{2}^{k}, λ_{3}^{k})', cx, 414, { size: 14 });
        fade(ctx, p.pw, () => tx(ctx, 'λ ≥ 0  ⇒  λ^{k} ≥ 0', cx, 446, { size: 14.5, color: K.s, bold: true }));
      });
    }, { eL: 1, eU: 0, eP: 0, sq: 0, tu: 0, pw: 0 });
    const n = F.note(s, 'T(v − w) = Tv − Tw = w − v = −1 · (v − w).');
    s.step('7C.10 Given positive T with Tv = w and Tw = v, subtract the two equations:', t => {
      F.say(t, n, 'T(v − w) = Tv − Tw = w − v = −1 · (v − w).');
    });
    s.step('7C.10 If v − w ≠ 0, then v − w would be an eigenvector of T with eigenvalue −1 &lt; 0, contradicting 7.38(b); hence v = w.', t => {
      t.to(L, { sq: 1 }, { dur: 1.2 });
      F.say(t, n, '(Or without 7.38b: 0 ≤ ⟨T(v-w), v-w⟩ = -‖v − w‖^{2} ≤ 0 ⇒ ‖v − w‖ = 0, so v = w.)');
    });
    s.step('7C.11 Let T be positive and U ≤ V be T-invariant: since T is self-adjoint, Exercise 7B.19(b) shows T|<sub>U</sub> is self-adjoint.', t => {
      t.to(L, { eL: 0, eU: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { tu: 1 }, { dur: 1.1 });
      F.say(t, n, 'And for every u ∈ U, ⟨(T|_{U})u, u⟩ = ⟨Tu, u⟩ ≥ 0 (since T is positive on V), so T|_{U} is positive.');
    });
    s.step('7C.12 Let T ∈ L(V) be positive and k ≥ 1 be a positive integer:', t => {
      t.to(L, { eU: 0, eP: 1 }, { dur: 0.9 });
      F.say(t, n, 'By Theorem 7.38(a ⇒ c), choose an ONB e_{1}, …, e_{n} of V in which M(T) = diag(λ_{1}, …, λ_{n}) with each λ_{j} ≥ 0.');
    });
    s.step('7C.12 By Theorem 3.41 (matrix of a product), M(T<sup>k</sup>) = (M(T))<sup>k</sup> = diag(λ<sub>1</sub><sup>k</sup>, …, λ<sub>n</sub><sup>k</sup>).', t => {
      t.to(L, { pw: 1 }, { dur: 1.6 });
      F.say(t, n, 'Because λ_{j} ≥ 0 implies λ_{j}^{k} ≥ 0 for every k ≥ 1, Theorem 7.38(c ⇒ a) shows T^{k} is positive.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7C.13
  (function () {
    if (!document.getElementById('s-7c13-spectral-shift-sandwich-bounds')) return;
    const s = new Scene('#s-7c13-spectral-shift-sandwich-bounds');
    F.title(s, 'Exercise 7C.13: shifting T by α, with the eigenvalues 27, 9, -15 of Example 7.30');
    const lam = [27, 9, -15];
    const NX = u => 100 + (u + 25) * 12.8, NY = 132;
    const L = F.layer(s, (ctx, p) => {
      const al = p.al;
      // ---- number line of α
      panel(ctx, 24, 50, 912, 150, { color: C.GREY_D });
      tx(ctx, 'T = T^{*},  α ∈ R:  (T - αI)^{*} = T - αI,  (αI - T)^{*} = αI - T', 480, 70, { size: 14.5, color: K.T });
      fade(ctx, p.ga, () => {
        tint(ctx, NX(-25), NY - 22, NX(-15) - NX(-25), 44, K.s, 0.22);
        tx(ctx, 'T - αI ≥ 0', NX(-20), NY - 34, { size: 13.5, color: K.s });
      });
      fade(ctx, p.gb, () => {
        tint(ctx, NX(27), NY - 22, NX(35) - NX(27), 44, K.s, 0.22);
        tx(ctx, 'αI - T ≥ 0', NX(31), NY - 34, { size: 13.5, color: K.s });
      });
      fade(ctx, p.ry, () => {
        tint(ctx, NX(-15), NY - 6, NX(27) - NX(-15), 12, K.hi, 0.35);
        tx(ctx, '⟨Tv, v⟩ for ‖v‖ = 1 lies in [λ_{min}, λ_{max}] = [-15, 27]', NX(6), NY - 34, { size: 13.5, color: K.hi });
      });
      seg(ctx, NX(-25), NY, NX(35), NY, C.GREY_B, { width: 1.6 });
      for (let u = -25; u <= 35; u += 5) seg(ctx, NX(u), NY - 4, NX(u), NY + 4, C.GREY_C, { width: 1.2 });
      for (let u = -20; u <= 30; u += 10) tx(ctx, String(u), NX(u), NY + 16, { size: 12.5, font: 'sans', color: C.GREY_C });
      lam.forEach(l => {
        dot(ctx, NX(l), NY, K.e, 6.5);
        tx(ctx, 'λ = ' + l, NX(l), NY - 16, { size: 13.5, color: K.e });
      });
      // α markers: one α, or in the last step α = λ_min for the left panel and α = λ_max for the right
      const alA = lerp(al, -15, p.ry), alB = lerp(al, 27, p.ry);
      const mark = (u, lab, a) => fade(ctx, a, () => {
        const ax = NX(u);
        ctx.save(); ctx.fillStyle = K.hi; ctx.beginPath(); ctx.moveTo(ax, NY + 26); ctx.lineTo(ax - 7, NY + 38); ctx.lineTo(ax + 7, NY + 38); ctx.closePath(); ctx.fill(); ctx.restore();
        tx(ctx, lab, ax, NY + 52, { size: 14, color: K.hi, bold: true });
      });
      mark(al, 'α = ' + fmt(al, 0), 1 - p.ry);
      mark(alA, 'α = λ_{min}', p.ry);
      mark(alB, 'α = λ_{max}', p.ry);
      // ---- bars
      const drawBars = (x0, sign, title, e, al) => {
        fade(ctx, 0.5 + 0.5 * e, () => {
          panel(ctx, x0, 210, 448, 262, { title, color: K.T });
          const y0 = 336, sc = 1.75;
          seg(ctx, x0 + 40, y0, x0 + 408, y0, C.GREY_C, { width: 1.4 });
          tx(ctx, '0', x0 + 30, y0, { size: 12.5, font: 'sans', color: C.GREY_C, align: 'right' });
          lam.forEach((l, i) => {
            const x = x0 + 110 + i * 114, v = sign * (l - al), col = v >= -1e-9 ? K.s : K.bad;
            vbar(ctx, x, y0, v, sc, col, 44);
            tx(ctx, fmt(v, 0), x, v >= 0 ? y0 - v * sc - 12 : y0 - v * sc + 12, { size: 13.5, color: col });
            tx(ctx, sign > 0 ? l + ' - α' : (l < 0 ? 'α - (' + l + ')' : 'α - ' + l), x, sign * (l - al) >= 0 ? y0 + 16 : y0 - 16, { size: 13, color: C.GREY_B });
          });
          const ok = lam.every(l => sign * (l - al) >= -1e-9);
          tx(ctx, ok ? 'all ≥ 0: positive' : 'a negative eigenvalue: not positive', x0 + 224, 456, { size: 14, color: ok ? K.s : K.bad, bold: ok });
        });
      };
      fade(ctx, p.br, () => {
        drawBars(24, 1, 'M(T - αI) = diag(λ_{k} - α)', p.ea, alA);
        drawBars(488, -1, 'M(αI - T) = -M(T - αI) = diag(α - λ_{k})', p.eb, alB);
      });
      fade(ctx, 1 - p.br, () => {
        panel(ctx, 24, 210, 912, 262, { color: K.e });
        tx(ctx, 'Spectral Theorem: an ONB e_{1}, e_{2}, e_{3} of eigenvectors of T', 480, 260, { size: 15, color: K.e });
        matrix(ctx, 410, 290, [['27', '0', '0'], ['0', '9', '0'], ['0', '0', '-15']], { cw: 46, ch: 32, size: 15.5,
          color: (r, c) => (r === c ? K.e : C.GREY_C) });
        tx(ctx, 'M(T) =', 400, 338, { size: 15, color: K.T, align: 'right' });
        tx(ctx, 'Te_{k} = λ_{k}e_{k},  λ_{k} ∈ R', 480, 420, { size: 14.5, color: K.e });
      });
    }, { al: 0, br: 0, ea: 0, eb: 0, ga: 0, gb: 0, ry: 0 });
    const n = F.note(s, 'By the Spectral Theorem (7.29 / 7.31), pick an ONB e_{1}, …, e_{n} of eigenvectors of T, Te_{k} = λ_{k} e_{k}, λ_{k} ∈ R.');
    s.step('7C.13 Because T is self-adjoint and α ∈ R (so conj(α) = α), both T − α I and α I − T are self-adjoint.', t => {
      F.say(t, n, 'By the Spectral Theorem (7.29 / 7.31), pick an ONB e_{1}, …, e_{n} of eigenvectors of T, Te_{k} = λ_{k} e_{k}, λ_{k} ∈ R.');
    });
    s.step('7C.13 Note {λ<sub>1</sub>, …, λ<sub>n</sub>} is the exact set of all eigenvalues of T', t => {
      t.to(L, { br: 1 }, { dur: 1 });
      F.say(t, n, 'In this ONB, M(T − α I) = diag(λ_{1} − α, …, λ_{n} − α) and M(α I − T) = −M(T − α I).');
    });
    s.step('7C.13(a) By Theorem 7.38(a ⇔ b) (or a ⇔ c), self-adjoint T − α I is positive if and only if every eigenvalue λ<sub>k</sub> − α is nonnegative.', t => {
      t.to(L, { ea: 1, al: -18 }, { dur: 1.6 });
      t.to(L, { ga: 1 }, { dur: 0.8 });
      F.say(t, n, 'λ_{k} − α ≥ 0 for all k ⇔ α ≤ λ_{k} for every eigenvalue λ_{k} of T.');
    });
    s.step('7C.13(b) Similarly, self-adjoint α I − T is positive if and only if every eigenvalue α − λ<sub>k</sub> is nonnegative.', t => {
      t.to(L, { ea: 0, eb: 1, al: 30 }, { dur: 1.8 });
      t.to(L, { gb: 1 }, { dur: 0.8 });
      F.say(t, n, 'α − λ_{k} ≥ 0 for all k ⇔ α ≥ λ_{k} for every eigenvalue λ_{k} of T.');
    });
    s.step('Rayleigh Quotient Takeaway: for any unit vector v (‖v‖=1), λ<sub>min</sub> ≤ ⟨Tv, v⟩ ≤ λ<sub>max</sub>', t => {
      t.to(L, { ry: 1, ea: 1 }, { dur: 1.6 });
      F.say(t, n, 'Because ⟨(T − λ_{min} I)v, v⟩ ≥ 0 gives ⟨Tv, v⟩ ≥ λ_{min}, and ⟨(λ_{max} I − T)v, v⟩ ≥ 0 gives ⟨Tv, v⟩ ≤ λ_{max}.');
    });
    s.done();
  })();
})();
