/* Axler, Linear Algebra Done Right 4e, ch01x4 (Exercises 1C.13-1C.24) - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, fade, clamp } = F;
  // Colour key of the book: vector blue, image teal, scalar green, subspace purple, bad red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, s: C.GREEN, U: C.PURPLE_A, bad: C.RED, hi: C.YELLOW };

  // ---- local helpers ----
  // A plane that remembers its data ranges (for clipping lines through the box).
  function mk(o) { const P = plane(o); P.xr = o.xr; P.yr = o.yr; return P; }
  // The whole line {(px, py) + t (dx, dy)} clipped to the plane's data box.
  function line(ctx, P, px, py, dx, dy, color, o = {}) {
    let t0 = -1e9, t1 = 1e9;
    const sl = (p, d, lo, hi) => {
      if (Math.abs(d) < 1e-12) { if (p < lo || p > hi) { t0 = 1; t1 = 0; } return; }
      let a = (lo - p) / d, b = (hi - p) / d; if (a > b) [a, b] = [b, a];
      t0 = Math.max(t0, a); t1 = Math.min(t1, b);
    };
    sl(px, dx, P.xr[0], P.xr[1]); sl(py, dy, P.yr[0], P.yr[1]);
    if (t0 >= t1) return;
    seg(ctx, P.X(px + t0 * dx), P.Y(py + t0 * dy), P.X(px + t1 * dx), P.Y(py + t1 * dy), color, o);
  }
  // Graph of f on [a, a + u (b - a)], clipped to the plane's box.
  function curve(ctx, P, f, a, b, color, o = {}) {
    const u = o.u ?? 1; if (u <= 0.001) return;
    const n = 160, e = a + (b - a) * u;
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.6; ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    for (let i = 0; i <= n; i++) { const xv = a + (e - a) * i / n, X = P.X(xv), Y = P.Y(f(xv)); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }
    ctx.stroke(); ctx.restore();
  }
  const near = (v, i) => clamp(1 - Math.abs(v - i));   // 1 at phase i, 0 one phase away

  // ---------------------------------------------------------------- Scene 1: 1C.13
  (function () {
    if (!document.getElementById('s-1c13-three-subspace-union-f2')) return;
    const s = new Scene('#s-1c13-three-subspace-union-f2');
    F.title(s, 'Exercise 1C.13: a union of three subspaces, and the counterexample over F_{2}');
    // A sample picture in R^2: U_1 = span(2, 1), U_2 = span(-1, 2), U_3 = span(1, -1).
    const P = mk({ x: 30, y: 52, w: 450, h: 330, xr: [-3, 4.5], yr: [-2, 5], xlab: 'x_{1}', ylab: 'x_{2}', ticks: { x: [-2, 2, 4], y: [-1, 2, 4] } });
    const u = [2, 1], w = [-1, 2], x = [1, 3], y = [3, 4];
    const col = { U1: K.U, U2: K.w, U3: C.PINK };
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the plane picture
      fade(ctx, 1 - 0.55 * p.f2, () => {
        P.draw(ctx);
        line(ctx, P, 0, 0, 2, 1, col.U1, { width: 3 });
        line(ctx, P, 0, 0, -1, 2, col.U2, { width: 3 });
        line(ctx, P, 0, 0, 1, -1, col.U3, { width: 3 });
        tx(ctx, 'U_{1}', P.X(-2.55), P.Y(-1.3) + 20, { size: 15, color: col.U1 });
        tx(ctx, 'U_{2}', P.X(-2.5) + 22, P.Y(4.8), { size: 15, color: col.U2 });
        tx(ctx, 'U_{3}', P.X(1.9) + 22, P.Y(-1.9), { size: 15, color: col.U3 });
        const O = [P.X(0), P.Y(0)];
        // step 2: u on U_1, w on U_2
        fade(ctx, p.uw, () => {
          vec(ctx, ...O, P.X(u[0]), P.Y(u[1]), K.v, { u: p.uw, width: 3.2 });
          vec(ctx, ...O, P.X(w[0]), P.Y(w[1]), K.v, { u: p.uw, width: 3.2 });
          tx(ctx, 'u = (2, 1)', P.X(2) + 6, P.Y(1) + 18, { size: 14, color: K.v, align: 'left' });
          tx(ctx, 'w', P.X(-0.5) + 8, P.Y(1), { size: 14, color: K.v, align: 'left' }); tx(ctx, '(-1, 2)', P.X(-1) - 9, P.Y(2) - 12, { size: 13.5, color: K.v, align: 'right' });
        });
        // step 3: x = u + w and y = 2u + w
        fade(ctx, p.xy, () => {
          vec(ctx, P.X(u[0]), P.Y(u[1]), P.X(x[0]), P.Y(x[1]), K.v, { dash: [5, 4], width: 2, u: p.xy });
          vec(ctx, P.X(u[0]), P.Y(u[1]), P.X(4), P.Y(2), K.v, { dash: [5, 4], width: 2, u: p.xy });
          vec(ctx, P.X(4), P.Y(2), P.X(y[0]), P.Y(y[1]), K.v, { dash: [5, 4], width: 2, u: p.xy });
          tx(ctx, '2u', P.X(4) + 4, P.Y(2) + 16, { size: 14, color: K.v, align: 'left' });
          vec(ctx, ...O, P.X(x[0]), P.Y(x[1]), K.hi, { u: p.xy, width: 2.6 });
          vec(ctx, ...O, P.X(y[0]), P.Y(y[1]), K.hi, { u: p.xy, width: 2.6 });
          dot(ctx, P.X(x[0]), P.Y(x[1]), K.hi, 5); dot(ctx, P.X(y[0]), P.Y(y[1]), K.hi, 5);
          tx(ctx, 'x = u + w = (1, 3)', P.X(1) - 8, P.Y(3) - 14, { size: 14, color: K.hi, align: 'right' });
          tx(ctx, 'y = 2u + w = (3, 4)', P.X(3) + 2, P.Y(4) - 16, { size: 14, color: K.hi, align: 'center' });
        });
        // step 4: x and y lie on w + span(u); their difference is u
        fade(ctx, p.sub, () => {
          line(ctx, P, w[0], w[1], u[0], u[1], C.GREY_B, { dash: [3, 5], width: 1.6 });
          vec(ctx, P.X(x[0]), P.Y(x[1]), P.X(y[0]), P.Y(y[1]), K.bad, { width: 3.4, u: p.sub });
          tx(ctx, 'y - x = u', P.X(1.9) - 4, P.Y(3.45) - 16, { size: 14, color: K.bad, align: 'right' });
          tx(ctx, 'w + span(u)', P.X(-2.9), P.Y(0.25) - 14, { size: 13, color: C.GREY_B, align: 'left' });
        });
      });
      // the sentence under the plane, one per phase
      const lines = [
        ['Three subspaces of R^{2}: the lines U_{1}, U_{2}, U_{3} through 0', C.GREY_A],
        ['u ∈ U_{1} lies off U_{2} ∪ U_{3};   w ∈ U_{2} lies off U_{1} ∪ U_{3}', K.v],
        ['x and y lie in U, but on neither the line U_{1} nor the line U_{2}', K.hi],
        ['x, y ∈ U_{3} would put y - x = u in U_{3}, yet u ∉ U_{3}', K.bad],
        ['Over R or C the argument divides by 2; over F_{2} it cannot', C.ORANGE],
      ];
      lines.forEach(([t, c], i) => fade(ctx, near(p.ph, i), () => tx(ctx, t, 255, 420, { size: 14, font: 'sans', color: c })));
      fade(ctx, near(p.ph, 3), () => tx(ctx, 'so the assumption that U is a subspace must fail', 255, 446, { size: 13.5, font: 'sans', color: C.GREY_B }));
      fade(ctx, near(p.ph, 2), () => tx(ctx, 'U is a subspace, so x, y ∈ U = U_{1} ∪ U_{2} ∪ U_{3}', 255, 446, { size: 13.5, font: 'sans', color: C.GREY_B }));

      // ---- right top: the reduction to Exercise 1C.12
      const rx = 496;
      fade(ctx, 0.55 + 0.45 * p.red, () => {
        panel(ctx, rx, 52, 434, 200, { title: 'Reduction to Exercise 1C.12', color: K.U });
        blob(ctx, 590, 152, 82, 58, col.U3, { fillAlpha: 0.08 }); tx(ctx, 'U_{3}', 590, 108, { size: 15, color: col.U3 });
        blob(ctx, 560, 160, 34, 24, col.U2, { fillAlpha: 0.12 }); tx(ctx, 'U_{2}', 560, 161, { size: 14, color: col.U2 });
        blob(ctx, 624, 162, 30, 22, col.U1, { fillAlpha: 0.12 }); tx(ctx, 'U_{1}', 624, 163, { size: 14, color: col.U1 });
        const tl = [['if U_{1} ⊆ U_{2} ∪ U_{3}, then', C.GREY_A], ['U = U_{2} ∪ U_{3} is a subspace,', C.GREY_A], ['so 1C.12 gives U_{2} ⊆ U_{3}', K.U], ['and U = U_{3} contains all three', K.U]];
        tl.forEach(([t, c], i) => tx(ctx, t, 688, 112 + i * 25, { size: 13.5, font: 'sans', color: c, align: 'left' }));
        fade(ctx, 0.4 + 0.6 * p.uw, () => tx(ctx, 'otherwise no U_{j} lies in the union of the other two', rx + 217, 232, { size: 13.5, font: 'sans', color: K.hi }));
      });
      // ---- right bottom: F_2^2 is the union of its three lines
      fade(ctx, 0.55 + 0.45 * p.f2, () => {
        panel(ctx, rx, 264, 434, 202, { title: 'Over F_{2} = {0, 1}: 1 + 1 = 0', color: C.ORANGE });
        const pt = { '00': [548, 424], '10': [640, 424], '01': [548, 330], '11': [640, 330] };
        [['10', col.U1], ['01', col.U2], ['11', col.U3]].forEach(([k, c]) => seg(ctx, ...pt['00'], ...pt[k], c, { width: 3.5 }));
        for (const k in pt) {
          dot(ctx, ...pt[k], C.WHITE, 6);
          tx(ctx, `(${k[0]}, ${k[1]})`, pt[k][0], pt[k][1] + (k[1] === '0' ? 20 : -16), { size: 13.5 });
        }
        tx(ctx, 'L_{1}', 594, 410, { size: 14, color: col.U1 });
        tx(ctx, 'L_{2}', 530, 378, { size: 14, color: col.U2 });
        tx(ctx, 'L_{3}', 578, 358, { size: 14, color: col.U3 });
        const tl = [
          ['u = (1, 0) ∈ L_{1}', col.U1], ['w = (0, 1) ∈ L_{2}', col.U2], ['u + w = (1, 1) ∈ L_{3}', col.U3],
          ['2u + w = (0, 1) = w ∈ L_{2}', C.ORANGE], ['F_{2}^{2} = L_{1} ∪ L_{2} ∪ L_{3}', K.hi],
        ];
        tl.forEach(([t, c], i) => fade(ctx, i < 3 ? 1 : 0.45 + 0.55 * p.f2, () => tx(ctx, t, 690, 316 + i * 30, { size: 14, color: c, align: 'left' })));
      });
    }, { red: 1, uw: 0, xy: 0, sub: 0, f2: 0, ph: 0 });
    const n = F.note(s, 'Exercise 1C.12 then forces, say, U_{2} ⊆ U_{3}, so U = U_{3} contains both U_{1} and U_{2}.');
    s.step('Assume U = U<sub>1</sub> U U<sub>2</sub> U U<sub>3</sub> is a subspace; if U<sub>1</sub> ⊆ U<sub>2</sub> U U<sub>3</sub> then U = U<sub>2</sub> U U<sub>3</sub>', t => {
      F.say(t, n, 'Exercise 1C.12 then forces, say, U_{2} ⊆ U_{3}, so U = U_{3} contains both U_{1} and U_{2}.');
    });
    s.step('Otherwise none of U<sub>1</sub>, U<sub>2</sub>, U<sub>3</sub> lies in the union of the other two', t => {
      t.to(L, { uw: 1, red: 0, ph: 1 }, { dur: 1 });
      F.say(t, n, 'Pick u ∈ U_{1} ∖ (U_{2} U U_{3}) and pick w ∈ U_{2} ∖ (U_{1} U U_{3}) (so w is not in U_{1}).');
    });
    s.step('Consider two distinct combinations in subspace U: x = u + w and y = 2u + w', t => {
      t.to(L, { xy: 1, ph: 2 }, { dur: 1.2 });
      F.say(t, n, 'Neither lies in U_{1} (else w = x − u or y − 2u in U_{1}); neither lies in U_{2} (else u = x − w or (y − w)/2 in U_{2}).');
    });
    s.step('Hence both x = u + w and y = 2u + w must land in the third subspace U<sub>3</sub>', t => {
      t.to(L, { sub: 1, ph: 3 }, { dur: 1 });
      F.say(t, n, 'Subtracting inside subspace U_{3} gives u = (2u + w) − (u + w) in U_{3}, contradicting the choice of u.');
    });
    s.step('Why it fails over F<sub>2</sub> = {0, 1}: there 2u = (1+1)u = 0, and F<sub>2</sub><sup>2</sup> = {(0,0),(1,0),(0,1),(1,1)}', t => {
      t.to(L, { f2: 1, ph: 4 }, { dur: 1 });
      F.say(t, n, 'F_{2}^{2} = span(1,0) U span(0,1) U span(1,1), three 1D lines, none of which contains the other two.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 1C.14-1C.19
  (function () {
    if (!document.getElementById('s-1c14-1c19-subspace-addition-monoid')) return;
    const s = new Scene('#s-1c14-1c19-subspace-addition-monoid');
    F.title(s, 'Exercises 1C.14-1C.19: the sum U + W in F^{3} and the algebra of subspace addition');
    // oblique projection of R^3: x_1 toward the viewer (down left), x_2 to the right, x_3 up
    const O3 = [226, 276];
    const pr = (a, b, c) => [O3[0] - 28 * a + 46 * b, O3[1] + 18 * a - 30 * c];
    const Q = mk({ x: 520, y: 84, w: 396, h: 226, xr: [-3.4, 3.6], yr: [-1.9, 2.3], grid: true, xlab: 'x_{1}', ylab: 'x_{2}' });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: U, W and the plane U + W = {(x, y, 2x)}
      fade(ctx, 0.55 + 0.45 * p.l, () => {
        panel(ctx, 30, 52, 466, 414, { title: '1C.14: U + W in F^{3}', color: K.v });
        // the plane x_3 = 2 x_1 (u + w for all a, b)
        const cs = [[-1.5, -1.5], [-1.5, 4], [2.5, 4], [2.5, -1.5]].map(([a, b]) => pr(a, b, 2 * a));
        ctx.save(); ctx.beginPath(); cs.forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.closePath();
        ctx.globalAlpha *= 0.05 + 0.07 * p.pl; ctx.fillStyle = K.hi; ctx.fill(); ctx.globalAlpha /= 0.05 + 0.07 * p.pl;
        ctx.strokeStyle = K.hi; ctx.lineWidth = 1.4; ctx.globalAlpha *= 0.3 + 0.5 * p.pl; ctx.stroke(); ctx.restore();
        // axes
        seg(ctx, ...pr(-2, 0, 0), ...pr(3, 0, 0), C.GREY_C, { width: 1.3 }); tx(ctx, 'x_{1}', ...pr(3.25, 0, 0), { size: 14, color: C.GREY_B });
        seg(ctx, ...pr(0, -2, 0), ...pr(0, 5, 0), C.GREY_C, { width: 1.3 }); tx(ctx, 'x_{2}', pr(0, 5, 0)[0] + 14, pr(0, 5, 0)[1], { size: 14, color: C.GREY_B });
        seg(ctx, ...pr(0, 0, -3), ...pr(0, 0, 5.5), C.GREY_C, { width: 1.3 }); tx(ctx, 'x_{3}', pr(0, 0, 5.5)[0] + 16, pr(0, 0, 5.5)[1] + 4, { size: 14, color: C.GREY_B });
        // the lines U = span(1, -1, 2) and W = span(1, 1, 2)
        seg(ctx, ...pr(-1.5, 1.5, -3), ...pr(1.8, -1.8, 3.6), K.U, { width: 3 });
        seg(ctx, ...pr(-1.5, -1.5, -3), ...pr(2.3, 2.3, 4.6), K.w, { width: 3 });
        tx(ctx, 'U = {(x, -x, 2x)}', pr(1.8, -1.8, 3.6)[0] - 4, pr(1.8, -1.8, 3.6)[1] - 14, { size: 14, color: K.U, align: 'left' });
        tx(ctx, 'W = {(x, x, 2x)}', pr(2.3, 2.3, 4.6)[0] + 6, pr(2.3, 2.3, 4.6)[1] - 4, { size: 14, color: K.w, align: 'left' });
        // a = -1, b = 2: (-1, 1, -2) + (2, 2, 4) = (1, 3, 2)
        const o = pr(0, 0, 0), A = pr(-1, 1, -2), B = pr(2, 2, 4), S = pr(1, 3, 2);
        vec(ctx, ...o, ...A, K.U, { width: 2.6 }); vec(ctx, ...o, ...B, K.w, { width: 2.6 });
        vec(ctx, ...A, ...S, K.w, { dash: [5, 4], width: 1.8, u: p.pl }); vec(ctx, ...B, ...S, K.U, { dash: [5, 4], width: 1.8, u: p.pl });
        vec(ctx, ...o, ...S, K.hi, { width: 3, u: p.pl });
        tx(ctx, '(-1, 1, -2)', A[0] + 8, A[1] + 14, { size: 13.5, color: K.U, align: 'left' });
        tx(ctx, '(2, 2, 4)', B[0] - 10, B[1] + 6, { size: 13.5, color: K.w, align: 'right' });
        fade(ctx, p.pl, () => {
          dot(ctx, ...S, K.hi, 4.5);
          tx(ctx, '(1, 3, 2)', S[0] + 10, S[1] + 2, { size: 13.5, color: K.hi, align: 'left' });
          tx(ctx, 'U + W: x_{3} = 2x_{1}', 404, 132, { size: 14.5, color: K.hi });
        });
        // the same sum as coordinate lists
        const yy = 392, cw = 34;
        tx(ctx, 'with a = -1, b = 2:', 48, yy - 12, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
        let xe = slots(ctx, 72, yy, ['-1', '1', '-2'], { color: K.U, cw, ch: 32, gap: 4, size: 14.5 });
        tx(ctx, '+', xe + 13, yy + 17, { size: 17 });
        xe = slots(ctx, xe + 26, yy, ['2', '2', '4'], { color: K.w, cw, ch: 32, gap: 4, size: 14.5 });
        tx(ctx, '=', xe + 13, yy + 17, { size: 17 });
        slots(ctx, xe + 26, yy, ['1', '3', '2'], { color: i => (i === 1 ? C.GREY_B : K.hi), cw, ch: 32, gap: 4, size: 14.5 });
        fade(ctx, p.pl, () => tx(ctx, 'x = a + b = 1,  y = b - a = 3;  a = (x - y)/2,  b = (x + y)/2', 263, 446, { size: 13.5, color: C.GREY_A }));
      });
      // ---- right: the laws of + on subspaces
      fade(ctx, 0.55 + 0.45 * p.r, () => {
        panel(ctx, 508, 52, 422, 414, { title: 'Laws of + on subspaces', color: K.s });
        Q.draw(ctx);
        const O = [Q.X(0), Q.Y(0)];
        // view 0: U + U = U
        fade(ctx, near(p.v, 0), () => {
          line(ctx, Q, 0, 0, 2, 1, K.U, { width: 3 }); tx(ctx, 'U', Q.X(3.3), Q.Y(1.65) + 18, { size: 15, color: K.U });
          vec(ctx, ...O, Q.X(1), Q.Y(0.5), K.v, { width: 3 }); vec(ctx, Q.X(1), Q.Y(0.5), Q.X(2.4), Q.Y(1.2), K.v, { width: 3 });
          tx(ctx, 'u_{1}', Q.X(0.5), Q.Y(0.25) - 16, { size: 14, color: K.v });
          tx(ctx, 'u_{2}', Q.X(1.7), Q.Y(0.85) - 16, { size: 14, color: K.v });
          dot(ctx, Q.X(2.4), Q.Y(1.2), K.hi, 5); tx(ctx, 'u_{1} + u_{2} ∈ U', Q.X(2.4) - 8, Q.Y(1.2) - 18, { size: 14, color: K.hi, align: 'right' });
          tx(ctx, 'u = u + 0', Q.X(-1.4), Q.Y(-0.7) + 22, { size: 14, color: K.v });
        });
        // view 1: u + w = w + u
        fade(ctx, near(p.v, 1), () => {
          line(ctx, Q, 0, 0, 2, 1, K.U, { width: 2.4 }); line(ctx, Q, 0, 0, -1, 2, K.w, { width: 2.4 });
          tx(ctx, 'U', Q.X(3.3), Q.Y(1.65) + 18, { size: 15, color: K.U }); tx(ctx, 'W', Q.X(-1.05) - 14, Q.Y(2.1), { size: 15, color: K.w });
          vec(ctx, ...O, Q.X(1.6), Q.Y(0.8), K.U, { width: 2.6 }); vec(ctx, ...O, Q.X(-0.6), Q.Y(1.2), K.w, { width: 2.6 });
          vec(ctx, Q.X(1.6), Q.Y(0.8), Q.X(1), Q.Y(2), K.w, { dash: [5, 4], width: 1.8 });
          vec(ctx, Q.X(-0.6), Q.Y(1.2), Q.X(1), Q.Y(2), K.U, { dash: [5, 4], width: 1.8 });
          vec(ctx, ...O, Q.X(1), Q.Y(2), K.hi, { width: 2.8 });
          tx(ctx, 'u', Q.X(0.9), Q.Y(0.45) + 16, { size: 14, color: K.U }); tx(ctx, 'w', Q.X(-0.4) - 12, Q.Y(0.6), { size: 14, color: K.w });
          tx(ctx, 'u + w = w + u', Q.X(1) + 10, Q.Y(2) + 4, { size: 14, color: K.hi, align: 'left' });
        });
        // view 2: U + {0} = U and U ⊆ U + W
        fade(ctx, near(p.v, 2), () => {
          line(ctx, Q, 0, 0, 2, 1, K.U, { width: 3 }); tx(ctx, 'U = U + {0}', Q.X(2.0), Q.Y(1.0) + 24, { size: 14, color: K.U, align: 'left' });
          dot(ctx, ...O, K.hi, 6.5); tx(ctx, '{0}', Q.X(0) - 10, Q.Y(0) + 18, { size: 14, color: K.hi, align: 'right' });
          tx(ctx, 'U ⊆ U + W, so U + W = {0} forces U = {0}', Q.X(0.1), Q.Y(-1.45), { size: 13.5, color: C.GREY_A });
        });
        // view 3: V_1 + U = V_2 + U = R^2 with V_1 ≠ V_2
        fade(ctx, near(p.v, 3), () => {
          ctx.save(); ctx.globalAlpha *= 0.16; ctx.fillStyle = K.U; ctx.fillRect(Q.x, Q.y, Q.w, Q.h); ctx.restore();
          line(ctx, Q, 0, 0, 1, 0, K.v, { width: 4 });
          dot(ctx, ...O, K.bad, 7);
          tx(ctx, 'U = R^{2} (shaded)', Q.X(-3.2), Q.Y(1.9), { size: 14, color: K.U, align: 'left' });
          tx(ctx, 'V_{2} = {(x, 0)}', Q.X(3.4), Q.Y(0) + 22, { size: 14, color: K.v, align: 'right' });
          tx(ctx, 'V_{1} = {(0, 0)}', Q.X(0) - 10, Q.Y(0) + 22, { size: 14, color: K.bad, align: 'right' });
          tx(ctx, 'V_{1} + U = R^{2} = V_{2} + U', Q.X(0.1), Q.Y(-1.45), { size: 14, color: K.hi });
        });
        const laws = [
          ['1C.15', 'U + U = U'],
          ['1C.16-17', 'U + W = W + U,  (V_{1} + V_{2}) + V_{3} = V_{1} + (V_{2} + V_{3})'],
          ['1C.18', 'U + {0} = U;  only U = {0} has an additive inverse'],
          ['1C.19', 'V_{1} + U = V_{2} + U does not give V_{1} = V_{2}'],
        ];
        laws.forEach(([a, t], i) => fade(ctx, 0.35 + 0.65 * near(p.v, i), () => {
          const c = i === 3 ? K.bad : C.GREY_A;
          tx(ctx, a, 524, 342 + i * 32, { size: 13.5, font: 'sans', color: K.s, align: 'left' });
          tx(ctx, t, 596, 342 + i * 32, { size: 14, color: c, align: 'left' });
        }));
      });
    }, { l: 1, pl: 0, r: 0, v: 0 });
    const n = F.note(s, 'Recovers a = (x-y)/2, b = (x+y)/2 → U + W = {(x, y, 2x) : x, y ∈ F} (3rd coord = 2 · 1st).');
    s.step('1C.14: (a,−a,2a) + (b,b,2b) = (a+b, b-a, 2(a+b)); let x = a+b and y = b-a.', t => {
      t.set(L, { pl: 0 }); t.to(L, { pl: 1 }, { dur: 1.2 });
      F.say(t, n, 'Recovers a = (x-y)/2, b = (x+y)/2 → U + W = {(x, y, 2x) : x, y ∈ F} (3rd coord = 2 · 1st).');
    });
    s.step('1C.15 Idempotence: U + U = U because u<sub>1</sub> + u<sub>2</sub> ∈ U (closure) and u = u + 0 ∈ U + U', t => {
      t.to(L, { l: 0, r: 1 }, { dur: 0.8 });
      F.say(t, n, 'Sharply unlike arithmetic on numbers: subspaces form a semilattice under +.');
    });
    s.step('1C.16-17: U + W = W + U (since u + w = w + u ∈ V) and (V<sub>1</sub> + V<sub>2</sub>) + V<sub>3</sub> = V<sub>1</sub> + (V<sub>2</sub> + V<sub>3</sub>)', t => {
      t.to(L, { v: 1 }, { dur: 0.9 });
      F.say(t, n, 'Follow directly from commutativity and associativity of vector addition in V.');
    });
    s.step('1C.18 Identity & Inverses: {0} is the unique additive identity (U + {0} = U)', t => {
      t.to(L, { v: 2 }, { dur: 0.9 });
      F.say(t, n, 'Since U ⊆ U + W always, U + W = {0} forces U ⊆ {0} → only U = {0} has an additive inverse.');
    });
    s.step('1C.19 Cancellation V<sub>1</sub> + U = V<sub>2</sub> + U ⇒ V<sub>1</sub> = V<sub>2</sub> is false', t => {
      t.to(L, { v: 3 }, { dur: 0.9 });
      F.say(t, n, 'Take V = R^{2}, U = R^{2}, V_{1} = {(0,0)}, V_{2} = {(x,0)}: both V_{1} + U and V_{2} + U equal R^{2}, yet V_{1} ≠ V_{2}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 1C.20-1C.22
  (function () {
    if (!document.getElementById('s-1c20-1c22-direct-complements-f4-f5')) return;
    const s = new Scene('#s-1c20-1c22-direct-complements-f4-f5');
    F.title(s, 'Exercises 1C.20-1C.22: complements read off from the coordinate slots');
    const W1c = K.s, W2c = C.ORANGE, W3c = C.PINK;
    const row = (ctx, x, y, label, vals, o) => {
      tx(ctx, label, x - 10, y + 18, { size: 14.5, color: o.lc || o.color, align: 'right', font: o.font || 'math' });
      return slots(ctx, x, y, vals, Object.assign({ ch: 34, size: 15 }, o));
    };
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 1C.20 in F^4
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 30, 52, 440, 414, { title: '1C.20: F^{4} = U ⊕ W', color: K.v });
        const x0 = 124, cw = 50, gap = 8, cx = i => x0 + i * (cw + gap) + cw / 2;
        for (let i = 0; i < 4; i++) tx(ctx, String(i + 1), cx(i), 92, { size: 13, font: 'sans', color: C.GREY_C });
        bow(ctx, cx(0), 110, cx(1), 110, K.U, { bend: -14, head: 7, width: 1.6 });
        bow(ctx, cx(2), 110, cx(3), 110, K.U, { bend: -14, head: 7, width: 1.6 });
        row(ctx, x0, 116, 'U', ['x', 'x', 'y', 'y'], { color: K.U, cw, gap, textColor: i => (i % 2 ? C.GREY_B : C.WHITE) });
        row(ctx, x0, 170, 'W', ['a', '0', 'b', '0'], { color: K.w, cw, gap, fill: i => (i % 2 ? null : K.hi), textColor: i => (i % 2 ? C.GREY_C : K.hi) });
        tx(ctx, 'copies of 1, 3', 360, 133, { size: 13, font: 'sans', color: K.U, align: 'left' });
        tx(ctx, 'free in 1, 3', 360, 187, { size: 13, font: 'sans', color: K.w, align: 'left' });
        // phase 0: the idea; phase 1: a worked decomposition
        fade(ctx, 1 - p.ea, () => {
          tx(ctx, 'U is pinned down by its slots 2 and 4;', 245, 262, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'W supplies the remaining slots 1 and 3.', 245, 288, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'dim U + dim W = 2 + 2 = 4', 245, 340, { size: 14.5, color: K.s });
        });
        fade(ctx, p.ea, () => {
          row(ctx, x0, 236, 'z', ['5', '2', '-1', '3'], { color: K.v, cw, gap });
          row(ctx, x0, 284, '= U-part', ['2', '2', '3', '3'], { color: K.U, cw, gap, font: 'sans' });
          row(ctx, x0, 332, '+ W-part', ['3', '0', '-4', '0'], { color: K.w, cw, gap, font: 'sans' });
          tx(ctx, '(z_{2}, z_{2}, z_{4}, z_{4})', 360, 301, { size: 13, color: K.U, align: 'left' });
          tx(ctx, '(z_{1} - z_{2}, 0,', 360, 342, { size: 13, color: K.w, align: 'left' });
          tx(ctx, 'z_{3} - z_{4}, 0)', 372, 362, { size: 13, color: K.w, align: 'left' });
          tx(ctx, 'U ∩ W: slot 2 gives x = 0, slot 4 gives y = 0', 245, 408, { size: 13.5, color: K.hi });
          tx(ctx, 'so U ∩ W = {0} and F^{4} = U ⊕ W', 245, 434, { size: 13.5, color: K.hi });
        });
      });
      // ---- right: 1C.21 and 1C.22 in F^5
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 486, 52, 444, 414, { title: '1C.21-1C.22: F^{5} = U ⊕ W', color: K.U });
        const x0 = 586, cw = 56, gap = 6, cx = i => x0 + i * (cw + gap) + cw / 2;
        for (let i = 0; i < 5; i++) tx(ctx, String(i + 1), cx(i), 92, { size: 13, font: 'sans', color: C.GREY_C });
        row(ctx, x0, 116, 'U', ['x', 'y', 'x+y', 'x-y', '2x'], { color: K.U, cw, gap, fill: i => (i < 2 ? K.hi : null), textColor: i => (i < 2 ? K.hi : C.GREY_B) });
        fade(ctx, p.w, () => {
          const wc = i => (i < 2 ? C.GREY_C : p.sp > 0.5 ? [W1c, W2c, W3c][i - 2] : K.w);
          row(ctx, x0, 170, 'W', ['0', '0', 'a', 'b', 'c'], { color: K.w, cw, gap, textColor: wc, lc: K.w });
        });
        // phase 0: the free slots; phase 1: a worked decomposition; phase 2: the split of W
        fade(ctx, near(p.ex, 0) * (1 - p.w), () => {
          tx(ctx, 'slots 1 and 2 are free: x and y can be anything', 703, 262, { size: 14, font: 'sans', color: K.hi });
          tx(ctx, 'slots 3, 4, 5 are then fixed by x and y', 703, 288, { size: 14, font: 'sans', color: C.GREY_A });
        });
        fade(ctx, p.w * near(p.ex, 0), () => {
          tx(ctx, 'W fills exactly the slots that U does not choose freely', 703, 262, { size: 14, font: 'sans', color: K.w });
          tx(ctx, 'dim U + dim W = 2 + 3 = 5', 703, 300, { size: 14.5, color: K.s });
        });
        fade(ctx, near(p.ex, 1), () => {
          row(ctx, x0, 236, 'z', ['1', '2', '4', '0', '5'], { color: K.v, cw, gap });
          row(ctx, x0, 284, '= U-part', ['1', '2', '3', '-1', '2'], { color: K.U, cw, gap, font: 'sans' });
          row(ctx, x0, 332, '+ W-part', ['0', '0', '1', '1', '3'], { color: K.w, cw, gap, font: 'sans' });
          tx(ctx, 'U ∩ W: slots 1, 2 give x = y = 0,', 703, 408, { size: 13.5, color: K.hi });
          tx(ctx, 'so the whole U-vector (x, y, x+y, x-y, 2x) is 0', 703, 434, { size: 13.5, color: K.hi });
        });
        fade(ctx, near(p.ex, 2), () => {
          row(ctx, x0, 236, 'W_{1}', ['0', '0', 'a', '0', '0'], { color: W1c, cw, gap, textColor: i => (i === 2 ? W1c : C.GREY_C) });
          row(ctx, x0, 284, 'W_{2}', ['0', '0', '0', 'b', '0'], { color: W2c, cw, gap, textColor: i => (i === 3 ? W2c : C.GREY_C) });
          row(ctx, x0, 332, 'W_{3}', ['0', '0', '0', '0', 'c'], { color: W3c, cw, gap, textColor: i => (i === 4 ? W3c : C.GREY_C) });
          tx(ctx, '(x, y, x+y+a, x-y+b, 2x+c) = 0', 703, 400, { size: 14.5, color: K.hi });
          tx(ctx, '⇒ x = y = 0  ⇒  a = b = c = 0', 703, 428, { size: 14.5, color: K.hi });
        });
      });
    }, { a: 1, b: 0, ea: 0, ex: 0, w: 0, sp: 0 });
    const n = F.note(s, '1C.20: U = {(x, x, y, y)} determines coords 2 & 4 from x, y → pick W = {(a, 0, b, 0) : a, b ∈ F}.');
    s.step("General strategy: identify the 'free parameter' slots of U and put complement coords in W", t => {
      F.say(t, n, '1C.20: U = {(x, x, y, y)} determines coords 2 & 4 from x, y → pick W = {(a, 0, b, 0) : a, b ∈ F}.');
    });
    s.step('1C.20 Proof: any (z<sub>1</sub>,z<sub>2</sub>,z<sub>3</sub>,z<sub>4</sub>) = (z<sub>2</sub>, z<sub>2</sub>, z<sub>4</sub>, z<sub>4</sub>) + (z<sub>1</sub> − z<sub>2</sub>, 0, z<sub>3</sub> − z<sub>4</sub>, 0)', t => {
      t.to(L, { ea: 1 }, { dur: 0.9 });
      F.say(t, n, 'And U ∩ W: (x,x,y,y) = (a,0,b,0) forces x = 0, y = 0 → U ∩ W = {0} → F^{4} = U ⊕ W.');
    });
    s.step('1C.21: U = {(x, y, x+y, x-y, 2x)} has free parameters (x, y) in slots 1 & 2', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 }); t.then(0.1); t.to(L, { w: 1 }, { dur: 0.8 });
      F.say(t, n, 'Choose W = {(0, 0, a, b, c) : a, b, c ∈ F} (vectors whose first two coordinates are 0).');
    });
    s.step('1C.21 Proof: (z<sub>1</sub>, …, z<sub>5</sub>) = (z<sub>1</sub>, z<sub>2</sub>, z<sub>1</sub>+z<sub>2</sub>, z<sub>1</sub>−z<sub>2</sub>, 2z<sub>1</sub>) + (0, 0, z<sub>3</sub>−z<sub>1</sub>−z<sub>2</sub>, z<sub>4</sub>−z<sub>1</sub>+z<sub>2</sub>, z<sub>5</sub>−2z<sub>1</sub>)', t => {
      t.to(L, { ex: 1 }, { dur: 0.9 });
      F.say(t, n, 'And U ∩ W forces slots 1 & 2 to be x = 0, y = 0 → the entire U-vector is 0, so U ∩ W = {0}.');
    });
    s.step('1C.22 Split W into three nonzero 1D coordinate axes: W<sub>1</sub>={(0,0,a,0,0)}, W<sub>2</sub>={(0,0,0,b,0)}, W<sub>3</sub>={(0,0,0,0,c)}', t => {
      t.to(L, { ex: 2, sp: 1 }, { dur: 0.9 });
      F.say(t, n, 'Zero test (1.45): (x, y, x+y+a, x-y+b, 2x+c) = 0 ⇒ x=0, y=0 ⇒ a=0, b=0, c=0, so the sum is direct.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 1C.23
  (function () {
    if (!document.getElementById('s-1c23-nonunique-direct-complements')) return;
    const s = new Scene('#s-1c23-nonunique-direct-complements');
    F.title(s, 'Exercise 1C.23: one subspace U of F^{2}, two different direct-sum complements');
    const P = mk({ x: 30, y: 56, w: 530, h: 410, xr: [-2.5, 4.5], yr: [-1.5, 3.5], ticks: { x: [-2, -1, 1, 2, 3, 4], y: [-1, 3] } });
    const L = F.layer(s, (ctx, p) => {
      P.draw(ctx);
      const O = [P.X(0), P.Y(0)];
      // step 4: other complements, dashed
      fade(ctx, p.many, () => {
        [[1, -1], [1, 2.5], [-1, 3], [2, 1], [3, -1]].forEach(([a, b]) => line(ctx, P, 0, 0, a, b, C.GREY_B, { dash: [4, 6], width: 1.4 }));
      });
      // U: the horizontal axis
      line(ctx, P, 0, 0, 1, 0, K.U, { width: 4.5 });
      tx(ctx, 'U', P.X(4.35), P.Y(0) - 16, { size: 17, color: K.U });
      // V_1: vertical axis
      fade(ctx, p.v1 * (1 - 0.4 * p.v2 * (1 - p.perp)), () => {
        line(ctx, P, 0, 0, 0, 1, K.v, { width: 3.2 });
        tx(ctx, 'V_{1}', P.X(0) + 22, P.Y(3.35), { size: 16, color: K.v });
      });
      // V_2: the diagonal
      fade(ctx, p.v2 * (1 - 0.5 * p.perp), () => {
        line(ctx, P, 0, 0, 1, 1, K.w, { width: 3.2 });
        tx(ctx, 'V_{2}', P.X(3.3) + 24, P.Y(3.3), { size: 16, color: K.w });
      });
      // the vector (3, 2)
      dot(ctx, P.X(3), P.Y(2), C.WHITE, 5.5);
      tx(ctx, '(3, 2)', P.X(3) + 10, P.Y(2) - 12, { size: 14.5, color: C.WHITE, align: 'left' });
      fade(ctx, p.d1 * (1 - 0.6 * p.d2), () => {
        vec(ctx, ...O, P.X(0), P.Y(2), K.v, { width: 3, u: p.d1 });
        vec(ctx, P.X(0), P.Y(2), P.X(3), P.Y(2), K.U, { width: 3, u: p.d1, dash: [6, 4] });
        tx(ctx, '(0, 2)', P.X(0) - 8, P.Y(2), { size: 14, color: K.v, align: 'right' });
        tx(ctx, '(3, 0)', P.X(1.15), P.Y(2) + 20, { size: 14, color: K.U });
      });
      fade(ctx, p.d2 * (1 - 0.6 * p.perp), () => {
        vec(ctx, ...O, P.X(2), P.Y(2), K.w, { width: 3, u: p.d2 });
        vec(ctx, P.X(2), P.Y(2), P.X(3), P.Y(2), K.U, { width: 3, u: p.d2, dash: [6, 4] });
        tx(ctx, '(2, 2)', P.X(2) - 10, P.Y(2) - 10, { size: 14, color: K.w, align: 'right' });
        tx(ctx, '(1, 0)', P.X(2.5), P.Y(2) + 20, { size: 14, color: K.U });
      });
      // step 4: (1, 1) on V_2 but not on V_1
      fade(ctx, p.cmp, () => {
        dot(ctx, P.X(1), P.Y(1), K.hi, 7);
        tx(ctx, '(1, 1) ∈ V_{2}', P.X(1) + 12, P.Y(1) + 8, { size: 14.5, color: K.hi, align: 'left' });
        seg(ctx, P.X(1), P.Y(1), P.X(0), P.Y(1), K.bad, { dash: [3, 4], width: 1.6 });
        dot(ctx, P.X(0), P.Y(1), K.bad, 5, { hollow: true });
      });
      // step 5: the right angle that only an inner product can see
      fade(ctx, p.perp, () => {
        const r = 22;
        ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.moveTo(O[0] + r, O[1]); ctx.lineTo(O[0] + r, O[1] - r); ctx.lineTo(O[0], O[1] - r); ctx.stroke(); ctx.restore();
        tx(ctx, 'U^{⊥} = V_{1}', P.X(0.95), P.Y(0.22), { size: 15, color: K.s, align: 'left' });
      });
      // ---- right: the bookkeeping
      const rx = 576;
      panel(ctx, rx, 56, 354, 410, { title: 'Two complements of U in F^{2}', color: K.U });
      const T = (t, y, c, a, sz, font) => fade(ctx, a, () => tx(ctx, t, rx + 177, y, { size: sz || 14.5, color: c, font: font || 'math' }));
      T('U = {(x, 0) : x ∈ F}', 104, K.U, 1);
      T('V_{1} = {(0, y) : y ∈ F}', 130, K.v, 0.3 + 0.7 * p.v1);
      T('V_{2} = {(y, y) : y ∈ F}', 156, K.w, 0.3 + 0.7 * p.v2);
      const hl = (k, on) => (0.55 + 0.45 * on) * k;
      T('(a, b) = (0, b) + (a, 0)', 202, K.v, hl(p.d1, 1 - p.d2));
      T('V_{1} ∩ U = {(0, 0)},  F^{2} = V_{1} ⊕ U', 226, K.v, hl(p.d1, 1 - p.d2), 13.5);
      T('(a, b) = (b, b) + (a - b, 0)', 270, K.w, hl(p.d2, 1 - p.cmp));
      T('V_{2} ∩ U = {(0, 0)},  F^{2} = V_{2} ⊕ U', 294, K.w, hl(p.d2, 1 - p.cmp), 13.5);
      T('(1, 1) ∈ V_{2} but (1, 1) ∉ V_{1}', 338, K.hi, hl(p.cmp, 1 - p.perp));
      T('so V_{1} ≠ V_{2}, though both complement U', 362, K.hi, hl(p.cmp, 1 - p.perp), 13.5, 'sans');
      T('every other line through 0 is one too', 386, C.GREY_B, hl(p.many, 1 - p.perp), 13.5, 'sans');
      T('with the dot product (Chapter 6),', 420, K.s, p.perp, 13.5, 'sans');
      T('only V_{1} = U^{⊥} is orthogonal to U', 444, K.s, p.perp, 13.5, 'sans');
    }, { v1: 0, v2: 0, d1: 0, d2: 0, cmp: 0, many: 0, perp: 0 });
    const n = F.note(s, 'Fix U = {(x, 0) : x ∈ F} (the horizontal axis in F^{2}).');
    s.step("1C.23 Hint: test conjecture 'V = V<sub>1</sub> ⊕ U and V = V<sub>2</sub> ⊕ U ⇒ V<sub>1</sub> = V<sub>2</sub>' in V = F<sup>2</sup>", t => {
      F.say(t, n, 'Fix U = {(x, 0) : x ∈ F} (the horizontal axis in F^{2}).');
    });
    s.step('First complement: let V<sub>1</sub> = {(0, y) : y ∈ F} (vertical axis)', t => {
      t.to(L, { v1: 1 }, { dur: 0.7 }); t.then(); t.to(L, { d1: 1 }, { dur: 0.9 });
      F.say(t, n, 'Every (a, b) = (0, b) + (a, 0) in V_{1} + U, and V_{1} ∩ U = {(0, 0)} → F^{2} = V_{1} ⊕ U.');
    });
    s.step('Second complement: let V<sub>2</sub> = {(y, y) : y ∈ F} (45-degree diagonal line)', t => {
      t.to(L, { v2: 1 }, { dur: 0.7 }); t.then(); t.to(L, { d2: 1 }, { dur: 0.9 });
      F.say(t, n, 'Every (a, b) = (b, b) + (a − b, 0) in V_{2} + U, and V_{2} ∩ U = {(0, 0)} → F^{2} = V_{2} ⊕ U.');
    });
    s.step('Compare V<sub>1</sub> and V<sub>2</sub>: (1, 1) lies in V<sub>2</sub> yet not in V<sub>1</sub>, so V<sub>1</sub> ≠ V<sub>2</sub>', t => {
      t.to(L, { cmp: 1 }, { dur: 0.7 }); t.then(); t.to(L, { many: 1 }, { dur: 0.8 });
      F.say(t, n, 'In fact, any line through (0, 0) other than U itself is a valid direct-sum complement of U in F^{2}.');
    });
    s.step('Looking ahead to Chapter 6: unique orthogonal complement U<sup>⊥</sup> requires an inner product', t => {
      t.to(L, { perp: 1, many: 0.35 }, { dur: 0.9 });
      F.say(t, n, 'Pure vector-space structure without an inner product cannot single out one preferred complement of U.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 1C.24
  (function () {
    if (!document.getElementById('s-1c24-even-odd-direct-sum')) return;
    const s = new Scene('#s-1c24-even-odd-direct-sum');
    F.title(s, 'Exercise 1C.24: every f : R → R splits uniquely into an even part and an odd part');
    const P = mk({ x: 30, y: 56, w: 490, h: 410, xr: [-2.4, 2.4], yr: [-4.2, 7.8], equal: false, xlab: 'x', ticks: { x: [-2, -1, 1, 2], y: [-2, 4, 6] } });
    const A = mk({ x: 556, y: 92, w: 172, h: 120, xr: [-2, 2], yr: [-1.6, 2.6], equal: false, grid: false });
    const B = mk({ x: 746, y: 92, w: 172, h: 120, xr: [-2, 2], yr: [-1.7, 1.7], equal: false, grid: false });
    const G = mk({ x: 556, y: 308, w: 210, h: 146, xr: [-2, 2], yr: [-1.6, 1.6], equal: false, grid: false });
    const fe = Math.cosh, fo = Math.sinh, f = Math.exp;
    const ge = v => v * v - 1, go = v => (v * v * v - 3 * v) / 2;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: f = e^x, its mirror f(-x), and the parts f_e, f_o
      fade(ctx, 0.55 + 0.45 * p.l, () => {
        P.draw(ctx);
        curve(ctx, P, f, -2.4, 2.4, K.v, { width: 3 });
        tx(ctx, p.nm > 0.5 ? 'e^{x}' : 'f(x) = e^{x}', P.X(2.05) - 8, P.Y(7.6), { size: 15, color: K.v, align: 'right' });
        fade(ctx, p.mir * (1 - 0.6 * p.nm), () => {
          curve(ctx, P, v => f(-v), -2.4, 2.4, C.GREY_B, { width: 2, dash: [6, 5], u: clamp(p.mir * 2.5) });
          tx(ctx, 'f(-x)', P.X(-2.05) + 8, P.Y(7.6), { size: 14.5, color: C.GREY_B, align: 'left' });
        });
        fade(ctx, p.parts, () => {
          curve(ctx, P, fe, -2.4, 2.4, K.U, { width: 3, u: p.parts });
          curve(ctx, P, fo, -2.4, 2.4, K.w, { width: 3, u: p.parts });
          tx(ctx, p.nm > 0.5 ? 'f_{e} = cosh' : 'f_{e}', P.X(-1.85) + 6, P.Y(fe(-1.85)) + 2, { size: 15, color: K.U, align: 'left' });
          tx(ctx, p.nm > 0.5 ? 'f_{o} = sinh' : 'f_{o}', P.X(-1.75) + 10, P.Y(fo(-1.75)) + 4, { size: 15, color: K.w, align: 'left' });
        });
        // parity checks at x = ±1.2 and the stacked sum at x = 1.8
        fade(ctx, p.par, () => {
          const a = 1.2, he = fe(a), ho = fo(a);
          seg(ctx, P.X(-a), P.Y(he), P.X(a), P.Y(he), K.U, { dash: [4, 4], width: 1.8 });
          dot(ctx, P.X(-a), P.Y(he), K.U, 5.5); dot(ctx, P.X(a), P.Y(he), K.U, 5.5);
          tx(ctx, 'f_{e}(-1.2) = f_{e}(1.2) = 1.81', P.X(0), P.Y(he) - 14, { size: 13.5, color: K.U });
          seg(ctx, P.X(-a), P.Y(-ho), P.X(a), P.Y(ho), K.w, { dash: [4, 4], width: 1.8 });
          dot(ctx, P.X(-a), P.Y(-ho), K.w, 5.5); dot(ctx, P.X(a), P.Y(ho), K.w, 5.5);
          tx(ctx, 'f_{o}(-1.2) = -f_{o}(1.2) = -1.51', P.X(-0.15), P.Y(-ho) + 26, { size: 13.5, color: K.w });
          const b = 1.8, x1 = P.X(b);
          seg(ctx, x1 - 3, P.Y(0), x1 - 3, P.Y(fe(b)), K.U, { width: 5 });
          seg(ctx, x1 + 3, P.Y(fe(b)), x1 + 3, P.Y(fe(b) + fo(b)), K.w, { width: 5 });
          dot(ctx, x1, P.Y(f(b)), K.hi, 5.5);
          tx(ctx, 'f_{e} + f_{o} = f', x1 + 10, P.Y(f(b)) + 4, { size: 13.5, color: K.hi, align: 'left' });
        });
        fade(ctx, p.nm, () => tx(ctx, 'e^{x} = cosh x + sinh x', P.X(-0.9), P.Y(6.6), { size: 15.5, color: K.hi }));
      });
      // ---- right top: V_e and V_o are subspaces
      fade(ctx, 0.55 + 0.45 * p.r1, () => {
        panel(ctx, 540, 52, 390, 210, { title: 'V_{e} and V_{o} are subspaces', color: K.U });
        for (const [M, g, c] of [[A, ge, K.U], [B, go, K.w]]) {
          M.draw(ctx);
          curve(ctx, M, g, -2, 2, c, { width: 2.6 });
          seg(ctx, M.X(-2), M.Y(0), M.X(2), M.Y(0), K.hi, { width: 3.2 * p.r1 + 0.01 });
        }
        // the mirror pairs that define each subspace, at x = ±1.5
        seg(ctx, A.X(-1.5), A.Y(ge(1.5)), A.X(1.5), A.Y(ge(1.5)), K.U, { dash: [3, 4], width: 1.4 });
        dot(ctx, A.X(-1.5), A.Y(ge(1.5)), K.U, 4); dot(ctx, A.X(1.5), A.Y(ge(1.5)), K.U, 4);
        seg(ctx, B.X(-1.5), B.Y(go(-1.5)), B.X(1.5), B.Y(go(1.5)), K.w, { dash: [3, 4], width: 1.4 });
        dot(ctx, B.X(-1.5), B.Y(go(-1.5)), K.w, 4); dot(ctx, B.X(1.5), B.Y(go(1.5)), K.w, 4);
        tx(ctx, 'x^{2} - 1', A.X(0.15), A.Y(2.3), { size: 13.5, color: K.U, align: 'left' });
        tx(ctx, '(x^{3} - 3x)/2', B.X(0.3), B.Y(1.45), { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, 'V_{e}: f(-x) = f(x)', 642, 230, { size: 14, color: K.U });
        tx(ctx, 'V_{o}: f(-x) = -f(x)', 832, 230, { size: 14, color: K.w });
        fade(ctx, 0.5 + 0.5 * p.r1, () => tx(ctx, 'the zero function (yellow) lies in both', 735, 252, { size: 13, font: 'sans', color: K.hi }));
      });
      // ---- right bottom: V_e ∩ V_o = {0}
      fade(ctx, 0.55 + 0.45 * p.r2, () => {
        panel(ctx, 540, 274, 390, 192, { title: 'g ∈ V_{e} ∩ V_{o}', color: K.s });
        G.draw(ctx);
        const a = 1.2, h = p.h;
        seg(ctx, G.X(a), G.Y(0), G.X(a), G.Y(h), K.hi, { width: 2, dash: [3, 3] });
        dot(ctx, G.X(a), G.Y(h), K.hi, 6); tx(ctx, 'g(x_{0})', G.X(a) + 10, G.Y(h) - 10, { size: 13.5, color: K.hi, align: 'left' });
        fade(ctx, p.r2 * clamp(h * 3), () => {
          bow(ctx, G.X(a) - 8, G.Y(h) - 2, G.X(-a) + 8, G.Y(h) - 2, K.U, { bend: -18 * Math.max(h, 0.05), head: 7, width: 1.8 });
          bow(ctx, G.X(a) - 6, G.Y(h) + 6, G.X(-a) + 6, G.Y(-h) - 6, K.w, { bend: 0, head: 7, width: 1.8, dash: [4, 3] });
          dot(ctx, G.X(-a), G.Y(h), K.U, 6); dot(ctx, G.X(-a), G.Y(-h), K.w, 6);
          tx(ctx, 'even', G.X(-a) - 10, G.Y(h), { size: 13, font: 'sans', color: K.U, align: 'right' });
          tx(ctx, 'odd', G.X(-a) - 10, G.Y(-h) + 4, { size: 13, font: 'sans', color: K.w, align: 'right' });
        });
        fade(ctx, p.r2, () => {
          fade(ctx, 1 - clamp(h * 3), () => { dot(ctx, G.X(-a), G.Y(0), K.hi, 6); tx(ctx, 'g(-x_{0})', G.X(-a), G.Y(0) - 16, { size: 13.5, color: K.hi }); });
          tx(ctx, 'g(-x_{0}) = g(x_{0})', 776, 330, { size: 13.5, color: K.U, align: 'left' });
          tx(ctx, 'g(-x_{0}) = -g(x_{0})', 776, 358, { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, '2g(x_{0}) = 0', 776, 390, { size: 14, color: K.hi, align: 'left' });
        });
        fade(ctx, p.z, () => {
          tx(ctx, 'g(x_{0}) = 0 for', 776, 420, { size: 14, color: K.s, align: 'left' });
          tx(ctx, 'every x_{0}: g = 0', 776, 442, { size: 14, color: K.s, align: 'left' });
        });
      });
    }, { l: 0, r1: 1, r2: 0, mir: 0, parts: 0, par: 0, nm: 0, h: 1, z: 0 });
    const n = F.note(s, 'Pointwise sums and real scalar multiples of even (or odd) functions stay even (or odd).');
    s.step('Step 1 (Subspace check via 1.34): 0(−x) = 0 = 0(x) and 0(−x) = −0(x) → 0 ∈ V<sub>e</sub> and 0 ∈ V<sub>o</sub>', t => {
      F.say(t, n, 'Pointwise sums and real scalar multiples of even (or odd) functions stay even (or odd).');
    });
    s.step('Step 2 (Decomposition R<sup>R</sup> = V<sub>e</sub> + V<sub>o</sub>): given any function f : R → R (no continuity needed)', t => {
      t.to(L, { l: 1, r1: 0, mir: 1 }, { dur: 0.9 }); t.then(); t.to(L, { parts: 1 }, { dur: 1.1 });
      F.say(t, n, 'Define f_{e}(x) = [f(x) + f(−x)] / 2 and f_{o}(x) = [f(x) − f(−x)] / 2 for all x ∈ R.');
    });
    s.step('Verify parities: f<sub>e</sub>(−x) = [f(−x) + f(x)]/2 = f<sub>e</sub>(x) → f<sub>e</sub> ∈ V<sub>e</sub>;', t => {
      t.to(L, { par: 1, mir: 0.4 }, { dur: 0.9 });
      F.say(t, n, 'f_{o}(−x) = [f(−x) − f(x)]/2 = −f_{o}(x) → f_{o} ∈ V_{o}; and f_{e}(x) + f_{o}(x) = f(x) for every x ∈ R.');
    });
    s.step('Step 3 (Directness via Result 1.46): let g ∈ V<sub>e</sub> ∩ V<sub>o</sub>', t => {
      t.to(L, { l: 0, par: 0.5, r2: 1 }, { dur: 0.9 });
      F.say(t, n, 'For every x ∈ R, g(x) = g(−x) (even) and g(−x) = −g(x) (odd) → g(x) = −g(x), so 2g(x) = 0.');
    });
    s.step('Dividing by 2 ∈ R gives g(x) = 0 for all x ∈ R → V<sub>e</sub> ∩ V<sub>o</sub> = {0} → R<sup>R</sup> = V<sub>e</sub> ⊕ V<sub>o</sub>', t => {
      t.to(L, { h: 0, z: 1 }, { dur: 1.1 }); t.then(); t.to(L, { l: 1, par: 0, nm: 1 }, { dur: 0.8 });
      F.say(t, n, 'Classic example: e^{x} = cosh(x) + sinh(x), where cosh in V_{e} and sinh in V_{o}.');
    });
    s.done();
  })();
})();
