/* Axler, Linear Algebra Done Right 4e, ch06x1 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, lerp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, functional maroon, null space/failure/residual red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, bad: C.RED, hi: C.YELLOW };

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
  // An arc for an angle at (x, y) from stage angle a0 to a1 (radians, canvas orientation).
  function arcA(ctx, x, y, r, a0, a1, color) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, Math.min(a0, a1), Math.max(a0, a1));
    ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.stroke(); ctx.restore();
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
  // A filled polygon with outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // A horizontal bar of value v at scale k (stage units per unit).
  function bar(ctx, x, y, v, k, color, h = 13) {
    ctx.save(); ctx.globalAlpha *= 0.8; ctx.fillStyle = color; ctx.fillRect(x, y - h / 2, v * k, h); ctx.restore();
  }
  // Oblique projection of R^3: x_1 toward the viewer (down-left), x_2 to the right, x_3 up.
  function proj3(ox, oy, k) {
    return (x, y, z) => [ox + k * (-0.55 * x + 0.95 * y), oy + k * (0.42 * x + 0.18 * y - z)];
  }
  // A short legend line (solid or dashed) followed by text.
  function legend(ctx, x, y, color, str, o = {}) {
    seg(ctx, x, y, x + 22, y, color, { width: 2.6, dash: o.dash });
    tx(ctx, str, x + 30, y, { size: o.size ?? 13.5, color: o.tc || color, align: 'left' });
  }

  // ---------------------------------------------------------------- Scene 1: 6A.1-6A.4
  (function () {
    if (!document.getElementById('s-6a1-6a4-axioms-pullback-contraction')) return;
    const s = new Scene('#s-6a1-6a4-axioms-pullback-contraction');
    F.title(s, 'Exercises 6A.1-6A.4: a double sum that is a squared norm, pullbacks ⟨Su, Sv⟩, two failed axioms, a contraction');
    // 6A.1 example in R^2: v_1 = (2, 1), v_2 = (-1, 2), v_3 = (1, -1), w = (2, 2)
    const PA = plane({ x: 34, y: 82, w: 196, h: 166, xr: [-1.4, 2.8], yr: [-0.4, 3.4] });
    const G = [['5', '0', '1'], ['0', '5', '-3'], ['1', '-3', '2']];
    // 6A.2 example: S(x, y) = (x, 0) on R^2, null S = the y-axis
    const PB1 = plane({ x: 500, y: 80, w: 150, h: 118, xr: [-1.4, 1.6], yr: [-1.1, 1.5], grid: false });
    const PB2 = plane({ x: 772, y: 80, w: 150, h: 118, xr: [-1.4, 1.6], yr: [-1.1, 1.5], grid: false });
    // 6A.3(a): t -> f(tu, w) with u = w = (1, 0)
    const PC = plane({ x: 38, y: 300, w: 196, h: 164, xr: [-2.2, 2.2], yr: [-2.1, 2.1], grid: false });
    const R3 = proj3(132, 382, 44);
    const L = F.layer(s, (ctx, p) => {
      // ---- 6A.1
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 448, 206, { title: '6A.1  Σ_{j} Σ_{k} ⟨v_{j}, v_{k}⟩ = ⟨w, w⟩ = ‖w‖^{2} ≥ 0', color: K.s });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        vec(ctx, ...A(0, 0), ...A(2, 2), K.s, { width: 4 });
        vec(ctx, ...A(0, 0), ...A(2, 1), K.v);
        vec(ctx, ...A(2, 1), ...A(1, 3), K.v);
        vec(ctx, ...A(1, 3), ...A(2, 2), K.v);
        dot(ctx, ...A(0, 0), C.GREY_A, 3.5);
        tx(ctx, 'v_{1}', A(1.3, 0.4)[0], A(1.3, 0.4)[1] + 10, { size: 15, color: K.v });
        tx(ctx, 'v_{2}', A(1.75, 1.5)[0] + 10, A(1.75, 1.5)[1], { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'v_{3}', A(1.6, 2.6)[0] + 8, A(1.6, 2.6)[1] - 6, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'w = (2, 2)', A(0.9, 1.35)[0] - 6, A(0.9, 1.35)[1] - 4, { size: 14.5, color: K.s, align: 'right' });
        tx(ctx, '⟨v_{j}, v_{k}⟩', 316, 92, { size: 14, color: C.GREY_B });
        matrix(ctx, 262, 102, G, { cw: 36, ch: 26, size: 15,
          color: (r, c) => (r === c ? K.s : G[r][c][0] === '-' ? K.bad : C.WHITE) });
        tx(ctx, '⟨v_{j}, w⟩', 418, 92, { size: 14, color: C.GREY_B });
        ['6', '2', '0'].forEach((v, r) => {
          tx(ctx, '→', 386, 115 + r * 26, { size: 14, color: C.GREY_B });
          tx(ctx, v, 418, 115 + r * 26, { size: 15, color: K.s });
        });
        tx(ctx, 'all nine entries:  6 + 2 + 0 = 8 = ‖(2, 2)‖^{2}', 350, 204, { size: 14, color: K.s });
        tx(ctx, 'v_{1}, v_{2}, v_{3} = (2, 1), (-1, 2), (1, -1)', 350, 230, { size: 13.5, color: C.GREY_B });
      });
      // ---- 6A.2
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 488, 50, 448, 206, { title: '6A.2  ⟨u, v⟩_{1} = ⟨Su, Sv⟩', color: K.T });
        PB1.draw(ctx); PB2.draw(ctx);
        const B = (x, y) => [PB1.X(x), PB1.Y(y)], D = (x, y) => [PB2.X(x), PB2.Y(y)];
        seg(ctx, PB1.X(0), PB1.y, PB1.X(0), PB1.y + PB1.h, K.bad, { width: 3.5 });
        tx(ctx, 'null S', PB1.X(0) - 8, PB1.y + 8, { size: 13.5, color: K.bad, align: 'right' });
        vec(ctx, ...B(0, 0), ...B(1, 1), K.v);
        tx(ctx, 'u', B(1, 1)[0] + 6, B(1, 1)[1] + 2, { size: 15, color: K.v, align: 'left' });
        vec(ctx, ...B(0, 0), ...B(0, 1), K.bad, { width: 3.2 });
        tx(ctx, 'v ≠ 0', B(0, 1)[0] - 8, B(0, 1)[1] + 6, { size: 14.5, color: K.bad, align: 'right' });
        vec(ctx, ...D(0, 0), ...D(1, 0), K.w);
        tx(ctx, 'Su', D(1, 0)[0] - 4, D(1, 0)[1] + 14, { size: 15, color: K.w });
        dot(ctx, ...D(0, 0), K.bad, 5.5);
        tx(ctx, 'Sv = 0', D(0, 0)[0] - 8, D(0, 0)[1] - 14, { size: 14.5, color: K.bad, align: 'right' });
        tx(ctx, 'V', PB1.x + PB1.w - 4, PB1.y + 10, { size: 14, color: C.GREY_B, align: 'right' });
        tx(ctx, 'V', PB2.x + PB2.w - 4, PB2.y + 10, { size: 14, color: C.GREY_B, align: 'right' });
        bow(ctx, 664, 124, 756, 124, K.T, { bend: -22 });
        tx(ctx, 'S(x, y) = (x, 0)', 710, 160, { size: 14, color: K.T });
        tx(ctx, 'positivity, slot 1 linearity, conjugate symmetry: any S', 712, 214, { size: 13.5, color: K.s });
        tx(ctx, '⟨v, v⟩_{1} = ‖Sv‖^{2} = 0 with v ≠ 0  ⇔  S not injective', 712, 238, { size: 13.5, color: K.bad });
      });
      // ---- 6A.3
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 24, 266, 448, 206, { color: K.bad });
        fade(ctx, 1 - p.ab, () => {
          tx(ctx, '6A.3(a)  f(x, y) = |x_{1}y_{1}| + |x_{2}y_{2}| on R^{2}', 248, 286, { size: 14.5, font: 'sans', color: K.bad, bold: true });
          PC.draw(ctx);
          tx(ctx, 't', PC.x + PC.w - 2, PC.Y(0) - 12, { size: 14, color: C.GREY_B, align: 'right' });
          [-2, 1].forEach(v => tx(ctx, String(v), PC.X(v), PC.Y(0) + 13, { size: 12.5, font: 'sans', color: C.GREY_C }));
          clipP(ctx, PC, () => {
            seg(ctx, PC.X(-2.2), PC.Y(-2.2), PC.X(2.2), PC.Y(2.2), K.s, { width: 2.2, dash: [6, 5] });
            seg(ctx, PC.X(-2.2), PC.Y(2.2), PC.X(0), PC.Y(0), K.bad, { width: 3 });
            seg(ctx, PC.X(0), PC.Y(0), PC.X(2.2), PC.Y(2.2), K.bad, { width: 3 });
          });
          seg(ctx, PC.X(-1), PC.Y(1), PC.X(-1), PC.Y(-1), C.GREY_B, { width: 1.3, dash: [3, 3] });
          dot(ctx, PC.X(-1), PC.Y(1), K.bad, 5.5);
          dot(ctx, PC.X(-1), PC.Y(-1), K.s, 5.5, { hollow: true });
          tx(ctx, '1', PC.X(-1) - 10, PC.Y(1) - 2, { size: 14, color: K.bad, align: 'right' });
          tx(ctx, '-1', PC.X(-1) - 10, PC.Y(-1) + 2, { size: 14, color: K.s, align: 'right' });
          tx(ctx, 'u = w = (1, 0)', 360, 314, { size: 14 });
          legend(ctx, 262, 340, K.bad, 'f(tu, w) = |t|');
          legend(ctx, 262, 364, K.s, 'linear: t f(u, w) = t', { dash: [6, 5] });
          tx(ctx, 't = -1:  f(-u, w) = 1 ≠ -1 = -f(u, w)', 360, 396, { size: 14, color: K.bad });
          tx(ctx, 'v = (-1, 0):  f(u + v, w) = 0', 360, 424, { size: 14, color: K.bad });
          tx(ctx, '≠ 2 = f(u, w) + f(v, w)', 360, 446, { size: 14, color: K.bad });
        });
        fade(ctx, p.ab, () => {
          tx(ctx, '6A.3(b)  g(x, y) = x_{1}y_{1} + x_{3}y_{3} on R^{3}', 248, 286, { size: 14.5, font: 'sans', color: K.bad, bold: true });
          const q = (x, y, z) => R3(x, y, z);
          poly(ctx, [q(-1.2, 0, -0.9), q(1.2, 0, -0.9), q(1.2, 0, 1.2), q(-1.2, 0, 1.2)], K.U, { fa: 0.12 });
          seg(ctx, ...q(-1.6, 0, 0), ...q(1.8, 0, 0), C.GREY_C, { width: 1.4 });
          seg(ctx, ...q(0, 0, -1.0), ...q(0, 0, 1.45), C.GREY_C, { width: 1.4 });
          seg(ctx, ...q(0, -1.6, 0), ...q(0, 1.75, 0), K.bad, { width: 3 });
          tx(ctx, 'x_{1}', q(1.8, 0, 0)[0] - 6, q(1.8, 0, 0)[1] + 10, { size: 14, color: C.GREY_B, align: 'right' });
          tx(ctx, 'x_{3}', q(0, 0, 1.45)[0] + 8, q(0, 0, 1.45)[1], { size: 14, color: C.GREY_B, align: 'left' });
          tx(ctx, 'x_{2}', q(0, 1.75, 0)[0] + 6, q(0, 1.75, 0)[1] + 2, { size: 14, color: K.bad, align: 'left' });
          vec(ctx, ...q(0, 0, 0), ...q(0, 1, 0), K.bad, { width: 4 });
          tx(ctx, 'v', q(0, 0.6, 0)[0], q(0, 0.6, 0)[1] + 16, { size: 15, color: K.bad });
          tx(ctx, 'plane x_{2} = 0: range S', 132, 458, { size: 13, color: K.U });
          tx(ctx, 'v = (0, 1, 0) ≠ 0', 362, 314, { size: 14, color: K.v });
          tx(ctx, 'g(v, v) = 0 · 0 + 0 · 0 = 0', 362, 338, { size: 14, color: K.bad });
          tx(ctx, 'g(x, x) = x_{1}^{2} + x_{3}^{2} is 0', 362, 368, { size: 14 });
          tx(ctx, 'on the whole x_{2}-axis', 362, 390, { size: 14 });
          tx(ctx, 'g(x, y) = ⟨Sx, Sy⟩ for the', 362, 420, { size: 13.5, color: C.GREY_B });
          tx(ctx, 'projection S(x_{1}, x_{2}, x_{3}) = (x_{1}, 0, x_{3})', 362, 442, { size: 13.5, color: C.GREY_B });
        });
      });
      // ---- 6A.4
      fade(ctx, 0.55 + 0.45 * p.eD, () => {
        panel(ctx, 488, 266, 448, 206, { title: '6A.4  ‖Tv‖ ≤ ‖v‖ for every v ∈ V', color: K.T });
        const ox = 568, oy = 386, r = 60, an = 35 * Math.PI / 180;
        circ(ctx, ox, oy, r, K.s, { fill: K.s, fa: 0.14, dash: [5, 4] });
        tx(ctx, '‖x‖ ≤ ‖v‖', ox, oy + r + 14, { size: 13.5, color: K.s });
        const P = k => [ox + k * r * Math.cos(an), oy - k * r * Math.sin(an)];
        dot(ctx, ox, oy, C.GREY_A, 3);
        if (p.sq > 0.01) {
          vec(ctx, ox, oy, ...P(lerp(1, Math.SQRT2, p.sq)), K.bad, { width: 3, dash: [6, 4] });
        }
        vec(ctx, ox, oy, ...P(1), K.v, { width: 3.2 });
        tx(ctx, 'v', P(0.5)[0] + 4, P(0.5)[1] + 14, { size: 15, color: K.v });
        fade(ctx, p.sq, () => {
          cross(ctx, ...P(Math.SQRT2), 6, K.bad);
          tx(ctx, 'Tv = √2 v', P(Math.SQRT2)[0] - 10, P(Math.SQRT2)[1] - 14, { size: 14.5, color: K.bad, align: 'right' });
        });
        tx(ctx, 'Tv lies in the disk of radius ‖v‖', 800, 314, { size: 13.5, color: K.s });
        tx(ctx, 'if (T - √2 I)v = 0:  Tv = √2 v', 682, 342, { size: 14, align: 'left' });
        fade(ctx, 0.3 + 0.7 * p.sq, () => {
          tx(ctx, '√2 ‖v‖ = ‖Tv‖ ≤ ‖v‖', 682, 368, { size: 14, align: 'left' });
          tx(ctx, '(√2 - 1)‖v‖ ≤ 0,  √2 - 1 > 0', 682, 394, { size: 14, align: 'left' });
          tx(ctx, '‖v‖ = 0,  so v = 0', 682, 420, { size: 14, color: K.bad, align: 'left' });
          tx(ctx, 'null(T - √2 I) = {0}: injective', 682, 448, { size: 14.5, color: K.s, align: 'left', bold: true });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, eD: 0, ab: 0, sq: 0 });
    const n = F.note(s, 'By additivity in slot 1 (6.2) and slot 2 (6.6d), Σ_{j=1}^{m} Σ_{k=1}^{m} ⟨v_{j}, v_{k}⟩ = ⟨w, w⟩ = ‖w‖^{2} ≥ 0.');
    s.step('6A.1 Verdict: true over both R and C: let w = v<sub>1</sub> + ⋯ + v<sub>m</sub> ∈ V', t => {
      F.say(t, n, 'By additivity in slot 1 (6.2) and slot 2 (6.6d), Σ_{j=1}^{m} Σ_{k=1}^{m} ⟨v_{j}, v_{k}⟩ = ⟨w, w⟩ = ‖w‖^{2} ≥ 0.');
    });
    s.step('6A.2 Linearity of S + axioms of ⟨., .⟩ give positivity, 1st-slot linearity, and conjugate symmetry of ⟨Su, Sv⟩ for every S.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      F.say(t, n, 'Definiteness ⟨Sv, Sv⟩ = 0 ⇔ v = 0 holds iff Sv = 0 ⇒ v = 0 iff null S = {0}, that is, iff S is injective.');
    });
    s.step('6A.3(a) f((x<sub>1</sub>,x<sub>2</sub>),(y<sub>1</sub>,y<sub>2</sub>)) = |x<sub>1</sub> y<sub>1</sub>| + |x<sub>2</sub> y<sub>2</sub>| fails homogeneity at λ = −1: f(−u, v) = f(u, v), which differs from −f(u, v) whenever f(u, v) ≠ 0.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 1 });
      F.say(t, n, 'Also fails additivity: u=(1,0), v=(−1,0), w=(1,0) give f(u+v, w) = 0 ≠ 1 + 1 = f(u, w) + f(v, w).');
    });
    s.step('6A.3(b) g((x<sub>1</sub>,x<sub>2</sub>,x<sub>3</sub>),(y<sub>1</sub>,y<sub>2</sub>,y<sub>3</sub>)) = x<sub>1</sub> y<sub>1</sub> + x<sub>3</sub> y<sub>3</sub> fails definiteness at nonzero vectors with x<sub>1</sub> = x<sub>3</sub> = 0.', t => {
      t.to(L, { ab: 1 }, { dur: 1 });
      F.say(t, n, 'g((0, 1, 0), (0, 1, 0)) = 0 + 0 = 0 even though (0, 1, 0) ≠ (0, 0, 0).');
    });
    s.step('6A.4 Suppose (T − √(2)I)v = 0, so Tv = √(2)v: then √(2)‖v‖ = ‖Tv‖ ≤ ‖v‖.', t => {
      t.to(L, { eC: 0, eD: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { sq: 1 }, { dur: 1.2 });
      F.say(t, n, 'Hence (√(2) − 1)‖v‖ ≤ 0; since √(2) − 1 > 0, ‖v‖ = 0 ⇒ v = 0, so T − √(2)I is injective.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 6A.5-6A.7
  (function () {
    if (!document.getElementById('s-6a5-6a7-rhombus-and-variational-orth')) return;
    const s = new Scene('#s-6a5-6a7-rhombus-and-variational-orth');
    F.title(s, 'Exercises 6A.5-6A.7: rhombus diagonals, orthogonality as a minimum, and symmetric combinations');
    const PL = plane({ x: 34, y: 80, w: 250, h: 332, xr: [-0.8, 4.6], yr: [-2.6, 4.6], ticks: { x: [1, 2, 3, 4], y: [-2, -1, 1, 2, 3, 4] } });
    const PR = plane({ x: 552, y: 82, w: 372, h: 236, xr: [-2.8, 3.6], yr: [-1.0, 3.0] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 6A.5 and 6A.7
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 504, 422, { color: K.v });
        fade(ctx, 1 - p.s7, () => tx(ctx, '6A.5  diagonals u + v and u - v,  F = R', 276, 70, { size: 14.5, font: 'sans', color: K.v, bold: true }));
        fade(ctx, p.s7, () => tx(ctx, '6A.7  ‖au + bv‖ = ‖bu + av‖ when ‖u‖ = ‖v‖', 276, 70, { size: 14.5, font: 'sans', color: K.s, bold: true }));
        PL.draw(ctx);
        const A = (x, y) => [PL.X(x), PL.Y(y)];
        const vy = 2 + p.rh, uu = 10, uv = 3 + vy, vv = 1 + vy * vy;
        // the parallelogram 0, u, u + v, v and its diagonals
        fade(ctx, 1 - p.s7, () => {
          seg(ctx, ...A(3, 1), ...A(4, 1 + vy), C.GREY_B, { width: 1.4, dash: [5, 4] });
          seg(ctx, ...A(1, vy), ...A(4, 1 + vy), C.GREY_B, { width: 1.4, dash: [5, 4] });
          vec(ctx, ...A(0, 0), ...A(4, 1 + vy), K.w, { width: 2.6 });
          vec(ctx, ...A(1, vy), ...A(3, 1), K.U, { width: 2.6 });
          tx(ctx, 'u + v', A(4, 1 + vy)[0] + 4, A(4, 1 + vy)[1] - 12, { size: 15, color: K.w, align: 'left' });
          tx(ctx, 'u - v', A(2.5, 1.3 + 0.4 * vy)[0] + 10, A(2.5, 1.3 + 0.4 * vy)[1] + 2, { size: 15, color: K.U, align: 'left' });
          const m = A(2, (1 + vy) / 2);
          fade(ctx, p.rh, () => {
            ra(ctx, ...m, ...A(4, 1 + vy), ...A(3, 1), K.hi, 11);
            // equal sides of the rhombus
            [[1.5, 0.5, 3, 1], [0.5, 1.5, 1, 3], [3.5, 2.5, 1, 3], [2.5, 3.5, 3, 1]].forEach(([cx, cy, dx, dy]) => {
              const c = A(cx, cy), d = Math.hypot(dx, dy), nx = -dy / d, ny = dx / d;
              seg(ctx, c[0] - nx * 6, c[1] + ny * 6, c[0] + nx * 6, c[1] - ny * 6, K.hi, { width: 2 });
            });
          });
        });
        // 6A.7: a = 1, b = 1/2 with u = (3, 1), v = (1, 3)
        fade(ctx, p.s7, () => {
          clipP(ctx, PL, () => {
            circ(ctx, PL.X(0), PL.Y(0), Math.sqrt(18.5) * PL.k, K.s, { dash: [5, 4], width: 1.4 });
            seg(ctx, ...A(-0.8, -0.8), ...A(4.6, 4.6), C.GREY_B, { width: 1.3, dash: [3, 4] });
          });
          tx(ctx, 'u ↔ v mirror', A(4.1, 4.4)[0] - 6, A(4.1, 4.4)[1], { size: 13, color: C.GREY_B, align: 'right' });
          vec(ctx, ...A(0, 0), ...A(3.5, 2.5), K.s, { width: 2.8 });
          vec(ctx, ...A(0, 0), ...A(2.5, 3.5), K.s, { width: 2.8 });
          tx(ctx, 'au + bv', A(3.5, 2.5)[0] + 6, A(3.5, 2.5)[1] + 6, { size: 14.5, color: K.s, align: 'left' });
          tx(ctx, 'bu + av', A(2.5, 3.5)[0] + 4, A(2.5, 3.5)[1] - 14, { size: 14.5, color: K.s });
          tx(ctx, '‖·‖ = √18.5', A(0.6, -2.0)[0], A(0.6, -2.0)[1], { size: 13.5, color: K.s, align: 'left' });
        });
        vec(ctx, ...A(0, 0), ...A(3, 1), K.v, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(1, vy), K.v, { width: 3.2 });
        tx(ctx, 'u', A(3, 1)[0] + 8, A(3, 1)[1] + 6, { size: 16, color: K.v, align: 'left' });
        tx(ctx, 'v', A(1, vy)[0] - 8, A(1, vy)[1] - 4, { size: 16, color: K.v, align: 'right' });
        // text column
        const cx = 408;
        fade(ctx, 1 - p.s7, () => {
          tx(ctx, 'u = (3, 1),  v = (1, ' + fmt(vy) + ')', cx, 102, { size: 14.5, color: K.v });
          tx(ctx, '⟨u + v, u - v⟩', cx, 132, { size: 14.5 });
          // the two cross terms, struck through in yellow
          const x0 = 352, o = { size: 14.5, align: 'left' };
          let w1 = tx(ctx, '= ⟨u, u⟩ - ', x0, 156, o), w2 = tx(ctx, '⟨u, v⟩', x0 + w1, 156, Object.assign({}, o, { color: K.hi }));
          seg(ctx, x0 + w1 - 10, 156, x0 + w1 + w2 + 2, 156, K.hi, { width: 1.6 });
          w1 = tx(ctx, '+ ', x0, 180, o); w2 = tx(ctx, '⟨v, u⟩', x0 + w1, 180, Object.assign({}, o, { color: K.hi }));
          seg(ctx, x0 - 2, 180, x0 + w1 + w2 + 2, 180, K.hi, { width: 1.6 });
          tx(ctx, ' - ⟨v, v⟩', x0 + w1 + w2, 180, o);
          tx(ctx, '= ' + fmt(uu) + ' - ' + fmt(uv) + ' + ' + fmt(uv) + ' - ' + fmt(vv), cx, 206, { size: 14.5 });
          tx(ctx, 'over R, ⟨u, v⟩ = ⟨v, u⟩', cx, 234, { size: 13.5, color: K.hi });
          tx(ctx, 'and the cross terms cancel', cx, 254, { size: 13.5, color: K.hi });
          tx(ctx, '‖u‖^{2} - ‖v‖^{2} = 10 - ' + fmt(vv) + ' = ' + fmt(uu - vv), cx, 286, { size: 14.5, color: K.s });
          fade(ctx, p.rh, () => {
            tx(ctx, '‖u‖ = ‖v‖ = √10: a rhombus', cx, 324, { size: 14.5, color: K.hi });
            tx(ctx, 'u + v = (4, 4),  u - v = (2, -2)', cx, 350, { size: 14 });
            tx(ctx, '⟨u + v, u - v⟩ = 8 - 8 = 0', cx, 376, { size: 14.5, color: K.s });
            tx(ctx, 'the diagonals are perpendicular', cx, 404, { size: 14, color: K.hi, bold: true });
          });
        });
        fade(ctx, p.s7, () => {
          tx(ctx, 'u = (3, 1),  v = (1, 3)', cx, 102, { size: 14.5, color: K.v });
          tx(ctx, 'a = 1,  b = 1/2', cx, 128, { size: 14.5 });
          tx(ctx, 'au + bv = (3.5, 2.5)', cx, 156, { size: 14.5, color: K.s });
          tx(ctx, 'bu + av = (2.5, 3.5)', cx, 180, { size: 14.5, color: K.s });
          tx(ctx, 'both squared norms = 18.5', cx, 206, { size: 14, color: K.s });
          tx(ctx, '‖au + bv‖^{2} - ‖bu + av‖^{2}', cx, 246, { size: 14.5 });
          tx(ctx, '= (a^{2} - b^{2})(‖u‖^{2} - ‖v‖^{2})', cx, 270, { size: 14.5 });
          tx(ctx, '2ab Re⟨u, v⟩ is in both, cancels', cx, 296, { size: 13.5, color: C.GREY_B });
          tx(ctx, 'a = 1, b = 0:  ‖u‖ = ‖v‖', cx, 336, { size: 14.5, color: K.hi, bold: true });
          tx(ctx, '‖u‖ = ‖v‖ ⇒ difference is 0', cx, 362, { size: 14, color: K.s });
        });
      });
      // ---- right: 6A.6
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 540, 50, 396, 422, { title: '6A.6  ⟨u, v⟩ = 0  ⇔  ‖u‖ ≤ ‖u + av‖ for all a', color: K.U });
        PR.draw(ctx);
        const B = (x, y) => [PR.X(x), PR.Y(y)];
        const vx = 1, vy = -0.5 + 0.5 * p.tilt, uv = 1 * vx + 2 * vy, nv = vx * vx + vy * vy, am = -uv / nv;
        const wx = 1 + am * vx, wy = 2 + am * vy;
        clipP(ctx, PR, () => {
          circ(ctx, PR.X(0), PR.Y(0), Math.sqrt(5) * PR.k, K.s, { fill: K.s, fa: 0.07, dash: [5, 4] });
          seg(ctx, ...B(1 - 6 * vx, 2 - 6 * vy), ...B(1 + 6 * vx, 2 + 6 * vy), K.U, { width: 2.2 });
        });
        tx(ctx, '‖x‖ = ‖u‖ = √5', B(-2.2, 0.5)[0], B(-2.2, 0.5)[1] - 8, { size: 13.5, color: K.s, align: 'left' });
        tx(ctx, 'u + av', B(1 + 2.3 * vx, 2 + 2.3 * vy)[0], B(1 + 2.3 * vx, 2 + 2.3 * vy)[1] - 16, { size: 14.5, color: K.U });
        // a sample point on the line, outside the circle
        const sx = 1 + 1 * vx, sy = 2 + 1 * vy;
        fade(ctx, 1 - p.tilt, () => {
          vec(ctx, ...B(0, 0), ...B(sx, sy), C.GREY_B, { width: 1.6, dash: [5, 4], head: 8 });
          tx(ctx, 'u + v', B(sx, sy)[0] + 8, B(sx, sy)[1] - 12, { size: 13.5, color: C.GREY_B, align: 'left' });
          ra(ctx, ...B(1, 2), ...B(0, 0), ...B(1 + vx, 2 + vy), K.hi, 10);
        });
        fade(ctx, p.tilt, () => {
          seg(ctx, ...B(1, 2), ...B(wx, wy), K.bad, { width: 3 });
          vec(ctx, ...B(0, 0), ...B(wx, wy), K.bad, { width: 3 });
          ra(ctx, ...B(wx, wy), ...B(0, 0), ...B(1, 2), K.hi, 10);
          tx(ctx, 'w = (0, 2)', B(wx, wy)[0] - 8, B(wx, wy)[1] + 16, { size: 14.5, color: K.bad, align: 'right' });
        });
        vec(ctx, ...B(0, 0), ...B(1, 2), K.v, { width: 3.2 });
        vec(ctx, ...B(0, 0), ...B(vx, vy), K.w, { width: 3 });
        tx(ctx, 'u', B(1, 2)[0] + 8, B(1, 2)[1] + 16, { size: 16, color: K.v, align: 'left' });
        tx(ctx, 'v', B(vx, vy)[0] + 8, B(vx, vy)[1] + 8, { size: 16, color: K.w, align: 'left' });
        const cx = 738;
        fade(ctx, 1 - p.tilt, () => {
          tx(ctx, 'u = (1, 2),  v = (1, -1/2):  ⟨u, v⟩ = 0', cx, 344, { size: 14, color: K.v });
          tx(ctx, '‖u + av‖^{2} = ‖u‖^{2} + |a|^{2}‖v‖^{2} ≥ ‖u‖^{2}', cx, 372, { size: 14 });
          tx(ctx, 'the line u + av touches the circle only at u', cx, 400, { size: 13.5, color: C.GREY_B });
          tx(ctx, 'so ‖u‖ ≤ ‖u + av‖ for every a', cx, 430, { size: 14.5, color: K.s, bold: true });
        });
        fade(ctx, p.tilt, () => {
          tx(ctx, 'v = (1, 0):  ⟨u, v⟩ = 1 ≠ 0', cx, 344, { size: 14, color: K.v });
          tx(ctx, 'a = -⟨u, v⟩/‖v‖^{2} = -1:  w = u + av = (0, 2)', cx, 370, { size: 14 });
          tx(ctx, '‖w‖^{2} = ‖u‖^{2} - |⟨u, v⟩|^{2}/‖v‖^{2} = 5 - 1', cx, 396, { size: 14 });
          tx(ctx, '‖w‖^{2} = 4 < 5 = ‖u‖^{2}: the line enters the disk', cx, 422, { size: 14, color: K.bad });
          tx(ctx, 'so the hypothesis forces ⟨u, v⟩ = 0', cx, 450, { size: 14.5, color: K.s, bold: true });
        });
      });
    }, { eL: 1, eR: 0, rh: 0, tilt: 0, s7: 0 });
    const n = F.note(s, '(Note: over C, ⟨u+v, u-v⟩ = ‖u‖^{2} − ‖v‖^{2} + 2i Im⟨v, u⟩, which is why 6A.5 assumes F = R.)');
    s.step('6A.5(a) Over F = R (⟨u, v⟩ = ⟨v, u⟩), ⟨u+v, u-v⟩ = ⟨u,u⟩ − ⟨u,v⟩ + ⟨v,u⟩ − ⟨v,v⟩ = ‖u‖<sup>2</sup> − ‖v‖<sup>2</sup>.', t => {
      F.say(t, n, '(Note: over C, ⟨u+v, u-v⟩ = ‖u‖^{2} − ‖v‖^{2} + 2i Im⟨v, u⟩, which is why 6A.5 assumes F = R.)');
    });
    s.step('6A.5(b)-(c) If ‖u‖ = ‖v‖ (sides of a rhombus represented by vectors u, v), then ⟨u+v, u-v⟩ = ‖u‖<sup>2</sup> − ‖v‖<sup>2</sup> = 0.', t => {
      t.to(L, { rh: 1 }, { dur: 1.3 });
      F.say(t, n, 'Diagonals of the rhombus are u + v and u − v → orthogonal, hence the diagonals of a rhombus are perpendicular.');
    });
    s.step('6A.6 (⇒): If ⟨u, v⟩ = 0, then ⟨u, av⟩ = conj(a)⟨u, v⟩ = 0 for every a ∈ F', t => {
      t.to(L, { eL: 0, eR: 1 }, { dur: 1 });
      F.say(t, n, 'By Pythagoras (6.12), ‖u + av‖^{2} = ‖u‖^{2} + |a|^{2} ‖v‖^{2} ≥ ‖u‖^{2} → ‖u‖ ≤ ‖u + av‖ for every a.');
    });
    s.step('6A.6 (⇐): Assume ‖u‖ ≤ ‖u + av‖ for all a ∈ F (if v = 0, ⟨u, 0⟩ = 0 trivially; so assume v ≠ 0).', t => {
      t.to(L, { tilt: 1 }, { dur: 1.3 });
      F.say(t, n, 'Plug in a = -⟨u, v⟩/‖v‖^{2} (from 6.13): ‖u‖^{2} ≤ ‖w‖^{2} = ‖u‖^{2} − |⟨u, v⟩|^{2}/‖v‖^{2} ⇒ ⟨u, v⟩ = 0.');
    });
    s.step('6A.7 Expand ‖au + bv‖<sup>2</sup> − ‖bu + av‖<sup>2</sup> for a, b ∈ R: cross terms 2ab Re⟨u,v⟩ cancel, since both expansions contain them.', t => {
      t.to(L, { eR: 0, eL: 1, s7: 1, rh: 1 }, { dur: 1.2 });
      F.say(t, n, 'Leaves (a^{2} − b^{2})(‖u‖^{2} − ‖v‖^{2}) = 0; testing a = 1, b = 0 gives ‖u‖ = ‖v‖, and the converse is clear.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 6A.8-6A.10
  (function () {
    if (!document.getElementById('s-6a8-6a10-cauchy-schwarz-unit-ball')) return;
    const s = new Scene('#s-6a8-6a10-cauchy-schwarz-unit-ball');
    F.title(s, 'Exercises 6A.8-6A.10: a maximum from Cauchy-Schwarz, unit vectors with ⟨u, v⟩ = 1, and the unit ball');
    const L = F.layer(s, (ctx, p) => {
      // ---- top: 6A.8
      fade(ctx, 0.55 + 0.45 * p.e8, () => {
        panel(ctx, 24, 50, 912, 198, { title: '6A.8  a + b + c + 4x + 9y ≤ 10 when a^{2} + b^{2} + c^{2} + x^{2} + y^{2} ≤ 1', color: K.T });
        const sx = 92;
        tx(ctx, 'p', sx - 12, 99, { size: 16, color: K.v, align: 'right' });
        slots(ctx, sx, 84, ['a', 'b', 'c', 'x', 'y'], { cw: 44, ch: 30, gap: 6, color: K.v });
        tx(ctx, 'q', sx - 12, 137, { size: 16, color: K.w, align: 'right' });
        slots(ctx, sx, 122, ['1', '1', '1', '4', '9'], { cw: 44, ch: 30, gap: 6, color: K.w });
        tx(ctx, 'q_{k}^{2}', sx - 12, 174, { size: 15, color: K.s, align: 'right' });
        let bx = sx;
        [1, 1, 1, 16, 81].forEach((v, i) => {
          ctx.save(); ctx.globalAlpha *= i % 2 ? 0.55 : 0.85; ctx.fillStyle = K.s; ctx.fillRect(bx, 166, v * 2.44, 16); ctx.restore();
          if (v > 10) tx(ctx, String(v), bx + v * 1.22, 174, { size: 13, color: C.BG });
          bx += v * 2.44;
        });
        tx(ctx, '= 100', bx + 8, 174, { size: 14, color: K.s, align: 'left' });
        tx(ctx, '‖p‖ ≤ 1', 360, 99, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, '‖q‖ = √100 = 10', 360, 137, { size: 14.5, color: K.w, align: 'left' });
        tx(ctx, '⟨p, q⟩ = a + b + c + 4x + 9y', 230, 222, { size: 14.5, color: K.s });
        // slice through p and q: q/10 along the axis, the unit disk of allowed p
        const ox = 584, oy = 166, R = 58, pp = [0.5, 0.7937];
        seg(ctx, 512, oy, 676, oy, C.GREY_C, { width: 1.3 });
        circ(ctx, ox, oy, R, K.v, { fill: K.v, fa: 0.1 });
        vec(ctx, ox, oy, ox + R, oy, K.w, { width: 3.2 });
        tx(ctx, 'q/10', ox + R * 0.25, oy + 14, { size: 14, color: K.w });
        tx(ctx, '‖p‖ ≤ 1', ox - 34, oy - 32, { size: 13.5, color: K.v });
        fade(ctx, p.cs, () => {
          seg(ctx, ox + 0.5 * R, oy - 66, ox + 0.5 * R, oy + 70, C.GREY_B, { width: 1.3, dash: [4, 4] });
          seg(ctx, ox + R, oy - 66, ox + R, oy + 70, K.hi, { width: 1.8, dash: [6, 4] });
          tx(ctx, '5', ox + 0.5 * R - 3, oy - 70, { size: 13, color: C.GREY_B, align: 'right' });
          tx(ctx, '10', ox + R + 4, oy - 70, { size: 13, color: K.hi, align: 'left' });
          vec(ctx, ox, oy, ox + pp[0] * R, oy - pp[1] * R, K.v, { width: 2.8 });
          ra(ctx, ox + pp[0] * R, oy, ox, oy, ox + pp[0] * R, oy - R, K.hi, 7);
          tx(ctx, 'p', ox + pp[0] * R - 10, oy - pp[1] * R + 2, { size: 15, color: K.v, align: 'right' });
          dot(ctx, ox + R, oy, K.hi, 5.5);
        });
        const cx = 806;
        tx(ctx, '⟨p, q⟩ = ‖q‖ × (length of p along q)', cx, 92, { size: 13.5 });
        fade(ctx, p.cs, () => {
          tx(ctx, 'p = (0.5, 0.5, 0.5, 0.2, 0.3):  ⟨p, q⟩ = 5', cx, 118, { size: 13.5, color: K.v });
          tx(ctx, 'the line ⟨p, q⟩ = 10 is tangent at p = q/10', cx, 144, { size: 13.5, color: K.hi });
          tx(ctx, '= (0.1, 0.1, 0.1, 0.4, 0.9)', cx, 166, { size: 13.5, color: K.hi });
          tx(ctx, '⟨p, q⟩ ≤ |⟨p, q⟩| ≤ ‖p‖‖q‖ ≤ 1 · 10 = 10', cx, 200, { size: 14.5, color: K.s, bold: true });
          tx(ctx, 'level lines ⟨p, q⟩ = 5 and 10 are dashed', cx, 224, { size: 13, color: C.GREY_B });
        });
      });
      // ---- bottom left: 6A.9
      fade(ctx, 0.55 + 0.45 * p.e9, () => {
        panel(ctx, 24, 258, 336, 214, { title: '6A.9  ‖u‖ = ‖v‖ = 1 and ⟨u, v⟩ = 1', color: K.s });
        const ox = 100, oy = 382, R = 64, th = (70 * (1 - p.rot)) * Math.PI / 180, a0 = 15 * Math.PI / 180;
        circ(ctx, ox, oy, R, C.GREY_C, { width: 1.3 });
        const U = [ox + R * Math.cos(a0), oy - R * Math.sin(a0)], V = [ox + R * Math.cos(a0 + th), oy - R * Math.sin(a0 + th)];
        if (th > 0.05) {
          arcA(ctx, ox, oy, 20, -a0 - th, -a0, K.s);
          vec(ctx, ...V, ...U, K.bad, { width: 2.4, head: 8 });
          tx(ctx, 'u - v', (U[0] + V[0]) / 2 + 8, (U[1] + V[1]) / 2 - 4, { size: 13.5, color: K.bad, align: 'left' });
        }
        vec(ctx, ox, oy, ...V, K.w, { width: 3 });
        vec(ctx, ox, oy, ...U, K.v, { width: 3 });
        tx(ctx, 'u', U[0] + 6, U[1] + 10, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'v', V[0] - 6, V[1] - 6, { size: 15, color: K.w, align: 'right' });
        const c = Math.cos(th), cx = 262;
        tx(ctx, 'real picture: ⟨u, v⟩ = cos θ', cx, 300, { size: 13.5, color: C.GREY_B });
        tx(ctx, '⟨u, v⟩ = ' + fmt(c), cx, 326, { size: 14.5, color: K.s });
        tx(ctx, '‖u - v‖^{2}', cx, 356, { size: 14.5 });
        tx(ctx, '= 1 - ⟨u, v⟩ - ⟨v, u⟩ + 1', cx, 380, { size: 13.5 });
        tx(ctx, '= ' + fmt(2 - 2 * c), cx, 404, { size: 14.5, color: K.bad });
        fade(ctx, p.rot, () => tx(ctx, '⟨u, v⟩ = 1:  u - v = 0,  u = v', cx, 440, { size: 14, color: K.hi, bold: true }));
      });
      // ---- bottom right: 6A.10
      fade(ctx, 0.55 + 0.45 * p.e10, () => {
        panel(ctx, 372, 258, 564, 214, { title: '6A.10  √(1 - ‖u‖^{2}) √(1 - ‖v‖^{2}) ≤ 1 - |⟨u, v⟩|', color: K.v });
        // unit disk with u = 0.6 e_1 and v = 0.8 at 60 degrees
        const ox = 440, oy = 386, R = 62, U = [ox + 0.6 * R, oy], V = [ox + 0.4 * R, oy - 0.6928 * R];
        circ(ctx, ox, oy, R, C.GREY_C, { fill: K.v, fa: 0.06, width: 1.3 });
        seg(ctx, ...V, V[0], oy, C.GREY_B, { width: 1.2, dash: [3, 3] });
        ra(ctx, V[0], oy, ox, oy, ...V, K.hi, 6);
        seg(ctx, ox, oy + 1, V[0], oy + 1, K.s, { width: 3 });
        vec(ctx, ox, oy, ...U, K.v, { width: 2.8, head: 8 });
        vec(ctx, ox, oy, ...V, K.w, { width: 2.8, head: 8 });
        tx(ctx, 'u', U[0] + 4, oy + 12, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'v', V[0] + 6, V[1] - 2, { size: 14.5, color: K.w, align: 'left' });
        tx(ctx, '‖u‖ = 0.6,  ‖v‖ = 0.8', ox + 6, 460, { size: 13, color: C.GREY_B });
        arcA(ctx, ox, oy, 15, -Math.PI / 3, 0, K.s);
        tx(ctx, '60°', ox - 4, oy - 22, { size: 12.5, color: K.s, align: 'right' });
        tx(ctx, '⟨u, v⟩ = 0.6 × 0.4 = 0.24', ox + 8, oy - R - 14, { size: 13, color: K.s });
        // the radicals as heights on the unit quarter circle
        const qx = 528, qy = 450, Q = 112;
        seg(ctx, qx, qy, qx + Q + 8, qy, C.GREY_C, { width: 1.2 });
        seg(ctx, qx, qy, qx, qy - Q - 6, C.GREY_C, { width: 1.2 });
        ctx.save(); ctx.beginPath(); ctx.arc(qx, qy, Q, -Math.PI / 2, 0); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.5; ctx.stroke(); ctx.restore();
        [[0.6, K.v, 'u'], [0.8, K.w, 'v']].forEach(([x, col], i) => {
          const h = Math.sqrt(1 - x * x), px = qx + x * Q, py = qy - h * Q;
          seg(ctx, qx, qy, px, py, C.GREY_C, { width: 1, dash: [2, 3] });
          seg(ctx, qx, qy - 2 - 3 * i, px, qy - 2 - 3 * i, col, { width: 2.4 });
          seg(ctx, px, qy, px, py, K.s, { width: 3 });
          dot(ctx, px, py, K.s, 3.5);
          tx(ctx, fmt(h), px + (i ? 6 : -6), (qy + py) / 2, { size: 13.5, color: K.s, align: i ? 'left' : 'right' });
        });
        tx(ctx, '1', qx + Q / 2 - 18, qy - Q / 2 - 22, { size: 13, color: C.GREY_B });
        const cx = 790;
        tx(ctx, '√(1 - 0.36) = 0.8,  √(1 - 0.64) = 0.6', cx, 300, { size: 13.5, color: K.s });
        tx(ctx, '|⟨u, v⟩| = 0.24 ≤ ‖u‖‖v‖ = 0.48 ≤ 1', cx, 324, { size: 13.5 });
        tx(ctx, 'so 1 - |⟨u, v⟩| = 0.76 ≥ 0: square both sides', cx, 348, { size: 13.5, color: K.hi });
        fade(ctx, p.sq, () => {
          tx(ctx, '0.64 × 0.36 = 0.2304 ≤ 0.2704 = 0.52^{2}', cx, 374, { size: 13.5 });
          tx(ctx, 'as ‖u‖^{2} + ‖v‖^{2} = 1 ≥ 0.96 = 2‖u‖‖v‖', cx, 396, { size: 13.5, color: C.GREY_B });
          const bx = 760, k = 220;
          [['LHS  0.48', 0.48, K.s], ['1 - ‖u‖‖v‖  0.52', 0.52, K.T], ['1 - |⟨u, v⟩|  0.76', 0.76, K.hi]].forEach(([lab, v, col], i) => {
            const y = 418 + i * 18;
            tx(ctx, lab, bx - 8, y, { size: 13, color: col, align: 'right' });
            bar(ctx, bx, y, v * p.sq, k, col, 11);
          });
        });
      });
    }, { e8: 1, e9: 0, e10: 0, cs: 0, rot: 0, sq: 0 });
    const n = F.note(s, '‖p‖ ≤ 1 by hypothesis and ‖q‖ = √(1 + 1 + 1 + 16 + 81) = √(100) = 10.');
    s.step('6A.8 Set p = (a, b, c, x, y) and q = (1, 1, 1, 4, 9) in R<sup>5</sup> with Euclidean inner product', t => {
      F.say(t, n, '‖p‖ ≤ 1 by hypothesis and ‖q‖ = √(1 + 1 + 1 + 16 + 81) = √(100) = 10.');
    });
    s.step('6A.8 By Cauchy-Schwarz (6.14), a + b + c + 4x + 9y = ⟨p, q⟩ ≤ |⟨p, q⟩| ≤ ‖p‖ ‖q‖ ≤ 1 · 10 = 10.', t => {
      t.to(L, { cs: 1 }, { dur: 1.1 });
      F.say(t, n, '(Sharp: achieved at p = q / 10 = (0.1, 0.1, 0.1, 0.4, 0.9)).');
    });
    s.step('6A.9 Compute ‖u − v‖<sup>2</sup> directly: ⟨u − v, u − v⟩ = ‖u‖<sup>2</sup> − ⟨u, v⟩ − ⟨v, u⟩ + ‖v‖<sup>2</sup>', t => {
      t.to(L, { e8: 0, e9: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { rot: 1 }, { dur: 1.6 });
      F.say(t, n, 'Since ⟨u, v⟩ = 1, ⟨v, u⟩ = conj(1) = 1, so ‖u − v‖^{2} = 1 − 1 − 1 + 1 = 0 and hence u = v.');
    });
    s.step('6A.10 Since ‖u‖, ‖v‖ ≤ 1, Cauchy-Schwarz gives |⟨u, v⟩| ≤ ‖u‖ ‖v‖ ≤ 1, so RHS 1 − |⟨u, v⟩| ≥ 0.', t => {
      t.to(L, { e9: 0, e10: 1 }, { dur: 1 });
      F.say(t, n, 'Both sides are nonnegative, so it suffices to compare their squares.');
    });
    s.step('6A.10 Notice (1 − ‖u‖<sup>2</sup>)(1 − ‖v‖<sup>2</sup>) = 1 − (‖u‖<sup>2</sup> + ‖v‖<sup>2</sup>) + ‖u‖<sup>2</sup> ‖v‖<sup>2</sup> ≤ 1 − 2‖u‖ ‖v‖ + ‖u‖<sup>2</sup> ‖v‖<sup>2</sup> = (1 − ‖u‖ ‖v‖)<sup>2</sup>.', t => {
      t.to(L, { sq: 1 }, { dur: 1.2 });
      F.say(t, n, 'Taking square roots gives √(1-‖u‖^{2})√(1-‖v‖^{2}) ≤ 1 − ‖u‖ ‖v‖ ≤ 1 − |⟨u, v⟩|.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 6A.11
  (function () {
    if (!document.getElementById('s-6a11-explicit-decomp-in-r2')) return;
    const s = new Scene('#s-6a11-explicit-decomp-in-r2');
    F.title(s, 'Exercise 6A.11: (1, 2) = u + v with u a multiple of (1, 3) and v orthogonal to (1, 3)');
    const P = plane({ x: 34, y: 58, w: 490, h: 410, xr: [-1.1, 2.1], yr: [-0.4, 3.4], ticks: { x: [-1, 2], y: [1, 2, 3] } });
    const A = (x, y) => [P.X(x), P.Y(y)];
    const L = F.layer(s, (ctx, p) => {
      P.draw(ctx);
      clipP(ctx, P, () => seg(ctx, ...A(-0.15, -0.45), ...A(1.15, 3.45), K.U, { width: 2, dash: [8, 5] }));
      tx(ctx, 'span((1, 3))', A(1.12, 3.2)[0] + 8, A(1.12, 3.2)[1], { size: 14, color: K.U, align: 'left' });
      vec(ctx, ...A(0, 0), ...A(1, 3), C.GREY_A, { width: 2 });
      tx(ctx, '(1, 3)', A(1, 3)[0] - 10, A(1, 3)[1] - 2, { size: 14.5, color: C.GREY_A, align: 'right' });
      // the uniqueness test point u' = (1/2, 3/2)
      fade(ctx, p.un, () => {
        vec(ctx, ...A(0.5, 1.5), ...A(1, 2), K.T, { width: 2.4, dash: [5, 4], head: 8 });
        dot(ctx, ...A(0.5, 1.5), K.T, 5);
        tx(ctx, "u'", A(0.5, 1.5)[0] - 10, A(0.5, 1.5)[1] + 4, { size: 15, color: K.T, align: 'right' });
        tx(ctx, "v'", A(0.75, 1.75)[0] + 8, A(0.75, 1.75)[1] + 10, { size: 15, color: K.T, align: 'left' });
        seg(ctx, ...A(0.5, 1.5), ...A(0.7, 2.1), K.hi, { width: 4 });
        tx(ctx, "u - u'", A(0.6, 1.8)[0] - 12, A(0.6, 1.8)[1], { size: 14, color: K.hi, align: 'right' });
        // the angle between v' and the line is 26.6 degrees, not 90
        const a = A(0.5, 1.5), d1 = Math.atan2(A(1, 2)[1] - a[1], A(1, 2)[0] - a[0]), d2 = Math.atan2(A(1, 3)[1] - a[1], A(1, 3)[0] - a[0]);
        arcA(ctx, ...a, 24, d1, d2, K.bad);
        tx(ctx, '26.6°', a[0] + 44, a[1] + 14, { size: 13, color: K.bad, align: 'left' });
      });
      // the projection: drop a perpendicular from (1, 2) to the line
      if (p.pr > 0.01) seg(ctx, ...A(1, 2), ...A(lerp(1, 0.7, p.pr), lerp(2, 2.1, p.pr)), K.bad, { width: 1.4, dash: [3, 3] });
      fade(ctx, p.pr, () => {
        vec(ctx, ...A(0, 0), ...A(0.7, 2.1), K.U, { width: 4.2 });
        vec(ctx, ...A(0.7, 2.1), ...A(1, 2), K.bad, { width: 3, head: 8 });
        tx(ctx, 'u', A(0.35, 1.05)[0] - 10, A(0.35, 1.05)[1], { size: 16, color: K.U, align: 'right' });
        tx(ctx, 'v', A(0.85, 2.05)[0] + 2, A(0.85, 2.05)[1] - 14, { size: 16, color: K.bad });
      });
      fade(ctx, p.chk, () => {
        ra(ctx, ...A(0.7, 2.1), ...A(1, 2), ...A(0, 0), K.hi, 11);
        vec(ctx, ...A(0, 0), ...A(0.3, -0.1), K.bad, { width: 2.4, head: 8 });
        seg(ctx, ...A(0.3, -0.1), ...A(1, 2), K.U, { width: 1.3, dash: [4, 4] });
        tx(ctx, 'v = (0.3, -0.1)', A(0.3, -0.1)[0] + 8, A(0.3, -0.1)[1] + 6, { size: 14, color: K.bad, align: 'left' });
      });
      vec(ctx, ...A(0, 0), ...A(1, 2), K.v, { width: 3.4 });
      tx(ctx, '(1, 2)', A(1, 2)[0] + 10, A(1, 2)[1] + 4, { size: 15, color: K.v, align: 'left' });
      fade(ctx, p.py, () => {
        tx(ctx, '‖u‖^{2} = 4.9', A(0.2, 0.6)[0] - 14, A(0.2, 0.6)[1], { size: 14, color: K.U, align: 'right' });
        tx(ctx, '‖(1, 2)‖^{2} = 5', A(0.6, 1.0)[0] + 18, A(0.6, 1.0)[1] + 18, { size: 14, color: K.v, align: 'left' });
      });
      // ---- right: the computation
      panel(ctx, 540, 50, 396, 422, { title: 'Theorem 6.13: c = ⟨(1, 2), (1, 3)⟩ / ‖(1, 3)‖^{2}', color: K.U });
      const cx = 738;
      tx(ctx, '⟨(1, 2), (1, 3)⟩ = 1 · 1 + 2 · 3 = 7', cx, 100, { size: 14.5, color: K.s });
      tx(ctx, '‖(1, 3)‖^{2} = 1 + 9 = 10', cx, 124, { size: 14.5, color: K.s });
      fade(ctx, 0.25 + 0.75 * p.pr, () => {
        tx(ctx, 'c = 7/10', cx, 156, { size: 15, color: K.s, bold: true });
        tx(ctx, 'u = (7/10)(1, 3) = (7/10, 21/10)', cx, 180, { size: 14.5, color: K.U });
        tx(ctx, 'v = (1, 2) - u = (3/10, -1/10)', cx, 204, { size: 14.5, color: K.bad });
      });
      fade(ctx, 0.25 + 0.75 * p.chk, () => {
        tx(ctx, '⟨v, (1, 3)⟩ = 3/10 - 3/10 = 0', cx, 238, { size: 14.5, color: K.hi });
        tx(ctx, 'u + v = (7/10 + 3/10, 21/10 - 1/10) = (1, 2)', cx, 262, { size: 14 });
      });
      fade(ctx, 0.25 + 0.75 * p.py, () => {
        tx(ctx, '‖u‖^{2} + ‖v‖^{2} = 490/100 + 10/100 = 5', cx, 294, { size: 14.5 });
        const bx = 630, k = 52;
        tx(ctx, '‖u‖^{2} + ‖v‖^{2}', bx - 8, 320, { size: 13.5, align: 'right' });
        bar(ctx, bx, 320, 4.9 * p.py, k, K.U);
        bar(ctx, bx + 4.9 * k * p.py, 320, 0.1 * p.py, k, K.bad);
        tx(ctx, '‖(1, 2)‖^{2}', bx - 8, 340, { size: 13.5, align: 'right' });
        bar(ctx, bx, 340, 5 * p.py, k, K.v);
        tx(ctx, '= 5', bx + 5 * k + 8, 330, { size: 14, color: C.GREY_A, align: 'left' });
      });
      fade(ctx, p.un, () => {
        tx(ctx, "another try: u' = (1/2, 3/2),  v' = (1/2, 1/2)", cx, 374, { size: 14, color: K.T });
        tx(ctx, "⟨v', (1, 3)⟩ = 1/2 + 3/2 = 2 ≠ 0", cx, 398, { size: 14, color: K.bad });
        tx(ctx, "u - u' = v' - v = (1/5, 3/5)", cx, 422, { size: 14, color: K.hi });
        tx(ctx, "if v' ⟂ (1, 3) too: ⟨u - u', u - u'⟩ = 0, u' = u", cx, 448, { size: 14, color: K.s });
      });
    }, { pr: 0, chk: 0, py: 0, un: 0 });
    const n = F.note(s, 'Compute inner product ⟨(1, 2), (1, 3)⟩ = 1·1 + 2·3 = 7 and squared norm ‖(1, 3)‖^{2} = 1 + 9 = 10.');
    s.step('6A.11 Apply Theorem 6.13 (note variable names in prompt: decompose w<sub>0</sub> = (1, 2) = u + v with u a multiple of (1, 3) and v orthogonal to (1, 3)).', t => {
      F.say(t, n, 'Compute inner product ⟨(1, 2), (1, 3)⟩ = 1·1 + 2·3 = 7 and squared norm ‖(1, 3)‖^{2} = 1 + 9 = 10.');
    });
    s.step('6A.11 Projection scalar is c = 7 / 10, giving parallel vector u = (7/10)(1, 3) = (7/10, 21/10).', t => {
      t.to(L, { pr: 1 }, { dur: 1.3 });
      F.say(t, n, 'Subtract from (1, 2) to obtain orthogonal residual v = (1 − 7/10, 2 − 21/10) = (3/10, −1/10).');
    });
    s.step('6A.11 Check all three conditions: u = (7/10)(1, 3) is a scalar multiple of (1, 3)', t => {
      t.to(L, { chk: 1 }, { dur: 1 });
      F.say(t, n, '⟨v, (1, 3)⟩ = (3/10)(1) + (−1/10)(3) = 0, and u + v = (7/10 + 3/10, 21/10 − 1/10) = (1, 2).');
    });
    s.step('6A.11 Check Pythagorean theorem (6.12): ‖u‖<sup>2</sup> + ‖v‖<sup>2</sup> = (49 + 441)/100 + (9 + 1)/100 = 500/100 = 5.', t => {
      t.to(L, { py: 1 }, { dur: 1.2 });
      F.say(t, n, 'Matches ‖(1, 2)‖^{2} = 1^{2} + 2^{2} = 5 identically.');
    });
    s.step("6A.11 Uniqueness check: if (1, 2) = u′ + v′ is any other such split, u − u′ = v′ − v is both a multiple of (1, 3) and orthogonal to (1, 3).", t => {
      t.to(L, { un: 1 }, { dur: 1.1 });
      F.say(t, n, "By 6.11(b), u − u′ is orthogonal to itself ⇒ u′ = u and v′ = v.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 6A.12
  (function () {
    if (!document.getElementById('s-6a12-harmonic-sum-cauchy-schwarz')) return;
    const s = new Scene('#s-6a12-harmonic-sum-cauchy-schwarz');
    F.title(s, 'Exercise 6A.12: (a + b + c + d)(1/a + 1/b + 1/c + 1/d) ≥ 16, with equality exactly when a = b = c = d');
    const A0 = [1, 4, 1, 1], AT = 4;     // example (a, b, c, d) = (1, 4, 1, 1), then the equality case a = b = c = d = 4
    const L = F.layer(s, (ctx, p) => {
      const av = A0.map(a => lerp(a, AT, p.m)), uu = av.map(Math.sqrt), vv = uu.map(x => 1 / x);
      const su = av.reduce((x, y) => x + y, 0), sv = av.reduce((x, y) => x + 1 / y, 0), pr = su * sv;
      const cos = Math.min(1, 4 / Math.sqrt(pr)), th = Math.acos(cos);
      // ---- left: the coordinates
      panel(ctx, 24, 50, 540, 422, { title: 'u = (√a, √b, √c, √d),  v = (1/√a, 1/√b, 1/√c, 1/√d) in R^{4}', color: K.v });
      const sx = 214, cw = 70, gap = 8, cxk = i => sx + i * (cw + gap) + cw / 2;
      ['a', 'b', 'c', 'd'].forEach((h, i) => tx(ctx, h, cxk(i), 94, { size: 15, color: C.GREY_B }));
      const row = (lab, y, vals, col, o = {}) => {
        tx(ctx, lab, sx - 12, y + 15, { size: 14.5, color: col, align: 'right' });
        slots(ctx, sx, y, vals, Object.assign({ cw, ch: 30, gap, size: 14.5, color: col }, o));
      };
      row('a_{k} > 0', 106, av.map(x => fmt(x)), C.GREY_A);
      row('u_{k} = √a_{k}', 146, uu.map(x => fmt(x)), K.v);
      row('v_{k} = 1/√a_{k}', 186, vv.map(x => fmt(x)), K.w);
      row('u_{k}v_{k}', 226, ['1', '1', '1', '1'], K.s, { fill: K.s });
      fade(ctx, 0.3 + 0.7 * p.sm, () => {
        tx(ctx, '⟨u, v⟩ = 1 + 1 + 1 + 1 = 4', 294, 278, { size: 15, color: K.s });
        tx(ctx, '‖u‖^{2} = a + b + c + d = ' + fmt(su), 294, 304, { size: 15, color: K.v });
        tx(ctx, '‖v‖^{2} = 1/a + 1/b + 1/c + 1/d = ' + fmt(sv), 294, 330, { size: 15, color: K.w });
      });
      fade(ctx, p.cs, () => {
        const bx = 210, k = 9;
        tx(ctx, '|⟨u, v⟩|^{2}', bx - 10, 370, { size: 14.5, color: K.s, align: 'right' });
        bar(ctx, bx, 370, 16 * p.cs, k, K.s, 14);
        tx(ctx, '16', bx + 16 * k + 6, 370, { size: 14, color: K.s, align: 'left' });
        tx(ctx, '‖u‖^{2}‖v‖^{2}', bx - 10, 396, { size: 14.5, color: K.v, align: 'right' });
        bar(ctx, bx, 396, pr * p.cs, k, K.v, 14);
        tx(ctx, fmt(su) + ' × ' + fmt(sv) + ' = ' + fmt(pr), bx + pr * k + 6, 396, { size: 14, color: K.v, align: 'left' });
        seg(ctx, bx + 16 * k, 358, bx + 16 * k, 408, K.hi, { width: 1.5, dash: [3, 3] });
        tx(ctx, '16 ≤ (a + b + c + d)(1/a + 1/b + 1/c + 1/d)', 294, 434, { size: 15, color: K.s, bold: true });
      });
      fade(ctx, p.eq, () => tx(ctx, 'a = b = c = d = λ = 4:  (4 · 4)(4 · 1/4) = 16 · 1 = 16', 294, 458, { size: 14, color: K.hi }));
      // ---- right: the plane spanned by u and v
      panel(ctx, 576, 50, 360, 422, { title: 'the plane spanned by u and v', color: K.s });
      const ox = 604, oy = 292, k = 72;
      seg(ctx, ox - 20, oy, 920, oy, C.GREY_D, { width: 1.2 });
      const nu = Math.sqrt(su), nv = Math.sqrt(sv);
      const U = [ox + nu * k, oy], V = [ox + nv * k * Math.cos(th), oy - nv * k * Math.sin(th)];
      if (th > 0.02) {
        const fx = ox + nv * Math.cos(th) * k;
        seg(ctx, ...V, fx, oy, C.GREY_B, { width: 1.2, dash: [3, 3] });
        ra(ctx, fx, oy, ox, oy, ...V, K.hi, 7);
        arcA(ctx, ox, oy, 34, -th, 0, K.s);
        tx(ctx, 'θ = ' + fmt(th * 180 / Math.PI, 1) + '°', ox + 40, oy - 16, { size: 14, color: K.s, align: 'left' });
      }
      vec(ctx, ox, oy, ...U, K.v, { width: 3.2 });
      seg(ctx, ox, oy + 6, ox + (4 / nu) * k, oy + 6, K.s, { width: 3 });
      tx(ctx, '⟨u, v⟩/‖u‖', ox + (4 / nu) * k / 2, oy + 20, { size: 13.5, color: K.s });
      vec(ctx, ox, oy, ...V, K.w, { width: 3 });
      tx(ctx, 'u', U[0] + 2, U[1] - 14, { size: 16, color: K.v });
      tx(ctx, 'v', V[0], V[1] - 14, { size: 16, color: K.w });
      dot(ctx, ox, oy, C.GREY_A, 3);
      const cx = 756;
      tx(ctx, '‖u‖ = ' + fmt(nu) + ',  ‖v‖ = ' + fmt(nv), cx, 98, { size: 14.5 });
      tx(ctx, 'cos θ = ⟨u, v⟩ / (‖u‖‖v‖)', cx, 124, { size: 14.5 });
      tx(ctx, '= 4 / √' + fmt(pr) + ' = ' + fmt(cos, 3), cx, 148, { size: 14.5, color: K.s });
      fade(ctx, 0.35 + 0.65 * p.m, () => {
        tx(ctx, 'equality ⇔ cos θ = 1 ⇔ u = λv', cx, 186, { size: 14.5, color: K.hi });
      });
      fade(ctx, p.eq, () => {
        tx(ctx, 'u = (2, 2, 2, 2) = 4 · (1/2, 1/2, 1/2, 1/2) = 4v', cx, 360, { size: 13.5, color: K.hi });
        tx(ctx, '√a = λ/√a  ⇒  a = λ, and so for b, c, d', cx, 386, { size: 14 });
        tx(ctx, 'equality ⇔ a = b = c = d', cx, 416, { size: 15, color: K.hi, bold: true });
      });
    }, { sm: 0, cs: 0, m: 0, eq: 0 });
    const n = F.note(s, 'Define u = (√(a), √(b), √(c), √(d)) and v = (1/√(a), 1/√(b), 1/√(c), 1/√(d)) in R^{4}.');
    s.step('6A.12(a) Because a, b, c, d &gt; 0, their real square roots exist and are strictly positive', t => {
      F.say(t, n, 'Define u = (√(a), √(b), √(c), √(d)) and v = (1/√(a), 1/√(b), 1/√(c), 1/√(d)) in R^{4}.');
    });
    s.step('6A.12(a) Compute inner product and squared norms in R<sup>4</sup>:', t => {
      t.to(L, { sm: 1 }, { dur: 0.9 });
      F.say(t, n, '⟨u, v⟩ = 1 + 1 + 1 + 1 = 4,  ‖u‖^{2} = a + b + c + d,  and  ‖v‖^{2} = 1/a + 1/b + 1/c + 1/d.');
    });
    s.step('6A.12(a) Square Cauchy-Schwarz |⟨u, v⟩| ≤ ‖u‖ ‖v‖ (6.14):', t => {
      t.to(L, { cs: 1 }, { dur: 1.1 });
      F.say(t, n, '16 = 4^{2} = |⟨u, v⟩|^{2} ≤ ‖u‖^{2} ‖v‖^{2} = (a + b + c + d)(1/a + 1/b + 1/c + 1/d).');
    });
    s.step('6A.12(b) Equality criterion from Theorem 6.14: since v ≠ 0, equality holds iff u = λ v for some λ ∈ R.', t => {
      t.to(L, { m: 1 }, { dur: 1.8 });
      F.say(t, n, 'Componentwise: √(a) = λ/√(a), √(b) = λ/√(b), and likewise for c and d.');
    });
    s.step('6A.12(b) Multiply by √(a), …, √(d): a = λ, b = λ, c = λ, d = λ', t => {
      t.to(L, { eq: 1 }, { dur: 1 });
      F.say(t, n, 'Hence equality holds if and only if a = b = c = d (where 4a · (4/a) = 16).');
    });
    s.done();
  })();
})();
