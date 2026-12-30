/* Axler, Linear Algebra Done Right 4e, ch08x6 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, lerp, clamp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/norm/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional/adjoint maroon, null/bad red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI;

  // ---------------------------------------------------------------- small helpers
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // The line through the origin in direction (dx, dy), clipped to plane P.
  function line(ctx, P, dx, dy, color, o = {}) {
    const n = Math.hypot(dx, dy), R = 40;
    clipP(ctx, P, () => seg(ctx, P.X(-R * dx / n), P.Y(-R * dy / n), P.X(R * dx / n), P.Y(R * dy / n), color, o));
  }
  function circ(ctx, x, y, r, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * PI);
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // Right-angle mark at (x, y) between the directions toward (ax, ay) and (bx, by).
  function ra(ctx, x, y, ax, ay, bx, by, color, s = 8) {
    const l1 = Math.hypot(ax - x, ay - y) || 1, l2 = Math.hypot(bx - x, by - y) || 1;
    const ux = (ax - x) / l1 * s, uy = (ay - y) / l1 * s, vx = (bx - x) / l2 * s, vy = (by - y) / l2 * s;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.4; ctx.beginPath();
    ctx.moveTo(x + ux, y + uy); ctx.lineTo(x + ux + vx, y + uy + vy); ctx.lineTo(x + vx, y + vy); ctx.stroke();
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
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save();
    if (o.fill) { ctx.globalAlpha *= o.fa ?? 0.16; ctx.fillStyle = o.fill; ctx.fillRect(x, y, w, h); ctx.globalAlpha /= o.fa ?? 0.16; }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.5; ctx.setLineDash(o.dash || []); ctx.strokeRect(x, y, w, h);
    ctx.restore();
  }
  // A 3 x 3 matrix-unit picture: grid of c-sized cells, filled where on lists [row, col] (0-based).
  function mini(ctx, x, y, on, color, c = 13) {
    for (let r = 0; r < 3; r++) for (let q = 0; q < 3; q++) {
      const hit = on.some(([a, b]) => a === r && b === q);
      box(ctx, x + q * c, y + r * c, c, c, hit ? color : C.GREY_D, { fill: hit ? color : null, fa: 0.85, width: 1 });
    }
  }
  const f2 = v => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2);
  // Unit vector at angle a (degrees).
  const ud = a => [Math.cos(a * PI / 180), Math.sin(a * PI / 180)];

  // ---------------------------------------------------------------- Scene 1: 8D.1-8D.4
  (function () {
    if (!document.getElementById('s-8d1-8d4-rank1-idempotent-t5-and-adjoint')) return;
    const s = new Scene('#s-8d1-8d4-rank1-idempotent-t5-and-adjoint');
    F.title(s, 'Exercises 8D.1-8D.4: four traces read off a picture');
    // 8D.1: v = (1.6, 1.2), ||v|| = 2, e_1 = (0.8, 0.6), e_2 = (-0.6, 0.8), w = (1, 1.5),
    //       Te_1 = <e_1, v>w = 2w = (2, 3), Te_2 = 0, <Te_1, e_1> = 3.4 = <w, v>.
    const PA = plane({ x: 20, y: 76, w: 210, h: 196, xr: [-1.0, 3.2], yr: [-0.4, 3.4] });
    // 8D.2: range P = span(2, 1), null P = span(-1, 1), P = [[2/3, 2/3], [1/3, 1/3]], x = (1, 2), Px = (2, 1).
    const PB = plane({ x: 254, y: 80, w: 210, h: 196, xr: [-1.8, 2.8], yr: [-0.6, 2.6] });
    // 8D.3: eigenvalues in {0, 1, -1, i, -i}; T = diag(1, 1, i, i, -1, 0) has tr T = 1 + 2i.
    const PC = plane({ x: 488, y: 76, w: 210, h: 196, xr: [-1.6, 2.6], yr: [-1.5, 2.6] });
    // 8D.4: M(T) = [[1+2i, 3], [i, 2-i]], tr T = 3 + i, tr T^* = 3 - i.
    const PD = plane({ x: 722, y: 76, w: 210, h: 196, xr: [-0.6, 3.6], yr: [-2.4, 2.4] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 8D.1
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 12, 50, 226, 422, { title: '8D.1  Tu = ⟨u, v⟩w', color: K.v });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        line(ctx, PA, 0.8, 0.6, C.GREY_C, { width: 1.2, dash: [5, 4] });
        vec(ctx, ...A(0, 0), ...A(2, 3), K.w, { width: 3, head: 10 });
        vec(ctx, ...A(0, 0), ...A(1, 1.5), K.w, { width: 2, head: 8 });
        vec(ctx, ...A(0, 0), ...A(1.6, 1.2), K.v, { width: 2, head: 9 });
        vec(ctx, ...A(0, 0), ...A(0.8, 0.6), K.v, { width: 3.4, head: 9 });
        vec(ctx, ...A(0, 0), ...A(-0.6, 0.8), K.v, { width: 3.4, head: 9 });
        ra(ctx, ...A(0, 0), ...A(0.8, 0.6), ...A(-0.6, 0.8), K.hi, 7);
        tx(ctx, 'Te_{1} = 2w', A(2, 3)[0] - 8, A(2, 3)[1] + 2, { size: 14, color: K.w, align: 'right' });
        tx(ctx, 'w', A(1, 1.5)[0] - 8, A(1, 1.5)[1], { size: 15, color: K.w, align: 'right' });
        tx(ctx, 'v', A(1.6, 1.2)[0] + 2, A(1.6, 1.2)[1] + 14, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'e_{1}', A(0.8, 0.6)[0] + 6, A(0.8, 0.6)[1] + 12, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', A(-0.6, 0.8)[0] - 4, A(-0.6, 0.8)[1] - 8, { size: 14.5, color: K.v, align: 'right' });
        dot(ctx, ...A(0, 0), K.bad, 5);
        tx(ctx, 'Te_{2} = 0', A(0, 0)[0] + 8, A(0, 0)[1] + 14, { size: 13.5, color: K.bad, align: 'left' });
        // <Te_1, e_1>: the foot of the perpendicular from Te_1 onto span(v) is 3.4 e_1 = (2.72, 2.04).
        const u = p.pr;
        seg(ctx, ...A(2, 3), ...A(lerp(2, 2.72, u), lerp(3, 2.04, u)), K.hi, { width: 1.6, dash: [4, 3] });
        fade(ctx, u, () => {
          ra(ctx, ...A(2.72, 2.04), ...A(2, 3), ...A(0, 0), K.hi, 7);
          dot(ctx, ...A(2.72, 2.04), K.hi, 4.5);
          tx(ctx, '3.4e_{1}', A(2.72, 2.04)[0] + 4, A(2.72, 2.04)[1] + 16, { size: 14, color: K.hi, align: 'center' });
        });
        tx(ctx, 'v = (1.6, 1.2),  w = (1, 1.5)', 125, 292, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'e_{1} = v/||v|| = (0.8, 0.6)', 125, 314, { size: 13.5, color: K.v });
        tx(ctx, 'Te_{1} = ⟨e_{1}, v⟩w = 2w', 125, 336, { size: 13.5, color: K.w });
        tx(ctx, 'M(T) =', 104, 375, { size: 14, color: K.T, align: 'right' });
        matrix(ctx, 112, 353, [['3.4', '0'], ['1.2', '0']], { cw: 42, ch: 22, size: 14, color: () => K.T, bg: (r, c) => (r === c ? K.hi : null) });
        tx(ctx, 'tr T = 3.4 + 0 = ⟨Te_{1}, e_{1}⟩', 125, 420, { size: 13.5, color: K.s });
        tx(ctx, '⟨w, v⟩ = 1.6 + 1.8 = 3.4', 125, 446, { size: 14.5, color: K.s, bold: true });
      });
      // ---- 8D.2
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 246, 50, 226, 422, { title: '8D.2  P^{2} = P', color: K.T });
        PB.draw(ctx);
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        line(ctx, PB, 2, 1, K.w, { width: 2.4 });
        line(ctx, PB, -1, 1, K.bad, { width: 2.4 });
        tx(ctx, 'range P', B(2.3, 1.15)[0] + 4, B(2.3, 1.15)[1] + 24, { size: 13.5, color: K.w, align: 'center' });
        tx(ctx, 'null P', B(0.55, -0.55)[0] + 8, B(0.55, -0.55)[1] - 2, { size: 13.5, color: K.bad, align: 'left' });
        vec(ctx, ...B(0, 0), ...B(1, 2), K.v, { width: 3, head: 10 });
        tx(ctx, 'x', B(1, 2)[0] + 8, B(1, 2)[1] + 4, { size: 15, color: K.v, align: 'left' });
        const u = p.px;
        seg(ctx, ...B(1, 2), ...B(lerp(1, 2, u), lerp(2, 1, u)), C.GREY_B, { width: 1.5, dash: [4, 3] });
        fade(ctx, u, () => {
          vec(ctx, ...B(0, 0), ...B(2, 1), K.w, { width: 3, head: 10 });
          vec(ctx, ...B(0, 0), ...B(-1, 1), K.bad, { width: 3, head: 10 });
          tx(ctx, 'Px', B(2, 1)[0] + 2, B(2, 1)[1] - 14, { size: 15, color: K.w, align: 'center' });
          tx(ctx, 'x - Px', B(-1, 1)[0] - 6, B(-1, 1)[1] - 10, { size: 14, color: K.bad, align: 'right' });
        });
        tx(ctx, 'range P = span((2, 1))', 359, 296, { size: 13.5, color: K.w });
        tx(ctx, 'null P = span((-1, 1))', 359, 318, { size: 13.5, color: K.bad });
        tx(ctx, 'P =', 312, 357, { size: 14, color: K.T, align: 'right' });
        matrix(ctx, 320, 335, [['2/3', '2/3'], ['1/3', '1/3']], { cw: 44, ch: 22, size: 14, color: () => K.T, bg: (r, c) => (r === c ? K.hi : null) });
        tx(ctx, 'tr P = 2/3 + 1/3 = 1', 359, 400, { size: 13.5, color: K.s });
        tx(ctx, 'in the basis (2, 1), (-1, 1):', 359, 424, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'diag(1, 0),  tr P = 1 = dim range P', 359, 448, { size: 13.5, color: K.s, bold: true });
      });
      // ---- 8D.3
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 480, 50, 226, 422, { title: '8D.3  T^{5} = T', color: K.e });
        PC.draw(ctx);
        const Z = (x, y) => [PC.X(x), PC.Y(y)];
        for (let a = -1; a <= 2; a++) for (let b = -1; b <= 2; b++) dot(ctx, ...Z(a, b), C.GREY_C, 2);
        circ(ctx, ...Z(0, 0), PC.k, K.s, { dash: [5, 4], width: 1.3 });
        // complex example: 1, 1, i, i, -1 (and 0) added head to tail
        const steps = [[1, 0], [1, 0], [0, 1], [0, 1], [-1, 0]];
        const run = (pts, u, color) => {
          let x = 0, y = 0;
          pts.forEach(([dx, dy], i) => {
            const v = clamp(u * pts.length - i);
            if (v > 0) vec(ctx, ...Z(x, y), ...Z(x + dx, y + dy), color, { width: 2.6, head: 9, u: v });
            x += dx; y += dy;
          });
          return [x, y];
        };
        fade(ctx, 1 - p.r, () => {
          run(steps, p.pc, K.e);
          fade(ctx, clamp(p.pc * 5 - 4), () => {
            dot(ctx, ...Z(1, 2), K.hi, 6);
            tx(ctx, 'tr T = 1 + 2i', Z(1, 2)[0] - 10, Z(1, 2)[1] - 12, { size: 14, color: K.hi, align: 'right' });
          });
        });
        fade(ctx, p.r, () => {
          vec(ctx, ...Z(0, 0), ...Z(1, 0), K.e, { width: 2.6, head: 9 });
          vec(ctx, ...Z(0.94, 0), ...Z(0.94, 1), K.e, { width: 2.6, head: 9 });
          vec(ctx, ...Z(1.08, 1), ...Z(1.08, 0.04), K.e, { width: 2.6, head: 9 });
          tx(ctx, '+i', Z(0.94, 0.5)[0] - 6, Z(0.94, 0.5)[1], { size: 13.5, color: K.e, align: 'right' });
          tx(ctx, '-i', Z(1.08, 0.5)[0] + 6, Z(1.08, 0.5)[1], { size: 13.5, color: K.e, align: 'left' });
          dot(ctx, ...Z(1, 0), K.hi, 6);
          tx(ctx, 'tr T = 1', Z(1, 0)[0] + 16, Z(1, 0)[1] + 30, { size: 14, color: K.hi, align: 'left' });
        });
        [[0, 0, '0', -6, -10, 'right'], [1, 0, '1', 6, 14, 'left'], [-1, 0, '-1', -6, -10, 'right'],
          [0, 1, 'i', -7, -6, 'right'], [0, -1, '-i', -7, 8, 'right']].forEach(([a, b, l, dx, dy, al]) => {
          dot(ctx, ...Z(a, b), K.e, 5);
          tx(ctx, l, Z(a, b)[0] + dx, Z(a, b)[1] + dy, { size: 14, color: K.e, align: al });
        });
        tx(ctx, 'λ^{5} = λ ⇒ λ ∈ {0, 1, -1, i, -i}', 593, 294, { size: 13.5, color: K.e });
        fade(ctx, 1 - p.r, () => {
          tx(ctx, 'F = C, for example', 593, 320, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'T = diag(1, 1, i, i, -1, 0)', 593, 344, { size: 13.5, color: K.T });
          tx(ctx, 'tr T = 1 + 1 + i + i - 1 + 0', 593, 370, { size: 13.5, color: K.s });
          tx(ctx, '= 1 + 2i', 593, 394, { size: 13.5, color: K.s });
          tx(ctx, 'Re(tr T) = 1,  Im(tr T) = 2', 593, 422, { size: 13.5, color: K.s, bold: true });
          tx(ctx, 'both integers', 593, 446, { size: 13.5, color: K.s });
        });
        fade(ctx, p.r, () => {
          tx(ctx, 'F = R:  M(T) =', 600, 344, { size: 13.5, color: K.T, align: 'right' });
          matrix(ctx, 608, 318, [['1', '0', '0'], ['0', '0', '-1'], ['0', '1', '0']], { cw: 26, ch: 18, size: 13, color: () => K.T, bg: (r, c) => (r === c ? K.hi : null) });
          tx(ctx, 'T_{C}: eigenvalues 1, i, -i', 593, 396, { size: 13.5, color: K.e });
          tx(ctx, 'tr T = tr T_{C} = 1 + i - i = 1', 593, 420, { size: 13.5, color: K.s });
          tx(ctx, 'Re(tr T) = 1,  Im(tr T) = 0', 593, 446, { size: 13.5, color: K.s, bold: true });
        });
      });
      // ---- 8D.4
      fade(ctx, 0.55 + 0.45 * p.d, () => {
        panel(ctx, 714, 50, 226, 422, { title: '8D.4  tr(T^{*}) = conj(tr T)', color: K.phi });
        PD.draw(ctx);
        const Z = (x, y) => [PD.X(x), PD.Y(y)];
        seg(ctx, PD.x, PD.Y(0), PD.x + PD.w, PD.Y(0), K.hi, { width: 1.4, dash: [2, 4] });
        const u = p.pd;
        vec(ctx, ...Z(0, 0), ...Z(1, 2), K.T, { width: 2.6, head: 9 });
        vec(ctx, ...Z(1, 2), ...Z(3, 1), K.T, { width: 2.6, head: 9 });
        dot(ctx, ...Z(3, 1), K.T, 5);
        tx(ctx, '1 + 2i', Z(1, 2)[0] + 8, Z(1, 2)[1] - 4, { size: 13.5, color: K.T, align: 'left' });
        tx(ctx, 'tr T = 3 + i', Z(3, 1)[0] - 6, Z(3, 1)[1] + 18, { size: 14, color: K.T, align: 'right' });
        fade(ctx, u, () => {
          vec(ctx, ...Z(0, 0), ...Z(1, -2), K.phi, { width: 2.6, head: 9, u: clamp(2 * u) });
          vec(ctx, ...Z(1, -2), ...Z(3, -1), K.phi, { width: 2.6, head: 9, u: clamp(2 * u - 1) });
          seg(ctx, ...Z(3, 1), ...Z(3, -1), K.hi, { width: 1.4, dash: [4, 3] });
          seg(ctx, ...Z(1, 2), ...Z(1, -2), K.hi, { width: 1.1, dash: [2, 4] });
          dot(ctx, ...Z(3, -1), K.phi, 5);
          tx(ctx, '1 - 2i', Z(1, -2)[0] + 8, Z(1, -2)[1] + 6, { size: 13.5, color: K.phi, align: 'left' });
          tx(ctx, 'tr T^{*} = 3 - i', Z(3, -1)[0] - 6, Z(3, -1)[1] - 12, { size: 14, color: K.phi, align: 'right' });
        });
        tx(ctx, 'M(T)', 770, 292, { size: 14, color: K.T });
        matrix(ctx, 726, 302, [['1+2i', '3'], ['i', '2-i']], { cw: 44, ch: 22, size: 13.5, color: () => K.T, bg: (r, c) => (r === c ? K.T : null) });
        tx(ctx, 'M(T^{*})', 882, 292, { size: 14, color: K.phi });
        matrix(ctx, 838, 302, [['1-2i', '-i'], ['3', '2+i']], { cw: 44, ch: 22, size: 13.5, color: () => K.phi, bg: (r, c) => (r === c ? K.phi : null) });
        tx(ctx, '⟨T^{*}e_{k}, e_{k}⟩ = ⟨e_{k}, Te_{k}⟩', 827, 372, { size: 13.5, color: K.phi });
        tx(ctx, '= conj⟨Te_{k}, e_{k}⟩', 827, 396, { size: 13.5, color: K.phi });
        tx(ctx, 'tr T = (1 + 2i) + (2 - i) = 3 + i', 827, 422, { size: 13, color: K.T });
        tx(ctx, 'tr T^{*} = 3 - i = conj(tr T)', 827, 448, { size: 14, color: K.s, bold: true });
      });
    }, { a: 1, b: 0, c: 0, d: 0, pr: 0, px: 1, pc: 1, r: 0, pd: 1 });
    const n = F.note(s, 'For k ≥ 2, ⟨e_{k}, v⟩ = 0 ⇒ Te_{k} = 0; by 8.55, tr T = ⟨Te_{1}, e_{1}⟩ = ⟨⟨e_{1}, v⟩w, e_{1}⟩ = ⟨w, v⟩.');
    s.step('8D.1 For Tu = ⟨u, v⟩w on IPS V: if v = 0, T = 0 and ⟨w, 0⟩ = 0; if v ≠ 0, extend e<sub>1</sub> = v/‖v‖ to an orthonormal basis e<sub>1</sub>, …, e<sub>n</sub> of V.', t => {
      t.to(L, { pr: 1 }, { dur: 1.2 });
      F.say(t, n, 'For k ≥ 2, ⟨e_{k}, v⟩ = 0 ⇒ Te_{k} = 0; by 8.55, tr T = ⟨Te_{1}, e_{1}⟩ = ⟨⟨e_{1}, v⟩w, e_{1}⟩ = ⟨w, v⟩.');
    });
    s.step('8D.2 Suppose P ∈ L(V) satisfies P<sup>2</sup> = P (general vector space V, R or C): V = range P ⊕ null P.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.7 });
      t.set(L, { px: 0 });
      t.then(0.1);
      t.to(L, { px: 1 }, { dur: 1.2 });
      F.say(t, n, 'Pick basis u_{1}, …, u_{r} of range P (Pu_{j} = u_{j}) and w_{1}, …, w_{n−r} of null P (Pw_{k} = 0): tr P = r = dim range P.');
    });
    s.step('8D.3 Suppose T<sup>5</sup> = T: if F = C, every eigenvalue λ of T satisfies λ<sup>5</sup> = λ ⇒ λ(λ<sup>4</sup> − 1) = 0, so λ is in {0, 1, −1, i, −i}.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.7 });
      t.set(L, { pc: 0 });
      t.then(0.1);
      t.to(L, { pc: 1 }, { dur: 2, ease: 'linear' });
      F.say(t, n, 'By 8.52, tr T = sum d_{k} λ_{k} is an integer combination of {0, 1, −1, i, −i}, so Re(tr T) and Im(tr T) are integers.');
    });
    s.step('8D.3 If F = R, complexify T to T<sub>C</sub> on V<sub>C</sub> (Ex 5A.17): M(T<sub>C</sub>) = M(T) in a real basis, so tr T<sub>C</sub> = tr T and (T<sub>C</sub>)<sup>5</sup> = T<sub>C</sub>.', t => {
      t.to(L, { r: 1 }, { dur: 1 });
      F.say(t, n, 'Applying the F = C result to T_{C} shows tr T is a real integer (Im(tr T) = 0 because tr T is in R).');
    });
    s.step('8D.4 Choose any ONB e<sub>1</sub>, …, e<sub>n</sub> of IPS V and apply Proposition 8.55 to T<sup>∗</sup>:', t => {
      t.to(L, { c: 0, d: 1 }, { dur: 0.7 });
      t.set(L, { pd: 0 });
      t.then(0.1);
      t.to(L, { pd: 1 }, { dur: 1.4 });
      F.say(t, n, 'tr(T^{∗}) = Σ_{k=1}^{n} ⟨T^{∗} e_{k}, e_{k}⟩ = Σ_{k=1}^{n} ⟨e_{k}, Te_{k}⟩ = Σ_{k=1}^{n} conj(⟨Te_{k}, e_{k}⟩) = conj(tr T).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 8D.5-8D.8
  (function () {
    if (!document.getElementById('s-8d5-8d8-positivity-projections-and-eig36')) return;
    const s = new Scene('#s-8d5-8d8-positivity-projections-and-eig36');
    F.title(s, 'Exercises 8D.5-8D.8: positivity, tr(PQ) ≥ 0, a third eigenvalue, and a product trap');
    // 8D.5: T_s = s [[1.5, 0.5], [0.5, 1.5]] has eigenvalues 2s, s on e_1 = (1, 1)/√2, e_2 = (-1, 1)/√2.
    const PA = plane({ x: 22, y: 78, w: 260, h: 180, xr: [-2.6, 2.6], yr: [-1.8, 1.8] });
    const r2 = Math.SQRT1_2, e1 = [r2, r2], e2 = [-r2, r2];
    // 8D.6: U at 15°, W at 60° (angle 45°), v = 1.6u + 0.8u^perp, Pv = 1.6u, ||QPv|| = 1.6 cos 45° = 1.131, PQPv = 0.8u.
    const PB = plane({ x: 310, y: 76, w: 296, h: 196, xr: [-0.6, 2.2], yr: [-0.4, 1.6] });
    const uU = ud(15), uP = ud(105), uW = ud(60);
    const vv = [1.6 * uU[0] + 0.8 * uP[0], 1.6 * uU[1] + 0.8 * uP[1]];
    const Pv = [1.6 * uU[0], 1.6 * uU[1]], cq = 1.6 * Math.cos(PI / 4);
    const QPv = [cq * uW[0], cq * uW[1]], PQPv = [0.8 * uU[0], 0.8 * uU[1]];
    // 8D.7: number line from -52 to 44.
    const NX = v => 646 + (v + 52) * 280 / 96;
    const L = F.layer(s, (ctx, p) => {
      // ---- 8D.5
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 12, 50, 280, 422, { title: '8D.5  T ≥ 0 and tr T = 0', color: K.v });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        const sc = p.s, M = (k) => [[1.5 * k, 0.5 * k], [0.5 * k, 1.5 * k]];
        circ(ctx, ...A(0, 0), PA.k, K.s, { dash: [5, 4], width: 1.3 });
        fade(ctx, 1 - sc, () => ell(ctx, PA, M(1), K.w, { dash: [5, 4], width: 1.3 }));
        if (sc > 0.01) ell(ctx, PA, M(sc), K.w, { fill: K.w, fa: 0.12 });
        vec(ctx, ...A(0, 0), ...A(...e1), K.v, { width: 3, head: 9 });
        vec(ctx, ...A(0, 0), ...A(...e2), K.v, { width: 3, head: 9 });
        tx(ctx, 'e_{1}', A(...e1)[0] + 10, A(...e1)[1] + 6, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', A(...e2)[0] - 8, A(...e2)[1] + 6, { size: 14, color: K.v, align: 'right' });
        if (sc > 0.02) {
          vec(ctx, ...A(0, 0), ...A(2 * sc * e1[0], 2 * sc * e1[1]), K.w, { width: 2, head: 8 });
          vec(ctx, ...A(0, 0), ...A(sc * e2[0], sc * e2[1]), K.w, { width: 2, head: 8 });
        }
        fade(ctx, sc, () => {
          tx(ctx, 'Te_{1} = 2e_{1}', A(2 * e1[0], 2 * e1[1])[0] + 6, A(2 * e1[0], 2 * e1[1])[1] + 4, { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, 'Te_{2} = e_{2}', A(-1.4, 1.2)[0], A(-1.4, 1.2)[1], { size: 13.5, color: K.w, align: 'right' });
        });
        fade(ctx, clamp(1 - sc * 8), () => {
          dot(ctx, ...A(0, 0), K.bad, 6);
          tx(ctx, 'T = 0', A(0, 0)[0] + 10, A(0, 0)[1] + 18, { size: 14.5, color: K.bad, align: 'left', bold: true });
        });
        // the eigenvalues as stacked bars: tr T = λ_1 + λ_2
        const B0 = 44, ks = 70, by = 330;
        tx(ctx, 'Te_{k} = λ_{k}e_{k},  every λ_{k} ≥ 0', 152, 290, { size: 13.5, color: K.e });
        seg(ctx, B0, by, B0 + 3.3 * ks, by, C.GREY_C, { width: 1.3 });
        [0, 1, 2, 3].forEach(k => { seg(ctx, B0 + k * ks, by - 4, B0 + k * ks, by + 4, C.GREY_C, { width: 1.2 }); tx(ctx, String(k), B0 + k * ks, by + 15, { size: 13, color: C.GREY_B, font: 'sans' }); });
        ctx.save(); ctx.fillStyle = K.e; ctx.globalAlpha *= 0.85; ctx.fillRect(B0, by - 16, 2 * sc * ks, 11);
        ctx.globalAlpha *= 0.5; ctx.fillRect(B0 + 2 * sc * ks, by - 16, sc * ks, 11); ctx.restore();
        seg(ctx, B0 + 3 * sc * ks, by - 24, B0 + 3 * sc * ks, by + 2, K.hi, { width: 2 });
        tx(ctx, 'tr T', B0 + 3 * sc * ks + 4, by - 26, { size: 13, color: K.hi, align: 'left' });
        tx(ctx, `λ_{1} = ${f2(2 * sc)},   λ_{2} = ${f2(sc)}`, 152, 370, { size: 13.5, color: K.e });
        tx(ctx, `tr T = λ_{1} + λ_{2} = ${f2(3 * sc)}`, 152, 394, { size: 13.5, color: K.s });
        fade(ctx, clamp(1 - sc * 6), () => {
          tx(ctx, 'tr T = 0 and λ_{k} ≥ 0 ⇒ λ_{1} = λ_{2} = 0', 152, 422, { size: 13.5, color: K.s });
          tx(ctx, 'Te_{k} = 0 on a basis ⇒ T = 0', 152, 448, { size: 14, color: K.bad, bold: true });
        });
      });
      // ---- 8D.6
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 300, 50, 316, 422, { title: '8D.6  orthogonal projections P = P_{U}, Q = P_{W}', color: K.U });
        PB.draw(ctx);
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        line(ctx, PB, ...uU, K.U, { width: 2.4 });
        line(ctx, PB, ...uW, C.PURPLE, { width: 2.4 });
        tx(ctx, 'U', B(2.1 * uU[0], 2.1 * uU[1])[0] - 4, B(2.1 * uU[0], 2.1 * uU[1])[1] - 12, { size: 15, color: K.U });
        tx(ctx, 'W', B(1.75 * uW[0], 1.75 * uW[1])[0] + 12, B(1.75 * uW[0], 1.75 * uW[1])[1], { size: 15, color: C.PURPLE, align: 'left' });
        ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 1.4; ctx.beginPath();
        ctx.arc(...B(0, 0), 34, -60 * PI / 180, -15 * PI / 180); ctx.stroke(); ctx.restore();
        tx(ctx, '45°', B(0, 0)[0] + 44, B(0, 0)[1] - 22, { size: 13, color: K.hi, align: 'left' });
        vec(ctx, ...B(0, 0), ...B(...vv), K.v, { width: 3, head: 10 });
        tx(ctx, 'v', B(...vv)[0] + 6, B(...vv)[1] - 6, { size: 15, color: K.v, align: 'left' });
        seg(ctx, ...B(...vv), ...B(...Pv), C.GREY_B, { width: 1.3, dash: [4, 3] });
        ra(ctx, ...B(...Pv), ...B(...vv), ...B(0, 0), C.GREY_B, 7);
        vec(ctx, ...B(0, 0), ...B(...Pv), K.w, { width: 3, head: 10 });
        tx(ctx, 'Pv', B(...Pv)[0] + 8, B(...Pv)[1] + 10, { size: 14.5, color: K.w, align: 'left' });
        const u = p.ps;
        fade(ctx, clamp(2 * u), () => {
          seg(ctx, ...B(...Pv), ...B(...QPv), C.GREY_B, { width: 1.3, dash: [4, 3] });
          ra(ctx, ...B(...QPv), ...B(...Pv), ...B(0, 0), C.GREY_B, 7);
          vec(ctx, ...B(0, 0), ...B(...QPv), K.w, { width: 3, head: 10, u: clamp(2 * u) });
          tx(ctx, 'QPv', B(...QPv)[0] - 8, B(...QPv)[1] - 4, { size: 14.5, color: K.w, align: 'right' });
        });
        fade(ctx, clamp(2 * u - 1), () => {
          seg(ctx, ...B(...QPv), ...B(...PQPv), C.GREY_B, { width: 1.3, dash: [4, 3] });
          vec(ctx, ...B(0, 0), ...B(...PQPv), K.T, { width: 3.4, head: 10 });
          tx(ctx, 'PQPv = 0.5Pv', B(...PQPv)[0] + 4, B(...PQPv)[1] + 24, { size: 13.5, color: K.T, align: 'left' });
        });
        tx(ctx, 'P^{2} = P = P^{*},   Q^{2} = Q = Q^{*}', 458, 292, { size: 13.5, color: K.U });
        fade(ctx, 0.45 + 0.55 * p.cy, () => {
          tx(ctx, 'tr(PQ) = tr(P^{2}Q) = tr(P(PQ))', 458, 318, { size: 14, color: K.T });
          tx(ctx, '= tr((PQ)P) = tr(PQP)', 458, 342, { size: 14, color: K.T });
          tx(ctx, 'here PQP = cos^{2}45° P,  tr(PQ) = 0.5', 458, 366, { size: 13.5, color: K.s });
        });
        fade(ctx, 0.45 + 0.55 * clamp(2 * u - 1), () => {
          tx(ctx, '||Pv|| = 1.6,  ||QPv|| = 1.6 cos 45° ≈ 1.13', 458, 394, { size: 13.5, color: K.w });
          tx(ctx, '⟨PQPv, v⟩ = ||QPv||^{2} = 1.28 ≥ 0', 458, 418, { size: 13.5, color: K.s });
          tx(ctx, 'PQP ≥ 0 ⇒ tr(PQ) = tr(PQP) ≥ 0', 458, 446, { size: 14, color: K.s, bold: true });
        });
      });
      // ---- 8D.7
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 624, 50, 324, 262, { title: '8D.7  the third eigenvalue from the trace', color: K.e });
        tx(ctx, 'M =', 722, 111, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 730, 78, [['51', '-12', '-21'], ['60', '-40', '-28'], ['57', '-68', '1']], { cw: 42, ch: 22, size: 14, color: (r, c) => (r === c ? K.hi : K.T), bg: (r, c) => (r === c ? K.hi : null) });
        tx(ctx, 'tr M = 51 + (-40) + 1 = 12', 786, 164, { size: 14, color: K.s });
        const by = 238;
        seg(ctx, NX(-52), by, NX(44), by, C.GREY_C, { width: 1.3 });
        [-48, -24, 0, 12, 24, 36].forEach(v => { seg(ctx, NX(v), by - 4, NX(v), by + 4, C.GREY_C, { width: 1.2 }); tx(ctx, String(v), NX(v), by + 15, { size: 13, color: v === 12 ? K.hi : C.GREY_B, font: 'sans' }); });
        const u = p.ev;
        vec(ctx, NX(0), 224, NX(-48), 224, K.e, { width: 2.6, head: 9, u: clamp(3 * u) });
        vec(ctx, NX(-48), 210, NX(-24), 210, K.e, { width: 2.6, head: 9, u: clamp(3 * u - 1) });
        vec(ctx, NX(-24), 196, NX(12), 196, K.hi, { width: 2.8, head: 9, u: clamp(3 * u - 2) });
        fade(ctx, clamp(3 * u), () => tx(ctx, '-48', NX(0) + 6, 224, { size: 13, color: K.e, font: 'sans', align: 'left' }));
        fade(ctx, clamp(3 * u - 1), () => tx(ctx, '+24', NX(-48) - 5, 210, { size: 13, color: K.e, font: 'sans', align: 'right' }));
        fade(ctx, clamp(3 * u - 2), () => tx(ctx, '+λ_{3} = +36', NX(-24) - 6, 196, { size: 13.5, color: K.hi, align: 'right' }));
        seg(ctx, NX(12), 190, NX(12), by, K.hi, { width: 1.4, dash: [3, 3] });
        tx(ctx, '-48 + 24 + λ_{3} = 12 ⇒ λ_{3} = 36', 786, 274, { size: 14, color: K.e, bold: true });
        tx(ctx, 'check: the eigenvalues of M are -48, 24, 36', 786, 296, { size: 13, color: C.GREY_B });
      });
      // ---- 8D.8
      fade(ctx, 0.55 + 0.45 * p.d, () => {
        panel(ctx, 624, 320, 324, 152, { title: '8D.8  tr(ST) = (tr S)(tr T) fails', color: K.bad });
        tx(ctx, 'S = T = I =', 716, 374, { size: 14, color: K.T, align: 'right' });
        matrix(ctx, 724, 352, [['1', '0'], ['0', '1']], { cw: 30, ch: 22, size: 14, color: (r, c) => (r === c ? K.hi : K.T) });
        tx(ctx, 'ST = I =', 850, 374, { size: 14, color: K.T, align: 'right' });
        matrix(ctx, 858, 352, [['1', '0'], ['0', '1']], { cw: 30, ch: 22, size: 14, color: (r, c) => (r === c ? K.hi : K.T) });
        tx(ctx, 'tr(ST) = tr(I) = 1 + 1 = 2', 786, 420, { size: 14, color: K.s });
        tx(ctx, '(tr S)(tr T) = 2 · 2 = 4 ≠ 2', 786, 448, { size: 14.5, color: K.bad, bold: true });
      });
    }, { a: 1, b: 0, c: 0, d: 0, s: 1, cy: 0, ps: 1, ev: 1 });
    const n = F.note(s, 'By 8.55, 0 = tr T = Σ_{k=1}^{n} ⟨Te_{k}, e_{k}⟩ = λ_{1} + ⋯ + λ_{n}; since every λ_{k} ≥ 0, all λ_{k} = 0 and T = 0.');
    s.step('8D.5 Let T ∈ L(V) be positive with tr T = 0: by Theorem 7.38(b), V has an ONB e<sub>1</sub>, …, e<sub>n</sub> with Te<sub>k</sub> = λ<sub>k</sub> e<sub>k</sub> and every λ<sub>k</sub> ≥ 0.', t => {
      t.then(0.3);
      t.to(L, { s: 0 }, { dur: 2 });
      F.say(t, n, 'By 8.55, 0 = tr T = Σ_{k=1}^{n} ⟨Te_{k}, e_{k}⟩ = λ_{1} + ⋯ + λ_{n}; since every λ_{k} ≥ 0, all λ_{k} = 0 and T = 0.');
    });
    s.step('8D.6 Let P = P<sub>U</sub> and Q = P<sub>W</sub> be orthogonal projections on V: by Ex 6C.9 & 7A.3, P<sup>2</sup> = P = P<sup>∗</sup> and Q<sup>2</sup> = Q = Q<sup>∗</sup>.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.7 });
      t.to(L, { cy: 1 }, { dur: 1 });
      F.say(t, n, 'Use P = P^{2} and cyclic trace 8.56(c): tr(PQ) = tr(P^{2} Q) = tr(P(PQ)) = tr((PQ)P) = tr(PQP).');
    });
    s.step('8D.6 Check PQP is a positive operator: (PQP)<sup>∗</sup> = P<sup>∗</sup> Q<sup>∗</sup> P<sup>∗</sup> = PQP, and for every v ∈ V, ⟨(PQP)v, v⟩ = ⟨Q(Pv), P<sup>∗</sup> v⟩ = ⟨Q<sup>2</sup>(Pv), Pv⟩ = ⟨Q(Pv), Q<sup>∗</sup>(Pv)⟩ = ‖QPv‖<sup>2</sup> ≥ 0, so tr(PQ) = tr(PQP) ≥ 0.', t => {
      t.set(L, { ps: 0 });
      t.to(L, { ps: 1 }, { dur: 2 });
      F.say(t, n, '');
    });
    s.step('8D.7 Matrix M = [[51, −12, −21], [60, −40, −28], [57, −68, 1]] on C<sup>3</sup> has given eigenvalues −48 and 24; find the third.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.7 });
      t.set(L, { ev: 0 });
      t.then(0.1);
      t.to(L, { ev: 1 }, { dur: 2, ease: 'linear' });
      F.say(t, n, 'tr M = 51 + (−40) + 1 = 12; by Theorem 8.52, −48 + 24 + λ_{3} = 12 ⇒ λ_{3} = 36.');
    });
    s.step('8D.8 Counterexample to tr(ST) = (tr S)(tr T): take V = F<sup>2</sup> and S = T = I:', t => {
      t.to(L, { c: 0, d: 1 }, { dur: 0.8 });
      F.say(t, n, 'tr(ST) = tr(I) = 2, whereas (tr S)(tr T) = 2 · 2 = 4 ≠ 2.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 8D.9-8D.10
  (function () {
    if (!document.getElementById('s-8d9-8d10-nondegeneracy-and-uniqueness')) return;
    const s = new Scene('#s-8d9-8d10-nondegeneracy-and-uniqueness');
    F.title(s, 'Exercises 8D.9-8D.10: matrix units test every entry and pin the trace down');
    // 8D.9 example: M = [[2, -1, 4], [0, 3, 5], [7, -2, 1]]; E_{1,3} M has row 1 = row 3 of M, so tr(S_{1,3}T) = 7 = M_{3,1}.
    const Mx = [['2', '-1', '4'], ['0', '3', '5'], ['7', '-2', '1']];
    const EM = [['7', '-2', '1'], ['0', '0', '0'], ['0', '0', '0']];
    const L = F.layer(s, (ctx, p) => {
      // ---- 8D.9
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 12, 50, 440, 422, { title: '8D.9  tr(ST) = 0 for every S ⇒ T = 0', color: K.T });
        const hl = p.h;
        tx(ctx, 'M(S_{1,3}) = E_{1,3}', 76, 88, { size: 13.5, color: K.T });
        matrix(ctx, 34, 100, [['0', '0', '1'], ['0', '0', '0'], ['0', '0', '0']], { cw: 28, ch: 28, size: 14, color: (r, c) => (r === 0 && c === 2 ? K.hi : C.GREY_C) });
        tx(ctx, '·', 132, 142, { size: 22, color: C.GREY_A });
        tx(ctx, 'M = M(T)', 197, 88, { size: 13.5, color: K.T });
        matrix(ctx, 146, 100, Mx, { cw: 34, ch: 28, size: 14, color: (r, c) => (r === 2 ? K.v : K.T), bg: (r, c) => (r === 2 && hl > 0.5 ? K.v : null) });
        tx(ctx, '=', 266, 142, { size: 20, color: C.GREY_A });
        tx(ctx, 'M(S_{1,3}T)', 331, 88, { size: 13.5, color: K.T });
        fade(ctx, 0.3 + 0.7 * hl, () => {
          matrix(ctx, 280, 100, EM, { cw: 34, ch: 28, size: 14, color: (r, c) => (r === 0 ? (c === 0 ? K.hi : K.v) : C.GREY_C), bg: (r, c) => (r === 0 && c === 0 ? K.hi : null) });
        });
        fade(ctx, hl, () => {
          circ(ctx, 163, 170, 14, K.hi, { width: 2 });
          circ(ctx, 297, 114, 14, K.hi, { width: 2 });
          bow(ctx, 248, 170, 282, 132, K.v, { bend: -26, width: 1.6, head: 7 });
          tx(ctx, 'row 3 of M becomes row 1', 331, 200, { size: 13, color: K.v, align: 'center' });
        });
        tx(ctx, 'S_{1,3}: v_{3} ↦ v_{1}, other v_{i} ↦ 0', 232, 224, { size: 13.5, color: K.T });
        tx(ctx, 'S_{1,3}Tv_{1} = M_{3,1}v_{1} = 7v_{1}', 232, 247, { size: 13.5, color: K.v });
        tx(ctx, 'tr(S_{1,3}T) = 7 = M_{3,1};  in general tr(S_{k,j}T) = M_{j,k}', 232, 271, { size: 13.5, color: K.s, bold: true });
        // the test grid: every entry M_{j,k} is read off by S_{k,j}
        seg(ctx, 30, 289, 434, 289, C.GREY_D, { width: 1 });
        tx(ctx, 'If tr(ST) = 0 for every S:', 232, 306, { size: 13.5, color: C.GREY_A });
        const x0 = 46, y0 = 322, cw = 62, ch = 34;
        ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.8; ctx.beginPath();
        ctx.moveTo(x0 + 7, y0); ctx.lineTo(x0, y0); ctx.lineTo(x0, y0 + 3 * ch); ctx.lineTo(x0 + 7, y0 + 3 * ch);
        ctx.moveTo(x0 + 3 * cw - 7, y0); ctx.lineTo(x0 + 3 * cw, y0); ctx.lineTo(x0 + 3 * cw, y0 + 3 * ch); ctx.lineTo(x0 + 3 * cw - 7, y0 + 3 * ch);
        ctx.stroke(); ctx.restore();
        for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) {
          const z = clamp(p.z * 10 - (3 * j + k)), cx = x0 + k * cw + cw / 2, cy = y0 + j * ch + ch / 2 + 1;
          fade(ctx, 1 - z, () => tx(ctx, `M_{${j + 1},${k + 1}}`, cx, cy, { size: 14, color: K.T }));
          fade(ctx, z, () => tx(ctx, '0', cx, cy, { size: 15, color: K.bad, bold: true }));
        }
        tx(ctx, 'test S = S_{k,j}:', 336, 344, { size: 13.5, color: K.T });
        tx(ctx, 'M_{j,k} = tr(S_{k,j}T)', 336, 368, { size: 13.5, color: K.s });
        tx(ctx, '= 0 for all j, k', 336, 392, { size: 13.5, color: K.s });
        fade(ctx, 0.35 + 0.65 * clamp(p.z * 10 - 8), () => tx(ctx, 'M(T) = 0 ⇒ T = 0', 232, 450, { size: 15, color: K.bad, bold: true }));
      });
      // ---- 8D.10
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 460, 50, 488, 422, { title: '8D.10  τ(ST) = τ(TS) and τ(I) = n force τ = tr', color: K.phi });
        tx(ctx, 'E_{a,b}E_{c,d} = δ_{b,c}E_{a,d}   (here n = 3)', 704, 90, { size: 13.5, color: C.GREY_A });
        const gw = 39, op = (str, x, y, col) => tx(ctx, str, x, y, { size: 17, color: col || C.GREY_A });
        // row 1: E11 E12 - E12 E11 = E12 - 0 = E12
        fade(ctx, 0.4 + 0.6 * p.h1, () => {
          let x = 486; const y = 108, yc = y + gw / 2 + 1;
          mini(ctx, x, y, [[0, 0]], K.T); x += gw + 4; op('·', x + 3, yc); x += 10;
          mini(ctx, x, y, [[0, 1]], K.T); x += gw + 8; op('-', x + 4, yc); x += 16;
          mini(ctx, x, y, [[0, 1]], K.T); x += gw + 4; op('·', x + 3, yc); x += 10;
          mini(ctx, x, y, [[0, 0]], K.T); x += gw + 8; op('=', x + 5, yc); x += 18;
          mini(ctx, x, y, [[0, 1]], K.hi); x += gw + 8; op('-', x + 4, yc); x += 16;
          mini(ctx, x, y, [], K.T); x += gw + 8; op('=', x + 5, yc); x += 18;
          mini(ctx, x, y, [[0, 1]], K.hi);
          tx(ctx, 'E_{1,1}E_{1,2} - E_{1,2}E_{1,1} = E_{1,2} - 0 = E_{1,2}', 704, 166, { size: 13.5, color: K.T });
        });
        // row 2: E21 E12 - E12 E21 = E22 - E11
        fade(ctx, 0.4 + 0.6 * p.h2, () => {
          let x = 536; const y = 186, yc = y + gw / 2 + 1;
          mini(ctx, x, y, [[1, 0]], K.T); x += gw + 4; op('·', x + 3, yc); x += 10;
          mini(ctx, x, y, [[0, 1]], K.T); x += gw + 8; op('-', x + 4, yc); x += 16;
          mini(ctx, x, y, [[0, 1]], K.T); x += gw + 4; op('·', x + 3, yc); x += 10;
          mini(ctx, x, y, [[1, 0]], K.T); x += gw + 8; op('=', x + 5, yc); x += 18;
          mini(ctx, x, y, [[1, 1]], K.hi); x += gw + 8; op('-', x + 4, yc); x += 16;
          mini(ctx, x, y, [[0, 0]], K.hi);
          tx(ctx, 'E_{2,1}E_{1,2} - E_{1,2}E_{2,1} = E_{2,2} - E_{1,1}', 704, 244, { size: 13.5, color: K.T });
        });
        seg(ctx, 478, 262, 930, 262, C.GREY_D, { width: 1 });
        // the table of τ(E_{j,k})
        tx(ctx, 'τ(E_{j,k})', 572, 282, { size: 14, color: K.phi });
        const x0 = 506, y0 = 296, cw = 44, ch = 38;
        for (let j = 0; j < 3; j++) {
          tx(ctx, `j = ${j + 1}`, x0 - 4, y0 + j * ch + ch / 2 + 1, { size: 13, color: C.GREY_B, align: 'right', font: 'sans' });
          for (let k = 0; k < 3; k++) {
            const bx = x0 + k * cw, byy = y0 + j * ch, cx = bx + cw / 2, cy = byy + ch / 2 + 1, dg = j === k;
            const set = dg ? p.g : p.o;
            box(ctx, bx, byy, cw, ch, dg ? K.phi : C.GREY_C, { width: 1.2, fill: dg ? K.phi : null, fa: 0.08 });
            fade(ctx, 1 - set, () => tx(ctx, '?', cx, cy, { size: 15, color: C.GREY_B, font: 'sans' }));
            if (!dg) fade(ctx, set, () => tx(ctx, '0', cx, cy, { size: 15, color: K.bad, bold: true }));
            else {
              fade(ctx, set * (1 - p.one), () => tx(ctx, 'c', cx, cy, { size: 16, color: K.phi, bold: true }));
              fade(ctx, p.one, () => tx(ctx, '1', cx, cy, { size: 16, color: K.s, bold: true }));
            }
          }
        }
        for (let k = 0; k < 3; k++) tx(ctx, `k = ${k + 1}`, x0 + k * cw + cw / 2, y0 + 3 * ch + 14, { size: 13, color: C.GREY_B, font: 'sans' });
        const tX = 808;
        fade(ctx, 0.3 + 0.7 * p.o, () => tx(ctx, 'j ≠ k:  τ(E_{j,k}) = 0', tX, 300, { size: 13.5, color: K.bad }));
        fade(ctx, 0.3 + 0.7 * p.g, () => tx(ctx, 'τ(E_{j,j}) = τ(E_{1,1}) = c', tX, 326, { size: 13.5, color: K.phi }));
        fade(ctx, 0.3 + 0.7 * p.one, () => {
          tx(ctx, 'I = E_{1,1} + E_{2,2} + E_{3,3}', tX, 356, { size: 13.5, color: K.T });
          tx(ctx, 'τ(I) = 3 = 3c ⇒ c = 1', tX, 380, { size: 13.5, color: K.s });
          tx(ctx, 'τ(T) = Σ_{j,k} M_{j,k} τ(E_{j,k})', tX, 412, { size: 13.5, color: K.phi });
          tx(ctx, '= Σ_{j} M_{j,j} = tr T', tX, 438, { size: 15, color: K.s, bold: true });
        });
      });
    }, { a: 1, b: 0, h: 0, z: 0, h1: 0, h2: 0, o: 0, g: 0, one: 0 });
    const n = F.note(s, 'Then S_{k,j} T(v_{k}) = M_{j,k} v_{k} and S_{k,j} T maps every v_{i} into span(v_{k}), so tr(S_{k,j} T) = M_{j,k}.');
    s.step('8D.9 Fix a basis v<sub>1</sub>, …, v<sub>n</sub> of V (M = M(T)) and define matrix-unit operators S<sub>k,j</sub> ∈ L(V) by S<sub>k,j</sub>(v<sub>j</sub>) = v<sub>k</sub> and S<sub>k,j</sub>(v<sub>i</sub>) = 0 for i ≠ j.', t => {
      t.to(L, { h: 1 }, { dur: 1.2 });
      F.say(t, n, 'Then S_{k,j} T(v_{k}) = M_{j,k} v_{k} and S_{k,j} T maps every v_{i} into span(v_{k}), so tr(S_{k,j} T) = M_{j,k}.');
    });
    s.step('8D.9 Since tr(ST) = 0 for all S ∈ L(V), testing every S = S<sub>k,j</sub> gives M<sub>j,k</sub> = 0 for all j, k.', t => {
      t.to(L, { z: 1 }, { dur: 2, ease: 'linear' });
      F.say(t, n, 'Hence M(T) = 0 ⇒ T = 0.');
    });
    s.step('8D.10 Let τ : L(V) → F be linear with τ(ST) = τ(TS) (so τ(ST − TS) = 0) and τ(I) = dim V = n; let E<sub>j,k</sub> be the operators with matrix-unit matrices.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.7 });
      t.to(L, { h1: 1 }, { dur: 1 });
      F.say(t, n, 'Note E_{a,b} E_{c,d} = δ_{b,c} E_{a,d}; for any j ≠ k, E_{j,j} E_{j,k} − E_{j,k} E_{j,j} = E_{j,k} − 0 = E_{j,k}.');
    });
    s.step('8D.10 Applying τ gives τ(E<sub>j,k</sub>) = τ(E<sub>j,j</sub>E<sub>j,k</sub>) − τ(E<sub>j,k</sub>E<sub>j,j</sub>) = 0 for all j ≠ k.', t => {
      t.to(L, { o: 1 }, { dur: 1 });
      t.then(0.2);
      t.to(L, { h2: 1, g: 1 }, { dur: 1.2 });
      F.say(t, n, 'Next, for every j ∈ {1, …, n}, E_{j,1} E_{1,j} − E_{1,j} E_{j,1} = E_{j,j} − E_{1,1}, so τ(E_{j,j}) = τ(E_{1,1}).');
    });
    s.step('8D.10 Since I = E<sub>1,1</sub> + ⋯ + E<sub>n,n</sub>, n = τ(I) = n · τ(E<sub>1,1</sub>) ⇒ τ(E<sub>j,j</sub>) = 1 for every j.', t => {
      t.to(L, { one: 1 }, { dur: 1.2 });
      F.say(t, n, 'Expanding any T = Σ_{j,k} M(T)_{j,k} E_{j,k} by linearity gives τ(T) = Σ_{j} M(T)_{j,j} = tr T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 8D.11-8D.12
  (function () {
    if (!document.getElementById('s-8d11-8d12-frobenius-hilbert-schmidt-ip')) return;
    const s = new Scene('#s-8d11-8d12-frobenius-hilbert-schmidt-ip');
    F.title(s, 'Exercises 8D.11-8D.12: Σ|⟨Te_{k}, f_{j}⟩|^{2} ignores the bases, and tr(T^{*}S) is an inner product');
    // 8D.11: T = [[2, 1], [0, 1]] on R^2, f rotated by φ (to 30°), e rotated by ψ (to 60°); Σ_{j,k} = tr(T^*T) = 6 always.
    const PA = plane({ x: 24, y: 80, w: 248, h: 200, xr: [-1.5, 2.5], yr: [-1.0, 2.0] });
    const T = [[2, 1], [0, 1]];
    const app = (M, x) => [M[0][0] * x[0] + M[0][1] * x[1], M[1][0] * x[0] + M[1][1] * x[1]];
    const ip = (a, b) => a[0] * b[0] + a[1] * b[1];
    // 8D.12: A = M(S) = [[1, i, 2], [0, 3, -1]], B = M(T) = [[2, 1, 0], [1, i, 1]] (2 x 3),
    //        B^*A diagonal 2, -2i, -1, tr = 1 - 2i; ||Se_k||^2 = 1, 10, 5, <S, S> = 16.
    const L = F.layer(s, (ctx, p) => {
      // ---- 8D.11
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 12, 50, 460, 422, { title: '8D.11  Σ_{j,k} |⟨Te_{k}, f_{j}⟩|^{2} = tr(T^{*}T)', color: K.w });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        const phi = 30 * p.phi, psi = 60 * p.psi;
        const f = [ud(phi), ud(phi + 90)], e = [ud(psi), ud(psi + 90)], Te = e.map(x => app(T, x));
        circ(ctx, ...A(0, 0), PA.k, C.GREY_D, { width: 1.2 });
        f.forEach((d, j) => {
          line(ctx, PA, ...d, C.TEAL_E, { width: 1.3, dash: [6, 4] });
          vec(ctx, ...A(0, 0), ...A(...d), C.TEAL_E, { width: 2.4, head: 8 });
          const lp = A(1.12 * d[0], 1.12 * d[1]);
          tx(ctx, `f_{${j + 1}}`, lp[0] + (j ? -12 : 6), lp[1] + (j ? 2 : 14), { size: 14, color: C.TEAL_E, align: j ? 'right' : 'left' });
        });
        Te.forEach((w, k) => {
          f.forEach(d => {
            const c = ip(w, d);
            seg(ctx, ...A(...w), ...A(c * d[0], c * d[1]), C.GREY_C, { width: 1, dash: [3, 3] });
          });
        });
        e.forEach((d, k) => {
          vec(ctx, ...A(0, 0), ...A(...d), K.v, { width: 3, head: 9 });
          tx(ctx, `e_{${k + 1}}`, A(...d)[0] + (k ? 2 : 4), A(...d)[1] + (k ? -12 : 16), { size: 14, color: K.v, align: k ? 'center' : 'left' });
        });
        Te.forEach((w, k) => {
          vec(ctx, ...A(0, 0), ...A(...w), K.w, { width: 3, head: 10 });
          tx(ctx, `Te_{${k + 1}}`, A(...w)[0] + (k ? 4 : 8), A(...w)[1] + (k ? 18 : -6), { size: 14.5, color: K.w, align: k ? 'center' : 'left' });
        });
        // table of |<Te_k, f_j>|^2
        const cx = [380, 436], ry = [134, 172];
        tx(ctx, '|⟨Te_{k}, f_{j}⟩|^{2}', 380, 86, { size: 14, color: K.s });
        cx.forEach((x, k) => tx(ctx, `k = ${k + 1}`, x, 104, { size: 13, color: K.v, font: 'sans' }));
        ry.forEach((y, j) => tx(ctx, `j = ${j + 1}`, 336, y, { size: 13, color: C.TEAL_E, font: 'sans', align: 'right' }));
        const sums = [0, 0];
        for (let j = 0; j < 2; j++) for (let k = 0; k < 2; k++) {
          const c = ip(Te[k], f[j]) ** 2; sums[k] += c;
          box(ctx, cx[k] - 26, ry[j] - 16, 52, 32, C.GREY_C, { width: 1.1 });
          tx(ctx, f2(c), cx[k], ry[j], { size: 14, color: C.WHITE, font: 'sans' });
        }
        seg(ctx, 346, 196, 466, 196, C.GREY_B, { width: 1.2 });
        tx(ctx, 'Σ_{j}', 336, 214, { size: 13.5, color: K.s, align: 'right' });
        cx.forEach((x, k) => tx(ctx, f2(sums[k]), x, 214, { size: 14, color: K.s, bold: true, font: 'sans' }));
        tx(ctx, '= ||Te_{k}||^{2}', 404, 238, { size: 13.5, color: K.s });
        tx(ctx, `total ${f2(sums[0] + sums[1])}`, 404, 268, { size: 15, color: K.hi, bold: true });
        tx(ctx, 'T =', 64, 330, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 72, 308, [['2', '1'], ['0', '1']], { cw: 30, ch: 22, size: 14, color: () => K.T });
        tx(ctx, 'T^{*}T =', 216, 330, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 224, 308, [['4', '2'], ['2', '2']], { cw: 30, ch: 22, size: 14, color: (r, c) => (r === c ? K.hi : K.T), bg: (r, c) => (r === c ? K.hi : null) });
        tx(ctx, 'tr(T^{*}T) = 4 + 2 = 6', 382, 330, { size: 14, color: K.s });
        tx(ctx, `f_{1} at angle ${phi.toFixed(0)}°: Parseval keeps each column sum = ||Te_{k}||^{2}`, 242, 382, { size: 13.5, color: C.TEAL_E });
        tx(ctx, `e_{1} at angle ${psi.toFixed(0)}°: the columns change, the total does not`, 242, 408, { size: 13.5, color: K.v });
        tx(ctx, 'Σ_{k} ||Te_{k}||^{2} = Σ_{k} ⟨T^{*}Te_{k}, e_{k}⟩ = tr(T^{*}T) = 6', 242, 444, { size: 14, color: K.s, bold: true });
      });
      // ---- 8D.12
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 480, 50, 468, 422, { title: '8D.12  ⟨S, T⟩ = tr(T^{*}S) on L(V, W)', color: K.phi });
        fade(ctx, 0.45 + 0.55 * p.h1, () => {
          tx(ctx, 'A = M(S)', 543, 84, { size: 13.5, color: K.v });
          matrix(ctx, 492, 94, [['1', 'i', '2'], ['0', '3', '-1']], { cw: 34, ch: 24, size: 14, color: () => K.v });
          tx(ctx, 'B = M(T)', 671, 84, { size: 13.5, color: K.w });
          matrix(ctx, 620, 94, [['2', '1', '0'], ['1', 'i', '1']], { cw: 34, ch: 24, size: 14, color: () => K.w });
          tx(ctx, 'B^{*}A = M(T^{*}S)', 848, 84, { size: 13.5, color: K.T });
          matrix(ctx, 782, 94, [['2', '3+2i', '3'], ['1', '-2i', '2+i'], ['0', '3', '-1']], { cw: 44, ch: 24, size: 13.5, color: (r, c) => (r === c ? K.hi : K.T), bg: (r, c) => (r === c ? K.hi : null) });
          tx(ctx, '⟨S, T⟩ = tr(B^{*}A) = 2 - 2i - 1 = 1 - 2i', 714, 190, { size: 13.5, color: K.s });
          tx(ctx, '⟨T, S⟩ = tr(A^{*}B) = 1 + 2i = conj⟨S, T⟩', 714, 212, { size: 13.5, color: K.phi });
        });
        seg(ctx, 496, 226, 932, 226, C.GREY_D, { width: 1 });
        fade(ctx, 0.45 + 0.55 * p.h2, () => {
          tx(ctx, '⟨S, S⟩ = Σ_{k} ||Se_{k}||^{2}:  columns (1, 0), (i, 3), (2, -1)', 714, 244, { size: 13.5, color: K.v });
          const x0 = 520, ks = 22, by = 266, vals = [1, 10, 5], cols = [K.v, C.BLUE_D, C.BLUE_E];
          let x = x0;
          vals.forEach((v, i) => {
            const w = v * ks * clamp(p.bar * 3 - i);
            ctx.save(); ctx.fillStyle = cols[i]; ctx.globalAlpha *= 0.85; ctx.fillRect(x, by, w, 14); ctx.restore();
            if (w > 8) tx(ctx, String(v), x + v * ks / 2, by + 26, { size: 13, color: cols[i] === C.BLUE_E ? K.v : cols[i], font: 'sans' });
            x += v * ks;
          });
          seg(ctx, x0, by - 4, x0, by + 18, C.GREY_B, { width: 1.2 });
          tx(ctx, '= 16 ≥ 0', x0 + 16 * ks + 10, by + 8, { size: 14, color: K.s, align: 'left', bold: true });
          tx(ctx, '= 0 only if every Se_{k} = 0, that is S = 0', 714, 312, { size: 13.5, color: K.s });
        });
        seg(ctx, 496, 326, 932, 326, C.GREY_D, { width: 1 });
        fade(ctx, 0.45 + 0.55 * p.h3, () => {
          const sx = 584, o = { cw: 46, ch: 28, gap: 6, size: 14 };
          const lab = (str, y, c) => tx(ctx, str, sx - 10, y + 15, { size: 13.5, color: c, align: 'right' });
          lab('A_{j,k}', 336, K.v); slots(ctx, sx, 336, ['1', 'i', '2', '0', '3', '-1'], Object.assign({ color: K.v }, o));
          lab('conj B_{j,k}', 372, K.w); slots(ctx, sx, 372, ['2', '1', '0', '1', '-i', '1'], Object.assign({ color: K.w }, o));
          lab('product', 408, K.s);
          fade(ctx, p.fl, () => slots(ctx, sx, 408, ['2', 'i', '0', '0', '-3i', '-1'], Object.assign({ color: K.s, textColor: () => K.s }, o)));
          fade(ctx, p.fl, () => tx(ctx, 'sum = 2 + i - 3i - 1 = 1 - 2i = tr(B^{*}A): the dot product on F^{6}', 714, 456, { size: 13.5, color: K.hi, bold: true }));
        });
      });
    }, { a: 1, b: 0, phi: 0, psi: 0, h1: 0, h2: 0, h3: 0, bar: 1, fl: 1 });
    const n = F.note(s, 'Σ_{j=1}^{m} |⟨Te_{k}, f_{j}⟩|^{2} = ‖Te_{k}‖^{2} = ⟨Te_{k}, Te_{k}⟩ = ⟨(T^{∗} T)e_{k}, e_{k}⟩.');
    s.step('8D.11 Let e<sub>1</sub>, …, e<sub>n</sub> be any ONB of V and f<sub>1</sub>, …, f<sub>m</sub> any ONB of W; for each fixed k ∈ {1, …, n}, Parseval gives:', t => {
      t.to(L, { phi: 1 }, { dur: 2 });
      F.say(t, n, 'Σ_{j=1}^{m} |⟨Te_{k}, f_{j}⟩|^{2} = ‖Te_{k}‖^{2} = ⟨Te_{k}, Te_{k}⟩ = ⟨(T^{∗} T)e_{k}, e_{k}⟩.');
    });
    s.step('8D.11 Summing over k = 1, …, n and applying Proposition 8.55 to T<sup>∗</sup> T in L(V):', t => {
      t.to(L, { psi: 1 }, { dur: 2 });
      F.say(t, n, 'Σ_{j=1}^{m} Σ_{k=1}^{n} |⟨Te_{k}, f_{j}⟩|^{2} = Σ_{k=1}^{n} ⟨(T^{∗} T)e_{k}, e_{k}⟩ = tr(T^{∗} T).');
    });
    s.step('8D.12 Define ⟨S, T⟩ = tr(T<sup>∗</sup> S) for S, T ∈ L(V, W) (note T<sup>∗</sup> S lies in L(V), so its trace is defined).', t => {
      t.to(L, { a: 0, b: 1, h1: 1 }, { dur: 0.9 });
      F.say(t, n, 'Additivity and first-slot homogeneity follow from linearity of trace; 8D.4 gives ⟨T, S⟩ = conj(⟨S, T⟩).');
    });
    s.step('8D.12 Positivity & definiteness: by 8D.11, ⟨S, S⟩ = tr(S<sup>∗</sup> S) = Σ<sub>k=1</sub><sup>n</sup> ‖Se<sub>k</sub>‖<sup>2</sup> ≥ 0, with equality only when every Se<sub>k</sub> = 0, that is S = 0.', t => {
      t.to(L, { h1: 0, h2: 1 }, { dur: 0.6 });
      t.set(L, { bar: 0 });
      t.to(L, { bar: 1 }, { dur: 1.5 });
      F.say(t, n, 'Thus ⟨S, T⟩ = tr(T^{∗} S) satisfies all five axioms of an inner product on L(V, W).');
    });
    s.step('8D.12 Fix ONBs e<sub>1</sub>, …, e<sub>n</sub> of V and f<sub>1</sub>, …, f<sub>m</sub> of W, let A = M(S) and B = M(T) (m × n matrices), so M(T<sup>∗</sup>) = B<sup>∗</sup>, the conjugate transpose.', t => {
      t.to(L, { h2: 0, h3: 1 }, { dur: 0.6 });
      t.set(L, { fl: 0 });
      t.to(L, { fl: 1 }, { dur: 1.2 });
      F.say(t, n, 'tr(T^{∗} S) = tr(B^{∗} A) = Σ_{k=1}^{n} (B^{∗} A)_{k,k} = Σ_{k=1}^{n} Σ_{j=1}^{m} A_{j,k} conj(B_{j,k}), the dot product on F^{mn}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 8D.13
  (function () {
    if (!document.getElementById('s-8d13-infinite-dim-weyl-commutator')) return;
    const s = new Scene('#s-8d13-infinite-dim-weyl-commutator');
    F.title(s, 'Exercise 8D.13: differentiation and multiplication by z satisfy ST - TS = I on P(F)');
    // p = 3 + 2z + z^2: zp = 3z + 2z^2 + z^3, (zp)' = 3 + 4z + 3z^2, p' = 2 + 2z, zp' = 2z + 2z^2, difference = p.
    // Truncated to P_4(F) (drop z^5): S T_4 - T_4 S = diag(1, 1, 1, 1, -4), trace 0.
    const SX = k => 34 + k * 56;              // left edge of slot k (48 wide, gap 8)
    const L = F.layer(s, (ctx, p) => {
      // ---- the space and the two operators
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 12, 50, 470, 422, { title: 'V = P(F): coefficient slots that never end', color: K.p });
        tx(ctx, 'p = 3 + 2z + z^{2},   basis 1, z, z^{2}, ...,   dim P(F) = ∞', 247, 94, { size: 13.5, color: K.p });
        const y = 148, labs = ['1', 'z', 'z^{2}', 'z^{3}', 'z^{4}', 'z^{5}', 'z^{6}'];
        // P_3(F) frame: the first four slots
        fade(ctx, p.ar, () => {
          box(ctx, SX(0) - 6, y - 6, 4 * 56 + 4, 66, K.U, { dash: [5, 4], width: 1.4 });
          tx(ctx, 'P_{3}(F)', SX(0) - 4, y - 22, { size: 13.5, color: K.U, align: 'left' });
        });
        slots(ctx, SX(0), y, ['3', '2', '1', '0', '0', '0', '0'], { cw: 48, ch: 36, gap: 8, size: 15, color: K.v, textColor: () => K.v });
        tx(ctx, '...', SX(7) + 6, y + 18, { size: 18, color: K.v, align: 'left' });
        labs.forEach((l, k) => tx(ctx, l, SX(k) + 24, y + 48, { size: 14, color: C.GREY_A }));
        fade(ctx, p.ar, () => {
          for (let k = 0; k < 6; k++) {
            const out = k === 3, col = out ? K.bad : K.T;
            bow(ctx, SX(k) + 26, y - 10, SX(k + 1) + 22, y - 10, col, { bend: -26, width: out ? 2.4 : 1.6, head: 7 });
            bow(ctx, SX(k + 1) + 22, y + 66, SX(k) + 26, y + 66, C.GOLD_E, { bend: -24, width: 1.5, head: 7 });
            tx(ctx, `×${k + 1}`, SX(k) + 52, y + 90, { size: 13, color: C.GOLD_E, font: 'sans' });
          }
          tx(ctx, 'T: z^{k} ↦ z^{k+1}', 440, 122, { size: 13.5, color: K.T, align: 'right' });
          tx(ctx, 'S: z^{k} ↦ kz^{k-1}', 30, 264, { size: 13.5, color: C.GOLD_E, align: 'left' });
          tx(ctx, 'T(z^{3}) = z^{4} ∉ P_{3}(F)', 440, 264, { size: 13.5, color: K.bad, align: 'right' });
        });
        seg(ctx, 30, 280, 464, 280, C.GREY_D, { width: 1 });
        // the square for z^3
        fade(ctx, 0.4 + 0.6 * p.sq, () => {
          const xs = [70, 210, 350], ya = 314, yb = 360, u = p.sq;
          tx(ctx, 'z^{3}', xs[0], ya, { size: 16, color: K.v });
          tx(ctx, 'z^{4}', xs[1], ya, { size: 16, color: K.p });
          tx(ctx, '4z^{3}', xs[2], ya, { size: 16, color: K.hi });
          tx(ctx, 'z^{3}', xs[0], yb, { size: 16, color: K.v });
          tx(ctx, '3z^{2}', xs[1], yb, { size: 16, color: K.p });
          tx(ctx, '3z^{3}', xs[2], yb, { size: 16, color: K.hi });
          vec(ctx, xs[0] + 24, ya, xs[1] - 26, ya, K.T, { width: 2, head: 8, u: clamp(4 * u) });
          vec(ctx, xs[1] + 24, ya, xs[2] - 30, ya, C.GOLD_E, { width: 2, head: 8, u: clamp(4 * u - 1) });
          vec(ctx, xs[0] + 24, yb, xs[1] - 30, yb, C.GOLD_E, { width: 2, head: 8, u: clamp(4 * u - 2) });
          vec(ctx, xs[1] + 30, yb, xs[2] - 30, yb, K.T, { width: 2, head: 8, u: clamp(4 * u - 3) });
          tx(ctx, 'T', (xs[0] + xs[1]) / 2, ya - 14, { size: 14, color: K.T });
          tx(ctx, 'S', (xs[1] + xs[2]) / 2, ya - 14, { size: 14, color: C.GOLD_E });
          tx(ctx, 'S', (xs[0] + xs[1]) / 2, yb - 14, { size: 14, color: C.GOLD_E });
          tx(ctx, 'T', (xs[1] + xs[2]) / 2, yb - 14, { size: 14, color: K.T });
          tx(ctx, 'STz^{3}', 426, ya, { size: 14, color: K.hi, align: 'left' });
          tx(ctx, 'TSz^{3}', 426, yb, { size: 14, color: K.hi, align: 'left' });
          tx(ctx, '(ST - TS)z^{3} = 4z^{3} - 3z^{3} = z^{3}', 247, 400, { size: 14, color: K.s });
          tx(ctx, 'every k ≥ 0:  (k + 1)z^{k} - kz^{k} = z^{k}', 247, 425, { size: 13.5, color: K.s });
          tx(ctx, 'so ST - TS = I on the basis 1, z, z^{2}, ...', 247, 450, { size: 14, color: K.s, bold: true });
        });
      });
      // ---- the product rule on p, and the finite-dimensional contrast
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 490, 50, 458, 422, { title: 'the product rule on p = 3 + 2z + z^{2}', color: K.p });
        const sx = 690, cw = 42, gap = 6, labs = ['1', 'z', 'z^{2}', 'z^{3}', 'z^{4}'];
        labs.forEach((l, k) => tx(ctx, l, sx + k * (cw + gap) + cw / 2, 96, { size: 14, color: C.GREY_A }));
        const rows = [
          ['p', ['3', '2', '1', '0', '0'], K.v],
          ['Tp = zp', ['0', '3', '2', '1', '0'], K.p],
          ["STp = (zp)'", ['3', '4', '3', '0', '0'], K.p],
          ["Sp = p'", ['2', '2', '0', '0', '0'], K.p],
          ["TSp = zp'", ['0', '2', '2', '0', '0'], K.p],
          ['STp - TSp', ['3', '2', '1', '0', '0'], K.hi],
        ];
        rows.forEach(([lab, vals, col], i) => {
          const y = 108 + i * 34, a = i === 0 ? 1 : clamp(p.rw * 5 - (i - 1));
          fade(ctx, 0.25 + 0.75 * a, () => {
            tx(ctx, lab, sx - 12, y + 15, { size: 14, color: col, align: 'right' });
            slots(ctx, sx, y, vals, { cw, ch: 28, gap, size: 14, color: col, textColor: () => col });
          });
        });
        fade(ctx, clamp(p.rw * 5 - 4), () => {
          box(ctx, sx - 4, 108 - 4, 5 * (cw + gap) + 2, 36, K.hi, { width: 1.4, dash: [4, 3] });
          tx(ctx, "(zp)' - zp' = (p + zp') - zp' = p", 719, 330, { size: 14, color: K.s, bold: true });
        });
        seg(ctx, 506, 344, 932, 344, C.GREY_D, { width: 1 });
        fade(ctx, 0.4 + 0.6 * p.tr, () => {
          tx(ctx, 'finite version on P_{4}(F): T_{4}p = zp with z^{5} dropped', 719, 362, { size: 13.5, color: K.T });
          tx(ctx, 'M(ST_{4} - T_{4}S) =', 600, 420, { size: 13.5, color: K.T, align: 'right' });
          const D = [0, 1, 2, 3, 4].map(r => [0, 1, 2, 3, 4].map(c => (r === c ? (r === 4 ? '-4' : '1') : '0')));
          matrix(ctx, 608, 376, D, { cw: 24, ch: 18, size: 13, color: (r, c) => (r === c ? (r === 4 ? K.bad : K.hi) : C.GREY_C) });
          tx(ctx, 'tr = 1 + 1 + 1 + 1 - 4 = 0', 840, 390, { size: 13.5, color: K.s });
          tx(ctx, 'but tr I = 5 = dim P_{4}(F)', 840, 412, { size: 13.5, color: K.s });
          tx(ctx, 'so ST - TS = I is impossible', 840, 438, { size: 14, color: K.bad, bold: true });
          tx(ctx, 'when dim V < ∞', 840, 460, { size: 14, color: K.bad, bold: true });
        });
      });
    }, { a: 1, b: 0, ar: 0, sq: 1, rw: 1, tr: 0 });
    const n = F.note(s, "Define S ∈ L(P(F)) to be differentiation (Sp)(z) = p′(z), and define T ∈ L(P(F)) by (Tp)(z) = z p(z).");
    s.step('8D.13 Choose the infinite-dimensional vector space V = P(F) of all polynomials with coefficients in F.', t => {
      t.to(L, { ar: 0.35 }, { dur: 1 });
      F.say(t, n, "Define S ∈ L(P(F)) to be differentiation (Sp)(z) = p′(z), and define T ∈ L(P(F)) by (Tp)(z) = z p(z).");
    });
    s.step('8D.13 Both S and T map P(F) linearly into P(F) (unlike P<sub>m</sub>(F), which is not invariant under T).', t => {
      t.to(L, { ar: 1 }, { dur: 1.2 });
      F.say(t, n, 'Compute (ST)(p) and (TS)(p) on any polynomial p(z) = a_{0} + a_{1} z + ⋯ + a_{m} z^{m}.');
    });
    s.step('8D.13 For each monomial z<sup>k</sup> (k ≥ 0): (ST)(z<sup>k</sup>) = S(z<sup>k+1</sup>) = (k + 1) z<sup>k</sup>, while (TS)(z<sup>k</sup>) = T(k z<sup>k−1</sup>) = k z<sup>k</sup>.', t => {
      t.set(L, { sq: 0 });
      t.to(L, { sq: 1 }, { dur: 2, ease: 'linear' });
      F.say(t, n, 'Subtracting gives (ST − TS)(z^{k}) = ((k + 1) − k) z^{k} = z^{k} = I(z^{k}) for every k ≥ 0.');
    });
    s.step('8D.13 Equivalently by the product rule of differentiation on arbitrary p ∈ P(F):', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.7 });
      t.set(L, { rw: 0 });
      t.to(L, { rw: 1 }, { dur: 2.2, ease: 'linear' });
      F.say(t, n, "((ST − TS)p)(z) = (z p(z))′ − z p′(z) = (1 · p(z) + z p′(z)) − z p′(z) = p(z).");
    });
    s.step('8D.13 Therefore ST − TS = I on V = P(F):', t => {
      t.to(L, { tr: 1 }, { dur: 1.2 });
      F.say(t, n, 'So the conclusion of Corollary 8.57 (no ST − TS = I) needs V finite-dimensional, where the trace exists.');
    });
    s.done();
  })();
})();
