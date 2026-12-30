/* Axler, Linear Algebra Done Right 4e, ch07x9 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, slots, matrix, fade, clamp, bow } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, polynomial orange, functional/adjoint maroon, residual red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI, S3 = Math.sqrt(3);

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
  // An outlined box (for highlighting matrix cells).
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []);
    ctx.strokeRect(x, y, w, h); ctx.restore();
  }
  // A thick translucent stroke along a segment (to highlight an axis or an interval).
  function band(ctx, x1, y1, x2, y2, color, w = 7, a = 0.35) {
    ctx.save(); ctx.globalAlpha *= a; ctx.strokeStyle = color; ctx.lineWidth = w; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); ctx.restore();
  }

  // ---------------------------------------------------------------- Scene 1: 7D.11-7D.14
  (function () {
    if (!document.getElementById('s-7d11-7d14-unit-ball-involution-trap-and-inner-prod')) return;
    const s = new Scene('#s-7d11-7d14-unit-ball-involution-trap-and-inner-prod');
    F.title(s, 'Exercises 7D.11-7D.14: the unit ball, an involution that is not unitary, and ⟨Sv, v⟩ = b');
    // 7D.11: S = rotation by 50 degrees (a unitary operator on R^2) acting on B_1.
    const PA = plane({ x: 34, y: 74, w: 276, h: 236, xr: [-1.9, 1.9], yr: [-1.6, 1.6] });
    // 7D.12: S(x, y) = (2y, x/2), matrix [[0, 2], [1/2, 0]].
    const PB = plane({ x: 342, y: 74, w: 276, h: 190, xr: [-2.4, 2.4], yr: [-1.6, 1.6] });
    // 7D.14: S = [[b, -r], [r, b]] with b = 0.6, r = 0.8.
    const PC = plane({ x: 650, y: 196, w: 276, h: 168, xr: [-1.6, 1.6], yr: [-1.15, 1.15] });
    const th = 50 * PI / 180, pol = (r, a) => [r * Math.cos(a), r * Math.sin(a)];
    const wn = Math.hypot(1.5, 1), aw = Math.atan2(1, 1.5);
    const L = F.layer(s, (ctx, p) => {
      // ---- 7D.11
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 22, 50, 300, 422, { title: '7D.11  S(B_{1}) = B_{1}  ⇔  S unitary', color: K.s });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        circ(ctx, ...A(0, 0), PA.k, K.s, { fill: K.s, fa: 0.13, width: 2 });
        tx(ctx, 'B_{1}', ...A(-0.62, -0.95), { size: 15, color: K.s });
        // the surjectivity picture
        fade(ctx, p.s1, () => {
          const u = pol(1, aw - th), wu = pol(1, aw);
          vec(ctx, ...A(0, 0), ...A(1.5, 1), K.w, { width: 2.6 });
          tx(ctx, 'w', A(1.5, 1)[0] + 4, A(1.5, 1)[1] - 10, { size: 15, color: K.w, align: 'left' });
          vec(ctx, ...A(0, 0), ...A(...u), K.v, { width: 3.2 });
          dot(ctx, ...A(...wu), K.w, 5.5);
          tx(ctx, 'w/‖w‖ = Su', A(...wu)[0] - 6, A(...wu)[1] - 12, { size: 14, color: K.w, align: 'right' });
          tx(ctx, 'u ∈ B_{1}', A(...u)[0] + 8, A(...u)[1] + 12, { size: 14, color: K.v, align: 'left' });
          bow(ctx, ...A(u[0] * 1.06, u[1] * 1.06), ...A(wu[0] * 1.06, wu[1] * 1.06), K.T, { bend: 16, width: 2, head: 8 });
          tx(ctx, 'S', A(1.33, 0.2)[0], A(1.33, 0.2)[1], { size: 15, color: K.T });
        });
        // the squeeze picture
        fade(ctx, p.s2, () => {
          const r = 1.35, a1 = 150 * PI / 180, a2 = a1 + th;
          circ(ctx, ...A(0, 0), r * PA.k, K.s, { dash: [5, 4], width: 1.4 });
          vec(ctx, ...A(0, 0), ...A(...pol(r, a1)), K.v, { width: 3.2 });
          vec(ctx, ...A(0, 0), ...A(...pol(r, a2)), K.w, { width: 3 });
          dot(ctx, ...A(...pol(1, a1)), K.v, 4.5);
          dot(ctx, ...A(...pol(1, a2)), K.w, 4.5);
          bow(ctx, ...A(...pol(r + 0.08, a1)), ...A(...pol(r + 0.08, a2)), K.T, { bend: 14, width: 2, head: 8 });
          tx(ctx, 'u', A(...pol(r, a1))[0] + 10, A(...pol(r, a1))[1] - 10, { size: 15, color: K.v, align: 'left' });
          tx(ctx, 'Su', A(...pol(r, a2))[0] + 6, A(...pol(r, a2))[1] + 14, { size: 15, color: K.w, align: 'left' });
          tx(ctx, 'radius ‖u‖', ...A(1.25, -1.38), { size: 13.5, color: K.s });
        });
        tx(ctx, 'B_{1} = {v : ‖v‖ ≤ 1}', 172, 330, { size: 14, color: K.s });
        tx(ctx, 'S unitary ⇒ ‖Sv‖ = ‖v‖, so S(B_{1}) = B_{1}', 172, 354, { size: 13.5, color: C.GREY_A });
        fade(ctx, 0.3 + 0.7 * p.s1, () => tx(ctx, 'w/‖w‖ = Su with u ∈ B_{1}: S is onto', 172, 378, { size: 13.5, color: K.w }));
        fade(ctx, p.s2, () => {
          tx(ctx, 'S and S^{-1} both map B_{1} into B_{1}:', 172, 406, { size: 13.5, color: C.GREY_A });
          tx(ctx, '‖u‖ = ‖S^{-1}(Su)‖ ≤ ‖Su‖ ≤ ‖u‖', 172, 430, { size: 14, color: K.T });
          tx(ctx, 'so ‖Su‖ = ‖u‖: S is unitary', 172, 454, { size: 14, color: K.hi, bold: true });
        });
      });
      // ---- 7D.12
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 330, 50, 300, 422, { title: '7D.12  S(x, y) = (2y, x/2)', color: K.bad });
        PB.draw(ctx);
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        circ(ctx, ...B(0, 0), PB.k, K.s, { dash: [5, 4], width: 1.4 });
        ell(ctx, PB, [[0, 2], [0.5, 0]], K.w, { fill: K.w, fa: 0.1 });
        vec(ctx, ...B(0, 0), ...B(0, 1), K.v, { width: 3.2 });
        vec(ctx, ...B(0, 0), ...B(2, 0), K.w, { width: 3 });
        vec(ctx, ...B(0, 0), ...B(1, 0), K.v, { width: 2, head: 8 });
        vec(ctx, ...B(0, 0), ...B(0, 0.5), K.w, { width: 2, head: 7 });
        tx(ctx, 'v = (0, 1)', B(0, 1)[0] - 8, B(0, 1)[1] - 4, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'Sv = (2, 0)', B(2, 0)[0] - 4, B(2, 0)[1] + 42, { size: 14, color: K.w, align: 'right' });
        tx(ctx, '(0, 1/2)', B(0, 0.5)[0] - 18, B(0, 0.5)[1] + 2, { size: 13, color: K.w, align: 'right' });
        bow(ctx, ...B(2, 0.12), ...B(0.12, 1.02), K.T, { bend: -26, width: 2, head: 8, u: p.inv });
        fade(ctx, p.inv, () => tx(ctx, 'S(2, 0) = (0, 1)', B(1.55, 1.25)[0], B(1.55, 1.25)[1], { size: 13.5, color: K.T }));
        tx(ctx, 'S =', 462, 296, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 470, 276, [['0', '2'], ['1/2', '0']], { cw: 40, ch: 20, size: 14, color: () => K.T });
        tx(ctx, 'S^{2}(x, y) = S(2y, x/2) = (x, y)', 480, 338, { size: 14, color: K.T });
        tx(ctx, 'S^{2} = I: S^{-1} = S, so ‖S^{-1}v‖ = ‖Sv‖', 480, 362, { size: 13.5, color: C.GREY_A });
        tx(ctx, '‖S(0, 1)‖ = ‖(2, 0)‖ = 2 ≠ 1', 480, 392, { size: 14.5, color: K.bad, bold: true });
        tx(ctx, 'unit circle ↦ ellipse, semi-axes 2 and 1/2', 480, 418, { size: 13.5, color: K.w });
        tx(ctx, 'so S is not unitary', 480, 442, { size: 14, color: K.bad });
      });
      // ---- 7D.13-14
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 638, 50, 300, 422, { title: '7D.13-14  columns, rows, ⟨Sv, v⟩ = b', color: K.v });
        // 7D.13: a complex matrix whose columns and rows are orthonormal
        const mx = 768, my = 82, cw = 40, ch = 28;
        tx(ctx, 'A = (1/√2) ·', mx - 8, my + ch, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, mx, my, [['1', '1'], ['i', '-i']], { cw, ch, size: 15, color: () => C.WHITE });
        fade(ctx, p.cl, () => { box(ctx, mx + 4, my + 2, cw - 8, 2 * ch - 4, K.v); box(ctx, mx + cw + 4, my + 2, cw - 8, 2 * ch - 4, K.v); });
        fade(ctx, p.rw, () => { box(ctx, mx + 2, my + 3, 2 * cw - 4, ch - 6, K.phi, { dash: [5, 3] }); box(ctx, mx + 2, my + ch + 3, 2 * cw - 4, ch - 6, K.phi, { dash: [5, 3] }); });
        fade(ctx, 0.35 + 0.65 * p.cl, () => tx(ctx, 'cols: (1 + i·conj(-i))/2 = 0, norms 1', 788, 160, { size: 13.5, color: K.v }));
        fade(ctx, 0.35 + 0.65 * p.rw, () => tx(ctx, 'rows: (conj(i) + conj(-i))/2 = 0, norms 1', 788, 182, { size: 13.5, color: K.phi }));
        // 7D.14: the rotation block with b = 0.6, r = 0.8
        PC.draw(ctx);
        const P = (x, y) => [PC.X(x), PC.Y(y)];
        circ(ctx, ...P(0, 0), PC.k, K.s, { dash: [5, 4], width: 1.3 });
        band(ctx, ...P(-1, 0), ...P(1, 0), K.s, 8, 0.25 + 0.35 * p.bC);
        vec(ctx, ...P(0, 0), ...P(1, 0), K.v, { width: 3 });
        vec(ctx, ...P(0, 0), ...P(0, 1), K.v, { width: 2, head: 8 });
        vec(ctx, ...P(0, 0), ...P(0.6, 0.8), K.w, { width: 3 });
        vec(ctx, ...P(0, 0), ...P(-0.8, 0.6), K.w, { width: 2.2, head: 8 });
        ra(ctx, ...P(0, 0), ...P(0.6, 0.8), ...P(-0.8, 0.6), K.hi, 9);
        tx(ctx, 'e_{1} = v', P(1, 0)[0] + 4, P(1, 0)[1] + 14, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', P(0, 1)[0] - 6, P(0, 1)[1] + 4, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'Se_{1}', P(0.6, 0.8)[0] + 6, P(0.6, 0.8)[1] - 4, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'Se_{2}', P(-0.8, 0.6)[0] - 6, P(-0.8, 0.6)[1] - 4, { size: 14, color: K.w, align: 'right' });
        fade(ctx, 0.3 + 0.7 * p.bC, () => {
          seg(ctx, ...P(0.6, 0.8), ...P(0.6, 0), K.hi, { width: 1.6, dash: [4, 3] });
          dot(ctx, ...P(0.6, 0), K.s, 5.5);
          tx(ctx, 'b', P(0.6, 0)[0] - 7, P(0.6, 0)[1] + 13, { size: 15, color: K.s });
          tx(ctx, '|b| ≤ 1', P(-0.62, 0)[0], P(-0.62, 0)[1] + 15, { size: 13.5, color: K.s });
        });
        fade(ctx, 0.35 + 0.65 * p.bC, () => {
          tx(ctx, 'b = 0.6,  r = √(1 - |b|^{2}) = 0.8', 788, 382, { size: 13.5, color: K.s });
          tx(ctx, 'Se_{1} = be_{1} + re_{2} = (0.6, 0.8)', 788, 404, { size: 13.5, color: K.w });
          tx(ctx, 'Se_{2} = -re_{1} + conj(b)e_{2} = (-0.8, 0.6)', 788, 426, { size: 13.5, color: K.w });
          tx(ctx, '⟨Se_{1}, e_{1}⟩ = b, and S is unitary', 788, 450, { size: 14, color: K.hi });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, s1: 1, s2: 0, inv: 0, cl: 0, rw: 0, bC: 0 });
    const n = F.note(s, '(⇐) If S(B_{1}) = B_{1}, then S is surjective (each w ≠ 0 has w/‖w‖ = Su with u ∈ B_{1}), hence invertible.');
    s.step('7D.11 Let B<sub>1</sub> = {v ∈ V : ‖v‖ ≤ 1}; (⇒) if S is unitary, ‖Sv‖ = ‖v‖ and S is bijective, so S(B<sub>1</sub>) = B<sub>1</sub>.', t => {
      F.say(t, n, '(⇐) If S(B_{1}) = B_{1}, then S is surjective (each w ≠ 0 has w/‖w‖ = Su with u ∈ B_{1}), hence invertible.');
    });
    s.step('7D.11 Also u/‖u‖ in B<sub>1</sub> ⇒ S(u/‖u‖) in B<sub>1</sub> ⇒ ‖Su‖ ≤ ‖u‖ for all u; and since S is bijective with S(B<sub>1</sub>) = B<sub>1</sub>, S<sup>−1</sup>(B<sub>1</sub>) = B<sub>1</sub>, so ‖S<sup>−1</sup>w‖ ≤ ‖w‖ for all w.', t => {
      t.to(L, { s1: 0, s2: 1 }, { dur: 1.2 });
      F.say(t, n, 'Putting w = Su gives ‖u‖ = ‖S^{−1}(Su)‖ ≤ ‖Su‖ ≤ ‖u‖ ⇒ ‖Su‖ = ‖u‖, so S is unitary.');
    });
    s.step('7D.12 The claim is false: on F<sup>2</sup> (standard ONB), define S(x, y) = (2y, x/2); then S<sup>2</sup>(x, y) = S(2y, x/2) = (x, y), so S<sup>−1</sup> = S.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { inv: 1 }, { dur: 1.2 });
      F.say(t, n, 'Hence ‖S^{−1}v‖ = ‖Sv‖ holds for every v ∈ F^{2}, yet ‖S(0, 1)‖ = ‖(2, 0)‖ = 2 ≠ 1, so S is not unitary.');
    });
    s.step('7D.13 Identify A ∈ C<sup>n,n</sup> with S ∈ L(C<sup>n</sup>) in standard ONB: by 7.49(e) & 7.51, the columns of A are orthonormal ⇔ S is unitary.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { cl: 1 }, { dur: 0.8 });
      t.then(0.3);
      t.to(L, { rw: 1 }, { dur: 0.8 });
      F.say(t, n, 'And by 7.53(a ⇔ e), S unitary ⇔ the rows of A form an orthonormal basis of C^{n}.');
    });
    s.step('7D.14 (⇒) Cauchy-Schwarz: |b| = |⟨Sv, v⟩| ≤ ‖Sv‖ ‖v‖ = 1·1 = 1; (⇐) extend e<sub>1</sub> = v to an ONB e<sub>1</sub>, …, e<sub>n</sub> of V and set r = √(1 − |b|<sup>2</sup>).', t => {
      t.to(L, { cl: 0, rw: 0, bC: 1 }, { dur: 1.2 });
      F.say(t, n, 'Set Se_{1} = b e_{1} + r e_{2}, Se_{2} = −r e_{1} + conj(b) e_{2}, Se_{k} = e_{k} (k≥3): S is unitary and ⟨Se_{1}, e_{1}⟩ = b.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7D.15-7D.16
  (function () {
    if (!document.getElementById('s-7d15-7d16-operator-cayley-transforms')) return;
    const s = new Scene('#s-7d15-7d16-operator-cayley-transforms');
    F.title(s, 'Exercises 7D.15-7D.16: Cayley transforms move eigenvalues between the unit circle and a line');
    // Unitary T = diag(i, -1, e^{-i pi/3}); K = (T + I)(T - I)^{-1} = diag(-i, 0, i√3); iK = diag(1, 0, -√3).
    const PL = plane({ x: 34, y: 76, w: 276, h: 272, xr: [-1.55, 1.55], yr: [-1.55, 1.55] });
    const PR = plane({ x: 650, y: 76, w: 276, h: 272, xr: [-2.3, 2.3], yr: [-2.3, 2.3] });
    const Tz = [[0, 1], [-1, 0], [0.5, -S3 / 2]];
    const Kz = [[0, -1], [0, 0], [0, S3]];
    const lamLab = ['1', '0', '-√3'], kLab = ['-i', '0', 'i√3'], tLab = ['i', '-1', 'e^{-iπ/3}'];
    const L = F.layer(s, (ctx, p) => {
      // ---- the unit circle: unitary T (7D.15) and U (7D.16)
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 22, 50, 300, 422, { title: 'unitary: eigenvalues on |z| = 1', color: K.e });
        PL.draw(ctx);
        const A = (x, y) => [PL.X(x), PL.Y(y)];
        circ(ctx, ...A(0, 0), PL.k, K.s, { width: 2 });
        dot(ctx, ...A(1, 0), K.bad, 6, { hollow: true });
        tx(ctx, '1', A(1, 0)[0] + 10, A(1, 0)[1] - 11, { size: 14, color: K.bad, align: 'left' });
        const off = [[10, -6, 'left'], [-10, -12, 'right'], [10, 12, 'left']];
        Tz.forEach((z, k) => {
          dot(ctx, ...A(...z), K.e, 6.5);
          fade(ctx, p.u, () => circ(ctx, ...A(...z), 11, K.T, { width: 2.2 }));
          tx(ctx, tLab[k], A(...z)[0] + off[k][0], A(...z)[1] + off[k][1], { size: 14.5, color: K.e, align: off[k][2] });
        });
        tx(ctx, '7D.15: T = diag(i, -1, e^{-iπ/3})', 172, 372, { size: 14, color: K.e });
        tx(ctx, '1 is not an eigenvalue: T - I invertible', 172, 396, { size: 13.5, color: K.bad });
        fade(ctx, p.u, () => {
          tx(ctx, '7D.16: U = diag(i, -1, e^{-iπ/3})', 172, 426, { size: 14, color: K.T });
          tx(ctx, 'unitary, and 1 is still missed', 172, 450, { size: 13.5, color: K.T });
        });
      });
      // ---- the middle: the table of eigenvalues and the operator identities
      fade(ctx, 0.75 + 0.25 * p.eM, () => {
        panel(ctx, 330, 50, 300, 422, { title: 'eigenvalue by eigenvalue', color: C.GREY_B });
        const cx = [380, 474, 576], ry = [100, 128, 154, 180];
        fade(ctx, 1 - p.m2, () => {
          tx(ctx, 'z', cx[0], ry[0], { size: 14, color: K.e });
          tx(ctx, '(z + 1)/(z - 1)', cx[1], ry[0], { size: 13.5, color: K.U });
          fade(ctx, 0.25 + 0.75 * p.rot, () => tx(ctx, 'i(z + 1)/(z - 1)', cx[2], ry[0], { size: 13.5, color: K.w }));
          seg(ctx, 346, 113, 614, 113, C.GREY_D, { width: 1.2 });
          for (let k = 0; k < 3; k++) {
            tx(ctx, tLab[k], cx[0], ry[k + 1], { size: 14.5, color: K.e });
            tx(ctx, kLab[k], cx[1], ry[k + 1], { size: 14.5, color: K.U });
            fade(ctx, 0.25 + 0.75 * p.rot, () => tx(ctx, lamLab[k], cx[2], ry[k + 1], { size: 14.5, color: K.w }));
          }
          tx(ctx, 'K = (T + I)(T - I)^{-1}', 480, 222, { size: 14.5, color: K.T });
          tx(ctx, 'K^{*} = (T^{*} - I)^{-1}(T^{*} + I)', 480, 246, { size: 14, color: K.phi });
          tx(ctx, '(e^{iθ} + 1)/(e^{iθ} - 1) = -i cot(θ/2)', 480, 272, { size: 13.5, color: K.U });
          fade(ctx, 0.3 + 0.7 * p.rot, () => {
            tx(ctx, 'T^{*} = T^{-1}: K^{*} = (I - T)^{-1}(I + T) = -K', 480, 304, { size: 13, color: K.phi });
            tx(ctx, '(iK)^{*} = (-i)(-K) = iK', 480, 328, { size: 14, color: K.w });
            tx(ctx, 'multiplying by i turns iR onto R', 480, 352, { size: 13.5, color: C.GREY_A });
          });
          vec(ctx, 352, 420, 608, 420, K.T, { width: 2.4 });
          tx(ctx, 'z ↦ (z + 1)/(z - 1)', 480, 404, { size: 14, color: K.T });
        });
        fade(ctx, p.m2, () => {
          tx(ctx, 'λ', 410, ry[0], { size: 14, color: K.e });
          fade(ctx, 0.25 + 0.75 * p.u, () => tx(ctx, '(λ + i)/(λ - i)', 540, ry[0], { size: 13.5, color: K.T }));
          seg(ctx, 346, 113, 614, 113, C.GREY_D, { width: 1.2 });
          for (let k = 0; k < 3; k++) {
            tx(ctx, lamLab[k], 410, ry[k + 1], { size: 14.5, color: K.e });
            fade(ctx, 0.25 + 0.75 * p.u, () => tx(ctx, tLab[k], 540, ry[k + 1], { size: 14.5, color: K.T }));
          }
          tx(ctx, 'T = T^{*}: every eigenvalue is real (7.12)', 480, 222, { size: 13.5, color: K.e });
          tx(ctx, 'i ∉ R: T - iI injective, so invertible', 480, 246, { size: 13.5, color: K.bad });
          fade(ctx, 0.3 + 0.7 * p.u, () => {
            tx(ctx, 'U = (T + iI)(T - iI)^{-1}', 480, 278, { size: 14.5, color: K.T });
            tx(ctx, 'U^{*} = (T + iI)^{-1}(T - iI)', 480, 302, { size: 14, color: K.phi });
          });
          fade(ctx, p.fin, () => {
            tx(ctx, 'U^{*}U = I: U is unitary', 480, 332, { size: 14, color: K.hi });
            tx(ctx, 'U - I = 2i(T - iI)^{-1} is invertible', 480, 356, { size: 13.5, color: K.hi });
          });
          vec(ctx, 608, 446, 352, 446, K.T, { width: 2.4, u: p.u });
          fade(ctx, p.u, () => tx(ctx, 'λ ↦ (λ + i)/(λ - i)', 480, 430, { size: 14, color: K.T }));
        });
      });
      // ---- the line: skew K, self-adjoint iK, and self-adjoint T of 7D.16
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 638, 50, 300, 422, { title: 'skew on iR, self-adjoint on R', color: K.w });
        PR.draw(ctx);
        const B = (x, y) => [PR.X(x), PR.Y(y)];
        band(ctx, ...B(0, -2.3), ...B(0, 2.3), K.U, 8, 0.4 * (1 - p.rot));
        band(ctx, ...B(-2.3, 0), ...B(2.3, 0), K.w, 8, 0.4 * p.rot);
        tx(ctx, 'iR', B(0, 2.1)[0] + 10, B(0, 2.1)[1], { size: 14, color: K.U, align: 'left' });
        tx(ctx, 'R', B(2.15, 0)[0], B(2.15, 0)[1] - 13, { size: 14, color: K.w });
        const ph = p.rot * PI / 2, c = Math.cos(ph), sn = Math.sin(ph);
        fade(ctx, p.pm, () => {
          [[0, 1, 'i'], [0, -1, '-i']].forEach(([x, y, lb]) => {
            dot(ctx, ...B(x, y), K.bad, 6, { hollow: true });
            tx(ctx, lb, B(x, y)[0] + 10, B(x, y)[1] + (y > 0 ? -8 : 10), { size: 14, color: K.bad, align: 'left' });
          });
        });
        fade(ctx, p.fin, () => {
          seg(ctx, ...B(-S3, 0), ...B(0, 1), K.hi, { width: 1.8, dash: [5, 4] });
          seg(ctx, ...B(-S3, 0), ...B(0, -1), K.hi, { width: 1.8, dash: [5, 4] });
          tx(ctx, '2', B(-S3 / 2, 0.5)[0] - 8, B(-S3 / 2, 0.5)[1] - 8, { size: 14, color: K.hi });
          tx(ctx, '2', B(-S3 / 2, -0.5)[0] - 8, B(-S3 / 2, -0.5)[1] + 10, { size: 14, color: K.hi });
        });
        Kz.forEach((z, k) => {
          const x = z[0] * c - z[1] * sn, y = z[0] * sn + z[1] * c;
          dot(ctx, ...B(x, y), K.e, 6.5);
          const lb = p.rot > 0.5 ? lamLab[k] : kLab[k];
          if (p.rot > 0.5) tx(ctx, lb, B(x, y)[0], B(x, y)[1] + (k === 1 ? 16 : -14), { size: 14.5, color: K.e });
          else tx(ctx, lb, B(x, y)[0] - 10, B(x, y)[1] + (k === 1 ? 10 : 0), { size: 14.5, color: K.e, align: 'right' });
        });
        tx(ctx, 'K = diag(-i, 0, i√3): K^{*} = -K', 788, 372, { size: 13.5, color: K.U });
        fade(ctx, 0.3 + 0.7 * p.rot, () => tx(ctx, 'iK = diag(1, 0, -√3) = (iK)^{*}', 788, 396, { size: 13.5, color: K.w }));
        fade(ctx, p.pm, () => tx(ctx, '7D.16: T = diag(1, 0, -√3), ±i missed', 788, 426, { size: 13.5, color: K.e }));
        fade(ctx, p.fin, () => tx(ctx, '|λ + i| = |λ - i|, so |(λ + i)/(λ - i)| = 1', 788, 450, { size: 13.5, color: K.hi }));
      });
    }, { eL: 1, eM: 1, eR: 1, rot: 0, m2: 0, pm: 0, u: 0, fin: 0 });
    const n = F.note(s, 'Take adjoint via 7.5(d,f): K^{∗} = ((T − I)^{−1})^{∗} (T + I)^{∗} = (T^{∗} − I)^{−1}(T^{∗} + I).');
    s.step('7D.15(a) Given unitary T (so T<sup>∗</sup> = T<sup>−1</sup>) with T − I invertible, note (T + I) and (T − I) commute; set K = (T + I)(T − I)<sup>−1</sup>.', t => {
      F.say(t, n, 'Take adjoint via 7.5(d,f): K^{∗} = ((T − I)^{−1})^{∗} (T + I)^{∗} = (T^{∗} − I)^{−1}(T^{∗} + I).');
    });
    s.step('7D.15(a)-(b) Insert I = T<sup>−1</sup> T: T<sup>−1</sup> − I = T<sup>−1</sup>(I − T) ⇒ (T<sup>−1</sup> − I)<sup>−1</sup> = (I − T)<sup>−1</sup> T, so K<sup>∗</sup> = (I − T)<sup>−1</sup>(I + T) = −K.', t => {
      t.to(L, { eL: 0 }, { dur: 0.6 });
      t.to(L, { rot: 1 }, { dur: 1.8 });
      F.say(t, n, 'And when F = C, (iK)^{∗} = conj(i) K^{∗} = (−i)(−K) = iK, so i(T + I)(T − I)^{−1} is self-adjoint.');
    });
    s.step('7D.16 Assume F = C and T = T<sup>∗</sup>: first check T − iI is invertible. Because every eigenvalue of T is real (7.12), i is not an eigenvalue of T.', t => {
      t.to(L, { m2: 1, pm: 1 }, { dur: 1.1 });
      F.say(t, n, 'Hence T − iI is injective and therefore invertible (3.65), and similarly T + iI is invertible.');
    });
    s.step('7D.16 Let U = (T + iI)(T − iI)<sup>−1</sup>; note (T + iI) and (T − iI) commute (both are polynomials in T), and (T + iI)<sup>∗</sup> = T − iI.', t => {
      t.to(L, { eL: 1 }, { dur: 0.6 });
      t.to(L, { u: 1 }, { dur: 1.4 });
      F.say(t, n, 'U^{∗} = ((T − iI)^{−1})^{∗} (T + iI)^{∗} = (T + iI)^{−1} (T − iI).');
    });
    s.step('7D.16 Multiply: U<sup>∗</sup> U = (T + iI)<sup>−1</sup> (T − iI)(T + iI)(T − iI)<sup>−1</sup> = (T + iI)<sup>−1</sup>(T + iI)(T − iI)(T − iI)<sup>−1</sup> = I, so U is unitary.', t => {
      t.to(L, { fin: 1 }, { dur: 1.2 });
      F.say(t, n, 'And U − I = ((T + iI) − (T − iI))(T − iI)^{−1} = 2i(T − iI)^{−1} is invertible, so 1 is not an eigenvalue of U.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7D.17-7D.18
  (function () {
    if (!document.getElementById('s-7d17-7d18-unitary-matrices-and-real-orthogonal-diag')) return;
    const s = new Scene('#s-7d17-7d18-unitary-matrices-and-real-orthogonal-diag');
    F.title(s, 'Exercises 7D.17-7D.18: four faces of a unitary matrix, and Q^{*}AQ diagonal for real symmetric A');
    // 7D.17: Q = [[0.8, -0.6], [0.6, 0.8]]; 7D.18: A = [[2, 2], [2, -1]] = Q diag(3, -2) Q^t with Q = [[2, -1], [1, 2]]/√5.
    const PQ = plane({ x: 34, y: 80, w: 250, h: 250, xr: [-1.5, 1.5], yr: [-1.5, 1.5] });
    const PA = plane({ x: 486, y: 80, w: 282, h: 256, xr: [-3.1, 3.1], yr: [-2.6, 2.6] });
    const r5 = Math.sqrt(5), q1 = [2 / r5, 1 / r5], q2 = [-1 / r5, 2 / r5];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7D.17
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 22, 50, 444, 422, { title: '7D.17  Sv = Qv on F^{n}, M(S) = Q', color: K.T });
        PQ.draw(ctx);
        const A = (x, y) => [PQ.X(x), PQ.Y(y)];
        circ(ctx, ...A(0, 0), PQ.k, K.s, { dash: [5, 4], width: 1.4 });
        vec(ctx, ...A(0, 0), ...A(1, 0), C.GREY_C, { width: 2, head: 8 });
        vec(ctx, ...A(0, 0), ...A(0, 1), C.GREY_C, { width: 2, head: 8 });
        tx(ctx, 'e_{1}', A(1, 0)[0] + 2, A(1, 0)[1] + 14, { size: 14, color: C.GREY_B, align: 'left' });
        tx(ctx, 'e_{2}', A(0, 1)[0] + 6, A(0, 1)[1] + 4, { size: 14, color: C.GREY_B, align: 'left' });
        vec(ctx, ...A(0, 0), ...A(0.8, 0.6), K.w, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(-0.6, 0.8), K.w, { width: 3.2 });
        ra(ctx, ...A(0, 0), ...A(0.8, 0.6), ...A(-0.6, 0.8), K.hi, 10);
        tx(ctx, 'Qe_{1}', A(0.8, 0.6)[0] + 2, A(0.8, 0.6)[1] - 13, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'Qe_{2}', A(-0.6, 0.8)[0] - 6, A(-0.6, 0.8)[1] - 4, { size: 14, color: K.w, align: 'right' });
        fade(ctx, p.l2, () => {
          circ(ctx, ...A(0, 0), 1.3 * PQ.k, K.s, { width: 1.6 });
          vec(ctx, ...A(0, 0), ...A(1.2, 0.5), K.v, { width: 2.6 });
          vec(ctx, ...A(0, 0), ...A(0.66, 1.12), K.w, { width: 2.6, dash: [6, 4] });
          tx(ctx, 'v', A(1.2, 0.5)[0] + 6, A(1.2, 0.5)[1] + 8, { size: 15, color: K.v, align: 'left' });
          tx(ctx, 'Qv', A(0.66, 1.12)[0] + 6, A(0.66, 1.12)[1] - 8, { size: 15, color: K.w, align: 'left' });
          tx(ctx, 'radius 1.3', ...A(-1.0, -1.25), { size: 13.5, color: K.s });
        });
        const mx = 336, my = 92, cw = 52, ch = 28;
        tx(ctx, 'Q =', mx - 8, my + ch, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, mx, my, [['0.8', '-0.6'], ['0.6', '0.8']], { cw, ch, size: 14.5, color: () => K.T });
        fade(ctx, p.cl, () => { box(ctx, mx + 4, my + 2, cw - 8, 2 * ch - 4, K.w); box(ctx, mx + cw + 4, my + 2, cw - 8, 2 * ch - 4, K.w); });
        fade(ctx, p.l2, () => {
          box(ctx, mx + 2, my + 3, 2 * cw - 4, ch - 6, K.phi, { dash: [5, 3] }); box(ctx, mx + 2, my + ch + 3, 2 * cw - 4, ch - 6, K.phi, { dash: [5, 3] });
          tx(ctx, 'Q^{*}Q =', mx - 8, 206, { size: 14.5, color: K.phi, align: 'right' });
          matrix(ctx, mx, 178, [['1', '0'], ['0', '1']], { cw, ch, size: 14.5, color: () => K.hi });
          tx(ctx, '= QQ^{*}', mx + cw, 256, { size: 14.5, color: K.phi });
        });
        tx(ctx, 'columns Qe_{1} = (0.8, 0.6), Qe_{2} = (-0.6, 0.8)', 244, 352, { size: 13.5, color: K.w });
        tx(ctx, '(a) columns orthonormal ⇔ S unitary (7.49, 7.51)', 244, 376, { size: 13.5, color: K.hi });
        fade(ctx, p.l2, () => {
          tx(ctx, '(b) rows (0.8, -0.6), (0.6, 0.8) orthonormal (7.53e)', 244, 402, { size: 13.5, color: K.phi });
          tx(ctx, '(c) ‖Qv‖ = ‖(0.66, 1.12)‖ = 1.3 = ‖(1.2, 0.5)‖', 244, 426, { size: 13.5, color: K.s });
          tx(ctx, '(d) Q^{*}Q = QQ^{*} = I (7.53b)', 244, 450, { size: 13.5, color: K.phi });
        });
      });
      // ---- 7D.18
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 476, 50, 462, 422, { title: '7D.18  A = A^{t} real: Q^{*}AQ = diag(λ_{1}, λ_{2})', color: K.U });
        PA.draw(ctx);
        const B = (x, y) => [PA.X(x), PA.Y(y)];
        fade(ctx, p.r2, () => {
          line(ctx, PA, ...q1, K.U, { width: 2.4 });
          line(ctx, PA, ...q2, K.U, { width: 2.4 });
        });
        circ(ctx, ...B(0, 0), PA.k, K.s, { dash: [5, 4], width: 1.3 });
        ell(ctx, PA, [[2, 2], [2, -1]], K.w, { fill: K.w, fa: 0.1 });
        tx(ctx, 'A(unit circle)', ...B(-2.15, -2.3), { size: 13.5, color: K.w });
        fade(ctx, p.r2, () => {
          vec(ctx, ...B(0, 0), ...B(3 * q1[0], 3 * q1[1]), K.w, { width: 2.4, head: 9 });
          vec(ctx, ...B(0, 0), ...B(-2 * q2[0], -2 * q2[1]), K.w, { width: 2.4, head: 9 });
          vec(ctx, ...B(0, 0), ...B(...q1), K.v, { width: 3.4 });
          vec(ctx, ...B(0, 0), ...B(...q2), K.v, { width: 3.4 });
          ra(ctx, ...B(0, 0), ...B(...q1), ...B(...q2), K.hi, 9);
          tx(ctx, 'q_{1}', B(...q1)[0] + 2, B(...q1)[1] + 15, { size: 15, color: K.v, align: 'left' });
          tx(ctx, 'q_{2}', B(...q2)[0] - 8, B(...q2)[1] + 2, { size: 15, color: K.v, align: 'right' });
          tx(ctx, 'Aq_{1} = 3q_{1}', B(3 * q1[0], 3 * q1[1])[0] - 4, B(3 * q1[0], 3 * q1[1])[1] - 20, { size: 14, color: K.w, align: 'right' });
          tx(ctx, 'Aq_{2} = -2q_{2}', B(-2 * q2[0], -2 * q2[1])[0] + 8, B(-2 * q2[0], -2 * q2[1])[1] + 12, { size: 14, color: K.w, align: 'left' });
        });
        const mx = 806, cw = 44, ch = 26;
        tx(ctx, 'A =', mx - 8, 108, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, mx, 82, [['2', '2'], ['2', '-1']], { cw, ch, size: 14.5, color: () => K.T, bg: (r, c) => (r !== c && p.r1 > 0.5 ? K.hi : null) });
        fade(ctx, p.r2, () => {
          tx(ctx, 'Q = (1/√5) ·', 850, 160, { size: 14, color: K.v });
          matrix(ctx, mx, 172, [['2', '-1'], ['1', '2']], { cw, ch, size: 14.5, color: () => K.v });
        });
        fade(ctx, p.r3, () => {
          tx(ctx, 'Q^{*}AQ =', 850, 250, { size: 14, color: K.e });
          matrix(ctx, mx, 262, [['3', '0'], ['0', '-2']], { cw, ch, size: 14.5, color: (r, c) => (r === c ? K.e : C.GREY_B) });
        });
        fade(ctx, 0.3 + 0.7 * p.r1, () => tx(ctx, 'A = A^{t}: M(T^{*}) = A^{t} = A, so T is self-adjoint (7.9)', 707, 352, { size: 13.5, color: K.hi }));
        fade(ctx, p.r2, () => {
          tx(ctx, 'q_{1} = (2, 1)/√5, q_{2} = (-1, 2)/√5: real ONB (7.29)', 707, 376, { size: 13.5, color: K.v });
          tx(ctx, 'semi-axes 3 and 2 along q_{1}, q_{2}', 707, 400, { size: 13.5, color: K.w });
        });
        fade(ctx, p.r3, () => {
          tx(ctx, 'AQ = [3q_{1}, -2q_{2}] = Q diag(3, -2)', 707, 426, { size: 13.5, color: K.T });
          tx(ctx, 'Q^{*}Q = I, so Q^{*}AQ = diag(3, -2)', 707, 450, { size: 14, color: K.e, bold: true });
        });
      });
    }, { eL: 1, eR: 0, cl: 1, l2: 0, r1: 0, r2: 0, r3: 0 });
    const n = F.note(s, 'By Definition 7.56 and Theorem 7.49(a ⇔ e) + 7.51, (a) Q is unitary ⇔ its columns are orthonormal ⇔ S is unitary.');
    s.step('7D.17 Let S ∈ L(F<sup>n</sup>) be the operator defined by Sv = Qv (identifying F<sup>n</sup> with n × 1 columns), so M(S) = Q in the standard ONB.', t => {
      F.say(t, n, 'By Definition 7.56 and Theorem 7.49(a ⇔ e) + 7.51, (a) Q is unitary ⇔ its columns are orthonormal ⇔ S is unitary.');
    });
    s.step('7D.17 Now read off (b), (c), (d) directly from Theorems 7.44 and 7.53 applied to S:', t => {
      t.to(L, { cl: 0, l2: 1 }, { dur: 1.2 });
      F.say(t, n, '(b) rows of Q orthonormal ⇔ 7.53(e); (c) ‖Qv‖ = ‖v‖ for all v ⇔ S is an isometry; (d) ⇔ 7.53(b).');
    });
    s.step('7D.18 Let A ∈ R<sup>n,n</sup> satisfy A = A<sup>t</sup>, and define T ∈ L(R<sup>n</sup>) on the real inner product space R<sup>n</sup> by Tx = Ax, so M(T) = A in the standard ONB.', t => {
      t.to(L, { eL: 0, eR: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { r1: 1 }, { dur: 0.8 });
      F.say(t, n, 'By Theorem 7.9, M(T^{∗}) = A^{t} = A, so T is self-adjoint on R^{n}.');
    });
    s.step('7D.18 By the Real Spectral Theorem (7.29), R<sup>n</sup> has an orthonormal basis q<sub>1</sub>, …, q<sub>n</sub> consisting of eigenvectors of T, with A q<sub>k</sub> = λ<sub>k</sub> q<sub>k</sub> and λ<sub>k</sub> ∈ R.', t => {
      t.to(L, { r2: 1 }, { dur: 1.4 });
      F.say(t, n, 'Let Q ∈ R^{n,n} be the real matrix whose columns are q_{1}, …, q_{n} → Q is unitary (7.56) with real entries.');
    });
    s.step('7D.18 Because A q<sub>k</sub> = λ<sub>k</sub> q<sub>k</sub> for k = 1, …, n, matrix multiplication column-by-column gives AQ = Q diag(λ<sub>1</sub>, …, λ<sub>n</sub>).', t => {
      t.to(L, { r3: 1 }, { dur: 1.2 });
      F.say(t, n, 'Multiplying on the left by Q^{∗} (since Q^{∗} Q = I by 7.57d) yields Q^{∗} A Q = diag(λ_{1}, …, λ_{n}).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7D.19
  (function () {
    if (!document.getElementById('s-7d19-discrete-fourier-transform-unitary-f4')) return;
    const s = new Scene('#s-7d19-discrete-fourier-transform-unitary-f4');
    F.title(s, 'Exercise 7D.19: the Discrete Fourier Transform on C^{4} is unitary, F^{-1} = FR and F^{4} = I');
    // n = 4, ω = e^{-2πi/4} = -i, F_{j,m} = ω^{jm}/2; z = (1, 2, 3, 4).
    const PG = plane({ x: 34, y: 206, w: 420, h: 160, xr: [-1.4, 4.6], yr: [-1.3, 1.3] });
    const Fm = [['1', '1', '1', '1'], ['1', '-i', '-1', 'i'], ['1', '-1', '1', '-1'], ['1', 'i', '-1', '-i']];
    const Fs = [['1', '1', '1', '1'], ['1', 'i', '-1', '-i'], ['1', '-1', '1', '-1'], ['1', '-i', '-1', 'i']];
    const rows = [
      ['1', '2', '3', '4'],
      ['5', '-1 + i', '-1', '-1 - i'],
      ['1', '4', '3', '2'],
      ['5', '-1 - i', '-1', '-1 + i'],
      ['1', '2', '3', '4'],
    ];
    const rowY = [104, 160, 216, 272, 328], sx = 650, cw = 62, gap = 6, ch = 32;
    const L = F.layer(s, (ctx, p) => {
      // ---- (a): the matrix and the geometric sums
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 22, 50, 444, 422, { title: '7D.19(a)  columns of F are orthonormal (n = 4)', color: K.v });
        const mx = 140, my = 82, mw = 40, mh = 26;
        tx(ctx, p.cj > 0.5 ? 'F^{*} = 1/2 ·' : 'F = 1/2 ·', mx - 8, my + 2 * mh, { size: 15, color: p.cj > 0.5 ? K.phi : K.T, align: 'right' });
        matrix(ctx, mx, my, p.cj > 0.5 ? Fs : Fm, { cw: mw, ch: mh, size: 14.5, color: () => (p.cj > 0.5 ? K.phi : K.T) });
        fade(ctx, 0.4 + 0.6 * p.cb * (1 - p.cj), () => {
          box(ctx, mx + 2 * mw + 3, my + 2, mw - 6, 4 * mh - 4, K.v);
          box(ctx, mx + 1 * mw + 3, my + 2, mw - 6, 4 * mh - 4, K.w, { dash: [5, 3] });
          tx(ctx, 'm = 2', mx + 2.5 * mw, my + 4 * mh + 13, { size: 13, color: K.v });
          tx(ctx, 'k = 1', mx + 1.5 * mw, my + 4 * mh + 13, { size: 13, color: K.w });
        });
        tx(ctx, 'ω = e^{-2πi/4} = -i', 390, 100, { size: 14.5, color: K.e });
        tx(ctx, 'F_{j,m} = ω^{jm}/2', 390, 126, { size: 14.5, color: K.T });
        fade(ctx, p.cj, () => tx(ctx, 'F^{*}_{j,m} = conj(ω^{mj})/2', 390, 156, { size: 13.5, color: K.phi }));
        PG.draw(ctx);
        const G = (x, y) => [PG.X(x), PG.Y(y)];
        circ(ctx, ...G(0, 0), PG.k, K.s, { dash: [5, 4], width: 1.3 });
        [[1, 0, 'ω^{0} = 1', 8, 12, 'left'], [0, -1, 'ω = -i', -8, 8, 'right'], [-1, 0, 'ω^{2} = -1', -8, -11, 'right'], [0, 1, 'ω^{3} = i', 8, -4, 'left']].forEach(([x, y, lb, dx, dy, al]) => {
          dot(ctx, ...G(x, y), K.e, 5.5);
          tx(ctx, lb, G(x, y)[0] + dx, G(x, y)[1] + dy, { size: 13.5, color: K.e, align: al });
        });
        // m = k: four terms equal to 1, head to tail along a line just above the real axis
        const g1 = clamp(p.gs * 2), g2 = clamp(p.gs * 2 - 1);
        for (let j = 0; j < 4; j++) vec(ctx, ...G(j, 0.28), ...G(j + 1, 0.28), K.s, { width: 2.6, head: 8, u: clamp(g1 * 4 - j) });
        fade(ctx, g1, () => tx(ctx, 'm = k: 1 + 1 + 1 + 1 = 4', G(2.6, 0.62)[0], G(2.6, 0.62)[1], { size: 13.5, color: K.s }));
        // m - k = 1: the terms 1, r, r^2, r^3 with r = -i close up into a square
        const path = [[0, 0], [1, 0], [1, -1], [0, -1], [0, 0]];
        for (let j = 0; j < 4; j++) vec(ctx, ...G(...path[j]), ...G(...path[j + 1]), K.v, { width: 2.8, head: 9, u: clamp(g2 * 4 - j) });
        fade(ctx, g2, () => {
          tx(ctx, 'm - k = 1: r = -i,', G(2.75, -0.45)[0], G(2.75, -0.45)[1], { size: 13.5, color: K.v });
          tx(ctx, '1 + r + r^{2} + r^{3} = 0', G(2.75, -0.85)[0], G(2.75, -0.85)[1], { size: 13.5, color: K.v });
        });
        tx(ctx, '⟨col_{m}, col_{k}⟩ = (1/n) Σ_{j} ω^{j(m - k)}', 244, 390, { size: 14, color: K.T });
        fade(ctx, p.gs, () => {
          tx(ctx, 'm = k: (1/4)·4 = 1;  m ≠ k: r ≠ 1 and r^{4} = 1', 244, 414, { size: 13.5, color: C.GREY_A });
          tx(ctx, '(1 - r^{n})/(1 - r) = 0: the columns are orthonormal', 244, 438, { size: 13.5, color: K.hi });
        });
      });
      // ---- (b)-(c): what F does to z = (1, 2, 3, 4)
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 476, 50, 462, 422, { title: '7D.19(b)-(c)  F acting on z = (1, 2, 3, 4)', color: K.T });
        const rowVis = [1, 1, p.rv, p.cj, p.f4];
        const labs = [
          'z', 'Fz',
          p.f4 > 0.5 ? 'F^{2}z = Rz' : 'Rz',
          p.f4 > 0.5 ? 'F^{3}z = F^{-1}z' : 'F^{-1}z = F^{*}z',
          'F^{4}z = z',
        ];
        const lcol = [K.v, K.w, K.T, K.phi, K.hi];
        ['m = 0', '1', '2', '3'].forEach((lb, i) => tx(ctx, lb, sx + i * (cw + gap) + cw / 2, rowY[0] - 11, { size: 13, color: C.GREY_C }));
        rows.forEach((vals, r) => fade(ctx, rowVis[r], () => {
          tx(ctx, labs[r], sx - 10, rowY[r] + ch / 2, { size: 14.5, color: lcol[r], align: 'right' });
          slots(ctx, sx, rowY[r], vals, { cw, ch, gap, size: 14, color: lcol[r] });
        }));
        // the reversal: Rz lists z_0, z_3, z_2, z_1
        fade(ctx, p.rv, () => {
          ['z_{0}', 'z_{3}', 'z_{2}', 'z_{1}'].forEach((lb, i) => tx(ctx, lb, sx + i * (cw + gap) + cw / 2, rowY[2] + ch + 11, { size: 13, color: K.T }));
        });
        fade(ctx, p.rv * (1 - p.f4), () => {
          box(ctx, sx - 4, rowY[3] - 4, 4 * cw + 3 * gap + 8, ch + 8, K.hi, { width: 2 });
          tx(ctx, 'this row = F(Rz)', sx + 2 * cw + 1.5 * gap, rowY[3] + ch + 17, { size: 13.5, color: K.hi });
        });
        fade(ctx, p.f4, () => {
          for (let r = 0; r < 4; r++) {
            vec(ctx, 500, rowY[r] + ch / 2 + 6, 500, rowY[r + 1] + ch / 2 - 6, K.T, { width: 2, head: 7 });
            tx(ctx, 'F', 490, (rowY[r] + rowY[r + 1]) / 2 + ch / 2, { size: 14, color: K.T, align: 'right' });
          }
        });
        fade(ctx, p.cj, () => tx(ctx, '(F^{-1}z)_{j} = (1/2) Σ_{m} z_{m} i^{jm}', 707, 386, { size: 13.5, color: K.phi }));
        fade(ctx, p.rv, () => tx(ctx, 'r = 4 - m: i^{jm} = (-i)^{jr}, so F^{-1}z = F(z_{0}, z_{3}, z_{2}, z_{1})', 707, 410, { size: 13, color: K.T }));
        fade(ctx, p.f4, () => {
          tx(ctx, 'F^{-1} = FR ⇒ I = F^{2}R ⇒ F^{2} = R', 707, 434, { size: 13.5, color: K.T });
          tx(ctx, 'F^{4} = R^{2} = I', 707, 458, { size: 14.5, color: K.hi, bold: true });
        });
      });
    }, { eL: 1, eR: 0, cb: 1, gs: 0, cj: 0, rv: 0, f4: 0 });
    const n = F.note(s, '⟨col_{m}, col_{k}⟩ = (1/n) Σ_{j=0}^{n−1} exp(−2π i j (m − k) / n).');
    s.step('7D.19(a) In the standard ONB of C<sup>n</sup> (indexed 0, …, n-1), M(F)<sub>j,m</sub> = (1/√(n)) exp(−2π i jm/n); F is unitary when its columns are orthonormal:', t => {
      F.say(t, n, '⟨col_{m}, col_{k}⟩ = (1/n) Σ_{j=0}^{n−1} exp(−2π i j (m − k) / n).');
    });
    s.step('7D.19(a) If m = k, each of the n terms is 1, giving (1/n)·n = 1; if m ≠ k (0 &lt; |m-k| &lt; n), the ratio r = exp(−2π i (m − k)/n) satisfies r ≠ 1 and r<sup>n</sup> = 1, so the geometric sum is (1 − r<sup>n</sup>)/(1 − r) = (1 − 1)/(1 − r) = 0 and the columns of F are orthonormal.', t => {
      t.to(L, { gs: 1 }, { dur: 2.4, ease: 'linear' });
      F.say(t, n, '');
    });
    s.step('7D.19(b) Since F is unitary, F<sup>−1</sup> = F<sup>∗</sup> (7.53c), and M(F<sup>∗</sup>)<sub>j,m</sub> = conj(M(F)<sub>m,j</sub>) = (1/√(n)) exp(2π i j m / n):', t => {
      t.to(L, { eR: 1, cb: 0 }, { dur: 0.8 });
      t.to(L, { cj: 1 }, { dur: 1 });
      F.say(t, n, '(F^{−1} z)_{j} = (1/√(n)) [z_{0} + Σ_{m=1}^{n−1} z_{m} exp(2π i j m / n)].');
    });
    s.step('7D.19(b) Substitute r = n − m (as m runs 1, …, n-1, r runs n-1, …, 1) and use exp(2π i j m / n) = exp(−2π i j r / n), since exp(2π i j) = 1:', t => {
      t.to(L, { eL: 0, rv: 1 }, { dur: 1.2 });
      F.say(t, n, 'With z_{n} = z_{0}: (F^{−1} z)_{j} = (1/√(n)) [z_{n} + Σ_{r=1}^{n−1} z_{n−r} exp(−2π i j r/n)] = (F(z_{n}, z_{n−1}, …, z_{1}))_{j}.');
    });
    s.step('7D.19(c) Define reversal operator R(z<sub>0</sub>, z<sub>1</sub>, …, z<sub>n−1</sub>) = (z<sub>0</sub>, z<sub>n−1</sub>, …, z<sub>1</sub>); note R<sup>2</sup> = I, and (b) says F<sup>−1</sup> = F R.', t => {
      t.to(L, { f4: 1 }, { dur: 1.4 });
      F.say(t, n, 'By (b), F^{−1} = F R. Multiply on the left by F: I = F^{2} R, so F^{2} = R^{−1} = R and F^{4} = R^{2} = I.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7D.20
  (function () {
    if (!document.getElementById('s-7d20-unique-lower-triangular-rq-factorization')) return;
    const s = new Scene('#s-7d20-unique-lower-triangular-rq-factorization');
    F.title(s, 'Exercise 7D.20: QR of A^{*}, transposed, gives the unique A = RQ (R lower-triangular, Q unitary)');
    // A = [[3, 4], [-1, 2]]; A^* = [[3, -1], [4, 2]] = Q_1 R_1 with Q_1 = [[0.6, -0.8], [0.8, 0.6]], R_1 = [[5, 1], [0, 2]].
    const P5 = plane({ x: 34, y: 78, w: 356, h: 290, xr: [-2.2, 4.0], yr: [-1.0, 4.6] });
    const L = F.layer(s, (ctx, p) => {
      // ---- the geometry of Gram-Schmidt on the columns of A^*
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 22, 50, 380, 422, { title: 'columns of A^{*} = rows of A (real case)', color: K.v });
        P5.draw(ctx);
        const A = (x, y) => [P5.X(x), P5.Y(y)];
        vec(ctx, ...A(0, 0), ...A(3, 4), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(-1, 2), K.v, { width: 3 });
        tx(ctx, 'a_{1} = (3, 4)', A(3, 4)[0] - 10, A(3, 4)[1] - 2, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'a_{2} = (-1, 2)', A(-1, 2)[0] - 4, A(-1, 2)[1] - 14, { size: 14, color: K.v });
        fade(ctx, p.gs, () => {
          seg(ctx, ...A(0.6, 0.8), ...A(-1, 2), K.T, { width: 1.8, dash: [6, 4] });
          vec(ctx, ...A(0, 0), ...A(0.6, 0.8), K.w, { width: 3.6 });
          vec(ctx, ...A(0, 0), ...A(-0.8, 0.6), K.w, { width: 3.6 });
          ra(ctx, ...A(0, 0), ...A(0.6, 0.8), ...A(-0.8, 0.6), K.hi, 9);
          tx(ctx, 'q_{1}', A(0.6, 0.8)[0] + 8, A(0.6, 0.8)[1] + 15, { size: 15, color: K.w, align: 'left' });
          tx(ctx, 'q_{2}', A(-0.8, 0.6)[0] - 6, A(-0.8, 0.6)[1] + 12, { size: 15, color: K.w, align: 'right' });
          tx(ctx, '2q_{2}', ...A(0.05, 1.85), { size: 14, color: K.T });
          tx(ctx, 'a_{1} = 5q_{1}', A(1.8, 2.4)[0] + 10, A(1.8, 2.4)[1] + 6, { size: 14, color: K.T, align: 'left' });
        });
        fade(ctx, p.un, () => {
          vec(ctx, ...A(0, 0), ...A(0.8, -0.6), K.bad, { width: 2.4, dash: [5, 4] });
          tx(ctx, '-q_{2}', A(0.8, -0.6)[0] + 8, A(0.8, -0.6)[1] + 4, { size: 14, color: K.bad, align: 'left' });
        });
        tx(ctx, 'a_{1} = (3, 4), a_{2} = (-1, 2): independent', 212, 388, { size: 13.5, color: K.v });
        fade(ctx, p.gs, () => tx(ctx, 'q_{1} = a_{1}/5,  q_{2} = (a_{2} - 1·q_{1})/2', 212, 410, { size: 13.5, color: K.w }));
        fade(ctx, p.lo, () => tx(ctx, 'row 2 of A = 1·q_{1} + 2·q_{2} = (-1, 2)', 212, 434, { size: 13.5, color: K.T }));
        fade(ctx, p.un, () => tx(ctx, 'using -q_{2} would need r_{22} = -2 < 0', 212, 456, { size: 13.5, color: K.bad }));
      });
      // ---- the matrices
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 410, 50, 528, 422, { title: 'the factorizations', color: K.T });
        const cw = 44, ch = 26;
        tx(ctx, 'A =', 462, 108, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 470, 82, [['3', '4'], ['-1', '2']], { cw, ch, size: 14.5, color: () => K.T });
        tx(ctx, 'det A = 10 ≠ 0', 640, 108, { size: 13.5, color: K.s });
        tx(ctx, 'A^{*} =', 802, 108, { size: 15, color: K.phi, align: 'right' });
        matrix(ctx, 810, 82, [['3', '-1'], ['4', '2']], { cw, ch, size: 14.5, color: () => K.phi, bg: () => K.v });
        fade(ctx, p.gs, () => {
          tx(ctx, 'A^{*} =', 520, 194, { size: 15, color: K.phi, align: 'right' });
          matrix(ctx, 528, 168, [['0.6', '-0.8'], ['0.8', '0.6']], { cw: 50, ch, size: 14.5, color: () => K.w });
          matrix(ctx, 640, 168, [['5', '1'], ['0', '2']], { cw: 40, ch, size: 14.5, color: (r, c) => (r === c ? K.s : r > c ? C.GREY_C : K.T) });
          tx(ctx, 'Q_{1}', 578, 236, { size: 14, color: K.w });
          tx(ctx, 'R_{1}', 680, 236, { size: 14, color: K.T });
          tx(ctx, 'Q_{1} unitary,', 740, 176, { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, 'R_{1} upper-triangular,', 740, 198, { size: 13.5, color: K.T, align: 'left' });
          tx(ctx, 'diagonal 5, 2 > 0 (7.58)', 740, 220, { size: 13.5, color: K.s, align: 'left' });
        });
        fade(ctx, p.ct, () => {
          tx(ctx, 'A =', 520, 290, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 528, 264, [['5', '0'], ['1', '2']], { cw: 40, ch, size: 14.5, color: (r, c) => (r === c ? K.s : r < c ? C.GREY_C : K.T), bg: (r, c) => (p.lo > 0.5 && r >= c ? K.s : null) });
          matrix(ctx, 620, 264, [['0.6', '0.8'], ['-0.8', '0.6']], { cw: 50, ch, size: 14.5, color: () => K.w });
          tx(ctx, p.lo > 0.5 ? 'R = R_{1}^{*}' : 'R_{1}^{*}', 568, 332, { size: 14, color: K.T });
          tx(ctx, p.lo > 0.5 ? 'Q = Q_{1}^{*}' : 'Q_{1}^{*}', 670, 332, { size: 14, color: K.w });
          tx(ctx, 'conjugate transpose', 740, 272, { size: 13.5, color: K.phi, align: 'left' });
          tx(ctx, 'of A^{*} = Q_{1}R_{1}', 740, 294, { size: 13.5, color: K.phi, align: 'left' });
        });
        fade(ctx, p.lo, () => {
          tx(ctx, 'R lower-triangular,', 740, 318, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, 'Q unitary (7.57)', 740, 340, { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, 'RQ: (5, 0)·Q = (3, 4) and (1, 2)·Q = (-1, 2), so RQ = A', 674, 368, { size: 13.5, color: K.hi });
        });
        fade(ctx, p.un, () => {
          tx(ctx, 'another A = R′Q′ gives A^{*} = Q′^{*}R′^{*}, a QR of A^{*}', 674, 400, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'QR is unique (7.58): Q′^{*} = Q_{1} and R′^{*} = R_{1}', 674, 424, { size: 13.5, color: K.phi });
          tx(ctx, 'so Q′ = Q and R′ = R: A = RQ is unique', 674, 450, { size: 14, color: K.hi, bold: true });
        });
      });
    }, { eL: 1, eR: 1, gs: 0, ct: 0, lo: 0, un: 0 });
    const n = F.note(s, 'By Theorem 7.5(f) (or Ex 7A.6), A^{∗} is also invertible, so A^{∗} has linearly independent columns.');
    s.step('7D.20 Let A ∈ F<sup>n,n</sup> have linearly independent columns → the corresponding operator on F<sup>n</sup> is injective, so A is invertible.', t => {
      F.say(t, n, 'By Theorem 7.5(f) (or Ex 7A.6), A^{∗} is also invertible, so A^{∗} has linearly independent columns.');
    });
    s.step('7D.20 Apply Theorem 7.58 (QR Factorization) to the square matrix A<sup>∗</sup>:', t => {
      t.to(L, { gs: 1 }, { dur: 1.4 });
      F.say(t, n, 'There exist unique matrices Q_{1} and R_{1} with Q_{1} unitary, R_{1} upper-triangular with positive diagonal, A^{∗} = Q_{1} R_{1}.');
    });
    s.step('7D.20 Take conjugate transposes of both sides of A<sup>∗</sup> = Q<sub>1</sub> R<sub>1</sub>:', t => {
      t.to(L, { ct: 1 }, { dur: 1.2 });
      F.say(t, n, 'A = (A^{∗})^{∗} = R_{1}^{∗} Q_{1}^{∗}.');
    });
    s.step('7D.20 Set R = R<sub>1</sub><sup>∗</sup> and Q = Q<sub>1</sub><sup>∗</sup>: because R<sub>1</sub> is upper-triangular with real positive diagonal, R is lower-triangular with the same positive diagonal.', t => {
      t.to(L, { lo: 1 }, { dur: 1.2 });
      F.say(t, n, 'And because Q_{1} is unitary, Theorem 7.57(b,d) (or 7.53f) shows Q = Q_{1}^{∗} is unitary, so A = RQ.');
    });
    s.step('7D.20 Uniqueness: if A = R̂ Q̂ is any other such factorization, then A<sup>∗</sup> = Q̂<sup>∗</sup> R̂<sup>∗</sup> is a QR factorization of A<sup>∗</sup>.', t => {
      t.to(L, { un: 1 }, { dur: 1.2 });
      F.say(t, n, 'By uniqueness in 7.58, Q̂^{∗} = Q_{1} and R̂^{∗} = R_{1} ⇒ Q̂ = Q_{1}^{∗} = Q and R̂ = R_{1}^{∗} = R.');
    });
    s.done();
  })();
})();
