/* Axler, Linear Algebra Done Right 4e, ch07x5 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, slots, matrix, fade, lerp, clamp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, polynomial orange, functional/adjoint maroon, residual red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI, R2 = Math.SQRT2, H = Math.SQRT1_2;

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
  // A filled polygon with outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // An outlined box (for highlighting matrix cells).
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []);
    ctx.strokeRect(x, y, w, h); ctx.restore();
  }
  // A horizontal bar of length v at scale k, starting at x.
  function bar(ctx, x, y, v, k, color, h = 16) {
    if (v <= 0) return;
    ctx.save(); ctx.globalAlpha *= 0.85; ctx.fillStyle = color; ctx.fillRect(x, y - h / 2, v * k, h); ctx.restore();
  }
  // A thin circular arc of radius r (stage units) from stage angle a0 to a1, with an arrowhead at a1.
  function arcArrow(ctx, x, y, r, a0, a1, color) {
    ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.arc(x, y, r, a0, a1, a1 < a0); ctx.stroke(); ctx.setLineDash([]);
    const ex = x + r * Math.cos(a1), ey = y + r * Math.sin(a1), tang = a1 + (a1 < a0 ? -PI / 2 : PI / 2);
    ctx.beginPath(); ctx.moveTo(ex, ey);
    ctx.lineTo(ex - 8 * Math.cos(tang - 0.45), ey - 8 * Math.sin(tang - 0.45));
    ctx.lineTo(ex - 8 * Math.cos(tang + 0.45), ey - 8 * Math.sin(tang + 0.45));
    ctx.closePath(); ctx.fill(); ctx.restore();
  }

  // ---------------------------------------------------------------- Scene 1: 7B.14-7B.17
  (function () {
    if (!document.getElementById('s-7b14-7b17-orth-eigenspaces-and-simultaneous-spectral')) return;
    const s = new Scene('#s-7b14-7b17-orth-eigenspaces-and-simultaneous-spectral');
    F.title(s, 'Exercises 7B.14-7B.17: orthogonal eigenspaces, and commuting families diagonalized by one ONB');
    // Left: T = [[3, 1], [1, 3]] with eigenvalues 4 on (1, 1)/√2 and 2 on (1, -1)/√2; S = [[1, 2], [2, 1]] commutes with T.
    const P = plane({ x: 34, y: 78, w: 268, h: 268, xr: [-4.4, 4.4], yr: [-4.4, 4.4] });
    // Right: T_0 = diag(2, 2, 5) and S = [[1, 1, 0], [1, 1, 0], [0, 0, 4]] on R^3, drawn in an oblique view.
    const O3 = [712, 250], k3 = 92;
    const pr = (x, y, z) => [O3[0] + k3 * (y - 0.3 * x), O3[1] - k3 * (z - 0.6 * x)];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7B.14-15: one self-adjoint operator
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 444, 422, { title: '7B.14-15  one self-adjoint T on R^{2}', color: K.U });
        P.draw(ctx);
        const A = (x, y) => [P.X(x), P.Y(y)];
        line(ctx, P, 1, 1, K.U, { width: 2.6 });
        line(ctx, P, 1, -1, K.U, { width: 2.6 });
        tx(ctx, 'E(4, T)', ...A(2.25, 3.85), { size: 14, color: K.U, align: 'right' });
        tx(ctx, 'E(2, T)', ...A(2.3, -3.85), { size: 14, color: K.U, align: 'right' });
        circ(ctx, ...A(0, 0), P.k, K.s, { dash: [5, 4], width: 1.4 });
        ell(ctx, P, [[3, 1], [1, 3]], K.w, { fill: K.w, fa: 0.1 });
        tx(ctx, 'T(unit circle)', ...A(-3.6, 3.95), { size: 13.5, color: K.w, align: 'left' });
        fade(ctx, p.sS, () => {
          ell(ctx, P, [[1, 2], [2, 1]], K.T, { dash: [6, 4], width: 2 });
          tx(ctx, 'S(unit circle)', ...A(-3.6, 3.25), { size: 13.5, color: K.T, align: 'left' });
          dot(ctx, ...A(3 * H, 3 * H), K.T, 4.5);
          dot(ctx, ...A(-H, H), K.T, 4.5);
          tx(ctx, '3e_{1}', A(3 * H, 3 * H)[0] + 8, A(3 * H, 3 * H)[1] + 13, { size: 14, color: K.T, align: 'left' });
          tx(ctx, '-e_{2}', A(-H, H)[0] - 8, A(-H, H)[1] - 10, { size: 14, color: K.T, align: 'right' });
        });
        vec(ctx, ...A(0, 0), ...A(4 * H, 4 * H), K.T, { width: 2, head: 9 });
        vec(ctx, ...A(0, 0), ...A(2 * H, -2 * H), K.T, { width: 2, head: 9 });
        vec(ctx, ...A(0, 0), ...A(H, H), K.v, { width: 3.4 });
        vec(ctx, ...A(0, 0), ...A(H, -H), K.v, { width: 3.4 });
        ra(ctx, ...A(0, 0), ...A(1, 1), ...A(1, -1), K.hi, 11);
        dot(ctx, ...A(4 * H, 4 * H), K.w, 4.5);
        dot(ctx, ...A(2 * H, -2 * H), K.w, 4.5);
        tx(ctx, '4e_{1}', A(4 * H, 4 * H)[0] - 12, A(4 * H, 4 * H)[1] - 2, { size: 14, color: K.T, align: 'right' });
        tx(ctx, '2e_{2}', A(2 * H, -2 * H)[0] + 10, A(2 * H, -2 * H)[1] + 4, { size: 14, color: K.T, align: 'left' });
        tx(ctx, 'e_{1}', A(H, H)[0] - 6, A(H, H)[1] - 12, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'e_{2}', A(H, -H)[0] - 6, A(H, -H)[1] + 13, { size: 15, color: K.v, align: 'right' });
        // matrices
        tx(ctx, 'T =', 356, 106, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 364, 84, [['3', '1'], ['1', '3']], { cw: 32, ch: 22, size: 14.5, color: () => K.T });
        fade(ctx, 0.25 + 0.75 * p.mB, () => {
          tx(ctx, 'in e_{1}, e_{2}:', 396, 140, { size: 13.5, color: C.GREY_B });
          tx(ctx, 'M(T) =', 356, 174, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 364, 152, [['4', '0'], ['0', '2']], { cw: 32, ch: 22, size: 14.5, color: (r, c) => (r === c ? K.e : C.GREY_B) });
        });
        fade(ctx, p.sS, () => {
          tx(ctx, 'S =', 356, 226, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 364, 204, [['1', '2'], ['2', '1']], { cw: 32, ch: 22, size: 14.5, color: () => K.T });
          tx(ctx, 'M(S) =', 356, 278, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 364, 256, [['3', '0'], ['0', '-1']], { cw: 32, ch: 22, size: 14.5, color: (r, c) => (r === c ? K.e : C.GREY_B) });
        });
        tx(ctx, 'e_{1} = (1, 1)/√2, Te_{1} = 4e_{1};   e_{2} = (1, -1)/√2, Te_{2} = 2e_{2}', 244, 366, { size: 14, color: K.v });
        tx(ctx, '⟨e_{1}, e_{2}⟩ = 0 (7.22):  R^{2} = E(4, T) ⊕ E(2, T), orthogonal', 244, 390, { size: 14, color: K.U });
        fade(ctx, p.mB, () => {
          tx(ctx, 'ONB of E(4, T) is e_{1}, of E(2, T) is e_{2}: together an ONB', 244, 414, { size: 14, color: K.hi });
        });
        fade(ctx, p.sS, () => {
          tx(ctx, 'M(T)M(S) = diag(12, -2) = M(S)M(T), so ST = TS', 244, 438, { size: 14, color: K.T });
          tx(ctx, 'diagonal real M(S) = M(S)^{*}: S is self-adjoint', 244, 460, { size: 14, color: C.GREY_A });
        });
      });
      // ---- 7B.16-17: induction on a commuting family in R^3
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 476, 50, 462, 422, { title: '7B.16-17  induction for a commuting family on R^{3}', color: K.v });
        const pl = [pr(1.5, -1.5, 0), pr(1.5, 1.5, 0), pr(-1.5, 1.5, 0), pr(-1.5, -1.5, 0)];
        poly(ctx, pl, K.U, { fa: 0.08 + 0.1 * p.sp, width: 1.6 });
        seg(ctx, ...pr(0, 0, -0.55), ...pr(0, 0, 1.6), K.U, { width: 2.6 + 1.2 * p.sp });
        fade(ctx, 0.35 + 0.65 * p.sp, () => {
          tx(ctx, 'E(2, T_{0}),  dim 2', 930, pr(-1.5, 1.5, 0)[1] - 14, { size: 14, color: K.U, align: 'right' });
          tx(ctx, 'E(5, T_{0}),  dim 1', pr(0, 0, 1.6)[0] + 10, pr(0, 0, 1.6)[1] + 6, { size: 14, color: K.U, align: 'left' });
          ra(ctx, ...pr(0, 0, 0), ...pr(0, 0, 1), ...pr(0, 1, 0), K.hi, 11);
          tx(ctx, '1 ≤ dim E(λ_{j}, T_{0}) < 3', 640, 352, { size: 14, color: K.s });
        });
        // the basis inside E(2, T_0) turns from e_1, e_2 to f_1, f_2 (S diagonal on it)
        const th = PI / 4 * p.rot, c = Math.cos(th), sn = Math.sin(th);
        const b1 = [c, sn, 0], b2 = [-sn, c, 0];
        fade(ctx, p.sr, () => {
          const s1 = c + sn, s2 = c - sn;   // S b1 = (c + s)(1, 1, 0), S b2 = (c - s)(1, 1, 0)
          vec(ctx, ...pr(0, 0, 0), ...pr(s1, s1, 0), K.T, { width: 2.2, head: 9 });
          if (Math.abs(s2) > 0.05) vec(ctx, ...pr(0, 0, 0), ...pr(s2, s2, 0), K.T, { width: 2.2, head: 9, dash: [5, 4] });
          tx(ctx, p.rot > 0.95 ? 'Sf_{1} = 2f_{1}' : 'Se_{1} ∈ E(2, T_{0})', pr(s1, s1, 0)[0] + 8, pr(s1, s1, 0)[1] + 16, { size: 14, color: K.T, align: 'left' });
          if (p.rot > 0.95) tx(ctx, 'Sf_{2} = 0', O3[0] - 14, O3[1] - 14, { size: 14, color: K.T, align: 'right' });
        });
        vec(ctx, ...pr(0, 0, 0), ...pr(...b1), K.v, { width: 3.2 });
        vec(ctx, ...pr(0, 0, 0), ...pr(...b2), K.v, { width: 3.2 });
        vec(ctx, ...pr(0, 0, 0), ...pr(0, 0, 1), K.v, { width: 3.2 });
        const nm = p.rot > 0.5 ? ['f_{1}', 'f_{2}', 'f_{3}'] : ['e_{1}', 'e_{2}', 'e_{3}'];
        tx(ctx, nm[0], pr(...b1)[0] - 10, pr(...b1)[1] + 12, { size: 15, color: K.v, align: 'right' });
        tx(ctx, nm[1], pr(...b2)[0] + 4, pr(...b2)[1] - 13, { size: 15, color: K.v, align: 'left' });
        tx(ctx, nm[2], pr(0, 0, 1)[0] - 10, pr(0, 0, 1)[1], { size: 15, color: K.v, align: 'right' });
        // the matrices of T_0 and S in the current basis
        const old = 1 - clamp(p.rot * 2), neu = clamp(p.rot * 2 - 1);
        const gray = (r, c) => (r === c ? K.e : C.GREY_B);
        tx(ctx, 'M(T_{0}) =', 576, 412, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 584, 378, [['2', '0', '0'], ['0', '2', '0'], ['0', '0', '5']], { cw: 30, ch: 22, size: 14, color: gray });
        tx(ctx, 'M(S) =', 740, 412, { size: 14.5, color: K.T, align: 'right' });
        fade(ctx, old, () => matrix(ctx, 748, 378, [['1', '1', '0'], ['1', '1', '0'], ['0', '0', '4']], { cw: 30, ch: 22, size: 14, color: () => K.T }));
        fade(ctx, neu, () => matrix(ctx, 748, 378, [['2', '0', '0'], ['0', '0', '0'], ['0', '0', '4']], { cw: 30, ch: 22, size: 14, color: gray }));
        tx(ctx, 'ST_{0} = T_{0}S', 890, 412, { size: 14, color: K.hi });
        fade(ctx, neu, () => tx(ctx, 'basis f_{1} = (1, 1, 0)/√2, f_{2} = (-1, 1, 0)/√2, f_{3} = e_{3}', 707, 460, { size: 13.5, color: K.v }));
      });
    }, { a: 1, b: 0, mB: 0, sS: 0, sp: 0, sr: 0, rot: 0 });
    const n = F.note(s, 'And Theorem 7.22 proves eigenvectors for distinct eigenvalues λ_{j} ≠ λ_{k} of a normal T are orthogonal.');
    s.step('7B.14 & 7B.15 (⇒): If T is self-adjoint (F=R, 7.29) or normal (F=C, 7.31), T is diagonalizable in an ONB of eigenvectors, so V = E(λ<sub>1</sub>, T) ⊕ ⋯ ⊕ E(λ<sub>m</sub>, T).', t => {
      F.say(t, n, 'And Theorem 7.22 proves eigenvectors for distinct eigenvalues λ_{j} ≠ λ_{k} of a normal T are orthogonal.');
    });
    s.step('7B.14 & 7B.15 (⇐): Pick an ONB of each eigenspace E(λ<sub>j</sub>, T) (6.35) and concatenate them; the result is an ONB of V consisting of eigenvectors of T.', t => {
      t.to(L, { mB: 1 }, { dur: 1 });
      F.say(t, n, 'Pairwise orthogonal eigenspaces that sum to V give an ONB of eigenvectors, so T is self-adjoint (R) or normal (C).');
    });
    s.step('7B.16 & 7B.17 (⇒): If an ONB diagonalizes every T ∈ E, then M(T) is diagonal (real when F = R), so M(T<sup>∗</sup>) = M(T)<sup>∗</sup> is diagonal too; diagonal matrices commute, so the elements of E are commuting normal (self-adjoint when F = R) operators.', t => {
      t.to(L, { sS: 1 }, { dur: 1.2 });
      F.say(t, n, '7B.16 & 7B.17 (⇐): Induct on n = dim V ≥ 1 (if every T ∈ E is a scalar multiple of I, any ONB works).');
    });
    s.step('7B.16 & 7B.17 Otherwise pick T<sub>0</sub> ∈ E that is not a scalar multiple of I; by 7B.2 (for C) or the Real Spectral Theorem (for R), T<sub>0</sub> has m ≥ 2 distinct eigenvalues.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { sp: 1 }, { dur: 1 });
      F.say(t, n, 'Thus V = E(λ_{1}, T_{0}) ⊕ ⋯ ⊕ E(λ_{m}, T_{0}) with 1 ≤ dim E(λ_{j}, T_{0}) < dim V, pairwise orthogonal.');
    });
    s.step('7B.16 & 7B.17 By Ex 7B.20(d) (for C) / 7B.19(b) (for R), the restrictions {S|<sub>E<sub>j</sub></sub> : S ∈ E} are commuting normal (or self-adjoint) operators on each E<sub>j</sub> = E(λ<sub>j</sub>, T<sub>0</sub>), which is S-invariant because ST<sub>0</sub> = T<sub>0</sub> S.', t => {
      t.to(L, { sr: 1 }, { dur: 0.7 });
      t.then(0.2);
      t.to(L, { rot: 1 }, { dur: 2 });
      F.say(t, n, 'Induction gives an ONB of each E_{j} diagonalizing {S|_{Ej}}; the E_{j} are orthogonal, so together these form an ONB of V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7B.18-7B.20
  (function () {
    if (!document.getElementById('s-7b18-7b20-reducing-subspaces-of-normal-operators')) return;
    const s = new Scene('#s-7b18-7b20-reducing-subspaces-of-normal-operators');
    F.title(s, 'Exercises 7B.18-7B.20: a rotation breaks 7.26, and invariant subspaces of normal operators reduce them');
    const PA = plane({ x: 34, y: 78, w: 280, h: 256, xr: [-2.8, 2.8], yr: [-2.6, 2.6] });
    const PB = plane({ x: 344, y: 76, w: 260, h: 256, xr: [-2.5, 2.5], yr: [-2.4, 2.4] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7B.18: the rotation T(x, y) = (-y, x)
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 22, 50, 302, 422, { title: '7B.18  T(x, y) = (-y, x) on R^{2}', color: K.bad });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        circ(ctx, ...A(0, 0), PA.k, K.s, { dash: [5, 4], width: 1.3 });
        const r5 = Math.sqrt(5) * PA.k, a0 = Math.atan2(-1, 2);
        arcArrow(ctx, ...A(0, 0), r5 + 10, a0, a0 - PI / 2 + 0.06, K.T);
        arcArrow(ctx, ...A(0, 0), r5 + 10, a0 - PI / 2, a0 - PI + 0.06, K.T);
        vec(ctx, ...A(0, 0), ...A(2, 1), K.v, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(-1, 2), K.T, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(-2, -1), K.bad, { width: 3 });
        ra(ctx, ...A(0, 0), ...A(2, 1), ...A(-1, 2), K.hi, 10);
        tx(ctx, 'v = (2, 1)', A(2, 1)[0] - 4, A(2, 1)[1] + 18, { size: 14, color: K.v, align: 'center' });
        tx(ctx, 'Tv = (-1, 2)', A(-1, 2)[0] + 10, A(-1, 2)[1] - 2, { size: 14, color: K.T, align: 'left' });
        tx(ctx, 'T^{2}v = (-2, -1) = -v', A(-2, -1)[0] - 4, A(-2, -1)[1] + 22, { size: 14, color: K.bad, align: 'left' });
        tx(ctx, 'b = 0, c = 1:  b^{2} = 0 < 4 = 4c', 173, 360, { size: 14, color: K.s });
        tx(ctx, 'T^{2}(x, y) = (-x, -y) = -I(x, y)', 173, 384, { size: 14, color: K.T });
        tx(ctx, 'T^{2} + 0T + 1I = 0: not invertible', 173, 408, { size: 14, color: K.bad, bold: true });
        tx(ctx, 'T^{*} = -T ≠ T: not self-adjoint,', 173, 436, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'so 7.26 does not apply', 173, 456, { size: 13.5, color: C.GREY_A });
      });
      // ---- 7B.19: self-adjoint T, invariant U, invariant U^perp
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 332, 50, 284, 422, { title: '7B.19  T = T^{*}, U invariant', color: K.T });
        PB.draw(ctx);
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        line(ctx, PB, 1, 1, K.U, { width: 2.8 });
        line(ctx, PB, 1, -1, K.U, { width: 2.4, dash: [7, 5] });
        tx(ctx, 'U', ...B(2.05, 1.65), { size: 16, color: K.U, align: 'left' });
        tx(ctx, 'U^{⊥}', ...B(-2.35, 1.62), { size: 16, color: K.U, align: 'left' });
        vec(ctx, ...B(0, 0), ...B(1.8, 1.8), K.T, { width: 2.4, head: 9 });
        vec(ctx, ...B(0, 0), ...B(-1.4, 1.4), K.T, { width: 2.4, head: 9 });
        vec(ctx, ...B(0, 0), ...B(0.6, 0.6), K.v, { width: 3.4 });
        vec(ctx, ...B(0, 0), ...B(-0.7, 0.7), K.v, { width: 3.4 });
        ra(ctx, ...B(0, 0), ...B(1, 1), ...B(-1, 1), K.hi, 10);
        tx(ctx, 'u', B(0.6, 0.6)[0] + 6, B(0.6, 0.6)[1] + 12, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'w', B(-0.7, 0.7)[0] - 6, B(-0.7, 0.7)[1] + 12, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'Tu = 3u', B(1.8, 1.8)[0] - 6, B(1.8, 1.8)[1] + 22, { size: 14, color: K.T, align: 'right' });
        tx(ctx, 'Tw = 2w', B(-1.4, 1.4)[0] + 8, B(-1.4, 1.4)[1] - 6, { size: 14, color: K.T, align: 'left' });
        tx(ctx, 'T = [[2.5, 0.5], [0.5, 2.5]]', 474, 360, { size: 14, color: K.T });
        tx(ctx, 'T(U) ⊆ U  ⇒  T^{*}(U^{⊥}) ⊆ U^{⊥}  (7A.4)', 474, 384, { size: 13.5, color: K.U });
        tx(ctx, 'T^{*} = T, so U^{⊥} is T-invariant', 474, 408, { size: 14, color: K.hi });
        tx(ctx, '⟨Tu_{1}, u_{2}⟩ = ⟨u_{1}, Tu_{2}⟩ in U:', 474, 436, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'T|_{U} and T|_{U⊥} are self-adjoint', 474, 456, { size: 13.5, color: C.GREY_A });
      });
      // ---- 7B.20: the block matrix of a normal T
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 624, 50, 314, 422, { title: '7B.20  normal T, U = span(e_{1}, e_{2})', color: K.s });
        const mx = 744, my = 124, cw = 50, ch = 34;
        tx(ctx, 'M(T) in e_{1}, e_{2}, f_{1}:', 680, 94, { size: 13.5, color: C.GREY_B, align: 'left' });
        ['e_{1}', 'e_{2}', 'f_{1}'].forEach((h, i) => {
          tx(ctx, h, mx + i * cw + cw / 2, my - 12, { size: 14, color: i < 2 ? K.U : K.v });
          tx(ctx, h, mx - 10, my + i * ch + ch / 2, { size: 14, color: i < 2 ? K.U : K.v, align: 'right' });
        });
        const bz = p.z > 0.5;
        const cells = [['1', '-2', bz ? '0' : 'b_{1}'], ['2', '1', bz ? '0' : 'b_{2}'], ['0', '0', '3']];
        matrix(ctx, mx, my, cells, {
          cw, ch, size: 15,
          color: (r, c) => (r < 2 && c === 2 ? (bz ? K.s : K.bad) : r === 2 && c < 2 ? C.GREY_C : C.WHITE),
          bg: (r, c) => (r < 2 && c < 2 ? K.U : r < 2 && c === 2 ? (bz ? K.s : K.bad) : null),
        });
        tx(ctx, 'A', mx - 36, my + ch, { size: 15, color: K.U, bold: true });
        tx(ctx, 'B', mx + 3 * cw + 16, my + ch, { size: 15, color: bz ? K.s : K.bad, bold: true });
        tx(ctx, 'zero: Te_{r} ∈ U', mx + cw, my + 3 * ch + 16, { size: 13, color: C.GREY_B });
        fade(ctx, p.cs * (1 - p.rs), () => {
          box(ctx, mx + 3, my + 1, cw - 6, 2 * ch - 2, K.v, { width: 2.4 });
          box(ctx, mx + 1, my + 3, 3 * cw - 2, ch - 6, K.phi, { width: 2.4, dash: [5, 3] });
        });
        fade(ctx, p.rs, () => box(ctx, mx + 1, my + 1, 2 * cw - 2, 2 * ch - 2, K.hi, { width: 2.6 }));
        // sums of squares: columns of A against rows of [A B]
        const bx = 690, kb = 13, extra = 1.6 * (1 - p.z);
        fade(ctx, 0.3 + 0.7 * p.cs, () => {
          tx(ctx, 'column r of A:  ‖Te_{r}‖^{2}', 781, 262, { size: 13.5, color: K.v });
          tx(ctx, 'row r of [A B]:  ‖T^{*}e_{r}‖^{2}', 781, 308, { size: 13.5, color: K.phi });
          tx(ctx, 'Σ_{r}', bx - 8, 284, { size: 14, color: K.v, align: 'right' });
          bar(ctx, bx, 284, 10, kb, K.v);
          tx(ctx, '5 + 5 = 10', bx + 10 * kb + 6, 284, { size: 13.5, color: K.v, align: 'left' });
          tx(ctx, 'Σ_{r}', bx - 8, 330, { size: 14, color: K.phi, align: 'right' });
          bar(ctx, bx, 330, 10, kb, K.phi);
          bar(ctx, bx + 10 * kb, 330, extra, kb, K.bad);
          tx(ctx, bz ? '10' : '10 + |B|^{2}', bx + (10 + extra) * kb + 6, 330, { size: 13.5, color: bz ? K.phi : K.bad, align: 'left' });
          tx(ctx, '‖Te_{r}‖ = ‖T^{*}e_{r}‖ (7.20) forces |B|^{2} = 0', 781, 356, { size: 13.5, color: K.s });
        });
        fade(ctx, p.z, () => {
          tx(ctx, '⟨e_{r}, Tf_{1}⟩ = b_{r} = 0:  Tf_{1} ∈ U^{⊥}', 781, 380, { size: 14, color: K.hi });
          tx(ctx, 'U^{⊥} T-invariant, U T^{*}-invariant', 781, 402, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, p.rs, () => {
          tx(ctx, 'M(T|_{U}) = A,  M((T|_{U})^{*}) = A^{*} = M(T^{*}|_{U})', 781, 428, { size: 13, color: K.hi });
          tx(ctx, 'AA^{*} = A^{*}A = 5I: T|_{U} normal; T|_{U⊥} = 3I', 781, 452, { size: 13, color: K.hi });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, cs: 0, z: 0, rs: 0 });
    const n = F.note(s, 'T^{2}(x, y) = T(−y, x) = (−x, −y) = −I(x, y), so T^{2} + 0·T + 1·I = 0, which is not invertible.');
    s.step('7B.18 Take V = R<sup>2</sup> (standard inner product), T(x, y) = (−y, x) (not self-adjoint), b = 0 and c = 1, so b<sup>2</sup> = 0 &lt; 4 = 4c.', t => {
      F.say(t, n, 'T^{2}(x, y) = T(−y, x) = (−x, −y) = −I(x, y), so T^{2} + 0·T + 1·I = 0, which is not invertible.');
    });
    s.step('7B.19 Assume T = T<sup>∗</sup> and U is T-invariant: (a) by Ex 7A.4, U<sup>⊥</sup> is T<sup>∗</sup>−invariant, which is the same as T-invariant.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      F.say(t, n, '(b)-(c) For u_{1}, u_{2} ∈ U, ⟨(T|_{U})u_{1}, u_{2}⟩ = ⟨Tu_{1}, u_{2}⟩ = ⟨u_{1}, Tu_{2}⟩ = ⟨u_{1}, (T|_{U})u_{2}⟩; same on U^{⊥}.');
    });
    s.step('7B.20(a) Non-circular proof over both R and C: pick an ONB e<sub>1</sub>, …, e<sub>m</sub> of U and extend it by an ONB f<sub>1</sub>, …, f<sub>k</sub> of U<sup>⊥</sup> to an ONB of V.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { cs: 1 }, { dur: 1 });
      F.say(t, n, 'U T-inv ⇒ ‖Te_{r}‖^{2} = Σ_{j} |⟨Te_{r}, e_{j}⟩|^{2}, while ‖T^{∗}e_{r}‖^{2} = Σ_{j} |⟨T^{∗}e_{r}, e_{j}⟩|^{2} + Σ_{s} |⟨T^{∗}e_{r}, f_{s}⟩|^{2}.');
    });
    s.step('7B.20(a)-(b) Summing r = 1, …, m and using ‖Te<sub>r</sub>‖<sup>2</sup> = ‖T<sup>∗</sup> e<sub>r</sub>‖<sup>2</sup> (7.20) cancels Σ<sub>r,j</sub> |⟨Te<sub>r</sub>, e<sub>j</sub>⟩|<sup>2</sup> = Σ<sub>r,j</sub> |⟨T<sup>∗</sup> e<sub>r</sub>, e<sub>j</sub>⟩|<sup>2</sup>, leaving Σ<sub>r,s</sub> |⟨T<sup>∗</sup> e<sub>r</sub>, f<sub>s</sub>⟩|<sup>2</sup> = 0, so ⟨e<sub>r</sub>, T f<sub>s</sub>⟩ = 0.', t => {
      t.to(L, { z: 1 }, { dur: 1.4 });
      F.say(t, n, 'Hence T f_{s} ∈ U^{⊥} (proving (a): U^{⊥} is T-invariant), and Ex 7A.4 on U^{⊥} gives (b): U is T^{∗}-invariant.');
    });
    s.step('7B.20(c)-(d) For u<sub>1</sub>, u<sub>2</sub> ∈ U, ⟨(T|<sub>U</sub>)u<sub>1</sub>, u<sub>2</sub>⟩ = ⟨u<sub>1</sub>, T<sup>∗</sup> u<sub>2</sub>⟩ = ⟨u<sub>1</sub>, (T<sup>∗</sup>)|<sub>U</sub> u<sub>2</sub>⟩, so (T|<sub>U</sub>)<sup>∗</sup> = (T<sup>∗</sup>)|<sub>U</sub>.', t => {
      t.to(L, { rs: 1 }, { dur: 1 });
      F.say(t, n, 'And ‖(T|_{U})u‖ = ‖Tu‖ = ‖T^{∗} u‖ = ‖(T|_{U})^{∗} u‖ ⇒ T|_{U} is normal (7.20); likewise T|_{U⊥}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7B.21-7B.22
  (function () {
    if (!document.getElementById('s-7b21-7b22-spectrum-23-polynomial-vs-jordan')) return;
    const s = new Scene('#s-7b21-7b22-spectrum-23-polynomial-vs-jordan');
    F.title(s, 'Exercises 7B.21-7B.22: spectrum {2, 3} forces (T - 2I)(T - 3I) = 0 only when T is self-adjoint');
    // T on R^2 with e_1 at 30° (eigenvalue 2) and e_2 at 120° (eigenvalue 3): T = [[2.25, -0.433], [-0.433, 2.75]].
    const PA = plane({ x: 34, y: 86, w: 280, h: 252, xr: [-3.3, 3.3], yr: [-3.15, 3.15] });
    const PG = plane({ x: 362, y: 84, w: 236, h: 196, xr: [1.2, 3.8], yr: [-0.45, 1.6], equal: false, grid: false });
    const c3 = Math.cos(PI / 6), s3 = Math.sin(PI / 6);
    const e1 = [c3, s3], e2 = [-s3, c3];
    const TM = [[2 * c3 * c3 + 3 * s3 * s3, (2 - 3) * c3 * s3], [(2 - 3) * c3 * s3, 2 * s3 * s3 + 3 * c3 * c3]];
    const pz = z => z * z - 5 * z + 6;
    const L = F.layer(s, (ctx, p) => {
      // ---- 7B.21 picture: an ONB of eigenvectors
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 22, 50, 302, 422, { title: '7B.21  T = T^{*}, eigenvalues 2 and 3', color: K.s });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        line(ctx, PA, ...e1, K.U, { width: 1.6 });
        line(ctx, PA, ...e2, K.U, { width: 1.6 });
        circ(ctx, ...A(0, 0), PA.k, K.s, { dash: [5, 4], width: 1.3 });
        ell(ctx, PA, TM, K.w, { fill: K.w, fa: 0.1 });
        vec(ctx, ...A(0, 0), ...A(2 * e1[0], 2 * e1[1]), K.T, { width: 2, head: 9 });
        vec(ctx, ...A(0, 0), ...A(3 * e2[0], 3 * e2[1]), K.T, { width: 2, head: 9 });
        vec(ctx, ...A(0, 0), ...A(...e1), K.v, { width: 3.4 });
        vec(ctx, ...A(0, 0), ...A(...e2), K.v, { width: 3.4 });
        ra(ctx, ...A(0, 0), ...A(...e1), ...A(...e2), K.hi, 10);
        tx(ctx, 'e_{1}', A(...e1)[0] + 2, A(...e1)[1] + 14, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', A(...e2)[0] - 8, A(...e2)[1] + 4, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'Te_{1} = 2e_{1}', A(2 * e1[0], 2 * e1[1])[0] - 2, A(2 * e1[0], 2 * e1[1])[1] + 22, { size: 14, color: K.T, align: 'left' });
        tx(ctx, 'Te_{2} = 3e_{2}', A(3 * e2[0], 3 * e2[1])[0] + 10, A(3 * e2[0], 3 * e2[1])[1] + 4, { size: 14, color: K.T, align: 'left' });
        // the chain v -> (T - 2I)v -> (T - 3I)(T - 2I)v = 0, with v = 1.3 e_1 + 1.8 e_2
        const v = [1.3 * e1[0] + 1.8 * e2[0], 1.3 * e1[1] + 1.8 * e2[1]], w = [1.8 * e2[0], 1.8 * e2[1]];
        fade(ctx, p.ch, () => {
          vec(ctx, ...A(0, 0), ...A(...v), K.v, { width: 2.4, dash: [6, 4] });
          tx(ctx, 'v', A(...v)[0] + 8, A(...v)[1] - 4, { size: 15, color: K.v, align: 'left' });
        });
        fade(ctx, clamp(p.ch * 2 - 0.6), () => {
          seg(ctx, ...A(...v), ...A(...w), C.GREY_C, { width: 1.3, dash: [3, 3] });
          vec(ctx, ...A(0, 0), ...A(...w), K.T, { width: 3.2 });
          tx(ctx, '(T - 2I)v = 1.8e_{2}', A(...w)[0] - 22, A(...w)[1] + 12, { size: 13.5, color: K.T, align: 'right' });
        });
        fade(ctx, clamp(p.ch * 2 - 1.2), () => {
          circ(ctx, ...A(0, 0), 8, K.hi, { width: 2.4 });
          tx(ctx, '(T - 3I)(T - 2I)v = 0', 173, 352, { size: 14, color: K.hi, bold: true });
        });
        tx(ctx, 'e_{1} at 30°, e_{2} at 120°: an ONB', 173, 378, { size: 14, color: K.v });
        tx(ctx, 'every λ_{k} ∈ {2, 3}', 173, 400, { size: 14.5, color: K.e });
        fade(ctx, p.ch, () => {
          tx(ctx, 'v = 1.3e_{1} + 1.8e_{2}:  T - 2I kills the e_{1} part,', 173, 428, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'then T - 3I kills the e_{2} part', 173, 450, { size: 13.5, color: C.GREY_A });
        });
      });
      // ---- the polynomial p(z) = z^2 - 5z + 6
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 332, 50, 284, 422, { title: 'p(z) = z^{2} - 5z + 6', color: K.p });
        const G = (x, y) => [PG.X(x), PG.Y(y)];
        seg(ctx, PG.x, PG.Y(0), PG.x + PG.w, PG.Y(0), C.GREY_C, { width: 1.3 });
        seg(ctx, PG.X(1.4), PG.y, PG.X(1.4), PG.y + PG.h, C.GREY_C, { width: 1.3 });
        [[2, '2'], [3, '3']].forEach(([x, sx]) => tx(ctx, sx, PG.X(x), PG.Y(0) + 16, { size: 13, color: C.GREY_B }));
        [[1, '1']].forEach(([y, sy]) => { seg(ctx, PG.X(1.4) - 4, PG.Y(y), PG.X(1.4) + 4, PG.Y(y), C.GREY_C, { width: 1.3 }); tx(ctx, sy, PG.X(1.4) - 9, PG.Y(y), { size: 13, color: C.GREY_B, align: 'right' }); });
        ctx.save(); ctx.strokeStyle = K.p; ctx.lineWidth = 2.8; ctx.beginPath();
        for (let i = 0; i <= 120; i++) { const z = 1.25 + 2.5 * i / 120, X = PG.X(z), Y = PG.Y(pz(z)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
        ctx.stroke(); ctx.restore();
        dot(ctx, ...G(2, 0), K.e, 6.5);
        dot(ctx, ...G(3, 0), K.e, 6.5);
        dot(ctx, ...G(2.5, -0.25), K.p, 3.5);
        tx(ctx, '(2.5, -0.25)', G(2.5, -0.25)[0], G(2.5, -0.25)[1] + 16, { size: 13, color: K.p });
        tx(ctx, '= (z - 2)(z - 3)', 474, 302, { size: 15, color: K.p });
        tx(ctx, 'p(2) = 0,  p(3) = 0', 474, 326, { size: 14.5, color: K.e });
        fade(ctx, p.sl, () => {
          tx(ctx, 'n = 5:', 352, 362, { size: 13.5, color: C.GREY_B, align: 'left' });
          tx(ctx, 'λ_{k}', 404, 362, { size: 14, color: K.e, align: 'right' });
          slots(ctx, 414, 346, ['2', '3', '3', '2', '3'], { cw: 32, ch: 30, gap: 5, size: 14.5, color: K.e });
          tx(ctx, 'p(λ_{k})', 404, 402, { size: 14, color: K.p, align: 'right' });
          slots(ctx, 414, 386, ['0', '0', '0', '0', '0'], { cw: 32, ch: 30, gap: 5, size: 14.5, color: K.p, textColor: K.hi });
          tx(ctx, 'p(T)e_{k} = p(λ_{k})e_{k} = 0 for every k', 474, 438, { size: 13.5, color: K.hi });
          tx(ctx, 'so p(T) = 0 on a basis, hence p(T) = 0', 474, 460, { size: 13.5, color: K.hi });
        });
      });
      // ---- 7B.22: the non-normal T on C^3
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 624, 50, 314, 422, { title: '7B.22  non-normal T on C^{3}', color: K.bad });
        tx(ctx, 'M(T) =', 724, 120, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 734, 84, [['2', '1', '0'], ['0', '2', '0'], ['0', '0', '3']], {
          cw: 40, ch: 24, size: 15,
          color: (r, c) => (r === c ? K.e : r === 0 && c === 1 ? K.bad : C.GREY_B),
          bg: (r, c) => (r === 0 && c === 1 ? K.bad : null),
        });
        tx(ctx, 'upper-triangular: eigenvalues 2, 3', 781, 172, { size: 13.5, color: K.e });
        tx(ctx, 'MM^{*} ≠ M^{*}M: T is not normal', 781, 194, { size: 13.5, color: C.GREY_A });
        const rx = 720, cw = 36, gp = 6;
        const rowY = [226, 300, 374];
        const rows = [['0', '1', '0'], ['1', '0', '0'], ['-1', '0', '0']];
        const lab = ['e_{2}', '(T - 2I)e_{2} = e_{1}', '(T - 3I)e_{1} = -e_{1}'];
        const vis = [p.c1, p.c2, p.c3];
        rows.forEach((r, i) => fade(ctx, 0.25 + 0.75 * vis[i], () => {
          slots(ctx, rx, rowY[i], r, { cw, ch: 30, gap: gp, size: 15, color: i === 2 ? K.bad : K.v, textColor: i === 2 ? K.bad : C.WHITE });
          tx(ctx, lab[i], rx + 3 * cw + 2 * gp + 10, rowY[i] + 15, { size: 14, color: i === 2 ? K.bad : K.v, align: 'left' });
        }));
        const ax = rx + (3 * cw + 2 * gp) / 2;
        vec(ctx, ax, rowY[0] + 34, ax, rowY[1] - 4, K.T, { width: 2.4, head: 9, u: p.c2 });
        vec(ctx, ax, rowY[1] + 34, ax, rowY[2] - 4, K.T, { width: 2.4, head: 9, u: p.c3 });
        fade(ctx, p.c2, () => tx(ctx, 'T - 2I', ax - 12, (rowY[0] + rowY[1] + 30) / 2, { size: 13.5, color: K.T, align: 'right' }));
        fade(ctx, p.c3, () => {
          tx(ctx, 'T - 3I', ax - 12, (rowY[1] + rowY[2] + 30) / 2, { size: 13.5, color: K.T, align: 'right' });
          tx(ctx, '(T^{2} - 5T + 6I)e_{2} = (-1, 0, 0) ≠ 0', 781, 432, { size: 13.5, color: K.bad, bold: true });
          tx(ctx, 'e_{2} is not an eigenvector', 781, 456, { size: 13.5, color: C.GREY_A });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, ch: 0, sl: 0, c1: 0, c2: 0, c3: 0 });
    const n = F.note(s, 'Because 2 and 3 are the only eigenvalues of T, every λ_{k} belongs to {2, 3}.');
    s.step('7B.21 By the Spectral Theorem (7.29 if F = R, or 7.31 if F = C), self-adjoint T has an ONB e<sub>1</sub>, …, e<sub>n</sub> of eigenvectors with Te<sub>k</sub> = λ<sub>k</sub> e<sub>k</sub>.', t => {
      F.say(t, n, 'Because 2 and 3 are the only eigenvalues of T, every λ_{k} belongs to {2, 3}.');
    });
    s.step('7B.21 Notice the quadratic z<sup>2</sup> − 5z + 6 factors as (z − 2)(z − 3), which vanishes at z = 2 and at z = 3.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      F.say(t, n, 'Alternatively via Theorem 7.27 + 5.27(a): minpoly(T) has no repeated roots and its zeros are 2 and 3.');
    });
    s.step('7B.21 Evaluating on each basis vector e<sub>k</sub> gives (T<sup>2</sup> − 5T + 6I)e<sub>k</sub> = (λ<sub>k</sub><sup>2</sup> − 5 λ<sub>k</sub> + 6)e<sub>k</sub> = (λ<sub>k</sub> − 2)(λ<sub>k</sub> − 3)e<sub>k</sub> = 0.', t => {
      t.to(L, { eA: 1, sl: 1 }, { dur: 0.9 });
      t.to(L, { ch: 1 }, { dur: 2.2 });
      F.say(t, n, 'Since T^{2} − 5T + 6I vanishes on a basis of V, T^{2} − 5T + 6I = 0.');
    });
    s.step('7B.22 On C<sup>3</sup>, define T(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>) = (2 z<sub>1</sub> + z<sub>2</sub>, 2 z<sub>2</sub>, 3 z<sub>3</sub>), i.e. M(T) = [[2, 1, 0], [0, 2, 0], [0, 0, 3]].', t => {
      t.to(L, { eA: 0, eB: 0, eC: 1 }, { dur: 0.9 });
      F.say(t, n, 'Upper-triangular ⇒ eigenvalues are the diagonal entries {2, 3} (Theorem 5.41).');
    });
    s.step('7B.22 Evaluate (T<sup>2</sup> − 5T + 6I) = (T − 3I)(T − 2I) on e<sub>2</sub> = (0, 1, 0):', t => {
      t.to(L, { c1: 1 }, { dur: 0.5 });
      t.then(0.1);
      t.to(L, { c2: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { c3: 1 }, { dur: 0.9 });
      F.say(t, n, '(T − 2I)e_{2} = e_{1}, and (T − 3I)e_{1} = −e_{1} ≠ 0 ⇒ (T^{2} − 5T + 6I)e_{2} = (−1, 0, 0) ≠ 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7B.23
  (function () {
    if (!document.getElementById('s-7b23-backward-error-eigenvalue-stability')) return;
    const s = new Scene('#s-7b23-backward-error-eigenvalue-stability');
    F.title(s, "Exercise 7B.23: a small residual ‖Tv - λv‖ < ε puts an eigenvalue λ' within ε of λ");
    // T self-adjoint on R^2: e_1 at 20° with eigenvalue 1, e_2 at 110° with eigenvalue 3.
    // v at 40° (so <v, e_1> = cos 20°, <v, e_2> = sin 20°), lam = 1.3, eps = 0.7.
    const P = plane({ x: 34, y: 76, w: 400, h: 278, xr: [-0.78, 1.72], yr: [-0.42, 1.72], grid: false });
    const al = 20 * PI / 180, e1 = [Math.cos(al), Math.sin(al)], e2 = [-Math.sin(al), Math.cos(al)];
    const c1 = Math.cos(al), c2 = Math.sin(al), lam = 1.3;
    const fromE = (a, b) => [a * e1[0] + b * e2[0], a * e1[1] + b * e2[1]];
    const v = fromE(c1, c2), Tv = fromE(1 * c1, 3 * c2), lv = fromE(lam * c1, lam * c2);
    const NL = { x0: 500, k: 112 };   // number line: stage x = x0 + k * value
    const NX = u => NL.x0 + NL.k * u;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the unit vector v in the ONB of eigenvectors
      fade(ctx, 0.75 + 0.25 * Math.max(1 - p.b1, p.r), () => {
        panel(ctx, 22, 50, 424, 422, { title: 'T = T^{*}: Te_{1} = 1e_{1},  Te_{2} = 3e_{2};  λ = 1.3', color: K.v });
        const A = (x, y) => [P.X(x), P.Y(y)];
        line(ctx, P, ...e1, K.U, { width: 1.5 });
        line(ctx, P, ...e2, K.U, { width: 1.5 });
        clipP(ctx, P, () => circ(ctx, ...A(0, 0), P.k, K.s, { dash: [5, 4], width: 1.4 }));
        ra(ctx, ...A(0, 0), ...A(...e1), ...A(...e2), K.hi, 10);
        // coordinates of v
        const pv1 = fromE(c1, 0), pv2 = fromE(0, c2);
        seg(ctx, ...A(...v), ...A(...pv1), C.GREY_C, { width: 1.2, dash: [3, 3] });
        seg(ctx, ...A(...v), ...A(...pv2), C.GREY_C, { width: 1.2, dash: [3, 3] });
        dot(ctx, ...A(...pv1), K.s, 4); dot(ctx, ...A(...pv2), K.s, 4);
        tx(ctx, '0.94', A(...pv1)[0] - 4, A(...pv1)[1] + 18, { size: 13, color: K.s, align: 'right' });
        tx(ctx, '0.34', A(...pv2)[0] - 8, A(...pv2)[1] + 2, { size: 13, color: K.s, align: 'right' });
        vec(ctx, ...A(0, 0), ...A(...e1), K.v, { width: 2.2, head: 9, dash: [] });
        vec(ctx, ...A(0, 0), ...A(...e2), K.v, { width: 2.2, head: 9 });
        tx(ctx, 'e_{1}', A(...e1)[0] + 10, A(...e1)[1] + 2, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', A(...e2)[0] - 8, A(...e2)[1] - 2, { size: 15, color: K.v, align: 'right' });
        fade(ctx, p.r, () => {
          vec(ctx, ...A(0, 0), ...A(...Tv), K.T, { width: 2.6 });
          vec(ctx, ...A(0, 0), ...A(...lv), K.s, { width: 2.2, dash: [6, 4] });
          vec(ctx, ...A(...lv), ...A(...Tv), K.bad, { width: 3.4 });
          tx(ctx, 'Tv', A(...Tv)[0] - 8, A(...Tv)[1] - 6, { size: 15, color: K.T, align: 'right' });
          tx(ctx, 'λv', A(...lv)[0] + 8, A(...lv)[1] + 6, { size: 15, color: K.s, align: 'left' });
          const m = [(Tv[0] + lv[0]) / 2, (Tv[1] + lv[1]) / 2];
          tx(ctx, 'Tv - λv', A(...m)[0] + 10, A(...m)[1] - 6, { size: 14.5, color: K.bad, align: 'left', bold: true });
        });
        vec(ctx, ...A(0, 0), ...A(...v), K.v, { width: 3.6 });
        tx(ctx, 'v', A(...v)[0] + 6, A(...v)[1] + 12, { size: 16, color: K.v, align: 'left', bold: true });
        tx(ctx, 'v = 0.94e_{1} + 0.34e_{2},  ‖v‖^{2} = 0.88 + 0.12 = 1', 234, 376, { size: 14, color: K.v });
        fade(ctx, 0.25 + 0.75 * p.r, () => {
          tx(ctx, 'Tv - λv = (1 - 1.3)(0.94)e_{1} + (3 - 1.3)(0.34)e_{2}', 234, 404, { size: 14, color: K.bad });
          tx(ctx, '= -0.28e_{1} + 0.58e_{2}', 234, 426, { size: 14, color: K.bad });
          tx(ctx, '‖Tv - λv‖ = 0.65 < ε = 0.7', 234, 452, { size: 14.5, color: K.hi, bold: true });
        });
      });
      // ---- right: eigenvalues on the line, then Parseval and the closest eigenvalue
      panel(ctx, 456, 50, 482, 422, { title: 'Parseval on the residual, then the closest eigenvalue', color: K.T });
      const ny = 130;
      fade(ctx, p.iv, () => {
        ctx.save(); ctx.globalAlpha *= 0.22; ctx.fillStyle = K.hi; ctx.fillRect(NX(0.6), ny - 14, NX(2.0) - NX(0.6), 28); ctx.restore();
        seg(ctx, NX(0.6), ny - 16, NX(0.6), ny + 16, K.hi, { width: 1.6 });
        seg(ctx, NX(2.0), ny - 16, NX(2.0), ny + 16, K.hi, { width: 1.6 });
        tx(ctx, 'λ - ε = 0.6', NX(0.6), ny - 30, { size: 13, color: K.hi });
        tx(ctx, 'λ + ε = 2', NX(2.0), ny - 30, { size: 13, color: K.hi });
      });
      seg(ctx, NX(-0.15), ny, NX(3.5), ny, C.GREY_C, { width: 1.4 });
      [0, 1, 2, 3].forEach(u => { seg(ctx, NX(u), ny - 4, NX(u), ny + 4, C.GREY_C, { width: 1.3 }); tx(ctx, String(u), NX(u), ny + 22, { size: 13, color: C.GREY_B }); });
      fade(ctx, p.lb, () => {
        vec(ctx, NX(lam), ny + 10, NX(1) + 2, ny + 10, K.s, { width: 1.8, head: 7 });
        vec(ctx, NX(lam), ny - 10, NX(3) - 6, ny - 10, C.GREY_B, { width: 1.4, head: 7, dash: [4, 3] });
        tx(ctx, '1.7', NX(2.6), ny - 22, { size: 13, color: C.GREY_B });
        tx(ctx, '0.3', NX(1.15), ny + 22, { size: 13, color: K.s });
        circ(ctx, NX(1), ny, 10, K.hi, { width: 2.2 });
        tx(ctx, "= λ'", NX(1) + 12, ny + 44, { size: 14, color: K.hi, align: 'left' });
      });
      dot(ctx, NX(1), ny, K.e, 6); dot(ctx, NX(3), ny, K.e, 6);
      tx(ctx, 'λ_{1}', NX(1), ny + 44, { size: 14, color: K.e });
      tx(ctx, 'λ_{2}', NX(3), ny + 44, { size: 14, color: K.e });
      seg(ctx, NX(lam), ny - 10, NX(lam), ny + 10, K.s, { width: 3 });
      tx(ctx, 'λ = 1.3', NX(1.64), ny + 44, { size: 14, color: K.s });
      // table of the two terms
      const tc = [668, 760, 852], ty = 218;
      tx(ctx, 'k = 1', tc[1], ty, { size: 13.5, color: C.GREY_B });
      tx(ctx, 'k = 2', tc[2], ty, { size: 13.5, color: C.GREY_B });
      const rowsT = [
        ['|⟨v, e_{k}⟩|^{2}', '0.88', '0.12', K.v],
        ['|λ_{k} - λ|^{2}', '0.09', '2.89', K.e],
        ['product', '0.08', '0.34', K.bad],
      ];
      rowsT.forEach((r, i) => fade(ctx, i < 2 ? 1 : 0.25 + 0.75 * p.b1, () => {
        tx(ctx, r[0], tc[0], ty + 24 * (i + 1), { size: 14, color: r[3] });
        tx(ctx, r[1], tc[1], ty + 24 * (i + 1), { size: 14, color: r[3] });
        tx(ctx, r[2], tc[2], ty + 24 * (i + 1), { size: 14, color: r[3] });
      }));
      // bars, scale: 0.49 -> 392 units
      const bx = 500, kb = 800, eps2 = 0.49;
      fade(ctx, p.b1, () => {
        seg(ctx, bx + eps2 * kb, 338, bx + eps2 * kb, 428, K.hi, { width: 1.8, dash: [5, 4] });
        tx(ctx, 'ε^{2} = 0.49', bx + eps2 * kb + 2, 326, { size: 13.5, color: K.hi, align: 'right' });
        tx(ctx, '‖Tv - λv‖^{2} = 0.08 + 0.34 = 0.42 < ε^{2}', bx, 326, { size: 14, color: K.bad, align: 'left' });
        bar(ctx, bx, 350, 0.0795, kb, K.e);
        bar(ctx, bx + 0.0795 * kb, 350, 0.3381, kb, K.bad);
      });
      fade(ctx, p.lb, () => {
        tx(ctx, "|λ' - λ|^{2} Σ |⟨v, e_{k}⟩|^{2} = 0.09 · 1 = 0.09 ≤ 0.42", bx, 386, { size: 14, color: K.s, align: 'left' });
        bar(ctx, bx, 410, 0.09 * c1 * c1, kb, K.s);
        bar(ctx, bx + 0.09 * c1 * c1 * kb, 410, 0.09 * c2 * c2, kb, C.GREEN_E);
      });
      fade(ctx, p.iv, () => {
        tx(ctx, "|λ - λ'|^{2} = 0.09 < 0.49 = ε^{2},  so |λ - λ'| = 0.3 < 0.7 = ε", 697, 456, { size: 14, color: K.hi, bold: true });
      });
    }, { r: 0, b1: 0, lb: 0, iv: 0 });
    const n = F.note(s, 'Expand unit vector v (‖v‖ = 1) via 6.30(a)-(b): v = Σ_{k=1}^{n} ⟨v, e_{k}⟩ e_{k} and Σ_{k} |⟨v, e_{k}⟩|^{2} = 1.');
    s.step('7B.23 By the Spectral Theorem (7.29 / 7.31), choose an ONB e<sub>1</sub>, …, e<sub>n</sub> of V of eigenvectors of T, with Te<sub>k</sub> = λ<sub>k</sub> e<sub>k</sub>.', t => {
      F.say(t, n, 'Expand unit vector v (‖v‖ = 1) via 6.30(a)-(b): v = Σ_{k=1}^{n} ⟨v, e_{k}⟩ e_{k} and Σ_{k} |⟨v, e_{k}⟩|^{2} = 1.');
    });
    s.step('7B.23 Compute the residual vector Tv − λ v in this ONB:', t => {
      t.to(L, { r: 1 }, { dur: 1.2 });
      F.say(t, n, 'Tv − λ v = Σ_{k=1}^{n} (λ_{k} − λ) ⟨v, e_{k}⟩ e_{k}.');
    });
    s.step('7B.23 By orthonormality of e<sub>1</sub>, …, e<sub>n</sub> (Pythagorean Theorem 6.12 / 6.25) and the hypothesis ‖Tv − λ v‖ &lt; ε:', t => {
      t.to(L, { b1: 1 }, { dur: 1.2 });
      F.say(t, n, 'ε^{2} > ‖Tv − λ v‖^{2} = Σ_{k=1}^{n} |λ_{k} − λ|^{2} |⟨v, e_{k}⟩|^{2}.');
    });
    s.step("7B.23 Let λ′ ∈ {λ<sub>1</sub>, …, λ<sub>n</sub>} be an eigenvalue minimizing |λ<sub>k</sub> − λ|, so |λ′ − λ| ≤ |λ<sub>k</sub> − λ| for every k.", t => {
      t.to(L, { lb: 1 }, { dur: 1.2 });
      F.say(t, n, "ε^{2} > Σ_{k=1}^{n} |λ′ − λ|^{2} |⟨v, e_{k}⟩|^{2} = |λ′ − λ|^{2} Σ_{k} |⟨v, e_{k}⟩|^{2} = |λ′ − λ|^{2}.");
    });
    s.step("7B.23 Taking nonnegative square roots of |λ − λ′|<sup>2</sup> &lt; ε<sup>2</sup> gives |λ − λ′| &lt; ε", t => {
      t.to(L, { iv: 1 }, { dur: 1.2 });
      F.say(t, n, '(Note: proof works identically for any normal operator over C as well).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7B.24-7B.25
  (function () {
    if (!document.getElementById('s-7b24-7b25-custom-ip-diag-and-spectral-pinv')) return;
    const s = new Scene('#s-7b24-7b25-custom-ip-diag-and-spectral-pinv');
    F.title(s, 'Exercises 7B.24-7B.25: diagonalizable means self-adjoint for a chosen inner product; T^{†} on eigenvectors');
    // 7B.24: T = [[3, 0], [0.5, 2]] on R^2, B = (u_1, u_2) = ((1, 0), (1, 1)), A = M(T, B) = [[2.5, 0.5], [0.5, 2.5]];
    // eigenvectors w_1 = (u_1 + u_2)/√2 = (2, 1)/√2 (eigenvalue 3), w_2 = (u_1 - u_2)/√2 = (0, -1)/√2 (eigenvalue 2).
    const P = plane({ x: 34, y: 80, w: 420, h: 250, xr: [-4.6, 4.6], yr: [-2.75, 2.75] });
    // 7B.25: e_1 at 30° (eigenvalue 2), e_2 at 120° (eigenvalue 0).
    const Q = plane({ x: 488, y: 80, w: 236, h: 250, xr: [-1.9, 1.9], yr: [-2, 2] });
    const w1 = [2 * H, H], w2 = [0, -H];
    const f1 = [Math.cos(PI / 6), Math.sin(PI / 6)], f2 = [-Math.sin(PI / 6), Math.cos(PI / 6)];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7B.24
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 444, 422, { title: '7B.24  T(x, y) = (3x, 0.5x + 2y) on U = R^{2}', color: K.U });
        P.draw(ctx);
        const A = (x, y) => [P.X(x), P.Y(y)];
        line(ctx, P, 2, 1, K.U, { width: 2 });
        line(ctx, P, 0, 1, K.U, { width: 2 });
        // the B-grid and the unit circle of <.,.>_B
        fade(ctx, p.g, () => {
          clipP(ctx, P, () => fade(ctx, 0.55, () => {
            for (let k = -6; k <= 6; k++) {
              seg(ctx, ...A(k - 4, -4), ...A(k + 4, 4), C.BLUE_E, { width: 1 });   // lines a u_1 + t u_2 with a = k
              seg(ctx, ...A(-8, k), ...A(8, k), C.BLUE_E, { width: 1 });            // lines t u_1 + b u_2 with b = k
            }
          }));
          ell(ctx, P, [[1, 1], [0, 1]], K.s, { fill: K.s, fa: 0.1, width: 2.4 });
          vec(ctx, ...A(0, 0), ...A(1, 0), C.BLUE_D, { width: 3 });
          vec(ctx, ...A(0, 0), ...A(1, 1), C.BLUE_D, { width: 3 });
          tx(ctx, 'u_{1}', A(1, 0)[0] + 4, A(1, 0)[1] + 14, { size: 15, color: C.BLUE_D, align: 'left' });
          tx(ctx, 'u_{2}', A(1, 1)[0] - 8, A(1, 1)[1] - 8, { size: 15, color: C.BLUE_D, align: 'right' });
          tx(ctx, '‖·‖_{B} = 1', A(-1.25, -1.08)[0], A(-1.25, -1.08)[1], { size: 13.5, color: K.s, align: 'right' });
        });
        fade(ctx, p.st, () => {
          ell(ctx, P, [[3, 3], [0.5, 2.5]], K.w, { width: 2, dash: [6, 4] });
          tx(ctx, 'T(‖·‖_{B} = 1)', A(-3.1, -1.85)[0], A(-3.1, -1.85)[1], { size: 13.5, color: K.w });
        });
        vec(ctx, ...A(0, 0), ...A(3 * w1[0], 3 * w1[1]), K.T, { width: 2, head: 9 });
        vec(ctx, ...A(0, 0), ...A(2 * w2[0], 2 * w2[1]), K.T, { width: 2, head: 9 });
        vec(ctx, ...A(0, 0), ...A(...w1), K.v, { width: 3.4 });
        vec(ctx, ...A(0, 0), ...A(...w2), K.v, { width: 3.4 });
        fade(ctx, p.st, () => ra(ctx, ...A(0, 0), ...A(...w1), ...A(...w2), K.hi, 10));
        tx(ctx, 'w_{1}', A(...w1)[0] + 6, A(...w1)[1] + 16, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'w_{2}', A(...w2)[0] + 8, A(...w2)[1] + 4, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'Tw_{1} = 3w_{1}', A(3 * w1[0], 3 * w1[1])[0] - 30, A(3 * w1[0], 3 * w1[1])[1] + 30, { size: 14, color: K.T, align: 'right' });
        tx(ctx, 'Tw_{2} = 2w_{2}', A(2 * w2[0], 2 * w2[1])[0] + 8, A(2 * w2[0], 2 * w2[1])[1] + 2, { size: 14, color: K.T, align: 'left' });
        tx(ctx, 'w_{1} · w_{2} = -1/2 ≠ 0:  not orthogonal for the dot product', 244, 350, { size: 13.5, color: K.v });
        tx(ctx, 'M(T, (w_{1}, w_{2})) = diag(3, 2) = its transpose', 244, 372, { size: 14, color: K.e });
        fade(ctx, 0.2 + 0.8 * p.g, () => {
          tx(ctx, 'A = M(T, (u_{1}, u_{2})) = [[2.5, 0.5], [0.5, 2.5]] = A^{t}', 244, 400, { size: 14, color: K.T });
          tx(ctx, '⟨a_{1}u_{1} + a_{2}u_{2}, b_{1}u_{1} + b_{2}u_{2}⟩_{B} = a_{1}b_{1} + a_{2}b_{2}', 244, 422, { size: 13.5, color: K.s });
        });
        fade(ctx, p.st, () => {
          tx(ctx, 'w_{k} = (u_{1} ± u_{2})/√2:  ⟨w_{1}, w_{2}⟩_{B} = (1 - 1)/2 = 0', 244, 448, { size: 14, color: K.hi, bold: true });
        });
      });
      // ---- 7B.25
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 476, 50, 462, 422, { title: '7B.25  T^{†} on an ONB of eigenvectors', color: K.s });
        Q.draw(ctx);
        const B = (x, y) => [Q.X(x), Q.Y(y)];
        fade(ctx, 0.3 + 0.7 * p.nr, () => {
          line(ctx, Q, ...f1, K.w, { width: 3 + 1.5 * p.nr });
          line(ctx, Q, ...f2, K.bad, { width: 2.4 + 1.5 * p.nr, dash: [7, 5] });
        });
        fade(ctx, p.nr, () => {
          tx(ctx, 'range T', B(1.2, 1.3)[0], B(1.2, 1.3)[1] - 14, { size: 14, color: K.w, align: 'center' });
          tx(ctx, 'null T', B(-1.0, 1.75)[0] - 8, B(-1.0, 1.75)[1], { size: 14, color: K.bad, align: 'right' });
        });
        vec(ctx, ...B(0, 0), ...B(2 * f1[0], 2 * f1[1]), K.T, { width: 2, head: 9 });
        vec(ctx, ...B(0, 0), ...B(...f1), K.v, { width: 3.4 });
        vec(ctx, ...B(0, 0), ...B(...f2), K.v, { width: 3.4 });
        ra(ctx, ...B(0, 0), ...B(...f1), ...B(...f2), K.hi, 9);
        tx(ctx, 'e_{1}', B(...f1)[0] + 2, B(...f1)[1] + 15, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', B(...f2)[0] - 8, B(...f2)[1] + 12, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'Te_{1} = 2e_{1}', B(2 * f1[0], 2 * f1[1])[0] - 4, B(2 * f1[0], 2 * f1[1])[1] + 20, { size: 13.5, color: K.T, align: 'left' });
        tx(ctx, 'Te_{2} = 0', B(...f2)[0] - 24, B(...f2)[1] - 16, { size: 13.5, color: K.bad, align: 'right' });
        fade(ctx, p.pd, () => {
          vec(ctx, ...B(0, 0), ...B(0.5 * f1[0], 0.5 * f1[1]), K.hi, { width: 4, head: 8 });
          tx(ctx, 'T^{†}e_{1} = e_{1}/2', B(0.5 * f1[0], 0.5 * f1[1])[0] + 18, B(0.5 * f1[0], 0.5 * f1[1])[1] + 34, { size: 14, color: K.hi, align: 'left' });
          circ(ctx, ...B(0, 0), 7, K.hi, { width: 2.2 });
          tx(ctx, 'T^{†}e_{2} = 0', B(0, 0)[0] - 20, B(0, 0)[1] + 52, { size: 14, color: K.hi });
        });
        // right column: the plane shown is span(e_1, e_2) of an n = 4 example
        const cx = 832;
        tx(ctx, 'n = 4, λ = (2, 0, -4, 0)', cx, 92, { size: 13.5, color: K.e });
        tx(ctx, 'plane shown: e_{1}, e_{2}', cx, 114, { size: 13, color: C.GREY_B });
        fade(ctx, 0.25 + 0.75 * p.nr, () => {
          tx(ctx, 'I_{+} = {1, 3}', cx, 150, { size: 14, color: K.w });
          tx(ctx, 'I_{0} = {2, 4}', cx, 174, { size: 14, color: K.bad });
          tx(ctx, 'null T = span(e_{2}, e_{4})', cx, 206, { size: 13.5, color: K.bad });
          tx(ctx, 'range T = (null T)^{⊥}', cx, 232, { size: 13.5, color: K.w });
          tx(ctx, '= span(e_{1}, e_{3})', cx, 254, { size: 13.5, color: K.w });
        });
        fade(ctx, p.pd, () => {
          tx(ctx, 'P_{range T}e_{1} = e_{1},', cx, 288, { size: 13.5, color: K.hi });
          tx(ctx, 'T(e_{1}/2) = e_{1}', cx, 310, { size: 13.5, color: K.hi });
        });
        const sx = 584, cw = 66;
        tx(ctx, 'λ_{k}', sx - 10, 365, { size: 14.5, color: K.e, align: 'right' });
        slots(ctx, sx, 349, ['2', '0', '-4', '0'], { cw, ch: 32, gap: 8, size: 15, color: i => (i % 2 ? K.bad : K.e), textColor: i => (i % 2 ? K.bad : C.WHITE) });
        fade(ctx, p.pd, () => {
          tx(ctx, 'T^{†}e_{k}', sx - 10, 415, { size: 14.5, color: K.hi, align: 'right' });
          slots(ctx, sx, 399, ['e_{1}/2', '0', '-e_{3}/4', '0'], { cw, ch: 32, gap: 8, size: 14.5, color: i => (i % 2 ? K.bad : K.hi), textColor: i => (i % 2 ? K.bad : K.hi) });
          tx(ctx, 'λ_{k} ≠ 0: (1/λ_{k})e_{k};   λ_{k} = 0: 0', 707, 454, { size: 14, color: K.hi, bold: true });
        });
      });
    }, { a: 1, b: 0, g: 0, st: 0, nr: 0, pd: 0 });
    const n = F.note(s, 'Every diagonal matrix equals its transpose (for a) and commutes with its conjugate transpose (for b).');
    s.step('7B.24 (⇒) Both (a) & (b): if T is diagonalizable on U, there exists a basis B of U in which M(T, B) is diagonal.', t => {
      F.say(t, n, 'Every diagonal matrix equals its transpose (for a) and commutes with its conjugate transpose (for b).');
    });
    s.step('7B.24 (⇐) Suppose U has a basis B = (u<sub>1</sub>, …, u<sub>n</sub>) in which A = M(T, B) satisfies A = A<sup>t</sup> (F = R) or A A<sup>∗</sup> = A<sup>∗</sup> A (F = C).', t => {
      t.to(L, { g: 1 }, { dur: 1.2 });
      F.say(t, n, 'Define an inner product on U by ⟨sum a_{k} u_{k}, sum b_{k} u_{k}⟩_{B} = Σ_{k=1}^{n} a_{k} conj(b_{k}); then B is an ONB.');
    });
    s.step('7B.24 By Theorem 7.9 in ONB B, A = A<sup>t</sup> means T is self-adjoint (F=R), and A A<sup>∗</sup> = A<sup>∗</sup> A means T is normal (F=C), for the inner product ⟨.,.⟩<sub>B</sub>.', t => {
      t.to(L, { st: 1 }, { dur: 1.2 });
      F.say(t, n, 'By the Real (7.29) or Complex (7.31) Spectral Theorem on (U, ⟨.,.⟩_{B}), U has a basis of eigenvectors of T.');
    });
    s.step('7B.25 Let I_+ = {j : λ<sub>j</sub> ≠ 0} and I<sub>0</sub> = {j : λ<sub>j</sub> = 0}; expanding v = sum c<sub>j</sub> e<sub>j</sub> gives Tv = Σ<sub>j in I_+</sub> c<sub>j</sub> λ<sub>j</sub> e<sub>j</sub>.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { nr: 1 }, { dur: 1 });
      F.say(t, n, 'Hence null T = span(e_{j} : j ∈ I_{0}), and (null T)^{⊥} = range T = span(e_{j} : j ∈ I_+).');
    });
    s.step('7B.25 Apply Definition 6.68 (T<sup>†</sup> w = (T|<sub>(null T)<sup>⊥</sup></sub>)<sup>−1</sup> P<sub>range T</sub> w) to w = e<sub>k</sub>.', t => {
      t.to(L, { pd: 1 }, { dur: 1.2 });
      F.say(t, n, 'If λ_{k} ≠ 0 (k ∈ I_+): P_{range T} e_{k} = e_{k} and T((1/λ_{k})e_{k}) = e_{k}, so T^{†} e_{k} = (1/λ_{k})e_{k}.');
    });
    s.done();
  })();
})();
