/* Axler, Linear Algebra Done Right 4e, ch07x2 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, lerp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, polynomial orange, adjoint/functional maroon,
  // null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, poly: C.ORANGE, adj: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // Image of the unit circle under the 2 x 2 matrix M = [[a, b], [c, d]], drawn in plane P.
  function ell(ctx, P, M, color, o = {}) {
    ctx.save(); ctx.beginPath();
    for (let i = 0; i <= 96; i++) {
      const t = i / 96 * 2 * Math.PI, x = Math.cos(t), y = Math.sin(t);
      const X = P.X(M[0][0] * x + M[0][1] * y), Y = P.Y(M[1][0] * x + M[1][1] * y);
      i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
    }
    ctx.closePath();
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.1; ctx.fillStyle = color; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.setLineDash(o.dash || []); ctx.stroke();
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
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // Oblique projection of R^3: x_1 toward the viewer (down-left), x_2 to the right, x_3 up.
  function proj3(ox, oy, k) {
    return (x, y, z) => [ox + k * (-0.55 * x + 0.95 * y), oy + k * (0.42 * x + 0.18 * y - z)];
  }
  // A horizontal run of text pieces and matrices centred on height y. Returns the end x.
  // parts: strings, { t, c, size } or { m: cells, c: (r, c) => colour, cw, ch }.
  function row(ctx, x, y, parts, o = {}) {
    const size = o.size ?? 14.5, gap = o.gap ?? 7;
    for (const q of parts) {
      if (typeof q === 'string' || q.t !== undefined) {
        const t = typeof q === 'string' ? q : q.t;
        x += tx(ctx, t, x, y, { size: q.size ?? size, color: q.c || C.GREY_A, align: 'left', bold: q.bold }) + gap;
      } else {
        const cw = q.cw ?? 28, ch = q.ch ?? 22, H = ch * q.m.length;
        const r = matrix(ctx, x, y - H / 2, q.m, { cw, ch, size: q.size ?? 14, color: typeof q.c === 'function' ? q.c : () => q.c || C.WHITE, bg: q.bg });
        x += r.W + gap;
      }
    }
    return x;
  }
  // A one-line legend: short coloured stroke then text.
  function legend(ctx, x, y, color, str, o = {}) {
    seg(ctx, x, y, x + 20, y, color, { width: 2.6, dash: o.dash });
    tx(ctx, str, x + 27, y, { size: o.size ?? 13.5, color: o.tc || color, align: 'left' });
  }

  // ---------------------------------------------------------------- Scene 1: 7A.12-7A.13
  (function () {
    if (!document.getElementById('s-7a12-7a13-skew-split-and-adjoint-superoperator')) return;
    const s = new Scene('#s-7a12-7a13-skew-split-and-adjoint-superoperator');
    F.title(s, 'Exercises 7A.12-7A.13: the split T = A + B, and A(T) = T^{*} as a reflection of L(V)');
    // Example over R: T = [[1, 0], [2, 1]], A = [[1, 1], [1, 1]], B = [[0, -1], [1, 0]], v = (0.6, 0.8).
    const PA = plane({ x: 34, y: 84, w: 262, h: 170, xr: [-1.1, 2.5], yr: [-0.25, 2.25] });
    const Kb = C.ORANGE;
    const L = F.layer(s, (ctx, p) => {
      // ---- 7A.12, the vectors
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 528, 212, { color: K.T });
        tx(ctx, '7A.12  one vector v:  Tv = Av + Bv,  T^{*}v = Av - Bv', 288, 68, { size: 14.5, font: 'sans', color: K.T, bold: true });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        // Bv from the origin is perpendicular to v (B skew, F = R)
        vec(ctx, ...A(0, 0), ...A(-0.8, 0.6), Kb, { width: 1.8, dash: [5, 4], head: 8 });
        ra(ctx, ...A(0, 0), ...A(0.6, 0.8), ...A(-0.8, 0.6), K.hi, 9);
        seg(ctx, ...A(1.4, 1.4), ...A(0.6, 2.0), Kb, { width: 1 });
        vec(ctx, ...A(1.4, 1.4), ...A(0.6, 2.0), Kb, { width: 2.6 });
        vec(ctx, ...A(1.4, 1.4), ...A(2.2, 0.8), Kb, { width: 2.2, dash: [6, 4] });
        vec(ctx, ...A(0, 0), ...A(1.4, 1.4), K.T, { width: 2.8 });
        vec(ctx, ...A(0, 0), ...A(0.6, 2.0), K.w, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(2.2, 0.8), K.adj, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(0.6, 0.8), K.v, { width: 3.2 });
        dot(ctx, ...A(0, 0), C.GREY_A, 3);
        tx(ctx, 'v', A(0.6, 0.8)[0] + 9, A(0.6, 0.8)[1] + 8, { size: 15, color: K.v });
        tx(ctx, 'Bv', A(-0.8, 0.6)[0] - 4, A(-0.8, 0.6)[1] - 10, { size: 14, color: Kb });
        tx(ctx, 'Av', A(1.4, 1.4)[0] + 16, A(1.4, 1.4)[1] - 2, { size: 14.5, color: K.T });
        tx(ctx, 'Tv', A(0.6, 2.0)[0] - 16, A(0.6, 2.0)[1] + 2, { size: 14.5, color: K.w });
        tx(ctx, 'T^{*}v', A(2.2, 0.8)[0] + 4, A(2.2, 0.8)[1] + 16, { size: 14.5, color: K.adj });
        const x0 = 318;
        tx(ctx, 'v = (0.6, 0.8)', x0, 100, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'Av = (1.4, 1.4)', x0, 124, { size: 14, color: K.T, align: 'left' });
        tx(ctx, 'Bv = (-0.8, 0.6),  ⟨Bv, v⟩ = 0', x0, 148, { size: 14, color: Kb, align: 'left' });
        tx(ctx, 'Tv = (0.6, 2)', x0, 172, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'T^{*}v = (2.2, 0.8)', x0, 196, { size: 14, color: K.adj, align: 'left' });
        fade(ctx, p.cm, () => {
          tx(ctx, '‖Tv‖ = 2.09 ≠ 2.34 = ‖T^{*}v‖', x0, 232, { size: 14, color: K.bad, align: 'left' });
        });
        fade(ctx, 1 - p.cm, () => {
          tx(ctx, 'B^{*} = -B over R and C', x0, 232, { size: 14, color: C.GREY_B, align: 'left' });
        });
      });
      // ---- 7A.12, the matrices
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 564, 50, 372, 212, { color: K.T });
        const mc = col => () => col;
        fade(ctx, 1 - p.cm, () => {
          tx(ctx, '7A.12  T = A + B  and  T^{*} = A - B', 750, 68, { size: 14.5, font: 'sans', color: K.T, bold: true });
          row(ctx, 580, 112, [{ t: 'T', c: C.WHITE }, '=', { m: [['1', '0'], ['2', '1']] }, '=',
            { m: [['1', '1'], ['1', '1']], c: mc(K.T) }, '+', { m: [['0', '-1'], ['1', '0']], c: mc(Kb) }]);
          row(ctx, 580, 176, [{ t: 'T^{*}', c: K.adj }, '=', { m: [['1', '2'], ['0', '1']], c: mc(K.adj) }, '=',
            { m: [['1', '1'], ['1', '1']], c: mc(K.T) }, '-', { m: [['0', '-1'], ['1', '0']], c: mc(Kb) }]);
          tx(ctx, 'A^{*} = A', 735, 146, { size: 13.5, color: K.T });
          tx(ctx, 'B^{*} = -B', 852, 146, { size: 13.5, color: Kb });
          tx(ctx, 'add and subtract:  A = (T + T^{*})/2,  B = (T - T^{*})/2', 750, 232, { size: 13.5, color: K.hi });
        });
        fade(ctx, p.cm, () => {
          tx(ctx, '7A.12  AB - BA = (T^{*}T - TT^{*})/2', 750, 68, { size: 14.5, font: 'sans', color: K.s, bold: true });
          row(ctx, 576, 110, [{ t: 'AB', c: K.s }, '=', { m: [['1', '-1'], ['1', '-1']] }, { t: '  BA', c: K.s }, '=', { m: [['-1', '-1'], ['1', '1']] }]);
          row(ctx, 576, 168, [{ t: 'T^{*}T', c: K.adj }, '=', { m: [['5', '2'], ['2', '1']] }, { t: ' TT^{*}', c: K.adj }, '=', { m: [['1', '2'], ['2', '5']] }]);
          row(ctx, 576, 226, [{ t: 'AB - BA', c: K.s }, '=', { m: [['2', '0'], ['0', '-2']], c: mc(K.bad) }, { t: '≠ 0:  T not normal', c: K.bad, size: 13.5 }]);
        });
      });
      // ---- 7A.13: L(V) = symmetric part (+) skew part, A reflects across the symmetric axis
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 24, 272, 912, 200, { color: K.U });
        tx(ctx, '7A.13  F = R:  A(T) = T^{*} fixes the self-adjoint part and negates the skew part', 480, 290, { size: 14.5, font: 'sans', color: K.U, bold: true });
        const ox = 214, oy = 386, u = 52;
        const Q = (a, b) => [ox + a * u, oy - b * u];
        seg(ctx, 40, oy, 456, oy, K.U, { width: 2.6 });
        seg(ctx, ox, 306, ox, 464, Kb, { width: 2.6 });
        tx(ctx, 'self-adjoint: A(S) = S', ox - 12, oy + 15, { size: 13.5, color: K.U, align: 'right' });
        tx(ctx, 'skew: A(K) = -K', ox + 8, 314, { size: 13.5, color: Kb, align: 'left' });
        // T and its reflection T^*
        const tA = Q(3.1, 1), tS = Q(3.1, -1);
        seg(ctx, ...tA, ...tS, C.GREY_C, { width: 1.3, dash: [4, 4] });
        seg(ctx, ox, tA[1], tA[0], tA[1], Kb, { width: 1.2, dash: [3, 4] });
        dot(ctx, ...Q(3.1, 0), K.T, 4.5);
        tx(ctx, 'A', Q(3.1, 0)[0] + 12, Q(3.1, 0)[1] + 14, { size: 14, color: K.T });
        dot(ctx, ...tA, C.WHITE, 5.5);
        dot(ctx, ...tS, K.adj, 5.5);
        tx(ctx, 'T = A + B', tA[0] + 10, tA[1] - 2, { size: 14, color: C.WHITE, align: 'left' });
        tx(ctx, 'T^{*} = A - B', tS[0] + 10, tS[1] + 2, { size: 14, color: K.adj, align: 'left' });
        bow(ctx, tA[0] - 6, tA[1] + 6, tS[0] - 6, tS[1] - 6, K.hi, { bend: 24, u: Math.max(0.35, p.s3) });
        fade(ctx, p.s3, () => bow(ctx, tS[0] + 70, tS[1] - 4, tA[0] + 70, tA[1] + 4, K.hi, { bend: 22 }));
        // I on the self-adjoint axis
        const qI = Q(-2.5, 0);
        dot(ctx, ...qI, K.s, 6);
        tx(ctx, 'I', qI[0], qI[1] - 24, { size: 15, color: K.s });
        fade(ctx, p.s4, () => {
          ctx.save(); ctx.beginPath(); ctx.arc(qI[0], qI[1], 13, 0, 2 * Math.PI); ctx.strokeStyle = K.hi; ctx.lineWidth = 2; ctx.stroke(); ctx.restore();
          tx(ctx, 'A(I) = I', qI[0], qI[1] - 44, { size: 14, color: K.hi });
        });
        // B on the skew axis and A(B) = -B
        const qB = Q(0, 1.45), qmB = Q(0, -1.45);
        fade(ctx, 0.35 + 0.65 * p.s5, () => {
          dot(ctx, ...qB, Kb, 5.5);
          dot(ctx, ...qmB, K.adj, 5.5);
          tx(ctx, 'B', qB[0] - 12, qB[1], { size: 14.5, color: Kb, align: 'right' });
          tx(ctx, 'A(B) = -B', qmB[0] - 12, qmB[1], { size: 14, color: K.adj, align: 'right' });
          bow(ctx, qB[0] - 8, qB[1] + 6, qmB[0] - 8, qmB[1] - 6, K.hi, { bend: 30, u: Math.max(0.3, p.s5) });
        });
        // the text column
        const x0 = 486;
        fade(ctx, 0.35 + 0.65 * p.s3, () => {
          tx(ctx, 'A^{2}(T) = (T^{*})^{*} = T,  so  A^{2} = I', x0, 318, { size: 14.5, align: 'left' });
          tx(ctx, 'minpoly(A) divides z^{2} - 1 = (z - 1)(z + 1)', x0, 341, { size: 14, color: K.poly, align: 'left' });
        });
        fade(ctx, 0.35 + 0.65 * p.s4, () => {
          tx(ctx, 'I ≠ 0 and A(I) = I:  eigenvalue 1', x0, 370, { size: 14, color: K.e, align: 'left' });
          tx(ctx, 'dim V = 1:  L(V) = {cI}, no skew part,  minpoly z - 1', x0, 393, { size: 13.5, color: C.GREY_B, align: 'left' });
        });
        fade(ctx, 0.35 + 0.65 * p.s5, () => {
          const e = row(ctx, x0, 432, [{ t: 'dim V ≥ 2:  M(B) =', c: Kb, size: 14 }, { m: [['0', '-1'], ['1', '0']], c: () => Kb, ch: 20, cw: 26 }]);
          tx(ctx, 'A(B) = -B:  eigenvalue -1', e + 4, 422, { size: 14, color: K.e, align: 'left' });
          tx(ctx, 'minpoly(A) = z^{2} - 1', e + 4, 444, { size: 14, color: K.poly, align: 'left' });
        });
      });
    }, { eA: 1, eB: 0, cm: 0, s3: 0, s4: 0, s5: 0 });
    const n = F.note(s, 'Forces unique formulas A = (T + T^{∗})/2 (self-adjoint) and B = (T − T^{∗})/2 (with B^{∗} = −B).');
    s.step('7A.12 Works over both R and C (no i needed): given T = A + B with A<sup>∗</sup> = A and B<sup>∗</sup> = −B, taking adjoints gives T<sup>∗</sup> = A − B.', t => {
      F.say(t, n, 'Forces unique formulas A = (T + T^{∗})/2 (self-adjoint) and B = (T − T^{∗})/2 (with B^{∗} = −B).');
    });
    s.step('7A.12 Compute AB − BA = ((T+T<sup>∗</sup>)(T-T<sup>∗</sup>) − (T-T<sup>∗</sup>)(T+T<sup>∗</sup>))/4 = (T<sup>∗</sup> T − T T<sup>∗</sup>) / 2:', t => {
      t.to(L, { cm: 1 }, { dur: 1 });
      F.say(t, n, 'Hence AB = BA ⇔ T^{∗} T = T T^{∗} ⇔ T is normal.');
    });
    s.step('7A.13 For F = R, A ∈ L(L(V)) defined by A(T) = T<sup>∗</sup> satisfies A<sup>2</sup>(T) = (T<sup>∗</sup>)<sup>∗</sup> = T ⇒ A<sup>2</sup> = I.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { s3: 1 }, { dur: 1.1 });
      F.say(t, n, 'By Theorem 5.29, minpoly(A) divides z^{2} − 1 = (z − 1)(z + 1), so every eigenvalue of A is 1 or −1.');
    });
    s.step('7A.13 Since dim V ≥ 1 (Chapter 7 standing assumption), I ≠ 0 satisfies A(I) = I<sup>∗</sup> = I, so 1 is an eigenvalue of A.', t => {
      t.to(L, { s4: 1 }, { dur: 1 });
      F.say(t, n, 'If dim V = 1, every operator is cI with (cI)^{∗} = cI, so A = I_{L(V)}: sole eigenvalue 1 and minpoly z − 1.');
    });
    s.step('7A.13 If dim V ≥ 2, pick ONB e<sub>1</sub>, …, e<sub>n</sub> and define nonzero skew B(e<sub>1</sub>)=e<sub>2</sub>, B(e<sub>2</sub>)=−e<sub>1</sub>, B(e<sub>k</sub>)=0 for k ≥ 3.', t => {
      t.to(L, { s5: 1 }, { dur: 1.1 });
      F.say(t, n, 'M(B)^{t} = −M(B) ⇒ A(B) = B^{∗} = −B (B ≠ 0), so the eigenvalues are 1 and −1, and minpoly(A) = z^{2} − 1.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7A.14-7A.15
  (function () {
    if (!document.getElementById('s-7a14-7a15-nononb-pitfall-and-inverses')) return;
    const s = new Scene('#s-7a14-7a15-nononb-pitfall-and-inverses');
    F.title(s, 'Exercises 7A.14-7A.15: a symmetric matrix in a skewed basis, and inverses of self-adjoint and normal T');
    // graphs of p = 1, q = x on [0, 1]
    const PG = plane({ x: 40, y: 80, w: 200, h: 156, xr: [-0.12, 1.22], yr: [-0.15, 1.3], equal: false, grid: false, ticks: { x: [1], y: [1] } });
    // span(1, x) drawn in the orthonormal basis 1, sqrt(3)(2x - 1): 1 = (1, 0), x = (1/2, 1/(2 sqrt 3))
    const PS = plane({ x: 36, y: 262, w: 200, h: 140, xr: [-0.2, 1.65], yr: [-0.2, 0.7], grid: false });
    const xs = [0.5, 1 / (2 * Math.sqrt(3))];
    // right: unit circle and its images
    const PR = plane({ x: 494, y: 276, w: 196, h: 192, xr: [-2.15, 2.15], yr: [-2.15, 2.15], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7A.14
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 446, 422, { color: K.bad });
        tx(ctx, '7A.14  ⟨p, q⟩ = ∫_{0}^{1} pq,  T(ax^{2} + bx + c) = bx', 247, 68, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        PG.draw(ctx);
        const G = (x, y) => [PG.X(x), PG.Y(y)];
        poly(ctx, [G(0, 0), G(1, 0), G(1, 1)], K.s, { fa: 0.25 * (0.4 + 0.6 * p.a), width: 0.1 });
        seg(ctx, ...G(0, 1), ...G(1, 1), K.v, { width: 2.8 });
        seg(ctx, ...G(0, 0), ...G(1, 1), K.w, { width: 2.8 });
        seg(ctx, ...G(0, 0), ...G(1, 0), K.w, { width: 4 });
        seg(ctx, ...G(1, 0), ...G(1, 1), C.GREY_C, { width: 1, dash: [3, 3] });
        tx(ctx, 'p = 1', G(0.5, 1)[0], G(0.5, 1)[1] - 12, { size: 14, color: K.v });
        tx(ctx, 'q = Tq = x', G(0.5, 0.5)[0] + 12, G(0.5, 0.5)[1] + 10, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'Tp = 0', G(0.5, 0)[0], G(0.5, 0)[1] + 15, { size: 14, color: K.w });
        tx(ctx, 'area 1/2', G(0.8, 0.14)[0], G(0.8, 0.14)[1], { size: 13.5, color: K.s });
        tx(ctx, 'x', PG.x + PG.w + 2, PG.Y(0) - 12, { size: 14, color: C.GREY_B, align: 'right' });
        const x0 = 262;
        tx(ctx, 'Tp = T(1) = 0', x0, 104, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'Tq = T(x) = x', x0, 128, { size: 14, color: K.w, align: 'left' });
        tx(ctx, '⟨Tp, q⟩ = ∫_{0}^{1} 0 · x = 0', x0, 160, { size: 14, align: 'left' });
        tx(ctx, '⟨p, Tq⟩ = ∫_{0}^{1} x dx = 1/2', x0, 186, { size: 14, color: K.s, align: 'left' });
        tx(ctx, '0 ≠ 1/2,  so T ≠ T^{*}', x0, 218, { size: 14.5, color: K.bad, align: 'left', bold: true });
        // span(1, x): T projects along 1 onto span(x), not orthogonally
        fade(ctx, 0.45 + 0.55 * p.b, () => {
          seg(ctx, 34, 250, 460, 250, C.GREY_D, { width: 1 });
          const S = (a, b) => [PS.X(a), PS.Y(b)];
          clipP(ctx, PS, () => seg(ctx, ...S(-0.4, -0.4 * xs[1] / xs[0]), ...S(2.2, 2.2 * xs[1] / xs[0]), K.w, { width: 1.6, dash: [6, 4] }));
          seg(ctx, ...S(-0.2, 0), ...S(1.65, 0), C.GREY_D, { width: 1 });
          const w = [1 + xs[0], xs[1]];
          vec(ctx, ...S(...w), ...S(...xs), K.T, { width: 2, dash: [5, 4], head: 8 });
          dot(ctx, ...S(...w), K.v, 4.5);
          tx(ctx, '1 + x', S(...w)[0] + 6, S(...w)[1] - 10, { size: 13.5, color: K.v });
          seg(ctx, ...S(...xs), ...S(xs[0], 0), K.s, { width: 1.4, dash: [3, 3] });
          ra(ctx, ...S(xs[0], 0), ...S(xs[0], 1), ...S(1, 0), K.s, 7);
          vec(ctx, ...S(0, 0), ...S(1, 0), K.v, { width: 3 });
          vec(ctx, ...S(0, 0), ...S(...xs), K.v, { width: 3 });
          ctx.save(); ctx.beginPath(); ctx.arc(S(0, 0)[0], S(0, 0)[1], 34, -Math.PI / 6, 0); ctx.strokeStyle = K.hi; ctx.lineWidth = 1.5; ctx.stroke(); ctx.restore();
          tx(ctx, '30°', S(0, 0)[0] + 46, S(0, 0)[1] - 9, { size: 13, color: K.hi });
          tx(ctx, '1', S(1, 0)[0] + 8, S(1, 0)[1] + 12, { size: 15, color: K.v });
          tx(ctx, 'x', S(...xs)[0] - 4, S(...xs)[1] - 12, { size: 15, color: K.v });
          tx(ctx, '⟨1, x⟩ = 1/2', S(xs[0], 0)[0], S(xs[0], 0)[1] + 16, { size: 13.5, color: K.s });
          tx(ctx, 'T: along 1 onto span(x)', 136, 432, { size: 13.5, color: K.T });
          tx(ctx, 'an oblique projection', 136, 452, { size: 13.5, color: K.T });
          const x1 = 252;
          tx(ctx, 'Gram matrix of 1, x, x^{2}:', x1, 272, { size: 13.5, color: K.s, align: 'left' });
          matrix(ctx, x1 + 6, 284, [['1', '1/2', '1/3'], ['1/2', '1/3', '1/4'], ['1/3', '1/4', '1/5']], { cw: 40, ch: 20, size: 13.5, color: (r, c) => (r === c ? C.WHITE : K.bad) });
          tx(ctx, '≠ I', x1 + 146, 314, { size: 14, color: K.bad, align: 'left' });
          tx(ctx, 'M(T) = diag(0, 1, 0),  but', x1, 366, { size: 13.5, color: K.T, align: 'left' });
          tx(ctx, 'M(T^{*}) =', x1, 410, { size: 13.5, color: K.adj, align: 'left' });
          matrix(ctx, x1 + 70, 380, [['-18', '-12', '-9'], ['96', '64', '48'], ['-90', '-60', '-45']], { cw: 34, ch: 20, size: 13, color: () => K.adj });
          tx(ctx, 'Theorem 7.9 needs an ONB', x1, 456, { size: 13.5, color: K.hi, align: 'left' });
        });
      });
      // ---- 7A.15
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 482, 50, 454, 422, { color: K.adj });
        tx(ctx, '7A.15  invertible T:  (T^{-1})^{*} = (T^{*})^{-1}  (7.5f)', 709, 68, { size: 14.5, font: 'sans', color: K.adj, bold: true });
        // the commuting square: adjoint across, inverse down
        const a = [560, 104], b = [690, 104], c = [560, 176], d = [690, 176];
        tx(ctx, 'T', ...a, { size: 16, color: K.T });
        tx(ctx, 'T^{*}', ...b, { size: 16, color: K.adj });
        tx(ctx, 'T^{-1}', ...c, { size: 16, color: K.T });
        tx(ctx, '(T^{-1})^{*} = (T^{*})^{-1}', d[0] + 52, d[1], { size: 16, color: K.adj });
        vec(ctx, a[0] + 16, a[1], b[0] - 20, b[1], C.GREY_B, { width: 2, head: 8 });
        vec(ctx, c[0] + 26, c[1], d[0] - 26, d[1], C.GREY_B, { width: 2, head: 8 });
        vec(ctx, a[0], a[1] + 14, c[0], c[1] - 14, C.GREY_B, { width: 2, head: 8 });
        vec(ctx, b[0], b[1] + 14, d[0], d[1] - 14, C.GREY_B, { width: 2, head: 8 });
        tx(ctx, 'adjoint', 625, 92, { size: 13, color: C.GREY_B });
        tx(ctx, 'inverse', a[0] - 10, 140, { size: 13, color: C.GREY_B, align: 'right' });
        const x0 = 506;
        fade(ctx, 1 - p.nm, () => {
          tx(ctx, 'T = T^{*}  ⇒  (T^{-1})^{*} = (T^{*})^{-1} = T^{-1}', x0, 216, { size: 14, color: K.s, align: 'left' });
          tx(ctx, 'and back again, since (T^{-1})^{-1} = T', x0, 240, { size: 13.5, color: C.GREY_B, align: 'left' });
        });
        fade(ctx, p.nm, () => {
          tx(ctx, 'invert TT^{*} = T^{*}T:  (T^{*})^{-1}T^{-1} = T^{-1}(T^{*})^{-1}', x0, 216, { size: 13.5, color: C.GREY_A, align: 'left' });
          tx(ctx, 'so (T^{-1})^{*}T^{-1} = T^{-1}(T^{-1})^{*}:  T^{-1} normal', x0, 240, { size: 14, color: K.s, align: 'left' });
        });
        seg(ctx, 492, 258, 926, 258, C.GREY_D, { width: 1 });
        PR.draw(ctx);
        ell(ctx, PR, [[1, 0], [0, 1]], C.GREY_C, { width: 1.4, dash: [4, 4] });
        const R = (x, y) => [PR.X(x), PR.Y(y)];
        // self-adjoint example T = [[1.5, 0.5], [0.5, 1.5]]: eigenvalues 2 on (1, 1), 1 on (1, -1)
        fade(ctx, 1 - p.nm, () => {
          clipP(ctx, PR, () => {
            seg(ctx, ...R(-2.2, -2.2), ...R(2.2, 2.2), K.U, { width: 1.3 });
            seg(ctx, ...R(-2.2, 2.2), ...R(2.2, -2.2), K.U, { width: 1.3 });
          });
          ell(ctx, PR, [[1.5, 0.5], [0.5, 1.5]], K.T, { fill: true, width: 2.4 });
          ell(ctx, PR, [[0.75, -0.25], [-0.25, 0.75]], K.w, { fill: true, width: 2.4 });
          ra(ctx, ...R(0, 0), ...R(1, 1), ...R(1, -1), K.hi, 8);
          tx(ctx, '2', R(1.414, 1.414)[0] + 8, R(1.414, 1.414)[1] - 6, { size: 14, color: K.e });
          tx(ctx, '1/2', R(0.354, 0.354)[0] - 14, R(0.354, 0.354)[1] - 12, { size: 13.5, color: K.e });
          tx(ctx, '1', R(0.707, -0.707)[0] + 10, R(0.707, -0.707)[1] + 8, { size: 14, color: K.e });
          const x1 = 708;
          row(ctx, x1, 300, [{ t: 'T =', c: K.T, size: 14 }, { m: [['1.5', '0.5'], ['0.5', '1.5']], cw: 36, ch: 20, c: () => K.T }]);
          row(ctx, x1, 352, [{ t: 'T^{-1} =', c: K.w, size: 14 }, { m: [['0.75', '-0.25'], ['-0.25', '0.75']], cw: 46, ch: 20, c: () => K.w }]);
          tx(ctx, 'both symmetric; same eigenvectors', x1, 392, { size: 13.5, color: K.U, align: 'left' });
          tx(ctx, '(1, 1) and (1, -1), at right angles', x1, 412, { size: 13.5, color: K.U, align: 'left' });
          tx(ctx, 'eigenvalues 2, 1  and  1/2, 1', x1, 438, { size: 13.5, color: K.e, align: 'left' });
          tx(ctx, 'images of the unit circle', x1, 458, { size: 13, color: C.GREY_B, align: 'left' });
        });
        // normal example T = [[1, -1], [1, 1]]
        fade(ctx, p.nm, () => {
          ell(ctx, PR, [[1, -1], [1, 1]], K.T, { fill: true, width: 2.2 });
          ell(ctx, PR, [[0.5, 0.5], [-0.5, 0.5]], K.w, { fill: true, width: 2.2 });
          vec(ctx, ...R(0, 0), ...R(1, 0), K.v, { width: 2.6 });
          vec(ctx, ...R(0, 0), ...R(1, 1), K.T, { width: 2.6 });
          vec(ctx, ...R(0, 0), ...R(1, -1), K.adj, { width: 2.6 });
          vec(ctx, ...R(0, 0), ...R(0.5, -0.5), K.w, { width: 2.4, head: 8 });
          vec(ctx, ...R(0, 0), ...R(0.5, 0.5), C.PINK, { width: 2.4, head: 8, dash: [4, 3] });
          tx(ctx, 'e_{1}', R(1, 0)[0] + 14, R(1, 0)[1] + 2, { size: 14, color: K.v });
          tx(ctx, 'Te_{1}', R(1, 1)[0] + 6, R(1, 1)[1] - 10, { size: 13.5, color: K.T });
          tx(ctx, 'T^{*}e_{1}', R(1, -1)[0] + 8, R(1, -1)[1] + 12, { size: 13.5, color: K.adj });
          const x1 = 708;
          row(ctx, x1, 296, [{ t: 'T =', c: K.T, size: 14 }, { m: [['1', '-1'], ['1', '1']], cw: 30, ch: 20, c: () => K.T }]);
          tx(ctx, 'TT^{*} = T^{*}T = 2I', x1, 336, { size: 14, color: K.T, align: 'left' });
          tx(ctx, '(T^{-1})^{*}T^{-1} = T^{-1}(T^{-1})^{*}', x1, 362, { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, '= I/2', x1 + 6, 382, { size: 13.5, color: K.w, align: 'left' });
          legend(ctx, x1, 412, K.w, 'T^{-1}e_{1} = (0.5, -0.5)');
          legend(ctx, x1, 434, C.PINK, '(T^{-1})^{*}e_{1} = (0.5, 0.5)', { dash: [4, 3] });
          tx(ctx, '‖Te_{1}‖ = ‖T^{*}e_{1}‖ = √2', x1, 458, { size: 13.5, color: K.s, align: 'left' });
        });
      });
    }, { eL: 1, eR: 0, a: 1, b: 0, nm: 0 });
    const n = F.note(s, 'Tp = 0 ⇒ ⟨Tp, q⟩ = ⟨0, x⟩ = 0, whereas Tq = x ⇒ ⟨p, Tq⟩ = ∫_{0}^{1} 1 · x dx = 1/2, so T ≠ T^{∗}.');
    s.step('7A.14(a) On P<sub>2</sub>(R) with ⟨p, q⟩ = ∫<sub>0</sub><sup>1</sup> p(x)q(x) dx and T(ax<sup>2</sup> + bx + c) = bx, test p(x) = 1 and q(x) = x.', t => {
      F.say(t, n, 'Tp = 0 ⇒ ⟨Tp, q⟩ = ⟨0, x⟩ = 0, whereas Tq = x ⇒ ⟨p, Tq⟩ = ∫_{0}^{1} 1 · x dx = 1/2, so T ≠ T^{∗}.');
    });
    s.step('7A.14(b) Why M(T, (1, x, x<sup>2</sup>)) = diag(0, 1, 0) equals its transpose even though T ≠ T<sup>∗</sup>:', t => {
      t.to(L, { b: 1, a: 0 }, { dur: 1 });
      F.say(t, n, 'Theorem 7.9 (M(T^{∗}) = (M(T))^{∗}) requires an orthonormal basis, and 1, x, x^{2} is not orthonormal (⟨1, x⟩ = 1/2).');
    });
    s.step('7A.15(a) For invertible T ∈ L(V), Theorem 7.5(f) gives (T<sup>−1</sup>)<sup>∗</sup> = (T<sup>∗</sup>)<sup>−1</sup>:', t => {
      t.to(L, { eL: 0, eR: 1 }, { dur: 1 });
      F.say(t, n, 'If T = T^{∗}, then (T^{−1})^{∗} = (T^{∗})^{−1} = T^{−1}; conversely apply the same argument to T^{−1}, whose inverse is T.');
    });
    s.step('7A.15(b) Suppose T is invertible and normal (TT<sup>∗</sup> = T<sup>∗</sup> T): invert both sides of TT<sup>∗</sup> = T<sup>∗</sup> T.', t => {
      t.to(L, { nm: 1 }, { dur: 1.1 });
      F.say(t, n, 'Using (AB)^{−1} = B^{−1} A^{−1} and (T^{∗})^{−1} = (T^{−1})^{∗}: (T^{−1})^{∗} T^{−1} = T^{−1} (T^{−1})^{∗}.');
    });
    s.step('7A.15(b) Thus T<sup>−1</sup> commutes with (T<sup>−1</sup>)<sup>∗</sup>, so T<sup>−1</sup> is normal', t => {
      t.to(L, { nm: 1 }, { dur: 0.3 });
      F.say(t, n, 'Applying the forward direction to T^{−1} gives the converse immediately.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7A.16-7A.18
  (function () {
    if (!document.getElementById('s-7a16-7a18-subspace-dimensions-and-failures')) return;
    const s = new Scene('#s-7a16-7a18-subspace-dimensions-and-failures');
    F.title(s, 'Exercises 7A.16-7A.18: which sets of self-adjoint or normal operators are subspaces');
    const PC = plane({ x: 40, y: 296, w: 200, h: 168, xr: [-1.6, 1.6], yr: [-1.45, 1.45], grid: false });
    const sm = [0, 1, 2].map(i => plane({ x: 498 + i * 146, y: 84, w: 134, h: 150, xr: [-1.3, 1.3], yr: [-2.2, 2.2], grid: false }));
    const PN = plane({ x: 500, y: 300, w: 200, h: 166, xr: [-2.3, 2.3], yr: [-2.3, 2.3], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7A.16
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 446, 208, { color: K.s });
        tx(ctx, '7A.16  F = R:  self-adjoint ⇔ M(T) symmetric (ONB)', 247, 68, { size: 14.5, font: 'sans', color: K.s, bold: true });
        const sym = (r, c) => (r === c ? K.s : K.T);
        fade(ctx, 0.45 + 0.55 * p.c1, () => {
          row(ctx, 34, 116, [{ t: 'S', c: C.WHITE }, { m: [['2', '1'], ['1', '0']], c: sym, cw: 24 }, '+',
            { t: 'T', c: C.WHITE }, { m: [['0', '3'], ['3', '1']], c: sym, cw: 24 }, '=', { m: [['2', '4'], ['4', '1']], c: sym, cw: 24 }], { gap: 5 });
          row(ctx, 34, 178, [{ t: '(-2)T =', c: C.WHITE }, { m: [['0', '-6'], ['-6', '-2']], c: sym, cw: 30 }, { t: 'a ∈ R', c: K.s, size: 13.5 }], { gap: 6 });
          tx(ctx, '0^{*} = 0,  (S + T)^{*} = S + T,  (aT)^{*} = aT', 34, 232, { size: 13.5, color: K.s, align: 'left' });
        });
        // the n = 4 count
        fade(ctx, 0.45 + 0.55 * p.c2, () => {
          const gx = 330, gy = 92, cs = 27;
          for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
            const col = r === c ? K.s : r < c ? K.T : C.GREY_D;
            ctx.save(); ctx.globalAlpha *= r > c ? 0.5 : 0.28; ctx.fillStyle = col; ctx.fillRect(gx + c * cs + 1, gy + r * cs + 1, cs - 2, cs - 2); ctx.restore();
            ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.strokeRect(gx + c * cs, gy + r * cs, cs, cs); ctx.restore();
            tx(ctx, r === c ? 'd' : r < c ? 'u' : '·', gx + c * cs + cs / 2, gy + r * cs + cs / 2, { size: 13.5, color: r > c ? C.GREY_C : col });
          }
          tx(ctx, 'n = 4', gx + 54, 214, { size: 13.5, color: C.GREY_B });
          tx(ctx, '4 + 6 = 10 = 4 · 5/2', gx + 54, 236, { size: 13.5, color: K.s });
        });
      });
      // ---- 7A.17
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 24, 266, 446, 206, { color: K.bad });
        tx(ctx, '7A.17  F = C:  multiplying by i leaves the set', 247, 284, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        PC.draw(ctx);
        const Z = (x, y) => [PC.X(x), PC.Y(y)];
        seg(ctx, PC.x, PC.Y(0), PC.x + PC.w, PC.Y(0), K.s, { width: 3.5 });
        tx(ctx, 'Re', PC.x + PC.w - 2, PC.Y(0) + 14, { size: 13, color: C.GREY_B, align: 'right' });
        tx(ctx, 'Im', PC.X(0) + 8, PC.y + 6, { size: 13, color: C.GREY_B, align: 'left' });
        dot(ctx, ...Z(1, 0), K.s, 6);
        tx(ctx, '1', Z(1, 0)[0] + 2, Z(1, 0)[1] + 16, { size: 14.5, color: K.s });
        fade(ctx, 0.3 + 0.7 * p.i, () => {
          bow(ctx, Z(1, 0)[0] - 3, Z(1, 0)[1] - 8, Z(0, 1)[0] + 9, Z(0, 1)[1] + 3, K.hi, { bend: -18, u: Math.max(0.3, p.i) });
          tx(ctx, '× i', Z(0.82, 0.82)[0] + 6, Z(0.82, 0.82)[1] - 6, { size: 14, color: K.hi });
          dot(ctx, ...Z(0, 1), K.bad, 6);
          tx(ctx, 'i', Z(0, 1)[0] - 12, Z(0, 1)[1], { size: 15, color: K.bad });
          dot(ctx, ...Z(0, -1), K.adj, 6);
          tx(ctx, '-i', Z(0, -1)[0] - 12, Z(0, -1)[1], { size: 15, color: K.adj, align: 'right' });
        });
        const x0 = 262;
        tx(ctx, 'eigenvalues of I^{*} = I:  1 ∈ R', x0, 318, { size: 13.5, color: K.s, align: 'left' });
        fade(ctx, 0.3 + 0.7 * p.i, () => {
          tx(ctx, '(iI)^{*} = conj(i) I^{*} = -iI', x0, 350, { size: 14, color: K.adj, align: 'left' });
          tx(ctx, '-iI ≠ iI,  since V ≠ {0}', x0, 374, { size: 14, color: K.bad, align: 'left' });
          tx(ctx, 'iI has eigenvalue i ∉ R', x0, 400, { size: 13.5, color: K.e, align: 'left' });
          tx(ctx, 'self-adjoint eigenvalues', x0, 426, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, 'lie on the green real axis', x0, 446, { size: 13.5, color: K.s, align: 'left' });
        });
      });
      // ---- 7A.18
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 482, 50, 454, 422, { color: K.T });
        tx(ctx, '7A.18  on span(e_{1}, e_{2});  0 on span(e_{3}, .., e_{n})', 709, 68, { size: 14.5, font: 'sans', color: K.T, bold: true });
        const Ms = [[[0, -1], [1, 0]], [[0, 1], [1, 0]], [[0, 0], [2, 0]]];
        const nm = ['S (normal)', 'T (normal)', 'N = S + T'], cells = [[['0', '-1'], ['1', '0']], [['0', '1'], ['1', '0']], [['0', '0'], ['2', '0']]];
        sm.forEach((P, i) => fade(ctx, i < 2 ? 1 : 0.35 + 0.65 * p.n, () => {
          P.draw(ctx);
          const A = (x, y) => [P.X(x), P.Y(y)];
          ell(ctx, P, [[1, 0], [0, 1]], C.GREY_C, { width: 1.2, dash: [4, 4] });
          const M = Ms[i];
          if (i < 2) ell(ctx, P, M, K.w, { width: 2.2 });
          else seg(ctx, ...A(0, -2), ...A(0, 2), K.w, { width: 3.2 });
          vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 2.2, head: 8 });
          vec(ctx, ...A(0, 0), ...A(M[0][0], M[1][0]), K.w, { width: 2.8, head: 9 });
          tx(ctx, 'e_{1}', A(1, 0)[0] + 2, A(1, 0)[1] + 14, { size: 13.5, color: K.v });
          tx(ctx, i === 2 ? 'Ne_{1} = 2e_{2}' : (i ? 'T' : 'S') + 'e_{1} = e_{2}', A(0, M[1][0])[0] + 6, A(0, M[1][0])[1] + (i === 2 ? 4 : -16), { size: 13.5, color: K.w, align: 'left' });
          if (i < 2) {
            vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 1.6, head: 7, dash: [3, 3] });
            vec(ctx, ...A(0, 0), ...A(M[0][1], M[1][1]), K.w, { width: 2, head: 8, dash: [5, 3] });
          } else dot(ctx, ...A(0, 0), K.bad, 4.5);
          tx(ctx, nm[i], P.x + P.w / 2, 240, { size: 14, color: i === 2 ? K.bad : K.T });
          matrix(ctx, P.x + P.w / 2 - 28, 254, cells[i], { cw: 28, ch: 20, size: 13.5, color: () => (i === 2 ? K.bad : K.T) });
        }));
        tx(ctx, 'rotation', sm[0].x + sm[0].w / 2, 92, { size: 13, color: C.GREY_B });
        tx(ctx, 'reflection', sm[1].x + sm[1].w / 2, 92, { size: 13, color: C.GREY_B });
        // N versus N^*
        fade(ctx, 0.3 + 0.7 * p.n, () => {
          seg(ctx, 492, 304, 926, 304, C.GREY_D, { width: 1 });
          PN.draw(ctx);
          const B = (x, y) => [PN.X(x), PN.Y(y)];
          ell(ctx, PN, [[1, 0], [0, 1]], C.GREY_C, { width: 1.2, dash: [4, 4] });
          seg(ctx, ...B(0, -2), ...B(0, 2), K.w, { width: 3 });
          seg(ctx, ...B(-2, 0), ...B(2, 0), K.adj, { width: 3 });
          vec(ctx, ...B(0, 0), ...B(1, 0), K.v, { width: 2.6 });
          vec(ctx, ...B(0, 0), ...B(0, 2), K.w, { width: 3 });
          dot(ctx, ...B(0, 0), K.bad, 6);
          tx(ctx, 'e_{1}', B(1, 0)[0] + 2, B(1, 0)[1] + 15, { size: 14, color: K.v });
          tx(ctx, 'Ne_{1}', B(0, 2)[0] + 8, B(0, 2)[1] + 6, { size: 14, color: K.w, align: 'left' });
          tx(ctx, 'N^{*}e_{1} = 0', B(0, 0)[0] - 8, B(0, 0)[1] + 18, { size: 13.5, color: K.bad, align: 'right' });
          const x0 = 714;
          legend(ctx, x0, 330, K.w, 'N(circle): segment on e_{2}-axis');
          legend(ctx, x0, 352, K.adj, 'N^{*}(circle): on e_{1}-axis');
          row(ctx, x0, 386, [{ t: 'N^{*} =', c: K.adj, size: 14 }, { m: [['0', '2'], ['0', '0']], cw: 28, ch: 20, c: () => K.adj }]);
          tx(ctx, '‖Ne_{1}‖ = 2 ≠ 0 = ‖N^{*}e_{1}‖', x0, 424, { size: 14, color: K.bad, align: 'left' });
          tx(ctx, 'N not normal (7.20): the sum', x0, 448, { size: 13.5, color: K.bad, align: 'left' });
          tx(ctx, 'of two normal operators', x0, 466, { size: 13.5, color: K.bad, align: 'left' });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, c1: 1, c2: 0, i: 0, n: 0 });
    const n = F.note(s, 'Thus {T ∈ L(V) : T = T^{∗}} is a subspace of L(V) when F = R.');
    s.step('7A.16(a) Over F = R: 0<sup>∗</sup> = 0; S<sup>∗</sup>=S, T<sup>∗</sup>=T ⇒ (S+T)<sup>∗</sup> = S+T; and for a ∈ R, (aT)<sup>∗</sup> = conj(a)T<sup>∗</sup> = aT.', t => {
      F.say(t, n, 'Thus {T ∈ L(V) : T = T^{∗}} is a subspace of L(V) when F = R.');
    });
    s.step('7A.16(b) Fix an ONB e<sub>1</sub>, …, e<sub>n</sub> of V (n = dim V): T ↦ M(T) is an isomorphism L(V) → R<sup>n,n</sup> taking self-adjoint operators to symmetric matrices.', t => {
      t.to(L, { c1: 0, c2: 1 }, { dur: 1 });
      F.say(t, n, 'A symmetric n × n matrix is freely determined by n diagonal entries + n(n − 1)/2 entries above the diagonal: n(n + 1)/2 in all.');
    });
    s.step('7A.17 Over F = C (with V ≠ {0}): I is self-adjoint (I<sup>∗</sup> = I), yet i · I has adjoint (iI)<sup>∗</sup> = −iI ≠ iI.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { i: 1 }, { dur: 1.1 });
      F.say(t, n, 'Fails closure under scalar multiplication by i ∈ C → not a subspace of L(V) over C.');
    });
    s.step('7A.18 Suppose dim V ≥ 2; fix an ONB e<sub>1</sub>, …, e<sub>n</sub> of V and define S, T to be 0 on span(e<sub>3</sub>, …, e<sub>n</sub>).', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 1 });
      F.say(t, n, 'S = [[0, −1], [1, 0]] (skew ⇒ SS^{∗} = S^{∗}S = I, normal) and T = [[0, 1], [1, 0]] (symmetric, normal) on span(e_{1}, e_{2}).');
    });
    s.step('7A.18 Their sum N = S + T acts on span(e<sub>1</sub>, e<sub>2</sub>) as [[0, 0], [2, 0]]:', t => {
      t.to(L, { n: 1 }, { dur: 1.2 });
      F.say(t, n, '‖N e_{1}‖ = ‖2 e_{2}‖ = 2, whereas ‖N^{∗} e_{1}‖ = 0 ≠ 2 → by 7.20, S + T is not normal.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7A.19-7A.20
  (function () {
    if (!document.getElementById('s-7a19-7a20-hyponormal-and-idempotent-projection')) return;
    const s = new Scene('#s-7a19-7a20-hyponormal-and-idempotent-projection');
    F.title(s, 'Exercises 7A.19-7A.20: hyponormal means normal, and a normal idempotent is an orthogonal projection');
    const R3 = proj3(110, 170, 62);
    const PP = plane({ x: 494, y: 82, w: 300, h: 250, xr: [-1.1, 3.0], yr: [-1.25, 2.4], grid: false });
    // 7A.19 example T = [[1, 2, 0], [0, 1, 1], [1, 0, 1]]: column (Te_k) and row (T^* e_k) squared norms
    const colN = [2, 5, 2], rowN = [5, 2, 2];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7A.19
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 446, 422, { color: K.v });
        tx(ctx, '7A.19  ‖T^{*}v‖ ≤ ‖Tv‖ for all v', 247, 68, { size: 14.5, font: 'sans', color: K.v, bold: true });
        const q = (x, y, z) => R3(x, y, z);
        seg(ctx, ...q(0, 0, 0), ...q(0, 1.55, 0), C.GREY_D, { width: 1 });
        seg(ctx, ...q(0, 0, 0), ...q(0, 0, 1.3), C.GREY_D, { width: 1 });
        vec(ctx, ...q(0, 0, 0), ...q(1.75, 0, 0), K.v, { width: 2, dash: [6, 4] });
        vec(ctx, ...q(0, 0, 0), ...q(1, 0, 0), K.v, { width: 3.4 });
        vec(ctx, ...q(0, 0, 0), ...q(0, 1, 0), K.v, { width: 2.6 });
        vec(ctx, ...q(0, 0, 0), ...q(0, 0, 1), K.v, { width: 2.6 });
        tx(ctx, 'v', q(1.75, 0, 0)[0] - 6, q(1.75, 0, 0)[1] + 12, { size: 15, color: K.v });
        tx(ctx, 'e_{1} = v/‖v‖', q(1, 0, 0)[0] + 14, q(1, 0, 0)[1] + 6, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', q(0, 1, 0)[0] + 4, q(0, 1, 0)[1] - 13, { size: 14, color: K.v });
        tx(ctx, 'e_{3}', q(0, 0, 1)[0] + 14, q(0, 0, 1)[1] + 2, { size: 14, color: K.v });
        tx(ctx, 'example M(T):', 312, 92, { size: 13.5, color: C.GREY_B });
        matrix(ctx, 270, 104, [['1', '2', '0'], ['0', '1', '1'], ['1', '0', '1']], { cw: 28, ch: 22, size: 14.5,
          color: () => C.WHITE, bg: (r, c) => (c === 0 ? K.w : r === 0 ? K.adj : null) });
        tx(ctx, 'column k:  Te_{k}', 370, 112, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, 'row k:  T^{*}e_{k}', 370, 136, { size: 13.5, color: K.adj, align: 'left' });
        tx(ctx, '(real ONB)', 370, 160, { size: 13, color: C.GREY_B, align: 'left' });
        // bars of squared norms
        const base = 352, ks = 15, gx = [74, 176, 278];
        seg(ctx, 40, base, 456, base, C.GREY_C, { width: 1.2 });
        gx.forEach((x, k) => {
          ctx.save(); ctx.globalAlpha *= 0.85;
          ctx.fillStyle = K.w; ctx.fillRect(x - 24, base - colN[k] * ks, 22, colN[k] * ks);
          ctx.fillStyle = K.adj; ctx.fillRect(x + 2, base - rowN[k] * ks, 22, rowN[k] * ks);
          ctx.restore();
          tx(ctx, String(colN[k]), x - 13, base - colN[k] * ks - 10, { size: 13.5, color: K.w });
          tx(ctx, String(rowN[k]), x + 13, base - rowN[k] * ks - 10, { size: 13.5, color: K.adj });
          tx(ctx, 'k = ' + (k + 1), x, base + 14, { size: 13.5, color: C.GREY_B });
        });
        tx(ctx, 'sums:', 402, 230, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'Σ‖Te_{k}‖^{2} = 9', 402, 256, { size: 14, color: K.w });
        tx(ctx, 'Σ‖T^{*}e_{k}‖^{2} = 9', 402, 282, { size: 14, color: K.adj });
        tx(ctx, '(Exercise 7A.5)', 402, 306, { size: 13, color: C.GREY_B });
        // differences d_k = ||Te_k||^2 - ||T^* e_k||^2
        fade(ctx, p.d, () => {
          const b2 = 426, k2 = 9;
          seg(ctx, 40, b2, 340, b2, C.GREY_C, { width: 1.2 });
          tx(ctx, 'd_{k}', 40, b2 - 24, { size: 14, color: K.s, align: 'left' });
          gx.forEach((x, k) => {
            const d = colN[k] - rowN[k];
            ctx.save(); ctx.globalAlpha *= 0.85; ctx.fillStyle = d < 0 ? K.bad : K.s;
            ctx.fillRect(x - 11, Math.min(b2, b2 - d * k2), 22, Math.abs(d) * k2 + (d === 0 ? 2 : 0)); ctx.restore();
            tx(ctx, String(d), x + 26, b2 - d * k2 / 2, { size: 13.5, color: d < 0 ? K.bad : K.s });
          });
          tx(ctx, 'd_{1} < 0: this T', 404, 396, { size: 13.5, color: K.bad });
          tx(ctx, 'is not hyponormal', 404, 414, { size: 13.5, color: K.bad });
          tx(ctx, 'all d_{k} ≥ 0, Σ d_{k} = 0', 404, 440, { size: 13.5, color: K.s });
          tx(ctx, '⇒ every d_{k} = 0', 404, 460, { size: 13.5, color: K.hi });
        });
      });
      // ---- 7A.20
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 482, 50, 454, 422, { color: K.U });
        tx(ctx, '7A.20  P^{2} = P:  range P = U,  null P', 709, 68, { size: 14.5, font: 'sans', color: K.U, bold: true });
        const A = (x, y) => [PP.X(x), PP.Y(y)];
        const th = Math.atan2(1, 0) + p.perp * (Math.atan2(2, -1) - Math.atan2(1, 0));
        const nd = [Math.cos(th), Math.sin(th)];
        // v = a (2, 1) + b nd
        const solve = (x, y) => { const det = 2 * nd[1] - nd[0]; const a = (x * nd[1] - y * nd[0]) / det; return [2 * a, a]; };
        clipP(ctx, PP, () => {
          seg(ctx, ...A(-2.2, -1.1), ...A(4, 2), K.U, { width: 2.6 });
          seg(ctx, ...A(-3 * nd[0], -3 * nd[1]), ...A(3 * nd[0], 3 * nd[1]), K.bad, { width: 2.4 });
        });
        tx(ctx, 'U', A(2.95, 1.475)[0] + 2, A(2.95, 1.475)[1] + 16, { size: 15, color: K.U });
        tx(ctx, 'null P', A(1.15 * nd[0], 1.15 * nd[1])[0] + 8, A(0, 2.25)[1] + 4, { size: 14, color: K.bad, align: 'left' });
        const v = [1, 2], Pv = solve(...v);
        vec(ctx, ...A(...v), ...A(...Pv), K.bad, { width: 2, dash: [5, 4], head: 8 });
        vec(ctx, ...A(0, 0), ...A(...v), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(...Pv), K.w, { width: 3 });
        dot(ctx, ...A(0, 0), C.GREY_A, 3);
        tx(ctx, 'v', A(...v)[0] - 10, A(...v)[1] - 4, { size: 15, color: K.v, align: 'right' });
        fade(ctx, 1 - p.w, () => tx(ctx, 'Pv', A(...Pv)[0] + 10, A(...Pv)[1] + 12, { size: 14.5, color: K.w, align: 'left' }));
        fade(ctx, p.w, () => tx(ctx, 'u_{1} = Pv', A(...Pv)[0] + 2, A(...Pv)[1] + 24, { size: 13.5, color: K.w, align: 'center' }));
        fade(ctx, p.perp, () => ra(ctx, ...A(...Pv), ...A(...v), ...A(0, 0), K.hi, 10));
        // w and the inner product check
        fade(ctx, p.w, () => {
          const w = [2.9, 0.2], Pw = [2.4, 1.2];
          vec(ctx, ...A(...w), ...A(...Pw), K.bad, { width: 1.8, dash: [5, 4], head: 8 });
          vec(ctx, ...A(0, 0), ...A(...w), K.v, { width: 2.6 });
          dot(ctx, ...A(...Pw), K.w, 5);
          tx(ctx, 'w', A(...w)[0] + 6, A(...w)[1] + 14, { size: 15, color: K.v });
          tx(ctx, 'u_{2} = P_{U}w', A(...Pw)[0] - 4, A(...Pw)[1] - 17, { size: 13.5, color: K.w, align: 'right' });
        });
        // matrix readouts at the right
        const x0 = 806;
        fade(ctx, 1 - p.perp, () => {
          tx(ctx, 'oblique P', x0 + 52, 104, { size: 13.5, color: K.T });
          matrix(ctx, x0 + 16, 116, [['1', '0'], ['1/2', '0']], { cw: 36, ch: 20, size: 13.5, color: () => K.T });
          tx(ctx, 'P^{2} = P,  but', x0 + 52, 174, { size: 13.5, align: 'center' });
          tx(ctx, 'PP^{*} ≠ P^{*}P', x0 + 52, 196, { size: 13.5, color: K.bad, align: 'center' });
        });
        fade(ctx, p.perp, () => {
          tx(ctx, 'P_{U},  U = span(2, 1)', x0 + 52, 104, { size: 13.5, color: K.U });
          matrix(ctx, x0 + 16, 116, [['4/5', '2/5'], ['2/5', '1/5']], { cw: 36, ch: 20, size: 13.5, color: () => K.U });
          tx(ctx, 'symmetric', x0 + 52, 174, { size: 13.5, color: K.s });
          tx(ctx, 'null P = U^{⊥}', x0 + 52, 196, { size: 13.5, color: K.s });
        });
        // text lines under the plane
        const y0 = 344, x1 = 498;
        fade(ctx, 0.3 + 0.7 * p.s3, () => {
          tx(ctx, '(a) ⇒ (b):  P = P^{*}  gives  PP^{*} = P^{2} = P^{*}P', x1, y0, { size: 13.5, align: 'left' });
          tx(ctx, '(b) ⇒ (c):  range P = (null P^{*})^{⊥} = (null P)^{⊥}', x1, y0 + 20, { size: 13.5, color: K.s, align: 'left' });
        });
        fade(ctx, 0.3 + 0.7 * p.s4, () => {
          tx(ctx, 'v = Pv + (v - Pv),  v - Pv ∈ null P = U^{⊥}:  P = P_{U}', x1, y0 + 46, { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, 'v = (1, 2),  Pv = (1.6, 0.8),  v - Pv = (-0.6, 1.2)', x1, y0 + 66, { size: 13.5, color: C.GREY_B, align: 'left' });
        });
        fade(ctx, 0.3 + 0.7 * p.w, () => {
          tx(ctx, '(c) ⇒ (a):  ⟨P_{U}v, w⟩ = ⟨u_{1}, u_{2}⟩ = ⟨v, P_{U}w⟩', x1, y0 + 92, { size: 13.5, color: K.U, align: 'left' });
          tx(ctx, 'w = (2.9, 0.2),  u_{2} = (2.4, 1.2):  ⟨P_{U}v, w⟩ = 4.64 + 0.16 = 4.8 = 2.4 + 2.4 = ⟨v, P_{U}w⟩', x1, y0 + 112, { size: 13, color: C.GREY_B, align: 'left' });
        });
      });
    }, { eL: 1, eR: 0, d: 0, perp: 0, s3: 0, s4: 0, w: 0 });
    const n = F.note(s, 'By Exercise 7A.5 (with f_{j} = e_{j}), Σ_{k=1}^{n} ‖Te_{k}‖^{2} = Σ_{k=1}^{n} ‖T^{∗} e_{k}‖^{2}.');
    s.step('7A.19 Let v ∈ V with v ≠ 0 (if v = 0, ‖Tv‖ = 0 = ‖T<sup>∗</sup> v‖ trivially); extend e<sub>1</sub> = v/‖v‖ to an ONB e<sub>1</sub>, …, e<sub>n</sub> of V.', t => {
      F.say(t, n, 'By Exercise 7A.5 (with f_{j} = e_{j}), Σ_{k=1}^{n} ‖Te_{k}‖^{2} = Σ_{k=1}^{n} ‖T^{∗} e_{k}‖^{2}.');
    });
    s.step('7A.19 By hypothesis ‖T<sup>∗</sup> e<sub>k</sub>‖ ≤ ‖Te<sub>k</sub>‖, every term ‖Te<sub>k</sub>‖<sup>2</sup> − ‖T<sup>∗</sup> e<sub>k</sub>‖<sup>2</sup> ≥ 0:', t => {
      t.to(L, { d: 1 }, { dur: 1.1 });
      F.say(t, n, 'A sum of nonnegative reals vanishes iff every term is 0 → ‖Te_{1}‖ = ‖T^{∗} e_{1}‖, so ‖Tv‖ = ‖T^{∗} v‖ and T is normal.');
    });
    s.step('7A.20 For P<sup>2</sup> = P: (a ⇒ b) every self-adjoint operator is normal (7.18)', t => {
      t.to(L, { eL: 0, eR: 1, s3: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { perp: 1 }, { dur: 1.4 });
      F.say(t, n, '(b ⇒ c) Assume P is normal; by 7.6(b) and 7.21(a), range P = (null P^{∗})^{⊥} = (null P)^{⊥}.');
    });
    s.step('7A.20 By Exercise 6C.9 (or directly v = Pv + (v − Pv) in range P ⊕ null P = U ⊕ U<sup>⊥</sup>), P = P<sub>U</sub> with U = range P.', t => {
      t.to(L, { s4: 1 }, { dur: 1 });
      F.say(t, n, '(c ⇒ a) Assume P = P_{U}; for all v, w ∈ V, split v = u_{1} + w_{1}, w = u_{2} + w_{2} with u_{1}, u_{2} ∈ U and w_{1}, w_{2} ∈ U^{⊥}.');
    });
    s.step('7A.20 ⟨P<sub>U</sub> v, w⟩ = ⟨u<sub>1</sub>, u<sub>2</sub> + w<sub>2</sub>⟩ = ⟨u<sub>1</sub>, u<sub>2</sub>⟩ = ⟨u<sub>1</sub> + w<sub>1</sub>, u<sub>2</sub>⟩ = ⟨v, P<sub>U</sub> w⟩ ⇒ P<sub>U</sub> is self-adjoint.', t => {
      t.to(L, { w: 1 }, { dur: 1.1 });
      F.say(t, n, 'Completes the cycle (a) ⇔ (b) ⇔ (c).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7A.21-7A.22
  (function () {
    if (!document.getElementById('s-7a21-7a22-nilpotent-obstruction-and-r3-normal')) return;
    const s = new Scene('#s-7a21-7a22-nilpotent-obstruction-and-r3-normal');
    F.title(s, 'Exercises 7A.21-7A.22: no inner product makes D normal on P_{8}(R); a normal rotation of R^{3}');
    const R3 = (x, y, z) => [646 + 92 * (-0.72 * x + 0.95 * y), 222 + 92 * (0.55 * x + 0.2 * y - z)];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7A.21
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 446, 422, { color: K.bad });
        tx(ctx, '7A.21  D on P_{8}(R), coefficients of 1, x, .., x^{8}', 247, 68, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        const x0 = 42, cw = 40, gap = 6, st = cw + gap;
        const cx = k => x0 + k * st + cw / 2;
        ['1', 'x', 'x^{2}', 'x^{3}', 'x^{4}', 'x^{5}', 'x^{6}', 'x^{7}', 'x^{8}'].forEach((m, k) => tx(ctx, m, cx(k), 92, { size: 13.5, color: C.GREY_B }));
        slots(ctx, x0, 104, ['a_{0}', 'a_{1}', 'a_{2}', 'a_{3}', 'a_{4}', 'a_{5}', 'a_{6}', 'a_{7}', 'a_{8}'], { cw, ch: 32, gap, size: 13.5, color: K.poly, textColor: K.poly });
        tx(ctx, 'p', x0 - 10, 120, { size: 14.5, color: K.poly, align: 'right' });
        for (let k = 1; k <= 8; k++) vec(ctx, cx(k), 138, cx(k - 1) + 4, 170, K.T, { width: 1.6, head: 7 });
        slots(ctx, x0, 174, ['a_{1}', '2a_{2}', '3a_{3}', '4a_{4}', '5a_{5}', '6a_{6}', '7a_{7}', '8a_{8}', '0'], { cw, ch: 32, gap, size: 13, color: K.w, textColor: (i) => (i === 8 ? C.GREY_C : K.w) });
        tx(ctx, 'Dp', x0 - 8, 190, { size: 14.5, color: K.w, align: 'right' });
        // null D and range D
        tx(ctx, 'null D = span(1)', 448, 226, { size: 13.5, color: K.bad, align: 'right' });
        slots(ctx, x0, 238, ['c', '0', '0', '0', '0', '0', '0', '0', '0'], { cw, ch: 28, gap, size: 13.5, color: i => (i ? C.GREY_D : K.bad), textColor: i => (i ? C.GREY_C : K.bad) });
        tx(ctx, 'range D = P_{7}(R)', 448, 283, { size: 13.5, color: K.w, align: 'right' });
        slots(ctx, x0, 294, ['*', '*', '*', '*', '*', '*', '*', '*', '0'], { cw, ch: 28, gap, size: 13.5, color: i => (i < 8 ? K.w : C.GREY_D), textColor: i => (i < 8 ? K.w : C.GREY_C) });
        tx(ctx, 'dims 1 + 8 = 9 = dim P_{8}(R): no inner product used', 247, 340, { size: 13.5, color: C.GREY_B });
        fade(ctx, 0.3 + 0.7 * p.ds, () => {
          tx(ctx, 'D normal  ⇒  P_{8}(R) = null D ⊕ range D  (7.21c)', 247, 368, { size: 14, color: K.s });
          tx(ctx, 'which needs null D ∩ range D = {0}  (1.46)', 247, 390, { size: 14, color: K.s });
        });
        fade(ctx, p.ov, () => {
          ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 3; ctx.strokeRect(x0 - 4, 234, cw + 8, 92); ctx.restore();
          ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2.2; ctx.strokeRect(x0 + st - 3, 101, cw + 6, 38); ctx.strokeRect(x0 - 3, 171, cw + 6, 38); ctx.restore();
          tx(ctx, 'D(1) = 0  and  D(x) = 1:  1 ∈ null D ∩ range D', 247, 424, { size: 14, color: K.hi });
          tx(ctx, 'the sum is not direct, so no inner product makes D normal', 247, 450, { size: 13.5, color: K.bad });
        });
      });
      // ---- 7A.22
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 482, 50, 454, 422, { color: K.s });
        tx(ctx, '7A.22  T(x, y, z) = (-y, x, z) on R^{3}', 709, 68, { size: 14.5, font: 'sans', color: K.s, bold: true });
        const q = (x, y, z) => R3(x, y, z);
        // unit circle in the x_1 x_2 plane
        ctx.save(); ctx.beginPath();
        for (let i = 0; i <= 80; i++) { const t = i / 80 * 2 * Math.PI, [X, Y] = q(Math.cos(t), Math.sin(t), 0); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
        ctx.globalAlpha *= 0.12; ctx.fillStyle = K.U; ctx.fill(); ctx.globalAlpha /= 0.12;
        ctx.strokeStyle = K.U; ctx.lineWidth = 1.4; ctx.setLineDash([4, 4]); ctx.stroke(); ctx.restore();
        seg(ctx, ...q(-1.3, 0, 0), ...q(1.5, 0, 0), C.GREY_C, { width: 1.2 });
        seg(ctx, ...q(0, -1.35, 0), ...q(0, 1.45, 0), C.GREY_C, { width: 1.2 });
        seg(ctx, ...q(0, 0, -0.3), ...q(0, 0, 1.55), C.GREY_C, { width: 1.2 });
        tx(ctx, 'x', q(1.5, 0, 0)[0] - 6, q(1.5, 0, 0)[1] + 8, { size: 14, color: C.GREY_B, align: 'right' });
        tx(ctx, 'y', q(0, 1.45, 0)[0] + 8, q(0, 1.45, 0)[1], { size: 14, color: C.GREY_B, align: 'left' });
        tx(ctx, 'z', q(0, 0, 1.55)[0] + 8, q(0, 0, 1.55)[1], { size: 14, color: C.GREY_B, align: 'left' });
        // the quarter turn e_1 -> e_2, drawn as an arc in the plane
        const ar = [];
        for (let i = 0; i <= 30; i++) { const t = i / 30 * Math.PI / 2 * Math.max(0.25, p.rot); ar.push(q(0.55 * Math.cos(t), 0.55 * Math.sin(t), 0)); }
        ctx.save(); ctx.beginPath(); ar.forEach(([X, Y], i) => (i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y)));
        ctx.strokeStyle = K.hi; ctx.lineWidth = 2; ctx.stroke(); ctx.restore();
        tx(ctx, '90°', q(0.5, 0.5, 0)[0] + 2, q(0.5, 0.5, 0)[1] + 16, { size: 13.5, color: K.hi });
        vec(ctx, ...q(0, 0, 0), ...q(0, 0, 1), K.e, { width: 3 });
        tx(ctx, 'Te_{3} = e_{3}', q(0, 0, 1)[0] - 10, q(0, 0, 1)[1] + 4, { size: 13.5, color: K.e, align: 'right' });
        vec(ctx, ...q(0, 0, 0), ...q(1, 0, 0), K.v, { width: 3.2 });
        tx(ctx, 'e_{1}', q(1, 0, 0)[0] - 14, q(1, 0, 0)[1] - 6, { size: 14.5, color: K.v, align: 'right' });
        vec(ctx, ...q(0, 0, 0), ...q(0, 1, 0), K.w, { width: 3 });
        tx(ctx, 'Te_{1} = e_{2}', q(0, 1, 0)[0] + 4, q(0, 1, 0)[1] - 14, { size: 14, color: K.w, align: 'left' });
        fade(ctx, 0.3 + 0.7 * p.adj, () => {
          vec(ctx, ...q(0, 0, 0), ...q(0, -1, 0), K.adj, { width: 3 });
          tx(ctx, 'T^{*}e_{1} = -e_{2}', q(0, -1, 0)[0] + 2, q(0, -1, 0)[1] - 16, { size: 14, color: K.adj });
        });
        dot(ctx, ...q(0, 0, 0), C.GREY_A, 3);
        // matrices
        const x0 = 774;
        row(ctx, x0, 112, [{ t: 'M(T) =', c: K.T, size: 14 }, { m: [['0', '-1', '0'], ['1', '0', '0'], ['0', '0', '1']], cw: 26, ch: 20, c: () => K.T }]);
        fade(ctx, 0.3 + 0.7 * p.adj, () => {
          row(ctx, x0 - 18, 196, [{ t: 'M(T^{*}) =', c: K.adj, size: 14 }, { m: [['0', '1', '0'], ['-1', '0', '0'], ['0', '0', '1']], cw: 26, ch: 20, c: () => K.adj }]);
          tx(ctx, 'transpose (ONB)', x0 + 70, 244, { size: 13, color: C.GREY_B });
        });
        const y0 = 360, x1 = 498;
        fade(ctx, 0.3 + 0.7 * p.adj, () => {
          tx(ctx, '⟨T(x, y, z), (a, b, c)⟩ = -ya + xb + zc:  T^{*}(a, b, c) = (b, -a, c)', x1, y0, { size: 13.5, color: K.adj, align: 'left' });
          tx(ctx, 'Te_{1} = e_{2} ≠ -e_{2} = T^{*}e_{1}:  T is not self-adjoint', x1, y0 + 26, { size: 14, color: K.bad, align: 'left' });
        });
        fade(ctx, 0.3 + 0.7 * p.nrm, () => {
          tx(ctx, 'TT^{*} = T^{*}T = I:  T is normal', x1, y0 + 58, { size: 14.5, color: K.s, align: 'left', bold: true });
          tx(ctx, 'T and T^{*} turn the circle by +90° and -90°;  ‖Tv‖ = ‖T^{*}v‖ = ‖v‖', x1, y0 + 84, { size: 13.5, color: K.s, align: 'left' });
        });
      });
    }, { eL: 1, eR: 0, ds: 0, ov: 0, rot: 0, adj: 0, nrm: 0 });
    const n = F.note(s, 'Suppose for contradiction there existed some inner product ⟨., .⟩ on P_{8}(R) making D normal.');
    s.step('7A.21 Notice null D and range D are pure vector-space properties of D : P<sub>8</sub>(R) → P<sub>8</sub>(R), independent of any inner product.', t => {
      F.say(t, n, 'Suppose for contradiction there existed some inner product ⟨., .⟩ on P_{8}(R) making D normal.');
    });
    s.step('7A.21 By Theorem 7.21(c), normality of D ∈ (P<sub>8</sub>(R), ⟨., .⟩) would force the direct-sum decomposition P<sub>8</sub>(R) = null D ⊕ range D.', t => {
      t.to(L, { ds: 1 }, { dur: 1 });
      F.say(t, n, 'In particular, Theorem 1.46 would require null D ∩ range D = {0}.');
    });
    s.step('7A.21 Check the nonzero constant polynomial p(x) = 1 in P<sub>8</sub>(R):', t => {
      t.to(L, { ov: 1 }, { dur: 1 });
      F.say(t, n, 'D(1) = 0 ⇒ 1 ∈ null D; and D(x) = 1 (with x ∈ P_{8}(R)) ⇒ 1 ∈ range D, contradicting null D ∩ range D = {0}.');
    });
    s.step('7A.22 Construct T ∈ L(R<sup>3</sup>) with standard inner product by T(x, y, z) = (−y, x, z) (90-degree rotation about the z-axis).', t => {
      t.to(L, { eL: 0, eR: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { rot: 1, adj: 1 }, { dur: 1.2 });
      F.say(t, n, 'Compute T^{∗}: ⟨(−y,x,z),(a,b,c)⟩ = −ya + xb + zc = ⟨(x,y,z),(b,−a,c)⟩ ⇒ T^{∗}(a,b,c) = (b,−a,c).');
    });
    s.step('7A.22 T(1, 0, 0) = (0, 1, 0) ≠ (0, −1, 0) = T<sup>∗</sup>(1, 0, 0), so T is not self-adjoint', t => {
      t.to(L, { nrm: 1 }, { dur: 1 });
      F.say(t, n, 'Yet TT^{∗}(x,y,z) = T(y,−x,z) = (x,y,z) and T^{∗}T(x,y,z) = T^{∗}(−y,x,z) = (x,y,z), so T is normal.');
    });
    s.done();
  })();
})();
