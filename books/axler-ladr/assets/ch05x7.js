/* Axler, Linear Algebra Done Right 4e, ch05x7 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, lerp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // The whole line through the origin with direction (dx, dy), clipped to plane P.
  function eline(ctx, P, dx, dy, color, o = {}) {
    clipP(ctx, P, () => seg(ctx, P.X(-40 * dx), P.Y(-40 * dy), P.X(40 * dx), P.Y(40 * dy), color, Object.assign({ width: 1.6, dash: [6, 5] }, o)));
  }
  // Oblique projection of R^3: e_1 toward the viewer (down-left), e_2 to the right, e_3 up.
  function proj3(ox, oy, k) {
    return (x, y, z) => [ox + k * (-0.62 * x + 0.95 * y), oy + k * (0.48 * x + 0.2 * y - z)];
  }
  // A filled polygon (a piece of a plane) with outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A filled cell of a dimension bar.
  function cell(ctx, x, y, w, h, color, label, o = {}) {
    ctx.save();
    ctx.globalAlpha *= o.fa ?? 0.3; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore();
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.setLineDash(o.dash || []); ctx.strokeRect(x, y, w, h); ctx.restore();
    if (label) tx(ctx, label, x + w / 2, y + h / 2 + 1, { size: o.size ?? 13.5, color: o.tc || C.WHITE });
  }

  // ---------------------------------------------------------------- Scene 1: 5D.1-5D.2
  (function () {
    if (!document.getElementById('s-5d1-5d2-quartic-eqs-and-multiplicity')) return;
    const s = new Scene('#s-5d1-5d2-quartic-eqs-and-multiplicity');
    F.title(s, 'Exercises 5D.1-5D.2: squarefree annihilators force diagonalizability, and diagonal counts are dim E(λ, T)');
    const PC = plane({ x: 40, y: 118, w: 250, h: 226, xr: [-1.6, 1.6], yr: [-1.35, 1.35], grid: false });
    const PR = plane({ x: 304, y: 118, w: 260, h: 226, xr: [-1.9, 2.3], yr: [-1.75, 1.75] });
    const w3 = Math.sqrt(3) / 2;
    const RA = [[1, 0], [-1, 0], [0, 1], [0, -1]];           // roots of z^4 - 1
    const RB = [[1, 0], [0, 0], [-0.5, w3], [-0.5, -w3]];    // roots of z^4 - z
    const RC = [[1, 0], [0, 0], [0, 0], [-1, 0]];            // roots of z^4 - z^2 (0 twice)
    const DG = ['3', '5', '3', '3', '2'];                    // diagonal of A, λ = 3
    const inJ = k => DG[k] === '3';
    const L = F.layer(s, (ctx, p) => {
      const a1 = 1 - p.b, a2 = p.b * (1 - p.c), a3 = p.c;
      // ---- left: 5D.1
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 50, 552, 422, { title: '5D.1  over C:  minpoly(T) divides the annihilating polynomial', color: K.p });
        fade(ctx, a1, () => tx(ctx, 'T^{4} = I:   z^{4} - 1 = (z - 1)(z + 1)(z - i)(z + i)', 300, 97, { size: 15.5, color: K.p }));
        fade(ctx, a2, () => tx(ctx, 'T^{4} = T:   z^{4} - z = z(z - 1)(z - ω)(z - ω^{2}),   ω = (-1 + i√3)/2', 300, 97, { size: 15, color: K.p }));
        fade(ctx, a3, () => tx(ctx, 'T^{4} = T^{2}:   z^{4} - z^{2} = z^{2}(z - 1)(z + 1)', 300, 97, { size: 15.5, color: K.p }));
        // complex plane of roots
        tx(ctx, 'roots in C', PC.x + 4, PC.y + 2, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
        PC.draw(ctx);
        ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1.2; ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.arc(PC.X(0), PC.Y(0), PC.k, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
        tx(ctx, 'Re', PC.x + PC.w - 4, PC.Y(0) - 11, { size: 13, color: C.GREY_C, align: 'right' });
        tx(ctx, 'Im', PC.X(0) - 8, PC.y + 8, { size: 13, color: C.GREY_C, align: 'right' });
        const P = i => [lerp(lerp(RA[i][0], RB[i][0], p.b), RC[i][0], p.c), lerp(lerp(RA[i][1], RB[i][1], p.b), RC[i][1], p.c)];
        for (let i = 0; i < 4; i++) { const [x, y] = P(i); dot(ctx, PC.X(x), PC.Y(y), K.e, 6.5); }
        const lab = (str, x, y, dx, dy, al) => tx(ctx, str, PC.X(x) + dx, PC.Y(y) + dy, { size: 15, color: K.e, align: al || 'center' });
        fade(ctx, a1, () => { lab('1', 1, 0, 10, -14); lab('-1', -1, 0, -10, -14); lab('i', 0, 1, 12, -10, 'left'); lab('-i', 0, -1, 12, 10, 'left'); });
        fade(ctx, a2, () => { lab('1', 1, 0, 10, -14); lab('0', 0, 0, 10, -14); lab('ω', -0.5, w3, -12, -10); lab('ω^{2}', -0.5, -w3, -14, 12); });
        fade(ctx, a3, () => {
          lab('1', 1, 0, 10, -14); lab('-1', -1, 0, -10, -14);
          ctx.save(); ctx.strokeStyle = K.bad; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.arc(PC.X(0), PC.Y(0), 12, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
          tx(ctx, '0 twice', PC.X(0), PC.Y(0) - 26, { size: 14.5, color: K.bad });
        });
        // a real operator satisfying the identity, with its eigenvectors on their lines
        PR.draw(ctx);
        const R = (x, y) => [PR.X(x), PR.Y(y)];
        fade(ctx, a1, () => {
          eline(ctx, PR, 1, 0, K.U); eline(ctx, PR, 0, 1, K.U);
          vec(ctx, ...R(0, 0), ...R(1.6, 0), K.v, { width: 3.2 });
          tx(ctx, 'Tu = u', R(1.6, 0)[0] - 4, R(1.6, 0)[1] - 15, { size: 14.5, color: K.e });
          vec(ctx, ...R(0, 0), ...R(0, 1.2), K.v, { width: 3.2 });
          vec(ctx, ...R(0, 0), ...R(0, -1.2), K.w, { width: 3.2 });
          tx(ctx, 'w', R(0, 1.2)[0] + 10, R(0, 1.2)[1] + 4, { size: 15, color: K.v, align: 'left' });
          tx(ctx, 'Tw = -w', R(0, -1.2)[0] + 10, R(0, -1.2)[1] - 2, { size: 14.5, color: K.e, align: 'left' });
          tx(ctx, 'T(x, y) = (x, -y),  T^{4} = I', PR.X(0.2), 362, { size: 14.5, color: K.T });
          tx(ctx, 'eigenvalues 1, -1: both roots of z^{4} - 1', PR.X(0.2), 386, { size: 14, color: K.e });
          tx(ctx, '1, -1, i, -i are 4 distinct numbers:  no repeated factor', 300, 424, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'minpoly(T) has distinct linear factors, so T is diagonalizable (5.62)', 300, 450, { size: 14.5, color: K.s, bold: true });
        });
        fade(ctx, a2, () => {
          eline(ctx, PR, 1, 0, K.U); eline(ctx, PR, 1, -1, K.U);
          seg(ctx, ...R(0, 1.2), ...R(1.2, 0), C.GREY_C, { width: 1.4, dash: [4, 4] });
          vec(ctx, ...R(0, 0), ...R(0, 1.2), K.v, { width: 2.2 });
          vec(ctx, ...R(0, 0), ...R(1.2, 0), K.w, { width: 2.2 });
          tx(ctx, 'v', R(0, 1.2)[0] - 10, R(0, 1.2)[1] + 4, { size: 14.5, color: K.v, align: 'right' });
          tx(ctx, 'Tv', R(1.2, 0)[0] - 2, R(1.2, 0)[1] + 16, { size: 14.5, color: K.w });
          vec(ctx, ...R(0, 0), ...R(1.9, 0), K.v, { width: 3.2 });
          tx(ctx, 'Tu = u', R(1.9, 0)[0] - 8, R(1.9, 0)[1] - 15, { size: 14.5, color: K.e });
          vec(ctx, ...R(0, 0), ...R(1, -1), K.v, { width: 3.2 });
          dot(ctx, ...R(0, 0), K.bad, 5);
          tx(ctx, 'Tw = 0', R(0, 0)[0] - 10, R(0, 0)[1] + 20, { size: 14.5, color: K.e, align: 'right' });
          tx(ctx, 'w', R(1, -1)[0] - 10, R(1, -1)[1] + 6, { size: 15, color: K.v, align: 'right' });
          tx(ctx, 'T(x, y) = (x + y, 0),  T^{2} = T, so T^{4} = T', PR.X(0.2), 362, { size: 14.5, color: K.T });
          tx(ctx, 'eigenvalues 1, 0: roots of z^{4} - z', PR.X(0.2), 386, { size: 14, color: K.e });
          tx(ctx, '0, 1, ω, ω^{2} are 4 distinct complex numbers:  no repeated factor', 300, 424, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'every divisor of z^{4} - z is squarefree, so T is diagonalizable (5.62)', 300, 450, { size: 14.5, color: K.s, bold: true });
        });
        fade(ctx, a3, () => {
          eline(ctx, PR, 1, 0, K.U);
          vec(ctx, ...R(0, 0), ...R(0, 1.4), K.v, { width: 3.2 });
          vec(ctx, ...R(0, 0), ...R(1.4, 0), K.w, { width: 3.2 });
          bow(ctx, R(0, 1.4)[0] + 4, R(0, 1.4)[1] + 2, R(1.4, 0)[0] - 2, R(1.4, 0)[1] - 8, K.bad, { bend: -28, width: 2 });
          tx(ctx, 'e_{2}', R(0, 1.4)[0] - 10, R(0, 1.4)[1] + 4, { size: 15, color: K.v, align: 'right' });
          tx(ctx, 'Te_{2} = e_{1}', R(1.4, 0)[0] + 4, R(1.4, 0)[1] + 18, { size: 14.5, color: K.w });
          dot(ctx, ...R(0, 0), K.bad, 5);
          tx(ctx, 'Te_{1} = 0', R(0, 0)[0] - 10, R(0, 0)[1] + 20, { size: 14.5, color: K.e, align: 'right' });
          tx(ctx, 'T(z_{1}, z_{2}) = (z_{2}, 0):  T^{2} = 0 = T^{4}', PR.X(0.2), 362, { size: 14.5, color: K.T });
          tx(ctx, 'only eigenline E(0, T) = span(e_{1}), dim 1 < 2', PR.X(0.2), 386, { size: 14, color: K.bad });
          tx(ctx, 'z^{4} - z^{2} has the repeated factor z^{2}, and minpoly(T) = z^{2} uses it', 300, 424, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'so T^{4} = T^{2} allows a non-diagonalizable T (5.62)', 300, 450, { size: 14.5, color: K.bad, bold: true });
        });
      });
      // ---- right: 5D.2
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 588, 50, 348, 422, { title: '5D.2  diagonal A = M(T),  λ = 3', color: K.U });
        const cells = DG.map((d, r) => DG.map((_, c) => (r === c ? d : '0')));
        matrix(ctx, 604, 84, cells, { cw: 30, ch: 26, size: 15,
          color: (r, c) => (r === c ? (inJ(r) ? K.e : C.WHITE) : C.GREY_C),
          bg: (r, c) => (r === c && inJ(r) && p.J > 0.5 ? K.hi : null) });
        tx(ctx, 'A', 604, 228, { size: 15, color: K.T, align: 'left' });
        tx(ctx, 'Tv_{k} = A_{k,k}v_{k}', 772, 104, { size: 15, color: K.T, align: 'left' });
        tx(ctx, 'diagonal 3, 5, 3, 3, 2', 772, 132, { size: 14, color: C.GREY_A, align: 'left' });
        fade(ctx, p.J, () => {
          tx(ctx, 'J = {1, 3, 4}', 772, 166, { size: 15, color: K.hi, align: 'left' });
          tx(ctx, '|J| = 3', 772, 192, { size: 15, color: K.s, align: 'left' });
        });
        const X0 = 698;
        tx(ctx, 'basis', X0 - 10, 262, { size: 14.5, color: C.GREY_A, align: 'right' });
        slots(ctx, X0, 244, ['v_{1}', 'v_{2}', 'v_{3}', 'v_{4}', 'v_{5}'], { cw: 40, ch: 34, gap: 6, size: 15,
          color: i => (inJ(i) && p.J > 0.5 ? K.U : K.v), fill: i => (inJ(i) && p.J > 0.5 ? K.U : null), textColor: () => K.v });
        fade(ctx, p.J, () => tx(ctx, 'v_{k} ∈ E(3, T) for k ∈ J', 816, 300, { size: 14, color: K.U }));
        fade(ctx, p.k, () => {
          tx(ctx, 'A_{k,k} - 3', X0 - 10, 340, { size: 14, color: C.GREY_A, align: 'right' });
          slots(ctx, X0, 322, ['0', '2', '0', '0', '-1'], { cw: 40, ch: 34, gap: 6, size: 15,
            color: i => (inJ(i) ? C.GREY_C : K.bad), textColor: i => (inJ(i) ? C.GREY_B : K.bad) });
          tx(ctx, 'c_{k}', X0 - 10, 398, { size: 15, color: C.GREY_A, align: 'right' });
          slots(ctx, X0, 380, ['c_{1}', '0', 'c_{3}', 'c_{4}', '0'], { cw: 40, ch: 34, gap: 6, size: 15,
            color: i => (inJ(i) ? K.v : K.bad), textColor: i => (inJ(i) ? K.v : K.bad) });
          [1, 4].forEach(i => seg(ctx, X0 + i * 46 + 20, 358, X0 + i * 46 + 20, 378, K.bad, { width: 2 }));
          tx(ctx, 'c_{k}(A_{k,k} - 3) = 0 for every k', 762, 434, { size: 14, color: C.GREY_A });
          tx(ctx, 'dim E(3, T) = |J| = 3', 762, 458, { size: 15, color: K.s, bold: true });
        });
      });
    }, { b: 0, c: 0, eL: 1, eR: 0, J: 0, k: 0 });
    const n = F.note(s, 'Since 1, −1, i, −i are 4 distinct complex numbers, minpoly(T) has distinct linear factors: T is diagonalizable.');
    s.step('5D.1(a) Over C: T<sup>4</sup> − I = 0 means minpoly(T) divides z<sup>4</sup> − 1 = (z − 1)(z + 1)(z − i)(z + i).', t => {
      F.say(t, n, 'Since 1, −1, i, −i are 4 distinct complex numbers, minpoly(T) has distinct linear factors: T is diagonalizable.');
    });
    s.step('5D.1(b) Over C: T<sup>4</sup> − T = 0 means minpoly(T) divides z<sup>4</sup> − z = z(z − 1)(z<sup>2</sup> + z + 1)', t => {
      t.to(L, { b: 1 }, { dur: 1.3 });
      F.say(t, n, 'Roots 0, 1, (−1 + i √(3))/2, (−1 − i √(3))/2 are 4 distinct complex numbers, so T is diagonalizable.');
    });
    s.step('5D.1(c) Why T<sup>4</sup> = T<sup>2</sup> fails: z<sup>4</sup> − z<sup>2</sup> = z<sup>2</sup>(z − 1)(z + 1) has repeated factor z<sup>2</sup>', t => {
      t.to(L, { c: 1 }, { dur: 1.3 });
      F.say(t, n, 'Define T(z_{1}, z_{2}) = (z_{2}, 0) on C^{2}: T^{2} = 0 = T^{4}, yet minpoly(T) = z^{2} has a repeated factor (5.62).');
    });
    s.step('5D.2 Let v<sub>1</sub>, …, v<sub>n</sub> be the basis giving diagonal A = M(T), and let J = {k ∈ {1, …, n} : A<sub>k,k</sub> = λ}.', t => {
      t.to(L, { eL: 0, eR: 1 }, { dur: 0.8 });
      t.to(L, { J: 1 }, { dur: 1 });
      F.say(t, n, 'For k ∈ J, Tv_{k} = λ v_{k}, so {v_{k} : k ∈ J} is an independent list inside E(λ, T).');
    });
    s.step('5D.2 For any v = sum c<sub>k</sub> v<sub>k</sub> in E(λ, T), 0 = (T − λ I)v = sum c<sub>k</sub>(A<sub>k,k</sub> − λ)v<sub>k</sub>.', t => {
      t.to(L, { k: 1 }, { dur: 1.1 });
      F.say(t, n, 'Forces c_{k} = 0 whenever A_{k,k} ≠ λ → {v_{k} : k ∈ J} spans E(λ, T), so dim E(λ, T) = |J|.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 5D.3-5D.5
  (function () {
    if (!document.getElementById('s-5d3-5d5-null-range-direct-sum-test')) return;
    const s = new Scene('#s-5d3-5d5-null-range-direct-sum-test');
    F.title(s, 'Exercises 5D.3-5D.5: a diagonalizable T splits V into null T and range T, and a repeated root breaks it');
    // T = (1/3)[[2, 4], [2, 4]]: Tv_1 = 0 for v_1 = (2, -1), Tv_2 = 2v_2 for v_2 = (1, 1)
    const PA = plane({ x: 36, y: 80, w: 276, h: 214, xr: [-1.2, 3.6], yr: [-1.6, 1.9] });
    // 5D.5 upper: the same T shifted by λ; lower: D(x, y) = (2x + y, 2y), D - 2I = (y, 0)
    const PU = plane({ x: 648, y: 80, w: 276, h: 140, xr: [-2.3, 2.3], yr: [-1.2, 1.6] });
    const PL = plane({ x: 648, y: 290, w: 276, h: 110, xr: [-1.7, 2.3], yr: [-0.4, 1.3] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 5D.3
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 300, 422, { title: '5D.3  eigenvalues 0 and 2', color: K.U });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        eline(ctx, PA, 2, -1, K.bad); eline(ctx, PA, 1, 1, K.w);
        tx(ctx, 'null T', A(-1.1, 0.55)[0] + 2, A(-1.1, 0.55)[1] - 12, { size: 14, color: K.bad, align: 'left' });
        tx(ctx, 'range T', A(1.75, 1.75)[0] - 8, A(1.75, 1.75)[1] + 4, { size: 14, color: K.w, align: 'right' });
        seg(ctx, ...A(2, -1), ...A(3, 0), C.GREY_C, { width: 1.3, dash: [4, 4] });
        seg(ctx, ...A(1, 1), ...A(3, 0), C.GREY_C, { width: 1.3, dash: [4, 4] });
        vec(ctx, ...A(0, 0), ...A(2, -1), K.bad, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(1, 1), K.w, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(3, 0), K.v, { width: 3.4 });
        tx(ctx, 'v', A(3, 0)[0] - 4, A(3, 0)[1] - 14, { size: 15.5, color: K.v });
        tx(ctx, 'v_{1}', A(2, -1)[0] + 8, A(2, -1)[1] + 8, { size: 15, color: K.bad, align: 'left' });
        tx(ctx, 'v_{2}', A(1, 1)[0] - 6, A(1, 1)[1] - 14, { size: 15, color: K.w, align: 'right' });
        fade(ctx, p.pre, () => {
          vec(ctx, ...A(0, 0), ...A(0.5, 0.5), K.v, { width: 2.4, head: 8 });
          bow(ctx, A(0.5, 0.5)[0] - 4, A(0.5, 0.5)[1] - 4, A(1, 1)[0] - 6, A(1, 1)[1] + 2, K.T, { bend: 14, width: 1.8, head: 7 });
          tx(ctx, 'T', A(0.55, 0.95)[0] - 12, A(0.55, 0.95)[1] + 4, { size: 14.5, color: K.T, align: 'right' });
        });
        tx(ctx, 'v_{1} = (2, -1):  Tv_{1} = 0v_{1}', 174, 318, { size: 14, color: K.bad });
        tx(ctx, 'v_{2} = (1, 1):  Tv_{2} = 2v_{2}', 174, 342, { size: 14, color: K.e });
        tx(ctx, 'v = (3, 0) = v_{1} + v_{2}', 174, 370, { size: 14.5, color: K.v });
        fade(ctx, p.pre, () => {
          tx(ctx, 'v_{1} ∈ null T,   v_{2} = T(v_{2}/2) ∈ range T', 174, 398, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'V = null T + range T', 174, 428, { size: 15, color: K.s, bold: true });
          tx(ctx, 'dims 1 + 1 = 2 = dim V:  direct', 174, 452, { size: 13.5, color: K.s });
        });
      });
      // ---- 5D.4
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 334, 50, 292, 422, { title: '5D.4  (a) ⇔ (b) ⇔ (c)', color: K.s });
        tx(ctx, 'N = null T,   R = range T', 480, 92, { size: 14, color: C.GREY_B });
        tx(ctx, '(a)  V = N ⊕ R', 352, 120, { size: 15, color: K.U, align: 'left' });
        tx(ctx, '(b)  V = N + R', 352, 144, { size: 15, color: K.U, align: 'left' });
        tx(ctx, '(c)  N ∩ R = {0}', 352, 168, { size: 15, color: K.U, align: 'left' });
        fade(ctx, p.bc, () => {
          tx(ctx, '3.21:  dim V = dim N + dim R', 480, 204, { size: 14, color: K.s });
          tx(ctx, '2.43:  dim(N + R) = dim N + dim R - dim(N ∩ R)', 480, 228, { size: 13.5, color: C.GREY_A });
          tx(ctx, '(b):  dim(N + R) = dim V,  so  dim(N ∩ R) = 0', 480, 252, { size: 13.5, color: K.hi });
        });
        fade(ctx, p.ca, () => {
          tx(ctx, '(c):  the sum is direct (1.46)', 480, 286, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'dim(N ⊕ R) = dim N + dim R = dim V', 480, 308, { size: 13.5, color: C.GREY_A });
          tx(ctx, '2.39:  N ⊕ R = V', 480, 332, { size: 14.5, color: K.s, bold: true });
        });
        // dimension cells for the 5D.3 example: dim N = 1, dim R = 1 fill dim V = 2
        const bx = 410, by = 380, cw = 70, u = p.bc;
        tx(ctx, 'dim V = 2', bx - 10, by + 17, { size: 14, color: K.s, align: 'right' });
        ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.6; ctx.strokeRect(bx, by, 2 * cw, 34); ctx.restore();
        cell(ctx, lerp(bx - 10, bx, u), lerp(by + 44, by, u), cw, 34, K.bad, 'N');
        cell(ctx, lerp(bx + cw + 10, bx + cw, u), lerp(by + 44, by, u), cw, 34, K.w, 'R');
        fade(ctx, p.ca, () => tx(ctx, 'no overlap:  N ∩ R = {0}', 480, 452, { size: 14, color: K.hi }));
      });
      // ---- 5D.5
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 636, 50, 300, 422, { title: '5D.5  T - λI for every λ ∈ C', color: K.e });
        PU.draw(ctx);
        const U = (x, y) => [PU.X(x), PU.Y(y)];
        eline(ctx, PU, 2, -1, K.U); eline(ctx, PU, 1, 1, K.U);
        const lam = 2 * p.lam, c1 = -lam, c2 = 2 - lam;
        const v1 = [1, -0.5], v2 = [0.7, 0.7];
        if (Math.abs(c1) > 0.05) vec(ctx, ...U(0, 0), ...U(c1 * v1[0], c1 * v1[1]), K.w, { width: 4.5, head: 11 });
        if (Math.abs(c2) > 0.05) vec(ctx, ...U(0, 0), ...U(c2 * v2[0], c2 * v2[1]), K.w, { width: 4.5, head: 11 });
        else dot(ctx, ...U(0, 0), K.bad, 5);
        vec(ctx, ...U(0, 0), ...U(...v1), K.v, { width: 2.6, head: 8 });
        vec(ctx, ...U(0, 0), ...U(...v2), K.v, { width: 2.6, head: 8 });
        tx(ctx, 'v_{1}', U(...v1)[0] + 4, U(...v1)[1] + 14, { size: 14, color: K.v });
        tx(ctx, 'v_{2}', U(...v2)[0] + 6, U(...v2)[1] + 8, { size: 14, color: K.v, align: 'left' });
        tx(ctx, `λ = ${lam.toFixed(1)}:  (T - λI)v_{1} = ${c1.toFixed(1)}v_{1},  (T - λI)v_{2} = ${c2.toFixed(1)}v_{2}`, 786, 236, { size: 13, color: K.e });
        tx(ctx, 'same eigenbasis, so T - λI is diagonalizable', 786, 258, { size: 13, color: C.GREY_A });
        // defective D: D - 2I = (y, 0)
        PL.draw(ctx);
        const D = (x, y) => [PL.X(x), PL.Y(y)];
        clipP(ctx, PL, () => {
          seg(ctx, PL.x, D(0, 0)[1], PL.x + PL.w, D(0, 0)[1], K.w, { width: 5 });
          seg(ctx, PL.x, D(0, 0)[1], PL.x + PL.w, D(0, 0)[1], K.bad, { width: 1.8, dash: [7, 6] });
        });
        tx(ctx, 'null = range = span(e_{1})', PL.X(2.2), PL.Y(0) + 17, { size: 13, color: K.bad, align: 'right' });
        tx(ctx, 'D(x, y) = (2x + y, 2y),   minpoly = (z - 2)^{2}', 786, 282, { size: 13, color: K.T });
        fade(ctx, p.u, () => {
          vec(ctx, ...D(0, 0), ...D(0, 1), K.v, { width: 3 });
          tx(ctx, 'v = e_{2}', D(0, 1)[0] - 8, D(0, 1)[1] + 6, { size: 14, color: K.v, align: 'right' });
          vec(ctx, ...D(0, 0), ...D(1, 0), K.hi, { width: 3.4 });
          tx(ctx, 'u', D(1, 0)[0] + 10, D(1, 0)[1] - 12, { size: 15, color: K.hi, align: 'left' });
          bow(ctx, D(0, 1)[0] + 4, D(0, 1)[1] + 4, D(1, 0)[0] - 4, D(1, 0)[1] - 6, K.T, { bend: -14, width: 1.8, head: 7 });
          tx(ctx, 'λ = 2,  q = 1:  u = (D - 2I)e_{2} = e_{1} ≠ 0', 786, 420, { size: 13.5, color: C.GREY_A });
          tx(ctx, '(D - 2I)u = 0,  so  u ∈ null ∩ range', 786, 446, { size: 14, color: K.bad, bold: true });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, pre: 0, bc: 0, ca: 0, lam: 0, u: 0 });
    const n = F.note(s, '(Σ_{ck=0} a_{k} v_{k} ∈ null T) + (Σ_{ck≠0} T((a_{k}/c_{k})v_{k}) in range T), so V = null T + range T.');
    s.step('5D.3 If T is diagonalizable with eigenbasis v<sub>1</sub>, …, v<sub>n</sub> (Tv<sub>k</sub> = c<sub>k</sub> v<sub>k</sub>), any v = sum a<sub>k</sub> v<sub>k</sub> splits into two parts.', t => {
      t.to(L, { pre: 1 }, { dur: 1 });
      F.say(t, n, '(Σ_{ck=0} a_{k} v_{k} ∈ null T) + (Σ_{ck≠0} T((a_{k}/c_{k})v_{k}) in range T), so V = null T + range T.');
    });
    s.step('5D.4 (a) ⇒ (b) trivial; (b) ⇒ (c): 3.21 gives dim V = dim null T + dim range T, while (b) gives dim(null T + range T) = dim V.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.to(L, { bc: 1 }, { dur: 1.1 });
      F.say(t, n, 'The dimension-of-a-sum formula then forces dim(null T ∩ range T) = 0, i.e. null T ∩ range T = {0}.');
    });
    s.step('5D.4 (c) ⇒ (a): null T ∩ range T = {0} makes null T + range T a direct sum (1.46) of dimension dim null T + dim range T = dim V.', t => {
      t.to(L, { ca: 1 }, { dur: 1 });
      F.say(t, n, 'By Exercise 2.39, null T ⊕ range T = V.');
    });
    s.step('5D.5 (⇒): T diagonalizable ⇒ T − λ I diagonalizable in same eigenbasis ⇒ apply 5D.3 to T − λ I.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.8 });
      t.to(L, { lam: 1 }, { dur: 2 });
      F.say(t, n, '5D.5 (⇐) Contrapositive over C: if T is not diagonalizable, 5.27b + 5.62 give p = minpoly(T) = (z − λ)^{2} q.');
    });
    s.step('5D.5 Since deg((z − λ)q) &lt; deg p, pick v with u = (T − λ I)q(T)v ≠ 0', t => {
      t.to(L, { u: 1 }, { dur: 1.1 });
      F.say(t, n, 'Then u ∈ range(T − λ I) and (T − λ I)u = p(T)v = 0, so u ≠ 0 lies in null ∩ range.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 5D.6-5D.8
  (function () {
    if (!document.getElementById('s-5d6-5d8-eigenspace-dimension-bounds')) return;
    const s = new Scene('#s-5d6-5d8-eigenspace-dimension-bounds');
    F.title(s, 'Exercises 5D.6-5D.8: eigenspaces share dim V, E(λ, T) = E(1/λ, T^{-1}), and they sit in range T');
    // 5D.7: T = [[1, 1], [1/2, 3/2]], Ta = 2a for a = (1, 1), Tb = b/2 for b = (-1, 1/2)
    const PB = plane({ x: 346, y: 78, w: 268, h: 176, xr: [-2.3, 2.5], yr: [-0.45, 2.4] });
    const NX = v => 64 + v * 23;                      // number line 0..9 for 5D.6
    const L = F.layer(s, (ctx, p) => {
      // ---- 5D.6
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 300, 422, { title: '5D.6  dimension budget on F^{5}', color: K.s });
        // eigenvalues on a number line
        seg(ctx, NX(-0.3), 110, NX(9.3), 110, C.GREY_B, { width: 1.4 });
        [0, 2, 4, 6, 8].forEach(v => { seg(ctx, NX(v), 105, NX(v), 115, C.GREY_B, { width: 1.2 }); tx(ctx, String(v), NX(v), 128, { size: 13, font: 'sans', color: C.GREY_C }); });
        dot(ctx, NX(8), 110, K.e, 7);
        tx(ctx, '8', NX(8), 92, { size: 14.5, color: K.e });
        dot(ctx, NX(2), 110, K.e, 6, { hollow: true });
        dot(ctx, NX(6), 110, K.e, 6, { hollow: true });
        tx(ctx, '2 ?', NX(2), 92, { size: 14, color: K.e });
        tx(ctx, '6 ?', NX(6), 92, { size: 14, color: K.e });
        // container of 5 cells
        const bx = 64, by = 176, cw = 40, ch = 36;
        tx(ctx, 'dim E(8, T) = 4,   dim F^{5} = 5', 174, 156, { size: 14, color: K.s });
        ctx.save(); ctx.strokeStyle = C.GREY_A; ctx.lineWidth = 2; ctx.strokeRect(bx, by, 5 * cw, ch); ctx.restore();
        for (let k = 0; k < 4; k++) cell(ctx, bx + k * cw, by, cw, ch, K.U, k === 1 ? 'E(8)' : '', { size: 13 });
        fade(ctx, 1 - p.over, () => tx(ctx, 'E(8, T) uses 4 of the 5 cells', 174, by + 56, { size: 13.5, color: K.U }));
        fade(ctx, p.sup, () => {
          const u = p.over;
          cell(ctx, lerp(84, bx + 4 * cw, u), lerp(286, by, u), cw, ch, K.U, 'E(2)', { size: 13 });
          cell(ctx, lerp(164, bx + 5 * cw, u), lerp(286, by, u), cw, ch, u > 0.5 ? K.bad : K.U, 'E(6)', { size: 13 });
          fade(ctx, 1 - u, () => tx(ctx, 'if 2, 6 ∈ eig(T): each dim ≥ 1', 174, 342, { size: 13.5, color: K.e }));
        });
        fade(ctx, p.over, () => {
          tx(ctx, 'E(6) has no room left', 174, by + 56, { size: 13.5, color: K.bad });
          tx(ctx, '5.54:  1 + 1 + 4 = 6 > 5 = dim F^{5}', 174, 300, { size: 14.5, color: K.bad, bold: true });
          tx(ctx, 'so 2 or 6 is not an eigenvalue:', 174, 380, { size: 14, color: C.GREY_A });
          tx(ctx, 'T - 2I or T - 6I is invertible (5.7)', 174, 404, { size: 14.5, color: K.s, bold: true });
        });
      });
      // ---- 5D.7
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 334, 50, 292, 422, { title: '5D.7  E(λ, T) = E(1/λ, T^{-1})', color: K.T });
        PB.draw(ctx);
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        eline(ctx, PB, 1, 1, K.U); eline(ctx, PB, -2, 1, K.U);
        vec(ctx, ...B(0, 0), ...B(2, 2), K.w, { width: 4.5, head: 11 });
        vec(ctx, ...B(0, 0), ...B(-0.5, 0.25), K.w, { width: 4.5, head: 9 });
        fade(ctx, p.inv, () => {
          vec(ctx, ...B(0, 0), ...B(-2, 1), K.w, { width: 2.2, dash: [6, 4], head: 10 });
          vec(ctx, ...B(0, 0), ...B(0.5, 0.5), C.MAROON_A, { width: 5, head: 10 });
        });
        vec(ctx, ...B(0, 0), ...B(1, 1), K.v, { width: 2.6, head: 9 });
        vec(ctx, ...B(0, 0), ...B(-1, 0.5), K.v, { width: 2.6, head: 9 });
        tx(ctx, 'a', B(1, 1)[0] + 10, B(1, 1)[1] + 6, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'Ta = 2a', B(2, 2)[0] - 12, B(2, 2)[1] + 2, { size: 14, color: K.e, align: 'right' });
        tx(ctx, 'b', B(-1, 0.5)[0] + 2, B(-1, 0.5)[1] - 14, { size: 15, color: K.v });
        tx(ctx, 'Tb = b/2', B(-0.55, 0)[0], B(0, 0)[1] + 17, { size: 14, color: K.e, align: 'right' });
        fade(ctx, p.inv, () => {
          tx(ctx, 'T^{-1}b = 2b', B(-2, 1)[0] + 4, B(-2, 1)[1] - 16, { size: 14, color: K.e, align: 'left' });
          tx(ctx, 'T^{-1}a = a/2', B(0.5, 0.5)[0] + 16, B(0.5, 0.5)[1] + 12, { size: 14, color: K.e, align: 'left' });
        });
        tx(ctx, 'T =', 410, 290, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 418, 266, [['1', '1'], ['1/2', '3/2']], { cw: 36, ch: 24, size: 14 });
        fade(ctx, 0.35 + 0.65 * p.inv, () => {
          tx(ctx, 'T^{-1} =', 540, 290, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 548, 266, [['3/2', '-1'], ['-1/2', '1']], { cw: 34, ch: 24, size: 14 });
        });
        tx(ctx, 'a = (1, 1):  λ = 2,   b = (-1, 1/2):  λ = 1/2', 480, 338, { size: 13.5, color: K.e });
        fade(ctx, p.inv, () => {
          tx(ctx, 'Tv = λv  ⇔  v = λT^{-1}v  ⇔  T^{-1}v = (1/λ)v', 480, 372, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'same lines, reciprocal factors:', 480, 402, { size: 14, color: C.GREY_A });
          tx(ctx, 'E(2, T) = E(1/2, T^{-1}),  E(1/2, T) = E(2, T^{-1})', 480, 428, { size: 13.5, color: K.U, bold: true });
          tx(ctx, 'v = 0 lies in both sides too', 480, 454, { size: 13.5, color: C.GREY_B });
        });
      });
      // ---- 5D.8
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 636, 50, 300, 422, { title: '5D.8  nonzero eigenspaces lie in range T', color: K.w });
        const Q = proj3(790, 206, 50);
        const plane3 = [Q(-1.2, -1.3, 0), Q(2.5, -1.3, 0), Q(2.5, 1.8, 0), Q(-1.2, 1.8, 0)];
        poly(ctx, plane3, K.w, { fa: 0.12 + 0.12 * p.W, width: 1.4 + 1.4 * p.W });
        tx(ctx, 'range T', Q(-1.2, 1.8, 0)[0] - 6, Q(-1.2, 1.8, 0)[1] - 14, { size: 14, color: K.w });
        // null T = z-axis
        seg(ctx, ...Q(0, 0, -0.9), ...Q(0, 0, 2.2), K.bad, { width: 1.8, dash: [6, 5] });
        tx(ctx, 'null T', Q(0, 0, 2.2)[0] + 8, Q(0, 0, 2.2)[1] + 6, { size: 14, color: K.bad, align: 'left' });
        // eigenlines E(2, T) = span(e_1), E(-1, T) = span(e_2)
        seg(ctx, ...Q(-1.2, 0, 0), ...Q(2.5, 0, 0), K.U, { width: 2.2 + 1.6 * p.W });
        seg(ctx, ...Q(0, -1.3, 0), ...Q(0, 1.8, 0), K.U, { width: 2.2 + 1.6 * p.W });
        vec(ctx, ...Q(0, 0, 0), ...Q(2.4, 0, 0), K.w, { width: 4.5, head: 11 });
        vec(ctx, ...Q(0, 0, 0), ...Q(0, -1.1, 0), K.w, { width: 4.5, head: 11 });
        vec(ctx, ...Q(0, 0, 0), ...Q(1.2, 0, 0), K.v, { width: 2.6, head: 9 });
        vec(ctx, ...Q(0, 0, 0), ...Q(0, 1.1, 0), K.v, { width: 2.6, head: 9 });
        tx(ctx, 'Tv = 2v', Q(2.4, 0, 0)[0], Q(2.4, 0, 0)[1] + 30, { size: 14, color: K.e });
        tx(ctx, 'v', Q(1.2, 0, 0)[0] - 8, Q(1.2, 0, 0)[1] - 14, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'w', Q(0, 1.1, 0)[0] + 2, Q(0, 1.1, 0)[1] - 14, { size: 15, color: K.v });
        tx(ctx, 'Tw = -w', Q(0, -1.1, 0)[0] - 30, Q(0, -1.1, 0)[1] - 18, { size: 14, color: K.e, align: 'right' });
        fade(ctx, p.pre, () => {
          vec(ctx, ...Q(0, 0, 0), ...Q(0.6, 0, 0), K.hi, { width: 3, head: 7 });
          bow(ctx, ...Q(0.6, 0, 0.08), ...Q(1.2, 0, 0.08), K.T, { bend: -16, width: 1.8, head: 7 });
          tx(ctx, 'v/2', Q(0.6, 0, 0)[0] + 8, Q(0.6, 0, 0)[1] + 20, { size: 14, color: K.hi, align: 'left' });
        });
        tx(ctx, 'T(x, y, z) = (2x, -y, 0)', 786, 352, { size: 14, color: K.T });
        tx(ctx, 'E(2, T) = span(e_{1}),  E(-1, T) = span(e_{2})', 786, 376, { size: 13.5, color: K.U });
        fade(ctx, p.pre, () => tx(ctx, 'v = T(v/2),  w = T(-w):  v = T((1/λ)v) ∈ range T', 786, 402, { size: 13.5, color: C.GREY_A }));
        fade(ctx, p.W, () => {
          tx(ctx, 'W = E(2, T) ⊕ E(-1, T) ⊆ range T', 786, 428, { size: 13.5, color: K.U });
          tx(ctx, 'dim W = 1 + 1 = 2 ≤ dim range T = 2', 786, 454, { size: 14, color: K.s, bold: true });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, sup: 1, over: 0, inv: 0, pre: 0, W: 0 });
    const n = F.note(s, 'Then dim E(2, T) ≥ 1 and dim E(6, T) ≥ 1, alongside dim E(8, T) = 4 for distinct eigenvalues 2, 6, 8.');
    s.step('5D.6 Suppose both T − 2I and T − 6I were noninvertible on F<sup>5</sup>: by 5.7, both 2 and 6 would be eigenvalues of T.', t => {
      F.say(t, n, 'Then dim E(2, T) ≥ 1 and dim E(6, T) ≥ 1, alongside dim E(8, T) = 4 for distinct eigenvalues 2, 6, 8.');
    });
    s.step('5D.6 Apply Theorem 5.54: dim E(2, T) + dim E(6, T) + dim E(8, T) ≥ 1 + 1 + 4 = 6 &gt; 5 = dim F<sup>5</sup>, a contradiction.', t => {
      t.to(L, { over: 1 }, { dur: 1.3 });
      F.say(t, n, 'Therefore T − 2I or T − 6I must be invertible.');
    });
    s.step('5D.7 For any v ∈ V and λ ≠ 0: Tv = λ v ⇔ v = λ T<sup>−1</sup>v ⇔ T<sup>−1</sup>v = (1/λ)v.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.to(L, { inv: 1 }, { dur: 1.2 });
      F.say(t, n, 'Holds for both v = 0 and v ≠ 0 → E(λ, T) = E(1/λ, T^{−1}).');
    });
    s.step('5D.8 Upgrade of Ex 5A.28: for every nonzero eigenvalue λ<sub>k</sub> ≠ 0 and v ∈ E(λ<sub>k</sub>, T), Tv = λ<sub>k</sub> v.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.8 });
      t.to(L, { pre: 1 }, { dur: 1 });
      F.say(t, n, 'v = T((1/λ_{k})v) lies in range T, so E(λ_{k}, T) ⊆ range T.');
    });
    s.step('5D.8 By 5.54, W = E(λ<sub>1</sub>, T) ⊕ ⋯ ⊕ E(λ<sub>m</sub>, T) is a direct sum contained in range T.', t => {
      t.to(L, { W: 1 }, { dur: 1 });
      F.say(t, n, 'By 3.94 and 2.37: Σ_{k=1}^{m} dim E(λ_{k}, T) = dim W ≤ dim range T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 5D.9-5D.10
  (function () {
    if (!document.getElementById('s-5d9-5d10-similarity-f3-vs-f4')) return;
    const s = new Scene('#s-5d9-5d10-similarity-f3-vs-f4');
    F.title(s, 'Exercises 5D.9-5D.10: eigenvalues 2, 6, 7 decide similarity on F^{3}, but not on F^{4}');
    // R = diag(2, 6, 7) with u_k = e_k; T = [[2, -4, 4], [0, 6, 1], [0, 0, 7]] with v_1 = e_1, v_2 = (-1, 1, 0), v_3 = (0, 1, 1)
    const LAM = [2, 6, 7], LC = ['2', '6', '7'];
    const UR = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], VT = [[1, 0, 0], [-1, 1, 0], [0, 1, 1]];
    // eigenlines, each eigenvector drawn with length 1.2 and its image λ_k times as long
    const eig3 = (ctx, Q, vs, names, offs) => {
      vs.forEach((v, i) => {
        const nv = Math.hypot(...v), d = v.map(c => c / nv);
        seg(ctx, ...Q(...d.map(c => c * -1.6)), ...Q(...d.map(c => c * 10)), K.U, { width: 1.4, dash: [5, 5] });
        const im = Q(...d.map(c => c * 1.2 * LAM[i]));
        vec(ctx, ...Q(0, 0, 0), ...im, K.w, { width: 4, head: 10 });
        vec(ctx, ...Q(0, 0, 0), ...Q(...d.map(c => c * 1.2)), K.v, { width: 2.6, head: 7 });
        const o = offs[i];
        tx(ctx, LC[i] + names[i], im[0] + o[0], im[1] + o[1], { size: 14.5, color: K.e, align: o[2] });
      });
    };
    const L = F.layer(s, (ctx, p) => {
      // ---- 5D.9
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 560, 422, { title: '5D.9  on F^{3}: 3 distinct eigenvalues give eigenbases', color: K.T });
        const QR = proj3(140, 226, 13), QT = proj3(408, 226, 13);
        tx(ctx, 'R = diag(2, 6, 7)', 68, 94, { size: 14.5, color: K.T, align: 'left' });
        tx(ctx, 'T', 440, 94, { size: 15, color: K.T });
        eig3(ctx, QR, UR, ['u_{1}', 'u_{2}', 'u_{3}'], [[-10, -8, 'right'], [4, 18, 'left'], [10, 4, 'left']]);
        [[2.4, 0, 0], [0, 2.2, 0], [0, 0, 2.2]].forEach(a => seg(ctx, ...QT(0, 0, 0), ...QT(...a), C.GREY_C, { width: 1.2 }));
        eig3(ctx, QT, VT, ['v_{1}', 'v_{2}', 'v_{3}'], [[-10, -8, 'right'], [6, 16, 'left'], [10, -4, 'left']]);
        tx(ctx, 'u_{k} = e_{k}', 140, 290, { size: 14, color: K.v });
        tx(ctx, 'v_{1} = e_{1},  v_{2} = (-1, 1, 0),  v_{3} = (0, 1, 1)', 420, 290, { size: 13.5, color: K.v });
        fade(ctx, p.S, () => {
          bow(ctx, 226, 138, 330, 138, K.T, { bend: -22, width: 2.4 });
          tx(ctx, 'S: u_{k} ↦ v_{k}', 278, 104, { size: 14.5, color: K.T });
          tx(ctx, 'S =', 76, 344, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 84, 310, [['1', '-1', '0'], ['0', '1', '1'], ['0', '0', '1']], { cw: 30, ch: 22, size: 14, color: () => K.v });
          tx(ctx, 'T =', 236, 344, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 244, 310, [['2', '-4', '4'], ['0', '6', '1'], ['0', '0', '7']], { cw: 30, ch: 22, size: 14, color: (r, c) => (r === c ? K.e : C.WHITE) });
          tx(ctx, 'S^{-1}TS =', 424, 344, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 432, 310, [['2', '0', '0'], ['0', '6', '0'], ['0', '0', '7']], { cw: 30, ch: 22, size: 14, color: (r, c) => (r === c ? K.e : C.GREY_C) });
          tx(ctx, '= R', 534, 344, { size: 15, color: K.s, align: 'left' });
          tx(ctx, 'columns of S are v_{1}, v_{2}, v_{3}:  a basis onto a basis, so S is invertible', 304, 400, { size: 13.5, color: C.GREY_A });
          tx(ctx, '(S^{-1}TS)u_{k} = S^{-1}Tv_{k} = λ_{k}S^{-1}v_{k} = λ_{k}u_{k} = Ru_{k}', 304, 428, { size: 14.5, color: K.e });
          tx(ctx, 'so R = S^{-1}TS', 304, 456, { size: 15, color: K.s, bold: true });
        });
      });
      // ---- 5D.10
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 594, 50, 342, 422, { title: '5D.10  on F^{4}: other eigenspace sizes', color: K.bad });
        const dR = ['2', '2', '6', '7'], dT = ['2', '6', '6', '7'];
        const M4 = d => d.map((x, r) => d.map((_, c) => (r === c ? x : '0')));
        tx(ctx, 'R', 676, 94, { size: 15, color: K.T });
        tx(ctx, 'T', 856, 94, { size: 15, color: K.T });
        matrix(ctx, 624, 106, M4(dR), { cw: 26, ch: 22, size: 14, color: (r, c) => (r === c ? K.e : C.GREY_C), bg: (r, c) => (r === c && dR[r] === '2' ? K.hi : null) });
        matrix(ctx, 804, 106, M4(dT), { cw: 26, ch: 22, size: 14, color: (r, c) => (r === c ? K.e : C.GREY_C), bg: (r, c) => (r === c && dT[r] === '2' ? K.hi : null) });
        tx(ctx, 'both:  eig = {2, 6, 7}', 765, 214, { size: 14, color: K.e });
        fade(ctx, p.dim, () => {
          tx(ctx, 'E(2, R)', 676, 256, { size: 14.5, color: K.U, align: 'right' });
          slots(ctx, 686, 238, ['x_{1}', 'x_{2}', '0', '0'], { cw: 40, ch: 34, gap: 6, size: 14.5, color: i => (i < 2 ? K.U : C.GREY_D), textColor: i => (i < 2 ? K.v : C.GREY_C) });
          tx(ctx, 'dim 2', 878, 256, { size: 15, color: K.s, align: 'left' });
          tx(ctx, 'E(2, T)', 676, 302, { size: 14.5, color: K.U, align: 'right' });
          slots(ctx, 686, 284, ['x_{1}', '0', '0', '0'], { cw: 40, ch: 34, gap: 6, size: 14.5, color: i => (i < 1 ? K.U : C.GREY_D), textColor: i => (i < 1 ? K.v : C.GREY_C) });
          tx(ctx, 'dim 1', 878, 302, { size: 15, color: K.s, align: 'left' });
          tx(ctx, 'suppose R = S^{-1}TS with S invertible', 765, 344, { size: 14, color: C.GREY_A });
        });
        fade(ctx, p.inv, () => {
          seg(ctx, 616, 414, 696, 380, K.U, { width: 4 });
          tx(ctx, 'E(2, T)', 650, 432, { size: 14, color: K.U });
          poly(ctx, [[810, 372], [920, 372], [898, 424], [788, 424]], K.U, { fa: 0.22, width: 2 });
          tx(ctx, 'E(2, R)', 854, 400, { size: 14, color: K.U });
          bow(ctx, 702, 390, 782, 394, K.T, { bend: -22, width: 2.2 });
          tx(ctx, 'S^{-1}', 742, 366, { size: 15, color: K.T });
          cross(ctx, 742, 400, 9, K.bad);
          tx(ctx, 'a bijection would force dims 1 = 2', 765, 458, { size: 14, color: K.bad, bold: true });
        });
      });
    }, { eA: 1, eB: 0, S: 0, dim: 0, inv: 0 });
    const n = F.note(s, 'Pick eigenbasis u_{1}, u_{2}, u_{3} of R (Ru_{1}=2u_{1}, Ru_{2}=6u_{2}, Ru_{3}=7u_{3}) and v_{1}, v_{2}, v_{3} of T likewise.');
    s.step('5D.9 On F<sup>3</sup>: because 2, 6, 7 are 3 = dim F<sup>3</sup> distinct eigenvalues of both R and T', t => {
      F.say(t, n, 'Pick eigenbasis u_{1}, u_{2}, u_{3} of R (Ru_{1}=2u_{1}, Ru_{2}=6u_{2}, Ru_{3}=7u_{3}) and v_{1}, v_{2}, v_{3} of T likewise.');
    });
    s.step('5D.9 Define S ∈ L(F<sup>3</sup>) via Lemma 3.4 by Su<sub>k</sub> = v<sub>k</sub> (k = 1, 2, 3); S maps a basis onto a basis, so S is invertible.', t => {
      t.to(L, { S: 1 }, { dur: 1.2 });
      F.say(t, n, 'Check on basis: (S^{−1}TS)u_{k} = S^{−1}(Tv_{k}) = S^{−1}(λ_{k} v_{k}) = λ_{k} u_{k} = Ru_{k}.');
    });
    s.step('5D.10 On F<sup>4</sup>, an extra dimension lets geometric multiplicities differ while keeping the eigenvalue set {2, 6, 7}.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      F.say(t, n, 'Define R(x_{1},x_{2},x_{3},x_{4}) = (2x_{1}, 2x_{2}, 6x_{3}, 7x_{4}) and T(x_{1},x_{2},x_{3},x_{4}) = (2x_{1}, 6x_{2}, 6x_{3}, 7x_{4}).');
    });
    s.step('5D.10 Both R and T have exact eigenvalue set {2, 6, 7}, with dim E(2, R) = 2 whereas dim E(2, T) = 1.', t => {
      t.to(L, { dim: 1 }, { dur: 1.1 });
      F.say(t, n, 'Suppose for contradiction R = S^{−1}TS for some invertible S ∈ L(F^{4}).');
    });
    s.step('5D.10 By Ex 5A.13(b), S<sup>−1</sup> maps E(2, T) bijectively (isomorphically) onto E(2, R)', t => {
      t.to(L, { inv: 1 }, { dur: 1.1 });
      F.say(t, n, 'That would force dim E(2, R) = dim E(2, T), contradicting 2 ≠ 1.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 5D.11-5D.12
  (function () {
    if (!document.getElementById('s-5d11-5d12-defective-c3-resolvent')) return;
    const s = new Scene('#s-5d11-5d12-defective-c3-resolvent');
    F.title(s, 'Exercises 5D.11-5D.12: a defective operator on C^{3} with eigenvalues 6, 7, and solving (T - 8I)z = (6, 7, 13)');
    const NX = v => 556 + (v - 4) * 62;              // number line 4..9.5 for 5D.12
    const L = F.layer(s, (ctx, p) => {
      // ---- 5D.11
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 440, 422, { title: '5D.11  T(z_{1}, z_{2}, z_{3}) = (6z_{1} + z_{2}, 6z_{2}, 7z_{3})', color: K.bad });
        tx(ctx, 'M(T) =', 92, 124, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 100, 88, [['6', '1', '0'], ['0', '6', '0'], ['0', '0', '7']], { cw: 32, ch: 26, size: 15, color: (r, c) => (r === c ? K.e : (r === 0 && c === 1 ? K.hi : C.GREY_C)) });
        tx(ctx, 'upper triangular', 148, 186, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'eig(T) = {6, 7}  (5.41)', 148, 208, { size: 14, color: K.e });
        // a real slice of C^3
        const Q = proj3(300, 262, 16);
        [[-1.4, 0, 0], [0, -1.2, 0], [0, 0, -1.2]].forEach(a => seg(ctx, ...Q(0, 0, 0), ...Q(...a), C.GREY_D, { width: 1.2 }));
        seg(ctx, ...Q(-2, 0, 0), ...Q(8.4, 0, 0), K.U, { width: 1.6, dash: [6, 5] });
        seg(ctx, ...Q(0, 0, -1.2), ...Q(0, 0, 9.6), K.U, { width: 1.6, dash: [6, 5] });
        seg(ctx, ...Q(0, -1.2, 0), ...Q(0, 8.4, 0), C.GREY_C, { width: 1.3, dash: [3, 5] });
        vec(ctx, ...Q(0, 0, 0), ...Q(7.2, 0, 0), K.w, { width: 4, head: 10 });
        vec(ctx, ...Q(0, 0, 0), ...Q(0, 0, 8.4), K.w, { width: 4, head: 10 });
        vec(ctx, ...Q(0, 0, 0), ...Q(1.2, 7.2, 0), K.bad, { width: 3.4, head: 10 });
        seg(ctx, ...Q(0, 7.2, 0), ...Q(1.2, 7.2, 0), K.hi, { width: 2, dash: [3, 3] });
        vec(ctx, ...Q(0, 0, 0), ...Q(1.2, 0, 0), K.v, { width: 2.6, head: 7 });
        vec(ctx, ...Q(0, 0, 0), ...Q(0, 1.2, 0), K.v, { width: 2.6, head: 7 });
        vec(ctx, ...Q(0, 0, 0), ...Q(0, 0, 1.2), K.v, { width: 2.6, head: 7 });
        tx(ctx, 'Te_{1} = 6e_{1}', Q(7.2, 0, 0)[0] + 2, Q(7.2, 0, 0)[1] + 18, { size: 14.5, color: K.e });
        tx(ctx, 'Te_{3} = 7e_{3}', Q(0, 0, 8.4)[0] + 10, Q(0, 0, 8.4)[1] + 6, { size: 14.5, color: K.e, align: 'left' });
        tx(ctx, 'Te_{2} = e_{1} + 6e_{2}', Q(1.2, 7.2, 0)[0] - 6, Q(1.2, 7.2, 0)[1] + 22, { size: 14.5, color: K.bad });
        tx(ctx, 'leaves span(e_{2})', Q(1.2, 7.2, 0)[0] - 6, Q(1.2, 7.2, 0)[1] + 42, { size: 13.5, color: K.bad });
        tx(ctx, 'E(6, T) = span(e_{1}),   E(7, T) = span(e_{3})', 244, 380, { size: 14.5, color: K.U });
        // dimension cells
        const bx = 160, by = 404, cw = 52;
        tx(ctx, 'dim C^{3} = 3', bx - 10, by + 15, { size: 14, color: K.s, align: 'right' });
        cell(ctx, bx, by, cw, 30, K.U, 'E(6)', { size: 13 });
        cell(ctx, bx + cw, by, cw, 30, K.U, 'E(7)', { size: 13 });
        fade(ctx, p.gap, () => {
          cell(ctx, bx + 2 * cw, by, cw, 30, K.bad, '?', { fa: 0.08, dash: [4, 3], size: 14, tc: K.bad });
          tx(ctx, '1 + 1 = 2 ≠ 3', bx + 3 * cw + 12, by + 15, { size: 14.5, color: K.bad, align: 'left', bold: true });
          tx(ctx, 'no eigenbasis:  T is not diagonalizable (5.55)', 244, 456, { size: 14, color: K.bad });
        });
      });
      // ---- 5D.12
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 476, 50, 460, 422, { title: '5D.12  any such T solves T(z) = 8z + (6, 7, 13)', color: K.s });
        tx(ctx, 'T(z_{1}, z_{2}, z_{3}) = (6 + 8z_{1}, 7 + 8z_{2}, 13 + 8z_{3})', 706, 96, { size: 15, color: K.T });
        fade(ctx, p.re, () => {
          tx(ctx, '⇔   (T - 8I)z =', 690, 136, { size: 15, color: K.T, align: 'right' });
          slots(ctx, 700, 118, ['6', '7', '13'], { cw: 40, ch: 34, gap: 6, size: 15, color: K.w, textColor: () => K.w });
        });
        // eigenvalues on a number line
        fade(ctx, 0.4 + 0.6 * p.q, () => {
          seg(ctx, NX(4), 214, NX(9.6), 214, C.GREY_B, { width: 1.4 });
          [4, 5, 6, 7, 8, 9].forEach(v => { seg(ctx, NX(v), 209, NX(v), 219, C.GREY_B, { width: 1.2 }); tx(ctx, String(v), NX(v), 233, { size: 13, font: 'sans', color: C.GREY_C }); });
          dot(ctx, NX(6), 214, K.e, 7); dot(ctx, NX(7), 214, K.e, 7);
          tx(ctx, 'eig(T)', NX(6.5), 190, { size: 14, color: K.e });
        });
        fade(ctx, p.q, () => {
          dot(ctx, NX(8), 214, K.e, 7, { hollow: true });
          tx(ctx, '8 ?', NX(8), 190, { size: 14, color: K.e });
          tx(ctx, 'if 8 ∈ eig(T):  6, 7, 8 are 3 = dim C^{3} distinct eigenvalues', 706, 264, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'then T would be diagonalizable (5.58), which it is not', 706, 288, { size: 13.5, color: K.bad });
        });
        fade(ctx, p.sol, () => {
          cross(ctx, NX(8), 214, 9, K.bad);
          tx(ctx, '8 ∉ eig(T),  so T - 8I is invertible, hence surjective (5.7)', 706, 318, { size: 14, color: K.s, bold: true });
          tx(ctx, 'for the 5D.11 operator:  M(T - 8I) z = (6, 7, 13)', 706, 350, { size: 13.5, color: C.GREY_B });
          matrix(ctx, 500, 368, [['-2', '1', '0'], ['0', '-2', '0'], ['0', '0', '-1']], { cw: 34, ch: 26, size: 14.5, color: (r, c) => (r === c ? K.e : C.WHITE) });
          matrix(ctx, 618, 368, [['-19/4'], ['-7/2'], ['-13']], { cw: 58, ch: 26, size: 14.5, color: () => K.v });
          tx(ctx, '=', 694, 408, { size: 17 });
          matrix(ctx, 708, 368, [['6'], ['7'], ['13']], { cw: 40, ch: 26, size: 14.5, color: () => K.w });
          tx(ctx, 'z = (-19/4, -7/2, -13)', 772, 384, { size: 14, color: K.v, align: 'left' });
          tx(ctx, 'Tz = (-32, -21, -91)', 772, 410, { size: 14, color: K.w, align: 'left' });
          tx(ctx, '= (6, 7, 13) + 8z', 772, 436, { size: 14, color: K.s, align: 'left' });
        });
      });
    }, { eA: 1, eB: 0, gap: 0, re: 0, q: 0, sol: 0 });
    const n = F.note(s, 'By 5.41, eig(T) = {6, 7}; E(6, T) = span(e_{1}) (dim 1) and E(7, T) = span(e_{3}) (dim 1).');
    s.step('5D.11 Define T ∈ L(C<sup>3</sup>) by T(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>) = (6z<sub>1</sub> + z<sub>2</sub>, 6z<sub>2</sub>, 7z<sub>3</sub>) (upper-triangular with diagonal 6, 6, 7).', t => {
      F.say(t, n, 'By 5.41, eig(T) = {6, 7}; E(6, T) = span(e_{1}) (dim 1) and E(7, T) = span(e_{3}) (dim 1).');
    });
    s.step('5D.11 Check 5.55(d): dim E(6, T) + dim E(7, T) = 1 + 1 = 2 ≠ 3 = dim C<sup>3</sup>', t => {
      t.to(L, { gap: 1 }, { dur: 1 });
      F.say(t, n, 'Hence T has no diagonal matrix with respect to any basis of C^{3}.');
    });
    s.step('5D.12 Rewrite target equation T(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>) = (6 + 8z<sub>1</sub>, 7 + 8z<sub>2</sub>, 13 + 8z<sub>3</sub>) as:', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.to(L, { re: 1 }, { dur: 1 });
      F.say(t, n, '(T − 8I)(z_{1}, z_{2}, z_{3}) = (6, 7, 13).');
    });
    s.step('5D.12 Could 8 be an eigenvalue of T? Suppose for contradiction 8 were an eigenvalue of T', t => {
      t.to(L, { q: 1 }, { dur: 1.1 });
      F.say(t, n, 'Then T ∈ L(C^{3}) would have dim C^{3} = 3 distinct eigenvalues 6, 7, 8, so T would be diagonalizable (5.58).');
    });
    s.step('5D.12 This contradicts the hypothesis, so 8 is not an eigenvalue of T and T − 8I is surjective (5.7).', t => {
      t.to(L, { sol: 1 }, { dur: 1.2 });
      F.say(t, n, 'Hence exists (unique) z ∈ C^{3} with (T − 8I)z = (6, 7, 13).');
    });
    s.done();
  })();
})();
