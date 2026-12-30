/* Axler, Linear Algebra Done Right 4e, ch07x4 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, matrix, fade, lerp, clamp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, polynomial orange, adjoint maroon, failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, adj: C.MAROON, bad: C.RED, hi: C.YELLOW };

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
  // An arc at (x, y) of radius r from stage angle a0 to a1 (canvas orientation, radians).
  function arcA(ctx, x, y, r, a0, a1, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, Math.min(a0, a1), Math.max(a0, a1));
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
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
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 2.6 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 2.6 });
  }
  // A filled polygon with outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // Graph of f on [a, b] in plane P (clipped to the plane box).
  function curve(ctx, P, f, a, b, color, o = {}) {
    clipP(ctx, P, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.6; ctx.setLineDash(o.dash || []);
      ctx.beginPath();
      const n = o.n ?? 240;
      for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n, X = P.X(x), Y = P.Y(f(x)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.restore();
    });
  }
  // Glow of a line segment (thick, translucent).
  function glow(ctx, x1, y1, x2, y2, color, w = 9) {
    fade(ctx, 0.35, () => seg(ctx, x1, y1, x2, y2, color, { width: w }));
  }
  // Weight of discrete stage k when the continuous stage is st: 1 at st = k, 0 once |st - k| >= 0.45.
  const wk = (st, k) => clamp(1 - Math.abs(st - k) / 0.45);
  // Complex number a + bi as text.
  function cz(a, b) {
    const n = x => String(Math.round(x * 100) / 100);
    if (Math.abs(b) < 1e-9) return n(a);
    const im = Math.abs(b) === 1 ? 'i' : n(Math.abs(b)) + 'i';
    if (Math.abs(a) < 1e-9) return (b < 0 ? '-' : '') + im;
    return n(a) + (b < 0 ? ' - ' : ' + ') + im;
  }
  // Diagonal 3 x 3 cells from a list of strings.
  const diag3 = d => [[d[0], '0', '0'], ['0', d[1], '0'], ['0', '0', d[2]]];

  // ---------------------------------------------------------------- Scene 1: 7B.1-7B.4
  (function () {
    if (!document.getElementById('s-7b1-7b4-complex-normal-eigenvalue-dictionary')) return;
    const s = new Scene('#s-7b1-7b4-complex-normal-eigenvalue-dictionary');
    F.title(s, 'Exercises 7B.1-7B.4: for normal T on a complex space, read each property off the eigenvalues');
    const P = plane({ x: 40, y: 84, w: 420, h: 340, xr: [-2.6, 3], yr: [-2.4, 2.4], ticks: { x: [-2, -1, 1, 2], y: [-2, -1, 1, 2] }, xlab: 'Re', ylab: 'Im' });
    // eigenvalues (re, im) of T in the five stages: general, 7B.1, 7B.2, 7B.3, 7B.4
    const CF = [
      [[2, 1], [-1, 2], [1, -1.5]],
      [[2, 0], [-1, 0], [1, 0]],
      [[1, 1], [1, 1], [1, 1]],
      [[1, 0], [0, 0], [1, 0]],
      [[0, 2], [0, -1], [0, 0.5]]
    ];
    const heads = [
      '7.31: Te_{k} = λ_{k}e_{k},  M(T^{*}) = M(T)^{*}',
      '7B.1  T = T^{*} ⇔ every λ_{k} is real',
      '7B.2  only one eigenvalue λ ⇒ T = λI',
      '7B.3  every λ_{k} ∈ {0, 1} ⇔ T = P_{U}',
      '7B.4  T^{*} = -T ⇔ every Re λ_{k} = 0'
    ];
    const pos = (st, k) => {
      const i = Math.min(3, Math.floor(st)), u = st - i;
      return [lerp(CF[i][k][0], CF[i + 1][k][0], u), lerp(CF[i][k][1], CF[i + 1][k][1], u)];
    };
    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      // ---- left: the complex plane of eigenvalues
      panel(ctx, 24, 50, 452, 422, { title: 'eigenvalues of T (filled) and of T^{*} (hollow) in C', color: K.e });
      P.draw(ctx);
      const A = (x, y) => [P.X(x), P.Y(y)];
      fade(ctx, wk(st, 1) + wk(st, 3), () => glow(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), K.s));
      fade(ctx, wk(st, 1), () => tx(ctx, 'R: conj(λ) = λ', P.x + P.w - 4, P.Y(0) + 30, { size: 14, color: K.s, align: 'right' }));
      fade(ctx, wk(st, 4), () => {
        glow(ctx, P.X(0), P.y, P.X(0), P.y + P.h, K.s);
        tx(ctx, 'iR: conj(λ) = -λ', P.X(0) - 14, P.Y(1.5), { size: 14, color: K.s, align: 'right' });
      });
      for (let k = 0; k < 3; k++) {
        const [a, b] = pos(st, k);
        if (Math.abs(b) > 0.02) seg(ctx, ...A(a, b), ...A(a, -b), K.adj, { width: 1.3, dash: [4, 4] });
        circ(ctx, ...A(a, -b), 7, K.adj, { width: 2.2 });
        dot(ctx, ...A(a, b), K.e, 6);
      }
      // labels of the eigenvalues
      const lab = (k, dx, dy, al) => {
        const [a, b] = pos(st, k);
        tx(ctx, 'λ_{' + (k + 1) + '} = ' + cz(a, b), P.X(a) + dx, P.Y(b) + dy, { size: 14, color: K.e, align: al });
      };
      fade(ctx, wk(st, 0), () => { lab(0, 10, -14, 'left'); lab(1, 10, -14, 'left'); lab(2, 10, 16, 'left'); });
      fade(ctx, wk(st, 1), () => { lab(0, 0, -18, 'center'); lab(1, 0, -18, 'center'); lab(2, 0, -18, 'center'); });
      fade(ctx, wk(st, 2), () => {
        tx(ctx, 'λ_{1} = λ_{2} = λ_{3} = λ = 1 + i', P.X(1) + 12, P.Y(1) - 16, { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'conj(λ) = 1 - i', P.X(1) + 12, P.Y(-1) + 16, { size: 14, color: K.adj, align: 'left' });
        circ(ctx, P.X(1), P.Y(1), 13, K.hi, { width: 2 });
      });
      fade(ctx, wk(st, 3), () => {
        circ(ctx, P.X(1), P.Y(0), 13, K.hi, { width: 2 }); circ(ctx, P.X(0), P.Y(0), 13, K.hi, { width: 2 });
        tx(ctx, 'λ_{1} = λ_{3} = 1', P.X(1) + 6, P.Y(0) - 26, { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'λ_{2} = 0', P.X(0) - 10, P.Y(0) - 26, { size: 14, color: K.e, align: 'right' });
      });
      fade(ctx, wk(st, 4), () => { lab(0, 12, 0, 'left'); lab(1, 12, 0, 'left'); lab(2, 12, 0, 'left'); });
      fade(ctx, wk(st, 0), () => tx(ctx, 'conj(λ_{k}) is the mirror image of λ_{k} in the real axis', 250, 452, { size: 13.5, color: K.adj }));
      fade(ctx, wk(st, 1) + wk(st, 3), () => tx(ctx, 'on the real axis each λ_{k} is its own mirror image', 250, 452, { size: 13.5, color: K.s }));
      fade(ctx, wk(st, 2), () => tx(ctx, 'three equal eigenvalues: one point, so M(T) = λI', 250, 452, { size: 13.5, color: K.e }));
      fade(ctx, wk(st, 4), () => tx(ctx, 'on the imaginary axis the mirror image is the point -λ_{k}', 250, 452, { size: 13.5, color: K.s }));

      // ---- right top: the two diagonal matrices
      panel(ctx, 488, 50, 448, 176, { title: 'matrices in the orthonormal eigenvector basis e_{1}, e_{2}, e_{3}', color: K.T });
      tx(ctx, 'M(T)', 600, 92, { size: 15, color: K.T });
      tx(ctx, 'M(T^{*})', 822, 92, { size: 15, color: K.adj });
      for (let j = 0; j <= 4; j++) {
        fade(ctx, wk(st, j), () => {
          const dT = CF[j].map(([a, b]) => cz(a, b)), dS = CF[j].map(([a, b]) => cz(a, -b));
          const col = (r, c) => (r === c ? K.e : C.GREY_C), colS = (r, c) => (r === c ? K.adj : C.GREY_C);
          matrix(ctx, 504, 108, diag3(dT), { cw: 64, ch: 30, size: 14, color: col });
          matrix(ctx, 726, 108, diag3(dS), { cw: 64, ch: 30, size: 14, color: colS });
          if (j === 1 || j === 3) tx(ctx, '=', 711, 153, { size: 18, color: K.hi });
        });
      }
      fade(ctx, wk(st, 0), () => tx(ctx, 'conjugate transpose of a diagonal matrix: conjugate each entry (7.9)', 712, 212, { size: 13, color: C.GREY_B }));
      fade(ctx, wk(st, 1) + wk(st, 3), () => tx(ctx, 'M(T^{*}) = M(T), so T^{*} = T', 712, 212, { size: 14, color: K.hi }));
      fade(ctx, wk(st, 2), () => tx(ctx, 'M(T) = (1 + i)I, so T = (1 + i)I', 712, 212, { size: 14, color: K.hi }));
      fade(ctx, wk(st, 4), () => tx(ctx, 'M(T^{*}) = -M(T), so T^{*} = -T', 712, 212, { size: 14, color: K.hi }));

      // ---- right bottom: the rule of the current exercise
      panel(ctx, 488, 236, 448, 236, { color: K.hi });
      for (let j = 0; j <= 4; j++) fade(ctx, wk(st, j), () => tx(ctx, heads[j], 712, 258, { size: 14.5, font: 'sans', bold: true, color: K.hi }));
      const x0 = 504, ln = (str, y, o = {}) => tx(ctx, str, x0, y, Object.assign({ size: 14, align: 'left' }, o));
      fade(ctx, wk(st, 0), () => {
        ln('e_{1}, e_{2}, e_{3}: orthonormal eigenvectors of T', 292);
        ln('Te_{k} = λ_{k}e_{k}  and  T^{*}e_{k} = conj(λ_{k})e_{k}', 318, { color: K.adj });
        ln('every operator equation in T, T^{*} becomes', 352);
        ln('three scalar equations in λ_{k}, conj(λ_{k})', 376, { color: K.e });
        dot(ctx, x0 + 8, 418, K.e, 6); tx(ctx, 'λ_{k}: eigenvalue of T', x0 + 22, 418, { size: 13.5, color: K.e, align: 'left' });
        circ(ctx, x0 + 238, 418, 7, K.adj, { width: 2.2 });
        tx(ctx, 'conj(λ_{k}): of T^{*}', x0 + 252, 418, { size: 13.5, color: K.adj, align: 'left' });
      });
      fade(ctx, wk(st, 1), () => {
        ln('M(T) = M(T^{*})  ⇔  λ_{k} = conj(λ_{k}) for all k', 292);
        ln('⇔  every λ_{k} lies on the real axis', 318, { color: K.s });
        ln('here λ = 2, -1, 1: filled and hollow dots coincide', 352, { color: K.e });
        ln('(⇒ also follows from 7.12)', 386, { color: C.GREY_B });
      });
      fade(ctx, wk(st, 2), () => {
        ln('Te_{k} = λe_{k} for every k', 292);
        ln('M(T) = diag(λ, λ, λ) = λI  ⇒  T = λI', 318, { color: K.hi });
        ln('normality is needed: the matrix', 360, { color: K.bad });
        ln('has the single eigenvalue λ', 384, { color: K.bad });
        ln('yet is not λI', 408, { color: K.bad });
        matrix(ctx, 790, 350, [['λ', '1'], ['0', 'λ']], { cw: 44, ch: 32, size: 16, color: (r, c) => (r === 0 && c === 1 ? K.bad : r === c ? K.e : C.GREY_C), bg: (r, c) => (r === 0 && c === 1 ? K.bad : null) });
        tx(ctx, 'not normal', 834, 432, { size: 13.5, color: K.bad });
      });
      fade(ctx, wk(st, 3), () => {
        ln('λ_{k}^{2} = λ_{k},  conj(λ_{k}) = λ_{k}', 292);
        ln('⇒ T^{2} = T  and  T = T^{*}', 316, { color: K.hi });
        ln('so T = P_{U}, U = range T', 340, { color: K.U });
        ln('= span(e_{1}, e_{3})', 364, { color: K.U });
        ln('converse: P_{U}^{2} = P_{U}', 398, { color: C.GREY_B, size: 13.5 });
        ln('⇒ λ^{2} = λ ⇒ λ ∈ {0, 1}', 420, { color: C.GREY_B, size: 13.5 });
        // a real slice span(e_1, e_2): U is the e_1 line
        const Q = plane({ x: 744, y: 284, w: 180, h: 168, xr: [-0.35, 1.65], yr: [-0.35, 1.35], grid: false });
        const B = (x, y) => [Q.X(x), Q.Y(y)];
        seg(ctx, ...B(-0.35, 0), ...B(1.65, 0), K.U, { width: 2.6 });
        seg(ctx, ...B(0, -0.3), ...B(0, 1.3), C.GREY_C, { width: 1.2 });
        tx(ctx, 'U', B(1.58, 0)[0], B(1.58, 0)[1] - 12, { size: 14, color: K.U });
        seg(ctx, ...B(1.2, 0.9), ...B(1.2, 0), C.GREY_B, { width: 1.3, dash: [4, 4] });
        ra(ctx, ...B(1.2, 0), ...B(0, 0), ...B(1.2, 0.9), K.hi, 8);
        vec(ctx, ...B(0, 0), ...B(1.2, 0), K.w, { width: 3.2 });
        vec(ctx, ...B(0, 0), ...B(1.2, 0.9), K.v, { width: 2.6 });
        vec(ctx, ...B(0, 0), ...B(0, 1), K.v, { width: 2.6 });
        vec(ctx, ...B(0, 0), ...B(1, 0), K.v, { width: 2.6 });
        tx(ctx, 'v', B(1.2, 0.9)[0] + 8, B(1.2, 0.9)[1], { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'Tv', B(1.2, 0)[0] + 2, B(1.2, 0)[1] + 16, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'e_{1}', B(0.55, 0)[0], B(0.55, 0)[1] + 16, { size: 14, color: K.v });
        tx(ctx, 'e_{2}', B(0, 1)[0] + 8, B(0, 1)[1] + 4, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'Te_{1} = e_{1},  Te_{2} = 0', 834, 460, { size: 13, color: C.GREY_A });
      });
      fade(ctx, wk(st, 4), () => {
        ln('M(T^{*}) = -M(T)  ⇔  conj(λ_{k}) = -λ_{k} for all k', 292);
        ln('λ = a + bi:  a - bi = -a - bi  ⇔  2a = 0', 318);
        ln('⇔  Re λ_{k} = 0: every λ_{k} purely imaginary', 344, { color: K.s });
        ln('here λ = 2i, -i, 0.5i', 378, { color: K.e });
        ln('self-adjoint: λ_{k} on R;  skew: λ_{k} on iR', 412, { color: K.hi });
      });
    }, { st: 0 });
    const n = F.note(s, 'By Theorem 7.9, M(T) = diag(λ_{1}, …, λ_{n}) and M(T^{∗}) = diag(conj(λ_{1}), …, conj(λ_{n})).');
    s.step('7B.1-7B.4 Master setup (F = C, T normal): by the Complex Spectral Theorem (7.31), pick an ONB e<sub>1</sub>, …, e<sub>n</sub> of V consisting of eigenvectors of T, with Te<sub>k</sub> = λ<sub>k</sub> e<sub>k</sub>.', t => {
      F.say(t, n, 'By Theorem 7.9, M(T) = diag(λ_{1}, …, λ_{n}) and M(T^{∗}) = diag(conj(λ_{1}), …, conj(λ_{n})).');
    });
    s.step('7B.1 T is self-adjoint ⇔ M(T) = M(T<sup>∗</sup>) ⇔ λ<sub>k</sub> = conj(λ<sub>k</sub>) for all k ⇔ every eigenvalue of T is real.', t => {
      t.to(L, { st: 1 }, { dur: 1.4 });
      F.say(t, n, '(Forward direction also follows immediately from Theorem 7.12).');
    });
    s.step('7B.2 If normal T has only one eigenvalue λ, then every diagonal entry λ<sub>k</sub> equals λ, so M(T) = λ I and T = λ I.', t => {
      t.to(L, { st: 2 }, { dur: 1.4 });
      F.say(t, n, '(Fails for non-normal operators like [[λ, 1], [0, λ]]).');
    });
    s.step('7B.3 If eig(T) ⊆ {0, 1}, then λ<sub>k</sub><sup>2</sup> = λ<sub>k</sub> and conj(λ<sub>k</sub>) = λ<sub>k</sub> ⇒ T<sup>2</sup> = T and T = T<sup>∗</sup>, so T is the orthogonal projection P<sub>U</sub> with U = range T.', t => {
      t.to(L, { st: 3 }, { dur: 1.4 });
      F.say(t, n, 'Conversely, if T = P_{U}, then T^{2} = T, so every eigenvalue satisfies λ^{2} = λ, which forces λ ∈ {0, 1}.');
    });
    s.step('7B.4 T is skew (T<sup>∗</sup> = −T) ⇔ M(T<sup>∗</sup>) = −M(T) ⇔ conj(λ<sub>k</sub>) = −λ<sub>k</sub> for all k ⇔ 2 Re(λ<sub>k</sub>) = 0 for all k, so every eigenvalue is purely imaginary.', t => {
      t.to(L, { st: 4 }, { dur: 1.4 });
      F.say(t, n, 'Normal T behaves like its eigenvalues: self-adjoint ⇔ all real, skew ⇔ all purely imaginary.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7B.5-7B.7
  (function () {
    if (!document.getElementById('s-7b5-7b7-nonnormal-counterexamples-and-t9-t8')) return;
    const s = new Scene('#s-7b5-7b7-nonnormal-counterexamples-and-t9-t8');
    F.title(s, 'Exercises 7B.5-7B.7: diagonalizable is not normal, and T^{9} = T^{8} with and without normality');
    const PA = plane({ x: 40, y: 182, w: 284, h: 214, xr: [-0.75, 2.45], yr: [-0.35, 2.45] });
    const PB = plane({ x: 368, y: 84, w: 250, h: 180, xr: [-0.85, 1.2], yr: [-0.34, 0.52], equal: false, grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7B.5
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 316, 422, { title: '7B.5  diagonalizable but not normal', color: K.bad });
        tx(ctx, 'M(T) =', 74, 117, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 82, 80, [['1', '1', '0'], ['0', '2', '0'], ['0', '0', '3']], { cw: 32, ch: 25, size: 15,
          color: (r, c) => (r === c ? K.e : r === 0 && c === 1 ? K.bad : C.GREY_B), bg: (r, c) => (r === 0 && c === 1 ? K.bad : null) });
        tx(ctx, 'eigenvalues 1, 2, 3', 190, 92, { size: 13.5, color: K.e, align: 'left' });
        tx(ctx, 'distinct, so T is', 190, 114, { size: 13.5, align: 'left' });
        tx(ctx, 'diagonalizable (5.58)', 190, 136, { size: 13.5, align: 'left' });
        tx(ctx, 'plane of e_{1}, e_{2} (Te_{3} = 3e_{3})', 182, 172, { size: 13, color: C.GREY_B });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        // eigenvector lines (dimmed in step 2)
        fade(ctx, 1 - 0.65 * p.n5, () => {
          clipP(ctx, PA, () => {
            seg(ctx, ...A(-0.75, 0), ...A(2.45, 0), K.U, { width: 2.4 });
            seg(ctx, ...A(-0.35, -0.35), ...A(2.45, 2.45), K.U, { width: 2.4 });
          });
          arcA(ctx, PA.X(0), PA.Y(0), 34, -Math.PI / 4, 0, K.hi, { width: 2 });
          tx(ctx, '45°, not 90°', A(0.62, 0.2)[0], A(0.62, 0.2)[1], { size: 13.5, color: K.bad, align: 'left' });
          vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3.2 });
          vec(ctx, ...A(0, 0), ...A(1, 1), K.v, { width: 3.2 });
          tx(ctx, '(1, 0): λ = 1', A(1.2, 0)[0], A(1.2, 0)[1] + 15, { size: 13.5, color: K.e, align: 'left' });
          tx(ctx, '(1, 1): λ = 2', A(1.12, 1.02)[0], A(1.12, 1.02)[1] + 6, { size: 13.5, color: K.e, align: 'left' });
        });
        fade(ctx, p.n5, () => {
          clipP(ctx, PA, () => {
            arcA(ctx, PA.X(0), PA.Y(0), Math.sqrt(5) * PA.k, -Math.PI / 2, 0, K.w, { dash: [5, 4] });
            arcA(ctx, PA.X(0), PA.Y(0), 2 * PA.k, -Math.PI / 2, 0, K.adj, { dash: [5, 4] });
          });
          vec(ctx, ...A(0, 0), ...A(0, 2), K.adj, { width: 4.2 });
          vec(ctx, ...A(0, 0), ...A(1, 2), K.w, { width: 3.2 });
          vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 3.2 });
          tx(ctx, 'e_{2}', A(0, 0.55)[0] - 8, A(0, 0.55)[1], { size: 14.5, color: K.v, align: 'right' });
          tx(ctx, 'T^{*}e_{2} = (0, 2)', A(0, 2)[0] - 8, A(0, 2)[1] + 4, { size: 14, color: K.adj, align: 'right' });
          tx(ctx, 'Te_{2} = (1, 2)', A(1, 2)[0] + 8, A(1, 2)[1] - 4, { size: 14, color: K.w, align: 'left' });
          tx(ctx, '√5', A(1.98, 1.04)[0] + 6, A(1.98, 1.04)[1], { size: 13.5, color: K.w, align: 'left' });
        });
        tx(ctx, '⟨(1, 0, 0), (1, 1, 0)⟩ = 1 ≠ 0  (7.22 fails)', 182, 420, { size: 13.5, color: K.bad });
        fade(ctx, 0.25 + 0.75 * p.n5, () => tx(ctx, '‖Te_{2}‖^{2} = 5 ≠ 4 = ‖T^{*}e_{2}‖^{2}  (7.20 fails)', 182, 448, { size: 13.5, color: K.bad, bold: true }));
      });
      // ---- 7B.6
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 348, 50, 288, 422, { title: '7B.6  normal and T^{9} = T^{8}', color: K.s });
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        seg(ctx, PB.x, PB.Y(0), PB.x + PB.w, PB.Y(0), C.GREY_C, { width: 1.3 });
        seg(ctx, PB.X(0), PB.y, PB.X(0), PB.y + PB.h, C.GREY_C, { width: 1.3 });
        curve(ctx, PB, x => Math.pow(x, 8) * (x - 1), -0.85, 1.2, K.p);
        tx(ctx, 'z^{8}(z - 1)', B(0.62, 0.36)[0], B(0.62, 0.36)[1], { size: 14.5, color: K.p, align: 'right' });
        dot(ctx, ...B(0, 0), K.e, 6.5); dot(ctx, ...B(1, 0), K.e, 6.5);
        tx(ctx, '0', B(0, 0)[0] - 8, B(0, 0)[1] + 14, { size: 14, color: K.e, align: 'right' });
        tx(ctx, '1', B(1, 0)[0] + 8, B(1, 0)[1] + 14, { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'λ_{k}^{9} = λ_{k}^{8} ⇒ λ_{k}^{8}(λ_{k} - 1) = 0', 492, 288, { size: 14 });
        tx(ctx, 'zeros in C: only 0 and 1', 492, 312, { size: 14, color: K.e });
        fade(ctx, 0.25 + 0.75 * p.d6, () => {
          const cx = [420, 492, 564], y0 = 338;
          ['λ', 'conj(λ)', 'λ^{2}'].forEach((h, i) => tx(ctx, h, cx[i], y0, { size: 14, color: [K.e, K.adj, K.e][i] }));
          seg(ctx, 386, y0 + 12, 598, y0 + 12, C.GREY_D, { width: 1.2 });
          [0, 1].forEach((v, r) => cx.forEach(x => tx(ctx, String(v), x, y0 + 30 + r * 22, { size: 14.5 })));
          tx(ctx, 'all three columns agree', 492, 412, { size: 13.5, color: K.hi });
          tx(ctx, 'T^{*}e_{k} = conj(λ_{k})e_{k} = Te_{k} ⇒ T = T^{*}', 492, 436, { size: 13.5, color: K.adj });
          tx(ctx, 'T^{2}e_{k} = λ_{k}^{2}e_{k} = Te_{k} ⇒ T^{2} = T', 492, 456, { size: 13.5, color: K.T });
        });
      });
      // ---- 7B.7
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 644, 50, 292, 422, { title: '7B.7  not normal: T^{9} = T^{8}, T^{2} ≠ T', color: K.p });
        const ny = 128, xs = [676, 746, 816, 886], nm = ['e_{1}', 'e_{2}', 'e_{3}', '0'];
        xs.forEach((x, i) => { dot(ctx, x, ny, i < 3 ? K.v : C.GREY_B, 5); tx(ctx, nm[i], x, ny + 18, { size: 14.5, color: i < 3 ? K.v : C.GREY_B }); });
        for (let i = 0; i < 3; i++) bow(ctx, xs[i] + 6, ny - 6, xs[i + 1] - 6, ny - 6, K.T, { bend: -18, label: 'T' });
        bow(ctx, xs[0] + 4, ny + 30, xs[2] - 4, ny + 30, K.bad, { bend: 14, dash: [5, 4], width: 1.8 });
        tx(ctx, 'T^{2}', xs[1] - 30, ny + 44, { size: 14, color: K.bad, align: 'right' });
        tx(ctx, 'T(z_{1}, z_{2}, z_{3}) = (0, z_{1}, z_{2})', 790, 200, { size: 14 });
        tx(ctx, 'M(T) =', 718, 248, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 726, 214, [['0', '0', '0'], ['1', '0', '0'], ['0', '1', '0']], { cw: 28, ch: 23, size: 14, color: (r, c) => (r === c + 1 ? K.T : C.GREY_C) });
        tx(ctx, 'T^{3} = 0, so', 822, 236, { size: 14, color: K.s, align: 'left' });
        tx(ctx, 'T^{9} = 0 = T^{8}', 822, 260, { size: 14, color: K.s, align: 'left' });
        tx(ctx, 'T^{2}e_{1} = e_{3} ≠ e_{2} = Te_{1}', 790, 300, { size: 14, color: K.bad });
        fade(ctx, 0.25 + 0.75 * p.eC, () => {
          const y2 = 368, x2 = [716, 790, 864];
          x2.forEach((x, i) => { dot(ctx, x, y2, i < 2 ? K.v : C.GREY_B, 5); tx(ctx, ['(1, 0)', '(0, 1)', '0'][i], x, y2 + 18, { size: 13.5, color: i < 2 ? K.v : C.GREY_B }); });
          for (let i = 0; i < 2; i++) bow(ctx, x2[i] + 6, y2 - 6, x2[i + 1] - 6, y2 - 6, K.T, { bend: -16, label: 'T' });
          tx(ctx, 'on C^{2}: T^{2} = 0', 790, 408, { size: 13.5, color: K.s });
          tx(ctx, 'T(1, 0) = (0, 1) ≠ 0 = T^{2}(1, 0)', 790, 432, { size: 13.5, color: K.bad });
          tx(ctx, '‖Te_{1}‖ = 1 ≠ 0 = ‖T^{*}e_{1}‖: not normal', 790, 458, { size: 13.5, color: K.adj });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, n5: 0, d6: 0 });
    const n = F.note(s, 'Upper-triangular with 3 distinct diagonal entries 1, 2, 3 ⇒ 3 distinct eigenvalues ⇒ T is diagonalizable (5.58).');
    s.step('7B.5 The statement is false: on C<sup>3</sup> (standard ONB), let M(T) = [[1, 1, 0], [0, 2, 0], [0, 0, 3]].', t => {
      F.say(t, n, 'Upper-triangular with 3 distinct diagonal entries 1, 2, 3 ⇒ 3 distinct eigenvalues ⇒ T is diagonalizable (5.58).');
    });
    s.step('7B.5 Yet ‖Te<sub>2</sub>‖<sup>2</sup> = ‖(1, 2, 0)‖<sup>2</sup> = 5 ≠ 4 = ‖(0, 2, 0)‖<sup>2</sup> = ‖T<sup>∗</sup> e<sub>2</sub>‖<sup>2</sup>, so T is not normal (7.20).', t => {
      t.to(L, { n5: 1 }, { dur: 1.3 });
      F.say(t, n, '(Equivalently, eigenvectors (1,0,0) and (1,1,0) for distinct eigenvalues 1 and 2 are not orthogonal, 7.22.)');
    });
    s.step('7B.6 On complex V, pick an ONB e<sub>1</sub>, …, e<sub>n</sub> of eigenvectors of normal T (7.31) with Te<sub>k</sub> = λ<sub>k</sub> e<sub>k</sub>.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      F.say(t, n, 'T^{9} = T^{8} ⇒ λ_{k}^{9} e_{k} = λ_{k}^{8} e_{k} ⇒ λ_{k}^{8} (λ_{k} − 1) = 0 ⇒ each λ_{k} is 0 or 1.');
    });
    s.step('7B.6 Since every λ<sub>k</sub> ∈ {0, 1} satisfies conj(λ<sub>k</sub>) = λ<sub>k</sub> and λ<sub>k</sub><sup>2</sup> = λ<sub>k</sub>:', t => {
      t.to(L, { d6: 1 }, { dur: 1.2 });
      F.say(t, n, 'T^{∗} e_{k} = conj(λ_{k})e_{k} = λ_{k} e_{k} = Te_{k} (so T = T^{∗}) and T^{2} e_{k} = λ_{k}^{2} e_{k} = Te_{k} (so T^{2} = T).');
    });
    s.step('7B.7 Without normality, define T ∈ L(C<sup>3</sup>) by T(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>) = (0, z<sub>1</sub>, z<sub>2</sub>) (or its 2x2 version on C<sup>2</sup>); then T<sup>3</sup> = 0, so T<sup>9</sup> = 0 = T<sup>8</sup>, yet T<sup>2</sup> ≠ T.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 1.2 });
      F.say(t, n, 'On C^{2}, T(z_{1}, z_{2}) = (0, z_{1}) has T^{2} = 0, so T^{9} = 0 = T^{8}, while T(1, 0) = (0, 1) ≠ 0 = T^{2}(1, 0).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7B.8-7B.9
  (function () {
    if (!document.getElementById('s-7b8-7b9-shared-eigvecs-and-lagrange-poly')) return;
    const s = new Scene('#s-7b8-7b9-shared-eigvecs-and-lagrange-poly');
    F.title(s, 'Exercises 7B.8-7B.9: normal means shared eigenvectors with T^{*}, and T^{*} is a polynomial in T');
    // oblique 3D view: a along e_1 (up), b along f_2 (right), c along f_3 (depth)
    const O = [236, 300], sc = 68;
    const D = (a, b, c) => [O[0] + sc * (b + 0.62 * c), O[1] - sc * (a + 0.36 * c)];
    const PZ = plane({ x: 514, y: 84, w: 210, h: 210, xr: [-1.5, 1.5], yr: [-1.5, 1.5], grid: false, xlab: 'Re', ylab: 'Im' });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7B.8
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 452, 422, { title: '7B.8  eigenvectors of T are eigenvectors of T^{*}', color: K.U });
        tx(ctx, 'base case n = 1: T = cI is normal', 40, 98, { size: 13.5, color: C.GREY_B, align: 'left' });
        tx(ctx, 'drawn as a real slice: λ = 2 = conj(λ)', 460, 98, { size: 13, color: C.GREY_B, align: 'right' });
        // the plane U-perp
        const cr = [D(0, -1.7, -1.45), D(0, 1.7, -1.45), D(0, 1.7, 1.45), D(0, -1.7, 1.45)];
        fade(ctx, 0.35 + 0.65 * p.pl, () => poly(ctx, cr, K.U, { fa: 0.08 + 0.1 * p.pl, width: 1.6 }));
        fade(ctx, p.pl, () => tx(ctx, 'U^{⊥} = span(f_{2}, f_{3})', D(0, 1.7, 1.45)[0] - 4, D(0, 1.7, 1.45)[1] - 14, { size: 14, color: K.U, align: 'right' }));
        // the line U
        seg(ctx, ...D(-1.4, 0, 0), ...D(0, 0, 0), K.U, { width: 1.6, dash: [5, 4] });
        seg(ctx, ...D(0, 0, 0), ...D(2.55, 0, 0), K.U, { width: 1.6 + 2.2 * p.ln });
        fade(ctx, p.ln, () => tx(ctx, 'U = span(e_{1})', D(2.55, 0, 0)[0] + 10, D(2.55, 0, 0)[1] + 4, { size: 14, color: K.U, align: 'left' }));
        fade(ctx, p.pl, () => ra(ctx, ...D(0, 0, 0), ...D(1, 0, 0), ...D(0, 1, 0), K.hi, 11));
        // e_1, Te_1, T^*e_1 along U
        const [ox, oy] = D(0, 0, 0), [tx2, ty2] = D(2, 0, 0);
        vec(ctx, ox + 6, oy, tx2 + 6, ty2, K.w, { width: 3 });
        vec(ctx, ox - 6, oy, tx2 - 6, ty2, K.adj, { width: 3, dash: [6, 4] });
        vec(ctx, ...D(0, 0, 0), ...D(1, 0, 0), K.v, { width: 4 });
        tx(ctx, 'e_{1}', D(0.6, 0, 0)[0] + 14, D(0.6, 0, 0)[1], { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'Te_{1} = λe_{1}', tx2 + 14, ty2 + 2, { size: 14.5, color: K.w, align: 'left' });
        tx(ctx, 'T^{*}e_{1} = conj(λ)e_{1}', tx2 - 14, ty2 + 2, { size: 14.5, color: K.adj, align: 'right' });
        // w, Tw, T^*w inside U-perp
        fade(ctx, p.pl, () => {
          vec(ctx, ...D(0, 0, 0), ...D(0, 1, 1), K.w, { width: 3 });
          vec(ctx, ...D(0, 0, 0), ...D(0, 1, -1), K.adj, { width: 3, dash: [6, 4] });
          vec(ctx, ...D(0, 0, 0), ...D(0, 1, 0), K.v, { width: 3.4 });
          tx(ctx, 'w', D(0, 1, 0)[0] + 6, D(0, 1, 0)[1] + 12, { size: 15, color: K.v, align: 'left' });
          tx(ctx, 'Tw', D(0, 1, 1)[0] + 8, D(0, 1, 1)[1] - 4, { size: 14.5, color: K.w, align: 'left' });
          tx(ctx, 'T^{*}w', D(0, 1, -1)[0] + 8, D(0, 1, -1)[1] + 8, { size: 14.5, color: K.adj, align: 'left' });
        });
        // the three facts
        const fy = [404, 428, 452];
        const facts = [
          ['(⇒) 7.21(e): Tv = λv ⇒ T^{*}v = conj(λ)v', 1],
          ['μ = ⟨T^{*}e_{1}, e_{1}⟩ = ⟨e_{1}, Te_{1}⟩ = conj(λ)', p.ln],
          ['7A.4: U^{⊥} invariant under T, T^{*}; dim U^{⊥} = n - 1', p.pl]
        ];
        facts.forEach(([str, a], i) => fade(ctx, 0.22 + 0.78 * a, () => tx(ctx, str, 250, fy[i], { size: 14, color: i === p.cur ? K.hi : C.GREY_A })));
      });
      // ---- 7B.9
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 486, 50, 450, 422, { title: '7B.9  T normal ⇔ T^{*} = p(T) for a polynomial p', color: K.p });
        PZ.draw(ctx);
        circ(ctx, PZ.X(0), PZ.Y(0), PZ.k, C.GREY_C, { dash: [4, 4], width: 1.2 });
        const Z = (x, y) => [PZ.X(x), PZ.Y(y)];
        fade(ctx, p.lg, () => bow(ctx, PZ.X(0) + 8, PZ.Y(1) + 4, PZ.X(0) + 8, PZ.Y(-1) - 4, K.p, { bend: -30, label: 'p' }));
        [[1, 0], [0, 1], [-1, 0]].forEach(([a, b]) => { circ(ctx, ...Z(a, -b), 8, K.adj, { width: 2.2 }); dot(ctx, ...Z(a, b), K.e, 6); });
        tx(ctx, 'μ_{1} = 1', Z(1, 0)[0] + 4, Z(1, 0)[1] + 26, { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'μ_{2} = i', Z(0, 1)[0] - 10, Z(0, 1)[1] - 10, { size: 14, color: K.e, align: 'right' });
        tx(ctx, 'μ_{3} = -1', Z(-1, 0)[0] - 4, Z(-1, 0)[1] + 26, { size: 14, color: K.e, align: 'right' });
        tx(ctx, 'conj(μ_{2}) = -i', Z(0, -1)[0] - 10, Z(0, -1)[1] + 12, { size: 14, color: K.adj, align: 'right' });
        tx(ctx, 'M(T) = diag(1, i, -1)', 824, 104, { size: 14, color: K.T });
        tx(ctx, 'M(T^{*}) = diag(1, -i, -1)', 824, 128, { size: 14, color: K.adj });
        fade(ctx, 0.2 + 0.8 * p.lg, () => {
          tx(ctx, 'p(z) = -i + z + iz^{2}', 824, 172, { size: 15, color: K.p, bold: true });
          tx(ctx, 'p(1) = -i + 1 + i = 1', 824, 202, { size: 14 });
          tx(ctx, 'p(i) = -i + i - i = -i', 824, 226, { size: 14 });
          tx(ctx, 'p(-1) = -i - 1 + i = -1', 824, 250, { size: 14 });
          tx(ctx, 'p(μ_{j}) = conj(μ_{j}) for each j', 824, 280, { size: 14, color: K.hi });
        });
        fade(ctx, 0.25 + 0.75 * p.cm, () => {
          tx(ctx, '(⇐)  if T^{*} = p(T), then', 710, 330, { size: 14.5 });
          tx(ctx, 'TT^{*} = Tp(T) = p(T)T = T^{*}T', 710, 356, { size: 15, color: K.T, bold: true });
          tx(ctx, 'T commutes with every polynomial in T', 710, 380, { size: 13.5, color: C.GREY_B });
        });
        fade(ctx, 0.25 + 0.75 * p.lg, () => {
          tx(ctx, '(⇒)  p(T)e_{k} = p(λ_{k})e_{k} = conj(λ_{k})e_{k} = T^{*}e_{k}', 710, 416, { size: 14 });
          tx(ctx, 'p(T) = diag(p(1), p(i), p(-1)) = diag(1, -i, -1) = M(T^{*})', 710, 446, { size: 13.5, color: K.hi });
        });
      });
    }, { eA: 1, eB: 0, ln: 0, pl: 0, cm: 0, lg: 0, cur: 0 });
    const n = F.note(s, '7B.8 (⇐) Induct on n = dim V ≥ 1 (base case n = 1: every operator is cI, which is normal).');
    s.step('7B.8 (⇒) If T is normal, Theorem 7.21(e) says Tv = λ v ⇒ T<sup>∗</sup> v = conj(λ) v, so every eigenvector of T is an eigenvector of T<sup>∗</sup>.', t => {
      F.say(t, n, '7B.8 (⇐) Induct on n = dim V ≥ 1 (base case n = 1: every operator is cI, which is normal).');
    });
    s.step('7B.8 For n ≥ 2 over C, T has a unit eigenvector e<sub>1</sub> (5.19), say Te<sub>1</sub> = λ e<sub>1</sub>; by hypothesis T<sup>∗</sup> e<sub>1</sub> = μ e<sub>1</sub> for some μ, so U = span(e<sub>1</sub>) is invariant under T and T<sup>∗</sup>.', t => {
      t.set(L, { cur: 1 });
      t.to(L, { ln: 1 }, { dur: 1.2 });
      F.say(t, n, 'Check μ: μ = ⟨μ e_{1}, e_{1}⟩ = ⟨T^{∗} e_{1}, e_{1}⟩ = ⟨e_{1}, Te_{1}⟩ = conj(λ), so T^{∗} e_{1} = conj(λ) e_{1}.');
    });
    s.step('7B.8 By Ex 7A.4, U<sup>⊥</sup> is also invariant under both T<sup>∗</sup> and (T<sup>∗</sup>)<sup>∗</sup> = T, with (T|<sub>U<sup>⊥</sup></sub>)<sup>∗</sup> = (T<sup>∗</sup>)|<sub>U<sup>⊥</sup></sub>.', t => {
      t.set(L, { cur: 2 });
      t.to(L, { pl: 1 }, { dur: 1.3 });
      F.say(t, n, 'Every eigenvector of T|_{U⊥} is an eigenvector of T, then of T^{∗}, then of (T|_{U⊥})^{∗}.');
    });
    s.step('7B.9 (⇐) If T<sup>∗</sup> = p(T) for some polynomial p, then T T<sup>∗</sup> = T p(T) = p(T) T = T<sup>∗</sup> T (since T commutes with every polynomial in T), so T is normal.', t => {
      t.to(L, { eA: 0, eB: 1, cm: 1 }, { dur: 1.1 });
      F.say(t, n, '7B.9 (⇒) Suppose T is normal on complex V; pick ONB e_{1}, …, e_{n} with Te_{k} = λ_{k} e_{k} (7.31).');
    });
    s.step('7B.9 Let μ<sub>1</sub>, …, μ<sub>m</sub> be the distinct values among λ<sub>1</sub>, …, λ<sub>n</sub>, and set the Lagrange polynomial p(z) = Σ<sub>j</sub> conj(μ<sub>j</sub>) Π<sub>r≠j</sub> (z − μ<sub>r</sub>)/(μ<sub>j</sub> − μ<sub>r</sub>).', t => {
      t.to(L, { lg: 1 }, { dur: 1.4 });
      F.say(t, n, 'Then p(μ_{j}) = conj(μ_{j}) for each j, so p(T)e_{k} = p(λ_{k})e_{k} = conj(λ_{k})e_{k} = T^{∗} e_{k}, giving p(T) = T^{∗}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7B.10-7B.11
  (function () {
    if (!document.getElementById('s-7b10-7b11-operator-square-and-cube-roots')) return;
    const s = new Scene('#s-7b10-7b11-operator-square-and-cube-roots');
    F.title(s, 'Exercises 7B.10-7B.11: take roots eigenvalue by eigenvalue in an orthonormal eigenvector basis');
    const PL = plane({ x: 40, y: 80, w: 420, h: 262, xr: [-4.6, 3.6], yr: [-2.5, 4.5], ticks: { x: [-2, 2], y: [4] }, xlab: 'Re', ylab: 'Im' });
    const PR = plane({ x: 516, y: 84, w: 392, h: 262, xr: [-2.6, 2.6], yr: [-10.5, 10.5], equal: false, grid: false });
    const lam = [[-4, 0], [3, 4], [0, -2]], mu = [[0, 2], [2, 1], [1, -1]];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7B.10
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 452, 422, { title: '7B.10  a square root of a normal T on complex V', color: K.e });
        PL.draw(ctx);
        const A = (x, y) => [PL.X(x), PL.Y(y)];
        // modulus and angle of lambda_2 = 3 + 4i and of its root 2 + i
        clipP(ctx, PL, () => circ(ctx, PL.X(0), PL.Y(0), 5 * PL.k, C.GREY_C, { dash: [4, 5], width: 1.1 }));
        seg(ctx, ...A(0, 0), ...A(3, 4), K.e, { width: 1.2, dash: [4, 4] });
        arcA(ctx, PL.X(0), PL.Y(0), 30, -Math.atan2(4, 3), 0, K.e, { width: 1.8 });
        tx(ctx, 'θ', PL.X(0) + 38, PL.Y(0) - 14, { size: 14, color: K.e });
        fade(ctx, p.rt, () => {
          seg(ctx, ...A(0, 0), ...A(2, 1), K.s, { width: 1.2, dash: [4, 4] });
          arcA(ctx, PL.X(0), PL.Y(0), 58, -Math.atan2(1, 2), 0, K.s, { width: 1.8 });
          tx(ctx, 'θ/2', PL.X(0) + 66, PL.Y(0) - 10, { size: 13.5, color: K.s, align: 'left' });
          for (let k = 0; k < 3; k++) bow(ctx, ...A(...lam[k]), ...A(...mu[k]), K.s, { bend: [-26, 22, 20][k], dash: [5, 4], width: 1.6, head: 8 });
        });
        lam.forEach(([a, b], k) => dot(ctx, ...A(a, b), K.e, 6.5));
        tx(ctx, 'λ_{1} = -4', A(-4, 0)[0] + 4, A(-4, 0)[1] - 18, { size: 14, color: K.e });
        tx(ctx, 'λ_{2} = 3 + 4i', A(3, 4)[0] - 10, A(3, 4)[1] + 2, { size: 14, color: K.e, align: 'right' });
        tx(ctx, 'λ_{3} = -2i', A(0, -2)[0] - 10, A(0, -2)[1] + 2, { size: 14, color: K.e, align: 'right' });
        tx(ctx, '|λ_{2}| = 5', A(-3.4, 3.7)[0], A(-3.4, 3.7)[1], { size: 13, color: C.GREY_B });
        fade(ctx, p.rt, () => {
          mu.forEach(([a, b]) => dot(ctx, ...A(a, b), K.s, 6.5));
          tx(ctx, 'μ_{1} = 2i', A(0, 2)[0] - 10, A(0, 2)[1] - 2, { size: 14, color: K.s, align: 'right' });
          tx(ctx, 'μ_{2} = 2 + i', A(2, 1)[0] + 10, A(2, 1)[1] + 10, { size: 14, color: K.s, align: 'left' });
          tx(ctx, 'μ_{3} = 1 - i', A(1, -1)[0] + 10, A(1, -1)[1] + 4, { size: 14, color: K.s, align: 'left' });
        });
        tx(ctx, 'λ = re^{iθ}  ⇒  μ = √r e^{iθ/2},  μ^{2} = λ', 250, 362, { size: 14.5, color: K.s });
        tx(ctx, 'M(T) = diag(-4, 3 + 4i, -2i)', 250, 390, { size: 14, color: K.e });
        fade(ctx, 0.2 + 0.8 * p.rt, () => {
          tx(ctx, 'Se_{k} = μ_{k}e_{k}:  M(S) = diag(2i, 2 + i, 1 - i)', 250, 416, { size: 14, color: K.s });
          tx(ctx, 'M(S)^{2} = diag((2i)^{2}, (2 + i)^{2}, (1 - i)^{2})', 250, 440, { size: 13.5 });
          tx(ctx, '= diag(-4, 3 + 4i, -2i) = M(T),  so S^{2} = T', 250, 462, { size: 13.5, color: K.hi });
        });
      });
      // ---- 7B.11
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 486, 50, 450, 422, { title: '7B.11  a cube root of a self-adjoint T (F = R or C)', color: K.T });
        const B = (x, y) => [PR.X(x), PR.Y(y)];
        seg(ctx, PR.x, PR.Y(0), PR.x + PR.w, PR.Y(0), C.GREY_C, { width: 1.3 });
        seg(ctx, PR.X(0), PR.y, PR.X(0), PR.y + PR.h, C.GREY_C, { width: 1.3 });
        tx(ctx, 't', PR.x + PR.w + 6, PR.Y(0) - 12, { size: 14, color: C.GREY_B, align: 'right' });
        [-2, -1, 1, 2].forEach(v => { seg(ctx, PR.X(v), PR.Y(0) - 4, PR.X(v), PR.Y(0) + 4, C.GREY_C, { width: 1.2 }); });
        fade(ctx, p.cb, () => {
          curve(ctx, PR, x => x * x, -2.6, 2.6, K.bad, { width: 1.8, dash: [6, 5] });
          tx(ctx, 't^{2} ≥ 0', B(-2.25, 7.4)[0] + 2, B(-2.25, 7.4)[1], { size: 14, color: K.bad, align: 'right' });
          tx(ctx, 't^{2} = -8: no real t', B(-0.95, -8)[0] - 16, B(-0.95, -8)[1] + 20, { size: 13.5, color: K.bad, align: 'right' });
          curve(ctx, PR, x => x * x * x, -2.6, 2.6, K.p, { width: 2.8 });
          tx(ctx, 't^{3}', B(2.1, 9.8)[0] + 8, B(2.1, 9.8)[1] + 6, { size: 15, color: K.p, align: 'left' });
        });
        const ls = [-8, 1, 8], cs = [-2, 1, 2];
        ls.forEach((l, k) => {
          fade(ctx, p.cb, () => {
            seg(ctx, PR.X(0), PR.Y(l), PR.X(cs[k]), PR.Y(l), K.e, { width: 1.2, dash: [4, 4] });
            seg(ctx, PR.X(cs[k]), PR.Y(l), PR.X(cs[k]), PR.Y(0), K.s, { width: 1.2, dash: [4, 4] });
            dot(ctx, PR.X(cs[k]), PR.Y(0), K.s, 6);
            tx(ctx, String(cs[k]), PR.X(cs[k]) + (k === 0 ? -6 : 6), PR.Y(0) + (l > 0 ? 14 : -14), { size: 14, color: K.s, align: k === 0 ? 'right' : 'left' });
          });
          dot(ctx, PR.X(0), PR.Y(l), K.e, 6.5);
          tx(ctx, 'λ = ' + l, PR.X(0) + (l > 0 ? -10 : 10), PR.Y(l), { size: 14, color: K.e, align: l > 0 ? 'right' : 'left' });
        });
        tx(ctx, 'T = T^{*} ⇒ ONB e_{k}, Te_{k} = λ_{k}e_{k}, λ_{k} ∈ R', 711, 368, { size: 14 });
        tx(ctx, 'example: M(T) = diag(-8, 1, 8)', 711, 392, { size: 14, color: K.e });
        fade(ctx, 0.2 + 0.8 * p.cb, () => tx(ctx, 'c_{k}^{3} = λ_{k}:  c = -2, 1, 2 (t^{3} maps R onto R)', 711, 418, { size: 14, color: K.s }));
        fade(ctx, 0.2 + 0.8 * p.sd, () => {
          tx(ctx, 'Se_{k} = c_{k}e_{k}:  M(S) = diag(-2, 1, 2),  S = S^{*}', 711, 442, { size: 14, color: K.s });
          tx(ctx, 'M(S)^{3} = diag(-8, 1, 8) = M(T),  so S^{3} = T', 711, 464, { size: 14, color: K.hi });
        });
      });
    }, { eA: 1, eB: 0, rt: 0, cb: 0, sd: 0 });
    const n = F.note(s, 'Every complex number λ_{k} = r_{k} e^{i θk} (r_{k} ≥ 0) has a complex square root μ_{k} = √(r_{k}) e^{i θk/2}.');
    s.step('7B.10 Given normal T on complex V, the Complex Spectral Theorem (7.31) gives an ONB e<sub>1</sub>, …, e<sub>n</sub> of eigenvectors of T with Te<sub>k</sub> = λ<sub>k</sub> e<sub>k</sub>.', t => {
      F.say(t, n, 'Every complex number λ_{k} = r_{k} e^{i θk} (r_{k} ≥ 0) has a complex square root μ_{k} = √(r_{k}) e^{i θk/2}.');
    });
    s.step('7B.10 By the Linear Map Lemma (3.4), define S ∈ L(V) on the basis e<sub>1</sub>, …, e<sub>n</sub> by Se<sub>k</sub> = μ<sub>k</sub> e<sub>k</sub>, where μ<sub>k</sub><sup>2</sup> = λ<sub>k</sub>.', t => {
      t.to(L, { rt: 1 }, { dur: 1.4 });
      F.say(t, n, 'Then S^{2} e_{k} = S(μ_{k} e_{k}) = μ_{k}^{2} e_{k} = λ_{k} e_{k} = Te_{k} for all k = 1, …, n, so S^{2} = T.');
    });
    s.step('7B.11 Now let T ∈ L(V) be self-adjoint over F = R or F = C:', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      F.say(t, n, 'By 7.29 (if F = R) or by 7.31 and 7.12 (if F = C), there is an ONB e_{k} with Te_{k} = λ_{k} e_{k} and λ_{k} ∈ R.');
    });
    s.step('7B.11 The key difference between cube roots and square roots over R: every real number λ<sub>k</sub>, including a negative one, has a real cube root c<sub>k</sub> with c<sub>k</sub><sup>3</sup> = λ<sub>k</sub>.', t => {
      t.to(L, { cb: 1 }, { dur: 1.4 });
      F.say(t, n, '(Note R ⊆ F regardless of whether F = R or F = C).');
    });
    s.step('7B.11 Define S ∈ L(V) by Se<sub>k</sub> = c<sub>k</sub> e<sub>k</sub> (3.4):', t => {
      t.to(L, { sd: 1 }, { dur: 1 });
      F.say(t, n, 'Then S^{3} e_{k} = c_{k}^{3} e_{k} = λ_{k} e_{k} = Te_{k} for all k = 1, …, n ⇒ S^{3} = T (in fact S is self-adjoint).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7B.12-7B.13
  (function () {
    if (!document.getElementById('s-7b12-7b13-fuglede-and-commuting-schur-proof')) return;
    const s = new Scene('#s-7b12-7b13-fuglede-and-commuting-schur-proof');
    F.title(s, "Exercises 7B.12-7B.13: Fuglede's theorem, and the spectral theorem from Schur for {T, T^{*}}");
    const PQ = plane({ x: 338, y: 300, w: 124, h: 150, xr: [-0.7, 2.5], yr: [-1.45, 1.45], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7B.12
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 452, 422, { title: "7B.12  Fuglede: ST = TS ⇒ ST^{*} = T^{*}S", color: K.p });
        const blk = (r, c) => (r < 2 && c < 2) || (r === 2 && c === 2);
        tx(ctx, 'M(T)', 96, 92, { size: 15, color: K.T });
        tx(ctx, 'M(S)', 250, 92, { size: 15, color: K.T });
        tx(ctx, 'M(T^{*})', 404, 92, { size: 15, color: K.adj });
        matrix(ctx, 42, 106, diag3(['i', 'i', '2']), { cw: 36, ch: 28, size: 15, color: (r, c) => (r === c ? K.e : C.GREY_C) });
        matrix(ctx, 196, 106, [['1', '2', '0'], ['3', '4', '0'], ['0', '0', '5']], { cw: 36, ch: 28, size: 15,
          color: (r, c) => (blk(r, c) ? C.WHITE : C.GREY_C), bg: (r, c) => (blk(r, c) ? K.U : null) });
        matrix(ctx, 350, 106, diag3(['-i', '-i', '2']), { cw: 36, ch: 28, size: 15, color: (r, c) => (r === c ? K.adj : C.GREY_C) });
        tx(ctx, 'E(i, T) = span(e_{1}, e_{2}),  E(2, T) = span(e_{3})', 250, 214, { size: 14, color: K.U });
        tx(ctx, 'S maps each eigenspace into itself: ST = TS', 250, 238, { size: 14 });
        tx(ctx, 'by 7B.9:  T^{*} = p(T) with', 40, 276, { size: 14, align: 'left' });
        tx(ctx, 'p(z) = (4 - 8i)/5 + (3 + 4i)z/5', 40, 300, { size: 14.5, color: K.p, align: 'left' });
        tx(ctx, 'p(i) = (4 - 8i - 4 + 3i)/5 = -i', 40, 324, { size: 14, align: 'left' });
        tx(ctx, 'p(2) = (4 - 8i + 6 + 8i)/5 = 2', 40, 348, { size: 14, align: 'left' });
        // p sends the eigenvalues of T to their conjugates
        const Q = (x, y) => [PQ.X(x), PQ.Y(y)];
        seg(ctx, PQ.x, PQ.Y(0), PQ.x + PQ.w, PQ.Y(0), C.GREY_C, { width: 1.2 });
        seg(ctx, PQ.X(0), PQ.y, PQ.X(0), PQ.y + PQ.h, C.GREY_C, { width: 1.2 });
        bow(ctx, PQ.X(0) + 7, PQ.Y(1) + 4, PQ.X(0) + 7, PQ.Y(-1) - 4, K.p, { bend: -30, label: 'p' });
        circ(ctx, ...Q(0, -1), 7, K.adj, { width: 2.2 }); circ(ctx, ...Q(2, 0), 9, K.adj, { width: 2.2 });
        dot(ctx, ...Q(0, 1), K.e, 6); dot(ctx, ...Q(2, 0), K.e, 6);
        tx(ctx, 'i', Q(0, 1)[0] - 10, Q(0, 1)[1], { size: 14, color: K.e, align: 'right' });
        tx(ctx, '-i', Q(0, -1)[0] - 10, Q(0, -1)[1], { size: 14, color: K.adj, align: 'right' });
        tx(ctx, '2', Q(2, 0)[0], Q(2, 0)[1] - 18, { size: 14, color: K.e });
        fade(ctx, 0.2 + 0.8 * p.d2, () => {
          tx(ctx, 'ST^{k} = T^{k}S for all k ≥ 0', 40, 386, { size: 14, color: K.T, align: 'left' });
          tx(ctx, '⇒ S p(T) = p(T) S ⇒ ST^{*} = T^{*}S', 40, 410, { size: 14.5, color: K.hi, align: 'left', bold: true });
          tx(ctx, 'check: M(T^{*}) is (-i)I on span(e_{1}, e_{2}) and 2I on span(e_{3}),', 40, 438, { size: 13, color: C.GREY_B, align: 'left' });
          tx(ctx, 'so the block matrix M(S) commutes with it too', 40, 458, { size: 13, color: C.GREY_B, align: 'left' });
        });
      });
      // ---- 7B.13
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 486, 50, 450, 422, { title: '7B.13  Schur for {T, T^{*}} ⇒ M(T) is diagonal', color: K.v });
        const up = [['a_{11}', 'a_{12}', 'a_{13}'], ['0', 'a_{22}', 'a_{23}'], ['0', '0', 'a_{33}']];
        const upB = [['b_{11}', 'b_{12}', 'b_{13}'], ['0', 'b_{22}', 'b_{23}'], ['0', '0', 'b_{33}']];
        const lo = [['a_{11}^{*}', '0', '0'], ['a_{12}^{*}', 'a_{22}^{*}', '0'], ['a_{13}^{*}', 'a_{23}^{*}', 'a_{33}^{*}']];
        const cw = 46, ch = 30;
        tx(ctx, 'E = {T, T^{*}}:  TT^{*} = T^{*}T  (7.18)', 711, 96, { size: 14.5, color: p.cur === 0 ? K.hi : C.GREY_A });
        fade(ctx, 0.3 + 0.7 * p.s4, () => {
          tx(ctx, 'A = M(T)', 574, 124, { size: 15, color: K.T });
          tx(ctx, 'B = M(T^{*})', 818, 124, { size: 15, color: K.adj });
          const off = (r, c) => c > r;
          matrix(ctx, 505, 138, up, { cw, ch, size: 14.5, color: (r, c) => (r > c ? C.GREY_C : K.T), bg: (r, c) => (r <= c ? K.T : null) });
          matrix(ctx, 749, 138, upB, { cw, ch, size: 14.5, color: (r, c) => (r > c ? C.GREY_C : K.adj), bg: (r, c) => (r <= c ? K.adj : null) });
          tx(ctx, 'both upper-triangular in one ONB e_{1}, e_{2}, e_{3} (6B.20)', 711, 246, { size: 13.5, color: p.cur === 1 ? K.hi : C.GREY_A });
          fade(ctx, p.s5, () => {
            for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) if (off(r, c)) cross(ctx, 505 + c * cw + cw / 2, 138 + r * ch + ch / 2, 11, K.bad);
          });
        });
        fade(ctx, 0.15 + 0.85 * p.s5, () => {
          tx(ctx, 'B = A^{*} (7.9) =', 574, 274, { size: 15, color: K.adj });
          matrix(ctx, 505, 290, lo, { cw, ch, size: 14.5, color: (r, c) => (c > r ? C.GREY_C : K.adj), bg: (r, c) => (r > c ? K.bad : null) });
          tx(ctx, 'lower-triangular', 574, 396, { size: 13.5, color: K.adj });
          vec(ctx, 660, 335, 732, 335, K.hi, { width: 2.4 });
          tx(ctx, 'M(T) =', 818, 274, { size: 15, color: K.T });
          matrix(ctx, 749, 290, diag3(['a_{11}', 'a_{22}', 'a_{33}']), { cw, ch, size: 14.5, color: (r, c) => (r === c ? K.hi : C.GREY_C) });
          tx(ctx, 'diagonal', 818, 396, { size: 13.5, color: K.hi });
          tx(ctx, 'upper ∩ lower = diagonal:  a_{12} = a_{13} = a_{23} = 0', 711, 428, { size: 14, color: K.hi, bold: true });
          tx(ctx, '(a^{*} means conj(a))', 711, 454, { size: 13, color: C.GREY_B });
        });
      });
    }, { eA: 1, eB: 0, d2: 0, s4: 0, s5: 0, cur: 0 });
    const n = F.note(s, 'By Exercise 7B.9, because F = C and T is normal, there exists a polynomial p ∈ P(C) with T^{∗} = p(T).');
    s.step('7B.12 Setup: V is a complex inner product space, T ∈ L(V) is normal, and ST = TS. Goal: ST<sup>∗</sup> = T<sup>∗</sup>S.', t => {
      F.say(t, n, 'By Exercise 7B.9, because F = C and T is normal, there exists a polynomial p ∈ P(C) with T^{∗} = p(T).');
    });
    s.step('7B.12 Since ST = TS, induction on k ≥ 0 gives S T<sup>k</sup> = T<sup>k</sup> S for every k ≥ 0:', t => {
      t.to(L, { d2: 1 }, { dur: 1.2 });
      F.say(t, n, 'By linearity, S commutes with p(T) = sum c_{k} T^{k}: S T^{∗} = S p(T) = p(T) S = T^{∗} S.');
    });
    s.step('7B.13 Alternative proof of 7.31 (a ⇒ b) without using 7.31: suppose F = C and T ∈ L(V) is normal.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      F.say(t, n, 'By definition of normal (7.18), T and T^{∗} commute, so E = {T, T^{∗}} is a commuting set of operators on V.');
    });
    s.step("7B.13 Apply Exercise 6B.20 (simultaneous Schur's theorem for commuting families) to E = {T, T<sup>∗</sup>}.", t => {
      t.set(L, { cur: 1 });
      t.to(L, { s4: 1 }, { dur: 1.2 });
      F.say(t, n, 'There exists an orthonormal basis e_{1}, …, e_{n} of V in which both M(T) and M(T^{∗}) are upper-triangular.');
    });
    s.step('7B.13 By Theorem 7.9, M(T<sup>∗</sup>) = (M(T))<sup>∗</sup> in this ONB; since M(T<sup>∗</sup>) is upper-triangular, M(T) = (M(T<sup>∗</sup>))<sup>∗</sup> is lower-triangular as well as upper-triangular.', t => {
      t.set(L, { cur: 2 });
      t.to(L, { s5: 1 }, { dur: 1.4 });
      F.say(t, n, 'A matrix that is simultaneously upper-triangular and lower-triangular is diagonal, so M(T) is diagonal.');
    });
    s.done();
  })();
})();
