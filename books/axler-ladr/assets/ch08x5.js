/* Axler, Linear Algebra Done Right 4e, ch08x5 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, clamp, lerp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };

  // ---------------------------------------------------------------- small helpers
  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A basis vector of a chain: a dot with its label above (or at o.dy).
  function node(ctx, x, y, label, color, o = {}) {
    dot(ctx, x, y, color, o.r ?? 5.5, o);
    if (label) tx(ctx, label, x + (o.dx ?? 0), y + (o.dy ?? -16), { size: o.size ?? 14, color: o.lc || color, align: o.align || 'center' });
  }
  // An arrow between two chain nodes (shortened at both ends), with an optional label.
  function link(ctx, x1, y1, x2, y2, color, o = {}) {
    const d = Math.hypot(x2 - x1, y2 - y1) || 1, ux = (x2 - x1) / d, uy = (y2 - y1) / d, g = o.gap ?? 9;
    vec(ctx, x1 + ux * g, y1 + uy * g, x2 - ux * g, y2 - uy * g, color, { width: o.width ?? 2, head: 8, u: o.u ?? 1 });
    if (o.label) tx(ctx, o.label, (x1 + x2) / 2 + (o.lx ?? 0), (y1 + y2) / 2 + (o.ly ?? -11), { size: 13, color: o.lc || color });
  }
  // A filled, outlined rectangle.
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save();
    ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.globalAlpha /= o.fa ?? 0.12;
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.strokeRect(x, y, w, h);
    ctx.restore();
  }
  // An outline only.
  function frame(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.8; ctx.setLineDash(o.dash || []);
    ctx.strokeRect(x, y, w, h); ctx.restore();
  }
  // A matrix whose zero entries are dim grey and whose other entries take nz(r, c) (default gold).
  function zmat(ctx, x, y, cells, o = {}) {
    return matrix(ctx, x, y, cells, Object.assign({
      color: (r, c) => (cells[r][c] === '0' ? C.GREY_D : (o.nz ? o.nz(r, c) : K.T))
    }, o));
  }
  // An n x n matrix from a function of (r, c) returning a string.
  const cells = (n, f) => Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, c) => f(r, c)));
  // Fade weight for the i-th item of a staged reveal driven by u in [0, 1] over n items.
  const stage = (u, i, n) => clamp(u * n - i);

  // ---------------------------------------------------------------- Scene 1: 8C.1, 8C.3, 8C.4
  (function () {
    if (!document.getElementById('s-8c1-8c4-operator-roots-and-real-minus-i')) return;
    const s = new Scene('#s-8c1-8c4-operator-roots-and-real-minus-i');
    F.title(s, 'Exercises 8C.1, 8C.3 & 8C.4: when an operator has a square root or a cube root');
    // 8C.1: T(z_1, z_2, z_3) = (z_2, z_3, 0): Te_1 = 0, Te_2 = e_1, Te_3 = e_2, T^2 e_3 = e_1, T^3 = 0.
    const MT = cells(3, (r, c) => (c === r + 1 ? '1' : '0'));
    const MT2 = cells(3, (r, c) => (r === 0 && c === 2 ? '1' : '0'));
    // 8C.3 with m = 3: Q = I + N/3 - N^2/9 satisfies Q^3 = I + N (checked with fractions).
    const Q = [['1', '1/3', '-1/9'], ['0', '1', '1/3'], ['0', '0', '1']];
    const Q3 = [['1', '1', '0'], ['0', '1', '1'], ['0', '0', '1']];
    // 8C.4: R e = f, R f = -e on each plane span(e_j, f_j).
    const PC = plane({ x: 652, y: 86, w: 170, h: 170, xr: [-1.45, 1.45], yr: [-1.45, 1.45], grid: false });
    const PZ = plane({ x: 660, y: 318, w: 116, h: 116, xr: [-1.6, 1.6], yr: [-1.6, 1.6], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- 8C.1
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 296, 422, { title: '8C.1  T(z_{1}, z_{2}, z_{3}) = (z_{2}, z_{3}, 0)', color: K.bad });
        const cy = 114, xs = [62, 136, 210, 284], lab = ['e_{3}', 'e_{2}', 'e_{1}', '0'];
        xs.forEach((x, i) => node(ctx, x, cy, lab[i], i === 3 ? C.GREY_B : K.v, { dy: -18 }));
        for (let i = 0; i < 3; i++) link(ctx, xs[i], cy, xs[i + 1], cy, K.T, { label: 'T', ly: 13 });
        bow(ctx, xs[0], cy + 6, xs[2], cy + 6, K.hi, { bend: 40, width: 2, head: 8 });
        tx(ctx, 'T^{2}e_{3} = e_{1} ≠ 0', xs[1], 166, { size: 14, color: K.hi });
        tx(ctx, 'M(T)', 80, 192, { size: 14, color: K.T });
        zmat(ctx, 44, 202, MT, { cw: 24, ch: 20, size: 14 });
        tx(ctx, 'M(T^{2})', 182, 192, { size: 14, color: K.T });
        zmat(ctx, 146, 202, MT2, { cw: 24, ch: 20, size: 14, nz: () => K.hi });
        tx(ctx, 'T^{3} = 0', 270, 232, { size: 14.5, color: K.bad });
        tx(ctx, 'null T ⊂ null T^{2} ⊂ null T^{3} = C^{3}', 170, 286, { size: 13.5, color: K.U });
        tx(ctx, 'dimensions 1, 2, 3', 170, 306, { size: 13.5, color: K.s });
        // the ladder of powers R^1, .., R^6 of a would-be square root R
        const X0 = 36, pre = ['?', 'T', '?', 'T^{2}', '?', '0'], post = ['?', 'T', '0', '0', '0', '0'];
        for (let k = 0; k < 6; k++) tx(ctx, 'R^{' + (k + 1) + '}', X0 + k * 46 + 20, 334, { size: 13, color: C.GREY_B });
        fade(ctx, 1 - p.r, () => slots(ctx, X0, 346, pre, { cw: 40, ch: 30, size: 13.5,
          color: i => (i === 5 ? K.bad : K.T), textColor: i => (i === 5 ? K.bad : (i % 2 ? K.T : C.GREY_C)) }));
        fade(ctx, p.r, () => {
          slots(ctx, X0, 346, post, { cw: 40, ch: 30, size: 13.5,
            color: i => (i >= 2 ? K.bad : K.T), textColor: i => (i >= 2 ? K.bad : (i % 2 ? K.T : C.GREY_C)) });
          box(ctx, X0 + 3 * 46 - 3, 343, 46, 36, K.hi, { fa: 0.1, width: 2 });
        });
        tx(ctx, 'R^{2} = T  ⇒  R^{6} = T^{3} = 0: R nilpotent', 170, 398, { size: 13.5, color: C.GREY_A });
        fade(ctx, p.r, () => {
          tx(ctx, '8.16, dim 3:  R^{3} = 0, so R^{4} = 0', 170, 422, { size: 13.5, color: K.bad });
          tx(ctx, 'yet R^{4} = (R^{2})^{2} = T^{2} ≠ 0', 170, 444, { size: 13.5, color: K.hi });
          tx(ctx, 'no square root of T', 170, 464, { size: 14, color: K.bad, bold: true });
        });
      });
      // ---- 8C.3
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 332, 50, 296, 422, { title: '8C.3  a cube root of I + N, N^{m} = 0', color: K.p });
        tx(ctx, 'example m = 3:', 400, 104, { size: 13.5, font: 'sans', color: C.GREY_B });
        tx(ctx, 'N =', 380, 134, { size: 14.5, color: K.T, align: 'right' });
        zmat(ctx, 386, 114, MT, { cw: 26, ch: 20, size: 14 });
        tx(ctx, 'I + N =', 532, 134, { size: 14.5, color: K.w, align: 'right' });
        zmat(ctx, 538, 114, Q3, { cw: 26, ch: 20, size: 14, nz: () => K.w });
        tx(ctx, 'Q = I + a_{1}N + a_{2}N^{2}', 480, 198, { size: 14.5, color: K.p });
        tx(ctx, 'Q^{3} = I + (3a_{1})N + (3a_{2} + 3a_{1}^{2})N^{2}', 480, 222, { size: 13, color: K.p });
        fade(ctx, stage(p.bb, 0, 3), () => tx(ctx, 'N^{1}:  3a_{1} = 1,  a_{1} = 1/3', 480, 252, { size: 14, color: K.s }));
        fade(ctx, stage(p.bb, 1, 3), () => tx(ctx, 'N^{2}:  3a_{2} + 3(1/3)^{2} = 0,  a_{2} = -1/9', 480, 276, { size: 14, color: K.s }));
        fade(ctx, stage(p.bb, 2, 3), () => {
          tx(ctx, 'Q =', 382, 336, { size: 14.5, color: K.p, align: 'right' });
          zmat(ctx, 388, 302, Q, { cw: 40, ch: 22, size: 14, nz: (r, c) => (r === c ? C.WHITE : K.p) });
          tx(ctx, 'Q^{3} =', 548, 336, { size: 14.5, color: K.w, align: 'right' });
          zmat(ctx, 552, 302, Q3, { cw: 25, ch: 22, size: 14, nz: (r, c) => (r === c ? C.WHITE : K.hi) });
          tx(ctx, 'general k:  a_{k} = -P_{k}(a_{1}, .., a_{k-1})/3', 480, 398, { size: 13.5, color: K.p });
          tx(ctx, 'T = λ(I + N) on G(λ, T), λ ≠ 0, μ^{3} = λ', 480, 422, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'R = μQ on each G(λ, T):  R^{3} = T', 480, 448, { size: 14, color: K.T, bold: true });
        });
      });
      // ---- 8C.4
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 642, 50, 296, 422, { title: '8C.4  R^{2} = -I on real V  ⇔  dim V even', color: K.s });
        PC.draw(ctx);
        const A = (x, y) => [PC.X(x), PC.Y(y)];
        bow(ctx, ...A(0.95, 0.12), ...A(0.12, 0.95), K.T, { bend: 22, width: 1.8, head: 7 });
        tx(ctx, 'R', ...A(1.04, 1.02), { size: 14, color: K.T });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(0, 1), K.w, { width: 3 });
        tx(ctx, 'e_{j}', A(1, 0)[0] + 2, A(1, 0)[1] + 16, { size: 14.5, color: K.v });
        tx(ctx, 'f_{j} = Re_{j}', A(0, 1)[0], A(0, 1)[1] - 16, { size: 14, color: K.w });
        fade(ctx, p.cc, () => {
          bow(ctx, ...A(-0.12, 0.95), ...A(-0.95, 0.12), K.T, { bend: 22, width: 1.8, head: 7 });
          vec(ctx, ...A(0, 0), ...A(-1, 0), K.bad, { width: 3 });
          tx(ctx, 'R^{2}e_{j}', A(-1, 0)[0] + 4, A(-1, 0)[1] + 17, { size: 14, color: K.bad });
          tx(ctx, '= -e_{j}', A(-1, 0)[0] + 4, A(-1, 0)[1] + 35, { size: 14, color: K.bad });
        });
        tx(ctx, 'M(R) on (e_{j}, f_{j})', 878, 100, { size: 13, color: K.T });
        zmat(ctx, 850, 112, [['0', '-1'], ['1', '0']], { cw: 30, ch: 24, size: 14.5 });
        fade(ctx, p.cc, () => {
          tx(ctx, 'M(R^{2})', 878, 186, { size: 13, color: K.bad });
          zmat(ctx, 850, 198, [['-1', '0'], ['0', '-1']], { cw: 30, ch: 24, size: 14.5, nz: () => K.bad });
        });
        tx(ctx, 'Re_{j} = f_{j},  Rf_{j} = -e_{j}  (j = 1, .., m)', 790, 278, { size: 13.5, color: K.T });
        fade(ctx, p.cc, () => tx(ctx, 'R^{2}e_{j} = -e_{j},  R^{2}f_{j} = -f_{j}:  R^{2} = -I', 790, 300, { size: 13.5, color: K.bad }));
        fade(ctx, p.dd, () => {
          PZ.draw(ctx);
          tx(ctx, 'C', PZ.x + 4, PZ.y + 8, { size: 13, color: C.GREY_B, align: 'left' });
          const Z = (x, y) => [PZ.X(x), PZ.Y(y)];
          bow(ctx, ...Z(0.12, 1), ...Z(0.12, -1), K.e, { bend: -26, width: 1.6, head: 7, dash: [4, 3] });
          dot(ctx, ...Z(0, 1), K.e, 6); dot(ctx, ...Z(0, -1), K.e, 6);
          tx(ctx, 'i', Z(0, 1)[0] - 10, Z(0, 1)[1], { size: 15, color: K.e, align: 'right' });
          tx(ctx, '-i', Z(0, -1)[0] - 10, Z(0, -1)[1], { size: 15, color: K.e, align: 'right' });
          tx(ctx, 'λ^{2} = -1 for each', 796, 338, { size: 13.5, color: K.e, align: 'left' });
          tx(ctx, 'eigenvalue of R_{C}', 796, 358, { size: 13.5, color: K.e, align: 'left' });
          tx(ctx, 'mult(i, R_{C})', 796, 390, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, '= mult(-i, R_{C})', 796, 410, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, 'dim V = 2 mult(i, R_{C}) is even', 790, 456, { size: 14, color: K.s, bold: true });
        });
      });
    }, { a: 1, b: 0, c: 0, r: 0, bb: 0, cc: 0, dd: 0 });
    const n = F.note(s, 'Suppose R ∈ L(C^{3}) satisfied R^{2} = T: then R^{6} = (R^{2})^{3} = T^{3} = 0, so R is nilpotent.');
    s.step('8C.1 Let T(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>) = (z<sub>2</sub>, z<sub>3</sub>, 0) on C<sup>3</sup>: note T<sup>2</sup>(0, 0, 1) = (1, 0, 0) ≠ 0 while T<sup>3</sup> = 0.', t => {
      F.say(t, n, 'Suppose R ∈ L(C^{3}) satisfied R^{2} = T: then R^{6} = (R^{2})^{3} = T^{3} = 0, so R is nilpotent.');
    });
    s.step('8C.1 By Theorem 8.16 on dim C<sup>3</sup> = 3, R nilpotent forces R<sup>3</sup> = 0 ⇒ R<sup>4</sup> = 0:', t => {
      t.to(L, { r: 1 }, { dur: 1.2 });
      F.say(t, n, 'Yet R^{4} = (R^{2})^{2} = T^{2} ≠ 0, a contradiction, so T has no square root.');
    });
    s.step('8C.3 First prove I + N (N<sup>m</sup> = 0) has a cube root: expand (I + a<sub>1</sub> N + ⋯ + a<sub>m−1</sub> N<sup>m−1</sup>)<sup>3</sup> and match it with I + N power by power.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { bb: 1 }, { dur: 2 });
      F.say(t, n, 'Solve recursively: a_{1} = 1/3 and, for k ≥ 2, a_{k} = −P_{k}(a_{1}, …, a_{k−1}) / 3, which gives (I + a_{1} N + …)^{3} = I + N.');
    });
    s.step('8C.4 (⇐) Suppose dim<sub>R</sub> V = 2m is even with basis e<sub>1</sub>, f<sub>1</sub>, …, e<sub>m</sub>, f<sub>m</sub>: define R(e<sub>j</sub>) = f<sub>j</sub> and R(f<sub>j</sub>) = −e<sub>j</sub>.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { cc: 1 }, { dur: 1.2 });
      F.say(t, n, 'Then R^{2}(e_{j}) = R(f_{j}) = −e_{j} and R^{2}(f_{j}) = R(−e_{j}) = −f_{j} ⇒ R^{2} = −I.');
    });
    s.step('8C.4 (⇒) Suppose R ∈ L(V) satisfies R<sup>2</sup> = −I on real V: complexify to (R<sub>C</sub>)<sup>2</sup> = −I<sub>V<sub>C</sub></sub>.', t => {
      t.to(L, { dd: 1 }, { dur: 1.2 });
      F.say(t, n, 'Thus eigenvalues of R_{C} lie in {i, −i}; by Ex 8B.23(b), mult(i, R_{C}) = mult(−i, R_{C}), so dim V is even.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 8C.2
  (function () {
    if (!document.getElementById('s-8c2-exact-5d-rational-sqrt-computation')) return;
    const s = new Scene('#s-8c2-exact-5d-rational-sqrt-computation');
    F.title(s, 'Exercise 8C.2: T on F^{5} is nilpotent, and I + T has an exact square root');
    // Powers of T(x) = (2x_2, 3x_3, -x_4, 4x_5, 0), checked with fractions.Fraction.
    const pw = [
      { 1: '2', 2: '3', 3: '-1', 4: '4' },      // T: entry (r, r + 1)
      { 2: '6', 3: '-3', 4: '-4' },             // T^2: entry (r, r + 2), keyed by column
      { 3: '-6', 4: '-12' },                    // T^3
      { 4: '-24' }                              // T^4
    ];
    const MP = pw.map((d, k) => cells(5, (r, c) => (c === r + k + 1 ? d[c] : '0')));
    const RM = [['1', '1', '-3/4', '-3/8', '15/16'], ['0', '1', '3/2', '3/8', '-3/4'], ['0', '0', '1', '-1/2', '1/2'],
      ['0', '0', '0', '1', '2'], ['0', '0', '0', '0', '1']];
    const coef = ['1', '1/2', '-1/8', '1/16', '-5/128'];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: powers of T
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 448, 422, { title: '8C.2(a)  T(x) = (2x_{2}, 3x_{3}, -x_{4}, 4x_{5}, 0)', color: K.T });
        const cy = 112, xs = [64, 146, 228, 310, 392, 448], lab = ['e_{5}', 'e_{4}', 'e_{3}', 'e_{2}', 'e_{1}', '0'];
        const wt = ['×4', '×(-1)', '×3', '×2', ''];
        xs.forEach((x, i) => node(ctx, x, cy, lab[i], i === 5 ? C.GREY_B : K.v, { dy: -18 }));
        for (let i = 0; i < 5; i++) link(ctx, xs[i], cy, xs[i + 1], cy, K.T, { label: wt[i] || 'T', ly: 15, gap: 10 });
        tx(ctx, 'Te_{5} = 4e_{4},  Te_{4} = -e_{3},  Te_{3} = 3e_{2},  Te_{2} = 2e_{1},  Te_{1} = 0', 246, 154, { size: 13, color: C.GREY_A });
        const pos = [[60, 196], [276, 196], [60, 328], [276, 328]], nm = ['M(T)', 'M(T^{2})', 'M(T^{3})', 'M(T^{4})'];
        MP.forEach((M, k) => {
          const [x, y] = pos[k];
          tx(ctx, nm[k], x + 75, y - 10, { size: 14, color: K.T });
          zmat(ctx, x, y, M, { cw: 30, ch: 20, size: 13.5, nz: () => (k === 3 ? K.hi : K.T) });
        });
        tx(ctx, 'T^{4}x = (-24x_{5}, 0, 0, 0, 0),  T^{5} = 0:  T is nilpotent', 246, 452, { size: 14, color: K.bad, bold: true });
      });
      // ---- right: the square root
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 482, 50, 456, 422, { title: '8C.2(b)  R = I + a_{1}T + .. + a_{4}T^{4},  R^{2} = I + T', color: K.p });
        tx(ctx, '√(1 + z) = 1 + z/2 - z^{2}/8 + z^{3}/16 - 5z^{4}/128 + ..', 710, 94, { size: 14, color: K.p });
        const X0 = 520;
        slots(ctx, X0, 108, ['1', '', '', '', ''], { cw: 70, ch: 30, gap: 8, size: 14.5, color: K.p, textColor: C.WHITE });
        // the unsolved coefficients appear one by one in step 2
        for (let k = 1; k < 5; k++) {
          const u = stage(p.q, k - 1, 4);
          fade(ctx, 1 - u, () => tx(ctx, '?', X0 + k * 78 + 35, 124, { size: 14.5, color: C.GREY_C }));
          fade(ctx, u, () => tx(ctx, coef[k], X0 + k * 78 + 35, 124, { size: 14.5, color: K.p }));
        }
        for (let k = 0; k < 5; k++) tx(ctx, 'a_{' + k + '}', X0 + k * 78 + 35, 152, { size: 13.5, color: C.GREY_B });
        const eq = [
          'T^{1}:  2a_{1} = 1',
          'T^{2}:  2a_{2} + a_{1}^{2} = 2a_{2} + 1/4 = 0',
          'T^{3}:  2a_{3} + 2a_{1}a_{2} = 2a_{3} - 1/8 = 0',
          'T^{4}:  2a_{4} + 2a_{1}a_{3} + a_{2}^{2} = 2a_{4} + 5/64 = 0'];
        eq.forEach((e, k) => fade(ctx, stage(p.q, k, 4) * (1 - 0.45 * p.r1), () =>
          tx(ctx, e, 504, 180 + k * 22, { size: 13.5, color: K.s, align: 'left' })));
        // M(R), revealed row by row
        const rv = [p.r1, p.r2, p.r2, p.r3, p.r3], cur = [p.r1 * (1 - p.r2), p.r2 * (1 - p.r3), p.r2 * (1 - p.r3), p.r3, p.r3];
        tx(ctx, 'M(R) =', 560, 334, { size: 14.5, color: K.p, align: 'right' });
        for (let r = 0; r < 5; r++) {
          if (cur[r] > 0.01) { ctx.save(); ctx.globalAlpha *= 0.16 * cur[r]; ctx.fillStyle = K.hi; ctx.fillRect(568, 272 + r * 26, 330, 26); ctx.restore(); }
        }
        fade(ctx, 1, () => {
          const shown = RM.map((row, r) => row.map(v => (rv[r] > 0.5 ? v : (v === '0' ? '0' : '·'))));
          matrix(ctx, 568, 272, shown, { cw: 66, ch: 26, size: 14,
            color: (r, c) => (shown[r][c] === '0' ? C.GREY_D : (rv[r] > 0.5 ? (r === c ? C.WHITE : K.p) : C.GREY_C)) });
        });
        fade(ctx, p.r1 * (1 - p.r2), () => {
          tx(ctx, 'row 1: (1/2)(2) = 1,  -(1/8)(6) = -3/4,  (1/16)(-6) = -3/8,', 710, 422, { size: 13, color: C.GREY_A });
          tx(ctx, '-(5/128)(-24) = 15/16', 710, 442, { size: 13, color: C.GREY_A });
        });
        fade(ctx, p.r2 * (1 - p.r3), () => {
          tx(ctx, 'row 2: (1/2)(3) = 3/2,  -(1/8)(-3) = 3/8,  (1/16)(-12) = -3/4', 710, 422, { size: 13, color: C.GREY_A });
          tx(ctx, 'row 3: (1/2)(-1) = -1/2,  -(1/8)(-4) = 1/2', 710, 442, { size: 13, color: C.GREY_A });
        });
        fade(ctx, p.r3, () => {
          tx(ctx, 'row 4: (1/2)(4) = 2;   row 5: x_{5} only', 710, 422, { size: 13, color: C.GREY_A });
          tx(ctx, 'R^{2} = I + T, checked exactly with fractions', 710, 446, { size: 14, color: K.s, bold: true });
        });
      });
    }, { a: 1, b: 0, q: 0, r1: 0, r2: 0, r3: 0 });
    const n = F.note(s, 'T^{2} x = (6x_{3}, −3x_{4}, −4x_{5}, 0, 0), T^{3} x = (−6x_{4}, −12x_{5}, 0, 0, 0), T^{4} x = (−24x_{5}, 0, 0, 0, 0), T^{5} = 0.');
    s.step('8C.2(a) Compute powers of T(x<sub>1</sub>, x<sub>2</sub>, x<sub>3</sub>, x<sub>4</sub>, x<sub>5</sub>) = (2x<sub>2</sub>, 3x<sub>3</sub>, −x<sub>4</sub>, 4x<sub>5</sub>, 0) on F<sup>5</sup>:', t => {
      F.say(t, n, 'T^{2} x = (6x_{3}, −3x_{4}, −4x_{5}, 0, 0), T^{3} x = (−6x_{4}, −12x_{5}, 0, 0, 0), T^{4} x = (−24x_{5}, 0, 0, 0, 0), T^{5} = 0.');
    });
    s.step('8C.2(b) Solve (I + a<sub>1</sub> T + a<sub>2</sub> T<sup>2</sup> + a<sub>3</sub> T<sup>3</sup> + a<sub>4</sub> T<sup>4</sup>)<sup>2</sup> = I + T via Lemma 8.39:', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { q: 1 }, { dur: 2.2 });
      F.say(t, n, 'a_{1} = 1/2; 2a_{2} + 1/4 = 0 ⇒ a_{2} = −1/8; 2a_{3} − 1/8 = 0 ⇒ a_{3} = 1/16; 2a_{4} + 5/64 = 0 ⇒ a_{4} = −5/128.');
    });
    s.step('8C.2(b) Substitute T, T<sup>2</sup>, T<sup>3</sup>, T<sup>4</sup> into R = I + (1/2)T − (1/8)T<sup>2</sup> + (1/16)T<sup>3</sup> − (5/128)T<sup>4</sup> and read off Rx one coordinate at a time.', t => {
      t.to(L, { r1: 1, a: 0.5 }, { dur: 1 });
      F.say(t, n, '1st coord: x_{1} + (1/2)(2x_{2}) − (1/8)(6x_{3}) + (1/16)(−6x_{4}) − (5/128)(−24x_{5}) = x_{1} + x_{2} − (3/4)x_{3} − (3/8)x_{4} + (15/16)x_{5}.');
    });
    s.step('8C.2(b) 2nd & 3rd coords of Rx:', t => {
      t.to(L, { r2: 1 }, { dur: 1 });
      F.say(t, n, '2nd: x_{2} + (3/2)x_{3} + (3/8)x_{4} − (3/4)x_{5};  3rd: x_{3} − (1/2)x_{4} + (1/2)x_{5}.');
    });
    s.step('8C.2(b) 4th & 5th coords of Rx (verified in Python with fractions.Fraction: R @ R == I + T).', t => {
      t.to(L, { r3: 1 }, { dur: 1 });
      F.say(t, n, '4th: x_{4} + 2x_{5};  5th: x_{5}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 8C.5-8C.8, 8C.10
  (function () {
    if (!document.getElementById('s-8c5-8c8-8c10-jordan-bases-t2-and-reverse')) return;
    const s = new Scene('#s-8c5-8c8-8c10-jordan-bases-t2-and-reverse');
    F.title(s, 'Exercises 8C.5-8C.8 & 8C.10: Jordan bases, the matrix of T^{2}, and reversed bases');
    // 8C.5: T(w, z) = (-w - z, 9w + 5z); v_1 = (-3, 9), v_2 = (1, 0), Tv_1 = (-6, 18), Tv_2 = (-1, 9).
    const P5 = plane({ x: 32, y: 80, w: 150, h: 170, xr: [-7, 2], yr: [-1.2, 19.5], equal: false, grid: false });
    // 8C.7: M(T) = diag(A_1, A_2), A_1 of size 3, A_2 of size 2: superdiagonal 1, 1, 0, 1.
    const N7 = cells(5, (r, c) => (c === r + 1 && r !== 2 ? '1' : '0'));
    const N72 = cells(5, (r, c) => (r === 0 && c === 2 ? '1' : '0'));
    // 8C.8: A = J_3(2), A^2 = [[4, 4, 1], [0, 4, 4], [0, 0, 4]].
    const J3 = [['2', '1', '0'], ['0', '2', '1'], ['0', '0', '2']], J3s = [['4', '4', '1'], ['0', '4', '4'], ['0', '0', '4']];
    // 8C.10: M(T, v) = diag(J_2(3), J_3(2)); reversed basis gives diag(J_3(2)^t, J_2(3)^t).
    const MV = [['3', '1', '0', '0', '0'], ['0', '3', '0', '0', '0'], ['0', '0', '2', '1', '0'], ['0', '0', '0', '2', '1'], ['0', '0', '0', '0', '2']];
    const MU = [['2', '0', '0', '0', '0'], ['1', '2', '0', '0', '0'], ['0', '1', '2', '0', '0'], ['0', '0', '0', '3', '0'], ['0', '0', '0', '1', '3']];
    const L = F.layer(s, (ctx, p) => {
      // ---- 8C.5
      fade(ctx, 0.55 + 0.45 * p.e1, () => {
        panel(ctx, 22, 50, 296, 206, { title: '8C.5  T(w, z) = (-w - z, 9w + 5z)', color: K.T });
        P5.draw(ctx);
        const A = (x, y) => [P5.X(x), P5.Y(y)];
        tx(ctx, '-6', ...A(-6, -1.2), { size: 13, color: C.GREY_C });
        tx(ctx, '9', A(0, 9)[0] + 8, A(0, 9)[1], { size: 13, color: C.GREY_C, align: 'left' });
        tx(ctx, '18', A(0, 18)[0] + 8, A(0, 18)[1], { size: 13, color: C.GREY_C, align: 'left' });
        seg(ctx, A(0, 9)[0] - 4, A(0, 9)[1], A(0, 9)[0] + 4, A(0, 9)[1], C.GREY_C, { width: 1.4 });
        seg(ctx, A(0, 18)[0] - 4, A(0, 18)[1], A(0, 18)[0] + 4, A(0, 18)[1], C.GREY_C, { width: 1.4 });
        seg(ctx, ...A(-3, 9), ...A(-1, 9), K.w, { width: 1.3, dash: [4, 3] });
        vec(ctx, ...A(0, 0), ...A(-6, 18), K.w, { width: 2.2, head: 8 });
        vec(ctx, ...A(0, 0), ...A(-1, 9), K.w, { width: 2.2, head: 8 });
        vec(ctx, ...A(0, 0), ...A(-3, 9), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3 });
        tx(ctx, 'Tv_{1} = 2v_{1}', A(-6, 18)[0] + 8, A(-6, 18)[1] + 2, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, 'v_{1}', A(-3, 9)[0] - 6, A(-3, 9)[1] + 4, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'Tv_{2}', A(-1, 9)[0] - 2, A(-1, 9)[1] - 14, { size: 13.5, color: K.w });
        tx(ctx, 'v_{2}', A(1, 0)[0], A(1, 0)[1] - 13, { size: 14, color: K.v });
        const X = 192;
        tx(ctx, 'tr T = 4', X, 96, { size: 13.5, color: K.s, align: 'left' });
        tx(ctx, '(T - 2I)^{2} = 0', X, 118, { size: 13.5, color: K.T, align: 'left' });
        tx(ctx, 'v_{2} = (1, 0)', X, 142, { size: 13.5, color: K.v, align: 'left' });
        tx(ctx, 'v_{1} = (T - 2I)v_{2}', X, 164, { size: 13.5, color: K.v, align: 'left' });
        tx(ctx, '= (-3, 9)', X + 22, 184, { size: 13.5, color: K.v, align: 'left' });
        tx(ctx, 'M(T) =', 236, 226, { size: 13.5, color: K.T, align: 'right' });
        zmat(ctx, 242, 206, [['2', '1'], ['0', '2']], { cw: 28, ch: 20, size: 14, nz: (r, c) => (r === c ? K.e : K.hi) });
      });
      // ---- 8C.6
      fade(ctx, 0.55 + 0.45 * p.e2, () => {
        panel(ctx, 22, 264, 296, 208, { title: "8C.6  D = d/dx on P_{4}(R)", color: K.p });
        const cy = 318, xs = [46, 100, 154, 206, 254, 300], lab = ['x^{4}/24', 'x^{3}/6', 'x^{2}/2', 'x', '1', '0'];
        xs.forEach((x, i) => node(ctx, x, cy, lab[i], i === 5 ? C.GREY_B : K.p, { dy: -18, size: 13.5, r: 5 }));
        for (let i = 0; i < 5; i++) link(ctx, xs[i], cy, xs[i + 1], cy, K.T, { label: 'D', ly: 14, gap: 8 });
        tx(ctx, 'v_{5}', xs[0], cy + 34, { size: 13, color: K.v });
        tx(ctx, 'v_{1}', xs[4], cy + 34, { size: 13, color: K.v });
        zmat(ctx, 40, 364, cells(5, (r, c) => (c === r + 1 ? '1' : '0')), { cw: 24, ch: 19, size: 13, nz: () => K.hi });
        tx(ctx, 'M(D, B) = J_{5}(0)', 236, 392, { size: 14, color: K.T });
        tx(ctx, 'Dv_{k+1} = v_{k},', 236, 420, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'Dv_{1} = 0', 236, 440, { size: 13.5, color: C.GREY_A });
      });
      // ---- 8C.7
      fade(ctx, 0.55 + 0.45 * p.e3, () => {
        panel(ctx, 332, 50, 296, 206, { title: '8C.7  nilpotent: min poly z^{m+1}', color: K.e });
        tx(ctx, 'M(T)', 399, 92, { size: 14, color: K.T });
        zmat(ctx, 344, 102, N7, { cw: 22, ch: 19, size: 13.5 });
        frame(ctx, 345, 103, 64, 55, K.T, { dash: [4, 3], width: 1.4 });
        frame(ctx, 411, 160, 42, 36, K.T, { dash: [4, 3], width: 1.4 });
        frame(ctx, 364, 104, 46, 36, K.hi, { width: 2 });
        tx(ctx, 'M(T^{2})', 561, 92, { size: 14, color: K.T });
        zmat(ctx, 506, 102, N72, { cw: 22, ch: 19, size: 13.5, nz: () => K.hi });
        tx(ctx, 'A_{1}', 480, 131, { size: 13.5, color: K.T });
        tx(ctx, 'A_{2}', 480, 178, { size: 13.5, color: K.T });
        tx(ctx, 'm_{1} = 2, m_{2} = 1: longest string m = 2', 480, 214, { size: 13.5, color: K.hi });
        tx(ctx, 'T^{2} ≠ 0,  T^{3} = 0:  min poly z^{3} = z^{m+1}', 480, 238, { size: 13.5, color: K.e });
      });
      // ---- 8C.8
      fade(ctx, 0.55 + 0.45 * p.e4, () => {
        panel(ctx, 332, 264, 296, 208, { title: '8C.8  M(T^{2}) in a Jordan basis', color: K.T });
        tx(ctx, 'A = J_{3}(2)', 395, 306, { size: 14, color: K.T });
        zmat(ctx, 350, 318, J3, { cw: 30, ch: 22, size: 14.5, nz: (r, c) => (r === c ? K.e : K.T) });
        vec(ctx, 452, 351, 494, 351, K.T, { width: 2, head: 8 });
        tx(ctx, 'square', 473, 338, { size: 13, color: K.T });
        tx(ctx, 'A^{2}', 545, 306, { size: 14, color: K.T });
        zmat(ctx, 500, 318, J3s, { cw: 30, ch: 22, size: 14.5, nz: (r, c) => (r === c ? K.e : (c === r + 1 ? K.s : K.hi)) });
        tx(ctx, 'λ^{2} = 4 on the diagonal', 480, 408, { size: 13.5, color: K.e });
        tx(ctx, '2λ = 4 just above it', 480, 430, { size: 13.5, color: K.s });
        tx(ctx, '1 two places above (from N^{2})', 480, 452, { size: 13.5, color: K.hi });
      });
      // ---- 8C.10
      fade(ctx, 0.55 + 0.45 * p.e5, () => {
        panel(ctx, 642, 50, 296, 422, { title: '8C.10  reversed Jordan basis', color: K.v });
        tx(ctx, 'basis v_{1}, .., v_{5}:  diag(A_{1}, A_{2})', 790, 94, { size: 13.5, color: K.v });
        zmat(ctx, 715, 106, MV, { cw: 30, ch: 21, size: 14, nz: (r, c) => (r === c ? K.e : K.hi) });
        frame(ctx, 717, 108, 58, 40, K.T, { dash: [4, 3], width: 1.4 });
        frame(ctx, 777, 150, 86, 61, K.w, { dash: [4, 3], width: 1.4 });
        tx(ctx, 'A_{1}', 700, 128, { size: 13.5, color: K.T, align: 'right' });
        tx(ctx, 'A_{2}', 880, 180, { size: 13.5, color: K.w, align: 'left' });
        fade(ctx, p.rv, () => {
          vec(ctx, 790, 226, 790, 262, K.v, { width: 2.2, head: 9 });
          tx(ctx, 'u_{r} = v_{6-r}', 802, 244, { size: 13.5, color: K.v, align: 'left' });
        });
        fade(ctx, p.rv, () => {
          tx(ctx, 'basis u_{1}, .., u_{5}:  diag(B_{2}, B_{1})', 790, 280, { size: 13.5, color: K.v });
          zmat(ctx, 715, 292, MU, { cw: 30, ch: 21, size: 14, nz: (r, c) => (r === c ? K.e : K.hi) });
          frame(ctx, 717, 294, 88, 61, K.w, { dash: [4, 3], width: 1.4 });
          frame(ctx, 807, 357, 56, 40, K.T, { dash: [4, 3], width: 1.4 });
          tx(ctx, 'B_{2}', 700, 324, { size: 13.5, color: K.w, align: 'right' });
          tx(ctx, 'B_{1}', 880, 377, { size: 13.5, color: K.T, align: 'left' });
          tx(ctx, 'Tu_{1} = Tv_{5} = 2u_{1} + u_{2}', 790, 424, { size: 13.5, color: C.GREY_A });
          tx(ctx, '1s below the diagonal: lower triangular', 790, 450, { size: 13.5, color: K.hi });
        });
      });
    }, { e1: 1, e2: 0, e3: 0, e4: 0, e5: 0, rv: 0 });
    const n = F.note(s, 'Pick v_{2} = (1, 0) not in null(T − 2I) and set v_{1} = (T − 2I)v_{2} = (−3, 9); then Tv_{1} = 2v_{1} and Tv_{2} = v_{1} + 2v_{2}.');
    s.step('8C.5 For T(w, z) = (−w − z, 9w + 5z) on C<sup>2</sup>: tr = 4, (T − 2I)(w, z) = (−3w − z, 9w + 3z), and (T − 2I)<sup>2</sup> = 0, so 2 is the only eigenvalue.', t => {
      F.say(t, n, 'Pick v_{2} = (1, 0) not in null(T − 2I) and set v_{1} = (T − 2I)v_{2} = (−3, 9); then Tv_{1} = 2v_{1} and Tv_{2} = v_{1} + 2v_{2}.');
    });
    s.step("8C.6 For D(p) = p′ on P<sub>4</sub>(R), choose the factorial-scaled basis B = (1, x, x<sup>2</sup>/2, x<sup>3</sup>/6, x<sup>4</sup>/24).", t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 0.8 });
      F.say(t, n, 'D(1) = 0, D(x) = 1, D(x^{2}/2) = x, D(x^{3}/6) = x^{2}/2 and D(x^{4}/24) = x^{3}/6, so M(D, B) is the single 5 × 5 Jordan block J_{5}(0).');
    });
    s.step('8C.7 Nilpotent T has M(T) = diag(A<sub>1</sub>, …, A<sub>p</sub>) where A<sub>j</sub> has size m<sub>j</sub> + 1 (m<sub>j</sub> superdiagonal 1s), so the longest string of 1s has length m = max m<sub>j</sub>.', t => {
      t.to(L, { e2: 0, e3: 1 }, { dur: 0.8 });
      F.say(t, n, 'By Ex 8B.22, M(T^{r}) = diag(A_{1}^{r}, …, A_{p}^{r}) = 0 ⇔ r ≥ max(m_{j}) + 1 = m + 1, so the min poly is z^{m+1}.');
    });
    s.step('8C.8 In a Jordan basis, M(T) = diag(A<sub>1</sub>, …, A<sub>p</sub>) ⇒ M(T<sup>2</sup>) = diag(A<sub>1</sub><sup>2</sup>, …, A<sub>p</sub><sup>2</sup>), where A<sub>k</sub> = λ<sub>k</sub> I + N<sub>k</sub>.', t => {
      t.to(L, { e3: 0, e4: 1 }, { dur: 0.8 });
      F.say(t, n, 'A_{k}^{2} = λ_{k}^{2} I + 2 λ_{k} N_{k} + N_{k}^{2} has λ_{k}^{2} on the diagonal, 2 λ_{k} just above it and 1 two places above.');
    });
    s.step('8C.10 Reversing v<sub>1</sub>, …, v<sub>n</sub> to u<sub>1</sub>, …, u<sub>n</sub> = (v<sub>n</sub>, …, v<sub>1</sub>) reverses the block order to diag(B<sub>p</sub>, …, B<sub>1</sub>).', t => {
      t.to(L, { e4: 0, e5: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { rv: 1 }, { dur: 1.2 });
      F.say(t, n, 'Inside a block, Tu_{r} = λ u_{r} + u_{r+1} (for r < size) and Tu_{size} = λ u_{size}, so B_{k} is lower triangular.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 8C.9, 8C.11-8C.13
  (function () {
    if (!document.getElementById('s-8c9-8c11-8c13-cycles-diag-and-null-basis')) return;
    const s = new Scene('#s-8c9-8c11-8c13-cycles-diag-and-null-basis');
    F.title(s, 'Exercises 8C.9 & 8C.11-8C.13: cycles of a nilpotent operator and a basis of null T');
    // Nilpotent example with blocks of sizes 3, 2, 1 (m_1 = 2, m_2 = 1, m_3 = 0): dim V = 6, dim null T = 3.
    const CX = [104, 236, 368], RY = [104, 166, 228, 292];
    const top = [0, 1, 2];                         // row of v_k in column k
    const lab = (k, j) => (j === 0 ? '' : j === 1 ? 'T' : 'T^{' + j + '}') + 'v_{' + (k + 1) + '}';
    // 8C.11-8C.12 example: M(T) = diag(J_3(2), J_2(5), J_1(5)).
    const MJ = cells(6, (r, c) => {
      if (r === c) return r < 3 ? '2' : '5';
      if (c === r + 1 && (r === 0 || r === 1 || r === 3)) return '1';
      return '0';
    });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: cycles
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 22, 50, 448, 422, { title: '8C.9 & 8C.13  nilpotent T, blocks of sizes 3, 2, 1', color: K.v });
        // null T row
        fade(ctx, p.nb, () => {
          box(ctx, 40, RY[2] - 20, 412, 40, K.U, { fa: 0.14, width: 1.4 });
          tx(ctx, 'null T', 446, RY[2] - 30, { size: 13.5, color: K.U, align: 'right' });
        });
        for (let k = 0; k < 3; k++) {
          const x = CX[k];
          for (let r = top[k]; r < 3; r++) {
            const j = r - top[k];
            node(ctx, x, RY[r], lab(k, j), K.v, { dx: -12, dy: 0, align: 'right', size: 14 });
            link(ctx, x, RY[r], x, RY[r + 1], K.T, { label: 'T', lx: 10, ly: 0, gap: 9 });
          }
          node(ctx, x, RY[3], '0', C.GREY_B, { dx: -12, dy: 0, align: 'right', r: 4.5 });
        }
        tx(ctx, 'basis: T^{2}v_{1}, Tv_{1}, v_{1}, Tv_{2}, v_{2}, v_{3}', 246, 330, { size: 13.5, color: K.v });
        tx(ctx, 'T moves each vector one row down; the bottom row goes to 0', 246, 352, { size: 13, color: K.T });
        // coefficients c_{k,j} riding on the vectors, shifted down by T in step 5
        fade(ctx, p.cf, () => {
          for (let k = 0; k < 3; k++) for (let r = top[k]; r < 3; r++) {
            const j = r - top[k], terminal = r === 2;
            const y = lerp(RY[r], RY[r + 1], p.sh), keep = terminal ? 1 - p.sh : 1;
            const col = p.sh > 0.5 ? (terminal ? K.hi : K.bad) : K.s;
            fade(ctx, keep, () => tx(ctx, 'c_{' + (k + 1) + ',' + j + '}', CX[k] + 12, y - 1, { size: 14, color: col, align: 'left' }));
          }
          tx(ctx, 'v = Σ_{k} Σ_{j} c_{k,j}T^{j}v_{k}', 246, 382, { size: 14, color: K.s });
        });
        fade(ctx, p.sh, () => {
          tx(ctx, 'Tv = c_{1,0}Tv_{1} + c_{1,1}T^{2}v_{1} + c_{2,0}Tv_{2}', 246, 408, { size: 13.5, color: K.w });
          tx(ctx, 'Tv = 0  ⇔  c_{1,0} = c_{1,1} = c_{2,0} = 0  (j < m_{k})', 246, 430, { size: 13.5, color: K.bad });
          tx(ctx, 'null T = span(T^{2}v_{1}, Tv_{2}, v_{3}), 3 = number of blocks', 246, 454, { size: 13.5, color: K.U, bold: true });
        });
      });
      // ---- right: Jordan blocks of a general T
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 482, 50, 456, 422, { title: '8C.11-8C.12  Jordan blocks and G(λ, T)', color: K.U });
        tx(ctx, 'M(T, B)', 584, 90, { size: 14, color: K.T });
        fade(ctx, p.g, () => box(ctx, 499, 101, 84, 64, K.U, { fa: 0.16, width: 1.6 }));
        fade(ctx, p.d, () => box(ctx, 583, 165, 56, 42, K.bad, { fa: 0.14, width: 1.8 }));
        zmat(ctx, 498, 100, MJ, { cw: 28, ch: 21, size: 13.5, nz: (r, c) => (r === c ? K.e : K.hi) });
        frame(ctx, 500, 102, 82, 62, K.T, { dash: [4, 3], width: 1.3 });
        frame(ctx, 584, 166, 54, 40, K.T, { dash: [4, 3], width: 1.3 });
        frame(ctx, 640, 208, 26, 19, K.T, { dash: [4, 3], width: 1.3 });
        tx(ctx, 'A_{1} = J_{3}(2), s_{1} = 3', 690, 96, { size: 13.5, color: K.U, align: 'left' });
        tx(ctx, 'A_{2} = J_{2}(5), A_{3} = J_{1}(5)', 690, 118, { size: 13.5, color: K.T, align: 'left' });
        // 8C.11: the chain of T - 2I on U_1
        fade(ctx, 0.3 + 0.7 * p.g, () => {
          const cy = 158, xs = [718, 780, 842, 904], ll = ['u_{3}', 'u_{2}', 'u_{1}', '0'];
          xs.forEach((x, i) => node(ctx, x, cy, ll[i], i === 3 ? C.GREY_B : (i === 0 ? K.hi : K.v), { dy: 20, size: 13.5 }));
          for (let i = 0; i < 3; i++) link(ctx, xs[i], cy, xs[i + 1], cy, K.T, { label: i === 1 ? 'T - 2I' : '', ly: -12 });
          tx(ctx, 'u = u_{3}:  (T - 2I)^{3}u = 0', 800, 206, { size: 13.5, color: K.hi });
          tx(ctx, 'every u in block A_{k} lies in G(λ_{k}, T)', 710, 246, { size: 13.5, color: K.U });
        });
        // 8C.12: a block of size 2 makes G larger than E
        fade(ctx, p.d, () => {
          F.blob(ctx, 600, 364, 98, 72, K.U, { fillAlpha: 0.08 });
          F.blob(ctx, 578, 382, 50, 34, K.s, { fillAlpha: 0.12 });
          tx(ctx, 'G(5, T)', 600, 306, { size: 13.5, color: K.U });
          tx(ctx, 'E(5, T)', 578, 426, { size: 13, color: K.s });
          node(ctx, 662, 340, 'u_{5}', K.bad, { dy: -15 });
          node(ctx, 574, 388, 'u_{4}', K.v, { dx: -12, dy: 0, align: 'right' });
          link(ctx, 662, 340, 574, 388, K.T, { label: 'T - 5I', lx: -16, ly: -16 });
          tx(ctx, '(T - 5I)u_{5} = u_{4} ≠ 0', 712, 300, { size: 13.5, color: K.T, align: 'left' });
          tx(ctx, '(T - 5I)^{2}u_{5} = 0', 712, 322, { size: 13.5, color: K.T, align: 'left' });
          tx(ctx, 'u_{5} ∈ G(5, T),  u_{5} ∉ E(5, T)', 712, 350, { size: 13.5, color: K.bad, align: 'left' });
          tx(ctx, 'diagonalizable: G(λ, T) = E(λ, T)', 712, 382, { size: 13.5, color: K.s, align: 'left' });
          cross(ctx, 611, 186, 9, K.bad);
          tx(ctx, 'so every block is 1 × 1:', 712, 414, { size: 13.5, color: C.GREY_A, align: 'left' });
          tx(ctx, 'M(T, B) is diagonal', 712, 436, { size: 14, color: K.e, align: 'left', bold: true });
        });
      });
    }, { eL: 1, eR: 0, g: 0, d: 0, cf: 0, sh: 0, nb: 0 });
    const n = F.note(s, 'Let v_{k} be the last basis vector of the k-th block: T maps each block vector to the one before it, and the first to 0.');
    s.step('8C.9 By Lemma 8.45, nilpotent T has a Jordan basis partitioning into n blocks A<sub>1</sub>, …, A<sub>n</sub> (sizes m<sub>k</sub> + 1, zeros on the diagonal).', t => {
      F.say(t, n, 'Let v_{k} be the last basis vector of the k-th block: T maps each block vector to the one before it, and the first to 0.');
    });
    s.step('8C.11 Let u be any vector in a Jordan basis B, belonging to block A<sub>k</sub> (size s<sub>k</sub>, diagonal entry λ<sub>k</sub>).', t => {
      t.to(L, { eL: 0, eR: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { g: 1 }, { dur: 1 });
      F.say(t, n, "Let U_{k} be the span of block A_{k}'s basis vectors: (T − λ_{k} I)|_{Uk} is nilpotent, so (T − λ_{k} I)^{sk} u = 0.");
    });
    s.step('8C.12 Suppose T is diagonalizable and B is any Jordan basis for T: suppose some block A<sub>k</sub> had size at least 2, starting with u<sub>1</sub>, u<sub>2</sub>.', t => {
      t.to(L, { d: 1 }, { dur: 1.2 });
      F.say(t, n, 'Then (T − λ_{k} I)u_{2} = u_{1} ≠ 0 while (T − λ_{k} I)^{2} u_{2} = 0, impossible when G(λ_{k}, T) = E(λ_{k}, T).');
    });
    s.step('8C.13 Let T be nilpotent with cycle basis B = (T<sup>m<sub>1</sub></sup>v<sub>1</sub>, …, v<sub>1</sub>, …, T<sup>m<sub>n</sub></sup>v<sub>n</sub>, …, v<sub>n</sub>) and T<sup>m<sub>k</sub>+1</sup>v<sub>k</sub> = 0 for each k.', t => {
      t.to(L, { eL: 1, eR: 0 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { cf: 1 }, { dur: 1 });
      F.say(t, n, 'Expand arbitrary v ∈ V uniquely as v = Σ_{k=1}^{n} Σ_{j=0}^{mk} c_{k,j} T^{j} v_{k}.');
    });
    s.step('8C.13 Apply T (using T<sup>m<sub>k</sub>+1</sup>v<sub>k</sub> = 0): Tv = Σ<sub>k=1</sub><sup>n</sup> Σ<sub>j=0</sub><sup>m<sub>k</sub> − 1</sup> c<sub>k,j</sub> T<sup>j+1</sup> v<sub>k</sub>.', t => {
      t.to(L, { sh: 1 }, { dur: 1.6 });
      t.then(0.1);
      t.to(L, { nb: 1 }, { dur: 0.8 });
      F.say(t, n, 'By linear independence of B, Tv = 0 ⇔ c_{k,j} = 0 for all j < m_{k} ⇔ v is in span(T^{m1}v_{1}, …, T^{mn}v_{n}).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 8C.14
  (function () {
    if (!document.getElementById('s-8c14-indecomposable-single-jordan-block')) return;
    const s = new Scene('#s-8c14-indecomposable-single-jordan-block');
    F.title(s, 'Exercise 8C.14: V has no split into two nonzero invariant pieces  ⇔  min poly (z - λ)^{dim V}');
    const NL = v => 70 + (v - 1) * 40;           // number line for eigenvalues 1 .. 6
    const L = F.layer(s, (ctx, p) => {
      // ---- (=>) one eigenvalue
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 296, 422, { title: '(⇒)  only one eigenvalue', color: K.e });
        tx(ctx, 'if eig(T) = {3, 5}, e.g.', 170, 96, { size: 13.5, font: 'sans', color: C.GREY_B });
        tx(ctx, 'M(T) =', 124, 142, { size: 14, color: K.T, align: 'right' });
        zmat(ctx, 130, 110, [['3', '1', '0'], ['0', '3', '0'], ['0', '0', '5']], { cw: 30, ch: 22, size: 14.5, nz: (r, c) => (r === c ? K.e : K.hi) });
        seg(ctx, NL(1) - 16, 210, NL(6) + 16, 210, C.GREY_B, { width: 1.4 });
        for (let v = 1; v <= 6; v++) { seg(ctx, NL(v), 205, NL(v), 215, C.GREY_B, { width: 1.2 }); tx(ctx, String(v), NL(v), 228, { size: 13, font: 'sans', color: C.GREY_C }); }
        dot(ctx, NL(3), 210, K.e, 6.5); dot(ctx, NL(5), 210, K.e, 6.5);
        tx(ctx, 'λ_{1}', NL(3), 193, { size: 14, color: K.e }); tx(ctx, 'λ_{2}', NL(5), 193, { size: 14, color: K.e });
        box(ctx, 50, 250, 160, 46, K.U, { fa: 0.16 });
        box(ctx, 214, 250, 80, 46, K.U, { fa: 0.08 });
        tx(ctx, 'G(3, T), dim 2', 130, 273, { size: 13.5, color: K.U });
        tx(ctx, 'G(5, T)', 254, 273, { size: 13.5, color: K.U });
        tx(ctx, '⊕', 212, 312, { size: 16, color: K.U });
        tx(ctx, 'V = G(λ_{1}, T) ⊕ (other G(λ_{k}, T))', 170, 334, { size: 13.5, color: K.U });
        tx(ctx, 'a nonzero invariant split: excluded', 170, 356, { size: 13.5, color: K.bad });
        fade(ctx, 0.3 + 0.7 * p.a2, () => {
          tx(ctx, 'so eig(T) = {λ},  V = G(λ, T)', 170, 392, { size: 14, color: K.e, bold: true });
          tx(ctx, 'N = T - λI is nilpotent', 170, 418, { size: 13.5, color: K.T });
          tx(ctx, 'min poly of N is z^{m}, m ≤ n', 170, 442, { size: 13.5, color: K.p });
        });
      });
      // ---- (=>) one block
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 332, 50, 296, 422, { title: '(⇒)  one Jordan block: m = n', color: K.U });
        fade(ctx, 0.4 + 0.6 * p.b1, () => {
          tx(ctx, 'n = 3, m = 2 < n:', 480, 92, { size: 13.5, font: 'sans', color: C.GREY_B });
          const x1 = 372, x2 = 440, x3 = 508;
          node(ctx, x1, 128, 'v', K.v); node(ctx, x2, 128, 'Nv', K.v); node(ctx, x3, 128, '0', C.GREY_B, { r: 4.5 });
          link(ctx, x1, 128, x2, 128, K.T); link(ctx, x2, 128, x3, 128, K.T);
          node(ctx, x1, 176, 'w', K.v); node(ctx, x3, 176, '0', C.GREY_B, { r: 4.5 });
          link(ctx, x1, 176, x3, 176, K.T);
          frame(ctx, 352, 104, 110, 36, K.U, { dash: [5, 4], width: 1.5 });
          frame(ctx, 352, 154, 42, 36, K.U, { dash: [5, 4], width: 1.5 });
          tx(ctx, 'U', 344, 124, { size: 14, color: K.U, align: 'right' });
          tx(ctx, 'W', 344, 174, { size: 14, color: K.U, align: 'right' });
          tx(ctx, 'V = U ⊕ W', 576, 128, { size: 14, color: K.bad });
          cross(ctx, 576, 160, 9, K.bad);
          tx(ctx, 'm < n gives at least 2 blocks (8.45)', 480, 216, { size: 13.5, color: K.bad });
        });
        fade(ctx, 0.3 + 0.7 * p.b2, () => {
          tx(ctx, 'so m = n = 3: a single chain', 480, 250, { size: 13.5, font: 'sans', color: C.GREY_B });
          const xs = [368, 444, 520, 592], ll = ['v', 'Nv', 'N^{2}v', '0'];
          xs.forEach((x, i) => node(ctx, x, 286, ll[i], i === 3 ? C.GREY_B : K.v, { r: i === 3 ? 4.5 : 5.5 }));
          for (let i = 0; i < 3; i++) link(ctx, xs[i], 286, xs[i + 1], 286, K.T, { label: 'N', ly: 13 });
          // tower null N ⊂ null N^2 ⊂ null N^3 = V
          tx(ctx, 'dim null N^{k}', 400, 318, { size: 13.5, color: K.s });
          for (let k = 1; k <= 3; k++) {
            const bx = 456 + (k - 1) * 46, h = 22 * k;
            ctx.save(); ctx.globalAlpha *= 0.7; ctx.fillStyle = K.s; ctx.fillRect(bx, 400 - h, 30, h); ctx.restore();
            tx(ctx, String(k), bx + 15, 400 - h - 10, { size: 13.5, color: K.s });
            tx(ctx, 'k = ' + k, bx + 15, 414, { size: 13, color: C.GREY_B });
          }
          seg(ctx, 446, 400, 596, 400, C.GREY_C, { width: 1.2 });
          tx(ctx, 'min poly of T = (z - λ)^{3}', 480, 446, { size: 14, color: K.p, bold: true });
        });
      });
      // ---- (<=)
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 642, 50, 296, 422, { title: '(⇐)  min poly (z - λ)^{n} forbids a split', color: K.s });
        tx(ctx, 'n = 3: suppose V = U_{1} ⊕ U_{2}', 790, 94, { size: 13.5, color: K.U });
        box(ctx, 658, 110, 166, 46, K.U, { fa: 0.14 });
        box(ctx, 830, 110, 94, 46, K.U, { fa: 0.08 });
        const cy = 138;
        node(ctx, 680, cy, 'u', K.v, { dy: -14, size: 13.5 }); node(ctx, 742, cy, 'Nu', K.v, { dy: -14, size: 13.5 });
        node(ctx, 804, cy, '0', C.GREY_B, { dy: -14, size: 13.5, r: 4.5 });
        link(ctx, 680, cy, 742, cy, K.T); link(ctx, 742, cy, 804, cy, K.T);
        node(ctx, 852, cy, 'w', K.v, { dy: -14, size: 13.5 }); node(ctx, 906, cy, '0', C.GREY_B, { dy: -14, size: 13.5, r: 4.5 });
        link(ctx, 852, cy, 906, cy, K.T);
        tx(ctx, 'U_{1}: d_{1} = 2', 741, 172, { size: 13.5, color: K.U });
        tx(ctx, 'U_{2}: d_{2} = 1', 877, 172, { size: 13.5, color: K.U });
        fade(ctx, 0.3 + 0.7 * p.c1, () => {
          tx(ctx, 'd_{1}, d_{2} ≤ n - 1 = 2', 790, 206, { size: 13.5, color: K.s });
          tx(ctx, 'r = max(d_{1}, d_{2}) = 2 < 3 = n', 790, 228, { size: 13.5, color: K.s, bold: true });
        });
        fade(ctx, p.c2, () => {
          tx(ctx, 'N on U_{1}: N^{2} = 0  (8.16, d_{1} = 2)', 790, 266, { size: 13.5, color: K.T });
          tx(ctx, 'N on U_{2}: N^{1} = 0  (d_{2} = 1)', 790, 290, { size: 13.5, color: K.T });
          tx(ctx, 'so N^{2} = 0 on V = U_{1} ⊕ U_{2}', 790, 320, { size: 14, color: K.bad });
          tx(ctx, 'but min poly (z - λ)^{3} needs', 790, 354, { size: 13.5, color: K.p });
          tx(ctx, 'N^{2}v ≠ 0 for the chain v, Nv, N^{2}v', 790, 376, { size: 13.5, color: K.p });
          cross(ctx, 790, 408, 11, K.bad);
          tx(ctx, 'no such split exists', 790, 446, { size: 14.5, color: K.hi, bold: true });
        });
      });
    }, { a: 1, a2: 0, b: 0, b1: 0, b2: 0, c: 0, c1: 0, c2: 0 });
    const n = F.note(s, 'If T had m ≥ 2 distinct eigenvalues, Theorem 8.22 would split V = G(λ_{1}, T) ⊕ (sum of the other G(λ_{k}, T)).');
    s.step('8C.14 Let n = dim V ≥ 1 over C; (⇒) assume V cannot be written as U<sub>1</sub> ⊕ U<sub>2</sub> for nonzero T-invariant U<sub>1</sub>, U<sub>2</sub>.', t => {
      F.say(t, n, 'If T had m ≥ 2 distinct eigenvalues, Theorem 8.22 would split V = G(λ_{1}, T) ⊕ (sum of the other G(λ_{k}, T)).');
    });
    s.step('8C.14 (⇒) Hence T has a unique eigenvalue λ ∈ C, so V = G(λ, T) and N = T − λ I is nilpotent, with minimal polynomial z<sup>m</sup> for some m ≤ n.', t => {
      t.to(L, { a2: 1, b: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { b1: 1 }, { dur: 1 });
      F.say(t, n, 'If m < n, Lemma 8.45 (or Jordan Form 8.46) gives at least 2 blocks, whose spans split V, a contradiction.');
    });
    s.step('8C.14 (⇒) Contradiction ⇒ m = n = dim V, so min poly of N is z<sup>n</sup> and min poly of T is (z − λ)<sup>n</sup>.', t => {
      t.to(L, { a: 0, b2: 1 }, { dur: 1.2 });
      F.say(t, n, 'Now prove the converse (⇐): assume min poly of T is (z − λ)^{n}, so N = T − λ I has N^{n} = 0 and N^{n−1} ≠ 0.');
    });
    s.step('8C.14 (⇐) Suppose for contradiction that V = U<sub>1</sub> ⊕ U<sub>2</sub> with U<sub>1</sub>, U<sub>2</sub> nonzero T-invariant, and let d<sub>1</sub> = dim U<sub>1</sub>, d<sub>2</sub> = dim U<sub>2</sub>.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { c1: 1 }, { dur: 1 });
      F.say(t, n, 'Then d_{1} ≤ n − 1 and d_{2} ≤ n − 1, so r := max(d_{1}, d_{2}) ≤ n − 1 < n.');
    });
    s.step('8C.14 (⇐) Since N|<sub>U<sub>1</sub></sub> and N|<sub>U<sub>2</sub></sub> are nilpotent on U<sub>1</sub> and U<sub>2</sub>, Theorem 8.16 gives (N|<sub>U<sub>1</sub></sub>)<sup>d<sub>1</sub></sup> = 0 and (N|<sub>U<sub>2</sub></sub>)<sup>d<sub>2</sub></sup> = 0.', t => {
      t.to(L, { c2: 1 }, { dur: 1.2 });
      F.say(t, n, 'Hence N^{r} = 0 on U_{1} ⊕ U_{2} = V with r ≤ n − 1, contradicting deg(min poly of T) = n.');
    });
    s.done();
  })();
})();
