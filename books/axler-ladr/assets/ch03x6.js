/* Axler, Linear Algebra Done Right 4e, ch03x6 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, clamp, lerp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // One boxed slot (a single entry of a list) at (x, y).
  function slot(ctx, x, y, text, color, o = {}) {
    slots(ctx, x, y, [text], Object.assign({ color, cw: 60, ch: 34, size: 14 }, o));
  }

  // ---------------------------------------------------------------- Scene 1: 3C.1 and 3C.2
  (function () {
    if (!document.getElementById('s-3c1-3c2-sparsity-and-all-ones')) return;
    const s = new Scene('#s-3c1-3c2-sparsity-and-all-ones');
    F.title(s, 'Exercises 3C.1-3C.2: nonzero entries of M(T) against dim range T, and when every entry can be 1');
    // 3C.1 example: column 2 is zero, column 4 = column 1 + column 3, so q = 3 and dim range T = 2
    const M = [['2', '0', '1', '3'], ['0', '0', '3', '3'], ['1', '0', '0', '1']];
    // 3C.2 example: T(x_1, x_2) = (x_1 - x_2)(2, 1) on R^2, null T = span(1, 1)
    const PV = plane({ x: 352, y: 80, w: 250, h: 232, xr: [-1.2, 2.8], yr: [-1.4, 2.2] });
    const PW = plane({ x: 680, y: 80, w: 244, h: 232, xr: [-1.6, 3.4], yr: [-1.2, 2.2] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3C.1
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 302, 422, { title: '3C.1 example: n = 4, m = 3', color: K.s });
        const mx = 100, my = 112, cw = 50, ch = 34;
        ['Tv_{1}', 'Tv_{2}', 'Tv_{3}', 'Tv_{4}'].forEach((h, c) =>
          tx(ctx, h, mx + c * cw + cw / 2, my - 14, { size: 13.5, color: c === 1 ? (p.drop > 0.5 ? K.bad : C.GREY_B) : K.w }));
        tx(ctx, 'M(T) =', mx - 10, my + 51, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, mx, my, M, {
          cw, ch, size: 16,
          color: (r, c) => (M[r][c] === '0' ? C.GREY_C : C.WHITE),
          bg: (r, c) => (M[r][c] !== '0' ? K.s : (c === 1 && p.drop > 0.5 ? K.bad : null))
        });
        fade(ctx, p.drop, () => {
          ctx.save(); ctx.strokeStyle = K.bad; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
          ctx.strokeRect(mx + cw + 3, my - 3, cw - 6, 3 * ch + 6); ctx.restore();
        });
        for (let c = 0; c < 4; c++) seg(ctx, mx + c * cw + 8, my + 3 * ch + 10, mx + (c + 1) * cw - 8, my + 3 * ch + 10, c === 1 ? K.bad : K.s, { width: 3 });
        tx(ctx, '7 nonzero entries in q = 3 nonzero columns', 175, 244, { size: 13.5, font: 'sans', color: K.s });
        tx(ctx, 'column k holds the coordinates of Tv_{k} (3.31)', 175, 268, { size: 13, font: 'sans', color: C.GREY_B });
        fade(ctx, 0.3 + 0.7 * p.drop, () => {
          const sx = 43;
          ['Tv_{1}', 'Tv_{2}', 'Tv_{3}', 'Tv_{4}'].forEach((h, i) => slot(ctx, sx + i * 68, 290, h, i === 1 && p.drop > 0.5 ? K.bad : K.w));
          fade(ctx, p.drop, () => cross(ctx, sx + 68 + 30, 307, 13, K.bad));
        });
        fade(ctx, p.drop, () => {
          tx(ctx, 'Tv_{2} = 0 adds nothing to the span', 175, 346, { size: 13.5, font: 'sans', color: K.bad });
          tx(ctx, 'Tv_{1}, Tv_{3}, Tv_{4} still span range T', 175, 370, { size: 13.5, font: 'sans', color: K.w });
          tx(ctx, 'Tv_{4} = Tv_{1} + Tv_{3}, so dim range T = 2', 175, 394, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, '7  ≥  q = 3  ≥  dim range T = 2', 175, 428, { size: 16, font: 'sans', color: K.s, bold: true });
          tx(ctx, 'a spanning list is at least as long as a basis (2.22)', 175, 454, { size: 12.5, font: 'sans', color: C.GREY_B });
        });
      });
      // ---- right: 3C.2
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 340, 50, 596, 422, { title: '3C.2 with n = m = 2:  T(x_{1}, x_{2}) = (x_{1} - x_{2})(2, 1)', color: K.T });
        PV.draw(ctx); PW.draw(ctx);
        tx(ctx, 'V', PV.x + 12, PV.y + 14, { size: 17, color: K.v, bold: true });
        tx(ctx, 'W', PW.x + 14, PW.y + 14, { size: 17, color: K.w, bold: true });
        bow(ctx, 610, 250, 672, 250, K.T, { bend: -22, label: 'T' });
        // V: null T and the domain basis
        const o = [PV.X(0), PV.Y(0)];
        fade(ctx, 0.25 + 0.75 * p.dom, () => {
          clipP(ctx, PV, () => seg(ctx, PV.X(-1.4), PV.Y(-1.4), PV.X(2.4), PV.Y(2.4), K.bad, { width: 2, dash: [6, 5] }));
          tx(ctx, 'null T', PV.X(1.75) - 8, PV.Y(2.0), { size: 14, color: K.bad, align: 'right' });
        });
        fade(ctx, p.dom, () => {
          vec(ctx, ...o, PV.X(1), PV.Y(1), K.bad, { width: 2.4 });
          tx(ctx, 'z_{2}', PV.X(1) - 10, PV.Y(1) - 6, { size: 14.5, color: K.bad, align: 'right' });
          vec(ctx, PV.X(1), PV.Y(0), PV.X(2), PV.Y(1), K.bad, { width: 1.8, dash: [5, 4], head: 8 });
        });
        vec(ctx, ...o, PV.X(1), PV.Y(0), K.v, { width: 3 });
        tx(ctx, p.dom > 0.5 ? 'v_{1} = u_{1}' : 'v_{1}', PV.X(1), PV.Y(0) + 17, { size: 14.5, color: K.v });
        vec(ctx, ...o, PV.X(2), PV.Y(1), K.v, { width: 3 });
        tx(ctx, 'v_{2}', PV.X(2) + 8, PV.Y(1) - 6, { size: 14.5, color: K.v, align: 'left' });
        // W: range T, the target basis, y
        const O = [PW.X(0), PW.Y(0)];
        fade(ctx, 0.25 + 0.75 * Math.max(p.ones, p.tgt), () => {
          clipP(ctx, PW, () => seg(ctx, PW.X(-1.8), PW.Y(-0.9), PW.X(3.6), PW.Y(1.8), K.w, { width: 5 }));
          tx(ctx, 'range T = span(y)', PW.X(-1.5), PW.Y(-0.75) + 18, { size: 13.5, color: K.w, align: 'left' });
        });
        fade(ctx, p.ones * (1 - p.tgt), () => vec(ctx, PW.X(3), PW.Y(0), PW.X(2), PW.Y(1), K.w, { width: 1.8, dash: [5, 4], head: 8 }));
        fade(ctx, p.tgt, () => {
          vec(ctx, PW.X(-1), PW.Y(1), PW.X(2), PW.Y(1), K.w, { width: 1.8, dash: [5, 4], head: 8 });
          tx(ctx, 'w_{1} = y - x_{2}', PW.X(0.4), PW.Y(1) - 13, { size: 13.5, color: K.w });
        });
        vec(ctx, ...O, PW.X(3), PW.Y(0), K.w, { width: 2.6 });
        tx(ctx, 'w_{1}', PW.X(3) - 4, PW.Y(0) + 17, { size: 14.5, color: K.w });
        vec(ctx, ...O, PW.X(-1), PW.Y(1), K.w, { width: 2.6 });
        tx(ctx, p.tgt > 0.5 ? 'w_{2} = x_{2}' : 'w_{2}', PW.X(-1) - 6, PW.Y(1) - 4, { size: 14.5, color: K.w, align: 'right' });
        vec(ctx, ...O, PW.X(2), PW.Y(1), K.hi, { width: 3.2 });
        tx(ctx, 'y', PW.X(2) + 9, PW.Y(1) - 8, { size: 15.5, color: K.hi, align: 'left' });
        // M(T) and the algebra
        tx(ctx, 'v_{1}', 432, 340, { size: 13.5, color: K.v }); tx(ctx, 'v_{2}', 476, 340, { size: 13.5, color: K.v });
        tx(ctx, 'M(T) =', 400, 386, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 410, 352, [['1', '1'], ['1', '1']], { cw: 44, ch: 34, size: 17, bg: () => (Math.max(p.ones, p.tgt) > 0.5 ? K.hi : null) });
        tx(ctx, 'w_{1}', 512, 369, { size: 13.5, color: K.w, align: 'left' }); tx(ctx, 'w_{2}', 512, 403, { size: 13.5, color: K.w, align: 'left' });
        const cx = 725;
        fade(ctx, 1 - p.ones, () => {
          tx(ctx, 'v_{1} = (1, 0),  v_{2} = (2, 1);   w_{1} = (3, 0),  w_{2} = (-1, 1)', cx, 356, { size: 14 });
          tx(ctx, 'Tv_{1} = Tv_{2} = (2, 1) = y = 1w_{1} + 1w_{2}', cx, 384, { size: 14.5, color: K.w });
          tx(ctx, 'with these bases every entry of M(T) is 1', cx, 414, { size: 14, font: 'sans', color: C.GREY_B });
        });
        fade(ctx, p.ones * (1 - p.dom), () => {
          tx(ctx, '(⇐)  every column of M(T) is (1, 1):', cx, 356, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'Tv_{1} = Tv_{2} = w_{1} + w_{2} = y ≠ 0', cx, 384, { size: 14.5, color: K.w });
          tx(ctx, 'range T = span(y), so dim range T = 1', cx, 414, { size: 14.5, font: 'sans', color: K.s });
        });
        fade(ctx, p.dom * (1 - p.tgt), () => {
          tx(ctx, '(⇒)  Tu_{1} = y with u_{1} = (1, 0);  null T = span(z_{2}), z_{2} = (1, 1)', cx, 356, { size: 14, color: C.GREY_A });
          tx(ctx, 'v_{1} = u_{1} = (1, 0),   v_{2} = u_{1} + z_{2} = (2, 1)', cx, 384, { size: 14.5, color: K.v });
          tx(ctx, 'Tv_{2} = Tu_{1} + Tz_{2} = y + 0 = y', cx, 414, { size: 14.5, color: K.w });
        });
        fade(ctx, p.tgt, () => {
          tx(ctx, 'extend y = (2, 1) by x_{2} = (-1, 1) to a basis of W', cx, 356, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'w_{1} = y - x_{2} = (3, 0),   w_{2} = x_{2} = (-1, 1)', cx, 384, { size: 14.5, color: K.w });
          tx(ctx, 'w_{1} + w_{2} = y = Tv_{k}:  every entry of M(T) is 1', cx, 414, { size: 14.5, font: 'sans', color: K.hi });
        });
      });
    }, { eA: 1, eB: 0, drop: 0, ones: 0, dom: 0, tgt: 0 });
    const n = F.note(s, 'Clearly #(nonzero entries of M(T)) ≥ q.');
    s.step('3C.1 Fix any bases v<sub>1</sub>, …, v<sub>n</sub> of V and w<sub>1</sub>, …, w<sub>m</sub> of W; let q = #(columns of M(T) having ≥ 1 nonzero entry).', t => {
      F.say(t, n, 'Clearly #(nonzero entries of M(T)) ≥ q.');
    });
    s.step('3C.1 Zero columns correspond to Tv<sub>k</sub> = 0, and such 0 vectors can be dropped from the spanning list Tv<sub>1</sub>, …, Tv<sub>n</sub> of range T.', t => {
      t.to(L, { drop: 1 }, { dur: 1.1 });
      F.say(t, n, 'leaves q vectors spanning range T → by Theorem 2.22, q ≥ dim range T.');
    });
    s.step('3C.2 (⇐): Suppose all m·n entries of M(T) equal 1 (m = dim W ≥ 1, n = dim V ≥ 1)', t => {
      t.to(L, { eA: 0, eB: 1, ones: 1 }, { dur: 1.1 });
      F.say(t, n, 'Then Tv_{1} = ⋯ = Tv_{n} = w_{1} + ⋯ + w_{m} ≠ 0, so range T = span(w_{1} + ⋯ + w_{m}) has dimension 1.');
    });
    s.step('3C.2 (⇒) Domain basis: dim range T = 1 ⇒ pick u<sub>1</sub> with Tu<sub>1</sub> = y ≠ 0 and a basis z<sub>2</sub>, …, z<sub>n</sub> of null T (dim n − 1).', t => {
      t.to(L, { dom: 1 }, { dur: 1.1 });
      F.say(t, n, 'Set v_{1} = u_{1} and v_{k} = u_{1} + z_{k} (k = 2, …, n): basis of V satisfying Tv_{k} = y for every k.');
    });
    s.step('3C.2 (⇒) Target basis: extend y to basis y, x<sub>2</sub>, …, x<sub>m</sub> of W; set w<sub>1</sub> = y − (x<sub>2</sub>+…+x<sub>m</sub>), w<sub>j</sub> = x<sub>j</sub> for j ≥ 2.', t => {
      t.to(L, { tgt: 1 }, { dur: 1.1 });
      F.say(t, n, 'Then w_{1}, …, w_{m} is a basis of W and w_{1} + w_{2} + ⋯ + w_{m} = y = Tv_{k} → M(T) has every entry equal to 1.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3C.3
  (function () {
    if (!document.getElementById('s-3c3-linearity-of-matrix-map')) return;
    const s = new Scene('#s-3c3-linearity-of-matrix-map');
    F.title(s, 'Exercise 3C.3: coordinates of Sv_{k} + Tv_{k} and λTv_{k} give M(S + T) = M(S) + M(T) and M(λT) = λM(T)');
    // W = R^2 with the oblique basis w_1 = (1, 0), w_2 = (0.6, 1); column k = 1 of A = M(S), C = M(T)
    const P = plane({ x: 40, y: 84, w: 420, h: 250, xr: [-2.6, 3.4], yr: [-0.6, 2.6], grid: false });
    const W = (a, b) => [a + 0.6 * b, b];                  // a w_1 + b w_2 in R^2
    const pt = (a, b) => { const q = W(a, b); return [P.X(q[0]), P.Y(q[1])]; };
    const A = [['2', '0'], ['1', '-1']], Cm = [['-1', '1'], ['1', '2']];
    const SUM = [['1', '1'], ['2', '1']], TWO = [['-2', '2'], ['2', '4']];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the plane W with its w-lattice
      panel(ctx, 24, 50, 452, 422, { title: 'W = R^{2} with basis w_{1}, w_{2};  column k = 1', color: K.w });
      clipP(ctx, P, () => {
        for (let b = -1; b <= 3; b++) seg(ctx, ...pt(-8, b), ...pt(8, b), '#262b38', { width: 1 });
        for (let a = -6; a <= 6; a++) seg(ctx, ...pt(a, -2), ...pt(a, 4), '#262b38', { width: 1 });
      });
      P.draw(ctx);
      const o = pt(0, 0);
      vec(ctx, ...o, ...pt(1, 0), C.GREY_B, { width: 2, head: 8 }); tx(ctx, 'w_{1}', pt(1, 0)[0] - 4, o[1] + 16, { size: 14, color: C.GREY_B });
      vec(ctx, ...o, ...pt(0, 1), C.GREY_B, { width: 2, head: 8 }); tx(ctx, 'w_{2}', pt(0, 1)[0] - 6, pt(0, 1)[1] - 10, { size: 14, color: C.GREY_B, align: 'right' });
      const dim = 1 - 0.6 * Math.max(p.sum, p.lam);
      // Sv_1 = 2w_1 + 1w_2 and Tv_1 = -1w_1 + 1w_2, with their lattice paths
      fade(ctx, dim * (1 - 0.5 * p.sum), () => {
        seg(ctx, ...o, ...pt(2, 0), K.v, { width: 1.6, dash: [4, 4] }); seg(ctx, ...pt(2, 0), ...pt(2, 1), K.v, { width: 1.6, dash: [4, 4] });
        seg(ctx, ...o, ...pt(-1, 0), K.w, { width: 1.6, dash: [4, 4] }); seg(ctx, ...pt(-1, 0), ...pt(-1, 1), K.w, { width: 1.6, dash: [4, 4] });
      });
      fade(ctx, 0.4 + 0.6 * dim, () => {
        vec(ctx, ...o, ...pt(2, 1), K.v, { width: 3 }); tx(ctx, 'Sv_{1}', pt(2, 1)[0] + 8, pt(2, 1)[1] + 2, { size: 15, color: K.v, align: 'left' });
        vec(ctx, ...o, ...pt(-1, 1), K.w, { width: 3 }); tx(ctx, 'Tv_{1}', pt(-1, 1)[0] - 8, pt(-1, 1)[1] + 4, { size: 15, color: K.w, align: 'right' });
      });
      // (a) the parallelogram and the sum
      fade(ctx, p.sum * (1 - 0.6 * p.lam), () => {
        vec(ctx, ...pt(2, 1), ...pt(1, 2), K.w, { width: 2, dash: [5, 4], head: 8, u: p.sum });
        vec(ctx, ...o, ...pt(1, 2), K.hi, { width: 3.2, u: p.sum });
        tx(ctx, '(S + T)v_{1}', pt(1, 2)[0] + 8, pt(1, 2)[1] - 12, { size: 15, color: K.hi, align: 'left' });
        fade(ctx, p.uniq, () => {
          seg(ctx, ...o, ...pt(1, 0), K.hi, { width: 2.4, dash: [6, 4] }); seg(ctx, ...pt(1, 0), ...pt(1, 2), K.hi, { width: 2.4, dash: [6, 4] });
          dot(ctx, ...pt(1, 0), K.hi, 4); dot(ctx, ...pt(1, 1), K.hi, 4); dot(ctx, ...pt(1, 2), K.hi, 5);
        });
      });
      // (b) doubling Tv_1
      fade(ctx, p.lam, () => {
        vec(ctx, ...pt(-1, 1), ...pt(-2, 2), K.w, { width: 2, dash: [5, 4], head: 8, u: p.lam });
        seg(ctx, ...o, ...pt(-2, 0), K.s, { width: 1.8, dash: [4, 4] }); seg(ctx, ...pt(-2, 0), ...pt(-2, 2), K.s, { width: 1.8, dash: [4, 4] });
        vec(ctx, ...o, ...pt(-2, 2), K.s, { width: 3.2, u: p.lam });
        tx(ctx, '(2T)v_{1}', pt(-2, 2)[0] - 8, pt(-2, 2)[1] - 10, { size: 15, color: K.s, align: 'right' });
      });
      // the sentences under the plane
      tx(ctx, 'column k of M(S), M(T) = coordinates of Sv_{k}, Tv_{k} in w_{1}, w_{2}', 250, 352, { size: 13, font: 'sans', color: C.GREY_B });
      const ln = (a, str, col) => fade(ctx, a, () => tx(ctx, str, 250, 386, { size: 15, color: col }));
      ln(1 - p.sum, 'Sv_{1} = 2w_{1} + 1w_{2},    Tv_{1} = -1w_{1} + 1w_{2}', C.GREY_A);
      ln(p.sum * (1 - p.uniq), '(S + T)v_{1} = (2 + (-1))w_{1} + (1 + 1)w_{2}', K.hi);
      fade(ctx, p.uniq * (1 - p.lam), () => tx(ctx, 'the tip is reached only as 1w_{1} + 2w_{2}', 250, 386, { size: 15, font: 'sans', color: K.hi }));
      ln(p.lam, '(2T)v_{1} = 2(Tv_{1}) = -2w_{1} + 2w_{2}', K.s);
      fade(ctx, p.uniq * (1 - p.lam), () => tx(ctx, 'coordinates in a basis are unique (2.28)', 250, 414, { size: 13.5, font: 'sans', color: C.GREY_A }));
      fade(ctx, p.lam * (1 - p.fin), () => tx(ctx, 'scaling a vector scales each coordinate', 250, 414, { size: 13.5, font: 'sans', color: C.GREY_A }));
      fade(ctx, p.fin, () => tx(ctx, 'the same holds in every column k', 250, 414, { size: 13.5, font: 'sans', color: C.GREY_A }));
      fade(ctx, p.fin, () => tx(ctx, 'M(S + T) = M(S) + M(T),    M(λT) = λM(T)', 250, 446, { size: 16, color: K.hi }));
      // ---- right: the matrices
      panel(ctx, 492, 50, 444, 422, { title: 'the matrices, column 1 highlighted', color: K.T });
      const col1 = c => (r, cc) => (cc === 0 ? c : null);
      tx(ctx, 'A = M(S)', 580, 92, { size: 15, color: K.v });
      matrix(ctx, 536, 106, A, { cw: 44, ch: 32, size: 16, bg: col1(K.v) });
      tx(ctx, 'C = M(T)', 820, 92, { size: 15, color: K.w });
      matrix(ctx, 776, 106, Cm, { cw: 44, ch: 32, size: 16, bg: col1(K.w) });
      tx(ctx, '+', 700, 138, { size: 20, color: C.GREY_B });
      fade(ctx, p.sum, () => tx(ctx, 'column 1 of A + C:  (2 + (-1), 1 + 1) = (1, 2)', 714, 196, { size: 14.5, font: 'sans', color: K.hi }));
      fade(ctx, 0.25 + 0.75 * p.uniq, () => {
        tx(ctx, 'M(S + T) =', 690, 252, { size: 15, color: K.hi, align: 'right' });
        matrix(ctx, 702, 220, p.uniq > 0.02 ? SUM : [['?', '?'], ['?', '?']], { cw: 44, ch: 32, size: 16, bg: col1(K.hi) });
        tx(ctx, '= A + C', 806, 252, { size: 15, color: C.GREY_A, align: 'left' });
        fade(ctx, p.uniq, () => tx(ctx, 'entry (j, k) is A_{j,k} + C_{j,k}', 714, 302, { size: 14, font: 'sans', color: C.GREY_A }));
      });
      fade(ctx, 0.25 + 0.75 * p.lam, () => {
        tx(ctx, 'M(2T) =', 690, 366, { size: 15, color: K.s, align: 'right' });
        matrix(ctx, 702, 334, p.lam > 0.02 ? TWO : [['?', '?'], ['?', '?']], { cw: 44, ch: 32, size: 16, bg: col1(K.s) });
        tx(ctx, '= 2C', 806, 366, { size: 15, color: C.GREY_A, align: 'left' });
        fade(ctx, p.lam, () => tx(ctx, 'λ = 2:  entry (j, k) is λC_{j,k}', 714, 416, { size: 14, font: 'sans', color: C.GREY_A }));
      });
      fade(ctx, p.fin, () => tx(ctx, 'so M : L(V, W) → F^{m,n} is linear', 714, 448, { size: 14.5, color: K.s, font: 'sans' }));
    }, { sum: 0, uniq: 0, lam: 0, fin: 0 });
    const n = F.note(s, 'By Definition 3.31, Sv_{k} = Σ_{j=1}^{m} A_{j,k} w_{j} and Tv_{k} = Σ_{j=1}^{m} C_{j,k} w_{j}.');
    s.step('3C.3 Setup: fix basis v<sub>1</sub>, …, v<sub>n</sub> of V and basis w<sub>1</sub>, …, w<sub>m</sub> of W; let A = M(S) and C = M(T)', t => {
      F.say(t, n, 'By Definition 3.31, Sv_{k} = Σ_{j=1}^{m} A_{j,k} w_{j} and Tv_{k} = Σ_{j=1}^{m} C_{j,k} w_{j}.');
    });
    s.step('3C.3(a): Evaluate (S + T)v<sub>k</sub> = Sv<sub>k</sub> + Tv<sub>k</sub> via Definition 3.5 and regroup on w<sub>1</sub>, …, w<sub>m</sub>', t => {
      t.to(L, { sum: 1 }, { dur: 1.2 });
      F.say(t, n, '(S + T)v_{k} = (A_{1,k} + C_{1,k})w_{1} + ⋯ + (A_{m,k} + C_{m,k})w_{m}.');
    });
    s.step('3C.3(a): Because w<sub>1</sub>, …, w<sub>m</sub> is a basis of W, expansion scalars are unique (2.28)', t => {
      t.to(L, { uniq: 1 }, { dur: 1.0 });
      F.say(t, n, 'So (M(S + T))_{j,k} = A_{j,k} + C_{j,k} = (M(S) + M(T))_{j,k} for all j, k, hence M(S + T) = M(S) + M(T).');
    });
    s.step('3C.3(b): Evaluate (λ T)v<sub>k</sub> = λ(Tv<sub>k</sub>) via Definition 3.5 and distribute λ', t => {
      t.to(L, { lam: 1 }, { dur: 1.2 });
      F.say(t, n, '(λ T)v_{k} = (λ C_{1,k})w_{1} + ⋯ + (λ C_{m,k})w_{m}.');
    });
    s.step('3C.3(b): Uniqueness on w<sub>1</sub>, …, w<sub>m</sub> gives (M(λ T))<sub>j,k</sub> = λ C<sub>j,k</sub> → M(λ T) = λ M(T).', t => {
      t.to(L, { fin: 1 }, { dur: 0.9 });
      F.say(t, n, 'This shows that M : L(V, W) → F^{m,n} is itself a linear map (in fact an isomorphism, as Section 3D shows).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3C.4 and 3C.5
  (function () {
    if (!document.getElementById('s-3c4-3c5-canonical-diagonal-01')) return;
    const s = new Scene('#s-3c4-3c5-canonical-diagonal-01');
    F.title(s, 'Exercises 3C.4-3C.5: choose both bases so that M(T) is diagonal 0-1 with dim range T ones');
    const OLD = [['0', '1', '0', '0'], ['0', '0', '2', '0'], ['0', '0', '0', '3']];
    const NEW = [['1', '0', '0', '0'], ['0', '1', '0', '0'], ['0', '0', '1', '0']];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3C.4, differentiation
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 440, 422, { title: '3C.4:  D : P_{3}(R) → P_{2}(R),  Dp = p′', color: K.p });
        fade(ctx, 1 - 0.55 * p.map, () => {
          tx(ctx, 'standard bases 1, x, x^{2}, x^{3} and 1, x, x^{2} (3.33):', 244, 96, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'M(D) =', 156, 147, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 164, 108, OLD, { cw: 40, ch: 26, size: 15, color: (r, c) => (OLD[r][c] === '0' ? C.GREY_C : K.p), bg: (r, c) => (OLD[r][c] !== '0' ? K.p : null) });
        });
        tx(ctx, 'divide x^{k} by k, and put null D = span(1) last:', 244, 208, { size: 13.5, font: 'sans', color: C.GREY_A });
        const xs = i => 48 + i * 100;
        ['v_{1} = x', 'v_{2} = x^{2}/2', 'v_{3} = x^{3}/3', 'v_{4} = 1'].forEach((h, i) => slot(ctx, xs(i), 224, h, i === 3 ? K.bad : K.p, { cw: 92, ch: 36 }));
        fade(ctx, p.map, () => {
          for (let i = 0; i < 3; i++) vec(ctx, xs(i) + 46, 264, xs(i) + 46, 314, K.T, { width: 2.4, u: p.map });
          vec(ctx, xs(3) + 46, 264, xs(3) + 46, 318, K.bad, { width: 2.4, u: p.map });
          tx(ctx, 'D', xs(0) + 58, 289, { size: 14.5, color: K.T, align: 'left' });
          ['w_{1} = 1', 'w_{2} = x', 'w_{3} = x^{2}'].forEach((h, i) => slot(ctx, xs(i), 318, h, K.w, { cw: 92, ch: 36 }));
          tx(ctx, '0', xs(3) + 46, 334, { size: 18, color: K.bad });
          tx(ctx, 'M(D) =', 120, 419, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 128, 380, NEW, { cw: 40, ch: 26, size: 15, color: (r, c) => (NEW[r][c] === '0' ? C.GREY_C : C.WHITE), bg: (r, c) => (NEW[r][c] === '1' ? K.hi : null) });
          tx(ctx, 'columns e_{1}, e_{2}, e_{3}, 0', 300, 419, { size: 14, color: C.GREY_B, align: 'left' });
        });
      });
      // ---- right: 3C.5, a general T with n = 4, m = 3, r = 2
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 50, 456, 422, { title: '3C.5: general T (n = 4, m = 3, r = 2 shown)', color: K.v });
        const xs = i => 548 + i * 84, sw = Math.sin(Math.PI * p.swap);
        tx(ctx, 'V', 532, 138, { size: 16, color: K.v, bold: true, align: 'right' });
        const items = [['u_{1}', 0, 2, K.bad, 1], ['u_{2}', 1, 3, K.bad, 1], ['v_{1}', 2, 0, K.v, -1], ['v_{2}', 3, 1, K.v, -1]];
        items.forEach(([h, a, b, col, dir]) => slot(ctx, xs(lerp(a, b, p.swap)), 120 + dir * 24 * sw, h, col, { cw: 76, ch: 36, size: 15 }));
        const uc = xs(lerp(0, 2, p.swap)) + 80, vc = xs(lerp(2, 0, p.swap)) + 80;
        fade(ctx, 1 - p.tm, () => {
          tx(ctx, 'basis of null T', uc, 172, { size: 13.5, font: 'sans', color: K.bad });
          tx(ctx, 'extension (2.32)', vc, 172, { size: 13.5, font: 'sans', color: K.v });
          tx(ctx, 'n = dim V = 4,  m = dim W = 3,  r = dim range T = 2', 708, 222, { size: 14, color: C.GREY_A });
          tx(ctx, 'dim null T = n - r = 2  (3.21)', 708, 250, { size: 14, color: K.s });
        });
        fade(ctx, p.tm, () => {
          for (let i = 0; i < 2; i++) vec(ctx, xs(i) + 38, 160, xs(i) + 38, 256, K.T, { width: 2.4, u: p.tm });
          for (let i = 2; i < 4; i++) vec(ctx, xs(i) + 38, 160, xs(i) + 38, 206, K.bad, { width: 2.2, u: p.tm });
          tx(ctx, 'T', xs(0) + 50, 208, { size: 15, color: K.T, align: 'left' });
          tx(ctx, '0', xs(2) + 38, 220, { size: 18, color: K.bad }); tx(ctx, '0', xs(3) + 38, 220, { size: 18, color: K.bad });
          tx(ctx, 'W', 532, 278, { size: 16, color: K.w, bold: true, align: 'right' });
          slot(ctx, xs(0), 260, p.ext > 0.5 ? 'w_{1}' : 'Tv_{1}', K.w, { cw: 76, ch: 36, size: 15 });
          slot(ctx, xs(1), 260, p.ext > 0.5 ? 'w_{2}' : 'Tv_{2}', K.w, { cw: 76, ch: 36, size: 15 });
          fade(ctx, 1 - p.ext, () => tx(ctx, 'a basis of range T (proof of 3.21)', xs(0) + 80, 314, { size: 13.5, font: 'sans', color: K.w }));
        });
        fade(ctx, p.ext, () => {
          slot(ctx, xs(2), 260, 'w_{3}', C.GREY_B, { cw: 76, ch: 36, size: 15 });
          tx(ctx, 'w_{1} = Tv_{1},  w_{2} = Tv_{2}', xs(0) + 80, 314, { size: 14, color: K.w });
          tx(ctx, 'extension (2.32)', xs(2) + 38, 314, { size: 13.5, font: 'sans', color: C.GREY_B });
          const mx = 556, my = 356, cw = 44, ch = 30;
          ['v_{1}', 'v_{2}', 'u_{1}', 'u_{2}'].forEach((h, c) => tx(ctx, h, mx + c * cw + cw / 2, my - 12, { size: 13.5, color: c < 2 ? K.v : K.bad }));
          ['w_{1}', 'w_{2}', 'w_{3}'].forEach((h, r) => tx(ctx, h, mx - 8, my + r * ch + ch / 2 + 1, { size: 13.5, color: K.w, align: 'right' }));
          matrix(ctx, mx, my, [['1', '0', '0', '0'], ['0', '1', '0', '0'], ['0', '0', '0', '0']], {
            cw, ch, size: 16, color: (r, c) => (r === c && c < 2 ? C.WHITE : C.GREY_C), bg: (r, c) => (r === c && c < 2 ? K.hi : (c >= 2 ? K.bad : null))
          });
          tx(ctx, 'Tv_{k} = w_{k}:  1 at (k, k)', 832, 372, { size: 14, font: 'sans', color: K.hi });
          tx(ctx, 'Tu_{j} = 0:  zero columns', 832, 400, { size: 14, font: 'sans', color: K.bad });
          tx(ctx, 'r = 2 ones, so 3C.1 is sharp', 832, 428, { size: 13.5, font: 'sans', color: K.s });
        });
      });
    }, { eA: 1, eB: 0, map: 0, swap: 0, tm: 0, ext: 0 });
    const n = F.note(s, 'Put null D = span(1) last and divide monomials by k: domain basis v_{1}=x, v_{2}=x^{2}/2, v_{3}=x^{3}/3, v_{4}=1.');
    s.step('3C.4 Compare with 3.33: in standard bases 1,x,x<sup>2</sup>,x<sup>3</sup> → 1,x,x<sup>2</sup>, M(D) had 1,2,3 on the superdiagonal.', t => {
      F.say(t, n, 'Put null D = span(1) last and divide monomials by k: domain basis v_{1}=x, v_{2}=x^{2}/2, v_{3}=x^{3}/3, v_{4}=1.');
    });
    s.step('3C.4 Keep target basis w<sub>1</sub>=1, w<sub>2</sub>=x, w<sub>3</sub>=x<sup>2</sup>: Dv<sub>1</sub>=w<sub>1</sub>, Dv<sub>2</sub>=w<sub>2</sub>, Dv<sub>3</sub>=w<sub>3</sub>, Dv<sub>4</sub>=0', t => {
      t.to(L, { map: 1 }, { dur: 1.2 });
      F.say(t, n, 'Columns of M(D) are e_{1}, e_{2}, e_{3}, 0 → [[1,0,0,0],[0,1,0,0],[0,0,1,0]], as required.');
    });
    s.step('3C.5 General T ∈ L(V, W): let n = dim V, m = dim W, r = dim range T (so dim null T = n − r).', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      F.say(t, n, 'Pick basis u_{1}, …, u_{n−r} of null T and extend via 2.32 to u_{1}, …, u_{n−r}, v_{1}, …, v_{r} of V.');
    });
    s.step("3C.5 Reorder domain basis to put v's first: B<sub>V</sub> = (v<sub>1</sub>, …, v<sub>r</sub>, u<sub>1</sub>, …, u<sub>n−r</sub>)", t => {
      t.to(L, { swap: 1 }, { dur: 1.2 });
      t.then(0.1);
      t.to(L, { tm: 1 }, { dur: 1.0 });
      F.say(t, n, 'By the proof of Theorem 3.21, Tv_{1}, …, Tv_{r} is a basis of range T (hence linearly independent in W).');
    });
    s.step('3C.5 Extend w<sub>1</sub>=Tv<sub>1</sub>, …, w<sub>r</sub>=Tv<sub>r</sub> via 2.32 to basis B<sub>W</sub> = (w<sub>1</sub>, …, w<sub>r</sub>, w<sub>r+1</sub>, …, w<sub>m</sub>) of W.', t => {
      t.to(L, { ext: 1 }, { dur: 1.1 });
      F.say(t, n, 'Cols 1, …, r have 1 on diagonal (Tv_{k} = w_{k}); cols r+1, …, n are 0 (Tu_{j} = 0) → M(T) has the required 0-1 form.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3C.6 and 3C.7
  (function () {
    if (!document.getElementById('s-3c6-3c7-one-sided-clearing')) return;
    const s = new Scene('#s-3c6-3c7-one-sided-clearing');
    F.title(s, 'Exercises 3C.6-3C.7: fix one basis and choose the other to clear column 1 or row 1 of M(T)');
    const PL = plane({ x: 44, y: 84, w: 400, h: 226, xr: [-1.4, 2.6], yr: [-0.8, 2.0] });
    const PR = plane({ x: 496, y: 84, w: 424, h: 230, xr: [-2.2, 2.6], yr: [-1.5, 1.8] });
    const phi = (x, y) => x + 2 * y;                        // the first-row functional of the example
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3C.6 in W = R^2
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 440, 422, { title: '3C.6: v_{1}, .., v_{m} fixed, choose w_{1}, .., w_{n} (n = 2 shown)', color: K.w });
        PL.draw(ctx);
        tx(ctx, 'W', PL.x + 12, PL.y + 14, { size: 16, color: K.w, bold: true });
        const o = [PL.X(0), PL.Y(0)];
        fade(ctx, 1 - p.c2, () => {
          vec(ctx, ...o, PL.X(1), PL.Y(0), C.GREY_B, { width: 2.2 }); tx(ctx, 'w_{1}', PL.X(1), PL.Y(0) + 16, { size: 14, color: C.GREY_B });
          vec(ctx, ...o, PL.X(0), PL.Y(1), C.GREY_B, { width: 2.2 }); tx(ctx, 'w_{2}', PL.X(0) - 8, PL.Y(1), { size: 14, color: C.GREY_B, align: 'right' });
          tx(ctx, 'any basis of W', PL.X(1.1), PL.Y(1.2), { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
          dot(ctx, ...o, K.bad, 6);
          tx(ctx, 'Tv_{1} = 0', o[0] + 10, o[1] + 16, { size: 14.5, color: K.bad, align: 'left' });
        });
        fade(ctx, p.c2, () => {
          vec(ctx, ...o, PL.X(-0.5), PL.Y(1), K.w, { width: 2.4 });
          tx(ctx, 'w_{2} (extension, 2.32)', PL.X(-0.5) - 6, PL.Y(1) - 14, { size: 13.5, color: K.w, align: 'left' });
          const q = [lerp(0, 1.5, p.c2), lerp(0, 1, p.c2)];
          vec(ctx, ...o, PL.X(q[0]), PL.Y(q[1]), K.hi, { width: 3.2 });
          tx(ctx, 'w_{1} = Tv_{1}', PL.X(q[0]) + 8, PL.Y(q[1]) - 8, { size: 15, color: K.hi, align: 'left' });
        });
        tx(ctx, 'M(T)', 100, 340, { size: 15, color: K.T });
        const mat = (a, cells) => fade(ctx, a, () => matrix(ctx, 52, 356, cells, { cw: 48, ch: 34, size: 17, color: (r, c) => (c === 1 ? C.GREY_C : C.WHITE), bg: (r, c) => (c === 0 ? K.hi : null) }));
        mat(1 - p.c2, [['0', '∗'], ['0', '∗']]);
        mat(p.c2, [['1', '∗'], ['0', '∗']]);
        tx(ctx, 'column 1', 76, 440, { size: 13, font: 'sans', color: K.hi });
        const cx = 300;
        fade(ctx, 1 - p.c2, () => {
          tx(ctx, 'Case 1:  Tv_{1} = 0', cx, 360, { size: 15, font: 'sans', color: K.bad });
          tx(ctx, 'Tv_{1} = 0w_{1} + 0w_{2}', cx, 390, { size: 15, color: C.GREY_A });
          tx(ctx, 'column 1 is 0 for every basis of W', cx, 420, { size: 13.5, font: 'sans', color: C.GREY_A });
        });
        fade(ctx, p.c2, () => {
          tx(ctx, 'Case 2:  w_{1} = Tv_{1} ≠ 0 is independent', cx, 360, { size: 14.5, font: 'sans', color: K.hi });
          tx(ctx, 'extend to a basis w_{1}, w_{2} of W (2.32)', cx, 390, { size: 14.5, font: 'sans', color: K.w });
          tx(ctx, 'Tv_{1} = 1w_{1} + 0w_{2}: column 1 is e_{1}', cx, 420, { size: 14.5, color: C.GREY_A });
        });
      });
      // ---- right: 3C.7 in V = R^2, level lines of phi
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 50, 456, 422, { title: '3C.7: w_{1}, .., w_{n} fixed, choose v_{1}, .., v_{m} (m = 2 shown)', color: K.phi });
        PR.draw(ctx);
        tx(ctx, 'V', PR.x + 12, PR.y + 14, { size: 16, color: K.v, bold: true });
        clipP(ctx, PR, () => {
          for (let c = -4; c <= 6; c++) {
            const nul = c === 0;
            const col = nul && p.split > 0.5 ? K.bad : K.phi;
            seg(ctx, PR.X(c + 3.4), PR.Y(-1.7), PR.X(c - 4), PR.Y(2.0), col, { width: nul ? 1.6 + 2 * p.split : 1.3 });
          }
        });
        fade(ctx, 0.35 + 0.65 * p.phi, () => {
          for (let c = 0; c <= 5; c++) {
            const y = (c - 2.6) / 2;
            tx(ctx, 'φ = ' + c, PR.X(2.6) + 4, PR.Y(y), { size: 13, color: c === 0 && p.split > 0.5 ? K.bad : K.phi, align: 'left' });
          }
        });
        const o = [PR.X(0), PR.Y(0)];
        fade(ctx, clamp(p.pick * 3), () => {
          vec(ctx, ...o, PR.X(1), PR.Y(1), K.v, { width: 2, dash: [5, 4] });
          tx(ctx, 'u:  φ(u) = 3', PR.X(1) + 8, PR.Y(1) - 10, { size: 14, color: K.v, align: 'left' });
          const k = clamp((p.pick - 0.35) / 0.65), q = lerp(1, 1 / 3, k);
          vec(ctx, ...o, PR.X(q), PR.Y(q), K.hi, { width: 3.2, head: 9 });
          fade(ctx, k, () => tx(ctx, 'v_{1} = u/3', PR.X(1 / 3) - 12, PR.Y(1 / 3) - 2, { size: 14.5, color: K.hi, align: 'right' }));
        });
        fade(ctx, p.split, () => {
          vec(ctx, ...o, PR.X(2), PR.Y(-1), K.v, { width: 3, u: p.split });
          tx(ctx, 'v_{2} = (2, -1)', PR.X(2) - 6, PR.Y(-1) + 16, { size: 14, color: K.v, align: 'right' });
          tx(ctx, 'null φ', PR.X(-1.9), PR.Y(0.95) - 14, { size: 14.5, color: K.bad, align: 'left' });
        });
        tx(ctx, 'M(T)', 584, 340, { size: 15, color: K.T });
        const mat = (a, cells) => fade(ctx, a, () => matrix(ctx, 520, 356, cells, { cw: 64, ch: 34, size: 15.5, color: (r) => (r === 1 ? C.GREY_C : C.WHITE), bg: (r) => (r === 0 ? K.phi : null) }));
        mat(1 - p.split, [['φ(v_{1})', 'φ(v_{2})'], ['∗', '∗']]);
        mat(p.split, [['1', '0'], ['∗', '∗']]);
        tx(ctx, 'row 1', 584, 440, { size: 13, font: 'sans', color: K.phi });
        const cx = 800;
        fade(ctx, 1 - p.pick, () => {
          tx(ctx, 'Tv = c_{1}(v)w_{1} + c_{2}(v)w_{2}', cx, 352, { size: 14.5, color: K.w });
          tx(ctx, 'φ(v) = c_{1}(v), a linear functional', cx, 380, { size: 14.5, font: 'sans', color: K.phi });
          tx(ctx, 'here φ(x, y) = x + 2y', cx, 408, { size: 14.5, font: 'sans', color: K.phi });
          tx(ctx, 'entry (1, k) of M(T) is φ(v_{k})', cx, 436, { size: 14, font: 'sans', color: C.GREY_A });
        });
        fade(ctx, p.pick * (1 - p.split), () => {
          tx(ctx, 'Case 1: φ = 0 gives row 1 = 0', cx, 352, { size: 14.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'Case 2: φ(u) = 3 ≠ 0 for u = (1, 1)', cx, 380, { size: 14.5, font: 'sans', color: K.phi });
          tx(ctx, 'v_{1} = (1/3)u = (1/3, 1/3)', cx, 408, { size: 14.5, color: K.hi });
          tx(ctx, 'φ(v_{1}) = 1/3 + 2/3 = 1', cx, 436, { size: 14.5, color: K.hi });
        });
        fade(ctx, p.split, () => {
          tx(ctx, 'V = span(v_{1}) ⊕ null φ  (3B.30)', cx, 352, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'v_{2} = (2, -1):  φ(v_{2}) = 2 - 2 = 0', cx, 380, { size: 14.5, color: K.v });
          tx(ctx, 'row 1 = (φ(v_{1}), φ(v_{2}))', cx, 408, { size: 14.5, color: K.phi });
          tx(ctx, '= (1, 0)', cx, 436, { size: 15, color: K.hi });
        });
      });
    }, { eA: 1, eB: 0, c2: 0, phi: 0, pick: 0, split: 0 });
    const n = F.note(s, 'Case 1 (Tv_{1} = 0): for any basis w_{1}, …, w_{n} of W, Tv_{1} = 0·w_{1} + ⋯ + 0·w_{n}, so column 1 of M(T) is 0.');
    s.step('3C.6 Given fixed basis v<sub>1</sub>, …, v<sub>m</sub> of V: inspect single vector Tv<sub>1</sub> in W', t => {
      F.say(t, n, 'Case 1 (Tv_{1} = 0): for any basis w_{1}, …, w_{n} of W, Tv_{1} = 0·w_{1} + ⋯ + 0·w_{n}, so column 1 of M(T) is 0.');
    });
    s.step('3C.6 Case 2 (Tv<sub>1</sub> ≠ 0): the length-1 list w<sub>1</sub> = Tv<sub>1</sub> is linearly independent in W (2A.4a)', t => {
      t.to(L, { c2: 1 }, { dur: 1.2 });
      F.say(t, n, 'Extend w_{1} via 2.32 to basis w_{1}, w_{2}, …, w_{n} of W → Tv_{1} = 1·w_{1} + 0·w_{2} + ⋯ + 0·w_{n}, so column 1 is e_{1}.');
    });
    s.step('3C.7 Dual problem (basis w<sub>1</sub>, …, w<sub>n</sub> of W is fixed): for each v ∈ V, write Tv = c<sub>1</sub>(v)w<sub>1</sub> + ⋯ + c<sub>n</sub>(v)w<sub>n</sub>.', t => {
      t.to(L, { eA: 0, eB: 1, phi: 1 }, { dur: 1.0 });
      F.say(t, n, 'Define φ : V → F by φ(v) = c_{1}(v); uniqueness on w_{1}, …, w_{n} makes φ a linear functional on V.');
    });
    s.step('3C.7 Notice entry (1, k) of M(T) is literally φ(v<sub>k</sub>); Case 1 (φ = 0): any basis of V gives a zero first row.', t => {
      t.to(L, { pick: 1 }, { dur: 1.5 });
      F.say(t, n, 'Case 2 (φ ≠ 0): pick u ∈ V with φ(u) ≠ 0 and scale v_{1} = (1 / φ(u)) u, so φ(v_{1}) = 1.');
    });
    s.step('3C.7 By Exercise 3B.30, V = span(v<sub>1</sub>) ⊕ null φ; pick basis v<sub>2</sub>, …, v<sub>m</sub> of null φ', t => {
      t.to(L, { split: 1 }, { dur: 1.2 });
      F.say(t, n, 'By 2B.10, v_{1}, v_{2}, …, v_{m} is a basis of V with φ(v_{1}) = 1 and φ(v_{k}) = 0 (k ≥ 2) → row 1 is (1, 0, …, 0).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3C.8 and 3C.9
  (function () {
    if (!document.getElementById('s-3c8-3c9-row-product-identities')) return;
    const s = new Scene('#s-3c8-3c9-row-product-identities');
    F.title(s, 'Exercises 3C.8-3C.9: row j of AB is A_{j,.}B, and aB is a combination of the rows of B');
    const A = [['1', '2', '0'], ['3', '-1', '2']];
    const B = [['2', '1', '0'], ['0', '1', '3'], ['1', '-1', '2']];
    const AB = [['2', '3', '6'], ['8', '0', '1']];
    const a = ['3', '-1', '2'];
    const scaled = [['6', '3', '0'], ['0', '-1', '-3'], ['2', '-2', '4']];
    const RC = [K.v, K.w, K.U];                             // colours of the rows of B
    const L = F.layer(s, (ctx, p) => {
      const kOn = Math.max(p.k8, p.k9) > 0.5 && p.fin < 0.5;
      // ---- top: 3C.8
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 912, 202, { title: '3C.8:  row j = 2 of AB, with A 2-by-3 and B 3-by-3 (m = 2, n = 3, p = 3)', color: K.T });
        matrix(ctx, 70, 116, A, { cw: 42, ch: 32, size: 16, color: () => K.T, bg: r => (r === 1 ? K.hi : null) });
        tx(ctx, 'A', 133, 200, { size: 16, color: K.T });
        tx(ctx, '·', 214, 148, { size: 22, color: C.GREY_B });
        matrix(ctx, 230, 100, B, { cw: 42, ch: 32, size: 16, color: r => RC[r], bg: (r, c) => (p.k8 > 0.5 && c === 1 ? K.hi : null) });
        tx(ctx, 'B', 293, 216, { size: 16, color: K.w });
        tx(ctx, '=', 376, 148, { size: 20, color: C.GREY_B });
        matrix(ctx, 396, 116, AB, { cw: 42, ch: 32, size: 16, bg: (r, c) => (r === 1 ? (p.k8 > 0.5 && c === 1 ? K.s : K.hi) : null) });
        tx(ctx, 'AB', 459, 200, { size: 16, color: C.WHITE });
        tx(ctx, 'A_{2,.}', 640, 92, { size: 15, color: K.hi });
        slots(ctx, 580, 104, A[1], { cw: 36, ch: 32, gap: 5, color: K.hi, textColor: K.T });
        tx(ctx, '· B =', 730, 120, { size: 16, color: C.GREY_A });
        tx(ctx, '(AB)_{2,.}', 820, 92, { size: 15, color: K.hi });
        slots(ctx, 762, 104, AB[1], { cw: 36, ch: 32, gap: 5, color: i => (p.k8 > 0.5 && i === 1 ? K.s : K.hi) });
        tx(ctx, '1-by-3 times 3-by-3 is 1-by-3, the shape of (AB)_{2,.}', 730, 160, { size: 13.5, font: 'sans', color: C.GREY_A });
        fade(ctx, p.k8, () => {
          tx(ctx, 'k = 2:  (AB)_{2,2} = 3·1 + (-1)·1 + 2·(-1) = 0', 730, 194, { size: 15, color: K.s });
          tx(ctx, 'the same sum is entry (1, 2) of A_{2,.}B (3.41)', 730, 222, { size: 13.5, font: 'sans', color: C.GREY_A });
        });
      });
      // ---- bottom: 3C.9
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 24, 262, 912, 210, { title: '3C.9:  aB with a = (3, -1, 2) = A_{2,.}, a combination of the rows of B', color: K.s });
        for (let r = 0; r < 3; r++) {
          const y = 296 + r * 38;
          tx(ctx, 'a_{' + (r + 1) + '}B_{' + (r + 1) + ',.} = ', 214, y + 15, { size: 15, color: RC[r], align: 'right' });
          tx(ctx, a[r] + ' ·', 244, y + 15, { size: 15, color: K.s, align: 'right' });
          slots(ctx, 254, y, B[r], { cw: 40, ch: 30, gap: 5, color: i => (kOn && i === 1 ? K.hi : RC[r]), size: 15 });
          tx(ctx, '=', 410, y + 15, { size: 16, color: C.GREY_B });
          slots(ctx, 428, y, scaled[r], { cw: 40, ch: 30, gap: 5, color: i => (kOn && i === 1 ? K.hi : RC[r]), size: 15 });
        }
        seg(ctx, 428, 412, 558, 412, C.GREY_B, { width: 1.6 });
        tx(ctx, 'sum = aB', 412, 437, { size: 15, color: K.s, align: 'right' });
        slots(ctx, 428, 422, AB[1], { cw: 40, ch: 30, gap: 5, color: i => (kOn && i === 1 ? K.hi : K.s), size: 15 });
        const cx = 752;
        fade(ctx, 1 - p.k9, () => {
          tx(ctx, 'a is 1-by-3 and B is 3-by-3,', cx, 318, { size: 14.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'so aB and a_{1}B_{1,.} + a_{2}B_{2,.} + a_{3}B_{3,.}', cx, 346, { size: 14.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'are both 1-by-3', cx, 374, { size: 14.5, font: 'sans', color: C.GREY_A });
        });
        fade(ctx, p.k9 * (1 - p.fin), () => {
          tx(ctx, 'entry 2 of aB:  a_{1}B_{1,2} + a_{2}B_{2,2} + a_{3}B_{3,2}', cx, 318, { size: 14.5, font: 'sans', color: C.GREY_A });
          tx(ctx, '= 3·1 + (-1)·1 + 2·(-1) = 0', cx, 346, { size: 15, color: K.hi });
          tx(ctx, 'entry 2 of the sum of rows: 3 + (-1) + (-2) = 0', cx, 374, { size: 14.5, font: 'sans', color: K.hi });
        });
        fade(ctx, p.fin, () => {
          tx(ctx, 'row 2 of AB = 3B_{1,.} - 1B_{2,.} + 2B_{3,.}', cx, 318, { size: 15, font: 'sans', color: K.hi });
          tx(ctx, 'so each row of CR is a combination', cx, 346, { size: 14.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'of the c rows of R, hence row rank ≤ c (3.57)', cx, 374, { size: 14.5, font: 'sans', color: K.s });
        });
      });
      fade(ctx, p.fin, () => tx(ctx, '= (AB)_{2,.}', 572, 437, { size: 15.5, color: K.hi, align: 'left' }));
    }, { eA: 1, eB: 0, k8: 0, k9: 0, fin: 0 });
    const n = F.note(s, 'Both sides are 1-by-p row matrices, so it suffices to match entry (1, k) for each k = 1, …, p.');
    s.step('3C.8 Shape check: A is m-by-n, B is n-by-p → (AB)<sub>j,.</sub> is 1-by-p, and (1-by-n A<sub>j,.</sub>)(n-by-p B) is 1-by-p too.', t => {
      F.say(t, n, 'Both sides are 1-by-p row matrices, so it suffices to match entry (1, k) for each k = 1, …, p.');
    });
    s.step('3C.8 Entry (1, k) of (AB)<sub>j,.</sub> is (AB)<sub>j,k</sub> = A<sub>j,1</sub> B<sub>1,k</sub> + ⋯ + A<sub>j,n</sub> B<sub>n,k</sub> by Definition 3.41.', t => {
      t.to(L, { k8: 1 }, { dur: 1.0 });
      F.say(t, n, 'Entry (1, k) of A_{j,.} B multiplies 1-by-n row A_{j,.} by col k of B = A_{j,1} B_{1,k} + ⋯ + A_{j,n} B_{n,k}.');
    });
    s.step('3C.9 Shape check: a = (a<sub>1</sub>, …, a<sub>n</sub>) is 1-by-n and B is n-by-p → both aB and Σ<sub>r=1</sub><sup>n</sup> a<sub>r</sub> B<sub>r,.</sub> are 1-by-p.', t => {
      t.to(L, { eA: 0, eB: 1, k8: 0 }, { dur: 1.0 });
      F.say(t, n, 'Compare entry (1, k) for each k ∈ {1, …, p}.');
    });
    s.step('3C.9 By Definition 3.41, entry (1, k) of aB is a<sub>1</sub> B<sub>1,k</sub> + ⋯ + a<sub>n</sub> B<sub>n,k</sub>', t => {
      t.to(L, { k9: 1 }, { dur: 1.0 });
      F.say(t, n, 'By Definitions 3.34 & 3.36, entry (1, k) of a_{1} B_{1,.} + ⋯ + a_{n} B_{n,.} is a_{1} B_{1,k} + ⋯ + a_{n} B_{n,k}.');
    });
    s.step('Combining 3C.8 + 3C.9 completes Theorem 3.51(b): row j of CR equals C<sub>j,1</sub> R<sub>1,.</sub> + ⋯ + C<sub>j,c</sub> R<sub>c,.</sub>, where c is the number of columns of C.', t => {
      t.to(L, { eA: 1, fin: 1 }, { dur: 1.2 });
      F.say(t, n, 'This is the exact step used in Theorem 3.57 to prove row rank(A) ≤ column rank(A).');
    });
    s.done();
  })();
})();
