/* Axler, Linear Algebra Done Right 4e, ch02x2 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, slots, fade, clamp } = F;
  // Colour key of the book: vector blue, second vector teal, scalar green, subspace purple,
  // polynomial orange, polynomial zero pink, dependent or failed red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, z: C.PINK, bad: C.RED, hi: C.YELLOW };

  // The graph of f on [a, b] in plane P, clipped to the plane's box, drawn up to fraction o.u.
  function curve(ctx, P, f, a, b, color, o = {}) {
    const u = o.u ?? 1;
    if (u <= 0.001) return;
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.lineJoin = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    const n = 200, e = a + (b - a) * u;
    for (let i = 0; i <= n; i++) {
      const x = a + (e - a) * i / n, y = f(x);
      if (i === 0) ctx.moveTo(P.X(x), P.Y(y)); else ctx.lineTo(P.X(x), P.Y(y));
    }
    ctx.stroke();
    ctx.restore();
  }

  // A small cross mark (for a forbidden length).
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }

  // ---------------------------------------------------------------- Scene 1: 2A.11 and 2A.12
  (function () {
    if (!document.getElementById('s-2a11-2a12-sums-and-shifts')) return;
    const s = new Scene('#s-2a11-2a12-sums-and-shifts');
    F.title(s, 'Exercises 2A.11-2A.12: termwise sums can collapse, a uniform shift + w cannot unless w is in the span');
    const A = plane({ x: 44, y: 88, w: 400, h: 262, xr: [-3, 3], yr: [-2.5, 2.5], xlab: 'x_{1}', ylab: 'x_{2}' });
    const B = plane({ x: 500, y: 76, w: 420, h: 300, xr: [-3, 3.4], yr: [-3.3, 3.3], xlab: 'x_{1}', ylab: 'x_{2}' });
    const v1 = [2, 1], v2 = [-1, 2], w = [-0.5, -1.5];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 2A.11, w_k = -v_k
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 420, { title: '2A.11: take w_k = (-1)v_k in R^{2}, m = 2', color: K.bad });
        A.draw(ctx);
        const O = [A.X(0), A.Y(0)];
        vec(ctx, ...O, A.X(v1[0]), A.Y(v1[1]), K.v); tx(ctx, 'v_{1} = (2, 1)', A.X(2) + 6, A.Y(1) - 14, { color: K.v, size: 14, align: 'left' });
        vec(ctx, ...O, A.X(v2[0]), A.Y(v2[1]), K.v); tx(ctx, 'v_{2} = (-1, 2)', A.X(-1) - 6, A.Y(2) - 8, { color: K.v, size: 14, align: 'right' });
        fade(ctx, 1 - 0.6 * p.sum, () => {
          vec(ctx, ...O, A.X(-v1[0]), A.Y(-v1[1]), K.w); tx(ctx, 'w_{1} = (-2, -1)', A.X(-2) - 6, A.Y(-1) + 16, { color: K.w, size: 14, align: 'right' });
          vec(ctx, ...O, A.X(-v2[0]), A.Y(-v2[1]), K.w); tx(ctx, 'w_{2} = (1, -2)', A.X(1) + 8, A.Y(-2) + 6, { color: K.w, size: 14, align: 'left' });
        });
        // the sums: w_k placed at the tip of v_k walks straight back to 0
        vec(ctx, A.X(v1[0]), A.Y(v1[1]), A.X(0), A.Y(0), K.w, { u: p.sum, dash: [6, 4], width: 2.4 });
        vec(ctx, A.X(v2[0]), A.Y(v2[1]), A.X(0), A.Y(0), K.w, { u: p.sum, dash: [6, 4], width: 2.4 });
        fade(ctx, clamp((p.sum - 0.7) / 0.3), () => {
          dot(ctx, ...O, K.bad, 7);
          tx(ctx, 'v_{1} + w_{1} = v_{2} + w_{2} = 0', A.X(0.15), A.Y(-0.45), { color: K.bad, size: 14, align: 'left' });
        });
        tx(ctx, 'v_{1}, v_{2} independent, and w_{1}, w_{2} independent too (2A.10)', 245, 382, { size: 13.5, font: 'sans', color: C.GREY_A });
        fade(ctx, 0.3 + 0.7 * p.sum, () => {
          tx(ctx, 'v_{1} + w_{1}, v_{2} + w_{2} =', 236, 422, { size: 15, color: C.GREY_A, align: 'right' });
          slots(ctx, 248, 404, ['0', '0'], { color: K.bad, cw: 52, ch: 36, textColor: K.bad });
          tx(ctx, '1 · 0 + 0 · 0 = 0: a list containing 0 is dependent (2.18)', 245, 456, { size: 13.5, font: 'sans', color: K.bad });
        });
      });
      // ---- right: 2A.12, the same w added to every v_k
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 52, 450, 420, { title: '2A.12: add the same w to every v_k', color: K.v });
        B.draw(ctx);
        const O = [B.X(0), B.Y(0)];
        const sh = 1 - 0.65 * Math.max(p.reg, p.sol);
        // the shifted list v_k + w, which here lies on one line: dependent
        fade(ctx, p.shift * sh, () => {
          const d = [1.5, -0.5];
          seg(ctx, B.X(-1.25 * d[0]), B.Y(-1.25 * d[1]), B.X(1.25 * d[0]), B.Y(1.25 * d[1]), K.bad, { width: 1.6, dash: [3, 5] });
          vec(ctx, B.X(v1[0]), B.Y(v1[1]), B.X(v1[0] + w[0]), B.Y(v1[1] + w[1]), K.w, { width: 1.8, dash: [5, 4], head: 7 });
          vec(ctx, B.X(v2[0]), B.Y(v2[1]), B.X(v2[0] + w[0]), B.Y(v2[1] + w[1]), K.w, { width: 1.8, dash: [5, 4], head: 7 });
          vec(ctx, ...O, B.X(1.5), B.Y(-0.5), C.BLUE_D, { width: 3.2, u: p.shift });
          vec(ctx, ...O, B.X(-1.5), B.Y(0.5), C.BLUE_D, { width: 3.2, u: p.shift });
          tx(ctx, 'v_{1} + w', B.X(1.8), B.Y(-0.98), { color: C.BLUE_D, size: 14 });
          tx(ctx, 'v_{2} + w', B.X(-1.6), B.Y(0.98), { color: C.BLUE_D, size: 14, align: 'right' });
        });
        vec(ctx, ...O, B.X(v1[0]), B.Y(v1[1]), K.v); tx(ctx, 'v_{1}', B.X(2) + 6, B.Y(1) - 10, { color: K.v, size: 15, align: 'left' });
        vec(ctx, ...O, B.X(v2[0]), B.Y(v2[1]), K.v); tx(ctx, 'v_{2}', B.X(-1) - 6, B.Y(2) - 6, { color: K.v, size: 15, align: 'right' });
        // regroup: (v_1 + v_2) + 2w = 0
        fade(ctx, p.reg * (1 - 0.6 * p.sol), () => {
          vec(ctx, ...O, B.X(1), B.Y(3), K.v, { width: 2.2, dash: [6, 4], u: p.reg });
          tx(ctx, 'a_{1}v_{1} + a_{2}v_{2} = (1, 3)', B.X(1) - 14, B.Y(2.6), { color: K.v, size: 13.5, align: 'right' });
          vec(ctx, ...O, B.X(-1), B.Y(-3), K.s, { width: 2.2, dash: [6, 4], u: p.reg });
          tx(ctx, 'S w = 2w = (-1, -3)', B.X(-1) - 8, B.Y(-3) + 2, { color: K.s, size: 13.5, align: 'right' });
        });
        // w built from -(1/2)v_1 and -(1/2)v_2
        fade(ctx, p.sol, () => {
          vec(ctx, ...O, B.X(-1), B.Y(-0.5), K.v, { width: 2.2, u: p.sol, head: 8 });
          vec(ctx, B.X(-1), B.Y(-0.5), B.X(-0.5), B.Y(-1.5), K.v, { width: 2.2, u: p.sol, head: 8 });
          tx(ctx, '-½v_{1}', B.X(-1) - 6, B.Y(-0.5) - 10, { color: K.v, size: 13.5, align: 'right' });
          tx(ctx, '-½v_{2}', B.X(-0.75) - 10, B.Y(-1.1) + 4, { color: K.v, size: 13.5, align: 'right' });
        });
        vec(ctx, ...O, B.X(w[0]), B.Y(w[1]), p.sol > 0.5 ? K.hi : K.w, { width: 3 });
        tx(ctx, 'w = (-0.5, -1.5)', B.X(w[0]) + 8, B.Y(w[1]) + 6, { color: p.sol > 0.5 ? K.hi : K.w, size: 14, align: 'left' });
        // the algebra under the plane
        fade(ctx, p.shift * (1 - p.reg), () => tx(ctx, 'a_{1} = a_{2} = 1:  (v_{1} + w) + (v_{2} + w) = 0', 705, 398, { size: 14.5, color: C.BLUE_D }));
        fade(ctx, p.reg * (1 - 0.5 * p.sol), () => {
          tx(ctx, '(v_{1} + v_{2}) + 2w = 0,   S = a_{1} + a_{2} = 2', 705, 398, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'S = 0 would leave a_{1}v_{1} + a_{2}v_{2} = 0, all a_{k} = 0', 705, 424, { size: 13.5, font: 'sans', color: K.s });
        });
        fade(ctx, p.sol, () => tx(ctx, 'S ≠ 0:  w = -(1/2)v_{1} - (1/2)v_{2} ∈ span(v_{1}, v_{2})', 705, 454, { size: 14.5, color: K.hi }));
      });
    }, { eA: 1, eB: 0, sum: 0, shift: 0, reg: 0, sol: 0 });
    const n = F.note(s, 'Take any independent v_{1}.v_{m} (m ≥ 1) and set w_{k} = (−1)v_{k}, which is independent too (2A.10).');
    s.step('2A.11 Verdict: false (for every V ≠ {0} and m ≥ 1)', t => {
      F.say(t, n, 'Take any independent v_{1}.v_{m} (m ≥ 1) and set w_{k} = (−1)v_{k}, which is independent too (2A.10).');
    });
    s.step('2A.11 Sum collapses to all zeros: v<sub>1</sub> + w<sub>1</sub>, …, v<sub>m</sub> + w<sub>m</sub> = 0, …, 0', t => {
      t.to(L, { sum: 1 }, { dur: 1.2 });
      F.say(t, n, 'Every list containing 0 is linearly dependent (Example 2.18).');
    });
    s.step('2A.12 Contrast: what if we add the same vector w to every v<sub>k</sub> and lose independence?', t => {
      t.to(L, { eA: 0, eB: 1, shift: 1 }, { dur: 1.1 });
      F.say(t, n, 'Write a_{1}(v_{1} + w) + ⋯ + a_{m}(v_{m} + w) = 0 with a_{1}.a_{m} not all 0.');
    });
    s.step('2A.12 Regroup: (a<sub>1</sub> v<sub>1</sub> + ⋯ + a<sub>m</sub> v<sub>m</sub>) + (a<sub>1</sub> + ⋯ + a<sub>m</sub>) w = 0; let S = a<sub>1</sub> + ⋯ + a<sub>m</sub>', t => {
      t.to(L, { reg: 1 }, { dur: 1.0 });
      F.say(t, n, 'If S = 0, then a_{1} v_{1} + ⋯ + a_{m} v_{m} = 0, forcing all a_{k} = 0, a contradiction.');
    });
    s.step('2A.12 Hence S ≠ 0; dividing by S yields w = (−a<sub>1</sub>/S)v<sub>1</sub> − … − (a<sub>m</sub>/S)v<sub>m</sub> in span(v<sub>1</sub>.v<sub>m</sub>)', t => {
      t.to(L, { sol: 1 }, { dur: 1.1 });
      F.say(t, n, 'Preview of Exercise 2C.8: even when w ∈ span, dim span(v_{1}+w, …, v_{m}+w) ≥ m − 1.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 2A.13 and 2A.14
  (function () {
    if (!document.getElementById('s-2a13-2a14-adjoin-and-prefix')) return;
    const s = new Scene('#s-2a13-2a14-adjoin-and-prefix');
    F.title(s, 'Exercises 2A.13-2A.14: adjoining one vector w, and the prefix sums w_k = v_1 + .. + v_k');
    // oblique picture of R^3: the floor is span(v_1, v_2)
    const O = [140, 296], ex = [54, 18], ey = [36, -20], ez = [0, -58];
    const pr = (x, y, z) => [O[0] + x * ex[0] + y * ey[0] + z * ez[0], O[1] + x * ex[1] + y * ey[1] + z * ez[1]];
    const v1 = [2, 0.4, 0], v2 = [0.3, 2, 0], wIn = [2.3, 2.4, 0], wOut = [1, 1, 2.4];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 2A.13 in R^3, m = 2
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 420, { title: '2A.13 in R^{3}: v_{1}, v_{2} span the purple plane', color: K.v });
        const c = [pr(-1, -1, 0), pr(3, -1, 0), pr(3, 3, 0), pr(-1, 3, 0)];
        ctx.save(); ctx.beginPath(); ctx.moveTo(...c[0]); c.slice(1).forEach(q => ctx.lineTo(...q)); ctx.closePath();
        ctx.globalAlpha *= 0.12; ctx.fillStyle = K.U; ctx.fill(); ctx.globalAlpha /= 0.12;
        ctx.strokeStyle = K.U; ctx.lineWidth = 1.6; ctx.stroke(); ctx.restore();
        tx(ctx, 'span(v_{1}, v_{2})', 136, 358, { color: K.U, size: 14 });
        seg(ctx, ...pr(0, 0, 0), ...pr(0, 0, 3.0), C.GREY_D, { width: 1.2, dash: [3, 4] });
        const o = pr(0, 0, 0);
        vec(ctx, ...o, ...pr(...v1), K.v); tx(ctx, 'v_{1}', pr(...v1)[0] + 8, pr(...v1)[1] + 10, { color: K.v, size: 15, align: 'left' });
        vec(ctx, ...o, ...pr(...v2), K.v); tx(ctx, 'v_{2}', pr(...v2)[0] - 8, pr(...v2)[1] - 6, { color: K.v, size: 15, align: 'right' });
        // w outside the span: independent
        const fo = pr(wOut[0], wOut[1], 0), to = pr(...wOut);
        seg(ctx, ...to, ...fo, C.GREY_C, { width: 1.3, dash: [4, 4] }); dot(ctx, ...fo, C.GREY_C, 3);
        vec(ctx, ...o, ...to, K.w);
        tx(ctx, 'w ∉ span: v_{1}, v_{2}, w independent', to[0] + 10, to[1] - 6, { color: K.s, size: 13.5, font: 'sans', align: 'left' });
        // w inside the span: dependent, built as v_1 + v_2
        const ti = pr(...wIn);
        seg(ctx, ...pr(...v1), ...ti, K.v, { width: 1.4, dash: [4, 4] });
        seg(ctx, ...pr(...v2), ...ti, K.v, { width: 1.4, dash: [4, 4] });
        vec(ctx, ...o, ...ti, K.bad, { width: 3 });
        tx(ctx, 'w ∈ span', ti[0] + 10, ti[1] - 12, { color: K.bad, size: 14, align: 'left' });
        // the relations
        fade(ctx, 1 - p.b, () => {
          tx(ctx, '(⇐)  1v_{1} + 1v_{2} + (-1)w = 0', 245, 400, { size: 15, color: C.GREY_A });
          tx(ctx, 'coefficient -1 ≠ 0, so v_{1}, v_{2}, w is dependent', 245, 426, { size: 13.5, font: 'sans', color: K.bad });
        });
        fade(ctx, p.b, () => {
          tx(ctx, '(⇒)  2v_{1} + 2v_{2} + b w = 0 with b = -2', 245, 400, { size: 15, color: C.GREY_A });
          tx(ctx, 'b = 0 would give a_{1}v_{1} + a_{2}v_{2} = 0, all a_{k} = 0', 245, 426, { size: 13.5, font: 'sans', color: K.s });
          tx(ctx, 'so b ≠ 0 and w = -(1/b)(2v_{1} + 2v_{2}) = v_{1} + v_{2}', 245, 452, { size: 14, color: K.bad });
        });
      });
      // ---- right: 2A.14 with m = 4
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 52, 450, 420, { title: '2A.14 (m = 4 shown): prefix sums w_k', color: K.s });
        const cx = 604, cw = 74, ch = 32, gp = 6, colX = j => cx + j * (cw + gp);
        // direction 1: w_k = v_1 + .. + v_k, a staircase; column j collects S_j = a_j + .. + a_4
        fade(ctx, 1 - p.d2, () => {
          for (let k = 0; k < 4; k++) {
            const y = 92 + k * 40;
            tx(ctx, 'a_{' + (k + 1) + '} w_{' + (k + 1) + '} =', cx - 10, y + ch / 2, { size: 15, color: C.GREY_A, align: 'right' });
            for (let j = 0; j <= k; j++) slots(ctx, colX(j), y, ['a_{' + (k + 1) + '}v_{' + (j + 1) + '}'], { cw, ch, color: K.v, size: 14 });
          }
          tx(ctx, 'add each column: coefficient of v_{j}', 705, 268, { size: 13.5, font: 'sans', color: C.GREY_B });
          for (let j = 0; j < 4; j++) {
            fade(ctx, p.col, () => {
              const lit = clamp(p.peel * 4 - (3 - j));
              slots(ctx, colX(j), 282, ['S_{' + (j + 1) + '} = 0'], { cw, ch, color: lit > 0.5 ? K.hi : K.s, textColor: K.s, size: 14 });
            });
          }
          fade(ctx, p.col, () => tx(ctx, 'S_{j} = a_{j} + .. + a_{4}, each 0 since v_{1}, .., v_{4} is independent', 705, 334, { size: 13.5, font: 'sans', color: K.s }));
          fade(ctx, p.peel, () => {
            for (let j = 0; j < 4; j++) {
              const lit = clamp(p.peel * 4 - (3 - j));
              fade(ctx, 0.25 + 0.75 * lit, () => slots(ctx, colX(j), 364, ['a_{' + (j + 1) + '} = 0'], { cw, ch, color: K.hi, textColor: K.hi, size: 14 }));
            }
            tx(ctx, 'a_{4} = S_{4},  a_{j} = S_{j} - S_{j+1} = 0 - 0', 705, 418, { size: 14, color: K.hi });
            fade(ctx, clamp(p.peel * 4 - 3), () => tx(ctx, 'so w_{1}, .., w_{4} is linearly independent', 705, 448, { size: 14, font: 'sans', color: K.s }));
          });
        });
        // direction 2: v_1 = w_1, v_k = w_k - w_(k-1), a two-diagonal pattern
        fade(ctx, p.d2, () => {
          for (let k = 0; k < 4; k++) {
            const y = 92 + k * 40;
            tx(ctx, 'a_{' + (k + 1) + '} v_{' + (k + 1) + '} =', cx - 10, y + ch / 2, { size: 15, color: C.GREY_A, align: 'right' });
            if (k > 0) slots(ctx, colX(k - 1), y, ['-a_{' + (k + 1) + '}w_{' + k + '}'], { cw, ch, color: K.bad, size: 14 });
            slots(ctx, colX(k), y, ['a_{' + (k + 1) + '}w_{' + (k + 1) + '}'], { cw, ch, color: K.w, size: 14 });
          }
          tx(ctx, 'add each column: coefficient of w_{j}', 705, 268, { size: 13.5, font: 'sans', color: C.GREY_B });
          const lab = ['a_{1} - a_{2}', 'a_{2} - a_{3}', 'a_{3} - a_{4}', 'a_{4}'];
          for (let j = 0; j < 4; j++) slots(ctx, colX(j), 282, [lab[j]], { cw, ch, color: K.w, textColor: K.w, size: 14 });
          tx(ctx, 'each is 0 since w_{1}, .., w_{4} is independent', 705, 334, { size: 13.5, font: 'sans', color: K.w });
          for (let j = 0; j < 4; j++) {
            const lit = clamp(p.peel2 * 4 - (3 - j));
            fade(ctx, 0.25 + 0.75 * lit, () => slots(ctx, colX(j), 364, ['a_{' + (j + 1) + '} = 0'], { cw, ch, color: K.hi, textColor: K.hi, size: 14 }));
          }
          fade(ctx, clamp(p.peel2 * 4 - 3), () => tx(ctx, 'so v_{1}, .., v_{4} is linearly independent', 705, 420, { size: 14, font: 'sans', color: K.s }));
        });
      });
    }, { eA: 1, eB: 0, b: 0, col: 0, peel: 0, d2: 0, peel2: 0 });
    const n = F.note(s, '(⇐) If w = sum c_{k} v_{k}, then c_{1} v_{1} + ⋯ + c_{m} v_{m} + (−1)w = 0 (coeff −1 ≠ 0), so the list is dependent.');
    s.step('2A.13 Equivalent contrapositive: v<sub>1</sub>.v<sub>m</sub>, w is dependent ⇔ w ∈ span(v<sub>1</sub>.v<sub>m</sub>)', t => {
      F.say(t, n, '(⇐) If w = sum c_{k} v_{k}, then c_{1} v_{1} + ⋯ + c_{m} v_{m} + (−1)w = 0 (coeff −1 ≠ 0), so the list is dependent.');
    });
    s.step('2A.13 (⇒) Suppose a<sub>1</sub> v<sub>1</sub> + ⋯ + a<sub>m</sub> v<sub>m</sub> + b w = 0 with scalars not all 0', t => {
      t.to(L, { b: 1 }, { dur: 0.9 });
      F.say(t, n, 'If b = 0, indep of v_{1}.v_{m} forces all a_{k} = 0 (impossible); so b ≠ 0 and w = −(1/b) sum a_{k} v_{k}.');
    });
    s.step('2A.14 Direction 1 (v<sub>1</sub>.v<sub>m</sub> indep ⇒ w<sub>1</sub>.w<sub>m</sub> indep): expand sum a<sub>k</sub> (v<sub>1</sub> + ⋯ + v<sub>k</sub>) = 0', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.7 });
      t.to(L, { col: 1 }, { dur: 0.9 });
      F.say(t, n, 'Collect on v_{j}: (a_{1} + ⋯ + a_{m})v_{1} + (a_{2} + ⋯ + a_{m})v_{2} + ⋯ + a_{m} v_{m} = 0.');
    });
    s.step('2A.14 Upper-triangular peel from right to left: a<sub>m</sub> = 0, then a<sub>m−1</sub> + a<sub>m</sub> = 0 gives a<sub>m−1</sub> = 0, …, a<sub>1</sub> = 0', t => {
      t.to(L, { peel: 1 }, { dur: 2.0, ease: 'linear' });
      F.say(t, n, 'Hence w_{1}, …, w_{m} is linearly independent.');
    });
    s.step('2A.14 Direction 2 (w<sub>1</sub>.w<sub>m</sub> indep ⇒ v<sub>1</sub>.v<sub>m</sub> indep): substitute v<sub>1</sub> = w<sub>1</sub>, v<sub>k</sub> = w<sub>k</sub> − w<sub>k−1</sub>', t => {
      t.to(L, { d2: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { peel2: 1 }, { dur: 2.0, ease: 'linear' });
      F.say(t, n, '(a_{1} − a_{2})w_{1} + ⋯ + (a_{m−1} − a_{m})w_{m−1} + a_{m} w_{m} = 0 ⇒ a_{m} = 0 ⇒ … ⇒ a_{1} = 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 2A.15 and 2A.16
  (function () {
    if (!document.getElementById('s-2a15-2a16-p4-length-barriers')) return;
    const s = new Scene('#s-2a15-2a16-p4-length-barriers');
    F.title(s, 'Exercises 2A.15-2A.16: the length-5 list 1, z, z^2, z^3, z^4 fixes every length in P_4(F)');
    const names = ['1', 'z', 'z^{2}', 'z^{3}', 'z^{4}'];
    const pw = 170, pg = 7, px0 = 41;
    const mini = names.map((_, k) => plane({ x: px0 + k * (pw + pg) + 8, y: 82, w: pw - 16, h: 104, xr: [-1.25, 1.25], yr: [-1.3, 1.3], equal: false, grid: false }));
    // number line of list lengths 0..7
    const NX = l => 84 + l * 54;
    const L = F.layer(s, (ctx, p) => {
      // the five monomials
      names.forEach((nm, k) => {
        const x = px0 + k * (pw + pg);
        panel(ctx, x, 56, pw, 170, { color: K.p });
        tx(ctx, nm, x + pw / 2, 72, { size: 16, color: K.p });
        mini[k].draw(ctx);
        curve(ctx, mini[k], z => Math.pow(z, k), -1.25, 1.25, K.p, { width: 2.4 });
        tx(ctx, 'degree ' + k, x + 44, 206, { size: 13.5, font: 'sans', color: C.GREY_B });
        const a = clamp(p.count * 5 - k);
        fade(ctx, a, () => {
          dot(ctx, x + pw - 30, 206, K.s, 12);
          tx(ctx, String(k + 1), x + pw - 30, 207, { size: 15, font: 'sans', color: C.BG, bold: true });
        });
      });
      fade(ctx, 1 - Math.max(p.sp, p.ind), () => tx(ctx, 'degrees 0, 1, 2, 3, 4 but five entries: the list has length 5, not 4', 480, 246, { size: 14.5, font: 'sans', color: K.s }));
      fade(ctx, p.sp * (1 - p.ind), () => tx(ctx, '1, z, z^{2}, z^{3}, z^{4} spans P_{4}(F) (2.12): a spanning list of length 5', 480, 246, { size: 15, color: K.U }));
      fade(ctx, p.ind, () => tx(ctx, '1, z, z^{2}, z^{3}, z^{4} is independent in P_{4}(F) (2.16 b): an independent list of length 5', 480, 246, { size: 15, color: K.v }));
      // length line, two rows
      const row = (y, lab, col, a) => fade(ctx, 0.45 + 0.55 * a, () => {
        tx(ctx, lab, 40, y - 26, { size: 14, font: 'sans', color: col, align: 'left' });
        seg(ctx, NX(0) - 10, y, NX(7) + 18, y, C.GREY_C, { width: 1.4 });
        for (let l = 0; l <= 7; l++) { seg(ctx, NX(l), y - 5, NX(l), y + 5, C.GREY_C, { width: 1.4 }); tx(ctx, String(l), NX(l), y + 18, { size: 13, font: 'sans', color: C.GREY_B }); }
      });
      row(318, '2A.15: lengths of independent lists in P_{4}(F)', K.s, p.i15);
      row(410, '2A.16: lengths of spanning lists of P_{4}(F)', K.v, p.s16);
      fade(ctx, p.i15, () => {
        ctx.save(); ctx.globalAlpha *= 0.35; ctx.fillStyle = K.s; ctx.fillRect(NX(0), 308, (NX(5) - NX(0)) * p.i15, 20); ctx.restore();
        tx(ctx, '≤ 5', NX(5) + 2, 296, { size: 14, color: K.s });
        cross(ctx, NX(6), 318, 9, K.bad);
      });
      fade(ctx, p.s16, () => {
        ctx.save(); ctx.globalAlpha *= 0.35; ctx.fillStyle = K.v; ctx.fillRect(NX(5), 400, (NX(7) + 14 - NX(5)) * p.s16, 20); ctx.restore();
        tx(ctx, '≥ 5', NX(5) - 2, 388, { size: 14, color: K.v });
        cross(ctx, NX(4), 410, 9, K.bad);
      });
      // examples on the right
      fade(ctx, 0.45 + 0.55 * p.i15, () => {
        tx(ctx, 'a length-6 list, for instance:', 720, 290, { size: 13.5, font: 'sans', color: C.GREY_B });
        slots(ctx, 534, 302, ['1', 'z', 'z^{2}', 'z^{3}', 'z^{4}', '1 + z'], { cw: 56, ch: 34, gap: 6, color: i => (i === 5 ? K.bad : K.p), size: 15 });
        fade(ctx, p.i15, () => tx(ctx, '(1 + z) - 1 - z = 0: dependent, as 2.22 forces', 720, 356, { size: 14, color: K.bad }));
      });
      fade(ctx, 0.45 + 0.55 * p.s16, () => {
        tx(ctx, 'a length-4 list, for instance:', 720, 386, { size: 13.5, font: 'sans', color: C.GREY_B });
        slots(ctx, 596, 398, ['1', 'z', 'z^{2}', 'z^{3}'], { cw: 56, ch: 34, gap: 6, color: K.p, size: 15 });
        fade(ctx, p.s16, () => tx(ctx, 'z^{4} ∉ span(1, z, z^{2}, z^{3}): it cannot span', 720, 452, { size: 14, color: K.bad }));
      });
    }, { count: 1, sp: 0, ind: 0, i15: 0, s16: 0 });
    const n = F.note(s, 'Including degree 0 (constant 1), its monomial list 1, z, z^{2}, z^{3}, z^{4} has length 5.');
    s.step('Watch the classic off-by-one trap: P<sub>4</sub>(F) consists of polynomials of degree ≤ 4', t => {
      t.set(L, { count: 0 }); t.to(L, { count: 1 }, { dur: 1.4, ease: 'linear' });
      F.say(t, n, 'Including degree 0 (constant 1), its monomial list 1, z, z^{2}, z^{3}, z^{4} has length 5.');
    });
    s.step('2A.15 Step 1: By 2.12, the length-5 list 1, z, z<sup>2</sup>, z<sup>3</sup>, z<sup>4</sup> spans P<sub>4</sub>(F)', t => {
      t.to(L, { sp: 1 }, { dur: 0.8 });
      F.say(t, n, 'In particular, P_{4}(F) is a finite-dimensional vector space (Definition 2.9).');
    });
    s.step('2A.15 Step 2: Invoke Theorem 2.22 (indep length ≤ spanning length)', t => {
      t.to(L, { i15: 1 }, { dur: 1.1 });
      F.say(t, n, 'Every linearly independent list in P_{4}(F) has length ≤ 5, so no length-6 list is independent.');
    });
    s.step('2A.16 Step 1: By Example 2.16(b), the length-5 list 1, z, z<sup>2</sup>, z<sup>3</sup>, z<sup>4</sup> is independent in P<sub>4</sub>(F)', t => {
      t.to(L, { ind: 1 }, { dur: 0.8 });
      F.say(t, n, 'And P_{4}(F) is finite-dimensional.');
    });
    s.step('2A.16 Step 2: Invoke Theorem 2.22 again', t => {
      t.to(L, { s16: 1 }, { dur: 1.1 });
      F.say(t, n, 'Every spanning list of P_{4}(F) has length ≥ 5, so no length-4 list spans P_{4}(F).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 2A.17 to 2A.19
  (function () {
    if (!document.getElementById('s-2a17-2a19-infinite-dim-spaces')) return;
    const s = new Scene('#s-2a17-2a19-infinite-dim-spaces');
    F.title(s, 'Exercises 2A.17-2A.19: infinite dimension means independent lists of every length');
    const G = plane({ x: 556, y: 112, w: 348, h: 262, xr: [0, 1], yr: [-0.85, 1.15], equal: false, grid: false, xlab: 'x', ticks: { x: [1], y: [1] } });
    const g = x => 8 * (x - 0.2) * (x - 0.5) * (x - 0.9);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 2A.17
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 30, 52, 430, 420, { title: '2A.17', color: K.U });
        // (<=): rows of growing independent lists against a spanning list of length n = 4
        fade(ctx, 1 - p.vb, () => {
          const x0 = 74, cw = 40, gp = 4, edge = x0 + 4 * (cw + gp) - gp / 2;
          tx(ctx, 'a spanning list, n = 4', x0, 98, { size: 14, font: 'sans', color: K.s, align: 'left' });
          slots(ctx, x0, 110, ['u_{1}', 'u_{2}', 'u_{3}', 'u_{4}'], { cw, ch: 30, gap: gp, color: K.s, size: 14 });
          tx(ctx, 'independent v_{1}, .., v_{m} for every m:', x0, 164, { size: 14, font: 'sans', color: K.v, align: 'left' });
          for (let m = 1; m <= 5; m++) {
            const y = 178 + (m - 1) * 38, bad = m === 5;
            slots(ctx, x0, y, Array.from({ length: m }, (_, i) => 'v_{' + (i + 1) + '}'), { cw, ch: 30, gap: gp, color: bad ? K.bad : K.v, size: 14 });
            tx(ctx, 'm = ' + m, 316, y + 15, { size: 14, color: bad ? K.bad : C.GREY_B, align: 'left' });
          }
          seg(ctx, edge, 104, edge, 146, K.s, { width: 2, dash: [6, 4] }); seg(ctx, edge, 174, edge, 372, K.s, { width: 2, dash: [6, 4] });
          tx(ctx, 'm = n + 1 = 5 > 4 = n', 245, 400, { size: 15, color: K.bad });
          tx(ctx, 'but Theorem 2.22 needs m ≤ n: no finite list spans V', 245, 428, { size: 13.5, font: 'sans', color: K.bad });
        });
        // (=>): build v_1, v_2, .. one at a time, each outside the span of the earlier ones
        fade(ctx, p.vb, () => {
          tx(ctx, 'V, infinite-dimensional', 50, 96, { size: 14, font: 'sans', color: C.GREY_A, align: 'left' });
          const E = [[50, 34], [100, 70], [150, 108]], cx = 200, cy = 300;
          const pts = [[215, 296], [275, 262], [300, 228], [384, 150]];
          for (let k = 0; k < 3; k++) {
            const a = clamp(p.grow * 4 - k);
            fade(ctx, a, () => {
              blob(ctx, cx, cy, E[k][0], E[k][1], K.U, { fillAlpha: 0.08, width: 1.8 });
              tx(ctx, 'span(v_{1}' + (k ? ', .., v_{' + (k + 1) + '}' : '') + ')', cx, cy + E[k][1] - 13, { size: 13.5, color: K.U });
            });
          }
          for (let k = 0; k < 4; k++) {
            const a = clamp(p.grow * 4 - k + 0.6);
            fade(ctx, a, () => {
              dot(ctx, pts[k][0], pts[k][1], k ? K.v : K.v, 6);
              tx(ctx, 'v_{' + (k + 1) + '}', pts[k][0] + 9, pts[k][1] - 10, { size: 15, color: K.v, align: 'left' });
            });
          }
          fade(ctx, clamp(p.grow * 4 - 3), () => tx(ctx, '. . .', 420, 126, { size: 16, color: C.GREY_B }));
          tx(ctx, 'v_{1} ≠ 0; then v_{m+1} ∉ span(v_{1}, .., v_{m}) ≠ V', 245, 436, { size: 14, color: K.v });
          tx(ctx, 'and 2A.13 keeps v_{1}, .., v_{m+1} independent', 245, 458, { size: 13.5, font: 'sans', color: K.s });
        });
      });
      // ---- right: 2A.18 and 2A.19
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 480, 52, 450, 420, { title: p.vd > 0.5 ? '2A.19: C([0, 1]) with f_{k}(x) = x^{k-1}' : '2A.18: F^{∞} with the unit sequences e_{k}', color: p.vd > 0.5 ? K.w : K.v });
        fade(ctx, 1 - p.vd, () => {
          const x0 = 560, cw = 38, gp = 5;
          for (let k = 0; k < 4; k++) {
            const y = 92 + k * 44;
            tx(ctx, 'e_{' + (k + 1) + '}', x0 - 12, y + 16, { size: 16, color: K.v, align: 'right' });
            const vals = Array.from({ length: 7 }, (_, i) => (i === k ? '1' : '0')).concat(['..']);
            slots(ctx, x0, y, vals, { cw, ch: 32, gap: gp, size: 15, color: K.v, textColor: i => (i === k ? K.hi : C.GREY_B), fill: i => (i === k ? K.v : C.BG) });
          }
          fade(ctx, p.comb, () => {
            tx(ctx, 'a_{1}e_{1} + a_{2}e_{2} + a_{3}e_{3} + a_{4}e_{4} =', 705, 290, { size: 15, color: C.GREY_A });
            const vals = ['a_{1}', 'a_{2}', 'a_{3}', 'a_{4}', '0', '0', '0', '..'];
            slots(ctx, x0, 308, vals, { cw, ch: 34, gap: gp, size: 15, color: i => (i < 4 ? K.s : C.GREY_C), textColor: i => (i < 4 ? K.s : C.GREY_B) });
            tx(ctx, '= 0 forces a_{1} = a_{2} = a_{3} = a_{4} = 0', 705, 372, { size: 15, color: K.s });
            tx(ctx, 'same for every m, so F^{∞} is infinite-dimensional', 705, 402, { size: 13.5, font: 'sans', color: K.U });
          });
        });
        fade(ctx, p.vd, () => {
          G.draw(ctx);
          const cols = [C.TEAL, C.TEAL_E, C.BLUE, C.BLUE_D, C.GREEN, C.GREEN_E];
          for (let k = 0; k < 6; k++) curve(ctx, G, x => Math.pow(x, k), 0, 1, cols[k], { width: 2.2, u: clamp(p.vd * 1.4 - k * 0.07) });
          tx(ctx, 'f_{k}: 1, x, x^{2}, x^{3}, x^{4}, x^{5}, ..', G.X(0.02), 96, { size: 14.5, color: K.w, align: 'left' });
          tx(ctx, 'f_{1}', G.X(0.5) + 4, G.Y(1) - 10, { size: 14, color: C.TEAL });
          tx(ctx, 'f_{6}', G.X(0.82) + 16, G.Y(Math.pow(0.82, 5)) + 6, { size: 14, color: C.GREEN_E, align: 'left' });
          fade(ctx, p.g, () => {
            seg(ctx, G.X(0), G.Y(0), G.X(1), G.Y(0), K.hi, { width: 4 });
            curve(ctx, G, g, 0, 1, K.p, { width: 2.8, u: p.g });
            [0.2, 0.5, 0.9].forEach(r => dot(ctx, G.X(r), G.Y(0), K.bad, 5));
            tx(ctx, 'g = 8(x - 0.2)(x - 0.5)(x - 0.9)', G.X(0.04), G.Y(-0.72), { size: 14, color: K.p, align: 'left' });
          });
          fade(ctx, 1 - p.g, () => tx(ctx, 'g = a_{0} + a_{1}x + .. + a_{m}x^{m} = 0 on [0, 1]?', 705, 410, { size: 14.5, color: C.GREY_A }));
          fade(ctx, p.g, () => {
            tx(ctx, 'a nonzero g of degree 3 vanishes at only 3 points', 705, 404, { size: 13.5, font: 'sans', color: K.bad });
            tx(ctx, 'g ≡ 0 on [0, 1] forces every a_{k} = 0, since g^{(k)}(0+) = k! a_{k}', 705, 430, { size: 13.5, font: 'sans', color: K.hi });
          });
        });
      });
    }, { eL: 1, eR: 0, vb: 0, grow: 0, comb: 0, vd: 0, g: 0 });
    const n = F.note(s, 'Taking m = n + 1 violates Theorem 2.22 (n + 1 ≤ n impossible) → V is infinite-dimensional.');
    s.step('2A.17 (⇐): Suppose v<sub>1</sub>.v<sub>m</sub> is independent for every m ≥ 1, yet some length-n list spans V', t => {
      F.say(t, n, 'Taking m = n + 1 violates Theorem 2.22 (n + 1 ≤ n impossible) → V is infinite-dimensional.');
    });
    s.step('2A.17 (⇒): Assume V is infinite-dimensional; pick v<sub>1</sub> ≠ 0 (since V ≠ {0} = span(()))', t => {
      t.to(L, { vb: 1 }, { dur: 0.7 });
      t.then(0.05);
      t.to(L, { grow: 1 }, { dur: 2.2, ease: 'linear' });
      F.say(t, n, 'Given indep v_{1}.v_{m}, span(v_{1}.v_{m}) ≠ V (else finite-dim), so pick v_{m+1} outside it; 2A.13 keeps independence.');
    });
    s.step('2A.18 Apply 2A.17 to F<sup>∞</sup>: let e<sub>k</sub> have 1 in slot k and 0 in all other slots', t => {
      t.to(L, { eL: 0, eR: 1, comb: 1 }, { dur: 1.0 });
      F.say(t, n, 'a_{1} e_{1} + ⋯ + a_{m} e_{m} = (a_{1}, …, a_{m}, 0, 0, …) = 0 forces a_{1} = ⋯ = a_{m} = 0.');
    });
    s.step('2A.19 Apply 2A.17 to C([0,1]): let f<sub>k</sub>(x) = x<sup>k−1</sup> (continuous on [0,1]) for k = 1, 2, …', t => {
      t.to(L, { vd: 1 }, { dur: 1.3 });
      F.say(t, n, 'Suppose g(x) = a_{0} + a_{1} x + ⋯ + a_{m} x^{m} = 0 for all x in [0, 1].');
    });
    s.step('2A.19 Differentiating k times on (0, 1) and taking x → 0+ gives k! a<sub>k</sub> = 0 ⇒ a<sub>k</sub> = 0', t => {
      t.to(L, { g: 1 }, { dur: 1.2 });
      F.say(t, n, '(Or note a nonzero degree-≤m polynomial has ≤ m roots, yet [0,1] is infinite.)');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 2A.20
  (function () {
    if (!document.getElementById('s-2a20-vanishing-polynomials')) return;
    const s = new Scene('#s-2a20-vanishing-polynomials');
    F.title(s, 'Exercise 2A.20: m + 1 polynomials in P_m(F) that vanish at z = 2 (m = 2 shown)');
    const P = plane({ x: 52, y: 84, w: 400, h: 300, xr: [-1, 4.2], yr: [-4, 6], equal: false, xlab: 'z', ticks: { x: [-1, 1, 2, 3, 4], y: [-2, 2, 4] } });
    const p0 = z => z * z - 4, p1 = z => z * z - 3 * z + 2, p2 = z => 2 * z - 4;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: graphs, all through (2, 0)
      panel(ctx, 30, 52, 440, 420, { title: 'U = {p ∈ P_{2}(F) : p(2) = 0}', color: K.U });
      P.draw(ctx);
      fade(ctx, p.basis, () => {
        curve(ctx, P, z => z - 2, -1, 4.2, K.U, { width: 2, dash: [6, 4] });
        curve(ctx, P, z => (z - 2) * (z - 2), -1, 4.2, K.U, { width: 2, dash: [2, 4] });
        tx(ctx, 'z - 2', P.X(4.05), P.Y(2.05) + 16, { size: 14, color: K.U, align: 'right' });
        tx(ctx, '(z - 2)^{2}', P.X(-0.2) + 8, P.Y(5.4), { size: 14, color: K.U, align: 'left' });
      });
      const em = 1 - 0.55 * p.basis * (1 - p.cnt);
      fade(ctx, em, () => {
        curve(ctx, P, p0, -1, 4.2, K.p, { width: 2.6 });
        curve(ctx, P, p1, -1, 4.2, C.GOLD, { width: 2.6 });
        curve(ctx, P, p2, -1, 4.2, C.MAROON_A, { width: 2.6 });
        tx(ctx, 'p_{0} = z^{2} - 4', P.X(2.55), P.Y(4.4), { size: 14, color: K.p, align: 'right' });
        tx(ctx, 'p_{1} = z^{2} - 3z + 2', P.X(0.15), P.Y(4.6), { size: 14, color: C.GOLD, align: 'left' });
        tx(ctx, 'p_{2} = 2z - 4', P.X(2.3), P.Y(-2.2), { size: 14, color: C.MAROON_A, align: 'left' });
      });
      dot(ctx, P.X(2), P.Y(0), K.z, 7);
      tx(ctx, 'p(2) = 0', P.X(2) + 10, P.Y(0) + 18, { size: 14, color: K.z, align: 'left' });
      tx(ctx, 'every graph passes through z = 2', 250, 420, { size: 13.5, font: 'sans', color: C.GREY_B });
      tx(ctx, 'm = 0: p_{0}(2) = 0 makes the constant p_{0} = 0', 250, 446, { size: 13.5, font: 'sans', color: C.GREY_B });
      // ---- right: coordinates in the basis 1, z - 2, (z - 2)^2
      const rx = 490;
      fade(ctx, 0.55 + 0.45 * Math.max(p.rc, p.cnt), () => {
        panel(ctx, rx, 52, 440, 420, { title: 'Re-centre at 2: write z = (z - 2) + 2', color: K.p });
        tx(ctx, 'p_{1}(z) = z^{2} - 3z + 2', rx + 220, 96, { size: 15, color: C.GOLD });
        tx(ctx, 'in 1, z, z^{2}:', rx + 128, 128, { size: 14, color: C.GREY_B, align: 'right' });
        slots(ctx, rx + 142, 111, ['2', '-3', '1'], { cw: 48, ch: 32, color: C.GOLD, size: 15 });
        fade(ctx, p.rc, () => {
          tx(ctx, 'z^{2} = (z - 2)^{2} + 4(z - 2) + 4,   -3z = -3(z - 2) - 6', rx + 220, 166, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'in 1, z - 2, (z - 2)^{2}:', rx + 128, 200, { size: 14, color: C.GREY_B, align: 'right' });
          slots(ctx, rx + 142, 183, ['0', '1', '1'], { cw: 48, ch: 32, color: i => (i === 0 && p.c0 > 0.5 ? K.z : C.GOLD), textColor: i => (i === 0 && p.c0 > 0.5 ? K.z : C.WHITE), size: 15 });
          tx(ctx, 'c_{0}  c_{1}  c_{2}', rx + 142 + 75, 232, { size: 13.5, color: C.GREY_B });
        });
        fade(ctx, p.c0 * (1 - p.cnt), () => {
          tx(ctx, 'c_{0} = p(2) = 0 for every p in U', rx + 220, 272, { size: 15, color: K.z });
          tx(ctx, 'U = span(z - 2, (z - 2)^{2}): a spanning list of length m = 2', rx + 220, 302, { size: 14, color: K.U });
        });
        // the m + 1 = 3 given polynomials as coordinate rows
        fade(ctx, p.cnt, () => {
          const rows = [['p_{0}', ['0', '4', '1'], K.p], ['p_{1}', ['0', '1', '1'], C.GOLD], ['p_{2}', ['0', '2', '0'], C.MAROON_A]];
          rows.forEach(([nm, vals, col], i) => {
            const y = 258 + i * 40;
            tx(ctx, nm, rx + 128, y + 16, { size: 15, color: col, align: 'right' });
            slots(ctx, rx + 142, y, vals, { cw: 48, ch: 32, color: j => (j === 0 ? K.z : col), textColor: j => (j === 0 ? K.z : C.WHITE), size: 15 });
            tx(ctx, String(i + 1), rx + 330, y + 16, { size: 15, font: 'sans', color: K.s });
          });
          tx(ctx, 'length m + 1 = 3', rx + 330, 386, { size: 14, color: K.s });
          fade(ctx, 1 - p.rel, () => tx(ctx, 'three vectors in U, where 2 vectors span', rx + 220, 430, { size: 14, font: 'sans', color: C.GREY_A }));
        });
        fade(ctx, p.rel, () => {
          tx(ctx, '2p_{0} - 2p_{1} - 3p_{2} = (0, 8 - 2 - 6, 2 - 2 - 0) = 0', rx + 220, 424, { size: 14.5, color: K.bad });
          tx(ctx, 'so p_{0}, p_{1}, p_{2} is linearly dependent, as 2.22 forces', rx + 220, 452, { size: 13.5, font: 'sans', color: K.bad });
        });
      });
    }, { rc: 0, c0: 0, basis: 0, cnt: 0, rel: 0 });
    const n = F.note(s, 'Notice (0-case m = 0): p_{0} ∈ P_{0}(F) with p_{0}(2) = 0 forces p_{0} = 0, so the list p_{0} is dependent.');
    s.step('2A.20 Subspace setup: define U = {p ∈ P<sub>m</sub>(F) : p(2) = 0}, easily verified as a subspace of P<sub>m</sub>(F)', t => {
      F.say(t, n, 'Notice (0-case m = 0): p_{0} ∈ P_{0}(F) with p_{0}(2) = 0 forces p_{0} = 0, so the list p_{0} is dependent.');
    });
    s.step('2A.20 Algebraic re-centering for m ≥ 1: write z = (z − 2) + 2 in p(z) = Σ<sub>j=0</sub><sup>m</sup> a<sub>j</sub> z<sup>j</sup>', t => {
      t.to(L, { rc: 1 }, { dur: 1.0 });
      F.say(t, n, 'Binomial expansion gives p(z) = c_{0} + c_{1}(z − 2) + c_{2}(z − 2)^{2} + ⋯ + c_{m}(z − 2)^{m}.');
    });
    s.step('2A.20 Plug in z = 2: 0 = p(2) = c<sub>0</sub> + 0 + ⋯ + 0 ⇒ c<sub>0</sub> = 0', t => {
      t.to(L, { c0: 1, basis: 1 }, { dur: 1.0 });
      F.say(t, n, 'Therefore U = span(z − 2, (z − 2)^{2}, …, (z − 2)^{m}) is spanned by a list of length m.');
    });
    s.step('2A.20 Count the given list p<sub>0</sub>, p<sub>1</sub>, …, p<sub>m</sub>: indices 0 through m give length m + 1', t => {
      t.to(L, { cnt: 1 }, { dur: 1.0 });
      F.say(t, n, 'All m + 1 polynomials p_{0}, …, p_{m} belong to the finite-dimensional vector space U.');
    });
    s.step('2A.20 Apply Theorem 2.22 inside U: every independent list in U has length ≤ m', t => {
      t.to(L, { rel: 1 }, { dur: 1.0 });
      F.say(t, n, 'Since m + 1 > m, p_{0}, p_{1}, …, p_{m} cannot be linearly independent in U, or in P_{m}(F).');
    });
    s.done();
  })();
})();
