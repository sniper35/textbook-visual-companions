/* Axler, Linear Algebra Done Right 4e, ch03x1 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, fade, clamp, lerp } = F;
  // Colour key of the book: vector/domain blue, image/codomain teal, linear map gold, scalar green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, f: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // The graph of f on [a, b] in plane P, clipped to the plane's box, drawn up to fraction o.u.
  function curve(ctx, P, f, a, b, color, o = {}) {
    const u = o.u ?? 1;
    if (u <= 0.001) return;
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.lineJoin = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    const n = 240, e = a + (b - a) * u;
    for (let i = 0; i <= n; i++) {
      const x = a + (e - a) * i / n, y = f(x);
      if (i === 0) ctx.moveTo(P.X(x), P.Y(y)); else ctx.lineTo(P.X(x), P.Y(y));
    }
    ctx.stroke();
    ctx.restore();
  }

  // A horizontal number line from value a to b drawn between stage x0 and x1 at height y.
  function numline(ctx, x0, x1, y, a, b, ticks, color = C.GREY_C) {
    const X = v => x0 + (v - a) / (b - a) * (x1 - x0);
    seg(ctx, x0, y, x1, y, color, { width: 1.6 });
    for (const v of ticks) { seg(ctx, X(v), y - 5, X(v), y + 5, color, { width: 1.4 }); tx(ctx, String(v), X(v), y + 16, { size: 13, font: 'sans', color: C.GREY_C }); }
    return X;
  }

  // A vertical bracket from (x, y1) to (x, y2) with small end ticks pointing left.
  function bracket(ctx, x, y1, y2, color) {
    seg(ctx, x, y1, x, y2, color, { width: 2 });
    seg(ctx, x - 6, y1, x, y1, color, { width: 2 });
    seg(ctx, x - 6, y2, x, y2, color, { width: 2 });
  }

  const cbrt = Math.cbrt;

  // ---------------------------------------------------------------- Scene 1: 3A.1 and 3A.2
  (function () {
    if (!document.getElementById('s-3a1-3a2-linearity-tests')) return;
    const s = new Scene('#s-3a1-3a2-linearity-tests');
    F.title(s, 'Exercises 3A.1-3A.2: the probes T(0) = 0 and T(2v) = 2Tv pin down b = c = 0');
    // 3A.1: outputs in the codomain R^2 (sample values b = 1.5, c = 0.8 before they are forced to 0)
    const A = plane({ x: 70, y: 92, w: 372, h: 270, xr: [-0.5, 5], yr: [-2, 20.5], equal: false, grid: false, xlab: 'slot 1', ylab: 'slot 2', ticks: { x: [1, 2, 3, 4], y: [6, 12, 18] } });
    const b0 = 1.5, c0 = 0.8;
    // 3A.2: inputs (constant polynomials), slot 1 number line, slot 2 sine picture
    const Q = plane({ x: 520, y: 86, w: 390, h: 80, xr: [-1.6, 6.6], yr: [-0.4, 2.5], equal: false, grid: false, xlab: 'x' });
    const S = plane({ x: 520, y: 282, w: 390, h: 140, xr: [-0.15, 3.3], yr: [-0.15, 1.95], equal: false, grid: false, xlab: 'x', ticks: { x: [1, 2, 3], y: [1] } });
    const s1 = Math.sin(1), s2 = Math.sin(2);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3A.1
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 420, { title: '3A.1: T(x, y, z) = (2x - 4y + 3z + b, 6x + cxyz)', color: K.bad });
        A.draw(ctx);
        const O = [A.X(0), A.Y(0)];
        // T(0, 0, 0) = (b, 0), pushed to the origin
        const bv = b0 * p.b;
        dot(ctx, ...O, K.hi, 10, { hollow: true });
        dot(ctx, A.X(bv), A.Y(0), K.bad, 6);
        tx(ctx, 'T(0, 0, 0) = (b, 0)', A.X(bv) + 6, A.Y(0) + 34, { size: 14, color: K.bad, align: 'left' });
        fade(ctx, 1 - p.h, () => tx(ctx, 'linear forces T(0) = (0, 0)', A.X(0) + 14, A.Y(0) - 22, { size: 13.5, font: 'sans', color: K.hi, align: 'left' }));
        fade(ctx, 1 - p.b, () => tx(ctx, 'b = 0', A.X(0) - 12, A.Y(0) + 34, { size: 15, color: K.s, align: 'right' }));
        // homogeneity probe on (1, 1, 1) with scalar 2, now with b = 0 (sample c = 0.8 shows the gap)
        fade(ctx, p.h, () => {
          const c = c0;
          vec(ctx, ...O, A.X(1), A.Y(6 + c), K.w, { width: 2.4, u: p.h });
          tx(ctx, 'T(1, 1, 1) = (1, 6 + c)', A.X(1) + 12, A.Y(6 + c) + 4, { size: 13.5, color: K.w, align: 'left' });
          vec(ctx, ...O, A.X(2), A.Y(12 + 2 * c), K.s, { width: 2.6, dash: [6, 4], u: p.h });
          vec(ctx, ...O, A.X(2), A.Y(12 + 8 * c), K.bad, { width: 2.6, u: p.h });
          tx(ctx, 'T(2, 2, 2) = (2, 12 + 8c)', A.X(2) + 18, A.Y(12 + 8 * c), { size: 13.5, color: K.bad, align: 'left' });
          tx(ctx, '2T(1, 1, 1) = (2, 12 + 2c)', A.X(2) + 18, A.Y(12 + 2 * c), { size: 13.5, color: K.s, align: 'left' });
          bracket(ctx, A.X(2) + 10, A.Y(12 + 8 * c) + 8, A.Y(12 + 2 * c) - 8, K.hi);
          tx(ctx, 'gap 6c: equal only if c = 0', A.X(2) + 18, (A.Y(12 + 8 * c) + A.Y(12 + 2 * c)) / 2, { size: 13.5, font: 'sans', color: K.hi, align: 'left' });
        });
        tx(ctx, 'Result 3.10: a linear map sends 0 to 0', 245, 392, { size: 13.5, font: 'sans', color: C.GREY_A });
        fade(ctx, p.h, () => tx(ctx, 'homogeneity: T(2, 2, 2) must equal 2T(1, 1, 1)', 245, 418, { size: 13.5, font: 'sans', color: C.GREY_A }));
        fade(ctx, p.suf, () => tx(ctx, 'b = c = 0: T(x, y, z) = (2x - 4y + 3z, 6x) is linear', 245, 448, { size: 14, color: K.s }));
      });
      // ---- right: 3A.2
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 52, 450, 420, { title: "3A.2: Tp = (3p(4) + 5p′(6) + bp(1)p(2), ∫ x^{3}p + c sin p(0))", color: K.p });
        Q.draw(ctx);
        for (const v of [-1, 1, 2, 4, 6]) { seg(ctx, Q.X(v), Q.Y(0) - 4, Q.X(v), Q.Y(0) + 4, C.GREY_C, { width: 1.4 }); tx(ctx, String(v), Q.X(v), Q.Y(0) + 14, { size: 13, font: 'sans', color: C.GREY_C }); }
        // the zero polynomial lies on the axis
        seg(ctx, Q.x, Q.Y(0), Q.x + Q.w, Q.Y(0), K.bad, { width: 1 + 3 * p.z });
        fade(ctx, p.z, () => tx(ctx, 'p = 0', Q.X(-1.5), Q.Y(0) - 12, { size: 13.5, color: K.bad, align: 'left' }));
        fade(ctx, p.k, () => {
          seg(ctx, Q.x, Q.Y(1), Q.x + Q.w, Q.Y(1), K.p, { width: 2.6 });
          seg(ctx, Q.x, Q.Y(2), Q.x + Q.w, Q.Y(2), K.p, { width: 2.6 });
          tx(ctx, 'p = 1', Q.X(-1.5), Q.Y(1) - 11, { size: 13.5, color: K.p, align: 'left' });
          tx(ctx, '2p = 2', Q.X(-1.5), Q.Y(2) - 11, { size: 13.5, color: K.p, align: 'left' });
        });
        // T(0) gives nothing
        fade(ctx, p.z * (1 - p.s1), () => tx(ctx, 'T(0) = (0, c sin 0) = (0, 0): no condition on b or c', 705, 190, { size: 13.5, font: 'sans', color: K.bad }));
        // slot 1: 6 + 4b versus 6 + 2b on a number line (sample b = 1 shows the gap)
        fade(ctx, p.s1, () => {
          tx(ctx, 'slot 1:  T(2p) has 6 + 4b,   2T(p) has 6 + 2b', 705, 190, { size: 14, color: C.GREY_A });
          const X = numline(ctx, 530, 900, 232, 4.5, 11.5, [5, 6, 7, 8, 9, 10, 11]);
          seg(ctx, X(8), 232, X(10), 232, K.hi, { width: 4 * p.s1 });
          dot(ctx, X(10), 232, K.bad, 7);
          dot(ctx, X(8), 232, K.s, 6);
          tx(ctx, '6 + 4b', X(10), 214, { size: 13.5, color: K.bad });
          tx(ctx, '6 + 2b', X(8), 214, { size: 13.5, color: K.s });
          tx(ctx, 'gap 2b forces b = 0', X(6), 214, { size: 13.5, font: 'sans', color: K.hi });
        });
        // slot 2: c sin 2 versus 2c sin 1, read off the sine graph (sample c = 1)
        fade(ctx, p.s1, () => tx(ctx, 'slot 2:  2I_{0} + c sin 2  vs  2I_{0} + 2c sin 1,   I_{0} = ∫_{-1}^{2} x^{3} = 15/4', 705, 266, { size: 13.5, color: C.GREY_A }));
        fade(ctx, 0.4 + 0.6 * p.s1, () => {
          S.draw(ctx);
          curve(ctx, S, Math.sin, 0, 3.3, C.GREY_A, { width: 2.2 });
          tx(ctx, 'y = sin x', S.X(2.75), S.Y(Math.sin(2.75)) - 16, { size: 13.5, color: C.GREY_A });
          fade(ctx, p.s1, () => {
            curve(ctx, S, x => x * s1, 0, 2.25, K.s, { width: 1.6, dash: [6, 4] });
            dot(ctx, S.X(1), S.Y(s1), C.GREY_A, 4);
            tx(ctx, 'sin 1', S.X(1) + 6, S.Y(s1) + 14, { size: 13.5, color: C.GREY_A, align: 'left' });
            dot(ctx, S.X(2), S.Y(s2), K.bad, 6);
            tx(ctx, 'sin 2 ≈ 0.909', S.X(2) + 22, S.Y(s2) + 4, { size: 13.5, color: K.bad, align: 'left' });
            dot(ctx, S.X(2), S.Y(2 * s1), K.s, 6);
            tx(ctx, '2 sin 1 ≈ 1.683', S.X(2) + 22, S.Y(2 * s1), { size: 13.5, color: K.s, align: 'left' });
          });
          fade(ctx, p.gap, () => {
            bracket(ctx, S.X(2) + 12, S.Y(2 * s1) + 7, S.Y(s2) - 7, K.hi);
            tx(ctx, 'gap ≈ 0.774', S.X(2) + 22, (S.Y(2 * s1) + S.Y(s2)) / 2, { size: 14, color: K.hi, align: 'left' });
          });
        });
        fade(ctx, p.gap, () => tx(ctx, 'sin 2 - 2 sin 1 = 2 sin 1 (cos 1 - 1) ≈ -0.774 ≠ 0, so c = 0', 705, 438, { size: 14, color: K.hi }));
        fade(ctx, p.suf, () => tx(ctx, "b = c = 0: Tp = (3p(4) + 5p′(6), ∫_{-1}^{2} x^{3}p) is linear", 705, 460, { size: 14, color: K.s }));
      });
    }, { eA: 1, eB: 0, b: 1, h: 0, z: 0, k: 0, s1: 0, gap: 0, suf: 0 });
    const n = F.note(s, 'Evaluating T(0, 0, 0) = (b, 0) immediately forces b = 0.');
    s.step('3A.1 Necessity Step 1: if T is linear, Result 3.10 forces T(0, 0, 0) = (0, 0)', t => {
      t.to(L, { b: 0 }, { dur: 1.1 });
      F.say(t, n, 'Evaluating T(0, 0, 0) = (b, 0) immediately forces b = 0.');
    });
    s.step('3A.1 Necessity Step 2: with b = 0, test homogeneity on v = (1, 1, 1) with scalar 2', t => {
      t.to(L, { h: 1 }, { dur: 1.2 });
      F.say(t, n, 'T(2, 2, 2) = (2, 12 + 8c) vs 2 T(1, 1, 1) = (2, 12 + 2c) → 8c = 2c ⇒ 6c = 0 ⇒ c = 0.');
    });
    s.step('3A.2 Subtlety: T(0) = (0, c sin 0) = (0, 0) does not catch b or c on the zero polynomial', t => {
      t.to(L, { eA: 0, eB: 1, z: 1 }, { dur: 0.8 });
      t.then(0.2);
      t.to(L, { k: 1 }, { dur: 0.7 });
      F.say(t, n, 'Instead test constant polynomials p(x) = 1 and 2p(x) = 2 under T(2p) = 2 T(p).');
    });
    s.step('3A.2 Slot 1 on p = 1: T(2) has 6 + 0 + b(2)(2) = 6 + 4b vs 2 T(1) = 6 + 2b ⇒ 2b = 0 ⇒ b = 0', t => {
      t.to(L, { s1: 1 }, { dur: 1.0 });
      F.say(t, n, 'Slot 2 on p = 1: ∫_{−1}^{2} x^{3}(2) = 2 int x^{3}(1) cancels, leaving c sin 2 = 2c sin 1.');
    });
    s.step('3A.2 Since sin(2) − 2 sin(1) = 2 sin(1)(cos(1) − 1) ≠ 0 (0 &lt; 1 &lt; π ⇒ sin 1 &gt; 0, cos 1 &lt; 1), so c = 0', t => {
      t.to(L, { gap: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { suf: 1, eA: 0.6 }, { dur: 0.8 });
      F.say(t, n, 'Conversely when b = c = 0, point evaluation, differentiation, and integration against x^{3} are linear, so T is.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3A.3 and 3A.4
  (function () {
    if (!document.getElementById('s-3a3-3a4-fn-form-pullback')) return;
    const s = new Scene('#s-3a3-3a4-fn-form-pullback');
    F.title(s, 'Exercises 3A.3-3A.4: the columns Te_{k} give the scalars A_{j,k}, and independence pulls back');
    const cx = [150, 300, 450];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3A.3 with n = 3, m = 2
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 540, 420, { title: '3A.3 (n = 3, m = 2 shown): T sends e_{k} to column k of A', color: K.T });
        const ecw = 44, ech = 28, acw = 66, ach = 30;
        for (let k = 0; k < 3; k++) {
          const ex = cx[k] - ecw / 2, ax = cx[k] - acw / 2;
          // e_k as a column of 3 slots, 1 in slot k
          ['', '', ''].forEach((_, r) => slots(ctx, ex, 92 + r * ech, [r === k ? '1' : '0'], { cw: ecw, ch: ech, color: K.v, textColor: r === k ? K.hi : C.GREY_B, fill: r === k ? K.hi : null }));
          tx(ctx, 'e_{' + (k + 1) + '}', cx[k], 192, { size: 15, color: K.v });
          vec(ctx, cx[k], 204, cx[k], 244, K.T, { width: 2.6 });
          tx(ctx, 'T', cx[k] + 12, 224, { size: 15, color: K.T, align: 'left' });
          // Te_k as a column of 2 slots
          for (let r = 0; r < 2; r++) {
            const lit = p.row > 0.01 && Math.abs(p.rowj - r) < 0.5;
            slots(ctx, ax, 252 + r * ach, ['A_{' + (r + 1) + ',' + (k + 1) + '}'], { cw: acw, ch: ach, color: lit ? K.hi : K.w, textColor: lit ? K.hi : C.WHITE, size: 15, fill: lit ? K.hi : null });
          }
          tx(ctx, 'Te_{' + (k + 1) + '}', cx[k], 330, { size: 15, color: K.w });
          // step 2: coefficients x_k and plus signs
          fade(ctx, p.ex, () => {
            tx(ctx, 'x_{' + (k + 1) + '}', ex - 8, 134, { size: 16, color: K.s, align: 'right' });
            tx(ctx, 'x_{' + (k + 1) + '}', ax - 8, 282, { size: 16, color: K.s, align: 'right' });
            if (k < 2) { tx(ctx, '+', cx[k] + 52, 134, { size: 18, color: C.GREY_A }); tx(ctx, '+', cx[k] + 52, 282, { size: 18, color: C.GREY_A }); }
          });
        }
        fade(ctx, p.ex, () => {
          tx(ctx, 'x =', 92, 134, { size: 16, color: K.v, align: 'right' });
          tx(ctx, 'Tx =', 84, 282, { size: 16, color: K.w, align: 'right' });
        });
        // text under the picture
        fade(ctx, 1 - p.ex, () => {
          tx(ctx, 'Te_{k} = (A_{1,k}, A_{2,k}): its slots name the scalars of column k', 300, 372, { size: 14, color: C.GREY_A });
          tx(ctx, 'm × n = 2 × 3 = 6 scalars A_{j,k} in all', 300, 402, { size: 14, color: K.s });
        });
        fade(ctx, p.ex * (1 - p.row), () => {
          tx(ctx, 'x = x_{1}e_{1} + x_{2}e_{2} + x_{3}e_{3}', 300, 372, { size: 15, color: K.v });
          tx(ctx, 'additivity and homogeneity: Tx = x_{1}Te_{1} + x_{2}Te_{2} + x_{3}Te_{3}', 300, 402, { size: 14, color: K.w });
        });
        fade(ctx, p.row, () => {
          const j1 = clamp(1.5 - p.rowj), j2 = clamp(p.rowj + 0.5);
          fade(ctx, 0.45 + 0.55 * j1, () => tx(ctx, '(Tx)_{1} = A_{1,1}x_{1} + A_{1,2}x_{2} + A_{1,3}x_{3}', 300, 372, { size: 15, color: j1 > 0.5 ? K.hi : K.w }));
          fade(ctx, 0.45 + 0.55 * j2, () => tx(ctx, '(Tx)_{2} = A_{2,1}x_{1} + A_{2,2}x_{2} + A_{2,3}x_{3}', 300, 402, { size: 15, color: j2 > 0.5 ? K.hi : K.w }));
          tx(ctx, 'slot j of Tx: walk along row j of the array', 300, 440, { size: 13.5, font: 'sans', color: C.GREY_A });
        });
      });
      // ---- right: 3A.4 with m = 3
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 590, 52, 340, 420, { title: '3A.4 (m = 3 shown): pulling back', color: K.s });
        blob(ctx, 664, 190, 62, 78, K.v); tx(ctx, 'V', 664, 98, { size: 17, color: K.v });
        blob(ctx, 856, 190, 62, 78, K.w); tx(ctx, 'W', 856, 98, { size: 17, color: K.w });
        vec(ctx, 730, 160, 790, 160, K.T, { width: 2.6 }); tx(ctx, 'T', 760, 146, { size: 16, color: K.T });
        const Ov = [628, 218], Ow = [826, 218];
        const vv = [[52, -36], [10, -64], [54, 6]], ww = [[58, -40], [12, -66], [60, 6]];
        vv.forEach(d => vec(ctx, ...Ov, Ov[0] + d[0], Ov[1] + d[1], K.v, { width: 2.2, head: 8 }));
        ww.forEach(d => vec(ctx, ...Ow, Ow[0] + d[0], Ow[1] + d[1], K.w, { width: 2.2, head: 8 }));
        [[vv, Ov, 'v_{', K.v], [ww, Ow, 'Tv_{', K.w]].forEach(([D, o, nm, col]) => {
          tx(ctx, nm + '1}', o[0] + D[0][0] + 6, o[1] + D[0][1] - 8, { size: 13.5, color: col, align: 'left' });
          tx(ctx, nm + '2}', o[0] + D[1][0] - 2, o[1] + D[1][1] - 12, { size: 13.5, color: col });
          tx(ctx, nm + '3}', o[0] + D[2][0] - 6, o[1] + D[2][1] + 18, { size: 13.5, color: col });
        });
        tx(ctx, 'independent in W (given)', 842, 290, { size: 13, font: 'sans', color: K.w });
        dot(ctx, ...Ov, K.hi, 4.5); dot(ctx, ...Ow, K.hi, 4.5);
        tx(ctx, '0', Ov[0] - 10, Ov[1] + 4, { size: 14, color: K.hi, align: 'right' });
        tx(ctx, '0', Ow[0] - 10, Ow[1] + 4, { size: 14, color: K.hi, align: 'right' });
        // step 4: a zero combination in V, sent to 0 in W
        fade(ctx, p.sum0, () => {
          bow(ctx, Ov[0] + 4, Ov[1] + 6, Ow[0] - 4, Ow[1] + 6, K.T, { bend: 34, u: p.sum0, width: 2 });
          tx(ctx, 'T(0) = 0', 748, 262, { size: 13.5, color: K.T });
          tx(ctx, 'a_{1}v_{1} + a_{2}v_{2} + a_{3}v_{3} = 0 in V', 760, 322, { size: 14.5, color: K.v });
        });
        fade(ctx, p.sum0 * (1 - p.ind), () => tx(ctx, 'T(a_{1}v_{1} + a_{2}v_{2} + a_{3}v_{3}) = T(0) = 0', 760, 350, { size: 14, color: K.T }));
        fade(ctx, p.ind, () => tx(ctx, 'a_{1}Tv_{1} + a_{2}Tv_{2} + a_{3}Tv_{3} = 0 in W', 760, 350, { size: 14.5, color: K.w }));
        fade(ctx, 0.35 + 0.65 * p.sum0, () => {
          tx(ctx, 'coefficients:', 690, 396, { size: 13.5, font: 'sans', color: C.GREY_A, align: 'right' });
          const lab = p.ind > 0.5 ? ['a_{1} = 0', 'a_{2} = 0', 'a_{3} = 0'] : ['a_{1}', 'a_{2}', 'a_{3}'];
          slots(ctx, 700, 378, lab, { cw: 66, ch: 36, gap: 6, color: p.ind > 0.5 ? K.s : C.GREY_B, textColor: p.ind > 0.5 ? K.s : C.WHITE, size: 14 });
        });
        fade(ctx, p.ind, () => tx(ctx, 'so v_{1}, v_{2}, v_{3} is linearly independent', 760, 446, { size: 14, font: 'sans', color: K.s }));
      });
    }, { eA: 1, eB: 0, ex: 0, row: 0, rowj: 0, sum0: 0, ind: 0 });
    const n = F.note(s, 'For each k ∈ {1, …, n}, Te_{k} lies in F^{m}, so write Te_{k} = (A_{1,k}, A_{2,k}, …, A_{m,k}).');
    s.step('3A.3 Step 1: let e<sub>1</sub>, …, e<sub>n</sub> be the standard basis of F<sup>n</sup> (1 in slot k, 0 elsewhere)', t => {
      F.say(t, n, 'For each k ∈ {1, …, n}, Te_{k} lies in F^{m}, so write Te_{k} = (A_{1,k}, A_{2,k}, …, A_{m,k}).');
    });
    s.step('3A.3 Step 2: any x = (x<sub>1</sub>, …, x<sub>n</sub>) in F<sup>n</sup> decomposes as x<sub>1</sub> e<sub>1</sub> + ⋯ + x<sub>n</sub> e<sub>n</sub>', t => {
      t.to(L, { ex: 1 }, { dur: 0.9 });
      F.say(t, n, 'By additivity & homogeneity of T, Tx = x_{1}(Te_{1}) + ⋯ + x_{n}(Te_{n}).');
    });
    s.step('3A.3 Step 3: add length-m lists coordinatewise in F<sup>m</sup> (Definitions 1.13 & 1.18)', t => {
      t.to(L, { row: 1 }, { dur: 0.7 });
      t.then(0.5);
      t.to(L, { rowj: 1 }, { dur: 0.9 });
      F.say(t, n, 'Slot j of Tx equals A_{j,1} x_{1} + ⋯ + A_{j,n} x_{n} for every j = 1, …, m, the required form.');
    });
    s.step('3A.4 Setup: suppose Tv<sub>1</sub>, …, Tv<sub>m</sub> is linearly independent in W, and a<sub>1</sub> v<sub>1</sub> + ⋯ + a<sub>m</sub> v<sub>m</sub> = 0', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.7 });
      t.to(L, { sum0: 1 }, { dur: 1.0 });
      F.say(t, n, 'Apply T to both sides and invoke T(0) = 0 (3.10): T(a_{1} v_{1} + ⋯ + a_{m} v_{m}) = 0.');
    });
    s.step('3A.4 Linearity pushes T inside the sum: a<sub>1</sub>(Tv<sub>1</sub>) + ⋯ + a<sub>m</sub>(Tv<sub>m</sub>) = 0 in W', t => {
      t.to(L, { ind: 1 }, { dur: 0.9 });
      F.say(t, n, 'Independence of Tv_{1}, …, Tv_{m} forces a_{1} = ⋯ = a_{m} = 0 → v_{1}, …, v_{m} is linearly independent.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3A.5 and 3A.6
  (function () {
    if (!document.getElementById('s-3a5-3a6-lvw-algebra-laws')) return;
    const s = new Scene('#s-3a5-3a6-lvw-algebra-laws');
    F.title(s, 'Exercises 3A.5-3A.6: every law on L(V, W) and on products is checked at one vector at a time');
    // 3A.5: W drawn as a plane; Su, Tu, Sv, Tv are sample image vectors
    const P = plane({ x: 186, y: 80, w: 266, h: 238, xr: [-0.3, 2.3], yr: [-0.3, 2.4], xlab: '', ylab: '' });
    const Su = [0.4, 0.3], Sv = [0.1, 1.2], Tu = [1.0, 0.2], Tv = [0.3, 0.4];
    // 3A.6 step 5: V and W planes, S a sample linear map
    const PV = plane({ x: 500, y: 132, w: 200, h: 200, xr: [-0.4, 1.9], yr: [-0.4, 1.7], xlab: '', ylab: '' });
    const PW = plane({ x: 720, y: 132, w: 200, h: 200, xr: [-0.6, 1.5], yr: [-0.3, 1.8], xlab: '', ylab: '' });
    const T1u = [1.2, 0.3], T2u = [0.3, 1.0];
    const Smap = v => [0.9 * v[0] - 0.4 * v[1], 0.3 * v[0] + 0.8 * v[1]];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3A.5
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 420, { title: '3A.5: S + T and λT are again linear maps', color: K.v });
        fade(ctx, 0.5 + 0.5 * (1 - p.w), () => {
          blob(ctx, 100, 190, 52, 72, K.v); tx(ctx, 'V', 100, 104, { size: 17, color: K.v });
          dot(ctx, 92, 166, K.v, 5); tx(ctx, 'u', 82, 166, { size: 15, color: K.v, align: 'right' });
          dot(ctx, 108, 214, K.v, 5); tx(ctx, 'v', 98, 214, { size: 15, color: K.v, align: 'right' });
          bow(ctx, 124, 170, 186, 150, K.T, { bend: -24, width: 2 }); tx(ctx, 'S, T', 156, 132, { size: 14, color: K.T });
          P.draw(ctx);
          tx(ctx, 'W', P.x + P.w - 6, P.y + 12, { size: 17, color: K.w, align: 'right' });
          const at = q => [P.X(q[0]), P.Y(q[1])];
          const add = (q, r) => [q[0] + r[0], q[1] + r[1]];
          // route 1: Su + Sv + Tu + Tv, tip to tail
          const r1 = [[0, 0]]; [Su, Sv, Tu, Tv].forEach(d => r1.push(add(r1[r1.length - 1], d)));
          for (let i = 0; i < 4; i++) vec(ctx, ...at(r1[i]), ...at(r1[i + 1]), K.w, { width: 2.2, head: 8 });
          tx(ctx, 'Su', P.X(0) - 5, P.Y(0.22), { size: 13.5, color: K.w, align: 'right' });
          tx(ctx, 'Sv', P.X(0.42), P.Y(0.9), { size: 13.5, color: K.w, align: 'right' });
          tx(ctx, 'Tu', P.X(1.0), P.Y(1.6) - 12, { size: 13.5, color: K.w });
          tx(ctx, 'Tv', P.X(1.62), P.Y(1.95), { size: 13.5, color: K.w, align: 'right' });
          // route 2: (S + T)u then (S + T)v
          const m = add(Su, Tu), e = r1[4];
          vec(ctx, ...at([0, 0]), ...at(m), K.T, { width: 2.6, u: p.r2 });
          vec(ctx, ...at(m), ...at(e), K.T, { width: 2.6, u: p.r2 });
          fade(ctx, p.r2, () => {
            tx(ctx, '(S + T)u', P.X(0.95), P.Y(0.2) + 12, { size: 13.5, color: K.T, align: 'left' });
            tx(ctx, '(S + T)v', P.X(1.68) + 8, P.Y(1.1), { size: 13.5, color: K.T, align: 'left' });
          });
          dot(ctx, ...at(e), K.hi, 5);
          tx(ctx, '(S + T)(u + v)', P.X(e[0]) - 10, P.Y(e[1]) - 4, { size: 13.5, color: K.hi, align: 'right' });
          tx(ctx, 'both routes end at the same point of W', 245, 340, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, '(λT)(av) = λ(T(av)) = λ(a Tv) = a((λT)v)', 245, 364, { size: 14, color: K.s });
        });
        // step 2: L(V, W) sits inside the function space W^V
        fade(ctx, p.w, () => {
          blob(ctx, 245, 422, 200, 42, C.GREY_B, { fillAlpha: 0.05 });
          tx(ctx, 'W^{V}', 78, 422, { size: 16, color: C.GREY_B });
          blob(ctx, 280, 422, 140, 30, K.U, { fillAlpha: 0.14 });
          tx(ctx, 'L(V, W), a subspace of W^{V} (1B.7)', 280, 408, { size: 13.5, color: K.U });
          const pts = [[178, '0'], [222, 'S'], [266, 'T'], [320, 'S + T'], [376, 'λT']];
          pts.forEach(([x, lb], i) => { dot(ctx, x, 426, i === 0 ? K.hi : K.T, 4.5); tx(ctx, lb, x, 440, { size: 13.5, color: i === 0 ? K.hi : K.T }); });
        });
      });
      // ---- right: 3A.6, three pictures in turn
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 52, 450, 420, { title: '3A.6: products of linear maps (3.8)', color: K.T });
        // composition ST
        fade(ctx, 1 - Math.max(p.c4, p.c5), () => {
          const bx = [560, 705, 850];
          ['U', 'V', 'W'].forEach((nm, i) => { blob(ctx, bx[i], 196, 50, 64, [K.v, K.w, K.w][i]); tx(ctx, nm, bx[i] + (i === 1 ? 0 : 0), 124, { size: 16, color: [K.v, K.w, K.w][i] }); dot(ctx, bx[i], 200, K.hi, 5); });
          vec(ctx, 572, 200, 690, 200, K.T, { width: 2.4 }); tx(ctx, 'T', 632, 186, { size: 15, color: K.T });
          vec(ctx, 717, 200, 835, 200, K.T, { width: 2.4 }); tx(ctx, 'S', 776, 186, { size: 15, color: K.T });
          bow(ctx, 560, 192, 850, 192, K.T, { bend: -56, width: 2, dash: [6, 4] }); tx(ctx, 'ST', 705, 106, { size: 15, color: K.T });
          tx(ctx, 'au + bw', 560, 280, { size: 14, color: K.v });
          tx(ctx, 'aTu + bTw', 705, 280, { size: 14, color: K.w });
          tx(ctx, 'aS(Tu) + bS(Tw)', 850, 280, { size: 14, color: K.w });
          tx(ctx, '(ST)(au + bw) = S(T(au + bw))', 705, 326, { size: 15, color: C.GREY_A });
          tx(ctx, '= S(aTu + bTw)', 705, 356, { size: 15, color: K.T });
          tx(ctx, 'T linear', 830, 356, { size: 13, font: 'sans', color: K.T, align: 'left' });
          tx(ctx, '= aS(Tu) + bS(Tw)', 705, 386, { size: 15, color: K.s });
          tx(ctx, 'S linear', 830, 386, { size: 13, font: 'sans', color: K.s, align: 'left' });
          tx(ctx, 'so ST ∈ L(U, W)', 705, 430, { size: 14.5, color: K.hi });
        });
        // associativity and identity
        fade(ctx, p.c4 * (1 - p.c5), () => {
          const xs = [540, 660, 780, 890], y = 216;
          const nm = ['u', 'T_{3}u', 'T_{2}(T_{3}u)', 'T_{1}(T_{2}(T_{3}u))'];
          xs.forEach((x, i) => dot(ctx, x, y, i === 3 ? K.hi : K.w, 5));
          [['T_{3}', 0], ['T_{2}', 1], ['T_{1}', 2]].forEach(([lb, i]) => { vec(ctx, xs[i] + 8, y, xs[i + 1] - 8, y, K.T, { width: 2.4 }); tx(ctx, lb, (xs[i] + xs[i + 1]) / 2, y + 16, { size: 14, color: K.T }); });
          tx(ctx, nm[0], xs[0], y - 18, { size: 14, color: K.v });
          tx(ctx, nm[1], xs[1], y - 18, { size: 14, color: K.w });
          tx(ctx, nm[2], xs[2], y - 18, { size: 14, color: K.w });
          tx(ctx, nm[3], 905, y + 42, { size: 14, color: K.hi, align: 'right' });
          bow(ctx, xs[1], y - 30, xs[3], y - 30, C.GOLD_E, { bend: -38, width: 2, dash: [6, 4] }); tx(ctx, 'T_{1}T_{2}', 835, 132, { size: 14, color: C.GOLD_E });
          bow(ctx, xs[0], y + 30, xs[2], y + 30, C.GOLD_E, { bend: 38, width: 2, dash: [6, 4] }); tx(ctx, 'T_{2}T_{3}', 600, 284, { size: 14, color: C.GOLD_E });
          tx(ctx, '((T_{1}T_{2})T_{3})u = (T_{1}T_{2})(T_{3}u) = T_{1}(T_{2}(T_{3}u))', 705, 330, { size: 14, color: C.GREY_A });
          tx(ctx, '(T_{1}(T_{2}T_{3}))u = T_{1}((T_{2}T_{3})u) = T_{1}(T_{2}(T_{3}u))', 705, 358, { size: 14, color: C.GREY_A });
          tx(ctx, 'both are the same three steps in a row', 705, 388, { size: 13.5, font: 'sans', color: K.hi });
          tx(ctx, '(TI_{V})v = T(I_{V}v) = Tv = I_{W}(Tv) = (I_{W}T)v', 705, 428, { size: 14.5, color: K.s });
        });
        // distributivity: the two sides
        fade(ctx, p.c5, () => {
          tx(ctx, '((S_{1} + S_{2})T)u = (S_{1} + S_{2})(Tu) = S_{1}(Tu) + S_{2}(Tu)', 705, 98, { size: 14, color: C.GREY_A });
          tx(ctx, 'only the definition of S_{1} + S_{2} is used', 705, 120, { size: 13, font: 'sans', color: C.GREY_B });
          PV.draw(ctx); PW.draw(ctx);
          tx(ctx, 'V', PV.x + 8, PV.y + 12, { size: 16, color: K.v, align: 'left' });
          tx(ctx, 'W', PW.x + 8, PW.y + 12, { size: 16, color: K.w, align: 'left' });
          const ov = [PV.X(0), PV.Y(0)], ow = [PW.X(0), PW.Y(0)];
          const sm = [T1u[0] + T2u[0], T1u[1] + T2u[1]];
          vec(ctx, ...ov, PV.X(T1u[0]), PV.Y(T1u[1]), K.v, { width: 2.2, head: 8 });
          vec(ctx, ...ov, PV.X(T2u[0]), PV.Y(T2u[1]), K.v, { width: 2.2, head: 8 });
          seg(ctx, PV.X(T1u[0]), PV.Y(T1u[1]), PV.X(sm[0]), PV.Y(sm[1]), K.v, { width: 1.2, dash: [4, 4] });
          seg(ctx, PV.X(T2u[0]), PV.Y(T2u[1]), PV.X(sm[0]), PV.Y(sm[1]), K.v, { width: 1.2, dash: [4, 4] });
          vec(ctx, ...ov, PV.X(sm[0]), PV.Y(sm[1]), K.hi, { width: 2.6 });
          tx(ctx, 'T_{1}u', PV.X(T1u[0]) + 4, PV.Y(T1u[1]) + 14, { size: 13.5, color: K.v, align: 'left' });
          tx(ctx, 'T_{2}u', PV.X(T2u[0]) - 6, PV.Y(T2u[1]) - 6, { size: 13.5, color: K.v, align: 'right' });
          tx(ctx, 'T_{1}u + T_{2}u', PV.X(sm[0]) - 4, PV.Y(sm[1]) - 12, { size: 13.5, color: K.hi, align: 'right' });
          bow(ctx, PV.x + PV.w - 6, PV.y + 44, PW.x + 6, PW.y + 44, K.T, { bend: 16, width: 2 }); tx(ctx, 'S', (PV.x + PV.w + PW.x) / 2, PV.y + 64, { size: 15, color: K.T });
          const a = Smap(T1u), b = Smap(T2u), c = Smap(sm);
          vec(ctx, ...ow, PW.X(a[0]), PW.Y(a[1]), K.w, { width: 2.2, head: 8 });
          vec(ctx, ...ow, PW.X(b[0]), PW.Y(b[1]), K.w, { width: 2.2, head: 8 });
          seg(ctx, PW.X(a[0]), PW.Y(a[1]), PW.X(c[0]), PW.Y(c[1]), K.w, { width: 1.2, dash: [4, 4] });
          seg(ctx, PW.X(b[0]), PW.Y(b[1]), PW.X(c[0]), PW.Y(c[1]), K.w, { width: 1.2, dash: [4, 4] });
          vec(ctx, ...ow, PW.X(c[0]), PW.Y(c[1]), K.hi, { width: 2.6 });
          tx(ctx, 'S(T_{1}u)', PW.X(a[0]) + 4, PW.Y(a[1]) + 14, { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, 'S(T_{2}u)', PW.X(b[0]) - 6, PW.Y(b[1]) + 2, { size: 13.5, color: K.w, align: 'right' });
          tx(ctx, 'S(T_{1}u + T_{2}u)', PW.X(c[0]) - 8, PW.Y(c[1]) - 10, { size: 13.5, color: K.hi, align: 'right' });
          tx(ctx, '(S(T_{1} + T_{2}))u = S(T_{1}u + T_{2}u) = S(T_{1}u) + S(T_{2}u)', 705, 404, { size: 14, color: C.GREY_A });
          tx(ctx, 'the last step needs S additive: S keeps the parallelogram', 705, 432, { size: 13, font: 'sans', color: K.T });
        });
      });
    }, { eA: 1, eB: 0, r2: 1, w: 0, c4: 0, c5: 0 });
    const n = F.note(s, '(S+T)(u+v) = Su+Sv+Tu+Tv = (S+T)u + (S+T)v; (λ T)(av) = λ(a Tv) = a((λ T)v).');
    s.step('3A.5 First check closure: S + T and λ T actually lie in L(V, W) (not merely W<sup>V</sup>)', t => {
      F.say(t, n, '(S+T)(u+v) = Su+Sv+Tu+Tv = (S+T)u + (S+T)v; (λ T)(av) = λ(a Tv) = a((λ T)v).');
    });
    s.step('3A.5 Note L(V, W) is a subspace of function space W<sup>V</sup> (Exercise 1B.7)', t => {
      t.to(L, { w: 1 }, { dur: 0.9 });
      F.say(t, n, 'Or check all 6 axiom groups of 1.20 directly by evaluating both sides at each v ∈ V.');
    });
    s.step('3A.6 First check ST in L(U, W): (ST)(au + bw) = S(a Tu + b Tw) = a S(Tu) + b S(Tw)', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      F.say(t, n, 'Uses linearity of T first, then linearity of S.');
    });
    s.step('3A.6 Associativity & Identity: ((T<sub>1</sub> T<sub>2</sub>)T<sub>3</sub>)u = (T<sub>1</sub> T<sub>2</sub>)(T<sub>3</sub> u) = T<sub>1</sub>(T<sub>2</sub>(T<sub>3</sub> u)) = (T<sub>1</sub>(T<sub>2</sub> T<sub>3</sub>))u', t => {
      t.to(L, { c4: 1 }, { dur: 0.8 });
      F.say(t, n, 'And (TI_{V})v = T(I_{V} v) = Tv = I_{W}(Tv) = (I_{W} T)v.');
    });
    s.step('3A.6 Subtle asymmetry in distributivity: ((S<sub>1</sub>+S<sub>2</sub>)T)u = S<sub>1</sub>(Tu) + S<sub>2</sub>(Tu) uses only the definition of S<sub>1</sub> + S<sub>2</sub>', t => {
      t.to(L, { c5: 1 }, { dur: 0.8 });
      F.say(t, n, 'Whereas (S(T_{1}+T_{2}))u = S(T_{1} u + T_{2} u) = S(T_{1} u) + S(T_{2} u) requires additivity of S.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3A.7
  (function () {
    if (!document.getElementById('s-3a7-one-dim-operators')) return;
    const s = new Scene('#s-3a7-one-dim-operators');
    F.title(s, 'Exercise 3A.7: on a 1-dimensional V, every operator T is multiplication by one scalar λ');
    const O = 440, U = 62, yTop = 160, yBot = 330;     // u is 62 units long; sample λ = 1.5, a = 2, c = -2
    const X = k => O + k * U;
    const lam = 1.5, a = 2, c = -2;
    function line(ctx, y, color, l1, l2) {
      seg(ctx, X(-4.3), y, X(7.2), y, color, { width: 2 });
      for (let k = -4; k <= 7; k++) {
        seg(ctx, X(k), y - 5, X(k), y + 5, C.GREY_C, { width: 1.4 });
        if (k >= -3 && k <= 6) tx(ctx, k === 0 ? '0' : k === 1 ? 'u' : k === -1 ? '-u' : k + 'u', X(k), y + 18, { size: 13, color: C.GREY_C });
      }
      tx(ctx, l1, 64, y - 10, { size: 14, font: 'sans', color, align: 'left' });
      tx(ctx, l2, 64, y + 12, { size: 14, font: 'sans', color, align: 'left' });
    }
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 40, 52, 880, 420, { title: 'T ∈ L(V) drawn as a map from the line V to itself (sample λ = 1.5)', color: C.GREY_D, titleColor: C.GREY_B });
      line(ctx, yTop, K.v, 'V = span(u)', 'dim V = 1');
      vec(ctx, X(0), yTop, X(1), yTop, K.v, { width: 4 });
      tx(ctx, 'u ≠ 0', X(0.5), yTop - 18, { size: 15, color: K.v });
      // v = a u
      fade(ctx, Math.max(p.v0, p.v), () => {
        vec(ctx, X(0), yTop + 0, X(a), yTop, C.BLUE_D, { width: 2.4, dash: [6, 4] });
        tx(ctx, 'v = au, a = 2', X(a) + 8, yTop - 18, { size: 14.5, color: C.BLUE_D, align: 'left' });
      });
      fade(ctx, p.v0 * (1 - p.tu), () => tx(ctx, 'every v ∈ V is au for exactly one a ∈ F', 480, 250, { size: 15, font: 'sans', color: C.GREY_A }));
      // bottom line: V again, as the place T lands
      fade(ctx, p.tu, () => {
        line(ctx, yBot, K.w, 'V again:', 'T ∈ L(V) lands here');
        vec(ctx, X(1), yTop + 8, X(lam), yBot - 8, K.T, { width: 2.4, u: p.tu });
        tx(ctx, 'T', (X(1) + X(lam)) / 2 - 12, (yTop + yBot) / 2, { size: 16, color: K.T, align: 'right' });
        vec(ctx, X(0), yBot, X(lam), yBot, K.w, { width: 4, u: p.tu });
        tx(ctx, 'Tu = λu', X(lam) - 16, yBot - 18, { size: 15, color: K.w, align: 'right' });
        tx(ctx, 'λ = 1.5', X(lam) + 10, yBot - 18, { size: 15, color: K.s, align: 'left' });
      });
      // Tv = a(Tu): two copies of Tu end to end
      fade(ctx, p.v, () => {
        vec(ctx, X(a) + 4, yTop + 8, X(a * lam) - 2, yBot - 8, K.T, { width: 2.4, u: p.v });
        vec(ctx, X(0), yBot + 34, X(lam), yBot + 34, K.w, { width: 2.2, head: 8, u: p.v });
        vec(ctx, X(lam), yBot + 34, X(2 * lam), yBot + 34, K.w, { width: 2.2, head: 8, u: p.v });
        tx(ctx, 'a(Tu) = Tu + Tu', X(2 * lam) + 10, yBot + 34, { size: 14, color: K.w, align: 'left' });
        dot(ctx, X(a * lam), yBot, K.hi, 6);
        tx(ctx, 'Tv = 3u', X(a * lam) + 10, yBot - 18, { size: 15, color: K.hi, align: 'left' });
      });
      // every point k u goes to λ k u
      fade(ctx, p.lam, () => {
        for (const k of [-2, -1, 3, 4]) vec(ctx, X(k), yTop + 8, X(lam * k), yBot - 8, K.T, { width: 1.4, head: 7, u: p.lam });
        tx(ctx, 'Tv = 3u = 1.5 · (2u) = λv', 480, 420, { size: 16, color: K.s });
        tx(ctx, 'a(λu) = (aλ)u = (λa)u = λ(au): T stretches the whole line by the same λ', 480, 450, { size: 14, font: 'sans', color: C.GREY_A });
      });
      // another basis vector u' = c u gives the same λ
      fade(ctx, p.cu, () => {
        vec(ctx, X(0), yTop - 30, X(c), yTop - 30, K.U, { width: 3, u: p.cu });
        tx(ctx, "u' = cu, c = -2", X(c) - 6, yTop - 48, { size: 14.5, color: K.U, align: 'left' });
        vec(ctx, X(c), yTop + 8, X(c * lam), yBot - 8, K.T, { width: 2.4, u: p.cu });
        dot(ctx, X(c * lam), yBot, K.U, 6);
        tx(ctx, "T(u') = -3u = λu'", X(c * lam) + 30, yBot + 42, { size: 14.5, color: K.U });
      });
    }, { v0: 1, tu: 0, v: 0, lam: 0, cu: 0 });
    const n = F.note(s, 'Every vector in V has the form v = a · u for a unique scalar a ∈ F.');
    s.step('3A.7 Step 1: because dim V = 1, V has a basis of length 1 consisting of a single vector u ≠ 0', t => {
      F.say(t, n, 'Every vector in V has the form v = a · u for a unique scalar a ∈ F.');
    });
    s.step('3A.7 Step 2: apply T to the basis vector u; since T ∈ L(V), the output Tu lies back in V', t => {
      t.to(L, { tu: 1, v0: 0 }, { dur: 1.1 });
      F.say(t, n, 'Expanding Tu on the basis u gives Tu = λ · u for a unique scalar λ ∈ F.');
    });
    s.step('3A.7 Step 3: take any vector v ∈ V and write v = a · u (a ∈ F)', t => {
      t.to(L, { v: 1 }, { dur: 1.2 });
      F.say(t, n, 'Homogeneity of T gives Tv = T(a u) = a (Tu) = a (λ u).');
    });
    s.step('3A.7 Step 4: apply field commutativity & mixed associativity (1.3, 1.20)', t => {
      t.to(L, { lam: 1 }, { dur: 1.1 });
      F.say(t, n, 'a(λ u) = (a λ)u = (λ a)u = λ(a u) = λ v for all v ∈ V.');
    });
    s.step('Check independence of basis choice: replacing u by c·u (c ≠ 0) gives T(cu) = c(λ u) = λ(cu), the same λ', t => {
      t.to(L, { cu: 1 }, { dur: 1.1 });
      F.say(t, n, 'The eigenvalue scalar λ depends only on T, foreshadowing Chapter 5.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3A.8 and 3A.9
  (function () {
    if (!document.getElementById('s-3a8-3a9-splitting-axioms')) return;
    const s = new Scene('#s-3a8-3a9-splitting-axioms');
    F.title(s, 'Exercises 3A.8-3A.9: homogeneity without additivity, and additivity without complex homogeneity');
    const P = plane({ x: 44, y: 82, w: 402, h: 312, xr: [-1.6, 2.5], yr: [-1.6, 2.5], xlab: 'x', ylab: 'y', ticks: { x: [1, 2], y: [1, 2] } });
    const Z = plane({ x: 500, y: 82, w: 420, h: 312, xr: [-1.6, 2.6], yr: [-2.5, 2.5], xlab: 'Re', ylab: 'Im', ticks: { x: [2], y: [-2, 2] } });
    const lvl = k => x => cbrt(k * k * k - x * x * x);     // the level set phi = k as a graph y(x)
    const w0 = [0.6, cbrt(1 - 0.216)];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3A.8
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 420, { title: '3A.8: φ(x, y) = (x^{3} + y^{3})^{1/3} on R^{2}', color: K.p });
        P.draw(ctx);
        const O = [P.X(0), P.Y(0)];
        curve(ctx, P, lvl(1), -1.6, 2.5, K.f, { width: 2.6 });
        tx(ctx, 'φ = 1', P.X(1.5) - 12, P.Y(-1.33), { size: 14, color: K.f, align: 'right' });
        // homogeneity: level sets are scaled copies
        fade(ctx, p.hom * (1 - 0.7 * p.add), () => {
          curve(ctx, P, lvl(2), -1.6, 2.5, K.f, { width: 1.8, dash: [7, 5] });
          tx(ctx, 'φ = 2', P.X(2.2), P.Y(lvl(2)(2.2)) - 14, { size: 14, color: K.f, align: 'left' });
          curve(ctx, P, lvl(-1), -1.6, 2.5, K.f, { width: 1.8, dash: [3, 4] });
          tx(ctx, 'φ = -1', P.X(-1.55), P.Y(-1.0), { size: 14, color: K.f, align: 'left' });
          vec(ctx, ...O, P.X(2 * w0[0]), P.Y(2 * w0[1]), K.s, { width: 2.2, dash: [6, 4] });
          vec(ctx, ...O, P.X(-w0[0]), P.Y(-w0[1]), K.s, { width: 2.2, dash: [6, 4] });
          vec(ctx, ...O, P.X(w0[0]), P.Y(w0[1]), K.v, { width: 3 });
          tx(ctx, 'w', P.X(w0[0]) - 8, P.Y(w0[1]) + 2, { size: 15, color: K.v, align: 'right' });
          tx(ctx, '2w', P.X(2 * w0[0]) - 8, P.Y(2 * w0[1]), { size: 15, color: K.s, align: 'right' });
          tx(ctx, '-w', P.X(-w0[0]) - 6, P.Y(-w0[1]) + 10, { size: 15, color: K.s, align: 'right' });
        });
        // additivity fails at u = (1, 0), v = (0, 1)
        fade(ctx, p.add, () => {
          curve(ctx, P, lvl(Math.cbrt(2)), -1.6, 2.5, K.bad, { width: 1.6, dash: [2, 4] });
          vec(ctx, ...O, P.X(1), P.Y(0), K.v, { width: 2.6 }); tx(ctx, 'u', P.X(1) - 14, P.Y(0) + 16, { size: 15, color: K.v });
          vec(ctx, ...O, P.X(0), P.Y(1), K.v, { width: 2.6 }); tx(ctx, 'v', P.X(0) - 12, P.Y(1) - 4, { size: 15, color: K.v });
          seg(ctx, P.X(1), P.Y(0), P.X(1), P.Y(1), K.v, { width: 1.2, dash: [4, 4] });
          seg(ctx, P.X(0), P.Y(1), P.X(1), P.Y(1), K.v, { width: 1.2, dash: [4, 4] });
          vec(ctx, ...O, P.X(1), P.Y(1), K.bad, { width: 2.8 }); dot(ctx, P.X(1), P.Y(1), K.bad, 5);
          tx(ctx, 'u + v', P.X(1) + 10, P.Y(1) - 2, { size: 14, color: K.bad, align: 'left' });
          curve(ctx, P, lvl(2), -1.6, 2.5, K.f, { width: 1.8, dash: [7, 5] });
        });
        fade(ctx, 1 - Math.max(p.hom, p.add), () => {
          tx(ctx, 'on R alone: φ(x) = φ(x · 1) = xφ(1), a line through 0', 245, 414, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'R^{2} has two directions, room for a curved level set', 245, 442, { size: 13.5, font: 'sans', color: K.f });
        });
        fade(ctx, p.hom * (1 - p.add), () => {
          tx(ctx, '((ax)^{3} + (ay)^{3})^{1/3} = a(x^{3} + y^{3})^{1/3}', 245, 414, { size: 15, color: K.s });
          tx(ctx, 'level set φ = a is a times the level set φ = 1 (a = 2, -1)', 245, 442, { size: 13.5, font: 'sans', color: C.GREY_A });
        });
        fade(ctx, p.add, () => {
          tx(ctx, 'φ(u) + φ(v) = 1 + 1 = 2', 245, 410, { size: 15, color: K.s });
          tx(ctx, 'φ(u + v) = φ(1, 1) = 2^{1/3} ≈ 1.26 ≠ 2', 245, 434, { size: 15, color: K.bad });
          tx(ctx, '(1, 1) sits on the dotted level set φ = 2^{1/3}, inside φ = 2', 245, 457, { size: 13, font: 'sans', color: K.bad });
        });
      });
      // ---- right: 3A.9
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 52, 450, 420, { title: '3A.9: φ(z) = z̄ on C, a mirror in the real axis', color: K.e });
        Z.draw(ctx);
        seg(ctx, Z.x, Z.Y(0), Z.x + Z.w, Z.Y(0), K.hi, { width: 2, dash: [8, 5] });
        tx(ctx, 'mirror', Z.X(-1.55), Z.Y(0) - 12, { size: 13, font: 'sans', color: K.hi, align: 'left' });
        const O = [Z.X(0), Z.Y(0)], at = q => [Z.X(q[0]), Z.Y(q[1])];
        const w = [1.5, 0.5], z = [0.5, 1.5], sm = [2, 2];
        fade(ctx, (0.35 + 0.65 * p.conj) * (1 - 0.8 * p.rot), () => {
          vec(ctx, ...O, ...at(w), K.v, { width: 2.4 }); tx(ctx, 'w = 1.5 + 0.5i', Z.X(w[0]) + 8, Z.Y(w[1]) + 4, { size: 13.5, color: K.v, align: 'left' });
          vec(ctx, ...O, ...at(z), K.v, { width: 2.4 }); tx(ctx, 'z = 0.5 + 1.5i', Z.X(0) - 8, Z.Y(z[1]), { size: 13.5, color: K.v, align: 'right' });
          seg(ctx, ...at(w), ...at(sm), K.v, { width: 1.2, dash: [4, 4] }); seg(ctx, ...at(z), ...at(sm), K.v, { width: 1.2, dash: [4, 4] });
          vec(ctx, ...O, ...at(sm), K.v, { width: 2.8 }); tx(ctx, 'w + z = 2 + 2i', Z.X(sm[0]) + 8, Z.Y(sm[1]) - 10, { size: 13.5, color: K.v, align: 'right' });
          fade(ctx, p.conj, () => {
            const cw = [w[0], -w[1]], cz = [z[0], -z[1]], cs = [sm[0], -sm[1]];
            vec(ctx, ...O, ...at(cw), K.w, { width: 2.4, u: p.conj }); tx(ctx, 'w̄', Z.X(cw[0]) + 8, Z.Y(cw[1]) - 4, { size: 14, color: K.w, align: 'left' });
            vec(ctx, ...O, ...at(cz), K.w, { width: 2.4, u: p.conj }); tx(ctx, 'z̄', Z.X(cz[0]) - 6, Z.Y(cz[1]) + 8, { size: 14, color: K.w, align: 'right' });
            seg(ctx, ...at(cw), ...at(cs), K.w, { width: 1.2, dash: [4, 4] }); seg(ctx, ...at(cz), ...at(cs), K.w, { width: 1.2, dash: [4, 4] });
            vec(ctx, ...O, ...at(cs), K.w, { width: 2.8, u: p.conj }); tx(ctx, 'w̄ + z̄ = 2 - 2i', Z.X(cs[0]) + 8, Z.Y(cs[1]) + 12, { size: 13.5, color: K.w, align: 'left' });
          });
        });
        // homogeneity over C fails at λ = i, z = 1
        fade(ctx, p.rot, () => {
          dot(ctx, ...at([1, 0]), C.WHITE, 5); tx(ctx, '1', Z.X(1) + 4, Z.Y(0) + 16, { size: 14, color: C.WHITE, align: 'left' });
          ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.arc(...O, Z.k, 0, -Math.PI / 2 * p.rot, true); ctx.stroke(); ctx.restore();
          vec(ctx, ...O, ...at([0, 1]), K.s, { width: 3, u: p.rot });
          tx(ctx, 'iφ(1) = i', Z.X(0) - 10, Z.Y(1) - 2, { size: 14.5, color: K.s, align: 'right' });
          vec(ctx, ...O, ...at([0, -1]), K.bad, { width: 3, u: p.rot });
          tx(ctx, 'φ(i · 1) = φ(i) = -i', Z.X(0) - 10, Z.Y(-1) + 2, { size: 14.5, color: K.bad, align: 'right' });
          seg(ctx, Z.X(0) + 8, Z.Y(1), Z.X(0) + 8, Z.Y(-1), K.hi, { width: 1.2, dash: [2, 4] });
        });
        fade(ctx, 1 - p.rot, () => {
          tx(ctx, 'mirror the parallelogram: still a parallelogram', 705, 414, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'φ(w + z) = φ(w) + φ(z): additive', 705, 442, { size: 15, color: K.w });
        });
        fade(ctx, p.rot, () => {
          tx(ctx, 'multiplying by i turns a quarter turn; the mirror turns it back', 705, 414, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'φ(i · 1) = -i ≠ i = iφ(1): not C-linear', 705, 442, { size: 15, color: K.bad });
        });
      });
    }, { eA: 1, eB: 0, hom: 0, add: 0, conj: 0, rot: 0 });
    const n = F.note(s, 'In R^{2} we have distinct directions: define φ(x, y) = (x^{3} + y^{3})^{1/3} (the real cube root).');
    s.step('3A.8 Why R<sup>2</sup> → R is needed: on 1D R → R, homogeneity φ(ax)=a φ(x) already forces φ(x) = x φ(1), which is linear', t => {
      F.say(t, n, 'In R^{2} we have distinct directions: define φ(x, y) = (x^{3} + y^{3})^{1/3} (the real cube root).');
    });
    s.step('3A.8 Homogeneity check for all a ∈ R (positive, zero, and negative)', t => {
      t.to(L, { hom: 1 }, { dur: 1.0 });
      F.say(t, n, '((ax)^{3} + (ay)^{3})^{1/3} = (a^{3}(x^{3} + y^{3}))^{1/3} = a · (x^{3} + y^{3})^{1/3} = a φ(x, y).');
    });
    s.step('3A.8 Additivity failure: take u = (1, 0) and v = (0, 1) in R<sup>2</sup>', t => {
      t.to(L, { add: 1 }, { dur: 1.0 });
      F.say(t, n, 'φ(u + v) = φ(1, 1) = 2^{1/3} ≠ 2 = 1 + 1 = φ(1, 0) + φ(0, 1) → φ is not additive.');
    });
    s.step('3A.9 Complex vector space C over F = C: define complex conjugation φ(a + bi) = a − bi on C', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.7 });
      t.to(L, { conj: 1 }, { dur: 1.1 });
      F.say(t, n, 'Additivity holds: φ((a+bi)+(c+di)) = (a+c) − (b+d)i = (a-bi) + (c-di) = φ(a+bi) + φ(c+di).');
    });
    s.step('3A.9 Complex homogeneity fails at λ = i, z = 1: φ(i · 1) = φ(i) = −i', t => {
      t.to(L, { rot: 1 }, { dur: 1.1 });
      F.say(t, n, 'Whereas i · φ(1) = i · 1 = +i ≠ −i (note: conjugation is linear if C is viewed as a space over R).');
    });
    s.done();
  })();
})();
