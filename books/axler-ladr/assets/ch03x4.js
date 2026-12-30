/* Axler, Linear Algebra Done Right 4e, ch03x4 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, fade, clamp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, dim green,
  // subspace purple, null space or failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, bad: C.RED, hi: C.YELLOW };

  // A small cross mark (for a slot that cannot exist).
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }

  // An oblique picture of R^3: x toward the viewer (down-left), y to the right, z up.
  function oblique(O, ex, ey, ez) {
    return (x, y, z) => [O[0] + x * ex[0] + y * ey[0] + z * ez[0], O[1] + x * ex[1] + y * ey[1] + z * ez[1]];
  }
  // A filled polygon through stage points.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.moveTo(...pts[0]); pts.slice(1).forEach(q => ctx.lineTo(...q)); ctx.closePath();
    ctx.globalAlpha *= o.fillAlpha ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.14;
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.5; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // A line of text in coloured pieces, centred on cx: parts = [[text, color], ...].
  function row(ctx, parts, cx, y, o = {}) {
    const size = o.size ?? 15, font = o.font ?? 'math';
    ctx.save(); ctx.globalAlpha = 0;
    const ws = parts.map(([t]) => tx(ctx, t, 0, -100, { size, font, align: 'left' }));
    ctx.restore();
    let x = cx - ws.reduce((a, b) => a + b, 0) / 2;
    parts.forEach(([t, col], i) => { tx(ctx, t, x, y, { size, font, color: col, align: 'left' }); x += ws[i]; });
  }

  // ---------------------------------------------------------------- Scene 1: 3B.12-3B.15
  (function () {
    if (!document.getElementById('s-3b12-3b15-nullity-deductions')) return;
    const s = new Scene('#s-3b12-3b15-nullity-deductions');
    F.title(s, 'Exercises 3B.12-3B.15: dim null T decides surjectivity, and finite null T and range T force a finite V');
    const rows = [
      { head: '3B.12   T : F^{4} → F^{2}', sp: 'null T = span((5, 1, 0, 0), (0, 0, 7, 1))', V: 'F^{4}', W: 'F^{2}', n: 4, k: 2, m: 2, eq: '4 - 2 = 2', verdict: 'range T = F^{2}' },
      { head: '3B.13   T : R^{8} → R^{5}', sp: 'null T = U, a 3-dimensional subspace of R^{8}', V: 'R^{8}', W: 'R^{5}', n: 8, k: 3, m: 5, eq: '8 - 3 = 5', verdict: 'range T = R^{5}' },
      { head: '3B.14   T : F^{5} → F^{2} ?', sp: 'U = span((3, 1, 0, 0, 0), (0, 0, 1, 1, 1))', V: 'F^{5}', W: 'F^{2}', n: 5, k: 2, m: 2, eq: '5 - 2 = 3', verdict: 'impossible' }
    ];
    const cw = 32, ch = 26, pit = 36, bx = 104;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the dimension count, one cell per basis vector
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 30, 52, 452, 420, { title: 'One cell per basis vector: red = null T, teal = range T', color: K.s });
        rows.forEach((r, i) => {
          const y0 = 84 + i * 128, a = 0.4 + 0.6 * p['r' + i], u = p['a' + i], ok = r.n - r.k <= r.m;
          fade(ctx, a, () => {
            tx(ctx, r.head, 46, y0 + 12, { size: 15, color: C.WHITE, align: 'left' });
            fade(ctx, u, () => tx(ctx, r.verdict, 466, y0 + 12, { size: 14.5, color: ok ? K.w : K.bad, align: 'right', font: ok ? 'math' : 'sans', bold: !ok }));
            tx(ctx, r.sp, 46, y0 + 34, { size: 13.5, color: K.bad, align: 'left' });
            tx(ctx, r.V, bx - 10, y0 + 50 + ch / 2, { size: 15, color: K.v, align: 'right' });
            slots(ctx, bx, y0 + 50, Array(r.n).fill(''), { cw, ch, gap: pit - cw, color: j => (j < r.k ? K.bad : K.w), fill: j => (j < r.k ? K.bad : K.w) });
            tx(ctx, r.eq, bx + r.n * pit + 4, y0 + 50 + ch / 2, { size: 14.5, color: K.s, align: 'left' });
            const wx = bx + r.k * pit;
            tx(ctx, r.W, wx - 10, y0 + 92 + ch / 2, { size: 15, color: K.w, align: 'right' });
            slots(ctx, wx, y0 + 92, Array(r.m).fill(''), { cw, ch, gap: pit - cw, color: K.w });
            for (let j = 0; j < r.n - r.k; j++) {
              const cx = wx + j * pit + cw / 2;
              vec(ctx, cx, y0 + 50 + ch + 1, cx, y0 + 91, j < r.m ? K.T : K.bad, { u, width: 2.2, head: 7 });
            }
            if (!ok) fade(ctx, u, () => {
              const ox = wx + r.m * pit;
              ctx.save(); ctx.strokeStyle = K.bad; ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]); ctx.strokeRect(ox, y0 + 92, cw, ch); ctx.restore();
              cross(ctx, ox + cw / 2, y0 + 92 + ch / 2, 7, K.bad);
              tx(ctx, 'dim range T = 3 > 2 = dim F^{2}', ox + cw + 8, y0 + 92 + ch / 2, { size: 13.5, color: K.bad, align: 'left' });
            });
          });
        });
      });
      // ---- right: 3B.15, building a finite spanning list of V
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 498, 52, 432, 420, { title: '3B.15: null T and range T finite-dimensional', color: K.v });
        blob(ctx, 600, 245, 82, 138, K.v); tx(ctx, 'V', 600, 92, { size: 16, color: K.v });
        blob(ctx, 830, 245, 82, 138, K.w); tx(ctx, 'W', 830, 92, { size: 16, color: K.w });
        // null T with its basis u_1, .., u_m
        blob(ctx, 600, 318, 60, 42, K.bad, { fillAlpha: 0.18 });
        tx(ctx, 'null T', 614, 294, { size: 13.5, color: K.bad });
        dot(ctx, 594, 318, K.bad, 4.5); dot(ctx, 636, 318, K.bad, 4.5); tx(ctx, '⋯', 615, 318, { size: 14, color: K.bad });
        tx(ctx, 'u_{1}', 594, 338, { size: 14, color: K.bad }); tx(ctx, 'u_{m}', 636, 338, { size: 14, color: K.bad });
        // range T with its basis w_1, .., w_n
        blob(ctx, 830, 205, 60, 50, K.w, { fillAlpha: 0.18 });
        tx(ctx, 'range T', 830, 172, { size: 13.5, color: K.w });
        dot(ctx, 806, 205, K.w, 4.5); dot(ctx, 854, 205, K.w, 4.5); tx(ctx, '⋯', 830, 205, { size: 14, color: K.w });
        tx(ctx, 'w_{1}', 806, 225, { size: 14, color: K.w }); tx(ctx, 'w_{n}', 854, 225, { size: 14, color: K.w });
        // preimages v_k with Tv_k = w_k
        fade(ctx, p.pre, () => {
          dot(ctx, 578, 168, K.v, 4.5); dot(ctx, 622, 168, K.v, 4.5); tx(ctx, '⋯', 600, 168, { size: 14, color: K.v });
          tx(ctx, 'v_{1}', 578, 150, { size: 14, color: K.v }); tx(ctx, 'v_{n}', 622, 150, { size: 14, color: K.v });
          bow(ctx, 582, 166, 801, 202, K.T, { bend: -34, u: p.pre, width: 2 });
          bow(ctx, 626, 166, 849, 200, K.T, { bend: -22, u: p.pre, width: 2 });
          tx(ctx, 'Tv_{k} = w_{k}', 714, 128, { size: 14, color: K.T });
        });
        // the trap
        fade(ctx, p.trap * (1 - p.sp), () => {
          tx(ctx, '3.21 assumes V finite-dimensional: not yet known', 714, 412, { size: 13.5, font: 'sans', color: K.bad });
          tx(ctx, 'so build a finite spanning list of V by hand', 714, 438, { size: 13.5, font: 'sans', color: C.GREY_A });
        });
        // an arbitrary v
        fade(ctx, p.v, () => {
          dot(ctx, 556, 232, K.hi, 5.5); tx(ctx, 'v', 547, 232, { size: 15, color: K.hi, align: 'right' });
          bow(ctx, 561, 233, 826, 245, K.T, { bend: 30, u: p.v, width: 2.2 });
          dot(ctx, 830, 245, K.hi, 5); tx(ctx, 'Tv = Σ b_{k}w_{k}', 830, 268, { size: 14, color: K.hi });
          dot(ctx, 640, 214, K.v, 4.5); tx(ctx, 'Σ b_{k}v_{k}', 648, 200, { size: 14, color: K.v, align: 'left' });
          bow(ctx, 644, 216, 826, 243, K.T, { bend: -10, u: p.v, width: 1.6, dash: [5, 4] });
          seg(ctx, 556, 238, 562, 316, K.bad, { width: 1.8, dash: [5, 4] });
          dot(ctx, 562, 321, K.hi, 5);
          tx(ctx, 'v - Σ b_{k}v_{k}', 568, 272, { size: 13.5, color: K.bad, align: 'left' });
        });
        fade(ctx, p.sp, () => {
          tx(ctx, 'v - Σ b_{k}v_{k} = Σ a_{j}u_{j}, so v = Σ a_{j}u_{j} + Σ b_{k}v_{k}', 714, 412, { size: 14, color: C.GREY_A });
          tx(ctx, 'V = span(u_{1}, .., u_{m}, v_{1}, .., v_{n}): finite-dimensional', 714, 440, { size: 14, color: K.hi });
        });
      });
    }, { eL: 1, eR: 0, r0: 1, r1: 0, r2: 0, a0: 1, a1: 0, a2: 0, pre: 0, trap: 0, v: 0, sp: 0 });
    const n = F.note(s, 'By 3.21, dim range T = 4 − 2 = 2 = dim F^{2} → by 2.39, range T = F^{2} (T is surjective).');
    s.step('3B.12: null T = {(5x<sub>2</sub>, x<sub>2</sub>, 7x<sub>4</sub>, x<sub>4</sub>)} has basis (5,1,0,0), (0,0,7,1) → dim null T = 2', t => {
      F.say(t, n, 'By 3.21, dim range T = 4 − 2 = 2 = dim F^{2} → by 2.39, range T = F^{2} (T is surjective).');
    });
    s.step('3B.13: T : R<sup>8</sup> → R<sup>5</sup> with dim null T = dim U = 3 → dim range T = 8 − 3 = 5 = dim R<sup>5</sup>', t => {
      t.to(L, { r0: 0, r1: 1, a1: 1 }, { dur: 1.1 });
      F.say(t, n, 'By Result 2.39 applied to range T ≤ R^{5}, range T = R^{5} → T is surjective.');
    });
    s.step('3B.14: Candidate U = {(3x<sub>2</sub>, x<sub>2</sub>, x<sub>5</sub>, x<sub>5</sub>, x<sub>5</sub>)} in F<sup>5</sup> has basis (3,1,0,0,0), (0,0,1,1,1), so dim U = 2.', t => {
      t.to(L, { r1: 0, r2: 1, a2: 1 }, { dur: 1.1 });
      F.say(t, n, 'If null T = U for T : F^{5} → F^{2}, 3.21 forces dim range T = 5 − 2 = 3 > 2 = dim F^{2}, which is impossible.');
    });
    s.step('3B.15 Trap check: 3.21 cannot be invoked here, because V is not yet known to be finite-dimensional.', t => {
      t.to(L, { r2: 0, eL: 0, eR: 1, trap: 1, pre: 1 }, { dur: 1.2 });
      F.say(t, n, 'Instead pick basis u_{1}, …, u_{m} of null T and basis w_{1}, …, w_{n} of range T, with w_{k} = Tv_{k} for some v_{k} ∈ V.');
    });
    s.step('3B.15 For any v ∈ V, Tv = sum b<sub>k</sub> w<sub>k</sub> = T(sum b<sub>k</sub> v<sub>k</sub>) ⇒ v − sum b<sub>k</sub> v<sub>k</sub> in null T = span(u<sub>1</sub>, …, u<sub>m</sub>).', t => {
      t.to(L, { v: 1 }, { dur: 1.1 });
      t.to(L, { sp: 1 }, { dur: 0.8, delay: 0.9 });
      F.say(t, n, 'So u_{1}, …, u_{m}, v_{1}, …, v_{n} spans V → V is finite-dimensional by Definition 2.9.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3B.16-3B.18
  (function () {
    if (!document.getElementById('s-3b16-3b18-existence-thresholds')) return;
    const s = new Scene('#s-3b16-3b18-existence-thresholds');
    F.title(s, 'Exercises 3B.16-3B.18: Lemma 3.4 builds the map, 3.21 and 3.22 to 3.24 rule it out');
    const PX = [30, 335, 640], PW = 290, CY = 228, DY = 40;
    const yk = (n, i) => CY + (i - (n - 1) / 2) * DY;
    // one basis column: dots with labels; names[i] gives the label, cols[i] the colour
    function column(ctx, x, names, cols, side) {
      names.forEach((nm, i) => {
        const y = yk(names.length, i);
        dot(ctx, x, y, cols[i], 5);
        tx(ctx, nm, side < 0 ? x - 12 : x + 12, y, { size: 14.5, color: cols[i], align: side < 0 ? 'right' : 'left' });
      });
    }
    const L = F.layer(s, (ctx, p) => {
      // ---- 3B.16: n = 3, m = 5, injective
      fade(ctx, 0.55 + 0.45 * p.e1, () => {
        const x0 = PX[0], vx = x0 + 82, wx = x0 + 208;
        panel(ctx, x0, 52, PW, 420, { title: '3B.16: an injective T exists', color: K.v });
        blob(ctx, vx, CY, 46, 124, K.v); blob(ctx, wx, CY, 46, 124, K.w);
        tx(ctx, 'V, dim 3', vx, 92, { size: 14, color: K.v }); tx(ctx, 'W, dim 5', wx, 92, { size: 14, color: K.w });
        column(ctx, vx, ['v_{1}', 'v_{2}', 'v_{3}'], [K.v, K.v, K.v], -1);
        column(ctx, wx, ['w_{1}', 'w_{2}', 'w_{3}', 'w_{4}', 'w_{5}'], [K.w, K.w, K.w, K.w, K.w], 1);
        for (let k = 0; k < 3; k++) vec(ctx, vx + 7, yk(3, k), wx - 8, yk(5, k), K.T, { u: p.a1, width: 2.2, head: 8 });
        tx(ctx, 'dim V = 3 ≤ 5 = dim W', x0 + PW / 2, 384, { size: 14.5, color: K.s });
        fade(ctx, p.a1, () => tx(ctx, 'Tv_{k} = w_{k}: null T = {0}', x0 + PW / 2, 410, { size: 14, color: K.T }));
        tx(ctx, 'dim V > dim W: no injective T (3.22)', x0 + PW / 2, 440, { size: 13.5, font: 'sans', color: K.bad });
      });
      // ---- 3B.17: n = 5, m = 3, surjective
      fade(ctx, 0.55 + 0.45 * p.e2, () => {
        const x0 = PX[1], vx = x0 + 82, wx = x0 + 208, zy = 330;
        panel(ctx, x0, 52, PW, 420, { title: '3B.17: a surjective T exists', color: K.w });
        blob(ctx, vx, CY, 46, 124, K.v); blob(ctx, wx, CY, 46, 124, K.w);
        tx(ctx, 'V, dim 5', vx, 92, { size: 14, color: K.v }); tx(ctx, 'W, dim 3', wx, 92, { size: 14, color: K.w });
        column(ctx, vx, ['v_{1}', 'v_{2}', 'v_{3}', 'v_{4}', 'v_{5}'], [K.v, K.v, K.v, K.v, K.v], -1);
        column(ctx, wx, ['w_{1}', 'w_{2}', 'w_{3}'], [K.w, K.w, K.w], 1);
        dot(ctx, wx, zy, C.GREY_B, 5); tx(ctx, '0', wx + 12, zy, { size: 15, color: C.GREY_B, align: 'left' });
        for (let k = 0; k < 3; k++) vec(ctx, vx + 7, yk(5, k), wx - 8, yk(3, k), K.T, { u: p.a2, width: 2.2, head: 8 });
        for (let k = 3; k < 5; k++) vec(ctx, vx + 7, yk(5, k), wx - 8, zy, K.T, { u: p.a2, width: 1.8, head: 7, dash: [5, 4] });
        tx(ctx, 'dim V = 5 ≥ 3 = dim W', x0 + PW / 2, 384, { size: 14.5, color: K.s });
        fade(ctx, p.a2, () => tx(ctx, 'every w_{k} is hit: range T = W', x0 + PW / 2, 410, { size: 14, color: K.T }));
        tx(ctx, 'dim V < dim W: no surjective T (3.24)', x0 + PW / 2, 440, { size: 13.5, font: 'sans', color: K.bad });
      });
      // ---- 3B.18: n = 5, m = 3, r = dim U = 2
      fade(ctx, 0.55 + 0.45 * p.e3, () => {
        const x0 = PX[2], vx = x0 + 82, wx = x0 + 208, zy = 330;
        panel(ctx, x0, 52, PW, 420, { title: '3B.18: a T with null T = U exists', color: K.U });
        blob(ctx, vx, CY, 46, 124, K.v); blob(ctx, wx, CY, 46, 124, K.w);
        tx(ctx, 'V, dim 5', vx, 92, { size: 14, color: K.v }); tx(ctx, 'W, dim 3', wx, 92, { size: 14, color: K.w });
        blob(ctx, vx, (yk(5, 0) + yk(5, 1)) / 2, 36, 38, K.U, { fillAlpha: 0.2 });
        tx(ctx, 'U', vx - 44, (yk(5, 0) + yk(5, 1)) / 2, { size: 15, color: K.U, align: 'right' });
        column(ctx, vx, ['u_{1}', 'u_{2}', 'v_{1}', 'v_{2}', 'v_{3}'], [K.U, K.U, K.v, K.v, K.v], -1);
        column(ctx, wx, ['w_{1}', 'w_{2}', 'w_{3}'], [K.w, K.w, K.w], 1);
        fade(ctx, p.ext, () => {
          for (let k = 2; k < 5; k++) dot(ctx, vx, yk(5, k), K.hi, 9, { hollow: true });
        });
        dot(ctx, wx, zy, C.GREY_B, 5); tx(ctx, '0', wx + 12, zy, { size: 15, color: C.GREY_B, align: 'left' });
        for (let k = 0; k < 2; k++) vec(ctx, vx + 7, yk(5, k), wx - 8, zy, K.bad, { u: p.a3, width: 1.8, head: 7, dash: [5, 4] });
        for (let k = 2; k < 5; k++) vec(ctx, vx + 7, yk(5, k), wx - 8, yk(3, k - 2), K.T, { u: p.a3, width: 2.2, head: 8 });
        fade(ctx, 1 - p.ineq, () => tx(ctx, 'dim U = 2, dim V = 5, dim W = 3', x0 + PW / 2, 384, { size: 14, color: K.s }));
        fade(ctx, p.ineq, () => {
          tx(ctx, '(⇒) 5 - 2 = dim range T ≤ 3', x0 + PW / 2, 384, { size: 14, color: K.s });
          tx(ctx, 'dim U = 2 ≥ 5 - 3 = dim V - dim W', x0 + PW / 2, 410, { size: 14, color: K.U });
        });
        fade(ctx, p.ext * (1 - p.a3), () => tx(ctx, 'extend u_{1}, u_{2} by v_{1}, v_{2}, v_{3} (2.32)', x0 + PW / 2, 440, { size: 13.5, color: K.hi }));
        fade(ctx, p.a3, () => tx(ctx, 'Tu_{j} = 0, Tv_{k} = w_{k}: null T = U', x0 + PW / 2, 440, { size: 14, color: K.T }));
      });
    }, { e1: 1, e2: 0, e3: 0, a1: 1, a2: 0, a3: 0, ineq: 0, ext: 0 });
    const n = F.note(s, '(⇐): Let n = dim V ≤ m = dim W; bases v_{1}, …, v_{n}, w_{1}, …, w_{m}; 3.4 map Tv_{k} = w_{k} (k = 1, …, n) is injective.');
    s.step('3B.16 (⇒): Contrapositive of Theorem 3.22 (if dim V &gt; dim W, no linear map V → W is injective) → dim V ≤ dim W.', t => {
      F.say(t, n, '(⇐): Let n = dim V ≤ m = dim W; bases v_{1}, …, v_{n}, w_{1}, …, w_{m}; 3.4 map Tv_{k} = w_{k} (k = 1, …, n) is injective.');
    });
    s.step('3B.17 (⇒): Contrapositive of Theorem 3.24 (if dim V &lt; dim W, no linear map V → W is surjective) → dim V ≥ dim W.', t => {
      t.to(L, { e1: 0, e2: 1, a2: 1 }, { dur: 1.1 });
      F.say(t, n, '(⇐): Let n = dim V ≥ m = dim W; 3.4 map Tv_{k} = w_{k} (k = 1, …, m), Tv_{k} = 0 (k > m) is surjective.');
    });
    s.step('3B.18 (⇒): If null T = U, then 3.21 & 2.37 give dim V − dim U = dim range T ≤ dim W', t => {
      t.to(L, { e2: 0, e3: 1, ineq: 1 }, { dur: 1.1 });
      F.say(t, n, 'Rearranging gives dim U ≥ dim V − dim W.');
    });
    s.step('3B.18 (⇐): Suppose r = dim U ≥ n − m, so n − r ≤ m = dim W', t => {
      t.to(L, { ext: 1 }, { dur: 1 });
      F.say(t, n, 'Extend basis u_{1}, …, u_{r} of U to u_{1}, …, u_{r}, v_{1}, …, v_{n−r} of V (2.32), and pick a basis w_{1}, …, w_{m} of W.');
    });
    s.step('3B.18 By 3.4 set Tu<sub>j</sub> = 0 (j = 1, …, r) and Tv<sub>k</sub> = w<sub>k</sub> (k = 1, …, n − r, where n − r ≤ m)', t => {
      t.to(L, { a3: 1 }, { dur: 1.2 });
      F.say(t, n, 'Then T(sum a_{j} u_{j} + sum b_{k} v_{k}) = sum b_{k} w_{k} = 0 ⇔ all b_{k} = 0 ⇔ the input lies in U → null T = U.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3B.19-3B.20
  (function () {
    if (!document.getElementById('s-3b19-3b20-left-right-inverses')) return;
    const s = new Scene('#s-3b19-3b20-left-right-inverses');
    F.title(s, 'Exercises 3B.19-3B.20: one-sided inverses when W is finite-dimensional');
    // 3B.19: V = R, W = R^2, T(x) = (2x, x), S(a, b) = a/2
    const A = plane({ x: 60, y: 84, w: 380, h: 262, xr: [-1, 4.2], yr: [-1, 3.2], xlab: 'x_{1}', ylab: 'x_{2}' });
    // 3B.20: V = R^2 (stands in for any V), W = R, T(x, y) = x + y, S(t) = (t, 0)
    const B = plane({ x: 520, y: 84, w: 380, h: 262, xr: [-1.5, 3.2], yr: [-1.5, 2.5], xlab: 'x', ylab: 'y' });
    const LY = 392;
    function numline(ctx, P, a, b, color, name) {
      seg(ctx, P.X(a), LY, P.X(b), LY, color, { width: 2 });
      for (let t = Math.ceil(a); t <= b; t++) {
        seg(ctx, P.X(t), LY - 5, P.X(t), LY + 5, color, { width: 1.4 });
        tx(ctx, String(t), P.X(t), LY + 17, { size: 13, font: 'sans', color: C.GREY_C });
      }
      tx(ctx, name, P.X(a) - 8, LY, { size: 15, color, align: 'right' });
    }
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3B.19
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 450, 420, { title: '3B.19: T injective ⇔ some S has ST = I_{V}', color: K.v });
        A.draw(ctx);
        tx(ctx, 'W = R^{2}', A.X(4.1), A.Y(-0.6), { size: 15, color: K.w, align: 'right' });
        tx(ctx, 'T(x) = (2x, x)', A.X(0.9), A.Y(3.0), { size: 14, color: K.T, align: 'left' });
        numline(ctx, A, -1, 4.2, K.v, 'V = R');
        // range T: the line through (2, 1)
        seg(ctx, A.X(-1), A.Y(-0.5), A.X(4.2), A.Y(2.1), K.w, { width: 1.6 + 2 * p.push });
        tx(ctx, 'range T', A.X(4.1), A.Y(1.75) + 18, { size: 14, color: K.w, align: 'right' });
        // (<=): v in null T, then v = S(Tv) = S(0) = 0
        fade(ctx, p.z, () => {
          const o = [A.X(0), A.Y(0)];
          dot(ctx, A.X(0), LY, K.hi, 5.5); dot(ctx, ...o, K.hi, 5.5);
          bow(ctx, A.X(0) + 4, LY - 6, o[0] + 4, o[1] + 8, K.T, { bend: -30, u: p.z, width: 2 });
          bow(ctx, o[0] - 4, o[1] + 8, A.X(0) - 4, LY - 6, K.T, { bend: -30, u: p.z, width: 2, dash: [5, 4] });
          tx(ctx, 'T', A.X(0) + 40, (LY + o[1]) / 2, { size: 15, color: K.T });
          tx(ctx, 'S', A.X(0) - 40, (LY + o[1]) / 2, { size: 15, color: K.T });
          tx(ctx, 'Tv = 0 ⇒ v = S(Tv) = S(0) = 0, so null T = {0}', 255, 444, { size: 14, color: K.hi });
        });
        // V is finite-dimensional: independent lists push forward
        fade(ctx, p.push * (1 - p.ext), () => {
          dot(ctx, A.X(1), LY, K.v, 5); tx(ctx, 'v_{1}', A.X(1) + 4, LY - 16, { size: 14, color: K.v, align: 'left' });
          bow(ctx, A.X(1), LY - 6, A.X(2) - 3, A.Y(1) + 5, K.T, { bend: 30, u: p.push, width: 2 });
          dot(ctx, A.X(2), A.Y(1), K.w, 5);
          tx(ctx, 'Tv_{1} = (2, 1)', A.X(2) + 8, A.Y(1) + 16, { size: 14, color: K.w, align: 'left' });
          tx(ctx, 'indep in V ↦ indep in W, so every indep list has length ≤ 2', 255, 444, { size: 13.5, font: 'sans', color: K.s });
        });
        // construction: extend Tv_1 by y_1 = (0, 1), S(Tv_1) = v_1, S(y_1) = 0
        fade(ctx, p.ext, () => {
          const o = [A.X(0), A.Y(0)];
          vec(ctx, ...o, A.X(2), A.Y(1), K.w, { width: 3 });
          tx(ctx, 'Tv_{1} = (2, 1)', A.X(2) - 6, A.Y(1) - 16, { size: 14, color: K.w, align: 'right' });
          vec(ctx, ...o, A.X(0), A.Y(1), K.w, { width: 2.4, dash: [6, 4], u: p.ext });
          tx(ctx, 'y_{1} = (0, 1)', A.X(0) - 8, A.Y(1), { size: 14, color: K.w, align: 'right' });
          // a sample w = (3, 2.5) = 1.5 Tv_1 + 1 y_1, so S(w) = 1.5
          dot(ctx, A.X(3), A.Y(2.5), K.hi, 5); tx(ctx, 'w = (3, 2.5)', A.X(3) + 8, A.Y(2.5) - 10, { size: 14, color: K.hi, align: 'left' });
          seg(ctx, A.X(3), A.Y(2.5), A.X(3), A.Y(1.5), K.hi, { width: 1.6, dash: [4, 4] });
          dot(ctx, A.X(3), A.Y(1.5), K.w, 4);
          dot(ctx, A.X(1), LY, K.v, 5); tx(ctx, 'v_{1}', A.X(1), LY - 16, { size: 14, color: K.v });
          bow(ctx, A.X(3) + 3, A.Y(1.5) + 5, A.X(1.5) + 2, LY - 6, K.T, { bend: -26, u: p.ext, width: 2, dash: [5, 4] });
          dot(ctx, A.X(1.5), LY, K.hi, 5);
          tx(ctx, 'S(w) = 1.5', A.X(3.2), (A.Y(1.5) + LY) / 2 + 10, { size: 14, color: K.T, align: 'left' });
          tx(ctx, 'S(Tv_{1}) = v_{1}, S(y_{1}) = 0: S(a, b) = a/2, ST = I_{V}', 255, 444, { size: 14, color: K.T });
        });
      });
      // ---- right: 3B.20
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 490, 52, 440, 420, { title: '3B.20: T surjective ⇔ some S has TS = I_{W}', color: K.w });
        B.draw(ctx);
        tx(ctx, 'V', B.X(-1.4), B.Y(-0.85), { size: 16, color: K.v, align: 'left' }); tx(ctx, '(R^{2} here)', B.X(-1.4), B.Y(-1.25), { size: 13.5, color: K.v, align: 'left' });
        tx(ctx, 'T(x, y) = x + y', B.X(3.1), B.Y(2.3), { size: 14, color: K.T, align: 'right' });
        numline(ctx, B, -1.5, 3.2, K.w, 'W = R');
        // (<=): w = T(Sw)
        fade(ctx, p.sur * (1 - p.lift), () => {
          dot(ctx, B.X(2), LY, K.hi, 5.5); tx(ctx, 'w = 2', B.X(2) + 30, LY - 14, { size: 14, color: K.hi, align: 'left' });
          dot(ctx, B.X(2), B.Y(0), K.hi, 5); tx(ctx, 'Sw = (2, 0)', B.X(2) + 6, B.Y(0) - 14, { size: 14, color: K.hi, align: 'left' });
          bow(ctx, B.X(2) - 4, LY - 6, B.X(2) - 4, B.Y(0) + 8, K.T, { bend: -26, u: p.sur, width: 2, dash: [5, 4] });
          bow(ctx, B.X(2) + 4, B.Y(0) + 8, B.X(2) + 4, LY - 6, K.T, { bend: -26, u: p.sur, width: 2 });
          tx(ctx, 'S', B.X(2) - 36, (LY + B.Y(0)) / 2, { size: 15, color: K.T });
          tx(ctx, 'T', B.X(2) + 36, (LY + B.Y(0)) / 2, { size: 15, color: K.T });
        });
        fade(ctx, p.sur * (1 - p.lift), () => {
          tx(ctx, 'w = T(Sw) ∈ range T for every w: T is surjective', 710, 444, { size: 13.5, color: K.hi });
        });
        // (=>): a basis w_1 = 1 of W, a preimage v_1 = (1, 0), S w_1 = v_1
        fade(ctx, p.lift, () => {
          seg(ctx, B.X(-1.5), B.Y(2.5), B.X(2.5), B.Y(-1.5), K.v, { width: 1.6, dash: [6, 5] });
          tx(ctx, 'Tv = 1 on this line', B.X(0.15), B.Y(1.3), { size: 13.5, color: K.v, align: 'left', font: 'sans' });
          for (const q of [[-0.5, 1.5], [0.5, 0.5], [2, -1]]) dot(ctx, B.X(q[0]), B.Y(q[1]), C.GREY_B, 3.5);
          vec(ctx, B.X(0), B.Y(0), B.X(1), B.Y(0), K.v, { width: 3, u: p.lift });
          tx(ctx, 'v_{1} = (1, 0)', B.X(0.45), B.Y(0) + 16, { size: 14, color: K.v });
          dot(ctx, B.X(1), LY, K.w, 5.5); tx(ctx, 'w_{1} = 1', B.X(1) - 8, LY - 16, { size: 14, color: K.w, align: 'right' });
          bow(ctx, B.X(1) + 3, LY - 6, B.X(1) + 3, B.Y(0) + 8, K.T, { bend: 22, u: p.lift, width: 2, dash: [5, 4] });
          tx(ctx, 'S', B.X(1) + 34, (LY + B.Y(0)) / 2, { size: 15, color: K.T });
          tx(ctx, 'Sw_{1} = v_{1}, Tv_{1} = 1 = w_{1}: TS = I_{W}', 710, 444, { size: 14, color: K.T });
        });
      });
    }, { eA: 1, eB: 0, z: 1, push: 0, ext: 0, sur: 0, lift: 0 });
    const n = F.note(s, 'Notice V was not assumed finite-dimensional in 3B.19: how do we get a basis of V?');
    s.step('3B.19 (⇐): If ST = I<sub>V</sub> and Tv = 0, then v = I<sub>V</sub>(v) = S(Tv) = S(0) = 0 → null T = {0}, so T is injective.', t => {
      F.say(t, n, 'Notice V was not assumed finite-dimensional in 3B.19: how do we get a basis of V?');
    });
    s.step('3B.19 (⇒) Key step: if T : V → W is injective and W is finite-dimensional (dim W = m), then V is finite-dimensional.', t => {
      t.to(L, { z: 0, push: 1 }, { dur: 1.1 });
      F.say(t, n, 'Any indep list v_{1}, …, v_{k} ∈ V pushes to indep Tv_{1}, …, Tv_{k} in W (3B.9), so k ≤ m and V is finite-dimensional.');
    });
    s.step('3B.19 (⇒) Construction: pick basis v<sub>1</sub>, …, v<sub>n</sub> of V; Tv<sub>1</sub>, …, Tv<sub>n</sub> is indep in W (3B.9) → extend it to a basis Tv<sub>1</sub>, …, Tv<sub>n</sub>, y<sub>1</sub>, …, y<sub>p</sub> of W (2.32).', t => {
      t.to(L, { ext: 1 }, { dur: 1.2 });
      F.say(t, n, 'By 3.4 define S ∈ L(W, V) with S(Tv_{k}) = v_{k} and S(y_{j}) = 0 → (ST)(v_{k}) = v_{k} for all k, so ST = I_{V}.');
    });
    s.step('3B.20 (⇐): If TS = I<sub>W</sub>, then every w ∈ W equals I<sub>W</sub>(w) = T(Sw) in range T → T is surjective.', t => {
      t.to(L, { eA: 0, eB: 1, sur: 1 }, { dur: 1.2 });
      F.say(t, n, '3B.20 (⇒): Assume T is surjective and W is finite-dimensional (note V can be infinite-dimensional).');
    });
    s.step('3B.20 (⇒) Construction: pick basis w<sub>1</sub>, …, w<sub>m</sub> of W; surjectivity gives some v<sub>k</sub> ∈ V with Tv<sub>k</sub> = w<sub>k</sub>.', t => {
      t.to(L, { lift: 1 }, { dur: 1.2 });
      F.say(t, n, 'By 3.4 define S ∈ L(W, V) by Sw_{k} = v_{k} → (TS)(w_{k}) = T(v_{k}) = w_{k} for all k, so TS = I_{W}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3B.21
  (function () {
    if (!document.getElementById('s-3b21-preimage-dimension-formula')) return;
    const s = new Scene('#s-3b21-preimage-dimension-formula');
    F.title(s, 'Exercise 3B.21: X = {v ∈ V : Tv ∈ U} has dim X = dim null T + dim(U ∩ range T)');
    // V = R^3, W = R^3, T(x, y, z) = (x, y, 0), U = span((0, 1, 0), (1, 0, 1)) = {(t, s, t)}.
    // null T = z-axis, range T = xy-plane, U ∩ range T = y-axis, X = {x = 0} = yz-plane.
    const ex = [-26, 18], ey = [56, 0], ez = [0, -52];
    const pv = oblique([250, 226], ex, ey, ez), pw = oblique([710, 226], ex, ey, ez);
    const R = 1.8;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: V
      panel(ctx, 30, 52, 440, 364, { title: 'V = R^{3},  T(x, y, z) = (x, y, 0)', color: K.v });
      fade(ctx, 1 - 0.55 * p.foc, () => {
        seg(ctx, ...pv(-2.4, 0, 0), ...pv(2.4, 0, 0), C.GREY_C, { width: 1.2 }); tx(ctx, 'x', pv(2.4, 0, 0)[0] - 6, pv(2.4, 0, 0)[1] + 6, { size: 14, color: C.GREY_B, align: 'right' });
        seg(ctx, ...pv(0, -2.6, 0), ...pv(0, 2.6, 0), C.GREY_C, { width: 1.2 }); tx(ctx, 'y', pv(0, 2.6, 0)[0] + 6, pv(0, 2.6, 0)[1], { size: 14, color: C.GREY_B, align: 'left' });
      });
      // X = yz-plane
      poly(ctx, [pv(0, -R, -R), pv(0, R, -R), pv(0, R, R), pv(0, -R, R)], K.U, { fillAlpha: 0.12 + 0.16 * p.foc, width: 1.5 + p.foc });
      tx(ctx, 'X = {x = 0}', pv(0, R, -R)[0], pv(0, R, -R)[1] + 16, { size: 14.5, color: K.U, align: 'right' });
      // null T = z-axis
      seg(ctx, ...pv(0, 0, -2.3), ...pv(0, 0, 2.3), K.bad, { width: 2 + 2.5 * p.nul });
      tx(ctx, 'null T', pv(0, 0, 2.3)[0] + 8, pv(0, 0, 2.3)[1] + 4, { size: 14, color: K.bad, align: 'left' });
      dot(ctx, ...pv(0, 0, 0), K.hi, 5);
      // closure: v_1 = (0, 1.5, 1.1), v_2 = (0, -1, -1.3), v_1 + v_2 = (0, 0.5, -0.2)
      fade(ctx, p.cl * (1 - 0.6 * p.foc), () => {
        vec(ctx, ...pv(0, 0, 0), ...pv(0, 1.5, 1.1), K.v, { width: 2.4, head: 8 });
        tx(ctx, 'v_{1}', pv(0, 1.5, 1.1)[0] + 8, pv(0, 1.5, 1.1)[1] - 4, { size: 14, color: K.v, align: 'left' });
        vec(ctx, ...pv(0, 0, 0), ...pv(0, -1, -1.3), K.v, { width: 2.4, head: 8 });
        tx(ctx, 'v_{2}', pv(0, -1, -1.3)[0] - 8, pv(0, -1, -1.3)[1], { size: 14, color: K.v, align: 'right' });
        vec(ctx, ...pv(0, 0, 0), ...pv(0, 0.5, -0.2), K.v, { width: 2, head: 7, dash: [4, 3] });
        tx(ctx, 'v_{1} + v_{2}', pv(0, 0.5, -0.2)[0] + 4, pv(0, 0.5, -0.2)[1] + 16, { size: 14, color: K.v, align: 'left' });
      });
      // ---- right: W
      fade(ctx, 0.75 + 0.25 * p.eW, () => {
        panel(ctx, 490, 52, 440, 364, { title: 'W = R^{3},  U = span((0, 1, 0), (1, 0, 1))', color: K.w });
        seg(ctx, ...pw(0, 0, -2.3), ...pw(0, 0, 2.3), C.GREY_C, { width: 1.2 }); tx(ctx, 'z', pw(0, 0, 2.3)[0] + 8, pw(0, 0, 2.3)[1] + 4, { size: 14, color: C.GREY_B, align: 'left' });
        seg(ctx, ...pw(-2.4, 0, 0), ...pw(2.4, 0, 0), C.GREY_C, { width: 1.2 }); tx(ctx, 'x', pw(2.4, 0, 0)[0] - 6, pw(2.4, 0, 0)[1] + 6, { size: 14, color: C.GREY_B, align: 'right' });
        // range T = xy-plane, U = {(t, s, t)}
        poly(ctx, [pw(-R, -R, 0), pw(R, -R, 0), pw(R, R, 0), pw(-R, R, 0)], K.w, { fillAlpha: 0.12 });
        tx(ctx, 'range T', pw(-R, R, 0)[0] + 6, pw(-R, R, 0)[1] - 6, { size: 14, color: K.w, align: 'left' });
        poly(ctx, [pw(R, -R, R), pw(R, R, R), pw(-R, R, -R), pw(-R, -R, -R)], K.U, { fillAlpha: 0.12 });
        tx(ctx, 'U', pw(R, R, R)[0] + 8, pw(R, R, R)[1] - 4, { size: 15, color: K.U, align: 'left' });
        // U ∩ range T = y-axis
        seg(ctx, ...pw(0, -2.4, 0), ...pw(0, 2.4, 0), p.rng > 0.5 ? K.hi : C.GREY_C, { width: 1.2 + 3.2 * p.rng });
        tx(ctx, 'y', pw(0, 2.4, 0)[0] + 6, pw(0, 2.4, 0)[1], { size: 14, color: C.GREY_B, align: 'left' });
        fade(ctx, p.rng, () => tx(ctx, 'U ∩ range T', pw(0, 2.4, 0)[0] - 6, pw(0, 2.4, 0)[1] + 18, { size: 14, color: K.hi, align: 'right' }));
        dot(ctx, ...pw(0, 0, 0), K.hi, 5);
        fade(ctx, p.cl * (1 - 0.6 * p.foc), () => {
          vec(ctx, ...pw(0, 0, 0), ...pw(0, 1.5, 0), K.w, { width: 2.6, head: 8 });
          vec(ctx, ...pw(0, 0, 0), ...pw(0, -1, 0), K.w, { width: 2.6, head: 8 });
          dot(ctx, ...pw(0, 0.5, 0), K.w, 4.5);
          tx(ctx, 'Tv_{1}', pw(0, 1.5, 0)[0], pw(0, 1.5, 0)[1] - 14, { size: 14, color: K.w });
          tx(ctx, 'Tv_{2}', pw(0, -1, 0)[0], pw(0, -1, 0)[1] - 14, { size: 14, color: K.w });
          tx(ctx, 'Tv_{1}, Tv_{2}, T(v_{1} + v_{2}) = (0, 0.5, 0) all lie in U', 710, 344, { size: 13.5, color: K.w });
        });
      });
      // T_0: X to W
      fade(ctx, p.foc, () => {
        bow(ctx, pv(0, R, R)[0] + 6, pv(0, R, R)[1] + 30, pw(0, -2.4, 0)[0] - 4, pw(0, -2.4, 0)[1] - 6, K.T, { bend: -40, u: p.foc, width: 2.4 });
        tx(ctx, 'T_{0} = T on X', 506, 104, { size: 14.5, color: K.T, align: 'left' });
      });
      // the words under each panel
      const vText = [
        [p.cl * (1 - p.foc), 'T(0) = 0 ∈ U ⇒ 0 ∈ X; X is closed under + and scaling', K.hi],
        [p.foc * (1 - p.nul), 'X ⊆ V finite-dimensional ⇒ X finite-dimensional (2.25)', K.U],
        [p.nul * (1 - p.fin), 'null T = z-axis ⊆ X, so null T_{0} = null T, dim 1', K.bad],
        [p.fin, 'dim X = 2', K.U]
      ];
      vText.forEach(([a, str, col]) => fade(ctx, a, () => tx(ctx, str, 250, 392, { size: 13.5, color: col })));
      const wText = [
        [1 - p.rng, 'X = {(0, y, z)}: exactly the v with (x, y, 0) ∈ U', C.GREY_A],
        [p.rng * (1 - p.fin), 'range T_{0} = U ∩ range T = y-axis, dim 1', K.hi],
        [p.fin, 'dim range T_{0} = 1', K.hi]
      ];
      wText.forEach(([a, str, col]) => fade(ctx, a, () => tx(ctx, str, 710, 392, { size: 13.5, color: col })));
      fade(ctx, p.fin, () => row(ctx, [
        ['dim X', K.U], [' = ', C.GREY_A], ['dim null T_{0}', K.bad], [' + ', C.GREY_A], ['dim range T_{0}', K.hi],
        ['  =  ', C.GREY_A], ['dim null T', K.bad], [' + ', C.GREY_A], ['dim(U ∩ range T)', K.hi], ['  :  ', C.GREY_A],
        ['2', K.U], [' = ', C.GREY_A], ['1', K.bad], [' + ', C.GREY_A], ['1', K.hi]
      ], 480, 448, { size: 16 }));
      fade(ctx, 1 - p.fin, () => tx(ctx, 'V finite-dimensional, T ∈ L(V, W), U a subspace of W', 480, 448, { size: 14, font: 'sans', color: C.GREY_B }));
    }, { eW: 0, cl: 1, foc: 0, nul: 0, rng: 0, fin: 0 });
    const n = F.note(s, 'If v_{1}, v_{2} ∈ X and a ∈ F, then T(v_{1}+v_{2}) = Tv_{1}+Tv_{2} in U and T(a v_{1}) = a Tv_{1} in U.');
    s.step('3B.21 Part 1 (X is a subspace of V): T(0) = 0 in U ⇒ 0 ∈ X', t => {
      F.say(t, n, 'If v_{1}, v_{2} ∈ X and a ∈ F, then T(v_{1}+v_{2}) = Tv_{1}+Tv_{2} in U and T(a v_{1}) = a Tv_{1} in U.');
    });
    s.step('3B.21 Part 2 Elegant trick: restrict T to domain X, defining T<sub>0</sub> ∈ L(X, W) by T<sub>0</sub>(x) = Tx', t => {
      t.to(L, { foc: 1, eW: 1 }, { dur: 1.1 });
      F.say(t, n, 'Because V is finite-dimensional and X ≤ V, X is finite-dimensional (2.25).');
    });
    s.step('3B.21 Identify null T<sub>0</sub>: if v ∈ null T, Tv = 0 in U so v ∈ X; hence null T<sub>0</sub> = {x ∈ X : Tx = 0} = null T.', t => {
      t.to(L, { nul: 1 }, { dur: 1 });
      F.say(t, n, 'Therefore dim null T_{0} = dim null T.');
    });
    s.step('3B.21 Identify range T<sub>0</sub>: if w = T<sub>0</sub>(x) (x ∈ X), then w = Tx lies in range T and in U, so range T<sub>0</sub> ≤ U ∩ range T.', t => {
      t.to(L, { rng: 1 }, { dur: 1 });
      F.say(t, n, 'Conversely if w ∈ U ∩ range T, then w = Tv (v ∈ V) with Tv = w in U ⇒ v ∈ X and w = T_{0}(v).');
    });
    s.step('3B.21 Invoke Theorem 3.21 on T<sub>0</sub> : X → W', t => {
      t.to(L, { fin: 1 }, { dur: 1 });
      F.say(t, n, 'dim X = dim null T_{0} + dim range T_{0} = dim null T + dim(U ∩ range T).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3B.22
  (function () {
    if (!document.getElementById('s-3b22-composition-nullity-bound')) return;
    const s = new Scene('#s-3b22-composition-nullity-bound');
    F.title(s, 'Exercise 3B.22: dim null ST ≤ dim null S + dim null T, read off from 3B.21');
    // clip to the intersection of two ellipses
    function both(ctx, e1, e2, fn) {
      ctx.save();
      ctx.beginPath(); ctx.ellipse(e1[0], e1[1], e1[2], e1[3], 0, 0, 2 * Math.PI); ctx.clip();
      ctx.beginPath(); ctx.ellipse(e2[0], e2[1], e2[2], e2[3], 0, 0, 2 * Math.PI); ctx.clip();
      fn(); ctx.restore();
    }
    const eR = [452, 188, 92, 72], eN = [522, 262, 80, 56];
    const L = F.layer(s, (ctx, p) => {
      // the three spaces and the two maps
      blob(ctx, 170, 220, 122, 128, K.v); tx(ctx, 'U (finite-dim)', 170, 78, { size: 15, color: K.v });
      blob(ctx, 482, 220, 140, 128, K.v, { dash: [] }); tx(ctx, 'V (finite-dim)', 482, 78, { size: 15, color: K.v });
      blob(ctx, 806, 220, 104, 128, K.w); tx(ctx, 'W', 806, 78, { size: 15, color: K.w });
      vec(ctx, 296, 220, 338, 220, K.T, { width: 2.6 }); tx(ctx, 'T', 317, 204, { size: 16, color: K.T });
      vec(ctx, 626, 220, 698, 220, K.T, { width: 2.6 }); tx(ctx, 'S', 662, 204, { size: 16, color: K.T });
      // in V: range T and null S
      blob(ctx, eR[0], eR[1], eR[2], eR[3], K.w, { fillAlpha: 0.12 });
      tx(ctx, 'range T', 430, 140, { size: 14, color: K.w });
      blob(ctx, eN[0], eN[1], eN[2], eN[3], K.bad, { fillAlpha: 0.12 });
      tx(ctx, 'null S', 556, 296, { size: 14, color: K.bad });
      fade(ctx, p.cap, () => both(ctx, eR, eN, () => { ctx.globalAlpha *= 0.4 + 0.25 * p.bnd; ctx.fillStyle = K.hi; ctx.fillRect(330, 100, 300, 260); }));
      fade(ctx, p.cap, () => { tx(ctx, 'null S', 402, 278, { size: 13, color: K.hi }); tx(ctx, '∩ range T', 402, 296, { size: 13, color: K.hi }); });
      fade(ctx, p.bnd, () => blob(ctx, eN[0], eN[1], eN[2] + 4, eN[3] + 4, K.hi, { fillAlpha: 0, width: 2.6, dash: [6, 4] }));
      // in U: null(ST) and null T inside it
      blob(ctx, 170, 236, 82, 76, K.bad, { fillAlpha: 0.14 + 0.12 * p.pre });
      tx(ctx, 'null(ST)', 170, 184, { size: 14.5, color: K.bad });
      fade(ctx, 0.35 + 0.65 * p.cap, () => {
        blob(ctx, 150, 262, 40, 30, C.RED_E, { fillAlpha: 0.3 });
        tx(ctx, 'null T', 150, 262, { size: 13.5, color: C.WHITE });
      });
      // in W: 0
      dot(ctx, 806, 262, C.GREY_A, 5.5); tx(ctx, '0', 818, 262, { size: 15, color: C.GREY_A, align: 'left' });
      // u in null(ST): Tu lands in null S, and S sends it to 0
      fade(ctx, p.obs, () => {
        dot(ctx, 206, 222, K.hi, 5); tx(ctx, 'u', 214, 214, { size: 14, color: K.hi, align: 'left' });
        bow(ctx, 210, 224, 494, 236, K.T, { bend: 34, u: p.obs, width: 2 });
        dot(ctx, 498, 236, K.hi, 5); tx(ctx, 'Tu', 506, 228, { size: 14, color: K.hi, align: 'left' });
        bow(ctx, 502, 238, 800, 262, K.T, { bend: 30, u: p.obs, width: 2 });
        tx(ctx, 'S(Tu) = 0', 690, 300, { size: 14, color: K.T });
      });
      fade(ctx, p.pre * (1 - p.cap), () => {
        for (const [a, b, c, d] of [[140, 210, 470, 222], [200, 290, 520, 270]]) {
          bow(ctx, a, b, c, d, K.T, { bend: 26, u: p.pre, width: 1.6, dash: [5, 4] });
          dot(ctx, a, b, K.bad, 3.5);
        }
      });
      // the ledger under the picture
      fade(ctx, 1 - p.pre, () => row(ctx, [['u ∈ null(ST)', K.bad], ['  ⇔  ', C.GREY_A], ['S(Tu) = 0', K.T], ['  ⇔  ', C.GREY_A], ['Tu ∈ null S', K.bad]], 480, 392, { size: 16 }));
      fade(ctx, p.pre * (1 - p.cap), () => row(ctx, [['null(ST)', K.bad], [' = {u ∈ U : Tu ∈ ', C.GREY_A], ['null S', K.bad], ['}: 3B.21 with this subspace of V', C.GREY_A]], 480, 392, { size: 16 }));
      fade(ctx, p.cap, () => row(ctx, [['dim null(ST)', K.bad], [' = ', C.GREY_A], ['dim null T', C.RED_E], [' + ', C.GREY_A], ['dim(null S ∩ range T)', K.hi]], 480, 392, { size: 16 }));
      fade(ctx, p.cap, () => tx(ctx, 'e.g. T(x, y, z) = (x, y, 0), S(a, b, c) = (b, c):  2 = 1 + 1, and null S = x-axis ⊆ range T', 480, 420, { size: 13.5, color: C.GREY_B }));
      fade(ctx, p.bnd * (1 - p.fin), () => row(ctx, [['null S ∩ range T ⊆ null S', K.hi], ['  ⇒  ', C.GREY_A], ['dim(null S ∩ range T) ≤ dim null S', K.s], ['   (2.37)', C.GREY_B]], 480, 450, { size: 15.5 }));
      fade(ctx, p.fin, () => row(ctx, [['dim null(ST)', K.bad], [' ≤ ', C.GREY_A], ['dim null T', C.RED_E], [' + ', C.GREY_A], ['dim null S', K.bad], ['     (2 ≤ 1 + 1 in the example)', C.GREY_B]], 480, 450, { size: 16 }));
    }, { obs: 1, pre: 0, cap: 0, bnd: 0, fin: 0 });
    const n = F.note(s, 'Observe: u ∈ null(ST) ⇔ S(Tu) = 0 ⇔ Tu in null S.');
    s.step('3B.22 Setup: U and V are finite-dimensional, T ∈ L(U, V), S ∈ L(V, W)', t => {
      F.say(t, n, 'Observe: u ∈ null(ST) ⇔ S(Tu) = 0 ⇔ Tu in null S.');
    });
    s.step('3B.22 Therefore null(ST) is literally the preimage {u ∈ U : Tu in null S} of subspace null S under T.', t => {
      t.to(L, { obs: 0, pre: 1 }, { dur: 1.1 });
      F.say(t, n, 'Apply Exercise 3B.21 to map T : U → V and subspace null S ≤ V.');
    });
    s.step('3B.22 Exact identity from 3B.21: dim null(ST) = dim null T + dim((null S) ∩ (range T))', t => {
      t.to(L, { cap: 1 }, { dur: 1.1 });
      F.say(t, n, 'This exact equality also shows when equality holds in 3B.22: exactly when null S ≤ range T.');
    });
    s.step('3B.22 Bound the second term: (null S) ∩ (range T) is a subspace of finite-dimensional null S.', t => {
      t.to(L, { bnd: 1 }, { dur: 1 });
      F.say(t, n, 'By Theorem 2.37, dim((null S) ∩ (range T)) ≤ dim null S.');
    });
    s.step('3B.22 Substitute: dim null(ST) ≤ dim null T + dim null S = dim null S + dim null T', t => {
      t.to(L, { fin: 1 }, { dur: 1 });
      F.say(t, n, '(Errata note: the Hint after 8A.5 on Book p. 306 iterates this Exercise 22 to get dim null T^{m} ≤ m dim null T.)');
    });
    s.done();
  })();
})();
