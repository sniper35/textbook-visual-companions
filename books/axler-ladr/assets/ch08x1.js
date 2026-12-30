/* Axler, Linear Algebra Done Right 4e, ch08x1 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, lerp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };

  // ---------------------------------------------------------------- small helpers
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // The line through 0 in direction (dx, dy), clipped to plane P.
  function line(ctx, P, dx, dy, color, o = {}) {
    const n = Math.hypot(dx, dy), R = 40;
    clipP(ctx, P, () => seg(ctx, P.X(-R * dx / n), P.Y(-R * dy / n), P.X(R * dx / n), P.Y(R * dy / n), color, o));
  }
  // Tint the whole box of plane P.
  function shade(ctx, P, color, a) {
    ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(P.x, P.y, P.w, P.h); ctx.restore();
  }
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A filled bar from value 0 to value v at position k of chart G (width bw in data units).
  function bar(ctx, G, k, v, bw, color, o = {}) {
    if (v <= 0) return;
    const x0 = G.X(k - bw / 2), x1 = G.X(k + bw / 2), y0 = G.Y(o.from ?? 0), y1 = G.Y(v);
    ctx.save();
    if (!o.hollow) { ctx.globalAlpha *= o.fa ?? 0.6; ctx.fillStyle = color; ctx.fillRect(x0, y1, x1 - x0, y0 - y1); ctx.globalAlpha /= o.fa ?? 0.6; }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []);
    ctx.strokeRect(x0, y1, x1 - x0, y0 - y1);
    ctx.restore();
  }
  // A box around stage rectangle (x, y, w, h).
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.setLineDash(o.dash || []);
    ctx.strokeRect(x, y, w, h); ctx.restore();
  }
  // A chain of labels at xs on row y joined by map arrows (label lab over each arrow).
  function chain(ctx, xs, y, labels, cols, lab, o = {}) {
    const g = o.gap ?? 20;
    labels.forEach((l, i) => tx(ctx, l, xs[i], y, { size: o.size ?? 15.5, color: cols[i] }));
    for (let i = 0; i + 1 < xs.length; i++) {
      vec(ctx, xs[i] + g, y, xs[i + 1] - g, y, o.ac || K.T, { width: 2, head: 8 });
      tx(ctx, lab, (xs[i] + xs[i + 1]) / 2, y - 13, { size: 13, color: o.ac || K.T });
    }
  }
  // An oblique view of R^3: e_1 right, e_2 up, e_3 toward the viewer (down and left).
  function view3(O, k, a = 0.5, b = 0.36) {
    const pr = (x, y, z) => [O[0] + k * (x - a * z), O[1] - k * (y - b * z)];
    return { O, k, pr };
  }
  const M3 = rows => rows.map(r => r.map(String));

  // ---------------------------------------------------------------- Scene 1: 8A.1-8A.3
  (function () {
    if (!document.getElementById('s-8a1-8a3-null-jump-krylov-and-index1-split')) return;
    const s = new Scene('#s-8a1-8a3-null-jump-krylov-and-index1-split');
    F.title(s, 'Exercises 8A.1-8A.3: null jumps that freeze, Krylov cycles, and when null T and range T split V');
    // 8A.1: the grey example is nilpotent with blocks of sizes 5 and 4 on C^9: dims 0, 2, 4, 6, 8, 9, 9, ...
    const G1 = plane({ x: 62, y: 98, w: 244, h: 188, xr: [-0.7, 7.7], yr: [0, 10], equal: false, grid: false });
    const ex = [0, 2, 4, 6, 8, 9, 9, 9];
    // 8A.2: T e_1 = e_2, T e_2 = e_3, T e_3 = 0 on R^3, v = e_1, m = 3.
    const V2 = view3([446, 196], 72, 0.62, 0.44);
    const NX = [372, 444, 516, 592];
    // 8A.3: T = [[1, 1], [0, 0]] (T^2 = T) and N = [[0, 1], [0, 0]] (N^2 = 0).
    const PA = plane({ x: 652, y: 94, w: 134, h: 134, xr: [-1.7, 1.7], yr: [-1.7, 1.7] });
    const PB = plane({ x: 794, y: 94, w: 134, h: 134, xr: [-1.7, 1.7], yr: [-1.7, 1.7] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 8A.1
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 300, 422, { title: '8A.1  dim null T^{k}, known at k = 4 and 6', color: K.bad });
        const G = G1;
        seg(ctx, G.x, G.Y(0), G.x + G.w, G.Y(0), C.GREY_C, { width: 1.4 });
        seg(ctx, G.x, G.y, G.x, G.Y(0), C.GREY_C, { width: 1.4 });
        [0, 2, 4, 6, 8, 9].forEach(v => tx(ctx, String(v), G.x - 7, G.Y(v), { size: 12.5, font: 'sans', color: C.GREY_C, align: 'right' }));
        for (let k = 0; k <= 7; k++) tx(ctx, String(k), G.X(k), G.Y(0) + 13, { size: 13, font: 'sans', color: k === 4 || k === 6 ? C.WHITE : C.GREY_C });
        tx(ctx, 'k', G.x + G.w + 2, G.Y(0) + 13, { size: 14, color: C.GREY_B, align: 'left' });
        // grey example bars
        for (let k = 1; k <= 3; k++) bar(ctx, G, k, ex[k], 0.62, C.GREY_C, { hollow: true, dash: [4, 3], width: 1.3 });
        tx(ctx, 'grey: one example,', G.x + 6, G.y + 4, { size: 13, color: C.GREY_B, align: 'left' });
        tx(ctx, 'nilpotent blocks 5, 4', G.x + 6, G.y + 22, { size: 13, color: C.GREY_B, align: 'left' });
        bar(ctx, G, 4, 8, 0.62, K.bad);
        bar(ctx, G, 6, 9, 0.62, K.bad);
        tx(ctx, '8', G.X(4), G.Y(8) - 11, { size: 14, color: C.WHITE });
        tx(ctx, '9', G.X(6), G.Y(9) - 11, { size: 14, color: C.WHITE });
        // k = 5: somewhere in [8, 9]
        bar(ctx, G, 5, 8, 0.62, K.bad, { fa: 0.3, dash: [4, 3] });
        fade(ctx, 1 - p.b, () => {
          seg(ctx, G.X(5) - 13, G.Y(9), G.X(5) + 13, G.Y(9), K.s, { width: 2 });
          seg(ctx, G.X(5), G.Y(9), G.X(5), G.Y(8), K.s, { width: 2 });
          tx(ctx, '?', G.X(5), G.Y(9) - 12, { size: 15, color: K.s, bold: true });
        });
        // the impossible case dim null T^5 = 8
        fade(ctx, p.r * (1 - p.b), () => {
          seg(ctx, G.X(4), G.Y(8), G.X(7.5), G.Y(8), K.bad, { width: 2.2, dash: [6, 4] });
          cross(ctx, G.X(6), G.Y(8.5), 8, K.bad);
        });
        fade(ctx, p.b, () => {
          bar(ctx, G, 5, 9, 0.62, K.bad);
          bar(ctx, G, 7, 9, 0.62, K.bad);
          [5, 6, 7].forEach(k => box(ctx, G.X(k - 0.31) - 2, G.Y(9) - 2, G.X(k + 0.31) - G.X(k - 0.31) + 4, G.Y(0) - G.Y(9) + 2, K.hi, { width: 1.8 }));
          tx(ctx, '9', G.X(5), G.Y(9) - 11, { size: 14, color: C.WHITE });
          tx(ctx, '9', G.X(7), G.Y(9) - 11, { size: 14, color: C.WHITE });
        });
        tx(ctx, 'null T^{4} ⊆ null T^{5} ⊆ null T^{6}  (8.1)', 172, 318, { size: 13.5, color: K.bad });
        tx(ctx, '8 ≤ dim null T^{5} ≤ 9', 172, 342, { size: 14.5, color: K.s });
        fade(ctx, p.r * (1 - 0.6 * p.b), () => {
          tx(ctx, 'if it were 8: null T^{4} = null T^{5},', 172, 370, { size: 13.5, color: K.bad });
          tx(ctx, 'so 8.2 gives null T^{4} = null T^{6}: 8 ≠ 9', 172, 392, { size: 13.5, color: K.bad });
        });
        fade(ctx, p.b, () => {
          tx(ctx, 'dim null T^{5} = 9 = dim null T^{6}', 172, 420, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'frozen: dim null T^{m} = 9 for m ≥ 5', 172, 446, { size: 14.5, color: K.hi, bold: true });
        });
      });
      // ---- 8A.2
      fade(ctx, 0.55 + 0.45 * p.k, () => {
        panel(ctx, 332, 50, 298, 422, { title: '8A.2  the cycle v, Tv, .., T^{m-1}v', color: K.T });
        tx(ctx, 'Te_{1} = e_{2},  Te_{2} = e_{3},  Te_{3} = 0;  v = e_{1}', 481, 90, { size: 13.5, color: K.T });
        const P = V2.pr;
        [[1.25, 0, 0], [0, 1.25, 0], [0, 0, 1.35]].forEach(a => seg(ctx, ...P(0, 0, 0), ...P(...a), C.GREY_D, { width: 1.2 }));
        const o = P(0, 0, 0), a1 = P(1, 0, 0), a2 = P(0, 1, 0), a3 = P(0, 0, 1);
        vec(ctx, ...o, ...a1, K.v, { width: 3.2 });
        vec(ctx, ...o, ...a2, K.w, { width: 3 });
        vec(ctx, ...o, ...a3, K.w, { width: 3 });
        bow(ctx, a1[0] - 2, a1[1] - 8, a2[0] + 8, a2[1] + 4, K.T, { bend: -14, width: 1.8, head: 8 });
        bow(ctx, a2[0] - 8, a2[1] + 6, a3[0] - 4, a3[1] - 10, K.T, { bend: 14, width: 1.8, head: 8 });
        bow(ctx, a3[0] + 8, a3[1] + 6, o[0] + 6, o[1] + 8, K.T, { bend: 10, width: 1.8, head: 7 });
        dot(ctx, ...o, K.bad, 4.5);
        tx(ctx, 'v', a1[0] + 10, a1[1] + 2, { size: 16, color: K.v, align: 'left' });
        tx(ctx, 'Tv', a2[0] + 8, a2[1] - 8, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'T^{2}v', a3[0] - 8, a3[1] + 8, { size: 15, color: K.w, align: 'right' });
        tx(ctx, 'T^{3}v = 0', o[0] + 12, o[1] + 20, { size: 13.5, color: K.bad, align: 'left' });
        tx(ctx, 'm = 3: T^{2}v ≠ 0 = T^{3}v', 481, 258, { size: 13.5, color: C.GREY_A });
        // the chain, then the coefficient slots slid one step along it
        chain(ctx, NX, 290, ['v', 'Tv', 'T^{2}v', '0'], [K.v, K.w, K.w, K.bad], 'T');
        const vals = ['0', 'a_{1}', 'a_{2}'], cols = [C.GREY_C, K.hi, K.v];
        vals.forEach((v, i) => {
          const x = lerp(NX[i], NX[Math.min(i + 1, 3)], p.sh), dead = i === 2 ? p.sh : 0;
          const col = i === 2 ? (dead > 0.5 ? K.bad : K.v) : cols[i];
          fade(ctx, i === 0 ? 1 - p.sh : 1, () => slots(ctx, x - 21, 310, [v], { cw: 42, ch: 28, size: 14, color: col, textColor: col }));
          if (i === 2 && dead > 0.6) cross(ctx, x, 324, 12, K.bad);
        });
        tx(ctx, 'a_{0}v + a_{1}Tv + a_{2}T^{2}v = 0', 481, 360, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'smallest k with a_{k} ≠ 0: here k = 1', 481, 382, { size: 13.5, color: K.hi });
        fade(ctx, p.sh, () => {
          tx(ctx, 'apply T^{m-1-k} = T:  a_{1}T^{2}v + a_{2}T^{3}v', 481, 408, { size: 13.5, color: K.T });
          tx(ctx, 'T^{3}v = 0 leaves a_{1}T^{2}v = 0, so a_{1} = 0', 481, 432, { size: 13.5, color: K.hi, bold: true });
          tx(ctx, 'no first nonzero a_{k}: independent', 481, 456, { size: 13.5, color: K.s });
        });
      });
      // ---- 8A.3
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 640, 50, 298, 422, { title: '8A.3  null T and range T in R^{2}', color: K.U });
        PA.draw(ctx); PB.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)], B = (x, y) => [PB.X(x), PB.Y(y)];
        line(ctx, PA, 1, -1, K.bad, { width: 2.6 });
        line(ctx, PA, 1, 0, K.w, { width: 2.6 });
        dot(ctx, ...A(0, 0), K.s, 5);
        tx(ctx, 'null T', A(-0.55, 1.3)[0], A(-0.55, 1.3)[1], { size: 13.5, color: K.bad, align: 'left' });
        tx(ctx, 'range T', A(1.62, 0.3)[0], A(1.62, 0.3)[1], { size: 13.5, color: K.w, align: 'right' });
        line(ctx, PB, 1, 0, K.w, { width: 5 });
        line(ctx, PB, 1, 0, K.bad, { width: 2, dash: [6, 5] });
        tx(ctx, 'null N = range N', B(0, -0.32)[0], B(0, -0.32)[1], { size: 13, color: K.bad });
        vec(ctx, ...B(0, 0), ...B(0, 1), K.v, { width: 3 });
        vec(ctx, ...B(0, 0), ...B(1, 0), p.f > 0.5 ? K.hi : K.w, { width: 3.4 });
        bow(ctx, ...B(0.12, 1.02), ...B(1.02, 0.14), K.T, { bend: -14, width: 1.8, head: 8 });
        tx(ctx, 'u', B(0, 1)[0] - 8, B(0, 1)[1] - 2, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'Nu', B(1, 0)[0] + 2, B(1, 0)[1] - 15, { size: 14, color: p.f > 0.5 ? K.hi : K.w, align: 'left' });
        fade(ctx, p.g, () => box(ctx, B(0, 1)[0] - 20, B(0, 1)[1] - 16, 40, B(0, 0.12)[1] - B(0, 1)[1] + 16, K.hi, { width: 1.6, dash: [4, 3] }));
        tx(ctx, 'T =', 688, 268, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 694, 248, [['1', '1'], ['0', '0']], { cw: 26, ch: 20, size: 14, color: () => K.T });
        tx(ctx, 'N =', 832, 268, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 838, 248, [['0', '1'], ['0', '0']], { cw: 26, ch: 20, size: 14, color: () => K.T });
        tx(ctx, 'T^{2} = T', 719, 304, { size: 13.5, color: K.s });
        tx(ctx, 'N^{2} = 0, null N^{2} = R^{2}', 861, 304, { size: 13, color: K.bad });
        tx(ctx, 'dim null T + dim range T = dim V  (3.21),', 789, 332, { size: 13, color: C.GREY_A });
        tx(ctx, 'so ⊕ holds iff null T ∩ range T = {0}', 789, 354, { size: 13, color: C.GREY_A });
        fade(ctx, p.f, () => {
          tx(ctx, '(⇒) u ∈ null T^{2}: Tu ∈ null T ∩ range T', 789, 382, { size: 13, color: C.WHITE });
          tx(ctx, '= {0}, so Tu = 0 and u ∈ null T', 789, 404, { size: 13, color: C.WHITE });
        });
        fade(ctx, p.g, () => {
          tx(ctx, '(⇐) w = Tu, Tw = 0: u ∈ null T^{2} = null T', 789, 430, { size: 13, color: C.WHITE });
          tx(ctx, 'so w = Tu = 0  (for N: the boxed u ∉ null N)', 789, 454, { size: 13, color: K.hi });
        });
      });
    }, { a: 1, r: 0, b: 0, k: 0, sh: 0, c: 0, f: 0, g: 0 });
    const n = F.note(s, 'If dim null T^{5} were 8, then null T^{4} = null T^{5} ⇒ by 8.2 null T^{4} = null T^{6}, contradicting 8 ≠ 9.');
    s.step('8A.1 By 8.1, null T<sup>4</sup> ≤ null T<sup>5</sup> ≤ null T<sup>6</sup>, so 8 ≤ dim null T<sup>5</sup> ≤ 9', t => {
      t.to(L, { r: 1 }, { dur: 1.2 });
      F.say(t, n, 'If dim null T^{5} were 8, then null T^{4} = null T^{5} ⇒ by 8.2 null T^{4} = null T^{6}, contradicting 8 ≠ 9.');
    });
    s.step('8A.1 Hence dim null T<sup>5</sup> = 9 = dim null T<sup>6</sup>, which forces null T<sup>5</sup> = null T<sup>6</sup>:', t => {
      t.to(L, { b: 1 }, { dur: 1.4 });
      F.say(t, n, 'Applying Theorem 8.2 at m = 5 gives null T^{5} = null T^{m} for all m ≥ 5 ⇒ dim null T^{m} = 9 for every m ≥ 5.');
    });
    s.step('8A.2 Suppose a<sub>0</sub> v + a<sub>1</sub> Tv + ⋯ + a<sub>m−1</sub> T<sup>m−1</sup>v = 0 with not all a<sub>j</sub> = 0; let k be the smallest index with a<sub>k</sub> ≠ 0.', t => {
      t.to(L, { a: 0, k: 1 }, { dur: 0.8 });
      t.then(0.2);
      t.to(L, { sh: 1 }, { dur: 1.6 });
      F.say(t, n, 'Apply T^{m−1−k} (using T^{r} v = 0 for all r ≥ m): every term j > k becomes 0, leaving a_{k} T^{m−1}v = 0, so a_{k} = 0.');
    });
    s.step('8A.3 Because dim null T + dim range T = dim V (3.21), V = null T ⊕ range T holds iff null T ∩ range T = {0}.', t => {
      t.to(L, { k: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { f: 1 }, { dur: 1 });
      F.say(t, n, '(⇒) If u ∈ null T^{2}, then Tu in null T ∩ range T = {0}, so Tu = 0 ⇒ u ∈ null T, so null T^{2} = null T.');
    });
    s.step('8A.3 (⇐) Conversely, assume null T<sup>2</sup> = null T, and let w ∈ null T ∩ range T (so Tw = 0 and w = Tu for some u ∈ V).', t => {
      t.to(L, { g: 1 }, { dur: 1 });
      F.say(t, n, 'Then T^{2} u = Tw = 0 ⇒ u ∈ null T^{2} = null T ⇒ w = Tu = 0 ⇒ null T ∩ range T = {0}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 8A.4-8A.5
  (function () {
    if (!document.getElementById('s-8a4-8a5-minpoly-bound-and-subadditivity')) return;
    const s = new Scene('#s-8a4-8a5-minpoly-bound-and-subadditivity');
    F.title(s, 'Exercises 8A.4-8A.5: a minimal-polynomial power bound, and subadditivity of nullity');
    // 8A.4: T = J_3(2) ⊕ (5) on C^4, minimal polynomial (z - 2)^3 (z - 5); S = T - 2I.
    // dim null S^k = 0, 1, 2, 3, 3; r(T) = S^2 (T - 5I) has the single entry -3 at (1, 3).
    const G2 = plane({ x: 52, y: 316, w: 150, h: 116, xr: [-0.6, 4.6], yr: [0, 4], equal: false, grid: false });
    const nS = [0, 1, 2, 3, 3];
    // 8A.5: T nilpotent with blocks of sizes 3 and 2 on C^5: dim null T^m = 2, 4, 5, 5 against 2m = 2, 4, 6, 8.
    const G5 = plane({ x: 516, y: 306, w: 168, h: 140, xr: [0.4, 4.6], yr: [0, 9], equal: false, grid: false });
    const n5 = [0, 2, 4, 5, 5];
    const L = F.layer(s, (ctx, p) => {
      // ---- 8A.4
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 448, 422, { title: '8A.4  p(z) = (z - 2)^{3}(z - 5),  λ = 2,  m = 3', color: K.p });
        const blk = (r, c) => (r < 3 && c < 3 ? K.U : null);
        tx(ctx, 'T', 110, 92, { size: 15, color: K.T });
        matrix(ctx, 54, 104, M3([[2, 1, 0, 0], [0, 2, 1, 0], [0, 0, 2, 0], [0, 0, 0, 5]]), { cw: 28, ch: 24, size: 14, color: (r, c) => (r === c ? K.e : K.T), bg: blk });
        tx(ctx, 'S = T - 2I', 246, 92, { size: 15, color: K.T });
        matrix(ctx, 190, 104, M3([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 3]]), { cw: 28, ch: 24, size: 14, color: () => K.T, bg: blk });
        fade(ctx, p.b, () => {
          tx(ctx, 'r(T) = S^{2}(T - 5I)', 390, 92, { size: 14, color: K.p });
          matrix(ctx, 334, 104, M3([[0, 0, -3, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]), { cw: 28, ch: 24, size: 14, color: (r, c) => (r === 0 && c === 2 ? K.bad : C.GREY_B), bg: (r, c) => (r === 0 && c === 2 ? K.bad : null) });
        });
        tx(ctx, 'q(z) = z - 5:   S^{3}q(T) = p(T) = 0', 246, 226, { size: 14, color: K.p });
        fade(ctx, p.b, () => tx(ctx, 'r(z) = (z - 2)^{2}(z - 5) has deg 3 < 4, and r(T) ≠ 0', 246, 250, { size: 13.5, color: K.bad }));
        chain(ctx, [66, 136, 206, 276], 284, ['e_{3}', 'e_{2}', 'e_{1}', '0'], [K.v, K.v, K.v, K.bad], 'S');
        tx(ctx, 'Se_{4} = 3e_{4}', 384, 284, { size: 15, color: K.v });
        // the null tower of S
        const G = G2;
        seg(ctx, G.x, G.Y(0), G.x + G.w, G.Y(0), C.GREY_C, { width: 1.4 });
        for (let k = 0; k <= 4; k++) {
          bar(ctx, G, k, nS[k], 0.6, K.bad, { fa: k === 4 ? 0.25 : 0.6 });
          tx(ctx, String(k), G.X(k), G.Y(0) + 13, { size: 13, font: 'sans', color: C.GREY_C });
          tx(ctx, String(nS[k]), G.X(k), G.Y(nS[k]) - 10, { size: 13.5, color: C.WHITE });
        }
        tx(ctx, 'dim null S^{k}', G.x, G.y - 6, { size: 13.5, color: K.bad, align: 'left' });
        fade(ctx, p.b, () => {
          for (let k = 1; k <= 3; k++) {
            box(ctx, G.X(k - 0.3), G.Y(k) - 1, G.X(k + 0.3) - G.X(k - 0.3), G.Y(k - 1) - G.Y(k) + 1, K.hi, { width: 1.8 });
          }
          tx(ctx, '+1 jumps', G.X(2), G.Y(0) + 32, { size: 13, color: K.hi });
        });
        fade(ctx, p.z, () => {
          tx(ctx, 'if null S^{2} = null S^{3}: q(T)v ∈ null S^{3}', 334, 332, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'gives S^{2}q(T)v = 0 for all v', 334, 354, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, p.b, () => {
          tx(ctx, '{0} ⊊ null S ⊊ null S^{2} ⊊ null S^{3}', 334, 384, { size: 13.5, color: K.bad });
          tx(ctx, 'dims 0 < 1 < 2 < 3: m strict jumps', 334, 408, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'dim null(T - 2I)^{3} = 3 ≥ m = 3', 334, 436, { size: 14.5, color: K.s, bold: true });
        });
      });
      // ---- 8A.5
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 480, 50, 458, 422, { title: '8A.5  dim null T^{m} ≤ m dim null T', color: K.s });
        panel(ctx, 500, 80, 418, 52, { color: p.c > 0.5 ? K.hi : C.GREY_D, radius: 6 });
        tx(ctx, 'Hint, Book p. 306: use Exercise 21 in Section 3B', 709, 96, { size: 13.5, color: C.GREY_B });
        seg(ctx, 562, 96, 856, 96, K.bad, { width: 1.8 });
        tx(ctx, 'erratum, 28 Oct 2026: use Exercise 22 in Section 3B', 709, 118, { size: 13.5, color: K.hi });
        // 3B.22: B maps null AB into null A, and its null space inside null AB is null B
        blob(ctx, 592, 196, 84, 46, K.v, { fillAlpha: 0.08 });
        blob(ctx, 568, 204, 36, 22, K.bad, { fillAlpha: 0.18 });
        tx(ctx, 'null AB', 610, 166, { size: 13.5, color: K.v });
        tx(ctx, 'null B', 568, 205, { size: 13, color: K.bad });
        blob(ctx, 840, 196, 70, 44, K.bad, { fillAlpha: 0.1 });
        blob(ctx, 828, 204, 40, 22, K.w, { fillAlpha: 0.18 });
        tx(ctx, 'null A', 852, 168, { size: 13.5, color: K.bad });
        tx(ctx, 'B(null AB)', 828, 205, { size: 12.5, color: K.w });
        bow(ctx, 660, 180, 786, 180, K.T, { bend: -24, width: 2, label: 'B' });
        bow(ctx, 580, 226, 818, 222, K.T, { bend: 30, width: 1.4, head: 7, dash: [4, 4] });
        tx(ctx, 'null B ↦ 0', 700, 246, { size: 12.5, color: K.T });
        tx(ctx, 'dim null AB = dim null B + dim B(null AB)', 709, 268, { size: 13.5, color: C.GREY_A });
        tx(ctx, '≤ dim null B + dim null A   (3B.22)', 709, 290, { size: 13.5, color: K.s });
        // bars: example with blocks 3, 2
        const G = G5;
        seg(ctx, G.x, G.Y(0), G.x + G.w, G.Y(0), C.GREY_C, { width: 1.4 });
        for (let m = 1; m <= 4; m++) {
          bar(ctx, G, m, 2 * m, 0.7, K.s, { hollow: true, dash: [5, 3], width: 1.6 });
          bar(ctx, G, m, n5[m], 0.5, K.bad, { fa: 0.65 });
          tx(ctx, String(m), G.X(m), G.Y(0) + 13, { size: 13, font: 'sans', color: C.GREY_C });
          tx(ctx, String(2 * m), G.X(m) + 16, G.Y(2 * m) - 9, { size: 12.5, color: K.s });
          tx(ctx, String(n5[m]), G.X(m) - 2, G.Y(n5[m]) + 11, { size: 13, color: C.WHITE });
        }
        tx(ctx, 'm', G.x + G.w + 4, G.Y(0) + 13, { size: 14, color: C.GREY_B, align: 'left' });
        fade(ctx, p.e, () => box(ctx, G.X(2.62), G.Y(6) - 3, G.X(3.38) - G.X(2.62), G.Y(0) - G.Y(6) + 3, K.hi, { width: 2 }));
        tx(ctx, 'example: T nilpotent, blocks 3, 2', 816, 318, { size: 13, color: C.GREY_B });
        tx(ctx, 'dim null T^{m} = 2, 4, 5, 5', 816, 340, { size: 13.5, color: K.bad });
        tx(ctx, 'm dim null T = 2, 4, 6, 8', 816, 362, { size: 13.5, color: K.s });
        fade(ctx, p.d, () => {
          tx(ctx, 'base m = 1:  2 ≤ 1 · 2', 816, 390, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'T^{m} = T^{m-1}T:  A = T^{m-1},  B = T', 816, 412, { size: 13.5, color: K.T });
        });
        fade(ctx, p.e, () => {
          tx(ctx, 'm = 3:  5 ≤ 4 + 2 ≤ 2 · 2 + 2 = 6', 816, 438, { size: 13.5, color: K.hi, bold: true });
          tx(ctx, 'dim null T^{m} ≤ m dim null T', 816, 460, { size: 13.5, color: K.s });
        });
      });
    }, { a: 1, z: 0, b: 0, c: 0, d: 0, e: 0 });
    const n = F.note(s, 'Claim: null S^{m−1} ≠ null S^{m}; if null S^{m−1} = null S^{m}, then S^{m−1} q(T) = 0 as well.');
    s.step('8A.4 Write minimal polynomial p(z) = (z − λ)<sup>m</sup> q(z) and set S = T − λ I: then S<sup>m</sup> q(T) = p(T) = 0.', t => {
      t.to(L, { z: 1 }, { dur: 1.2 });
      F.say(t, n, 'Claim: null S^{m−1} ≠ null S^{m}; if null S^{m−1} = null S^{m}, then S^{m−1} q(T) = 0 as well.');
    });
    s.step('8A.4 That would mean r(z) = (z − λ)<sup>m−1</sup> q(z) (monic, deg r = deg p − 1 &lt; deg p) satisfies r(T) = 0, contradicting the minimality of p.', t => {
      t.to(L, { b: 1 }, { dur: 1.4 });
      F.say(t, n, 'By 8.2, {0} = null S^{0} ≠ null S^{1} ≠ … ≠ null S^{m} has m strict inclusions, so dim null S^{m} ≥ m.');
    });
    s.step('8A.5 Official Erratum Note (Book p. 306, 28 Oct 2026): the Hint citing Exercise 21 in Section 3B should cite Exercise 22 in Section 3B.', t => {
      t.to(L, { a: 0, c: 1 }, { dur: 1 });
      F.say(t, n, 'Exercise 3B.22 states: for any linear maps with composable product AB, dim null AB ≤ dim null A + dim null B.');
    });
    s.step('8A.5 Induct on m ≥ 1: base case m = 1 is dim null T<sup>1</sup> ≤ 1 · dim null T (equality)', t => {
      t.to(L, { d: 1 }, { dur: 1 });
      F.say(t, n, 'Inductive step (m − 1 → m): write T^{m} = T^{m−1} T and apply Exercise 3B.22 with A = T^{m−1} and B = T.');
    });
    s.step('8A.5 By Exercise 3B.22 and the inductive hypothesis:', t => {
      t.to(L, { e: 1 }, { dur: 1 });
      F.say(t, n, 'dim null T^{m} ≤ dim null T^{m−1} + dim null T ≤ (m − 1) dim null T + dim null T = m dim null T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 8A.6-8A.9
  (function () {
    if (!document.getElementById('s-8a6-8a9-range-chain-stabilization-duality')) return;
    const s = new Scene('#s-8a6-8a9-range-chain-stabilization-duality');
    F.title(s, 'Exercises 8A.6-8A.9: the descending range chain and its stabilization');
    // T = J_3(0) ⊕ (2) on C^4: range T^k = span(e_1, e_2, e_4), span(e_1, e_4), span(e_4), span(e_4), ...
    // dim range T^k = 4, 3, 2, 1, 1, ...; dim null T^k = 0, 1, 2, 3, 3, ...
    const cx = 246, cy = 232, Y = 262;
    const rings = [[206, 118, 'V = range T^{0}'], [156, 90, 'range T'], [106, 62, 'range T^{2}'], [56, 36, 'range T^{3}']];
    const xs = { e3: 65, e2: 115, e1: 165, z: 214, e4: 238 };
    const G3 = plane({ x: 548, y: 112, w: 352, h: 190, xr: [-0.6, 6.6], yr: [0, 4], equal: false, grid: false });
    const nN = [0, 1, 2, 3, 3, 3, 3], nR = [4, 3, 2, 1, 1, 1, 1];
    const L = F.layer(s, (ctx, p) => {
      // ---- 8A.6-8A.7
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 448, 422, { title: '8A.6-8A.7  V ⊇ range T ⊇ range T^{2} ⊇ ..', color: K.w });
        tx(ctx, 'Te_{1} = 0,  Te_{2} = e_{1},  Te_{3} = e_{2},  Te_{4} = 2e_{4}', cx, 94, { size: 14, color: K.T });
        rings.forEach(([rx, ry, lab], i) => {
          const last = i === 3, col = last && p.st > 0.5 ? K.hi : K.w;
          blob(ctx, cx, cy, rx, ry, col, { fillAlpha: 0.05 + (last ? 0.12 * p.st : 0), width: last ? 2 + p.st : 1.8 });
          tx(ctx, lab, cx, cy - ry + 15, { size: 13.5, color: col });
        });
        // the chain e_3 -> e_2 -> e_1 -> 0, and e_4 -> 2e_4
        const hw = p.w;
        bow(ctx, xs.e3 + 6, Y - 6, xs.e2 - 6, Y - 6, hw > 0.5 ? K.hi : K.T, { bend: -16, width: 2, head: 8 });
        bow(ctx, xs.e2 + 6, Y - 6, xs.e1 - 6, Y - 6, hw > 0.5 ? K.hi : K.T, { bend: -16, width: 2, head: 8 });
        bow(ctx, xs.e1 + 6, Y - 6, xs.z - 6, Y - 6, K.T, { bend: -16, width: 2, head: 8 });
        tx(ctx, 'T', (xs.e3 + xs.e2) / 2, Y - 30, { size: 13, color: K.T });
        tx(ctx, 'T', (xs.e2 + xs.e1) / 2, Y - 30, { size: 13, color: K.T });
        tx(ctx, 'T', (xs.e1 + xs.z) / 2, Y - 30, { size: 13, color: K.T });
        [['e3', 'e_{3}'], ['e2', 'e_{2}'], ['e1', 'e_{1}'], ['e4', 'e_{4}']].forEach(([k, l]) => {
          dot(ctx, xs[k], Y, K.v, 5);
          tx(ctx, l, xs[k], Y + 17, { size: 14.5, color: K.v });
        });
        dot(ctx, xs.z, Y, K.bad, 4.5);
        tx(ctx, '0', xs.z, Y + 17, { size: 14.5, color: K.bad });
        vec(ctx, xs.e4, Y, xs.e4 + 40, Y, K.w, { width: 2.4, head: 8 });
        tx(ctx, '2e_{4}', xs.e4 + 40, Y + 17, { size: 14, color: K.w });
        fade(ctx, hw, () => {
          dot(ctx, xs.e1, Y, K.hi, 7, { hollow: true });
          tx(ctx, 'w = T^{2}e_{3}', xs.e1 + 4, Y + 40, { size: 13.5, color: K.hi });
        });
        tx(ctx, 'range T = span(e_{1}, e_{2}, e_{4}),  range T^{2} = span(e_{1}, e_{4})', cx, 372, { size: 13.5, color: K.w });
        fade(ctx, 0.4 + 0.6 * hw, () => tx(ctx, 'w = T^{k+1}v = T^{k}(Tv) ∈ range T^{k}:  e_{1} = T^{2}e_{3} = T(e_{2})', cx, 396, { size: 13.5, color: K.hi }));
        fade(ctx, p.st, () => {
          tx(ctx, 'range T^{3} = span(e_{4}) = range T^{4}', cx, 422, { size: 13.5, color: K.hi });
          tx(ctx, 'apply T again: range T^{4} = T(range T^{3}) = T(range T^{4}) = range T^{5}', cx, 446, { size: 13, color: C.GREY_A });
        });
      });
      // ---- 8A.8-8A.9
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 480, 50, 458, 422, { title: '8A.8-8A.9  dim null T^{k} + dim range T^{k} = 4', color: K.s });
        const G = G3, bw = 0.62;
        seg(ctx, G.x, G.Y(0), G.x + G.w, G.Y(0), C.GREY_C, { width: 1.4 });
        seg(ctx, G.x, G.y, G.x, G.Y(0), C.GREY_C, { width: 1.4 });
        [0, 1, 2, 3, 4].forEach(v => tx(ctx, String(v), G.x - 7, G.Y(v), { size: 12.5, font: 'sans', color: C.GREY_C, align: 'right' }));
        for (let k = 0; k <= 6; k++) {
          bar(ctx, G, k, nN[k], bw, K.bad, { fa: 0.6 });
          bar(ctx, G, k, 4, bw, K.w, { from: nN[k], fa: 0.4 });
          if (nN[k]) tx(ctx, String(nN[k]), G.X(k), (G.Y(0) + G.Y(nN[k])) / 2, { size: 13.5, color: C.WHITE });
          tx(ctx, String(nR[k]), G.X(k), (G.Y(nN[k]) + G.Y(4)) / 2, { size: 13.5, color: C.WHITE });
          tx(ctx, String(k), G.X(k), G.Y(0) + 13, { size: 13, font: 'sans', color: k === 4 && p.e > 0.5 ? K.hi : C.GREY_C });
        }
        tx(ctx, 'k', G.x + G.w + 4, G.Y(0) + 13, { size: 14, color: C.GREY_B, align: 'left' });
        tx(ctx, 'red: dim null T^{k}', 620, 332, { size: 13.5, color: K.bad });
        tx(ctx, 'teal: dim range T^{k}', 800, 332, { size: 13.5, color: K.w });
        fade(ctx, p.d * (1 - p.e), () => box(ctx, G.X(3 - bw / 2) - 5, G.Y(4) - 5, G.X(4 + bw / 2) - G.X(3 - bw / 2) + 10, G.Y(0) - G.Y(4) + 10, K.hi, { width: 2, dash: [6, 4] }));
        fade(ctx, p.e, () => {
          box(ctx, G.X(4 - bw / 2) - 2, G.Y(4) - 2, G.X(4 + bw / 2) - G.X(4 - bw / 2) + 4, G.Y(0) - G.Y(4) + 4, K.hi, { width: 2.6 });
          seg(ctx, G.X(4), G.Y(3), G.X(6.5), G.Y(3), K.hi, { width: 2, dash: [5, 4] });
          tx(ctx, 'k = dim V', G.X(4), G.y - 10, { size: 13.5, color: K.hi });
        });
        fade(ctx, 0.4 + 0.6 * p.c, () => {
          tx(ctx, 'every column has height dim V = 4  (3.21)', 709, 360, { size: 13.5, color: K.s });
          tx(ctx, 'so equal null dims ⇔ equal range dims', 709, 382, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, p.d, () => {
          tx(ctx, 'null T^{3} ⊆ null T^{4} and range T^{4} ⊆ range T^{3}:', 709, 408, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'equal dimensions give equal subspaces (2.39)', 709, 430, { size: 13.5, color: K.hi });
        });
        fade(ctx, p.e, () => tx(ctx, 'null T^{4} = null T^{5} (8.3), so range T^{4} = range T^{4+k}', 709, 456, { size: 13.5, color: K.hi, bold: true }));
      });
    }, { a: 1, w: 0, st: 0, c: 0, d: 0, e: 0 });
    const n = F.note(s, 'Thus V = range T^{0} ≥ range T^{1} ≥ ⋯ ≥ range T^{k} ≥ range T^{k+1} ≥ …');
    s.step('8A.6 For any w ∈ range T<sup>k+1</sup>, w = T<sup>k+1</sup> v = T<sup>k</sup>(Tv) in range T<sup>k</sup>:', t => {
      t.to(L, { w: 1 }, { dur: 1.2 });
      F.say(t, n, 'Thus V = range T^{0} ≥ range T^{1} ≥ ⋯ ≥ range T^{k} ≥ range T^{k+1} ≥ …');
    });
    s.step('8A.7 Assume range T<sup>m</sup> = range T<sup>m+1</sup>; apply T to both sides of the set equality range T<sup>j</sup> = range T<sup>j+1</sup>:', t => {
      t.to(L, { st: 1 }, { dur: 1.2 });
      F.say(t, n, 'range T^{j+1} = T(range T^{j}) = T(range T^{j+1}) = range T^{j+2} → by induction, the chain stays constant from m on.');
    });
    s.step('8A.9 Equivalence via Fundamental Theorem (3.21): dim null T<sup>m</sup> + dim range T<sup>m</sup> = dim V = dim null T<sup>m+1</sup> + dim range T<sup>m+1</sup>.', t => {
      t.to(L, { a: 0, c: 1 }, { dur: 1 });
      F.say(t, n, 'Hence dim null T^{m} = dim null T^{m+1} ⇔ dim range T^{m} = dim range T^{m+1}.');
    });
    s.step('8A.9 Since null T<sup>m</sup> ≤ null T<sup>m+1</sup> (8.1) and range T<sup>m+1</sup> ≤ range T<sup>m</sup> (8A.6) on finite-dimensional V:', t => {
      t.to(L, { d: 1 }, { dur: 1 });
      F.say(t, n, 'Subspace equality holds iff dimensions agree (2.39), proving null T^{m} = null T^{m+1} ⇔ range T^{m} = range T^{m+1}.');
    });
    s.step('8A.8 Combining Theorem 8.3 (null T<sup>dim V</sup> = null T<sup>dim V + 1</sup>) with 8A.9 and 8A.7 gives:', t => {
      t.to(L, { e: 1 }, { dur: 1 });
      F.say(t, n, 'range T^{dim V} = range T^{dim V + k} for every positive integer k.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 8A.10-8A.11
  (function () {
    if (!document.getElementById('s-8a10-8a11-gen-eigvecs-and-split-minpoly')) return;
    const s = new Scene('#s-8a10-8a11-gen-eigvecs-and-split-minpoly');
    F.title(s, 'Exercises 8A.10-8A.11: generalized eigenvectors of a shift, and split minimal polynomials');
    // 8A.10: T(w, z) = (z, 0); real slice of C^2; v = (1, 2), Tv = (2, 0), T^2 v = 0.
    const P4 = plane({ x: 40, y: 86, w: 294, h: 196, xr: [-3, 3], yr: [-1.5, 2.6], xlab: 'w', ylab: 'z' });
    // 8A.11: T = [[2, 1, 0], [0, 2, 0], [0, 0, 5]] on C^3 (n = 3), minimal polynomial (z - 2)^2 (z - 5);
    // G(2, T) = span(e_1, e_2), G(5, T) = span(e_3); (T - 2I)^3 = diag(0, 0, 27).
    const V4 = view3([478, 290], 108, 0.55, 0.4);
    const L = F.layer(s, (ctx, p) => {
      // ---- 8A.10
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 330, 422, { title: '8A.10  T(w, z) = (z, 0) on C^{2}', color: K.v });
        shade(ctx, P4, K.U, 0.1);
        P4.draw(ctx);
        const A = (x, y) => [P4.X(x), P4.Y(y)];
        line(ctx, P4, 1, 0, K.bad, { width: 3.2 });
        dot(ctx, ...A(0, 0), K.bad, 6, { hollow: true });
        vec(ctx, ...A(0, 0), ...A(1, 2), K.v, { width: 3 });
        tx(ctx, 'v = (1, 2)', A(1, 2)[0] + 8, A(1, 2)[1] + 2, { size: 14, color: K.v, align: 'left' });
        fade(ctx, p.t, () => {
          vec(ctx, ...A(0, 0), ...A(2, 0), K.w, { width: 3.4 });
          bow(ctx, ...A(1.08, 1.9), ...A(2, 0.16), K.T, { bend: -20, width: 2, head: 8, u: Math.min(1, 2 * p.t) });
          tx(ctx, 'T', A(1.9, 1.3)[0], A(1.9, 1.3)[1], { size: 14, color: K.T });
          tx(ctx, 'Tv = (2, 0)', A(2, 0)[0], A(2, 0)[1] + 18, { size: 14, color: K.w });
          bow(ctx, ...A(1.9, -0.15), ...A(0.12, -0.15), K.T, { bend: -22, width: 2, head: 8, u: Math.max(0, 2 * p.t - 1) });
          tx(ctx, 'T^{2}v = 0', A(1.6, -0.9)[0], A(1.6, -0.9)[1], { size: 14, color: K.bad });
        });
        tx(ctx, 'real slice; shaded: every v ≠ 0', P4.x + 4, P4.y + P4.h - 12, { size: 12.5, color: K.U, align: 'left' });
        tx(ctx, '(w, z) ↦ (z, 0) ↦ (0, 0):  T^{2} = 0', 187, 306, { size: 14, color: K.T });
        tx(ctx, 'eigenvalue 0 only; eigenvectors z = 0, w ≠ 0', 187, 332, { size: 13.5, color: K.bad });
        tx(ctx, '(T - 0I)^{2}v = T^{2}v = 0 for every v', 187, 358, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'G(0, T) = null T^{2} = C^{2}', 187, 388, { size: 14.5, color: K.U, bold: true });
        tx(ctx, 'generalized eigenvectors: C^{2} ∖ {(0, 0)}', 187, 414, { size: 13.5, color: K.U });
        tx(ctx, 'red line: the eigenvectors (and 0)', 187, 440, { size: 13, color: K.bad });
      });
      // ---- 8A.11
      fade(ctx, 0.55 + 0.45 * p.R, () => {
        panel(ctx, 362, 50, 576, 422, { title: '8A.11  a basis of generalized eigenvectors ⇔ p splits', color: K.p });
        const P = V4.pr, o = P(0, 0, 0), e1 = P(1, 0, 0), e2 = P(0, 1, 0), e3 = P(0, 0, 1);
        const sh = (a, b) => P(a, b, 0);
        poly(ctx, [sh(-0.4, -0.4), sh(1.3, -0.4), sh(1.3, 1.3), sh(-0.4, 1.3)], K.U, { fa: 0.1 + 0.12 * p.d, width: 1.4 + p.d });
        const lc = p.d > 0.5 ? K.w : K.U;
        seg(ctx, ...P(0, 0, -0.9), ...P(0, 0, 1.55), lc, { width: 2.4 + p.e });
        tx(ctx, 'G(2, T) = span(e_{1}, e_{2})', sh(0.45, 1.3)[0], sh(0.45, 1.3)[1] - 12, { size: 13.5, color: K.U });
        tx(ctx, p.d > 0.5 ? 'U = G(5, T) = span(e_{3})' : 'G(5, T) = span(e_{3})', P(0, 0, 1.55)[0] + 6, P(0, 0, 1.55)[1] + 18, { size: 13.5, color: lc, align: 'left' });
        const vc = p.e > 0.5 ? K.hi : K.v;
        vec(ctx, ...o, ...e1, vc, { width: 3.2 });
        vec(ctx, ...o, ...e2, vc, { width: 3.2 });
        vec(ctx, ...o, ...e3, vc, { width: 3.2 });
        tx(ctx, 'v_{1} = e_{1}', e1[0] + 8, e1[1] + 16, { size: 14, color: vc, align: 'left' });
        tx(ctx, 'v_{2} = e_{2}', e2[0] + 8, e2[1] - 4, { size: 14, color: vc, align: 'left' });
        tx(ctx, 'v_{3} = e_{3}', e3[0] - 8, e3[1] - 4, { size: 14, color: vc, align: 'right' });
        bow(ctx, e2[0] + 10, e2[1] + 8, e1[0] - 6, e1[1] - 12, K.T, { bend: 22, width: 1.8, head: 8 });
        tx(ctx, 'T - 2I', (e1[0] + e2[0]) / 2 + 24, (e1[1] + e2[1]) / 2 + 10, { size: 13, color: K.T, align: 'left' });
        tx(ctx, 'Te_{3} = 5e_{3}', 470, 418, { size: 13.5, color: K.T });
        tx(ctx, '(T - 2I)v_{2} = v_{1},  (T - 2I)v_{1} = 0', 470, 442, { size: 13.5, color: K.T });
        // text column
        const X = 782;
        tx(ctx, 'M(T) =', 734, 114, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 742, 84, M3([[2, 1, 0], [0, 2, 0], [0, 0, 5]]), { cw: 26, ch: 20, size: 14, color: (r, c) => (r === c ? K.e : K.T) });
        tx(ctx, 'n = 3', 864, 114, { size: 14.5, color: K.s, align: 'left' });
        fade(ctx, 0.3 + 0.7 * p.b, () => {
          tx(ctx, 'q(z) = (z - 2)^{3}(z - 5)^{3}', X, 168, { size: 14, color: K.p });
          tx(ctx, '(T - 2I)^{3}v_{1} = (T - 2I)^{3}v_{2} = 0', X, 190, { size: 13.5, color: C.GREY_A });
          tx(ctx, '(T - 5I)^{3}v_{3} = 0,  so q(T) = 0', X, 212, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, p.c, () => {
          tx(ctx, 'p(z) = (z - 2)^{2}(z - 5) divides q', X, 240, { size: 14, color: K.p });
          tx(ctx, 'factors z - 2, z - 5: all of degree 1', X, 262, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'versus rotation of R^{2}: p = z^{2} + 1', X, 284, { size: 13.5, color: K.bad });
        });
        fade(ctx, p.d, () => {
          tx(ctx, 'α_{1} = 2:  (T - 2I)^{3} = diag(0, 0, 27)', X, 312, { size: 13.5, color: K.T });
          tx(ctx, 'V = null(T - 2I)^{3} ⊕ U,  U = range(T - 2I)^{3}', X, 334, { size: 13, color: C.GREY_A });
          tx(ctx, 'null = span(e_{1}, e_{2}),  U = span(e_{3})', X, 356, { size: 13.5, color: K.U });
        });
        fade(ctx, p.e, () => {
          tx(ctx, 'T|_{U} = 5: min poly z - 5, dim U = 1 < 3', X, 384, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'basis of U: e_{3};  of the null space: e_{1}, e_{2}', X, 406, { size: 13, color: C.GREY_A });
          tx(ctx, 'together: e_{1}, e_{2}, e_{3}, a basis of V', X, 432, { size: 14, color: K.hi, bold: true });
        });
      });
    }, { a: 1, t: 0, R: 0, b: 0, c: 0, d: 0, e: 0 });
    const n = F.note(s, 'Every nonzero v = (w, z) ≠ (0, 0) satisfies (T − 0I)^{2} v = T^{2} v = 0, so every nonzero v is a gen eigvec for 0.');
    s.step('8A.10 For T(w, z) = (z, 0) on C<sup>2</sup>, T<sup>2</sup>(w, z) = T(z, 0) = (0, 0), so T<sup>2</sup> = 0 (T is nilpotent) and 0 is its only eigenvalue.', t => {
      t.to(L, { t: 1 }, { dur: 1.6 });
      F.say(t, n, 'Every nonzero v = (w, z) ≠ (0, 0) satisfies (T − 0I)^{2} v = T^{2} v = 0, so every nonzero v is a gen eigvec for 0.');
    });
    s.step('8A.11 (⇒) Suppose V has a basis v<sub>1</sub>, …, v<sub>n</sub> of generalized eigenvectors of T, with distinct eigenvalues λ<sub>1</sub>, …, λ<sub>m</sub> among them, and let q(z) = Π<sub>k=1</sub><sup>m</sup> (z − λ<sub>k</sub>)<sup>n</sup>.', t => {
      t.to(L, { a: 0, R: 1, b: 1 }, { dur: 1.2 });
      F.say(t, n, 'Then (T − λ_{j(r)} I)^{n} v_{r} = 0 (8.3), so q(T) = Π_{k=1}^{m} (T − λ_{k} I)^{n} kills every v_{r} and q(T) = 0.');
    });
    s.step('8A.11 (⇒) Since q(z) = prod (z − λ<sub>k</sub>)<sup>n</sup> splits into degree-1 factors over F, unique factorization and p | q (5.29) give:', t => {
      t.to(L, { c: 1 }, { dur: 1 });
      F.say(t, n, 'Every irreducible factor of p divides q, hence has degree 1 ∈ P(F).');
    });
    s.step('8A.11 (⇐) Induct on n = dim V: assume min poly p(z) = (z − α<sub>1</sub>)…(z − α<sub>d</sub>) with every α<sub>k</sub> ∈ F, so α<sub>1</sub> is an eigenvalue of T.', t => {
      t.to(L, { d: 1 }, { dur: 1.2 });
      F.say(t, n, 'Apply Theorem 8.4 to T − α_{1} I: V = null(T − α_{1} I)^{n} ⊕ U, where U = range(T − α_{1} I)^{n} is T-invariant.');
    });
    s.step('8A.11 (⇐) If U = {0}, any basis of V works; if U ≠ {0}, p(T|<sub>U</sub>) = (p(T))|<sub>U</sub> = 0, so the min poly of T|<sub>U</sub> divides p and also splits, and dim U &lt; n.', t => {
      t.to(L, { e: 1 }, { dur: 1.2 });
      F.say(t, n, 'By induction U has a gen-eigvec basis for T|_{U}, and concatenating with a basis of null(T − α_{1} I)^{n} gives one for V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 8A.12-8A.13
  (function () {
    if (!document.getElementById('s-8a12-8a13-single-eig-nilpotent-and-st-ts')) return;
    const s = new Scene('#s-8a12-8a13-single-eig-nilpotent-and-st-ts');
    F.title(s, 'Exercises 8A.12-8A.13: one eigenvalue makes T - λI nilpotent, and ST versus TS');
    // 8A.12: left, T = diag(2, 3) (two eigenvalues, the case ruled out); right, T(x, y) = (2x + y, 2y).
    const PL = plane({ x: 36, y: 92, w: 204, h: 184, xr: [-1.2, 2.2], yr: [-1.1, 2.0] });
    const PR = plane({ x: 252, y: 92, w: 204, h: 184, xr: [-0.7, 2.7], yr: [-0.9, 2.4] });
    // 8A.13: S = diag(1, 1, 0), T = shift (Te_1 = e_2, Te_2 = e_3): ST ≠ 0 = (ST)^2, TS = T, (TS)^2 ≠ 0 = (TS)^3.
    const LX = 597, LW = 34, LG = 4;
    const L = F.layer(s, (ctx, p) => {
      // ---- 8A.12
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 448, 422, { title: '8A.12  every nonzero v is a generalized eigenvector', color: K.U });
        PL.draw(ctx);
        const A = (x, y) => [PL.X(x), PL.Y(y)];
        line(ctx, PL, 1, 0, K.U, { width: 3 });
        line(ctx, PL, 0, 1, K.U, { width: 3 });
        tx(ctx, 'G(2, T)', A(2.15, -0.35)[0], A(2.15, -0.35)[1], { size: 13.5, color: K.U, align: 'right' });
        tx(ctx, 'G(3, T)', A(0.12, 1.85)[0], A(0.12, 1.85)[1], { size: 13.5, color: K.U, align: 'left' });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3.4 });
        tx(ctx, 'v_{0}', A(1, 0)[0], A(1, 0)[1] + 17, { size: 14.5, color: K.v });
        fade(ctx, p.h * (1 - p.b), () => dot(ctx, ...A(1, 0), K.hi, 9, { hollow: true }));
        fade(ctx, p.b, () => {
          vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 3.4 });
          tx(ctx, 'w', A(0, 1)[0] - 9, A(0, 1)[1], { size: 14.5, color: K.v, align: 'right' });
          seg(ctx, ...A(1, 0), ...A(1, 1), C.GREY_C, { width: 1.2, dash: [4, 3] });
          seg(ctx, ...A(0, 1), ...A(1, 1), C.GREY_C, { width: 1.2, dash: [4, 3] });
          vec(ctx, ...A(0, 0), ...A(1, 1), K.bad, { width: 3 });
          cross(ctx, ...A(1.18, 1.18), 7, K.bad);
          tx(ctx, 'v_{0} + w', A(1.3, 1.3)[0] + 4, A(1.3, 1.3)[1] - 6, { size: 14, color: K.bad, align: 'left' });
        });
        fade(ctx, 0.45 + 0.55 * p.c, () => {
          shade(ctx, PR, K.U, 0.1);
          PR.draw(ctx);
          const B = (x, y) => [PR.X(x), PR.Y(y)];
          vec(ctx, ...B(0, 0), ...B(1, 2), K.v, { width: 3 });
          vec(ctx, ...B(0, 0), ...B(2, 0), K.w, { width: 3.2 });
          bow(ctx, ...B(1.1, 1.9), ...B(2, 0.15), K.T, { bend: -18, width: 1.8, head: 8 });
          bow(ctx, ...B(1.9, -0.12), ...B(0.12, -0.12), K.T, { bend: -16, width: 1.8, head: 8 });
          dot(ctx, ...B(0, 0), K.bad, 4.5);
          tx(ctx, 'v = (1, 2)', B(1, 2)[0] + 6, B(1, 2)[1] + 4, { size: 13.5, color: K.v, align: 'left' });
          tx(ctx, '(T - 2I)v', B(1.45, 0)[0], B(0, 0)[1] - 13, { size: 13.5, color: K.w });
          tx(ctx, 'G(2, T) = R^{2}', PR.x + 6, PR.y + 12, { size: 13.5, color: K.U, align: 'left' });
        });
        tx(ctx, 'ruled out: T = diag(2, 3)', 138, 294, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'forced: T(x, y) = (2x + y, 2y)', 354, 294, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'v_{0} = (1, 0) ≠ 0 lies in G(2, T): take λ = 2', 246, 324, { size: 13.5, color: K.v });
        fade(ctx, p.b, () => {
          tx(ctx, 'w = (0, 1) in G(3, T) gives v_{0} + w = (1, 1) ≠ 0, but', 246, 350, { size: 13.5, color: C.GREY_A });
          tx(ctx, '(T - 2I)^{2}(1, 1) = (0, 1),  (T - 3I)^{2}(1, 1) = (1, 0)', 246, 374, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'v_{0} + w is in no G(ν, T): a second eigenvalue is impossible', 246, 398, { size: 13.5, color: K.bad });
        });
        fade(ctx, p.c, () => {
          tx(ctx, 'with one eigenvalue, every v is in null(T - 2I)^{2}', 246, 426, { size: 13.5, color: K.U });
          tx(ctx, '(T - 2I)(1, 2) = (2, 0),  (T - 2I)^{2} = 0: nilpotent', 246, 450, { size: 13.5, color: K.hi, bold: true });
        });
      });
      // ---- 8A.13
      fade(ctx, 0.55 + 0.45 * p.R, () => {
        panel(ctx, 480, 50, 458, 422, { title: '8A.13  ST nilpotent ⇒ TS nilpotent', color: K.T });
        tx(ctx, '(TS)^{3} =', LX - 10, 112, { size: 15, color: C.WHITE, align: 'right' });
        const lets = ['T', 'S', 'T', 'S', 'T', 'S'], bx = i => LX + i * (LW + LG);
        lets.forEach((l, i) => {
          const col = l === 'T' ? K.T : K.w;
          slots(ctx, bx(i), 96, [l], { cw: LW, ch: 32, size: 16, color: col, textColor: col });
        });
        // grouping as (TS)(TS)(TS) above, regrouped as T (ST)(ST) S below
        fade(ctx, 1 - p.g, () => [0, 2, 4].forEach(i => {
          const x1 = bx(i) + 3, x2 = bx(i + 1) + LW - 3;
          seg(ctx, x1, 88, x2, 88, C.GREY_B, { width: 1.6 }); seg(ctx, x1, 88, x1, 93, C.GREY_B, { width: 1.6 }); seg(ctx, x2, 88, x2, 93, C.GREY_B, { width: 1.6 });
        }));
        fade(ctx, p.g, () => {
          [1, 3].forEach(i => {
            const x1 = bx(i) + 3, x2 = bx(i + 1) + LW - 3;
            seg(ctx, x1, 136, x2, 136, K.hi, { width: 2 }); seg(ctx, x1, 131, x1, 136, K.hi, { width: 2 }); seg(ctx, x2, 131, x2, 136, K.hi, { width: 2 });
            tx(ctx, 'ST', (x1 + x2) / 2, 150, { size: 13.5, color: K.hi });
          });
          tx(ctx, '= T (ST)^{2} S = T 0 S = 0', 709, 176, { size: 15, color: K.hi, bold: true });
        });
        const cw = 22, ch = 20, mo = { cw, ch, size: 13.5 };
        const Z = (r, c, M) => (M[r][c] !== '0' ? K.hi : C.GREY_C);
        const mats1 = [
          ['S', M3([[1, 0, 0], [0, 1, 0], [0, 0, 0]]), K.w],
          ['T', M3([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), K.T],
          ['ST', M3([[0, 0, 0], [1, 0, 0], [0, 0, 0]]), null],
          ['(ST)^{2} = 0', M3([[0, 0, 0], [0, 0, 0], [0, 0, 0]]), null]];
        mats1.forEach(([lab, M, col], i) => {
          const x = 506 + i * 106, hl = i >= 2 ? p.d : 0;
          tx(ctx, lab, x + 33, 208, { size: 14, color: col || (hl > 0.5 ? K.hi : C.GREY_A) });
          matrix(ctx, x, 220, M, Object.assign({ color: (r, c) => (col || Z(r, c, M)) }, mo));
        });
        fade(ctx, 0.35 + 0.65 * p.e, () => {
          const mats2 = [
            ['TS', M3([[0, 0, 0], [1, 0, 0], [0, 1, 0]])],
            ['(TS)^{2} ≠ 0', M3([[0, 0, 0], [0, 0, 0], [1, 0, 0]])],
            ['(TS)^{3} = 0', M3([[0, 0, 0], [0, 0, 0], [0, 0, 0]])]];
          mats2.forEach(([lab, M], i) => {
            const x = 560 + i * 106;
            tx(ctx, lab, x + 33, 306, { size: 14, color: i === 1 ? K.bad : C.GREY_A });
            matrix(ctx, x, 318, M, Object.assign({ color: (r, c) => Z(r, c, M) }, mo));
          });
        });
        fade(ctx, p.d, () => tx(ctx, 'ST ≠ 0 and (ST)^{2} = 0: nilpotent with m = 2', 709, 408, { size: 13.5, color: C.GREY_A }));
        fade(ctx, p.e, () => {
          tx(ctx, '(TS)^{2} ≠ 0, yet (TS)^{3} = T(ST)^{2}S = 0', 709, 432, { size: 13.5, color: K.hi });
          tx(ctx, 'TS is nilpotent; here (TS)^{dim V} = (TS)^{3} = 0  (8.16)', 709, 456, { size: 13.5, color: K.s });
        });
      });
    }, { a: 1, h: 0, b: 0, c: 0, R: 0, d: 0, g: 0, e: 0 });
    const n = F.note(s, 'Claim: T has no other eigenvalue μ ≠ λ.');
    s.step('8A.12 Since dim V ≥ 1, pick v<sub>0</sub> ≠ 0: by hypothesis v<sub>0</sub> is a generalized eigenvector for some eigenvalue λ of T.', t => {
      t.to(L, { h: 1 }, { dur: 1 });
      F.say(t, n, 'Claim: T has no other eigenvalue μ ≠ λ.');
    });
    s.step('8A.12 Proof of claim: suppose w ≠ 0 were a generalized eigenvector for μ ≠ λ; by 8.12, v<sub>0</sub> and w are linearly independent, so v<sub>0</sub> + w ≠ 0.', t => {
      t.to(L, { b: 1 }, { dur: 1.2 });
      F.say(t, n, 'v_{0} + w is in G(ν, T) for some ν; ν = λ puts w ∈ G(λ, T), ν = μ puts v_{0} ∈ G(μ, T), other ν break 8.12.');
    });
    s.step('8A.12 Therefore every nonzero vector v ∈ V is a generalized eigenvector corresponding to λ.', t => {
      t.to(L, { c: 1 }, { dur: 1.2 });
      F.say(t, n, 'By 8.3, (T − λ I)^{dim V} v = 0 for all v ∈ V ⇒ (T − λ I)^{dim V} = 0, so T − λ I is nilpotent.');
    });
    s.step('8A.13 Suppose S, T ∈ L(V) and ST is nilpotent, so (ST)<sup>m</sup> = 0 for some positive integer m:', t => {
      t.to(L, { a: 0, R: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { d: 1 }, { dur: 1 });
      F.say(t, n, 'Regroup the (m + 1)-st power of TS by associativity of operator composition:');
    });
    s.step('8A.13 Compute (TS)<sup>m+1</sup> = (TS)(TS)…(TS) = T (ST)(ST)…(ST) S = T (ST)<sup>m</sup> S = T (0) S = 0:', t => {
      t.to(L, { g: 1 }, { dur: 1.2 });
      t.then(0.1);
      t.to(L, { e: 1 }, { dur: 1 });
      F.say(t, n, 'Thus (TS)^{m+1} = 0, proving TS is nilpotent (and by 8.16, in fact (TS)^{dim V} = 0).');
    });
    s.done();
  })();
})();
