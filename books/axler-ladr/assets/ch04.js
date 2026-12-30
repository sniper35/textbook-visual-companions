/* Axler, Linear Algebra Done Right 4e, ch04 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, clamp } = F;
  // Colour key of the book: vector blue, image teal, map gold, scalar green, subspace purple,
  // eigenvalue pink, polynomial orange, functional maroon, failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, f: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Visibility of something shown on steps a..b while the stage counter st runs 0, 1, 2, ...
  const win = (st, a, b) => clamp(st - a + 1) * clamp(b - st + 1);

  // The graph of f on [a, b] in plane P, clipped to the plane's box.
  function curve(ctx, P, f, a, b, color, o = {}) {
    const u = o.u ?? 1;
    if (u <= 0.001) return;
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.lineJoin = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    const n = o.n ?? 220, e = a + (b - a) * u;
    for (let i = 0; i <= n; i++) {
      const x = a + (e - a) * i / n, y = Math.max(-1e4, Math.min(1e4, f(x)));
      if (i === 0) ctx.moveTo(P.X(x), P.Y(y)); else ctx.lineTo(P.X(x), P.Y(y));
    }
    ctx.stroke();
    ctx.restore();
  }

  // A polynomial from its coefficients a_0, a_1, ..
  const poly = cs => x => cs.reduceRight((acc, c) => acc * x + c, 0);

  // A column of text lines: rows of [text, color, size, font]; returns nothing.
  function lines(ctx, x, y0, dy, rows, align = 'center') {
    rows.forEach((r, i) => { if (r) tx(ctx, r[0], x, y0 + i * dy, { color: r[1] || C.GREY_A, size: r[2] || 15, font: r[3] || 'math', align }); });
  }

  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }

  // A labelled point.
  function pt(ctx, x, y, label, color, o = {}) {
    dot(ctx, x, y, color, o.r ?? 5, o);
    if (label) tx(ctx, label, x + (o.dx ?? 10), y + (o.dy ?? 0), { size: o.size ?? 15, color: o.lc || color, align: o.align || 'left' });
  }

  // A horizontal bar of value v (scale k per unit) starting at x, with a label on its left.
  function bar(ctx, x, y, v, k, color, label, o = {}) {
    ctx.save(); ctx.globalAlpha *= 0.85; ctx.fillStyle = color; ctx.fillRect(x, y - 7, v * k, 14); ctx.restore();
    tx(ctx, label, x - 8, y, { size: o.size ?? 14.5, color, align: 'right' });
    if (o.val) tx(ctx, o.val, x + v * k + 8, y, { size: 13.5, color: C.GREY_B, font: 'sans', align: 'left' });
  }

  // ---------------------------------------------------------------- Scene 1: 4.1-4.4, Ex 4.1-4.3
  (function () {
    if (!document.getElementById('s-complex-conjugate-triangle-41-44')) return;
    const s = new Scene('#s-complex-conjugate-triangle-41-44');
    F.title(s, '4.1-4.4 and Exercises 4.1-4.3: conjugation reflects z, and z conj(z) = |z|^{2} drives the triangle inequality');
    const P = plane({ x: 44, y: 86, w: 412, h: 376, xr: [-2.4, 6.4], yr: [-2.6, 4.6], ticks: { x: [-2, -1, 1, 2, 3, 4, 5, 6], y: [-2, -1, 1, 2, 3, 4] }, xlab: 'Re', ylab: 'Im' });
    const z = [3, 2], cz = [3, -2], w = [1, 2], wz = [4, 4];
    const L = F.layer(s, (ctx, p) => {
      const st = p.st, X = P.X, Y = P.Y, O = [X(0), Y(0)];
      panel(ctx, 30, 52, 440, 422, { title: 'C as the plane R^{2}', color: K.v });
      P.draw(ctx);
      // ---- z, its parts and its modulus (steps 1-4)
      fade(ctx, win(st, 0, 3), () => {
        fade(ctx, win(st, 0, 0), () => {
          seg(ctx, X(z[0]), Y(z[1]), X(z[0]), Y(0), C.GREY_C, { width: 1.2, dash: [4, 4] });
          seg(ctx, X(0), Y(0) + 1, X(z[0]), Y(0) + 1, K.s, { width: 4 });
          seg(ctx, X(z[0]) + 1, Y(0), X(z[0]) + 1, Y(z[1]), K.s, { width: 4 });
          tx(ctx, 'Re z = 3', X(1.5), Y(0) + 32, { size: 14.5, color: K.s });
          tx(ctx, 'Im z = 2', X(z[0]) + 10, Y(1), { size: 14.5, color: K.s, align: 'left' });
        });
        vec(ctx, ...O, X(z[0]), Y(z[1]), K.v);
        tx(ctx, 'z = 3 + 2i', X(z[0]) + 10, Y(z[1]) - 12, { size: 15, color: K.v, align: 'left' });
        fade(ctx, win(st, 0, 0), () => tx(ctx, '|z| = √13', X(1.2) - 6, Y(1.2) - 14, { size: 15, color: K.s, align: 'right' }));
      });
      // ---- step 2: the conjugate
      fade(ctx, win(st, 1, 1), () => {
        const u = clamp(st);
        seg(ctx, X(z[0]), Y(z[1]), X(cz[0]), Y(cz[1]), K.w, { width: 1.3, dash: [5, 4] });
        vec(ctx, ...O, X(cz[0]), Y(cz[1]), K.w, { u });
        tx(ctx, 'conj(z) = 3 - 2i', X(cz[0]) + 10, Y(cz[1]) + 4, { size: 15, color: K.w, align: 'left' });
        vec(ctx, X(0), Y(0), X(6), Y(0), K.hi, { width: 3.2, u });
        tx(ctx, 'z + conj(z) = 6', X(5.3), Y(0) - 18, { size: 14.5, color: K.hi });
        vec(ctx, X(cz[0]) + 16, Y(cz[1]), X(z[0]) + 16, Y(z[1]), K.e, { width: 2.2, u });
        tx(ctx, 'z - conj(z) = 4i', X(z[0]) + 24, Y(-0.9), { size: 14.5, color: K.e, align: 'left' });
      });
      // ---- step 3: w, w + z and the parallelogram
      fade(ctx, win(st, 2, 2), () => {
        const u = clamp(st - 1);
        seg(ctx, X(w[0]), Y(w[1]), X(wz[0]), Y(wz[1]), C.GREY_C, { width: 1.2, dash: [4, 4] });
        seg(ctx, X(z[0]), Y(z[1]), X(wz[0]), Y(wz[1]), C.GREY_C, { width: 1.2, dash: [4, 4] });
        vec(ctx, ...O, X(w[0]), Y(w[1]), K.v, { u });
        tx(ctx, 'w = 1 + 2i', X(w[0]) - 4, Y(w[1]) - 22, { size: 15, color: K.v });
        vec(ctx, ...O, X(wz[0]), Y(wz[1]), K.w, { u, width: 3 });
        tx(ctx, 'w + z = 4 + 4i', X(wz[0]) + 8, Y(wz[1]) - 10, { size: 15, color: K.w, align: 'left' });
      });
      // ---- step 4: w = (w - z) + z
      fade(ctx, win(st, 3, 3), () => {
        const u = clamp(st - 2);
        vec(ctx, ...O, X(w[0]), Y(w[1]), K.v);
        tx(ctx, 'w', X(w[0]) - 8, Y(w[1]) - 8, { size: 15, color: K.v, align: 'right' });
        vec(ctx, X(z[0]), Y(z[1]), X(w[0]), Y(w[1]), K.bad, { u, width: 3 });
        tx(ctx, 'w - z = -2', X(2), Y(2) - 18, { size: 15, color: K.bad });
        tx(ctx, 'triangle 0, z, w', X(2.6), Y(-0.9), { size: 14, font: 'sans', color: C.GREY_B });
      });
      // ---- step 5: a functional on V = C
      fade(ctx, win(st, 4, 4), () => {
        const u = clamp(st - 3);
        vec(ctx, ...O, X(1), Y(1), K.v); tx(ctx, 'v = 1 + i', X(1) + 8, Y(1) + 14, { size: 15, color: K.v, align: 'left' });
        vec(ctx, ...O, X(-1), Y(1), K.v); tx(ctx, 'iv', X(-1) - 8, Y(1) + 10, { size: 15, color: K.v, align: 'right' });
        bow(ctx, X(1) + 6, Y(1) - 2, X(3) - 6, Y(1) - 4, K.f, { bend: -26, u, width: 2 });
        bow(ctx, X(-1) + 2, Y(1) - 8, X(-1) + 2, Y(3) + 8, K.f, { bend: -22, u, width: 2 });
        tx(ctx, 'φ', X(2), Y(1) - 34, { size: 16, color: K.f });
        tx(ctx, 'φ', X(-1) - 36, Y(2), { size: 16, color: K.f });
        fade(ctx, u, () => {
          dot(ctx, X(3), Y(1), K.f, 6); tx(ctx, 'φ(v) = 3 + i', X(3) + 10, Y(1) - 12, { size: 15, color: K.f, align: 'left' });
          dot(ctx, X(-1), Y(3), K.f, 6); tx(ctx, 'φ(iv) = -1 + 3i', X(-1) + 12, Y(3) - 22, { size: 15, color: K.f, align: 'left' });
          seg(ctx, X(3), Y(1), X(3), Y(0), C.GREY_C, { width: 1.2, dash: [4, 4] });
          seg(ctx, X(-1), Y(3), X(-1), Y(0), C.GREY_C, { width: 1.2, dash: [4, 4] });
          dot(ctx, X(3), Y(0), K.s, 6); tx(ctx, 'σ(v) = 3', X(3), Y(0) + 30, { size: 14.5, color: K.s });
          dot(ctx, X(-1), Y(0), K.s, 6); tx(ctx, 'σ(iv) = -1', X(-1) - 10, Y(0) + 30, { size: 14.5, color: K.s });
        });
      });
      // ---- right panel: the algebra of each step
      panel(ctx, 490, 52, 440, 422, { color: C.GREY_D });
      const cx = 710;
      fade(ctx, win(st, 0, 0), () => lines(ctx, cx, 92, 34, [
        ['Parts of z = 3 + 2i (4.1-4.3)', K.v, 15, 'sans'],
        ['Re z = 3,   Im z = 2', K.s, 16],
        ['Im z is the real number 2, not 2i', C.GREY_B, 14, 'sans'],
        ['|z| = sqrt(3^{2} + 2^{2}) = √13 ≈ 3.606', K.s, 16],
        null,
        ['as a real vector space, C has basis 1, i', C.GREY_A, 14.5, 'sans'],
        ['so C ≅ R^{2} and dim_{R} C = 2', K.s, 15],
        ['as a complex vector space, basis 1: dim_{C} C = 1', C.GREY_A, 14.5, 'sans']
      ]));
      fade(ctx, win(st, 1, 1), () => lines(ctx, cx, 92, 34, [
        ['Conjugate: reflect in the real axis (4.4)', K.w, 15, 'sans'],
        ['z + conj(z) = 6 = 2 Re z', K.hi, 16],
        ['z - conj(z) = 4i = 2(Im z)i', K.e, 16],
        ['z conj(z) = (3 + 2i)(3 - 2i) = 9 + 4', C.GREY_A, 16],
        ['= 13 = |z|^{2} ≥ 0', K.s, 16],
        null,
        ['z = conj(z) exactly when Im z = 0,', C.GREY_A, 14.5, 'sans'],
        ['that is, when z lies on the real axis', C.GREY_A, 14.5, 'sans']
      ]));
      fade(ctx, win(st, 2, 2), () => {
        lines(ctx, cx, 92, 32, [
          ['Triangle inequality (4.4)', K.w, 15, 'sans'],
          ['|w + z|^{2} = |w|^{2} + |z|^{2} + 2 Re(w conj(z))', C.GREY_A, 15],
          ['w conj(z) = (1 + 2i)(3 - 2i) = 7 + 4i', C.GREY_A, 15],
          ['32 = 5 + 13 + 2·7', K.s, 16],
          ['Re(w conj(z)) = 7 ≤ |w||z| = √65 ≈ 8.06', K.s, 15]
        ]);
        const k = 46;
        bar(ctx, 610, 290, Math.sqrt(32), k, K.w, '|w + z|', { val: '5.657' });
        bar(ctx, 610, 330, Math.sqrt(5), k, K.v, '|w| + |z|');
        bar(ctx, 610 + Math.sqrt(5) * k, 330, Math.sqrt(13), k, C.BLUE_E, '');
        tx(ctx, '5.842', 610 + (Math.sqrt(5) + Math.sqrt(13)) * k + 8, 330, { size: 13.5, color: C.GREY_B, font: 'sans', align: 'left' });
        seg(ctx, 610 + Math.sqrt(32) * k, 276, 610 + Math.sqrt(32) * k, 344, K.hi, { width: 1.4, dash: [3, 3] });
        tx(ctx, '|w + z|^{2} = 32 ≤ (|w| + |z|)^{2} ≈ 34.12', cx, 392, { size: 15, color: K.s });
        tx(ctx, 'equality only when w conj(z) ≥ 0', cx, 426, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, win(st, 3, 3), () => {
        lines(ctx, cx, 92, 32, [
          ['Reverse triangle inequality (Ex 4.2)', K.bad, 15, 'sans'],
          ['w = (w - z) + z, so |w| ≤ |w - z| + |z|', C.GREY_A, 15],
          ['√5 ≤ 2 + √13:  |w| - |z| ≤ |w - z|', C.GREY_A, 15],
          ['swap w and z: |z| - |w| ≤ |z - w| = |w - z|', C.GREY_A, 15]
        ]);
        const k = 46;
        bar(ctx, 640, 250, Math.sqrt(5), k, K.v, '|w|', { val: '2.236' });
        bar(ctx, 640, 285, Math.sqrt(13), k, K.v, '|z|', { val: '3.606' });
        bar(ctx, 640, 320, Math.sqrt(13) - Math.sqrt(5), k, K.s, '||w| - |z||', { val: '1.369' });
        bar(ctx, 640, 355, 2, k, K.bad, '|w - z|', { val: '2' });
        tx(ctx, '||w| - |z|| ≈ 1.369 ≤ 2 = |w - z|', cx, 404, { size: 16, color: K.s });
      });
      fade(ctx, win(st, 4, 4), () => lines(ctx, cx, 92, 34, [
        ['A complex functional from its real part (Ex 4.3)', K.f, 15, 'sans'],
        ['V = C,  φ(v) = (2 - i)v,  σ(v) = Re φ(v)', C.GREY_A, 15.5],
        ['φ(1 + i) = 3 + i,  so σ(v) = 3', K.f, 15.5],
        ['φ(iv) = iφ(v) = -1 + 3i,  so σ(iv) = -1', K.f, 15.5],
        null,
        ['Im φ(v) = -Re(iφ(v)) = -σ(iv) = 1', K.s, 16],
        ['φ(v) = σ(v) - iσ(iv) = 3 - i(-1) = 3 + i', K.hi, 16],
        ['σ alone determines φ', C.GREY_B, 14, 'sans']
      ]));
    }, { st: 0 });
    const n = F.note(s, 'C ≅ R^{2} as a 2D real vector space, while dim_{C} C = 1.');
    s.step('4.1-4.3: Caution: Im(3 + 2i) = 2 (a real number, not 2i); |3 + 2i| = √(9 + 4) = √(13).', t => {
      F.say(t, n, 'C ≅ R^{2} as a 2D real vector space, while dim_{C} C = 1.');
    });
    s.step('4.4 & Ex 4.1: z + conj(z) = 2 Re z and z − conj(z) = 2(Im z)i; z = conj(z) iff z ∈ R', t => {
      t.to(L, { st: 1 }, { dur: 1.2 });
      F.say(t, n, 'Product z · conj(z) = (a + bi)(a − bi) = a^{2} + b^{2} = |z|^{2} ≥ 0.');
    });
    s.step('4.4 Triangle inequality proof: |w + z|<sup>2</sup> = (w + z)(conj(w) + conj(z)) = |w|<sup>2</sup> + |z|<sup>2</sup> + 2 Re(w conj(z)).', t => {
      t.to(L, { st: 2 }, { dur: 1.2 });
      F.say(t, n, 'Use Re(w conj(z)) ≤ |Re(w conj(z))| ≤ |w conj(z)| = |w‖z| → |w+z|^{2} ≤ (|w| + |z|)^{2}.');
    });
    s.step('Ex 4.2 Reverse triangle inequality: write w = (w − z) + z ⇒ |w| ≤ |w − z| + |z| ⇒ |w| − |z| ≤ |w − z|.', t => {
      t.to(L, { st: 3 }, { dur: 1.2 });
      F.say(t, n, 'Swapping w and z gives |z| − |w| ≤ |z − w| = |w − z| → ‖w| − |z‖ ≤ |w − z|.');
    });
    s.step("Ex 4.3 Reconstructing complex functional φ ∈ V′ from its real part σ(v) = Re φ(v)", t => {
      t.to(L, { st: 4 }, { dur: 1.2 });
      F.say(t, n, 'Im φ(v) = −Re(i φ(v)) = −Re(φ(iv)) = −σ(iv) → φ(v) = σ(v) − i σ(iv).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 4.5-4.8, Ex 4.4-4.6
  (function () {
    if (!document.getElementById('s-zeros-linear-factors-uniqueness-45-48')) return;
    const s = new Scene('#s-zeros-linear-factors-uniqueness-45-48');
    F.title(s, '4.5-4.8 and Exercises 4.4-4.6: each zero splits off a linear factor, so degree m allows at most m zeros');
    const A = plane({ x: 48, y: 84, w: 404, h: 246, xr: [-1.8, 2.8], yr: [-2.6, 3.4], equal: false, ticks: { x: [-1, 1, 2], y: [-2, 2] }, xlab: 'x' });
    const B1 = plane({ x: 502, y: 92, w: 200, h: 220, xr: [-1.7, 1.7], yr: [-2.4, 3], equal: false, ticks: { x: [-1, 1], y: [1] } });
    const B2 = plane({ x: 718, y: 92, w: 200, h: 220, xr: [-1.7, 1.7], yr: [-2.4, 3], equal: false, ticks: { x: [-1, 1], y: [1] } });
    const B = plane({ x: 502, y: 84, w: 416, h: 246, xr: [-2.2, 1.6], yr: [-2.4, 4], equal: false, ticks: { x: [-2, -1, 1], y: [-2, 2] }, xlab: 'x' });
    const p = poly([2, -1, -2, 1]);              // x^3 - 2x^2 - x + 2 = (x - 2)(x - 1)(x + 1)
    const q = poly([-1, 0, 1]);                  // x^2 - 1
    const e = x => (x + 1) ** 3 * (x - 1);       // Ex 4.6 with n = 4, m = 2
    const L = F.layer(s, (ctx, o) => {
      const st = o.st;
      // ---- left: one polynomial and its zeros
      fade(ctx, 0.55 + 0.45 * clamp(1 - (st - 2)), () => {
        panel(ctx, 30, 52, 440, 422, { title: 'p(x) = x^{3} - 2x^{2} - x + 2', color: K.p });
        A.draw(ctx);
        const X = A.X, Y = A.Y;
        // step 3: the difference d vanishes at every sample point
        fade(ctx, win(st, 2, 4), () => {
          seg(ctx, X(-1.8), Y(0), X(2.8), Y(0), K.bad, { width: 4 });
          for (let x = -1.5; x <= 2.51; x += 0.5) dot(ctx, X(x), Y(0), K.hi, 4.5);
          tx(ctx, 'd = 0', X(-1.3), Y(0) - 16, { size: 15, color: K.bad });
        });
        curve(ctx, A, p, -1.8, 2.8, K.p, { width: 2.8 });
        tx(ctx, 'p', X(-0.9), Y(1.75) - 12, { size: 16, color: K.p, align: 'right' });
        fade(ctx, win(st, 0, 1), () => {
          curve(ctx, A, q, -1.8, 2.8, K.w, { width: 2, dash: [7, 5] });
          tx(ctx, 'q = x^{2} - 1', X(-1.72), Y(3.05), { size: 15, color: K.w, align: 'left' });
          curve(ctx, A, x => x - 2, -1.8, 2.8, K.T, { width: 1.8 });
          tx(ctx, 'x - 2', X(-0.4), Y(-2.4) + 10, { size: 15, color: K.T, align: 'left' });
          dot(ctx, X(2), Y(0), K.hi, 7);
          tx(ctx, 'λ = 2', X(2) + 6, Y(0) + 18, { size: 15, color: K.hi, align: 'left' });
        });
        fade(ctx, win(st, 1, 1), () => {
          dot(ctx, X(-1), Y(0), K.hi, 7); dot(ctx, X(1), Y(0), K.hi, 7);
          tx(ctx, '-1', X(-1) - 8, Y(0) + 18, { size: 15, color: K.hi, align: 'right' });
          tx(ctx, '1', X(1) - 8, Y(0) + 18, { size: 15, color: K.hi, align: 'right' });
        });
        fade(ctx, win(st, 2, 4), () => {
          for (const x of [-1, 1, 2]) dot(ctx, X(x), Y(0), K.p, 6.5);
        });
        const cx = 250;
        fade(ctx, win(st, 0, 0), () => lines(ctx, cx, 364, 30, [
          ['p(2) = 0, so p(x) = p(x) - p(2) = Σ a_{k}(x^{k} - 2^{k})', C.GREY_A, 14.5],
          ['x^{k} - 2^{k} = (x - 2)(x^{k-1} + .. + 2^{k-1})', K.T, 14.5],
          ['p(x) = (x - 2)(x^{2} - 1) = (x - 2)q(x),  deg q = 2', K.w, 15]
        ]));
        fade(ctx, win(st, 1, 1), () => lines(ctx, cx, 364, 30, [
          ['p(λ) = 0 forces λ = 2 or q(λ) = 0 (no zero divisors)', C.GREY_A, 14.5],
          ['q = (x - 1)(x + 1) has at most 2 zeros: ±1', K.w, 15],
          ['zeros of p: -1, 1, 2, at most 3 = deg p', K.hi, 15]
        ]));
        fade(ctx, win(st, 2, 4), () => lines(ctx, cx, 364, 30, [
          ['d = Σ(a_{k} - b_{k})x^{k} vanishes at every x ∈ F', C.GREY_A, 14.5],
          ['a nonzero d has at most deg d zeros (4.8); p hits 3', K.p, 14.5],
          ['so d = 0, and a_{k} = b_{k} for every k', K.bad, 15]
        ]));
      });
      // ---- right: degree sets that are not subspaces, and prescribed zeros
      fade(ctx, 0.55 + 0.45 * clamp(st - 2), () => {
        panel(ctx, 482, 52, 448, 422, { title: st < 3.5 ? 'Ex 4.4-4.5: leading terms cancel' : 'Ex 4.6: zeros λ_{1} = -1, λ_{2} = 1 with deg p = 4', color: st < 3.5 ? K.bad : K.p });
        fade(ctx, win(st, 0, 3), () => {
          B1.draw(ctx); B2.draw(ctx);
          curve(ctx, B1, x => x ** 3 + 1, -1.7, 1.7, K.p, { width: 2.2 });
          curve(ctx, B1, x => -(x ** 3), -1.7, 1.7, K.p, { width: 2, dash: [6, 4] });
          curve(ctx, B1, () => 1, -1.7, 1.7, K.bad, { width: 3.2, u: clamp(st - 2) });
          curve(ctx, B2, x => x * x + x, -1.7, 1.7, K.p, { width: 2.2 });
          curve(ctx, B2, x => -x * x, -1.7, 1.7, K.p, { width: 2, dash: [6, 4] });
          curve(ctx, B2, x => x, -1.7, 1.7, K.bad, { width: 3.2, u: clamp(st - 2) });
          tx(ctx, 'x^{3} + 1', B1.X(0.05), B1.Y(2.6), { size: 14, color: K.p, align: 'left' });
          tx(ctx, '-x^{3}', B1.X(0.25), B1.Y(-1.9), { size: 14, color: K.p, align: 'left' });
          fade(ctx, clamp(st - 2), () => tx(ctx, 'sum = 1', B1.X(-1.6), B1.Y(1) - 14, { size: 14, color: K.bad, align: 'left' }));
          tx(ctx, 'x^{2} + x', B2.X(-0.05), B2.Y(2.6), { size: 14, color: K.p, align: 'right' });
          tx(ctx, '-x^{2}', B2.X(0.15), B2.Y(-1.9), { size: 14, color: K.p, align: 'left' });
          fade(ctx, clamp(st - 2), () => tx(ctx, 'sum = x', B2.X(1.65), B2.Y(0.55), { size: 14, color: K.bad, align: 'right' }));
          tx(ctx, 'm = 3 shown', B1.x + B1.w / 2, B1.y + B1.h + 14, { size: 13.5, font: 'sans', color: C.GREY_B });
          tx(ctx, 'even degree 2', B2.x + B2.w / 2, B2.y + B2.h + 14, { size: 13.5, font: 'sans', color: C.GREY_B });
          lines(ctx, 706, 364, 30, [
            ['(x^{3} + 1) + (-x^{3}) = 1:  degree 0, not 3', K.p, 15],
            ['(x^{2} + x) + (-x^{2}) = x:  degree 1, odd', K.p, 15],
            ['sums leave both sets: neither is a subspace', K.bad, 14.5, 'sans']
          ]);
        });
        fade(ctx, win(st, 4, 4), () => {
          B.draw(ctx);
          curve(ctx, B, e, -2.2, 1.6, K.p, { width: 2.8, u: clamp(st - 3) });
          for (const x of [-1, 1]) dot(ctx, B.X(x), B.Y(0), K.hi, 7);
          tx(ctx, 'λ_{1} = -1 (triple)', B.X(-1) - 8, B.Y(0) + 20, { size: 15, color: K.hi, align: 'right' });
          tx(ctx, 'λ_{2} = 1', B.X(1) + 8, B.Y(0) + 20, { size: 15, color: K.hi, align: 'left' });
          lines(ctx, 706, 364, 30, [
            ['n = 4, m = 2:  p(x) = (x + 1)^{3}(x - 1)', K.p, 15],
            ['deg p = (n - m + 1) + (m - 1) = 3 + 1 = 4', K.s, 15],
            ['p(x) = 0 only at x = -1 and x = 1', K.hi, 14.5, 'sans']
          ]);
        });
      });
    }, { st: 0 });
    const n = F.note(s, 'Every z^{k} − λ^{k} factors out (z − λ) times a degree-(k-1) sum → p(z) = (z − λ) q(z), deg q = m − 1.');
    s.step('4.6-4.7: If p(λ) = 0, subtract p(λ) from p(z): p(z) = Σ<sub>k=1</sub><sup>m</sup> a<sub>k</sub> (z<sup>k</sup> − λ<sup>k</sup>).', t => {
      F.say(t, n, 'Every z^{k} − λ^{k} factors out (z − λ) times a degree-(k-1) sum → p(z) = (z − λ) q(z), deg q = m − 1.');
    });
    s.step('4.8 Induction on m: base m = 1 has unique zero −a<sub>0</sub>/a<sub>1</sub>; step peels off (z − λ) via 4.6 when p has a zero λ.', t => {
      t.to(L, { st: 1 }, { dur: 1.1 });
      F.say(t, n, 'Since q has deg m − 1 (≤ m − 1 zeros) and F has no zero divisors, p has at most m zeros.');
    });
    s.step('Coefficient uniqueness: if sum a<sub>k</sub> z<sup>k</sup> = sum b<sub>k</sub> z<sup>k</sup> for all z ∈ F (infinite field R or C), then a<sub>k</sub> = b<sub>k</sub> for every k.', t => {
      t.to(L, { st: 2 }, { dur: 1.1 });
      F.say(t, n, 'Difference has infinitely many zeros → by 4.8 it has no positive degree and is not a nonzero constant, so it is 0.');
    });
    s.step('Ex 4.4 & 4.5 Warning: {0} union {deg p = m} (m ≥ 1) and {0} union {deg p even} are not subspaces of P(F).', t => {
      t.to(L, { st: 3 }, { dur: 1.3 });
      F.say(t, n, 'Leading terms cancel: (z^{m} + 1) + (−z^{m}) = 1 (deg 0 ≠ m), and (z^{2} + z) + (−z^{2}) = z (deg 1, odd).');
    });
    s.step('Ex 4.6 Prescribed zeros λ<sub>1</sub>, …, λ<sub>m</sub> with exact degree n ≥ m', t => {
      t.to(L, { st: 4 }, { dur: 1.3 });
      F.say(t, n, 'Take p(z) = (z − λ_{1})^{n − m + 1} (z − λ_{2})…(z − λ_{m}): deg p = n and its zeros are the λ_{k}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 4.9-4.11
  (function () {
    if (!document.getElementById('s-division-algorithm-basis-49-411')) return;
    const s = new Scene('#s-division-algorithm-basis-49-411');
    F.title(s, '4.9-4.11: division with remainder p = sq + r read off from the basis 1, z, s, zs, z^{2}s of P_{4}(R)');
    const A = plane({ x: 48, y: 84, w: 404, h: 250, xr: [-1.6, 2.9], yr: [-4.2, 11.5], equal: false, ticks: { x: [-1, 1, 2], y: [5, 10] }, xlab: 'x' });
    const sF = poly([-2, -1, 1]);            // s = x^2 - x - 2 = (x - 2)(x + 1)
    const pF = poly([1, 6, 0, -3, 1]);       // p = x^4 - 3x^3 + 6x + 1
    const rF = poly([1, 2]);                 // r = 2x + 1
    const sq = x => sF(x) * (x * x - 2 * x); // s q with q = x^2 - 2x
    // columns 1, z, s, zs, z^2 s in the monomial basis; rows z^4 (top) down to z^0
    const M = [[0, 0, 0, 0, 1], [0, 0, 0, 1, -1], [0, 0, 1, -1, -2], [0, 1, -1, -2, 0], [1, 0, -2, 0, 0]];
    const cols = ['1', 'z', 's', 'zs', 'z^{2}s'], rows = ['z^{4}', 'z^{3}', 'z^{2}', 'z', '1'];
    const coords = ['1', '2', '0', '-2', '1'], pcol = [1, -3, 0, 6, 1];
    const L = F.layer(s, (ctx, o) => {
      const st = o.st, X = A.X, Y = A.Y;
      // ---- left: the graphs
      panel(ctx, 30, 52, 440, 422, { title: 'Graphs over R:  s(x) = x^{2} - x - 2', color: K.p });
      A.draw(ctx);
      curve(ctx, A, sF, -1.6, 2.9, K.v, { width: 2.4 });
      tx(ctx, 's', X(-1.45) - 8, Y(sF(-1.45)) + 2, { size: 16, color: K.v, align: 'right' });
      fade(ctx, win(st, 0, 0), () => {
        curve(ctx, A, rF, -1.6, 2.9, K.p, { width: 3.2 });
        curve(ctx, A, rF, -1.6, 2.9, K.s, { width: 1.6, dash: [6, 5] });
        tx(ctx, 'p = r = 2x + 1', X(2.1) - 8, Y(rF(2.1)) - 16, { size: 15, color: K.p, align: 'right' });
      });
      fade(ctx, win(st, 1, 4), () => {
        curve(ctx, A, pF, -1.6, 2.9, K.p, { width: 3, u: clamp(st) });
        tx(ctx, 'p', X(-1.42) + 10, Y(pF(-1.42)), { size: 16, color: K.p, align: 'left' });
      });
      fade(ctx, win(st, 3, 4), () => {
        curve(ctx, A, rF, -1.6, 2.9, K.s, { width: 2.4, u: clamp(st - 2) });
        curve(ctx, A, sq, -1.6, 2.9, K.w, { width: 2.2, dash: [7, 5], u: clamp(st - 2) });
        tx(ctx, 'r', X(-1.3) - 4, Y(rF(-1.3)) + 16, { size: 16, color: K.s, align: 'left' });
        tx(ctx, 'sq', X(0.5), Y(sq(0.5)) - 14, { size: 16, color: K.w });
      });
      fade(ctx, win(st, 4, 4), () => {
        for (const x of [-1, 2]) {
          seg(ctx, X(x), Y(0), X(x), Y(pF(x)), K.hi, { width: 1.3, dash: [3, 4] });
          dot(ctx, X(x), Y(pF(x)), K.hi, 7);
          dot(ctx, X(x), Y(0), K.v, 5.5);
        }
        tx(ctx, 'p(-1) = r(-1) = -1', X(-0.55), Y(-3.3), { size: 14.5, color: K.hi });
        tx(ctx, 'p(2) = r(2) = 5', X(1.45), Y(6.6), { size: 14.5, color: K.hi });
      });
      const lx = 250;
      fade(ctx, win(st, 0, 0), () => lines(ctx, lx, 368, 30, [
        ['m = deg s = 2,  p(x) = 2x + 1 has n = 1 < m', C.GREY_A, 15],
        ['q = 0, r = p:  p = s·0 + p with deg r = 1 < 2', K.s, 15],
        ['q ≠ 0 would force deg(sq + r) ≥ 2 > 1 = deg p', K.bad, 14.5]
      ]));
      fade(ctx, win(st, 1, 2), () => lines(ctx, lx, 368, 30, [
        ['p(x) = x^{4} - 3x^{3} + 6x + 1,  n = 4 ≥ m = 2', K.p, 15],
        ['s(x) = (x - 2)(x + 1)', K.v, 15],
        ['want p = sq + r with deg r < 2', C.GREY_A, 14.5, 'sans']
      ]));
      fade(ctx, win(st, 3, 3), () => lines(ctx, lx, 368, 30, [
        ['r(x) = 1 + 2x,  q(x) = 0 - 2x + x^{2}', K.s, 15],
        ['sq = (x^{2} - x - 2)(x^{2} - 2x)', K.w, 15],
        ['p = r + sq at every x', K.p, 14.5, 'sans']
      ]));
      fade(ctx, win(st, 4, 4), () => lines(ctx, lx, 368, 30, [
        ['where s(x) = 0, sq vanishes and p = r', K.hi, 14.5, 'sans'],
        ['any other split p = sq~ + r~ has deg q~ ≤ n - m = 2,', C.GREY_A, 14.5],
        ['so it is the same basis expansion: q~ = q, r~ = r', K.s, 14.5]
      ]));
      // ---- right: the degree-graded basis
      panel(ctx, 482, 52, 448, 422, { title: 'The list 1, z, s, zs, z^{2}s in P_{4}(R)', color: K.v });
      fade(ctx, win(st, 0, 0), () => {
        // degree bars: p (n = 1) sits below the line deg = m
        const by = 300, k = 44;
        seg(ctx, 560, by, 880, by, C.GREY_C, { width: 1.4 });
        for (let d = 0; d <= 4; d++) tx(ctx, String(d), 548, by - d * k, { size: 13.5, font: 'sans', color: C.GREY_C, align: 'right' });
        tx(ctx, 'degree', 548, by - 5 * k + 6, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'right' });
        seg(ctx, 560, by - 2 * k, 880, by - 2 * k, K.hi, { width: 1.3, dash: [6, 5] });
        tx(ctx, 'deg = m = 2', 878, by - 2 * k - 12, { size: 14, color: K.hi, align: 'right' });
        const bx = (i, d, col, lab) => {
          ctx.save(); ctx.globalAlpha *= 0.8; ctx.fillStyle = col; ctx.fillRect(575 + i * 85, by - d * k, 54, d * k); ctx.restore();
          tx(ctx, lab, 602 + i * 85, by + 18, { size: 15, color: col });
        };
        bx(0, 2, K.v, 's'); bx(1, 1, K.p, 'p'); bx(2, 1, K.s, 'r = p');
        seg(ctx, 830, by, 884, by, K.w, { width: 4 }); tx(ctx, 'q = 0', 857, by + 18, { size: 15, color: K.w });
        tx(ctx, 'remainder zone: deg < m', 720, by + 52, { size: 14, font: 'sans', color: K.s });
        tx(ctx, 'when n < m there is nothing to divide', 720, by + 82, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, win(st, 1, 4), () => {
        const x0 = 588, y0 = 112, cw = 50, ch = 32;
        cols.forEach((c, j) => tx(ctx, c, x0 + j * cw + cw / 2, y0 - 16, { size: 15, color: j < 2 ? K.s : K.v }));
        rows.forEach((r, i) => tx(ctx, r, x0 - 10, y0 + i * ch + ch / 2, { size: 14.5, color: C.GREY_B, align: 'right' }));
        const lead = (r, c) => r + c === 4;
        matrix(ctx, x0, y0, M.map(row => row.map(String)), {
          cw, ch, size: 15,
          color: (r, c) => lead(r, c) ? (st > 1.5 ? K.hi : C.WHITE) : (r + c < 4 ? C.GREY_D : C.GREY_A),
          bg: (r, c) => lead(r, c) && st > 1.5 ? K.hi : null
        });
        fade(ctx, win(st, 1, 2), () => {
          cols.forEach((c, j) => tx(ctx, 'deg ' + j, x0 + j * cw + cw / 2, y0 + 5 * ch + 18, { size: 13.5, font: 'sans', color: j < 2 ? K.s : K.v }));
        });
        fade(ctx, win(st, 3, 4), () => {
          // the column of p and the coordinates of p in the list
          tx(ctx, '=', x0 + 5 * cw + 22, y0 + 2.5 * ch, { size: 18, color: C.GREY_A });
          tx(ctx, 'p', x0 + 5 * cw + 62, y0 - 16, { size: 15, color: K.p });
          matrix(ctx, x0 + 5 * cw + 42, y0, pcol.map(v => [String(v)]), { cw: 40, ch, size: 15, color: () => K.p });
          tx(ctx, 'coordinates of p in the list', x0 + 125, y0 + 5 * ch + 62, { size: 13.5, font: 'sans', color: C.GREY_B });
          slots(ctx, x0 + 4, y0 + 5 * ch + 12, coords, { cw: cw - 8, ch: 32, gap: 8, color: j => j < 2 ? K.s : K.v, textColor: j => j < 2 ? K.s : K.v });
        });
        const cx = 706;
        fade(ctx, win(st, 1, 1), () => lines(ctx, cx, 340, 30, [
          ['m = 2 remainder slots 1, z  (degrees 0, 1)', K.s, 15],
          ['n - m + 1 = 3 multiples s, zs, z^{2}s  (2, 3, 4)', K.v, 15],
          ['n + 1 = 5 polynomials, degrees 0, 1, 2, 3, 4', C.GREY_A, 14.5, 'sans']
        ]));
        fade(ctx, win(st, 2, 2), () => lines(ctx, cx, 340, 30, [
          ['leading entries form a staircase of 1s', K.hi, 14.5, 'sans'],
          ['distinct degrees: linearly independent', C.GREY_A, 14.5, 'sans'],
          ['length 5 = dim P_{4}(R), so a basis (2.38)', K.s, 15]
        ]));
        fade(ctx, win(st, 3, 3), () => lines(ctx, cx, 368, 30, [
          ['p = (1 + 2z) + (0·s - 2·zs + 1·z^{2}s)', C.GREY_A, 15],
          ['r = 1 + 2z,   q = 0 - 2z + z^{2}', K.s, 15],
          ['p = r + s q (4.11)', K.p, 15]
        ]));
        fade(ctx, win(st, 4, 4), () => lines(ctx, cx, 368, 30, [
          ['coordinates in a basis are unique (2.28)', C.GREY_A, 14.5, 'sans'],
          ['deg r~ < m puts r~ in span(1, z)', K.s, 15],
          ['deg q~ ≤ 2 puts sq~ in span(s, zs, z^{2}s)', K.v, 15]
        ]));
      });
    }, { st: 0 });
    const n = F.note(s, 'Uniqueness when n < m: any q ≠ 0 would give deg(sq + r) = deg(sq) ≥ m > n = deg p, which is impossible.');
    s.step('4.9 Edge case n = deg p &lt; m = deg s: q = 0 and r = p satisfy p = s(0) + p with deg r = n &lt; m.', t => {
      F.say(t, n, 'Uniqueness when n < m: any q ≠ 0 would give deg(sq + r) = deg(sq) ≥ m > n = deg p, which is impossible.');
    });
    s.step('4.10 Main case n ≥ m ≥ 1: form list 1, z, …, z<sup>m−1</sup>, s, z s, …, z<sup>n−m</sup> s inside P<sub>n</sub>(F).', t => {
      t.to(L, { st: 1 }, { dur: 1.3 });
      F.say(t, n, 'Degrees of the n + 1 polynomials in this list are strictly 0, 1, …, m-1, m, m+1, …, n.');
    });
    s.step('4.10 Distinct degrees ⇒ linearly independent in P<sub>n</sub>(F), and length is n + 1 = dim P<sub>n</sub>(F)', t => {
      t.to(L, { st: 2 }, { dur: 1.0 });
      F.say(t, n, 'By Theorem 2.38, list 4.10 is a basis of P_{n}(F) without doing a single long division.');
    });
    s.step('4.11 Expand p in basis 4.10: p = (a<sub>0</sub> + ⋯ + a<sub>m−1</sub>z<sup>m−1</sup>) + (b<sub>0</sub> s + ⋯ + b<sub>n−m</sub> z<sup>n−m</sup> s).', t => {
      t.to(L, { st: 3 }, { dur: 1.3 });
      F.say(t, n, 'Group first m terms as r (deg r < m) and factor s out of the last n − m + 1 terms: p = r + s q.');
    });
    s.step('Uniqueness of q, r: any p = s q̃ + r̃ with deg r̃ &lt; m gives deg(s q̃) ≤ max(deg p, deg r̃) ≤ n.', t => {
      t.to(L, { st: 4 }, { dur: 1.1 });
      F.say(t, n, 'So deg q̃ ≤ n − m, yielding a basis expansion in 4.10; Result 2.28 forces q̃ = q and r̃ = r.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 4.12
  (function () {
    if (!document.getElementById('s-fta-minimum-modulus-proof-412')) return;
    const s = new Scene('#s-fta-minimum-modulus-proof-412');
    F.title(s, '4.12: |p| has a global minimum on C, and a k-th root β pushes |p| lower at any point where p ≠ 0');
    // p(z) = z^3 - 3z + 3 on C, as [re, im] pairs
    const mul = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    const pc = z => { const z2 = mul(z, z), z3 = mul(z2, z); return [z3[0] - 3 * z[0] + 3, z3[1] - 3 * z[1]]; };
    const mod = z => Math.hypot(z[0], z[1]);
    const A = plane({ x: 44, y: 84, w: 412, h: 292, xr: [-2.9, 2.9], yr: [-2.75, 2.75], grid: false, ticks: { x: [-2, -1, 1, 2], y: [-2, 2] }, xlab: 'Re', ylab: 'Im' });
    // the shading of |p|, computed once
    const cell = 5, heat = [];
    for (let py = A.y; py < A.y + A.h; py += cell) for (let px = A.x; px < A.x + A.w; px += cell) {
      const zx = -2.9 + (px + cell / 2 - A.x) / A.k, zy = 2.75 - (py + cell / 2 - A.y) / A.k;
      const u = Math.pow(clamp(Math.log(1 + mod(pc([zx, zy]))) / Math.log(31)), 0.8);
      const c = [Math.round(8 + 170 * u), Math.round(6 + 76 * u), Math.round(4 + 22 * u)];
      heat.push([px, py, `rgb(${c[0]},${c[1]},${c[2]})`]);
    }
    // the level set |p| = 3 = |p(0)| by marching squares
    const lev = [], nx = 116, ny = 110, fz = (x, y) => mod(pc([x, y])) - 3;
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      const x0 = -2.9 + 5.8 * i / nx, x1 = -2.9 + 5.8 * (i + 1) / nx, y0 = -2.75 + 5.5 * j / ny, y1 = -2.75 + 5.5 * (j + 1) / ny;
      const v = [fz(x0, y0), fz(x1, y0), fz(x1, y1), fz(x0, y1)], P = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], hits = [];
      for (let e = 0; e < 4; e++) {
        const a = v[e], b = v[(e + 1) % 4];
        if ((a < 0) !== (b < 0)) { const u = a / (a - b), A0 = P[e], B0 = P[(e + 1) % 4]; hits.push([A0[0] + u * (B0[0] - A0[0]), A0[1] + u * (B0[1] - A0[1])]); }
      }
      if (hits.length >= 2) lev.push([hits[0], hits[1]]);
      if (hits.length === 4) lev.push([hits[2], hits[3]]);
    }
    // min of |p| on the circle |z| = rho
    const ring = [];
    for (let i = 0; i <= 124; i++) {
      const r = 3.1 * i / 124; let m = Infinity;
      for (let k = 0; k < 720; k++) { const a = 2 * Math.PI * k / 720; m = Math.min(m, mod(pc([r * Math.cos(a), r * Math.sin(a)]))); }
      ring.push([r, m]);
    }
    const R0 = plane({ x: 500, y: 84, w: 416, h: 250, xr: [-1.1, 1.1], yr: [-0.82, 0.82], ticks: { x: [-1, 1] } });
    const R1 = plane({ x: 520, y: 92, w: 386, h: 236, xr: [0, 3.1], yr: [0, 16], equal: false, ticks: { x: [1, 2, 2.5, 3], y: [3, 6, 9, 12] }, xlab: 'ρ' });
    const R2 = plane({ x: 520, y: 92, w: 386, h: 236, xr: [-0.8, 1.15], yr: [0, 2.1], equal: false, ticks: { x: [-0.5, 0.5, 1], y: [1, 2] }, xlab: 't' });
    const b = 1 / Math.sqrt(3), c = Math.pow(3, -1.5);
    const qRe = t => 1 + 3 * t * t + t ** 3;                    // q(t), t real
    const qB = t => Math.hypot(1 - t * t, t ** 3 * c);           // |q(t beta)|, beta^3 = -i c
    const L = F.layer(s, (ctx, o) => {
      const st = o.st, X = A.X, Y = A.Y;
      // ---- left: |p| over C
      panel(ctx, 30, 52, 440, 422, { title: 'p(z) = z^{3} - 3z + 3, shaded by |p(z)|', color: K.p });
      for (const [px, py, col] of heat) { ctx.fillStyle = col; ctx.fillRect(px, py, cell + 0.5, cell + 0.5); }
      A.draw(ctx);
      fade(ctx, win(st, 1, 1), () => {
        for (const [a, d] of lev) seg(ctx, X(a[0]), Y(a[1]), X(d[0]), Y(d[1]), K.hi, { width: 1.6 });
        ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.arc(X(0), Y(0), 2.5 * A.k, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
        tx(ctx, '|z| = 2.5', X(1.55), Y(-2.25), { size: 14.5, color: K.s, align: 'left' });
        tx(ctx, '|p| = 3', X(1.0), Y(1.35), { size: 14.5, color: K.hi });
        dot(ctx, X(0), Y(0), K.hi, 5);
      });
      fade(ctx, win(st, 2, 4), () => {
        dot(ctx, X(1), Y(0), K.v, 6.5);
        tx(ctx, 'ζ = 1', X(1) + 6, Y(0) + 16, { size: 15, color: K.v, align: 'left' });
      });
      fade(ctx, win(st, 3, 4), () => {
        vec(ctx, X(1), Y(0), X(1), Y(b), K.hi, { width: 2.6, u: clamp(st - 2), head: 9 });
        tx(ctx, 'ζ + β', X(1), Y(b) - 22, { size: 15, color: K.hi });
      });
      fade(ctx, win(st, 4, 4), () => {
        dot(ctx, X(1), Y(b / 2), K.hi, 5.5);
        tx(ctx, 'ζ + β/2', X(1) - 10, Y(b / 2) + 2, { size: 14.5, color: K.hi, align: 'right' });
        for (const z of [[-2.1038, 0], [1.0519, 0.5652], [1.0519, -0.5652]]) dot(ctx, X(z[0]), Y(z[1]), K.e, 6, { hollow: true });
        tx(ctx, 'zeros', X(-2.1038), Y(0) - 18, { size: 14, color: K.e });
      });
      const lx = 250;
      fade(ctx, win(st, 0, 0), () => lines(ctx, lx, 400, 26, [
        ['dark means |p(z)| small, bright means large', C.GREY_B, 14, 'sans'],
        ['the proof needs β with β^{k} = -1/a_{k}:', C.GREY_A, 14.5, 'sans'],
        ['every complex number has a k-th root', K.s, 14.5, 'sans']
      ]));
      fade(ctx, win(st, 1, 1), () => lines(ctx, lx, 400, 26, [
        ['|z| ≥ 2.5:  |p(z)| ≥ |z|^{3} - 3|z| - 3 ≥ 5.125 > 3', C.GREY_A, 14.5],
        ['|p(0)| = 3, so the yellow set |p| ≤ 3 lies inside', K.hi, 14.5],
        ['|p| attains its minimum on the compact disk: global', K.s, 14.5, 'sans']
      ]));
      fade(ctx, win(st, 2, 2), () => lines(ctx, lx, 400, 26, [
        ['suppose the minimum were at ζ = 1, where p(1) = 1 ≠ 0', C.GREY_A, 14.5],
        ['q(z) = p(z + 1)/p(1) = 1 + 3z^{2} + z^{3}', K.p, 15],
        ['then |q| would have its global minimum 1 at z = 0', C.GREY_B, 14, 'sans']
      ]));
      fade(ctx, win(st, 3, 3), () => lines(ctx, lx, 400, 26, [
        ['lowest term a_{2}z^{2} = 3z^{2}:  k = 2', K.p, 15],
        ['β^{2} = -1/3 gives β = i/√3 ≈ 0.577i', K.hi, 15],
        ['moving from ζ along β, |p| falls', C.GREY_B, 14, 'sans']
      ]));
      fade(ctx, win(st, 4, 4), () => lines(ctx, lx, 400, 26, [
        ['|p(1 + β/2)| = |p(1)| |q(β/2)| ≈ 0.750 < 1 = |p(1)|', K.hi, 14.5],
        ['so ζ = 1 is no minimum; the minimum is at a zero', C.GREY_A, 14.5, 'sans'],
        ['zeros: -2.104 and 1.052 ± 0.565i', K.e, 15]
      ]));
      // ---- right: roots, coercivity, the descent
      panel(ctx, 482, 52, 448, 422, { color: C.GREY_D });
      const rx = 706;
      fade(ctx, win(st, 0, 0), () => {
        tx(ctx, 'De Moivre: square roots of w = -1/3', rx, 72, { size: 14.5, font: 'sans', color: K.s, bold: true });
        R0.draw(ctx);
        ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.arc(R0.X(0), R0.Y(0), b * R0.k, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
        vec(ctx, R0.X(0), R0.Y(0), R0.X(-1 / 3), R0.Y(0), K.p, { width: 2.6 });
        tx(ctx, 'w = -1/3', R0.X(-0.62), R0.Y(0) - 14, { size: 15, color: K.p, align: 'right' });
        vec(ctx, R0.X(0), R0.Y(0), R0.X(0), R0.Y(b), K.hi, { width: 2.6 });
        tx(ctx, 'β = i/√3', R0.X(0) + 10, R0.Y(b) - 10, { size: 15, color: K.hi, align: 'left' });
        dot(ctx, R0.X(0), R0.Y(-b), K.hi, 5, { hollow: true });
        tx(ctx, '-β', R0.X(0) + 10, R0.Y(-b) + 4, { size: 15, color: K.hi, align: 'left' });
        ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.arc(R0.X(0), R0.Y(0), 26, 0, -Math.PI, true); ctx.stroke(); ctx.restore();
        ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(R0.X(0), R0.Y(0), 40, 0, -Math.PI / 2, true); ctx.stroke(); ctx.restore();
        tx(ctx, 'θ = π', R0.X(-0.25), R0.Y(0.3), { size: 14.5, color: K.s });
        tx(ctx, 'θ/2', R0.X(0.27), R0.Y(0.27), { size: 14.5, color: K.hi });
        lines(ctx, rx, 372, 28, [
          ['w = (1/3)(cos π + i sin π)', K.p, 15],
          ['β = (1/3)^{1/2}(cos(π/2) + i sin(π/2)) = i/√3', K.hi, 15],
          ['β^{2} = (1/3)(cos π + i sin π) = w', K.s, 15]
        ]);
      });
      fade(ctx, win(st, 1, 1), () => {
        tx(ctx, 'Smallest |p(z)| on the circle |z| = ρ', rx, 72, { size: 14.5, font: 'sans', color: K.p, bold: true });
        R1.draw(ctx);
        seg(ctx, R1.X(0), R1.Y(3), R1.X(3.1), R1.Y(3), K.hi, { width: 1.4, dash: [6, 4] });
        tx(ctx, '|p(0)| = 3', R1.X(0.1), R1.Y(3) - 12, { size: 14, color: K.hi, align: 'left' });
        seg(ctx, R1.X(2.5), R1.Y(0), R1.X(2.5), R1.Y(16), K.s, { width: 1.4, dash: [4, 4] });
        ctx.save(); ctx.beginPath(); ctx.rect(R1.x, R1.y, R1.w, R1.h); ctx.clip();
        ctx.strokeStyle = K.p; ctx.lineWidth = 2.6; ctx.beginPath();
        ring.forEach(([r, m], i) => { const fn = i ? 'lineTo' : 'moveTo'; ctx[fn](R1.X(r), R1.Y(m)); });
        ctx.stroke(); ctx.restore();
        lines(ctx, rx, 372, 28, [
          ['|p(z)|/|z|^{3} → |c_{3}| = 1 as |z| → ∞', C.GREY_A, 15],
          ['dips to 0 at ρ ≈ 1.194 and ρ ≈ 2.104 (the zeros)', K.p, 14.5],
          ['for ρ ≥ 2.5 the curve stays above 3', K.s, 14.5, 'sans']
        ]);
      });
      fade(ctx, win(st, 2, 4), () => {
        tx(ctx, 'Along a direction: |q(t)| and |q(tβ)|', rx, 72, { size: 14.5, font: 'sans', color: K.p, bold: true });
        R2.draw(ctx);
        seg(ctx, R2.X(-0.8), R2.Y(1), R2.X(1.15), R2.Y(1), C.GREY_B, { width: 1.3, dash: [6, 4] });
        curve(ctx, R2, qRe, -0.8, 1.15, K.v, { width: 2.6 });
        tx(ctx, '|q(t)|, t real', R2.X(0.62), R2.Y(1.85), { size: 14.5, color: K.v, align: 'left' });
        fade(ctx, win(st, 3, 4), () => {
          curve(ctx, R2, t => 1 - t * t + c * t ** 3, 0, 1.15, C.GREY_B, { width: 1.8, dash: [5, 4], u: clamp(st - 2) });
          curve(ctx, R2, qB, 0, 1.15, K.hi, { width: 2.8, u: clamp(st - 2) });
          tx(ctx, '|q(tβ)|', R2.X(0.62), R2.Y(0.22), { size: 14.5, color: K.hi, align: 'left' });
          tx(ctx, 'dashed: 1 - t^{2} + ct^{3}', R2.X(1.12), R2.Y(1.14), { size: 14, color: C.GREY_B, align: 'right' });
        });
        fade(ctx, win(st, 4, 4), () => {
          seg(ctx, R2.X(0.5), R2.Y(0), R2.X(0.5), R2.Y(0.875), K.s, { width: 1.3, dash: [3, 3] });
          dot(ctx, R2.X(0.5), R2.Y(qB(0.5)), K.hi, 6.5);
          dot(ctx, R2.X(0.5), R2.Y(0.875), K.s, 5.5);
          tx(ctx, '0.875', R2.X(0.5) + 9, R2.Y(0.875) - 8, { size: 14, color: K.s, align: 'left' });
          tx(ctx, '0.750', R2.X(0.5) - 8, R2.Y(qB(0.5)) + 6, { size: 14, color: K.hi, align: 'right' });
        });
        fade(ctx, win(st, 2, 2), () => lines(ctx, rx, 372, 28, [
          ['q(t) = 1 + 3t^{2} + t^{3} ≥ 1 for real t near 0', K.v, 15],
          ['along R, z = 0 looks like a minimum of |q|', C.GREY_A, 14.5, 'sans'],
          ['a_{2} = 3 is the first nonzero coefficient after 1', K.p, 14.5]
        ]));
        fade(ctx, win(st, 3, 3), () => lines(ctx, rx, 372, 28, [
          ['q(tβ) = 1 + 3(tβ)^{2} + (tβ)^{3} = 1 - t^{2} + t^{3}β^{3}', C.GREY_A, 14.5],
          ['c = |β^{3}| = 3^{-3/2} ≈ 0.192, independent of t', K.s, 14.5],
          ['|q(tβ)| ≤ 1 - t^{2} + ct^{3} for 0 < t < 1', K.hi, 15]
        ]));
        fade(ctx, win(st, 4, 4), () => lines(ctx, rx, 372, 28, [
          ['t = min(1/2, 1/(2c)) = 1/2 since c < 1', C.GREY_A, 14.5],
          ['|q(β/2)| ≈ 0.750 ≤ 0.774 ≤ 0.875 = 1 - t^{2}/2', K.hi, 15],
          ['|q(tβ)| < 1 = |q(0)|: contradiction, so p(ζ) = 0', K.bad, 14.5]
        ]));
      });
    }, { st: 0 });
    const n = F.note(s, 'Satisfies β^{k} = w, so every complex number (specifically −1/a_{k}) has a k-th root.');
    s.step('4.12 Polar k-th roots via De Moivre: for w = r(cos θ + i sin θ), β = r<sup>1/k</sup>(cos(θ/k) + i sin(θ/k)).', t => {
      F.say(t, n, 'Satisfies β^{k} = w, so every complex number (specifically −1/a_{k}) has a k-th root.');
    });
    s.step('4.12 Coercivity: for deg p = m ≥ 1 with lead c<sub>m</sub> z<sup>m</sup>, |p(z)| → ∞ as |z| → ∞', t => {
      t.to(L, { st: 1 }, { dur: 1.2 });
      F.say(t, n, 'Outside a large closed disk |z| ≤ R, |p(z)| > |p(0)|; on compact |z| ≤ R, |p| attains a global minimum.');
    });
    s.step('4.12 Suppose for contradiction p(ζ) ≠ 0; define q(z) = p(z + ζ) / p(ζ)', t => {
      t.to(L, { st: 2 }, { dur: 1.2 });
      F.say(t, n, 'Then |q(z)| has global minimum |q(0)| = 1 at z = 0; let a_{k} z^{k} (k ≥ 1) be the lowest nonconstant term of q.');
    });
    s.step('4.12 Choose β ∈ C with β<sup>k</sup> = −1 / a<sub>k</sub> (so a<sub>k</sub> (t β)<sup>k</sup> = −t<sup>k</sup> cancels part of the constant term 1).', t => {
      t.to(L, { st: 3 }, { dur: 1.3 });
      F.say(t, n, 'Triangle inequality bounds the higher terms of q(t β) by t^{k+1} c for 0 < t < 1, with c independent of t.');
    });
    s.step('4.12 For t = min(1/2, 1/(2c)) in (0, 1): |q(t β)| ≤ |1 − t<sup>k</sup>| + t<sup>k+1</sup> c ≤ 1 − t<sup>k</sup>/2 &lt; 1', t => {
      t.to(L, { st: 4 }, { dur: 1.2 });
      F.say(t, n, 'Contradicts global minimum 1 of |q| → p(ζ) must equal 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 4.13, p. 126, Ex 4.8
  (function () {
    if (!document.getElementById('s-fta-complex-factorization-413')) return;
    const s = new Scene('#s-fta-complex-factorization-413');
    F.title(s, '4.13 and Exercise 4.8: over C every p splits into linear factors, and repeated zeros are shared with p\'');
    const A = plane({ x: 44, y: 84, w: 412, h: 200, xr: [-1.6, 3], yr: [-1.45, 1.45], ticks: { x: [-1, 1, 2] }, xlab: 'Re', ylab: 'Im' });
    const Q = plane({ x: 520, y: 84, w: 392, h: 250, xr: [-2.3, 6.1], yr: [-5.6, 5.6], equal: false, grid: false, ticks: { x: [-2, 2, 4, 6] }, xlab: 'x' });
    const D = plane({ x: 520, y: 84, w: 392, h: 250, xr: [-1.6, 2.6], yr: [-2.6, 3.2], equal: false, ticks: { x: [-1, 1, 2], y: [-2, 2] }, xlab: 'x' });
    const quint = poly([-7, 4, 17, -6, -5, 1]), sq = y => Math.asinh(y / 4);
    const zq = [-1.87278, -0.73723, 0.62442, 1.47289, 5.51270];
    const dbl = poly([1, -1, -1, 1]), dbl1 = poly([-1, -2, 3]);       // (x - 1)^2 (x + 1) and its derivative
    const tri = poly([2, -1, -2, 1]);                                   // (x + 1)(x - 1)(x - 2)
    const L = F.layer(s, (ctx, o) => {
      const st = o.st, X = A.X, Y = A.Y;
      // ---- left: the factorization over C
      fade(ctx, 0.55 + 0.45 * clamp(2 - st), () => {
        panel(ctx, 30, 52, 440, 422, { title: 'p(z) = 2z^{3} - 4z^{2} + 2z - 4 over C', color: K.p });
        A.draw(ctx);
        const zs = [[2, 0, '2'], [0, 1, 'i'], [0, -1, '-i']];
        zs.forEach(([a, b, lab], i) => {
          dot(ctx, X(a), Y(b), K.e, 7);
          tx(ctx, 'λ_{' + (i + 1) + '} = ' + lab, X(a) + 12, Y(b) + (b === 0 ? 18 : 0), { size: 15, color: K.e, align: 'left' });
        });
        fade(ctx, win(st, 0, 0), () => {
          const rows = [
            ['4.12 gives a zero λ_{1} = 2:', C.GREY_B, 14, 'sans'],
            ['p(z) = (z - 2)(2z^{2} + 2)', K.p, 15.5],
            ['2z^{2} + 2 has the zero i:  = (z - 2)(z - i)(2z + 2i)', K.p, 15],
            ['p(z) = 2(z - 2)(z - i)(z + i),  c = 2', K.hi, 16]
          ];
          lines(ctx, 250, 334, 34, rows);
        });
        fade(ctx, win(st, 1, 4), () => {
          const x0 = 150, cw = 76, gap = 14;
          tx(ctx, 'λ:', x0 - 30, 322, { size: 15, color: K.e, align: 'right' });
          tx(ctx, '2·', x0 - 6, 322, { size: 16, color: K.hi, align: 'right' });
          slots(ctx, x0, 305, ['z - 2', 'z - i', 'z + i'], { cw, ch: 34, gap, color: K.e, textColor: K.e, size: 15 });
          tx(ctx, 'τ:', x0 - 30, 397, { size: 15, color: K.w, align: 'right' });
          tx(ctx, '2·', x0 - 6, 397, { size: 16, color: K.hi, align: 'right' });
          slots(ctx, x0, 380, ['z + i', 'z - 2', 'z - i'], { cw, ch: 34, gap, color: K.w, textColor: K.w, size: 15 });
          const cxs = i => x0 + i * (cw + gap) + cw / 2, u = clamp(st);
          [[0, 1], [1, 2], [2, 0]].forEach(([i, j]) => vec(ctx, cxs(i), 341, cxs(j), 378, i === 0 ? K.hi : C.GREY_B, { width: i === 0 ? 2.4 : 1.6, head: 8, u }));
          tx(ctx, 'z = λ_{1} = 2 makes the top row 0, so some τ_{j} = 2', 250, 436, { size: 14.5, color: K.hi });
          tx(ctx, 'cancel (z - 2) and repeat: same factors, new order', 250, 460, { size: 14, font: 'sans', color: C.GREY_B });
        });
      });
      // ---- right: real graphs
      fade(ctx, 0.55 + 0.45 * clamp(st - 1), () => {
        panel(ctx, 482, 52, 448, 422, { color: st < 2.5 ? K.p : st < 3.5 ? K.bad : K.s,
          title: st < 2.5 ? 'p. 126: x^{5} - 5x^{4} - 6x^{3} + 17x^{2} + 4x - 7' : st < 3.5 ? 'Ex 4.8: p = (x - 1)^{2}(x + 1)' : 'Ex 4.8: p = (x + 1)(x - 1)(x - 2)' });
        const rx = 706;
        fade(ctx, win(st, 0, 2), () => {
          Q.draw(ctx);
          for (const v of [-100, -10, 10, 100]) {
            seg(ctx, Q.X(0) - 4, Q.Y(sq(v)), Q.X(0) + 4, Q.Y(sq(v)), C.GREY_C, { width: 1.2 });
            tx(ctx, String(v), Q.X(0) - 8, Q.Y(sq(v)), { size: 12.5, font: 'sans', color: C.GREY_C, align: 'right' });
          }
          curve(ctx, Q, x => sq(quint(x)), -2.3, 6.1, K.p, { width: 2.6, n: 400 });
          zq.forEach(x => {
            seg(ctx, Q.X(x), Q.Y(0), Q.X(x), Q.Y(-4.75), K.e, { width: 1, dash: [3, 4] });
            dot(ctx, Q.X(x), Q.Y(0), K.e, 6);
            tx(ctx, x.toFixed(2), Q.X(x), Q.Y(-5.1), { size: 13.5, color: K.e });
          });
          tx(ctx, 'vertical axis on an asinh scale', Q.x + Q.w, Q.y + Q.h + 8, { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
          lines(ctx, rx, 372, 28, [
            ['five real zeros, found as companion-matrix eigenvalues', C.GREY_A, 14, 'sans'],
            ['p = (x + 1.87)(x + 0.74)(x - 0.62)(x - 1.47)(x - 5.51)', K.p, 14.5],
            ['no formula in radicals exists for degree ≥ 5', C.GREY_B, 14, 'sans']
          ]);
        });
        fade(ctx, win(st, 3, 3), () => {
          D.draw(ctx);
          curve(ctx, D, dbl1, -1.6, 2.6, K.w, { width: 2, dash: [7, 5] });
          curve(ctx, D, dbl, -1.6, 2.6, K.p, { width: 2.8 });
          seg(ctx, D.X(0.4), D.Y(0), D.X(1.6), D.Y(0), K.T, { width: 3 });
          dot(ctx, D.X(1), D.Y(0), K.hi, 7);
          dot(ctx, D.X(-1), D.Y(0), K.e, 6);
          tx(ctx, 'p', D.X(2.1) + 6, D.Y(2.9), { size: 16, color: K.p, align: 'left' });
          tx(ctx, "p'", D.X(-0.95) - 8, D.Y(2.9), { size: 16, color: K.w, align: 'right' });
          tx(ctx, 'λ = 1', D.X(1) + 8, D.Y(0) + 20, { size: 15, color: K.hi, align: 'left' });
          lines(ctx, rx, 372, 28, [
            ["p'(x) = 2(x - 1)(x + 1) + (x - 1)^{2} = (x - 1)(3x + 1)", C.GREY_A, 14.5],
            ["p'(1) = 0: the graph touches the axis with slope 0", K.hi, 14.5],
            ["a repeated zero of p is also a zero of p'", K.bad, 14.5, 'sans']
          ]);
        });
        fade(ctx, win(st, 4, 4), () => {
          D.draw(ctx);
          curve(ctx, D, tri, -1.6, 2.6, K.p, { width: 2.8, u: clamp(st - 3) });
          [[-1, 6], [1, -2], [2, 3]].forEach(([x, m]) => {
            const sx = D.w / 4.2, sy = D.h / 5.8, h = 40 / Math.hypot(sx, sy * m);
            seg(ctx, D.X(x - h), D.Y(-m * h), D.X(x + h), D.Y(m * h), K.s, { width: 3 });
            dot(ctx, D.X(x), D.Y(0), K.e, 6);
            const ex = m > 0 ? x + h : x - h, ey = Math.abs(m) * h;
            tx(ctx, String(m), D.X(ex) + (m > 0 ? 8 : -8), D.Y(ey) - 6, { size: 15, color: K.s, align: m > 0 ? 'left' : 'right' });
          });
          lines(ctx, rx, 372, 28, [
            ["p'(λ_{k}) = c ∏_{j ≠ k} (λ_{k} - λ_{j})", C.GREY_A, 15],
            ['(-2)(-3) = 6,  (2)(-1) = -2,  (3)(1) = 3', K.s, 15],
            ["distinct zeros: p and p' share no zero", K.s, 14.5, 'sans']
          ]);
        });
      });
    }, { st: 0 });
    const n = F.note(s, 'Lead scalar c is uniquely the z^{m} coefficient of p.');
    s.step('4.13 Existence by induction: 4.12 gives zero λ<sub>1</sub>, 4.6 splits p(z) = (z − λ<sub>1</sub>) q(z), and induction factors q.', t => {
      F.say(t, n, 'Lead scalar c is uniquely the z^{m} coefficient of p.');
    });
    s.step('4.13 Uniqueness: if prod(z − λ<sub>j</sub>) = prod(z − τ<sub>j</sub>), plugging in z = λ<sub>1</sub> forces λ<sub>1</sub> = τ<sub>j</sub> for some j.', t => {
      t.to(L, { st: 1 }, { dur: 1.2 });
      F.say(t, n, 'Cancel (z − λ_{1}) for all z ≠ λ_{1}; difference has infinitely many zeros, so the remaining products agree.');
    });
    s.step('Book p. 126 Abel-Ruffini note: no radical formula solves general degree ≥ 5 polynomials', t => {
      t.to(L, { st: 2 }, { dur: 1.2 });
      F.say(t, n, 'Re-measured via companion matrix: zeros of x^{5}-5x^{4}-6x^{3}+17x^{2}+4x-7 are about −1.87, −0.74, 0.62, 1.47, 5.51.');
    });
    s.step('Ex 4.8 Double-zero test: write p(z) = (z − λ)<sup>2</sup> q(z) when λ is a repeated zero of p.', t => {
      t.to(L, { st: 3 }, { dur: 1.2 });
      F.say(t, n, "Product rule: p′(z) = 2(z − λ)q(z) + (z − λ)^{2} q′(z) ⇒ p′(λ) = 0, a zero shared with p.");
    });
    s.step("Ex 4.8 Converse: if λ<sub>1</sub>, …, λ<sub>m</sub> are distinct, p′(λ<sub>k</sub>) = c Π<sub>j ≠ k</sub> (λ<sub>k</sub> − λ<sub>j</sub>) ≠ 0.", t => {
      t.to(L, { st: 4 }, { dur: 1.3 });
      F.say(t, n, "So p has m distinct zeros in C iff p and p′ have zero common roots.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 6: 4.14-4.15, Ex 4.11-4.12
  (function () {
    if (!document.getElementById('s-real-conjugate-pairs-quadratic-414-415')) return;
    const s = new Scene('#s-real-conjugate-pairs-quadratic-414-415');
    F.title(s, '4.14-4.15 and Ex 4.11-4.12: real coefficients pair each zero λ with conj(λ), giving a real quadratic');
    const A = plane({ x: 44, y: 84, w: 412, h: 236, xr: [-2.4, 2.8], yr: [-2.5, 2.5], ticks: { x: [-2, -1, 1, 2], y: [-2, -1, 1, 2] }, xlab: 'Re', ylab: 'Im' });
    const G1 = plane({ x: 516, y: 84, w: 396, h: 236, xr: [-1.8, 2], yr: [-7, 15], equal: false, grid: false, ticks: { x: [-1, 1], y: [-5, 5, 10] }, xlab: 'x' });
    const G2 = plane({ x: 516, y: 84, w: 396, h: 236, xr: [-2, 4], yr: [-5, 10], equal: false, ticks: { x: [-1, 1, 3], y: [-4, 4, 8] }, xlab: 'x' });
    const G4 = plane({ x: 516, y: 84, w: 396, h: 236, xr: [-2.5, 1.3], yr: [-0.8, 7], equal: false, ticks: { x: [-2, -1, 1], y: [1, 2, 4, 6] }, xlab: 'x' });
    const p = poly([5, 3, -1, 1]);                  // x^3 - x^2 + 3x + 5 = (x + 1)(x^2 - 2x + 5)
    const pa = poly([5, -2, 1]), pb = poly([-3, -2, 1]);
    const qx = x => (x + 1) ** 2 * (x * x + 1);     // |p(x)|^2 for p(z) = z^2 + (1 + i)z + i
    // the products a_j conj(a_r) for a = (i, 1 + i, 1)
    const grid = [['1', '1 + i', 'i'], ['1 - i', '2', '1 + i'], ['-i', '1 - i', '1']];
    const kc = [K.v, K.w, K.T, K.s, K.e];
    const L = F.layer(s, (ctx, o) => {
      const st = o.st, X = A.X, Y = A.Y;
      // ---- left: zeros in C, mirrored by conjugation
      panel(ctx, 30, 52, 440, 422, { title: st < 2.5 ? 'Zeros in C of p(x) = x^{3} - x^{2} + 3x + 5' : 'Zeros of p(z) = (z + 1)(z + i) and of p~', color: K.p });
      A.draw(ctx);
      fade(ctx, win(st, 0, 2), () => {
        const lam = [1, 2];
        fade(ctx, win(st, 2, 2), () => {
          seg(ctx, X(1), Y(2), X(1), Y(-2), K.s, { width: 1.3, dash: [3, 4] });
          vec(ctx, X(0), Y(0), X(1), Y(2), K.v, { width: 2, head: 8 });
          tx(ctx, 'Re λ = 1', X(1) + 8, Y(0) - 12, { size: 14.5, color: K.s, align: 'left' });
          tx(ctx, '|λ| = √5', X(-0.12), Y(1.15), { size: 14.5, color: K.v, align: 'right' });
        });
        seg(ctx, X(lam[0]), Y(lam[1]), X(lam[0]), Y(-lam[1]), K.w, { width: 1.3, dash: [6, 5] });
        dot(ctx, X(lam[0]), Y(lam[1]), K.e, 7.5);
        tx(ctx, 'λ = 1 + 2i', X(1) + 12, Y(2) - 4, { size: 15, color: K.e, align: 'left' });
        dot(ctx, X(1), Y(-2), K.e, 7.5);
        tx(ctx, 'conj(λ) = 1 - 2i', X(1) + 12, Y(-2) + 4, { size: 15, color: K.e, align: 'left' });
        dot(ctx, X(-1), Y(0), K.e, 7.5);
        tx(ctx, '-1', X(-1) - 4, Y(0) - 16, { size: 15, color: K.e });
      });
      fade(ctx, win(st, 3, 4), () => {
        seg(ctx, X(0), Y(-1), X(0), Y(1), K.w, { width: 1.3, dash: [6, 5] });
        dot(ctx, X(-1), Y(0), K.hi, 8);
        dot(ctx, X(0), Y(-1), K.p, 7.5); tx(ctx, '-i', X(0) + 10, Y(-1) + 4, { size: 15, color: K.p, align: 'left' });
        dot(ctx, X(0), Y(1), K.f, 7.5); tx(ctx, 'i', X(0) + 10, Y(1) - 4, { size: 15, color: K.f, align: 'left' });
        tx(ctx, '-1 (both)', X(-1) - 4, Y(0) - 18, { size: 15, color: K.hi });
        tx(ctx, 'zeros of p', X(-2.3), Y(-1.9), { size: 14.5, color: K.p, align: 'left' });
        tx(ctx, 'zeros of p~', X(-2.3), Y(1.9), { size: 14.5, color: K.f, align: 'left' });
      });
      const lx = 250;
      fade(ctx, win(st, 0, 0), () => lines(ctx, lx, 354, 30, [
        ['real coefficients: conj(a_{k}) = a_{k}', C.GREY_A, 15],
        ['conj(p(λ)) = Σ a_{k} conj(λ)^{k} = p(conj(λ))', K.w, 15],
        ['p(1 + 2i) = 0, so p(1 - 2i) = conj(0) = 0', K.e, 15],
        ['the zeros sit symmetrically about the real axis', C.GREY_B, 14, 'sans']
      ]));
      fade(ctx, win(st, 1, 1), () => lines(ctx, lx, 354, 30, [
        ['x^{2} - 2x + 5 has zeros 1 ± 2i, not in R', C.GREY_A, 15],
        ['x^{2} - 2x - 3 = (x + 1)(x - 3) has zeros -1, 3', C.GREY_A, 15],
        ['same b = -2, different c:  b^{2} < 4c  versus  b^{2} ≥ 4c', K.s, 14.5]
      ]));
      fade(ctx, win(st, 2, 2), () => lines(ctx, lx, 354, 30, [
        ['(x - λ)(x - conj(λ)) = x^{2} - 2(Re λ)x + |λ|^{2}', C.GREY_A, 15],
        ['= x^{2} - 2x + 5', K.p, 16],
        ['b^{2} - 4c = 4 - 20 = -16 = -4(Im λ)^{2} < 0', K.bad, 15]
      ]));
      fade(ctx, win(st, 3, 4), () => lines(ctx, lx, 354, 30, [
        ['p(z) = z^{2} + (1 + i)z + i = (z + 1)(z + i)', K.p, 15],
        ['p~(z) = z^{2} + (1 - i)z - i = conj(p(conj(z)))', K.f, 15],
        ['z ↦ conj(p(z)) is not a polynomial;', C.GREY_B, 14, 'sans'],
        ['p~ is, and its zeros are the conjugates of those of p', C.GREY_B, 14, 'sans']
      ]));
      // ---- right: real graphs and the coefficient grid
      panel(ctx, 482, 52, 448, 422, { color: C.GREY_D });
      const rx = 714;
      fade(ctx, win(st, 0, 0), () => {
        tx(ctx, 'Over R only one zero shows', rx, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        G1.draw(ctx);
        curve(ctx, G1, p, -1.8, 2, K.p, { width: 2.8 });
        dot(ctx, G1.X(-1), G1.Y(0), K.e, 7);
        tx(ctx, '-1', G1.X(-1) - 8, G1.Y(0) - 14, { size: 15, color: K.e, align: 'right' });
        tx(ctx, 'p', G1.X(1.85) - 8, G1.Y(p(1.85)), { size: 16, color: K.p, align: 'right' });
        lines(ctx, rx, 354, 30, [
          ['p(x) = (x + 1)(x^{2} - 2x + 5)', K.p, 15.5],
          ['the pair 1 ± 2i is invisible on the real line', C.GREY_B, 14, 'sans']
        ]);
      });
      fade(ctx, win(st, 1, 2), () => {
        tx(ctx, st < 1.5 ? 'Completing the square (4.15)' : 'One conjugate pair, one quadratic', rx, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        G2.draw(ctx);
        curve(ctx, G2, pa, -2, 4, K.p, { width: 2.8 });
        fade(ctx, win(st, 1, 1), () => {
          curve(ctx, G2, pb, -2, 4, K.T, { width: 2.4 });
          dot(ctx, G2.X(-1), G2.Y(0), K.hi, 6.5); dot(ctx, G2.X(3), G2.Y(0), K.hi, 6.5);
          tx(ctx, 'x^{2} - 2x - 3', G2.X(3.9), G2.Y(5.4), { size: 14.5, color: K.T, align: 'right' });
          seg(ctx, G2.X(1), G2.Y(-4), G2.X(1), G2.Y(4), C.GREY_C, { width: 1.2, dash: [3, 4] });
        });
        tx(ctx, 'x^{2} - 2x + 5', G2.X(1), G2.Y(7.6), { size: 14.5, color: K.p });
        dot(ctx, G2.X(1), G2.Y(4), K.s, 6.5);
        fade(ctx, win(st, 2, 2), () => tx(ctx, '(Re λ, (Im λ)^{2}) = (1, 4)', G2.X(1) + 10, G2.Y(4) + 18, { size: 14.5, color: K.s, align: 'left' }));
        fade(ctx, win(st, 1, 1), () => {
          tx(ctx, 'min 4 > 0', G2.X(1) + 10, G2.Y(4) + 16, { size: 14.5, color: K.s, align: 'left' });
          tx(ctx, 'min -4', G2.X(1) + 10, G2.Y(-4) + 14, { size: 14.5, color: K.T, align: 'left' });
          lines(ctx, rx, 354, 30, [
            ['x^{2} + bx + c = (x + b/2)^{2} + (c - b^{2}/4)', C.GREY_A, 15],
            ['c - b^{2}/4 = 5 - 1 = 4 > 0: no real zero', K.p, 15],
            ['c - b^{2}/4 = -3 - 1 = -4: zeros 1 ± √4 = -1, 3', K.T, 15]
          ]);
        });
        fade(ctx, win(st, 2, 2), () => lines(ctx, rx, 354, 30, [
          ['the vertex sits at x = Re λ', K.s, 14.5, 'sans'],
          ['with height c - b^{2}/4 = (Im λ)^{2} = 4', K.s, 15],
          ['irreducible over R exactly when Im λ ≠ 0', C.GREY_B, 14, 'sans']
        ]));
      });
      fade(ctx, win(st, 3, 3), () => {
        tx(ctx, 'q = p p~ is real on R:  q(x) = |p(x)|^{2}', rx, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        G4.draw(ctx);
        curve(ctx, G4, qx, -2.5, 1.3, K.s, { width: 2.8, u: clamp(st - 2) });
        dot(ctx, G4.X(-1), G4.Y(0), K.hi, 7);
        dot(ctx, G4.X(0), G4.Y(1), K.s, 5.5);
        tx(ctx, 'q(0) = |i|^{2} = 1', G4.X(0) + 10, G4.Y(1) + 14, { size: 14.5, color: K.s, align: 'left' });
        lines(ctx, rx, 354, 30, [
          ['q(z) = p(z) p~(z) = (z + 1)^{2}(z^{2} + 1)', K.s, 15],
          ['for real x, conj(x) = x, so q(x) = p(x) conj(p(x))', C.GREY_A, 14.5],
          ['= |p(x)|^{2} ≥ 0, a real number', K.s, 15]
        ]);
      });
      fade(ctx, win(st, 4, 4), () => {
        tx(ctx, 'Coefficients of q:  Σ_{j+r=k} a_{j} conj(a_{r})', rx, 70, { size: 14.5, font: 'sans', color: K.p, bold: true });
        const x0 = 600, y0 = 120, cw = 76, ch = 40;
        ['-i', '1 - i', '1'].forEach((t, r) => tx(ctx, t, x0 + r * cw + cw / 2, y0 - 14, { size: 14.5, color: K.f }));
        tx(ctx, 'conj(a_{r})', x0 + 3 * cw + 10, y0 - 14, { size: 14.5, color: K.f, align: 'left' });
        ['i', '1 + i', '1'].forEach((t, j) => tx(ctx, t, x0 - 10, y0 + j * ch + ch / 2, { size: 14.5, color: K.p, align: 'right' }));
        tx(ctx, 'a_{j}', x0 - 10, y0 - 14, { size: 14.5, color: K.p, align: 'right' });
        matrix(ctx, x0, y0, grid, { cw, ch, size: 15, color: (r, c) => kc[r + c], bg: (r, c) => kc[r + c] });
        tx(ctx, 'k = j + r: one colour per antidiagonal', rx, y0 + 3 * ch + 22, { size: 13.5, font: 'sans', color: C.GREY_B });
        const sx = 596;
        tx(ctx, 'q =', sx - 10, 300, { size: 15, color: C.GREY_A, align: 'right' });
        slots(ctx, sx, 282, ['1', '2', '2', '2', '1'], { cw: 50, ch: 36, gap: 10, color: i => kc[i], textColor: i => kc[i] });
        ['1', 'z', 'z^{2}', 'z^{3}', 'z^{4}'].forEach((t, i) => tx(ctx, t, sx + i * 60 + 25, 332, { size: 13.5, color: kc[i] }));
        lines(ctx, rx, 368, 28, [
          ['k = 2:  i + 2 + (-i) = 2;   k = 1:  (1 + i) + (1 - i) = 2', C.GREY_A, 14],
          ['conjugating swaps j and r, so each sum is real', K.s, 14.5, 'sans'],
          ['Ex 4.12: p~ = p from m + 1 real values (4.8)', C.GREY_B, 14, 'sans']
        ]);
      });
    }, { st: 0 });
    const n = F.note(s, 'Thus p(λ) = 0 immediately forces p(conj(λ)) = conj(0) = 0.');
    s.step('4.14: When a<sub>0</sub>, …, a<sub>m</sub> ∈ R, conj(a<sub>k</sub>) = a<sub>k</sub>, so conj(sum a<sub>k</sub> λ<sup>k</sup>) = sum a<sub>k</sub> (conj(λ))<sup>k</sup>, that is conj(p(λ)) = p(conj(λ)).', t => {
      F.say(t, n, 'Thus p(λ) = 0 immediately forces p(conj(λ)) = conj(0) = 0.');
    });
    s.step('4.15 Completing the square: x<sup>2</sup> + bx + c = (x + b/2)<sup>2</sup> + (c − b<sup>2</sup>/4)', t => {
      t.to(L, { st: 1 }, { dur: 1.2 });
      F.say(t, n, 'If b^{2} < 4c, RHS ≥ c − b^{2}/4 > 0 for all x ∈ R → no real zeros; if b^{2} ≥ 4c, −b/2 ± √(b^{2}/4 − c) are zeros.');
    });
    s.step('Pairing nonreal λ with conj(λ): (x − λ)(x − conj(λ)) = x<sup>2</sup> − (λ + conj(λ))x + λ conj(λ).', t => {
      t.to(L, { st: 2 }, { dur: 1.2 });
      F.say(t, n, '= x^{2} − 2(Re λ)x + |λ|^{2}, with b^{2} − 4c = 4(Re λ)^{2} − 4|λ|^{2} = −4(Im λ)^{2} < 0.');
    });
    s.step('Ex 4.11 Caution: z → conj(p(z)) is not a polynomial for nonconstant p, whereas p̃(z) = sum conj(a<sub>k</sub>) z<sup>k</sup> = conj(p(conj(z))) is one.', t => {
      t.to(L, { st: 3 }, { dur: 1.3 });
      F.say(t, n, 'For every real x ∈ R, conj(x) = x so q(x) = p(x) conj(p(x)) = |p(x)|^{2} is real.');
    });
    s.step('Ex 4.11 Exact print on p. 130: q(z) = p(z) · conj(p(conj(z))) has coeff of z<sup>k</sup> equal to Σ<sub>j+r=k</sub> a<sub>j</sub> conj(a<sub>r</sub>).', t => {
      t.to(L, { st: 4 }, { dur: 1.2 });
      F.say(t, n, 'Taking conj swaps j and r, leaving Σ_{j+r=k} a_{j} conj(a_{r}) real; Ex 4.12 gets p̃ = p from m + 1 real values (4.8).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 7: 4.16, Ex 4.9
  (function () {
    if (!document.getElementById('s-real-factorization-theorem-416')) return;
    const s = new Scene('#s-real-factorization-theorem-416');
    F.title(s, '4.16 and Exercise 4.9: peel off conjugate pairs as real quadratics, and odd degree leaves a real zero');
    const A = plane({ x: 44, y: 84, w: 412, h: 222, xr: [-2.3, 2.4], yr: [-2.4, 2.4], ticks: { x: [-2, -1, 1, 2], y: [-2, -1, 1, 2] }, xlab: 'Re', ylab: 'Im' });
    const G = plane({ x: 516, y: 84, w: 396, h: 222, xr: [-2.2, 1.4], yr: [-25, 45], equal: false, grid: false, ticks: { x: [-2, -1, 1], y: [-20, 20, 40] }, xlab: 'x' });
    const G3 = plane({ x: 516, y: 84, w: 396, h: 222, xr: [-2.2, 1.4], yr: [-2.5, 15], equal: false, ticks: { x: [-2, -1, 1], y: [5, 10] }, xlab: 'x' });
    const p = poly([10, 16, 9, 3, 1, 1]);      // (x + 1)(x^2 - 2x + 5)(x^2 + 2x + 2)
    const qa = poly([5, -2, 1]), qb = poly([2, 2, 1]), q = poly([2, 4, 3, 1]);
    const L = F.layer(s, (ctx, o) => {
      const st = o.st, X = A.X, Y = A.Y;
      // ---- left: the zeros in C
      panel(ctx, 30, 52, 440, 422, { title: 'Zeros of p(x) = x^{5} + x^{4} + 3x^{3} + 9x^{2} + 16x + 10', color: K.p });
      A.draw(ctx);
      const pairA = 1 - 0.65 * win(st, 1, 1), pairB = win(st, 2, 4);
      fade(ctx, pairA, () => {
        seg(ctx, X(1), Y(2), X(1), Y(-2), K.U, { width: 2, dash: [6, 5] });
        dot(ctx, X(1), Y(2), K.e, 7.5); dot(ctx, X(1), Y(-2), K.e, 7.5);
        tx(ctx, '1 + 2i', X(1) + 10, Y(2), { size: 14.5, color: K.e, align: 'left' });
        tx(ctx, '1 - 2i', X(1) + 10, Y(-2), { size: 14.5, color: K.e, align: 'left' });
        tx(ctx, 'x^{2} - 2x + 5', X(1) + 10, Y(0.7), { size: 14.5, color: K.U, align: 'left' });
      });
      fade(ctx, win(st, 1, 1), () => { cross(ctx, X(1), Y(2), 9, K.bad); cross(ctx, X(1), Y(-2), 9, K.bad); });
      dot(ctx, X(-1), Y(1), win(st, 1, 1) > 0.5 ? K.w : K.e, 7.5); dot(ctx, X(-1), Y(-1), win(st, 1, 1) > 0.5 ? K.w : K.e, 7.5);
      dot(ctx, X(-1), Y(0), st > 3.5 ? K.hi : win(st, 1, 1) > 0.5 ? K.w : K.e, 7.5 + win(st, 4, 4) * 2);
      tx(ctx, '-1 + i', X(-1) - 10, Y(1), { size: 14.5, color: K.e, align: 'right' });
      tx(ctx, '-1 - i', X(-1) - 10, Y(-1), { size: 14.5, color: K.e, align: 'right' });
      tx(ctx, '-1', X(-1) - 10, Y(0) - 14, { size: 14.5, color: st > 3.5 ? K.hi : K.e, align: 'right' });
      fade(ctx, win(st, 1, 1), () => tx(ctx, 'zeros of q', X(-1), Y(1.75), { size: 14.5, color: K.w }));
      fade(ctx, pairB, () => {
        seg(ctx, X(-1) + 12, Y(1), X(-1) + 12, Y(-1), K.U, { width: 2, dash: [6, 5] });
        tx(ctx, 'x^{2} + 2x + 2', X(-1) + 18, Y(-0.55), { size: 14.5, color: K.U, align: 'left' });
      });
      const lx = 250;
      fade(ctx, win(st, 0, 0), () => lines(ctx, lx, 336, 30, [
        ['p ∈ P(R) and p(1 + 2i) = 0, so p(1 - 2i) = 0 (4.14)', C.GREY_A, 14.5],
        ['(x - λ)(x - conj(λ)) = x^{2} - 2x + 5', K.U, 15],
        ['p = (x^{2} - 2x + 5) q, but 4.14 alone', C.GREY_A, 14.5],
        ['does not say that q has real coefficients', C.GREY_B, 14, 'sans']
      ]));
      fade(ctx, win(st, 1, 1), () => lines(ctx, lx, 336, 30, [
        ['for real x, q(x) = p(x)/(x^{2} - 2x + 5):', C.GREY_A, 14.5],
        ['a real number over a positive real number', C.GREY_B, 14, 'sans'],
        ['so Im q(x) = 0 on R and Im q is the zero polynomial', K.w, 14.5],
        ['q(x) = x^{3} + 3x^{2} + 4x + 2 ∈ P(R)', K.w, 15]
      ]));
      fade(ctx, win(st, 2, 3), () => lines(ctx, lx, 336, 30, [
        ['repeat on q: the pair -1 ± i gives x^{2} + 2x + 2', K.U, 14.5],
        ['what remains, x + 1, has a real zero', K.p, 14.5],
        ['p = (x + 1)(x^{2} - 2x + 5)(x^{2} + 2x + 2)', K.hi, 15],
        ['b^{2} - 4c:  4 - 20 = -16 < 0,   4 - 8 = -4 < 0', K.s, 14.5]
      ]));
      fade(ctx, win(st, 4, 4), () => lines(ctx, lx, 336, 30, [
        ['m = 1 real zero, M = 2 conjugate pairs', C.GREY_A, 14.5, 'sans'],
        ['deg p = m + 2M = 1 + 2·2 = 5', K.s, 15.5],
        ['odd degree forces m ≥ 1:', K.hi, 14.5, 'sans'],
        ['a real zero, here x = -1, with no IVT', K.hi, 14.5]
      ]));
      // ---- right: graphs over R
      panel(ctx, 482, 52, 448, 422, { color: C.GREY_D });
      const rx = 714;
      fade(ctx, win(st, 0, 1) + win(st, 4, 4), () => {
        G.draw(ctx);
        seg(ctx, G.X(0) - 4, G.Y(20), G.X(0) + 4, G.Y(20), C.GREY_C, { width: 1 });
        curve(ctx, G, p, -2.2, 1.4, K.p, { width: 2.8 });
        tx(ctx, 'p', G.X(0.95) - 8, G.Y(p(0.95)) - 4, { size: 16, color: K.p, align: 'right' });
        fade(ctx, win(st, 0, 0), () => {
          curve(ctx, G, qa, -2.2, 1.4, K.U, { width: 2.4 });
          tx(ctx, 'x^{2} - 2x + 5 > 0', G.X(-1.3), G.Y(qa(-1.3)) - 14, { size: 14.5, color: K.U, align: 'left' });
        });
        fade(ctx, win(st, 1, 1), () => {
          curve(ctx, G, q, -2.2, 1.4, K.w, { width: 2.6, u: clamp(st) });
          tx(ctx, 'q', G.X(1.3) + 2, G.Y(q(1.3)) + 14, { size: 16, color: K.w, align: 'left' });
          [[-2, '-26/13 = -2'], [0, '10/5 = 2'], [1, '40/4 = 10']].forEach(([x, lab]) => {
            seg(ctx, G.X(x), G.Y(p(x)), G.X(x), G.Y(q(x)), C.GREY_C, { width: 1.2, dash: [3, 4] });
            dot(ctx, G.X(x), G.Y(q(x)), K.w, 5.5);
            tx(ctx, lab, G.X(x) + (x === 1 ? -8 : 8), G.Y(q(x)) + (x === 0 ? 16 : -14), { size: 14, color: K.w, align: x === 1 ? 'right' : 'left' });
          });
        });
        fade(ctx, win(st, 4, 4), () => {
          dot(ctx, G.X(-1), G.Y(0), K.hi, 8);
          vec(ctx, G.X(-2.05), G.Y(-8), G.X(-2.12), G.Y(-22), K.bad, { width: 2, head: 8 });
          vec(ctx, G.X(1.22), G.Y(30), G.X(1.3), G.Y(42), K.s, { width: 2, head: 8 });
          tx(ctx, 'p tends to -∞', G.X(-1.5), G.Y(-17), { size: 14.5, color: K.bad, align: 'left' });
          tx(ctx, 'p tends to +∞', G.X(0.55), G.Y(29), { size: 14.5, color: K.s, align: 'right' });
          tx(ctx, 'x = -1', G.X(-1) + 10, G.Y(0) + 16, { size: 14.5, color: K.hi, align: 'left' });
        });
      });
      fade(ctx, win(st, 2, 2), () => {
        G3.draw(ctx);
        fade(ctx, 0.35, () => curve(ctx, G3, p, -2.2, 1.4, K.p, { width: 2.4 }));
        curve(ctx, G3, x => x + 1, -2.2, 1.4, K.hi, { width: 2.6, u: clamp(st - 1) });
        curve(ctx, G3, qa, -2.2, 1.4, K.U, { width: 2.4, u: clamp(st - 1) });
        curve(ctx, G3, qb, -2.2, 1.4, K.U, { width: 2.4, dash: [6, 4], u: clamp(st - 1) });
        tx(ctx, 'x + 1', G3.X(1.35), G3.Y(2.4) + 16, { size: 14.5, color: K.hi, align: 'right' });
        tx(ctx, 'x^{2} - 2x + 5', G3.X(-1.75) + 8, G3.Y(qa(-1.75)), { size: 14.5, color: K.U, align: 'left' });
        tx(ctx, 'x^{2} + 2x + 2', G3.X(1.32), G3.Y(qb(1.32)) - 12, { size: 14.5, color: K.U, align: 'right' });
        tx(ctx, 'p', G3.X(-0.02) + 10, G3.Y(11), { size: 15, color: K.p, align: 'left' });
      });
      fade(ctx, win(st, 0, 0), () => lines(ctx, rx, 336, 30, [
        ['for real x, x^{2} - 2x + 5 = |x - λ|^{2} > 0', K.U, 15],
        ['so dividing by it never divides by 0 on R', C.GREY_B, 14, 'sans']
      ]));
      fade(ctx, win(st, 1, 1), () => lines(ctx, rx, 336, 30, [
        ['q(-2) = -2,  q(0) = 2,  q(1) = 10, all real', K.w, 15],
        ['a polynomial with infinitely many zeros is 0 (4.8)', C.GREY_B, 14, 'sans']
      ]));
      fade(ctx, win(st, 2, 2), () => lines(ctx, rx, 336, 30, [
        ['the sign of p on R is the sign of x + 1', K.hi, 14.5, 'sans'],
        ['p(x) = c ∏ (x - λ_{j}) ∏ (x^{2} + b_{k}x + c_{k})', C.GREY_A, 15],
        ['with every b_{k}^{2} < 4c_{k}', K.s, 15]
      ]));
      fade(ctx, win(st, 3, 3), () => {
        tx(ctx, 'Each quadratic splits uniquely over C', rx, 92, { size: 14.5, font: 'sans', color: K.U, bold: true });
        const row = (y, quad, a, b) => {
          slots(ctx, 520, y, [quad], { cw: 132, ch: 36, color: K.U, textColor: K.U, size: 15 });
          slots(ctx, 712, y, [a, b], { cw: 98, ch: 36, gap: 8, color: K.e, textColor: K.e, size: 14 });
          vec(ctx, 656, y + 18, 706, y + 18, C.GREY_B, { width: 2, head: 8, u: clamp(st - 2) });
        };
        row(130, 'x^{2} - 2x + 5', 'x - (1 + 2i)', 'x - (1 - 2i)');
        row(190, 'x^{2} + 2x + 2', 'x - (-1 + i)', 'x - (-1 - i)');
        slots(ctx, 520, 250, ['x + 1'], { cw: 132, ch: 36, color: K.hi, textColor: K.hi, size: 15 });
        vec(ctx, 656, 268, 706, 268, C.GREY_B, { width: 2, head: 8, u: clamp(st - 2) });
        slots(ctx, 712, 250, ['x - (-1)'], { cw: 98, ch: 36, color: K.e, textColor: K.e, size: 14 });
        lines(ctx, rx, 336, 30, [
          ['two different factorizations over R', C.GREY_A, 14.5, 'sans'],
          ['would split into two different ones over C,', C.GREY_A, 14.5, 'sans'],
          ['contradicting the uniqueness in 4.13', K.bad, 14.5, 'sans']
        ]);
      });
      fade(ctx, win(st, 4, 4), () => lines(ctx, rx, 336, 30, [
        ['factors: one linear, two irreducible quadratics', C.GREY_A, 14.5, 'sans'],
        ['degree count alone gives the real zero', K.s, 14.5, 'sans']
      ]));
    }, { st: 0 });
    const n = F.note(s, 'Peel off one pair (x − λ)(x − conj(λ)) = x^{2} − 2(Re λ)x + |λ|^{2}, so p = (this quadratic) q.');
    s.step('4.16 Subtlety highlighted by Axler: 4.14 says conj(λ) is a zero of p, yet it does not say that the quotient left after removing the pair has real coefficients.', t => {
      F.say(t, n, 'Peel off one pair (x − λ)(x − conj(λ)) = x^{2} − 2(Re λ)x + |λ|^{2}, so p = (this quadratic) q.');
    });
    s.step('4.16 Prove q actually has real coefficients: for every x ∈ R, q(x) = p(x) / (positive real quadratic) is real.', t => {
      t.to(L, { st: 1 }, { dur: 1.3 });
      F.say(t, n, 'Thus polynomial (Im a_{0}) + (Im a_{1})x + ⋯ + (Im a_{n−2})x^{n−2} vanishes on all of R, so it is 0 and q is in P(R).');
    });
    s.step('4.16 Now induction on deg p inside P(R) peels off all conjugate pairs cleanly, leaving a real polynomial whose zeros are all real.', t => {
      t.to(L, { st: 2 }, { dur: 1.2 });
      F.say(t, n, 'Produces p(x) = c (x − λ_{1})…(x − λ_{m}) (x^{2} + b_{1} x + c_{1})…(x^{2} + b_{M} x + c_{M}) with b_{k}^{2} < 4c_{k}.');
    });
    s.step('4.16 Uniqueness: each irreducible x<sup>2</sup> + b<sub>k</sub> x + c<sub>k</sub> splits uniquely over C into (x − μ<sub>k</sub>)(x − conj(μ<sub>k</sub>)).', t => {
      t.to(L, { st: 3 }, { dur: 1.2 });
      F.say(t, n, 'Two distinct R-factorizations would induce two distinct C-factorizations, contradicting 4.13.');
    });
    s.step('Ex 4.9 Pure-algebra proof of odd-degree real zero (no Intermediate Value Theorem needed).', t => {
      t.to(L, { st: 4 }, { dur: 1.2 });
      F.say(t, n, 'Comparing degrees in 4.16 gives deg p = m + 2M; if deg p is odd, m cannot be 0, so p has a real zero.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 8: Ex 4.7, Ex 4.10
  (function () {
    if (!document.getElementById('s-lagrange-interpolation-linear-alg-ex47')) return;
    const s = new Scene('#s-lagrange-interpolation-linear-alg-ex47');
    F.title(s, 'Exercises 4.7 and 4.10: sampling at m + 1 points is an isomorphism, and difference quotients stay polynomials');
    const A = plane({ x: 48, y: 84, w: 404, h: 216, xr: [-1.6, 2.6], yr: [-1.8, 4.4], equal: false, ticks: { x: [-1, 1, 2], y: [-1, 1, 2, 3, 4] }, xlab: 'x' });
    const B = plane({ x: 516, y: 84, w: 396, h: 236, xr: [-0.3, 4.7], yr: [-3, 8.5], equal: false, ticks: { x: [1, 2, 3, 4], y: [-2, 2, 4, 6, 8] }, xlab: 'x' });
    const nodes = [-1, 1, 2];
    const pA = poly([0, -2, 1]), pK = poly([-1, 0, 1]), pS = poly([0, 0, 1]);   // x^2 - 2x, x^2 - 1, x^2
    const pB = poly([-1, 10, -6, 1]), qB = poly([1, -3, 1]);                    // x^3 - 6x^2 + 10x - 1 and q
    const L = F.layer(s, (ctx, o) => {
      const st = o.st;
      // ---- left: Ex 4.7
      fade(ctx, 0.55 + 0.45 * clamp(3 - st), () => {
        panel(ctx, 30, 52, 440, 422, { title: 'Ex 4.7: T(p) = (p(-1), p(1), p(2)) on P_{2}(R)', color: K.T });
        A.draw(ctx);
        const X = A.X, Y = A.Y;
        for (const z of nodes) seg(ctx, X(z), A.y, X(z), A.y + A.h, C.GREY_D, { width: 1.2, dash: [4, 4] });
        // step 1 and 3: x^2 - 2x through (3, -1, 0)
        fade(ctx, win(st, 0, 0) + win(st, 2, 4), () => {
          curve(ctx, A, pA, -1.6, 2.6, K.p, { width: 2.8 });
          nodes.forEach(z => dot(ctx, X(z), Y(pA(z)), K.w, 6.5));
          tx(ctx, 'x^{2} - 2x', X(-0.45), Y(3.3), { size: 15, color: K.p });
        });
        // step 2: the kernel test
        fade(ctx, win(st, 1, 1), () => {
          nodes.forEach(z => dot(ctx, X(z), Y(0), K.hi, 6.5));
          curve(ctx, A, pK, -1.6, 2.6, K.bad, { width: 2.4, dash: [7, 5] });
          dot(ctx, X(2), Y(3), K.bad, 6.5);
          tx(ctx, 'x^{2} - 1', X(-0.55), Y(2.2), { size: 15, color: K.bad });
          tx(ctx, 'value 3 ≠ 0 at x = 2', X(2) - 10, Y(3) - 4, { size: 14.5, color: K.bad, align: 'right' });
          seg(ctx, A.X(-1.6), A.Y(0), A.X(2.6), A.Y(0), K.s, { width: 3.4 });
          tx(ctx, 'p = 0', X(0.1), Y(0) + 16, { size: 15, color: K.s, align: 'left' });
        });
        fade(ctx, win(st, 2, 4), () => {
          curve(ctx, A, pS, -1.6, 2.6, K.s, { width: 2.4, u: clamp(st - 1) });
          nodes.forEach(z => dot(ctx, X(z), Y(pS(z)), K.s, 5.5));
          tx(ctx, 'x^{2}', X(1.85) - 10, Y(pS(1.85)), { size: 15, color: K.s, align: 'right' });
        });
        // the target R^3
        const sx = 200;
        tx(ctx, 'T(p) =', sx - 10, 342, { size: 15, color: K.T, align: 'right' });
        const vals = st < 0.5 ? ['3', '-1', '0'] : st < 1.5 ? ['0', '0', '0'] : ['3', '-1', '0'];
        slots(ctx, sx, 324, vals, { cw: 52, ch: 36, gap: 8, color: st > 0.5 && st < 1.5 ? K.hi : K.w, textColor: st > 0.5 && st < 1.5 ? K.hi : K.w });
        fade(ctx, win(st, 2, 4), () => {
          tx(ctx, 'T(x^{2}) =', sx - 10, 384, { size: 15, color: K.s, align: 'right' });
          slots(ctx, sx, 366, ['1', '1', '4'], { cw: 52, ch: 36, gap: 8, color: K.s, textColor: K.s });
        });
        const lx = 250;
        fade(ctx, win(st, 0, 0), () => lines(ctx, lx, 404, 28, [
          ['x^{2} - 2x ↦ (3, -1, 0): evaluation is linear', K.p, 14.5],
          ['nodes z_{1}, z_{2}, z_{3} = -1, 1, 2 are distinct (m = 2)', C.GREY_B, 14, 'sans']
        ]));
        fade(ctx, win(st, 1, 1), () => lines(ctx, lx, 404, 28, [
          ['x^{2} - 1 vanishes at -1 and 1 but not at 2', K.bad, 14.5],
          ['3 zeros with deg ≤ 2 force p = 0 (4.8): null T = {0}', K.s, 14.5]
        ]));
        fade(ctx, win(st, 2, 4), () => lines(ctx, lx, 426, 28, [
          ['dim P_{2}(R) = 3 = dim R^{3}: T is an isomorphism', K.T, 14.5],
          ['(1, 1, 4) comes from x^{2} alone, (3, -1, 0) from x^{2} - 2x', K.s, 14]
        ]));
      });
      // ---- right: Ex 4.10
      fade(ctx, 0.55 + 0.45 * clamp(st - 2), () => {
        panel(ctx, 482, 52, 448, 422, { title: "Ex 4.10: (Tp)(x) = (p(x) - p(3))/(x - 3), (Tp)(3) = p'(3)", color: K.w });
        B.draw(ctx);
        const X = B.X, Y = B.Y;
        seg(ctx, X(3), B.y, X(3), B.y + B.h, C.GREY_D, { width: 1.2, dash: [4, 4] });
        curve(ctx, B, pB, -0.3, 4.7, K.p, { width: 2.8 });
        tx(ctx, 'p', X(1.2), Y(pB(1.2)) - 16, { size: 16, color: K.p });
        dot(ctx, X(3), Y(2), K.p, 6.5);
        fade(ctx, win(st, 0, 3), () => {
          curve(ctx, B, x => pB(x) - 2, -0.3, 4.7, K.T, { width: 2.2, dash: [7, 5] });
          dot(ctx, X(3), Y(0), K.hi, 7);
          tx(ctx, 'r = p - p(3)', X(4.65), Y(-1.6), { size: 15, color: K.T, align: 'right' });
          tx(ctx, 'r(3) = 0', X(3) + 8, Y(0) + 16, { size: 14.5, color: K.hi, align: 'left' });
        });
        fade(ctx, win(st, 4, 4), () => {
          const sec = (x, col) => {
            const m = (pB(x) - 2) / (x - 3);
            ctx.save(); ctx.beginPath(); ctx.rect(B.x, B.y, B.w, B.h); ctx.clip();
            const a = Math.min(x, 3) - 0.5, e = Math.max(x, 3) + 0.5;
            seg(ctx, X(a), Y(2 + m * (a - 3)), X(e), Y(2 + m * (e - 3)), col, { width: 1.6 });
            ctx.restore();
            dot(ctx, X(x), Y(pB(x)), col, 5);
            seg(ctx, X(x), Y(pB(x)), X(x), Y(qB(x)), C.GREY_C, { width: 1, dash: [3, 4] });
            dot(ctx, X(x), Y(qB(x)), K.w, 6);
          };
          sec(1, K.U); sec(4, K.U);
          ctx.save(); ctx.beginPath(); ctx.rect(B.x, B.y, B.w, B.h); ctx.clip();
          seg(ctx, X(2.2), Y(2 - 0.8), X(3.8), Y(2 + 0.8), K.hi, { width: 2.4 });
          ctx.restore();
          curve(ctx, B, qB, -0.3, 4.7, K.w, { width: 2.8, u: clamp(st - 3) });
          dot(ctx, X(3), Y(1), K.hi, 7);
          tx(ctx, 'q = Tp', X(2.25), Y(qB(2.25)) + 17, { size: 15, color: K.w });
          tx(ctx, 'q(1) = -1', X(1) + 8, Y(-1) + 16, { size: 14.5, color: K.w, align: 'left' });
          tx(ctx, 'q(4) = 5', X(4) + 8, Y(5) + 4, { size: 14.5, color: K.w, align: 'left' });
          tx(ctx, "q(3) = 1 = p'(3)", X(3) + 10, Y(1) + 14, { size: 14.5, color: K.hi, align: 'left' });
        });
        const rx = 706;
        fade(ctx, win(st, 0, 3), () => lines(ctx, rx, 354, 30, [
          ['p(x) = x^{3} - 6x^{2} + 10x - 1,  p(3) = 2', K.p, 15],
          ['r(x) = p(x) - 2 = (x - 3)(x^{2} - 3x + 1)', K.T, 15],
          ['4.6 gives a unique q in P(R) with r = (x - 3)q', C.GREY_B, 14, 'sans']
        ]));
        fade(ctx, win(st, 4, 4), () => lines(ctx, rx, 354, 30, [
          ['for x ≠ 3, q(x) is the slope of the secant to (x, p(x))', C.GREY_A, 14, 'sans'],
          ['secant slopes: (4 - 2)/(1 - 3) = -1,  (7 - 2)/(4 - 3) = 5', K.U, 14.5],
          ["at x = 3 the secant becomes the tangent: q(3) = p'(3) = 1", K.hi, 14.5]
        ]));
      });
    }, { st: 0 });
    const n = F.note(s, 'T(p) = (p(z_{1}), p(z_{2}), …, p(z_{m+1})) where z_{1}, …, z_{m+1} are m + 1 distinct points of F.');
    s.step('Ex 4.7 Linear-algebra proof (no explicit Lagrange basis products needed): define T : P<sub>m</sub>(F) → F<sup>m+1</sup>.', t => {
      F.say(t, n, 'T(p) = (p(z_{1}), p(z_{2}), …, p(z_{m+1})) where z_{1}, …, z_{m+1} are m + 1 distinct points of F.');
    });
    s.step('Ex 4.7 Check injectivity of T: suppose p ∈ P<sub>m</sub>(F) lies in null T, so p(z<sub>1</sub>) = ⋯ = p(z<sub>m+1</sub>) = 0.', t => {
      t.to(L, { st: 1 }, { dur: 1.2 });
      F.say(t, n, 'If p ≠ 0, deg p ≤ m yet p has m + 1 distinct zeros: contradicting Theorem 4.8, so p = 0.');
    });
    s.step('Ex 4.7 Check equal finite dimensions: dim P<sub>m</sub>(F) = m + 1 = dim F<sup>m+1</sup>', t => {
      t.to(L, { st: 2 }, { dur: 1.2 });
      F.say(t, n, 'By Theorem 3.65, injective T is an isomorphism → each (w_{1}, …, w_{m+1}) has a unique p with p(z_{k}) = w_{k}.');
    });
    s.step('Ex 4.10: For any p ∈ P(R), polynomial r(x) = p(x) − p(3) vanishes at x = 3 (r(3) = 0)', t => {
      t.to(L, { st: 3 }, { dur: 1.3 });
      F.say(t, n, 'By Theorem 4.6 (or r = 0 if p constant), exists unique q ∈ P(R) such that r(x) = (x − 3) q(x).');
    });
    s.step("Ex 4.10 Differentiate p(x) = p(3) + (x − 3)q(x): p′(x) = q(x) + (x − 3)q′(x) ⇒ p′(3) = q(3).", t => {
      t.to(L, { st: 4 }, { dur: 1.3 });
      F.say(t, n, 'Thus (Tp)(x) equals q(x) at every x ∈ R (both x ≠ 3 and x = 3), proving Tp = q is in P(R).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 9: Ex 4.13, Ex 4.14
  (function () {
    if (!document.getElementById('s-bezout-identity-quotient-ring-ex413-414')) return;
    const s = new Scene('#s-bezout-identity-quotient-ring-ex413-414');
    F.title(s, 'Exercises 4.13-4.14: P(F)/(p) has dimension deg p, and p, q with no common zero give rp + sq = 1');
    const A = plane({ x: 48, y: 84, w: 404, h: 236, xr: [-2, 2], yr: [-3, 9.5], equal: false, ticks: { x: [-1, 1], y: [2, 4, 6, 8] }, xlab: 'x' });
    const B = plane({ x: 516, y: 84, w: 396, h: 236, xr: [-2.4, 3], yr: [-3, 4.4], equal: false, ticks: { x: [-2, -1, 1, 2], y: [-2, 1, 2, 3] }, xlab: 'x' });
    const B5 = plane({ x: 516, y: 84, w: 396, h: 236, xr: [-2.4, 3], yr: [-1.8, 2.4], equal: false, ticks: { x: [-2, -1, 1, 2], y: [-1, 1, 2] }, xlab: 'x' });
    const f = poly([2, 0, 1, 1]), r = poly([3, 1]);                  // f = (x^2 - 1)(x + 1) + (x + 3)
    const coset = [poly([2, 1, 1]), poly([5, 1, -2]), poly([3, 0, 0, 1]), poly([2, 2, 1, -1])];
    const pp = poly([-1, 0, 1]), qq = poly([-2, 1]);                 // p = x^2 - 1, q = x - 2
    const rp = x => pp(x) / 3, sq = x => -(x + 2) * qq(x) / 3;        // r = 1/3, s = -(x + 2)/3
    const L = F.layer(s, (ctx, o) => {
      const st = o.st;
      // ---- left: Ex 4.13, cosets of U = (x^2 - 1)P(R)
      fade(ctx, 0.55 + 0.45 * clamp(2 - st), () => {
        panel(ctx, 30, 52, 440, 422, { title: 'Ex 4.13: p = x^{2} - 1, U = {pg : g ∈ P(R)}', color: K.U });
        A.draw(ctx);
        const X = A.X, Y = A.Y;
        for (const g of coset) curve(ctx, A, g, -2, 2, K.U, { width: 1.6, dash: [6, 5] });
        curve(ctx, A, f, -2, 2, K.p, { width: 2.8 });
        tx(ctx, 'f', X(1.5) - 10, Y(f(1.5)), { size: 16, color: K.p, align: 'right' });
        fade(ctx, win(st, 1, 4), () => {
          curve(ctx, A, r, -2, 2, K.s, { width: 3.2, u: clamp(st) });
          tx(ctx, 'r = x + 3', X(-1.95), Y(r(-1.95)) - 16, { size: 15, color: K.s, align: 'left' });
        });
        for (const [x, y] of [[-1, 2], [1, 4]]) dot(ctx, X(x), Y(y), K.hi, 7);
        seg(ctx, X(-1), Y(2) - 8, X(-1), Y(5.1), K.hi, { width: 1, dash: [2, 4] });
        tx(ctx, '(-1, 2)', X(-1), Y(5.5), { size: 14.5, color: K.hi });
        seg(ctx, X(1) + 4, Y(4) + 8, X(1.2), Y(1.6), K.hi, { width: 1, dash: [2, 4] });
        tx(ctx, '(1, 4)', X(1.25), Y(1.1), { size: 14.5, color: K.hi });
        const lx = 250;
        fade(ctx, win(st, 0, 0), () => lines(ctx, lx, 350, 28, [
          ['f = x^{3} + x^{2} + 2; dashed: other members of f + U', C.GREY_A, 14, 'sans'],
          ['f + U = all polynomials through (-1, 2) and (1, 4)', K.U, 14.5],
          ['U and P(R) are infinite-dimensional,', C.GREY_B, 14, 'sans'],
          ['yet P(R)/U is 2-dimensional = deg p', K.s, 14.5]
        ]));
        fade(ctx, win(st, 1, 4), () => lines(ctx, lx, 350, 28, [
          ['4.9: f = (x^{2} - 1)(x + 1) + (x + 3)', C.GREY_A, 15],
          ['f + U = r + U = 3(1 + U) + 1(z + U)', K.s, 15],
          ['c_{0} + c_{1}z ∈ U forces c_{0} = c_{1} = 0 (degree < 2)', C.GREY_A, 14.5],
          ['basis 1 + U, z + U, so dim P(R)/U = 2 = deg p', K.s, 14.5]
        ]));
      });
      // ---- right: Ex 4.14, the map T(r, s) = rp + sq
      fade(ctx, 0.55 + 0.45 * clamp(st - 1), () => {
        panel(ctx, 482, 52, 448, 422, { title: 'Ex 4.14: p = z^{2} - 1 (m = 2), q = z - 2 (n = 1)', color: K.T });
        const rx = 706;
        fade(ctx, win(st, 0, 2), () => {
          tx(ctx, 'T : P_{0}(C) × P_{1}(C) → P_{2}(C),  T(r, s) = rp + sq', rx, 96, { size: 15, color: K.T });
          const x0 = 640, y0 = 150, cw = 64, ch = 40;
          ['p', 'q', 'zq'].forEach((c, j) => tx(ctx, c, x0 + j * cw + cw / 2, y0 - 16, { size: 15, color: j ? K.w : K.p }));
          ['1', 'z', 'z^{2}'].forEach((c, i) => tx(ctx, c, x0 - 12, y0 + i * ch + ch / 2, { size: 15, color: C.GREY_B, align: 'right' }));
          matrix(ctx, x0, y0, [['-1', '-2', '0'], ['0', '1', '-2'], ['1', '0', '1']], { cw, ch, size: 16, color: (r0, c) => c ? K.w : K.p });
          tx(ctx, 'images of the basis (1, 0), (0, 1), (0, z)', rx, y0 + 3 * ch + 22, { size: 13.5, font: 'sans', color: C.GREY_B });
          lines(ctx, rx, 336, 30, [
            ['dim domain = 1 + 2 = 3 = n + m', K.s, 15],
            ['dim P_{2}(C) = 3 = m + n', K.s, 15],
            ['square 3 × 3 matrix, determinant 3 ≠ 0', K.T, 14.5]
          ]);
        });
        fade(ctx, win(st, 3, 3), () => {
          B.draw(ctx);
          const X = B.X, Y = B.Y;
          {
            curve(ctx, B, pp, -2.4, 3, K.p, { width: 2.6 });
            curve(ctx, B, qq, -2.4, 3, K.w, { width: 2.6 });
            for (const x of [-1, 1]) dot(ctx, X(x), Y(0), K.p, 7);
            dot(ctx, X(2), Y(0), K.w, 7);
            tx(ctx, 'p', X(-1.95) - 8, Y(pp(-1.95)), { size: 16, color: K.p, align: 'right' });
            tx(ctx, 'q', X(2.8) - 6, Y(qq(2.8)) - 14, { size: 16, color: K.w });
            tx(ctx, 'zeros of p: ±1', X(-1.55), Y(-1.6), { size: 14.5, color: K.p });
            tx(ctx, 'zero of q: 2', X(2.3), Y(-1.2), { size: 14.5, color: K.w });
          }
        });
        fade(ctx, win(st, 4, 4), () => {
          B5.draw(ctx);
          const X = B5.X, Y = B5.Y;
          curve(ctx, B5, rp, -2.4, 3, K.p, { width: 2.2, dash: [7, 5] });
          curve(ctx, B5, sq, -2.4, 3, K.w, { width: 2.2, dash: [7, 5] });
          curve(ctx, B5, () => 1, -2.4, 3, K.s, { width: 3.4, u: clamp(st - 3) });
          tx(ctx, 'rp = (z^{2} - 1)/3', X(-2.3), Y(2.1), { size: 14.5, color: K.p, align: 'left' });
          tx(ctx, 'sq = -(z + 2)(z - 2)/3', X(0), Y(4 / 3) - 18, { size: 14.5, color: K.w });
          tx(ctx, 'rp + sq = 1', X(2.95), Y(1) + 16, { size: 15, color: K.s, align: 'right' });
        });
        fade(ctx, win(st, 3, 3), () => lines(ctx, rx, 352, 30, [
          ['if rp + sq = 0 then rp = -sq', C.GREY_A, 15],
          ['both factors z - 1, z + 1 of p divide sq', K.p, 14.5],
          ['q(-1) = -3 and q(1) = -1 are not 0, so they divide s', K.w, 14.5]
        ]));
        fade(ctx, win(st, 4, 4), () => lines(ctx, rx, 352, 30, [
          ['deg s ≤ m - 1 = 1 cannot hold 2 zeros: s = 0, r = 0', K.bad, 14.5],
          ['T injective, so surjective (3.65): T(r, s) = 1', K.s, 14.5],
          ['r = 1/3,  s = -(z + 2)/3', K.hi, 15]
        ]));
      });
    }, { st: 0 });
    const n = F.note(s, '(If m = 0, p ≠ 0 is constant so U = P(F), dim P(F)/U = 0 = deg p with the empty list as basis.)');
    s.step('Ex 4.13: Note P(F) and U = {pq} are both infinite-dimensional, yet P(F)/U has finite dimension deg p.', t => {
      F.say(t, n, '(If m = 0, p ≠ 0 is constant so U = P(F), dim P(F)/U = 0 = deg p with the empty list as basis.)');
    });
    s.step('Ex 4.13 (m ≥ 1): For any f ∈ P(F), Division Algorithm 4.9 writes f = pq + r with deg r &lt; m.', t => {
      t.to(L, { st: 1 }, { dur: 1.2 });
      F.say(t, n, 'Thus f + U = r + U ∈ span(1+U, z+U, …, z^{m−1}+U); and sum c_{k} z^{k} (k < m) lies in U only if every c_{k} = 0.');
    });
    s.step('Ex 4.14(a) Linear-algebra proof of Bezout\'s identity (no Euclidean GCD iteration needed).', t => {
      t.to(L, { st: 2 }, { dur: 1.2 });
      F.say(t, n, 'Domain P_{n−1}(C) × P_{m−1}(C) has dim = n + m (3.92); codomain P_{m+n−1}(C) also has dim m + n.');
    });
    s.step('Ex 4.14(a) Injectivity: suppose rp + sq = 0 (so rp = −sq) with (r, s) ≠ (0, 0) (hence both r ≠ 0 and s ≠ 0).', t => {
      t.to(L, { st: 3 }, { dur: 1.2 });
      F.say(t, n, 'By FTA 4.13, all m linear factors of p(z) appear in −s(z)q(z); since p and q share no zeros, they appear in s(z).');
    });
    s.step('Ex 4.14(a) Exact degree trap: all m factors of p must appear in s (since p | sq and p, q have no common zero).', t => {
      t.to(L, { st: 4 }, { dur: 1.3 });
      F.say(t, n, 'That forces deg s ≥ m, contradicting s ∈ P_{m−1}(C) ⇒ null T = {(0,0)}, so T is injective.');
    });
    s.done();
  })();
})();
