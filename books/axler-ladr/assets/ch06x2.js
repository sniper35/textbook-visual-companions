/* Axler, Linear Algebra Done Right 4e, ch06x2 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, eig: C.PINK, bad: C.RED, hi: C.YELLOW_D, d: C.GREY_A };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // Lines of text: rows = [[str, color, extra opts], ...] starting at y0, dy apart.
  function rowsAt(ctx, rows, x, y0, dy, o = {}) {
    rows.forEach((r, i) => {
      if (!r) return;
      tx(ctx, r[0], x, y0 + i * dy, Object.assign({ size: 13.5, font: 'sans', color: r[1] || C.GREY_A }, o, r[2] || {}));
    });
  }
  // Graph of f on plane P over [a, b].
  function curve(ctx, P, f, a, b, color, o = {}) {
    clipP(ctx, P, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.6; ctx.setLineDash(o.dash || []); ctx.beginPath();
      const n = 200;
      for (let i = 0; i <= n; i++) { const z = a + (b - a) * i / n; const X = P.X(z), Y = P.Y(f(z)); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.restore();
    });
  }
  // Circle of data radius r about data point (cx, cy) in plane P.
  function circ(ctx, P, cx, cy, r, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.arc(P.X(cx), P.Y(cy), r * P.k, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
  }
  // Right-angle mark at data point q of plane P, legs along data directions d1, d2 (unit), size sz in pixels.
  function rightMark(ctx, P, q, d1, d2, color, sz = 11) {
    const x = P.X(q[0]), y = P.Y(q[1]);
    const a = [d1[0] * sz, -d1[1] * sz], b = [d2[0] * sz, -d2[1] * sz];
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.beginPath();
    ctx.moveTo(x + a[0], y + a[1]); ctx.lineTo(x + a[0] + b[0], y + a[1] + b[1]); ctx.lineTo(x + b[0], y + b[1]); ctx.stroke(); ctx.restore();
  }
  // Angle arc at data point q of plane P from angle a0 to a1 (radians, counterclockwise), radius R pixels.
  function angArc(ctx, P, q, a0, a1, R, color) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
    ctx.arc(P.X(q[0]), P.Y(q[1]), R, -a0, -a1, true); ctx.stroke(); ctx.restore();
  }
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A horizontal bar of width w at (x, y).
  function bar(ctx, x, y, w, h, color, a = 0.55) {
    ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore();
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.4; ctx.strokeRect(x, y, w, h); ctx.restore();
  }
  // An emphasised panel: dim at 0.55 until its key k is 1.
  const emph = (ctx, k, fn) => fade(ctx, 0.55 + 0.45 * k, fn);
  // Vector arrow between data points of plane P.
  const pv = (ctx, P, a, b, color, o = {}) => vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, Object.assign({ width: 3 }, o));

  // ---------------------------------------------------------------- Scene 1: 6A.13-6A.16
  (function () {
    if (!document.getElementById('s-6a13-6a16-unit-sphere-and-angles')) return;
    const s = new Scene('#s-6a13-6a16-unit-sphere-and-angles');
    F.title(s, 'Exercises 6A.13-6A.16: the mean as a projection, the closest unit vector, the cosine law, angles in R^{n}');
    const PA = plane({ x: 30, y: 84, w: 272, h: 196, xr: [-0.6, 3.6], yr: [-0.6, 2.7] });
    const PM = plane({ x: 344, y: 84, w: 272, h: 206, xr: [-1.35, 2.25], yr: [-1.25, 1.75] });
    const PT = plane({ x: 658, y: 84, w: 272, h: 186, xr: [-0.5, 3.5], yr: [-0.45, 2.45] });
    const PG = plane({ x: 682, y: 92, w: 232, h: 168, xr: [-1.9, 1.9], yr: [-0.35, 3.55], equal: false, grid: false });
    const th = Math.atan2(2, 1), r16 = 4 / 9, ac = Math.acos(r16);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 6A.13 with n = 2
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.U });
        tx(ctx, '6A.13 with n = 2:  a = (3, 1),  e = (1, 1)', 166, 70, { size: 14.5, font: 'sans', color: K.U, bold: true });
        PA.draw(ctx);
        clipP(ctx, PA, () => seg(ctx, PA.X(-1), PA.Y(-1), PA.X(4), PA.Y(4), K.U, { width: 2, dash: [6, 5] }));
        tx(ctx, 'span(e)', PA.X(0.62), PA.Y(1.45), { size: 14, color: K.U });
        // perpendicular from a to span(e)
        seg(ctx, PA.X(3), PA.Y(1), PA.X(2), PA.Y(2), K.d, { width: 1.8, dash: [5, 4] });
        rightMark(ctx, PA, [2, 2], [-Math.SQRT1_2, -Math.SQRT1_2], [Math.SQRT1_2, -Math.SQRT1_2], K.d);
        pv(ctx, PA, [0, 0], [3, 1], K.v);
        tx(ctx, 'a = (3, 1)', PA.X(3), PA.Y(1) + 18, { size: 14, color: K.v });
        pv(ctx, PA, [0, 0], [1, 1], K.U, { width: 3.4 });
        tx(ctx, 'e', PA.X(1) - 10, PA.Y(1) - 6, { size: 15, color: K.U, align: 'right' });
        dot(ctx, PA.X(2), PA.Y(2), K.hi, 6);
        tx(ctx, '(mean) e = (2, 2)', PA.X(2) - 10, PA.Y(2) - 13, { size: 14, color: K.hi, align: 'right' });
        rowsAt(ctx, [
          ['⟨a, e⟩ = 3 + 1 = 4,   ‖e‖^{2} = n = 2', C.GREY_A, { font: 'math' }],
          ['⟨a, e⟩^{2} ≤ ‖a‖^{2} ‖e‖^{2}:   16 ≤ 10 · 2 = 20', C.GREY_A, { font: 'math' }],
          ['divide by n^{2} = 4:   (4/2)^{2} = 4 ≤ 10/2 = 5', K.s, { font: 'math' }],
          ['foot of the perpendicular: (mean) e', K.hi],
          ['‖a - 2e‖^{2} = 2 = n(5 - 4)', C.GREY_B, { font: 'math' }]
        ], 166, 300, 25);
        tx(ctx, 'square of the mean ≤ mean of the squares', 166, 440, { size: 14, font: 'sans', color: K.s, bold: true });
      });
      // ---- middle: 6A.14
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.v });
        tx(ctx, '6A.14:  v = (1.6, 1.2),  ‖v‖ = 2', 480, 70, { size: 14.5, font: 'sans', color: K.v, bold: true });
        PM.draw(ctx);
        circ(ctx, PM, 0, 0, 1, K.s, { width: 2.2 });
        tx(ctx, 'unit sphere', PM.X(-0.95), PM.Y(1.08), { size: 13.5, font: 'sans', color: K.s });
        clipP(ctx, PM, () => circ(ctx, PM, 1.6, 1.2, 1, K.hi, { width: 1.6, dash: [5, 5] }));
        pv(ctx, PM, [0, 0], [1.6, 1.2], K.v);
        tx(ctx, 'v', PM.X(1.6) + 10, PM.Y(1.2) - 4, { size: 15, color: K.v, align: 'left' });
        pv(ctx, PM, [0, 0], [0, 1], K.w, { width: 2.6 });
        tx(ctx, 'u', PM.X(0) - 9, PM.Y(1) + 2, { size: 15, color: K.w, align: 'right' });
        seg(ctx, PM.X(0), PM.Y(1), PM.X(1.6), PM.Y(1.2), K.bad, { width: 2.2, dash: [6, 4] });
        tx(ctx, '‖v - u‖ ≈ 1.61', PM.X(-1.3), PM.Y(1.55), { size: 13.5, color: K.bad, align: 'left' });
        seg(ctx, PM.X(0.8), PM.Y(0.6), PM.X(1.6), PM.Y(1.2), K.s, { width: 4 });
        tx(ctx, '1', PM.X(1.2) + 10, PM.Y(0.9) + 8, { size: 15, color: K.s, align: 'left' });
        dot(ctx, PM.X(0.8), PM.Y(0.6), K.hi, 6);
        tx(ctx, 'v/‖v‖', PM.X(0.8) - 4, PM.Y(0.6) + 22, { size: 14, color: K.hi, align: 'right' });
        rowsAt(ctx, [
          ['‖v - v/‖v‖‖^{2} = (‖v‖ - 1)^{2} = 1', K.s, { font: 'math' }],
          ['u = (0, 1):  Re⟨v, u⟩ = 1.2 ≤ ‖v‖ ‖u‖ = 2', K.w, { font: 'math' }],
          ['‖v - u‖^{2} = 4 - 2(1.2) + 1 = 2.6 ≥ 1', K.bad, { font: 'math' }],
          ['the circle of radius 1 about v', K.hi],
          ['meets the sphere only at v/‖v‖', K.hi]
        ], 480, 312, 25);
        tx(ctx, 'v/‖v‖ = (0.8, 0.6) is the unique closest point', 480, 440, { size: 13.5, font: 'sans', color: K.v, bold: true });
      });
      // ---- right: 6A.15, then 6A.16
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.s });
        fade(ctx, 1 - p.s16, () => {
          tx(ctx, '6A.15:  u = (3, 0),  v = (1, 2) in R^{2}', 794, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
          PT.draw(ctx);
          angArc(ctx, PT, [0, 0], 0, th, 30, K.s);
          tx(ctx, 'θ', PT.X(0) + 42 * Math.cos(th / 2), PT.Y(0) - 42 * Math.sin(th / 2), { size: 16, color: K.s });
          pv(ctx, PT, [0, 0], [3, 0], K.v);
          tx(ctx, 'u', PT.X(3) - 4, PT.Y(0) + 16, { size: 15, color: K.v });
          pv(ctx, PT, [0, 0], [1, 2], K.w);
          tx(ctx, 'v', PT.X(0.5) - 10, PT.Y(1) - 4, { size: 15, color: K.w, align: 'right' });
          pv(ctx, PT, [1, 2], [3, 0], K.d, { width: 2.6 });
          tx(ctx, 'u - v', PT.X(2) + 10, PT.Y(1) - 8, { size: 15, color: K.d, align: 'left' });
          rowsAt(ctx, [['‖u‖ = 3,  ‖v‖ = √5,  ‖u - v‖ = √8,  θ ≈ 63.4°', C.GREY_A, { font: 'math' }]], 794, 292, 0);
          fade(ctx, 0.45 + 0.55 * p.k3, () => rowsAt(ctx, [
            ['law of cosines:', K.s],
            ['‖u - v‖^{2} = 9 + 5 - 6√5 cos θ = 14 - 6 = 8', K.s, { font: 'math' }]
          ], 794, 320, 24));
          fade(ctx, p.k4, () => {
            rowsAt(ctx, [
              ['inner product:', K.v],
              ['⟨u - v, u - v⟩ = 9 + 5 - 2⟨u, v⟩ = 8', K.v, { font: 'math' }]
            ], 794, 374, 24);
            tx(ctx, '⟨u, v⟩ = 3 = ‖u‖ ‖v‖ cos θ', 794, 440, { size: 15, font: 'math', color: K.hi, bold: true });
          });
        });
        fade(ctx, p.s16, () => {
          tx(ctx, '6A.16:  arccos lives on [-1, 1]', 794, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
          const top = PG.y, bot = PG.y + PG.h;
          ctx.save(); ctx.globalAlpha *= 0.14; ctx.fillStyle = K.bad;
          ctx.fillRect(PG.x, top, PG.X(-1) - PG.x, bot - top); ctx.fillRect(PG.X(1), top, PG.x + PG.w - PG.X(1), bot - top); ctx.restore();
          rowsAt(ctx, [['out of', K.bad], ['domain', K.bad]], (PG.x + PG.X(-1)) / 2, top + 26, 17, { size: 13 });
          rowsAt(ctx, [['out of', K.bad], ['domain', K.bad]], (PG.X(1) + PG.x + PG.w) / 2, top + 26, 17, { size: 13 });
          seg(ctx, PG.x, PG.Y(0), PG.x + PG.w, PG.Y(0), C.GREY_C, { width: 1.4 });
          seg(ctx, PG.X(0), top, PG.X(0), bot, C.GREY_C, { width: 1.4 });
          seg(ctx, PG.X(-1), PG.Y(Math.PI), PG.X(1), PG.Y(Math.PI), C.GREY_D, { width: 1, dash: [3, 4] });
          for (const z of [-1, 0, 1]) tx(ctx, String(z), PG.X(z) + (z === 0 ? -8 : 0), PG.Y(0) + 13, { size: 13, font: 'sans', color: C.GREY_C });
          tx(ctx, 'π', PG.X(0) - 7, PG.Y(Math.PI) - 9, { size: 14, color: C.GREY_B, align: 'right' });
          tx(ctx, 'π/2', PG.X(0) - 7, PG.Y(Math.PI / 2) + 9, { size: 13, color: C.GREY_B, align: 'right' });
          curve(ctx, PG, z => Math.acos(Math.max(-1, Math.min(1, z))), -1, 1, K.s);
          seg(ctx, PG.X(r16), PG.Y(0), PG.X(r16), PG.Y(ac), K.hi, { width: 1.6, dash: [4, 4] });
          seg(ctx, PG.X(0), PG.Y(ac), PG.X(r16), PG.Y(ac), K.hi, { width: 1.6, dash: [4, 4] });
          dot(ctx, PG.X(r16), PG.Y(ac), K.hi, 6);
          tx(ctx, 'arccos(4/9) ≈ 1.11', PG.X(r16) + 10, PG.Y(ac) - 12, { size: 13.5, color: K.hi, align: 'left' });
          tx(ctx, '4/9', PG.X(r16) + 4, PG.Y(0) + 28, { size: 13.5, color: K.hi });
          rowsAt(ctx, [
            ['x = (1, 2, 0, 2),  y = (2, 1, 2, 0) in R^{4}', C.GREY_A, { font: 'math' }],
            ['⟨x, y⟩ = 2 + 2 = 4,   ‖x‖ = ‖y‖ = 3', C.GREY_A, { font: 'math' }],
            ['4/9 ∈ [-1, 1]:  angle ≈ 1.11 rad ≈ 63.6°', K.s],
            ['Cauchy-Schwarz:  |⟨x, y⟩| ≤ ‖x‖ ‖y‖', K.v, { font: 'math' }]
          ], 794, 318, 25);
          tx(ctx, 'so the ratio always lies in [-1, 1]', 794, 440, { size: 14, font: 'sans', color: K.hi, bold: true });
        });
      });
    }, { e1: 1, e2: 0, e3: 0, k3: 0, k4: 0, s16: 0 });
    const n = F.note(s, '(a_{1} + ⋯ + a_{n})^{2} ≤ n(a_{1}^{2} + ⋯ + a_{n}^{2}) → divide by n^{2} to get ((sum a_{k})/n)^{2} ≤ (sum a_{k}^{2})/n.');
    s.step('6A.13 Apply Cauchy-Schwarz (6.16a) in R<sup>n</sup> to a = (a<sub>1</sub>, …, a<sub>n</sub>) and e = (1, …, 1) (‖e‖<sup>2</sup> = n).', t => {
      F.say(t, n, '(a_{1} + ⋯ + a_{n})^{2} ≤ n(a_{1}^{2} + ⋯ + a_{n}^{2}) → divide by n^{2} to get ((sum a_{k})/n)^{2} ≤ (sum a_{k}^{2})/n.');
    });
    s.step('6A.14 For v ≠ 0 and ‖u‖ = 1: ‖v − v/‖v‖‖<sup>2</sup> = (‖v‖ − 1)<sup>2</sup> = ‖v‖<sup>2</sup> − 2‖v‖ + 1', t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 1.0 });
      F.say(t, n, 'While ‖v − u‖^{2} = ‖v‖^{2} − 2 Re⟨v, u⟩ + 1 ≥ ‖v‖^{2} − 2‖v‖ + 1, because Re⟨v, u⟩ ≤ ‖v‖ ‖u‖ = ‖v‖.');
    });
    s.step('6A.15 On triangle with sides u, v, u − v and included angle θ in [0, π] in R<sup>2</sup>:', t => {
      t.to(L, { e2: 0, e3: 1, k3: 1 }, { dur: 1.1 });
      F.say(t, n, 'Law of Cosines gives ‖u − v‖^{2} = ‖u‖^{2} + ‖v‖^{2} − 2‖u‖ ‖v‖ cos(θ).');
    });
    s.step('6A.15 Expand LHS via inner product: ‖u − v‖<sup>2</sup> = ⟨u-v, u-v⟩ = ‖u‖<sup>2</sup> + ‖v‖<sup>2</sup> − 2⟨u, v⟩', t => {
      t.to(L, { k4: 1 }, { dur: 1.0 });
      F.say(t, n, 'Equating the two expressions and dividing by −2 gives ⟨u, v⟩ = ‖u‖ ‖v‖ cos(θ).');
    });
    s.step('6A.16 The inverse cosine function arccos : [−1, 1] → [0, π] is only defined on [−1, 1]', t => {
      t.to(L, { s16: 1 }, { dur: 1.2 });
      F.say(t, n, 'For x, y ≠ 0 in R^{n}, Cauchy-Schwarz |⟨x, y⟩| ≤ ‖x‖ ‖y‖ guarantees −1 ≤ ⟨x, y⟩/(‖x‖ ‖y‖) ≤ 1.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 6A.17-6A.19
  (function () {
    if (!document.getElementById('s-6a17-6a19-weighted-integral-frobenius')) return;
    const s = new Scene('#s-6a17-6a19-weighted-integral-frobenius');
    F.title(s, 'Exercises 6A.17-6A.19: a weighted sum, an improper integral, and an eigenvalue bound, all by Cauchy-Schwarz');
    const PI = plane({ x: 350, y: 92, w: 262, h: 150, xr: [0.5, 6.3], yr: [-0.15, 1.1], equal: false, grid: false });
    const P1 = plane({ x: 656, y: 182, w: 128, h: 96, xr: [-0.35, 1.9], yr: [-0.3, 1.45] });
    const P2 = plane({ x: 806, y: 182, w: 128, h: 96, xr: [-0.35, 1.6], yr: [-0.3, 1.45] });
    const f = x => Math.pow(x, -3), g = x => 0.5 / (x * x), res = x => 1 / (x * x) - 0.5 / x;
    const r2 = Math.SQRT1_2;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 6A.17 with n = 3
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.v });
        tx(ctx, '6A.17 with n = 3', 166, 70, { size: 14.5, font: 'sans', color: K.v, bold: true });
        const sx = 136, cw = 50, gp = 6;
        [1, 2, 3].forEach((k, i) => tx(ctx, 'k = ' + k, sx + i * (cw + gp) + cw / 2, 96, { size: 13.5, color: C.GREY_B }));
        const rows = [
          ['a_{k}', ['1', '2', '1'], K.v, 108], ['b_{k}', ['2', '1', '3'], K.w, 142],
          ['u_{k} = √k a_{k}', ['1', '2√2', '√3'], K.v, 196], ['v_{k} = b_{k}/√k', ['2', '1/√2', '√3'], K.w, 230]
        ];
        rows.forEach(r => {
          tx(ctx, r[0], sx - 10, r[3] + 14, { size: 14.5, color: r[2], align: 'right' });
          slots(ctx, sx, r[3], r[1], { cw, ch: 28, gap: gp, size: 14, color: r[2] });
        });
        tx(ctx, 'a_{k}b_{k} = u_{k}v_{k}', 166, 184, { size: 13.5, color: C.GREY_B });
        rowsAt(ctx, [
          ['⟨u, v⟩ = Σ a_{k}b_{k} = 2 + 2 + 3 = 7', C.GREY_A, { font: 'math' }],
          ['‖u‖^{2} = Σ k a_{k}^{2} = 1 + 8 + 3 = 12', K.v, { font: 'math' }],
          ['‖v‖^{2} = Σ b_{k}^{2}/k = 4 + 1/2 + 3 = 7.5', K.w, { font: 'math' }]
        ], 166, 278, 24);
        const bx = 34, sc = 2.8;
        tx(ctx, '⟨u, v⟩^{2} = 49', bx, 352, { size: 14, color: K.s, align: 'left' });
        bar(ctx, bx, 362, 49 * sc, 14, K.s);
        tx(ctx, '‖u‖^{2} ‖v‖^{2} = 12 · 7.5 = 90', bx, 392, { size: 14, color: K.s, align: 'left' });
        bar(ctx, bx, 402, 90 * sc, 14, K.s);
        tx(ctx, '49 ≤ 90:  Cauchy-Schwarz in R^{3}', 166, 444, { size: 14, font: 'sans', color: K.v, bold: true });
      });
      // ---- middle: 6A.18
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.s });
        tx(ctx, '6A.18 with f(x) = x^{-3} on [1, ∞)', 480, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
        // shaded integral of f over [1, 4]
        fade(ctx, 0.35 + 0.65 * p.k2, () => {
          ctx.save(); ctx.beginPath(); ctx.moveTo(PI.X(1), PI.Y(0));
          for (let i = 0; i <= 80; i++) { const z = 1 + 3 * i / 80; ctx.lineTo(PI.X(z), PI.Y(f(z))); }
          ctx.lineTo(PI.X(4), PI.Y(0)); ctx.closePath(); ctx.globalAlpha *= 0.25; ctx.fillStyle = K.v; ctx.fill(); ctx.restore();
          seg(ctx, PI.X(4), PI.Y(-0.1), PI.X(4), PI.Y(0.7), K.hi, { width: 1.6, dash: [5, 4] });
          tx(ctx, 'b = 4', PI.X(4), PI.Y(0.78), { size: 13.5, color: K.hi });
        });
        seg(ctx, PI.x, PI.Y(0), PI.x + PI.w, PI.Y(0), C.GREY_C, { width: 1.4 });
        seg(ctx, PI.X(1), PI.y, PI.X(1), PI.y + PI.h, C.GREY_D, { width: 1 });
        for (const z of [1, 2, 3, 4, 5, 6]) tx(ctx, String(z), PI.X(z), PI.Y(0) + 26, { size: 12.5, font: 'sans', color: C.GREY_C });
        tx(ctx, '1', PI.X(1) - 6, PI.Y(1), { size: 12.5, font: 'sans', color: C.GREY_C, align: 'right' });
        seg(ctx, PI.X(1) - 3, PI.Y(1), PI.X(1) + 3, PI.Y(1), C.GREY_C, { width: 1.2 });
        curve(ctx, PI, g, 1, 6.3, K.s, { width: 2, dash: [6, 4] });
        curve(ctx, PI, f, 1, 6.3, K.v);
        fade(ctx, p.k3, () => curve(ctx, PI, res, 1, 6.3, K.bad, { width: 2.2 }));
        // legend
        seg(ctx, 350, 266, 368, 266, K.v, { width: 2.6 }); tx(ctx, 'f', 374, 266, { size: 14, color: K.v, align: 'left' });
        seg(ctx, 400, 266, 418, 266, K.s, { width: 2, dash: [6, 4] }); tx(ctx, 'c/x^{2}, c = 1/2', 424, 266, { size: 14, color: K.s, align: 'left' });
        fade(ctx, p.k3, () => { seg(ctx, 526, 266, 544, 266, K.bad, { width: 2.2 }); tx(ctx, 'x f - c/x', 550, 266, { size: 14, color: K.bad, align: 'left' }); });
        fade(ctx, 0.45 + 0.55 * p.k2, () => rowsAt(ctx, [
          ['(∫_{1}^{4} f)^{2} = 0.2197', K.v, { font: 'math' }],
          ['≤ (1 - 1/4) ∫_{1}^{4} x^{2}f^{2} = 0.2461', K.v, { font: 'math' }],
          ['b → ∞:  (1/2)^{2} = 1/4 ≤ ∫_{1}^{∞} x^{-4} = 1/3', K.s, { font: 'math' }]
        ], 480, 296, 25));
        fade(ctx, p.k3, () => {
          rowsAt(ctx, [
            ['c = ∫ f = 1/2:   ∫ (x f - c/x)^{2}', K.bad, { font: 'math' }],
            ['= 1/3 - 1/2 + 1/4 = 1/12 > 0', K.bad, { font: 'math' }]
          ], 480, 376, 24);
          tx(ctx, 'finite equality only for f = c/x^{2}, c ≥ 0', 480, 444, { size: 14, font: 'sans', color: K.s, bold: true });
        });
      });
      // ---- right: 6A.19
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.eig });
        tx(ctx, '6A.19:  A = M(T) in the basis v_{1}, v_{2}', 794, 70, { size: 14.5, font: 'sans', color: K.eig, bold: true });
        tx(ctx, 'A =', 698, 116, { size: 15, color: K.T, align: 'right' });
        const hl = p.k5 > 0.02;
        matrix(ctx, 704, 88, [['1', '2'], ['0', '3']], { cw: 36, ch: 28, size: 15,
          bg: hl ? ((r) => (r === 0 ? K.hi : K.w)) : null });
        rowsAt(ctx, [
          ['eigenvalues 1 and 3', K.eig],
          ['Σ |A_{j,k}|^{2} = 1 + 4 + 0 + 9 = 14', K.T, { font: 'math' }]
        ], 856, 104, 24);
        // left mini plane: the basis as given; right mini plane: declared orthonormal
        const b1 = [1, 0], b2 = [0.6, 0.9], uo = [(b1[0] + b2[0]) * r2, (b1[1] + b2[1]) * r2];
        P1.draw(ctx);
        pv(ctx, P1, [0, 0], b1, K.v, { width: 2.4, head: 8 }); tx(ctx, 'v_{1}', P1.X(1), P1.Y(0) + 14, { size: 13.5, color: K.v });
        pv(ctx, P1, [0, 0], b2, K.v, { width: 2.4, head: 8 }); tx(ctx, 'v_{2}', P1.X(0.6) - 6, P1.Y(0.9) - 8, { size: 13.5, color: K.v, align: 'right' });
        pv(ctx, P1, [0, 0], uo, K.eig, { width: 2.4, head: 8 }); tx(ctx, 'u', P1.X(uo[0]) + 6, P1.Y(uo[1]) - 6, { size: 14, color: K.eig, align: 'left' });
        fade(ctx, 0.4 + 0.6 * p.k4, () => {
          P2.draw(ctx);
          ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 1.6; ctx.setLineDash([4, 4]); ctx.beginPath();
          ctx.arc(P2.X(0), P2.Y(0), P2.k, 0, -Math.PI / 2, true); ctx.stroke(); ctx.restore();
          pv(ctx, P2, [0, 0], [1, 0], K.v, { width: 2.4, head: 8 }); tx(ctx, 'v_{1}', P2.X(1), P2.Y(0) + 14, { size: 13.5, color: K.v });
          pv(ctx, P2, [0, 0], [0, 1], K.v, { width: 2.4, head: 8 }); tx(ctx, 'v_{2}', P2.X(0) - 6, P2.Y(1) + 2, { size: 13.5, color: K.v, align: 'right' });
          rightMark(ctx, P2, [0, 0], [1, 0], [0, 1], C.GREY_B, 9);
          pv(ctx, P2, [0, 0], [r2, r2], K.eig, { width: 2.4, head: 8 }); tx(ctx, 'u', P2.X(r2) + 6, P2.Y(r2) - 6, { size: 14, color: K.eig, align: 'left' });
          bow(ctx, 762, 176, 834, 176, K.U, { bend: -10, width: 1.8, head: 7 });
          tx(ctx, 'declare orthonormal', 798, 156, { size: 13, font: 'sans', color: K.U });
        });
        fade(ctx, 0.45 + 0.55 * p.k4, () => rowsAt(ctx, [
          ['u = c_{1}v_{1} + c_{2}v_{2},  c = (1, 1)/√2', K.eig, { font: 'math' }],
          ['Tu = 3u:   3c_{j} = Σ_{k} A_{j,k}c_{k}', C.GREY_A, { font: 'math' }]
        ], 794, 296, 24));
        fade(ctx, p.k5, () => {
          rowsAt(ctx, [
            ['row 1:  |3c_{1}|^{2} = 4.5 ≤ (1 + 4) · 1 = 5', K.hi, { font: 'math' }],
            ['row 2:  |3c_{2}|^{2} = 4.5 ≤ (0 + 9) · 1 = 9', K.w, { font: 'math' }],
            ['sum:  |λ|^{2} = 9 ≤ 14', K.eig, { font: 'math' }]
          ], 794, 352, 24);
          tx(ctx, '|λ|^{2} ≤ Σ_{j,k} |A_{j,k}|^{2} for every eigenvalue', 794, 444, { size: 13.5, font: 'sans', color: K.eig, bold: true });
        });
      });
    }, { e1: 1, e2: 0, e3: 0, k2: 0, k3: 0, k4: 0, k5: 0 });
    const n = F.note(s, '(Σ_{k=1}^{n} a_{k} b_{k})^{2} = ⟨u, v⟩^{2} ≤ ‖u‖^{2} ‖v‖^{2} = (Σ_{k=1}^{n} k a_{k}^{2})(Σ_{k=1}^{n} b_{k}^{2} / k).');
    s.step('6A.17 Factor a<sub>k</sub> b<sub>k</sub> = (√(k) a<sub>k</sub>)(b<sub>k</sub> / √(k)) for k = 1, …, n and apply Cauchy-Schwarz (6.16a) in R<sup>n</sup>.', t => {
      F.say(t, n, '(Σ_{k=1}^{n} a_{k} b_{k})^{2} = ⟨u, v⟩^{2} ≤ ‖u‖^{2} ‖v‖^{2} = (Σ_{k=1}^{n} k a_{k}^{2})(Σ_{k=1}^{n} b_{k}^{2} / k).');
    });
    s.step('6A.18(a) On each finite interval [1, b] (b &gt; 1), apply CS on C[1, b] to g(x) = x f(x) and h(x) = 1/x.', t => {
      t.to(L, { e1: 0, e2: 1, k2: 1 }, { dur: 1.1 });
      F.say(t, n, '(∫_{1}^{b} f(x) dx)^{2} ≤ (∫_{1}^{b} x^{2} f(x)^{2} dx)(∫_{1}^{b} x^{−2} dx) = (1 − 1/b) ∫_{1}^{b} x^{2} f^{2}; let b → ∞.');
    });
    s.step('6A.18(b) If ∫<sub>1</sub><sup>∞</sup> x<sup>2</sup> f(x)<sup>2</sup> dx &lt; ∞ and equality holds, note ∫<sub>1</sub><sup>∞</sup> (x f(x) − c/x)<sup>2</sup> dx = ∫<sub>1</sub><sup>∞</sup> x<sup>2</sup> f<sup>2</sup> − 2c ∫<sub>1</sub><sup>∞</sup> f + c<sup>2</sup> for every c.', t => {
      t.to(L, { k3: 1 }, { dur: 1.1 });
      F.say(t, n, 'Setting c = ∫_{1}^{∞} f ≥ 0 makes ∫_{1}^{∞} (x f(x) − c/x)^{2} dx = 0 ⇒ f(x) = c/x^{2}.');
    });
    s.step('6A.19 Notice V in 6A.19 has no given inner product (or we ignore it): define ⟨sum x<sub>k</sub> v<sub>k</sub>, sum y<sub>k</sub> v<sub>k</sub>⟩ = sum x<sub>k</sub> conj(y<sub>k</sub>), making v<sub>1</sub>, …, v<sub>n</sub> orthonormal.', t => {
      t.to(L, { e2: 0, e3: 1, k4: 1 }, { dur: 1.2 });
      F.say(t, n, 'Let Tu = λ u with u = sum c_{k} v_{k} and ‖u‖_{B}^{2} = sum |c_{k}|^{2} = 1; then λ c_{j} = Σ_{k} A_{j,k} c_{k}.');
    });
    s.step('6A.19 Apply Cauchy-Schwarz on C<sup>n</sup> to each row j: |λ c<sub>j</sub>|<sup>2</sup> ≤ (Σ<sub>k</sub> |A<sub>j,k</sub>|<sup>2</sup>)(Σ<sub>k</sub> |c<sub>k</sub>|<sup>2</sup>) = Σ<sub>k</sub> |A<sub>j,k</sub>|<sup>2</sup>.', t => {
      t.to(L, { k5: 1 }, { dur: 1.0 });
      F.say(t, n, 'Sum over j = 1, …, n: |λ|^{2} Σ_{j} |c_{j}|^{2} = |λ|^{2} ≤ Σ_{j=1}^{n} Σ_{k=1}^{n} |A_{j,k}|^{2}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 6A.20-6A.22
  (function () {
    if (!document.getElementById('s-6a20-6a22-reverse-triangle-parallelogram')) return;
    const s = new Scene('#s-6a20-6a22-reverse-triangle-parallelogram');
    F.title(s, 'Exercises 6A.20-6A.22: the reverse triangle inequality and two uses of the parallelogram equality');
    const P20 = plane({ x: 30, y: 84, w: 272, h: 170, xr: [-0.4, 3.6], yr: [-0.4, 2.4] });
    const P21 = plane({ x: 344, y: 82, w: 272, h: 214, xr: [-2.1, 3.5], yr: [-0.5, 4.2] });
    const vy = 8 * Math.SQRT2 / 3, U = [3, 0], V = [-5 / 3, vy], S = [4 / 3, vy];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 6A.20
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 300, 422, { color: K.v });
        tx(ctx, '6A.20:  u = (3, 1),  v = (1, 2)', 166, 70, { size: 14.5, font: 'sans', color: K.v, bold: true });
        P20.draw(ctx);
        pv(ctx, P20, [0, 0], [3, 1], K.v);
        tx(ctx, 'u', P20.X(3) + 10, P20.Y(1) + 2, { size: 15, color: K.v, align: 'left' });
        pv(ctx, P20, [0, 0], [1, 2], K.w);
        tx(ctx, 'v', P20.X(0.5) - 10, P20.Y(1) - 2, { size: 15, color: K.w, align: 'right' });
        pv(ctx, P20, [1, 2], [3, 1], K.d, { width: 2.6 });
        tx(ctx, 'u - v', P20.X(2) + 8, P20.Y(1.5) - 10, { size: 15, color: K.d, align: 'left' });
        const bx = 34, sc = 50;
        tx(ctx, '‖u‖ = √10 ≈ 3.16', bx, 274, { size: 13.5, color: K.v, align: 'left' });
        bar(ctx, bx, 284, Math.sqrt(10) * sc, 13, K.v);
        tx(ctx, '‖u - v‖ + ‖v‖ = √5 + √5 ≈ 4.47', bx, 314, { size: 13.5, color: C.GREY_A, align: 'left' });
        bar(ctx, bx, 324, Math.sqrt(5) * sc, 13, K.d);
        bar(ctx, bx + Math.sqrt(5) * sc, 324, Math.sqrt(5) * sc, 13, K.w);
        tx(ctx, '‖u‖ - ‖v‖ ≈ 3.16 - 2.24 = 0.93', bx, 354, { size: 13.5, color: K.s, align: 'left' });
        bar(ctx, bx, 364, (Math.sqrt(10) - Math.sqrt(5)) * sc, 13, K.s);
        tx(ctx, '‖u - v‖ = √5 ≈ 2.24', bx, 394, { size: 13.5, color: K.d, align: 'left' });
        bar(ctx, bx, 404, Math.sqrt(5) * sc, 13, K.d);
        tx(ctx, '| ‖u‖ - ‖v‖ | ≤ ‖u - v‖', 166, 446, { size: 15, font: 'math', color: K.v, bold: true });
      });
      // ---- middle: 6A.21
      emph(ctx, p.e2, () => {
        panel(ctx, 330, 50, 300, 422, { color: K.s });
        tx(ctx, '6A.21:  ‖u‖ = 3,  ‖u + v‖ = 4,  ‖u - v‖ = 6', 480, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
        P21.draw(ctx);
        seg(ctx, P21.X(U[0]), P21.Y(U[1]), P21.X(S[0]), P21.Y(S[1]), K.w, { width: 1.6, dash: [5, 4] });
        seg(ctx, P21.X(V[0]), P21.Y(V[1]), P21.X(S[0]), P21.Y(S[1]), K.v, { width: 1.6, dash: [5, 4] });
        pv(ctx, P21, [0, 0], U, K.v);
        tx(ctx, 'u', P21.X(1.5), P21.Y(0) + 15, { size: 15, color: K.v });
        pv(ctx, P21, [0, 0], V, K.w);
        pv(ctx, P21, [0, 0], S, K.hi, { width: 2.6 });
        tx(ctx, 'u + v:  4', P21.X(S[0]) + 10, P21.Y(4.0), { size: 14, color: K.hi, align: 'left' });
        pv(ctx, P21, V, U, K.d, { width: 2.6 });
        tx(ctx, 'u - v:  6', P21.X(-0.75), P21.Y(3.46), { size: 14, color: K.d, align: 'left' });
        fade(ctx, 1 - p.k3, () => tx(ctx, 'v:  ?', P21.X(-0.85) - 10, P21.Y(1.9), { size: 15, color: K.w, align: 'right' }));
        fade(ctx, p.k3, () => tx(ctx, 'v:  √17', P21.X(-0.85) - 10, P21.Y(1.9), { size: 15, color: K.w, align: 'right' }));
        rowsAt(ctx, [
          ['‖u + v‖^{2} + ‖u - v‖^{2} = 2(‖u‖^{2} + ‖v‖^{2})', C.GREY_A, { font: 'math' }],
          ['16 + 36 = 52 = 18 + 2‖v‖^{2}', K.s, { font: 'math' }]
        ], 480, 318, 25);
        fade(ctx, p.k3, () => {
          rowsAt(ctx, [
            ['2‖v‖^{2} = 34,   ‖v‖^{2} = 17', K.s, { font: 'math' }],
            ['drawn: u = (3, 0),  v = (-5/3, 8√2/3)', K.w, { font: 'math' }]
          ], 480, 368, 25);
          tx(ctx, '‖v‖ = √17 ≈ 4.12', 480, 444, { size: 15, font: 'math', color: K.s, bold: true });
        });
      });
      // ---- right: 6A.22, drawn with a = ‖u + v‖ = 4 and b = ‖u - v‖ = 6 from 6A.21
      emph(ctx, p.e3, () => {
        panel(ctx, 644, 50, 300, 422, { color: K.T });
        tx(ctx, '6A.22 with a = ‖u + v‖ = 4,  b = ‖u - v‖ = 6', 794, 70, { size: 14, font: 'sans', color: K.T, bold: true });
        const q = 13, x0 = 662, y1 = 178, y2 = 284;
        const sq = (x, y, w, h, col, lab) => {
          ctx.save(); ctx.globalAlpha *= 0.18; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.restore();
          ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.strokeRect(x, y, w, h); ctx.restore();
          if (lab) tx(ctx, lab, x + w / 2, y + h / 2, { size: 14, color: col });
        };
        sq(x0, y1 - 6 * q, 6 * q, 6 * q, K.s, 'b^{2} = 36');
        sq(x0 + 6 * q + 8, y1 - 4 * q, 4 * q, 4 * q, K.s, '16');
        tx(ctx, 'a^{2} + b^{2}', 872, 122, { size: 14, color: K.s });
        tx(ctx, '= 52', 872, 146, { size: 14, color: K.s });
        sq(x0, y2 - 6 * q, 4 * q, 6 * q, K.T, '24');
        sq(x0 + 4 * q + 6, y2 - 6 * q, 4 * q, 6 * q, K.T, '24');
        fade(ctx, 0.4 + 0.6 * p.k4, () => {
          sq(x0 + 8 * q + 14, y2 - 2 * q, 2 * q, 2 * q, K.hi, '4');
          tx(ctx, '2ab + (b - a)^{2}', 872, 228, { size: 14, color: K.T });
          tx(ctx, '= 48 + 4', 872, 252, { size: 14, color: K.T });
        });
        fade(ctx, 0.45 + 0.55 * p.k4, () => rowsAt(ctx, [
          ['(a - b)^{2} = 4 ≥ 0, so 2ab ≤ a^{2} + b^{2}', K.T, { font: 'math' }],
          ['2 · 4 · 6 = 48 ≤ 16 + 36 = 52', K.T, { font: 'math' }]
        ], 794, 312, 25));
        fade(ctx, p.k5, () => {
          rowsAt(ctx, [
            ['a^{2} + b^{2} = 2(‖u‖^{2} + ‖v‖^{2}) = 2(9 + 17)', K.s, { font: 'math' }],
            ['‖u + v‖ ‖u - v‖ = 24 ≤ 26 = ‖u‖^{2} + ‖v‖^{2}', K.hi, { font: 'math' }]
          ], 794, 370, 25);
          tx(ctx, 'equality iff ‖u + v‖ = ‖u - v‖', 794, 444, { size: 14, font: 'sans', color: K.T, bold: true });
        });
      });
    }, { e1: 1, e2: 0, e3: 0, k3: 0, k4: 0, k5: 0 });
    const n = F.note(s, 'Swap u and v (using ‖v − u‖ = |−1| ‖u − v‖ = ‖u − v‖, 6.9b): ‖v‖ − ‖u‖ ≤ ‖u − v‖ as well.');
    s.step('6A.20 Write u = (u − v) + v and apply Triangle Inequality (6.17): ‖u‖ ≤ ‖u − v‖ + ‖v‖, so ‖u‖ − ‖v‖ ≤ ‖u − v‖.', t => {
      F.say(t, n, 'Swap u and v (using ‖v − u‖ = |−1| ‖u − v‖ = ‖u − v‖, 6.9b): ‖v‖ − ‖u‖ ≤ ‖u − v‖ as well.');
    });
    s.step('6A.21 Substitute ‖u‖ = 3, ‖u + v‖ = 4, ‖u − v‖ = 6 into Parallelogram Equality (6.21).', t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 1.0 });
      F.say(t, n, '4^{2} + 6^{2} = 2(3^{2} + ‖v‖^{2}) ⇒ 16 + 36 = 52 = 18 + 2‖v‖^{2}.');
    });
    s.step('6A.21 Solve for ‖v‖ ≥ 0: 2‖v‖<sup>2</sup> = 34 ⇒ ‖v‖<sup>2</sup> = 17 ⇒ ‖v‖ = √(17)', t => {
      t.to(L, { k3: 1 }, { dur: 1.0 });
      F.say(t, n, '(Realizable in R^{2}: e.g. u = (3, 0) and v = (−5/3, 8·√(2)/3) have ‖v‖^{2} = 17, ‖u + v‖ = 4, ‖u − v‖ = 6.)');
    });
    s.step('6A.22 Start from elementary nonnegativity (‖u + v‖ − ‖u − v‖)<sup>2</sup> ≥ 0:', t => {
      t.to(L, { e2: 0, e3: 1, k4: 1 }, { dur: 1.1 });
      F.say(t, n, 'Expand to get 2‖u + v‖ ‖u − v‖ ≤ ‖u + v‖^{2} + ‖u − v‖^{2}.');
    });
    s.step('6A.22 Substitute Parallelogram Equality ‖u + v‖<sup>2</sup> + ‖u − v‖<sup>2</sup> = 2(‖u‖<sup>2</sup> + ‖v‖<sup>2</sup>) and divide by 2.', t => {
      t.to(L, { k5: 1 }, { dur: 1.0 });
      F.say(t, n, '‖u + v‖ ‖u − v‖ ≤ ‖u‖^{2} + ‖v‖^{2} (with equality iff ‖u + v‖ = ‖u − v‖).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 6A.23
  (function () {
    if (!document.getElementById('s-6a23-sign-averaging-bound')) return;
    const s = new Scene('#s-6a23-sign-averaging-bound');
    F.title(s, 'Exercise 6A.23: signs a_{k} = ±1 with ‖a_{1}v_{1} + .. + a_{m}v_{m}‖ ≤ √m, shown for m = 4 unit vectors in R^{2}');
    const PL = plane({ x: 30, y: 80, w: 432, h: 262, xr: [-3.4, 3.4], yr: [-2.15, 2.15] });
    const PS = plane({ x: 500, y: 82, w: 214, h: 214, xr: [-2.8, 2.8], yr: [-2.8, 2.8] });
    const V = [[1, 0], [0.6, 0.8], [-0.8, 0.6], [0, 1]];
    const A = [1, -1, 1, 1];
    const S = [[0, 0]];
    A.forEach((a, i) => S.push([S[i][0] + a * V[i][0], S[i][1] + a * V[i][1]]));
    // all 16 sign sums, sorted by squared norm
    const all = [];
    for (let m = 0; m < 16; m++) {
      const sg = [0, 1, 2, 3].map(i => ((m >> i) & 1 ? -1 : 1));
      const x = sg.reduce((acc, g, i) => acc + g * V[i][0], 0), y = sg.reduce((acc, g, i) => acc + g * V[i][1], 0);
      all.push({ x, y, q: x * x + y * y });
    }
    all.sort((a, b) => a.q - b.q);
    const segLab = ['v_{1}', '-v_{2}', '+v_{3}', '+v_{4}'];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: greedy construction
      emph(ctx, p.e1, () => {
        panel(ctx, 16, 50, 460, 422, { color: K.U });
        tx(ctx, 'Method 1: greedy signs with ‖s_{k}‖^{2} ≤ k', 246, 70, { size: 14.5, font: 'sans', color: K.U, bold: true });
        PL.draw(ctx);
        [1, Math.SQRT2, Math.sqrt(3), 2].forEach((r, i) => {
          circ(ctx, PL, 0, 0, r, K.s, { width: 1.3, dash: [4, 5] });
          const an = (30 + 12 * i) * Math.PI / 180;
          tx(ctx, ['1', '√2', '√3', '2'][i], PL.X(r * Math.cos(an)) + 5, PL.Y(r * Math.sin(an)) - 7, { size: 13, color: K.s, align: 'left' });
        });
        // path of partial sums: segments 1, 2 shown from the start, 3 and 4 when chosen
        const g = [1, 1, p.g3, p.g4];
        for (let i = 0; i < 4; i++) {
          if (g[i] <= 0.001) continue;
          pv(ctx, PL, S[i], S[i + 1], K.v, { u: g[i], width: 2.8 });
          if (g[i] > 0.6) {
            const mx = (S[i][0] + S[i + 1][0]) / 2, my = (S[i][1] + S[i + 1][1]) / 2;
            const off = [[0, 14], [16, 0], [0, -14], [-10, 0]][i];
            tx(ctx, segLab[i], PL.X(mx) + off[0], PL.Y(my) + off[1], { size: 14, color: K.v, align: i === 3 ? 'right' : i === 1 ? 'left' : 'center' });
          }
        }
        for (let i = 1; i <= 4; i++) {
          const a = i <= 2 ? 1 : i === 3 ? p.g3 : p.g4;
          fade(ctx, a, () => {
            dot(ctx, PL.X(S[i][0]), PL.Y(S[i][1]), K.hi, 5);
            const off = [null, [8, -10, 'left'], [8, 12, 'left'], [-8, 12, 'right'], [-8, -10, 'right']][i];
            tx(ctx, 's_{' + i + '}', PL.X(S[i][0]) + off[0], PL.Y(S[i][1]) + off[1], { size: 14, color: K.hi, align: off[2] });
          });
        }
        // the comparison at m = 3: s = s_2 against s + v_3 and s - v_3
        fade(ctx, p.cmp, () => {
          const s2 = S[2], v3 = V[2], sp = [s2[0] + v3[0], s2[1] + v3[1]], sm = [s2[0] - v3[0], s2[1] - v3[1]];
          seg(ctx, PL.X(0), PL.Y(0), PL.X(v3[0]), PL.Y(v3[1]), C.GREY_C, { width: 1.3, dash: [4, 4] });
          seg(ctx, PL.X(v3[0]), PL.Y(v3[1]), PL.X(sp[0]), PL.Y(sp[1]), C.GREY_C, { width: 1.3, dash: [4, 4] });
          pv(ctx, PL, [0, 0], s2, K.hi, { width: 2.2 });
          pv(ctx, PL, [0, 0], sm, K.bad, { width: 2.2, dash: [6, 4] });
          tx(ctx, '‖s - v_{3}‖^{2} = 3.4', PL.X(sm[0]) + 8, PL.Y(sm[1]) + 4, { size: 13.5, color: K.bad, align: 'left' });
          pv(ctx, PL, [0, 0], sp, K.s, { width: 2.6 });
          tx(ctx, '‖s + v_{3}‖^{2} = 0.2', PL.X(-1.0), PL.Y(-0.55) - 2, { size: 13.5, color: K.s, align: 'right' });
        });
        fade(ctx, p.g4, () => {
          pv(ctx, PL, [0, 0], S[4], K.hi, { width: 2.4, dash: [6, 4] });
        });
        tx(ctx, 'v_{1} = (1, 0),  v_{2} = (0.6, 0.8),  v_{3} = (-0.8, 0.6),  v_{4} = (0, 1),  each of norm 1', 246, 362, { size: 13, color: C.GREY_B });
        fade(ctx, (1 - p.cmp) * (1 - p.g3), () => rowsAt(ctx, [
          ['s_{1} = v_{1},  ‖s_{1}‖ = 1 ≤ √1;   ⟨s_{1}, v_{2}⟩ = 0.6 > 0, so a_{2} = -1', K.hi, { font: 'math' }],
          ['s_{2} = v_{1} - v_{2} = (0.4, -0.8),   ‖s_{2}‖^{2} = 0.8 ≤ 2', K.hi, { font: 'math' }]
        ], 246, 392, 25));
        fade(ctx, p.cmp * (1 - p.g3), () => rowsAt(ctx, [
          ['m = 3, s = s_{2}:  ‖s + v_{3}‖^{2} + ‖s - v_{3}‖^{2} = 0.2 + 3.4 = 3.6', C.GREY_A, { font: 'math' }],
          ['= 2(‖s‖^{2} + ‖v_{3}‖^{2}) = 2(0.8 + 1);   the smaller one 0.2 ≤ 1.8 ≤ 3', K.s, { font: 'math' }]
        ], 246, 392, 25));
        fade(ctx, p.g3, () => rowsAt(ctx, [
          ['⟨s_{2}, v_{3}⟩ = -0.8 ≤ 0, so a_{3} = 1;   ⟨s_{3}, v_{4}⟩ = -0.2 ≤ 0, so a_{4} = 1', C.GREY_A, { font: 'math' }],
          ['a = (1, -1, 1, 1):   ‖s_{4}‖^{2} = 0.8 ≤ 4,  so  ‖s_{4}‖ ≤ 2 = √4', K.s, { font: 'math' }]
        ], 246, 392, 25));
        tx(ctx, 'each sign keeps ‖s_{k}‖^{2} ≤ (k - 1) + 1 = k', 246, 448, { size: 14, font: 'sans', color: K.U, bold: true });
      });
      // ---- right: averaging over all 16 sign tuples
      emph(ctx, p.e2, () => {
        panel(ctx, 490, 50, 454, 422, { color: K.T });
        tx(ctx, 'Method 2: average over all 2^{4} = 16 sign tuples', 717, 70, { size: 14.5, font: 'sans', color: K.T, bold: true });
        PS.draw(ctx);
        circ(ctx, PS, 0, 0, 2, K.s, { width: 1.6, dash: [5, 4] });
        tx(ctx, 'radius √4', PS.X(1.42) + 4, PS.Y(-1.42) + 14, { size: 13, color: K.s, align: 'left' });
        all.forEach(d => dot(ctx, PS.X(d.x), PS.Y(d.y), d.q <= 4 ? K.s : K.v, 4.5));
        // bar chart of the 16 squared norms
        const bx = 730, by = 290, bw = 10, bg = 2.6, hs = 25;
        fade(ctx, 0.3 + 0.7 * p.m5, () => {
          seg(ctx, bx - 4, by, bx + 16 * (bw + bg), by, C.GREY_C, { width: 1.3 });
          all.forEach((d, i) => {
            const h = d.q * hs;
            ctx.save(); ctx.globalAlpha *= 0.6; ctx.fillStyle = d.q <= 4 ? K.s : K.v; ctx.fillRect(bx + i * (bw + bg), by - h, bw, h); ctx.restore();
          });
          seg(ctx, bx - 6, by - 4 * hs, bx + 16 * (bw + bg) + 2, by - 4 * hs, K.T, { width: 2, dash: [6, 4] });
          tx(ctx, 'average 4', bx + 16 * (bw + bg) - 2, by - 4 * hs - 12, { size: 13.5, color: K.T, align: 'right' });
          tx(ctx, '0.8', bx + 2 * (bw + bg), by - 0.8 * hs - 12, { size: 13, color: K.s });
          tx(ctx, '7.2', bx + 14 * (bw + bg), by - 7.2 * hs - 10, { size: 13, color: K.v });
          tx(ctx, '‖Σ a_{k}v_{k}‖^{2}, sorted', bx + 100, by + 14, { size: 13, color: C.GREY_B });
        });
        fade(ctx, 0.45 + 0.55 * p.m4, () => rowsAt(ctx, [
          ['Σ_{a} ‖Σ_{k} a_{k}v_{k}‖^{2} = Σ_{j,k} ⟨v_{j}, v_{k}⟩ Σ_{a} a_{j}a_{k}', C.GREY_A, { font: 'math' }]
        ], 717, 334, 0));
        fade(ctx, p.m5, () => {
          rowsAt(ctx, [
            ['j ≠ k:  a_{j}a_{k} = 1 for 8 tuples and -1 for 8, sum 0', C.GREY_A, { font: 'math' }],
            ['j = k:  Σ_{a} a_{k}^{2} = 16,  so the average is Σ ‖v_{k}‖^{2} = 4', K.T, { font: 'math' }],
            ['min = 0.8 ≤ average = 4,  at a = ±(1, -1, 1, 1)', K.s, { font: 'math' }]
          ], 717, 364, 25);
          tx(ctx, 'some sign tuple sits at or below the average m', 717, 448, { size: 14, font: 'sans', color: K.T, bold: true });
        });
      });
    }, { e1: 1, e2: 0, cmp: 0, g3: 0, g4: 0, m4: 0, m5: 0 });
    const n = F.note(s, 'Inductive step: suppose s = a_{1} v_{1} + ⋯ + a_{m−1} v_{m−1} satisfies ‖s‖^{2} ≤ m − 1.');
    s.step('6A.23 Method 1 (Constructive greedy induction on m): base m = 1 takes a<sub>1</sub> = 1, giving ‖a<sub>1</sub> v<sub>1</sub>‖ = ‖v<sub>1</sub>‖ ≤ 1 = √(1).', t => {
      F.say(t, n, 'Inductive step: suppose s = a_{1} v_{1} + ⋯ + a_{m−1} v_{m−1} satisfies ‖s‖^{2} ≤ m − 1.');
    });
    s.step('6A.23 Compare a<sub>m</sub> = +1 and a<sub>m</sub> = −1 using Parallelogram Equality ‖s + v<sub>m</sub>‖<sup>2</sup> + ‖s − v<sub>m</sub>‖<sup>2</sup> = 2(‖s‖<sup>2</sup> + ‖v<sub>m</sub>‖<sup>2</sup>).', t => {
      t.to(L, { cmp: 1 }, { dur: 1.1 });
      F.say(t, n, 'At least one of ‖s + v_{m}‖^{2}, ‖s − v_{m}‖^{2} is ≤ their average ‖s‖^{2} + ‖v_{m}‖^{2} ≤ (m − 1) + 1 = m.');
    });
    s.step('6A.23 Equivalently, pick a<sub>m</sub> ∈ {1, −1} so a<sub>m</sub> Re⟨s, v<sub>m</sub>⟩ ≤ 0; taking square roots at the last step gives ‖a<sub>1</sub> v<sub>1</sub> + ⋯ + a<sub>m</sub> v<sub>m</sub>‖ ≤ √(m).', t => {
      t.to(L, { cmp: 0, g3: 1 }, { dur: 1.0 });
      t.then(0.1);
      t.to(L, { g4: 1 }, { dur: 0.9 });
      F.say(t, n, 'Finds an explicit valid sign vector in O(m) inner products.');
    });
    s.step('6A.23 Method 2 (Probabilistic / averaging over all 2<sup>m</sup> sign tuples a ∈ {1, −1}<sup>m</sup>):', t => {
      t.to(L, { e1: 0, e2: 1, m4: 1 }, { dur: 1.1 });
      F.say(t, n, 'Expand Σ_{a in {1,−1}m} ‖Σ_{k} a_{k} v_{k}‖^{2} = Σ_{j,k} ⟨v_{j}, v_{k}⟩ Σ_{a} a_{j} a_{k}.');
    });
    s.step('6A.23 For j ≠ k, Σ<sub>a</sub> a<sub>j</sub> a<sub>k</sub> = 0; for j = k, Σ<sub>a</sub> a<sub>k</sub><sup>2</sup> = 2<sup>m</sup> → average squared norm = Σ<sub>k</sub> ‖v<sub>k</sub>‖<sup>2</sup> ≤ m.', t => {
      t.to(L, { m5: 1 }, { dur: 1.1 });
      F.say(t, n, 'Since the minimum over {1, −1}^{m} is ≤ the average, some a ∈ {1, −1}^{m} has ‖sum a_{k} v_{k}‖^{2} ≤ m.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 6A.24
  (function () {
    if (!document.getElementById('s-6a24-max-norm-parallelogram-refutation')) return;
    const s = new Scene('#s-6a24-max-norm-parallelogram-refutation');
    F.title(s, 'Exercise 6A.24: the max norm breaks the parallelogram equality, so no inner product gives it');
    const P = plane({ x: 40, y: 84, w: 412, h: 290, xr: [-1.9, 1.9], yr: [-1.55, 1.55] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the unit ball of the max norm
      panel(ctx, 16, 50, 460, 422, { color: K.s });
      tx(ctx, 'unit balls in R^{2}', 246, 70, { size: 14.5, font: 'sans', color: K.s, bold: true });
      P.draw(ctx);
      ctx.save(); ctx.beginPath(); ctx.rect(P.X(-1), P.Y(1), 2 * P.k, 2 * P.k);
      ctx.globalAlpha *= 0.08 + 0.08 * p.k1; ctx.fillStyle = K.s; ctx.fill(); ctx.restore();
      ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 2.6; ctx.strokeRect(P.X(-1), P.Y(1), 2 * P.k, 2 * P.k); ctx.restore();
      circ(ctx, P, 0, 0, 1, C.GREY_C, { width: 1.6, dash: [6, 5] });
      tx(ctx, 'max{|x|, |y|} = 1', P.X(-1), P.Y(1.27), { size: 14, color: K.s, align: 'left' });
      tx(ctx, 'x^{2} + y^{2} = 1', P.X(-0.5), P.Y(-0.35), { size: 13.5, color: C.GREY_B });
      fade(ctx, 0.3 + 0.7 * p.k2, () => {
        pv(ctx, P, [0, 0], [1, 0], K.v);
        tx(ctx, 'u', P.X(0.55), P.Y(0) + 15, { size: 15, color: K.v });
        pv(ctx, P, [0, 0], [0, 1], K.w);
        tx(ctx, 'v', P.X(0) - 10, P.Y(0.55), { size: 15, color: K.w, align: 'right' });
      });
      fade(ctx, 0.3 + 0.7 * p.k3, () => {
        seg(ctx, P.X(1), P.Y(0), P.X(1), P.Y(1), C.GREY_C, { width: 1.2, dash: [4, 4] });
        pv(ctx, P, [0, 0], [1, 1], K.hi);
        tx(ctx, 'u + v = (1, 1)', P.X(1) + 10, P.Y(1) - 4, { size: 14, color: K.hi, align: 'left' });
        pv(ctx, P, [0, 0], [1, -1], K.hi);
        tx(ctx, 'u - v = (1, -1)', P.X(1) + 10, P.Y(-1) + 4, { size: 14, color: K.hi, align: 'left' });
      });
      fade(ctx, 0.3 + 0.7 * p.k2, () => {
        dot(ctx, P.X(1), P.Y(0), K.v, 5); dot(ctx, P.X(0), P.Y(1), K.w, 5);
      });
      fade(ctx, 0.3 + 0.7 * p.k3, () => { dot(ctx, P.X(1), P.Y(1), K.hi, 5); dot(ctx, P.X(1), P.Y(-1), K.hi, 5); });
      fade(ctx, p.k5, () => [[1, 0], [0, 1], [1, 1], [1, -1]].forEach(q => dot(ctx, P.X(q[0]), P.Y(q[1]), K.bad, 11, { hollow: true })));
      rowsAt(ctx, [
        ['all four tips lie on the square: each has max-norm 1', K.s],
        ['an inner-product norm has an ellipse as unit ball (dashed: Euclidean)', C.GREY_B]
      ], 246, 404, 25);
      tx(ctx, 'u = (1, 0),  v = (0, 1)', 246, 450, { size: 14, color: C.GREY_A });
      // ---- right: the ledger and the parallelogram test
      emph(ctx, Math.max(p.k2, p.k4), () => {
        panel(ctx, 490, 50, 454, 422, { color: K.bad });
        tx(ctx, 'test of the parallelogram equality (6.21)', 717, 70, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        const cx = [540, 626, 742, 872];
        ['', 'vector', 'max{|x|, |y|}', 'Euclidean'].forEach((h, i) => tx(ctx, h, cx[i], 98, { size: 13.5, font: 'sans', color: C.GREY_B }));
        const rows = [['u', '(1, 0)', '1', '1', K.v, p.k2], ['v', '(0, 1)', '1', '1', K.w, p.k2],
          ['u + v', '(1, 1)', '1', '√2', K.hi, p.k3], ['u - v', '(1, -1)', '1', '√2', K.hi, p.k3]];
        rows.forEach((r, j) => fade(ctx, 0.35 + 0.65 * r[5], () => {
          const y = 126 + j * 28;
          tx(ctx, r[0], cx[0], y, { size: 15, color: r[4] });
          tx(ctx, r[1], cx[1], y, { size: 14.5, color: C.GREY_A });
          tx(ctx, r[2], cx[2], y, { size: 15, color: K.s, bold: true });
          tx(ctx, r[3], cx[3], y, { size: 15, color: C.GREY_B });
        }));
        seg(ctx, 508, 112, 926, 112, C.GREY_D, { width: 1 });
        fade(ctx, 0.35 + 0.65 * p.k4, () => {
          const bx = 512, sc = 68;
          tx(ctx, 'LHS = ‖u + v‖^{2} + ‖u - v‖^{2} = 1^{2} + 1^{2} = 2', bx, 252, { size: 14, color: K.bad, align: 'left' });
          bar(ctx, bx, 264, 2 * sc, 15, K.bad);
          tx(ctx, 'RHS = 2(‖u‖^{2} + ‖v‖^{2}) = 2(1 + 1) = 4', bx, 302, { size: 14, color: K.s, align: 'left' });
          bar(ctx, bx, 314, 4 * sc, 15, K.s);
          tx(ctx, 'Euclidean check:  2 + 2 = 4 = 2(1 + 1)', bx, 352, { size: 13.5, color: C.GREY_B, align: 'left' });
        });
        fade(ctx, p.k5, () => {
          tx(ctx, '2 ≠ 4', 717, 398, { size: 22, color: K.bad, bold: true });
          cross(ctx, 512 + 2 * 68 + 18, 271, 8, K.bad);
          tx(ctx, 'max{|x|, |y|} comes from no inner product', 717, 446, { size: 14, font: 'sans', color: K.bad, bold: true });
        });
      });
    }, { k1: 1, k2: 0, k3: 0, k4: 0, k5: 0 });
    const n = F.note(s, 'Verdict: true. We prove by contradiction that ‖(x, y)‖ = max{|x|, |y|} cannot hold for every (x, y).');
    s.step('6A.24 Careful reading of prompt: prove that there exists (x, y) in R<sup>2</sup> with ‖(x, y)‖ ≠ max{|x|, |y|}, whatever the inner product.', t => {
      F.say(t, n, 'Verdict: true. We prove by contradiction that ‖(x, y)‖ = max{|x|, |y|} cannot hold for every (x, y).');
    });
    s.step('6A.24 Suppose for contradiction that ‖(x, y)‖ = max{|x|, |y|} for all (x, y) in R<sup>2</sup>, where ‖.‖ comes from an inner product.', t => {
      t.to(L, { k1: 0, k2: 1 }, { dur: 1.0 });
      F.say(t, n, 'Evaluate on u = (1, 0) and v = (0, 1): ‖u‖ = max{1, 0} = 1 and ‖v‖ = max{0, 1} = 1.');
    });
    s.step('6A.24 Evaluate on the diagonals u + v = (1, 1) and u − v = (1, −1):', t => {
      t.to(L, { k3: 1 }, { dur: 1.0 });
      F.say(t, n, '‖u + v‖ = max{1, 1} = 1  and  ‖u − v‖ = max{1, |−1|} = 1.');
    });
    s.step('6A.24 Because ‖.‖ comes from an inner product, u and v must satisfy the Parallelogram Equality (6.21).', t => {
      t.to(L, { k4: 1 }, { dur: 1.0 });
      F.say(t, n, 'LHS = ‖u + v‖^{2} + ‖u − v‖^{2} = 1^{2} + 1^{2} = 2, whereas RHS = 2(‖u‖^{2} + ‖v‖^{2}) = 2(1 + 1) = 4.');
    });
    s.step('6A.24 Contradiction 2 = 4 proves ‖.‖ cannot equal max{|x|, |y|} everywhere on R<sup>2</sup>', t => {
      t.to(L, { k5: 1 }, { dur: 1.0 });
      F.say(t, n, 'Specifically, at least one of (1, 0), (0, 1), (1, 1), (1, −1) has ‖(x, y)‖ ≠ max{|x|, |y|}.');
    });
    s.done();
  })();
})();
