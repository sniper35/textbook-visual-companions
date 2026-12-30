/* Axler, Linear Algebra Done Right 4e, ch05a - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, clamp } = F;
  // Colour key of the book: vector blue, image teal, map gold, scalar green, subspace purple,
  // eigenvalue pink, polynomial orange, failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };

  // Every scene animates one prop st = 0, 1, .., 4 (the step index). W(p, k) is 1 only at step k,
  // G(p, k) switches on at step k and stays on.
  const W = (p, k) => clamp(1 - Math.abs(p.st - k));
  const G = (p, k) => clamp(p.st - k + 1);

  // Lines of text, one per row: [text, color, size, font].
  function rows(ctx, arr, x, y0, o = {}) {
    const lh = o.lh ?? 28;
    arr.forEach((r, i) => {
      if (!r) return;
      tx(ctx, r[0], x, y0 + i * lh, { size: r[2] || 15, color: r[1] || C.GREY_A, font: r[3] || 'math', align: o.align || 'center' });
    });
  }
  const head = (ctx, str, x, y, color) => tx(ctx, str, x, y, { size: 15, font: 'sans', color, bold: true });

  // The graph of f on [a, b] in plane P, clipped to the plane's box.
  function curve(ctx, P, f, a, b, color, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.lineJoin = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    const n = 160;
    for (let i = 0; i <= n; i++) {
      const x = a + (b - a) * i / n, y = f(x);
      if (i === 0) ctx.moveTo(P.X(x), P.Y(y)); else ctx.lineTo(P.X(x), P.Y(y));
    }
    ctx.stroke();
    ctx.restore();
  }

  // A full line through q with direction d, clipped to the plane's box.
  function line(ctx, P, q, d, color, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    seg(ctx, P.X(q[0] - 30 * d[0]), P.Y(q[1] - 30 * d[1]), P.X(q[0] + 30 * d[0]), P.Y(q[1] + 30 * d[1]), color, o);
    ctx.restore();
  }

  // An arrow between two data points of plane P.
  const arr = (ctx, P, a, b, color, o) => vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o);

  // A filled polygon in stage units.
  function poly(ctx, pts, color, alpha = 0.18, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    const a0 = ctx.globalAlpha; ctx.globalAlpha *= alpha; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha = a0;
    if (o.stroke) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  }

  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }

  // Oblique view of R^3: e_1 toward the viewer (down left), e_2 right, e_3 up.
  function proj3(ox, oy, k) {
    const f = (x, y, z) => [ox + k * (-0.52 * x + y), oy + k * (0.38 * x - z)];
    f.axes = (ctx, Lx, Ly, Lz) => {
      const ax = [[[-Lx, 0, 0], [Lx, 0, 0], 'e_{1}'], [[0, -Ly, 0], [0, Ly, 0], 'e_{2}'], [[0, 0, -0.35 * Lz], [0, 0, Lz], 'e_{3}']];
      for (const [a, b] of ax) seg(ctx, ...f(...a), ...f(...b), C.GREY_D, { width: 1.4 });
      dot(ctx, ...f(0, 0, 0), C.GREY_B, 3);
    };
    return f;
  }
  const v3 = (ctx, Pj, a, b, color, o) => vec(ctx, ...Pj(...a), ...Pj(...b), color, o);

  // A 5 x 5 pattern of a matrix: nonzero entries filled.
  function mini(ctx, x, y, M, cs, color) {
    for (let r = 0; r < 5; r++) for (let c = 0; c < 5; c++) {
      ctx.save();
      ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.strokeRect(x + c * cs, y + r * cs, cs, cs);
      if (M[r][c]) { ctx.globalAlpha *= M[r][c] > 0 ? 0.75 : 0.95; ctx.fillStyle = M[r][c] > 0 ? color : K.bad; ctx.fillRect(x + c * cs + 2, y + r * cs + 2, cs - 4, cs - 4); }
      ctx.restore();
    }
    ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.6; ctx.strokeRect(x, y, 5 * cs, 5 * cs); ctx.restore();
  }
  const mul = (A, B) => A.map((r, i) => B[0].map((_, j) => r.reduce((acc, _, k) => acc + A[i][k] * B[k][j], 0)));

  // ---------------------------------------------------------------- Scene 1: 5.1-5.10
  (function () {
    if (!document.getElementById('s-invariant-subspaces-eigenvalues-51-59')) return;
    const s = new Scene('#s-invariant-subspaces-eigenvalues-51-59');
    F.title(s, 'Sections 5.1-5.10: invariant subspaces, eigenvectors as invariant lines, and the 90° rotation');
    // T(x, y) = (2x + y, x + 2y): eigenvalue 3 on span(1, 1), eigenvalue 1 on span(1, -1)
    const A = plane({ x: 44, y: 88, w: 412, h: 374, xr: [-3.4, 3.4], yr: [-3.4, 3.4] });
    const T = ([x, y]) => [2 * x + y, x + 2 * y];
    const Rq = plane({ x: 540, y: 150, w: 340, h: 200, xr: [-2.2, 2.2], yr: [-0.6, 5.4], equal: false, ticks: { x: [-2, -1, 1, 2], y: [1, 5] }, xlab: 'λ' });
    const Pw = plane({ x: 514, y: 112, w: 186, h: 186, xr: [-1.6, 1.6], yr: [-1.6, 1.6], xlab: 'Re', ylab: 'Im' });
    const Pz = plane({ x: 722, y: 112, w: 186, h: 186, xr: [-1.6, 1.6], yr: [-1.6, 1.6], xlab: 'Re', ylab: 'Im' });
    const L = F.layer(s, (ctx, p) => {
      const r = G(p, 3);
      // ---- left panel: the plane
      fade(ctx, 1 - 0.35 * G(p, 4), () => {
        panel(ctx, 30, 52, 440, 420, { color: r < 0.5 ? K.T : K.bad });
        fade(ctx, 1 - r, () => tx(ctx, 'T(x, y) = (2x + y, x + 2y) on R^{2}', 250, 72, { size: 15, color: K.T }));
        fade(ctx, r, () => tx(ctx, 'T(w, z) = (-z, w) on R^{2}: rotation by 90°', 250, 72, { size: 15, color: K.bad }));
        A.draw(ctx);
        const O = [0, 0];
        fade(ctx, 1 - r, () => {
          // step 0: one invariant line, one line that is not
          fade(ctx, W(p, 0), () => {
            line(ctx, A, O, [1, 1], K.U, { width: 3 });
            tx(ctx, 'U = span((1, 1))', A.X(-1.3), A.Y(-2.4), { size: 15, color: K.U, align: 'left' });
            seg(ctx, A.x, A.Y(0), A.x + A.w, A.Y(0), K.bad, { width: 2, dash: [7, 6] });
            tx(ctx, 'span((1, 0)) is not invariant', A.X(-3.2), A.Y(0) - 14, { size: 13.5, font: 'sans', color: K.bad, align: 'left' });
            arr(ctx, A, O, [3, 3], K.w, { width: 2.6 });
            arr(ctx, A, O, [1, 1], K.v, { width: 3.2 });
            tx(ctx, 'u', A.X(1) + 10, A.Y(1) + 8, { color: K.v, size: 16, align: 'left' });
            tx(ctx, 'Tu = 3u ∈ U', A.X(3) - 10, A.Y(3) - 12, { color: K.w, size: 15, align: 'right' });
            arr(ctx, A, O, [1, 0], K.v, { width: 3 });
            arr(ctx, A, O, [2, 1], K.w, { width: 2.4 });
            tx(ctx, 'x', A.X(1) - 2, A.Y(0) - 14, { color: K.v, size: 16 });
            tx(ctx, 'Tx = (2, 1) ∉ span(x)', A.X(2) + 8, A.Y(1) + 14, { color: K.w, size: 14.5, align: 'left' });
          });
          // step 1: both eigenlines
          fade(ctx, W(p, 1), () => {
            line(ctx, A, O, [1, 1], K.U, { width: 3 });
            line(ctx, A, O, [1, -1], K.U, { width: 3 });
            tx(ctx, 'λ = 3', A.X(2.5) + 12, A.Y(2.5) + 12, { size: 16, color: K.e, align: 'left' });
            tx(ctx, 'λ = 1', A.X(2.4) + 6, A.Y(-2.4) - 14, { size: 16, color: K.e, align: 'left' });
            arr(ctx, A, O, [3, 3], K.w, { width: 2.6 });
            arr(ctx, A, O, [1, 1], K.v, { width: 3.2 });
            tx(ctx, 'Tv = 3v', A.X(3) - 10, A.Y(3) - 12, { color: K.w, size: 15, align: 'right' });
            tx(ctx, 'v', A.X(1) + 10, A.Y(1) + 8, { color: K.v, size: 16, align: 'left' });
            arr(ctx, A, O, [1, -1], K.v, { width: 3.2 });
            dot(ctx, A.X(1), A.Y(-1), K.w, 9, { hollow: true });
            tx(ctx, 'Tv′ = v′', A.X(1) + 14, A.Y(-1) + 6, { color: K.w, size: 15, align: 'left' });
            arr(ctx, A, O, [1, 0], K.v, { width: 2.2 });
            arr(ctx, A, O, [2, 1], K.bad, { width: 2.2, dash: [6, 4] });
            tx(ctx, 'Tx leaves span(x)', A.X(2.1) + 4, A.Y(1) + 16, { color: K.bad, size: 14, font: 'sans', align: 'left' });
          });
          // step 2: T - 3I squashes the plane onto a line
          fade(ctx, W(p, 2), () => {
            line(ctx, A, O, [1, 1], K.bad, { width: 3 });
            line(ctx, A, O, [1, -1], K.w, { width: 3 });
            tx(ctx, 'null(T - 3I)', A.X(1.9), A.Y(2.6), { size: 15, color: K.bad, align: 'right' });
            tx(ctx, 'range(T - 3I)', A.X(-1.6), A.Y(2.6), { size: 15, color: K.w, align: 'right' });
            const M = ([x, y]) => [-x + y, x - y], u = p.sq;
            const im = q => { const m = M(q); return [q[0] + u * (m[0] - q[0]), q[1] + u * (m[1] - q[1])]; };
            const sqr = [[0, 0], [1, 0], [1, 1], [0, 1]].map(im);
            poly(ctx, sqr.map(q => [A.X(q[0]), A.Y(q[1])]), K.v, 0.25, { stroke: true });
            poly(ctx, [[0, 0], [1, 0], [1, 1], [0, 1]].map(q => [A.X(q[0]), A.Y(q[1])]), C.GREY_B, 0, { stroke: true, width: 1.2, dash: [4, 4] });
            const c = im([1, 1]), e1 = im([1, 0]), e2 = im([0, 1]);
            dot(ctx, A.X(e1[0]), A.Y(e1[1]), K.w, 5); dot(ctx, A.X(e2[0]), A.Y(e2[1]), K.w, 5);
            fade(ctx, (u - 0.8) * 5, () => {
              tx(ctx, '(1, 0) ↦ (-1, 1)', A.X(-1) - 10, A.Y(1) + 4, { size: 14.5, color: K.w, align: 'right' });
              tx(ctx, '(0, 1) ↦ (1, -1)', A.X(1) + 10, A.Y(-1) + 4, { size: 14.5, color: K.w, align: 'left' });
            });
            dot(ctx, A.X(c[0]), A.Y(c[1]), u > 0.9 ? K.bad : K.v, 6);
            tx(ctx, u > 0.9 ? '(1, 1) ↦ 0' : '(1, 1)', A.X(c[0]) + 12, A.Y(c[1]) - 10, { size: 15, color: u > 0.9 ? K.bad : K.v, align: 'left' });
            tx(ctx, 'unit square under T - 3I', A.X(-3.2), A.Y(-2.9), { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
          });
        });
        // steps 3-4: the rotation moves every line
        fade(ctx, r, () => {
          [20, 130].forEach((deg, i) => {
            const a = deg * Math.PI / 180, v = [2.4 * Math.cos(a), 2.4 * Math.sin(a)], Tv = [-v[1], v[0]];
            line(ctx, A, O, v, C.GREY_C, { width: 1.2, dash: [4, 5] });
            arr(ctx, A, O, Tv, K.w, { width: 2.6 });
            arr(ctx, A, O, v, K.v, { width: 3 });
            ctx.save(); ctx.strokeStyle = K.T; ctx.lineWidth = 1.8; ctx.setLineDash([5, 4]);
            ctx.beginPath(); ctx.arc(A.X(0), A.Y(0), A.k * 1.3, -a, -a - Math.PI / 2, true); ctx.stroke(); ctx.restore();
            const e = 0.26, a1 = [e * Math.cos(a), e * Math.sin(a)], a2 = [-e * Math.sin(a), e * Math.cos(a)];
            ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.2; ctx.beginPath();
            ctx.moveTo(A.X(a1[0]), A.Y(a1[1])); ctx.lineTo(A.X(a1[0] + a2[0]), A.Y(a1[1] + a2[1])); ctx.lineTo(A.X(a2[0]), A.Y(a2[1])); ctx.stroke(); ctx.restore();
            tx(ctx, i ? 'v′' : 'v', A.X(v[0] * 1.1), A.Y(v[1] * 1.1) + (i ? 4 : 12), { color: K.v, size: 16 });
            tx(ctx, i ? 'Tv′' : 'Tv', A.X(Tv[0] * 1.12) + (i ? 14 : -14), A.Y(Tv[1] * 1.12), { color: K.w, size: 16 });
          });
          tx(ctx, 'Tv ⊥ v: no line span(v) is mapped into itself', 250, 450, { size: 14, font: 'sans', color: K.bad });
        });
      });
      // ---- right panel
      panel(ctx, 490, 52, 440, 420, { color: C.GREY_D });
      const cx = 710;
      fade(ctx, W(p, 0), () => {
        head(ctx, 'Ex 5.3: D maps P_{4}(R) into itself', cx, 78, K.U);
        tx(ctx, 'p', 552, 121, { size: 16, color: K.v, align: 'right' });
        slots(ctx, 569, 104, ['a_{0}', 'a_{1}', 'a_{2}', 'a_{3}', 'a_{4}'], { cw: 50, ch: 34, gap: 8, color: K.v });
        vec(ctx, cx, 144, cx, 170, K.T, { width: 2.4 });
        tx(ctx, 'D', cx + 12, 157, { size: 16, color: K.T, align: 'left' });
        tx(ctx, 'p′', 552, 193, { size: 16, color: K.w, align: 'right' });
        slots(ctx, 569, 176, ['a_{1}', '2a_{2}', '3a_{3}', '4a_{4}', '0'], { cw: 50, ch: 34, gap: 8, color: K.w });
        tx(ctx, 'coefficients of 1, x, .., x^{4};  deg p′ ≤ 3 ≤ 4', cx, 232, { size: 14.5, color: C.GREY_A });
        head(ctx, 'Ex 5.4: invariant under every T', cx, 272, K.U);
        rows(ctx, [['{0}:   T0 = 0 ∈ {0}', K.U], ['V:   Tv ∈ V for every v', K.U], ['null T:   u ∈ null T gives Tu = 0 ∈ null T', K.U], ['range T:   Tu ∈ range T for every u', K.U]], cx, 302, { lh: 27 });
        tx(ctx, 'this T is invertible: null T = {0}, range T = R^{2}', cx, 420, { size: 13.5, font: 'sans', color: C.GREY_B });
        tx(ctx, 'left: span((1, 1)) is invariant, span((1, 0)) is not', cx, 446, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, 'span(v) is T-invariant  ⇔  Tv = λv', cx, 80, K.e);
        tx(ctx, 'Tv ∈ span(v) says exactly Tv = λv for one λ ∈ F', cx, 116, { size: 14, font: 'sans', color: C.GREY_A });
        rows(ctx, [['v = (1, 1):   Tv = (3, 3) = 3v', K.w, 16], ['v′ = (1, -1):   Tv′ = (1, -1) = 1v′', K.w, 16], ['x = (1, 0):   Tx = (2, 1) ∉ span(x)', K.bad, 16]], cx, 160, { lh: 36 });
        tx(ctx, 'eigenvalues 3 and 1', cx, 278, { size: 17, color: K.e });
        tx(ctx, 'eigenvectors: the nonzero points of the two lines', cx, 312, { size: 14, font: 'sans', color: K.U });
        tx(ctx, 'v = 0 is excluded: T0 = λ0 for every λ', cx, 360, { size: 14, font: 'sans', color: C.GREY_B });
        tx(ctx, 'Ex 5.6 on F^{3}: T(3, 1, -1) = (18, 6, -6) = 6(3, 1, -1)', cx, 400, { size: 14, color: C.GREY_B });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, '5.7 (dim V < ∞): four equivalent tests', cx, 80, K.e);
        tx(ctx, 'T - 3I =', 650, 126, { size: 16, color: K.T, align: 'right' });
        matrix(ctx, 662, 100, [['-1', '1'], ['1', '-1']], { cw: 40, ch: 26, color: () => K.T });
        rows(ctx, [['(a) 3 is an eigenvalue of T', K.e], ['(b) not injective: (T - 3I)(1, 1) = 0', K.bad], ['(c) not surjective: range = span((1, -1))', K.w], ['(d) not invertible', K.T]], cx, 176, { lh: 27 });
        tx(ctx, 'on F^{∞} (Ex 5A.19): forward shift S', cx, 300, { size: 14, font: 'sans', color: C.GREY_A });
        slots(ctx, 560, 316, ['x_{1}', 'x_{2}', 'x_{3}', '..'], { cw: 34, ch: 30, gap: 4, color: K.v, size: 14 });
        vec(ctx, 708, 331, 738, 331, K.T, { width: 2.2 });
        slots(ctx, 746, 316, ['0', 'x_{1}', 'x_{2}', '..'], { cw: 34, ch: 30, gap: 4, color: i => (i ? K.w : K.bad), size: 14 });
        tx(ctx, 'injective, but (1, 0, 0, ..) is not in the range', cx, 374, { size: 14, font: 'sans', color: K.bad });
        tx(ctx, 'so (b) and (c) split: 0 is not an eigenvalue', cx, 400, { size: 14, font: 'sans', color: K.bad });
        tx(ctx, 'equivalence needs finite dimension (3.65)', cx, 440, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, '5.9(a) over R: no eigenvalues', cx, 80, K.bad);
        tx(ctx, '-z = λw and w = λz  ⇒  (λ^{2} + 1)z = 0', cx, 120, { size: 16, color: C.GREY_A });
        Rq.draw(ctx);
        curve(ctx, Rq, l => l * l + 1, -2.2, 2.2, K.p, { width: 2.6 });
        tx(ctx, 'λ^{2} + 1', Rq.X(0.25), Rq.Y(4.2), { size: 15, color: K.p, align: 'left' });
        dot(ctx, Rq.X(0), Rq.Y(1), K.s, 5);
        tx(ctx, 'λ^{2} + 1 ≥ 1 > 0 for every real λ', cx, 392, { size: 15, color: K.s });
        tx(ctx, 'so z = 0 and then w = λz = 0: no eigenvector', cx, 424, { size: 14, font: 'sans', color: K.bad });
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, '5.9(b) over C: λ^{2} = -1, so λ = ±i', cx, 80, K.e);
        Pw.draw(ctx); Pz.draw(ctx);
        tx(ctx, 'coordinate w', Pw.X(0), Pw.y + Pw.h + 16, { size: 14, font: 'sans', color: C.GREY_B });
        tx(ctx, 'coordinate z', Pz.X(0), Pz.y + Pz.h + 16, { size: 14, font: 'sans', color: C.GREY_B });
        const turn = (P, a0) => {
          ctx.save(); ctx.strokeStyle = K.T; ctx.lineWidth = 1.8; ctx.setLineDash([5, 4]);
          ctx.beginPath(); ctx.arc(P.X(0), P.Y(0), P.k * 1.0 + 12, -a0, -a0 - Math.PI / 2, true); ctx.stroke(); ctx.restore();
        };
        // eigenvector (1, -i) for lambda = i: T(1, -i) = (i, 1)
        turn(Pw, 0); turn(Pz, -Math.PI / 2);
        arr(ctx, Pw, [0, 0], [1, 0], K.v); arr(ctx, Pw, [0, 0], [0, 1], K.w);
        arr(ctx, Pz, [0, 0], [0, -1], K.v); arr(ctx, Pz, [0, 0], [1, 0], K.w);
        tx(ctx, '1', Pw.X(1) - 4, Pw.Y(0) + 14, { size: 15, color: K.v });
        tx(ctx, 'i', Pw.X(0) - 10, Pw.Y(1) + 6, { size: 15, color: K.w });
        tx(ctx, '-i', Pz.X(0) - 12, Pz.Y(-1) - 4, { size: 15, color: K.v });
        tx(ctx, '1', Pz.X(1) - 4, Pz.Y(0) - 14, { size: 15, color: K.w });
        tx(ctx, 'T(1, -i) = (i, 1) = i(1, -i)', cx, 344, { size: 16, color: K.w });
        tx(ctx, 'T(1, i) = (-i, 1) = -i(1, i)', cx, 374, { size: 16, color: K.w });
        tx(ctx, 'each coordinate turns a quarter turn: times i', cx, 410, { size: 14, font: 'sans', color: K.e });
        tx(ctx, 'eigenvectors (w, -wi) for i and (w, wi) for -i, w ≠ 0', cx, 440, { size: 14, color: C.GREY_B });
      });
    }, { st: 0, sq: 0 });
    const n = F.note(s, "Ex 5.3: P_{4}(R) is invariant under Dp = p′; Ex 5.4: {0}, V, null T, range T are invariant under every T.");
    s.step('5.1-5.4: T ∈ L(V) restricts to T|<sub>U</sub> in L(U) iff Tu in U for every u ∈ U', t => {
      F.say(t, n, "Ex 5.3: P_{4}(R) is invariant under Dp = p′; Ex 5.4: {0}, V, null T, range T are invariant under every T.");
    });
    s.step('5.5-5.6: 1D subspace span(v) (v ≠ 0) is T-invariant iff Tv = λ v for some λ ∈ F', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'We require v ≠ 0 for eigenvectors (while 0 lies in null(T − λ I) for every λ).');
    });
    s.step('5.7 Fin-dim equivalence (via 3.65): λ eigenvalue ⇔ T − λ I not inj ⇔ not surj ⇔ not invertible.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      t.to(L, { sq: 1 }, { dur: 1.2, delay: 0.7 });
      F.say(t, n, 'Caution: on infinite-dim F^{∞} (Ex 5A.19), forward shift is not surjective, yet it is injective, so 0 is not an eigenvalue.');
    });
    s.step('5.9(a) Over F = R: T(w, z) = (−z, w) rotates every nonzero vector in R<sup>2</sup> counterclockwise by 90 degrees.', t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, 'No nonzero vector in R^{2} lands on its own line → T has no eigenvalues over R.');
    });
    s.step('5.9(b) Over F = C: −z = λ w and w = λ z ⇒ −z = λ<sup>2</sup> z (z ≠ 0) ⇒ λ<sup>2</sup> = −1, so λ = ±i.', t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, 'λ = i has eigenvectors (w, −wi); λ = −i has eigenvectors (w, wi), for any w ≠ 0 in C.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 5.11-5.12
  (function () {
    if (!document.getElementById('s-distinct-eigenvectors-independent-511-512')) return;
    const s = new Scene('#s-distinct-eigenvectors-independent-511-512');
    F.title(s, 'Sections 5.11-5.12: a shortest dependence among eigenvectors cannot exist');
    // supposed: v_1 = (1, 0), v_2 = (0, 1), v_3 = (1, 1) with lambda = 1, 2, 3 and v_1 + v_2 - v_3 = 0
    const A = plane({ x: 44, y: 86, w: 412, h: 300, xr: [-3, 2.4], yr: [-1.8, 2.2] });
    const vs = [[1, 0], [0, 1], [1, 1]], lam = [1, 2, 3], a = [1, 1, -1];
    const NL = plane({ x: 560, y: 336, w: 300, h: 40, xr: [-0.5, 3.5], yr: [-0.5, 0.5], equal: false, grid: false, ticks: { x: [0, 1, 2, 3] } });
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 52, 440, 420, { color: p.st < 3.5 ? K.bad : K.T, title: p.st < 3.5 ? 'Supposed: eigenvectors with a relation' : 'An actual operator: T = diag(1, 2)' });
      A.draw(ctx);
      const O = [0, 0], hyp = 1 - G(p, 4);
      // the supposed relation, scaled by T - 3I as g goes 0 -> 1
      fade(ctx, hyp, () => {
        vs.forEach((v, k) => {
          line(ctx, A, O, v, C.PINK, { width: 1.2, dash: [4, 6] });
        });
        tx(ctx, 'λ_{1} = 1', A.X(2.2), A.Y(0) - 12, { size: 14, color: K.e, align: 'right' });
        tx(ctx, 'λ_{2} = 2', A.X(0) + 8, A.Y(2.05), { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'λ_{3} = 3', A.X(2.05) - 8, A.Y(1.85), { size: 14, color: K.e, align: 'right' });
        const g = p.g, f = lam.map(l => 1 + g * ((l - 3) - 1));
        const t = vs.map((v, k) => [a[k] * f[k] * v[0], a[k] * f[k] * v[1]]);
        const P1 = t[0], P2 = [P1[0] + t[1][0], P1[1] + t[1][1]], P3 = [P2[0] + t[2][0], P2[1] + t[2][1]];
        const col = k => (p.st > 1.5 && k < 2 ? K.s : K.v);
        arr(ctx, A, O, P1, col(0), { width: 3 });
        arr(ctx, A, P1, P2, col(1), { width: 3 });
        if (Math.hypot(t[2][0], t[2][1]) > 0.02) arr(ctx, A, P2, P3, K.v, { width: 3 });
        fade(ctx, 1 - g, () => {
          tx(ctx, 'v_{1}', A.X(0.5), A.Y(0) + 16, { size: 15, color: K.v });
          tx(ctx, 'v_{2}', A.X(1) + 10, A.Y(0.5), { size: 15, color: K.v, align: 'left' });
          tx(ctx, '-v_{3}', A.X(0.5) - 10, A.Y(0.5) - 10, { size: 15, color: K.v, align: 'right' });
          dot(ctx, A.X(0), A.Y(0), K.hi, 9, { hollow: true });
          tx(ctx, 'the chain closes: sum = 0', A.X(-2.9), A.Y(-1.5), { size: 14, font: 'sans', color: K.hi, align: 'left' });
        });
        fade(ctx, g, () => {
          tx(ctx, '-2v_{1}', A.X(-1), A.Y(0) - 14, { size: 15, color: col(0) });
          tx(ctx, '-v_{2}', A.X(-2) - 10, A.Y(-0.5), { size: 15, color: col(1), align: 'right' });
          tx(ctx, '0v_{3}', A.X(-2) + 12, A.Y(-1) + 16, { size: 14, color: K.v, align: 'left' });
          dot(ctx, A.X(-2), A.Y(-1), p.x > 0.5 ? K.bad : K.v, 6);
        });
        fade(ctx, p.x, () => {
          seg(ctx, A.X(-2), A.Y(-1), A.X(0), A.Y(0), K.bad, { width: 2, dash: [6, 5] });
          cross(ctx, A.X(-2), A.Y(-1), 8, K.bad);
          tx(ctx, 'end point (-2, -1) ≠ 0', A.X(0.2), A.Y(-1.1), { size: 15, color: K.bad, align: 'left' });
        });
      });
      // the actual T = diag(1, 2)
      fade(ctx, G(p, 4), () => {
        line(ctx, A, O, [1, 0], K.U, { width: 3 }); line(ctx, A, O, [0, 1], K.U, { width: 3 });
        line(ctx, A, O, [1, 1], C.GREY_C, { width: 1.2, dash: [4, 5] });
        arr(ctx, A, O, [0, 2], K.w, { width: 2.6 }); arr(ctx, A, O, [0, 1], K.v, { width: 3 });
        arr(ctx, A, O, [1, 0], K.v, { width: 3 }); dot(ctx, A.X(1), A.Y(0), K.w, 9, { hollow: true });
        arr(ctx, A, O, [1, 2], K.bad, { width: 2.2, dash: [6, 4] }); arr(ctx, A, O, [1, 1], K.v, { width: 2.2 });
        tx(ctx, 'Tv_{1} = 1v_{1}', A.X(1) + 12, A.Y(0) + 16, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'Tv_{2} = 2v_{2}', A.X(0) - 10, A.Y(2) + 4, { size: 15, color: K.w, align: 'right' });
        tx(ctx, 'w', A.X(1) + 10, A.Y(1) + 6, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'Tw = (1, 2)', A.X(1) + 10, A.Y(2) + 2, { size: 15, color: K.bad, align: 'left' });
        tx(ctx, '∉ span(w)', A.X(1) + 10, A.Y(2) + 24, { size: 15, color: K.bad, align: 'left' });
      });
      // caption lines under the plane
      const cap = [
        ['Tv_{k} = λ_{k}v_{k} supposed, with v_{1} + v_{2} - v_{3} = 0', 'm = 3, a = (1, 1, -1)'],
        ['apply T - 3I: each term a_{k}v_{k} is scaled by λ_{k} - 3', 'the third term shrinks to 0'],
        ['left over: -2v_{1} - v_{2}, and T - 3I sends 0 to 0', 'so this chain would have to close'],
        ['it does not close: v_{1}, v_{2} are independent', 'a relation of length 2 < 3 is impossible'],
        ['two eigenvalues, two eigenlines in R^{2}', 'any third vector is moved off its line'],
      ];
      cap.forEach((c, k) => fade(ctx, W(p, k), () => rows(ctx, [[c[0], C.GREY_A, 14.5, 'math'], [c[1], C.GREY_B, 14, 'sans']], 250, 414, { lh: 28 })));
      // ---- right panel: the algebra
      panel(ctx, 490, 52, 440, 420, { color: C.GREY_D });
      const cx = 710;
      fade(ctx, W(p, 0), () => {
        head(ctx, 'Minimal counterexample (5.11)', cx, 80, K.bad);
        rows(ctx, [['Tv_{k} = λ_{k}v_{k},  v_{k} ≠ 0,  λ_{1}, .., λ_{m} distinct', C.GREY_A], ['m smallest so that v_{1}, .., v_{m} is dependent:', C.GREY_A, 14, 'sans']], cx, 118);
        tx(ctx, 'a_{1}v_{1} + .. + a_{m}v_{m} = 0', cx, 196, { size: 20, color: K.v });
        rows(ctx, [['m ≥ 2: a single eigenvector v_{1} ≠ 0 is independent', K.s, 14, 'sans'], ['every a_{k} ≠ 0: else a shorter dependent list', K.s, 14, 'sans'], ['picture: m = 3, a = (1, 1, -1), λ = (1, 2, 3)', C.GREY_B, 14.5]], cx, 262, { lh: 32 });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, 'Apply T - λ_{m}I to both sides', cx, 80, K.T);
        tx(ctx, '(T - λ_{m}I)v_{k} = (λ_{k} - λ_{m})v_{k}', cx, 128, { size: 18, color: K.T });
        slots(ctx, 572, 170, ['-2', '-1', '0'], { cw: 76, ch: 38, gap: 18, color: i => (i < 2 ? K.s : K.bad), textColor: i => (i < 2 ? K.s : K.bad), size: 17 });
        tx(ctx, 'λ_{1} - λ_{3}', 610, 226, { size: 14, color: K.e });
        tx(ctx, 'λ_{2} - λ_{3}', 704, 226, { size: 14, color: K.e });
        tx(ctx, 'λ_{3} - λ_{3}', 798, 226, { size: 14, color: K.e });
        rows(ctx, [['the v_{m} term is multiplied by λ_{m} - λ_{m} = 0', K.bad, 14.5, 'sans'], ['the right side stays (T - λ_{m}I)0 = 0', C.GREY_A, 14.5, 'sans']], cx, 290, { lh: 34 });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, 'The remaining relation', cx, 80, K.s);
        rows(ctx, [['a_{1}(λ_{1} - λ_{m})v_{1} + ..', K.s, 18], ['+ a_{m-1}(λ_{m-1} - λ_{m})v_{m-1} = 0', K.s, 18]], cx, 130, { lh: 34 });
        rows(ctx, [['a_{k} ≠ 0 and λ_{k} ≠ λ_{m} for k ≤ m - 1:', C.GREY_A, 14.5, 'sans'], ['every coefficient a_{k}(λ_{k} - λ_{m}) is nonzero', C.GREY_A, 14.5, 'sans'], ['picture: (1)(-2)v_{1} + (1)(-1)v_{2}', C.GREY_B, 15]], cx, 236, { lh: 32 });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, 'Contradiction', cx, 80, K.bad);
        rows(ctx, [['v_{1}, .., v_{m-1} would be linearly dependent', C.GREY_A, 16], ['a dependent list of length m - 1 < m', K.bad, 16], ['contradicts the choice of the smallest m', K.bad, 15, 'sans']], cx, 126, { lh: 36 });
        rows(ctx, [['so eigenvectors for distinct eigenvalues', K.s, 15, 'sans'], ['are linearly independent', K.s, 15, 'sans'], ['no dimension count used: V may be infinite-dimensional', C.GREY_B, 13.5, 'sans']], cx, 270, { lh: 30 });
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, 'Corollary 5.12 (dim V < ∞)', cx, 80, K.s);
        rows(ctx, [['m distinct eigenvalues', K.e, 16, 'sans'], ['⇒ m independent eigenvectors (5.11)', C.GREY_A, 16], ['⇒ m ≤ dim V (2.22: independent ≤ spanning)', K.s, 16]], cx, 124, { lh: 36 });
        tx(ctx, 'eigenvalues of diag(1, 2) on R^{2}:', cx, 290, { size: 14.5, font: 'sans', color: C.GREY_A });
        NL.draw(ctx);
        dot(ctx, NL.X(1), NL.Y(0), K.e, 7); dot(ctx, NL.X(2), NL.Y(0), K.e, 7);
        tx(ctx, '2 = dim R^{2}: no room for a third', cx, 410, { size: 14, font: 'sans', color: K.s });
      });
    }, { st: 0, g: 0, x: 0 });
    const n = F.note(s, 'Note m ≥ 2 (since v_{1} ≠ 0 by definition of eigenvector), and all a_{k} ≠ 0 by minimality of m.');
    s.step('5.11 Suppose false: pick the smallest m such that some eigenvectors v<sub>1</sub>, …, v<sub>m</sub> for distinct λ<sub>1</sub>, …, λ<sub>m</sub> are dependent.', t => {
      F.say(t, n, 'Note m ≥ 2 (since v_{1} ≠ 0 by definition of eigenvector), and all a_{k} ≠ 0 by minimality of m.');
    });
    s.step('5.11 Apply the annihilator (T − λ<sub>m</sub> I) of v<sub>m</sub> to both sides of a<sub>1</sub> v<sub>1</sub> + ⋯ + a<sub>m</sub> v<sub>m</sub> = 0.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      t.to(L, { g: 1 }, { dur: 1.4, delay: 0.5 });
      F.say(t, n, 'Because (T − λ_{m} I)v_{k} = (λ_{k} − λ_{m})v_{k}, the v_{m} term vanishes.');
    });
    s.step('5.11 Remaining relation: a<sub>1</sub>(λ<sub>1</sub> − λ<sub>m</sub>)v<sub>1</sub> + ⋯ + a<sub>m−1</sub>(λ<sub>m−1</sub> − λ<sub>m</sub>)v<sub>m−1</sub> = 0.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Since a_{k} ≠ 0 and λ_{k} ≠ λ_{m} for all k ≤ m-1, every coefficient here is nonzero.');
    });
    s.step('5.11 That gives a linearly dependent list v<sub>1</sub>, …, v<sub>m−1</sub> of length m − 1 &lt; m → contradiction with the minimality of m.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      t.to(L, { x: 1 }, { dur: 0.8, delay: 0.4 });
      F.say(t, n, 'Notice 5.11 needs no finite-dimensionality assumption on V.');
    });
    s.step('5.12 Immediate corollary when dim V &lt; ∞: m distinct eigenvalues produce m independent eigenvectors.', t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, 'By Theorem 2.22 (independent length ≤ spanning length), m ≤ dim V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 5.13-5.18
  (function () {
    if (!document.getElementById('s-operator-polynomials-commuting-513-518')) return;
    const s = new Scene('#s-operator-polynomials-commuting-513-518');
    F.title(s, 'Sections 5.13-5.18: polynomials in one operator commute, so null p(T) and range p(T) are invariant');
    // T(x, y) = (x + y, 2y); p(z) = z - 1, q(z) = z + 1
    const B = plane({ x: 500, y: 86, w: 420, h: 300, xr: [-1.2, 3.8], yr: [-0.8, 3.6] });
    const B2 = plane({ x: 500, y: 86, w: 420, h: 310, xr: [-0.6, 3.0], yr: [-0.4, 2.6] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: algebra
      panel(ctx, 30, 52, 450, 420, { color: K.p });
      const cx = 255;
      fade(ctx, W(p, 0), () => {
        head(ctx, 'Ex 5.15: p(D) on P_{2}(R), basis 1, x, x^{2}', cx, 78, K.p);
        tx(ctx, 'p(x) = 7 - 3x + 5x^{2}', cx, 108, { size: 16, color: K.p });
        tx(ctx, 'M(D) =', 106, 166, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 114, 128, [['0', '1', '0'], ['0', '0', '2'], ['0', '0', '0']], { cw: 30, ch: 26, color: () => K.T });
        tx(ctx, 'M(D)^{2} =', 314, 166, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 322, 128, [['0', '0', '2'], ['0', '0', '0'], ['0', '0', '0']], { cw: 30, ch: 26, color: () => K.T });
        tx(ctx, '7I - 3D + 5D^{2} =', 232, 252, { size: 15, color: K.p, align: 'right' });
        matrix(ctx, 240, 214, [['7', '-3', '10'], ['0', '7', '-6'], ['0', '0', '7']], {
          cw: 40, ch: 26, color: (r, c) => (r === c ? K.s : c === 2 ? K.w : C.WHITE),
          bg: (r, c) => (c === 2 ? K.w : null)
        });
        tx(ctx, 'diagonal 7s: the constant 7 enters as 7I = 7T^{0}', cx, 316, { size: 14, font: 'sans', color: K.s });
        tx(ctx, 'q = x^{2}:  (p(D))q = 7x^{2} - 6x + 10', cx, 352, { size: 17, color: K.w });
        tx(ctx, '= 7q - 3q′ + 5q″  (third column, teal)', cx, 384, { size: 15, color: C.GREY_A });
        tx(ctx, 'T^{-m} = (T^{-1})^{m} only when T is invertible', cx, 438, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, '5.17(a): (pq)(T) = p(T)q(T)', cx, 78, K.p);
        tx(ctx, 'p(z) = -1 + z,   q(z) = 1 + z', cx, 110, { size: 16, color: K.p });
        // product grid
        const gx = 140, gy = 150, cw = 120, ch = 60;
        tx(ctx, 'b_{0} = 1', gx + cw / 2, gy - 14, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'b_{1}T = T', gx + cw * 1.5, gy - 14, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'a_{0} = -1', gx - 10, gy + ch / 2, { size: 14.5, color: C.GREY_A, align: 'right' });
        tx(ctx, 'a_{1}T = T', gx - 10, gy + ch * 1.5, { size: 14.5, color: C.GREY_A, align: 'right' });
        const cells = [['-I', '-T'], ['T', 'T^{2}']], cc = [[K.U, K.p], [K.p, K.e]];
        for (let j = 0; j < 2; j++) for (let k = 0; k < 2; k++) {
          ctx.save(); ctx.strokeStyle = cc[j][k]; ctx.lineWidth = 1.6; ctx.strokeRect(gx + k * cw, gy + j * ch, cw, ch);
          ctx.globalAlpha *= 0.14; ctx.fillStyle = cc[j][k]; ctx.fillRect(gx + k * cw, gy + j * ch, cw, ch); ctx.restore();
          tx(ctx, cells[j][k], gx + k * cw + cw / 2, gy + j * ch + ch / 2, { size: 18, color: cc[j][k] });
        }
        tx(ctx, 'cell (j, k) = a_{j}b_{k}T^{j+k}', cx, 296, { size: 15, color: C.GREY_A });
        tx(ctx, 'sum: -I + (T - T) + T^{2} = T^{2} - I', cx, 330, { size: 17, color: K.p });
        tx(ctx, '(pq)(z) = z^{2} - 1, so (pq)(T) = T^{2} - I', cx, 364, { size: 15, color: C.GREY_A });
        tx(ctx, 'same colour = same power j + k (T^{j+k} = T^{j}T^{k})', cx, 420, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, '5.17(b): p(T)q(T) = q(T)p(T)', cx, 78, K.p);
        const row = (y, A, B, la, lb) => {
          tx(ctx, la, 60, y + 26, { size: 15, color: K.p, align: 'left' });
          matrix(ctx, 112, y, A, { cw: 34, ch: 26, color: () => K.p });
          tx(ctx, lb, 202, y + 26, { size: 15, color: K.p });
          matrix(ctx, 222, y, B, { cw: 34, ch: 26, color: () => K.p });
          tx(ctx, '=', 314, y + 26, { size: 17, color: C.GREY_A });
          matrix(ctx, 332, y, [['0', '3'], ['0', '3']], { cw: 34, ch: 26, color: () => K.hi });
        };
        row(108, [['0', '1'], ['0', '1']], [['2', '1'], ['0', '3']], 'p(T)', 'q(T)');
        row(186, [['2', '1'], ['0', '3']], [['0', '1'], ['0', '1']], 'q(T)', 'p(T)');
        tx(ctx, 'both equal T^{2} - I = (pq)(T) = (qp)(T)', cx, 280, { size: 15, color: K.hi });
        tx(ctx, 'right: two routes from v land on the same point', cx, 318, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'p(z) = c(z - λ_{1})..(z - λ_{m})', cx, 370, { size: 15, color: K.p });
        tx(ctx, '⇒ p(T) = c(T - λ_{1}I)..(T - λ_{m}I)', cx, 400, { size: 15, color: K.p });
        tx(ctx, 'general operators S, T need not commute', cx, 440, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, '5.18: null p(T) is T-invariant', cx, 78, K.bad);
        tx(ctx, 'p(T) = T - I =', 190, 128, { size: 16, color: K.p, align: 'right' });
        matrix(ctx, 200, 102, [['0', '1'], ['0', '1']], { cw: 34, ch: 26, color: () => K.p });
        tx(ctx, 'null p(T) = span((1, 0))', cx, 186, { size: 16, color: K.bad });
        rows(ctx, [['u ∈ null p(T):', C.GREY_A, 15, 'sans'], ['p(T)(Tu) = (p(T)T)u = (Tp(T))u', C.GREY_A, 16], ['= T(p(T)u) = T(0) = 0', K.s, 16]], cx, 236, { lh: 32 });
        tx(ctx, 'so Tu ∈ null p(T)', cx, 352, { size: 16, color: K.bad });
        tx(ctx, 'key fact: p(T)T = Tp(T), from 5.17 with q(z) = z', cx, 420, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, '5.18: range p(T) is T-invariant', cx, 78, K.w);
        tx(ctx, 'range p(T) = span((1, 1))', cx, 116, { size: 16, color: K.w });
        rows(ctx, [['v = (0.5, 1):  u = p(T)v = (1, 1)', K.v, 16], ['Tu = T(p(T)v) = p(T)(Tv)', C.GREY_A, 16], ['= p(T)(1.5, 2) = (2, 2)', K.w, 16], ['so Tu ∈ range p(T)', K.w, 16]], cx, 162, { lh: 34 });
        tx(ctx, 'p(z) = z gives 5.4 again:', cx, 330, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'null T and range T are T-invariant', cx, 358, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'right: the square T, p(T), T, p(T) commutes', cx, 420, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      // ---- right: the plane of T(x, y) = (x + y, 2y)
      fade(ctx, 0.55 + 0.45 * G(p, 2), () => {
        panel(ctx, 490, 52, 440, 420, { color: K.T });
        tx(ctx, 'T(x, y) = (x + y, 2y) on R^{2}', 710, 72, { size: 15, color: K.T });
        fade(ctx, 1 - W(p, 4), () => B.draw(ctx));
        fade(ctx, W(p, 4), () => B2.draw(ctx));
        const O = [0, 0];
        fade(ctx, 1 - G(p, 2), () => {
          poly(ctx, [[0, 0], [1, 0], [1, 1], [0, 1]].map(q => [B.X(q[0]), B.Y(q[1])]), K.v, 0.2, { stroke: true });
          poly(ctx, [[0, 0], [1, 0], [2, 2], [1, 2]].map(q => [B.X(q[0]), B.Y(q[1])]), K.w, 0.14, { stroke: true, dash: [5, 4] });
          tx(ctx, 'unit square', B.X(0.5), B.Y(0.5), { size: 13.5, font: 'sans', color: K.v });
          tx(ctx, 'its image under T', B.X(1.6) + 14, B.Y(2) - 14, { size: 13.5, font: 'sans', color: K.w, align: 'left' });
          tx(ctx, 'p(T) = T - I,  q(T) = T + I', 710, 420, { size: 15, color: K.p });
          tx(ctx, 'powers T^{0} = I, T, T^{2} act on the same plane', 710, 448, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
        fade(ctx, W(p, 2), () => {
          const v = [0.5, 1], pv = [1, 1], qv = [2, 3], e = [3, 3];
          arr(ctx, B, O, v, K.v, { width: 3 });
          tx(ctx, 'v', B.X(0.5) - 10, B.Y(1) - 6, { size: 16, color: K.v, align: 'right' });
          dot(ctx, B.X(1), B.Y(1), K.w, 5); dot(ctx, B.X(2), B.Y(3), K.w, 5);
          bow(ctx, B.X(0.5) + 6, B.Y(1), B.X(1) - 4, B.Y(1) + 6, K.p, { bend: 18, width: 2 });
          bow(ctx, B.X(1) + 6, B.Y(1) + 2, B.X(3) - 6, B.Y(3) + 6, K.p, { bend: 36, width: 2 });
          bow(ctx, B.X(0.5) + 4, B.Y(1) - 6, B.X(2) - 6, B.Y(3) + 2, K.p, { bend: -26, width: 2, dash: [6, 4] });
          bow(ctx, B.X(2) + 6, B.Y(3) - 2, B.X(3) - 8, B.Y(3) - 4, K.p, { bend: -20, width: 2, dash: [6, 4] });
          tx(ctx, 'p(T)v = (1, 1)', B.X(1) + 8, B.Y(1) + 24, { size: 14.5, color: K.w, align: 'left' });
          tx(ctx, 'q(T)v = (2, 3)', B.X(2) - 10, B.Y(3) - 16, { size: 14.5, color: K.w, align: 'right' });
          dot(ctx, B.X(3), B.Y(3), K.hi, 8);
          tx(ctx, '(3, 3)', B.X(3) + 12, B.Y(3) + 4, { size: 15, color: K.hi, align: 'left' });
          tx(ctx, 'solid: q(T)p(T)v     dashed: p(T)q(T)v', 710, 420, { size: 14.5, color: K.p });
          tx(ctx, 'both routes end at (T^{2} - I)v = (3, 3)', 710, 448, { size: 14, font: 'sans', color: K.hi });
        });
        fade(ctx, W(p, 3), () => {
          line(ctx, B, O, [1, 0], K.bad, { width: 3.4 });
          tx(ctx, 'null p(T)', B.X(-1.1), B.Y(0) + 18, { size: 15, color: K.bad, align: 'left' });
          arr(ctx, B, O, [2.2, 0], K.v, { width: 3 });
          dot(ctx, B.X(2.2), B.Y(0), K.w, 10, { hollow: true });
          tx(ctx, 'u = (2.2, 0)', B.X(2.2) - 4, B.Y(0) - 20, { size: 15, color: K.v });
          tx(ctx, 'Tu = (2.2, 0)', B.X(2.2) + 6, B.Y(0) + 22, { size: 15, color: K.w });
          bow(ctx, B.X(2.2) - 4, B.Y(0) - 34, B.X(0) + 6, B.Y(0) - 6, K.p, { bend: 40, width: 2 });
          tx(ctx, 'p(T)', B.X(1.0), B.Y(1.25), { size: 15, color: K.p });
          dot(ctx, B.X(0), B.Y(0), K.s, 6);
          tx(ctx, 'Tu stays on the red line: p(T)(Tu) = 0', 710, 430, { size: 14.5, font: 'sans', color: K.bad });
        });
        fade(ctx, W(p, 4), () => {
          line(ctx, B2, O, [1, 1], K.w, { width: 3.4 });
          tx(ctx, 'range p(T)', B2.X(2.35) - 10, B2.Y(2.5), { size: 15, color: K.w, align: 'right' });
          const v = [0.5, 1], u = [1, 1], Tv = [1.5, 2], Tu = [2, 2];
          arr(ctx, B2, O, v, K.v, { width: 2.6 }); arr(ctx, B2, O, Tv, K.v, { width: 2.2 });
          arr(ctx, B2, O, Tu, K.w, { width: 2.6 }); arr(ctx, B2, O, u, K.w, { width: 3 });
          tx(ctx, 'v', B2.X(0.5) - 10, B2.Y(1), { size: 16, color: K.v, align: 'right' });
          tx(ctx, 'Tv', B2.X(1.5) - 8, B2.Y(2) - 8, { size: 16, color: K.v, align: 'right' });
          tx(ctx, 'u', B2.X(1) + 12, B2.Y(1) + 10, { size: 16, color: K.w, align: 'left' });
          tx(ctx, 'Tu = (2, 2)', B2.X(2) + 12, B2.Y(2) + 10, { size: 16, color: K.w, align: 'left' });
          bow(ctx, B2.X(0.5) + 5, B2.Y(1) + 4, B2.X(1) - 4, B2.Y(1) + 6, K.p, { bend: 14, width: 2 });
          bow(ctx, B2.X(1.5) + 6, B2.Y(2) + 2, B2.X(2) - 4, B2.Y(2) + 4, K.p, { bend: 14, width: 2 });
          bow(ctx, B2.X(0.5) - 4, B2.Y(1) - 6, B2.X(1.5) - 8, B2.Y(2) - 2, K.T, { bend: -30, width: 2, dash: [5, 4] });
          bow(ctx, B2.X(1) + 8, B2.Y(1) + 2, B2.X(2) + 6, B2.Y(2) + 8, K.T, { bend: 34, width: 2, dash: [5, 4] });
          tx(ctx, 'orange: p(T)     dashed gold: T', 710, 420, { size: 14.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'Tu = 2u lies on the teal line', 710, 448, { size: 14, font: 'sans', color: K.w });
        });
      });
    }, { st: 0 });
    const n = F.note(s, "Ex 5.15 on P(R) with Dq = q′ and p(x) = 7 − 3x + 5x^{2}: (p(D))q = 7q − 3q′ + 5q″.");
    s.step('5.13-5.14: T<sup>0</sup> = I turns constant term a<sub>0</sub> into a<sub>0</sub> I (not scalar a<sub>0</sub>); T<sup>−m</sup> = (T<sup>−1</sup>)<sup>m</sup> for invertible T.', t => {
      F.say(t, n, "Ex 5.15 on P(R) with Dq = q′ and p(x) = 7 − 3x + 5x^{2}: (p(D))q = 7q − 3q′ + 5q″.");
    });
    s.step('5.17(a) Homomorphism: (pq)(z) = Σ<sub>j</sub> Σ<sub>k</sub> a<sub>j</sub> b<sub>k</sub> z<sup>j+k</sup> ⇒ (pq)(T) = Σ<sub>j</sub> Σ<sub>k</sub> a<sub>j</sub> b<sub>k</sub> T<sup>j+k</sup>.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Using T^{j+k} = T^{j} T^{k} and distributivity in L(V) factors this into (Σ_{j} a_{j} T^{j})(Σ_{k} b_{k} T^{k}) = p(T)q(T).');
    });
    s.step('5.17(b) Commutativity: p(T)q(T) = (pq)(T) = (qp)(T) = q(T)p(T)', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Every Chapter 4 scalar factorization p(z) = c prod(z − λ_{k}) becomes p(T) = c prod(T − λ_{k} I).');
    });
    s.step('5.18 Invariance of null p(T): if u ∈ null p(T), then p(T)(Tu) = (p(T)T)u = (Tp(T))u = T(p(T)u) = T(0) = 0.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Thus Tu in null p(T) for every u ∈ null p(T).');
    });
    s.step('5.18 Invariance of range p(T): if u = p(T)v in range p(T), then Tu = T(p(T)v) = p(T)(Tv) lies in range p(T).', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Special case p(z) = z recovers invariance of null T and range T (5.4).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 5.19-5.20
  (function () {
    if (!document.getElementById('s-complex-eigenvalue-existence-519-520')) return;
    const s = new Scene('#s-complex-eigenvalue-existence-519-520');
    F.title(s, 'Sections 5.19-5.20: v, Tv, .., T^{n}v are dependent, and a zero of p hands us an eigenvector');
    // T(x, y) = (2x + y, x + 2y), n = 2, v = (1, 0): Tv = (2, 1), T^2 v = (5, 4), T^2 v - 4Tv + 3v = 0
    const A = plane({ x: 40, y: 84, w: 420, h: 290, xr: [-3.6, 5.8], yr: [-1.0, 4.6] });
    const Cz = plane({ x: 520, y: 150, w: 380, h: 180, xr: [-1, 4.5], yr: [-1.3, 1.3], xlab: 'Re', ylab: 'Im', ticks: { x: [1, 2, 3, 4] } });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the plane
      fade(ctx, 1 - 0.55 * G(p, 4), () => {
        panel(ctx, 30, 52, 440, 420, { color: K.T, title: 'T(x, y) = (2x + y, x + 2y),  v = (1, 0)' });
        A.draw(ctx);
        const O = [0, 0], v = [1, 0], Tv = [2, 1], T2v = [5, 4];
        // Krylov vectors
        fade(ctx, 1 - 0.8 * G(p, 3), () => arr(ctx, A, O, T2v, K.w, { width: 2.6 }));
        fade(ctx, 1 - G(p, 3), () => tx(ctx, 'T^{2}v = (5, 4)', A.X(5) - 8, A.Y(4) - 14, { size: 15, color: K.w, align: 'right' }));
        arr(ctx, A, O, Tv, K.w, { width: 2.6 }); arr(ctx, A, O, v, K.v, { width: 3 });
        tx(ctx, 'v', A.X(1) - 2, A.Y(0) + 16, { size: 16, color: K.v });
        tx(ctx, 'Tv', A.X(2) + 10, A.Y(1) + 10, { size: 16, color: K.w, align: 'left' });
        // the relation T^2 v - 4Tv + 3v = 0 as a closed chain
        fade(ctx, G(p, 1) * (1 - 0.7 * G(p, 3)), () => {
          arr(ctx, A, T2v, [-3, 0], K.p, { width: 2.4, dash: [7, 4], u: p.ch });
          arr(ctx, A, [-3, 0], O, K.p, { width: 2.4, dash: [7, 4], u: clamp(p.ch * 2 - 1) });
          tx(ctx, '-4Tv', A.X(1) - 8, A.Y(2) - 14, { size: 15, color: K.p, align: 'right' });
          tx(ctx, '+3v', A.X(-1.5), A.Y(0) - 14, { size: 15, color: K.p });
          dot(ctx, A.X(0), A.Y(0), K.hi, 9, { hollow: true });
        });
        tx(ctx, 'n = 2: three vectors v, Tv, T^{2}v in R^{2}', 250, 404, { size: 14.5, color: C.GREY_A });
        fade(ctx, 1 - G(p, 3), () => tx(ctx, 'they must be linearly dependent (2.22)', 250, 434, { size: 14, font: 'sans', color: C.GREY_B }));
        // the eigenvector w = q(T)v = Tv - v = (1, 1)
        fade(ctx, G(p, 3), () => {
          line(ctx, A, O, [1, 1], K.U, { width: 2.6 });
          arr(ctx, A, O, [3, 3], K.w, { width: 2.8 });
          arr(ctx, A, v, Tv, K.p, { width: 2, dash: [5, 4] });
          arr(ctx, A, O, [1, 1], K.hi, { width: 3.4 });
          tx(ctx, 'w = Tv - v = (1, 1)', A.X(1) - 10, A.Y(1) - 10, { size: 15, color: K.hi, align: 'right' });
          tx(ctx, 'Tw = (3, 3) = 3w', A.X(3) + 10, A.Y(3) + 14, { size: 15, color: K.w, align: 'left' });
          tx(ctx, 'eigenline of λ = 3', A.X(3.7) - 12, A.Y(3.7) - 4, { size: 15, color: K.e, align: 'right' });
          tx(ctx, 'w ≠ 0 and (T - 3I)w = 0', 250, 434, { size: 14.5, color: K.e });
        });
      });
      // ---- right panel
      panel(ctx, 490, 52, 440, 420, { color: C.GREY_D });
      const cx = 710;
      fade(ctx, W(p, 0), () => {
        head(ctx, 'Step 1: the list v, Tv, .., T^{n}v', cx, 80, K.v);
        tx(ctx, 'dim V = n > 0 and any v ≠ 0', cx, 116, { size: 15, color: C.GREY_A });
        const lab = ['v', 'Tv', 'T^{2}v'], val = [['1', '0'], ['2', '1'], ['5', '4']];
        lab.forEach((l, i) => {
          tx(ctx, l + ' =', 640, 166 + i * 52, { size: 16, color: i ? K.w : K.v, align: 'right' });
          slots(ctx, 652, 148 + i * 52, val[i], { cw: 46, ch: 34, gap: 6, color: i ? K.w : K.v });
        });
        tx(ctx, 'n + 1 = 3 vectors, dimension n = 2', cx, 330, { size: 15, color: K.s });
        tx(ctx, 'a list longer than a spanning list is dependent', cx, 362, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'works for every nonzero v, over C', cx, 420, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, 'Step 2: the smallest annihilating p', cx, 80, K.p);
        tx(ctx, 'T^{2}v - 4Tv + 3v = 0', cx, 126, { size: 20, color: K.p });
        tx(ctx, 'p(z) = z^{2} - 4z + 3,   p(T)v = 0', cx, 168, { size: 17, color: K.p });
        rows(ctx, [['degree 1 is impossible here: v, Tv are independent', C.GREY_A, 14, 'sans'], ['degree 0 is impossible always: (cI)v = cv ≠ 0', C.GREY_A, 14, 'sans']], cx, 222, { lh: 30 });
        tx(ctx, 'left: the chain T^{2}v, -4Tv, +3v returns to 0', cx, 340, { size: 14, font: 'sans', color: K.hi });
      });
      fade(ctx, G(p, 2) * (1 - G(p, 4)), () => {
        head(ctx, p.st < 2.5 ? 'Step 3: factor p over C (4.12, 4.6)' : 'Step 4: the eigenvector q(T)v', cx, 80, K.e);
        tx(ctx, 'p(z) = (z - 3)(z - 1)', cx, 120, { size: 18, color: K.p });
        Cz.draw(ctx);
        dot(ctx, Cz.X(1), Cz.Y(0), K.e, 7); dot(ctx, Cz.X(3), Cz.Y(0), K.e, 9);
        tx(ctx, 'λ = 3', Cz.X(3), Cz.Y(0) - 22, { size: 15, color: K.e });
        tx(ctx, 'zero 1', Cz.X(1), Cz.Y(0) - 22, { size: 14, color: K.e });
        fade(ctx, W(p, 2), () => {
          tx(ctx, 'FTA: some zero λ ∈ C always exists', cx, 352, { size: 14.5, font: 'sans', color: K.e });
          tx(ctx, 'q(z) = z - 1:  0 = p(T)v = (T - 3I)(q(T)v)', cx, 386, { size: 15, color: C.GREY_A });
          tx(ctx, 'here the zeros happen to be real, so we can draw them', cx, 430, { size: 13, font: 'sans', color: C.GREY_B });
        });
        fade(ctx, W(p, 3), () => {
          tx(ctx, 'w = q(T)v = Tv - v = (1, 1)', cx, 352, { size: 16, color: K.hi });
          tx(ctx, 'deg q = 1 < 2 = deg p, so q(T)v ≠ 0', cx, 384, { size: 15, color: C.GREY_A });
          tx(ctx, '(T - 3I)w = (3, 3) - (3, 3) = 0', cx, 416, { size: 15, color: K.e });
        });
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, '5.20: dim V < ∞ is needed', cx, 80, K.bad);
        tx(ctx, '(Tp)(z) = z p(z) on P(C)', cx, 114, { size: 17, color: K.T });
        const lab = ['p = 2 + z', 'Tp = 2z + z^{2}', 'λp = 2λ + λz'], val = [['2', '1', '0', '0'], ['0', '2', '1', '0'], ['2λ', 'λ', '0', '0']];
        tx(ctx, '1', 676, 148, { size: 13, color: C.GREY_C }); tx(ctx, 'z', 724, 148, { size: 13, color: C.GREY_C });
        tx(ctx, 'z^{2}', 772, 148, { size: 13, color: C.GREY_C }); tx(ctx, 'z^{3}', 820, 148, { size: 13, color: C.GREY_C });
        lab.forEach((l, i) => {
          tx(ctx, l, 640, 180 + i * 50, { size: 15, color: [K.v, K.w, K.e][i], align: 'right' });
          slots(ctx, 654, 162 + i * 50, val[i], { cw: 44, ch: 34, gap: 4, color: [K.v, K.w, K.e][i], size: 14.5 });
        });
        rows(ctx, [['deg Tp = deg p + 1 > deg(λp)', K.bad, 16], ['so Tp = λp has no solution p ≠ 0', K.bad, 15, 'sans'], ['T has no eigenvalues on infinite-dimensional P(C)', C.GREY_B, 13.5, 'sans']], cx, 344, { lh: 32 });
      });
    }, { st: 0, ch: 0 });
    const n = F.note(s, 'The n + 1 vectors v, Tv, T^{2} v, …, T^{n} v in n-dimensional V cannot be linearly independent (2.22).');
    s.step('5.19 Step 1: Let dim<sub>C</sub> V = n &gt; 0 and pick any v ∈ V with v ≠ 0', t => {
      F.say(t, n, 'The n + 1 vectors v, Tv, T^{2} v, …, T^{n} v in n-dimensional V cannot be linearly independent (2.22).');
    });
    s.step('5.19 Step 2: Therefore some nonzero linear combination vanishes → choose nonconstant p of smallest degree with p(T)v = 0.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      t.to(L, { ch: 1 }, { dur: 1.4, delay: 0.4 });
      F.say(t, n, '(Degree ≥ 1 because a nonzero constant c gives (cI)v = cv ≠ 0.)');
    });
    s.step('5.19 Step 3: By Fundamental Theorem of Algebra (4.12) & Factor Theorem (4.6), p(z) = (z − λ) q(z) for some λ ∈ C.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Apply 5.17(a) to v: 0 = p(T)v = ((T − λ I)q(T))v = (T − λ I)(q(T)v).');
    });
    s.step('5.19 Step 4: Because deg q = deg p − 1 &lt; deg p, minimality of deg p guarantees w = q(T)v ≠ 0.', t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, 'Thus w ≠ 0 satisfies (T − λ I)w = 0 (Tw = λ w): λ is an eigenvalue of T.');
    });
    s.step('5.20 Sharpness of dim V &lt; ∞: on infinite-dimensional P(C), (Tp)(z) = z p(z) increases the degree of every p ≠ 0 by 1.', t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, 'Since deg(λ p) ≤ deg p < deg p + 1, Tp = λ p has no nonzero solution p, so T has no eigenvalues.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 5.21-5.24
  (function () {
    if (!document.getElementById('s-minimal-poly-induction-proof-521-524')) return;
    const s = new Scene('#s-minimal-poly-induction-proof-521-524');
    F.title(s, 'Sections 5.21-5.24: building the minimal polynomial from one vector and induction on dim V');
    // T(x, y, z) = (-y, x, 2z) on R^3, u = e_1, q(z) = 1 + z^2, s(z) = z - 2
    const Pj = proj3(272, 336, 92);
    const L = F.layer(s, (ctx, p) => {
      fade(ctx, 1 - 0.5 * G(p, 4), () => {
        panel(ctx, 30, 52, 470, 420, { color: K.T, title: 'T(x, y, z) = (-y, x, 2z) on R^{3},  n = 3' });
        // null q(T) = span(e_1, e_2): the plane z = 0
        fade(ctx, G(p, 1), () => {
          const c = 1.3;
          poly(ctx, [[c, c, 0], [c, -c, 0], [-c, -c, 0], [-c, c, 0]].map(q => Pj(...q)), p.st > 2.5 ? K.U : K.bad, 0.13, { stroke: true, width: 1.2 });
          tx(ctx, 'null q(T)', ...Pj(1.3, -1.3, 0).map((v, i) => v + (i ? 18 : 0)), { size: 15, color: p.st > 2.5 ? K.U : K.bad, align: 'left' });
        });
        Pj.axes(ctx, 1.8, 1.8, 2.2);
        // range q(T) = span(e_3)
        fade(ctx, G(p, 2), () => {
          seg(ctx, ...Pj(0, 0, -0.55), ...Pj(0, 0, 2.2), K.w, { width: 4 });
          tx(ctx, 'range q(T)', ...Pj(0, 0, 2.1).map((v, i) => v + (i ? 0 : 12)), { size: 15, color: K.w, align: 'left' });
        });
        // u, Tu, T^2 u
        fade(ctx, 1 - 0.8 * G(p, 3), () => {
          v3(ctx, Pj, [0, 0, 0], [1, 0, 0], K.v, { width: 3.2 });
          fade(ctx, G(p, 1), () => {
            v3(ctx, Pj, [0, 0, 0], [0, 1, 0], K.w, { width: 2.8 });
            v3(ctx, Pj, [0, 0, 0], [-1, 0, 0], K.w, { width: 2.8 });
          });
        });
        fade(ctx, 1 - G(p, 3), () => {
          tx(ctx, 'u = e_{1}', ...Pj(1, 0, 0).map((v, i) => v + (i ? 16 : -6)), { size: 15, color: K.v, align: 'right' });
          fade(ctx, G(p, 1), () => {
            tx(ctx, 'Tu = e_{2}', ...Pj(0, 1, 0).map((v, i) => v + (i ? -14 : 4)), { size: 15, color: K.w });
            tx(ctx, 'T^{2}u = -u', ...Pj(-1, 0, 0).map((v, i) => v + (i ? -16 : 0)), { size: 15, color: K.w });
          });
        });
        fade(ctx, W(p, 1), () => tx(ctx, 'q(T)u = T^{2}u + u = 0', 265, 440, { size: 16, color: K.p }));
        fade(ctx, W(p, 2), () => {
          v3(ctx, Pj, [0, 0, 0], [0, 0, 2], K.w, { width: 2.6 });
          v3(ctx, Pj, [0, 0, 0], [0, 0, 1], K.v, { width: 3.2 });
          tx(ctx, 'e_{3}', ...Pj(0, 0, 1).map((v, i) => v + (i ? 0 : -12)), { size: 15, color: K.v, align: 'right' });
          tx(ctx, 'Te_{3} = 2e_{3}', ...Pj(0, 0, 2).map((v, i) => v + (i ? 0 : -12)), { size: 15, color: K.w, align: 'right' });
          tx(ctx, 'range q(T) is T-invariant (5.18)', 265, 440, { size: 14, font: 'sans', color: K.w });
        });
        fade(ctx, G(p, 3), () => {
          const v = [0.8, 0.6, 0.2];
          seg(ctx, ...Pj(0.8, 0.6, 0), ...Pj(...v), C.GREY_C, { width: 1.2, dash: [3, 4] });
          v3(ctx, Pj, [0, 0, 0], v, K.v, { width: 2.8 });
          tx(ctx, 'v = (0.8, 0.6, 0.2)', ...Pj(...v).map((x, i) => x + (i ? -8 : 10)), { size: 14.5, color: K.v, align: 'left' });
          v3(ctx, Pj, [0, 0, 0], [0, 0, 1], K.hi, { width: 3.2 });
          bow(ctx, ...Pj(...v).map((x, i) => x + (i ? -10 : -4)), ...Pj(0, 0, 1).map((x, i) => x + (i ? 4 : 6)), K.p, { bend: 30, width: 2 });
          tx(ctx, 'q(T)', ...Pj(0, 0, 0.75).map((x, i) => x + (i ? 0 : 36)), { size: 15, color: K.p, align: 'left' });
          tx(ctx, 'q(T)v = (0, 0, 1)', ...Pj(0, 0, 1).map((x, i) => x + (i ? -6 : -12)), { size: 14.5, color: K.hi, align: 'right' });
          bow(ctx, ...Pj(0, 0, 1).map((x, i) => x + (i ? 0 : -8)), ...Pj(0, 0, 0).map((x, i) => x + (i ? -4 : -8)), K.p, { bend: 26, width: 2 });
          tx(ctx, 's(T)', ...Pj(0, 0, 0.5).map((x, i) => x + (i ? 0 : -48)), { size: 15, color: K.p, align: 'right' });
          dot(ctx, ...Pj(0, 0, 0), K.s, 6);
          tx(ctx, 's(T)(0, 0, 1) = (0, 0, 2) - 2(0, 0, 1) = 0', 265, 440, { size: 14.5, color: K.s });
        });
      });
      // ---- right panel
      panel(ctx, 510, 52, 420, 420, { color: C.GREY_D });
      const cx = 720;
      fade(ctx, W(p, 0), () => {
        head(ctx, 'Base case: dim V = 0', cx, 80, K.p);
        tx(ctx, 'V = {0}:  p(z) = 1,  p(T) = I = 0', cx, 116, { size: 16, color: K.p });
        head(ctx, 'Inductive step: dim V = n > 0', cx, 170, K.v);
        rows(ctx, [['pick u ≠ 0 (here u = e_{1})', K.v, 15], ['smallest m with T^{m}u ∈ span(u, .., T^{m-1}u)', C.GREY_A, 15], ['Lemma 2.19: m ≤ n', K.s, 15]], cx, 206, { lh: 32 });
        tx(ctx, 'assume 5.22 for every space of dimension < n', cx, 330, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, '5.23: a monic q with q(T)u = 0', cx, 80, K.p);
        tx(ctx, 'u, Tu independent;  T^{2}u = -u:  m = 2', cx, 116, { size: 15, color: C.GREY_A });
        tx(ctx, 'q(z) = 1 + 0z + z^{2}', cx, 154, { size: 19, color: K.p });
        tx(ctx, 'c_{0} = 1,  c_{1} = 0', cx, 186, { size: 15, color: K.s });
        rows(ctx, [['q(T)(T^{k}u) = T^{k}(q(T)u) = 0', C.GREY_A, 16], ['so u, Tu lie in null q(T)', K.bad, 15, 'sans'], ['m = 2 independent vectors in null q(T)', K.bad, 15, 'sans']], cx, 236, { lh: 32 });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, '5.22: the dimension drops', cx, 80, K.s);
        tx(ctx, 'q(T)(x, y, z) = (0, 0, 5z)', cx, 116, { size: 16, color: K.p });
        rows(ctx, [['dim null q(T) = 2 ≥ m', K.U, 16], ['dim range q(T) = 3 - 2 = 1 ≤ n - m', K.w, 16]], cx, 160, { lh: 34 });
        slots(ctx, 642, 236, ['e_{1}', 'e_{2}', 'e_{3}'], { cw: 48, ch: 36, gap: 8, color: i => (i < 2 ? K.U : K.w), fill: i => (i < 2 ? K.U : K.w) });
        tx(ctx, 'null', 690, 292, { size: 14, font: 'sans', color: K.U });
        tx(ctx, 'range', 798, 292, { size: 14, font: 'sans', color: K.w });
        tx(ctx, 'induction applies to T|_{range q(T)}', cx, 340, { size: 15, color: C.GREY_A });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, 'Combine: (sq)(T) = 0', cx, 80, K.p);
        tx(ctx, 'T|_{range q(T)} = 2I:  s(z) = z - 2', cx, 116, { size: 16, color: K.p });
        tx(ctx, 'deg s = 1 ≤ n - m = 1', cx, 146, { size: 15, color: K.s });
        tx(ctx, '((sq)(T))v = s(T)(q(T)v) = 0', cx, 190, { size: 16, color: C.GREY_A });
        tx(ctx, 'for every v ∈ V', cx, 218, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, '(sq)(z) = (z - 2)(z^{2} + 1)', cx, 266, { size: 17, color: K.p });
        tx(ctx, '= z^{3} - 2z^{2} + z - 2', cx, 298, { size: 17, color: K.p });
        tx(ctx, 'monic, degree 1 + 2 = 3 ≤ dim V', cx, 340, { size: 15, color: K.s });
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, 'Uniqueness: two monic p, r of least degree', cx, 80, K.e);
        const lab = ['p', 'r', 'p - r'], val = [['-2', '1', '-2', '1'], ['d_{0}', 'd_{1}', 'd_{2}', '1'], ['-2 - d_{0}', '1 - d_{1}', '-2 - d_{2}', '0']];
        ['1', 'z', 'z^{2}', 'z^{3}'].forEach((h, i) => tx(ctx, h, 606 + i * 78, 116, { size: 13.5, color: C.GREY_C }));
        lab.forEach((l, i) => {
          tx(ctx, l, 566, 148 + i * 48, { size: 16, color: [K.p, K.p, K.e][i], align: 'right' });
          slots(ctx, 572, 130 + i * 48, val[i], { cw: 70, ch: 34, gap: 8, color: j => (i === 2 && j === 3 ? K.bad : [K.p, K.p, K.e][i]), size: 14 });
        });
        rows(ctx, [['leading 1s cancel: deg(p - r) < 3', K.bad, 15], ['(p - r)(T) = 0 - 0 = 0', C.GREY_A, 15], ['if p - r ≠ 0, dividing by its leading', C.GREY_A, 14, 'sans'], ['coefficient gives a smaller monic annihilator', C.GREY_A, 14, 'sans'], ['so p = r: the minimal polynomial', K.s, 15, 'sans']], cx, 304, { lh: 30 });
      });
    }, { st: 0 });
    const n = F.note(s, 'For dim V = n > 0, pick u ≠ 0; by Lemma 2.19, the smallest m with T^{m} u ∈ span(u, …, T^{m−1}u) has m ≤ n.');
    s.step('5.21-5.22 Base case dim V = 0: I = 0 on {0}, so constant monic polynomial p(z) = 1 has p(T) = I = 0.', t => {
      F.say(t, n, 'For dim V = n > 0, pick u ≠ 0; by Lemma 2.19, the smallest m with T^{m} u ∈ span(u, …, T^{m−1}u) has m ≤ n.');
    });
    s.step('5.23 Form monic q(z) = c<sub>0</sub> + c<sub>1</sub> z + ⋯ + c<sub>m−1</sub> z<sup>m−1</sup> + z<sup>m</sup> so q(T)u = 0', t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, 'Then q(T)(T^{k} u) = T^{k}(q(T)u) = 0 for all k ≥ 0 → all m independent vectors u, …, T^{m−1}u lie in null q(T).');
    });
    s.step('5.22 Dimension drop: dim null q(T) ≥ m ⇒ dim range q(T) = dim V − dim null q(T) ≤ n − m.', t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, 'Because range q(T) is T-invariant (5.18), apply induction hypothesis to T restricted to range q(T).');
    });
    s.step('5.22 Combine: monic s with deg s ≤ n − m and s(T|<sub>range q(T)</sub>) = 0 gives ((sq)(T))v = s(T)(q(T)v) = 0 for every v ∈ V.', t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, 'Product sq is monic of degree deg s + m ≤ (n − m) + m = dim V and kills T, so a minimal one exists.');
    });
    s.step('5.22 Uniqueness: if monic p and r of minimum degree both satisfy p(T) = r(T) = 0, leading terms cancel in p − r.', t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, 'If p − r ≠ 0, rescaling p − r to be monic would give a smaller degree than deg p, a contradiction; so p = r.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 6: 5.25-5.28
  (function () {
    if (!document.getElementById('s-krylov-shortcut-companion-525-528')) return;
    const s = new Scene('#s-krylov-shortcut-companion-525-528');
    F.title(s, 'Sections 5.25-5.28: one Krylov system finds the minimal polynomial, here 3 - 6z + z^{5}');
    // Example 5.26: T(z_1, .., z_5) = (-3z_5, z_1 + 6z_5, z_2, z_3, z_4)
    const M = [[0, 0, 0, 0, -3], [1, 0, 0, 0, 6], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]];
    const I5 = M.map((r, i) => r.map((_, j) => (i === j ? 1 : 0)));
    const Mp = [I5]; for (let k = 1; k <= 5; k++) Mp.push(mul(Mp[k - 1], M));
    const Cz = plane({ x: 596, y: 124, w: 318, h: 260, xr: [-2.3, 2.3], yr: [-1.95, 1.95], xlab: 'Re', ylab: 'Im' });
    const zeros = [[-1.6709, 0], [0.5055, 0], [1.4016, 0], [-0.1181, 1.5875], [-0.1181, -1.5875]];
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 52, 540, 420, { color: K.T });
      const cx = 300;
      // step 0: n^2 equations for each m
      fade(ctx, W(p, 0), () => {
        head(ctx, 'Book p. 145: test m = 1, 2, .. with matrices', cx, 78, K.T);
        const xs = [80, 205, 330, 462], lab = ['c_{0}', '+ c_{1}', '+ c_{2}', '= -'];
        [Mp[0], Mp[1], Mp[2], Mp[3]].forEach((m, i) => {
          tx(ctx, lab[i], xs[i] - 6, 160, { size: 16, color: i < 3 ? K.s : K.T, align: 'right' });
          mini(ctx, xs[i], 120, m, 16, K.T);
          tx(ctx, ['I', 'T', 'T^{2}', 'T^{3}'][i], xs[i] + 40, 218, { size: 15, color: K.T });
        });
        rows(ctx, [['m = 3 shown: one equation per matrix entry', C.GREY_A, 14.5, 'sans'], ['n^{2} = 25 equations in m unknowns c_{0}, .., c_{m-1}', K.s, 16], ['inconsistent for m = 1, 2, 3, 4;  solvable at m = 5', C.GREY_A, 14.5, 'sans'], ['exact over Q: rational T gives rational c_{k}', C.GREY_B, 14, 'sans']], cx, 270, { lh: 34 });
      });
      // step 1: the Krylov system with v = e_1
      fade(ctx, W(p, 1) + 0.45 * W(p, 2), () => {
        head(ctx, '5.25: one n × n system  [v, Tv, .., T^{n-1}v] c = -T^{n}v', cx, 78, K.v);
        const x0 = 70, y0 = 128;
        ['v', 'Tv', 'T^{2}v', 'T^{3}v', 'T^{4}v'].forEach((h, j) => tx(ctx, h, x0 + 17 + j * 34, y0 - 16, { size: 13.5, color: K.v }));
        matrix(ctx, x0, y0, I5.map(r => r.map(String)), { cw: 34, ch: 28, color: (r, c) => (r === c ? K.v : C.GREY_C), bg: (r, c) => (r === c ? K.v : null) });
        matrix(ctx, 262, y0, [['c_{0}'], ['c_{1}'], ['c_{2}'], ['c_{3}'], ['c_{4}']], { cw: 44, ch: 28, color: () => K.s });
        tx(ctx, '=', 330, y0 + 70, { size: 18, color: C.GREY_A });
        matrix(ctx, 350, y0, [['3'], ['-6'], ['0'], ['0'], ['0']], { cw: 40, ch: 28, color: () => K.w });
        tx(ctx, '-T^{5}v', 370, y0 - 16, { size: 13.5, color: K.w });
        tx(ctx, 'v = e_{1}', 470, y0 + 40, { size: 16, color: K.v });
        tx(ctx, 'Krylov', 470, y0 + 74, { size: 14, font: 'sans', color: C.GREY_B });
        tx(ctx, 'matrix = I', 470, y0 + 94, { size: 14, font: 'sans', color: C.GREY_B });
        rows(ctx, [['unique solution c = (3, -6, 0, 0, 0)', K.s, 16], ['minpoly = z^{5} - 6z + 3', K.p, 18], ['5 equations instead of 25 for each m', C.GREY_A, 14.5, 'sans']], cx, 320, { lh: 36 });
      });
      // step 3: the companion matrix walks e_1 down the basis
      fade(ctx, G(p, 2), () => {
        fade(ctx, W(p, 3) + W(p, 4) * 0.5, () => {
          head(ctx, 'Example 5.26: the matrix of T', cx, 78, K.T);
          matrix(ctx, 52, 120, M.map(r => r.map(String)), { cw: 32, ch: 30, color: (r, c) => (c === 4 && (r === 0 || r === 1) ? K.p : M[r][c] ? K.T : C.GREY_C) });
          tx(ctx, 'last column: -3, 6 from p', 132, 288, { size: 13.5, font: 'sans', color: K.p });
          const lab = ['e_{1}', 'Te_{1}', 'T^{2}e_{1}', 'T^{3}e_{1}', 'T^{4}e_{1}', 'T^{5}e_{1}'];
          lab.forEach((l, k) => {
            const y = 102 + k * 38, x = Mp[k].map(r => r[0]);
            tx(ctx, l, 316, y + 16, { size: 14.5, color: k < 5 ? K.v : K.w, align: 'right' });
            slots(ctx, 326, y, x.map(String), { cw: 34, ch: 30, gap: 4, size: 14, color: k < 5 ? K.v : K.w, textColor: j => (x[j] ? (k < 5 ? K.hi : K.w) : C.GREY_C) });
          });
          tx(ctx, 'T^{5}e_{1} = -3e_{1} + 6Te_{1}', cx, 350, { size: 16, color: K.w });
          tx(ctx, '3e_{1} - 6Te_{1} + T^{5}e_{1} = 0', cx, 384, { size: 17, color: K.p });
          tx(ctx, 'e_{1}, .., e_{5} independent: no lower degree works', cx, 420, { size: 14, font: 'sans', color: C.GREY_A });
        });
      });
      // ---- right panel
      panel(ctx, 580, 52, 350, 420, { color: C.GREY_D });
      const rx = 755;
      fade(ctx, clamp(3 - p.st) * (0.5 + 0.5 * W(p, 2)), () => {
        head(ctx, 'Book p. 145, re-measured', rx, 78, K.s);
        tx(ctx, 'random 4 × 4 integer T, v = e_{1}', rx, 106, { size: 14, color: C.GREY_A });
        tx(ctx, 'share with v, Tv, T^{2}v, T^{3}v a basis', rx, 128, { size: 13.5, font: 'sans', color: C.GREY_B });
        const bx = 610, bw = 290, X = pc => bx + (pc - 99) * bw;
        // axis 99% .. 100%
        seg(ctx, bx, 330, bx + bw, 330, C.GREY_C, { width: 1.4 });
        for (const pc of [99, 99.5, 100]) { seg(ctx, X(pc), 326, X(pc), 334, C.GREY_C, { width: 1.4 }); tx(ctx, pc + '%', X(pc), 348, { size: 13, font: 'sans', color: C.GREY_C }); }
        const bar = (y, pc, lab, val) => {
          ctx.save(); ctx.globalAlpha *= 0.7; ctx.fillStyle = K.s; ctx.fillRect(bx, y, (pc - 99) * bw * p.bars, 34); ctx.restore();
          tx(ctx, lab, bx, y - 12, { size: 14, color: C.GREY_A, align: 'left' });
          tx(ctx, val, bx + 8, y + 18, { size: 15, font: 'sans', color: C.WHITE, align: 'left', bold: true });
        };
        bar(176, 99.833, 'entries in [-10, 10]', '99.833%');
        bar(258, 99.9995, 'entries in [-100, 100]', '> 99.999%');
        seg(ctx, X(99.8), 150, X(99.8), 336, K.hi, { width: 1.6, dash: [5, 4] });
        tx(ctx, 'book: > 99.8%', X(99.8) - 6, 236, { size: 13, font: 'sans', color: K.hi, align: 'right' });
        tx(ctx, 'axis starts at 99%', rx, 384, { size: 13, font: 'sans', color: C.GREY_B });
        tx(ctx, 'the shortcut almost always applies', rx, 420, { size: 14, font: 'sans', color: K.s });
      });
      fade(ctx, G(p, 3), () => {
        head(ctx, 'Zeros of 3 - 6z + z^{5} (5.27, 5.28)', rx, 78, K.e);
        tx(ctx, '= eigenvalues of T', rx, 102, { size: 14, font: 'sans', color: K.e });
        Cz.draw(ctx);
        fade(ctx, G(p, 4), () => {
          const lab = [['-1.6709', 0, 18], ['0.5055', 0, -18], ['1.4016', 0, 18], ['-0.1181 + 1.5875i', 10, 0], ['-0.1181 - 1.5875i', 10, 0]];
          zeros.forEach(([a, b], i) => {
            dot(ctx, Cz.X(a), Cz.Y(b), K.e, 6);
            tx(ctx, lab[i][0], Cz.X(a) + lab[i][1], Cz.Y(b) + lab[i][2], { size: 13.5, color: K.e, align: lab[i][1] ? 'left' : 'center' });
          });
          tx(ctx, 'computed numerically (QR)', rx, 410, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'no formula in radicals exists for them', rx, 438, { size: 14, font: 'sans', color: K.bad });
        });
        fade(ctx, W(p, 3), () => tx(ctx, 'five zeros in C, to be found', rx, 420, { size: 14, font: 'sans', color: C.GREY_B }));
      });
    }, { st: 0, bars: 0.15 });
    const n = F.note(s, 'Guaranteed for every operator T, and rational entries produce rational coefficients.');
    s.step('Book p. 145 exact method: test m = 1, 2, … by solving c<sub>0</sub> I + ⋯ + c<sub>m−1</sub> T<sup>m−1</sup> = −T<sup>m</sup>.', t => {
      F.say(t, n, 'Guaranteed for every operator T, and rational entries produce rational coefficients.');
    });
    s.step('5.25 Fast single-vector Krylov shortcut (n = dim V): solve c<sub>0</sub> v + ⋯ + c<sub>n−1</sub> T<sup>n−1</sup> v = −T<sup>n</sup> v.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'If the n × n system has a unique solution (v, Tv, …, T^{n−1}v a basis), then z^{n} + ⋯ + c_{1} z + c_{0} is the minpoly.');
    });
    s.step('Book p. 145 Monte Carlo re-measured in Listing 5.1 on random 4x4 integer matrices with v = e<sub>1</sub>.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      t.to(L, { bars: 1 }, { dur: 1.2, delay: 0.5 });
      F.say(t, n, 'Entries in [−10, 10]: 99.833% > 99.8% unique solution; entries in [−100, 100]: > 99.999%.');
    });
    s.step('5.26 Companion matrix on F<sup>5</sup> with v = e<sub>1</sub>: Te<sub>1</sub>=e<sub>2</sub>, T<sup>2</sup> e<sub>1</sub>=e<sub>3</sub>, T<sup>3</sup> e<sub>1</sub>=e<sub>4</sub>, T<sup>4</sup> e<sub>1</sub>=e<sub>5</sub>.', t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, 'Since e_{1}, …, e_{5} is independent, 3e_{1} − 6Te_{1} + T^{5} e_{1} = 0 uniquely gives minpoly(T) = 3 − 6z + z^{5}.');
    });
    s.step('5.28 Unsolvability in radicals: zeros of 3 − 6z + z<sup>5</sup> (= eigenvalues of T by 5.27a) cannot be expressed in radicals.', t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, 'Re-measured via QR in ch05a_{checks}.py: −1.6709, 0.5055, 1.4016, −0.1181 ± 1.5875i.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 7: 5.27, 5.29-5.32
  (function () {
    if (!document.getElementById('s-minpoly-zeros-divisibility-527-532')) return;
    const s = new Scene('#s-minpoly-zeros-divisibility-527-532');
    F.title(s, 'Sections 5.27-5.32: the minimal polynomial (z - 1)(z - 3) of T(x, y) = (2x + y, x + 2y)');
    const Gp = plane({ x: 50, y: 84, w: 400, h: 212, xr: [-0.7, 4.5], yr: [-1.6, 4.2], equal: false, ticks: { x: [2, 4] }, xlab: 'z' });
    const B = plane({ x: 500, y: 84, w: 420, h: 330, xr: [-2.4, 5.2], yr: [-1.6, 5.0] });
    const pz = z => z * z - 4 * z + 3;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the graph of p and the algebra
      panel(ctx, 30, 52, 440, 420, { color: K.p });
      Gp.draw(ctx);
      curve(ctx, Gp, pz, -0.7, 4.5, K.p, { width: 2.8 });
      tx(ctx, 'p(z) = z^{2} - 4z + 3', Gp.X(2), Gp.Y(3.3), { size: 15, color: K.p });
      const hl = k => (p.st > 2.5 && p.st < 3.5 && k === 3) || (p.st < 1.5);
      for (const z of [1, 3]) dot(ctx, Gp.X(z), Gp.Y(0), K.e, hl(z) || W(p, 1) > 0.5 && z === 3 ? 8 : 6);
      tx(ctx, '1', Gp.X(1), Gp.Y(0) - 16, { size: 14, color: K.e }); tx(ctx, '3', Gp.X(3), Gp.Y(0) - 16, { size: 14, color: K.e });
      fade(ctx, W(p, 4), () => {
        dot(ctx, Gp.X(0), Gp.Y(3), K.s, 8);
        tx(ctx, 'p(0) = 3', Gp.X(0) + 12, Gp.Y(3) - 2, { size: 15, color: K.s, align: 'left' });
      });
      const cx = 250;
      fade(ctx, W(p, 0), () => rows(ctx, [['5.27(a) zero ⇒ eigenvalue', K.e, 15, 'sans'], ['p(3) = 0:  p(z) = (z - 3)q(z),  q(z) = z - 1', C.GREY_A, 15], ['q(T) ≠ 0 because deg q < deg p', C.GREY_A, 15], ['(T - 3I)(q(T)v) = p(T)v = 0', K.e, 16]], cx, 330, { lh: 34 }));
      fade(ctx, W(p, 1), () => rows(ctx, [['5.27(a) eigenvalue ⇒ zero', K.e, 15, 'sans'], ['Tv = λv ⇒ T^{k}v = λ^{k}v ⇒ p(T)v = p(λ)v', C.GREY_A, 15], ['v = (0.5, 0.5), λ = 3:  9v - 12v + 3v = 0v', C.GREY_A, 15], ['p(T) = 0 and v ≠ 0 force p(λ) = 0', K.e, 15]], cx, 330, { lh: 34 }));
      fade(ctx, W(p, 2), () => rows(ctx, [['5.29: q(T) = 0  ⇔  p divides q', K.p, 15, 'sans'], ['q = ps + r,  deg r < deg p (4.9)', C.GREY_A, 16], ['r(T) = q(T) - p(T)s(T) = q(T)', C.GREY_A, 16], ['q(T) = 0 ⇒ r(T) = 0 ⇒ r = 0', K.s, 16]], cx, 330, { lh: 34 }));
      fade(ctx, W(p, 3), () => rows(ctx, [['5.31: U = span((1, 1)) is T-invariant', K.U, 15, 'sans'], ['p(T|_{U}) = (p(T))|_{U} = 0', C.GREY_A, 16], ['minpoly(T|_{U}) = z - 3', K.U, 16], ['and z - 3 divides (z - 1)(z - 3)', K.s, 16]], cx, 330, { lh: 34 }));
      fade(ctx, W(p, 4), () => rows(ctx, [['5.32: T invertible ⇔ p(0) ≠ 0', K.s, 15, 'sans'], ['T^{2} - 4T + 3I = 0  ⇒  T(4I - T) = 3I', C.GREY_A, 16], ['T^{-1} = (-1/3)(-4I + T) = (4I - T)/3', K.s, 16], ['p(0) = 0 would make 0 an eigenvalue', C.GREY_B, 14, 'sans']], cx, 330, { lh: 34 }));
      // ---- right panel
      panel(ctx, 490, 52, 440, 420, { color: K.T, title: p.st > 1.5 && p.st < 2.5 ? 'Division by p, coefficient by coefficient' : 'T(x, y) = (2x + y, x + 2y)', titleColor: p.st > 1.5 && p.st < 2.5 ? K.p : K.T });
      const pl = 1 - W(p, 2);
      fade(ctx, pl, () => {
        B.draw(ctx);
        const O = [0, 0];
        line(ctx, B, O, [1, 1], K.U, { width: p.st > 2.5 && p.st < 3.5 ? 4 : 2, dash: p.st > 2.5 && p.st < 3.5 ? [] : [6, 5] });
        tx(ctx, 'span((1, 1))', B.X(4.0), B.Y(4.6), { size: 14, color: K.U, align: 'right' });
        fade(ctx, W(p, 0), () => {
          arr(ctx, B, O, [1, 0], K.v, { width: 3 });
          tx(ctx, 'v = (1, 0)', B.X(1) + 4, B.Y(0) + 18, { size: 15, color: K.v, align: 'left' });
          arr(ctx, B, O, [1, 1], K.hi, { width: 3.2 });
          bow(ctx, B.X(1) + 4, B.Y(0) - 6, B.X(1) + 4, B.Y(1) + 6, K.p, { bend: -18, width: 2 });
          tx(ctx, 'q(T) = T - I', B.X(1) + 30, B.Y(0.5), { size: 15, color: K.p, align: 'left' });
          tx(ctx, 'q(T)v = (1, 1)', B.X(1) - 10, B.Y(1) - 14, { size: 15, color: K.hi, align: 'right' });
          arr(ctx, B, O, [3, 3], K.w, { width: 2.2, dash: [6, 4] });
          tx(ctx, 'T(1, 1) = (3, 3)', B.X(3) + 10, B.Y(3) + 10, { size: 15, color: K.w, align: 'left' });
          tx(ctx, '(T - 3I)(1, 1) = 0: eigenvalue 3', 710, 444, { size: 14.5, color: K.e });
        });
        fade(ctx, W(p, 1), () => {
          // T^2 v, -4Tv, +3v along the line, on side-by-side tracks
          const d = [-0.13, 0.13];
          const tr = (a, b, k, col, lab) => {
            const o = [d[0] * k, d[1] * k];
            arr(ctx, B, [a * 0.5 + o[0], a * 0.5 + o[1]], [b * 0.5 + o[0], b * 0.5 + o[1]], col, { width: 2.6 });
            if (lab) tx(ctx, lab, B.X((a + b) * 0.25 + o[0]) - 10, B.Y((a + b) * 0.25 + o[1]) - 6, { size: 15, color: col, align: 'right' });
          };
          tr(0, 9, 1, K.w, 'T^{2}v = 9v');
          tr(9, -3, 3, K.p, '-4Tv = -12v');
          tr(-3, 0, 5, K.v, '+3v');
          dot(ctx, B.X(0), B.Y(0), K.hi, 9, { hollow: true });
          arr(ctx, B, [0, 0], [0.5, 0.5], K.v, { width: 3.4 });
          tx(ctx, 'v', B.X(0.5) + 10, B.Y(0.5) + 10, { size: 16, color: K.v, align: 'left' });
          tx(ctx, 'p(T)v = 0 brings the chain back to 0', 710, 444, { size: 14.5, font: 'sans', color: K.e });
        });
        fade(ctx, W(p, 3), () => {
          arr(ctx, B, O, [3, 3], K.w, { width: 2.6 }); arr(ctx, B, O, [1, 1], K.v, { width: 3.2 });
          tx(ctx, 'u', B.X(1) + 10, B.Y(1) + 10, { size: 16, color: K.v, align: 'left' });
          tx(ctx, 'Tu = 3u', B.X(3) + 10, B.Y(3) + 10, { size: 16, color: K.w, align: 'left' });
          tx(ctx, 'U', B.X(4.3) + 8, B.Y(4.3) + 18, { size: 17, color: K.U, align: 'left' });
          tx(ctx, 'T|_{U} = 3I on the invariant line U', 710, 444, { size: 14.5, font: 'sans', color: K.U });
        });
        fade(ctx, W(p, 4), () => {
          arr(ctx, B, O, [1, 0], K.v, { width: 3 }); arr(ctx, B, O, [2, 1], K.w, { width: 2.8 });
          tx(ctx, 'v = (1, 0)', B.X(1), B.Y(0) + 18, { size: 15, color: K.v });
          tx(ctx, 'Tv = (2, 1)', B.X(2) + 10, B.Y(1) - 6, { size: 15, color: K.w, align: 'left' });
          bow(ctx, B.X(1) + 4, B.Y(0) - 4, B.X(2) - 4, B.Y(1) + 6, K.T, { bend: 16, width: 2 });
          bow(ctx, B.X(2) - 10, B.Y(1) - 2, B.X(1) - 6, B.Y(0) - 10, K.s, { bend: 26, width: 2, dash: [6, 4] });
          tx(ctx, 'T', B.X(1.8) + 8, B.Y(0.2) + 4, { size: 15, color: K.T, align: 'left' });
          tx(ctx, 'T^{-1}', B.X(1.15) - 14, B.Y(0.95) - 10, { size: 15, color: K.s, align: 'right' });
          tx(ctx, '(4(2, 1) - (5, 4))/3 = (1, 0)', 710, 444, { size: 15, color: K.s });
        });
      });
      fade(ctx, W(p, 2), () => {
        const cx2 = 710, hd = ['z^{3}', 'z^{2}', 'z', '1'];
        hd.forEach((h, i) => tx(ctx, h, 646 + i * 56, 98, { size: 13.5, color: C.GREY_C }));
        const row = (y, lab, vals, col) => { tx(ctx, lab, 610, y + 17, { size: 15, color: col, align: 'right' }); slots(ctx, 620, y, vals, { cw: 52, ch: 34, gap: 4, color: col, size: 15 }); };
        row(112, 'q = z^{3}', ['1', '0', '0', '0'], K.p);
        row(156, 'p(z + 4)', ['1', '0', '-13', '12'], K.p);
        row(200, 'r', ['0', '0', '13', '-12'], K.bad);
        tx(ctx, 'z^{3} = (z^{2} - 4z + 3)(z + 4) + (13z - 12)', cx2, 264, { size: 15, color: C.GREY_A });
        tx(ctx, 'r ≠ 0, so z^{3}(T) = 13T - 12I ≠ 0', cx2, 294, { size: 15, color: K.bad });
        row(326, 'q = z^{3} - 13z + 12', ['1', '0', '-13', '12'], K.s);
        tx(ctx, '= (z^{2} - 4z + 3)(z + 4) + 0', cx2, 384, { size: 15, color: K.s });
        tx(ctx, 'r = 0: p divides q, and q(T) = 0', cx2, 414, { size: 15, color: K.s });
        tx(ctx, 'q has zeros 1, 3, -4: they include all of p', cx2, 446, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
    }, { st: 0 });
    const n = F.note(s, 'Since q(T) ≠ 0 (minimality of deg p), choose v with q(T)v ≠ 0; then (T − λ I)(q(T)v) = p(T)v = 0.');
    s.step('5.27(a) Zero ⇒ Eigenvalue: if p(λ) = 0, write p(z) = (z − λ)q(z) (deg q &lt; deg p).', t => {
      F.say(t, n, 'Since q(T) ≠ 0 (minimality of deg p), choose v with q(T)v ≠ 0; then (T − λ I)(q(T)v) = p(T)v = 0.');
    });
    s.step('5.27(a) Eigenvalue ⇒ Zero: if Tv = λ v (v ≠ 0), induction on k gives T<sup>k</sup> v = λ<sup>k</sup> v, so p(T)v = p(λ)v.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Because p(T) = 0, 0 = p(λ)v with v ≠ 0 forces p(λ) = 0; 5.27(b) then factors p over C.');
    });
    s.step('5.29 Division Algorithm 4.9 applied to q and minpoly p: write q = ps + r with deg r &lt; deg p.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'If q(T) = 0, then r(T) = q(T) − p(T)s(T) = 0; deg r < deg p forces r = 0, so p divides q.');
    });
    s.step('5.31 Restriction to T-invariant U: p(T) = 0 on V implies p(T|<sub>U</sub>) = (p(T))|<sub>U</sub> = 0 on U', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Applying 5.29 to T|_{U} immediately shows minpoly(T|_{U}) divides p = minpoly(T).');
    });
    s.step('5.32 Constant term c<sub>0</sub> = p(0): T invertible ⇔ 0 not eigenvalue (5.7) ⇔ p(0) ≠ 0', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Moreover p(T) = 0 rearranges to T · (−1/c_{0})(c_{1} I + ⋯ + T^{m−1}) = I → T^{−1} is a polynomial in T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 8: 5.33
  (function () {
    if (!document.getElementById('s-even-nullity-irreducible-quad-533')) return;
    const s = new Scene('#s-even-nullity-irreducible-quad-533');
    F.title(s, 'Section 5.33: T^{2} - 2T + 2I = 0 on R^{4}, filled by T-invariant planes span(w, Tw)');
    // V = R^4 = R^2 + R^2, T = A + A with A(x, y) = (x - y, x + y); b = -2, c = 2
    const P1 = plane({ x: 44, y: 92, w: 272, h: 272, xr: [-2.4, 2.4], yr: [-2.4, 2.4] });
    const P2 = plane({ x: 352, y: 92, w: 272, h: 272, xr: [-2.4, 2.4], yr: [-2.4, 2.4] });
    const Q = plane({ x: 676, y: 150, w: 236, h: 190, xr: [-1.2, 3.2], yr: [-0.5, 4.5], equal: false, ticks: { x: [1, 2, 3], y: [1] }, xlab: 'λ' });
    const Am = ([x, y]) => [x - y, x + y];
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 52, 610, 420, { color: K.T, title: 'V = R^{4}, coordinates (1, 2) left, (3, 4) right;  T acts by A on each' });
      fade(ctx, 1 - W(p, 4), () => tx(ctx, 'A(x, y) = (x - y, x + y)', 335, 448, { size: 15, color: K.T }));
      fade(ctx, W(p, 4), () => {
        tx(ctx, '⊕', 334, P1.Y(0), { size: 26, color: K.s });
        tx(ctx, 'U ⊕ W = R^{4}:  dim 2 + 2 = 4', 335, 448, { size: 16, color: K.s });
      });
      const U = G(p, 2), Wp = G(p, 3) * p.wf;
      fade(ctx, U, () => poly(ctx, [[P1.x, P1.y], [P1.x + P1.w, P1.y], [P1.x + P1.w, P1.y + P1.h], [P1.x, P1.y + P1.h]], K.U, 0.16, { stroke: true, width: 2.4 }));
      fade(ctx, Wp, () => poly(ctx, [[P2.x, P2.y], [P2.x + P2.w, P2.y], [P2.x + P2.w, P2.y + P2.h], [P2.x, P2.y + P2.h]], K.w, 0.14, { stroke: true, width: 2.4 }));
      P1.draw(ctx); P2.draw(ctx);
      tx(ctx, 'e_{1}, e_{2}', P1.X(0), P1.y + P1.h + 18, { size: 14, color: C.GREY_B });
      tx(ctx, 'e_{3}, e_{4}', P2.X(0), P2.y + P2.h + 18, { size: 14, color: C.GREY_B });
      const O = [0, 0];
      // step 0: T^2 x - 2Tx + 2x = 0
      fade(ctx, W(p, 0), () => {
        arr(ctx, P1, O, [0, 2], K.w, { width: 2.6 });
        arr(ctx, P1, [0, 2], [-2, 0], K.p, { width: 2.4, dash: [6, 4] });
        arr(ctx, P1, [-2, 0], O, K.p, { width: 2.4, dash: [6, 4] });
        arr(ctx, P1, O, [1, 1], K.w, { width: 2.4 }); arr(ctx, P1, O, [1, 0], K.v, { width: 3 });
        tx(ctx, 'x', P1.X(1), P1.Y(0) + 16, { size: 15, color: K.v });
        tx(ctx, 'Tx', P1.X(1) + 8, P1.Y(1) + 4, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'T^{2}x', P1.X(0) + 8, P1.Y(2) + 4, { size: 15, color: K.w, align: 'left' });
        tx(ctx, '-2Tx', P1.X(-1) - 8, P1.Y(1) - 8, { size: 15, color: K.p, align: 'right' });
        tx(ctx, '+2x', P1.X(-1), P1.Y(0) + 16, { size: 15, color: K.p });
        tx(ctx, 'same block A', P2.X(1.3), P2.Y(2.0), { size: 14, font: 'sans', color: C.GREY_B });
        arr(ctx, P2, O, [-2, 0], K.w, { width: 2.6 });
        arr(ctx, P2, [-2, 0], [0, -2], K.p, { width: 2.4, dash: [6, 4] });
        arr(ctx, P2, [0, -2], O, K.p, { width: 2.4, dash: [6, 4] });
        arr(ctx, P2, O, [-1, 1], K.w, { width: 2.4 }); arr(ctx, P2, O, [0, 1], K.v, { width: 3 });
        tx(ctx, 'y', P2.X(0) + 12, P2.Y(1) - 2, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'Ty', P2.X(-1) - 8, P2.Y(1) - 4, { size: 15, color: K.w, align: 'right' });
        tx(ctx, 'T^{2}y', P2.X(-2), P2.Y(0) - 12, { size: 15, color: K.w });
        tx(ctx, '-2Ty', P2.X(-1) - 10, P2.Y(-1) + 8, { size: 15, color: K.p, align: 'right' });
        tx(ctx, '+2y', P2.X(0) + 10, P2.Y(-1), { size: 15, color: K.p, align: 'left' });
      });
      // step 1: no vector stays on its line
      fade(ctx, W(p, 1), () => {
        for (const v of [[1.4, 0], [-0.5, 1.2]]) {
          line(ctx, P1, O, v, C.GREY_C, { width: 1.1, dash: [4, 5] });
          arr(ctx, P1, O, Am(v), K.bad, { width: 2.4, dash: [6, 4] });
          arr(ctx, P1, O, v, K.v, { width: 2.8 });
        }
        tx(ctx, 'v', P1.X(1.4), P1.Y(0) + 16, { size: 15, color: K.v });
        tx(ctx, 'Tv', P1.X(1.4) + 8, P1.Y(1.4) + 4, { size: 15, color: K.bad, align: 'left' });
        tx(ctx, 'A turns by 45° and stretches by √2', P1.X(0), P1.Y(-2.0), { size: 13.5, font: 'sans', color: K.bad });
      });
      // steps 2-4: U, w, W
      fade(ctx, G(p, 2), () => {
        tx(ctx, 'U', P1.x + 18, P1.y + 22, { size: 20, color: K.U });
        tx(ctx, 'dim U = 2, T-invariant', P1.X(0), P1.Y(-2.0), { size: 14, font: 'sans', color: K.U });
        arr(ctx, P2, O, [1, 0], K.v, { width: 3.2 });
        tx(ctx, 'w = e_{3} ∉ U', P2.X(1) + 4, P2.Y(0) + 18, { size: 15, color: K.v, align: 'left' });
      });
      fade(ctx, G(p, 3), () => {
        arr(ctx, P2, O, [1, 1], K.w, { width: 2.8 });
        tx(ctx, 'Tw', P2.X(1) + 8, P2.Y(1) + 2, { size: 15, color: K.w, align: 'left' });
        arr(ctx, P2, [2, 2], [0, 2], K.p, { width: 2, dash: [5, 4], u: p.wf });
        arr(ctx, P2, O, [2, 2], K.p, { width: 1.6, dash: [3, 4], u: p.wf });
        arr(ctx, P2, O, [0, 2], K.w, { width: 2.8, u: p.wf });
        fade(ctx, p.wf, () => {
          tx(ctx, 'T^{2}w = 2Tw - 2w', P2.X(0) - 8, P2.Y(2) + 4, { size: 14.5, color: K.w, align: 'right' });
          tx(ctx, 'W', P2.x + 18, P2.y + 22, { size: 20, color: K.w });
          tx(ctx, 'W = span(w, Tw), dim 2', P2.X(0), P2.Y(-2.0), { size: 14, font: 'sans', color: K.w });
        });
      });
      // ---- right panel
      panel(ctx, 650, 52, 280, 420, { color: C.GREY_D });
      const cx = 790;
      fade(ctx, W(p, 0), () => {
        head(ctx, 'Reduction', cx, 78, K.U);
        blob(ctx, cx, 200, 112, 78, C.GREY_B, { fillAlpha: 0.05 });
        blob(ctx, cx - 14, 214, 66, 44, K.U, { fillAlpha: 0.15 });
        tx(ctx, 'V', cx + 86, 146, { size: 17, color: C.GREY_A });
        tx(ctx, 'N', cx - 14, 214, { size: 17, color: K.U });
        bow(ctx, cx + 20, 188, cx + 30, 222, K.T, { bend: -26, width: 2 });
        tx(ctx, 'T', cx + 60, 204, { size: 15, color: K.T });
        rows(ctx, [['N = null(T^{2} + bT + cI)', K.U, 14.5], ['is T-invariant (5.18):', C.GREY_A, 14, 'sans'], ['replace V by N', C.GREY_A, 14, 'sans'], ['here b = -2, c = 2: N = R^{4}', K.T, 14.5]], cx, 316, { lh: 30 });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, 'No real eigenvalues', cx, 78, K.bad);
        tx(ctx, 'λ^{2} + bλ + c = λ^{2} - 2λ + 2', cx, 112, { size: 15, color: K.p });
        Q.draw(ctx);
        curve(ctx, Q, l => l * l - 2 * l + 2, -1.2, 3.2, K.p, { width: 2.6 });
        dot(ctx, Q.X(1), Q.Y(1), K.s, 6);
        tx(ctx, '(1, 1)', Q.X(1) + 10, Q.Y(1) + 14, { size: 14, color: K.s, align: 'left' });
        rows(ctx, [['= (λ - 1)^{2} + 1 ≥ 1 > 0', K.s, 15], ['c - b^{2}/4 = 1 > 0', K.s, 15], ['so (T - λI)v = 0 forces v = 0', K.bad, 14, 'sans']], cx, 382, { lh: 30 });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, 'A largest even invariant U', cx, 78, K.U);
        rows(ctx, [['U ⊆ V, T-invariant,', C.GREY_A, 15, 'sans'], ['dim U even and largest', C.GREY_A, 15, 'sans'], ['({0} qualifies: 0 is even)', C.GREY_B, 14, 'sans']], cx, 118, { lh: 28 });
        rows(ctx, [['suppose U ≠ V', K.bad, 16, 'sans'], ['pick w ∈ V with w ∉ U', K.v, 16], ['W = span(w, Tw)', K.w, 17]], cx, 236, { lh: 36 });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, 'W is a T-invariant plane', cx, 78, K.w);
        rows(ctx, [['T(Tw) = -bTw - cw ∈ W', K.w, 15], ['dim W = 2: Tw ≠ λw', K.w, 15], ['since T has no eigenvalues', C.GREY_B, 14, 'sans']], cx, 118, { lh: 30 });
        rows(ctx, [['U ∩ W ≠ W since w ∉ U', C.GREY_A, 14.5], ['dim(U ∩ W) = 1 would be an', C.GREY_A, 14, 'sans'], ['invariant line: an eigenvector', K.bad, 14, 'sans'], ['so U ∩ W = {0}', K.s, 16]], cx, 250, { lh: 30 });
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, 'Contradiction', cx, 78, K.bad);
        rows(ctx, [['U + W is T-invariant', C.GREY_A, 15, 'sans'], ['dim(U + W) = dim U + 2', K.s, 16], ['= 2 + 2 = 4: even, > dim U', K.s, 16]], cx, 120, { lh: 32 });
        slots(ctx, 700, 236, ['e_{1}', 'e_{2}', 'e_{3}', 'e_{4}'], { cw: 40, ch: 34, gap: 4, color: i => (i < 2 ? K.U : K.w), fill: i => (i < 2 ? K.U : K.w) });
        rows(ctx, [['U was largest, so U = V', K.bad, 15, 'sans'], ['dim V is even', K.s, 18, 'sans']], cx, 330, { lh: 36 });
      });
    }, { st: 0, wf: 0 });
    const n = F.note(s, 'Now T^{2} + bT + cI = 0 on V; we must prove dim V is even.');
    s.step('5.33 Reduction: null(T<sup>2</sup> + bT + cI) is T-invariant (5.18), so replace V by null(T<sup>2</sup> + bT + cI) and T by its restriction.', t => {
      F.say(t, n, 'Now T^{2} + bT + cI = 0 on V; we must prove dim V is even.');
    });
    s.step('5.33 No eigenvalues: if Tv = λ v (λ ∈ R), then 0 = (T<sup>2</sup> + bT + cI)v = (λ<sup>2</sup> + b λ + c)v.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Completing the square: (λ + b/2)^{2} + (c − b^{2}/4) ≥ c − b^{2}/4 > 0 → v = 0, so T has no eigenvalues.');
    });
    s.step('5.33 Let U ≤ V be a T-invariant subspace of largest possible even dimension (U = {0} qualifies, since 0 is even).', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Suppose for contradiction U ≠ V, and choose w ∈ V ∖ U; set W = span(w, Tw).');
    });
    s.step('5.33 Check W: T(Tw) = T<sup>2</sup> w = −b Tw − c w ∈ W (so W is T-invariant), and dim W = 2 (since T has no eigenvalues, Tw is not a multiple of w).', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      t.to(L, { wf: 1 }, { dur: 1.1, delay: 0.5 });
      F.say(t, n, 'What is U ∩ W? Since w ∉ U, dim(U ∩ W) < 2; dim(U ∩ W) = 1 would give an eigenvalue, which is impossible.');
    });
    s.step('5.33 Thus U ∩ W = {0}, so U + W is T-invariant (Ex 5A.2) of even dimension dim U + 2 &gt; dim U.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Contradicts maximality of dim U → U = V, proving dim V is even.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 9: 5.34
  (function () {
    if (!document.getElementById('s-odd-dim-real-eigenvalue-534')) return;
    const s = new Scene('#s-odd-dim-real-eigenvalue-534');
    F.title(s, 'Section 5.34: on R^{3} the quadratic factor peels off an even null space and leaves an odd range');
    // T(x, y, z) = (x - y, x + y, 2z); minpoly (x - 2)(x^2 - 2x + 2)
    const Pj = proj3(272, 334, 88);
    const Gq = plane({ x: 560, y: 152, w: 330, h: 170, xr: [-0.6, 3.2], yr: [-2.4, 3.4], equal: false, ticks: { x: [1, 3] }, xlab: 'x' });
    const N1 = plane({ x: 560, y: 210, w: 340, h: 40, xr: [-0.6, 2.4], yr: [-0.5, 0.5], equal: false, grid: false });
    const L = F.layer(s, (ctx, p) => {
      fade(ctx, 0.5 + 0.5 * G(p, 1), () => {
        panel(ctx, 30, 52, 500, 420, { color: K.T, title: 'n = 3:  T(x, y, z) = (x - y, x + y, 2z)' });
        // null(T^2 - 2T + 2I) = the plane z = 0
        fade(ctx, G(p, 3), () => {
          const c = 1.3;
          poly(ctx, [[c, c, 0], [c, -c, 0], [-c, -c, 0], [-c, c, 0]].map(q => Pj(...q)), K.U, 0.16, { stroke: true, width: 1.4 });
          tx(ctx, 'null(T^{2} - 2T + 2I), dim 2', ...Pj(1.3, -1.3, 0).map((v, i) => v + (i ? 20 : 0)), { size: 14.5, color: K.U, align: 'left' });
        });
        Pj.axes(ctx, 1.8, 1.8, 2.3);
        fade(ctx, G(p, 2), () => {
          seg(ctx, ...Pj(0, 0, -0.6), ...Pj(0, 0, 2.3), K.w, { width: 4 });
          tx(ctx, 'range(T^{2} - 2T + 2I)', ...Pj(0, 0, 2.25).map((v, i) => v + (i ? 0 : 12)), { size: 14.5, color: K.w, align: 'left' });
        });
        // the quadratic sends (x, y, z) to (0, 0, 2z); q(T) = T - 2I
        fade(ctx, 1 - G(p, 2), () => {
          v3(ctx, Pj, [0, 0, 0], [1, 0, 0], K.v, { width: 2.6 }); v3(ctx, Pj, [0, 0, 0], [1, 1, 0], K.w, { width: 2.4 });
          fade(ctx, W(p, 1), () => {
            tx(ctx, 'x - 2  ↔  e_{3} scaled by 2', 280, 412, { size: 15, color: K.e });
            tx(ctx, 'x^{2} - 2x + 2  ↔  turn and stretch in the floor plane', 280, 442, { size: 14.5, color: K.U });
          });
          tx(ctx, 'e_{1}', ...Pj(1, 0, 0).map((v, i) => v + (i ? 14 : -8)), { size: 14.5, color: K.v, align: 'right' });
          tx(ctx, 'Te_{1}', ...Pj(1, 1, 0).map((v, i) => v + (i ? 14 : 6)), { size: 14.5, color: K.w, align: 'left' });
          v3(ctx, Pj, [0, 0, 0], [0, 0, 2], K.w, { width: 2.4 }); v3(ctx, Pj, [0, 0, 0], [0, 0, 1], K.v, { width: 2.8 });
          tx(ctx, 'Te_{3} = 2e_{3}', ...Pj(0, 0, 2).map((v, i) => v + (i ? 0 : 12)), { size: 14.5, color: K.w, align: 'left' });
        });
        fade(ctx, W(p, 2), () => {
          v3(ctx, Pj, [0, 0, 0], [1, 0, 0], K.v, { width: 2.8 });
          v3(ctx, Pj, [0, 0, 0], [-1, 1, 0], K.bad, { width: 2.6, dash: [6, 4] });
          tx(ctx, 'e_{1}', ...Pj(1, 0, 0).map((v, i) => v + (i ? 14 : -8)), { size: 15, color: K.v, align: 'right' });
          tx(ctx, 'q(T)e_{1} = (-1, 1, 0)', ...Pj(-1, 1, 0).map((v, i) => v + (i ? -12 : 4)), { size: 14.5, color: K.bad, align: 'left' });
          v3(ctx, Pj, [0, 0, 0], [0, 0, 1], K.w, { width: 3 });
          bow(ctx, ...Pj(0, 0, 1).map((v, i) => v + (i ? 0 : -8)), ...Pj(0, 0, 0).map((v, i) => v + (i ? -4 : -8)), K.p, { bend: 24, width: 2 });
          tx(ctx, 'q(T)e_{3} = 0', ...Pj(0, 0, 0.5).map((v, i) => v + (i ? 0 : -42)), { size: 14.5, color: K.p, align: 'right' });
          dot(ctx, ...Pj(0, 0, 0), K.s, 6);
        });
        fade(ctx, W(p, 3), () => {
          v3(ctx, Pj, [0, 0, 0], [0.9, 0.9, 0], K.v, { width: 2.4 });
          v3(ctx, Pj, [0, 0, 0], [0, 0, 1.2], K.v, { width: 2.4 });
        });
        fade(ctx, W(p, 4), () => {
          v3(ctx, Pj, [0, 0, 0], [0, 0, 2], K.w, { width: 2.8 });
          v3(ctx, Pj, [0, 0, 0], [0, 0, 1], K.hi, { width: 3.6 });
          tx(ctx, 'u = e_{3}', ...Pj(0, 0, 1).map((v, i) => v + (i ? 0 : -12)), { size: 15, color: K.hi, align: 'right' });
          tx(ctx, 'Tu = 2u', ...Pj(0, 0, 2).map((v, i) => v + (i ? 4 : -12)), { size: 15, color: K.w, align: 'right' });
          tx(ctx, 'eigenvalue 2', 280, 440, { size: 17, color: K.e });
        });
      });
      // ---- right panel
      panel(ctx, 540, 52, 390, 420, { color: C.GREY_D });
      const cx = 735;
      fade(ctx, W(p, 0), () => {
        head(ctx, 'Base case n = 1', cx, 80, K.e);
        tx(ctx, 'V = span(v)', cx, 116, { size: 16, color: K.U });
        seg(ctx, N1.x, N1.Y(0), N1.x + N1.w, N1.Y(0), K.U, { width: 3 });
        dot(ctx, N1.X(0), N1.Y(0), C.GREY_B, 4);
        tx(ctx, '0', N1.X(0), N1.Y(0) + 18, { size: 14, color: C.GREY_B });
        vec(ctx, N1.X(0), N1.Y(0) - 14, N1.X(1.5), N1.Y(0) - 14, K.w, { width: 2.6 });
        vec(ctx, N1.X(0), N1.Y(0), N1.X(1), N1.Y(0), K.v, { width: 3.2 });
        tx(ctx, 'v', N1.X(1), N1.Y(0) + 18, { size: 15, color: K.v });
        tx(ctx, 'Tv = 1.5v', N1.X(1.5) + 6, N1.Y(0) - 26, { size: 15, color: K.w, align: 'left' });
        rows(ctx, [['Tv ∈ V = span(v), so Tv = λv', C.GREY_A, 15], ['every v ≠ 0 is an eigenvector', K.e, 14.5, 'sans']], cx, 300, { lh: 30 });
        rows(ctx, [['induction in steps of 2:', C.GREY_B, 14, 'sans'], ['assume 5.34 for odd dimensions < n', C.GREY_B, 14, 'sans']], cx, 390, { lh: 26 });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, 'Factor p = minpoly(T) over R', cx, 80, K.p);
        tx(ctx, 'p(x) = (x - 2)(x^{2} - 2x + 2)', cx, 116, { size: 16, color: K.p });
        Gq.draw(ctx);
        curve(ctx, Gq, x => (x - 2) * (x * x - 2 * x + 2), -0.6, 3.2, K.p, { width: 2.6 });
        curve(ctx, Gq, x => x * x - 2 * x + 2, -0.6, 3.2, K.U, { width: 2, dash: [6, 4] });
        dot(ctx, Gq.X(2), Gq.Y(0), K.e, 7);
        tx(ctx, '2', Gq.X(2) + 4, Gq.Y(0) + 16, { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'x^{2} - 2x + 2', Gq.X(0.05), Gq.Y(2.6), { size: 14, color: K.U, align: 'left' });
        rows(ctx, [['linear factor x - 2: eigenvalue 2 (5.27a)', K.e, 14.5], ['quadratic: b = -2, c = 2, b^{2} = 4 < 8 = 4c', K.U, 14.5], ['follow the quadratic route, q(x) = x - 2', C.GREY_B, 13.5, 'sans']], cx, 360, { lh: 30 });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, 'The range is smaller than V', cx, 80, K.w);
        rows(ctx, [['(T^{2} - 2T + 2I)(x, y, z) = (0, 0, 2z)', K.w, 15], ['q(T) = T - 2I vanishes on (0, 0, z)', K.p, 15], ['but q(T)e_{1} = (-1, 1, 0) ≠ 0', K.bad, 15]], cx, 122, { lh: 34 });
        rows(ctx, [['range = V would give q(T) = 0 on V', C.GREY_A, 14, 'sans'], ['with deg q < deg p: impossible', C.GREY_A, 14, 'sans'], ['so range(T^{2} + bT + cI) ≠ V', K.w, 15]], cx, 260, { lh: 30 });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, 'Parity by rank-nullity (3.21)', cx, 80, K.s);
        slots(ctx, 650, 120, ['', '', ''], { cw: 52, ch: 40, gap: 8, color: i => (i < 2 ? K.U : K.w), fill: i => (i < 2 ? K.U : K.w) });
        tx(ctx, 'null: 2', 704, 180, { size: 15, color: K.U });
        tx(ctx, 'range: 1', 790, 180, { size: 15, color: K.w });
        rows(ctx, [['3 = dim null + dim range', K.s, 17], ['odd = even (5.33) + ?', C.GREY_A, 16], ['so dim range is odd', K.w, 16, 'sans']], cx, 236, { lh: 36 });
        tx(ctx, 'odd minus even is odd', cx, 372, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, 'Finish by induction', cx, 80, K.e);
        rows(ctx, [['range(T^{2} - 2T + 2I) = span(e_{3})', K.w, 15], ['T-invariant (5.18), odd dim 1 < 3', C.GREY_A, 15], ['induction: T|_{range} has an eigenvector u', C.GREY_A, 14.5, 'sans'], ['u = e_{3}:  Tu = 2u', K.e, 17], ['so T has the real eigenvalue 2', K.e, 15, 'sans']], cx, 124, { lh: 38 });
      });
    }, { st: 0 });
    const n = F.note(s, 'Inductive step: let n ≥ 3 be odd and assume 5.34 holds for all positive odd dimensions less than n.');
    s.step('5.34 Base case n = dim V = 1: pick v ≠ 0 so V = span(v); then Tv = λ v automatically', t => {
      F.say(t, n, 'Inductive step: let n ≥ 3 be odd and assume 5.34 holds for all positive odd dimensions less than n.');
    });
    s.step('5.34 Let p = minpoly(T) in P(R): if p has a real linear factor x − λ, 5.27(a) gives the eigenvalue λ.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Otherwise Theorem 4.16 factors p(x) = q(x)(x^{2} + bx + c) with b, c ∈ R and b^{2} < 4c.');
    });
    s.step('5.34 Check strict dimension drop: 0 = p(T) = q(T)(T<sup>2</sup> + bT + cI) means q(T) vanishes on range(T<sup>2</sup> + bT + cI).', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'If range(T^{2} + bT + cI) equaled V, we would have q(T) = 0 on V with deg q < deg p, which is impossible.');
    });
    s.step('5.34 Parity count via 3.21 + 5.33: dim V = dim null(T<sup>2</sup> + bT + cI) + dim range(T<sup>2</sup> + bT + cI).', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Since dim V is odd and dim null(T^{2} + bT + cI) is even (5.33), dim range(T^{2} + bT + cI) is odd.');
    });
    s.step('5.34 Finish: range(T<sup>2</sup> + bT + cI) is T-invariant (5.18) of smaller positive odd dimension', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'By induction, T|_{range(T2+bT+cI)} has an eigenvector u ≠ 0 → Tu = λ u, so T has an eigenvalue.');
    });
    s.done();
  })();
})();
