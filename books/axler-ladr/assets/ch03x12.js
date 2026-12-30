/* Axler, Linear Algebra Done Right 4e, ch03x12 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // The line a x + b y = c in plane P (a level line of the functional (x, y) -> a x + b y).
  function level(ctx, P, a, b, c, color, o = {}) {
    let p1, p2;
    if (Math.abs(b) >= Math.abs(a)) { p1 = [-60, (c + 60 * a) / b]; p2 = [60, (c - 60 * a) / b]; }
    else { p1 = [(c + 60 * b) / a, -60]; p2 = [(c - 60 * b) / a, 60]; }
    clipP(ctx, P, () => seg(ctx, P.X(p1[0]), P.Y(p1[1]), P.X(p2[0]), P.Y(p2[1]), color, o));
  }
  // The graph of f on [a, b] in plane P, clipped to the plane's box.
  function curve(ctx, P, f, a, b, color, o = {}) {
    clipP(ctx, P, () => {
      ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.lineJoin = 'round';
      ctx.setLineDash(o.dash || []);
      ctx.beginPath();
      const n = 160;
      for (let i = 0; i <= n; i++) {
        const x = a + (b - a) * i / n, y = f(x);
        if (i === 0) ctx.moveTo(P.X(x), P.Y(y)); else ctx.lineTo(P.X(x), P.Y(y));
      }
      ctx.stroke();
    });
  }
  // Lines of text centred at x, from y down in steps of dy: rows of [text, color, size, font].
  function lines(ctx, x, y, dy, rows) {
    rows.forEach((r, i) => { if (r) tx(ctx, r[0], x, y + i * dy, { size: r[2] ?? 14.5, color: r[1] ?? C.GREY_A, font: r[3] ?? 'sans' }); });
  }

  // ---------------------------------------------------------------- Scene 1: 3F.1 to 3F.4
  (function () {
    if (!document.getElementById('s-3f1-3f4-functionals-separation')) return;
    const s = new Scene('#s-3f1-3f4-functionals-separation');
    F.title(s, 'Exercises 3F.1-3F.4: a functional is 0 or onto F, point evaluations, and separating functionals');
    const PG = plane({ x: 46, y: 300, w: 134, h: 118, xr: [-0.08, 1.1], yr: [-0.12, 1.12], equal: false, grid: false });
    const PC = plane({ x: 346, y: 82, w: 318, h: 380, xr: [-1.5, 3.0], yr: [-1.5, 2.5] });
    const g = x => (x < 0.28 ? 0.78 : x < 0.66 ? 0.22 : 0.86 - 0.5 * (x - 0.66));
    const L = F.layer(s, (ctx, p) => {
      // ---- panel A: 3F.1
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 300, 206, { title: '3F.1: range φ is {0} or all of F', color: K.phi });
        blob(ctx, 76, 158, 44, 62, K.v);
        tx(ctx, 'V', 76, 112, { size: 17, color: K.v, bold: true });
        const pts = [[64, 138], [90, 160], [70, 190]];
        pts.forEach(q => dot(ctx, q[0], q[1], K.v, 4.5));
        // phi = 0: everything lands on 0
        const y1 = 118, y2 = 184, x0 = 228, sc = 30;
        seg(ctx, 150, y1, 306, y1, C.GREY_C, { width: 1.6 });
        tx(ctx, 'F', 312, y1 - 12, { size: 14, color: C.GREY_B, align: 'right' });
        tx(ctx, 'φ = 0:  range φ = {0}', 228, y1 - 20, { size: 13.5, color: K.bad });
        pts.forEach(q => bow(ctx, q[0] + 6, q[1], x0 - 4, y1 - 3, K.bad, { bend: -10, width: 1.4, head: 7 }));
        dot(ctx, x0, y1, K.bad, 5.5);
        tx(ctx, '0', x0, y1 + 14, { size: 13, color: K.bad, font: 'sans' });
        // phi != 0: the image is all of F
        seg(ctx, 150, y2, 306, y2, K.w, { width: 4.5 });
        tx(ctx, 'F', 312, y2 - 14, { size: 14, color: C.GREY_B, align: 'right' });
        tx(ctx, 'φ ≠ 0:  range φ = F', 228, y2 + 30, { size: 13.5, color: K.w });
        [-2, 0.8, 2.2].forEach((v, i) => bow(ctx, pts[i][0] + 6, pts[i][1], x0 + sc * v, y2 - 3, K.phi, { bend: 10, width: 1.4, head: 7 }));
        dot(ctx, x0, y2, C.GREY_A, 3.5);
        tx(ctx, '0', x0, y2 + 14, { size: 13, color: C.GREY_B, font: 'sans' });
        tx(ctx, 'dim range φ ∈ {0, 1} = dims of subspaces of F', 174, 241, { size: 13, font: 'sans', color: K.s });
      });
      // ---- panel B: 3F.2
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 24, 266, 300, 206, { title: '3F.2: point evaluations on R^{[0,1]}', color: K.phi });
        PG.draw(ctx);
        curve(ctx, PG, g, 0, 1, C.GREY_C, { width: 1.6, dash: [4, 4] });
        tx(ctx, 'g', PG.X(0.12), PG.Y(0.78) - 11, { size: 13.5, color: C.GREY_C });
        curve(ctx, PG, x => x, 0, 1, K.v, { width: 2.6 });
        tx(ctx, 'f(x) = x', PG.X(1) - 10, PG.Y(1) - 6, { size: 13.5, color: K.v, align: 'right' });
        [[0, '0'], [0.5, '1/2'], [1, '1']].forEach(([a, lab]) => {
          seg(ctx, PG.X(a), PG.Y(0), PG.X(a), PG.Y(a), K.phi, { width: 1.4, dash: [3, 3] });
          dot(ctx, PG.X(a), PG.Y(a), K.phi, 5);
          tx(ctx, lab, PG.X(a), PG.Y(0) + 14, { size: 13, font: 'sans', color: C.GREY_B });
        });
        const cx = 254;
        tx(ctx, 'φ_{a}(f) = f(a)', cx, 304, { size: 14.5, color: K.phi });
        lines(ctx, cx, 332, 23, [['φ_{1}(f) = 0', K.phi, 14], ['φ_{2}(f) = 1/2', K.phi, 14], ['φ_{3}(f) = 1', K.phi, 14]]);
        fade(ctx, p.eB, () => {
          tx(ctx, 'three different values,', cx, 402, { size: 13, font: 'sans', color: K.s });
          tx(ctx, 'so φ_{1}, φ_{2}, φ_{3} differ', cx, 421, { size: 13, font: 'sans', color: K.s });
        });
        tx(ctx, 'g: any function, continuous or not', 172, 454, { size: 13, font: 'sans', color: C.GREY_C });
      });
      // ---- panel C: 3F.3 and 3F.4 in R^2
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 336, 50, 600, 422, { title: '3F.3-3F.4 in V = R^{2}: a functional drawn as its level lines', color: K.phi });
        PC.draw(ctx);
        const o = [PC.X(0), PC.Y(0)];
        const a3 = 1 - p.s4, a4 = p.s4;
        // 3F.3: v = (2, 1), v_2 = (0, 1), phi_1(x, y) = x / 2
        fade(ctx, a3, () => {
          [0.5, 1.5].forEach(c => level(ctx, PC, 1, 0, 2 * c, K.phi, { width: 1, dash: [3, 5] }));
          level(ctx, PC, 1, 0, 0, K.phi, { width: 2, dash: [7, 5] });
          level(ctx, PC, 1, 0, 2, K.phi, { width: 2.4 });
          tx(ctx, 'φ_{1} = 0', PC.X(0) + 8, PC.Y(2.3), { size: 14, color: K.phi, align: 'left' });
          tx(ctx, 'φ_{1} = 1', PC.X(2) + 8, PC.Y(2.3), { size: 14, color: K.phi, align: 'left' });
          vec(ctx, ...o, PC.X(0), PC.Y(1), K.v, { width: 3 });
          tx(ctx, 'v_{2}', PC.X(0) - 8, PC.Y(1), { size: 15, color: K.v, align: 'right' });
          vec(ctx, ...o, PC.X(2), PC.Y(1), K.v, { width: 3.2 });
          dot(ctx, PC.X(2), PC.Y(1), K.hi, 5);
          tx(ctx, 'v_{1} = v', PC.X(2) + 10, PC.Y(1) + 16, { size: 15, color: K.v, align: 'left' });
        });
        // 3F.4: U = span(1, 1), phi(x, y) = x - y
        fade(ctx, a4, () => {
          [-1, 1, 2].forEach(c => level(ctx, PC, 1, -1, c, K.phi, { width: c === 1 ? 2.2 : 1, dash: c === 1 ? [] : [3, 5] }));
          level(ctx, PC, 1, -1, 0, K.U, { width: 5 });
          tx(ctx, 'U = null φ', PC.X(-1.0) + 8, PC.Y(-1.0) + 4, { size: 14, color: K.U, align: 'left' });
          tx(ctx, 'φ = 1', PC.X(2.85), PC.Y(1.85) + 18, { size: 14, color: K.phi, align: 'right' });
          tx(ctx, 'φ = 2', PC.X(2.85), PC.Y(0.85) + 18, { size: 14, color: K.phi, align: 'right' });
          vec(ctx, ...o, PC.X(1), PC.Y(1), K.U, { width: 3.2 });
          tx(ctx, 'u_{1}', PC.X(1) - 10, PC.Y(1) - 6, { size: 15, color: K.U, align: 'right' });
          fade(ctx, p.s5, () => {
            vec(ctx, ...o, PC.X(1), PC.Y(0), K.v, { width: 3.2 });
            dot(ctx, PC.X(1), PC.Y(0), K.hi, 5);
            tx(ctx, 'v_{2}', PC.X(1) + 4, PC.Y(0) + 18, { size: 15, color: K.v, align: 'left' });
          });
        });
        const cx = 800;
        fade(ctx, a3, () => lines(ctx, cx, 112, 28, [
          ['v = (2, 1) ≠ 0', K.v, 15],
          ['extend: v_{1} = v,  v_{2} = (0, 1)', K.v],
          ['dual basis (3.112):', C.GREY_B, 13.5, 'sans'],
          ['φ_{1}(x, y) = x/2', K.phi],
          ['φ_{2}(x, y) = y - x/2', K.phi],
          null,
          ['φ_{1}(v) = 2/2 = 1', K.hi, 15.5],
          ['φ_{1}(v_{2}) = 0: v_{2} lies on φ_{1} = 0', C.GREY_B, 13.5],
          ['v lies on the level line φ_{1} = 1', C.GREY_B, 13.5, 'sans']
        ]));
        fade(ctx, a4 * (1 - p.s5), () => lines(ctx, cx, 112, 28, [
          ['U = span(u_{1}),  u_{1} = (1, 1)', K.U, 15],
          ['dim U = 1 < 2 = dim V', K.s],
          ['dim U^{0} = 2 - 1 = 1  (3.125)', K.s],
          null,
          ['φ(x, y) = x - y', K.phi, 15.5],
          ['φ(u_{1}) = 1 - 1 = 0, so φ ∈ U^{0}', K.phi],
          ['φ(1, 0) = 1, so φ ≠ 0', K.hi, 15],
          null,
          ['the level line φ = 0 is U itself', C.GREY_B, 13.5, 'sans']
        ]));
        fade(ctx, p.s5, () => lines(ctx, cx, 112, 28, [
          ['basis u_{1} of U  (m = 1, n = 2)', K.U, 15],
          ['extend: u_{1} = (1, 1),  v_{2} = (1, 0)', K.v],
          ['dual basis:', C.GREY_B, 13.5, 'sans'],
          ['φ_{1}(x, y) = y', K.phi],
          ['φ_{2}(x, y) = x - y', K.phi],
          null,
          ['φ_{2}(u_{1}) = 0, so φ_{2} = 0 on U', K.U],
          ['φ_{2}(v_{2}) = 1, so φ_{2} ≠ 0', K.hi, 15.5],
          ['v_{2} lies on the level line φ_{2} = 1', C.GREY_B, 13.5, 'sans']
        ]));
      });
    }, { eA: 1, eB: 0, eC: 0, s4: 0, s5: 0 });
    const n = F.note(s, 'Subspaces of 1D F have dim 0 ({0}, so φ = 0) or dim 1 (all of F by 2.39, so φ is surjective).');
    s.step("3F.1: For any φ ∈ V′ = L(V, F), range φ is a subspace of F (dim F = 1)", t => {
      F.say(t, n, 'Subspaces of 1D F have dim 0 ({0}, so φ = 0) or dim 1 (all of F by 2.39, so φ is surjective).');
    });
    s.step('3F.2: On V = R<sup>[0,1]</sup> (all real functions on [0,1], not necessarily continuous or integrable), we want three distinct linear functionals.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1.0 });
      F.say(t, n, 'Point evaluations φ_{a}(f) = f(a) at a = 0, 1/2, 1 are linear, and f(x) = x shows that they are distinct.');
    });
    s.step('3F.3 Given v ≠ 0 in fin-dim V: list v of length 1 is independent → extend to a basis v<sub>1</sub> = v, v<sub>2</sub>, …, v<sub>n</sub> of V (2.32).', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 1.0 });
      F.say(t, n, "First dual-basis functional φ_{1} ∈ V′ (3.112) satisfies φ_{1}(v) = φ_{1}(v_{1}) = 1, as required.");
    });
    s.step('3F.4 Given proper subspace U ≠ V of fin-dim V: dim U &lt; dim V (2.39)', t => {
      t.to(L, { s4: 1 }, { dur: 1.2 });
      F.say(t, n, 'Method 1 (Theorem 3.125): dim U^{0} = dim V − dim U ≥ 1 > 0 → pick any nonzero φ ∈ U^{0}.');
    });
    s.step('3F.4 Method 2 (Constructive): extend basis u<sub>1</sub>, …, u<sub>m</sub> of U to u<sub>1</sub>, …, u<sub>m</sub>, v<sub>m+1</sub>, …, v<sub>n</sub> of V (m &lt; n because U ≠ V).', t => {
      t.to(L, { s5: 1 }, { dur: 1.0 });
      F.say(t, n, 'Dual-basis element φ_{m+1} vanishes on u_{1}, …, u_{m} (hence on U) while φ_{m+1}(v_{m+1}) = 1, so φ_{m+1} ≠ 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3F.5 and 3F.6
  (function () {
    if (!document.getElementById('s-3f5-3f6-coords-kernel-inclusion')) return;
    const s = new Scene('#s-3f5-3f6-coords-kernel-inclusion');
    F.title(s, 'Exercises 3F.5-3F.6: coordinates of Tv are linear functionals, and null φ ⊆ null β forces β = cφ');
    // 3F.5: range T = R^2 with the oblique basis w_1 = (1, 0), w_2 = (0.6, 1)
    const PW = plane({ x: 158, y: 80, w: 304, h: 236, xr: [-1.2, 3.4], yr: [-0.5, 2.5], grid: false });
    const W = (a, b) => [PW.X(a + 0.6 * b), PW.Y(b)];
    // 3F.6: phi(x, y) = x + y, beta = 2 phi on R^2
    const PV = plane({ x: 500, y: 80, w: 424, h: 250, xr: [-2.2, 3.4], yr: [-0.8, 2.4] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3F.5
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 452, 422, { title: '3F.5: range T = R^{2} with basis w_{1}, w_{2}  (m = 2)', color: K.w });
        blob(ctx, 82, 196, 46, 74, K.v);
        tx(ctx, 'V', 82, 140, { size: 17, color: K.v, bold: true });
        dot(ctx, 88, 212, K.v, 4.5); tx(ctx, 'v', 98, 212, { size: 15, color: K.v, align: 'left' });
        fade(ctx, p.add, () => {
          dot(ctx, 66, 176, K.v, 4.5); tx(ctx, 'u', 76, 176, { size: 15, color: K.v, align: 'left' });
          dot(ctx, 76, 246, K.hi, 4.5); tx(ctx, 'u + v', 86, 246, { size: 14, color: K.hi, align: 'left' });
        });
        bow(ctx, 130, 160, 176, 160, K.T, { bend: -16, label: 'T' });
        clipP(ctx, PW, () => {
          for (let b = -1; b <= 3; b++) seg(ctx, ...W(-8, b), ...W(8, b), '#262b38', { width: 1 });
          for (let a = -6; a <= 6; a++) seg(ctx, ...W(a, -2), ...W(a, 4), '#262b38', { width: 1 });
        });
        const o = W(0, 0);
        vec(ctx, ...o, ...W(1, 0), C.GREY_A, { width: 2, head: 8 });
        tx(ctx, 'w_{1}', W(1, 0)[0] - 6, o[1] + 17, { size: 14, color: C.GREY_A });
        vec(ctx, ...o, ...W(0, 1), C.GREY_A, { width: 2, head: 8 });
        tx(ctx, 'w_{2}', W(0, 1)[0] - 8, W(0, 1)[1] - 4, { size: 14, color: C.GREY_A, align: 'right' });
        // Tv = 2 w_1 + 1 w_2 with its coordinate path
        const dimv = 1 - 0.45 * p.add;
        fade(ctx, dimv, () => {
          seg(ctx, ...o, ...W(2, 0), K.phi, { width: 2, dash: [5, 4] });
          seg(ctx, ...W(2, 0), ...W(2, 1), K.phi, { width: 2, dash: [5, 4] });
          tx(ctx, '2', W(1.5, 0)[0], o[1] + 16, { size: 14, color: K.phi, font: 'sans' });
          tx(ctx, '1', W(2, 0.5)[0] + 10, W(2, 0.5)[1], { size: 14, color: K.phi, font: 'sans' });
        });
        vec(ctx, ...o, ...W(2, 1), K.w, { width: 3.2 });
        tx(ctx, 'Tv', W(2, 1)[0] + 8, W(2, 1)[1] - 6, { size: 15, color: K.w, align: 'left' });
        fade(ctx, p.add, () => {
          vec(ctx, ...o, ...W(-1, 1), K.w, { width: 3 });
          tx(ctx, 'Tu', W(-1, 1)[0] - 8, W(-1, 1)[1] - 2, { size: 15, color: K.w, align: 'right' });
          vec(ctx, ...W(2, 1), ...W(1, 2), K.w, { width: 1.8, dash: [5, 4], head: 8 });
          vec(ctx, ...W(-1, 1), ...W(1, 2), K.w, { width: 1.8, dash: [5, 4], head: 8 });
          vec(ctx, ...o, ...W(1, 2), K.hi, { width: 3.2 });
          tx(ctx, 'T(u + v)', W(1, 2)[0] + 8, W(1, 2)[1] - 4, { size: 15, color: K.hi, align: 'left' });
        });
        const cx = 250;
        fade(ctx, 1 - p.add, () => {
          lines(ctx, cx, 352, 28, [
            ['ψ_{1}, ψ_{2}: dual basis of w_{1}, w_{2} in (range T)′', C.GREY_A, 14],
            ['Tv = 2w_{1} + 1w_{2}', K.w, 15],
            ['φ_{1}(v) = ψ_{1}(Tv) = 2,   φ_{2}(v) = ψ_{2}(Tv) = 1', K.phi, 14.5],
            ['φ_{k} = ψ_{k} ∘ T: a composition of linear maps', K.s, 14, 'sans']
          ]);
        });
        fade(ctx, p.add, () => {
          tx(ctx, 'Tu + Tv = (-1 + 2)w_{1} + (1 + 1)w_{2} = T(u + v)', cx, 348, { size: 14.5, color: K.w, font: 'sans' });
          const sy = 370, cw = 34, ch = 30, gap = 4;
          tx(ctx, 'φ(u)', 72, sy + 46, { size: 14, color: K.phi });
          slots(ctx, 36, sy, ['-1', '1'], { cw, ch, gap, color: K.phi, size: 15 });
          tx(ctx, '+', 122, sy + 15, { size: 18, color: C.GREY_B });
          tx(ctx, 'φ(v)', 172, sy + 46, { size: 14, color: K.phi });
          slots(ctx, 136, sy, ['2', '1'], { cw, ch, gap, color: K.phi, size: 15 });
          tx(ctx, '=', 222, sy + 15, { size: 18, color: C.GREY_B });
          tx(ctx, 'φ(u + v)', 272, sy + 46, { size: 14, color: K.hi });
          slots(ctx, 236, sy, ['1', '2'], { cw, ch, gap, color: K.hi, size: 15 });
          tx(ctx, 'unique coordinates', 392, sy + 6, { size: 13, font: 'sans', color: C.GREY_B });
          tx(ctx, 'in w_{1}, w_{2} (2.28)', 392, sy + 26, { size: 13, font: 'sans', color: C.GREY_B });
          tx(ctx, 'so φ_{k}(u + v) = φ_{k}(u) + φ_{k}(v); scalars work alike', cx, 452, { size: 14, color: K.s, font: 'sans' });
        });
      });
      // ---- right: 3F.6
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 488, 50, 448, 422, { title: '3F.6 on V = R^{2}:  φ(x, y) = x + y,  β(x, y) = 2x + 2y', color: K.phi });
        PV.draw(ctx);
        for (let c = -2; c <= 5; c++) if (c !== 0) level(ctx, PV, 1, 1, c, K.phi, { width: 1, dash: [3, 5] });
        level(ctx, PV, 1, 1, 0, K.bad, { width: 4 });
        fade(ctx, p.case1 * (1 - p.v0), () => level(ctx, PV, 1, 1, 0, K.hi, { width: 1.8, dash: [8, 6] }));
        tx(ctx, 'null φ', PV.X(-0.6) - 14, PV.Y(0.6), { size: 14.5, color: K.bad, align: 'right' });
        fade(ctx, p.case1, () => tx(ctx, '= null β', PV.X(-0.6) - 14, PV.Y(0.6) + 18, { size: 14.5, color: K.hi, align: 'right' }));
        tx(ctx, 'φ = 1', PV.X(1) + 4, PV.Y(0) - 10, { size: 13.5, color: K.phi, align: 'left' });
        tx(ctx, 'φ = 3', PV.X(3) + 4, PV.Y(0) - 10, { size: 13.5, color: K.phi, align: 'left' });
        const o = [PV.X(0), PV.Y(0)];
        fade(ctx, p.v0, () => {
          vec(ctx, ...o, PV.X(2.5), PV.Y(0), K.s, { width: 2.2, dash: [6, 4] });
          tx(ctx, 'φ(v)v_{0}', PV.X(2.5) + 4, PV.Y(0) + 17, { size: 14, color: K.s, align: 'left' });
          vec(ctx, PV.X(2.5), PV.Y(0), PV.X(1), PV.Y(1.5), K.bad, { width: 1.8, dash: [5, 4], head: 8 });
          vec(ctx, ...o, PV.X(-1.5), PV.Y(1.5), K.bad, { width: 3.2 });
          tx(ctx, 'v - φ(v)v_{0}', PV.X(-1.5) + 14, PV.Y(1.5) - 12, { size: 14.5, color: K.bad, align: 'left' });
          vec(ctx, ...o, PV.X(1), PV.Y(1.5), K.v, { width: 3.2 });
          tx(ctx, 'v', PV.X(1) + 8, PV.Y(1.5) - 6, { size: 16, color: K.v, align: 'left' });
          vec(ctx, ...o, PV.X(1), PV.Y(0), K.hi, { width: 3.4 });
          tx(ctx, 'v_{0}', PV.X(1) - 4, PV.Y(0) + 18, { size: 15, color: K.hi });
        });
        const cx = 712;
        fade(ctx, 1 - p.case1, () => lines(ctx, cx, 360, 28, [
          ['null φ is the line x + y = 0', K.bad, 14.5, 'sans'],
          ['null β: 2x + 2y = 0, the same line', K.hi, 14.5, 'sans'],
          ['the level lines of φ are hyperplanes parallel to null φ', C.GREY_B, 13.5, 'sans']
        ]));
        fade(ctx, p.case1 * (1 - p.v0), () => lines(ctx, cx, 356, 27, [
          ['(⇐)  β = 2φ:  v ∈ null φ  ⇒  β(v) = 2 · 0 = 0', K.hi, 14.5],
          ['so null φ ⊆ null β', K.s, 14.5, 'sans'],
          ['(⇒) case 1: φ = 0 gives null φ = V ⊆ null β,', C.GREY_A, 14, 'sans'],
          ['so β = 0 = 0 · φ', C.GREY_A, 14, 'sans']
        ]));
        fade(ctx, p.v0 * (1 - p.fin), () => lines(ctx, cx, 356, 27, [
          ['v_{0} = (1, 0):  φ(v_{0}) = 1', K.hi, 14.5],
          ['v = (1, 1.5):  φ(v) = 2.5', K.v, 14.5],
          ['v - 2.5v_{0} = (-1.5, 1.5)', K.bad, 14.5],
          ['φ(v - φ(v)v_{0}) = 2.5 - 2.5 · 1 = 0: it lies in null φ', K.bad, 14]
        ]));
        fade(ctx, p.fin, () => lines(ctx, cx, 356, 27, [
          ['null φ ⊆ null β:  β(v - 2.5v_{0}) = 0', K.bad, 14.5],
          ['β(v) = 2.5 β(v_{0}) = 2.5 · 2 = 5', K.hi, 14.5],
          ['check: β(1, 1.5) = 2 + 3 = 5', C.GREY_B, 14],
          ['c = β(v_{0}) = 2, so β = 2φ', K.s, 15.5]
        ]));
      });
    }, { eA: 1, eB: 0, add: 0, case1: 0, v0: 0, fin: 0 });
    const n = F.note(s, 'By 3.114 on range T, Tv = sum ψ_{k}(Tv) w_{k}; uniqueness of coords forces φ_{k} = ψ_{k} ∘ T, which is linear.');
    s.step("3F.5 Clean dual-basis proof: let ψ<sub>1</sub>, …, ψ<sub>m</sub> ∈ (range T)′ be the dual basis of w<sub>1</sub>, …, w<sub>m</sub>", t => {
      F.say(t, n, 'By 3.114 on range T, Tv = sum ψ_{k}(Tv) w_{k}; uniqueness of coords forces φ_{k} = ψ_{k} ∘ T, which is linear.');
    });
    s.step('3F.5 Direct check without 3.114: expand T(u+v) = sum φ<sub>k</sub>(u+v) w<sub>k</sub> and Tu+Tv = sum (φ<sub>k</sub>(u) + φ<sub>k</sub>(v)) w<sub>k</sub>.', t => {
      t.to(L, { add: 1 }, { dur: 1.2 });
      F.say(t, n, 'Uniqueness in basis w_{1}, …, w_{m} (2.28) equates coefficients → φ_{k}(u+v) = φ_{k}(u) + φ_{k}(v); scalars work alike.');
    });
    s.step('3F.6 (⇐): If β = c·φ, then φ(v) = 0 ⇒ β(v) = c·0 = 0, so null φ ≤ null β', t => {
      t.to(L, { eA: 0, eB: 1, case1: 1 }, { dur: 1.1 });
      F.say(t, n, '(⇒) Case 1: if φ = 0, null φ = V ≤ null β ⇒ β = 0 = 0 · φ.');
    });
    s.step('3F.6 (⇒) Case 2 (φ ≠ 0, works even if dim V = ∞): by 3F.1 φ is surjective, so pick v<sub>0</sub> ∈ V with φ(v<sub>0</sub>) = 1.', t => {
      t.to(L, { v0: 1 }, { dur: 1.2 });
      F.say(t, n, 'For any v ∈ V, compute φ(v − φ(v) v_{0}) = φ(v) − φ(v)·1 = 0 → v − φ(v) v_{0} lies in null φ.');
    });
    s.step('3F.6 Since null φ ≤ null β, β(v − φ(v)v<sub>0</sub>) = 0 ⇒ β(v) = β(v<sub>0</sub>) φ(v)', t => {
      t.to(L, { fin: 1 }, { dur: 1.0 });
      F.say(t, n, 'Setting c = β(v_{0}) in F gives β = c · φ, which proves (⇒).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3F.7 and 3F.8
  (function () {
    if (!document.getElementById('s-3f7-3f8-product-dual-coord-iso')) return;
    const s = new Scene('#s-3f7-3f8-product-dual-coord-iso');
    F.title(s, 'Exercises 3F.7-3F.8: the dual of a product, and Γ, Λ as inverse coordinate maps');
    // 3F.7: V_1 = V_2 = R, psi(x, y) = 2x + 3y on V_1 x V_2 = R^2
    const PP = plane({ x: 40, y: 170, w: 214, h: 214, xr: [-0.4, 2.6], yr: [-0.4, 2.6] });
    // 3F.8: V = R^2, v_1 = (1, 0), v_2 = (1, 1); phi_1 = x - y, phi_2 = y
    const PV = plane({ x: 476, y: 84, w: 262, h: 236, xr: [-0.5, 3.5], yr: [-0.5, 2.5] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3F.7
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 424, 422, { title: '3F.7 with m = 2 and V_{1} = V_{2} = R', color: K.phi });
        tx(ctx, '(V_{1} × V_{2})′ = L(V_{1} × V_{2}, F)', 236, 98, { size: 15.5, color: K.phi });
        tx(ctx, '≅ L(V_{1}, F) × L(V_{2}, F) = V_{1}′ × V_{2}′', 236, 124, { size: 15.5, color: K.phi });
        tx(ctx, 'Exercise 3E.3 with W = F; no dimension assumption', 236, 148, { size: 13.5, font: 'sans', color: C.GREY_B });
        PP.draw(ctx);
        for (let c = 1; c <= 12; c++) level(ctx, PP, 2, 3, c, K.phi, { width: c === 5 ? 2.2 * p.pair + 1 : 1, dash: c === 5 && p.pair > 0.5 ? [] : [3, 5] });
        clipP(ctx, PP, () => {
          seg(ctx, PP.X(-0.4), PP.Y(0), PP.X(2.6), PP.Y(0), K.v, { width: 3 });
          seg(ctx, PP.X(0), PP.Y(-0.4), PP.X(0), PP.Y(2.6), K.U, { width: 3 });
        });
        tx(ctx, 'ι_{1}(V_{1})', PP.X(2.55), PP.Y(0) + 18, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'ι_{2}(V_{2})', PP.X(0) + 8, PP.Y(2.45), { size: 14, color: K.U, align: 'left' });
        fade(ctx, p.pair, () => {
          vec(ctx, PP.X(0), PP.Y(0), PP.X(1), PP.Y(0), K.v, { width: 3 });
          vec(ctx, PP.X(1), PP.Y(0), PP.X(1), PP.Y(1), K.U, { width: 2.4, dash: [5, 4] });
          vec(ctx, PP.X(0), PP.Y(0), PP.X(0), PP.Y(1), K.U, { width: 3 });
          dot(ctx, PP.X(1), PP.Y(1), K.hi, 5.5);
          tx(ctx, '(1, 1)', PP.X(1) + 8, PP.Y(1) - 10, { size: 14, color: K.hi, align: 'left' });
          tx(ctx, 'ψ = 5', PP.X(2.05), PP.Y(0.33) - 12, { size: 14, color: K.phi, align: 'left' });
        });
        const cx = 352;
        lines(ctx, cx, 184, 27, [
          ['ψ(x, y) = 2x + 3y', K.phi, 15.5],
          ['Φ(ψ) = (ψ ∘ ι_{1}, ψ ∘ ι_{2})', K.phi, 14.5],
          ['ψ ∘ ι_{1}: x ↦ 2x', K.v, 14.5],
          ['ψ ∘ ι_{2}: y ↦ 3y', K.U, 14.5]
        ]);
        fade(ctx, p.pair, () => {
          lines(ctx, cx, 312, 27, [
            ['Ψ(φ_{1}, φ_{2})(1, 1)', K.phi, 14.5],
            ['= φ_{1}(1) + φ_{2}(1)', K.phi, 14.5],
            ['= 2 + 3 = 5 = ψ(1, 1)', K.hi, 14.5]
          ]);
          tx(ctx, 'ψ(v_{1}, v_{2}) = ψ(ι_{1}v_{1}) + ψ(ι_{2}v_{2}), so Ψ ∘ Φ = I and Φ ∘ Ψ = I', 236, 422, { size: 14, color: K.s, font: 'sans' });
          tx(ctx, 'no basis is used, so this works in any dimension', 236, 448, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
      });
      // ---- right: 3F.8
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 460, 50, 476, 422, { title: '3F.8 on V = R^{2}:  v_{1} = (1, 0),  v_{2} = (1, 1)', color: K.v });
        PV.draw(ctx);
        const o = [PV.X(0), PV.Y(0)];
        vec(ctx, ...o, PV.X(1), PV.Y(0), K.v, { width: 2.8 });
        tx(ctx, 'v_{1}', PV.X(1) - 4, PV.Y(0) + 17, { size: 14.5, color: K.v });
        vec(ctx, ...o, PV.X(1), PV.Y(1), K.v, { width: 2.8 });
        tx(ctx, 'v_{2}', PV.X(1) - 10, PV.Y(1) - 4, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'V', PV.x + 14, PV.y + 14, { size: 17, color: K.v, bold: true });
        // F^2 on the right
        tx(ctx, 'F^{2}', 846, 96, { size: 16, color: K.s, bold: true });
        const sx = 800, cw = 44, ch = 34;
        const top = p.s5 > 0.5 ? ['1', '2'] : ['2', '1'];
        const topLab = p.s5 > 0.5 ? 'a' : 'Γ(v)';
        const botLab = p.s5 > 0.5 ? 'Γ(Λ(a))' : 'Γ(v)';
        fade(ctx, Math.max(p.s4, p.s5), () => {
          tx(ctx, topLab, 846, 128, { size: 14.5, color: K.s });
          slots(ctx, sx, 140, top, { cw, ch, color: K.s, size: 15.5 });
        });
        fade(ctx, 1 - Math.max(p.s4, p.s5), () => slots(ctx, sx, 140, ['a_{1}', 'a_{2}'], { cw, ch, color: K.s, size: 15.5 }));
        bow(ctx, 742, 150, 794, 150, K.T, { bend: -18, label: 'Γ' });
        bow(ctx, 794, 196, 742, 196, K.T, { bend: -18, label: 'Λ' });
        fade(ctx, p.s5, () => {
          tx(ctx, botLab, 846, 248, { size: 14.5, color: K.hi });
          slots(ctx, sx, 260, ['1', '2'], { cw, ch, color: K.hi, size: 15.5 });
          bow(ctx, 742, 270, 794, 270, K.T, { bend: -14, width: 1.8, label: 'Γ' });
        });
        // composition 1: v = (3, 1)
        fade(ctx, p.s4 * (1 - p.s5), () => {
          seg(ctx, ...o, PV.X(2), PV.Y(0), K.s, { width: 2.2, dash: [6, 4] });
          seg(ctx, PV.X(2), PV.Y(0), PV.X(3), PV.Y(1), K.s, { width: 2.2, dash: [6, 4] });
          tx(ctx, '2v_{1}', PV.X(1.75), PV.Y(0) + 17, { size: 14, color: K.s });
          tx(ctx, '1v_{2}', PV.X(2.6) + 10, PV.Y(0.45), { size: 14, color: K.s, align: 'left' });
          vec(ctx, ...o, PV.X(3), PV.Y(1), K.hi, { width: 3.2 });
          tx(ctx, 'v', PV.X(3) + 8, PV.Y(1) - 8, { size: 16, color: K.hi, align: 'left' });
        });
        // composition 2: a = (1, 2), Lambda(a) = (3, 2)
        fade(ctx, p.s5, () => {
          seg(ctx, ...o, PV.X(1), PV.Y(0), K.s, { width: 2.2, dash: [6, 4] });
          seg(ctx, PV.X(1), PV.Y(0), PV.X(3), PV.Y(2), K.s, { width: 2.2, dash: [6, 4] });
          tx(ctx, '2v_{2}', PV.X(2.2) + 10, PV.Y(1.0) + 6, { size: 14, color: K.s, align: 'left' });
          vec(ctx, ...o, PV.X(3), PV.Y(2), K.v, { width: 3.2 });
          tx(ctx, 'Λ(a)', PV.X(3) - 8, PV.Y(2) - 10, { size: 15, color: K.v, align: 'right' });
        });
        const cx = 698;
        fade(ctx, 1 - p.s4, () => lines(ctx, cx, 352, 27, [
          ['dual basis:  φ_{1}(x, y) = x - y,   φ_{2}(x, y) = y', K.phi, 14.5],
          ['Γ(v) = (φ_{1}(v), φ_{2}(v)),   Λ(a) = a_{1}v_{1} + a_{2}v_{2}', K.T, 14.5],
          ['both are linear; check Λ ∘ Γ and Γ ∘ Λ', C.GREY_B, 14, 'sans'],
          ['φ_{j}(v_{k}) = δ_{j,k}', K.phi, 14.5]
        ]));
        fade(ctx, p.s4 * (1 - p.s5), () => lines(ctx, cx, 352, 27, [
          ['v = (3, 1):  Γ(v) = (3 - 1, 1) = (2, 1)', K.s, 14.5],
          ['Λ(Γ(v)) = 2v_{1} + 1v_{2} = (2, 0) + (1, 1)', K.v, 14.5],
          ['= (3, 1) = v', K.hi, 15],
          ['this is 3.114:  v = φ_{1}(v)v_{1} + φ_{2}(v)v_{2}', C.GREY_B, 14]
        ]));
        fade(ctx, p.s5, () => lines(ctx, cx, 352, 27, [
          ['a = (1, 2):  Λ(a) = 1v_{1} + 2v_{2} = (3, 2)', K.v, 14.5],
          ['Γ(3, 2) = (3 - 2, 2) = (1, 2) = a', K.hi, 14.5],
          ['slot j:  φ_{j}(a_{1}v_{1} + a_{2}v_{2}) = a_{j}  (δ_{j,k})', K.phi, 14],
          ['Γ and Λ are inverses of each other', K.s, 14.5, 'sans']
        ]));
      });
    }, { eA: 1, eB: 0, pair: 0, s4: 0, s5: 0 });
    const n = F.note(s, "Setting W = F in 3E.3 gives L(V_{1} × ⋯ × V_{m}, F) ≅ L(V_{1}, F) × ⋯ × L(V_{m}, F) = V_{1}′ × ⋯ × V_{m}′.");
    s.step("3F.7 One-line reduction to Exercise 3E.3: by Definition 3.110, (V<sub>1</sub> × ⋯ × V<sub>m</sub>)′ = L(V<sub>1</sub> × ⋯ × V<sub>m</sub>, F).", t => {
      F.say(t, n, "Setting W = F in 3E.3 gives L(V_{1} × ⋯ × V_{m}, F) ≅ L(V_{1}, F) × ⋯ × L(V_{m}, F) = V_{1}′ × ⋯ × V_{m}′.");
    });
    s.step('3F.7 Explicit pairing formula: Φ(ψ) = (ψ ∘ iota<sub>1</sub>, …, ψ ∘ iota<sub>m</sub>)', t => {
      t.to(L, { pair: 1 }, { dur: 1.1 });
      F.say(t, n, 'Inverse Ψ(φ_{1}, …, φ_{m})(v_{1}, …, v_{m}) = φ_{1}(v_{1}) + ⋯ + φ_{m}(v_{m}) (valid in any dimension).');
    });
    s.step("3F.8 Setup: v<sub>1</sub>, …, v<sub>n</sub> basis of V, φ<sub>1</sub>, …, φ<sub>n</sub> dual basis of V′; both Γ and Λ are linear, so we check the two compositions.", t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1.0 });
      F.say(t, n, 'Test composition 1: for any v ∈ V, (Λ ∘ Γ)(v) = Λ(φ_{1}(v), …, φ_{n}(v)) = sum φ_{k}(v) v_{k}.');
    });
    s.step('3F.8 By Theorem 3.114, φ<sub>1</sub>(v)v<sub>1</sub> + ⋯ + φ<sub>n</sub>(v)v<sub>n</sub> equals v → Λ ∘ Γ = I<sub>V</sub>', t => {
      t.to(L, { s4: 1 }, { dur: 1.1 });
      F.say(t, n, 'Test composition 2: for any a = (a_{1}, …, a_{n}) in F^{n}, j-th slot of (Γ ∘ Λ)(a) is φ_{j}(sum a_{k} v_{k}).');
    });
    s.step('3F.8 By linearity of φ<sub>j</sub> and Definition 3.112 (φ<sub>j</sub>(v<sub>k</sub>) = δ<sub>j,k</sub>), φ<sub>j</sub>(sum a<sub>k</sub> v<sub>k</sub>) = sum a<sub>k</sub> φ<sub>j</sub>(v<sub>k</sub>) = a<sub>j</sub>.', t => {
      t.to(L, { s5: 1 }, { dur: 1.1 });
      F.say(t, n, 'Hence (Γ ∘ Λ)(a) = (a_{1}, …, a_{n}) = a → Γ and Λ are inverses of each other.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3F.9 and 3F.10
  (function () {
    if (!document.getElementById('s-3f9-3f10-taylor-dual-bases')) return;
    const s = new Scene('#s-3f9-3f10-taylor-dual-bases');
    F.title(s, 'Exercises 3F.9-3F.10: Taylor coefficients at 0 and at 5 are dual bases of P_{m}(R)  (m = 3 shown)');
    const BC = [C.BLUE, C.TEAL, C.PURPLE_A, C.GOLD];                 // colours of b_0, .., b_3
    const H0 = ['1', 'x', 'x^{2}', 'x^{3}'], H5 = ['1', 'x - 5', '(x - 5)^{2}', '(x - 5)^{3}'];
    // p = x^3 - 14x^2 + 63x - 88 = 2 - 2(x - 5) + (x - 5)^2 + (x - 5)^3
    const pf = x => x * x * x - 14 * x * x + 63 * x - 88;
    const L = F.layer(s, (ctx, p) => {
      const sh = p.sh, c0 = 5 * sh, after = sh > 0.5;
      // ---- left: the table phi_k(b_j)
      panel(ctx, 24, 50, 424, 422, { title: after ? '3F.10:  φ_{k}(b_{j}) = b_{j}^{(k)}(5)/k!' : '3F.9:  φ_{k}(x^{j}) = (x^{j})^{(k)}(0)/k!', color: K.p });
      const mx = 140, my = 116, cw = 66, ch = 38;
      H0.forEach((h, j) => fade(ctx, 1 - sh, () => tx(ctx, h, mx + j * cw + cw / 2, my - 16, { size: 14.5, color: BC[j] })));
      H5.forEach((h, j) => fade(ctx, sh, () => tx(ctx, h, mx + j * cw + cw / 2, my - 16, { size: 13.5, color: BC[j] })));
      for (let k = 0; k < 4; k++) tx(ctx, 'φ_{' + k + '}', mx - 14, my + k * ch + ch / 2, { size: 15, color: K.phi, align: 'right' });
      const show = !after || p.ev > 0.5;
      const cells = [0, 1, 2, 3].map(k => [0, 1, 2, 3].map(j => (show ? (j === k ? '1' : '0') : '?')));
      matrix(ctx, mx, my, cells, {
        cw, ch, size: 16,
        color: (k, j) => (!show ? C.GREY_D : j === k ? K.s : C.GREY_B),
        bg: (k, j) => {
          if (!after && p.d2 < 0.5) return j < k ? K.hi : null;
          if (!after) return j === k ? K.s : j > k ? K.hi : null;
          if (p.ev > 0.5) return j === k ? K.s : null;
          return null;
        }
      });
      const cx = 236;
      fade(ctx, (1 - p.d2) * (1 - sh), () => lines(ctx, cx, 312, 28, [
        ['j < k (highlighted): k derivatives of x^{j} give 0', K.hi, 14, 'sans'],
        ['e.g.  φ_{3}(x^{2}) = (x^{2})^{(3)}(0)/3! = 0/6 = 0', C.GREY_A, 14.5],
        ['each φ_{k} = (evaluate at 0) ∘ D^{k}, times 1/k!', K.phi, 14],
        ['a composition of linear maps, so φ_{k} is linear', C.GREY_B, 13.5, 'sans']
      ]));
      fade(ctx, p.d2 * (1 - sh), () => lines(ctx, cx, 312, 28, [
        ['j = k:  (x^{k})^{(k)} = k!,  so φ_{k}(x^{k}) = k!/k! = 1', K.s, 14.5],
        ['j > k:  (x^{3})′ = 3x^{2},  so φ_{1}(x^{3}) = 3 · 0^{2} = 0', K.hi, 14.5],
        ['φ_{k}(x^{j}) = δ_{k,j}:  the identity table', C.GREY_A, 14.5],
        ['φ_{0}, .., φ_{3} is the dual basis of 1, x, x^{2}, x^{3}', K.phi, 14]
      ]));
      fade(ctx, sh * (1 - p.ev), () => lines(ctx, cx, 312, 28, [
        ['b_{j} = (x - 5)^{j} has degree j', C.GREY_A, 14.5],
        ['degrees 0 < 1 < 2 < 3, so b_{0}, .., b_{3} is independent', K.s, 14],
        ['length 4 = dim P_{3}(R), so it is a basis (2.38)', K.s, 14],
        ['the table for the new basis comes next', C.GREY_B, 13.5, 'sans']
      ]));
      fade(ctx, p.ev * (1 - p.tay), () => lines(ctx, cx, 312, 28, [
        ['b_{j}^{(k)}(5) = 0 (j < k),  k! (j = k)', C.GREY_A, 14.5],
        ['j > k: a multiple of (x - 5)^{j-k}, zero at 5', C.GREY_A, 14.5],
        ['e.g.  φ_{1}(b_{3}) = 3(5 - 5)^{2} = 0', K.hi, 14.5],
        ['φ_{k}(b_{j}) = δ_{k,j}: the dual basis of b_{0}, .., b_{3}', K.phi, 14]
      ]));
      fade(ctx, p.tay, () => {
        tx(ctx, 'p(x) = x^{3} - 14x^{2} + 63x - 88', cx, 300, { size: 15, color: K.p, font: 'sans' });
        tx(ctx, '(φ_{0}(p), φ_{1}(p), φ_{2}(p), φ_{3}(p))', cx, 330, { size: 14.5, color: K.phi, font: 'sans' });
        slots(ctx, cx - 100, 346, ['2', '-2', '1', '1'], { cw: 44, ch: 32, gap: 8, color: i => BC[i], size: 16 });
        tx(ctx, 'p(5) = 2,  p′(5) = -2,  p″(5)/2! = 1,  p‴(5)/3! = 1', cx, 404, { size: 13.5, color: C.GREY_A, font: 'sans' });
        tx(ctx, 'p = 2b_{0} - 2b_{1} + 1b_{2} + 1b_{3}  (3.114)', cx, 436, { size: 15, color: K.hi, font: 'sans' });
      });
      // ---- right: graphs of the basis near the expansion point
      panel(ctx, 460, 50, 476, 422, { title: p.tay > 0.5 ? 'p(x) = 2 - 2(x - 5) + (x - 5)^{2} + (x - 5)^{3}' : (after ? 'b_{j}(x) = (x - 5)^{j} near x = 5' : 'b_{j}(x) = x^{j} near x = 0'), color: K.p });
      const P = plane({ x: 488, y: 84, w: 424, h: 318, xr: [c0 - 1.5, c0 + 1.5], yr: [-2.4, 4.8], equal: false, grid: false });
      ctx.save(); ctx.strokeStyle = '#1b1e27'; ctx.lineWidth = 1;
      for (let v = -2; v <= 4; v++) { ctx.beginPath(); ctx.moveTo(P.x, P.Y(v)); ctx.lineTo(P.x + P.w, P.Y(v)); ctx.stroke(); }
      ctx.restore();
      seg(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), C.GREY_C, { width: 1.4 });
      seg(ctx, P.X(c0), P.y, P.X(c0), P.y + P.h, K.s, { width: 1.6, dash: [6, 5] });
      for (let v = Math.ceil(c0 - 1.5); v <= c0 + 1.5; v++) {
        seg(ctx, P.X(v), P.Y(0) - 4, P.X(v), P.Y(0) + 4, C.GREY_C, { width: 1.4 });
        tx(ctx, String(v), P.X(v) + (Math.abs(v - c0) < 0.01 ? 10 : 0), P.Y(0) + 15, { size: 13, font: 'sans', color: Math.abs(v - c0) < 0.01 ? K.s : C.GREY_C });
      }
      [-2, 2, 4].forEach(v => tx(ctx, String(v), P.X(c0) - 7, P.Y(v), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' }));
      const dimB = 1 - 0.65 * p.tay;
      fade(ctx, dimB, () => {
        for (let j = 0; j < 4; j++) curve(ctx, P, x => Math.pow(x - c0, j), c0 - 1.5, c0 + 1.5, BC[j], { width: 2.4 });
        const lab = after ? ['b_{0} = 1', 'b_{1} = x - 5', 'b_{2} = (x - 5)^{2}', 'b_{3} = (x - 5)^{3}'] : ['b_{0} = 1', 'b_{1} = x', 'b_{2} = x^{2}', 'b_{3} = x^{3}'];
        tx(ctx, lab[0], P.X(c0 - 1.45), P.Y(1) - 12, { size: 14, color: BC[0], align: 'left' });
        tx(ctx, lab[1], P.X(c0 - 1.0) + 8, P.Y(-1.0) + 6, { size: 14, color: BC[1], align: 'left' });
        tx(ctx, lab[2], P.X(c0 - 1.45), P.Y(2.1) - 16, { size: 14, color: BC[2], align: 'left' });
        tx(ctx, lab[3], P.X(c0 + 1.5) - 8, P.Y(3.6), { size: 14, color: BC[3], align: 'right' });
        dot(ctx, P.X(c0), P.Y(0), K.hi, 5);
        dot(ctx, P.X(c0), P.Y(1), BC[0], 4);
      });
      fade(ctx, p.tay, () => {
        curve(ctx, P, x => 2 - 2 * (x - 5), 4.2, 5.8, K.p, { width: 1.6, dash: [6, 5] });
        curve(ctx, P, pf, c0 - 1.5, c0 + 1.5, K.p, { width: 3.4 });
        dot(ctx, P.X(5), P.Y(2), K.hi, 5.5);
        tx(ctx, 'p(5) = 2', P.X(5) - 10, P.Y(2) + 18, { size: 14.5, color: K.hi, align: 'right' });
        tx(ctx, 'slope p′(5) = -2', P.X(4.4), P.Y(4.25), { size: 14, color: K.p, align: 'left' });
      });
      const notes = [
        ['x^{j} and its first j - 1 derivatives vanish at 0', 1 - sh],
        ['(x - 5)^{j} is the graph of x^{j} moved right by 5', sh * (1 - p.tay)],
        ['Taylor at 5 is the dual-basis expansion 3.114', p.tay]
      ];
      notes.forEach(([t0, a]) => fade(ctx, a, () => tx(ctx, t0, 698, 446, { size: 14, color: C.GREY_A, font: 'sans' })));
    }, { d2: 0, sh: 0, ev: 0, tay: 0 });
    const n = F.note(s, 'Test φ_{k} on basis monomial x^{j}: if j < k, differentiating x^{j} k times gives 0, so φ_{k}(x^{j}) = 0.');
    s.step('3F.9 Notice index starts at 0: basis 1, x, …, x<sup>m</sup> of P<sub>m</sub>(R) has length m + 1; each φ<sub>k</sub>(p) = p<sup>(k)</sup>(0) / k! is linear in p.', t => {
      F.say(t, n, 'Test φ_{k} on basis monomial x^{j}: if j < k, differentiating x^{j} k times gives 0, so φ_{k}(x^{j}) = 0.');
    });
    s.step('3F.9 If j = k, d<sup>k</sup>/dx<sup>k</sup> (x<sup>k</sup>) = k! (constant), so φ<sub>k</sub>(x<sup>k</sup>) = k! / k! = 1', t => {
      t.to(L, { d2: 1 }, { dur: 1.0 });
      F.say(t, n, 'If j > k, d^{k}/dx^{k} (x^{j}) = [j! / (j-k)!] x^{j−k}, which vanishes at x = 0, so φ_{k}(x^{j}) = 0.');
    });
    s.step('3F.10(a) Why 1, x − 5, …, (x − 5)<sup>m</sup> is a basis of P<sub>m</sub>(R): deg((x − 5)<sup>j</sup>) = j for j = 0, 1, …, m.', t => {
      t.to(L, { sh: 1 }, { dur: 1.6 });
      F.say(t, n, 'Strictly increasing degrees 0 < 1 < ⋯ < m ⇒ linearly independent, and length m + 1 = dim P_{m}(R) gives a basis.');
    });
    s.step('3F.10(b) Define φ<sub>k</sub>(p) = p<sup>(k)</sup>(5) / k! for k = 0, 1, …, m; evaluate on b<sub>j</sub>(x) = (x − 5)<sup>j</sup>.', t => {
      t.to(L, { ev: 1 }, { dur: 1.0 });
      F.say(t, n, 'By chain rule d^{k}/dx^{k} ((x-5)^{j}) = 0 (j < k), k! (j = k), or a multiple of (x-5)^{j−k} (j > k), zero at x = 5.');
    });
    s.step('3F.10 Payoff of Theorem 3.114: p = Σ<sub>k=0</sub><sup>m</sup> φ<sub>k</sub>(p) b<sub>k</sub> recovers p(x) = Σ<sub>k=0</sub><sup>m</sup> p<sup>(k)</sup>(5) / k! (x − 5)<sup>k</sup>.', t => {
      t.to(L, { tay: 1 }, { dur: 1.2 });
      F.say(t, n, "Taylor's polynomial expansion is literally dual-basis expansion 3.114.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3F.11
  (function () {
    if (!document.getElementById('s-3f11-dual-functional-expansion')) return;
    const s = new Scene('#s-3f11-dual-functional-expansion');
    F.title(s, 'Exercise 3F.11: ψ = ψ(v_{1})φ_{1} + .. + ψ(v_{n})φ_{n}, the mirror image of v = Σ φ_{k}(v)v_{k}');
    // V = R^2, v_1 = (1, 0), v_2 = (1, 1); phi_1 = x - y, phi_2 = y; psi(x, y) = 2x + y
    const PV = plane({ x: 40, y: 82, w: 420, h: 226, xr: [-0.6, 4.6], yr: [-0.6, 2.2] });
    const PD = plane({ x: 520, y: 82, w: 400, h: 226, xr: [-0.6, 3.6], yr: [-0.6, 3.6] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: V with the level lines of psi
      panel(ctx, 24, 50, 452, 422, { title: 'V = R^{2}:  v_{1} = (1, 0),  v_{2} = (1, 1),  ψ(x, y) = 2x + y', color: K.v });
      PV.draw(ctx);
      for (let c = 1; c <= 10; c++) {
        const hl = (c === 2 || c === 3) ? p.m1 * (1 - p.m2) : c === 9 ? p.ap : 0;
        level(ctx, PV, 2, 1, c, K.phi, { width: 1 + 1.6 * hl, dash: hl > 0.5 ? [] : [3, 5] });
      }
      const o = [PV.X(0), PV.Y(0)];
      fade(ctx, p.m1 * (1 - p.m2), () => {
        tx(ctx, 'ψ = 2', PV.X(1.21) - 7, PV.Y(-0.42), { size: 14, color: K.phi, align: 'right' });
        tx(ctx, 'ψ = 3', PV.X(1.71) + 7, PV.Y(-0.42), { size: 14, color: K.phi, align: 'left' });
        dot(ctx, PV.X(1), PV.Y(0), K.hi, 5.5); dot(ctx, PV.X(1), PV.Y(1), K.hi, 5.5);
      });
      fade(ctx, p.m2, () => {
        seg(ctx, ...o, PV.X(3), PV.Y(0), K.s, { width: 2.2, dash: [6, 4] });
        seg(ctx, PV.X(3), PV.Y(0), PV.X(4), PV.Y(1), K.s, { width: 2.2, dash: [6, 4] });
        tx(ctx, '3v_{1}', PV.X(2.3), PV.Y(0) + 17, { size: 14, color: K.s });
        tx(ctx, '1v_{2}', PV.X(3.55) + 10, PV.Y(0.4), { size: 14, color: K.s, align: 'left' });
        vec(ctx, ...o, PV.X(4), PV.Y(1), K.v, { width: 3.2 });
        tx(ctx, 'v = (4, 1)', PV.X(4) - 6, PV.Y(1) - 14, { size: 15, color: K.v, align: 'right' });
      });
      fade(ctx, p.ap, () => {
        dot(ctx, PV.X(4), PV.Y(1), K.hi, 5.5);
        tx(ctx, 'ψ = 9', PV.X(4.45), PV.Y(0.1) + 2, { size: 14, color: K.phi, align: 'right' });
      });
      vec(ctx, ...o, PV.X(1), PV.Y(0), K.v, { width: 2.8 });
      tx(ctx, 'v_{1}', PV.X(0.55), PV.Y(0) + 17, { size: 14.5, color: K.v });
      vec(ctx, ...o, PV.X(1), PV.Y(1), K.v, { width: 2.8 });
      tx(ctx, 'v_{2}', PV.X(1) - 8, PV.Y(1) - 6, { size: 14.5, color: K.v, align: 'right' });
      const cx = 250;
      fade(ctx, 1 - p.m1, () => lines(ctx, cx, 344, 28, [
        ['primal (3.114):  v = φ_{1}(v)v_{1} + φ_{2}(v)v_{2}', K.v, 14.5],
        ['dual basis:  φ_{1}(x, y) = x - y,   φ_{2}(x, y) = y', K.phi, 14.5],
        ['ψ is drawn as its level lines 2x + y = c', C.GREY_B, 13.5, 'sans']
      ]));
      fade(ctx, p.m1 * (1 - p.m2), () => lines(ctx, cx, 344, 28, [
        ['ψ(v_{1}) = 2 · 1 + 0 = 2', K.hi, 15],
        ['ψ(v_{2}) = 2 · 1 + 1 = 3', K.hi, 15],
        ['v_{1}, v_{2} sit on the level lines ψ = 2 and ψ = 3', C.GREY_B, 13.5, 'sans']
      ]));
      fade(ctx, p.m2 * (1 - p.ap), () => lines(ctx, cx, 344, 28, [
        ['any v, say v = (4, 1)', K.v, 15],
        ['φ_{1}(v) = 4 - 1 = 3,   φ_{2}(v) = 1', K.phi, 14.5],
        ['3.114:  v = 3v_{1} + 1v_{2}', K.s, 15]
      ]));
      fade(ctx, p.ap, () => lines(ctx, cx, 344, 28, [
        ['ψ(v) = 3ψ(v_{1}) + 1ψ(v_{2})', K.phi, 15],
        ['= 3 · 2 + 1 · 3 = 9', K.hi, 15],
        ['check: ψ(4, 1) = 8 + 1 = 9', C.GREY_B, 14]
      ]));
      // ---- right: V' with coordinates in phi_1, phi_2
      panel(ctx, 488, 50, 448, 422, { title: 'V′ in the dual basis φ_{1}, φ_{2}', color: K.phi });
      PD.draw(ctx);
      const O = [PD.X(0), PD.Y(0)];
      vec(ctx, ...O, PD.X(1), PD.Y(0), K.phi, { width: 2.8 });
      tx(ctx, 'φ_{1}', PD.X(0.75), PD.Y(0) - 13, { size: 14.5, color: K.phi });
      vec(ctx, ...O, PD.X(0), PD.Y(1), K.phi, { width: 2.8 });
      tx(ctx, 'φ_{2}', PD.X(0) - 8, PD.Y(1), { size: 14.5, color: K.phi, align: 'right' });
      seg(ctx, ...O, PD.X(2), PD.Y(0), K.s, { width: 2, dash: [6, 4] });
      seg(ctx, PD.X(2), PD.Y(0), PD.X(2), PD.Y(3), K.s, { width: 2, dash: [6, 4] });
      tx(ctx, 'ψ(v_{1}) = 2', PD.X(1.35), PD.Y(0) + 17, { size: 14, color: K.s });
      tx(ctx, 'ψ(v_{2}) = 3', PD.X(2) + 8, PD.Y(1.5), { size: 14, color: K.s, align: 'left' });
      vec(ctx, ...O, PD.X(2), PD.Y(3), p.fin > 0.5 ? K.hi : K.phi, { width: 3.4 });
      tx(ctx, p.fin > 0.5 ? 'ψ = θ' : 'θ', PD.X(2) - 10, PD.Y(3) - 6, { size: 16, color: p.fin > 0.5 ? K.hi : K.phi, align: 'right' });
      const dx = 712;
      fade(ctx, 1 - p.m1, () => lines(ctx, dx, 344, 28, [
        ['θ = ψ(v_{1})φ_{1} + ψ(v_{2})φ_{2} = 2φ_{1} + 3φ_{2}', K.phi, 14.5],
        ['goal:  ψ = θ', K.hi, 15],
        ['dual (3F.11):  ψ = ψ(v_{1})φ_{1} + ψ(v_{2})φ_{2}', K.phi, 14.5]
      ]));
      fade(ctx, p.m1 * (1 - p.m2), () => lines(ctx, dx, 344, 28, [
        ['θ(v_{1}) = 2 · 1 + 3 · 0 = 2 = ψ(v_{1})', K.hi, 14.5],
        ['θ(v_{2}) = 2 · 0 + 3 · 1 = 3 = ψ(v_{2})', K.hi, 14.5],
        ['θ and ψ agree on a basis, so θ = ψ (3.4)', K.s, 14, 'sans']
      ]));
      fade(ctx, p.m2 * (1 - p.fin), () => lines(ctx, dx, 344, 28, [
        ['θ(v) = 2φ_{1}(v) + 3φ_{2}(v)', K.phi, 14.5],
        p.ap > 0.5 ? ['= 2 · 3 + 3 · 1 = 9 = ψ(v)', K.hi, 15] : ['= 2 · 3 + 3 · 1', K.phi, 15],
        p.ap > 0.5 ? ['the same sum as ψ(v) on the left', C.GREY_B, 13.5, 'sans'] : null
      ]));
      fade(ctx, p.fin, () => lines(ctx, dx, 344, 28, [
        ['θ(x, y) = 2(x - y) + 3y = 2x + y = ψ(x, y)', K.hi, 14.5],
        ['agreement at every v gives ψ = θ', K.s, 14, 'sans'],
        ['every ψ is a combination of φ_{1}, φ_{2}: they span V′', K.phi, 14]
      ]));
    }, { m1: 0, m2: 0, ap: 0, fin: 0 });
    const n = F.note(s, "Let θ = ψ(v_{1})φ_{1} + ⋯ + ψ(v_{n})φ_{n} in V′; we want to prove ψ = θ.");
    s.step("3F.11 Notice the symmetry between 3.114 (expanding v ∈ V) and 3F.11 (expanding ψ ∈ V′)", t => {
      F.say(t, n, "Let θ = ψ(v_{1})φ_{1} + ⋯ + ψ(v_{n})φ_{n} in V′; we want to prove ψ = θ.");
    });
    s.step('3F.11 Method 1 (Basis uniqueness, Lemma 3.4): evaluate θ at each basis vector v<sub>j</sub> (j = 1, …, n).', t => {
      t.to(L, { m1: 1 }, { dur: 1.0 });
      F.say(t, n, 'θ(v_{j}) = Σ_{k=1}^{n} ψ(v_{k}) φ_{k}(v_{j}) = ψ(v_{j})·1 + 0 = ψ(v_{j}); agreeing on a basis gives θ = ψ.');
    });
    s.step('3F.11 Method 2 (Direct evaluation via Theorem 3.114): take any vector v ∈ V', t => {
      t.to(L, { m2: 1 }, { dur: 1.1 });
      F.say(t, n, 'By 3.114, v = φ_{1}(v)v_{1} + ⋯ + φ_{n}(v)v_{n}.');
    });
    s.step('3F.11 Apply linear functional ψ to both sides of 3.114', t => {
      t.to(L, { ap: 1 }, { dur: 1.0 });
      F.say(t, n, 'ψ(v) = φ_{1}(v) ψ(v_{1}) + ⋯ + φ_{n}(v) ψ(v_{n}) = (ψ(v_{1})φ_{1} + ⋯ + ψ(v_{n})φ_{n})(v).');
    });
    s.step('3F.11 Because both functionals agree at every v ∈ V, ψ = ψ(v<sub>1</sub>)φ<sub>1</sub> + ⋯ + ψ(v<sub>n</sub>)φ<sub>n</sub>.', t => {
      t.to(L, { fin: 1 }, { dur: 1.0 });
      F.say(t, n, "(Notice Method 2 also gives a direct proof that φ_{1}, …, φ_{n} spans V′.)");
    });
    s.done();
  })();
})();
