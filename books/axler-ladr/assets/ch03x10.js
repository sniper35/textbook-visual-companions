/* Axler, Linear Algebra Done Right 4e, ch03x10 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, fade, clamp, lerp } = F;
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
  // A filled polygon through screen points.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    if (o.fill !== false) { ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha /= o.fa ?? 0.12; }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // Oblique view of R^3: x to the right, y into the page (up and right), z up.
  function view3(ox, oy, k, dx, dy) {
    return (x, y, z) => [ox + k * (x + dx * y), oy - k * (z + dy * y)];
  }
  // Weight of phase i when the phase prop sits at ph (cross-fade between text blocks).
  const wt = (ph, i) => clamp(1 - Math.abs(ph - i));
  // Lines of text centred at x from y0; each entry is a string or [text, colour, font].
  function lines(ctx, arr, x, y0, dy, size = 13.5) {
    arr.forEach((l, i) => {
      if (!l) return;
      const [str, col, font] = Array.isArray(l) ? l : [l];
      tx(ctx, str, x, y0 + i * dy, { size, color: col || C.GREY_A, font: font || 'math' });
    });
  }
  // Arrow drawn parallel to the segment a -> b, shifted sideways by off (stage units).
  function offVec(ctx, a, b, off, color, o = {}) {
    const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy) || 1, nx = dy / len * off, ny = -dx / len * off;
    vec(ctx, a[0] + nx, a[1] + ny, b[0] + nx, b[1] + ny, color, o);
    return [(a[0] + b[0]) / 2 + nx, (a[1] + b[1]) / 2 + ny];
  }

  // ---------------------------------------------------------------- Scene 1: 3E.1 and 3E.2
  (function () {
    if (!document.getElementById('s-3e1-3e2-graph-and-factors')) return;
    const s = new Scene('#s-3e1-3e2-graph-and-factors');
    F.title(s, 'Exercises 3E.1-3E.2: T is linear iff its graph is a subspace, and a finite-dimensional product has finite-dimensional factors', { size: 16 });
    // T(x) = x/2 on V = W = R; u = 1, v = 2, c = -1.5; the red curve is f(x) = x^2/4
    const P = plane({ x: 40, y: 78, w: 504, h: 240, xr: [-4, 4.3], yr: [-2.1, 2.6], xlab: 'V', ylab: 'W' });
    const f = x => x * x / 4;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3E.1
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 536, 422, { title: '3E.1 in V × W = R × R  with  T(x) = x/2', color: K.U });
        P.draw(ctx);
        const X = P.X, Y = P.Y, o = [X(0), Y(0)];
        clipP(ctx, P, () => seg(ctx, X(-4.4), Y(-2.2), X(4.4), Y(2.2), K.U, { width: 3 }));
        tx(ctx, 'G = graph(T)', X(3.0), Y(2.25), { size: 14.5, color: K.U });
        // the red graph of f(x) = x^2/4 (step 2)
        fade(ctx, p.bad, () => {
          ctx.save(); ctx.strokeStyle = K.bad; ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.beginPath();
          for (let i = 0; i <= 60; i++) { const x = -3.2 + 6.4 * i / 60; i ? ctx.lineTo(X(x), Y(f(x))) : ctx.moveTo(X(x), Y(f(x))); }
          ctx.stroke(); ctx.restore();
          tx(ctx, 'f(x) = x^{2}/4', X(-3.9), Y(0.45), { size: 13.5, color: K.bad, align: 'left' });
          dot(ctx, X(-2), Y(1), K.bad, 5, { hollow: true }); dot(ctx, X(-1), Y(0.25), K.bad, 5, { hollow: true });
          seg(ctx, X(-3), Y(1.25), X(-3), Y(2.25), K.bad, { width: 1.4, dash: [3, 3] });
          dot(ctx, X(-3), Y(2.25), K.bad, 4);
          cross(ctx, X(-3), Y(1.25), 6, K.bad);
          tx(ctx, '(-3, 5/4)', X(-3) - 12, Y(1.25) + 2, { size: 13.5, color: K.bad, align: 'right' });
        });
        // projections of the sum onto the axes
        const sa = 0.45 + 0.55 * clamp(p.ph);
        fade(ctx, sa, () => {
          seg(ctx, X(3), Y(1.5), X(3), Y(0), K.hi, { width: 1.5, dash: [4, 4] });
          seg(ctx, X(3), Y(1.5), X(0), Y(1.5), K.hi, { width: 1.5, dash: [4, 4] });
        });
        tx(ctx, 'u', X(1), Y(0) + 16, { size: 14, color: K.v });
        tx(ctx, 'v', X(2), Y(0) + 16, { size: 14, color: K.v });
        tx(ctx, 'u + v', X(3), Y(0) + 16, { size: 14, color: K.hi });
        tx(ctx, 'Tu', X(0) - 7, Y(0.5), { size: 13.5, color: K.w, align: 'right' });
        tx(ctx, 'Tv', X(0) - 7, Y(1), { size: 13.5, color: K.w, align: 'right' });
        tx(ctx, 'Tu + Tv', X(0) - 7, Y(1.5), { size: 13.5, color: K.hi, align: 'right' });
        // scalar multiple (projections in step 3)
        fade(ctx, p.sc, () => {
          seg(ctx, X(-3), Y(-1.5), X(-3), Y(0), K.s, { width: 1.5, dash: [4, 4] });
          seg(ctx, X(-3), Y(-1.5), X(0), Y(-1.5), K.s, { width: 1.5, dash: [4, 4] });
          tx(ctx, 'cv = -3', X(-3), Y(0) - 13, { size: 13.5, color: K.s });
          tx(ctx, 'cTv = -3/2', X(0) + 8, Y(-1.5) + 1, { size: 13.5, color: K.s, align: 'left' });
        });
        // the points of G
        dot(ctx, ...o, K.hi, 5);
        tx(ctx, '(0, 0)', X(0) + 8, Y(0) + 16, { size: 13.5, color: K.hi, align: 'left' });
        dot(ctx, X(1), Y(0.5), K.v, 5.5); tx(ctx, '(u, Tu)', X(1) + 8, Y(0.5) + 15, { size: 13.5, color: K.v, align: 'left' });
        dot(ctx, X(2), Y(1), K.v, 5.5); tx(ctx, '(v, Tv)', X(2) + 8, Y(1) + 15, { size: 13.5, color: K.v, align: 'left' });
        dot(ctx, X(3), Y(1.5), K.hi, 6);
        tx(ctx, '(u + v, Tu + Tv)', X(3) + 4, Y(1.5) - 16, { size: 13.5, color: K.hi, align: 'right' });
        dot(ctx, X(-3), Y(-1.5), K.s, 6);
        tx(ctx, 'c(v, Tv)', X(-3) + 10, Y(-1.5) + 14, { size: 13.5, color: K.s, align: 'left' });
        // the algebra, one block per step
        const cx = 292, y0 = 350, dy = 25;
        fade(ctx, wt(p.ph, 0), () => lines(ctx, [
          ['(⇒)  T linear:  T(0) = 0,  so (0, 0) ∈ G', K.hi],
          ['(u, Tu) + (v, Tv) = (u + v, T(u + v)) ∈ G', K.hi],
          ['c(v, Tv) = (cv, T(cv)) ∈ G', K.s],
          ['u = 1,  v = 2,  c = -1.5:  all three points lie on the line G', C.GREY_B, 'sans'],
          ['G passes the three tests of 1.34', K.U, 'sans']
        ], cx, y0, dy));
        fade(ctx, wt(p.ph, 1), () => lines(ctx, [
          ['(⇐)  G a subspace:  (u + v, Tu + Tv) ∈ G', K.hi],
          ['every pair in G has 2nd slot = T(1st slot)', C.GREY_A, 'sans'],
          ['so T(u + v) = Tu + Tv;  here T(3) = 3/2 = 1/2 + 1', K.hi],
          ['f fails:  (-2, 1) + (-1, 1/4) = (-3, 5/4),  f(-3) = 9/4', K.bad],
          ['so the graph of f is not closed under addition', K.bad, 'sans']
        ], cx, y0, dy));
        fade(ctx, clamp(p.ph - 1), () => lines(ctx, [
          ['(⇐)  G a subspace:  c(v, Tv) = (cv, cTv) ∈ G', K.s],
          ['2nd slot = T(1st slot):  T(cv) = cTv', K.s],
          ['here c = -1.5, v = 2:  T(-3) = -3/2 = (-1.5)(1)', C.GREY_A],
          ['additive and homogeneous:  T is linear', K.T, 'sans'],
          ['T linear  ⇔  graph(T) is a subspace of V × W', K.U, 'sans']
        ], cx, y0, dy));
      });
      // ---- right: 3E.2 with V_1 = R^2, V_2 = R^3, V_3 = R and k = 2
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 572, 50, 364, 422, { title: '3E.2 example: m = 3, k = 2', color: K.s });
        tx(ctx, 'P = V_{1} × V_{2} × V_{3} = R^{2} × R^{3} × R', 754, 96, { size: 14.5 });
        const nul = p.rn > 0.5;
        const gcol = i => (i === 1 ? K.v : (nul ? K.bad : C.GREY_B));
        slots(ctx, 620, 116, ['1', '2'], { cw: 38, ch: 34, gap: 4, color: gcol(0), size: 15 });
        slots(ctx, 714, 116, ['3', '0', '-1'], { cw: 38, ch: 34, gap: 4, color: gcol(1), size: 15, fill: K.v });
        slots(ctx, 850, 116, ['4'], { cw: 38, ch: 34, gap: 4, color: gcol(2), size: 15 });
        tx(ctx, 'v_{1}', 660, 168, { size: 14, color: gcol(0) });
        tx(ctx, 'v_{2}', 775, 168, { size: 14, color: K.v });
        tx(ctx, 'v_{3}', 869, 168, { size: 14, color: gcol(2) });
        tx(ctx, 'dim P = 2 + 3 + 1 = 6', 754, 194, { size: 14, color: K.s });
        vec(ctx, 754, 208, 754, 248, K.T, { width: 3 });
        tx(ctx, 'π_{2}', 764, 228, { size: 15, color: K.T, align: 'left' });
        slots(ctx, 693, 254, ['3', '0', '-1'], { cw: 38, ch: 34, gap: 4, color: K.w, size: 15 });
        tx(ctx, 'V_{2} = R^{3}', 826, 271, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'π_{2}(v_{1}, v_{2}, v_{3}) = v_{2}', 754, 310, { size: 14.5, color: K.T });
        tx(ctx, 'linear, and onto: x in slot 2, 0 elsewhere', 754, 334, { size: 13, font: 'sans', color: C.GREY_B });
        fade(ctx, p.rn, () => {
          tx(ctx, 'null π_{2} = V_{1} × {0} × V_{3},  dim 3', 754, 366, { size: 14, color: K.bad });
          tx(ctx, '6 = dim null π_{2} + dim range π_{2} = 3 + 3', 754, 392, { size: 14, color: K.s });
          tx(ctx, '3.21: range π_{2} = V_{2} is finite-dimensional', 754, 418, { size: 13.5, font: 'sans', color: K.w });
          tx(ctx, 'or: ι_{2}(x) = (0, x, 0) copies V_{2} into P (2.25)', 754, 448, { size: 13, font: 'sans', color: C.GREY_B });
        });
      });
    }, { eA: 1, eB: 0, ph: 0, bad: 0, sc: 0, rn: 0 });
    const n = F.note(s, 'By Result 1.34, graph(T) is a subspace of V × W.');
    s.step('3E.1 (⇒): If T is linear, T(0)=0 gives (0,0) in G; T(u+v)=Tu+Tv and T(cv)=cTv give + and scalar closure', t => {
      F.say(t, n, 'By Result 1.34, graph(T) is a subspace of V × W.');
    });
    s.step('3E.1 (⇐): If G = {(v, Tv)} is a subspace of V × W, then (u, Tu) + (v, Tv) = (u + v, Tu + Tv) lies in G', t => {
      t.to(L, { ph: 1, bad: 1 }, { dur: 1.1 });
      F.say(t, n, 'Every pair in G has 2nd slot equal to T(1st slot) → T(u + v) = Tu + Tv.');
    });
    s.step('3E.1 Scalar closure: c(v, Tv) = (cv, c Tv) lies in G → T(cv) = c Tv → T is linear', t => {
      t.to(L, { ph: 2, bad: 0, sc: 1 }, { dur: 1.1 });
      F.say(t, n, "(Matches Axler's set-theoretic note: a function V → W is linear iff its graph is a subspace of V × W.)");
    });
    s.step('3E.2 Setup: suppose P = V<sub>1</sub> × ⋯ × V<sub>m</sub> is finite-dimensional; fix any k ∈ {1, …, m}', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      F.say(t, n, 'Define canonical projection π_{k} : P → V_{k} by π_{k}(v_{1}, …, v_{m}) = v_{k}, a surjective linear map.');
    });
    s.step('3E.2 Apply Rank-Nullity (3.21) to π<sub>k</sub> on fin-dim P: range π<sub>k</sub> = V<sub>k</sub> is finite-dimensional', t => {
      t.to(L, { rn: 1 }, { dur: 1.0 });
      F.say(t, n, '(Equivalently, embed V_{k} isomorphically as subspace {0} × ⋯ × V_{k} × ⋯ × {0} of P and use 2.25.)');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3E.3 to 3E.5
  (function () {
    if (!document.getElementById('s-3e3-3e5-product-hom-isos')) return;
    const s = new Scene('#s-3e3-3e5-product-hom-isos');
    F.title(s, 'Exercises 3E.3-3E.5: maps out of and into a product split into one map per factor, and L(F^{m}, V) ≅ V^{m}');
    // 3E.5 example: m = 2, V = R^2, Te_1 = (2, 1), Te_2 = (-1, 1.5), a = (1.5, 1), T(a) = (2, 3)
    const PF = plane({ x: 40, y: 344, w: 200, h: 122, xr: [-0.4, 2], yr: [-0.35, 1.45], xlab: 'F^{2}' });
    const PV = plane({ x: 304, y: 344, w: 200, h: 122, xr: [-1.4, 3.2], yr: [-0.3, 3.3], xlab: 'V' });
    const L = F.layer(s, (ctx, p) => {
      // ---- 3E.3: maps out of V_1 x V_2 x V_3
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 448, 250, { title: '3E.3  maps out of V_{1} × V_{2} × V_{3}', color: K.T });
        const d = p.dec, rx = 160, cw = 46, by = k => 102 + 38 * k;
        for (let k = 0; k < 3; k++) {
          F.blob(ctx, 72, by(k), 30, 15, K.v);
          tx(ctx, `V_{${k + 1}}`, 72, by(k), { size: 14, color: K.v });
        }
        for (let k = 0; k < 3; k++) {
          const ry = lerp(140, by(k), d);
          vec(ctx, 104, by(k), rx - 6, ry, C.GREY_B, { width: 1.6, head: 7 });
          slots(ctx, rx, ry - 14, [0, 1, 2].map(j => (j === k || d < 0.5 ? `v_{${j + 1}}` : '0')), {
            cw, ch: 28, gap: 4, size: 14,
            color: j => (j === k || d < 0.5 ? K.v : C.GREY_D), textColor: j => (j === k || d < 0.5 ? C.WHITE : C.GREY_C)
          });
        }
        fade(ctx, 1 - d, () => tx(ctx, 'ι_{k}', 130, 112, { size: 13.5, color: C.GREY_B }));
        fade(ctx, d, () => { for (let k = 0; k < 3; k++) tx(ctx, `ι_{${k + 1}}`, 128, by(k) - 10, { size: 13, color: C.GREY_B }); });
        F.blob(ctx, 412, 140, 38, 34, K.w);
        tx(ctx, 'W', 412, 140, { size: 16, color: K.w });
        fade(ctx, 1 - d, () => { vec(ctx, 314, 140, 370, 140, K.T, { width: 3 }); tx(ctx, 'T', 342, 126, { size: 15, color: K.T }); });
        fade(ctx, d, () => {
          for (let k = 0; k < 3; k++) vec(ctx, 314, by(k), 374, 140 + (k - 1) * 16, K.T, { width: 2.4, head: 8 });
          tx(ctx, 'T_{k} = T∘ι_{k}', 350, 196, { size: 13.5, color: K.T, align: 'left' });
        });
        const y0 = 226, dy = 24;
        fade(ctx, 1 - d, () => lines(ctx, [
          ['ι_{k}(v_{k}) puts v_{k} in slot k and 0 elsewhere', C.GREY_B, 'sans'],
          ['Φ(T) = (T∘ι_{1}, T∘ι_{2}, T∘ι_{3})', K.T],
          ['no finite dimension assumed: write down Φ^{-1}', C.GREY_B, 'sans']
        ], 248, y0, dy));
        fade(ctx, d, () => lines(ctx, [
          ['(v_{1}, v_{2}, v_{3}) = ι_{1}(v_{1}) + ι_{2}(v_{2}) + ι_{3}(v_{3})', K.v],
          ['Ψ(T_{1}, T_{2}, T_{3})(v) = T_{1}v_{1} + T_{2}v_{2} + T_{3}v_{3}', K.T],
          ['Ψ(Φ(T))(v) = Σ T(ι_{k}v_{k}) = T(v)', K.hi]
        ], 248, y0, dy));
      });
      // ---- 3E.4: maps into W_1 x W_2 x W_3
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 488, 50, 448, 250, { title: '3E.4  maps into W_{1} × W_{2} × W_{3}', color: K.v });
        const rx = 636, cw = 60, iv = p.inv;
        F.blob(ctx, 548, 140, 30, 24, K.v);
        tx(ctx, 'V', 548, 140, { size: 16, color: K.v });
        vec(ctx, 580, 140, rx - 6, 140, K.T, { width: 3 });
        tx(ctx, iv > 0.5 ? 'Ψ(S)' : 'T', 604, 124, { size: 14.5, color: K.T });
        slots(ctx, rx, 126, [1, 2, 3].map(j => (iv > 0.5 ? `S_{${j}}v` : `w_{${j}}`)), { cw, ch: 28, gap: 4, size: 14, color: iv > 0.5 ? K.hi : K.w, textColor: C.WHITE });
        for (let k = 0; k < 3; k++) {
          const sx = rx + k * (cw + 4) + cw / 2;
          vec(ctx, sx, 158, sx, 180, C.GREY_B, { width: 1.6, head: 7 });
          tx(ctx, `π_{${k + 1}}`, sx - 6, 168, { size: 13, color: C.GREY_B, align: 'right' });
          F.blob(ctx, sx, 194, 26, 13, K.w);
          tx(ctx, `W_{${k + 1}}`, sx, 194, { size: 13.5, color: K.w });
        }
        const y0 = 226, dy = 24;
        lines(ctx, [['π_{k}(w_{1}, w_{2}, w_{3}) = w_{k};   Φ(T) = (π_{1}∘T, π_{2}∘T, π_{3}∘T)', K.T]], 712, y0, dy, 13.5);
        fade(ctx, iv, () => lines(ctx, [null,
          ['Ψ(S_{1}, S_{2}, S_{3})(v) = (S_{1}v, S_{2}v, S_{3}v)', K.hi],
          ['π_{k}(Ψ(S)v) = S_{k}v,  so Φ(Ψ(S)) = S', K.hi]
        ], 712, y0, dy));
      });
      // ---- 3E.5: L(F^2, V) and V^2
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 24, 308, 912, 164, { title: '3E.5 with m = 2, V = R^{2}:   T ↦ (Te_{1}, Te_{2})', color: K.w });
        PF.draw(ctx); PV.draw(ctx);
        const of = [PF.X(0), PF.Y(0)], ov = [PV.X(0), PV.Y(0)];
        vec(ctx, ...of, PF.X(1), PF.Y(0), K.v, { width: 2.6 }); tx(ctx, 'e_{1}', PF.X(1), PF.Y(0) + 15, { size: 14, color: K.v });
        vec(ctx, ...of, PF.X(0), PF.Y(1), K.v, { width: 2.6 }); tx(ctx, 'e_{2}', PF.X(0) - 8, PF.Y(1), { size: 14, color: K.v, align: 'right' });
        bow(ctx, 250, 420, 300, 420, K.T, { bend: -14, label: 'T' });
        vec(ctx, ...ov, PV.X(2), PV.Y(1), K.w, { width: 2.6 }); tx(ctx, 'Te_{1}', PV.X(2) + 6, PV.Y(1) + 6, { size: 14, color: K.w, align: 'left' });
        vec(ctx, ...ov, PV.X(-1), PV.Y(1.5), K.w, { width: 2.6 }); tx(ctx, 'Te_{2}', PV.X(-1) - 4, PV.Y(1.5) - 10, { size: 14, color: K.w, align: 'right' });
        fade(ctx, p.chk, () => {
          seg(ctx, PF.X(1.5), PF.Y(0), PF.X(1.5), PF.Y(1), K.hi, { width: 1.3, dash: [4, 4] });
          seg(ctx, PF.X(0), PF.Y(1), PF.X(1.5), PF.Y(1), K.hi, { width: 1.3, dash: [4, 4] });
          vec(ctx, ...of, PF.X(1.5), PF.Y(1), K.hi, { width: 2.8 }); tx(ctx, 'a = (1.5, 1)', PF.X(1.5) + 6, PF.Y(1) - 10, { size: 13.5, color: K.hi, align: 'left' });
          vec(ctx, ...ov, PV.X(3), PV.Y(1.5), K.hi, { width: 1.6, dash: [5, 4], head: 8 });
          vec(ctx, PV.X(3), PV.Y(1.5), PV.X(2), PV.Y(3), K.hi, { width: 1.6, dash: [5, 4], head: 8 });
          vec(ctx, ...ov, PV.X(2), PV.Y(3), K.hi, { width: 3 }); tx(ctx, 'T(a) = (2, 3)', PV.X(2) + 8, PV.Y(3) + 4, { size: 13.5, color: K.hi, align: 'left' });
        });
        const cx = 726, y0 = 362, dy = 26;
        lines(ctx, [
          ['Φ(T) = (Te_{1}, Te_{2}) = ((2, 1), (-1, 1.5)) ∈ V^{2}', K.w],
          ['Ψ(v_{1}, v_{2})(a_{1}, a_{2}) = a_{1}v_{1} + a_{2}v_{2}', K.T]
        ], cx, y0, dy);
        fade(ctx, p.chk, () => lines(ctx, [null, null,
          ['Ψ(Φ(T))(a) = 1.5 Te_{1} + 1 Te_{2} = (3, 1.5) + (-1, 1.5) = (2, 3) = T(a)', K.hi],
          ['Φ(Ψ(v_{1}, v_{2})) = (Ψ(v)e_{1}, Ψ(v)e_{2}) = (v_{1}, v_{2})', K.hi]
        ], cx, y0, dy));
      });
    }, { eA: 1, eB: 0, eC: 0, dec: 0, inv: 0, chk: 0 });
    const n = F.note(s, 'Let iota_{k} : V_{k} → prod V_{j} put v_{k} in slot k and 0 elsewhere; define Φ(T) = (T ∘ iota_{1}, …, T ∘ iota_{m}).');
    s.step('3E.3 Warning: V<sub>1</sub>, …, V<sub>m</sub> and W need not be finite-dimensional → construct an explicit inverse', t => {
      F.say(t, n, 'Let iota_{k} : V_{k} → prod V_{j} put v_{k} in slot k and 0 elsewhere; define Φ(T) = (T ∘ iota_{1}, …, T ∘ iota_{m}).');
    });
    s.step('3E.3 Inverse Ψ(T<sub>1</sub>, …, T<sub>m</sub>)(v<sub>1</sub>, …, v<sub>m</sub>) = T<sub>1</sub>(v<sub>1</sub>) + ⋯ + T<sub>m</sub>(v<sub>m</sub>)', t => {
      t.to(L, { dec: 1 }, { dur: 1.2 });
      F.say(t, n, 'Since (v_{1}, …, v_{m}) = Σ_{k} iota_{k}(v_{k}), T(v_{1}, …, v_{m}) = Σ_{k} (T ∘ iota_{k})(v_{k}), so Ψ(Φ(T)) = T.');
    });
    s.step('3E.4 Let π<sub>k</sub> : prod W<sub>j</sub> → W<sub>k</sub> extract slot k; define Φ(T) = (π<sub>1</sub> ∘ T, …, π<sub>m</sub> ∘ T)', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.to(L, { inv: 1 }, { dur: 0.8, delay: 0.6 });
      F.say(t, n, 'Inverse Ψ(S_{1}, …, S_{m})(v) = (S_{1} v, …, S_{m} v) satisfies π_{k}(Ψ(S)v) = S_{k} v, so Φ(Ψ(S)) = S.');
    });
    s.step('3E.5 Direct map Φ : L(F<sup>m</sup>, V) → V<sup>m</sup> sending T → (T e<sub>1</sub>, …, T e<sub>m</sub>) on standard basis e<sub>1</sub>, …, e<sub>m</sub>', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.8 });
      F.say(t, n, 'Inverse Ψ(v_{1}, …, v_{m})(a_{1}, …, a_{m}) = a_{1} v_{1} + ⋯ + a_{m} v_{m} works for any vector space V.');
    });
    s.step('3E.5 Check both directions: Ψ(Φ(T))(sum a<sub>k</sub> e<sub>k</sub>) = sum a<sub>k</sub> T e<sub>k</sub> = T(a) and Φ(Ψ(v<sub>1</sub>, …, v<sub>m</sub>)) = (v<sub>1</sub>, …, v<sub>m</sub>)', t => {
      t.to(L, { chk: 1 }, { dur: 1.1 });
      F.say(t, n, '(For m = 1, 3E.5 specializes directly to Exercise 3D.18: V ≅ L(F, V).)');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3E.6 to 3E.8
  (function () {
    if (!document.getElementById('s-3e6-3e8-translate-uniqueness-sols')) return;
    const s = new Scene('#s-3e6-3e8-translate-uniqueness-sols');
    F.title(s, 'Exercises 3E.6-3E.8: a translate remembers its subspace, level planes of 2x + 3y + 5z, and solution sets of Tx = c');
    // 3E.6: U = span((2, 1)), v = (-2, 0.8), x = v + 1.25(2, 1) = (0.5, 2.05), u = (1.6, 0.8), w = v + u - x = (-0.9, -0.45)
    const PA = plane({ x: 34, y: 78, w: 276, h: 222, xr: [-3, 3.2], yr: [-1.6, 3.4] });
    // 3E.8: T(x, y) = (x - y)(1, 1); null T = span((1, 1)); c = (2, 2) = T(2, 0); c' = (2, -1) not in range T
    const PV = plane({ x: 652, y: 78, w: 276, h: 168, xr: [-1.6, 3.6], yr: [-2.4, 1.9], xlab: 'V' });
    const PW = plane({ x: 790, y: 254, w: 140, h: 104, xr: [-1.6, 3], yr: [-1.6, 2.6], xlab: 'W' });
    // 3E.7: the plane {phi = c} drawn as a tile; a point p is a(1.5, -1, 0) + b(0, 1, -0.6) + phi(p)(2, 3, 5)/38
    const OX = 462, OY = 290;
    const tile = (a, b, c) => [OX + a * 50 + b * 20, OY + b * 12 - c * 14];
    const at = (x, y, z) => { const c = 2 * x + 3 * y + 5 * z, q0 = x - c * 2 / 38, q2 = z - c * 5 / 38; return tile(q0 / 1.5, -q2 / 0.6, c); };
    const tilePts = c => [tile(-1.5, -1.2, c), tile(1.7, -1.2, c), tile(1.7, 1.3, c), tile(-1.5, 1.3, c)];
    const L = F.layer(s, (ctx, p) => {
      // ---- 3E.6
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 294, 422, { title: '3E.6  v + U = x + W', color: K.U });
        PA.draw(ctx);
        const X = PA.X, Y = PA.Y, P = (a, b) => [X(a), Y(b)];
        clipP(ctx, PA, () => {
          seg(ctx, X(-4), Y(-2), X(4), Y(2), K.U, { width: 3 });
          seg(ctx, X(-4), Y(-0.2), X(4), Y(3.8), K.v, { width: 3 });
        });
        tx(ctx, p.s2 > 0.5 ? 'U = W' : 'U', X(2.6), Y(1.3) + 18, { size: 14.5, color: K.U });
        tx(ctx, 'A', X(-2.7), Y(0.45) - 16, { size: 15, color: K.v });
        const v = [-2, 0.8], x = [0.5, 2.05], vu = [-0.4, 1.6];
        // v - x along A and its copy at the origin
        const m1 = offVec(ctx, P(...x), P(...v), -16, K.hi, { width: 2.4, head: 8 });
        void m1; tx(ctx, 'v - x', X(-2) + 14, Y(0.8) - 34, { size: 13.5, color: K.hi });
        vec(ctx, X(0), Y(0), X(-2.5), Y(-1.25), K.hi, { width: 2.4, head: 8, dash: [5, 4] });
        tx(ctx, 'v - x ∈ W', X(-1.9), Y(-1.25) + 18, { size: 13.5, color: K.hi });
        fade(ctx, p.s2, () => {
          const m2 = offVec(ctx, P(...v), P(...vu), -14, K.U, { width: 2.4, head: 8 });
          tx(ctx, 'u', m2[0] + 6, m2[1] + 14, { size: 14, color: K.U });
          const m3 = offVec(ctx, P(...x), P(...vu), 14, K.w, { width: 2.4, head: 8 });
          tx(ctx, 'w', m3[0] + 6, m3[1] + 14, { size: 14, color: K.w });
          dot(ctx, ...P(...vu), K.v, 4.5);
          seg(ctx, X(-0.4), Y(1.6) - 6, X(-1.1), Y(1.6) - 44, C.GREY_B, { width: 1 });
          tx(ctx, 'v + u = x + w', X(-1.1), Y(1.6) - 54, { size: 13.5, color: K.v });
          vec(ctx, X(0), Y(0), X(1.6), Y(0.8), K.U, { width: 2.4, head: 8 });
        });
        dot(ctx, ...P(...v), K.v, 5); tx(ctx, 'v', X(-2) - 2, Y(0.8) + 18, { size: 14.5, color: K.v, align: 'right' });
        dot(ctx, ...P(...x), K.v, 5); tx(ctx, 'x', X(0.5) + 10, Y(2.05) + 6, { size: 14.5, color: K.v, align: 'left' });
        dot(ctx, X(0), Y(0), C.WHITE, 3.5);
        const y0 = 326, dy = 25;
        lines(ctx, [
          ['0 ∈ U, so v = v + 0 ∈ v + U = x + W', K.hi],
          ['v = x + w_{0},  w_{0} = v - x ∈ W', K.hi]
        ], 171, y0, dy);
        fade(ctx, p.s2, () => lines(ctx, [null, null,
          ['u ∈ U:  v + u = x + w,  w ∈ W', C.GREY_A],
          ['u = w - (v - x) ∈ W,  so U ⊆ W', K.U],
          ['symmetry gives W ⊆ U:  U = W', K.U],
          ['the direction of a translate is unique', C.GREY_B, 'sans']
        ], 171, y0, dy));
      });
      // ---- 3E.7
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 328, 50, 304, 422, { title: '3E.7  planes in R^{3}', color: K.phi });
        tx(ctx, 'φ(x, y, z) = 2x + 3y + 5z', 480, 96, { size: 14.5, color: K.phi });
        // the phi axis
        seg(ctx, 604, OY + 22, 604, OY - 162, C.GREY_B, { width: 1.6 });
        tx(ctx, 'R', 604, OY - 176, { size: 14, color: C.GREY_B });
        [0, 5, 10].forEach(c => {
          seg(ctx, 598, OY - 14 * c, 610, OY - 14 * c, C.GREY_B, { width: 1.6 });
          tx(ctx, String(c), 615, OY - 14 * c, { size: 13, font: 'sans', color: C.GREY_B, align: 'left' });
        });
        // level planes: phi = 10 (faint), phi = 5 = v + U, phi = 0 = U
        poly(ctx, tilePts(10), C.GREY_C, { fa: 0.06, dash: [4, 4], width: 1.2 });
        tx(ctx, 'φ = 10', tile(-1.5, -1.2, 10)[0] + 4, tile(-1.5, -1.2, 10)[1] - 12, { size: 13, color: C.GREY_C, align: 'left' });
        poly(ctx, tilePts(5), K.v, { fa: 0.14 });
        poly(ctx, tilePts(0), K.U, { fa: 0.16 });
        tx(ctx, 'U = null φ', tile(-1.5, -1.2, 0)[0] + 2, tile(-1.5, -1.2, 0)[1] - 12, { size: 13.5, color: K.U, align: 'left' });
        tx(ctx, 'v + U = {φ = 5}', tile(-1.5, -1.2, 5)[0] + 2, tile(-1.5, -1.2, 5)[1] - 12, { size: 13.5, color: K.v, align: 'left' });
        [0, 5].forEach(c => vec(ctx, 572, OY - 14 * c + 6, 600, OY - 14 * c, K.phi, { width: 2, head: 7 }));
        tx(ctx, 'φ', 584, OY - 14, { size: 14, color: K.phi });
        dot(ctx, ...at(0, 0, 0), C.WHITE, 4);
        tx(ctx, '0', at(0, 0, 0)[0] - 6, at(0, 0, 0)[1] + 2, { size: 13.5, color: C.WHITE, align: 'right' });
        // v = (1, 0.5, 0.3) and a point p = v + u
        const V = at(1, 0.5, 0.3), Pp = tile(-0.8, -0.2, 5), u0 = tile(-0.8 - 0.4912, -0.2 - 0.5965, 0);
        fade(ctx, 1 - p.s4 * 0.6, () => {
          vec(ctx, ...V, ...Pp, K.hi, { width: 2.2, head: 8 });
          vec(ctx, ...at(0, 0, 0), ...u0, K.hi, { width: 2, head: 8, dash: [4, 3] });
          dot(ctx, ...Pp, K.hi, 4.5);
          tx(ctx, 'p', Pp[0] - 8, Pp[1], { size: 14, color: K.hi, align: 'right' });
          tx(ctx, 'p - v', u0[0] - 6, u0[1] + 4, { size: 13, color: K.hi, align: 'right' });
          dot(ctx, ...V, K.v, 5);
          tx(ctx, 'v', V[0] + 2, V[1] - 13, { size: 14.5, color: K.v });
        });
        fade(ctx, p.s4, () => {
          const V2 = at(2.5, 0, 0);
          dot(ctx, ...V2, K.s, 5.5);
          tx(ctx, 'v = (c/2, 0, 0)', V2[0] + 4, V2[1] + 22, { size: 13.5, color: K.s, align: 'right' });
        });
        const y0 = 340, dy = 24;
        fade(ctx, 1 - p.s4, () => lines(ctx, [
          ['A = v + U,  c = φ(v)', K.v],
          ['p ∈ v + U  ⇔  p - v ∈ null φ  ⇔  φ(p) = c', K.hi],
          ['v = (1, 0.5, 0.3):  c = 2 + 1.5 + 1.5 = 5', C.GREY_A],
          ['every translate of U is a level plane', C.GREY_B, 'sans'],
          ['parallel to U = {φ = 0}', C.GREY_B, 'sans']
        ], 480, y0, dy));
        fade(ctx, p.s4, () => lines(ctx, [
          ['given c:  v = (c/2, 0, 0),  φ(v) = 2(c/2) = c', K.s],
          ['then {φ = c} = v + U  (same proof)', K.v],
          ['c = 5:  v = (2.5, 0, 0) on the plane {φ = 5}', C.GREY_A],
          ['the translates of U are exactly', C.GREY_B, 'sans'],
          ['the planes 2x + 3y + 5z = c', C.GREY_B, 'sans']
        ], 480, y0, dy));
      });
      // ---- 3E.8
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 642, 50, 294, 422, { title: '3E.8  T(x, y) = (x - y)(1, 1)', color: K.s });
        PV.draw(ctx); PW.draw(ctx);
        const X = PV.X, Y = PV.Y;
        clipP(ctx, PV, () => {
          seg(ctx, X(-3), Y(-3), X(3), Y(3), K.bad, { width: 2.4, dash: [6, 4] });
          seg(ctx, X(-1), Y(-3), X(4), Y(2), K.v, { width: 3 });
        });
        tx(ctx, 'null T', X(1.5) - 6, Y(1.5) - 4, { size: 13.5, color: K.bad, align: 'right' });
        tx(ctx, 'x_{0} + null T', X(0.25), Y(-2.05), { size: 13.5, color: K.v, align: 'left' });
        dot(ctx, X(2), Y(0), K.hi, 5);
        tx(ctx, 'x_{0} = (2, 0)', X(2) + 8, Y(0) + 15, { size: 13.5, color: K.hi, align: 'left' });
        fade(ctx, 0.35 + 0.65 * p.eC, () => {
          vec(ctx, X(2), Y(0), X(3), Y(1), K.bad, { width: 2, head: 7 });
          dot(ctx, X(3), Y(1), K.v, 4.5);
          tx(ctx, 'x', X(3) + 7, Y(1) - 4, { size: 14, color: K.v, align: 'left' });
        });
        // W: range T = span((1, 1)), c in range, c' not
        clipP(ctx, PW, () => seg(ctx, PW.X(-2), PW.Y(-2), PW.X(3), PW.Y(3), K.w, { width: 3 }));
        tx(ctx, 'range T', PW.X(-1.5), PW.Y(2.1), { size: 13, color: K.w, align: 'left' });
        dot(ctx, PW.X(2), PW.Y(2), K.hi, 5); tx(ctx, 'c', PW.X(2) + 7, PW.Y(2) + 2, { size: 14, color: K.hi, align: 'left' });
        dot(ctx, PW.X(2), PW.Y(-1), K.bad, 5); tx(ctx, "c'", PW.X(2) + 7, PW.Y(-1) + 2, { size: 14, color: K.bad, align: 'left' });
        bow(ctx, 720, 268, 784, 300, K.T, { bend: 18 });
        tx(ctx, 'T', 736, 300, { size: 15, color: K.T });
        const y0 = 384, dy = 23;
        lines(ctx, [
          ['c = (2, 2) = T(x_{0}):  S = x_{0} + null T', K.hi],
          ["c' = (2, -1) ∉ range T:  S = ∅", K.bad]
        ], 789, y0, dy);
        fade(ctx, p.eC, () => lines(ctx, [null, null,
          ['Tx = c  ⇔  T(x - x_{0}) = 0', C.GREY_A],
          ['⇔  x ∈ x_{0} + null T', K.v]
        ], 789, y0, dy));
      });
    }, { eA: 1, eB: 0, eC: 0, s2: 0, s4: 0 });
    const n = F.note(s, 'Now take any u ∈ U: v + u in x + W ⇒ v + u = x + w for some w ∈ W.');
    s.step('3E.6 Suppose v + U = x + W: since 0 ∈ U, v = v + 0 in v + U = x + W, so v − x ∈ W', t => {
      F.say(t, n, 'Now take any u ∈ U: v + u in x + W ⇒ v + u = x + w for some w ∈ W.');
    });
    s.step('3E.6 Solve for u: u = w − (v − x) lies in W (since W is a subspace) → U ≤ W; symmetry gives W ≤ U, so U = W', t => {
      t.to(L, { s2: 1 }, { dur: 1.1 });
      F.say(t, n, 'An affine subspace uniquely determines the vector subspace parallel to it.');
    });
    s.step('3E.7 Define linear φ : R<sup>3</sup> → R by φ(x, y, z) = 2x + 3y + 5z, so U = null φ', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      F.say(t, n, 'If A = v + U, set c = φ(v): p in v + U ⇔ p − v ∈ null φ ⇔ φ(p) = c.');
    });
    s.step('3E.7 Conversely given c ∈ R, pick v = (c/2, 0, 0) so φ(v) = c; then {φ = c} = v + U', t => {
      t.to(L, { s4: 1 }, { dur: 1.0 });
      F.say(t, n, 'Notice 3E.7 is a concrete instance of 3E.8(a).');
    });
    s.step('3E.8(a)-(b): Let S = {x ∈ V : Tx = c}; if S ≠ ∅, fix one particular solution x<sub>0</sub> ∈ S', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.9 });
      F.say(t, n, 'Then Tx = c ⇔ T(x − x_{0}) = 0 ⇔ x − x_{0} ∈ null T ⇔ x in x_{0} + null T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3E.9
  (function () {
    if (!document.getElementById('s-3e9-affine-combination-test')) return;
    const s = new Scene('#s-3e9-affine-combination-test');
    F.title(s, 'Exercise 3E.9: a nonempty A is a translate exactly when it is closed under λv + (1 - λ)w');
    // U = the plane z = 0 in R^3, A = v_0 + U the plane z = 2.5, v_0 = (-1.6, 0.2, 2.5)
    const H = 2.5, Q = view3(234, 380, 60, 0.5, 0.55);
    const pA = (x, y) => Q(x, y, H), pU = (x, y) => Q(x, y, 0);
    const xs = [-2.4, 3.8], ys = [-1.2, 2.5];
    const patch = z => [Q(xs[0], ys[0], z), Q(xs[1], ys[0], z), Q(xs[1], ys[1], z), Q(xs[0], ys[1], z)];
    const v0 = [-1.6, 0.2];
    const L = F.layer(s, (ctx, p) => {
      const w = i => wt(p.ph, i);
      panel(ctx, 24, 50, 536, 422, { title: 'A = v_{0} + U in R^{3}:  U = the plane z = 0', color: K.U });
      poly(ctx, patch(0), K.U, { fa: 0.14 });
      tx(ctx, 'U', Q(xs[0], ys[0], 0)[0] + 40, Q(xs[0], ys[0], 0)[1] - 13, { size: 16, color: K.U });
      // ghost of A sliding down by -v_0 (step 2)
      fade(ctx, w(1) * clamp(p.sl * 3), () => {
        const dz = -H * p.sl;
        poly(ctx, patch(H + dz).map(([a, b]) => [a + 0, b]), K.v, { fa: 0.05, dash: [5, 4], width: 1.4 });
      });
      poly(ctx, patch(H), K.v, { fa: 0.12 });
      tx(ctx, 'A', Q(xs[0], ys[0], H)[0] + 40, Q(xs[0], ys[0], H)[1] - 13, { size: 16, color: K.v });
      const o = Q(0, 0, 0);
      // v_0 and the translation 0 -> v_0
      vec(ctx, ...o, ...pA(...v0), C.GREY_B, { width: 1.8, dash: [5, 4], head: 8 });
      dot(ctx, ...o, C.WHITE, 4.5); tx(ctx, '0', o[0] + 4, o[1] + 15, { size: 14, color: C.WHITE, align: 'left' });
      dot(ctx, ...pA(...v0), K.hi, 5.5); tx(ctx, 'v_{0}', pA(...v0)[0] - 8, pA(...v0)[1] - 10, { size: 14.5, color: K.hi, align: 'right' });
      // step 1: v, w and lambda v + (1 - lambda) w with lambda = 1.6
      fade(ctx, w(0), () => {
        const V = pA(0, 1.4), W = pA(1.4, 0.2), M = pA(-0.84, 2.12);
        seg(ctx, ...pA(2.1, -0.4), ...pA(-1.05, 2.3), C.GREY_A, { width: 1.4, dash: [5, 4] });
        dot(ctx, ...V, K.v, 5); tx(ctx, 'v', V[0] + 9, V[1] - 9, { size: 14.5, color: K.v, align: 'left' });
        dot(ctx, ...W, K.v, 5); tx(ctx, 'w', W[0] + 9, W[1] - 9, { size: 14.5, color: K.v, align: 'left' });
        dot(ctx, ...M, K.s, 6); tx(ctx, '1.6v - 0.6w', M[0] - 12, M[1] + 2, { size: 14, color: K.s, align: 'right' });
        // in U: lambda u_1 + (1 - lambda) u_2 = (0.76, 1.92)
        vec(ctx, ...o, ...pU(1.6, 1.2), K.U, { width: 2, head: 7 }); tx(ctx, 'u_{1}', pU(1.6, 1.2)[0] + 6, pU(1.6, 1.2)[1] + 4, { size: 13.5, color: K.U, align: 'left' });
        vec(ctx, ...o, ...pU(3.0, 0), K.U, { width: 2, head: 7 }); tx(ctx, 'u_{2}', pU(3.0, 0)[0] + 4, pU(3.0, 0)[1] + 14, { size: 13.5, color: K.U, align: 'left' });
        vec(ctx, ...o, ...pU(0.76, 1.92), K.s, { width: 2.4, head: 8 }); tx(ctx, '1.6u_{1} - 0.6u_{2}', pU(0.76, 1.92)[0] - 6, pU(0.76, 1.92)[1] - 6, { size: 13.5, color: K.s, align: 'right' });
      });
      // step 2: U = A - v_0
      fade(ctx, w(1), () => {
        vec(ctx, ...pA(...v0), ...o, K.hi, { width: 2.6, head: 9, u: clamp(p.sl * 1.2) });
        tx(ctx, '-v_{0}', (o[0] + pA(...v0)[0]) / 2 - 10, (o[1] + pA(...v0)[1]) / 2, { size: 14, color: K.hi, align: 'right' });
        tx(ctx, '0 = v_{0} - v_{0} ∈ U', o[0] + 4, o[1] + 34, { size: 13.5, color: K.hi, align: 'left' });
      });
      // step 3: lambda = 1.4, a = (0.4, 1.6, 2.5), u = (2, 1.4, 0)
      fade(ctx, w(2), () => {
        const A0 = pA(...v0), Aa = pA(0.4, 1.6), Al = pA(1.2, 2.16);
        seg(ctx, ...pA(-2.2, -0.22), ...pA(1.6, 2.44), C.GREY_A, { width: 1.4, dash: [5, 4] });
        dot(ctx, ...Aa, K.v, 5); tx(ctx, 'a', Aa[0] - 8, Aa[1] - 8, { size: 14.5, color: K.v, align: 'right' });
        dot(ctx, ...Al, K.s, 6); tx(ctx, '1.4a - 0.4v_{0}', Al[0] + 2, Al[1] + 20, { size: 13.5, color: K.s, align: 'left' });
        void A0;
        vec(ctx, ...o, ...pU(2.8, 1.96), K.s, { width: 2.6, head: 8 });
        vec(ctx, ...o, ...pU(2, 1.4), K.U, { width: 3, head: 8 });
        tx(ctx, 'u = a - v_{0}', pU(2, 1.4)[0] - 8, pU(2, 1.4)[1] - 10, { size: 13.5, color: K.U, align: 'right' });
        tx(ctx, '1.4u', pU(2.8, 1.96)[0] + 6, pU(2.8, 1.96)[1] - 4, { size: 14, color: K.s, align: 'left' });
      });
      // steps 4 and 5: a_1 = (-1.2, 2.3), a_2 = (1.4, -0.8), midpoint m = (0.1, 0.75)
      const w45 = Math.max(w(3), w(4));
      fade(ctx, w45, () => {
        const A1 = pA(-1.2, 2.3), A2 = pA(1.4, -0.8), Mm = pA(0.1, 0.75);
        seg(ctx, ...A1, ...A2, C.GREY_A, { width: 1.4, dash: [5, 4] });
        dot(ctx, ...A1, K.v, 5); tx(ctx, 'a_{1}', A1[0] - 8, A1[1] - 8, { size: 14.5, color: K.v, align: 'right' });
        dot(ctx, ...A2, K.v, 5); tx(ctx, 'a_{2}', A2[0] + 8, A2[1] + 8, { size: 14.5, color: K.v, align: 'left' });
        dot(ctx, ...Mm, K.s, 6); tx(ctx, 'm', Mm[0] + 9, Mm[1] - 8, { size: 15, color: K.s, align: 'left' });
        vec(ctx, ...o, ...pU(0.4, 2.1), K.U, { width: 2.2, head: 8 }); tx(ctx, 'u_{1}', pU(0.4, 2.1)[0] - 6, pU(0.4, 2.1)[1] - 6, { size: 13.5, color: K.U, align: 'right' });
        vec(ctx, ...o, ...pU(3.0, -1.0), K.U, { width: 2.2, head: 8 }); tx(ctx, 'u_{2}', pU(3.0, -1.0)[0] + 6, pU(3.0, -1.0)[1] + 8, { size: 13.5, color: K.U, align: 'left' });
      });
      fade(ctx, w(4), () => {
        vec(ctx, ...o, ...pU(1.7, 0.55), K.s, { width: 2.6, head: 8 }); tx(ctx, 'm - v_{0}', pU(1.7, 0.55)[0] + 4, pU(1.7, 0.55)[1] + 18, { size: 13.5, color: K.s });
        seg(ctx, ...pU(0.4, 2.1), ...pU(3.4, 1.1), K.U, { width: 1.3, dash: [4, 4] });
        seg(ctx, ...pU(3.0, -1.0), ...pU(3.4, 1.1), K.U, { width: 1.3, dash: [4, 4] });
        vec(ctx, ...o, ...pU(3.4, 1.1), K.hi, { width: 3, head: 9 }); tx(ctx, 'u_{1} + u_{2}', pU(3.4, 1.1)[0] + 8, pU(3.4, 1.1)[1] - 4, { size: 14, color: K.hi, align: 'left' });
      });
      // ---- right: the algebra
      panel(ctx, 572, 50, 364, 422, { title: ['(⇒)  translate gives closure', '(⇐)  Step 1: anchor v_{0}', '(⇐)  Step 2: scalar closure', '(⇐)  Step 3: additive closure', '(⇐)  conclusion'][Math.round(p.ph)], color: K.s });
      const cx = 754, y0 = 104, dy = 30;
      fade(ctx, w(0), () => lines(ctx, [
        ['A = v_{0} + U,  v = v_{0} + u_{1},  w = v_{0} + u_{2}', K.v],
        ['λv + (1 - λ)w', K.s],
        ['= (λ + 1 - λ)v_{0} + (λu_{1} + (1 - λ)u_{2})', C.GREY_A],
        ['= v_{0} + (a vector of U)  ∈  A', K.s],
        null,
        ['left: λ = 1.6 lands on the line through', C.GREY_B, 'sans'],
        ['w and v, beyond v, and still in A', C.GREY_B, 'sans']
      ], cx, y0, dy));
      fade(ctx, w(1), () => lines(ctx, [
        ['A ≠ ∅ closed under λv + (1 - λ)w', C.GREY_A],
        ['fix one anchor v_{0} ∈ A', K.hi],
        ['U = (-v_{0}) + A = {a - v_{0} : a ∈ A}', K.U],
        ['A = v_{0} + U', K.v],
        ['0 = v_{0} - v_{0} ∈ U', K.hi],
        null,
        ['left: A slides by -v_{0} onto U', C.GREY_B, 'sans']
      ], cx, y0, dy));
      fade(ctx, w(2), () => lines(ctx, [
        ['u = a - v_{0} ∈ U  (a ∈ A),  λ ∈ F', K.U],
        ['λa + (1 - λ)v_{0} ∈ A  (hypothesis)', K.s],
        ['[λa + (1 - λ)v_{0}] - v_{0} = λ(a - v_{0})', C.GREY_A],
        ['= λu  ∈  U', K.s],
        null,
        ['left: λ = 1.4 on the line through v_{0} and a', C.GREY_B, 'sans']
      ], cx, y0, dy));
      fade(ctx, w(3), () => lines(ctx, [
        ['u_{1} = a_{1} - v_{0},  u_{2} = a_{2} - v_{0}  in U', K.U],
        ['λ = 1/2 needs 1/2 ∈ F:  fine for R and C', C.GREY_A],
        ['m = (1/2)a_{1} + (1 - 1/2)a_{2}  ∈  A', K.s],
        null,
        ['left: m is the midpoint of a_{1} and a_{2}', C.GREY_B, 'sans']
      ], cx, y0, dy));
      fade(ctx, w(4), () => lines(ctx, [
        ['m - v_{0} = (1/2)(a_{1} + a_{2}) - v_{0}', C.GREY_A],
        ['= (1/2)(u_{1} + u_{2})  ∈  U', K.s],
        ['scale by 2 (Step 2):  u_{1} + u_{2} ∈ U', K.hi],
        ['0 ∈ U, closed under + and scalars', K.U],
        ['so U is a subspace (1.34)', K.U, 'sans'],
        ['and A = v_{0} + U is a translate of U', K.v, 'sans']
      ], cx, y0, dy));
    }, { ph: 0, sl: 0 });
    const n = F.note(s, 'λ v + (1 − λ)w = (λ + 1 − λ)v_{0} + (λ u_{1} + (1 − λ)u_{2}) lies in v_{0} + U.');
    s.step('3E.9 (⇒): Suppose A = v<sub>0</sub> + U where U ≤ V; let v = v<sub>0</sub> + u<sub>1</sub> and w = v<sub>0</sub> + u<sub>2</sub> ∈ A, λ ∈ F', t => {
      F.say(t, n, 'λ v + (1 − λ)w = (λ + 1 − λ)v_{0} + (λ u_{1} + (1 − λ)u_{2}) lies in v_{0} + U.');
    });
    s.step('3E.9 (⇐) Step 1: Assume A ≠ ∅ is closed under λ v + (1 − λ)w; fix one anchor v<sub>0</sub> ∈ A.', t => {
      t.to(L, { ph: 1 }, { dur: 0.8 });
      t.to(L, { sl: 1 }, { dur: 1.4, delay: 0.3 });
      F.say(t, n, 'Define U = (−v_{0}) + A = {a − v_{0} : a ∈ A}, so A = v_{0} + U and 0 = v_{0} − v_{0} lies in U.');
    });
    s.step('3E.9 (⇐) Step 2 (Scalar closure of U): let u = a − v<sub>0</sub> ∈ U (a ∈ A) and λ ∈ F', t => {
      t.to(L, { ph: 2 }, { dur: 1.0 });
      F.say(t, n, 'By hypothesis λ·a + (1 − λ)·v_{0} lies in A; subtracting v_{0} puts λ(a − v_{0}) = λ u ∈ U.');
    });
    s.step('3E.9 (⇐) Step 3 (Additive closure of U over R or C, where 1/2 in F exists)', t => {
      t.to(L, { ph: 3 }, { dur: 1.0 });
      F.say(t, n, 'Let u_{1} = a_{1} − v_{0}, u_{2} = a_{2} − v_{0} ∈ U; midpoint m = (1/2)a_{1} + (1 − 1/2)a_{2} lies in A.');
    });
    s.step('3E.9 Therefore m − v<sub>0</sub> = (1/2)(u<sub>1</sub> + u<sub>2</sub>) lies in U; scaling by 2 (Step 2) puts u<sub>1</sub> + u<sub>2</sub> ∈ U', t => {
      t.to(L, { ph: 4 }, { dur: 1.0 });
      F.say(t, n, 'By Result 1.34, U is a subspace of V and A = v_{0} + U is a translate of U.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3E.10
  (function () {
    if (!document.getElementById('s-3e10-translate-intersections')) return;
    const s = new Scene('#s-3e10-translate-intersections');
    F.title(s, 'Exercise 3E.10: two translates meet in the empty set or in a translate of U_{1} ∩ U_{2}');
    // case 1: parallel lines y = x/2 + 1 and y = x/2 - 1 in R^2
    const PC = plane({ x: 34, y: 78, w: 280, h: 150, xr: [-3, 3], yr: [-1.9, 1.9] });
    // case 2 in R^3: A_1 = v + U_1 is the plane z = 2.2 (U_1 = the xy-plane), A_2 = w + U_2 is the plane y = 1.2
    // (U_2 = the xz-plane); they meet in the line y = 1.2, z = 2.2 = p + (x-axis)
    const Q = view3(550, 410, 56, 0.5, 0.5);
    const zf = 2.2, yw = 1.2, xr = [-2.6, 3.6];
    const floor = (z) => [Q(xr[0], -1, z), Q(xr[1], -1, z), Q(xr[1], 2.6, z), Q(xr[0], 2.6, z)];
        const Pp = Q(0.4, yw, zf), Vv = Q(-1.8, -0.4, zf), Ww = Q(2.8, yw, 3.4);
    const L = F.layer(s, (ctx, p) => {
      const w = i => wt(p.ph, i);
      // ---- case 1
      fade(ctx, 0.55 + 0.45 * w(0), () => {
        panel(ctx, 24, 50, 300, 188, { title: 'Case 1: disjoint translates', color: K.bad });
        PC.draw(ctx);
        clipP(ctx, PC, () => {
          seg(ctx, PC.X(-4), PC.Y(-1), PC.X(4), PC.Y(3), K.v, { width: 2.6 });
          seg(ctx, PC.X(-4), PC.Y(-3), PC.X(4), PC.Y(1), K.w, { width: 2.6 });
        });
        tx(ctx, 'A_{1}', PC.X(-1.2), PC.Y(0.4) - 14, { size: 14, color: K.v });
        tx(ctx, 'A_{2}', PC.X(1.6), PC.Y(-0.2) + 14, { size: 14, color: K.w });
        tx(ctx, 'A_{1} ∩ A_{2} = ∅', PC.X(1.4), PC.Y(-1.55), { size: 14, color: K.bad });
      });
      // ---- the proof text
      panel(ctx, 24, 248, 300, 224, { title: ['Case 2: a common point p', 'Re-center at p (3.101)', 'U_{1} ∩ U_{2} is a subspace', 'Test a point x', 'Second proof, via 3E.9'][Math.round(p.ph)], color: K.s });
      const cx = 174, y0 = 300, dy = 27;
      fade(ctx, w(0), () => lines(ctx, [
        ['either A_{1} ∩ A_{2} = ∅  (case 1),', C.GREY_A],
        ['or some p lies in both:', C.GREY_A, 'sans'],
        ['p ∈ A_{1} = v + U_{1}', K.v],
        ['p ∈ A_{2} = w + U_{2}', K.w],
        ['right: A_{1} the floor, A_{2} the wall', C.GREY_B, 'sans']
      ], cx, y0, dy));
      fade(ctx, w(1), () => lines(ctx, [
        ['p - v ∈ U_{1},  so  p + U_{1} = v + U_{1}', K.v],
        ['p - w ∈ U_{2},  so  p + U_{2} = w + U_{2}', K.w],
        ['A_{1} = p + U_{1},  A_{2} = p + U_{2}', K.hi],
        ['translates of one subspace are', C.GREY_B, 'sans'],
        ['equal or disjoint', C.GREY_B, 'sans']
      ], cx, y0, dy));
      fade(ctx, w(2), () => lines(ctx, [
        ['U_{1} ∩ U_{2} is a subspace (1C.10)', K.U],
        ['U_{1} = xy-plane,  U_{2} = xz-plane', K.U],
        ['U_{1} ∩ U_{2} = x-axis', K.hi],
        ['test x ∈ (p + U_{1}) ∩ (p + U_{2})', C.GREY_A]
      ], cx, y0, dy));
      fade(ctx, w(3), () => lines(ctx, [
        ['x ∈ p + U_{1}  and  x ∈ p + U_{2}', C.GREY_A],
        ['⇔  x - p ∈ U_{1}  and  x - p ∈ U_{2}', C.GREY_A],
        ['⇔  x - p ∈ U_{1} ∩ U_{2}', K.U],
        ['⇔  x ∈ p + (U_{1} ∩ U_{2})', K.hi],
        ['A_{1} ∩ A_{2} = p + (U_{1} ∩ U_{2})', K.hi]
      ], cx, y0, dy));
      fade(ctx, w(4), () => lines(ctx, [
        ['x, y ∈ A_{1} ∩ A_{2},  λ ∈ F:', C.GREY_A],
        ['λx + (1 - λ)y ∈ A_{1}  and  ∈ A_{2}', C.GREY_A],
        ['so A_{1} ∩ A_{2} is closed under it', K.s, 'sans'],
        ['nonempty, so by 3E.9', K.s, 'sans'],
        ['it is a translate of a subspace', K.s, 'sans']
      ], cx, y0, dy));
      // ---- case 2 in R^3
      panel(ctx, 334, 50, 602, 422, { title: 'Case 2 in R^{3}:  A_{1} = v + U_{1},  A_{2} = w + U_{2}', color: K.v });
      const O = Q(0, 0, 0), sub = 0.25 + 0.75 * clamp(p.ph - 1);
      // U_1, U_2 and their intersection, the x-axis (emphasised from step 3)
      fade(ctx, sub, () => {
        poly(ctx, floor(0), K.U, { fa: 0.06, dash: [5, 4], width: 1.3 });
        poly(ctx, [Q(xr[0], 0, -0.9), Q(xr[1], 0, -0.9), Q(xr[1], 0, 1.4), Q(xr[0], 0, 1.4)], K.U, { fa: 0.04, dash: [2, 4], width: 1.2 });
        tx(ctx, 'U_{1}', Q(xr[0], 2.6, 0)[0] + 6, Q(xr[0], 2.6, 0)[1] - 10, { size: 13.5, color: K.U, align: 'left' });
        tx(ctx, 'U_{2}', Q(xr[0], 0, -0.9)[0] - 6, Q(xr[0], 0, -0.9)[1], { size: 13.5, color: K.U, align: 'right' });
      });
      seg(ctx, ...Q(xr[0], 0, 0), ...Q(xr[1], 0, 0), K.U, { width: 1.5 + 2 * clamp(p.ph - 1) });
      fade(ctx, clamp(p.ph - 1), () => tx(ctx, 'U_{1} ∩ U_{2}', Q(xr[1], 0, 0)[0] + 6, Q(xr[1], 0, 0)[1] + 4, { size: 13.5, color: K.U, align: 'left' }));
      dot(ctx, ...O, C.WHITE, 4); tx(ctx, '0', O[0] - 4, O[1] + 15, { size: 13.5, color: C.WHITE, align: 'right' });
      // the wall A_2: draw its lower part, then the floor A_1, then the upper part of the wall
      const wl = [Q(xr[0], yw, 1.0), Q(xr[1], yw, 1.0), Q(xr[1], yw, zf), Q(xr[0], yw, zf)];
      const wu = [Q(xr[0], yw, zf), Q(xr[1], yw, zf), Q(xr[1], yw, 4.0), Q(xr[0], yw, 4.0)];
      poly(ctx, wl, K.w, { fa: 0.1, width: 1.4 });
      poly(ctx, floor(zf), K.v, { fa: 0.16 });
      poly(ctx, wu, K.w, { fa: 0.12, width: 1.4 });
      tx(ctx, 'A_{1}', Q(xr[0], -1, zf)[0] + 22, Q(xr[0], -1, zf)[1] - 12, { size: 15, color: K.v });
      tx(ctx, 'A_{2}', Q(xr[0], yw, 4.0)[0] + 24, Q(xr[0], yw, 4.0)[1] + 18, { size: 15, color: K.w });
      // the intersection line p + (U_1 cap U_2)
      seg(ctx, ...Q(xr[0], yw, zf), ...Q(xr[1], yw, zf), K.hi, { width: 1.5 + 2.5 * clamp(p.ph - 2) });
      fade(ctx, clamp(p.ph - 2), () => tx(ctx, 'p + (U_{1} ∩ U_{2})', Q(xr[1], yw, zf)[0] + 6, Q(xr[1], yw, zf)[1] - 2, { size: 13.5, color: K.hi, align: 'left' }));
      // anchors v, w and p
      dot(ctx, ...Vv, K.v, 5); tx(ctx, 'v', Vv[0] - 8, Vv[1] + 4, { size: 14.5, color: K.v, align: 'right' });
      dot(ctx, ...Ww, K.w, 5); tx(ctx, 'w', Ww[0] + 8, Ww[1] - 4, { size: 14.5, color: K.w, align: 'left' });
      fade(ctx, w(1), () => {
        vec(ctx, ...Vv, ...Pp, K.v, { width: 2.4, head: 8 });
        tx(ctx, 'p - v ∈ U_{1}', (Vv[0] + Pp[0]) / 2 - 4, (Vv[1] + Pp[1]) / 2 + 16, { size: 13.5, color: K.v });
        vec(ctx, ...Ww, ...Pp, K.w, { width: 2.4, head: 8 });
        tx(ctx, 'p - w ∈ U_{2}', (Ww[0] + Pp[0]) / 2 + 6, (Ww[1] + Pp[1]) / 2 - 12, { size: 13.5, color: K.w, align: 'left' });
      });
      fade(ctx, w(2), () => vec(ctx, ...O, ...Pp, C.GREY_B, { width: 1.6, dash: [5, 4], head: 8 }));
      // step 4: x = (2.2, 1.2, 2.2), x - p along the line, copied at 0 along the x-axis
      fade(ctx, w(3), () => {
        const Xx = Q(2.2, yw, zf);
        vec(ctx, ...Pp, ...Xx, K.hi, { width: 3, head: 9 });
        dot(ctx, ...Xx, K.hi, 5); tx(ctx, 'x', Xx[0] + 2, Xx[1] - 13, { size: 14.5, color: K.hi });
        vec(ctx, ...O, ...Q(1.8, 0, 0), K.hi, { width: 2.4, head: 8, dash: [5, 3] });
        tx(ctx, 'x - p', Q(0.9, 0, 0)[0], Q(0.9, 0, 0)[1] + 16, { size: 13.5, color: K.hi });
      });
      // step 5: x = (2.2, ...), y = (-1, ...), lambda = 1.3 gives 1.3(2.2) - 0.3(-1) = 3.16
      fade(ctx, w(4), () => {
        const Xx = Q(2.2, yw, zf), Yy = Q(-1, yw, zf), Ll = Q(3.16, yw, zf);
        dot(ctx, ...Xx, K.v, 5); tx(ctx, 'x', Xx[0], Xx[1] - 13, { size: 14.5, color: K.v });
        dot(ctx, ...Yy, K.v, 5); tx(ctx, 'y', Yy[0], Yy[1] - 13, { size: 14.5, color: K.v });
        dot(ctx, ...Ll, K.s, 6); tx(ctx, '1.3x - 0.3y', Ll[0] - 4, Ll[1] + 18, { size: 13.5, color: K.s });
      });
      dot(ctx, ...Pp, K.hi, 6); tx(ctx, 'p', Pp[0] - 6, Pp[1] - 12, { size: 15, color: K.hi, align: 'right' });
    }, { ph: 0 });
    const n = F.note(s, 'Assume p ∈ A_{1} ∩ A_{2}, where A_{1} = v + U_{1} and A_{2} = w + U_{2} (U_{1}, U_{2} subspaces of V).');
    s.step('3E.10 Dichotomy: either A<sub>1</sub> ∩ A<sub>2</sub> = ∅ (done), or there exists at least one vector p ∈ A<sub>1</sub> ∩ A<sub>2</sub>', t => {
      F.say(t, n, 'Assume p ∈ A_{1} ∩ A_{2}, where A_{1} = v + U_{1} and A_{2} = w + U_{2} (U_{1}, U_{2} subspaces of V).');
    });
    s.step('3E.10 Re-center both translates at the common anchor p using Lemma 3.101', t => {
      t.to(L, { ph: 1 }, { dur: 1.0 });
      F.say(t, n, 'Because p in v + U_{1}, p − v ∈ U_{1} ⇒ p + U_{1} = v + U_{1} = A_{1}; similarly p + U_{2} = A_{2}.');
    });
    s.step('3E.10 Recall U<sub>1</sub> ∩ U<sub>2</sub> is a subspace of V (Exercise 1C.10)', t => {
      t.to(L, { ph: 2 }, { dur: 1.0 });
      F.say(t, n, 'Now test membership x ∈ A_{1} ∩ A_{2} = (p + U_{1}) ∩ (p + U_{2}).');
    });
    s.step('3E.10 x in p + U<sub>1</sub> and x in p + U<sub>2</sub> ⇔ x − p ∈ U<sub>1</sub> and x − p ∈ U<sub>2</sub> ⇔ x − p ∈ U<sub>1</sub> ∩ U<sub>2</sub>', t => {
      t.to(L, { ph: 3 }, { dur: 1.0 });
      F.say(t, n, 'Which is equivalent to x in p + (U_{1} ∩ U_{2}).');
    });
    s.step('3E.10 Second 2-line proof via Exercise 3E.9: if A<sub>1</sub> ∩ A<sub>2</sub> ≠ ∅, both A<sub>1</sub> and A<sub>2</sub> are closed under λ x + (1-λ)y', t => {
      t.to(L, { ph: 4 }, { dur: 1.0 });
      F.say(t, n, 'Hence A_{1} ∩ A_{2} is also closed under λ x + (1-λ)y → by 3E.9 it is a translate of a subspace.');
    });
    s.done();
  })();
})();
