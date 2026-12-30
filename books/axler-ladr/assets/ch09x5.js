/* Axler, Linear Algebra Done Right 4e, ch09x5 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, matrix, fade, blob, bow, slots } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // ---------------------------------------------------------------- small helpers
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // A filled polygon with an outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.16; ctx.fillStyle = o.fill || color; ctx.fill(); ctx.restore();
    if (o.width !== 0) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.5; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  }
  // The full line {p + t d} through data point p with direction d, clipped to plane P.
  function dline(ctx, P, p, d, color, o = {}) {
    const L = 60;
    clipP(ctx, P, () => seg(ctx, P.X(p[0] - L * d[0]), P.Y(p[1] - L * d[1]), P.X(p[0] + L * d[0]), P.Y(p[1] + L * d[1]), color, o));
  }
  // Arrow in data coordinates of plane P.
  function pv(ctx, P, a, b, color, o = {}) { vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o); }
  // Width of a text run (drawn invisibly).
  function tw(ctx, str, o) {
    ctx.save(); ctx.globalAlpha = 0;
    const w = tx(ctx, str, 0, -100, Object.assign({}, o, { align: 'left' }));
    ctx.restore(); return w;
  }
  // Text in which every "Γ̂" is drawn as Γ with a hat placed above it.
  function txh(ctx, str, x, y, o = {}) {
    const size = o.size ?? 15, parts = str.split('Γ̂'), plain = parts.join('Γ');
    const w = tw(ctx, plain, o);
    const x0 = (o.align ?? 'center') === 'center' ? x - w / 2 : o.align === 'right' ? x - w : x;
    tx(ctx, plain, x0, y, Object.assign({}, o, { align: 'left' }));
    let pre = '';
    for (let i = 0; i < parts.length - 1; i++) {
      pre += parts[i];
      const a = tw(ctx, pre, o), g = tw(ctx, pre + 'Γ', o) - a, cx = x0 + a + g * 0.6, cy = y - size * 0.62, hw = g * 0.36;
      ctx.save(); ctx.strokeStyle = o.color || C.GREY_A; ctx.lineWidth = 1.3; ctx.beginPath();
      ctx.moveTo(cx - hw, cy + size * 0.1); ctx.lineTo(cx, cy - size * 0.08); ctx.lineTo(cx + hw, cy + size * 0.1); ctx.stroke(); ctx.restore();
      pre += 'Γ';
    }
    return w;
  }
  // Oblique projection of R^3: x runs down-left, y right, z up.
  function proj3(ox, oy, k) {
    return (x, y, z) => [ox + k * (-0.55 * x + y), oy + k * (0.42 * x - z)];
  }
  function axes3(ctx, Q, len, o = {}) {
    const col = o.color || C.GREY_D, neg = o.neg ?? 0.5;
    const ends = [[len[0], 0, 0], [0, len[1], 0], [0, 0, len[2]]], back = [[-neg, 0, 0], [0, -neg, 0], [0, 0, -(o.zneg ?? neg)]];
    ends.forEach((e, i) => {
      const [x1, y1] = Q(...back[i]), [x2, y2] = Q(...e);
      vec(ctx, x1, y1, x2, y2, col, { width: 1.3, head: 7 });
    });
    if (o.labels) {
      const lab = o.labels;
      [[len[0] + 0.25, 0, 0], [0, len[1] + 0.25, 0], [0, 0, len[2] + 0.25]].forEach((e, i) => {
        const [x, y] = Q(...e); tx(ctx, lab[i], x, y, { size: 13, color: C.GREY_B });
      });
    }
  }
  // An arrow between two points, shortened at both ends, with an optional label above it.
  function link(ctx, x1, y1, x2, y2, col, o = {}) {
    const g1 = o.g1 ?? 10, g2 = o.g2 ?? 10, d = Math.hypot(x2 - x1, y2 - y1) || 1, ux = (x2 - x1) / d, uy = (y2 - y1) / d;
    vec(ctx, x1 + ux * g1, y1 + uy * g1, x2 - ux * g2, y2 - uy * g2, col, { width: o.width ?? 2, head: o.head ?? 9, u: o.u ?? 1, dash: o.dash });
    if (o.label) txh(ctx, o.label, (x1 + x2) / 2 + (o.lx ?? 0), (y1 + y2) / 2 + (o.ly ?? -12), { size: o.ls ?? 14, color: o.lc || col });
  }
  function box(ctx, x, y, w, h, col, a, o = {}) {
    ctx.save();
    if (a > 0) { ctx.globalAlpha *= a; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.globalAlpha /= a; }
    if (o.stroke) { ctx.strokeStyle = o.stroke; ctx.lineWidth = o.width ?? 1.5; ctx.setLineDash(o.dash || []); ctx.strokeRect(x, y, w, h); }
    ctx.restore();
  }
  const fmt = v => (Math.abs(v - Math.round(v)) < 0.005 ? String(Math.round(v)) : v.toFixed(2));
  const mul = (M, v) => [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];

  // ---------------------------------------------------------------- Scene 1: 9D.1-9D.3
  (function () {
    const id = 's-9d1-9d3-zero-pure-6vec-and-indep-cancel';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Exercises 9D.1-9D.3: zero pure tensors, a six-vector zero sum in R^{3}, independent cancellation');
    // 9D.1: V = W = R^2, v = (2, 1) extended by e_2 = (0, 1): phi(x, y) = x/2; w = (1, 2) extended by f_2 = (1, 0): tau(x, y) = y/2.
    const PV = plane({ x: 32, y: 86, w: 126, h: 118, xr: [-0.5, 2.7], yr: [-0.5, 2.6] });
    const PW = plane({ x: 166, y: 86, w: 126, h: 118, xr: [-0.5, 2.7], yr: [-0.5, 2.6] });
    // 9D.2: oblique R^3 picture and the coefficient plane on (e_1 (x) e_3, e_2 (x) e_3).
    const Q = proj3(530, 168, 40);
    const PC = plane({ x: 506, y: 276, w: 128, h: 186, xr: [-1.6, 1.6], yr: [-2.5, 2.5] });
    // 9D.3: v_1 = (2, 0.5), v_2 = (0.5, 1.5); dual functionals phi_1, phi_2 are the rows of [v_1 v_2]^{-1}.
    const PI3 = plane({ x: 664, y: 78, w: 262, h: 150, xr: [-0.7, 2.9], yr: [-0.6, 2.1] });
    const v1 = [2, 0.5], v2 = [0.5, 1.5];
    const L = F.layer(s, (ctx, p) => {
      // ---- 9D.1
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 280, 422, { title: '9D.1  a pure tensor tested on (φ, τ)', color: K.v });
        const sc = 1 - p.z, v = [2 * sc, 1 * sc];
        PV.draw(ctx); PW.draw(ctx);
        tx(ctx, 'V', PV.x + PV.w - 6, PV.y + PV.h - 10, { size: 14, color: C.GREY_B, align: 'right' });
        tx(ctx, 'W', PW.x + 8, PW.y + 8, { size: 14, color: C.GREY_B, align: 'left' });
        // level lines of phi (x = 0, x = 2) and tau (y = 0, y = 2)
        dline(ctx, PV, [0, 0], [0, 1], K.phi, { width: 1.6, dash: [5, 4] });
        dline(ctx, PV, [2, 0], [0, 1], K.phi, { width: 2 });
        tx(ctx, 'φ = 1', PV.X(2) - 4, PV.Y(2.35), { size: 13, color: K.phi, align: 'right' });
        tx(ctx, 'φ = 0', PV.X(0) + 4, PV.Y(2.35), { size: 13, color: K.phi, align: 'left' });
        dline(ctx, PW, [0, 0], [1, 0], K.phi, { width: 1.6, dash: [5, 4] });
        dline(ctx, PW, [0, 2], [1, 0], K.phi, { width: 2 });
        tx(ctx, 'τ = 1', PW.X(2.2), PW.Y(2) - 10, { size: 13, color: K.phi });
        tx(ctx, 'τ = 0', PW.X(2.2), PW.Y(0) - 10, { size: 13, color: K.phi });
        pv(ctx, PV, [0, 0], [0, 1], C.GREY_B, { width: 1.6, head: 7, dash: [3, 3] });
        tx(ctx, 'e_{2}', PV.X(0) - 12, PV.Y(0.75), { size: 13, color: C.GREY_B });
        if (sc > 0.02) pv(ctx, PV, [0, 0], v, K.v, { width: 3 });
        dot(ctx, PV.X(v[0]), PV.Y(v[1]), K.v, 3.5);
        tx(ctx, sc > 0.02 ? 'v' : 'v = 0', PV.X(v[0]) + (sc > 0.5 ? -10 : 14), PV.Y(v[1]) - 12, { size: 15, color: K.v });
        pv(ctx, PW, [0, 0], [1, 0], C.GREY_B, { width: 1.6, head: 7, dash: [3, 3] });
        tx(ctx, 'f_{2}', PW.X(0.8), PW.Y(0) + 13, { size: 13, color: C.GREY_B });
        pv(ctx, PW, [0, 0], [1, 2], K.w, { width: 3 });
        tx(ctx, 'w', PW.X(1) + 12, PW.Y(2) + 10, { size: 15, color: K.w });
        const a = sc;
        tx(ctx, `φ(v) = ${fmt(a)}`, 95, 224, { size: 15, color: K.phi });
        tx(ctx, 'τ(w) = 1', 229, 224, { size: 15, color: K.phi });
        tx(ctx, '(v ⊗ w)(φ, τ) = φ(v) τ(w)', 162, 256, { size: 15, color: C.GREY_A });
        tx(ctx, a > 0.995 ? '= 1 · 1 = 1 ≠ 0' : `= ${fmt(a)} · 1 = ${fmt(a)}`, 162, 280, { size: 15.5, color: a > 0.995 ? K.s : K.bad, bold: true });
        seg(ctx, 36, 300, 288, 300, C.GREY_D, { width: 1 });
        tx(ctx, '(⇐)  v = 0:  φ(0) = 0 for every φ', 162, 322, { size: 13.5, color: C.GREY_A });
        tx(ctx, '(0 ⊗ w)(φ, τ) = 0 · τ(w) = 0', 162, 344, { size: 14, color: K.bad });
        tx(ctx, 'so 0 ⊗ w = 0, and likewise v ⊗ 0 = 0', 162, 366, { size: 13.5, color: C.GREY_A });
        seg(ctx, 36, 386, 288, 386, C.GREY_D, { width: 1 });
        tx(ctx, '(⇒)  v ≠ 0, w ≠ 0: extend (v), (w)', 162, 408, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'to bases v, e_{2} and w, f_{2}; 3.4 gives φ, τ', 162, 430, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'with φ(v) = τ(w) = 1, so v ⊗ w ≠ 0', 162, 452, { size: 14, color: K.s });
      });
      // ---- 9D.2
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 312, 50, 330, 422, { title: '9D.2  six distinct vectors in R^{3}', color: K.p });
        axes3(ctx, Q, [1.6, 2.3, 1.5], { labels: ['x', 'y', 'z'], zneg: 2.4 });
        const V3 = [[1, 0, 0], [0, 1, 0], [1, 2, 0]], W3 = [[0, 0, -1], [0, 0, -2], [0, 0, 1]];
        const O = Q(0, 0, 0);
        // the xy-plane spot where v_3 = v_1 + 2v_2 lives
        poly(ctx, [Q(0, 0, 0), Q(1, 0, 0), Q(1, 2, 0), Q(0, 2, 0)], K.U, { fa: 0.08, width: 1, dash: [3, 4] });
        W3.slice().reverse().forEach((w, i) => { const [x, y] = Q(...w); vec(ctx, O[0], O[1], x, y, K.w, { width: i === 1 ? 2.6 : 3.2 }); });
        V3.forEach(v => { const [x, y] = Q(...v); vec(ctx, O[0], O[1], x, y, K.v, { width: 3 }); });
        const lab = (pt, s, col, dx, dy) => { const [x, y] = Q(...pt); dot(ctx, x, y, col, 3.4); tx(ctx, s, x + dx, y + dy, { size: 14, color: col }); };
        lab([1, 0, 0], 'v_{1}', K.v, -4, -14); lab([0, 1, 0], 'v_{2}', K.v, 4, -13); lab([1, 2, 0], 'v_{3}', K.v, 16, 8);
        lab([0, 0, -1], 'w_{1}', K.w, 17, 0); lab([0, 0, -2], 'w_{2}', K.w, 17, 0); lab([0, 0, 1], 'w_{3}', K.w, 17, 2);
        const rows = ['v_{1} = (1, 0, 0)', 'v_{2} = (0, 1, 0)', 'v_{3} = (1, 2, 0)', 'w_{1} = (0, 0, -1)', 'w_{2} = (0, 0, -2)', 'w_{3} = (0, 0, 1)'];
        rows.forEach((r, i) => tx(ctx, r, 326, 90 + 20 * i, { size: 14, color: i < 3 ? K.v : K.w, align: 'left' }));
        tx(ctx, 'all six distinct', 326, 218, { size: 13.5, color: C.GREY_A, align: 'left' });
        tx(ctx, 'v_{3} = v_{1} + 2v_{2}', 326, 240, { size: 13.5, color: K.U, align: 'left' });
        seg(ctx, 324, 262, 630, 262, C.GREY_D, { width: 1 });
        // coefficient plane
        PC.draw(ctx);
        tx(ctx, 'e_{1}⊗e_{3}', PC.x + PC.w - 2, PC.Y(0) + 14, { size: 13, color: C.GREY_B, align: 'right' });
        tx(ctx, 'e_{2}⊗e_{3}', PC.X(0) - 6, PC.y + 8, { size: 13, color: C.GREY_B, align: 'right' });
        const T = [[-1, 0], [0, -2], [1, 2]];
        const cols = [K.U, C.MAROON_A, C.PURPLE];
        tx(ctx, 'coordinates on (e_{1}⊗e_{3}, e_{2}⊗e_{3}):', 326, 282, { size: 13.5, color: C.GREY_A, align: 'left' });
        ['T_{1} = v_{1}⊗w_{1}  ↔  (-1, 0)', 'T_{2} = v_{2}⊗w_{2}  ↔  (0, -2)', 'T_{3} = v_{3}⊗w_{3}  ↔  (1, 2)']
          .forEach((r, i) => tx(ctx, r, 326, 312 + 24 * i, { size: 14, color: cols[i], align: 'left' }));
        // step 2: head-to-tail sum returns to 0
        fade(ctx, p.sum, () => {
          let at = [0, 0];
          T.forEach((t, i) => {
            const nx = [at[0] + t[0], at[1] + t[1]];
            const u = Math.max(0, Math.min(1, p.sum * 3 - i));
            pv(ctx, PC, at, nx, cols[i], { width: 2.8, u });
            if (u > 0.9) tx(ctx, `T_{${i + 1}}`, PC.X((at[0] + nx[0]) / 2) + [0, -16, 18][i], PC.Y((at[1] + nx[1]) / 2) + [-11, 0, 14][i], { size: 13.5, color: cols[i] });
            at = nx;
          });
          dot(ctx, PC.X(0), PC.Y(0), K.hi, 4);
          tx(ctx, 'T_{1} + T_{2} + T_{3} = 0', 326, 396, { size: 14.5, color: K.s, bold: true, align: 'left' });
        });
        // step 3: three different lines through 0
        fade(ctx, p.dir, () => {
          T.forEach((t, i) => dline(ctx, PC, [0, 0], t, cols[i], { width: 1.3, dash: [4, 4] }));
          tx(ctx, 'three different lines:', 326, 424, { size: 13.5, color: C.GREY_A, align: 'left' });
          tx(ctx, 'no T_{k} is a multiple of another', 326, 446, { size: 13.5, color: K.hi, align: 'left' });
        });
      });
      // ---- 9D.3
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 652, 50, 286, 422, { title: '9D.3  independent v_{1}, v_{2} (m = 2)', color: K.s });
        PI3.draw(ctx);
        dline(ctx, PI3, [0, 0], v2, K.phi, { width: 1.4, dash: [5, 4] });
        dline(ctx, PI3, v1, v2, K.phi, { width: 2 });
        dline(ctx, PI3, [0, 0], v1, C.MAROON_A, { width: 1.2, dash: [2, 4] });
        dline(ctx, PI3, v2, v1, C.MAROON_A, { width: 1.4, dash: [6, 3] });
        tx(ctx, 'φ_{1} = 1', PI3.X(2.55), PI3.Y(1.75), { size: 13, color: K.phi });
        tx(ctx, 'φ_{1} = 0', PI3.X(-0.12), PI3.Y(1.85), { size: 13, color: K.phi, align: 'right' });
        tx(ctx, 'φ_{2} = 1', PI3.X(-0.35), PI3.Y(1.05), { size: 13, color: C.MAROON_A });
        pv(ctx, PI3, [0, 0], v1, K.v, { width: 3 });
        pv(ctx, PI3, [0, 0], v2, K.v, { width: 3 });
        tx(ctx, 'v_{1}', PI3.X(2) + 4, PI3.Y(0.5) + 14, { size: 15, color: K.v });
        tx(ctx, 'v_{2}', PI3.X(0.5) + 14, PI3.Y(1.5) + 4, { size: 15, color: K.v });
        fade(ctx, 0.35 + 0.65 * p.d, () => {
          tx(ctx, 'φ_{k}(v_{j}) = δ_{j,k}:', 680, 252, { size: 14, color: K.phi, align: 'left' });
          tx(ctx, 'v_{1}', 852, 250, { size: 13.5, color: K.v }); tx(ctx, 'v_{2}', 888, 250, { size: 13.5, color: K.v });
          tx(ctx, 'φ_{1}', 820, 278, { size: 13.5, color: K.phi, align: 'right' }); tx(ctx, 'φ_{2}', 820, 304, { size: 13.5, color: K.phi, align: 'right' });
          matrix(ctx, 834, 264, [['1', '0'], ['0', '1']], { cw: 36, ch: 26, size: 15, color: (r, c) => (r === c ? K.s : C.GREY_C) });
          tx(ctx, 'extend to a basis of V,', 680, 280, { size: 13, color: C.GREY_B, align: 'left' });
          tx(ctx, 'then use 3.4', 680, 300, { size: 13, color: C.GREY_B, align: 'left' });
        });
        seg(ctx, 664, 326, 926, 326, C.GREY_D, { width: 1 });
        fade(ctx, 0.3 + 0.7 * p.e, () => {
          tx(ctx, '(v_{1}⊗w_{1} + v_{2}⊗w_{2})(φ_{1}, τ)', 795, 346, { size: 14, color: C.GREY_A });
          tx(ctx, '= φ_{1}(v_{1}) τ(w_{1}) + φ_{1}(v_{2}) τ(w_{2})', 795, 370, { size: 13.5, color: C.GREY_A });
          const y = 396, x0 = 795 - tw(ctx, '= 1 · τ(w_{1}) + 0 · τ(w_{2}) = τ(w_{1})', { size: 14 }) / 2;
          let x = x0;
          const part = (str, col) => { tx(ctx, str, x, y, { size: 14, color: col, align: 'left' }); x += tw(ctx, str, { size: 14 }); };
          part('= ', C.GREY_A); part('1 · τ(w_{1})', K.s); part(' + ', C.GREY_A); part('0 · τ(w_{2})', K.bad); part(' = τ(w_{1})', C.GREY_A);
          tx(ctx, '0 = τ(w_{k}) for every τ ∈ W′', 795, 424, { size: 14, color: C.GREY_A });
          tx(ctx, 'so w_{1} = w_{2} = 0', 795, 452, { size: 15.5, color: K.s, bold: true });
        });
      });
    }, { a: 1, b: 0, c: 0, d: 0, e: 0, z: 0, sum: 0, dir: 0 });
    const n = F.note(s, '(⇒) Contrapositive: if v ≠ 0 and w ≠ 0, extend (v) and (w) to bases → φ(v) = τ(w) = 1, so (v ⊗ w)(φ, τ) = 1 ≠ 0.');
    s.step('9D.1 (⇐) If v = 0, 0 ⊗ w = (0 · 0) ⊗ w = 0(0 ⊗ w) = 0 by 9.73 (similarly if w = 0)', t => {
      t.to(L, { z: 1 }, { dur: 1.2 });
      t.then(0.5);
      t.to(L, { z: 0 }, { dur: 1.2 });
      F.say(t, n, '(⇒) Contrapositive: if v ≠ 0 and w ≠ 0, extend (v) and (w) to bases → φ(v) = τ(w) = 1, so (v ⊗ w)(φ, τ) = 1 ≠ 0.');
    });
    s.step('9D.2 Choose six pairwise distinct vectors in R<sup>3</sup>: v<sub>1</sub> = (1,0,0), v<sub>2</sub> = (0,1,0), v<sub>3</sub> = (1,2,0), w<sub>1</sub> = (0,0,−1), w<sub>2</sub> = (0,0,−2), w<sub>3</sub> = (0,0,1).', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { sum: 1 }, { dur: 2, ease: 'linear' });
      F.say(t, n, 'By 9.73, v_{1}(x)w_{1} + v_{2}(x)w_{2} + v_{3}(x)w_{3} = −(e_{1}(x)e_{3}) − 2(e_{2}(x)e_{3}) + (e_{1}(x)e_{3} + 2(e_{2}(x)e_{3})) = 0.');
    });
    s.step('9D.2 Check non-proportionality in basis {e<sub>j</sub> ⊗ e<sub>k</sub>} (9.74b): T<sub>1</sub> = −1(e<sub>1</sub>(x)e<sub>3</sub>), T<sub>2</sub> = −2(e<sub>2</sub>(x)e<sub>3</sub>), T<sub>3</sub> = e<sub>1</sub>(x)e<sub>3</sub> + 2(e<sub>2</sub>(x)e<sub>3</sub>).', t => {
      t.to(L, { dir: 1 }, { dur: 1.2 });
      F.say(t, n, 'Coefficient pairs on (e_{1}(x)e_{3}, e_{2}(x)e_{3}) are (−1, 0), (0, −2), (1, 2): no one is a scalar multiple of another.');
    });
    s.step('9D.3 Assume v<sub>1</sub>, …, v<sub>m</sub> is linearly independent in V and v<sub>1</sub>(x)w<sub>1</sub> + ⋯ + v<sub>m</sub>(x)w<sub>m</sub> = 0:', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { d: 1 }, { dur: 1 });
      F.say(t, n, "Extend v_{1}, …, v_{m} to a basis of V and define φ_{1}, …, φ_{m} ∈ V′ (3.4) with φ_{k}(v_{j}) = δ_{j,k}.");
    });
    s.step("9D.3 Fix k ∈ {1, …, m}; for every τ ∈ W′, 0 = (Σ<sub>j=1</sub><sup>m</sup> v<sub>j</sub>(x)w<sub>j</sub>)(φ<sub>k</sub>, τ) = Σ<sub>j</sub> φ<sub>k</sub>(v<sub>j</sub>) τ(w<sub>j</sub>) = τ(w<sub>k</sub>).", t => {
      t.to(L, { e: 1 }, { dur: 1.2 });
      F.say(t, n, "If w_{k} ≠ 0, 3.4 would give τ ∈ W′ with τ(w_{k}) = 1 ≠ 0; hence w_{1} = ⋯ = w_{m} = 0.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 9D.4-9D.7
  (function () {
    const id = 's-9d4-9d7-tensor-rank-and-matrix-strata';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Exercises 9D.4-9D.7: pure tensors as rank-1 matrices, two-term sums as rank-2 matrices');
    // 9D.4: the plane of diagonal matrices diag(x, y) in F^{2,2}; pure tensors there satisfy xy = 0.
    const PD = plane({ x: 40, y: 76, w: 234, h: 210, xr: [-0.6, 1.8], yr: [-0.6, 1.8] });
    // 9D.5: v = (2, 1), w = (1, -1, 2); columns w_k v = (2, 1), (-2, -1), (4, 2).
    const P5 = plane({ x: 318, y: 190, w: 308, h: 196, xr: [-3, 5], yr: [-1.6, 2.6] });
    // 9D.6: v_1 = (1, 0, 1), v_2 = (0, 1, 1), w_1 = (1, 2, -1, 0), w_2 = (1, -1, 0, 2).
    const Q6 = proj3(480, 350, 36);
    const Q7 = proj3(852, 372, 42);
    const L = F.layer(s, (ctx, p) => {
      // ---- 9D.4
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 270, 422, { title: '9D.4  the diagonal slice of F^{2,2}', color: K.bad });
        PD.draw(ctx);
        clipP(ctx, PD, () => {
          seg(ctx, PD.x, PD.Y(0), PD.x + PD.w, PD.Y(0), K.U, { width: 3.4 });
          seg(ctx, PD.X(0), PD.y, PD.X(0), PD.y + PD.h, K.U, { width: 3.4 });
        });
        tx(ctx, 'pure tensors: xy = 0', PD.X(0) + 8, PD.y + 12, { size: 13.5, color: K.U, align: 'left' });
        const u = 0.25 + 0.75 * p.sumA;
        seg(ctx, PD.X(1), PD.Y(0), PD.X(1), PD.Y(1), C.GREY_B, { width: 1.3, dash: [4, 4] });
        seg(ctx, PD.X(0), PD.Y(1), PD.X(1), PD.Y(1), C.GREY_B, { width: 1.3, dash: [4, 4] });
        pv(ctx, PD, [0, 0], [1, 0], K.v, { width: 3 });
        pv(ctx, PD, [0, 0], [0, 1], K.v, { width: 3 });
        tx(ctx, 'e_{1}⊗f_{1}', PD.X(1), PD.Y(0) + 16, { size: 14, color: K.v });
        tx(ctx, 'e_{2}⊗f_{2}', PD.X(0) - 6, PD.Y(1) - 14, { size: 14, color: K.v, align: 'right' });
        pv(ctx, PD, [0, 0], [1, 1], K.bad, { width: 3, u });
        fade(ctx, p.sumA, () => {
          dot(ctx, PD.X(1), PD.Y(1), K.bad, 5);
          tx(ctx, 'I = sum', PD.X(1) + 10, PD.Y(1) - 12, { size: 14, color: K.bad, align: 'left' });
          tx(ctx, 'xy = 1 ≠ 0', PD.X(1) + 10, PD.Y(1) + 10, { size: 13.5, color: K.bad, align: 'left' });
        });
        tx(ctx, 'x', PD.x + PD.w - 4, PD.Y(0) + 14, { size: 13, color: C.GREY_B });
        tx(ctx, 'y', PD.X(0) - 10, PD.y + 10, { size: 13, color: C.GREY_B });
        tx(ctx, 'if v ⊗ w = sum:', 40, 306, { size: 14, color: C.GREY_A, align: 'left' });
        matrix(ctx, 44, 320, [['a_{1}b_{1}', 'a_{1}b_{2}'], ['a_{2}b_{1}', 'a_{2}b_{2}']],
          { cw: 60, ch: 28, size: 14.5, color: (r, c) => (r === c ? K.v : K.bad), bg: (r, c) => (r === 0 && c === 1 ? K.bad : null) });
        tx(ctx, '=', 178, 348, { size: 16, color: C.GREY_A });
        matrix(ctx, 196, 320, [['1', '0'], ['0', '1']], { cw: 32, ch: 28, size: 15, color: (r, c) => (r === c ? K.v : K.bad) });
        tx(ctx, 'a_{1}b_{1} = 1 and a_{2}b_{2} = 1 give a_{1}, b_{2} ≠ 0,', 157, 396, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'so a_{1}b_{2} ≠ 0, yet it must be 0', 157, 420, { size: 14, color: K.bad });
        tx(ctx, '{v ⊗ w} is not closed under +', 157, 450, { size: 14.5, color: K.bad, bold: true });
      });
      // ---- 9D.5 and 9D.6
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 302, 50, 340, 422, { title: '9D.5-9D.6  tensors in F^{m} and F^{n} as matrices', color: K.T });
        fade(ctx, 1 - p.q, () => {
          tx(ctx, 'v = (2, 1),   w = (1, -1, 2)', 472, 84, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'v ⊗ w ↔ [v_{j}w_{k}] =', 470, 128, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 482, 100, [['2', '-2', '4'], ['1', '-1', '2']], { cw: 40, ch: 28, size: 15, color: (r, c) => [K.v, K.v, K.v][c] });
          tx(ctx, 'column k = w_{k} v', 542, 172, { size: 13.5, color: C.GREY_B });
          P5.draw(ctx);
          dline(ctx, P5, [0, 0], [2, 1], K.U, { width: 2 });
          tx(ctx, 'span(v)', P5.X(4.6), P5.Y(1.9) - 12, { size: 13.5, color: K.U });
          const u = 0.25 + 0.75 * p.c5;
          [[4, 2], [2, 1], [-2, -1]].forEach(c => pv(ctx, P5, [0, 0], c, K.v, { width: 3, u }));
          fade(ctx, p.c5, () => {
            tx(ctx, 'w_{3}v', P5.X(4) + 4, P5.Y(2) + 16, { size: 14, color: K.v });
            tx(ctx, 'w_{1}v = v', P5.X(2) + 10, P5.Y(1) + 16, { size: 14, color: K.v });
            tx(ctx, 'w_{2}v', P5.X(-2) - 2, P5.Y(-1) + 16, { size: 14, color: K.v });
          });
          tx(ctx, 'all columns in span(v):  rank A ≤ 1', 472, 412, { size: 14.5, color: K.s, bold: true });
          tx(ctx, 'rank A ≤ 1: a nonzero column v gives A = v ⊗ w', 472, 438, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'and A = 0 is 0 ⊗ 0', 472, 458, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, p.q, () => {
          tx(ctx, 'v_{1} = (1, 0, 1),  v_{2} = (0, 1, 1)', 472, 82, { size: 14, color: K.v });
          tx(ctx, 'w_{1} = (1, 2, -1, 0),  w_{2} = (1, -1, 0, 2)', 472, 102, { size: 14, color: K.w });
          tx(ctx, 'A =', 456 - 72 - 8, 152, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 456 - 72, 116, [['1', '2', '-1', '0'], ['1', '-1', '0', '2'], ['2', '1', '-1', '2']], { cw: 36, ch: 24, size: 14.5, color: () => K.v });
          tx(ctx, '= v_{1}⊗w_{1} + v_{2}⊗w_{2}:  each column lies in span(v_{1}, v_{2})', 472, 206, { size: 13.5, color: C.GREY_A });
          const s0 = -1.2, s1 = 2.2;
          const Pt = (a, b) => Q6(a, b, a + b);
          poly(ctx, [Pt(s0, s0), Pt(s1, s0), Pt(s1, s1), Pt(s0, s1)], K.U, { fa: 0.14, width: 1.2 });
          axes3(ctx, Q6, [1.6, 2.4, 2.6], { color: C.GREY_D, neg: 1.2 });
          const O = Q6(0, 0, 0);
          const [a1, b1] = Pt(1, 0), [a2, b2] = Pt(0, 1);
          vec(ctx, O[0], O[1], a1, b1, K.v, { width: 2.4, dash: [4, 3] });
          vec(ctx, O[0], O[1], a2, b2, K.v, { width: 2.4, dash: [4, 3] });
          tx(ctx, 'v_{1}', a1 - 14, b1 - 4, { size: 14, color: K.v });
          tx(ctx, 'v_{2}', a2 + 16, b2 + 6, { size: 14, color: K.v });
          const cf = [[1, 1], [2, -1], [-1, 0], [0, 2]], u = p.c6;
          cf.forEach(([a, b], k) => {
            const [x, y] = Pt(a, b);
            vec(ctx, O[0], O[1], x, y, K.T, { width: 2.8, u });
            if (u > 0.9) tx(ctx, `col ${k + 1}`, x + [16, -6, -8, 14][k], y + [-4, 14, 14, -8][k], { size: 13.5, color: K.T, align: ['left', 'right', 'right', 'left'][k] });
          });
          tx(ctx, 'span(v_{1}, v_{2})', 556, 394, { size: 13.5, color: K.U, align: 'left' });
          tx(ctx, 'col k = (w_{1})_{k} v_{1} + (w_{2})_{k} v_{2}:  rank A ≤ 2', 472, 454, { size: 13.5, color: K.s, bold: true });
        });
      });
      // ---- 9D.7
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 652, 50, 286, 422, { title: '9D.7  dim V, dim W ≥ 3', color: K.s });
        tx(ctx, 'Ψ(Σ c_{j,k} e_{j}⊗f_{k}) = [c_{j,k}]', 795, 84, { size: 14, color: K.T });
        const cx = 790, cy = 184;
        blob(ctx, cx, cy, 134, 74, C.GREY_B, { fillAlpha: 0.04 });
        blob(ctx, cx - 30, cy + 4, 98, 58, K.U, { fillAlpha: 0.08 });
        blob(ctx, cx - 62, cy + 6, 46, 38, K.v, { fillAlpha: 0.14 });
        tx(ctx, 'F^{m,n}', cx + 100, cy - 44, { size: 14, color: C.GREY_B });
        tx(ctx, 'rank ≤ 2', cx + 22, cy - 30, { size: 13.5, color: K.U });
        tx(ctx, 'rank ≤ 1', cx - 62, cy - 10, { size: 13, color: K.v });
        dot(ctx, cx - 62, cy + 18, K.v, 4); tx(ctx, 'Ψ(v⊗w)', cx - 62, cy + 30, { size: 13, color: K.v });
        dot(ctx, cx + 22, cy + 18, K.U, 4); tx(ctx, 'two-term sums', cx + 22, cy + 32, { size: 13, color: K.U });
        fade(ctx, p.t7, () => {
          dot(ctx, cx + 92, cy + 12, K.hi, 5.5);
          tx(ctx, 'Ψ(T)', cx + 92, cy + 30, { size: 14, color: K.hi, bold: true });
        });
        seg(ctx, 664, 272, 926, 272, C.GREY_D, { width: 1 });
        fade(ctx, 0.3 + 0.7 * p.t7, () => {
          tx(ctx, 'T = e_{1}⊗f_{1} + e_{2}⊗f_{2} + e_{3}⊗f_{3}', 795, 292, { size: 14, color: K.hi });
          tx(ctx, 'Ψ(T) =', 712, 350, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 720, 312, [['1', '0', '0'], ['0', '1', '0'], ['0', '0', '1']], { cw: 26, ch: 25, size: 15, color: (r, c) => (r === c ? K.s : C.GREY_C) });
          tx(ctx, 'zeros elsewhere', 718, 404, { size: 13, color: C.GREY_B });
          axes3(ctx, Q7, [1.3, 1.6, 1.5], { color: C.GREY_D, neg: 0.3 });
          poly(ctx, [Q7(0, 0, 0), Q7(1.2, 0, 0), Q7(1.2, 1.5, 0), Q7(0, 1.5, 0)], K.U, { fa: 0.16, width: 1 });
          const O = Q7(0, 0, 0);
          [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((e, i) => {
            const [x, y] = Q7(...e); vec(ctx, O[0], O[1], x, y, i === 2 ? K.hi : K.v, { width: 3 });
            tx(ctx, `e_{${i + 1}}`, x + [-12, 6, 14][i], y + [10, -12, 0][i], { size: 14, color: i === 2 ? K.hi : K.v });
          });
          tx(ctx, 'no plane holds e_{1}, e_{2}, e_{3}', 795, 432, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'rank Ψ(T) = 3 > 2', 795, 456, { size: 15, color: K.bad, bold: true });
        });
      });
    }, { a: 1, b: 0, c: 0, q: 0, sumA: 0, c5: 0, c6: 0, t7: 0 });
    const n = F.note(s, 'If e_{1}(x)f_{1} + e_{2}(x)f_{2} = v(x)w = Σ_{j,k} a_{j} b_{k} (e_{j}(x)f_{k}), then a_{1} b_{1} = a_{2} b_{2} = 1 yet a_{1} b_{2} = 0, impossible.');
    s.step('9D.4 Pick bases e<sub>1</sub>, …, e<sub>m</sub> of V (m ≥ 2) and f<sub>1</sub>, …, f<sub>n</sub> of W (n ≥ 2): e<sub>1</sub>(x)f<sub>1</sub> and e<sub>2</sub>(x)f<sub>2</sub> are both pure tensors.', t => {
      t.to(L, { sumA: 1 }, { dur: 1.2 });
      F.say(t, n, 'If e_{1}(x)f_{1} + e_{2}(x)f_{2} = v(x)w = Σ_{j,k} a_{j} b_{k} (e_{j}(x)f_{k}), then a_{1} b_{1} = a_{2} b_{2} = 1 yet a_{1} b_{2} = 0, impossible.');
    });
    s.step('9D.5 Under 9.76, v(x)w ↔ A = [v<sub>j</sub> w<sub>k</sub>]: k-th column of A is w<sub>k</sub> v in span(v), so col-rank A ≤ 1.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { c5: 1 }, { dur: 1.2 });
      F.say(t, n, 'Conversely, if rank A ≤ 1: if A = 0, A = 0(x)0; if A ≠ 0, pick a nonzero column v, so column k is w_{k} v and A ↔ v(x)w.');
    });
    s.step('9D.6 Analogous description of rank ≤ 2: {v<sub>1</sub>(x)w<sub>1</sub> + v<sub>2</sub>(x)w<sub>2</sub> : v<sub>1</sub>, v<sub>2</sub> ∈ F<sup>m</sup> and w<sub>1</sub>, w<sub>2</sub> ∈ F<sup>n</sup>} = {A ∈ F<sup>m,n</sup> : rank A ≤ 2}.', t => {
      t.to(L, { q: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { c6: 1 }, { dur: 1.2 });
      F.say(t, n, 'Columns of v_{1}(x)w_{1} + v_{2}(x)w_{2} are (w_{1})_{k} v_{1} + (w_{2})_{k} v_{2} ∈ span(v_{1}, v_{2}), so the rank is at most 2.');
    });
    s.step('9D.7 Suppose m = dim V ≥ 3 and n = dim W ≥ 3; fix bases e<sub>1</sub>, …, e<sub>m</sub> of V and f<sub>1</sub>, …, f<sub>n</sub> of W:', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      F.say(t, n, 'Coordinate isomorphism Ψ(sum c_{j,k} e_{j}(x)f_{k}) = [c_{j,k}] : V(x)W → F^{m,n} sends each v(x)w to a matrix of rank ≤ 1.');
    });
    s.step('9D.7 Consider T = e<sub>1</sub>(x)f<sub>1</sub> + e<sub>2</sub>(x)f<sub>2</sub> + e<sub>3</sub>(x)f<sub>3</sub> in V(x)W: Ψ(T) has independent columns e<sub>1</sub>, e<sub>2</sub>, e<sub>3</sub>, so rank Ψ(T) = 3 &gt; 2.', t => {
      t.to(L, { t7: 1 }, { dur: 1.2 });
      F.say(t, n, 'Thus T cannot be written as v_{1}(x)w_{1} + v_{2}(x)w_{2}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 9D.8-9D.9
  (function () {
    const id = 's-9d8-9d9-universal-property-and-s-tensor-t';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Exercises 9D.8-9D.9: the Universal Property 9.79(a) at work, and tensor products of operators');
    // 9D.8 example: V = W = R^2, U = R, Gamma(v, w) = det[v w]; the pairs below have sum v_k (x) w_k = 0.
    const VK = [[1, 0], [0, 1], [1, 1]], WK = [[1, 2], [1, 2], [-1, -2]];
    const DET = VK.map((v, k) => v[0] * WK[k][1] - v[1] * WK[k][0]); // 2, -1, -1
    const PK = [0, 1, 2].map(k => plane({ x: 34 + 140 * k, y: 262, w: 134, h: 124, xr: [-1.3, 1.9], yr: [-2.3, 2.3] }));
    const NL = { x0: 64, x1: 274, a: -1.5, b: 2.5 }, NX = v => NL.x0 + (v - NL.a) / (NL.b - NL.a) * (NL.x1 - NL.x0);
    // 9D.9 bilinearity picture: S = [[1, 1], [0, 1]], v_1 = (1, 0), v_2 = (0, 1), a = 1.5, b = 1.
    const SS = [[1, 1], [0, 1]];
    const PA = plane({ x: 486, y: 230, w: 150, h: 120, xr: [-0.4, 2.8], yr: [-0.4, 1.5] });
    const PB = plane({ x: 708, y: 230, w: 210, h: 120, xr: [-0.4, 2.8], yr: [-0.4, 1.5] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 9D.8
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 440, 422, { title: '9D.8  a vanishing sum seen by any bilinear Γ', color: K.v });
        const A = [92, 98], B = [392, 98], U = [242, 196];
        tx(ctx, 'V × W', ...A, { size: 16, color: K.v }); tx(ctx, 'V ⊗ W', ...B, { size: 16, color: K.U }); tx(ctx, 'U', ...U, { size: 16, color: K.w });
        link(ctx, A[0] + 30, A[1], B[0] - 32, B[1], C.GREY_A, { label: '(v, w) ↦ v ⊗ w', g1: 4, g2: 4 });
        link(ctx, A[0] + 10, A[1] + 12, U[0] - 10, U[1] - 8, K.T, { label: 'Γ bilinear', lx: -48, ly: 6 });
        link(ctx, B[0] - 10, B[1] + 12, U[0] + 10, U[1] - 8, K.T, { label: 'Γ̂ linear', lx: 46, ly: 6, dash: [6, 4], u: 0.3 + 0.7 * p.hat });
        txh(ctx, 'Γ̂(v ⊗ w) = Γ(v, w)', 242, 140, { size: 14, color: K.T });
        tx(ctx, 'example: V = W = R^{2}, U = R, Γ(v, w) = det[v w]', 242, 222, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'v_{1}⊗w_{1} + v_{2}⊗w_{2} + v_{3}⊗w_{3} = (e_{1} + e_{2} - v_{3}) ⊗ (1, 2) = 0', 242, 244, { size: 13, color: K.U });
        PK.forEach((P, k) => {
          P.draw(ctx);
          const v = VK[k], w = WK[k], col = DET[k] > 0 ? K.s : K.bad;
          poly(ctx, [[P.X(0), P.Y(0)], [P.X(v[0]), P.Y(v[1])], [P.X(v[0] + w[0]), P.Y(v[1] + w[1])], [P.X(w[0]), P.Y(w[1])]], col, { fa: 0.25, width: 1.2 });
          pv(ctx, P, [0, 0], v, K.v, { width: 2.6, head: 8 });
          pv(ctx, P, [0, 0], w, K.w, { width: 2.6, head: 8 });
          tx(ctx, `v_{${k + 1}}`, P.X(v[0]) + (k === 1 ? -12 : 8), P.Y(v[1]) + (k === 1 ? -2 : 12), { size: 13.5, color: K.v });
          tx(ctx, `w_{${k + 1}}`, P.X(w[0]) + (k === 2 ? -14 : 12), P.Y(w[1]) + (k === 2 ? 4 : -2), { size: 13.5, color: K.w });
          tx(ctx, `Γ(v_{${k + 1}}, w_{${k + 1}}) = ${DET[k]}`, P.x + P.w / 2, 402, { size: 14, color: col });
        });
        // step 2: the signed areas add up to 0 on a number line
        fade(ctx, 0.3 + 0.7 * p.sm, () => {
          seg(ctx, NL.x0 - 6, 440, NL.x1 + 6, 440, C.GREY_C, { width: 1.3 });
          for (let v = -1; v <= 2; v++) { seg(ctx, NX(v), 435, NX(v), 445, C.GREY_C, { width: 1.2 }); tx(ctx, String(v), NX(v), 458, { size: 13, color: C.GREY_B }); }
          let at = 0;
          DET.forEach((d, k) => {
            const u = Math.max(0, Math.min(1, p.sm * 3 - k)), yy = 428 - 8 * k;
            if (u > 0) vec(ctx, NX(at), yy, NX(at + d), yy, d > 0 ? K.s : K.bad, { width: 2.6, head: 8, u });
            at += d;
          });
          txh(ctx, '2 - 1 - 1 = 0 = Γ̂(0)', 370, 440, { size: 15, color: K.s, bold: true });
        });
      });
      // ---- 9D.9
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 472, 50, 466, 422, { title: '9D.9  a bilinear Γ that builds an operator', color: K.s });
        const A = [548, 98], B = [862, 98], U = [705, 196];
        tx(ctx, 'V × W', ...A, { size: 16, color: K.v }); tx(ctx, 'V ⊗ W', ...B, { size: 16, color: K.U }); tx(ctx, 'V ⊗ W', ...U, { size: 16, color: K.U });
        link(ctx, A[0] + 30, A[1], B[0] - 32, B[1], C.GREY_A, { label: '(v, w) ↦ v ⊗ w', g1: 4, g2: 4 });
        link(ctx, A[0] + 10, A[1] + 12, U[0] - 30, U[1] - 8, K.T, {});
        tx(ctx, 'Γ: (v, w) ↦ Sv ⊗ Tw', 484, 170, { size: 14, color: K.T, align: 'left' });
        fade(ctx, 0.25 + 0.75 * p.hat9, () => {
          link(ctx, B[0] - 10, B[1] + 12, U[0] + 30, U[1] - 8, K.T, { label: 'Γ̂ =: S ⊗ T', lx: 46, ly: 4, dash: [6, 4], u: 0.3 + 0.7 * p.hat9 });
          tx(ctx, '(S ⊗ T)(v ⊗ w) = Sv ⊗ Tw', 705, 140, { size: 14, color: K.T });
        });
        // step 3: S keeps linear combinations, so Gamma is linear in slot 1
        fade(ctx, 0.3 + 0.7 * p.lin, () => {
          const a = 1.5, b = 1, c = [a, b], Sc = mul(SS, c), S1 = mul(SS, [1, 0]), S2 = mul(SS, [0, 1]);
          PA.draw(ctx); PB.draw(ctx);
          tx(ctx, 'V', PA.x + 8, PA.y + 8, { size: 13.5, color: C.GREY_B, align: 'left' });
          tx(ctx, 'V', PB.x + 8, PB.y + 8, { size: 13.5, color: C.GREY_B, align: 'left' });
          seg(ctx, PA.X(a), PA.Y(0), PA.X(a), PA.Y(b), C.GREY_B, { width: 1.2, dash: [4, 4] });
          seg(ctx, PA.X(0), PA.Y(b), PA.X(a), PA.Y(b), C.GREY_B, { width: 1.2, dash: [4, 4] });
          pv(ctx, PA, [0, 0], [1, 0], K.v, { width: 2.6, head: 8 }); pv(ctx, PA, [0, 0], [0, 1], K.v, { width: 2.6, head: 8 });
          pv(ctx, PA, [0, 0], c, K.hi, { width: 2.8 });
          tx(ctx, 'v_{1}', PA.X(1), PA.Y(0) + 13, { size: 13.5, color: K.v });
          tx(ctx, 'v_{2}', PA.X(0) - 13, PA.Y(1), { size: 13.5, color: K.v });
          tx(ctx, 'av_{1} + bv_{2}', PA.X(a) + 4, PA.Y(b) - 12, { size: 13.5, color: K.hi, align: 'left' });
          bow(ctx, 640, 270, 704, 270, K.T, { bend: -18, label: 'S' });
          const S1a = [a * S1[0], a * S1[1]];
          seg(ctx, PB.X(S1a[0]), PB.Y(S1a[1]), PB.X(Sc[0]), PB.Y(Sc[1]), C.GREY_B, { width: 1.2, dash: [4, 4] });
          seg(ctx, PB.X(S2[0]), PB.Y(S2[1]), PB.X(Sc[0]), PB.Y(Sc[1]), C.GREY_B, { width: 1.2, dash: [4, 4] });
          pv(ctx, PB, [0, 0], S1, K.w, { width: 2.6, head: 8 }); pv(ctx, PB, [0, 0], S2, K.w, { width: 2.6, head: 8 });
          pv(ctx, PB, [0, 0], Sc, K.hi, { width: 2.8 });
          tx(ctx, 'Sv_{1}', PB.X(S1[0]), PB.Y(S1[1]) + 13, { size: 13.5, color: K.w });
          tx(ctx, 'Sv_{2}', PB.X(S2[0]) - 6, PB.Y(S2[1]) - 12, { size: 13.5, color: K.w });
          tx(ctx, 'aSv_{1} + bSv_{2}', PB.X(Sc[0]) - 4, PB.Y(Sc[1]) - 12, { size: 13.5, color: K.hi, align: 'right' });
          tx(ctx, 'S(av_{1} + bv_{2}) ⊗ Tw = a(Sv_{1} ⊗ Tw) + b(Sv_{2} ⊗ Tw)', 705, 370, { size: 14, color: C.GREY_A });
          tx(ctx, 'S linear, ⊗ bilinear (9.73); slot 2 uses T the same way', 705, 392, { size: 13, color: C.GREY_B });
        });
        // step 5: composition on a pure tensor
        fade(ctx, p.comp, () => {
          const y = 424, X1 = 524, X2 = 694, X3 = 864;
          tx(ctx, 'v ⊗ w', X1, y, { size: 15, color: K.U });
          tx(ctx, 'S_{2}v ⊗ T_{2}w', X2, y, { size: 15, color: K.U });
          tx(ctx, 'S_{1}S_{2}v ⊗ T_{1}T_{2}w', X3, y, { size: 15, color: K.U });
          link(ctx, X1 + 26, y, X2 - 52, y, K.T, { label: 'S_{2} ⊗ T_{2}', g1: 2, g2: 2 });
          link(ctx, X2 + 52, y, X3 - 72, y, K.T, { label: 'S_{1} ⊗ T_{1}', g1: 2, g2: 2 });
          bow(ctx, X1, y + 12, X3 - 10, y + 14, K.s, { bend: 16, width: 1.8 });
          tx(ctx, 'S_{1}S_{2} ⊗ T_{1}T_{2}', X2, y + 40, { size: 14, color: K.s, bold: true });
        });
      });
    }, { a: 1, b: 0, hat: 0, sm: 0, hat9: 0, lin: 0, comp: 0 });
    const n = F.note(s, 'Apply Γ̂ to the assumed identity v_{1} ⊗ w_{1} + ⋯ + v_{m} ⊗ w_{m} = 0 in V ⊗ W.');
    s.step('9D.8 Given bilinear map Γ : V × W → U, Theorem 9.79(a) provides a unique linear map Γ̂ : V ⊗ W → U with Γ̂(v ⊗ w) = Γ(v, w).', t => {
      t.to(L, { hat: 1 }, { dur: 1.2 });
      F.say(t, n, 'Apply Γ̂ to the assumed identity v_{1} ⊗ w_{1} + ⋯ + v_{m} ⊗ w_{m} = 0 in V ⊗ W.');
    });
    s.step('9D.8 By linearity of Γ̂ and Γ̂(0) = 0 (3.11):', t => {
      t.to(L, { sm: 1 }, { dur: 2, ease: 'linear' });
      F.say(t, n, 'Γ(v_{1}, w_{1}) + ⋯ + Γ(v_{m}, w_{m}) = Γ̂(v_{1}(x)w_{1}) + ⋯ + Γ̂(v_{m}(x)w_{m}) = Γ̂(0) = 0.');
    });
    s.step('9D.9 Let S ∈ L(V) and T ∈ L(W); define Γ : V × W → V ⊗ W by Γ(v, w) = Sv ⊗ Tw.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { lin: 1 }, { dur: 1 });
      F.say(t, n, 'Check Γ is a bilinear map (Def 9.77): S(a v_{1} + b v_{2}) ⊗ Tw = a(Sv_{1} ⊗ Tw) + b(Sv_{2} ⊗ Tw), and likewise in slot 2.');
    });
    s.step('9D.9 Apply Theorem 9.79(a) with target space U = V ⊗ W to the bilinear map Γ:', t => {
      t.to(L, { hat9: 1 }, { dur: 1.2 });
      F.say(t, n, 'There exists a unique linear map Γ̂ ∈ L(V ⊗ W) (denoted S ⊗ T) with (S ⊗ T)(v ⊗ w) = Sv ⊗ Tw.');
    });
    s.step('Key composition rule for 9D.10: for S<sub>1</sub>, S<sub>2</sub> ∈ L(V) and T<sub>1</sub>, T<sub>2</sub> ∈ L(W), checking on pure tensors gives:', t => {
      t.to(L, { comp: 1 }, { dur: 1.2 });
      F.say(t, n, '(S_{1} ⊗ T_{1})(S_{2} ⊗ T_{2})(v ⊗ w) = (S_{1} S_{2} v) ⊗ (T_{1} T_{2} w) ⇒ (S_{1} ⊗ T_{1})(S_{2} ⊗ T_{2}) = S_{1} S_{2} ⊗ T_{1} T_{2}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 9D.10-9D.11
  (function () {
    const id = 's-9d10-9d11-inverse-and-adjoint-of-s-tensor-t';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Exercises 9D.10-9D.11: inverse and adjoint of a tensor product of operators, via Kronecker matrices');
    // S = [[1, 2], [1, 3]] (det 1, S^{-1} = [[3, -2], [-1, 1]]), T = [[1, 1], [0, 1]] (det 1, T^{-1} = [[1, -1], [0, 1]]).
    const S = [[1, 2], [1, 3]], T = [[1, 1], [0, 1]], Si = [[3, -2], [-1, 1]], Ti = [[1, -1], [0, 1]];
    const kron = (A, B) => [0, 1, 2, 3].map(r => [0, 1, 2, 3].map(c => A[r >> 1][c >> 1] * B[r & 1][c & 1]));
    const tr = A => A[0].map((_, c) => A.map(r => r[c]));
    const KST = kron(S, T), KI = kron(Si, Ti), KSTt = tr(KST);
    const PV = plane({ x: 30, y: 88, w: 150, h: 156, xr: [-0.5, 3.4], yr: [-0.5, 4.6] });
    const PW = plane({ x: 186, y: 88, w: 128, h: 156, xr: [-0.5, 2.5], yr: [-0.5, 2.2] });
    // 9D.10 (=>): singular S_0 = [[1, 2], [1/2, 1]], null S_0 = span(2, -1), range S_0 = span(1, 1/2).
    const S0 = [[1, 2], [0.5, 1]];
    const PN = plane({ x: 344, y: 80, w: 246, h: 186, xr: [-0.6, 3.4], yr: [-1.5, 1.8] });
    const blockCol = [[K.v, K.w], [K.U, K.p]];
    const L = F.layer(s, (ctx, p) => {
      // ---- 9D.10 (<=)
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 300, 422, { title: '9D.10 (⇐)  S, T invertible', color: K.v });
        const sq = [[0, 0], [1, 0], [1, 1], [0, 1]];
        [[PV, S, [3, 4], 'S', 'v'], [PW, T, [2, 1], 'T', 'w']].forEach(([P, M, x, nm, vn]) => {
          P.draw(ctx);
          poly(ctx, sq.map(q => [P.X(q[0]), P.Y(q[1])]), C.GREY_B, { fa: 0.1, width: 1 });
          poly(ctx, sq.map(q => mul(M, q)).map(q => [P.X(q[0]), P.Y(q[1])]), K.T, { fa: 0.14, width: 1.4 });
          const xi = nm === 'S' ? mul(Si, x) : mul(Ti, x);
          pv(ctx, P, [0, 0], x, nm === 'S' ? K.v : K.w, { width: 2.8 });
          pv(ctx, P, [0, 0], xi, C.GREY_A, { width: 2.2, dash: [4, 3], head: 8 });
          tx(ctx, vn, P.X(x[0]) + 10, P.Y(x[1]) - 4, { size: 15, color: nm === 'S' ? K.v : K.w, align: 'left' });
          if (nm === 'S') tx(ctx, `${nm}^{-1}${vn}`, P.X(xi[0]) + 6, P.Y(xi[1]) + 14, { size: 13.5, color: C.GREY_A, align: 'left' });
          else tx(ctx, `${nm}^{-1}${vn}`, P.X(xi[0]) - 4, P.Y(xi[1]) - 12, { size: 13.5, color: C.GREY_A, align: 'right' });
          F.bow(ctx, P.X(xi[0]) + 4, P.Y(xi[1]) - 6, P.X(x[0]) - 6, P.Y(x[1]) + 8, K.T, { bend: 14, width: 1.8, head: 8 });
          tx(ctx, `${nm}: det ${nm} = 1`, P.x + P.w / 2, P.y + P.h + 14, { size: 13.5, color: K.T });
        });
        tx(ctx, 'M(S ⊗ T)', 94, 278, { size: 14, color: K.T });
        tx(ctx, 'M(S^{-1} ⊗ T^{-1})', 240, 278, { size: 14, color: K.T });
        matrix(ctx, 34, 292, KST.map(r => r.map(String)), { cw: 30, ch: 21, size: 13.5, color: () => K.T });
        tx(ctx, '·', 167, 334, { size: 20, color: C.GREY_A });
        matrix(ctx, 180, 292, KI.map(r => r.map(String)), { cw: 30, ch: 21, size: 13.5, color: () => K.T });
        fade(ctx, 0.3 + 0.7 * p.k2, () => {
          tx(ctx, '= I_{4}:  the product checks on every e_{j}⊗f_{k}', 168, 396, { size: 13.5, color: K.s });
          tx(ctx, 'pure tensors span V ⊗ W, so', 168, 420, { size: 13.5, color: C.GREY_A });
          tx(ctx, '(S ⊗ T)^{-1} = S^{-1} ⊗ T^{-1}', 168, 448, { size: 16, color: K.s, bold: true });
        });
      });
      // ---- 9D.10 (=>)
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 332, 50, 270, 422, { title: '9D.10 (⇒)  S not invertible', color: K.bad });
        PN.draw(ctx);
        const g = p.col, M = [[1, 2 * g], [0.5 * g, 1 - 0 * g]];
        // morph the identity into S_0 = [[1, 2], [1/2, 1]]
        const Mg = [[1, 2 * g], [0.5 * g, 1]];
        const sq = [[0, 0], [1, 0], [1, 1], [0, 1]];
        dline(ctx, PN, [0, 0], [2, -1], K.bad, { width: 2 });
        dline(ctx, PN, [0, 0], [1, 0.5], K.T, { width: 1.3, dash: [5, 4] });
        tx(ctx, 'null S', PN.X(3.35), PN.Y(-1.12), { size: 13.5, color: K.bad, align: 'right' });
        tx(ctx, 'range S', PN.X(3.3), PN.Y(1.65) + 18, { size: 13.5, color: K.T, align: 'right' });
        poly(ctx, sq.map(q => mul(Mg, q)).map(q => [PN.X(q[0]), PN.Y(q[1])]), K.T, { fa: 0.18, width: 1.4 });
        const v = [2, -1], Sv = mul(Mg, v);
        pv(ctx, PN, [0, 0], v, K.bad, { width: 3 });
        tx(ctx, 'v', PN.X(2) + 10, PN.Y(-1) + 4, { size: 15, color: K.bad, align: 'left' });
        if (Math.hypot(...Sv) > 0.05) pv(ctx, PN, [0, 0], Sv, K.hi, { width: 2.4, dash: [4, 3], head: 8 });
        dot(ctx, PN.X(Sv[0]), PN.Y(Sv[1]), K.hi, 4.5);
        tx(ctx, g > 0.98 ? 'Sv = 0' : 'Sv', PN.X(Sv[0]) - 6, PN.Y(Sv[1]) - 14, { size: 14, color: K.hi, align: 'right' });
        void M;
        tx(ctx, 'S =', 386, 300, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 394, 284, [['1', '2'], ['1/2', '1']], { cw: 36, ch: 22, size: 14, color: () => K.T });
        tx(ctx, 'det S = 0', 528, 300, { size: 14.5, color: K.bad });
        tx(ctx, 'v = (2, -1),  w = (1, 1),  Tw = (2, 1)', 467, 344, { size: 13.5, color: C.GREY_A });
        fade(ctx, 0.3 + 0.7 * p.col, () => {
          tx(ctx, 'v ⊗ w ≠ 0  (Ex 9D.1)', 467, 370, { size: 14, color: K.v });
          tx(ctx, '(S ⊗ T)(v ⊗ w) = Sv ⊗ Tw = 0 ⊗ Tw = 0', 467, 396, { size: 13.5, color: K.bad });
          tx(ctx, 'null(S ⊗ T) ≠ {0}', 467, 424, { size: 15, color: K.bad, bold: true });
          tx(ctx, 'so S ⊗ T is not invertible', 467, 450, { size: 14, color: C.GREY_A });
        });
      });
      // ---- 9D.11
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 612, 50, 326, 422, { title: '9D.11  adjoint, real case: S^{*} = S^{t}', color: K.s });
        tx(ctx, 'same S, T;  v = (1, 1), w = (1, -1), u = (0, 1), x = (1, 2)', 775, 92, { size: 13, color: C.GREY_A });
        fade(ctx, 0.35 + 0.65 * p.ip, () => {
          tx(ctx, '⟨Sv, u⟩ = 4 = ⟨v, S^{*}u⟩', 775, 118, { size: 15, color: K.v });
          tx(ctx, 'Sv = (3, 4),   S^{*}u = (1, 3)', 775, 139, { size: 13.5, color: C.GREY_B });
          tx(ctx, '⟨Tw, x⟩ = -2 = ⟨w, T^{*}x⟩', 775, 165, { size: 15, color: K.w });
          tx(ctx, 'Tw = (0, -1),   T^{*}x = (1, 3)', 775, 186, { size: 13.5, color: C.GREY_B });
          tx(ctx, 'both sides: 4 · (-2) = -8', 775, 212, { size: 15, color: K.s, bold: true });
        });
        seg(ctx, 624, 228, 926, 228, C.GREY_D, { width: 1 });
        fade(ctx, 0.35 + 0.65 * p.tp, () => {
          tx(ctx, 'M(S ⊗ T)', 690, 246, { size: 14, color: K.T });
          tx(ctx, 'M(S^{*} ⊗ T^{*})', 862, 246, { size: 14, color: K.T });
          const draw4 = (x0, M, colOf) => matrix(ctx, x0, 260, M.map(r => r.map(String)), {
            cw: 30, ch: 22, size: 13.5, color: () => C.WHITE, bg: (r, c) => colOf(r >> 1, c >> 1)
          });
          draw4(630, KST, (i, j) => blockCol[i][j]);
          draw4(802, KSTt, (i, j) => blockCol[j][i]);
          link(ctx, 756, 304, 798, 304, K.hi, { label: 'transpose', g1: 2, g2: 2, ls: 13 });
          tx(ctx, 'block (j, k) of M(S ⊗ T) is s_{j,k}T', 775, 368, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'its transpose has block (j, k) = s_{k,j}T^{t}', 775, 390, { size: 13.5, color: C.GREY_A });
          tx(ctx, '⟨(S ⊗ T)X, Y⟩ = ⟨X, (S^{*} ⊗ T^{*})Y⟩', 775, 420, { size: 14.5, color: C.GREY_A });
          tx(ctx, '(S ⊗ T)^{*} = S^{*} ⊗ T^{*}', 775, 450, { size: 16, color: K.s, bold: true });
        });
      });
    }, { a: 1, b: 0, c: 0, k2: 0, col: 0, ip: 0, tp: 0 });
    const n = F.note(s, '');
    s.step('9D.10 (⇐) Suppose S ∈ L(V) and T ∈ L(W) are both invertible: on every pure tensor v ⊗ w, (S ⊗ T)(S<sup>−1</sup> ⊗ T<sup>−1</sup>)(v ⊗ w) = (S S<sup>−1</sup> v) ⊗ (T T<sup>−1</sup> w) = v ⊗ w.', t => {
      F.say(t, n, '');
    });
    s.step('9D.10 (⇐) Since pure tensors span V ⊗ W (9.74b), (S ⊗ T)(S<sup>−1</sup> ⊗ T<sup>−1</sup>) = I = (S<sup>−1</sup> ⊗ T<sup>−1</sup>)(S ⊗ T).', t => {
      t.to(L, { k2: 1 }, { dur: 1.2 });
      F.say(t, n, 'Thus S ⊗ T is invertible and (S ⊗ T)^{−1} = S^{−1} ⊗ T^{−1}.');
    });
    s.step('9D.10 (⇒) Contrapositive: suppose S is not invertible (so null S ≠ {0}): pick v ≠ 0 in null S and any w ≠ 0 in W (the case of T works the same way).', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { col: 1 }, { dur: 1.6 });
      F.say(t, n, 'By Ex 9D.1, v ⊗ w ≠ 0 in V ⊗ W, yet (S ⊗ T)(v ⊗ w) = Sv ⊗ Tw = 0 ⊗ Tw = 0, so S ⊗ T is not injective.');
    });
    s.step('9D.11 Let V, W be inner product spaces; for all pure tensors v ⊗ w and u ⊗ x ∈ V ⊗ W:', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { ip: 1 }, { dur: 1 });
      F.say(t, n, '⟨(S ⊗ T)(v ⊗ w), u ⊗ x⟩ = ⟨Sv, u⟩⟨Tw, x⟩ = ⟨v, S^{∗} u⟩⟨w, T^{∗} x⟩ = ⟨v ⊗ w, (S^{∗} ⊗ T^{∗})(u ⊗ x)⟩.');
    });
    s.step('9D.11 Because {e<sub>j</sub> ⊗ f<sub>k</sub>} spans V ⊗ W, additivity and homogeneity / conjugate-homogeneity extend this to all of V ⊗ W:', t => {
      t.to(L, { tp: 1 }, { dur: 1.2 });
      F.say(t, n, '⟨(S ⊗ T)X, Y⟩ = ⟨X, (S^{∗} ⊗ T^{∗})Y⟩ for all X, Y ∈ V ⊗ W ⇒ (S ⊗ T)^{∗} = S^{∗} ⊗ T^{∗}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 9D.12-9D.13
  (function () {
    const id = 's-9d12-9d13-multifactor-inner-product-and-onb';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Exercises 9D.12-9D.13: the inner product on a tensor product of three spaces and its orthonormal bases');
    // m = 3, V_k = R^2 with ONB e^k_1, e^k_2; v_1 = (1, 2), u_1 = (2, 1); v_2 = (1, -1), u_2 = (3, 1); v_3 = (2, 1), u_3 = (1, 1).
    const VV = [[1, 2], [1, -1], [2, 1]], UU = [[2, 1], [3, 1], [1, 1]];
    const IP = VV.map((v, k) => v[0] * UU[k][0] + v[1] * UU[k][1]); // 4, 2, 3
    const J = []; for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) for (let c = 0; c < 2; c++) J.push([a, b, c]);
    const bJ = J.map(([a, b, c]) => VV[0][a] * VV[1][b] * VV[2][c]); // 2, 1, -2, -1, 4, 2, -4, -2
    const cJ = J.map(([a, b, c]) => UU[0][a] * UU[1][b] * UU[2][c]); // 6, 6, 2, 2, 3, 3, 1, 1
    const ANG = [25, 60, -35].map(d => d * Math.PI / 180); // the other ONBs f^k for 9D.13
    const PL = [0, 1, 2].map(k => plane({ x: 32, y: 74 + 134 * k, w: 118, h: 122, xr: [-1.3, 3.3], yr: [-1.5, 2.5] }));
    const Qc = proj3(472, 198, 70);
    const L = F.layer(s, (ctx, p) => {
      // ---- the three factors
      fade(ctx, 0.6 + 0.4 * Math.max(p.a, p.f), () => {
        panel(ctx, 22, 50, 290, 422, { title: 'V_{1}, V_{2}, V_{3} with ONBs', color: K.v });
        PL.forEach((P, k) => {
          P.draw(ctx);
          pv(ctx, P, [0, 0], [1, 0], K.v, { width: 2.4, head: 8 });
          pv(ctx, P, [0, 0], [0, 1], K.v, { width: 2.4, head: 8 });
          const x0 = 162, y0 = P.y + 6;
          tx(ctx, `V_{${k + 1}}:  e^{${k + 1}}_{1}, e^{${k + 1}}_{2}`, x0, y0 + 8, { size: 14, color: K.v, align: 'left' });
          fade(ctx, p.v3, () => {
            pv(ctx, P, [0, 0], VV[k], C.BLUE_D, { width: 2.4, head: 8 });
            pv(ctx, P, [0, 0], UU[k], K.w, { width: 2.4, head: 8 });
            tx(ctx, `v_{${k + 1}} = (${VV[k].join(', ')})`, x0, y0 + 34, { size: 13.5, color: C.BLUE_D, align: 'left' });
            tx(ctx, `u_{${k + 1}} = (${UU[k].join(', ')})`, x0, y0 + 54, { size: 13.5, color: K.w, align: 'left' });
            tx(ctx, `⟨v_{${k + 1}}, u_{${k + 1}}⟩ = ${IP[k]}`, x0, y0 + 78, { size: 14, color: K.s, align: 'left' });
          });
          fade(ctx, p.f, () => {
            const c = Math.cos(ANG[k]), s2 = Math.sin(ANG[k]);
            pv(ctx, P, [0, 0], [c, s2], K.U, { width: 2.4, head: 8 });
            pv(ctx, P, [0, 0], [-s2, c], K.U, { width: 2.4, head: 8 });
            tx(ctx, `f^{${k + 1}}_{1}, f^{${k + 1}}_{2}: rotated ONB`, x0, y0 + 102, { size: 13, color: K.U, align: 'left' });
          });
        });
      });
      // ---- index cube and coordinates
      fade(ctx, 0.55 + 0.45 * Math.max(p.a, p.b), () => {
        panel(ctx, 322, 50, 316, 422, { title: 'the basis E_{J} as an index cube', color: K.U });
        tx(ctx, 'E_{J} = e^{1}_{j1} ⊗ e^{2}_{j2} ⊗ e^{3}_{j3}', 480, 94, { size: 14.5, color: K.U });
        // cube edges
        J.forEach(([a, b, c]) => {
          [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach(d => {
            const t = [a + d[0], b + d[1], c + d[2]];
            if (t.some(z => z > 1)) return;
            const [x1, y1] = Qc(a, b, c), [x2, y2] = Qc(...t);
            seg(ctx, x1, y1, x2, y2, C.GREY_C, { width: 1.3 });
          });
        });
        J.forEach(([a, b, c], i) => {
          const [x, y] = Qc(a, b, c), hl = p.b > 0.5;
          const [mx, my] = Qc(0.5, 0.5, 0.5), d = Math.hypot(x - mx, y - my) || 1;
          dot(ctx, x, y, hl ? K.U : C.PURPLE, 5);
          tx(ctx, `E_{${a + 1}${b + 1}${c + 1}}`, x + (x - mx) / d * 24, y + (y - my) / d * 15, { size: 13.5, color: K.U });
          void i;
        });
        tx(ctx, 'J ∈ I = {1, 2}^{3}: 2 · 2 · 2 = 8 basis tensors (9.90)', 480, 270, { size: 13.5, color: C.GREY_A });
        fade(ctx, 0.3 + 0.7 * p.b, () => {
          const x0 = 362, cw = 31, gap = 3;
          J.forEach(([a, b, c], i) => tx(ctx, `${a + 1}${b + 1}${c + 1}`, x0 + i * (cw + gap) + cw / 2, 296, { size: 13, color: K.U }));
          tx(ctx, 'b_{J}', 348, 324, { size: 14, color: C.BLUE_D });
          tx(ctx, 'c_{J}', 348, 362, { size: 14, color: K.w });
          const show = p.v3 > 0.5;
          slots(ctx, x0, 310, bJ.map(v => (show ? String(v) : '')), { cw, ch: 28, gap, size: 14, color: C.BLUE_D });
          slots(ctx, x0, 348, cJ.map(v => (show ? String(v) : '')), { cw, ch: 28, gap, size: 14, color: K.w });
          tx(ctx, '⟨Σ b_{J}E_{J}, Σ c_{J}E_{J}⟩ := Σ_{J} b_{J} conj(c_{J})', 480, 402, { size: 14, color: K.s });
          tx(ctx, 'the dot product on F^{I} = F^{8}, read through', 480, 428, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'coordinates: all inner-product axioms hold', 480, 450, { size: 13.5, color: C.GREY_A });
        });
      });
      // ---- pure tensors, uniqueness, 9D.13
      fade(ctx, 0.5 + 0.5 * Math.max(p.v3, p.f), () => {
        panel(ctx, 648, 50, 290, 422, { title: 'pure tensors and 9D.13', color: K.s });
        fade(ctx, 0.3 + 0.7 * p.v3, () => {
          tx(ctx, 'b_{J} = a_{1,j1} a_{2,j2} a_{3,j3}', 793, 92, { size: 14, color: C.BLUE_D });
          tx(ctx, 'c_{J} = d_{1,j1} d_{2,j2} d_{3,j3}', 793, 113, { size: 14, color: K.w });
          tx(ctx, 'Σ_{J} b_{J}c_{J} = 12 + 6 - 4 - 2', 793, 140, { size: 14, color: C.GREY_A });
          tx(ctx, '+ 12 + 6 - 4 - 2 = 24', 793, 160, { size: 14, color: C.GREY_A });
          tx(ctx, '= 4 · 2 · 3 = ∏_{k} ⟨v_{k}, u_{k}⟩', 793, 186, { size: 15, color: K.s, bold: true });
        });
        seg(ctx, 660, 204, 926, 204, C.GREY_D, { width: 1 });
        fade(ctx, 0.3 + 0.7 * p.u, () => {
          tx(ctx, 'each E_{J} is itself a pure tensor,', 793, 222, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'so pure tensors span: an inner product', 793, 242, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'is fixed by its values on them (unique)', 793, 262, { size: 13.5, color: K.s });
        });
        seg(ctx, 660, 280, 926, 280, C.GREY_D, { width: 1 });
        fade(ctx, 0.25 + 0.75 * p.f, () => {
          const gx = 664, gy = 312, cs = 16;
          tx(ctx, '⟨F_{J}, F_{M}⟩ = I_{8}', gx + 4 * cs, 298, { size: 14, color: K.U });
          for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
            const on = r === c;
            box(ctx, gx + c * cs, gy + r * cs, cs - 1, cs - 1, on ? K.s : C.GREY_D, on ? 0.55 : 0.25);
            if (on) tx(ctx, '1', gx + c * cs + cs / 2, gy + r * cs + cs / 2, { size: 13, color: C.WHITE });
          }
          box(ctx, gx + 3 * cs, gy + 2 * cs, cs - 1, cs - 1, K.hi, 0, { stroke: K.hi, width: 1.6 });
          tx(ctx, 'e.g. ⟨F_{121}, F_{122}⟩', 866, 328, { size: 13.5, color: K.hi });
          tx(ctx, '= 1 · 1 · ⟨f^{3}_{1}, f^{3}_{2}⟩', 866, 350, { size: 13.5, color: C.GREY_A });
          tx(ctx, '= 1 · 1 · 0 = 0', 866, 372, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'J = M: 1 · 1 · 1', 866, 400, { size: 13.5, color: K.s });
          tx(ctx, 'the F_{J} form an ONB', 866, 428, { size: 14, color: K.s, bold: true });
          tx(ctx, 'J, M in order 111, .., 222', 793, 456, { size: 13, color: C.GREY_B });
        });
      });
    }, { a: 1, b: 0, v3: 0, u: 0, f: 0 });
    const n = F.note(s, 'By Theorem 9.90, {E_{J} := e^{1}_{j1} ⊗ ⋯ ⊗ e^{m}_{jm}} over J = (j_{1}, …, j_{m}) in I is a basis of V_{1} ⊗ ⋯ ⊗ V_{m}.');
    s.step('9D.12 Fix an ONB e<sup>k</sup><sub>1</sub>, …, e<sup>k</sup><sub>n<sub>k</sub></sub> of each inner product space V<sub>k</sub> (k = 1, …, m, n<sub>k</sub> = dim V<sub>k</sub>).', t => {
      F.say(t, n, 'By Theorem 9.90, {E_{J} := e^{1}_{j1} ⊗ ⋯ ⊗ e^{m}_{jm}} over J = (j_{1}, …, j_{m}) in I is a basis of V_{1} ⊗ ⋯ ⊗ V_{m}.');
    });
    s.step('9D.12 Define ⟨Σ<sub>J in I</sub> b<sub>J</sub> E<sub>J</sub>, Σ<sub>J in I</sub> c<sub>J</sub> E<sub>J</sub>⟩ := Σ<sub>J in I</sub> b<sub>J</sub> conj(c<sub>J</sub>):', t => {
      t.to(L, { b: 1 }, { dur: 1 });
      F.say(t, n, 'Satisfies all 5 inner-product axioms on V_{1}(x)…(x)V_{m} (identifying it with F^{I} via the coordinates b_{J}).');
    });
    s.step('9D.12 Expand v<sub>k</sub> = Σ<sub>j<sub>k</sub>=1</sub><sup>n<sub>k</sub></sup> a<sub>k, j<sub>k</sub></sub> e<sup>k</sup><sub>j<sub>k</sub></sub> and u<sub>k</sub> = sum d<sub>k, j<sub>k</sub></sub> e<sup>k</sup><sub>j<sub>k</sub></sub>:', t => {
      t.to(L, { v3: 1 }, { dur: 1.2 });
      F.say(t, n, '⟨v_{1}(x)…(x)v_{m}, u_{1}(x)…(x)u_{m}⟩ = Σ_{J in I} Π_{k=1}^{m} a_{k, jk} conj(d_{k, jk}) = Π_{k=1}^{m} ⟨v_{k}, u_{k}⟩.');
    });
    s.step('9D.12 Uniqueness: any two inner products agreeing on all pure tensors v<sub>1</sub>(x)…(x)v<sub>m</sub> agree on all of V<sub>1</sub>(x)…(x)V<sub>m</sub>, since pure tensors span it.', t => {
      t.to(L, { u: 1 }, { dur: 1 });
      F.say(t, n, 'Now verify Exercise 9D.13 for any choice of ONBs f^{k}_{1}, …, f^{k}_{nk} of V_{1}, …, V_{m}:');
    });
    s.step('9D.13 By Theorem 9.90, {F<sub>J</sub> := f<sup>1</sup><sub>j<sub>1</sub></sub> ⊗ ⋯ ⊗ f<sup>m</sup><sub>j<sub>m</sub></sub>} is a basis of V<sub>1</sub>(x)…(x)V<sub>m</sub>.', t => {
      t.to(L, { f: 1 }, { dur: 1.2 });
      F.say(t, n, '⟨F_{J}, F_{M}⟩ = Π_{k=1}^{m} ⟨f^{k}_{jk}, f^{k}_{Mk}⟩ = 1 if (j_{1}, …, j_{m}) = (M_{1}, …, M_{m}) and 0 otherwise.');
    });
    s.done();
  })();
})();
