/* Axler, Linear Algebra Done Right 4e, ch09x2 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, slots, matrix, fade, blob, bow, lerp, clamp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/volume green,
  // subspace purple, polynomial orange, functional/form maroon, zero/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, f: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // ---------------------------------------------------------------- small helpers
  function rrect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }
  // A slot holding one vector: a rounded box centred at (cx, cy) with its label.
  function tok(ctx, cx, cy, lab, col, o = {}) {
    const w = o.w ?? 44, h = o.h ?? 30;
    ctx.save();
    rrect(ctx, cx - w / 2, cy - h / 2, w, h, 6);
    ctx.globalAlpha *= o.fa ?? 0.18; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha /= o.fa ?? 0.18;
    ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 1.8; ctx.stroke();
    ctx.restore();
    tx(ctx, lab, cx, cy + 1, { size: o.size ?? 15, color: o.tc || col });
  }
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.16; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    if (o.stroke !== false) { ctx.strokeStyle = o.sc || color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  }
  // A highlight box (alpha a) with an outline.
  function hbox(ctx, x, y, w, h, col, a, o = {}) {
    ctx.save();
    if (a > 0) { ctx.globalAlpha *= a; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.globalAlpha /= a; }
    ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 1.8; ctx.setLineDash(o.dash || []); ctx.strokeRect(x, y, w, h);
    ctx.restore();
  }
  // An oblique view of R^3: ax gives the screen direction (dx, dy up) of e_1, e_2, e_3.
  function view(O, k, ax) {
    const pr = (x, y, z) => [O[0] + k * (x * ax[0][0] + y * ax[1][0] + z * ax[2][0]), O[1] - k * (x * ax[0][1] + y * ax[1][1] + z * ax[2][1])];
    return { pr, p: a => pr(a[0], a[1], a[2]) };
  }
  const add = (a, b) => a.map((x, i) => x + b[i]);
  const mix = (a, b, u) => a.map((x, i) => lerp(x, b[i], u));
  const fmt = v => (Math.abs(v) < 0.005 ? '0' : String(Math.round(v * 100) / 100));
  // Crossfade weight of state i when the state parameter is st.
  const wt = (st, i) => clamp(1 - Math.abs(st - i));

  // ---------------------------------------------------------------- Scene 1: 9B.1-9B.2
  (function () {
    if (!document.getElementById('s-9b1-9b2-dim-vm-and-3linear-example')) return;
    const s = new Scene('#s-9b1-9b2-dim-vm-and-3linear-example');
    F.title(s, 'Exercises 9B.1-9B.2: dim V^{(m)} = (dim V)^{m}, and a 6-term alternating 3-form on F^{n}');
    // 9B.1 with n = 3, m = 2: beta(x, y) = x1y1 + 2x1y3 + 3x2y2 - x3y1 + x3y3 has array A = beta(e_j, e_k).
    // v_1 = (1, 2, -1), v_2 = (2, 1, 1): A_jk c_j1 c_k2 = [[2,0,2],[0,6,0],[2,0,-1]], sum 11 = v_1^T A v_2.
    const A = [[1, 0, 2], [0, 3, 0], [-1, 0, 1]], c1 = [1, 2, -1], c2 = [2, 1, 1];
    // 9B.2: x = (2, 1, 1), y = (0, 2, 1), z = (-1, 1, 2): alpha = det = 7; terms 8, 0, 2, -2, 0, -1.
    // With y = x: terms 4, -4, 1, -2, 2, -1 cancel in pairs (1,2), (3,6), (4,5).
    const X0 = [2, 1, 1], Y0 = [0, 2, 1], Z0 = [-1, 1, 2];
    const terms = [
      { lab: 'x_{1}y_{2}z_{3}', sg: '+', pat: [0, 1, 2], v0: '8', v1: '4' },
      { lab: 'x_{2}y_{1}z_{3}', sg: '-', pat: [1, 0, 2], v0: '0', v1: '-4' },
      { lab: 'x_{3}y_{2}z_{1}', sg: '-', pat: [2, 1, 0], v0: '2', v1: '1' },
      { lab: 'x_{1}y_{3}z_{2}', sg: '-', pat: [0, 2, 1], v0: '-2', v1: '-2' },
      { lab: 'x_{3}y_{1}z_{2}', sg: '+', pat: [2, 0, 1], v0: '0', v1: '2' },
      { lab: 'x_{2}y_{3}z_{1}', sg: '+', pat: [1, 2, 0], v0: '-1', v1: '-1' }];
    const rowCol = [K.v, K.p, K.U];
    const V3 = view([600, 226], 45, [[1, 0], [0, 1], [-0.45, -0.33]]);
    const L = F.layer(s, (ctx, p) => {
      // ---- 9B.1
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 446, 422, { title: '9B.1  n = dim V = 3,  m = 2,  I = {1, 2, 3}^{2}', color: K.v });
        const gx = 214, gy = 132, cw = 58, ch = 38;
        for (let k = 0; k < 3; k++) tx(ctx, `e_{${k + 1}}`, gx + cw * k + cw / 2, gy - 14, { size: 14.5, color: K.v });
        for (let j = 0; j < 3; j++) tx(ctx, `e_{${j + 1}}`, gx - 12, gy + ch * j + ch / 2, { size: 14.5, color: K.v, align: 'right' });
        fade(ctx, 1 - p.psi, () => tx(ctx, 'slot 2', gx + 1.5 * cw, gy - 36, { size: 13, color: C.GREY_B, font: 'sans' }));
        tx(ctx, 'slot 1', gx - 52, gy - 14, { size: 13, color: C.GREY_B, font: 'sans' });
        fade(ctx, p.psi, () => {
          tx(ctx, 'c_{k,2}:', gx - 12, gy - 36, { size: 13.5, color: K.v, align: 'right' });
          for (let k = 0; k < 3; k++) tx(ctx, String(c2[k]), gx + cw * k + cw / 2, gy - 36, { size: 14.5, color: K.hi });
          tx(ctx, 'c_{j,1}', 80, gy - 14, { size: 13.5, color: K.v });
          for (let j = 0; j < 3; j++) tx(ctx, String(c1[j]), 80, gy + ch * j + ch / 2, { size: 14.5, color: K.hi });
        });
        for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) {
          const x = gx + cw * k, y = gy + ch * j, pr = A[j][k] * c1[j] * c2[k];
          hbox(ctx, x, y, cw, ch, pr !== 0 ? K.s : C.GREY_D, pr !== 0 ? 0.12 * p.psi : 0, { width: 1.3 });
          fade(ctx, 1 - p.psi, () => tx(ctx, String(A[j][k]), x + cw / 2, y + ch / 2 + 1, { size: 16, color: A[j][k] ? K.s : C.GREY_C }));
          fade(ctx, p.psi, () => tx(ctx, String(pr), x + cw / 2, y + ch / 2 + 1, { size: 16, color: pr ? C.WHITE : C.GREY_C }));
        }
        fade(ctx, 1 - p.psi, () => {
          tx(ctx, 'β(x, y) = x_{1}y_{1} + 2x_{1}y_{3} + 3x_{2}y_{2} - x_{3}y_{1} + x_{3}y_{3}', 245, 272, { size: 14.5, color: K.f });
          tx(ctx, 'cell (j, k) holds Φ(β)_{(j,k)} = β(e_{j}, e_{k})', 245, 296, { size: 14, color: C.GREY_A });
        });
        fade(ctx, p.psi, () => {
          tx(ctx, 'v_{1} = e_{1} + 2e_{2} - e_{3},   v_{2} = 2e_{1} + e_{2} + e_{3}', 245, 272, { size: 14.5, color: K.v });
          tx(ctx, 'cell (j, k) holds A_{jk} c_{j,1} c_{k,2};  β_{A}(v_{1}, v_{2}) = 11', 245, 296, { size: 14, color: C.GREY_A });
        });
        seg(ctx, 36, 314, 454, 314, C.GREY_D, { width: 1 });
        blob(ctx, 96, 392, 56, 40, K.f, { fillAlpha: 0.1 });
        tx(ctx, 'V^{(2)}', 96, 374, { size: 15, color: K.f });
        dot(ctx, 96, 400, K.f, 5);
        tx(ctx, 'β', 110, 402, { size: 15, color: K.f, align: 'left' });
        tx(ctx, 'F^{I} ≅ F^{9}', 344, 340, { size: 14.5, color: K.s });
        slots(ctx, 234, 380, A.flat().map(String), { cw: 22, ch: 26, gap: 3, size: 13.5, color: K.s, textColor: C.WHITE });
        ['11', '12', '13', '21', '22', '23', '31', '32', '33'].forEach((l, i) => tx(ctx, l, 245 + 25 * i, 418, { size: 13, color: C.GREY_C, font: 'sans' }));
        bow(ctx, 154, 384, 228, 384, K.T, { bend: -18, u: 1 });
        tx(ctx, 'Φ', 191, 362, { size: 15, color: K.T });
        bow(ctx, 228, 402, 154, 402, K.T, { bend: -18, u: Math.max(p.psi, p.iso) });
        fade(ctx, Math.max(p.psi, p.iso), () => tx(ctx, 'Ψ', 191, 426, { size: 15, color: K.T }));
        fade(ctx, p.iso, () => {
          hbox(ctx, 34, 434, 422, 30, K.hi, 0.06, { width: 1.4 });
          tx(ctx, 'Ψ∘Φ = I,  Φ∘Ψ = I:   dim V^{(m)} = n^{m} = 3^{2} = 9', 245, 450, { size: 15, color: K.hi });
        });
      });
      // ---- 9B.2
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 478, 50, 460, 422, { title: '9B.2  α(x, y, z) on F^{3}: signed volume, six terms', color: K.s });
        const Y = mix(Y0, X0, p.eq), P = V3.p, O = P([0, 0, 0]);
        // axes
        [[2.6, 0, 0], [0, 2.4, 0], [0, 0, 2.4]].forEach((e, i) => {
          seg(ctx, ...O, ...P(e), C.GREY_D, { width: 1.2 });
          tx(ctx, ['1', '2', '3'][i], ...add(P(e), i === 2 ? [-8, 8] : i === 1 ? [-10, 0] : [8, -6]), { size: 13, color: C.GREY_C, font: 'sans' });
        });
        // parallelepiped
        const v = [[0, 0, 0], X0, Y, Z0, add(X0, Y), add(X0, Z0), add(Y, Z0), add(add(X0, Y), Z0)].map(P);
        const faces = [[0, 1, 4, 2], [0, 1, 5, 3], [0, 2, 6, 3], [7, 6, 3, 5], [7, 5, 1, 4], [7, 4, 2, 6]];
        faces.forEach(f => poly(ctx, f.map(i => v[i]), K.s, { fa: 0.1, sc: C.GREY_C, width: 1 }));
        vec(ctx, ...O, ...v[1], rowCol[0], { width: 3 });
        vec(ctx, ...O, ...v[2], rowCol[1], { width: 3 });
        vec(ctx, ...O, ...v[3], rowCol[2], { width: 3 });
        tx(ctx, 'x', v[1][0] + 10, v[1][1] + 4, { size: 16, color: rowCol[0], align: 'left' });
        fade(ctx, 1 - p.eq, () => tx(ctx, 'y', v[2][0] - 10, v[2][1] - 6, { size: 16, color: rowCol[1], align: 'right' }));
        fade(ctx, p.eq, () => tx(ctx, 'y = x', v[2][0] + 10, v[2][1] + 20, { size: 15, color: rowCol[1], align: 'left' }));
        tx(ctx, 'z', v[3][0] - 10, v[3][1] + 8, { size: 16, color: rowCol[2], align: 'right' });
        // coordinates and value
        tx(ctx, 'x = (2, 1, 1)', 846, 110, { size: 14.5, color: rowCol[0] });
        fade(ctx, 1 - p.eq, () => tx(ctx, 'y = (0, 2, 1)', 846, 134, { size: 14.5, color: rowCol[1] }));
        fade(ctx, p.eq, () => tx(ctx, 'y = x = (2, 1, 1)', 846, 134, { size: 14.5, color: rowCol[1] }));
        tx(ctx, 'z = (-1, 1, 2)', 846, 158, { size: 14.5, color: rowCol[2] });
        fade(ctx, 1 - p.eq, () => {
          tx(ctx, 'α(x, y, z) = 7', 846, 200, { size: 16, color: K.s, bold: true });
          tx(ctx, '= det of the rows x, y, z', 846, 224, { size: 13.5, color: C.GREY_A });
          tx(ctx, '= signed volume of the box', 846, 246, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, p.eq, () => {
          tx(ctx, 'α(x, x, z) = 0', 846, 200, { size: 16, color: K.bad, bold: true });
          tx(ctx, 'the box is flat:', 846, 224, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'it lies in span(x, z)', 846, 246, { size: 13.5, color: C.GREY_A });
        });
        // the six terms as permutation patterns
        fade(ctx, 0.5 + 0.5 * p.t, () => {
          const cs = 14, x0 = 504, step = 72, gy = 330;
          tx(ctx, 'x', x0 - 8, gy + cs * 0.5, { size: 13, color: rowCol[0], align: 'right' });
          tx(ctx, 'y', x0 - 8, gy + cs * 1.5, { size: 13, color: rowCol[1], align: 'right' });
          tx(ctx, 'z', x0 - 8, gy + cs * 2.5, { size: 13, color: rowCol[2], align: 'right' });
          terms.forEach((T, i) => {
            const bx = x0 + step * i;
            tx(ctx, (T.sg === '+' ? '+' : '-') + T.lab, bx + 21, gy - 16, { size: 13.5, color: T.sg === '+' ? C.GREY_A : C.GREY_B });
            for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
              const on = T.pat[r] === c;
              hbox(ctx, bx + c * cs, gy + r * cs, cs, cs, on ? rowCol[r] : C.GREY_D, on ? 0.75 : 0, { width: 1 });
            }
            fade(ctx, 1 - p.eq, () => tx(ctx, T.sg === '+' ? T.v0 : T.v0, bx + 21, gy + 62, { size: 15, color: C.WHITE }));
            fade(ctx, p.eq, () => tx(ctx, T.v1, bx + 21, gy + 62, { size: 15, color: C.WHITE }));
          });
          // pairs that cancel when y = x
          fade(ctx, p.eq, () => {
            const cx = i => x0 + step * i + 21, yb = gy + 74;
            [[0, 1, 10, K.p], [3, 4, 10, K.hi], [2, 5, 24, K.T]].forEach(([i, j, d, col]) => {
              ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
              ctx.moveTo(cx(i), yb); ctx.lineTo(cx(i), yb + d); ctx.lineTo(cx(j), yb + d); ctx.lineTo(cx(j), yb); ctx.stroke(); ctx.restore();
              tx(ctx, '0', i === 2 ? cx(2) + 36 : (cx(i) + cx(j)) / 2, yb + d + 10, { size: 13.5, color: col, bold: true });
            });
          });
          fade(ctx, 1 - p.eq, () => tx(ctx, 'sum:  8 + 0 + 2 - 2 + 0 - 1 = 7', 708, 458, { size: 15, color: K.s }));
          fade(ctx, p.eq, () => tx(ctx, 'y = x:  sum = 4 - 4 + 1 - 2 + 2 - 1 = 0', 708, 458, { size: 15, color: K.bad, bold: true }));
        });
      });
    }, { a: 1, b: 0, psi: 0, iso: 0, t: 0, eq: 0 });
    const n = F.note(s, 'Define linear map Φ : V^{(m)} → F^{I} (isomorphic to F^{nm}) by Φ(β)_{J} = β(e_{j1}, …, e_{jm}) for J ∈ I.');
    s.step('9B.1 Let n = dim V, fix basis e<sub>1</sub>, …, e<sub>n</sub> of V, and let I = {1, …, n}<sup>m</sup> (a set of n<sup>m</sup> multi-indices).', t => {
      F.say(t, n, 'Define linear map Φ : V^{(m)} → F^{I} (isomorphic to F^{nm}) by Φ(β)_{J} = β(e_{j1}, …, e_{jm}) for J ∈ I.');
    });
    s.step('9B.1 Conversely, for any array A ∈ F<sup>I</sup>, define β<sub>A</sub> ∈ V<sup>(m)</sup> on v<sub>r</sub> = Σ<sub>j=1</sub><sup>n</sup> c<sub>j,r</sub> e<sub>j</sub> by:', t => {
      t.to(L, { psi: 1 }, { dur: 1.4 });
      F.say(t, n, 'β_{A}(v_{1}, …, v_{m}) = Σ_{(j1, …, jm) in I} A_{(j1, …, jm)} c_{j1,1} … c_{jm,m}.');
    });
    s.step('9B.1 By multilinearity of β, β<sub>Φ(β)</sub> = β for all β ∈ V<sup>(m)</sup>, and Φ(β<sub>A</sub>) = A for all A ∈ F<sup>I</sup>.', t => {
      t.to(L, { psi: 0, iso: 1 }, { dur: 1.2 });
      F.say(t, n, 'Thus Φ is an isomorphism V^{(m)} → F^{I} and dim V^{(m)} = dim F^{I} = n^{m} = (dim V)^{m}.');
    });
    s.step('9B.2 On F<sup>n</sup> (n ≥ 3), α(x, y, z) = x<sub>1</sub> y<sub>2</sub> z<sub>3</sub> − x<sub>2</sub> y<sub>1</sub> z<sub>3</sub> − x<sub>3</sub> y<sub>2</sub> z<sub>1</sub> − x<sub>1</sub> y<sub>3</sub> z<sub>2</sub> + x<sub>3</sub> y<sub>1</sub> z<sub>2</sub> + x<sub>2</sub> y<sub>3</sub> z<sub>1</sub>.', t => {
      t.to(L, { a: 0, b: 1, t: 1 }, { dur: 1 });
      F.say(t, n, 'Each of the 6 terms is degree 1 in x, degree 1 in y, and degree 1 in z → α is 3-linear.');
    });
    s.step('9B.2 Check equal-slot cancellation: x = y kills (x<sub>1</sub> x<sub>2</sub> − x<sub>2</sub> x<sub>1</sub>)z<sub>3</sub> + (−x<sub>3</sub> x<sub>2</sub> + x<sub>2</sub> x<sub>3</sub>)z<sub>1</sub> + (−x<sub>1</sub> x<sub>3</sub> + x<sub>3</sub> x<sub>1</sub>)z<sub>2</sub> = 0.', t => {
      t.to(L, { eq: 1 }, { dur: 1.8 });
      F.say(t, n, 'Similarly x = z gives 0 and y = z gives 0 ⇒ α is an alternating 3-linear form on F^{n}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 9B.3
  (function () {
    if (!document.getElementById('s-9b3-adjacent-slot-alternating-criterion')) return;
    const s = new Scene('#s-9b3-adjacent-slot-alternating-criterion');
    F.title(s, 'Exercise 9B.3: vanishing on equal neighbours forces alternating');
    // Example for steps 3-5: m = 6, j = 2, k = 5, d = k - 1 - j = 2 adjacent swaps.
    // Rows: (v1 v2 v3 v4 v5 v6) -> (v1 v3 v2 v4 v5 v6) -> (v1 v3 v4 v2 v5 v6); slots 4 and 5 then hold v2 = v5.
    // Inset: u = (2, 0.5), w = (0.5, 1.5), det(u, w) = 2.75 = -det(w, u).
    const rowsY = [136, 236, 336], sx = i => 520 + 64 * i;
    const order = [[1, 2, 3, 4, 5, 6], [1, 3, 2, 4, 5, 6], [1, 3, 4, 2, 5, 6]];
    const colOf = v => (v === 2 || v === 5 ? K.hi : K.v);
    const labOf = v => `v_{${v}}`;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: adjacent swaps flip the sign
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 400, 422, { title: 'Step 1: an adjacent swap flips the sign', color: K.v });
        const row = (y, a, b, pre, post, pc) => {
          tx(ctx, pre, 112, y, { size: 15, color: C.GREY_A, align: 'right' });
          tok(ctx, 134, y, '..', C.GREY_C, { w: 34, h: 28 });
          tok(ctx, 176, y, a[0], a[1], { w: 44, h: 28 });
          tok(ctx, 226, y, b[0], b[1], { w: 44, h: 28 });
          tok(ctx, 268, y, '..', C.GREY_C, { w: 34, h: 28 });
          tx(ctx, ')', 292, y, { size: 16, color: C.GREY_A });
          if (post) tx(ctx, post, 308, y, { size: 14.5, color: pc, align: 'left' });
        };
        tx(ctx, 'slots r, r + 1', 201, 92, { size: 13, color: C.GREY_B, font: 'sans' });
        row(120, ['u+w', K.p], ['u+w', K.p], '0 = α(', '', K.bad);
        tx(ctx, 'hypothesis: equal neighbours give 0', 212, 148, { size: 13.5, color: C.GREY_B, font: 'sans' });
        fade(ctx, 0.22 + 0.78 * p.ex, () => {
          const r4 = [[['u', K.v], ['u', K.v], '= α(', '= 0', K.bad], [['u', K.v], ['w', K.w], '+ α(', '', K.s],
            [['w', K.w], ['u', K.v], '+ α(', '', K.s], [['w', K.w], ['w', K.w], '+ α(', '= 0', K.bad]];
          r4.forEach(([a, b, pre, post, pc], i) => row(180 + 36 * i, a, b, pre, post, pc));
          [0, 3].forEach(i => seg(ctx, 100, 180 + 36 * i, 290, 180 + 36 * i, K.bad, { width: 1.6 }));
          hbox(ctx, 34, 320, 376, 30, K.hi, 0.06, { width: 1.4 });
          tx(ctx, 'α(.., u, w, ..) = -α(.., w, u, ..)', 222, 336, { size: 15.5, color: K.hi });
          // example: alpha = det on R^2
          const ox = 70, oy = 454, k = 30, P = (a, b) => [ox + k * a, oy - k * b];
          tx(ctx, 'e.g. α = det on R^{2}:', 46, 370, { size: 13.5, color: C.GREY_B, align: 'left', font: 'sans' });
          poly(ctx, [P(0, 0), P(2, 0.5), P(2.5, 2), P(0.5, 1.5)], K.s, { fa: 0.18, width: 1 });
          vec(ctx, ...P(0, 0), ...P(2, 0.5), K.v, { width: 2.6 });
          vec(ctx, ...P(0, 0), ...P(0.5, 1.5), K.w, { width: 2.6 });
          tx(ctx, 'u', ...add(P(2, 0.5), [10, 4]), { size: 15, color: K.v });
          tx(ctx, 'w', ...add(P(0.5, 1.5), [-10, -2]), { size: 15, color: K.w });
          tx(ctx, 'det(u, w) = 3 - 0.25 = 2.75', 300, 408, { size: 14, color: K.s });
          tx(ctx, 'det(w, u) = 0.25 - 3 = -2.75', 300, 434, { size: 14, color: K.bad });
          tx(ctx, 'u = (2, 0.5),  w = (0.5, 1.5)', 300, 458, { size: 13.5, color: C.GREY_B });
        });
      });
      // ---- right: bubble v_j next to v_k
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 432, 50, 506, 422, { title: 'Steps 2-3: walk v_{j} next to v_{k}  (m = 6, j = 2, k = 5)', color: K.hi });
        for (let i = 0; i < 6; i++) tx(ctx, String(i + 1), sx(i), 98, { size: 13, color: C.GREY_C, font: 'sans' });
        tx(ctx, 'slot', 480, 98, { size: 13, color: C.GREY_C, font: 'sans' });
        const coef = ['α(', '= -α(', '= +α('];
        const show = [1, p.r1, p.r2];
        order.forEach((ord, r) => {
          if (show[r] <= 0.003) return;
          fade(ctx, show[r], () => {
            tx(ctx, coef[r], 490, rowsY[r], { size: 15, color: r === 1 ? K.bad : C.GREY_A, align: 'right' });
            ord.forEach((v, i) => {
              let x = sx(i);
              if (r > 0) {
                const prev = order[r - 1].indexOf(v);
                if (prev !== i) x = lerp(sx(prev), sx(i), clamp(show[r]));
              }
              tok(ctx, x, rowsY[r], labOf(v), colOf(v), { w: 50, h: 32 });
            });
            tx(ctx, ')', 860, rowsY[r], { size: 16, color: C.GREY_A });
          });
        });
        // gap between the equal pair
        fade(ctx, p.gap, () => {
          const y = rowsY[0] + 24;
          ctx.save(); ctx.strokeStyle = K.p; ctx.lineWidth = 1.8; ctx.beginPath();
          ctx.moveTo(sx(2) - 24, y); ctx.lineTo(sx(2) - 24, y + 8); ctx.lineTo(sx(3) + 24, y + 8); ctx.lineTo(sx(3) + 24, y); ctx.stroke(); ctx.restore();
          tx(ctx, 'd = k - 1 - j = 2 slots between', (sx(2) + sx(3)) / 2, y + 24, { size: 14, color: K.p });
          tx(ctx, 'v_{2} = v_{5}', 900, rowsY[0], { size: 14.5, color: K.hi, align: 'center' });
        });
        // the swaps
        [[1, 2, 0], [2, 3, 1]].forEach(([a, b, r]) => {
          const u = r === 0 ? p.r1 : p.r2;
          fade(ctx, u, () => {
            const y1 = rowsY[r] + 20, y2 = rowsY[r + 1] - 20;
            seg(ctx, sx(a), y1, sx(b), y2, K.hi, { width: 1.6, dash: [4, 3] });
            seg(ctx, sx(b), y1, sx(a), y2, C.GREY_B, { width: 1.6, dash: [4, 3] });
            tx(ctx, `swap (${a + 1}, ${b + 1}):  factor -1`, sx(b) + 46, (y1 + y2) / 2, { size: 14, color: K.bad, align: 'left' });
          });
        });
        fade(ctx, p.fin, () => {
          hbox(ctx, sx(3) - 30, rowsY[2] - 21, 124, 42, K.bad, 0.1, { width: 2 });
          tx(ctx, 'equal neighbours in slots 4, 5', (sx(3) + sx(4)) / 2, rowsY[2] + 36, { size: 14, color: K.bad });
          tx(ctx, 'α(v_{1}, .., v_{6}) = (-1)^{2} · 0 = 0', 685, 440, { size: 16, color: K.hi, bold: true });
        });
      });
    }, { a: 1, b: 0, ex: 0, gap: 0, r1: 0, r2: 0, fin: 0 });
    const n = F.note(s, 'First prove adjacent swaps negate α: for any r ∈ {1, …, m − 1}, put u + w in slots r and r + 1.');
    s.step('9B.3 If m = 1, V<sup>(1)</sup><sub>alt</sub> = V<sup>(1)</sup> vacuously; assume m ≥ 2 and α(v<sub>1</sub>, …, v<sub>m</sub>) = 0 whenever v<sub>j</sub> = v<sub>j+1</sub> for some j.', t => {
      F.say(t, n, 'First prove adjacent swaps negate α: for any r ∈ {1, …, m − 1}, put u + w in slots r and r + 1.');
    });
    s.step('9B.3 Expand 0 = α(…, u + w, u + w, …) = α(…,u,u,…) + α(…,u,w,…) + α(…,w,u,…) + α(…,w,w,…).', t => {
      t.to(L, { ex: 1 }, { dur: 1.4 });
      F.say(t, n, 'By hypothesis α(…,u,u,…) = 0 = α(…,w,w,…), leaving α(…,u,w,…) = −α(…,w,u,…).');
    });
    s.step('9B.3 Now let v<sub>1</sub>, …, v<sub>m</sub> ∈ V satisfy v<sub>j</sub> = v<sub>k</sub> for any 1 ≤ j &lt; k ≤ m:', t => {
      t.to(L, { a: 0, b: 1, gap: 1 }, { dur: 1 });
      F.say(t, n, 'Induct on the gap k − j ≥ 1 (or apply d = k − 1 − j adjacent swaps directly).');
    });
    s.step('9B.3 Swap slots (j, j+1), then (j+1, j+2), …, up to (k-2, k-1): each step is an adjacent swap and contributes a factor −1.', t => {
      t.to(L, { gap: 0, r1: 1 }, { dur: 1.2 });
      t.then(0.15);
      t.to(L, { r2: 1 }, { dur: 1.2 });
      F.say(t, n, 'α(v_{1}, …, v_{m}) = (−1)^{k−1−j} α(v_{1}, …, v_{j−1}, v_{j+1}, …, v_{k−1}, v_{j}, v_{k}, …, v_{m}).');
    });
    s.step('9B.3 In the right-hand list, slots k − 1 and k are adjacent and contain v<sub>j</sub> and v<sub>k</sub> with v<sub>j</sub> = v<sub>k</sub>.', t => {
      t.to(L, { fin: 1 }, { dur: 1 });
      F.say(t, n, 'By hypothesis that right-hand value is 0, so α(v_{1}, …, v_{m}) = (−1)^{k−1−j} * 0 = 0 and α is alternating.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 9B.4
  (function () {
    if (!document.getElementById('s-9b4-zero-set-not-subspace-of-v4')) return;
    const s = new Scene('#s-9b4-zero-set-not-subspace-of-v4');
    F.title(s, 'Exercise 9B.4: the zero set of a nonzero alternating 4-form is not a subspace of V^{4}');
    // Columns are the four slots. U = (e1, 0, e3, e4), W = (0, e2, 0, 0), U + W = (e1, e2, e3, e4) = I.
    const E = i => [0, 1, 2, 3].map(r => (r === i ? '1' : '0'));
    const Z = ['0', '0', '0', '0'];
    const cols = { U: [E(0), Z, E(2), E(3)], W: [Z, E(1), Z, Z], S: [E(0), E(1), E(2), E(3)] };
    const T = c => [0, 1, 2, 3].map(r => c.map(col => col[r]));
    const L = F.layer(s, (ctx, p) => {
      const mats = [['U', 'U = (e_{1}, 0, e_{3}, e_{4})', 96, cols.U], ['W', 'W = (0, e_{2}, 0, 0)', 400, cols.W], ['S', 'U + W = (e_{1}, e_{2}, e_{3}, e_{4})', 704, cols.S]];
      const vis = { U: 0.3 + 0.7 * p.uw, W: 0.3 + 0.7 * p.uw, S: 0.3 + 0.7 * p.sum };
      panel(ctx, 22, 50, 916, 252, { color: C.GREY_D });
      mats.forEach(([key, name, x, c]) => fade(ctx, vis[key], () => {
        const cw = 40, ch = 30, y = 118;
        tx(ctx, name, x + 80, 76, { size: 15, color: key === 'W' ? K.w : key === 'U' ? K.v : K.hi });
        for (let i = 0; i < 4; i++) tx(ctx, `v_{${i + 1}}`, x + cw * i + cw / 2, 100, { size: 13.5, color: C.GREY_B });
        const zero = c.map(col => col.every(e => e === '0'));
        matrix(ctx, x, y, T(c), {
          cw, ch, size: 15,
          color: (r, k) => (c[k][r] === '1' ? (key === 'S' ? (k === 1 ? K.w : K.v) : key === 'W' ? K.w : K.v) : C.GREY_C),
          bg: (r, k) => (zero[k] && p.z > 0.5 && key !== 'S' ? K.bad : null)
        });
        if (key !== 'S') zero.forEach((zc, k) => { if (zc) fade(ctx, p.z, () => hbox(ctx, x + cw * k + 2, y - 2, cw - 4, ch * 4 + 4, K.bad, 0, { width: 1.8 })); });
      }));
      fade(ctx, 0.3 + 0.7 * p.uw, () => tx(ctx, '+', 338, 178, { size: 24, color: C.GREY_A }));
      fade(ctx, 0.3 + 0.7 * p.sum, () => tx(ctx, '=', 642, 178, { size: 24, color: C.GREY_A }));
      // values of alpha
      fade(ctx, p.z, () => {
        tx(ctx, 'α(U) = 0:  slot 2 is 0', 176, 262, { size: 15, color: K.bad });
        tx(ctx, 'α(W) = 0:  slots 1, 3, 4 are 0', 480, 262, { size: 15, color: K.bad });
        tx(ctx, 'U ∈ Z', 176, 286, { size: 15, color: K.s });
        tx(ctx, 'W ∈ Z', 480, 286, { size: 15, color: K.s });
      });
      fade(ctx, p.sum * (1 - p.v), () => tx(ctx, 'add slot by slot in V^{4}', 784, 262, { size: 14, color: C.GREY_A }));
      fade(ctx, p.v, () => {
        tx(ctx, 'α(U + W) = 1 ≠ 0', 784, 262, { size: 16, color: K.hi, bold: true });
        tx(ctx, 'U + W ∉ Z', 784, 286, { size: 16, color: K.bad, bold: true });
      });
      // the form
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 312, 380, 160, { title: 'the form α on V = F^{4}', color: K.f });
        tx(ctx, 'α ∈ V^{(4)}_{alt},  α ≠ 0  (Theorem 9.37)', 212, 362, { size: 14.5, color: K.f });
        tx(ctx, 'α(e_{1}, e_{2}, e_{3}, e_{4}) = 1   (α = det)', 212, 390, { size: 14.5, color: K.hi });
        tx(ctx, 'Z = {(v_{1}, .., v_{4}) ∈ V^{4} : α(v_{1}, .., v_{4}) = 0}', 212, 420, { size: 14, color: C.GREY_A });
        tx(ctx, 'a slot holding 0 makes α vanish', 212, 446, { size: 13.5, color: C.GREY_B, font: 'sans' });
      });
      // the same failure one dimension down
      fade(ctx, 0.55 + 0.45 * p.v, () => {
        panel(ctx, 412, 312, 526, 160, { title: 'the same failure in F^{2} with α = det: area', color: K.s });
        const k = 64, base = 432;
        const pic = (ox, a, b, label, lc) => {
          const P = (x, y) => [ox + k * x, base - k * y];
          seg(ctx, ...P(-0.2, 0), ...P(1.3, 0), C.GREY_D, { width: 1 });
          seg(ctx, ...P(0, -0.15), ...P(0, 1.2), C.GREY_D, { width: 1 });
          if (a && b) poly(ctx, [P(0, 0), P(1, 0), P(1, 1), P(0, 1)], K.s, { fa: 0.3, width: 1.2 });
          if (a) vec(ctx, ...P(0, 0), ...P(1, 0), K.v, { width: 2.6 });
          if (b) vec(ctx, ...P(0, 0), ...P(0, 1), K.w, { width: 2.6 });
          if (!a || !b) dot(ctx, ...P(0, 0), K.bad, 4.5);
          tx(ctx, label, ox + k * 0.55, 454, { size: 14, color: lc });
        };
        pic(464, true, false, '(e_{1}, 0):  0', K.bad);
        tx(ctx, '+', 578, 400, { size: 20, color: C.GREY_A });
        pic(624, false, true, '(0, e_{2}):  0', K.bad);
        tx(ctx, '=', 738, 400, { size: 20, color: C.GREY_A });
        pic(790, true, true, '(e_{1}, e_{2}):  1', K.hi);
      });
    }, { a: 1, uw: 0, z: 0, sum: 0, v: 0 });
    const n = F.note(s, 'By Theorem 9.37 (eq. 9.38), choose the unique alternating 4-linear form α with α(e_{1}, e_{2}, e_{3}, e_{4}) = 1.');
    s.step('9B.4 Verdict: false. Take V = F<sup>4</sup> with standard basis e<sub>1</sub>, e<sub>2</sub>, e<sub>3</sub>, e<sub>4</sub>', t => {
      F.say(t, n, 'By Theorem 9.37 (eq. 9.38), choose the unique alternating 4-linear form α with α(e_{1}, e_{2}, e_{3}, e_{4}) = 1.');
    });
    s.step('9B.4 Let Z = {(v<sub>1</sub>, v<sub>2</sub>, v<sub>3</sub>, v<sub>4</sub>) in V<sup>4</sup> : α(v<sub>1</sub>, v<sub>2</sub>, v<sub>3</sub>, v<sub>4</sub>) = 0}, and pick two elements of Z:', t => {
      t.to(L, { a: 0, uw: 1 }, { dur: 1 });
      F.say(t, n, 'U = (e_{1}, 0, e_{3}, e_{4})  and  W = (0, e_{2}, 0, 0).');
    });
    s.step('9B.4 Check U ∈ Z and W ∈ Z:', t => {
      t.to(L, { z: 1 }, { dur: 1 });
      F.say(t, n, 'Slot 2 of U is 0 ⇒ α(e_{1}, 0, e_{3}, e_{4}) = 0 (U ∈ Z); slots 1, 3, 4 of W are 0, so W ∈ Z too.');
    });
    s.step('9B.4 Add U and W coordinatewise in the product vector space V<sup>4</sup> (Def 3.89):', t => {
      t.to(L, { sum: 1 }, { dur: 1.2 });
      F.say(t, n, 'U + W = (e_{1} + 0, 0 + e_{2}, e_{3} + 0, e_{4} + 0) = (e_{1}, e_{2}, e_{3}, e_{4}).');
    });
    s.step('9B.4 Evaluate α on U + W:', t => {
      t.to(L, { v: 1 }, { dur: 1.2 });
      F.say(t, n, 'α(U + W) = α(e_{1}, e_{2}, e_{3}, e_{4}) = 1 ≠ 0 ⇒ U + W not in Z, so Z is not a subspace of V^{4}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 9B.5-9B.6
  (function () {
    if (!document.getElementById('s-9b5-9b6-antisymmetrizer-and-symmetrizer')) return;
    const s = new Scene('#s-9b5-9b6-antisymmetrizer-and-symmetrizer');
    F.title(s, 'Exercises 9B.5-9B.6: the antisymmetrizer and the symmetrizer, m = 3');
    // beta(a, b, c) = a_1 b_2 c_3.
    // 9B.5: v_1 = v_3 = (1, 2, 3), v_2 = (2, 1, 1); pairs j <-> j' (swap the values 1 and 3):
    //   123 (+, 3) / 321 (-, 3);  132 (-, 2) / 312 (+, 2);  213 (-, 12) / 231 (+, 12).
    // 9B.6: v_1 = (1, 2, 3), v_2 = (2, 1, 1), v_3 = (1, 1, 2); terms of alpha(v_1, v_2, v_3) in the order
    //   123, 132, 213, 231, 312, 321: 2, 1, 8, 6, 2, 3 (sum 22). With k = (2, 3, 1), row j of alpha(v_2, v_3, v_1)
    //   is the term at l = k o j: 231, 213, 321, 312, 123, 132 with values 6, 8, 3, 2, 2, 1 (sum 22).
    const vc = { 1: K.v, 2: K.w, 3: K.U };
    const A5 = [[[1, 2, 3], '+', 3], [[3, 2, 1], '-', 3], [[1, 3, 2], '-', 2], [[3, 1, 2], '+', 2], [[2, 1, 3], '-', 12], [[2, 3, 1], '+', 12]];
    const L6 = [[1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1]], V6 = [2, 1, 8, 6, 2, 3];
    const R6 = [[2, 3, 1], [2, 1, 3], [3, 2, 1], [3, 1, 2], [1, 2, 3], [1, 3, 2]], RV = [6, 8, 3, 2, 2, 1], TO = [3, 2, 5, 4, 0, 1];
    const L = F.layer(s, (ctx, p) => {
      // ---- 9B.5
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 456, 422, { title: '9B.5  α = Σ sign(j) β(v_{j1}, v_{j2}, v_{j3})', color: K.f });
        tx(ctx, 'β(a, b, c) = a_{1}b_{2}c_{3}', 250, 92, { size: 14.5, color: K.f });
        tx(ctx, 'v_{1} = v_{3} = (1, 2, 3),   v_{2} = (2, 1, 1)', 250, 116, { size: 14.5, color: K.v });
        tx(ctx, 'sign', 56, 144, { size: 13, color: C.GREY_B, font: 'sans' });
        tx(ctx, 'j', 112, 144, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'β value', 330, 144, { size: 13, color: C.GREY_B, font: 'sans' });
        A5.forEach(([j, sg, val], i) => {
          const y = 172 + 38 * i;
          tx(ctx, sg, 56, y, { size: 17, color: sg === '+' ? K.s : K.bad, bold: true });
          tx(ctx, `(${j.join(', ')})`, 112, y, { size: 14, color: C.GREY_A });
          j.forEach((v, q) => tok(ctx, 180 + 44 * q, y, `v_{${v}}`, v === 2 ? K.w : K.v, { w: 40, h: 28, size: 14 }));
          fade(ctx, p.can, () => tx(ctx, sg + String(val), 330, y, { size: 15.5, color: sg === '+' ? K.s : K.bad }));
        });
        fade(ctx, p.pair, () => {
          const pc = [K.p, K.hi, K.T];
          for (let q = 0; q < 3; q++) {
            const y1 = 172 + 76 * q, y2 = y1 + 38, col = pc[q];
            ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
            ctx.moveTo(372, y1); ctx.lineTo(384, y1); ctx.lineTo(384, y2); ctx.lineTo(372, y2); ctx.stroke(); ctx.restore();
            tx(ctx, "j ↔ j'", 420, (y1 + y2) / 2, { size: 13.5, color: col });
            fade(ctx, p.can, () => tx(ctx, 'sum 0', 420, (y1 + y2) / 2 + 17, { size: 13.5, color: col, bold: true }));
          }
          tx(ctx, 'swap the entries 1 and 3 in j:  same vectors, opposite sign', 250, 410, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, p.can, () => tx(ctx, 'α(v_{1}, v_{2}, v_{3}) = 3 - 3 - 2 + 2 - 12 + 12 = 0', 250, 442, { size: 15, color: K.hi, bold: true }));
      });
      // ---- 9B.6
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 488, 50, 450, 422, { title: '9B.6  symmetrizer, reorder by k = (2, 3, 1)', color: K.s });
        tx(ctx, 'β(a, b, c) = a_{1}b_{2}c_{3},   v_{1} = (1, 2, 3)', 713, 92, { size: 14, color: K.f });
        tx(ctx, 'v_{2} = (2, 1, 1),   v_{3} = (1, 1, 2)', 713, 114, { size: 14, color: C.GREY_A });
        tx(ctx, 'α(v_{1}, v_{2}, v_{3})', 572, 144, { size: 14.5, color: C.GREY_A });
        const ry = i => 176 + 36 * i;
        L6.forEach((j, i) => {
          j.forEach((v, q) => tok(ctx, 528 + 38 * q, ry(i), `v_{${v}}`, vc[v], { w: 34, h: 26, size: 13.5 }));
          tx(ctx, String(V6[i]), 630, ry(i), { size: 15, color: C.WHITE });
        });
        fade(ctx, p.rc, () => {
          tx(ctx, 'α(v_{2}, v_{3}, v_{1})', 846, 144, { size: 14.5, color: C.GREY_A });
          R6.forEach((l, i) => {
            l.forEach((v, q) => tok(ctx, 820 + 38 * q, ry(i), `v_{${v}}`, vc[v], { w: 34, h: 26, size: 13.5 }));
            tx(ctx, String(RV[i]), 796, ry(i), { size: 15, color: C.WHITE });
          });
        });
        fade(ctx, p.arr, () => {
          tx(ctx, 'row j  ↦  row k∘j', 713, 144, { size: 13.5, color: K.T });
          R6.forEach((l, i) => vec(ctx, 780, ry(i), 648, ry(TO[i]), K.T, { width: 1.6, head: 7, u: clamp(p.arr * 1.2 - i * 0.03) }));
        });
        fade(ctx, p.rc, () => tx(ctx, 'sum 22', 590, 396, { size: 15, color: K.s, bold: true }));
        fade(ctx, p.rc, () => tx(ctx, 'sum 22', 846, 396, { size: 15, color: K.s, bold: true }));
        fade(ctx, p.arr, () => {
          tx(ctx, 'j ↦ k∘j permutes the rows: same terms, same sum', 713, 428, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'α(v_{2}, v_{3}, v_{1}) = α(v_{1}, v_{2}, v_{3}) = 22', 713, 452, { size: 15, color: K.hi, bold: true });
        });
      });
    }, { a: 1, b: 0, pair: 0, can: 0, rc: 0, arr: 0 });
    const n = F.note(s, 'Now suppose v_{r} = v_{s} for two distinct indices r ≠ s in {1, …, m}.');
    s.step('9B.5 For each fixed j in perm m, (v<sub>1</sub>, …, v<sub>m</sub>) ↦ β(v<sub>j<sub>1</sub></sub>, …, v<sub>j<sub>m</sub></sub>) is m-linear (slots are only reordered), so α is m-linear.', t => {
      F.say(t, n, 'Now suppose v_{r} = v_{s} for two distinct indices r ≠ s in {1, …, m}.');
    });
    s.step('9B.5 For each j = (j<sub>1</sub>, …, j<sub>m</sub>) in perm m, let p ≠ q be the unique positions with j<sub>p</sub> = r and j<sub>q</sub> = s, and let j′ be j with entries p and q swapped.', t => {
      t.to(L, { pair: 1 }, { dur: 1.2 });
      F.say(t, n, "Note (j′)′ = j and j′ ≠ j (so perm m splits into disjoint pairs {j, j′}), and sign(j′) = −sign(j) by 9.34.");
    });
    s.step("9B.5 Compare β(v<sub>j′<sub>1</sub></sub>, …, v<sub>j′<sub>m</sub></sub>) with β(v<sub>j<sub>1</sub></sub>, …, v<sub>j<sub>m</sub></sub>): at t not in {p,q}, j′<sub>t</sub> = j<sub>t</sub>, and at p, q the vectors v<sub>r</sub> = v<sub>s</sub> agree.", t => {
      t.to(L, { can: 1 }, { dur: 1.2 });
      F.say(t, n, "Thus the two β values agree, so sign(j)β(…) + sign(j′)β(…) = 0 for each pair and α(v_{1}, …, v_{m}) = 0.");
    });
    s.step('9B.6 For α(v<sub>1</sub>, …, v<sub>m</sub>) = Σ<sub>(j<sub>1</sub>, …, j<sub>m</sub>) in perm m</sub> β(v<sub>j<sub>1</sub></sub>, …, v<sub>j<sub>m</sub></sub>), fix any (k<sub>1</sub>, …, k<sub>m</sub>) in perm m and set u<sub>r</sub> = v<sub>k<sub>r</sub></sub>.', t => {
      t.to(L, { a: 0, b: 1, rc: 1 }, { dur: 1.2 });
      F.say(t, n, 'α(v_{k1}, …, v_{km}) = α(u_{1}, …, u_{m}) = Σ_{(j1, …, jm) in perm m} β(v_{kj1}, …, v_{kjm}).');
    });
    s.step('9B.6 Because (j<sub>1</sub>, …, j<sub>m</sub>) ↦ (k<sub>j<sub>1</sub></sub>, …, k<sub>j<sub>m</sub></sub>) is a bijection from perm m onto perm m (injective on a finite set):', t => {
      t.to(L, { arr: 1 }, { dur: 1.6 });
      F.say(t, n, 'Reindexing the finite sum over (l_{1}, …, l_{m}) = (k_{j1}, …, k_{jm}) in perm m gives exactly α(v_{1}, …, v_{m}).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 9B.7
  (function () {
    if (!document.getElementById('s-9b7-subtop-failure-of-939-on-r3')) return;
    const s = new Scene('#s-9b7-subtop-failure-of-939-on-r3');
    F.title(s, 'Exercise 9B.7: a nonzero alternating 2-form on R^{3} can kill an independent pair');
    // alpha(x, y) = x1y2 - x2y1 = signed area of the shadow of the parallelogram on the xy-plane.
    // States: 0: x = (2, 0.5, 1), y = (0.5, 1.5, 1.5), alpha = 2.75;  1: y = x, alpha = 0;
    //         2: e_1, e_2, alpha = 1;  3: e_1, e_3 (y turned up out of the plane), alpha = 0.
    const X0 = [2, 0.5, 1], Y0 = [0.5, 1.5, 1.5];
    function pair(st) {
      if (st <= 1) return [X0, mix(Y0, X0, st)];
      if (st <= 2) { const u = st - 1; return [mix(X0, [1, 0, 0], u), mix(X0, [0, 1, 0], u)]; }
      const th = (st - 2) * Math.PI / 2;
      return [[1, 0, 0], [0, Math.cos(th), Math.sin(th)]];
    }
    const L = F.layer(s, (ctx, p) => {
      const zm = clamp(p.st - 1), V = view([lerp(100, 150, zm), lerp(432, 420, zm)], lerp(76, 150, zm), [[1, 0], [0.55, 0.42], [0, 1]]);
      const [x, y] = pair(p.st), P = V.p, O = P([0, 0, 0]), fx = lerp(2.7, 1.6, zm), fy = lerp(2.2, 1.4, zm), al = lerp(1, 0.6, zm);
      const a = x[0] * y[1] - x[1] * y[0];
      panel(ctx, 22, 50, 540, 422, { color: C.GREY_D });
      // the xy-plane as a floor
      poly(ctx, [P([-0.4, -0.4, 0]), P([fx, -0.4, 0]), P([fx, fy, 0]), P([-0.4, fy, 0])], C.GREY_D, { fa: 0.25, sc: C.GREY_D });
      tx(ctx, 'xy-plane', ...add(P([fx, fy, 0]), [40, 2]), { size: 13.5, color: C.GREY_B, font: 'sans' });
      [[2.9 * al, 0, 0, 'e_{1}'], [0, 2.5 * al, 0, 'e_{2}'], [0, 0, 2.6 * al, 'e_{3}']].forEach(([a1, a2, a3, l]) => {
        seg(ctx, ...O, ...P([a1, a2, a3]), C.GREY_C, { width: 1.2 });
        tx(ctx, l, ...add(P([a1, a2, a3]), [8, -8]), { size: 13.5, color: C.GREY_B, align: 'left' });
      });
      // shadow on the floor
      const xs = [x[0], x[1], 0], ys = [y[0], y[1], 0];
      fade(ctx, 0.7 + 0.3 * p.sh, () => {
        poly(ctx, [P([0, 0, 0]), P(xs), P(add(xs, ys)), P(ys)], a >= 0 ? K.s : K.bad, { fa: 0.45, width: 1.6 });
        seg(ctx, ...P(x), ...P(xs), C.GREY_C, { width: 1.1, dash: [4, 4] });
        seg(ctx, ...P(y), ...P(ys), C.GREY_C, { width: 1.1, dash: [4, 4] });
        seg(ctx, ...P(add(x, y)), ...P(add(xs, ys)), C.GREY_C, { width: 1.1, dash: [4, 4] });
      });
      // the parallelogram itself
      poly(ctx, [P([0, 0, 0]), P(x), P(add(x, y)), P(y)], K.v, { fa: 0.14, width: 1.2, sc: C.GREY_B });
      vec(ctx, ...O, ...P(x), K.v, { width: 3.2 });
      vec(ctx, ...O, ...P(y), K.w, { width: 3.2 });
      const lx = p.st < 1.5 ? 'x' : 'v_{1}', ly = p.st < 0.5 ? 'y' : p.st < 1.5 ? 'y = x' : 'v_{2}';
      tx(ctx, lx, ...add(P(x), [14, 6]), { size: 16, color: K.v, align: 'left' });
      tx(ctx, ly, ...add(P(y), p.st < 1.5 && p.st > 0.5 ? [10, -16] : [-10, -8]), { size: 16, color: K.w, align: p.st < 1.5 && p.st > 0.5 ? 'left' : 'right' });
      fade(ctx, p.fin, () => {
        seg(ctx, ...O, ...P(xs), K.bad, { width: 5 });
        tx(ctx, 'shadow of v_{1}, v_{2}: a segment', ...add(P([0.5, 0, 0]), [0, 22]), { size: 14, color: K.bad });
      });
      tx(ctx, `shadow area α = ${fmt(a)}`, 292, 86, { size: 16, color: Math.abs(a) < 0.005 ? K.bad : K.s, bold: true });
      // right-hand text
      panel(ctx, 572, 50, 366, 422, { title: 'α(x, y) = x_{1}y_{2} - x_{2}y_{1}', color: K.f });
      tx(ctx, 'bilinear: each term is one x_{i} times one y_{j}', 755, 104, { size: 13.5, color: C.GREY_A });
      tx(ctx, 'α(x, y) = signed area of the shadow', 755, 128, { size: 13.5, color: C.GREY_A });
      tx(ctx, 'of the parallelogram on the xy-plane', 755, 148, { size: 13.5, color: C.GREY_A });
      const blocks = [
        ['x = (2, 0.5, 1),  y = (0.5, 1.5, 1.5)', 'α(x, y) = 2 · 1.5 - 0.5 · 0.5 = 2.75', K.s],
        ['y = x: the parallelogram is a segment', 'α(x, x) = x_{1}x_{2} - x_{2}x_{1} = 0', K.bad],
        ['e_{1} = (1, 0, 0),  e_{2} = (0, 1, 0)', 'α(e_{1}, e_{2}) = 1 · 1 - 0 · 0 = 1 ≠ 0', K.s],
        ['v_{1} = (1, 0, 0),  v_{2} = (0, 0, 1)', 'a v_{1} + b v_{2} = (a, 0, b) = 0  ⇒  a = b = 0', K.v]];
      blocks.forEach(([l1, l2, col], i) => fade(ctx, wt(p.st, i), () => {
        tx(ctx, l1, 755, 196, { size: 14.5, color: C.WHITE });
        tx(ctx, l2, 755, 224, { size: 14.5, color: col });
      }));
      fade(ctx, wt(p.st, 3), () => tx(ctx, 'independent, true area 1', 755, 250, { size: 14, color: K.v }));
      fade(ctx, p.fin, () => {
        hbox(ctx, 588, 286, 334, 60, K.bad, 0.08, { width: 1.6 });
        tx(ctx, 'α(v_{1}, v_{2}) = 1 · 0 - 0 · 0 = 0', 755, 304, { size: 15, color: K.bad, bold: true });
        tx(ctx, 'the shadow of v_{1}, v_{2} is a segment', 755, 328, { size: 14, color: K.bad });
        tx(ctx, 'Theorem 9.39 needs m = dim V:', 755, 384, { size: 14.5, color: K.hi });
        tx(ctx, 'here m = 2 < 3 = dim R^{3}, so α ≠ 0', 755, 410, { size: 14, color: C.GREY_A });
        tx(ctx, 'can still vanish on an independent list', 755, 432, { size: 14, color: C.GREY_A });
      });
    }, { st: 0, sh: 0, fin: 0 });
    const n = F.note(s, 'Check bilinearity: α is linear in (x_{1}, x_{2}, x_{3}) for fixed y and linear in (y_{1}, y_{2}, y_{3}) for fixed x.');
    s.step('9B.7 Define α : R<sup>3</sup> × R<sup>3</sup> → R by α((x<sub>1</sub>, x<sub>2</sub>, x<sub>3</sub>), (y<sub>1</sub>, y<sub>2</sub>, y<sub>3</sub>)) = x<sub>1</sub> y<sub>2</sub> − x<sub>2</sub> y<sub>1</sub>.', t => {
      F.say(t, n, 'Check bilinearity: α is linear in (x_{1}, x_{2}, x_{3}) for fixed y and linear in (y_{1}, y_{2}, y_{3}) for fixed x.');
    });
    s.step('9B.7 Check α is alternating (Def 9.27):', t => {
      t.to(L, { st: 1 }, { dur: 1.6 });
      F.say(t, n, 'For every x = (x_{1}, x_{2}, x_{3}) in R^{3}, α(x, x) = x_{1} x_{2} − x_{2} x_{1} = 0.');
    });
    s.step('9B.7 Check α is nonzero:', t => {
      t.to(L, { st: 2 }, { dur: 1.6 });
      F.say(t, n, 'Evaluating on e_{1} = (1, 0, 0) and e_{2} = (0, 1, 0) gives α(e_{1}, e_{2}) = 1 · 1 − 0 · 0 = 1 ≠ 0.');
    });
    s.step('9B.7 Choose v<sub>1</sub> = (1, 0, 0) and v<sub>2</sub> = (0, 0, 1) in R<sup>3</sup>:', t => {
      t.to(L, { st: 3 }, { dur: 1.8 });
      F.say(t, n, 'a v_{1} + b v_{2} = (a, 0, b) = (0, 0, 0) ⇒ a = b = 0, so v_{1}, v_{2} is linearly independent.');
    });
    s.step('9B.7 Evaluate α(v<sub>1</sub>, v<sub>2</sub>): α((1, 0, 0), (0, 0, 1)) = 1·0 − 0·0 = 0:', t => {
      t.to(L, { sh: 1, fin: 1 }, { dur: 1.2 });
      F.say(t, n, 'Geometrically α measures signed projected area onto the xy-plane, and v_{1}, v_{2} project onto a segment of area 0.');
    });
    s.done();
  })();
})();
