/* Axler, Linear Algebra Done Right 4e, ch03x14 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, blob } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Oblique projection of R^3: x runs down-left, y right, z up.
  const proj3 = (O, s, k = [-0.52, 0.4]) => (x, y, z) => [O[0] + s * (k[0] * x + y), O[1] + s * (k[1] * x - z)];
  const poly = (ctx, pts, col, o = {}) => {
    ctx.save(); ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.closePath();
    const a0 = ctx.globalAlpha; ctx.globalAlpha *= o.fillAlpha ?? 0.14; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha = a0;
    ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
  };
  // Parallelogram { s a + t b : (s, t) in [r0, r1] x [r2, r3] } through the origin of frame Q.
  const sheet = (ctx, Q, a, b, r, col, o) => {
    const P = (s, t) => Q(s * a[0] + t * b[0], s * a[1] + t * b[1], s * a[2] + t * b[2]);
    poly(ctx, [P(r[0], r[2]), P(r[1], r[2]), P(r[1], r[3]), P(r[0], r[3])], col, o);
  };
  const line3 = (ctx, Q, a, b, col, o) => seg(ctx, ...Q(...a), ...Q(...b), col, o);
  const arrow3 = (ctx, Q, a, b, col, o) => vec(ctx, ...Q(...a), ...Q(...b), col, o);
  // Three faint axes of frame Q.
  const axes3 = (ctx, Q, n, lab = ['x', 'y', 'z']) => {
    const ends = [[[-n, 0, 0], [n, 0, 0]], [[0, -n, 0], [0, n, 0]], [[0, 0, -n], [0, 0, n]]];
    ends.forEach(([a, b], i) => {
      seg(ctx, ...Q(...a), ...Q(...b), C.GREY_D, { width: 1.2 });
      const e = Q(...b.map(v => v * 1.1));
      tx(ctx, lab[i], e[0] + (i === 0 ? -6 : i === 1 ? 8 : 0), e[1] + (i === 2 ? -4 : 6), { size: 13, color: C.GREY_C });
    });
  };
  const sans = (ctx, str, x, y, col, o = {}) => tx(ctx, str, x, y, Object.assign({ size: 13.5, font: 'sans', color: col, align: 'left' }, o));
  const mth = (ctx, str, x, y, col, o = {}) => tx(ctx, str, x, y, Object.assign({ size: 14.5, color: col, align: 'left' }, o));
  // A line of text in several colours: ps = [[text, colour], ...].
  const parts = (ctx, ps, x, y, o = {}) => {
    const size = o.size ?? 14.5, font = o.font || 'math';
    let w = 0;
    ctx.save(); ctx.globalAlpha = 0;
    for (const [str, col] of ps) w += tx(ctx, str, x + w, y, { size, font, color: col, align: 'left' });
    ctx.restore();
    let cx = o.align === 'center' ? x - w / 2 : o.align === 'right' ? x - w : x;
    for (const [str, col] of ps) cx += tx(ctx, str, cx, y, { size, font, color: col, align: 'left' });
    return w;
  };
  const clipP = (ctx, P, fn) => { ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore(); };
  // A soft highlight band behind a line of text.
  const band = (ctx, x, y, w, h, a, col = K.hi) => {
    if (a <= 0.003) return;
    ctx.save(); ctx.globalAlpha *= 0.13 * a; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.restore();
  };
  const graph = (ctx, P, f, a, b, col, o = {}) => {
    clipP(ctx, P, () => {
      ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 2.4; ctx.setLineDash(o.dash || []);
      ctx.beginPath();
      for (let i = 0; i <= 160; i++) { const x = a + (b - a) * i / 160, X = P.X(x), Y = P.Y(f(x)); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.restore();
    });
  };
  // A horizontal number line from value a to b drawn between stage x1 and x2 at height y.
  const numline = (x1, x2, a, b) => v => x1 + (v - a) / (b - a) * (x2 - x1);

  // ---------------------------------------------------------------- Scene 1: 3F.23-3F.26
  (function () {
    if (!document.getElementById('s-3f23-3f26-span-sampling-omega')) return;
    const s = new Scene('#s-3f23-3f26-span-sampling-omega');
    F.title(s, 'Exercises 3F.23-3F.26 in V = R^{3} with φ_{1} = z, φ_{2} = x - y:  span(φ_{1}, φ_{2}) = U^{0}');
    const Qv = proj3([176, 218], 64), Qd = proj3([800, 206], 58);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: V = R^3 with null phi_1, null phi_2 and U
      panel(ctx, 24, 50, 300, 422, { title: 'V = R^{3}', color: K.v });
      axes3(ctx, Qv, 1.55);
      sheet(ctx, Qv, [1, 0, 0], [0, 1, 0], [-1.3, 1.3, -1.3, 1.3], K.U, { fillAlpha: 0.12 });
      sheet(ctx, Qv, [1, 1, 0], [0, 0, 1], [-1.25, 1.25, -1.15, 1.15], C.PURPLE, { fillAlpha: 0.16 });
      tx(ctx, 'null φ_{1}', ...Qv(1.3, -1.3, 0).map((v, i) => v + [2, 16][i]), { size: 14, color: K.U, align: 'left' });
      tx(ctx, 'null φ_{2}', ...Qv(0.2, 0.2, 1.2), { size: 14, color: C.PURPLE, align: 'left' });
      fade(ctx, p.c * (1 - p.g24), () => {
        sheet(ctx, Qv, [1, 1, 0], [1, 0, -1], [-1.2, 1.2, -0.95, 0.95], K.hi, { fillAlpha: 0.08, dash: [6, 4], width: 1.8 });
        tx(ctx, 'null(φ_{1} + φ_{2}) ⊇ U', 174, 382, { size: 14, color: K.hi });
      });
      const uw = 4 + 2 * Math.max(p.g25, p.om);
      line3(ctx, Qv, [-1.75, -1.75, 0], [1.75, 1.75, 0], K.bad, { width: uw });
      tx(ctx, 'U', ...Qv(1.75, 1.75, 0).map((v, i) => v + [8, 4][i]), { size: 16, color: K.bad, bold: true, align: 'left' });
      fade(ctx, p.g24 * (1 - p.g25), () => {
        arrow3(ctx, Qv, [0, 0, 0], [1, 0, 0], K.v, { width: 3 });
        arrow3(ctx, Qv, [0, 0, 0], [0, 1, 0], K.v, { width: 3 });
        tx(ctx, 'v_{1}', ...Qv(1.15, 0, 0).map((v, i) => v + [-4, 8][i]), { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'v_{2}', ...Qv(0, 1, 0).map((v, i) => v + [0, -12][i]), { size: 15, color: K.v });
        tx(ctx, 'v_{1}, v_{2} span only the plane z = 0', 174, 382, { size: 13.5, font: 'sans', color: K.v });
      });
      fade(ctx, p.g25 * (1 - p.om), () => {
        arrow3(ctx, Qv, [0, 0, 0], [1, 0, 1], K.v, { width: 3.2 });
        tx(ctx, 'v = (1, 0, 1)', ...Qv(1, 0, 1).map((v, i) => v + [-4, -26][i]), { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'U = null Γ ≠ {0}', 174, 382, { size: 14, color: K.bad });
      });
      fade(ctx, p.om, () => tx(ctx, 'U = {v : φ(v) = 0 for all φ ∈ Ω}', 174, 382, { size: 14, color: K.bad }));
      tx(ctx, 'φ_{1}(x, y, z) = z,   φ_{2}(x, y, z) = x - y', 174, 416, { size: 14, color: K.phi });
      tx(ctx, 'U = null φ_{1} ∩ null φ_{2} = span(1, 1, 0)', 174, 446, { size: 14, color: K.bad });

      // ---- right: V' = (R^3)' with phi = ax + by + cz drawn as (a, b, c)
      panel(ctx, 636, 50, 300, 422, { title: 'V′:  φ = ax + by + cz drawn at (a, b, c)', color: K.phi });
      axes3(ctx, Qd, 1.55, ['a', 'b', 'c']);
      sheet(ctx, Qd, [1, -1, 0], [0, 0, 1], [-1.2, 1.2, -1.3, 1.3], K.phi, { fillAlpha: 0.16 + 0.1 * p.om, width: 1.4 + p.om });
      fade(ctx, p.sp * (1 - p.g24), () => {
        line3(ctx, Qd, [0, 0, -1.5], [0, 0, 1.5], C.MAROON_A, { width: 4 });
        line3(ctx, Qd, [-1.3, 1.3, 0], [1.3, -1.3, 0], C.MAROON_A, { width: 4 });
        tx(ctx, '(null φ_{1})^{0} = span(φ_{1})', 790, 100, { size: 13.5, color: C.MAROON_A, align: 'right' });
        tx(ctx, '(null φ_{2})^{0} = span(φ_{2})', 786, 330, { size: 13.5, color: C.MAROON_A });
      });
      const red1 = p.g24 * (1 - p.g25);
      arrow3(ctx, Qd, [0, 0, 0], [0, 0, 1], red1 > 0.5 ? K.bad : K.phi, { width: 3.2 });
      arrow3(ctx, Qd, [0, 0, 0], [1, -1, 0], K.phi, { width: 3.2 });
      tx(ctx, 'φ_{1}', ...Qd(0, 0, 1).map((v, i) => v + [8, -2][i]), { size: 15, color: red1 > 0.5 ? K.bad : K.phi, align: 'left' });
      tx(ctx, 'φ_{2}', ...Qd(1, -1, 0).map((v, i) => v + [-6, 14][i]), { size: 15, color: K.phi, align: 'right' });
      fade(ctx, Math.max(p.c * (1 - p.sp), p.g25 * (1 - p.om)), () => {
        arrow3(ctx, Qd, [0, 0, 0], [1, -1, 1], K.hi, { width: 3 });
        tx(ctx, 'φ_{1} + φ_{2}', ...Qd(1, -1, 1).map((v, i) => v + [-6, -10][i]), { size: 14.5, color: K.hi, align: 'right' });
      });
      fade(ctx, p.om, () => tx(ctx, 'Ω', ...Qd(-1.1, 1.1, 1.1), { size: 18, color: K.phi, bold: true }));
      tx(ctx, 'φ_{1} = (0, 0, 1),   φ_{2} = (1, -1, 0)', 786, 416, { size: 14, color: K.phi });
      tx(ctx, 'span(φ_{1}, φ_{2}) = {a + b = 0}', 786, 446, { size: 14, color: K.phi });

      // ---- middle top: the three sets of 3F.23
      fade(ctx, 0.6 + 0.4 * Math.max(1 - p.g24, p.om), () => {
        panel(ctx, 334, 50, 292, 186, { title: '3F.23: three equal sets', color: K.phi });
        band(ctx, 340, 76 + 0, 280, 26, p.sp * (1 - p.g24));
        band(ctx, 340, 106, 280, 58, p.c * (1 - p.sp));
        band(ctx, 340, 76, 280, 58, p.sp * (1 - p.g24));
        mth(ctx, '(a)  span(φ_{1}, φ_{2})', 350, 90, K.phi);
        mth(ctx, '(b)  (null φ_{1} ∩ null φ_{2})^{0} = U^{0}', 350, 120, K.bad);
        mth(ctx, '(c)  {φ ∈ V′ : U ⊆ null φ}', 350, 150, K.hi);
        const l1 = (a, str, col) => fade(ctx, a, () => tx(ctx, str, 480, 186, { size: 13.5, font: 'sans', color: col }));
        const l2 = (a, str, col) => fade(ctx, a, () => tx(ctx, str, 480, 212, { size: 13.5, font: 'sans', color: col }));
        l1(1 - p.c, 'all three are the plane a + b = 0 in V′', C.GREY_A);
        l2(1 - p.c, 'U^{0} = {φ : φ(1, 1, 0) = 0}', C.GREY_B);
        l1(p.c * (1 - p.sp), '(b) = (c): Exercise 3F.19 for this U', K.hi);
        l2(p.c * (1 - p.sp), 'φ ∈ U^{0}  ⇔  U ⊆ null φ', C.GREY_A);
        l1(p.sp, '(a) = (b): (null φ_{k})^{0} = span(φ_{k})', C.MAROON_A);
        l2(p.sp, 'and 3F.22(b) adds the two lines', C.GREY_A);
      });

      // ---- middle bottom: the maps into F^2
      panel(ctx, 334, 246, 292, 226, { color: K.w });
      const v24 = (1 - p.g25) * (0.45 + 0.55 * p.g24), v25 = p.g25 * (1 - p.om), v26 = p.om;
      const sl = (x, y, vals, col) => slots(ctx, x, y, vals, { cw: 40, ch: 30, size: 15, color: col, textColor: col === K.bad ? K.bad : C.WHITE });
      fade(ctx, v24, () => {
        sans(ctx, '3F.24   Γ : V′ → F^{2}', 480, 268, K.w, { align: 'center', bold: true, size: 14.5 });
        mth(ctx, 'Γ(φ) = (φ(v_{1}), φ(v_{2})) = (a, b)', 480, 296, C.GREY_A, { align: 'center' });
        mth(ctx, 'Γ(φ_{2}) =', 436, 334, K.phi, { align: 'right' }); sl(446, 319, ['1', '-1'], K.w);
        mth(ctx, 'Γ(φ_{1}) =', 436, 374, K.bad, { align: 'right' }); sl(446, 359, ['0', '0'], K.bad);
        sans(ctx, 'v_{1}, v_{2} independent: Γ is onto F^{2}', 480, 416, K.s, { align: 'center' });
        sans(ctx, 'v_{1}, v_{2} do not span V: Γ(φ_{1}) = 0', 480, 444, K.bad, { align: 'center' });
      });
      fade(ctx, v25, () => {
        sans(ctx, '3F.25   Γ : V → F^{2}', 480, 268, K.w, { align: 'center', bold: true, size: 14.5 });
        mth(ctx, 'Γ(v) = (φ_{1}(v), φ_{2}(v))', 480, 296, C.GREY_A, { align: 'center' });
        mth(ctx, 'Γ(1, 0, 1) =', 446, 334, K.v, { align: 'right' }); sl(456, 319, ['1', '1'], K.w);
        mth(ctx, 'Γ′(1, 1) = φ_{1} + φ_{2}', 480, 376, K.hi, { align: 'center' });
        sans(ctx, 'φ_{1}, φ_{2} independent: Γ is onto F^{2}', 480, 416, K.s, { align: 'center' });
        sans(ctx, 'φ_{1}, φ_{2} do not span V′: null Γ = U', 480, 444, K.bad, { align: 'center' });
      });
      fade(ctx, v26, () => {
        sans(ctx, '3F.26   Ω = span(φ_{1}, φ_{2}) ⊆ V′', 480, 268, K.w, { align: 'center', bold: true, size: 14.5 });
        mth(ctx, 'common zeros of Ω:', 480, 304, C.GREY_A, { align: 'center' });
        mth(ctx, 'null φ_{1} ∩ null φ_{2} = U', 480, 330, K.bad, { align: 'center' });
        vec(ctx, 480, 344, 480, 372, K.T, { width: 2.4 });
        sans(ctx, 'annihilate', 490, 360, C.GREY_B);
        mth(ctx, 'U^{0} = span(φ_{1}, φ_{2}) = Ω', 480, 392, K.phi, { align: 'center' });
        sans(ctx, 'by 3F.23: Ω is recovered from its zero set', 480, 440, K.s, { align: 'center' });
      });
    }, { c: 0, sp: 0, g24: 0, g25: 0, om: 0 });
    const n = F.note(s, 'For (a) = (b), apply Exercise 3F.22(b) inductively: (cap null φ_{k})^{0} = (null φ_{1})^{0} + ⋯ + (null φ_{m})^{0}.');
    s.step('3F.23: (b) = (c) is literally Exercise 3F.19 applied to U = (null φ<sub>1</sub>) cap … cap (null φ<sub>m</sub>).', t => {
      t.to(L, { c: 1 }, { dur: 1.0 });
      F.say(t, n, 'For (a) = (b), apply Exercise 3F.22(b) inductively: (cap null φ_{k})^{0} = (null φ_{1})^{0} + ⋯ + (null φ_{m})^{0}.');
    });
    s.step('3F.23: What is (null φ<sub>k</sub>)<sup>0</sup>? Viewing φ<sub>k</sub> ∈ L(V, F), Theorem 3.130(b) gives (null φ<sub>k</sub>)<sup>0</sup> = range φ<sub>k</sub>′.', t => {
      t.to(L, { sp: 1 }, { dur: 1.0 });
      F.say(t, n, "Since φ_{k}′(c) = c · φ_{k} for c ∈ F′ ≅ F, range φ_{k}′ = span(φ_{k}); these spans sum to span(φ_{1}, …, φ_{m}).");
    });
    s.step("3F.24 Γ : V′ → F<sup>m</sup>, Γ(φ) = (φ(v<sub>1</sub>), …, φ(v<sub>m</sub>)) is the dual T′ of synthesis T(a) = sum a<sub>k</sub> v<sub>k</sub>, once (F<sup>m</sup>)′ is identified with F<sup>m</sup>.", t => {
      t.to(L, { g24: 1 }, { dur: 1.1 });
      F.say(t, n, "v_{k} spans V ⇔ T surj ⇔ T′ = Γ inj (3.129); v_{k} indep ⇔ T inj ⇔ Γ surj (3.131).");
    });
    s.step("3F.25 Γ : V → F<sup>m</sup>, Γ(v) = (φ<sub>1</sub>(v), …, φ<sub>m</sub>(v)) has dual Γ′(a) = sum a<sub>k</sub> φ<sub>k</sub>, once (F<sup>m</sup>)′ is identified with F<sup>m</sup>.", t => {
      t.to(L, { g25: 1 }, { dur: 1.1 });
      F.say(t, n, "φ_{k} spans V′ ⇔ Γ′ surj ⇔ Γ inj (3.131); φ_{k} indep ⇔ Γ′ inj ⇔ Γ surj (3.129).");
    });
    s.step("3F.26 Let Ω ≤ V′ have basis φ<sub>1</sub>, …, φ<sub>m</sub>: {v : φ(v)=0 for all φ ∈ Ω} equals (null φ<sub>1</sub>) cap … cap (null φ<sub>m</sub>).", t => {
      t.to(L, { om: 1 }, { dur: 1.1 });
      F.say(t, n, 'Taking (. )^{0} and applying 3F.23 returns ((null φ_{1}) cap … cap (null φ_{m}))^{0} = span(φ_{1}, …, φ_{m}) = Ω.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3F.27-3F.29
  (function () {
    if (!document.getElementById('s-3f27-3f29-hyperplane-codim')) return;
    const s = new Scene('#s-3f27-3f29-hyperplane-codim');
    F.title(s, 'Exercises 3F.27-3F.29: independent functionals cut dimension by m; one-dimensional null T′ or range T′');
    const Qa = proj3([150, 206], 62), Qb = proj3([616, 210], 52);
    const PF = plane({ x: 300, y: 104, w: 160, h: 160, xr: [-2.6, 2.6], yr: [-2.6, 2.6], ticks: { x: [2], y: [2] } });
    const PP = plane({ x: 728, y: 146, w: 194, h: 128, xr: [-0.6, 10.2], yr: [-3.2, 3.2], equal: false, grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3F.28
      fade(ctx, 0.55 + 0.45 * (1 - p.e29), () => {
        panel(ctx, 24, 50, 450, 422, { title: '3F.28 in V = R^{3}:  φ_{1} = x,  φ_{2} = y  (m = 2)', color: K.s });
        axes3(ctx, Qa, 1.5);
        sheet(ctx, Qa, [0, 1, 0], [0, 0, 1], [-1.3, 1.3, -1.2, 1.2], K.U, { fillAlpha: 0.12 });
        sheet(ctx, Qa, [1, 0, 0], [0, 0, 1], [-1.4, 1.4, -1.2, 1.2], C.PURPLE, { fillAlpha: 0.14 });
        tx(ctx, 'null φ_{1}', ...Qa(0, 1.3, -1.2).map((v, i) => v + [4, 16][i]), { size: 14, color: K.U, align: 'right' });
        tx(ctx, 'null φ_{2}', ...Qa(1.4, 0, -1.2).map((v, i) => v + [-4, 14][i]), { size: 14, color: C.PURPLE, align: 'right' });
        line3(ctx, Qa, [0, 0, -1.55], [0, 0, 1.55], K.bad, { width: 4 + 2 * p.nul });
        tx(ctx, 'null Γ', ...Qa(0, 0, 1.55).map((v, i) => v + [10, 8][i]), { size: 14.5, color: K.bad, align: 'left' });
        // v and Gamma(v)
        const vv = Qa(1, 1, 1);
        line3(ctx, Qa, [1, 1, -1.3], [1, 1, 1.5], K.bad, { width: 1.6, dash: [5, 4] });
        arrow3(ctx, Qa, [0, 0, 0], [1, 1, 1], K.v, { width: 3 });
        tx(ctx, 'v = (1, 1, 1)', vv[0] + 8, vv[1] + 16, { size: 14, color: K.v, align: 'left' });
        // F^2
        fade(ctx, p.sur, () => { ctx.save(); ctx.globalAlpha *= 0.16; ctx.fillStyle = K.w; ctx.fillRect(PF.x, PF.y, PF.w, PF.h); ctx.restore(); });
        PF.draw(ctx);
        tx(ctx, 'F^{2}', PF.x + PF.w - 6, PF.y + PF.h - 14, { size: 15, color: K.w, align: 'right', bold: true });
        vec(ctx, PF.X(0), PF.Y(0), PF.X(1), PF.Y(1), K.w, { width: 3 });
        tx(ctx, '(1, 1)', PF.X(1) + 6, PF.Y(1) - 6, { size: 14, color: K.w, align: 'left' });
        bow(ctx, vv[0] + 6, vv[1] - 6, PF.X(1) - 6, PF.Y(1) - 4, K.T, { bend: -34, label: 'Γ' });
        tx(ctx, 'the dashed line v + null Γ all maps to (1, 1)', 249, 350, { size: 13, font: 'sans', color: C.GREY_B });
        mth(ctx, 'Γ(v) = (φ_{1}(v), φ_{2}(v)),   Γ(1, 1, 1) = (1, 1)', 249, 380, C.GREY_A, { align: 'center' });
        fade(ctx, 1 - p.sur, () => mth(ctx, 'null Γ = null φ_{1} ∩ null φ_{2} = the z-axis', 249, 412, K.bad, { align: 'center' }));
        fade(ctx, 1 - p.sur, () => sans(ctx, 'v ∈ null Γ  ⇔  φ_{1}(v) = φ_{2}(v) = 0', 249, 442, C.GREY_A, { align: 'center' }));
        fade(ctx, p.sur, () => {
          sans(ctx, 'φ_{1}, φ_{2} independent, so Γ is onto F^{2} (3F.25(b))', 249, 412, K.w, { align: 'center' });
          mth(ctx, 'dim null Γ = dim V - dim F^{2} = 3 - 2 = 1', 249, 442, K.s, { align: 'center' });
        });
      });
      // ---- right: 3F.29 and 3F.27
      fade(ctx, 0.55 + 0.45 * p.e29, () => {
        panel(ctx, 486, 50, 450, 422, { title: '3F.29: one-dimensional null T′ or range T′', color: K.phi });
        const A = 1 - p.b;
        fade(ctx, A, () => {
          axes3(ctx, Qb, 1.45, ['', 'y', 'z']);
          sheet(ctx, Qb, [1, 0, 0], [0, 1, 0], [-1.2, 1.2, -1.2, 1.2], K.w, { fillAlpha: 0.2 });
          fade(ctx, p.a2, () => sheet(ctx, Qb, [1, 0, 0], [0, 1, 0], [-1.2, 1.2, -1.2, 1.2], K.bad, { fillAlpha: 0, dash: [7, 5], width: 2.4 }));
          sheet(ctx, Qb, [1, 0, 0], [0, 1, 0], [-1.2, 1.2, -1.2, 1.2], K.phi, { fillAlpha: 0, dash: [2, 6], width: 1.2 });
          tx(ctx, 'W = R^{3}', 500, 98, { size: 15, color: K.w, align: 'left', bold: true });
          tx(ctx, p.a2 > 0.5 ? 'range T = null φ' : 'range T', ...Qb(1.2, 0, 0).map((v, i) => v + [0, 24][i]), { size: 14.5, color: p.a2 > 0.5 ? K.hi : K.w });
          sans(ctx, 'T(x, y, z) = (x, y, 0)', 826, 100, C.GREY_A, { align: 'center' });
          sans(ctx, 'φ(w) = w_{3},  null T′ = span(φ)', 826, 124, K.phi, { align: 'center' });
          fade(ctx, 0.3 + 0.7 * p.a2, () => {
            PP.draw(ctx);
            for (const [f, col] of [[x => (x - 8) / 3, K.p], [x => -(x - 8) * x * (x - 4) / 40, K.p], [x => (x - 8) * (x - 2) / 12, C.GOLD_E]]) graph(ctx, PP, f, -0.6, 10.2, col, { width: 2 });
            dot(ctx, PP.X(8), PP.Y(0), K.hi, 5);
            tx(ctx, '8', PP.X(8), PP.Y(0) + 16, { size: 13, color: K.hi });
            sans(ctx, '3F.27: p ∈ P_{5}(R) with p(8) = 0', 826, 296, K.p, { align: 'center' });
          });
        });
        fade(ctx, p.b, () => {
          axes3(ctx, Qb, 1.45, ['', 'y', 'z']);
          sheet(ctx, Qb, [1, -1, 0], [0, 0, 1], [-1.15, 1.15, -1.2, 1.2], K.bad, { fillAlpha: 0.18 });
          tx(ctx, 'V = R^{3}', 500, 98, { size: 15, color: K.v, align: 'left', bold: true });
          tx(ctx, 'null T = null ψ', ...Qb(1.15, -1.15, 1.2).map((v, i) => v + [-14, -14][i]), { size: 14.5, color: K.hi, align: 'left' });
          sans(ctx, 'T(x, y, z) = (x + y, 2x + 2y)', 826, 100, C.GREY_A, { align: 'center' });
          sans(ctx, 'ψ(x, y, z) = x + y', 826, 124, K.phi, { align: 'center' });
          sans(ctx, 'T′(η) = (η_{1} + 2η_{2})ψ', 826, 158, K.T, { align: 'center' });
          sans(ctx, 'so range T′ = span(ψ)', 826, 182, K.T, { align: 'center' });
          sans(ctx, 'null T = {x + y = 0}, a plane', 826, 222, K.bad, { align: 'center' });
          sans(ctx, 'containing the z-axis', 826, 246, K.bad, { align: 'center' });
        });
        const cy = [330, 362, 394, 430];
        const ln = (a, i, ps) => fade(ctx, a, () => parts(ctx, ps, 711, cy[i], { align: 'center', size: 14.5 }));
        const a1 = 1 - p.a2, a2 = p.a2 * (1 - p.b);
        ln(a1, 0, [['(range T)^{0} = null T′ = span(φ)', K.phi]]);
        ln(a1, 1, [['by Theorem 3.128(a)', C.GREY_B]]);
        ln(a1, 2, [['span(φ) = (null φ)^{0}', K.phi]]);
        ln(a1, 3, [['by Exercise 3F.23 with m = 1', C.GREY_B]]);
        ln(a2, 0, [['(range T)^{0} = (null φ)^{0}', K.phi]]);
        ln(a2, 1, [['⇒  range T = null φ   (3F.21(b))', K.hi]]);
        ln(a2, 2, [['W = P_{5}(R), φ(p) = p(8):', K.p]]);
        ln(a2, 3, [['range T = {p ∈ P_{5}(R) : p(8) = 0}', K.p]]);
        ln(p.b, 0, [['(null T)^{0} = range T′ = span(ψ)', K.phi]]);
        ln(p.b, 1, [['by Theorem 3.130(b)', C.GREY_B]]);
        ln(p.b, 2, [['span(ψ) = (null ψ)^{0}   (3F.23)', K.phi]]);
        ln(p.b, 3, [['⇒  null T = null ψ   (3F.21(b))', K.hi]]);
      });
    }, { nul: 0, sur: 0, e29: 0, a2: 0, b: 0 });
    const n = F.note(s, 'Notice null Γ = (null φ_{1}) cap … cap (null φ_{m}).');
    s.step('3F.28 Cleanest 3-line proof via Exercise 3F.25(b): define Γ : V → F<sup>m</sup> by Γ(v) = (φ<sub>1</sub>(v), …, φ<sub>m</sub>(v)).', t => {
      t.to(L, { nul: 1 }, { dur: 0.9 });
      F.say(t, n, 'Notice null Γ = (null φ_{1}) cap … cap (null φ_{m}).');
    });
    s.step("3F.28 Because φ<sub>1</sub>, …, φ<sub>m</sub> is linearly independent in V′, 3F.25(b) proves Γ is surjective, so dim range Γ = m.", t => {
      t.to(L, { sur: 1 }, { dur: 1.0 });
      F.say(t, n, 'Rank-Nullity (3.21) gives dim(null Γ) = dim V − dim F^{m} = (dim V) − m, as claimed.');
    });
    s.step("3F.29(a): Suppose null T′ = span(φ) (φ ∈ W′); by Theorem 3.128(a), (range T)<sup>0</sup> = null T′ = span(φ).", t => {
      t.to(L, { e29: 1 }, { dur: 1.0 });
      F.say(t, n, 'By Exercise 3F.23 (with m = 1), span(φ) = (null φ)^{0} → (range T)^{0} = (null φ)^{0}.');
    });
    s.step('3F.29(a) & 3F.27: By Exercise 3F.21(b) on fin-dim W, (range T)<sup>0</sup> = (null φ)<sup>0</sup> forces range T = null φ.', t => {
      t.to(L, { a2: 1 }, { dur: 1.1 });
      F.say(t, n, 'Specializing 3F.29(a) to W = P_{5}(R) and φ(p) = p(8) solves 3F.27: range T = {p ∈ P_{5}(R) : p(8) = 0}.');
    });
    s.step("3F.29(b): Suppose range T′ = span(ψ) (ψ ∈ V′); Theorem 3.130(b) gives (null T)<sup>0</sup> = range T′ = span(ψ) = (null ψ)<sup>0</sup> by 3F.23.", t => {
      t.to(L, { b: 1 }, { dur: 1.1 });
      F.say(t, n, 'Exercise 3F.21(b) on fin-dim V immediately yields null T = null ψ.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3F.30 and 3F.32
  (function () {
    if (!document.getElementById('s-3f30-3f32-double-dual-predual')) return;
    const s = new Scene('#s-3f30-3f32-double-dual-predual');
    F.title(s, 'Exercises 3F.30 and 3F.32 in V = R^{2}:  (Λv)(φ) = φ(v), the natural isomorphism V → V″');
    const P = plane({ x: 40, y: 78, w: 440, h: 320, xr: [-1.5, 3.8], yr: [-1.6, 2.4] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: V with the level lines of phi = x - y and psi = y
      panel(ctx, 24, 50, 472, 422, { title: 'V = R^{2}:  level lines of φ = x - y and ψ = y', color: K.v });
      P.draw(ctx);
      clipP(ctx, P, () => {
        for (let k = -4; k <= 5; k++) seg(ctx, P.X(k - 3), P.Y(-3), P.X(k + 4), P.Y(4), K.phi, { width: k === 0 ? 2 : 1.3 });
        for (let k = -1; k <= 2; k++) seg(ctx, P.X(-3), P.Y(k), P.X(5), P.Y(k), C.MAROON_A, { width: k === 0 ? 2 : 1.3, dash: [6, 5] });
        fade(ctx, p.inj * (1 - p.pre), () => seg(ctx, P.X(-2), P.Y(-3), P.X(5), P.Y(4), K.hi, { width: 3.4 }));
      });
      for (let k = 0; k <= 4; k++) tx(ctx, 'φ = ' + k, P.X(k - 1.38) + 5, P.Y(-1.38), { size: 13, color: K.phi, align: 'left' });
      for (let k = -1; k <= 2; k++) tx(ctx, 'ψ = ' + k, P.x + 6, P.Y(k) - 10, { size: 13, color: C.MAROON_A, align: 'left' });
      const o = [P.X(0), P.Y(0)];
      fade(ctx, 1 - p.pre, () => {
        vec(ctx, ...o, P.X(2), P.Y(1), K.v, { width: 3.2 });
        tx(ctx, 'v = (2, 1)', P.X(2) - 8, P.Y(1) - 14, { size: 15, color: K.v, align: 'right' });
        dot(ctx, P.X(2), P.Y(1), K.hi, 4.5);
        fade(ctx, p.sq * (1 - p.inj), () => {
          bow(ctx, P.X(2) + 4, P.Y(1) - 6, P.X(3) - 4, P.Y(1) - 6, K.T, { bend: -26, label: 'T' });
          vec(ctx, ...o, P.X(3), P.Y(1), K.v, { width: 2.4, dash: [6, 4] });
          tx(ctx, 'Tv = (3, 1)', P.X(3), P.Y(1) + 20, { size: 14.5, color: K.v });
        });
        fade(ctx, p.inj, () => tx(ctx, 'φ = 1', P.X(0.4) + 8, P.Y(-0.6), { size: 14.5, color: K.hi, align: 'left' }));
      });
      fade(ctx, p.pre, () => {
        vec(ctx, ...o, P.X(1), P.Y(0), K.v, { width: 3.2 });
        vec(ctx, ...o, P.X(1), P.Y(1), K.v, { width: 3.2 });
        dot(ctx, P.X(1), P.Y(0), K.hi, 4.5); dot(ctx, P.X(1), P.Y(1), K.hi, 4.5);
        tx(ctx, 'v_{1} = (1, 0)', P.X(1) + 6, P.Y(0) + 18, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'v_{2} = (1, 1)', P.X(1) - 8, P.Y(1) - 14, { size: 15, color: K.v, align: 'right' });
        fade(ctx, p.del, () => {
          tx(ctx, 'φ_{1} = 1, φ_{2} = 0', P.X(1) + 6, P.Y(0) + 38, { size: 13.5, color: K.hi, align: 'left' });
          tx(ctx, 'φ_{1} = 0, φ_{2} = 1', P.X(1) - 8, P.Y(1) - 34, { size: 13.5, color: K.hi, align: 'right' });
        });
      });
      const cap = (a, str, col) => fade(ctx, a, () => tx(ctx, str, 260, 438, { size: 14, font: 'sans', color: col }));
      cap(1 - p.sq, 'v = (2, 1) lies on the lines φ = 1 and ψ = 1', K.v);
      cap(p.sq * (1 - p.inj), 'Tv = (3, 1) lies on φ = 2 and ψ = 1', K.v);
      cap(p.inj * (1 - p.pre), 'the line φ = 1 passes through v, so φ(v) = 1', K.hi);
      cap(p.pre, 'v_{1}, v_{2} are corners of the grid of φ_{1} = φ, φ_{2} = ψ', K.v);
      // ---- right: what each step computes
      panel(ctx, 508, 50, 428, 422, { title: 'V″ = L(V′, F)', color: K.T });
      const X0 = 722;
      const v1 = 1 - p.sq, v2 = p.sq * (1 - p.inj), v3 = p.inj * (1 - p.pre), v4 = p.pre;
      fade(ctx, v1, () => {
        mth(ctx, '(Λv)(φ) = φ(v)', X0, 100, K.T, { align: 'center', size: 17 });
        sans(ctx, 'Λv eats a functional and returns a number', X0, 128, C.GREY_B, { align: 'center' });
        const rows = [['φ = x - y', 'φ(v) = 2 - 1 = 1'], ['ψ = y', 'ψ(v) = 1'], ['φ + ψ = x', '(φ + ψ)(v) = 2 = 1 + 1'], ['3φ', '(3φ)(v) = 3 = 3 · 1']];
        rows.forEach(([a, b], i) => {
          const y = 172 + i * 34;
          mth(ctx, a, 626, y, K.phi, { align: 'right' });
          vec(ctx, 636, y - 4, 670, y - 4, K.T, { width: 2, head: 8 });
          mth(ctx, b, 680, y, K.s);
        });
        const NX = numline(560, 900, 0, 3);
        seg(ctx, NX(0), 330, NX(3), 330, C.GREY_C, { width: 1.5 });
        for (let k = 0; k <= 3; k++) { seg(ctx, NX(k), 324, NX(k), 336, C.GREY_C, { width: 1.5 }); tx(ctx, String(k), NX(k), 350, { size: 13, color: C.GREY_B }); }
        dot(ctx, NX(1), 330, K.s, 6); dot(ctx, NX(2), 330, K.s, 6); dot(ctx, NX(3), 330, K.s, 6);
        tx(ctx, 'F', 912, 334, { size: 15, color: K.s, align: 'left' });
        sans(ctx, 'Λv is additive and homogeneous in φ: Λv ∈ V″', X0, 392, K.T, { align: 'center' });
        sans(ctx, 'and Λ(au + bw) = aΛu + bΛw, so Λ is linear', X0, 420, C.GREY_A, { align: 'center' });
        sans(ctx, 'no basis was chosen anywhere', X0, 448, K.s, { align: 'center' });
      });
      fade(ctx, v2, () => {
        const nd = (str, x, y, col) => tx(ctx, str, x, y, { size: 15, color: col });
        nd('v ∈ V', 600, 112, K.v); nd('Tv ∈ V', 846, 112, K.v);
        nd('Λv ∈ V″', 600, 222, K.T); nd('Λ(Tv) = T″(Λv)', 846, 222, K.T);
        vec(ctx, 640, 112, 806, 112, K.T, { width: 2.4 }); tx(ctx, 'T', 723, 98, { size: 15, color: K.T });
        vec(ctx, 600, 126, 600, 204, K.T, { width: 2.4 }); tx(ctx, 'Λ', 588, 166, { size: 15, color: K.T, align: 'right' });
        vec(ctx, 846, 126, 846, 204, K.T, { width: 2.4 }); tx(ctx, 'Λ', 858, 166, { size: 15, color: K.T, align: 'left' });
        vec(ctx, 650, 222, 770, 222, K.T, { width: 2.4 }); tx(ctx, 'T″', 710, 208, { size: 15, color: K.T });
        mth(ctx, 'T(x, y) = (x + y, y),   φ = x - y', X0, 270, C.GREY_A, { align: 'center' });
        mth(ctx, 'T′φ = φ ∘ T = x', X0, 298, K.phi, { align: 'center' });
        mth(ctx, '(T″(Λv))(φ) = (Λv)(T′φ) = (T′φ)(v) = 2', X0, 330, K.T, { align: 'center' });
        mth(ctx, '((Λ ∘ T)(v))(φ) = φ(Tv) = 3 - 1 = 2', X0, 364, K.v, { align: 'center' });
        sans(ctx, 'equal for every v and φ:  T″ ∘ Λ = Λ ∘ T', X0, 412, K.hi, { align: 'center' });
        sans(ctx, 'the square commutes with no basis in sight', X0, 440, C.GREY_B, { align: 'center' });
      });
      fade(ctx, v3, () => {
        mth(ctx, 'v = (2, 1) ≠ 0', X0, 106, K.v, { align: 'center', size: 16 });
        mth(ctx, 'φ = x - y gives φ(v) = 1   (3F.3)', X0, 146, K.phi, { align: 'center' });
        mth(ctx, '(Λv)(φ) = φ(v) = 1 ≠ 0', X0, 186, K.hi, { align: 'center' });
        sans(ctx, 'so Λv ≠ 0, and null Λ = {0}: Λ is injective', X0, 226, C.GREY_A, { align: 'center' });
        mth(ctx, 'dim V″ = dim V′ = dim V = 2   (3.111)', X0, 284, K.s, { align: 'center' });
        sans(ctx, 'injective between spaces of equal dimension', X0, 330, C.GREY_A, { align: 'center' });
        mth(ctx, 'Λ : V → V″ is an isomorphism', X0, 364, K.T, { align: 'center', size: 16 });
      });
      fade(ctx, v4, () => {
        const col = (x, head, l1, l2, c) => {
          tx(ctx, head, x, 96, { size: 15, color: c, bold: true });
          tx(ctx, l1, x, 128, { size: 14, color: c });
          tx(ctx, l2, x, 156, { size: 14, color: c });
        };
        col(576, 'V′', 'φ_{1} = x - y', 'φ_{2} = y', K.phi);
        col(722, 'V″', 'Φ_{1}, Φ_{2}', 'dual basis', K.T);
        col(870, 'V', 'v_{j} = Λ^{-1}(Φ_{j})', '', K.v);
        vec(ctx, 628, 128, 676, 128, C.GREY_B, { width: 2, head: 8 });
        vec(ctx, 768, 128, 808, 128, K.T, { width: 2, head: 8 }); tx(ctx, 'Λ^{-1}', 788, 112, { size: 13.5, color: K.T });
        mth(ctx, 'v_{1} = (1, 0),   v_{2} = (1, 1)', X0, 196, K.v, { align: 'center' });
        fade(ctx, 1 - p.del, () => {
          sans(ctx, 'v_{1} sits where φ_{1} = 1 and φ_{2} = 0,', X0, 236, C.GREY_A, { align: 'center' });
          sans(ctx, 'v_{2} where φ_{1} = 0 and φ_{2} = 1', X0, 260, C.GREY_A, { align: 'center' });
          sans(ctx, 'Λ^{-1} images of a basis form a basis of V', X0, 300, K.s, { align: 'center' });
        });
        fade(ctx, p.del, () => {
          mth(ctx, 'φ_{k}(v_{j}) = (Λv_{j})(φ_{k}) = Φ_{j}(φ_{k}) = δ_{j,k}', X0, 236, K.hi, { align: 'center' });
          ['v_{1}', 'v_{2}'].forEach((h, c) => tx(ctx, h, 638 + c * 84 + 42, 276, { size: 14, color: K.v }));
          ['φ_{1}', 'φ_{2}'].forEach((h, r) => tx(ctx, h, 628, 307 + r * 38, { size: 14, color: K.phi, align: 'right' }));
          matrix(ctx, 638, 288, [['1 - 0 = 1', '1 - 1 = 0'], ['0', '1']], {
            cw: 84, ch: 38, size: 13.5, color: (r, c) => (r === c ? K.hi : C.GREY_A), bg: (r, c) => (r === c ? K.hi : null)
          });
          sans(ctx, 'identity matrix: φ_{1}, φ_{2} is the dual basis', X0, 386, K.s, { align: 'center' });
          sans(ctx, 'of v_{1}, v_{2}', X0, 410, K.s, { align: 'center' });
        });
      });
    }, { sq: 0, inj: 0, pre: 0, del: 0 });
    const n = F.note(s, 'Λ is linear in v: (Λ(au + bw))(φ) = φ(au + bw) = a φ(u) + b φ(w) = (a Λ u + b Λ w)(φ).');
    s.step("3F.32(a): First check Λ(v) lies in V″ = L(V′, F): (Λ v)(φ + ψ) = (φ + ψ)(v) = φ(v) + ψ(v), and scalars behave the same way.", t => {
      F.say(t, n, 'Λ is linear in v: (Λ(au + bw))(φ) = φ(au + bw) = a φ(u) + b φ(w) = (a Λ u + b Λ w)(φ).');
    });
    s.step("3F.32(b) Naturality: for any T ∈ L(V), v ∈ V, and φ ∈ V′, evaluate ((T″ o Λ)(v))(φ) = (T″(Λ v))(φ).", t => {
      t.to(L, { sq: 1 }, { dur: 1.1 });
      F.say(t, n, "= ((Λ v) ∘ T′)(φ) = (Λ v)(T′(φ)) = (T′(φ))(v) = φ(Tv) = ((Λ ∘ T)(v))(φ).");
    });
    s.step("3F.32(c) Isomorphism when dim V &lt; ∞: if v ≠ 0, Exercise 3F.3 gives φ ∈ V′ with φ(v) = 1, so (Λ v)(φ) = 1 and Λ v ≠ 0.", t => {
      t.to(L, { inj: 1 }, { dur: 1.0 });
      F.say(t, n, "Thus Λ is injective; since dim V″ = dim V′ = dim V (3.111 twice), Λ is an isomorphism.");
    });
    s.step("3F.30 Payoff: given any basis φ<sub>1</sub>, …, φ<sub>n</sub> of V′, let Φ<sub>1</sub>, …, Φ<sub>n</sub> ∈ V″ be its dual basis.", t => {
      t.to(L, { pre: 1 }, { dur: 1.1 });
      F.say(t, n, 'Pull back along isomorphism Λ: set v_{j} = Λ^{−1}(Φ_{j}) in V for j = 1, …, n; these form a basis of V.');
    });
    s.step('3F.30 Check dual pairing: φ<sub>k</sub>(v<sub>j</sub>) = (Λ v<sub>j</sub>)(φ<sub>k</sub>) = Φ<sub>j</sub>(φ<sub>k</sub>) = δ<sub>j,k</sub>', t => {
      t.to(L, { del: 1 }, { dur: 1.0 });
      F.say(t, n, 'Hence φ_{1}, …, φ_{n} is literally the dual basis of v_{1}, …, v_{n}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3F.31
  (function () {
    if (!document.getElementById('s-3f31-subspace-dual-quotient')) return;
    const s = new Scene('#s-3f31-subspace-dual-quotient');
    F.title(s, "Exercise 3F.31 in V = R^{2}, U = x-axis:  restriction i′ : V′ → U′ and V′/U^{0} ≅ U′");
    const PV = plane({ x: 40, y: 96, w: 268, h: 236, xr: [-2.2, 2.2], yr: [-2, 2] });
    const PD = plane({ x: 352, y: 92, w: 340, h: 228, xr: [-3.2, 3.2], yr: [-2.1, 2.1] });
    const UY = 392, UX = numline(PD.X(-3.2), PD.X(3.2), -3.2, 3.2);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: V, U and the level lines of phi = 2x + y
      panel(ctx, 24, 50, 300, 422, { title: 'V = R^{2},  U = span(1, 0)', color: K.v });
      PV.draw(ctx);
      clipP(ctx, PV, () => {
        for (let k = -5; k <= 5; k++) seg(ctx, PV.X((k + 3) / 2), PV.Y(-3), PV.X((k - 3) / 2), PV.Y(3), K.phi, { width: 1.4 });
        fade(ctx, p.nat, () => { for (let k = -5; k <= 5; k++) seg(ctx, PV.X((k - 3) / 2), PV.Y(-3), PV.X((k + 3) / 2), PV.Y(3), C.MAROON_A, { width: 1.4, dash: [5, 4] }); });
        seg(ctx, PV.X(-3), PV.Y(0), PV.X(3), PV.Y(0), K.U, { width: 5 });
      });
      for (let k = -2; k <= 2; k++) { dot(ctx, PV.X(k), PV.Y(0), K.hi, 3.5); }
      tx(ctx, 'U', PV.X(2.05), PV.Y(0) - 12, { size: 16, color: K.U, bold: true, align: 'right' });
      for (const k of [-2, 2]) tx(ctx, 'φ = ' + k, PV.X(k / 2) + (k > 0 ? 6 : -6), PV.Y(0) + 18, { size: 13, color: K.hi, align: k > 0 ? 'left' : 'right' });
      mth(ctx, 'φ(x, y) = 2x + y', 174, 362, K.phi, { align: 'center' });
      mth(ctx, 'i′(φ) = φ|_{U} :  (t, 0) ↦ 2t', 174, 392, K.w, { align: 'center' });
      fade(ctx, p.nat, () => {
        mth(ctx, 'χ(x, y) = 2x - y  (dashed)', 174, 422, C.MAROON_A, { align: 'center' });
        sans(ctx, 'same values on U', 174, 450, K.hi, { align: 'center' });
      });
      fade(ctx, 1 - p.nat, () => sans(ctx, 'U meets the level lines of φ at t = k/2', 174, 436, C.GREY_B, { align: 'center' }));

      // ---- right: V' as the (a, b) plane and U' as a line
      panel(ctx, 336, 50, 600, 422, { title: "V′ (φ = ax + by at (a, b))  and  U′ (ρ at ρ(1, 0))", color: K.phi });
      PD.draw(ctx);
      tx(ctx, 'a', PD.x + PD.w - 4, PD.Y(0) - 10, { size: 13, color: C.GREY_B, align: 'right' });
      tx(ctx, 'b', PD.X(0) + 10, PD.y + 10, { size: 13, color: C.GREY_B, align: 'left' });
      // cosets phi + U^0 are the vertical lines a = const
      fade(ctx, p.cos, () => clipP(ctx, PD, () => { for (let k = -3; k <= 3; k++) if (k) seg(ctx, PD.X(k), PD.y, PD.X(k), PD.y + PD.h, C.PURPLE, { width: k === 2 ? 3 : 1.6, dash: [6, 4] }); }));
      fade(ctx, p.cos, () => tx(ctx, 'φ + U^{0}', PD.X(2) + 6, PD.y + 16, { size: 14, color: C.PURPLE, align: 'left' }));
      // U^0 = the b-axis
      fade(ctx, 0.35 + 0.65 * p.nul, () => {
        seg(ctx, PD.X(0), PD.y, PD.X(0), PD.y + PD.h, K.bad, { width: 4 });
        tx(ctx, 'U^{0} = null i′', PD.X(0) - 14, PD.y + 16, { size: 14, color: K.bad, align: 'right' });
      });
      // U' line
      seg(ctx, UX(-3.2), UY, UX(3.2), UY, K.w, { width: 2 + 3 * p.rng });
      for (let k = -3; k <= 3; k++) { seg(ctx, UX(k), UY - 5, UX(k), UY + 5, K.w, { width: 1.5 }); tx(ctx, String(k), UX(k), UY + 18, { size: 13, color: C.GREY_B }); }
      tx(ctx, "U′", UX(3.2) + 8, UY + 4, { size: 15, color: K.w, align: 'left', bold: true });
      fade(ctx, p.rng, () => sans(ctx, 'range i′ = U′', UX(-3.2), UY - 16, K.w, { bold: true }));
      // phi and its image
      dot(ctx, PD.X(2), PD.Y(1), K.phi, 6);
      tx(ctx, 'φ', PD.X(2) + 10, PD.Y(1) - 6, { size: 15, color: K.phi, align: 'left' });
      vec(ctx, PD.X(2), PD.Y(1) + 8, UX(2), UY - 8, K.T, { width: 2.2, dash: [6, 4], u: 1 });
      dot(ctx, UX(2), UY, K.w, 6);
      tx(ctx, "i′", PD.X(2) + 8, (PD.Y(1) + UY) / 2 + 30, { size: 14.5, color: K.T, align: 'left' });
      fade(ctx, p.nul, () => {
        dot(ctx, PD.X(0), PD.Y(1), K.bad, 5); dot(ctx, PD.X(0), PD.Y(-1), K.bad, 5);
        tx(ctx, 'ψ = y', PD.X(0) + 8, PD.Y(1) - 8, { size: 14, color: K.bad, align: 'left' });
        vec(ctx, PD.X(0), PD.Y(-1) + 8, UX(0), UY - 8, K.bad, { width: 2, dash: [4, 4] });
        dot(ctx, UX(0), UY, K.bad, 5.5);
      });
      fade(ctx, p.nat, () => {
        dot(ctx, PD.X(2), PD.Y(-1), C.MAROON_A, 6);
        tx(ctx, 'χ', PD.X(2) + 10, PD.Y(-1) + 4, { size: 15, color: C.MAROON_A, align: 'left' });
        vec(ctx, PD.X(2), PD.Y(1) - 2, PD.X(2), PD.Y(-1) + 8, K.bad, { width: 2, head: 8 });
      });
      // right column text
      const X0 = 816;
      const t1 = 1 - p.nul, t2 = p.nul * (1 - p.rng), t3 = p.rng * (1 - p.cos), t4 = p.cos * (1 - p.nat), t5 = p.nat;
      const col = (a, lines) => fade(ctx, a, () => lines.forEach(([str, c, f], i) => tx(ctx, str, X0, 108 + i * 30, { size: 13.5, font: f || 'sans', color: c })));
      col(t1, [['i : U → V,  i(u) = u', K.T, 'math'], ['(i′φ)(u) = φ(i(u)) = φ(u)', K.T, 'math'], ['i′ forgets φ off U', C.GREY_A], ['φ = (2, 1) ↦ 2', K.w, 'math']]);
      col(t2, [['i′φ = 0  ⇔  φ = 0 on U', K.bad, 'math'], ['⇔  a = 0', K.bad, 'math'], ['null i′ = U^{0}', K.bad, 'math'], ['the b-axis, in any dimension', C.GREY_A]]);
      col(t3, [['i injective (null i = {0})', K.v], ['so i′ is surjective (3.131)', K.w], ['every a ∈ R is some φ|_{U}', C.GREY_A], ['needs dim V < ∞', C.GREY_B]]);
      col(t4, [['3.107 for i′ : V′ → U′', K.T], ['each coset φ + U^{0} is', C.GREY_A], ['one vertical line a = const', C.PURPLE], ['i′~ : V′/U^{0} ≅ U′', K.s, 'math']]);
      col(t5, [['i′~(φ + U^{0}) = φ|_{U}', K.s, 'math'], ['χ = 2x - y:  χ - φ = -2y ∈ U^{0}', K.bad, 'math'], ['same restriction (t, 0) ↦ 2t', K.hi], ['no basis was chosen', K.s]]);
    }, { nul: 0, rng: 0, cos: 0, nat: 0 });
    const n = F.note(s, "So i′(φ) = φ|_{U} simply restricts each functional on V to the subspace U.");
    s.step("3F.31 Setup: let i : U → V be i(u) = u; then for any φ ∈ V′ and u ∈ U, (i′(φ))(u) = φ(i(u)) = φ(u).", t => {
      F.say(t, n, "So i′(φ) = φ|_{U} simply restricts each functional on V to the subspace U.");
    });
    s.step("3F.31(a) (Valid in all dimensions): φ ∈ null i′ ⇔ i′(φ) = 0 in U′ ⇔ φ(u) = 0 for every u ∈ U ⇔ φ ∈ U<sup>0</sup>.", t => {
      t.to(L, { nul: 1 }, { dur: 1.0 });
      F.say(t, n, "Hence null i′ = U^{0}.");
    });
    s.step('3F.31(b) Assume V is finite-dimensional: because i : U → V is injective (null i = {0})', t => {
      t.to(L, { rng: 1 }, { dur: 1.0 });
      F.say(t, n, "Theorem 3.131 (or Exercise 3A.13) proves i′ : V′ → U′ is surjective, so range i′ = U′.");
    });
    s.step("3F.31(c) Apply the First Isomorphism Theorem 3.107 to i′ : V′ → U′", t => {
      t.to(L, { cos: 1 }, { dur: 1.1 });
      F.say(t, n, "Induced map i′~ : V′/(null i′) → range i′ is an isomorphism from V′/U^{0} onto U′.");
    });
    s.step("Why 'natural'? i'~(φ + U<sup>0</sup>) = φ|<sub>U</sub> uses zero arbitrary basis choices in V or U", t => {
      t.to(L, { nat: 1 }, { dur: 1.1 });
      F.say(t, n, 'Two functionals on V have the same restriction to U iff their difference lies in U^{0}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3F.33
  (function () {
    if (!document.getElementById('s-3f33-quotient-dual-annihilator')) return;
    const s = new Scene('#s-3f33-quotient-dual-annihilator');
    F.title(s, "Exercise 3F.33 in V = R^{2}, U = x-axis:  π′(τ) = τ ∘ π gives (V/U)′ ≅ U^{0}");
    const PV = plane({ x: 40, y: 92, w: 270, h: 250, xr: [-2.4, 2.4], yr: [-2.5, 2.5] });
    const QX = 404, FX = 540;                     // the line V/U and the line F, both vertical
    const QY = c => PV.Y(c);                      // coset (x, c) + U drawn at the height of y = c
    const FY = c => 218 - c * 30;                 // value of tau
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 24, 50, 584, 422, { title: 'π : V → V/U,   τ : V/U → F,   π′(τ) = τ ∘ π', color: K.U });
      PV.draw(ctx);
      tx(ctx, 'V', PV.X(-1.15), PV.y + 10, { size: 16, color: K.v, bold: true });
      clipP(ctx, PV, () => {
        for (let c = -2; c <= 2; c++) if (c) seg(ctx, PV.X(-3), PV.Y(c), PV.X(3), PV.Y(c), p.lev > 0.5 ? K.phi : C.PURPLE, { width: 1.6, dash: [6, 4] });
        seg(ctx, PV.X(-3), PV.Y(0), PV.X(3), PV.Y(0), K.U, { width: 4 + 2 * p.h1 });
      });
      tx(ctx, 'U', PV.X(-2.25), PV.Y(0) - 12, { size: 15, color: K.U, bold: true, align: 'left' });
      fade(ctx, p.lev, () => { for (const c of [-2, -1, 1, 2]) tx(ctx, 'φ = ' + 2 * c, PV.X(-2.3), PV.Y(c) - 10, { size: 13, color: K.phi, align: 'left' }); });
      // V/U
      seg(ctx, QX, QY(-2.2), QX, QY(2.2), K.U, { width: 2 });
      tx(ctx, 'V/U', QX, PV.y - 4, { size: 15, color: K.U, bold: true });
      for (let c = -2; c <= 2; c++) {
        const z = c === 0;
        dot(ctx, QX, QY(c), z && p.h1 > 0.5 ? K.hi : K.U, z ? 6 : 5);
        tx(ctx, z ? '0 + U = U' : '(0, ' + c + ') + U', PV.X(2.35), QY(c) + 13, { size: 13, color: z && p.h1 > 0.5 ? K.hi : K.U, align: 'right' });
      }
      // F
      seg(ctx, FX, FY(-4.6), FX, FY(4.6), K.s, { width: 2 });
      tx(ctx, 'F', FX, FY(4.6) - 14, { size: 15, color: K.s, bold: true });
      for (let c = -4; c <= 4; c += 2) { seg(ctx, FX - 5, FY(c), FX + 5, FY(c), K.s, { width: 1.5 }); tx(ctx, String(c), FX + 10, FY(c), { size: 13, color: C.GREY_B, align: 'left' }); }
      // pi arrows from points of V to the cosets
      const pts = [[0.2, 2], [-0.8, 1], [0.5, -1], [-1.5, -2]];
      fade(ctx, 0.3 + 0.7 * p.inj, () => pts.forEach(([x, y]) => {
        dot(ctx, PV.X(x), PV.Y(y), K.v, 4.5);
        bow(ctx, PV.X(x) + 6, PV.Y(y), QX - 6, QY(y), K.T, { bend: -10, width: 1.6, head: 7 });
      }));
      fade(ctx, p.inj * (1 - p.h1), () => sans(ctx, 'π is onto: every coset is hit', PV.X(0), PV.y + PV.h + 22, K.T, { align: 'center' }));
      // tau: either the zero functional (step 2) or tau(c) = 2c
      const zero = p.inj * (1 - p.h1);
      for (let c = -2; c <= 2; c++) {
        const target = c === 0 ? 0 : 2 * c;
        fade(ctx, 1 - zero, () => vec(ctx, QX + 8, QY(c), FX - 8, FY(target), c === 0 && p.h1 > 0.5 ? K.hi : K.phi, { width: 1.8, head: 8 }));
        fade(ctx, zero, () => vec(ctx, QX + 8, QY(c), FX - 8, FY(0), K.bad, { width: 1.8, head: 8 }));
      }
      fade(ctx, 1 - zero, () => tx(ctx, 'τ', (QX + FX) / 2, 372, { size: 15, color: K.phi }));
      fade(ctx, zero, () => tx(ctx, 'τ ∘ π = 0', (QX + FX) / 2, 372, { size: 14.5, color: K.bad }));
      fade(ctx, p.h1, () => {
        for (const x of [-1.6, 0.7, 1.8]) { dot(ctx, PV.X(x), PV.Y(0), K.hi, 4.5); }
        bow(ctx, PV.X(1.8) + 4, PV.Y(0) - 4, QX - 8, QY(0) - 4, K.hi, { bend: -14, width: 1.8, head: 7 });
        sans(ctx, 'every u ∈ U lands on 0 + U', PV.X(0), PV.y + PV.h + 22, K.hi, { align: 'center' });
      });
      fade(ctx, (1 - p.inj) * (1 - p.h1), () => sans(ctx, 'cosets (0, c) + U are the dashed horizontal lines', PV.X(0) + 20, PV.y + PV.h + 22, C.PURPLE, { align: 'center' }));
      const bl = 404;
      const lineA = (a, str, col) => fade(ctx, a, () => mth(ctx, str, 316, bl, col, { align: 'center' }));
      lineA(1 - p.inj, 'τ(v + U) = 2 · (second coordinate of v)', K.phi);
      lineA(p.inj * (1 - p.h1), 'τ(v + U) = τ(π(v)) = (τ ∘ π)(v) = 0 for every v', K.bad);
      lineA(p.h1 * (1 - p.lev), '(π′τ)(u) = τ(u + U) = τ(0 + U) = 0', K.hi);
      lineA(p.lev * (1 - p.iso), 'φ = 2y ∈ U^{0} is constant on every coset', K.phi);
      lineA(p.iso, 'τ ↦ τ ∘ π is one-to-one and onto U^{0}', K.s);
      const lineB = (a, str, col) => fade(ctx, a, () => sans(ctx, str, 316, bl + 34, col, { align: 'center' }));
      lineB(1 - p.inj, 'so τ ∘ π = φ with φ(x, y) = 2y', K.phi);
      lineB(p.inj * (1 - p.h1), 'so τ = 0: π′ is injective', K.bad);
      lineB(p.h1 * (1 - p.lev), 'so π′τ ∈ U^{0}', K.hi);
      lineB(p.lev * (1 - p.iso), 'so τ(v + U) = φ(v) is well defined, φ = τ ∘ π', K.phi);
      lineB(p.iso, 'no finite dimension and no basis used', K.s);

      // ---- right: the statement, step by step
      panel(ctx, 620, 50, 316, 422, { title: "π′ : (V/U)′ → V′", color: K.phi });
      const X0 = 778;
      const rows = [
        ['π(v) = v + U  is onto', K.U, 1],
        ["π′(τ) = τ ∘ π", K.phi, 1],
        ['(a)  π′τ = 0  ⇒  τ = 0', K.bad, p.inj],
        ["(b1)  range π′ ⊆ U^{0}", K.hi, p.h1],
        ["(b2)  U^{0} ⊆ range π′", K.phi, p.lev],
        ["(c)  π′ : (V/U)′ ≅ U^{0}", K.s, p.iso]
      ];
      rows.forEach(([str, col, a], i) => fade(ctx, 0.25 + 0.75 * a, () => tx(ctx, str, X0, 104 + i * 44, { size: 15, color: col })));
      fade(ctx, 1 - p.inj, () => sans(ctx, 'no dimension count is used', X0, 380, K.s, { align: 'center', bold: true }));
      fade(ctx, 1 - p.inj, () => sans(ctx, 'V, U, V/U may be infinite-dimensional', X0, 406, C.GREY_A, { align: 'center' }));
      fade(ctx, p.lev * (1 - p.iso), () => sans(ctx, 'by 3E.19 with W = F', X0, 394, C.GREY_A, { align: 'center' }));
      fade(ctx, p.iso, () => {
        sans(ctx, 'partner of 3F.31:', X0, 380, C.GREY_A, { align: 'center' });
        mth(ctx, "U′ ≅ V′/U^{0},   (V/U)′ ≅ U^{0}", X0, 408, K.s, { align: 'center' });
      });
    }, { inj: 0, h1: 0, lev: 0, iso: 0 });
    const n = F.note(s, '(So we avoid 3.129 and 3.130, which assume fin-dim, and prove each part directly.)');
    s.step('3F.33 Remarkable generality: no finite-dimensionality is assumed on V, U, or V/U', t => {
      F.say(t, n, '(So we avoid 3.129 and 3.130, which assume fin-dim, and prove each part directly.)');
    });
    s.step("3F.33(a) Injectivity of π′ : (V/U)′ → V′: suppose τ ∈ (V/U)′ satisfies π′(τ) = τ ∘ π = 0.", t => {
      t.to(L, { inj: 1 }, { dur: 1.0 });
      F.say(t, n, 'For any coset v + U ∈ V/U, τ(v + U) = τ(π(v)) = (τ ∘ π)(v) = 0 → τ = 0, so π′ is injective.');
    });
    s.step("3F.33(b) Half 1 (range π′ ≤ U<sup>0</sup>): for any τ ∈ (V/U)′ and u ∈ U, (π′(τ))(u) = τ(u + U) = τ(0 + U) = 0.", t => {
      t.to(L, { h1: 1 }, { dur: 1.0 });
      F.say(t, n, "Hence π′(τ) lies in U^{0}.");
    });
    s.step("3F.33(b) Half 2 (U<sup>0</sup> ≤ range π′): take any φ ∈ U<sup>0</sup>; by 3F.19, U ≤ null φ", t => {
      t.to(L, { lev: 1 }, { dur: 1.0 });
      F.say(t, n, "By Exercise 3E.19 (with W = F), exists τ ∈ L(V/U, F) = (V/U)′ with φ = τ ∘ π = π′(τ).");
    });
    s.step("3F.33(c): Restricting the codomain of injective linear map π′ to its range U<sup>0</sup> gives an isomorphism (V/U)′ → U<sup>0</sup>.", t => {
      t.to(L, { iso: 1 }, { dur: 1.0 });
      F.say(t, n, "Completes the natural duality pair: (U)′ ≅ V′/U^{0} (fin-dim) and (V/U)′ ≅ U^{0} (all dimensions).");
    });
    s.done();
  })();
})();
