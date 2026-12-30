/* Axler, Linear Algebra Done Right 4e, ch03x2 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, clamp } = F;
  // Colour key of the book: vector blue, image teal, map gold, scalar green, subspace purple,
  // polynomial orange, failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };

  // The graph of f on [a, b] in plane P, clipped to the plane's box.
  function curve(ctx, P, f, a, b, color, o = {}) {
    const u = o.u ?? 1;
    if (u <= 0.001) return;
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.lineJoin = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    const n = 160, e = a + (b - a) * u;
    for (let i = 0; i <= n; i++) {
      const x = a + (e - a) * i / n, y = f(x);
      if (i === 0) ctx.moveTo(P.X(x), P.Y(y)); else ctx.lineTo(P.X(x), P.Y(y));
    }
    ctx.stroke();
    ctx.restore();
  }

  // A full line through point q with direction d, clipped to the plane's box.
  function line(ctx, P, q, d, color, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    seg(ctx, P.X(q[0] - 20 * d[0]), P.Y(q[1] - 20 * d[1]), P.X(q[0] + 20 * d[0]), P.Y(q[1] + 20 * d[1]), color, o);
    ctx.restore();
  }

  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }

  // A labelled point inside a set picture.
  function pt(ctx, x, y, label, color, o = {}) {
    dot(ctx, x, y, color, o.r ?? 5, o);
    if (label) tx(ctx, label, x + (o.dx ?? 10), y + (o.dy ?? 0), { size: o.size ?? 15, color: o.lc || color, align: o.align || 'left' });
  }

  // ---------------------------------------------------------------- Scene 1: 3A.10 and 3A.11
  (function () {
    if (!document.getElementById('s-3a10-3a11-comp-and-center')) return;
    const s = new Scene('#s-3a10-3a11-comp-and-center');
    F.title(s, 'Exercises 3A.10-3A.11: left composition q ∘ p is not linear, and the operators that commute with all S');
    const A = plane({ x: 182, y: 86, w: 262, h: 262, xr: [-0.45, 1.85], yr: [-0.7, 4.7], equal: false, ticks: { x: [1], y: [1, 2, 4] }, xlab: 'x' });
    const B = plane({ x: 496, y: 84, w: 418, h: 272, xr: [-2.4, 3.6], yr: [-0.7, 3.3] });
    // colour legend left of the graph
    const legend = (ctx, rows) => rows.forEach(([lab, col, dash], i) => {
      const y = 104 + i * 28;
      seg(ctx, 44, y, 70, y, col, { width: 2.6, dash });
      tx(ctx, lab, 77, y, { color: col, size: 14.5, align: 'left' });
    });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3A.10
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 420, { title: '3A.10: Tp = q ∘ p on P(R)', color: K.bad });
        A.draw(ctx);
        // q(x) = 1: the zero polynomial goes to the constant 1
        fade(ctx, 1 - p.q2, () => {
          seg(ctx, A.X(-0.45), A.Y(0), A.X(1.85), A.Y(0), K.v, { width: 4 });
          legend(ctx, [['p = 0', K.v, []], ['Tp = 1', K.p, []]]);
          curve(ctx, A, () => 1, -0.45, 1.85, K.p, { width: 3 });
          tx(ctx, 'T(0) = q ∘ 0 = 1', A.X(0.35), A.Y(1) - 16, { color: K.p, size: 15, align: 'left' });
          vec(ctx, A.X(0.2), A.Y(0) - 4, A.X(0.2), A.Y(1) + 6, K.T, { width: 2.2, head: 8 });
          tx(ctx, 'T', A.X(0.2) - 8, A.Y(0.5), { color: K.T, size: 15, align: 'right' });
          tx(ctx, 'q(x) = 1:  (T0)(x) = q(0(x)) = q(0) = 1', 245, 384, { size: 15, color: C.GREY_A });
          tx(ctx, 'T(0) = 1 ≠ 0, but every linear map sends 0 to 0 (3.10)', 245, 414, { size: 14, font: 'sans', color: K.bad });
        });
        // q(x) = x^2 with p(x) = x
        fade(ctx, p.q2, () => {
          curve(ctx, A, x => x, -0.45, 1.85, K.v, { width: 2.4 });
          curve(ctx, A, x => x * x, -0.45, 1.85, K.p, { width: 2.6 });
          curve(ctx, A, x => 2 * x * x, -0.45, 1.85, K.p, { width: 2.2, dash: [7, 5] });
          curve(ctx, A, x => 4 * x * x, -0.45, 1.85, K.bad, { width: 2.6 });
          legend(ctx, [['p = x', K.v, []], ['Tp = x^{2}', K.p, []], ['2Tp = 2x^{2}', K.p, [7, 5]], ['T(2p) = 4x^{2}', K.bad, []]]);
          // compare at x = 1
          seg(ctx, A.X(1), A.Y(0), A.X(1), A.Y(4), C.GREY_C, { width: 1.2, dash: [3, 4] });
          dot(ctx, A.X(1), A.Y(2), K.p, 6); tx(ctx, '2', A.X(1) + 10, A.Y(2) + 2, { color: K.p, size: 15, align: 'left' });
          dot(ctx, A.X(1), A.Y(4), K.bad, 6); tx(ctx, '4', A.X(1) + 10, A.Y(4) + 2, { color: K.bad, size: 15, align: 'left' });
          tx(ctx, 'q(x) = x^{2} (so q(0) = 0), p(x) = x, λ = 2', 245, 384, { size: 15, color: C.GREY_A });
          tx(ctx, 'at x = 1:  T(2p)(1) = 4 ≠ 2 = 2(Tp)(1)', 245, 414, { size: 15, color: K.bad });
          tx(ctx, 'p ↦ q ∘ p is linear only when q(x) = cx', 245, 446, { size: 14, font: 'sans', color: K.s });
        });
      });
      // ---- right: 3A.11
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 52, 450, 420, { title: '3A.11: ST = TS for every S exactly when T = λI', color: K.T });
        B.draw(ctx);
        const O = [B.X(0), B.Y(0)];
        // (=>) T = 2I, S = rotation by 90 degrees, v = (1, 0.5)
        fade(ctx, 1 - p.d, () => {
          vec(ctx, ...O, B.X(1), B.Y(0.5), K.v); tx(ctx, 'v', B.X(1) + 4, B.Y(0.5) + 16, { color: K.v, size: 15, align: 'left' });
          vec(ctx, ...O, B.X(2), B.Y(1), K.w, { width: 2.4 }); tx(ctx, 'Tv = 2v', B.X(2) + 8, B.Y(1) + 4, { color: K.w, size: 15, align: 'left' });
          vec(ctx, ...O, B.X(-0.5), B.Y(1), K.v); tx(ctx, 'Sv', B.X(-0.5) - 8, B.Y(1) + 6, { color: K.v, size: 15, align: 'right' });
          vec(ctx, ...O, B.X(-1), B.Y(2), K.w, { width: 2.4 });
          bow(ctx, B.X(2), B.Y(1) - 6, B.X(-1) + 8, B.Y(2) - 4, K.T, { bend: 34, width: 1.8, dash: [5, 4] });
          tx(ctx, 'S', B.X(0.7), B.Y(2.55), { color: K.T, size: 15 });
          bow(ctx, B.X(-0.5) - 4, B.Y(1) - 4, B.X(-1) - 2, B.Y(2) + 10, K.T, { bend: 12, width: 1.8, dash: [5, 4] });
          tx(ctx, 'T', B.X(-0.95) - 14, B.Y(1.45), { color: K.T, size: 15, align: 'right' });
          dot(ctx, B.X(-1), B.Y(2), p.hl > 0.5 ? K.hi : K.w, 6 + 2 * p.hl);
          tx(ctx, 'S(Tv) = T(Sv) = (-1, 2)', B.X(-1) - 10, B.Y(2) - 18, { color: p.hl > 0.5 ? K.hi : K.w, size: 14.5, align: 'left' });
          tx(ctx, 'T = 2I, S = rotation by 90°, v = (1, 0.5)', 705, 384, { size: 14.5, color: C.GREY_A });
          tx(ctx, '(ST)v = S(λv) = λ(Sv) = (TS)v', 705, 414, { size: 15, color: K.s });
          tx(ctx, 'scalars pass through every linear S', 705, 444, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
        // Step 1 of (<=): v, Tv independent gives an S that does not commute
        fade(ctx, p.d * (1 - p.c), () => {
          const v = [1.6, 0], Tv = [0.6, 1.8];
          vec(ctx, ...O, B.X(v[0]), B.Y(v[1]), K.v); tx(ctx, 'v', B.X(v[0]) + 8, B.Y(v[1]) + 14, { color: K.v, size: 15, align: 'left' });
          vec(ctx, ...O, B.X(Tv[0]), B.Y(Tv[1]), K.w); tx(ctx, 'Tv', B.X(Tv[0]) + 8, B.Y(Tv[1]) - 4, { color: K.w, size: 15, align: 'left' });
          tx(ctx, 'basis v, Tv of V (n = 2 shown)', B.X(-2.2), B.Y(3.0), { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
          bow(ctx, B.X(Tv[0]) + 6, B.Y(Tv[1]) + 2, B.X(v[0]) + 2, B.Y(v[1]) - 8, K.T, { bend: -36, width: 2.2, u: p.d });
          tx(ctx, 'S(Tv) = v', B.X(2.35), B.Y(1.3), { color: K.T, size: 15, align: 'left' });
          bow(ctx, B.X(v[0]) - 6, B.Y(v[1]) + 6, B.X(0) + 6, B.Y(0) + 6, K.T, { bend: -22, width: 2, dash: [5, 4], u: p.d });
          tx(ctx, 'Sv = 0', B.X(0.8), B.Y(-0.6), { color: K.T, size: 15 });
          dot(ctx, ...O, K.bad, 6);
          tx(ctx, 'S: v ↦ 0, Tv ↦ v, u_{k} ↦ 0  (3.4)', 705, 384, { size: 14.5, color: K.T });
          tx(ctx, '(ST)v = S(Tv) = v ≠ 0 = T(0) = (TS)v', 705, 414, { size: 15, color: K.bad });
          tx(ctx, 'so v, Tv is dependent for every v', 705, 444, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
        // Step 2: one lambda for all v
        fade(ctx, p.c, () => {
          const u = [1.5, 0], w = [0.5, 1.5], uw = [2, 1.5], lam = 1.4;
          line(ctx, B, [0, 0], uw, K.U, { width: 1.4, dash: [6, 5] });
          tx(ctx, 'span(u + w)', B.X(-1.2), B.Y(-0.4), { size: 13.5, font: 'sans', color: K.U, align: 'right' });
          seg(ctx, B.X(u[0]), B.Y(u[1]), B.X(uw[0]), B.Y(uw[1]), C.GREY_C, { width: 1.2, dash: [3, 4] });
          seg(ctx, B.X(w[0]), B.Y(w[1]), B.X(uw[0]), B.Y(uw[1]), C.GREY_C, { width: 1.2, dash: [3, 4] });
          // hypothetical unequal scalings: Tu + Tw leaves the line of u + w
          fade(ctx, 1 - 0.4 * p.c2, () => {
            vec(ctx, ...O, B.X(1.4 * 1.5 + 0.8 * 0.5), B.Y(0.8 * 1.5), K.bad, { width: 2, dash: [6, 4], head: 8 });
            tx(ctx, 'λ_{u} ≠ λ_{w}: off the line', B.X(2.6), B.Y(-0.5), { color: K.bad, size: 13.5 });
          });
          vec(ctx, ...O, B.X(lam * uw[0]), B.Y(lam * uw[1]), K.w, { width: 2.6, u: p.c2 });
          fade(ctx, p.c2, () => tx(ctx, 'T(u + w) = 1.4(u + w)', B.X(lam * uw[0]) - 6, B.Y(lam * uw[1]) - 14, { color: K.w, size: 14.5, align: 'right' }));
          vec(ctx, ...O, B.X(u[0]), B.Y(u[1]), K.v); tx(ctx, 'u', B.X(u[0]) - 4, B.Y(u[1]) + 16, { color: K.v, size: 15 });
          vec(ctx, ...O, B.X(w[0]), B.Y(w[1]), K.v); tx(ctx, 'w', B.X(w[0]) - 8, B.Y(w[1]) - 6, { color: K.v, size: 15, align: 'right' });
          vec(ctx, ...O, B.X(uw[0]), B.Y(uw[1]), K.v, { width: 2.2 }); tx(ctx, 'u + w', B.X(uw[0]) + 8, B.Y(uw[1]) + 10, { color: K.v, size: 14.5, align: 'left' });
          tx(ctx, 'Tu = λ_{u}u,  Tw = λ_{w}w,  T(u + w) = λ_{u+w}(u + w)', 705, 384, { size: 14.5, color: C.GREY_A });
          tx(ctx, '(λ_{u} - λ_{u+w})u + (λ_{w} - λ_{u+w})w = 0', 705, 414, { size: 15, color: K.s });
          tx(ctx, 'u, w independent: λ_{u} = λ_{u+w} = λ_{w}, so T = λI', 705, 444, { size: 14, font: 'sans', color: K.s });
        });
      });
    }, { eA: 1, eB: 0, q2: 0, hl: 0, d: 0, c: 0, c2: 0 });
    const n = F.note(s, 'Then (T(0))(x) = q(0(x)) = 1 ≠ 0, violating Theorem 3.10 (T(0) = 0 for every linear map).');
    s.step('3A.10 Verdict: false. Take constant polynomial q(x) = 1 in P(R)', t => {
      F.say(t, n, 'Then (T(0))(x) = q(0(x)) = 1 ≠ 0, violating Theorem 3.10 (T(0) = 0 for every linear map).');
    });
    s.step('3A.10 Even if q(0) = 0 (e.g. q(x) = x<sup>2</sup>), homogeneity breaks: T(2x) = 4x<sup>2</sup> ≠ 2x<sup>2</sup> = 2 T(x)', t => {
      t.to(L, { q2: 1 }, { dur: 1.1 });
      F.say(t, n, '(In fact Tp = q ∘ p is linear iff q(x) = c·x is homogeneous of degree 1.)');
    });
    s.step('3A.11 (⇒): If T = λ I, then S(λ I)v = S(λ v) = λ(Sv) = (λ I)(Sv), so ST = TS for every S.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.to(L, { hl: 1 }, { dur: 0.6, delay: 0.6 });
      F.say(t, n, '3A.11 (⇐) Step 1: show v, Tv is linearly dependent for every v ∈ V.');
    });
    s.step('3A.11 If v, Tv were independent, extend via 2.32 to basis v, Tv, u<sub>3</sub>, …, u<sub>n</sub> of V', t => {
      t.to(L, { d: 1 }, { dur: 1.2 });
      F.say(t, n, 'By 3.4 define S ∈ L(V) with Sv = 0, S(Tv) = v, Su_{k} = 0 → (ST)v = v ≠ 0 = (TS)v, contradicting ST = TS.');
    });
    s.step('3A.11 Step 2: so Tv = λ<sub>v</sub> v for every v ≠ 0; if dim V ≥ 2, pick independent u, w', t => {
      t.to(L, { c: 1 }, { dur: 0.8 });
      t.to(L, { c2: 1 }, { dur: 1.0, delay: 0.9 });
      F.say(t, n, 'λ_{u} u + λ_{w} w = T(u + w) = λ_{u+w}(u + w) ⇒ λ_{u} = λ_{u+w} = λ_{w} by independence.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3A.12 and 3A.13
  (function () {
    if (!document.getElementById('s-3a12-3a13-bad-vs-good-extension')) return;
    const s = new Scene('#s-3a12-3a13-bad-vs-good-extension');
    F.title(s, 'Exercises 3A.12-3A.13: zero off the set U breaks additivity, zero on a complementary basis works');
    // V = R^2, U = span((2, 1)), W = R, S(t(2, 1)) = 1.5t
    const A = plane({ x: 40, y: 84, w: 262, h: 280, xr: [-2.2, 3.2], yr: [-1.6, 3.4] });
    const B = plane({ x: 500, y: 84, w: 420, h: 280, xr: [-2.2, 3.2], yr: [-1.6, 3.4] });
    const u = [2, 1], w = [-0.5, 1.5], uw = [1.5, 2.5];
    const NL = { x: 352, y0: 332, k: 62 }; // number line W = R: value v at y = y0 - k v
    const Yw = v => NL.y0 - NL.k * v;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3A.12
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 420, { title: '3A.12: T = S on U and T = 0 off U is not linear', color: K.bad });
        A.draw(ctx);
        const O = [A.X(0), A.Y(0)];
        line(ctx, A, [0, 0], u, K.U, { width: 3 });
        tx(ctx, 'U', A.X(-1.9), A.Y(-0.95) - 14, { color: K.U, size: 16 });
        tx(ctx, 'T = 0 everywhere off the purple line', 170, A.y + A.h + 16, { size: 13.5, font: 'sans', color: C.GREY_B });
        // the coset w + U stays off U
        fade(ctx, p.sum, () => {
          line(ctx, A, w, u, K.bad, { width: 1.6, dash: [6, 5] });
          tx(ctx, 'w + U', A.X(-1.8), A.Y(0.35) - 12, { color: K.bad, size: 14.5, align: 'left' });
          seg(ctx, A.X(u[0]), A.Y(u[1]), A.X(uw[0]), A.Y(uw[1]), C.GREY_C, { width: 1.2, dash: [3, 4] });
          seg(ctx, A.X(w[0]), A.Y(w[1]), A.X(uw[0]), A.Y(uw[1]), C.GREY_C, { width: 1.2, dash: [3, 4] });
          vec(ctx, ...O, A.X(uw[0]), A.Y(uw[1]), K.bad, { width: 2.6, u: p.sum });
          tx(ctx, 'u + w ∉ U', A.X(uw[0]) - 6, A.Y(uw[1]) - 18, { color: K.bad, size: 15, align: 'right' });
        });
        vec(ctx, ...O, A.X(u[0]), A.Y(u[1]), K.v); tx(ctx, 'u ∈ U', A.X(u[0]) + 2, A.Y(u[1]) + 20, { color: K.v, size: 15 });
        vec(ctx, ...O, A.X(w[0]), A.Y(w[1]), K.v); tx(ctx, 'w ∉ U', A.X(w[0]) - 8, A.Y(w[1]) - 6, { color: K.v, size: 15, align: 'right' });
        // W = R as a number line
        seg(ctx, NL.x, Yw(-0.6), NL.x, Yw(3.3), C.GREY_C, { width: 1.6 });
        tx(ctx, 'W = R', NL.x, Yw(3.3) - 14, { size: 14, color: K.w });
        for (const v of [0, 1, 2, 3]) { seg(ctx, NL.x - 5, Yw(v), NL.x + 5, Yw(v), C.GREY_C, { width: 1.4 }); tx(ctx, String(v), NL.x - 10, Yw(v), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' }); }
        dot(ctx, NL.x, Yw(1.5), K.w, 6); tx(ctx, 'Tu = Su = 1.5', NL.x + 10, Yw(1.5), { size: 14, color: K.w, align: 'left' });
        dot(ctx, NL.x, Yw(0), K.w, 6); tx(ctx, 'Tw = 0', NL.x + 10, Yw(0) - 10, { size: 14, color: K.w, align: 'left' });
        fade(ctx, p.cmp, () => {
          dot(ctx, NL.x, Yw(0), K.bad, 7 + p.cmp);
          tx(ctx, 'T(u + w) = 0', NL.x + 10, Yw(0) + 12, { size: 14, color: K.bad, align: 'left' });
          tx(ctx, 'Tu + Tw', NL.x + 10, Yw(1.5) + 20, { size: 14, color: K.hi, align: 'left' });
          vec(ctx, NL.x - 16, Yw(0) - 4, NL.x - 16, Yw(1.5) + 4, K.bad, { width: 1.8, head: 7 });
          vec(ctx, NL.x - 16, Yw(1.5) + 4, NL.x - 16, Yw(0) - 4, K.bad, { width: 1.8, head: 7 });
          tx(ctx, '≠', NL.x - 28, Yw(0.75), { size: 18, color: K.bad, align: 'right' });
        });
        // the algebra under the picture
        fade(ctx, 1 - p.sum, () => {
          tx(ctx, 'U = span((2, 1)),  S(t(2, 1)) = 1.5t,  u = (2, 1)', 245, 410, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'Su = 1.5 ≠ 0;  w = (-0.5, 1.5) ∉ U since U ≠ V', 245, 440, { size: 14.5, color: C.GREY_A });
        });
        fade(ctx, p.sum * (1 - p.cmp), () => {
          tx(ctx, 'if u + w ∈ U then w = (u + w) - u ∈ U: false', 245, 410, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'so u + w = (1.5, 2.5) ∉ U and T(u + w) = 0', 245, 440, { size: 14.5, color: K.bad });
        });
        fade(ctx, p.cmp, () => {
          tx(ctx, 'T(u + w) = 0,  Tu + Tw = Su + 0 = 1.5', 245, 410, { size: 15, color: C.GREY_A });
          tx(ctx, '0 ≠ 1.5: additivity fails, T is not linear', 245, 440, { size: 14.5, font: 'sans', color: K.bad });
        });
      });
      // ---- right: 3A.13
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 52, 450, 420, { title: '3A.13: extend a basis of U, then apply 3.4', color: K.s });
        B.draw(ctx);
        const O = [B.X(0), B.Y(0)];
        // level lines of T: T(a u_1 + b v_1) = 1.5a, parallel to v_1
        fade(ctx, p.lev, () => {
          for (const a of [0.5, 1, 1.5, 2]) line(ctx, B, [a * u[0], a * u[1]], w, K.T, { width: a === 1 ? 2 : 1.2, dash: a === 1 ? [] : [5, 5] });
          for (const a of [0.5, 1, 1.5]) {
            const b = (2.95 - a) / 1.5, q = [a * u[0] + b * w[0], 2.95];
            tx(ctx, String(1.5 * a), B.X(q[0]) + 6, B.Y(q[1]) + 2, { size: 13.5, color: K.T, align: 'left' });
          }
          dot(ctx, B.X(u[0]), B.Y(u[1]), K.hi, 6);
          tx(ctx, 'Tu_{1} = Su_{1} = 1.5', B.X(u[0]) + 10, B.Y(u[1]) + 18, { size: 14.5, color: K.hi, align: 'left' });
        });
        line(ctx, B, [0, 0], u, K.U, { width: 3 });
        tx(ctx, 'U', B.X(-1.9), B.Y(-0.95) - 14, { color: K.U, size: 16 });
        fade(ctx, p.ext, () => {
          line(ctx, B, [0, 0], w, p.lev > 0.5 ? K.bad : C.GREY_C, { width: 2, dash: p.lev > 0.5 ? [] : [4, 5] });
          vec(ctx, ...O, B.X(w[0]), B.Y(w[1]), K.v, { u: p.ext });
          tx(ctx, 'v_{1}', B.X(w[0]) - 10, B.Y(w[1]) - 4, { color: K.v, size: 15, align: 'right' });
        });
        fade(ctx, p.lev, () => tx(ctx, 'null T = span(v_{1})', B.X(-0.75) - 8, B.Y(2.1), { size: 14, color: K.bad, align: 'right' }));
        vec(ctx, ...O, B.X(u[0]), B.Y(u[1]), K.v); tx(ctx, 'u_{1}', B.X(u[0]) + 4, B.Y(u[1]) - 14, { color: K.v, size: 15, align: 'left' });
        fade(ctx, 1 - p.ext, () => {
          tx(ctx, 'U finite-dim (2.25): basis u_{1}, .., u_{m} (m = 1 shown)', 705, 410, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'S is known only on U', 705, 440, { size: 14, font: 'sans', color: C.GREY_B });
        });
        fade(ctx, p.ext * (1 - p.lev), () => {
          tx(ctx, 'extend (2.32): u_{1}, .., u_{m}, v_{1}, .., v_{k} basis of V', 705, 410, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'here m = 1, k = 1: u_{1} = (2, 1), v_{1} = (-0.5, 1.5)', 705, 440, { size: 14.5, color: K.v });
        });
        fade(ctx, p.lev, () => {
          tx(ctx, 'T(au_{1} + bv_{1}) = a Su_{1} = 1.5a, constant on each gold line', 705, 410, { size: 14.5, color: K.T });
          tx(ctx, 'on U (b = 0) this is S(au_{1}): T extends S, and T is linear', 705, 440, { size: 14, font: 'sans', color: K.s });
        });
      });
    }, { eA: 1, eB: 0, sum: 0, cmp: 0, ext: 0, lev: 0 });
    const n = F.note(s, 'Pick u ∈ U with Su ≠ 0 (exists since S ≠ 0) and w ∈ V ∖ U (exists since U ≠ V).');
    s.step('3A.12 Why setting Tv = 0 for all v ∉ U is catastrophic: V ∖ U is closed under adding vectors of U', t => {
      F.say(t, n, 'Pick u ∈ U with Su ≠ 0 (exists since S ≠ 0) and w ∈ V ∖ U (exists since U ≠ V).');
    });
    s.step('3A.12 Check where u + w lives: if u + w were in U, then w = (u + w) − u would lie in U, which is false.', t => {
      t.to(L, { sum: 1 }, { dur: 1.1 });
      F.say(t, n, 'Therefore u + w ∉ U, so the piecewise definition assigns T(u + w) = 0.');
    });
    s.step('3A.12 Compare against Tu + Tw: since u ∈ U and w ∉ U, Tu + Tw = Su + 0 = Su ≠ 0', t => {
      t.to(L, { cmp: 1 }, { dur: 1.0 });
      F.say(t, n, 'Thus T(u + w) = 0 ≠ Su = Tu + Tw → T fails additivity and is not linear.');
    });
    s.step('3A.13 How to extend S ∈ L(U, W) linearly when V is finite-dimensional', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.to(L, { ext: 1 }, { dur: 1.0, delay: 0.6 });
      F.say(t, n, 'U is finite-dimensional (2.25); choose basis u_{1}, …, u_{m} of U and extend via 2.32 to a basis u_{1}, …, u_{m}, v_{1}, …, v_{k} of V.');
    });
    s.step('3A.13 Apply Linear Map Lemma 3.4: set Tu<sub>i</sub> = Su<sub>i</sub> (i = 1, …, m) and Tv<sub>j</sub> = 0 (j = 1, …, k)', t => {
      t.to(L, { lev: 1 }, { dur: 1.2 });
      F.say(t, n, 'For any u = sum c_{i} u_{i} ∈ U, Tu = sum c_{i} Tu_{i} = sum c_{i} Su_{i} = S(sum c_{i} u_{i}) = Su, so T extends S.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3A.14 and 3A.15
  (function () {
    if (!document.getElementById('s-3a14-3a15-infdim-and-dep-barrier')) return;
    const s = new Scene('#s-3a14-3a15-infdim-and-dep-barrier');
    F.title(s, 'Exercises 3A.14-3A.15: one map T_{k} per w_{k} makes L(V, W) infinite-dimensional; a dependent list blocks 3.4');
    const P = plane({ x: 494, y: 92, w: 236, h: 230, xr: [-0.5, 3], yr: [-0.5, 2.6] });
    const v1 = [2, 0.5], v2 = [0.5, 1.5], v3 = [2.5, 2];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3A.14
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 420, { title: '3A.14: T_{k} sends v_{1} to w_{k} and the other v_{j} to 0', color: K.T });
        blob(ctx, 115, 214, 62, 104, K.v, { fillAlpha: 0.07 });
        tx(ctx, 'V', 115, 98, { size: 18, color: K.v });
        tx(ctx, 'n = 3 shown', 115, 336, { size: 13, font: 'sans', color: C.GREY_B });
        const vy = [150, 210, 270];
        vy.forEach((y, i) => pt(ctx, 100, y, 'v_{' + (i + 1) + '}', K.v, { dx: -10, align: 'right' }));
        blob(ctx, 352, 222, 78, 118, K.w, { fillAlpha: 0.07 });
        tx(ctx, 'W (infinite-dim)', 352, 96, { size: 15, color: K.w });
        const wy = [134, 168, 202, 236];
        wy.forEach((y, i) => pt(ctx, 352, y, 'w_{' + (i + 1) + '}', K.w));
        tx(ctx, '⋮', 352, 268, { size: 18, color: K.w });
        pt(ctx, 352, 306, '0', C.GREY_A);
        // the maps T_1, T_2, T_3
        for (let k = 0; k < 3; k++) {
          const u = clamp(p.maps * 3 - k);
          bow(ctx, 106, 150, 343, wy[k], K.T, { bend: -14 + 18 * k, width: 2, u, head: 8 });
          fade(ctx, u, () => tx(ctx, 'T_{' + (k + 1) + '}', 296, wy[k] - 13, { size: 14.5, color: K.T }));
        }
        fade(ctx, p.maps, () => {
          bow(ctx, 106, 210, 344, 303, C.GREY_C, { bend: 22, width: 1.6, dash: [5, 4], head: 7 });
          bow(ctx, 106, 270, 344, 308, C.GREY_C, { bend: 12, width: 1.6, dash: [5, 4], head: 7 });
          tx(ctx, 'every T_{k}', 232, 318, { size: 13.5, color: C.GREY_B });
        });
        // the evaluation at v_1
        fade(ctx, 1 - p.maps, () => {
          tx(ctx, 'w_{1}, .., w_{m} independent for every m (2A.17)', 245, 390, { size: 14.5, color: K.w });
          tx(ctx, 'basis v_{1}, .., v_{n} of V, n ≥ 1', 245, 420, { size: 14.5, color: K.v });
        });
        fade(ctx, p.maps * (1 - p.ev), () => {
          tx(ctx, 'T_{k}(v_{1}) = w_{k},  T_{k}(v_{j}) = 0 for j = 2, .., n', 245, 390, { size: 14.5, color: K.T });
          tx(ctx, 'suppose a_{1}T_{1} + .. + a_{m}T_{m} = 0', 245, 420, { size: 14.5, color: C.GREY_A });
        });
        fade(ctx, p.ev, () => {
          tx(ctx, '0 = (a_{1}T_{1} + a_{2}T_{2} + a_{3}T_{3})(v_{1}) = a_{1}w_{1} + a_{2}w_{2} + a_{3}w_{3}', 245, 382, { size: 13.5, color: C.GREY_A });
          tx(ctx, '(a_{1}, a_{2}, a_{3}) =', 196, 424, { size: 15, color: K.s, align: 'right' });
          slots(ctx, 206, 406, ['0', '0', '0'], { cw: 40, ch: 34, color: K.s, textColor: K.s });
          tx(ctx, 'T_{1}, .., T_{m} independent', 245, 458, { size: 14, font: 'sans', color: K.s });
        });
      });
      // ---- right: 3A.15
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 52, 450, 420, { title: '3A.15: no T with Tv_{k} = w_{k} on a dependent list', color: K.bad });
        P.draw(ctx);
        const O = [P.X(0), P.Y(0)];
        seg(ctx, P.X(v1[0]), P.Y(v1[1]), P.X(v3[0]), P.Y(v3[1]), K.bad, { width: 1.3, dash: [4, 4] });
        seg(ctx, P.X(v2[0]), P.Y(v2[1]), P.X(v3[0]), P.Y(v3[1]), K.bad, { width: 1.3, dash: [4, 4] });
        vec(ctx, ...O, P.X(v1[0]), P.Y(v1[1]), K.v); tx(ctx, 'v_{1}', P.X(v1[0]) + 2, P.Y(v1[1]) + 18, { color: K.v, size: 15 });
        vec(ctx, ...O, P.X(v2[0]), P.Y(v2[1]), K.v); tx(ctx, 'v_{2}', P.X(v2[0]) - 8, P.Y(v2[1]) - 4, { color: K.v, size: 15, align: 'right' });
        vec(ctx, ...O, P.X(v3[0]), P.Y(v3[1]), K.v); tx(ctx, 'v_{3}', P.X(v3[0]) - 4, P.Y(v3[1]) - 14, { color: K.v, size: 15 });
        tx(ctx, 'V = R^{2}', P.X(-0.3), P.Y(2.45), { size: 14, color: K.v, align: 'left' });
        // W as a set with 0 and w
        blob(ctx, 842, 210, 70, 98, K.w, { fillAlpha: 0.07 });
        tx(ctx, 'W ≠ {0}', 842, 136, { size: 15, color: K.w });
        pt(ctx, 836, 255, '0', C.GREY_A);
        fade(ctx, p.w, () => pt(ctx, 836, 172, 'w ≠ 0', K.w));
        // the prescription v_1, v_2 -> 0, v_3 -> w
        fade(ctx, p.pre, () => {
          bow(ctx, P.X(v1[0]) + 6, P.Y(v1[1]) + 4, 828, 257, C.GREY_C, { bend: 16, width: 1.8, dash: [5, 4], head: 7, u: p.pre });
          bow(ctx, P.X(v2[0]) + 4, P.Y(v2[1]) - 6, 828, 251, C.GREY_C, { bend: -30, width: 1.8, dash: [5, 4], head: 7, u: p.pre });
          bow(ctx, P.X(v3[0]) + 6, P.Y(v3[1]), 828, 172, K.T, { bend: -14, width: 2.2, head: 8, u: p.pre });
          tx(ctx, 'w_{3} = w', 762, 138, { size: 14, color: K.T });
          tx(ctx, 'w_{1} = w_{2} = 0', 770, 318, { size: 14, color: C.GREY_B });
        });
        // linearity forces Tv_3 = Tv_1 + Tv_2 = 0
        fade(ctx, p.force, () => {
          bow(ctx, P.X(v3[0]) + 6, P.Y(v3[1]) + 8, 826, 263, K.bad, { bend: 30, width: 2.2, dash: [6, 4], head: 8, u: p.force });
          cross(ctx, 836, 172, 9, K.bad);
          tx(ctx, 'forced: Tv_{3} = 0', 862, 334, { size: 14, color: K.bad });
        });
        fade(ctx, 1 - p.pre, () => {
          tx(ctx, 'v_{1} + v_{2} - v_{3} = 0:  a = (1, 1, -1), a_{3} ≠ 0, r = 3', 705, 386, { size: 14.5, color: K.bad });
          tx(ctx, 'v_{1} = (2, 0.5), v_{2} = (0.5, 1.5), v_{3} = (2.5, 2)', 705, 416, { size: 14, color: K.v });
          fade(ctx, p.w, () => tx(ctx, 'W ≠ {0}: choose w ≠ 0', 705, 446, { size: 14, font: 'sans', color: K.w }));
        });
        fade(ctx, p.pre, () => {
          tx(ctx, '0 = T(0) = T(v_{1} + v_{2} - v_{3}) = w_{1} + w_{2} - w_{3}', 705, 386, { size: 14.5, color: C.GREY_A });
          tx(ctx, '= 0 + 0 - w = -w ≠ 0  (1B.2)', 705, 416, { size: 15, color: K.bad });
          tx(ctx, 'so no linear T meets the prescription', 705, 446, { size: 14, font: 'sans', color: K.bad });
        });
      });
    }, { eA: 1, eB: 0, maps: 0, ev: 0, w: 0, pre: 0, force: 0 });
    const n = F.note(s, 'Where w_{1}, …, w_{m} is linearly independent in W for every positive integer m.');
    s.step('3A.14 Setup: dim V = n ≥ 1 gives basis v<sub>1</sub>, …, v<sub>n</sub> of V; ∞-dim W gives a sequence w<sub>1</sub>, w<sub>2</sub>, w<sub>3</sub>, … in W (Exercise 2A.17).', t => {
      F.say(t, n, 'Where w_{1}, …, w_{m} is linearly independent in W for every positive integer m.');
    });
    s.step('3A.14 By Linear Map Lemma 3.4, for each k ≥ 1 define T<sub>k</sub> ∈ L(V, W) by T<sub>k</sub>(v<sub>1</sub>) = w<sub>k</sub> and T<sub>k</sub>(v<sub>j</sub>) = 0 for j = 2, …, n.', t => {
      t.to(L, { maps: 1 }, { dur: 1.4 });
      F.say(t, n, 'Test prefix independence: suppose a_{1} T_{1} + ⋯ + a_{m} T_{m} = 0 in L(V, W).');
    });
    s.step('3A.14 Evaluate the zero map at v<sub>1</sub>: 0 = (a<sub>1</sub> T<sub>1</sub> + ⋯ + a<sub>m</sub> T<sub>m</sub>)(v<sub>1</sub>) = a<sub>1</sub> w<sub>1</sub> + ⋯ + a<sub>m</sub> w<sub>m</sub>.', t => {
      t.to(L, { ev: 1 }, { dur: 1.0 });
      F.say(t, n, 'Independence of w_{1}, …, w_{m} forces a_{1} = ⋯ = a_{m} = 0 → by 2A.17, L(V, W) is infinite-dimensional.');
    });
    s.step('3A.15 Setup: v<sub>1</sub>, …, v<sub>m</sub> is linearly dependent in V, so a<sub>1</sub> v<sub>1</sub> + ⋯ + a<sub>m</sub> v<sub>m</sub> = 0 with some a<sub>r</sub> ≠ 0.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.to(L, { w: 1 }, { dur: 0.6, delay: 0.6 });
      F.say(t, n, 'Because W ≠ {0}, choose a nonzero vector w ≠ 0 in W.');
    });
    s.step('3A.15 Prescribe w<sub>r</sub> = w and w<sub>k</sub> = 0 for all k ≠ r; suppose T ∈ L(V, W) satisfied Tv<sub>k</sub> = w<sub>k</sub> for every k.', t => {
      t.to(L, { pre: 1 }, { dur: 1.0 });
      t.to(L, { force: 1 }, { dur: 0.9, delay: 1.1 });
      F.say(t, n, 'Then 0 = T(0) = T(sum a_{k} v_{k}) = sum a_{k} w_{k} = a_{r} w ≠ 0 (by 1B.2 since a_{r} ≠ 0 and w ≠ 0), a contradiction.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3A.16
  (function () {
    if (!document.getElementById('s-3a16-noncommutativity-dim2')) return;
    const s = new Scene('#s-3a16-noncommutativity-dim2');
    F.title(s, 'Exercise 3A.16: with dim V ≥ 2, the Linear Map Lemma builds S, T with ST ≠ TS');
    const P = plane({ x: 50, y: 84, w: 390, h: 300, xr: [-0.9, 1.9], yr: [-0.7, 1.7] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: V = R^2 with basis v_1, v_2 and the two maps
      panel(ctx, 30, 52, 430, 420, { title: 'V with basis v_{1}, v_{2} (n = 2 shown)', color: K.v });
      P.draw(ctx);
      const O = [P.X(0), P.Y(0)], e1 = [P.X(1), P.Y(0)], e2 = [P.X(0), P.Y(1)];
      const hiST = p.st * (1 - p.alt), hiTS = p.ts * (1 - p.alt);
      // first pair: S v_1 = v_2, S v_2 = 0; T v_2 = v_1, T v_1 = 0
      fade(ctx, p.maps * (1 - p.alt), () => {
        bow(ctx, e1[0] - 4, e1[1] - 10, e2[0] + 10, e2[1] + 2, hiST > 0.5 ? K.hi : K.T, { bend: 46, width: 2.4, head: 9 });
        tx(ctx, 'S', P.X(0.86), P.Y(0.86), { size: 16, color: hiST > 0.5 ? K.hi : K.T });
        bow(ctx, e2[0] + 8, e2[1] + 8, e1[0] - 12, e1[1] - 2, hiST > 0.5 ? K.hi : K.T, { bend: 26, width: 2.2, dash: [6, 4], head: 9 });
        tx(ctx, 'T', P.X(0.3), P.Y(0.3), { size: 16, color: hiST > 0.5 ? K.hi : K.T });
        bow(ctx, e2[0] - 8, e2[1] + 6, O[0] - 8, O[1] - 6, hiTS > 0.5 ? K.bad : K.T, { bend: 34, width: 2.2, head: 8 });
        tx(ctx, 'S', P.X(-0.42), P.Y(0.5), { size: 16, color: hiTS > 0.5 ? K.bad : K.T });
        bow(ctx, e1[0] - 6, e1[1] + 8, O[0] + 8, O[1] + 8, K.T, { bend: -30, width: 2, dash: [6, 4], head: 8 });
        tx(ctx, 'T', P.X(0.5), P.Y(-0.42), { size: 16, color: K.T });
      });
      // second pair: S v_1 = v_1, S v_2 = 0; T v_1 = v_2, T v_2 = 0
      fade(ctx, p.alt, () => {
        bow(ctx, e1[0] - 4, e1[1] - 10, e2[0] + 10, e2[1] + 2, K.T, { bend: 46, width: 2.2, dash: [6, 4], head: 9 });
        tx(ctx, 'T', P.X(0.86), P.Y(0.86), { size: 16, color: K.T });
        ctx.save(); ctx.strokeStyle = K.T; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.arc(e1[0] + 20, e1[1] - 18, 16, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
        tx(ctx, 'S', e1[0] + 46, e1[1] - 24, { size: 16, color: K.T });
        bow(ctx, e2[0] - 8, e2[1] + 6, O[0] - 8, O[1] - 6, K.T, { bend: 34, width: 2.2, head: 8 });
        tx(ctx, 'S', P.X(-0.42), P.Y(0.5), { size: 16, color: K.T });
        bow(ctx, e2[0] + 8, e2[1] + 8, O[0] + 8, O[1] - 8, K.T, { bend: -14, width: 1.8, dash: [6, 4], head: 8 });
        tx(ctx, 'T', P.X(0.22), P.Y(0.5), { size: 16, color: K.T });
      });
      vec(ctx, ...O, ...e1, K.v, { width: 3 }); tx(ctx, 'v_{1}', e1[0] + 4, e1[1] + 18, { size: 16, color: K.v });
      vec(ctx, ...O, ...e2, K.v, { width: 3 }); tx(ctx, 'v_{2}', e2[0] - 12, e2[1] - 6, { size: 16, color: K.v, align: 'right' });
      dot(ctx, ...O, hiTS > 0.5 ? K.bad : C.GREY_A, 5);
      tx(ctx, '0', O[0] - 10, O[1] + 14, { size: 15, color: hiTS > 0.5 ? K.bad : C.GREY_A, align: 'right' });
      fade(ctx, 1 - p.maps, () => tx(ctx, 'v_{1}, v_{2} are the first two vectors of a basis v_{1}, .., v_{n}', 245, 440, { size: 13.5, font: 'sans', color: C.GREY_B }));
      fade(ctx, p.maps * (1 - p.alt), () => tx(ctx, 'solid: S,  dashed: T', 245, 440, { size: 13.5, font: 'sans', color: K.T }));
      fade(ctx, p.alt, () => tx(ctx, 'second pair  (solid: S,  dashed: T)', 245, 440, { size: 13.5, font: 'sans', color: K.T }));

      // ---- right top: dim V = 1, everything commutes
      fade(ctx, 0.55 + 0.45 * (1 - p.maps), () => {
        panel(ctx, 480, 52, 450, 140, { title: 'dim V = 1: every operator is λI (3A.7)', color: K.s });
        const X = v => 540 + v * 80;
        seg(ctx, X(-0.5), 130, X(4.4), 130, C.GREY_C, { width: 1.6 });
        for (const v of [0, 1, 2, 3, 4]) seg(ctx, X(v), 125, X(v), 135, C.GREY_C, { width: 1.2 });
        vec(ctx, X(0), 130, X(1), 130, K.v, { width: 3 }); tx(ctx, 'v', X(1), 112, { size: 15, color: K.v });
        dot(ctx, X(3), 130, K.w, 6); tx(ctx, 'STv = TSv = 3v', X(3), 112, { size: 14.5, color: K.w });
        tx(ctx, 'S = 2I, T = 1.5I:  ST = 3I = TS', 705, 168, { size: 14.5, color: C.GREY_A });
      });
      // ---- right bottom: matrices and the two compositions at v_2
      fade(ctx, p.maps * (1 - p.alt), () => {
        tx(ctx, 'M(S) =', 560, 236, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 570, 210, [['0', '0'], ['1', '0']], { cw: 34, ch: 26, color: (r, c) => (r === 1 && c === 0 ? K.hi : C.GREY_A) });
        tx(ctx, 'M(T) =', 732, 236, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 742, 210, [['0', '1'], ['0', '0']], { cw: 34, ch: 26, color: (r, c) => (r === 0 && c === 1 ? K.hi : C.GREY_A) });
        tx(ctx, 'Sv_{1} = v_{2}, Sv_{k} = 0 (k ≥ 2);  Tv_{2} = v_{1}, Tv_{k} = 0 (k ≠ 2)', 705, 284, { size: 13.5, color: C.GREY_B });
        fade(ctx, p.st, () => {
          tx(ctx, '(ST)(v_{2}):  v_{2}  ⟶  v_{1}  ⟶  v_{2}', 705, 322, { size: 16, color: K.hi });
          tx(ctx, 'T', 727, 306, { size: 13.5, color: K.T }); tx(ctx, 'S', 783, 306, { size: 13.5, color: K.T });
        });
        fade(ctx, p.ts, () => {
          tx(ctx, '(TS)(v_{2}):  v_{2}  ⟶  0  ⟶  0', 705, 368, { size: 16, color: K.bad });
          tx(ctx, 'S', 738, 352, { size: 13.5, color: K.T }); tx(ctx, 'T', 784, 352, { size: 13.5, color: K.T });
          tx(ctx, 'v_{2} ≠ 0, so ST ≠ TS', 705, 412, { size: 15, font: 'sans', color: K.bad });
        });
        fade(ctx, (1 - p.ts) * p.st, () => tx(ctx, 'v_{2} is in a basis, so v_{2} ≠ 0', 705, 368, { size: 14, font: 'sans', color: C.GREY_B }));
      });
      fade(ctx, p.alt, () => {
        tx(ctx, 'M(S) =', 560, 236, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 570, 210, [['1', '0'], ['0', '0']], { cw: 34, ch: 26, color: (r, c) => (r === 0 && c === 0 ? K.hi : C.GREY_A) });
        tx(ctx, 'M(T) =', 732, 236, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 742, 210, [['0', '0'], ['1', '0']], { cw: 34, ch: 26, color: (r, c) => (r === 1 && c === 0 ? K.hi : C.GREY_A) });
        tx(ctx, 'S = E_{1,1},  T = E_{2,1}  (matrix units)', 705, 284, { size: 14, color: C.GREY_B });
        tx(ctx, 'M(ST) =', 560, 336, { size: 15, color: K.s, align: 'right' });
        matrix(ctx, 570, 310, [['0', '0'], ['0', '0']], { cw: 34, ch: 26, color: () => K.s });
        tx(ctx, 'M(TS) =', 732, 336, { size: 15, color: K.bad, align: 'right' });
        matrix(ctx, 742, 310, [['0', '0'], ['1', '0']], { cw: 34, ch: 26, color: (r, c) => (r === 1 && c === 0 ? K.bad : C.GREY_A) });
        tx(ctx, 'ST(v_{1}) = S(v_{2}) = 0,   TS(v_{1}) = T(v_{1}) = v_{2}', 705, 392, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'E_{1,1}E_{2,1} = 0 ≠ E_{2,1} = E_{2,1}E_{1,1}', 705, 428, { size: 15, color: K.bad });
      });
    }, { maps: 0, st: 0, ts: 0, alt: 0 });
    const n = F.note(s, 'As soon as dim V = n ≥ 2, choose any basis v_{1}, v_{2}, …, v_{n} of V (with n ≥ 2, both v_{1} and v_{2} exist).');
    s.step('3A.16 Contrast with 3A.7: when dim V = 1, L(V) = {λ I} is commutative', t => {
      F.say(t, n, 'As soon as dim V = n ≥ 2, choose any basis v_{1}, v_{2}, …, v_{n} of V (with n ≥ 2, both v_{1} and v_{2} exist).');
    });
    s.step('3A.16 Use Linear Map Lemma 3.4 to build S ∈ L(V): Sv<sub>1</sub> = v<sub>2</sub> and Sv<sub>k</sub> = 0 for all k = 2, …, n', t => {
      t.to(L, { maps: 1 }, { dur: 1.0 });
      F.say(t, n, 'Use Linear Map Lemma 3.4 to build T ∈ L(V): Tv_{2} = v_{1} and Tv_{k} = 0 for all k ≠ 2.');
    });
    s.step('3A.16 Compute (ST)(v<sub>2</sub>): first Tv<sub>2</sub> = v<sub>1</sub>, then S(v<sub>1</sub>) = v<sub>2</sub>', t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, 'Because v_{2} belongs to a basis, v_{2} ≠ 0.');
    });
    s.step('3A.16 Compute (TS)(v<sub>2</sub>): first Sv<sub>2</sub> = 0, then T(0) = 0', t => {
      t.to(L, { ts: 1 }, { dur: 0.9 });
      F.say(t, n, 'Since (ST)(v_{2}) = v_{2} ≠ 0 = (TS)(v_{2}), the functions ST and TS differ at v_{2}, so ST ≠ TS.');
    });
    s.step('Alternative witness: S(v<sub>1</sub>)=v<sub>1</sub>, S(others)=0 and T(v<sub>1</sub>)=v<sub>2</sub>, T(others)=0 gives ST(v<sub>1</sub>) = S(v<sub>2</sub>) = 0 but TS(v<sub>1</sub>) = T(v<sub>1</sub>) = v<sub>2</sub> ≠ 0.', t => {
      t.to(L, { alt: 1 }, { dur: 1.1 });
      F.say(t, n, 'In matrix terms (Section 3C), these maps are matrix units E_{j,k}, and matrix units need not commute.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3A.17
  (function () {
    if (!document.getElementById('s-3a17-simplicity-two-sided-ideals')) return;
    const s = new Scene('#s-3a17-simplicity-two-sided-ideals');
    F.title(s, 'Exercise 3A.17: one nonzero E in a two-sided ideal yields every E_{j,k}, hence all of L(V)');
    // four copies of V; (j, k) = (1, 2) shown with n = 3
    const cx = [118, 358, 598, 838], cy = 196;
    const vy = [140, 190, 240], zy = 272;
    const L = F.layer(s, (ctx, p) => {
      const main = 0.55 + 0.45 * p.e;
      fade(ctx, main, () => {
        cx.forEach(x => blob(ctx, x, cy, 82, 108, K.v, { fillAlpha: 0.06 }));
        // copy 1: basis v_1, v_2, v_3 (k = 2 lit)
        vy.forEach((y, i) => pt(ctx, cx[0] - 10, y, 'v_{' + (i + 1) + '}', i === 1 && p.ab > 0.5 ? K.hi : K.v, { dx: -10, align: 'right' }));
        pt(ctx, cx[0] - 10, zy, '0', C.GREY_C, { r: 3, dx: -10, align: 'right' });
        // copy 2: u and 0
        pt(ctx, cx[1] - 12, 150, 'u', K.v, { dx: -10, align: 'right' });
        pt(ctx, cx[1] - 12, zy, '', C.GREY_A);
        tx(ctx, '0', cx[1] - 12, zy + 17, { size: 15, color: C.GREY_A });
        // copy 3: basis w = w_1, w_2, w_3 and 0
        pt(ctx, cx[2] - 12, 150, '', K.w);
        tx(ctx, 'w = w_{1} = Eu', cx[2] - 12, 172, { size: 14.5, color: K.w });
        fade(ctx, p.E, () => {
          pt(ctx, cx[2] - 12, 204, 'w_{2}', K.w, { r: 4, dx: -10, align: 'right' });
          pt(ctx, cx[2] - 12, 236, 'w_{3}', K.w, { r: 4, dx: -10, align: 'right' });
        });
        pt(ctx, cx[2] - 12, zy, '0', C.GREY_A, { dx: 10 });
        // copy 4: v_1, v_2, v_3 (j = 1 lit) and 0
        vy.forEach((y, i) => pt(ctx, cx[3] + 10, y, 'v_{' + (i + 1) + '}', i === 0 && p.path > 0.5 ? K.hi : K.v));
        pt(ctx, cx[3] + 10, zy, '0', C.GREY_A);
        // E: u -> w
        bow(ctx, cx[1] - 6, 150, cx[2] - 18, 150, K.T, { bend: -24, width: 2.4, head: 9 });
        tx(ctx, 'E', (cx[1] + cx[2]) / 2 - 6, 116, { size: 17, color: K.T });
        bow(ctx, cx[1] - 6, zy, cx[2] - 18, zy, C.GREY_C, { bend: 0, width: 1.4, dash: [4, 4], head: 7 });
        // A_k: v_2 -> u, others -> 0
        fade(ctx, p.ab, () => {
          bow(ctx, cx[0] - 4, vy[1], cx[1] - 18, 150, p.path > 0.5 ? K.hi : K.T, { bend: -12, width: 2.4, head: 9, u: p.ab });
          bow(ctx, cx[0] - 4, vy[0], cx[1] - 18, zy - 4, C.GREY_C, { bend: 30, width: 1.4, dash: [4, 4], head: 7, u: p.ab });
          bow(ctx, cx[0] - 4, vy[2], cx[1] - 18, zy, C.GREY_C, { bend: 10, width: 1.4, dash: [4, 4], head: 7, u: p.ab });
          tx(ctx, 'A_{k}', (cx[0] + cx[1]) / 2 - 6, 116, { size: 17, color: K.T });
          bow(ctx, cx[2] - 6, 150, cx[3] + 2, vy[0], p.path > 0.5 ? K.hi : K.T, { bend: -14, width: 2.4, head: 9, u: p.ab });
          bow(ctx, cx[2] - 6, 204, cx[3] + 2, zy - 4, C.GREY_C, { bend: 14, width: 1.4, dash: [4, 4], head: 7, u: p.ab });
          bow(ctx, cx[2] - 6, 236, cx[3] + 2, zy, C.GREY_C, { bend: 6, width: 1.4, dash: [4, 4], head: 7, u: p.ab });
          tx(ctx, 'B_{j}', (cx[2] + cx[3]) / 2 + 4, 112, { size: 17, color: K.T });
        });
        fade(ctx, p.path, () => {
          tx(ctx, 'E_{1,2} = B_{1}EA_{2}:  v_{2} ↦ u ↦ w ↦ v_{1},  while v_{1}, v_{3} ↦ 0', 478, 322, { size: 14.5, color: K.hi });
        });
        tx(ctx, '(j, k) = (1, 2), n = 3 shown', 478, 74, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      // bottom left: dim V = 0, then the ideal
      fade(ctx, 1 - p.E, () => {
        panel(ctx, 40, 340, 400, 128, { title: 'Edge case dim V = 0', color: K.s });
        tx(ctx, 'V = {0}:  L(V) = {0}', 240, 400, { size: 16, color: K.s });
        tx(ctx, 'the only ideal {0} is also L(V)', 240, 434, { size: 14, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, p.E, () => {
        panel(ctx, 40, 340, 400, 128, { title: 'two-sided ideal E_cal ≠ {0}', color: K.U, fill: K.U, fillAlpha: 0.06 });
        tx(ctx, 'E ∈ E_cal, E ≠ 0:  Eu = w ≠ 0 for some u', 240, 392, { size: 14.5, color: C.GREY_A });
        fade(ctx, 1 - p.path, () => tx(ctx, 'extend w to a basis w_{1}, .., w_{n} (2.32)', 240, 424, { size: 14.5, color: K.w }));
        fade(ctx, p.path, () => {
          tx(ctx, 'EA_{k} ∈ E_cal, then B_{j}(EA_{k}) ∈ E_cal', 240, 424, { size: 14.5, color: K.U });
          tx(ctx, 'so E_{j,k} ∈ E_cal for every (j, k)', 240, 452, { size: 14, font: 'sans', color: K.U });
        });
      });
      // bottom right: the n x n grid of matrix units
      fade(ctx, 0.55 + 0.45 * p.path, () => {
        panel(ctx, 480, 340, 440, 128, { color: K.s });
        const cells = [0, 1, 2].map(r => [0, 1, 2].map(c => {
          if (p.all > 0.5) return 'c_{' + (r + 1) + ',' + (c + 1) + '}';
          return r === 0 && c === 1 ? '1' : '0';
        }));
        tx(ctx, p.all > 0.5 ? 'M(T) =' : 'M(E_{1,2}) =', 600, 404, { size: 15, color: p.all > 0.5 ? K.s : K.hi, align: 'right' });
        matrix(ctx, 610, 360, cells, { cw: p.all > 0.5 ? 50 : 40, ch: 28, size: 14,
          color: (r, c) => (p.all > 0.5 ? K.s : r === 0 && c === 1 ? K.hi : C.GREY_C),
          bg: (r, c) => (p.all > 0.5 ? K.s : r === 0 && c === 1 && p.path > 0.5 ? K.hi : null) });
        fade(ctx, p.all, () => {
          tx(ctx, 'T = Σ c_{j,k}E_{j,k}', 850, 390, { size: 15, color: K.s });
          tx(ctx, '∈ E_cal', 850, 418, { size: 15, color: K.U });
        });
        fade(ctx, 1 - p.all, () => tx(ctx, 'one 1 in row j, column k', 838, 404, { size: 13.5, font: 'sans', color: C.GREY_B }));
      });
    }, { e: 0, E: 0, ab: 0, path: 0, all: 0 });
    const n = F.note(s, 'Now fix dim V = n ≥ 1 and let ℰ be a two-sided ideal of L(V) with ℰ ≠ {0}; we show ℰ = L(V).');
    s.step('3A.17 Edge case dim V = 0 (V = {0}): L(V) = {0}, so {0} and L(V) coincide trivially', t => {
      F.say(t, n, 'Now fix dim V = n ≥ 1 and let ℰ be a two-sided ideal of L(V) with ℰ ≠ {0}; we show ℰ = L(V).');
    });
    s.step('3A.17 Pick nonzero E ∈ ℰ → there exists u ∈ V with w = Eu ≠ 0', t => {
      t.to(L, { e: 1, E: 1 }, { dur: 1.0 });
      F.say(t, n, 'Fix a basis v_{1}, …, v_{n} of V, and extend single nonzero vector w via 2.32 to a basis w = w_{1}, w_{2}, …, w_{n} of V.');
    });
    s.step('3A.17 Fix any pair (j, k) in {1, …, n}<sup>2</sup>; by 3.4 define A<sub>k</sub> ∈ L(V) sending v<sub>k</sub> → u and v<sub>i</sub> → 0 for i ≠ k.', t => {
      t.to(L, { ab: 1 }, { dur: 1.2 });
      F.say(t, n, 'And by 3.4 define B_{j} ∈ L(V) sending w_{1} = w → v_{j} and w_{r} → 0 (r ≥ 2).');
    });
    s.step('3A.17 Because ℰ is a two-sided ideal, E<sub>j,k</sub> = B<sub>j</sub> (E A<sub>k</sub>) lies in ℰ', t => {
      t.to(L, { path: 1 }, { dur: 1.0 });
      F.say(t, n, 'Action on basis: E_{j,k}(v_{k}) = B_{j}(E(u)) = B_{j}(w) = v_{j}, and E_{j,k}(v_{i}) = B_{j}(E(0)) = 0 for i ≠ k.');
    });
    s.step('3A.17 Reconstruct any T ∈ L(V): write Tv<sub>k</sub> = Σ<sub>j=1</sub><sup>n</sup> c<sub>j,k</sub> v<sub>j</sub>; then T = Σ<sub>j,k</sub> c<sub>j,k</sub> E<sub>j,k</sub>.', t => {
      t.to(L, { all: 1 }, { dur: 1.0 });
      F.say(t, n, 'Because subspace ℰ contains every E_{j,k}, T lies in ℰ → ℰ = L(V).');
    });
    s.done();
  })();
})();
