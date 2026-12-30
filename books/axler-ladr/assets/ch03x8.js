/* Axler, Linear Algebra Done Right 4e, ch03x8 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, clamp, lerp } = F;
  // Colour key of the book: vector blue, image teal, map gold, scalar green, subspace purple,
  // failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, bad: C.RED, hi: C.YELLOW };

  // A full line through q with direction d, clipped to the plane's box.
  function line(ctx, P, q, d, color, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    seg(ctx, P.X(q[0] - 20 * d[0]), P.Y(q[1] - 20 * d[1]), P.X(q[0] + 20 * d[0]), P.Y(q[1] + 20 * d[1]), color, o);
    ctx.restore();
  }

  // An arrow from the origin of P to the point a, with an optional label offset (dx, dy).
  function arrow(ctx, P, a, color, label, o = {}) {
    vec(ctx, P.X(0), P.Y(0), P.X(a[0]), P.Y(a[1]), color, { width: o.width ?? 2.6, u: o.u ?? 1, dash: o.dash, head: o.head });
    if (label && (o.u ?? 1) > 0.6) tx(ctx, label, P.X(a[0]) + (o.dx ?? 8), P.Y(a[1]) + (o.dy ?? 0), { size: o.size ?? 15, color: o.lc || color, align: o.align || 'left' });
  }

  // The closed polygon through the points pts (data coordinates of P).
  function poly(ctx, P, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath();
    pts.forEach((q, i) => (i ? ctx.lineTo(P.X(q[0]), P.Y(q[1])) : ctx.moveTo(P.X(q[0]), P.Y(q[1]))));
    ctx.closePath();
    ctx.globalAlpha *= o.fillAlpha ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.14;
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }

  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }

  // Point at parameter u on the curved arrow drawn by bow(x1, y1, x2, y2, bend).
  function bowPt(x1, y1, x2, y2, bend, u) {
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2, len = Math.hypot(x2 - x1, y2 - y1) || 1;
    const cx = mx - (y2 - y1) / len * bend, cy = my + (x2 - x1) / len * bend;
    return [(1 - u) * (1 - u) * x1 + 2 * (1 - u) * u * cx + u * u * x2, (1 - u) * (1 - u) * y1 + 2 * (1 - u) * u * cy + u * u * y2];
  }

  // 2 by 2 matrix entries as strings.
  const M2 = (a, b, c, d) => [[a, b], [c, d]];

  // ---------------------------------------------------------------- Scene 1: 3D.1 to 3D.3
  (function () {
    if (!document.getElementById('s-3d1-3d3-inverse-laws-bases')) return;
    const s = new Scene('#s-3d1-3d3-inverse-laws-bases');
    F.title(s, 'Exercises 3D.1-3D.3: inverses undo maps in reverse order; invertible T sends bases to bases');
    // T(x, y) = (x + y, y): a shear, invertible.
    const P = plane({ x: 500, y: 80, w: 410, h: 246, xr: [-1.7, 2.7], yr: [-0.4, 2.2] });
    const T = q => [q[0] + q[1], q[1]];
    const b1 = [[1, 1], [-1, 1]], b2 = [[1, 0], [0, 1]];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3D.1 and 3D.2
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 420, { color: K.T });
        // 3D.1: V and W with T and T^{-1}
        fade(ctx, 1 - p.ch, () => {
          tx(ctx, '3D.1: T and T^{-1} undo each other', 245, 72, { size: 14.5, font: 'sans', bold: true, color: K.T });
          blob(ctx, 130, 210, 72, 108, K.v, { fillAlpha: 0.07 });
          blob(ctx, 360, 210, 72, 108, K.w, { fillAlpha: 0.07 });
          tx(ctx, 'V', 130, 116, { size: 18, color: K.v });
          tx(ctx, 'W', 360, 116, { size: 18, color: K.w });
          const v = [130, 210], w = [360, 210];
          bow(ctx, v[0] + 8, v[1] - 6, w[0] - 8, w[1] - 6, K.T, { bend: -54, width: 2.4 });
          bow(ctx, w[0] - 8, w[1] + 6, v[0] + 8, v[1] + 6, K.T, { bend: -54, width: 2.4, dash: [7, 5] });
          tx(ctx, 'T', 245, 160, { size: 17, color: K.T });
          tx(ctx, 'T^{-1}', 245, 262, { size: 17, color: K.T });
          dot(ctx, ...v, K.v, 6); tx(ctx, 'v', v[0] - 12, v[1], { size: 16, color: K.v, align: 'right' });
          dot(ctx, ...w, K.w, 6); tx(ctx, 'Tv', w[0] + 12, w[1], { size: 16, color: K.w, align: 'left' });
          // a traveller making the round trip v -> Tv -> v
          const u = p.trip;
          if (u > 0.01 && u < 0.99) {
            const q = u < 0.5 ? bowPt(v[0] + 8, v[1] - 6, w[0] - 8, w[1] - 6, -54, u * 2) : bowPt(w[0] - 8, w[1] + 6, v[0] + 8, v[1] + 6, -54, u * 2 - 1);
            dot(ctx, q[0], q[1], K.hi, 6);
          }
          tx(ctx, 'T^{-1}T = I_{V}', 130, 346, { size: 15, color: K.v });
          tx(ctx, 'TT^{-1} = I_{W}', 360, 346, { size: 15, color: K.w });
          tx(ctx, 'read for T^{-1} ∈ L(W, V): T undoes it on both sides', 245, 396, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'inverses are unique (3.60), so (T^{-1})^{-1} = T', 245, 428, { size: 15, color: K.s });
        });
        // 3D.2: U -> V -> W and back in reverse order
        fade(ctx, p.ch, () => {
          tx(ctx, '3D.2: undo S first, then T', 245, 72, { size: 14.5, font: 'sans', bold: true, color: K.T });
          const cx = [100, 245, 390], cy = 205;
          ['U', 'V', 'W'].forEach((n, i) => {
            blob(ctx, cx[i], cy, 52, 92, i === 2 ? K.w : K.v, { fillAlpha: 0.07 });
            tx(ctx, n, cx[i], cy - 112, { size: 18, color: i === 2 ? K.w : K.v });
          });
          const lab = ['u', 'Tu', 'STu'];
          for (let i = 0; i < 2; i++) {
            bow(ctx, cx[i] + 8, cy - 6, cx[i + 1] - 8, cy - 6, K.T, { bend: -40, width: 2.3 });
            tx(ctx, i ? 'S' : 'T', (cx[i] + cx[i + 1]) / 2, cy - 58, { size: 16, color: K.T });
          }
          for (let i = 0; i < 2; i++) {
            const a = 1 - i, uu = clamp(p.back * 2 - i);
            bow(ctx, cx[a + 1] - 8, cy + 6, cx[a] + 8, cy + 6, K.T, { bend: -40, width: 2.3, dash: [7, 5], u: uu });
            fade(ctx, uu, () => tx(ctx, (i ? '2nd: T^{-1}' : '1st: S^{-1}'), (cx[a] + cx[a + 1]) / 2, cy + 58, { size: 14.5, color: K.T }));
          }
          cx.forEach((x, i) => { dot(ctx, x, cy, i === 2 ? K.w : K.v, 6); tx(ctx, lab[i], x, cy + 20, { size: 15, color: i === 2 ? K.w : K.v }); });
          tx(ctx, '(T^{-1}S^{-1})(ST) = T^{-1}(S^{-1}S)T = T^{-1}I_{V}T = I_{U}', 245, 352, { size: 14.5, color: C.GREY_A });
          tx(ctx, '(ST)(T^{-1}S^{-1}) = S(TT^{-1})S^{-1} = SI_{V}S^{-1} = I_{W}', 245, 384, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'so (ST)^{-1} = T^{-1}S^{-1}, not S^{-1}T^{-1}', 245, 428, { size: 15, color: K.s });
        });
      });
      // ---- right: 3D.3
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 52, 450, 420, { title: '3D.3: T(x, y) = (x + y, y) on V = R^{2}', color: K.s });
        P.draw(ctx);
        // (c) => (a): the image grid fills V
        fade(ctx, p.sp, () => {
          ctx.save(); ctx.globalAlpha *= 0.08; ctx.fillStyle = K.w; ctx.fillRect(P.x, P.y, P.w, P.h); ctx.restore();
          const t1 = T(b1[0]), t2 = T(b1[1]);
          for (let k = -4; k <= 4; k++) {
            line(ctx, P, [k * t1[0], k * t1[1]], t2, K.w, { width: 1, dash: [3, 5] });
            line(ctx, P, [k * t2[0], k * t2[1]], t1, K.w, { width: 1, dash: [3, 5] });
          }
          ctx.save(); ctx.globalAlpha *= 0.85; ctx.fillStyle = C.BG; ctx.fillRect(P.X(-1.65), P.Y(-0.2) - 11, 222, 22); ctx.restore();
          tx(ctx, 'span(Tv_{1}, Tv_{2}) = V ⊆ range T', P.X(-1.6), P.Y(-0.2), { size: 14.5, color: K.w, align: 'left' });
        });
        // two bases: b1 = (1, 1), (-1, 1) and the standard basis
        const draw = (B, a, names) => fade(ctx, a, () => {
          const [v1, v2] = B, m = p.m;
          poly(ctx, P, [[0, 0], v1, [v1[0] + v2[0], v1[1] + v2[1]], v2], K.v, { fillAlpha: 0.08, dash: [4, 4], width: 1.2 });
          const t1 = T(v1), t2 = T(v2);
          fade(ctx, m, () => poly(ctx, P, [[0, 0], t1, [t1[0] + t2[0], t1[1] + t2[1]], t2], K.w, { fillAlpha: 0.14, width: 1.4 }));
          arrow(ctx, P, v1, K.v, names[0], { dx: v1[1] > 0.5 ? 8 : -4, dy: v1[1] > 0.5 ? 4 : -16, align: v1[1] > 0.5 ? 'left' : 'right', width: 2.4 });
          arrow(ctx, P, v2, K.v, names[1], { dx: -8, dy: v2[0] < 0 ? -10 : -14, align: 'right', width: 2.4 });
          const q1 = [lerp(v1[0], t1[0], m), lerp(v1[1], t1[1], m)], q2 = [lerp(v2[0], t2[0], m), lerp(v2[1], t2[1], m)];
          fade(ctx, m, () => {
            arrow(ctx, P, q1, K.w, 'T' + names[0], { dx: 8, dy: 12 });
            arrow(ctx, P, q2, K.w, 'T' + names[1], { dx: q2[0] > 0.5 ? 8 : -8, dy: q2[0] > 0.5 ? -12 : -14, align: q2[0] > 0.5 ? 'left' : 'right' });
          });
        });
        draw(b1, 1 - p.std, ['v_{1}', 'v_{2}']);
        draw(b2, p.std, ['e_{1}', 'e_{2}']);
        dot(ctx, P.X(0), P.Y(0), C.GREY_A, 4);
        // text under the plane
        fade(ctx, 1 - p.std, () => {
          tx(ctx, 'a basis v_{1} = (1, 1), v_{2} = (-1, 1) goes to Tv_{1} = (2, 1), Tv_{2} = (0, 1)', 705, 356, { size: 14, color: C.GREY_A });
        });
        fade(ctx, (1 - p.std) * (1 - p.sp), () => {
          tx(ctx, 'T injective keeps them independent (3B.9)', 705, 392, { size: 14, font: 'sans', color: K.w });
          tx(ctx, 'T surjective keeps them spanning (3B.10)', 705, 420, { size: 14, font: 'sans', color: K.w });
          tx(ctx, 'so Tv_{1}, Tv_{2} is again a basis of V', 705, 450, { size: 14.5, color: K.s });
        });
        fade(ctx, p.std * (1 - p.sp), () => {
          tx(ctx, 'V is finite-dimensional, so it has a basis (2.31):', 705, 356, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'e_{1} = (1, 0), e_{2} = (0, 1) with Te_{1} = (1, 0), Te_{2} = (1, 1)', 705, 388, { size: 14, color: C.GREY_A });
          tx(ctx, '(b) applied to this basis gives (c): some basis goes to a basis', 705, 424, { size: 14, font: 'sans', color: K.s });
        });
        fade(ctx, p.sp, () => {
          tx(ctx, 'each Tv_{k} ∈ range T, so V = span(Tv_{1}, Tv_{2}) ⊆ range T', 705, 392, { size: 14, color: C.GREY_A });
          tx(ctx, 'T is surjective, and dim V < ∞ makes it invertible (3.65)', 705, 424, { size: 14, font: 'sans', color: K.s });
        });
      });
    }, { eA: 1, eB: 0, ch: 0, trip: 0, back: 0, m: 1, std: 0, sp: 0 });
    const n = F.note(s, 'Read in reverse for T^{−1}, T is a two-sided inverse of T^{−1}; uniqueness of inverses gives (T^{−1})^{−1} = T.');
    s.step('3D.1: By Definition 3.59/3.61, T<sup>−1</sup> ∈ L(W, V) satisfies T<sup>−1</sup> T = I<sub>V</sub> and T T<sup>−1</sup> = I<sub>W</sub>.', t => {
      t.to(L, { trip: 1 }, { dur: 1.6 });
      F.say(t, n, 'Read in reverse for T^{−1}, T is a two-sided inverse of T^{−1}; uniqueness of inverses gives (T^{−1})^{−1} = T.');
    });
    s.step('3D.2: Check both products between ST in L(U, W) and candidate T<sup>−1</sup> S<sup>−1</sup> in L(W, U)', t => {
      t.to(L, { ch: 1 }, { dur: 0.8 });
      t.to(L, { back: 1 }, { dur: 1.2, delay: 0.7 });
      F.say(t, n, '(T^{−1} S^{−1})(ST) = T^{−1}(S^{−1} S)T = T^{−1} I_{V} T = I_{U}, and (ST)(T^{−1} S^{−1}) = S I_{V} S^{−1} = I_{W}.');
    });
    s.step('3D.3 (a) ⇒ (b): If T ∈ L(V) is invertible and v<sub>1</sub>, …, v<sub>n</sub> is any basis of V', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.set(L, { m: 0 });
      t.to(L, { m: 1 }, { dur: 1.2, delay: 0.6 });
      F.say(t, n, 'T injective pushes independence (3B.9), T surjective pushes span (3B.10) → Tv_{1}, …, Tv_{n} is a basis of V.');
    });
    s.step('3D.3 (b) ⇒ (c): Because V is finite-dimensional, V has at least one basis (2.27/2.31)', t => {
      t.to(L, { std: 1 }, { dur: 1.0 });
      F.say(t, n, 'Applying (b) to that basis immediately gives (c) (non-vacuous existence).');
    });
    s.step('3D.3 (c) ⇒ (a): If Tv<sub>1</sub>, …, Tv<sub>n</sub> is a basis of V for some basis v<sub>1</sub>, …, v<sub>n</sub>', t => {
      t.to(L, { std: 0 }, { dur: 0.8 });
      t.to(L, { sp: 1 }, { dur: 1.0, delay: 0.5 });
      F.say(t, n, 'range T ≥ span(Tv_{1}, …, Tv_{n}) = V ⇒ T surjective ⇒ T invertible by Theorem 3.65.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3D.4 and 3D.5
  (function () {
    if (!document.getElementById('s-3d4-3d5-noninv-and-extension')) return;
    const s = new Scene('#s-3d4-3d5-noninv-and-extension');
    F.title(s, 'Exercises 3D.4-3D.5: two noninvertible projections add up to I; an injective S extends to an invertible T');
    const A = plane({ x: 45, y: 82, w: 400, h: 252, xr: [-0.9, 3.2], yr: [-0.6, 2.1] });
    const B = plane({ x: 495, y: 96, w: 420, h: 240, xr: [-1.7, 2.7], yr: [-1.0, 1.9] });
    const v1 = [2, 0.5], v2 = [0.5, 1.5], x = [2.8, 1.8], p1x = [2.4, 0.6], p2x = [0.4, 1.2];
    const u1 = [2, 1], su = [-0.5, 1.5], e1 = [0.5, -0.8], w1 = [1.8, -0.4];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3D.4
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 420, { title: '3D.4: P_{1} keeps v_{1}, kills v_{2};  P_{2} = I - P_{1}', color: K.bad });
        A.draw(ctx);
        const O = [A.X(0), A.Y(0)];
        line(ctx, A, [0, 0], v1, p.nul > 0.5 ? K.bad : K.U, { width: 2, dash: p.nul > 0.5 ? [] : [6, 5] });
        line(ctx, A, [0, 0], v2, p.nul > 0.5 ? K.bad : K.U, { width: 2, dash: p.nul > 0.5 ? [] : [6, 5] });
        fade(ctx, 1 - p.nul, () => {
          tx(ctx, 'range P_{1}', A.X(3.15), A.Y(0.79) + 16, { size: 14, color: K.U, align: 'right' });
          tx(ctx, 'range P_{2}', A.X(0.62) + 8, A.Y(2.0), { size: 14, color: K.U, align: 'left' });
        });
        fade(ctx, p.nul * (1 - p.sum), () => {
          tx(ctx, 'null P_{2}', A.X(3.15), A.Y(0.79) + 16, { size: 14, color: K.bad, align: 'right' });
          tx(ctx, 'null P_{1}', A.X(0.62) + 8, A.Y(2.0), { size: 14, color: K.bad, align: 'left' });
        });
        // P_1 sends v_2 to 0; P_2 sends v_1 to 0
        fade(ctx, 1 - p.sum, () => {
          bow(ctx, A.X(v2[0]) - 4, A.Y(v2[1]) + 6, O[0] - 6, O[1] - 6, K.T, { bend: 28, width: 2, dash: [5, 4], head: 8 });
          tx(ctx, 'P_{1}', A.X(-0.25) - 6, A.Y(0.9), { size: 15, color: K.T, align: 'right' });
          fade(ctx, p.nul, () => {
            bow(ctx, A.X(v1[0]) - 2, A.Y(v1[1]) + 8, O[0] + 6, O[1] + 6, K.T, { bend: -22, width: 2, dash: [5, 4], head: 8 });
            tx(ctx, 'P_{2}', A.X(1.1), A.Y(-0.42), { size: 15, color: K.T });
          });
        });
        // 3D.4 sum: x = 1.2 v_1 + 0.8 v_2
        fade(ctx, p.sum, () => {
          seg(ctx, A.X(p1x[0]), A.Y(p1x[1]), A.X(x[0]), A.Y(x[1]), C.GREY_C, { width: 1.2, dash: [3, 4] });
          seg(ctx, A.X(p2x[0]), A.Y(p2x[1]), A.X(x[0]), A.Y(x[1]), C.GREY_C, { width: 1.2, dash: [3, 4] });
          arrow(ctx, A, p1x, K.w, 'P_{1}x', { dx: 4, dy: 18, width: 2.4 });
          arrow(ctx, A, p2x, K.w, 'P_{2}x', { dx: -8, dy: -4, align: 'right', width: 2.4 });
          arrow(ctx, A, x, K.hi, '(P_{1} + P_{2})x = x', { dx: -6, dy: -14, align: 'right', u: p.sum });
        });
        arrow(ctx, A, v1, K.v, 'v_{1}', { dx: 2, dy: -14, width: 2.6 });
        arrow(ctx, A, v2, K.v, 'v_{2}', { dx: -8, dy: -6, align: 'right', width: 2.6 });
        dot(ctx, ...O, p.nul > 0.5 ? K.bad : C.GREY_A, 5);
        fade(ctx, 1 - p.nul, () => {
          tx(ctx, 'n = 2 shown: basis v_{1} = (2, 0.5), v_{2} = (0.5, 1.5)', 245, 380, { size: 14.5, color: K.v });
          tx(ctx, 'P_{1}v_{1} = v_{1},  P_{1}v_{2} = 0  (3.4);  P_{2} = I - P_{1}', 245, 412, { size: 14.5, color: K.T });
          tx(ctx, 'so P_{2}v_{1} = 0 and P_{2}v_{2} = v_{2}', 245, 442, { size: 14.5, color: C.GREY_A });
        });
        fade(ctx, p.nul * (1 - p.sum), () => {
          tx(ctx, 'P_{1}v_{2} = 0 with v_{2} ≠ 0:  P_{1} not injective', 245, 380, { size: 14.5, color: K.bad });
          tx(ctx, 'P_{2}v_{1} = 0 with v_{1} ≠ 0:  P_{2} not injective', 245, 412, { size: 14.5, color: K.bad });
          tx(ctx, 'both are noninvertible (3.63)', 245, 442, { size: 14, font: 'sans', color: C.GREY_A });
        });
        fade(ctx, p.sum, () => {
          tx(ctx, 'x = 1.2v_{1} + 0.8v_{2}:  P_{1}x = 1.2v_{1},  P_{2}x = 0.8v_{2}', 245, 380, { size: 14.5, color: K.w });
          tx(ctx, 'P_{1}x + P_{2}x = x for every x, so P_{1} + P_{2} = I', 245, 412, { size: 14.5, color: K.s });
          tx(ctx, 'I is invertible: noninvertibles are not closed under +', 245, 442, { size: 14, font: 'sans', color: K.bad });
        });
      });
      // ---- right: 3D.5
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 52, 450, 420, { title: '3D.5: extend S ∈ L(U, V) to an invertible T ∈ L(V)', color: K.s });
        B.draw(ctx);
        const O = [B.X(0), B.Y(0)];
        line(ctx, B, [0, 0], u1, K.U, { width: 3 });
        tx(ctx, 'U', B.X(-1.6), B.Y(-0.8) - 14, { size: 16, color: K.U });
        // the extension: v_1 -> w_1
        fade(ctx, p.ext, () => {
          bow(ctx, B.X(e1[0]) + 8, B.Y(e1[1]) + 2, B.X(w1[0]) - 4, B.Y(w1[1]) + 8, K.T, { bend: 22, width: 2, dash: [5, 4], head: 8, u: p.ext });
          arrow(ctx, B, e1, K.v, 'v_{1}', { dx: -8, dy: 4, align: 'right' });
          arrow(ctx, B, w1, K.w, 'w_{1}', { dx: 8, dy: 2 });
        });
        bow(ctx, B.X(u1[0]) - 4, B.Y(u1[1]) - 10, B.X(su[0]) + 8, B.Y(su[1]) - 2, K.T, { bend: 24, width: 2.2, head: 8 });
        tx(ctx, 'T = S on U', B.X(0.9), B.Y(1.78), { size: 14.5, color: K.T });
        arrow(ctx, B, u1, K.v, 'u_{1}', { dx: 4, dy: 14 });
        arrow(ctx, B, su, K.w, 'Su_{1}', { dx: -8, dy: -4, align: 'right' });
        dot(ctx, ...O, K.bad, 5 + p.z);
        fade(ctx, 1 - p.ext, () => {
          tx(ctx, 'null T = {0}', O[0] + 10, O[1] + 16, { size: 14, color: K.bad, align: 'left' });
          tx(ctx, 'T invertible with Tu = Su for all u ∈ U', 705, 372, { size: 14.5, color: K.T });
          tx(ctx, 'null S = U ∩ null T = U ∩ {0} = {0}', 705, 404, { size: 15, color: K.bad });
          tx(ctx, 'so S is injective (3.15)', 705, 436, { size: 14, font: 'sans', color: K.s });
        });
        fade(ctx, p.ext, () => {
          const row = (y, vals, col) => slots(ctx, 494, y, vals, { cw: 38, ch: 28, gap: 4, size: 14, color: col, textColor: col });
          row(352, ['u_{1}', '..', 'u_{m}', 'v_{1}', '..', 'v_{k}'], K.v);
          row(424, ['Su_{1}', '..', 'Su_{m}', 'w_{1}', '..', 'w_{k}'], K.w);
          for (const i of [0, 2, 3, 5]) vec(ctx, 494 + i * 42 + 19, 384, 494 + i * 42 + 19, 420, K.T, { width: 1.8, head: 7, u: p.ext });
          tx(ctx, 'T', 494 + 4 * 42 + 4, 402, { size: 14, color: K.T });
          tx(ctx, 'basis of V (2.32)', 830, 366, { size: 13.5, font: 'sans', color: K.v });
          tx(ctx, 'S injective: Su_{i} independent', 830, 394, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'extended to a basis', 830, 416, { size: 13.5, font: 'sans', color: K.w });
          tx(ctx, 'basis to basis: T invertible', 830, 446, { size: 13.5, font: 'sans', color: K.s });
        });
      });
    }, { eA: 1, eB: 0, nul: 0, sum: 0, ext: 0, z: 0 });
    const n = F.note(s, 'Define P_{1} ∈ L(V) via 3.4 by P_{1}(v_{1}) = v_{1} and P_{1}(v_{k}) = 0 for k = 2, …, n; then set P_{2} = I − P_{1}.');
    s.step('3D.4 Setup: dim V = n ≥ 2, so pick a basis v<sub>1</sub>, v<sub>2</sub>, …, v<sub>n</sub> of V', t => {
      F.say(t, n, 'Define P_{1} ∈ L(V) via 3.4 by P_{1}(v_{1}) = v_{1} and P_{1}(v_{k}) = 0 for k = 2, …, n; then set P_{2} = I − P_{1}.');
    });
    s.step('3D.4 Both P<sub>1</sub> and P<sub>2</sub> are noninvertible (because n ≥ 2 ensures v<sub>2</sub> ≠ 0 exists)', t => {
      t.to(L, { nul: 1 }, { dur: 1.0 });
      F.say(t, n, 'P_{1}(v_{2}) = 0 (v_{2} ≠ 0 ⇒ P_{1} not inj) and P_{2}(v_{1}) = 0 (v_{1} ≠ 0 ⇒ P_{2} not inj).');
    });
    s.step('3D.4 Yet P<sub>1</sub> + P<sub>2</sub> = I is invertible → noninvertibles are not closed under addition', t => {
      t.to(L, { sum: 1 }, { dur: 1.2 });
      F.say(t, n, '(Note: when dim V = 1, the only noninvertible operator is 0, and {0} is a subspace.)');
    });
    s.step('3D.5 Forward (⇒): if T ∈ L(V) is invertible and T|<sub>U</sub> = S, then null S = U ∩ null T = U cap {0} = {0}.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.to(L, { z: 2 }, { dur: 0.5, delay: 0.7 });
      F.say(t, n, 'Hence S is injective (3.15).');
    });
    s.step('3D.5 Converse (⇐): extend basis u<sub>1</sub>, …, u<sub>m</sub> of U to u<sub>1</sub>, …, u<sub>m</sub>, v<sub>1</sub>, …, v<sub>k</sub> of V (2.32)', t => {
      t.to(L, { ext: 1, z: 0 }, { dur: 1.2 });
      F.say(t, n, 'S inj ⇒ Su_{1}, …, Su_{m} indep (3B.9); extend to basis Su_{1}, …, Su_{m}, w_{1}, …, w_{k} of V; Tu_{i} = Su_{i}, Tv_{j} = w_{j} is invertible.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3D.6 to 3D.8
  (function () {
    if (!document.getElementById('s-3d6-3d8-equivalence-orbits')) return;
    const s = new Scene('#s-3d6-3d8-equivalence-orbits');
    F.title(s, 'Exercises 3D.6-3D.8: S = ET keeps the null space, S = TE keeps the range, E_{2}TE_{1} keeps the nullity');
    const Vp = plane({ x: 44, y: 80, w: 372, h: 278, xr: [-1.4, 2.2], yr: [-1.2, 1.8] });
    const Wp = plane({ x: 544, y: 80, w: 372, h: 278, xr: [-1.6, 2.0], yr: [-0.7, 2.0] });
    const nT = [1, -1], rT = [1, 0.5], rS = [-0.5, 1], nS = [0.5, 1];
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 52, 400, 320, { color: K.v });
      panel(ctx, 530, 52, 400, 320, { color: K.w });
      tx(ctx, 'V = R^{2}', 60, 72, { size: 15, color: K.v, align: 'left' });
      tx(ctx, 'W = R^{2}', 852, 72, { size: 15, color: K.w, align: 'right' });
      Vp.draw(ctx); Wp.draw(ctx);
      // the maps between the panels
      vec(ctx, 438, 170, 522, 170, K.T, { width: 2.4 });
      vec(ctx, 438, 250, 522, 250, K.T, { width: 2.4 });
      tx(ctx, 'T', 480, 154, { size: 16, color: K.T });
      tx(ctx, 'S', 480, 234, { size: 16, color: K.T });
      const OV = [Vp.X(0), Vp.Y(0)], OW = [Wp.X(0), Wp.Y(0)];
      // ---------- phase A: 3D.6, T = (x + y)(1, 0.5), S = (x + y)(-0.5, 1)
      fade(ctx, p.a, () => {
        tx(ctx, '3D.6', 960 - 52, 72, { size: 15, font: 'sans', bold: true, color: K.T, align: 'right' });
        line(ctx, Vp, [0, 0], nT, K.bad, { width: 2.6 });
        tx(ctx, 'null S = null T', Vp.X(-1.1), Vp.Y(1.1) - 14, { size: 14.5, color: K.bad, align: 'left' });
        line(ctx, Vp, [1, 0.5], nT, K.v, { width: 1.4, dash: [6, 5] });
        tx(ctx, 'v + null T', Vp.X(1.95), Vp.Y(-0.8), { size: 14, color: K.v, align: 'right' });
        arrow(ctx, Vp, [1, 0.5], K.v, 'v', { dx: 8, dy: -8 });
        dot(ctx, Vp.X(1.5), Vp.Y(0), K.v, 5); tx(ctx, "v'", Vp.X(1.5) + 8, Vp.Y(0) - 10, { size: 15, color: K.v, align: 'left' });
        line(ctx, Wp, [0, 0], rT, K.w, { width: 2.4 });
        line(ctx, Wp, [0, 0], rS, K.w, { width: 2.4, dash: [7, 5] });
        tx(ctx, 'range T', Wp.X(-1.55), Wp.Y(0.12), { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'range S', Wp.X(0.35) + 8, Wp.Y(-0.55), { size: 14, color: K.w, align: 'left' });
        arrow(ctx, Wp, [1.5, 0.75], K.w, 'Tv = Tv\'', { dx: 2, dy: 26, align: 'left', width: 2.4 });
        arrow(ctx, Wp, [-0.75, 1.5], K.w, 'Sv', { dx: -8, dy: 0, align: 'right', width: 2.4 });
        bow(ctx, Wp.X(1.5) - 2, Wp.Y(0.75) - 10, Wp.X(-0.75) + 10, Wp.Y(1.5) - 6, K.T, { bend: 46, width: 2.2, u: p.e0, head: 9 });
        fade(ctx, p.e0, () => tx(ctx, 'E_{0}', Wp.X(0.55), Wp.Y(1.92), { size: 15, color: K.T }));
        // the extension E = rotation by 90 degrees on all of W
        fade(ctx, p.ext, () => {
          ctx.save(); ctx.strokeStyle = K.T; ctx.lineWidth = 1.6; ctx.setLineDash([4, 4]);
          ctx.beginPath(); ctx.arc(OW[0], OW[1], 42, -Math.atan2(0.5, 1), -Math.atan2(1, -0.5), true); ctx.stroke(); ctx.restore();
          tx(ctx, 'E: 90°', OW[0] + 34, OW[1] - 50, { size: 14, color: K.T, align: 'left' });
          dot(ctx, ...OW, K.bad, 5); tx(ctx, 'E_{0}(0) = 0 only', OW[0] + 14, OW[1] + 22, { size: 13.5, color: K.bad, align: 'left' });
        });
        fade(ctx, 1 - p.ext, () => {
          tx(ctx, 'T(x, y) = (x + y)(1, 0.5),  S(x, y) = (x + y)(-0.5, 1):  same null space', 480, 400, { size: 14.5, color: C.GREY_A });
          tx(ctx, '(<=) Sv = E(Tv) = 0 iff Tv = 0, since E is injective', 480, 430, { size: 14.5, color: K.s });
          tx(ctx, "(=>) v and v' = v + (0.5, -0.5) have Tv = Tv' and Sv = Sv': E_{0}(Tv) = Sv is well defined", 480, 460, { size: 14, color: K.T });
        });
        fade(ctx, p.ext, () => {
          tx(ctx, 'range T ⊆ W is finite-dimensional even when V is not (2.25)', 480, 400, { size: 14.5, color: K.w });
          tx(ctx, 'E_{0}(Tv) = 0 gives Sv = 0, so v ∈ null T and Tv = 0: E_{0} is injective', 480, 430, { size: 14.5, color: K.bad });
          tx(ctx, '3D.5 extends E_{0} to an invertible E ∈ L(W); here E = rotation by 90° and S = ET', 480, 460, { size: 14.5, color: K.s });
        });
      });
      // ---------- phase B (3D.7) and C (3D.8): u_1 = (0.5, 1), x_1 = (1, 0), y_1 = (0.5, 0.5), w_1 = (-1, 1)
      fade(ctx, Math.max(p.b, p.c), () => {
        tx(ctx, p.c > 0.5 ? '3D.8' : '3D.7', 960 - 52, 72, { size: 15, font: 'sans', bold: true, color: K.T, align: 'right' });
        line(ctx, Vp, [0, 0], nS, K.bad, { width: 2.2, dash: [7, 5] });
        tx(ctx, 'null S', Vp.X(0.75) + 8, Vp.Y(1.7), { size: 14.5, color: K.bad, align: 'left' });
        arrow(ctx, Vp, nS, K.v, 'u_{1}', { dx: 10, dy: 8 });
        arrow(ctx, Vp, [1, 0], K.v, 'x_{1}', { dx: 0, dy: 18, align: 'left' });
        fade(ctx, p.y, () => {
          line(ctx, Vp, [0, 0], nT, K.bad, { width: 2.6 });
          tx(ctx, 'null T', Vp.X(1.1) + 8, Vp.Y(-1.0), { size: 14.5, color: K.bad, align: 'left' });
          arrow(ctx, Vp, [-1, 1], K.v, 'w_{1}', { dx: -8, dy: 14, align: 'right' });
          arrow(ctx, Vp, [0.5, 0.5], K.v, 'y_{1}', { dx: 8, dy: -6 });
          bow(ctx, Vp.X(0.5) - 8, Vp.Y(1) - 4, Vp.X(-1) + 8, Vp.Y(1) - 6, K.T, { bend: 22, width: 2, dash: [5, 4], head: 8, u: p.y });
          bow(ctx, Vp.X(1) - 2, Vp.Y(0) - 8, Vp.X(0.5) + 6, Vp.Y(0.5) + 4, K.T, { bend: 16, width: 2, dash: [5, 4], head: 8, u: p.y });
          tx(ctx, p.c > 0.5 ? 'E_{1}' : 'E', Vp.X(-0.3), Vp.Y(1.5), { size: 15, color: K.T });
        });
        line(ctx, Wp, [0, 0], rT, K.w, { width: 2.4 });
        tx(ctx, p.c > 0.5 ? 'range T' : 'range S = range T', Wp.X(-1.55), Wp.Y(0.12), { size: 14, color: K.w, align: 'left' });
        arrow(ctx, Wp, rT, K.w, p.c > 0.5 ? 'TE_{1}x_{1}' : (p.y > 0.5 ? 'Sx_{1} = Ty_{1}' : 'Sx_{1}'), { dx: 6, dy: 16, width: 2.4 });
        fade(ctx, p.b, () => {
          dot(ctx, ...OW, K.w, 5); tx(ctx, p.y > 0.5 ? 'Su_{1} = Tw_{1} = 0' : 'Su_{1} = 0', OW[0] + 10, OW[1] + 18, { size: 13.5, color: K.w, align: 'left' });
        });
        fade(ctx, p.c, () => {
          line(ctx, Wp, [0, 0], rS, K.w, { width: 2.4, dash: [7, 5] });
          tx(ctx, 'range S', Wp.X(0.35) + 8, Wp.Y(-0.55), { size: 14, color: K.w, align: 'left' });
          arrow(ctx, Wp, rS, K.w, 'Sx_{1}', { dx: -8, dy: -4, align: 'right', width: 2.4 });
          bow(ctx, Wp.X(1) - 2, Wp.Y(0.5) - 10, Wp.X(-0.5) + 10, Wp.Y(1) - 2, K.T, { bend: 30, width: 2.2, head: 9 });
          tx(ctx, 'E_{2}: 90°', Wp.X(0.3), Wp.Y(1.34), { size: 14.5, color: K.T });
        });
        fade(ctx, p.b * (1 - p.y), () => {
          tx(ctx, '(<=) E onto V: range(TE) = T(E(V)) = T(V) = range T', 480, 400, { size: 14.5, color: K.s });
          tx(ctx, 'T(x, y) = (x + y)(1, 0.5),  S(x, y) = (x - 0.5y)(1, 0.5):  same range', 480, 430, { size: 14.5, color: C.GREY_A });
          tx(ctx, '(=>) basis u_{1} = (0.5, 1) of null S, extended by x_{1} = (1, 0);  Sx_{1} = (1, 0.5)', 480, 460, { size: 14.5, color: K.v });
        });
        fade(ctx, p.b * p.y, () => {
          tx(ctx, 'Ty_{1} = Sx_{1} for y_{1} = (0.5, 0.5);  w_{1} = (-1, 1) spans null T  (n = 2, r = 1, k = 1)', 480, 400, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'E: u_{1} ↦ w_{1}, x_{1} ↦ y_{1} sends a basis to a basis, so E is invertible (3D.3)', 480, 430, { size: 14.5, color: K.T });
          tx(ctx, 'TEu_{1} = Tw_{1} = 0 = Su_{1},  TEx_{1} = Ty_{1} = Sx_{1}:  S = TE', 480, 460, { size: 14.5, color: K.s });
        });
        fade(ctx, p.c, () => {
          tx(ctx, 'S(x, y) = (x - 0.5y)(-0.5, 1):  dim null S = dim null T = 1, different null spaces and ranges', 480, 400, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'E_{1} sends null S onto null T, so null(TE_{1}) = E_{1}^{-1}(null T) = null S;  3D.6 gives E_{2}', 480, 430, { size: 14.5, color: K.T });
          tx(ctx, 'E_{2}TE_{1}x_{1} = E_{2}(1, 0.5) = (-0.5, 1) = Sx_{1},  E_{2}TE_{1}u_{1} = 0 = Su_{1}', 480, 460, { size: 14.5, color: K.s });
        });
      });
    }, { a: 1, b: 0, c: 0, e0: 1, ext: 0, y: 0 });
    const n = F.note(s, '(⇒): Notice V/(null T) ≅ range T and range T ≤ W (fin-dim). Define E_{0} : range T → range S by E_{0}(Tv) = Sv.');
    s.step('3D.6 (⇐): If S = ET with E inv, Sv = 0 ⇔ E(Tv) = 0 ⇔ Tv = 0 ⇒ null S = null T', t => {
      t.set(L, { e0: 0 });
      t.to(L, { e0: 1 }, { dur: 1.2, delay: 0.3 });
      F.say(t, n, '(⇒): Notice V/(null T) ≅ range T and range T ≤ W (fin-dim). Define E_{0} : range T → range S by E_{0}(Tv) = Sv.');
    });
    s.step('3D.6 Subtlety when dim V = ∞: range T ≤ W is still finite-dimensional (2.25)', t => {
      t.to(L, { ext: 1 }, { dur: 1.0 });
      F.say(t, n, 'E_{0} : range T → range S ≤ W is injective (since Sv = 0 ⇒ v ∈ null S = null T ⇒ Tv = 0).');
    });
    s.step('3D.7 (⇐): E invertible ⇒ E(V) = V ⇒ range(TE) = T(E(V)) = T(V) = range T', t => {
      t.to(L, { a: 0 }, { dur: 0.6 });
      t.to(L, { b: 1 }, { dur: 0.8, delay: 0.5 });
      F.say(t, n, '(⇒): Extend basis u_{1}, …, u_{k} of null S to u_{1}, …, u_{k}, x_{1}, …, x_{r} of V (Sx_{1}, …, Sx_{r} is then a basis of range S).');
    });
    s.step('3D.7 Pick y<sub>1</sub>, …, y<sub>r</sub> ∈ V with Ty<sub>j</sub> = Sx<sub>j</sub>; since dim null T = n − r = k, pick a basis w<sub>1</sub>, …, w<sub>k</sub> of null T.', t => {
      t.to(L, { y: 1 }, { dur: 1.2 });
      F.say(t, n, 'Define inv E ∈ L(V) sending u_{i} → w_{i} and x_{j} → y_{j}; then TE agrees with S on a basis, so S = TE.');
    });
    s.step('3D.8 Combine: S = E<sub>2</sub> T E<sub>1</sub> preserves nullity since E<sub>1</sub> is a bijection and E<sub>2</sub> is injective, so null S = E<sub>1</sub><sup>−1</sup>(null T).', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 1.0 });
      F.say(t, n, 'Conversely equal nullity lets E_{1} send null S onto null T, so null(T E_{1}) = null S and 3D.6 supplies E_{2}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3D.9 and 3D.10
  (function () {
    if (!document.getElementById('s-3d9-3d10-restriction-subspace')) return;
    const s = new Scene('#s-3d9-3d10-restriction-subspace');
    F.title(s, 'Exercises 3D.9-3D.10: a complement U of null T carries T onto W; the maps that vanish on U');
    const P = plane({ x: 44, y: 84, w: 290, h: 250, xr: [-1.4, 2.0], yr: [-0.6, 1.9] });
    const u0 = [0.8, 0.2], nT = [1, -1], v = [0.5, 1.5], nn = [-1.1, 1.1], uu = [1.6, 0.4];
    const NL = { x: 402, y0: 292, k: 72 };
    const Yw = a => NL.y0 - NL.k * a;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3D.9
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 420, { title: '3D.9: T(x, y) = x + y maps V = R^{2} onto W = R', color: K.w });
        P.draw(ctx);
        line(ctx, P, [0, 0], nT, K.bad, { width: 2.4 });
        tx(ctx, 'null T', P.X(0.62) + 6, P.Y(-0.48), { size: 14.5, color: K.bad, align: 'left' });
        line(ctx, P, [0, 0], u0, K.U, { width: 3 });
        tx(ctx, 'U', P.X(-1.3), P.Y(-0.325) + 18, { size: 16, color: K.U });
        // W = R as a number line
        seg(ctx, NL.x, Yw(-0.6), NL.x, Yw(2.6), C.GREY_C, { width: 1.6 });
        tx(ctx, 'W = R', NL.x, Yw(2.6) - 14, { size: 14, color: K.w });
        for (const a of [0, 1, 2]) { seg(ctx, NL.x - 5, Yw(a), NL.x + 5, Yw(a), C.GREY_C, { width: 1.4 }); tx(ctx, String(a), NL.x + 12, Yw(a), { size: 13, font: 'sans', color: C.GREY_C, align: 'left' }); }
        // T|_U: t u_0 -> t, one point per value
        fade(ctx, 1 - p.sur, () => {
          for (const a of [1, 2]) {
            const q = [a * u0[0], a * u0[1]];
            dot(ctx, P.X(q[0]), P.Y(q[1]), K.v, 5);
            bow(ctx, P.X(q[0]) + 6, P.Y(q[1]) - 4, NL.x - 8, Yw(a), K.T, { bend: -18 - 6 * a, width: 1.8, dash: [5, 4], head: 7 });
          }
          tx(ctx, 'T|_{U}', 366, Yw(0.45), { size: 14.5, color: K.T });
          dot(ctx, NL.x, Yw(1), K.w, 5); dot(ctx, NL.x, Yw(2), K.w, 5);
        });
        // surjectivity: w = 2 = Tv, v = n + u
        fade(ctx, p.sur, () => {
          seg(ctx, P.X(nn[0]), P.Y(nn[1]), P.X(v[0]), P.Y(v[1]), C.GREY_C, { width: 1.2, dash: [3, 4] });
          seg(ctx, P.X(uu[0]), P.Y(uu[1]), P.X(v[0]), P.Y(v[1]), C.GREY_C, { width: 1.2, dash: [3, 4] });
          arrow(ctx, P, nn, K.bad, 'n', { dx: -8, dy: -4, align: 'right', width: 2.2 });
          arrow(ctx, P, uu, K.U, 'u', { dx: 2, dy: 16, width: 2.6 });
          arrow(ctx, P, v, K.v, 'v = n + u', { dx: -6, dy: -14, align: 'right' });
          bow(ctx, P.X(uu[0]) + 8, P.Y(uu[1]) - 4, NL.x - 8, Yw(2) + 2, K.T, { bend: -40, width: 2, head: 8, u: p.sur });
          bow(ctx, P.X(v[0]) + 8, P.Y(v[1]) - 2, NL.x - 8, Yw(2) - 2, K.T, { bend: -10, width: 1.6, dash: [5, 4], head: 8, u: p.sur });
          dot(ctx, NL.x, Yw(2), K.hi, 7); tx(ctx, 'w', NL.x + 26, Yw(2), { size: 15, color: K.hi, align: 'left' });
        });
        dot(ctx, P.X(0), P.Y(0), K.bad, 5);
        fade(ctx, 1 - p.sur, () => {
          tx(ctx, 'null T = span((1, -1)),  U = span((0.8, 0.2)):  V = null T ⊕ U', 245, 372, { size: 14, color: C.GREY_A });
          tx(ctx, 'T(t(0.8, 0.2)) = t:  each point of W is hit once from U', 245, 404, { size: 14.5, color: K.T });
          tx(ctx, 'null(T|_{U}) = U ∩ null T = {0}: injective', 245, 436, { size: 14.5, color: K.bad });
        });
        fade(ctx, p.sur, () => {
          tx(ctx, 'w = 2 = Tv, v = (0.5, 1.5) = (-1.1, 1.1) + (1.6, 0.4) = n + u', 245, 372, { size: 14, color: C.GREY_A });
          tx(ctx, 'Tv = Tn + Tu = 0 + 2 = T|_{U}(u)', 245, 404, { size: 14.5, color: K.T });
          tx(ctx, 'T|_{U} is injective and onto: an isomorphism U → W', 245, 436, { size: 14, font: 'sans', color: K.s });
        });
      });
      // ---- right: 3D.10 with V = R^3, U = span(e_1), W = R^2
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 52, 450, 420, { title: '3D.10: V = R^{3}, U = span(e_{1}), W = R^{2}', color: K.U });
        const col = (r, c) => (c === 0 ? K.U : C.WHITE);
        const bg = (r, c) => (c === 0 ? K.U : null);
        const mo = { cw: 30, ch: 22, size: 14, color: col, bg };
        tx(ctx, 'E = {T : Te_{1} = 0}: the first column (U) is 0', 705, 92, { size: 14, color: K.U });
        const put = (lab, x, y, cells) => { tx(ctx, lab, x - 6, y + 22, { size: 15, color: K.T, align: 'right' }); matrix(ctx, x, y, cells, mo); };
        put('S =', 546, 106, [['0', '2', '-1'], ['0', '1', '3']]);
        put('T =', 726, 106, [['0', '-1', '4'], ['0', '0', '2']]);
        fade(ctx, p.sub, () => {
          put('S + T =', 546, 166, [['0', '1', '3'], ['0', '1', '5']]);
          put('2T =', 726, 166, [['0', '-2', '8'], ['0', '0', '4']]);
          tx(ctx, 'first column stays 0: E is closed under + and scalars', 705, 228, { size: 13.5, font: 'sans', color: K.s });
        });
        // Phi(T) = T|_U = first column
        fade(ctx, p.phi, () => {
          seg(ctx, 500, 246, 910, 246, C.GREY_D, { width: 1 });
          tx(ctx, 'Φ:', 500, 284, { size: 15, color: K.T, align: 'left' });
          matrix(ctx, 526, 262, [['a', 'b', 'c'], ['d', 'e', 'f']], mo);
          vec(ctx, 626, 284, 656, 284, K.T, { width: 2, head: 8 });
          tx(ctx, 'T|_{U} =', 712, 284, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 720, 262, [['a'], ['d']], { cw: 30, ch: 22, size: 14, color: () => K.U, bg: () => K.U });
          tx(ctx, 'null Φ = E', 836, 272, { size: 14, color: K.bad });
          tx(ctx, 'range Φ = L(U, W)', 836, 298, { size: 14, color: K.w });
          tx(ctx, 'Φ(T) = 0 iff a = d = 0;  (p, q) = Φ of [[p, 0, 0], [q, 0, 0]]  (3A.13)', 705, 330, { size: 13.5, color: C.GREY_A });
        });
        // the dimension count
        fade(ctx, p.dim, () => {
          seg(ctx, 500, 346, 910, 346, C.GREY_D, { width: 1 });
          const fill = i => (i % 3 === 0 ? K.U : K.s);
          const lab = ['a', 'b', 'c', 'd', 'e', 'f'];
          slots(ctx, 506, 362, lab, { cw: 30, ch: 28, gap: 4, size: 14, color: fill, textColor: fill, fill });
          tx(ctx, 'dim L(V, W) = 3 · 2 = 6', 820, 376, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'purple: dim L(U, W) = 1 · 2 = 2', 705, 412, { size: 14, color: K.U });
          tx(ctx, 'green: dim E = 6 - 2 = 4 = (3 - 1) · 2', 705, 442, { size: 15, color: K.s });
        });
      });
    }, { eA: 1, eB: 0, sur: 0, sub: 1, phi: 0, dim: 0 });
    const n = F.note(s, 'T|_{U} is injective because null(T|_{U}) = U ∩ null T = {0} (1.46).');
    s.step('3D.9: Since V is finite-dimensional and null T ≤ V, Result 2.34 gives U ≤ V with V = null T ⊕ U.', t => {
      F.say(t, n, 'T|_{U} is injective because null(T|_{U}) = U ∩ null T = {0} (1.46).');
    });
    s.step('3D.9 Surjectivity of T|<sub>U</sub>: any w ∈ W equals Tv = T(n + u) = 0 + Tu = T|<sub>U</sub>(u) (n ∈ null T, u ∈ U).', t => {
      t.to(L, { sur: 1 }, { dur: 1.2 });
      F.say(t, n, 'By 3.63, T|_{U} is injective and surjective → isomorphism of U onto W.');
    });
    s.step('3D.10(a): 0(u)=0, (S+T)(u)=0+0=0, (cT)(u)=c·0=0 for u ∈ U → E is a subspace of L(V, W)', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.set(L, { sub: 0 });
      t.to(L, { sub: 1 }, { dur: 0.9, delay: 0.6 });
      F.say(t, n, "Follow Axler's hint: define linear Φ : L(V, W) → L(U, W) by Φ(T) = T|_{U}.");
    });
    s.step('3D.10(b) Kernel & Range of Φ: Φ(T) = 0 iff T|<sub>U</sub> = 0 iff U ≤ null T, so null Φ = E', t => {
      t.to(L, { phi: 1 }, { dur: 1.0 });
      F.say(t, n, 'By Exercise 3A.13 every S ∈ L(U, W) extends to T ∈ L(V, W), so range Φ = L(U, W).');
    });
    s.step('3D.10(b) Apply Rank-Nullity (3.21) + Theorem 3.72: dim E = dim L(V,W) − dim L(U,W)', t => {
      t.to(L, { dim: 1 }, { dur: 1.0 });
      F.say(t, n, 'dim E = (dim V)(dim W) − (dim U)(dim W) = (dim V − dim U)(dim W) (also equal to dim L(V/U, W)).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3D.11 and 3D.12
  (function () {
    if (!document.getElementById('s-3d11-3d12-product-invertibility')) return;
    const s = new Scene('#s-3d11-3d12-product-invertibility');
    F.title(s, 'Exercises 3D.11-3D.12: ST invertible forces S, T invertible; STU = I gives T^{-1} = US');
    // T = [[1, 0.5], [0, 1]], S = [[1, 0], [0.5, 1]], ST = [[1, 0.5], [0.5, 1.25]] (det 1)
    const mk = i => plane({ x: 50 + i * 136, y: 100, w: 104, h: 150, xr: [-0.3, 1.8], yr: [-0.3, 1.95], step: 1 });
    const Pq = [mk(0), mk(1), mk(2)];
    const Q = [[0, 0], [1, 0], [1, 1], [0, 1]];
    const TQ = [[0, 0], [1, 0], [1.5, 1], [0.5, 1]];
    const STQ = [[0, 0], [1, 0.5], [1.5, 1.75], [0.5, 1.25]];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3D.11
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 400, 420, { title: '3D.11: apply T, then S; the product ST is invertible', color: K.T });
        Pq.forEach(P => P.draw(ctx));
        poly(ctx, Pq[0], Q, K.v, { fillAlpha: 0.16 });
        poly(ctx, Pq[1], TQ, K.w, { fillAlpha: 0.16 });
        poly(ctx, Pq[2], STQ, K.w, { fillAlpha: 0.16 });
        tx(ctx, 'square Q', Pq[0].X(0.75), 252, { size: 14, color: K.v });
        tx(ctx, 'TQ', Pq[1].X(0.75), 252, { size: 14, color: K.w });
        tx(ctx, 'STQ', Pq[2].X(0.75), 252, { size: 14, color: K.w });
        tx(ctx, 'T', 170, 160, { size: 15, color: K.T }); tx(ctx, 'S', 306, 160, { size: 15, color: K.T });
        vec(ctx, 158, 176, 183, 176, K.T, { width: 1.8, head: 7 });
        vec(ctx, 294, 176, 319, 176, K.T, { width: 1.8, head: 7 });
        // the would-be kernel vector of T
        fade(ctx, p.k * (1 - p.sr), () => {
          const P0 = Pq[0], P1 = Pq[1], P2 = Pq[2];
          vec(ctx, P0.X(0), P0.Y(0), P0.X(1.2), P0.Y(1.5), K.bad, { width: 2.4, dash: [5, 4] });
          tx(ctx, 'v ≠ 0', P0.X(1.2) - 4, P0.Y(1.5) - 12, { size: 14, color: K.bad, align: 'right' });
          dot(ctx, P1.X(0), P1.Y(0), K.bad, 6); tx(ctx, 'Tv = 0', P1.X(0) + 6, P1.Y(1.6), { size: 14, color: K.bad, align: 'left' });
          dot(ctx, P2.X(0), P2.Y(0), K.bad, 6); tx(ctx, 'STv = 0', P2.X(0) + 6, P2.Y(1.85), { size: 14, color: K.bad, align: 'left' });
          cross(ctx, P2.X(0), P2.Y(0), 9, K.bad);
        });
        fade(ctx, p.sr, () => {
          const P2 = Pq[2];
          ctx.save(); ctx.globalAlpha *= 0.12; ctx.fillStyle = K.w; ctx.fillRect(P2.x, P2.y, P2.w, P2.h); ctx.restore();
          tx(ctx, 'range(ST) = V', P2.X(0.75), 274, { size: 14, color: K.w });
        });
        fade(ctx, 1 - p.sr, () => {
          tx(ctx, 'T = [[1, 0.5], [0, 1]],  S = [[1, 0], [0.5, 1]]', 230, 330, { size: 14, color: C.GREY_A });
          tx(ctx, 'if Tv = 0 then (ST)v = S(0) = 0, so v = 0', 230, 366, { size: 14.5, color: K.bad });
          tx(ctx, 'T is injective, hence invertible (3.65)', 230, 398, { size: 14, font: 'sans', color: K.s });
          tx(ctx, '(dim V < ∞ is used here)', 230, 428, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
        fade(ctx, p.sr, () => {
          tx(ctx, 'S = (ST)T^{-1}: a product of invertibles (3D.2)', 230, 336, { size: 14.5, color: K.T });
          tx(ctx, 'directly: range S ⊇ range(ST) = V', 230, 370, { size: 14.5, color: K.w });
          tx(ctx, 'S is surjective, hence invertible (3.65)', 230, 404, { size: 14, font: 'sans', color: K.s });
        });
      });
      // ---- right: 3D.12 with S = [[0.5, -1], [0, 1]], T = [[2, 0], [0, 1]], U = [[1, 1], [0, 1]]
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 450, 52, 480, 420, { title: '3D.12: a 2-by-2 example of STU = I', color: K.s });
        const mo = { cw: 36, ch: 23, size: 14 };
        const mx = (x, y, cells, color, bgc) => matrix(ctx, x, y, cells, Object.assign({}, mo, { color: () => color, bg: bgc ? () => bgc : null }));
        // row 1: S T U = I
        const r1 = 96;
        mx(476, r1, M2('0.5', '-1', '0', '1'), C.WHITE);
        mx(560, r1, M2('2', '0', '0', '1'), C.WHITE);
        mx(644, r1, M2('1', '1', '0', '1'), C.WHITE);
        tx(ctx, '=', 740, r1 + 23, { size: 16, color: C.GREY_A });
        mx(760, r1, M2('1', '0', '0', '1'), K.s);
        ['S', 'T', 'U'].forEach((n, i) => tx(ctx, n, 512 + i * 84, r1 + 60, { size: 15, color: K.T }));
        tx(ctx, 'I', 796, r1 + 60, { size: 15, color: K.s });
        fade(ctx, p.g1 * (1 - p.g2), () => seg(ctx, 560, r1 + 74, 716, r1 + 74, K.hi, { width: 2.4 }));
        fade(ctx, p.g2 * (1 - p.g3), () => seg(ctx, 476, r1 + 74, 632, r1 + 74, K.hi, { width: 2.4 }));
        // row 2: S^{-1} = TU
        fade(ctx, p.g1, () => {
          tx(ctx, 'S(TU) = I:  S^{-1} = TU =', 664, 207, { size: 15, color: K.T, align: 'right' });
          mx(676, 184, M2('2', '2', '0', '1'), K.w);
        });
        // row 3: U^{-1} = ST
        fade(ctx, p.g2, () => {
          tx(ctx, '(ST)U = I:  U^{-1} = ST =', 664, 263, { size: 15, color: K.T, align: 'right' });
          mx(676, 240, M2('1', '-1', '0', '1'), K.w);
          tx(ctx, 'T = S^{-1}U^{-1} = (TU)(ST) =', 664, 319, { size: 15, color: C.GREY_A, align: 'right' });
          mx(676, 296, M2('2', '0', '0', '1'), C.WHITE);
          tx(ctx, '= T', 768, 319, { size: 15, color: K.s, align: 'left' });
        });
        // row 4: T^{-1} = US, not SU
        fade(ctx, p.g3, () => {
          tx(ctx, 'T^{-1} = US =', 574, 383, { size: 15, color: K.s, align: 'right' });
          mx(584, 360, M2('0.5', '0', '0', '1'), K.s, K.s);
          tx(ctx, 'SU =', 738, 383, { size: 15, color: K.bad, align: 'right' });
          mx(748, 360, M2('0.5', '-0.5', '0', '1'), K.bad, K.bad);
          tx(ctx, '≠ T^{-1}', 832, 383, { size: 15, color: K.bad, align: 'left' });
          tx(ctx, 'T(US) = S^{-1}(STU)S = I and (US)T = U(STU)U^{-1} = I', 690, 442, { size: 14, color: C.GREY_A });
        });
        fade(ctx, 1 - p.g1, () => {
          tx(ctx, 'regroup the same product two ways', 690, 214, { size: 14, font: 'sans', color: C.GREY_B });
        });
      });
    }, { eA: 1, eB: 0, k: 1, sr: 0, g1: 0, g2: 0, g3: 0 });
    const n = F.note(s, 'If Tv = 0 then (ST)v = S(0) = 0 ⇒ v = 0 (since ST inj) → T is injective, so T is invertible (3.65).');
    s.step('3D.11 (⇐) is 3D.2; for (⇒) on fin-dim V, suppose ST in L(V) is invertible (hence injective and surjective).', t => {
      t.set(L, { k: 0 });
      t.to(L, { k: 1 }, { dur: 1.0, delay: 0.3 });
      F.say(t, n, 'If Tv = 0 then (ST)v = S(0) = 0 ⇒ v = 0 (since ST inj) → T is injective, so T is invertible (3.65).');
    });
    s.step('3D.11 What about S? Since T is invertible, S = (ST) T<sup>−1</sup> is a product of two invertibles → S is invertible (3D.2).', t => {
      t.to(L, { sr: 1 }, { dur: 1.0 });
      F.say(t, n, '(Or directly: range S ≥ range(ST) = V ⇒ S surjective ⇒ S invertible by 3.65.)');
    });
    s.step('3D.12 Given STU = I in L(V) with dim V &lt; ∞: group as S(TU) = I (which is invertible)', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.to(L, { g1: 1 }, { dur: 1.0, delay: 0.6 });
      F.say(t, n, 'By 3D.11 (or 3.68), S is invertible with S^{−1} = TU.');
    });
    s.step('3D.12 Group the other way as (ST)U = I: by 3D.11 (or 3.68), U is invertible with U<sup>−1</sup> = ST.', t => {
      t.to(L, { g2: 1 }, { dur: 1.0 });
      F.say(t, n, 'Multiply S^{−1} = TU on the right by U^{−1}: T = S^{−1} U^{−1}.');
    });
    s.step('3D.12 Apply 3D.2 & 3D.1 to T = S<sup>−1</sup> U<sup>−1</sup>: T is invertible and T<sup>−1</sup> = (U<sup>−1</sup>)<sup>−1</sup> (S<sup>−1</sup>)<sup>−1</sup> = US.', t => {
      t.to(L, { g3: 1 }, { dur: 1.0 });
      F.say(t, n, '(Check: T^{−1} is US, not SU; Exercise 3D.13 shows this can fail when V is infinite-dimensional.)');
    });
    s.done();
  })();
})();
