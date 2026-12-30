/* Axler, Linear Algebra Done Right 4e, ch05x3 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, clamp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // The graph of f on [a, b] in plane P, clipped to its box.
  function graph(ctx, P, f, a, b, color, o = {}) {
    clipP(ctx, P, () => {
      ctx.save();
      ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.setLineDash(o.dash || []);
      ctx.beginPath();
      const n = o.n ?? 200;
      for (let i = 0; i <= n; i++) {
        const x = a + (b - a) * i / n;
        const y = Math.max(P.y - 60, Math.min(P.y + P.h + 60, P.Y(f(x))));
        if (i) ctx.lineTo(P.X(x), y); else ctx.moveTo(P.X(x), y);
      }
      ctx.stroke(); ctx.restore();
    });
  }
  // A full line through (x0, y0) with direction (dx, dy), clipped to plane P.
  function line(ctx, P, x0, y0, dx, dy, color, o = {}) {
    clipP(ctx, P, () => seg(ctx, P.X(x0 - 30 * dx), P.Y(y0 - 30 * dy), P.X(x0 + 30 * dx), P.Y(y0 + 30 * dy), color, o));
  }
  // A tinted rectangle.
  function box(ctx, x, y, w, h, color, a = 0.16) {
    ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore();
  }
  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A labelled node box (Hasse diagram, factor boxes).
  function node(ctx, x, y, w, h, text, color, o = {}) {
    panel(ctx, x - w / 2, y - h / 2, w, h, { color, radius: 6, fill: o.fill, fillAlpha: o.fillAlpha ?? 0.18, width: o.width ?? 1.6 });
    tx(ctx, text, x, y + 1, { size: o.size ?? 14.5, color: o.textColor || C.WHITE });
  }

  // ---------------------------------------------------------------- Scene 1: 5A.30-5A.33
  (function () {
    if (!document.getElementById('s-5a30-5a33-poly-powers-inj-surj')) return;
    const s = new Scene('#s-5a30-5a33-poly-powers-inj-surj');
    F.title(s, 'Exercises 5A.30-5A.33: zeros of an annihilating polynomial, T^{4} = -I on R^{2}, and powers T^{m}');
    const pz = z => (z - 2) * (z - 3) * (z - 4);
    const PA = plane({ x: 48, y: 84, w: 398, h: 200, xr: [1.2, 4.8], yr: [-1.6, 1.6], equal: false, xlab: 'λ', ticks: { x: [2, 3, 4], y: [-1, 1] } });
    const PB = plane({ x: 506, y: 80, w: 414, h: 262, xr: [-2.7, 2.7], yr: [-2.7, 2.7] });
    const r5 = Math.sqrt(5), th0 = Math.atan2(1, 2);
    const orbit = j => [r5 * Math.cos(th0 + j * Math.PI / 4), r5 * Math.sin(th0 + j * Math.PI / 4)];
    const L = F.layer(s, (ctx, p) => {
      // ---- left, phase A: 5A.30
      fade(ctx, (1 - p.C) * (1 - p.D) * (0.55 + 0.45 * p.eA), () => {
        panel(ctx, 24, 50, 446, 422, { title: '5A.30: p(z) = (z - 2)(z - 3)(z - 4) and p(T) = 0', color: K.p });
        PA.draw(ctx);
        graph(ctx, PA, pz, 1.2, 4.8, K.p, { width: 2.8 });
        tx(ctx, 'p(λ)', PA.X(4.3) - 10, PA.Y(1.25), { size: 15, color: K.p, align: 'right' });
        [2, 3, 4].forEach(r => dot(ctx, PA.X(r), PA.Y(0), K.e, 6));
        const lam = p.lam, pv = pz(lam), zero = Math.abs(pv) < 0.005;
        seg(ctx, PA.X(lam), PA.Y(0), PA.X(lam), PA.Y(pv), K.hi, { width: 1.8, dash: [4, 4] });
        dot(ctx, PA.X(lam), PA.Y(pv), K.hi, 6, { hollow: zero });
        tx(ctx, zero ? 'λ = ' + lam.toFixed(0) + ',  p(λ) = 0' : 'λ = ' + lam.toFixed(2) + ',  p(λ) = ' + pv.toFixed(2),
          246, 314, { size: 15, color: zero ? K.e : K.hi });
        tx(ctx, 'Tv = λv with v ≠ 0  ⇒  (T - cI)v = (λ - c)v', 246, 346, { size: 15, color: K.v });
        tx(ctx, '0 = (T - 2I)(T - 3I)(T - 4I)v = (λ - 2)(λ - 3)(λ - 4)v', 246, 376, { size: 14.5, color: C.GREY_A });
        tx(ctx, zero ? 'p(λ)v = 0v = 0 is possible: λ is a zero of p'
          : 'p(λ)v = ' + pv.toFixed(2) + 'v ≠ 0, so this λ is not an eigenvalue', 246, 406, { size: 14, font: 'sans', color: zero ? K.e : K.bad });
        tx(ctx, 'v ≠ 0 forces p(λ) = 0:  λ ∈ {2, 3, 4}', 246, 442, { size: 16, color: K.e, bold: true });
      });
      // ---- left, phase C: 5A.32
      fade(ctx, p.C * (1 - p.D), () => {
        panel(ctx, 24, 50, 446, 422, { title: '5A.32: T has no eigenvalues and T^{4} = I', color: K.p });
        tx(ctx, 'z^{4} - 1 = (z - 1)(z + 1)(z^{2} + 1)', 247, 98, { size: 16, color: K.p });
        tx(ctx, '0 = T^{4} - I = (T - I)(T + I)(T^{2} + I)', 247, 128, { size: 16, color: K.p });
        const xs = [96, 226, 366], labs = ['T - I', 'T + I', 'T^{2} + I'];
        xs.forEach((x, i) => {
          const gone = i < 2 ? clamp(p.peel * 3 - i) : 0;
          fade(ctx, 1 - 0.65 * gone, () => {
            const col = i < 2 ? K.s : (p.peel > 0.98 ? K.hi : K.p);
            node(ctx, x, 172, i < 2 ? 100 : 120, 38, labs[i], col, { fill: col, size: 16 });
            if (i < 2) {
              tx(ctx, 'null(' + labs[i] + ') = {0}', x, 208, { size: 13.5, color: K.s });
              tx(ctx, 'as ' + (i ? '-1' : '1') + ' ∉ eig(T)', x, 228, { size: 13.5, color: C.GREY_B });
            }
          });
          if (i < 2 && gone > 0.5) cross(ctx, x, 172, 10, K.bad);
        });
        tx(ctx, 'injective', 161, 252, { size: 13.5, font: 'sans', color: K.s, bold: true });
        seg(ctx, 52, 244, 120, 244, K.s, { width: 1.4 }); seg(ctx, 202, 244, 272, 244, K.s, { width: 1.4 });
        tx(ctx, 'for any v ∈ V:', 44, 284, { size: 14, font: 'sans', color: C.GREY_B, align: 'left' });
        const rows = [
          ['x = (T + I)(T^{2} + I)v and (T - I)x = 0', '⇒  x = 0'],
          ['w = (T^{2} + I)v and (T + I)w = x = 0', '⇒  w = 0'],
          ['so (T^{2} + I)v = 0 for every v ∈ V', '']
        ];
        rows.forEach((r, i) => fade(ctx, clamp(p.peel * 3 - i), () => {
          tx(ctx, r[0], 44, 316 + i * 34, { size: 14.5, color: C.GREY_A, align: 'left' });
          if (r[1]) tx(ctx, r[1], 446, 316 + i * 34, { size: 14.5, color: K.s, align: 'right' });
        }));
        fade(ctx, clamp(p.peel * 3 - 2), () => tx(ctx, 'T^{2} + I = 0, that is T^{2} = -I', 247, 438, { size: 17, color: K.hi, bold: true }));
      });
      // ---- right, phase B: 5A.31
      fade(ctx, (1 - p.D) * (0.55 + 0.45 * Math.max(p.eB, p.C)), () => {
        panel(ctx, 490, 50, 446, 422, { title: '5A.31: T rotates R^{2} counterclockwise by π/4', color: K.T });
        PB.draw(ctx);
        const o = [PB.X(0), PB.Y(0)], R = r5 * PB.k;
        ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1.4; ctx.setLineDash([4, 5]);
        ctx.beginPath(); ctx.arc(...o, R, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
        const names = ['v', 'Tv', 'T^{2}v', 'T^{3}v', 'T^{4}v = -v'];
        for (let j = 4; j >= 0; j--) {
          const u = j <= 1 ? 1 : clamp(p.orb * 3 - (j - 2));
          if (u <= 0.001) continue;
          const [a, b] = orbit(j), col = j === 0 ? K.v : (j === 4 ? K.hi : K.w);
          vec(ctx, ...o, PB.X(a), PB.Y(b), col, { width: j === 0 || j === 4 ? 3.2 : 2.6 });
          if (j >= 1) {
            ctx.save(); ctx.strokeStyle = K.T; ctx.lineWidth = 2; ctx.globalAlpha *= u;
            ctx.beginPath(); ctx.arc(...o, 30 + 6 * j, -(th0 + (j - 1) * Math.PI / 4), -(th0 + (j - 1 + u) * Math.PI / 4), true); ctx.stroke(); ctx.restore();
          }
          fade(ctx, u, () => {
            const ang = th0 + j * Math.PI / 4, c = Math.cos(ang);
            const lx = PB.X((r5 + 0.3) * c), ly = PB.Y((r5 + 0.3) * Math.sin(ang));
            tx(ctx, names[j], lx, ly, { size: 15, color: col, align: c > 0.35 ? 'left' : (c < -0.35 ? 'right' : 'center') });
          });
        }
        tx(ctx, 'v = (2, 1):  T^{2}v = (-1, 2),  T^{4}v = (-2, -1)', 713, 360, { size: 14, color: C.GREY_B });
        tx(ctx, 'T(x, y) = ((x - y)/√2, (x + y)/√2)', 713, 388, { size: 15, color: K.T });
        fade(ctx, clamp(p.orb * 2), () => tx(ctx, 'T^{2}(x, y) = (-y, x): rotation by π/2', 713, 414, { size: 15, color: K.w }));
        fade(ctx, clamp(p.orb * 2 - 1), () => tx(ctx, 'T^{4}(x, y) = (-x, -y), so T^{4} = -I', 713, 440, { size: 15, color: K.hi }));
        fade(ctx, p.C, () => tx(ctx, 'R = T^{2} fits 5A.32: no eigenvalues, R^{4} = I, R^{2} = -I', 713, 462, { size: 13, font: 'sans', color: K.e }));
      });
      // ---- phase D: 5A.33
      fade(ctx, p.D, () => {
        panel(ctx, 24, 50, 912, 422, { title: '5A.33 with m = 3:  T^{3} = T ∘ T ∘ T on V', color: K.T });
        const xs = [150, 360, 570, 780], cy = 172;
        xs.forEach((x, i) => {
          blob(ctx, x, cy, 78, 72, K.v);
          for (let j = 1; j <= i; j++) blob(ctx, x, cy + 8, 62 - 15 * (j - 1), 54 - 14 * (j - 1), K.w, { fillAlpha: 0.12, width: 1.6 });
          tx(ctx, 'V', x - 44, cy - 40, { size: 17, color: K.v, bold: true });
        });
        for (let i = 0; i < 3; i++) {
          vec(ctx, xs[i] + 80, cy - 16, xs[i + 1] - 80, cy - 16, K.T, { width: 2.6 });
          tx(ctx, 'T', (xs[i] + xs[i + 1]) / 2, cy - 32, { size: 16, color: K.T });
        }
        ['range T ⊆ V', 'range T^{2} ⊆ range T', 'range T^{3} ⊆ range T^{2}'].forEach((t, i) =>
          tx(ctx, t, xs[i + 1], cy + 92, { size: 13.5, color: K.w }));
        bow(ctx, xs[0], cy + 110, xs[3], cy + 110, K.T, { bend: 22, label: 'T^{3}', width: 2 });
        // null T: v with Tv = 0, then 0 stays 0
        dot(ctx, xs[0] + 6, cy + 24, K.bad, 5.5);
        tx(ctx, 'v ∈ null T', xs[0] + 6, cy + 44, { size: 13.5, color: K.bad });
        for (let i = 1; i < 4; i++) {
          dot(ctx, xs[i], cy + 24, C.GREY_A, 4.5);
          tx(ctx, '0', xs[i], cy + 40, { size: 14, color: C.GREY_A });
          vec(ctx, xs[i - 1] + (i === 1 ? 14 : 10), cy + 24, xs[i] - 9, cy + 24, K.bad, { width: 1.8, dash: [5, 4], head: 8 });
        }
        tx(ctx, 'Tv = 0  ⇒  T^{m}v = T^{m-1}(Tv) = 0', 250, 344, { size: 15, color: K.bad });
        tx(ctx, 'null T ⊆ null T^{m}:  T^{m} injective ⇒ T injective', 250, 372, { size: 14, color: C.GREY_A });
        tx(ctx, 'T injective ⇒ T^{m} injective:', 250, 404, { size: 14, color: C.GREY_A });
        tx(ctx, 'a composition of injective maps is injective', 250, 428, { size: 13.5, font: 'sans', color: C.GREY_B });
        tx(ctx, 'range T^{m} = T(range T^{m-1}) ⊆ range T', 700, 344, { size: 15, color: K.w });
        tx(ctx, 'T^{m} surjective ⇒ T surjective', 700, 372, { size: 14, color: C.GREY_A });
        tx(ctx, 'T surjective ⇒ T^{m} surjective:', 700, 404, { size: 14, color: C.GREY_A });
        tx(ctx, 'a composition of surjections is surjective', 700, 428, { size: 13.5, font: 'sans', color: C.GREY_B });
        seg(ctx, 480, 330, 480, 450, C.GREY_D, { width: 1.2 });
      });
    }, { eA: 1, lam: 1.6, eB: 0, orb: 0, C: 0, peel: 0, D: 0 });
    const n = F.note(s, 'Applying (T-2I)(T-3I)(T-4I) gives (λ-2)(λ-3)(λ-4)v = 0 → since v ≠ 0, λ is 2, 3 or 4.');
    s.step('5A.30: If Tv = λ v (v ≠ 0), then (T − cI)v = (λ − c)v for any scalar c', t => {
      t.to(L, { lam: 3 }, { dur: 1.8 });
      F.say(t, n, 'Applying (T-2I)(T-3I)(T-4I) gives (λ-2)(λ-3)(λ-4)v = 0 → since v ≠ 0, λ is 2, 3 or 4.');
    });
    s.step('5A.31 On R<sup>2</sup>, let T rotate counterclockwise by π/4 (45 deg): T(x, y) = ((x − y)/√(2), (x + y)/√(2)).', t => {
      t.to(L, { eA: 0, eB: 1, orb: 1 }, { dur: 2 });
      F.say(t, n, 'Then T^{2}(x, y) = (−y, x) (90-deg rotation), so T^{4}(x, y) = (T^{2})^{2}(x, y) = (−x, −y), i.e. T^{4} = −I.');
    });
    s.step('5A.32 Factor z<sup>4</sup> − 1 = (z − 1)(z + 1)(z<sup>2</sup> + 1); by 5.17a, 0 = T<sup>4</sup> − I = (T − I)(T + I)(T<sup>2</sup> + I).', t => {
      t.to(L, { C: 1 }, { dur: 1.1 });
      F.say(t, n, 'Because neither 1 nor −1 is an eigenvalue of T, both T − I and T + I are injective: their null spaces are {0}.');
    });
    s.step('5A.32 Peel off injective left factors: for any v ∈ V, (T − I)((T + I)(T<sup>2</sup> + I)v) = 0 ⇒ (T + I)(T<sup>2</sup> + I)v = 0 ⇒ (T<sup>2</sup> + I)v = 0.', t => {
      t.to(L, { peel: 1 }, { dur: 1.8 });
      F.say(t, n, 'Hence T^{2} + I = 0, i.e., T^{2} = −I.');
    });
    s.step('5A.33(a)-(b): Tv = 0 ⇒ T<sup>m</sup> v = T<sup>m−1</sup>(Tv) = 0 (so T<sup>m</sup> inj ⇒ T inj); conversely T inj ⇒ T<sup>m</sup> inj, as a composition of injective maps.', t => {
      t.to(L, { D: 1 }, { dur: 1.1 });
      F.say(t, n, 'range(T^{m}) = T(range T^{m−1}) ≤ range T (so T^{m} surj ⇒ T surj); T surj ⇒ T^{m} surj, as surjections compose.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 5A.34-5A.36
  (function () {
    if (!document.getElementById('s-5a34-5a36-exp-cos-independence')) return;
    const s = new Scene('#s-5a34-5a36-exp-cos-independence');
    F.title(s, 'Exercises 5A.34-5A.36: independent lists are eigenvector lists, and Theorem 5.11 at work on functions');
    const P2 = plane({ x: 40, y: 84, w: 274, h: 214, xr: [-0.6, 2.6], yr: [-0.5, 3.4] });
    const PE = plane({ x: 364, y: 84, w: 552, h: 214, xr: [-1.6, 1.6], yr: [-2.4, 4.6], equal: false, ticks: { x: [-1, 1], y: [1] }, xlab: 'x' });
    const PC = plane({ x: 364, y: 84, w: 552, h: 214, xr: [-3.3, 3.3], yr: [-2.4, 2.4], equal: false, ticks: { x: [-3, -2, -1, 1, 2, 3], y: [-2, 1, 2] }, xlab: 'x' });
    const FC = [C.BLUE, '#a8e2f0', '#3d9fc0'];
    const LE = [-1, 0.5, 2], LC = [1, 2, 3];
    // vertical number line for eigenvalues at x = 896
    function eigLine(ctx, lo, hi, vals, labs, color) {
      const Yv = v => 448 - (v - lo) / (hi - lo) * 116;
      seg(ctx, 896, 332, 896, 452, C.GREY_C, { width: 1.4 });
      tx(ctx, 'eigenvalues', 896, 320, { size: 13, font: 'sans', color });
      vals.forEach((v, i) => { dot(ctx, 896, Yv(v), color, 5.5); tx(ctx, labs[i], 884, Yv(v), { size: 14, color, align: 'right' }); });
    }
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5A.34
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 306, 422, { title: '5A.34 in V = R^{2}', color: K.v });
        P2.draw(ctx);
        const o = [P2.X(0), P2.Y(0)];
        line(ctx, P2, 0, 0, 2, 0.5, K.U, { width: 1.4, dash: [3, 5] });
        line(ctx, P2, 0, 0, 0.5, 1.5, K.U, { width: 1.4, dash: [3, 5] });
        vec(ctx, ...o, P2.X(1), P2.Y(3), K.T, { width: 2.2, dash: [6, 4] });
        tx(ctx, 'Tv_{2} = 2v_{2}', P2.X(1) + 8, P2.Y(3) + 4, { size: 14, color: K.T, align: 'left' });
        vec(ctx, ...o, P2.X(2), P2.Y(0.5), K.v, { width: 3 });
        vec(ctx, ...o, P2.X(0.5), P2.Y(1.5), K.v, { width: 3 });
        tx(ctx, 'v_{2}', P2.X(0.5) - 8, P2.Y(1.5) - 4, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'v_{1}', P2.X(2), P2.Y(0.5) + 15, { size: 15, color: K.v });
        tx(ctx, 'Tv_{1} = 1v_{1}', P2.X(1.55), P2.Y(0.88), { size: 14, color: K.T });
        tx(ctx, 'extend v_{1}, ..., v_{m} to a basis of V', 177, 318, { size: 13.5, font: 'sans', color: C.GREY_B });
        const names = ['v_{1}', 'v_{2}', '...', 'v_{m}', 'u_{1}', '...', 'u_{s}'];
        const fac = ['×1', '×2', '', '×m', '×0', '', '×0'];
        slots(ctx, 39, 334, names, { cw: 36, gap: 4, ch: 34, size: 14, color: i => (i < 4 ? K.v : C.GREY_B), textColor: i => (i < 4 ? K.v : C.GREY_A) });
        fac.forEach((f, i) => tx(ctx, f, 39 + i * 40 + 18, 386, { size: 14, color: i < 4 ? K.e : C.GREY_C }));
        tx(ctx, 'Tv_{j} = jv_{j},  Tu_{i} = 0  (Lemma 3.4)', 177, 418, { size: 14.5, color: K.T });
        tx(ctx, 'distinct eigenvalues 1, 2, ..., m', 177, 446, { size: 14.5, color: K.e });
      });
      // ---- right, exponentials: 5A.35
      fade(ctx, (1 - p.cs) * (0.55 + 0.45 * p.eB), () => {
        panel(ctx, 344, 50, 592, 422, { title: '5A.35: D f = f′ on V = span(exp(λ_{1}x), ..., exp(λ_{n}x))', color: K.v });
        PE.draw(ctx);
        LE.forEach((l, i) => graph(ctx, PE, x => Math.exp(l * x), -1.6, 1.6, FC[i], { width: 2.8 }));
        fade(ctx, p.f, () => LE.forEach(l => graph(ctx, PE, x => l * Math.exp(l * x), -1.6, 1.6, K.T, { width: 2, dash: [6, 5] })));
        tx(ctx, 'e^{-x}', PE.X(-0.95) + 6, PE.Y(3.1), { size: 15, color: FC[0], align: 'left' });
        tx(ctx, 'e^{0.5x}', PE.X(1.45), PE.Y(Math.exp(0.725)) + 18, { size: 15, color: FC[1] });
        tx(ctx, 'e^{2x}', PE.X(0.66) - 8, PE.Y(Math.exp(1.32)), { size: 15, color: FC[2], align: 'right' });
        fade(ctx, p.f, () => {
          tx(ctx, 'Df_{1} = -f_{1}', PE.X(-0.55) + 8, PE.Y(-1.75) + 12, { size: 14, color: K.T, align: 'left' });
          tx(ctx, 'Df_{3} = 2f_{3}', PE.X(0.3) - 8, PE.Y(4.1), { size: 14, color: K.T, align: 'right' });
          dot(ctx, PE.X(0), PE.Y(1), K.hi, 6);
        });
        tx(ctx, 'example: λ = -1, 0.5, 2 and f_{k}(x) = exp(λ_{k}x)', 370, 324, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, '(exp(λ_{k}x))′ = λ_{k}exp(λ_{k}x) ∈ V, so D ∈ L(V)', 370, 352, { size: 14.5, color: K.T, align: 'left' });
        fade(ctx, p.f, () => {
          tx(ctx, 'f_{k}(0) = 1, so f_{k} ≠ 0;  Df_{k} = λ_{k}f_{k} (dashed)', 370, 384, { size: 14.5, color: K.hi, align: 'left' });
          tx(ctx, 'distinct λ_{k}: f_{1}, ..., f_{n} independent (5.11)', 370, 414, { size: 14.5, color: K.s, align: 'left' });
          tx(ctx, 'no Wronskian needed', 370, 442, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
        });
        fade(ctx, 0.35 + 0.65 * p.f, () => eigLine(ctx, -1.5, 2.5, LE, ['-1', '0.5', '2'], K.e));
      });
      // ---- right, cosines: 5A.36
      fade(ctx, p.cs, () => {
        panel(ctx, 344, 50, 592, 422, { title: '5A.36: T f = f′′ on V = span(cos(λ_{1}x), ..., cos(λ_{n}x))', color: K.v });
        PC.draw(ctx);
        LC.forEach((l, i) => graph(ctx, PC, x => Math.cos(l * x), -3.3, 3.3, FC[i], { width: i === 1 ? 3 : 2.4 }));
        tx(ctx, 'cos x', PC.X(-3.1), PC.Y(-1) - 12, { size: 14, color: FC[0] });
        tx(ctx, 'cos 2x', PC.X(1.57), PC.Y(1) - 12, { size: 14, color: FC[1] });
        tx(ctx, 'cos 3x', PC.X(-2.09), PC.Y(1) - 12, { size: 14, color: FC[2] });
        fade(ctx, p.odd * (1 - 0.6 * p.dist), () => {
          graph(ctx, PC, x => -2 * Math.sin(2 * x), -3.3, 3.3, K.bad, { width: 2.2, dash: [6, 5] });
          const a = 0.6, fa = -2 * Math.sin(2 * a);
          seg(ctx, PC.X(-a), PC.Y(-fa), PC.X(a), PC.Y(fa), K.bad, { width: 1.4, dash: [2, 4] });
          dot(ctx, PC.X(-a), PC.Y(-fa), K.bad, 5); dot(ctx, PC.X(a), PC.Y(fa), K.bad, 5);
          tx(ctx, '(cos 2x)′ = -2 sin 2x: odd', PC.X(0.95), PC.Y(fa) + 4, { size: 14, color: K.bad, align: 'left' });
          const ca = Math.cos(2 * a);
          seg(ctx, PC.X(-a), PC.Y(ca), PC.X(a), PC.Y(ca), FC[1], { width: 1.4, dash: [2, 4] });
          dot(ctx, PC.X(-a), PC.Y(ca), FC[1], 4.5); dot(ctx, PC.X(a), PC.Y(ca), FC[1], 4.5);
        });
        fade(ctx, p.dist, () => {
          dot(ctx, PC.X(0), PC.Y(1), K.hi, 6);
          tx(ctx, 'cos(λ_{k}·0) = 1', PC.X(0) + 10, PC.Y(1) - 14, { size: 14, color: K.hi, align: 'left' });
        });
        tx(ctx, 'example: λ = 1, 2, 3; each cos(λ_{k}x) is even', 370, 324, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, '(cos(λ_{k}x))′ = -λ_{k}sin(λ_{k}x) is odd and nonzero:', 370, 350, { size: 14.5, color: K.bad, align: 'left' });
        tx(ctx, 'not in the span of even functions, so use f′′', 370, 374, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
        tx(ctx, 'T cos(λ_{k}x) = -λ_{k}^{2}cos(λ_{k}x), so T ∈ L(V)', 370, 402, { size: 14.5, color: K.T, align: 'left' });
        fade(ctx, p.dist, () => {
          tx(ctx, 'λ_{k} > 0 distinct  ⇒  -λ_{k}^{2} distinct', 370, 430, { size: 14.5, color: K.e, align: 'left' });
          tx(ctx, 'cos(λ_{1}x), ..., cos(λ_{n}x) independent (5.11)', 370, 456, { size: 14.5, color: K.s, align: 'left' });
        });
        fade(ctx, 0.35 + 0.65 * p.dist, () => eigLine(ctx, -10, 0.5, [-1, -4, -9], ['-1', '-4', '-9'], K.e));
      });
    }, { eA: 1, eB: 0, f: 0, cs: 0, odd: 0, dist: 0 });
    const n = F.note(s, 'Define T ∈ L(V) via Lemma 3.4 by Tv_{j} = j v_{j} (j = 1, …, m) and Tu_{i} = 0 (i = 1, …, s): distinct eigenvalues 1, …, m.');
    s.step('5A.34 (⇐) is Theorem 5.11; for (⇒), extend independent v<sub>1</sub>, …, v<sub>m</sub> to a basis v<sub>1</sub>, …, v<sub>m</sub>, u<sub>1</sub>, …, u<sub>s</sub> of V.', t => {
      F.say(t, n, 'Define T ∈ L(V) via Lemma 3.4 by Tv_{j} = j v_{j} (j = 1, …, m) and Tu_{i} = 0 (i = 1, …, s): distinct eigenvalues 1, …, m.');
    });
    s.step('5A.35 Avoid Wronskian determinants completely: let V = span(e<sup>λ<sub>1</sub> x</sup>, …, e<sup>λ<sub>n</sub> x</sup>).', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1.1 });
      F.say(t, n, "Because (e^{λk x})′ = λ_{k} e^{λk x} lies in V, Df = f′ defines an operator D on V.");
    });
    s.step('5A.35 Check eigenvector conditions: each f<sub>k</sub>(x) = e<sup>λ<sub>k</sub> x</sup> is nonzero (f<sub>k</sub>(0) = 1) and Df<sub>k</sub> = λ<sub>k</sub> f<sub>k</sub>.', t => {
      t.to(L, { f: 1 }, { dur: 1.2 });
      F.say(t, n, 'Since λ_{1}, …, λ_{n} are distinct, Theorem 5.11 proves f_{1}, …, f_{n} is linearly independent.');
    });
    s.step("5A.36 Why first derivative f′ doesn't preserve span(cos(λ<sub>k</sub> x)): (cos(λ<sub>k</sub> x))′ = −λ<sub>k</sub> sin(λ<sub>k</sub> x) is odd, so it lies outside the span of the even cosines.", t => {
      t.to(L, { cs: 1, odd: 1 }, { dur: 1.3 });
      F.say(t, n, "On V = span(cos(λ_{1} x), …, cos(λ_{n} x)), (cos(λ_{k} x))″ = −λ_{k}^{2} cos(λ_{k} x).");
    });
    s.step('5A.36 Check distinctness: each cos(λ<sub>k</sub> x) ≠ 0 (at x = 0 it equals 1), and distinct positive λ<sub>k</sub> give distinct eigenvalues −λ<sub>k</sub><sup>2</sup>.', t => {
      t.to(L, { dist: 1 }, { dur: 1.1 });
      F.say(t, n, 'Theorem 5.11 applied to T ∈ L(V) proves cos(λ_{1} x), …, cos(λ_{n} x) is linearly independent.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 5A.37-5A.39
  (function () {
    if (!document.getElementById('s-5a37-5a39-left-mult-quotient-hyperplane')) return;
    const s = new Scene('#s-5a37-5a39-left-mult-quotient-hyperplane');
    F.title(s, 'Exercises 5A.37-5A.39 with T(x, y) = (2x + y, 3y): left multiplication, T/U, and invariant hyperplanes');
    const P = plane({ x: 40, y: 84, w: 444, h: 356, xr: [-2.4, 4.6], yr: [-1.2, 3.6] });
    const L = F.layer(s, (ctx, p) => {
      const lab = (str, x, y, color, o = {}) => tx(ctx, str, x, y, Object.assign({ size: 14.5, color }, o));
      const X = P.X, Y = P.Y, o = [X(0), Y(0)];
      panel(ctx, 24, 50, 476, 422, { color: C.GREY_D });
      P.draw(ctx);
      // ---- 5A.37: S(u) = phi(u)v with phi = x + y, v = e_1
      fade(ctx, 1 - p.b, () => {
        for (let c = -3; c <= 8; c++) line(ctx, P, c, 0, -1, 1, K.phi, { width: c === 2 ? 2 : 1.1, dash: [5, 5] });
        lab('φ = 2', X(-1.3) + 6, Y(3.3), K.phi, { align: 'left' });
        lab('φ = x + y', X(3.4), Y(3.3), K.phi, { size: 14 });
        line(ctx, P, 0, 0, 1, 0, K.U, { width: 5 });
        lab('range S = span(v)', X(-2.3), Y(0) + 20, K.U, { align: 'left', size: 14 });
        vec(ctx, ...o, X(4), Y(0), K.hi, { width: 3.4 });
        vec(ctx, ...o, X(2), Y(0), K.w, { width: 3.2 });
        vec(ctx, ...o, X(1), Y(0), K.v, { width: 3.2 });
        vec(ctx, ...o, X(1), Y(1), K.v, { width: 3 });
        lab('v', X(0.55), Y(0) - 13, K.v);
        lab('u = (1, 1),  φ(u) = 2', X(1) - 8, Y(1) - 14, K.v, { align: 'right' });
        bow(ctx, X(1) + 4, Y(1) + 4, X(2), Y(0) - 6, K.T, { bend: -16, head: 8 });
        lab('S', X(1.75), Y(0.75), K.T, { align: 'left' });
        lab('Su = 2v', X(2), Y(0) + 20, K.w);
        bow(ctx, X(2) + 4, Y(0) - 6, X(4) - 4, Y(0) - 6, K.T, { bend: -30, head: 8 });
        lab('T', X(3), Y(0) - 44, K.T);
        lab('TSu = 2Su', X(3.85), Y(0) + 20, K.hi);
      });
      // ---- 5A.38: cosets of U = span(e_1)
      fade(ctx, p.b * (1 - p.e), () => {
        for (let c = -1; c <= 3.6; c += 0.6) if (Math.abs(c) > 0.01) line(ctx, P, 0, c, 1, 0, C.GREY_D, { width: 1.2, dash: [4, 4] });
        line(ctx, P, 0, 0, 1, 0, K.U, { width: 5 });
        lab('U = span(e_{1})', X(-2.3), Y(0) + 18, K.U, { align: 'left', size: 14 });
        fade(ctx, 1 - p.d, () => {
          line(ctx, P, 0, 0.6, 1, 0, K.v, { width: 1.8 });
          line(ctx, P, 0, 1.8, 1, 0, K.w, { width: 1.8 });
          lab('v_{1} + U = v_{2} + U', X(4.5), Y(0.6) - 13, K.v, { align: 'right', size: 14 });
          lab('Tv_{1} + U = Tv_{2} + U', X(4.5), Y(1.8) - 13, K.w, { align: 'right', size: 14 });
          seg(ctx, X(-1), Y(0.6), X(0.8), Y(0.6), K.U, { width: 4 });
          seg(ctx, X(-1.4), Y(1.8), X(2.2), Y(1.8), K.U, { width: 4 });
          bow(ctx, X(-1), Y(0.6) - 6, X(-1.4) + 2, Y(1.8) + 8, K.T, { bend: -18, width: 1.8, head: 8 });
          bow(ctx, X(0.8) + 4, Y(0.6) - 4, X(2.2) - 4, Y(1.8) + 8, K.T, { bend: 22, width: 1.8, head: 8 });
          vec(ctx, ...o, X(-1), Y(0.6), K.v, { width: 2.8 });
          vec(ctx, ...o, X(0.8), Y(0.6), K.v, { width: 2.8 });
          vec(ctx, ...o, X(-1.4), Y(1.8), K.w, { width: 2.8 });
          vec(ctx, ...o, X(2.2), Y(1.8), K.w, { width: 2.8 });
          lab('v_{1}', X(-1) - 8, Y(0.6) + 12, K.v, { align: 'right' });
          lab('v_{2}', X(0.8) + 8, Y(0.6) + 14, K.v, { align: 'left' });
          lab('Tv_{1}', X(-1.4) - 8, Y(1.8) + 12, K.w, { align: 'right' });
          lab('Tv_{2}', X(2.2) + 8, Y(1.8) + 14, K.w, { align: 'left' });
        });
        // T/U sends the line y = c to the line y = 3c
        fade(ctx, Math.max(p.c, p.d), () => {
          line(ctx, P, 0, 1, 1, 1, K.e, { width: 1.4, dash: [2, 5] });
          vec(ctx, ...o, X(3), Y(3), K.e, { width: 2.2, dash: [6, 4] });
          vec(ctx, ...o, X(1), Y(1), K.v, { width: 3 });
          lab('w = (1, 1)', X(1) + 8, Y(1) + 10, K.v, { align: 'left', size: 14 });
          lab('Tw = 3w', X(3) - 10, Y(3) + 2, K.e, { align: 'right' });
          vec(ctx, X(4.25), Y(0.6), X(4.25), Y(1.8), K.T, { width: 2.4, head: 9 });
          vec(ctx, X(3.95), Y(1.2), X(3.95), Y(3.6) + 4, K.T, { width: 2.4, head: 9 });
          lab('×3', X(4.25) + 4, Y(1.15), K.T, { align: 'left', size: 14 });
        });
      });
      // ---- 5A.39 (=>): U = null phi with phi = x - y, T'phi = 2phi
      fade(ctx, p.e, () => {
        for (let c = -3; c <= 5; c++) line(ctx, P, c, 0, 1, 1, K.phi, { width: c === 0 ? 0 : 1.1, dash: [5, 5] });
        line(ctx, P, 0, 0, 1, 1, K.U, { width: 5 });
        lab('U = null φ', X(1.6) - 10, Y(2.1), K.U, { align: 'right' });
        lab('φ = 1', X(0.05) + 6, Y(-0.95), K.phi, { align: 'left', size: 14 });
        lab('φ = 2', X(1.05) + 6, Y(-0.95), K.phi, { align: 'left', size: 14 });
        vec(ctx, ...o, X(3), Y(3), K.w, { width: 3 });
        vec(ctx, ...o, X(1), Y(1), K.v, { width: 3.2 });
        lab('u', X(0.85) - 10, Y(1), K.v, { align: 'right' });
        lab('Tu = 3u ∈ U', X(3) + 10, Y(3) + 26, K.w, { align: 'left' });
        vec(ctx, ...o, X(2), Y(0), K.w, { width: 2.6 });
        vec(ctx, ...o, X(1), Y(0), K.v, { width: 3 });
        lab('e_{1}', X(0.5), Y(0) + 16, K.v);
        lab('Te_{1} = 2e_{1}', X(2.3), Y(0) + 18, K.w, { align: 'left', size: 14 });
      });
      // ---- right panel text
      const cx = 725;
      fade(ctx, 1 - p.b, () => {
        panel(ctx, 514, 50, 422, 422, { title: '5A.37: A(S) = TS on L(V)', color: K.T });
        tx(ctx, 'M(T) =', 600, 114, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 608, 88, [['2', '1'], ['0', '3']], { cw: 34, ch: 26, size: 15 });
        tx(ctx, 'Tv = 2v for v = (1, 0)', 800, 114, { size: 15, color: K.v });
        tx(ctx, 'φ(x, y) = x + y,   S(u) = φ(u)v', cx, 160, { size: 15, color: K.phi });
        tx(ctx, 'M(S) =', 600, 210, { size: 15, color: K.w, align: 'right' });
        matrix(ctx, 608, 184, [['1', '1'], ['0', '0']], { cw: 34, ch: 26, size: 15 });
        tx(ctx, 'M(TS) =', 800, 210, { size: 15, color: K.hi, align: 'right' });
        matrix(ctx, 808, 184, [['2', '2'], ['0', '0']], { cw: 34, ch: 26, size: 15, bg: () => K.hi });
        tx(ctx, 'A(S) = TS = 2S with S ≠ 0', cx, 266, { size: 15.5, color: K.hi });
        tx(ctx, 'so λ = 2 is an eigenvalue of A', cx, 292, { size: 15, color: K.e });
        tx(ctx, 'conversely, if TS = λS with S ≠ 0,', cx, 340, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'pick u with Su ≠ 0:  T(Su) = λ(Su)', cx, 366, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'so eig(A) = eig(T)', cx, 404, { size: 16, color: K.e, bold: true });
        tx(ctx, 'dim V = 0: both lists of eigenvalues are empty', cx, 440, { size: 13, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, p.b * (1 - p.d), () => {
        panel(ctx, 514, 50, 422, 422, { title: '5A.38: the quotient operator T/U', color: K.w });
        tx(ctx, 'U = span(e_{1}) is T-invariant: Te_{1} = 2e_{1}', cx, 96, { size: 14.5, color: K.U });
        fade(ctx, 1 - 0.6 * p.c, () => {
          tx(ctx, 'v_{1} = (-1, 0.6),   v_{2} = (0.8, 0.6)', cx, 130, { size: 14.5, color: K.v });
          tx(ctx, 'v_{1} - v_{2} = (-1.8, 0) ∈ U', cx, 154, { size: 14.5, color: K.U });
          tx(ctx, 'Tv_{1} = (-1.4, 1.8),   Tv_{2} = (2.2, 1.8)', cx, 182, { size: 14.5, color: K.w });
          tx(ctx, 'T(v_{1} - v_{2}) = (-3.6, 0) ∈ U', cx, 206, { size: 14.5, color: K.U });
          tx(ctx, 'same coset in, same coset out: T/U is well defined', cx, 234, { size: 13.5, font: 'sans', color: C.GREY_A });
        });
        fade(ctx, p.c, () => {
          tx(ctx, '(T/U)(v + U) = Tv + U sends y = c to y = 3c', cx, 270, { size: 14.5, color: K.T });
          const N = v => 560 + (v + 0.3) / 4.1 * 330;
          seg(ctx, N(-0.3), 314, N(3.8), 314, C.GREY_C, { width: 1.4 });
          tx(ctx, 'V/U', N(-0.3) - 6, 314, { size: 14, color: K.w, align: 'right' });
          [0, 1, 2, 3].forEach(v => tx(ctx, String(v), N(v), 330, { size: 13, font: 'sans', color: C.GREY_C }));
          dot(ctx, N(0.6), 314, K.v, 5); dot(ctx, N(1.8), 314, K.w, 5);
          bow(ctx, N(0.6), 308, N(1.8), 308, K.T, { bend: -14, head: 8 });
          tx(ctx, '×3', N(1.2), 286, { size: 14, color: K.T });
          tx(ctx, '((T/U) - λI)(v + U) = (T - λI)v + U', cx, 360, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'T - λI onto V  ⇒  (T/U) - λI onto V/U', cx, 386, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'eig(T/U) = {3} ⊆ eig(T) = {2, 3}', cx, 418, { size: 15.5, color: K.e, bold: true });
          tx(ctx, 'here T(1, 1) = (3, 3)', cx, 446, { size: 14, color: K.e });
        });
      });
      fade(ctx, p.d * (1 - p.e), () => {
        panel(ctx, 514, 50, 422, 422, { title: '5A.39 (⇐): an invariant hyperplane', color: K.U });
        tx(ctx, 'U T-invariant with dim U = dim V - 1', cx, 100, { size: 15, color: K.U });
        const rows = [['dim V', 2, K.v], ['dim U', 1, K.U], ['dim V/U', 1, K.w]];
        rows.forEach((r, i) => {
          tx(ctx, r[0], 640, 140 + i * 34, { size: 14.5, color: r[2], align: 'right' });
          for (let j = 0; j < r[1]; j++) box(ctx, 652 + j * 44, 128 + i * 34, 40, 24, K.s, 0.35);
          tx(ctx, '= ' + r[1], 752, 140 + i * 34, { size: 14.5, color: K.s, align: 'left' });
        });
        tx(ctx, 'dim V/U = dim V - dim U = 1 (3.105)', cx, 254, { size: 14.5, color: K.s });
        tx(ctx, 'an operator on a 1-dimensional space', cx, 292, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'is a scalar: here T/U = 3I', cx, 316, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'so T/U has an eigenvalue, λ = 3', cx, 350, { size: 15, color: K.e });
        tx(ctx, 'by 5A.38(b), 3 is an eigenvalue of T', cx, 384, { size: 15, color: K.e, bold: true });
        tx(ctx, 'T(1, 1) = 3(1, 1)', cx, 414, { size: 14.5, color: K.v });
      });
      fade(ctx, p.e, () => {
        panel(ctx, 514, 50, 422, 422, { title: '5A.39 (⇒): U = null φ for an eigenvector φ of T′', color: K.phi });
        tx(ctx, 'T has the eigenvalue λ = 2', cx, 100, { size: 15, color: K.e });
        tx(ctx, '5A.15: T′φ = 2φ for φ(x, y) = x - y', cx, 132, { size: 15, color: K.phi });
        tx(ctx, 'φ(T(x, y)) = (2x + y) - 3y = 2(x - y)', cx, 160, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'U = null φ = span((1, 1))', cx, 204, { size: 15, color: K.U });
        tx(ctx, 'dim U = dim V - 1 = 1  (3.21)', cx, 230, { size: 14.5, color: K.s });
        tx(ctx, 'u ∈ U  ⇒  φ(Tu) = (T′φ)(u) = 2φ(u) = 0', cx, 274, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'so Tu ∈ U: U is T-invariant', cx, 300, { size: 15, color: K.U, bold: true });
        tx(ctx, 'off U, T scales φ by 2:', cx, 344, { size: 14, font: 'sans', color: C.GREY_B });
        tx(ctx, 'φ(e_{1}) = 1 and φ(Te_{1}) = φ(2, 0) = 2', cx, 370, { size: 14.5, color: K.phi });
        tx(ctx, 'eigenvalue of T  ⇔  T-invariant U with', cx, 414, { size: 14.5, color: K.hi });
        tx(ctx, 'dim U = dim V - 1', cx, 438, { size: 14.5, color: K.hi });
      });
    }, { b: 0, c: 0, d: 0, e: 0 });
    const n = F.note(s, 'Then A(S)(u) = T(φ(u)v) = φ(u)(λ v) = (λ S)(u); conversely if TS = λ S, Su ≠ 0 is an eigenvector.');
    s.step("5A.37 (dim V = 0: both empty); if Tv = λ v (v ≠ 0), pick nonzero φ ∈ V′ and define S ∈ L(V) by S(u) = φ(u)v, so S ≠ 0.", t => {
      F.say(t, n, 'Then A(S)(u) = T(φ(u)v) = φ(u)(λ v) = (λ S)(u); conversely if TS = λ S, Su ≠ 0 is an eigenvector.');
    });
    s.step('5A.38(a) Well-definedness of (T/U)(v + U) = Tv + U: v<sub>1</sub> + U = v<sub>2</sub> + U ⇔ v<sub>1</sub> − v<sub>2</sub> ∈ U.', t => {
      t.to(L, { b: 1 }, { dur: 1.2 });
      F.say(t, n, 'Since U is T-invariant, T(v_{1} − v_{2}) = Tv_{1} − Tv_{2} in U ⇒ Tv_{1} + U = Tv_{2} + U.');
    });
    s.step('5A.38(b) Notice ((T/U) − λ I<sub>V/U</sub>)(v + U) = (T − λ I)v + U: suppose T − λ I were surjective on V.', t => {
      t.to(L, { c: 1 }, { dur: 1.2 });
      F.say(t, n, 'Then (T/U) − λ I_{V/U} would be surjective on V/U; by 5.7, λ in eig(T/U) forces λ in eig(T).');
    });
    s.step('5A.39 (⇐) Suppose U ≤ V is T-invariant with dim U = dim V − 1: then dim(V/U) = 1 (3.105)', t => {
      t.to(L, { d: 1 }, { dur: 1.2 });
      F.say(t, n, 'Every operator on a 1D space V/U has an eigenvalue λ → by Ex 5A.38(b), λ is an eigenvalue of T.');
    });
    s.step("5A.39 (⇒) If T has an eigenvalue λ, Ex 5A.15 gives φ ∈ V′ ∖ {0} with T′ φ = λ φ.", t => {
      t.to(L, { e: 1 }, { dur: 1.2 });
      F.say(t, n, "Set U = null φ: dim U = dim V − 1 (3.21), and u ∈ U ⇒ φ(Tu) = (T′ φ)(u) = λ φ(u) = 0.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 5A.40, 5A.41, 5A.43
  (function () {
    if (!document.getElementById('s-5a40-5a41-5a43-conjugation-commuting')) return;
    const s = new Scene('#s-5a40-5a41-5a43-conjugation-commuting');
    F.title(s, 'Exercises 5A.40, 5A.41 and 5A.43: conjugating p(T), p(T)-invariance, and why {p(T)} ≠ L(V)');
    const P4 = plane({ x: 44, y: 86, w: 380, h: 214, xr: [-1.9, 2.3], yr: [-1.0, 1.3] });
    const PQ = plane({ x: 472, y: 262, w: 170, h: 196, xr: [-0.35, 1.45], yr: [-0.35, 1.45] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left, 5A.40
      fade(ctx, 1 - p.b, () => {
        panel(ctx, 24, 50, 420, 422, { title: '5A.40: S invertible, (STS^{-1})^{k} = ST^{k}S^{-1}', color: K.T });
        const q = { TL: [110, 118], TR: [358, 118], BL: [110, 232], BR: [358, 232] };
        Object.values(q).forEach(([x, y]) => { blob(ctx, x, y, 30, 24, K.v); tx(ctx, 'V', x, y, { size: 16, color: K.v }); });
        vec(ctx, 144, 118, 322, 118, K.T, { width: 2.6 }); tx(ctx, 'T^{k}', 234, 102, { size: 16, color: K.T });
        vec(ctx, 144, 232, 322, 232, K.T, { width: 2.6 }); tx(ctx, '(STS^{-1})^{k}', 234, 252, { size: 16, color: K.T });
        vec(ctx, 110, 206, 110, 144, K.w, { width: 2.4 }); tx(ctx, 'S^{-1}', 98, 175, { size: 15, color: K.w, align: 'right' });
        vec(ctx, 358, 144, 358, 206, K.w, { width: 2.4 }); tx(ctx, 'S', 370, 175, { size: 15, color: K.w, align: 'left' });
        // the path S^{-1}, then T^k, then S, traced in yellow
        const g = p.go;
        ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 3; ctx.globalAlpha *= 0.85; ctx.beginPath();
        const pts = [[72, 232], [72, 86], [396, 86], [396, 232]], segs = [146, 324, 146];
        let left = g * 616; ctx.moveTo(...pts[0]);
        for (let i = 0; i < 3 && left > 0; i++) {
          const u = Math.min(1, left / segs[i]); left -= segs[i];
          ctx.lineTo(pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u);
        }
        if (g > 0.01) ctx.stroke(); ctx.restore();
        tx(ctx, '(STS^{-1})^{3} =', 234, 284, { size: 15, color: C.GREY_A });
        const toks = ['S', 'T', 'S^{-1}', 'S', 'T', 'S^{-1}', 'S', 'T', 'S^{-1}'], x0 = 82, cw = 34;
        [[2, 3], [5, 6]].forEach(([a]) => {
          box(ctx, x0 + a * cw - 2, 298, 2 * cw + 4, 30, K.bad, 0.12 + 0.2 * g);
          fade(ctx, g, () => tx(ctx, '= I', x0 + (a + 1) * cw, 340, { size: 13.5, color: K.bad }));
        });
        toks.forEach((tk, i) => {
          const canc = i === 2 || i === 3 || i === 5 || i === 6;
          fade(ctx, canc ? 1 - 0.6 * g : 1, () => tx(ctx, tk, x0 + i * cw + cw / 2, 313, { size: 17, color: tk === 'T' ? K.T : K.w }));
        });
        fade(ctx, 0.3 + 0.7 * g, () => {
          tx(ctx, '= STTTS^{-1} = ST^{3}S^{-1}', 234, 368, { size: 16, color: K.hi });
          tx(ctx, '(STS^{-1})^{k+1} = ST^{k}(S^{-1}S)TS^{-1} = ST^{k+1}S^{-1}', 234, 400, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'p(STS^{-1}) = Σ a_{k}ST^{k}S^{-1} = S p(T) S^{-1}', 234, 436, { size: 15.5, color: K.p, bold: true });
        });
      });
      // ---- left, 5A.41
      fade(ctx, p.b, () => {
        panel(ctx, 24, 50, 420, 422, { title: '5A.41: a T-invariant U is p(T)-invariant', color: K.U });
        P4.draw(ctx);
        const X = P4.X, Y = P4.Y, o = [X(0), Y(0)];
        line(ctx, P4, 0, 0, 2, 1, K.U, { width: 5 });
        tx(ctx, 'U', X(2.1), Y(1.05) - 18, { size: 17, color: K.U, bold: true });
        const pts = [[0.8, 0.4, 'u'], [1.2, 0.6, 'Tu'], [1.8, 0.9, 'T^{2}u']];
        pts.forEach(([a, b, nm], i) => {
          dot(ctx, X(a), Y(b), i ? K.w : K.v, 5.5);
          tx(ctx, nm, X(a) - 6, Y(b) - 16, { size: 15, color: i ? K.w : K.v, align: 'right' });
        });
        bow(ctx, X(0.8) + 4, Y(0.4) - 6, X(1.2) - 2, Y(0.6) - 7, K.T, { bend: -22, head: 7, width: 1.8 });
        bow(ctx, X(1.2) + 4, Y(0.6) - 6, X(1.8) - 2, Y(0.9) - 7, K.T, { bend: -26, head: 7, width: 1.8 });
        // p(T)u = 2u - 2Tu + T^2 u, head to tail on tracks just below U
        const nx = 0.447, ny = 0.894, tr = d => [d * nx, d * ny];
        const legs = [[[0, 0], [0.8, 0.4], 'u', 16], [[0.8, 0.4], [-1.6, -0.8], '-2Tu', 30], [[-1.6, -0.8], [0.2, 0.1], '+T^{2}u', 44]];
        legs.forEach(([a, b, nm, d], i) => {
          const [ox, oy] = tr(d);
          vec(ctx, X(a[0]) + ox, Y(a[1]) + oy, X(b[0]) + ox, Y(b[1]) + oy, K.p, { width: 2.2, head: 8 });
          const mx = (X(a[0]) + X(b[0])) / 2 + ox + 10, my = (Y(a[1]) + Y(b[1])) / 2 + oy + 12;
          tx(ctx, nm, mx + (i === 1 ? -60 : 0), my + (i === 1 ? 8 : 0), { size: 14, color: K.p, align: 'left' });
        });
        dot(ctx, X(0.2), Y(0.1), K.hi, 6);
        tx(ctx, 'p(T)u = 0.25u', X(0.2) - 8, Y(0.1) - 16, { size: 15, color: K.hi, align: 'right' });
        vec(ctx, ...o, X(0.8), Y(0.4), K.v, { width: 2.6 });
        tx(ctx, 'here Tu = 1.5u, so T^{k}u = 1.5^{k}u', 234, 320, { size: 14.5, color: K.w });
        tx(ctx, 'T^{0}u = u ∈ U;  T^{k}u ∈ U ⇒ T^{k+1}u = T(T^{k}u) ∈ U', 234, 350, { size: 14, color: C.GREY_A });
        tx(ctx, 'p(z) = 1 - 2z + z^{2} = (z - 1)^{2}:', 234, 384, { size: 15, color: K.p });
        tx(ctx, 'p(T)u = u - 2Tu + T^{2}u = (1 - 3 + 2.25)u = 0.25u', 234, 410, { size: 14, color: K.p });
        tx(ctx, 'a linear combination of vectors in U stays in U', 234, 442, { size: 13.5, font: 'sans', color: K.U });
      });
      // ---- right, 5A.43
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 456, 50, 480, 422, { title: '5A.43: {p(T) : p ∈ P(F)} ≠ L(V) when dim V ≥ 2', color: K.bad });
        blob(ctx, 696, 158, 216, 68, K.T);
        tx(ctx, 'L(V)', 520, 132, { size: 17, color: K.T, bold: true });
        blob(ctx, 622, 166, 102, 44, K.p, { fillAlpha: 0.16 });
        tx(ctx, '{p(T)}', 622, 146, { size: 15, color: K.p });
        dot(ctx, 594, 176, K.p, 5); tx(ctx, 'p(T)', 588, 188, { size: 13.5, color: K.p, align: 'right' });
        dot(ctx, 652, 176, K.p, 5); tx(ctx, 'q(T)', 658, 188, { size: 13.5, color: K.p, align: 'left' });
        tx(ctx, 'p(T)q(T) = q(T)p(T) for all p, q (5.17b)', 696, 242, { size: 14, color: K.p });
        fade(ctx, p.ab, () => {
          dot(ctx, 790, 140, K.T, 6); tx(ctx, 'A', 800, 140, { size: 16, color: K.T, align: 'left' });
          dot(ctx, 846, 178, K.T, 6); tx(ctx, 'B', 856, 178, { size: 16, color: K.T, align: 'left' });
        });
        fade(ctx, p.fin, () => {
          ctx.save(); ctx.strokeStyle = K.bad; ctx.lineWidth = 2; ctx.setLineDash([4, 4]);
          ctx.beginPath(); ctx.ellipse(818, 160, 46, 36, 0.5, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
          tx(ctx, 'AB ≠ BA', 760, 206, { size: 14, color: K.bad });
        });
        PQ.draw(ctx);
        const X = PQ.X, Y = PQ.Y, o = [X(0), Y(0)];
        vec(ctx, ...o, X(1), Y(0), K.v, { width: 3 }); tx(ctx, 'v_{1}', X(1), Y(0) + 16, { size: 15, color: K.v });
        vec(ctx, ...o, X(0), Y(1), K.v, { width: 3 }); tx(ctx, 'v_{2}', X(0) - 8, Y(1), { size: 15, color: K.v, align: 'right' });
        fade(ctx, p.ab, () => {
          bow(ctx, X(1), Y(0) - 8, X(0) + 8, Y(1), K.T, { bend: 34, width: 2, head: 8 });
          tx(ctx, 'A', X(0.82), Y(0.82), { size: 15, color: K.T });
          bow(ctx, X(0) + 10, Y(1) + 4, X(1) - 4, Y(0) - 10, K.T, { bend: 26, width: 2, head: 8, dash: [5, 4] });
          tx(ctx, 'B', X(0.36), Y(0.36), { size: 15, color: K.T });
        });
        fade(ctx, p.fin, () => {
          dot(ctx, ...o, K.bad, 6);
          tx(ctx, 'Av_{2} = 0', X(0) + 10, Y(0) + 32, { size: 13.5, color: K.bad, align: 'left' });
        });
        fade(ctx, 0.25 + 0.75 * p.ab, () => {
          tx(ctx, 'n = 2 shown; A, B kill v_{3}, ..., v_{n}', 790, 272, { size: 13, font: 'sans', color: C.GREY_B });
          tx(ctx, 'A =', 708, 316, { size: 16, color: K.T, align: 'right' });
          matrix(ctx, 714, 290, [['0', '0'], ['1', '0']], { cw: 32, ch: 26, size: 15 });
          tx(ctx, 'B =', 840, 316, { size: 16, color: K.T, align: 'right' });
          matrix(ctx, 846, 290, [['0', '1'], ['0', '0']], { cw: 32, ch: 26, size: 15 });
        });
        fade(ctx, 0.25 + 0.75 * p.fin, () => {
          tx(ctx, 'AB =', 708, 398, { size: 16, color: K.T, align: 'right' });
          matrix(ctx, 714, 372, [['0', '0'], ['0', '1']], { cw: 32, ch: 26, size: 15, bg: (r, c) => (r === 1 && c === 1 ? K.hi : null) });
          tx(ctx, 'BA =', 840, 398, { size: 16, color: K.T, align: 'right' });
          matrix(ctx, 846, 372, [['1', '0'], ['0', '0']], { cw: 32, ch: 26, size: 15, bg: (r, c) => (r === 1 && c === 1 ? K.bad : null) });
          tx(ctx, '(AB)v_{2} = v_{2} ≠ 0 = (BA)v_{2}', 790, 448, { size: 14.5, color: K.hi });
        });
      });
    }, { go: 0, b: 0, c: 0, ab: 0, fin: 0 });
    const n = F.note(s, 'Sum over k = 0, …, m: p(STS^{−1}) = sum a_{k} S T^{k} S^{−1} = S (sum a_{k} T^{k}) S^{−1} = S p(T) S^{−1}.');
    s.step('5A.40 Induction on k ≥ 0: k = 0 gives I = S I S<sup>−1</sup>; step (STS<sup>−1</sup>)<sup>k+1</sup> = (S T<sup>k</sup> S<sup>−1</sup>)(S T S<sup>−1</sup>) = S T<sup>k+1</sup> S<sup>−1</sup>.', t => {
      t.to(L, { go: 1 }, { dur: 1.6 });
      F.say(t, n, 'Sum over k = 0, …, m: p(STS^{−1}) = sum a_{k} S T^{k} S^{−1} = S (sum a_{k} T^{k}) S^{−1} = S p(T) S^{−1}.');
    });
    s.step('5A.41 Induction on k ≥ 0 for u ∈ T-invariant U: T<sup>0</sup> u = u in U, and T<sup>k</sup> u in U ⇒ T<sup>k+1</sup> u = T(T<sup>k</sup> u) in U.', t => {
      t.to(L, { b: 1 }, { dur: 1.2 });
      F.say(t, n, 'Since U is a subspace (closed under linear combinations), p(T)u = a_{0} u + a_{1} Tu + ⋯ + a_{m} T^{m} u lies in U.');
    });
    s.step('5A.43 Pure Section 5A proof (no minimal polynomial needed): by Theorem 5.17(b), p(T)q(T) = q(T)p(T) for all p, q ∈ P(F).', t => {
      t.to(L, { c: 1 }, { dur: 1.1 });
      F.say(t, n, 'So if {p(T) : p ∈ P(F)} equaled L(V), every pair of operators in L(V) would commute.');
    });
    s.step('5A.43 Build noncommuting A, B ∈ L(V) using dim V = n ≥ 2: pick a basis v<sub>1</sub>, v<sub>2</sub>, …, v<sub>n</sub> of V.', t => {
      t.to(L, { ab: 1 }, { dur: 1.1 });
      F.say(t, n, 'Define A(v_{1}) = v_{2}, A(v_{k}) = 0 (k ≥ 2) and B(v_{2}) = v_{1}, B(v_{k}) = 0 (k ≠ 2).');
    });
    s.step('5A.43 Evaluate at v<sub>2</sub>: (AB)(v<sub>2</sub>) = A(v<sub>1</sub>) = v<sub>2</sub> ≠ 0, whereas (BA)(v<sub>2</sub>) = B(0) = 0 → AB ≠ BA.', t => {
      t.to(L, { fin: 1 }, { dur: 1.1 });
      F.say(t, n, 'Hence at least one of A, B lies outside {p(T) : p ∈ P(F)}, proving {p(T) : p ∈ P(F)} ≠ L(V).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 5A.42
  (function () {
    if (!document.getElementById('s-5a42-diagonal-2n-invariant-lattice')) return;
    const s = new Scene('#s-5a42-diagonal-2n-invariant-lattice');
    F.title(s, 'Exercise 5A.42 with n = 3: T(x_{1}, x_{2}, x_{3}) = (x_{1}, 2x_{2}, 3x_{3}) has exactly 2^{3} = 8 invariant subspaces');
    const O = [168, 300], sc = 54, A1 = [-0.6, 0.45];
    const Pt = (a, b, c) => [O[0] + sc * (a * A1[0] + b), O[1] + sc * (a * A1[1] - c)];
    const p1 = z => (z - 2) * (z - 3) / 2, p2 = z => -(z - 1) * (z - 3), p3 = z => (z - 1) * (z - 2) / 2;
    const PL = plane({ x: 644, y: 86, w: 276, h: 176, xr: [0.6, 3.4], yr: [-0.7, 1.6], equal: false, xlab: 'z', ticks: { x: [1, 2, 3], y: [1] } });
    const lv = [392, 304, 216, 128], xs3 = [396, 482, 568];
    const nodes = [
      { J: '∅', x: 482, y: lv[0], s: [] },
      { J: '{1}', x: xs3[0], y: lv[1], s: [1] }, { J: '{2}', x: xs3[1], y: lv[1], s: [2] }, { J: '{3}', x: xs3[2], y: lv[1], s: [3] },
      { J: '{1,2}', x: xs3[0], y: lv[2], s: [1, 2] }, { J: '{1,3}', x: xs3[1], y: lv[2], s: [1, 3] }, { J: '{2,3}', x: xs3[2], y: lv[2], s: [2, 3] },
      { J: '{1,2,3}', x: 482, y: lv[3], s: [1, 2, 3] }
    ];
    const L = F.layer(s, (ctx, p) => {
      // ---- panel A: eigenvectors in F^3
      fade(ctx, 0.55 + 0.45 * Math.max(p.eA, p.supp, p.fin), () => {
        panel(ctx, 24, 50, 316, 422, { title: 'eigenvectors: Te_{k} = ke_{k}', color: K.e });
        seg(ctx, ...Pt(-0.4, 0, 0), ...Pt(1.6, 0, 0), C.GREY_C, { width: 1.3 });
        seg(ctx, ...Pt(0, -0.5, 0), ...Pt(0, 2.55, 0), C.GREY_C, { width: 1.3 });
        seg(ctx, ...Pt(0, 0, -0.5), ...Pt(0, 0, 3.4), C.GREY_C, { width: 1.3 });
        tx(ctx, 'x_{1}', Pt(1.6, 0, 0)[0] - 10, Pt(1.6, 0, 0)[1] + 2, { size: 14, color: C.GREY_B, align: 'right' });
        tx(ctx, 'x_{2}', Pt(0, 2.55, 0)[0] + 2, Pt(0, 2.55, 0)[1] - 14, { size: 14, color: C.GREY_B });
        tx(ctx, 'x_{3}', Pt(0, 0, 3.4)[0], Pt(0, 0, 3.4)[1] - 10, { size: 14, color: C.GREY_B });
        // U_{1,3}: the x_1 x_3 plane
        fade(ctx, Math.max(p.supp, p.fin), () => {
          const q = [Pt(-0.4, 0, -0.4), Pt(1.5, 0, -0.4), Pt(1.5, 0, 2.6), Pt(-0.4, 0, 2.6)];
          ctx.save(); ctx.beginPath(); ctx.moveTo(...q[0]); q.slice(1).forEach(r => ctx.lineTo(...r)); ctx.closePath();
          ctx.globalAlpha *= 0.16; ctx.fillStyle = K.U; ctx.fill(); ctx.globalAlpha /= 0.16;
          ctx.strokeStyle = K.U; ctx.lineWidth = 1.4; ctx.setLineDash([5, 4]); ctx.stroke(); ctx.restore();
          tx(ctx, 'U_{1,3}: x_{2} = 0', Pt(-0.4, 0, 2.6)[0] + 8, Pt(-0.4, 0, 2.6)[1] - 6, { size: 14, color: K.U, align: 'left' });
          seg(ctx, ...Pt(1, 0, 2), ...Pt(1, 0, 0), K.v, { width: 1.3, dash: [3, 4] });
          seg(ctx, ...Pt(1, 0, 2), ...Pt(0, 0, 2), K.v, { width: 1.3, dash: [3, 4] });
          vec(ctx, ...O, ...Pt(1, 0, 2), K.v, { width: 3 });
          tx(ctx, 'x = (1, 0, 2)', Pt(1, 0, 2)[0] - 8, Pt(1, 0, 2)[1] - 2, { size: 14.5, color: K.v, align: 'right' });
        });
        fade(ctx, 1 - 0.5 * Math.max(p.supp, p.fin), () => {
          vec(ctx, ...O, ...Pt(0, 2, 0), K.T, { width: 2.2, dash: [6, 4] });
          vec(ctx, ...O, ...Pt(0, 0, 3), K.T, { width: 2.2, dash: [6, 4] });
          tx(ctx, 'Te_{2} = 2e_{2}', Pt(0, 2, 0)[0] + 8, Pt(0, 2, 0)[1] + 30, { size: 14, color: K.T });
          tx(ctx, 'Te_{3} = 3e_{3}', Pt(0, 0, 3)[0] - 12, Pt(0, 0, 3)[1] + 2, { size: 14, color: K.T, align: 'right' });
        });
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((e, i) => {
          const hl = p.fin > 0.5 && i !== 1;
          vec(ctx, ...O, ...Pt(...e), hl ? K.hi : K.v, { width: 3.2 });
        });
        tx(ctx, 'e_{1} = Te_{1}', Pt(1, 0, 0)[0] + 10, Pt(1, 0, 0)[1] + 12, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', Pt(0, 1, 0)[0], Pt(0, 1, 0)[1] - 14, { size: 14.5, color: K.v });
        tx(ctx, 'e_{3}', Pt(0, 0, 1)[0] + 8, Pt(0, 0, 1)[1] + 4, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, '(j - λ)x_{j} = 0 for every j', 182, 380, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'eigenvalues 1, 2, 3 (in general 1, ..., n)', 182, 408, { size: 14, color: K.e });
        tx(ctx, 'eigenvectors ce_{k} with c ≠ 0', 182, 434, { size: 14.5, color: K.v });
        fade(ctx, p.fin, () => tx(ctx, 'e_{1}, e_{3} ∈ U, so U = U_{1,3}', 182, 460, { size: 14.5, color: K.hi }));
      });
      // ---- panel B: the lattice of the 8 subspaces U_J
      fade(ctx, 0.55 + 0.45 * Math.max(p.hasse, p.supp, p.fin), () => {
        panel(ctx, 352, 50, 260, 422, { title: 'U_{J} = span(e_{k} : k ∈ J)', color: K.U });
        nodes.forEach(a => nodes.forEach(b => {
          if (b.s.length === a.s.length + 1 && a.s.every(k => b.s.includes(k))) seg(ctx, a.x, a.y - 14, b.x, b.y + 14, C.GREY_D, { width: 1.4 });
        }));
        nodes.forEach(a => {
          const on = a.J === '{1,3}' && Math.max(p.supp, p.fin) > 0.5;
          const col = on ? (p.fin > 0.5 ? K.hi : K.U) : K.U;
          node(ctx, a.x, a.y, a.s.length === 3 ? 76 : 62, 28, a.J, col, { fill: on ? col : null, size: 14.5, width: on ? 2.6 : 1.6 });
        });
        tx(ctx, '2^{3} = 8 invariant subspaces', 482, 432, { size: 15, color: K.s });
        fade(ctx, Math.max(p.hasse, 0.25), () => tx(ctx, 'T(Σ_{k∈J} c_{k}e_{k}) = Σ_{k∈J} kc_{k}e_{k}', 482, 458, { size: 14, color: K.T }));
        fade(ctx, p.supp * (1 - p.fin), () => tx(ctx, 'U ⊆ U_{1,3}', 482 + 52, lv[2] - 32, { size: 14, color: K.U, align: 'left' }));
        fade(ctx, p.fin, () => tx(ctx, 'U = U_{1,3}', 482 + 52, lv[2] - 32, { size: 14, color: K.hi, align: 'left' }));
      });
      // ---- panel C: Lagrange polynomials and p_3(T)x
      fade(ctx, 0.55 + 0.45 * Math.max(p.supp, p.lag, p.fin), () => {
        panel(ctx, 624, 50, 312, 422, { title: 'p_{k}(z) = Π_{j≠k}(z - j)/(k - j)', color: K.p });
        PL.draw(ctx);
        graph(ctx, PL, p1, 0.6, 3.4, K.p, { width: 1.6, dash: [4, 4] });
        graph(ctx, PL, p2, 0.6, 3.4, K.p, { width: 1.6, dash: [4, 4] });
        graph(ctx, PL, p3, 0.6, 3.4, K.p, { width: 3 });
        tx(ctx, 'p_{1}', PL.X(0.62) + 4, PL.Y(0.8), { size: 14, color: K.p, align: 'left' });
        tx(ctx, 'p_{2}', PL.X(2), PL.Y(1) - 14, { size: 14, color: K.p });
        tx(ctx, 'p_{3}', PL.X(3.1) - 8, PL.Y(1.25), { size: 15, color: K.p, align: 'right', bold: true });
        dot(ctx, PL.X(1), PL.Y(0), K.e, 5); dot(ctx, PL.X(2), PL.Y(0), K.e, 5); dot(ctx, PL.X(3), PL.Y(1), K.hi, 6);
        tx(ctx, 'p_{3}(z) = (z - 1)(z - 2)/2', 780, 286, { size: 14.5, color: K.p });
        tx(ctx, 'p_{3}(1) = p_{3}(2) = 0,  p_{3}(3) = 1', 780, 308, { size: 14, color: C.GREY_A });
        const row = (y, name, vals, col, right, a) => fade(ctx, a, () => {
          tx(ctx, name, 694, y + 17, { size: 15, color: col, align: 'right' });
          slots(ctx, 702, y, vals, { cw: 40, ch: 34, gap: 4, size: 15, color: i => (vals[i] === '0' ? C.GREY_D : col), textColor: i => (vals[i] === '0' ? C.GREY_C : C.WHITE) });
          tx(ctx, right, 840, y + 17, { size: 14.5, color: col, align: 'left' });
        });
        row(324, 'x', ['1', '0', '2'], K.v, 'J = {1, 3}', Math.max(p.supp, 0.3));
        row(372, 'p_{3}(T)x', ['0', '0', '2'], K.p, '= 2e_{3}', p.lag);
        row(420, 'e_{3}', ['0', '0', '1'], K.hi, '∈ U', p.fin);
      });
    }, { eA: 1, hasse: 0, supp: 0, lag: 0, fin: 0 });
    const n = F.note(s, 'Nonzero x has some x_{k} ≠ 0 ⇒ λ = k in {1, …, n} and x_{j} = 0 for all j ≠ k: eigenvectors c e_{k} (c ≠ 0).');
    s.step('5A.42(a): T(x<sub>1</sub>, …, x<sub>n</sub>) = λ(x<sub>1</sub>, …, x<sub>n</sub>) ⇔ (j − λ)x<sub>j</sub> = 0 for j = 1, …, n', t => {
      F.say(t, n, 'Nonzero x has some x_{k} ≠ 0 ⇒ λ = k in {1, …, n} and x_{j} = 0 for all j ≠ k: eigenvectors c e_{k} (c ≠ 0).');
    });
    s.step('5A.42(b) Candidate family: for every subset J ⊆ {1, …, n}, let U<sub>J</sub> = span({e<sub>k</sub> : k ∈ J}).', t => {
      t.to(L, { eA: 0, hasse: 1 }, { dur: 1.1 });
      F.say(t, n, 'Clearly each U_{J} is T-invariant since T(Σ_{k in J} c_{k} e_{k}) = Σ_{k in J} k c_{k} e_{k}.');
    });
    s.step('5A.42(b) Converse: let U be any T-invariant subspace of F<sup>n</sup>, and define support set J = {k : x<sub>k</sub> ≠ 0 for some x ∈ U}.', t => {
      t.to(L, { supp: 1 }, { dur: 1.2 });
      F.say(t, n, 'By definition of J, every x ∈ U has x_{j} = 0 for j ∉ J, so U ⊆ U_{J}.');
    });
    s.step('5A.42(b) Now fix k ∈ J, pick x ∈ U with x<sub>k</sub> ≠ 0, and form Lagrange polynomial p<sub>k</sub>(z) = Π<sub>j ≠ k</sub> (z − j)/(k − j).', t => {
      t.to(L, { lag: 1 }, { dur: 1.2 });
      F.say(t, n, 'Notice p_{k}(k) = 1 and p_{k}(j) = 0 for every j ≠ k in {1, …, n}; hence p_{k}(T)x = x_{k} e_{k}.');
    });
    s.step('5A.42(b) By Ex 5A.41, U is p<sub>k</sub>(T)-invariant, so x<sub>k</sub> e<sub>k</sub> = p<sub>k</sub>(T)x lies in U; scaling by 1/x<sub>k</sub> gives e<sub>k</sub> ∈ U.', t => {
      t.to(L, { fin: 1 }, { dur: 1.2 });
      F.say(t, n, 'Since e_{k} ∈ U for all k ∈ J, U_{J} ⊆ U, so U = U_{J}: the 2^{n} sets J give exactly 2^{n} invariant subspaces.');
    });
    s.done();
  })();
})();
