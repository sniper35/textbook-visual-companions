/* Axler, Linear Algebra Done Right 4e, ch08x4 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, slots, matrix, fade, blob } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI;

  // ---------------------------------------------------------------- small helpers
  // A basis vector drawn as a labelled dot.
  function node(ctx, x, y, lab, col, o = {}) {
    dot(ctx, x, y, col, o.r ?? 5.5);
    if (lab) tx(ctx, lab, x + (o.dx ?? 0), y + (o.dy ?? -16), { size: o.size ?? 14.5, color: col });
  }
  // The zero vector at the end of a chain.
  function zero(ctx, x, y, col) { tx(ctx, '0', x, y, { size: 16, color: col || K.bad, bold: true }); }
  // An arrow between two node centres, shortened at both ends, with an optional label above it.
  function link(ctx, x1, y1, x2, y2, col, o = {}) {
    const g1 = o.g1 ?? 9, g2 = o.g2 ?? 9, d = Math.hypot(x2 - x1, y2 - y1) || 1, ux = (x2 - x1) / d, uy = (y2 - y1) / d;
    vec(ctx, x1 + ux * g1, y1 + uy * g1, x2 - ux * g2, y2 - uy * g2, col, { width: o.width ?? 2, head: o.head ?? 8, u: o.u ?? 1, dash: o.dash });
    if (o.label) tx(ctx, o.label, (x1 + x2) / 2 + (o.lx ?? 0), (y1 + y2) / 2 + (o.ly ?? -11), { size: o.ls ?? 13, color: o.lc || col });
  }
  // A plain filled rectangle (alpha a) with an optional outline.
  function box(ctx, x, y, w, h, col, a, o = {}) {
    ctx.save();
    if (a > 0) { ctx.globalAlpha *= a; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.globalAlpha /= a; }
    if (o.stroke) { ctx.strokeStyle = o.stroke; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.strokeRect(x, y, w, h); }
    ctx.restore();
  }
  // Bars of a dimension tower: vals[i] drawn at x0 + i * step, numbers above, index labels below.
  function tower(ctx, x0, yb, vals, unit, col, o = {}) {
    const bw = o.bw ?? 12, step = o.step ?? 18, lab = o.lab || (i => String(i + 1));
    vals.forEach((v, i) => {
      const x = x0 + i * step, hl = o.hl && o.hl(i);
      box(ctx, x, yb - v * unit, bw, v * unit, col, 0.75, hl ? { stroke: K.hi, width: 2 } : {});
      tx(ctx, String(v), x + bw / 2, yb - v * unit - 9, { size: 13, color: hl ? K.hi : col });
      tx(ctx, lab(i), x + bw / 2, yb + 11, { size: 13, color: C.GREY_B });
    });
    seg(ctx, x0 - 4, yb, x0 + (vals.length - 1) * step + bw + 4, yb, C.GREY_C, { width: 1.2 });
  }

  // ---------------------------------------------------------------- Scene 1: 8B.13-8B.17
  (function () {
    if (!document.getElementById('s-8b13-8b17-c4-c6-and-idempotent-charpoly')) return;
    const s = new Scene('#s-8b13-8b17-c4-c6-and-idempotent-charpoly');
    F.title(s, 'Exercises 8B.13-8B.17: prescribed char and min polynomials, nilpotent shifts, idempotents');
    // 8B.17: P = [[1, 1], [0, 0]] on the real slice of C^2; v = (1, 1.5), Pv = (2.5, 0), v - Pv = (-1.5, 1.5).
    const PP = plane({ x: 652, y: 78, w: 272, h: 186, xr: [-2.2, 3.2], yr: [-1, 2.3] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 8B.13 and 8B.14
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 300, 422, { title: '8B.13-8B.14  on C^{4}', color: K.p });
        const d = p.d, mx = 104, my = 84, cw = 40, ch = 28;
        tx(ctx, 'M(T) =', mx - 8, my + 2 * ch, { size: 15, color: K.T, align: 'right' });
        box(ctx, mx + cw, my + ch, 2 * cw, 2 * ch, K.hi, 0.08, { stroke: K.hi, width: 1.4, dash: [5, 4] });
        matrix(ctx, mx, my, [['0', '0', '0', '0'], ['0', '1', '', '0'], ['0', '0', '1', '0'], ['0', '0', '0', '3']],
          { cw, ch, size: 15, color: (r, c) => (r === c ? K.e : C.GREY_C) });
        fade(ctx, 1 - d, () => tx(ctx, '1', mx + 2.5 * cw, my + 1.5 * ch + 1, { size: 16, color: K.hi, bold: true }));
        fade(ctx, d, () => tx(ctx, '0', mx + 2.5 * cw, my + 1.5 * ch + 1, { size: 15, color: C.GREY_C }));
        fade(ctx, 1 - d, () => tx(ctx, '8B.13: one 2 x 2 Jordan block J_{2}(1)', 172, 214, { size: 13.5, color: K.hi }));
        fade(ctx, d, () => tx(ctx, '8B.14: diagonal, diag(0, 1, 1, 3)', 172, 214, { size: 13.5, color: K.hi }));
        // what T - lam I does to the standard basis
        node(ctx, 62, 254, 'e_{1}', K.v); link(ctx, 62, 254, 142, 254, K.T, { label: 'T', g2: 6 }); zero(ctx, 150, 255);
        tx(ctx, 'λ = 0', 292, 255, { size: 13, color: K.e });
        node(ctx, 62, 300, 'e_{3}', K.v);
        fade(ctx, 1 - d, () => {
          link(ctx, 62, 300, 142, 300, K.T, { label: 'T - I' });
          node(ctx, 142, 300, 'e_{2}', K.v);
          link(ctx, 142, 300, 222, 300, K.T, { label: 'T - I', g2: 6 }); zero(ctx, 230, 301);
        });
        fade(ctx, d, () => {
          link(ctx, 62, 300, 122, 300, K.T, { label: 'T - I', g2: 6 }); zero(ctx, 130, 301);
          node(ctx, 172, 300, 'e_{2}', K.v);
          link(ctx, 172, 300, 232, 300, K.T, { label: 'T - I', g2: 6 }); zero(ctx, 240, 301);
        });
        tx(ctx, 'λ = 1', 292, 301, { size: 13, color: K.e });
        node(ctx, 62, 346, 'e_{4}', K.v); link(ctx, 62, 346, 142, 346, K.T, { label: 'T - 3I', g2: 6 }); zero(ctx, 150, 347);
        tx(ctx, 'λ = 3', 292, 347, { size: 13, color: K.e });
        tx(ctx, 'char:  z(z - 1)^{2}(z - 3)', 172, 384, { size: 15, color: K.p });
        fade(ctx, 1 - d, () => {
          tx(ctx, 'min:  z(z - 1)^{2}(z - 3)', 172, 408, { size: 15, color: K.p, bold: true });
          tx(ctx, 'T(T - I)(T - 3I)e_{3} = -2e_{2} ≠ 0', 172, 436, { size: 14, color: K.bad });
          tx(ctx, 'so (z - 1)^{2} must stay', 172, 458, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, d, () => {
          tx(ctx, 'min:  z(z - 1)(z - 3)', 172, 408, { size: 15, color: K.p, bold: true });
          tx(ctx, 'T(T - I)(T - 3I) = 0', 172, 436, { size: 14, color: K.s });
          tx(ctx, 'each factor needed once (5.27)', 172, 458, { size: 13.5, color: C.GREY_A });
        });
      });
      // ---- 8B.15 and 8B.16
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 332, 50, 296, 422, { title: '8B.15-8B.16  nilpotent shifts', color: K.v });
        const X = i => 354 + 42 * i;
        tx(ctx, 'C^{4}:  T(z_{1}, .., z_{4}) = (0, z_{1}, z_{2}, z_{3})', 480, 94, { size: 13.5, color: K.T });
        for (let i = 0; i < 4; i++) node(ctx, X(i), 130, `e_{${i + 1}}`, K.v);
        for (let i = 0; i < 4; i++) link(ctx, X(i), 130, X(i + 1), 130, K.T, { label: 'T', g2: i === 3 ? 6 : 9 });
        zero(ctx, X(4) + 2, 131);
        const r4 = Math.min(1, p.r4 * 1.25);
        if (p.r4 > 0.01 && p.r4 < 0.99) dot(ctx, X(0) + (X(3) - X(0)) * r4, 130, K.hi, 8, { hollow: true });
        tower(ctx, 548, 170, [1, 2, 3, 4], 11, K.bad, { bw: 12, step: 18, hl: i => i === 3 && p.r4 > 0.5 });
        tx(ctx, 'dim null T^{k}', 580, 198, { size: 13, color: K.bad });
        tx(ctx, 'T^{3}e_{1} = e_{4} ≠ 0,   T^{4} = 0', 430, 170, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'char = min = z^{4}', 480, 236, { size: 15, color: K.p, bold: true });
        seg(ctx, 346, 258, 614, 258, C.GREY_D, { width: 1 });
        fade(ctx, 0.6 + 0.4 * p.c6, () => {
          tx(ctx, 'C^{6}:  T(z) = (0, z_{1}, z_{2}, 0, z_{4}, 0)', 480, 282, { size: 13.5, color: K.T });
          const rows = [[1, 2, 3], [4, 5], [6]], ys = [322, 360, 398];
          rows.forEach((r, j) => {
            r.forEach((k, i) => {
              node(ctx, X(i), ys[j], `e_{${k}}`, K.v);
              link(ctx, X(i), ys[j], X(i + 1), ys[j], K.T, { label: 'T', g2: i === r.length - 1 ? 6 : 9 });
            });
            zero(ctx, X(r.length) + 2, ys[j] + 1);
          });
          const r6 = Math.min(1, p.r6 * 1.25);
          if (p.r6 > 0.01 && p.r6 < 0.99) dot(ctx, X(0) + (X(2) - X(0)) * r6, 322, K.hi, 8, { hollow: true });
          tower(ctx, 548, 404, [3, 5, 6], 10, K.bad, { bw: 12, step: 18, hl: i => i === 2 && p.r6 > 0.5 });
          tx(ctx, 'dim null T^{k}', 576, 432, { size: 13, color: K.bad });
          tx(ctx, 'T^{2}e_{1} = e_{3} ≠ 0,  T^{3} = 0', 434, 432, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'char = z^{6},  min = z^{3}', 480, 458, { size: 15, color: K.p, bold: true });
        });
      });
      // ---- 8B.17
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 638, 50, 300, 422, { title: '8B.17  P^{2} = P  (real slice of C^{2})', color: K.s });
        PP.draw(ctx);
        const A = (x, y) => [PP.X(x), PP.Y(y)];
        ctx.save(); ctx.beginPath(); ctx.rect(PP.x, PP.y, PP.w, PP.h); ctx.clip();
        seg(ctx, ...A(-3, 3), ...A(3, -3), K.bad, { width: 2.6 });
        seg(ctx, ...A(-3, 0), ...A(4, 0), K.w, { width: 3 });
        ctx.restore();
        tx(ctx, 'null P', ...A(1.05, -0.62), { size: 14, color: K.bad, align: 'left' });
        tx(ctx, 'range P', A(-2.1, 0)[0], A(-2.1, 0)[1] - 13, { size: 14, color: K.w, align: 'left' });
        const u = p.pv;
        seg(ctx, ...A(1, 1.5), ...A(2.5, 0), C.GREY_B, { width: 1.3, dash: [4, 4] });
        seg(ctx, ...A(1, 1.5), ...A(-1.5, 1.5), C.GREY_B, { width: 1.3, dash: [4, 4] });
        vec(ctx, ...A(0, 0), ...A(1, 1.5), K.v, { width: 3 });
        tx(ctx, 'v', A(1, 1.5)[0] + 8, A(1, 1.5)[1] - 6, { size: 16, color: K.v, align: 'left' });
        vec(ctx, ...A(0, 0), ...A(2.5, 0), K.w, { width: 3.4, u: 0.25 + 0.75 * u });
        vec(ctx, ...A(0, 0), ...A(-1.5, 1.5), K.bad, { width: 3.4, u: 0.25 + 0.75 * u });
        fade(ctx, u, () => {
          tx(ctx, 'Pv', A(2.5, 0)[0] - 2, A(2.5, 0)[1] + 16, { size: 15, color: K.w });
          tx(ctx, 'v - Pv', A(-1.5, 1.5)[0] + 6, A(-1.5, 1.5)[1] - 12, { size: 15, color: K.bad, align: 'left' });
        });
        tx(ctx, 'P = [[1, 1], [0, 0]],  P^{2} = P', 788, 290, { size: 14, color: K.T });
        tx(ctx, 'v = (v - Pv) + Pv,  P(v - Pv) = 0', 788, 314, { size: 14, color: C.GREY_A });
        tx(ctx, 'P(Pu) = Pu:  P = I on range P', 788, 338, { size: 14, color: C.GREY_A });
        fade(ctx, 0.35 + 0.65 * u, () => {
          tx(ctx, 'G(0, P) = null P   (dim m)', 788, 368, { size: 14.5, color: K.bad });
          tx(ctx, 'G(1, P) = range P   (dim n)', 788, 392, { size: 14.5, color: K.w });
          tx(ctx, 'char(P) = z^{m}(z - 1)^{n}', 788, 424, { size: 16, color: K.p, bold: true });
          tx(ctx, 'here m = n = 1:  z(z - 1)', 788, 452, { size: 14, color: K.p });
        });
      });
    }, { a: 1, b: 0, c: 0, d: 0, r4: 0, c6: 0, r6: 0, pv: 0 });
    const n = F.note(s, 'T(z_{1}, z_{2}, z_{3}, z_{4}) = (0, z_{2} + z_{3}, z_{3}, 3z_{4}) → diag(0, 1, 1, 3) plus one superdiagonal 1 in the 1-block.');
    s.step('8B.13 For char = min = z(z − 1)<sup>2</sup> (z − 3) on C<sup>4</sup>, put a 2x2 Jordan block at eigenvalue 1:', t => {
      F.say(t, n, 'T(z_{1}, z_{2}, z_{3}, z_{4}) = (0, z_{2} + z_{3}, z_{3}, 3z_{4}) → diag(0, 1, 1, 3) plus one superdiagonal 1 in the 1-block.');
    });
    s.step('8B.14 For char = z(z − 1)<sup>2</sup> (z − 3) and min = z(z − 1)(z − 3) on C<sup>4</sup>, take diagonal T:', t => {
      t.to(L, { d: 1 }, { dur: 1.2 });
      F.say(t, n, 'T(z_{1}, z_{2}, z_{3}, z_{4}) = (0, z_{2}, z_{3}, 3z_{4}) → mult(0)=1, mult(1)=2, mult(3)=1, and min poly z(z − 1)(z − 3).');
    });
    s.step('8B.15 T(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>, z<sub>4</sub>) = (0, z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>) on C<sup>4</sup>: T<sup>4</sup> = 0 so G(0, T) = C<sup>4</sup> (mult(0) = 4) and the char poly is z<sup>4</sup>.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { r4: 1 }, { dur: 1.8, ease: 'linear' });
      F.say(t, n, 'Since T^{3}(1, 0, 0, 0) = (0, 0, 0, 1) ≠ 0, min poly divides z^{4} and is not z^{3} or lower, so it is z^{4}.');
    });
    s.step('8B.16 T(z<sub>1</sub>, …, z<sub>6</sub>) = (0, z<sub>1</sub>, z<sub>2</sub>, 0, z<sub>4</sub>, 0) on C<sup>6</sup>: T<sup>3</sup> = 0 ⇒ nilpotent on C<sup>6</sup> ⇒ char poly = z<sup>6</sup>.', t => {
      t.to(L, { c6: 1 }, { dur: 0.7 });
      t.then(0.1);
      t.to(L, { r6: 1 }, { dur: 1.6, ease: 'linear' });
      F.say(t, n, 'And T^{2}(1, 0, 0, 0, 0, 0) = (0, 0, 1, 0, 0, 0) ≠ 0 while T^{3} = 0 ⇒ min poly = z^{3}.');
    });
    s.step('8B.17 Over C, P<sup>2</sup> = P ⇒ P(P − I) = 0 ⇒ eigs subset {0, 1}, and V = null P ⊕ range P (P is the identity on range P).', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { pv: 1 }, { dur: 1.2 });
      F.say(t, n, 'P|_{null P} = 0 and P|_{range P} = I ⇒ G(0, P) = null P (dim m), G(1, P) = range P (dim n).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 8B.18-8B.19
  (function () {
    if (!document.getElementById('s-8b18-8b19-four-equal-indices-and-unitary')) return;
    const s = new Scene('#s-8b18-8b19-four-equal-indices-and-unitary');
    F.title(s, 'Exercises 8B.18-8B.19: four equal indices at an eigenvalue, and |q(0)| = 1 for unitary S');
    // 8B.18 example: T = J_3(2) (+) [2] (+) [5] on C^5, S = T - 2I: Se_3 = e_2, Se_2 = e_1, Se_1 = Se_4 = 0, Se_5 = 3e_5.
    // dim null S^m = 0, 2, 3, 4, 4, 4 and dim range S^m = 5, 3, 2, 1, 1, 1 for m = 0, .., 5.
    // 8B.19 example: eigenvalues at angles 30, 135, 240 degrees; q(0) = -lam_1 lam_2 lam_3 at 225 degrees.
    const PU = plane({ x: 590, y: 74, w: 330, h: 226, xr: [-1.6, 1.6], yr: [-1.35, 1.35] });
    const ang = [30, 135, 240], aq = 225;
    const L = F.layer(s, (ctx, p) => {
      // ---- 8B.18
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 538, 422, { title: '8B.18  S = T - 2I,  T = J_{3}(2) ⊕ [2] ⊕ [5] on C^{5}', color: K.T });
        fade(ctx, p.split, () => {
          blob(ctx, 160, 140, 150, 64, K.U, { fillAlpha: 0.1 });
          blob(ctx, 160, 232, 150, 22, K.w, { fillAlpha: 0.1 });
          tx(ctx, 'U = G(2, T) = null S^{5}', 204, 172, { size: 13.5, color: K.U });
          tx(ctx, 'W = range S^{5},  S|_{W}: e_{5} ↦ 3e_{5} injective', 160, 270, { size: 13.5, color: K.w });
        });
        node(ctx, 62, 128, 'e_{3}', K.v); node(ctx, 132, 128, 'e_{2}', K.v); node(ctx, 202, 128, 'e_{1}', K.v);
        link(ctx, 62, 128, 132, 128, K.T, { label: 'S' }); link(ctx, 132, 128, 202, 128, K.T, { label: 'S' });
        link(ctx, 202, 128, 262, 128, K.T, { label: 'S', g2: 6 }); zero(ctx, 270, 129);
        node(ctx, 62, 170, 'e_{4}', K.v); link(ctx, 62, 170, 122, 170, K.T, { label: 'S', g2: 6 }); zero(ctx, 130, 171);
        node(ctx, 62, 232, 'e_{5}', K.v, { dx: -20, dy: 1 }); link(ctx, 62, 232, 152, 232, K.T, { label: 'S', g2: 10, ly: -9 });
        node(ctx, 160, 232, '3e_{5}', K.w, { dx: 24, dy: 1 });
        // the two towers
        const hl = i => i === 3 && p.tw > 0.5;
        tx(ctx, 'dim null S^{m}', 384, 98, { size: 13.5, color: K.bad });
        tower(ctx, 336, 238, [0, 2, 3, 4, 4, 4], 22, K.bad, { bw: 11, step: 17, lab: i => String(i), hl });
        tx(ctx, 'dim range S^{m}', 498, 98, { size: 13.5, color: K.w });
        tower(ctx, 452, 238, [5, 3, 2, 1, 1, 1], 22, K.w, { bw: 11, step: 17, lab: i => String(i), hl });
        fade(ctx, p.tw, () => {
          tx(ctx, 'both freeze from m = 3 on', 444, 268, { size: 13.5, color: K.hi });
        });
        seg(ctx, 36, 282, 546, 282, C.GREY_D, { width: 1 });
        const rows = [
          ['(a)  exponent of z - 2 in min poly (z - 2)^{3}(z - 5)', 'e_{a} = 3', 1],
          ['(b)  least m with S^{m}|_{G(2, T)} = 0   (S^{2}e_{3} = e_{1})', 'e_{b} = 3', 1],
          ['(c)  least m with null S^{m} = null S^{m+1}', 'e_{c} = 3', p.cd],
          ['(d)  least m with range S^{m} = range S^{m+1}', 'e_{d} = 3', p.cd]];
        rows.forEach(([a, b, w], i) => fade(ctx, 0.4 + 0.6 * w, () => {
          tx(ctx, a, 40, 308 + 34 * i, { size: 14, color: C.GREY_A, align: 'left' });
          tx(ctx, b, 542, 308 + 34 * i, { size: 15, color: K.s, align: 'right', bold: true });
        }));
        fade(ctx, 1 - p.cd, () => tx(ctx, 'by 8B.6:  e_{a} = e_{b};   null S^{0} = {0} ≠ null S^{1}, so e_{c}, e_{d} ≥ 1', 290, 446, { size: 14, color: K.hi }));
        fade(ctx, p.cd, () => tx(ctx, 'e_{a} = e_{b} = e_{c} = e_{d} = 3', 290, 446, { size: 16, color: K.hi, bold: true }));
      });
      // ---- 8B.19
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 570, 50, 368, 422, { title: '8B.19  unitary S on C^{3}', color: K.e });
        PU.draw(ctx);
        const A = (x, y) => [PU.X(x), PU.Y(y)], O = A(0, 0), R = PU.k;
        ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.arc(O[0], O[1], R, 0, 2 * PI); ctx.stroke(); ctx.restore();
        tx(ctx, 'Re', PU.x + PU.w - 4, O[1] - 12, { size: 13.5, color: C.GREY_B, align: 'right' });
        tx(ctx, 'Im', O[0] + 8, PU.y + 10, { size: 13.5, color: C.GREY_B, align: 'left' });
        const P = d => A(Math.cos(d * PI / 180), Math.sin(d * PI / 180));
        fade(ctx, p.r, () => {
          ang.concat([aq]).forEach(d => seg(ctx, ...O, ...P(d), K.s, { width: 2.2 }));
          tx(ctx, '1', (O[0] + P(30)[0]) / 2 + 2, (O[1] + P(30)[1]) / 2 - 12, { size: 13.5, color: K.s });
        });
        const labs = [['λ_{1}', 12, -8, 'left'], ['λ_{2}', -10, -8, 'right'], ['λ_{3}', 10, 12, 'left']];
        ang.forEach((d, i) => {
          dot(ctx, ...P(d), K.e, 6);
          tx(ctx, labs[i][0], P(d)[0] + labs[i][1], P(d)[1] + labs[i][2], { size: 15, color: K.e, align: labs[i][3] });
        });
        fade(ctx, p.q, () => {
          dot(ctx, ...P(aq), K.p, 6.5);
          tx(ctx, 'q(0)', P(aq)[0] - 10, P(aq)[1] + 4, { size: 15, color: K.p, align: 'right', bold: true });
        });
        tx(ctx, 'λ_{1} = e^{iπ/6},  λ_{2} = e^{3iπ/4},  λ_{3} = e^{4iπ/3}', 754, 322, { size: 13.5, color: K.e });
        tx(ctx, 'q(z) = (z - λ_{1})(z - λ_{2})(z - λ_{3})', 754, 346, { size: 14, color: K.p });
        fade(ctx, 0.35 + 0.65 * p.q, () => {
          tx(ctx, 'q(0) = (-1)^{3}λ_{1}λ_{2}λ_{3} = -e^{iπ/4} = e^{5iπ/4}', 754, 372, { size: 13.5, color: K.p });
          tx(ctx, 'angles add:  π/6 + 3π/4 + 4π/3 = 9π/4', 754, 396, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, p.r, () => {
          tx(ctx, 'unitary:  |λ_{k}| = 1  (7.54)', 754, 424, { size: 14, color: K.s });
          tx(ctx, '|q(0)| = 1 · 1 · 1 = 1', 754, 452, { size: 16, color: K.s, bold: true });
        });
      });
    }, { a: 1, b: 0, split: 0, tw: 0, cd: 0, q: 0, r: 0 });
    const n = F.note(s, 'Note e_{c} ≥ 1 and e_{d} ≥ 1 because λ is an eigenvalue (so {0} = null S^{0} ≠ null S^{1}).');
    s.step('8B.18 Set S = T − λ I and let e<sub>a</sub>, e<sub>b</sub>, e<sub>c</sub>, e<sub>d</sub> be the 4 positive integers in (a), (b), (c), (d); by 8B.6, e<sub>a</sub> = e<sub>b</sub>.', t => {
      F.say(t, n, 'Note e_{c} ≥ 1 and e_{d} ≥ 1 because λ is an eigenvalue (so {0} = null S^{0} ≠ null S^{1}).');
    });
    s.step('8B.18 Split V = U ⊕ W via Theorem 8.4 on S: U = null S<sup>n</sup> = G(λ, T) and W = range S<sup>n</sup>, both S-invariant, with S|<sub>W</sub> injective.', t => {
      t.to(L, { split: 1 }, { dur: 1.2 });
      F.say(t, n, 'For every m ≥ 1, null(S^{m}) = null((S|_{U})^{m}) ⊕ null((S|_{W})^{m}) = null((S|_{U})^{m}), since S|_{W} is injective.');
    });
    s.step('8B.18 Hence null S<sup>m</sup> = null S<sup>m+1</sup> ⇔ null S<sup>m</sup> = null S<sup>n</sup> (by 8.2) ⇔ null((S|<sub>U</sub>)<sup>m</sup>) = U ⇔ (S|<sub>U</sub>)<sup>m</sup> = 0.', t => {
      t.to(L, { tw: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { cd: 1 }, { dur: 1 });
      F.say(t, n, 'Taking smallest positive integer m gives e_{c} = e_{b}, and Exercise 8A.9 (null vs range chains) gives e_{d} = e_{c}.');
    });
    s.step('8B.19 Let V be a complex IPS (dim V = n ≥ 1) and S ∈ L(V) unitary, with eigenvalues λ<sub>1</sub>, …, λ<sub>n</sub> repeated by multiplicity.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { q: 1 }, { dur: 1 });
      F.say(t, n, 'By Definition 8.26, q(z) = (z − λ_{1})…(z − λ_{n}), so the constant term is q(0) = (−1)^{n} λ_{1} … λ_{n}.');
    });
    s.step('8B.19 By Theorem 7.54, every eigenvalue of unitary S satisfies |λ<sub>k</sub>| = 1:', t => {
      t.to(L, { r: 1 }, { dur: 1.1 });
      F.say(t, n, 'Therefore |q(0)| = |(−1)^{n}| |λ_{1}| … |λ_{n}| = 1 · 1 * … * 1 = 1.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 8B.20-8B.21
  (function () {
    if (!document.getElementById('s-8b20-8b21-direct-sum-charpoly-and-realize')) return;
    const s = new Scene('#s-8b20-8b21-direct-sum-charpoly-and-realize');
    F.title(s, 'Exercises 8B.20-8B.21: char polys multiply across invariant direct sums, and realizing any p | q');
    const V1 = K.U, V2 = C.PURPLE;
    const L = F.layer(s, (ctx, p) => {
      // ---- 8B.20: T = J_2(2) on V_1 = span(e_1, e_2) and diag(2, 5) on V_2 = span(e_3, e_4)
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 446, 422, { title: '8B.20  V = V_{1} ⊕ V_{2},  both T-invariant', color: V1 });
        const mx = 56, my = 84, cw = 34, ch = 26;
        box(ctx, mx + 2, my + 2, 2 * cw - 4, 2 * ch - 4, V1, 0.12, { stroke: V1 });
        box(ctx, mx + 2 * cw + 2, my + 2 * ch + 2, 2 * cw - 4, 2 * ch - 4, V2, 0.16, { stroke: V2 });
        matrix(ctx, mx, my, [['2', '1', '0', '0'], ['0', '2', '0', '0'], ['0', '0', '2', '0'], ['0', '0', '0', '5']],
          { cw, ch, size: 15, color: (r, c) => (r === c ? K.e : (r < 2) === (c < 2) ? K.T : C.GREY_C) });
        tx(ctx, 'M(T)', mx + 2 * cw, my + 4 * ch + 14, { size: 14, color: K.T });
        tx(ctx, 'T on V_{1}:  J_{2}(2)', 214, 104, { size: 14, color: V1, align: 'left' });
        tx(ctx, 'p_{1} = (z - 2)^{2}', 236, 126, { size: 14, color: K.p, align: 'left' });
        tx(ctx, 'T on V_{2}:  diag(2, 5)', 214, 156, { size: 14, color: V2, align: 'left' });
        tx(ctx, 'p_{2} = (z - 2)(z - 5)', 236, 178, { size: 14, color: K.p, align: 'left' });
        // the two summands
        blob(ctx, 132, 268, 100, 46, V1, { fillAlpha: 0.1 });
        blob(ctx, 352, 268, 102, 46, V2, { fillAlpha: 0.12 });
        tx(ctx, 'V_{1}', 38, 232, { size: 15, color: V1, align: 'left' });
        tx(ctx, 'V_{2}', 452, 232, { size: 15, color: V2, align: 'right' });
        fade(ctx, p.g, () => {
          [[72, 268], [144, 268], [300, 248]].forEach(([x, y]) => dot(ctx, x, y, K.hi, 11, { hollow: true }));
          tx(ctx, 'circled: G(2, T on V_{k}) in each V_{k}', 245, 196, { size: 13, color: K.hi });
        });
        node(ctx, 72, 268, 'e_{2}', K.v, { dy: -19 }); node(ctx, 144, 268, 'e_{1}', K.v, { dy: -19 });
        link(ctx, 72, 268, 144, 268, K.T, { label: 'T - 2I', ly: 16 }); link(ctx, 144, 268, 200, 268, K.T, { g2: 6 }); zero(ctx, 208, 269);
        node(ctx, 300, 248, 'e_{3}', K.v, { dx: -22, dy: 1 }); link(ctx, 300, 248, 360, 248, K.T, { label: 'T - 2I', g2: 6 }); zero(ctx, 368, 249);
        node(ctx, 300, 288, 'e_{4}', K.v, { dx: -22, dy: 1 }); link(ctx, 300, 288, 360, 288, K.T, { label: 'T - 5I', ly: 15, g2: 6 }); zero(ctx, 368, 289);
        tx(ctx, 'v = v_{1} + v_{2}:  (T - λI)^{n}v = (T - λI)^{n}v_{1} + (T - λI)^{n}v_{2}', 245, 336, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'with each term inside its own V_{k}', 245, 356, { size: 13.5, color: C.GREY_A });
        fade(ctx, 0.3 + 0.7 * p.g, () => {
          const U = 34, x0 = 196;
          tx(ctx, 'mult(2, T) = 2 + 1 = 3', x0 - 10, 389, { size: 14, color: K.e, align: 'right' });
          box(ctx, x0, 378, 2 * U * p.g, 22, V1, 0.75); box(ctx, x0 + 2 * U, 378, U * p.g, 22, V2, 0.85);
          tx(ctx, 'mult(5, T) = 0 + 1 = 1', x0 - 10, 419, { size: 14, color: K.e, align: 'right' });
          box(ctx, x0, 408, U * p.g, 22, V2, 0.85);
          tx(ctx, 'G(2, T) = span(e_{1}, e_{2}) ⊕ span(e_{3})', 302, 389, { size: 13, color: K.hi, align: 'left' });
          tx(ctx, 'q_{T} = (z - 2)^{3}(z - 5) = p_{1}p_{2}', 245, 452, { size: 16, color: K.p, bold: true });
        });
      });
      // ---- 8B.21: p = (z - 2)^2 (z + 1), q = (z - 2)^3 (z + 1)^2
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 478, 50, 460, 422, { title: '8B.21  p = (z - 2)^{2}(z + 1),  q = (z - 2)^{3}(z + 1)^{2}', color: K.p });
        tx(ctx, 'λ_{1} = 2:', 566, 99, { size: 14.5, color: K.e, align: 'right' });
        slots(ctx, 576, 86, ['z - 2', 'z - 2', 'z - 2'], { cw: 54, ch: 26, gap: 4, size: 13, color: K.p, fill: i => (i < 2 ? K.p : null), textColor: K.p });
        tx(ctx, 'e_{1} = 2 ≤ d_{1} = 3', 750, 99, { size: 14, color: K.s, align: 'left' });
        tx(ctx, 'λ_{2} = -1:', 566, 133, { size: 14.5, color: K.e, align: 'right' });
        slots(ctx, 576, 120, ['z + 1', 'z + 1'], { cw: 54, ch: 26, gap: 4, size: 13, color: K.p, fill: i => (i < 1 ? K.p : null), textColor: K.p });
        tx(ctx, 'e_{2} = 1 ≤ d_{2} = 2', 750, 133, { size: 14, color: K.s, align: 'left' });
        tx(ctx, 'filled: factors of p;  all boxes: factors of q', 708, 164, { size: 13, color: C.GREY_B });
        fade(ctx, 1 - p.blk, () => {
          tx(ctx, 'deg q = d_{1} + d_{2} = 3 + 2 = 5', 708, 200, { size: 14.5, color: K.s });
          tx(ctx, 'so T will act on C^{5} = C^{3} ⊕ C^{2}', 708, 226, { size: 14.5, color: C.GREY_A });
        });
        fade(ctx, p.blk, () => {
          tx(ctx, 'B_{1} = J_{2}(2) ⊕ 2I_{1}', 584, 188, { size: 14, color: K.T });
          box(ctx, 532, 198, 52, 44, K.hi, 0.08, { stroke: K.hi, dash: [4, 3], width: 1.2 });
          matrix(ctx, 530, 198, [['2', '1', '0'], ['0', '2', '0'], ['0', '0', '2']], { cw: 26, ch: 22, size: 14, color: (r, c) => (r === c ? K.e : r === 0 && c === 1 ? K.hi : C.GREY_C) });
          tx(ctx, 'B_{2} = J_{1}(-1) ⊕ (-1)I_{1}', 812, 188, { size: 14, color: K.T });
          matrix(ctx, 778, 198, [['-1', '0'], ['0', '-1']], { cw: 34, ch: 22, size: 14, color: (r, c) => (r === c ? K.e : C.GREY_C) });
          tx(ctx, '(B_{1} - 2I) ≠ 0,  (B_{1} - 2I)^{2} = 0:  index 2', 494, 280, { size: 13, color: K.s, align: 'left' });
          tx(ctx, 'B_{2} + I = 0:  index 1', 774, 280, { size: 13, color: K.s, align: 'left' });
        });
        fade(ctx, p.fin, () => {
          const mx = 500, my = 300, cw = 30, ch = 22;
          box(ctx, mx + 2, my + 2, 3 * cw - 4, 3 * ch - 4, K.p, 0.12, { stroke: K.p });
          box(ctx, mx + 3 * cw + 2, my + 3 * ch + 2, 2 * cw - 4, 2 * ch - 4, K.p, 0.12, { stroke: K.p });
          matrix(ctx, mx, my, [['2', '1', '0', '0', '0'], ['0', '2', '0', '0', '0'], ['0', '0', '2', '0', '0'], ['0', '0', '0', '-1', '0'], ['0', '0', '0', '0', '-1']],
            { cw, ch, size: 13.5, color: (r, c) => (r === c ? K.e : r === 0 && c === 1 ? K.hi : C.GREY_C) });
          tx(ctx, 'T = diag(B_{1}, B_{2}) on C^{5}', 662, 310, { size: 14, color: K.T, align: 'left' });
          tx(ctx, 'char T = (char B_{1})(char B_{2})', 662, 334, { size: 13.5, color: C.GREY_A, align: 'left' });
          tx(ctx, '= (z - 2)^{3}(z + 1)^{2} = q', 676, 358, { size: 14.5, color: K.p, align: 'left' });
          tx(ctx, 'min T: exponents = indices', 662, 384, { size: 13.5, color: C.GREY_A, align: 'left' });
          tx(ctx, '= (z - 2)^{2}(z + 1) = p', 676, 408, { size: 14.5, color: K.p, align: 'left' });
          tx(ctx, '(T - 2I)^{2}(T + I) = 0,   (T - 2I)(T + I) ≠ 0', 708, 450, { size: 14, color: K.s });
        });
      });
    }, { a: 1, b: 0, g: 0, blk: 0, fin: 0 });
    const n = F.note(s, 'For v = v_{1} + ⋯ + v_{m} (v_{k} ∈ V_{k}), (T − λ I)^{n} v = Σ_{k=1}^{m} (T|_{Vk} − λ I)^{n} v_{k}, each term in V_{k}.');
    s.step('8B.20 Drop any V<sub>k</sub> = {0} (if V<sub>k</sub> = {0}, natural convention p<sub>k</sub> = 1; for nonzero V<sub>k</sub>, p<sub>k</sub> is the characteristic polynomial of T|<sub>V<sub>k</sub></sub>).', t => {
      F.say(t, n, 'For v = v_{1} + ⋯ + v_{m} (v_{k} ∈ V_{k}), (T − λ I)^{n} v = Σ_{k=1}^{m} (T|_{Vk} − λ I)^{n} v_{k}, each term in V_{k}.');
    });
    s.step('8B.20 By uniqueness of direct-sum representation in V<sub>1</sub> ⊕ ⋯ ⊕ V<sub>m</sub> (and 8.3 since dim V<sub>k</sub> ≤ n), v is in G(λ, T) iff each v<sub>k</sub> is in G(λ, T|<sub>V<sub>k</sub></sub>):', t => {
      t.to(L, { g: 1 }, { dur: 1.3 });
      F.say(t, n, 'G(λ, T) = G(λ, T|_{V1}) ⊕ ⋯ ⊕ G(λ, T|_{Vm}) ⇒ mult(λ, T) = Σ_{k} mult(λ, T|_{Vk}).');
    });
    s.step('8B.21 Let p, q ∈ P(C) be monic with p | q and same zeros (if p = q = 1, deg q = 0 and the zero operator on C<sup>0</sup> = {0} works).', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.9 });
      F.say(t, n, 'Factor p(z) = Π_{k=1}^{m} (z − λ_{k})^{ek} and q(z) = Π_{k=1}^{m} (z − λ_{k})^{dk} with 1 ≤ e_{k} ≤ d_{k}.');
    });
    s.step('8B.21 On C<sup>d<sub>k</sub></sup>, define operator T<sub>k</sub> with d<sub>k</sub> × d<sub>k</sub> upper-triangular matrix B<sub>k</sub> = J<sub>e<sub>k</sub></sub>(λ<sub>k</sub>) ⊕ λ<sub>k</sub> I<sub>d<sub>k</sub> − e<sub>k</sub></sub>:', t => {
      t.to(L, { blk: 1 }, { dur: 1.1 });
      F.say(t, n, 'B_{k} has char poly (z − λ_{k})^{dk} (8.31), and B_{k} − λ_{k} I has nilpotency index e_{k}.');
    });
    s.step('8B.21 Take direct sum T = T<sub>1</sub> ⊕ ⋯ ⊕ T<sub>m</sub> on C<sup>deg q</sup> = C<sup>d<sub>1</sub></sup> ⊕ ⋯ ⊕ C<sup>d<sub>m</sub></sup>:', t => {
      t.to(L, { fin: 1 }, { dur: 1.1 });
      F.say(t, n, 'By 8B.20, char poly(T) = prod (z − λ_{k})^{dk} = q(z), and by 8B.6, min poly(T) = prod (z − λ_{k})^{ek} = p(z).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 8B.22
  (function () {
    if (!document.getElementById('s-8b22-block-diagonal-matrix-product')) return;
    const s = new Scene('#s-8b22-block-diagonal-matrix-product');
    F.title(s, 'Exercise 8B.22: diag(A_{1}, A_{2}) diag(B_{1}, B_{2}) = diag(A_{1}B_{1}, A_{2}B_{2}),  s_{1} = 2,  s_{2} = 3');
    const A = [[1, 2, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 2, 0, 1], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1]];
    const B = [[3, 1, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 2, 1], [0, 0, 1, 0, 1]];
    const AB = A.map(r => B[0].map((_, j) => r.reduce((t, a, k) => t + a * B[k][j], 0)));
    const blk = i => (i < 2 ? 0 : 1);
    const cw = 32, ch = 28, MX = [100, 336, 572], MY = 96;
    const S = (s0) => s0.map(r => r.map(String));
    const L = F.layer(s, (ctx, p) => {
      // the three 5 x 5 matrices, with the two diagonal blocks tinted
      const names = ['A', 'B', 'AB'], mats = [A, B, AB];
      mats.forEach((M, m) => {
        const x = MX[m];
        tx(ctx, names[m], x + 2.5 * cw, 70, { size: 16, color: K.T, bold: true });
        for (let c = 0; c < 5; c++) tx(ctx, String(c + 1), x + c * cw + cw / 2, 86, { size: 13, color: C.GREY_C });
        box(ctx, x + 1, MY + 1, 2 * cw - 2, 2 * ch - 2, K.v, 0.14, { stroke: K.v, width: 1.3 });
        box(ctx, x + 2 * cw + 1, MY + 2 * ch + 1, 3 * cw - 2, 3 * ch - 2, K.s, 0.12, { stroke: K.s, width: 1.3 });
        box(ctx, x + 2 * cw, MY, 3 * cw, 2 * ch, K.bad, 0.16 * p.z);
        box(ctx, x, MY + 2 * ch, 2 * cw, 3 * ch, K.bad, 0.16 * p.z);
        matrix(ctx, x, MY, S(M), { cw, ch, size: 15, color: (r, c) => (blk(r) === blk(c) ? C.WHITE : C.GREY_C) });
      });
      tx(ctx, '·', 304, MY + 70, { size: 24, color: C.GREY_A });
      tx(ctx, '=', 540, MY + 70, { size: 20, color: C.GREY_A });
      for (let r = 0; r < 5; r++) tx(ctx, String(r + 1), MX[0] - 12, MY + r * ch + ch / 2 + 1, { size: 13, color: C.GREY_C });
      // index intervals I_1 = {1, 2}, I_2 = {3, 4, 5}
      const brk = (y1, y2, col, lab) => {
        seg(ctx, 74, y1 + 3, 74, y2 - 3, col, { width: 2 });
        seg(ctx, 74, y1 + 3, 80, y1 + 3, col, { width: 2 }); seg(ctx, 74, y2 - 3, 80, y2 - 3, col, { width: 2 });
        tx(ctx, lab, 62, (y1 + y2) / 2, { size: 15, color: col, align: 'right' });
      };
      brk(MY, MY + 2 * ch, K.v, 'I_{1}'); brk(MY + 2 * ch, MY + 5 * ch, K.s, 'I_{2}');
      // the small blocks on the right
      tx(ctx, 'A_{1}', 834, 76, { size: 14, color: K.v }); matrix(ctx, 812, 86, [['1', '2'], ['0', '1']], { cw: 22, ch: 20, size: 13.5 });
      tx(ctx, 'B_{1}', 896, 76, { size: 14, color: K.v }); matrix(ctx, 874, 86, [['3', '1'], ['1', '0']], { cw: 22, ch: 20, size: 13.5 });
      tx(ctx, 'A_{2}', 798, 144, { size: 14, color: K.s }); matrix(ctx, 766, 154, [['2', '0', '1'], ['1', '1', '0'], ['0', '1', '1']], { cw: 22, ch: 20, size: 13.5 });
      tx(ctx, 'B_{2}', 884, 144, { size: 14, color: K.s }); matrix(ctx, 852, 154, [['1', '1', '0'], ['0', '2', '1'], ['1', '0', '1']], { cw: 22, ch: 20, size: 13.5 });
      // the entry under study: (1, 4) for case 1, then (4, 4) for case 2
      const sw = p.sw, ii = sw < 0.5 ? 0 : 3, jj = 3;
      fade(ctx, p.tab * (sw < 0.5 ? 1 - 2 * sw : 2 * sw - 1), () => {
        box(ctx, MX[0], MY + ii * ch, 5 * cw, ch, K.hi, 0.1, { stroke: K.hi, width: 2 });
        box(ctx, MX[1] + jj * cw, MY, cw, 5 * ch, K.hi, 0.1, { stroke: K.hi, width: 2 });
        box(ctx, MX[2] + jj * cw, MY + ii * ch, cw, ch, K.hi, 0.25, { stroke: K.hi, width: 2.4 });
      });
      // general set-up (steps 1-2)
      fade(ctx, 1 - p.tab, () => {
        tx(ctx, 'N = s_{1} + s_{2} = 2 + 3 = 5,   I_{1} = {1, 2},   I_{2} = {3, 4, 5}', 480, 296, { size: 15, color: K.s });
        tx(ctx, 'A = diag(A_{1}, A_{2}):  A_{i,r} = 0 unless i, r lie in the same I_{k}', 480, 328, { size: 14.5, color: C.GREY_A });
        fade(ctx, p.z, () => {
          tx(ctx, 'red regions: the zero entries outside the diagonal blocks', 480, 362, { size: 14.5, color: K.bad });
          tx(ctx, '(AB)_{i,j} = Σ_{r=1}^{5} A_{i,r} B_{r,j},   i ∈ I_{k},  j ∈ I_{l}', 480, 400, { size: 16, color: K.T });
        });
      });
      // the term table (steps 3-5)
      fade(ctx, p.tab, () => {
        const X0 = 196, W = 52, G = 8, xc = r => X0 + r * (W + G) + W / 2;
        const rowA = sw < 0.5 ? A[0] : A[3], colB = B.map(r => r[3]);
        const prod = rowA.map((a, r) => a * colB[r]);
        const live = r => (sw < 0.5 ? false : blk(r) === 1);
        for (let r = 0; r < 5; r++) tx(ctx, `r = ${r + 1}`, xc(r), 268, { size: 13.5, color: blk(r) ? K.s : K.v });
        const lab = sw < 0.5 ? ['A_{1,r}', 'B_{r,4}'] : ['A_{4,r}', 'B_{r,4}'];
        tx(ctx, lab[0], X0 - 12, 297, { size: 14.5, color: K.T, align: 'right' });
        tx(ctx, lab[1], X0 - 12, 331, { size: 14.5, color: K.T, align: 'right' });
        tx(ctx, 'product', X0 - 12, 365, { size: 14.5, color: C.GREY_A, align: 'right' });
        const zc = (v, r, which) => {
          if (v !== 0) return C.WHITE;
          if (sw < 0.5) return (which === 'A' && blk(r) === 1) || (which === 'B' && blk(r) === 0) ? K.bad : C.GREY_C;
          return !live(r) ? K.bad : C.GREY_C;
        };
        slots(ctx, X0, 284, rowA.map(String), { cw: W, ch: 26, gap: G, size: 14, color: r => (blk(r) ? K.s : K.v), textColor: r => zc(rowA[r], r, 'A') });
        slots(ctx, X0, 318, colB.map(String), { cw: W, ch: 26, gap: G, size: 14, color: r => (blk(r) ? K.s : K.v), textColor: r => zc(colB[r], r, 'B') });
        slots(ctx, X0, 352, prod.map(String), {
          cw: W, ch: 26, gap: G, size: 14, color: r => (live(r) ? K.hi : C.GREY_C),
          fill: r => (live(r) ? K.hi : null), textColor: r => (live(r) ? K.hi : C.GREY_B) });
        fade(ctx, sw < 0.5 ? 1 - 2 * sw : 0, () => {
          tx(ctx, 'r ∈ I_{1}: B_{r,4} = 0', xc(0.5), 396, { size: 13.5, color: K.bad });
          tx(ctx, 'r ∈ I_{2}: A_{1,r} = 0', xc(3), 396, { size: 13.5, color: K.bad });
          tx(ctx, '(AB)_{1,4} = 0 + 0 + 0 + 0 + 0 = 0', 346, 440, { size: 16, color: K.hi, bold: true });
        });
        fade(ctx, sw < 0.5 ? 0 : 2 * sw - 1, () => {
          tx(ctx, 'r ∉ I_{2}: A_{4,r} = 0', xc(0.5), 396, { size: 13.5, color: K.bad });
          tx(ctx, 'r = 2 + t,  t = 1, 2, 3', xc(3), 396, { size: 13.5, color: K.hi });
          fade(ctx, 1 - p.fin, () => tx(ctx, '(AB)_{4,4} = 1 · 1 + 1 · 2 + 0 · 0 = 3', 346, 440, { size: 16, color: K.hi, bold: true }));
          fade(ctx, p.fin, () => tx(ctx, '(AB)_{4,4} = Σ_{t=1}^{3} (A_{2})_{2,t}(B_{2})_{t,2} = (A_{2}B_{2})_{2,2} = 3', 346, 440, { size: 15, color: K.hi, bold: true }));
        });
        // right column: the case in words, then the block products
        fade(ctx, (sw < 0.5 ? 1 - 2 * sw : 0), () => {
          tx(ctx, 'Case 1:  i = 1 ∈ I_{1},  j = 4 ∈ I_{2}', 800, 296, { size: 14, color: C.GREY_A });
          tx(ctx, 'k = 1 ≠ l = 2', 800, 320, { size: 14, color: C.GREY_A });
          tx(ctx, 'every term has a zero factor', 800, 352, { size: 14, color: K.bad });
        });
        fade(ctx, (sw < 0.5 ? 0 : 2 * sw - 1) * (1 - p.fin), () => {
          tx(ctx, 'Case 2:  i = j = 4 ∈ I_{2}', 800, 296, { size: 14, color: C.GREY_A });
          tx(ctx, 'offset_{2} = 2,   p = q = 2', 800, 320, { size: 14, color: C.GREY_A });
          tx(ctx, 'only r ∈ I_{2} can survive', 800, 352, { size: 14, color: K.hi });
        });
        fade(ctx, p.fin, () => {
          tx(ctx, 'A_{1}B_{1}', 690, 300, { size: 14, color: K.v });
          matrix(ctx, 668, 312, [['5', '1'], ['1', '0']], { cw: 22, ch: 20, size: 13.5, color: () => K.v });
          tx(ctx, 'A_{2}B_{2}', 812, 300, { size: 14, color: K.s });
          matrix(ctx, 778, 312, [['3', '2', '1'], ['1', '3', '1'], ['1', '2', '2']], { cw: 22, ch: 20, size: 13.5, color: (r, c) => (r === 1 && c === 1 ? K.hi : K.s) });
          tx(ctx, 'AB = diag(A_{1}B_{1}, A_{2}B_{2})', 800, 398, { size: 15, color: K.T, bold: true });
        });
      });
    }, { z: 0, tab: 0, sw: 0, fin: 0 });
    const n = F.note(s, 'Partition {1, …, N} into m consecutive index intervals I_{1}, …, I_{m} where I_{k} has s_{k} elements.');
    s.step('8B.22 Let A<sub>k</sub> and B<sub>k</sub> be s<sub>k</sub> × s<sub>k</sub> square matrices for k = 1, …, m, with total size N = s<sub>1</sub> + ⋯ + s<sub>m</sub>.', t => {
      F.say(t, n, 'Partition {1, …, N} into m consecutive index intervals I_{1}, …, I_{m} where I_{k} has s_{k} elements.');
    });
    s.step('8B.22 By Definition 8.35, A<sub>i,r</sub> = 0 unless i and r belong to the same interval I<sub>k</sub>, and likewise for B.', t => {
      t.to(L, { z: 1 }, { dur: 1 });
      F.say(t, n, 'Compute the (i, j)-entry of AB: (AB)_{i,j} = Σ_{r=1}^{N} A_{i,r} B_{r,j}, with i ∈ I_{k} and j ∈ I_{l}.');
    });
    s.step('8B.22 Case 1 (Off-block: k ≠ l): for every r ∈ {1, …, N}, if r ∈ I<sub>k</sub> then r is not in I<sub>l</sub>, so B<sub>r,j</sub> = 0; otherwise A<sub>i,r</sub> = 0.', t => {
      t.to(L, { tab: 1 }, { dur: 1 });
      F.say(t, n, 'Every term A_{i,r} B_{r,j} vanishes, so (AB)_{i,j} = 0 outside the diagonal blocks.');
    });
    s.step('8B.22 Case 2 (Within k-th diagonal block: k = l, say i = offset<sub>k</sub> + p and j = offset<sub>k</sub> + q with 1 ≤ p, q ≤ s<sub>k</sub>):', t => {
      t.to(L, { sw: 1 }, { dur: 1.2 });
      F.say(t, n, 'Only indices r ∈ I_{k} (r = offset_{k} + t, 1 ≤ t ≤ s_{k}) survive in the sum, since A_{i,r} = 0 otherwise.');
    });
    s.step('8B.22 Restricting r to I<sub>k</sub> yields Σ<sub>t=1</sub><sup>s<sub>k</sub></sup> (A<sub>k</sub>)<sub>p,t</sub> (B<sub>k</sub>)<sub>t,q</sub> = (A<sub>k</sub> B<sub>k</sub>)<sub>p,q</sub>.', t => {
      t.to(L, { fin: 1 }, { dur: 1.1 });
      F.say(t, n, 'Hence AB = diag(A_{1} B_{1}, …, A_{m} B_{m}).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 8B.23
  (function () {
    if (!document.getElementById('s-8b23-complexification-conjugate-symmetry')) return;
    const s = new Scene('#s-8b23-complexification-conjugate-symmetry');
    F.title(s, 'Exercise 8B.23: conjugation pairs G(λ, T_{C}) with G(conj(λ), T_{C}), so odd dim V forces a real eigenvalue');
    // T on R^5: M(T) = [[R, I], [0, R]] (+) [3] with R = [[1, -2], [2, 1]]; eigenvalues 1 + 2i, 1 - 2i (each mult 2) and 3.
    // lam = 1 + 2i: w_1 = (1, -i, 0, 0, 0), w_2 = (0, 0, 1, -i, 0), (T_C - lam I)w_2 = w_1, (T_C - lam I)w_1 = 0.
    const PZ = plane({ x: 506, y: 74, w: 418, h: 246, xr: [-1.3, 4.3], yr: [-2.9, 2.9] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: V_C and conjugation
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 470, 422, { title: '8B.23(a)  V = R^{5},  V_{C} = V + iV,  C(u + iv) = u - iv', color: K.v });
        tx(ctx, 'M(T)', 103, 86, { size: 14, color: K.T });
        matrix(ctx, 38, 96, [['1', '-2', '1', '0', '0'], ['2', '1', '0', '1', '0'], ['0', '0', '1', '-2', '0'], ['0', '0', '2', '1', '0'], ['0', '0', '0', '0', '3']],
          { cw: 26, ch: 22, size: 13.5, color: (r, c) => (r === 4 && c === 4 ? K.e : C.WHITE) });
        const sx = 290, row = (y, lab, vals, col, o = {}) => {
          tx(ctx, lab, sx - 8, y + 13, { size: 14, color: col, align: 'right' });
          slots(ctx, sx, y, vals, Object.assign({ cw: 34, ch: 26, gap: 4, size: 13.5, color: col }, o));
        };
        row(78, 'u_{2}', ['0', '0', '1', '0', '0'], K.v);
        row(110, 'v_{2}', ['0', '0', '0', '-1', '0'], K.v);
        row(146, 'w_{2} = u_{2} + iv_{2}', ['0', '0', '1', '-i', '0'], K.v, { textColor: i => (i === 3 ? K.hi : C.WHITE) });
        fade(ctx, 0.3 + 0.7 * p.cj, () => row(182, 'C(w_{2})', ['0', '0', '1', 'i', '0'], K.w, { textColor: i => (i === 3 ? K.hi : C.WHITE) }));
        tx(ctx, 'T_{C}(u + iv) = Tu + iTv,   C(αw) = conj(α)C(w),   T_{C}C = CT_{C}', 256, 236, { size: 13.5, color: C.GREY_A });
        // the commuting square
        fade(ctx, 0.3 + 0.7 * p.sq, () => {
          const xs = [86, 236, 380], yT = 286, yB = 372;
          tx(ctx, 'λ = 1 + 2i', 476, 262, { size: 14, color: K.e, align: 'right' });
          node(ctx, xs[0], yT, 'w_{2}', K.v); node(ctx, xs[1], yT, 'w_{1} = (1, -i, 0, 0, 0)', K.v);
          link(ctx, xs[0], yT, xs[1], yT, K.T, { label: 'T_{C} - λI', ly: 15 });
          link(ctx, xs[1], yT, xs[2], yT, K.T, { label: 'T_{C} - λI', ly: 15, g2: 6 }); zero(ctx, xs[2] + 8, yT + 1);
          node(ctx, xs[0], yB, '', K.w); node(ctx, xs[1], yB, '', K.w);
          tx(ctx, 'C(w_{2})', xs[0], yB + 18, { size: 14.5, color: K.w });
          tx(ctx, 'C(w_{1}) = (1, i, 0, 0, 0)', xs[1], yB + 18, { size: 14.5, color: K.w });
          link(ctx, xs[0], yB, xs[1], yB, K.T, { label: 'T_{C} - conj(λ)I' });
          link(ctx, xs[1], yB, xs[2], yB, K.T, { label: 'T_{C} - conj(λ)I', g2: 6 }); zero(ctx, xs[2] + 8, yB + 1);
          [0, 1].forEach(i => link(ctx, xs[i], yT + 26, xs[i], yB - 10, K.hi, { width: 1.8, g1: 0, g2: 2, dash: [5, 3], label: 'C', lx: 12, ly: 0 }));
          link(ctx, xs[2] + 8, yT + 14, xs[2] + 8, yB - 12, K.hi, { width: 1.8, g1: 0, g2: 2, dash: [5, 3], label: 'C', lx: 12, ly: 0 });
          tx(ctx, '(T_{C} - λI)^{5}w = 0  ⇔  (T_{C} - conj(λ)I)^{5}C(w) = 0', 256, 432, { size: 14, color: K.hi });
          tx(ctx, 'C maps G(λ, T_{C}) onto G(conj(λ), T_{C})', 256, 456, { size: 14, color: K.U });
        });
      });
      // ---- right: eigenvalues of T_C with multiplicities
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 500, 50, 438, 422, { title: '8B.23(b)-(d)  eigenvalues of T_{C} in C', color: K.e });
        PZ.draw(ctx);
        const A = (x, y) => [PZ.X(x), PZ.Y(y)];
        tx(ctx, 'Re', PZ.x + PZ.w - 4, A(0, 0)[1] - 12, { size: 13.5, color: C.GREY_B, align: 'right' });
        tx(ctx, 'Im', A(0, 0)[0] + 8, PZ.y + 10, { size: 13.5, color: C.GREY_B, align: 'left' });
        seg(ctx, ...A(1, 2), ...A(1, -2), K.hi, { width: 1.4, dash: [4, 4] });
        // multiplicity 2 drawn as two stacked dots
        [[1, 2], [1, -2]].forEach(([x, y], j) => {
          const [X, Y] = A(x, y);
          dot(ctx, X - 7, Y, K.e, 6); dot(ctx, X + 7, Y, K.e, 6);
          tx(ctx, j ? 'conj(λ) = 1 - 2i' : 'λ = 1 + 2i', X + 20, Y - 1, { size: 14.5, color: K.e, align: 'left' });
          tx(ctx, 'mult 2', X, Y + (j ? 18 : -16), { size: 13.5, color: K.s });
        });
        fade(ctx, 0.35 + 0.65 * p.bas, () => {
          tx(ctx, 'basis w_{1}, w_{2}', A(1, 2)[0] + 20, A(1, 2)[1] + 20, { size: 13.5, color: K.v, align: 'left' });
          tx(ctx, 'basis C(w_{1}), C(w_{2})', A(1, -2)[0] + 20, A(1, -2)[1] - 20, { size: 13.5, color: K.w, align: 'left' });
          F.bow(ctx, A(1, 2)[0] + 12, A(1, 2)[1] + 34, A(1, -2)[0] + 12, A(1, -2)[1] - 34, K.hi, { bend: -38, u: p.bas, width: 2 });
          tx(ctx, 'C', A(1, 0)[0] + 52, A(1, 0)[1] - 14, { size: 15, color: K.hi });
        });
        const [X3, Y3] = A(3, 0);
        dot(ctx, X3, Y3, K.e, 6.5);
        fade(ctx, p.real, () => { ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.arc(X3, Y3, 12, 0, 2 * PI); ctx.stroke(); ctx.restore(); });
        tx(ctx, 'mult 1', X3 + 8, Y3 - 28, { size: 13.5, color: K.s });
        tx(ctx, '3 ∈ R', X3 + 18, Y3 + 12, { size: 14.5, color: K.e, align: 'left' });
        fade(ctx, 0.3 + 0.7 * p.cnt, () => {
          tx(ctx, 'n = dim V = 5 = 2 + 2 + 1', 719, 352, { size: 15, color: K.s });
          tx(ctx, 'non-real eigenvalues come in pairs: 2 + 2 = 4, even', 719, 378, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, p.real, () => {
          tx(ctx, 'n odd, so some eigenvalue is real:  λ = 3', 719, 408, { size: 14, color: K.e });
          tx(ctx, 'T_{C}(e_{5} + i0) = 3(e_{5} + i0):  Te_{5} = 3e_{5}', 719, 432, { size: 14, color: K.v });
          tx(ctx, '3 is an eigenvalue of T itself', 719, 456, { size: 15, color: K.hi, bold: true });
        });
      });
    }, { a: 1, b: 0, cj: 0, sq: 0, bas: 0, cnt: 0, real: 0 });
    const n = F.note(s, 'Define conjugation C(u + iv) = u − iv: note C(α w) = conj(α) C(w) and T_{C}(C(w)) = C(T_{C} w).');
    s.step('8B.23 Setup (Ex 5A.17): for real V and T ∈ L(V), V<sub>C</sub> = {u + iv : u,v ∈ V} over C and T<sub>C</sub>(u + iv) = Tu + iTv.', t => {
      t.to(L, { cj: 1 }, { dur: 1 });
      F.say(t, n, 'Define conjugation C(u + iv) = u − iv: note C(α w) = conj(α) C(w) and T_{C}(C(w)) = C(T_{C} w).');
    });
    s.step('8B.23(a) Therefore (T<sub>C</sub> − conj(λ) I)(C(w)) = C((T<sub>C</sub> − λ I)w); iterating n = dim V times gives:', t => {
      t.to(L, { sq: 1 }, { dur: 1.2 });
      F.say(t, n, '(T_{C} − conj(λ) I)^{n} (u − iv) = C((T_{C} − λ I)^{n} (u + iv)), which is 0 iff (T_{C} − λ I)^{n} (u + iv) = 0.');
    });
    s.step('8B.23(b) Let w<sub>k</sub> = u<sub>k</sub> + i v<sub>k</sub> (k = 1, …, d) be a C-basis of G(λ, T<sub>C</sub>); check that C(w<sub>1</sub>), …, C(w<sub>d</sub>) is a C-basis of G(conj(λ), T<sub>C</sub>):', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { bas: 1 }, { dur: 1.2 });
      F.say(t, n, 'sum c_{k} C(w_{k}) = 0 ⇔ C(sum conj(c_{k}) w_{k}) = 0 ⇔ sum conj(c_{k}) w_{k} = 0 ⇔ every c_{k} = 0.');
    });
    s.step('8B.23(c) Suppose dim<sub>R</sub> V = n is odd: then dim<sub>C</sub> V<sub>C</sub> = n is odd, and by 8.25 the sum of the multiplicities of all eigenvalues of T<sub>C</sub> is n.', t => {
      t.to(L, { cnt: 1 }, { dur: 1 });
      F.say(t, n, 'Every non-real eigenvalue λ ≠ conj(λ) pairs up with conj(λ) of equal multiplicity, adding an even amount.');
    });
    s.step('8B.23(c)-(d) If T<sub>C</sub> had no real eigenvalues, the sum of all multiplicities would be even, contradicting n odd; so T<sub>C</sub> has a real eigenvalue λ.', t => {
      t.to(L, { real: 1 }, { dur: 1 });
      F.say(t, n, 'And if T_{C}(u + iv) = λ(u + iv) with λ ∈ R and u + iv ≠ 0, then Tu = λ u and Tv = λ v, so λ is an eigenvalue of T.');
    });
    s.done();
  })();
})();
