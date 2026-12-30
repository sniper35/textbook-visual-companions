/* Axler, Linear Algebra Done Right 4e, ch09x3 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, matrix, slots, fade, lerp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/det green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, bad red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI;

  // ---------------------------------------------------------------- small helpers
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // A filled polygon (stage points) with an outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    if ((o.fa ?? 0.16) > 0) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.16; ctx.fillStyle = o.fill || color; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.8; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // Graph of f over [a, b] in plane G (clipped to G), drawn up to fraction u.
  function curve(ctx, G, f, a, b, color, o = {}) {
    const u = o.u ?? 1, n = 200;
    if (u <= 0.001) return;
    clipP(ctx, G, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.6; ctx.setLineDash(o.dash || []); ctx.beginPath();
      for (let i = 0; i <= n * u; i++) { const x = a + (b - a) * i / n, X = G.X(x), Y = G.Y(f(x)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.restore();
    });
  }
  // Axes of a graph box G (no grid): x axis at y = 0, y axis at x = 0 when in range.
  function axes(ctx, G, xr, yr) {
    if (yr[0] <= 0 && yr[1] >= 0) seg(ctx, G.x, G.Y(0), G.x + G.w, G.Y(0), C.GREY_C, { width: 1.3 });
    if (xr[0] <= 0 && xr[1] >= 0) seg(ctx, G.X(0), G.y, G.X(0), G.y + G.h, C.GREY_C, { width: 1.3 });
  }
  // An arc arrow around (cx, cy) of radius r from math angle a1 to a2 (radians, counterclockwise positive).
  function arcArrow(ctx, cx, cy, r, a1, a2, color, o = {}) {
    const ccw = a2 > a1;
    ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = o.width ?? 2.2;
    ctx.beginPath(); ctx.arc(cx, cy, r, -a1, -a2, ccw); ctx.stroke();
    const ex = cx + r * Math.cos(a2), ey = cy - r * Math.sin(a2);
    const tdir = ccw ? a2 + PI / 2 : a2 - PI / 2, hx = Math.cos(tdir), hy = -Math.sin(tdir), h = o.head ?? 9;
    const ang = Math.atan2(hy, hx);
    ctx.beginPath(); ctx.moveTo(ex + hx * 2, ey + hy * 2);
    ctx.lineTo(ex - h * Math.cos(ang - 0.45), ey - h * Math.sin(ang - 0.45));
    ctx.lineTo(ex - h * Math.cos(ang + 0.45), ey - h * Math.sin(ang + 0.45));
    ctx.closePath(); ctx.fill(); ctx.restore();
  }
  // A filled rectangle (stage units).
  function rect(ctx, x, y, w, h, col, a, o = {}) {
    ctx.save();
    if (a > 0) { ctx.globalAlpha *= a; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.globalAlpha /= a; }
    if (o.stroke) { ctx.strokeStyle = o.stroke; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.strokeRect(x, y, w, h); }
    ctx.restore();
  }
  // An X mark.
  function cross(ctx, x, y, r, col) {
    seg(ctx, x - r, y - r, x + r, y + r, col, { width: 2.4 });
    seg(ctx, x - r, y + r, x + r, y - r, col, { width: 2.4 });
  }
  // A permutation j = (j_1, .., j_n) as wires from column k (top) to row j_k (bottom).
  // colour(k, jk) picks each wire's colour; returns nothing. Crossings of wires = inversions.
  function wires(ctx, x0, step, yTop, yBot, j, colour, o = {}) {
    const n = j.length;
    for (let k = 0; k < n; k++) {
      const col = colour(k + 1, j[k]);
      seg(ctx, x0 + k * step, yTop, x0 + (j[k] - 1) * step, yBot, col, { width: 2.6 });
    }
    for (let k = 0; k < n; k++) {
      dot(ctx, x0 + k * step, yTop, C.GREY_A, 4.5);
      dot(ctx, x0 + k * step, yBot, C.GREY_A, 4.5);
      tx(ctx, String(k + 1), x0 + k * step, yTop - 13, { size: 13, color: C.GREY_B, font: 'sans' });
      tx(ctx, String(k + 1), x0 + k * step, yBot + 14, { size: 13, color: C.GREY_B, font: 'sans' });
    }
    if (o.split) seg(ctx, x0 + (o.split - 0.5) * step, yTop - 6, x0 + (o.split - 0.5) * step, yBot + 6, C.GREY_C, { width: 1.2, dash: [4, 4] });
  }

  // ---------------------------------------------------------------- Scene 1: 9C.1-9C.4
  (function () {
    if (!document.getElementById('s-9c1-9c4-additivity-col1-nilp-and-unitary')) return;
    const s = new Scene('#s-9c1-9c4-additivity-col1-nilp-and-unitary');
    F.title(s, 'Exercises 9C.1-9C.4: det is not additive, column 1 reduction, det(I + T) = 1, unitary test');
    // 9C.1: S = T = I on F^2 sends the unit square Q to Q (area 1); S + T = 2I sends Q to 2Q (area 4).
    const PA = plane({ x: 30, y: 84, w: 186, h: 186, xr: [-0.4, 2.4], yr: [-0.4, 2.4] });
    // 9C.2: A = [[2, 1, 3], [0, 4, 1], [0, 2, 5]]: det A = 36, B = [[4, 1], [2, 5]], det B = 18.
    const A2 = [['2', '1', '3'], ['0', '4', '1'], ['0', '2', '5']];
    const perms = [[1, 2, 3, 1, '+40'], [1, 3, 2, -1, '-4'], [2, 1, 3, -1, '0'], [2, 3, 1, 1, '0'], [3, 1, 2, 1, '0'], [3, 2, 1, -1, '0']];
    // 9C.3: M(T) = [[0, 1.5], [0, 0]] in F^2: I + T is a shear, Q -> parallelogram of area 1.
    const PC = plane({ x: 500, y: 82, w: 198, h: 124, xr: [-0.4, 2.9], yr: [-0.35, 1.5] });
    // 9C.4: unit circle, image ellipse with s_1 = 1 along 35 degrees, s_2 animated 0.55 -> 1.
    const PD = plane({ x: 744, y: 80, w: 186, h: 186, xr: [-1.3, 1.3], yr: [-1.3, 1.3] });
    const th = 35 * PI / 180;
    const L = F.layer(s, (ctx, p) => {
      // ---- 9C.1
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 14, 50, 218, 422, { title: '9C.1  det(S + T) on F^{2}', color: K.v });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        const g = 1 + p.g;
        poly(ctx, [A(0, 0), A(g, 0), A(g, g), A(0, g)], K.T, { fa: 0.14, width: 2.4 });
        if (p.g > 0.5) {
          seg(ctx, ...A(1, 0), ...A(1, g), K.T, { width: 1.2, dash: [4, 4] });
          seg(ctx, ...A(0, 1), ...A(g, 1), K.T, { width: 1.2, dash: [4, 4] });
        }
        poly(ctx, [A(0, 0), A(1, 0), A(1, 1), A(0, 1)], K.v, { fa: 0.3, width: 2.4 });
        tx(ctx, 'Q', ...A(0.5, 0.62), { size: 16, color: K.v });
        tx(ctx, 'area 1', ...A(0.5, 0.36), { size: 13, color: K.v, font: 'sans' });
        fade(ctx, p.g, () => {
          tx(ctx, '2Q', ...A(1.5, 1.62), { size: 16, color: K.T });
          tx(ctx, 'area 4', ...A(1.5, 1.36), { size: 13, color: K.T, font: 'sans' });
        });
        tx(ctx, 'S = T = I,   S + T = 2I', 123, 296, { size: 14, color: K.T });
        tx(ctx, 'det(2I) = 2^{2} det I = 4', 123, 326, { size: 14, color: K.T });
        tx(ctx, 'det S + det T = 1 + 1 = 2', 123, 352, { size: 14, color: K.v });
        tx(ctx, '4 ≠ 2', 123, 386, { size: 17, color: K.bad, bold: true });
        tx(ctx, 'doubling both sides of Q', 123, 420, { size: 13, color: C.GREY_A, font: 'sans' });
        tx(ctx, 'multiplies its area by 4', 123, 440, { size: 13, color: C.GREY_A, font: 'sans' });
      });
      // ---- 9C.2
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 252, 50, 218, 422, { title: '9C.2  det A = A_{1,1} det B', color: K.T });
        const mx = 318, my = 80, cw = 34, ch = 26;
        tx(ctx, 'A =', mx - 8, my + 1.5 * ch, { size: 15, color: K.T, align: 'right' });
        rect(ctx, mx + cw + 2, my + ch + 1, 2 * cw - 4, 2 * ch - 2, K.hi, 0.06, { stroke: K.hi, dash: [5, 4], width: 1.4 });
        matrix(ctx, mx, my, A2, { cw, ch, size: 15, color: (r, c) => (c === 0 ? (r === 0 ? K.s : K.bad) : C.GREY_A) });
        tx(ctx, 'B', mx + 3 * cw + 14, my + 2 * ch, { size: 16, color: K.hi });
        tx(ctx, 'det B = 4·5 - 1·2 = 18', 361, 178, { size: 13.5, color: K.hi });
        // six rook patterns: term sign(j) A_{j_1,1} A_{j_2,2} A_{j_3,3}
        perms.forEach((q, i) => {
          const cx = 290 + (i % 3) * 71, top = 198 + Math.floor(i / 3) * 92, c = 13, gx = cx - 1.5 * c;
          const dead = q[0] !== 1, k = dead ? p.x : 0;
          ctx.save(); ctx.globalAlpha *= 1 - 0.55 * k;
          for (let r = 0; r < 3; r++) for (let cc = 0; cc < 3; cc++) {
            const zero = cc === 0 && r > 0;
            rect(ctx, gx + cc * c, top + r * c, c, c, K.bad, zero ? 0.22 : 0, { stroke: C.GREY_D, width: 1 });
          }
          for (let cc = 0; cc < 3; cc++) dot(ctx, gx + cc * c + c / 2, top + (q[cc] - 1) * c + c / 2, dead && cc === 0 ? K.bad : K.T, 4);
          tx(ctx, `(${q[0]}, ${q[1]}, ${q[2]})`, cx, top + 52, { size: 13, color: C.GREY_A, font: 'sans' });
          ctx.restore();
          fade(ctx, p.x, () => {
            if (dead) cross(ctx, cx, top + 1.5 * c, 16, K.bad);
            tx(ctx, q[4], cx, top + 70, { size: 14, color: dead ? K.bad : K.s, bold: !dead });
          });
        });
        fade(ctx, p.x, () => {
          tx(ctx, 'det A = 40 - 4 = 36', 361, 410, { size: 14.5, color: K.s, bold: true });
          tx(ctx, '= A_{1,1} det B = 2 · 18', 361, 436, { size: 14, color: K.s });
        });
        fade(ctx, 1 - p.x, () => tx(ctx, 'one entry per column', 361, 420, { size: 13.5, color: C.GREY_A, font: 'sans' }));
      });
      // ---- 9C.3
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 490, 50, 218, 422, { title: '9C.3  det(I + T) = 1', color: K.T });
        PC.draw(ctx);
        const A = (x, y) => [PC.X(x), PC.Y(y)], h = 1.5 * p.sh;
        poly(ctx, [A(0, 0), A(1, 0), A(1, 1), A(0, 1)], K.v, { fa: 0, width: 1.6, dash: [5, 4] });
        poly(ctx, [A(0, 0), A(1, 0), A(1 + h, 1), A(h, 1)], K.w, { fa: 0.22, width: 2.4 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 2.6 });
        vec(ctx, ...A(0, 0), ...A(h, 1), K.w, { width: 2.6 });
        tx(ctx, 'e_{1}', A(0.55, 0)[0], A(0.55, 0)[1] + 14, { size: 14, color: K.v });
        fade(ctx, p.sh, () => tx(ctx, '(I + T)e_{2}', A(1.35, 1)[0], A(1.35, 1)[1] - 13, { size: 14, color: K.w }));
        tx(ctx, 'area 1', ...A(1.25, 0.45), { size: 13, color: K.w, font: 'sans' });
        tx(ctx, 'in F^{2}: M(T) = [[0, 1.5], [0, 0]]', 599, 230, { size: 13.5, color: K.T });
        tx(ctx, 'I + T is a shear', 599, 252, { size: 13.5, color: K.w });
        const mx = 584, my = 286, cw = 36, ch = 28;
        tx(ctx, 'M(I + T) =', mx - 6, my + 1.5 * ch, { size: 14, color: K.T, align: 'right' });
        matrix(ctx, mx, my, [['1', '2', '-1'], ['0', '1', '3'], ['0', '0', '1']], {
          cw, ch, size: 15, color: (r, c) => (r === c ? K.hi : r > c ? C.GREY_C : C.GREY_A),
          bg: (r, c) => (r === c ? K.hi : null)
        });
        tx(ctx, 'M(T) has 0s on and', 599, 388, { size: 13, color: C.GREY_A, font: 'sans' });
        tx(ctx, 'below the diagonal', 599, 406, { size: 13, color: C.GREY_A, font: 'sans' });
        fade(ctx, 0.3 + 0.7 * p.sh, () => {
          tx(ctx, 'det(I + T) = 1 · 1 · 1 = 1', 599, 432, { size: 14.5, color: K.s, bold: true });
          tx(ctx, 'diagonal product (9.48)', 599, 454, { size: 13, color: C.GREY_A, font: 'sans' });
        });
      });
      // ---- 9C.4
      fade(ctx, 0.55 + 0.45 * p.d, () => {
        panel(ctx, 728, 50, 218, 422, { title: '9C.4  |det S| = ||S|| = 1', color: K.s });
        PD.draw(ctx);
        const A = (x, y) => [PD.X(x), PD.Y(y)], s2 = p.s2, k = PD.k;
        ctx.save(); ctx.beginPath(); ctx.arc(...A(0, 0), k, 0, 2 * PI);
        ctx.strokeStyle = K.s; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]); ctx.stroke(); ctx.restore();
        ctx.save(); ctx.beginPath(); ctx.ellipse(...A(0, 0), k, k * s2, -th, 0, 2 * PI);
        ctx.globalAlpha *= 0.14; ctx.fillStyle = K.w; ctx.fill(); ctx.globalAlpha /= 0.14;
        ctx.strokeStyle = s2 > 0.98 ? K.w : K.bad; ctx.lineWidth = 2.4; ctx.stroke(); ctx.restore();
        const u1 = [Math.cos(th), Math.sin(th)], u2 = [-Math.sin(th), Math.cos(th)];
        vec(ctx, ...A(0, 0), ...A(u1[0], u1[1]), K.e, { width: 2.6 });
        vec(ctx, ...A(0, 0), ...A(s2 * u2[0], s2 * u2[1]), K.e, { width: 2.6 });
        tx(ctx, 's_{1}', A(0.62 * u1[0], 0.62 * u1[1])[0] + 10, A(0.62 * u1[0], 0.62 * u1[1])[1] + 8, { size: 14, color: K.e, align: 'left' });
        tx(ctx, 's_{2}', A(0.6 * s2 * u2[0], 0.6 * s2 * u2[1])[0] - 8, A(0.6 * s2 * u2[0], 0.6 * s2 * u2[1])[1] - 4, { size: 14, color: K.e, align: 'right' });
        tx(ctx, 'unit circle', PD.x + 4, PD.y + 10, { size: 13, color: K.s, align: 'left', font: 'sans' });
        tx(ctx, 'S(circle)', PD.x + PD.w - 2, PD.y + PD.h - 6, { size: 13, color: s2 > 0.98 ? K.w : K.bad, align: 'right', font: 'sans' });
        // singular value bars, unit = 120
        const bx = 768, un = 120;
        [[1, 's_{1}', 296], [s2, 's_{2}', 322]].forEach(([v, lab, y]) => {
          tx(ctx, lab, bx - 8, y, { size: 14, color: K.e, align: 'right' });
          rect(ctx, bx, y - 7, v * un, 14, K.e, 0.8);
        });
        seg(ctx, bx + un, 282, bx + un, 336, K.s, { width: 1.6, dash: [4, 3] });
        tx(ctx, '1', bx + un + 10, 309, { size: 13, color: K.s });
        tx(ctx, '||S|| = s_{1} = 1,  each s_{k} ≤ 1', 837, 360, { size: 13.5, color: K.s });
        tx(ctx, `s_{1}s_{2} = ${s2.toFixed(2)}`, 837, 386, { size: 14.5, color: s2 > 0.98 ? K.s : K.bad, bold: true });
        fade(ctx, p.e, () => {
          tx(ctx, '|det S| = s_{1} .. s_{n} = 1', 837, 412, { size: 13.5, color: K.s });
          tx(ctx, 'forces s_{2} = 1: S(circle)', 837, 436, { size: 13.5, color: K.w });
          tx(ctx, 'is the circle, S unitary', 837, 456, { size: 13.5, color: K.w });
        });
      });
    }, { a: 1, b: 0, c: 0, d: 0, g: 0, x: 0, sh: 0, s2: 0.55, e: 0 });
    const n = F.note(s, 'In 9C.2, let A ∈ F^{n,n} (n ≥ 2) have A_{2,1} = ⋯ = A_{n,1} = 0, and let B be A with row 1 and column 1 deleted.');
    s.step('9C.1 Counterexample on V = F<sup>2</sup>: take S = T = I → det(S + T) = det(2I) = 2<sup>2</sup> det I = 4, while det S + det T = 1 + 1 = 2.', t => {
      t.to(L, { g: 1 }, { dur: 1.4 });
      F.say(t, n, 'In 9C.2, let A ∈ F^{n,n} (n ≥ 2) have A_{2,1} = ⋯ = A_{n,1} = 0, and let B be A with row 1 and column 1 deleted.');
    });
    s.step('9C.2 In formula 9.46 for det A, A<sub>j<sub>1</sub>, 1</sub> = 0 unless j<sub>1</sub> = 1; every surviving (1, j<sub>2</sub>, …, j<sub>n</sub>) has the sign of (j<sub>2</sub> − 1, …, j<sub>n</sub> − 1) in perm(n − 1).', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { x: 1 }, { dur: 1.2 });
      F.say(t, n, 'Factoring out A_{1,1} leaves A_{1,1} Σ_{perm(n−1)} sign(p) B_{p1,1} … B_{p(n−1),n−1} = A_{1,1} det B.');
    });
    s.step('9C.3 Let T ∈ L(V) be nilpotent: by Theorem 8.18(d), choose a basis B of V in which M(T, B) is upper-triangular with 0s on the diagonal.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { sh: 1 }, { dur: 1.4 });
      F.say(t, n, 'Then M(I + T, B) = I + M(T, B) is upper-triangular with 1s everywhere on the diagonal, so det(I + T) = 1 by 9.48.');
    });
    s.step('9C.4 (Note: assumes V is an inner product space so ‖S‖ and unitary are defined.) (⇒) If S is unitary, then ‖S‖ = 1 and |det S| = 1 (9.58).', t => {
      t.to(L, { c: 0, d: 1 }, { dur: 0.8 });
      F.say(t, n, '(⇐) Let s_{1} ≥ s_{2} ≥ ⋯ ≥ s_{n} ≥ 0 be the singular values of S: ‖S‖ = s_{1} = 1, so every s_{k} ≤ 1.');
    });
    s.step('9C.4 (⇐) Meanwhile Theorem 9.60 gives s<sub>1</sub> s<sub>2</sub> … s<sub>n</sub> = |det S| = 1; if any s<sub>k</sub> &lt; 1, then the product would be less than 1.', t => {
      t.to(L, { s2: 1 }, { dur: 1.8 });
      t.then(0.1);
      t.to(L, { e: 1 }, { dur: 0.6 });
      F.say(t, n, 'Hence s_{1} = s_{2} = ⋯ = s_{n} = 1 ⇒ S is an isometry (7.69) ⇒ S is unitary.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 9C.5-9C.7
  (function () {
    if (!document.getElementById('s-9c5-9c7-block-ut-colperm-and-inverse-poly')) return;
    const s = new Scene('#s-9c5-9c7-block-ut-colperm-and-inverse-poly');
    F.title(s, 'Exercises 9C.5-9C.7: block upper-triangular det, column permutations, char poly of T^{-1}');
    // 9C.5: A = [[2, -1, 1], [1, 1, 1], [0, 0, 2]], A_1 = [[2, -1], [1, 1]] (det 3), A_2 = (2); det A = 6.
    // Columns (2, 1, 0), (-1, 1, 0), (1, 1, 2): a box over a floor parallelogram of area 3, height 2.
    const O5 = [70, 250], k5 = 36;
    const pr = (x, y, z) => [O5[0] + k5 * (x + 0.45 * y), O5[1] - k5 * (0.7 * y + z)];
    const c1 = [2, 1, 0], c2 = [-1, 1, 0], c3 = [1, 1, 2];
    const add = (...vs) => vs.reduce((a, b) => a.map((x, i) => x + b[i]), [0, 0, 0]);
    // 9C.6: v_1 = (3, 1), v_2 = (1, 2): det(v_1 v_2) = 5, det(v_2 v_1) = -5.
    const PB = plane({ x: 424, y: 80, w: 242, h: 150, xr: [-0.5, 4.5], yr: [-0.5, 3.3] });
    // 9C.7: M(T) = [[2, 1, 0], [0, 4, 3], [0, 0, -1]]: p(z) = (z - 2)(z - 4)(z + 1), p(0) = 8, det T = -8;
    // q(z) = det(zI - T^{-1}) = (z - 1/2)(z - 1/4)(z + 1) = (1/8) z^3 p(1/z).
    const GP = plane({ x: 702, y: 106, w: 232, h: 104, xr: [-1.6, 4.6], yr: [-11, 10], equal: false, grid: false });
    const GQ = plane({ x: 702, y: 252, w: 232, h: 110, xr: [-1.4, 1.6], yr: [-1, 3.3], equal: false, grid: false });
    const pf = z => (z - 2) * (z - 4) * (z + 1), qf = z => (z - 0.5) * (z - 0.25) * (z + 1);
    const L = F.layer(s, (ctx, p) => {
      // ---- 9C.5
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 12, 50, 392, 422, { title: '9C.5  block upper-triangular A', color: K.v });
        const P = a => pr(...a);
        const o = [0, 0, 0], f1 = c1, f2 = c2, f12 = add(c1, c2);
        const t0 = c3, t1 = add(c1, c3), t2 = add(c2, c3), t12 = add(c1, c2, c3);
        // floor parallelogram (A_1) and top face
        poly(ctx, [P(o), P(f1), P(f12), P(f2)], K.v, { fa: 0.28, width: 2.2 });
        poly(ctx, [P(t0), P(t1), P(t12), P(t2)], K.v, { fa: 0.08, width: 1.6 });
        [[o, t0], [f1, t1], [f2, t2], [f12, t12]].forEach(([a, b]) => seg(ctx, ...P(a), ...P(b), C.GREY_B, { width: 1.4 }));
        vec(ctx, ...P(o), ...P(c1), K.v, { width: 2.8 });
        vec(ctx, ...P(o), ...P(c2), K.v, { width: 2.8 });
        vec(ctx, ...P(o), ...P(c3), K.T, { width: 2.8 });
        // height of the box: from (1, 1, 2) straight down to the floor
        seg(ctx, ...P(c3), ...P([1, 1, 0]), K.s, { width: 2, dash: [5, 4] });
        tx(ctx, 'h = 2', P([1, 1, 1])[0] + 7, P([1, 1, 1])[1] + 4, { size: 14, color: K.s, align: 'left' });
        tx(ctx, 'floor area 3', P(c1)[0] + 10, P(c1)[1] + 12, { size: 13, color: K.v, font: 'sans', align: 'left' });
        const mx = 290, my = 92, cw = 34, ch = 28;
        rect(ctx, mx + 2, my + 2, 2 * cw - 4, 2 * ch - 4, K.v, 0.18);
        rect(ctx, mx + 2, my + 2 * ch + 2, 2 * cw - 4, ch - 4, K.bad, 0.18);
        rect(ctx, mx + 2 * cw + 2, my + 2 * ch + 2, cw - 4, ch - 4, K.s, 0.2);
        matrix(ctx, mx, my, [['2', '-1', '1'], ['1', '1', '1'], ['0', '0', '2']], {
          cw, ch, size: 15, color: (r, c) => (r < 2 && c < 2 ? K.v : r === 2 && c < 2 ? K.bad : r === 2 ? K.s : C.GREY_A)
        });
        tx(ctx, 'A_{1}', mx - 8, my + ch, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'A_{2}', mx + 3 * cw + 6, my + 2.5 * ch, { size: 14, color: K.s, align: 'left' });
        tx(ctx, 'det A_{1} = 3', 341, 200, { size: 13.5, color: K.v });
        tx(ctx, 'det A_{2} = 2', 341, 222, { size: 13.5, color: K.s });
        tx(ctx, 'volume = base area × height', 160, 268, { size: 13.5, color: C.GREY_A, font: 'sans' });
        tx(ctx, 'det A = 3 · 2 = 6', 160, 290, { size: 15, color: K.s, bold: true });
        seg(ctx, 24, 304, 392, 304, C.GREY_D, { width: 1 });
        // step 1: a term that leaves the A_1 block hits the zero block
        const col = (k, jk) => ((k <= 2) !== (jk <= 2) ? K.bad : k <= 2 ? K.v : K.s);
        tx(ctx, 'j = (3, 1, 2)', 100, 322, { size: 14, color: C.GREY_A });
        wires(ctx, 60, 40, 350, 398, [3, 1, 2], col, { split: 3 });
        tx(ctx, 'A_{3,1} = 0: the term vanishes', 100, 434, { size: 13.5, color: K.bad });
        tx(ctx, 'any j_{k} > 2 with k ≤ 2 does', 100, 456, { size: 13, color: C.GREY_A });
        // step 2: a surviving term keeps both blocks
        fade(ctx, 0.25 + 0.75 * p.w2, () => {
          tx(ctx, 'j = (2, 1, 3)', 300, 322, { size: 14, color: C.GREY_A });
          wires(ctx, 260, 40, 350, 398, [2, 1, 3], col, { split: 3 });
          dot(ctx, 280, 374, K.hi, 7, { hollow: true });
        });
        fade(ctx, p.w2, () => {
          tx(ctx, '1 crossing, inside A_{1}', 300, 434, { size: 13.5, color: K.v });
          tx(ctx, 'sign = (-1)(+1);  4 + 2 = 6', 300, 456, { size: 13.5, color: K.s });
        });
      });
      // ---- 9C.6
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 414, 50, 262, 422, { title: '9C.6  permuting columns', color: K.T });
        PB.draw(ctx);
        const A = (x, y) => [PB.X(x), PB.Y(y)], sw = p.sw;
        poly(ctx, [A(0, 0), A(3, 1), A(4, 3), A(1, 2)], sw > 0.5 ? K.bad : K.s, { fa: 0.2, width: 1.6 });
        vec(ctx, ...A(0, 0), ...A(3, 1), K.v, { width: 2.8 });
        vec(ctx, ...A(0, 0), ...A(1, 2), K.v, { width: 2.8 });
        const a1 = Math.atan2(1, 3), a2 = Math.atan2(2, 1);
        const am = (a1 + a2) / 2, lx = A(0, 0)[0] + 56 * Math.cos(am), ly = A(0, 0)[1] - 56 * Math.sin(am);
        if (sw < 0.5) {
          fade(ctx, 1 - 2 * sw, () => { arcArrow(ctx, ...A(0, 0), 40, a1 + 0.08, a2 - 0.1, K.s); tx(ctx, '+', lx, ly, { size: 17, color: K.s, bold: true }); });
        } else {
          fade(ctx, 2 * sw - 1, () => { arcArrow(ctx, ...A(0, 0), 40, a2 - 0.08, a1 + 0.1, K.bad); tx(ctx, '-', lx, ly, { size: 19, color: K.bad, bold: true }); });
        }
        tx(ctx, 'v_{1}', A(3, 1)[0] + 10, A(3, 1)[1] + 4, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'v_{2}', A(1, 2)[0] - 8, A(1, 2)[1] - 6, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'v_{1} = (3, 1),  v_{2} = (1, 2)', 545, 250, { size: 13.5, color: K.v });
        tx(ctx, 'det(v_{1} v_{2}) = +5', 545, 274, { size: 14, color: K.s, bold: sw < 0.5 });
        fade(ctx, 0.3 + 0.7 * sw, () => tx(ctx, 'det(v_{2} v_{1}) = -5', 545, 296, { size: 14, color: K.bad, bold: sw >= 0.5 }));
        // a 3-cycle as two swaps
        const rows = [[['v_{1}', 'v_{2}', 'v_{3}'], 'det A'], [['v_{2}', 'v_{1}', 'v_{3}'], '-det A'], [['v_{2}', 'v_{3}', 'v_{1}'], 'det A']];
        rows.forEach(([v, d], i) => {
          const y = 318 + i * 46, on = i === 0 ? 1 : Math.max(0, Math.min(1, 2 * sw - (i - 1)));
          fade(ctx, 0.3 + 0.7 * on, () => {
            slots(ctx, 436, y, v, { cw: 36, ch: 28, gap: 5, size: 14, color: K.T, textColor: K.v });
            tx(ctx, '= ' + d, 608, y + 15, { size: 14, color: d[0] === '-' ? K.bad : K.s });
            if (i > 0) tx(ctx, i === 1 ? 'swap 1, 2' : 'swap 2, 3', 608, y - 9, { size: 13, color: C.GREY_B, font: 'sans' });
          });
        });
        fade(ctx, sw, () => tx(ctx, 'sign(2, 3, 1) = (-1)^{2} = +1', 545, 460, { size: 13.5, color: K.s }));
      });
      // ---- 9C.7
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 686, 50, 262, 422, { title: '9C.7  char poly of T^{-1}', color: K.p });
        axes(ctx, GP, [-1.6, 4.6], [-11, 10]);
        axes(ctx, GQ, [-1.4, 1.6], [-1, 3.3]);
        curve(ctx, GP, pf, -1.6, 4.6, K.p);
        fade(ctx, 0.4 + 0.6 * p.q, () => curve(ctx, GQ, qf, -1.4, 1.6, K.p, { dash: [7, 4] }));
        tx(ctx, 'p(z) = (z - 2)(z - 4)(z + 1)', 817, 94, { size: 13.5, color: K.p });
        tx(ctx, 'q(z) = det(zI - T^{-1})', 817, 240, { size: 13.5, color: K.p });
        [[-1, '-1'], [2, '2'], [4, '4']].forEach(([r, l]) => {
          dot(ctx, GP.X(r), GP.Y(0), K.e, 5);
          tx(ctx, l, GP.X(r) + 8, GP.Y(0) + 13, { size: 13, color: K.e, align: 'left' });
        });
        dot(ctx, GP.X(0), GP.Y(8), K.s, 4.5);
        fade(ctx, p.q, () => {
          [[-1, '-1', 'right'], [0.25, '1/4', 'right'], [0.5, '1/2', 'left']].forEach(([r, l, al]) => {
            dot(ctx, GQ.X(r), GQ.Y(0), K.e, 5);
            tx(ctx, l, GQ.X(r) + (al === 'left' ? 4 : -4), GQ.Y(0) + 15, { size: 13, color: K.e, align: al });
          });
          [[-1, -1], [2, 0.5], [4, 0.25]].forEach(([a, b]) => seg(ctx, GP.X(a), GP.Y(0) + 6, GQ.X(b), GQ.Y(0) - 6, K.e, { width: 1.3, dash: [3, 4] }));
          dot(ctx, GQ.X(0), GQ.Y(0.125), K.s, 4.5);
        });
        tx(ctx, 'p(0) = (-1)^{3} det T = 8 ≠ 0', 817, 384, { size: 13.5, color: K.s });
        tx(ctx, 'zI - T^{-1} = (-zT^{-1})((1/z)I - T)', 817, 408, { size: 13, color: K.T });
        fade(ctx, p.q, () => {
          tx(ctx, 'q(z) = (1/8) z^{3} p(1/z)', 817, 434, { size: 14.5, color: K.p, bold: true });
          tx(ctx, 'roots λ ↦ 1/λ,   q(0) = 1/8', 817, 458, { size: 13.5, color: K.e });
        });
      });
    }, { a: 1, b: 0, c: 0, w2: 0, sw: 0, q: 0 });
    const n = F.note(s, 'In 9.46, if any k ∈ {1, …, r} had j_{k} > r, then A_{jk, k} = 0 (lower-left zero block), so that term vanishes.');
    s.step('9C.5 Induct on m ≥ 1; for m = 2, let A = [[A<sub>1</sub>, C], [0, A<sub>2</sub>]] with A<sub>1</sub> ∈ F<sup>r,r</sup>, A<sub>2</sub> ∈ F<sup>s,s</sup> and n = r + s.', t => {
      F.say(t, n, 'In 9.46, if any k ∈ {1, …, r} had j_{k} > r, then A_{jk, k} = 0 (lower-left zero block), so that term vanishes.');
    });
    s.step('9C.5 Every surviving j = (p<sub>1</sub>, …, p<sub>r</sub>, r+q<sub>1</sub>, …, r+q<sub>s</sub>) has zero cross-inversions between {1, …, r} and {r+1, …, n}, so sign(j) = sign(p) sign(q).', t => {
      t.to(L, { w2: 1 }, { dur: 1.2 });
      F.say(t, n, 'Sum factors into (Σ_{perm r} sign(p) prod (A_{1})) (Σ_{perm s} sign(q) prod (A_{2})) = (det A_{1})(det A_{2}).');
    });
    s.step('9C.6 By Theorem 9.45, α(v<sub>1</sub>, …, v<sub>n</sub>) := det(v<sub>1</sub> … v<sub>n</sub>) is an alternating n-linear form on F<sup>n</sup>.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { sw: 1 }, { dur: 2, ease: 'linear' });
      F.say(t, n, 'Applying Theorem 9.35 directly gives det(v_{m1} … v_{mn}) = sign(m_{1}, …, m_{n}) det(v_{1} … v_{n}) = sign(m_{1}, …, m_{n}) det A.');
    });
    s.step('9C.7 Let n = dim V, p(z) = det(zI − T), q(z) = det(zI − T<sup>−1</sup>); note p(0) = det(−T) = (−1)<sup>n</sup> det T ≠ 0.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      F.say(t, n, 'For any z ≠ 0 in F, factor zI − T^{−1} = (−z T^{−1})((1/z)I − T).');
    });
    s.step('9C.7 Apply multiplicativity (9.49a), det(−z I) = (−z)<sup>n</sup> (9.42), and det(T<sup>−1</sup>) = 1/(det T):', t => {
      t.to(L, { q: 1 }, { dur: 1.4 });
      F.say(t, n, 'q(z) = det(−z T^{−1}) det((1/z)I − T) = ((−1)^{n} z^{n} / det T) p(1/z) = (1 / p(0)) z^{n} p(1/z).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 9C.8
  (function () {
    if (!document.getElementById('s-9c8-no-eigenvalue-forces-positive-det')) return;
    const s = new Scene('#s-9c8-no-eigenvalue-forces-positive-det');
    F.title(s, 'Exercise 9C.8: an operator with no eigenvalues has det T > 0');
    // Example on R^4: M(T) = [[1, -1], [1, 1]] (+) [[-0.5, -1.5], [1.5, -0.5]].
    // Eigenvalues of T_C: 1 ± i (|.|^2 = 2), -0.5 ± 1.5i (|.|^2 = 2.5); det T = 5;
    // p(x) = (x^2 - 2x + 2)(x^2 + x + 2.5) = x^4 - x^3 + 2.5x^2 - 3x + 5, min about 4.01 at x = 0.635.
    const PA = plane({ x: 26, y: 80, w: 226, h: 166, xr: [-1.4, 1.6], yr: [-0.3, 2.2] });
    const PB = plane({ x: 286, y: 82, w: 222, h: 222, xr: [-2.1, 2.1], yr: [-2.1, 2.1] });
    const PC = plane({ x: 690, y: 90, w: 240, h: 240, xr: [-1.6, 2.2], yr: [-3, 26], equal: false, grid: false });
    const pf = x => (x * x - 2 * x + 2) * (x * x + x + 2.5);
    const eig = [[1, 1, '1 + i'], [1, -1, '1 - i'], [-0.5, 1.5, '-0.5 + 1.5i'], [-0.5, -1.5, '-0.5 - 1.5i']];
    const L = F.layer(s, (ctx, p) => {
      // ---- why F = R and T invertible
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 14, 50, 250, 422, { title: 'No eigenvalues: F = R, det T ≠ 0', color: K.v });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        poly(ctx, [A(0, 0), A(1, 0), A(1, 1), A(0, 1)], K.v, { fa: 0, width: 1.6, dash: [5, 4] });
        poly(ctx, [A(0, 0), A(1, 1), A(0, 2), A(-1, 1)], K.w, { fa: 0.18, width: 2.2 });
        tx(ctx, 'area 2', ...A(0, 1.05), { size: 13, color: K.w, font: 'sans' });
        [[1, 0], [0.45, 0.9]].forEach(([x, y]) => {
          vec(ctx, ...A(0, 0), ...A(x, y), K.v, { width: 2.6 });
          vec(ctx, ...A(0, 0), ...A(x - y, x + y), K.w, { width: 2.6 });
        });
        tx(ctx, 'v', A(1, 0)[0] + 4, A(1, 0)[1] + 13, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'Tv', A(1, 1)[0] + 8, A(1, 1)[1], { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'each Tv is v turned by 45°', 139, 264, { size: 13, color: C.GREY_A, font: 'sans' });
        matrix(ctx, 59, 280, [['1', '-1', '0', '0'], ['1', '1', '0', '0'], ['0', '0', '-0.5', '-1.5'], ['0', '0', '1.5', '-0.5']], {
          cw: 40, ch: 22, size: 13.5, color: (r, c) => ((r < 2) === (c < 2) ? K.T : C.GREY_C)
        });
        tx(ctx, 'M(T) on R^{4}', 139, 386, { size: 13.5, color: K.T });
        tx(ctx, 'no real λ with Tv = λv', 139, 412, { size: 13.5, color: K.bad });
        tx(ctx, '0 not an eigenvalue: det T ≠ 0', 139, 438, { size: 13.5, color: K.s });
      });
      // ---- complex plane
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 274, 50, 380, 422, { title: 'Eigenvalues of T_{C} in C', color: K.U });
        PB.draw(ctx);
        const A = (x, y) => [PB.X(x), PB.Y(y)];
        tx(ctx, 'Re', PB.x + PB.w - 4, PB.Y(0) + 13, { size: 13, color: C.GREY_B, align: 'right', font: 'sans' });
        tx(ctx, 'Im', PB.X(0) + 6, PB.y + 10, { size: 13, color: C.GREY_B, align: 'left', font: 'sans' });
        fade(ctx, p.r, () => seg(ctx, PB.x, PB.Y(0), PB.x + PB.w, PB.Y(0), K.bad, { width: 3.4 }));
        fade(ctx, p.r, () => {
          seg(ctx, ...A(1, 1), ...A(1, -1), K.e, { width: 1.4, dash: [4, 4] });
          seg(ctx, ...A(-0.5, 1.5), ...A(-0.5, -1.5), K.e, { width: 1.4, dash: [4, 4] });
        });
        fade(ctx, p.m, () => {
          seg(ctx, ...A(0, 0), ...A(1, 1), K.s, { width: 2.2 });
          seg(ctx, ...A(0, 0), ...A(-0.5, 1.5), K.s, { width: 2.2 });
          tx(ctx, '√2', ...A(0.36, 0.72), { size: 13.5, color: K.s });
          tx(ctx, '√2.5', A(-0.25, 0.75)[0] - 6, A(-0.25, 0.75)[1], { size: 13.5, color: K.s, align: 'right' });
        });
        eig.forEach(([x, y, l]) => {
          dot(ctx, ...A(x, y), K.e, 6);
          tx(ctx, l, A(x, y)[0] + (x > 0 ? 9 : -9), A(x, y)[1] + (y > 0 ? -12 : 13), { size: 13.5, color: K.e, align: x > 0 ? 'left' : 'right' });
        });
        tx(ctx, 'M(T_{C}) = M(T)', 582, 104, { size: 13.5, color: K.T });
        tx(ctx, 'det T_{C} = det T', 582, 126, { size: 13.5, color: K.T });
        fade(ctx, 0.3 + 0.7 * p.r, () => {
          tx(ctx, 'no eigenvalue', 582, 170, { size: 13.5, color: K.bad });
          tx(ctx, 'on the real axis', 582, 190, { size: 13.5, color: K.bad });
          tx(ctx, 'pairs λ, conj(λ)', 582, 214, { size: 13.5, color: K.e });
        });
        fade(ctx, 0.3 + 0.7 * p.m, () => {
          tx(ctx, 'd_{1} = d_{2} = 1', 582, 256, { size: 13.5, color: K.e });
          tx(ctx, 'λ conj(λ) = |λ|^{2}', 582, 280, { size: 13.5, color: K.s });
        });
        fade(ctx, p.m, () => {
          tx(ctx, 'det T = |1 + i|^{2} |-0.5 + 1.5i|^{2}', 464, 336, { size: 14, color: K.s });
          tx(ctx, '= 2 · 2.5 = 5 > 0', 464, 362, { size: 16, color: K.s, bold: true });
          tx(ctx, 'each pair gives λ^{d} conj(λ)^{d} = |λ|^{2d} > 0', 464, 398, { size: 13.5, color: C.GREY_A });
        });
        tx(ctx, 'real matrix: non-real eigenvalues', 464, 430, { size: 13, color: C.GREY_A, font: 'sans' });
        tx(ctx, 'come in conjugate pairs', 464, 450, { size: 13, color: C.GREY_A, font: 'sans' });
      });
      // ---- graph of p
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 664, 50, 282, 422, { title: 'p(x) = det(xI - T) on R', color: K.p });
        axes(ctx, PC, [-1.6, 2.2], [-3, 26]);
        [[5, '5'], [20, '20']].forEach(([v, l]) => {
          seg(ctx, PC.X(0) - 4, PC.Y(v), PC.X(0) + 4, PC.Y(v), C.GREY_C, { width: 1.2 });
          tx(ctx, l, PC.X(0) - 8, PC.Y(v), { size: 13, color: C.GREY_C, align: 'right', font: 'sans' });
        });
        [[-1, '-1'], [1, '1'], [2, '2']].forEach(([v, l]) => tx(ctx, l, PC.X(v), PC.Y(0) + 13, { size: 13, color: C.GREY_C, font: 'sans' }));
        ctx.save(); clipP(ctx, PC, () => {
          ctx.globalAlpha *= 0.12; ctx.fillStyle = K.s;
          ctx.beginPath(); ctx.moveTo(PC.X(-1.6), PC.Y(0));
          for (let i = 0; i <= 120; i++) { const x = -1.6 + 3.8 * i / 120; ctx.lineTo(PC.X(x), PC.Y(pf(x))); }
          ctx.lineTo(PC.X(2.2), PC.Y(0)); ctx.closePath(); ctx.fill();
        }); ctx.restore();
        curve(ctx, PC, pf, -1.6, 2.2, K.p, { u: 0.35 + 0.65 * p.u });
        fade(ctx, p.u, () => {
          dot(ctx, PC.X(0), PC.Y(5), K.s, 5.5);
          tx(ctx, 'p(0) = 5', PC.X(0) - 8, PC.Y(5) + 16, { size: 13.5, color: K.s, align: 'right' });
          tx(ctx, 'p > 0: no real root', PC.X(0.9), PC.Y(14), { size: 13.5, color: K.p, align: 'center' });
          vec(ctx, PC.X(-1.4), PC.Y(17), PC.X(-1.52), PC.Y(25), K.p, { width: 2, head: 8 });
          vec(ctx, PC.X(2.02), PC.Y(17), PC.X(2.12), PC.Y(25), K.p, { width: 2, head: 8 });
        });
        tx(ctx, 'p = (x^{2} - 2x + 2)(x^{2} + x + 2.5)', 805, 364, { size: 13, color: K.p });
        fade(ctx, 0.3 + 0.7 * p.u, () => {
          tx(ctx, 'n = dim V = 4 is even (5.33)', 805, 394, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'det T = (-1)^{4} p(0)', 805, 420, { size: 14, color: K.s });
          tx(ctx, '= p(0) = 5 > 0', 805, 446, { size: 15, color: K.s, bold: true });
        });
      });
    }, { a: 1, b: 0, c: 0, r: 0, m: 0, u: 0 });
    const n = F.note(s, 'Also 0 is not an eigenvalue of T, so T is invertible ⇒ det T ≠ 0 (9.50); it remains to show det T > 0.');
    s.step('9C.8 Because every operator on a complex nonzero vector space has an eigenvalue (5.19), T having no eigenvalues forces F = R.', t => {
      F.say(t, n, 'Also 0 is not an eigenvalue of T, so T is invertible ⇒ det T ≠ 0 (9.50); it remains to show det T > 0.');
    });
    s.step('9C.8 Purely Algebraic Proof via Complexification T<sub>C</sub> ∈ L(V<sub>C</sub>) (Ex 5A.17 & Ex 8B.23):', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      F.say(t, n, 'In any real basis e_{1}, …, e_{n} of V, M(T_{C}, (e_{k})) = M(T, (e_{k})) (real matrix), so det T_{C} = det T.');
    });
    s.step('9C.8 By Exercise 5A.17(e), T<sub>C</sub> has no real eigenvalues (otherwise T would have a real eigenvalue).', t => {
      t.to(L, { r: 1 }, { dur: 1.2 });
      F.say(t, n, 'Thus the distinct eigenvalues of T_{C} partition into conjugate pairs λ_{k}, conj(λ_{k}) with λ_{k} non-real, k = 1, …, r.');
    });
    s.step('9C.8 By Exercise 8B.23(b), mult(conj(λ<sub>k</sub>), T<sub>C</sub>) = mult(λ<sub>k</sub>, T<sub>C</sub>) =: d<sub>k</sub> ≥ 1 for each k.', t => {
      t.to(L, { m: 1 }, { dur: 1.2 });
      F.say(t, n, 'det T = det T_{C} = Π_{k=1}^{r} (λ_{k}^{dk} conj(λ_{k})^{dk}) = Π_{k=1}^{r} |λ_{k}|^{2 dk} > 0.');
    });
    s.step('9C.8 Companion Analytic Check: p(z) = det(zI − T) has no real roots (9.51) and lim<sub>z→∞</sub> p(z) = +∞, so p &gt; 0 on all of R.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { u: 1 }, { dur: 1.4 });
      F.say(t, n, 'Since n = dim V is even (5.33), det T = (−1)^{n} p(0) = +p(0) > 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 9C.9-9C.10
  (function () {
    if (!document.getElementById('s-9c9-9c10-real-charpoly-ivt-eigenvalues')) return;
    const s = new Scene('#s-9c9-9c10-real-charpoly-ivt-eigenvalues');
    F.title(s, 'Exercises 9C.9-9C.10: real eigenvalues from the sign of p(z) = det(zI - T)');
    // Sketches of the leading term: z^2 and z^3.
    const S2 = plane({ x: 30, y: 186, w: 104, h: 120, xr: [-1.3, 1.3], yr: [-1.5, 1.8], equal: false, grid: false });
    const S3 = plane({ x: 146, y: 186, w: 104, h: 120, xr: [-1.3, 1.3], yr: [-1.8, 1.8], equal: false, grid: false });
    // 9C.9: M(T) = [[1, 2], [3, 0]], p(z) = z^2 - z - 6 = (z + 2)(z - 3), p(0) = det T = -6, R = 4: p(-4) = 14, p(4) = 6.
    const G9 = plane({ x: 296, y: 102, w: 288, h: 260, xr: [-4.6, 4.6], yr: [-8, 16], equal: false, grid: false });
    const p9 = z => z * z - z - 6;
    // 9C.10: M(T) = [[0, -1, 0], [1, 0, 0], [0, 0, 1]], p(z) = (z^2 + 1)(z - 1), R = 2: p(-2) = -15, p(2) = 5, root 1.
    const G10 = plane({ x: 636, y: 102, w: 288, h: 260, xr: [-2.4, 2.4], yr: [-17, 8], equal: false, grid: false });
    const p10 = z => (z * z + 1) * (z - 1);
    const band = (ctx, G, a, b, col, al) => rect(ctx, G.X(a), G.y, G.X(b) - G.X(a), G.h, col, al);
    const L = F.layer(s, (ctx, p) => {
      // ---- the polynomial
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 14, 50, 250, 422, { title: 'p(z) = det(zI - T),  F = R', color: K.p });
        tx(ctx, 'p(z) = z^{n} + c_{n-1}z^{n-1} + .. + c_{0}', 139, 90, { size: 13, color: K.p });
        tx(ctx, 'monic, degree n, continuous', 139, 116, { size: 13.5, color: C.GREY_A, font: 'sans' });
        tx(ctx, 'real zeros = eigenvalues (9.51)', 139, 140, { size: 13.5, color: K.e });
        tx(ctx, 'leading term wins for large |z|:', 139, 170, { size: 13, color: C.GREY_A, font: 'sans' });
        axes(ctx, S2, [-1.3, 1.3], [-1.5, 1.8]); axes(ctx, S3, [-1.3, 1.3], [-1.8, 1.8]);
        curve(ctx, S2, z => z * z, -1.3, 1.3, K.p);
        curve(ctx, S3, z => z * z * z, -1.3, 1.3, K.p);
        tx(ctx, 'n even: z^{2}', 82, 322, { size: 13.5, color: K.p });
        tx(ctx, 'n odd: z^{3}', 198, 322, { size: 13.5, color: K.p });
        tx(ctx, '+inf at both ends', 82, 344, { size: 13, color: C.GREY_A, font: 'sans' });
        tx(ctx, '-inf, then +inf', 198, 344, { size: 13, color: C.GREY_A, font: 'sans' });
        tx(ctx, 'p(0) = det(-T) = (-1)^{n} det T', 139, 386, { size: 13.5, color: K.s });
        tx(ctx, 'a sign change of p on [a, b]', 139, 418, { size: 13, color: C.GREY_A, font: 'sans' });
        tx(ctx, 'gives a root in between (IVT)', 139, 438, { size: 13, color: C.GREY_A, font: 'sans' });
      });
      // ---- 9C.9
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 274, 50, 330, 422, { title: '9C.9  n = 2 even, det T < 0', color: K.v });
        tx(ctx, 'M(T) = [[1, 2], [3, 0]],  det T = -6', 439, 86, { size: 13.5, color: K.T });
        fade(ctx, p.r9, () => { band(ctx, G9, -4, 0, K.s, 0.08); band(ctx, G9, 0, 4, K.s, 0.13); });
        axes(ctx, G9, [-4.6, 4.6], [-8, 16]);

        curve(ctx, G9, p9, -4.6, 4.6, K.p);
        tx(ctx, 'p(z) = z^{2} - z - 6', G9.X(1.6), G9.Y(13.5), { size: 14, color: K.p });
        fade(ctx, p.z9, () => {
          dot(ctx, G9.X(0), G9.Y(-6), K.bad, 6);
          tx(ctx, 'p(0) = det T = -6', G9.X(0) - 8, G9.Y(-6) + 15, { size: 13.5, color: K.bad, align: 'right' });
          vec(ctx, G9.X(-4.15), G9.Y(10), G9.X(-4.45), G9.Y(15.6), K.p, { width: 2, head: 8 });
          vec(ctx, G9.X(4.6) - 8, G9.Y(8.6), G9.X(4.6) - 4, G9.Y(15.6), K.p, { width: 2, head: 8 });
        });
        fade(ctx, p.r9, () => {
          dot(ctx, G9.X(-4), G9.Y(14), K.s, 5.5); dot(ctx, G9.X(4), G9.Y(6), K.s, 5.5);
          tx(ctx, 'p(-4) = 14', G9.X(-4) + 10, G9.Y(14) + 4, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, 'p(4) = 6', G9.X(4) - 10, G9.Y(6) + 4, { size: 13.5, color: K.s, align: 'right' });
          dot(ctx, G9.X(-2), G9.Y(0), K.e, 6.5); dot(ctx, G9.X(3), G9.Y(0), K.e, 6.5);
          tx(ctx, 'λ_{-} = -2', G9.X(-2) - 8, G9.Y(0) + 16, { size: 14, color: K.e, align: 'right' });
          tx(ctx, 'λ_{+} = 3', G9.X(3) + 8, G9.Y(0) + 16, { size: 14, color: K.e, align: 'left' });
        });
        tx(ctx, 'p(z) = (z + 2)(z - 3)', 439, 392, { size: 14, color: K.p });
        fade(ctx, p.r9, () => {
          tx(ctx, 'R = 4: IVT on [-4, 0] and on [0, 4]', 439, 420, { size: 13.5, color: K.s });
          tx(ctx, 'two eigenvalues -2 < 0 < 3', 439, 446, { size: 14.5, color: K.e, bold: true });
        });
      });
      // ---- 9C.10
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 614, 50, 332, 422, { title: '9C.10  n = 3 odd', color: K.s });
        tx(ctx, 'M(T) = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]', 780, 86, { size: 13.5, color: K.T });
        fade(ctx, p.r5, () => band(ctx, G10, -2, 2, K.s, 0.1));
        axes(ctx, G10, [-2.4, 2.4], [-17, 8]);
        [-2, -1, 1, 2].forEach(v => tx(ctx, String(v), G10.X(v), G10.Y(0) + 13, { size: 13, color: C.GREY_C, font: 'sans' }));
        curve(ctx, G10, p10, -2.4, 2.4, K.p);
        tx(ctx, 'p(z) = z^{3} - z^{2} + z - 1', G10.X(-0.9), G10.Y(5.6), { size: 14, color: K.p });
        fade(ctx, p.r4, () => {
          dot(ctx, G10.X(2), G10.Y(5), K.s, 5.5); dot(ctx, G10.X(-2), G10.Y(-15), K.bad, 5.5);
          tx(ctx, 'p(2) = 5', G10.X(2) - 10, G10.Y(5) + 2, { size: 13.5, color: K.s, align: 'right' });
          tx(ctx, 'p(-2) = -15', G10.X(-2) + 10, G10.Y(-15) + 2, { size: 13.5, color: K.bad, align: 'left' });
        });
        fade(ctx, p.r5, () => {
          dot(ctx, G10.X(1), G10.Y(0), K.e, 6.5);
          tx(ctx, 'λ = 1', G10.X(1) + 4, G10.Y(0) + 22, { size: 14, color: K.e, align: 'left' });
        });
        tx(ctx, 'p(z) = (z^{2} + 1)(z - 1)', 780, 392, { size: 14, color: K.p });
        fade(ctx, p.r4, () => tx(ctx, 'R = 2: p(-R) < 0 < p(R)', 780, 420, { size: 13.5, color: K.s }));
        fade(ctx, p.r5, () => tx(ctx, 'IVT: eigenvalue λ = 1 in (-2, 2)', 780, 446, { size: 14.5, color: K.e, bold: true }));
      });
    }, { a: 1, b: 0, c: 0, z9: 0, r9: 0, r4: 0, r5: 0 });
    const n = F.note(s, 'p : R → R is a continuous monic polynomial of degree n, whose real zeros are exactly the eigenvalues of T (9.51).');
    s.step('9C.9 & 9C.10 Let F = R, n = dim V ≥ 1, and let p(z) = det(zI − T) = z<sup>n</sup> + c<sub>n−1</sub> z<sup>n−1</sup> + ⋯ + c<sub>0</sub>.', t => {
      F.say(t, n, 'p : R → R is a continuous monic polynomial of degree n, whose real zeros are exactly the eigenvalues of T (9.51).');
    });
    s.step('9C.9 Assume n is even and det T &lt; 0: then at z = 0, p(0) = (−1)<sup>n</sup> det T = det T &lt; 0', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { z9: 1 }, { dur: 1 });
      F.say(t, n, 'Meanwhile, for z ≠ 0, p(z) = z^{n} (1 + c_{n−1}/z + ⋯ + c_{0}/z^{n}); because n is even, p(z) → +∞ as z → +-∞.');
    });
    s.step('9C.9 Choose R &gt; 0 large enough that p(R) &gt; 0 and p(−R) &gt; 0; by the Intermediate Value Theorem on [−R, 0] and [0, R]:', t => {
      t.to(L, { r9: 1 }, { dur: 1.2 });
      F.say(t, n, 'p has a root λ_- in (−R, 0) and a root λ_+ in (0, R); since λ_- < 0 < λ_+, T has two distinct eigenvalues.');
    });
    s.step('9C.10 Assume n = dim V is odd (without using minimal polynomials): as z → +∞, z<sup>n</sup> → +∞, so p(R) &gt; 0 for large R.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { r4: 1 }, { dur: 1 });
      F.say(t, n, 'Because n is odd, (−R)^{n} = −R^{n} → -∞, so p(−R) < 0 for sufficiently large R.');
    });
    s.step('9C.10 By the Intermediate Value Theorem on [−R, R], there exists λ ∈ (−R, R) subset R with p(λ) = 0.', t => {
      t.to(L, { r5: 1 }, { dur: 1.2 });
      F.say(t, n, 'By Proposition 9.51, λ is an eigenvalue of T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 9C.11
  (function () {
    if (!document.getElementById('s-9c11-real-positive-det-no-sqrt')) return;
    const s = new Scene('#s-9c11-real-positive-det-no-sqrt');
    F.title(s, 'Exercise 9C.11: det T > 0 on R^{2} does not give a square root');
    // Trap: J = [[0, -1], [1, 0]], J^2 = -I; v = (1, 0.35).
    const PA = plane({ x: 30, y: 80, w: 258, h: 196, xr: [-1.6, 1.6], yr: [-1.25, 1.25] });
    // Counterexample: T = diag(-2, -3): unit square -> [-2, 0] x [-3, 0], area 6.
    const PB = plane({ x: 330, y: 80, w: 268, h: 230, xr: [-3.4, 1.5], yr: [-3.4, 1.4] });
    // Proof: E(-2, T) = x axis; Re_1 = a e_1; a^2 = -2 has no real root.
    const PC = plane({ x: 640, y: 112, w: 290, h: 96, xr: [-2.7, 2.3], yr: [-0.6, 1.05] });
    const GA = plane({ x: 660, y: 306, w: 250, h: 120, xr: [-2.2, 2.2], yr: [-2.8, 4.4], equal: false, grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- the trap
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 14, 50, 290, 422, { title: 'Trap: -I = J^{2} on R^{2}', color: K.p });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        poly(ctx, [A(0, 0), A(1, 0), A(1, 1), A(0, 1)], K.v, { fa: 0.12, width: 1.4, dash: [5, 4] });
        poly(ctx, [A(0, 0), A(-1, 0), A(-1, -1), A(0, -1)], K.w, { fa: 0.16, width: 1.6 });
        tx(ctx, '-I(Q): area 1', ...A(-0.5, -0.78), { size: 13, color: K.w, font: 'sans' });
        const v = [1, 0.35], jv = [-0.35, 1], jjv = [-1, -0.35];
        vec(ctx, ...A(0, 0), ...A(...v), K.v, { width: 2.8 });
        fade(ctx, p.j, () => {
          vec(ctx, ...A(0, 0), ...A(...jv), K.w, { width: 2.8 });
          vec(ctx, ...A(0, 0), ...A(...jjv), K.w, { width: 2.8 });
          const a0 = Math.atan2(0.35, 1);
          arcArrow(ctx, ...A(0, 0), 46, a0 + 0.12, a0 + PI / 2 - 0.12, K.T, { width: 1.8, head: 8 });
          arcArrow(ctx, ...A(0, 0), 34, a0 + PI / 2 + 0.14, a0 + PI - 0.14, K.T, { width: 1.8, head: 8 });
          tx(ctx, 'Jv', A(...jv)[0] - 8, A(...jv)[1] + 2, { size: 14, color: K.w, align: 'right' });
          tx(ctx, 'J^{2}v = -v', A(...jjv)[0] - 2, A(...jjv)[1] + 17, { size: 14, color: K.w, align: 'left' });
        });
        tx(ctx, 'v', A(...v)[0] + 6, A(...v)[1] + 12, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'J = [[0, -1], [1, 0]],  J^{2} = -I', 159, 300, { size: 14, color: K.T });
        tx(ctx, 'det(-I) = 1 > 0', 159, 328, { size: 14.5, color: K.s, bold: true });
        tx(ctx, 'eigenvalue -1, multiplicity 2 (even)', 159, 360, { size: 13.5, color: K.e });
        tx(ctx, 'J turns by 90°, twice is 180°', 159, 388, { size: 13, color: C.GREY_A, font: 'sans' });
        tx(ctx, 'so -I does have a square root', 159, 420, { size: 13.5, color: K.p });
        tx(ctx, '(8C.4)', 159, 442, { size: 13, color: C.GREY_B, font: 'sans' });
      });
      // ---- the counterexample
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 314, 50, 300, 422, { title: 'T(x, y) = (-2x, -3y)', color: K.bad });
        PB.draw(ctx);
        const A = (x, y) => [PB.X(x), PB.Y(y)], u = p.t;
        seg(ctx, PB.x, PB.Y(0), PB.x + PB.w, PB.Y(0), K.U, { width: 3 });
        seg(ctx, PB.X(0), PB.y, PB.X(0), PB.y + PB.h, K.U, { width: 3 });
        tx(ctx, 'E(-2, T)', PB.x + PB.w - 2, PB.Y(0) + 15, { size: 13.5, color: K.U, align: 'right' });
        tx(ctx, 'E(-3, T)', PB.X(0) - 6, PB.y + 10, { size: 13.5, color: K.U, align: 'right' });
        poly(ctx, [A(0, 0), A(1, 0), A(1, 1), A(0, 1)], K.v, { fa: 0.25, width: 1.6, dash: [5, 4] });
        const ex = lerp(1, -2, u), ey = lerp(1, -3, u);
        poly(ctx, [A(0, 0), A(ex, 0), A(ex, ey), A(0, ey)], K.w, { fa: 0.2, width: 2.2 });
        vec(ctx, ...A(0, 0), ...A(ex, 0), K.w, { width: 2.8 });
        vec(ctx, ...A(0, 0), ...A(0, ey), K.w, { width: 2.8 });
        fade(ctx, u, () => {
          tx(ctx, 'Te_{1} = -2e_{1}', A(-2, 0)[0] - 2, A(-2, 0)[1] - 13, { size: 14, color: K.w });
          tx(ctx, 'Te_{2} = -3e_{2}', A(0, -3)[0] + 8, A(0, -3)[1] + 2, { size: 14, color: K.w, align: 'left' });
          tx(ctx, 'area 6', ...A(-1, -1.5), { size: 14, color: K.w, font: 'sans' });
        });
        tx(ctx, 'Q', ...A(0.5, 0.5), { size: 15, color: K.v });
        tx(ctx, 'M(T) = diag(-2, -3)', 464, 334, { size: 14, color: K.T });
        fade(ctx, 0.3 + 0.7 * u, () => {
          tx(ctx, 'det T = (-2)(-3) = 6 > 0', 464, 362, { size: 15, color: K.s, bold: true });
          tx(ctx, 'two flips: orientation kept', 464, 390, { size: 13, color: C.GREY_A, font: 'sans' });
          tx(ctx, '-2 and -3 each have', 464, 420, { size: 13.5, color: K.e });
          tx(ctx, 'multiplicity 1 (odd)', 464, 442, { size: 13.5, color: K.e });
        });
      });
      // ---- the proof
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 624, 50, 322, 422, { title: 'No R in L(R^{2}) with R^{2} = T', color: K.s });
        fade(ctx, 0.35 + 0.65 * p.c, () => tx(ctx, 'R^{2} = T  ⇒  RT = R^{3} = TR', 785, 90, { size: 14.5, color: K.T, bold: true }));
        PC.draw(ctx);
        const A = (x, y) => [PC.X(x), PC.Y(y)];
        seg(ctx, PC.x, PC.Y(0), PC.x + PC.w, PC.Y(0), K.U, { width: 3.4 });
        tx(ctx, 'E(-2, T)', PC.x + 4, PC.Y(0) + 15, { size: 13.5, color: K.U, align: 'left' });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3 });
        tx(ctx, 'e_{1}', A(0.6, 0)[0], A(0.6, 0)[1] - 13, { size: 14, color: K.v });
        fade(ctx, p.e1, () => {
          vec(ctx, ...A(0, 0), ...A(-2, 0), K.w, { width: 3 });
          tx(ctx, 'Te_{1} = -2e_{1}', A(-1.1, 0)[0], A(-1.1, 0)[1] - 13, { size: 14, color: K.w });
          // a vector off the line could not be Re_1; Re_1 lands on the line
          vec(ctx, ...A(0, 0), ...A(lerp(0.9, 1.7, p.e1), lerp(0.85, 0, p.e1)), K.T, { width: 2.6, dash: p.e1 < 0.99 ? [5, 4] : [] });
          tx(ctx, 'Re_{1} = a e_{1}', A(1.7, 0)[0] - 4, A(1.7, 0)[1] + 17, { size: 14, color: K.T });
        });
        fade(ctx, 0.3 + 0.7 * p.e1, () => {
          tx(ctx, 'T(Re_{1}) = R(Te_{1}) = -2(Re_{1})', 785, 238, { size: 13.5, color: K.w });
          tx(ctx, 'so Re_{1} lies in E(-2, T)', 785, 262, { size: 13.5, color: K.U });
        });
        // a^2 against -2
        axes(ctx, GA, [-2.2, 2.2], [-2.8, 4.4]);
        fade(ctx, 0.3 + 0.7 * p.e2, () => {
          curve(ctx, GA, a => a * a, -2.2, 2.2, K.s, { u: p.e2 });
          seg(ctx, GA.x, GA.Y(-2), GA.x + GA.w, GA.Y(-2), K.bad, { width: 2.2, dash: [6, 4] });
          tx(ctx, 'a^{2}', GA.X(1.75), GA.Y(3.06) - 4, { size: 14, color: K.s, align: 'right' });
          tx(ctx, '-2', GA.x - 6, GA.Y(-2), { size: 13.5, color: K.bad, align: 'right' });
          tx(ctx, 'a', GA.x + GA.w + 8, GA.Y(0), { size: 14, color: C.GREY_B, align: 'left' });
        });
        fade(ctx, p.e2, () => {
          tx(ctx, 'R^{2}e_{1} = a^{2}e_{1} = Te_{1} = -2e_{1}', 785, 284, { size: 13.5, color: K.T });
          tx(ctx, 'a^{2} = -2: no real a', 785, 446, { size: 14.5, color: K.bad, bold: true });
        });
      });
    }, { a: 1, b: 0, c: 0, j: 0, t: 0, e1: 0, e2: 0 });
    const n = F.note(s, 'Why? Because its negative eigenvalue −1 has even multiplicity 2, allowing the rotation [[0,−1],[1,0]] as a square root.');
    s.step('9C.11 Careful Trap Check: −I on R<sup>2</sup> has det(−I) = 1 &gt; 0, yet by Exercise 8C.4 −I does have a square root.', t => {
      t.to(L, { j: 1 }, { dur: 1.2 });
      F.say(t, n, 'Why? Because its negative eigenvalue −1 has even multiplicity 2, allowing the rotation [[0,−1],[1,0]] as a square root.');
    });
    s.step('9C.11 Separate the two negative eigenvalues into odd multiplicities: define T ∈ L(R<sup>2</sup>) by T(x, y) = (−2x, −3y).', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { t: 1 }, { dur: 1.6 });
      F.say(t, n, 'M(T) = diag(−2, −3) has det T = (−2)(−3) = 6 > 0.');
    });
    s.step('9C.11 Suppose for contradiction that R ∈ L(R<sup>2</sup>) satisfied R<sup>2</sup> = T:', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      F.say(t, n, 'Then R commutes with T: RT = R(R^{2}) = R^{3} = (R^{2})R = TR.');
    });
    s.step('9C.11 Apply RT = TR to e<sub>1</sub> = (1, 0) (where Te<sub>1</sub> = −2 e<sub>1</sub>):', t => {
      t.to(L, { e1: 1 }, { dur: 1.4 });
      F.say(t, n, 'T(Re_{1}) = R(Te_{1}) = −2(Re_{1}), so Re_{1} lies in E(−2, T) = {(x, 0) : x ∈ R}, that is Re_{1} = a e_{1} for some a ∈ R.');
    });
    s.step('9C.11 Apply R a second time to e<sub>1</sub>:', t => {
      t.to(L, { e2: 1 }, { dur: 1.4 });
      F.say(t, n, '−2 e_{1} = Te_{1} = R^{2} e_{1} = a^{2} e_{1} ⇒ a^{2} = −2, which has no solution a ∈ R, so T has no square root.');
    });
    s.done();
  })();
})();
