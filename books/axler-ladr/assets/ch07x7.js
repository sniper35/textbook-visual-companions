/* Axler, Linear Algebra Done Right 4e, ch07x7 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, matrix, fade, lerp, clamp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI, H = Math.SQRT1_2, S3 = Math.sqrt(3);

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // A circle (stage units); o: { fill, fa, dash, width }.
  function circ(ctx, x, y, r, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * PI);
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The image of the unit circle under the 2 x 2 matrix M = [[a, b], [c, d]], drawn in plane P.
  function ell(ctx, P, M, color, o = {}) {
    ctx.save(); ctx.beginPath();
    for (let i = 0; i <= 160; i++) {
      const t = 2 * PI * i / 160, c = Math.cos(t), s = Math.sin(t);
      const X = P.X(M[0][0] * c + M[0][1] * s), Y = P.Y(M[1][0] * c + M[1][1] * s);
      i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
    }
    ctx.closePath();
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The line through 0 in direction (dx, dy), clipped to the box of plane P.
  function line(ctx, P, dx, dy, color, o = {}) {
    const n = Math.hypot(dx, dy), Lr = 40;
    clipP(ctx, P, () => seg(ctx, P.X(-Lr * dx / n), P.Y(-Lr * dy / n), P.X(Lr * dx / n), P.Y(Lr * dy / n), color, o));
  }
  // Right-angle mark at corner (x, y) between the directions toward (ax, ay) and (bx, by).
  function ra(ctx, x, y, ax, ay, bx, by, color, s = 10) {
    const l1 = Math.hypot(ax - x, ay - y) || 1, l2 = Math.hypot(bx - x, by - y) || 1;
    const ux = (ax - x) / l1 * s, uy = (ay - y) / l1 * s, vx = (bx - x) / l2 * s, vy = (by - y) / l2 * s;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    ctx.moveTo(x + ux, y + uy); ctx.lineTo(x + ux + vx, y + uy + vy); ctx.lineTo(x + vx, y + vy); ctx.stroke();
    ctx.restore();
  }
  // A filled polygon with outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // An outlined box (for highlighting matrix cells).
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []);
    ctx.strokeRect(x, y, w, h); ctx.restore();
  }
  // A filled horizontal bar from x of length len (stage units).
  function hbar(ctx, x, y, len, color, h = 14, a = 0.85) {
    if (len <= 0.2) return;
    ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(x, y - h / 2, len, h); ctx.restore();
  }
  // The graph of f on [a, b] in plane P (clipped to P).
  function curve(ctx, P, f, a, b, color, o = {}) {
    clipP(ctx, P, () => {
      ctx.save(); ctx.beginPath();
      for (let i = 0; i <= 240; i++) {
        const x = a + (b - a) * i / 240, X = P.X(x), Y = P.Y(f(x));
        i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
      }
      ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.setLineDash(o.dash || []); ctx.stroke();
      ctx.restore();
    });
  }
  // The region between the graph of f and the x-axis on [a, b], tinted.
  function area(ctx, P, f, a, b, color, fa = 0.3) {
    clipP(ctx, P, () => {
      ctx.save(); ctx.beginPath(); ctx.moveTo(P.X(a), P.Y(0));
      for (let i = 0; i <= 200; i++) { const x = a + (b - a) * i / 200; ctx.lineTo(P.X(x), P.Y(f(x))); }
      ctx.lineTo(P.X(b), P.Y(0)); ctx.closePath();
      ctx.globalAlpha *= fa; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    });
  }
  // A dashed angle arc of radius r (stage units) at (x, y) between stage angles a0 and a1.
  function arc(ctx, x, y, r, a0, a1, color) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.arc(x, y, r, a0, a1, a1 < a0); ctx.stroke(); ctx.restore();
  }
  const f2 = v => v.toFixed(2);

  // ---------------------------------------------------------------- Scene 1: 7C.14-7C.16
  (function () {
    if (!document.getElementById('s-7c14-7c16-sqrt-sum-jordan-split-and-subspaces')) return;
    const s = new Scene('#s-7c14-7c16-sqrt-sum-jordan-split-and-subspaces');
    F.title(s, 'Exercises 7C.14-7C.16: a double sum as a squared norm, the split T = A - B, and null and range of √T');
    // 7C.14: T = [[2, 1], [1, 2]], √T = [[1.366, 0.366], [0.366, 1.366]], v = (1, 0), (0, 1), (1, -2).
    const PA = plane({ x: 24, y: 76, w: 280, h: 226, xr: [-0.9, 2.9], yr: [-2.6, 1.95] });
    // 7C.15: T = [[1, 2], [2, 1]], eigenvalues 3 on (1, 1)/√2 and -1 on (1, -1)/√2.
    const PB = plane({ x: 342, y: 76, w: 276, h: 206, xr: [-2.5, 2.5], yr: [-2.5, 2.5] });
    // 7C.16: T = [[1, 1], [1, 1]], √T = T/√2, null T = span((1, -1)), range T = span((1, 1)).
    const PC = plane({ x: 658, y: 76, w: 276, h: 222, xr: [-2.3, 2.3], yr: [-2.3, 2.3] });
    const rS = [[(S3 + 1) / 2, (S3 - 1) / 2], [(S3 - 1) / 2, (S3 + 1) / 2]];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7C.14
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 14, 50, 300, 422, { title: '7C.14  Σ_{j,k} ⟨Tv_{k}, v_{j}⟩ as a squared norm', color: K.s });
        PA.draw(ctx);
        const A = (x, y) => [PA.X(x), PA.Y(y)];
        const vs = [[1, 0], [0, 1], [1, -2]];
        vs.forEach(v => vec(ctx, ...A(0, 0), ...A(...v), K.v, { width: 1.8, head: 8, dash: [5, 4] }));
        tx(ctx, 'v_{1}', A(1, 0)[0] + 12, A(1, 0)[1] - 1, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'v_{2}', A(0, 1)[0] - 8, A(0, 1)[1] - 4, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'v_{3}', A(1, -2)[0] - 8, A(1, -2)[1] + 4, { size: 14, color: K.v, align: 'right' });
        let c = [0, 0];
        const ws = vs.map(v => [rS[0][0] * v[0] + rS[0][1] * v[1], rS[1][0] * v[0] + rS[1][1] * v[1]]);
        const pts = [[0, 0]];
        ws.forEach(w => { c = [c[0] + w[0], c[1] + w[1]]; pts.push(c); });
        for (let i = 0; i < 3; i++) vec(ctx, ...A(...pts[i]), ...A(...pts[i + 1]), K.w, { width: 2.8 });
        tx(ctx, '√Tv_{1}', A(0.7, 0.2)[0] + 2, A(0.7, 0.2)[1] - 12, { size: 14, color: K.w });
        tx(ctx, '√Tv_{2}', A(1.55, 1.05)[0] - 8, A(1.55, 1.05)[1], { size: 14, color: K.w, align: 'right' });
        tx(ctx, '√Tv_{3}', A(2.05, 0.55)[0] + 8, A(2.05, 0.55)[1], { size: 14, color: K.w, align: 'left' });
        vec(ctx, ...A(0, 0), ...A(...pts[3]), K.s, { width: 3.2 });
        tx(ctx, 'Σ√Tv_{k}', A(...pts[3])[0] - 4, A(...pts[3])[1] + 18, { size: 14, color: K.s });
        // the nine numbers <Tv_k, v_j>
        tx(ctx, 'G =', 60, 354, { size: 15, color: K.s, align: 'right' });
        const G = [['2', '1', '0'], ['1', '2', '-3'], ['0', '-3', '6']];
        matrix(ctx, 68, 318, G, { cw: 38, ch: 24, size: 14.5, color: (r, cc) => (G[r][cc][0] === '-' ? K.bad : K.s) });
        tx(ctx, 'all nine entries', 240, 336, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'add up to 6 ≥ 0', 240, 358, { size: 13.5, color: K.s, bold: true });
        tx(ctx, 'G_{jk} = ⟨Tv_{k}, v_{j}⟩ = ⟨√Tv_{k}, √Tv_{j}⟩', 164, 410, { size: 13.5, color: C.GREY_A });
        tx(ctx, '‖Σ√Tv_{k}‖^{2} = ‖(2.37, -0.63)‖^{2} = 6', 164, 434, { size: 13.5, color: K.s });
        tx(ctx, 'T = [[2, 1], [1, 2]];  v = (1, 0), (0, 1), (1, -2)', 164, 458, { size: 13, color: C.GREY_B });
      });
      // ---- 7C.15
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 330, 50, 300, 422, { title: '7C.15  T = [[1, 2], [2, 1]] = A - B', color: K.T });
        PB.draw(ctx);
        const B = (x, y) => [PB.X(x), PB.Y(y)];
        line(ctx, PB, 1, 1, K.U, { width: 2.2 });
        line(ctx, PB, 1, -1, K.U, { width: 2.2 });
        tx(ctx, 'E(3, T)', ...B(2.45, 0.8), { size: 13.5, color: K.U, align: 'right' });
        tx(ctx, 'E(-1, T)', ...B(-2.0, 2.3), { size: 13.5, color: K.U, align: 'left' });
        circ(ctx, ...B(0, 0), PB.k, K.s, { dash: [5, 4], width: 1.3 });
        ell(ctx, PB, [[1, 2], [2, 1]], K.w, { fill: K.w, fa: 0.08 });
        fade(ctx, p.ab, () => {
          seg(ctx, ...B(-3 * H, -3 * H), ...B(3 * H, 3 * H), K.T, { width: 5 });
          seg(ctx, ...B(-H, H), ...B(H, -H), K.T, { width: 5, dash: [6, 4] });
        });
        vec(ctx, ...B(0, 0), ...B(3 * H, 3 * H), K.T, { width: 2.2, head: 9 });
        vec(ctx, ...B(0, 0), ...B(-H, H), K.T, { width: 2.2, head: 9 });
        vec(ctx, ...B(0, 0), ...B(H, H), K.v, { width: 3.2 });
        vec(ctx, ...B(0, 0), ...B(H, -H), K.v, { width: 3.2 });
        ra(ctx, ...B(0, 0), ...B(1, 1), ...B(1, -1), K.hi, 9);
        tx(ctx, 'Te_{1} = 3e_{1}', B(3 * H, 3 * H)[0] - 10, B(3 * H, 3 * H)[1] - 2, { size: 13.5, color: K.T, align: 'right' });
        tx(ctx, 'Te_{2} = -e_{2}', B(-H, H)[0] - 6, B(-H, H)[1] - 10, { size: 13.5, color: K.T, align: 'right' });
        tx(ctx, 'e_{1}', B(H, H)[0] + 10, B(H, H)[1] + 4, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', B(H, -H)[0] + 8, B(H, -H)[1] + 6, { size: 14, color: K.v, align: 'left' });
        // eigenvalues on a number line, split into a_k and b_k
        fade(ctx, 0.3 + 0.7 * p.nl, () => {
          const X = v => 432 + 48 * v, y0 = 316;
          seg(ctx, X(-1.5), y0, X(3.5), y0, C.GREY_C, { width: 1.4 });
          [-1, 0, 1, 2, 3].forEach(v => { seg(ctx, X(v), y0 - 4, X(v), y0 + 4, C.GREY_C, { width: 1.2 }); });
          tx(ctx, '0', X(0) - 8, y0 + 12, { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
          fade(ctx, p.nl, () => {
            hbar(ctx, X(0), y0 - 10, 48 * 3, K.s, 8);
            hbar(ctx, X(0), y0 + 10, 48 * 1, K.bad, 8, 0.7);
            tx(ctx, 'a_{1} = 3', X(2.1), y0 - 24, { size: 13.5, color: K.s });
            tx(ctx, 'b_{2} = 1', X(1.1), y0 + 22, { size: 13.5, color: K.bad, align: 'left' });
          });
          dot(ctx, X(3), y0, K.e, 5); dot(ctx, X(-1), y0, K.e, 5);
          tx(ctx, 'λ_{1}', X(3) + 10, y0, { size: 14, color: K.e, align: 'left' });
          tx(ctx, 'λ_{2}', X(-1), y0 - 16, { size: 14, color: K.e });
        });
        fade(ctx, p.ab, () => {
          tx(ctx, 'A =', 376, 370, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 382, 348, [['1.5', '1.5'], ['1.5', '1.5']], { cw: 38, ch: 22, size: 14, color: () => K.T });
          tx(ctx, 'B =', 516, 370, { size: 14.5, color: K.T, align: 'right' });
          matrix(ctx, 522, 348, [['0.5', '-0.5'], ['-0.5', '0.5']], { cw: 40, ch: 22, size: 14, color: () => K.T });
          tx(ctx, 'A - B = T,   AB = BA = 0', 480, 418, { size: 13.5, color: K.hi });
          tx(ctx, 'A + B = [[2, 1], [1, 2]],  (A + B)^{2} = T^{2}', 480, 440, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'so √(T^{*}T) = A + B', 480, 462, { size: 13.5, color: K.s });
        });
      });
      // ---- 7C.16
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 646, 50, 300, 422, { title: '7C.16  T = [[1, 1], [1, 1]] and √T', color: K.U });
        PC.draw(ctx);
        const Q = (x, y) => [PC.X(x), PC.Y(y)];
        line(ctx, PC, 1, -1, K.bad, { width: 2.6 });
        line(ctx, PC, 1, 1, K.w, { width: 2.6 + 1.4 * p.rg });
        ra(ctx, ...Q(0, 0), ...Q(1, 1), ...Q(1, -1), K.hi, 10);
        tx(ctx, 'null T', ...Q(1.25, -1.8), { size: 14, color: K.bad, align: 'right' });
        tx(ctx, 'range T', ...Q(-1.55, -1.8), { size: 14, color: K.w, align: 'left' });
        vec(ctx, ...Q(0, 0), ...Q(1.5, 0.3), K.v, { width: 3 });
        tx(ctx, 'u', Q(1.5, 0.3)[0] + 8, Q(1.5, 0.3)[1] + 4, { size: 15, color: K.v, align: 'left' });
        vec(ctx, ...Q(0, 0), ...Q(1.8, 1.8), K.T, { width: 2.4, head: 9 });
        vec(ctx, ...Q(0, 0), ...Q(1.8 * H, 1.8 * H), K.w, { width: 3 });
        tx(ctx, 'Tu', Q(1.8, 1.8)[0] - 10, Q(1.8, 1.8)[1] - 2, { size: 14, color: K.T, align: 'right' });
        tx(ctx, '√Tu', Q(1.8 * H, 1.8 * H)[0] - 10, Q(1.8 * H, 1.8 * H)[1] - 4, { size: 14, color: K.w, align: 'right' });
        fade(ctx, p.nu, () => {
          vec(ctx, ...Q(0, 0), ...Q(-1.2, 1.2), K.bad, { width: 3 });
          tx(ctx, 'v', Q(-1.2, 1.2)[0] - 10, Q(-1.2, 1.2)[1] - 2, { size: 15, color: K.bad, align: 'right' });
          dot(ctx, ...Q(0, 0), K.bad, 4.5);
          tx(ctx, '√Tv = 0 ⇒ Tv = √T(√Tv) = 0', 796, 348, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'Tv = 0 ⇒ ‖√Tv‖^{2} = ⟨Tv, v⟩ = 0', 796, 370, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'u = (1.5, 0.3):  ‖√Tu‖^{2} = ⟨Tu, u⟩ = 3.24', 796, 392, { size: 13, color: K.s });
        });
        tx(ctx, '√T = [[1, 1], [1, 1]]/√2,   (√T)^{2} = T', 796, 322, { size: 13.5, color: K.T });
        fade(ctx, p.rg, () => {
          tx(ctx, 'range √T = (null √T)^{⊥}', 796, 424, { size: 13.5, color: K.w });
          tx(ctx, '= (null T)^{⊥} = range T = span((1, 1))', 796, 446, { size: 13.5, color: K.w, bold: true });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, nl: 0, ab: 0, nu: 0, rg: 0 });
    const n = F.note(s, 'Σ_{j,k} ⟨Tv_{k}, v_{j}⟩ = Σ_{j,k} ⟨√(T)v_{k}, √(T)v_{j}⟩ = ‖Σ_{k} √(T)v_{k}‖^{2} ≥ 0.');
    s.step('7C.14 Because T is positive, √(T) is self-adjoint and (√(T))<sup>2</sup> = T (7.39-7.40):', t => {
      F.say(t, n, 'Σ_{j,k} ⟨Tv_{k}, v_{j}⟩ = Σ_{j,k} ⟨√(T)v_{k}, √(T)v_{j}⟩ = ‖Σ_{k} √(T)v_{k}‖^{2} ≥ 0.');
    });
    s.step('7C.15 For self-adjoint T, pick ONB e<sub>1</sub>, …, e<sub>n</sub> with Te<sub>k</sub> = λ<sub>k</sub> e<sub>k</sub> (λ<sub>k</sub> ∈ R); set a<sub>k</sub> = max(λ<sub>k</sub>, 0) and b<sub>k</sub> = max(−λ<sub>k</sub>, 0).', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { nl: 1 }, { dur: 1 });
      F.say(t, n, 'Note λ_{k} = a_{k} − b_{k}, |λ_{k}| = √(λ_{k}^{2}) = a_{k} + b_{k}, and a_{k} * b_{k} = 0 for every k.');
    });
    s.step('7C.15 Define positive operators A e<sub>k</sub> = a<sub>k</sub> e<sub>k</sub> and B e<sub>k</sub> = b<sub>k</sub> e<sub>k</sub> (7.38c): clearly (A − B)e<sub>k</sub> = λ<sub>k</sub> e<sub>k</sub> = Te<sub>k</sub>, so T = A − B, and AB = BA = 0.', t => {
      t.to(L, { ab: 1 }, { dur: 1.2 });
      F.say(t, n, 'And T^{∗} T = T^{2} has eigs λ_{k}^{2} ≥ 0 while A + B is positive with (A + B)^{2} = T^{2}, so √(T^{∗} T) = A + B.');
    });
    s.step('7C.16 If √(T)v = 0, then Tv = √(T)(√(T)v) = 0; conversely, if Tv = 0, then ‖√(T)v‖<sup>2</sup> = ⟨Tv, v⟩ = 0.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { nu: 1 }, { dur: 1 });
      F.say(t, n, 'Hence null √(T) = null T.');
    });
    s.step('7C.16 Because both T and √(T) are self-adjoint, Theorem 7.6(b) gives range √(T) = (null √(T))<sup>⊥</sup> and range T = (null T)<sup>⊥</sup>.', t => {
      t.to(L, { rg: 1 }, { dur: 1.2 });
      F.say(t, n, 'From null √(T) = null T we immediately obtain range √(T) = (null T)^{⊥} = range T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7C.17-7C.19
  (function () {
    if (!document.getElementById('s-7c17-7c19-real-poly-sqrt-products-and-reflections')) return;
    const s = new Scene('#s-7c17-7c19-real-poly-sqrt-products-and-reflections');
    F.title(s, 'Exercises 7C.17-7C.19: √T as a real polynomial in T, when ST is positive, and square roots of I');
    const PG = plane({ x: 34, y: 80, w: 264, h: 200, xr: [-0.3, 4.8], yr: [-0.3, 2.7], equal: false, ticks: { x: [1, 2, 3, 4], y: [1, 2] } });
    const PS = plane({ x: 342, y: 76, w: 276, h: 206, xr: [-2.5, 2.5], yr: [-2.5, 2.5] });
    const PR = plane({ x: 658, y: 76, w: 276, h: 210, xr: [-1.7, 1.7], yr: [-1.7, 1.7] });
    const pl = x => 7 * x / 6 - x * x / 6;
    const L = F.layer(s, (ctx, p) => {
      // ---- 7C.17: p(x) = (7/6)x - (1/6)x^2 through (0, 0), (1, 1), (4, 2)
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 14, 50, 300, 422, { title: '7C.17  √T = p(T), eigenvalues 0, 1, 4', color: K.p });
        PG.draw(ctx);
        curve(ctx, PG, x => Math.sqrt(Math.max(0, x)), 0, 4.8, K.s, { width: 2.4 });
        curve(ctx, PG, pl, -0.3, 4.8, K.p, { width: 2.4, dash: [7, 4] });
        tx(ctx, '√x', PG.X(4.45), PG.Y(2.11) - 12, { size: 15, color: K.s });
        tx(ctx, 'p(x)', PG.X(4.5), PG.Y(1.9) + 16, { size: 14, color: K.p });
        [[0, 0], [1, 1], [4, 2]].forEach(([a, b]) => {
          seg(ctx, PG.X(a), PG.Y(0), PG.X(a), PG.Y(b), K.e, { width: 1.2, dash: [3, 3] });
          dot(ctx, PG.X(a), PG.Y(b), K.e, 5.5);
        });
        tx(ctx, 'μ_{1}', PG.X(0) + 16, PG.Y(0) - 12, { size: 14, color: K.e });
        tx(ctx, 'μ_{2}', PG.X(1) + 10, PG.Y(1) + 14, { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'μ_{3}', PG.X(4) - 10, PG.Y(2) + 18, { size: 14, color: K.e, align: 'right' });
        tx(ctx, 'p(x) = (7/6)x - (1/6)x^{2}', 164, 312, { size: 14, color: K.p });
        tx(ctx, 'p(0) = 0,  p(1) = 1,  p(4) = 2', 164, 336, { size: 14, color: K.e });
        tx(ctx, 'p(T)e_{k} = p(λ_{k})e_{k} = √λ_{k} e_{k} = √T e_{k}', 164, 370, { size: 13.5, color: C.GREY_A });
        tx(ctx, '√T = (7/6)T - (1/6)T^{2}', 164, 398, { size: 14.5, color: K.hi, bold: true });
        tx(ctx, 'a real polynomial in T', 164, 422, { size: 13.5, color: K.p });
        tx(ctx, 'here T has eigenvalues 0, 1, 4', 164, 452, { size: 13, color: C.GREY_B });
      });
      // ---- 7C.18: a non-commuting pair, then a commuting pair
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 330, 50, 300, 422, { title: '7C.18  ST positive  ⇔  ST = TS', color: K.s });
        PS.draw(ctx);
        const B = (x, y) => [PS.X(x), PS.Y(y)];
        circ(ctx, ...B(0, 0), PS.k, K.s, { dash: [5, 4], width: 1.3 });
        // S = diag(1, 4), T = [[2, 1], [1, 2]]: ST = [[2, 1], [4, 8]] has eigenvalues 5 ± √13
        fade(ctx, 1 - p.q, () => {
          const d1 = [1, 6.6056], d2 = [1, -0.6056];
          line(ctx, PS, ...d1, K.bad, { width: 2.4, dash: [7, 4] });
          line(ctx, PS, ...d2, K.bad, { width: 2.4, dash: [7, 4] });
          const a1 = Math.atan2(-d1[1], d1[0]), a2 = Math.atan2(-d2[1], d2[0]);
          arc(ctx, ...B(0, 0), 26, a1, a2, K.hi);
          tx(ctx, '112.6°', B(0, 0)[0] + 32, B(0, 0)[1] - 26, { size: 14, color: K.hi, align: 'left' });
          tx(ctx, 'E(8.61, ST)', ...B(0.62, 2.05), { size: 13.5, color: K.bad, align: 'left' });
          tx(ctx, 'E(1.39, ST)', ...B(-2.4, 1.9), { size: 13.5, color: K.bad, align: 'left' });
          tx(ctx, 'S = diag(1, 4),   T = [[2, 1], [1, 2]]', 480, 306, { size: 13.5, color: K.T });
          tx(ctx, 'ST = [[2, 1], [4, 8]]', 480, 330, { size: 13.5, color: K.T });
          tx(ctx, 'TS = [[2, 4], [1, 8]] ≠ ST', 480, 352, { size: 13.5, color: K.bad });
          tx(ctx, 'eigenvectors of ST meet at 112.6°, not 90°:', 480, 384, { size: 13, color: C.GREY_A });
          tx(ctx, 'ST ≠ (ST)^{*} = TS, so ST is not positive', 480, 406, { size: 13.5, color: K.bad, bold: true });
          tx(ctx, 'contrapositive of (⇒)', 480, 440, { size: 13, color: C.GREY_B });
        });
        // S = [[1.5, 0.5], [0.5, 1.5]], T = [[1.25, 0.25], [0.25, 1.25]]: ST = TS = [[2, 1], [1, 2]]
        fade(ctx, p.q, () => {
          line(ctx, PS, 1, 1, K.U, { width: 2.2 });
          line(ctx, PS, 1, -1, K.U, { width: 2.2 });
          ra(ctx, ...B(0, 0), ...B(1, 1), ...B(1, -1), K.hi, 9);
          ell(ctx, PS, [[2, 1], [1, 2]], K.w, { fill: K.w, fa: 0.08 });
          ell(ctx, PS, [[(S3 + 1) / 2, (S3 - 1) / 2], [(S3 - 1) / 2, (S3 + 1) / 2]], K.T, { dash: [6, 4], width: 2 });
          tx(ctx, 'ST(circle)', ...B(-2.4, 2.15), { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, 'R(circle)', ...B(0.95, -1.75), { size: 13.5, color: K.T, align: 'left' });
          dot(ctx, ...B(3 * H, 3 * H), K.e, 4.5);
          tx(ctx, '3', B(3 * H, 3 * H)[0] + 9, B(3 * H, 3 * H)[1] + 4, { size: 14, color: K.e, align: 'left' });
          tx(ctx, 'S: 2 on (1, 1), 1 on (1, -1)', 480, 306, { size: 13.5, color: K.T });
          tx(ctx, 'T: 1.5 on (1, 1), 1 on (1, -1)', 480, 328, { size: 13.5, color: K.T });
          tx(ctx, 'ST = TS = [[2, 1], [1, 2]], eigenvalues 3, 1', 480, 356, { size: 13.5, color: K.w });
          tx(ctx, 'R = √S√T = [[1.37, 0.37], [0.37, 1.37]]', 480, 388, { size: 13.5, color: K.T });
          tx(ctx, 'R = R^{*},  R^{2} = ST', 480, 410, { size: 13.5, color: K.T });
          tx(ctx, 'ST = R^{*}R is positive', 480, 440, { size: 14, color: K.s, bold: true });
        });
      });
      // ---- 7C.19: R_theta is the reflection in the line at angle theta/2
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 646, 50, 300, 422, { title: '7C.19  reflections R_{θ} with R_{θ}^{2} = I', color: K.v });
        PR.draw(ctx);
        const Q = (x, y) => [PR.X(x), PR.Y(y)];
        fade(ctx, p.tw, () => {
          [0, 1, 2, 3].forEach(i => line(ctx, PR, Math.cos(i * PI / 4), Math.sin(i * PI / 4), C.GREY_C, { width: 1.2, dash: [3, 4] }));
        });
        circ(ctx, ...Q(0, 0), PR.k, K.s, { dash: [5, 4], width: 1.3 });
        const c = Math.cos(PI / 6), sn = Math.sin(PI / 6);
        line(ctx, PR, c, sn, K.U, { width: 2.8 });
        line(ctx, PR, -sn, c, K.U, { width: 2, dash: [7, 5] });
        ra(ctx, ...Q(0, 0), ...Q(c, sn), ...Q(-sn, c), K.hi, 9);
        tx(ctx, 'E(1, R_{θ})', ...Q(-0.15, -1.05), { size: 13.5, color: K.U, align: 'right' });
        tx(ctx, 'E(-1, R_{θ})', ...Q(1.0, -1.3), { size: 13.5, color: K.U, align: 'left' });
        const v = [0.2, 1.1], Rv = [0.5 * v[0] + S3 / 2 * v[1], S3 / 2 * v[0] - 0.5 * v[1]];
        seg(ctx, ...Q(...v), ...Q(...Rv), C.GREY_B, { width: 1.3, dash: [4, 4] });
        vec(ctx, ...Q(0, 0), ...Q(...v), K.v, { width: 3 });
        vec(ctx, ...Q(0, 0), ...Q(...Rv), K.w, { width: 3 });
        tx(ctx, 'v', Q(...v)[0] + 8, Q(...v)[1] - 4, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'R_{θ}v', Q(...Rv)[0] + 2, Q(...Rv)[1] + 16, { size: 14, color: K.w });
        fade(ctx, p.tw, () => {
          F.bow(ctx, Q(...Rv)[0] + 6, Q(...Rv)[1] - 8, Q(...v)[0] + 8, Q(...v)[1] + 2, K.T, { bend: 46, width: 1.8, head: 8 });
          tx(ctx, 'R_{θ}^{2}v = v', Q(0.55, 1.5)[0], Q(0.55, 1.5)[1], { size: 13.5, color: K.T, align: 'left' });
        });
        tx(ctx, 'R_{π/3} =', 744, 324, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 752, 302, [['1/2', '√3/2'], ['√3/2', '-1/2']], { cw: 48, ch: 22, size: 14, color: () => K.T });
        tx(ctx, 'θ = π/3: mirror at θ/2 = 30°', 796, 368, { size: 13.5, color: K.U });
        tx(ctx, 'real symmetric, so R_{θ} = R_{θ}^{*}', 796, 390, { size: 13.5, color: C.GREY_A });
        fade(ctx, p.tw, () => {
          tx(ctx, 'R_{θ}^{2} = I: reflecting twice gives v', 796, 418, { size: 13.5, color: K.T, bold: true });
          tx(ctx, 'grey: mirrors for θ = 0, π/2, π, 3π/2', 796, 440, { size: 13, color: C.GREY_B });
          tx(ctx, 'one square root of I for each θ', 796, 460, { size: 13, color: K.hi });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, q: 0, tw: 0 });
    const n = F.note(s, 'Let μ_{1}, …, μ_{m} in [0, ∞) be the distinct eigenvalues; the real Lagrange p with p(μ_{j}) = √(μ_{j}) has p(T) = √(T).');
    s.step('7C.17 Pick ONB e<sub>1</sub>, …, e<sub>n</sub> with Te<sub>k</sub> = λ<sub>k</sub> e<sub>k</sub> (λ<sub>k</sub> ≥ 0, 7.38c), so √(T)e<sub>k</sub> = √(λ<sub>k</sub>)e<sub>k</sub>.', t => {
      F.say(t, n, 'Let μ_{1}, …, μ_{m} in [0, ∞) be the distinct eigenvalues; the real Lagrange p with p(μ_{j}) = √(μ_{j}) has p(T) = √(T).');
    });
    s.step('7C.18 (⇒): If ST is positive, then ST is self-adjoint by Definition 7.34; since S and T are self-adjoint, ST = (ST)<sup>∗</sup> = T<sup>∗</sup> S<sup>∗</sup> = TS.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      F.say(t, n, '7C.18 (⇐): Suppose positive S and T commute (ST = TS); by Ex 7C.17, √(S) = p(S) and √(T) = q(T).');
    });
    s.step('7C.18 Because ST = TS, every polynomial in S commutes with every polynomial in T, so √(S) and √(T) commute; set R = √(S) √(T).', t => {
      t.to(L, { q: 1 }, { dur: 1.4 });
      F.say(t, n, 'Hence R^{∗} = (√(T))^{∗} (√(S))^{∗} = √(T) √(S) = R (self-adjoint), and ST = R^{2} = R^{∗} R is positive.');
    });
    s.step('7C.19 For every θ in [0, 2π), let R<sub>θ</sub> ∈ L(F<sup>2</sup>) have standard-basis matrix [[cos θ, sin θ], [sin θ, −cos θ]].', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.9 });
      F.say(t, n, 'Real symmetric ⇒ R_{θ}^{∗} = R_{θ} (self-adjoint) by Theorem 7.9.');
    });
    s.step('7C.19 Check R<sub>θ</sub><sup>2</sup> = [[cos<sup>2</sup> t + sin<sup>2</sup> t, cos t sin t − sin t cos t], [sin t cos t − cos t sin t, sin<sup>2</sup> t + cos<sup>2</sup> t]] = I.', t => {
      t.to(L, { tw: 1 }, { dur: 1.3 });
      F.say(t, n, 'And (cos t_{1}, sin t_{1}) = (cos t_{2}, sin t_{2}) on [0, 2π) ⇔ t_{1} = t_{2}, so the R_{θ} are all distinct.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7C.20-7C.21
  (function () {
    if (!document.getElementById('s-7c20-7c21-gram-matrices-and-hilbert-positivity')) return;
    const s = new Scene('#s-7c20-7c21-gram-matrices-and-hilbert-positivity');
    F.title(s, 'Exercises 7C.20-7C.21: positive operators as Gram matrices, and the Hilbert matrix');
    const PG = plane({ x: 26, y: 78, w: 276, h: 206, xr: [-0.55, 2.0], yr: [-0.4, 1.75] });
    const PW = plane({ x: 352, y: 84, w: 258, h: 206, xr: [-0.06, 1.06], yr: [-1.6, 2.4], equal: false, ticks: { x: [1], y: [-1, 1, 2] } });
    const fl = [x => 1, x => S3 * (2 * x - 1), x => Math.sqrt(5) * (6 * x * x - 6 * x + 1)];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7C.20: v_k = √T e_k for T = [[2, 1], [1, 2]], then a rotated pair with the same inner products
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 14, 50, 300, 422, { title: '7C.20  Gram vectors of T = [[2, 1], [1, 2]]', color: K.v });
        PG.draw(ctx);
        const A = (x, y) => [PG.X(x), PG.Y(y)];
        const th = -PI / 12 * p.rot, r2 = Math.SQRT2;
        const a1 = PI / 12 + th, a2 = 5 * PI / 12 + th;
        const v1 = [r2 * Math.cos(a1), r2 * Math.sin(a1)], v2 = [r2 * Math.cos(a2), r2 * Math.sin(a2)];
        poly(ctx, [A(0, 0), A(...v1), A(v1[0] + v2[0], v1[1] + v2[1]), A(...v2)], K.w, { fa: 0.1, width: 1 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 2.4 });
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 2.4 });
        tx(ctx, 'e_{1}', A(1, 0)[0] - 4, A(1, 0)[1] + 14, { size: 14, color: K.v });
        tx(ctx, 'e_{2}', A(0, 1)[0] - 8, A(0, 1)[1] + 2, { size: 14, color: K.v, align: 'right' });
        vec(ctx, ...A(0, 0), ...A(...v1), K.w, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(...v2), K.w, { width: 3.2 });
        arc(ctx, ...A(0, 0), 30, -a1, -a2, K.hi);
        tx(ctx, '60°', A(0, 0)[0] + 38 * Math.cos(-(a1 + a2) / 2), A(0, 0)[1] + 38 * Math.sin(-(a1 + a2) / 2), { size: 13.5, color: K.hi });
        tx(ctx, 'v_{1}', A(...v1)[0] + 8, A(...v1)[1] + 2, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'v_{2}', A(...v2)[0] + 8, A(...v2)[1] - 2, { size: 15, color: K.w, align: 'left' });
        fade(ctx, 1 - p.rot, () => {
          tx(ctx, 'v_{k} = √T e_{k}:', 164, 304, { size: 13.5, color: K.w });
          tx(ctx, 'v_{1} = (1.37, 0.37),  v_{2} = (0.37, 1.37)', 164, 326, { size: 13.5, color: K.w });
        });
        fade(ctx, p.rot, () => {
          tx(ctx, 'any vectors with these inner products, R e_{k} = v_{k}:', 164, 304, { size: 13, color: K.T });
          tx(ctx, 'v_{1} = (1.41, 0),  v_{2} = (0.71, 1.22)', 164, 326, { size: 13.5, color: K.w });
        });
        tx(ctx, '[⟨v_{k}, v_{j}⟩] =', 112, 372, { size: 14, color: K.s, align: 'right' });
        matrix(ctx, 118, 350, [['2', '1'], ['1', '2']], { cw: 32, ch: 22, size: 14.5, color: () => K.s });
        tx(ctx, '= M(T)', 190, 372, { size: 14, color: K.T, align: 'left' });
        tx(ctx, '‖v_{k}‖^{2} = 2,  ⟨v_{1}, v_{2}⟩ = 1,  angle 60°', 164, 418, { size: 13.5, color: C.GREY_A });
        fade(ctx, p.rot, () => {
          tx(ctx, '⟨R^{*}Re_{k}, e_{j}⟩ = ⟨v_{k}, v_{j}⟩:  T = R^{*}R ≥ 0', 164, 446, { size: 13.5, color: K.hi, bold: true });
        });
      });
      // ---- 7C.21: W = P_2(R) with the integral inner product on [0, 1]
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 330, 50, 300, 422, { title: '7C.21  W = P_{2}(R),  ⟨p, q⟩ = ∫_{0}^{1} pq', color: K.p });
        PW.draw(ctx);
        fade(ctx, p.hi, () => {
          area(ctx, PW, x => x * x * x, 0, 1, K.s, 0.35);
          curve(ctx, PW, x => x * x * x, 0, 1, K.s, { width: 2 });
          seg(ctx, PW.X(0.86), PW.Y(0.2), PW.X(0.8), PW.Y(-0.22), K.s, { width: 1 });
          tx(ctx, 'x · x^{2}', PW.X(0.76), PW.Y(-0.36), { size: 13.5, color: K.s });
        });
        fade(ctx, p.onb, () => {
          curve(ctx, PW, fl[1], 0, 1, K.v, { width: 2, dash: [6, 4] });
          curve(ctx, PW, fl[2], 0, 1, K.v, { width: 2, dash: [6, 4] });
          tx(ctx, 'f_{2}', PW.X(0.12), PW.Y(fl[1](0.12)) + 4, { size: 14, color: K.v, align: 'right' });
          tx(ctx, 'f_{3}', PW.X(0.07) + 6, PW.Y(fl[2](0.07)), { size: 14, color: K.v, align: 'left' });
        });
        curve(ctx, PW, x => 1, 0, 1, K.p, { width: 2.6 });
        curve(ctx, PW, x => x, 0, 1, K.p, { width: 2.6 });
        curve(ctx, PW, x => x * x, 0, 1, K.p, { width: 2.6 });
        tx(ctx, '1 = f_{1}', PW.X(0.3), PW.Y(1) - 12, { size: 14, color: K.p });
        tx(ctx, 'x', PW.X(0.5) - 8, PW.Y(0.5) - 6, { size: 14.5, color: K.p, align: 'right' });
        tx(ctx, 'x^{2}', PW.X(0.62) + 6, PW.Y(0.384) + 12, { size: 14.5, color: K.p, align: 'left' });
        fade(ctx, p.onb, () => {
          tx(ctx, 'f_{2} = √3(2x - 1),  f_{3} = √5(6x^{2} - 6x + 1)', 480, 318, { size: 13.5, color: K.v });
          tx(ctx, 'f_{1}, f_{2}, f_{3} is an ONB of W', 480, 340, { size: 13.5, color: K.v });
          tx(ctx, 'Φ(f_{m}) = e_{m}: an isometry W → V', 480, 362, { size: 13.5, color: K.T });
        });
        fade(ctx, p.hi, () => {
          tx(ctx, 'v_{k} = Φ(x^{k-1}):  v_{1}, v_{2}, v_{3} = Φ(1), Φ(x), Φ(x^{2})', 480, 398, { size: 13, color: K.w });
          tx(ctx, '⟨v_{3}, v_{2}⟩ = ∫_{0}^{1} x^{2} · x dx = 1/4 (shaded area)', 480, 422, { size: 13, color: K.s });
        });
        tx(ctx, 'monomials 1, x, x^{2} in orange', 480, 452, { size: 13, color: C.GREY_B });
      });
      // ---- 7C.21: the 3 x 3 Hilbert matrix
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 646, 50, 300, 422, { title: '7C.21  the Hilbert matrix, n = 3', color: K.T });
        const mx = 744, my = 90, cw = 58, ch = 36;
        tx(ctx, 'M(T) =', mx - 8, my + 54, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, mx, my, [['1', '1/2', '1/3'], ['1/2', '1/3', '1/4'], ['1/3', '1/4', '1/5']], {
          cw, ch, size: 15.5,
          color: (r, c) => ((r === 1 && c === 2) || (r === 2 && c === 1)) && p.hi > 0.5 ? K.hi : C.WHITE
        });
        fade(ctx, p.hi, () => {
          box(ctx, mx + 2 * cw + 2, my + ch + 2, cw - 4, ch - 4, K.hi);
          box(ctx, mx + cw + 2, my + 2 * ch + 2, cw - 4, ch - 4, K.hi);
        });
        tx(ctx, 'row j, column k:  1/(j + k - 1)', 796, 222, { size: 13.5, color: C.GREY_A });
        tx(ctx, '= ∫_{0}^{1} x^{k-1}x^{j-1} dx = ⟨v_{k}, v_{j}⟩', 796, 244, { size: 13.5, color: K.s });
        fade(ctx, 0.25 + 0.75 * p.inv, () => {
          tx(ctx, 'eigenvalues of M(T), all > 0:', 796, 284, { size: 13.5, color: K.e });
          const ev = [1.4083, 0.1223, 0.0027], lab = ['1.408', '0.122', '0.0027'];
          ev.forEach((e, i) => {
            const y = 310 + i * 26;
            hbar(ctx, 690, y, Math.max(2, 120 * e), K.e, 14, 0.8);
            tx(ctx, lab[i], 690 + Math.max(2, 120 * e) + 8, y, { size: 13.5, font: 'sans', color: K.e, align: 'left' });
          });
        });
        fade(ctx, p.inv, () => {
          tx(ctx, 'det M(T) = 1/2160 ≠ 0', 796, 396, { size: 13.5, color: K.s });
          tx(ctx, '1, x, x^{2} a basis ⇒ R invertible', 796, 420, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'T = R^{*}R: positive and invertible', 796, 446, { size: 14, color: K.hi, bold: true });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, rot: 0, onb: 0, hi: 0, inv: 0 });
    const n = F.note(s, '⟨v_{k}, v_{j}⟩ = ⟨√(T)e_{k}, √(T)e_{j}⟩ = ⟨(√(T))^{2} e_{k}, e_{j}⟩ = ⟨Te_{k}, e_{j}⟩.');
    s.step('7C.20 (⇒): If T is positive, set v<sub>k</sub> = √(T) e<sub>k</sub> for k = 1, …, n; since (√(T))<sup>∗</sup> = √(T), the inner products match:', t => {
      F.say(t, n, '⟨v_{k}, v_{j}⟩ = ⟨√(T)e_{k}, √(T)e_{j}⟩ = ⟨(√(T))^{2} e_{k}, e_{j}⟩ = ⟨Te_{k}, e_{j}⟩.');
    });
    s.step('7C.20 (⇐): Suppose v<sub>1</sub>, …, v<sub>n</sub> ∈ V satisfy ⟨Te<sub>k</sub>, e<sub>j</sub>⟩ = ⟨v<sub>k</sub>, v<sub>j</sub>⟩; define R ∈ L(V) by Re<sub>k</sub> = v<sub>k</sub> (3.4).', t => {
      t.to(L, { rot: 1 }, { dur: 1.6 });
      F.say(t, n, 'For all j, k, ⟨(R^{∗} R)e_{k}, e_{j}⟩ = ⟨Re_{k}, Re_{j}⟩ = ⟨v_{k}, v_{j}⟩ = ⟨Te_{k}, e_{j}⟩, so T = R^{∗} R is positive.');
    });
    s.step('7C.21 Equip W = P<sub>n−1</sub>(F) (dim W = n = dim V) with ⟨p, q⟩<sub>W</sub> = ∫<sub>0</sub><sup>1</sup> p(x) conj(q(x)) dx, and let f<sub>1</sub>, …, f<sub>n</sub> be an ONB of W.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { onb: 1 }, { dur: 1.1 });
      F.say(t, n, 'Define linear map Φ : W → V by Φ(f_{m}) = e_{m} (an isomorphism that preserves inner products).');
    });
    s.step('7C.21 Set v<sub>k</sub> = Φ(x<sup>k−1</sup>) in V for k = 1, …, n:', t => {
      t.to(L, { eC: 1, hi: 1 }, { dur: 1.2 });
      F.say(t, n, '⟨v_{k}, v_{j}⟩_{V} = ⟨x^{k−1}, x^{j−1}⟩_{W} = ∫_{0}^{1} x^{j+k−2} dx = 1 / (j + k − 1) = ⟨Te_{k}, e_{j}⟩.');
    });
    s.step('7C.21 Because 1, x, …, x<sup>n−1</sup> is a basis of P<sub>n−1</sub>(F) and Φ is an isomorphism, v<sub>1</sub>, …, v<sub>n</sub> is a basis of V.', t => {
      t.to(L, { eB: 0, inv: 1 }, { dur: 1.2 });
      F.say(t, n, 'Hence R (mapping basis e_{1}, …, e_{n} to basis v_{1}, …, v_{n}) is invertible, so R^{∗} is too and T = R^{∗} R is invertible.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7C.22-7C.23
  (function () {
    if (!document.getElementById('s-7c22-7c23-norm-maximizer-and-all-inner-products')) return;
    const s = new Scene('#s-7c22-7c23-norm-maximizer-and-all-inner-products');
    F.title(s, 'Exercises 7C.22-7C.23: the unit vector that maximizes ‖Tv‖, and every inner product as ⟨Tu, v⟩');
    // T = 3 e1 e1^* + 1 e2 e2^* with e1 = (cos 30°, sin 30°): T = [[2.5, 0.866], [0.866, 1.5]].
    const E1 = PI / 6, c0 = Math.cos(E1), s0 = Math.sin(E1);
    const TM = [[3 * c0 * c0 + s0 * s0, 2 * c0 * s0], [2 * c0 * s0, 3 * s0 * s0 + c0 * c0]];
    const PT = plane({ x: 26, y: 78, w: 250, h: 204, xr: [-2.9, 2.9], yr: [-2.3, 2.3] });
    const PQ = plane({ x: 300, y: 104, w: 160, h: 160, xr: [0, PI], yr: [0, 10], equal: false, ticks: { y: [1, 9] } });
    const g = t => 9 * Math.cos(t - E1) ** 2 + Math.sin(t - E1) ** 2;
    const mini = [0, 1, 2].map(i => plane({ x: 504 + i * 148, y: 82, w: 136, h: 136, xr: [-1.6, 1.6], yr: [-1.6, 1.6], step: 2 }));
    const PZ = plane({ x: 500, y: 294, w: 180, h: 172, xr: [-1.7, 1.7], yr: [-1.7, 1.7] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7C.22
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 14, 50, 462, 422, { title: '7C.22  maximize ‖Tv‖ over ‖v‖ = 1:  λ_{1} = 3, λ_{2} = 1', color: K.e });
        PT.draw(ctx);
        const A = (x, y) => [PT.X(x), PT.Y(y)];
        line(ctx, PT, c0, s0, K.U, { width: 1.6 });
        line(ctx, PT, -s0, c0, K.U, { width: 1.6 });
        circ(ctx, ...A(0, 0), PT.k, K.s, { dash: [5, 4], width: 1.3 });
        ell(ctx, PT, TM, K.w, { fill: K.w, fa: 0.08 });
        tx(ctx, 'T(unit circle)', ...A(-2.85, 2.05), { size: 13.5, color: K.w, align: 'left' });
        vec(ctx, ...A(0, 0), ...A(3 * c0, 3 * s0), K.T, { width: 2, head: 8 });
        fade(ctx, clamp((p.ang - E1) / 0.3), () => tx(ctx, '3e_{1}', A(3 * c0, 3 * s0)[0] - 4, A(3 * c0, 3 * s0)[1] - 14, { size: 14, color: K.T }));
        vec(ctx, ...A(0, 0), ...A(c0, s0), K.v, { width: 2.4, head: 8 });
        vec(ctx, ...A(0, 0), ...A(-s0, c0), K.v, { width: 2.4, head: 8 });
        tx(ctx, 'e_{1}', A(c0, s0)[0] + 4, A(c0, s0)[1] + 14, { size: 14, color: K.v });
        tx(ctx, 'e_{2}', A(-s0, c0)[0] - 8, A(-s0, c0)[1] + 2, { size: 14, color: K.v, align: 'right' });
        const t = p.ang, v = [Math.cos(t), Math.sin(t)], Tv = [TM[0][0] * v[0] + TM[0][1] * v[1], TM[1][0] * v[0] + TM[1][1] * v[1]];
        vec(ctx, ...A(0, 0), ...A(...Tv), K.T, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(...v), K.hi, { width: 3 });
        tx(ctx, p.ang < E1 + 0.05 ? 'u' : 'v', A(...v)[0] - 6, A(...v)[1] - 10, { size: 15, color: K.hi, align: 'right' });
        if (p.ang < E1 + 0.05) tx(ctx, 'Tu = 3e_{1}', A(...Tv)[0] - 14, A(...Tv)[1] - 12, { size: 14, color: K.T, align: 'right' });
        else tx(ctx, 'Tv', A(...Tv)[0] + 8, A(...Tv)[1] - 4, { size: 14, color: K.T, align: 'left' });
        // graph of ||T(cos t, sin t)||^2
        PQ.draw(ctx);
        seg(ctx, PQ.X(0), PQ.Y(9), PQ.X(PI), PQ.Y(9), K.e, { width: 1.2, dash: [4, 4] });
        curve(ctx, PQ, g, 0, PI, K.s, { width: 2.2 });
        dot(ctx, PQ.X(t), PQ.Y(g(t)), K.hi, 5.5);
        tx(ctx, '‖T(cos t, sin t)‖^{2}', 380, 92, { size: 13.5, color: K.s });
        tx(ctx, 't', PQ.X(PI) - 2, PQ.Y(0) + 14, { size: 14, color: C.GREY_B, align: 'right' });
        tx(ctx, 'max 9 at t = 30° (v = e_{1})', 380, 282, { size: 13, color: K.e });
        // decomposition of ||Tv||^2
        const c1 = Math.cos(t - E1) ** 2, c2 = Math.sin(t - E1) ** 2;
        fade(ctx, 0.3 + 0.7 * p.dec, () => {
          tx(ctx, `|⟨v, e_{1}⟩|^{2} = ${f2(c1)},   |⟨v, e_{2}⟩|^{2} = ${f2(c2)}`, 245, 312, { size: 13.5, color: K.v });
          const x0 = 112, k = 34;
          tx(ctx, '‖Tv‖^{2}', x0 - 8, 340, { size: 14, color: K.s, align: 'right' });
          hbar(ctx, x0, 340, 9 * c1 * k, K.s, 16);
          hbar(ctx, x0 + 9 * c1 * k, 340, 1 * c2 * k, K.w, 16);
          box(ctx, x0, 331, 9 * k, 18, K.e, { width: 1.4, dash: [4, 3] });
          tx(ctx, '9 = λ_{1}^{2}', x0 + 9 * k + 8, 340, { size: 13.5, color: K.e, align: 'left' });
          tx(ctx, `= 9 · ${f2(c1)} + 1 · ${f2(c2)} = ${f2(9 * c1 + c2)} ≤ 9 (|⟨v, e_{1}⟩|^{2} + |⟨v, e_{2}⟩|^{2}) = 9`, 245, 368, { size: 13, color: C.GREY_A });
        });
        fade(ctx, p.fin, () => {
          tx(ctx, '(9 - 1)|⟨u, e_{2}⟩|^{2} = 0 forces ⟨u, e_{2}⟩ = 0', 245, 400, { size: 13.5, color: K.bad });
          tx(ctx, 'u = e_{1}:  Tu = 3u,  ‖Tu‖ = 3 = λ_{1}', 245, 424, { size: 14, color: K.hi, bold: true });
        });
        tx(ctx, 'T = 3 on e_{1} = (cos 30°, sin 30°),  1 on e_{2}', 245, 454, { size: 13, color: C.GREY_B });
      });
      // ---- 7C.23
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 488, 50, 458, 422, { title: '7C.23  ⟨u, v⟩_{T} = ⟨Tu, v⟩: level curves ⟨Tu, u⟩ = 1', color: K.T });
        const labs = [['T = [[2, 1], [1, 2]]', 'eigenvalues 3, 1', 'ellipse: inner product', K.s],
          ['T = diag(1, -1)', 'eigenvalues 1, -1', '⟨Te_{2}, e_{2}⟩ = -1 < 0', K.bad],
          ['T = diag(1, 0)', 'eigenvalues 1, 0', '⟨Te_{2}, e_{2}⟩ = 0, e_{2} ≠ 0', K.bad]];
        mini.forEach((P, i) => {
          P.draw(ctx);
          ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.strokeRect(P.x, P.y, P.w, P.h); ctx.restore();
          if (i === 0) ell(ctx, P, [[H / S3, H], [H / S3, -H]], K.s, { fill: K.s, fa: 0.12 });
          if (i === 1) {
            [-1, 1].forEach(sg => curve(ctx, { ...P, X: u => P.X(sg * Math.cosh(u)), Y: u => P.Y(Math.sinh(u)) }, u => u, -1.3, 1.3, K.bad, { width: 2.2 }));
          }
          if (i === 2) {
            clipP(ctx, P, () => {
              seg(ctx, P.X(-1), P.y, P.X(-1), P.y + P.h, K.bad, { width: 2.2 });
              seg(ctx, P.X(1), P.y, P.X(1), P.y + P.h, K.bad, { width: 2.2 });
            });
          }
          tx(ctx, labs[i][0], P.x + P.w / 2, 234, { size: 13, color: K.T });
          tx(ctx, labs[i][1], P.x + P.w / 2, 252, { size: 13, color: K.e });
          tx(ctx, labs[i][2], P.x + P.w / 2, 270, { size: 13, color: labs[i][3] });
        });
        const Z = (x, y) => [PZ.X(x), PZ.Y(y)];
        fade(ctx, 0.3 + 0.7 * p.rz, () => {
          PZ.draw(ctx);
          ell(ctx, PZ, [[H / S3, H], [H / S3, -H]], K.s, { fill: K.s, fa: 0.12 });
          tx(ctx, 'green: unit sphere of [·, ·]', 812, 410, { size: 13.5, color: K.s });
        });
        fade(ctx, p.rz, () => {
          // tangent line {v : 2v_1 + v_2 = √2} through u = (1/√2, 0), perpendicular to Tu = (√2, 1/√2)
          clipP(ctx, PZ, () => seg(ctx, ...Z(H - 2, 4), ...Z(H + 2, -4), K.hi, { width: 1.8, dash: [6, 4] }));
          vec(ctx, ...Z(0, 0), ...Z(2 * H, H), K.T, { width: 2.8 });
          vec(ctx, ...Z(0, 0), ...Z(H, 0), K.v, { width: 3 });
          const m = 0.2828;
          ra(ctx, ...Z(2 * m, m), ...Z(0, 0), ...Z(H + 1, -2), K.hi, 8);
          tx(ctx, 'u', Z(H, 0)[0] + 2, Z(H, 0)[1] + 16, { size: 15, color: K.v });
          tx(ctx, 'w_{u} = Tu', Z(2 * H, H)[0] - 6, Z(2 * H, H)[1] - 12, { size: 14, color: K.T });
          tx(ctx, '[u, v] = 1', ...Z(0.12, 1.45), { size: 13.5, color: K.hi, align: 'left' });
          tx(ctx, '[u, v] = 2u_{1}v_{1} + u_{1}v_{2} + u_{2}v_{1} + 2u_{2}v_{2}', 812, 300, { size: 13, color: K.s });
          tx(ctx, 'Riesz:  [u, v] = conj([v, u]) = ⟨w_{u}, v⟩', 812, 330, { size: 13.5, color: K.phi });
          tx(ctx, 'w_{u} = Tu with T = [[2, 1], [1, 2]]', 812, 356, { size: 13.5, color: K.T });
          tx(ctx, 'u = (0.71, 0):  w_{u} = (1.41, 0.71)', 812, 382, { size: 13.5, color: K.T });
          tx(ctx, 'tangent {v : [u, v] = 1} ⊥ w_{u}', 812, 434, { size: 13.5, color: K.hi });
          tx(ctx, 'T positive and invertible', 812, 458, { size: 13.5, color: K.hi, bold: true });
        });
      });
    }, { eA: 1, eB: 0, ang: 75 * PI / 180, dec: 0, fin: 0, rz: 0 });
    const n = F.note(s, 'Since ‖e_{1}‖ = 1 and ‖Tu‖ ≥ ‖Tv‖ for all unit v, we have ‖Tu‖ ≥ ‖Te_{1}‖ = λ_{1}.');
    s.step('7C.22 Pick ONB e<sub>1</sub>, …, e<sub>n</sub> of eigenvectors of positive T with λ<sub>1</sub> ≥ λ<sub>2</sub> ≥ ⋯ ≥ λ<sub>n</sub> ≥ 0.', t => {
      F.say(t, n, 'Since ‖e_{1}‖ = 1 and ‖Tu‖ ≥ ‖Tv‖ for all unit v, we have ‖Tu‖ ≥ ‖Te_{1}‖ = λ_{1}.');
    });
    s.step('7C.22 Expand u = Σ<sub>k=1</sub><sup>n</sup> ⟨u, e<sub>k</sub>⟩ e<sub>k</sub> (with sum |⟨u, e<sub>k</sub>⟩|<sup>2</sup> = ‖u‖<sup>2</sup> = 1):', t => {
      t.to(L, { dec: 1 }, { dur: 1 });
      F.say(t, n, 'λ_{1}^{2} ≤ ‖Tu‖^{2} = Σ_{k=1}^{n} λ_{k}^{2} |⟨u, e_{k}⟩|^{2} ≤ Σ_{k=1}^{n} λ_{1}^{2} |⟨u, e_{k}⟩|^{2} = λ_{1}^{2}.');
    });
    s.step('7C.22 Since λ<sub>1</sub> ≥ λ<sub>k</sub> ≥ 0, λ<sub>1</sub><sup>2</sup> − λ<sub>k</sub><sup>2</sup> &gt; 0 whenever λ<sub>k</sub> ≠ λ<sub>1</sub>, forcing ⟨u, e<sub>k</sub>⟩ = 0 for every such k.', t => {
      t.to(L, { ang: E1 }, { dur: 2 });
      t.then(0);
      t.to(L, { fin: 1 }, { dur: 0.8 });
      F.say(t, n, 'Hence u = Σ_{k : λk = λ1} ⟨u, e_{k}⟩ e_{k}, giving Tu = λ_{1} u (and u ≠ 0 since ‖u‖ = 1).');
    });
    s.step('7C.23(a) ⟨u, v⟩<sub>T</sub> = ⟨Tu, v⟩ is always linear in slot 1; conjugate symmetry ⟨Tu, v⟩ = conj(⟨Tv, u⟩) = ⟨u, Tv⟩ for all u, v holds ⇔ T = T<sup>∗</sup>.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      F.say(t, n, 'With T = T^{∗}, positivity ⟨Tu, u⟩ ≥ 0 holds ⇔ T is positive, and definiteness then holds ⇔ null T = {0}.');
    });
    s.step('7C.23(b) Given any inner product [., .] on V and fixed u ∈ V, φ<sub>u</sub>(v) = [v, u] is linear in v, so the Riesz Representation Theorem gives w<sub>u</sub> ∈ V with [v, u] = ⟨v, w<sub>u</sub>⟩ for all v.', t => {
      t.to(L, { rz: 1 }, { dur: 1.3 });
      F.say(t, n, 'Taking conjugates gives [u, v] = conj([v, u]) = ⟨w_{u}, v⟩; setting Tu = w_{u} gives linear T with [u, v] = ⟨Tu, v⟩.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7C.24-7C.25
  (function () {
    if (!document.getElementById('s-7c24-7c25-null-sum-intersection-and-neg-laplacian')) return;
    const s = new Scene('#s-7c24-7c25-null-sum-intersection-and-neg-laplacian');
    F.title(s, "Exercises 7C.24-7C.25: null(S + T) = null S ∩ null T, and -f'' is a positive operator");
    // S = diag(0, 0, 1), T = orthogonal projection onto (1, 0, 1)/√2; null(S + T) = span(e_2).
    const O = [222, 232], k3 = 80;
    const pr = (x, y, z) => [O[0] + k3 * (y - 0.5 * x), O[1] - k3 * (z - 0.38 * x)];
    // f = sin x + 0.5 cos 2x on [-π, π]
    const f = x => Math.sin(x) + 0.5 * Math.cos(2 * x), fp = x => Math.cos(x) - Math.sin(2 * x), mfpp = x => Math.sin(x) + 2 * Math.cos(2 * x);
    const PF = plane({ x: 506, y: 84, w: 424, h: 196, xr: [-PI, PI], yr: [-3.3, 4.1], equal: false, ticks: { y: [-2, 2] } });
    const PD = plane({ x: 506, y: 306, w: 424, h: 92, xr: [-PI, PI], yr: [0, 3.3], equal: false, ticks: { y: [3] } });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7C.24
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 14, 50, 462, 422, { title: '7C.24  S = diag(0, 0, 1),  T = projection onto (1, 0, 1)/√2', color: K.U });
        const P3 = (x, y, z) => pr(x, y, z);
        poly(ctx, [P3(1.3, -1.5, 0), P3(1.3, 1.5, 0), P3(-1.3, 1.5, 0), P3(-1.3, -1.5, 0)], K.U, { fa: 0.1, width: 1.4 });
        poly(ctx, [P3(1, -1.5, -1), P3(1, 1.5, -1), P3(-1, 1.5, 1), P3(-1, -1.5, 1)], K.v, { fa: 0.08, width: 1.4, dash: [5, 4] });
        seg(ctx, ...P3(0, 0, 0), ...P3(1.7, 0, 0), C.GREY_C, { width: 1.2 });
        seg(ctx, ...P3(0, 0, 0), ...P3(0, 0, 1.4), C.GREY_C, { width: 1.2 });
        tx(ctx, 'x_{1}', P3(1.7, 0, 0)[0] - 6, P3(1.7, 0, 0)[1] + 10, { size: 14, color: C.GREY_B, align: 'right' });
        tx(ctx, 'x_{3}', P3(0, 0, 1.4)[0] + 8, P3(0, 0, 1.4)[1], { size: 14, color: C.GREY_B, align: 'left' });
        seg(ctx, ...P3(0, -1.95, 0), ...P3(0, 1.95, 0), K.hi, { width: 3 + p.lk });
        tx(ctx, 'x_{2}', P3(0, 1.95, 0)[0] + 8, P3(0, 1.95, 0)[1] + 1, { size: 14, color: K.hi, align: 'left' });
        tx(ctx, 'null S:  x_{3} = 0', P3(1.3, 1.5, 0)[0] + 6, P3(1.3, 1.5, 0)[1] + 4, { size: 13.5, color: K.U, align: 'left' });
        tx(ctx, 'null T:  x_{1} + x_{3} = 0', P3(-1, -1.5, 1)[0] - 4, P3(-1, -1.5, 1)[1] - 12, { size: 13.5, color: K.v, align: 'left' });
        tx(ctx, 'null S ∩ null T', P3(0, -1.95, 0)[0] + 2, P3(0, -1.95, 0)[1] + 18, { size: 13.5, color: K.hi, align: 'left' });
        // the test vector v = (x, 1, z), sliding to e_2
        const m = p.mv, vx = 0.8 * (1 - m), vz = 0.6 * (1 - m), v = [vx, 1, vz];
        const qS = vz * vz, qT = (vx + vz) ** 2 / 2;
        fade(ctx, p.w, () => {
          seg(ctx, ...P3(...v), ...P3(0, 1, 0), C.GREY_B, { width: 1.2, dash: [4, 4] });
          vec(ctx, ...P3(0, 0, 0), ...P3(...v), K.v, { width: 3 });
          tx(ctx, 'v', P3(...v)[0] + 8, P3(...v)[1] - 6, { size: 15, color: K.v, align: 'left' });
        });
        fade(ctx, 1 - p.w, () => {
          vec(ctx, ...P3(0, 0, 0), ...P3(0, 1, 0), K.v, { width: 3 });
          tx(ctx, 'v = e_{2}', P3(0, 1, 0)[0] + 2, P3(0, 1, 0)[1] + 18, { size: 14, color: K.v, align: 'left' });
          tx(ctx, 'v = e_{2} ∈ null S ∩ null T:  Sv = Tv = 0, so (S + T)v = 0', 245, 372, { size: 13.5, color: K.hi });
        });
        fade(ctx, p.w, () => {
          tx(ctx, `v = (${f2(vx)}, 1, ${f2(vz)})`, 245, 368, { size: 13.5, color: K.v });
          const rows = [['⟨Sv, v⟩ = x_{3}^{2}', qS, K.s], ['⟨Tv, v⟩ = (x_{1} + x_{3})^{2}/2', qT, K.s], ['⟨(S + T)v, v⟩', qS + qT, K.T]];
          rows.forEach(([lab, val, col], i) => {
            const y = 392 + i * 22;
            tx(ctx, lab, 226, y, { size: 13.5, color: col, align: 'right' });
            hbar(ctx, 234, y, 120 * val, col, 13);
            tx(ctx, f2(val), 234 + 120 * val + 8, y, { size: 13.5, font: 'sans', color: col, align: 'left' });
          });
          fade(ctx, p.mv, () => tx(ctx, 'both ≥ 0 with sum 0: both 0, so Sv = Tv = 0 (7.43)', 245, 458, { size: 13.5, color: K.hi, bold: true }));
          fade(ctx, 1 - p.mv, () => tx(ctx, 'sum > 0: this v is not in null(S + T)', 245, 458, { size: 13.5, color: K.bad }));
        });
      });
      // ---- 7C.25
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 488, 50, 458, 422, { title: "7C.25  -T = -D^{2} on V = span(1, cos kx, sin kx)", color: K.T });
        PF.draw(ctx);
        tx(ctx, '-π', PF.X(-PI) + 10, PF.Y(0) + 13, { size: 13, color: C.GREY_C });
        tx(ctx, 'π', PF.X(PI) - 8, PF.Y(0) + 13, { size: 13, color: C.GREY_C });
        fade(ctx, p.d, () => curve(ctx, PF, fp, -PI, PI, K.w, { width: 2, dash: [6, 4] }));
        curve(ctx, PF, mfpp, -PI, PI, K.T, { width: 2.4 });
        curve(ctx, PF, f, -PI, PI, K.v, { width: 2.8 });
        tx(ctx, 'f = sin x + 0.5 cos 2x', PF.X(-PI) + 8, PF.y + 10, { size: 13.5, color: K.v, align: 'left' });
        tx(ctx, "-f'' = sin x + 2 cos 2x", PF.X(PI) - 6, PF.y + 10, { size: 13.5, color: K.T, align: 'right' });
        fade(ctx, p.d, () => tx(ctx, "f' = Df", PF.X(-1.05), PF.Y(fp(-0.9)) - 14, { size: 13.5, color: K.w }));
        fade(ctx, p.ibp, () => {
          [-PI, PI].forEach(x => { dot(ctx, PF.X(x), PF.Y(f(x)), K.v, 4.5); dot(ctx, PF.X(x), PF.Y(fp(x)), K.w, 4.5); });
          area(ctx, PD, x => fp(x) ** 2, -PI, PI, K.s, 0.35);
          tx(ctx, 'area 2π', PD.X(2.2), PD.y + 30, { size: 13.5, color: K.s });
        });
        fade(ctx, 0.3 + 0.7 * p.ibp, () => {
          PD.draw(ctx);
          curve(ctx, PD, x => fp(x) ** 2, -PI, PI, K.s, { width: 2 });
          tx(ctx, "f'(x)^{2}", PD.X(1.75), PD.y + 10, { size: 13.5, color: K.s });
        });
        fade(ctx, 0.3 + 0.7 * p.d, () => {
          tx(ctx, "D^{*} = -D (7A.31a):  -T = -D^{2} = D^{*}D", 717, 418, { size: 13.5, color: K.T });
        });
        fade(ctx, p.ibp, () => {
          tx(ctx, "⟨(-T)f, f⟩ = -∫ f''f dx = ∫ (f')^{2} dx = 2π ≥ 0", 717, 442, { size: 13.5, color: K.s, bold: true });
          tx(ctx, "f'(±π)f(±π) = -0.5 at both ends: boundary term 0", 717, 464, { size: 13, color: C.GREY_A });
        });
      });
    }, { eA: 1, eB: 0, w: 0, mv: 0, lk: 0, d: 0, ibp: 0 });
    const n = F.note(s, 'If v ∈ null S ∩ null T, then Sv = 0 and Tv = 0, so (S + T)v = Sv + Tv = 0.');
    s.step('7C.24 Inclusion null S ∩ null T ⊆ null(S + T) holds for any two linear maps:', t => {
      F.say(t, n, 'If v ∈ null S ∩ null T, then Sv = 0 and Tv = 0, so (S + T)v = Sv + Tv = 0.');
    });
    s.step('7C.24 Forward inclusion null(S + T) ⊆ null S ∩ null T, using positivity of S and T:', t => {
      t.to(L, { w: 1 }, { dur: 1 });
      F.say(t, n, 'Suppose v ∈ null(S + T), so (S + T)v = 0; taking inner product with v gives 0 = ⟨Sv, v⟩ + ⟨Tv, v⟩.');
    });
    s.step('7C.24 Because S and T are positive, ⟨Sv, v⟩ ≥ 0 and ⟨Tv, v⟩ ≥ 0, so their sum vanishes only if ⟨Sv, v⟩ = ⟨Tv, v⟩ = 0.', t => {
      t.to(L, { mv: 1, lk: 1 }, { dur: 2 });
      F.say(t, n, 'Applying Proposition 7.43 separately to S and T gives Sv = 0 and Tv = 0 ⇒ v ∈ null S ∩ null T.');
    });
    s.step("7C.25 Let V = span(1, cos kx, sin kx : 1≤k≤n) on [−π, π], D(f) = f′, and T(f) = f″ = D<sup>2</sup> f.", t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { d: 1 }, { dur: 1 });
      F.say(t, n, 'Method 1 (via Theorem 7.38f): by Exercise 7A.31(a), D^{∗} = −D, so −T = −D^{2} = D^{∗} D is positive.');
    });
    s.step('7C.25 Method 2 (direct Definition 7.34): by 7A.31(b), T<sup>∗</sup> = T so (−T)<sup>∗</sup> = −T (self-adjoint); then integrate by parts:', t => {
      t.to(L, { ibp: 1 }, { dur: 1.3 });
      F.say(t, n, "⟨(−T)f, f⟩ = −∫_{−π}^{π} f″(x)f(x) dx = -[f′(x)f(x)]_{−π}^{π} + int f′(x)^{2} dx = int f′(x)^{2} dx ≥ 0.");
    });
    s.done();
  })();
})();
