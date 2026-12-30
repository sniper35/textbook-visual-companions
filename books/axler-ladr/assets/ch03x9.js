/* Axler, Linear Algebra Done Right 4e, ch03x9 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, clamp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW, e: C.PINK };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // Tint the whole box of plane P (the span of a spanning list is all of V).
  function tint(ctx, P, color, a) {
    ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(P.x, P.y, P.w, P.h); ctx.restore();
  }
  // A small check mark.
  function check(ctx, x, y, color) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(x - 7, y); ctx.lineTo(x - 2, y + 6); ctx.lineTo(x + 8, y - 7); ctx.stroke(); ctx.restore();
  }
  // A filled parallelogram on the vectors a, b from the origin of plane P.
  function para(ctx, P, a, b, color, alpha) {
    ctx.save(); ctx.globalAlpha *= alpha; ctx.fillStyle = color; ctx.beginPath();
    ctx.moveTo(P.X(0), P.Y(0)); ctx.lineTo(P.X(a[0]), P.Y(a[1])); ctx.lineTo(P.X(a[0] + b[0]), P.Y(a[1] + b[1]));
    ctx.lineTo(P.X(b[0]), P.Y(b[1])); ctx.closePath(); ctx.fill(); ctx.restore();
  }
  // An arrow in plane P from data point a to data point b.
  function pv(ctx, P, a, b, color, o) { vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o); }

  // ---------------------------------------------------------------- Scene 1: 3D.13-3D.15
  (function () {
    if (!document.getElementById('s-3d13-3d15-shifts-and-spanning')) return;
    const s = new Scene('#s-3d13-3d15-shifts-and-spanning');
    F.title(s, 'Exercises 3D.13-3D.15: shifts on F^{∞} against the finite-dimensional collapse');
    const X0 = ['3', '1', '4', '1', '5', '..'];          // x = (3, 1, 4, 1, 5, ..)
    const UX = ['0', '3', '1', '4', '1', '..'];          // Ux = (0, x_1, x_2, ..)
    const cw = 44, ch = 34, gap = 6, sx = 124, R = [94, 170, 246, 322];
    const cx = i => sx + i * (cw + gap) + cw / 2;
    // 3D.15 example: V = R^2, T(x, y) = (x + y, y), v_1 = (1, 1), v_2 = (-1, 1)
    const PL = plane({ x: 548, y: 300, w: 160, h: 112, xr: [-1.4, 2.4], yr: [-0.4, 2.2], grid: false });
    const PR = plane({ x: 772, y: 300, w: 156, h: 112, xr: [-1.4, 2.4], yr: [-0.4, 2.2], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3D.13
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 492, 422, { title: '3D.13 on V = F^{∞}:  STU = I, yet T is not invertible', color: K.bad });
        const u1 = clamp(p.stu * 2), u2 = clamp(p.stu * 2 - 1);
        tx(ctx, 'x', sx - 14, R[0] + ch / 2, { size: 16, color: K.v, align: 'right' });
        slots(ctx, sx, R[0], X0, { cw, ch, gap, color: K.v });
        tx(ctx, 'Ux', sx - 14, R[1] + ch / 2, { size: 16, color: K.v, align: 'right' });
        slots(ctx, sx, R[1], UX, { cw, ch, gap, color: i => (i === 0 ? C.GREY_C : K.v), textColor: i => (i === 0 ? C.GREY_B : C.WHITE) });
        for (let i = 0; i < 5; i++) vec(ctx, cx(i), R[0] + ch + 4, cx(i + 1) - 6, R[1] - 4, K.T, { width: 1.6, head: 7 });
        const opName = (y, name, sub) => {
          tx(ctx, name, 462, y - 9, { size: 17, color: K.T, bold: true });
          tx(ctx, sub, 462, y + 11, { size: 13, font: 'sans', color: C.GREY_B });
        };
        opName((R[0] + ch + R[1]) / 2, 'U', 'shift right');
        fade(ctx, 0.35 + 0.65 * u1, () => opName((R[1] + ch + R[2]) / 2, 'T', 'zero slot 1'));
        fade(ctx, 0.35 + 0.65 * u2, () => opName((R[2] + ch + R[3]) / 2, 'S', 'shift left'));
        fade(ctx, u1, () => {
          tx(ctx, 'TUx', sx - 14, R[2] + ch / 2, { size: 16, color: K.v, align: 'right' });
          slots(ctx, sx, R[2], UX, { cw, ch, gap, color: i => (i === 0 ? K.bad : K.v), textColor: i => (i === 0 ? K.bad : C.WHITE) });
          for (let i = 1; i < 6; i++) vec(ctx, cx(i), R[1] + ch + 4, cx(i), R[2] - 4, K.T, { width: 1.6, head: 7, u: u1 });
          tx(ctx, '0', cx(0) - 30, (R[1] + ch + R[2]) / 2, { size: 13, font: 'sans', color: K.bad });
          vec(ctx, cx(0) - 22, (R[1] + ch + R[2]) / 2, cx(0) - 4, R[2] - 4, K.bad, { width: 1.6, head: 7, u: u1 });
        });
        fade(ctx, u2, () => {
          tx(ctx, 'STUx', sx - 14, R[3] + ch / 2, { size: 16, color: K.v, align: 'right' });
          slots(ctx, sx, R[3], X0, { cw, ch, gap, color: K.hi });
          for (let i = 1; i < 6; i++) vec(ctx, cx(i), R[2] + ch + 4, cx(i - 1) + 6, R[3] - 4, K.T, { width: 1.6, head: 7, u: u2 });
          tx(ctx, '= x', sx + 6 * (cw + gap) + 4, R[3] + ch / 2, { size: 16, color: K.hi, align: 'left' });
        });
        // definitions, then the failure of T
        fade(ctx, 1 - p.kill, () => {
          tx(ctx, 'U(x_{1}, x_{2}, ..) = (0, x_{1}, x_{2}, ..)', 270, 386, { size: 15 });
          tx(ctx, 'T(x_{1}, x_{2}, x_{3}, ..) = (0, x_{2}, x_{3}, ..)', 270, 414, { size: 15 });
          tx(ctx, 'S(x_{1}, x_{2}, ..) = (x_{2}, x_{3}, ..)', 270, 442, { size: 15 });
        });
        fade(ctx, p.kill, () => {
          const e1 = ['1', '0', '0', '0', '0', '..'], z = ['0', '0', '0', '0', '0', '..'];
          slots(ctx, 50, 372, e1, { cw: 30, ch: 26, gap: 4, size: 14, color: K.v });
          vec(ctx, 258, 385, 302, 385, K.T, { width: 2.2 });
          tx(ctx, 'T', 280, 370, { size: 15, color: K.T, bold: true });
          slots(ctx, 308, 372, z, { cw: 30, ch: 26, gap: 4, size: 14, color: K.bad, textColor: () => K.bad });
          tx(ctx, '(1, 0, 0, ..) ≠ 0 lies in null T:  T is not injective', 270, 424, { size: 14, color: K.bad, font: 'sans' });
          tx(ctx, 'slot 1 of every Tx is 0:  (1, 0, 0, ..) is not in range T', 270, 450, { size: 14, color: K.bad, font: 'sans' });
        });
      });
      // ---- right top: 3D.14
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 532, 50, 404, 208, { title: '3D.14:  dim V < ∞  and  RST surjective', color: K.s });
        const xs = [580, 690, 800, 900], y = 160, inv = p.sinj;
        xs.forEach(x => { blob(ctx, x, y, 22, 22, K.v, { fillAlpha: 0.12 }); tx(ctx, 'V', x, y + 1, { size: 16, color: K.v }); });
        ['T', 'S', 'R'].forEach((nm, i) => {
          const col = inv > 0.5 ? (nm === 'S' ? K.hi : K.s) : K.T;
          vec(ctx, xs[i] + 25, y, xs[i + 1] - 25, y, col, { width: nm === 'S' && inv > 0.5 ? 3.4 : 2.4 });
          tx(ctx, nm, (xs[i] + xs[i + 1]) / 2, y - 14, { size: 16, color: col, bold: true });
        });
        bow(ctx, xs[0], y + 24, xs[3], y + 24, p.rst > 0.5 ? K.s : K.w, { bend: 34, width: 2 });
        tx(ctx, p.rst > 0.5 ? 'RST:  surjective  ⇒  invertible (3.65)' : 'RST is surjective', 740, 212, { size: 14, font: 'sans', color: p.rst > 0.5 ? K.s : K.w });
        fade(ctx, p.rst, () => {
          bow(ctx, xs[0], y - 24, xs[2], y - 24, K.s, { bend: -30, width: 2, u: p.rst });
          tx(ctx, 'ST invertible (3D.11)', 690, 104, { size: 14, color: K.s, font: 'sans' });
        });
        fade(ctx, p.sinj, () => tx(ctx, 'ST invertible  ⇒  S, T invertible  ⇒  S injective', 734, 238, { size: 14, color: K.hi, font: 'sans' }));
        fade(ctx, 1 - p.sinj, () => tx(ctx, 'contrast: 3D.13 lives on F^{∞}, where dim V = ∞', 734, 238, { size: 13.5, font: 'sans', color: C.GREY_B }));
      });
      // ---- right bottom: 3D.15
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 532, 266, 404, 206, { title: '3D.15:  Tv_{1}, .., Tv_{m} spans V', color: K.v });
        fade(ctx, p.inv, () => clipP(ctx, PL, () => tint(ctx, PL, K.v, 0.13)));
        fade(ctx, p.sp, () => clipP(ctx, PR, () => tint(ctx, PR, K.w, 0.13)));
        PL.draw(ctx); PR.draw(ctx);
        const o = [0, 0];
        pv(ctx, PL, o, [1, 1], K.v, { width: 2.6 }); tx(ctx, 'v_{1}', PL.X(1) + 6, PL.Y(1) - 6, { size: 14, color: K.v, align: 'left' });
        pv(ctx, PL, o, [-1, 1], K.v, { width: 2.6 }); tx(ctx, 'v_{2}', PL.X(-1) - 6, PL.Y(1) - 6, { size: 14, color: K.v, align: 'right' });
        pv(ctx, PR, o, [2, 1], K.w, { width: 2.6 }); tx(ctx, 'Tv_{1}', PR.X(2) - 4, PR.Y(1) - 12, { size: 14, color: K.w });
        pv(ctx, PR, o, [0, 1], K.w, { width: 2.6 }); tx(ctx, 'Tv_{2}', PR.X(0) - 6, PR.Y(1) - 8, { size: 14, color: K.w, align: 'right' });
        bow(ctx, 714, 326, 766, 326, K.T, { bend: -14 });
        tx(ctx, 'T', 740, 306, { size: 15, color: K.T, bold: true });
        fade(ctx, p.inv, () => {
          bow(ctx, 766, 392, 714, 392, K.T, { bend: -14, u: p.inv });
          tx(ctx, 'T^{-1}', 740, 414, { size: 15, color: K.T });
        });
        fade(ctx, 1 - p.sp, () => tx(ctx, 'example: V = R^{2}, T(x, y) = (x + y, y), m = 2', 734, 440, { size: 13.5, color: C.GREY_A, font: 'sans' }));
        fade(ctx, p.sp * (1 - p.inv), () => {
          tx(ctx, 'a finite list spans V, so dim V ≤ m < ∞', 734, 432, { size: 13.5, font: 'sans', color: K.w });
          tx(ctx, 'range T ⊇ span(Tv_{1}, .., Tv_{m}) = V', 734, 456, { size: 13.5, color: K.w });
        });
        fade(ctx, p.inv, () => {
          tx(ctx, 'T surjective, so T is invertible (3.65)', 734, 432, { size: 13.5, font: 'sans', color: K.s });
          tx(ctx, 'T^{-1} sends Tv_{k} to v_{k}:  v_{1}, .., v_{m} spans V', 734, 456, { size: 13.5, color: K.hi, font: 'sans' });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, stu: 0, kill: 0, rst: 0, sinj: 0, sp: 0, inv: 0 });
    const n = F.note(s, 'Define T(x_{1}, x_{2}, x_{3}, …) = (0, x_{2}, x_{3}, …) (zeros out slot 1).');
    s.step('3D.13 On V = F<sup>∞</sup>: let U(x<sub>1</sub>, x<sub>2</sub>, …) = (0, x<sub>1</sub>, x<sub>2</sub>, …) and S(x<sub>1</sub>, x<sub>2</sub>, …) = (x<sub>2</sub>, x<sub>3</sub>, …).', t => {
      F.say(t, n, 'Define T(x_{1}, x_{2}, x_{3}, …) = (0, x_{2}, x_{3}, …) (zeros out slot 1).');
    });
    s.step('3D.13 Check STU = I: U pushes x into slots ≥ 2, T leaves slots ≥ 2 untouched, and S shifts back, so STU(x) = x.', t => {
      t.to(L, { stu: 1 }, { dur: 1.8 });
      t.then(0.1);
      t.to(L, { kill: 1 }, { dur: 0.9 });
      F.say(t, n, 'Yet T(1, 0, 0, …) = (0, 0, 0, …) → T is neither injective nor surjective, so T is not invertible.');
    });
    s.step('3D.14 Contrast when dim V &lt; ∞: suppose R, S, T ∈ L(V) satisfy RST surjective', t => {
      t.to(L, { eA: 0, eB: 1, rst: 1 }, { dur: 1.1 });
      F.say(t, n, 'By Theorem 3.65, RST is invertible; group as R(ST) → 3D.11 proves ST is invertible.');
    });
    s.step('3D.14 Apply 3D.11 again to invertible ST: S is invertible, hence S is injective (3.63)', t => {
      t.to(L, { sinj: 1 }, { dur: 0.9 });
      F.say(t, n, '(Every factor R, S, T in a surjective product on fin-dim V is actually invertible.)');
    });
    s.step("3D.15 Hidden finiteness in 'Tv<sub>1</sub>, …, Tv<sub>m</sub> spans V': V has a finite spanning list, so V is finite-dimensional.", t => {
      t.to(L, { eB: 0, eC: 1, sp: 1 }, { dur: 1.0 });
      t.then(0.2);
      t.to(L, { inv: 1 }, { dur: 1.0 });
      F.say(t, n, 'Also range T ≥ span(Tv_{1}, …, Tv_{m}) = V ⇒ T surj ⇒ T inv (3.65); applying T^{−1} (3B.10) shows v_{1}, …, v_{m} spans V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3D.16-3D.18
  (function () {
    if (!document.getElementById('s-3d16-3d18-superop-and-lfv')) return;
    const s = new Scene('#s-3d16-3d18-superop-and-lfv');
    F.title(s, 'Exercises 3D.16-3D.18: Tx = Ax, nullity and rank of A(T) = ST, and V ≅ L(F, V)');
    // 3D.17 in V = R^3 with S(x, y, z) = (x, y, 0): null S = span(e_3), range S = span(e_1, e_2)
    const O = [470, 250], E1 = [-36, 28], E2 = [64, 0], E3 = [0, -64];
    const P3 = (a, b, c) => [O[0] + a * E1[0] + b * E2[0] + c * E3[0], O[1] + a * E1[1] + b * E2[1] + c * E3[1]];
    // 3D.18: a small plane V with v = T(1) = (1, 0.5)
    const PV = plane({ x: 160, y: 334, w: 146, h: 96, xr: [-0.4, 2.4], yr: [-0.3, 1.4], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- left top: 3D.16
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 292, 240, { title: '3D.16:  n = 2, m = 3', color: K.T });
        tx(ctx, 'e_{k}, f_{j}: the standard 1-hot columns', 170, 94, { size: 13.5, font: 'sans', color: C.GREY_B });
        tx(ctx, 'x =', 66, 132, { size: 15, color: K.v, align: 'right' });
        matrix(ctx, 72, 110, [['3'], ['-1']], { cw: 34, ch: 22, size: 15, color: () => K.v });
        tx(ctx, '= 3e_{1} - e_{2},  so  M(x) = x', 116, 132, { size: 14.5, color: K.v, align: 'left', font: 'sans' });
        tx(ctx, 'Te_{1}', 64, 166, { size: 13, color: K.w }); tx(ctx, 'Te_{2}', 98, 166, { size: 13, color: K.w });
        matrix(ctx, 47, 178, [['2', '1'], ['0', '1'], ['1', '-1']], { cw: 34, ch: 22, size: 15, color: () => K.T });
        tx(ctx, 'A', 81, 254, { size: 14, color: K.T });
        matrix(ctx, 130, 189, [['3'], ['-1']], { cw: 34, ch: 22, size: 15, color: () => K.v });
        tx(ctx, '=', 182, 211, { size: 17, color: C.GREY_A });
        matrix(ctx, 198, 178, [['5'], ['-1'], ['4']], { cw: 34, ch: 22, size: 15, color: () => K.w });
        tx(ctx, '= Tx', 240, 211, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'Tx = M(Tx) = M(T)M(x) = Ax', 170, 274, { size: 14, color: K.hi });
      });
      // ---- left bottom: 3D.18
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 24, 300, 292, 174, { title: '3D.18:  V ≅ L(F, V) in any dimension', color: K.w });
        // the number line F
        const nx = a => 46 + a * 44, ny = 400;
        seg(ctx, 36, ny, 140, ny, C.GREY_B, { width: 1.6 });
        [0, 1, 2].forEach(a => { seg(ctx, nx(a), ny - 5, nx(a), ny + 5, C.GREY_B, { width: 1.6 }); tx(ctx, String(a), nx(a), ny + 16, { size: 13.5, font: 'sans', color: C.GREY_A }); });
        tx(ctx, 'F', 40, ny - 18, { size: 15, color: K.s, bold: true });
        PV.draw(ctx);
        clipP(ctx, PV, () => F.seg(ctx, PV.X(-0.6), PV.Y(-0.3), PV.X(2.8), PV.Y(1.4), K.v, { width: 1.2, dash: [4, 4] }));
        pv(ctx, PV, [0, 0], [2, 1], K.w, { width: 2.2 });
        pv(ctx, PV, [0, 0], [1, 0.5], K.v, { width: 3 });
        tx(ctx, 'v = T(1)', PV.X(1) + 4, PV.Y(0.5) + 16, { size: 13.5, color: K.v, align: 'left' });
        tx(ctx, '2v = T(2)', PV.X(2) - 2, PV.Y(1) - 10, { size: 13.5, color: K.w, align: 'right' });
        const u = 0.35 + 0.65 * p.phi;
        bow(ctx, nx(1), ny - 6, PV.X(1), PV.Y(0.5) - 4, K.T, { bend: -26, width: 1.8, head: 7, dash: [5, 4], u });
        bow(ctx, nx(2), ny - 6, PV.X(2), PV.Y(1) - 4, K.T, { bend: -30, width: 1.8, head: 7, dash: [5, 4], u });
        tx(ctx, 'Φ(T) = T(1),   Ψ(v)(a) = av', 170, 446, { size: 14.5, color: K.T });
        fade(ctx, p.phi, () => tx(ctx, 'T(a) = aT(1):  Ψ(Φ(T)) = T,  Φ(Ψ(v)) = v', 170, 466, { size: 13.5, color: K.hi }));
      });
      // ---- right: 3D.17
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 328, 50, 608, 424, { title: '3D.17:  A(T) = ST on L(V), with V = R^{3} and S(x, y, z) = (x, y, 0)', color: K.v });
        // the plane range S and the line null S
        const q = [P3(-1.3, -1.3, 0), P3(1.3, -1.3, 0), P3(1.3, 1.3, 0), P3(-1.3, 1.3, 0)];
        ctx.save(); ctx.globalAlpha *= 0.14 + 0.1 * p.rng; ctx.fillStyle = K.w; ctx.beginPath();
        q.forEach((pt, i) => (i ? ctx.lineTo(...pt) : ctx.moveTo(...pt))); ctx.closePath(); ctx.fill(); ctx.restore();
        ctx.save(); ctx.strokeStyle = K.w; ctx.lineWidth = 1.4; ctx.beginPath();
        q.forEach((pt, i) => (i ? ctx.lineTo(...pt) : ctx.moveTo(...pt))); ctx.closePath(); ctx.stroke(); ctx.restore();
        seg(ctx, ...P3(0, 0, -1.3), ...P3(0, 0, 2.1), K.bad, { width: 2 + 2 * p.nul });
        vec(ctx, ...O, ...P3(1, 0, 0), C.GREY_B, { width: 2, head: 8 }); tx(ctx, 'e_{1}', P3(1, 0, 0)[0] - 10, P3(1, 0, 0)[1] + 8, { size: 13.5, color: C.GREY_B, align: 'right' });
        vec(ctx, ...O, ...P3(0, 1, 0), C.GREY_B, { width: 2, head: 8 }); tx(ctx, 'e_{2}', P3(0, 1, 0)[0] + 2, P3(0, 1, 0)[1] + 16, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'null S = span(e_{3}),  dim 1', P3(0, 0, 2.1)[0] + 10, P3(0, 0, 2.1)[1] + 6, { size: 14, color: K.bad, align: 'left', font: 'sans' });
        tx(ctx, 'range S,  dim 2', P3(1.3, -1.3, 0)[0] - 4, P3(1.3, -1.3, 0)[1] + 18, { size: 14, color: K.w, align: 'left', font: 'sans' });
        // a T in null A: Te_1 = 2e_3, Te_2 = -e_3, Te_3 = e_3
        fade(ctx, p.nul * (1 - p.rng), () => {
          vec(ctx, ...O, ...P3(0, 0, 2), K.bad, { width: 3, u: p.nul });
          vec(ctx, ...O, ...P3(0, 0, -1), K.bad, { width: 3, u: p.nul });
          dot(ctx, ...P3(0, 0, 1), K.hi, 4.5);
          tx(ctx, 'Te_{1} = 2e_{3}', P3(0, 0, 2)[0] - 12, P3(0, 0, 2)[1] + 4, { size: 14, color: K.bad, align: 'right' });
          tx(ctx, 'Te_{3} = e_{3}', P3(0, 0, 1)[0] - 12, P3(0, 0, 1)[1], { size: 14, color: K.hi, align: 'right' });
          tx(ctx, 'Te_{2} = -e_{3}', P3(0, 0, -1)[0] + 12, P3(0, 0, -1)[1] + 4, { size: 14, color: K.bad, align: 'left' });
          tx(ctx, 'range T ⊆ null S, so ST = 0', 470, 392, { size: 14.5, color: K.bad, font: 'sans' });
        });
        // a general Tv and its image STv in range S
        fade(ctx, p.rng, () => {
          const a = P3(0.9, 0.8, 1.4), b = P3(0.9, 0.8, 0);
          vec(ctx, ...O, ...a, C.GREY_A, { width: 2.6 });
          seg(ctx, ...a, ...b, K.bad, { width: 1.8, dash: [5, 4] });
          vec(ctx, ...O, ...b, K.w, { width: 3.2 });
          tx(ctx, 'Tv', a[0] + 8, a[1] - 4, { size: 15, color: C.GREY_A, align: 'left' });
          tx(ctx, 'STv', b[0] + 8, b[1] + 12, { size: 15, color: K.w, align: 'left' });
          tx(ctx, 'S drops the e_{3} entry:  STv lies in range S', 470, 392, { size: 14.5, color: K.w, font: 'sans' });
        });
        // the matrices
        const g1 = 650, g2 = 800, gy = 124, gc = 40, gr = 30;
        ['1', '2', '3'].forEach((k, i) => tx(ctx, 'e_{' + k + '}', g1 - 8, gy + i * gr + gr / 2, { size: 13, color: C.GREY_B, align: 'right' }));
        ['1', '2', '3'].forEach((k, i) => tx(ctx, 'Te_{' + k + '}', g1 + i * gc + gc / 2, gy - 12, { size: 13, color: C.GREY_B }));
        const N = p.nul > 0.5 ? [['0', '0', '0'], ['0', '0', '0'], ['c_{1}', 'c_{2}', 'c_{3}']] : [['*', '*', '*'], ['*', '*', '*'], ['*', '*', '*']];
        matrix(ctx, g1, gy, N, { cw: gc, ch: gr, size: 15, color: r => (p.nul > 0.5 ? (r === 2 ? K.bad : C.GREY_C) : C.GREY_B), bg: r => (p.nul > 0.5 && r === 2 ? K.bad : null) });
        tx(ctx, 'M(T), T in null A', g1 + 60, gy + 3 * gr + 18, { size: 13.5, color: K.bad, font: 'sans' });
        fade(ctx, 0.3 + 0.7 * p.rng, () => {
          const Rg = p.rng > 0.5 ? [['*', '*', '*'], ['*', '*', '*'], ['0', '0', '0']] : [['*', '*', '*'], ['*', '*', '*'], ['*', '*', '*']];
          matrix(ctx, g2, gy, Rg, { cw: gc, ch: gr, size: 15, color: r => (p.rng > 0.5 ? (r < 2 ? K.w : C.GREY_C) : C.GREY_B), bg: r => (p.rng > 0.5 && r < 2 ? K.w : null) });
          tx(ctx, 'M(ST) = M(S)M(T)', g2 + 60, gy + 3 * gr + 18, { size: 13.5, color: K.w });
        });
        const mx = 775;
        fade(ctx, p.nul, () => {
          tx(ctx, 'ST = 0  ⇔  each column Te_{k} lies in null S', mx, 262, { size: 14, color: K.bad, font: 'sans' });
          tx(ctx, '⇔  rows 1 and 2 of M(T) are 0', mx, 286, { size: 14, color: K.bad, font: 'sans' });
        });
        fade(ctx, p.cnt, () => {
          tx(ctx, '3 columns, 1 free entry each (dim null S = 1)', mx, 318, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'dim null A = 3 · 1 = 3', mx, 342, { size: 15.5, color: K.s, bold: true, font: 'sans' });
        });
        fade(ctx, p.rng, () => {
          tx(ctx, 'dim L(V) = 3^{2} = 9 entries in all', mx, 372, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'dim range A = 9 - 3 = 6 = 3 · 2', mx, 396, { size: 15.5, color: K.s, bold: true, font: 'sans' });
        });
        fade(ctx, p.cnt, () => tx(ctx, 'dim null A = (dim V)(dim null S)', 632, 430, { size: 15.5, color: K.s, font: 'sans' }));
        fade(ctx, p.rng, () => tx(ctx, 'dim range A = (dim V)^{2} - (dim V)(dim null S) = (dim V)(dim range S)', 632, 456, { size: 15, color: K.s, font: 'sans' }));
      });
    }, { eA: 1, eB: 0, eC: 0, nul: 0, cnt: 0, rng: 0, phi: 0 });
    const n = F.note(s, 'For every x ∈ F^{n,1} and y ∈ F^{m,1}, M(x) = x and M(y) = y; the rule M(Tx) = M(T)M(x) gives Tx = M(T)x.');
    s.step('3D.16 Let e<sub>1</sub>, …, e<sub>n</sub> and f<sub>1</sub>, …, f<sub>m</sub> be the standard 1-hot column bases of F<sup>n,1</sup> and F<sup>m,1</sup>', t => {
      F.say(t, n, 'For every x ∈ F^{n,1} and y ∈ F^{m,1}, M(x) = x and M(y) = y; the rule M(Tx) = M(T)M(x) gives Tx = M(T)x.');
    });
    s.step('3D.17(a) Super-operator A ∈ L(L(V)) defined by A(T) = ST: T ∈ null A iff ST = 0 iff range T ≤ null S.', t => {
      t.to(L, { eA: 0, eB: 1, nul: 1 }, { dur: 1.2 });
      F.say(t, n, 'Equivalently T belongs to L(V, null S) (viewing codomain shrunk to null S).');
    });
    s.step('3D.17(a) By Theorem 3.72, dim L(V, null S) = (dim V)(dim null S) → dim null A = (dim V)(dim null S).', t => {
      t.to(L, { cnt: 1 }, { dur: 0.9 });
      F.say(t, n, '(Explicitly: Ψ : null A → L(V, null S) shrinking target is an isomorphism.)');
    });
    s.step('3D.17(b) Apply Rank-Nullity (3.21) to A on L(V) (where dim L(V) = (dim V)<sup>2</sup> by 3.72)', t => {
      t.to(L, { rng: 1 }, { dur: 1.1 });
      F.say(t, n, 'dim range A = (dim V)^{2} − (dim V)(dim null S) = (dim V)(dim V − dim null S) = (dim V)(dim range S).');
    });
    s.step('3D.18 No finite-dimensionality needed: define Φ : L(F, V) → V by Φ(T) = T(1)', t => {
      t.to(L, { eB: 0, eC: 1, phi: 1 }, { dur: 1.2 });
      F.say(t, n, 'Define Ψ : V → L(F, V) by (Ψ(v))(a) = a·v; T(a)=T(a·1)=a·T(1) proves Ψ(Φ(T)) = T, and Φ(Ψ(v)) = v.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3D.19
  (function () {
    if (!document.getElementById('s-3d19-basis-invariant-scalar')) return;
    const s = new Scene('#s-3d19-basis-invariant-scalar');
    F.title(s, 'Exercise 3D.19: the same matrix in every basis exactly when T = λI');
    const P = plane({ x: 40, y: 84, w: 414, h: 290, xr: [-2.4, 2.6], yr: [-1.0, 2.5] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the plane
      fade(ctx, 0.55 + 0.45 * (1 - p.sim), () => {
        panel(ctx, 24, 50, 446, 424, { title: 'V = R^{2}', color: K.v });
        P.draw(ctx);
        const o = [0, 0];
        // state 1: T = 2I on two bases
        fade(ctx, 1 - p.hyp, () => {
          const B = [[[1, 0], 'e_{1}'], [[0, 1], 'e_{2}'], [[1, 0.6], 'v_{1}'], [[-0.8, 0.7], 'v_{2}']];
          B.forEach(([v, nm], i) => {
            const col = i < 2 ? K.v : K.U;
            pv(ctx, P, v, [2 * v[0], 2 * v[1]], K.w, { width: 2.2, dash: [6, 4], head: 9 });
            pv(ctx, P, o, v, col, { width: 3 });
            const lx = P.X(v[0]) + (v[0] < 0 ? -8 : 8), ly = P.Y(v[1]) + (i === 1 ? -6 : 16);
            tx(ctx, nm, lx, ly, { size: 14.5, color: col, align: v[0] < 0 ? 'right' : 'left' });
          });
          tx(ctx, '2e_{1}', P.X(2), P.Y(0) + 16, { size: 14, color: K.w });
          tx(ctx, '2v_{1}', P.X(2) + 6, P.Y(1.2) - 6, { size: 14, color: K.w, align: 'left' });
          tx(ctx, 'T = 2I:  Tv = 2v for every v', 247, 404, { size: 15, color: K.w, font: 'sans' });
          tx(ctx, 'so Tv_{k} = 2v_{k} in the basis e_{1}, e_{2} and in v_{1}, v_{2}', 247, 432, { size: 14, font: 'sans', color: C.GREY_A });
        });
        // states 2, 3: a T with v, Tv independent (here T is the quarter turn)
        fade(ctx, p.hyp * (1 - p.rad), () => {
          const v = [1.5, 0], Tv = [0, 1.5], vt = [1.5, 1.5];
          para(ctx, P, v, Tv, K.U, 0.1 + 0.08 * p.b2);
          fade(ctx, p.b2, () => {
            seg(ctx, P.X(1.5), P.Y(0), P.X(1.5), P.Y(1.5), K.U, { width: 1.4, dash: [4, 4] });
            seg(ctx, P.X(0), P.Y(1.5), P.X(1.5), P.Y(1.5), K.U, { width: 1.4, dash: [4, 4] });
            pv(ctx, P, o, vt, K.U, { width: 3 });
            tx(ctx, 'v + Tv', P.X(1.5) + 8, P.Y(1.5) - 6, { size: 14.5, color: K.U, align: 'left' });
            pv(ctx, P, o, [-1.5, 0], K.bad, { width: 2.2, dash: [6, 4] });
            tx(ctx, '(-1)v', P.X(-1.5), P.Y(0) + 17, { size: 14, color: K.bad });
            pv(ctx, P, [-1.5, 0], [0, 1.5], K.hi, { width: 2.2, dash: [6, 4] });
            tx(ctx, '+ 1(v + Tv)', P.X(-0.8) - 8, P.Y(0.8) - 4, { size: 14, color: K.hi, align: 'right' });
          });
          pv(ctx, P, o, v, K.v, { width: 3.2 });
          tx(ctx, 'v', P.X(1.5) + 2, P.Y(0) + 17, { size: 15.5, color: K.v });
          pv(ctx, P, o, Tv, K.w, { width: 3.2 });
          tx(ctx, 'Tv', P.X(0) - 8, P.Y(1.5) - 4, { size: 15.5, color: K.w, align: 'right' });
          bow(ctx, P.X(1.5) + 2, P.Y(0) - 8, P.X(0) + 8, P.Y(1.5) + 2, K.T, { bend: -30, width: 1.8, head: 8 });
          tx(ctx, 'T', P.X(1.25), P.Y(1.1), { size: 15, color: K.T, bold: true });
          fade(ctx, 1 - p.b2, () => {
            tx(ctx, 'suppose v, Tv is linearly independent', 247, 404, { size: 14.5, font: 'sans', color: C.GREY_A });
            tx(ctx, 'B_{1} = (v, Tv) is then a basis (n = 2 here)', 247, 432, { size: 14.5, color: K.v, font: 'sans' });
          });
          fade(ctx, p.b2, () => {
            tx(ctx, 'B_{2} = (v, v + Tv) is a basis too', 247, 404, { size: 14.5, color: K.U, font: 'sans' });
            tx(ctx, 'T(v) = (-1)v + 1(v + Tv)', 247, 432, { size: 15, color: K.hi });
          });
        });
        // state 4: every v is sent along its own line
        fade(ctx, p.rad, () => {
          const u = [1, 0], w = [0.4, 1], uw = [1.4, 1], k = 1.5;
          [u, w, uw].forEach(a => clipP(ctx, P, () => seg(ctx, P.X(-3 * a[0]), P.Y(-3 * a[1]), P.X(3 * a[0]), P.Y(3 * a[1]), C.GREY_D, { width: 1.4, dash: [5, 5] })));
          seg(ctx, P.X(k * u[0]), P.Y(k * u[1]), P.X(k * uw[0]), P.Y(k * uw[1]), K.w, { width: 1.4, dash: [4, 4] });
          seg(ctx, P.X(k * w[0]), P.Y(k * w[1]), P.X(k * uw[0]), P.Y(k * uw[1]), K.w, { width: 1.4, dash: [4, 4] });
          [[u, 'u'], [w, 'w'], [uw, 'u + w']].forEach(([a, nm], i) => {
            pv(ctx, P, o, [k * a[0], k * a[1]], K.w, { width: 2.4 });
            pv(ctx, P, o, a, K.v, { width: 3 });
            const lab = i === 0 ? [P.X(k), P.Y(0) + 17, 'center'] : i === 1 ? [P.X(k * w[0]) - 8, P.Y(k * w[1]) - 4, 'right'] : [P.X(k * uw[0]) + 8, P.Y(k * uw[1]) - 4, 'left'];
            tx(ctx, 'T' + (i === 2 ? '(u + w)' : nm), lab[0], lab[1], { size: 14, color: K.w, align: lab[2] });
            tx(ctx, nm, P.X(a[0]) + (i === 1 ? -8 : 6), P.Y(a[1]) + (i === 0 ? 17 : 12), { size: 14, color: K.v, align: i === 1 ? 'right' : 'left' });
          });
          tx(ctx, 'each v is sent along its own line: Tv = λ_{v}v', 247, 404, { size: 14.5, color: K.w, font: 'sans' });
          tx(ctx, 'Tu + Tw stays on span(u + w) only if λ_{u} = λ_{w}', 247, 432, { size: 14.5, color: K.hi, font: 'sans' });
        });
      });
      // ---- right: the matrices
      panel(ctx, 486, 50, 450, 424, { title: 'the matrix of T', color: K.T });
      const cx = 711;
      fade(ctx, 1 - p.hyp, () => {
        tx(ctx, 'M(T, (e_{1}, e_{2})) =', 680, 132, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 690, 102, [['2', '0'], ['0', '2']], { cw: 44, ch: 30, size: 17, bg: (r, c) => (r === c ? K.s : null) });
        tx(ctx, 'M(T, (v_{1}, v_{2})) =', 680, 222, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 690, 192, [['2', '0'], ['0', '2']], { cw: 44, ch: 30, size: 17, bg: (r, c) => (r === c ? K.s : null) });
        tx(ctx, 'λI_{n}: λ on the diagonal, 0 elsewhere,', cx, 300, { size: 15, color: K.s, font: 'sans' });
        tx(ctx, 'whatever the basis', cx, 326, { size: 15, font: 'sans', color: K.s });
      });
      fade(ctx, p.hyp * (1 - p.rad), () => {
        tx(ctx, 'v', 730, 96, { size: 13.5, color: K.v }); tx(ctx, 'Tv', 774, 96, { size: 13.5, color: K.w });
        tx(ctx, 'M(T, B_{1}) =', 700, 132, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 708, 106, [['0', '-1'], ['1', '0']], { cw: 44, ch: 26, size: 16, bg: (r, c) => (c === 0 ? (r === 0 ? K.hi : K.w) : null) });
        tx(ctx, 'entry (1, 1) = 0,  entry (2, 1) = 1', cx, 176, { size: 14, color: K.hi, font: 'sans' });
        fade(ctx, p.b2, () => {
          tx(ctx, 'M(T, B_{2}) =', 700, 222, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 708, 196, [['-1', '-2'], ['1', '1']], { cw: 44, ch: 26, size: 16, bg: (r, c) => (c === 0 ? (r === 0 ? K.bad : K.w) : null) });
          tx(ctx, 'entry (1, 1) = -1', cx, 266, { size: 14, color: K.bad, font: 'sans' });
          tx(ctx, '0 ≠ -1: two different matrices,', cx, 300, { size: 15, color: K.bad, font: 'sans' });
          tx(ctx, 'against the same matrix in every basis', cx, 326, { size: 15, font: 'sans', color: K.bad });
        });
        fade(ctx, 1 - p.b2, () => tx(ctx, 'column 1 holds the coordinates of T(v) = Tv', cx, 300, { size: 14, font: 'sans', color: C.GREY_A }));
      });
      fade(ctx, p.rad * (1 - p.sim), () => {
        tx(ctx, 'so v, Tv is dependent for every v:', cx, 120, { size: 15, font: 'sans', color: C.GREY_A });
        tx(ctx, 'Tv = λ_{v}v', cx, 150, { size: 17, color: K.w });
        tx(ctx, 'for u, w independent (3A.11):', cx, 196, { size: 15, font: 'sans', color: C.GREY_A });
        tx(ctx, 'λ_{u+w}u + λ_{u+w}w = λ_{u}u + λ_{w}w', cx, 226, { size: 16, color: K.w });
        tx(ctx, 'λ_{u} = λ_{u+w} = λ_{w}', cx, 262, { size: 17, color: K.e });
        tx(ctx, 'one λ for all v, so T = λI', cx, 310, { size: 17, color: K.hi, font: 'sans' });
      });
      fade(ctx, p.sim, () => {
        tx(ctx, 'B = M(T) in every basis:  C^{-1}BC = B (3.84)', cx, 98, { size: 14, color: C.GREY_A, font: 'sans' });
        tx(ctx, 'C = I + E_{1,2} is invertible, so BE_{1,2} = E_{1,2}B', cx, 122, { size: 14, color: C.GREY_A, font: 'sans' });
        const ab = (r, c, v) => (v === 'c' || v === 'b' ? K.bad : K.s);
        const row = (y, lab1, m1, lab2, m2) => {
          tx(ctx, lab1, 556, y + 26, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 562, y, m1, { cw: 36, ch: 26, size: 16, color: (r, c) => ab(r, c, m1[r][c]) });
          tx(ctx, '=', 660, y + 26, { size: 17, color: C.GREY_A });
          tx(ctx, lab2, 762, y + 26, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 768, y, m2, { cw: 36, ch: 26, size: 16, color: (r, c) => ab(r, c, m2[r][c]) });
        };
        row(144, 'BE_{1,2}', [['0', 'a'], ['0', 'c']], 'E_{1,2}B', [['c', 'd'], ['0', '0']]);
        tx(ctx, 'so c = 0 and a = d', cx, 220, { size: 15, color: K.bad, font: 'sans' });
        row(240, 'BE_{2,1}', [['b', '0'], ['d', '0']], 'E_{2,1}B', [['0', '0'], ['a', 'b']]);
        tx(ctx, 'so b = 0 and d = a', cx, 316, { size: 15, color: K.bad, font: 'sans' });
        tx(ctx, 'B = aI_{2}, a scalar multiple of I', cx, 354, { size: 17, color: K.hi, font: 'sans' });
        tx(ctx, 'the same works with every E_{j,k}, so B = λI_{n}', cx, 384, { size: 14, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, p.sim, () => tx(ctx, 'diag(1, .., 2, .., 1) = I + E_{j,j} handles the E_{j,j}', cx, 420, { size: 13.5, font: 'sans', color: C.GREY_B }));
    }, { hyp: 0, b2: 0, rad: 0, sim: 0 });
    const n = F.note(s, "Hence M(T, (v_{1}, …, v_{n})) = λ I_{n} (diagonal λ's, 0 elsewhere) in every basis.");
    s.step('3D.19 (⇐): If T = λ I, then for every basis v<sub>1</sub>, …, v<sub>n</sub> of V, Tv<sub>k</sub> = λ v<sub>k</sub>', t => {
      F.say(t, n, "Hence M(T, (v_{1}, …, v_{n})) = λ I_{n} (diagonal λ's, 0 elsewhere) in every basis.");
    });
    s.step('3D.19 (⇒) Direct geometric proof (no determinants needed): suppose v, Tv were linearly independent for some v ∈ V.', t => {
      t.to(L, { hyp: 1 }, { dur: 1.1 });
      F.say(t, n, 'Extend v, Tv to a basis B_{1} = (v, Tv, u_{3}, …, u_{n}) of V (2.32).');
    });
    s.step('3D.19 In basis B<sub>1</sub>, T(v) = 0·v + 1·(Tv) + 0 + …, so entry (1, 1) of M(T, B<sub>1</sub>) is 0 and entry (2, 1) is 1.', t => {
      t.to(L, { b2: 1 }, { dur: 1.2 });
      F.say(t, n, 'Now form basis B_{2} = (v, v + Tv, u_{3}, …, u_{n}): T(v) = (−1)·v + 1·(v + Tv), so entry (1, 1) is −1 ≠ 0.');
    });
    s.step('3D.19 Contradiction forces v, Tv linearly dependent for every v ∈ V', t => {
      t.to(L, { rad: 1 }, { dur: 1.1 });
      F.say(t, n, 'As proved in Exercise 3A.11 (comparing u, w, u + w), pointwise Tv = λ_{v} v forces one λ, so T = λ I.');
    });
    s.step('3D.19 Matrix-similarity view (3.84): A = C<sup>−1</sup> B C = B for all invertible C ⇒ BC = CB', t => {
      t.to(L, { sim: 1 }, { dur: 1.1 });
      F.say(t, n, 'Since I + E_{j,k} (j ≠ k) and diag(1, …, 2, …, 1) are invertible, B commutes with every E_{j,k}, so B = λ I_{n}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3D.20-3D.21
  (function () {
    if (!document.getElementById('s-3d20-3d21-ode-and-square-sys')) return;
    const s = new Scene('#s-3d20-3d21-ode-and-square-sys');
    F.title(s, "Exercises 3D.20-3D.21: (x^{2} + x)p'' + 2xp' + p(3) = q, and square n x n systems");
    // T(x^k) = k(k + 1)x^k + k(k - 1)x^(k-1) + 3^k on P_3(R)
    const M = [['1', '3', '9', '27'], ['0', '2', '2', '0'], ['0', '0', '6', '6'], ['0', '0', '0', '12']];
    // 3D.21 with A = [2 1; 1 1]
    const P = plane({ x: 588, y: 112, w: 332, h: 226, xr: [-1.4, 3.6], yr: [-1.6, 2.4], grid: false });
    const A = (a, b) => [2 * a + b, a + b];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3D.20
      fade(ctx, 0.55 + 0.45 * (1 - p.sys), () => {
        panel(ctx, 24, 50, 532, 424, { title: '3D.20 with m = 3: the matrix of T in the basis 1, x, x^{2}, x^{3}', color: K.p });
        tx(ctx, "Tp = (x^{2} + x)p'' + 2xp' + p(3)", 290, 96, { size: 16, color: K.T });
        const L4 = ['T(1) = 1', 'T(x) = 2x + 3', 'T(x^{2}) = 6x^{2} + 2x + 9', 'T(x^{3}) = 12x^{3} + 6x^{2} + 27'];
        L4.forEach((str, i) => tx(ctx, str, 44, 136 + i * 30, { size: 15, color: K.p, align: 'left' }));
        const mx = 330, my = 120, cw = 50, ch = 30;
        ['1', 'x', 'x^{2}', 'x^{3}'].forEach((r, i) => tx(ctx, r, mx - 10, my + i * ch + ch / 2 + 1, { size: 14, color: C.GREY_B, align: 'right' }));
        matrix(ctx, mx, my, M, {
          cw, ch, size: 16,
          color: (r, c) => (r > c ? C.GREY_C : C.WHITE),
          bg: (r, c) => {
            if (r === c && r > 0 && p.inj > 0.5) return K.s;
            if (r === 0 && c === 0 && p.cst > 0.5) return K.hi;
            return r <= c ? K.p : null;
          }
        });
        tx(ctx, 'zeros below the diagonal: deg Tp ≤ deg p', mx + 80, my + 4 * ch + 18, { size: 13.5, font: 'sans', color: C.GREY_B });
        const cx = 290;
        fade(ctx, 1 - p.inj, () => {
          tx(ctx, "deg((x^{2} + x)p'') ≤ m,   deg(2xp') ≤ m,   deg p(3) ≤ 0", cx, 300, { size: 15, color: K.p });
          tx(ctx, 'so T maps P_{m}(R) into P_{m}(R)', cx, 328, { size: 14.5, font: 'sans', color: C.GREY_A });
        });
        fade(ctx, p.inj, () => {
          tx(ctx, 'leading coefficient of T(a_{k}x^{k} + ..) is k(k + 1)a_{k}', cx, 300, { size: 15, color: K.s, font: 'sans' });
          tx(ctx, 'diagonal 2, 6, 12 = k(k + 1) ≠ 0 for k = 1, 2, 3', cx, 328, { size: 14.5, color: K.s, font: 'sans' });
        });
        fade(ctx, p.cst, () => {
          tx(ctx, 'T(c) = c, so Tc = 0 forces c = 0:  null T = {0}', cx, 364, { size: 15, color: K.hi, font: 'sans' });
          tx(ctx, 'injective on P_{3}(R), so surjective (3.65)', cx, 390, { size: 14.5, font: 'sans', color: K.s });
          tx(ctx, 'q = x^{2}:  p = x^{2}/6 - x/6 - 1,  p(3) = 0', cx, 426, { size: 15, color: K.p });
          tx(ctx, "(x^{2} + x)/3 + 2x(x/3 - 1/6) + 0 = x^{2}", cx, 452, { size: 14.5, color: K.p });
        });
      });
      // ---- right: 3D.21
      fade(ctx, 0.55 + 0.45 * p.sys, () => {
        panel(ctx, 572, 50, 364, 424, { title: '3D.21 with n = 2', color: K.T });
        tx(ctx, '2x_{1} + x_{2} = c_{1},    x_{1} + x_{2} = c_{2}', 754, 92, { size: 15, color: C.GREY_A });
        clipP(ctx, P, () => {
          for (let k = -3; k <= 4; k++) {
            seg(ctx, P.X(A(k, -4)[0]), P.Y(A(k, -4)[1]), P.X(A(k, 4)[0]), P.Y(A(k, 4)[1]), '#4a4128', { width: 1 });
            seg(ctx, P.X(A(-4, k)[0]), P.Y(A(-4, k)[1]), P.X(A(4, k)[0]), P.Y(A(4, k)[1]), '#4a4128', { width: 1 });
          }
        });
        P.draw(ctx);
        pv(ctx, P, [0, 0], [2, 1], K.T, { width: 2.6 }); tx(ctx, 'Te_{1}', P.X(2) + 6, P.Y(1) + 14, { size: 14, color: K.T, align: 'left' });
        pv(ctx, P, [0, 0], [1, 1], K.T, { width: 2.6 }); tx(ctx, 'Te_{2}', P.X(1) - 6, P.Y(1) - 8, { size: 14, color: K.T, align: 'right' });
        fade(ctx, p.sys, () => {
          dot(ctx, P.X(0), P.Y(0), K.bad, 6);
          tx(ctx, 'null T = {0}', P.X(0) - 8, P.Y(0) + 18, { size: 14, color: K.bad, align: 'right' });
        });
        fade(ctx, p.sur, () => {
          pv(ctx, P, [0, 0], [2, -1], K.v, { width: 2.4 });
          dot(ctx, P.X(2), P.Y(-1), K.v, 5);
          tx(ctx, 'x = (2, -1)', P.X(2) - 10, P.Y(-1) + 6, { size: 14, color: K.v, align: 'right' });
          bow(ctx, P.X(2) + 6, P.Y(-1) - 4, P.X(3) + 2, P.Y(1) + 8, K.T, { bend: 22, width: 2, u: p.sur });
          dot(ctx, P.X(3), P.Y(1), K.hi, 6);
          tx(ctx, 'c = (3, 1)', P.X(3), P.Y(1) - 16, { size: 14.5, color: K.hi });
        });
        tx(ctx, 'T(x_{1}, x_{2}) = (2x_{1} + x_{2}, x_{1} + x_{2})', 754, 362, { size: 14.5, color: K.T });
        fade(ctx, p.sys, () => tx(ctx, '(a)  Tx = 0 only for x = 0:  null T = {0}', 754, 392, { size: 14, color: K.bad, font: 'sans' }));
        fade(ctx, p.sur, () => {
          tx(ctx, '(b)  every c is hit:  range T = F^{2}', 754, 418, { size: 14, color: K.hi, font: 'sans' });
          tx(ctx, 'dim F^{n} = n:  (a) ⇔ (b) by 3.65', 754, 448, { size: 14.5, color: K.s, font: 'sans' });
        });
      });
    }, { inj: 0, cst: 0, sys: 0, sur: 0 });
    const n = F.note(s, "Degree check: deg((x^{2}+x)p″) ≤ (m-2)+2 = m, deg(2xp') ≤ m, deg(p(3)) ≤ 0, so Tp lies in P_{m}(R).");
    s.step('3D.20 Pick m ≥ max(0, deg q) so q ∈ P<sub>m</sub>(R); define T : P<sub>m</sub>(R) → P<sub>m</sub>(R) by Tp = (x<sup>2</sup>+x)p″ + 2xp\' + p(3).', t => {
      F.say(t, n, "Degree check: deg((x^{2}+x)p″) ≤ (m-2)+2 = m, deg(2xp') ≤ m, deg(p(3)) ≤ 0, so Tp lies in P_{m}(R).");
    });
    s.step('3D.20 Test null T = {0}: suppose p ∈ P<sub>m</sub>(R) satisfies Tp = 0', t => {
      t.to(L, { inj: 1 }, { dur: 1.0 });
      F.say(t, n, 'Case 1 (deg p = k ≥ 1, lead term a_{k} x^{k} with a_{k} ≠ 0): degree-k coeff of Tp is k(k+1) a_{k} ≠ 0.');
    });
    s.step("3D.20 Case 2 (p(x) = c constant): p′ = p″ = 0 and p(3) = c, so 0 = Tp = c ⇒ c = 0", t => {
      t.to(L, { cst: 1 }, { dur: 1.0 });
      F.say(t, n, 'Hence null T = {0} (T injective) → by Theorem 3.65 on fin-dim P_{m}(R), T is surjective, so Tp = q is solvable.');
    });
    s.step('3D.21 Encode square n × n system via T ∈ L(F<sup>n</sup>) defined by T(x<sub>1</sub>, …, x<sub>n</sub>) = (Σ<sub>k</sub> A<sub>1,k</sub> x<sub>k</sub>, …, Σ<sub>k</sub> A<sub>n,k</sub> x<sub>k</sub>).', t => {
      t.to(L, { sys: 1 }, { dur: 1.1 });
      F.say(t, n, 'Condition (a) (only trivial homogeneous solution x = 0) is literally null T = {0}.');
    });
    s.step('3D.21 Condition (b) (solvable for every (c<sub>1</sub>, …, c<sub>n</sub>) in F<sup>n</sup>) is literally range T = F<sup>n</sup> ⇔ T surjective.', t => {
      t.to(L, { sur: 1 }, { dur: 1.1 });
      F.say(t, n, 'Because dim F^{n} = n < ∞, Theorem 3.65 proves T injective ⇔ T surjective, so (a) ⇔ (b).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3D.22-3D.24
  (function () {
    if (!document.getElementById('s-3d22-3d24-matrix-inverses')) return;
    const s = new Scene('#s-3d22-3d24-matrix-inverses');
    F.title(s, 'Exercises 3D.22-3D.24: M(T) invertible iff T invertible, Tv_{k} = u_{k}, and AB = I ⇒ BA = I');
    // 3D.23: v_1 = (1, 0), v_2 = (1, 1), u_1 = (2, 1), u_2 = (0, 1)
    const P2 = plane({ x: 350, y: 84, w: 266, h: 190, xr: [-1.6, 2.6], yr: [-0.5, 1.6] });
    // 3D.24: A = [1 2; 1 3], B = [3 -2; -1 1], x = (1, 2), Bx = (-1, 1)
    const P3 = plane({ x: 652, y: 152, w: 274, h: 200, xr: [-1.6, 2.4], yr: [-0.5, 3.3] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 3D.22
      fade(ctx, 0.55 + 0.45 * p.e1, () => {
        panel(ctx, 24, 50, 300, 424, { title: '3D.22:  M(T) and T', color: K.T });
        const my = 100, mc = 32, mh = 26;
        matrix(ctx, 40, my, [['2', '1'], ['1', '1']], { cw: mc, ch: mh, size: 15, color: () => K.T });
        tx(ctx, '·', 116, my + mh, { size: 20, color: C.GREY_A });
        matrix(ctx, 126, my, [['1', '-1'], ['-1', '2']], { cw: mc, ch: mh, size: 15, color: () => K.T });
        tx(ctx, '=', 204, my + mh, { size: 17, color: C.GREY_A });
        matrix(ctx, 218, my, [['1', '0'], ['0', '1']], { cw: mc, ch: mh, size: 15, color: () => K.hi });
        tx(ctx, 'M(T)', 72, my + 2 * mh + 16, { size: 13.5, color: K.T });
        tx(ctx, 'M(T^{-1})', 158, my + 2 * mh + 16, { size: 13.5, color: K.T });
        tx(ctx, 'M(I)', 250, my + 2 * mh + 16, { size: 13.5, color: K.hi });
        tx(ctx, 'M(T)M(T^{-1}) = M(TT^{-1}) = M(I) = I', 174, 196, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'so M(T)^{-1} = M(T^{-1})', 174, 220, { size: 15, color: K.s });
        // L(V) and F^{2,2}, matched by the isomorphism M (3.71)
        fade(ctx, 0.3 + 0.7 * p.inv2, () => {
          blob(ctx, 98, 336, 62, 84, K.T, { fillAlpha: 0.08 });
          blob(ctx, 242, 336, 62, 84, K.T, { fillAlpha: 0.08 });
          tx(ctx, 'L(V)', 98, 240, { size: 15, color: K.T, bold: true });
          tx(ctx, 'F^{2,2}', 242, 240, { size: 15, color: K.T, bold: true });
          const rows = [[292, 'T', 'M(T)', 1], [340, 'S', 'B', p.inv2], [388, 'ST = I', 'BM(T) = I', p.inv2]];
          rows.forEach(([y, a, b, k]) => fade(ctx, k, () => {
            dot(ctx, 98, y, K.T, 4.5); dot(ctx, 242, y, K.T, 4.5);
            tx(ctx, a, 98, y - 13, { size: 14, color: K.T });
            tx(ctx, b, 242, y - 13, { size: 14, color: y === 388 ? K.hi : K.T });
            vec(ctx, 106, y, 232, y, C.GREY_B, { width: 1.4, head: 7, dash: [4, 3] });
          }));
          tx(ctx, 'M', 170, 278, { size: 14, color: C.GREY_B });
        });
        fade(ctx, p.inv2, () => {
          tx(ctx, 'M(ST) = M(TS) = I = M(I)', 174, 440, { size: 14, color: K.hi });
          tx(ctx, 'M is injective (3.71): ST = TS = I', 174, 462, { size: 14, font: 'sans', color: K.s });
        });
      });
      // ---- 3D.23
      fade(ctx, 0.55 + 0.45 * p.e2, () => {
        panel(ctx, 336, 50, 294, 424, { title: '3D.23:  Tv_{k} = u_{k}', color: K.v });
        P2.draw(ctx);
        const o = [0, 0];
        fade(ctx, p.col, () => {
          pv(ctx, P2, o, [1, 0], K.hi, { width: 2, dash: [5, 4], head: 8 });
          pv(ctx, P2, [1, 0], [2, 1], K.hi, { width: 2, dash: [5, 4], head: 8 });
          pv(ctx, P2, o, [-1, 0], K.bad, { width: 2, dash: [5, 4], head: 8 });
          pv(ctx, P2, [-1, 0], [0, 1], K.bad, { width: 2, dash: [5, 4], head: 8 });
        });
        pv(ctx, P2, o, [2, 1], K.w, { width: 3 }); tx(ctx, 'u_{1} = Tv_{1}', P2.X(2) - 4, P2.Y(1) - 12, { size: 14, color: K.w });
        pv(ctx, P2, o, [0, 1], K.w, { width: 3 }); tx(ctx, 'u_{2} = Tv_{2}', P2.X(0) - 8, P2.Y(1) - 12, { size: 14, color: K.w, align: 'right' });
        pv(ctx, P2, o, [1, 0], K.v, { width: 3 }); tx(ctx, 'v_{1}', P2.X(1), P2.Y(0) + 17, { size: 14, color: K.v });
        pv(ctx, P2, o, [1, 1], K.v, { width: 3 }); tx(ctx, 'v_{2}', P2.X(1) + 8, P2.Y(1) + 4, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'u_{1} = 1v_{1} + 1v_{2}', 483, 300, { size: 15, color: K.hi });
        tx(ctx, 'u_{2} = -1v_{1} + 1v_{2}', 483, 326, { size: 15, color: K.bad });
        tx(ctx, 'M(T, v) =', 442, 384, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 450, 358, [['1', '-1'], ['1', '1']], { cw: 34, ch: 26, size: 16, bg: (r, c) => (p.col > 0.5 ? (c === 0 ? K.hi : K.bad) : null) });
        fade(ctx, p.col, () => tx(ctx, '= M(I, u, v)', 526, 384, { size: 15, color: K.T, align: 'left' }));
        tx(ctx, 'column k: u_{k} = Tv_{k} = I(u_{k}) in v_{1}, v_{2}', 483, 440, { size: 13.5, color: C.GREY_A, font: 'sans' });
      });
      // ---- 3D.24
      fade(ctx, 0.55 + 0.45 * p.e3, () => {
        panel(ctx, 642, 50, 294, 424, { title: '3D.24:  AB = I  ⇒  BA = I', color: K.s });
        tx(ctx, 'A =', 694, 112, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 700, 86, [['1', '2'], ['1', '3']], { cw: 32, ch: 26, size: 15, color: () => K.T });
        tx(ctx, 'B =', 818, 112, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 824, 86, [['3', '-2'], ['-1', '1']], { cw: 32, ch: 26, size: 15, color: () => K.T });
        P3.draw(ctx);
        const o = [0, 0];
        fade(ctx, (0.35 + 0.65 * p.ab) * (1 - p.ba), () => {
          pv(ctx, P3, o, [1, 2], K.v, { width: 3 }); tx(ctx, 'x = ABx', P3.X(1) + 8, P3.Y(2) - 4, { size: 14, color: K.v, align: 'left' });
          pv(ctx, P3, o, [-1, 1], K.w, { width: 3 }); tx(ctx, 'Bx', P3.X(-1) - 6, P3.Y(1) - 6, { size: 14, color: K.w, align: 'right' });
          bow(ctx, P3.X(1) - 6, P3.Y(2) - 6, P3.X(-1) + 2, P3.Y(1) - 8, K.T, { bend: 22, width: 1.8, head: 8, u: p.ab });
          tx(ctx, 'T_{B}', P3.X(0) - 6, P3.Y(2.3) - 4, { size: 14, color: K.T });
          bow(ctx, P3.X(-1) + 8, P3.Y(1) + 4, P3.X(1) - 2, P3.Y(2) + 8, K.T, { bend: 18, width: 1.8, head: 8, u: p.ab });
          tx(ctx, 'T_{A}', P3.X(0.3), P3.Y(1.05), { size: 14, color: K.T });
        });
        fade(ctx, p.ba, () => {
          // the columns: e_k -> Ae_k -> B(Ae_k) = e_k
          pv(ctx, P3, o, [1, 1], K.w, { width: 3 }); tx(ctx, 'Ae_{1}', P3.X(1) + 10, P3.Y(1) + 2, { size: 14, color: K.w, align: 'left' });
          pv(ctx, P3, o, [2, 3], K.w, { width: 3 }); tx(ctx, 'Ae_{2}', P3.X(2) + 6, P3.Y(3) + 16, { size: 14, color: K.w, align: 'left' });
          pv(ctx, P3, o, [1, 0], K.v, { width: 3 }); tx(ctx, 'e_{1} = BAe_{1}', P3.X(1) + 4, P3.Y(0) + 17, { size: 14, color: K.v, align: 'left' });
          pv(ctx, P3, o, [0, 1], K.v, { width: 3 }); tx(ctx, 'e_{2} = BAe_{2}', P3.X(0) - 8, P3.Y(1) - 4, { size: 14, color: K.v, align: 'right' });
          bow(ctx, P3.X(1) + 8, P3.Y(0) - 6, P3.X(1) + 10, P3.Y(1) + 6, K.T, { bend: 22, width: 1.8, head: 8, u: p.ba });
          vec(ctx, P3.X(1) + 1, P3.Y(1) + 12, P3.X(1) + 1, P3.Y(0) - 10, K.T, { width: 1.8, head: 8, dash: [5, 4], u: p.ba });
          bow(ctx, P3.X(0) + 4, P3.Y(1) - 10, P3.X(2) - 10, P3.Y(3) - 2, K.T, { bend: -34, width: 1.8, head: 8, u: p.ba });
          vec(ctx, P3.X(2) - 8, P3.Y(3) + 8, P3.X(0) + 10, P3.Y(1) - 2, K.T, { width: 1.8, head: 8, dash: [5, 4], u: p.ba });
          tx(ctx, 'T_{A}: solid', P3.X(-1.5), P3.Y(3), { size: 14, color: K.T, align: 'left', font: 'sans' });
          tx(ctx, 'T_{B}: dashed', P3.X(-1.5), P3.Y(3) + 22, { size: 14, color: K.T, align: 'left', font: 'sans' });
        });
        const cx = 789;
        fade(ctx, 1 - p.ba, () => {
          tx(ctx, '(T_{A}T_{B})x = A(Bx) = (AB)x = x', cx, 374, { size: 14, color: K.v });
          tx(ctx, 'AB =', 770, 418, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 778, 392, [['1', '0'], ['0', '1']], { cw: 32, ch: 26, size: 15, color: () => K.hi });
          tx(ctx, '= I', 850, 418, { size: 15, color: K.hi, align: 'left' });
        });
        fade(ctx, p.ba, () => {
          tx(ctx, 'dim F^{2,1} = 2:  T_{B}T_{A} = I (3.68)', cx, 374, { size: 14, color: K.s, font: 'sans' });
          tx(ctx, 'BA =', 770, 418, { size: 15, color: K.T, align: 'right' });
          matrix(ctx, 778, 392, [['1', '0'], ['0', '1']], { cw: 32, ch: 26, size: 15, color: () => K.hi, bg: () => K.s });
          tx(ctx, '= I', 850, 418, { size: 15, color: K.hi, align: 'left' });
          tx(ctx, 'swap A and B for the converse', cx, 462, { size: 13.5, font: 'sans', color: C.GREY_A });
        });
      });
    }, { e1: 1, e2: 0, e3: 0, inv2: 0, col: 0, ab: 0, ba: 0 });
    const n = F.note(s, 'By Definition 3.80, M(T) is invertible and (M(T))^{−1} = M(T^{−1}).');
    s.step('3D.22 (⇐): If T ∈ L(V) is invertible, M(T) M(T<sup>−1</sup>) = M(T T<sup>−1</sup>) = M(I) = I and M(T<sup>−1</sup>) M(T) = M(T<sup>−1</sup> T) = I.', t => {
      F.say(t, n, 'By Definition 3.80, M(T) is invertible and (M(T))^{−1} = M(T^{−1}).');
    });
    s.step('3D.22 (⇒): Suppose M(T) is invertible with inverse B ∈ F<sup>n,n</sup>; by 3.71, pick S ∈ L(V) with M(S) = B.', t => {
      t.to(L, { inv2: 1 }, { dur: 1.2 });
      F.say(t, n, 'Then M(ST) = B M(T) = I = M(I) and M(TS) = M(T) B = I = M(I); injectivity of M gives ST = TS = I.');
    });
    s.step('3D.23 Compare column k of M(T, (v<sub>1</sub>, …, v<sub>n</sub>)) with column k of M(I, (u<sub>1</sub>, …, u<sub>n</sub>), (v<sub>1</sub>, …, v<sub>n</sub>))', t => {
      t.to(L, { e1: 0, e2: 1, col: 1 }, { dur: 1.2 });
      F.say(t, n, 'Col k of M(T, v) expands Tv_{k} in v_{1}, …, v_{n}; since Tv_{k} = u_{k} = I(u_{k}), that is col k of M(I, u, v).');
    });
    s.step('3D.24 Given n-by-n matrices A, B with AB = I: define T<sub>A</sub>, T<sub>B</sub> ∈ L(F<sup>n,1</sup>) by T<sub>A</sub>(x) = Ax and T<sub>B</sub>(x) = Bx.', t => {
      t.to(L, { e2: 0, e3: 1, ab: 1 }, { dur: 1.2 });
      F.say(t, n, 'For every x ∈ F^{n,1}, (T_{A} T_{B})(x) = A(Bx) = (AB)x = Ix = x, so T_{A} T_{B} = I.');
    });
    s.step('3D.24 Because dim F<sup>n,1</sup> = n &lt; ∞, Theorem 3.68 forces T<sub>B</sub> T<sub>A</sub> = I<sub>F<sup>n,1</sup></sub>', t => {
      t.to(L, { ba: 1 }, { dur: 1.2 });
      F.say(t, n, 'Taking standard matrices (or evaluating on columns e_{k} of I_{n}) gives BA = I; swapping A and B gives the converse.');
    });
    s.done();
  })();
})();
