/* Axler, Linear Algebra Done Right 4e, ch03x13 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, clamp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, phi: C.MAROON, phiA: C.MAROON_A, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // The graph of f on [a, b] in plane P, clipped to the plane's box.
  function curve(ctx, P, f, a, b, color, o = {}) {
    clipP(ctx, P, () => {
      ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.lineJoin = 'round';
      ctx.setLineDash(o.dash || []);
      ctx.beginPath();
      const n = 160;
      for (let i = 0; i <= n; i++) {
        const x = a + (b - a) * i / n, y = f(x);
        if (i === 0) ctx.moveTo(P.X(x), P.Y(y)); else ctx.lineTo(P.X(x), P.Y(y));
      }
      ctx.stroke();
    });
  }
  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A rounded box with centred text (a node of a diagram).
  function node(ctx, x, y, w, h, text, color, o = {}) {
    panel(ctx, x - w / 2, y - h / 2, w, h, { color, fill: o.fill || color, fillAlpha: o.fillAlpha ?? 0.1, radius: 7, width: o.width ?? 1.6 });
    tx(ctx, text, x, y + 1, { size: o.size ?? 14.5, color: o.tc || C.WHITE, font: o.font || 'math' });
  }

  // ---- a small 3-D picture: x runs into the page (drawn to the lower left), y to the right, z up.
  const add = (a, b) => a.map((x, i) => x + b[i]);
  const mul = (a, k) => a.map(x => x * k);
  function view3(cx, cy, s) {
    return v => [cx + s * (-0.5 * v[0] + v[1]), cy + s * (0.36 * v[0] - v[2])];
  }
  // The parallelogram {i a + j b : |i| <= ra, |j| <= rb} of the plane span(a, b), shifted by c.
  function sheet(ctx, P, a, b, color, o = {}) {
    const ra = o.ra ?? 1, rb = o.rb ?? 1, c0 = o.c || [0, 0, 0], al = o.alpha ?? 0.15;
    const cs = [[ra, rb], [ra, -rb], [-ra, -rb], [-ra, rb]].map(([i, j]) => P(add(c0, add(mul(a, i), mul(b, j)))));
    ctx.save();
    ctx.beginPath(); cs.forEach((q, k) => (k ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]))); ctx.closePath();
    if (al > 0) { ctx.save(); ctx.globalAlpha *= al; ctx.fillStyle = color; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
    return cs;
  }
  // The line span(d) drawn from -r d to r d.
  function line3(ctx, P, d, r, color, o = {}) {
    const a = P(mul(d, -r)), b = P(mul(d, r));
    seg(ctx, a[0], a[1], b[0], b[1], color, o);
    return b;
  }
  // Faint coordinate axes with labels at their positive ends.
  function axes3(ctx, P, r, labs) {
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((e, i) => {
      const a = P(mul(e, -r)), b = P(mul(e, r));
      seg(ctx, a[0], a[1], b[0], b[1], '#3a3f4c', { width: 1.2 });
      if (labs) tx(ctx, labs[i], b[0] + [-10, 12, 0][i], b[1] + [6, 0, -10][i], { size: 13, color: C.GREY_C });
    });
  }
  function arrow3(ctx, P, from, to, color, o = {}) {
    const a = P(from), b = P(to);
    vec(ctx, a[0], a[1], b[0], b[1], color, o);
    return b;
  }

  // ---------------------------------------------------------------- Scene 1: 3F.12 to 3F.15
  (function () {
    if (!document.getElementById('s-3f12-3f15-dual-map-computations')) return;
    const s = new Scene('#s-3f12-3f15-dual-map-computations');
    F.title(s, 'Exercises 3F.12-3F.15: dualizing is linear, and three dual maps computed by hand');
    // 3F.12 picture: W = R^2, phi(x, y) = x + y, Sv = (1.5, 0.5), Tv = (-0.5, 1.5)
    const PW = plane({ x: 142, y: 80, w: 222, h: 186, xr: [-1, 2.4], yr: [-0.5, 2.5], grid: false });
    // 3F.15 graphs for p = x^3, Tp = x^5 + 6x
    const GA = plane({ x: 452, y: 92, w: 214, h: 196, xr: [0, 4.8], yr: [0, 2200], equal: false, grid: false, ticks: { x: [1, 2, 3, 4], y: [1000, 2000] }, xlab: 'x' });
    const GB = plane({ x: 720, y: 92, w: 196, h: 196, xr: [0, 1.2], yr: [0, 7.6], equal: false, grid: false, ticks: { x: [1], y: [2, 4, 6] }, xlab: 'x' });
    const Tp = x => Math.pow(x, 5) + 6 * x;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3F.12-3F.13
      fade(ctx, 1 - 0.4 * p.right, () => {
        panel(ctx, 24, 50, 352, 422, { title: '3F.12-3F.13: dualizing is linear', color: K.phi });
        blob(ctx, 78, 160, 38, 56, K.v);
        tx(ctx, 'V', 78, 92, { size: 17, color: K.v, bold: true });
        dot(ctx, 84, 170, K.v, 5); tx(ctx, 'v', 72, 172, { size: 15, color: K.v, align: 'right' });
        PW.draw(ctx);
        tx(ctx, 'W', PW.x + PW.w - 12, PW.y + 14, { size: 17, color: K.w, bold: true });
        // level lines of phi
        clipP(ctx, PW, () => {
          for (let c = 0; c <= 4; c++) seg(ctx, PW.X(c + 1), PW.Y(-1), PW.X(c - 3), PW.Y(3), K.phi, { width: c === 0 ? 1.4 : 1.2, dash: c === 0 ? [] : [5, 5] });
        });
        [[0, 0.3, -0.3], [1, 1.3, -0.3], [2, 2.25, -0.25], [3, 2.25, 0.75], [4, 2.25, 1.75]].forEach(([c, x, y]) =>
          tx(ctx, String(c), PW.X(x) + 6, PW.Y(y) + 4, { size: 13, color: K.phiA, align: 'left' }));
        const O = [PW.X(0), PW.Y(0)], S1 = [PW.X(1.5), PW.Y(0.5)], T1 = [PW.X(-0.5), PW.Y(1.5)], ST = [PW.X(1), PW.Y(2)];
        bow(ctx, 90, 160, T1[0] - 4, T1[1] + 3, K.T, { bend: -14, width: 1.8, head: 8 });
        tx(ctx, 'T', 128, 130, { size: 14.5, color: K.T });
        bow(ctx, 90, 176, S1[0] - 6, S1[1] + 6, K.T, { bend: 30, width: 1.8, head: 8 });
        tx(ctx, 'S', 186, 214, { size: 14.5, color: K.T });
        seg(ctx, S1[0], S1[1], ST[0], ST[1], K.w, { width: 1.5, dash: [4, 4] });
        seg(ctx, T1[0], T1[1], ST[0], ST[1], K.w, { width: 1.5, dash: [4, 4] });
        vec(ctx, ...O, ...S1, K.w, { width: 2.8 }); tx(ctx, 'Sv', S1[0] + 2, S1[1] + 16, { size: 14.5, color: K.w });
        vec(ctx, ...O, ...T1, K.w, { width: 2.8 }); tx(ctx, 'Tv', T1[0] - 8, T1[1] - 10, { size: 14.5, color: K.w, align: 'right' });
        vec(ctx, ...O, ...ST, K.hi, { width: 3 }); tx(ctx, 'Sv + Tv', ST[0] + 8, ST[1] - 8, { size: 14.5, color: K.hi, align: 'left' });
        tx(ctx, 'level lines of φ(x, y) = x + y on W = R^{2}', 200, 282, { size: 13, font: 'sans', color: K.phiA });
        tx(ctx, '((S + T)′(φ))(v) = φ(Sv + Tv) = 3', 200, 310, { size: 15, color: C.WHITE });
        tx(ctx, '= φ(Sv) + φ(Tv) = 2 + 1', 200, 334, { size: 15, color: C.GREY_A });
        tx(ctx, '= (S′(φ) + T′(φ))(v)', 200, 358, { size: 15, color: K.phiA });
        tx(ctx, 'same with λT: φ(λTv) = λφ(Tv)', 200, 382, { size: 13.5, font: 'sans', color: C.GREY_B });
        fade(ctx, 0.3 + 0.7 * p.id, () => {
          seg(ctx, 44, 400, 356, 400, '#2c303b', { width: 1 });
          tx(ctx, 'V', 92, 422, { size: 16, color: K.v });
          vec(ctx, 104, 422, 162, 422, K.T, { width: 2, head: 8 }); tx(ctx, 'I_{V}', 133, 410, { size: 13.5, color: K.T });
          tx(ctx, 'V', 174, 422, { size: 16, color: K.v });
          vec(ctx, 186, 422, 244, 422, K.phi, { width: 2, head: 8 }); tx(ctx, 'φ', 215, 410, { size: 14, color: K.phi });
          tx(ctx, 'F', 256, 422, { size: 16, color: K.s, bold: true });
          tx(ctx, '(I_{V})′(φ) = φ ∘ I_{V} = φ,  so (I_{V})′ = I_{V′}', 200, 452, { size: 14.5, color: K.hi });
        });
      });

      // ---- right top: 3F.14
      fade(ctx, (0.55 + 0.45 * p.b) * (1 - p.right), () => {
        panel(ctx, 392, 50, 544, 422, { title: '3F.14:  T(x, y, z) = (4x + 5y + 6z, 7x + 8y + 9z)', color: K.T });
        const k = p.k2;  // 0: phi_1 (row 1), 1: phi_2 (row 2)
        const r = k > 0.5 ? 1 : 0;
        tx(ctx, 'R^{3}', 424, 112, { size: 15, color: K.v, align: 'center' });
        slots(ctx, 444, 95, ['x', 'y', 'z'], { cw: 36, ch: 34, color: K.v, size: 15 });
        vec(ctx, 572, 112, 614, 112, K.T, { width: 2.4, head: 8 }); tx(ctx, 'T', 593, 99, { size: 14.5, color: K.T });
        slots(ctx, 622, 95, ['4x + 5y + 6z', '7x + 8y + 9z'], {
          cw: 124, ch: 34, size: 14.5, color: i => (i === r ? K.hi : K.w), fill: i => (i === r ? K.hi : K.w)
        });
        tx(ctx, 'R^{2}', 900, 112, { size: 15, color: K.w });
        const sx = 622 + r * 130 + 62;
        vec(ctx, sx, 132, sx, 166, K.phi, { width: 2.4, head: 8 });
        tx(ctx, r ? 'φ_{2}' : 'φ_{1}', sx + 8, 150, { size: 14.5, color: K.phi, align: 'left' });
        tx(ctx, r ? '(T′(φ_{2}))(x, y, z) = 7x + 8y + 9z' : '(T′(φ_{1}))(x, y, z) = 4x + 5y + 6z', 664, 184, { size: 15, color: K.phiA });
        // the matrices
        tx(ctx, 'M(T) =', 470, 260, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 480, 228, [['4', '5', '6'], ['7', '8', '9']], { cw: 38, ch: 32, size: 16, bg: rr => (rr === r ? K.hi : null) });
        tx(ctx, 'row ' + (r + 1), 537, 308, { size: 13.5, font: 'sans', color: K.hi });
        bow(ctx, 606, 244 + 32 * r, 740, 236, K.hi, { bend: -26, width: 1.8, head: 8 });
        tx(ctx, 'transpose', 676, 214, { size: 13, font: 'sans', color: C.GREY_B });
        tx(ctx, 'M(T′) =', 748, 260, { size: 15, color: K.phi, align: 'right' });
        matrix(ctx, 758, 212, [['4', '7'], ['5', '8'], ['6', '9']], { cw: 38, ch: 32, size: 16, bg: (rr, cc) => (cc === r ? K.hi : null) });
        tx(ctx, 'column ' + (r + 1), 796, 324, { size: 13.5, font: 'sans', color: K.hi });
        // the expansions in the dual basis psi_1, psi_2, psi_3
        const e1 = 1 - 0.6 * k, e2 = 0.4 + 0.6 * k;
        fade(ctx, e1, () => tx(ctx, 'T′(φ_{1}) = 4ψ_{1} + 5ψ_{2} + 6ψ_{3}', 664, 362, { size: 16, color: r === 0 ? K.hi : C.GREY_A }));
        fade(ctx, e2 * (0.35 + 0.65 * p.b), () => tx(ctx, 'T′(φ_{2}) = 7ψ_{1} + 8ψ_{2} + 9ψ_{3}', 664, 392, { size: 16, color: r === 1 ? K.hi : C.GREY_A }));
        tx(ctx, 'ψ_{1}, ψ_{2}, ψ_{3} read off x, y, z;   φ_{1}, φ_{2} read off the two slots of R^{2}', 664, 426, { size: 13, font: 'sans', color: C.GREY_B });
        tx(ctx, 'check at (1, 1, 1):  T(1, 1, 1) = (15, 24),  15 = 4 + 5 + 6,  24 = 7 + 8 + 9', 664, 452, { size: 13.5, color: K.s });
      });

      // ---- right, later: 3F.15
      fade(ctx, p.right, () => {
        panel(ctx, 392, 50, 544, 422, { title: '3F.15:  (Tp)(x) = x^{2}p(x) + p″(x),  tested on p = x^{3}', color: K.p });
        const ea = 1 - 0.45 * p.pb, eb = 0.4 + 0.6 * p.pb;
        fade(ctx, ea, () => {
          GA.draw(ctx);
          tx(ctx, '(a)  φ(q) = q′(4)', GA.x + 54, GA.y - 6, { size: 13.5, font: 'sans', color: K.phi });
          curve(ctx, GA, Tp, 0, 4.8, K.p, { width: 2.6 });
          tx(ctx, 'Tp = x^{5} + 6x', GA.X(2.0), GA.Y(450), { size: 14, color: K.p });
          // tangent at x = 4: slope 1286 through (4, 1048)
          clipP(ctx, GA, () => seg(ctx, GA.X(3.35), GA.Y(1048 - 0.65 * 1286), GA.X(4.65), GA.Y(1048 + 0.65 * 1286), K.phi, { width: 2.2 }));
          seg(ctx, GA.X(4), GA.Y(0), GA.X(4), GA.Y(1048), C.GREY_C, { width: 1.2, dash: [4, 4] });
          dot(ctx, GA.X(4), GA.Y(1048), K.phi, 5);
          tx(ctx, 'slope (Tp)′(4) = 1286', GA.X(3.95), GA.Y(1560), { size: 13.5, color: K.phiA, align: 'right' });
        });
        fade(ctx, eb, () => {
          GB.draw(ctx);
          tx(ctx, '(b)  φ(q) = ∫_{0}^{1} q', GB.x + 70, GB.y - 6, { size: 13.5, font: 'sans', color: K.phi });
          clipP(ctx, GB, () => {
            ctx.save(); ctx.beginPath(); ctx.moveTo(GB.X(0), GB.Y(0));
            for (let i = 0; i <= 80; i++) { const x = i / 80; ctx.lineTo(GB.X(x), GB.Y(Tp(x))); }
            ctx.lineTo(GB.X(1), GB.Y(0)); ctx.closePath();
            ctx.globalAlpha *= 0.28 * (0.3 + 0.7 * p.pb); ctx.fillStyle = K.s; ctx.fill(); ctx.restore();
          });
          curve(ctx, GB, x => x * x * x, 0, 1.2, K.p, { width: 1.8, dash: [5, 4] });
          curve(ctx, GB, Tp, 0, 1.2, K.p, { width: 2.6 });
          seg(ctx, GB.X(1), GB.Y(0), GB.X(1), GB.Y(7), C.GREY_C, { width: 1.2, dash: [4, 4] });
          tx(ctx, 'Tp', GB.X(1.06), GB.Y(6.2), { size: 14, color: K.p, align: 'right' });
          tx(ctx, 'p = x^{3}', GB.X(1.17), GB.Y(1.4), { size: 13.5, color: K.p, align: 'right' });
          fade(ctx, p.pb, () => tx(ctx, 'area 19/6', GB.X(0.66), GB.Y(1.2), { size: 14.5, color: K.s, bold: true }));
        });
        // formulas
        fade(ctx, ea, () => {
          tx(ctx, '(a)  (T′(φ))(p) = φ(Tp) = (Tp)′(4)', 664, 322, { size: 15, color: K.phiA });
          tx(ctx, '(x^{2}p + p″)′ = 2x p + x^{2}p′ + p‴', 664, 346, { size: 15, color: C.GREY_A });
          tx(ctx, 'at x = 4:   8p(4) + 16p′(4) + p‴(4)', 664, 370, { size: 15.5, color: K.hi });
          tx(ctx, 'p = x^{3}:   8 · 64 + 16 · 48 + 6 = 1286', 664, 394, { size: 14, color: K.s });
        });
        fade(ctx, eb, () => {
          tx(ctx, '(b)  (T′(φ))(x^{3}) = ∫_{0}^{1} (x^{5} + 6x) dx', 664, 428, { size: 15, color: K.phiA });
          tx(ctx, '= [x^{6}/6 + 3x^{2}]_{0}^{1} = 1/6 + 3 = 19/6', 664, 453, { size: 15, color: p.pb > 0.5 ? K.hi : C.GREY_A });
        });
      });
    }, { id: 0, b: 0, k2: 0, right: 0, pb: 0 });
    const n = F.note(s, "Confirms T → T′ is a functorial linear map L(V, W) → L(W′, V′).");
    s.step("3F.12-3F.13: ((S+T)′(φ))(v) = φ(Sv+Tv) = φ(Sv)+φ(Tv) = (S′(φ)+T′(φ))(v); (I<sub>V</sub>)′(φ) = φ ∘ I<sub>V</sub> = φ, so (I<sub>V</sub>)′ = I<sub>V′</sub>.", t => {
      t.to(L, { id: 1 }, { dur: 1 });
      F.say(t, n, "Confirms T → T′ is a functorial linear map L(V, W) → L(W′, V′).");
    });
    s.step('3F.14: T(x,y,z) = (4x+5y+6z, 7x+8y+9z); φ<sub>1</sub>, φ<sub>2</sub> extract slots 1, 2 of R<sup>2</sup>', t => {
      t.to(L, { b: 1 }, { dur: 1 });
      F.say(t, n, "(T′(φ_{1}))(x,y,z) = φ_{1}(T(x,y,z)) = 4x + 5y + 6z = (4 ψ_{1} + 5 ψ_{2} + 6 ψ_{3})(x,y,z).");
    });
    s.step("3F.14 Similarly (T′(φ<sub>2</sub>))(x,y,z) = 7x + 8y + 9z = (7 ψ<sub>1</sub> + 8 ψ<sub>2</sub> + 9 ψ<sub>3</sub>)(x,y,z)", t => {
      t.to(L, { k2: 1 }, { dur: 1 });
      F.say(t, n, "Notice columns of M(T′) = [[4,7],[5,8],[6,9]] are the rows of M(T) = [[4,5,6],[7,8,9]].");
    });
    s.step("3F.15(a): Given (Tp)(x) = x<sup>2</sup> p(x) + p″(x) and φ(q) = q′(4), compute (T′(φ))(p) = φ(Tp) = (Tp)′(4).", t => {
      t.to(L, { right: 1 }, { dur: 1.1 });
      F.say(t, n, "Product rule: (x^{2} p + p″)′(x) = 2x p(x) + x^{2} p′(x) + p‴(x) → at x=4: 8 p(4) + 16 p′(4) + p‴(4).");
    });
    s.step("3F.15(b): With φ(q) = ∫<sub>0</sub><sup>1</sup> q, evaluate (T′(φ))(x<sup>3</sup>) = φ(T(x<sup>3</sup>)) = ∫<sub>0</sub><sup>1</sup> (x<sup>2</sup> * x<sup>3</sup> + 6x).", t => {
      t.to(L, { pb: 1 }, { dur: 1.1 });
      F.say(t, n, 'Integrand is x^{5} + 6x → [x^{6}/6 + 3 x^{2}]_{0}^{1} = 1/6 + 3 = 19/6.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3F.16 to 3F.18
  (function () {
    if (!document.getElementById('s-3f16-3f18-dual-functor-iso')) return;
    const s = new Scene('#s-3f16-3f18-dual-functor-iso');
    F.title(s, 'Exercises 3F.16-3F.18: T′ detects T, T′ is invertible exactly when T is, and T ↦ T′ is an isomorphism');
    // 3F.16 picture: W = R^2, Tv = (2, 1), phi(x, y) = (x + y)/3 so phi(Tv) = 1
    const PW = plane({ x: 150, y: 84, w: 230, h: 200, xr: [-1.2, 3.4], yr: [-1.2, 3.2], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3F.16
      fade(ctx, 1 - 0.4 * p.e2, () => {
        panel(ctx, 24, 50, 444, 422, { title: '3F.16:  T′ = 0 ⇔ T = 0  when W is finite-dimensional', color: K.phi });
        blob(ctx, 84, 190, 44, 70, K.v);
        tx(ctx, 'V', 84, 106, { size: 17, color: K.v, bold: true });
        const v = [92, 206];
        dot(ctx, ...v, K.v, 5); tx(ctx, 'v', v[0] - 10, v[1] + 2, { size: 15, color: K.v, align: 'right' });
        PW.draw(ctx);
        tx(ctx, 'W = R^{2}', PW.X(3.3), PW.Y(2.95), { size: 15, color: K.w, align: 'right', bold: true });
        const O = [PW.X(0), PW.Y(0)], Tv = [PW.X(2), PW.Y(1)];
        // null phi and the level line phi = 1
        fade(ctx, p.phi, () => {
          clipP(ctx, PW, () => {
            seg(ctx, PW.X(-2), PW.Y(2), PW.X(2), PW.Y(-2), K.phi, { width: 1.6, dash: [6, 5] });
            seg(ctx, PW.X(-1), PW.Y(4), PW.X(4), PW.Y(-1), K.phi, { width: 2.2 });
          });
          tx(ctx, 'null φ', PW.X(1.2), PW.Y(-0.85), { size: 13.5, color: K.phiA, align: 'left' });
          tx(ctx, 'φ = 1', PW.X(0.3), PW.Y(2.95), { size: 13.5, color: K.phiA, align: 'left' });
        });
        bow(ctx, v[0] + 8, v[1] - 6, Tv[0] - 6, Tv[1] + 3, K.T, { bend: -30, width: 2, head: 8 });
        tx(ctx, 'T', 196, 166, { size: 15, color: K.T });
        vec(ctx, ...O, ...Tv, K.w, { width: 3 });
        tx(ctx, 'Tv = (2, 1)', 284, 214, { size: 14.5, color: K.w });
        // the scalar line F
        const fy = 318, f0 = 250, f1 = 360;
        seg(ctx, 180, fy, 440, fy, C.GREY_B, { width: 1.6 });
        tx(ctx, 'F', 452, fy, { size: 16, color: K.s, bold: true });
        [[0, f0], [1, f1]].forEach(([c, x]) => { seg(ctx, x, fy - 6, x, fy + 6, C.GREY_B, { width: 1.6 }); tx(ctx, String(c), x, fy + 16, { size: 14, color: K.s }); });
        fade(ctx, p.phi, () => {
          bow(ctx, Tv[0] + 4, Tv[1] + 6, f1, fy - 6, K.phi, { bend: -36, width: 2, head: 8 });
          tx(ctx, 'φ', 384, 252, { size: 15, color: K.phi });
          dot(ctx, f1, fy, K.hi, 5);
        });
        fade(ctx, p.comp, () => {
          bow(ctx, v[0] + 2, v[1] + 10, f1 - 5, fy + 3, K.hi, { bend: 40, width: 2.2, head: 9, dash: [7, 5] });
          tx(ctx, 'T′(φ) = φ ∘ T', 112, 300, { size: 14.5, color: K.hi });
        });
        // text
        tx(ctx, '(⇐)  T = 0:  (T′(φ))(v) = φ(0) = 0 for every φ, v', 246, 348, { size: 14, color: C.GREY_A });
        tx(ctx, '(⇒)  if T ≠ 0, pick v with Tv ≠ 0', 246, 372, { size: 14, color: K.w });
        fade(ctx, 0.3 + 0.7 * p.phi, () => {
          tx(ctx, 'Exercise 3F.3 in W: some φ ∈ W′ has φ(Tv) = 1', 246, 396, { size: 14, color: K.phiA });
          tx(ctx, 'here φ(x, y) = (x + y)/3, and φ(2, 1) = 1', 246, 418, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
        fade(ctx, 0.3 + 0.7 * p.comp, () => tx(ctx, '(T′(φ))(v) = φ(Tv) = 1 ≠ 0,  so T′(φ) ≠ 0 and T′ ≠ 0', 246, 448, { size: 14.5, color: K.hi }));
      });

      // ---- right top: 3F.17
      fade(ctx, (0.55 + 0.45 * p.e2) * (1 - 0.4 * p.e3), () => {
        panel(ctx, 484, 50, 452, 222, { title: '3F.17:  T invertible ⇔ T′ invertible', color: K.T });
        fade(ctx, 1 - p.chain, () => {
          const A = [530, 112], B = [660, 112], A2 = [530, 222], B2 = [660, 222];
          tx(ctx, 'V', ...A, { size: 17, color: K.v, bold: true }); tx(ctx, 'W', ...B, { size: 17, color: K.w, bold: true });
          tx(ctx, 'V′', ...A2, { size: 17, color: K.phi, bold: true }); tx(ctx, 'W′', ...B2, { size: 17, color: K.phi, bold: true });
          bow(ctx, A[0] + 16, A[1] - 6, B[0] - 16, B[1] - 6, K.T, { bend: -16, width: 2, head: 8 }); tx(ctx, 'T', 595, 86, { size: 14.5, color: K.T });
          bow(ctx, B[0] - 16, B[1] + 6, A[0] + 16, A[1] + 6, K.T, { bend: -16, width: 2, head: 8, dash: [5, 4] }); tx(ctx, 'S = T^{-1}', 595, 140, { size: 14, color: K.T });
          bow(ctx, B2[0] - 18, B2[1] - 6, A2[0] + 18, A2[1] - 6, K.phi, { bend: 16, width: 2, head: 8 }); tx(ctx, 'T′', 595, 194, { size: 14.5, color: K.phiA });
          bow(ctx, A2[0] + 18, A2[1] + 6, B2[0] - 18, B2[1] + 6, K.phi, { bend: 16, width: 2, head: 8, dash: [5, 4] }); tx(ctx, 'S′', 595, 250, { size: 14.5, color: K.phiA });
          seg(ctx, 530, 132, 530, 202, C.GREY_D, { width: 1.2, dash: [3, 4] }); seg(ctx, 660, 132, 660, 202, C.GREY_D, { width: 1.2, dash: [3, 4] });
          tx(ctx, 'ST = I_{V},  TS = I_{W}', 815, 100, { size: 14.5, color: K.T });
          tx(ctx, '3.120(c) and 3F.13 give', 815, 128, { size: 13, font: 'sans', color: C.GREY_B });
          tx(ctx, 'T′S′ = (ST)′ = I_{V′}', 815, 158, { size: 15, color: K.phiA });
          tx(ctx, 'S′T′ = (TS)′ = I_{W′}', 815, 186, { size: 15, color: K.phiA });
          tx(ctx, '(T′)^{-1} = (T^{-1})′', 815, 222, { size: 15.5, color: K.hi });
          tx(ctx, 'any dimension', 815, 248, { size: 13, font: 'sans', color: C.GREY_B });
        });
        fade(ctx, p.chain, () => {
          tx(ctx, 'T invertible  ⇔  T injective and T surjective   (3.63)', 710, 98, { size: 14.5, color: K.T });
          node(ctx, 586, 140, 140, 30, 'T injective', K.T);
          node(ctx, 586, 182, 140, 30, 'T surjective', K.T);
          node(ctx, 834, 140, 150, 30, 'T′ surjective', K.phi);
          node(ctx, 834, 182, 150, 30, 'T′ injective', K.phi);
          seg(ctx, 660, 140, 755, 140, K.hi, { width: 2 }); seg(ctx, 660, 182, 755, 182, K.hi, { width: 2 });
          tx(ctx, '3.131', 708, 128, { size: 13, font: 'sans', color: K.hi });
          tx(ctx, '3.129', 708, 170, { size: 13, font: 'sans', color: K.hi });
          tx(ctx, 'T′ invertible  ⇔  T′ surjective and T′ injective   (3.63)', 710, 226, { size: 14.5, color: K.phiA });
          tx(ctx, 'V, W finite-dimensional', 710, 252, { size: 13, font: 'sans', color: C.GREY_B });
        });
      });

      // ---- right bottom: 3F.18
      fade(ctx, 0.55 + 0.45 * p.e3, () => {
        panel(ctx, 484, 284, 452, 188, { title: '3F.18:  Φ(T) = T′ from L(V, W) to L(W′, V′)', color: K.s });
        tx(ctx, 'T ∈ L(R^{3}, R^{2}),  dim 6', 576, 328, { size: 14, color: K.T });
        matrix(ctx, 522, 348, [['4', '5', '6'], ['7', '8', '9']], { cw: 36, ch: 28, size: 15, bg: () => (p.e3 > 0.5 ? K.T : null) });
        vec(ctx, 640, 376, 712, 376, K.s, { width: 2.4, head: 9 }); tx(ctx, 'Φ', 676, 362, { size: 15, color: K.s });
        tx(ctx, 'T′ ∈ L((R^{2})′, (R^{3})′),  dim 6', 812, 328, { size: 14, color: K.phiA });
        matrix(ctx, 776, 342, [['4', '7'], ['5', '8'], ['6', '9']], { cw: 36, ch: 23, size: 14.5, bg: () => (p.e3 > 0.5 ? K.phi : null) });
        fade(ctx, 0.35 + 0.65 * p.e3, () => {
          tx(ctx, 'Φ is linear by 3F.12, and null Φ = {0} by 3F.16', 710, 430, { size: 14, color: C.GREY_A });
          tx(ctx, 'dim L(V, W) = (dim V)(dim W) = (dim W′)(dim V′) = dim L(W′, V′)', 710, 455, { size: 14, color: K.hi });
        });
      });
    }, { phi: 0, comp: 0, e2: 0, chain: 0, e3: 0 });
    const n = F.note(s, "Pick v ∈ V with Tv ≠ 0 in W; by Exercise 3F.3 on fin-dim W, exists φ ∈ W′ with φ(Tv) = 1.");
    s.step("3F.16 (⇐): T = 0 ⇒ T′(φ) = φ ∘ 0 = 0; for (⇒) contrapositive, assume T ≠ 0 (note that W is finite-dimensional).", t => {
      t.to(L, { phi: 1 }, { dur: 1 });
      F.say(t, n, "Pick v ∈ V with Tv ≠ 0 in W; by Exercise 3F.3 on fin-dim W, exists φ ∈ W′ with φ(Tv) = 1.");
    });
    s.step("3F.16 Then (T′(φ))(v) = φ(Tv) = 1 ≠ 0, so T′(φ) ≠ 0 ⇒ T′ ≠ 0", t => {
      t.to(L, { comp: 1 }, { dur: 1 });
      F.say(t, n, "(Equivalently when V, W fin-dim: dim range T′ = dim range T by 3.130a.)");
    });
    s.step('3F.17 (⇒) Valid in all dimensions: if ST = I<sub>V</sub> and TS = I<sub>W</sub>, apply 3.120(c) and 3F.13', t => {
      t.to(L, { e2: 1 }, { dur: 1 });
      F.say(t, n, "T′ S′ = (ST)′ = I_{V′} and S′ T′ = (TS)′ = I_{W′} → T′ is invertible with inverse S′ = (T^{−1})′.");
    });
    s.step("3F.17 (⇐) On fin-dim V, W: T′ invertible ⇔ T′ inj & T′ surj (3.63) ⇔ T surj & T inj (3.129, 3.131) ⇔ T invertible.", t => {
      t.to(L, { chain: 1 }, { dur: 1 });
      F.say(t, n, 'Clean two-way bridge between primal and dual invertibility.');
    });
    s.step("3F.18 Define Φ : L(V, W) → L(W′, V′) by Φ(T) = T′ (linear by 3F.12, injective by 3F.16).", t => {
      t.to(L, { e3: 1 }, { dur: 1 });
      F.say(t, n, "By 3.72 & 3.111, dim L(V,W) = (dim V)(dim W) = (dim V′)(dim W′) = dim L(W′,V′), so Φ is an isomorphism.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3F.19 and 3F.20
  (function () {
    if (!document.getElementById('s-3f19-3f20-double-annihilator')) return;
    const s = new Scene('#s-3f19-3f20-double-annihilator');
    F.title(s, 'Exercises 3F.19-3F.20: U^{0} is the set of φ with U ⊆ null φ, and U is the common zero set of U^{0}');
    // V = R^3 drawn in perspective; U = span(u_1) with u_1 = e_2; v = (0.3, 0.5, 1); w_3 = e_1.
    const P = view3(272, 262, 118);
    const e1 = [1, 0, 0], e2 = [0, 1, 0], e3 = [0, 0, 1];
    const nth = th => [Math.cos(th), 0, Math.sin(th)];
    const vv = [0.3, 0.5, 1];
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 24, 50, 500, 422, { title: 'V = R^{3}:  U is a line,  null spaces of φ ∈ U^{0} are planes through U', color: K.U });
      axes3(ctx, P, 1.7, null);
      // a functional not in U^0: its null plane meets U only at 0
      fade(ctx, 0.9 * (1 - p.pencil), () => {
        sheet(ctx, P, e1, e3, K.bad, { ra: 1.1, rb: 1.05, alpha: 0.07, dash: [5, 4], width: 1.2 });
        const q = P([0, 0, 1.05]);
        tx(ctx, 'null ψ,  ψ ∉ U^{0}', q[0] + 8, q[1] - 12, { size: 13.5, color: K.bad, align: 'left' });
      });
      // the pencil of planes through U
      const thetas = [Math.PI / 3, 2 * Math.PI / 3, 0];
      thetas.forEach((th, i) => {
        const a = i === 0 ? 1 : p.pencil * (1 - 0.75 * p.ext);
        fade(ctx, a, () => sheet(ctx, P, nth(th), e2, K.phi, { ra: 1.05, rb: 1.5, alpha: 0.1, width: 1.3 }));
      });
      fade(ctx, 1 - p.ext, () => {
        const q = P(add(mul(nth(Math.PI / 3), 1.05), mul(e2, 1.5)));
        tx(ctx, 'null φ ⊇ U', q[0] + 6, q[1] + 2, { size: 13.5, color: K.phiA, align: 'left' });
      });
      // null phi_{m+1} = span(u_1, w_3) and its level plane phi_{m+1} = 1
      fade(ctx, p.ext, () => {
        sheet(ctx, P, e1, e2, K.phi, { ra: 1.05, rb: 1.5, alpha: 0.18, width: 2 });
        const q = P([1.05, 1.5, 0]);
        tx(ctx, 'null φ_{2} = span(u_{1}, w_{3})', q[0] + 4, q[1] + 16, { size: 13.5, color: K.phiA, align: 'right' });
      });
      fade(ctx, p.sep, () => {
        sheet(ctx, P, e1, e2, K.phiA, { ra: 1.05, rb: 1.5, alpha: 0, width: 1.2, dash: [5, 5], c: [0, 0, 1] });
        const q = P([-1.05, -1.5, 1]);
        tx(ctx, 'φ_{2} = 1', q[0] + 6, q[1] - 12, { size: 13.5, color: K.phiA, align: 'left' });
      });
      // U itself
      const Ue = line3(ctx, P, e2, 1.65, p.pencil > 0.5 ? K.hi : K.U, { width: 4 });
      tx(ctx, p.sep > 0.5 ? 'U = Z' : (p.pencil > 0.5 ? 'U ⊆ Z' : 'U'), Ue[0] - 4, Ue[1] - 14, { size: 16, color: p.pencil > 0.5 ? K.hi : K.U, bold: true });
      fade(ctx, p.pencil * (1 - p.vec), () => {
        const q = P([0, -0.9, 0]);
        dot(ctx, q[0], q[1], K.v, 5); tx(ctx, 'u', q[0], q[1] + 16, { size: 15, color: K.v });
      });
      // the basis u_1, v, w_3
      fade(ctx, p.vec, () => {
        const o = P([0, 0, 0]);
        const a = arrow3(ctx, P, [0, 0, 0], e2, K.U, { width: 3 });
        tx(ctx, 'u_{1}', a[0] - 2, a[1] + 17, { size: 15, color: K.U });
        const b = arrow3(ctx, P, [0, 0, 0], vv, p.sep > 0.5 ? K.bad : K.v, { width: 3 });
        tx(ctx, 'v', b[0] + 10, b[1] - 4, { size: 16, color: p.sep > 0.5 ? K.bad : K.v, align: 'left' });
        dot(ctx, o[0], o[1], C.GREY_B, 3);
      });
      fade(ctx, p.ext, () => {
        const c = arrow3(ctx, P, [0, 0, 0], e1, C.GREY_A, { width: 2.6 });
        tx(ctx, 'w_{3}', c[0] - 10, c[1] + 6, { size: 15, color: C.GREY_A, align: 'right' });
      });
      fade(ctx, p.sep, () => {
        const top = P(vv), foot = P([0.3, 0.5, 0]);
        seg(ctx, ...top, ...foot, K.hi, { width: 2, dash: [4, 4] });
        dot(ctx, foot[0], foot[1], K.hi, 3.5);
        tx(ctx, 'height 1', foot[0] + 8, (top[1] + foot[1]) / 2 + 14, { size: 13.5, font: 'sans', color: K.hi, align: 'left' });
        cross(ctx, top[0] + 30, top[1] + 12, 6, K.bad);
        tx(ctx, 'v ∉ Z', top[0] + 42, top[1] + 12, { size: 14.5, color: K.bad, align: 'left' });
      });
      tx(ctx, 'in the picture m = 1 and n = 3', 274, 456, { size: 13, font: 'sans', color: C.GREY_C });

      // ---- right: the logic
      panel(ctx, 540, 50, 396, 422, { title: 'the annihilator U^{0} and its zero set Z', color: K.phi });
      fade(ctx, 1 - 0.45 * p.zset, () => {
        tx(ctx, 'U^{0} = {φ ∈ V′ : φ(u) = 0 for all u ∈ U}', 738, 96, { size: 15, color: K.phiA });
        tx(ctx, '= {φ ∈ V′ : U ⊆ null φ}', 738, 122, { size: 15, color: K.hi });
        tx(ctx, 'u ∈ null φ  means  φ(u) = 0   (3.11)', 738, 148, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, (0.3 + 0.7 * p.zset) * (1 - 0.45 * p.vec), () => {
        tx(ctx, 'Z = {v ∈ V : φ(v) = 0 for every φ ∈ U^{0}}', 738, 190, { size: 15, color: C.GREY_A });
        tx(ctx, '= the intersection of all null φ, φ ∈ U^{0}', 738, 214, { size: 14, color: C.GREY_A });
        tx(ctx, 'u ∈ U  ⇒  φ(u) = 0 for φ ∈ U^{0}  ⇒  U ⊆ Z', 738, 240, { size: 14.5, color: p.zset > 0.5 ? K.hi : C.GREY_A });
      });
      fade(ctx, 0.3 + 0.7 * p.vec, () => {
        tx(ctx, 'v ∉ U = span(u_{1}, .., u_{m}):  u_{1}, .., u_{m}, v independent', 738, 282, { size: 13.5, color: K.v });
        const hs = ['u_{1}', '..', 'u_{m}', 'v', 'w_{m+2}', '..', 'w_{n}'];
        const col = i => (i < 3 ? K.U : i === 3 ? K.v : C.GREY_A);
        hs.forEach((h, i) => tx(ctx, h, 614 + i * 44 + 19, 312, { size: 14, color: col(i) }));
      });
      fade(ctx, 0.3 + 0.7 * p.ext, () => {
        tx(ctx, 'φ_{m+1}', 606, 346, { size: 15, color: K.phi, align: 'right' });
        slots(ctx, 614, 328, ['0', '..', '0', '1', '0', '..', '0'], {
          cw: 38, ch: 34, gap: 6, size: 15,
          color: i => (i < 3 ? K.U : i === 3 ? (p.sep > 0.5 ? K.hi : K.v) : C.GREY_C),
          fill: i => (i < 3 ? K.U : i === 3 ? K.hi : C.GREY_D)
        });
        tx(ctx, 'dual basis: φ_{j} is 1 at the j-th basis vector, 0 at the rest', 738, 384, { size: 13, font: 'sans', color: C.GREY_B });
        tx(ctx, 'φ_{m+1} = 0 on u_{1}, .., u_{m}  ⇒  φ_{m+1} ∈ U^{0}', 738, 410, { size: 14.5, color: K.phiA });
      });
      fade(ctx, 0.3 + 0.7 * p.sep, () => tx(ctx, 'φ_{m+1}(v) = 1 ≠ 0  ⇒  v ∉ Z;  so Z ⊆ U and Z = U', 738, 442, { size: 14.5, color: p.sep > 0.5 ? K.hi : C.GREY_A }));
    }, { pencil: 0, zset: 0, vec: 0, ext: 0, sep: 0 });
    const n = F.note(s, "Therefore 'φ(u) = 0 for all u ∈ U' is verbatim 'U ≤ null φ' → U^{0} = {φ ∈ V' : U ≤ null φ}.");
    s.step('3F.19 By Definition 3.11, u ∈ null φ means φ(u) = 0', t => {
      F.say(t, n, "Therefore 'φ(u) = 0 for all u ∈ U' is verbatim 'U ≤ null φ' → U^{0} = {φ ∈ V' : U ≤ null φ}.");
    });
    s.step('3F.20 Let Z = {v ∈ V : φ(v) = 0 for every φ ∈ U<sup>0</sup>}; first check U ≤ Z', t => {
      t.to(L, { pencil: 1, zset: 1 }, { dur: 1.1 });
      F.say(t, n, 'If u ∈ U, then by Definition 3.121 every φ ∈ U^{0} satisfies φ(u) = 0, so u lies in Z.');
    });
    s.step('3F.20 Reverse inclusion Z ≤ U (contrapositive): pick any v ∈ V with v not in U', t => {
      t.to(L, { vec: 1 }, { dur: 1 });
      F.say(t, n, 'Choose a basis u_{1}, …, u_{m} of U; since v not in span(u_{1}, …, u_{m}) = U, list u_{1}, …, u_{m}, v is linearly independent.');
    });
    s.step('3F.20 Extend u<sub>1</sub>, …, u<sub>m</sub>, v to a basis u<sub>1</sub>, …, u<sub>m</sub>, v, w<sub>m+2</sub>, …, w<sub>n</sub> of fin-dim V (2.32), with dual basis φ<sub>1</sub>, …, φ<sub>n</sub>.', t => {
      t.to(L, { ext: 1 }, { dur: 1.1 });
      F.say(t, n, 'Look at φ_{m+1} (dual to v): φ_{m+1}(u_{k}) = 0 for k = 1, …, m ⇒ φ_{m+1} vanishes on U, so φ_{m+1} ∈ U^{0}.');
    });
    s.step('3F.20 Yet φ<sub>m+1</sub>(v) = 1 ≠ 0, witnessing that v does not belong to Z → Z ≤ U → U = Z', t => {
      t.to(L, { sep: 1 }, { dur: 1.1 });
      F.say(t, n, 'Every subspace U of fin-dim V is the common zero set of the linear functionals in its annihilator U^{0}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3F.21
  (function () {
    if (!document.getElementById('s-3f21-order-reversing-bijection')) return;
    const s = new Scene('#s-3f21-order-reversing-bijection');
    F.title(s, 'Exercise 3F.21: W^{0} ⊆ U^{0} exactly when U ⊆ W, so U ↦ U^{0} reverses inclusion and is one-to-one');
    // V = R^3: U = span(e_2), W = span(e_1, e_2).  V' = R^3 in the dual basis psi_1, psi_2, psi_3:
    // U^0 = span(psi_1, psi_3), W^0 = span(psi_3).  Counterexample: u* = (0, 0.6, 1) not in W,
    // span(u*)^0 = span(psi_1, psi_2 - 0.6 psi_3), which misses psi_3.
    const PV = view3(246, 206, 80), PD = view3(712, 206, 80);
    const e1 = [1, 0, 0], e2 = [0, 1, 0], e3 = [0, 0, 1], us = [0, 0.6, 1];
    const L = F.layer(s, (ctx, p) => {
      const main = 1 - p.alt;
      // ---- V
      panel(ctx, 24, 50, 448, 310, { title: 'V = R^{3}:   U ⊆ W', color: K.U });
      axes3(ctx, PV, 1.4, null);
      sheet(ctx, PV, e1, e2, K.U, { ra: 1.05, rb: 1.45, alpha: p.inW > 0.5 && p.alt < 0.5 ? 0.26 : 0.15, width: p.inW > 0.5 && p.alt < 0.5 ? 2.4 : 1.5 });
      const qW = PV([1.05, 1.45, 0]);
      tx(ctx, p.two < 0.5 || p.alt > 0.5 ? 'W = null φ' : 'W', qW[0] + 6, qW[1] + 4, { size: 15, color: K.U, align: 'left', bold: true });
      fade(ctx, main, () => {
        const ue = line3(ctx, PV, e2, 1.6, K.U, { width: 4 });
        tx(ctx, 'U', ue[0] - 2, ue[1] - 14, { size: 16, color: K.U, bold: true });
      });
      fade(ctx, p.two * main, () => {
        const q = PV([0, 0.8, 0]);
        dot(ctx, q[0], q[1], p.inW > 0.5 ? K.hi : K.v, 6);
        tx(ctx, p.inW > 0.5 ? 'u ∈ W' : 'u', q[0] + 2, q[1] - 16, { size: 15, color: p.inW > 0.5 ? K.hi : K.v });
      });
      fade(ctx, p.alt, () => {
        line3(ctx, PV, us, 1.15, K.bad, { width: 3, dash: [7, 5] });
        const q = PV(us);
        dot(ctx, q[0], q[1], K.bad, 6);
        tx(ctx, 'u ∈ U, u ∉ W', q[0] + 10, q[1] - 6, { size: 14.5, color: K.bad, align: 'left' });
        const r = PV([0, 0, 0]), f = PV([0, 0.6, 0]);
        seg(ctx, q[0], q[1], f[0], f[1], K.hi, { width: 1.6, dash: [4, 4] });
        tx(ctx, 'dual functional φ:  0 on W,  1 at u', 248, 340, { size: 14, color: K.phiA });
        dot(ctx, r[0], r[1], C.GREY_B, 2.5);
      });
      fade(ctx, main, () => {
        const msg = p.alt > 0.5 ? '' : p.inW > 0.5 ? '3F.20 for W:  W = {v : φ(v) = 0 for all φ ∈ W^{0}}' :
          p.two > 0.5 ? 'φ(u) = 0 for every φ ∈ W^{0}' : 'u ∈ U ⊆ W = null φ,  so φ(u) = 0';
        tx(ctx, msg, 248, 340, { size: 14, color: p.inW > 0.5 ? K.hi : C.GREY_A });
      });

      // ---- V'
      panel(ctx, 488, 50, 448, 310, { title: 'V′ = (R^{3})′:   W^{0} ⊆ U^{0}', color: K.phi });
      axes3(ctx, PD, 1.4, ['ψ_{1}', 'ψ_{2}', 'ψ_{3}']);
      fade(ctx, main, () => {
        sheet(ctx, PD, e1, e3, K.phi, { ra: 1.05, rb: 1.1, alpha: p.two > 0.5 ? 0.24 : 0.14, width: 1.6 });
        const q = PD([-1.05, 0, -1.1]);
        tx(ctx, 'U^{0}', q[0] + 8, q[1] - 10, { size: 15, color: K.phiA, align: 'left', bold: true });
      });
      const we = line3(ctx, PD, e3, 1.3, p.two > 0.5 && p.alt < 0.5 ? K.hi : K.phi, { width: 4 });
      tx(ctx, 'W^{0}', we[0] + 10, we[1] + 26, { size: 15, color: K.phiA, align: 'left', bold: true });
      const ph = PD([0, 0, 1]);
      dot(ctx, ph[0], ph[1], p.alt > 0.5 ? K.bad : K.hi, 6);
      tx(ctx, 'φ', ph[0] - 10, ph[1] - 2, { size: 16, color: p.alt > 0.5 ? K.bad : K.hi, align: 'right' });
      fade(ctx, p.alt, () => {
        sheet(ctx, PD, e1, [0, 1, -0.6], K.bad, { ra: 1.05, rb: 1.2, alpha: 0.1, width: 1.6, dash: [6, 4] });
        const q = PD([0, 1.2, -0.72]);
        tx(ctx, 'U^{0}', q[0] + 8, q[1] + 4, { size: 15, color: K.bad, align: 'left', bold: true });
        tx(ctx, 'φ ∈ W^{0}  but  φ ∉ U^{0}', 712, 340, { size: 14.5, color: K.bad });
      });
      fade(ctx, main, () => {
        const msg = p.alt > 0.5 ? '' : p.two > 0.5 ? 'hypothesis: every φ ∈ W^{0} is in U^{0}' : 'φ ∈ W^{0}  ⇒  φ ∈ U^{0}';
        tx(ctx, msg, 712, 340, { size: 14, color: C.GREY_A });
      });

      // ---- the order-reversing chain
      fade(ctx, 0.55 + 0.45 * p.eq, () => {
        panel(ctx, 24, 370, 912, 102, { color: K.s });
        const xs = [80, 190, 300, 410], top = ['{0}', 'U', 'W', 'V'], bot = ['V′', 'U^{0}', 'W^{0}', '{0}'];
        top.forEach((t, i) => {
          tx(ctx, t, xs[i], 392, { size: 16, color: i === 1 || i === 2 ? K.U : K.v, bold: true });
          tx(ctx, 'dim ' + i, xs[i], 412, { size: 13, font: 'sans', color: K.s });
          tx(ctx, bot[i], xs[i], 440, { size: 16, color: K.phiA, bold: true });
          tx(ctx, 'dim ' + (3 - i), xs[i], 460, { size: 13, font: 'sans', color: K.s });
          if (i < 3) { tx(ctx, '⊆', (xs[i] + xs[i + 1]) / 2, 392, { size: 16, color: C.GREY_A }); tx(ctx, '⊇', (xs[i] + xs[i + 1]) / 2, 440, { size: 16, color: C.GREY_A }); }
        });
        tx(ctx, 'U ↦ U^{0}', 490, 416, { size: 14.5, color: K.phiA });
        seg(ctx, 534, 376, 534, 462, '#2c303b', { width: 1 });
        tx(ctx, '(b)  W^{0} = U^{0}  ⇔  W^{0} ⊆ U^{0} and U^{0} ⊆ W^{0}', 736, 396, { size: 14.5, color: C.GREY_A });
        tx(ctx, '⇔  U ⊆ W and W ⊆ U  ⇔  U = W', 736, 424, { size: 15, color: p.eq > 0.5 ? K.hi : C.GREY_A });
        tx(ctx, 'so different subspaces have different annihilators', 736, 452, { size: 13, font: 'sans', color: C.GREY_B });
      });
    }, { one: 1, two: 0, inW: 0, alt: 0, eq: 0 });
    const n = F.note(s, 'For every u ∈ U, u also lies in W, so φ(u) = 0 → φ ∈ U^{0} → W^{0} ≤ U^{0}.');
    s.step('3F.21(a) (⇐) (Holds in all dimensions): assume U ≤ W and take any φ ∈ W<sup>0</sup>', t => {
      F.say(t, n, 'For every u ∈ U, u also lies in W, so φ(u) = 0 → φ ∈ U^{0} → W^{0} ≤ U^{0}.');
    });
    s.step('3F.21(a) (⇒) (Uses fin-dim V via Exercise 3F.20): assume W<sup>0</sup> ≤ U<sup>0</sup> and take any u ∈ U', t => {
      t.to(L, { two: 1 }, { dur: 1 });
      F.say(t, n, 'For every φ ∈ W^{0}, our hypothesis W^{0} ≤ U^{0} puts φ ∈ U^{0}, so φ(u) = 0.');
    });
    s.step('3F.21(a) By Exercise 3F.20 applied to subspace W (W = {v ∈ V : φ(v) = 0 for all φ ∈ W<sup>0</sup>}), the vector u lies in W.', t => {
      t.to(L, { inW: 1 }, { dur: 1 });
      F.say(t, n, 'Since u ∈ U was arbitrary, U ≤ W.');
    });
    s.step('3F.21(a) Alternative contrapositive proof without 3F.20: if u ∈ U ∖ W, extend a basis of W together with u to a basis of V.', t => {
      t.to(L, { alt: 1 }, { dur: 1.1 });
      F.say(t, n, 'Dual functional to u lies in W^{0} but evaluates to 1 at u ∈ U → not in U^{0}.');
    });
    s.step('3F.21(b) Immediate double-inclusion corollary of Part (a)', t => {
      t.to(L, { alt: 0, eq: 1 }, { dur: 1.1 });
      F.say(t, n, 'W^{0} = U^{0} ⇔ (W^{0} ≤ U^{0} and U^{0} ≤ W^{0}) ⇔ (U ≤ W and W ≤ U) ⇔ U = W.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3F.22
  (function () {
    if (!document.getElementById('s-3f22-annihilator-lattice-laws')) return;
    const s = new Scene('#s-3f22-annihilator-lattice-laws');
    F.title(s, 'Exercise 3F.22: annihilators turn sums into intersections and intersections into sums');
    // (a) U = span(e_2), W = span(e_1): U + W = span(e_1, e_2); U^0 = span(psi_1, psi_3), W^0 = span(psi_2, psi_3).
    // (b) U = span(e_1, e_2), W = span(e_2, e_3): U cap W = span(e_2); U^0 = span(psi_3), W^0 = span(psi_1).
    const A1 = view3(132, 178, 54), A2 = view3(354, 178, 54), B1 = view3(598, 178, 54), B2 = view3(822, 178, 54);
    const e1 = [1, 0, 0], e2 = [0, 1, 0], e3 = [0, 0, 1];
    const L = F.layer(s, (ctx, p) => {
      // ---- (a)
      fade(ctx, 1 - 0.45 * p.eB, () => {
        panel(ctx, 24, 50, 448, 250, { title: '(a)  U, W lines:  (U + W)^{0} = U^{0} ∩ W^{0}', color: K.U });
        axes3(ctx, A1, 1.3, null); axes3(ctx, A2, 1.3, null);
        tx(ctx, 'V', 44, 96, { size: 16, color: K.v, bold: true, align: 'left' });
        tx(ctx, 'V′', 262, 96, { size: 16, color: K.phi, bold: true, align: 'left' });
        seg(ctx, 248, 86, 248, 262, '#2c303b', { width: 1 });
        sheet(ctx, A1, e1, e2, K.U, { ra: 1.05, rb: 1.4, alpha: 0.16 });
        const fr = A1([1.05, 1.0, 0]);
        tx(ctx, 'U + W = null φ', fr[0], fr[1] + 16, { size: 13.5, color: K.U });
        const ue = line3(ctx, A1, e2, 1.45, K.U, { width: 3.4 }), we = line3(ctx, A1, e1, 1.3, K.U, { width: 3.4 });
        tx(ctx, 'U', ue[0] + 2, ue[1] - 12, { size: 15, color: K.U, bold: true });
        tx(ctx, 'W', we[0] - 8, we[1] + 2, { size: 15, color: K.U, bold: true, align: 'right' });
        const uu = A1([0, 0.9, 0]), ww = A1([0.9, 0, 0]), uw = A1([0.9, 0.9, 0]);
        seg(ctx, ...uu, ...uw, K.hi, { width: 1.2, dash: [3, 3] }); seg(ctx, ...ww, ...uw, K.hi, { width: 1.2, dash: [3, 3] });
        dot(ctx, ...uu, K.v, 4.5); dot(ctx, ...ww, K.v, 4.5); dot(ctx, ...uw, K.hi, 5);
        tx(ctx, 'u', uu[0] + 2, uu[1] - 11, { size: 14, color: K.v });
        tx(ctx, 'w', ww[0] + 2, ww[1] - 12, { size: 14, color: K.v });
        tx(ctx, 'u + w', uw[0] + 8, uw[1] - 4, { size: 13.5, color: K.hi, align: 'left' });
        // dual side
        sheet(ctx, A2, e1, e3, K.phi, { ra: 1.0, rb: 1.05, alpha: 0.13 });
        sheet(ctx, A2, e2, e3, K.phi, { ra: 1.3, rb: 1.05, alpha: 0.13 });
        const ce = line3(ctx, A2, e3, 1.2, K.hi, { width: 4 });
        const ql = A2([1.0, 0, -1.05]), qr = A2([0, 1.3, -1.05]);
        tx(ctx, 'U^{0}', ql[0] - 6, ql[1] + 2, { size: 14, color: K.phiA, align: 'right' });
        tx(ctx, 'W^{0}', qr[0] + 6, qr[1] + 4, { size: 14, color: K.phiA, align: 'left' });
        tx(ctx, 'U^{0} ∩ W^{0} = (U + W)^{0}', ce[0], ce[1] - 13, { size: 13.5, color: K.hi });
        tx(ctx, 'φ(u + 0) = φ(0 + w) = 0;    φ(u + w) = 0 + 0', 248, 284, { size: 13.5, color: C.GREY_A });
      });
      // ---- (b) inclusion
      fade(ctx, (0.55 + 0.45 * p.eB) * (1 - 0.3 * p.eC), () => {
        panel(ctx, 488, 50, 448, 250, { title: '(b)  U, W planes:  U^{0} + W^{0} ⊆ (U ∩ W)^{0}', color: K.phi });
        axes3(ctx, B1, 1.3, null); axes3(ctx, B2, 1.3, null);
        tx(ctx, 'V', 508, 96, { size: 16, color: K.v, bold: true, align: 'left' });
        tx(ctx, 'V′', 728, 96, { size: 16, color: K.phi, bold: true, align: 'left' });
        seg(ctx, 712, 86, 712, 262, '#2c303b', { width: 1 });
        sheet(ctx, B1, e1, e2, K.U, { ra: 1.0, rb: 1.3, alpha: 0.13 });
        sheet(ctx, B1, e2, e3, K.U, { ra: 1.3, rb: 1.0, alpha: 0.13 });
        const le = line3(ctx, B1, e2, 1.45, K.hi, { width: 3.6 });
        tx(ctx, 'U ∩ W', le[0] - 4, le[1] - 14, { size: 13.5, color: K.hi });
        const qu = B1([1.0, -1.3, 0]), qw = B1([0, -1.3, 1.0]);
        tx(ctx, 'U = null ψ', qu[0] + 4, qu[1] + 14, { size: 13, color: K.U, align: 'left' });
        tx(ctx, 'W = null θ', qw[0] + 4, qw[1] - 10, { size: 13, color: K.U, align: 'left' });
        const xx = B1([0, 0.75, 0]);
        dot(ctx, ...xx, K.v, 5); tx(ctx, 'x', xx[0] + 2, xx[1] + 14, { size: 14.5, color: K.v });
        // dual side: U^0 = span(psi_3), W^0 = span(psi_1), their sum is the plane (U cap W)^0
        fade(ctx, 0.3 + 0.7 * p.eB, () => {
          sheet(ctx, B2, e1, e3, K.hi, { ra: 1.0, rb: 1.05, alpha: 0.1, width: 1.5 });
          const q = B2([-1.0, 0, -1.05]);
          tx(ctx, '(U ∩ W)^{0}', q[0] + 6, q[1] + 6, { size: 13.5, color: K.hi, align: 'left' });
        });
        const tU = line3(ctx, B2, e3, 1.2, K.phi, { width: 3.4 }), tW = line3(ctx, B2, e1, 1.25, K.phi, { width: 3.4 });
        tx(ctx, 'U^{0}', tU[0] + 8, tU[1] + 2, { size: 14, color: K.phiA, align: 'left' });
        tx(ctx, 'W^{0}', tW[0] - 8, tW[1] + 4, { size: 14, color: K.phiA, align: 'right' });
        fade(ctx, p.eB, () => {
          const a = arrow3(ctx, B2, [0, 0, 0], [0, 0, 0.8], K.phiA, { width: 2.4, head: 8 });
          const b = arrow3(ctx, B2, [0, 0, 0], [0.8, 0, 0], K.phiA, { width: 2.4, head: 8 });
          const c = arrow3(ctx, B2, [0, 0, 0], [0.8, 0, 0.8], K.hi, { width: 2.8, head: 9 });
          tx(ctx, 'ψ', a[0] + 8, a[1] + 6, { size: 14, color: K.phiA, align: 'left' });
          tx(ctx, 'θ', b[0] + 4, b[1] + 13, { size: 14, color: K.phiA, align: 'left' });
          tx(ctx, 'ψ + θ', c[0] - 8, c[1] - 6, { size: 14, color: K.hi, align: 'right' });
        });
        tx(ctx, 'x ∈ U ∩ W:   (ψ + θ)(x) = ψ(x) + θ(x) = 0 + 0', 712, 284, { size: 13.5, color: p.eB > 0.5 ? C.WHITE : C.GREY_A });
      });
      // ---- dimension count
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 24, 310, 912, 162, { color: K.s });
        seg(ctx, 664, 320, 664, 462, '#2c303b', { width: 1 });
        tx(ctx, '(b)  dimension count with n = dim V', 44, 327, { size: 14, font: 'sans', color: K.s, bold: true, align: 'left' });
        tx(ctx, 'n = 3, dim U = dim W = 2, dim(U ∩ W) = 1', 926, 327, { size: 13, font: 'sans', color: C.GREY_B, align: 'right' });
        const rows = [
          [0, 'dim(U^{0} + W^{0}) = dim U^{0} + dim W^{0} - dim(U^{0} ∩ W^{0})', '1 + 1 - 0'],
          [0, '= (n - dim U) + (n - dim W) - dim((U + W)^{0})', '(3 - 2) + (3 - 2) - 0'],
          [1, '= 2n - dim U - dim W - (n - dim U - dim W + dim(U ∩ W))', '6 - 2 - 2 - (3 - 2 - 2 + 1)'],
          [1, '= n - dim(U ∩ W)', '3 - 1 = 2'],
          [2, 'dim((U ∩ W)^{0}) = n - dim(U ∩ W)   (3.125)', '3 - 1 = 2'],
          [2, 'U^{0} + W^{0} ⊆ (U ∩ W)^{0} with equal dimension  ⇒  equal  (2.39)', 'plane = plane']
        ];
        const lev = [p.s1, p.s2, p.s3];
        rows.forEach(([k, a, b], i) => {
          const y = 352 + i * 21 + (i >= 4 ? 4 : 0), on = lev[k];
          fade(ctx, 0.25 + 0.75 * on, () => {
            const col = i === 3 || i === 5 ? K.hi : i === 4 ? K.phiA : C.GREY_A;
            tx(ctx, a, i === 0 || i >= 4 ? 44 : 196, y, { size: 14.5, color: on > 0.5 ? col : C.GREY_B, align: 'left' });
            tx(ctx, b, 800, y, { size: 14, color: on > 0.5 ? K.s : C.GREY_C });
          });
        });
      });
    }, { eB: 0, eC: 0, s1: 0, s2: 0, s3: 0 });
    const n = F.note(s, 'Conversely if φ ∈ U^{0} ∩ W^{0}, then φ(u + w) = φ(u) + φ(w) = 0 + 0 = 0, so φ ∈ (U + W)^{0}.');
    s.step('3F.22(a) (Valid in all dimensions): if φ ∈ (U+W)<sup>0</sup>, testing u+0 and 0+w shows φ ∈ U<sup>0</sup> ∩ W<sup>0</sup>.', t => {
      F.say(t, n, 'Conversely if φ ∈ U^{0} ∩ W^{0}, then φ(u + w) = φ(u) + φ(w) = 0 + 0 = 0, so φ ∈ (U + W)^{0}.');
    });
    s.step('3F.22(b) Step 1 (Inclusion U<sup>0</sup> + W<sup>0</sup> ≤ (U ∩ W)<sup>0</sup>): take ψ + θ ∈ U<sup>0</sup> + W<sup>0</sup> (ψ ∈ U<sup>0</sup>, θ ∈ W<sup>0</sup>).', t => {
      t.to(L, { eB: 1 }, { dur: 1 });
      F.say(t, n, 'For every x ∈ U ∩ W, x lies in U and in W, so (ψ + θ)(x) = ψ(x) + θ(x) = 0 + 0 = 0.');
    });
    s.step("3F.22(b) Step 2 (Compute dim(U<sup>0</sup> + W<sup>0</sup>) via Grassmann's formula 2.43 and Part a): let n = dim V.", t => {
      t.to(L, { eC: 1, s1: 1 }, { dur: 1 });
      F.say(t, n, 'dim(U^{0} + W^{0}) = dim U^{0} + dim W^{0} − dim(U^{0} ∩ W^{0}) = (n − dim U) + (n − dim W) − dim((U + W)^{0}).');
    });
    s.step('3F.22(b) Step 3: Substitute dim((U + W)<sup>0</sup>) = n − dim(U + W) (3.125) and dim(U + W) = dim U + dim W − dim(U ∩ W) (2.43).', t => {
      t.to(L, { s2: 1 }, { dur: 1 });
      F.say(t, n, 'dim(U^{0} + W^{0}) = 2n − dim U − dim W − (n − dim U − dim W + dim(U ∩ W)) = n − dim(U ∩ W).');
    });
    s.step('3F.22(b) Step 4: By Theorem 3.125, dim((U ∩ W)<sup>0</sup>) = n − dim(U ∩ W) as well', t => {
      t.to(L, { s3: 1 }, { dur: 1 });
      F.say(t, n, 'Subspace U^{0} + W^{0} ≤ (U ∩ W)^{0} with equal finite dimension forces U^{0} + W^{0} = (U ∩ W)^{0} (2.39).');
    });
    s.done();
  })();
})();
