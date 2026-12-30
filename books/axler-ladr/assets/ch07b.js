/* Axler, Linear Algebra Done Right 4e, ch07b - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, slots, matrix, fade, clamp, lerp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/norm/singular value green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, f: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI, R2 = Math.SQRT2, R5 = Math.sqrt(5), R10 = Math.sqrt(10), PHI = (1 + R5) / 2;

  // Every scene animates one prop st = 0, 1, .., 4 (the step index). W(p, k) is 1 only at step k,
  // G(p, k) switches on at step k and stays on.
  const W = (p, k) => clamp(1 - Math.abs(p.st - k));
  const G = (p, k) => clamp(p.st - k + 1);

  // Lines of text, one per row: [text, color, size, font].
  function rows(ctx, arr, x, y0, o = {}) {
    const lh = o.lh ?? 27;
    arr.forEach((r, i) => {
      if (!r) return;
      tx(ctx, r[0], x, y0 + i * lh, { size: r[2] || 15, color: r[1] || C.GREY_A, font: r[3] || 'math', align: o.align || 'center' });
    });
  }
  const head = (ctx, str, x, y, color, o = {}) => tx(ctx, str, x, y, Object.assign({ size: 15, font: 'sans', color, bold: true }, o));
  const sans = (ctx, str, x, y, color, o = {}) => tx(ctx, str, x, y, Object.assign({ size: 14, font: 'sans', color: color || C.GREY_B }, o));
  const LP = (ctx, title, color) => panel(ctx, 30, 52, 440, 420, { color: color || C.GREY_D, title, titleColor: color });
  const RP = (ctx, title, color) => panel(ctx, 490, 52, 440, 420, { color: color || C.GREY_D, title, titleColor: color });

  // Number with at most d decimals, trailing zeros dropped.
  function fmt(x, d = 2) {
    let r = Math.round(x * Math.pow(10, d)) / Math.pow(10, d);
    if (Math.abs(r) < 1e-9) r = 0;
    return String(r);
  }
  const mv = (M, v) => [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
  const mm = (A, B) => [[A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
    [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]]];
  const rot = a => [[Math.cos(a), -Math.sin(a)], [Math.sin(a), Math.cos(a)]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1]], sc = (k, a) => [k * a[0], k * a[1]];
  const nrm = a => Math.hypot(a[0], a[1]);
  // SVD of a real 2 x 2 matrix: s1 >= s2 >= 0, right vectors e1, e2 (e2 = e1 turned 90 degrees), left f1, f2.
  function svd2(M) {
    const a = M[0][0] * M[0][0] + M[1][0] * M[1][0], b = M[0][0] * M[0][1] + M[1][0] * M[1][1], d = M[0][1] * M[0][1] + M[1][1] * M[1][1];
    const m = (a + d) / 2, r = Math.hypot((a - d) / 2, b), l1 = m + r, l2 = Math.max(0, m - r);
    let e1 = Math.abs(b) > 1e-12 ? [b, l1 - a] : (a >= d ? [1, 0] : [0, 1]);
    e1 = sc(1 / nrm(e1), e1);
    const e2 = [-e1[1], e1[0]], s1 = Math.sqrt(l1), s2 = Math.sqrt(l2);
    const f1 = sc(1 / s1, mv(M, e1));
    const f2 = s2 > 1e-9 ? sc(1 / s2, mv(M, e2)) : [-f1[1], f1[0]];
    return { s1, s2, e1, e2, f1, f2 };
  }

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // An arrow between two data points of plane P.
  const arr = (ctx, P, a, b, color, o) => vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o);
  const sg = (ctx, P, a, b, color, o) => seg(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o);
  const lab = (ctx, P, a, str, color, dx = 0, dy = 0, o = {}) => tx(ctx, str, P.X(a[0]) + dx, P.Y(a[1]) + dy, Object.assign({ size: 15, color }, o));
  const dt = (ctx, P, a, color, r, o) => dot(ctx, P.X(a[0]), P.Y(a[1]), color, r, o);
  // A full line through q with direction d, clipped to the plane's box.
  function line(ctx, P, q, d, color, o = {}) {
    clipP(ctx, P, () => seg(ctx, P.X(q[0] - 40 * d[0]), P.Y(q[1] - 40 * d[1]), P.X(q[0] + 40 * d[0]), P.Y(q[1] + 40 * d[1]), color, o));
  }
  // A filled polygon in stage units.
  function poly(ctx, pts, color, alpha = 0.16, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.globalAlpha *= alpha; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha /= alpha;
    if (o.stroke !== false) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  }
  const polyP = (ctx, P, pts, color, alpha, o) => poly(ctx, pts.map(q => [P.X(q[0]), P.Y(q[1])]), color, alpha, o);
  // A right-angle mark at stage point (x, y) between stage directions d1 and d2.
  function ra(ctx, x, y, d1, d2, r = 11, color = C.YELLOW_D) {
    const n1 = Math.hypot(d1[0], d1[1]) || 1, n2 = Math.hypot(d2[0], d2[1]) || 1;
    const a = [d1[0] / n1 * r, d1[1] / n1 * r], b = [d2[0] / n2 * r, d2[1] / n2 * r];
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.beginPath();
    ctx.moveTo(x + a[0], y + a[1]); ctx.lineTo(x + a[0] + b[0], y + a[1] + b[1]); ctx.lineTo(x + b[0], y + b[1]); ctx.stroke(); ctx.restore();
  }
  const raP = (ctx, P, at, d1, d2, r, color) => ra(ctx, P.X(at[0]), P.Y(at[1]), [d1[0], -d1[1]], [d2[0], -d2[1]], r, color);
  // A circle of data radius rad about data point c in plane P.
  function circP(ctx, P, c, rad, color, o = {}) {
    clipP(ctx, P, () => {
      ctx.save(); ctx.beginPath(); ctx.arc(P.X(c[0]), P.Y(c[1]), rad * P.k, 0, 2 * PI);
      if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
      ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.8; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
    });
  }
  // The image of the circle of radius r (centre c0) under the 2 x 2 matrix M, translated by o.at.
  function ellM(ctx, P, M, color, o = {}) {
    const r = o.r ?? 1, at = o.at || [0, 0], n = 120;
    clipP(ctx, P, () => {
      ctx.save(); ctx.beginPath();
      for (let i = 0; i <= n; i++) {
        const t = 2 * PI * i / n, q = add(at, mv(M, [r * Math.cos(t), r * Math.sin(t)]));
        i ? ctx.lineTo(P.X(q[0]), P.Y(q[1])) : ctx.moveTo(P.X(q[0]), P.Y(q[1]));
      }
      ctx.closePath();
      if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
      ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
    });
  }
  // An angle arc at data point `at` of plane P from direction angle a0 to a1 (radians, counterclockwise if a1 > a0).
  function ang(ctx, P, at, a0, a1, rad, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.8; ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.arc(P.X(at[0]), P.Y(at[1]), rad, -a0, -a1, a1 > a0); ctx.stroke(); ctx.restore();
  }
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A linear view of R^3 on the stage.
  function projM(ox, oy, k, M) {
    const f = (x, y, z) => [ox + k * (M[0][0] * x + M[0][1] * y + M[0][2] * z), oy + k * (M[1][0] * x + M[1][1] * y + M[1][2] * z)];
    f.ra = (ctx, at, d1, d2, r, color) => {
      const n1 = Math.hypot(...d1), n2 = Math.hypot(...d2), s = r / k;
      const a = d1.map(c => c / n1 * s), b = d2.map(c => c / n2 * s);
      const P1 = f(at[0] + a[0], at[1] + a[1], at[2] + a[2]), P2 = f(at[0] + a[0] + b[0], at[1] + a[1] + b[1], at[2] + a[2] + b[2]), P3 = f(at[0] + b[0], at[1] + b[1], at[2] + b[2]);
      ctx.save(); ctx.strokeStyle = color || C.YELLOW_D; ctx.lineWidth = 1.6; ctx.beginPath();
      ctx.moveTo(...P1); ctx.lineTo(...P2); ctx.lineTo(...P3); ctx.stroke(); ctx.restore();
    };
    return f;
  }
  // Oblique view of R^3: x_1 toward the viewer (down left), x_2 right, x_3 up.
  const proj3 = (ox, oy, k) => projM(ox, oy, k, [[-0.5, 1, 0], [0.36, 0, -1]]);
  const ar3 = (ctx, Pj, a, b, color, o) => vec(ctx, ...Pj(...a), ...Pj(...b), color, o);
  const s3 = (ctx, Pj, a, b, color, o) => seg(ctx, ...Pj(...a), ...Pj(...b), color, o);
  const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], sc3 = (k, a) => [k * a[0], k * a[1], k * a[2]];
  function axes3(ctx, Pj, ext, names) {
    ext.forEach(([lo, hi], i) => {
      const a = [0, 0, 0], b = [0, 0, 0]; a[i] = lo; b[i] = hi;
      s3(ctx, Pj, a, b, C.GREY_C, { width: 1.3 });
      const q = Pj(...b);
      tx(ctx, names[i], q[0] + (i === 0 ? -12 : i === 1 ? 14 : 12), q[1] + (i === 2 ? 4 : 2), { size: 14, color: C.GREY_B });
    });
  }
  // A horizontal bar of length val * scl from x at height y, with a label on its left.
  function bar(ctx, x, y, val, scl, color, label, o = {}) {
    ctx.save(); ctx.fillStyle = color; ctx.globalAlpha *= o.alpha ?? 0.75; ctx.fillRect(x, y - (o.h ?? 16) / 2, Math.max(0, val * scl), o.h ?? 16); ctx.restore();
    if (label) tx(ctx, label, x - 10, y, { size: o.size ?? 14.5, color, align: 'right' });
  }
  // A small box with a label, for diagrams of statements.
  function box(ctx, x, y, w, h, str, color, o = {}) {
    panel(ctx, x, y, w, h, { color, fill: color, fillAlpha: 0.08, radius: 8 });
    const ls = Array.isArray(str) ? str : [str];
    ls.forEach((l, i) => tx(ctx, l, x + w / 2, y + h / 2 + (i - (ls.length - 1) / 2) * 20, { size: o.size ?? 14, font: o.font || 'sans', color: o.tc || color }));
  }

  // ---------------------------------------------------------------- Scene 1: 7.44-7.55
  (function () {
    if (!document.getElementById('s-isometries-and-unitary-operators-744-755')) return;
    const s = new Scene('#s-isometries-and-unitary-operators-744-755');
    F.title(s, 'Section 7D (7.44-7.55): isometries S^{*}S = I, unitary operators S^{*} = S^{-1}, and eigenvalues with |λ| = 1');
    const Pv = plane({ x: 50, y: 92, w: 400, h: 236, xr: [-1.75, 1.75], yr: [-0.55, 1.65] });
    const M3 = [[1 / 3, 2 / 3], [2 / 3, -2 / 3], [2 / 3, 1 / 3]];
    const S3 = (x, y) => [M3[0][0] * x + M3[0][1] * y, M3[1][0] * x + M3[1][1] * y, M3[2][0] * x + M3[2][1] * y];
    const Pj = proj3(700, 222, 92);
    const Pr = plane({ x: 50, y: 88, w: 400, h: 252, xr: [-1.6, 1.6], yr: [-1.35, 1.35] });
    const Pc = plane({ x: 510, y: 88, w: 400, h: 252, xr: [-1.6, 1.6], yr: [-1.35, 1.35] });
    const Rt = [[0.8, -0.6], [0.6, 0.8]], Rf = [[0.6, 0.8], [0.8, -0.6]], th = Math.atan2(0.6, 0.8);
    const u1 = [2 / R5, 1 / R5], u2 = [-1 / R5, 2 / R5];
    const L = F.layer(s, (ctx, p) => {
      const a = clamp(2 - p.st), b = clamp(p.st - 1), O = [0, 0];
      // ---- steps 0-1: an isometry S from R^2 into R^3
      fade(ctx, a, () => {
        LP(ctx, 'V = R^{2}', K.v); RP(ctx, 'W = R^{3}', K.w);
        Pv.draw(ctx);
        circP(ctx, Pv, O, R2, K.s, { dash: [5, 4], width: 1.5 });
        circP(ctx, Pv, O, 1, C.GREY_C, { dash: [3, 4], width: 1.2 });
        const e1A = 0.55 + 0.45 * W(p, 1), vA = 0.45 + 0.55 * W(p, 0);
        fade(ctx, e1A, () => {
          arr(ctx, Pv, O, [1, 0], C.BLUE_D, { width: 3 }); lab(ctx, Pv, [1, 0], 'e_{1}', C.BLUE_D, 4, 16);
          arr(ctx, Pv, O, [0, 1], C.BLUE_D, { width: 3 }); lab(ctx, Pv, [0, 1], 'e_{2}', C.BLUE_D, -16, 0);
          fade(ctx, W(p, 1), () => raP(ctx, Pv, O, [1, 0], [0, 1], 13));
        });
        fade(ctx, vA, () => {
          arr(ctx, Pv, O, [1, 1], K.v, { width: 3.2 });
          lab(ctx, Pv, [1, 1], 'v = (1, 1)', K.v, 10, -8, { align: 'left' });
        });
        lab(ctx, Pv, [-1.05, 1.32], '||v|| = √2', K.s, 0, 0, { size: 14.5 });
        // the algebra under V
        fade(ctx, W(p, 0), () => rows(ctx, [
          ['||Sv||^{2} = ⟨Sv, Sv⟩ = ⟨S^{*}Sv, v⟩', C.GREY_A],
          ['⟨(I - S^{*}S)v, v⟩ = ||v||^{2} - ||Sv||^{2} = 0', K.s],
          ['I - S^{*}S is self-adjoint, so by 7.16', C.GREY_B, 14.5, 'sans'],
          ['I - S^{*}S = 0, that is S^{*}S = I', K.hi]], 250, 358, { lh: 28 }));
        fade(ctx, W(p, 1), () => rows(ctx, [
          ['⟨Se_{j}, Se_{k}⟩ = ⟨S^{*}Se_{j}, e_{k}⟩ = ⟨e_{j}, e_{k}⟩', C.GREY_A],
          ['an ONB e_{1}, e_{2} of V goes to', C.GREY_B, 14.5, 'sans'],
          ['an orthonormal list Se_{1}, Se_{2} in W', K.w, 14.5, 'sans'],
          ['(7.49: S isometry iff this holds)', C.GREY_B, 14, 'sans']], 250, 358, { lh: 28 }));
        // W = R^3
        axes3(ctx, Pj, [[-0.2, 1.35], [-1.25, 1.35], [-0.2, 1.35]], ['x_{1}', 'x_{2}', 'x_{3}']);
        ctx.save(); ctx.beginPath();
        for (let i = 0; i <= 90; i++) { const t = 2 * PI * i / 90, q = Pj(...S3(1.55 * Math.cos(t), 1.55 * Math.sin(t))); i ? ctx.lineTo(...q) : ctx.moveTo(...q); }
        ctx.closePath(); ctx.globalAlpha *= 0.13; ctx.fillStyle = K.U; ctx.fill(); ctx.globalAlpha /= 0.13;
        ctx.strokeStyle = K.U; ctx.lineWidth = 1.2; ctx.stroke(); ctx.restore();
        const rl = Pj(...S3(-1.15, -0.95));
        tx(ctx, 'range S', rl[0] - 4, rl[1] + 2, { size: 14, color: K.U, font: 'sans', align: 'right' });
        ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = K.s; ctx.lineWidth = 1.5; ctx.beginPath();
        for (let i = 0; i <= 90; i++) { const t = 2 * PI * i / 90, q = Pj(...S3(R2 * Math.cos(t), R2 * Math.sin(t))); i ? ctx.lineTo(...q) : ctx.moveTo(...q); }
        ctx.stroke(); ctx.restore();
        fade(ctx, e1A, () => {
          const q1 = S3(1, 0), q2 = S3(0, 1);
          ar3(ctx, Pj, [0, 0, 0], q1, K.w, { width: 3 }); ar3(ctx, Pj, [0, 0, 0], q2, K.w, { width: 3 });
          const a1 = Pj(...q1), a2 = Pj(...q2);
          tx(ctx, 'Se_{1}', a1[0] + 8, a1[1] - 10, { size: 15, color: K.w, align: 'left' });
          tx(ctx, 'Se_{2}', a2[0] - 8, a2[1] - 10, { size: 15, color: K.w, align: 'right' });
          fade(ctx, W(p, 1), () => Pj.ra(ctx, [0, 0, 0], q1, q2, 12));
        });
        fade(ctx, vA, () => {
          const q = S3(1, 1); ar3(ctx, Pj, [0, 0, 0], q, K.w, { width: 3.4 });
          const a1 = Pj(...q); tx(ctx, 'Sv = (1, 0, 1)', a1[0] - 8, a1[1] - 8, { size: 15, color: K.w, align: 'right' });
        });
        sans(ctx, 'image of the circle ||v|| = √2', 700, 352, K.s, { size: 13.5 });
        tx(ctx, 'M(S) =', 560, 416, { size: 15, color: K.T });
        matrix(ctx, 600, 374, [['1/3', '2/3'], ['2/3', '-2/3'], ['2/3', '1/3']], {
          cw: 50, ch: 28, size: 14.5, color: (r, c) => (W(p, 1) > 0.5 ? K.w : C.WHITE),
          bg: (r, c) => (W(p, 1) > 0.5 ? (c === 0 ? K.w : C.TEAL_E) : null)
        });
        fade(ctx, W(p, 0), () => rows(ctx, [['||Sv||^{2} = 1 + 0 + 1 = 2', K.s], ['= ||v||^{2}', K.s]], 800, 402, { lh: 28 }));
        fade(ctx, W(p, 1), () => rows(ctx, [['⟨Se_{1}, Se_{2}⟩', K.w], ['= (2 - 4 + 2)/9 = 0', K.w], ['||Se_{k}|| = 1', K.s]], 800, 390, { lh: 26 }));
      });
      // ---- steps 2-4: unitary operators of R^2 and their eigenvalues
      fade(ctx, b, () => {
        LP(ctx, 'unitary S on V = R^{2}', K.v);
        Pr.draw(ctx);
        circP(ctx, Pr, O, 1, K.s, { width: 1.6 });
        const rA = W(p, 2) + W(p, 4);
        fade(ctx, rA, () => {
          polyP(ctx, Pr, [O, [1, 0], [1, 1], [0, 1]], C.BLUE_E, 0.12, { dash: [4, 4] });
          polyP(ctx, Pr, [O, mv(Rt, [1, 0]), mv(Rt, [1, 1]), mv(Rt, [0, 1])], K.w, 0.14);
          arr(ctx, Pr, O, [1, 0], K.v, { width: 3 }); lab(ctx, Pr, [1, 0], 'e_{1}', K.v, 6, 16);
          arr(ctx, Pr, O, [0, 1], K.v, { width: 3 }); lab(ctx, Pr, [0, 1], 'e_{2}', K.v, 14, -6);
          arr(ctx, Pr, O, mv(Rt, [1, 0]), K.w, { width: 3 }); lab(ctx, Pr, mv(Rt, [1, 0]), 'Se_{1}', K.w, 24, -4);
          arr(ctx, Pr, O, mv(Rt, [0, 1]), K.w, { width: 3 }); lab(ctx, Pr, mv(Rt, [0, 1]), 'Se_{2}', K.w, -26, -4);
          ang(ctx, Pr, O, 0, th, 0.45 * Pr.k, K.T);
          lab(ctx, Pr, [0.55, 0.16], '36.87°', K.T, 0, 0, { size: 13.5, align: 'left' });
          fade(ctx, W(p, 2), () => {
            F.bow(ctx, Pr.X(0.8) + 6, Pr.Y(0.6) + 10, Pr.X(1) + 6, Pr.Y(0) - 12, K.T, { bend: -22, dash: [5, 4], width: 1.8 });
            lab(ctx, Pr, [1.2, 0.48], 'S^{*} = S^{-1}', K.T, 0, 0, { size: 14.5, align: 'left' });
          });
        });
        fade(ctx, W(p, 3), () => {
          line(ctx, Pr, O, u1, K.U, { width: 2, dash: [7, 5] });
          lab(ctx, Pr, [1.42, 0.71], 'mirror', K.U, -4, -14, { size: 14, align: 'right' });
          arr(ctx, Pr, O, u1, K.v, { width: 3.2 }); lab(ctx, Pr, u1, 'u_{1} = Su_{1}', K.v, 6, 18, { align: 'left' });
          arr(ctx, Pr, O, u2, K.v, { width: 3 }); lab(ctx, Pr, u2, 'u_{2}', K.v, -14, -6);
          arr(ctx, Pr, O, sc(-1, u2), K.w, { width: 3, dash: [6, 4] }); lab(ctx, Pr, sc(-1, u2), 'Su_{2} = -u_{2}', K.w, 8, 8, { align: 'left' });
          raP(ctx, Pr, O, u1, u2, 11);
        });
        // text under the left plane
        fade(ctx, W(p, 2), () => {
          tx(ctx, 'S =', 82, 404, { size: 15, color: K.T });
          matrix(ctx, 104, 376, [['0.8', '-0.6'], ['0.6', '0.8']], { cw: 46, ch: 28, size: 14.5 });
          rows(ctx, [['null S = {0}, and dim V < ∞', C.GREY_B, 14, 'sans'], ['so S is invertible', C.GREY_B, 14, 'sans'], ['S^{*} = S^{-1}: rotate back', K.T, 14.5]], 340, 378, { lh: 26 });
        });
        fade(ctx, W(p, 3), () => {
          tx(ctx, 'S =', 82, 404, { size: 15, color: K.T });
          matrix(ctx, 104, 376, [['0.6', '0.8'], ['0.8', '-0.6']], { cw: 46, ch: 28, size: 14.5 });
          rows(ctx, [['reflection in span(2, 1)', C.GREY_B, 14, 'sans'], ['Su_{1} = u_{1}:  λ = 1', K.e], ['Su_{2} = -u_{2}:  λ = -1', K.e]], 340, 378, { lh: 26 });
        });
        fade(ctx, W(p, 4), () => rows(ctx, [
          ['no real eigenvector, but over C:', C.GREY_B, 14, 'sans'],
          ['S(1, -i) = (0.8 + 0.6i)(1, -i)', K.e, 14.5],
          ['S(1, i) = (0.8 - 0.6i)(1, i)', K.e, 14.5]], 250, 378, { lh: 27 }));
        // right panel
        fade(ctx, W(p, 2), () => {
          RP(ctx, 'unitary: S^{*}S = SS^{*} = I', K.T);
          tx(ctx, 'S^{*}S =', 560, 150, { size: 15, color: K.T });
          matrix(ctx, 600, 122, [['0.8', '0.6'], ['-0.6', '0.8']], { cw: 46, ch: 28, size: 14.5 });
          matrix(ctx, 704, 122, [['0.8', '-0.6'], ['0.6', '0.8']], { cw: 46, ch: 28, size: 14.5 });
          tx(ctx, '=', 818, 150, { size: 15 });
          matrix(ctx, 836, 122, [['1', '0'], ['0', '1']], { cw: 34, ch: 28, size: 14.5, color: () => K.s });
          rows(ctx, [
            ['isometry: S^{*}S = I', C.GREY_A],
            ['W = V: S injective ⇒ S invertible', C.GREY_A],
            ['S^{*} = (S^{*}S)S^{-1} = S^{-1}', K.T],
            ['SS^{*} = SS^{-1} = I', K.T],
            ['S maps ONB e_{1}, e_{2} to ONB Se_{1}, Se_{2}', K.w, 14.5]], 710, 232, { lh: 36 });
        });
        fade(ctx, G(p, 3), () => {
          RP(ctx, 'eigenvalues of unitary S lie on |z| = 1', K.e);
          Pc.draw(ctx);
          tx(ctx, 'Re', Pc.X(1.55), Pc.Y(0) - 12, { size: 13.5, color: C.GREY_C, font: 'sans', align: 'right' });
          tx(ctx, 'Im', Pc.X(0) + 8, Pc.Y(1.28), { size: 13.5, color: C.GREY_C, font: 'sans', align: 'left' });
          circP(ctx, Pc, O, 1, K.s, { width: 2.2 });
          lab(ctx, Pc, [-0.86, 0.72], '|z| = 1', K.s, 0, 0, { size: 14.5, align: 'right' });
          fade(ctx, W(p, 3) + 0.35 * W(p, 4), () => {
            dt(ctx, Pc, [1, 0], K.e, 7); lab(ctx, Pc, [1, 0], 'λ = 1', K.e, 8, 18, { align: 'left' });
            dt(ctx, Pc, [-1, 0], K.e, 7); lab(ctx, Pc, [-1, 0], 'λ = -1', K.e, -8, 18, { align: 'right' });
          });
          fade(ctx, W(p, 4), () => {
            sg(ctx, Pc, O, [0.8, 0.6], K.e, { width: 1.3, dash: [4, 4] }); sg(ctx, Pc, O, [0.8, -0.6], K.e, { width: 1.3, dash: [4, 4] });
            ang(ctx, Pc, O, 0, th, 0.42 * Pc.k, K.T);
            dt(ctx, Pc, [0.8, 0.6], K.e, 7); lab(ctx, Pc, [0.8, 0.6], '0.8 + 0.6i', K.e, 10, -10, { align: 'left' });
            dt(ctx, Pc, [0.8, -0.6], K.e, 7); lab(ctx, Pc, [0.8, -0.6], '0.8 - 0.6i', K.e, 10, 12, { align: 'left' });
          });
          fade(ctx, W(p, 3), () => rows(ctx, [['Sv = λv, v ≠ 0:', C.GREY_B, 14, 'sans'], ['|λ| ||v|| = ||λv|| = ||Sv|| = ||v||', K.e], ['so |λ| = 1', K.hi]], 710, 376, { lh: 28 }));
          fade(ctx, W(p, 4), () => rows(ctx, [
            ['ONB (1, -i)/√2, (1, i)/√2 of C^{2}', K.v, 14.5],
            ['⟨(1, -i), (1, i)⟩ = 1 + (-i)(-i) = 0', C.GREY_A, 14.5],
            ['M(S) = diag(0.8 + 0.6i, 0.8 - 0.6i)', K.e, 14.5]], 710, 376, { lh: 28 }));
        });
      });
    }, { st: 0 });
    const n = F.note(s, 'Because I − S^{∗} S is self-adjoint, Theorem 7.16 forces S^{∗} S = I (valid over both R and C).');
    s.step('7.44 & 7.49 (a ⇒ b): S ∈ L(V, W) preserves norms ‖Sv‖ = ‖v‖ ⇒ ⟨(I − S<sup>∗</sup> S)v, v⟩ = ‖v‖<sup>2</sup> − ‖Sv‖<sup>2</sup> = 0 for every v ∈ V.', t => {
      F.say(t, n, 'Because I − S^{∗} S is self-adjoint, Theorem 7.16 forces S^{∗} S = I (valid over both R and C).');
    });
    s.step('7.49 (c ⇔ d ⇔ e): ⟨Su, Sv⟩ = ⟨u, v⟩ maps any ONB e<sub>1</sub>, …, e<sub>n</sub> of V to an orthonormal list Se<sub>1</sub>, …, Se<sub>n</sub> in W.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Equivalently, the columns of M(S) with respect to ONBs of V and W form an orthonormal list in F^{m} (m = dim W).');
    });
    s.step('7.51-7.53 When W = V (dim V &lt; ∞), any isometry is injective and hence automatically invertible, so every isometry of V is unitary.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Multiplying S^{∗} S = I on the right by S^{−1} gives S^{∗} = S^{−1}, so S S^{∗} = S S^{−1} = I as well.');
    });
    s.step('7.54 Operator analogue of the unit circle |z| = 1 (z · conj(z) = 1): if S is unitary and Sv = λ v (v ≠ 0), then |λ| = 1.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, '|λ| ‖v‖ = ‖λ v‖ = ‖Sv‖ = ‖v‖ ⇒ |λ| = 1.');
    });
    s.step('7.55 Over F = C, S<sup>∗</sup> S = S S<sup>∗</sup> = I makes S normal, so the Complex Spectral Theorem (7.31) and 7.54 give an ONB of eigenvectors with |λ| = 1.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'S is unitary ⇔ V has an orthonormal basis of eigenvectors of S whose eigenvalues all have absolute value 1.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7.56-7.60
  (function () {
    if (!document.getElementById('s-qr-factorization-and-linear-solves-756-760')) return;
    const s = new Scene('#s-qr-factorization-and-linear-solves-756-760');
    F.title(s, 'Section 7D (7.56-7.60): Gram-Schmidt on the columns of A gives the unique QR factorization A = QR');
    const Pj = proj3(405, 368, 70);
    const v1 = [1, 0, 0], v2 = [2, 1, 3], v3 = [1, -4, 2], e1 = [1, 0, 0], e2 = [0, 1 / R10, 3 / R10], e3 = [0, -3 / R10, 1 / R10];
    const Z = [0, 0, 0];
    const lab3 = (ctx, q, str, color, dx, dy, o = {}) => { const a = Pj(...q); tx(ctx, str, a[0] + dx, a[1] + dy, Object.assign({ size: 15, color }, o)); };
    const L = F.layer(s, (ctx, p) => {
      LP(ctx, 'columns of A in F^{3}', K.v);
      axes3(ctx, Pj, [[-0.4, 2.5], [-4.9, 0.8], [-0.3, 3.9]], ['x_{1}', 'x_{2}', 'x_{3}']);
      // span(v_1, v_2) = span(e_1, e_2): the plane z = 3y
      const plA = 0.5 + 0.5 * (W(p, 0) + W(p, 2));
      fade(ctx, plA, () => {
        const c = [[-0.9, -0.9], [3.6, -0.9], [3.6, 3.9], [-0.9, 3.9]].map(([a, b]) => Pj(...add3(sc3(a, e1), sc3(b, e2))));
        ctx.save(); ctx.beginPath(); ctx.rect(32, 54, 436, 416); ctx.clip();
        poly(ctx, c, K.U, 0.12, { width: 1.1 }); ctx.restore();
        tx(ctx, 'span(v_{1}, v_{2}) = span(e_{1}, e_{2})', 456, 452, { size: 14, color: K.U, font: 'sans', align: 'right' });
      });
      // columns v_k
      const vA = 0.55 + 0.45 * (W(p, 0) + W(p, 3)) - 0.3 * W(p, 1);
      fade(ctx, vA, () => {
        ar3(ctx, Pj, Z, v2, K.v, { width: 2.8 }); lab3(ctx, v2, 'v_{2}', K.v, 10, -6, { align: 'left' });
        ar3(ctx, Pj, Z, v3, K.v, { width: 2.8 }); lab3(ctx, v3, 'v_{3}', K.v, -10, -8, { align: 'right' });
        lab3(ctx, v1, 'v_{1} = e_{1}', K.v, -8, 16, { align: 'right' });
        fade(ctx, W(p, 3), () => {
          lab3(ctx, v2, '(2, 1, 3)', K.v, 10, 14, { align: 'left', size: 14 });
          lab3(ctx, v3, '(1, -4, 2)', K.v, -10, 12, { align: 'right', size: 14 });
        });
      });
      // the orthonormal basis
      ar3(ctx, Pj, Z, e1, K.w, { width: 3.2 });
      ar3(ctx, Pj, Z, e2, K.w, { width: 3.2 }); lab3(ctx, e2, 'e_{2}', K.w, 12, 0, { align: 'left' });
      ar3(ctx, Pj, Z, e3, K.w, { width: 3.2 }); lab3(ctx, e3, 'e_{3}', K.w, -4, -12, { align: 'right' });
      Pj.ra(ctx, Z, e1, e2, 9); Pj.ra(ctx, Z, e2, e3, 9);
      // step 1: v_3 = R13 e1 + R23 e2 + R33 e3
      fade(ctx, W(p, 1), () => {
        const a = sc3(1, e1), b = add3(a, sc3(R10 / 5, e2)), c = add3(b, sc3(7 * R10 / 5, e3));
        ar3(ctx, Pj, Z, a, K.s, { width: 2.4, dash: [5, 3] });
        ar3(ctx, Pj, a, b, K.s, { width: 2.4, dash: [5, 3] });
        ar3(ctx, Pj, b, c, K.s, { width: 2.4, dash: [5, 3] });
        tx(ctx, 'dashed: v_{3} = 1e_{1} + (√10/5)e_{2} + (7√10/5)e_{3}', 44, 104, { size: 14, color: K.s, align: 'left' });
      });
      // step 2: the two unit candidates in span(v1, v2) orthogonal to v1
      fade(ctx, W(p, 2), () => {
        ar3(ctx, Pj, Z, sc3(-1, e2), K.bad, { width: 3 });
        const q = Pj(...sc3(-1, e2)); cross(ctx, q[0] + 4, q[1] + 14, 6, K.bad);
        tx(ctx, '-e_{2}: ⟨v_{2}, -e_{2}⟩ = -√10', q[0] + 16, q[1] + 18, { size: 14, color: K.bad, align: 'left' });
        lab3(ctx, e2, '⟨v_{2}, e_{2}⟩ = √10 > 0', K.s, 40, 4, { size: 14, align: 'left' });
      });
      fade(ctx, W(p, 3), () => {
        tx(ctx, 'e_{2} = (0, 1, 3)/√10,  e_{3} = (0, -3, 1)/√10', 44, 104, { size: 14, color: K.w, align: 'left' });
      });
      // step 4: b = v1 + v2 + v3 = A(1, 1, 1)
      fade(ctx, W(p, 4), () => {
        const a = v1, b = add3(v1, v2), c = add3(b, v3);
        ar3(ctx, Pj, a, b, K.v, { width: 2, dash: [5, 4] }); ar3(ctx, Pj, b, c, K.v, { width: 2, dash: [5, 4] });
        ar3(ctx, Pj, Z, c, K.w, { width: 3.4 });
        lab3(ctx, c, 'b = (4, -3, 5) = v_{1} + v_{2} + v_{3}', K.w, -2, -14, { size: 14.5, align: 'left' });
      });
      // ---- right panel
      fade(ctx, W(p, 0), () => {
        RP(ctx, 'Gram-Schmidt on v_{1}, .., v_{n} (6.32)', K.w);
        rows(ctx, [
          ['e_{1} = v_{1} / ||v_{1}||', K.w],
          ['e_{k} = (v_{k} - Σ_{j<k}⟨v_{k}, e_{j}⟩e_{j}) / ||  ..  ||', K.w],
          ['span(v_{1}, .., v_{k}) = span(e_{1}, .., e_{k})', K.U],
          ['so v_{k} ⊥ e_{j} whenever j > k', K.hi]], 710, 116, { lh: 34 });
        // nested prefix spans
        box(ctx, 540, 268, 340, 186, '', C.GREY_C);
        sans(ctx, 'k = 3:  span = F^{3}', 710, 290, C.GREY_A);
        box(ctx, 570, 304, 280, 132, '', K.U);
        sans(ctx, 'k = 2:  the plane span(e_{1}, e_{2})', 710, 326, K.U);
        box(ctx, 610, 344, 200, 74, '', K.w);
        sans(ctx, 'k = 1:  the line span(e_{1})', 710, 368, K.w);
        sans(ctx, 'e_{3} ⊥ this plane', 710, 396, K.w);
      });
      fade(ctx, W(p, 1), () => {
        RP(ctx, 'Q = (e_{1}  e_{2}  e_{3}),  R_{j,k} = ⟨v_{k}, e_{j}⟩', K.T);
        tx(ctx, 'Q =', 528, 142, { size: 15, color: K.w });
        matrix(ctx, 552, 100, [['|', '|', '|'], ['e_{1}', 'e_{2}', 'e_{3}'], ['|', '|', '|']], { cw: 36, ch: 28, size: 15, color: () => K.w });
        tx(ctx, 'R =', 682, 142, { size: 15, color: K.T });
        const cells = [['⟨v_{1}, e_{1}⟩', '⟨v_{2}, e_{1}⟩', '⟨v_{3}, e_{1}⟩'], ['0', '⟨v_{2}, e_{2}⟩', '⟨v_{3}, e_{2}⟩'], ['0', '0', '⟨v_{3}, e_{3}⟩']];
        matrix(ctx, 706, 100, cells, { cw: 70, ch: 28, size: 13.5, color: (r, c) => (r > c ? K.bad : r === c ? K.s : C.GREY_A), bg: (r, c) => (r > c ? K.bad : r === c ? K.s : null) });
        rows(ctx, [
          ['below the diagonal: v_{k} ∈ span(e_{1}, .., e_{k}) ⊥ e_{j}', K.bad, 14.5],
          ['diagonal: ⟨v_{k}, e_{k}⟩ = || v_{k} - Σ_{j<k}⟨v_{k}, e_{j}⟩e_{j} || > 0', K.s, 14.5],
          ['column k of QR = Σ_{j} ⟨v_{k}, e_{j}⟩e_{j} = v_{k}', C.GREY_A, 14.5],
          ['so A = QR, and Q^{*}Q = I (orthonormal columns)', K.hi, 14.5]], 710, 226, { lh: 34 });
      });
      fade(ctx, W(p, 2), () => {
        RP(ctx, 'uniqueness: A = Q̂R̂ as well', K.hi);
        rows(ctx, [
          ['span(q_{1}, .., q_{k}) = span(v_{1}, .., v_{k})', K.U],
          ['so q_{k} lies in span(v_{1}, .., v_{k}) ∩ span(v_{1}, .., v_{k-1})^{⊥}', C.GREY_A, 14],
          ['a line: the only unit vectors are ±e_{k}', C.GREY_A, 14.5, 'sans'],
          ['⟨v_{k}, q_{k}⟩ = R̂_{k,k} > 0 keeps q_{k} = e_{k}', K.s],
          ['k = 2:  +e_{2} kept,  -e_{2} rejected', K.bad, 14.5, 'sans'],
          ['Ex 6B.10:  Q̂ = Q,  R̂ = Q^{*}A = R', K.hi]], 710, 118, { lh: 50 });
      });
      fade(ctx, W(p, 3), () => {
        RP(ctx, 'Example 7.60', K.v);
        tx(ctx, 'A =', 640, 140, { size: 15, color: K.v });
        matrix(ctx, 664, 98, [['1', '2', '1'], ['0', '1', '-4'], ['0', '3', '2']], { cw: 38, ch: 28, size: 15, color: () => K.v });
        tx(ctx, 'Q', 610, 210, { size: 15, color: K.w });
        matrix(ctx, 514, 226, [['1', '0', '0'], ['0', '1/√10', '-3/√10'], ['0', '3/√10', '1/√10']], { cw: 64, ch: 30, size: 14, color: () => K.w });
        tx(ctx, 'R', 812, 210, { size: 15, color: K.T });
        matrix(ctx, 716, 226, [['1', '2', '1'], ['0', '√10', '√10/5'], ['0', '0', '7√10/5']], { cw: 64, ch: 30, size: 14, color: (r, c) => (r > c ? K.bad : r === c ? K.s : C.WHITE) });
        rows(ctx, [
          ['v_{3} - ⟨v_{3}, e_{1}⟩e_{1} - ⟨v_{3}, e_{2}⟩e_{2} = (0, -4.2, 1.4)', C.GREY_A, 14.5],
          ['|| (0, -4.2, 1.4) || = 1.4√10 = 7√10/5', K.s, 14.5],
          ['check: 1 + 0.4 + 19.6 = 21 = ||v_{3}||^{2}', C.GREY_B, 14.5]], 710, 352, { lh: 32 });
      });
      fade(ctx, W(p, 4), () => {
        RP(ctx, 'solve Ax = b with b = (4, -3, 5)', K.w);
        rows(ctx, [['QRx = b  ⇒  Rx = Q^{*}b', C.GREY_A], ['Q^{*}b = (4, 12/√10, 14/√10)', K.w]], 710, 112, { lh: 32 });
        matrix(ctx, 540, 176, [['1', '2', '1'], ['0', '√10', '√10/5'], ['0', '0', '7√10/5']], { cw: 62, ch: 32, size: 14, color: (r, c) => (r > c ? C.GREY_D : C.WHITE) });
        matrix(ctx, 742, 176, [['x_{1}'], ['x_{2}'], ['x_{3}']], { cw: 40, ch: 32, size: 14.5, color: () => K.v });
        tx(ctx, '=', 800, 224, { size: 15 });
        matrix(ctx, 816, 176, [['4'], ['12/√10'], ['14/√10']], { cw: 70, ch: 32, size: 14, color: () => K.w });
        rows(ctx, [
          ['(7√10/5) x_{3} = 14/√10  ⇒  x_{3} = 1', K.v, 14.5],
          ['√10 x_{2} + (√10/5)·1 = 12/√10  ⇒  x_{2} = 1', K.v, 14.5],
          ['x_{1} + 2 + 1 = 4  ⇒  x_{1} = 1', K.v, 14.5]], 680, 316, { lh: 40 });
        vec(ctx, 900, 410, 900, 300, K.hi, { width: 2 });
        sans(ctx, 'bottom', 900, 428, K.hi, { size: 13 });
        sans(ctx, 'up', 900, 286, K.hi, { size: 13 });
      });
    }, { st: 0 });
    const n = F.note(s, 'Prefix spans match: span(v_{1}, …, v_{k}) = span(e_{1}, …, e_{k}) (7.59), so e_{j} ⊥ v_{k} whenever j > k.');
    s.step('7.56-7.58 Let A ∈ F<sup>n,n</sup> have linearly independent columns v<sub>1</sub>, …, v<sub>n</sub> ∈ F<sup>n</sup>; apply Gram-Schmidt to get an ONB e<sub>1</sub>, …, e<sub>n</sub> of F<sup>n</sup>.', t => {
      F.say(t, n, 'Prefix spans match: span(v_{1}, …, v_{k}) = span(e_{1}, …, e_{k}) (7.59), so e_{j} ⊥ v_{k} whenever j > k.');
    });
    s.step('7.58 Put e<sub>1</sub>, …, e<sub>n</sub> as columns of unitary matrix Q, and define R<sub>j,k</sub> = ⟨v<sub>k</sub>, e<sub>j</sub>⟩:', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'For j > k, R_{j,k} = 0 (upper-triangular); on the diagonal, GS gives R_{k,k} = ⟨v_{k}, e_{k}⟩ > 0.');
    });
    s.step('7.58 Uniqueness: if A = Q̂ R̂ as well, columns q<sub>1</sub>, …, q<sub>n</sub> of Q̂ satisfy span(q<sub>1</sub>, …, q<sub>k</sub>) = span(v<sub>1</sub>, …, v<sub>k</sub>) and ⟨v<sub>k</sub>, q<sub>k</sub>⟩ &gt; 0 for each k.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'By Exercise 6B.10 (uniqueness of the GS list with positive ⟨v_{k}, e_{k}⟩), q_{k} = e_{k}, so Q̂ = Q and R̂ = R.');
    });
    s.step('7.60 Worked 3x3 A = [[1,2,1],[0,1,−4],[0,3,2]]: v<sub>1</sub>=(1,0,0), v<sub>2</sub>=(2,1,3), v<sub>3</sub>=(1,−4,2)', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'GS gives e_{1}=(1,0,0), e_{2}=(0, 1, 3)/rt10, e_{3}=(0, −3, 1)/rt10 and R = [[1,2,1],[0,rt10,rt10/5],[0,0,7rt10/5]].');
    });
    s.step('Book p. 266 Solving Ax = b without Gaussian elimination: substitute A = QR and multiply both sides by Q<sup>∗</sup> = Q<sup>−1</sup>.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Rx = Q^{∗} b → solve upper-triangular R from bottom up (x_{n}, x_{n−1}, …, x_{1}) by back-substitution.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7.61-7.63
  (function () {
    if (!document.getElementById('s-positive-definite-and-cholesky-761-763')) return;
    const s = new Scene('#s-positive-definite-and-cholesky-761-763');
    F.title(s, 'Section 7D (7.61-7.63): positive definite B means ⟨Bv, v⟩ > 0, and QR gives the Cholesky factor B = R^{*}R');
    const B = [[4, 2], [2, 5]], Am = [[1.6, -0.4], [1.2, 2.2]], Qm = [[0.8, -0.6], [0.6, 0.8]], thQ = Math.atan2(0.6, 0.8);
    const l1 = (9 + Math.sqrt(17)) / 2, l2 = (9 - Math.sqrt(17)) / 2;
    const u1 = sc(1 / Math.hypot(2, l1 - 4), [2, l1 - 4]), u2 = [u1[1], -u1[0]];
    const qB = t => 4 * Math.cos(t) ** 2 + 4 * Math.cos(t) * Math.sin(t) + 5 * Math.sin(t) ** 2;
    const qP = t => (Math.cos(t) + Math.sin(t)) ** 2;
    const Pq = plane({ x: 50, y: 86, w: 400, h: 290, xr: [-1.75, 1.75], yr: [-1.75, 1.75] });
    const Pg = plane({ x: 548, y: 100, w: 350, h: 236, xr: [0, 180], yr: [0, 7], equal: false, grid: false });
    const Pa = plane({ x: 50, y: 84, w: 400, h: 300, xr: [-2.75, 2.75], yr: [-2.45, 2.65] });
    const a1 = [1.6, 1.2], a2 = [-0.4, 2.2], q1 = [0.8, 0.6], q2 = [-0.6, 0.8];
    const cands = [[[2, 0], [1, 2]], [[2, 0], [1, -2]], [[-2, 0], [-1, 2]], [[-2, 0], [-1, -2]]];
    const L = F.layer(s, (ctx, p) => {
      const O = [0, 0];
      // ---- step 0: the quadratic form
      fade(ctx, W(p, 0), () => {
        LP(ctx, 'level sets of v ↦ ⟨Tv, v⟩ on R^{2}', K.U);
        Pq.draw(ctx);
        clipP(ctx, Pq, () => {
          ctx.save(); ctx.beginPath();
          for (let i = 0; i <= 160; i++) { const t = 2 * PI * i / 160, r = 2 / Math.sqrt(qB(t)); const X = Pq.X(r * Math.cos(t)), Y = Pq.Y(r * Math.sin(t)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
          ctx.closePath(); ctx.globalAlpha *= 0.16; ctx.fillStyle = K.U; ctx.fill(); ctx.globalAlpha /= 0.16;
          ctx.strokeStyle = K.U; ctx.lineWidth = 2.4; ctx.stroke(); ctx.restore();
        });
        sg(ctx, Pq, sc(-2 / Math.sqrt(l1), u1), sc(2 / Math.sqrt(l1), u1), K.U, { width: 1.2, dash: [3, 4] });
        sg(ctx, Pq, sc(-2 / Math.sqrt(l2), u2), sc(2 / Math.sqrt(l2), u2), K.U, { width: 1.2, dash: [3, 4] });
        line(ctx, Pq, [1, 0], [-1, 1], K.bad, { width: 1.8, dash: [6, 4] });
        line(ctx, Pq, [-1, 0], [-1, 1], K.bad, { width: 1.8, dash: [6, 4] });
        line(ctx, Pq, O, [-1, 1], K.bad, { width: 1.4 });
        arr(ctx, Pq, O, [-1 / R2, 1 / R2], K.bad, { width: 3 });
        lab(ctx, Pq, [-0.55, 0.3], 'Pv = 0', K.bad, 0, 0, { align: 'right', size: 14.5 });
        lab(ctx, Pq, [0.62, 0.92], '⟨Bv, v⟩ = 4', K.U, 6, -10, { align: 'left', size: 14.5 });
        lab(ctx, Pq, [-0.2, 1.45], '⟨Pv, v⟩ = 1', K.bad, 0, 0, { align: 'left', size: 14.5 });
        tx(ctx, 'B =', 60, 424, { size: 15, color: K.U });
        matrix(ctx, 82, 396, [['4', '2'], ['2', '5']], { cw: 34, ch: 28, size: 15 });
        tx(ctx, 'P =', 268, 424, { size: 15, color: K.bad });
        matrix(ctx, 290, 396, [['1', '1'], ['1', '1']], { cw: 34, ch: 28, size: 15 });
        sans(ctx, 'closed curve', 200, 418, K.U, { size: 13.5 }); sans(ctx, '(bounded)', 200, 436, K.U, { size: 13.5 });
        sans(ctx, 'two lines', 410, 418, K.bad, { size: 13.5 }); sans(ctx, '(unbounded)', 410, 436, K.bad, { size: 13.5 });
        RP(ctx, '⟨Tv, v⟩ on unit vectors v = (cos θ, sin θ)', K.s);
        Pg.draw(ctx);
        for (const v of [0, 45, 90, 135, 180]) tx(ctx, v + '°', Pg.X(v), Pg.Y(0) + 16, { size: 13, font: 'sans', color: C.GREY_C });
        for (const v of [0, 2, 4, 6]) tx(ctx, String(v), Pg.X(0) - 8, Pg.Y(v), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
        tx(ctx, 'θ', Pg.X(180) + 10, Pg.Y(0) - 12, { size: 14, color: C.GREY_B });
        const curve = (f, col, o = {}) => {
          ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2.6; ctx.setLineDash(o.dash || []); ctx.beginPath();
          for (let i = 0; i <= 180; i++) { const X = Pg.X(i), Y = Pg.Y(f(i * PI / 180)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
          ctx.stroke(); ctx.restore();
        };
        seg(ctx, Pg.X(0), Pg.Y(l2), Pg.X(180), Pg.Y(l2), K.U, { width: 1, dash: [3, 4] });
        curve(qB, K.U); curve(qP, K.bad);
        const tm = Math.atan2(u2[1], u2[0]) * 180 / PI + 180, tM = Math.atan2(u1[1], u1[0]) * 180 / PI;
        dot(ctx, Pg.X(tm), Pg.Y(l2), K.U, 5); dot(ctx, Pg.X(tM), Pg.Y(l1), K.U, 5);
        tx(ctx, 'max 6.56 at 52°', Pg.X(tM) + 8, Pg.Y(l1) - 12, { size: 13.5, color: K.U, align: 'left' });
        tx(ctx, 'min 2.44 at 142°', Pg.X(tm), Pg.Y(l2) + 18, { size: 13.5, color: K.U });
        dot(ctx, Pg.X(135), Pg.Y(0), K.bad, 6);
        tx(ctx, '0 at 135°', Pg.X(156), Pg.Y(0.95), { size: 13.5, color: K.bad, align: 'left' });
        rows(ctx, [
          ['B = B^{*} invertible:  Bv ≠ 0, so ⟨Bv, v⟩ ≠ 0 (7.43)', K.U, 14.5],
          ['so ⟨Bv, v⟩ ≥ λ_{min}||v||^{2} = 2.44||v||^{2} > 0', K.U, 14.5],
          ['P ≥ 0 but null P ≠ {0}: the form touches 0', K.bad, 14.5]], 710, 378, { lh: 30 });
      });
      // ---- steps 1-4: B = A^*A, A = QR, B = R^*R, uniqueness
      fade(ctx, clamp(p.st), () => {
        LP(ctx, 'columns of A, and of upper-triangular factors, in R^{2}', K.v);
        Pa.draw(ctx);
        // step 1: columns of A, their QR split
        fade(ctx, W(p, 1), () => {
          clipP(ctx, Pa, () => polyP(ctx, Pa, [O, a1, add(a1, a2), a2], K.v, 0.07, { dash: [4, 4], width: 1 }));
          arr(ctx, Pa, O, q1, K.w, { width: 3 }); lab(ctx, Pa, q1, 'q_{1}', K.w, 14, 12, { align: 'left' });
          arr(ctx, Pa, O, q2, K.w, { width: 3 }); lab(ctx, Pa, q2, 'q_{2}', K.w, -12, 4, { align: 'right' });
          raP(ctx, Pa, O, q1, q2, 10);
          arr(ctx, Pa, q1, a2, K.s, { width: 2, dash: [5, 3] });
          lab(ctx, Pa, add(q1, q2), '2q_{2}', K.s, 12, 2, { align: 'left', size: 14 });
          arr(ctx, Pa, O, a1, K.v, { width: 3.2 }); lab(ctx, Pa, a1, 'a_{1} = (1.6, 1.2) = 2q_{1}', K.v, 10, 4, { align: 'left', size: 14.5 });
          arr(ctx, Pa, O, a2, K.v, { width: 3.2 }); lab(ctx, Pa, a2, 'a_{2} = (-0.4, 2.2)', K.v, -8, -12, { align: 'right', size: 14.5 });
          lab(ctx, Pa, [-2.6, -1.55], 'a_{2} = 1q_{1} + 2q_{2}', K.s, 0, 0, { align: 'left', size: 14.5 });
        });
        // step 2: turn the frame by Q^* (angle -36.87 degrees) onto the columns of R
        fade(ctx, W(p, 2), () => {
          const Rr = rot(-thQ * p.rot), b1 = mv(Rr, a1), b2 = mv(Rr, a2);
          arr(ctx, Pa, O, a1, K.v, { width: 1.4, dash: [3, 4] }); arr(ctx, Pa, O, a2, K.v, { width: 1.4, dash: [3, 4] });
          lab(ctx, Pa, a1, 'a_{1}', K.v, 10, -4, { align: 'left', size: 14 }); lab(ctx, Pa, a2, 'a_{2}', K.v, -8, -8, { align: 'right', size: 14 });
          clipP(ctx, Pa, () => polyP(ctx, Pa, [O, b1, add(b1, b2), b2], K.s, 0.08, { dash: [4, 4], width: 1 }));
          ang(ctx, Pa, O, Math.atan2(1.2, 1.6) - thQ * p.rot, Math.atan2(1.2, 1.6), 1.1 * Pa.k, K.T, { dash: [4, 3] });
          arr(ctx, Pa, O, b1, K.s, { width: 3.2 }); arr(ctx, Pa, O, b2, K.s, { width: 3.2 });
          fade(ctx, clamp(p.rot * 3 - 2), () => {
            lab(ctx, Pa, [2, 0], 'r_{1} = Q^{*}a_{1} = (2, 0)', K.s, -6, 20, { size: 14.5 });
            lab(ctx, Pa, [1, 2], 'r_{2} = Q^{*}a_{2} = (1, 2)', K.s, 10, -4, { align: 'left', size: 14.5 });
          });
          lab(ctx, Pa, [-2.6, -1.55], 'Q^{*} turns by -36.87°', K.T, 0, 0, { align: 'left', size: 14.5 });
        });
        // steps 3-4: all upper-triangular S with S^*S = B; the positive diagonal picks R
        fade(ctx, G(p, 3), () => {
          const pick = clamp(p.st - 3);
          arr(ctx, Pa, O, a1, K.v, { width: 1.4, dash: [3, 4] }); arr(ctx, Pa, O, a2, K.v, { width: 1.4, dash: [3, 4] });
          lab(ctx, Pa, a1, 'a_{1}', K.v, 10, -4, { align: 'left', size: 14 }); lab(ctx, Pa, a2, 'a_{2}', K.v, 10, -6, { align: 'left', size: 14 });
          [1, 2, 3, 0].forEach(i => {
            const [c1, c2] = cands[i], good = i === 0, col = good ? K.s : K.T;
            fade(ctx, good ? 1 : 1 - 0.5 * pick, () => {
              arr(ctx, Pa, O, c1, col, { width: good ? 3.4 : 2.2 });
              arr(ctx, Pa, O, c2, col, { width: good ? 3.4 : 2.2, dash: good ? [] : [6, 4] });
            });
          });
          lab(ctx, Pa, [1, 2], '(1, 2)', K.s, 12, -2, { align: 'left', size: 14 });
          lab(ctx, Pa, [1, -2], '(1, -2)', K.T, 10, 6, { align: 'left', size: 14 });
          lab(ctx, Pa, [-1, 2], '(-1, 2)', K.T, -10, -4, { align: 'right', size: 14 });
          lab(ctx, Pa, [-1, -2], '(-1, -2)', K.T, -10, 6, { align: 'right', size: 14 });
          lab(ctx, Pa, [2, 0], '(2, 0)', K.s, 0, 20, { size: 14 });
          lab(ctx, Pa, [-2, 0], '(-2, 0)', K.T, 0, 20, { size: 14 });
          fade(ctx, pick, () => {
            [[1, -2], [-1, 2], [-1, -2], [-2, 0]].forEach(q => cross(ctx, Pa.X(q[0] * 0.7), Pa.Y(q[1] * 0.7), 6, K.bad));
            lab(ctx, Pa, [1, 2], 'S = R', K.s, 12, 18, { align: 'left', size: 15 });
          });
        });
        // text under the plane
        fade(ctx, W(p, 1), () => rows(ctx, [['B_{j,k} = ⟨a_{k}, a_{j}⟩:  ||a_{1}||^{2} = 4,  ||a_{2}||^{2} = 5', K.v, 14.5]], 250, 446));
        fade(ctx, W(p, 2), () => rows(ctx, [['Q^{*} keeps inner products: r_{1}, r_{2} have Gram matrix B', K.s, 14]], 250, 446));
        fade(ctx, W(p, 3), () => rows(ctx, [['S^{*}S = B and S upper-triangular force columns', C.GREY_B, 14, 'sans'], ['(±2, 0) and (±1, ±2): each frame is U^{*}(a_{1}, a_{2})', K.T, 14.5]], 250, 424, { lh: 24 }));
        fade(ctx, W(p, 4), () => rows(ctx, [['positive diagonal: S_{1,1} = 2 > 0 and S_{2,2} = 2 > 0', K.s, 14.5], ['leaves only the frame (2, 0), (1, 2) of R', K.s, 14, 'sans']], 250, 424, { lh: 24 }));
        // ---- right panel
        fade(ctx, W(p, 1), () => {
          RP(ctx, '7.38(f) gives B = A^{*}A; then A = QR', K.v);
          tx(ctx, 'B =', 560, 132, { size: 15, color: K.U });
          matrix(ctx, 584, 104, [['4', '2'], ['2', '5']], { cw: 38, ch: 28, size: 15, color: () => K.U });
          tx(ctx, '= A^{*}A,  A =', 718, 132, { size: 15, color: K.v });
          matrix(ctx, 778, 104, [['1.6', '-0.4'], ['1.2', '2.2']], { cw: 50, ch: 28, size: 15, color: () => K.v });
          rows(ctx, [
            ['⟨a_{1}, a_{1}⟩ = 2.56 + 1.44 = 4', K.U],
            ['⟨a_{1}, a_{2}⟩ = -0.64 + 2.64 = 2', K.U],
            ['⟨a_{2}, a_{2}⟩ = 0.16 + 4.84 = 5', K.U],
            ['det A = 3.52 + 0.48 = 4 ≠ 0', K.s]], 710, 196, { lh: 30 });
          matrix(ctx, 564, 340, [['1.6', '-0.4'], ['1.2', '2.2']], { cw: 46, ch: 28, size: 14.5, color: () => K.v });
          tx(ctx, '=', 670, 368, { size: 15 });
          matrix(ctx, 684, 340, [['0.8', '-0.6'], ['0.6', '0.8']], { cw: 46, ch: 28, size: 14.5, color: () => K.w });
          matrix(ctx, 788, 340, [['2', '1'], ['0', '2']], { cw: 40, ch: 28, size: 14.5, color: (r, c) => (r > c ? K.bad : K.s) });
          tx(ctx, 'A', 610, 414, { size: 15, color: K.v }); tx(ctx, 'Q', 730, 414, { size: 15, color: K.w }); tx(ctx, 'R', 828, 414, { size: 15, color: K.s });
          sans(ctx, 'Q unitary;  R upper-triangular with diagonal 2, 2 > 0', 710, 444, K.hi, { size: 13.5 });
        });
        fade(ctx, W(p, 2), () => {
          RP(ctx, 'B = (QR)^{*}(QR) = R^{*}Q^{*}QR = R^{*}R', K.s);
          matrix(ctx, 560, 130, [['4', '2'], ['2', '5']], { cw: 40, ch: 30, size: 15, color: () => K.U });
          tx(ctx, '=', 658, 160, { size: 15 });
          matrix(ctx, 676, 130, [['2', '0'], ['1', '2']], { cw: 40, ch: 30, size: 15, color: (r, c) => (r < c ? K.bad : K.s) });
          matrix(ctx, 780, 130, [['2', '1'], ['0', '2']], { cw: 40, ch: 30, size: 15, color: (r, c) => (r > c ? K.bad : K.s) });
          tx(ctx, 'B', 600, 210, { size: 15, color: K.U }); tx(ctx, 'R^{*}', 716, 210, { size: 15, color: K.s }); tx(ctx, 'R', 820, 210, { size: 15, color: K.s });
          rows(ctx, [
            ['Q^{*}Q = I cancels in the middle', C.GREY_A, 14.5, 'sans'],
            ['lower-triangular R^{*} times upper-triangular R', C.GREY_A, 14.5, 'sans'],
            ['row 1 · col 1:  2·2 + 0·0 = 4', K.s],
            ['row 2 · col 1:  1·2 + 2·0 = 2', K.s],
            ['row 2 · col 2:  1·1 + 2·2 = 5', K.s]], 710, 258, { lh: 38 });
        });
        fade(ctx, W(p, 3), () => {
          RP(ctx, 'another factor:  B = S^{*}S,  S upper-triangular', K.T);
          rows(ctx, [
            ['S invertible (positive diagonal), so set U = AS^{-1}', C.GREY_A, 14.5, 'sans'],
            ['U^{*}U = (S^{-1})^{*}A^{*}AS^{-1}', K.T],
            ['= (S^{*})^{-1}(S^{*}S)S^{-1} = I', K.T],
            ['U is unitary, and A = US', K.hi],
            ['so the columns of S are U^{*}a_{1}, U^{*}a_{2}:', C.GREY_A, 14.5, 'sans'],
            ['same lengths 2, √5 and same ⟨ , ⟩ = 2 as a_{1}, a_{2}', K.U, 14.5]], 710, 118, { lh: 50 });
        });
        fade(ctx, W(p, 4), () => {
          RP(ctx, 'A = (AS^{-1})S is a QR factorization', K.s);
          rows(ctx, [
            ['AS^{-1} unitary,  S upper-triangular,  diagonal > 0', C.GREY_A, 14.5, 'sans'],
            ['QR of A is unique (7.58)', K.hi],
            ['so AS^{-1} = Q and S = R', K.s],
            ['the Cholesky factor of B is unique:', C.GREY_A, 14.5, 'sans']], 710, 120, { lh: 42 });
          matrix(ctx, 580, 312, [['4', '2'], ['2', '5']], { cw: 40, ch: 30, size: 15, color: () => K.U });
          tx(ctx, '=', 678, 342, { size: 15 });
          matrix(ctx, 696, 312, [['2', '0'], ['1', '2']], { cw: 40, ch: 30, size: 15, color: () => K.s });
          matrix(ctx, 800, 312, [['2', '1'], ['0', '2']], { cw: 40, ch: 30, size: 15, color: () => K.s });
          sans(ctx, 'B = R^{*}R', 710, 410, K.s, { size: 15 });
        });
      });
    }, { st: 0, rot: 0 });
    const n = F.note(s, 'Conversely, ⟨Tv, v⟩ > 0 for all v ≠ 0 implies T positive and null T = {0}, so T is invertible.');
    s.step('7.61-7.62 If T = T<sup>∗</sup> is positive & invertible and v ≠ 0, then Tv ≠ 0 ⇒ ⟨Tv, v⟩ ≠ 0 (by 7.43), so ⟨Tv, v⟩ &gt; 0.', t => {
      F.say(t, n, 'Conversely, ⟨Tv, v⟩ > 0 for all v ≠ 0 implies T positive and null T = {0}, so T is invertible.');
    });
    s.step('7.63 Existence of Cholesky B = R<sup>∗</sup> R: since B is positive definite, Theorem 7.38(f) gives B = A<sup>∗</sup> A for some A, and A is invertible because B is.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Take QR factorization A = QR (7.58, Q unitary, R upper-triangular with positive diagonal entries).');
    });
    s.step('7.63 Substitute A = QR into B = A<sup>∗</sup> A:', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      t.to(L, { rot: 1 }, { dur: 2, delay: 0.6 });
      F.say(t, n, 'B = (QR)^{∗} (QR) = R^{∗} Q^{∗} Q R = R^{∗} I R = R^{∗} R (lower-triangular R^{∗} times upper-triangular R).');
    });
    s.step('7.63 Uniqueness: suppose B = S<sup>∗</sup> S for another upper-triangular S with positive diagonal entries, so S is invertible.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Check unitarity of U = A S^{−1}: U^{∗} U = (S^{−1})^{∗} A^{∗} A S^{−1} = (S^{∗})^{−1} S^{∗} S S^{−1} = I.');
    });
    s.step('7.63 Thus A = (A S<sup>−1</sup>) S is a QR factorization of A with unitary A S<sup>−1</sup> and upper-triangular S with positive diagonal.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'By uniqueness of the QR factorization (7.58), S = R.');
    });
    s.done();
  })();
  // ---------------------------------------------------------------- Scene 4: 7.64-7.74
  (function () {
    if (!document.getElementById('s-singular-values-and-linear-map-svd-764-774')) return;
    const s = new Scene('#s-singular-values-and-linear-map-svd-764-774');
    F.title(s, 'Section 7E (7.64-7.74): singular values from T^{*}T, and the SVD of the shear T(x, y) = (x + y, y)');
    const Tm = [[1, 1], [0, 1]], D = svd2(Tm), { e1, e2, f1, f2, s1, s2 } = D;
    const Pv = plane({ x: 45, y: 86, w: 410, h: 250, xr: [-1.9, 1.9], yr: [-1.3, 1.3] });
    const Pw = plane({ x: 505, y: 86, w: 410, h: 250, xr: [-1.9, 1.9], yr: [-1.3, 1.3] });
    const mini = [0, 1, 2].map(i => plane({ x: 40 + i * 300, y: 92, w: 280, h: 206, xr: [-1.8, 1.8], yr: [-1.35, 1.35] }));
    const T1 = [[1, 1], [0, 0]], Rt = [[0.8, -0.6], [0.6, 0.8]];
    const vA = [-0.6, 0.8], vB = [0, 1];
    const L = F.layer(s, (ctx, p) => {
      const O = [0, 0], two = 1 - W(p, 1);
      fade(ctx, two, () => {
        LP(ctx, 'V = R^{2}:  T^{*}T and its eigenvectors', K.v); RP(ctx, 'W = R^{2}:  T maps the unit circle to an ellipse', K.w);
        Pv.draw(ctx); Pw.draw(ctx);
        circP(ctx, Pv, O, 1, K.v, { width: 1.8, fill: K.v, fa: 0.06 });
        ellM(ctx, Pw, Tm, K.w, { fill: K.w, fa: 0.08 });
        circP(ctx, Pw, O, 1, C.GREY_C, { width: 1.2, dash: [3, 4] });
        // step 0: one vector v
        fade(ctx, W(p, 0), () => {
          arr(ctx, Pv, O, vA, K.v, { width: 3 }); lab(ctx, Pv, vA, 'v = (-0.6, 0.8)', K.v, -8, -10, { align: 'right' });
          arr(ctx, Pv, O, mv([[1, 1], [1, 2]], vA), C.BLUE_D, { width: 2.6, dash: [6, 4] });
          lab(ctx, Pv, mv([[1, 1], [1, 2]], vA), 'T^{*}Tv = (0.2, 1)', C.BLUE_D, 10, -6, { align: 'left' });
          arr(ctx, Pw, O, mv(Tm, vA), K.w, { width: 3 }); lab(ctx, Pw, mv(Tm, vA), 'Tv = (0.2, 0.8)', K.w, -10, -6, { align: 'right' });
          rows(ctx, [
            ['T^{*}T =', K.T]], 92, 392);
          matrix(ctx, 124, 364, [['1', '1'], ['1', '2']], { cw: 34, ch: 28, size: 15 });
          rows(ctx, [['⟨T^{*}Tv, v⟩ = -0.12 + 0.8 = 0.68', C.BLUE_D, 14.5], ['= ||Tv||^{2} = 0.04 + 0.64', K.s, 14.5], ['eigenvalues 2.618 and 0.382', K.e, 14.5]], 330, 366, { lh: 26 });
          rows(ctx, [
            ['⟨T^{*}Tv, v⟩ = ⟨Tv, Tv⟩ = ||Tv||^{2} ≥ 0', K.s, 14.5],
            ['T^{*}Tv = 0 ⇒ ||Tv||^{2} = 0 ⇒ Tv = 0', K.bad, 14.5],
            ['s_{1} = √2.618 = 1.618,  s_{2} = √0.382 = 0.618', K.s, 14.5]], 710, 366, { lh: 30 });
        });
        // steps 2-4: e_k, f_k
        fade(ctx, G(p, 2), () => {
          const eA = 0.5 + 0.5 * (W(p, 2) + W(p, 3));
          fade(ctx, eA, () => {
            arr(ctx, Pv, O, e1, K.v, { width: 3.2 }); lab(ctx, Pv, e1, 'e_{1}', K.v, 12, -4);
            arr(ctx, Pv, O, e2, K.v, { width: 3.2 }); lab(ctx, Pv, e2, 'e_{2}', K.v, -12, -8);
            raP(ctx, Pv, O, e1, e2, 11);
            arr(ctx, Pw, O, sc(s1, f1), K.w, { width: 3.2 }); lab(ctx, Pw, sc(s1, f1), 'Te_{1} = 1.618f_{1}', K.w, 10, -6, { align: 'left' });
            arr(ctx, Pw, O, sc(s2, f2), K.w, { width: 3.2 }); lab(ctx, Pw, sc(s2, f2), 'Te_{2} = 0.618f_{2}', K.w, -10, -10, { align: 'right' });
            arr(ctx, Pw, O, f1, K.s, { width: 2, dash: [5, 4] }); arr(ctx, Pw, O, f2, K.s, { width: 2, dash: [5, 4] });
            lab(ctx, Pw, f1, 'f_{1}', K.s, 4, 18); lab(ctx, Pw, f2, 'f_{2}', K.s, 14, 2);
          });
          fade(ctx, W(p, 3), () => {
            raP(ctx, Pw, O, f1, f2, 13, K.hi);
            arr(ctx, Pv, O, [1, 0], C.GREY_B, { width: 1.8, dash: [4, 4] }); arr(ctx, Pv, O, [0, 1], C.GREY_B, { width: 1.8, dash: [4, 4] });
            arr(ctx, Pw, O, [1, 0], C.GREY_B, { width: 1.8, dash: [4, 4] }); arr(ctx, Pw, O, [1, 1], C.GREY_B, { width: 1.8, dash: [4, 4] });
            lab(ctx, Pw, [1, 1], 'T(0, 1) = (1, 1)', C.GREY_B, -8, -12, { align: 'right', size: 14 });
            lab(ctx, Pw, [1, 0], 'T(1, 0)', C.GREY_B, 6, 16, { align: 'left', size: 14 });
          });
          fade(ctx, W(p, 4), () => {
            const c1 = vB[0] * e1[0] + vB[1] * e1[1], c2 = vB[0] * e2[0] + vB[1] * e2[1];
            arr(ctx, Pv, O, sc(c1, e1), K.s, { width: 2.2, dash: [5, 3] }); arr(ctx, Pv, sc(c1, e1), vB, K.s, { width: 2.2, dash: [5, 3] });
            arr(ctx, Pv, O, vB, K.v, { width: 3.4 }); lab(ctx, Pv, vB, 'v = (0, 1)', K.v, -10, -4, { align: 'right' });
            lab(ctx, Pv, sc(c1, e1), '0.851e_{1}', K.s, 12, 10, { align: 'left', size: 14 });
            arr(ctx, Pw, O, sc(s1 * c1, f1), K.s, { width: 2.2, dash: [5, 3] }); arr(ctx, Pw, sc(s1 * c1, f1), [1, 1], K.s, { width: 2.2, dash: [5, 3] });
            arr(ctx, Pw, O, [1, 1], K.w, { width: 3.4 }); lab(ctx, Pw, [1, 1], 'Tv = (1, 1)', K.w, -8, -10, { align: 'right' });
            lab(ctx, Pw, sc(s1 * c1, f1), '1.376f_{1}', K.s, 10, 14, { align: 'left', size: 14 });
          });
          fade(ctx, W(p, 2), () => {
            rows(ctx, [['T^{*}Te_{1} = 2.618e_{1} = s_{1}^{2}e_{1}', K.e, 14.5], ['T^{*}Te_{2} = 0.382e_{2} = s_{2}^{2}e_{2}', K.e, 14.5],
              ['e_{1} = (0.526, 0.851), e_{2} = (-0.851, 0.526)', K.v, 14.5]], 250, 366, { lh: 30 });
            rows(ctx, [['f_{k} = Te_{k}/s_{k}', K.w], ['f_{1} = (1.376, 0.851)/1.618 = (0.851, 0.526)', K.s, 14.5],
              ['f_{2} = (-0.325, 0.526)/0.618 = (-0.526, 0.851)', K.s, 14.5], ['||Te_{k}||^{2} = ⟨T^{*}Te_{k}, e_{k}⟩ = s_{k}^{2}', C.GREY_B, 14.5]], 710, 362, { lh: 27 });
          });
          fade(ctx, W(p, 3), () => {
            rows(ctx, [['the standard basis maps to (1, 0), (1, 1):', C.GREY_B, 14, 'sans'], ['not orthogonal (dashed grey)', C.GREY_B, 14, 'sans'],
              ['only the eigenvectors of T^{*}T keep the right angle', K.hi, 14, 'sans']], 250, 366, { lh: 28 });
            rows(ctx, [['⟨f_{1}, f_{2}⟩ = ⟨Te_{1}, Te_{2}⟩ / (s_{1}s_{2})', K.s, 14.5], ['= ⟨e_{1}, T^{*}Te_{2}⟩ / (s_{1}s_{2})', K.s, 14.5],
              ['= (s_{2}/s_{1})⟨e_{1}, e_{2}⟩ = 0', K.hi, 14.5]], 710, 366, { lh: 30 });
          });
          fade(ctx, W(p, 4), () => {
            rows(ctx, [['⟨v, e_{1}⟩ = 0.851,  ⟨v, e_{2}⟩ = 0.526', K.s, 14.5], ['v = 0.851e_{1} + 0.526e_{2}', K.v, 14.5]], 250, 366, { lh: 30 });
            tx(ctx, 'M(T, (e_{1}, e_{2}), (f_{1}, f_{2})) =', 190, 440, { size: 14.5, color: K.T });
            matrix(ctx, 296, 414, [['1.618', '0'], ['0', '0.618']], { cw: 56, ch: 26, size: 14, color: (r, c) => (r === c ? K.s : C.GREY_C) });
            rows(ctx, [['Tv = s_{1}⟨v, e_{1}⟩f_{1} + s_{2}⟨v, e_{2}⟩f_{2}', K.w, 14.5], ['= 1.618·0.851 f_{1} + 0.618·0.526 f_{2}', K.s, 14.5],
              ['= 1.376f_{1} + 0.325f_{2} = (1, 1)', K.hi, 14.5]], 710, 366, { lh: 30 });
          });
        });
      });
      // step 1: rank, injectivity, surjectivity, isometry
      fade(ctx, W(p, 1), () => {
        const data = [
          { M: Tm, t: 'shear (x + y, y)', c: K.w, sv: 's = 1.618, 0.618', l: [['m = 2 = dim W: surjective', K.s], ['s_{2} > 0: injective', K.s], ['rank T = m = 2', C.GREY_A]] },
          { M: T1, t: 'T(x, y) = (x + y, 0)', c: K.bad, sv: 's = 1.414, 0', l: [['m = 1 < dim W: not surjective', K.bad], ['s_{2} = 0: not injective', K.bad], ['null T = span(1, -1)', K.bad]] },
          { M: Rt, t: 'rotation by 36.87°', c: K.s, sv: 's = 1, 1', l: [['every s_{k} = 1', K.s], ['S^{*}S = I: an isometry', K.s], ['||Sv|| = ||v||', C.GREY_A]] }];
        data.forEach((d, i) => {
          const P = mini[i], x0 = 30 + i * 300;
          panel(ctx, x0, 52, 280, 420, { color: d.c, title: d.t, titleColor: d.c });
          P.draw(ctx);
          circP(ctx, P, O, 1, K.v, { width: 1.6, dash: [4, 4] });
          if (i === 1) {
            line(ctx, P, O, [1, -1], K.bad, { width: 1.6, dash: [6, 4] });
            sg(ctx, P, [-R2, 0], [R2, 0], K.w, { width: 5 });
            dt(ctx, P, [R2, 0], K.w, 4); dt(ctx, P, [-R2, 0], K.w, 4);
            lab(ctx, P, [-0.95, 1.05], 'null T', K.bad, 0, 0, { size: 14 });
            lab(ctx, P, [R2, 0], '√2', K.w, 0, -14, { size: 14 });
          } else ellM(ctx, P, d.M, K.w, { fill: K.w, fa: 0.1, width: 2.4 });
          if (i === 0) { arr(ctx, P, O, sc(s1, f1), K.s, { width: 2.4 }); arr(ctx, P, O, sc(s2, f2), K.s, { width: 2.4 }); }
          if (i === 2) { arr(ctx, P, O, [0.8, 0.6], K.s, { width: 2.4 }); arr(ctx, P, O, [-0.6, 0.8], K.s, { width: 2.4 }); }
          tx(ctx, d.sv, x0 + 140, 326, { size: 16, color: K.s });
          rows(ctx, d.l.map(r => [r[0], r[1], 14.5]), x0 + 140, 362, { lh: 30 });
        });
      });
    }, { st: 0 });
    const n = F.note(s, 'Singular values s_{1} ≥ ⋯ ≥ s_{n} ≥ 0 (n = dim V) are the square roots of the eigenvalues of T^{∗} T, with multiplicity.');
    s.step('7.64-7.65 For any T ∈ L(V, W), T<sup>∗</sup> T in L(V) is positive (⟨T<sup>∗</sup>Tv,v⟩ = ‖Tv‖<sup>2</sup> ≥ 0) with null T<sup>∗</sup> T = null T.', t => {
      F.say(t, n, 'Singular values s_{1} ≥ ⋯ ≥ s_{n} ≥ 0 (n = dim V) are the square roots of the eigenvalues of T^{∗} T, with multiplicity.');
    });
    s.step('7.68-7.69 Positive singular values s<sub>1</sub>, …, s<sub>m</sub> &gt; 0 count rank: m = dim range T; T is injective ⇔ s<sub>n</sub> &gt; 0; T is surjective ⇔ m = dim W.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'And S ∈ L(V, W) is an isometry ⇔ S^{∗} S = I ⇔ every singular value of S equals 1.');
    });
    s.step('7.70-7.73 Proof of SVD: Spectral Theorem on positive T<sup>∗</sup> T gives an ONB e<sub>1</sub>, …, e<sub>n</sub> of V with T<sup>∗</sup> T e<sub>k</sub> = s<sub>k</sub><sup>2</sup> e<sub>k</sub>.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'For 1 ≤ k ≤ m (where s_{k} > 0), set f_{k} = Te_{k} / s_{k} ∈ W; for k > m (s_{k} = 0), Te_{k} = 0 since ‖Te_{k}‖ = s_{k}.');
    });
    s.step('7.73 Check f<sub>1</sub>, …, f<sub>m</sub> is orthonormal in W: ⟨f<sub>j</sub>, f<sub>k</sub>⟩ = ⟨Te<sub>j</sub>, Te<sub>k</sub>⟩/(s<sub>j</sub> s<sub>k</sub>) = ⟨e<sub>j</sub>, T<sup>∗</sup> T e<sub>k</sub>⟩/(s<sub>j</sub> s<sub>k</sub>) = (s<sub>k</sub>/s<sub>j</sub>)⟨e<sub>j</sub>, e<sub>k</sub>⟩ = δ<sub>j,k</sub>.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Expanding v = Σ_{k=1}^{n} ⟨v, e_{k}⟩ e_{k} and applying T kills k > m and gives Tv = s_{1}⟨v,e_{1}⟩f_{1} + ⋯ + s_{m}⟨v,e_{m}⟩f_{m}.');
    });
    s.step('7.74 Extending e<sub>1</sub>, …, e<sub>m</sub> to an ONB of V and f<sub>1</sub>, …, f<sub>m</sub> to an ONB of W makes M(T) a generalized diagonal matrix with diagonal s<sub>1</sub>, …, s<sub>m</sub>.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Every linear map between finite-dimensional inner product spaces has a generalized diagonal matrix in suitable ONBs.');
    });
    s.done();
  })();
  // ---------------------------------------------------------------- Scene 5: 7.75-7.81
  (function () {
    if (!document.getElementById('s-svd-adjoint-pseudoinverse-matrix-775-781')) return;
    const s = new Scene('#s-svd-adjoint-pseudoinverse-matrix-775-781');
    F.title(s, 'Section 7E (7.75-7.81): SVD formulas for T^{*} and T^{†}, the map T(x) = (-5x_{4}, 0, x_{1} + x_{2}), and A = BDC^{*}');
    const E = [['0', '0', '0', '1'], ['1/√2', '1/√2', '0', '0'], ['1/√2', '-1/√2', '0', '0'], ['0', '0', '1', '0']];
    const Fv = [['-1', '0', '0'], ['0', '0', '1'], ['0', '1', '0']];
    const ey = [104, 164, 224, 284], fy = [104, 164, 224];
    const ex = 86, fx = 694, cw = 50, ch = 34;
    // V and W with their singular bases, and arrows for T, T^* or T^dagger
    function bases(ctx, p, mode) {
      head(ctx, 'V = F^{4}:  e_{1}, .., e_{4}', 190, 80, K.v);
      head(ctx, 'W = F^{3}:  f_{1}, f_{2}, f_{3}', 774, 80, K.w);
      E.forEach((r, i) => {
        tx(ctx, 'e_{' + (i + 1) + '}', ex - 22, ey[i] + ch / 2, { size: 16, color: i < 2 ? K.v : K.bad });
        slots(ctx, ex, ey[i], r, { cw, ch, size: 14, color: i < 2 ? K.v : C.RED_E, textColor: C.GREY_A });
      });
      Fv.forEach((r, i) => {
        tx(ctx, 'f_{' + (i + 1) + '}', fx - 22, fy[i] + ch / 2, { size: 16, color: K.w });
        slots(ctx, fx, fy[i], r, { cw, ch, size: 14, color: K.w, textColor: C.GREY_A });
      });
      const x1 = ex + 4 * cw + 18 + 10, x2 = fx - 40, zx = 480, zy = 256;
      dot(ctx, zx, zy, K.bad, 15, { hollow: true }); tx(ctx, '0', zx, zy + 1, { size: 16, color: K.bad });
      if (mode === 'T') {
        vec(ctx, x1, ey[0] + 11, x2, fy[0] + 11, K.T, { width: 2.6 }); tx(ctx, 'T: × 5', 480, ey[0] + 1, { size: 15, color: K.T });
        vec(ctx, x1, ey[1] + 11, x2, fy[1] + 11, K.T, { width: 2.6 }); tx(ctx, 'T: × √2', 480, ey[1] + 1, { size: 15, color: K.T });
        vec(ctx, x1, ey[2] + 17, zx - 18, zy - 6, K.bad, { width: 2 }); vec(ctx, x1, ey[3] + 17, zx - 18, zy + 6, K.bad, { width: 2 });
      }
      const back = mode === 'T' ? ['T^{*}: × 5', 'T^{*}: × √2'] : ['T^{†}: ÷ 5', 'T^{†}: ÷ √2'];
      const bc = mode === 'T' ? C.GOLD_E : K.f;
      vec(ctx, x2, fy[0] + 25, x1, ey[0] + 25, bc, { width: 2.2, dash: [6, 4] }); tx(ctx, back[0], 480, ey[0] + 40, { size: 15, color: bc });
      vec(ctx, x2, fy[1] + 25, x1, ey[1] + 25, bc, { width: 2.2, dash: [6, 4] }); tx(ctx, back[1], 480, ey[1] + 40, { size: 15, color: bc });
      vec(ctx, x2, fy[2] + 17, zx + 18, zy - 4, K.bad, { width: 2, dash: [6, 4] });
      sans(ctx, 'null T = span(e_{3}, e_{4})', 190, 340, K.bad, { size: 14 });
      sans(ctx, 'f_{3} ⊥ range T', 774, 280, K.w, { size: 14 });
    }
    const L = F.layer(s, (ctx, p) => {
      // ---- step 0: the adjoint
      fade(ctx, W(p, 0), () => {
        bases(ctx, p, 'T');
        panel(ctx, 70, 362, 820, 106, { color: C.GREY_D });
        rows(ctx, [
          ['Tv = 5⟨v, e_{1}⟩f_{1} + √2⟨v, e_{2}⟩f_{2}', K.T, 15.5],
          ['⟨Tv, w⟩ = Σ s_{k}⟨v, e_{k}⟩⟨f_{k}, w⟩ = ⟨v, Σ s_{k}⟨w, f_{k}⟩e_{k}⟩', C.GREY_A, 15.5],
          ['T^{*}w = 5⟨w, f_{1}⟩e_{1} + √2⟨w, f_{2}⟩e_{2}', C.GOLD_E, 15.5]], 480, 384, { lh: 30 });
      });
      // ---- step 1: the pseudoinverse on w = (1, 2, 3)
      fade(ctx, W(p, 1), () => {
        bases(ctx, p, 'D');
        panel(ctx, 40, 352, 880, 118, { color: C.GREY_D });
        tx(ctx, 'w =', 76, 372, { size: 15, color: K.w });
        slots(ctx, 96, 358, ['1', '2', '3'], { cw: 38, ch: 28, size: 14.5, color: K.w });
        tx(ctx, '⟨w, f_{1}⟩ = -1,  ⟨w, f_{2}⟩ = 3,  ⟨w, f_{3}⟩ = 2 (dropped, f_{3} ⊥ range T)', 520, 372, { size: 14.5, color: K.w });
        tx(ctx, 'T^{†}w = (-1/5)e_{1} + (3/√2)e_{2} =', 168, 410, { size: 15, color: K.f });
        slots(ctx, 306, 396, ['1.5', '1.5', '0', '-0.2'], { cw: 44, ch: 28, size: 14.5, color: K.v });
        tx(ctx, '∈ span(e_{1}, e_{2}) = (null T)^{⊥}', 640, 410, { size: 14.5, color: K.v });
        tx(ctx, 'T(T^{†}w) =', 126, 448, { size: 15, color: K.T });
        slots(ctx, 180, 434, ['1', '0', '3'], { cw: 38, ch: 28, size: 14.5, color: K.w });
        tx(ctx, '= ⟨w, f_{1}⟩f_{1} + ⟨w, f_{2}⟩f_{2} = P_{range T}w,  the point of range T closest to w', 324, 448, { size: 14.5, color: K.hi, align: 'left' });
      });
      // ---- step 2: the worked map
      fade(ctx, W(p, 2), () => {
        LP(ctx, 'M(T) and M(T^{*}T) = M(T)^{t}M(T)', K.T);
        tx(ctx, 'M(T) =', 92, 140, { size: 15, color: K.T });
        matrix(ctx, 126, 98, [['0', '0', '0', '-5'], ['0', '0', '0', '0'], ['1', '1', '0', '0']], { cw: 38, ch: 28, size: 15, color: (r, c) => (r === 0 && c === 3 ? K.T : r === 2 && c < 2 ? K.T : C.GREY_C) });
        sans(ctx, 'T(x_{1}, x_{2}, x_{3}, x_{4}) = (-5x_{4}, 0, x_{1} + x_{2})', 250, 208, C.GREY_A);
        tx(ctx, 'T^{*}T =', 110, 316, { size: 15, color: K.e });
        matrix(ctx, 150, 256, [['1', '1', '0', '0'], ['1', '1', '0', '0'], ['0', '0', '0', '0'], ['0', '0', '0', '25']], {
          cw: 38, ch: 28, size: 15, color: (r, c) => (r < 2 && c < 2 ? K.e : r === 3 && c === 3 ? K.e : C.GREY_C), bg: (r, c) => (r < 2 && c < 2 ? K.e : r === 3 && c === 3 ? K.s : null) });
        rows(ctx, [['block [[1, 1], [1, 1]]: eigenvalues 2, 0', K.e, 14.5], ['corner 25;  zero row and column: 0', K.e, 14.5]], 250, 404, { lh: 28 });
        RP(ctx, 'eigenvalues 25, 2, 0, 0:  s_{1} = 5,  s_{2} = √2', K.s);
        rows(ctx, [
          ['e_{1} = (0, 0, 0, 1),  T^{*}Te_{1} = 25e_{1}', K.v],
          ['Te_{1} = (-5, 0, 0)', K.w],
          ['f_{1} = Te_{1}/5 = (-1, 0, 0)', K.s],
          ['e_{2} = (1, 1, 0, 0)/√2,  T^{*}Te_{2} = 2e_{2}', K.v],
          ['Te_{2} = (0, 0, 2/√2) = (0, 0, √2)', K.w],
          ['f_{2} = Te_{2}/√2 = (0, 0, 1)', K.s],
          ['m = 2 = rank T', C.GREY_A, 14.5, 'sans']], 710, 112, { lh: 46 });
      });
      // ---- step 3: A = B D C^*
      fade(ctx, W(p, 3), () => {
        panel(ctx, 30, 52, 900, 420, { color: C.GREY_D, title: 'p × n = 3 × 4,  rank m = 2:  A = B D C^{*}', titleColor: K.T });
        const y0 = 130;
        tx(ctx, 'A', 140, y0 - 22, { size: 16, color: K.T });
        matrix(ctx, 62, y0, [['0', '0', '0', '-5'], ['0', '0', '0', '0'], ['1', '1', '0', '0']], { cw: 40, ch: 32, size: 15, color: () => K.T });
        tx(ctx, '=', 248, y0 + 48, { size: 18 });
        tx(ctx, 'B  (3 × 2)', 318, y0 - 22, { size: 15, color: K.w });
        matrix(ctx, 270, y0, [['-1', '0'], ['0', '0'], ['0', '1']], { cw: 48, ch: 32, size: 15, color: () => K.w });
        tx(ctx, 'D  (2 × 2)', 444, y0 - 22, { size: 15, color: K.s });
        matrix(ctx, 390, y0 + 16, [['5', '0'], ['0', '√2']], { cw: 54, ch: 32, size: 15, color: (r, c) => (r === c ? K.s : C.GREY_C) });
        tx(ctx, 'C^{*}  (2 × 4)', 640, y0 - 22, { size: 15, color: K.v });
        matrix(ctx, 524, y0 + 16, [['0', '0', '0', '1'], ['1/√2', '1/√2', '0', '0']], { cw: 58, ch: 32, size: 15, color: () => K.v });
        sans(ctx, 'columns f_{1}, f_{2}', 318, y0 + 116, K.w);
        sans(ctx, 'diag(s_{1}, s_{2})', 444, y0 + 116, K.s);
        sans(ctx, 'rows e_{1}^{*}, e_{2}^{*}', 640, y0 + 116, K.v);
        rows(ctx, [
          ['BD = (5f_{1}, √2f_{2}) = (Ae_{1}, Ae_{2}) = AC', C.GREY_A, 15],
          ['so ACC^{*} = BDC^{*}, and CC^{*} is the orthogonal projection onto (null A)^{⊥} = span(e_{1}, e_{2})', C.GREY_A, 15],
          ['A kills null A, so ACC^{*} = A:  A = BDC^{*}', K.hi, 15]], 480, 300, { lh: 36 });
        sans(ctx, 'row 1 of BDC^{*}: -1·5·(0, 0, 0, 1) = (0, 0, 0, -5);  row 3: 1·√2·(1, 1, 0, 0)/√2 = (1, 1, 0, 0)', 480, 420, K.s, { size: 13.5 });
      });
      // ---- step 4: storage
      fade(ctx, W(p, 4), () => {
        panel(ctx, 30, 52, 900, 420, { color: C.GREY_D, title: 'storage:  p = n = 10,000,  rank m = 20', titleColor: K.s });
        const S = 300, x0 = 70, y0 = 110;
        ctx.save(); ctx.fillStyle = K.T; ctx.globalAlpha = 0.18; ctx.fillRect(x0, y0, S, S); ctx.restore();
        ctx.save(); ctx.strokeStyle = K.T; ctx.lineWidth = 2; ctx.strokeRect(x0, y0, S, S); ctx.restore();
        tx(ctx, 'A: p × n', x0 + S / 2, y0 + S / 2 - 12, { size: 16, color: K.T });
        tx(ctx, '100,000,000 numbers', x0 + S / 2, y0 + S / 2 + 14, { size: 15, color: K.T });
        const sx = 420, w20 = Math.max(S * 20 / 10000, 2);
        tx(ctx, '=', 396, y0 + S / 2, { size: 20, color: C.GREY_A });
        // B: p x m strip, D: m x m, C^*: m x n strip, drawn to the scale of A (widths 0.6 units, shown 2 units)
        ctx.save(); ctx.fillStyle = K.w; ctx.fillRect(sx, y0, w20, S); ctx.restore();
        ctx.save(); ctx.fillStyle = K.s; ctx.fillRect(sx + 14, y0, w20, w20); ctx.restore();
        ctx.save(); ctx.fillStyle = K.v; ctx.fillRect(sx + 28, y0, S, w20); ctx.restore();
        sans(ctx, 'B: 10,000 × 20', sx - 4, y0 + S + 22, K.w, { align: 'left' });
        sans(ctx, 'D: 20 × 20', sx + 4, y0 - 16, K.s, { align: 'left' });
        sans(ctx, 'C^{*}: 20 × 10,000', sx + 28 + S, y0 - 16, K.v, { align: 'right' });
        sans(ctx, 'the three factors, drawn to the same scale as A', sx + 28 + S / 2, y0 + 36, C.GREY_B, { size: 13.5 });
        rows(ctx, [
          ['m(p + m + n) = 20 · 20,020 = 400,400', K.s, 16],
          ['p n = 100,000,000', K.T, 16],
          ['100,000,000 / 400,400 ≈ 249.75', K.hi, 16],
          ['about 0.4% of the numbers of A', C.GREY_B, 14.5, 'sans']], sx + 28 + S / 2 + 10, y0 + 110, { lh: 40 });
      });
    }, { st: 0 });
    const n = F.note(s, 'Immediate adjoint formula: T^{∗} w = s_{1} ⟨w, f_{1}⟩ e_{1} + ⋯ + s_{m} ⟨w, f_{m}⟩ e_{m} for every w ∈ W.');
    s.step('7.77 Given SVD Tv = Σ<sub>k=1</sub><sup>m</sup> s<sub>k</sub> ⟨v, e<sub>k</sub>⟩ f<sub>k</sub>, compute ⟨Tv, w⟩ = sum s<sub>k</sub> ⟨v, e<sub>k</sub>⟩⟨f<sub>k</sub>, w⟩ = ⟨v, sum s<sub>k</sub> ⟨w, f<sub>k</sub>⟩ e<sub>k</sub>⟩.', t => {
      F.say(t, n, 'Immediate adjoint formula: T^{∗} w = s_{1} ⟨w, f_{1}⟩ e_{1} + ⋯ + s_{m} ⟨w, f_{m}⟩ e_{m} for every w ∈ W.');
    });
    s.step('7.78 For T<sup>†</sup> w: let v = Σ<sub>k=1</sub><sup>m</sup> (⟨w, f<sub>k</sub>⟩ / s<sub>k</sub>) e<sub>k</sub>; note v lies in span(e<sub>1</sub>, …, e<sub>m</sub>) = (null T)<sup>⊥</sup>.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'And Tv = Σ_{k=1}^{m} ⟨w, f_{k}⟩ f_{k} = P_{range T} w (since f_{1}, …, f_{m} is an ONB of range T), so v = T^{†} w.');
    });
    s.step('7.79 Worked example T(x<sub>1</sub>,x<sub>2</sub>,x<sub>3</sub>,x<sub>4</sub>) = (−5 x<sub>4</sub>, 0, x<sub>1</sub> + x<sub>2</sub>): T<sup>∗</sup> T has eigs 25, 2, 0, 0, so s<sub>1</sub> = 5 and s<sub>2</sub> = √(2).', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'e_{1} = (0,0,0,1) → f_{1} = Te_{1}/5 = (−1,0,0); e_{2} = (1,1,0,0)/rt2 → f_{2} = Te_{2}/rt2 = (0,0,1).');
    });
    s.step('7.80 Matrix SVD of rank-m p × n matrix A: put f<sub>1</sub>, …, f<sub>m</sub> as columns of B (p × m), diag(s<sub>1</sub>, …, s<sub>m</sub>) as D (m × m), and e<sub>1</sub>, …, e<sub>m</sub> as columns of C (n × m).', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Check AC = BD on F^{m} → multiply by C^{∗}: A C C^{∗} = B D C^{∗}, and C C^{∗} projects onto (null A)^{⊥}, so A C C^{∗} = A.');
    });
    s.step('Book p. 277 Compression arithmetic: storing A directly costs p·n numbers, whereas storing B, D and C costs m(p + m + n).', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'When rank m << min(p, n) (e.g. p = n = 10,000, m = 20 → 400,400 vs 100,000,000), storage drops about 250-fold.');
    });
    s.done();
  })();
  // ---------------------------------------------------------------- Scene 6: pp. 272 & 274
  (function () {
    if (!document.getElementById('s-spectral-vs-svd-comparison-table')) return;
    const s = new Scene('#s-spectral-vs-svd-comparison-table');
    F.title(s, 'Section 7E synthesis: eigenvalues and the Spectral Theorem versus singular values and the SVD');
    const Pl = plane({ x: 50, y: 88, w: 400, h: 240, xr: [-1.9, 1.9], yr: [-1.4, 1.4] });
    const Pr = plane({ x: 510, y: 88, w: 400, h: 240, xr: [-1.9, 1.9], yr: [-1.4, 1.4] });
    const R90 = [[0, -1], [1, 0]], T1 = [[1, 1], [0, 0]], Bs = [[1.2, 0.4], [0.4, 1.2]], Sh = [[1, 1], [0, 1]], D = svd2(Sh);
    const L = F.layer(s, (ctx, p) => {
      const O = [0, 0], pl = 1 - W(p, 3) - W(p, 4);
      fade(ctx, pl, () => {
        LP(ctx, 'eigenvalues:  Tv = λv', K.e); RP(ctx, 'singular values:  Te_{k} = s_{k}f_{k}', K.s);
        Pl.draw(ctx); Pr.draw(ctx);
      });
      // ---- step 0: rotation by 90 degrees
      fade(ctx, W(p, 0), () => {
        circP(ctx, Pl, O, 1, K.v, { width: 1.6, dash: [4, 4] });
        for (let i = 0; i < 6; i++) {
          const a = i * PI / 6 + 0.2, v = [Math.cos(a), Math.sin(a)], w = mv(R90, v);
          arr(ctx, Pl, O, sc(0.95, v), C.BLUE_E, { width: 1.6 }); arr(ctx, Pl, O, sc(0.95, w), C.TEAL_E, { width: 1.6, dash: [4, 3] });
        }
        arr(ctx, Pl, O, [1, 0], K.v, { width: 3 }); lab(ctx, Pl, [1, 0], 'v', K.v, 12, 14);
        arr(ctx, Pl, O, [0, 1], K.w, { width: 3 }); lab(ctx, Pl, [0, 1], 'Tv', K.w, 16, -2);
        raP(ctx, Pl, O, [1, 0], [0, 1], 12);
        rows(ctx, [['T(x, y) = (-y, x):  Tv ⊥ v for every v', C.GREY_A, 14.5], ['no line is mapped into itself', K.bad, 14.5, 'sans'],
          ['real eigenvalues: none (over C: ±i)', K.e, 14.5]], 250, 372, { lh: 30 });
        circP(ctx, Pr, O, 1, K.w, { width: 2.6, fill: K.w, fa: 0.08 });
        arr(ctx, Pr, O, [1, 0], K.v, { width: 3 }); lab(ctx, Pr, [1, 0], 'e_{1}', K.v, 14, 14);
        arr(ctx, Pr, O, [0, 1], K.s, { width: 3 }); lab(ctx, Pr, [0, 1], 'f_{1} = Te_{1}', K.s, 12, -8, { align: 'left' });
        arr(ctx, Pr, O, [0, -1], K.v, { width: 3 }); lab(ctx, Pr, [0, -1], 'e_{2}', K.v, 16, 4);
        arr(ctx, Pr, O, [1, 0], K.s, { width: 1.6, dash: [5, 4] });
        lab(ctx, Pr, [1, 0], 'f_{2} = Te_{2}', K.s, 12, -12, { align: 'left' });
        rows(ctx, [['T^{*}T = I:  the circle maps onto itself', C.GREY_A, 14.5], ['e_{1} = (1, 0), e_{2} = (0, -1);  f_{1} = (0, 1), f_{2} = (1, 0)', K.v, 14],
          ['singular values s_{1} = s_{2} = 1', K.s, 14.5]], 710, 372, { lh: 30 });
      });
      // ---- step 1: the zero tests
      fade(ctx, W(p, 1), () => {
        line(ctx, Pl, O, [1, -1], K.bad, { width: 2, dash: [6, 4] });
        line(ctx, Pl, O, [1, 0], K.e, { width: 1.4, dash: [3, 4] });
        arr(ctx, Pl, O, [1, 0], K.v, { width: 3 }); lab(ctx, Pl, [0.3, 0.24], 'T(1, 0) = (1, 0):  λ = 1', K.e, 0, 0, { align: 'left', size: 14.5 });
        arr(ctx, Pl, O, [-0.8, 0.8], K.v, { width: 3 }); lab(ctx, Pl, [-0.8, 0.8], 'T(-1, 1) = 0:  λ = 0', K.bad, 10, -14, { align: 'left', size: 14.5 });
        rows(ctx, [['T(x, y) = (x + y, 0)', C.GREY_A, 15], ['λ = 0 iff null T ≠ {0} iff T not invertible', K.bad, 14.5], ['(here dim V < ∞, so injective iff invertible)', C.GREY_B, 14, 'sans']], 250, 372, { lh: 30 });
        circP(ctx, Pr, O, 1, K.v, { width: 1.6, dash: [4, 4] });
        line(ctx, Pr, O, [1, -1], K.bad, { width: 2, dash: [6, 4] });
        sg(ctx, Pr, [-R2, 0], [R2, 0], K.w, { width: 5 }); dt(ctx, Pr, [R2, 0], K.w, 4); dt(ctx, Pr, [-R2, 0], K.w, 4);
        arr(ctx, Pr, O, [1 / R2, 1 / R2], K.v, { width: 3 }); lab(ctx, Pr, [1 / R2, 1 / R2], 'e_{1}', K.v, 12, -6);
        arr(ctx, Pr, O, [1 / R2, -1 / R2], K.bad, { width: 3 }); lab(ctx, Pr, [1 / R2, -1 / R2], 'e_{2} ∈ null T', K.bad, 12, 8, { align: 'left' });
        lab(ctx, Pr, [R2, 0], 'Te_{1} = √2f_{1}', K.w, -4, -16, { size: 14.5 });
        rows(ctx, [['s_{1} = √2,  s_{2} = 0', K.s, 15], ['0 is a singular value iff T not injective (7.68a)', K.bad, 14.5], ['also for T: V → W with dim W ≠ dim V', C.GREY_B, 14, 'sans']], 710, 372, { lh: 30 });
      });
      // ---- step 2: one ONB versus two ONBs
      fade(ctx, W(p, 2), () => {
        const u1 = [1 / R2, 1 / R2], u2 = [-1 / R2, 1 / R2];
        circP(ctx, Pl, O, 1, K.v, { width: 1.6, dash: [4, 4] });
        ellM(ctx, Pl, Bs, K.w, { fill: K.w, fa: 0.08 });
        arr(ctx, Pl, O, sc(1.6, u1), K.w, { width: 2.6 }); arr(ctx, Pl, O, sc(0.8, u2), K.w, { width: 2.6 });
        arr(ctx, Pl, O, u1, K.v, { width: 3.2, dash: [5, 3] }); arr(ctx, Pl, O, u2, K.v, { width: 3.2, dash: [5, 3] });
        raP(ctx, Pl, O, u1, u2, 11);
        lab(ctx, Pl, u1, 'e_{1}', K.v, 14, 8); lab(ctx, Pl, u2, 'e_{2}', K.v, -12, -8);
        lab(ctx, Pl, sc(1.6, u1), 'Te_{1} = 1.6e_{1}', K.w, 8, -6, { align: 'left' });
        lab(ctx, Pl, sc(0.8, u2), 'Te_{2} = 0.8e_{2}', K.w, -10, 16, { align: 'right' });
        rows(ctx, [['T = T^{*} = [[1.2, 0.4], [0.4, 1.2]]', C.GREY_A, 14.5], ['One orthonormal basis e_{1}, e_{2}', K.v, 14.5, 'sans'], ['for both the domain and the codomain', K.v, 14.5, 'sans']], 250, 372, { lh: 30 });
        circP(ctx, Pr, O, 1, K.v, { width: 1.6, dash: [4, 4] });
        ellM(ctx, Pr, Sh, K.w, { fill: K.w, fa: 0.08 });
        arr(ctx, Pr, O, D.e1, K.v, { width: 3.2 }); arr(ctx, Pr, O, D.e2, K.v, { width: 3.2 });
        arr(ctx, Pr, O, D.f1, K.s, { width: 3, dash: [5, 3] }); arr(ctx, Pr, O, D.f2, K.s, { width: 3, dash: [5, 3] });
        arr(ctx, Pr, O, sc(D.s1, D.f1), K.w, { width: 2.4 });
        lab(ctx, Pr, D.e1, 'e_{1}', K.v, -6, -12); lab(ctx, Pr, D.e2, 'e_{2}', K.v, -12, -8);
        lab(ctx, Pr, D.f1, 'f_{1}', K.s, 4, 18); lab(ctx, Pr, D.f2, 'f_{2}', K.s, 14, -6);
        lab(ctx, Pr, sc(D.s1, D.f1), 'Te_{1} = 1.618f_{1}', K.w, -4, -14, { size: 14.5 });
        rows(ctx, [['shear T(x, y) = (x + y, y): not normal', C.GREY_A, 14.5], ['Two orthonormal bases: e_{k} in V, f_{k} in W', K.s, 14.5, 'sans'], ['Te_{k} = s_{k}f_{k} works for every T', K.s, 14.5]], 710, 372, { lh: 30 });
      });
      // ---- step 3: the proofs over R and over C
      fade(ctx, W(p, 3), () => {
        panel(ctx, 30, 52, 900, 420, { color: C.GREY_D, title: 'what each theorem needs, over R and over C', titleColor: C.GREY_A });
        box(ctx, 70, 100, 330, 64, ['Real Spectral Theorem (7.29)', 'T self-adjoint'], K.e, { size: 14.5 });
        box(ctx, 70, 196, 330, 64, ['Complex Spectral Theorem (7.31)', 'T normal'], K.e, { size: 14.5 });
        sans(ctx, 'two separate proofs', 235, 290, K.e);
        box(ctx, 520, 140, 370, 74, ['T^{*}T is positive, hence self-adjoint', 'over R and over C'], K.U, { size: 14.5 });
        vec(ctx, 402, 132, 518, 166, K.U, { width: 2 }); vec(ctx, 402, 228, 518, 190, K.U, { width: 2 });
        sans(ctx, 'either theorem applies to T^{*}T', 460, 120, K.U, { size: 13.5 });
        box(ctx, 520, 270, 370, 74, ['ONB e_{1}, .., e_{n} with T^{*}Te_{k} = s_{k}^{2}e_{k}', 'f_{k} = Te_{k}/s_{k}'], K.v, { size: 14.5 });
        vec(ctx, 705, 216, 705, 268, K.v, { width: 2 });
        box(ctx, 520, 380, 370, 64, ['SVD (7.70): one proof, word for word', 'for every T ∈ L(V, W), F = R or C'], K.s, { size: 14.5 });
        vec(ctx, 705, 346, 705, 378, K.s, { width: 2 });
        rows(ctx, [['eigenvalues of T itself may fail to exist over R', C.GREY_B, 14, 'sans'], ['(rotation by 90°), so R and C split', C.GREY_B, 14, 'sans'],
          ['singular values only use T^{*}T ≥ 0,', K.s, 14, 'sans'], ['whose eigenvalues are real and ≥ 0', K.s, 14, 'sans']], 235, 340, { lh: 26 });
      });
      // ---- step 4: |lambda| against the singular values
      fade(ctx, W(p, 4), () => {
        panel(ctx, 30, 52, 900, 420, { color: C.GREY_D, title: 'every eigenvalue satisfies s_{n} ≤ |λ| ≤ s_{1}', titleColor: C.GREY_A });
        const X = v => 190 + v * 150, rowsY = [150, 258, 366];
        const data = [
          { name: 'T = [[1, 2], [2, 1]] (self-adjoint)', s: [3, 1], l: [3, 1], lt: ['|3|', '|-1|'], c: K.e, note: ['eigenvalues 3, -1', 's = 3, 1 = |λ|'] },
          { name: 'rotation by 90° (normal over C)', s: [1, 1], l: [1], lt: ['|±i|'], c: K.e, note: ['eigenvalues ±i', 's = 1, 1 = |λ|'] },
          { name: 'shear [[1, 1], [0, 1]] (not normal)', s: [PHI, 1 / PHI], l: [1], lt: ['|1|'], c: K.hi, note: ['eigenvalue 1 (twice)', 's_{2} = 0.618 ≤ 1 ≤ 1.618 = s_{1}'] }];
        data.forEach((d, i) => {
          const y = rowsY[i];
          head(ctx, d.name, X(1.65), y - 40, C.GREY_A, { size: 14.5 });
          seg(ctx, X(0), y, X(3.3), y, C.GREY_C, { width: 1.4 });
          for (let v = 0; v <= 3; v++) { seg(ctx, X(v), y - 5, X(v), y + 5, C.GREY_C, { width: 1.2 }); tx(ctx, String(v), X(v), y + 18, { size: 13, font: 'sans', color: C.GREY_C }); }
          ctx.save(); ctx.fillStyle = K.s; ctx.globalAlpha = 0.25; ctx.fillRect(X(d.s[1]), y - 7, X(d.s[0]) - X(d.s[1]) + 1, 14); ctx.restore();
          d.s.forEach((v, j) => { dot(ctx, X(v), y, K.s, 6); tx(ctx, 's_{' + (j + 1) + '}', X(v) + (d.s[0] === d.s[1] ? (j ? -12 : 12) : 0), y + 34, { size: 14, color: K.s }); });
          d.l.forEach((v, j) => { dot(ctx, X(v), y, d.c, 6, { hollow: true }); tx(ctx, d.lt[j], X(v), y - 16, { size: 14, color: d.c }); });
          d.note.forEach((t, j) => tx(ctx, t, 710, y - 10 + 22 * j, { size: 14.5, color: d.c, align: 'left' }));
          
        });
        sans(ctx, 'self-adjoint or complex normal: the singular values are exactly the |λ_{k}| (Ex 7E.7, 7E.15)', 480, 438, K.e, { size: 14 });
      });
    }, { st: 0 });
    const n = F.note(s, 'Even on R^{2} → R^{2}, eigenvalues can be the empty list (90-deg rotation), while singular values always exist (here 1, 1).');
    s.step('Book p. 272 Comparison 1 (Domain/Codomain): eigenvalues are defined only for operators (W = V), while singular values exist for every T ∈ L(V, W).', t => {
      F.say(t, n, 'Even on R^{2} → R^{2}, eigenvalues can be the empty list (90-deg rotation), while singular values always exist (here 1, 1).');
    });
    s.step('Book p. 272 Comparison 2 (Zero test): 0 is an eigenvalue of T ∈ L(V) iff T is not invertible (equivalently, not injective).', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, '0 is a singular value of T ∈ L(V, W) iff T is not injective (7.68a).');
    });
    s.step('Book p. 274 Comparison 3 (One ONB vs Two ONBs): Spectral Theorem uses one ONB e<sub>1</sub>, …, e<sub>n</sub> for both domain and codomain, and needs T self-adjoint (R) or normal (C).', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'SVD uses two orthonormal lists e_{1}, …, e_{m} ∈ V and f_{1}, …, f_{m} ∈ W (Te_{k} = s_{k} f_{k}), and works for every T.');
    });
    s.step('Book p. 274 Comparison 4 (Field Unified Proof): Real and Complex Spectral Theorems need separate proofs, while one SVD proof covers both R and C.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Once the Spectral Theorem is proved for positive T^{∗} T, the same SVD proof works word for word over R and over C.');
    });
    s.step('Ex 7E.7 & 7E.15 Bridge when W = V: if T is self-adjoint or complex normal, the singular values are the absolute values |λ<sub>k</sub>| of the eigenvalues.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'For a general operator T ∈ L(V), every eigenvalue λ is sandwiched between extreme singular values: s_{n} ≤ |λ| ≤ s_{1}.');
    });
    s.done();
  })();
  // ---------------------------------------------------------------- Scene 7: 7.82-7.92
  (function () {
    if (!document.getElementById('s-operator-norm-and-eckart-young-782-792')) return;
    const s = new Scene('#s-operator-norm-and-eckart-young-782-792');
    F.title(s, 'Section 7F (7.82-7.92): the operator norm ||T|| = s_{1}, and the truncated SVD T_{k} as best rank-k fit');
    const Tm = [[1, 1], [0, 1]], D = svd2(Tm), { e1, e2, f1, f2, s1, s2 } = D;
    const Pn = plane({ x: 50, y: 84, w: 400, h: 270, xr: [-2, 2], yr: [-1.75, 1.75] });
    const Pg = plane({ x: 548, y: 108, w: 350, h: 200, xr: [0, 180], yr: [0, 2], equal: false, grid: false });
    const Pa = plane({ x: 50, y: 86, w: 400, h: 250, xr: [-2, 2], yr: [-1.3, 1.3] });
    const Pb = plane({ x: 510, y: 86, w: 400, h: 250, xr: [-2, 2], yr: [-1.3, 1.3] });
    const T1 = [[s1 * f1[0] * e1[0], s1 * f1[0] * e1[1]], [s1 * f1[1] * e1[0], s1 * f1[1] * e1[1]]];
    const Tt = [[Tm[0][0] - T1[0][0], Tm[0][1] - T1[0][1]], [Tm[1][0] - T1[1][0], Tm[1][1] - T1[1][1]]];
    const g = [0.8, 0.6], h = [1, 0.5], u = [-0.6, 0.8], Tu = mv(Tm, u);
    const A5 = [[0.5, 0.333, 0.25, 0.2, 0.167], [0.2, 0.167, 0.143, 0.125, 0.111], [0.1, 0.0909, 0.0833, 0.0769, 0.0714],
      [0.0588, 0.0556, 0.0526, 0.05, 0.0476], [0.0385, 0.037, 0.0357, 0.0345, 0.0333]];
    const sv5 = [0.810945, 0.0814485, 0.00427673, 0.000106304, 9.63674e-7];
    const svT = ['0.810945', '0.0814485', '0.00427673', '0.000106304', '9.63674 × 10^{-7}'];
    const L = F.layer(s, (ctx, p) => {
      const O = [0, 0];
      // ---- step 0: ||Tv|| <= s_1 ||v||
      fade(ctx, W(p, 0), () => {
        LP(ctx, 'unit circle, its image, and the circle of radius s_{1}', K.s);
        Pn.draw(ctx);
        circP(ctx, Pn, O, 1, K.v, { width: 1.8, dash: [4, 4] });
        ellM(ctx, Pn, Tm, K.w, { fill: K.w, fa: 0.1 });
        circP(ctx, Pn, O, s1, K.s, { width: 1.8, dash: [6, 4] });
        arr(ctx, Pn, O, e1, K.v, { width: 3 }); lab(ctx, Pn, e1, 'e_{1}', K.v, -12, -6);
        arr(ctx, Pn, O, sc(s1, f1), K.w, { width: 3.2 }); lab(ctx, Pn, sc(s1, f1), 'Te_{1} = s_{1}f_{1}', K.w, 6, 20, { align: 'left' });
        dt(ctx, Pn, sc(s1, f1), K.hi, 5); dt(ctx, Pn, sc(-s1, f1), K.hi, 5);
        lab(ctx, Pn, [-1.15, 1.35], 'radius s_{1} = 1.618', K.s, 0, 0, { size: 14.5 });
        lab(ctx, Pn, [-0.98, -0.36], '||v|| = 1', K.v, 0, 0, { size: 14 });
        rows(ctx, [['the ellipse T(circle) lies inside radius s_{1}', K.s, 14, 'sans'], ['and touches it only at ±Te_{1}', K.hi, 14, 'sans']], 250, 404, { lh: 26 });
        RP(ctx, '||Tv|| for v = (cos θ, sin θ),  T = shear', K.w);
        Pg.draw(ctx);
        for (const v of [0, 45, 90, 135, 180]) tx(ctx, v + '°', Pg.X(v), Pg.Y(0) + 16, { size: 13, font: 'sans', color: C.GREY_C });
        for (const v of [0, 1, 2]) tx(ctx, String(v), Pg.X(0) - 8, Pg.Y(v), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
        seg(ctx, Pg.X(0), Pg.Y(s1), Pg.X(180), Pg.Y(s1), K.s, { width: 1.2, dash: [5, 4] });
        seg(ctx, Pg.X(0), Pg.Y(s2), Pg.X(180), Pg.Y(s2), K.s, { width: 1.2, dash: [5, 4] });
        ctx.save(); ctx.strokeStyle = K.w; ctx.lineWidth = 2.6; ctx.beginPath();
        for (let i = 0; i <= 180; i++) { const t = i * PI / 180, q = mv(Tm, [Math.cos(t), Math.sin(t)]); const X = Pg.X(i), Y = Pg.Y(nrm(q)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
        ctx.stroke(); ctx.restore();
        const t1 = Math.atan2(e1[1], e1[0]) * 180 / PI;
        dot(ctx, Pg.X(t1), Pg.Y(s1), K.hi, 5); dot(ctx, Pg.X(t1 + 90), Pg.Y(s2), K.s, 5);
        tx(ctx, 's_{1} = 1.618 at θ = 58.3° (v = e_{1})', Pg.X(t1) + 10, Pg.Y(s1) - 14, { size: 13.5, color: K.hi, align: 'left' });
        tx(ctx, 's_{2} = 0.618 at 148.3°', Pg.X(t1 + 90), Pg.Y(s2) + 18, { size: 13.5, color: K.s });
        rows(ctx, [
          ['||Tv||^{2} = Σ s_{k}^{2}|⟨v, e_{k}⟩|^{2} ≤ s_{1}^{2} Σ |⟨v, e_{k}⟩|^{2} ≤ s_{1}^{2}||v||^{2}', C.GREY_A, 14],
          ['||T|| = max_{||v|| ≤ 1} ||Tv|| = s_{1} = 1.618', K.hi, 15],
          ['so ||Tv|| ≤ ||T|| ||v|| for all v', K.s, 14.5]], 710, 362, { lh: 32 });
      });
      // ---- step 1: Example 7.90
      fade(ctx, W(p, 1), () => {
        LP(ctx, 'A_{j,k} = 1/(j^{2} + k) on R^{5}', K.T);
        matrix(ctx, 62, 110, A5.map(r => r.map(v => String(v))), { cw: 74, ch: 34, size: 14, color: (r, c) => K.T, bg: (r, c) => (r + c < 2 ? K.T : null) });
        rows(ctx, [['rows shrink like 1/j^{2}: nearly dependent rows', C.GREY_B, 14, 'sans'], ['so A is invertible but close to singular', C.GREY_B, 14, 'sans'],
          ['entries rounded to 3 significant digits', C.GREY_C, 13.5, 'sans']], 250, 312, { lh: 28 });
        rows(ctx, [['||A|| = s_{1} ≈ 0.81', K.s, 15], ['||A^{-1}|| = 1/s_{5} ≈ 1.04 × 10^{6}', K.bad, 15]], 250, 410, { lh: 30 });
        RP(ctx, 'singular values on a log scale', K.s);
        const X = v => 590 + (Math.log10(v) + 7) * 46;
        seg(ctx, X(1e-7), 412, X(1), 412, C.GREY_C, { width: 1.2 });
        for (let e = -7; e <= 0; e++) { seg(ctx, X(Math.pow(10, e)), 407, X(Math.pow(10, e)), 417, C.GREY_C, { width: 1.2 }); tx(ctx, '10^{' + e + '}', X(Math.pow(10, e)), 432, { size: 13, color: C.GREY_C }); }
        sv5.forEach((v, i) => {
          const y = 112 + i * 58;
          bar(ctx, X(1e-7), y, X(v) - X(1e-7), 1, i === 0 ? K.s : i === 4 ? K.bad : C.GREEN_E, 's_{' + (i + 1) + '}', { h: 18 });
          tx(ctx, svT[i], X(v) + 8, y + 22, { size: 13.5, color: i === 4 ? K.bad : K.s, align: i > 2 ? 'left' : 'right' });
        });
      });
      // ---- step 2: T_1 and the tail T - T_1
      fade(ctx, W(p, 2), () => {
        LP(ctx, 'T_{1}v = s_{1}⟨v, e_{1}⟩f_{1}  (rank 1)', K.T); RP(ctx, '(T - T_{1})v = s_{2}⟨v, e_{2}⟩f_{2}', K.bad);
        Pa.draw(ctx); Pb.draw(ctx);
        ellM(ctx, Pa, Tm, K.w, { width: 1.2, dash: [3, 4] });
        circP(ctx, Pa, O, 1, K.v, { width: 1.6, dash: [4, 4] });
        sg(ctx, Pa, sc(-s1, f1), sc(s1, f1), K.T, { width: 5 });
        dt(ctx, Pa, sc(s1, f1), K.T, 5); dt(ctx, Pa, sc(-s1, f1), K.T, 5);
        arr(ctx, Pa, O, e1, K.v, { width: 2.6 }); lab(ctx, Pa, e1, 'e_{1}', K.v, -12, -6);
        lab(ctx, Pa, sc(s1, f1), 'T_{1}e_{1} = 1.618f_{1}', K.T, -4, -16, { size: 14.5 });
        rows(ctx, [['T_{1} maps the circle onto a segment', K.T, 14.5, 'sans'], ['dim range T_{1} = 1', K.T, 14.5], ['dashed: the ellipse T(circle)', C.GREY_C, 14, 'sans']], 250, 370, { lh: 28 });
        circP(ctx, Pb, O, 1, K.v, { width: 1.6, dash: [4, 4] });
        circP(ctx, Pb, O, s2, K.s, { width: 1.6, dash: [6, 4] });
        sg(ctx, Pb, sc(-s2, f2), sc(s2, f2), K.bad, { width: 5 });
        arr(ctx, Pb, O, e2, K.v, { width: 2.6 }); lab(ctx, Pb, e2, 'e_{2}', K.v, -12, -4);
        dt(ctx, Pb, sc(s2, f2), K.hi, 5);
        tx(ctx, '(T - T_{1})e_{2} = 0.618f_{2}', 524, 108, { size: 14.5, color: K.bad, align: 'left' });
        rows(ctx, [['the tail kills e_{1} and keeps s_{2}⟨v, e_{2}⟩f_{2}', K.bad, 14.5, 'sans'], ['its largest singular value is s_{2}', K.bad, 14.5, 'sans'], ['||T - T_{1}|| = s_{2} = 0.618', K.hi, 15]], 710, 370, { lh: 28 });
      });
      // ---- steps 3-4: any S of rank <= 1 does no better
      fade(ctx, G(p, 3), () => {
        const lA = 1 - W(p, 4);
        fade(ctx, lA, () => {
          LP(ctx, 'any S with dim range S ≤ 1', K.T);
          Pa.draw(ctx);
          line(ctx, Pa, O, h, K.U, { width: 1.6, dash: [6, 4] });
          lab(ctx, Pa, [1.85, 0.925], 'range S', K.U, -4, -14, { size: 14, align: 'right' });
          line(ctx, Pa, O, u, K.bad, { width: 1.6 });
          lab(ctx, Pa, [0.62, -1.12], 'null S', K.bad, 0, 0, { size: 14, align: 'left' });
          arr(ctx, Pa, O, e1, K.v, { width: 2.6 }); lab(ctx, Pa, e1, 'e_{1}', K.v, -12, -6);
          arr(ctx, Pa, O, e2, K.v, { width: 2.6 }); lab(ctx, Pa, e2, 'e_{2}', K.v, -12, -6);
          const Se1 = sc(e1[0] * g[0] + e1[1] * g[1], h), Se2 = sc(e2[0] * g[0] + e2[1] * g[1], h);
          arr(ctx, Pa, O, Se1, K.T, { width: 3.2 }); lab(ctx, Pa, Se1, 'Se_{1}', K.T, 10, 14, { align: 'left' });
          arr(ctx, Pa, O, Se2, K.T, { width: 3.2 }); lab(ctx, Pa, Se2, 'Se_{2}', K.T, -8, 16, { align: 'right', size: 14.5 });
          arr(ctx, Pa, O, u, K.bad, { width: 3.2 }); lab(ctx, Pa, u, 'u', K.bad, 12, -4);
          rows(ctx, [['Sv = ⟨v, (0.8, 0.6)⟩(1, 0.5);  Se_{1}, Se_{2} dependent', K.T, 14], ['0.365 Se_{1} + 0.931 Se_{2} = 0', K.T, 14.5], ['u = 0.365e_{1} + 0.931e_{2} = (-0.6, 0.8),  Su = 0', K.bad, 14.5]], 250, 368, { lh: 28 });
        });
        RP(ctx, '(T - S)u = Tu lies on the ellipse', K.w);
        Pb.draw(ctx);
        ellM(ctx, Pb, Tm, K.w, { fill: K.w, fa: 0.08 });
        circP(ctx, Pb, O, 1, K.v, { width: 1.4, dash: [4, 4] });
        circP(ctx, Pb, O, s2, K.s, { width: 2, dash: [6, 4], fill: K.s, fa: 0.08 });
        arr(ctx, Pb, O, u, K.bad, { width: 2.4, dash: [5, 3] }); lab(ctx, Pb, u, 'u', K.bad, -10, -6);
        arr(ctx, Pb, O, Tu, K.w, { width: 3.4 }); lab(ctx, Pb, Tu, 'Tu = (0.2, 0.8)', K.w, 12, 14, { align: 'left' });
        lab(ctx, Pb, [0.45, -0.88], 'radius s_{2} = 0.618', K.s, 0, 0, { size: 14 });
        fade(ctx, W(p, 3), () => rows(ctx, [['Su = 0, so (T - S)u = Tu', K.bad, 14.5], ['the ellipse stays outside radius s_{2}', K.s, 14.5, 'sans'], ['||Tu|| = √0.68 = 0.825 ≥ 0.618', K.hi, 15]], 710, 370, { lh: 28 }));
        fade(ctx, W(p, 4), () => rows(ctx, [['||T - S|| ≥ ||(T - S)u|| / ||u||', K.hi, 15], ['≥ s_{2} = ||T - T_{1}||', K.hi, 15], ['T_{1} is a best rank-1 approximation', K.s, 14.5, 'sans']], 710, 370, { lh: 28 }));
        fade(ctx, W(p, 4), () => {
          LP(ctx, '||Tu||^{2} = s_{1}^{2}|a_{1}|^{2} + s_{2}^{2}|a_{2}|^{2}', K.s);
          const x0 = 190, scl = 360;
          bar(ctx, x0, 140, 0.34894, scl, K.s, 's_{1}^{2}|a_{1}|^{2}');
          tx(ctx, '2.618 · 0.365^{2} = 0.349', x0 + 4, 166, { size: 14, color: K.s, align: 'left' });
          bar(ctx, x0, 210, 0.33106, scl, C.GREEN_E, 's_{2}^{2}|a_{2}|^{2}');
          tx(ctx, '0.382 · 0.931^{2} = 0.331', x0 + 4, 236, { size: 14, color: K.s, align: 'left' });
          bar(ctx, x0, 290, 0.68, scl, K.w, '||Tu||^{2}');
          tx(ctx, '0.349 + 0.331 = 0.680', x0 + 4, 316, { size: 14, color: K.w, align: 'left' });
          seg(ctx, x0 + 0.382 * scl, 120, x0 + 0.382 * scl, 330, K.hi, { width: 1.6, dash: [5, 4] });
          tx(ctx, 's_{2}^{2}||u||^{2} = 0.382', x0 + 0.382 * scl, 346, { size: 14, color: K.hi });
          rows(ctx, [['each s_{j} ≥ s_{k+1} for j ≤ k + 1 = 2:', C.GREY_B, 14, 'sans'], ['Σ s_{j}^{2}|a_{j}|^{2} ≥ s_{2}^{2} Σ |a_{j}|^{2} = s_{2}^{2}||u||^{2}', K.s, 14.5]], 250, 398, { lh: 30 });
        });
      });
    }, { st: 0 });
    const n = F.note(s, 'Defines ‖T‖ = max_{‖v‖≤1} ‖Tv‖ = max_{‖v‖=1} ‖Tv‖ = s_{1}, the largest singular value.');
    s.step('7.82-7.88 Bessel\'s inequality on SVD gives ‖Tv‖<sup>2</sup> = sum s<sub>k</sub><sup>2</sup> |⟨v,e<sub>k</sub>⟩|<sup>2</sup> ≤ s<sub>1</sub><sup>2</sup> ‖v‖<sup>2</sup>, with equality at v = e<sub>1</sub>.', t => {
      F.say(t, n, 'Defines ‖T‖ = max_{‖v‖≤1} ‖Tv‖ = max_{‖v‖=1} ‖Tv‖ = s_{1}, the largest singular value.');
    });
    s.step('7.90 Re-measured 5x5 matrix A<sub>j,k</sub> = 1/(j<sup>2</sup> + k) on R<sup>5</sup> (Book p. 283):', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 's_{1} = 0.810945 (‖T‖ ~ 0.8) and s_{5} = 9.6367e-7 (‖T^{−1}‖ = 1/s_{5} ~ 1.04 x 10^{6}).');
    });
    s.step('7.92 Best rank-≤k approximation (1 ≤ k &lt; m): chop SVD after k terms to get T<sub>k</sub> v = s<sub>1</sub>⟨v,e<sub>1</sub>⟩f<sub>1</sub> + ⋯ + s<sub>k</sub>⟨v,e<sub>k</sub>⟩f<sub>k</sub>.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Tail T − T_{k} has largest singular value s_{k+1} (achieved at e_{k+1}), so ‖T − T_{k}‖ = s_{k+1}.');
    });
    s.step('7.92 Lower bound for any S ∈ L(V, W) with dim range S ≤ k: the k+1 vectors Se<sub>1</sub>, …, Se<sub>k+1</sub> are linearly dependent.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Pick a_{1}, …, a_{k+1} not all 0 with Σ_{j=1}^{k+1} a_{j} Se_{j} = 0, and set u = sum a_{j} e_{j} ≠ 0, so Su = 0.');
    });
    s.step('7.92 Evaluate ‖(T − S)u‖<sup>2</sup> = ‖Tu‖<sup>2</sup> = Σ<sub>j=1</sub><sup>k+1</sup> s<sub>j</sub><sup>2</sup> |a<sub>j</sub>|<sup>2</sup> ≥ s<sub>k+1</sub><sup>2</sup> sum |a<sub>j</sub>|<sup>2</sup> = s<sub>k+1</sub><sup>2</sup> ‖u‖<sup>2</sup>.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Hence ‖T − S‖ ≥ ‖(T − S)u‖ / ‖u‖ ≥ s_{k+1} = ‖T − T_{k}‖ (proving T_{k} is a best rank-≤k approximation).');
    });
    s.done();
  })();
  // ---------------------------------------------------------------- Scene 8: 7.93-7.94, Ex 7F.26-30
  (function () {
    if (!document.getElementById('s-polar-decomposition-and-closest-unitary-793')) return;
    const s = new Scene('#s-polar-decomposition-and-closest-unitary-793');
    F.title(s, 'Section 7F (7.93): polar decomposition T = S√(T^{*}T) of the shear T(x, y) = (x + y, y)');
    const Tm = [[1, 1], [0, 1]], D = svd2(Tm), { e1, e2, f1, f2, s1, s2 } = D;
    const Rm = [[2 / R5, 1 / R5], [1 / R5, 3 / R5]], Sm = [[2 / R5, 1 / R5], [-1 / R5, 2 / R5]], thS = Math.atan2(-1, 2);
    const Pz = plane({ x: 50, y: 86, w: 400, h: 272, xr: [-1.35, 2.45], yr: [-1.1, 2.05] });
    const Pa = plane({ x: 50, y: 86, w: 400, h: 262, xr: [-1.9, 1.9], yr: [-1.5, 1.5] });
    const Pb = plane({ x: 510, y: 86, w: 400, h: 262, xr: [-1.9, 1.9], yr: [-1.5, 1.5] });
    const Pc = plane({ x: 510, y: 86, w: 400, h: 262, xr: [-1.1, 1.9], yr: [-1.05, 1.05] });
    const Pg = plane({ x: 92, y: 100, w: 350, h: 230, xr: [-180, 180], yr: [0, 3], equal: false, grid: false });
    const Rot = t => [[Math.cos(t), -Math.sin(t)], [Math.sin(t), Math.cos(t)]], Ref = t => [[Math.cos(t), Math.sin(t)], [Math.sin(t), -Math.cos(t)]];
    const dist = E => svd2([[Tm[0][0] - E[0][0], Tm[0][1] - E[0][1]], [Tm[1][0] - E[1][0], Tm[1][1] - E[1][1]]]).s1;
    const L = F.layer(s, (ctx, p) => {
      const O = [0, 0];
      // ---- step 0: the complex analogy
      fade(ctx, W(p, 0), () => {
        LP(ctx, 'in C:  z = (z/|z|) |z|,  |z| = √(conj(z) z)', K.e);
        Pz.draw(ctx);
        circP(ctx, Pz, O, 1, K.s, { width: 1.8 });
        const z = [1.2, 1.6], zu = [0.6, 0.8];
        arr(ctx, Pz, O, [2, 0], K.s, { width: 3.4 }); lab(ctx, Pz, [2, 0], '|z| = 2', K.s, -4, 18);
        ang(ctx, Pz, O, 0, Math.atan2(1.6, 1.2), 1.15 * Pz.k, K.T, { dash: [5, 4] });
        arr(ctx, Pz, O, zu, K.w, { width: 3 }); lab(ctx, Pz, zu, 'z/|z|', K.w, -12, 2, { align: 'right' });
        arr(ctx, Pz, O, z, K.v, { width: 3.4 }); lab(ctx, Pz, z, 'z = 1.2 + 1.6i', K.v, 10, -6, { align: 'left' });
        rows(ctx, [['z/|z| = 0.6 + 0.8i on the unit circle', K.w, 14.5], ['stretch by |z| ≥ 0, then turn by the unit number z/|z|', C.GREY_B, 14, 'sans']], 250, 400, { lh: 28 });
        RP(ctx, 'for operators:  T = S√(T^{*}T)', K.T);
        tx(ctx, 'T', 562, 128, { size: 15, color: K.T }); tx(ctx, 'S (unitary)', 704, 128, { size: 15, color: K.w }); tx(ctx, '√(T^{*}T) (positive)', 850, 128, { size: 15, color: K.s });
        matrix(ctx, 530, 146, [['1', '1'], ['0', '1']], { cw: 32, ch: 28, size: 15, color: () => K.T });
        tx(ctx, '=', 608, 174, { size: 15 });
        tx(ctx, '(1/√5)', 644, 174, { size: 14.5, color: K.w });
        matrix(ctx, 676, 146, [['2', '1'], ['-1', '2']], { cw: 34, ch: 28, size: 15, color: () => K.w });
        tx(ctx, '(1/√5)', 790, 174, { size: 14.5, color: K.s });
        matrix(ctx, 822, 146, [['2', '1'], ['1', '3']], { cw: 34, ch: 28, size: 15, color: () => K.s });
        rows(ctx, [
          ['T^{*}T = [[1, 1], [1, 2]] is positive for every T', C.GREY_A, 14.5],
          ['|z| = √(conj(z) z)   ↔   √(T^{*}T)', K.s, 15],
          ['z/|z| on the unit circle   ↔   unitary S', K.w, 15],
          ['check: (1/5)[[2, 1], [-1, 2]][[2, 1], [1, 3]] = [[1, 1], [0, 1]]', C.GREY_B, 13.5]], 710, 266, { lh: 44 });
      });
      // ---- step 1: S sends e_k to f_k; sqrt(T^*T) stretches along e_k
      fade(ctx, W(p, 1), () => {
        LP(ctx, 'Sv = ⟨v, e_{1}⟩f_{1} + ⟨v, e_{2}⟩f_{2}:  ONB to ONB', K.w);
        Pa.draw(ctx);
        circP(ctx, Pa, O, 1, K.v, { width: 1.6, dash: [4, 4] });
        arr(ctx, Pa, O, e1, K.v, { width: 3 }); arr(ctx, Pa, O, e2, K.v, { width: 3 });
        arr(ctx, Pa, O, f1, K.w, { width: 3 }); arr(ctx, Pa, O, f2, K.w, { width: 3 });
        lab(ctx, Pa, e1, 'e_{1}', K.v, -6, -12); lab(ctx, Pa, e2, 'e_{2}', K.v, -14, -4);
        lab(ctx, Pa, f1, 'f_{1} = Se_{1}', K.w, 10, 10, { align: 'left' }); lab(ctx, Pa, f2, 'f_{2} = Se_{2}', K.w, -8, -12, { align: 'right' });
        ang(ctx, Pa, O, Math.atan2(f1[1], f1[0]), Math.atan2(e1[1], e1[0]), 0.62 * Pa.k, K.T, { width: 2 });
        ang(ctx, Pa, O, Math.atan2(f2[1], f2[0]), Math.atan2(e2[1], e2[0]), 0.62 * Pa.k, K.T, { width: 2 });
        rows(ctx, [['S turns every vector by -26.57°', K.T, 14.5, 'sans'], ['S = (1/√5)[[2, 1], [-1, 2]],  S^{*}S = I', K.w, 14.5]], 250, 384, { lh: 28 });
        RP(ctx, '√(T^{*}T)v = s_{1}⟨v, e_{1}⟩e_{1} + s_{2}⟨v, e_{2}⟩e_{2}', K.s);
        Pb.draw(ctx);
        circP(ctx, Pb, O, 1, K.v, { width: 1.6, dash: [4, 4] });
        ellM(ctx, Pb, Rm, K.s, { fill: K.s, fa: 0.1 });
        arr(ctx, Pb, O, sc(s1, e1), K.s, { width: 3.2 }); arr(ctx, Pb, O, sc(s2, e2), K.s, { width: 3.2 });
        arr(ctx, Pb, O, e1, K.v, { width: 2, dash: [5, 3] }); arr(ctx, Pb, O, e2, K.v, { width: 2, dash: [5, 3] });
        lab(ctx, Pb, sc(s1, e1), '1.618e_{1}', K.s, 10, 0, { align: 'left' }); lab(ctx, Pb, sc(s2, e2), '0.618e_{2}', K.s, -14, 2, { align: 'right' });
        rows(ctx, [['T^{*}Tv = Σ s_{k}^{2}⟨v, e_{k}⟩e_{k}: take square roots of 2.618, 0.382', K.s, 14], ['√(T^{*}T) = (1/√5)[[2, 1], [1, 3]]:  same axes e_{1}, e_{2}', K.s, 14]], 710, 384, { lh: 28 });
      });
      // ---- step 2: compose
      fade(ctx, W(p, 2), () => {
        LP(ctx, 'circle  →  √(T^{*}T)(circle)  →  S√(T^{*}T)(circle)', K.T);
        Pa.draw(ctx);
        const c = p.c, k1 = clamp(c * 2), k2 = clamp(c * 2 - 1);
        const M1 = [[lerp(1, Rm[0][0], k1), lerp(0, Rm[0][1], k1)], [lerp(0, Rm[1][0], k1), lerp(1, Rm[1][1], k1)]];
        const M = mm(Rot(thS * k2), M1);
        circP(ctx, Pa, O, 1, K.v, { width: 1.4, dash: [4, 4] });
        ellM(ctx, Pa, Rm, K.s, { width: 1.4, dash: [5, 4] });
        ellM(ctx, Pa, Tm, K.w, { width: 1.4, dash: [2, 4] });
        ellM(ctx, Pa, M, k2 > 0.99 ? K.w : K.s, { fill: K.w, fa: 0.12, width: 2.8 });
        const ax1 = mv(M, sc(1, e1)), ax2 = mv(M, sc(1, e2));
        arr(ctx, Pa, O, ax1, K.T, { width: 2.6 }); arr(ctx, Pa, O, ax2, K.T, { width: 2.6 });
        ang(ctx, Pa, O, Math.atan2(e1[1], e1[0]) + thS * k2, Math.atan2(e1[1], e1[0]), 1.25 * Pa.k, K.T, { dash: [4, 3] });
        rows(ctx, [['first stretch along e_{1}, e_{2} by 1.618, 0.618 (green)', K.s, 14, 'sans'], ['then turn by -26.57° onto f_{1}, f_{2} (teal = T(circle))', K.w, 14, 'sans']], 250, 384, { lh: 28 });
        RP(ctx, 'one vector: v = (0, 1)', K.v);
        Pb.draw(ctx);
        const v = [0, 1], Rv = mv(Rm, v), Tv = mv(Sm, Rv);
        arr(ctx, Pb, O, v, K.v, { width: 3 }); lab(ctx, Pb, v, 'v', K.v, -12, -4);
        arr(ctx, Pb, O, Rv, K.s, { width: 3 }); lab(ctx, Pb, Rv, '√(T^{*}T)v = (1, 3)/√5', K.s, 8, 4, { align: 'left' });
        arr(ctx, Pb, O, Tv, K.w, { width: 3.4 }); lab(ctx, Pb, Tv, 'S(√(T^{*}T)v) = (1, 1) = Tv', K.w, 8, 16, { align: 'left' });
        ang(ctx, Pb, O, Math.atan2(Tv[1], Tv[0]), Math.atan2(Rv[1], Rv[0]), 0.9 * Pb.k, K.T, { dash: [4, 3] });
        rows(ctx, [['S(Σ s_{k}⟨v, e_{k}⟩e_{k}) = Σ s_{k}⟨v, e_{k}⟩f_{k} = Tv', K.hi, 14.5], ['(1/√5)[[2, 1], [-1, 2]](1, 3)/√5 = (5, 5)/5 = (1, 1)', C.GREY_A, 14]], 710, 384, { lh: 28 });
      });
      // ---- step 3: each factor is diagonal in its own ONB
      fade(ctx, W(p, 3), () => {
        LP(ctx, '√(T^{*}T): real ONB e_{1}, e_{2}', K.s);
        Pa.draw(ctx);
        ellM(ctx, Pa, Rm, K.s, { fill: K.s, fa: 0.1 });
        circP(ctx, Pa, O, 1, K.v, { width: 1.4, dash: [4, 4] });
        arr(ctx, Pa, O, e1, K.v, { width: 3 }); arr(ctx, Pa, O, e2, K.v, { width: 3 }); raP(ctx, Pa, O, e1, e2, 10);
        lab(ctx, Pa, e1, 'e_{1}', K.v, 12, -2); lab(ctx, Pa, e2, 'e_{2}', K.v, -12, -8);
        rows(ctx, [['√(T^{*}T)e_{1} = 1.618e_{1},  √(T^{*}T)e_{2} = 0.618e_{2}', K.s, 14.5], ['S has no real eigenvector (a rotation);  over C:', C.GREY_B, 14, 'sans'],
          ['S(1, i) = ((2 + i)/√5)(1, i),  S(1, -i) = ((2 - i)/√5)(1, -i)', K.w, 14]], 250, 382, { lh: 28 });
        RP(ctx, 'eigenvalues in C', K.e);
        Pc.draw(ctx);
        circP(ctx, Pc, O, 1, K.w, { width: 1.8 });
        dt(ctx, Pc, [2 / R5, 1 / R5], K.e, 7); dt(ctx, Pc, [2 / R5, -1 / R5], K.e, 7);
        lab(ctx, Pc, [2 / R5, 1 / R5], '(2 + i)/√5', K.e, 10, -10, { align: 'left' });
        lab(ctx, Pc, [2 / R5, -1 / R5], '(2 - i)/√5', K.e, 10, 12, { align: 'left' });
        dt(ctx, Pc, [s1, 0], K.s, 7); dt(ctx, Pc, [s2, 0], K.s, 7);
        lab(ctx, Pc, [s1, 0], '1.618', K.s, 0, -14); lab(ctx, Pc, [s2, 0], '0.618', K.s, -6, 18, { align: 'right' });
        lab(ctx, Pc, [-1.05, 0.98], 'S: on |z| = 1', K.w, 0, 0, { size: 14, align: 'left' });
        lab(ctx, Pc, [1.0, -0.9], '√(T^{*}T): on [0, ∞)', K.s, 0, 0, { size: 14, align: 'left' });
        rows(ctx, [['ONB of S: (1, i)/√2, (1, -i)/√2;  of √(T^{*}T): e_{1}, e_{2}', C.GREY_A, 14], ['different ONBs, so T itself need not be normal', K.hi, 14, 'sans'],
          ['Ex 7F.30: T = SR, R ≥ 0  ⇒  R = √(T^{*}T)', K.s, 14.5]], 710, 382, { lh: 28 });
      });
      // ---- step 4: uniqueness of S, and the closest unitary
      fade(ctx, W(p, 4), () => {
        LP(ctx, '||T - E|| over unitary E', K.w);
        for (const v of [-180, -90, 0, 90, 180]) tx(ctx, v + '°', Pg.X(v), Pg.Y(0) + 16, { size: 13, font: 'sans', color: C.GREY_C });
        for (const v of [0, 1, 2, 3]) tx(ctx, String(v), Pg.X(-180) - 8, Pg.Y(v), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
        seg(ctx, Pg.X(-180), Pg.Y(0), Pg.X(180), Pg.Y(0), C.GREY_C, { width: 1.3 });
        seg(ctx, Pg.X(-180), Pg.Y(0), Pg.X(-180), Pg.Y(3), C.GREY_C, { width: 1.3 });
        const cur = (f, col, dash) => {
          ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.setLineDash(dash || []); ctx.beginPath();
          for (let i = -180; i <= 180; i += 2) { const X = Pg.X(i), Y = Pg.Y(f(i * PI / 180)); i > -180 ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
          ctx.stroke(); ctx.restore();
        };
        cur(t => dist(Rot(t)), K.w); cur(t => dist(Ref(t)), K.f, [6, 4]);
        const tS = thS * 180 / PI;
        dot(ctx, Pg.X(tS), Pg.Y(1 / PHI), K.hi, 6);
        tx(ctx, 'E = S: 0.618 = max |s_{k} - 1|', Pg.X(tS) + 10, Pg.Y(1 / PHI) + 22, { size: 13.5, color: K.hi, align: 'left' });
        tx(ctx, 'rotations by θ', Pg.X(75), Pg.Y(1.3), { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'reflections (dashed)', Pg.X(75), Pg.Y(1.05), { size: 14, color: K.f, align: 'left' });
        rows(ctx, [['minimum at θ = -26.57°, the polar factor S', K.hi, 14.5, 'sans'], ['Ex 7F.27: ||T - S|| ≤ ||T - E|| for every unitary E', K.w, 14.5]], 250, 380, { lh: 28 });
        sans(ctx, 'θ', Pg.X(180) + 12, Pg.Y(0) - 10, C.GREY_B);
        RP(ctx, 'non-invertible T(x, y) = (x + y, 0): S not unique', K.bad);
        Pb.draw(ctx);
        circP(ctx, Pb, O, 1, K.v, { width: 1.4, dash: [4, 4] });
        const a1 = [1 / R2, 1 / R2], a2 = [1 / R2, -1 / R2];
        arr(ctx, Pb, O, a1, K.v, { width: 3 }); lab(ctx, Pb, a1, 'e_{1}', K.v, 10, -6);
        arr(ctx, Pb, O, a2, K.bad, { width: 3 }); lab(ctx, Pb, a2, 'e_{2} ∈ null T', K.bad, 10, 10, { align: 'left' });
        arr(ctx, Pb, O, [1, 0], K.w, { width: 3 }); lab(ctx, Pb, [1, 0], 'f_{1}', K.w, 10, 16);
        arr(ctx, Pb, O, [0, 1], K.w, { width: 2.6, dash: [5, 3] }); lab(ctx, Pb, [0, 1], 'Se_{2} = (0, 1)?', K.w, 8, -6, { align: 'left' });
        arr(ctx, Pb, O, [0, -1], K.w, { width: 2.6, dash: [5, 3] }); lab(ctx, Pb, [0, -1], 'or (0, -1)?', K.w, 8, 8, { align: 'left' });
        rows(ctx, [['s = √2, 0;  f_{2} may be ±(0, 1)', C.GREY_A, 14.5], ['both S = (1/√2)[[1, 1], [±1, ∓1]] are unitary', K.w, 14], ['and give T = S√(T^{*}T):  S is unique iff T invertible', K.hi, 14]], 710, 380, { lh: 28 });
      });
    }, { st: 0, c: 0 });
    const n = F.note(s, 'Start with SVD Tv = Σ_{k=1}^{m} s_{k} ⟨v, e_{k}⟩ f_{k} (7.94) and extend e_{1}, …, e_{m} and f_{1}, …, f_{m} to ONBs of V.');
    s.step('7.93 Analogy with z = (z/|z|) √(conj(z) z): for any T ∈ L(V) (over R or C), T<sup>∗</sup> T is positive, and T = S √(T<sup>∗</sup> T) for some unitary S.', t => {
      F.say(t, n, 'Start with SVD Tv = Σ_{k=1}^{m} s_{k} ⟨v, e_{k}⟩ f_{k} (7.94) and extend e_{1}, …, e_{m} and f_{1}, …, f_{m} to ONBs of V.');
    });
    s.step('7.93 Define S ∈ L(V) by Sv = ⟨v, e<sub>1</sub>⟩ f<sub>1</sub> + ⋯ + ⟨v, e<sub>n</sub>⟩ f<sub>n</sub> (sending ONB e<sub>1</sub>, …, e<sub>n</sub> to ONB f<sub>1</sub>, …, f<sub>n</sub>), so S is unitary.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Meanwhile T^{∗} Tv = Σ_{k=1}^{m} s_{k}^{2} ⟨v, e_{k}⟩ e_{k}, so √(T^{∗} T)v = Σ_{k=1}^{m} s_{k} ⟨v, e_{k}⟩ e_{k}.');
    });
    s.step('7.93 Compose S with √(T<sup>∗</sup> T):', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      t.to(L, { c: 1 }, { dur: 2.6, delay: 0.6 });
      F.say(t, n, 'S(√(T^{∗} T)v) = S(Σ_{k=1}^{m} s_{k} ⟨v, e_{k}⟩ e_{k}) = Σ_{k=1}^{m} s_{k} ⟨v, e_{k}⟩ f_{k} = Tv.');
    });
    s.step('Book p. 285 Warning & Ex 7F.31: over C, S and √(T<sup>∗</sup> T) are each diagonalizable in an ONB, though in general the two ONBs differ.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'And Ex 7F.30 proves that in any factorization T = S R (S unitary, R positive), R equals √(T^{∗} T).');
    });
    s.step('Ex 7F.26-27 Unitary factor S is unique iff T is invertible (m = n), and S minimizes ‖T − E‖ over all unitary E.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Procrustes optimality in geometry, robotics, and orthogonal weight projection.');
    });
    s.done();
  })();
  // ---------------------------------------------------------------- Scene 9: 7.95-7.111
  (function () {
    if (!document.getElementById('s-ellipsoids-boxes-volume-and-normal-table-795-7111')) return;
    const s = new Scene('#s-ellipsoids-boxes-volume-and-normal-table-795-7111');
    F.title(s, 'Section 7F (7.95-7.111): T maps balls to ellipsoids and e-boxes to f-boxes, scaling volume by s_{1} ⋯ s_{n}');
    // T = 2 f_1 e_1^* + 1 f_2 e_2^* with e_1 = (0.6, 0.8), e_2 = (-0.8, 0.6), f_1 = (1, 0), f_2 = (0, 1)
    const Tm = [[1.2, 1.6], [-0.8, 0.6]], e1 = [0.6, 0.8], e2 = [-0.8, 0.6], f1 = [1, 0], f2 = [0, 1];
    const Pv = plane({ x: 50, y: 88, w: 400, h: 250, xr: [-2.3, 2.3], yr: [-1.5, 1.5] });
    const Pw = plane({ x: 510, y: 88, w: 400, h: 250, xr: [-2.3, 2.3], yr: [-1.5, 1.5] });
    const mk = (x, y) => plane({ x, y: 92, w: 200, h: 196, xr: [-2.3, 2.3], yr: [-2.2, 2.2] });
    const Q = [mk(40, 0), mk(250, 0), mk(500, 0), mk(710, 0)];
    const Sp = [[1.2, 0], [0, 0.6]], TS = mm(Tm, Sp), DTS = svd2(TS), T2 = [[1, 1], [0.5, 0.5]], D2 = svd2(T2);
    const u = [-0.5, -0.7], Tu = mv(Tm, u);
    const Pc = plane({ x: 60, y: 92, w: 380, h: 330, xr: [-1.5, 1.5], yr: [-1.3, 1.3] });
    // e-aligned grid cells of side h inside the unit disk, in e-coordinates (a, b)
    const hc = 0.25, cells = [];
    for (let a = -1; a < 1; a += hc) for (let b = -1; b < 1; b += hc) {
      const far = Math.max(Math.hypot(a, b), Math.hypot(a + hc, b), Math.hypot(a, b + hc), Math.hypot(a + hc, b + hc));
      if (far <= 1 + 1e-9) cells.push([a, b]);
    }
    const L = F.layer(s, (ctx, p) => {
      const O = [0, 0];
      const two = W(p, 0) + W(p, 2) + W(p, 3);
      fade(ctx, two, () => {
        LP(ctx, 'V = R^{2}', K.v); RP(ctx, 'W = R^{2}', K.w);
        Pv.draw(ctx); Pw.draw(ctx);
      });
      // ---- step 0: the ball and its image
      fade(ctx, W(p, 0), () => {
        circP(ctx, Pv, O, 1, K.v, { width: 2.2, fill: K.v, fa: 0.12, dash: [6, 4] });
        arr(ctx, Pv, O, e1, K.v, { width: 3 }); arr(ctx, Pv, O, e2, K.v, { width: 3 }); raP(ctx, Pv, O, e1, e2, 10);
        lab(ctx, Pv, e1, 'e_{1}', K.v, 12, -4); lab(ctx, Pv, e2, 'e_{2}', K.v, -12, -6);
        const v = [0.3, 0.5], w = mv(Tm, v);
        dt(ctx, Pv, v, K.hi, 5); lab(ctx, Pv, v, 'v = (0.3, 0.5)', K.hi, 8, 16, { align: 'left', size: 14.5 });
        lab(ctx, Pv, [-2.2, 1.3], 'B = {||v|| < 1}', K.v, 0, 0, { align: 'left', size: 15 });
        ellM(ctx, Pw, Tm, K.w, { width: 2.2, fill: K.w, fa: 0.12, dash: [6, 4] });
        arr(ctx, Pw, O, [2, 0], K.w, { width: 3 }); arr(ctx, Pw, O, [0, 1], K.w, { width: 3 });
        lab(ctx, Pw, [2, 0], '2f_{1}', K.w, -6, 18); lab(ctx, Pw, [0, 1], 'f_{2}', K.w, 14, -8);
        dt(ctx, Pw, w, K.hi, 5); lab(ctx, Pw, w, 'Tv = (1.16, 0.06)', K.hi, 4, -14, { size: 14.5 });
        lab(ctx, Pw, [-2.2, 1.3], 'T(B) = E(2f_{1}, 1f_{2})', K.w, 0, 0, { align: 'left', size: 15 });
        rows(ctx, [['T = [[1.2, 1.6], [-0.8, 0.6]]:  s_{1} = 2, s_{2} = 1', C.GREY_A, 14.5], ['e_{1} = (0.6, 0.8) ↦ 2f_{1},  e_{2} = (-0.8, 0.6) ↦ f_{2}', K.v, 14.5],
          ['||v||^{2} = 0.09 + 0.25 = 0.34 < 1', K.hi, 14.5]], 250, 372, { lh: 30 });
        rows(ctx, [['⟨w, f_{1}⟩/s_{1} = 1.16/2 = 0.58 = ⟨v, e_{1}⟩', K.s, 14.5], ['⟨w, f_{2}⟩/s_{2} = 0.06 = ⟨v, e_{2}⟩', K.s, 14.5],
          ['0.58^{2} + 0.06^{2} = 0.34 = ||v||^{2} < 1', K.hi, 14.5]], 710, 372, { lh: 30 });
      });
      // ---- step 1: ellipsoids to ellipsoids; non-invertible maps
      fade(ctx, W(p, 1), () => {
        panel(ctx, 30, 52, 440, 420, { color: K.w, title: 'invertible T:  T(E) = (TS)(B)', titleColor: K.w });
        panel(ctx, 490, 52, 440, 420, { color: K.bad, title: 'T′(x, y) = (x + y, 0.5x + 0.5y), not invertible', titleColor: K.bad });
        Q.forEach(P => P.draw(ctx));
        circP(ctx, Q[0], O, 1, C.GREY_C, { width: 1.2, dash: [3, 4] });
        ellM(ctx, Q[0], Sp, K.U, { fill: K.U, fa: 0.14 });
        tx(ctx, 'E = S(B) in V', Q[0].x + 100, 306, { size: 14.5, color: K.U });
        tx(ctx, 'S = diag(1.2, 0.6) ≥ 0', Q[0].x + 100, 330, { size: 14, color: K.U });
        ellM(ctx, Q[1], TS, K.w, { fill: K.w, fa: 0.14 });
        arr(ctx, Q[1], O, sc(DTS.s1, DTS.f1), K.s, { width: 2.4 }); arr(ctx, Q[1], O, sc(DTS.s2, DTS.f2), K.s, { width: 2.4 });
        tx(ctx, 'T(E) = (TS)(B)', Q[1].x + 100, 306, { size: 14.5, color: K.w });
        tx(ctx, 'axes 1.856, 0.776', Q[1].x + 100, 330, { size: 14, color: K.s });
        F.bow(ctx, 224, 150, 270, 150, K.T, { bend: -18 }); tx(ctx, 'T', 247, 128, { size: 15, color: K.T });
        rows(ctx, [['TS is invertible, so its SVD gives', C.GREY_B, 14, 'sans'], ['(TS)(B) = E(1.856 f′_{1}, 0.776 f′_{2})', K.w, 14.5], ['1.856 · 0.776 = 1.44 = |det TS| = 2 · 0.72', K.s, 14]], 250, 372, { lh: 28 });
        circP(ctx, Q[2], O, 1, K.v, { width: 1.8, fill: K.v, fa: 0.1 });
        line(ctx, Q[2], O, [1, -1], K.bad, { width: 1.6, dash: [6, 4] });
        tx(ctx, 'B in V', Q[2].x + 100, 306, { size: 14.5, color: K.v });
        tx(ctx, 'null T′ = span(1, -1)', Q[2].x + 100, 330, { size: 14, color: K.bad });
        line(ctx, Q[3], O, D2.f1, K.U, { width: 1.2, dash: [4, 4] });
        sg(ctx, Q[3], sc(-D2.s1, D2.f1), sc(D2.s1, D2.f1), K.w, { width: 5 });
        dt(ctx, Q[3], sc(D2.s1, D2.f1), K.w, 4, { hollow: true }); dt(ctx, Q[3], sc(-D2.s1, D2.f1), K.w, 4, { hollow: true });
        tx(ctx, 'T′(B) in range T′', Q[3].x + 100, 306, { size: 14.5, color: K.w });
        tx(ctx, 'half-length s_{1} = 1.581', Q[3].x + 100, 330, { size: 14, color: K.s });
        F.bow(ctx, 684, 150, 730, 150, K.T, { bend: -18 }); tx(ctx, 'T′', 707, 128, { size: 15, color: K.T });
        rows(ctx, [['s_{1} = √2 · √1.25 = 1.581,  s_{2} = 0', K.s, 14.5], ['B goes onto an open segment: the ellipsoid', K.w, 14, 'sans'], ['E(s_{1}f_{1}) in the 1-dimensional range T′ (Ex 7F.32)', K.w, 14]], 710, 372, { lh: 28 });
      });
      // ---- step 2: boxes
      fade(ctx, W(p, 2), () => {
        const sq = [[0, 0], [1, 0], [1, 1], [0, 1]].map(q => add(u, q));
        const eb = [O, e1, add(e1, e2), e2].map(q => add(u, q));
        polyP(ctx, Pv, sq, C.GREY_B, 0.1, { dash: [5, 4] });
        polyP(ctx, Pv, eb, K.v, 0.18, { width: 2.2 });
        dt(ctx, Pv, u, K.hi, 5); lab(ctx, Pv, u, 'u', K.hi, -10, 12);
        lab(ctx, Pv, add(u, [1, 0]), 'u + P(ε_{1}, ε_{2})', C.GREY_B, 10, 10, { align: 'left', size: 14 });
        lab(ctx, Pv, add(u, add(e1, e2)), 'u + P(e_{1}, e_{2})', K.v, -6, -12, { align: 'right', size: 14 });
        polyP(ctx, Pw, sq.map(q => mv(Tm, q)), C.GREY_B, 0.1, { dash: [5, 4] });
        polyP(ctx, Pw, eb.map(q => mv(Tm, q)), K.w, 0.2, { width: 2.2 });
        dt(ctx, Pw, Tu, K.hi, 5); lab(ctx, Pw, Tu, 'Tu', K.hi, -14, 10);
        lab(ctx, Pw, mv(Tm, add(u, [1, 0])), 'slanted', C.GREY_B, 8, 12, { align: 'left', size: 14 });
        lab(ctx, Pw, add(Tu, [2, 1]), 'Tu + P(2f_{1}, f_{2})', K.w, 8, -10, { align: 'left', size: 14 });
        rows(ctx, [['u = (-0.5, -0.7);  grey: the standard unit square', C.GREY_B, 14, 'sans'], ['blue: the box with edges e_{1}, e_{2}', K.v, 14, 'sans']], 250, 380, { lh: 28 });
        rows(ctx, [['T(square) has edges (1.2, -0.8), (1.6, 0.6): slanted', C.GREY_B, 14, 'sans'], ['T(e-box) has edges 2f_{1}, 1f_{2}: a box again', K.w, 14, 'sans'], ['Tu = (-1.72, -0.02)', K.hi, 14.5]], 710, 372, { lh: 28 });
      });
      // ---- step 3: volume
      fade(ctx, W(p, 3), () => {
        circP(ctx, Pv, O, 1, K.v, { width: 1.8 });
        ellM(ctx, Pw, Tm, K.w, { width: 1.8 });
        cells.forEach(([a, b]) => {
          const pv = [[a, b], [a + hc, b], [a + hc, b + hc], [a, b + hc]].map(([x, y]) => add(sc(x, e1), sc(y, e2)));
          polyP(ctx, Pv, pv, K.v, 0.22, { width: 0.8 });
          polyP(ctx, Pw, pv.map(q => mv(Tm, q)), K.w, 0.22, { width: 0.8 });
        });
        lab(ctx, Pv, [-2.2, 1.3], 'Ω = unit disk, area π', K.v, 0, 0, { align: 'left', size: 14.5 });
        lab(ctx, Pw, [-2.2, 1.3], 'T(Ω): area 2π', K.w, 0, 0, { align: 'left', size: 14.5 });
        const N = cells.length;
        rows(ctx, [[N + ' boxes P(0.25e_{1}, 0.25e_{2}), each of area 0.0625', K.v, 14], ['total ' + fmt(N * 0.0625, 4) + ' < π: finer boxes fill Ω', K.v, 14], ['vol(u + P(r_{1}e_{1}, r_{2}e_{2})) = r_{1}r_{2}', C.GREY_A, 14.5]], 250, 372, { lh: 28 });
        rows(ctx, [['each image box: 0.5 × 0.25 = 0.125 = 2 · 0.0625', K.w, 14], ['total ' + fmt(N * 0.125, 4) + ' = s_{1}s_{2} · ' + fmt(N * 0.0625, 4), K.w, 14], ['vol T(Ω) = s_{1}s_{2} vol Ω = 2π = π · 2 · 1', K.hi, 14.5]], 710, 372, { lh: 28 });
      });
      // ---- step 4: the table for normal operators
      fade(ctx, W(p, 4), () => {
        panel(ctx, 30, 52, 440, 420, { color: K.e, title: 'where the eigenvalues of a normal T lie', titleColor: K.e });
        Pc.draw(ctx);
        circP(ctx, Pc, O, 1, K.w, { width: 2.4, fill: C.YELLOW_D, fa: 0.06 });
        clipP(ctx, Pc, () => {
          seg(ctx, Pc.X(-1.5), Pc.Y(0), Pc.X(1.5), Pc.Y(0), K.e, { width: 2.6 });
          seg(ctx, Pc.X(0), Pc.Y(0), Pc.X(1.5), Pc.Y(0), K.s, { width: 5 });
          seg(ctx, Pc.X(0), Pc.Y(-1.3), Pc.X(0), Pc.Y(1.3), K.f, { width: 2.6 });
        });
        dt(ctx, Pc, [0, 0], K.U, 7); dt(ctx, Pc, [1, 0], K.U, 7);
        dot(ctx, Pc.X(0), Pc.Y(0), K.bad, 11, { hollow: true });
        lab(ctx, Pc, [-1.45, 0], 'R', K.e, 4, -14, { align: 'left' });
        lab(ctx, Pc, [1.45, 0], '[0, ∞)', K.s, 0, -14, { align: 'right' });
        lab(ctx, Pc, [0, 1.25], 'iR', K.f, 10, 0, { align: 'left' });
        lab(ctx, Pc, [1, 0], '1', K.U, 8, 16, { align: 'left' }); lab(ctx, Pc, [0, 0], '0', K.U, -10, 18, { align: 'right' });
        lab(ctx, Pc, [0.72, 0.72], '|λ| = 1', K.w, 8, -6, { align: 'left' });
        lab(ctx, Pc, [-0.5, -0.45], '|λ| < 1', C.YELLOW_D, 0, 0, { size: 14 });
        panel(ctx, 490, 52, 440, 420, { color: C.GREY_D, title: 'normal T on complex V (Book p. 293)', titleColor: C.GREY_A });
        const tab = [['T invertible', 'all λ ∈ C \\ {0}', K.bad], ['T self-adjoint', 'all λ ∈ R', K.e], ['T skew (T^{*} = -T)', 'all λ ∈ iR', K.f], ['T = P_{U} (projection)', 'all λ ∈ {0, 1}', K.U],
          ['T positive', 'all λ ∈ [0, ∞)', K.s], ['T unitary', 'all |λ| = 1', K.w], ['||T|| < 1', 'all |λ| < 1', C.YELLOW_D]];
        tab.forEach(([a, b, c], i) => {
          const y = 104 + i * 44;
          tx(ctx, a, 520, y, { size: 15, color: c, align: 'left' }); tx(ctx, 'iff', 700, y, { size: 15, color: C.GREY_B, font: 'sans' }); tx(ctx, b, 730, y, { size: 15, color: c, align: 'left' });
          if (i < tab.length - 1) seg(ctx, 510, y + 22, 910, y + 22, C.GREY_E, { width: 1 });
        });
        rows(ctx, [['normal: ||T|| = s_{1} = max |λ| (Ex 7E.7)', C.GREY_A, 14.5]], 710, 430);
      });
    }, { st: 0 });
    const n = F.note(s, 'w = Tv has ⟨w, f_{k}⟩/s_{k} = ⟨v, e_{k}⟩, so sum |⟨w, f_{k}⟩|^{2} / s_{k}^{2} = ‖v‖^{2}, which is < 1 exactly when v is in B.');
    s.step('7.95-7.99 Open unit ball B = {‖v‖ &lt; 1}; for invertible T with SVD Tv = Σ<sub>k=1</sub><sup>n</sup> s<sub>k</sub> ⟨v, e<sub>k</sub>⟩ f<sub>k</sub>, T(B) = E(s<sub>1</sub> f<sub>1</sub>, …, s<sub>n</sub> f<sub>n</sub>).', t => {
      F.say(t, n, 'w = Tv has ⟨w, f_{k}⟩/s_{k} = ⟨v, e_{k}⟩, so sum |⟨w, f_{k}⟩|^{2} / s_{k}^{2} = ‖v‖^{2}, which is < 1 exactly when v is in B.');
    });
    s.step('7.101 Because any ellipsoid E = S(B) for a positive scaling operator S, T(E) = (TS)(B) is again an ellipsoid when T is invertible.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'And Ex 7F.32 generalizes to non-invertible T ≠ 0: T maps B onto an ellipsoid in the subspace range T.');
    });
    s.step('7.102-7.107 Invertible T maps parallelepipeds u + P(v<sub>1</sub>, …, v<sub>n</sub>) to Tu + P(Tv<sub>1</sub>, …, Tv<sub>n</sub>); in general a box goes to a slanted parallelepiped.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Except boxes aligned with right singular vectors e_{1}, …, e_{n}, which map onto boxes aligned with f_{1}, …, f_{n}.');
    });
    s.step('7.108-7.111 Over F = R, vol(u + P(r<sub>1</sub> e<sub>1</sub>, …, r<sub>n</sub> e<sub>n</sub>)) = r<sub>1</sub> … r<sub>n</sub> gets multiplied by s<sub>1</sub> … s<sub>n</sub> under T.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Approximating Ω ⊆ V by disjoint e_{k}-boxes yields volume T(Ω) = (s_{1} … s_{n}) volume(Ω).');
    });
    s.step('Book p. 293 Capstone Table for normal T on complex V: inv ⇔ C ∖ {0}; sa ⇔ R; skew ⇔ iR; P<sub>U</sub> ⇔ {0, 1}; positive ⇔ [0, ∞).', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'unitary ⇔ |λ| = 1; and ‖T‖ < 1 ⇔ |λ| < 1 for all eigenvalues (since ‖T‖ = s_{1} = max |λ| for normal T).');
    });
    s.done();
  })();
})();
