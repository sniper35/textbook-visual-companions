/* Axler, Linear Algebra Done Right 4e, ch09a - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, matrix, fade, clamp, lerp, bow, slots } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/dim green, subspace purple,
  // eigenvalue pink, polynomial orange, functional/form maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, f: C.MAROON, fa: C.MAROON_A, bad: C.RED, hi: C.YELLOW };
  const R2 = Math.SQRT2;

  // Every scene animates one prop st = 0, 1, .., 4 (the step index). W(p, k) is 1 only at step k,
  // R(p, a, b) is 1 for steps a..b, G(p, k) switches on at step k and stays on.
  const W = (p, k) => clamp(1 - Math.abs(p.st - k));
  const R = (p, a, b) => clamp(Math.min(p.st - a + 1, b + 1 - p.st));
  const G = (p, k) => clamp(p.st - k + 1);

  const head = (ctx, str, x, y, color) => tx(ctx, str, x, y, { size: 15, font: 'sans', color: color || C.GREY_A, bold: true });
  const sans = (ctx, str, x, y, color, o = {}) => tx(ctx, str, x, y, Object.assign({ size: 14, font: 'sans', color: color || C.GREY_B }, o));
  const mt = (ctx, str, x, y, color, o = {}) => tx(ctx, str, x, y, Object.assign({ size: 15, color: color || C.GREY_A }, o));
  // Lines of text, one per row: [text, color, size, font].
  function rows(ctx, arr, x, y0, o = {}) {
    const lh = o.lh ?? 28;
    arr.forEach((r, i) => {
      if (!r) return;
      tx(ctx, r[0], x, y0 + i * lh, { size: r[2] || 15, color: r[1] || C.GREY_A, font: r[3] || 'math', align: o.align || 'center' });
    });
  }
  const LP = (ctx, color) => panel(ctx, 30, 52, 440, 420, { color: color || C.GREY_D });
  const RP = (ctx, color) => panel(ctx, 490, 52, 440, 420, { color: color || C.GREY_D });
  const lx = 250, rx = 710;

  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  function clipP(ctx, P, fn) { ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore(); }
  function fillPoly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.16; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    if (o.stroke !== false) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  }
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.2; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore();
    if (o.stroke) { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.5; ctx.setLineDash(o.dash || []); ctx.strokeRect(x, y, w, h); ctx.restore(); }
  }
  // ---- 2D helpers in a plane P (data coordinates)
  const pt = (P, a) => [P.X(a[0]), P.Y(a[1])];
  const arr = (ctx, P, a, b, color, o) => vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o);
  const sg = (ctx, P, a, b, color, o) => seg(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o);
  const lab = (ctx, P, a, str, color, dx = 0, dy = 0, o = {}) => tx(ctx, str, P.X(a[0]) + dx, P.Y(a[1]) + dy, Object.assign({ size: 14.5, color }, o));
  const add2 = (a, b, s = 1) => [a[0] + s * b[0], a[1] + s * b[1]];
  // The parallelogram 0, a, a + b, b (shifted to o.at).
  function para(ctx, P, a, b, color, o = {}) {
    const z = o.at || [0, 0];
    fillPoly(ctx, [z, add2(z, a), add2(add2(z, a), b), add2(z, b)].map(q => pt(P, q)), color, o);
  }
  // A circular arrow showing orientation: counterclockwise on screen when ccw is true.
  function turn(ctx, x, y, r, ccw, color) {
    const dir = ccw ? -1 : 1, a0 = ccw ? 0.5 : -0.5 + Math.PI, sweep = 4.6, n = 40;
    ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i <= n; i++) { const a = a0 + dir * sweep * i / n; const X = x + r * Math.cos(a), Y = y + r * Math.sin(a); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
    ctx.stroke();
    const a = a0 + dir * sweep, ex = x + r * Math.cos(a), ey = y + r * Math.sin(a), tdx = -Math.sin(a) * dir, tdy = Math.cos(a) * dir, ang = Math.atan2(tdy, tdx);
    ctx.beginPath(); ctx.moveTo(ex + 7 * Math.cos(ang), ey + 7 * Math.sin(ang));
    ctx.lineTo(ex + 7 * Math.cos(ang + 2.5), ey + 7 * Math.sin(ang + 2.5)); ctx.lineTo(ex + 7 * Math.cos(ang - 2.5), ey + 7 * Math.sin(ang - 2.5));
    ctx.closePath(); ctx.fill(); ctx.restore();
  }
  // The level curve {x : x^t A x = c} of a 2 x 2 matrix A, by polar sampling (ellipses and hyperbolas).
  function conic(ctx, P, A, c, color, o = {}) {
    clipP(ctx, P, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.8; ctx.setLineDash(o.dash || []);
      ctx.beginPath();
      let pen = false;
      const N = 1440, rmax = o.rmax ?? 30;
      for (let i = 0; i <= N; i++) {
        const th = 2 * Math.PI * i / N, cs = Math.cos(th), sn = Math.sin(th);
        const qv = A[0][0] * cs * cs + (A[0][1] + A[1][0]) * cs * sn + A[1][1] * sn * sn;
        const r2 = c / qv;
        if (!(qv * c > 0) || r2 > rmax * rmax) { pen = false; continue; }
        const r = Math.sqrt(r2), X = P.X(r * cs), Y = P.Y(r * sn);
        if (pen) ctx.lineTo(X, Y); else { ctx.moveTo(X, Y); pen = true; }
      }
      ctx.stroke(); ctx.restore();
    });
  }
  // A full line through data point q with direction d, clipped to the plane.
  function line(ctx, P, q, d, color, o = {}) {
    clipP(ctx, P, () => seg(ctx, P.X(q[0] - 60 * d[0]), P.Y(q[1] - 60 * d[1]), P.X(q[0] + 60 * d[0]), P.Y(q[1] + 60 * d[1]), color, o));
  }
  // Right-angle mark at stage point (x, y) between stage directions d1 and d2.
  function ra(ctx, x, y, d1, d2, r = 11, color = C.YELLOW_D) {
    const n1 = Math.hypot(d1[0], d1[1]) || 1, n2 = Math.hypot(d2[0], d2[1]) || 1;
    const a = [d1[0] / n1 * r, d1[1] / n1 * r], b = [d2[0] / n2 * r, d2[1] / n2 * r];
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.beginPath();
    ctx.moveTo(x + a[0], y + a[1]); ctx.lineTo(x + a[0] + b[0], y + a[1] + b[1]); ctx.lineTo(x + b[0], y + b[1]); ctx.stroke(); ctx.restore();
  }
  // A matrix with a label to its left; returns the right edge.
  function mat(ctx, label, x, y, cells, o = {}) {
    const m = matrix(ctx, x, y, cells, o);
    if (label) mt(ctx, label, x - 8, y + m.H / 2, o.lc || C.GREY_A, { align: 'right', size: o.ls || 15 });
    return x + m.W;
  }
  // ---- a linear picture of R^3: e_1 toward the viewer, e_2 right, e_3 up.
  const view3 = (ox, oy, k) => (x, y, z) => [ox + k * (-0.5 * x + y), oy + k * (0.36 * x - z)];
  const add = (a, b, s = 1) => a.map((c, i) => c + s * b[i]);
  const V3 = (ctx, Pj, a, b, color, o) => vec(ctx, ...Pj(...a), ...Pj(...b), color, o);
  const S3 = (ctx, Pj, a, b, color, o) => seg(ctx, ...Pj(...a), ...Pj(...b), color, o);
  const T3 = (ctx, Pj, at, str, color, dx = 0, dy = 0, o = {}) => { const [x, y] = Pj(...at); tx(ctx, str, x + dx, y + dy, Object.assign({ size: 14.5, color }, o)); };
  function axes3(ctx, Pj, r, o = {}) {
    const [x0, x1, y0, y1, z0, z1] = r;
    S3(ctx, Pj, [x0, 0, 0], [x1, 0, 0], C.GREY_D, { width: 1.3 });
    S3(ctx, Pj, [0, y0, 0], [0, y1, 0], C.GREY_D, { width: 1.3 });
    S3(ctx, Pj, [0, 0, z0], [0, 0, z1], C.GREY_D, { width: 1.3 });
    if (o.labels) {
      T3(ctx, Pj, [x1, 0, 0], 'x_{1}', C.GREY_C, -12, 6, { size: 14 });
      T3(ctx, Pj, [0, y1, 0], 'x_{2}', C.GREY_C, 6, -12, { size: 14 });
      T3(ctx, Pj, [0, 0, z1], 'x_{3}', C.GREY_C, 14, 6, { size: 14 });
    }
  }
  // The parallelepiped spanned by a, b, c (faces lightly filled).
  function pped(ctx, Pj, a, b, c, color, o = {}) {
    const O = [0, 0, 0], ab = add(a, b), ac = add(a, c), bc = add(b, c), abc = add(ab, c);
    const faces = [[O, a, ab, b], [c, ac, abc, bc], [O, a, ac, c], [b, ab, abc, bc], [O, b, bc, c], [a, ab, abc, ac]];
    for (const f of faces) fillPoly(ctx, f.map(q => Pj(...q)), color, { fa: o.fa ?? 0.07, width: o.width ?? 1, dash: o.dash });
  }
  // ---------------------------------------------------------------- Scene 1: 9.1-9.8
  (function () {
    if (!document.getElementById('s-bilinear-matrix-and-congruence-901-908')) return;
    const s = new Scene('#s-bilinear-matrix-and-congruence-901-908');
    F.title(s, 'Sections 9.1-9.8: a bilinear form is a square matrix, and a change of basis acts on it by A = C^{t}BC');
    // B = M(beta) = [[1, 2], [-1, 3]] on R^2; u = (2, 1), v = (1, 2): beta(u, v) = 2 + 8 - 1 + 6 = 15.
    const Bm = [[1, 2], [-1, 3]], av = [2, 1], bv = [1, 2];
    // M(T) = [[1, 1], [-1, 2]]: Te_1 = (1, -1), Te_2 = (1, 2); M(beta)M(T) = [[-1, 5], [-4, 5]], M(T)^t M(beta) = [[2, -1], [-1, 8]].
    const PT = plane({ x: 60, y: 96, w: 380, h: 250, xr: [-0.7, 2.6], yr: [-1.4, 2.4], ticks: { x: [1, 2], y: [-1, 1, 2] } });
    const P7 = plane({ x: 60, y: 100, w: 380, h: 250, xr: [-0.7, 2.6], yr: [-0.6, 1.9], ticks: { x: [1, 2], y: [1] } });
    const PP = plane({ x: 64, y: 94, w: 384, h: 300, xr: [-0.3, 5.3], yr: [-2.3, 4.6], equal: false, ticks: { x: [1, 2, 3, 4, 5], y: [-2, 2, 4] } });
    const PC = plane({ x: 80, y: 120, w: 340, h: 260, xr: [-1.9, 1.9], yr: [-1.45, 1.45], ticks: { x: [-1, 1], y: [] } });
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0: the expansion grid and the matrix
      fade(ctx, W(p, 0), () => {
        head(ctx, 'u = 2e_{1} + e_{2},  v = e_{1} + 2e_{2}', lx, 76, K.v);
        sans(ctx, 'cell (j, k) holds a_{j}b_{k}β(e_{j}, e_{k}): widths b_{k}, heights a_{j}', lx, 100, C.GREY_B, { size: 13.5 });
        const u = 76, x0 = 136, y0 = 140, cws = [u * bv[0], u * bv[1]], chs = [u * av[0], u * av[1]];
        for (let j = 0; j < 2; j++) for (let k = 0; k < 2; k++) {
          const x = x0 + (k ? cws[0] : 0), y = y0 + (j ? chs[0] : 0), val = av[j] * bv[k] * Bm[j][k];
          const col = val > 0 ? K.s : K.bad;
          box(ctx, x, y, cws[k], chs[j], col, { fa: 0.08 + 0.05 * Math.abs(val), stroke: true, width: 1.4 });
          mt(ctx, av[j] + '·' + bv[k] + '·(' + Bm[j][k] + ')', x + cws[k] / 2, y + chs[j] / 2 - 11, C.GREY_A, { size: 14.5 });
          mt(ctx, '= ' + val, x + cws[k] / 2, y + chs[j] / 2 + 12, col, { size: 16 });
        }
        mt(ctx, 'b_{1} = 1', x0 + cws[0] / 2, y0 - 14, K.v, { size: 14 });
        mt(ctx, 'b_{2} = 2', x0 + cws[0] + cws[1] / 2, y0 - 14, K.v, { size: 14 });
        mt(ctx, 'a_{1} = 2', x0 - 8, y0 + chs[0] / 2, K.v, { size: 14, align: 'right' });
        mt(ctx, 'a_{2} = 1', x0 - 8, y0 + chs[0] + chs[1] / 2, K.v, { size: 14, align: 'right' });
        mt(ctx, 'β(u, v) = 2 + 8 - 1 + 6 = 15', lx, 400, K.s, { size: 16 });
        sans(ctx, 'doubling a_{1} doubles the top row: linear in slot 1', lx, 430, C.GREY_B, { size: 13.5 });
        sans(ctx, 'doubling b_{2} doubles the right column: linear in slot 2', lx, 452, C.GREY_B, { size: 13.5 });
        head(ctx, 'M(β)_{j,k} = β(e_{j}, e_{k})', rx, 76, K.f);
        sans(ctx, 'slot 2', rx + 28, 102, C.GREY_C, { size: 13 });
        mt(ctx, 'e_{1}', rx, 120, C.GREY_B, { size: 14 }); mt(ctx, 'e_{2}', rx + 56, 120, C.GREY_B, { size: 14 });
        sans(ctx, 'slot 1', 600, 160, C.GREY_C, { size: 13, align: 'right' });
        mt(ctx, 'e_{1}', 640, 147, C.GREY_B, { size: 14 }); mt(ctx, 'e_{2}', 640, 187, C.GREY_B, { size: 14 });
        matrix(ctx, rx - 28, 128, [['1', '2'], ['-1', '3']], { cw: 56, ch: 40, size: 17, color: () => K.f });
        mt(ctx, 'B =', rx - 40, 168, K.f, { align: 'right', size: 16 });
        sans(ctx, 'β ↦ M(β) is linear and invertible: V^{(2)} ≅ F^{2,2}', rx, 232, C.GREY_A, { size: 13.5 });
        ['1,1', '1,2', '2,1', '2,2'].forEach((ij, i) => {
          const x = 532 + i * 100, r = +ij[0] - 1, c = +ij[2] - 1;
          matrix(ctx, x, 256, [['0', '0'], ['0', '0']].map((row, a) => row.map((z, b) => (a === r && b === c ? '1' : '0'))), { cw: 26, ch: 22, size: 14, color: (a, b) => (a === r && b === c ? K.hi : C.GREY_C) });
          mt(ctx, 'E_{' + ij + '}', x + 26, 318, C.GREY_B, { size: 14 });
        });
        mt(ctx, 'B = E_{1,1} + 2E_{1,2} - E_{2,1} + 3E_{2,2}', rx, 356, K.f);
        mt(ctx, 'dim V^{(2)} = n^{2} = (dim V)^{2} = 4', rx, 398, K.s, { size: 16 });
        sans(ctx, 'n = 2, and four numbers β(e_{j}, e_{k}) fix β', rx, 430, C.GREY_B, { size: 13.5 });
      });
      // ---- step 1: complex inner products are not bilinear
      fade(ctx, W(p, 1), () => {
        head(ctx, 'over C: ⟨u, λv⟩ = conj(λ)⟨u, v⟩', lx, 76, K.bad);
        sans(ctx, 'u = v = 1 in C with ⟨z, w⟩ = z·conj(w), and λ = i', lx, 100, C.GREY_B, { size: 13.5 });
        PC.draw(ctx);
        lab(ctx, PC, [1.9, 0], 'Re', C.GREY_C, -6, -12, { size: 13, align: 'right' });
        lab(ctx, PC, [0, 1.45], 'Im', C.GREY_C, 10, 4, { size: 13, align: 'left' });
        dot(ctx, ...pt(PC, [1, 0]), C.GREY_A, 5);
        lab(ctx, PC, [1, 0], '⟨1, 1⟩ = 1', C.GREY_A, 8, 16, { align: 'left', size: 14 });
        bow(ctx, ...pt(PC, [1, 0]), ...pt(PC, [0, 1]), K.bad, { bend: -24, dash: [5, 4] });
        dot(ctx, ...pt(PC, [0, 1]), K.bad, 6, { hollow: true });
        lab(ctx, PC, [0, 1], 'bilinear would need λ⟨1, 1⟩ = i', K.bad, 12, -2, { align: 'left', size: 14 });
        bow(ctx, ...pt(PC, [1, 0]), ...pt(PC, [0, -1]), K.f, { bend: 24 });
        dot(ctx, ...pt(PC, [0, -1]), K.f, 6);
        lab(ctx, PC, [0, -1], '⟨1, i·1⟩ = conj(i) = -i', K.f, 12, 2, { align: 'left', size: 14 });
        sans(ctx, 'the scalar leaves slot 2 conjugated, so ⟨·,·⟩ ∉ V^{(2)}', lx, 420, K.bad, { size: 13.5 });
        head(ctx, 'over R: the inner product is bilinear', rx, 76, K.s);
        rows(ctx, [
          ['⟨u, λv⟩ = λ⟨u, v⟩ for real λ', K.s],
          ['⟨u, v⟩ = u_{1}v_{1} + u_{2}v_{2} on R^{2}', C.GREY_A]], rx, 116, { lh: 32 });
        mat(ctx, 'M(⟨·,·⟩) in an ONB =', 800, 174, [['1', '0'], ['0', '1']], { cw: 40, ch: 32, color: () => K.s });
        rows(ctx, [
          ['on C, slot 1 is linear but slot 2 is not:', C.GREY_B, 14, 'sans'],
          ['⟨u, iv⟩ = -i⟨u, v⟩ ≠ i⟨u, v⟩', K.bad],
          ['a complex inner product is not a bilinear form', C.GREY_B, 14, 'sans'],
          ['(9.1 asks for linearity in both slots)', C.GREY_C, 13.5, 'sans']], rx, 290, { lh: 34 });
      });
      // ---- step 2: composing with T (9.6)
      fade(ctx, W(p, 2), () => {
        head(ctx, 'Te_{1} = e_{1} - e_{2},  Te_{2} = e_{1} + 2e_{2}', lx, 76, K.T);
        PT.draw(ctx);
        sg(ctx, PT, [1, 0], [1, 2], K.T, { dash: [5, 4], width: 1.4 });
        arr(ctx, PT, [0, 0], [1, -1], K.T, { width: 2 });
        lab(ctx, PT, [1, -1], 'Te_{1}', K.T, 10, 10, { align: 'left', size: 14 });
        arr(ctx, PT, [0, 0], [1, 0], K.v, { width: 3.2 });
        arr(ctx, PT, [0, 0], [0, 1], K.v, { width: 3.2 });
        lab(ctx, PT, [1, 0], 'e_{1}', K.v, 4, 16, { size: 15 });
        lab(ctx, PT, [0, 1], 'e_{2}', K.v, -16, -4, { size: 15 });
        arr(ctx, PT, [0, 0], [1, 2], K.T, { width: 3.2 });
        lab(ctx, PT, [1, 2], 'Te_{2} = e_{1} + 2e_{2}', K.T, 10, 4, { align: 'left', size: 14.5 });
        rows(ctx, [
          ['β(e_{1}, Te_{2}) = β(e_{1}, e_{1}) + 2β(e_{1}, e_{2}) = 1 + 4 = 5', K.hi, 14.5],
          ['β(Te_{2}, e_{2}) = β(e_{1}, e_{2}) + 2β(e_{2}, e_{2}) = 2 + 6 = 8', K.w, 14.5],
          ['with M(β) = [[1, 2], [-1, 3]]', C.GREY_B, 13.5, 'sans']], lx, 382, { lh: 30 });
        head(ctx, '9.6: composing with T multiplies matrices', rx, 76, K.T);
        const hiR = (r0) => (r, c) => (r === r0 ? K.hi : null), hiC = (c0) => (r, c) => (c === c0 ? K.hi : null);
        let x = mat(ctx, '', 532, 104, [['1', '2'], ['-1', '3']], { cw: 36, ch: 28, bg: hiR(0), color: () => K.f });
        x = mat(ctx, '', x + 14, 104, [['1', '1'], ['-1', '2']], { cw: 36, ch: 28, bg: hiC(1), color: () => K.T });
        mt(ctx, '=', x + 18, 132, C.GREY_A);
        mat(ctx, '', x + 36, 104, [['-1', '5'], ['-4', '5']], { cw: 36, ch: 28, bg: (r, c) => (r === 0 && c === 1 ? K.hi : null), color: (r, c) => (r === 0 && c === 1 ? K.hi : C.GREY_A) });
        sans(ctx, 'M(β)                 M(T)                 M(β)M(T)', 676, 180, C.GREY_C, { size: 13 });
        sans(ctx, 'β(u, Tv) has matrix M(β)M(T): entry (1, 2) is 5', rx, 206, K.hi, { size: 13.5 });
        x = mat(ctx, '', 532, 246, [['1', '-1'], ['1', '2']], { cw: 36, ch: 28, bg: hiR(1), color: () => K.T });
        x = mat(ctx, '', x + 14, 246, [['1', '2'], ['-1', '3']], { cw: 36, ch: 28, bg: hiC(1), color: () => K.f });
        mt(ctx, '=', x + 18, 274, C.GREY_A);
        mat(ctx, '', x + 36, 246, [['2', '-1'], ['-1', '8']], { cw: 36, ch: 28, bg: (r, c) => (r === 1 && c === 1 ? K.w : null), color: (r, c) => (r === 1 && c === 1 ? K.w : C.GREY_A) });
        sans(ctx, 'M(T)^{t}               M(β)               M(T)^{t}M(β)', 676, 322, C.GREY_C, { size: 13 });
        sans(ctx, 'β(Tu, v) has matrix M(T)^{t}M(β): entry (2, 2) is 8', rx, 348, K.w, { size: 13.5 });
        sans(ctx, 'the left slot needs the transpose: row j of M(T)^{t}', rx, 392, C.GREY_B, { size: 13.5 });
        sans(ctx, 'is column j of M(T), the coordinates of Te_{j}', rx, 414, C.GREY_B, { size: 13.5 });
      });
      // ---- step 3: change of basis (9.7)
      fade(ctx, W(p, 3), () => {
        head(ctx, 'two bases: f_{1}, f_{2} and e_{1} = f_{1}, e_{2} = f_{1} + f_{2}', lx, 76, K.v);
        P7.draw(ctx);
        clipP(ctx, P7, () => {
          for (let t = -3; t <= 3; t++) {
            line(ctx, P7, [t, 0], [1, 1], C.BLUE_E, { width: 1 });
            line(ctx, P7, [0, t], [1, 0], C.BLUE_E, { width: 1, dash: [3, 4] });
          }
        });
        arr(ctx, P7, [0, 0], [0, 1], C.GREY_A, { width: 2.6 });
        lab(ctx, P7, [0, 1], 'f_{2}', C.GREY_A, -16, -2);
        arr(ctx, P7, [0, 0], [1, 0], K.v, { width: 3.4 });
        lab(ctx, P7, [1, 0], 'e_{1} = f_{1}', K.v, 0, 18);
        arr(ctx, P7, [0, 0], [1, 1], K.v, { width: 3.4 });
        lab(ctx, P7, [1, 1], 'e_{2} = Tf_{2}', K.v, 10, -6, { align: 'left' });
        bow(ctx, ...pt(P7, [0.05, 1]), ...pt(P7, [0.93, 1.03]), K.T, { bend: -26 });
        lab(ctx, P7, [0.5, 1.25], 'T', K.T, 0, -10, { size: 16 });
        rows(ctx, [
          ['C = M(I, (e_{k}), (f_{k})): column k is e_{k} in f-coordinates', C.GREY_B, 13.5, 'sans'],
          ['Tf_{k} = e_{k} gives M(T, (f_{k})) = C', K.T, 15],
          ['blue grid: lines of constant e-coordinates', C.GREY_C, 13, 'sans']], lx, 384, { lh: 28 });
        head(ctx, '9.7: forms change by A = C^{t}BC', rx, 76, K.s);
        let x = mat(ctx, 'C =', 560, 100, [['1', '1'], ['0', '1']], { cw: 36, ch: 28, color: () => K.v });
        mat(ctx, 'B = M(β, (f_{k})) =', x + 190, 100, [['1', '2'], ['-1', '3']], { cw: 36, ch: 28, color: () => K.f });
        x = mat(ctx, 'A =', 560, 186, [['1', '0'], ['1', '1']], { cw: 36, ch: 28, color: () => K.v });
        x = mat(ctx, '', x + 12, 186, [['1', '2'], ['-1', '3']], { cw: 36, ch: 28, color: () => K.f });
        x = mat(ctx, '', x + 12, 186, [['1', '1'], ['0', '1']], { cw: 36, ch: 28, color: () => K.v });
        mt(ctx, '=', x + 16, 214, C.GREY_A);
        mat(ctx, '', x + 34, 186, [['1', '3'], ['0', '5']], { cw: 36, ch: 28, color: () => K.s, bg: (r, c) => (r === 1 && c === 1 ? K.s : null) });
        sans(ctx, 'C^{t}              B               C', 668, 254, C.GREY_C, { size: 13 });
        mt(ctx, 'A_{2,2} = β(f_{1} + f_{2}, f_{1} + f_{2}) = 1 + 2 - 1 + 3 = 5', rx, 290, K.s, { size: 14.5 });
        mat(ctx, 'similarity C^{-1}BC =', 760, 326, [['2', '1'], ['-1', '2']], { cw: 36, ch: 28, color: () => K.bad });
        mt(ctx, '≠ A', 852, 354, K.bad);
        sans(ctx, 'two inputs from V: both slots are converted,', rx, 414, C.GREY_B, { size: 13.5 });
        sans(ctx, 'so the transpose C^{t} replaces the inverse C^{-1}', rx, 436, C.GREY_B, { size: 13.5 });
      });
      // ---- step 4: Example 9.8 on P_2(R)
      fade(ctx, W(p, 4), () => {
        head(ctx, 'e = (1, x - 2, (x - 3)^{2}): read p(2) and q′(3)', lx, 76, K.v);
        PP.draw(ctx);
        sg(ctx, PP, [2, -2.3], [2, 4.6], K.f, { dash: [5, 4], width: 1.4 });
        sg(ctx, PP, [3, -2.3], [3, 4.6], K.f, { dash: [5, 4], width: 1.4 });
        lab(ctx, PP, [2, -2.05], 'p(2)', K.f, -6, 0, { size: 14, align: 'right' });
        lab(ctx, PP, [3, -2.05], 'q′(3)', K.f, 6, 0, { size: 14, align: 'left' });
        clipP(ctx, PP, () => {
          const curve = (f, color, dash) => {
            ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2.6; ctx.setLineDash(dash); ctx.beginPath();
            for (let i = 0; i <= 200; i++) { const xx = -0.3 + 5.6 * i / 200, X = PP.X(xx), Y = PP.Y(f(xx)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
            ctx.stroke(); ctx.restore();
          };
          curve(() => 1, K.v, []);
          curve(xx => xx - 2, C.BLUE_D, [9, 5]);
          curve(xx => (xx - 3) * (xx - 3), K.p, []);
        });
        lab(ctx, PP, [4.6, 1], 'e_{1} = 1', K.v, 0, -12, { size: 14 });
        lab(ctx, PP, [0.55, -1.45], 'e_{2} = x - 2', C.BLUE_D, 14, 6, { size: 14, align: 'left' });
        lab(ctx, PP, [3.95, 3.0], 'e_{3} = (x - 3)^{2}', K.p, 0, 0, { size: 14 });
        dot(ctx, ...pt(PP, [2, 1]), K.hi, 5); dot(ctx, ...pt(PP, [2, 0]), K.hi, 5);
        dot(ctx, ...pt(PP, [3, 1]), K.w, 5); dot(ctx, ...pt(PP, [3, 0]), K.w, 5);
        sg(ctx, PP, [2.6, -0.4], [3.4, 0.4], K.w, { width: 1.2 });
        lab(ctx, PP, [4.15, -0.85], 'values at 2: 1, 0, 1', K.hi, 0, 0, { size: 14 });
        lab(ctx, PP, [4.15, -1.45], 'slopes at 3: 0, 1, 0', K.w, 0, 0, { size: 14 });
        sans(ctx, 'β(p, q) = p(2)q′(3) on P_{2}(R)', lx, 446, K.f, { size: 14 });
        head(ctx, 'Example 9.8: A = C^{t}BC', rx, 76, K.s);
        const c3 = { cw: 34, ch: 24, size: 14 };
        mat(ctx, 'B =', 556, 96, [['0', '1', '6'], ['0', '2', '12'], ['0', '4', '24']], Object.assign({ color: () => K.f }, c3));
        mt(ctx, 'B_{j,k} = f_{j}(2)f_{k}′(3)', 680, 116, K.f, { size: 14, align: 'left' });
        mt(ctx, '(1, 2, 4)^{t}(0, 1, 6)', 680, 144, C.GREY_B, { size: 14, align: 'left' });
        mat(ctx, 'C =', 556, 186, [['1', '-2', '9'], ['0', '1', '-6'], ['0', '0', '1']], Object.assign({ color: () => K.v }, c3));
        mt(ctx, 'column k: e_{k} in f = (1, x, x^{2})', 680, 206, K.v, { size: 14, align: 'left' });
        mt(ctx, '(x - 3)^{2} = 9 - 6x + x^{2}', 680, 234, C.GREY_B, { size: 14, align: 'left' });
        mat(ctx, 'A = C^{t}BC =', 640, 278, [['0', '1', '0'], ['0', '0', '0'], ['0', '1', '0']], Object.assign({ color: () => K.s, bg: (r, c) => (c === 1 && r !== 1 ? K.s : null) }, c3));
        mt(ctx, 'A_{j,k} = e_{j}(2)e_{k}′(3)', 766, 298, K.s, { size: 14, align: 'left' });
        mt(ctx, '(1, 0, 1)^{t}(0, 1, 0)', 766, 326, C.GREY_B, { size: 14, align: 'left' });
        sans(ctx, 'values at 2: (1, 0, 1); slopes at 3: (0, 1, 0)', rx, 390, K.hi, { size: 13.5 });
        sans(ctx, 'both are read straight off the graphs on the left', rx, 414, C.GREY_B, { size: 13.5 });
      });
    }, { st: 0 });
    const n = F.note(s, "Thus β ↦ M(β) is an isomorphism V^{(2)} → F^{n,n} and dim V^{(2)} = n^{2} = (dim V)^{2}.");
    s.step("9.1-9.5 β : V × V → F is linear in each slot separately; in basis e<sub>1</sub>, …, e<sub>n</sub>, β(Σ<sub>j</sub> a<sub>j</sub> e<sub>j</sub>, Σ<sub>k</sub> b<sub>k</sub> e<sub>k</sub>) = Σ<sub>j,k</sub> a<sub>j</sub> b<sub>k</sub> β(e<sub>j</sub>, e<sub>k</sub>).", t => {
      F.say(t, n, "Thus β ↦ M(β) is an isomorphism V^{(2)} → F^{n,n} and dim V^{(2)} = n^{2} = (dim V)^{2}.");
    });
    s.step("9.1 Warning on Complex Inner Products: ⟨u, v⟩ is a bilinear form on real IPS V, whereas on a nonzero complex IPS it is not bilinear.", t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, "Conjugate-linearity in slot 2 means complex inner products are not bilinear forms: ⟨u, λ v⟩ = conj(λ) ⟨u, v⟩.");
    });
    s.step("9.6 Composing β with T ∈ L(V): β(e<sub>j</sub>, Te<sub>k</sub>) = Σ<sub>m</sub> β(e<sub>j</sub>, e<sub>m</sub>) M(T)<sub>m,k</sub> = (M(β) M(T))<sub>j,k</sub>.", t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, "And on the left slot, β(Te_{j}, e_{k}) = Σ_{m} M(T)_{m,j} β(e_{m}, e_{k}) = (M(T)^{t} M(β))_{j,k}.");
    });
    s.step("9.7 Change of basis between e<sub>1</sub>, …, e<sub>n</sub> and f<sub>1</sub>, …, f<sub>n</sub> with C = M(I, (e<sub>k</sub>), (f<sub>k</sub>)) (define Tf<sub>k</sub> = e<sub>k</sub>, so M(T, (f<sub>k</sub>)) = C).", t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, "A_{j,k} = β(e_{j}, e_{k}) = β(Tf_{j}, Tf_{k}) ⇒ A = C^{t} B C (the transpose C^{t}, where operators use C^{−1}).");
    });
    s.step("9.8 Worked check on P<sub>2</sub>(R) for β(p, q) = p(2) q′(3) between (1, x − 2, (x − 3)<sup>2</sup>) and (1, x, x<sup>2</sup>).", t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, "C = [[1,−2,9],[0,1,−6],[0,0,1]] and B = [[0,1,6],[0,2,12],[0,4,24]] give A = C^{t} B C = [[0,1,0],[0,0,0],[0,1,0]].");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 9.9-9.17
  (function () {
    if (!document.getElementById('s-symmetric-diag-and-sym-alt-split-909-917')) return;
    const s = new Scene('#s-symmetric-diag-and-sym-alt-split-909-917');
    F.title(s, 'Sections 9.9-9.17: symmetric forms diagonalize, and every form is symmetric plus alternating');
    // rho with M(rho, f) = [[2, 1], [1, 2]]; e_1 = f_1, e_2 = f_1 + f_2: C^t B C = [[2, 3], [3, 6]], C^{-1} B C = [[1, 0], [1, 3]].
    const S0 = [[2, 1], [1, 2]];
    const P0 = plane({ x: 520, y: 92, w: 380, h: 200, xr: [-1.7, 2.1], yr: [-1.35, 1.45], ticks: { x: [1], y: [1] } });
    const PH = plane({ x: 50, y: 96, w: 400, h: 360, xr: [-2.6, 2.6], yr: [-2.45, 2.45], ticks: { x: [-2, 2], y: [-2, 2] } });
    const PE = plane({ x: 50, y: 96, w: 400, h: 330, xr: [-2.3, 2.3], yr: [-2.0, 2.0], ticks: { x: [-2, 2], y: [-1, 1] } });
    const PA = plane({ x: 50, y: 100, w: 400, h: 300, xr: [-0.7, 3.5], yr: [-0.6, 3.1], ticks: { x: [1, 2, 3], y: [1, 2, 3] } });
    const PA2 = plane({ x: 520, y: 96, w: 380, h: 156, xr: [-0.5, 3.4], yr: [-0.4, 3.2], ticks: { x: [], y: [] } });
    const PS = plane({ x: 50, y: 100, w: 400, h: 300, xr: [-1.2, 4.2], yr: [-1.0, 3.2], grid: false });
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0: congruence keeps symmetry
      fade(ctx, W(p, 0), () => {
        head(ctx, 'congruence keeps a symmetric matrix symmetric', lx, 76, K.U);
        const mir = (x, y, w, h) => seg(ctx, x + 4, y + 4, x + w - 4, y + h - 4, K.hi, { dash: [3, 4], width: 1.2 });
        mat(ctx, 'B =', 126, 104, [['2', '1'], ['1', '2']], { cw: 40, ch: 32, bg: (r, c) => (r !== c ? K.s : null), color: () => K.f });
        mir(126, 104, 80, 64);
        mat(ctx, 'C =', 310, 104, [['1', '1'], ['0', '1']], { cw: 40, ch: 32, color: () => K.v });
        mat(ctx, 'C^{t}BC =', 220, 210, [['2', '3'], ['3', '6']], { cw: 44, ch: 34, bg: (r, c) => (r !== c ? K.s : null), color: () => K.s });
        mir(220, 210, 88, 68);
        rows(ctx, [
          ['(C^{t}BC)^{t} = C^{t}B^{t}(C^{t})^{t} = C^{t}BC', K.s],
          ['mirror pairs stay equal in every basis', C.GREY_B, 14, 'sans'],
          ['9.12: symmetric in one basis ⇔ in all bases', K.hi, 14.5]], lx, 330, { lh: 34 });
        head(ctx, 'ρ(e_{j}, e_{k}) read from the ellipse ρ(v, v) = 2', rx, 76, K.f);
        P0.draw(ctx);
        conic(ctx, P0, S0, 2, K.f, { width: 2 });
        arr(ctx, P0, [0, 0], [1, 0], K.v, { width: 3 });
        arr(ctx, P0, [0, 0], [1, 1], K.v, { width: 3 });
        lab(ctx, P0, [1, 0], 'e_{1}', K.v, 16, -10);
        lab(ctx, P0, [1, 1], 'e_{2}', K.v, 12, -6);
        lab(ctx, P0, [-1.15, -1.1], 'ρ(v, v) = 2', K.f, 0, 0, { size: 14 });
        rows(ctx, [
          ['ρ(e_{1}, e_{1}) = 2: e_{1} lies on the ellipse', K.f, 14],
          ['ρ(e_{2}, e_{2}) = 6,  ρ(e_{1}, e_{2}) = ρ(e_{2}, e_{1}) = 3', K.f, 14]], rx, 316, { lh: 26 });
        mat(ctx, 'operator: C^{-1}BC =', 700, 372, [['1', '0'], ['1', '3']], { cw: 36, ch: 28, bg: (r, c) => (r !== c ? K.bad : null), color: () => K.bad });
        sans(ctx, 'entries 0 ≠ 1: not symmetric', rx, 450, K.bad, { size: 13.5 });
      });
      // ---- step 1: polarization finds v, then V = U (+) span(v)
      fade(ctx, W(p, 1), () => {
        head(ctx, 'ρ(x, y) = x_{1}y_{2} + x_{2}y_{1}: level curves ρ(v, v) = ±2', lx, 76, K.f);
        PH.draw(ctx);
        const H = [[0, 1], [1, 0]];
        conic(ctx, PH, H, 2, K.f, { width: 2 });
        conic(ctx, PH, H, -2, K.f, { width: 2, dash: [6, 4] });
        arr(ctx, PH, [0, 0], [1, 0], K.bad, { width: 3 });
        arr(ctx, PH, [0, 0], [0, 1], K.bad, { width: 3 });
        lab(ctx, PH, [1, 0], 'e_{1}', K.bad, 4, 16);
        lab(ctx, PH, [0, 1], 'e_{2}', K.bad, -16, -4);
        line(ctx, PH, [0, 0], [1, -1], K.U, { width: 2.4 });
        lab(ctx, PH, [-2.1, 2.1], 'U = {u_{1} + u_{2} = 0}', K.U, 14, 4, { align: 'left', size: 14 });
        arr(ctx, PH, [0, 0], [1, 1], K.v, { width: 3.4 });
        lab(ctx, PH, [1, 1], 'v = e_{1} + e_{2}', K.v, 8, -12, { align: 'left' });
        arr(ctx, PH, [0, 0], [1, -1], K.U, { width: 3.4 });
        lab(ctx, PH, [1, -1], 'w = e_{1} - e_{2}', K.U, 12, 22, { align: 'left' });
        lab(ctx, PH, [1.6, 2.2], 'ρ(v, v) = 2', K.f, 0, 0, { align: 'left', size: 14 });
        lab(ctx, PH, [-2.45, 1.15], 'ρ(v, v) = -2', K.f, 0, 0, { align: 'left', size: 14 });
        head(ctx, 'find ρ(v, v) ≠ 0, then split off span(v)', rx, 76, K.v);
        rows(ctx, [
          ['ρ(e_{1}, e_{1}) = ρ(e_{2}, e_{2}) = 0: the axes', K.bad],
          ['2ρ(e_{1}, e_{2}) = ρ(v, v) - ρ(e_{1}, e_{1}) - ρ(e_{2}, e_{2})', C.GREY_A],
          ['= 2 - 0 - 0,  so ρ(v, v) = 2 ≠ 0', K.v],
          ['U = {u : ρ(u, v) = 0} = span(w), dim n - 1', K.U],
          ['v ∉ U, so V = U ⊕ span(v)', K.hi],
          ['ρ(w, w) = -2 and ρ(v, w) = 0', K.U],
          ['in the basis v, w:  M(ρ) = diag(2, -2)', K.s, 16]], rx, 118, { lh: 46 });
      });
      // ---- step 2: real ONB (9.13)
      fade(ctx, W(p, 2), () => {
        head(ctx, 'F = R: an orthonormal basis along the axes of ρ(v, v) = 3', lx, 76, K.f);
        PE.draw(ctx);
        conic(ctx, PE, S0, 3, K.f, { width: 2.2 });
        conic(ctx, PE, S0, 0.75, K.f, { width: 1.4, dash: [4, 4] });
        line(ctx, PE, [0, 0], [1, 1], C.GREY_C, { dash: [6, 5], width: 1 });
        line(ctx, PE, [0, 0], [1, -1], C.GREY_C, { dash: [6, 5], width: 1 });
        arr(ctx, PE, [0, 0], [1, 0], C.GREY_A, { width: 2.2 });
        arr(ctx, PE, [0, 0], [0, 1], C.GREY_A, { width: 2.2 });
        lab(ctx, PE, [1, 0], 'f_{1}', C.GREY_A, 6, 14);
        lab(ctx, PE, [0, 1], 'f_{2}', C.GREY_A, -16, -4);
        arr(ctx, PE, [0, 0], [1 / R2, 1 / R2], K.v, { width: 3.4 });
        arr(ctx, PE, [0, 0], [1 / R2, -1 / R2], K.v, { width: 3.4 });
        lab(ctx, PE, [1 / R2, 1 / R2], 'e_{1}', K.v, -12, -10, { align: 'right' });
        lab(ctx, PE, [1 / R2, -1 / R2], 'e_{2}', K.v, 6, 14);
        ra(ctx, PE.X(0), PE.Y(0), [1, -1], [1, 1], 12);
        dot(ctx, ...pt(PE, [1 / R2, 1 / R2]), K.hi, 4);
        dot(ctx, ...pt(PE, [Math.sqrt(1.5), -Math.sqrt(1.5)]), K.hi, 4);
        lab(ctx, PE, [Math.sqrt(1.5), -Math.sqrt(1.5)], 'ρ = 3 at √3 e_{2}', K.hi, 10, 22, { align: 'left', size: 14 });
        lab(ctx, PE, [-1.3, 1.65], 'ρ(v, v) = 3', K.f, 0, 0, { size: 14 });
        sans(ctx, 'dashed: ρ(v, v) = 3/4', lx, 452, C.GREY_C, { size: 13 });
        head(ctx, '9.13: real symmetric B, orthogonal C', rx, 76, K.s);
        mat(ctx, 'B = M(ρ, (f_{k})) =', 790, 98, [['2', '1'], ['1', '2']], { cw: 36, ch: 28, color: () => K.f });
        rows(ctx, [
          ['B is real symmetric, so B^{*} = B (self-adjoint)', C.GREY_B, 14, 'sans'],
          ['Real Spectral Theorem: Be_{1} = 3e_{1},  Be_{2} = e_{2}', K.e, 14.5]], rx, 184, { lh: 30 });
        mat(ctx, 'C = (1/√2)', 640, 236, [['1', '1'], ['1', '-1']], { cw: 36, ch: 28, color: () => K.v });
        mt(ctx, 'C^{t} = C^{-1}', 800, 264, K.v);
        rows(ctx, [
          ['M(ρ, (e_{k})) = C^{t}BC = C^{-1}BC = diag(3, 1)', K.hi, 15],
          ['q(x_{1}e_{1} + x_{2}e_{2}) = 3x_{1}^{2} + x_{2}^{2}', K.s, 16],
          ['the ellipse axes are the eigenvectors', C.GREY_B, 14, 'sans']], rx, 330, { lh: 40 });
      });
      // ---- step 3: alternating forms
      fade(ctx, W(p, 3), () => {
        head(ctx, 'α(x, y) = x_{1}y_{2} - x_{2}y_{1}: signed area', lx, 76, K.f);
        PA.draw(ctx);
        const u = [2, 1], w = [1, 2];
        para(ctx, PA, u, w, K.s, { fa: 0.2 });
        turn(ctx, ...pt(PA, [1.5, 1.5]), 20, true, K.s);
        arr(ctx, PA, [0, 0], u, K.v, { width: 3.2 });
        arr(ctx, PA, [0, 0], w, K.v, { width: 3.2 });
        lab(ctx, PA, u, 'u = (2, 1)', K.v, 10, 6, { align: 'left' });
        lab(ctx, PA, w, 'w = (1, 2)', K.v, -10, -8, { align: 'right' });
        lab(ctx, PA, [1.5, 1.5], 'α(u, w) = 3', K.s, 0, 36, { size: 15 });
        arr(ctx, PA, [0, 0], [-0.4, 1.4], K.bad, { width: 2.6 });
        lab(ctx, PA, [-0.4, 1.4], 'α(v, v) = 0', K.bad, 0, -14, { size: 14 });
        sans(ctx, 'u then w turns counterclockwise: area +3', lx, 430, K.s, { size: 13.5 });
        head(ctx, 'swapping the slots reverses the turn', rx, 76, K.bad);
        PA2.draw(ctx);
        para(ctx, PA2, w, u, K.bad, { fa: 0.2 });
        turn(ctx, ...pt(PA2, [1.5, 1.5]), 14, false, K.bad);
        arr(ctx, PA2, [0, 0], w, K.v, { width: 2.6 });
        arr(ctx, PA2, [0, 0], u, K.v, { width: 2.6 });
        lab(ctx, PA2, w, 'first w', K.v, -8, -6, { align: 'right', size: 14 });
        lab(ctx, PA2, u, 'then u', K.v, 8, 6, { align: 'left', size: 14 });
        lab(ctx, PA2, [3.2, 0.4], 'α(w, u) = -3', K.bad, 0, 0, { align: 'right', size: 15 });
        rows(ctx, [
          ['0 = α(u + w, u + w)', C.GREY_A],
          ['= α(u, u) + α(u, w) + α(w, u) + α(w, w)', C.GREY_A],
          ['= 0 + 3 + α(w, u) + 0', C.GREY_A],
          ['so α(w, u) = -3 = -α(u, w)', K.hi, 16],
          ['converse: α(v, v) = -α(v, v) gives 2α(v, v) = 0', C.GREY_B, 14, 'sans']], rx, 288, { lh: 34 });
      });
      // ---- step 4: beta = rho + alpha
      fade(ctx, W(p, 4), () => {
        head(ctx, 'V^{(2)} = V^{(2)}_{sym} ⊕ V^{(2)}_{alt}', lx, 76, K.U);
        const ds = [1, 0.22], da = [0.32, 1], rho = [2.8, 2.8 * 0.22], al = [0.6, 1.875], be = add2(rho, al);
        line(ctx, PS, [0, 0], ds, K.U, { width: 2.4 });
        line(ctx, PS, [0, 0], da, K.f, { width: 2.4 });
        sg(ctx, PS, rho, be, C.GREY_C, { dash: [5, 4], width: 1.4 });
        sg(ctx, PS, al, be, C.GREY_C, { dash: [5, 4], width: 1.4 });
        arr(ctx, PS, [0, 0], rho, K.U, { width: 3.4 });
        arr(ctx, PS, [0, 0], al, K.f, { width: 3.4 });
        arr(ctx, PS, [0, 0], be, K.hi, { width: 3.4 });
        dot(ctx, ...pt(PS, [0, 0]), C.WHITE, 5);
        lab(ctx, PS, [0, 0], '0', C.WHITE, -10, 14);
        lab(ctx, PS, rho, 'ρ', K.U, -8, 20, { size: 17 });
        lab(ctx, PS, al, 'α', K.f, -14, 0, { size: 17 });
        lab(ctx, PS, be, 'β = ρ + α', K.hi, 10, -8, { align: 'left', size: 16 });
        lab(ctx, PS, [4.1, 0.9], 'V^{(2)}_{sym}  (dim 3)', K.U, 0, 28, { align: 'right', size: 14 });
        lab(ctx, PS, [0.95, 3.0], 'V^{(2)}_{alt}  (dim 1)', K.f, 8, 0, { align: 'left', size: 14 });
        sans(ctx, 'schematic: for n = 2, V^{(2)} has dim 4 = 3 + 1', lx, 422, C.GREY_B, { size: 13.5 });
        sans(ctx, 'the two subspaces meet only in 0', lx, 446, C.GREY_B, { size: 13.5 });
        head(ctx, '9.17 on M(β) = [[1, 2], [-1, 3]]', rx, 76, K.hi);
        mat(ctx, 'β =', 600, 100, [['1', '2'], ['-1', '3']], { cw: 40, ch: 30, color: () => K.hi });
        mat(ctx, 'ρ = (β + β^{t})/2 =', 800, 100, [['1', '1/2'], ['1/2', '3']], { cw: 44, ch: 30, color: () => K.U, bg: (r, c) => (r !== c ? K.U : null) });
        mat(ctx, 'α = (β - β^{t})/2 =', 800, 186, [['0', '3/2'], ['-3/2', '0']], { cw: 44, ch: 30, color: () => K.f, bg: (r, c) => (r !== c ? K.f : null) });
        rows(ctx, [
          ['ρ(u, w) = ρ(w, u) and α(u, w) = -α(w, u)', C.GREY_A, 14.5],
          ['β = ρ + α:  2 = 1/2 + 3/2,  -1 = 1/2 - 3/2', K.hi, 14.5],
          ['if M^{t} = M and M^{t} = -M, then M = 0', C.GREY_A],
          ['V^{(2)}_{sym} ∩ V^{(2)}_{alt} = {0}', K.s, 16]], rx, 290, { lh: 38 });
      });
    }, { st: 0 });
    const n = F.note(s, "Contrast operators, where similarity C^{−1} B C need not preserve matrix symmetry.");
    s.step("9.12(a-c) Because (C<sup>t</sup> B C)<sup>t</sup> = C<sup>t</sup> B<sup>t</sup> C, symmetry M(ρ)<sup>t</sup> = M(ρ) holds in every basis once it holds in one.", t => {
      F.say(t, n, "Contrast operators, where similarity C^{−1} B C need not preserve matrix symmetry.");
    });
    s.step("9.12(a⇒d) Diagonalization by induction on n = dim V: if ρ ≠ 0, polarization 2 ρ(u, w) = ρ(u + w, u + w) − ρ(u, u) − ρ(w, w) gives v with ρ(v, v) ≠ 0.", t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, "Hyperplane U = {u ∈ V : ρ(u, v) = 0} has dim n − 1 and v not in U → V = U ⊕ span(v); induct on U.");
    });
    s.step("9.13 When V is a real inner product space, pick ONB f<sub>1</sub>, …, f<sub>n</sub> so B = M(ρ) is real symmetric.", t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, "Real Spectral Thm (7.29) gives ONB e_{1}, …, e_{n} with C^{−1}BC diagonal, and C^{−1} = C^{t}, so M(ρ) = C^{t} B C is diagonal.");
    });
    s.step("9.14-9.16 Alternating form α(v, v) = 0: expanding 0 = α(u + w, u + w) = α(u, u) + α(u, w) + α(w, u) + α(w, w) gives α(u, w) = −α(w, u).", t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, "Conversely α(u, w) = −α(w, u) sets u = w = v to give 2 α(v, v) = 0, so α(v, v) = 0.");
    });
    s.step("9.17 Every β ∈ V<sup>(2)</sup> decomposes uniquely as ρ + α with ρ(u,w) = (β(u,w) + β(w,u))/2 and α(u,w) = (β(u,w) − β(w,u))/2.", t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, "And V^{(2)}_{sym} ∩ V^{(2)}_{alt} = {0} ⇒ V^{(2)} = V^{(2)}_{sym} ⊕ V^{(2)}_{alt}.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 9.18-9.23
  (function () {
    if (!document.getElementById('s-quadratic-polarization-and-diag-918-923')) return;
    const s = new Scene('#s-quadratic-polarization-and-diag-918-923');
    F.title(s, 'Sections 9.18-9.23: a quadratic form has exactly one symmetric form behind it, and loses its cross terms');
    // q(x) = x_1^2 + x_1 x_2 + 3 x_2^2 = q_rho, rho = [[1, 1/2], [1/2, 3]]; eigenvalues 2 -+ sqrt(5)/2 = 0.882, 3.118.
    const A = [[1, 0.5], [0.5, 3]];
    const PQ = plane({ x: 40, y: 100, w: 420, h: 310, xr: [-3.4, 3.4], yr: [-2.4, 2.4], ticks: { x: [-3, -2, -1, 1, 2, 3], y: [-2, 2] } });
    const PQ2 = plane({ x: 40, y: 100, w: 420, h: 310, xr: [-3.4, 3.4], yr: [-2.4, 2.4] });
    const lam1 = 2 - Math.sqrt(5) / 2, lam2 = 2 + Math.sqrt(5) / 2;
    const u1 = [0.97324899, -0.22975292], u2 = [0.22975292, 0.97324899];
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- left, steps 0-2 and 4: level curves of q on R^2
      fade(ctx, R(p, 0, 2) + W(p, 4), () => {
        fade(ctx, R(p, 0, 1), () => head(ctx, 'level curves q = 1, 4, 9 of q = x_{1}^{2} + x_{1}x_{2} + 3x_{2}^{2}', lx, 76, K.f));
        fade(ctx, W(p, 2), () => head(ctx, 'polarization reads ρ off the values of q', lx, 76, K.f));
        fade(ctx, W(p, 4), () => head(ctx, 'in the eigenbasis: q = λ_{1}y_{1}^{2} + λ_{2}y_{2}^{2}', lx, 76, K.f));
        if (W(p, 2) > 0.5) PQ2.draw(ctx); else PQ.draw(ctx);
        conic(ctx, PQ, A, 1, K.f, { width: 2 });
        conic(ctx, PQ, A, 4, K.f, { width: 2 });
        fade(ctx, 1 - W(p, 2), () => conic(ctx, PQ, A, 9, K.f, { width: 2 }));
        fade(ctx, R(p, 0, 1), () => {
          [1, 4, 9].forEach(c => lab(ctx, PQ, [Math.sqrt(c), 0], 'q = ' + c, K.fa, 5, -10, { align: 'left', size: 13.5 }));
          sans(ctx, 'the same curves for β, β′ and ρ', lx, 438, C.GREY_B, { size: 13.5 });
        });
        fade(ctx, W(p, 2), () => {
          conic(ctx, PQ, A, 3, K.fa, { width: 1.4, dash: [5, 4] });
          conic(ctx, PQ, A, 5, K.fa, { width: 1.4, dash: [5, 4] });
          arr(ctx, PQ, [0, 0], [2, 0], K.s, { width: 2.4, dash: [6, 4] });
          arr(ctx, PQ, [0, 0], [1, 0], K.v, { width: 3.4 });
          arr(ctx, PQ, [0, 0], [0, 1], K.v, { width: 3.4 });
          arr(ctx, PQ, [0, 0], [1, 1], K.w, { width: 3.4 });
          sg(ctx, PQ, [1, 0], [1, 1], C.GREY_C, { dash: [4, 4], width: 1.2 });
          sg(ctx, PQ, [0, 1], [1, 1], C.GREY_C, { dash: [4, 4], width: 1.2 });
          lab(ctx, PQ, [1, 0], 'u', K.v, 0, 16, { size: 15 });
          lab(ctx, PQ, [0, 1], 'w', K.v, -12, -8, { size: 15 });
          lab(ctx, PQ, [1, 1], 'u + w', K.w, 10, -10, { align: 'left', size: 15 });
          lab(ctx, PQ, [2, 0], '2u', K.s, 6, 16, { align: 'left', size: 15 });
          rows(ctx, [
            ['q(u) = 1,  q(w) = 3,  q(u + w) = 5,  q(2u) = 4', C.GREY_A, 14.5],
            ['solid: q = 1, 4;  dashed: q = 3, 5', C.GREY_C, 13, 'sans']], lx, 426, { lh: 24 });
        });
        fade(ctx, W(p, 4), () => {
          line(ctx, PQ, [0, 0], u1, K.hi, { dash: [6, 5], width: 1.2 });
          line(ctx, PQ, [0, 0], u2, K.hi, { dash: [6, 5], width: 1.2 });
          arr(ctx, PQ, [0, 0], u1, K.v, { width: 3.4 });
          arr(ctx, PQ, [0, 0], u2, K.v, { width: 3.4 });
          lab(ctx, PQ, u1, 'e_{1}', K.v, 8, 14, { align: 'left' });
          lab(ctx, PQ, u2, 'e_{2}', K.v, 10, -4, { align: 'left' });
          ra(ctx, PQ.X(0), PQ.Y(0), [u1[0], -u1[1]], [u2[0], -u2[1]], 12);
          rows(ctx, [
            ['λ_{1} = 2 - √5/2 ≈ 0.88,  λ_{2} = 2 + √5/2 ≈ 3.12', K.e, 14],
            ['q(y_{1}e_{1} + y_{2}e_{2}) = 0.88y_{1}^{2} + 3.12y_{2}^{2}', K.hi, 14.5]], lx, 426, { lh: 24 });
        });
      });
      // ---- right, step 0: q only sees the symmetric part
      fade(ctx, W(p, 0), () => {
        head(ctx, 'q_{β}(v) = β(v, v) sees only the symmetric part', rx, 76, K.f);
        const c2 = { cw: 40, ch: 28, size: 14.5 };
        let x = mat(ctx, 'M(β) =', 576, 102, [['1', '2'], ['-1', '3']], Object.assign({ color: () => K.hi }, c2));
        mt(ctx, '=', x + 14, 130, C.GREY_A);
        x = mat(ctx, '', x + 28, 102, [['1', '1/2'], ['1/2', '3']], Object.assign({ color: () => K.U }, c2));
        mt(ctx, '+', x + 14, 130, C.GREY_A);
        mat(ctx, '', x + 28, 102, [['0', '3/2'], ['-3/2', '0']], Object.assign({ color: () => K.f }, c2));
        sans(ctx, 'ρ = sym part', 718, 176, K.U, { size: 13 }); sans(ctx, 'α = alt part', 838, 176, K.f, { size: 13 });
        rows(ctx, [
          ['q_{β}(x) = x_{1}^{2} + (2 - 1)x_{1}x_{2} + 3x_{2}^{2}', K.hi],
          ['q_{α}(x) = (3/2)x_{1}x_{2} - (3/2)x_{2}x_{1} = 0', K.f],
          ['q_{β} = q_{ρ} + q_{α} = q_{ρ}', K.s, 17],
          ['on F^{n}: a homogeneous polynomial of degree 2', C.GREY_B, 14, 'sans'],
          ['the curves on the left are q_{β} = c, also q_{ρ} = c', C.GREY_B, 14, 'sans']], rx, 220, { lh: 44 });
      });
      // ---- right, step 1: uniqueness
      fade(ctx, W(p, 1), () => {
        head(ctx, 'many β give the same q, one symmetric ρ', rx, 76, K.U);
        const c2 = { cw: 40, ch: 28, size: 14.5 };
        mat(ctx, 'β =', 570, 102, [['1', '2'], ['-1', '3']], Object.assign({ color: () => K.hi }, c2));
        mat(ctx, 'β′ =', 770, 102, [['1', '3'], ['-2', '3']], Object.assign({ color: () => K.hi }, c2));
        vec(ctx, 610, 170, 684, 206, K.U, { width: 2 }); vec(ctx, 810, 170, 736, 206, K.U, { width: 2 });
        sans(ctx, '(β + β^{t})/2', 600, 196, K.U, { size: 13, align: 'right' });
        sans(ctx, '(β′ + β′^{t})/2', 822, 196, K.U, { size: 13, align: 'left' });
        mat(ctx, 'ρ =', 670, 212, [['1', '1/2'], ['1/2', '3']], Object.assign({ color: () => K.U }, c2));
        rows(ctx, [
          ['q_{β′}(x) = x_{1}^{2} + (3 - 2)x_{1}x_{2} + 3x_{2}^{2} = q(x)', C.GREY_A, 14.5],
          ["if ρ, ρ′ are symmetric and q_{ρ} = q_{ρ′} = q:", C.GREY_B, 14, 'sans'],
          ["q_{ρ′ - ρ} = 0, so ρ′ - ρ is alternating", K.f],
          ["ρ′ - ρ ∈ V^{(2)}_{sym} ∩ V^{(2)}_{alt} = {0}", K.hi, 16]], rx, 306, { lh: 38 });
      });
      // ---- right, step 2: polarization
      fade(ctx, W(p, 2), () => {
        head(ctx, '9.21: recover ρ from q alone', rx, 76, K.U);
        rows(ctx, [
          ['ρ(u, w) = (q(u + w) - q(u) - q(w))/2', K.U, 16],
          ['= (5 - 1 - 3)/2 = 1/2 = M(ρ)_{1,2}', K.hi, 16],
          ['q(2v) = 4q(v): the curve q = 4 is', C.GREY_B, 14, 'sans'],
          ['the curve q = 1 scaled by 2', C.GREY_B, 14, 'sans'],
          ['ρ(v, v) = (q(2v) - q(v) - q(v))/2', K.U],
          ['= (4q(v) - 2q(v))/2 = q(v)', K.s, 16],
          ['so q = q_{ρ} with ρ symmetric bilinear', C.GREY_B, 14, 'sans']], rx, 120, { lh: 44 });
      });
      // ---- step 3: Example 9.22 on R^3
      fade(ctx, W(p, 3), () => {
        head(ctx, 'Example 9.22 on R^{3}', lx, 76, K.f);
        const cols = [K.s, K.v, K.p, K.e];
        let x = 128;
        [['x_{1}^{2}', 0], [' - 4x_{1}x_{2}', 1], [' + 8x_{1}x_{3}', 2], [' - 3x_{3}^{2}', 3]].forEach(([t, i]) => { x += tx(ctx, t, x, 116, { size: 17, color: cols[i], align: 'left' }); });
        mt(ctx, 'q(x) =', 120, 116, C.GREY_A, { size: 17, align: 'right' });
        sans(ctx, 'one β with q_{β} = q: put each term in one entry', lx, 160, C.GREY_B, { size: 13.5 });
        const colU = (r, c) => (r === c ? (r === 2 ? cols[3] : cols[0]) : (r + c === 1 ? cols[1] : cols[2]));
        mat(ctx, 'M(β) =', 196, 182, [['1', '-4', '8'], ['0', '0', '0'], ['0', '0', '-3']], { cw: 48, ch: 34, size: 16, color: (r, c) => ((r === 0 || (r === 2 && c === 2)) && !(r === 0 && c === 0 && false) ? colU(r, c) : C.GREY_C) });
        rows(ctx, [
          ['M(β) is not symmetric, but q_{β} = q', C.GREY_B, 14, 'sans'],
          ['check: q(1, 1, 1) = 1 - 4 + 8 - 3 = 2', K.s, 15]], lx, 330, { lh: 34 });
        sans(ctx, 'halve each cross term and mirror it', lx, 420, K.U, { size: 14 });
        bow(ctx, 360, 236, 610, 236, K.U, { bend: -30 });
        head(ctx, 'the unique symmetric M(ρ)', rx, 76, K.U);
        mat(ctx, 'M(ρ) =', 668, 182, [['1', '-2', '4'], ['-2', '0', '0'], ['4', '0', '-3']], { cw: 48, ch: 34, size: 16, color: (r, c) => ((r === 1 && c === 1) || (r * c === 0 && false) ? C.GREY_C : colU(r, c)), bg: (r, c) => (r !== c && r * c === 0 ? colU(r, c) : null) });
        rows(ctx, [
          ['-4x_{1}x_{2} = -2x_{1}x_{2} - 2x_{2}x_{1}', K.v],
          ['8x_{1}x_{3} = 4x_{1}x_{3} + 4x_{3}x_{1}', K.p],
          ['(1, 1, 1)M(ρ)(1, 1, 1)^{t} = 2 as well', K.s],
          ['M(ρ) = (M(β) + M(β)^{t})/2', K.U, 16]], rx, 330, { lh: 34 });
      });
      // ---- right, step 4: the 3D example diagonalized
      fade(ctx, W(p, 4), () => {
        head(ctx, 'Example 9.22, diagonalized in an ONB', rx, 76, K.e);
        rows(ctx, [
          ['eigenvalues of M(ρ) = [[1, -2, 4], [-2, 0, 0], [4, 0, -3]]:', C.GREY_B, 13.5, 'sans']], rx, 104);
        mat(ctx, 'C^{t}M(ρ)C ≈', 680, 124, [['4.18', '0', '0'], ['0', '-0.51', '0'], ['0', '0', '-5.68']], { cw: 58, ch: 32, size: 15, color: (r, c) => (r === c ? K.e : C.GREY_C) });
        rows(ctx, [
          ['q(y_{1}e_{1} + y_{2}e_{2} + y_{3}e_{3})', K.hi],
          ['≈ 4.18y_{1}^{2} - 0.51y_{2}^{2} - 5.68y_{3}^{2}', K.hi, 16],
          ['sum of eigenvalues = trace = 1 + 0 - 3 = -2', C.GREY_B, 14, 'sans'],
          ['no cross terms y_{j}y_{k} remain (9.23)', K.s]], rx, 280, { lh: 40 });
      });
    }, { st: 0 });
    const n = F.note(s, "Splitting β = ρ + α (9.17) gives q_{β} = q_{ρ} + q_{α} = q_{ρ}, since q_{α} = 0.");
    s.step("9.18-9.20 For β ∈ V<sup>(2)</sup>, q<sub>β</sub>(v) = β(v, v); on F<sup>n</sup>, quadratic forms are homogeneous polynomials of degree 2 in x<sub>1</sub>, …, x<sub>n</sub>.", t => {
      F.say(t, n, "Splitting β = ρ + α (9.17) gives q_{β} = q_{ρ} + q_{α} = q_{ρ}, since q_{α} = 0.");
    });
    s.step("9.21(a⇔b) Uniqueness of symmetric ρ with q = q<sub>ρ</sub>: if ρ′ ∈ V<sup>(2)</sup><sub>sym</sub> also has q = q<sub>ρ′</sub>, then q<sub>ρ′ − ρ</sub> = 0, so ρ′ − ρ is alternating.", t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, "Hence ρ′ − ρ lies in V^{(2)}_{sym} ∩ V^{(2)}_{alt} = {0} (9.17) ⇒ ρ′ = ρ.");
    });
    s.step("9.21(c⇔d) Intrinsic test for q : V → F: q(2v) = 4q(v) and (u, w) ↦ q(u + w) − q(u) − q(w) is a symmetric bilinear form.", t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, "Setting ρ(u, w) = (q(u + w) − q(u) − q(w))/2 gives ρ(v, v) = (4q(v) − 2q(v))/2 = q(v), so q = q_{ρ}.");
    });
    s.step("9.22 Worked R<sup>3</sup> example q(x) = x<sub>1</sub><sup>2</sup> − 4x<sub>1</sub> x<sub>2</sub> + 8x<sub>1</sub> x<sub>3</sub> − 3x<sub>3</sub><sup>2</sup>:", t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, "Halving cross terms gives unique symmetric M(ρ) = [[1, −2, 4], [−2, 0, 0], [4, 0, −3]].");
    });
    s.step("9.23 Diagonalizing that unique symmetric ρ in basis e<sub>1</sub>, …, e<sub>n</sub> (9.12d, or an ONB by 9.13 when F = R) removes every cross term:", t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, "q(x_{1} e_{1} + ⋯ + x_{n} e_{n}) = λ_{1} x_{1}^{2} + ⋯ + λ_{n} x_{n}^{2}.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: similarity versus congruence
  (function () {
    if (!document.getElementById('s-real-vs-complex-form-diagonalization')) return;
    const s = new Scene('#s-real-vs-complex-form-diagonalization');
    F.title(s, 'Operators change by C^{-1}BC, forms by C^{t}BC: over R an ONB makes them agree, over C it does not');
    const PL = plane({ x: 50, y: 96, w: 400, h: 270, xr: [-2.5, 2.5], yr: [-1.6, 1.6], ticks: { x: [-2, -1, 1, 2], y: [-1, 1] } });
    const PR = plane({ x: 510, y: 96, w: 400, h: 270, xr: [-1.7, 1.7], yr: [-1.35, 1.35], ticks: { x: [-1, 1], y: [-1, 1] } });
    const PB = plane({ x: 50, y: 96, w: 400, h: 320, xr: [-3.3, 3.3], yr: [-2.5, 2.5], ticks: { x: [-3, -1, 1, 3], y: [-2, 2] } });
    const PZ = plane({ x: 60, y: 104, w: 380, h: 300, xr: [-1.8, 1.8], yr: [-1.45, 1.45] });
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0
      fade(ctx, W(p, 0), () => {
        head(ctx, 'operator T = I: one input, one output', lx, 76, K.T);
        PL.draw(ctx);
        clipP(ctx, PL, () => { ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.arc(PL.X(0), PL.Y(0), PL.k, 0, 2 * Math.PI); ctx.stroke(); ctx.restore(); });
        arr(ctx, PL, [0, 0], [1, 0], C.GREY_A, { width: 2.2 });
        arr(ctx, PL, [0, 0], [0, 1], C.GREY_A, { width: 2.2 });
        lab(ctx, PL, [0.7, 0], 'f_{1}', C.GREY_A, 0, 14);
        lab(ctx, PL, [0, 1], 'f_{2} = e_{2}', C.GREY_A, -12, 12, { align: 'right' });
        arr(ctx, PL, [0, 0], [2, 0], K.v, { width: 3.2 });
        lab(ctx, PL, [2, 0], 'e_{1} = 2f_{1}', K.v, -4, -14, { align: 'right' });
        arr(ctx, PL, [0, 0], [-0.8, 0.6], K.T, { width: 3 });
        lab(ctx, PL, [-0.8, 0.6], 'v = Tv', K.T, -8, -6, { align: 'right' });
        rows(ctx, [
          ['C = diag(2, 1),  M(T) = C^{-1}IC = I', K.T],
          ['eigenvalues 1, 1 in every basis', C.GREY_B, 14, 'sans']], lx, 400, { lh: 32 });
        head(ctx, 'form ⟨u, v⟩: two inputs', rx, 76, K.f);
        PR.draw(ctx);
        clipP(ctx, PR, () => { ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.4; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.arc(PR.X(0), PR.Y(0), PR.k, 0, 2 * Math.PI); ctx.stroke(); ctx.restore(); });
        conic(ctx, PR, [[4, 0], [0, 1]], 1, K.f, { width: 2.4 });
        lab(ctx, PR, [0.5, 0], '1/2', K.f, 12, 12, { size: 14 });
        lab(ctx, PR, [-1.6, 1.25], 'axes: coordinates x_{1}, x_{2}', C.GREY_C, 0, 0, { align: 'left', size: 13 });
        lab(ctx, PR, [1.0, 1.2], 'f-coords: x_{1}^{2} + x_{2}^{2} = 1', C.GREY_B, 0, 0, { size: 13.5 });
        lab(ctx, PR, [0.8, -1.2], 'e-coords: 4x_{1}^{2} + x_{2}^{2} = 1', K.f, 0, 0, { size: 13.5 });
        rows(ctx, [
          ['M(⟨·,·⟩, (e_{k})) = C^{t}IC = diag(4, 1)', K.f],
          ['eigenvalues 4, 1: congruence changed them', K.bad, 14, 'sans']], rx, 400, { lh: 32 });
      });
      // ---- steps 1-2: over R
      fade(ctx, R(p, 1, 2), () => {
        head(ctx, 'B = [[2, 1], [1, 2]] on R^{2}', lx, 76, K.T);
        PB.draw(ctx);
        clipP(ctx, PB, () => { ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.4; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.arc(PB.X(0), PB.Y(0), PB.k, 0, 2 * Math.PI); ctx.stroke(); ctx.restore(); });
        const d1 = [1 / R2, 1 / R2], d2 = [1 / R2, -1 / R2];
        fade(ctx, W(p, 1), () => {
          // image of the unit circle under B: the ellipse with semi-axes 3 along d1 and 1 along d2
          clipP(ctx, PB, () => {
            ctx.save(); ctx.strokeStyle = K.w; ctx.lineWidth = 2.2; ctx.beginPath();
            for (let i = 0; i <= 200; i++) { const t = 2 * Math.PI * i / 200, x = 2 * Math.cos(t) + Math.sin(t), y = Math.cos(t) + 2 * Math.sin(t); i ? ctx.lineTo(PB.X(x), PB.Y(y)) : ctx.moveTo(PB.X(x), PB.Y(y)); }
            ctx.stroke(); ctx.restore();
          });
          arr(ctx, PB, [0, 0], [3 * d1[0], 3 * d1[1]], K.T, { width: 2.6 });
          arr(ctx, PB, [0, 0], d1, K.v, { width: 3.4 });
          arr(ctx, PB, [0, 0], d2, K.v, { width: 3.4 });
          ra(ctx, PB.X(0), PB.Y(0), [1, -1], [1, 1], 12);
          lab(ctx, PB, [3 * d1[0], 3 * d1[1]], 'Bu_{1} = 3u_{1}', K.T, 10, 0, { align: 'left' });
          lab(ctx, PB, d2, 'Bu_{2} = u_{2}', K.v, 10, 12, { align: 'left' });
          lab(ctx, PB, d1, 'u_{1}', K.v, -10, 4, { align: 'right' });
          sans(ctx, 'teal: B maps the unit circle onto this ellipse', lx, 446, K.w, { size: 13.5 });
        });
        fade(ctx, W(p, 2), () => {
          conic(ctx, PB, [[2, 1], [1, 2]], 3, K.f, { width: 2.2 });
          bow(ctx, ...pt(PB, [1.1, 0]), ...pt(PB, d1.map(c => 1.1 * c)), C.GREY_B, { bend: 10, head: 7 });
          bow(ctx, ...pt(PB, [0, 1.1]), ...pt(PB, d2.map(c => 1.1 * c)), C.GREY_B, { bend: -22, head: 7 });
          arr(ctx, PB, [0, 0], [1, 0], C.GREY_A, { width: 2 });
          arr(ctx, PB, [0, 0], [0, 1], C.GREY_A, { width: 2 });
          lab(ctx, PB, [1, 0], 'f_{1}', C.GREY_A, 10, 12);
          lab(ctx, PB, [0, 1], 'f_{2}', C.GREY_A, -14, -6);
          arr(ctx, PB, [0, 0], d1, K.v, { width: 3.4 });
          arr(ctx, PB, [0, 0], d2, K.v, { width: 3.4 });
          lab(ctx, PB, d1, 'e_{1}', K.v, -4, -16);
          lab(ctx, PB, d2, 'e_{2}', K.v, 6, 16);
          sans(ctx, 'maroon: ⟨Bv, v⟩ = 3, axes along e_{1}, e_{2}', lx, 432, K.f, { size: 13.5 });
          sans(ctx, 'f to e is a rotation: it keeps the circle', lx, 454, C.GREY_B, { size: 13.5 });
        });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, 'miracle 1: real symmetric means self-adjoint', rx, 76, K.s);
        mat(ctx, 'B =', 640, 100, [['2', '1'], ['1', '2']], { cw: 40, ch: 30, color: () => K.T, bg: (r, c) => (r !== c ? K.s : null) });
        mat(ctx, 'B^{*} = conj(B)^{t} =', 870, 100, [['2', '1'], ['1', '2']], { cw: 40, ch: 30, color: () => K.T });
        rows(ctx, [
          ['real entries: conj does nothing,', C.GREY_B, 14, 'sans'],
          ['so B^{t} = B gives B^{*} = B', K.s, 16],
          ['T with M(T) = B in an ONB is self-adjoint', K.s],
          ['Real Spectral Theorem (7.29):', C.GREY_B, 14, 'sans'],
          ['orthonormal eigenvectors u_{1}, u_{2}', K.v],
          ['with eigenvalues 3 and 1', K.e]], rx, 200, { lh: 40 });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, 'miracle 2: ONB to ONB is orthogonal', rx, 76, K.s);
        mat(ctx, 'C = (1/√2)', 700, 100, [['1', '1'], ['1', '-1']], { cw: 40, ch: 30, color: () => K.v });
        rows(ctx, [
          ['C^{t}C = I, so C^{t} = C^{*} = C^{-1}', K.v, 16],
          ['C^{t}BC = C^{-1}BC = diag(3, 1)', K.hi, 17],
          ['congruence and similarity agree here', C.GREY_B, 14, 'sans'],
          ['⟨Bv, v⟩ = 3y_{1}^{2} + y_{2}^{2} for v = y_{1}e_{1} + y_{2}e_{2}', K.f]], rx, 210, { lh: 50 });
      });
      // ---- steps 3-4: over C, the complex plane
      fade(ctx, R(p, 3, 4), () => {
        PZ.draw(ctx);
        lab(ctx, PZ, [1.8, 0], 'Re', C.GREY_C, -6, -12, { size: 13, align: 'right' });
        lab(ctx, PZ, [0, 1.45], 'Im', C.GREY_C, 10, 6, { size: 13, align: 'left' });
        clipP(ctx, PZ, () => { ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1.2; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.arc(PZ.X(0), PZ.Y(0), PZ.k, 0, 2 * Math.PI); ctx.stroke(); ctx.restore(); });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, 'entries of B = [[1, i], [i, -1]] in C', lx, 76, K.bad);
        dot(ctx, ...pt(PZ, [1, 0]), K.T, 6); lab(ctx, PZ, [1, 0], 'B_{1,1} = 1', K.T, 4, -14, { size: 14, align: 'left' });
        dot(ctx, ...pt(PZ, [-1, 0]), K.T, 6); lab(ctx, PZ, [-1, 0], 'B_{2,2} = -1', K.T, -4, -14, { size: 14, align: 'right' });
        dot(ctx, ...pt(PZ, [0, 1]), K.T, 7); lab(ctx, PZ, [0, 1], 'B_{1,2} = B_{2,1} = i', K.T, 12, -2, { size: 14, align: 'left' });
        bow(ctx, ...pt(PZ, [0.06, 0.92]), ...pt(PZ, [0.06, -0.92]), K.bad, { bend: -60, dash: [5, 4] });
        dot(ctx, ...pt(PZ, [0, -1]), K.bad, 7); lab(ctx, PZ, [0, -1], '(B^{*})_{1,2} = conj(B_{2,1}) = -i', K.bad, 12, 4, { size: 14, align: 'left' });
        sans(ctx, 'conjugation reflects i to -i', lx, 438, C.GREY_B, { size: 13.5 });
        head(ctx, 'step (1) fails: B^{t} = B but B^{*} ≠ B', rx, 76, K.bad);
        mat(ctx, 'B^{t} = B =', 620, 100, [['1', 'i'], ['i', '-1']], { cw: 40, ch: 30, color: () => K.T });
        mat(ctx, 'B^{*} =', 820, 100, [['1', '-i'], ['-i', '-1']], { cw: 40, ch: 30, color: (r, c) => (r !== c ? K.bad : K.T), bg: (r, c) => (r !== c ? K.bad : null) });
        rows(ctx, [
          ['complex symmetric is not self-adjoint', K.bad, 14, 'sans'],
          ['worse: B^{2} = [[1 + i^{2}, i - i], [i - i, i^{2} + 1]] = 0', C.GREY_A, 14.5],
          ['B ≠ 0 and its only eigenvalue is 0,', C.GREY_B, 14, 'sans'],
          ['so no basis makes the operator B diagonal', K.bad, 14, 'sans'],
          ['the Spectral Theorem has nothing to give', C.GREY_B, 14, 'sans']], rx, 206, { lh: 44 });
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, 'C = diag(i, 1) multiplies z_{1} by i', lx, 76, K.v);
        dot(ctx, ...pt(PZ, [1, 0]), K.v, 6); lab(ctx, PZ, [1, 0], 'z_{1} = 1', K.v, 6, 16, { size: 14, align: 'left' });
        bow(ctx, ...pt(PZ, [1, 0.06]), ...pt(PZ, [0.06, 1]), K.v, { bend: -20 });
        dot(ctx, ...pt(PZ, [0, 1]), K.v, 6); lab(ctx, PZ, [0, 1], 'C and C^{t}: × i', K.v, 12, -4, { size: 14, align: 'left' });
        bow(ctx, ...pt(PZ, [1, -0.06]), ...pt(PZ, [0.06, -1]), K.bad, { bend: 20 });
        dot(ctx, ...pt(PZ, [0, -1]), K.bad, 6); lab(ctx, PZ, [0, -1], 'C^{-1} = C^{*}: × (-i)', K.bad, 14, 4, { size: 14, align: 'left' });
        sans(ctx, 'unitary: |i| = 1, but C^{t} rotates the wrong way back', lx, 438, C.GREY_B, { size: 13.5 });
        head(ctx, 'step (2) fails: C^{t} ≠ C^{-1}', rx, 76, K.bad);
        mat(ctx, 'C^{t} = C =', 600, 98, [['i', '0'], ['0', '1']], { cw: 36, ch: 28, color: () => K.v });
        mat(ctx, 'C^{-1} = C^{*} =', 830, 98, [['-i', '0'], ['0', '1']], { cw: 36, ch: 28, color: () => K.bad });
        mat(ctx, 'C^{t}BC =', 600, 190, [['-1', '-1'], ['-1', '-1']], { cw: 40, ch: 30, color: () => K.f, bg: (r) => (r === 0 ? K.bad : null) });
        mat(ctx, 'C^{-1}BC =', 830, 190, [['1', '1'], ['-1', '-1']], { cw: 40, ch: 30, color: () => K.T, bg: (r) => (r === 0 ? K.bad : null) });
        sans(ctx, 'form (congruence)', 600, 272, K.f, { size: 13 });
        sans(ctx, 'operator (similarity)', 840, 272, K.T, { size: 13 });
        rows(ctx, [
          ['the top rows differ: C^{t}BC ≠ C^{-1}BC', K.bad],
          ['so a unitary C need not diagonalize the form', C.GREY_B, 14, 'sans'],
          ['the proof of 9.13 gives no ONB over C', K.hi, 14.5]], rx, 330, { lh: 40 });
      });
    }, { st: 0 });
    const n = F.note(s, "Under congruence C^{t} B C, eigenvalues of B can change magnitude when C is not orthogonal.");
    s.step("3.84 vs 9.7 An operator T maps V → V (one input, one output → C<sup>−1</sup> B C), whereas a bilinear form takes two inputs from V (→ C<sup>t</sup> B C).", t => {
      F.say(t, n, "Under congruence C^{t} B C, eigenvalues of B can change magnitude when C is not orthogonal.");
    });
    s.step("9.13 Over F = R on an inner product space, two miracles align simultaneously:", t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, "(1) Real symmetric B^{t} = B equals conjugate transpose B^{∗}, so T with M(T) = B in an ONB is self-adjoint.");
    });
    s.step("9.13 Miracle (2) over F = R: the change-of-basis matrix C between two ONBs is a real unitary (orthogonal) matrix, so C<sup>t</sup> = C<sup>∗</sup> = C<sup>−1</sup>.", t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, "Thus congruence C^{t} B C coincides with similarity C^{−1} B C = diag(λ_{1}, …, λ_{n}).");
    });
    s.step("Ex 9A.7 If F = R is dropped (so F = C), both steps in the proof of 9.13 break:", t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, "First, complex symmetric B = [[1, i], [i, −1]] satisfies B^{t} = B yet B^{∗} = [[1, −i], [−i, −1]] ≠ B.");
    });
    s.step("Ex 9A.7 Second, for a complex unitary matrix C (e.g. C = [[i, 0], [0, 1]]), C<sup>−1</sup> = C<sup>∗</sup> = [[−i, 0], [0, 1]], which differs from C<sup>t</sup> = C.", t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, "So C^{t} B C ≠ C^{−1} B C in general, and the proof of 9.13 gives no orthonormal diagonalizing basis over C.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 9.24-9.30
  (function () {
    if (!document.getElementById('s-multilinear-alternating-and-dep-924-930')) return;
    const s = new Scene('#s-multilinear-alternating-and-dep-924-930');
    F.title(s, 'Sections 9.24-9.30: an alternating form is a signed volume: 0 on dependent lists, -1 for each slot swap');
    // alpha = det on R^3: v_1 = (2, 0, 0), v_2 = (1/2, 2, 0), v_3 = (1/2, 1/2, 3/2), det = 6.
    const v1 = [2, 0, 0], v2 = [0.5, 2, 0], v3 = [0.5, 0.5, 1.5], w3 = [1.375, 1.5, 0];
    const PJ = view3(220, 290, 72), PJs = view3(620, 370, 56);
    // 2D: a_1 = (2, 1/2), a_2 = (1, 2), det = 3.5.
    const a1 = [2, 0.5], a2 = [1, 2];
    const P2 = plane({ x: 50, y: 100, w: 400, h: 300, xr: [-1.7, 2.9], yr: [-0.5, 2.6], ticks: { x: [-1, 1], y: [1] } });
    const P3 = plane({ x: 50, y: 100, w: 400, h: 310, xr: [-0.5, 3.4], yr: [-0.5, 2.9], ticks: { x: [1, 2, 3], y: [1, 2] } });
    const PU = plane({ x: 40, y: 96, w: 240, h: 172, xr: [-0.4, 3.4], yr: [-0.4, 2.7], ticks: { x: [], y: [] } });
    const PD = plane({ x: 40, y: 284, w: 240, h: 172, xr: [-0.4, 3.4], yr: [-0.4, 2.7], ticks: { x: [], y: [] } });
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- left, steps 0-1: a parallelepiped that collapses
      fade(ctx, R(p, 0, 1), () => {
        const m = clamp(p.st), c3 = v3.map((c, i) => lerp(c, w3[i], m));
        head(ctx, 'α = det on R^{3}: the signed volume', lx, 76, K.f);
        axes3(ctx, PJ, [-0.5, 3, -0.6, 3.3, -0.4, 2.3]);
        pped(ctx, PJ, v1, v2, c3, m > 0.5 ? K.bad : K.v, { fa: 0.08 });
        V3(ctx, PJ, [0, 0, 0], v1, K.v, { width: 3.2 });
        V3(ctx, PJ, [0, 0, 0], v2, K.v, { width: 3.2 });
        V3(ctx, PJ, [0, 0, 0], c3, m > 0.5 ? K.bad : K.v, { width: 3.2 });
        T3(ctx, PJ, v1, 'v_{1}', K.v, -14, 6);
        T3(ctx, PJ, v2, 'v_{2}', K.v, 14, 4);
        fade(ctx, 1 - m, () => {
          T3(ctx, PJ, v3, 'v_{3}', K.v, -12, -6);
          mt(ctx, 'v_{1} = (2, 0, 0),  v_{2} = (1/2, 2, 0),  v_{3} = (1/2, 1/2, 3/2)', lx, 420, K.v, { size: 14 });
          mt(ctx, 'α(v_{1}, v_{2}, v_{3}) = 2·2·(3/2) = 6', lx, 448, K.s, { size: 16 });
        });
        fade(ctx, m, () => {
          T3(ctx, PJ, w3, 'v_{3}', K.bad, 4, 18, { size: 14.5 });
          mt(ctx, 'v_{3} = (1/2)v_{1} + (3/4)v_{2} lies in the plane of v_{1}, v_{2}', lx, 420, K.bad, { size: 14 });
          mt(ctx, 'the box is flat: α(v_{1}, v_{2}, v_{3}) = 0', lx, 448, K.bad, { size: 16 });
        });
      });
      // ---- right, step 0: slots and an equal pair
      fade(ctx, W(p, 0), () => {
        head(ctx, 'V^{(m)}: linear in each of the m slots', rx, 76, K.f);
        mt(ctx, 'α(', 600, 118, K.f, { size: 18, align: 'right' });
        slots(ctx, 604, 100, ['v_{1}', 'v_{2}', 'v_{3}'], { cw: 50, ch: 36, color: K.v, textColor: K.v });
        mt(ctx, ')  ∈ F', 768, 118, K.f, { size: 18, align: 'left' });
        rows(ctx, [
          ['dim V^{(m)} = (dim V)^{m} = 3^{3} = 27', K.s, 15.5],
          ['alternating: two equal entries give 0', C.GREY_B, 14, 'sans']], rx, 172, { lh: 30 });
        axes3(ctx, PJs, [-0.4, 2.6, -0.4, 2.2, -0.3, 1.9]);
        fillPoly(ctx, [[0, 0, 0], v1, add(v1, v3), v3].map(q => PJs(...q)), K.bad, { fa: 0.22 });
        V3(ctx, PJs, [0, 0, 0], v1, K.bad, { width: 4.4 });
        V3(ctx, PJs, [0, 0, 0], v1, K.v, { width: 1.8 });
        V3(ctx, PJs, [0, 0, 0], v3, K.v, { width: 2.8 });
        T3(ctx, PJs, v1, 'v_{1} twice', K.bad, -10, 14, { size: 14, align: 'right' });
        T3(ctx, PJs, v3, 'v_{3}', K.v, 10, -4, { size: 14, align: 'left' });
        mt(ctx, 'α(v_{1}, v_{1}, v_{3}) = 0', 810, 330, K.bad, { size: 15 });
        sans(ctx, 'no height: volume 0', 810, 356, C.GREY_B, { size: 13.5 });
      });
      // ---- right, step 1: expanding in slot 3
      fade(ctx, W(p, 1), () => {
        head(ctx, '9.28: a dependent list gives 0', rx, 76, K.bad);
        rows(ctx, [
          ['v_{3} = b_{1}v_{1} + b_{2}v_{2}  (2.19)', K.bad],
          ['α(v_{1}, v_{2}, v_{3})', C.GREY_A],
          ['= b_{1}α(v_{1}, v_{2}, v_{1}) + b_{2}α(v_{1}, v_{2}, v_{2})', C.GREY_A],
          ['= b_{1}·0 + b_{2}·0 = 0', K.hi, 17]], rx, 112, { lh: 36 });
        slots(ctx, 590, 270, ['v_{1}', 'v_{2}', 'v_{1}'], { cw: 50, ch: 34, color: i => (i === 1 ? K.v : K.bad), textColor: i => (i === 1 ? K.v : K.bad) });
        slots(ctx, 590, 330, ['v_{1}', 'v_{2}', 'v_{2}'], { cw: 50, ch: 34, color: i => (i === 0 ? K.v : K.bad), textColor: i => (i === 0 ? K.v : K.bad) });
        mt(ctx, 'b_{1} = 1/2: v_{1} in two slots', 764, 287, K.bad, { size: 14, align: 'left' });
        mt(ctx, 'b_{2} = 3/4: v_{2} in two slots', 764, 347, K.bad, { size: 14, align: 'left' });
        sans(ctx, 'every term repeats a vector, so each term is 0', rx, 410, C.GREY_B, { size: 13.5 });
      });
      // ---- step 2: m > dim V
      fade(ctx, W(p, 2), () => {
        head(ctx, 'n = 2: any three vectors in R^{2} are dependent', lx, 76, K.bad);
        P2.draw(ctx);
        const b1 = [2, 0], b2 = [1, 2], b3 = [-1, 2];
        sg(ctx, P2, b2, b3, C.GREY_C, { dash: [5, 4], width: 1.4 });
        arr(ctx, P2, b2, b3, K.bad, { width: 1.6, dash: [5, 4] });
        arr(ctx, P2, [0, 0], b1, K.v, { width: 3.2 });
        arr(ctx, P2, [0, 0], b2, K.v, { width: 3.2 });
        arr(ctx, P2, [0, 0], b3, K.bad, { width: 3.2 });
        lab(ctx, P2, b1, 'v_{1} = (2, 0)', K.v, -4, 18);
        lab(ctx, P2, b2, 'v_{2} = (1, 2)', K.v, 8, -8, { align: 'left' });
        lab(ctx, P2, b3, 'v_{3} = v_{2} - v_{1}', K.bad, -6, -12, { align: 'right' });
        lab(ctx, P2, [0, 2], '-v_{1}', K.bad, 0, -12, { size: 13.5 });
        rows(ctx, [
          ['α(v_{1}, v_{2}, v_{3}) = α(v_{1}, v_{2}, v_{2}) - α(v_{1}, v_{2}, v_{1}) = 0', K.bad, 14],
          ['for every α ∈ V^{(3)}_{alt} on R^{2}', C.GREY_B, 14, 'sans']], lx, 424, { lh: 26 });
        head(ctx, 'dim V^{(m)}_{alt} for n = dim V = 2', rx, 76, K.s);
        const yb = 330, hu = 80, x0 = 560, bw = 84;
        seg(ctx, x0 - 6, yb, x0 + 4 * bw + 4, yb, C.GREY_C, { width: 1.3 });
        [2, 1, 0, 0].forEach((d, i) => {
          const x = x0 + i * bw + 12, w = bw - 24, h = d * hu, col = d ? K.s : K.bad;
          if (d) box(ctx, x, yb - h, w, h, col, { fa: 0.35, stroke: true });
          else seg(ctx, x, yb - 1, x + w, yb - 1, col, { width: 4 });
          mt(ctx, String(d), x + w / 2, yb - h - 14, col, { size: 16 });
          mt(ctx, 'm = ' + (i + 1), x + w / 2, yb + 18, C.GREY_B, { size: 14 });
        });
        rows(ctx, [
          ['m = 2 = dim V: dim 1 (9.37, ahead)', K.s, 14, 'sans'],
          ['m > dim V: V^{(m)}_{alt} = {0} (9.29)', K.bad, 15]], rx, 390, { lh: 30 });
      });
      // ---- step 3: the expansion of 0 = alpha(v_1 + v_2, v_1 + v_2)
      fade(ctx, W(p, 3), () => {
        head(ctx, '0 = α(v_{1} + v_{2}, v_{1} + v_{2}) in R^{2}', lx, 76, K.f);
        P3.draw(ctx);
        para(ctx, P3, a1, a2, K.s, { fa: 0.12, dash: [4, 4] });
        arr(ctx, P3, [0, 0], a1, K.v, { width: 3 });
        arr(ctx, P3, [0, 0], a2, K.v, { width: 3 });
        arr(ctx, P3, [0, 0], add2(a1, a2), K.bad, { width: 4.4 });
        arr(ctx, P3, [0, 0], add2(a1, a2), K.hi, { width: 1.6 });
        lab(ctx, P3, a1, 'v_{1} = (2, 1/2)', K.v, 10, 10, { align: 'left' });
        lab(ctx, P3, a2, 'v_{2} = (1, 2)', K.v, -8, -8, { align: 'right' });
        lab(ctx, P3, add2(a1, a2), 'v_{1} + v_{2} in both slots', K.bad, -6, -14, { align: 'right' });
        sans(ctx, 'a vector paired with itself spans no area', lx, 446, K.bad, { size: 13.5 });
        head(ctx, 'expand both slots: four terms', rx, 76, K.f);
        const cells = [[a1, a1, 'α(v_{1}, v_{1}) = 0', 0], [a1, a2, 'α(v_{1}, v_{2}) = 3.5', 1], [a2, a1, 'α(v_{2}, v_{1}) = -3.5', -1], [a2, a2, 'α(v_{2}, v_{2}) = 0', 0]];
        cells.forEach(([a, b, t, sgn], i) => {
          const cx = 500 + (i % 2) * 215, cy = 92 + Math.floor(i / 2) * 170, k = 36, ox = cx + 50, oy = cy + 124;
          const P = { X: x => ox + k * x, Y: y => oy - k * y };
          const col = sgn > 0 ? K.s : sgn < 0 ? K.bad : C.GREY_C;
          if (sgn) { para(ctx, P, a, b, col, { fa: 0.25 }); turn(ctx, ...pt(P, [1.5, 1.25]), 12, sgn > 0, col); }
          arr(ctx, P, [0, 0], a, K.v, { width: 2.6, head: 8 });
          arr(ctx, P, [0, 0], b, sgn ? C.BLUE_D : K.bad, { width: sgn ? 2.2 : 1.4, head: 8 });
          mt(ctx, t, cx + 98, cy + 148, sgn > 0 ? K.s : sgn < 0 ? K.bad : C.GREY_B, { size: 14 });
        });
        mt(ctx, '0 + 3.5 - 3.5 + 0 = 0', rx, 452, K.hi, { size: 16 });
      });
      // ---- step 4: a swap flips the sign
      fade(ctx, W(p, 4), () => {
        [[PU, a1, a2, 'α(v_{1}, v_{2}) = 3.5', 'counterclockwise', K.s, true], [PD, a2, a1, 'α(v_{2}, v_{1}) = -3.5', 'clockwise', K.bad, false]].forEach(([P, a, b, t, t2, col, ccw]) => {
          para(ctx, P, a, b, col, { fa: 0.22 });
          turn(ctx, ...pt(P, [1.5, 1.25]), 15, ccw, col);
          arr(ctx, P, [0, 0], a, K.v, { width: 3 });
          arr(ctx, P, [0, 0], b, C.BLUE_D, { width: 2.2, dash: [6, 4] });
          lab(ctx, P, a, 'first', K.v, 10, 8, { align: 'left', size: 13.5 });
          lab(ctx, P, b, 'second', C.BLUE_D, 10, 8, { align: 'left', size: 13.5 });
          tx(ctx, t, 375, P.y + P.h / 2 - 12, { size: 16, color: col });
          tx(ctx, t2, 375, P.y + P.h / 2 + 14, { size: 14, color: col, font: 'sans' });
        });
        seg(ctx, 60, 276, 440, 276, C.GREY_D, { width: 1 });
        head(ctx, 'swap two slots: α changes sign', rx, 76, K.bad);
        mt(ctx, 'α(', 594, 120, K.f, { size: 18, align: 'right' });
        slots(ctx, 598, 102, ['v_{1}', 'v_{2}', 'v_{3}', '..', 'v_{m}'], { cw: 44, ch: 34, color: i => (i < 2 ? K.hi : K.v), textColor: i => (i < 2 ? K.hi : K.v) });
        mt(ctx, ')', 848, 120, K.f, { size: 18, align: 'left' });
        bow(ctx, 620, 140, 666, 186, K.hi, { bend: 14, head: 8 });
        bow(ctx, 670, 140, 624, 186, K.hi, { bend: 14, head: 8 });
        mt(ctx, '= -α(', 594, 210, K.bad, { size: 18, align: 'right' });
        slots(ctx, 598, 192, ['v_{2}', 'v_{1}', 'v_{3}', '..', 'v_{m}'], { cw: 44, ch: 34, color: i => (i < 2 ? K.hi : K.v), textColor: i => (i < 2 ? K.hi : K.v) });
        mt(ctx, ')', 848, 210, K.bad, { size: 18, align: 'left' });
        rows(ctx, [
          ['in R^{3}: det(v_{1}, v_{2}, v_{3}) = 6', K.s],
          ['det(v_{2}, v_{1}, v_{3}) = -6', K.bad],
          ['the box is the same; its handedness flips', C.GREY_B, 14, 'sans'],
          ['α(v_{1}, v_{1}, .) = α(v_{2}, v_{2}, .) = 0 drops two terms', C.GREY_B, 14, 'sans']], rx, 290, { lh: 38 });
      });
    }, { st: 0 });
    const n = F.note(s, "Subspace V^{(m)}_{alt} consists of m-linear forms α with α(v_{1}, …, v_{m}) = 0 whenever v_{j} = v_{k} for some j ≠ k.");
    s.step("9.24-9.27 V<sup>(m)</sup> is the vector space of m-linear forms β : V<sup>m</sup> → F (dim V<sup>(m)</sup> = (dim V)<sup>m</sup>).", t => {
      F.say(t, n, "Subspace V^{(m)}_{alt} consists of m-linear forms α with α(v_{1}, …, v_{m}) = 0 whenever v_{j} = v_{k} for some j ≠ k.");
    });
    s.step("9.28 Suppose v<sub>1</sub>, …, v<sub>m</sub> is linearly dependent: by Linear Dependence Lemma (2.19), some v<sub>k</sub> = b<sub>1</sub> v<sub>1</sub> + ⋯ + b<sub>k−1</sub> v<sub>k−1</sub>.", t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, "Linearity in slot k expands α(v_{1}, …, v_{m}) into a sum over j < k of b_{j} times a term with v_{j} in two slots, so it is 0.");
    });
    s.step("9.29 Immediate dimension corollary when m &gt; dim V:", t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, "Every list of m > dim V vectors in V is linearly dependent (2.22), so V^{(m)}_{alt} = {0}.");
    });
    s.step("9.30 Put v<sub>1</sub> + v<sub>2</sub> into any two distinct slots (say slots 1 and 2, holding v<sub>3</sub>, …, v<sub>m</sub> fixed):", t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, "0 = α(v_{1}+v_{2}, v_{1}+v_{2}, v_{3}, …, v_{m}) = α(v_{1},v_{1},.) + α(v_{1},v_{2},.) + α(v_{2},v_{1},.) + α(v_{2},v_{2},.)");
    });
    s.step("9.30 Since α(v<sub>1</sub>, v<sub>1</sub>, .) = 0 and α(v<sub>2</sub>, v<sub>2</sub>, .) = 0:", t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, "α(v_{2}, v_{1}, v_{3}, …, v_{m}) = −α(v_{1}, v_{2}, v_{3}, …, v_{m}): every swap of two slots multiplies α by −1.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 6: 9.31-9.35
  (function () {
    if (!document.getElementById('s-permutations-and-inversion-sign-931-935')) return;
    const s = new Scene('#s-permutations-and-inversion-sign-931-935');
    F.title(s, 'Sections 9.31-9.35: the sign of a permutation counts crossing wires, and one swap always flips it');
    // Wiring diagram: the list on top, 1..m sorted below; wire v joins them. Wires i, k cross iff they are an inverted pair.
    function wires(ctx, x0, yT, yB, dx, perm, o = {}) {
      const m = perm.length, cw = o.cw ?? 30, ch = o.ch ?? 26, t0 = yT + ch / 2 + 2, b0 = yB - ch / 2 - 2;
      const col = v => (o.col ? o.col(v) : C.GREY_B);
      perm.forEach((v, i) => seg(ctx, x0 + i * dx, t0, x0 + (v - 1) * dx, b0, col(v), { width: o.w ? o.w(v) : 2 }));
      if (o.marks !== false) {
        for (let i = 0; i < m; i++) for (let k = i + 1; k < m; k++) if (perm[i] > perm[k]) {
          const xa = x0 + i * dx, xa1 = x0 + (perm[i] - 1) * dx, xb = x0 + k * dx, xb1 = x0 + (perm[k] - 1) * dx;
          const t = (xb - xa) / ((xa1 - xa) - (xb1 - xb));
          const mc = o.mark ? o.mark(perm[k], perm[i]) : K.hi;
          if (mc) dot(ctx, xa + t * (xa1 - xa), t0 + t * (b0 - t0), mc, o.mr ?? 5);
        }
      }
      perm.forEach((v, i) => slots(ctx, x0 + i * dx - cw / 2, yT - ch / 2, [String(v)], { cw, ch, size: 15, color: col(v), textColor: col(v) }));
      for (let v = 1; v <= m; v++) slots(ctx, x0 + (v - 1) * dx - cw / 2, yB - ch / 2, [String(v)], { cw, ch, size: 15, color: col(v), textColor: col(v) });
    }
    const P0 = [1, 4, 2, 5, 3], P1 = [3, 4, 2, 5, 1];
    const sw = v => (v === 1 || v === 3);
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0
      fade(ctx, W(p, 0), () => {
        head(ctx, 'sign(1, 4, 2, 5, 3) = (-1)^{3} = -1', lx, 76, K.bad);
        sans(ctx, 'list', 66, 140, C.GREY_C, { size: 13, align: 'left' });
        sans(ctx, 'sorted', 66, 330, C.GREY_C, { size: 13, align: 'left' });
        wires(ctx, 130, 140, 330, 64, P0, { col: () => K.v, mr: 6 });
        rows(ctx, [
          ['N = 3 crossings: (2, 4), (3, 4), (3, 5)', K.hi, 15],
          ['each pair k < l with k after l in the list', C.GREY_B, 13.5, 'sans'],
          ['makes wires k and l cross exactly once', C.GREY_B, 13.5, 'sans']], lx, 378, { lh: 26 });
        head(ctx, 'perm 3: all 3! = 6 rearrangements', rx, 76, K.s);
        const P3 = [[1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1]];
        sans(ctx, 'list', 570, 106, C.GREY_C, { size: 13 }); sans(ctx, 'inverted pairs', 690, 106, C.GREY_C, { size: 13 }); sans(ctx, 'N', 800, 106, C.GREY_C, { size: 13 }); sans(ctx, 'sign', 870, 106, C.GREY_C, { size: 13 });
        P3.forEach((q, r) => {
          const inv = [];
          for (let i = 0; i < 3; i++) for (let k = i + 1; k < 3; k++) if (q[i] > q[k]) inv.push('(' + q[k] + ', ' + q[i] + ')');
          const N = inv.length, y = 140 + r * 50, col = N % 2 ? K.bad : K.s;
          mt(ctx, '(' + q.join(', ') + ')', 570, y, C.GREY_A, { size: 15.5 });
          mt(ctx, N ? inv.join(' ') : 'none', 690, y, C.GREY_B, { size: 14.5 });
          mt(ctx, String(N), 800, y, col, { size: 16 });
          mt(ctx, N % 2 ? '-1' : '+1', 870, y, col, { size: 16 });
        });
        sans(ctx, 'three even, three odd', rx, 452, C.GREY_B, { size: 13.5 });
      });
      // ---- step 1
      fade(ctx, W(p, 1), () => {
        head(ctx, 'examples from 9.33', lx, 76, K.s);
        wires(ctx, 154, 110, 196, 64, [1, 2, 3, 4], { col: () => K.s });
        mt(ctx, 'sign(1, 2, 3, 4): N = 0, sign = 1', lx, 226, K.s, { size: 15 });
        wires(ctx, 154, 276, 362, 64, [2, 1, 3, 4], { col: v => (v < 3 ? K.bad : C.GREY_B) });
        mt(ctx, 'sign(2, 1, 3, 4): N = 1, sign = -1', lx, 394, K.bad, { size: 15 });
        sans(ctx, 'no crossings, then exactly one', lx, 436, C.GREY_B, { size: 13.5 });
        head(ctx, 'cyclic shift (2, 3, 4, 5, 1), m = 5', rx, 76, K.v);
        wires(ctx, 582, 130, 320, 64, [2, 3, 4, 5, 1], { col: v => (v === 1 ? K.hi : K.v), w: v => (v === 1 ? 3 : 2), mr: 6 });
        rows(ctx, [
          ['wire 1 crosses the other m - 1 = 4 wires', K.hi, 15],
          ['inverted pairs (1, 2), (1, 3), .., (1, m)', C.GREY_A, 14.5],
          ['sign(2, 3, .., m, 1) = (-1)^{m-1} = 1 for m = 5', K.s, 14.5]], rx, 368, { lh: 30 });
      });
      // ---- steps 2-3: swap entries 1 and 3 (positions 1 and 5)
      fade(ctx, R(p, 2, 3), () => {
        const k3 = W(p, 3);
        const colA = v => (sw(v) ? K.hi : (k3 > 0.5 ? (v === 2 ? K.e : K.v) : C.GREY_C));
        const wA = v => (sw(v) ? 3 : (k3 > 0.5 && v !== 1 && v !== 3 ? 2.4 : 1.6));
        head(ctx, 'before: (1, 4, 2, 5, 3), N = 3', lx, 76, K.bad);
        wires(ctx, 122, 140, 300, 64, P0, { col: colA, w: wA, mark: (a, b) => ((a === 1 && b === 3) ? K.hi : (k3 > 0.5 ? K.hi : C.GREY_A)), mr: 5 });
        bow(ctx, 122, 124, 378, 124, K.hi, { bend: -22, head: 8 });
        sans(ctx, 'swap the entries 1 and 3', lx, 338, K.hi, { size: 13.5 });
        head(ctx, 'after: (3, 4, 2, 5, 1), N = 6', rx, 76, K.s);
        wires(ctx, 582, 140, 300, 64, P1, { col: colA, w: wA, mark: (a, b) => ((a === 1 && b === 3) ? K.hi : (k3 > 0.5 ? K.hi : C.GREY_A)), mr: 5 });
        fade(ctx, W(p, 2), () => {
          rows(ctx, [
            ['wires 1 and 3 did not cross before', K.hi, 14.5],
            ['and cross once after: that pair', K.hi, 14.5],
            ['alone changes N by ±1', K.hi, 14.5]], lx, 370, { lh: 28 });
          rows(ctx, [
            ['(1, 3): natural before, inverted after', K.hi, 14.5],
            ['N goes from 3 to 6: odd change 3', K.s, 14.5],
            ['sign goes from -1 to +1', K.s, 14.5]], rx, 370, { lh: 28 });
        });
        fade(ctx, k3, () => {
          rows(ctx, [
            ['entries between the swapped places: 4, 2, 5', C.GREY_A, 14.5],
            ['4 and 5 exceed both 1 and 3: change 0', K.v, 14.5],
            ['2 lies between 1 and 3 in value: change +2', K.e, 14.5]], lx, 370, { lh: 28 });
          rows(ctx, [
            ['total change: 1 + 2 + 0 + 0 = 3', K.hi, 15],
            ['entries outside the swap keep their order', C.GREY_B, 14, 'sans'],
            ['so N always changes by an odd number', K.s, 14.5]], rx, 370, { lh: 28 });
        });
      });
      // ---- step 4: sorting by swaps
      fade(ctx, W(p, 4), () => {
        head(ctx, 'sort (3, 4, 2, 5, 1) by swaps', lx, 76, K.s);
        const chain = [[3, 4, 2, 5, 1], [1, 4, 2, 5, 3], [1, 2, 4, 5, 3], [1, 2, 3, 5, 4], [1, 2, 3, 4, 5]];
        const swaps = [[0, 4], [1, 2], [2, 4], [3, 4]];
        chain.forEach((q, r) => {
          const y = 98 + r * 74, sp = swaps[r] || [];
          let N = 0; for (let i = 0; i < 5; i++) for (let k = i + 1; k < 5; k++) if (q[i] > q[k]) N++;
          slots(ctx, 70, y, q.map(String), { cw: 38, ch: 32, size: 16, color: i => (sp.includes(i) ? K.hi : K.v), textColor: i => (sp.includes(i) ? K.hi : K.v) });
          const col = N % 2 ? K.bad : K.s;
          mt(ctx, 'N = ' + N, 318, y + 16, col, { size: 14.5 });
          mt(ctx, (N % 2 ? '-1' : '+1'), 400, y + 16, col, { size: 16 });
          if (r < 4) {
            vec(ctx, 160, y + 36, 160, y + 70, C.GREY_C, { width: 1.6, head: 7 });
            sans(ctx, 'swap', 172, y + 54, K.hi, { size: 13, align: 'left' });
          }
        });
        sans(ctx, 'sign', 400, 84, C.GREY_C, { size: 13 });
        head(ctx, '9.35: count the swaps', rx, 76, K.hi);
        rows(ctx, [
          ['each swap: α × (-1)  (9.30)', K.f],
          ['and sign × (-1)  (9.34)', K.s],
          ['s = 4 swaps here', C.GREY_A],
          ['(-1)^{4} = 1 = sign(3, 4, 2, 5, 1) = (-1)^{6}', K.hi, 15.5],
          ['α(v_{3}, v_{4}, v_{2}, v_{5}, v_{1}) = α(v_{1}, .., v_{5})', K.f],
          ['in general:', C.GREY_B, 14, 'sans'],
          ['α(v_{j1}, .., v_{jm}) = sign(j_{1}, .., j_{m}) α(v_{1}, .., v_{m})', K.hi, 14.5]], rx, 118, { lh: 46 });
      });
    }, { st: 0 });
    const n = F.note(s, "Defining sign(j_{1}, …, j_{m}) = (−1)^{N} assigns a unique +-1 directly from the inversion count N.");
    s.step("9.31-9.32 perm m is the set of m! rearrangements (j<sub>1</sub>, …, j<sub>m</sub>) of (1, …, m); N counts the pairs k &lt; l in which k appears after l.", t => {
      F.say(t, n, "Defining sign(j_{1}, …, j_{m}) = (−1)^{N} assigns a unique +-1 directly from the inversion count N.");
    });
    s.step("9.33 Examples: sign(1, …, m) = (−1)<sup>0</sup> = 1; sign(2, 1, 3, 4) = (−1)<sup>1</sup> = −1;", t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, "Cyclic shift (2, 3, …, m, 1) has inverted pairs (1,2), (1,3), …, (1,m), so N = m − 1 and its sign is (−1)^{m−1}.");
    });
    s.step("9.34 Proof that swapping two entries in a permutation multiplies sign by −1:", t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, "(1) The two swapped entries themselves flip between natural and inverted order, changing N by +-1.");
    });
    s.step("9.34 (2) Any entry sitting between the two swapped positions changes its relative order with both swapped entries.", t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, "Net change per intermediate entry is +2, −2, or 0 (even), and outer pairs keep their order, so N changes by an odd number.");
    });
    s.step("9.35 Transform (j<sub>1</sub>, …, j<sub>m</sub>) to (1, …, m) by s swaps: each swap multiplies α by −1 (9.30) and multiplies sign by −1 (9.34).", t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, "Hence (−1)^{s} = sign(j_{1}, …, j_{m}) and α(v_{j1}, …, v_{jm}) = sign(j_{1}, …, j_{m}) α(v_{1}, …, v_{m}).");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 7: 9.36
  (function () {
    if (!document.getElementById('s-leibniz-formula-936')) return;
    const s = new Scene('#s-leibniz-formula-936');
    F.title(s, 'Theorem 9.36: expanding in a basis leaves n! terms, so α is fixed by the one number α(e_{1}, .., e_{n})');
    // v_1 = 3e_1 + e_2, v_2 = e_1 + 2e_2: b = [[3, 1], [1, 2]], alpha(v_1, v_2) = (3·2 - 1·1) alpha(e_1, e_2) = 5 alpha(e_1, e_2).
    const PV = plane({ x: 50, y: 98, w: 400, h: 300, xr: [-0.6, 4.6], yr: [-0.5, 3.4], ticks: { x: [2, 3, 4], y: [2, 3] } });
    const v1 = [3, 1], v2 = [1, 2];
    const sgn3 = q => { let N = 0; for (let i = 0; i < 3; i++) for (let k = i + 1; k < 3; k++) if (q[i] > q[k]) N++; return N % 2 ? -1 : 1; };
    // the 2 x 2 table of n^n = 4 terms
    function table(ctx, p, o) {
      const x0 = 548, y0 = 128, cw = 182, ch = 76;
      const bj = [3, 1], bk = [1, 2];
      mt(ctx, 'j_{2} = 1', x0 + cw / 2, y0 - 14, C.GREY_B, { size: 14 }); mt(ctx, 'j_{2} = 2', x0 + 1.5 * cw, y0 - 14, C.GREY_B, { size: 14 });
      mt(ctx, 'j_{1} = 1', x0 - 6, y0 + ch / 2, C.GREY_B, { size: 14, align: 'right' }); mt(ctx, 'j_{1} = 2', x0 - 6, y0 + 1.5 * ch, C.GREY_B, { size: 14, align: 'right' });
      for (let j = 0; j < 2; j++) for (let k = 0; k < 2; k++) {
        const x = x0 + k * cw, y = y0 + j * ch, rep = j === k, dead = rep && o.prune;
        const col = dead ? K.bad : (o.sign && j === 1 ? K.bad : (o.sign ? K.s : C.GREY_A));
        box(ctx, x, y, cw, ch, dead ? K.bad : C.GREY_D, { fa: dead ? 0.12 : 0.08, stroke: true, width: 1.2 });
        mt(ctx, 'b_{' + (j + 1) + ',1}b_{' + (k + 1) + ',2}α(e_{' + (j + 1) + '}, e_{' + (k + 1) + '})', x + cw / 2, y + 24, col, { size: 14 });
        let t2 = '= ' + bj[j] + '·' + bk[k] + '·α(e_{' + (j + 1) + '}, e_{' + (k + 1) + '})';
        if (dead) t2 = '= 0  (repeat)';
        else if (o.sign && j === 1) t2 = '= 1·1·(-α(e_{1}, e_{2}))';
        mt(ctx, t2, x + cw / 2, y + 52, col, { size: 14 });
        if (dead) cross(ctx, x + cw - 16, y + 14, 6, K.bad);
      }
    }
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- left: the plane (steps 0, 3, 4)
      fade(ctx, W(p, 0) + G(p, 3), () => {
        fade(ctx, W(p, 0), () => head(ctx, 'v_{k} = b_{1,k}e_{1} + b_{2,k}e_{2} in R^{2}', lx, 76, K.v));
        fade(ctx, G(p, 3), () => head(ctx, 'area of v_{1}, v_{2} = 5 unit squares', lx, 76, K.s));
        PV.draw(ctx);
        fade(ctx, G(p, 3), () => {
          para(ctx, PV, v1, v2, K.s, { fa: 0.25 });
          turn(ctx, ...pt(PV, [2, 1.5]), 16, true, K.s);
        });
        box(ctx, PV.X(0), PV.Y(1), PV.k, PV.k, K.hi, { fa: 0.25, stroke: true, width: 1.4 });
        fade(ctx, W(p, 0), () => {
          para(ctx, PV, v1, v2, C.GREY_C, { fa: 0.06, dash: [4, 4] });
          sg(ctx, PV, [0, 0], [3, 0], K.v, { dash: [5, 4], width: 1.6 });
          sg(ctx, PV, [3, 0], [3, 1], K.v, { dash: [5, 4], width: 1.6 });
          sg(ctx, PV, [0, 0], [1, 0], C.BLUE_D, { dash: [2, 3], width: 1.6 });
          sg(ctx, PV, [1, 0], [1, 2], C.BLUE_D, { dash: [5, 4], width: 1.6 });
        });
        arr(ctx, PV, [0, 0], [1, 0], K.hi, { width: 2.4 });
        arr(ctx, PV, [0, 0], [0, 1], K.hi, { width: 2.4 });
        lab(ctx, PV, [1, 0], 'e_{1}', K.hi, -2, 16, { size: 14 });
        lab(ctx, PV, [0, 1], 'e_{2}', K.hi, -14, -4, { size: 14 });
        arr(ctx, PV, [0, 0], v1, K.v, { width: 3.4 });
        arr(ctx, PV, [0, 0], v2, K.v, { width: 3.4 });
        lab(ctx, PV, v1, 'v_{1} = 3e_{1} + e_{2}', K.v, 8, 6, { align: 'left', size: 14 });
        lab(ctx, PV, v2, 'v_{2} = e_{1} + 2e_{2}', K.v, -6, -10, { align: 'right', size: 14 });
        fade(ctx, W(p, 0), () => sans(ctx, 'b_{1,1} = 3, b_{2,1} = 1, b_{1,2} = 1, b_{2,2} = 2', lx, 432, C.GREY_B, { size: 13.5 }));
        fade(ctx, W(p, 3), () => sans(ctx, '6 - 1 = 5: the unit square fits 5 times', lx, 432, K.s, { size: 13.5 }));
        fade(ctx, W(p, 4), () => sans(ctx, 'α(e_{1}, e_{2}) = c gives α(v_{1}, v_{2}) = 5c', lx, 432, K.s, { size: 13.5 }));
      });
      // ---- left, steps 1-2: the 27 tuples for n = 3
      fade(ctx, R(p, 1, 2), () => {
        head(ctx, 'n = 3: 3^{3} = 27 index tuples (j_{1}, j_{2}, j_{3})', lx, 76, K.f);
        let i = 0;
        for (let a = 1; a <= 3; a++) for (let b = 1; b <= 3; b++) for (let c = 1; c <= 3; c++) {
          const x = 52 + (i % 9) * 46, y = 104 + Math.floor(i / 9) * 44, ok = a !== b && b !== c && a !== c;
          const col = ok ? (sgn3([a, b, c]) > 0 ? K.s : K.bad) : C.GREY_D;
          box(ctx, x, y, 42, 36, ok ? col : C.GREY_D, { fa: ok ? 0.18 : 0.1, stroke: true, width: 1.2 });
          mt(ctx, '' + a + b + c, x + 21, y + 18, ok ? C.WHITE : C.GREY_C, { size: 14.5 });
          if (!ok) seg(ctx, x + 4, y + 32, x + 38, y + 4, K.bad, { width: 1.2 });
          i++;
        }
        mt(ctx, '21 tuples repeat an index: α(e_{j1}, e_{j2}, e_{j3}) = 0', lx, 254, K.bad, { size: 14 });
        mt(ctx, 'only 3! = 6 permutations survive', lx, 282, K.s, { size: 15 });
        fade(ctx, W(p, 2), () => {
          const P3 = [[1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1]];
          P3.forEach((q, r) => {
            const x = 58 + r * 66, sg3 = sgn3(q), col = sg3 > 0 ? K.s : K.bad;
            slots(ctx, x, 318, [q.join('')], { cw: 56, ch: 32, color: col, textColor: col, size: 15 });
            mt(ctx, sg3 > 0 ? '+1' : '-1', x + 28, 370, col, { size: 16 });
          });
          mt(ctx, 'α(e_{j1}, e_{j2}, e_{j3}) = sign(j)α(e_{1}, e_{2}, e_{3})', lx, 414, K.hi, { size: 14.5 });
          sans(ctx, 'green: even, red: odd (9.35)', lx, 442, C.GREY_B, { size: 13 });
        });
      });
      // ---- right
      fade(ctx, W(p, 0), () => {
        head(ctx, 'n = 2: n^{n} = 4 terms from multilinearity', rx, 76, K.f);
        table(ctx, p, {});
        rows(ctx, [
          ['α(v_{1}, v_{2}) = Σ_{j1, j2} b_{j1,1}b_{j2,2}α(e_{j1}, e_{j2})', C.GREY_A, 15],
          ['slot 1 picks a term of v_{1}, slot 2 a term of v_{2}', C.GREY_B, 14, 'sans'],
          ['n = 3 gives 27 terms, n = 4 gives 256', C.GREY_B, 14, 'sans']], rx, 324, { lh: 38 });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, 'repeated index: the term is 0', rx, 76, K.bad);
        table(ctx, p, { prune: true });
        rows(ctx, [
          ['α(e_{1}, e_{1}) = α(e_{2}, e_{2}) = 0', K.bad],
          ['n = 2: 2^{2} = 4 tuples, 2! = 2 survive', K.s],
          ['n = 3: 27 tuples, 6 survive', K.s]], rx, 324, { lh: 38 });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, 'each survivor is ± α(e_{1}, .., e_{n})', rx, 76, K.hi);
        table(ctx, p, { prune: true, sign: true });
        mt(ctx, 'the survivor (2, 1): α(e_{2}, e_{1}) = -α(e_{1}, e_{2})', rx, 314, K.bad, { size: 14.5 });
        const PO = { X: x => 548 + 50 * x, Y: y => 430 - 50 * y }, PO2 = { X: x => 742 + 50 * x, Y: y => 430 - 50 * y };
        para(ctx, PO, [1, 0], [0, 1], K.s, { fa: 0.25 }); turn(ctx, ...pt(PO, [0.5, 0.5]), 12, true, K.s);
        arr(ctx, PO, [0, 0], [1, 0], K.v, { width: 2.4, head: 8 }); arr(ctx, PO, [0, 0], [0, 1], C.BLUE_D, { width: 1.8, head: 8, dash: [4, 3] });
        mt(ctx, 'α(e_{1}, e_{2})', 606, 392, K.s, { size: 14, align: 'left' });
        sans(ctx, 'sign(1, 2) = +1', 606, 416, K.s, { size: 13, align: 'left' });
        para(ctx, PO2, [0, 1], [1, 0], K.bad, { fa: 0.25 }); turn(ctx, ...pt(PO2, [0.5, 0.5]), 12, false, K.bad);
        arr(ctx, PO2, [0, 0], [0, 1], K.v, { width: 2.4, head: 8 }); arr(ctx, PO2, [0, 0], [1, 0], C.BLUE_D, { width: 1.8, head: 8, dash: [4, 3] });
        mt(ctx, 'α(e_{2}, e_{1})', 800, 392, K.bad, { size: 14, align: 'left' });
        sans(ctx, 'sign(2, 1) = -1', 800, 416, K.bad, { size: 13, align: 'left' });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, 'factor out α(e_{1}, .., e_{n})', rx, 76, K.hi);
        rows(ctx, [
          ['α(v_{1}, v_{2}) = 3·2·α(e_{1}, e_{2}) + 1·1·α(e_{2}, e_{1})', C.GREY_A, 14.5],
          ['= (3·2 - 1·1) α(e_{1}, e_{2})', C.GREY_A, 16],
          ['= 5 α(e_{1}, e_{2})', K.hi, 18],
          ['in general:', C.GREY_B, 14, 'sans'],
          ['α(v_{1}, .., v_{n}) = α(e_{1}, .., e_{n}) ×', K.hi, 15],
          ['Σ_{perm n} sign(j_{1}, .., j_{n}) b_{j1,1} .. b_{jn,n}', K.hi, 15],
          ['the sum depends only on the b_{j,k}, not on α', C.GREY_B, 14, 'sans']], rx, 116, { lh: 46 });
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, 'α is pinned down by α(e_{1}, .., e_{n})', rx, 76, K.s);
        const y = 220, x0 = 520, ux = 70;
        seg(ctx, x0, y, x0 + 390, y, C.GREY_B, { width: 1.6 });
        [[-1, '-det'], [0, '0'], [1, 'det'], [2, '2det'], [3, '3det']].forEach(([c, t]) => {
          const x = x0 + 90 + c * ux;
          seg(ctx, x, y - 6, x, y + 6, C.GREY_B, { width: 1.4 });
          dot(ctx, x, y, c === 0 ? C.WHITE : K.f, 5);
          mt(ctx, t, x, y - 22, c === 0 ? C.GREY_A : K.f, { size: 14 });
          mt(ctx, String(5 * c), x, y + 24, K.s, { size: 14 });
        });
        sans(ctx, 'top: α = c·det;  bottom: α(v_{1}, v_{2}) = 5c', rx, y - 64, C.GREY_B, { size: 13.5 });
        rows(ctx, [
          ['V^{(2)}_{alt} sits on one line: α = c·det', K.f, 15],
          ['so dim V^{(n)}_{alt} ≤ 1 (equality in 9.37)', K.s, 15],
          ['the sum Σ sign(j) b_{j1,1} .. b_{jn,n}', K.hi, 15],
          ['is the Leibniz formula for det of (b_{j,k})', C.GREY_B, 14, 'sans']], rx, 322, { lh: 34 });
      });
    }, { st: 0 });
    const n = F.note(s, "Applying multilinearity across all n slots expands α(v_{1}, …, v_{n}) into n^{n} terms b_{j1,1} … b_{jn,n} α(e_{j1}, …, e_{jn}).");
    s.step("9.36 Let n = dim V, fix basis e<sub>1</sub>, …, e<sub>n</sub> of V, and expand each input vector v<sub>k</sub> = Σ<sub>j=1</sub><sup>n</sup> b<sub>j,k</sub> e<sub>j</sub>.", t => {
      F.say(t, n, "Applying multilinearity across all n slots expands α(v_{1}, …, v_{n}) into n^{n} terms b_{j1,1} … b_{jn,n} α(e_{j1}, …, e_{jn}).");
    });
    s.step("9.36 Whenever two indices in (j<sub>1</sub>, …, j<sub>n</sub>) are equal, α(e<sub>j<sub>1</sub></sub>, …, e<sub>j<sub>n</sub></sub>) = 0 because α is alternating.", t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, "Out of n^{n} tuples in {1, …, n}^{n}, only the n! permutations (j_{1}, …, j_{n}) in perm n survive.");
    });
    s.step("9.36 For each surviving permutation (j<sub>1</sub>, …, j<sub>n</sub>) in perm n, apply Theorem 9.35:", t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, "α(e_{j1}, …, e_{jn}) = sign(j_{1}, …, j_{n}) α(e_{1}, …, e_{n}).");
    });
    s.step("9.36 Factor out the single scalar α(e<sub>1</sub>, …, e<sub>n</sub>):", t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, "α(v_{1}, …, v_{n}) = α(e_{1}, …, e_{n}) Σ_{(j1, …, jn) in perm n} sign(j_{1}, …, j_{n}) b_{j1,1} … b_{jn,n}.");
    });
    s.step("Key structural insight of 9.36: an alternating n-linear form on an n-dimensional space is determined by its single value α(e<sub>1</sub>, …, e<sub>n</sub>).", t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, "Previewing both dim V^{(n)}_{alt} = 1 (9.37) and the Leibniz sum over perm n behind the matrix determinant.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 8: 9.37-9.38
  (function () {
    if (!document.getElementById('s-dim-valt-n-equals-1-937-938')) return;
    const s = new Scene('#s-dim-valt-n-equals-1-937-938');
    F.title(s, 'Theorem 9.37: dim V^{(dim V)}_{alt} = 1, from the bound of 9.36 and the dual basis construction 9.38');
    // e_1 = (2, 0), e_2 = (1, 1): det = 2; dual basis phi_1(x) = (x_1 - x_2)/2, phi_2(x) = x_2.
    // v_1 = (1, 2) = -e_1/2 + 2e_2, v_2 = (-1, 1) = -e_1 + e_2; det(v_1, v_2) = 3.
    const PB = plane({ x: 50, y: 96, w: 400, h: 320, xr: [-1.9, 3.4], yr: [-0.7, 3.2], ticks: { x: [1, 3], y: [1, 2] } });
    const e1 = [2, 0], e2 = [1, 1], v1 = [1, 2], v2 = [-1, 1];
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      PB.draw(ctx);
      fade(ctx, W(p, 0), () => head(ctx, 'α = det on R^{2}, a basis e_{1}, e_{2}', lx, 76, K.f));
      fade(ctx, W(p, 1), () => head(ctx, 'α = det and α′ = 3det on the same lists', lx, 76, K.f));
      fade(ctx, W(p, 2), () => head(ctx, 'level lines of φ_{1}, φ_{2}: coordinates in e_{1}, e_{2}', lx, 76, K.f));
      fade(ctx, W(p, 3), () => head(ctx, 'a repeated input: α(v, v) = 0', lx, 76, K.bad));
      fade(ctx, W(p, 4), () => head(ctx, 'the α built in 9.38 for this basis', lx, 76, K.f));
      // ---- dual-basis level lines (step 2)
      fade(ctx, W(p, 2), () => {
        clipP(ctx, PB, () => {
          for (let c = -3; c <= 3; c += 0.5) line(ctx, PB, [2 * c, 0], [1, 1], K.f, { width: c === 0 ? 1.8 : 1, dash: [5, 4] });
          for (let c = -1; c <= 3; c++) line(ctx, PB, [0, c], [1, 0], K.fa, { width: c === 0 ? 1.8 : 1, dash: [2, 4] });
        });
        sg(ctx, PB, [0, 0], [-1, 0], K.f, { width: 2.6 });
        sg(ctx, PB, [-1, 0], v1, K.fa, { width: 2.6 });
        lab(ctx, PB, [-0.5, 0], '-e_{1}/2', K.f, 0, 16, { size: 14 });
        lab(ctx, PB, [-0.5, 1.2], '+2e_{2}', K.fa, -12, 0, { size: 14, align: 'right' });
        sans(ctx, 'dashed: φ_{1} = const (along e_{2}), dotted: φ_{2} = const (along e_{1})', lx, 424, C.GREY_B, { size: 13 });
      });
      // ---- the basis e_1, e_2
      const ea = W(p, 0) + W(p, 1) + W(p, 4);
      fade(ctx, ea, () => para(ctx, PB, e1, e2, K.s, { fa: 0.22 }));
      fade(ctx, ea, () => turn(ctx, ...pt(PB, [1.5, 0.5]), 12, true, K.s));
      arr(ctx, PB, [0, 0], e1, K.v, { width: 3.2 });
      arr(ctx, PB, [0, 0], e2, K.v, { width: 3.2 });
      lab(ctx, PB, e1, 'e_{1} = (2, 0)', K.v, 0, 18, { size: 14 });
      lab(ctx, PB, e2, 'e_{2} = (1, 1)', K.v, 8, -10, { align: 'left', size: 14 });
      fade(ctx, W(p, 0), () => {
        const d1 = [-1.2, 1.6], d2 = [-0.6, 0.8];
        arr(ctx, PB, [0, 0], d1, K.bad, { width: 2.4 });
        arr(ctx, PB, [0, 0], d2, K.bad, { width: 3.6 });
        lab(ctx, PB, d1, 'dependent pair: α = 0', K.bad, 24, -14, { size: 14 });
        sans(ctx, 'α = det:  α(e_{1}, e_{2}) = 2·1 - 0·1 = 2 ≠ 0', lx, 446, K.s, { size: 13.5 });
      });
      fade(ctx, R(p, 1, 4), () => {
        const flat = W(p, 3);
        const vb = flat > 0.5 ? v1 : v2;
        fade(ctx, W(p, 1) + W(p, 4), () => para(ctx, PB, v1, v2, K.w, { fa: 0.18 }));
        arr(ctx, PB, [0, 0], v1, flat > 0.5 ? K.bad : K.w, { width: 3.2 });
        fade(ctx, 1 - flat, () => arr(ctx, PB, [0, 0], v2, K.w, { width: 3.2 }));
        lab(ctx, PB, v1, flat > 0.5 ? 'v_{1} = v_{2} = (1, 2)' : 'v_{1} = (1, 2)', flat > 0.5 ? K.bad : K.w, 8, -8, { align: 'left', size: 14 });
        fade(ctx, 1 - flat, () => lab(ctx, PB, v2, 'v_{2} = (-1, 1)', K.w, -8, -10, { align: 'right', size: 14 }));
        void vb;
      });
      fade(ctx, W(p, 1), () => sans(ctx, 'α = det: α(e) = 2, α(v) = 3;  α′ = 3det: α′(e) = 6, α′(v) = 9', lx, 446, C.GREY_B, { size: 13.5 }));
      fade(ctx, W(p, 2), () => sans(ctx, 'v_{1} = -e_{1}/2 + 2e_{2}: φ_{1}(v_{1}) = -1/2, φ_{2}(v_{1}) = 2', lx, 446, C.GREY_B, { size: 13.5 }));
      fade(ctx, W(p, 3), () => sans(ctx, 'v_{1} = v_{2}: the parallelogram is flat, α(v, v) = 0', lx, 446, K.bad, { size: 13.5 }));
      fade(ctx, W(p, 4), () => {
        sans(ctx, 'this α is det/2:  α(e_{1}, e_{2}) = 1,  α(v_{1}, v_{2}) = 3/2', lx, 446, K.w, { size: 13.5 });
      });
      // ---- right
      fade(ctx, W(p, 0), () => {
        head(ctx, 'α ≠ 0 forces a basis', rx, 76, K.s);
        rows(ctx, [
          ['α ≠ 0 in V^{(n)}_{alt}', C.GREY_A],
          ['⇒ α(e_{1}, .., e_{n}) ≠ 0 for some list', C.GREY_A],
          ['⇒ e_{1}, .., e_{n} independent  (9.28)', K.v],
          ['⇒ a basis, since its length is n = dim V  (2.38)', K.hi],
          ['a dependent list always gives 0,', C.GREY_B, 14, 'sans'],
          ['so a nonzero value needs an independent list', C.GREY_B, 14, 'sans']], rx, 120, { lh: 48 });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, 'any α′ is a multiple of α', rx, 76, K.f);
        rows(ctx, [
          ['α′ = 3det:  c = α′(e)/α(e) = 6/2 = 3', K.f],
          ['α(v_{1}, v_{2}) = 1·1 - 2·(-1) = 3', K.w],
          ['α′(v_{1}, v_{2}) = 9 = 3·3 = cα(v_{1}, v_{2})', K.hi]], rx, 116, { lh: 38 });
        const y = 300, x0 = 540;
        seg(ctx, x0, y, x0 + 360, y, C.GREY_B, { width: 1.6 });
        [[0, '0', C.WHITE], [1, 'α', K.f], [3, 'α′ = 3α', K.f]].forEach(([c, t, col]) => {
          const x = x0 + 40 + c * 90;
          dot(ctx, x, y, col, 6);
          mt(ctx, t, x, y - 22, col, { size: 15 });
        });
        sans(ctx, 'V^{(2)}_{alt}: every element on one line through 0', rx, 344, C.GREY_B, { size: 13.5 });
        mt(ctx, 'dim V^{(n)}_{alt} ≤ 1', rx, 392, K.s, { size: 17 });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, '9.38: build α from the dual basis', rx, 76, K.f);
        rows(ctx, [
          ['φ_{j}(e_{k}) = δ_{j,k}', K.f],
          ['φ_{1}(x) = (x_{1} - x_{2})/2,  φ_{2}(x) = x_{2}', K.f],
          ['perm 2 = {(1, 2), (2, 1)} with signs +1, -1', C.GREY_A],
          ['α(v_{1}, v_{2}) = φ_{1}(v_{1})φ_{2}(v_{2}) - φ_{2}(v_{1})φ_{1}(v_{2})', K.hi, 14.5],
          ['in general:', C.GREY_B, 14, 'sans'],
          ['α = Σ_{perm n} sign(j) φ_{j1}(v_{1}) .. φ_{jn}(v_{n})', K.hi, 15],
          ['each term is a product of functionals: n-linear', C.GREY_B, 14, 'sans']], rx, 116, { lh: 46 });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, 'v_{1} = v_{2}: the terms cancel in pairs', rx, 76, K.bad);
        sans(ctx, 'n = 3, r = 1, s = 2: swap j_{1} and j_{2}', rx, 106, C.GREY_B, { size: 13.5 });
        const pairs = [[[1, 2, 3], 1, [2, 1, 3], -1], [[1, 3, 2], -1, [3, 1, 2], 1], [[2, 3, 1], 1, [3, 2, 1], -1]];
        pairs.forEach(([a, sa, b, sb], r) => {
          const y = 136 + r * 52;
          slots(ctx, 536, y, [a.join('')], { cw: 56, ch: 32, color: sa > 0 ? K.s : K.bad, textColor: sa > 0 ? K.s : K.bad });
          mt(ctx, sa > 0 ? '+1' : '-1', 614, y + 16, sa > 0 ? K.s : K.bad, { size: 15 });
          mt(ctx, '↔', 700, y + 16, K.hi, { size: 18 });
          slots(ctx, 760, y, [b.join('')], { cw: 56, ch: 32, color: sb > 0 ? K.s : K.bad, textColor: sb > 0 ? K.s : K.bad });
          mt(ctx, sb > 0 ? '+1' : '-1', 838, y + 16, sb > 0 ? K.s : K.bad, { size: 15 });
        });
        rows(ctx, [
          ['v_{1} = v_{2} makes φ_{a}(v_{1})φ_{b}(v_{2}) = φ_{b}(v_{1})φ_{a}(v_{2})', C.GREY_A, 14.5],
          ['equal products, opposite signs (9.34)', C.GREY_B, 14, 'sans'],
          ['so α(v, v, v_{3}) = 0', K.hi, 16],
          ['n = 2: (-1/2)(2) - (2)(-1/2) = 0', K.bad, 15]], rx, 316, { lh: 36 });
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, 'α(e_{1}, .., e_{n}) = 1, so α ≠ 0', rx, 76, K.s);
        mat(ctx, 'φ_{j}(e_{k}) =', 700, 104, [['1', '0'], ['0', '1']], { cw: 40, ch: 30, color: (r, c) => (r === c ? K.s : C.GREY_C) });
        rows(ctx, [
          ['only (1, .., n) avoids a zero factor', C.GREY_B, 14, 'sans'],
          ['α(e_{1}, e_{2}) = 1·1 - 0·0 = 1', K.s, 16],
          ['V^{(n)}_{alt} ≠ {0} and dim V^{(n)}_{alt} ≤ 1', C.GREY_A],
          ['dim V^{(dim V)}_{alt} = 1', K.hi, 20]], rx, 214, { lh: 50 });
      });
    }, { st: 0 });
    const n = F.note(s, "By 9.28, e_{1}, …, e_{n} is linearly independent and hence a basis of V (2.38).");
    s.step("9.37 Upper bound dim V<sup>(n)</sup><sub>alt</sub> ≤ 1 (n = dim V): suppose α ≠ 0 in V<sup>(n)</sup><sub>alt</sub>, so α(e<sub>1</sub>, …, e<sub>n</sub>) ≠ 0 for some e<sub>1</sub>, …, e<sub>n</sub> ∈ V.", t => {
      F.say(t, n, "By 9.28, e_{1}, …, e_{n} is linearly independent and hence a basis of V (2.38).");
    });
    s.step("9.37 For any α′ ∈ V<sup>(n)</sup><sub>alt</sub>, set c = α′(e<sub>1</sub>, …, e<sub>n</sub>) / α(e<sub>1</sub>, …, e<sub>n</sub>):", t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, "Theorem 9.36 immediately gives α′(v_{1}, …, v_{n}) = c · α(v_{1}, …, v_{n}) for all v_{1}, …, v_{n}, so α′ = c α.");
    });
    s.step("9.38 Existence of nonzero α ∈ V<sup>(n)</sup><sub>alt</sub>: fix any basis e<sub>1</sub>, …, e<sub>n</sub> of V with dual basis φ<sub>1</sub>, …, φ<sub>n</sub>.", t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, "Define α(v_{1}, …, v_{n}) = Σ_{(j1, …, jn) in perm n} sign(j_{1}, …, j_{n}) φ_{j1}(v_{1}) … φ_{jn}(v_{n}).");
    });
    s.step("9.38 Why α is alternating: if v<sub>r</sub> = v<sub>s</sub> (r ≠ s), pair each permutation (j<sub>1</sub>, …, j<sub>n</sub>) with the one obtained by swapping j<sub>r</sub> and j<sub>s</sub>.", t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, "By 9.34 the two permutations have opposite signs, while their φ products agree since v_{r} = v_{s}, so terms cancel in pairs.");
    });
    s.step("9.38 Evaluate at (e<sub>1</sub>, …, e<sub>n</sub>): since φ<sub>j</sub>(e<sub>k</sub>) = δ<sub>j,k</sub>, only (j<sub>1</sub>, …, j<sub>n</sub>) = (1, …, n) contributes, so α(e<sub>1</sub>, …, e<sub>n</sub>) = 1.", t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, "Thus V^{(n)}_{alt} ≠ {0} and dim V^{(n)}_{alt} ≤ 1 ⇒ dim V^{(dim V)}_{alt} = 1.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 9: 9.39 and Exercise 9B.7
  (function () {
    if (!document.getElementById('s-independence-criterion-939')) return;
    const s = new Scene('#s-independence-criterion-939');
    F.title(s, 'Theorem 9.39: at top degree, α(e_{1}, .., e_{n}) ≠ 0 exactly when the list is independent; below it, not');
    // alpha = det on R^3; e_1 = (2, 0, 0), e_2 = (0.6, 1.8, 0), e_3 = (0.4, 0.5, 1.5): det = 5.4.
    const a1 = [2, 0, 0], a2 = [0.6, 1.8, 0], a3 = [0.4, 0.5, 1.5];
    const PJ = view3(220, 320, 80), PS = view3(650, 330, 60), PX = view3(230, 296, 110);
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- left, steps 0-2
      fade(ctx, R(p, 0, 2), () => {
        head(ctx, 'α = det on R^{3}, n = 3', lx, 76, K.f);
        axes3(ctx, PJ, [-0.4, 3, -0.6, 3, -0.4, 2.2]);
        fade(ctx, W(p, 2), () => {
          pped(ctx, PJ, [1, 0, 0], [0, 1, 0], [0, 0, 1], K.hi, { fa: 0.12, width: 1.4 });
          T3(ctx, PJ, [0, 1, 1], 'unit cube: α = 1', K.hi, 8, -10, { size: 14, align: 'left' });
        });
        pped(ctx, PJ, a1, a2, a3, K.v, { fa: 0.08 });
        [a1, a2, a3].forEach((a, i) => V3(ctx, PJ, [0, 0, 0], a, K.v, { width: 3.2 }));
        T3(ctx, PJ, a1, 'e_{1}', K.v, -14, 8);
        T3(ctx, PJ, a2, 'e_{2}', K.v, 14, 6);
        T3(ctx, PJ, a3, 'e_{3}', K.v, -14, -6);
        fade(ctx, W(p, 0), () => mt(ctx, 'α(e_{1}, e_{2}, e_{3}) = 2·1.8·1.5 = 5.4 ≠ 0', lx, 430, K.s, { size: 15 }));
        fade(ctx, W(p, 1), () => {
          const d = add(add(a1, a2), a3);
          V3(ctx, PJ, [0, 0, 0], d, K.hi, { width: 2, dash: [6, 4] });
          T3(ctx, PJ, d, 'e_{1} + e_{2} + e_{3}', K.hi, 8, -8, { size: 14, align: 'left' });
          mt(ctx, 'three independent vectors fill out R^{3}', lx, 430, K.v, { size: 14.5 });
        });
        fade(ctx, W(p, 2), () => mt(ctx, 'blue box volume 5.4, unit box volume 1', lx, 430, C.GREY_A, { size: 14.5 }));
      });
      fade(ctx, W(p, 0), () => {
        head(ctx, '(⇒): a dependent list gives 0', rx, 76, K.bad);
        axes3(ctx, PS, [-0.3, 2.6, -0.4, 2.8, -0.3, 1.6]);
        const d3 = add(a1, a2);
        fillPoly(ctx, [[0, 0, 0], a1, d3, a2].map(q => PS(...q)), K.bad, { fa: 0.22 });
        [a1, a2].forEach(a => V3(ctx, PS, [0, 0, 0], a, K.v, { width: 2.6 }));
        V3(ctx, PS, [0, 0, 0], d3, K.bad, { width: 2.6 });
        T3(ctx, PS, d3, 'e_{1} + e_{2}', K.bad, 10, -4, { size: 14, align: 'left' });
        mt(ctx, 'α(e_{1}, e_{2}, e_{1} + e_{2}) = 0', rx, 444, K.bad, { size: 14.5 });
        rows(ctx, [
          ['dependent ⇒ α = 0  (9.28)', K.bad, 16],
          ['contrapositive:', C.GREY_B, 14, 'sans'],
          ['α(e_{1}, .., e_{n}) ≠ 0 ⇒ independent', K.s, 16]], rx, 116, { lh: 36 });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, '(⇐): independent of length n', rx, 76, K.v);
        rows(ctx, [
          ['e_{1}, .., e_{n} independent', K.v],
          ['and n = dim V', K.s],
          ['⇒ e_{1}, .., e_{n} is a basis of V  (2.38)', K.hi, 16],
          ['so every v ∈ V is Σ_{j} b_{j}e_{j}', C.GREY_A],
          ['and Theorem 9.36 applies to this basis', C.GREY_B, 14, 'sans']], rx, 130, { lh: 52 });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, 'some v_{1}, .., v_{n} has α ≠ 0', rx, 76, K.s);
        rows(ctx, [
          ['take v_{k} = the standard basis: α(v) = 1', K.hi],
          ['9.36: α(v_{1}, v_{2}, v_{3})', C.GREY_A],
          ['= α(e_{1}, e_{2}, e_{3}) · Σ sign(j) b_{j1,1}b_{j2,2}b_{j3,3}', C.GREY_A, 14.5],
          ['here the sum is det(B) = 1/5.4 ≈ 0.185', K.s],
          ['1 = α(e_{1}, e_{2}, e_{3}) · 0.185', K.hi],
          ['so the prefactor α(e_{1}, e_{2}, e_{3}) ≠ 0', K.s, 16]], rx, 116, { lh: 50 });
      });
      // ---- steps 3-4: an alternating 2-form on R^3 as a shadow area
      fade(ctx, R(p, 3, 4), () => {
        head(ctx, 'α(x, y) = x_{1}y_{2} - x_{2}y_{1}: area of the shadow', lx, 76, K.f);
        axes3(ctx, PX, [-0.3, 1.9, -0.3, 2.1, -0.2, 1.7], { labels: true });
        // the floor x_3 = 0
        fillPoly(ctx, [[-0.2, -0.2, 0], [1.8, -0.2, 0], [1.8, 2.0, 0], [-0.2, 2.0, 0]].map(q => PX(...q)), C.GREY_C, { fa: 0.06, width: 1, dash: [3, 4] });
      });
      fade(ctx, W(p, 3), () => {
        fillPoly(ctx, [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]].map(q => PX(...q)), K.s, { fa: 0.25 });
        V3(ctx, PX, [0, 0, 0], [1, 0, 0], K.v, { width: 3.2 });
        V3(ctx, PX, [0, 0, 0], [0, 1, 0], K.v, { width: 3.2 });
        T3(ctx, PX, [1, 0, 0], 'e_{1}', K.v, -14, 4);
        T3(ctx, PX, [0, 1, 0], 'e_{2}', K.v, 4, -14);
                const x = [1, 0.5, 1], y = [0.2, 1.2, 0.8];
        fillPoly(ctx, [[0, 0, 0], x, add(x, y), y].map(q => PX(...q)), K.w, { fa: 0.12 });
        fillPoly(ctx, [[0, 0, 0], [x[0], x[1], 0], [x[0] + y[0], x[1] + y[1], 0], [y[0], y[1], 0]].map(q => PX(...q)), K.w, { fa: 0.1, dash: [4, 4] });
        S3(ctx, PX, x, [x[0], x[1], 0], C.GREY_C, { dash: [3, 3], width: 1.1 });
        S3(ctx, PX, y, [y[0], y[1], 0], C.GREY_C, { dash: [3, 3], width: 1.1 });
        V3(ctx, PX, [0, 0, 0], x, K.w, { width: 2.6 });
        V3(ctx, PX, [0, 0, 0], y, K.w, { width: 2.6 });
        T3(ctx, PX, x, 'x = (1, 0.5, 1)', K.w, -10, -6, { size: 14, align: 'right' });
        T3(ctx, PX, y, 'y = (0.2, 1.2, 0.8)', K.w, 10, -6, { size: 14, align: 'left' });
        mt(ctx, 'green unit square: α(e_{1}, e_{2}) = 1', lx, 420, K.s, { size: 14.5 });
        mt(ctx, 'α(x, y) = 1·1.2 - 0.5·0.2 = 1.1 = shadow area', lx, 446, K.w, { size: 14.5 });
        head(ctx, 'Ex 9B.7: m = 2 < 3 = dim V', rx, 76, K.f);
        rows(ctx, [
          ['α(x, y) = x_{1}y_{2} - x_{2}y_{1} on R^{3}', K.f],
          ['bilinear, and α(x, x) = 0: alternating', C.GREY_A],
          ['it ignores x_{3}: it measures the shadow', C.GREY_B, 14, 'sans'],
          ['on the x_{1}x_{2}-plane, with sign', C.GREY_B, 14, 'sans'],
          ['α(e_{1}, e_{2}) = 1 ≠ 0, so α ≠ 0', K.s, 16]], rx, 130, { lh: 48 });
      });
      fade(ctx, W(p, 4), () => {
        fillPoly(ctx, [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]].map(q => PX(...q)), K.v, { fa: 0.25 });
        V3(ctx, PX, [0, 0, 0], [1, 0, 0], K.bad, { width: 5 });
        V3(ctx, PX, [0, 0, 0], [1, 0, 0], K.v, { width: 2.4 });
        V3(ctx, PX, [0, 0, 0], [0, 0, 1], K.v, { width: 3.2 });
        T3(ctx, PX, [1, 0, 0], 'v_{1} = (1, 0, 0)', K.v, -14, -4, { align: 'right', size: 14 });
        T3(ctx, PX, [0, 0, 1], 'v_{2} = (0, 0, 1)', K.v, 10, -4, { align: 'left', size: 14 });
        T3(ctx, PX, [0.6, 0, 0], 'shadow: a segment', K.bad, 12, 16, { align: 'left', size: 14 });
        mt(ctx, 'independent, yet α(v_{1}, v_{2}) = 1·0 - 0·0 = 0', lx, 446, K.bad, { size: 14.5 });
        head(ctx, 'an independent list with α = 0', rx, 76, K.bad);
        rows(ctx, [
          ['v_{1}, v_{2} span the vertical x_{1}x_{3}-plane', K.v],
          ['their square casts a flat shadow:', C.GREY_B, 14, 'sans'],
          ['α(v_{1}, v_{2}) = 0', K.bad, 17],
          ['so (⇐) fails when m < dim V', K.bad],
          ['at m = dim V a nonzero α', C.GREY_B, 14, 'sans'],
          ['detects independence (9.39)', K.hi, 16]], rx, 130, { lh: 46 });
      });
    }, { st: 0 });
    const n = F.note(s, "By Proposition 9.28 (dependent list ⇒ α = 0), e_{1}, …, e_{n} must be linearly independent.");
    s.step("9.39 Let n = dim V and let α ∈ V<sup>(n)</sup><sub>alt</sub> be nonzero; (⇒) suppose α(e<sub>1</sub>, …, e<sub>n</sub>) ≠ 0.", t => {
      F.say(t, n, "By Proposition 9.28 (dependent list ⇒ α = 0), e_{1}, …, e_{n} must be linearly independent.");
    });
    s.step("9.39 (⇐) Conversely, suppose e<sub>1</sub>, …, e<sub>n</sub> is linearly independent of length n = dim V:", t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, "By Theorem 2.38, e_{1}, …, e_{n} is a basis of V.");
    });
    s.step("9.39 Because α is not the zero function on V<sup>n</sup>, there exist some vectors v<sub>1</sub>, …, v<sub>n</sub> with α(v<sub>1</sub>, …, v<sub>n</sub>) ≠ 0.", t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, "Expanding v_{1}, …, v_{n} in basis e_{1}, …, e_{n} via Theorem 9.36 forces the prefactor α(e_{1}, …, e_{n}) to be nonzero.");
    });
    s.step("Ex 9B.7 Why m = dim V cannot be dropped in (⇐): take V = R<sup>3</sup> (dim = 3) and m = 2 &lt; 3 with α(x, y) = x<sub>1</sub> y<sub>2</sub> − x<sub>2</sub> y<sub>1</sub>.", t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, "α is a nonzero alternating 2-linear form on R^{3} (α(e_{1}, e_{2}) = 1 ≠ 0).");
    });
    s.step("Ex 9B.7 Yet on the linearly independent list v<sub>1</sub> = (1, 0, 0), v<sub>2</sub> = (0, 0, 1) in R<sup>3</sup>, α(v<sub>1</sub>, v<sub>2</sub>) = 1 · 0 − 0 · 0 = 0.", t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, "Only at top degree m = dim V does every nonzero alternating form detect linear independence.");
    });
    s.done();
  })();
})();
