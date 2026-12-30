/* Axler, Linear Algebra Done Right 4e, ch09b - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx: tx0, panel, plane, matrix, fade, clamp, lerp, bow, slots } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/dim green, subspace purple,
  // eigenvalue pink, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, f: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Every scene animates one prop st = 0, 1, .., 4 (the step index). W(p, k) is 1 only at step k,
  // R(p, a, b) is 1 for steps a..b, G(p, k) switches on at step k and stays on.
  const W = (p, k) => clamp(1 - Math.abs(p.st - k));
  const R = (p, a, b) => clamp(Math.min(p.st - a + 1, b + 1 - p.st));
  const G = (p, k) => clamp(p.st - k + 1);

  // Inter has no ⊗, so sans text with ⊗ is set in the serif face. A combining hat (Γ̂) is drawn by hand
  // above its letter, since the text runs would separate it from the letter.
  const ff = str => (/⊗/.test(str) ? 'serif' : 'sans');
  function tx(ctx, str, x, y, o = {}) {
    str = String(str);
    const oo = Object.assign({}, o, { font: o.font === 'sans' && /⊗/.test(str) ? 'serif' : (o.font || 'math') });
    if (!str.includes('\u0302')) return tx0(ctx, str, x, y, oo);
    const plain = str.replace(/\u0302/g, ''), left = Object.assign({}, oo, { align: 'left' });
    const meas = t => { ctx.save(); ctx.globalAlpha = 0; const w = tx0(ctx, t, 0, -500, left); ctx.restore(); return w; };
    const w = meas(plain), al = oo.align || 'center', x0 = al === 'center' ? x - w / 2 : al === 'right' ? x - w : x;
    tx0(ctx, plain, x0, y, left);
    const sz = oo.size || 15;
    let k = 0;
    for (let i = 0; i < str.length; i++) {
      if (str[i] !== '\u0302') { k++; continue; }
      const cx = x0 + (meas(plain.slice(0, k - 1)) + meas(plain.slice(0, k))) / 2, hy = y - sz * 0.6;
      ctx.save(); ctx.strokeStyle = oo.color || C.WHITE; ctx.lineWidth = Math.max(1.2, sz * 0.08); ctx.lineJoin = 'round';
      ctx.beginPath(); ctx.moveTo(cx - sz * 0.2, hy + sz * 0.1); ctx.lineTo(cx, hy - sz * 0.05); ctx.lineTo(cx + sz * 0.2, hy + sz * 0.1); ctx.stroke(); ctx.restore();
    }
    return w;
  }
  const head = (ctx, str, x, y, color) => tx(ctx, str, x, y, { size: 15, font: ff(str), color: color || C.GREY_A, bold: true });
  const sans = (ctx, str, x, y, color, o = {}) => tx(ctx, str, x, y, Object.assign({ size: 14, font: ff(str), color: color || C.GREY_B }, o));
  const title = (s, str) => s.custom(ctx => tx(ctx, str, 480, 30, { size: 17, font: 'sans', color: C.WHITE }), { opacity: 1 });
  // Two panels, or one wide panel at the steps listed in wide.
  function panels(ctx, p, wide) {
    const w = clamp(wide.reduce((a, k) => a + W(p, k), 0));
    fade(ctx, 1 - w, () => { LP(ctx); RP(ctx); });
    fade(ctx, w, () => panel(ctx, 30, 52, 900, 420, { color: C.GREY_D }));
  }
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
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 2.6 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 2.6 });
  }
  function fillPoly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.16; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    if (o.stroke !== false) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  }
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.2; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore();
    if (o.stroke) { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.5; ctx.setLineDash(o.dash || []); ctx.strokeRect(x, y, w, h); ctx.restore(); }
  }
  function ring(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.ellipse(x + w / 2, y + h / 2, w / 2, h / 2, 0, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
  }
  // ---- plane helpers: a, b are data points [x, y]; o is an optional base point
  const pt = (P, a) => [P.X(a[0]), P.Y(a[1])];
  const pv = (ctx, P, a, color, o = {}) => { const b = o.from || [0, 0]; vec(ctx, P.X(b[0]), P.Y(b[1]), P.X(a[0]), P.Y(a[1]), color, o); };
  const ps = (ctx, P, a, b, color, o) => seg(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o);
  const pd = (ctx, P, a, color, r = 5, o) => dot(ctx, P.X(a[0]), P.Y(a[1]), color, r, o);
  const pl = (ctx, P, a, str, color, dx = 0, dy = 0, o = {}) => tx(ctx, str, P.X(a[0]) + dx, P.Y(a[1]) + dy, Object.assign({ size: 14.5, color }, o));
  // The parallelogram 0, a, a + b, b (or based at o.at).
  function para(ctx, P, a, b, color, o = {}) {
    const c = o.at || [0, 0];
    const q = [c, [c[0] + a[0], c[1] + a[1]], [c[0] + a[0] + b[0], c[1] + a[1] + b[1]], [c[0] + b[0], c[1] + b[1]]];
    fillPoly(ctx, q.map(z => pt(P, z)), color, o);
  }
  const mv = (M, v) => M.map(r => r.reduce((s, m, i) => s + m * v[i], 0));
  const det2 = (a, b) => a[0] * b[1] - a[1] * b[0];
  const fmt = (x, d = 2) => { const r = Math.round(x * 10 ** d) / 10 ** d; return (r < 0 ? '-' : '') + String(Math.abs(r)); };
  // the image of the circle of radius r about c under the matrix M
  function ellipse(ctx, P, M, c, r, color, o = {}) {
    const pts = [];
    for (let i = 0; i <= 72; i++) { const t = i / 72 * 2 * Math.PI, x = [c[0] + r * Math.cos(t), c[1] + r * Math.sin(t)]; pts.push(pt(P, M ? mv(M, x) : x)); }
    fillPoly(ctx, pts, color, o);
  }
  // ---- a linear picture of R^3: e_1 toward the viewer (down-left), e_2 right, e_3 up.
  const view3 = (ox, oy, k) => (x, y, z) => [ox + k * (-0.5 * x + y), oy + k * (0.36 * x - z)];
  const add3 = (a, b) => a.map((c, i) => c + b[i]);
  // The parallelepiped spanned by a, b, c from the origin: back faces dim, front faces filled.
  function ppd(ctx, Pj, a, b, c, color, o = {}) {
    const O = [0, 0, 0], ab = add3(a, b), ac = add3(a, c), bc = add3(b, c), abc = add3(ab, c);
    const faces = [[O, a, ab, b], [O, a, ac, c], [O, b, bc, c], [c, ac, abc, bc], [b, ab, abc, bc], [a, ab, abc, ac]];
    faces.forEach(f => fillPoly(ctx, f.map(q => Pj(...q)), color, { fa: o.fa ?? 0.08, width: 1.3, dash: o.dash }));
  }
  // A 3 x 3 matrix with the entries (p[k], k) of one permutation shaded.
  function permMat(ctx, x, y, M, p, color, o = {}) {
    matrix(ctx, x, y, M, { cw: 26, ch: 21, size: 13.5,
      bg: (r, c) => (p[c] === r ? color : null),
      color: (r, c) => (p[c] === r ? (o.dead && r > c ? K.bad : C.WHITE) : C.GREY_C) });
  }
  const PERMS = [[0, 1, 2], [1, 0, 2], [0, 2, 1], [2, 1, 0], [1, 2, 0], [2, 0, 1]];
  const SWAPS = [0, 1, 1, 1, 2, 2];

  // ---------------------------------------------------------------- Scene 1: 9.40-9.50
  (function () {
    const ID = "s-basis-free-det-and-multiplicativity-940-950";
    if (!document.getElementById(ID)) return;
    const s = new Scene('#' + ID);
    title(s, '9.40-9.50: det T is the factor by which T scales every alternating n-form, so det(ST) = (det S)(det T)');
    const T = [[2, 1], [0.5, 1.5]], S = [[0.8, -0.4], [0.4, 0.8]], U2 = [[2, 1], [0, 1.5]], T0 = [[2, 1], [1, 0.5]];
    const ST = [[1.4, 0.2], [1.2, 1.6]];
    const col = (M, k) => [M[0][k], M[1][k]];
    const PL = plane({ x: 50, y: 96, w: 400, h: 312, xr: [-0.8, 3.6], yr: [-0.5, 3.0] });
    const PN = plane({ x: 520, y: 100, w: 380, h: 86, xr: [-0.5, 3.6], yr: [-0.45, 0.45], grid: false });
    const PR = plane({ x: 520, y: 246, w: 380, h: 190, xr: [-0.3, 3.7], yr: [-0.7, 2.0] });
    const P5L = plane({ x: 50, y: 96, w: 400, h: 312, xr: [-1.4, 3.5], yr: [-2.3, 1.9] });
    const P5R = plane({ x: 510, y: 96, w: 400, h: 312, xr: [-0.6, 4.1], yr: [-0.4, 3.4] });
    const B3 = [['2', '1', '1'], ['1', '3', '2'], ['1', '1', '2']];
    const A3 = [['2', '1', '3'], ['0', '3', '1'], ['0', '0', '0.5']];
    const termB = ['+2·3·2 = 12', '-1·1·2 = -2', '-2·1·2 = -4', '-1·3·1 = -3', '+1·1·1 = 1', '+1·1·2 = 2'];
    // a number line of multiples c alpha of a fixed alpha in the line V^(2)_alt
    function numline(ctx, pts) {
      const y = PN.Y(0);
      seg(ctx, PN.X(-0.5), y, PN.X(3.6), y, C.GREY_C, { width: 1.6 });
      [0, 1, 2, 3].forEach(c => { seg(ctx, PN.X(c), y - 5, PN.X(c), y + 5, C.GREY_C, { width: 1.4 }); mt(ctx, c + 'α', PN.X(c), y + 18, C.GREY_C, { size: 13 }); });
      pts.forEach(q => { dot(ctx, PN.X(q.c), y, q.col, 6); mt(ctx, q.lab, PN.X(q.c) + (q.dx || 0), y - 20, q.col, { size: 14.5 }); });
    }
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- left, steps 0-3: the unit square and its images
      fade(ctx, R(p, 0, 3), () => {
        PL.draw(ctx);
        const sh = W(p, 2), M = sh > 0.5 ? U2 : T;
        const a = [lerp(T[0][0], U2[0][0], sh), lerp(T[1][0], U2[1][0], sh)], b = col(T, 1);
        para(ctx, PL, [1, 0], [0, 1], K.v, { fa: 0.22 });
        pv(ctx, PL, [1, 0], K.v); pv(ctx, PL, [0, 1], K.v);
        pl(ctx, PL, [1, 0], 'e_{1}', K.v, 2, 16); pl(ctx, PL, [0, 1], 'e_{2}', K.v, -14, -4);
        mt(ctx, '1', PL.X(0.5), PL.Y(0.5), K.v, { size: 14 });
        fade(ctx, 1 - W(p, 3) * 0.6, () => {
          para(ctx, PL, a, b, K.w, { fa: 0.16 });
          pv(ctx, PL, a, K.w); pv(ctx, PL, b, K.w);
        });
        fade(ctx, 1 - W(p, 3), () => {
          pl(ctx, PL, a, sh > 0.5 ? 'Ue_{1} = (2, 0)' : 'Te_{1} = (2, 0.5)', K.w, 8, 16, { align: 'left', size: 14 });
          pl(ctx, PL, b, sh > 0.5 ? 'Ue_{2} = (1, 1.5)' : 'Te_{2} = (1, 1.5)', K.w, -8, -12, { align: 'right', size: 14 });
          mt(ctx, sh > 0.5 ? '3' : '2.5', PL.X(1.9), PL.Y(1.05), K.w, { size: 15 });
        });
        fade(ctx, sh, () => {
          ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]);
          ctx.strokeRect(PL.X(0), PL.Y(1.5), PL.X(2) - PL.X(0), PL.Y(0) - PL.Y(1.5)); ctx.restore();
          sans(ctx, 'shear: same base 2, same height 1.5', PL.X(1.8), PL.Y(2.15), K.hi, { size: 13.5 });
        });
        fade(ctx, W(p, 3), () => {
          para(ctx, PL, col(ST, 0), col(ST, 1), K.hi, { fa: 0.18, width: 2 });
          pv(ctx, PL, col(ST, 0), K.hi); pv(ctx, PL, col(ST, 1), K.hi);
          pl(ctx, PL, col(ST, 0), 'STe_{1}', K.hi, 10, 4, { align: 'left', size: 14 });
          pl(ctx, PL, col(ST, 1), 'STe_{2}', K.hi, -8, -4, { align: 'right', size: 14 });
          mt(ctx, '2', PL.X(0.85), PL.Y(1.55), K.hi, { size: 15 });
          mt(ctx, '2.5', PL.X(2.35), PL.Y(1.0), K.w, { size: 14 });
        });
        // matrix in the empty top-left corner
        const Mm = W(p, 3) > 0.5 ? S : M, nm = W(p, 3) > 0.5 ? 'S =' : sh > 0.5 ? 'U =' : 'T =';
        mt(ctx, nm, 92, 136, K.T, { align: 'right' });
        matrix(ctx, 100, 112, Mm.map(r => r.map(String)), { cw: 40, ch: 24, size: 14.5,
          bg: (r, c) => (W(p, 1) > 0.5 ? (r === c ? K.T : K.bad) : null) });
        const bl = W(p, 1) > 0.5 ? ['det T = A_{1,1}A_{2,2} - A_{2,1}A_{1,2}', '= 2·1.5 - 0.5·1 = 2.5']
          : sh > 0.5 ? ['upper-triangular: det U = 2 · 1.5 = 3', 'the diagonal product']
          : W(p, 3) > 0.5 ? ['det S = 0.8, det T = 2.5', 'area 1 → 2.5 → 0.8 · 2.5 = 2']
          : ['α(e_{1}, e_{2}) = 1 (signed area)', 'α(Te_{1}, Te_{2}) = 2.5 = (det T) · 1'];
        mt(ctx, bl[0], lx, 428, C.GREY_A, { size: 14.5 });
        mt(ctx, bl[1], lx, 452, W(p, 3) > 0.5 ? K.hi : K.w, { size: 14.5 });
      });
      // ---- right, step 0: V^(2)_alt is a line, alpha -> alpha_T is multiplication by det T
      fade(ctx, W(p, 0), () => {
        head(ctx, 'V^{(2)}_{alt} is 1-dimensional: α ↦ α_{T} is a scalar', rx, 72);
        numline(ctx, [{ c: 1, lab: 'α', col: K.f }, { c: 2.5, lab: 'α_{T} = 2.5α', col: K.w }]);
        bow(ctx, PN.X(1) + 4, PN.Y(0) - 8, PN.X(2.5) - 4, PN.Y(0) - 8, K.T, { bend: -26 });
        mt(ctx, '× det T', PN.X(1.75), PN.Y(0) - 40, K.T, { size: 14 });
        sans(ctx, 'the same factor for every pair of vectors:', rx, 206, C.GREY_A);
        PR.draw(ctx);
        const v = [1, -0.5], w = [0.5, 1], Tv = mv(T, v), Tw = mv(T, w);
        para(ctx, PR, v, w, K.v, { fa: 0.22 }); pv(ctx, PR, v, K.v); pv(ctx, PR, w, K.v);
        para(ctx, PR, Tv, Tw, K.w, { fa: 0.12 }); pv(ctx, PR, Tv, K.w); pv(ctx, PR, Tw, K.w);
        pl(ctx, PR, v, 'v', K.v, -2, 14); pl(ctx, PR, w, 'w', K.v, -12, -4);
        pl(ctx, PR, Tv, 'Tv = (1.5, -0.25)', K.w, 10, 6, { align: 'left', size: 14 });
        pl(ctx, PR, Tw, 'Tw = (2, 1.75)', K.w, -8, -10, { align: 'right', size: 14 });
        mt(ctx, 'α(v, w) = 1.25,  α(Tv, Tw) = 3.125 = 2.5 · 1.25', rx, 456, C.GREY_A, { size: 14 });
      });
      // ---- right, steps 1-2: the permutation sum for n = 3
      fade(ctx, R(p, 1, 2), () => {
        const ut = W(p, 2) > 0.5;
        head(ctx, ut ? 'upper-triangular A: every other term has a 0' : 'n = 3: one term for each permutation', rx, 72, ut ? K.hi : C.GREY_A);
        PERMS.forEach((q, i) => {
          const cx = 563 + (i % 3) * 147, y0 = 96 + Math.floor(i / 3) * 150;
          const dead = ut && i > 0;
          permMat(ctx, cx - 39, y0, ut ? A3 : B3, q, dead ? K.bad : i === 0 || SWAPS[i] === 2 ? K.s : K.f, { dead: ut });
          if (dead) {
            const k = q.findIndex((r, c) => r > c);
            ring(ctx, cx - 39 + k * 26, y0 + q[k] * 21, 26, 21, K.bad, { width: 2.2 });
          }
          mt(ctx, '(' + q.map(r => r + 1).join(', ') + ')', cx, y0 + 80, C.GREY_A, { size: 14 });
          sans(ctx, SWAPS[i] + (SWAPS[i] === 1 ? ' swap: ' : ' swaps: ') + (SWAPS[i] % 2 ? '-' : '+'), cx, y0 + 100, SWAPS[i] % 2 ? K.f : K.s, { size: 13.5 });
          mt(ctx, ut ? (i ? 'term 0' : '2·3·0.5 = 3') : termB[i], cx, y0 + 120, dead ? K.bad : C.GREY_A, { size: 14 });
        });
        mt(ctx, ut ? 'det A = A_{1,1}A_{2,2}A_{3,3} = 3' : 'det B = 12 - 2 - 4 - 3 + 1 + 2 = 6', rx, 412, K.hi, { size: 15.5 });
        sans(ctx, ut ? 'a shaded entry below the diagonal is 0 (ringed)' : 'sign = (-1)^{number of swaps that sort the list}', rx, 444, C.GREY_B, { size: 13.5 });
      });
      // ---- right, step 3: the three-line proof
      fade(ctx, W(p, 3), () => {
        head(ctx, 'three lines: pull back by T, then by S', rx, 72);
        const y = PN.Y(0) + 170;
        seg(ctx, PN.X(-0.5), y, PN.X(3.6), y, C.GREY_C, { width: 1.6 });
        [0, 1, 2, 3].forEach(c => { seg(ctx, PN.X(c), y - 5, PN.X(c), y + 5, C.GREY_C, { width: 1.4 }); mt(ctx, String(c), PN.X(c), y + 18, C.GREY_C, { size: 13 }); });
        dot(ctx, PN.X(1), y, K.v, 6); dot(ctx, PN.X(2.5), y, K.w, 6); dot(ctx, PN.X(2), y, K.hi, 6);
        bow(ctx, PN.X(1), y - 8, PN.X(2.5), y - 8, K.T, { bend: -34 });
        mt(ctx, '× det T = 2.5', PN.X(1.75), y - 52, K.w, { size: 14 });
        bow(ctx, PN.X(2.5), y + 8, PN.X(2), y + 8, K.T, { bend: -26 });
        mt(ctx, '× det S = 0.8', PN.X(2.25), y + 44, K.hi, { size: 14 });
        mt(ctx, 'det(ST) = 2 = (det S)(det T)', rx, 446, K.hi, { size: 15.5 });
        rows(ctx, [
          ['α_{ST}(v_{1}, .., v_{n}) = α(STv_{1}, .., STv_{n})', K.hi],
          ['= α_{S}(Tv_{1}, .., Tv_{n})', C.GREY_A],
          ['= (det S) α(Tv_{1}, .., Tv_{n})', K.T],
          ['= (det S)(det T) α(v_{1}, .., v_{n})', K.w]], rx, 104, { lh: 32 });
      });
      // ---- step 4: singular T collapses the square; invertible T keeps alpha(v, e_2) nonzero
      fade(ctx, W(p, 4), () => {
        head(ctx, 'det T_{0} = 2·0.5 - 1·1 = 0: area collapses', lx, 72, K.bad);
        P5L.draw(ctx);
        ps(ctx, P5L, [-1.1, 2.2], [1.1, -2.2], K.bad, { width: 2.4, dash: [7, 5] });
        pl(ctx, P5L, [1.1, -2.2], 'null T_{0} = span((1, -2))', K.bad, 10, 4, { align: 'left', size: 14 });
        para(ctx, P5L, [1, 0], [0, 1], K.v, { fa: 0.2 });
        ps(ctx, P5L, [0, 0], [3, 1.5], K.w, { width: 5 });
        pv(ctx, P5L, [2, 1], K.w, { width: 2.4 }); pv(ctx, P5L, [1, 0.5], K.w, { width: 2.4 });
        pl(ctx, P5L, [3, 1.5], 'T_{0}(square) is a segment', K.w, -4, -16, { align: 'right', size: 14 });
        pv(ctx, P5L, [0.5, -1], K.bad, { width: 3 });
        pl(ctx, P5L, [0.5, -1], 'T_{0}(0.5, -1) = 0', K.bad, 8, 6, { align: 'left', size: 14 });
        mt(ctx, 'T_{0} =', 340, 324, K.T, { align: 'right' });
        matrix(ctx, 348, 300, [['2', '1'], ['1', '0.5']], { cw: 40, ch: 24, size: 14.5 });
        mt(ctx, 'not injective ⇔ det = 0', lx, 440, K.bad, { size: 14.5 });
        head(ctx, 'det T = 2.5 ≠ 0 forces Tv ≠ 0', rx, 72, K.s);
        P5R.draw(ctx);
        const v = [1, 0.8], e2 = [0, 1], Tv = mv(T, v), Te = mv(T, e2);
        para(ctx, P5R, v, e2, K.v, { fa: 0.22 }); pv(ctx, P5R, v, K.v); pv(ctx, P5R, e2, K.v);
        pl(ctx, P5R, v, 'v', K.v, -12, -8); pl(ctx, P5R, e2, 'e_{2}', K.v, -14, 0);
        mt(ctx, '1', P5R.X(0.5), P5R.Y(0.9), K.v, { size: 14 });
        para(ctx, P5R, Tv, Te, K.w, { fa: 0.14 }); pv(ctx, P5R, Tv, K.w); pv(ctx, P5R, Te, K.w);
        pl(ctx, P5R, Tv, 'Tv = (2.8, 1.7)', K.w, 10, 8, { align: 'left', size: 14 });
        pl(ctx, P5R, Te, 'Te_{2} = (1, 1.5)', K.w, -4, -44, { size: 14 });
        mt(ctx, '2.5', P5R.X(2.0), P5R.Y(1.75), K.w, { size: 15 });
        mt(ctx, 'α(Tv, Te_{2}) = 2.5 · α(v, e_{2}) = 2.5 ≠ 0', rx, 428, K.w, { size: 14.5 });
        mt(ctx, 'det(T^{-1}) = 1/2.5 = 0.4', rx, 452, K.s, { size: 14.5 });
      });
    }, { st: 0 });
    const n = F.note(s, "Every linear operator on a 1D space is scalar multiplication → defines det T by α_{T} = (det T) α.");
    s.step("9.40-9.41 For T ∈ L(V), α ↦ α<sub>T</sub> (where α<sub>T</sub>(v<sub>1</sub>, …, v<sub>n</sub>) = α(Tv<sub>1</sub>, …, Tv<sub>n</sub>)) is an operator on the 1-dimensional space V<sup>(n)</sup><sub>alt</sub>.", t => {
      F.say(t, n, "Every linear operator on a 1D space is scalar multiplication → defines det T by α_{T} = (det T) α.");
    });
    s.step("9.43-9.46 For A ∈ F<sup>n,n</sup>, det(v<sub>1</sub> … v<sub>n</sub>) is the unique alternating n-linear form on F<sup>n</sup> that equals 1 at the standard basis.", t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, "Theorem 9.36 immediately outputs det A = Σ_{(j1, …, jn) in perm n} sign(j_{1}, …, j_{n}) A_{j1,1} … A_{jn,n}.");
    });
    s.step("9.48 If A is upper-triangular, any permutation (j<sub>1</sub>, …, j<sub>n</sub>) ≠ (1, …, n) must have j<sub>k</sub> &gt; k for some k, which makes A<sub>j<sub>k</sub>,k</sub> = 0.", t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, "Only the identity permutation (1, …, n) survives, giving det A = A_{1,1} … A_{n,n}.");
    });
    s.step("9.49 Three-line proof of multiplicativity det(ST) = (det S)(det T):", t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, "α_{ST}(v_{1}, …, v_{n}) = α(STv_{1}, …, STv_{n}) = (det S) α(Tv_{1}, …, Tv_{n}) = (det S)(det T) α(v_{1}, …, v_{n}).");
    });
    s.step("9.50 T invertible ⇒ 1 = det I = (det T)(det T<sup>−1</sup>) ⇒ det T ≠ 0; conversely if det T ≠ 0, extend any v ≠ 0 to a basis v, e<sub>2</sub>, …, e<sub>n</sub> of V.", t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, "α(Tv, Te_{2}, …, Te_{n}) = (det T) α(v, e_{2}, …, e_{n}) ≠ 0 (by 9.39) ⇒ Tv ≠ 0, so T is invertible.");
    });
    s.done();
  })();
  // ---------------------------------------------------------------- Scene 2: 9.51-9.57
  (function () {
    const ID = "s-similarity-eigprod-transpose-elim-951-957";
    if (!document.getElementById(ID)) return;
    const s = new Scene('#' + ID);
    title(s, '9.51-9.57: similarity, eigenvalue products, transposes and row operations, read off from one 1D space');
    // 9.52: S : W -> V, S(x, y) = (x + 0.5y, y) in the drawn coordinates; v_1 = (2, 1), v_2 = (0.5, 2).
    const PW = plane({ x: 90, y: 96, w: 380, h: 280, xr: [-1.3, 2.7], yr: [-0.3, 3.2] });
    const PV = plane({ x: 520, y: 96, w: 380, h: 280, xr: [-0.6, 2.9], yr: [-0.3, 3.2], grid: false });
    const PA = plane({ x: 60, y: 96, w: 380, h: 300, xr: [-0.5, 3.4], yr: [-0.4, 2.8] });
    const PC = plane({ x: 690, y: 110, w: 220, h: 250, xr: [-0.6, 4.0], yr: [-1.8, 1.8] });
    const PE = plane({ x: 300, y: 300, w: 150, h: 120, xr: [-0.4, 3.6], yr: [-1.2, 1.2] });
    const PS = plane({ x: 60, y: 96, w: 380, h: 300, xr: [-0.4, 3.2], yr: [-0.4, 2.6] });
    const PO = plane({ x: 520, y: 92, w: 170, h: 150, xr: [-0.3, 2.4], yr: [-0.3, 1.9] });
    const PO2 = plane({ x: 730, y: 92, w: 170, h: 150, xr: [-0.3, 2.4], yr: [-0.3, 1.9] });
    function orient(ctx, P, a, b, color, r) {
      const a0 = Math.atan2(a[1], a[0]), a1 = Math.atan2(b[1], b[0]);
      const n = 24, cx = P.X(0), cy = P.Y(0);
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
      for (let i = 0; i <= n; i++) { const t = lerp(a0, a1, i / n); const x = cx + r * Math.cos(t), y = cy - r * Math.sin(t); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke(); ctx.restore();
      const t = a1, x = cx + r * Math.cos(t), y = cy - r * Math.sin(t), d = a1 > a0 ? 1 : -1;
      vec(ctx, x + d * 6 * Math.sin(t), y + d * 6 * Math.cos(t), x, y, color, { width: 2, head: 8 });
    }
    const L = F.layer(s, (ctx, p) => {
      panels(ctx, p, [0]);
      // ---- step 0: pull tau back from W to V
      fade(ctx, W(p, 0), () => {
        head(ctx, 'W, with a nonzero τ ∈ W^{(2)}_{alt}', lx, 72, K.v);
        head(ctx, 'V ≠ W: no det S, but S moves forms', rx, 72, K.w);
        PW.draw(ctx);
        const u1 = [1.5, 1], u2 = [-0.5, 2];
        para(ctx, PW, u1, u2, K.v, { fa: 0.2 }); pv(ctx, PW, u1, K.v); pv(ctx, PW, u2, K.v);
        pl(ctx, PW, u1, 'S^{-1}v_{1} = (1.5, 1)', K.v, 10, 10, { align: 'left', size: 14 });
        pl(ctx, PW, u2, 'S^{-1}v_{2} = (-0.5, 2)', K.v, -8, 4, { align: 'right', size: 14 });
        mt(ctx, 'τ = 3.5', PW.X(0.55), PW.Y(1.45), K.v, { size: 14.5 });
        F.blob(ctx, PV.X(1.15), PV.Y(1.35), 190, 132, K.w, { fillAlpha: 0.04, dash: [6, 5] });
        const v1 = [2, 1], v2 = [0.5, 2];
        para(ctx, PV, v1, v2, K.w, { fa: 0.16 }); pv(ctx, PV, v1, K.w); pv(ctx, PV, v2, K.w);
        pd(ctx, PV, [0, 0], C.GREY_A, 4);
        pl(ctx, PV, v1, 'v_{1}', K.w, 12, 6, { align: 'left' }); pl(ctx, PV, v2, 'v_{2}', K.w, -10, -8, { align: 'right' });
        mt(ctx, 'α(v_{1}, v_{2}) = 3.5', PV.X(1.25), PV.Y(1.5), K.w, { size: 14.5 });
        bow(ctx, 405, 160, 600, 160, K.T, { bend: -36 });
        mt(ctx, 'S', 502, 116, K.T, { size: 17 });
        rows(ctx, [
          ['α(v_{1}, .., v_{n}) := τ(S^{-1}v_{1}, .., S^{-1}v_{n})  is a nonzero element of V^{(n)}_{alt}', C.GREY_A, 14.5],
          ['τ_{S⁻¹TS}(w_{1}, .., w_{n}) = α_{T}(Sw_{1}, .., Sw_{n}) = (det T)τ(w_{1}, .., w_{n})', K.T, 14.5],
          ['so det(S^{-1}TS) = det T', K.hi, 15.5]], 480, 402, { lh: 26 });
      });
      // ---- step 1: det T = det M(T); over C, the product of the eigenvalues
      fade(ctx, W(p, 1), () => {
        head(ctx, 'S : F^{n} → V sends e_{k} to the basis vector e_{k}', lx, 72, K.T);
        const Pf = plane({ x: 50, y: 110, w: 170, h: 170, xr: [-0.3, 1.6], yr: [-0.3, 1.6] });
        const Pg = plane({ x: 280, y: 110, w: 170, h: 170, xr: [-0.3, 1.6], yr: [-0.3, 1.6], grid: false });
        Pf.draw(ctx);
        pv(ctx, Pf, [1, 0], K.v); pv(ctx, Pf, [0, 1], K.v);
        pl(ctx, Pf, [1, 0], 'e_{1}', K.v, 0, 14); pl(ctx, Pf, [0, 1], 'e_{2}', K.v, -14, 0);
        pd(ctx, Pg, [0, 0], C.GREY_A, 4);
        pv(ctx, Pg, [1.2, 0.3], K.w); pv(ctx, Pg, [0.4, 1.2], K.w);
        pl(ctx, Pg, [1.2, 0.3], 'basis of V', K.w, -6, 18, { size: 14 });
        bow(ctx, 215, 140, 300, 140, K.T, { bend: -20 }); mt(ctx, 'S', 258, 116, K.T, { size: 16 });
        rows(ctx, [
          ['S^{-1}TS has matrix M(T, (e_{1}, .., e_{n}))', C.GREY_A, 14.5],
          ['det T = det(S^{-1}TS) = det M(T)', K.hi, 15.5],
          ['for every basis of V', C.GREY_B, 14, 'sans']], lx, 326, { lh: 32 });
        head(ctx, 'over C: an upper-triangular basis (8.37)', rx, 72, K.e);
        mt(ctx, 'M(T) =', 600, 160, K.T, { align: 'right' });
        matrix(ctx, 608, 122, [['1', '2', '-1'], ['0', '1', '3'], ['0', '0', '3']], { cw: 44, ch: 26, size: 15,
          bg: (r, c) => (r === c ? K.e : null), color: (r, c) => (r === c ? K.e : r > c ? C.GREY_C : C.WHITE) });
        rows(ctx, [
          ['λ_{1} = 1 appears d_{1} = 2 times, λ_{2} = 3 once', K.e, 14.5],
          ['det T = 1 · 1 · 3 = λ_{1}^{2} λ_{2} = 3', K.hi, 15.5]], rx, 236, { lh: 30 });
        const Pz = plane({ x: 560, y: 300, w: 300, h: 140, xr: [-0.6, 4], yr: [-1, 1], ylab: 'Im', xlab: 'Re' });
        Pz.draw(ctx);
        pd(ctx, Pz, [1, 0], K.e, 6); ring(ctx, Pz.X(1) - 11, Pz.Y(0) - 11, 22, 22, K.e);
        pd(ctx, Pz, [3, 0], K.e, 6);
        pl(ctx, Pz, [1, 0], '1 (twice)', K.e, 0, -24, { size: 14 }); pl(ctx, Pz, [3, 0], '3', K.e, 0, -18, { size: 14 });
      });
      // ---- step 2: columns and rows span the same area
      fade(ctx, W(p, 2), () => {
        head(ctx, 'columns of A and rows of A: same signed area', lx, 72);
        PA.draw(ctx);
        const c1 = [2, 0.5], c2 = [1, 1.5], r1 = [2, 1], r2 = [0.5, 1.5];
        para(ctx, PA, c1, c2, K.v, { fa: 0.16 }); pv(ctx, PA, c1, K.v); pv(ctx, PA, c2, K.v);
        para(ctx, PA, r1, r2, K.w, { fa: 0.12, dash: [6, 4] }); pv(ctx, PA, r1, K.w, { dash: [6, 4] }); pv(ctx, PA, r2, K.w, { dash: [6, 4] });
        pl(ctx, PA, c1, 'column (2, 0.5)', K.v, 8, 14, { align: 'left', size: 14 });
        pl(ctx, PA, c2, 'column (1, 1.5)', K.v, 10, 12, { align: 'left', size: 14 });
        pl(ctx, PA, r1, 'row (2, 1)', K.w, 10, -4, { align: 'left', size: 14 });
        pl(ctx, PA, r2, 'row (0.5, 1.5)', K.w, -10, -10, { align: 'right', size: 14 });
        mt(ctx, 'A =', 98, 136, K.T, { align: 'right' });
        matrix(ctx, 106, 112, [['2', '1'], ['0.5', '1.5']], { cw: 40, ch: 24, size: 14.5 });
        mt(ctx, 'det A = det A^{t} = 2.5', lx, 440, K.hi, { size: 15.5 });
        head(ctx, 'β(v_{1}, .., v_{n}) = det([v_{1} .. v_{n}]^{t})', rx, 72, K.f);
        mt(ctx, '[v  v] =', 600, 136, C.GREY_A, { align: 'right' });
        matrix(ctx, 608, 112, [['1', '1'], ['2', '2']], { cw: 36, ch: 24, size: 14.5, bg: (r, c) => (c === 0 ? K.v : K.v) });
        mt(ctx, 'transpose', 735, 136, C.GREY_B, { size: 14, font: 'sans' });
        matrix(ctx, 790, 112, [['1', '2'], ['1', '2']], { cw: 36, ch: 24, size: 14.5, bg: r => (r === 0 ? K.bad : K.bad) });
        rows(ctx, [
          ['two equal v_{k}: two equal rows, not invertible', C.GREY_B, 14, 'sans'],
          ['so β(.., v, .., v, ..) = 0: β is alternating', K.f, 15],
          ['β is n-linear, and β(e_{1}, .., e_{n}) = det I = 1', K.f, 15],
          ['dim (F^{n})^{(n)}_{alt} = 1  ⇒  β = det', K.hi, 15.5],
          ['det A^{t} = β(columns of A) = det A', K.hi, 15.5]], rx, 214, { lh: 40 });
      });
      // ---- step 3: dual and adjoint
      fade(ctx, W(p, 3), () => {
        head(ctx, 'matrices of T, T′ and T^{*}', lx, 72, K.T);
        const ms = [['M(T)', [['1 + i', '2'], ['i', '3']], '3 + i', K.T],
          ['M(T′) = M(T)^{t}', [['1 + i', 'i'], ['2', '3']], '3 + i', K.f],
          ['M(T^{*}) = conj(M(T))^{t}', [['1 - i', '-i'], ['2', '3']], '3 - i', K.e]];
        ms.forEach(([nm, M, d, c], i) => {
          const y = 108 + i * 118;
          mt(ctx, nm, 52, y + 26, c, { align: 'left', size: 14.5 });
          matrix(ctx, 262, y + 2, M, { cw: 54, ch: 24, size: 14.5 });
          mt(ctx, 'det = ' + d, 262, y + 78, c, { align: 'left', size: 15 });
        });
        head(ctx, 'det T′ = det T,  det T^{*} = conj(det T)', rx, 72, K.hi);
        PC.draw(ctx);
        tx(ctx, 'Re', PC.X(4.0) - 4, PC.Y(0) + 14, { size: 13, color: C.GREY_B, align: 'right' });
        tx(ctx, 'Im', PC.X(0) + 8, PC.Y(1.8) + 6, { size: 13, color: C.GREY_B, align: 'left' });
        vec(ctx, PC.X(0), PC.Y(0), PC.X(3), PC.Y(1), K.T, { width: 2.6 });
        vec(ctx, PC.X(0), PC.Y(0), PC.X(3), PC.Y(-1), K.e, { width: 2.6 });
        ps(ctx, PC, [3, 1], [3, -1], C.GREY_C, { dash: [4, 4], width: 1.3 });
        pl(ctx, PC, [3, 1], '3 + i', K.T, 10, -8, { align: 'left' });
        pl(ctx, PC, [3, -1], '3 - i', K.e, 10, 8, { align: 'left' });
        rows(ctx, [
          ['det M(T) = (1 + i)·3 - i·2', K.T, 14.5],
          ['= 3 + i', K.T, 14.5],
          ['the conjugate is the mirror', C.GREY_B, 13.5, 'sans'],
          ['image in the real axis', C.GREY_B, 13.5, 'sans']], 590, 150, { lh: 32 });
        mt(ctx, 'complex plane', PC.X(1.7), 386, C.GREY_C, { size: 13, font: 'sans' });
        sans(ctx, 'M(T^{*}): orthonormal bases', 590, 290, C.GREY_B, { size: 13.5 });
      });
      // ---- step 4: row operations and the cost of elimination
      fade(ctx, W(p, 4), () => {
        head(ctx, 'row 2 + c · row 1 is a shear: area kept', lx, 72, K.s);
        PS.draw(ctx);
        const r1 = [2, 1], r2 = [0.5, 1.5], r2b = [0, 1.25];
        para(ctx, PS, r1, r2, K.w, { fa: 0.08, dash: [5, 4] }); pv(ctx, PS, r2, K.w, { dash: [5, 4], width: 2 });
        para(ctx, PS, r1, r2b, K.hi, { fa: 0.18 }); pv(ctx, PS, r1, K.w); pv(ctx, PS, r2b, K.hi);
        vec(ctx, PS.X(0.5) - 2, PS.Y(1.5), PS.X(0) + 6, PS.Y(1.25) - 2, K.s, { width: 1.8, head: 8 });
        pl(ctx, PS, r1, 'row 1 = (2, 1)', K.w, 10, 8, { align: 'left', size: 14 });
        pl(ctx, PS, r2, 'row 2 = (0.5, 1.5)', K.w, 8, -10, { align: 'left', size: 14 });
        pl(ctx, PS, r2b, '(0, 1.25)', K.hi, -10, -4, { align: 'right', size: 14 });
        rows(ctx, [
          ['row 2 - 0.25 · row 1 = (0, 1.25)', K.hi, 14.5],
          ['upper-triangular: det = 2 · 1.25 = 2.5, unchanged', K.s, 14.5]], lx, 420, { lh: 26 });
        head(ctx, 'a swap reverses orientation', rx, 72, K.f);
        [[PO, r1, r2, '+2.5', K.w], [PO2, r2, r1, '-2.5', K.f]].forEach(([P, a, b, d, c]) => {
          para(ctx, P, a, b, c, { fa: 0.14 }); pv(ctx, P, a, c, { width: 2.2 }); pv(ctx, P, b, c, { width: 2.2 });
          pl(ctx, P, a, '1', c, 8, 6, { size: 13.5 }); pl(ctx, P, b, '2', c, -4, -10, { size: 13.5 });
          orient(ctx, P, a, b, K.hi, 26);
          mt(ctx, 'det = ' + d, P.X(1.2), P.Y(-0.3) + 8, c, { size: 14.5 });
        });
        // cost bars: log10 of n! against n^3
        sans(ctx, 'operations, log scale (powers of 10)', rx, 290, C.GREY_A, { size: 13.5 });
        const data = [[5, 2.08, 2.10], [10, 6.56, 3], [20, 18.39, 3.9], [100, 157.97, 6]], x0 = 560, ku = 300 / 160;
        data.forEach(([n, a, b], i) => {
          const y = 310 + i * 38;
          mt(ctx, 'n = ' + n, x0 - 8, y + 12, C.GREY_A, { align: 'right', size: 13.5 });
          box(ctx, x0, y, a * ku, 12, K.bad, { fa: 0.5 });
          box(ctx, x0, y + 14, b * ku, 12, K.s, { fa: 0.7 });
        });
        mt(ctx, 'n! ≈ 10^{158}', x0 + 158 * ku - 4, 310 + 3 * 38 - 12, K.bad, { size: 14, align: 'right' });
        mt(ctx, 'n^{3} = 10^{6}', x0 + 20, 310 + 3 * 38 + 20, K.s, { size: 14, align: 'left' });
      });
    }, { st: 0 });
    const n = F.note(s, "Instead pull τ ∈ W^{(n)}_{alt} to α(v_{1}, …, v_{n}) = τ(S^{−1}v_{1}, …, S^{−1}v_{n}), a nonzero form in V^{(n)}_{alt}.");
    s.step("9.52 Why det(S<sup>−1</sup> T S) = det T needs care when S : W → V (W ≠ V): det S is not defined, so multiplicativity cannot be used.", t => {
      F.say(t, n, "Instead pull τ ∈ W^{(n)}_{alt} to α(v_{1}, …, v_{n}) = τ(S^{−1}v_{1}, …, S^{−1}v_{n}), a nonzero form in V^{(n)}_{alt}.");
    });
    s.step("9.53-9.55 Mapping standard basis of F<sup>n</sup> to any basis e<sub>1</sub>, …, e<sub>n</sub> of V via S : F<sup>n</sup> → V proves det T = det M(T, (e<sub>1</sub>, …, e<sub>n</sub>)).", t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, "Over F = C, pick upper-triangular basis (8.37) where each eig λ_{k} appears d_{k} times: det T = λ_{1}^{d1} … λ_{m}^{dm}.");
    });
    s.step("9.56(a) Proof of det A<sup>t</sup> = det A without permutation-inverse combinatorics:", t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, "(v_{1}, …, v_{n}) ↦ det([v_{1} … v_{n}]^{t}) is n-linear on F^{n} and vanishes when two v_{k} agree (two equal rows), so it equals det.");
    });
    s.step("9.56(b-c) Immediate corollaries: M(T′) = M(T)<sup>t</sup> (3.132) ⇒ det T′ = det T; M(T<sup>∗</sup>) = conj(M(T))<sup>t</sup> in ONBs ⇒ det T<sup>∗</sup> = conj(det T).", t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, "Both column maps and row maps are alternating n-linear forms on F^{n}.");
    });
    s.step("9.57 Adding c · (row j) to (row k) leaves det A unchanged; swapping two rows negates det A.", t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, "Numerical Gaussian elimination reduces A to upper-triangular in O(n^{3}) ops, far fewer than the n! terms of 9.46.");
    });
    s.done();
  })();
  // ---------------------------------------------------------------- Scene 3: 9.58-9.65
  (function () {
    const ID = "s-unitary-sv-volume-and-real-ch-958-965";
    if (!document.getElementById(ID)) return;
    const s = new Scene('#' + ID);
    title(s, '9.58-9.65: |det T| = s_{1} .. s_{n} is the volume factor, and q(z) = det(zI - T) works over R and C');
    // T = U diag(2, 0.75) V^t with V = rotation by atan(3/4), U = rotation by atan(4/3).
    const T = [[1.32, 0.24], [1.01, 1.32]], Sr = [[0.8, -0.6], [0.6, 0.8]], Pp = [[1.46, 0.72], [0.72, 1.04]];
    const v1 = [0.8, 0.6], v2 = [-0.6, 0.8], Tv1 = [1.2, 1.6], Tv2 = [-0.6, 0.45];
    const PU = plane({ x: 44, y: 110, w: 200, h: 200, xr: [-1.1, 1.6], yr: [-0.6, 1.7] });
    const PP = plane({ x: 256, y: 110, w: 200, h: 200, xr: [-1.7, 1.7], yr: [-1.6, 1.6] });
    const PT = plane({ x: 510, y: 96, w: 400, h: 300, xr: [-2.4, 2.4], yr: [-1.9, 1.9] });
    const PL2 = plane({ x: 50, y: 96, w: 400, h: 310, xr: [-2.3, 2.3], yr: [-0.7, 2.6] });
    const P3 = view3(700, 330, 92);
    const PQ = plane({ x: 520, y: 96, w: 380, h: 320, xr: [-0.3, 3.7], yr: [-5, 4.5], equal: false });
    const PA = plane({ x: 50, y: 96, w: 400, h: 330, xr: [-2.6, 3.4], yr: [-2.4, 2.6] });
    const PZ = plane({ x: 560, y: 96, w: 320, h: 200, xr: [-1, 3], yr: [-1.8, 1.8] });
    const q = z => (z - 1) * (z - 1) * (z - 3);
    function graphQ(ctx, o = {}) {
      PQ.draw(ctx);
      for (const v of [-4, -2, 2, 4]) mt(ctx, String(v), PQ.X(0) - 6, PQ.Y(v), C.GREY_C, { size: 13, align: 'right' });
      for (const v of [1, 2, 3]) mt(ctx, String(v), PQ.X(v), PQ.Y(0) + 14, C.GREY_C, { size: 13 });
      ctx.save(); ctx.strokeStyle = K.p; ctx.lineWidth = 2.8; ctx.beginPath();
      for (let i = 0; i <= 160; i++) { const z = -0.3 + 4 * i / 160, y = Math.max(-5, Math.min(4.5, q(z))); i ? ctx.lineTo(PQ.X(z), PQ.Y(y)) : ctx.moveTo(PQ.X(z), PQ.Y(y)); }
      ctx.stroke(); ctx.restore();
      pd(ctx, PQ, [1, 0], K.e, 6); pd(ctx, PQ, [3, 0], K.e, 6);
      pl(ctx, PQ, [1, 0], 'double zero 1', K.e, 0, -18, { size: 14 });
      pl(ctx, PQ, [3.4, 4.2], 'q(z) = (z - 1)^{2}(z - 3)', K.p, 0, 0, { size: 14.5, align: 'right' });
      if (o.q0) { pd(ctx, PQ, [0, -3], K.hi, 6); pl(ctx, PQ, [0, -3], 'q(0) = -3 = (-1)^{3} det T', K.hi, 12, 0, { align: 'left', size: 14 }); }
    }
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- step 0: unitary, positive, general
      fade(ctx, W(p, 0), () => {
        head(ctx, 'unitary S and positive P', lx, 72);
        PU.draw(ctx);
        para(ctx, PU, [1, 0], [0, 1], K.v, { fa: 0.1, dash: [4, 4] });
        para(ctx, PU, [0.8, 0.6], [-0.6, 0.8], K.w, { fa: 0.2 });
        pv(ctx, PU, [0.8, 0.6], K.w, { width: 2.2 }); pv(ctx, PU, [-0.6, 0.8], K.w, { width: 2.2 });
        mt(ctx, 'S rotates: area 1 → 1', PU.X(0.25), 330, K.w, { size: 14 });
        mt(ctx, '|det S|^{2} = det(S^{*}S) = 1', PU.X(0.25), 356, K.w, { size: 14 });
        PP.draw(ctx);
        ellipse(ctx, PP, null, [0, 0], 1, K.v, { fa: 0.06, dash: [4, 4] });
        ellipse(ctx, PP, Pp, [0, 0], 1, K.s, { fa: 0.18 });
        pv(ctx, PP, [1.6, 1.2], K.e, { width: 2.2 }); pv(ctx, PP, [-0.3, 0.4], K.e, { width: 2.2 });
        pl(ctx, PP, [1.6, 1.2], '2', K.e, -4, -12, { size: 14 }); pl(ctx, PP, [-0.3, 0.4], '0.5', K.e, -16, -8, { size: 14 });
        mt(ctx, 'eigenvalues 2, 0.5 ≥ 0', PP.X(0), 330, K.s, { size: 14 });
        mt(ctx, 'det P = 2 · 0.5 = 1 ≥ 0', PP.X(0), 356, K.s, { size: 14 });
        rows(ctx, [['S = [[0.8, -0.6], [0.6, 0.8]]', C.GREY_B, 14], ['P = [[1.46, 0.72], [0.72, 1.04]]', C.GREY_B, 14]], lx, 404, { lh: 26 });
        head(ctx, 'general T: the unit circle goes to an ellipse', rx, 72);
        PT.draw(ctx);
        ellipse(ctx, PT, null, [0, 0], 1, K.v, { fa: 0.1 });
        ellipse(ctx, PT, T, [0, 0], 1, K.w, { fa: 0.14 });
        pv(ctx, PT, v1, K.v); pv(ctx, PT, v2, K.v);
        pv(ctx, PT, Tv1, K.e, { width: 3 }); pv(ctx, PT, Tv2, K.e, { width: 3 });
        pl(ctx, PT, Tv1, 'Tv_{1} = s_{1}u_{1}, s_{1} = 2', K.e, 8, -6, { align: 'left', size: 14 });
        pl(ctx, PT, Tv2, 's_{2} = 0.75', K.e, -14, 22, { align: 'right', size: 14 });
        pl(ctx, PT, v1, 'v_{1}', K.v, 12, 10, { size: 14 }); pl(ctx, PT, v2, 'v_{2}', K.v, -12, 12, { size: 14 });
        rows(ctx, [['T = [[1.32, 0.24], [1.01, 1.32]],  det T = 1.5', K.T, 14.5],
          ['|det T|^{2} = det(T^{*}T) = s_{1}^{2}s_{2}^{2}:  1.5 = 2 · 0.75', K.hi, 14.5]], rx, 420, { lh: 28 });
      });
      // ---- step 1: volume scaling in R^2 and R^3
      fade(ctx, W(p, 1), () => {
        head(ctx, 'R^{2}: every region is scaled by |det T| = 1.5', lx, 72);
        PL2.draw(ctx);
        para(ctx, PL2, [1, 0], [0, 1], K.v, { fa: 0.22 });
        para(ctx, PL2, [1.32, 1.01], [0.24, 1.32], K.w, { fa: 0.16 });
        ellipse(ctx, PL2, null, [-1.4, 1.4], 0.4, K.v, { fa: 0.22 });
        ellipse(ctx, PL2, T, [-1.4, 1.4], 0.4, K.w, { fa: 0.14 });
        mt(ctx, '1', PL2.X(0.5), PL2.Y(0.5), K.v, { size: 14 });
        pl(ctx, PL2, [1.56, 2.33], 'area 1.5', K.w, 8, 0, { align: 'left', size: 14 });
        pl(ctx, PL2, [-1.4, 1.4], '0.16π', K.v, 0, 0, { size: 13.5 });
        pl(ctx, PL2, [-1.51, 0.43], '0.24π', K.w, 0, 0, { size: 13.5 });
        sans(ctx, 'disk of radius 0.4: area 0.16π → 1.5 · 0.16π = 0.24π', lx, 416, K.w, { size: 13.5 });
        mt(ctx, 'volume T(Ω) = |det T| volume Ω', lx, 446, K.hi, { size: 15.5 });
        head(ctx, 'R^{3}: unit cube → parallelepiped', rx, 72);
        const a = [1.5, 0, 0], b = [0.5, 1, 0], c = [0.3, 0.4, 1.2];
        ppd(ctx, P3, [1, 0, 0], [0, 1, 0], [0, 0, 1], K.v, { fa: 0.06, dash: [4, 4] });
        ppd(ctx, P3, a, b, c, K.w, { fa: 0.08 });
        [a, b, c].forEach((u, i) => { vec(ctx, ...P3(0, 0, 0), ...P3(...u), K.w, { width: 2.6 }); });
        tx(ctx, 'Te_{1}', ...P3(1.5, -0.15, -0.2), { size: 14, color: K.w });
        tx(ctx, 'Te_{2}', ...[P3(0.5, 1.2, 0)[0], P3(0.5, 1.2, 0)[1] + 12], { size: 14, color: K.w });
        tx(ctx, 'Te_{3}', ...[P3(0.3, 0.4, 1.3)[0] - 22, P3(0.3, 0.4, 1.3)[1]], { size: 14, color: K.w });
        rows(ctx, [['M(T) = [[1.5, 0.5, 0.3], [0, 1, 0.4], [0, 0, 1.2]]', K.T, 14],
          ['volume 1 → 1.5 · 1 · 1.2 = 1.8 = |det T|', K.hi, 15]], rx, 418, { lh: 28 });
      });
      // ---- step 2: zI - T over C
      fade(ctx, W(p, 2), () => {
        head(ctx, 'upper-triangular basis: z - λ_{k} on the diagonal', lx, 72, K.e);
        mt(ctx, 'M(T) =', 156, 136, K.T, { align: 'right' });
        matrix(ctx, 164, 100, [['1', '2', '-1'], ['0', '1', '3'], ['0', '0', '3']], { cw: 42, ch: 24, size: 14.5, color: (r, c) => (r === c ? K.e : C.WHITE) });
        mt(ctx, 'zI - T =', 136, 248, K.T, { align: 'right' });
        matrix(ctx, 144, 210, [['z - 1', '-2', '1'], ['0', 'z - 1', '-3'], ['0', '0', 'z - 3']], { cw: 66, ch: 26, size: 14.5,
          bg: (r, c) => (r === c ? K.e : null), color: (r, c) => (r === c ? K.p : r > c ? C.GREY_C : C.WHITE) });
        rows(ctx, [['det(zI - T) = (z - 1)(z - 1)(z - 3)', K.p, 15],
          ['= (z - λ_{1})^{2}(z - λ_{2})^{1}:  d_{1} = 2, d_{2} = 1', K.e, 14.5],
          ['so q(z) := det(zI - T) needs no eigenvalues', C.GREY_B, 14, 'sans'],
          ['and makes sense over R too', C.GREY_B, 14, 'sans']], lx, 336, { lh: 30 });
        head(ctx, 'the characteristic polynomial', rx, 72, K.p);
        graphQ(ctx);
      });
      // ---- step 3: Cayley-Hamilton over R
      fade(ctx, W(p, 3), () => {
        head(ctx, 'A = [[1, -2], [1, 1]]: q(A)v = A^{2}v - 2Av + 3v = 0', lx, 72, K.T);
        PA.draw(ctx);
        const v = [1, 0], A2v = [-1, 2], m2Av = [-2, -2], v3 = [3, 0];
        pv(ctx, PA, v, K.v, { width: 3 }); pl(ctx, PA, v, 'v', K.v, -2, 14);
        pv(ctx, PA, [1, 1], K.w, { width: 1.8, dash: [4, 4] }); pl(ctx, PA, [1, 1], 'Av', K.w, 10, -6, { size: 14 });
        pv(ctx, PA, A2v, K.p, { width: 3 });
        pv(ctx, PA, [-3, 0], K.p, { from: A2v, width: 3 });
        pv(ctx, PA, [0, 0], K.p, { from: [-3, 0], width: 3 });
        pl(ctx, PA, A2v, 'A^{2}v = (-1, 2)', K.p, 0, -14, { size: 14 });
        pl(ctx, PA, [-2.2, 1.0], '-2Av', K.p, -14, 0, { size: 14 });
        pl(ctx, PA, [-1.5, 0], '+3v', K.p, 0, 16, { size: 14 });
        dot(ctx, PA.X(0), PA.Y(0), K.hi, 6);
        pl(ctx, PA, [0, 0], 'back to 0', K.hi, -10, -18, { size: 14, align: 'right' });
        mt(ctx, 'q(z) = z^{2} - 2z + 3 has no real zero', lx, 440, K.p, { size: 14.5 });
        head(ctx, 'the zeros live in C', rx, 72, K.e);
        PZ.draw(ctx);
        tx(ctx, 'Re', PZ.X(3) - 4, PZ.Y(0) + 14, { size: 13, color: C.GREY_B, align: 'right' });
        pd(ctx, PZ, [1, Math.SQRT2], K.e, 6); pd(ctx, PZ, [1, -Math.SQRT2], K.e, 6);
        pl(ctx, PZ, [1, Math.SQRT2], '1 + i√2', K.e, 12, 0, { align: 'left', size: 14 });
        pl(ctx, PZ, [1, -Math.SQRT2], '1 - i√2', K.e, 12, 0, { align: 'left', size: 14 });
        rows(ctx, [['view A as S on C^{2}: q(S) = 0 (8.29)', C.GREY_A, 14.5],
          ['A^{2} - 2A + 3I = [[-1, -4], [2, -1]] - [[2, -4], [2, 2]] + 3I', K.T, 14],
          ['= 0, so q(T) = 0 on the real space V', K.hi, 15]], rx, 344, { lh: 32 });
      });
      // ---- step 4: the coefficients
      fade(ctx, W(p, 4), () => {
        head(ctx, 'reading coefficients from det(zI - T)', lx, 72, K.p);
        rows(ctx, [['q(z) = z^{3} - 5z^{2} + 7z - 3', K.p, 16],
          ['tr T = 1 + 1 + 3 = 5', K.e, 15], ['det T = 1 · 1 · 3 = 3', K.s, 15]], lx, 112, { lh: 30 });
        sans(ctx, 'z^{n-1} comes only from the diagonal term', lx, 222, C.GREY_A, { size: 14 });
        mt(ctx, '(z - A_{1,1})(z - A_{2,2})(z - A_{3,3})', lx, 250, K.hi, { size: 15 });
        sans(ctx, 'any other permutation misses two diagonal entries', lx, 278, C.GREY_B, { size: 13.5 });
        rows(ctx, [['coefficient of z^{n-1}:  -(A_{1,1} + .. + A_{n,n}) = -tr T', K.e, 14.5],
          ['constant:  q(0) = det(-T) = (-1)^{n} det T', K.s, 14.5],
          ['2 x 2 example: z^{2} - 2z + 3,  tr A = 2,  det A = 3', K.T, 14]], lx, 326, { lh: 36 });
        head(ctx, 'q(0) = -3 on the graph', rx, 72, K.hi);
        graphQ(ctx, { q0: true });
      });
    }, { st: 0 });
    const n = F.note(s, "General T ∈ L(V): |det T|^{2} = det(T^{∗}) det T = det(T^{∗} T) = s_{1}^{2} … s_{n}^{2}, so |det T| = s_{1} … s_{n}.");
    s.step("9.58-9.60 Unitary S: 1 = det(S<sup>∗</sup> S) = |det S|<sup>2</sup> ⇒ |det S| = 1; positive T: ONB eigenvalues ≥ 0 give det T ≥ 0.", t => {
      F.say(t, n, "General T ∈ L(V): |det T|^{2} = det(T^{∗}) det T = det(T^{∗} T) = s_{1}^{2} … s_{n}^{2}, so |det T| = s_{1} … s_{n}.");
    });
    s.step("9.61 Combining Theorem 7.111 (volume T(Ω) = (s<sub>1</sub> … s<sub>n</sub>) volume(Ω)) with |det T| = s<sub>1</sub> … s<sub>n</sub> from the previous step:", t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, "For every T ∈ L(R^{n}) and Ω ≤ R^{n}, volume T(Ω) = |det T| (volume Ω).");
    });
    s.step("9.62-9.63 Over C, upper-triangular basis (8.37) puts z − λ<sub>k</sub> on diagonal of zI − T exactly d<sub>k</sub> times, so det(zI − T) = prod (z − λ<sub>k</sub>)<sup>d<sub>k</sub></sup>.", t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, "Defining characteristic polynomial q(z) = det(zI − T) works uniformly over both R and C.");
    });
    s.step("9.64 Extending Cayley-Hamilton q(T) = 0 from C (8.29) to F = R:", t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, "Fix real basis of V so A = M(T) in R^{n,n}, view A as operator S on C^{n}: q(S) = 0 by 8.29, so q(A) = 0 and q(T) = 0.");
    });
    s.step("9.65 Top and constant terms of q(z) = det(zI − T):", t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, "q(0) = det(−T) = (−1)^{n} det T, and in 9.46 only the identity permutation reaches z^{n−1}, with coefficient −tr T.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 9.66
  (function () {
    const ID = "s-hadamard-via-qr-966";
    if (!document.getElementById(ID)) return;
    const s = new Scene('#' + ID);
    title(s, "9.66: Hadamard's inequality |det A| ≤ ||v_{1}|| .. ||v_{n}||: a parallelepiped is at most the box of its edges");
    // A = QR with q_1 = (0.6, 0.8), q_2 = (-0.8, 0.6), R = [[3, 1.5], [0, 2]]: v_1 = (1.8, 2.4), v_2 = (-0.7, 2.4).
    const q1 = [0.6, 0.8], q2 = [-0.8, 0.6], v1 = [1.8, 2.4], v2 = [-0.7, 2.4];
    const sc = (a, t) => [a[0] * t, a[1] * t], ad = (a, b) => [a[0] + b[0], a[1] + b[1]];
    const PH = plane({ x: 50, y: 92, w: 400, h: 330, xr: [-2.4, 2.6], yr: [-0.4, 5.0] });
    const PS = plane({ x: 540, y: 96, w: 160, h: 150, xr: [-0.6, 2.4], yr: [-0.3, 2.6] });
    const PB = plane({ x: 80, y: 90, w: 340, h: 318, xr: [-1.8, 1.8], yr: [-1.5, 2.2] });
    const P3 = view3(640, 360, 120);
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- left, steps 0-3: the parallelogram of v_1, v_2
      fade(ctx, R(p, 0, 3), () => {
        PH.draw(ctx);
        // the Q frame
        fade(ctx, G(p, 1), () => {
          ps(ctx, PH, sc(q1, -0.4), sc(q1, 4.4), K.T, { dash: [6, 5], width: 1.3 });
          ps(ctx, PH, sc(q2, -0.4), sc(q2, 2.9), K.T, { dash: [6, 5], width: 1.3 });
          pv(ctx, PH, q1, K.T, { width: 3 }); pv(ctx, PH, q2, K.T, { width: 3 });
          fade(ctx, 1 - W(p, 2), () => { pl(ctx, PH, q1, 'q_{1}', K.T, 14, 6, { size: 14 }); pl(ctx, PH, q2, 'q_{2}', K.T, -2, 16, { size: 14 }); });
        });
        // the box of edge lengths (step 3)
        fade(ctx, W(p, 3), () => {
          para(ctx, PH, v1, sc(q2, 2.5), K.hi, { fa: 0.1, dash: [7, 5], width: 2 });
          pl(ctx, PH, [-1.5, 3.5], 'box: 3 · 2.5 = 7.5', K.hi, 0, 0, { size: 14 });
        });
        // the rectangle R_11 x R_22 (step 1)
        fade(ctx, W(p, 1), () => {
          para(ctx, PH, v1, sc(q2, 2), K.e, { fa: 0.2, width: 2 });
          pl(ctx, PH, ad(sc(q1, 1.5), sc(q2, 1)), '3 · 2 = 6', K.e, 0, 0, { size: 15 });
        });
        para(ctx, PH, v1, v2, K.v, { fa: 0.18 });
        pv(ctx, PH, v1, K.v, { width: 3 }); pv(ctx, PH, v2, K.v, { width: 3 });
        pl(ctx, PH, v1, 'v_{1} = (1.8, 2.4)', K.v, 10, 8, { align: 'left', size: 14 });
        pl(ctx, PH, v2, 'v_{2} = (-0.7, 2.4)', K.v, -8, 4, { align: 'right', size: 14 });
        fade(ctx, W(p, 0), () => mt(ctx, '|det A| = 6', PH.X(0.55), PH.Y(2.9), K.v, { size: 15 }));
        // the right triangle (step 2)
        fade(ctx, W(p, 2), () => {
          const f = sc(q1, 1.5);
          pv(ctx, PH, f, K.s, { width: 3.4 });
          pv(ctx, PH, v2, K.e, { from: f, width: 3.4 });
          pl(ctx, PH, sc(q1, 0.75), '1.5', K.s, 14, 4, { size: 14.5 });
          pl(ctx, PH, [0.34, 2.12], 'R_{2,2} = 2', K.e, 4, 0, { align: 'left', size: 14.5 });
          pl(ctx, PH, sc(v2, 0.5), '2.5', K.v, -16, 0, { size: 14.5 });
        });
        const cap = [['A = QR: q_{1}, q_{2} orthonormal, R upper-triangular', C.GREY_A],
          ['in the frame q_{1}, q_{2} the area is base · height', K.e],
          ['v_{2} = 1.5q_{1} + 2q_{2}: the height is a leg', K.e],
          ['orthogonal edges give the largest area', K.hi]];
        const st = Math.round(p.st);
        if (st <= 3) mt(ctx, cap[st][0], lx, 448, cap[st][1], { size: 14 });
      });
      // ---- right, step 0
      fade(ctx, W(p, 0), () => {
        head(ctx, 'A = [v_{1} v_{2}] = [[1.8, -0.7], [2.4, 2.4]]', rx, 72, K.v);
        rows(ctx, [['det A = 1.8 · 2.4 - (-0.7)(2.4) = 6', K.v, 15],
          ['||v_{1}|| ||v_{2}|| = 3 · 2.5 = 7.5', K.s, 15]], rx, 106, { lh: 28 });
        PS.draw(ctx);
        ps(ctx, PS, [0, 0], [2.0, 1.5], K.bad, { width: 4 });
        pv(ctx, PS, [1.2, 0.9], K.bad, { width: 2.4 }); pv(ctx, PS, [2.0, 1.5], K.bad, { width: 2 });
        sans(ctx, 'not invertible: flat,', 800, 186, K.bad, { size: 13.5 });
        sans(ctx, '|det A| = 0 ≤ anything', 800, 208, K.bad, { size: 13.5 });
        rows(ctx, [['invertible: factor A = QR (7.58)', C.GREY_A, 14.5, 'sans'],
          ['Q = [[0.6, -0.8], [0.8, 0.6]] (unitary)', K.T, 14.5],
          ['R = [[3, 1.5], [0, 2]], R_{k,k} > 0', K.e, 14.5]], rx, 300, { lh: 32 });
        sans(ctx, 'columns of Q: q_{1} = (0.6, 0.8), q_{2} = (-0.8, 0.6)', rx, 412, C.GREY_B, { size: 13.5 });
      });
      // ---- right, step 1
      fade(ctx, W(p, 1), () => {
        head(ctx, '|det A| = |det Q| |det R|', rx, 72, K.T);
        mt(ctx, 'R =', 640, 150, K.e, { align: 'right' });
        matrix(ctx, 648, 124, [['3', '1.5'], ['0', '2']], { cw: 44, ch: 26, size: 15, bg: (r, c) => (r === c ? K.e : null) });
        rows(ctx, [['|det Q| = 1  (9.58, Q is unitary)', K.T, 14.5],
          ['det R = R_{1,1}R_{2,2} = 3 · 2  (9.48)', K.e, 14.5],
          ['|det A| = 1 · 6 = 6', K.hi, 16]], rx, 236, { lh: 36 });
        sans(ctx, 'the pink rectangle has the same area as the parallelogram', rx, 380, C.GREY_B, { size: 13.5 });
      });
      // ---- right, step 2
      fade(ctx, W(p, 2), () => {
        head(ctx, 'a diagonal entry is at most its column norm', rx, 72, K.e);
        mt(ctx, 'R =', 640, 150, K.e, { align: 'right' });
        matrix(ctx, 648, 124, [['3', '1.5'], ['0', '2']], { cw: 44, ch: 26, size: 15, bg: (r, c) => (c === 1 ? (r === 1 ? K.e : K.s) : null) });
        rows(ctx, [['R_{2,2} = 2 ≤ √(1.5^{2} + 2^{2}) = 2.5', K.e, 15],
          ['||R_{.,2}|| = ||QR_{.,2}|| = ||v_{2}|| = 2.5', K.v, 15],
          ['R_{1,1} = 3 = ||v_{1}||', K.v, 15],
          ['|det A| = 3 · 2 ≤ 3 · 2.5 = ||v_{1}|| ||v_{2}||', K.hi, 15.5]], rx, 236, { lh: 38 });
      });
      // ---- right, step 3: the same in R^3
      fade(ctx, W(p, 3), () => {
        head(ctx, 'R^{3}: volume ≤ product of edge lengths', rx, 72, K.hi);
        const a = [1.2, 0, 0], b = [0.5, 1, 0], c = [0.3, 0.4, 1];
        ppd(ctx, P3, [1.2, 0, 0], [0, 1.118, 0], [0, 0, 1.118], K.hi, { fa: 0.04, dash: [5, 4] });
        ppd(ctx, P3, a, b, c, K.v, { fa: 0.1 });
        [a, b, c].forEach(u => vec(ctx, ...P3(0, 0, 0), ...P3(...u), K.v, { width: 2.6 }));
        rows(ctx, [['columns (1.2, 0, 0), (0.5, 1, 0), (0.3, 0.4, 1)', K.v, 14],
          ['volume = |det A| = 1.2', K.v, 14.5],
          ['box: 1.2 · 1.118 · 1.118 = 1.5', K.hi, 14.5],
          ['equal only when the columns are orthogonal', C.GREY_B, 13.5, 'sans']], rx, 106, { lh: 26 });
      });
      // ---- step 4: entries bounded by c = 1
      fade(ctx, W(p, 4), () => {
        head(ctx, 'n = 2, |A_{j,k}| ≤ 1: columns lie in the square', lx, 72, K.s);
        PB.draw(ctx);
        ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 1.8; ctx.strokeRect(PB.X(-1), PB.Y(1), PB.X(1) - PB.X(-1), PB.Y(-1) - PB.Y(1)); ctx.restore();
        ellipse(ctx, PB, null, [0, 0], Math.SQRT2, K.s, { fa: 0.04, dash: [6, 4] });
        para(ctx, PB, [1, 1], [-1, 1], K.hi, { fa: 0.2 });
        pv(ctx, PB, [1, 1], K.v, { width: 3 }); pv(ctx, PB, [-1, 1], K.v, { width: 3 });
        pl(ctx, PB, [1, 1], '(1, 1)', K.v, 12, -8, { align: 'left', size: 14 });
        pl(ctx, PB, [-1, 1], '(-1, 1)', K.v, -12, -8, { align: 'right', size: 14 });
        pl(ctx, PB, [0, 1.45], 'area 2', K.hi, 0, 0, { size: 14.5 });
        mt(ctx, 'each column: ||v_{k}|| ≤ c√n = √2 (dashed circle)', lx, 424, K.s, { size: 14 });
        mt(ctx, '|det A| = 2 = c^{n} n^{n/2}: the bound is reached', lx, 448, K.hi, { size: 14.5 });
        head(ctx, 'n = 100, c = 1: orders of magnitude', rx, 72);
        const x0 = 540, ku = 340 / 160;
        [['n! c^{n} (count the terms)', 157.97, K.bad], ['c^{n} n^{n/2} (Hadamard)', 100, K.s]].forEach(([nm, v, c], i) => {
          const y = 130 + i * 80;
          box(ctx, x0, y, v * ku, 26, c, { fa: 0.45, stroke: true });
          sans(ctx, nm, x0, y - 14, c, { size: 13.5, align: 'left' });
          mt(ctx, '10^{' + (i ? '100' : '158') + '}', x0 + v * ku + 8, y + 13, c, { size: 14.5, align: 'left' });
        });
        rows(ctx, [['100! ≈ 9.3 · 10^{157}', K.bad, 14.5], ['100^{50} = 10^{100}', K.s, 14.5],
          ['58 orders of magnitude better', K.hi, 15],
          ['Walsh-Hadamard H_{4}: |det H_{4}| = 16 = 4^{2}', C.GREY_A, 14]], rx, 330, { lh: 32 });
      });
    }, { st: 0 });
    const n = F.note(s, "Apply QR Factorization (7.58): A = QR with Q unitary and R upper-triangular with positive diagonal entries.");
    s.step("9.66 If A ∈ F<sup>n,n</sup> is not invertible, |det A| = 0 ≤ Π<sub>k=1</sub><sup>n</sup> ‖v<sub>k</sub>‖ trivially; so assume A is invertible with columns v<sub>1</sub>, …, v<sub>n</sub>.", t => {
      F.say(t, n, "Apply QR Factorization (7.58): A = QR with Q unitary and R upper-triangular with positive diagonal entries.");
    });
    s.step("9.66 Use multiplicativity (9.49b), |det Q| = 1 (9.58), and upper-triangular determinant (9.48):", t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, "|det A| = |det Q| |det R| = 1 · (R_{1,1} … R_{n,n}) = Π_{k=1}^{n} R_{k,k}.");
    });
    s.step("9.66 Compare R<sub>k,k</sub> &gt; 0 against the Euclidean norm of the k-th column R<sub>.,k</sub> of R, then note v<sub>k</sub> = Q R<sub>.,k</sub> has the same norm since Q is unitary.", t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, "R_{k,k} = √(R_{k,k}^{2}) ≤ √(Σ_{j=1}^{k} |R_{j,k}|^{2}) = ‖R_{.,k}‖ = ‖v_{k}‖.");
    });
    s.step("Book p. 365 & Ex 9C.18 Geometric meaning on R<sup>n</sup>: |det A| is the volume of the parallelepiped spanned by v<sub>1</sub>, …, v<sub>n</sub>.", t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, "Equality holds iff R_{k,k} = ‖R_{.,k}‖ for all k ⇔ R is diagonal ⇔ v_{1}, …, v_{n} are orthogonal (A invertible).");
    });
    s.step("Ex 9C.20 Entrywise bound |A<sub>j,k</sub>| ≤ c ⇒ ‖v<sub>k</sub>‖ ≤ c √(n) ⇒ |det A| ≤ c<sup>n</sup> n<sup>n/2</sup>:", t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, "At c = 1, n = 100, improves 100! ~ 10^{158} by 58 orders of magnitude to 100^{50} = 10^{100}.");
    });
    s.done();
  })();
  // ---------------------------------------------------------------- Scene 5: 9.67
  (function () {
    const ID = "s-vandermonde-via-newton-map-967";
    if (!document.getElementById(ID)) return;
    const s = new Scene('#' + ID);
    title(s, '9.67: the Vandermonde determinant for β = (-1, 1, 2) through evaluation and Newton polynomials');
    const bs = [-1, 1, 2], cols = [C.GREY_A, K.p, K.f];
    const PG = plane({ x: 56, y: 92, w: 390, h: 320, xr: [-1.7, 2.7], yr: [-1.6, 4.6], equal: false });
    const mono = [z => 1, z => z, z => z * z], newt = [z => 1, z => z + 1, z => (z + 1) * (z - 1)];
    const Am = [['1', '-1', '1'], ['1', '1', '1'], ['1', '2', '4']];
    const Bm = [['1', '1', '-1'], ['0', '1', '0'], ['0', '0', '1']];
    const Cm = [['1', '0', '0'], ['1', '2', '0'], ['1', '3', '3']];
    function curves(ctx, fs, o = {}) {
      ctx.save(); ctx.beginPath(); ctx.rect(PG.x, PG.y, PG.w, PG.h); ctx.clip();
      fs.forEach((f, i) => {
        ctx.strokeStyle = cols[i]; ctx.lineWidth = 2.6; ctx.beginPath();
        for (let j = 0; j <= 120; j++) { const z = -1.7 + 4.4 * j / 120; j ? ctx.lineTo(PG.X(z), PG.Y(f(z))) : ctx.moveTo(PG.X(z), PG.Y(f(z))); }
        ctx.stroke();
      });
      ctx.restore();
      fs.forEach((f, i) => bs.forEach((b, j) => {
        const val = f(b);
        if (o.zeros && val === 0 && i > 0) ring(ctx, PG.X(b) - 10, PG.Y(0) - 10, 20, 20, K.bad, { width: 2.4 });
        pd(ctx, PG, [b, val], cols[i], 5);
      }));
    }
    function frame(ctx, labs) {
      PG.draw(ctx);
      bs.forEach((b, j) => {
        ps(ctx, PG, [b, -1.6], [b, 4.6], K.s, { dash: [4, 5], width: 1.2 });
        mt(ctx, 'β_{' + (j + 1) + '} = ' + b, PG.X(b), 432, K.s, { size: 14 });
      });
      for (const v of [-1, 1, 2, 3, 4]) mt(ctx, String(v), PG.X(0) - 6, PG.Y(v) - 8, C.GREY_C, { size: 13, align: 'right' });
      labs.forEach((l, i) => mt(ctx, l, 66, 108 + i * 24, cols[i], { size: 14.5, align: 'left' }));
    }
    const colorCols = (r, c) => cols[c];
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      const st = Math.round(p.st);
      // ---- left: the graphs
      fade(ctx, W(p, 0), () => { frame(ctx, ['1', 'z', 'z^{2}']); curves(ctx, mono); });
      fade(ctx, R(p, 1, 4), () => {
        frame(ctx, ['T(1) = 1', 'T(z) = z + 1', 'T(z^{2}) = (z + 1)(z - 1)']);
        curves(ctx, newt, { zeros: p.st > 2.5 });
        fade(ctx, W(p, 3), () => {
          sans(ctx, 'ringed: a Newton factor z - β_{i} vanishes at β_{i}', lx, 456, K.bad, { size: 13.5 });
        });
        fade(ctx, W(p, 4), () => {
          [[-1, 1, '2'], [-1, 2, '3'], [1, 2, '1']].forEach(([a, b, d], i) => {
            const yy = PG.Y(-0.95) + i * 15;
            vec(ctx, PG.X(a), yy, PG.X(b), yy, K.s, { width: 2, head: 8 });
            mt(ctx, d, PG.X(a) - 8, yy, K.s, { size: 13.5, align: 'right' });
          });
          sans(ctx, 'gaps β_{k} - β_{j}: 2, 3, 1', lx, 456, K.s, { size: 13.5 });
        });
      });
      // ---- right
      fade(ctx, W(p, 0), () => {
        head(ctx, 'S p = (p(β_{1}), p(β_{2}), p(β_{3}))', rx, 72, K.T);
        mt(ctx, 'A = M(S) =', 646, 160, K.T, { align: 'right' });
        matrix(ctx, 654, 118, Am, { cw: 50, ch: 28, size: 15.5, color: colorCols });
        rows(ctx, [['column k: z^{k-1} evaluated at β_{1}, β_{2}, β_{3}', C.GREY_A, 14, 'sans'],
          ['A_{j,k} = β_{j}^{k-1}', K.hi, 15.5],
          ['the dots on the left are the entries', C.GREY_B, 13.5, 'sans']], rx, 250, { lh: 34 });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, 'T sends z^{k} to the Newton polynomial', rx, 72, K.T);
        mt(ctx, 'B = M(T) =', 646, 160, K.T, { align: 'right' });
        matrix(ctx, 654, 118, Bm, { cw: 50, ch: 28, size: 15.5, color: colorCols, bg: (r, c) => (r === c ? K.s : null) });
        rows(ctx, [['z + 1 = 1 · 1 + 1 · z', K.p, 15],
          ['z^{2} - 1 = -1 · 1 + 0 · z + 1 · z^{2}', K.f, 15],
          ['leading coefficient 1: unit upper-triangular', C.GREY_B, 14, 'sans'],
          ['det B = 1 · 1 · 1 = 1', K.hi, 16]], rx, 244, { lh: 36 });
      });
      fade(ctx, R(p, 2, 4), () => {
        head(ctx, st === 4 ? 'multiply the diagonal' : 'C = M(ST) = AB', rx, 72, K.T);
        matrix(ctx, 506, 112, Am, { cw: 36, ch: 26, size: 14.5, color: colorCols });
        matrix(ctx, 642, 112, Bm, { cw: 36, ch: 26, size: 14.5 });
        mt(ctx, '·', 628, 151, C.GREY_A, { size: 18 }); mt(ctx, '=', 768, 151, C.GREY_A, { size: 18 });
        matrix(ctx, 786, 112, Cm, { cw: 36, ch: 26, size: 14.5, color: colorCols,
          bg: (r, c) => (st >= 3 && r < c ? K.bad : st === 4 && r === c ? K.hi : null) });
        fade(ctx, W(p, 2), () => rows(ctx, [['column 2: z + 1 at -1, 1, 2 gives 0, 2, 3', K.p, 14.5],
          ['column 3: z^{2} - 1 at -1, 1, 2 gives 0, 0, 3', K.f, 14.5],
          ['det C = (det A)(det B) = det A', K.hi, 15.5]], rx, 236, { lh: 38 }));
        fade(ctx, W(p, 3), () => rows(ctx, [['row i ≤ k: (β_{i} - β_{1})..(β_{i} - β_{k}) has the factor 0', K.bad, 14.5],
          ['C_{1,2} = β_{1} + 1 = 0', K.bad, 14.5],
          ['C_{1,3} = C_{2,3} = 0: (z + 1)(z - 1) is 0 at -1 and 1', K.bad, 14.5],
          ['C is lower-triangular', K.hi, 15.5]], rx, 236, { lh: 38 }));
        fade(ctx, W(p, 4), () => rows(ctx, [['det A = det C = det C^{t} = 1 · 2 · 3 = 6', K.hi, 15.5],
          ['(β_{2} - β_{1})(β_{3} - β_{1})(β_{3} - β_{2})', K.s, 15],
          ['= 2 · 3 · 1 = 6', K.s, 15],
          ['distinct β_{k} ⇔ every factor ≠ 0 ⇔ A invertible', C.GREY_B, 13.5, 'sans']], rx, 236, { lh: 38 }));
      });
    }, { st: 0 });
    const n = F.note(s, "In standard bases (1, z, …, z^{n−1}) and (e_{1}, …, e_{n}), M(S) is the Vandermonde matrix A with A_{j,k} = β_{j}^{k−1}.");
    s.step("9.67 Define S : P<sub>n−1</sub>(F) → F<sup>n</sup> by Sp = (p(β<sub>1</sub>), …, p(β<sub>n</sub>)):", t => {
      F.say(t, n, "In standard bases (1, z, …, z^{n−1}) and (e_{1}, …, e_{n}), M(S) is the Vandermonde matrix A with A_{j,k} = β_{j}^{k−1}.");
    });
    s.step("9.67 Define Newton-polynomial operator T : P<sub>n−1</sub>(F) → P<sub>n−1</sub>(F) by T(1) = 1 and T(z<sup>k</sup>) = (z − β<sub>1</sub>) … (z − β<sub>k</sub>) for k = 1, …, n − 1.", t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, "Since T(z^{k}) = z^{k} + (lower degree), B = M(T) is upper-triangular with all diagonal entries 1, so det B = 1.");
    });
    s.step("9.67 Compose ST : P<sub>n−1</sub>(F) → F<sup>n</sup> so C = M(ST) = A B (3.81), giving det C = (det A)(det B) = det A.", t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, "Column k + 1 of C evaluates (z − β_{1})…(z − β_{k}) at z = β_{1}, …, β_{n}.");
    });
    s.step("9.67 For every row i ≤ k, (β<sub>i</sub> − β<sub>1</sub>)…(β<sub>i</sub> − β<sub>k</sub>) contains the factor (β<sub>i</sub> − β<sub>i</sub>) = 0.", t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, "Thus C is lower-triangular (C^{t} is upper-triangular) with (k + 1)-st diagonal entry (β_{k+1} − β_{1})…(β_{k+1} − β_{k}).");
    });
    s.step("9.67 Applying det C = det(C<sup>t</sup>) (9.56a) and 9.48 multiplies the diagonal entries immediately.", t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, "det A = det C = Π_{1 ≤ j < k ≤ n} (β_{k} − β_{j}) (invertible ⇔ the β_{k} are distinct).");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 6: 9.68-9.76
  (function () {
    const ID = "s-basis-free-tensor-product-968-976";
    if (!document.getElementById(ID)) return;
    const s = new Scene('#' + ID);
    title(s, "9.68-9.76: V ⊗ W = B(V′, W′), where v ⊗ w eats a pair of functionals: (v ⊗ w)(φ, τ) = φ(v)τ(w)");
    const vW = (ctx, x, y, vals, color, o = {}) => slots(ctx, x, y, vals, Object.assign({ cw: 34, ch: 28, size: 14.5, color, textColor: color }, o));
    function grid(ctx, x, y, m, n, o = {}) {
      const cw = o.cw ?? 56, ch = o.ch ?? 36;
      for (let j = 0; j < m; j++) for (let k = 0; k < n; k++) {
        const c = o.color ? o.color(j, k) : K.U;
        box(ctx, x + k * cw, y + j * ch, cw - 4, ch - 4, c, { fa: o.fa ? o.fa(j, k) : 0.16, stroke: true, width: 1.4 });
        if (o.text) mt(ctx, o.text(j, k), x + k * cw + cw / 2 - 2, y + j * ch + ch / 2 - 1, o.tcol ? o.tcol(j, k) : C.WHITE, { size: o.size ?? 14 });
      }
    }
    const L = F.layer(s, (ctx, p) => {
      panels(ctx, p, [3]);
      // ---- step 0
      fade(ctx, W(p, 0), () => {
        head(ctx, 'dim V = 2, dim W = 3', lx, 72);
        F.blob(ctx, 140, 160, 80, 56, K.v); F.blob(ctx, 360, 160, 92, 56, K.w);
        mt(ctx, 'V', 76, 112, K.v, { size: 16 }); mt(ctx, 'W', 290, 112, K.w, { size: 16 });
        mt(ctx, 'e_{1}, e_{2}', 140, 160, K.v); mt(ctx, 'f_{1}, f_{2}, f_{3}', 360, 160, K.w);
        sans(ctx, 'V × W: dim 2 + 3 = 5', lx, 248, C.GREY_A);
        slots(ctx, 135, 262, ['', ''], { cw: 40, ch: 28, color: K.v, fill: K.v });
        slots(ctx, 227, 262, ['', '', ''], { cw: 40, ch: 28, color: K.w, fill: K.w });
        sans(ctx, 'a product space needs dim 2 · 3 = 6', lx, 330, K.U);
        grid(ctx, 166, 346, 2, 3, { cw: 40, ch: 34, text: (j, k) => '', fa: () => 0.22 });
        sans(ctx, 'B(V, W), L(V, W), F^{2,3}: all of dimension 6', lx, 440, C.GREY_B, { size: 13.5 });
        head(ctx, 'basis-free: V ⊗ W := B(V′, W′)', rx, 72, K.U);
        rows(ctx, [['v = (1, 2) ∈ V', K.v, 15], ['w = (1, -1, 2) ∈ W', K.w, 15],
          ['φ = 3x_{1} + x_{2} ∈ V′', K.f, 15], ['τ = y_{2} + y_{3} ∈ W′', K.f, 15]], 600, 112, { lh: 30, align: 'left' });
        rows(ctx, [['φ(v) = 3 + 2 = 5', K.f, 15], ['τ(w) = -1 + 2 = 1', K.f, 15]], 790, 142, { lh: 30 });
        mt(ctx, '(v ⊗ w)(φ, τ) = φ(v)τ(w) = 5 · 1 = 5', rx, 262, K.hi, { size: 16 });
        rows(ctx, [['bilinear in (φ, τ): an element of B(V′, W′)', C.GREY_A, 14, 'sans'],
          ['no basis was chosen anywhere', K.s, 14, 'sans'],
          ['B(V, W) would need an inner product or a basis', C.GREY_B, 13.5, 'sans'],
          ['to turn a pair (v, w) into a functional', C.GREY_B, 13.5, 'sans']], rx, 312, { lh: 30 });
      });
      // ---- step 1
      fade(ctx, W(p, 1), () => {
        head(ctx, '(v_{1} + v_{2}) ⊗ w = v_{1} ⊗ w + v_{2} ⊗ w', lx, 72, K.U);
        rows(ctx, [['v_{1} = (1, 0), v_{2} = (1, 2), w = (1, -1, 2)', C.GREY_A, 14.5]], lx, 104);
        const mats = [[[['1', '-1', '2'], ['0', '0', '0']], 'v_{1} ⊗ w'], [[['1', '-1', '2'], ['2', '-2', '4']], 'v_{2} ⊗ w'], [[['2', '-2', '4'], ['2', '-2', '4']], '(v_{1} + v_{2}) ⊗ w']];
        mats.forEach(([M, nm], i) => {
          const x = 70 + i * 0, y = 140 + i * 96;
          mt(ctx, nm, 150, y + 26, i === 2 ? K.hi : K.U, { align: 'right', size: 14.5 });
          matrix(ctx, 168, y + 4, M, { cw: 42, ch: 22, size: 14, color: () => (i === 2 ? K.hi : C.WHITE) });
          if (i < 2) mt(ctx, i === 0 ? '+' : '=', 231, y + 74, C.GREY_A, { size: 18 });
        });
        sans(ctx, 'entry (j, k) is the product v_{j}w_{k}', lx, 440, C.GREY_B, { size: 13.5 });
        head(ctx, 'why: φ is linear', rx, 72, K.f);
        rows(ctx, [['((v_{1} + v_{2}) ⊗ w)(φ, τ) = φ(v_{1} + v_{2})τ(w)', C.GREY_A, 14.5],
          ['= φ(v_{1})τ(w) + φ(v_{2})τ(w)', C.GREY_A, 14.5],
          ['= (v_{1} ⊗ w + v_{2} ⊗ w)(φ, τ)', K.hi, 15]], rx, 116, { lh: 32 });
        sans(ctx, 'dim V′ = 2, dim W′ = 3, so dim B(V′, W′) = 2 · 3', rx, 252, K.s, { size: 14 });
        grid(ctx, 626, 276, 2, 3, { cw: 56, ch: 40, text: (j, k) => 'a_{' + (j + 1) + (k + 1) + '}' });
        mt(ctx, 'dim(V ⊗ W) = 6', rx, 380, K.s, { size: 16 });
      });
      // ---- step 2
      fade(ctx, W(p, 2), () => {
        head(ctx, 'test a zero combination on (φ_{M}, τ_{N})', lx, 72, K.f);
        rows(ctx, [['φ_{M}(e_{j}) = δ_{j,M},  τ_{N}(f_{k}) = δ_{k,N}', K.f, 14.5],
          ['(e_{j} ⊗ f_{k})(φ_{M}, τ_{N}) = δ_{j,M} δ_{k,N}', K.U, 14.5]], lx, 108, { lh: 28 });
        grid(ctx, 150, 178, 2, 3, { cw: 66, ch: 52, text: (j, k) => 'a_{' + (j + 1) + (k + 1) + '}',
          color: (j, k) => (j === 1 && k === 2 ? K.hi : K.U), fa: (j, k) => (j === 1 && k === 2 ? 0.35 : 0.08),
          tcol: (j, k) => (j === 1 && k === 2 ? K.hi : C.GREY_C) });
        sans(ctx, 'at (φ_{2}, τ_{3}) every other cell gets the factor 0', lx, 316, C.GREY_B, { size: 13.5 });
        mt(ctx, '0 = Σ a_{j,k}(e_{j} ⊗ f_{k})(φ_{2}, τ_{3}) = a_{2,3}', lx, 360, K.hi, { size: 15 });
        sans(ctx, 'every a_{M,N} = 0: the list is independent', lx, 420, K.s, { size: 14 });
        head(ctx, 'the dual basis does the picking', rx, 72);
        mt(ctx, 'φ_{M}(e_{j})', 600, 110, K.f, { size: 14.5 });
        matrix(ctx, 560, 126, [['1', '0'], ['0', '1']], { cw: 40, ch: 28, size: 15, bg: (r, c) => (r === c ? K.f : null) });
        mt(ctx, 'τ_{N}(f_{k})', 800, 110, K.f, { size: 14.5 });
        matrix(ctx, 740, 126, [['1', '0', '0'], ['0', '1', '0'], ['0', '0', '1']], { cw: 40, ch: 28, size: 15, bg: (r, c) => (r === c ? K.f : null) });
        rows(ctx, [['works for any independent e_{1}, .., e_{m}', C.GREY_A, 14, 'sans'],
          ['and f_{1}, .., f_{n}: extend to bases,', C.GREY_A, 14, 'sans'],
          ['then take the dual bases', C.GREY_A, 14, 'sans']], rx, 300, { lh: 28 });
      });
      // ---- step 3
      fade(ctx, W(p, 3), () => {
        head(ctx, 'mn = 6 independent tensors in a 6-dimensional space', 480, 72, K.U);
        for (let j = 0; j < 2; j++) for (let k = 0; k < 3; k++) {
          const x = 92 + k * 290, y = 120 + j * 170;
          const M = [0, 1].map(r => [0, 1, 2].map(c => (r === j && c === k ? '1' : '0')));
          matrix(ctx, x + 40, y + 28, M, { cw: 36, ch: 26, size: 14.5, bg: (r, c) => (r === j && c === k ? K.U : null), color: (r, c) => (r === j && c === k ? K.hi : C.GREY_C) });
          mt(ctx, 'e_{' + (j + 1) + '} ⊗ f_{' + (k + 1) + '}', x + 94, y + 8, K.U, { size: 15 });
        }
        mt(ctx, 'by 2.38 the list e_{j} ⊗ f_{k} is a basis of V ⊗ W', 480, 430, K.hi, { size: 15.5 });
      });
      // ---- step 4: pure tensors are rank 1
      fade(ctx, W(p, 4), () => {
        head(ctx, 'F^{2} ⊗ F^{2}: v ⊗ w is the matrix [v_{j}w_{k}]', lx, 72, K.U);
        mt(ctx, '(1, 2) ⊗ (3, 1) =', 200, 124, K.U, { align: 'right', size: 14.5 });
        matrix(ctx, 210, 100, [['3', '1'], ['6', '2']], { cw: 40, ch: 24, size: 14.5 });
        const Pr = plane({ x: 70, y: 166, w: 360, h: 230, xr: [-0.6, 6.6], yr: [-0.5, 2.6] });
        Pr.draw(ctx);
        pv(ctx, Pr, [6, 2], K.U, { width: 3 }); pv(ctx, Pr, [3, 1], K.hi, { width: 3 });
        pl(ctx, Pr, [3, 1], 'row 1 = (3, 1)', K.hi, 6, 20, { size: 14 });
        pl(ctx, Pr, [6, 2], 'row 2 = (6, 2)', K.U, -8, -14, { align: 'right', size: 14 });
        mt(ctx, 'rows parallel: rank 1, det = 3·2 - 1·6 = 0', lx, 436, K.bad, { size: 14.5 });
        head(ctx, 'e_{1} ⊗ f_{1} + e_{2} ⊗ f_{2} = I', rx, 72, K.hi);
        matrix(ctx, 670, 100, [['1', '0'], ['0', '1']], { cw: 40, ch: 24, size: 14.5, bg: (r, c) => (r === c ? K.hi : null) });
        const Pi = plane({ x: 560, y: 166, w: 300, h: 230, xr: [-0.5, 1.6], yr: [-0.5, 1.6] });
        Pi.draw(ctx);
        para(ctx, Pi, [1, 0], [0, 1], K.hi, { fa: 0.16 });
        pv(ctx, Pi, [1, 0], K.hi, { width: 3 }); pv(ctx, Pi, [0, 1], K.hi, { width: 3 });
        pl(ctx, Pi, [1, 0], 'row 1', K.hi, 0, 16, { size: 14 }); pl(ctx, Pi, [0, 1], 'row 2', K.hi, -26, 0, { size: 14 });
        rows(ctx, [['det I = 1 ≠ 0: rank 2', K.hi, 14.5], ['so it is not of the form v ⊗ w', K.bad, 14.5]], rx, 424, { lh: 24 });
      });
    }, { st: 0 });
    const n = F.note(s, "Yet they give no basis-free way to pair v ∈ V with w ∈ W; the dual version V ⊗ W := B(V′, W′) does.");
    s.step("9.68-9.71 Why not define V ⊗ W as B(V, W) or L(V, W) or F<sup>m,n</sup>? Those spaces have dimension (dim V)(dim W).", t => {
      F.say(t, n, "Yet they give no basis-free way to pair v ∈ V with w ∈ W; the dual version V ⊗ W := B(V′, W′) does.");
    });
    s.step("9.72-9.73 Since dim V′ = dim V and dim W′ = dim W (3.111), 9.70 gives dim(V ⊗ W) = (dim V)(dim W).", t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, "And linearity of φ ∈ V′ and τ ∈ W′ proves (v_{1} + v_{2}) ⊗ w = v_{1} ⊗ w + v_{2} ⊗ w.");
    });
    s.step("9.74(a) If e<sub>1</sub>, …, e<sub>m</sub> ∈ V and f<sub>1</sub>, …, f<sub>n</sub> ∈ W are linearly independent, pick φ<sub>M</sub> ∈ V′, τ<sub>N</sub> ∈ W′ with φ<sub>M</sub>(e<sub>j</sub>) = δ<sub>j,M</sub> and τ<sub>N</sub>(f<sub>k</sub>) = δ<sub>k,N</sub>.", t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, "Evaluating Σ_{j,k} a_{j,k} (e_{j} ⊗ f_{k}) = 0 at (φ_{M}, τ_{N}) isolates a_{M,N} = 0, so the list is independent.");
    });
    s.step("9.74(b) When e<sub>1</sub>, …, e<sub>m</sub> is a basis of V and f<sub>1</sub>, …, f<sub>n</sub> is a basis of W, {e<sub>j</sub> ⊗ f<sub>k</sub>} has length mn = dim(V ⊗ W) and is linearly independent.", t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, "By 2.38, {e_{j} ⊗ f_{k}} is a basis of V ⊗ W.");
    });
    s.step("9.76 & Ex 9D.4-5 On F<sup>m</sup> ⊗ F<sup>n</sup>, v ⊗ w = Σ<sub>j,k</sub> (v<sub>j</sub> w<sub>k</sub>)(e<sub>j</sub> ⊗ f<sub>k</sub>) corresponds to the m × n matrix [v<sub>j</sub> w<sub>k</sub>] of rank at most 1.", t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, "When dim V > 1 & dim W > 1, e_{1} ⊗ f_{1} + e_{2} ⊗ f_{2} (rank 2) is not a pure tensor v ⊗ w.");
    });
    s.done();
  })();
  // ---------------------------------------------------------------- Scene 7: 9.77-9.79
  (function () {
    const ID = "s-universal-property-bilinear-to-linear-977-979";
    if (!document.getElementById(ID)) return;
    const s = new Scene('#' + ID);
    title(s, '9.77-9.79: every bilinear Γ on V × W is a linear map Γ̂ on V ⊗ W, with Γ̂(v ⊗ w) = Γ(v, w)');
    // The running example: Γ(v, w) = v_1 w_2 - v_2 w_1 on F^2 x F^2, v = (1, 2), w = (3, 1).
    const PA = plane({ x: 520, y: 124, w: 380, h: 266, xr: [-0.6, 4.4], yr: [-0.4, 3.3] });
    const node = (ctx, str, x, y, color, a = 1) => fade(ctx, a, () => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.fillStyle = '#0b0d12';
      ctx.beginPath(); ctx.ellipse(x, y, 62, 24, 0, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); ctx.restore();
      tx(ctx, str, x, y, { size: 16, color, font: 'serif' });
    });
    const L = F.layer(s, (ctx, p) => {
      LP(ctx); RP(ctx);
      // ---- left: the triangle V x W -> V (x) W -> U, emphasised per step
      const aT = [0.6, 1, 0.6, 1, 1][Math.round(p.st)], aH = 0.25 + 0.75 * G(p, 2);
      head(ctx, 'the universal property', lx, 72);
      fade(ctx, aT, () => { vec(ctx, 130, 176, 130, 312, K.U, { width: 2.6 }); mt(ctx, '⊗', 112, 244, K.U, { size: 18, font: 'serif' }); });
      vec(ctx, 188, 160, 330, 226, K.T, { width: 2.6 }); mt(ctx, 'Γ', 262, 176, K.T, { size: 18 });
      fade(ctx, aH, () => {
        vec(ctx, 188, 330, 330, 264, W(p, 4) > 0.5 ? K.T : K.hi, { width: 2.6, dash: p.st < 1.5 ? [7, 5] : [] });
        mt(ctx, W(p, 4) > 0.5 ? 'T' : 'Γ̂', 262, 318, W(p, 4) > 0.5 ? K.T : K.hi, { size: 18, font: 'serif' });
      });
      node(ctx, 'V × W', 130, 150, K.v); node(ctx, 'V ⊗ W', 130, 340, K.U); node(ctx, 'U', 380, 245, K.w);
      fade(ctx, W(p, 1), () => mt(ctx, '?', 248, 286, K.bad, { size: 22 }));
      const capL = [['Γ is linear in each slot separately', 'Γ(v, w) = v ⊗ w and (S, T) ↦ ST are examples'],
        ['Γ̂(Σ v_{i} ⊗ w_{i}) := Σ Γ(v_{i}, w_{i}) ?', 'the same tensor has many such sums'],
        ['Γ̂(e_{j} ⊗ f_{k}) := Γ(e_{j}, f_{k})', 'a basis needs no consistency check'],
        ['Γ̂ ∘ ⊗ = Γ: the triangle commutes', 'pure tensors span V ⊗ W, so Γ̂ is unique'],
        ['T ↦ T^{#} = T ∘ ⊗ goes back', 'bilinear maps V × W → U  ↔  L(V ⊗ W, U)']];
      const st = Math.round(p.st);
      mt(ctx, capL[st][0], lx, 410, st === 1 ? K.bad : K.hi, { size: 15, font: 'serif' });
      sans(ctx, capL[st][1], lx, 440, C.GREY_B, { size: 13.5 });
      // ---- right
      fade(ctx, W(p, 0), () => {
        head(ctx, 'Γ(v, w) = v_{1}w_{2} - v_{2}w_{1} on F^{2} × F^{2}', rx, 72, K.T);
        sans(ctx, 'fix w: linear in v;  fix v: linear in w', rx, 104, C.GREY_A, { size: 14 });
        PA.draw(ctx);
        para(ctx, PA, [1, 2], [3, 1], K.T, { fa: 0.16 });
        pv(ctx, PA, [1, 2], K.v, { width: 3 }); pv(ctx, PA, [3, 1], K.w, { width: 3 });
        pl(ctx, PA, [1, 2], 'v = (1, 2)', K.v, -6, -14, { size: 14 });
        pl(ctx, PA, [3, 1], 'w = (3, 1)', K.w, 10, 12, { align: 'left', size: 14 });
        mt(ctx, '-5', PA.X(2), PA.Y(1.5), K.T, { size: 16 });
        mt(ctx, 'Γ(v, w) = 1·1 - 2·3 = -5: signed area, v to w turns clockwise', rx, 420, K.T, { size: 14 });
        sans(ctx, 'Γ is the alternating form of Chapter 9 on F^{2}', rx, 448, C.GREY_B, { size: 13.5 });
      });
      fade(ctx, W(p, 1), () => {
        head(ctx, 'one tensor, three ways to write it', rx, 72, K.bad);
        matrix(ctx, 670, 92, [['3', '1'], ['6', '2']], { cw: 40, ch: 24, size: 14.5, color: () => K.U });
        rows(ctx, [['(1, 2) ⊗ (3, 1)', K.U, 15], ['Γ = -5', K.T, 14.5],
          ['(1, 0) ⊗ (3, 1) + (0, 2) ⊗ (3, 1)', K.U, 15], ['Γ terms: 1 + (-6) = -5', K.T, 14.5],
          ['(1, 2) ⊗ (1, 0) + (1, 2) ⊗ (2, 1)', K.U, 15], ['Γ terms: (-2) + (-3) = -5', K.T, 14.5]], rx, 170, { lh: 30 });
        sans(ctx, 'the sums agree here, but a definition by sums needs a proof', rx, 380, K.bad, { size: 13.5 });
        sans(ctx, 'that they always agree', rx, 402, K.bad, { size: 13.5 });
      });
      fade(ctx, W(p, 2), () => {
        head(ctx, 'choose bases, define Γ̂ on e_{j} ⊗ f_{k}', rx, 72, K.hi);
        ['e_{1} ⊗ f_{1}', 'e_{1} ⊗ f_{2}', 'e_{2} ⊗ f_{1}', 'e_{2} ⊗ f_{2}'].forEach((nm, i) => {
          const y = 116 + i * 44;
          mt(ctx, nm, 640, y, K.U, { size: 15, font: 'serif', align: 'right' });
          mt(ctx, '↦  Γ(e_{' + (i < 2 ? 1 : 2) + '}, f_{' + (i % 2 + 1) + '}) = ' + ['0', '1', '-1', '0'][i], 660, y, K.hi, { size: 15, align: 'left' });
        });
        mt(ctx, 'values', 760, 330, C.GREY_B, { size: 14, font: 'sans', align: 'right' });
        matrix(ctx, 772, 304, [['0', '1'], ['-1', '0']], { cw: 40, ch: 26, size: 15, color: () => K.hi });
        sans(ctx, 'a basis of V ⊗ W (9.74), so by 3.4 one linear Γ̂', rx, 420, C.GREY_A, { size: 13.5 });
      });
      fade(ctx, W(p, 3), () => {
        head(ctx, 'check on v ⊗ w for v = (1, 2), w = (3, 1)', rx, 72, K.hi);
        mt(ctx, 'v ⊗ w', 560, 150, K.U, { size: 15, font: 'serif' });
        matrix(ctx, 520, 168, [['3', '1'], ['6', '2']], { cw: 40, ch: 26, size: 15, color: () => K.U });
        mt(ctx, 'values', 720, 150, K.hi, { size: 14, font: 'sans' });
        matrix(ctx, 680, 168, [['0', '1'], ['-1', '0']], { cw: 40, ch: 26, size: 15, color: () => K.hi });
        mt(ctx, 'entrywise', 836, 150, C.GREY_B, { size: 14, font: 'sans' });
        matrix(ctx, 796, 168, [['0', '1'], ['-6', '0']], { cw: 40, ch: 26, size: 15, bg: (r, c) => (r !== c ? K.T : null) });
        rows(ctx, [['Γ̂(v ⊗ w) = Σ a_{j}b_{k} Γ(e_{j}, f_{k})', C.GREY_A, 15],
          ['= 1 - 6 = -5 = Γ(v, w)', K.hi, 16]], rx, 286, { lh: 34 });
        sans(ctx, 'the same number for every sum that represents v ⊗ w', rx, 380, C.GREY_B, { size: 13.5 });
      });
      fade(ctx, W(p, 4), () => {
        head(ctx, 'from a linear T back to a bilinear T^{#}', rx, 72, K.T);
        rows(ctx, [['example: T(X) = X_{1,1} + X_{2,2} on F^{2} ⊗ F^{2}', K.T, 14.5],
          ['T^{#}(v, w) = T(v ⊗ w) = v_{1}w_{1} + v_{2}w_{2}', K.T, 14.5],
          ['T^{#}((1, 2), (3, 1)) = 3 + 2 = 5', K.hi, 15]], rx, 112, { lh: 32 });
        const bx = 520, by = 240;
        box(ctx, bx, by, 160, 70, K.T, { fa: 0.12, stroke: true });
        box(ctx, bx + 220, by, 160, 70, K.U, { fa: 0.12, stroke: true });
        sans(ctx, 'bilinear', bx + 80, by + 24, K.T, { size: 14 }); sans(ctx, 'V × W → U', bx + 80, by + 48, K.T, { size: 14 });
        sans(ctx, 'linear', bx + 300, by + 24, K.U, { size: 14 }); sans(ctx, 'V ⊗ W → U', bx + 300, by + 48, K.U, { size: 14 });
        vec(ctx, bx + 166, by + 24, bx + 214, by + 24, K.hi, { width: 2.2, head: 8 });
        vec(ctx, bx + 214, by + 48, bx + 166, by + 48, K.hi, { width: 2.2, head: 8 });
        rows(ctx, [['Γ ↦ Γ̂ and T ↦ T^{#} are inverse linear maps', K.hi, 14.5],
          ['a canonical isomorphism: no basis in its statement', C.GREY_B, 13.5, 'sans']], rx, 360, { lh: 30 });
      });
    }, { st: 0 });
    const n = F.note(s, "Examples: Γ(v, w) = v ⊗ w into V ⊗ W; operator composition (S, T) ↦ ST from L(V) × L(V) into L(V).");
    s.step("9.77-9.78 Γ : V × W → U is a bilinear map if holding either slot fixed gives a linear map into U.", t => {
      F.say(t, n, "Examples: Γ(v, w) = v ⊗ w into V ⊗ W; operator composition (S, T) ↦ ST from L(V) × L(V) into L(V).");
    });
    s.step("Book p. 376 Crucial Subtlety: why can't we just define Γ̂(sum v<sub>i</sub> ⊗ w<sub>i</sub>) = sum Γ(v<sub>i</sub>, w<sub>i</sub>)?", t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, "Because expansions in pure tensors are not unique (e.g. (v_{1}+v_{2})(x)w = v_{1}(x)w + v_{2}(x)w), so this needs a proof.");
    });
    s.step("9.79(a) Clean proof via Theorem 9.74(b) + Linear Map Lemma (3.4): choose bases e<sub>1</sub>, …, e<sub>m</sub> of V and f<sub>1</sub>, …, f<sub>n</sub> of W.", t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, "Define unique linear map Γ̂ : V ⊗ W → U on the tensor basis by Γ̂(e_{j} ⊗ f_{k}) = Γ(e_{j}, f_{k}).");
    });
    s.step("9.79(a) Check on arbitrary v = sum a<sub>j</sub> e<sub>j</sub>, w = sum b<sub>k</sub> f<sub>k</sub>: Γ̂(v ⊗ w) = Σ<sub>j,k</sub> a<sub>j</sub> b<sub>k</sub> Γ(e<sub>j</sub>, f<sub>k</sub>) = Γ(v, w).", t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, "And because pure tensors span V ⊗ W, Γ̂ is unique (and therefore independent of the chosen bases).");
    });
    s.step("9.79(b) Conversely, any linear map T : V ⊗ W → U induces a unique bilinear map T^#(v, w) = T(v ⊗ w).", t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, "Establishing a canonical isomorphism between Bilinear(V × W, U) and L(V ⊗ W, U).");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 8: 9.80-9.83
  (function () {
    const ID = "s-tensor-inner-product-and-onb-980-983";
    if (!document.getElementById(ID)) return;
    const s = new Scene('#' + ID);
    title(s, '9.80-9.83: ⟨v ⊗ w, u ⊗ x⟩ = ⟨v, u⟩⟨w, x⟩, so ||v ⊗ w|| = ||v|| ||w|| and ONBs tensor to ONBs');
    const PV = plane({ x: 50, y: 100, w: 400, h: 160, xr: [-1.2, 3.6], yr: [-0.3, 2.4] });
    const PW = plane({ x: 50, y: 290, w: 400, h: 160, xr: [-1.2, 3.6], yr: [-0.3, 1.6] });
    const r2 = Math.SQRT1_2;
    function angle(ctx, P, a, b, color, r) {
      const a0 = Math.atan2(a[1], a[0]), a1 = Math.atan2(b[1], b[0]);
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.8; ctx.beginPath();
      ctx.arc(P.X(0), P.Y(0), r, -Math.max(a0, a1), -Math.min(a0, a1)); ctx.stroke(); ctx.restore();
    }
    const L = F.layer(s, (ctx, p) => {
      panels(ctx, p, []);
      // ---- left, steps 1-3: the two factor spaces
      fade(ctx, R(p, 1, 3), () => {
        const rot = W(p, 3);
        PV.draw(ctx); PW.draw(ctx);
        mt(ctx, 'V', 62, 112, K.v, { size: 16, align: 'left' }); mt(ctx, 'W', 62, 302, K.w, { size: 16, align: 'left' });
        fade(ctx, 1 - rot, () => {
          pv(ctx, PV, [1, 2], K.v, { width: 3 }); pv(ctx, PV, [2, 1], K.v, { width: 2.4, dash: [6, 4] });
          pl(ctx, PV, [1, 2], 'v = (1, 2)', K.v, 10, 0, { align: 'left', size: 14 });
          pl(ctx, PV, [2, 1], 'u = (2, 1)', K.v, 10, 4, { align: 'left', size: 14 });
          pv(ctx, PW, [3, 1], K.w, { width: 3 }); pv(ctx, PW, [1, 1], K.w, { width: 2.4, dash: [6, 4] });
          pl(ctx, PW, [3, 1], 'w = (3, 1)', K.w, -4, -14, { size: 14 });
          pl(ctx, PW, [1, 1], 'x = (1, 1)', K.w, -8, -10, { align: 'right', size: 14 });
          fade(ctx, W(p, 1), () => {
            angle(ctx, PV, [1, 2], [2, 1], K.s, 34); angle(ctx, PW, [3, 1], [1, 1], K.s, 34);
            pl(ctx, PV, [2.9, 0.3], '⟨v, u⟩ = 2 + 2 = 4', K.s, 0, 0, { size: 14.5 });
            pl(ctx, PW, [2.9, 0.28], '⟨w, x⟩ = 3 + 1 = 4', K.s, 0, 0, { size: 14.5 });
          });
          fade(ctx, W(p, 2), () => {
            pl(ctx, PV, [2.9, 0.3], '||v|| = √5', K.s, 0, 0, { size: 14.5 });
            pl(ctx, PW, [2.9, 0.28], '||w|| = √10', K.s, 0, 0, { size: 14.5 });
          });
        });
        fade(ctx, rot, () => {
          pv(ctx, PV, [0.8, 0.6], K.v, { width: 3 }); pv(ctx, PV, [-0.6, 0.8], K.v, { width: 3 });
          pl(ctx, PV, [0.8, 0.6], 'e′_{1} = (0.8, 0.6)', K.v, 10, 4, { align: 'left', size: 14 });
          pl(ctx, PV, [-0.6, 0.8], 'e′_{2} = (-0.6, 0.8)', K.v, -4, -14, { size: 14 });
          pv(ctx, PW, [r2, r2], K.w, { width: 3 }); pv(ctx, PW, [-r2, r2], K.w, { width: 3 });
          pl(ctx, PW, [r2, r2], 'f′_{1} = (1, 1)/√2', K.w, 10, 0, { align: 'left', size: 14 });
          pl(ctx, PW, [-r2, r2], 'f′_{2} = (-1, 1)/√2', K.w, -6, -14, { size: 14 });
        });
      });
      // ---- step 0: declare the tensor basis orthonormal
      fade(ctx, W(p, 0), () => {
        head(ctx, 'declare e_{j} ⊗ f_{k} orthonormal (m = n = 2)', lx, 72, K.U);
        mt(ctx, 'Gram matrix of e_{1} ⊗ f_{1}, e_{1} ⊗ f_{2}, e_{2} ⊗ f_{1}, e_{2} ⊗ f_{2}', lx, 104, C.GREY_A, { size: 14, font: 'serif' });
        const I4 = [0, 1, 2, 3].map(r => [0, 1, 2, 3].map(c => (r === c ? '1' : '0')));
        matrix(ctx, 170, 124, I4, { cw: 40, ch: 30, size: 15, bg: (r, c) => (r === c ? K.s : null), color: (r, c) => (r === c ? K.s : C.GREY_C) });
        rows(ctx, [['coefficients b_{j,k} and c_{j,k} in this basis:', C.GREY_A, 14, 'sans'],
          ['⟨Σ b_{j,k} e_{j} ⊗ f_{k}, Σ c_{j,k} e_{j} ⊗ f_{k}⟩ = Σ b_{j,k} conj(c_{j,k})', K.s, 14]], lx, 292, { lh: 30 });
        sans(ctx, 'an inner product on V ⊗ W, defined on a basis', lx, 400, C.GREY_B, { size: 13.5 });
        sans(ctx, 'so no sum of pure tensors has to be unique', lx, 424, C.GREY_B, { size: 13.5 });
        head(ctx, 'example: entrywise products, then add', rx, 72, K.s);
        matrix(ctx, 540, 120, [['1', '0'], ['2', '-1']], { cw: 40, ch: 28, size: 15, color: () => K.U });
        matrix(ctx, 680, 120, [['3', '1'], ['0', '2']], { cw: 40, ch: 28, size: 15, color: () => K.U });
        matrix(ctx, 820, 120, [['3', '0'], ['0', '-2']], { cw: 40, ch: 28, size: 15, bg: () => K.s });
        mt(ctx, 'b', 580, 104, K.U); mt(ctx, 'c', 720, 104, K.U); mt(ctx, 'b_{j,k}c_{j,k}', 860, 104, K.s);
        mt(ctx, '⟨b, c⟩ = 3 + 0 + 0 - 2 = 1', rx, 230, K.hi, { size: 16 });
        rows(ctx, [['real coefficients here; over C conjugate c', C.GREY_B, 13.5, 'sans'],
          ['this is the Frobenius inner product of the', C.GREY_B, 13.5, 'sans'],
          ['coefficient matrices', C.GREY_B, 13.5, 'sans']], rx, 300, { lh: 26 });
      });
      // ---- right, step 1
      fade(ctx, W(p, 1), () => {
        head(ctx, 'on pure tensors the sum factors', rx, 72, K.s);
        mt(ctx, 'v ⊗ w', 580, 104, K.U, { font: 'serif' }); mt(ctx, 'u ⊗ x', 720, 104, K.U, { font: 'serif' }); mt(ctx, 'product', 860, 104, K.s, { font: 'sans', size: 14 });
        matrix(ctx, 540, 120, [['3', '1'], ['6', '2']], { cw: 40, ch: 28, size: 15, color: () => K.U });
        matrix(ctx, 680, 120, [['2', '2'], ['1', '1']], { cw: 40, ch: 28, size: 15, color: () => K.U });
        matrix(ctx, 820, 120, [['6', '2'], ['6', '2']], { cw: 40, ch: 28, size: 15, bg: () => K.s });
        rows(ctx, [['Σ_{j,k} v_{j}w_{k} u_{j}x_{k} = 6 + 2 + 6 + 2 = 16', K.s, 15],
          ['= (Σ_{j} v_{j}u_{j})(Σ_{k} w_{k}x_{k}) = 4 · 4', K.s, 15],
          ['⟨v ⊗ w, u ⊗ x⟩ = ⟨v, u⟩⟨w, x⟩', K.hi, 16]], rx, 238, { lh: 40 });
      });
      // ---- right, step 2
      fade(ctx, W(p, 2), () => {
        head(ctx, 'u = v, x = w: the norm', rx, 72, K.s);
        mt(ctx, 'squares of v ⊗ w', rx, 104, K.U, { font: 'serif' });
        matrix(ctx, 670, 120, [['9', '1'], ['36', '4']], { cw: 40, ch: 28, size: 15, bg: () => K.s });
        rows(ctx, [['||v ⊗ w||^{2} = 9 + 1 + 36 + 4 = 50', K.s, 15],
          ['||v||^{2} ||w||^{2} = 5 · 10 = 50', K.s, 15],
          ['||v ⊗ w|| = √50 ≈ 7.07 = ||v|| ||w||', K.hi, 16]], rx, 230, { lh: 38 });
        const x0 = 560, ku = 44;
        [['||v||', Math.sqrt(5), K.v], ['||w||', Math.sqrt(10), K.w], ['||v ⊗ w||', Math.sqrt(50), K.hi]].forEach(([nm, v, c], i) => {
          const y = 350 + i * 30;
          box(ctx, x0, y, v * ku, 18, c, { fa: 0.4 });
          mt(ctx, nm, x0 - 8, y + 9, c, { size: 14, align: 'right', font: 'serif' });
          mt(ctx, v.toFixed(2), x0 + v * ku + 8, y + 9, c, { size: 13.5, align: 'left' });
        });
      });
      // ---- right, step 3
      fade(ctx, W(p, 3), () => {
        head(ctx, 'any ONBs: the four tensors e′_{j} ⊗ f′_{k}', rx, 72, K.U);
        const M = [[['0.566', '0.566'], ['0.424', '0.424']], [['-0.566', '0.566'], ['-0.424', '0.424']],
          [['-0.424', '-0.424'], ['0.566', '0.566']], [['0.424', '-0.424'], ['-0.566', '0.566']]];
        M.forEach((m, i) => {
          const x = 530 + (i % 2) * 200, y = 116 + Math.floor(i / 2) * 92;
          mt(ctx, 'e′_{' + (i < 2 ? 1 : 2) + '} ⊗ f′_{' + (i % 2 + 1) + '}', x + 60, y, K.U, { font: 'serif', size: 14.5 });
          matrix(ctx, x, y + 14, m, { cw: 60, ch: 24, size: 13.5 });
        });
        rows(ctx, [['⟨e′_{j} ⊗ f′_{k}, e′_{M} ⊗ f′_{N}⟩ = ⟨e′_{j}, e′_{M}⟩⟨f′_{k}, f′_{N}⟩', C.GREY_A, 14.5],
          ['= δ_{j,M} δ_{k,N}: Gram matrix I_{4}, an ONB', K.hi, 15]], rx, 330, { lh: 34 });
        sans(ctx, 'entries rounded to 3 decimals', rx, 412, C.GREY_C, { size: 13 });
      });
      // ---- step 4: (S (x) T)^* = S^* (x) T^*
      fade(ctx, W(p, 4), () => {
        head(ctx, 'operators: (S ⊗ T)^{*} = S^{*} ⊗ T^{*}', lx, 72, K.T);
        rows(ctx, [['⟨(S ⊗ T)(v ⊗ w), u ⊗ x⟩ = ⟨Sv ⊗ Tw, u ⊗ x⟩', C.GREY_A, 14.5],
          ['= ⟨Sv, u⟩⟨Tw, x⟩', K.T, 15],
          ['= ⟨v, S^{*}u⟩⟨w, T^{*}x⟩', K.f, 15],
          ['= ⟨v ⊗ w, (S^{*} ⊗ T^{*})(u ⊗ x)⟩', K.hi, 15]], lx, 112, { lh: 36 });
        rows(ctx, [['S = [[1, 2], [0, 1]],  T = [[0, 1], [-1, 2]]', C.GREY_A, 14.5],
          ['in an ONB of pure tensors, M(S ⊗ T) has blocks S_{j,k}T', C.GREY_B, 13.5, 'sans'],
          ['and its conjugate transpose is the matrix of S^{*} ⊗ T^{*}', C.GREY_B, 13.5, 'sans']], lx, 300, { lh: 30 });
        const K1 = [['0', '1', '0', '2'], ['-1', '2', '-2', '4'], ['0', '0', '0', '1'], ['0', '0', '-1', '2']];
        const K2 = [['0', '-1', '0', '0'], ['1', '2', '0', '0'], ['0', '-2', '0', '-1'], ['2', '4', '1', '2']];
        const blk = (r, c) => ((r < 2) === (c < 2) ? K.T : K.f);
        head(ctx, 'M(S ⊗ T)', 600, 100, K.T);
        matrix(ctx, 540, 116, K1, { cw: 30, ch: 24, size: 14, bg: blk });
        head(ctx, 'transpose = M(S^{t} ⊗ T^{t})', 800, 100, K.f);
        matrix(ctx, 740, 116, K2, { cw: 30, ch: 24, size: 14, bg: blk });
        sans(ctx, 'blocks: S_{1,1}T = T, S_{1,2}T = 2T, S_{2,1}T = 0, S_{2,2}T = T', rx, 260, C.GREY_A, { size: 13.5 });
        sans(ctx, 'transposed: block (j, k) becomes S_{k,j}T^{t}', rx, 290, C.GREY_A, { size: 13.5 });
        mt(ctx, 'real entries: S^{*} = S^{t}, T^{*} = T^{t}', rx, 340, K.hi, { size: 15 });
      });
    }, { st: 0 });
    const n = F.note(s, "Again, defining on a basis avoids non-uniqueness of pure-tensor sums.");
    s.step("9.80-9.81 Fix ONBs e<sub>1</sub>, …, e<sub>m</sub> of V and f<sub>1</sub>, …, f<sub>n</sub> of W; declare {e<sub>j</sub> ⊗ f<sub>k</sub>} orthonormal via ⟨sum b<sub>j,k</sub> e<sub>j</sub> ⊗ f<sub>k</sub>, sum c<sub>j,k</sub> e<sub>j</sub> ⊗ f<sub>k</sub>⟩ = sum b<sub>j,k</sub> conj(c<sub>j,k</sub>).", t => {
      F.say(t, n, "Again, defining on a basis avoids non-uniqueness of pure-tensor sums.");
    });
    s.step("9.80 Check on pure tensors v = sum v<sub>j</sub> e<sub>j</sub>, u = sum u<sub>j</sub> e<sub>j</sub>, w = sum w<sub>k</sub> f<sub>k</sub>, x = sum x<sub>k</sub> f<sub>k</sub>.", t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, "⟨v ⊗ w, u ⊗ x⟩ = Σ_{j,k} (v_{j} w_{k}) conj(u_{j} x_{k}) = (Σ_{j} v_{j} conj(u_{j}))(Σ_{k} w_{k} conj(x_{k})) = ⟨v, u⟩⟨w, x⟩.");
    });
    s.step("9.80 & 9.82 Since span{v ⊗ w} = V ⊗ W, additivity/conjugate-linearity makes this inner product independent of the chosen ONBs.", t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, "Setting u = v and x = w gives ‖v ⊗ w‖ = √(⟨v,v⟩⟨w,w⟩) = ‖v‖ ‖w‖.");
    });
    s.step("9.83 Now let e′<sub>1</sub>, …, e′<sub>m</sub> and f′<sub>1</sub>, …, f′<sub>n</sub> be any other ONBs of V and W:", t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, "⟨e′_{j} ⊗ f′_{k}, e′_{M} ⊗ f′_{N}⟩ = ⟨e′_{j}, e′_{M}⟩⟨f′_{k}, f′_{N}⟩ = δ_{j,M} δ_{k,N}, so {e′_{j} ⊗ f′_{k}} is an ONB.");
    });
    s.step("Ex 9D.11 Interaction with operators S ∈ L(V), T ∈ L(W):", t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, "⟨(S ⊗ T)(v ⊗ w), u ⊗ x⟩ = ⟨Sv, u⟩⟨Tw, x⟩ = ⟨v, S^{∗} u⟩⟨w, T^{∗} x⟩ = ⟨v ⊗ w, (S^{∗} ⊗ T^{∗})(u ⊗ x)⟩.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 9: 9.84-9.92
  (function () {
    const ID = "s-multifactor-tensors-and-arrays-984-992";
    if (!document.getElementById(ID)) return;
    const s = new Scene('#' + ID);
    title(s, '9.84-9.92: V_{1} ⊗ .. ⊗ V_{m} = B(V′_{1}, .., V′_{m}); in bases its elements are m-index arrays');
    const v1 = ['1', '2'], v2 = ['1', '0', '-1'], v3 = ['2', '1', '0', '1'];
    const PJ = view3(300, 360, 46);
    // the 2 x 3 x 4 block: index i (2) toward the viewer, j (3) downward, k (4) to the right
    function block(ctx, Pj, n, o = {}) {
      const [n1, n2, n3] = n, poly = (pts, c, fa) => fillPoly(ctx, pts.map(q => Pj(...q)), c, { fa, width: 1.2 });
      for (let j = 0; j < n2; j++) for (let k = 0; k < n3; k++) {
        const hl = o.hl && o.hl[1] === j && o.hl[2] === k && o.hl[0] === n1 - 1;
        poly([[n1, k, n2 - j], [n1, k + 1, n2 - j], [n1, k + 1, n2 - j - 1], [n1, k, n2 - j - 1]], hl ? K.hi : K.U, hl ? 0.5 : 0.12);
      }
      for (let i = 0; i < n1; i++) for (let k = 0; k < n3; k++) {
        const hl = o.hl && o.hl[0] === i && o.hl[1] === 0 && o.hl[2] === k;
        poly([[i, k, n2], [i, k + 1, n2], [i + 1, k + 1, n2], [i + 1, k, n2]], hl ? K.hi : K.U, hl ? 0.5 : 0.07);
      }
      for (let i = 0; i < n1; i++) for (let j = 0; j < n2; j++) {
        const hl = o.hl && o.hl[0] === i && o.hl[1] === j && o.hl[2] === n3 - 1;
        poly([[i, n3, n2 - j], [i + 1, n3, n2 - j], [i + 1, n3, n2 - j - 1], [i, n3, n2 - j - 1]], hl ? K.hi : K.U, hl ? 0.5 : 0.04);
      }
    }
    // a 3 x 3 slice of the Levi-Civita array: entry (j, k) of slice i is sign(i, j, k) or 0
    const sgn = (a, b, c) => (a === b || b === c || a === c ? 0 : ((b - a) * (c - a) * (c - b) > 0 ? 1 : -1));
    const L = F.layer(s, (ctx, p) => {
      panels(ctx, p, []);
      // ---- step 0: three factors, three functionals
      fade(ctx, W(p, 0), () => {
        head(ctx, 'm = 3 factors: F^{2}, F^{3}, F^{4}', lx, 72);
        [[v1, 'v_{1} ∈ F^{2}', 1], [v2, 'v_{2} ∈ F^{3}', 0], [v3, 'v_{3} ∈ F^{4}', 3]].forEach(([v, nm, h], r) => {
          const y = 104 + r * 92;
          mt(ctx, nm, 150, y + 18, K.v, { align: 'right' });
          slots(ctx, 166, y, v, { cw: 44, ch: 36, color: i => (i === h ? K.hi : K.v), textColor: i => (i === h ? K.hi : C.WHITE), fill: i => (i === h ? K.hi : K.v) });
          mt(ctx, 'φ_{' + (r + 1) + '} = coordinate ' + (h + 1) + ': ' + v[h], 166, y + 56, K.f, { align: 'left', size: 14 });
        });
        mt(ctx, '(v_{1} ⊗ v_{2} ⊗ v_{3})(φ_{1}, φ_{2}, φ_{3}) = 2 · 1 · 1 = 2', lx, 400, K.hi, { size: 15, font: 'serif' });
        sans(ctx, 'a product of one number from each factor', lx, 436, C.GREY_B, { size: 13.5 });
        head(ctx, 'definition (9.85-9.88)', rx, 72, K.U);
        rows(ctx, [['B(V_{1}, .., V_{m}): m-linear functionals', C.GREY_A, 14.5, 'sans'],
          ['on V_{1} × .. × V_{m}', C.GREY_A, 14.5, 'sans'],
          ['V_{1} ⊗ .. ⊗ V_{m} := B(V′_{1}, .., V′_{m})', K.U, 16, 'serif'],
          ['(v_{1} ⊗ .. ⊗ v_{m})(φ_{1}, .., φ_{m})', K.U, 15, 'serif'],
          ['= φ_{1}(v_{1}) .. φ_{m}(v_{m})', K.hi, 15],
          ['linear in each φ_{k}, so it is m-linear on V′_{1} × .. × V′_{m}', C.GREY_B, 13.5, 'sans']], rx, 116, { lh: 40 });
      });
      // ---- step 1: the 24 basis tensors as a block of cubes
      fade(ctx, W(p, 1), () => {
        head(ctx, 'one cube per basis tensor: 2 · 3 · 4 = 24', lx, 72, K.U);
        block(ctx, PJ, [2, 3, 4], { hl: [1, 0, 3] });
        tx(ctx, 'i = 1, 2', ...[PJ(1, 0, 0)[0] - 28, PJ(1, 0, 0)[1] + 4], { size: 14, color: C.GREY_B, align: 'right' });
        tx(ctx, 'k = 1, .., 4', ...[PJ(2, 2, 0)[0], PJ(2, 2, 0)[1] + 18], { size: 14, color: C.GREY_B });
        tx(ctx, 'j = 1, 2, 3', ...[PJ(2, 0, 1.5)[0] - 12, PJ(2, 0, 1.5)[1]], { size: 14, color: C.GREY_B, align: 'right' });
        mt(ctx, 'e^{1}_{2} ⊗ e^{2}_{1} ⊗ e^{3}_{4}', 380, 120, K.hi, { size: 15, font: 'serif' });
        vec(ctx, 380, 132, PJ(1.6, 3.6, 3)[0] + 4, PJ(1.6, 3.6, 3)[1] - 4, K.hi, { width: 1.6, head: 8 });
        head(ctx, 'dimensions multiply (9.89)', rx, 72, K.s);
        rows(ctx, [['dim(F^{2} ⊗ F^{3} ⊗ F^{4}) = 2 · 3 · 4 = 24', K.s, 15, 'serif'],
          ['bases e^{k}_{1}, .., e^{k}_{nₖ} of each V_{k}', C.GREY_A, 14.5],
          ['give the basis e^{1}_{j₁} ⊗ e^{2}_{j₂} ⊗ .. ⊗ e^{m}_{jₘ}', K.U, 15, 'serif'],
          ['(9.90): one element for each choice', C.GREY_B, 13.5, 'sans'],
          ['of an index in every factor', C.GREY_B, 13.5, 'sans']], rx, 120, { lh: 40 });
        sans(ctx, 'V × W × U would only add: 2 + 3 + 4 = 9', rx, 380, C.GREY_B, { size: 13.5 });
      });
      // ---- step 2: coefficient arrays
      fade(ctx, W(p, 2), () => {
        head(ctx, 'm = 2: a matrix,  v_{2} ⊗ v_{3}', lx, 72, K.U);
        const M23 = [['2', '1', '0', '1'], ['0', '0', '0', '0'], ['-2', '-1', '0', '-1']];
        matrix(ctx, 150, 104, M23, { cw: 40, ch: 28, size: 15, bg: (r, c) => (r === 0 && c === 3 ? K.hi : null) });
        sans(ctx, 'entry (j, k) = (v_{2})_{j} (v_{3})_{k}: a 3 x 4 array', lx, 214, C.GREY_A, { size: 13.5 });
        rows(ctx, [['n_{1} x n_{2} matrices for m = 2', K.U, 14.5, 'sans'],
          ['n_{1} x .. x n_{m} arrays for m > 2', K.U, 14.5, 'sans'],
          ['the "tensors" of scientific computing', C.GREY_B, 13.5, 'sans'],
          ['and deep learning are these arrays', C.GREY_B, 13.5, 'sans']], lx, 290, { lh: 32 });
        head(ctx, 'm = 3: v_{1} ⊗ v_{2} ⊗ v_{3}, two 3 x 4 slices', rx, 72, K.U);
        const S1 = M23, S2 = [['4', '2', '0', '2'], ['0', '0', '0', '0'], ['-4', '-2', '0', '-2']];
        mt(ctx, 'i = 1 (×1)', 600, 112, C.GREY_B, { size: 14 });
        matrix(ctx, 520, 128, S1, { cw: 40, ch: 26, size: 14.5 });
        mt(ctx, 'i = 2 (×2)', 600, 250, C.GREY_B, { size: 14 });
        matrix(ctx, 520, 266, S2, { cw: 40, ch: 26, size: 14.5, bg: (r, c) => (r === 0 && c === 3 ? K.hi : null) });
        rows(ctx, [['slice i is', C.GREY_A, 14, 'sans'], ['(v_{1})_{i} · (v_{2} ⊗ v_{3})', K.U, 14.5, 'serif']], 810, 200, { lh: 26 });
        mt(ctx, 'entry (2, 1, 4) = 2 · 1 · 1 = 2', rx, 400, K.hi, { size: 15 });
        sans(ctx, 'the value found by (φ_{1}, φ_{2}, φ_{3}) above', rx, 430, C.GREY_B, { size: 13.5 });
      });
      // ---- step 3: det is 3-linear, so it factors through F^3 (x) F^3 (x) F^3
      fade(ctx, W(p, 3), () => {
        head(ctx, 'example: Γ = det on F^{3} × F^{3} × F^{3}', lx, 72, K.T);
        rows(ctx, [['Γ(v_{1}, v_{2}, v_{3}) = det(v_{1} v_{2} v_{3}) is 3-linear', C.GREY_A, 14.5],
          ['so there is one linear Γ̂ on F^{3} ⊗ F^{3} ⊗ F^{3}', K.U, 14.5, 'serif'],
          ['(dimension 27) with', C.GREY_B, 13.5, 'sans'],
          ['Γ̂(v_{1} ⊗ v_{2} ⊗ v_{3}) = det(v_{1} v_{2} v_{3})', K.hi, 15, 'serif'],
          ['on the basis: Γ̂(e_{i} ⊗ e_{j} ⊗ e_{k})', K.hi, 14.5, 'serif'],
          ['= sign(i, j, k), or 0 if an index repeats', K.hi, 14.5]], lx, 112, { lh: 40 });
        head(ctx, 'the 3 x 3 x 3 array of Γ̂: three slices', rx, 72, K.T);
        [0, 1, 2].forEach(i => {
          const x = 520 + i * 136, y = 130;
          mt(ctx, 'i = ' + (i + 1), x + 54, 112, C.GREY_B, { size: 14 });
          const M = [0, 1, 2].map(j => [0, 1, 2].map(k => String(sgn(i, j, k))));
          matrix(ctx, x, y, M, { cw: 36, ch: 28, size: 15,
            bg: (j, k) => { const v = sgn(i, j, k); return v > 0 ? K.s : v < 0 ? K.f : null; },
            color: (j, k) => { const v = sgn(i, j, k); return v > 0 ? K.s : v < 0 ? K.f : C.GREY_D; } });
        });
        rows(ctx, [['6 nonzero entries: the permutations of (1, 2, 3)', C.GREY_A, 14, 'sans'],
          ['+1 for 0 or 2 swaps, -1 for 1 swap', K.s, 14.5],
          ['this is the m-linear universal property (9.91-9.92)', C.GREY_B, 13.5, 'sans']], rx, 290, { lh: 34 });
      });
      // ---- step 4: norms multiply
      fade(ctx, W(p, 4), () => {
        head(ctx, '||v_{1} ⊗ v_{2} ⊗ v_{3}|| = ||v_{1}|| ||v_{2}|| ||v_{3}||', lx, 72, K.s);
        const x0 = 140, ku = 34;
        [['||v_{1}|| = √5', Math.sqrt(5)], ['||v_{2}|| = √2', Math.sqrt(2)], ['||v_{3}|| = √6', Math.sqrt(6)], ['product √60', Math.sqrt(60)]].forEach(([nm, v], i) => {
          const y = 110 + i * 44;
          box(ctx, x0, y, v * ku, 22, i === 3 ? K.hi : K.s, { fa: 0.4 });
          mt(ctx, nm, x0 - 8, y + 11, i === 3 ? K.hi : K.s, { size: 14, align: 'right' });
          mt(ctx, v.toFixed(3), x0 + v * ku + 8, y + 11, i === 3 ? K.hi : K.s, { size: 13.5, align: 'left' });
        });
        rows(ctx, [['⟨v_{1} ⊗ .. ⊗ v_{m}, u_{1} ⊗ .. ⊗ u_{m}⟩', C.GREY_A, 15, 'serif'],
          ['= ⟨v_{1}, u_{1}⟩ .. ⟨v_{m}, u_{m}⟩', C.GREY_A, 15],
          ['u_{k} = v_{k}: 5 · 2 · 6 = 60', K.s, 15],
          ['ONBs of the factors tensor to an ONB', K.hi, 14.5, 'sans']], lx, 316, { lh: 32 });
        head(ctx, 'squares of the 24 entries add to 60', rx, 72, K.s);
        const Q1 = [['4', '1', '0', '1'], ['0', '0', '0', '0'], ['4', '1', '0', '1']];
        const Q2 = [['16', '4', '0', '4'], ['0', '0', '0', '0'], ['16', '4', '0', '4']];
        mt(ctx, 'i = 1: sum 12', 600, 112, C.GREY_B, { size: 14 });
        matrix(ctx, 520, 128, Q1, { cw: 40, ch: 26, size: 14.5, bg: (r, c) => (r !== 1 && c !== 2 ? K.s : null) });
        mt(ctx, 'i = 2: sum 48', 600, 250, C.GREY_B, { size: 14 });
        matrix(ctx, 520, 266, Q2, { cw: 40, ch: 26, size: 14.5, bg: (r, c) => (r !== 1 && c !== 2 ? K.s : null) });
        rows(ctx, [['12 + 48 = 60', K.s, 15], ['||v_{1} ⊗ v_{2} ⊗ v_{3}||', K.hi, 15, 'serif'], ['= √60 ≈ 7.746', K.hi, 15]], 820, 210, { lh: 30 });
      });
    }, { st: 0 });
    const n = F.note(s, "Define V_{1} ⊗ ⋯ ⊗ V_{m} := B(V_{1}′, …, V_{m}′) with (v_{1} ⊗ ⋯ ⊗ v_{m})(φ_{1}, …, φ_{m}) = φ_{1}(v_{1}) … φ_{m}(v_{m}).");
    s.step("9.85-9.88 For V<sub>1</sub>, …, V<sub>m</sub> (m ≥ 2), B(V<sub>1</sub>, …, V<sub>m</sub>) is the space of m-linear functionals on V<sub>1</sub> × ⋯ × V<sub>m</sub>.", t => {
      F.say(t, n, "Define V_{1} ⊗ ⋯ ⊗ V_{m} := B(V_{1}′, …, V_{m}′) with (v_{1} ⊗ ⋯ ⊗ v_{m})(φ_{1}, …, φ_{m}) = φ_{1}(v_{1}) … φ_{m}(v_{m}).");
    });
    s.step("9.89-9.90 Dimension multiplies: dim(V<sub>1</sub> ⊗ ⋯ ⊗ V<sub>m</sub>) = (dim V<sub>1</sub>) … (dim V<sub>m</sub>) (e.g. dim(F<sup>2</sup> ⊗ F<sup>3</sup> ⊗ F<sup>4</sup>) = 24).", t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, "Given bases e^{k}_{1}, …, e^{k}_{nk} of V_{k}, {e^{1}_{j1} ⊗ ⋯ ⊗ e^{m}_{jm}} is a basis of V_{1} ⊗ ⋯ ⊗ V_{m}.");
    });
    s.step("Book p. 379 Array bridge to scientific computing & deep learning:", t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, "For m = 2, basis coefficients form an n_{1} × n_{2} matrix; for m > 2, they form an n_{1} × ⋯ × n_{m} array.");
    });
    s.step("9.91-9.92 m-Linear Universal Property: every m-linear map Γ : V<sub>1</sub> × ⋯ × V<sub>m</sub> → U factors through a unique linear map:", t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, "Γ̂ : V_{1} ⊗ ⋯ ⊗ V_{m} → U satisfying Γ̂(v_{1} ⊗ ⋯ ⊗ v_{m}) = Γ(v_{1}, …, v_{m}).");
    });
    s.step("Ex 9D.12-9D.13 When V<sub>1</sub>, …, V<sub>m</sub> are inner product spaces, V<sub>1</sub> ⊗ ⋯ ⊗ V<sub>m</sub> carries a unique inner product with ⟨v<sub>1</sub> ⊗ ⋯ ⊗ v<sub>m</sub>, u<sub>1</sub> ⊗ ⋯ ⊗ u<sub>m</sub>⟩ = ⟨v<sub>1</sub>, u<sub>1</sub>⟩ … ⟨v<sub>m</sub>, u<sub>m</sub>⟩.", t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, "‖v_{1} ⊗ ⋯ ⊗ v_{m}‖ = ‖v_{1}‖ … ‖v_{m}‖, and tensoring ONBs of V_{1}, …, V_{m} gives an ONB of the product.");
    });
    s.done();
  })();
})();
