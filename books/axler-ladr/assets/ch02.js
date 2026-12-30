/* Axler, Linear Algebra Done Right 4e, ch02 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, fade, lerp, clamp } = F;
  // Colour key of the book: vector blue, codomain teal, scalar and dim green, subspace purple,
  // polynomial orange, dependent or bad red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, s: C.GREEN, U: C.PURPLE_A, T: C.GOLD, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };

  // ---------------------------------------------------------------- helpers
  // Crossfade weight of view i while the view index k moves between views.
  const wt = (k, i) => clamp(1 - Math.abs(k - i));
  const band = (ctx, x, y, w, h, a, col = K.hi) => fade(ctx, a, () => {
    ctx.save(); ctx.globalAlpha *= 0.13; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.restore();
  });
  // The graph of f over [a, b] in frame P, clipped to the frame.
  const graph = (ctx, P, f, a, b, col, o = {}) => {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 2.6; ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    b = a + (b - a) * (o.u ?? 1);
    for (let i = 0; i <= 200; i++) { const x = a + (b - a) * i / 200, X = P.X(x), Y = P.Y(f(x)); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }
    ctx.stroke(); ctx.restore();
  };
  // The whole line through the origin (or through off) with direction d, clipped to frame P.
  const lineThru = (ctx, P, d, col, o = {}) => {
    const off = o.off || [0, 0];
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    seg(ctx, P.X(off[0] - 60 * d[0]), P.Y(off[1] - 60 * d[1]), P.X(off[0] + 60 * d[0]), P.Y(off[1] + 60 * d[1]), col, o);
    ctx.restore();
  };
  // An orthographic camera on R^3 (x toward the viewer, y to the right, z up), scaled so that
  // every point of pts fits the box. Returns P(x, y, z) -> [sx, sy].
  const cam = (az, el, pts, box) => {
    const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
    const raw = (x, y, z) => [-x * sa + y * ca, -(z * ce - (x * ca + y * sa) * se)];
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (const q of pts) { const r = raw(...q); x0 = Math.min(x0, r[0]); x1 = Math.max(x1, r[0]); y0 = Math.min(y0, r[1]); y1 = Math.max(y1, r[1]); }
    const k = Math.min(box.w / (x1 - x0), box.h / (y1 - y0));
    const ox = box.x + (box.w - k * (x1 - x0)) / 2 - k * x0, oy = box.y + (box.h - k * (y1 - y0)) / 2 - k * y0;
    const P = (x, y, z) => { const r = raw(x, y, z); return [ox + k * r[0], oy + k * r[1]]; };
    P.k = k;
    return P;
  };
  const poly = (ctx, pts, col, o = {}) => {
    ctx.save(); ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.closePath();
    ctx.globalAlpha *= o.fillAlpha ?? 0.14; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.14;
    ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
  };
  // Combination a*p + b*q of two R^3 vectors.
  const comb3 = (p, q) => (a, b) => [a * p[0] + b * q[0], a * p[1] + b * q[1], a * p[2] + b * q[2]];
  // The plane patch {a p + b q : a in ar, b in br} with optional lattice lines at integer a, b.
  const patch = (ctx, P, p, q, ar, br, col, o = {}) => {
    const c = comb3(p, q);
    poly(ctx, [c(ar[0], br[0]), c(ar[1], br[0]), c(ar[1], br[1]), c(ar[0], br[1])].map(r => P(...r)), col, { fillAlpha: o.fillAlpha ?? 0.12, width: 1.2 });
    if (o.lattice) {
      for (let a = Math.ceil(ar[0]); a <= ar[1]; a++) seg(ctx, ...P(...c(a, br[0])), ...P(...c(a, br[1])), col, { width: 0.8, dash: [2, 4] });
      for (let b = Math.ceil(br[0]); b <= br[1]; b++) seg(ctx, ...P(...c(ar[0], b)), ...P(...c(ar[1], b)), col, { width: 0.8, dash: [2, 4] });
    }
  };
  // A rectangle in the plane span(p, q), in an orthonormal frame of that plane, covering pts with margin m.
  // Returns its four corners in R^3 (to fit a camera and to draw with poly).
  const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const rect3 = (p, q, pts, m = 1) => {
    const np = Math.hypot(...p), e = p.map(x => x / np), q2 = q.map((x, i) => x - dot3(q, e) * e[i]);
    const nq = Math.hypot(...q2), f = q2.map(x => x / nq);
    let s0 = 0, s1 = 0, t0 = 0, t1 = 0;
    for (const r of pts) { const a = dot3(r, e), b = dot3(r, f); s0 = Math.min(s0, a); s1 = Math.max(s1, a); t0 = Math.min(t0, b); t1 = Math.max(t1, b); }
    const W = (a, b) => [a * e[0] + b * f[0], a * e[1] + b * f[1], a * e[2] + b * f[2]];
    return [W(s0 - m, t0 - m), W(s1 + m, t0 - m), W(s1 + m, t1 + m), W(s0 - m, t1 + m)];
  };
  const sheet = (ctx, P, corners, col, a = 0.12) => poly(ctx, corners.map(r => P(...r)), col, { fillAlpha: a, width: 1.3 });
  // Short coordinate axes of R^3 at the origin.
  const axes3 = (ctx, P, L, o = {}) => {
    const lab = ['x', 'y', 'z'];
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((d, i) => {
      const a = P(...d.map(c => -c * (o.neg ?? 0) * L[i])), b = P(...d.map(c => c * L[i]));
      seg(ctx, ...a, ...b, C.GREY_C, { width: 1.2 });
      tx(ctx, lab[i], b[0] + (i === 0 ? -10 : i === 1 ? 10 : 0), b[1] + (i === 2 ? -10 : 6), { size: 14, color: C.GREY_B });
    });
  };
  const v3 = (ctx, P, a, b, col, o) => vec(ctx, ...P(...a), ...P(...b), col, o);
  // A label just beyond the tip of the arrow from the origin to r, pushed out along the arrow.
  const lab3 = (ctx, P, r, str, col, o = {}) => {
    const O = P(0, 0, 0), q = P(...r), dx = q[0] - O[0], dy = q[1] - O[1], d = Math.hypot(dx, dy) || 1, g = o.gap ?? 14;
    const x = q[0] + dx / d * g + (o.dx || 0), y = q[1] + dy / d * g + 5 + (o.dy || 0);
    tx(ctx, str, x, y, { size: o.size ?? 14.5, color: col, align: o.align || (dx / d > 0.35 ? 'left' : dx / d < -0.35 ? 'right' : 'center') });
  };
  // A line of text in several colours: ps = [[text, colour], ...]; returns its width.
  const parts = (ctx, ps, x, y, o = {}) => {
    const size = o.size ?? 15, font = o.font || 'math';
    let w = 0;
    ctx.save(); ctx.globalAlpha = 0;
    for (const [str, col] of ps) w += tx(ctx, str, x + w, y, { size, font, color: col, align: 'left' });
    ctx.restore();
    let cx = o.align === 'right' ? x - w : o.align === 'center' ? x - w / 2 : x;
    for (const [str, col] of ps) cx += tx(ctx, str, cx, y, { size, font, color: col, align: 'left' });
    return w;
  };
  // Markup for parts(): #...# a scalar (green), @...@ a highlight (yellow), !...! red, %...% purple; the rest is base.
  const mk = (str, base = K.v) => {
    const out = [], map = { '#': K.s, '@': K.hi, '!': K.bad, '%': K.U, '~': K.w, '^^': K.p };
    let cur = '', col = base;
    for (const ch of str) {
      if (map[ch]) {
        if (cur) out.push([cur, col]); cur = '';
        col = col === map[ch] ? base : map[ch];
      } else cur += ch;
    }
    if (cur) out.push([cur, col]);
    return out;
  };
  const eq = (ctx, str, x, y, o = {}) => parts(ctx, mk(str, o.base || K.v), x, y, o);
  // A labelled box standing for one vector of a list; struck boxes get a red cross.
  const vbox = (ctx, x, y, lab, col, o = {}) => {
    const w = o.w ?? 60, h = o.h ?? 40;
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.8; ctx.beginPath(); ctx.rect(x, y, w, h); ctx.stroke();
    ctx.globalAlpha *= 0.12; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.restore();
    tx(ctx, lab, x + w / 2, y + h / 2 + 1, { size: o.size ?? 16, color: col });
    if (o.strike) fade(ctx, o.strike, () => {
      seg(ctx, x + 4, y + 4, x + w - 4, y + h - 4, K.bad, { width: 3 });
      seg(ctx, x + w - 4, y + 4, x + 4, y + h - 4, K.bad, { width: 3 });
    });
  };

  // ---------------------------------------------------------------- Scene 1: span, P_m(F), P(F)
  (function () {
    if (!document.getElementById('s-span-polynomials-infdim')) return;
    const s = new Scene('#s-span-polynomials-infdim');
    F.title(s, 'Section 2A (2.1-2.14): span, the spaces P_m(F), and the infinite-dimensional P(F)');
    const v1 = [2, 1, -3], v2 = [1, -2, 4], c = comb3(v1, v2), Tp = c(6, 5), Qp = [17, -4, 5];
    const R1 = rect3(v1, v2, [[0, 0, 0], v1, v2, c(6, 0), Tp], 1.5);
    const P = cam(-1.85, 0.65, [...R1, Qp, [0, 0, 7], [6, 0, 0], [0, 7, 0]], { x: 40, y: 64, w: 430, h: 396 });
    const G = plane({ x: 44, y: 66, w: 420, h: 392, xr: [-1.7, 1.7], yr: [-2.4, 3.8], equal: false, grid: false, xlab: 'z', ticks: { x: [-1], y: [-2, 2] } });
    const pz = z => 1 + z - 2 * z * z + z * z * z;
    const L = F.layer(s, (ctx, p) => {
      // ---- left, view A: span(v_1, v_2) in R^3 (Example 2.3)
      fade(ctx, 1 - p.poly, () => {
        sheet(ctx, P, R1, K.U, 0.08 + 0.12 * p.sm);
        axes3(ctx, P, [6, 7, 7]);
        const O = P(0, 0, 0);
        vec(ctx, ...O, ...P(...c(6, 0)), K.v, { u: clamp(p.path * 2), width: 2.2, dash: [6, 4] });
        vec(ctx, ...P(...c(6, 0)), ...P(...Tp), K.v, { u: clamp(p.path * 2 - 1), width: 2.2, dash: [6, 4] });
        fade(ctx, clamp(p.path * 3), () => parts(ctx, [['6', K.s], ['v_{1}', K.v]], P(...c(3.6, 0))[0] + 12, P(...c(3.6, 0))[1] + 2));
        fade(ctx, clamp(p.path * 3 - 1.5), () => parts(ctx, [['5', K.s], ['v_{2}', K.v]], P(...c(6, 2.5))[0] + 12, P(...c(6, 2.5))[1] + 4));
        v3(ctx, P, [0, 0, 0], v1, K.v, { width: 3.2 }); v3(ctx, P, [0, 0, 0], v2, K.v, { width: 3.2 });
        tx(ctx, 'v_{1} = (2, 1, -3)', P(...v1)[0] + 4, P(...v1)[1] + 22, { size: 14.5, color: K.v, align: 'center' });
        tx(ctx, 'v_{2} = (1, -2, 4)', P(...v2)[0] + 10, P(...v2)[1] - 10, { size: 14.5, color: K.v, align: 'left' });
        fade(ctx, (p.path - 0.75) * 4, () => {
          const t = P(...Tp), q = P(...Qp);
          seg(ctx, ...t, ...q, K.bad, { dash: [4, 4], width: 1.6 });
          dot(ctx, ...t, K.hi, 6); dot(ctx, ...q, K.bad, 6);
          tx(ctx, '(17, -4, 2): in the span', t[0] + 12, t[1] + 6, { size: 14.5, color: K.hi, align: 'left' });
          tx(ctx, '(17, -4, 5): 3 above it', q[0] + 12, q[1] - 6, { size: 14.5, color: K.bad, align: 'left' });
        });
        fade(ctx, p.sm, () => {
          dot(ctx, ...O, K.hi, 6);
          tx(ctx, 'span( ) = {0}', O[0] - 12, O[1] - 4, { size: 14.5, color: K.hi, align: 'right' });
          const m = R1.map(r => P(...r)).sort((a, b) => b[1] - a[1])[0];
          tx(ctx, 'span(v_{1}, v_{2}): a plane through 0', Math.min(m[0], 330), m[1] + 22, { size: 14.5, color: K.U });
        });
      });
      // ---- left, view B: polynomial functions on the real line
      fade(ctx, p.poly, () => {
        G.draw(ctx);
        fade(ctx, 1 - p.inf, () => {
          const mon = [[z => 1, '1'], [z => z, 'z'], [z => z * z, 'z^{2}'], [z => z * z * z, 'z^{3}']];
          mon.forEach(([f, lab], i) => {
            graph(ctx, G, f, -1.7, 1.7, K.p, { width: 1.3, dash: [3, 4] });
            const [zx, dx, dy, al] = [[1.6, 6, 12, 'left'], [1.6, 6, 2, 'left'], [1.62, 6, -2, 'left'], [1.45, -6, -4, 'right']][i];
            tx(ctx, lab, G.X(zx) + dx, G.Y(f(zx)) + dy, { size: 14, color: K.p, align: al });
          });
          graph(ctx, G, pz, -1.7, 1.7, K.p, { width: 3.4 });
          tx(ctx, 'p(z) = 1 + z - 2z^{2} + z^{3}', G.X(-1.6), G.Y(3.45), { size: 15, color: K.p, align: 'left' });
          seg(ctx, G.x, G.Y(0), G.x + G.w, G.Y(0), K.hi, { width: 3.5 });
          tx(ctx, '0 polynomial: deg 0 = -∞', G.X(0.2), G.Y(0) + 20, { size: 14, color: K.hi, align: 'left' });
        });
        fade(ctx, p.inf, () => {
          graph(ctx, G, z => 1 + z * z, -1.7, 1.7, K.p, { width: 2.6 });
          graph(ctx, G, z => z - z * z * z, -1.7, 1.7, K.p, { width: 2.6, dash: [8, 5] });
          graph(ctx, G, z => 2 + z, -1.7, 1.7, K.p, { width: 2.6, dash: [2, 4] });
          tx(ctx, 'p_{1} = 1 + z^{2}', G.X(-0.85) - 6, G.Y(1.72) - 16, { size: 15, color: K.p, align: 'right' });
          tx(ctx, 'p_{2} = z - z^{3}', G.X(1.35) - 4, G.Y(-1.11) + 4, { size: 15, color: K.p, align: 'right' });
          tx(ctx, 'p_{3} = 2 + z', G.X(-1.6), G.Y(0.4) - 16, { size: 15, color: K.p, align: 'left' });
          graph(ctx, G, z => z ** 4, -1.7, 1.7, K.bad, { width: 3.4 });
          tx(ctx, 'z^{4}', G.X(1.08) + 8, G.Y(1.0) + 14, { size: 16, color: K.bad, align: 'left' });
        });
      });
      // ---- right panel: one view per step
      const x0 = 500, cx = x0 + 215;
      panel(ctx, x0, 56, 430, 410, { color: C.GREY_D });
      fade(ctx, wt(p.r, 0), () => {
        tx(ctx, 'Example 2.3: a combination in F^{3}', cx, 80, { size: 15, font: 'sans', color: K.U, bold: true });
        tx(ctx, 'v_{1} =', x0 + 120, 129, { size: 15, color: K.v, align: 'right' }); slots(ctx, x0 + 132, 110, ['2', '1', '-3'], { color: K.v, cw: 50 });
        tx(ctx, 'v_{2} =', x0 + 120, 179, { size: 15, color: K.v, align: 'right' }); slots(ctx, x0 + 132, 160, ['1', '-2', '4'], { color: K.v, cw: 50 });
        parts(ctx, [['6', K.s], ['v_{1}', K.v], [' + ', C.GREY_A], ['5', K.s], ['v_{2}', K.v], [' =', C.GREY_A]], x0 + 120, 229, { align: 'right' });
        slots(ctx, x0 + 132, 210, ['17', '-4', '2'], { color: K.hi, cw: 50 });
        tx(ctx, '12 + 5', x0 + 157, 262, { size: 12.5, font: 'sans', color: C.GREY_B });
        tx(ctx, '6 - 10', x0 + 213, 262, { size: 12.5, font: 'sans', color: C.GREY_B });
        tx(ctx, '-18 + 20', x0 + 269, 262, { size: 12.5, font: 'sans', color: C.GREY_B });
        seg(ctx, x0 + 20, 278, x0 + 410, 278, C.GREY_D, { width: 1 });
        tx(ctx, 'Is (17, -4, 5) = a_{1}v_{1} + a_{2}v_{2}?', cx, 300, { size: 15, color: C.GREY_A });
        eq(ctx, 'first two entries: 2#a_{1}# + #a_{2}# = 17,  #a_{1}# - 2#a_{2}# = -4', cx, 328, { align: 'center', size: 14.5, base: C.GREY_A });
        eq(ctx, 'force #a_{1} = 6#, #a_{2} = 5#', cx, 356, { align: 'center', size: 15, base: C.GREY_A });
        eq(ctx, 'third entry: -3#a_{1}# + 4#a_{2}# = 2 !≠ 5!', cx, 386, { align: 'center', size: 15, base: C.GREY_A });
        tx(ctx, 'so (17, -4, 5) is not in the span', cx, 420, { size: 14.5, font: 'sans', color: K.bad });
        tx(ctx, 'span(v_{1}, ..., v_{m}) = {a_{1}v_{1} + ... + a_{m}v_{m} : a_{k} ∈ F}', cx, 448, { size: 14, color: K.U });
      });
      fade(ctx, wt(p.r, 1), () => {
        tx(ctx, 'The smallest containing subspace (2.6)', cx, 80, { size: 15, font: 'sans', color: K.U, bold: true });
        blob(ctx, cx, 250, 195, 140, C.GREY_B, { fillAlpha: 0.04 });
        tx(ctx, 'V', cx - 160, 150, { size: 18, color: C.GREY_A });
        blob(ctx, cx + 10, 262, 148, 100, K.U, { fillAlpha: 0.05, dash: [6, 5] });
        tx(ctx, 'any subspace U with v_{1}, v_{2} ∈ U', cx + 10, 196, { size: 14, color: K.U });
        blob(ctx, cx + 20, 278, 92, 52, K.U, { fillAlpha: 0.2 });
        tx(ctx, 'span(v_{1}, v_{2})', cx + 20, 248, { size: 14.5, color: K.U });
        dot(ctx, cx - 30, 288, K.v, 5); tx(ctx, 'v_{1}', cx - 30, 306, { size: 14.5, color: K.v });
        dot(ctx, cx + 70, 288, K.v, 5); tx(ctx, 'v_{2}', cx + 70, 306, { size: 14.5, color: K.v });
        dot(ctx, cx + 20, 284, K.hi, 5); tx(ctx, '0', cx + 20, 268, { size: 14, color: K.hi });
        tx(ctx, 'U is closed under + and scalar multiples,', cx, 408, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'so every a_{1}v_{1} + a_{2}v_{2} lies in U', cx, 428, { size: 14, color: C.GREY_A });
        tx(ctx, 'base case: span( ) = {0}, the smallest subspace', cx, 452, { size: 14, font: 'sans', color: K.hi });
      });
      fade(ctx, wt(p.r, 2), () => {
        tx(ctx, 'Finite-dimensional (2.9)', cx, 80, { size: 15, font: 'sans', color: K.U, bold: true });
        const rows = [['e_{1}', ['1', '0', '0']], ['e_{2}', ['0', '1', '0']], ['e_{3}', ['0', '0', '1']]];
        rows.forEach(([lab, vals], i) => {
          tx(ctx, lab + ' =', x0 + 150, 129 + 50 * i, { size: 15, color: K.v, align: 'right' });
          slots(ctx, x0 + 162, 110 + 50 * i, vals, { color: K.v, cw: 46, textColor: j => (j === i ? K.hi : C.GREY_B) });
        });
        eq(ctx, '(#x_{1}#, #x_{2}#, #x_{3}#) = #x_{1}#e_{1} + #x_{2}#e_{2} + #x_{3}#e_{3}', cx, 290, { align: 'center', size: 15.5 });
        tx(ctx, 'so e_{1}, ..., e_{n} spans F^{n}', cx, 326, { size: 15, color: K.U });
        tx(ctx, 'V is finite-dimensional when one finite list', cx, 372, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'spans it; no dimension is needed yet', cx, 394, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'dim V only arrives in 2.36', cx, 432, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, wt(p.r, 3), () => {
        tx(ctx, 'P_{m}(F) = span(1, z, ..., z^{m})  (2.10-2.12)', cx, 80, { size: 15, font: 'sans', color: K.p, bold: true });
        slots(ctx, x0 + 75, 106, ['a_{0}', 'a_{1}', 'a_{2}', '...', 'a_{m}'], { color: K.p, cw: 52, textColor: K.s });
        ['1', 'z', 'z^{2}', '', 'z^{m}'].forEach((m, i) => tx(ctx, m, x0 + 101 + 58 * i, 162, { size: 14.5, color: K.p }));
        tx(ctx, 'm + 1 coefficients, one per monomial', cx, 192, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'p =', x0 + 104, 239, { size: 15, color: K.p, align: 'right' });
        slots(ctx, x0 + 116, 220, ['1', '1', '-2', '1'], { color: K.p, cw: 46, textColor: K.s });
        tx(ctx, 'in P_{3}(F)', x0 + 330, 239, { size: 14.5, color: K.p, align: 'left' });
        tx(ctx, '0 =', x0 + 104, 299, { size: 15, color: K.hi, align: 'right' });
        slots(ctx, x0 + 116, 280, ['0', '0', '0', '0'], { color: K.hi, cw: 46 });
        tx(ctx, 'deg 0 = -∞', x0 + 330, 299, { size: 14.5, color: K.hi, align: 'left' });
        tx(ctx, 'with deg 0 = -∞ < m, the zero polynomial', cx, 356, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'lies in P_{m}(F) = {p : deg p ≤ m}', cx, 378, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'm + 1 vectors span it: finite-dimensional', cx, 424, { size: 14.5, font: 'sans', color: K.s });
      });
      fade(ctx, wt(p.r, 4), () => {
        tx(ctx, 'P(F) is infinite-dimensional (2.13-2.14)', cx, 80, { size: 15, font: 'sans', color: K.bad, bold: true });
        const L3 = [['p_{1} = 1 + z^{2}', 'deg 2'], ['p_{2} = z - z^{3}', 'deg 3'], ['p_{3} = 2 + z', 'deg 1']];
        L3.forEach(([a, b], i) => { tx(ctx, a, x0 + 70, 116 + 30 * i, { size: 15, color: K.p, align: 'left' }); tx(ctx, b, x0 + 330, 116 + 30 * i, { size: 14.5, color: K.s, align: 'left' }); });
        tx(ctx, 'largest degree in the list: m = 3', cx, 218, { size: 14.5, font: 'sans', color: K.s });
        const X = d => x0 + 60 + d * 62, y = 300;
        ctx.save(); ctx.globalAlpha *= 0.25; ctx.fillStyle = K.p; ctx.fillRect(X(0) - 8, y - 14, X(3) - X(0) + 16, 28); ctx.restore();
        seg(ctx, X(0) - 20, y, X(5) + 20, y, C.GREY_B, { width: 1.5 });
        for (let d = 0; d <= 5; d++) { seg(ctx, X(d), y - 6, X(d), y + 6, C.GREY_B, { width: 1.4 }); tx(ctx, String(d), X(d), y + 22, { size: 14, font: 'sans', color: C.GREY_B }); }
        tx(ctx, 'degree', X(5) + 18, y - 22, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'right' });
        tx(ctx, 'span(p_{1}, p_{2}, p_{3}): degree ≤ 3', X(1.5), y - 30, { size: 14.5, color: K.p });
        dot(ctx, X(4), y, K.bad, 7);
        tx(ctx, 'z^{4} ∉ span', X(4) + 2, y + 48, { size: 15, color: K.bad });
        tx(ctx, 'a sum of polynomials of degree ≤ m has degree ≤ m;', cx, 396, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'z^{m+1} is always missed, so no finite list spans P(F)', cx, 418, { size: 14, color: C.GREY_A });
      });
    }, { path: 1, sm: 0, poly: 0, inf: 0, r: 0 });
    const n = F.note(s, 'Ex 2.3: (17,−4,2) = 6(2,1,−3) + 5(1,−2,4) lies in the span, whereas (17,−4,5) does not.');
    s.step('2.1-2.5: Lists of vectors omit outer parens; span(v<sub>1</sub>.v<sub>m</sub>) collects all a<sub>1</sub> v<sub>1</sub> + ⋯ + a<sub>m</sub> v<sub>m</sub>', t => {
      t.set(L, { path: 0 }); t.to(L, { path: 1 }, { dur: 1.6 });
      F.say(t, n, 'Ex 2.3: (17,−4,2) = 6(2,1,−3) + 5(1,−2,4) lies in the span, whereas (17,−4,5) does not.');
    });
    s.step('2.4 & 2.6: Defining span(()) = {0} makes {0} finite-dimensional and unifies base cases', t => {
      t.to(L, { sm: 1, r: 1 }, { dur: 0.9 });
      F.say(t, n, 'Result 2.6: span(v_{1}, …, v_{m}) is the smallest subspace of V containing every v_{k}.');
    });
    s.step('2.9: V is finite-dimensional iff some finite list spans V (e.g. e<sub>1</sub>.e<sub>n</sub> spans F<sup>n</sup>)', t => {
      t.to(L, { r: 2 }, { dur: 0.8 });
      F.say(t, n, 'Notice finite-dimensional does not require defining dimension yet.');
    });
    s.step('2.10-2.12: Polynomials p(z) = a<sub>0</sub> + ⋯ + a<sub>m</sub> z<sup>m</sup> use deg 0 = -∞ so 0 lies in P<sub>m</sub>(F)', t => {
      t.to(L, { poly: 1, r: 3 }, { dur: 1 });
      F.say(t, n, 'P_{m}(F) = span(1, z, …, z^{m}) is spanned by m + 1 monomials → P_{m}(F) is finite-dimensional.');
    });
    s.step('2.13-2.14: Any finite list in P(F) has some maximum finite degree m', t => {
      t.to(L, { inf: 1, r: 4 }, { dur: 1 });
      F.say(t, n, 'Every combination has degree ≤ m, missing z^{m+1} → P(F) is infinite-dimensional.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: independence and the LDL
  (function () {
    if (!document.getElementById('s-independence-and-ldl-219')) return;
    const s = new Scene('#s-independence-and-ldl-219');
    F.title(s, 'Section 2A (2.15-2.21): linear independence and the Linear Dependence Lemma');
    // view 0: R^2, v_1 = (2, 1), v_2 = (-1, 2), v = 2v_1 + v_2 = (3, 4); v_3 = v_1 + v_2 = (1, 3)
    const Pl = plane({ x: 30, y: 58, w: 450, h: 408, xr: [-2.5, 5.5], yr: [-1.2, 5.6], ticks: { x: [2, 4], y: [2, 4] } });
    // view 1: Example 2.18 in R^3; view 2: Example 2.21 in R^3
    const a1 = [2, 3, 1], a2 = [1, -1, 2], ca = comb3(a1, a2);
    const R1 = rect3(a1, a2, [[0, 0, 0], a1, a2, ca(2, 0), [7, 3, 8]], 2.2);
    const P1 = cam(1.55, 0.65, [...R1, [7, 3, 11], [7, 3, -1], [0, 0, 6], [5, 0, 0], [0, 6, 0]], { x: 40, y: 64, w: 430, h: 396 });
    const b1 = [1, 2, 3], b2 = [6, 5, 4], cb = comb3(b1, b2);
    const R2 = rect3(b1, b2, [[0, 0, 0], b1, b2, cb(3, 0), [15, 16, 17]], 1.5);
    const P2 = cam(1.55, 0.45, [...R2, [0, 0, 8], [6, 0, 0], [0, 8, 0]], { x: 40, y: 64, w: 430, h: 396 });
    const L = F.layer(s, (ctx, p) => {
      const A = q => [Pl.X(q[0]), Pl.Y(q[1])];
      fade(ctx, wt(p.v, 0), () => {
        Pl.draw(ctx);
        const O = A([0, 0]);
        vec(ctx, ...O, ...A([4, 2]), K.v, { width: 2, dash: [6, 4] });
        vec(ctx, ...A([4, 2]), ...A([3, 4]), K.v, { width: 2, dash: [6, 4] });
        parts(ctx, [['2', K.s], ['v_{1}', K.v]], Pl.X(3) + 6, Pl.Y(1.5) + 14);
        fade(ctx, p.dep, () => {
          vec(ctx, ...O, ...A([1, 3]), K.bad, { width: 2.6 });
          tx(ctx, 'v_{3} = v_{1} + v_{2}', Pl.X(1) - 8, Pl.Y(3) - 6, { size: 14.5, color: K.bad, align: 'right' });
          vec(ctx, ...A([2, 1]), ...A([3, 4]), K.bad, { width: 2, dash: [3, 4] });
          tx(ctx, 'v = v_{1} + v_{3} too', Pl.X(4.15), Pl.Y(3.1), { size: 14.5, color: K.bad, align: 'left' });
        });
        vec(ctx, ...O, ...A([2, 1]), K.v, { width: 3.2 }); tx(ctx, 'v_{1}', Pl.X(2) - 2, Pl.Y(1) + 18, { size: 16, color: K.v });
        vec(ctx, ...O, ...A([-1, 2]), K.v, { width: 3.2 }); tx(ctx, 'v_{2}', Pl.X(-1) - 14, Pl.Y(2) - 4, { size: 16, color: K.v });
        dot(ctx, ...A([3, 4]), K.hi, 6);
        tx(ctx, 'v = 2v_{1} + v_{2} = (3, 4)', Pl.X(3) + 10, Pl.Y(4) - 14, { size: 15, color: K.hi, align: 'left' });
      });
      fade(ctx, wt(p.v, 1), () => {
        sheet(ctx, P1, R1, K.U);
        axes3(ctx, P1, [5, 6, 6]);
        const O = P1(0, 0, 0);
        // the vertical line (7, 3, c)
        seg(ctx, ...P1(7, 3, -1), ...P1(7, 3, 8), C.GREY_C, { dash: [4, 5], width: 1.4 });
        seg(ctx, ...P1(7, 3, 8), ...P1(7, 3, 11), C.GREY_B, { width: 1.8 });
        tx(ctx, '(7, 3, c), c ∈ R', P1(7, 3, 11)[0] + 8, P1(7, 3, 11)[1] + 6, { size: 14, color: C.GREY_A, align: 'left' });
        dot(ctx, ...P1(7, 3, 3), C.GREY_B, 4.5);
        tx(ctx, 'c = 3', P1(7, 3, 3)[0] - 10, P1(7, 3, 3)[1] + 4, { size: 14, color: C.GREY_B, align: 'right' });
        // 2v_1 + 3v_2 = v_3
        vec(ctx, ...O, ...P1(...ca(2, 0)), K.v, { width: 2, dash: [6, 4], u: p.path });
        vec(ctx, ...P1(...ca(2, 0)), ...P1(...ca(2, 3)), K.v, { width: 2, dash: [6, 4], u: clamp(p.path * 2 - 1) });
        fade(ctx, p.path, () => {
          parts(ctx, [['2', K.s], ['v_{1}', K.v]], P1(...ca(1.4, 0))[0] - 12, P1(...ca(1.4, 0))[1] + 14, { align: 'right' });
          parts(ctx, [['3', K.s], ['v_{2}', K.v]], P1(...ca(2, 1.5))[0] + 12, P1(...ca(2, 1.5))[1] + 6);
        });
        v3(ctx, P1, [0, 0, 0], a1, K.v, { width: 3.2 }); v3(ctx, P1, [0, 0, 0], a2, K.v, { width: 3.2 });
        tx(ctx, 'v_{1} = (2, 3, 1)', P1(...a1)[0] + 8, P1(...a1)[1] + 16, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'v_{2} = (1, -1, 2)', P1(...a2)[0] + 10, P1(...a2)[1] - 6, { size: 14.5, color: K.v, align: 'left' });
        v3(ctx, P1, [0, 0, 0], [7, 3, 8], K.bad, { width: 3 });
        dot(ctx, ...P1(7, 3, 8), K.hi, 6);
        tx(ctx, 'c = 8: v_{3} = (7, 3, 8) lies in the plane', P1(7, 3, 8)[0] + 10, P1(7, 3, 8)[1] - 14, { size: 14.5, color: K.hi, align: 'left' });
        fade(ctx, p.cross, () => {
          const m = P1(3.5, 1.5, 4);
          seg(ctx, m[0] - 12, m[1] - 12, m[0] + 12, m[1] + 12, K.bad, { width: 3 });
          seg(ctx, m[0] + 12, m[1] - 12, m[0] - 12, m[1] + 12, K.bad, { width: 3 });
          tx(ctx, 'span(v_{1}, v_{2}, v_{3}) = span(v_{1}, v_{2}): the same plane', 255, 456, { size: 14.5, color: K.U });
        });
      });
      fade(ctx, wt(p.v, 2), () => {
        sheet(ctx, P2, R2, K.U);
        axes3(ctx, P2, [6, 8, 8]);
        const O = P2(0, 0, 0);
        vec(ctx, ...O, ...P2(...cb(3, 0)), K.v, { width: 2, dash: [6, 4] });
        vec(ctx, ...P2(...cb(3, 0)), ...P2(...cb(3, 2)), K.v, { width: 2, dash: [6, 4] });
        parts(ctx, [['3', K.s], ['v_{1}', K.v]], P2(...cb(2.2, 0))[0] - 12, P2(...cb(2.2, 0))[1] + 4, { align: 'right' });
        parts(ctx, [['2', K.s], ['v_{2}', K.v]], P2(...cb(3, 1))[0] + 12, P2(...cb(3, 1))[1] + 14);
        v3(ctx, P2, [0, 0, 0], b1, K.v, { width: 3.2 }); v3(ctx, P2, [0, 0, 0], b2, K.v, { width: 3.2 });
        tx(ctx, 'v_{1}', P2(...b1)[0] + 10, P2(...b1)[1] + 2, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'v_{2}', P2(...b2)[0] - 4, P2(...b2)[1] + 18, { size: 15, color: K.v });
        v3(ctx, P2, [0, 0, 0], [15, 16, 17], K.bad, { width: 3 });
        dot(ctx, ...P2(15, 16, 17), K.hi, 6);
        tx(ctx, 'v_{3} = (15, 16, 17)', P2(15, 16, 17)[0] + 10, P2(15, 16, 17)[1] - 10, { size: 14.5, color: K.hi, align: 'left' });
      });
      // ---- right panel
      const x0 = 500, cx = x0 + 215;
      panel(ctx, x0, 56, 430, 410, { color: C.GREY_D });
      fade(ctx, wt(p.r, 0), () => {
        tx(ctx, 'Uniqueness and independence (2.15)', cx, 80, { size: 15, font: 'sans', color: K.v, bold: true });
        eq(ctx, 'v = #a_{1}#v_{1} + ... + #a_{m}#v_{m}', x0 + 40, 118, { size: 15.5 });
        eq(ctx, '   = #c_{1}#v_{1} + ... + #c_{m}#v_{m}', x0 + 40, 146, { size: 15.5 });
        eq(ctx, '0 = (#a_{1} - c_{1}#)v_{1} + ... + (#a_{m} - c_{m}#)v_{m}', x0 + 40, 184, { size: 15.5 });
        tx(ctx, 'independent: only 0 = 0v_{1} + ... + 0v_{m},', x0 + 40, 220, { size: 14.5, color: C.GREY_A, align: 'left' });
        tx(ctx, 'so a_{k} = c_{k} for every k', x0 + 40, 244, { size: 14.5, color: K.s, align: 'left' });
        seg(ctx, x0 + 20, 272, x0 + 410, 272, C.GREY_D, { width: 1 });
        tx(ctx, 'v_{1}, v_{2} independent: v = 2v_{1} + v_{2} is the', x0 + 40, 300, { size: 14.5, color: C.GREY_A, align: 'left' });
        tx(ctx, 'only way to reach (3, 4)', x0 + 40, 322, { size: 14.5, font: 'sans', color: C.GREY_A, align: 'left' });
        fade(ctx, p.dep, () => {
          tx(ctx, 'append v_{3} = v_{1} + v_{2}: now also v = v_{1} + v_{3},', x0 + 40, 360, { size: 14.5, color: K.bad, align: 'left' });
          tx(ctx, 'and the difference is', x0 + 40, 384, { size: 14.5, font: 'sans', color: K.bad, align: 'left' });
          eq(ctx, '0 = #1#v_{1} + #1#v_{2} - #1#v_{3}', x0 + 40, 414, { size: 15.5 });
          tx(ctx, 'a nontrivial representation of 0', x0 + 40, 442, { size: 14, font: 'sans', color: K.bad, align: 'left' });
        });
      });
      fade(ctx, wt(p.r, 1), () => {
        tx(ctx, 'Short lists (2.16-2.18)', cx, 80, { size: 15, font: 'sans', color: K.v, bold: true });
        tx(ctx, '( ) is independent (nothing to check)', x0 + 30, 112, { size: 14.5, color: C.GREY_A, align: 'left' });
        tx(ctx, 'v alone is independent iff v ≠ 0', x0 + 30, 138, { size: 14.5, color: C.GREY_A, align: 'left' });
        tx(ctx, 'u, w independent iff neither is a', x0 + 30, 164, { size: 14.5, color: C.GREY_A, align: 'left' });
        tx(ctx, 'scalar multiple of the other', x0 + 30, 186, { size: 14.5, font: 'sans', color: C.GREY_A, align: 'left' });
        seg(ctx, x0 + 20, 208, x0 + 410, 208, C.GREY_D, { width: 1 });
        tx(ctx, 'Example 2.18:  v_{3} = (7, 3, c)', cx, 232, { size: 15, color: C.GREY_A });
        const r = (y, k, col, vals, lab) => {
          tx(ctx, k, x0 + 96, y + 19, { size: 15.5, color: K.s, align: 'right' });
          slots(ctx, x0 + 106, y, vals, { color: col, cw: 46, ch: 36 });
          tx(ctx, lab, x0 + 270, y + 19, { size: 14.5, color: col, align: 'left' });
        };
        r(250, '2 ×', K.v, ['2', '3', '1'], 'v_{1}');
        r(292, '+ 3 ×', K.v, ['1', '-1', '2'], 'v_{2}');
        r(334, '- 1 ×', K.bad, ['7', '3', '8'], 'v_{3}, c = 8');
        seg(ctx, x0 + 100, 378, x0 + 260, 378, C.GREY_B, { width: 1.4 });
        r(386, '=', K.hi, ['0', '0', '0'], 'dependent');
        tx(ctx, '(7, 3, c) meets the plane only at c = 8', cx, 448, { size: 14, font: 'sans', color: K.U });
      });
      fade(ctx, wt(p.r, 2), () => {
        tx(ctx, 'Proof of the Linear Dependence Lemma (2.19)', cx, 80, { size: 15, font: 'sans', color: K.bad, bold: true });
        tx(ctx, 'coefficients of a nontrivial sum equal to 0:', cx, 112, { size: 14, font: 'sans', color: C.GREY_A });
        slots(ctx, x0 + 60, 128, ['a_{1}', '...', 'a_{k}', '0', '...', '0'], { color: j => (j === 2 ? K.hi : K.s), cw: 48, textColor: j => (j === 2 ? K.hi : K.s) });
        tx(ctx, 'k = largest index with a_{k} ≠ 0', x0 + 60 + 2 * 54 + 24, 188, { size: 14.5, color: K.hi });
        eq(ctx, 'v_{k} = -(#a_{1}/a_{k}#)v_{1} - ... - (#a_{k-1}/a_{k}#)v_{k-1}', cx, 230, { align: 'center', size: 15 });
        tx(ctx, 'so v_{k} ∈ span(v_{1}, ..., v_{k-1})', cx, 260, { size: 15, color: K.U });
        seg(ctx, x0 + 20, 286, x0 + 410, 286, C.GREY_D, { width: 1 });
        tx(ctx, 'In Example 2.18:', cx, 310, { size: 14.5, font: 'sans', color: C.GREY_A });
        slots(ctx, x0 + 145, 326, ['2', '3', '-1'], { color: j => (j === 2 ? K.hi : K.s), cw: 46, textColor: j => (j === 2 ? K.hi : K.s) });
        tx(ctx, 'k = 3, a_{3} = -1', x0 + 300, 345, { size: 14.5, color: K.hi, align: 'left' });
        eq(ctx, 'divide by #-1#:  v_{3} = #2#v_{1} + #3#v_{2}', cx, 398, { align: 'center', size: 15.5 });
        tx(ctx, 'the dashed path 2v_{1} + 3v_{2} ends at v_{3}', cx, 432, { size: 14.5, color: C.GREY_B });
      });
      fade(ctx, wt(p.r, 3), () => {
        tx(ctx, 'Deleting v_{k} keeps the span (2.19)', cx, 80, { size: 15, font: 'sans', color: K.bad, bold: true });
        eq(ctx, '#b_{1}#v_{1} + #b_{2}#v_{2} + #b_{3}#!v_{3}!', cx, 122, { align: 'center', size: 16 });
        eq(ctx, '= #b_{1}#v_{1} + #b_{2}#v_{2} + #b_{3}#(#2#v_{1} + #3#v_{2})', cx, 156, { align: 'center', size: 16 });
        eq(ctx, '= (#b_{1} + 2b_{3}#)v_{1} + (#b_{2} + 3b_{3}#)v_{2}', cx, 190, { align: 'center', size: 16 });
        tx(ctx, 'every combination avoids v_{3}, so the plane', cx, 232, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'span(v_{1}, v_{2}) is still the whole span', cx, 256, { size: 14.5, color: K.U });
        seg(ctx, x0 + 20, 284, x0 + 410, 284, C.GREY_D, { width: 1 });
        tx(ctx, 'Edge case k = 1:', cx, 314, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'v_{1} ∈ span( ) = {0}, so v_{1} = 0', cx, 344, { size: 15, color: K.hi });
        tx(ctx, 'and a 0 adds nothing to any span', cx, 372, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'span(0, v_{2}, ..., v_{m}) = span(v_{2}, ..., v_{m})', cx, 408, { size: 15, color: K.U });
      });
      fade(ctx, wt(p.r, 4), () => {
        tx(ctx, 'Example 2.21: the smallest such k', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        const rows = [
          ['k = 1', 'v_{1} = (1, 2, 3) ≠ 0', 'no', K.s],
          ['k = 2', 'v_{2} = (6, 5, 4) is not a multiple of v_{1}', 'no', K.s],
          ['k = 3', 'v_{3} = 3v_{1} + 2v_{2} ∈ span(v_{1}, v_{2})', 'yes', K.hi],
        ];
        rows.forEach(([k, d, ans, col], i) => {
          const y = 124 + 58 * i;
          band(ctx, x0 + 12, y - 20, 406, 44, i === 2 ? 1 : 0);
          tx(ctx, k, x0 + 24, y, { size: 15, color: col, align: 'left' });
          tx(ctx, d, x0 + 88, y, { size: 14, color: C.GREY_A, align: 'left' });
          tx(ctx, 'v_{k} in earlier span? ' + ans, x0 + 88, y + 20, { size: 13.5, color: col, align: 'left' });
        });
        eq(ctx, '#3#(1, 2, 3) + #2#(6, 5, 4)', cx, 312, { align: 'center', size: 15.5 });
        eq(ctx, '= (3 + 12, 6 + 10, 9 + 8) = @(15, 16, 17)@', cx, 340, { align: 'center', size: 15.5, base: C.GREY_A });
        tx(ctx, 'so k = 3 is the first index that works', cx, 384, { size: 14.5, font: 'sans', color: K.hi });
        tx(ctx, 'the list v_{1}, ..., v_{4} is dependent', cx, 412, { size: 14.5, color: C.GREY_A });
        tx(ctx, '(any 4 vectors in R^{3} are, by 2.23)', cx, 436, { size: 14, color: C.GREY_B });
      });
    }, { v: 0, dep: 1, path: 1, cross: 0, r: 0 });
    const n = F.note(s, 'Unique representation in span holds iff 0 has only the trivial representation 0 = 0v_{1} + ⋯ + 0v_{m}.');
    s.step('2.15: Subtracting two representations sum a<sub>k</sub> v<sub>k</sub> = sum c<sub>k</sub> v<sub>k</sub> gives sum (a<sub>k</sub> − c<sub>k</sub>)v<sub>k</sub> = 0', t => {
      t.set(L, { dep: 0 }); t.to(L, { dep: 1 }, { dur: 1, delay: 0.4 });
      F.say(t, n, 'Unique representation in span holds iff 0 has only the trivial representation 0 = 0v_{1} + ⋯ + 0v_{m}.');
    });
    s.step('2.16-2.18: () is independent; {v} indep ⇔ v ≠ 0; {u, w} indep ⇔ neither is a scalar multiple of the other', t => {
      t.to(L, { v: 1, r: 1, path: 0 }, { dur: 1 });
      F.say(t, n, 'Ex 2.18: 2(2,3,1) + 3(1,−1,2) − 1(7,3,8) = (0,0,0) → dependent iff c = 8.');
    });
    s.step('2.19 Proof of LDL: in nontrivial sum a<sub>1</sub> v<sub>1</sub> + ⋯ + a<sub>m</sub> v<sub>m</sub> = 0, pick the largest k with a<sub>k</sub> ≠ 0', t => {
      t.to(L, { r: 2 }, { dur: 0.8 });
      t.to(L, { path: 1 }, { dur: 1.2, delay: 0.3 });
      F.say(t, n, 'Divide by a_{k}: v_{k} = −(a_{1}/a_{k})v_{1} − … − (a_{k−1}/a_{k})v_{k−1} in span(v_{1}, …, v_{k−1}).');
    });
    s.step('2.19 Span preservation: substituting v<sub>k</sub> = Σ<sub>j&lt;k</sub> b<sub>j</sub> v<sub>j</sub> eliminates v<sub>k</sub> from every linear combination', t => {
      t.to(L, { r: 3, cross: 1 }, { dur: 0.8 });
      F.say(t, n, 'Edge case k = 1: v_{1} ∈ span(()) = {0} means v_{1} = 0, and dropping 0 leaves the span unchanged.');
    });
    s.step('2.21 Finding smallest k: v<sub>1</sub>=(1,2,3)≠0 (k≠1); v<sub>2</sub>=(6,5,4) not multiple of v<sub>1</sub> (k≠2)', t => {
      t.to(L, { v: 2, r: 4 }, { dur: 1 });
      F.say(t, n, 'At k = 3: (15,16,17) = 3(1,2,3) + 2(6,5,4), so k = 3 is the first index with v_{k} in the earlier span.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: the exchange proof of 2.22
  (function () {
    if (!document.getElementById('s-exchange-length-bound-222')) return;
    const s = new Scene('#s-exchange-length-bound-222');
    F.title(s, 'Section 2A (2.22-2.25): an independent list is never longer than a spanning list');
    // In R^3: u_1 = (1,1,0), u_2 = (0,1,1), u_3 = (1,0,1); w_1 = e_1, w_2 = e_2, w_3 = e_3, w_4 = (1,1,1).
    // LDL picks the first v_k in the span of the earlier ones: w_2 = u_1 - w_1, then w_3 = u_2 - u_1 + w_1,
    // then w_1 = (u_1 - u_2 + u_3)/2.
    const rows = [
      { lab: 'B_{0}', list: ['w1', 'w2', 'w3', 'w4'], ej: -1 },
      { lab: 'u_{1}, B_{0}', list: ['u1', 'w1', 'w2', 'w3', 'w4'], ej: 2, why: 'w_{2} = u_{1} - w_{1} ∈ span(u_{1}, w_{1})' },
      { lab: 'u_{2} into B_{1}', list: ['u1', 'u2', 'w1', 'w3', 'w4'], ej: 3, why: 'w_{3} = u_{2} - u_{1} + w_{1} ∈ span(u_{1}, u_{2}, w_{1})' },
      { lab: 'u_{3} into B_{2}', list: ['u1', 'u2', 'u3', 'w1', 'w4'], ej: 3, why: 'w_{1} = (u_{1} - u_{2} + u_{3})/2 ∈ span(u_{1}, u_{2}, u_{3})' },
    ];
    const L = F.layer(s, (ctx, p) => {
      const bx = 128, bw = 54, gap = 8, ys = [74, 154, 234, 314];
      const shown = [1, 1, p.r2, p.r3], strike = [0, p.e1, p.e2, p.e3];
      rows.forEach((r, i) => fade(ctx, shown[i], () => {
        const y = ys[i];
        tx(ctx, r.lab, bx - 14, y + 21, { size: 14.5, color: C.GREY_A, align: 'right' });
        r.list.forEach((nm, j) => {
          const isU = nm[0] === 'u', lab = nm[0] + '_{' + nm[1] + '}';
          const newU = i > 0 && nm === 'u' + i;
          vbox(ctx, bx + j * (bw + gap), y, lab, isU ? K.v : K.w, { w: bw, h: 40, strike: j === r.ej ? strike[i] : 0 });
          if (newU) seg(ctx, bx + j * (bw + gap) + 4, y + 46, bx + j * (bw + gap) + bw - 4, y + 46, K.hi, { width: 3 });
        });
        if (i === 0) tx(ctx, 'spans V = R^{3}, n = 4', bx + 4 * (bw + gap) + 6, y + 21, { size: 14.5, color: K.w, align: 'left' });
        else {
          tx(ctx, 'n + 1 = 5 vectors:', bx + 5 * (bw + gap) + 2, y + 11, { size: 13.5, font: 'sans', color: C.GREY_A, align: 'left' });
          tx(ctx, 'dependent', bx + 5 * (bw + gap) + 2, y + 31, { size: 13.5, font: 'sans', color: C.GREY_A, align: 'left' });
          fade(ctx, strike[i], () => tx(ctx, 'LDL ejects ' + r.why, bx, y + 62, { size: 14, color: K.bad, align: 'left' }));
        }
      }));
      // conclusion: each u pushed out a different w
      fade(ctx, p.fin, () => {
        const y = 404;
        panel(ctx, 40, y - 14, 520, 72, { color: K.s, fill: K.s, fillAlpha: 0.06, radius: 8 });
        eq(ctx, 'u_{1} ~ejects w_{2}~,  u_{2} ~ejects w_{3}~,  u_{3} ~ejects w_{1}~', 300, y + 8, { align: 'center', size: 15 });
        eq(ctx, 'w_{4} is left over:  #m = 3 ≤ 4 = n#', 300, y + 38, { align: 'center', size: 15.5 });
      });
      // right: the vectors, then the corollaries
      const x0 = 590, cx = x0 + 170;
      panel(ctx, x0, 56, 340, 176, { title: 'The two lists in R^{3}', color: C.GREY_C });
      eq(ctx, 'u_{1} = (1, 1, 0)', x0 + 20, 100, { size: 14.5 }); eq(ctx, 'w_{1} = (1, 0, 0)', x0 + 182, 100, { size: 14.5, base: K.w });
      eq(ctx, 'u_{2} = (0, 1, 1)', x0 + 20, 126, { size: 14.5 }); eq(ctx, 'w_{2} = (0, 1, 0)', x0 + 182, 126, { size: 14.5, base: K.w });
      eq(ctx, 'u_{3} = (1, 0, 1)', x0 + 20, 152, { size: 14.5 }); eq(ctx, 'w_{3} = (0, 0, 1)', x0 + 182, 152, { size: 14.5, base: K.w });
      eq(ctx, 'w_{4} = (1, 1, 1)', x0 + 182, 178, { size: 14.5, base: K.w });
      tx(ctx, 'independent, m = 3', x0 + 84, 208, { size: 13.5, font: 'sans', color: K.v });
      tx(ctx, 'spanning, n = 4', x0 + 254, 208, { size: 13.5, font: 'sans', color: K.w });
      fade(ctx, 0.45 + 0.55 * p.cor, () => {
        panel(ctx, x0, 246, 340, 220, { title: 'Corollaries (2.23-2.25)', color: K.s });
        tx(ctx, '2.23: e_{1}, e_{2}, e_{3} spans R^{3}, so an', cx, 292, { size: 14, color: C.GREY_A });
        tx(ctx, 'independent list there has length ≤ 3', cx, 312, { size: 14, color: C.GREY_A });
        tx(ctx, '2.24: e_{1}, ..., e_{4} is independent in R^{4},', cx, 344, { size: 14, color: C.GREY_A });
        tx(ctx, 'so a spanning list there has length ≥ 4', cx, 364, { size: 14, color: C.GREY_A });
        tx(ctx, '2.25: for U ≤ V, keep picking', cx, 396, { size: 14, color: C.GREY_A });
        tx(ctx, 'u_{k} ∈ U \\ span(u_{1}, ..., u_{k-1});', cx, 418, { size: 14, color: K.U });
        tx(ctx, 'each list is independent, so ≤ n picks', cx, 440, { size: 14, color: C.GREY_A });
      });
    }, { e1: 0, r2: 0, e2: 0, r3: 0, e3: 0, fin: 0, cor: 0 });
    const n = F.note(s, "Step 1 prepends u_{1} to w_{1}.w_{n} → dependent list of length n + 1, since u_{1} lies in span(w_{1}.w_{n}) = V.");
    s.step('2.22 Setup: let u<sub>1</sub>, …, u<sub>m</sub> be independent and w<sub>1</sub>, …, w<sub>n</sub> span V; prove m ≤ n', t => {
      F.say(t, n, "Step 1 prepends u_{1} to w_{1}.w_{n} → dependent list of length n + 1, since u_{1} lies in span(w_{1}.w_{n}) = V.");
    });
    s.step('2.22 Step 1 ejection: u<sub>1</sub> ≠ 0 cannot lie in span(()) = {0}, so LDL (2.19) ejects some w<sub>j</sub>', t => {
      t.to(L, { e1: 1 }, { dur: 0.8 });
      F.say(t, n, "Remaining length-n list B_{1} = (u_{1}, n-1 remaining w's) still spans V.");
    });
    s.step('2.22 Step k: insert u<sub>k</sub> right after u<sub>1</sub>.u<sub>k−1</sub> in B<sub>k−1</sub> → dependent length-(n+1) list', t => {
      t.to(L, { r2: 1 }, { dur: 0.7 });
      t.to(L, { e2: 1 }, { dur: 0.7, delay: 0.8 });
      F.say(t, n, 'Because u_{1}.u_{k} is independent, no u_{i} lies in the preceding span → LDL ejects some w instead.');
    });
    s.step("2.22 Conclusion: m insertions eject m distinct w's without exhausting them → m ≤ n", t => {
      t.to(L, { r3: 1 }, { dur: 0.6 });
      t.to(L, { e3: 1 }, { dur: 0.6, delay: 0.7 });
      t.to(L, { fin: 1 }, { dur: 0.7, delay: 1.3 });
      F.say(t, n, 'Purely algebraic proof: zero determinants, zero row-echelon pivot bookkeeping.');
    });
    s.step('2.23-2.25: Immediately 4 vectors in R<sup>3</sup> are dependent, 3 vectors cannot span R<sup>4</sup>', t => {
      t.to(L, { cor: 1 }, { dur: 0.8 });
      F.say(t, n, 'And greedily picking u_{k} ∈ U ∖ span(u_{1}.u_{k−1}) stops within n steps, so U is finite-dimensional.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: bases and unique coordinates
  (function () {
    if (!document.getElementById('s-basis-unique-coords-228')) return;
    const s = new Scene('#s-basis-unique-coords-228');
    F.title(s, 'Section 2B (2.26-2.29): a basis spans and is independent, so coordinates are unique');
    const b1 = [1, 2], b2 = [3, 5];
    const Pl = plane({ x: 30, y: 58, w: 450, h: 408, xr: [-2.5, 7.5], yr: [-1.2, 10], equal: false, ticks: { x: [2, 4, 6], y: [2, 4, 6, 8] } });
    // plane x + y + z = 0 with basis (1,-1,0), (1,0,-1); the point (2, 1, -3) = -1(1,-1,0) + 3(1,0,-1)
    const f1 = [1, -1, 0], f2 = [1, 0, -1], q = [2, 1, -3];
    const RA = rect3(f1, f2, [[0, 0, 0], f1, f2, q, [-1, 1, 0]], 1.3);
    const PA = cam(0.55, 0.7, [...RA, [3, 0, 0], [0, 3, 0], [0, 0, 3]], { x: 40, y: 70, w: 430, h: 380 });
    // span((1,2,-4), (7,-5,6)) in F^3 and the vector e_1 = (1, 0, 0) outside it
    const g1 = [1, 2, -4], g2 = [7, -5, 6];
    const RB = rect3(g1, g2, [[0, 0, 0], g1, g2], 1.5);
    const PB = cam(0.5, 0.6, [...RB, [4, 0, 0], [0, 4, 0], [0, 0, 5]], { x: 40, y: 70, w: 430, h: 380 });
    const L = F.layer(s, (ctx, p) => {
      const A = r => [Pl.X(r[0]), Pl.Y(r[1])];
      // ---- view 0: F^2 with the basis (1, 2), (3, 5)
      fade(ctx, wt(p.v, 0), () => {
        Pl.draw(ctx);
        ctx.save(); ctx.globalAlpha *= 0.07; ctx.fillStyle = K.U; ctx.fillRect(Pl.x, Pl.y, Pl.w, Pl.h); ctx.restore();
        poly(ctx, [A([0, 0]), A(b1), A([4, 7]), A(b2)], K.U, { fillAlpha: 0.25, width: 1.2 });
        const O = A([0, 0]);
        fade(ctx, p.path, () => {
          vec(ctx, ...O, ...A([2, 4]), K.v, { width: 2.2, dash: [6, 4], u: clamp(p.path * 2) });
          vec(ctx, ...A([2, 4]), ...A([5, 9]), K.v, { width: 2.2, dash: [6, 4], u: clamp(p.path * 2 - 1) });
          parts(ctx, [['2', K.s], ['v_{1}', K.v]], Pl.X(1.4) - 10, Pl.Y(3) - 4, { align: 'right' });
          parts(ctx, [['1', K.s], ['v_{2}', K.v]], Pl.X(3.6) + 10, Pl.Y(6.4) + 8);
          dot(ctx, ...A([5, 9]), K.hi, 6);
          tx(ctx, 'v = (5, 9)', Pl.X(5) + 10, Pl.Y(9) - 4, { size: 15, color: K.hi, align: 'left' });
        });
        fade(ctx, p.zero, () => {
          dot(ctx, ...O, K.hi, 7);
          tx(ctx, '0 = 0v_{1} + 0v_{2} only', O[0] - 10, O[1] + 20, { size: 14.5, color: K.hi, align: 'right' });
        });
        vec(ctx, ...O, ...A(b1), K.v, { width: 3.4 }); tx(ctx, 'v_{1} = (1, 2)', Pl.X(1) - 12, Pl.Y(2) + 2, { size: 15, color: K.v, align: 'right' });
        vec(ctx, ...O, ...A(b2), K.v, { width: 3.4 }); tx(ctx, 'v_{2} = (3, 5)', Pl.X(3) + 10, Pl.Y(5) + 6, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'span(v_{1}, v_{2}) = F^{2}', Pl.X(7.3), Pl.Y(0.6), { size: 15, color: K.U, align: 'right' });
      });
      // ---- view 1: the plane x + y + z = 0
      fade(ctx, wt(p.v, 1), () => {
        sheet(ctx, PA, RA, K.U, 0.14);
        axes3(ctx, PA, [2.5, 2.5, 2.5]);
        const O = PA(0, 0, 0);
        vec(ctx, ...O, ...PA(-1, 1, 0), K.v, { width: 2, dash: [6, 4] });
        vec(ctx, ...PA(-1, 1, 0), ...PA(...q), K.v, { width: 2, dash: [6, 4] });
        v3(ctx, PA, [0, 0, 0], f1, K.v, { width: 3.2 }); v3(ctx, PA, [0, 0, 0], f2, K.v, { width: 3.2 });
        lab3(ctx, PA, f1, '(1, -1, 0)', K.v); lab3(ctx, PA, f2, '(1, 0, -1)', K.v);
        parts(ctx, [['-1', K.s], ['(1, -1, 0)', K.v]], PA(-1, 1, 0)[0] + 10, PA(-1, 1, 0)[1] - 8);
        dot(ctx, ...PA(...q), K.hi, 6);
        tx(ctx, '(2, 1, -3) = -1(1, -1, 0) + 3(1, 0, -1)', PA(...q)[0] - 6, PA(...q)[1] + 22, { size: 14.5, color: K.hi });
        tx(ctx, 'x + y + z = 0', PA(...RA[2])[0], PA(...RA[2])[1] - 12, { size: 15, color: K.U });
      });
      // ---- view 2: an independent list that misses part of F^3
      fade(ctx, wt(p.v, 2), () => {
        sheet(ctx, PB, RB, K.U, 0.14);
        axes3(ctx, PB, [4, 4, 5]);
        v3(ctx, PB, [0, 0, 0], g1, K.v, { width: 3.2 }); v3(ctx, PB, [0, 0, 0], g2, K.v, { width: 3.2 });
        lab3(ctx, PB, g1, '(1, 2, -4)', K.v); lab3(ctx, PB, g2, '(7, -5, 6)', K.v);
        v3(ctx, PB, [0, 0, 0], [3, 0, 0], K.bad, { width: 3 });
        lab3(ctx, PB, [3, 0, 0], '(3, 0, 0): off the plane', K.bad);
        tx(ctx, 'span((1, 2, -4), (7, -5, 6)): a plane, not F^{3}', 255, 458, { size: 14.5, color: K.U });
      });
      // ---- right panel
      const x0 = 500, cx = x0 + 215;
      panel(ctx, x0, 56, 430, 410, { color: C.GREY_D });
      fade(ctx, wt(p.r, 0), () => {
        tx(ctx, 'A basis: independent and spanning (2.26)', cx, 80, { size: 15, font: 'sans', color: K.v, bold: true });
        const rows = [
          ['(1, 2)', 'independent, but spans only a line', 'too short', K.bad, 0],
          ['(1, 2), (3, 5)', 'independent and spans F^{2}', 'a basis', K.hi, 1],
          ['(1, 2), (3, 5), (4, 13)', 'spans F^{2}, but dependent', 'too long', K.bad, 0],
        ];
        rows.forEach(([l, d, v, col, h], i) => {
          const y = 118 + 64 * i;
          band(ctx, x0 + 12, y - 18, 406, 52, h);
          tx(ctx, l, x0 + 28, y, { size: 15, color: K.v, align: 'left' });
          tx(ctx, v, x0 + 410, y, { size: 14.5, font: 'sans', color: col, align: 'right' });
          tx(ctx, d, x0 + 28, y + 22, { size: 14, color: C.GREY_A, align: 'left' });
        });
        seg(ctx, x0 + 20, 318, x0 + 410, 318, C.GREY_D, { width: 1 });
        tx(ctx, 'smallest case: ( ) is a basis of {0}', cx, 346, { size: 15, color: K.hi });
        tx(ctx, 'span( ) = {0}, and ( ) is independent', cx, 374, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'spanning pushes a list to be long enough,', cx, 414, { size: 14, font: 'sans', color: C.GREY_B });
        tx(ctx, 'independence keeps it short enough', cx, 436, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, wt(p.r, 1), () => {
        tx(ctx, 'Standard bases (2.27)', cx, 80, { size: 15, font: 'sans', color: K.v, bold: true });
        tx(ctx, 'F^{n}:', x0 + 60, 129, { size: 15, color: C.GREY_A, align: 'right' });
        ['e_{1}', 'e_{2}', '...', 'e_{n}'].forEach((m, i) => vbox(ctx, x0 + 72 + 62 * i, 110, m, K.v, { w: 54, h: 38 }));
        tx(ctx, 'length n', x0 + 410, 129, { size: 14.5, font: 'sans', color: K.s, align: 'right' });
        tx(ctx, 'P_{m}:', x0 + 60, 189, { size: 15, color: C.GREY_A, align: 'right' });
        ['1', 'z', 'z^{2}', '...', 'z^{m}'].forEach((m, i) => vbox(ctx, x0 + 72 + 48 * i, 170, m, K.p, { w: 42, h: 38 }));
        tx(ctx, 'length m + 1', x0 + 410, 189, { size: 14.5, font: 'sans', color: K.s, align: 'right' });
        seg(ctx, x0 + 20, 228, x0 + 410, 228, C.GREY_D, { width: 1 });
        tx(ctx, '2.27(f): the plane x + y + z = 0 in F^{3}', cx, 254, { size: 15, color: K.U });
        tx(ctx, 'every point is (x, y, -x - y), and', cx, 286, { size: 14.5, color: C.GREY_A });
        eq(ctx, '(x, y, -x - y) = #-y#(1, -1, 0) + #(x + y)#(1, 0, -1)', cx, 316, { align: 'center', size: 15 });
        eq(ctx, 'e.g. x = 2, y = 1:  (2, 1, -3) = #-1#(1, -1, 0) + #3#(1, 0, -1)', cx, 350, { align: 'center', size: 14, base: C.GREY_A });
        tx(ctx, 'the two vectors are independent (not multiples),', cx, 392, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'so they are a basis of the plane: length 2', cx, 414, { size: 14, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, wt(p.r, 2), () => {
        tx(ctx, 'Two ways to fail (2.27 c, d)', cx, 80, { size: 15, font: 'sans', color: K.bad, bold: true });
        tx(ctx, '(c) (1, 2, -4), (7, -5, 6): independent,', x0 + 24, 112, { size: 14.5, color: C.GREY_A, align: 'left' });
        tx(ctx, 'but its span is only a plane in F^{3}', x0 + 24, 134, { size: 14.5, color: K.bad, align: 'left' });
        seg(ctx, x0 + 20, 156, x0 + 410, 156, C.GREY_D, { width: 1 });
        tx(ctx, '(d) (1, 2), (3, 5), (4, 13) spans F^{2}', x0 + 24, 180, { size: 14.5, color: C.GREY_A, align: 'left' });
        const Q = plane({ x: x0 + 20, y: 196, w: 150, h: 262, xr: [-1, 5], yr: [-1, 14], equal: true, grid: false, ticks: { x: [4], y: [5, 13] } });
        Q.draw(ctx);
        const O = [Q.X(0), Q.Y(0)];
        vec(ctx, ...O, Q.X(1), Q.Y(2), K.v, { width: 2.6, head: 8 }); vec(ctx, ...O, Q.X(3), Q.Y(5), K.v, { width: 2.6, head: 8 });
        vec(ctx, ...O, Q.X(4), Q.Y(13), K.bad, { width: 2.6, head: 8 });
        tx(ctx, '(4, 13)', Q.X(4) - 6, Q.Y(13) - 4, { size: 13.5, color: K.bad, align: 'right' });
        tx(ctx, '(3, 5)', Q.X(3) + 6, Q.Y(5) + 4, { size: 13.5, color: K.v, align: 'left' });
        tx(ctx, '(1, 2)', Q.X(1) - 6, Q.Y(2) - 2, { size: 13.5, color: K.v, align: 'right' });
        eq(ctx, '#19#(1, 2) = (19, 38)', x0 + 196, 240, { size: 15 });
        eq(ctx, '#-5#(3, 5) = (-15, -25)', x0 + 196, 270, { size: 15 });
        seg(ctx, x0 + 196, 288, x0 + 400, 288, C.GREY_B, { width: 1.2 });
        eq(ctx, 'sum: !(4, 13)!', x0 + 196, 308, { size: 15, base: C.GREY_A });
        tx(ctx, 'so (4, 13) is already in', x0 + 196, 350, { size: 14, font: 'sans', color: C.GREY_A, align: 'left' });
        tx(ctx, 'span((1, 2), (3, 5)):', x0 + 196, 372, { size: 14.5, color: C.GREY_A, align: 'left' });
        tx(ctx, 'the list is dependent', x0 + 196, 396, { size: 14, font: 'sans', color: K.bad, align: 'left' });
        tx(ctx, '(3, 5) and (1, 2) alone: a basis', x0 + 196, 432, { size: 14, font: 'sans', color: K.hi, align: 'left' });
      });
      fade(ctx, wt(p.r, 3), () => {
        tx(ctx, 'Basis ⇒ unique coordinates (2.28)', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        tx(ctx, 'existence: v_{1}, ..., v_{n} spans V, so', x0 + 30, 116, { size: 14.5, color: C.GREY_A, align: 'left' });
        eq(ctx, 'v = #a_{1}#v_{1} + ... + #a_{n}#v_{n}', cx, 146, { align: 'center', size: 16 });
        tx(ctx, 'uniqueness: if also v = c_{1}v_{1} + ... + c_{n}v_{n},', x0 + 30, 184, { size: 14.5, color: C.GREY_A, align: 'left' });
        eq(ctx, '0 = (#a_{1} - c_{1}#)v_{1} + ... + (#a_{n} - c_{n}#)v_{n}', cx, 216, { align: 'center', size: 16 });
        tx(ctx, 'independence: every a_{k} - c_{k} = 0', cx, 250, { size: 15, color: K.s });
        seg(ctx, x0 + 20, 276, x0 + 410, 276, C.GREY_D, { width: 1 });
        tx(ctx, 'In the picture:', cx, 302, { size: 14.5, font: 'sans', color: C.GREY_A });
        eq(ctx, '(5, 9) = #2#(1, 2) + #1#(3, 5)', cx, 334, { align: 'center', size: 16 });
        tx(ctx, 'coordinates (2, 1) and no others', cx, 366, { size: 15, color: K.hi });
        tx(ctx, '(a_{1} + 3a_{2} = 5 and 2a_{1} + 5a_{2} = 9 force a_{1} = 2, a_{2} = 1)', cx, 400, { size: 13.5, color: C.GREY_B });
      });
      fade(ctx, wt(p.r, 4), () => {
        tx(ctx, 'Unique coordinates ⇒ basis (2.28)', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        tx(ctx, 'every v has a representation:', x0 + 30, 120, { size: 14.5, font: 'sans', color: C.GREY_A, align: 'left' });
        tx(ctx, 'so v_{1}, ..., v_{n} spans V', x0 + 60, 146, { size: 15, color: K.U, align: 'left' });
        tx(ctx, 'take v = 0: one representation is', x0 + 30, 194, { size: 14.5, font: 'sans', color: C.GREY_A, align: 'left' });
        eq(ctx, '0 = #0#v_{1} + ... + #0#v_{n}', cx, 224, { align: 'center', size: 16 });
        tx(ctx, 'if also 0 = a_{1}v_{1} + ... + a_{n}v_{n}, uniqueness', x0 + 30, 262, { size: 14.5, color: C.GREY_A, align: 'left' });
        tx(ctx, 'forces every a_{k} = 0', x0 + 60, 288, { size: 15, color: K.s, align: 'left' });
        tx(ctx, 'so v_{1}, ..., v_{n} is independent', x0 + 60, 316, { size: 15, color: K.U, align: 'left' });
        seg(ctx, x0 + 20, 344, x0 + 410, 344, C.GREY_D, { width: 1 });
        tx(ctx, 'spanning + independent = basis', cx, 376, { size: 15.5, color: K.hi });
        tx(ctx, 'in F^{2}: the origin is reached only as 0v_{1} + 0v_{2}', cx, 414, { size: 14, color: C.GREY_A });
      });
    }, { v: 0, r: 0, path: 0, zero: 0 });
    const n = F.note(s, 'Notice () is a basis of {0} because span(()) = {0} and () is linearly independent.');
    s.step('2.26: A basis balances two opposing forces: big enough to span V, small enough to be independent', t => {
      F.say(t, n, 'Notice () is a basis of {0} because span(()) = {0} and () is linearly independent.');
    });
    s.step('2.27(a,g): Standard basis e<sub>1</sub>.e<sub>n</sub> of F<sup>n</sup> has length n; standard basis 1, z, …, z<sup>m</sup> of P<sub>m</sub>(F) has length m + 1', t => {
      t.to(L, { v: 1, r: 1 }, { dur: 1 });
      F.say(t, n, '2.27(f): On plane x + y + z = 0 in F^{3}, (x, y, −x-y) = −y(1,−1,0) + (x+y)(1,0,−1).');
    });
    s.step('2.27(c,d) Non-bases: (1,2,−4),(7,−5,6) is independent in F<sup>3</sup> but misses span', t => {
      t.to(L, { v: 2, r: 2 }, { dur: 1 });
      F.say(t, n, 'Conversely (1,2),(3,5),(4,13) spans F^{2} but is dependent since (4,13) = 19(1,2) − 5(3,5).');
    });
    s.step('2.28 Forward (Basis ⇒ Unique Coords): spanning gives existence of v = sum a<sub>k</sub> v<sub>k</sub>', t => {
      t.to(L, { v: 0, r: 3 }, { dur: 1 });
      t.to(L, { path: 1 }, { dur: 1.2, delay: 0.6 });
      F.say(t, n, 'Subtracting v = sum c_{k} v_{k} gives sum (a_{k} − c_{k})v_{k} = 0 → independence forces a_{k} = c_{k}.');
    });
    s.step('2.28 Reverse (Unique Coords ⇒ Basis): existence for all v gives spanning', t => {
      t.to(L, { r: 4, zero: 1, path: 0.35 }, { dur: 0.9 });
      F.say(t, n, 'Uniqueness at v = 0 forces 0 = sum a_{k} v_{k} to match 0 = sum 0 v_{k} → a_{k} = 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: reducing a spanning list to a basis
  (function () {
    if (!document.getElementById('s-spanning-reduction-230')) return;
    const s = new Scene('#s-spanning-reduction-230');
    F.title(s, 'Section 2B (2.30-2.31): trimming the spanning list (1, 2), (3, 6), (4, 7), (5, 9) to a basis');
    const Pl = plane({ x: 30, y: 58, w: 450, h: 408, xr: [-0.4, 5.7], yr: [-0.6, 9.8], equal: false, ticks: { x: [2, 4], y: [2, 4, 6, 8] } });
    const V = [[1, 2], [3, 6], [4, 7], [5, 9]];
    const L = F.layer(s, (ctx, p) => {
      Pl.draw(ctx);
      const A = r => [Pl.X(r[0]), Pl.Y(r[1])], O = A([0, 0]);
      // the span so far: a line after step 1, the whole plane after step 3
      fade(ctx, p.all, () => { ctx.save(); ctx.globalAlpha *= 0.12; ctx.fillStyle = K.U; ctx.fillRect(Pl.x, Pl.y, Pl.w, Pl.h); ctx.restore(); });
      fade(ctx, p.k1 * (1 - 0.6 * p.all), () => lineThru(ctx, Pl, [1, 2], K.U, { width: 5 }));
      fade(ctx, p.k1, () => tx(ctx, 'span((1, 2))', Pl.X(0.75) + 12, Pl.Y(0.9), { size: 14.5, color: K.U, align: 'left' }));
      fade(ctx, p.all, () => tx(ctx, 'span((1, 2), (4, 7)) = F^{2}', Pl.X(5.6), Pl.Y(0.5), { size: 15, color: K.U, align: 'right' }));
      // v_4 = v_1 + v_3 as a parallelogram
      fade(ctx, p.k4, () => {
        seg(ctx, ...A([1, 2]), ...A([5, 9]), K.bad, { dash: [4, 4], width: 1.5 });
        seg(ctx, ...A([4, 7]), ...A([5, 9]), K.bad, { dash: [4, 4], width: 1.5 });
      });
      const col = [K.v, p.k2 > 0.5 ? K.bad : C.GREY_B, p.k3 > 0.5 ? K.v : C.GREY_B, p.k4 > 0.5 ? K.bad : C.GREY_B];
      const wd = [3.4, 2.4, p.k3 > 0.5 ? 3.4 : 2.4, 2.4];
      const labs = ['v_{1}', 'v_{2}', 'v_{3}', 'v_{4}'];
      const off = [[-12, -2, 'right'], [-12, -6, 'right'], [12, 8, 'left'], [-12, -4, 'right']];
      // draw v_2 first so v_1 stays on top of the shared line
      [3, 2, 1, 0].forEach(i => {
        fade(ctx, i === 1 ? 1 - 0.5 * p.k5 : i === 3 ? 1 - 0.5 * p.k5 : 1, () => {
          vec(ctx, ...O, ...A(V[i]), col[i], { width: wd[i] });
          dot(ctx, ...A(V[i]), col[i], 3.5);
          tx(ctx, labs[i], Pl.X(V[i][0]) + off[i][0], Pl.Y(V[i][1]) + off[i][1], { size: 15, color: col[i], align: off[i][2] });
        });
      });
      fade(ctx, p.k2, () => tx(ctx, 'on the line: deleted', Pl.X(3) - 12, Pl.Y(6) + 16, { size: 14, color: K.bad, align: 'right' }));
      fade(ctx, p.k3, () => tx(ctx, 'off the line: kept', Pl.X(4) + 12, Pl.Y(7) + 28, { size: 14, color: K.v, align: 'left' }));
      fade(ctx, p.k4, () => tx(ctx, 'v_{4} = v_{1} + v_{3}: deleted', Pl.X(5) - 12, Pl.Y(9) + 16, { size: 14, color: K.bad, align: 'right' }));
      // right: the list and the verdicts
      const x0 = 500, cx = x0 + 215;
      panel(ctx, x0, 56, 430, 410, { color: C.GREY_D, title: 'Left to right: delete v_{k} if v_{k} ∈ span(earlier kept)', titleColor: C.GREY_A });
      const ks = [p.k1, p.k2, p.k3, p.k4];
      const test = ['v_{1} ≠ 0', '(3, 6) = 3(1, 2)', '4 · 2 = 8 ≠ 7 = 7 · 1', '(5, 9) = (1, 2) + (4, 7)'];
      const keep = [1, 0, 1, 0];
      V.forEach((v, i) => {
        const y = 100 + 58 * i;
        band(ctx, x0 + 10, y - 6, 410, 52, wt(p.cur, i));
        vbox(ctx, x0 + 22, y, 'v_{' + (i + 1) + '}', keep[i] || ks[i] < 0.5 ? K.v : K.bad, { w: 50, h: 40, strike: keep[i] ? 0 : ks[i] });
        tx(ctx, '(' + v[0] + ', ' + v[1] + ')', x0 + 112, y + 21, { size: 15, color: C.GREY_A });
        fade(ctx, ks[i], () => {
          tx(ctx, test[i], x0 + 160, y + 21, { size: 14.5, color: C.GREY_A, align: 'left' });
          tx(ctx, keep[i] ? 'Keep' : 'Delete', x0 + 410, y + 21, { size: 14.5, font: 'sans', color: keep[i] ? K.s : K.bad, align: 'right', bold: true });
        });
      });
      fade(ctx, p.k4 * (1 - p.k5), () => {
        tx(ctx, 'survivors (1, 2), (4, 7): none is in the span', cx, 360, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'of earlier survivors, so they are independent', cx, 382, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'and still span F^{2}: a basis', cx, 412, { size: 15, color: K.hi });
      });
      fade(ctx, p.k5, () => {
        const y = 372, bx = [x0 + 12, x0 + 146, x0 + 280];
        const lab = [['finite-dim V', 'spanning list (2.9)'], ['run 2.30', 'drop redundant v_{k}'], ['a basis of V', '(2.31)']];
        lab.forEach(([a, b], i) => {
          panel(ctx, bx[i], y - 22, 128, 60, { color: i === 2 ? K.hi : K.U, radius: 8 });
          tx(ctx, a, bx[i] + 64, y - 2, { size: 14.5, color: i === 2 ? K.hi : K.U });
          tx(ctx, b, bx[i] + 64, y + 20, { size: 13, color: C.GREY_A });
          if (i < 2) vec(ctx, bx[i] + 129, y + 8, bx[i + 1] - 1, y + 8, C.GREY_B, { width: 2, head: 6 });
        });
        tx(ctx, 'every finite-dimensional vector space has a basis', cx, 438, { size: 14.5, font: 'sans', color: K.hi });
      });
    }, { k1: 1, k2: 0, k3: 0, k4: 0, k5: 0, all: 0, cur: 0 });
    const n = F.note(s, 'Span so far is the line span((1, 2)) in F^{2}.');
    s.step('2.30 Algorithm Step 1: keep v<sub>1</sub> iff v<sub>1</sub> ≠ 0; here v<sub>1</sub> = (1, 2) ≠ (0, 0) is kept', t => {
      t.set(L, { k1: 0 }); t.to(L, { k1: 1 }, { dur: 0.9 });
      F.say(t, n, 'Span so far is the line span((1, 2)) in F^{2}.');
    });
    s.step('2.30 Step 2: test v<sub>2</sub> = (3, 6) against span((1, 2)); since (3, 6) = 3·(1, 2), delete v<sub>2</sub>', t => {
      t.to(L, { k2: 1, cur: 1 }, { dur: 0.8 });
      F.say(t, n, 'By LDL (2.19), deleting a vector in the preceding span preserves the total span.');
    });
    s.step('2.30 Step 3: test v<sub>3</sub> = (4, 7) against span((1, 2)); 4·2 ≠ 7·1 → not in span, keep v<sub>3</sub>', t => {
      t.to(L, { k3: 1, cur: 2 }, { dur: 0.8 });
      t.to(L, { all: 1 }, { dur: 0.8, delay: 0.6 });
      F.say(t, n, 'Kept prefix (1, 2), (4, 7) now spans all of F^{2}.');
    });
    s.step('2.30 Step 4: test v<sub>4</sub> = (5, 9) against span((1,2),(4,7)); (5,9) = (1,2)+(4,7) → delete v<sub>4</sub>', t => {
      t.to(L, { k4: 1, cur: 3 }, { dur: 0.9 });
      F.say(t, n, 'No surviving vector lies in the span of earlier survivors → by 2.19 they are independent, a basis.');
    });
    s.step('2.31 Immediate Corollary: every finite-dimensional V has a spanning list (2.9)', t => {
      t.to(L, { k5: 1, cur: 5 }, { dur: 0.9 });
      F.say(t, n, 'Running 2.30 trims that spanning list into a basis of V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 6: extending to a basis, complements
  (function () {
    if (!document.getElementById('s-extension-direct-sum-232-233')) return;
    const s = new Scene('#s-extension-direct-sum-232-233');
    F.title(s, 'Section 2B (2.32-2.33): extending an independent list, and a complement W with V = U ⊕ W');
    // U = span((2,3,4), (9,6,8)) = {4y = 3z}; e_1 = (-2u_1 + u_2)/5 lies in U, e_2 does not; v = (2,5,4) = u_1 + 2e_2.
    const u1 = [2, 3, 4], u2 = [9, 6, 8], vv = [2, 5, 4];
    const RU = rect3([1, 0, 0], [0, 3, 4], [[0, 0, 0], u1, u2, [-1, 0, 0]], 0.8);
    const P = cam(-0.9, 0.45, [...RU, [0, 7, 0], [0, -4, 0], vv, [0, 0, 3]], { x: 110, y: 76, w: 395, h: 376 });
    const L = F.layer(s, (ctx, p) => {
      sheet(ctx, P, RU, K.U, 0.1 + 0.08 * p.U);
      const O = P(0, 0, 0);
      // W = span(e_2): the y-axis direction
      fade(ctx, p.W, () => {
        seg(ctx, ...P(0, 0, 0), ...P(0, 2.5, 0), K.w, { width: 2.4, dash: [7, 5] });
        seg(ctx, ...P(0, -4, 0), ...P(0, 0, 0), K.w, { width: 4 });
        tx(ctx, 'W = span(e_{2})', P(0, -4, 0)[0] + 4, P(0, -4, 0)[1] + 20, { size: 15, color: K.w, align: 'left' });
      });
      { const m = RU.map(r => P(...r)).sort((a, b) => a[1] - b[1])[0]; tx(ctx, 'U = span(u_{1}, u_{2})', m[0], m[1] - 12, { size: 15, color: K.U }); }
      v3(ctx, P, [0, 0, 0], u1, K.v, { width: 3.2 }); v3(ctx, P, [0, 0, 0], u2, K.v, { width: 3.2 });
      lab3(ctx, P, u1, 'u_{1} = (2, 3, 4)', K.v); lab3(ctx, P, u2, 'u_{2} = (9, 6, 8)', K.v);
      // e_1, e_2, e_3 are tiny next to u_2 = (9, 6, 8): draw them in the main view and in a zoomed inset
      const eCol = i => (i === 1 ? K.w : p.red > 0.5 ? K.bad : K.w);
      const drawE = (Q, lab) => [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((e, i) => {
        fade(ctx, i === 1 ? 1 : 1 - 0.55 * p.red, () => {
          vec(ctx, ...Q(0, 0, 0), ...Q(...e), eCol(i), { width: lab ? 3 : 2.4, head: lab ? 10 : 6 });
          if (lab) {
            const a = Q(0, 0, 0), b = Q(...e), d = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
            tx(ctx, 'e_{' + (i + 1) + '}', b[0] + (b[0] - a[0]) / d * 14, b[1] + (b[1] - a[1]) / d * 14 + 5, { size: 15, color: eCol(i) });
          }
        });
      });
      drawE(P, false);
      {
        const ix = 34, iy = 64, iw = 168, ih = 150, k = 2.3, c = [ix + iw / 2 - 6, iy + ih / 2 + 14];
        const Z = (x, y, z) => { const q = P(x, y, z); return [c[0] + (q[0] - O[0]) * k, c[1] + (q[1] - O[1]) * k]; };
        seg(ctx, O[0] - 16, O[1] - 16, ix + iw, iy + ih, C.GREY_C, { width: 1, dash: [3, 4] });
        ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1; ctx.strokeRect(O[0] - 16, O[1] - 16, 32, 32); ctx.restore();
        ctx.save(); ctx.beginPath(); ctx.rect(ix + 2, iy + 2, iw - 4, ih - 4); ctx.clip();
        ctx.fillStyle = 'rgba(0,0,0,0.85)'; ctx.fillRect(ix, iy, iw, ih);
        sheet(ctx, Z, RU, K.U, 0.14 + 0.08 * p.U);
        fade(ctx, p.W, () => seg(ctx, ...Z(0, -3, 0), ...Z(0, 3, 0), K.w, { width: 3 }));
        drawE(Z, true);
        fade(ctx, p.cap, () => dot(ctx, ...Z(0, 0, 0), K.hi, 4));
        ctx.restore();
        panel(ctx, ix, iy, iw, ih, { color: C.GREY_C, radius: 4 });
        tx(ctx, 'near 0, enlarged', ix + iw / 2, iy + ih + 14, { size: 13, font: 'sans', color: C.GREY_B });
      }
      fade(ctx, p.red, () => {
        tx(ctx, 'e_{1} = (-2u_{1} + u_{2})/5 lies in U', 36, 462, { size: 14.5, color: K.bad, align: 'left' });
      });
      // v = u_1 + 2e_2
      fade(ctx, p.sum, () => {
        vec(ctx, ...P(...u1), ...P(...vv), K.w, { width: 2.4, dash: [6, 4] });
        vec(ctx, ...O, ...P(...vv), K.hi, { width: 2.6 });
        dot(ctx, ...P(...vv), K.hi, 5);
        lab3(ctx, P, vv, 'v = (2, 5, 4) = u_{1} + 2e_{2}', K.hi, { align: 'right', dx: -22, dy: -14 });
      });
      fade(ctx, p.cap, () => {
        dot(ctx, ...O, K.hi, 8, { hollow: true }); dot(ctx, ...O, K.hi, 4);
        tx(ctx, 'U ∩ W = {0}', O[0] - 14, O[1] - 10, { size: 15, color: K.hi, align: 'right' });
      });
      // right panel
      const x0 = 520, cx = x0 + 205;
      panel(ctx, x0, 56, 410, 410, { color: C.GREY_D });
      const names = ['u_{1}', 'u_{2}', 'e_{1}', 'e_{2}', 'e_{3}'];
      names.forEach((m, i) => vbox(ctx, x0 + 30 + 72 * i, 76, m, i < 2 ? K.v : (i === 3 ? K.w : (p.red > 0.5 ? K.bad : K.w)), { w: 62, h: 40, strike: i === 2 || i === 4 ? p.red : 0 }));
      tx(ctx, 'independent u\'s', x0 + 96, 134, { size: 13.5, font: 'sans', color: K.v });
      tx(ctx, 'spanning list e_{1}, e_{2}, e_{3}', x0 + 282, 134, { size: 13.5, color: K.w });
      seg(ctx, x0 + 20, 152, x0 + 390, 152, C.GREY_D, { width: 1 });
      fade(ctx, wt(p.r, 0), () => {
        tx(ctx, '2.32: put the spanning list after the u\'s', cx, 182, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'the combined list spans V (the e\'s alone do)', cx, 208, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'then run the reduction 2.30 on it', cx, 246, { size: 15, color: K.U });
        tx(ctx, 'u_{1}, u_{2} come first; it only tests vectors', cx, 290, { size: 14, color: C.GREY_B });
        tx(ctx, 'against the span of the vectors before them', cx, 312, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, wt(p.r, 1), () => {
        tx(ctx, 'u_{2} ∉ span(u_{1}): kept (u\'s are independent)', cx, 182, { size: 14.5, color: K.v });
        tx(ctx, 'e_{1} = (-2u_{1} + u_{2})/5: deleted', cx, 212, { size: 14.5, color: K.bad });
        tx(ctx, 'e_{2} ∉ U = {4y = 3z}: kept', cx, 242, { size: 14.5, color: K.w });
        tx(ctx, 'e_{3}: u_{1}, u_{2}, e_{2} already span R^{3}: deleted', cx, 272, { size: 14.5, color: K.bad });
        tx(ctx, 'basis: (2, 3, 4), (9, 6, 8), e_{2}', cx, 318, { size: 15.5, color: K.hi });
        tx(ctx, 'no u_{i} is ever deleted, since u_{i} ∉ span(u_{1}, ..., u_{i-1})', cx, 356, { size: 13.5, color: C.GREY_B });
      });
      fade(ctx, wt(p.r, 2), () => {
        tx(ctx, '2.33: U ≤ V is finite-dimensional (2.25)', cx, 182, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'basis of U: u_{1}, u_{2}', cx, 210, { size: 15, color: K.v });
        tx(ctx, 'extended by 2.32: u_{1}, u_{2}, e_{2}', cx, 240, { size: 15, color: C.GREY_A });
        tx(ctx, 'W = span(e_{2}), the added vectors', cx, 280, { size: 15.5, color: K.w });
        tx(ctx, 'a line through 0 that leaves the plane U', cx, 308, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, wt(p.r, 3), () => {
        tx(ctx, 'V = U + W: expand v in the basis', cx, 182, { size: 14.5, font: 'sans', color: C.GREY_A });
        eq(ctx, 'v = (#a_{1}#u_{1} + #a_{2}#u_{2}) + ~#b#e_{2}~', cx, 214, { align: 'center', size: 16 });
        tx(ctx, 'in U                in W', cx + 6, 238, { size: 13.5, font: 'sans', color: C.GREY_B });
        eq(ctx, '(2, 5, 4) = #1#u_{1} + #0#u_{2} + ~#2#e_{2}~', cx, 274, { align: 'center', size: 15.5 });
        tx(ctx, 'U ∩ W: if Σ a_{i}u_{i} = Σ b_{j}w_{j}, then', cx, 318, { size: 14.5, color: C.GREY_A });
        eq(ctx, 'Σ #a_{i}#u_{i} - ~Σ #b_{j}#w_{j}~ = 0', cx, 348, { align: 'center', size: 16 });
      });
      fade(ctx, wt(p.r, 4), () => {
        eq(ctx, 'Σ #a_{i}#u_{i} - ~Σ #b_{j}#w_{j}~ = 0', cx, 186, { align: 'center', size: 16 });
        tx(ctx, 'u_{1}, ..., u_{m}, w_{1}, ..., w_{n} is a basis, so', cx, 222, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'all a_{i} = 0 and all b_{j} = 0, hence v = 0', cx, 248, { size: 15, color: K.s });
        tx(ctx, 'here: the line W meets the plane U only at 0', cx, 290, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'U ∩ W = {0} and U + W = V', cx, 330, { size: 15.5, color: K.hi });
        tx(ctx, 'so V = U ⊕ W  (1.46)', cx, 362, { size: 16, color: K.hi });
      });
    }, { r: 0, red: 0, U: 0, W: 0, sum: 0, cap: 0 });
    const n = F.note(s, 'Combined list u_{1}, …, u_{m}, w_{1}, …, w_{n} obviously spans V.');
    s.step('2.32 Trick: append spanning list w<sub>1</sub>.w<sub>n</sub> after independent list u<sub>1</sub>.u<sub>m</sub>', t => {
      F.say(t, n, 'Combined list u_{1}, …, u_{m}, w_{1}, …, w_{n} obviously spans V.');
    });
    s.step('2.32 Why every u<sub>i</sub> survives 2.30: u<sub>1</sub>.u<sub>m</sub> is independent, so u<sub>i</sub> ∉ span(u<sub>1</sub>.u<sub>i−1</sub>)', t => {
      t.to(L, { r: 1, red: 1 }, { dur: 0.9 });
      F.say(t, n, 'Book p. 41 example: (2,3,4),(9,6,8), e_{1}, e_{2}, e_{3} drops e_{1} & e_{3}, leaving basis (2,3,4),(9,6,8),e_{2}.');
    });
    s.step('2.33 Constructing V = U ⊕ W: U is finite-dimensional (2.25), so pick basis u<sub>1</sub>.u<sub>m</sub> of U', t => {
      t.to(L, { r: 2, U: 1, W: 1 }, { dur: 0.9 });
      F.say(t, n, 'Extend u_{1}.u_{m} via 2.32 to basis u_{1}.u_{m}, w_{1}.w_{n} of V and set W = span(w_{1}, …, w_{n}).');
    });
    s.step('2.33 Sum check V = U + W: every v ∈ V expands as (sum a<sub>i</sub> u<sub>i</sub>) + (sum b<sub>j</sub> w<sub>j</sub>) in U + W', t => {
      t.to(L, { r: 3 }, { dur: 0.8 });
      t.to(L, { sum: 1 }, { dur: 0.9, delay: 0.4 });
      F.say(t, n, 'Intersection check: v ∈ U ∩ W ⇒ sum a_{i} u_{i} = sum b_{j} w_{j} ⇒ sum a_{i} u_{i} − sum b_{j} w_{j} = 0.');
    });
    s.step('2.33 Independence of full basis u<sub>1</sub>.u<sub>m</sub>, w<sub>1</sub>.w<sub>n</sub> forces all a<sub>i</sub> = 0 and b<sub>j</sub> = 0 → v = 0', t => {
      t.to(L, { r: 4, cap: 1, sum: 0.3 }, { dur: 0.9 });
      F.say(t, n, 'By Theorem 1.46 (two-subspace test U ∩ W = {0}), V = U ⊕ W holds.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 7: dimension is well defined
  (function () {
    if (!document.getElementById('s-dimension-invariance-234')) return;
    const s = new Scene('#s-dimension-invariance-234');
    F.title(s, 'Section 2C (2.34-2.37): every basis has the same length, dim V, and the role of the field');
    const Pl = plane({ x: 30, y: 58, w: 450, h: 408, xr: [-1.5, 4.8], yr: [-1, 6], ticks: { x: [2, 3, 4], y: [2, 3, 4, 5] } });
    const Cp = plane({ x: 30, y: 58, w: 450, h: 408, xr: [-1, 4.4], yr: [-1.2, 3.4], xlab: 'Re', ylab: 'Im', ticks: { x: [2, 4], y: [2, 3] } });
    const g1 = [2, 0, 1], g2 = [0, 2, 1];
    const RG = rect3(g1, g2, [[0, 0, 0], g1, g2, [2, 2, 2]], 0.9);
    const P3 = cam(0.6, 0.4, [...RG, [3, 0, 0], [0, 3, 0], [0, 0, 3]], { x: 50, y: 70, w: 410, h: 370 });
    const L = F.layer(s, (ctx, p) => {
      fade(ctx, wt(p.v, 0), () => {
        Pl.draw(ctx);
        const A = r => [Pl.X(r[0]), Pl.Y(r[1])], O = A([0, 0]);
        vec(ctx, ...O, ...A([1, 0]), K.v, { width: 3.4 }); tx(ctx, 'e_{1}', Pl.X(1) + 2, Pl.Y(0) + 18, { size: 15, color: K.v });
        vec(ctx, ...O, ...A([0, 1]), K.v, { width: 3.4 }); tx(ctx, 'e_{2}', Pl.X(0) - 14, Pl.Y(1), { size: 15, color: K.v });
        vec(ctx, ...O, ...A([1, 2]), K.w, { width: 3.4 }); tx(ctx, '(1, 2)', Pl.X(1) - 10, Pl.Y(2) - 6, { size: 15, color: K.w, align: 'right' });
        vec(ctx, ...O, ...A([3, 5]), K.w, { width: 3.4 }); tx(ctx, '(3, 5)', Pl.X(3) + 10, Pl.Y(5) + 4, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'B_{1} = e_{1}, e_{2}', Pl.X(4.6), Pl.Y(1.0), { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'B_{2} = (1, 2), (3, 5)', Pl.X(4.6), Pl.Y(0.5), { size: 15, color: K.w, align: 'right' });
        tx(ctx, 'two bases of F^{2}, both of length 2', Pl.X(1.65), Pl.Y(-0.75), { size: 14, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, wt(p.v, 1), () => {
        Cp.draw(ctx);
        const A = r => [Cp.X(r[0]), Cp.Y(r[1])], O = A([0, 0]);
        fade(ctx, 1 - 0.6 * p.cc, () => {
          vec(ctx, ...O, ...A([3, 0]), K.s, { width: 2.2, dash: [6, 4] });
          vec(ctx, ...A([3, 0]), ...A([3, 2]), K.s, { width: 2.2, dash: [6, 4] });
          tx(ctx, '3 · 1', Cp.X(2.2), Cp.Y(0) - 14, { size: 15, color: K.s });
          tx(ctx, '2 · i', Cp.X(3) + 10, Cp.Y(1), { size: 15, color: K.s, align: 'left' });
          tx(ctx, 'over R: z = 3·1 + 2·i, real coefficients', Cp.X(1.7), Cp.Y(-0.85), { size: 14, color: K.s });
        });
        vec(ctx, ...O, ...A([1, 0]), K.v, { width: 3.6 }); tx(ctx, '1', Cp.X(1) - 2, Cp.Y(0) + 18, { size: 16, color: K.v });
        fade(ctx, 1 - 0.7 * p.cc, () => { vec(ctx, ...O, ...A([0, 1]), K.v, { width: 3.6 }); tx(ctx, 'i', Cp.X(0) - 12, Cp.Y(1), { size: 16, color: K.v }); });
        fade(ctx, p.cc, () => {
          vec(ctx, ...O, ...A([3, 2]), K.hi, { width: 2.8 });
          tx(ctx, 'over C: z = (3 + 2i) · 1, one complex coefficient', Cp.X(2.25), Cp.Y(2.9), { size: 14, color: K.hi });
        });
        dot(ctx, ...A([3, 2]), K.hi, 6);
        tx(ctx, 'z = 3 + 2i', Cp.X(3) + 10, Cp.Y(2) - 12, { size: 15, color: K.hi, align: 'left' });
      });
      fade(ctx, wt(p.v, 2), () => {
        sheet(ctx, P3, RG, K.U, 0.16);
        const O = P3(0, 0, 0);
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((e, i) => { v3(ctx, P3, [0, 0, 0], e.map(x => x * 2.6), C.GREY_B, { width: 1.6, head: 8 }); lab3(ctx, P3, e.map(x => x * 2.6), ['x', 'y', 'z'][i], C.GREY_B, { gap: 8 }); });
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((e, i) => { v3(ctx, P3, [0, 0, 0], e, K.w, { width: 3, head: 9 }); });
        tx(ctx, 'e_{1}, e_{2}, e_{3}: a basis of R^{3}', 255, 448, { size: 14.5, color: K.w });
        v3(ctx, P3, [0, 0, 0], g1, K.v, { width: 3.4 }); v3(ctx, P3, [0, 0, 0], g2, K.v, { width: 3.4 });
        lab3(ctx, P3, g1, '(2, 0, 1)', K.v); lab3(ctx, P3, g2, '(0, 2, 1)', K.v);
        tx(ctx, 'U = span((2, 0, 1),', 50, 112, { size: 15, color: K.U, align: 'left' });
        tx(ctx, '(0, 2, 1))', 86, 136, { size: 15, color: K.U, align: 'left' });
        dot(ctx, ...O, C.WHITE, 3.5);
      });
      // right panel
      const x0 = 500, cx = x0 + 215;
      panel(ctx, x0, 56, 430, 410, { color: C.GREY_D });
      fade(ctx, wt(p.r, 0), () => {
        tx(ctx, 'Basis length is invariant (2.34)', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        tx(ctx, 'B_{1}', x0 + 56, 129, { size: 15, color: K.v, align: 'right' });
        vbox(ctx, x0 + 68, 110, 'e_{1}', K.v, { w: 70, h: 38 }); vbox(ctx, x0 + 146, 110, 'e_{2}', K.v, { w: 70, h: 38 });
        tx(ctx, 'B_{2}', x0 + 56, 179, { size: 15, color: K.w, align: 'right' });
        vbox(ctx, x0 + 68, 160, '(1, 2)', K.w, { w: 70, h: 38, size: 14.5 }); vbox(ctx, x0 + 146, 160, '(3, 5)', K.w, { w: 70, h: 38, size: 14.5 });
        tx(ctx, 'both independent', x0 + 240, 129, { size: 14, font: 'sans', color: C.GREY_A, align: 'left' });
        tx(ctx, 'and both span F^{2}', x0 + 240, 179, { size: 14, color: C.GREY_A, align: 'left' });
        seg(ctx, x0 + 20, 216, x0 + 410, 216, C.GREY_D, { width: 1 });
        eq(ctx, 'B_{1} independent, ~B_{2}~ spans  ⇒  #len B_{1} ≤ len B_{2}#', cx, 248, { align: 'center', size: 15, base: K.v });
        eq(ctx, '~B_{2}~ independent, B_{1} spans  ⇒  #len B_{2} ≤ len B_{1}#', cx, 284, { align: 'center', size: 15, base: K.v });
        tx(ctx, 'both by Theorem 2.22, with the roles swapped', cx, 316, { size: 14, font: 'sans', color: C.GREY_B });
        tx(ctx, 'so len B_{1} = len B_{2}', cx, 362, { size: 17, color: K.hi });
        tx(ctx, 'for any two bases of a finite-dimensional V', cx, 396, { size: 14, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, wt(p.r, 1), () => {
        tx(ctx, 'dim V = the length of any basis (2.35-2.36)', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        const row = (y, sp, boxes, col, d) => {
          tx(ctx, sp, x0 + 70, y + 19, { size: 15, color: C.GREY_A, align: 'right' });
          if (boxes.length) boxes.forEach((m, i) => vbox(ctx, x0 + 82 + 50 * i, y, m, col, { w: 44, h: 38 }));
          else tx(ctx, '( )  the empty list', x0 + 84, y + 19, { size: 15, color: col, align: 'left' });
          tx(ctx, d, x0 + 410, y + 19, { size: 15, color: K.s, align: 'right' });
        };
        row(110, 'F^{n}', ['e_{1}', 'e_{2}', '...', 'e_{n}'], K.v, 'dim = n');
        row(166, '{0}', [], K.v, 'dim = 0');
        row(222, 'P_{3}(F)', ['1', 'z', 'z^{2}', 'z^{3}'], K.p, 'dim = 4');
        tx(ctx, '1', x0 + 104, 276, { size: 13.5, font: 'sans', color: K.hi }); tx(ctx, '2', x0 + 154, 276, { size: 13.5, font: 'sans', color: K.hi });
        tx(ctx, '3', x0 + 204, 276, { size: 13.5, font: 'sans', color: K.hi }); tx(ctx, '4', x0 + 254, 276, { size: 13.5, font: 'sans', color: K.hi });
        seg(ctx, x0 + 20, 300, x0 + 410, 300, C.GREY_D, { width: 1 });
        tx(ctx, 'off by one: z^{0}, z^{1}, ..., z^{m} has m + 1 entries', cx, 330, { size: 15, color: K.p });
        tx(ctx, 'dim P_{m}(F) = m + 1, not m', cx, 362, { size: 16, color: K.hi });
        tx(ctx, 'the definition makes sense only because of 2.34', cx, 404, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, wt(p.r, 2), () => {
        tx(ctx, 'One set, two fields (book p. 45)', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        panel(ctx, x0 + 20, 104, 390, 140, { color: K.s, radius: 8 });
        tx(ctx, 'C as a vector space over R', cx, 128, { size: 15, color: K.s });
        tx(ctx, 'basis 1, i', cx, 160, { size: 15, color: K.v });
        eq(ctx, '3 + 2i = #3# · 1 + #2# · i,  with #3#, #2# ∈ R', cx, 192, { align: 'center', size: 15 });
        tx(ctx, 'dim_{R} C = 2', cx, 224, { size: 16, color: K.hi });
        panel(ctx, x0 + 20, 262, 390, 140, { color: K.hi, radius: 8 });
        tx(ctx, 'C as a vector space over C', cx, 286, { size: 15, color: K.hi });
        tx(ctx, 'basis 1', cx, 318, { size: 15, color: K.v });
        eq(ctx, '3 + 2i = #(3 + 2i)# · 1,  with #3 + 2i# ∈ C', cx, 350, { align: 'center', size: 15 });
        tx(ctx, 'dim_{C} C = 1', cx, 382, { size: 16, color: K.hi });
        tx(ctx, 'the set is the same; the allowed scalars differ', cx, 434, { size: 14, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, wt(p.r, 3), () => {
        tx(ctx, 'C^{n} over R and over C', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        tx(ctx, 'over C:', x0 + 86, 129, { size: 15, color: K.hi, align: 'right' });
        vbox(ctx, x0 + 98, 110, 'e_{1}', K.v, { w: 56, h: 38 }); vbox(ctx, x0 + 160, 110, 'e_{2}', K.v, { w: 56, h: 38 });
        tx(ctx, 'dim_{C} C^{2} = 2', x0 + 410, 129, { size: 15, color: K.hi, align: 'right' });
        tx(ctx, 'over R:', x0 + 86, 189, { size: 15, color: K.s, align: 'right' });
        ['e_{1}', 'ie_{1}', 'e_{2}', 'ie_{2}'].forEach((m, i) => vbox(ctx, x0 + 98 + 62 * i, 170, m, K.v, { w: 56, h: 38 }));
        tx(ctx, '= 4', x0 + 410, 189, { size: 15, color: K.s, align: 'right' });
        seg(ctx, x0 + 20, 228, x0 + 410, 228, C.GREY_D, { width: 1 });
        tx(ctx, 'the vector (3 + 2i, 1 - i) in C^{2}:', cx, 256, { size: 14.5, color: C.GREY_A });
        eq(ctx, '= #(3 + 2i)#e_{1} + #(1 - i)#e_{2}', cx, 290, { align: 'center', size: 15.5 });
        eq(ctx, '= #3#e_{1} + #2#(ie_{1}) + #1#e_{2} + #(-1)#(ie_{2})', cx, 322, { align: 'center', size: 15.5 });
        tx(ctx, 'dim_{R} C^{n} = 2n,   dim_{C} C^{n} = n', cx, 372, { size: 16, color: K.hi });
        tx(ctx, 'name the field before stating dim V', cx, 412, { size: 14, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, wt(p.r, 4), () => {
        tx(ctx, 'Subspaces are no bigger (2.37)', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        tx(ctx, 'a basis of U:', x0 + 30, 120, { size: 14.5, font: 'sans', color: C.GREY_A, align: 'left' });
        tx(ctx, '(2, 0, 1), (0, 2, 1), independent in V', x0 + 60, 146, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'a basis of V = R^{3}:', x0 + 30, 186, { size: 14.5, color: C.GREY_A, align: 'left' });
        tx(ctx, 'e_{1}, e_{2}, e_{3}, which spans V', x0 + 60, 212, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'Theorem 2.22: independent length ≤ spanning length', cx, 256, { size: 14.5, color: C.GREY_A });
        eq(ctx, '#dim U = 2  ≤  3 = dim V#', cx, 300, { align: 'center', size: 17 });
        seg(ctx, x0 + 20, 334, x0 + 410, 334, C.GREY_D, { width: 1 });
        tx(ctx, 'in general: a basis of U is independent in V,', cx, 364, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'so its length is at most dim V', cx, 388, { size: 14.5, font: 'sans', color: C.GREY_A });
      });
    }, { v: 0, r: 0, cc: 0 });
    const n = F.note(s, 'B_{1} is independent and B_{2} spans ⇒ len(B_{1}) ≤ len(B_{2}); symmetrically len(B_{2}) ≤ len(B_{1}).');
    s.step('2.34 Payoff of Theorem 2.22: let B<sub>1</sub> and B<sub>2</sub> be any two bases of finite-dimensional V', t => {
      F.say(t, n, 'B_{1} is independent and B_{2} spans ⇒ len(B_{1}) ≤ len(B_{2}); symmetrically len(B_{2}) ≤ len(B_{1}).');
    });
    s.step('2.35-2.36: Define dim V = length of any basis of V', t => {
      t.to(L, { r: 1 }, { dur: 0.8 });
      F.say(t, n, 'Watch off-by-one: P_{m}(F) has basis 1, z, …, z^{m} of length m + 1, so dim P_{m}(F) = m + 1.');
    });
    s.step('Book p. 45 margin warning: the same underlying set C has two different dimensions', t => {
      t.to(L, { v: 1, r: 2 }, { dur: 0.9 });
      t.to(L, { cc: 1 }, { dur: 0.8, delay: 1.2 });
      F.say(t, n, 'Over R, basis 1, i has length 2 (dim_{R} C = 2); over C, basis 1 has length 1 (dim_{C} C = 1).');
    });
    s.step('Generalizing Exercise 2B.11 & Chapter 1: dim<sub>R</sub>(C<sup>n</sup>) = 2n whereas dim<sub>C</sub>(C<sup>n</sup>) = n', t => {
      t.to(L, { r: 3, cc: 0.5 }, { dur: 0.8 });
      F.say(t, n, 'Always check whether scalars range over R or over C before stating dim V.');
    });
    s.step('2.37 Subspace monotonicity: a basis of U ≤ V is independent in V while a basis of V spans V', t => {
      t.to(L, { v: 2, r: 4 }, { dur: 0.9 });
      F.say(t, n, 'By 2.22 again, dim U ≤ dim V for every subspace U of finite-dimensional V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 8: right-length shortcuts, Example 2.41
  (function () {
    if (!document.getElementById('s-right-length-shortcuts-238-242')) return;
    const s = new Scene('#s-right-length-shortcuts-238-242');
    F.title(s, 'Section 2C (2.38-2.42): a list of length dim V needs only one of the two basis checks');
    const Pl = plane({ x: 30, y: 58, w: 450, h: 408, xr: [-1, 9.6], yr: [-1, 10.4], ticks: { x: [2, 4, 6, 8], y: [2, 4, 6, 8, 10] } });
    const G = plane({ x: 50, y: 70, w: 410, h: 380, xr: [2.4, 7.6], yr: [-4.2, 8.2], equal: false, grid: false, xlab: 'x', ticks: { x: [3, 4, 5, 6, 7], y: [-4, 4, 8] } });
    const L = F.layer(s, (ctx, p) => {
      fade(ctx, wt(p.v, 0), () => {
        Pl.draw(ctx);
        const A = r => [Pl.X(r[0]), Pl.Y(r[1])], O = A([0, 0]);
        ctx.save(); ctx.globalAlpha *= 0.07; ctx.fillStyle = K.U; ctx.fillRect(Pl.x, Pl.y, Pl.w, Pl.h); ctx.restore();
        poly(ctx, [O, A([5, 7]), A([9, 10]), A([4, 3])], K.U, { fillAlpha: 0.2, width: 1.2, dash: [4, 4] });
        vec(ctx, ...O, ...A([5, 7]), K.v, { width: 3.4 }); tx(ctx, '(5, 7)', Pl.X(5) - 10, Pl.Y(7) - 6, { size: 15, color: K.v, align: 'right' });
        vec(ctx, ...O, ...A([4, 3]), K.v, { width: 3.4 }); tx(ctx, '(4, 3)', Pl.X(4) + 10, Pl.Y(3) + 6, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'not parallel: independent', Pl.X(9.4), Pl.Y(1.2), { size: 14.5, color: K.v, align: 'right' });
        fade(ctx, p.sp, () => tx(ctx, 'and they span F^{2}', Pl.X(9.4), Pl.Y(0.4), { size: 14.5, color: K.U, align: 'right' }));
      });
      fade(ctx, wt(p.v, 1), () => {
        const g = p.grow;
        blob(ctx, 255, 262, 200, 170, C.GREY_B, { fillAlpha: 0.05 });
        tx(ctx, 'V,  dim V = n', 40, 76, { size: 16, color: C.GREY_A, align: 'left' });
        blob(ctx, lerp(225, 255, g), lerp(285, 262, g), lerp(120, 196, g), lerp(95, 166, g), K.U, { fillAlpha: 0.18 });
        tx(ctx, g > 0.5 ? 'U = V' : 'U,  dim U = n', lerp(225, 255, g), lerp(212, 140, g), { size: 16, color: K.U });
        const pts = [[180, 300], [235, 320], [290, 290]];
        pts.forEach((q, i) => { vec(ctx, 255, 262, q[0], q[1], K.v, { width: 2.8, head: 9 }); tx(ctx, 'u_{' + (i + 1) + '}', q[0] + (i === 0 ? -14 : 14), q[1] + 8, { size: 15, color: K.v }); });
        tx(ctx, 'u_{1}, ..., u_{n}: a basis of U', 255, 372, { size: 14.5, color: K.v });
        fade(ctx, g, () => tx(ctx, 'by 2.38 also a basis of V', 255, 396, { size: 14.5, color: K.hi }));
      });
      fade(ctx, wt(p.v, 2), () => {
        G.draw(ctx);
        graph(ctx, G, x => 1, 2.4, 7.6, K.p, { width: 2.8 });
        graph(ctx, G, x => (x - 5) ** 2, 2.4, 7.6, K.p, { width: 2.8, dash: [8, 5] });
        graph(ctx, G, x => (x - 5) ** 3, 2.4, 7.6, K.p, { width: 2.8, dash: [2, 4] });
        tx(ctx, '1', G.X(7.5), G.Y(1) - 12, { size: 15, color: K.p, align: 'right' });
        tx(ctx, '(x - 5)^{3}', G.X(3.9), G.Y(-2.7), { size: 15, color: K.p, align: 'left' });
        seg(ctx, G.X(5), G.y, G.X(5), G.y + G.h, C.GREY_D, { dash: [3, 4], width: 1.2 });
        for (const y of [1, 0]) { seg(ctx, G.X(4.45), G.Y(y), G.X(5.55), G.Y(y), K.hi, { width: 3 }); dot(ctx, G.X(5), G.Y(y), K.hi, 5); }
        tx(ctx, 'flat at x = 5: p\'(5) = 0', G.X(5) + 12, G.Y(-1.0), { size: 14.5, color: K.hi, align: 'left' });
        fade(ctx, p.x, () => {
          graph(ctx, G, x => x, 2.4, 7.6, K.bad, { width: 3 });
          dot(ctx, G.X(5), G.Y(5), K.bad, 5.5);
          tx(ctx, 'p(x) = x, slope 1 at x = 5', G.X(5.4), G.Y(7.6), { size: 14.5, color: K.bad, align: 'right' });
        });
      });
      // right panel
      const x0 = 500, cx = x0 + 215;
      panel(ctx, x0, 56, 430, 410, { color: C.GREY_D });
      fade(ctx, wt(p.r, 0), () => {
        tx(ctx, 'Independent + length dim V ⇒ basis (2.38)', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        tx(ctx, 'Example 2.40: (5, 7), (4, 3) in F^{2}', cx, 116, { size: 15, color: K.v });
        tx(ctx, 'neither is a multiple of the other:', cx, 148, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, '5 · 3 = 15 ≠ 28 = 7 · 4', cx, 172, { size: 15, color: C.GREY_A });
        tx(ctx, 'independent, length 2 = dim F^{2}', cx, 204, { size: 15, color: K.s });
        seg(ctx, x0 + 20, 228, x0 + 410, 228, C.GREY_D, { width: 1 });
        tx(ctx, '2.32 extends it to a basis, of length n = 2', cx, 258, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'so it adjoins 2 - 2 = 0 vectors', cx, 284, { size: 15, color: K.hi });
        tx(ctx, 'the list was already a basis:', cx, 324, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'the spanning check comes for free', cx, 348, { size: 14.5, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, wt(p.r, 1), () => {
        tx(ctx, 'Spanning + length dim V ⇒ basis (2.42)', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        tx(ctx, 'if v_{1}, ..., v_{n} spans V and dim V = n,', cx, 120, { size: 15, color: C.GREY_A });
        tx(ctx, '2.30 trims it to a basis of length n', cx, 150, { size: 15, color: C.GREY_A });
        tx(ctx, 'so it deletes n - n = 0 vectors', cx, 182, { size: 15, color: K.hi });
        tx(ctx, 'the list was already independent', cx, 214, { size: 14.5, font: 'sans', color: C.GREY_A });
        seg(ctx, x0 + 20, 240, x0 + 410, 240, C.GREY_D, { width: 1 });
        tx(ctx, 'two checks, two shortcuts at length n:', cx, 270, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'independent ⇒ spanning  (2.38)', cx, 302, { size: 15, color: K.v });
        tx(ctx, 'spanning ⇒ independent  (2.42)', cx, 332, { size: 15, color: K.U });
        tx(ctx, '(5, 7), (4, 3) passes either way', cx, 372, { size: 14.5, color: C.GREY_B });
      });
      fade(ctx, wt(p.r, 2), () => {
        tx(ctx, 'Equal dimension forces equality (2.39)', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        const st = ['U ≤ V and dim U = dim V = n', 'a basis of U: length n, independent in V', '2.38: it is a basis of V, so it spans V', 'V = span(basis of U) ⊆ U, so U = V'];
        st.forEach((t0, i) => {
          const y = 114 + 76 * i;
          panel(ctx, x0 + 30, y, 370, 46, { color: i === 3 ? K.hi : K.U, radius: 8 });
          tx(ctx, t0, cx, y + 23, { size: 14.5, color: i === 3 ? K.hi : C.GREY_A });
          if (i < 3) vec(ctx, cx, y + 48, cx, y + 74, C.GREY_B, { width: 2, head: 7 });
        });
      });
      fade(ctx, Math.max(wt(p.r, 3), wt(p.r, 4)), () => {
        tx(ctx, 'Example 2.41: U = {p ∈ P_{3}(R) : p\'(5) = 0}', cx, 80, { size: 15, color: K.p });
        const rows = [['1', "p' = 0"], ['(x - 5)^{2}', "p' = 2(x - 5)"], ['(x - 5)^{3}', "p' = 3(x - 5)^{2}"]];
        rows.forEach(([a, b], i) => {
          const y = 114 + 30 * i;
          seg(ctx, x0 + 22, y, x0 + 64, y, K.p, { width: 2.8, dash: [[], [8, 5], [2, 4]][i] });
          tx(ctx, a, x0 + 74, y, { size: 15, color: K.p, align: 'left' });
          tx(ctx, b, x0 + 180, y, { size: 15, color: C.GREY_A, align: 'left' });
          tx(ctx, '0 at x = 5', x0 + 410, y, { size: 14.5, color: K.hi, align: 'right' });
        });
        tx(ctx, 'degrees 0, 2, 3 differ: independent', cx, 214, { size: 14.5, font: 'sans', color: C.GREY_A });
        // the dimension squeeze on a number line
        const X = d => x0 + 75 + d * 70, y = 290;
        seg(ctx, X(0) - 16, y, X(4) + 16, y, C.GREY_B, { width: 1.5 });
        for (let d = 0; d <= 4; d++) { seg(ctx, X(d), y - 6, X(d), y + 6, C.GREY_B, { width: 1.4 }); tx(ctx, String(d), X(d), y + 22, { size: 14.5, color: C.GREY_B }); }
        tx(ctx, 'dim U', X(0) - 26, y - 22, { size: 14, color: K.s, align: 'left' });
        ctx.save(); ctx.globalAlpha *= 0.3 * (1 - p.x); ctx.fillStyle = K.s; ctx.fillRect(X(3) - 10, y - 12, X(4) - X(3) + 20, 24); ctx.restore();
        fade(ctx, 1 - p.x, () => tx(ctx, '3 ≤ dim U ≤ dim P_{3}(R) = 4', cx, 342, { size: 15, color: K.s }));
        fade(ctx, p.x, () => {
          seg(ctx, X(4) - 9, y - 9, X(4) + 9, y + 9, K.bad, { width: 3 }); seg(ctx, X(4) + 9, y - 9, X(4) - 9, y + 9, K.bad, { width: 3 });
          dot(ctx, X(3), y, K.hi, 8);
          tx(ctx, 'x ∉ U, so U ≠ P_{3}(R): by 2.39, dim U ≠ 4', cx, 342, { size: 14.5, color: K.bad });
          tx(ctx, 'dim U = 3', cx, 380, { size: 17, color: K.hi });
          tx(ctx, '1, (x - 5)^{2}, (x - 5)^{3}: independent, length 3,', cx, 416, { size: 14, color: C.GREY_A });
          tx(ctx, 'so a basis of U by 2.38', cx, 438, { size: 14, font: 'sans', color: C.GREY_A });
        });
      });
    }, { v: 0, r: 0, sp: 0, grow: 0, x: 0 });
    const n = F.note(s, 'Zero vectors are adjoined → v_{1}.v_{n} already spans V and is a basis (no extension is needed).');
    s.step('2.38: If dim V = n and v<sub>1</sub>.v<sub>n</sub> is linearly independent, 2.32 extends it to a length-n basis', t => {
      F.say(t, n, 'Zero vectors are adjoined → v_{1}.v_{n} already spans V and is a basis (no extension is needed).');
    });
    s.step('2.42 Dual shortcut: if dim V = n and v<sub>1</sub>.v<sub>n</sub> spans V, 2.30 reduces it to a length-n basis', t => {
      t.to(L, { r: 1, sp: 1 }, { dur: 0.8 });
      F.say(t, n, 'Zero vectors are deleted → v_{1}.v_{n} is already independent and is a basis.');
    });
    s.step('2.39 Equality test: if U ≤ V and dim U = dim V = n, any basis of U has length n and is independent in V', t => {
      t.to(L, { v: 1, r: 2 }, { dur: 0.9 });
      t.to(L, { grow: 1 }, { dur: 1.2, delay: 1 });
      F.say(t, n, 'By 2.38 it is a basis of V → spans V → U = V.');
    });
    s.step("2.41 Squeezing dim U for U = {p ∈ P<sub>3</sub>(R) : p′(5) = 0}: 1, (x-5)<sup>2</sup>, (x-5)<sup>3</sup> lie in U", t => {
      t.to(L, { v: 2, r: 3 }, { dur: 0.9 });
      F.say(t, n, 'Top-degree coefficients x^{3} then x^{2} then 1 prove independence → 3 ≤ dim U ≤ 4.');
    });
    s.step("2.41 Ruling out dim U = 4: polynomial p(x) = x has p′(5) = 1 ≠ 0, so U ≠ P<sub>3</sub>(R)", t => {
      t.to(L, { r: 4, x: 1 }, { dur: 0.9 });
      F.say(t, n, 'By contrapositive of 2.39, dim U ≠ 4 → dim U = 3 → 1, (x-5)^{2}, (x-5)^{3} is a basis of U by 2.38.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 9: dim(V_1 + V_2)
  (function () {
    if (!document.getElementById('s-grassmann-sum-formula-243')) return;
    const s = new Scene('#s-grassmann-sum-formula-243');
    F.title(s, 'Section 2C (2.43): dim(V_1 + V_2) = dim V_1 + dim V_2 - dim(V_1 ∩ V_2)');
    // V_1 = {z = 0}, V_2 = {x = z}; V_1 ∩ V_2 = the y-axis. v_1 = e_2, u_1 = e_1, w_1 = (1, 0, 1).
    const c1 = [[-2.4, -1.2, 0], [1.9, -1.2, 0], [1.9, 2.6, 0], [-2.4, 2.6, 0]];
    const c2 = [[-0.9, -1.2, -0.9], [1.9, -1.2, 1.9], [1.9, 2.6, 1.9], [-0.9, 2.6, -0.9]];
    const P = cam(0.62, 0.42, [...c1, ...c2, [1, 2, 3.2]], { x: 40, y: 70, w: 430, h: 360 });
    const vv = [0, 1, 0], uu = [1, 0, 0], ww = [1, 0, 1], X3 = [1, 2, 3];
    const L = F.layer(s, (ctx, p) => {
      fade(ctx, 1 - p.d, () => {
        poly(ctx, c1.map(r => P(...r)), K.v, { fillAlpha: 0.1, width: 1.2 });
        poly(ctx, c2.map(r => P(...r)), K.w, { fillAlpha: 0.1, width: 1.2 });
        const lo = c1.map(r => P(...r)).sort((a, b) => b[1] - a[1])[0];
        tx(ctx, 'V_{1}: z = 0', lo[0], lo[1] + 18, { size: 15, color: K.v });
        tx(ctx, 'V_{2}: x = z', P(...c2[2])[0] + 8, P(...c2[2])[1], { size: 15, color: K.w, align: 'left' });
        seg(ctx, ...P(0, -1.2, 0), ...P(0, 2.6, 0), K.U, { width: 5 });
        tx(ctx, 'V_{1} ∩ V_{2}', P(0, 2.6, 0)[0] + 10, P(0, 2.6, 0)[1] + 4, { size: 15, color: K.U, align: 'left' });
        const O = P(0, 0, 0);
        // spanning: (1, 2, 3) = 2v_1 - 2u_1 + 3w_1
        fade(ctx, p.sp, () => {
          vec(ctx, ...O, ...P(0, 2, 0), K.U, { width: 2.2, dash: [6, 4] });
          vec(ctx, ...P(0, 2, 0), ...P(-2, 2, 0), K.v, { width: 2.2, dash: [6, 4] });
          vec(ctx, ...P(-2, 2, 0), ...P(...X3), K.w, { width: 2.2, dash: [6, 4] });
          vec(ctx, ...O, ...P(...X3), K.hi, { width: 2.6 });
          lab3(ctx, P, X3, '(1, 2, 3) = 2v_{1} - 2u_{1} + 3w_{1}', K.hi);
        });
        // the line span(w_1) meets V_1 only at 0
        fade(ctx, p.key, () => {
          seg(ctx, ...P(-0.9, 0, -0.9), ...P(2.2, 0, 2.2), K.w, { width: 1.6, dash: [3, 4] });
          vec(ctx, ...O, ...P(1.8, 0, 1.8), K.w, { width: 3 });
          lab3(ctx, P, [1.8, 0, 1.8], 'c_{1}w_{1}', K.w);
        });
        fade(ctx, p.col, () => {
          dot(ctx, ...O, K.hi, 9, { hollow: true });
          tx(ctx, 'span(w_{1}) ∩ V_{1} = {0}, so c_{1} = 0', 255, 456, { size: 15, color: K.hi });
        });
        v3(ctx, P, [0, 0, 0], vv, K.U, { width: 3.6 }); lab3(ctx, P, vv, 'v_{1}', K.U, { size: 16 });
        v3(ctx, P, [0, 0, 0], uu, K.v, { width: 3.6 }); lab3(ctx, P, uu, 'u_{1}', K.v, { size: 16 });
        v3(ctx, P, [0, 0, 0], ww, K.w, { width: 3.6 }); lab3(ctx, P, ww, 'w_{1}', K.w, { size: 16 });
      });
      // step 5: finite sets versus subspaces
      fade(ctx, p.d, () => {
        panel(ctx, 30, 56, 450, 196, { title: 'Finite sets: inclusion-exclusion', color: C.GREY_C });
        blob(ctx, 190, 156, 92, 64, K.v, { fillAlpha: 0.12 }); blob(ctx, 300, 156, 92, 64, K.w, { fillAlpha: 0.12 });
        const dt = [[140, 140], [128, 170], [160, 186], [235, 146], [250, 172], [355, 140], [340, 176]];
        dt.forEach(q => dot(ctx, ...q, C.WHITE, 4.5));
        tx(ctx, 'S_{1}', 112, 110, { size: 15, color: K.v }); tx(ctx, 'S_{2}', 380, 110, { size: 15, color: K.w });
        tx(ctx, '#(S_{1} ∪ S_{2}) = 5 + 4 - 2 = 7', 255, 238, { size: 14.5, color: C.GREY_A });
        panel(ctx, 30, 266, 450, 200, { title: 'Three lines in R^{2}: the analogy breaks', color: K.bad });
        const Q = plane({ x: 50, y: 296, w: 160, h: 160, xr: [-2, 2], yr: [-2, 2], grid: false });
        Q.draw(ctx);
        [[1, 0.3, K.v], [0.3, 1, K.w], [1, -1, K.U]].forEach(([a, b, col]) => lineThru(ctx, Q, [a, b], col, { width: 3 }));
        tx(ctx, '3 distinct lines through 0:', 345, 314, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'each dim 1, every pairwise', 345, 338, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'and triple intersection {0}', 345, 360, { size: 14, color: C.GREY_A });
        tx(ctx, '1 + 1 + 1 - 0 - 0 - 0 + 0 = 3', 345, 396, { size: 15, color: K.bad });
        tx(ctx, 'but dim(V_{1} + V_{2} + V_{3}) = 2', 345, 424, { size: 15, color: K.hi });
      });
      // right panel
      const x0 = 500, cx = x0 + 215;
      panel(ctx, x0, 56, 430, 410, { color: C.GREY_D });
      fade(ctx, wt(p.r, 0), () => {
        tx(ctx, 'One list, three bases (proof of 2.43)', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        const bx = x0 + 40;
        [['v_{1}', K.U], ['...', K.U], ['v_{m}', K.U], ['u_{1}', K.v], ['...', K.v], ['u_{j}', K.v], ['w_{1}', K.w], ['...', K.w], ['w_{k}', K.w]].forEach(([m, col], i) => vbox(ctx, bx + 40 * i, 108, m, col, { w: 36, h: 36, size: 14.5 }));
        const brace = (a, b, y, col, lab) => { seg(ctx, bx + 40 * a, y, bx + 40 * b + 36, y, col, { width: 2.5 }); tx(ctx, lab, bx + (40 * a + 40 * b + 36) / 2, y + 18, { size: 14, color: col }); };
        brace(0, 2, 154, K.U, 'basis of V_{1} ∩ V_{2}');
        brace(0, 5, 188, K.v, 'v\'s and u\'s: basis of V_{1}');
        seg(ctx, bx, 222, bx + 116, 222, K.w, { width: 2.5 }); seg(ctx, bx + 240, 222, bx + 356, 222, K.w, { width: 2.5 });
        tx(ctx, 'v\'s and w\'s: basis of V_{2}', bx + 178, 240, { size: 14, color: K.w });
        seg(ctx, x0 + 20, 262, x0 + 410, 262, C.GREY_D, { width: 1 });
        eq(ctx, 'dim(V_{1} ∩ V_{2}) = #m#,  dim V_{1} = #m + j#,  dim V_{2} = #m + k#', cx, 290, { align: 'center', size: 14.5, base: C.GREY_A });
        tx(ctx, 'in the picture: m = j = k = 1', cx, 330, { size: 14.5, color: C.GREY_A });
        eq(ctx, '%v_{1} = (0, 1, 0)%,  u_{1} = (1, 0, 0),  ~w_{1} = (1, 0, 1)~', cx, 360, { align: 'center', size: 14.5 });
        tx(ctx, 'v_{1} spans the line V_{1} ∩ V_{2}', cx, 398, { size: 14.5, color: K.U });
      });
      fade(ctx, wt(p.r, 1), () => {
        tx(ctx, 'The list spans V_{1} + V_{2}', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        tx(ctx, 'every vector of the list lies in V_{1} or V_{2},', cx, 116, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'so its span lies in V_{1} + V_{2}', cx, 140, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'its span contains V_{1} (v\'s, u\'s) and V_{2} (v\'s, w\'s),', cx, 174, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'and V_{1} + V_{2} is the smallest such subspace', cx, 198, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'span = V_{1} + V_{2}', cx, 236, { size: 16, color: K.hi });
        seg(ctx, x0 + 20, 262, x0 + 410, 262, C.GREY_D, { width: 1 });
        tx(ctx, 'here V_{1} + V_{2} = R^{3}, for example', cx, 292, { size: 14.5, color: C.GREY_A });
        eq(ctx, '(1, 2, 3) = #2#%v_{1}% #- 2#u_{1} + #3#~w_{1}~', cx, 326, { align: 'center', size: 16 });
        tx(ctx, '= (0, 2, 0) + (-2, 0, 0) + (3, 0, 3)', cx, 358, { size: 14.5, color: C.GREY_B });
      });
      fade(ctx, wt(p.r, 2), () => {
        tx(ctx, 'Independence: the key step', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        eq(ctx, 'Σ #a_{r}#%v_{r}% + Σ #b_{s}#u_{s} + Σ #c_{t}#~w_{t}~ = 0', cx, 120, { align: 'center', size: 16 });
        tx(ctx, 'move the w-terms to one side:', cx, 160, { size: 14.5, font: 'sans', color: C.GREY_A });
        eq(ctx, '~Σ #c_{t}#w_{t}~ = -Σ #a_{r}#%v_{r}% - Σ #b_{s}#u_{s}', cx, 198, { align: 'center', size: 16 });
        tx(ctx, 'in V_{2}', cx - 108, 228, { size: 14.5, color: K.w });
        tx(ctx, 'in V_{1}', cx + 60, 228, { size: 14.5, color: K.v });
        tx(ctx, 'so Σ c_{t}w_{t} lies in V_{1} ∩ V_{2}', cx, 272, { size: 15.5, color: K.U });
        tx(ctx, 'in the picture: c_{1}w_{1} would have to lie', cx, 316, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'in the plane V_{1} as well', cx, 340, { size: 14.5, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, wt(p.r, 3), () => {
        tx(ctx, 'Collapse through V_{1} ∩ V_{2}', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        eq(ctx, '~Σ #c_{t}#w_{t}~ = Σ #d_{r}#%v_{r}%  (v\'s are a basis of V_{1} ∩ V_{2})', cx, 116, { align: 'center', size: 14.5 });
        tx(ctx, 'v\'s, w\'s independent (a basis of V_{2}): all c_{t} = 0', cx, 150, { size: 14.5, color: K.w });
        tx(ctx, 'left: Σ a_{r}v_{r} + Σ b_{s}u_{s} = 0', cx, 182, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'v\'s, u\'s independent (a basis of V_{1}): a_{r} = b_{s} = 0', cx, 210, { size: 14.5, color: K.v });
        seg(ctx, x0 + 20, 236, x0 + 410, 236, C.GREY_D, { width: 1 });
        tx(ctx, 'so the list is a basis of V_{1} + V_{2}:', cx, 264, { size: 14.5, font: 'sans', color: C.GREY_A });
        eq(ctx, 'dim(V_{1} + V_{2}) = #m + j + k#', cx, 298, { align: 'center', size: 16, base: C.GREY_A });
        eq(ctx, '= #(m + j) + (m + k) - m#', cx + 34, 328, { align: 'center', size: 16, base: C.GREY_A });
        tx(ctx, 'here: 3 = 2 + 2 - 1', cx, 372, { size: 16.5, color: K.hi });
      });
      fade(ctx, wt(p.r, 4), () => {
        tx(ctx, 'Dictionary (book p. 48)', cx, 80, { size: 15, font: 'sans', color: K.s, bold: true });
        const rows = [['finite sets', 'subspaces'], ['#S', 'dim V'], ['S_{1} ∪ S_{2}', 'V_{1} + V_{2}'], ['S_{1} ∩ S_{2}', 'V_{1} ∩ V_{2}'], ['S_{1} ∩ S_{2} = ∅', 'V_{1} ∩ V_{2} = {0}'], ['disjoint union', 'direct sum V_{1} ⊕ V_{2}']];
        rows.forEach(([a, b], i) => {
          const y = 118 + 36 * i;
          if (i === 0) { tx(ctx, a, x0 + 120, y, { size: 14.5, font: 'sans', color: C.GREY_B, bold: true }); tx(ctx, b, x0 + 320, y, { size: 14.5, font: 'sans', color: C.GREY_B, bold: true }); seg(ctx, x0 + 30, y + 16, x0 + 400, y + 16, C.GREY_D, { width: 1 }); return; }
          tx(ctx, a, x0 + 120, y, { size: 15, color: C.GREY_A });
          tx(ctx, '↔', cx, y, { size: 15, color: C.GREY_C });
          tx(ctx, b, x0 + 320, y, { size: 15, color: K.U });
        });
        tx(ctx, 'two sets or two subspaces: the formulas match', cx, 352, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'three: the subspace version fails (2C.19)', cx, 380, { size: 14.5, font: 'sans', color: K.bad });
      });
    }, { r: 0, sp: 0, key: 0, col: 0, d: 0 });
    const n = F.note(s, 'Then dim(V_{1} ∩ V_{2}) = m, dim V_{1} = m + j, and dim V_{2} = m + k.');
    s.step('2.43 Construction: pick basis v<sub>1</sub>.v<sub>m</sub> of V<sub>1</sub> ∩ V<sub>2</sub>; extend by u<sub>1</sub>.u<sub>j</sub> to a basis of V<sub>1</sub> and by w<sub>1</sub>.w<sub>k</sub> to a basis of V<sub>2</sub>', t => {
      F.say(t, n, 'Then dim(V_{1} ∩ V_{2}) = m, dim V_{1} = m + j, and dim V_{2} = m + k.');
    });
    s.step('2.44 Spanning: v<sub>1</sub>.v<sub>m</sub>, u<sub>1</sub>.u<sub>j</sub>, w<sub>1</sub>.w<sub>k</sub> lies in V<sub>1</sub> U V<sub>2</sub> and spans both V<sub>1</sub> and V<sub>2</sub>', t => {
      t.to(L, { r: 1, sp: 1 }, { dur: 1 });
      F.say(t, n, 'Therefore its span equals the smallest subspace containing both: V_{1} + V_{2}.');
    });
    s.step('2.45 Independence key step: if sum a<sub>r</sub> v<sub>r</sub> + sum b<sub>s</sub> u<sub>s</sub> + sum c<sub>t</sub> w<sub>t</sub> = 0', t => {
      t.to(L, { r: 2, sp: 0, key: 1 }, { dur: 0.9 });
      F.say(t, n, 'Isolate sum c_{t} w_{t} = −sum a_{r} v_{r} − sum b_{s} u_{s}: LHS is in V_{2} while RHS is in V_{1}.');
    });
    s.step('2.45 Collapse through V<sub>1</sub> ∩ V<sub>2</sub>: sum c<sub>t</sub> w<sub>t</sub> in V<sub>1</sub> ∩ V<sub>2</sub> ⇒ sum c<sub>t</sub> w<sub>t</sub> = sum d<sub>r</sub> v<sub>r</sub>', t => {
      t.to(L, { r: 3, col: 1 }, { dur: 0.9 });
      F.say(t, n, 'Independence of v_{1}.v_{m}, w_{1}.w_{k} forces c_{t} = 0; then indep of v_{1}.v_{m}, u_{1}.u_{j} forces a_{r} = b_{s} = 0.');
    });
    s.step('Book p. 48 Dictionary: #S ↔ dim V, union S<sub>1</sub> U S<sub>2</sub> ↔ sum V<sub>1</sub> + V<sub>2</sub>, disjoint ↔ direct sum', t => {
      t.to(L, { r: 4, d: 1 }, { dur: 1 });
      F.say(t, n, 'Warning (Exercise 2C.19): 3-way inclusion-exclusion fails for subspaces, e.g. 3 distinct lines in R^{2}.');
    });
    s.done();
  })();

})();
