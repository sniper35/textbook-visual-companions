/* Rigollet, High-Dimensional Statistics (MIT 18.S997, 2015): drawing helpers shared by this book's scenes.
 * Load after engine/scene.js and before the chapter's script. Everything draws on a scene canvas in the
 * 960 x 540 logical stage; nothing here touches the shared engine.
 *
 *   const F = HdsFig, K = F.K;
 *   const L = F.layer(s, (ctx, p) => { ... draw as a pure function of p.st ... }, { st: 0 });
 *   s.step('caption', t => { t.to(L, { st: 1 }, { dur: 0.9 }); });
 *
 * One layer per scene whose prop st = 0, 1, 2, .. is the step index, so the poster frame and every step
 * are pure functions of time. F.W(p, k) is 1 only at step k, F.G(p, k) switches on at step k and stays on,
 * F.R(p, a, b) ramps 0 to 1 while st goes from a to b, F.Bt(p, a, b) is on from step a through step b.
 *
 * Colour key: K.truth teal (theta*, f, Sigma, the oracle), K.est blue (estimators), K.obs pink
 * (observations Y), K.noise rose (noise, the Gaussian reference), K.bound gold (the rate, the envelope),
 * K.err red (the error actually made), K.size green (n, d, k, M, packing points), K.dial lavender (tau,
 * delta, t, s), K.spec orange (singular values, eigenvalues), K.focus yellow (the item in play).
 * The design and dictionaries are white; constraint sets are a GREY_A outline over a GREY_D fill.
 */
(function () {
  'use strict';
  const { C, drawRich, FONT } = Companion;

  const K = {
    truth: C.TEAL, est: C.BLUE, obs: C.PINK, noise: C.MAROON_A, bound: C.GOLD, boundD: C.GOLD_E, err: C.RED,
    size: C.GREEN, dial: C.PURPLE_A, spec: C.ORANGE, focus: C.YELLOW, design: C.WHITE,
    setLine: C.GREY_A, setFill: C.GREY_D, dim: C.GREY_C, grid: '#1d2029',
  };

  const lerp = (a, b, u) => a + (b - a) * u;
  const clamp = (u, a = 0, b = 1) => Math.max(a, Math.min(b, u));
  const W = (p, k) => clamp(1 - Math.abs(p.st - k));
  const G = (p, k) => clamp(p.st - k + 1);
  const R = (p, a, b) => clamp((p.st - a) / (b - a));
  const Bt = (p, a, b) => Math.min(G(p, a), clamp(b + 1 - p.st));
  const minus = s => String(s).replace(/-/g, '−');
  const fx = (v, d = 2) => minus(Number(v).toFixed(d));
  // Canvas scientific form: 2.8×10^{−7}
  const sciC = (v, d = 1) => {
    if (v === 0) return '0';
    const e = Math.floor(Math.log10(Math.abs(v)));
    if (e >= -2 && e <= 3) return minus(String(+v.toPrecision(d + 1)));
    return `${minus((v / Math.pow(10, e)).toFixed(d))}×10^{${minus(String(e))}}`;
  };
  // HTML scientific form for captions: 2.8 × 10<sup>−7</sup>
  const sciH = (v, d = 1) => {
    if (v === 0) return '0';
    const e = Math.floor(Math.log10(Math.abs(v)));
    if (e >= -2 && e <= 3) return minus(String(+v.toPrecision(d + 1)));
    return `${minus((v / Math.pow(10, e)).toFixed(d))} × 10<sup>${minus(String(e))}</sup>`;
  };

  // ------------------------------------------------------------------ primitives
  function vec(ctx, x1, y1, x2, y2, color, o = {}) {
    const u = o.u ?? 1, w = o.width ?? 2.4, hs = o.head ?? 9;
    if (u <= 0.001) return;
    const ex = lerp(x1, x2, u), ey = lerp(y1, y2, u), dx = ex - x1, dy = ey - y1, len = Math.hypot(dx, dy);
    if (len < 1.5) return;
    const ang = Math.atan2(dy, dx), h = Math.min(hs, len * 0.6);
    ctx.save();
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = w; ctx.lineCap = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(ex - Math.cos(ang) * h * 0.8, ey - Math.sin(ang) * h * 0.8); ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(ex, ey);
    ctx.lineTo(ex - h * Math.cos(ang - 0.42), ey - h * Math.sin(ang - 0.42));
    ctx.lineTo(ex - h * Math.cos(ang + 0.42), ey - h * Math.sin(ang + 0.42));
    ctx.closePath(); ctx.fill();
    ctx.restore();
  }
  function seg(ctx, x1, y1, x2, y2, color, o = {}) {
    ctx.save();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.lineCap = o.cap || 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    ctx.restore();
  }
  function dot(ctx, x, y, color, r = 5, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
    if (o.hollow) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.stroke(); }
    else { ctx.fillStyle = color; ctx.fill(); }
    ctx.restore();
  }
  // Text; o: { size, color, font ('sans' default, 'mono', 'math'), align, bold }. Sans and math understand x_{1}, x^{2}.
  // Combining hats and bars (f̂, θ̂, f̄, X̄) are drawn by hand: canvas fonts place U+0302 and U+0304 badly.
  const ACC = /(\S[\u0302\u0304])/u;
  function tx(ctx, str, x, y, o = {}) {
    const op = Object.assign({ size: 14, color: C.GREY_A, font: 'sans', align: 'center' }, o);
    str = String(str);
    if (!/[\u0302\u0304]/.test(str)) return drawRich(ctx, str, x, y, op);
    const pieces = str.split(ACC).filter(q => q !== '');
    const left = Object.assign({}, op, { align: 'left' });
    const widthOf = q => { ctx.save(); ctx.globalAlpha = 0; const w = drawRich(ctx, q, 0, -999, left); ctx.restore(); return w; };
    const ws = pieces.map(q => widthOf(ACC.test(q) ? q[0] : q));
    const total = ws.reduce((a, b) => a + b, 0), sz = op.size;
    let cx = op.align === 'center' ? x - total / 2 : op.align === 'right' ? x - total : x;
    pieces.forEach((q, i) => {
      if (ACC.test(q)) {
        const base = q[0], acc = q[1];
        drawRich(ctx, base, cx, y, left);
        const tall = /[A-Zbdfhklθδλ]/.test(base), mid = cx + ws[i] / 2 + (op.font === 'math' ? sz * 0.08 : 0);
        const yt = y - sz * (tall ? 0.78 : 0.56), hw = Math.max(ws[i] * 0.42, sz * 0.2);
        ctx.save(); ctx.strokeStyle = op.color; ctx.lineWidth = Math.max(1.1, sz / 12); ctx.lineCap = 'round'; ctx.lineJoin = 'round';
        ctx.beginPath();
        if (acc === '\u0302') { ctx.moveTo(mid - hw, yt + sz * 0.1); ctx.lineTo(mid, yt - sz * 0.04); ctx.lineTo(mid + hw, yt + sz * 0.1); }
        else { ctx.moveTo(mid - hw, yt + sz * 0.04); ctx.lineTo(mid + hw, yt + sz * 0.04); }
        ctx.stroke(); ctx.restore();
      } else drawRich(ctx, q, cx, y, left);
      cx += ws[i];
    });
    return total;
  }
  function tw(ctx, str, o = {}) {
    const size = o.size ?? 14, fam = o.font === 'mono' ? FONT.mono : o.font === 'math' ? FONT.serif : FONT.sans;
    ctx.save(); ctx.font = `${o.bold ? '600 ' : ''}${size}px ${fam}`;
    const w = ctx.measureText(String(str).replace(/[_^]\{([^}]*)\}/g, '$1')).width; ctx.restore();
    return w;
  }
  function lines(ctx, str, maxW, o = {}) {
    const out = [];
    for (const para of String(str).split('\n')) {
      let cur = '';
      for (const w of para.split(' ')) {
        const t = cur ? cur + ' ' + w : w;
        if (tw(ctx, t, o) > maxW && cur) { out.push(cur); cur = w; } else cur = t;
      }
      out.push(cur);
    }
    return out;
  }
  // Wrapped text block (no truncation): lines start at y. Returns the height used.
  function wrap(ctx, str, x, y, maxW, o = {}) {
    const size = o.size ?? 14, lh = o.lh ?? size * 1.35, L = lines(ctx, str, maxW, o);
    L.forEach((l, i) => tx(ctx, l, x, y + i * lh, Object.assign({ align: 'left' }, o, { size })));
    return L.length * lh;
  }
  function rrect(ctx, x, y, w, h, r) {
    r = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }
  // A rounded panel with an optional title. o: { color, fill, fillAlpha, dash, width, title, titleColor, radius }
  function panel(ctx, x, y, w, h, o = {}) {
    ctx.save();
    rrect(ctx, x, y, w, h, o.radius ?? 10);
    if (o.fill) { ctx.globalAlpha *= o.fillAlpha ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.12; }
    ctx.strokeStyle = o.color || C.GREY_D; ctx.lineWidth = o.width ?? 1.5;
    ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.setLineDash([]);
    ctx.restore();
    if (o.title) tx(ctx, o.title, x + w / 2, y + 18, { size: o.titleSize ?? 14, color: o.titleColor || o.color || C.GREY_A, bold: true });
  }
  function box(ctx, x, y, w, h, label, color, o = {}) {
    ctx.save();
    rrect(ctx, x, y, w, h, o.radius ?? 6);
    ctx.globalAlpha *= o.fillAlpha ?? 0.16; ctx.fillStyle = o.fill || color; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.16;
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.8; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.setLineDash([]);
    ctx.restore();
    if (label !== '' && label != null) tx(ctx, label, x + w / 2, y + h / 2 + 1, { size: o.size ?? 14, color: o.textColor || C.WHITE, font: o.font || 'sans', bold: o.bold });
  }
  function fade(ctx, a, fn) {
    if (a <= 0.003) return;
    ctx.save(); ctx.globalAlpha *= clamp(a); fn(); ctx.restore();
  }
  function layer(s, fn, props) { return s.custom(fn, Object.assign({ opacity: 1 }, props || {})); }
  // Lines of text, one per row: [text, color, size, font, bold]. o: { lh, align, size, font }
  function rows(ctx, arr, x, y0, o = {}) {
    const lh = o.lh ?? 22;
    arr.forEach((r, i) => {
      if (!r) return;
      tx(ctx, r[0], x, y0 + i * lh, { size: r[2] || o.size || 14, color: r[1] || C.GREY_A, font: r[3] || o.font || 'sans', align: o.align || 'left', bold: r[4] });
    });
  }
  // A panel of label/value pairs. items: [[label, value, color]]. o: { title, lw, size, lh, h }
  function facts(ctx, x, y, w, items, o = {}) {
    const lh = o.lh ?? 23, size = o.size ?? 14, top = o.title ? 34 : 14, h = o.h ?? top + items.length * lh + 6;
    panel(ctx, x, y, w, h, { color: o.color || C.GREY_D, title: o.title, titleColor: o.titleColor || C.GREY_A, fill: o.fill, fillAlpha: 0.06 });
    items.forEach((it, i) => {
      const yy = y + top + i * lh + lh / 2 - 4;
      tx(ctx, it[0], x + 12, yy, { size, color: it[3] || C.GREY_B, align: 'left', font: o.labelFont || 'sans' });
      tx(ctx, it[1], x + w - 12, yy, { size, color: it[2] || C.WHITE, align: 'right', font: o.valueFont || 'sans' });
    });
    return h;
  }
  // A key of coloured line swatches: items [[label, color, dash]]; o: { size, lh, w (swatch) }
  function legend(ctx, x, y, items, o = {}) {
    const lh = o.lh ?? 22, sw = o.w ?? 22, size = o.size ?? 13.5;
    items.forEach((it, i) => {
      if (!it) return;
      const yy = y + i * lh;
      if (it[2] === 'dot') dot(ctx, x + sw / 2, yy, it[1], 4.5);
      else if (it[2] === 'box') { ctx.save(); ctx.globalAlpha *= 0.6; ctx.fillStyle = it[1]; ctx.fillRect(x, yy - 6, sw, 12); ctx.restore(); }
      else seg(ctx, x, yy, x + sw, yy, it[1], { width: 3, dash: it[2] || [] });
      tx(ctx, it[0], x + sw + 8, yy, { size, color: it[3] || C.GREY_A, align: 'left' });
    });
  }
  // A curly brace from (x, y1) to (x, y2) opening to the right when dir = 1 (left when -1), with a label.
  function brace(ctx, x, y1, y2, color, label, o = {}) {
    const d = (o.dir ?? 1) * (o.depth ?? 9), ym = (y1 + y2) / 2;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.8; ctx.beginPath();
    ctx.moveTo(x, y1); ctx.quadraticCurveTo(x + d, y1, x + d, y1 + Math.min(12, (ym - y1) / 2));
    ctx.lineTo(x + d, ym - 6); ctx.quadraticCurveTo(x + d, ym, x + 2 * d, ym);
    ctx.quadraticCurveTo(x + d, ym, x + d, ym + 6); ctx.lineTo(x + d, y2 - Math.min(12, (y2 - ym) / 2));
    ctx.quadraticCurveTo(x + d, y2, x, y2); ctx.stroke(); ctx.restore();
    if (label) tx(ctx, label, x + 2 * d + (o.dir === -1 ? -6 : 6), ym, { size: o.size ?? 14, color, align: o.dir === -1 ? 'right' : 'left', font: o.font || 'sans' });
  }

  // ------------------------------------------------------------------ charts
  // Axes mapping data ranges to stage. o: { x, y, w, h, xr, yr, xt, yt, xlab, ylab, fx, fy, logx, logy, ylabDx, zero }
  function axes(o) {
    const lx = v => (o.logx ? Math.log10(v) : v), ly = v => (o.logy ? Math.log10(v) : v);
    const [x0, x1] = o.xr.map(lx), [y0, y1] = o.yr.map(ly);
    const X = v => o.x + (lx(v) - x0) / (x1 - x0) * o.w, Y = v => o.y + o.h - (ly(v) - y0) / (y1 - y0) * o.h;
    const P = { X, Y, x: o.x, y: o.y, w: o.w, h: o.h, xr: o.xr, yr: o.yr };
    P.draw = ctx => {
      const ffx = o.fx || (v => minus(String(v))), ffy = o.fy || (v => minus(String(v)));
      for (const v of o.yt || []) { seg(ctx, o.x, Y(v), o.x + o.w, Y(v), K.grid, { width: 1 }); tx(ctx, ffy(v), o.x - 7, Y(v), { size: 13, color: C.GREY_C, align: 'right' }); }
      for (const v of o.xt || []) tx(ctx, ffx(v), X(v), o.y + o.h + 15, { size: 13, color: C.GREY_C });
      const ya = o.zero && y0 < 0 && y1 > 0 ? Y(0) : o.y + o.h;
      seg(ctx, o.x, ya, o.x + o.w, ya, C.GREY_C, { width: 1.3 });
      seg(ctx, o.x, o.y, o.x, o.y + o.h, C.GREY_C, { width: 1.3 });
      if (o.xlab) tx(ctx, o.xlab, o.x + o.w / 2, o.y + o.h + 36, { size: 14, color: C.GREY_B, font: o.labFont || 'sans' });
      if (o.ylab) {
        ctx.save(); ctx.translate(o.x - (o.ylabDx ?? 44), o.y + o.h / 2); ctx.rotate(-Math.PI / 2);
        tx(ctx, o.ylab, 0, 0, { size: 14, color: C.GREY_B, font: o.labFont || 'sans' }); ctx.restore();
      }
    };
    // Clip drawing to the plot box (a little margin).
    P.clip = (ctx, fn) => { ctx.save(); ctx.beginPath(); ctx.rect(o.x - 3, o.y - 6, o.w + 6, o.h + 9); ctx.clip(); fn(); ctx.restore(); };
    return P;
  }
  // Polyline through [[x, y]] on axes P, drawn up to fraction u of the points. o: { width, dash, dots, r, u }
  function polyline(ctx, P, pts, color, o = {}) {
    const u = o.u ?? 1, n = pts.length;
    if (u <= 0.001 || n < 2) return;
    const m = (n - 1) * clamp(u), k = Math.floor(m);
    P.clip(ctx, () => {
      ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.lineJoin = 'round'; ctx.setLineDash(o.dash || []);
      ctx.beginPath(); ctx.moveTo(P.X(pts[0][0]), P.Y(pts[0][1]));
      for (let i = 1; i <= k; i++) ctx.lineTo(P.X(pts[i][0]), P.Y(pts[i][1]));
      if (k < n - 1 && m > k) { const a = pts[k], b = pts[k + 1], f = m - k; ctx.lineTo(lerp(P.X(a[0]), P.X(b[0]), f), lerp(P.Y(a[1]), P.Y(b[1]), f)); }
      ctx.stroke();
    });
    if (o.dots) for (let i = 0; i <= k; i++) dot(ctx, P.X(pts[i][0]), P.Y(pts[i][1]), color, o.r ?? 3.5);
  }
  // A function g sampled on [a, b] (default the x range) and drawn with polyline.
  function fn(ctx, P, g, color, o = {}) {
    const a = o.a ?? P.xr[0], b = o.b ?? P.xr[1], n = o.n ?? 240, pts = [];
    for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n; pts.push([x, g(x)]); }
    polyline(ctx, P, pts, color, o);
  }
  // Fill between two curves lo(x), hi(x) on [a, b]. o: { alpha, n }
  function band(ctx, P, lo, hi, color, o = {}) {
    const a = o.a ?? P.xr[0], b = o.b ?? P.xr[1], n = o.n ?? 160;
    P.clip(ctx, () => {
      ctx.globalAlpha *= o.alpha ?? 0.25; ctx.fillStyle = color; ctx.beginPath();
      for (let i = 0; i <= n; i++) { const x = a + (b - a) * i / n; i ? ctx.lineTo(P.X(x), P.Y(hi(x))) : ctx.moveTo(P.X(x), P.Y(hi(x))); }
      for (let i = n; i >= 0; i--) { const x = a + (b - a) * i / n; ctx.lineTo(P.X(x), P.Y(lo(x))); }
      ctx.closePath(); ctx.fill();
    });
  }
  // Points [[x, y]] (or xs, ys arrays) on axes P; the first u fraction shown. o: { r, hollow, u, alpha }
  function scatter(ctx, P, xs, ys, color, o = {}) {
    const n = xs.length, m = Math.round(n * clamp(o.u ?? 1));
    ctx.save(); ctx.globalAlpha *= o.alpha ?? 1;
    for (let i = 0; i < m; i++) dot(ctx, P.X(xs[i]), P.Y(ys[i]), color, o.r ?? 3, { hollow: o.hollow });
    ctx.restore();
  }
  // Histogram from bin edges and counts on axes P (y in the same units as counts or a density). o: { alpha, u, scale, hi (index set to colour) }
  function hist(ctx, P, edges, counts, color, o = {}) {
    const u = clamp(o.u ?? 1), sc = o.scale ?? 1;
    counts.forEach((c, i) => {
      const x0 = P.X(edges[i]), x1 = P.X(edges[i + 1]), y = P.Y(c * sc * u), yb = P.Y(P.yr[0]);
      const col = o.hiColor && o.hi && o.hi(i) ? o.hiColor : color;
      ctx.save(); ctx.globalAlpha *= o.alpha ?? 0.7; ctx.fillStyle = col; ctx.fillRect(x0 + 0.5, y, Math.max(0.5, x1 - x0 - 1), yb - y); ctx.restore();
    });
  }
  // Vertical bars: vals; o: { x, y, w, h, max, color(i), labels, fmt, u, gap, size }
  function bars(ctx, vals, o) {
    const n = vals.length, gap = o.gap ?? 8, bw = (o.w - gap * (n + 1)) / n, mx = o.max ?? Math.max(...vals), u = o.u ?? 1;
    seg(ctx, o.x, o.y + o.h, o.x + o.w, o.y + o.h, C.GREY_C, { width: 1.3 });
    vals.forEach((v, i) => {
      const bx = o.x + gap + i * (bw + gap), bh = o.h * v / mx * clamp(u), col = typeof o.color === 'function' ? o.color(i) : (o.color || K.est);
      ctx.save(); ctx.globalAlpha *= 0.75; ctx.fillStyle = col; ctx.fillRect(bx, o.y + o.h - bh, bw, bh); ctx.restore();
      if (o.fmt && u > 0.95) tx(ctx, o.fmt(v, i), bx + bw / 2, o.y + o.h - bh - 11, { size: o.size ?? 13, color: col });
      if (o.labels) tx(ctx, o.labels[i], bx + bw / 2, o.y + o.h + 15, { size: o.lsize ?? 13, color: C.GREY_B });
    });
  }
  // Stem plot of a vector v (index 1..d) on axes P: a dot per coordinate with a thin stem to 0.
  // o: { r, hollow, stem (bool), color(i) }
  function stems(ctx, P, v, color, o = {}) {
    v.forEach((y, i) => {
      const x = i + 1, col = typeof o.color === 'function' ? o.color(i) : color;
      if (o.stem !== false) seg(ctx, P.X(x), P.Y(0), P.X(x), P.Y(y), col, { width: 1.2 });
      dot(ctx, P.X(x), P.Y(y), col, o.r ?? 3.2, { hollow: o.hollow });
    });
  }
  // A Gaussian density drawn sideways at stage x, centred at stage y (mu), sd in stage units, max width wmax.
  function sideBell(ctx, x, yMu, sdPx, wmax, color, o = {}) {
    const n = 60, k = o.k ?? 3;
    ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = o.width ?? 1.8;
    ctx.beginPath(); ctx.moveTo(x, yMu - k * sdPx);
    for (let i = 0; i <= n; i++) { const z = -k + 2 * k * i / n; ctx.lineTo(x + wmax * Math.exp(-z * z / 2), yMu + z * sdPx); }
    ctx.lineTo(x, yMu + k * sdPx); ctx.stroke();
    ctx.globalAlpha *= o.alpha ?? 0.18; ctx.closePath(); ctx.fill();
    ctx.restore();
  }
  // A matrix as a heat map: rows of numbers in cells of size cs; diverging colour (pos, neg) scaled by vmax.
  // o: { pos, neg, vmax, grid, u (fraction of rows shown), label, labelColor }
  function heat(ctx, x, y, M, cs, o = {}) {
    const pos = o.pos || K.truth, neg = o.neg || C.MAROON_A, vm = o.vmax ?? Math.max(...M.flat().map(Math.abs)), nr = M.length, nc = M[0].length;
    const shown = Math.round(nr * clamp(o.u ?? 1));
    for (let i = 0; i < shown; i++) for (let j = 0; j < nc; j++) {
      const v = M[i][j], a = clamp(Math.abs(v) / vm);
      ctx.save(); ctx.globalAlpha *= 0.08 + 0.92 * a; ctx.fillStyle = v >= 0 ? pos : neg; ctx.fillRect(x + j * cs, y + i * cs, cs - (o.gap ?? 0.5), cs - (o.gap ?? 0.5)); ctx.restore();
    }
    ctx.save(); ctx.strokeStyle = o.frame || C.GREY_C; ctx.lineWidth = 1.2; ctx.strokeRect(x - 1, y - 1, nc * cs + 1, nr * cs + 1); ctx.restore();
    if (o.label) tx(ctx, o.label, x + nc * cs / 2, y - 14, { size: o.labelSize ?? 15, color: o.labelColor || C.GREY_A, font: o.labelFont || 'sans' });
    return { w: nc * cs, h: nr * cs };
  }
  // Outline of the unit lq ball in 2D at stage centre (cx, cy), radius rad px. o: { fill, fillAlpha, width, dash }
  function lqBall(ctx, cx, cy, rad, q, color, o = {}) {
    const n = 360;
    ctx.save(); ctx.beginPath();
    for (let i = 0; i <= n; i++) {
      const a = 2 * Math.PI * i / n, c = Math.cos(a), s = Math.sin(a);
      const r = q === Infinity ? 1 / Math.max(Math.abs(c), Math.abs(s)) : Math.pow(Math.pow(Math.abs(c), q) + Math.pow(Math.abs(s), q), -1 / q);
      const px = cx + rad * r * c, py = cy - rad * r * s;
      i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    }
    ctx.closePath();
    if (o.fill) { ctx.globalAlpha *= o.fillAlpha ?? 0.35; ctx.fillStyle = o.fill; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.35; }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // Standard normal helpers used by several pages (Abramowitz-Stegun 7.1.26 erf, |error| < 1.5e-7).
  function erf(x) {
    const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
    return s * y;
  }
  const Phi = x => 0.5 * (1 + erf(x / Math.SQRT2));
  const phi = x => Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI);
  // Seeded uniform generator (mulberry32) for scenes that scatter decorative points; data points come from checks.
  function rand(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  window.HdsFig = { K, C, lerp, clamp, W, G, R, Bt, minus, fx, sciC, sciH, vec, seg, dot, tx, tw, lines, wrap, rrect, panel, box,
    fade, layer, rows, facts, legend, brace, axes, polyline, fn, band, scatter, hist, bars, stems, sideBell, heat, lqBall,
    erf, Phi, phi, rand };
})();
