/* Axler, Linear Algebra Done Right 4e: drawing helpers shared by this book's scenes.
 * Load after engine/scene.js and engine/plot.js. Everything here draws on a scene canvas in the
 * 960 x 540 logical stage; nothing here touches the shared engine.
 *
 *   const F = AxFig;
 *   const L = F.layer(s, (ctx, p) => { ... draw with F.vec, F.plane ... }, { a: 0, b: 0 });
 *   s.step('...', t => { t.to(L, { a: 1 }); F.say(t, note, 'readout text'); });
 *
 * A layer is one s.custom object whose numeric props (0 to 1 fades, progress values, positions)
 * are animated by t.to like any other object, so the poster frame and every step are pure
 * functions of time.
 */
(function () {
  'use strict';
  const { C, drawRich } = Companion;

  const lerp = (a, b, u) => a + (b - a) * u;
  const clamp = (u, a = 0, b = 1) => Math.max(a, Math.min(b, u));

  // An arrow from (x1, y1) to (x2, y2), drawn up to fraction u of its length.
  function vec(ctx, x1, y1, x2, y2, color, o = {}) {
    const u = o.u ?? 1, w = o.width ?? 2.8, hs = o.head ?? 10;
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
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.lineCap = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    ctx.restore();
  }

  function dot(ctx, x, y, color, r = 5, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
    if (o.hollow) { ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke(); }
    else { ctx.fillStyle = color; ctx.fill(); }
    ctx.restore();
  }

  // Text with math markup (x_{1}, x^{2}); o: { size, color, font, align, bold }.
  function tx(ctx, str, x, y, o = {}) {
    return drawRich(ctx, str, x, y, Object.assign({ size: 15, color: C.GREY_A, font: 'math', align: 'center' }, o));
  }

  // A rounded panel with an optional title at its top edge.
  function panel(ctx, x, y, w, h, o = {}) {
    ctx.save();
    const r = o.radius ?? 10;
    ctx.beginPath();
    ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
    if (o.fill) { const a0 = ctx.globalAlpha; ctx.globalAlpha *= o.fillAlpha ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.globalAlpha = a0; }
    ctx.strokeStyle = o.color || C.GREY_D; ctx.lineWidth = o.width ?? 1.5;
    ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.setLineDash([]);
    ctx.restore();
    if (o.title) tx(ctx, o.title, x + w / 2, y + 20, { size: 14.5, font: 'sans', color: o.titleColor || o.color || C.GREY_A, bold: true });
  }

  // A coordinate frame in a box. Returns { X, Y, draw(ctx, o) } where X, Y map data to stage units.
  // o: { x, y, w, h, xr, yr, equal (keep 1:1 by shrinking the box), ticks, grid, xlab, ylab }
  function plane(o) {
    let { x, y, w, h } = o;
    const [x0, x1] = o.xr, [y0, y1] = o.yr;
    if (o.equal !== false) {
      const k = Math.min(w / (x1 - x0), h / (y1 - y0));
      const nw = k * (x1 - x0), nh = k * (y1 - y0);
      x += (w - nw) / 2; y += (h - nh) / 2; w = nw; h = nh;
    }
    const X = v => x + (v - x0) / (x1 - x0) * w, Y = v => y + h - (v - y0) / (y1 - y0) * h;
    const P = { x, y, w, h, X, Y, k: w / (x1 - x0) };
    P.draw = (ctx, d = {}) => {
      ctx.save();
      if (o.grid !== false) {
        ctx.strokeStyle = '#1b1e27'; ctx.lineWidth = 1;
        for (let v = Math.ceil(x0); v <= x1; v += o.step || 1) { ctx.beginPath(); ctx.moveTo(X(v), y); ctx.lineTo(X(v), y + h); ctx.stroke(); }
        for (let v = Math.ceil(y0); v <= y1; v += o.step || 1) { ctx.beginPath(); ctx.moveTo(x, Y(v)); ctx.lineTo(x + w, Y(v)); ctx.stroke(); }
      }
      ctx.strokeStyle = d.axis || C.GREY_C; ctx.lineWidth = 1.4;
      if (y0 <= 0 && y1 >= 0) { ctx.beginPath(); ctx.moveTo(x, Y(0)); ctx.lineTo(x + w, Y(0)); ctx.stroke(); }
      if (x0 <= 0 && x1 >= 0) { ctx.beginPath(); ctx.moveTo(X(0), y); ctx.lineTo(X(0), y + h); ctx.stroke(); }
      ctx.restore();
      if (o.xlab) tx(ctx, o.xlab, x + w + 4, (y0 <= 0 && y1 >= 0 ? Y(0) : y + h) - 12, { size: 14, color: C.GREY_B, align: 'right' });
      if (o.ylab) tx(ctx, o.ylab, (x0 <= 0 && x1 >= 0 ? X(0) : x) + 8, y + 10, { size: 14, color: C.GREY_B, align: 'left' });
      if (o.ticks) {
        for (const v of o.ticks.x || []) tx(ctx, String(v), X(v), (y0 <= 0 && y1 >= 0 ? Y(0) : y + h) + 13, { size: 12.5, font: 'sans', color: C.GREY_C });
        for (const v of o.ticks.y || []) tx(ctx, String(v), (x0 <= 0 && x1 >= 0 ? X(0) : x) - 6, Y(v), { size: 12.5, font: 'sans', color: C.GREY_C, align: 'right' });
      }
    };
    return P;
  }

  // An ellipse standing for a set; o.fill tints it, o.label sits at (lx, ly) if given.
  function blob(ctx, cx, cy, rx, ry, color, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.ellipse(cx, cy, rx, ry, o.rot || 0, 0, 2 * Math.PI);
    const a0 = ctx.globalAlpha; ctx.globalAlpha *= o.fillAlpha ?? 0.1; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha = a0;
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }

  // A curved arrow from (x1,y1) to (x2,y2) bulging by `bend` (stage units, sign picks the side).
  function bow(ctx, x1, y1, x2, y2, color, o = {}) {
    const bend = o.bend ?? 40, u = o.u ?? 1;
    if (u <= 0.001) return;
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2, len = Math.hypot(x2 - x1, y2 - y1) || 1;
    const cx = mx - (y2 - y1) / len * bend, cy = my + (x2 - x1) / len * bend;
    const q = t => [(1 - t) * (1 - t) * x1 + 2 * (1 - t) * t * cx + t * t * x2, (1 - t) * (1 - t) * y1 + 2 * (1 - t) * t * cy + t * t * y2];
    ctx.save();
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.lineCap = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.moveTo(x1, y1);
    const n = 40;
    for (let i = 1; i <= n; i++) { const [a, b] = q(u * i / n); ctx.lineTo(a, b); }
    ctx.stroke(); ctx.setLineDash([]);
    const [ex, ey] = q(u), [px, py] = q(Math.max(0, u - 0.04)), ang = Math.atan2(ey - py, ex - px), hs = o.head ?? 9;
    ctx.beginPath(); ctx.moveTo(ex, ey);
    ctx.lineTo(ex - hs * Math.cos(ang - 0.42), ey - hs * Math.sin(ang - 0.42));
    ctx.lineTo(ex - hs * Math.cos(ang + 0.42), ey - hs * Math.sin(ang + 0.42));
    ctx.closePath(); ctx.fill();
    ctx.restore();
    if (o.label) tx(ctx, o.label, cx, cy + (bend > 0 ? 14 : -14), { size: 14, color });
  }

  // A row of boxed slots, one per entry: the picture of a list (x_1, ..., x_n) in F^n.
  // vals: strings; o: { cw, ch, color(i), textColor(i), gap, size, paren }
  function slots(ctx, x, y, vals, o = {}) {
    const cw = o.cw ?? 46, ch = o.ch ?? 38, gap = o.gap ?? 6, size = o.size ?? 15.5;
    vals.forEach((v, i) => {
      const bx = x + i * (cw + gap), col = typeof o.color === 'function' ? o.color(i) : (o.color || C.GREY_B);
      ctx.save();
      ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 1.6;
      ctx.beginPath(); ctx.rect(bx, y, cw, ch); ctx.stroke();
      if (o.fill) { ctx.globalAlpha *= 0.14; ctx.fillStyle = typeof o.fill === 'function' ? o.fill(i) : o.fill; ctx.fillRect(bx, y, cw, ch); }
      ctx.restore();
      tx(ctx, v, bx + cw / 2, y + ch / 2 + 1, { size, color: typeof o.textColor === 'function' ? o.textColor(i) : (o.textColor || C.WHITE) });
    });
    return x + vals.length * (cw + gap) - gap;
  }

  // A matrix with bracket edges; cells: array of rows of strings. o: { cw, ch, color(r,c), size }
  function matrix(ctx, x, y, cells, o = {}) {
    const cw = o.cw ?? 40, ch = o.ch ?? 30, rows = cells.length, cols = cells[0].length, size = o.size ?? 15;
    const W = cols * cw, H = rows * ch, br = o.bracket || C.GREY_B;
    ctx.save(); ctx.strokeStyle = br; ctx.lineWidth = 1.8; ctx.beginPath();
    ctx.moveTo(x + 7, y); ctx.lineTo(x, y); ctx.lineTo(x, y + H); ctx.lineTo(x + 7, y + H);
    ctx.moveTo(x + W - 7, y); ctx.lineTo(x + W, y); ctx.lineTo(x + W, y + H); ctx.lineTo(x + W - 7, y + H);
    ctx.stroke(); ctx.restore();
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const col = o.color ? o.color(r, c) : C.WHITE;
      if (o.bg) { const b = o.bg(r, c); if (b) { ctx.save(); ctx.globalAlpha *= 0.2; ctx.fillStyle = b; ctx.fillRect(x + c * cw + 3, y + r * ch + 2, cw - 6, ch - 4); ctx.restore(); } }
      tx(ctx, cells[r][c], x + c * cw + cw / 2, y + r * ch + ch / 2 + 1, { size, color: col });
    }
    return { W, H };
  }

  // Run fn with globalAlpha scaled by a (skips when a is ~0).
  function fade(ctx, a, fn) {
    if (a <= 0.003) return;
    ctx.save(); ctx.globalAlpha *= clamp(a); fn(); ctx.restore();
  }

  // A layer: one custom object, visible from the poster frame on (opacity 1).
  function layer(s, fn, props) { return s.custom(fn, Object.assign({ opacity: 1 }, props || {})); }

  // Title at the top of the stage.
  function title(s, text, o = {}) {
    return s.text({ x: 480, y: o.y ?? 30, text, size: o.size ?? 17, font: 'sans', color: C.WHITE, align: 'center' });
  }

  // Narration under the picture, wrapped to at most two lines centred on y; change it in a step
  // with say(t, note, text).
  function note(s, text, o = {}) {
    const size = o.size ?? 14.5, maxW = o.w ?? 880, cy = o.y ?? 508;
    return s.custom((ctx, p) => {
      if (!p.text) return;
      ctx.font = `${size}px ${Companion.FONT.sans}`;
      const words = String(p.text).split(' '), lines = [];
      let cur = '';
      for (const w of words) {
        const tryL = cur ? cur + ' ' + w : w;
        if (ctx.measureText(tryL).width > maxW && cur) { lines.push(cur); cur = w; } else cur = tryL;
      }
      if (cur) lines.push(cur);
      const lh = size * 1.35, y0 = cy - (lines.length - 1) * lh / 2;
      lines.forEach((l, i) => tx(ctx, l, 480, y0 + i * lh, { size, font: 'sans', color: o.color || C.YELLOW_D }));
    }, { opacity: 1, text });
  }
  function say(t, n, text) { t.set(n, { text }); }

  window.AxFig = { lerp, clamp, vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, layer, title, note, say, C };
})();
