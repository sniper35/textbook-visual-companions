/* Murphy, Reinforcement Learning: An Overview: canvas drawing helpers shared by all pages of the book. Load after
 * engine/scene.js and engine/plot.js. Everything draws on the 960 x 540 logical stage with Companion's palette.
 *
 *   const F = RLFig, K = F.K;
 *   const L = F.layer(s, (ctx, p) => { ... pure function of p.st ... }, { st: 0 });
 *   const n = F.note(s, 'first narration');
 *   s.step('caption', t => { t.to(L, { st: 1 }, { dur: 0.8 }); F.say(t, n, 'narration'); });
 *
 * F.G(p, k) is 0 before step k and 1 from step k on; F.W(p, k) is 1 only at step k; F.R(p, a, b) ramps from a to b.
 * Colour key: one colour per quantity for the whole book.
 */
(function () {
  'use strict';
  const { C, drawRich, FONT } = Companion;

  const K = {
    state: C.BLUE,      // states s, observations, belief states
    act: C.ORANGE,      // actions a, the policy's choice
    rew: C.GOLD,        // rewards r, returns G
    val: C.GREEN,       // V, Q, critics, the parameters w
    pol: C.TEAL,        // the policy pi, its parameters theta, the actor
    adv: C.PINK,        // TD error delta, advantage Adv, regret
    model: C.PURPLE_A,  // world model, transitions, imagined rollouts
    off: C.MAROON_A,    // behaviour policy, replay data, importance weights
    bad: C.RED,         // divergence, bias, a wrong or unsafe choice
    hi: C.YELLOW,       // the thing this step talks about
    white: C.WHITE, dim: C.GREY_A, muted: C.GREY_C, grid: '#1d222c',
    series: [C.BLUE, C.TEAL, C.GOLD, C.ORANGE, C.PURPLE_A, C.PINK, C.GREEN, C.RED],
  };

  const lerp = (a, b, u) => a + (b - a) * u;
  const clamp = (u, a = 0, b = 1) => Math.max(a, Math.min(b, u));
  const W = (p, k) => clamp(1 - Math.abs(p.st - k));
  const G = (p, k) => clamp(p.st - k + 1);
  const R = (p, a, b) => clamp((p.st - a) / (b - a));
  const Bt = (p, a, b) => Math.min(G(p, a), clamp(b + 1 - p.st));

  // ------------------------------------------------------------------ core primitives
  function seg(ctx, x1, y1, x2, y2, color, o = {}) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = o.width ?? 2;
    ctx.lineCap = o.cap || 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.restore();
  }

  function vec(ctx, x1, y1, x2, y2, color, o = {}) {
    const u = o.u ?? 1, w = o.width ?? 2.2, hs = o.head ?? 8.5;
    if (u <= 0.001) return;
    const ex = lerp(x1, x2, u), ey = lerp(y1, y2, u);
    const dx = ex - x1, dy = ey - y1, len = Math.hypot(dx, dy);
    if (len < 1.5) return;
    const ang = Math.atan2(dy, dx), h = Math.min(hs, len * 0.6);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = w;
    ctx.lineCap = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(ex - Math.cos(ang) * h * 0.8, ey - Math.sin(ang) * h * 0.8);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(ex - h * Math.cos(ang - 0.42), ey - h * Math.sin(ang - 0.42));
    ctx.lineTo(ex - h * Math.cos(ang + 0.42), ey - h * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function dot(ctx, x, y, color, r = 4.5, o = {}) {
    ctx.save();
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    if (o.hollow) {
      ctx.fillStyle = o.bg || C.BG;
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = o.width ?? 2;
      ctx.stroke();
    } else {
      ctx.fillStyle = color;
      ctx.fill();
    }
    ctx.restore();
  }

  function tx(ctx, str, x, y, o = {}) {
    return drawRich(ctx, str, x, y, Object.assign({ size: 13.5, color: C.GREY_A, font: 'sans', align: 'center' }, o));
  }

  function tw(ctx, str, o = {}) {
    const size = o.size ?? 13.5;
    const fam = o.font === 'mono' ? FONT.mono : o.font === 'math' ? FONT.serif : FONT.sans;
    ctx.save();
    ctx.font = `${o.bold ? '600 ' : ''}${size}px ${fam}`;
    const w = ctx.measureText(String(str).replace(/[_^]\{([^}]*)\}/g, '$1')).width;
    ctx.restore();
    return w;
  }

  function lines(ctx, str, maxW, o = {}) {
    const out = [];
    for (const para of String(str).split('\n')) {
      const words = para.split(' ');
      let cur = '';
      for (const w of words) {
        const t = cur ? cur + ' ' + w : w;
        if (tw(ctx, t, o) > maxW && cur) { out.push(cur); cur = w; } else cur = t;
      }
      out.push(cur);
    }
    return out;
  }

  function wrap(ctx, str, x, y, maxW, o = {}) {
    const size = o.size ?? 13.5, lh = o.lh ?? size * 1.35, L = lines(ctx, str, maxW, o);
    L.forEach((l, i) => tx(ctx, l, x, y + i * lh, Object.assign({ align: 'left' }, o, { size })));
    return L.length * lh;
  }

  function rrect(ctx, x, y, w, h, r) {
    r = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function panel(ctx, x, y, w, h, o = {}) {
    ctx.save();
    rrect(ctx, x, y, w, h, o.radius ?? 9);
    if (o.fill) {
      const a = ctx.globalAlpha;
      ctx.globalAlpha = a * (o.fillAlpha ?? 0.1);
      ctx.fillStyle = o.fill;
      ctx.fill();
      ctx.globalAlpha = a;
    }
    ctx.strokeStyle = o.color || C.GREY_D;
    ctx.lineWidth = o.width ?? 1.4;
    ctx.setLineDash(o.dash || []);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
    if (o.title) {
      tx(ctx, o.title, x + w / 2, y + 18, { size: o.titleSize ?? 13.5, color: o.titleColor || (o.color && o.color !== C.GREY_D ? o.color : C.GREY_A), bold: true });
    }
  }

  function facts(ctx, x, y, w, items, o = {}) {
    const lh = o.lh ?? 22, size = o.size ?? 13, top = o.title ? 34 : 12;
    const h = o.h ?? top + items.length * lh + 8;
    panel(ctx, x, y, w, h, { color: o.color || C.GREY_D, title: o.title, titleColor: o.titleColor || C.GREY_A, fill: o.fill, fillAlpha: 0.06 });
    items.forEach((it, i) => {
      const yy = y + top + i * lh + lh / 2 - 3;
      tx(ctx, it[0], x + 12, yy, { size, color: C.GREY_B, align: 'left', font: o.labelFont || 'sans' });
      tx(ctx, it[1], x + w - 12, yy, { size, color: it[2] || C.WHITE, align: 'right', font: o.valueFont || 'mono' });
    });
    return h;
  }

  function fade(ctx, a, fn) {
    if (a <= 0.003) return;
    ctx.save();
    ctx.globalAlpha *= clamp(a);
    fn();
    ctx.restore();
  }

  function layer(s, fn, props) {
    return s.custom(fn, Object.assign({ opacity: 1 }, props || {}));
  }

  function title(s, text, o = {}) {
    return s.text({ x: 480, y: o.y ?? 26, text, size: o.size ?? 16.5, font: 'sans', color: C.WHITE, align: 'center' });
  }

  function note(s, text, o = {}) {
    const size = o.size ?? 14, maxW = o.w ?? 900, cy = o.y ?? 504;
    return s.custom((ctx, p) => {
      if (!p.text) return;
      const L = lines(ctx, p.text, maxW, { size });
      const lh = size * 1.32, y0 = cy - (L.length - 1) * lh / 2;
      L.forEach((l, i) => tx(ctx, l, 480, y0 + i * lh, { size, color: o.color || C.YELLOW_D }));
    }, { opacity: 1, text });
  }

  function say(t, n, text) { t.set(n, { text }); }

  // Horizontal or vertical inline legend; items: [{ label, color, dash, swatch }]
  function legend(ctx, x, y, items, o = {}) {
    const size = o.size ?? 12.5, gap = o.gap ?? 18, rowH = o.rowH ?? 20;
    if (o.vertical) {
      items.forEach((it, i) => {
        const yy = y + i * rowH;
        if (it.swatch) {
          ctx.save(); ctx.fillStyle = it.color; ctx.fillRect(x, yy - 5, 12, 10); ctx.restore();
        } else {
          seg(ctx, x, yy, x + 16, yy, it.color, { width: 2.6, dash: it.dash });
        }
        tx(ctx, it.label, x + 22, yy, { size, color: it.textColor || C.GREY_A, align: 'left' });
      });
      return;
    }
    let cx = x;
    items.forEach(it => {
      if (it.swatch) {
        ctx.save(); ctx.fillStyle = it.color; ctx.fillRect(cx, y - 5, 11, 10); ctx.restore();
        cx += 16;
      } else {
        seg(ctx, cx, y, cx + 16, y, it.color, { width: 2.6, dash: it.dash });
        cx += 22;
      }
      const w = tx(ctx, it.label, cx, y, { size, color: it.textColor || C.GREY_A, align: 'left' });
      cx += w + gap;
    });
  }

  // ------------------------------------------------------------------ coordinate axes & curves
  // Axes supporting linear or base-10 log scales on either axis.
  // o: { x, y, w, h, xr, yr, xt, yt, xlab, ylab, fx, fy, logx, logy, ylabDx, gridX }
  function axes(o) {
    const lx = v => (o.logx ? Math.log10(v) : v);
    const ly = v => (o.logy ? Math.log10(v) : v);
    const [x0, x1] = o.xr.map(lx), [y0, y1] = o.yr.map(ly);
    const X = v => o.x + (lx(v) - x0) / (x1 - x0) * o.w;
    const Y = v => o.y + o.h - (ly(v) - y0) / (y1 - y0) * o.h;
    const P = { X, Y, x: o.x, y: o.y, w: o.w, h: o.h, xr: o.xr, yr: o.yr, logx: !!o.logx, logy: !!o.logy };
    P.draw = ctx => {
      const fx = o.fx || String, fy = o.fy || String;
      for (const v of o.yt || []) {
        const py = Y(v);
        seg(ctx, o.x, py, o.x + o.w, py, K.grid, { width: 1 });
        tx(ctx, fy(v), o.x - 8, py, { size: 12, color: C.GREY_C, align: 'right', font: o.tickFont || 'mono' });
      }
      for (const v of o.xt || []) {
        const px = X(v);
        if (o.gridX) seg(ctx, px, o.y, px, o.y + o.h, K.grid, { width: 1 });
        seg(ctx, px, o.y + o.h, px, o.y + o.h + 4, C.GREY_C, { width: 1.2 });
        tx(ctx, fx(v), px, o.y + o.h + 15, { size: 12, color: C.GREY_C, font: o.tickFont || 'mono' });
      }
      seg(ctx, o.x, o.y + o.h, o.x + o.w, o.y + o.h, C.GREY_C, { width: 1.4 });
      seg(ctx, o.x, o.y, o.x, o.y + o.h, C.GREY_C, { width: 1.4 });
      if (o.xlab) tx(ctx, o.xlab, o.x + o.w / 2, o.y + o.h + 34, { size: 13, color: C.GREY_B });
      if (o.ylab) {
        ctx.save();
        ctx.translate(o.x - (o.ylabDx ?? 46), o.y + o.h / 2);
        ctx.rotate(-Math.PI / 2);
        tx(ctx, o.ylab, 0, 0, { size: 13, color: C.GREY_B });
        ctx.restore();
      }
    };
    return P;
  }

  function polyline(ctx, P, pts, color, o = {}) {
    const u = o.u ?? 1, n = pts.length;
    if (u <= 0.001 || n < 2) return null;
    const m = (n - 1) * clamp(u), k = Math.floor(m);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = o.width ?? 2.4;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    ctx.moveTo(P.X(pts[0][0]), P.Y(pts[0][1]));
    for (let i = 1; i <= k; i++) ctx.lineTo(P.X(pts[i][0]), P.Y(pts[i][1]));
    let lastX = P.X(pts[k][0]), lastY = P.Y(pts[k][1]);
    if (k < n - 1 && m > k) {
      const a = pts[k], b = pts[k + 1], f = m - k;
      lastX = lerp(P.X(a[0]), P.X(b[0]), f);
      lastY = lerp(P.Y(a[1]), P.Y(b[1]), f);
      ctx.lineTo(lastX, lastY);
    }
    ctx.stroke();
    ctx.restore();
    if (o.dots) {
      for (let i = 0; i <= k; i++) dot(ctx, P.X(pts[i][0]), P.Y(pts[i][1]), color, o.r ?? 3.5, { hollow: o.hollow });
    }
    return [lastX, lastY];
  }

  // ------------------------------------------------------------------ RL pieces
  // Round state node: label inside, optional second line below.
  function node(ctx, x, y, label, o = {}) {
    const r = o.r ?? 22, col = o.color || K.state;
    ctx.save();
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    const a = ctx.globalAlpha;
    ctx.globalAlpha = a * (o.fillAlpha ?? 0.18);
    ctx.fillStyle = col;
    ctx.fill();
    ctx.globalAlpha = a;
    ctx.strokeStyle = col;
    ctx.lineWidth = o.width ?? 2;
    ctx.stroke();
    ctx.restore();
    tx(ctx, label, x, y, { size: o.size ?? 15, color: o.textColor || C.WHITE, font: o.font || 'math' });
    if (o.sub) tx(ctx, o.sub, x, y + r + 14, { size: 13, color: o.subColor || C.GREY_A, font: 'mono' });
  }

  // Arrow between two node centres that stops at their rims; bend > 0 curves it to the left of its direction.
  function link(ctx, x1, y1, x2, y2, o = {}) {
    const r1 = o.r1 ?? 22, r2 = o.r2 ?? 22, bend = o.bend ?? 0, col = o.color || C.GREY_B;
    const dx = x2 - x1, dy = y2 - y1, d = Math.hypot(dx, dy) || 1;
    const mx = (x1 + x2) / 2 + dy / d * bend * 2, my = (y1 + y2) / 2 - dx / d * bend * 2;  // control point
    const a1 = Math.atan2(my - y1, mx - x1), a2 = Math.atan2(my - y2, mx - x2);
    const sx = x1 + r1 * Math.cos(a1), sy = y1 + r1 * Math.sin(a1);
    const ex = x2 + (r2 + 2) * Math.cos(a2), ey = y2 + (r2 + 2) * Math.sin(a2);
    ctx.save();
    ctx.strokeStyle = ctx.fillStyle = col;
    ctx.lineWidth = o.width ?? 2;
    ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.quadraticCurveTo(mx, my, ex, ey);
    ctx.stroke();
    ctx.setLineDash([]);
    const h = o.head ?? 8.5, ang = Math.atan2(ey - my, ex - mx);
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(ex - h * Math.cos(ang - 0.42), ey - h * Math.sin(ang - 0.42));
    ctx.lineTo(ex - h * Math.cos(ang + 0.42), ey - h * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
    if (o.label) {
      const lx = (sx + 2 * mx + ex) / 4, ly = (sy + 2 * my + ey) / 4, off = o.labelOff ?? 13;
      tx(ctx, o.label, lx + dy / d * off, ly - dx / d * off, { size: o.size ?? 13, color: o.labelColor || col, font: o.font || 'mono' });
    }
  }

  // Grid world. o: { x, y, cell, rows, cols, value(r, c), text(r, c), arrow(r, c) -> 'U'|'D'|'L'|'R'|null, wall(r, c),
  //                  range: [lo, hi], color, hi: [r, c] }
  function grid(ctx, o) {
    const s = o.cell, [lo, hi] = o.range || [0, 1], D = { U: [0, -1], D: [0, 1], L: [-1, 0], R: [1, 0] };
    for (let r = 0; r < o.rows; r++) for (let c = 0; c < o.cols; c++) {
      const x = o.x + c * s, y = o.y + r * s;
      if (o.wall && o.wall(r, c)) { ctx.save(); ctx.fillStyle = C.GREY_D; ctx.fillRect(x + 1, y + 1, s - 2, s - 2); ctx.restore(); continue; }
      const v = o.value ? o.value(r, c) : null;
      ctx.save();
      if (v != null) {
        const a = ctx.globalAlpha;
        ctx.globalAlpha = a * (0.06 + 0.6 * clamp((v - lo) / ((hi - lo) || 1)));
        ctx.fillStyle = o.color || K.val;
        ctx.fillRect(x + 1, y + 1, s - 2, s - 2);
        ctx.globalAlpha = a;
      }
      const on = o.hi && o.hi[0] === r && o.hi[1] === c;
      ctx.strokeStyle = on ? K.hi : C.GREY_D;
      ctx.lineWidth = on ? 2.6 : 1;
      ctx.strokeRect(x + 1, y + 1, s - 2, s - 2);
      ctx.restore();
      const lbl = o.text ? o.text(r, c) : null, dir = o.arrow ? o.arrow(r, c) : null;
      if (lbl != null) tx(ctx, lbl, x + s / 2, y + (dir ? s * 0.32 : s / 2), { size: o.size ?? 13, color: C.WHITE, font: 'mono' });
      if (dir) {
        const [ux, uy] = D[dir], cx = x + s / 2, cy = y + (lbl != null ? s * 0.68 : s / 2), l = s * 0.17;
        vec(ctx, cx - ux * l, cy - uy * l, cx + ux * l, cy + uy * l, o.arrowColor || K.act, { width: 2.2, head: 7 });
      }
    }
  }

  // Vertical bars from a zero line. o: { x, y, w, h, vals, labels, colors, range: [lo, hi], fmt }
  function bars(ctx, o) {
    const n = o.vals.length, [lo, hi] = o.range, bw = o.w / n, Y = v => o.y + o.h - (v - lo) / (hi - lo) * o.h;
    const zero = Y(Math.min(Math.max(0, lo), hi)), fmt = o.fmt || (v => v.toFixed(2));
    seg(ctx, o.x, zero, o.x + o.w, zero, C.GREY_C, { width: 1.3 });
    o.vals.forEach((v, i) => {
      const x = o.x + i * bw + bw * 0.18, y = Y(v), up = y <= zero, col = (o.colors && o.colors[i]) || o.color || K.val;
      ctx.save();
      ctx.globalAlpha *= 0.75;
      ctx.fillStyle = col;
      ctx.fillRect(x, Math.min(y, zero), bw * 0.64, Math.abs(y - zero));
      ctx.restore();
      if (o.values !== false) tx(ctx, fmt(v), x + bw * 0.32, up ? y - 10 : y + 12, { size: 13, color: col, font: 'mono' });
      if (o.labels) tx(ctx, o.labels[i], x + bw * 0.32, o.y + o.h + 16, { size: 13, color: C.GREY_A, font: o.labelFont || 'math' });
    });
    return { X: i => o.x + (i + 0.5) * bw, Y };
  }

  // A row of token boxes (Chapter 6). items: [{ text, color, on }]; returns the x centre of each box.
  function tokens(ctx, x, y, items, o = {}) {
    const size = o.size ?? 13, gap = o.gap ?? 6, h = o.h ?? 28, xs = [];
    let cx = x;
    for (const it of items) {
      const w = tw(ctx, it.text, { size, font: 'mono' }) + 16, col = it.color || C.GREY_B;
      panel(ctx, cx, y - h / 2, w, h, { color: it.on ? K.hi : col, fill: col, fillAlpha: it.on ? 0.32 : 0.14, radius: 6, width: it.on ? 2.2 : 1.3 });
      tx(ctx, it.text, cx + w / 2, y, { size, color: C.WHITE, font: 'mono' });
      xs.push(cx + w / 2);
      cx += w + gap;
    }
    return xs;
  }

  window.RLFig = { K, lerp, clamp, W, G, R, Bt, seg, vec, dot, tx, tw, lines, wrap, rrect, panel, facts, fade, layer,
    title, note, say, legend, axes, polyline, node, link, grid, bars, tokens };
})();
