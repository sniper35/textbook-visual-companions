/* Allal et al., The Smol Training Playbook (Hugging Face, Oct. 2025): reusable canvas drawing helpers
 * shared across chapters. Load after engine/scene.js and engine/plot.js. Draws on the 960 x 540 logical
 * stage using Companion.C, Companion.drawRich, and Companion.FONT; nothing here modifies the shared engine.
 *
 *   const F = SmolFig, K = F.K;
 *   const L = F.layer(s, (ctx, p) => { ... pure function of p.st ... }, { st: 0 });
 *   const n = F.note(s, 'first narration');
 *   s.step('caption', t => { t.to(L, { st: 1 }, { dur: 0.8 }); F.say(t, n, 'narration'); });
 *
 * Colour key:
 *   K.base  BLUE     baseline dense model, MHA, Cosine, AdamW, SFT baseline
 *   K.cand  TEAL     candidate improvement: GQA, NoPE, MoE, WSD, APO-zero, RLVR
 *   K.lr    GOLD     learning rate, WSD schedule envelope, compute budget C / scaling fit
 *   K.loss  ORANGE   loss curves, perplexity, KL, throughput
 *   K.spike RED      loss spikes, bugs, throttling, memory-bound slope, overlong penalty
 *   K.ok    GREEN    verified rewards, target throughput, optimal sweet spot
 *   K.data  PURPLE_A data mixtures, tokenizers, batch size, context length
 *   K.pref  PINK     preference pairs, attention scores, reward distributions
 *   K.hi    YELLOW   active highlight, ridge point, critical batch size, iso-loss marker
 *   K.mem   MAROON_A KV-cache footprint, HBM/VRAM breakdown, communication overhead
 */
(function () {
  'use strict';
  const { C, drawRich, FONT } = Companion;

  const K = {
    base: C.BLUE,
    cand: C.TEAL,
    lr: C.GOLD,
    loss: C.ORANGE,
    spike: C.RED,
    ok: C.GREEN,
    data: C.PURPLE_A,
    pref: C.PINK,
    hi: C.YELLOW,
    mem: C.MAROON_A,
    white: C.WHITE,
    dim: C.GREY_A,
    muted: C.GREY_C,
    grid: '#1d222c',
    series: [C.BLUE, C.TEAL, C.GOLD, C.ORANGE, C.PURPLE_A, C.PINK, C.GREEN, C.RED],
  };

  const lerp = (a, b, u) => a + (b - a) * u;
  const clamp = (u, a = 0, b = 1) => Math.max(a, Math.min(b, u));
  const W = (p, k) => clamp(1 - Math.abs(p.st - k));
  const G = (p, k) => clamp(p.st - k + 1);
  const R = (p, a, b) => clamp((p.st - a) / (b - a));
  const Bt = (p, a, b) => Math.min(G(p, a), clamp(b + 1 - p.st));

  // Whole at every state where a step can rest; on the way from rest a to rest b it shrinks to lo and grows back.
  // Use it for a bar or curve that should replay its growth: a ramp R(p, a, b) that ends past the step's state leaves it cut.
  const regrow = (p, a, b, lo) => {
    const x = (p.st - a) / (b - a);
    return x <= 0 || x >= 1 ? 1 : x < 0.2 ? lerp(1, lo, x / 0.2) : lerp(lo, 1, (x - 0.2) / 0.8);
  };
  // Brightness of a part that step k introduces: 1 in the overview (st 0) and from step k on, lo in between.
  const lit = (p, k, lo = 0.25) => (k <= 1 ? 1 : p.st <= 1 ? lerp(1, lo, p.st) : lerp(lo, 1, R(p, k - 1, k)));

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
      ctx.globalAlpha *= o.fillAlpha ?? 0.1;
      ctx.fillStyle = o.fill;
      ctx.fill();
      ctx.globalAlpha /= o.fillAlpha ?? 0.1;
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

  // ------------------------------------------------------------------ 1. Scaling-law log-log fits
  // Draws power-law scaling curves on log-log (or semi-log) axes with measured points, fitted lines,
  // and optional iso-loss Efficiency Leverage (EL = C_Dense / C_MoE) callouts.
  // o: { x, y, w, h, xr, yr, xt, yt, fx, fy, xlab, ylab, logx (default true), logy (default true),
  //      series: [{ label, color, pts, fit: { a, b, x0, x1 } | fn, dash, dots, u }],
  //      isoLoss: { y, xLeft, xRight, leftLabel, rightLabel, badge, u },
  //      legendPos: [lx, ly] }
  function scalingFit(ctx, o) {
    const P = axes(Object.assign({ logx: true, logy: true, gridX: true }, o));
    P.draw(ctx);
    const uAll = o.u ?? 1;
    const legItems = [];
    for (const sr of o.series || []) {
      const col = sr.color || K.base;
      const su = sr.u ?? uAll;
      if (sr.fit) {
        const samples = [];
        const x0 = sr.fit.x0 ?? o.xr[0], x1 = sr.fit.x1 ?? o.xr[1];
        const l0 = Math.log10(x0), l1 = Math.log10(x1);
        const steps = 48;
        for (let i = 0; i <= steps; i++) {
          const xx = Math.pow(10, lerp(l0, l1, i / steps));
          const yy = typeof sr.fit === 'function' ? sr.fit(xx) : sr.fit.a * Math.pow(xx, sr.fit.b) + (sr.fit.c ?? 0);
          if (yy >= o.yr[0] * 0.95 && yy <= o.yr[1] * 1.05) samples.push([xx, yy]);
        }
        polyline(ctx, P, samples, col, { width: sr.width ?? 2.4, dash: sr.dash, u: su });
      }
      if (sr.pts && sr.pts.length) {
        if (!sr.fit && sr.connect !== false) {
          polyline(ctx, P, sr.pts, col, { width: sr.width ?? 2.4, dash: sr.dash, u: su });
        }
        const nShow = Math.floor(sr.pts.length * clamp(su));
        for (let i = 0; i < nShow; i++) {
          dot(ctx, P.X(sr.pts[i][0]), P.Y(sr.pts[i][1]), col, sr.r ?? 4.2, { hollow: sr.hollow });
        }
      }
      if (sr.label) legItems.push({ label: sr.label, color: col, dash: sr.dash });
    }
    if (o.isoLoss && (o.isoLoss.u ?? 1) > 0.01) {
      const iso = o.isoLoss;
      fade(ctx, iso.u ?? 1, () => {
        const py = P.Y(iso.y), xl = P.X(iso.xLeft), xr = P.X(iso.xRight);
        seg(ctx, P.x, py, P.x + P.w, py, C.GREY_B, { width: 1.3, dash: [5, 4] });
        seg(ctx, xl, py, xl, P.y + P.h, iso.leftColor || K.cand, { width: 1.5, dash: [4, 4] });
        seg(ctx, xr, py, xr, P.y + P.h, iso.rightColor || K.base, { width: 1.5, dash: [4, 4] });
        dot(ctx, xl, py, iso.leftColor || K.cand, 5.5, { hollow: true, width: 2.4 });
        dot(ctx, xr, py, iso.rightColor || K.base, 5.5, { hollow: true, width: 2.4 });
        if (iso.leftLabel) tx(ctx, iso.leftLabel, xl, P.y + P.h - 10, { size: 12, color: iso.leftColor || K.cand, font: 'math' });
        if (iso.rightLabel) tx(ctx, iso.rightLabel, xr, P.y + P.h - 10, { size: 12, color: iso.rightColor || K.base, font: 'math' });
        if (iso.badge) {
          vec(ctx, xr - 6, py - 14, xl + 6, py - 14, K.hi, { width: 2, head: 7.5 });
          tx(ctx, iso.badge, (xl + xr) / 2, py - 28, { size: 13, color: K.hi, bold: true });
        }
      });
    }
    if (legItems.length && o.legend !== false) {
      const [lx, ly] = o.legendPos || [o.x + 14, o.y + 14];
      legend(ctx, lx, ly, legItems, { vertical: !!o.legendVertical });
    }
    return P;
  }

  // ------------------------------------------------------------------ 2. WSD LR schedule & loss-spike curves
  // Renders Warmup-Stable-Decay (and optional Cosine / Multi-Step overlays) with shaded phase bands,
  // plus optional loss trajectory and spike/rewind annotations.
  // o: { x, y, w, h, maxT, maxLr, warmupEnd, decayStart, schedules: [{ label, fn, color, dash }],
  //      lossPts, lossYr, spikes: [{ t, y, label, kind: 'rec'|'irrec', rewindTo }],
  //      u, xt, yt, fx, fy, xlab, ylab, showPhases }
  function wsdSchedule(ctx, o) {
    const maxT = o.maxT ?? 100, maxLr = o.maxLr ?? 1.0;
    const P = axes({
      x: o.x, y: o.y, w: o.w, h: o.h,
      xr: [0, maxT], yr: [0, maxLr],
      xt: o.xt || [0, maxT * 0.25, maxT * 0.5, maxT * 0.75, maxT],
      yt: o.yt || [0, maxLr * 0.5, maxLr],
      fx: o.fx || (v => `${v}B`),
      fy: o.fy || (v => v.toFixed(1)),
      xlab: o.xlab || 'Tokens',
      ylab: o.ylab || 'Learning rate',
      ylabDx: o.ylabDx ?? 48,
    });
    const u = clamp(o.u ?? 1);
    if (o.showPhases !== false && o.warmupEnd != null && o.decayStart != null) {
      const xW = P.X(o.warmupEnd), xD = P.X(o.decayStart);
      const bands = [
        [P.x, xW, K.data, 'Warmup'],
        [xW, xD, K.lr, 'Stable'],
        [xD, P.x + P.w, K.cand, 'Decay'],
      ];
      bands.forEach(([bx0, bx1, col, name]) => {
        ctx.save();
        ctx.globalAlpha *= 0.08;
        ctx.fillStyle = col;
        ctx.fillRect(bx0, P.y, bx1 - bx0, P.h);
        ctx.restore();
        if (bx1 - bx0 > 34) tx(ctx, name, (bx0 + bx1) / 2, P.y + 13, { size: 12, color: col, bold: true });
      });
      seg(ctx, xW, P.y, xW, P.y + P.h, C.GREY_D, { width: 1.1, dash: [4, 4] });
      seg(ctx, xD, P.y, xD, P.y + P.h, C.GREY_D, { width: 1.1, dash: [4, 4] });
    }
    P.draw(ctx);

    const legItems = [];
    const steps = 120;
    for (const sc of o.schedules || []) {
      const pts = [];
      for (let i = 0; i <= steps; i++) {
        const t = maxT * i / steps;
        pts.push([t, sc.fn(t)]);
      }
      polyline(ctx, P, pts, sc.color || K.lr, { width: sc.width ?? 2.6, dash: sc.dash, u: sc.u ?? u });
      if (sc.label) legItems.push({ label: sc.label, color: sc.color || K.lr, dash: sc.dash });
    }

    if (o.lossPts && o.lossPts.length) {
      const [ly0, ly1] = o.lossYr || [1.4, 3.2];
      const PL = {
        X: P.X,
        Y: v => P.y + P.h - (v - ly0) / (ly1 - ly0) * P.h,
      };
      polyline(ctx, PL, o.lossPts, o.lossColor || K.loss, { width: 2.3, u: o.lossU ?? u });
      if (o.lossLabel) legItems.push({ label: o.lossLabel, color: o.lossColor || K.loss });
      // Right-hand axis ticks for loss
      seg(ctx, P.x + P.w, P.y, P.x + P.w, P.y + P.h, C.GREY_D, { width: 1.2 });
      const lticks = o.lossTicks || [ly0, (ly0 + ly1) / 2, ly1];
      lticks.forEach(v => tx(ctx, v.toFixed(1), P.x + P.w + 8, PL.Y(v), { size: 12, color: o.lossColor || K.loss, align: 'left', font: 'mono' }));
      for (const sp of o.spikes || []) {
        if (sp.t > maxT * (o.lossU ?? u)) continue;
        const sx = PL.X(sp.t), sy = PL.Y(sp.y);
        const col = sp.kind === 'rec' ? K.hi : K.spike;
        dot(ctx, sx, sy, col, 5.5, { hollow: true, width: 2.2 });
        if (sp.label) tx(ctx, sp.label, sx, sy - 16, { size: 12, color: col, bold: true });
        if (sp.rewindTo != null) {
          const rx = PL.X(sp.rewindTo);
          vec(ctx, sx, sy + 16, rx, sy + 16, K.cand, { width: 1.8, head: 7, dash: [3, 3] });
          tx(ctx, 'rewind & skip', (sx + rx) / 2, sy + 29, { size: 11.5, color: K.cand });
        }
      }
    }

    if (legItems.length && o.legend !== false) {
      const [lx, ly] = o.legendPos || [P.x + 12, P.y + P.h + 52];
      legend(ctx, lx, ly, legItems);
    }
    return P;
  }

  // ------------------------------------------------------------------ 3. Data-mix stacked bars
  // Multi-stage or multi-recipe 100% stacked bars (e.g., Stage 1/2/3 SmolLM3 curriculum or annealing mixes).
  // o: { x, y, w, h, stages: [{ name, sub, widthWeight, shares: [s0, s1, ...] }],
  //      domains: [{ name, color }], u, gap, proportional }
  function dataMixBars(ctx, o) {
    const stages = o.stages || [], domains = o.domains || [];
    const gap = o.gap ?? 18, u = clamp(o.u ?? 1);
    const totalW = o.w - gap * Math.max(0, stages.length - 1);
    const sumWt = stages.reduce((acc, st) => acc + (o.proportional ? (st.widthWeight ?? 1) : 1), 0) || 1;
    // Y-axis ticks (0% .. 100%)
    for (const pct of [0, 25, 50, 75, 100]) {
      const py = o.y + o.h - o.h * pct / 100;
      seg(ctx, o.x, py, o.x + o.w, py, K.grid, { width: 1 });
      tx(ctx, `${pct}%`, o.x - 8, py, { size: 11.5, color: C.GREY_C, align: 'right', font: 'mono' });
    }
    seg(ctx, o.x, o.y + o.h, o.x + o.w, o.y + o.h, C.GREY_C, { width: 1.3 });

    let cx = o.x;
    stages.forEach(st => {
      const bw = totalW * (o.proportional ? (st.widthWeight ?? 1) : 1) / sumWt;
      const tot = st.shares.reduce((a, b) => a + b, 0) || 1;
      let acc = 0;
      st.shares.forEach((val, j) => {
        const frac = (val / tot) * u;
        const sh = o.h * frac;
        const sy = o.y + o.h - o.h * (acc / tot) * u - sh;
        const col = domains[j]?.color || K.series[j % K.series.length];
        if (sh > 0.5) {
          ctx.save();
          ctx.globalAlpha *= 0.82;
          ctx.fillStyle = col;
          ctx.fillRect(cx, sy, bw, sh);
          ctx.restore();
          ctx.save();
          ctx.strokeStyle = C.BG;
          ctx.lineWidth = 1.2;
          ctx.strokeRect(cx, sy, bw, sh);
          ctx.restore();
          if (sh >= 20 && bw >= 44 && u > 0.85) {
            const pctStr = `${Math.round(val / tot * 100)}%`;
            tx(ctx, pctStr, cx + bw / 2, sy + sh / 2, { size: 12, color: '#0b0d12', bold: true, font: 'mono' });
          }
        }
        acc += val;
      });
      tx(ctx, st.name, cx + bw / 2, o.y - 14, { size: 13, color: C.WHITE, bold: true });
      if (st.sub) tx(ctx, st.sub, cx + bw / 2, o.y + o.h + 15, { size: 12, color: C.GREY_B });
      cx += bw + gap;
    });

    if (domains.length && o.legend !== false) {
      const [lx, ly] = o.legendPos || [o.x, o.y + o.h + 38];
      legend(ctx, lx, ly, domains.map(d => ({ label: d.name, color: d.color, swatch: true })));
    }
  }

  // ------------------------------------------------------------------ 4. Ablation bar comparisons
  // Compares ablation candidates (e.g. SFT / DPO / IPO / APO-zero / APO-down / DiscoPOP or MHA / GQA)
  // with a dashed baseline line, optional +/- delta callouts, and optional error whiskers.
  // o: { x, y, w, h, yr: [min, max], yt, ylab, baseline, baselineLabel,
  //      items: [{ label, value, color, se, sub }], showDelta, fmt, u }
  function ablationBars(ctx, o) {
    const items = o.items || [];
    const [y0, y1] = o.yr || [0, 100];
    const P = axes({
      x: o.x, y: o.y, w: o.w, h: o.h,
      xr: [0, items.length], yr: [y0, y1],
      xt: [], yt: o.yt || [y0, (y0 + y1) / 2, y1],
      fy: o.fy || (v => `${v}`),
      ylab: o.ylab || 'Score (%)',
      ylabDx: o.ylabDx ?? 46,
    });
    P.draw(ctx);

    const u = clamp(o.u ?? 1);
    const gap = o.gap ?? 14;
    const bw = (o.w - gap * (items.length + 1)) / Math.max(1, items.length);
    const fmt = o.fmt || (v => v.toFixed(1));

    items.forEach((it, i) => {
      const bx = o.x + gap + i * (bw + gap);
      const val = lerp(y0, it.value, u);
      const by = P.Y(val), baseY = P.Y(y0);
      const bh = Math.max(0, baseY - by);
      const col = it.color || K.series[i % K.series.length];
      ctx.save();
      ctx.globalAlpha *= it.dim ? 0.35 : 0.8;
      ctx.fillStyle = col;
      rrect(ctx, bx, by, bw, bh, 4);
      ctx.fill();
      ctx.restore();
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.6;
      rrect(ctx, bx, by, bw, bh, 4);
      ctx.stroke();
      ctx.restore();

      if (it.se && u > 0.9) {
        const yHi = P.Y(it.value + it.se), yLo = P.Y(it.value - it.se);
        seg(ctx, bx + bw / 2, yHi, bx + bw / 2, yLo, C.WHITE, { width: 1.6 });
        seg(ctx, bx + bw / 2 - 5, yHi, bx + bw / 2 + 5, yHi, C.WHITE, { width: 1.6 });
        seg(ctx, bx + bw / 2 - 5, yLo, bx + bw / 2 + 5, yLo, C.WHITE, { width: 1.6 });
      }
      if (u > 0.85) {
        tx(ctx, fmt(it.value), bx + bw / 2, by - 12, { size: 12.5, color: col, font: 'mono', bold: true });
        if (o.showDelta && o.baseline != null && Math.abs(it.value - o.baseline) > 0.05) {
          const d = it.value - o.baseline;
          const dCol = d > 0 ? K.ok : K.spike;
          tx(ctx, `${d > 0 ? '+' : ''}${d.toFixed(1)}`, bx + bw / 2, by - 26, { size: 11.5, color: dCol, font: 'mono' });
        }
      }
      tx(ctx, it.label, bx + bw / 2, o.y + o.h + 15, { size: o.lsize ?? 12.5, color: C.GREY_A });
      if (it.sub) tx(ctx, it.sub, bx + bw / 2, o.y + o.h + 30, { size: 11.5, color: C.GREY_C });
    });

    if (o.baseline != null) {
      const py = P.Y(o.baseline);
      seg(ctx, o.x, py, o.x + o.w, py, K.hi, { width: 1.6, dash: [6, 4] });
      if (o.baselineLabel) {
        tx(ctx, o.baselineLabel, o.x + o.w - 4, py - 11, { size: 12, color: K.hi, align: 'right' });
      }
    }
    return P;
  }

  // ------------------------------------------------------------------ 5. SFT / DPO / RLVR reward trajectories
  // Draws training trajectories across steps with optional shaded uncertainty bands, target thresholds,
  // and endpoint callouts (e.g. RLVR reward & AIME25 curves across overlong penalty windows).
  // o: { x, y, w, h, xr, yr, xt, yt, fx, fy, xlab, ylab, u,
  //      curves: [{ label, color, pts, band: [[x, lo, hi]], dash, endLabel }],
  //      threshold: { y, label, color }, legendPos }
  function rewardTrajectory(ctx, o) {
    const P = axes(Object.assign({ gridX: true }, o));
    P.draw(ctx);
    const uAll = clamp(o.u ?? 1);
    const legItems = [];

    if (o.threshold) {
      const py = P.Y(o.threshold.y);
      seg(ctx, P.x, py, P.x + P.w, py, o.threshold.color || K.hi, { width: 1.5, dash: [5, 4] });
      if (o.threshold.label) {
        tx(ctx, o.threshold.label, P.x + P.w - 4, py - 11, { size: 12, color: o.threshold.color || K.hi, align: 'right' });
      }
    }

    for (const cv of o.curves || []) {
      const col = cv.color || K.cand;
      const cu = clamp(cv.u ?? uAll);
      if (cv.band && cv.band.length > 1 && cu > 0.02) {
        const n = cv.band.length;
        const k = Math.max(1, Math.floor((n - 1) * cu));
        ctx.save();
        ctx.globalAlpha *= cv.bandAlpha ?? 0.16;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.moveTo(P.X(cv.band[0][0]), P.Y(cv.band[0][2]));
        for (let i = 1; i <= k; i++) ctx.lineTo(P.X(cv.band[i][0]), P.Y(cv.band[i][2]));
        for (let i = k; i >= 0; i--) ctx.lineTo(P.X(cv.band[i][0]), P.Y(cv.band[i][1]));
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
      const end = polyline(ctx, P, cv.pts || [], col, { width: cv.width ?? 2.4, dash: cv.dash, u: cu, dots: cv.dots });
      if (end && cv.endLabel && cu > 0.92) {
        tx(ctx, cv.endLabel, end[0] + 8, end[1], { size: 12, color: col, align: 'left', font: 'mono' });
      }
      if (cv.label) legItems.push({ label: cv.label, color: col, dash: cv.dash });
    }

    if (legItems.length && o.legend !== false) {
      const [lx, ly] = o.legendPos || [P.x + 12, P.y + 14];
      legend(ctx, lx, ly, legItems, { vertical: !!o.legendVertical });
    }
    return P;
  }

  window.SmolFig = {
    K, C, lerp, clamp, W, G, R, Bt, regrow, lit,
    seg, vec, dot, tx, tw, lines, wrap, rrect, panel, facts, fade, layer, title, note, say, legend,
    axes, polyline,
    scalingFit, wsdSchedule, dataMixBars, ablationBars, rewardTrajectory,
  };
})();
