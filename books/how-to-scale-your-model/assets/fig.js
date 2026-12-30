/* Austin et al., How to Scale Your Model (Google DeepMind, 2025): domain-specific canvas drawing
 * helpers shared by this book's scenes. Load after engine/scene.js and engine/plot.js.
 * Everything draws on a scene canvas in the 960 x 540 logical stage; nothing touches the engine.
 *
 *   const F = ScaleFig, K = F.K;
 *   const L = F.layer(s, (ctx, p) => { ... draw as a pure function of p.st ... }, { st: 0 });
 *   const n = F.note(s, 'first narration');
 *   s.step('caption', t => { t.to(L, { st: 1 }, { dur: 0.8 }); F.say(t, n, 'narration'); });
 *
 * Colour key:
 *   K.comp GREEN (compute-bound, MXU FLOPs/s, T_math, dL/dx)
 *   K.comm RED (bandwidth/comms-bound, T_comms, bubbles, contracting dim)
 *   K.weight PURPLE_A (weights W_Q, W_K, W_V, W_O, W_in, W_out)
 *   K.act BLUE (activations, HBM BW, dL/dW)
 *   K.ici ORANGE (ICI links, collectives, forward pipeline blocks)
 *   K.axisX TEAL (mesh axis X / FSDP / DP, VMEM, KV cache)
 *   K.axisY GOLD (mesh axis Y / TP, roofline ridge point, Pareto frontier)
 *   K.axisZ PINK (mesh axis Z / PP, DCN, PCIe)
 *   K.opt MAROON_A (optimizer states, memory capacity wall, remat)
 *   K.hi YELLOW (active hop, tile, {U_X} partial-sum badge, operating point)
 */
(function () {
  'use strict';
  const { C, drawRich, FONT } = Companion;

  const K = {
    comp: C.GREEN,
    comm: C.RED,
    weight: C.PURPLE_A,
    act: C.BLUE,
    ici: C.ORANGE,
    axisX: C.TEAL,
    axisY: C.GOLD,
    axisZ: C.PINK,
    opt: C.MAROON_A,
    hi: C.YELLOW,
    dim: C.GREY_A,
    muted: C.GREY_C,
    panel: C.GREY_D,
    white: C.WHITE,
    // Chip ownership palette for up to 8 chips in shard/ring diagrams
    CHIP: [C.ORANGE, C.RED, C.GREEN, C.BLUE, C.PURPLE_A, C.TEAL, C.GOLD, C.PINK],
  };

  const lerp = (a, b, u) => a + (b - a) * u;
  const clamp = (u, a = 0, b = 1) => Math.max(a, Math.min(b, u));
  const W = (p, k) => clamp(1 - Math.abs(p.st - k));
  const G = (p, k) => clamp(p.st - k + 1);
  const R = (p, a, b) => clamp((p.st - a) / (b - a));
  const Bt = (p, a, b) => Math.min(G(p, a), clamp(b + 1 - p.st));

  // ------------------------------------------------------------------ core primitives
  function vec(ctx, x1, y1, x2, y2, color, o = {}) {
    const u = o.u ?? 1, w = o.width ?? 2.2, hs = o.head ?? 9;
    if (u <= 0.001) return;
    const ex = lerp(x1, x2, u), ey = lerp(y1, y2, u);
    const dx = ex - x1, dy = ey - y1, len = Math.hypot(dx, dy);
    if (len < 1.5) return;
    const ang = Math.atan2(dy, dx), h = Math.min(hs, len * 0.6);
    ctx.save();
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = w; ctx.lineCap = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(ex - Math.cos(ang) * h * 0.8, ey - Math.sin(ang) * h * 0.8);
    ctx.stroke();
    ctx.setLineDash([]);
    if (h > 0) {
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - h * Math.cos(ang - 0.42), ey - h * Math.sin(ang - 0.42));
      ctx.lineTo(ex - h * Math.cos(ang + 0.42), ey - h * Math.sin(ang + 0.42));
      ctx.closePath();
      ctx.fill();
    }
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
    if (o.hollow) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.stroke(); }
    else { ctx.fillStyle = color; ctx.fill(); }
    ctx.restore();
  }

  function tx(ctx, str, x, y, o = {}) {
    return drawRich(ctx, str, x, y, Object.assign({ size: 14, color: C.GREY_A, font: 'sans', align: 'center' }, o));
  }

  function tw(ctx, str, o = {}) {
    const size = o.size ?? 14;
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
    const size = o.size ?? 14, lh = o.lh ?? size * 1.35, L = lines(ctx, str, maxW, o);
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
    rrect(ctx, x, y, w, h, o.radius ?? 10);
    if (o.fill) {
      const a = o.fillAlpha ?? 0.1;
      const g0 = ctx.globalAlpha;
      ctx.globalAlpha = g0 * a; ctx.fillStyle = o.fill; ctx.fill(); ctx.globalAlpha = g0;
    }
    ctx.strokeStyle = o.color || C.GREY_D; ctx.lineWidth = o.width ?? 1.5;
    ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.setLineDash([]);
    ctx.restore();
    if (o.title) {
      tx(ctx, o.title, x + w / 2, y + 18, { size: o.titleSize ?? 14, color: o.titleColor || (o.color && o.color !== C.GREY_D ? o.color : C.GREY_A), bold: true });
    }
  }

  function box(ctx, x, y, w, h, label, color, o = {}) {
    ctx.save();
    rrect(ctx, x, y, w, h, o.radius ?? 6);
    const a = o.fillAlpha ?? 0.18;
    const g0 = ctx.globalAlpha; // restore by value: dividing by a = 0 would lose the outline
    ctx.globalAlpha = g0 * a; ctx.fillStyle = o.fill || color; ctx.fill(); ctx.globalAlpha = g0;
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.8;
    ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.setLineDash([]);
    ctx.restore();
    if (label !== '' && label != null) {
      const dy = o.sub ? -h * 0.17 : 0;
      tx(ctx, label, x + w / 2, y + h / 2 + 1 + dy, {
        size: o.size ?? 14, color: o.textColor || C.WHITE, font: o.font || 'sans', bold: o.bold,
      });
    }
    if (o.sub) {
      tx(ctx, o.sub, x + w / 2, y + h / 2 + h * 0.22, {
        size: o.subSize ?? 12, color: o.subColor || C.GREY_B, font: o.subFont || 'sans',
      });
    }
  }

  function bow(ctx, x1, y1, x2, y2, color, o = {}) {
    const bend = o.bend ?? 36, u = o.u ?? 1;
    if (u <= 0.001) return;
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2, len = Math.hypot(x2 - x1, y2 - y1) || 1;
    const cx = mx - (y2 - y1) / len * bend, cy = my + (x2 - x1) / len * bend;
    const q = t => [
      (1 - t) * (1 - t) * x1 + 2 * (1 - t) * t * cx + t * t * x2,
      (1 - t) * (1 - t) * y1 + 2 * (1 - t) * t * cy + t * t * y2,
    ];
    ctx.save();
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = o.width ?? 2; ctx.lineCap = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.moveTo(x1, y1);
    const n = 36;
    for (let i = 1; i <= n; i++) { const [a, b] = q(u * i / n); ctx.lineTo(a, b); }
    ctx.stroke(); ctx.setLineDash([]);
    if (o.head !== 0) {
      const [ex, ey] = q(u), [px, py] = q(Math.max(0, u - 0.04));
      const ang = Math.atan2(ey - py, ex - px), hs = o.head ?? 8;
      ctx.beginPath(); ctx.moveTo(ex, ey);
      ctx.lineTo(ex - hs * Math.cos(ang - 0.42), ey - hs * Math.sin(ang - 0.42));
      ctx.lineTo(ex - hs * Math.cos(ang + 0.42), ey - hs * Math.sin(ang + 0.42));
      ctx.closePath(); ctx.fill();
    }
    ctx.restore();
    if (o.label) {
      tx(ctx, o.label, (mx + cx) / 2, (my + cy) / 2 + (bend > 0 ? 12 : -12), { size: o.labelSize ?? 12.5, color });
    }
  }

  function fade(ctx, a, fn) {
    if (a <= 0.003) return;
    ctx.save(); ctx.globalAlpha *= clamp(a); fn(); ctx.restore();
  }

  function layer(s, fn, props) { return s.custom(fn, Object.assign({ opacity: 1 }, props || {})); }

  function title(s, text, o = {}) {
    return s.text({ x: 480, y: o.y ?? 26, text, size: o.size ?? 16.5, font: 'sans', color: C.WHITE, align: 'center' });
  }

  function note(s, text, o = {}) {
    const size = o.size ?? 14.5, maxW = o.w ?? 900, cy = o.y ?? 502;
    return s.custom((ctx, p) => {
      if (!p.text) return;
      const L = lines(ctx, p.text, maxW, { size });
      const lh = size * 1.32, y0 = cy - (L.length - 1) * lh / 2;
      L.forEach((l, i) => tx(ctx, l, 480, y0 + i * lh, { size, color: o.color || C.YELLOW_D }));
    }, { opacity: 1, text });
  }
  function say(t, n, text) { t.set(n, { text }); }

  function rows(ctx, arr, x, y0, o = {}) {
    const lh = o.lh ?? 22;
    arr.forEach((r, i) => {
      if (!r) return;
      tx(ctx, r[0], x, y0 + i * lh, {
        size: r[2] || o.size || 13.5, color: r[1] || C.GREY_A,
        font: r[3] || o.font || 'sans', align: o.align || 'left', bold: r[4],
      });
    });
  }

  function facts(ctx, x, y, w, items, o = {}) {
    const lh = o.lh ?? 22, size = o.size ?? 13, top = o.title ? 34 : 14;
    const h = o.h ?? top + items.length * lh + 6;
    panel(ctx, x, y, w, h, { color: o.color || C.GREY_D, title: o.title, titleColor: o.titleColor || C.GREY_A, fill: o.fill, fillAlpha: 0.06 });
    items.forEach((it, i) => {
      const yy = y + top + i * lh + lh / 2 - 4;
      tx(ctx, it[0], x + 12, yy, { size, color: C.GREY_B, align: 'left', font: o.labelFont || 'sans' });
      tx(ctx, it[1], x + w - 12, yy, { size, color: it[2] || C.WHITE, align: 'right', font: o.valueFont || 'mono' });
    });
    return h;
  }

  function code(ctx, x, y, w, lst, hl, o = {}) {
    const size = o.size ?? 12.5, lh = o.lh ?? size * 1.55, top = o.title ? 30 : 10;
    const h = o.h ?? top + lst.length * lh + 8;
    panel(ctx, x, y, w, h, { color: o.color || C.GREY_D, title: o.title, titleColor: C.GREY_B, titleSize: 12.5 });
    const H = new Set(hl || []), ys = {};
    lst.forEach(([no, text], i) => {
      const yy = y + top + i * lh + lh / 2;
      ys[no] = yy;
      if (H.has(no)) {
        ctx.save(); ctx.globalAlpha *= 0.18; ctx.fillStyle = o.hlColor || C.YELLOW;
        ctx.fillRect(x + 4, yy - lh / 2, w - 8, lh); ctx.restore();
      }
      tx(ctx, String(no), x + 24, yy, { size: size - 1, color: C.GREY_C, align: 'right', font: 'mono' });
      tx(ctx, text, x + 32, yy, { size, color: H.has(no) ? C.WHITE : C.GREY_B, align: 'left', font: 'mono' });
    });
    return { y: no => ys[no], h };
  }

  function axes(o) {
    const lx = v => (o.logx ? Math.log10(v) : v);
    const ly = v => (o.logy ? Math.log10(v) : v);
    const [x0, x1] = o.xr.map(lx), [y0, y1] = o.yr.map(ly);
    const X = v => o.x + (lx(v) - x0) / (x1 - x0) * o.w;
    const Y = v => o.y + o.h - (ly(v) - y0) / (y1 - y0) * o.h;
    const P = { X, Y, x: o.x, y: o.y, w: o.w, h: o.h, xr: o.xr, yr: o.yr };
    P.draw = ctx => {
      const fx = o.fx || String, fy = o.fy || String;
      for (const v of o.yt || []) {
        seg(ctx, o.x, Y(v), o.x + o.w, Y(v), '#1d2029', { width: 1 });
        tx(ctx, fy(v), o.x - 8, Y(v), { size: 12, color: C.GREY_C, align: 'right' });
      }
      for (const v of o.xt || []) {
        if (o.xgrid) seg(ctx, X(v), o.y, X(v), o.y + o.h, '#191c24', { width: 1 });
        tx(ctx, fx(v), X(v), o.y + o.h + 14, { size: 12, color: C.GREY_C });
      }
      seg(ctx, o.x, o.y + o.h, o.x + o.w, o.y + o.h, C.GREY_C, { width: 1.4 });
      seg(ctx, o.x, o.y, o.x, o.y + o.h, C.GREY_C, { width: 1.4 });
      if (o.xlab) tx(ctx, o.xlab, o.x + o.w / 2, o.y + o.h + 33, { size: 13, color: C.GREY_B });
      if (o.ylab) {
        ctx.save(); ctx.translate(o.x - (o.ylabDx ?? 48), o.y + o.h / 2); ctx.rotate(-Math.PI / 2);
        tx(ctx, o.ylab, 0, 0, { size: 13, color: C.GREY_B }); ctx.restore();
      }
    };
    return P;
  }

  function polyline(ctx, P, pts, color, o = {}) {
    const u = o.u ?? 1, n = pts.length;
    if (u <= 0.001 || n < 2) return;
    const m = (n - 1) * clamp(u), k = Math.floor(m);
    ctx.save();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.lineJoin = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.moveTo(P.X(pts[0][0]), P.Y(pts[0][1]));
    for (let i = 1; i <= k; i++) ctx.lineTo(P.X(pts[i][0]), P.Y(pts[i][1]));
    if (k < n - 1 && m > k) {
      const a = pts[k], b = pts[k + 1], f = m - k;
      ctx.lineTo(lerp(P.X(a[0]), P.X(b[0]), f), lerp(P.Y(a[1]), P.Y(b[1]), f));
    }
    ctx.stroke(); ctx.restore();
    if (o.dots) for (let i = 0; i <= k; i++) dot(ctx, P.X(pts[i][0]), P.Y(pts[i][1]), color, o.r ?? 3.5);
  }

  // ==================================================================
  // 1. ROOFLINE PLOT (Ch 1, 2, 5, 7, 8)
  // ==================================================================
  // Draws a log-log (default) or linear roofline chart with shaded bandwidth/compute regions,
  // one or more hardware roofline curves ({ bw, peak, color, label, dash, ridgeLabel, u }),
  // and operating points ({ I, y (optional, defaults to min(I*bw, peak)), label, color, curveIdx, u }).
  // Returns { P, eval(bw, peak, I) }.
  function roofline(ctx, o) {
    const logx = o.logx !== false, logy = o.logy !== false;
    const P = axes({
      x: o.x ?? 95, y: o.y ?? 68, w: o.w ?? 760, h: o.h ?? 340,
      xr: o.xr || [1, 1e4], yr: o.yr || [1e11, 1e15],
      xt: o.xt || [1, 10, 100, 240, 1000, 1e4],
      yt: o.yt || [1e11, 1e12, 1e13, 1e14, 1e15],
      fx: o.fx || (v => (v >= 1000 ? `${v / 1000}k` : String(v))),
      fy: o.fy || (v => {
        const e = Math.round(Math.log10(v));
        return Math.abs(v - Math.pow(10, e)) / v < 1e-6 ? `10^{${e}}` : v.toExponential(0);
      }),
      xlab: o.xlab || 'Arithmetic Intensity (FLOPs / byte)',
      ylab: o.ylab || 'Achievable Throughput (FLOPs / s)',
      ylabDx: o.ylabDx ?? 56,
      logx, logy, xgrid: true,
    });

    const curves = o.curves || [];
    const evalCurve = (c, I) => Math.min(c.peak, c.bw * I);

    // Optional shaded regions under the primary (and optional comparison) roofline
    if (o.shade !== false && curves.length > 0) {
      const c0 = curves[0];
      const r0 = c0.peak / c0.bw;
      const xMin = P.xr[0], xMax = P.xr[1];
      ctx.save();
      ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();

      if (curves.length >= 2 && o.compareBand) {
        // Book Fig. 2 style: red (both BW bound), gold (only lower BW bound), green (compute bound)
        const ridges = curves.slice(0, 2).map(c => c.peak / c.bw).sort((a, b) => a - b);
        const [rLow, rHigh] = ridges;
        const xA = clamp(P.X(rLow), P.x, P.x + P.w);
        const xB = clamp(P.X(rHigh), P.x, P.x + P.w);
        ctx.fillStyle = K.comm; ctx.globalAlpha = 0.11; ctx.fillRect(P.x, P.y, xA - P.x, P.h);
        ctx.fillStyle = K.axisY; ctx.globalAlpha = 0.10; ctx.fillRect(xA, P.y, xB - xA, P.h);
        ctx.fillStyle = K.comp; ctx.globalAlpha = 0.10; ctx.fillRect(xB, P.y, P.x + P.w - xB, P.h);
      } else {
        const xR = clamp(P.X(r0), P.x, P.x + P.w);
        ctx.fillStyle = K.comm; ctx.globalAlpha = 0.10; ctx.fillRect(P.x, P.y, xR - P.x, P.h);
        ctx.fillStyle = K.comp; ctx.globalAlpha = 0.10; ctx.fillRect(xR, P.y, P.x + P.w - xR, P.h);
        if (o.regionLabels !== false && xR - P.x > 110 && P.x + P.w - xR > 110) {
          ctx.globalAlpha = 0.85;
          tx(ctx, o.leftLabel || 'Bandwidth-bound', (P.x + xR) / 2, P.y + 20, { size: 13, color: K.comm, bold: true });
          tx(ctx, o.rightLabel || 'Compute-bound', (xR + P.x + P.w) / 2, P.y + 20, { size: 13, color: K.comp, bold: true });
        }
      }
      ctx.restore();
    }

    P.draw(ctx);

    // Draw each roofline curve + ridge drop-line
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x - 2, P.y - 2, P.w + 4, P.h + 4); ctx.clip();
    curves.forEach((c, idx) => {
      const u = c.u ?? 1;
      if (u <= 0.001) return;
      const ridge = c.peak / c.bw;
      const xMin = P.xr[0], xMax = P.xr[1];
      const pts = [];
      const N = 48;
      for (let i = 0; i <= N; i++) {
        const frac = i / N;
        const x0 = Math.min(xMax, Math.max(xMin, P.yr[0] / c.bw)); // enter at the axis, no flat foot along it
        const I = logx ? Math.pow(10, lerp(Math.log10(x0), Math.log10(xMax), frac)) : lerp(x0, xMax, frac);
        const yv = clamp(evalCurve(c, I), P.yr[0], P.yr[1]);
        pts.push([I, yv]);
      }
      // Insert exact ridge vertex so the knee is sharp
      if (ridge > xMin && ridge < xMax) {
        pts.push([ridge, clamp(c.peak, P.yr[0], P.yr[1])]);
        pts.sort((a, b) => a[0] - b[0]);
      }
      polyline(ctx, P, pts, c.color || (idx === 0 ? K.comp : K.axisY), { width: c.width ?? 2.8, dash: c.dash, u });

      if (u > 0.6 && ridge >= xMin && ridge <= xMax) {
        const rx = P.X(ridge), ry = P.Y(clamp(c.peak, P.yr[0], P.yr[1]));
        seg(ctx, rx, ry, rx, P.y + P.h, c.ridgeColor || K.axisY, { width: 1.4, dash: [4, 4] });
        dot(ctx, rx, ry, c.ridgeColor || K.axisY, 4.5);
        if (c.ridgeLabel) {
          tx(ctx, c.ridgeLabel, rx + (c.ridgeDx ?? 0), ry - (c.ridgeDy ?? 14), {
            size: 12.5, color: c.ridgeColor || K.axisY, bold: true, align: c.ridgeAlign || 'center',
          });
        }
      }
      if (u > 0.8 && c.label) {
        const lx = c.labelI ? P.X(c.labelI) : P.x + P.w - 10;
        const ly = c.labelI ? P.Y(evalCurve(c, c.labelI)) - 14 : P.Y(clamp(c.peak, P.yr[0], P.yr[1])) - 14 - idx * 16;
        tx(ctx, c.label, lx, ly, { size: 12.5, color: c.color || K.comp, align: c.labelI ? 'center' : 'right', bold: true });
      }
    });
    ctx.restore();

    // Draw operating points (algorithms)
    (o.points || []).forEach(pt => {
      const u = pt.u ?? 1;
      if (u <= 0.001) return;
      const c = curves[pt.curveIdx ?? 0];
      const yVal = pt.y ?? (c ? evalCurve(c, pt.I) : P.yr[0]);
      const px = P.X(pt.I), py = P.Y(clamp(yVal, P.yr[0], P.yr[1]));
      const col = pt.color || K.hi;
      fade(ctx, u, () => {
        if (pt.drop !== false) {
          seg(ctx, px, py, px, P.y + P.h, col, { width: 1.4, dash: [3, 3] });
          seg(ctx, P.x, py, px, py, col, { width: 1.1, dash: [3, 3] });
        }
        dot(ctx, px, py, col, pt.r ?? 6);
        dot(ctx, px, py, C.BG, 2.2);
        if (pt.label) {
          tx(ctx, pt.label, px + (pt.dx ?? 10), py + (pt.dy ?? -12), {
            size: 13, color: col, align: pt.align || 'left', bold: true,
          });
        }
      });
    });

    return { P, eval: evalCurve };
  }

  // ==================================================================
  // 2. 2D / 3D TORUS MESH TOPOLOGY (Ch 2, 3, 5, 6, 8)
  // ==================================================================
  // Draws a 2D (nz = 1) or isometric 3D (nz > 1) TPU chip mesh with ICI links,
  // toggleable torus wraparound arcs, highlighted chips/edges, and animated packets.
  // o: { x, y, nx, ny, nz (default 1), dx, dy, dzx, dzy, chipW, chipH,
  //      wrapX, wrapY, wrapZ, axisLabels: ['X', 'Y', 'Z'],
  //      chipLabel(ix, iy, iz), chipColor(ix, iy, iz), chipSub(ix, iy, iz),
  //      activeLinks: [{ a:[ix,iy,iz], b:[ix,iy,iz], color, width }],
  //      packets: [{ a:[ix,iy,iz], b:[ix,iy,iz], u, color, label, wrap }] }
  function torusMesh(ctx, o) {
    const nx = o.nx ?? 4, ny = o.ny ?? 4, nz = o.nz ?? 1;
    const dx = o.dx ?? 72, dy = o.dy ?? 58;
    const dzx = o.dzx ?? 34, dzy = o.dzy ?? -24;
    const cw = o.chipW ?? 44, ch = o.chipH ?? 30;
    const x0 = o.x ?? 180, y0 = o.y ?? 140;

    const pos = (ix, iy, iz = 0) => [x0 + ix * dx + iz * dzx, y0 + iy * dy + iz * dzy];

    // Draw wraparound torus arcs behind chips
    const drawWrap = (p1, p2, bend, col) => {
      bow(ctx, p1[0], p1[1], p2[0], p2[1], col, { bend, width: 1.6, dash: [4, 4], head: 0 });
    };
    for (let iz = nz - 1; iz >= 0; iz--) {
      if (o.wrapX && nx > 1) {
        for (let iy = 0; iy < ny; iy++) {
          const bend = iy < ny / 2 ? -28 : 28;
          drawWrap(pos(0, iy, iz), pos(nx - 1, iy, iz), bend, o.wrapColor || K.axisX);
        }
      }
      if (o.wrapY && ny > 1) {
        for (let ix = 0; ix < nx; ix++) {
          const bend = ix < nx / 2 ? 28 : -28;
          drawWrap(pos(ix, 0, iz), pos(ix, ny - 1, iz), bend, o.wrapColor || K.axisY);
        }
      }
      if (o.wrapZ && nz > 1) {
        for (let ix = 0; ix < nx; ix++) {
          for (let iy = 0; iy < ny; iy++) {
            if (ix === 0 || iy === 0 || ix === nx - 1 || iy === ny - 1) {
              drawWrap(pos(ix, iy, 0), pos(ix, iy, nz - 1), -24, o.wrapColor || K.axisZ);
            }
          }
        }
      }
    }

    // Draw nearest-neighbor ICI links (back to front in Z)
    const linkCol = o.linkColor || C.GREY_D;
    for (let iz = nz - 1; iz >= 0; iz--) {
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          const [px, py] = pos(ix, iy, iz);
          if (ix + 1 < nx) {
            const [qx, qy] = pos(ix + 1, iy, iz);
            seg(ctx, px, py, qx, qy, linkCol, { width: 1.8 });
          }
          if (iy + 1 < ny) {
            const [qx, qy] = pos(ix, iy + 1, iz);
            seg(ctx, px, py, qx, qy, linkCol, { width: 1.8 });
          }
          if (iz + 1 < nz) {
            const [qx, qy] = pos(ix, iy, iz + 1);
            seg(ctx, px, py, qx, qy, linkCol, { width: 1.6 });
          }
        }
      }
    }

    // Active highlighted links
    (o.activeLinks || []).forEach(lk => {
      let a = pos(lk.a[0], lk.a[1], lk.a[2] ?? 0);
      let b = pos(lk.b[0], lk.b[1], lk.b[2] ?? 0);
      if (!lk.wrap) { // run from chip edge to chip edge, so the arrowhead is not under a chip
        const ddx = b[0] - a[0], ddy = b[1] - a[1];
        const t = Math.min(cw / 2 / (Math.abs(ddx) || 1e-6), ch / 2 / (Math.abs(ddy) || 1e-6), 0.45);
        [a, b] = [[a[0] + ddx * t, a[1] + ddy * t], [b[0] - ddx * t, b[1] - ddy * t]];
      }
      if (lk.wrap) {
        bow(ctx, a[0], a[1], b[0], b[1], lk.color || K.ici, { bend: lk.bend ?? -30, width: lk.width ?? 2.6, dash: lk.dash, head: lk.arrow ? 8 : 0 });
      } else if (lk.arrow) {
        vec(ctx, a[0], a[1], b[0], b[1], lk.color || K.ici, { width: lk.width ?? 2.6, head: 8 });
      } else {
        seg(ctx, a[0], a[1], b[0], b[1], lk.color || K.ici, { width: lk.width ?? 2.8 });
      }
    });

    // Draw chips (back Z slice first so front chips sit cleanly on top)
    for (let iz = nz - 1; iz >= 0; iz--) {
      const depthAlpha = nz > 1 ? lerp(1, 0.72, iz / Math.max(1, nz - 1)) : 1;
      fade(ctx, depthAlpha, () => {
        for (let iy = 0; iy < ny; iy++) {
          for (let ix = 0; ix < nx; ix++) {
            const [cx, cy] = pos(ix, iy, iz);
            const id = iz * (nx * ny) + iy * nx + ix;
            const col = o.chipColor ? o.chipColor(ix, iy, iz, id) : K.act;
            const lbl = o.chipLabel ? o.chipLabel(ix, iy, iz, id) : String(id);
            const sub = o.chipSub ? o.chipSub(ix, iy, iz, id) : null;
            // opaque ground first: a link must not run through the chip's label
            ctx.save(); rrect(ctx, cx - cw / 2, cy - ch / 2, cw, ch, 5); ctx.fillStyle = C.BG; ctx.fill(); ctx.restore();
            box(ctx, cx - cw / 2, cy - ch / 2, cw, ch, lbl, col, {
              fill: o.chipFill ? o.chipFill(ix, iy, iz, id) : col,
              fillAlpha: 0.24, radius: 5, size: o.chipSize ?? 12.5, font: 'mono', bold: true, sub,
            });
          }
        }
      });
    }

    // Animated packets travelling on ICI edges
    (o.packets || []).forEach(pk => {
      const u = clamp(pk.u ?? 0);
      if (u <= 0.001 || u >= 0.999) return;
      const a = pos(pk.a[0], pk.a[1], pk.a[2] ?? 0);
      const b = pos(pk.b[0], pk.b[1], pk.b[2] ?? 0);
      let px, py;
      if (pk.wrap) {
        const bend = pk.bend ?? -28;
        const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
        const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
        const cx = mx - (b[1] - a[1]) / len * bend, cy = my + (b[0] - a[0]) / len * bend;
        px = (1 - u) * (1 - u) * a[0] + 2 * (1 - u) * u * cx + u * u * b[0];
        py = (1 - u) * (1 - u) * a[1] + 2 * (1 - u) * u * cy + u * u * b[1];
      } else {
        px = lerp(a[0], b[0], u); py = lerp(a[1], b[1], u);
      }
      dot(ctx, px, py, pk.color || K.hi, pk.r ?? 6);
      if (pk.label) tx(ctx, pk.label, px, py - 12, { size: 11.5, color: pk.color || K.hi, font: 'mono', bold: true });
    });

    // Named mesh axis arrows
    const ax = o.axisLabels || ['X', 'Y', 'Z'];
    const [bx, by] = pos(0, ny - 1, 0);
    const [ex, ey] = pos(nx - 1, ny - 1, 0);
    const [tyx, tyy] = pos(0, 0, 0);
    if (ax[0] && nx > 1) {
      vec(ctx, bx - cw / 2, by + ch / 2 + 18, ex + cw / 2, ey + ch / 2 + 18, K.axisX, { width: 2, head: 7 });
      tx(ctx, `${ax[0]} (${nx})`, (bx + ex) / 2, by + ch / 2 + 32, { size: 13, color: K.axisX, bold: true });
    }
    if (ax[1] && ny > 1) {
      vec(ctx, tyx - cw / 2 - 20, tyy - ch / 2, bx - cw / 2 - 20, by + ch / 2, K.axisY, { width: 2, head: 7 });
      tx(ctx, `${ax[1]} (${ny})`, tyx - cw / 2 - 28, (tyy + by) / 2, { size: 13, color: K.axisY, align: 'right', bold: true });
    }
    if (ax[2] && nz > 1) {
      // along the bottom right edge, where no chip of a back slice can lie under it
      const [z0x, z0y] = pos(nx - 1, ny - 1, 0), [z1x, z1y] = pos(nx - 1, ny - 1, nz - 1);
      vec(ctx, z0x + cw / 2 + 10, z0y + ch / 2 + 2, z1x + cw / 2 + 10, z1y + ch / 2 + 2, K.axisZ, { width: 2, head: 7 });
      tx(ctx, `${ax[2]} (${nz})`, (z0x + z1x) / 2 + cw / 2 + 20, (z0y + z1y) / 2 + ch / 2 + 9, { size: 13, color: K.axisZ, align: 'left', bold: true });
    }

    return { pos };
  }

  // ==================================================================
  // 3. RING COLLECTIVE DIAGRAM (Ch 3, 5, 7, 10)
  // ==================================================================
  // Animates AllGather, ReduceScatter, AllReduce, or AllToAll on an N-chip ring.
  // o: { cx, cy, rx, ry, n, bidirectional,
  //      chips: [{ label, shards: [{ color, text, reduced }], unreduced }],
  //      transfers: [{ from, to, dir (+1 cw / -1 ccw), u, color, text }],
  //      centerTitle, centerSub, wrap (default true) }
  function ringCollective(ctx, o) {
    const cx = o.cx ?? 480, cy = o.cy ?? 250;
    const rx = o.rx ?? 230, ry = o.ry ?? 130;
    const n = o.n ?? 4, wrap = o.wrap !== false;
    const nodePos = i => {
      const ang = -Math.PI / 2 + (2 * Math.PI * i) / n;
      return [cx + rx * Math.cos(ang), cy + ry * Math.sin(ang), ang];
    };

    // Draw ring edges
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      if (!wrap && j === 0) continue;
      const [x1, y1] = nodePos(i), [x2, y2] = nodePos(j);
      if (o.bidirectional) {
        bow(ctx, x1, y1, x2, y2, C.GREY_D, { bend: 30, width: 1.6, head: 0 });
        bow(ctx, x2, y2, x1, y1, C.GREY_D, { bend: 30, width: 1.6, head: 0 });
      } else {
        bow(ctx, x1, y1, x2, y2, C.GREY_D, { bend: 16, width: 1.8, head: 7 });
      }
    }

    // Center title / hop status
    if (o.centerTitle) tx(ctx, o.centerTitle, cx, cy - (o.centerSub ? 10 : 0), { size: 15, color: K.ici, bold: true });
    if (o.centerSub) tx(ctx, o.centerSub, cx, cy + 12, { size: 13, color: C.GREY_B, font: 'mono' });

    // Animated shard packets moving along ring edges
    (o.transfers || []).forEach(tr => {
      const u = clamp(tr.u ?? 0);
      if (u <= 0.001 || u >= 0.999) return;
      const [x1, y1] = nodePos(tr.from), [x2, y2] = nodePos(tr.to);
      // Two lanes on a bidirectional ring: swapping the end points already mirrors the bend.
      const bend = tr.bend ?? (o.bidirectional ? 30 : tr.dir === -1 ? -18 : 18);
      const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
      const len = Math.hypot(x2 - x1, y2 - y1) || 1;
      const bx = mx - (y2 - y1) / len * bend, by = my + (x2 - x1) / len * bend;
      const px = (1 - u) * (1 - u) * x1 + 2 * (1 - u) * u * bx + u * u * x2;
      const py = (1 - u) * (1 - u) * y1 + 2 * (1 - u) * u * by + u * u * y2;
      const pw = Math.max(32, String(tr.text || '').length * 7 + 9);
      box(ctx, px - pw / 2, py - 11, pw, 22, tr.text || '', tr.color || K.hi, {
        fill: tr.color || K.hi, fillAlpha: 0.35, radius: 4, size: 11.5, font: 'mono', bold: true,
      });
    });

    // Draw each chip node and its resident shard blocks
    const cw = o.chipW ?? 116, ch = o.chipH ?? 56;
    for (let i = 0; i < n; i++) {
      const [px, py] = nodePos(i);
      const info = (o.chips && o.chips[i]) || { label: `TPU ${i}`, shards: [] };
      const col = info.color || K.CHIP[i % K.CHIP.length];
      panel(ctx, px - cw / 2, py - ch / 2, cw, ch, {
        color: col, fill: C.BG, fillAlpha: 0.92, radius: 8, width: 2,
      });
      tx(ctx, info.label || `TPU ${i}`, px, py - ch / 2 + 13, { size: 12.5, color: col, font: 'mono', bold: true });

      const shards = info.shards || [];
      if (shards.length > 0) {
        const sw = Math.min(24, (cw - 14 - (shards.length - 1) * 3) / shards.length);
        const totW = shards.length * sw + (shards.length - 1) * 3;
        const sx0 = px - totW / 2, sy = py + 2;
        shards.forEach((sh, k) => {
          const sx = sx0 + k * (sw + 3);
          const sc = sh.color || K.CHIP[k % K.CHIP.length];
          box(ctx, sx, sy, sw, 20, sh.text ?? String(k), sc, {
            fill: sc, fillAlpha: sh.empty ? 0.04 : 0.32,
            dash: sh.empty ? [3, 2] : null,
            radius: 3, size: 11, font: 'mono', bold: !sh.empty,
            textColor: sh.empty ? C.GREY_C : C.WHITE,
          });
        });
      }
      if (info.unreduced) {
        tx(ctx, info.unreduced, px + cw / 2 + 6, py - ch / 2 + 10, {
          size: 11.5, color: K.hi, font: 'math', align: 'left', bold: true,
        });
      }
    }

    return { nodePos };
  }

  // ==================================================================
  // 4. TENSOR SHARDING GRID & SHARDED MATMUL (Ch 3, 5, 6, 7, 10)
  // ==================================================================
  // Draws a 2D logical tensor partitioned into (rows x cols) device shards.
  // o: { x, y, w, h, rows, cols, name, rowLabel, colLabel, rowColor, colColor,
  //      localShape, unreduced, contractSide ('left'|'right'|'top'|'bottom'),
  //      cellText(r, c), cellColor(r, c), replicated }
  function shardGrid(ctx, o) {
    const x = o.x ?? 100, y = o.y ?? 140, w = o.w ?? 160, h = o.h ?? 130;
    const rowsN = o.rows ?? 2, colsN = o.cols ?? 2, gap = o.gap ?? 4;
    const cw = (w - gap * (colsN - 1)) / colsN;
    const ch = (h - gap * (rowsN - 1)) / rowsN;

    // Outer frame for global tensor
    panel(ctx, x - 6, y - 6, w + 12, h + 12, {
      color: o.borderColor || C.GREY_D, radius: 8, width: 1.4,
      dash: o.replicated ? [5, 4] : null,
    });

    for (let r = 0; r < rowsN; r++) {
      for (let c = 0; c < colsN; c++) {
        const idx = r * colsN + c;
        const bx = x + c * (cw + gap), by = y + r * (ch + gap);
        const col = o.cellColor ? o.cellColor(r, c, idx) : K.CHIP[idx % K.CHIP.length];
        const lbl = o.cellText ? o.cellText(r, c, idx) : `T${idx}`;
        box(ctx, bx, by, cw, ch, lbl, col, {
          fill: col, fillAlpha: o.fillAlpha ?? 0.24, radius: 5,
          size: o.cellSize ?? 13, font: 'mono', bold: true,
        });
      }
    }

    // Highlight contracting edge if requested
    if (o.contractSide) {
      const cc = o.contractColor || K.comm;
      if (o.contractSide === 'right') seg(ctx, x + w + 7, y - 4, x + w + 7, y + h + 4, cc, { width: 3.5 });
      if (o.contractSide === 'left') seg(ctx, x - 7, y - 4, x - 7, y + h + 4, cc, { width: 3.5 });
      if (o.contractSide === 'top') seg(ctx, x - 4, y - 7, x + w + 4, y - 7, cc, { width: 3.5 });
      if (o.contractSide === 'bottom') seg(ctx, x - 4, y + h + 7, x + w + 4, y + h + 7, cc, { width: 3.5 });
    }

    // Name above, row/col axis labels, local shape below
    if (o.name) {
      tx(ctx, o.name, x + w / 2, y - 22, { size: o.nameSize ?? 15, color: o.nameColor || C.WHITE, font: 'math', bold: true });
    }
    if (o.rowLabel) {
      tx(ctx, o.rowLabel, x - 16, y + h / 2, { size: 13.5, color: o.rowColor || K.axisX, font: 'math', align: 'right', bold: true });
    }
    if (o.colLabel) {
      tx(ctx, o.colLabel, x + w / 2, y + h + 20, { size: 13.5, color: o.colColor || K.axisY, font: 'math', bold: true });
    }
    if (o.localShape) {
      tx(ctx, o.localShape, x + w / 2, y + h + (o.colLabel ? 38 : 22), { size: 12, color: C.GREY_B, font: 'mono' });
    }
    if (o.unreduced) {
      const badgeW = tw(ctx, o.unreduced, { size: 12.5, font: 'math', bold: true }) + 14;
      box(ctx, x + w - badgeW + 6, y - 34, badgeW, 22, o.unreduced, K.hi, {
        fill: K.hi, fillAlpha: 0.25, radius: 5, size: 12.5, font: 'math', textColor: K.hi, bold: true,
      });
    }

    return { cx: x + w / 2, cy: y + h / 2, right: x + w + 6, left: x - 6, bottom: y + h + 6 };
  }

  // Lays out A · B -> C (with optional collective arrow after C -> C_out).
  // o: { A, B, C, opLabel ('·_J'), collective: { label, sub, color, u }, Cout }
  function shardedMatmul(ctx, o) {
    const a = shardGrid(ctx, o.A);
    const b = shardGrid(ctx, o.B);
    const c = shardGrid(ctx, o.C);
    const cy = (a.cy + b.cy) / 2;
    tx(ctx, o.opLabel || '·', (a.right + b.left) / 2, cy, { size: 22, color: o.opColor || K.comm, font: 'math', bold: true });
    vec(ctx, b.right + 10, cy, c.left - 10, cy, C.GREY_B, { width: 2.2, head: 8 });
    if (o.collective && o.Cout) {
      const d = shardGrid(ctx, o.Cout);
      const col = o.collective.color || K.ici;
      vec(ctx, c.right + 10, cy, d.left - 10, cy, col, { width: 2.6, head: 9, u: o.collective.u ?? 1 });
      if (o.collective.label) {
        tx(ctx, o.collective.label, (c.right + d.left) / 2, cy - 16, { size: 13, color: col, bold: true });
      }
      if (o.collective.sub) {
        tx(ctx, o.collective.sub, (c.right + d.left) / 2, cy + 16, { size: 11.5, color: C.GREY_B, font: 'mono' });
      }
      return { a, b, c, d };
    }
    return { a, b, c };
  }

  // ==================================================================
  // 5. PIPELINE PARALLELISM SCHEDULE (Ch 5, GPipe / 1F1B / DualPipe)
  // ==================================================================
  // Draws a stages x slots Gantt chart for pipeline schedules.
  // o: { x, y, w, h, stages, slots, u (animated progress 0..1 along time),
  //      stageLabels, title,
  //      blocks: [{ stage, start, dur (default 1), kind ('F'|'B'|'Bx'|'Bw'|'FB'), label }],
  //      showBubble (bool), bubbleText }
  function pipelineSchedule(ctx, o) {
    const x = o.x ?? 110, y = o.y ?? 92, w = o.w ?? 790, h = o.h ?? 280;
    const stages = o.stages ?? 4, slots = o.slots ?? 14;
    const u = clamp(o.u ?? 1);
    const rowH = h / stages, slotW = w / slots;
    const kindColor = {
      F: K.ici,       // forward pass
      B: K.act,       // full backward pass
      Bx: K.comp,     // backward dL/dx (input grad)
      Bw: K.axisX,    // backward dL/dW (weight grad)
      FB: K.weight,   // overlapped F + B (DualPipe)
    };

    // Stage lanes & labels
    for (let st = 0; st < stages; st++) {
      const sy = y + st * rowH;
      ctx.save();
      ctx.fillStyle = st % 2 === 0 ? '#11131a' : '#0b0d12';
      ctx.fillRect(x, sy, w, rowH);
      ctx.strokeStyle = '#1f232e'; ctx.lineWidth = 1;
      ctx.strokeRect(x, sy, w, rowH);
      ctx.restore();
      const lbl = (o.stageLabels && o.stageLabels[st]) || `Stage ${st}`;
      tx(ctx, lbl, x - 12, sy + rowH / 2, { size: 13, color: C.GREY_A, font: 'mono', align: 'right', bold: true });
    }

    // Time grid & ticks
    for (let t = 0; t <= slots; t++) {
      const txp = x + t * slotW;
      seg(ctx, txp, y, txp, y + h, '#1b1e28', { width: 1 });
      if (t < slots && (slots <= 18 || t % 2 === 0)) {
        tx(ctx, String(t), txp + slotW / 2, y + h + 14, { size: 11.5, color: C.GREY_C, font: 'mono' });
      }
    }
    vec(ctx, x, y + h + 28, x + w, y + h + 28, C.GREY_C, { width: 1.3, head: 7 });
    tx(ctx, o.timeLabel || 'Time (pipeline clock cycles)', x + w / 2, y + h + 42, { size: 12.5, color: C.GREY_B });

    // Subtle idle bubble tint behind schedule up to current time cursor
    const tCur = u * slots;
    if (o.showBubble !== false && tCur > 0.05) {
      ctx.save();
      ctx.fillStyle = K.comm; ctx.globalAlpha = 0.06;
      ctx.fillRect(x, y, tCur * slotW, h);
      ctx.restore();
    }

    // Draw scheduled blocks clipped by tCur
    let busySlotArea = 0;
    (o.blocks || []).forEach(bl => {
      const dur = bl.dur ?? 1;
      busySlotArea += dur;
      if (bl.start >= tCur) return;
      const visDur = Math.min(dur, tCur - bl.start);
      const bx = x + bl.start * slotW + 2;
      const by = y + bl.stage * rowH + 4;
      const bw = Math.max(2, visDur * slotW - 4);
      const bh = rowH - 8;
      const col = bl.color || kindColor[bl.kind] || K.ici;
      const label = visDur > dur * 0.45 ? String(bl.label ?? `${bl.kind}${bl.mb ?? ''}`) : '';
      const lo = { size: Math.min(13, bw * 0.36 + 5), font: 'mono', bold: true };
      const wide = tw(ctx, label, lo) > bw - 1;      // too long for the block: turn it upright
      box(ctx, bx, by, bw, bh, wide ? '' : label, col, { fill: col, fillAlpha: 0.34, radius: 4, ...lo });
      if (wide) {
        ctx.save();
        ctx.translate(bx + bw / 2, by + bh / 2); ctx.rotate(-Math.PI / 2);
        tx(ctx, label, 0, 1, { size: 11, color: C.WHITE, font: 'mono', bold: true });
        ctx.restore();
      }
    });

    // Time cursor while animating
    if (u > 0.01 && u < 0.99) {
      seg(ctx, x + tCur * slotW, y - 6, x + tCur * slotW, y + h + 4, K.hi, { width: 1.8, dash: [4, 3] });
    }

    // Legend + bubble fraction readout above chart
    const kindsUsed = [...new Set((o.blocks || []).map(b => b.kind))];
    const kindNames = { F: 'Forward', B: 'Backward', Bx: 'dL/dx', Bw: 'dL/dW', FB: 'Overlapped F+B' };
    let lx = x;
    kindsUsed.forEach(k => {
      const col = kindColor[k] || K.ici;
      box(ctx, lx, y - 28, 14, 14, '', col, { fill: col, fillAlpha: 0.4, radius: 3, width: 1.5 });
      const name = kindNames[k] || k;
      tx(ctx, name, lx + 20, y - 21, { size: 12.5, color: C.GREY_A, align: 'left' });
      lx += tw(ctx, name, { size: 12.5 }) + 38;
    });

    if (o.showBubble !== false && u > 0.9) {
      const bubblePct = Math.max(0, 1 - busySlotArea / (stages * slots)) * 100;
      const bText = o.bubbleText || `Idle bubble: ${bubblePct.toFixed(1)}%`;
      tx(ctx, bText, x + w, y - 21, { size: 13, color: bubblePct > 15 ? K.comm : K.comp, font: 'mono', align: 'right', bold: true });
    }

    return { x, y, w, h, rowH, slotW, bubbleFrac: Math.max(0, 1 - busySlotArea / (stages * slots)) };
  }

  window.ScaleFig = {
    K, C, lerp, clamp, W, G, R, Bt,
    vec, seg, dot, tx, tw, lines, wrap, rrect, panel, box, bow,
    fade, layer, title, note, say, rows, facts, code, axes, polyline,
    roofline, torusMesh, ringCollective, shardGrid, shardedMatmul, pipelineSchedule,
  };
})();
