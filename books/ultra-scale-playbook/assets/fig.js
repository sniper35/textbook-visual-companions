/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): shared canvas drawing helpers.
 * Load after engine/scene.js and engine/plot.js. Draws in the 960 x 540 logical stage without
 * modifying the shared engine.
 *
 *   const F = UspFig, K = F.K;
 *   const L = F.layer(s, (ctx, p) => { ... draw as a pure function of p.st ... }, { st: 0 });
 *   const n = F.note(s, 'first narration');
 *   s.step('caption', t => { t.to(L, { st: 1 }, { dur: 0.8 }); F.say(t, n, 'narration'); });
 *
 * Colour key (matches engine/companion.css):
 *   K.param / K.fwd   BLUE      Parameters (N, Psi), weights W, forward pass (F), queries Q
 *   K.grad  / K.bwd   ORANGE    Gradients, backward activation pass (B), keys/values (K, V)
 *   K.opt   / K.wgrad PURPLE_A  Optimizer states (k*Psi), optimizer step, split weight-grad (W)
 *   K.act   / K.sram  TEAL      Activations (m_act), tokens, on-chip SRAM / shared memory
 *   K.comm            GOLD      Collectives & P2P (AllReduce, ReduceScatter, AllGather, All-to-All)
 *   K.ok / K.overlap  GREEN     Overlapped compute/comm, throughput/MFU, memory savings, Zig-Zag balance
 *   K.oom / K.bubble  RED       HBM capacity limit (OOM), pipeline bubbles, exposed comm stalls, underflow
 *   K.tp / K.ep       PINK      TP/SP hidden-dim shards and MoE Expert Parallelism blocks
 *   K.cp / K.pp       MAROON_A  CP sequence chunks and PP virtual stages
 *   K.hi              YELLOW    Active focus: current micro-batch, active ring step, tile in focus
 */
(function () {
  'use strict';
  const { C, drawRich, FONT } = Companion;

  const K = {
    param: C.BLUE, fwd: C.BLUE,
    grad: C.ORANGE, bwd: C.ORANGE,
    opt: C.PURPLE_A, wgrad: C.PURPLE_A,
    act: C.TEAL, sram: C.TEAL,
    comm: C.GOLD,
    ok: C.GREEN, overlap: C.GREEN,
    oom: C.RED, bubble: C.RED,
    tp: C.PINK, ep: C.PINK,
    cp: C.MAROON_A, pp: C.MAROON_A,
    hi: C.YELLOW,
    hw: C.WHITE, dim: C.GREY_A, muted: C.GREY_C, grid: C.GREY_D,
    GPU: [C.BLUE, C.ORANGE, C.TEAL, C.PURPLE_A, C.PINK, C.GOLD, C.GREEN, C.MAROON_A],
  };

  const lerp = (a, b, u) => a + (b - a) * u;
  const clamp = (u, a = 0, b = 1) => Math.max(a, Math.min(b, u));
  const W = (p, k) => clamp(1 - Math.abs(p.st - k));
  const G = (p, k) => clamp(p.st - k + 1);
  const R = (p, a, b) => clamp((p.st - a) / (b - a));
  const Bt = (p, a, b) => Math.min(G(p, a), clamp(b + 1 - p.st));

  // ------------------------------------------------------------------ core primitives
  function vec(ctx, x1, y1, x2, y2, color, o = {}) {
    const u = o.u ?? 1, w = o.width ?? 2.2, hs = o.head ?? 8.5;
    if (u <= 0.001) return;
    const ex = lerp(x1, x2, u), ey = lerp(y1, y2, u);
    const dx = ex - x1, dy = ey - y1, len = Math.hypot(dx, dy);
    if (len < 1.5) return;
    const ang = Math.atan2(dy, dx), h = Math.min(hs, len * 0.6);
    ctx.save();
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = w; ctx.lineCap = 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.moveTo(x1, y1);
    ctx.lineTo(ex - Math.cos(ang) * h * 0.8, ey - Math.sin(ang) * h * 0.8);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(ex, ey);
    ctx.lineTo(ex - h * Math.cos(ang - 0.42), ey - h * Math.sin(ang - 0.42));
    ctx.lineTo(ex - h * Math.cos(ang + 0.42), ey - h * Math.sin(ang + 0.42));
    ctx.closePath(); ctx.fill();
    ctx.restore();
  }

  function seg(ctx, x1, y1, x2, y2, color, o = {}) {
    ctx.save();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.8; ctx.lineCap = o.cap || 'round';
    ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    ctx.restore();
  }

  function dot(ctx, x, y, color, r = 4.5, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
    if (o.hollow) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.stroke(); }
    else { ctx.fillStyle = color; ctx.fill(); }
    ctx.restore();
  }

  function bow(ctx, x1, y1, x2, y2, color, o = {}) {
    const bend = o.bend ?? 34, u = o.u ?? 1;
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
      const [ex, ey] = q(u), [px, py] = q(Math.max(0, u - 0.05));
      const ang = Math.atan2(ey - py, ex - px), hs = o.head ?? 8.5;
      ctx.beginPath(); ctx.moveTo(ex, ey);
      ctx.lineTo(ex - hs * Math.cos(ang - 0.42), ey - hs * Math.sin(ang - 0.42));
      ctx.lineTo(ex - hs * Math.cos(ang + 0.42), ey - hs * Math.sin(ang + 0.42));
      ctx.closePath(); ctx.fill();
    }
    ctx.restore();
    if (o.label) tx(ctx, o.label, (mx + cx) / 2, (my + cy) / 2 + (bend > 0 ? 11 : -11), { size: o.size ?? 12.5, color });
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
    r = Math.max(0, Math.min(r, w / 2, h / 2));
    ctx.beginPath();
    ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }

  function panel(ctx, x, y, w, h, o = {}) {
    ctx.save();
    rrect(ctx, x, y, w, h, o.radius ?? 9);
    if (o.fill) { ctx.globalAlpha *= o.fillAlpha ?? 0.1; ctx.fillStyle = o.fill; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.1; }
    ctx.strokeStyle = o.color || C.GREY_D; ctx.lineWidth = o.width ?? 1.4;
    ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.setLineDash([]);
    ctx.restore();
    if (o.title) tx(ctx, o.title, x + w / 2, y + 17, { size: o.titleSize ?? 13.5, color: o.titleColor || (o.color && o.color !== C.GREY_D ? o.color : C.GREY_A), bold: true });
  }

  function box(ctx, x, y, w, h, label, color, o = {}) {
    ctx.save();
    rrect(ctx, x, y, w, h, o.radius ?? 5);
    if (o.opaque) { ctx.fillStyle = '#07090d'; ctx.fill(); } // hides the lines under the box, so that they do not strike its text
    ctx.globalAlpha *= o.fillAlpha ?? 0.18; ctx.fillStyle = o.fill || color; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.18;
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.setLineDash([]);
    ctx.restore();
    if (label !== '' && label != null) {
      const dy = o.sub ? -h * 0.18 : 0;
      tx(ctx, label, x + w / 2, y + h / 2 + 1 + dy, { size: o.size ?? 13.5, color: o.textColor || C.WHITE, font: o.font || 'sans', bold: o.bold });
    }
    if (o.sub) tx(ctx, o.sub, x + w / 2, y + h / 2 + h * 0.22, { size: o.subSize ?? 11.5, color: o.subColor || C.GREY_B, font: o.subFont || 'sans' });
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
    const size = o.size ?? 14.5, maxW = o.w ?? 900, cy = o.y ?? 504;
    return s.custom((ctx, p) => {
      if (!p.text) return;
      const L = lines(ctx, p.text, maxW, { size });
      const lh = size * 1.32, y0 = cy - (L.length - 1) * lh / 2;
      L.forEach((l, i) => tx(ctx, l, 480, y0 + i * lh, { size, color: o.color || C.YELLOW_D }));
    }, { opacity: 1, text });
  }
  function say(t, n, text) { t.set(n, { text }); }

  function facts(ctx, x, y, w, items, o = {}) {
    const lh = o.lh ?? 22, size = o.size ?? 13, top = o.title ? 32 : 12, h = o.h ?? top + items.length * lh + 8;
    panel(ctx, x, y, w, h, { color: o.color || C.GREY_D, title: o.title, titleColor: o.titleColor || C.GREY_A, fill: o.fill, fillAlpha: 0.06 });
    items.forEach((it, i) => {
      const yy = y + top + i * lh + lh / 2 - 3;
      tx(ctx, it[0], x + 12, yy, { size, color: C.GREY_B, align: 'left', font: o.labelFont || 'sans' });
      tx(ctx, it[1], x + w - 12, yy, { size, color: it[2] || C.WHITE, align: 'right', font: o.valueFont || 'mono' });
    });
    return h;
  }

  function axes(o) {
    const lx = v => (o.logx ? Math.log10(v) : v), ly = v => (o.logy ? Math.log10(v) : v);
    const [x0, x1] = o.xr.map(lx), [y0, y1] = o.yr.map(ly);
    const X = v => o.x + (lx(v) - x0) / (x1 - x0) * o.w;
    const Y = v => o.y + o.h - (ly(v) - y0) / (y1 - y0) * o.h;
    const P = { X, Y, x: o.x, y: o.y, w: o.w, h: o.h };
    P.draw = ctx => {
      const fx = o.fx || String, fy = o.fy || String;
      for (const v of o.yt || []) {
        seg(ctx, o.x, Y(v), o.x + o.w, Y(v), '#1d2029', { width: 1 });
        tx(ctx, fy(v), o.x - 7, Y(v), { size: 12, color: C.GREY_C, align: 'right' });
      }
      for (const v of o.xt || []) tx(ctx, fx(v), X(v), o.y + o.h + 14, { size: 12, color: C.GREY_C });
      seg(ctx, o.x, o.y + o.h, o.x + o.w, o.y + o.h, C.GREY_C, { width: 1.3 });
      seg(ctx, o.x, o.y, o.x, o.y + o.h, C.GREY_C, { width: 1.3 });
      if (o.xlab) tx(ctx, o.xlab, o.x + o.w / 2, o.y + o.h + 32, { size: 12.5, color: C.GREY_B });
      if (o.ylab) {
        ctx.save(); ctx.translate(o.x - (o.ylabDx ?? 42), o.y + o.h / 2); ctx.rotate(-Math.PI / 2);
        tx(ctx, o.ylab, 0, 0, { size: 12.5, color: C.GREY_B }); ctx.restore();
      }
    };
    return P;
  }

  function polyline(ctx, P, pts, color, o = {}) {
    const u = o.u ?? 1, n = pts.length;
    if (u <= 0.001 || n < 2) return;
    const m = (n - 1) * clamp(u), k = Math.floor(m);
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.3; ctx.lineJoin = 'round';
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

  // ------------------------------------------------------------------ 1. GPU Memory Stacked Bars
  // bars: [{ label, sub, param, grad, opt, act }] (GB) or custom segments: [{ key, name, color }]
  // o: { x, y, w, h, maxGB, hbmCap (e.g. 80), hbmLabel, unit ('GB'), u (0..1), yt, legend, segments, highlightIdx }
  function memBars(ctx, bars, o = {}) {
    const x = o.x ?? 80, y = o.y ?? 78, w = o.w ?? 640, h = o.h ?? 330;
    const segs = o.segments || [
      { key: 'param', name: 'Params', color: K.param },
      { key: 'grad', name: 'Grads', color: K.grad },
      { key: 'opt', name: 'Opt states', color: K.opt },
      { key: 'act', name: 'Activations', color: K.act },
    ];
    const totals = bars.map(b => segs.reduce((s, sg) => s + (b[sg.key] || 0), 0));
    const maxGB = o.maxGB ?? Math.max(...totals, (o.hbmCap || 0) * 1.15, 1);
    const u = clamp(o.u ?? 1), unit = o.unit ?? 'GB';
    const Y = v => y + h - clamp(v / maxGB, 0, 1.04) * h;

    // Grid & Y axis
    const yt = o.yt || [0, Math.round(maxGB * 0.25), Math.round(maxGB * 0.5), Math.round(maxGB * 0.75), Math.round(maxGB)];
    for (const v of yt) {
      const yy = Y(v);
      seg(ctx, x, yy, x + w, yy, '#1d2029', { width: 1 });
      tx(ctx, `${v}`, x - 8, yy, { size: 12, color: C.GREY_C, align: 'right', font: 'mono' });
    }
    seg(ctx, x, y + h, x + w, y + h, C.GREY_C, { width: 1.4 });
    seg(ctx, x, y, x, y + h, C.GREY_C, { width: 1.4 });
    ctx.save(); ctx.translate(x - 46, y + h / 2); ctx.rotate(-Math.PI / 2);
    tx(ctx, o.ylab || `Memory per GPU (${unit})`, 0, 0, { size: 12.5, color: C.GREY_B });
    ctx.restore();

    // Stacked bars
    const n = bars.length, gap = o.gap ?? Math.max(14, Math.min(34, w * 0.06));
    const bw = Math.min(o.maxBarW ?? 78, (w - gap * (n + 1)) / Math.max(n, 1));
    const totalSpan = n * bw + (n - 1) * gap;
    const x0 = x + (w - totalSpan) / 2;

    bars.forEach((b, i) => {
      const bx = x0 + i * (bw + gap);
      let acc = 0;
      const isHi = o.highlightIdx === i;
      segs.forEach(sg => {
        const val = (b[sg.key] || 0) * u;
        if (val <= 0.001) return;
        const yTop = Y(acc + val), yBot = Y(acc), sh = Math.max(0, yBot - yTop);
        ctx.save();
        ctx.globalAlpha *= isHi ? 0.92 : 0.78;
        ctx.fillStyle = sg.color;
        ctx.fillRect(bx, yTop, bw, sh);
        ctx.globalAlpha = 1;
        ctx.strokeStyle = '#090b10'; ctx.lineWidth = 1;
        ctx.strokeRect(bx, yTop, bw, sh);
        ctx.restore();
        if (o.segLabels && sh >= 18 && u > 0.85) {
          tx(ctx, `${Math.round(b[sg.key])}`, bx + bw / 2, (yTop + yBot) / 2 + 1, { size: 11.5, color: '#000', bold: true, font: 'mono' });
        }
        acc += val;
      });

      const tot = totals[i];
      const oom = o.hbmCap != null && tot > o.hbmCap;
      if (isHi) {
        ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2;
        ctx.strokeRect(bx - 2, Y(acc) - 2, bw + 4, y + h - Y(acc) + 4); ctx.restore();
      }
      if (u > 0.75) {
        const labelY = Math.max(y - 10, Y(acc) - 12);
        const totStr = tot >= 100 ? `${Math.round(tot)} ${unit}` : `${tot.toFixed(1)} ${unit}`;
        tx(ctx, totStr, bx + bw / 2, labelY, { size: 12, color: oom ? K.oom : C.WHITE, font: 'mono', bold: oom });
        if (oom && o.showOom !== false) {
          box(ctx, bx + bw / 2 - 22, labelY - 27, 44, 16, 'OOM', K.oom, { size: 10.5, bold: true, fillAlpha: 0.28, radius: 4 });
        }
      }
      tx(ctx, b.label, bx + bw / 2, y + h + 15, { size: 12.5, color: isHi ? K.hi : C.GREY_A, bold: isHi });
      if (b.sub) tx(ctx, b.sub, bx + bw / 2, y + h + 30, { size: 11, color: C.GREY_C });
    });

    // HBM capacity limit line
    if (o.hbmCap != null && o.hbmCap <= maxGB * 1.02) {
      const yc = Y(o.hbmCap);
      seg(ctx, x, yc, x + w, yc, K.oom, { width: 2, dash: [7, 5] });
      // The label can fall on the last bar: it gets a dark plate, and goes below the line when that bar's total sits above it.
      const ly = totals[n - 1] > o.hbmCap ? yc + 11 : yc - 10;
      const cap = o.hbmLabel || `${o.hbmCap} ${unit} HBM limit`;
      ctx.save(); ctx.font = "bold 12px Inter, system-ui, sans-serif";
      const cw = ctx.measureText(cap).width;
      ctx.globalAlpha *= 0.88; ctx.fillStyle = '#000'; ctx.fillRect(x + w - cw - 9, ly - 9, cw + 9, 16); ctx.restore();
      tx(ctx, cap, x + w - 4, ly, { size: 12, color: K.oom, align: 'right', bold: true });
    }

    // Legend
    if (o.legend !== false) {
      const lx = o.legendX ?? (x + w + 22), ly = o.legendY ?? (y + 10);
      segs.forEach((sg, idx) => {
        const yy = ly + idx * 24;
        ctx.save(); ctx.fillStyle = sg.color; ctx.fillRect(lx, yy - 6, 13, 13); ctx.restore();
        tx(ctx, sg.name, lx + 20, yy + 1, { size: 12.5, color: C.GREY_A, align: 'left' });
      });
    }
  }

  // ------------------------------------------------------------------ 2. ZeRO / FSDP / TP / EP Shard Partition Grid
  // o: { x, y, w, h, nGpus, gpuLabels, rows: [{ name, color, mode ('replicated'|'sharded'|'ephemeral'|'split'),
  //      labels (fn or array), formula, dimAlpha }], comm: { type ('allgather'|'reducescatter'|'allreduce'|'alltoall'|'p2p'),
  //      row, u, label, color } }
  function shardGrid(ctx, o = {}) {
    const x = o.x ?? 110, y = o.y ?? 86, w = o.w ?? 660, nGpus = o.nGpus ?? 4;
    const rows = o.rows || [];
    const colGap = o.colGap ?? 14, rowH = o.rowH ?? 54, rowGap = o.rowGap ?? 14, headH = 30;
    const colW = (w - colGap * (nGpus - 1)) / nGpus;

    // GPU column headers and frames
    const bodyH = rows.length * rowH + Math.max(0, rows.length - 1) * rowGap;
    for (let g = 0; g < nGpus; g++) {
      const cx = x + g * (colW + colGap);
      panel(ctx, cx, y, colW, headH + bodyH + 14, {
        color: C.GREY_D, fill: K.GPU[g % K.GPU.length], fillAlpha: 0.04,
        title: o.gpuLabels ? o.gpuLabels[g] : `GPU ${g}`,
        titleColor: K.GPU[g % K.GPU.length], titleSize: 13,
      });
    }

    const rowYs = [];
    rows.forEach((row, r) => {
      const ry = y + headH + 4 + r * (rowH + rowGap);
      rowYs.push(ry);
      tx(ctx, row.name, x - 12, ry + rowH / 2, { size: 13, color: row.color || C.GREY_A, align: 'right', bold: true });
      if (row.formula) {
        tx(ctx, row.formula, x + w + 14, ry + rowH / 2, { size: 12.5, color: row.color || C.GREY_B, align: 'left', font: 'math' });
      }

      const pad = 8, innerW = colW - 2 * pad, innerH = rowH - 10;
      for (let g = 0; g < nGpus; g++) {
        const bx = x + g * (colW + colGap) + pad, by = ry + 5;
        const lbl = typeof row.labels === 'function' ? row.labels(g) : (Array.isArray(row.labels) ? row.labels[g] : null);
        if (row.mode === 'replicated') {
          box(ctx, bx, by, innerW, innerH, lbl ?? 'Full', row.color, { fillAlpha: 0.25, size: 12.5 });
        } else if (row.mode === 'sharded' || row.mode === 'ephemeral') {
          // Divide innerW into nGpus slices; rank g owns slice g
          const sw = innerW / nGpus;
          for (let s = 0; s < nGpus; s++) {
            const owned = s === g;
            const sx = bx + s * sw;
            ctx.save();
            if (owned) {
              ctx.globalAlpha *= 0.34; ctx.fillStyle = row.color; ctx.fillRect(sx + 1, by, sw - 2, innerH);
              ctx.globalAlpha = 1; ctx.strokeStyle = row.color; ctx.lineWidth = 1.7;
              ctx.strokeRect(sx + 1, by, sw - 2, innerH);
            } else if (row.mode === 'ephemeral') {
              const alpha = row.gatherU ?? 0.7;
              ctx.globalAlpha *= 0.24 * alpha; ctx.fillStyle = K.comm; ctx.fillRect(sx + 1, by, sw - 2, innerH);
              ctx.globalAlpha = alpha; ctx.strokeStyle = K.comm; ctx.lineWidth = 1.3; ctx.setLineDash([3, 3]);
              ctx.strokeRect(sx + 1, by, sw - 2, innerH); ctx.setLineDash([]);
            } else {
              ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.setLineDash([2, 3]);
              ctx.strokeRect(sx + 1, by, sw - 2, innerH); ctx.setLineDash([]);
            }
            ctx.restore();
            if (owned && sw >= 22) {
              tx(ctx, lbl ?? `S_{${g}}`, sx + sw / 2, by + innerH / 2 + 1, { size: 11.5, color: C.WHITE, font: 'math' });
            }
          }
        } else {
          // 'split': distinct shard box per rank (e.g. W_0, W_1 or Expert E_0..E_3)
          box(ctx, bx, by, innerW, innerH, lbl ?? `Shard ${g}`, row.color, { fillAlpha: 0.22, size: 12.5, font: row.font || 'math' });
        }
      }
    });

    // Optional animated collective arrows across ranks for a given row
    if (o.comm && (o.comm.u ?? 1) > 0.01) {
      const c = o.comm, cu = clamp(c.u ?? 1), col = c.color || K.comm;
      const rIdx = c.row ?? 0;
      const cy = (rowYs[rIdx] ?? y + headH) + rowH + 6;
      const centers = Array.from({ length: nGpus }, (_, g) => x + g * (colW + colGap) + colW / 2);
      if (c.type === 'allgather' || c.type === 'allreduce' || c.type === 'alltoall') {
        for (let g = 0; g < nGpus - 1; g++) {
          bow(ctx, centers[g], cy, centers[g + 1], cy, col, { bend: 16, u: cu, width: 2, head: 7 });
          bow(ctx, centers[g + 1], cy, centers[g], cy, col, { bend: 16, u: cu, width: 2, head: 7 });
        }
      } else if (c.type === 'reducescatter') {
        for (let g = 0; g < nGpus; g++) {
          const nxt = (g + 1) % nGpus;
          bow(ctx, centers[g], cy, centers[nxt], cy, col, { bend: nxt > g ? 18 : -20, u: cu, width: 2, head: 7 });
        }
      } else if (c.type === 'p2p') {
        for (let g = 0; g < nGpus - 1; g++) {
          vec(ctx, centers[g] + 10, cy, centers[g + 1] - 10, cy, col, { u: cu, width: 2.2, head: 8 });
        }
      }
      if (c.label) tx(ctx, c.label, x + w / 2, cy + 25, { size: 12.5, color: col, bold: true });
    }
  }

  // ------------------------------------------------------------------ 3. Compute / Comm Overlap Timeline
  // o: { x, y, w, lanes: [{ name, color, blocks: [{ t0, t1, label, kind, color }] }],
  //      t0, t1, laneH, gap, labelW, tCur (animated reveal time), deps: [{ fromLane, fromT, toLane, toT, color }],
  //      stalls: [{ lane, t0, t1, label }], stats: [[label, val, color]] }
  const BLOCK_COLORS = {
    fwd: K.fwd, bwd: K.bwd, wgrad: K.wgrad, opt: K.opt,
    comm: K.comm, ag: K.comm, rs: K.comm, ar: K.comm, p2p: K.comm,
    bubble: K.bubble, stall: K.bubble, ok: K.ok,
  };

  function overlapTimeline(ctx, o = {}) {
    const x = o.x ?? 46, y = o.y ?? 92, w = o.w ?? 868;
    const labelW = o.labelW ?? 126, laneH = o.laneH ?? 42, gap = o.gap ?? 18;
    const t0 = o.t0 ?? 0, t1 = o.t1 ?? 10, tCur = o.tCur ?? t1;
    const lanes = o.lanes || [];
    const X = t => x + labelW + ((t - t0) / (t1 - t0)) * (w - labelW);
    const Y = i => y + i * (laneH + gap);

    lanes.forEach((ln, i) => {
      const ly = Y(i);
      tx(ctx, ln.name, x + labelW - 12, ly + laneH / 2, { size: 13, color: ln.color || C.GREY_A, align: 'right', bold: true });
      // Track rail
      ctx.save();
      ctx.fillStyle = '#10131a'; ctx.fillRect(x + labelW, ly, w - labelW, laneH);
      ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.strokeRect(x + labelW, ly, w - labelW, laneH);
      ctx.restore();

      // Blocks clipped to tCur
      for (const b of ln.blocks || []) {
        if (b.t0 >= tCur) continue;
        const bt1 = Math.min(b.t1, tCur);
        const bx = X(b.t0), bw = Math.max(1, X(bt1) - bx);
        const col = b.color || BLOCK_COLORS[b.kind] || K.fwd;
        ctx.save(); const a0 = ctx.globalAlpha;
        rrect(ctx, bx + 1, ly + 3, Math.max(1, bw - 2), laneH - 6, 4);
        ctx.globalAlpha *= b.fillAlpha ?? 0.28; ctx.fillStyle = col; ctx.fill();
        ctx.globalAlpha = a0; ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.stroke();
        ctx.restore();
        if (b.label && bw >= 24) {
          tx(ctx, b.label, bx + bw / 2, ly + laneH / 2 + 1, { size: b.size ?? (bw < 44 ? 10.5 : 12), color: C.WHITE, font: b.font || 'mono' });
        }
      }
    });

    // Exposed stall intervals
    for (const st of o.stalls || []) {
      if (st.t0 >= tCur) continue;
      const sx = X(st.t0), sw = X(Math.min(st.t1, tCur)) - sx, sy = Y(st.lane);
      if (sw < 2) continue;
      ctx.save(); const a0 = ctx.globalAlpha;
      ctx.globalAlpha *= 0.22; ctx.fillStyle = K.bubble; ctx.fillRect(sx, sy + 3, sw, laneH - 6);
      ctx.globalAlpha = a0 * 0.85; ctx.strokeStyle = K.bubble; ctx.lineWidth = 1.3; ctx.setLineDash([4, 3]);
      ctx.strokeRect(sx, sy + 3, sw, laneH - 6); ctx.setLineDash([]);
      ctx.restore();
      if (st.label && sw >= 32) tx(ctx, st.label, sx + sw / 2, sy + laneH / 2 + 1, { size: 11, color: K.bubble, bold: true });
    }

    // Dependency arrows (e.g., backward layer done -> triggers AllReduce bucket)
    for (const d of o.deps || []) {
      if (d.fromT > tCur) continue;
      const fy = Y(d.fromLane) + (d.toLane > d.fromLane ? laneH - 2 : 2);
      const ty = Y(d.toLane) + (d.toLane > d.fromLane ? 2 : laneH - 2);
      vec(ctx, X(d.fromT), fy, X(d.toT), ty, d.color || K.comm, { width: 1.7, head: 6.5, dash: [3, 2] });
    }

    // Time axis + animated sweep cursor
    const axisY = Y(lanes.length - 1) + laneH + 16;
    vec(ctx, x + labelW, axisY, x + w, axisY, C.GREY_C, { width: 1.3, head: 7 });
    tx(ctx, o.tLabel || 'time', x + w - 2, axisY + 13, { size: 12, color: C.GREY_C, align: 'right' });
    if (tCur < t1 - 0.01 && tCur > t0 + 0.01) {
      seg(ctx, X(tCur), y - 6, X(tCur), axisY, K.hi, { width: 1.6, dash: [4, 3] });
    }
    return { X, Y, axisY };
  }

  // ------------------------------------------------------------------ 4. Pipeline Parallelism Schedule & Bubbles
  // o: { x, y, w, h, stages, slots, cells: [{ stage, t, dur, kind ('F'|'B'|'W'|'FB'), mb, label, color }],
  //      tCur (optional slot reveal limit), stageLabels, showBubbles (default true), badge (optional text) }
  const PP_COLORS = { F: K.fwd, B: K.bwd, W: K.wgrad, FB: K.ok };

  function pipelineGrid(ctx, o = {}) {
    const x = o.x ?? 92, y = o.y ?? 88, w = o.w ?? 796;
    const stages = o.stages ?? 4, slots = o.slots ?? 16;
    const rowH = o.rowH ?? Math.min(46, Math.floor((o.h ?? 220) / stages) - 6);
    const gap = o.gap ?? 8, cellW = w / slots;
    const tCur = o.tCur ?? slots;

    // Track occupancy per stage to shade bubbles between earliest and latest active slot
    const occ = Array.from({ length: stages }, () => new Uint8Array(slots));
    let activeSlots = 0;
    for (const c of o.cells || []) {
      const d = c.dur ?? 1;
      for (let k = Math.floor(c.t); k < Math.min(slots, Math.ceil(c.t + d)); k++) {
        if (k >= 0 && c.stage >= 0 && c.stage < stages) occ[c.stage][k] = 1;
      }
      activeSlots += d;
    }

    for (let st = 0; st < stages; st++) {
      const ry = y + st * (rowH + gap);
      const sLbl = o.stageLabels ? o.stageLabels[st] : `GPU ${st}`;
      tx(ctx, sLbl, x - 12, ry + rowH / 2, { size: 13, color: K.GPU[st % K.GPU.length], align: 'right', bold: true });
      ctx.save();
      ctx.fillStyle = '#0d1017'; ctx.fillRect(x, ry, w, rowH);
      ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.strokeRect(x, ry, w, rowH);
      ctx.restore();

      // Bubble shading for idle slots up to tCur
      if (o.showBubbles !== false) {
        for (let t = 0; t < Math.min(slots, Math.ceil(tCur)); t++) {
          if (!occ[st][t]) {
            const bx = x + t * cellW, bw = Math.min(cellW, (tCur - t) * cellW);
            if (bw <= 1) continue;
            ctx.save();
            ctx.globalAlpha *= 0.14; ctx.fillStyle = K.bubble; ctx.fillRect(bx + 1, ry + 2, bw - 2, rowH - 4);
            ctx.globalAlpha = 0.35; ctx.strokeStyle = K.bubble; ctx.lineWidth = 0.9;
            ctx.beginPath(); ctx.moveTo(bx + 3, ry + rowH - 4); ctx.lineTo(bx + bw - 3, ry + 4); ctx.stroke();
            ctx.restore();
          }
        }
      }
    }

    // Active micro-batch cells
    for (const c of o.cells || []) {
      if (c.t >= tCur) continue;
      const dur = Math.min(c.dur ?? 1, tCur - c.t);
      const bx = x + c.t * cellW, bw = dur * cellW, ry = y + c.stage * (rowH + gap);
      const col = c.color || PP_COLORS[c.kind] || K.fwd;
      ctx.save();
      rrect(ctx, bx + 1.5, ry + 3, Math.max(2, bw - 3), rowH - 6, 4);
      ctx.globalAlpha *= c.fillAlpha ?? 0.32; ctx.fillStyle = col; ctx.fill();
      ctx.globalAlpha = 1; ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.stroke();
      ctx.restore();
      const lbl = c.label ?? (c.mb != null ? `${c.kind}${c.mb}` : c.kind);
      if (bw >= 18) {
        tx(ctx, lbl, bx + bw / 2, ry + rowH / 2 + 1, { size: bw < 28 ? 10 : 12, color: C.WHITE, font: 'mono', bold: true });
      }
    }

    // Slot tick labels & summary footer
    const footY = y + stages * (rowH + gap) + 10;
    const stepTick = slots > 20 ? 4 : slots > 12 ? 2 : 1;
    for (let t = 0; t <= slots; t += stepTick) {
      tx(ctx, String(t), x + t * cellW, footY, { size: 11, color: C.GREY_C, font: 'mono' });
    }
    const bubbleFrac = Math.max(0, 1 - activeSlots / (stages * slots));
    if (o.showSummary !== false) {
      const sy = footY + 24;
      const items = [
        ['Forward (F)', K.fwd], ['Backward (B)', K.bwd],
        ...(o.cells.some(c => c.kind === 'W') ? [['Weight grad (W)', K.wgrad]] : []),
        ...(o.cells.some(c => c.kind === 'FB') ? [['F+B overlap', K.ok]] : []),
        ['Bubble (idle)', K.bubble],
      ];
      let lx = x;
      items.forEach(([name, col]) => {
        ctx.save(); ctx.fillStyle = col; ctx.fillRect(lx, sy - 6, 12, 12); ctx.restore();
        const wid = tx(ctx, name, lx + 17, sy + 1, { size: 12, color: C.GREY_A, align: 'left' });
        lx += wid + 34;
      });
      const stat = o.badge || `bubble = ${(bubbleFrac * 100).toFixed(1)}%`;
      tx(ctx, stat, x + w, sy + 1, { size: 13, color: bubbleFrac > 0.25 ? K.bubble : K.ok, align: 'right', font: 'mono', bold: true });
    }
    return { footY, bubbleFrac };
  }

  // ------------------------------------------------------------------ 5. Ring Attention KV Circulation & Causal Mask
  // ringAttn: draws nGpus nodes around a circle; Q_i stays local while (K_j, V_j) packets travel clockwise.
  // o: { cx, cy, r, nGpus, step (integer 0..nGpus-1), u (0..1 packet transit fraction to next rank), showOnline }
  function ringAttn(ctx, o = {}) {
    const cx = o.cx ?? 290, cy = o.cy ?? 255, r = o.r ?? 138, nGpus = o.nGpus ?? 4;
    const step = ((o.step ?? 0) % nGpus + nGpus) % nGpus;
    const u = clamp(o.u ?? 0);
    const pts = Array.from({ length: nGpus }, (_, i) => {
      const ang = -Math.PI / 2 + (2 * Math.PI * i) / nGpus;
      return [cx + r * Math.cos(ang), cy + r * Math.sin(ang), ang];
    });

    // Ring communication arrows
    for (let i = 0; i < nGpus; i++) {
      const [x1, y1] = pts[i], [x2, y2] = pts[(i + 1) % nGpus];
      const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
      const pad = 42;
      bow(ctx, x1 + (dx / len) * pad, y1 + (dy / len) * pad,
        x2 - (dx / len) * pad, y2 - (dy / len) * pad, K.comm, { bend: -20, width: 2.1, head: 8 });
    }

    // GPU nodes with stationary Q_i and resident (K_j, V_j)
    const bw = 98, bh = 58;
    for (let i = 0; i < nGpus; i++) {
      const [px, py] = pts[i];
      const kvOwner = ((i - step) % nGpus + nGpus) % nGpus;
      box(ctx, px - bw / 2, py - bh / 2, bw, bh, `GPU ${i}`, K.GPU[i % K.GPU.length], {
        fillAlpha: 0.16, size: 12.5, bold: true,
        sub: `Q_{${i}} · K_{${kvOwner}},V_{${kvOwner}}`, subColor: C.WHITE, subFont: 'math', subSize: 12,
      });
      if (o.showOnline) {
        const done = Math.min(nGpus, step + 1);
        tx(ctx, `${done}/${nGpus} tiles`, px, py + bh / 2 + 13, { size: 11, color: K.act, font: 'mono' });
      }
    }

    // Animated KV packets in flight when u > 0
    if (u > 0.02 && u < 0.99) {
      for (let i = 0; i < nGpus; i++) {
        const [x1, y1] = pts[i], [x2, y2] = pts[(i + 1) % nGpus];
        const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
        const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
        const cpx = mx + (dy / len) * 20, cpy = my - (dx / len) * 20;
        const px = (1 - u) * (1 - u) * x1 + 2 * (1 - u) * u * cpx + u * u * x2;
        const py = (1 - u) * (1 - u) * y1 + 2 * (1 - u) * u * cpy + u * u * y2;
        const kvOwner = ((i - step) % nGpus + nGpus) % nGpus;
        box(ctx, px - 24, py - 12, 48, 24, `K_{${kvOwner}},V_{${kvOwner}}`, K.bwd, {
          fillAlpha: 0.35, size: 11, font: 'math', radius: 5, opaque: true,
        });
      }
    }

    tx(ctx, `Ring step ${step + 1} / ${nGpus}`, cx, cy - 8, { size: 13.5, color: K.hi, bold: true });
    tx(ctx, 'Q stationary, K/V circulate', cx, cy + 10, { size: 11.5, color: C.GREY_B });
  }

  // causalMask: draws N x N causal attention mask tiles coloured by owning GPU rank
  // o: { x, y, size, nTokens (e.g. 16), nGpus (e.g. 4), mode ('contiguous' | 'zigzag'), showBars (default true) }
  function causalMask(ctx, o = {}) {
    const x = o.x ?? 520, y = o.y ?? 92, size = o.size ?? 256;
    const nTokens = o.nTokens ?? 16, nGpus = o.nGpus ?? 4, mode = o.mode || 'contiguous';
    const cell = size / nTokens;

    // Map token index 0..nTokens-1 -> owning GPU rank
    const owner = idx => {
      if (mode === 'contiguous') return Math.min(nGpus - 1, Math.floor((idx * nGpus) / nTokens));
      // Zig-Zag / Striped symmetric pairing: chunk pairs (r, 2*nGpus - 1 - r)
      const chunk = Math.floor((idx * 2 * nGpus) / nTokens);
      return chunk < nGpus ? chunk : (2 * nGpus - 1 - chunk);
    };

    const counts = new Array(nGpus).fill(0);
    for (let r = 0; r < nTokens; r++) {
      const g = owner(r);
      const col = K.GPU[g % K.GPU.length];
      for (let c = 0; c < nTokens; c++) {
        const cx = x + c * cell, cy = y + r * cell;
        if (c <= r) {
          counts[g]++;
          ctx.save();
          ctx.globalAlpha *= 0.72; ctx.fillStyle = col; ctx.fillRect(cx + 0.6, cy + 0.6, cell - 1.2, cell - 1.2);
          ctx.restore();
        } else {
          ctx.save();
          ctx.fillStyle = '#11141c'; ctx.fillRect(cx + 0.6, cy + 0.6, cell - 1.2, cell - 1.2);
          ctx.restore();
        }
      }
    }
    ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.strokeRect(x, y, size, size); ctx.restore();
    tx(ctx, mode === 'zigzag' ? 'Zig-Zag Causal Mask (Balanced)' : 'Contiguous Causal Mask (Imbalanced)',
      x + size / 2, y - 14, { size: 13, color: mode === 'zigzag' ? K.ok : K.bubble, bold: true });
    tx(ctx, 'Key / Value token j', x + size / 2, y + size + 14, { size: 11.5, color: C.GREY_B });

    if (o.showBars !== false) {
      const bx = x + size + 24, bw = 110, maxC = Math.max(...counts, 1);
      tx(ctx, 'Active tiles / GPU', bx + bw / 2, y + 6, { size: 11.5, color: C.GREY_B });
      counts.forEach((cnt, g) => {
        const by = y + 26 + g * 34;
        const col = K.GPU[g % K.GPU.length];
        tx(ctx, `G${g}`, bx - 6, by + 9, { size: 11.5, color: col, align: 'right', font: 'mono', bold: true });
        ctx.save();
        ctx.fillStyle = '#141822'; ctx.fillRect(bx, by, bw, 18);
        ctx.globalAlpha *= 0.78; ctx.fillStyle = col; ctx.fillRect(bx, by, (cnt / maxC) * bw, 18);
        ctx.restore();
        tx(ctx, String(cnt), bx + bw + 8, by + 9, { size: 11.5, color: C.WHITE, align: 'left', font: 'mono' });
      });
    }
    return counts;
  }

  window.UspFig = {
    K, C, lerp, clamp, W, G, R, Bt,
    vec, seg, dot, bow, tx, tw, lines, wrap, rrect, panel, box, fade,
    layer, title, note, say, facts, axes, polyline,
    memBars, shardGrid, overlapTimeline, pipelineGrid, ringAttn, causalMask,
  };
})();
