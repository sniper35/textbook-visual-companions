/* Textbook visual companions — graphs. Load after scene.js.
 *
 * On a scene (canvas, animated):
 *   const A = Companion.axes(s, { x: 90, y: 60, w: 520, h: 300, xr: [0, 1000], yr: [0, 1.5],
 *                                 xticks: [0, 250, 500, 750, 1000], yticks: [0, 0.5, 1, 1.5], xlabel: 'steps', ylabel: 'reward' });
 *   t.fadeIn(A.frame);                               // axis lines, ticks and labels
 *   const c = A.curve(pts, { color: C.BLUE });       // pts = [[x, y], …] in data units, or a function of x
 *   t.to(c, { u: 1 }, { dur: 2 });                   // draw it left to right (set opacity first)
 *   const d = A.dot({ vx: 3, vy: 0.4, color: C.YELLOW });   t.to(d, { vx: 5 });   // data coordinates animate
 *   A.hline(1.54, { color: C.GREY_C, dash: [5, 5] })  A.vline(…)  A.area(pts, { color })  A.X(v)  A.Y(v)
 *
 *   Companion.bar(s, { x, y0, w, unit, v, color })   one bar from the baseline y0; `v` (data value) animates
 *   Companion.bell(s, { cx, Y, mean, sd, half, color })   a normal density drawn sideways around the line x = cx; mean and sd animate
 *   Companion.rng(seed)                              { u(), n(), int(k) }: a seeded generator, so a scene is the same every time
 *
 * In an interactive figure (SVG string):
 *   svg.innerHTML = Companion.chart({ W, H, xr, yr, xticks, yticks, xlabel, ylabel, xlog, series: [{ pts, color, label, labelAt }] });
 */
(function () {
  'use strict';
  const { C, drawRich } = Companion;

  function rng(seed) {
    let a = seed >>> 0, spare = null;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const n = () => {
      if (spare !== null) { const v = spare; spare = null; return v; }
      let x, y, r; do { x = 2 * u() - 1; y = 2 * u() - 1; r = x * x + y * y; } while (r >= 1 || r === 0);
      const f = Math.sqrt(-2 * Math.log(r) / r); spare = y * f; return x * f;
    };
    return { u, n, int: k => Math.floor(u() * k) };
  }

  const num = v => (Math.abs(v) >= 1000 ? Math.round(v).toLocaleString('en-US') : String(+v.toFixed(3)));

  function axes(s, o) {
    const [x0, x1] = o.xr, [y0, y1] = o.yr;
    const X = v => o.x + (v - x0) / (x1 - x0) * o.w, Y = v => o.y + o.h - (v - y0) / (y1 - y0) * o.h;
    const xf = o.xfmt || num, yf = o.yfmt || num, col = o.color || C.GREY_B, size = o.size || 13;
    const frame = s.custom(ctx => {
      ctx.lineWidth = 1; ctx.strokeStyle = '#1d2029';
      if (o.grid !== false) {
        for (const v of o.yticks || []) { ctx.beginPath(); ctx.moveTo(o.x, Y(v)); ctx.lineTo(o.x + o.w, Y(v)); ctx.stroke(); }
        if (o.gridx) for (const v of o.xticks || []) { ctx.beginPath(); ctx.moveTo(X(v), o.y); ctx.lineTo(X(v), o.y + o.h); ctx.stroke(); }
      }
      ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.beginPath();
      const ax = o.xaxis === 'zero' && y0 < 0 && y1 > 0 ? Y(0) : o.y + o.h;
      ctx.moveTo(o.x, o.y); ctx.lineTo(o.x, o.y + o.h); ctx.moveTo(o.x, ax); ctx.lineTo(o.x + o.w, ax); ctx.stroke();
      for (const v of o.xticks || []) {
        ctx.beginPath(); ctx.moveTo(X(v), ax); ctx.lineTo(X(v), ax + 5); ctx.stroke();
        drawRich(ctx, xf(v), X(v), o.y + o.h + 17, { size, font: 'sans', color: col, align: 'center' });
      }
      for (const v of o.yticks || []) {
        ctx.beginPath(); ctx.moveTo(o.x - 5, Y(v)); ctx.lineTo(o.x, Y(v)); ctx.stroke();
        drawRich(ctx, yf(v), o.x - 10, Y(v), { size, font: 'sans', color: col, align: 'right' });
      }
      if (o.xlabel) drawRich(ctx, o.xlabel, o.x + o.w / 2, o.y + o.h + 40, { size: size + 1, font: 'sans', color: col, align: 'center' });
      if (o.ylabel) {
        ctx.save(); ctx.translate(o.x - (o.ylabelGap || 48), o.y + o.h / 2); ctx.rotate(-Math.PI / 2);
        drawRich(ctx, o.ylabel, 0, 0, { size: size + 1, font: 'sans', color: col, align: 'center' }); ctx.restore();
      }
    }, { opacity: 0 });

    const sample = (pts, n) => {
      if (typeof pts !== 'function') return pts;
      const out = []; for (let i = 0; i <= n; i++) { const x = x0 + (x1 - x0) * i / n; out.push([x, pts(x)]); }
      return out;
    };
    // A polyline drawn up to the fraction `u` of its x-extent.
    function curve(pts, p = {}) {
      const P = sample(pts, p.n || 200);
      return s.custom((ctx, q) => {
        if (q.u <= 0 || P.length < 2) return;
        const xa = P[0][0], xb = P[P.length - 1][0], lim = xa + (xb - xa) * Math.min(1, q.u);
        ctx.save(); ctx.beginPath(); ctx.rect(o.x - 2, o.y - 4, o.w + 4, o.h + 8); ctx.clip();
        ctx.strokeStyle = q.color; ctx.lineWidth = p.width || 2.5; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
        ctx.setLineDash(p.dash || []); ctx.beginPath();
        let last = null;
        for (let i = 0; i < P.length; i++) {
          let [px, py] = P[i];
          if (px > lim) {                                   // stop exactly at the limit, between two samples
            if (last) { const f = (lim - last[0]) / (px - last[0]); ctx.lineTo(X(lim), Y(last[1] + (py - last[1]) * f)); }
            break;
          }
          if (i) ctx.lineTo(X(px), Y(py)); else ctx.moveTo(X(px), Y(py));
          last = [px, py];
        }
        ctx.stroke(); ctx.restore();
      }, { u: p.u ?? 0, opacity: p.opacity ?? 0, color: p.color || C.BLUE });
    }
    function area(pts, p = {}) {
      const P = sample(pts, p.n || 200), base = p.base ?? Math.max(y0, 0);
      return s.custom((ctx, q) => {
        ctx.fillStyle = q.color; ctx.globalAlpha *= p.alpha ?? 0.3; ctx.beginPath(); ctx.moveTo(X(P[0][0]), Y(base));
        for (const [px, py] of P) ctx.lineTo(X(px), Y(py));
        ctx.lineTo(X(P[P.length - 1][0]), Y(base)); ctx.closePath(); ctx.fill();
      }, { opacity: 0, color: p.color || C.BLUE });
    }
    function dot(p = {}) {
      return s.custom((ctx, q) => {
        ctx.fillStyle = q.color; ctx.beginPath(); ctx.arc(X(q.vx), Y(q.vy), q.r, 0, 2 * Math.PI); ctx.fill();
        if (p.ring) { ctx.strokeStyle = p.ring; ctx.lineWidth = 2; ctx.stroke(); }
      }, { vx: p.vx ?? x0, vy: p.vy ?? y0, r: p.r ?? 6, opacity: p.opacity ?? 0, color: p.color || C.YELLOW });
    }
    const rule = horizontal => (v, p = {}) => s.custom((ctx, q) => {
      ctx.strokeStyle = q.color; ctx.lineWidth = p.width || 1.5; ctx.setLineDash(p.dash || []); ctx.beginPath();
      if (horizontal) { ctx.moveTo(o.x, Y(q.v)); ctx.lineTo(o.x + o.w, Y(q.v)); } else { ctx.moveTo(X(q.v), o.y); ctx.lineTo(X(q.v), o.y + o.h); }
      ctx.stroke(); ctx.setLineDash([]);
      if (p.label) {
        if (horizontal) drawRich(ctx, p.label, p.labelX ?? o.x + o.w - 4, Y(q.v) - 11, { size: 13, font: 'sans', color: q.color, align: p.labelX != null ? 'left' : 'right' });
        else drawRich(ctx, p.label, X(q.v) + 6, p.labelY ?? o.y + 10, { size: 13, font: 'sans', color: q.color });
      }
    }, { v, opacity: p.opacity ?? 0, color: p.color || C.GREY_C });
    return { X, Y, frame, curve, area, dot, hline: rule(true), vline: rule(false), o };
  }

  // One bar growing from the baseline y0 (stage units); `v` is its value in data units, `unit` stage units per 1.
  // Negative values hang below the baseline. `hl` (0..1) brightens the fill. `gain` rescales the drawn height (animate it to zoom the axis).
  function bar(s, o) {
    return s.custom((ctx, p) => {
      const h = p.v * o.unit * p.gain, top = Math.min(o.y0, o.y0 - h);
      ctx.globalAlpha *= 0.25 + 0.75 * p.hl; ctx.fillStyle = p.color; ctx.fillRect(o.x, top, o.w, Math.abs(h));
      ctx.globalAlpha /= 0.25 + 0.75 * p.hl; ctx.strokeStyle = p.color; ctx.lineWidth = 1.5; ctx.strokeRect(o.x, top, o.w, Math.abs(h) || 0.01);
      if (o.label) drawRich(ctx, o.label(p.v), o.x + o.w / 2, (h >= 0 ? top - 12 : top + Math.abs(h) + 12), { size: o.size || 13, font: 'sans', color: p.color, align: 'center' });
    }, { v: o.v || 0, gain: 1, hl: o.hl ?? 0.4, opacity: o.opacity ?? 0, color: o.color || C.BLUE });
  }

  // A normal density drawn sideways about the vertical line x = cx (as in the book's Fig. 2.1).
  // Y maps a value to stage units. `mean` and `sd` animate. `half` is the half-width of the peak in stage units
  // when sd = sd0 (default 1); a narrower density is drawn taller, up to `maxHalf`. `span` is how many sd to draw.
  function bell(s, o) {
    return s.custom((ctx, p) => {
      const n = 48, span = o.span || 3, peak = Math.min(o.maxHalf || 1e9, o.half * (o.sd0 || 1) / p.sd);
      ctx.beginPath();
      for (let i = 0; i <= n; i++) { const z = -span + 2 * span * i / n, w = peak * Math.exp(-z * z / 2); const y = o.Y(p.mean + z * p.sd); if (i) ctx.lineTo(o.cx + w, y); else ctx.moveTo(o.cx + w, y); }
      for (let i = n; i >= 0; i--) { const z = -span + 2 * span * i / n, w = peak * Math.exp(-z * z / 2); ctx.lineTo(o.cx - w, o.Y(p.mean + z * p.sd)); }
      ctx.closePath(); ctx.fillStyle = p.color; const a = ctx.globalAlpha; ctx.globalAlpha = a * p.fill; ctx.fill(); ctx.globalAlpha = a;
      ctx.strokeStyle = p.color; ctx.lineWidth = 1.2; ctx.stroke();
      if (p.tick > 0) { ctx.globalAlpha *= p.tick; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(o.cx - peak, o.Y(p.mean)); ctx.lineTo(o.cx + peak, o.Y(p.mean)); ctx.stroke(); }
    }, { mean: o.mean || 0, sd: o.sd || 1, fill: o.fill ?? 0.28, tick: o.tick ?? 1, opacity: o.opacity ?? 0, color: o.color || C.GREY_C });
  }

  // ---- SVG line chart for interactive figures ----------------------------------------------------
  function chart(o) {
    const W = o.W || 660, H = o.H || 380, L = o.L ?? 62, R = o.R ?? 18, T = o.T ?? 16, B = o.B ?? 48;
    const lg = v => (o.xlog ? Math.log2(v) : v);
    const sx = v => L + (lg(v) - lg(o.xr[0])) / (lg(o.xr[1]) - lg(o.xr[0])) * (W - L - R);
    const sy = v => H - B - (v - o.yr[0]) / (o.yr[1] - o.yr[0]) * (H - T - B);
    const xf = o.xfmt || num, yf = o.yfmt || num;
    let g = '';
    for (const v of o.xticks || []) g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${H - B}" stroke="#1d2029"/><text x="${sx(v)}" y="${H - B + 18}" text-anchor="middle">${xf(v)}</text>`;
    for (const v of o.yticks || []) g += `<line x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}" stroke="#1d2029"/><text x="${L - 8}" y="${sy(v) + 4}" text-anchor="end">${yf(v)}</text>`;
    if (o.xlabel) g += `<text x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle">${o.xlabel}</text>`;
    if (o.ylabel) g += `<text transform="translate(15 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${o.ylabel}</text>`;
    for (const h of o.hlines || []) g += `<line x1="${L}" x2="${W - R}" y1="${sy(h.y)}" y2="${sy(h.y)}" stroke="${h.color || '#888'}" stroke-dasharray="5 5"/>` +
      (h.label ? `<text x="${h.left ? L + 6 : W - R - 4}" y="${sy(h.y) - 6}" text-anchor="${h.left ? 'start' : 'end'}" style="fill:${h.color || '#bbb'}">${h.label}</text>` : '');
    for (const v of o.vlines || []) g += `<line x1="${sx(v.x)}" x2="${sx(v.x)}" y1="${T}" y2="${H - B}" stroke="${v.color || '#F4D345'}" stroke-dasharray="4 4"/>` +
      (v.label ? `<text x="${sx(v.x) + 5}" y="${T + 12}" style="fill:${v.color || '#F4D345'}">${v.label}</text>` : '');
    const clip = 'c' + Math.random().toString(36).slice(2, 8);
    g += `<clipPath id="${clip}"><rect x="${L}" y="${T - 2}" width="${W - L - R}" height="${H - T - B + 4}"/></clipPath>`;
    for (const s of o.series || []) {
      const P = s.pts || s.t.map((t, i) => [t, s.y[i]]);
      if (!P.length) continue;
      const d = P.map(([x, y], i) => `${i ? 'L' : 'M'}${sx(x).toFixed(1)} ${sy(y).toFixed(1)}`).join('');
      g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2.2}" stroke-linejoin="round" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''} clip-path="url(#${clip})" opacity="${s.opacity ?? 1}"/>`;
      if (s.points) for (const [x, y] of P) g += `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="3.5" fill="${s.color}"/>`;
      if (s.label) {
        const at = s.labelAt || P[P.length - 1];
        g += `<text x="${sx(at[0]) + (s.dx ?? 0)}" y="${sy(at[1]) + (s.dy ?? -8)}" text-anchor="${s.anchor || 'end'}" style="fill:${s.color};font-weight:600">${s.label}</text>`;
      }
    }
    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.aria || 'Chart'}">${g}</svg>`;
  }

  Object.assign(Companion, { rng, axes, bar, bell, chart });
})();
