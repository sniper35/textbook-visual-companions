/* Textbook visual companions — scene engine (from the PMPP companion; global is `Companion`).
 *
 * A scene is a deterministic timeline: every object's properties are a pure function of
 * time, so the same code path serves play, step, scrub and the still "poster" frame.
 *
 *   const s = new Companion.Scene('#fig-id', { code: { title, lines: [['19', 'Mds[ty][tx] = …'], …] } });
 *   const M = s.grid({ x: 40, y: 290, rows: 4, cols: 4, text: (r, c) => `M_{${r},${c}}` });
 *   s.step('Caption shown under the stage.', { hl: ['19'] }, t => {
 *     t.fadeIn(M.all, { lag: 0.02 });   // calls at the same cursor run in parallel
 *     t.then(0.2);                      // move the cursor to the end of everything so far
 *     t.indicate(M.cell(0, 0));
 *   });
 *   s.done();
 *
 * Code mapping, finer than whole lines. Give the code panel a map of variable colours,
 *   code: { title, lines, vars: { Row: C.PINK, ph: C.YELLOW } }
 * and inside a step call
 *   t.tok(['Row', 'ph'])            light those names on the highlighted lines, in their colours
 *   t.watch({ Row: 2, ph: 1 })      show live values under the code
 *   t.trace(html)                   show a worked line; s.v('Row') and s.v('Row', 2) colour a name or a value
 *   t.mark()                        a stopping point inside a step: Next and Back stop here too
 * Draw the same variable in the same colour on the stage so code and picture read as one thing.
 */
(function (root) {
  'use strict';

  // The typefaces, before the page's own scripts run: those place words by widths that they measure at once.
  const here = root.document && document.currentScript;
  if (here && here.src && document.readyState === 'loading') document.write('<script src="' + new URL('fonts.js', here.src).href + '"><\/script>');

  const RATES = [0.5, 1, 1.5, 2, 3, 4];   // playback speeds offered by every scene

  // 3Blue1Brown / manim palette.
  const C = {
    BG: '#000000', WHITE: '#FFFFFF', GREY_A: '#DDDDDD', GREY_B: '#BBBBBB', GREY_C: '#888888',
    GREY_D: '#444444', GREY_E: '#222222',
    BLUE: '#58C4DD', BLUE_D: '#29ABCA', BLUE_E: '#1C758A',
    TEAL: '#5CD0B3', TEAL_E: '#49A88F',
    GREEN: '#83C167', GREEN_E: '#699C52',
    YELLOW: '#FFFF00', YELLOW_D: '#F4D345',
    GOLD: '#F0AC5F', GOLD_E: '#C78D46',
    RED: '#FC6255', RED_E: '#CF5044',
    MAROON: '#C55F73', MAROON_A: '#ECABC1', PURPLE: '#9A72AC', PURPLE_A: '#CAA3E8', PINK: '#D147BD', ORANGE: '#FF862F',
  };

  const FONT = {
    serif: "'STIX Two Text','Latin Modern Roman','CMU Serif',Georgia,'Times New Roman',serif",
    mono: "'JetBrains Mono',ui-monospace,'SF Mono',Menlo,Consolas,monospace",
    sans: "'Inter',system-ui,-apple-system,'Segoe UI',sans-serif",
  };

  const EASE = {
    smooth: u => u * u * u * (u * (6 * u - 15) + 10),
    linear: u => u,
    out: u => 1 - Math.pow(1 - u, 3),
    in: u => u * u * u,
  };

  const isColor = v => typeof v === 'string' && /^#[0-9a-f]{6}$/i.test(v);
  const hex = v => [1, 3, 5].map(i => parseInt(v.slice(i, i + 2), 16));
  function lerp(a, b, u) {
    if (typeof a === 'number' && typeof b === 'number') return a + (b - a) * u;
    if (isColor(a) && isColor(b)) {
      const x = hex(a), y = hex(b);
      return '#' + x.map((v, i) => Math.round(v + (y[i] - v) * u).toString(16).padStart(2, '0')).join('');
    }
    return u < 0.5 ? a : b;
  }
  const flat = o => (Array.isArray(o) ? o.flat(Infinity) : [o]).filter(Boolean);
  const esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

  // ---- rich text on canvas: "M_{0,1}" subscripts, "x^{2}" superscripts, math italics ----
  // Braces nest ("e^{it_{k}}"): each level shrinks by 0.66 and shifts from its parent's baseline. A segment
  // carries its scale and its vertical offset, both in units of the base size.
  function parseRich(str, scale = 1, dy = 0) {
    const out = []; let buf = '', i = 0;
    const push = () => { if (buf) { out.push({ s: buf, scale, dy }); buf = ''; } };
    while (i < str.length) {
      const ch = str[i];
      if ((ch === '_' || ch === '^') && str[i + 1] === '{') {
        let j = i + 2, depth = 1;
        for (; j < str.length; j++) { if (str[j] === '{') depth++; else if (str[j] === '}' && --depth === 0) break; }
        if (j < str.length) {
          push();
          out.push(...parseRich(str.slice(i + 2, j), scale * 0.66, dy + (ch === '_' ? 0.24 : -0.36) * scale));
          i = j + 1; continue;
        }
      }
      buf += ch; i++;
    }
    push();
    return out;
  }
  // A letter keeps its combining accents (x̂, S̃, ā) in its own run, so the font places them over it.
  const LETTERS = /(?:[A-Za-z\u0370-\u03ff][\u0300-\u036f]*)+|[^A-Za-z\u0370-\u03ff]+/g;
  // Inter (the sans face) offsets combining marks to the right of their letter, so in sans text a letter
  // that still carries one after NFC (C̃, x̂) is drawn upright in the serif face, which places it correctly.
  const ACCENTED = /([A-Za-z\u0370-\u03ff][\u0300-\u036f]+)/;
  function richRuns(ctx, str, o) {
    const size = o.size || 20, kind = o.font || 'math';
    const family = kind === 'mono' ? FONT.mono : kind === 'sans' ? FONT.sans : FONT.serif;
    const runs = []; let w = 0;
    // Mono text also shows code: only a closed "_{…}" or "^{…}" is markup, and the rest keeps its exact characters.
    const segs = parseRich(kind === 'mono' ? String(str) : String(str).normalize('NFC'));
    for (const r of segs) {
      const sz = size * r.scale, dy = size * r.dy;
      const parts = kind === 'math' ? (r.s.match(LETTERS) || []) : kind === 'sans' ? r.s.split(ACCENTED).filter(Boolean) : [r.s];
      for (const p of parts) {
        const italic = kind === 'math' && /[A-Za-z\u0370-\u03ff]/.test(p[0]);
        const fam = kind === 'sans' && /[\u0300-\u036f]/.test(p) ? FONT.serif : family;
        const f = `${italic ? 'italic ' : ''}${o.bold ? '600 ' : ''}${sz}px ${fam}`;
        ctx.font = f;
        const pw = ctx.measureText(p).width;
        runs.push({ s: p, f, dy, w: pw }); w += pw;
      }
    }
    return { runs, w };
  }
  function drawRich(ctx, str, x, y, o) {
    if (str === '' || str == null) return 0;
    const { runs, w } = richRuns(ctx, str, o);
    let cx = o.align === 'center' ? x - w / 2 : o.align === 'right' ? x - w : x;
    if (ctx._stage) { const [dx, dy] = intoStage(ctx, cx, y, w, (o.size || 20) * 0.36); cx += dx; y += dy; }
    const alpha = ctx.globalAlpha;
    if (pass && pass.ctx === ctx) {
      const own = pass.next++;
      if (pass.labels) pass.labels.push(labelBox(ctx, String(str), cx, y, w, o.size || 20));
      else if (pass.share.has(own)) ctx.globalAlpha = alpha * pass.share.get(own);
    }
    ctx.fillStyle = o.color || C.WHITE;
    ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    for (const r of runs) { ctx.font = r.f; ctx.fillText(r.s, cx, y + r.dy); cx += r.w; }
    ctx.globalAlpha = alpha;
    return w;
  }

  // How far a label must move so that the edge of the stage does not cut it. Only a small cut is mended: a longer move could put the label
  // over its neighbours, so a label that sticks out further stays cut, and the gate reports it. Labels outside the stage or turned stay too.
  const NUDGE = 12;
  function intoStage(ctx, x, y, w, half) {
    const m = ctx.getTransform(), [W, H] = ctx._stage, k = ctx.canvas.width / W;
    if (Math.abs(m.b) + Math.abs(m.c) > 1e-6 || !(m.a > 0 && m.d > 0)) return [0, 0];
    const move = (lo, hi, max) => (hi <= 0 || lo >= max || hi - lo > max || hi > max + NUDGE || lo < -NUDGE ? 0 : hi > max ? max - hi : lo < 0 ? -lo : 0);
    const x0 = (m.a * x + m.e) / k, y0 = (m.d * (y - half) + m.f) / k;
    return [move(x0, x0 + w * m.a / k, W) * k / m.a, move(y0, y0 + 2 * half * m.d / k, H) * k / m.d];
  }

  // Two labels that change places (one fading out, the other in, on one spot) are unreadable half-way. While a scene
  // moves, render() first draws the frame and notes every label; if two half-faded ones cover each other, one coming
  // and one going (the frame a moment later tells), it draws the frame again with each label at the amount by which it
  // is ahead of the other, so the old one is gone before the new one comes in. At rest nothing changes.
  let pass = null;
  function labelBox(ctx, s, x, y, w, size) {
    const m = ctx.getTransform(), X = [], Y = [];
    for (const [u, v] of [[x, y - size * 0.36], [x + w, y - size * 0.36], [x, y + size * 0.36], [x + w, y + size * 0.36]]) { X.push(m.a * u + m.c * v + m.e); Y.push(m.b * u + m.d * v + m.f); }
    const turned = Math.abs(m.b) + Math.abs(m.c) > 1e-6;            // its upright box is far larger than its ink: leave it out
    return { s, ob: pass.ob, k: pass.k++, a: turned ? 1 : nativeAlpha(ctx), x0: Math.min(...X), x1: Math.max(...X), y0: Math.min(...Y), y1: Math.max(...Y) };
  }
  function crossfades(labels, later) {
    let soon = null;
    const trend = i => { soon = soon || later(); return Math.sign(match(labels[i]) - labels[i].a); };
    // The strength of the same label a moment later: of the same object, with the same text (one may have come or gone before it), else at the same
    // place in the order (a counter, whose text changes while it fades).
    const far = (p, q) => Math.abs(p.x0 - q.x0) + Math.abs(p.y0 - q.y0);
    const match = p => {
      const own = soon.filter(r => r.ob === p.ob);
      return (own.find(r => r.k === p.k && r.s === p.s) || own.filter(r => r.s === p.s).sort((r, t) => far(p, r) - far(p, t))[0] || own.find(r => r.k === p.k) || { a: 0 }).a;
    };
    const share = new Map(), partial = labels.map((q, i) => [q, i]).filter(([q]) => q.a > 0.003 && q.a < 0.997);
    for (let i = 0; i < partial.length; i++) for (let j = i + 1; j < partial.length; j++) {
      const [p, pi] = partial[i], [q, qi] = partial[j];
      const w = Math.min(p.x1, q.x1) - Math.max(p.x0, q.x0), h = Math.min(p.y1, q.y1) - Math.max(p.y0, q.y0);
      if (w <= 0 || h <= 0 || w * h < 0.1 * Math.min((p.x1 - p.x0) * (p.y1 - p.y0), (q.x1 - q.x0) * (q.y1 - q.y0))) continue;
      if (p.s === q.s && Math.abs(p.x0 - q.x0) < 2 && Math.abs(p.y0 - q.y0) < 2) continue;   // one label that stays
      if (trend(pi) * trend(qi) >= 0) continue;                                                // both come, both go, or one rests
      const k = Math.min(1, (1 - p.a) / 0.1, (1 - q.a) / 0.1);                                // nothing jumps when a label is almost full
      share.set(pi, Math.min(share.get(pi) ?? 1, Math.max(0, 1 - k * q.a / p.a)));
      share.set(qi, Math.min(share.get(qi) ?? 1, Math.max(0, 1 - k * p.a / q.a)));
    }
    return share;
  }

  // Fading belongs to the engine. Inside a drawing ctx.globalAlpha and p.opacity are the values at rest, and the engine takes its share
  // while the object fades in or out, so `ctx.globalAlpha = 0.4` cannot make a drawing pop out while its object is still faint.
  const ALPHA = root.CanvasRenderingContext2D && Object.getOwnPropertyDescriptor(root.CanvasRenderingContext2D.prototype, 'globalAlpha');
  const nativeAlpha = ctx => (ALPHA ? ALPHA.get.call(ctx) : ctx.globalAlpha);
  function ownAlpha(ctx) {
    if (!ALPHA) return;
    ctx._base = 1;
    Object.defineProperty(ctx, 'globalAlpha', {
      configurable: true,
      get() { const a = ALPHA.get.call(this); return this._base === 1 ? a : a / this._base; },
      set(v) { ALPHA.set.call(this, v > 1 && v < 1.0001 ? this._base : v <= 1 ? v * this._base : v); },   // x *= 0.3 ... x /= 0.3 may end a hair above 1; the browser ignores NaN and more than 1
    });
  }

  // ---- drawable objects ----
  const DEFAULTS = {
    cell: { x: 0, y: 0, w: 44, h: 44, fill: '#000000', fillOpacity: 0, stroke: C.WHITE, strokeOpacity: 1,
      lineWidth: 1.5, radius: 0, text: '', textColor: C.WHITE, textSize: 17, font: 'math', bold: false,
      opacity: 1, scale: 1, dash: null },
    text: { x: 0, y: 0, text: '', size: 20, color: C.WHITE, font: 'math', align: 'left', bold: false,
      opacity: 1, scale: 1, num: null },
    line: { x1: 0, y1: 0, x2: 0, y2: 0, color: C.WHITE, width: 2, opacity: 1, progress: 1, head: false,
      headSize: 9, dash: null },
    custom: { opacity: 1, u: 0 },
  };

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    if (!r) { ctx.rect(x, y, w, h); return; }
    r = Math.min(r, w / 2, h / 2);
    ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }

  const DRAW = {
    cell(ctx, p) {
      const a = ctx.globalAlpha, cx = p.x + p.w / 2, cy = p.y + p.h / 2;
      if (p.scale !== 1) { ctx.translate(cx, cy); ctx.scale(p.scale, p.scale); ctx.translate(-cx, -cy); }
      roundRect(ctx, p.x, p.y, p.w, p.h, p.radius);
      if (p.fill && p.fillOpacity > 0) { ctx.globalAlpha = a * p.fillOpacity; ctx.fillStyle = p.fill; ctx.fill(); }
      if (p.stroke && p.lineWidth > 0 && p.strokeOpacity > 0) {
        ctx.globalAlpha = a * p.strokeOpacity; ctx.strokeStyle = p.stroke; ctx.lineWidth = p.lineWidth;
        ctx.setLineDash(p.dash || []); ctx.stroke(); ctx.setLineDash([]);
      }
      ctx.globalAlpha = a;
      drawRich(ctx, p.text, cx, cy + 1, { size: p.textSize, color: p.textColor, font: p.font, bold: p.bold, align: 'center' });
    },
    text(ctx, p, ob) {
      const str = p.num != null ? (ob.fmt ? ob.fmt(p.num) : String(Math.round(p.num))) : p.text;
      if (p.scale !== 1) { ctx.translate(p.x, p.y); ctx.scale(p.scale, p.scale); ctx.translate(-p.x, -p.y); }
      drawRich(ctx, str, p.x, p.y, { size: p.size, color: p.color, font: p.font, bold: p.bold, align: p.align });
    },
    line(ctx, p) {
      if (p.progress <= 0) return;
      const x2 = p.x1 + (p.x2 - p.x1) * p.progress, y2 = p.y1 + (p.y2 - p.y1) * p.progress;
      ctx.strokeStyle = p.color; ctx.fillStyle = p.color; ctx.lineWidth = p.width; ctx.lineCap = 'round';
      ctx.setLineDash(p.dash || []);
      const ang = Math.atan2(p.y2 - p.y1, p.x2 - p.x1), hs = p.head ? p.headSize : 0;
      ctx.beginPath(); ctx.moveTo(p.x1, p.y1);
      ctx.lineTo(x2 - Math.cos(ang) * hs * 0.8, y2 - Math.sin(ang) * hs * 0.8); ctx.stroke(); ctx.setLineDash([]);
      if (p.head) {
        ctx.beginPath(); ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - hs * Math.cos(ang - 0.42), y2 - hs * Math.sin(ang - 0.42));
        ctx.lineTo(x2 - hs * Math.cos(ang + 0.42), y2 - hs * Math.sin(ang + 0.42));
        ctx.closePath(); ctx.fill();
      }
    },
    custom(ctx, p, ob, scene) { ob.drawFn(ctx, p, scene); },
  };

  class Obj {
    constructor(type, props) {
      this.type = type; this.z = 0;
      this.p0 = Object.assign({}, DEFAULTS[type], props);
      this.cur = Object.assign({}, this.p0);
      this.tracks = {};
    }
  }

  class Grid {
    constructor(scene, o) {
      const cw = o.cw || 44, ch = o.ch || cw, gap = o.gap || 0;
      this.x = o.x; this.y = o.y; this.rows = o.rows; this.cols = o.cols; this.cw = cw; this.ch = ch; this.gap = gap;
      this.cells = [];
      const skip = new Set(['x', 'y', 'rows', 'cols', 'cw', 'ch', 'gap', 'text', 'each']);
      const base = {}; for (const k in o) if (!skip.has(k)) base[k] = o[k];
      for (let r = 0; r < o.rows; r++) {
        const row = [];
        for (let c = 0; c < o.cols; c++) {
          const extra = o.each ? o.each(r, c) : null;
          row.push(scene.cell(Object.assign({ x: o.x + c * (cw + gap), y: o.y + r * (ch + gap), w: cw, h: ch,
            text: o.text ? o.text(r, c) : '' }, base, extra)));
        }
        this.cells.push(row);
      }
    }
    get all() { return this.cells.flat(); }
    cell(r, c) { return this.cells[r][c]; }
    row(r) { return this.cells[r].slice(); }
    col(c) { return this.cells.map(row => row[c]); }
    block(r0, c0, h, w) { const out = []; for (let r = r0; r < r0 + h; r++) for (let c = c0; c < c0 + w; c++) out.push(this.cells[r][c]); return out; }
    box(r0 = 0, c0 = 0, h = this.rows, w = this.cols) {
      return { x: this.x + c0 * (this.cw + this.gap), y: this.y + r0 * (this.ch + this.gap),
        w: w * this.cw + (w - 1) * this.gap, h: h * this.ch + (h - 1) * this.gap };
    }
    get right() { return this.x + this.cols * (this.cw + this.gap) - this.gap; }
    get bottom() { return this.y + this.rows * (this.ch + this.gap) - this.gap; }
  }

  // ---- step builder: a cursor on the scene timeline ----
  class Tl {
    constructor(scene, t0) { this.s = scene; this.t = t0; this.end = t0; this.marks = []; this.afterMark = false; }
    _each(objs, o, fn) {
      const lag = o.lag || 0, delay = o.delay || 0;
      const list = flat(objs);
      if (list.length) this.afterMark = true;
      list.forEach((ob, i) => { this.end = Math.max(this.end, fn(ob, this.t + delay + i * lag)); });
      return this;
    }
    to(objs, props, o = {}) {
      const dur = o.dur ?? 0.7, ease = EASE[o.ease || 'smooth'];
      return this._each(objs, o, (ob, a) => {
        for (const k in props) this.s._track(ob, k, a, a + dur, typeof props[k] === 'function' ? props[k](ob) : props[k], ease);
        return a + dur;
      });
    }
    set(objs, props, o = {}) { return this.to(objs, props, Object.assign({}, o, { dur: 0 })); }
    fadeIn(objs, o = {}) { return this.to(objs, { opacity: o.to ?? 1 }, Object.assign({ dur: 0.5 }, o)); }
    fadeOut(objs, o = {}) { return this.to(objs, { opacity: 0 }, Object.assign({ dur: 0.4 }, o)); }
    pulse(objs, props, o = {}) {
      const dur = o.dur ?? 0.7;
      return this._each(objs, o, (ob, a) => {
        for (const k in props) this.s._track(ob, k, a, a + dur, ob.cur[k], EASE.linear, props[k]);
        return a + dur;
      });
    }
    indicate(objs, o = {}) {
      const color = o.color || C.YELLOW, scale = o.scale ?? 1.18;
      return this._each(objs, o, (ob, a) => {
        const props = ob.type === 'cell' ? { scale, stroke: color, textColor: color } : ob.type === 'text' ? { scale, color } : {};
        const dur = o.dur ?? 0.7;
        for (const k in props) this.s._track(ob, k, a, a + dur, ob.cur[k], EASE.linear, props[k]);
        return a + dur;
      });
    }
    // A copy of each source cell travels to the matching destination cell, which then takes its text.
    fly(srcs, dsts, o = {}) {
      const S = flat(srcs), D = flat(dsts), dur = o.dur ?? 0.9, lag = o.lag || 0, delay = o.delay || 0;
      if (S.length) this.afterMark = true;
      S.forEach((src, i) => {
        const dst = D[i], a = this.t + delay + i * lag, b = a + dur;
        const ghost = this.s.cell(Object.assign({}, src.cur, { opacity: 0 }, o.ghost || {}));
        ghost.z = 5;
        this.s._track(ghost, 'opacity', a, a, 1, EASE.linear);
        for (const k of ['x', 'y', 'w', 'h', 'textSize']) this.s._track(ghost, k, a, b, dst.cur[k], EASE.smooth);
        this.s._track(ghost, 'opacity', b, b, 0, EASE.linear);
        const land = Object.assign({ text: src.cur.text }, o.set || {});
        for (const k in land) this.s._track(dst, k, b, b, typeof land[k] === 'function' ? land[k](src, dst, i) : land[k], EASE.linear);
        this.end = Math.max(this.end, b);
      });
      return this;
    }
    count(obj, to, o = {}) { return this.to(obj, { num: to }, Object.assign({ dur: 0.6 }, o)); }
    draw(objs, o = {}) { return this.to(objs, { progress: 1 }, Object.assign({ dur: 0.6 }, o)); }
    hl(lines) { this.afterMark = true; this.s._hl.push({ t: this.t, lines: [].concat(lines || []).map(String) }); return this; }
    tok(names) { this.afterMark = true; this.s._tok.push({ t: this.t, v: [].concat(names || []) }); return this; }
    watch(values) { this.afterMark = true; this.s._watch.push({ t: this.t, v: values || null }); return this; }
    trace(html) { this.afterMark = true; this.s._trace.push({ t: this.t, v: html || '' }); return this; }
    // A stopping point inside a step, followed by a short beat when playing straight through.
    mark(gap = 0.4) { this.then(); this.marks.push(this.t); this.afterMark = false; this.t += gap; this.end = this.t; return this; }
    then(gap = 0) { this.t = this.end + gap; this.end = this.t; return this; }
    wait(d) { return this.then(d); }
  }

  const CUDA_WORDS = '__global__|__shared__|__syncthreads|__device__|__constant__|__host__|threadIdx|blockIdx|blockDim|gridDim';
  const C_WORDS = 'int|float|unsigned|void|char|const|for|if|else|return|extern|size_t|dim3|double|bool|while';
  const PY_WORDS = 'def|for|in|if|elif|else|while|return|import|from|as|and|or|not|True|False|None|lambda|with|loop|forever|repeat|until|initialize';
  // vars: names that get their own <span class="var"> so a scene can light them one at a time.
  // lang: 'c' (default; C and CUDA words, // comments) or 'py' (Python and pseudocode words, # comments).
  function makeHighlighter(vars, lang) {
    const names = (vars || []).slice().sort((x, y) => y.length - x.length);
    // Unicode-aware lookarounds so Greek identifiers (ε, α, M.γs) match whole without partial token splits.
    const NB_L = '(?<![\\p{L}\\p{N}_.])', NB_R = '(?![\\p{L}\\p{N}_])', WB_L = '(?<![\\p{L}\\p{N}_])';
    const v = names.length ? `${NB_L}(${names.map(n => n.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})${NB_R}` : '(\\b\\B)';
    const py = lang === 'py';
    const re = new RegExp(`(${py ? '#' : '\\/\\/'}.*$)|(#define|#include)|${v}|${WB_L}(${py ? '\\b\\B' : CUDA_WORDS})${NB_R}|${WB_L}(${py ? PY_WORDS : C_WORDS})${NB_R}|${WB_L}(\\d+(?:\\.\\d+)?f?)${NB_R}`, 'gu');
    return line => esc(line).replace(re, (m, com, pre, vr, cuda, kw, num) =>
      com ? `<span class="tok-com">${com}</span>` : pre && !py ? `<span class="tok-pre">${pre}</span>` :
      vr ? `<span class="var" data-v="${vr}">${vr}</span>` :
      cuda ? `<span class="tok-cuda">${cuda}</span>` : kw ? `<span class="tok-kw">${kw}</span>` :
      num !== undefined ? `<span class="tok-num">${num}</span>` : m);
  }
  const highlightC = makeHighlighter();
  const lastAt = (track, T) => { let v; for (const e of track) { if (e.t <= T + 1e-6) v = e.v; else break; } return v; };

  const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
  const scenes = {};

  // A '<' that opens none of the tags captions use is text: std::set<T*>, <sys/cdefs.h>, i<j. The browser would drop it.
  const literalTags = c => c.replace(
    /<(?!\/?(?:i|b|sub|sup|span|code|em|strong|u|a|br|kbd|small|var|mark|s)(?:\s*\/?>|\s+[a-z-]+=))/g, '&lt;');
  // K_{o,c} and y^{t+1} work in captions as they do in canvas labels; code keeps them literal.
  const scripts = c => c.split(/(<code>.*?<\/code>)/s).map((x, i) => i % 2 ? x :
    x.replace(/_\{([^{}]*)\}/g, '<sub>$1</sub>').replace(/\^\{([^{}]*)\}/g, '<sup>$1</sup>')).join('');
  // A book whose captions were written with `code` and **bold** sets BOOK.captionMarkdown in its
  // book.js. Other books keep backticks and asterisks literal (C pointers, Python powers, masks).
  function renderCaptionMarkdown(c) {
    const codes = [];
    // Set backtick code spans aside first so stars inside `/* ... */` or `T*` stay literal, and bold around `T*` still works.
    const masked = c.replace(/`([^`]+?)`/g, (m, s) => `\x00${codes.push(s) - 1}\x00`);
    // Require left/right boundaries so postfix exercise marks ("2.150**-2.152**", "2.150** and 2.152**") stay literal.
    const bolded = masked.replace(/(?<![\p{L}\p{N}*])\*\*(?=[^\s*])([^*]+?)(?<=[^\s*])\*\*(?![\p{L}\p{N}*])/gu, '<b>$1</b>');
    return bolded.replace(/\x00(\d+)\x00/g, (m, i) => '<code>' + codes[+i].replace(/</g, '&lt;').replace(/>/g, '&gt;') + '</code>');
  }
  const captionHTML = c => scripts(literalTags(!(root.BOOK && root.BOOK.captionMarkdown) ? c : renderCaptionMarkdown(c)));
  // book.js loads after the scene scripts, so redraw the captions and step-button tooltips once it has run.
  if (root.document && root.document.addEventListener) {
    root.document.addEventListener('DOMContentLoaded', () => {
      if (!(root.BOOK && root.BOOK.captionMarkdown)) return;
      const text = root.document.createElement('div');
      for (const k in scenes) {
        const sc = scenes[k];
        (sc.stepBtns || []).forEach((b, i) => { text.innerHTML = captionHTML(sc.steps[i].caption); b.title = text.textContent; });
        sc._stepShown = -1; sc._sync();
      }
    });
  }

  class Scene {
    constructor(el, o = {}) {
      this.el = typeof el === 'string' ? document.querySelector(el) : el;
      if (!this.el) throw new Error('Companion.Scene: no element ' + el);
      this.W = o.width || 960; this.H = o.height || 540;
      this.objs = []; this.steps = []; this._hl = []; this._tok = []; this._watch = []; this._trace = []; this.stops = [];
      this.vars = (o.code && o.code.vars) || {}; this.dur = 0; this.T = 0;
      this.playing = false; this.rate = 1; this.stopAt = 0; this._stepShown = -1; this.opts = o;
      this._dom(o);
      if (this.el.id) scenes[this.el.id] = this;
      // A scene whose script never calls s.done() would show only its first frame: say so, then finish it.
      const finish = () => { if (!this._done && this.steps.length) { console.error(`Companion.Scene #${this.el.id}: s.done() was never called`); this.done(); } };
      if (document.readyState === 'complete') setTimeout(finish, 0); else window.addEventListener('load', finish);
    }

    // ---- construction ----
    add(ob) { this.objs.push(ob); return ob; }
    cell(p) { return this.add(new Obj('cell', p)); }
    rect(p) { return this.cell(p); }
    text(p) { const ob = this.add(new Obj('text', p)); if (p.fmt) { ob.fmt = p.fmt; delete ob.p0.fmt; delete ob.cur.fmt; } return ob; }
    line(p) { return this.add(new Obj('line', p)); }
    arrow(p) { return this.line(Object.assign({ head: true }, p)); }
    custom(drawFn, p) { const ob = this.add(new Obj('custom', p || {})); ob.drawFn = drawFn; return ob; }
    grid(o) { return new Grid(this, o); }

    step(caption, a, b) {
      const opts = typeof a === 'function' ? {} : (a || {}), fn = typeof a === 'function' ? a : b;
      const t0 = this.dur;
      if (opts.hl !== undefined) this._hl.push({ t: t0, lines: [].concat(opts.hl || []).map(String) });
      const tl = new Tl(this, t0);
      if (opts.tok !== undefined) tl.tok(opts.tok);
      if (opts.watch !== undefined) tl.watch(opts.watch);
      if (opts.trace !== undefined) tl.trace(opts.trace);
      if (fn) fn(tl);
      let tEnd = Math.max(tl.end, tl.t, t0 + 0.05);
      const marks = tl.marks;
      if (marks.length && !tl.afterMark && tEnd - marks[marks.length - 1] < 0.75) tEnd = marks.pop();   // a mark with nothing after it is the step end
      this.stops.push(...marks, tEnd);
      const words = caption.replace(/<[^>]+>/g, ' ').trim().split(/\s+/).length;
      const hold = opts.hold ?? Math.min(7, Math.max(1.4, words * 0.24));
      this.steps.push({ t0, tEnd, t1: tEnd + hold, caption });
      this.dur = tEnd + hold;
      return this;
    }

    done() {
      this._done = true;
      this._joinTweens();
      this.objs.forEach((o, i) => { o._i = i; });
      this._spans = this.objs.flatMap(o => Object.values(o.tracks).flat()).filter(k => k.t1 > k.t0).map(k => [k.t0, k.t1]);
      this.sorted = this.objs.slice().sort((a, b) => a.z - b.z || a._i - b._i);
      this._hl.sort((a, b) => a.t - b.t);
      this.range.max = String(Math.round(this.dur * 100));
      for (const tr of [this._tok, this._watch, this._trace]) tr.sort((x, y) => x.t - y.t);
      this.stops.sort((x, y) => x - y);
      const ends = new Set(this.steps.map(s => s.tEnd));
      this.ticks.innerHTML = this.stops.map(t => `<i class="${ends.has(t) ? '' : 'm'}" style="left:${(100 * t / this.dur).toFixed(3)}%"></i>`).join('');
      this._stepButtons();
      const poster = this.opts.poster ?? 0;
      this.seek(this.steps.length ? this.steps[Math.min(poster, this.steps.length - 1)].tEnd : 0);
      const q = new URLSearchParams(location.search);
      if (q.get('only') === this.el.id) {
        if (q.has('step')) this.seek(this.steps[Math.min(+q.get('step'), this.steps.length - 1)].tEnd);
        if (q.has('t')) this.seek(+q.get('t'));
      }
      if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => this.render());
      // A face (the small ₁ of the serif, say) is loaded when it is first drawn, which can be long after "ready".
      if (document.fonts && document.fonts.addEventListener) document.fonts.addEventListener('loadingdone', () => this.render());
      return this;
    }

    // ---- timeline ----
    _track(ob, prop, t0, t1, to, ease, peak) {
      const list = ob.tracks[prop] || (ob.tracks[prop] = []);
      if (!(prop in ob.p0)) { ob.p0[prop] = ob.cur[prop]; }
      list.push({ t0, t1, from: ob.cur[prop], to, ease, peak });
      if (peak === undefined) ob.cur[prop] = to;
    }
    // A movement that starts while another of the same property still runs starts from where that one is, not from where it
    // would have ended, so `fadeIn(x).to(x, { opacity: 0.4 })` or two overlapping moves never jump.
    _joinTweens() {
      const T = this.T;
      for (const ob of this.objs) for (const prop in ob.tracks) {
        const all = ob.tracks[prop], list = all.filter(q => q.peak === undefined);
        for (let i = 1; i < list.length; i++) if (list[i].t0 < list[i - 1].t1 - 1e-9) {
          this.T = list[i].t0; ob.tracks[prop] = list.slice(0, i);
          list[i].from = this._value(ob, prop);
        }
        ob.tracks[prop] = all;
      }
      // How far an object is faded in: 0 while it is hidden, 1 at every opacity it rests at, with the movements of its opacity between.
      const on = v => (v > 0.003 ? 1 : 0);
      for (const ob of this.objs) {
        const f = ob.fade = { p0: { on: on(ob.p0.opacity) }, tracks: { on: [] } };
        for (const q of (ob.tracks.opacity || []).filter(q => q.peak === undefined)) { this.T = q.t0; f.tracks.on.push({ ...q, from: this._value(f, 'on'), to: on(q.to) }); }
      }
      this.T = T;
    }
    // The value at T: the newest tween, with every running pulse (indicate, pulse) laid over it, so that none hides another.
    _value(ob, prop) {
      const list = ob.tracks[prop]; if (!list) return ob.p0[prop];
      let tr, pulses = 0;
      for (const q of list) if (q.t0 <= this.T) { if (q.peak === undefined) tr = q; else if (this.T < q.t1) pulses++; }   // a delayed call may stand before an earlier one
      let v = ob.p0[prop];
      if (tr) { const u = tr.t1 > tr.t0 ? Math.min(1, (this.T - tr.t0) / (tr.t1 - tr.t0)) : 1; v = u >= 1 ? tr.to : lerp(tr.from, tr.to, tr.ease(u)); }
      if (pulses) for (const q of list) if (q.peak !== undefined && q.t0 <= this.T && this.T < q.t1) v = lerp(v, q.peak, Math.sin(Math.PI * (this.T - q.t0) / (q.t1 - q.t0)));
      return v;
    }
    stepIndex() {
      let i = 0;
      for (let k = 0; k < this.steps.length; k++) if (this.steps[k].t0 <= this.T + 1e-6) i = k;
      return i;
    }

    // One numbered button per step under the timeline, as wide as the step is long.
    _stepButtons() {
      const text = document.createElement('div');
      this.stepBtns = this.steps.map((s, k) => {
        const b = document.createElement('button');
        text.innerHTML = captionHTML(s.caption);
        b.type = 'button'; b.textContent = String(k + 1); b.title = text.textContent;
        b.setAttribute('aria-label', `Go to step ${k + 1}`);
        b.style.left = `${(100 * s.t0 / this.dur).toFixed(3)}%`;
        b.style.width = `${(100 * (s.t1 - s.t0) / this.dur).toFixed(3)}%`;
        b.onclick = () => this.goStep(k);
        this.stepNav.appendChild(b);
        return b;
      });
    }

    // ---- playback ----
    seek(t) { this.T = Math.max(0, Math.min(this.dur, t)); this.render(); this._sync(); }
    pause() { this.playing = false; this._sync(); }
    // Show step k (from 0) as its finished picture, where Next and Back also stop.
    goStep(k) { this.pause(); this.seek(this.steps[k].tEnd); }
    // True once the last step has nothing left to show but its reading pause.
    _over() { const n = this.steps.length; return this.T >= (n ? this.steps[n - 1].tEnd : this.dur) - 0.02; }
    playTo(stopAt) {
      for (const k in scenes) if (scenes[k] !== this) scenes[k].pause();
      this.stopAt = stopAt;
      if (reduced()) { this.seek(stopAt); return; }
      if (this.playing) return;
      this.playing = true; this._last = performance.now(); this._sync();
      const tick = now => {
        if (!this.playing) return;
        const dt = Math.min(0.1, (now - this._last) / 1000); this._last = now;
        this.T = Math.min(this.stopAt, this.T + dt * this.rate);
        this.render(); this._sync();
        if (this.T >= this.stopAt - 1e-6) { this.playing = false; this._sync(); return; }
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    }
    toggle() {
      if (this.playing) return this.pause();
      // The pause after a step is reading time while a scene plays on. A reader who presses Play has
      // read the caption, so start at the next step (a scene opens at the end of its first step).
      const i = this.stepIndex(), s = this.steps[i];
      if (this._over()) this.T = 0;
      else if (s && this.T >= s.tEnd - 0.02) this.T = this.steps[i + 1].t0;
      this.playTo(this.dur);
    }
    // Next and Back move between stopping points: the end of each step and any t.mark() inside it.
    next() {
      const i = this.stepIndex(), s = this.steps[i], eps = 0.02;
      let from = this.T;
      if (from >= s.tEnd - eps) {
        const n = this.steps[i + 1]; if (!n) return;
        // A stop at the very start of the next step (a step of only t.set and t.mark, or one that
        // opens with them) is shown by jumping to it: playing on from n.t0 would run straight past it.
        if (this.stops.some(x => Math.abs(x - n.t0) <= eps)) { this.pause(); this.seek(n.t0); return; }
        from = n.t0; this.T = n.t0;
      }
      const target = this.stops.find(x => x > from + eps);
      if (target !== undefined) this.playTo(target);
    }
    back() {
      let prev = 0;
      for (const x of this.stops) { if (x < this.T - 0.02) prev = x; else break; }
      this.pause(); this.seek(prev);
    }
    // Colour a variable's name (or one of its values) for a t.trace() line.
    v(name, text) { return `<span class="tv" style="--c:${this.vars[name] || C.WHITE}">${esc(text ?? name)}</span>`; }

    // ---- drawing ----
    render() {
      const ctx = this.ctx;
      if (!this.canvas.width) return;
      const T = this.T;
      if (!this._done || this.stops.some(x => Math.abs(x - T) < 1e-6) || !this._spans.some(([a, b]) => T > a && T < b)) return this._paint();
      const labelsAt = t => { pass = { ctx, next: 0, labels: [] }; this.T = t; try { this._paint(); } finally { this.T = T; } return pass.labels; };
      try {
        let ahead = false;                                         // the canvas shows the frame a moment later: draw this one again
        const share = crossfades(labelsAt(T), () => { ahead = true; return labelsAt(T + 0.01); });
        if (ahead) { pass = { ctx, next: 0, share }; this._paint(); }
      } finally { pass = null; }
    }
    _paint() {
      const cv = this.canvas, ctx = this.ctx;
      const k = cv.width / this.W;
      ctx.setTransform(k, 0, 0, k, 0, 0);
      // A non-zero letter spacing turns ligatures off: JetBrains Mono would join <->, ~<~ or != into one sign.
      ctx.letterSpacing = '0.01px';
      ctx.fillStyle = C.BG; ctx.fillRect(0, 0, this.W, this.H);
      for (const ob of (this.sorted || this.objs)) {
        const p = {};
        for (const key in ob.p0) p[key] = ob.tracks[key] ? this._value(ob, key) : ob.p0[key];
        if (p.opacity <= 0.003) continue;
        if (pass) { pass.ob = ob._i; pass.k = 0; }
        const fade = ob.fade ? this._value(ob.fade, 'on') : 1;      // a pulse can lift the opacity above it
        ctx.save(); ctx._base = 1; ctx.globalAlpha = p.opacity; ctx._base = Math.min(1, Math.max(fade, p.opacity)); p.opacity = Math.min(1, p.opacity / ctx._base);
        try { DRAW[ob.type](ctx, p, ob, this); } finally { ctx.restore(); ctx._base = 1; }
      }
    }
    _resize() {
      const w = this.canvas.clientWidth; if (!w) return;
      const dpr = Math.min(3, window.devicePixelRatio || 1);
      this.canvas.width = Math.round(w * dpr); this.canvas.height = Math.round(w * dpr * this.H / this.W);
      this.render();
    }

    _sync() {
      const i = this.stepIndex();
      if (i !== this._stepShown && this.steps.length) {
        this._stepShown = i;
        this.caption.innerHTML = captionHTML(this.steps[i].caption);
        this.stepno.textContent = `${i + 1} / ${this.steps.length}`;
        (this.stepBtns || []).forEach((b, k) => { if (k === i) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current'); });
      }
      this.range.value = String(Math.round(this.T * 100));
      // Only a new label is written: Safari drops a click when the text under the pointer is replaced between press and release,
      // so a label written on every frame made Pause dead while a scene played.
      const label = this.playing ? 'Pause' : (this._over() ? 'Replay' : 'Play');
      if (this.playBtn.textContent !== label) this.playBtn.textContent = label;
      this.playBtn.setAttribute('aria-pressed', String(this.playing));
      if (this.codeLines) {
        let lines = [];
        for (const h of this._hl) { if (h.t <= this.T + 1e-6) lines = h.lines; else break; }
        const key = lines.join(',');
        if (key !== this._hlKey) {
          this._hlKey = key;
          this.codeLines.forEach(li => li.classList.toggle('on', lines.includes(li.dataset.n)));
          const first = this.codeLines.find(li => li.classList.contains('on'));
          const box = this.codeBox;
          if (first && box.scrollHeight > box.clientHeight) {
            box.scrollTop = Math.max(0, first.offsetTop - box.clientHeight / 2);
          }
        }
        const tok = lastAt(this._tok, this.T) || [], tokKey = key + '|' + tok.join(',');
        if (tokKey !== this._tokKey) {
          this._tokKey = tokKey;
          for (const sp of this.varSpans) sp.el.classList.toggle('on', tok.includes(sp.name) && sp.li.classList.contains('on'));
        }
        if (this.watchBox) {
          const w = lastAt(this._watch, this.T) || {}, wKey = JSON.stringify(w);
          if (wKey !== this._watchKey) {
            this._watchKey = wKey;
            this.watchBox.innerHTML = Object.keys(w).map(k => `<span style="--c:${this.vars[k] || C.GREY_B}"><b>${esc(k)}</b>${esc(w[k])}</span>`).join('');
          }
          const tr = lastAt(this._trace, this.T) || '';
          if (tr !== this._traceKey) { this._traceKey = tr; this.traceBox.innerHTML = tr; }
        }
      }
    }

    _dom(o) {
      const el = this.el;
      const title = el.querySelector('figcaption');
      el.classList.add('scene'); if (o.code) el.classList.add('has-code');
      el.tabIndex = 0;
      const main = document.createElement('div'); main.className = 'scene-main';
      const stage = document.createElement('div'); stage.className = 'stage';
      this.canvas = document.createElement('canvas');
      this.canvas.style.aspectRatio = `${this.W} / ${this.H}`;
      this.canvas.setAttribute('role', 'img');
      this.canvas.setAttribute('aria-label', (title ? title.textContent : 'Animation') + '. The caption below narrates each step.');
      stage.appendChild(this.canvas); main.appendChild(stage);
      if (o.code) {
        const aside = document.createElement('aside'); aside.className = 'code';
        const hasVars = Object.keys(this.vars).length > 0;
        aside.innerHTML = `<div class="code-title">${esc(o.code.title || 'Code')}</div><div class="code-in"><ol></ol>` +
          (hasVars ? '<div class="code-foot"><div class="watch" aria-label="Current values"></div><div class="trace"></div></div>' : '') + '</div>';
        const ol = aside.querySelector('ol'), hi = makeHighlighter(Object.keys(this.vars), o.code.lang);
        this.varSpans = [];
        let prevN = '';
        this.codeLines = o.code.lines.map(l => {
          const [n, text] = Array.isArray(l) ? l : ['', l];
          // A wrapped continuation line (blank label) highlights together with the line it continues.
          const li = document.createElement('li'); li.dataset.n = n === '' ? prevN : String(n); prevN = li.dataset.n;
          li.innerHTML = `<span class="ln">${esc(n)}</span><code>${hi(text) || '&nbsp;'}</code>`;
          li.querySelectorAll('.var').forEach(el => { el.style.setProperty('--c', this.vars[el.dataset.v]); this.varSpans.push({ el, li, name: el.dataset.v }); });
          ol.appendChild(li); return li;
        });
        this.codeBox = ol; this.watchBox = aside.querySelector('.watch'); this.traceBox = aside.querySelector('.trace');
        main.appendChild(aside);
      }
      this.caption = document.createElement('p'); this.caption.className = 'caption'; this.caption.setAttribute('aria-live', 'polite');
      const controls = document.createElement('div'); controls.className = 'controls';
      controls.innerHTML = `<button type="button" class="play">Play</button>
        <button type="button" class="back" aria-label="Previous step">&#9666; Back</button>
        <button type="button" class="next" aria-label="Next step">Next &#9656;</button>
        <div class="scrub"><input type="range" min="0" max="100" value="0" step="1" aria-label="Scrub through the animation"><div class="ticks" aria-hidden="true"></div><div class="stepnav" role="group" aria-label="Steps"></div></div>
        <span class="stepno"></span>
        <select class="rate" aria-label="Playback speed">${RATES.map(r => `<option value="${r}"${r === 1 ? ' selected' : ''}>${r}&times;</option>`).join('')}</select>`;
      el.append(main, this.caption, controls);
      this.ctx = this.canvas.getContext('2d'); ownAlpha(this.ctx); this.ctx._stage = [this.W, this.H];
      this.playBtn = controls.querySelector('.play'); this.range = controls.querySelector('input');
      this.ticks = controls.querySelector('.ticks'); this.stepno = controls.querySelector('.stepno');
      this.stepNav = controls.querySelector('.stepnav');
      this.rateSel = controls.querySelector('.rate');
      this.playBtn.onclick = () => this.toggle();
      controls.querySelector('.next').onclick = () => this.next();
      controls.querySelector('.back').onclick = () => this.back();
      this.range.oninput = () => { this.pause(); this.seek(+this.range.value / 100); };
      this.rateSel.onchange = () => { this.rate = +this.rateSel.value; };   // playTo reads it on every frame
      this.canvas.onclick = () => this.toggle();
      el.addEventListener('keydown', e => {
        if (e.target !== el) return;
        if (e.key === 'ArrowRight') { e.preventDefault(); this.next(); }
        else if (e.key === 'ArrowLeft') { e.preventDefault(); this.back(); }
        else if (e.key === ' ') { e.preventDefault(); this.toggle(); }
      });
      new ResizeObserver(() => this._resize()).observe(this.canvas);
      if ('IntersectionObserver' in window) {
        new IntersectionObserver(es => { if (!es[0].isIntersecting && this.playing) this.pause(); }).observe(el);
      }
    }
  }

  // Local test hooks for headless screenshots (tools/shot.sh): ?only=<id> hides everything but that
  // element, ?open=all opens every folded answer. Runs on load; a page may also call it, twice is harmless.
  function applyOnly() {
    const q = new URLSearchParams(location.search);
    if (q.get('open') === 'all') for (const d of document.querySelectorAll('details')) d.open = true;
    const only = q.get('only');
    if (!only) return;
    const target = document.getElementById(only); if (!target) return;
    document.documentElement.classList.add('only-mode');
    for (let n = target; n && n !== document.body; n = n.parentElement) {
      for (const sib of n.parentElement.children) if (sib !== n && !/^(SCRIPT|STYLE|LINK)$/.test(sib.tagName)) sib.hidden = true;
    }
  }

  // Uppercase labels (figure captions, note tags) turn lowercase Greek into capitals that read as other letters
  // (ρ as P, ν as N). Wrap each bare run in .keep, which companion.css already leaves as written.
  function keepGreekCase() {
    const run = /[\u03b1-\u03c9\u03d1\u03d5\u03f5]+/g;
    for (const el of document.querySelectorAll('figure > figcaption, .note .tag')) {
      const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
      const nodes = [];
      for (let n = walker.nextNode(); n; n = walker.nextNode()) if (/[\u03b1-\u03c9\u03d1\u03d5\u03f5]/.test(n.data) && !n.parentElement.closest('.keep, i, sub, sup, code')) nodes.push(n);
      for (const n of nodes) {
        const frag = document.createDocumentFragment();
        let last = 0;
        n.data.replace(run, (m, at) => {
          frag.append(n.data.slice(last, at));
          const sp = document.createElement('span'); sp.className = 'keep'; sp.textContent = m;
          frag.append(sp); last = at + m.length;
        });
        frag.append(n.data.slice(last));
        n.replaceWith(frag);
      }
    }
  }
  root.addEventListener('DOMContentLoaded', keepGreekCase);
  root.addEventListener('load', applyOnly);
  root.Companion = { Scene, C, FONT, EASE, drawRich, highlightC, highlighter: lang => makeHighlighter([], lang), esc, scenes, applyOnly };
})(window);
