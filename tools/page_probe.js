/* What tools/page_scan.py runs inside each page. Two parts:
 *   before the page's own scripts: hooks that note what the scripts do (tweens, canvas text, toFixed);
 *   window.__probe(): seeks every step of every scene and returns findings [rule, where, detail].
 */
(() => {
  // The baseline is counted on one machine; another one, with other fonts for the rarer signs, may find a little more. So a finding that a small
  // difference in width could make or undo ends in SLIM, and one that is past half of the margin in NEAR: a check on another machine blocks only on
  // those past all of it, and allows as many as the baseline's machine found past half of it.
  // Half of the margin must be more than the fonts differ: letters with a sign from another font (≥, ∈) are up to 2 units taller on Linux.
  const SLIM = ' [slim]', NEAR = ' [near]', grade = m => m < 0.5 ? SLIM : m < 1 ? NEAR : '';
  const SLACK = 3, COVER = 0.3, WIDE = { slack: 24, cover: 0.7, px: 8 };     // SLACK in units of a 960-wide stage
  let seed = 1;                          // the same "random" numbers in every run, so that a page never passes or fails by luck
  Math.random = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const rounded = window.__rounded = {}; window.__at = 'load';
  const tf = Number.prototype.toFixed;
  Number.prototype.toFixed = function (n) {
    const out = tf.call(this, n), m = /^-?\d+\.(\d+)$/.exec(String(+this));
    if (m && m[1].length === (n || 0) + 1 && m[1].endsWith('5')) rounded[String(+this) + ' -> ' + out] ||= window.__at;
    return out;
  };

  // Every text drawn on a scene's canvas while `rec` is an array: ink box in stage units, and how opaque it is.
  let rec = null, stage = null;
  const P = CanvasRenderingContext2D.prototype, ft = P.fillText, mt = P.measureText;
  let measured = 0;                      // drawRich measures all runs of a label, then draws them: runs with no measuring between them are one label
  P.measureText = function (s) { measured++; return mt.call(this, s); };
  const alpha = Object.getOwnPropertyDescriptor(P, 'globalAlpha').get;   // the canvas's own value: inside a drawing the engine's is relative
  P.fillText = function (s, x, y, ...o) {
    ft.call(this, s, x, y, ...o);
    if (!rec || this.canvas !== stage.canvas) return;
    const m = mt.call(this, s), T = this.getTransform(), k = stage.canvas.width / stage.W;
    const ink = /^#[0-9a-f]{6}$/i.test(this.fillStyle) ? 1 : +(/,\s*([\d.]+)\)$/.exec(this.fillStyle) || [0, 1])[1];
    const at = (a, b) => [(T.a * a + T.c * b + T.e) / k, (T.b * a + T.d * b + T.f) / k];
    const q = [[-m.actualBoundingBoxLeft, -m.actualBoundingBoxAscent], [m.actualBoundingBoxRight, -m.actualBoundingBoxAscent],
      [-m.actualBoundingBoxLeft, m.actualBoundingBoxDescent], [m.actualBoundingBoxRight, m.actualBoundingBoxDescent]].map(([u, v]) => at(x + u, y + v));
    const X = q.map(v => v[0]), Y = q.map(v => v[1]), [sx, sy] = at(x, y), [ex, ey] = at(x + m.width, y);
    const r = { measured, left: this.textAlign === 'left' || this.textAlign === 'start', turned: Math.abs(T.b) + Math.abs(T.c) > 1e-6, s: String(s), a: alpha.call(this) * ink, x0: Math.min(...X), x1: Math.max(...X), y0: Math.min(...Y), y1: Math.max(...Y), ex, ey };
    // drawRich draws a label run by run: a run that starts where the last one ended belongs to the same label
    const p = rec[rec.length - 1];
    if (p && Math.abs(p.ex - sx) < (p.measured === measured && p.left && r.left ? 4 : 0.7) && Math.abs(p.ey - sy) < 14 && Math.abs(p.a - r.a) < 0.02) {
      Object.assign(p, { s: p.s + r.s, x0: Math.min(p.x0, r.x0), x1: Math.max(p.x1, r.x1), y0: Math.min(p.y0, r.y0), y1: Math.max(p.y1, r.y1), ex, ey });
    } else if (r.s.trim()) rec.push(r);
  };

  // When the last of the page's own timers is due, those that a timer starts included: tools/page_scan.py waits for errors until then.
  const later = window.__later = window.setTimeout.bind(window), every = window.setInterval.bind(window), forget = window.clearTimeout.bind(window), waiting = new Set();
  window.__due = 0; window.__waiting = waiting;
  window.setTimeout = (f, ms, ...o) => {
    const id = later((...v) => { try { typeof f === 'function' ? f(...v) : (0, eval)(f); } finally { waiting.delete(id); } }, ms, ...o);
    waiting.add(id); return id;
  };
  window.clearTimeout = window.clearInterval = id => { waiting.delete(id); forget(id); };
  window.setInterval = (f, ms, ...o) => { window.__due = Math.max(window.__due, performance.now() + (+ms || 0)); return every(f, ms, ...o); };

  const num = x => typeof x === 'number';

  // The picture as it looks on black. Its own alpha says how often it was painted: a last row that is half a pixel high fills up a little each time.
  const flat = document.createElement('canvas').getContext('2d', { alpha: false });
  const colours = c => { flat.canvas.width = c.width; flat.canvas.height = c.height; flat.drawImage(c, 0, 0); return flat.canvas.toDataURL(); };

  // `ctx.globalAlpha *= x ... ctx.globalAlpha /= x` with x = 0 leaves 0: what follows is never drawn.
  const nan = window.__nan = {}, set = Object.getOwnPropertyDescriptor(P, 'globalAlpha').set;
  Object.defineProperty(P, 'globalAlpha', { ...Object.getOwnPropertyDescriptor(P, 'globalAlpha'), set(v) { if (Number.isNaN(v)) nan[window.__at] = 1; set.call(this, v); } });

  // Every figure that ever had a <figcaption> (or is a .widget) must still have one after the page's scripts run: `host.innerHTML = ...` wipes it.
  const captioned = new WeakMap();
  const noteCap = (f, c) => { if (f && f.tagName === 'FIGURE' && !captioned.has(f)) captioned.set(f, c.textContent.trim()); };
  new MutationObserver(ms => { for (const m of ms) {
    for (const n of m.addedNodes) if (n.nodeType === 1) { if (n.tagName === 'FIGCAPTION') noteCap(n.parentElement, n); else for (const c of n.querySelectorAll('figcaption')) noteCap(c.parentElement, c); }
    for (const n of m.removedNodes) if (n.nodeType === 1 && n.tagName === 'FIGCAPTION') noteCap(m.target, n);
  } }).observe(document, { childList: true, subtree: true });

  // The engine starts a frame by filling the stage, and may draw a moving frame twice: only the last pass is on screen.
  const fr = P.fillRect;
  P.fillRect = function (x, y, w, h) {
    if (rec && this.canvas === stage.canvas && x === 0 && y === 0 && w === stage.W && h === stage.H) rec.length = 0;
    fr.call(this, x, y, w, h);
  };

  // Pairs of texts whose ink boxes share more than COVER of the smaller one.
  function pairs(list, ok) {
    const out = [];
    for (let i = 0; i < list.length; i++) for (let j = i + 1; j < list.length; j++) {
      const a = list[i], b = list[j];
      const w = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0), h = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
      if (w <= 1 || h <= 1) continue;
      const area = q => (q.x1 - q.x0) * (q.y1 - q.y0);
      if (w * h > COVER * Math.min(area(a), area(b)) && ok(a, b)) out.push([a, b, (w * h / Math.min(area(a), area(b)) - COVER) / (WIDE.cover - COVER)]);
    }
    return out;
  }

  window.__probe = () => {
    const shownText = [], out = [], best = new Map();
    // `m` is how far a finding is past its limit, 1 being the whole margin. With a `key` it is counted once, where it is clearest.
    const add = (rule, where, detail, m = 1, key = null) => {
      const row = [rule, where, String(detail).slice(0, 220) + grade(m)], old = key && best.get(key);
      if (old) { if (m > old.m) { old.m = m; out[old.i] = row; } return; }
      if (key) best.set(key, { m, i: out.length });
      out.push(row);
    };
    const name = el => (el.id ? '#' + el.id : el.tagName.toLowerCase() + (typeof el.className === 'string' && el.className ? '.' + el.className.split(' ')[0] : '')) + (el.closest('[id]') && !el.id ? ' in #' + el.closest('[id]').id : '');
    for (const w of document.querySelectorAll('.tablewrap')) if (w.scrollWidth > w.clientWidth + 1 && w.clientWidth) add('table-cut', name(w), `${w.scrollWidth} > ${w.clientWidth}`, (w.scrollWidth - w.clientWidth) / WIDE.px);
    for (const e of document.querySelectorAll('.eq')) if (e.scrollWidth > e.clientWidth + 1 && e.clientWidth) add('formula-cut', name(e), `${e.scrollWidth} > ${e.clientWidth}: ${e.textContent.trim().slice(0, 60)}`, (e.scrollWidth - e.clientWidth) / WIDE.px);
    for (const t of document.querySelectorAll('table')) if (t.querySelector('th')) {      // rows with different numbers of cells, colspan and rowspan counted: a number stands under the wrong heading
      let hanging = [];
      const widths = [...t.rows].map(r => {
        const cells = [...r.cells], w = cells.reduce((n, c) => n + c.colSpan, 0) + hanging.reduce((n, h) => n + h.cols, 0);
        hanging = hanging.map(h => ({ cols: h.cols, rows: h.rows - 1 })).concat(cells.map(c => ({ cols: c.colSpan, rows: c.rowSpan - 1 }))).filter(h => h.rows > 0);
        return w;
      });
      if (new Set(widths).size > 1) add('uneven-rows', name(t), `cells per row ${widths.join(' ')}: ${t.rows[0].textContent.trim().replace(/\s+/g, ' ').slice(0, 60)}`);
    }
    for (const f of document.querySelectorAll('figure')) if (captioned.has(f) || f.classList.contains('widget')) {
      const c = [...f.querySelectorAll('figcaption')].find(x => x.closest('figure') === f);
      if (!c || c.hidden || getComputedStyle(c).display === 'none' || !c.textContent.trim())
        add('lost-caption', name(f), captioned.get(f) ? 'its <figcaption> was removed or hidden: ' + captioned.get(f).slice(0, 120) : 'a .widget figure has no <figcaption>');
    }
    const scenes = (window.Companion || {}).scenes || {};
    for (const f of document.querySelectorAll('figure[id^="s-"]')) if (!scenes[f.id]) add('unscanned', '#' + f.id, 'this figure has no scene: its script is missing or stopped before it');
    for (const [id, s] of Object.entries(scenes)) {
      s.pause(); stage = s;
      if (!s.canvas.width) { add('unscanned', '#' + id, 'the canvas has no size'); continue; }
      const T0 = s.T, lines = new Set((s.codeLines || []).map(li => li.dataset.n)), shownVars = new Set((s.varSpans || []).map(v => v.name));
      if (s.codeLines) {
        for (const h of s._hl) for (const l of h.lines) if (l !== '' && !lines.has(l)) add('code-line', `#${id} step ${stepAt(s, h.t)}`, `lights line ${l}, which the listing does not have`);
        for (const h of s._tok) for (const v of h.v) if (!shownVars.has(v)) add('code-name', `#${id} step ${stepAt(s, h.t)}`, `lights ${v}, which the listing does not show as a variable`);
      }
      let last = null; const stacked = new Set();
      s.steps.forEach((st, k) => {
        const where = `#${id} step ${k + 1}`; window.__at = where;
        try {
          rec = []; s.seek(st.tEnd);
        } catch (e) { add('frame-throws', where, (e && e.message) || e); rec = null; return; }
        const list = rec; rec = null; shownText.push(list.map(t => t.s).join('\n'));
        for (const t of list) {
          if (t.a > 0.2 && /[_^]\{/.test(t.s)) add('raw-markup', where, t.s);
          if (t.a > 0.2 && (t.x0 < -SLACK || t.x1 > s.W + SLACK || t.y0 < -SLACK || t.y1 > s.H + SLACK) && t.x1 > 0 && t.x0 < s.W && t.y1 > 0 && t.y0 < s.H) {
            const cut = (d, size) => d / Math.min(WIDE.slack, Math.max(size / 2, 2 * SLACK));      // half a label gone is no small margin, however small the label
            add('text-off-stage', where, `"${t.s}" ${[t.x0, t.y0, t.x1, t.y1].map(Math.round)}`, Math.max(cut(Math.max(-t.x0, t.x1 - s.W), t.x1 - t.x0), cut(Math.max(-t.y0, t.y1 - s.H), t.y1 - t.y0)), id + 'off' + t.s);
          }
        }
        for (const [a, b, m] of pairs(list, (a, b) => a.a > 0.35 && b.a > 0.35)) { if (m >= 1) stacked.add(a.s + b.s); add('text-on-text', where, `"${a.s}" and "${b.s}"`, m, id + 'on' + a.s + b.s); }
        try {                                      // on the way: two texts on one spot that are not together at rest
          for (const f of [0.25, 0.5, 0.75]) {
            rec = []; s.seek(st.t0 + f * (st.tEnd - st.t0));
            for (const [a, b, m] of pairs(rec, (a, b) => a.s !== b.s && !a.turned && !b.turned && a.a > 0.2 && b.a > 0.2 && (a.a < 0.8 || b.a < 0.8))) {
              if (stacked.has(a.s + b.s)) continue;
              add('text-crossfade', where, `"${a.s}" and "${b.s}"`, Math.min(m, (Math.min(a.a, b.a) - 0.2) / 0.1), id + 'x' + k + a.s + b.s);
            }
          }
        } catch (e) { add('frame-throws', where, (e && e.message) || e); }
        rec = null; s.seek(st.tEnd);
        // a step whose finished picture, code panel included, is the one before it
        const pic = colours(s.canvas) + (s.codeLines ? s.codeLines.map(l => +l.classList.contains('on')).join('') + s.varSpans.map(v => +v.el.classList.contains('on')).join('') + (s.watchBox ? s.watchBox.innerHTML + s.traceBox.innerHTML : '') : '');
        if (pic === last) add('still-step', where, s.steps[k].caption.replace(/<[^>]+>/g, '').slice(0, 120));
        last = pic;
      });
      // something still moves when the step has come to rest: mostly a negative delay that pulls a movement of the next step to before its start,
      // so that its label or number shows under the caption before
      s.steps.forEach((st, k) => {
        const after = (t0, t1) => t0 >= st.t0 - 1e-6 && t0 < st.t1 - 1e-6 && t1 > st.tEnd + 0.03, late = new Set();
        for (const ob of s.objs) for (const p in ob.tracks) for (const q of ob.tracks[p])
          if (q.peak === undefined && after(q.t0, q.t1) && JSON.stringify(q.from) !== JSON.stringify(q.to)) late.add(`${ob.type} ${p}`);
        for (const [what, list] of [['lines', s._hl], ['names', s._tok], ['values', s._watch], ['trace', s._trace]]) for (const q of list) if (after(q.t, q.t)) late.add(what);
        if (late.size) add('early-rest', `#${id} step ${k + 1}`, `still to come when the step rests: ${[...late].slice(0, 5).join(', ')}`);
      });
      const val = (ob, p, t) => { s.T = t; return ob.tracks[p] ? s._value(ob, p) : ob.p0[p]; };
      const seen = new Set();
      s.objs.forEach(ob => {
        // animating a property that has no start value: the engine cannot go through it and switches half-way
        for (const p in ob.tracks) if (ob.p0[p] === undefined) add('unknown-property', '#' + id, `${ob.type}: ${p} is animated but has no start value`);
        // a drawing that rests part of the way: engine tracks called u or progress
        s.steps.forEach((st, k) => { for (const p of ['u', 'progress']) if (ob.tracks[p] && (val(ob, 'opacity', st.tEnd) ?? 1) > 0.05) { const v = val(ob, p, st.tEnd); if (num(v) && v > 0.02 && v < 0.98) { const key = 'rest' + p + ob._i; if (!seen.has(key)) { seen.add(key); add('rests-partway', `#${id} step ${k + 1}`, `${ob.type} ${p} = ${v.toFixed ? tf.call(v, 2) : v}`); } } } });
      });
      s.T = T0; s.seek(T0);
    }
    for (const at in nan) add('lost-opacity', at, 'globalAlpha is set to NaN (multiplied by 0, then divided by 0?): what is drawn next stays invisible');
    const page = document.body.innerText + shownText.join('\n');
    for (const [k, at] of Object.entries(rounded)) { const out = k.split(' -> ')[1]; if (new RegExp('(^|[^\\d.])' + out.replace(/[.\-]/g, '\\$&').replace('\\-', '[-\u2212]?') + '(?![\\d.]*\\d)').test(page)) add('rounded-twice', at, k); }
    return out;
  };
  const stepAt = (s, t) => { let i = 0; s.steps.forEach((q, k) => { if (q.t0 <= t + 1e-6) i = k; }); return i + 1; };
})();
