/* Xiao & Zhu, Foundations of LLMs, Sections 5.2-5.4 (efficient inference, inference-time scaling) — scenes.
   Interactive and measured figures are in ch05b-widgets.js. Numbers that come from a check are read from window.CH05B. */
(function () {
  'use strict';
  const { Scene, C, drawRich, axes } = Companion;
  const D = window.CH05B || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f1 = v => (v < -0.04 ? '−' : '') + Math.abs(v).toFixed(1);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const num = v => (Number.isInteger(v) ? String(v) : String(+v.toFixed(2))).replace('-', '−');

  // The book's colour key. Prompt tokens are input x (blue); generated tokens are output y (green);
  // padding and anything pruned or rejected is red; the KV cache is orange; the verifier's score is gold.
  const COL = { x: C.BLUE, y: C.GREEN, th: C.TEAL, fz: C.MAROON_A, h: C.PURPLE_A, q: C.PINK, kv: C.ORANGE, r: C.GOLD, del: C.RED, cur: C.YELLOW_D, dim: C.GREY_C, idle: '#3a3d46' };

  const lab = (s, p) => s.text(hidden(Object.assign({ size: 16, font: 'sans', color: C.GREY_A }, p)));
  const box = (s, p) => s.cell(hidden(Object.assign({ w: 40, h: 34, radius: 4, font: 'sans', textSize: 14, stroke: COL.x, textColor: C.WHITE, lineWidth: 1.5 }, p)));
  function arrowTo(ctx, x1, y1, x2, y2, color, w = 2, hs = 8, dash) {
    const a = Math.atan2(y2 - y1, x2 - x1);
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2 - Math.cos(a) * hs * 0.8, y2 - Math.sin(a) * hs * 0.8); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(x2, y2); ctx.lineTo(x2 - hs * Math.cos(a - 0.45), y2 - hs * Math.sin(a - 0.45)); ctx.lineTo(x2 - hs * Math.cos(a + 0.45), y2 - hs * Math.sin(a + 0.45)); ctx.closePath(); ctx.fill();
  }
  const arrow = (s, x1, y1, x2, y2, color = C.GREY_B, o = {}) => s.custom((ctx, p) => arrowTo(ctx, x1, y1, x2, y2, p.color, o.w || 2, 8, o.dash), { opacity: 0, color });
  // Token cell in the batch diagrams: kind 'x' prompt, 'y' generated, 'pad', 'idle', 'kv'.
  const KIND = { x: [COL.x, 0.35], y: [COL.y, 0.35], pad: [COL.del, 0.12], idle: [COL.idle, 0.9], kv: [COL.kv, 0.35], free: ['#000000', 0] };
  const tokCell = (s, x, y, w, h, kind, text = '', o = {}) => {
    const [col, fa] = KIND[kind];
    return s.cell(hidden(Object.assign({ x, y, w, h, radius: 3, fill: kind === 'idle' ? '#2a2d35' : col, fillOpacity: fa, stroke: kind === 'idle' ? '#555a66' : col,
      lineWidth: 1.4, text, font: 'sans', textSize: 13, textColor: C.WHITE, dash: kind === 'pad' ? [3, 3] : null }, o)));
  };

  // ------------------------------------------------------------------ scene 1: the prefix cache
  function scenePrefix() {
    const VAR = { tokens: COL.x, k: COL.cur, cache: COL.kv, logits: COL.th };
    const s = new Scene('#s-prefix', { code: { title: 'prefill_with_cache (code below)', lang: 'py', vars: VAR, lines: [
      ['1', 'k, cache = pc.lookup(tokens)'],
      ['', '# longest cached prefix, whole blocks'],
      ['2', 'logits, cache = model(tokens[k:], cache)'],
      ['', '# compute only the uncached tokens'],
      ['3', 'pc.insert(tokens, cache)'],
      ['', '# store every full block under its hash'],
    ] } });
    const sys = ['You', 'are', 'a', 'math', 'tutor', '.', 'Be', 'brief', 'and', 'show', 'steps', '.'];
    const q1 = ['What', 'is', '17', '×', '23', '?'], q2 = ['Solve', '2x', '=', '18', '.'];
    const X0 = 118, W = 40, GAP = 4, P = W + GAP, X = i => X0 + i * P + Math.floor(i / 4) * 6;
    const rows = [{ y: 58, toks: sys.concat(q1), name: 'request 1' }, { y: 218, toks: sys.concat(q2), name: 'request 2' }];
    const T = rows.map(r => r.toks.map((w, i) => box(s, { x: X(i), y: r.y, w: W, h: 32, text: w, textSize: 13, fill: COL.x, fillOpacity: 0.18 })));
    const K = rows.map((r, ri) => r.toks.map((w, i) => box(s, { x: X(i), y: r.y + 40, w: W, h: 22, stroke: COL.kv, fill: COL.kv, fillOpacity: 0.45, text: '', textSize: 13 })));
    const name = rows.map(r => lab(s, { x: 14, y: r.y + 16, text: r.name, size: 15 }));
    const kvName = rows.map(r => lab(s, { x: 14, y: r.y + 51, text: 'KV cache', size: 14, color: COL.kv }));
    // block brackets under request rows
    const brackets = rows.map((r, ri) => range(Math.ceil(r.toks.length / 4)).map(b => s.custom((ctx, p) => {
      const x1 = X(4 * b), last = Math.min(r.toks.length, 4 * b + 4) - 1, x2 = X(last) + W, y = r.y - 8, full = last - 4 * b === 3;
      ctx.strokeStyle = p.color; ctx.lineWidth = 1.5; ctx.setLineDash(full ? [] : [3, 3]);
      ctx.beginPath(); ctx.moveTo(x1, y + 4); ctx.lineTo(x1, y); ctx.lineTo(x2, y); ctx.lineTo(x2, y + 4); ctx.stroke(); ctx.setLineDash([]);
      drawRich(ctx, full ? p.label : 'partial', (x1 + x2) / 2, y - 10, { size: 13, font: 'sans', color: p.color, align: 'center' });
    }, { opacity: 0, color: C.GREY_B, label: `block ${b + 1}` })));
    // the hash table
    const TY = 330;
    const tHead = lab(s, { x: 118, y: TY, text: 'prefix cache: key → KV of one block', size: 15, color: C.GREY_B });
    const entries = [['h_{1}', 'You are a math'], ['h_{2}', 'tutor . Be brief'], ['h_{3}', 'and show steps .'], ['h_{4}', 'What is 17 ×'], ["h'_{4}", 'Solve 2x = 18']];
    const E = entries.map(([h, w], i) => ({
      key: s.cell(hidden({ x: 118, y: TY + 20 + i * 36, w: 70, h: 30, radius: 4, stroke: COL.cur, text: h, font: 'math', textSize: 16, textColor: COL.cur })),
      val: s.cell(hidden({ x: 220, y: TY + 20 + i * 36, w: 200, h: 30, radius: 4, stroke: COL.kv, fill: COL.kv, fillOpacity: 0.35, text: 'KV · ' + w, font: 'sans', textSize: 13 })),
      ar: arrow(s, 192, TY + 35 + i * 36, 216, TY + 35 + i * 36, C.GREY_B),
    }));
    const note = lab(s, { x: 470, y: TY + 40, text: '', size: 16 });
    const note2 = lab(s, { x: 470, y: TY + 72, text: '', size: 16 });
    const note3 = lab(s, { x: 470, y: TY + 104, text: '', size: 16, color: C.GREY_B });
    const ticks = range(4).map(b => lab(s, { x: X(4 * b) + 2 * P - 2, y: 176, text: b < 3 ? '✓ h_{' + (b + 1) + '}' : '✗ new key', size: 15, color: b < 3 ? COL.y : COL.del, align: 'center' }));

    const empty = s.cell(hidden({ x: 118, y: TY + 20, w: 302, h: 30, radius: 4, stroke: C.GREY_D, dash: [4, 4], text: '(empty)', font: 'sans', textSize: 14, textColor: C.GREY_C }));
    s.step('Request 1 arrives: a 12-token system prompt and a 6-token question. The prefix cache is empty. The cache works in <b>blocks</b> of 4 tokens.', { hl: [], tok: [] }, t => {
      t.fadeIn([T[0], name[0], tHead, empty]).fadeIn(brackets[0], { lag: 0.05 });
    });
    s.step('Look up the longest cached prefix. Each full block is hashed together with the key of the block before it, so a key stands for the whole prefix up to that block. Nothing is stored yet: <span class="k-cur"><i>k</i> = 0</span>.', { hl: ['1'], tok: ['tokens', 'k'], watch: { k: 0 } }, t => {
      t.indicate(brackets[0][0]).set(note, { text: 'lookup: no key found, k = 0' }).fadeIn(note);
    });
    s.step('Prefill computes the keys and values of all 18 tokens: an ordinary prefill, cache<sub>&lt;18</sub>.', { hl: ['2'], tok: ['tokens', 'k', 'cache', 'logits'], watch: { k: 0, computed: 18 } }, t => {
      t.fadeIn([K[0], kvName[0]], { lag: 0.03 }).set(note2, { text: 'computed 18 tokens' }).fadeIn(note2);
    });
    s.step('Insert: the four full blocks go into the table under their keys <i>h</i><sub>1</sub> … <i>h</i><sub>4</sub>. The last two tokens make a partial block, which is not stored.', { hl: ['3'], tok: ['tokens', 'cache'], watch: { k: 0, computed: 18 } }, t => {
      t.fadeOut([note, note2, empty], { dur: 0.3 });
      range(4).forEach(i => t.fadeIn([E[i].key, E[i].ar, E[i].val], { delay: 0.25 * i }));
    });
    s.step('Request 2 arrives. It has the same system prompt and a different question, 17 tokens in all.', { hl: [], tok: [], watch: {} }, t => {
      t.fadeIn([T[1], name[1]]).fadeIn(brackets[1], { lag: 0.05 });
    });
    s.step('Lookup walks the blocks of request 2. Blocks 1 to 3 hash to <i>h</i><sub>1</sub>, <i>h</i><sub>2</sub>, <i>h</i><sub>3</sub>, which are in the table. Block 4 starts “Solve 2x”, its key is new, and the walk stops: <span class="k-cur"><i>k</i> = 12</span>.', { hl: ['1'], tok: ['tokens', 'k'], watch: { k: 12 } }, t => {
      range(4).forEach(b => t.fadeIn(ticks[b], { delay: 0.35 * b }).indicate(b < 3 ? E[b].key : brackets[1][3], { delay: 0.35 * b, color: b < 3 ? COL.y : COL.del }));
    });
    s.step('The cached keys and values of the first 12 tokens are copied in, cache<sub>&lt;12</sub>, and the model runs on the 5 remaining tokens only. Prefill work falls from 17 tokens to 5.', { hl: ['2'], tok: ['tokens', 'k', 'cache', 'logits'], watch: { k: 12, computed: 5 } }, t => {
      t.fadeIn(kvName[1]).fadeIn(K[1].slice(0, 12), { lag: 0.02 }).to(K[1].slice(0, 12), { stroke: COL.cur }, { dur: 0.3 }).then(0.3);
      t.fadeIn(K[1].slice(12), { lag: 0.08 }).set(note, { text: 'reused 12 tokens from the cache' }).set(note2, { text: 'computed 5 tokens instead of 17' }).fadeIn([note, note2]);
    });
    s.step('Insert again. The new full block “Solve 2x = 18” gets its own key; the shared blocks are already there. When the table is full, the least recently used block is evicted first.', { hl: ['3'], tok: ['cache'], watch: { k: 12, computed: 5 } }, t => {
      t.fadeIn([E[4].key, E[4].ar, E[4].val]).indicate(E[4].key);
      t.set(note3, { text: 'a full table evicts the least recently used block' }).fadeIn(note3);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: batching and padding (Fig. 5.8)
  function sceneBatch() {
    const s = new Scene('#s-batch');
    const cw = 34, gp = 5, X0 = 150, Y0 = 120, mid = 22;
    const cx = c => X0 + c * (cw + gp) + (c >= 6 ? mid : 0), cy = r => Y0 + r * (cw + gp);
    const p = 'pad', x = 'x', y = 'y', i = 'idle';
    // Rows as in the book's Fig. 5.8 (b), (c): six prefill columns, six decoding columns.
    const B = [[p, x, x, x, x, x, y, y, y, y, i, i], [p, p, x, x, x, x, y, y, y, i, i, i], [p, p, p, x, x, x, y, y, i, i, i, i], [x, x, x, x, x, x, y, y, y, y, y, y]];
    const Cc = [[p, x, x, x, x, x, y, y, y, y, y, y], [p, x, x, x, x, x, y, y, y, y, y, i], [x, x, x, x, x, x, y, y, y, y, y, i], [x, x, x, x, x, x, y, y, y, y, y, y]];
    const grid = (L, yoff = 0) => L.map((row, r) => row.map((k, c) => tokCell(s, cx(c), cy(r) + yoff, cw, cw, k, k === 'x' || k === 'y' ? String(r + 1) : '')));
    const gB = grid(B), gC = grid(Cc);
    const rowLab = range(4).map(r => lab(s, { x: X0 - 14, y: cy(r) + cw / 2, text: 'x_{' + (r + 1) + '}', font: 'math', size: 18, color: COL.x, align: 'right' }));
    const brace = (x1, x2, yy, text) => s.custom((ctx, q) => {
      ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x1, yy + 6); ctx.lineTo(x1, yy); ctx.lineTo(x2, yy); ctx.lineTo(x2, yy + 6); ctx.stroke();
      drawRich(ctx, text, (x1 + x2) / 2, yy - 12, { size: 15, font: 'sans', color: C.GREY_A, align: 'center' });
    }, { opacity: 0 });
    const br = [brace(cx(0), cx(5) + cw, Y0 - 14, 'prefilling'), brace(cx(6), cx(11) + cw, Y0 - 14, 'decoding')];
    const title = lab(s, { x: 480, y: 30, text: '', size: 18, align: 'center' });
    const stat = range(5).map(k => lab(s, { x: 690, y: 132 + k * 30, text: '', size: 16 }));
    // (a): batch size 1, one sequence at a time
    const a = range(9).map(c => tokCell(s, cx(c < 5 ? c + 1 : c + 1), Y0 + 40, cw, cw, c < 5 ? 'x' : 'y', '1'));
    const queue = range(3).map(k => s.cell(hidden({ x: 700 + k * 60, y: Y0 + 40, w: 48, h: 34, radius: 6, stroke: COL.x, text: 'x_{' + (k + 2) + '}', font: 'math', textSize: 17, textColor: COL.x })));
    const qLab = lab(s, { x: 700, y: Y0 + 100, text: 'waiting for x_{1} to finish', size: 15, color: C.GREY_B });
    // (d): disaggregation
    const D1 = [[p, x, x, x, x, x], ['x3', 'x3', 'x3', 'x2', 'x2', 'x2'], ['x4', 'x4', 'x5', 'x5', 'x5', 'x5'], ['x6', 'x6', 'x6', 'x6', 'x6', 'x6']];
    const lens = [4, 3, 4, 2, 5, 6];
    const dx0 = 70, dx1 = 560, dy = 150, dc = 30, dg = 4;
    const gD1 = D1.map((row, r) => row.map((k, c) => tokCell(s, dx0 + c * (dc + dg), dy + r * (dc + dg), dc, dc, k === 'pad' ? 'pad' : 'x', k === 'pad' ? '' : (k === 'x' ? '1' : k[1]))));
    const gD2 = lens.map((n, r) => range(6).map(c => tokCell(s, dx1 + c * (dc + dg), dy - 30 + r * (dc + dg), dc, dc, c < n ? 'y' : 'idle', c < n ? String(r + 1) : '')));
    const eng = [lab(s, { x: dx0 + 100, y: dy - 50, text: 'engine 1: prefilling', size: 16, align: 'center' }), lab(s, { x: dx1 + 100, y: dy - 80, text: 'engine 2: decoding', size: 16, align: 'center' })];
    const xfer = s.custom((ctx, q) => {
      ctx.strokeStyle = COL.kv; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(dx0 + 210, dy + 60); ctx.quadraticCurveTo(400, dy - 30, dx1 - 14, dy + 60); ctx.stroke();
      arrowTo(ctx, dx1 - 30, dy + 52, dx1 - 10, dy + 62, COL.kv, 2.5);
      drawRich(ctx, 'copy the KV cache', 380, dy - 30, { size: 15, font: 'sans', color: COL.kv, align: 'center' });
    }, { opacity: 0 });
    const legend = s.custom((ctx) => {
      const items = [['x', 'prompt token (prefill)'], ['y', 'generated token'], ['pad', 'padding'], ['idle', 'idle slot']];
      items.forEach(([k, t], j) => {
        const xx = 150 + j * 190, yy = 500, [col, fa] = KIND[k];
        ctx.globalAlpha *= 1; ctx.fillStyle = k === 'idle' ? '#2a2d35' : col; const g = ctx.globalAlpha; ctx.globalAlpha = g * (k === 'idle' ? 1 : fa); ctx.fillRect(xx, yy - 9, 18, 18); ctx.globalAlpha = g;
        ctx.strokeStyle = k === 'idle' ? '#555a66' : col; ctx.setLineDash(k === 'pad' ? [3, 3] : []); ctx.strokeRect(xx, yy - 9, 18, 18); ctx.setLineDash([]);
        drawRich(ctx, t, xx + 26, yy, { size: 14, font: 'sans', color: C.GREY_B });
      });
    }, { opacity: 0 });
    const setStats = (t, lines) => lines.forEach((l, k) => t.set(stat[k], { text: l[0], color: l[1] || C.GREY_A }));

    s.step('<b>(a) Batch size 1.</b> One sequence goes through the GPU at a time: its prompt is prefilled, then its tokens are generated one by one. The next request waits for it to finish.', t => {
      t.set(title, { text: 'batch size 1' }).fadeIn([title, legend]).fadeIn(a, { lag: 0.05 }).fadeIn(queue, { lag: 0.1 }).fadeIn(qLab);
    });
    s.step('<b>(b) Batch size 4.</b> Four sequences run in one forward pass. Their prompts have different lengths, so the short ones are <b>left-padded</b> to six positions, and all four generate together until the longest is done.', t => {
      t.fadeOut([a, queue, qLab], { dur: 0.3 }).set(title, { text: 'batch size 4, left padding' });
      t.then().fadeIn([br, rowLab]).fadeIn(gB.flat(), { lag: 0.006 });
    });
    s.step('Count the slots. 18 prompt tokens and 15 generated tokens are real work. 6 slots are padding and 9 are idle: sequences that finished early still occupy their row. 33 of 48 slots are useful, 69%.', t => {
      setStats(t, [['prompt tokens   18', COL.x], ['generated tokens   15', COL.y], ['padding   6', COL.del], ['idle   9', C.GREY_B], ['useful   33 / 48 = 69%']]);
      t.fadeIn(stat, { lag: 0.15 }).then(0.2).indicate(gB.flat().filter((_, k) => ['pad', 'idle'].includes(B[Math.floor(k / 12)][k % 12])), { lag: 0.01, color: C.WHITE });
    });
    s.step('<b>(c) Similar lengths.</b> If the scheduler groups requests of similar length into the same batch, there is less to pad and fewer early finishers. Here 44 of 48 slots are useful, 92%.', t => {
      t.fadeOut(gB.flat(), { dur: 0.3 }).fadeOut(stat, { dur: 0.3 }).set(title, { text: 'batch size 4, grouped by length' });
      t.then().fadeIn(gC.flat(), { lag: 0.006 });
      setStats(t, [['prompt tokens   22', COL.x], ['generated tokens   22', COL.y], ['padding   2', COL.del], ['idle   2', C.GREY_B], ['useful   44 / 48 = 92%']]);
      t.fadeIn(stat, { lag: 0.1 });
    });
    s.step('<b>(d) Disaggregation.</b> Prefill runs on one engine and decoding on another. Short prompts can then be packed side by side into full rows (six prompts in four rows, one pad), and the decoding engine sees no prefill at all. The price is copying each sequence’s KV cache from the first engine to the second.', t => {
      t.fadeOut([gC.flat(), stat, br, rowLab], { dur: 0.3 }).set(title, { text: 'prefilling and decoding on different engines' });
      t.then().fadeIn([eng, gD1.flat()], { lag: 0.004 }).then(0.2).fadeIn(xfer).then(0.2).fadeIn(gD2.flat(), { lag: 0.004 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: request-level against iteration-level scheduling (Figs. 5.9, 5.10)
  function sceneSched() {
    const s = new Scene('#s-sched');
    // Fig. 5.9: the architecture
    const pool = s.cell(hidden({ x: 70, y: 40, w: 200, h: 56, dash: [4, 4], stroke: COL.x, text: 'request pool  x_{1}, x_{2}, x_{3}, …', font: 'sans', textSize: 15, textColor: COL.x }));
    const sch = s.cell(hidden({ x: 70, y: 200, w: 200, h: 70, stroke: C.WHITE, text: 'Scheduler', font: 'sans', textSize: 18 }));
    const engine = s.cell(hidden({ x: 640, y: 200, w: 220, h: 70, stroke: COL.th, text: 'Inference engine', font: 'sans', textSize: 18, textColor: COL.th }));
    const pred = s.cell(hidden({ x: 70, y: 400, w: 200, h: 56, dash: [4, 4], stroke: COL.y, text: 'predictions  y_{2}, y_{1}, y_{3}, …', font: 'sans', textSize: 15, textColor: COL.y }));
    const ar = [arrow(s, 170, 98, 170, 196), arrow(s, 274, 222, 636, 222), arrow(s, 636, 252, 274, 252), arrow(s, 170, 272, 396, 396 - 0)];
    ar[3] = arrow(s, 170, 272, 170, 396);
    const bt = [lab(s, { x: 455, y: 205, text: 'a batch', size: 15, align: 'center', color: C.GREY_B }), lab(s, { x: 455, y: 275, text: 'the batch after processing', size: 15, align: 'center', color: C.GREY_B })];
    const arch = [pool, sch, engine, pred, ar, bt];
    // Fig. 5.10: two columns of iterations
    const cw = 28, gp = 4, cols = [{ x: 120, name: '(a) request-level scheduling' }, { x: 580, name: '(b) iteration-level scheduling' }];
    const heads = cols.map(c => lab(s, { x: c.x + 110, y: 34, text: c.name, size: 17, align: 'center' }));
    const iterLab = cols.map(c => lab(s, { x: c.x + 96, y: 64, text: '', size: 16, align: 'center', color: COL.cur }));
    // prompts: x1 two tokens, x2 one, x3 three, x4 three; each sequence generates up to 3 tokens
    const prompt = [2, 1, 3, 3], outs = [3, 3, 3, 3];
    const cellAt = (c, r, k) => [cols[c].x + k * (cw + gp), 90 + r * (cw + gp)];
    const mk = (c, r, k, kind, text) => { const [xx, yy] = cellAt(c, r, k); return tokCell(s, xx, yy, cw, cw, kind, text); };
    // per column, per row: list of cells created lazily in order
    const rows = cols.map((_, c) => range(4).map(r => {
      const pr = prompt[r], pads = r < 3 ? 3 - pr : 0;
      return range(3 + 3).map(k => k < pads ? mk(c, r, k, 'pad', '') : k < 3 ? mk(c, r, k, 'x', String(r + 1)) : mk(c, r, k, 'y', String(r + 1)));
    }));
    const rowLab = cols.map((col, c) => range(4).map(r => lab(s, { x: col.x - 8, y: 90 + r * (cw + gp) + cw / 2, text: 'x_{' + (r + 1) + '}', font: 'math', size: 16, color: COL.x, align: 'right' })));
    const arrive = cols.map(c => lab(s, { x: c.x + 110, y: 260, text: 'x_{4} arrives', size: 16, align: 'center', color: COL.x }));
    const wait = lab(s, { x: 230, y: 290, text: 'x_{4} waits: the running batch cannot change', size: 15, align: 'center', color: COL.del });
    const join = lab(s, { x: 690, y: 290, text: 'x_{4} joins at the next iteration', size: 15, align: 'center', color: COL.y });
    const tl = cols.map(c => lab(s, { x: c.x, y: 340, text: '', size: 15, color: C.GREY_A }));
    const tl2 = cols.map(c => lab(s, { x: c.x, y: 368, text: '', size: 15, color: C.GREY_A }));
    const sum = [lab(s, { x: 480, y: 440, text: '', size: 17, align: 'center' }), lab(s, { x: 480, y: 472, text: '', size: 16, align: 'center', color: C.GREY_B })];

    s.step('An inference system has two parts. The <b>scheduler</b> takes requests from a pool and forms batches; the <b>inference engine</b> runs the model on a batch. How often the scheduler is allowed to change the batch is the whole difference between the two strategies that follow.', t => {
      t.fadeIn(arch.flat(), { lag: 0.05 });
    });
    s.step('Three requests are batched. Iteration 1 prefills all three prompts (padded to three positions). Both strategies do the same here.', t => {
      t.fadeOut(arch.flat(), { dur: 0.3 }).then().fadeIn([heads, rowLab[0].slice(0, 3), rowLab[1].slice(0, 3)]);
      [0, 1].forEach(c => { t.set(iterLab[c], { text: 'iteration 1' }).fadeIn(iterLab[c]); range(3).forEach(r => t.fadeIn(rows[c][r].slice(0, 3), { lag: 0.03 })); });
    });
    s.step('Iteration 2 is one decoding step: every sequence gets one new token.', t => {
      [0, 1].forEach(c => { t.set(iterLab[c], { text: 'iteration 2' }); range(3).forEach(r => t.fadeIn(rows[c][r][3])); });
    });
    s.step('Now request x₄ arrives. Under <b>request-level</b> scheduling the batch was handed to the engine as a whole and cannot be changed until it finishes, so x₄ waits. Under <b>iteration-level</b> scheduling the scheduler acts between any two iterations, so x₄ can join at the next one.', t => {
      t.fadeIn(arrive).then(0.3).fadeIn([wait, join]);
    });
    s.step('Iteration 3. On the left, one more decoding step for x₁, x₂, x₃. On the right, the same decoding step, and in the same forward pass the prefill of x₄’s three prompt tokens.', t => {
      t.fadeOut(arrive, { dur: 0.2 });
      [0, 1].forEach(c => { t.set(iterLab[c], { text: 'iteration 3' }); range(3).forEach(r => t.fadeIn(rows[c][r][4])); });
      t.fadeIn(rowLab[1][3]).fadeIn(rows[1][3].slice(0, 3), { lag: 0.05 });
    });
    s.step('Iteration 4. Both batches finish their third token. On the right x₄ has already produced its first token; on the left it has not even been prefilled, and will be put in the next batch.', t => {
      [0, 1].forEach(c => { t.set(iterLab[c], { text: 'iteration 4' }); range(3).forEach(r => t.fadeIn(rows[c][r][5])); });
      t.fadeIn(rows[1][3][3]);
      t.set(tl[0], { text: 'x_{4}: prefill at iteration 5 at the earliest' }).set(tl[1], { text: 'x_{4}: prefilled at 3, first token at 4' }).fadeIn(tl);
      t.set(sum[0], { text: 'iteration-level scheduling cuts x_{4}’s wait from a whole batch to one iteration' }).fadeIn(sum[0]);
      t.set(sum[1], { text: 'the cost: the scheduler must re-plan, and the KV cache must be reorganised, after every iteration' }).fadeIn(sum[1]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: continuous batching, iteration by iteration (Fig. 5.11)
  function sceneCB() {
    const VAR = { waiting: COL.x, batch: COL.y, capacity: COL.cur, finished: COL.del };
    const s = new Scene('#s-cb', { code: { title: 'Continuous batching (one iteration)', lang: 'py', vars: VAR, lines: [
      ['1', 'while requests remain:'],
      ['2', '  while waiting and len(batch) < capacity:'],
      ['3', '    batch.append(waiting.pop(0))'],
      ['4', '  run one iteration on batch:'],
      ['', '    prefill new prompts, decode the rest'],
      ['5', '  finished = [r for r in batch if r ended]'],
      ['6', '  batch = batch − finished'],
    ] } });
    // input / scheduler / output column
    const inBox = s.cell(hidden({ x: 24, y: 40, w: 210, h: 84, radius: 8, stroke: COL.x, text: '', font: 'sans' }));
    const inLab = lab(s, { x: 34, y: 56, text: 'input (waiting)', size: 14, color: COL.x });
    const inTxt = lab(s, { x: 129, y: 94, text: 'x_{1}, x_{2} arrived', size: 17, align: 'center', color: COL.x });
    const sch = s.cell(hidden({ x: 44, y: 180, w: 170, h: 74, stroke: C.WHITE, text: 'Scheduler', font: 'sans', textSize: 18 }));
    const outBox = s.cell(hidden({ x: 24, y: 310, w: 210, h: 84, radius: 8, stroke: COL.y, text: '', font: 'sans' }));
    const outLab = lab(s, { x: 34, y: 326, text: 'output (finished)', size: 14, color: COL.y });
    const outTxt = lab(s, { x: 129, y: 362, text: '', size: 18, align: 'center', color: COL.y, font: 'math' });
    const ar = [arrow(s, 129, 126, 129, 176), arrow(s, 129, 256, 129, 306), arrow(s, 218, 214, 266, 214)];
    const bat = s.cell(hidden({ x: 270, y: 40, w: 670, h: 230, radius: 8, stroke: C.GREY_C, text: '' }));
    const batLab = lab(s, { x: 900, y: 56, text: 'batch', size: 14, color: C.GREY_B, align: 'right' });
    const iter = lab(s, { x: 605, y: 300, text: '', size: 18, align: 'center', color: COL.cur });
    const what = lab(s, { x: 605, y: 330, text: '', size: 16, align: 'center' });
    const cap = lab(s, { x: 605, y: 360, text: 'capacity: 3 sequences', size: 15, align: 'center', color: COL.cur });
    const cw = 34, gp = 4, X0 = 330, Y = r => 82 + r * 58;
    const slotLab = range(3).map(r => lab(s, { x: X0 - 12, y: Y(r) + cw / 2, text: '', size: 17, font: 'math', align: 'right', color: COL.x }));
    const seqLabel = ['x_{1}', 'x_{2}', 'x_{3}', 'x_{4}'];
    const cells = {};                           // seq -> list of cells
    const mkRow = (seq, slot, kinds) => kinds.map((k, j) => tokCell(s, X0 + j * (cw + gp), Y(slot), cw, cw, k, k === 'pad' ? '' : String(seq)));
    // Fig. 5.11: x1 prompt 3, x2 prompt 2 (+1 pad), x3 prompt 2, x4 prompt 3. As drawn in the book, the first
    // generated token appears in the iteration after the prefill.
    cells[1] = mkRow(1, 0, ['x', 'x', 'x', 'y', 'y', 'y', 'y', 'y', 'y', 'y']);
    cells[2] = mkRow(2, 1, ['pad', 'x', 'x', 'y', 'y', 'y', 'y']);
    cells[3] = mkRow(3, 2, ['x', 'x', 'y', 'y', 'y']);
    cells[4] = mkRow(4, 1, ['x', 'x', 'x', 'y']);
    const done = s.cell(hidden({ x: X0 - 4, y: Y(1) - 4, w: 7 * (cw + gp) + 4, h: cw + 8, stroke: COL.del, lineWidth: 2.5, radius: 4 }));
    const frame = [inBox, inLab, inTxt, sch, outBox, outLab, outTxt, ar, bat, batLab, cap];
    const show = (t, seq, from, to) => t.fadeIn(cells[seq].slice(from, to), { lag: 0.05 });

    s.step('The engine on the right holds the batch; the scheduler on the left fills it from the input and empties it into the output. Its capacity here is 3 sequences. Requests x₁ and x₂ have arrived.', { hl: ['1'], tok: [], watch: { capacity: 3 } }, t => {
      t.fadeIn(frame, { lag: 0.03 });
    });
    s.step('<b>Iteration 1.</b> Both requests are admitted, and the iteration prefills their prompts: three tokens for x₁, two (padded to three) for x₂.', { hl: ['2', '3'], tok: ['waiting', 'batch', 'capacity'], watch: { capacity: 3, batch: '[x1, x2]', waiting: '[]' } }, t => {
      t.set(inTxt, { text: '' }).set(iter, { text: 'iteration 1' }).set(what, { text: 'prefilling for x_{1} and x_{2}' }).fadeIn([iter, what]);
      t.set(slotLab[0], { text: seqLabel[0] }).set(slotLab[1], { text: seqLabel[1] }).fadeIn(slotLab.slice(0, 2));
      t.mark();
      t.hl(['4']).tok(['batch']);
      show(t, 1, 0, 3); show(t, 2, 0, 3);
    });
    s.step('<b>Iterations 2 and 3.</b> No one arrives and no one finishes, so the batch is unchanged. Each iteration is one decoding step for x₁ and x₂.', { hl: ['4'], tok: ['batch'], watch: { capacity: 3, batch: '[x1, x2]', waiting: '[]' } }, t => {
      t.set(iter, { text: 'iterations 2, 3' }).set(what, { text: 'one decoding step for x_{1} and x_{2}, twice' });
      show(t, 1, 3, 4); show(t, 2, 3, 4); t.mark(); show(t, 1, 4, 5); show(t, 2, 4, 5);
    });
    s.step('<b>Iteration 4.</b> x₃ has arrived and there is a free slot. The scheduler adds it, and this one iteration does two kinds of work: a decoding step for x₁ and x₂ and the prefill of x₃.', { hl: ['2', '3'], tok: ['waiting', 'batch', 'capacity'], watch: { capacity: 3, batch: '[x1, x2, x3]', waiting: '[]' } }, t => {
      t.set(inTxt, { text: 'x_{3} arrived' }).set(iter, { text: 'iteration 4' }).set(what, { text: 'decoding x_{1}, x_{2} and prefilling x_{3}' }).indicate(inTxt);
      t.mark();
      t.hl(['4']).tok(['batch']).set(inTxt, { text: '' }).set(slotLab[2], { text: seqLabel[2] }).fadeIn(slotLab[2]);
      show(t, 1, 5, 6); show(t, 2, 5, 6); show(t, 3, 0, 2);
    });
    s.step('<b>Iteration 5.</b> One decoding step for all three. x₂ produces its end-of-sequence token: its prediction is complete, and it leaves the batch as output y₂.', { hl: ['5', '6'], tok: ['finished', 'batch'], watch: { capacity: 3, batch: '[x1, x3]', finished: '[x2]' } }, t => {
      t.set(iter, { text: 'iteration 5' }).set(what, { text: 'decoding x_{1}, x_{2}, x_{3}; x_{2} completes' });
      show(t, 1, 6, 7); show(t, 2, 6, 7); show(t, 3, 2, 3);
      t.then(0.2).fadeIn(done).then(0.3).fadeOut([cells[2], done, slotLab[1]], { dur: 0.5 }).set(outTxt, { text: 'y_{2}' }).fadeIn(outTxt);
    });
    s.step('<b>Iteration 6.</b> x₄ and x₅ arrive together. One slot is free, so x₄ takes the place x₂ left and is prefilled while x₁ and x₃ decode. x₅ waits in the input until another sequence finishes.', { hl: ['2', '3'], tok: ['waiting', 'batch', 'capacity'], watch: { capacity: 3, batch: '[x1, x4, x3]', waiting: '[x5]' } }, t => {
      t.set(inTxt, { text: 'x_{4}, x_{5} arrived' }).set(iter, { text: 'iteration 6' }).set(what, { text: 'decoding x_{1}, x_{3} and prefilling x_{4}' }).indicate(inTxt);
      t.mark();
      t.hl(['4']).tok(['batch']).set(inTxt, { text: 'x_{5} waits' }).set(slotLab[1], { text: seqLabel[3] }).fadeIn(slotLab[1]);
      show(t, 1, 7, 8); show(t, 3, 3, 4); show(t, 4, 0, 3);
    });
    s.step('Nothing waited for a whole batch to end: requests joined at the first iteration with room, and x₂’s slot was reused the moment it finished. This is <b>continuous batching</b> (Orca, Yu et al. 2022). Because new prompts are prefilled as soon as they fit, the book calls it prefill-prioritised.', { hl: [], tok: [], watch: { capacity: 3, batch: '[x1, x4, x3]', waiting: '[x5]' } }, t => {
      t.indicate([slotLab[1]]).indicate(inTxt, { color: COL.x });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: PagedAttention (Fig. 5.12)
  function scenePaged() {
    const VAR = { table: COL.kv, free: COL.y, n: COL.cur, block: C.GREY_B };
    const s = new Scene('#s-paged', { code: { title: 'PagedKV.append (code below)', lang: 'py', vars: VAR, lines: [
      ['1', 'n = length[seq]'],
      ['2', 'if n % block == 0:'],
      ['3', '  table[seq].append(free.pop())'],
      ['4', 'b, off = table[seq][n // block], n % block'],
      ['5', 'K[b, off], V[b, off] = k, v'],
      ['6', 'length[seq] = n + 1'],
    ] } });
    const s1 = ['⟨SOS⟩', 'I', 'think', 'this', 'movie', 'is', 'better'], s2 = ['⟨SOS⟩', 'I', 'really', 'like'];
    const lw = 54, lx = 40;
    const L1 = s1.map((w, i) => box(s, { x: lx + i * (lw + 3), y: 60, w: lw, h: 30, text: w, textSize: 13, stroke: COL.x, fill: COL.x, fillOpacity: 0.15 }));
    const L2 = s2.map((w, i) => box(s, { x: lx + i * (lw + 3), y: 130, w: lw, h: 30, text: w, textSize: 13, stroke: COL.x, fill: COL.x, fillOpacity: 0.15 }));
    const n1 = box(s, { x: lx + 7 * (lw + 3), y: 60, w: lw, h: 30, text: 'than', textSize: 13, stroke: COL.y, fill: COL.y, fillOpacity: 0.2 });
    const n2 = box(s, { x: lx + 4 * (lw + 3), y: 130, w: lw, h: 30, text: 'reading', textSize: 13, stroke: COL.y, fill: COL.y, fillOpacity: 0.2 });
    const sl = [lab(s, { x: lx, y: 42, text: 'sequence 1', size: 15 }), lab(s, { x: lx, y: 112, text: 'sequence 2', size: 15 })];
    // physical memory: 10 rows, a row is one block of 4 slots
    const MX = 590, MY = 60, sw = 74, sh = 30, rg = 6;
    const slotXY = (r, c) => [MX + c * (sw + 3), MY + r * (sh + rg)];
    const other = [0, 2, 4];
    const mem = range(10).map(r => range(4).map(c => { const [x, y] = slotXY(r, c); return s.cell(hidden({ x, y, w: sw, h: sh, radius: 2, stroke: C.GREY_D, lineWidth: 1, fill: other.includes(r) ? '#555a66' : '#000000', fillOpacity: other.includes(r) ? 0.7 : 0, text: other.includes(r) ? 'other' : '', font: 'sans', textSize: 13, textColor: C.GREY_B })); }));
    const rowNo = range(10).map(r => lab(s, { x: MX - 8, y: MY + r * (sh + rg) + sh / 2, text: String(r), size: 13, color: C.GREY_C, align: 'right' }));
    const mHead = lab(s, { x: MX + 150, y: 40, text: 'physical memory: 10 blocks of 4 slots', size: 15, align: 'center', color: C.GREY_B });
    const put = (r, c, text, col, o = {}) => { const [x, y] = slotXY(r, c); return s.cell(hidden(Object.assign({ x: x + 2, y: y + 2, w: sw - 4, h: sh - 4, radius: 2, stroke: col, fill: col, fillOpacity: 0.35, text, font: 'sans', textSize: 13 }, o))); };
    // (b) contiguous: two adjacent rows reserved per sequence, sequence 2 left-padded
    const cont1 = s1.concat(['']).map((w, i) => put(5 + Math.floor(i / 4), i % 4, w, COL.kv, w ? {} : { fillOpacity: 0.05, dash: [3, 3] }));
    const cont2 = ['⟨pad⟩', '⟨pad⟩', '⟨pad⟩'].concat(s2, ['']).map((w, i) => put(7 + Math.floor(i / 4), i % 4, w, w.startsWith('⟨pad') ? COL.del : COL.kv, w ? {} : { fillOpacity: 0.05, dash: [3, 3] }));
    const res = [s.cell(hidden({ x: MX - 4, y: slotXY(5, 0)[1] - 3, w: 4 * (sw + 3) + 5, h: 2 * (sh + rg), stroke: COL.kv, lineWidth: 2, radius: 4 })),
      s.cell(hidden({ x: MX - 4, y: slotXY(7, 0)[1] - 3, w: 4 * (sw + 3) + 5, h: 2 * (sh + rg), stroke: COL.kv, lineWidth: 2, radius: 4 }))];
    const freeMark = [1, 3, 9].map(r => s.cell(hidden({ x: MX - 4, y: slotXY(r, 0)[1] - 3, w: 4 * (sw + 3) + 5, h: sh + 6, stroke: COL.del, lineWidth: 2, radius: 4, dash: [5, 4] })));
    // (c) paged: free list [9 .. 1] popped from the end gives 1, 3, 5, 6, ...
    const pg1 = s1.map((w, i) => put([1, 3][Math.floor(i / 4)], i % 4, w, COL.kv));
    const pg2 = s2.map((w, i) => put(5, i, w, COL.kv));
    const pgThan = put(3, 3, 'than', COL.y), pgRead = put(6, 0, 'reading', COL.y);
    const tbl = lab(s, { x: 40, y: 250, text: '', size: 16, color: COL.kv, font: 'sans' });
    const tbl2 = lab(s, { x: 40, y: 280, text: '', size: 16, color: COL.kv, font: 'sans' });
    const freeT = lab(s, { x: 40, y: 310, text: '', size: 16, color: COL.y });
    const msg = lab(s, { x: 40, y: 380, text: '', size: 16 });
    const msg2 = lab(s, { x: 40, y: 410, text: '', size: 16, color: C.GREY_B });
    const lines = s.custom((ctx, p) => {
      const pairs = [[L1[0], 1], [L1[4], 3], [L2[0], 5]];
      for (const [cellObj, r] of pairs) {
        const [x, y] = slotXY(r, 0), c0 = cellObj.cur;
        ctx.globalAlpha *= 0.7; arrowTo(ctx, c0.x + c0.w / 2, c0.y + c0.h, x - 22, y + sh / 2, COL.kv, 1.5, 7); ctx.globalAlpha /= 0.7;
      }
    }, { opacity: 0 });

    s.step('Two sequences in a batch (Fig. 5.12a). Their keys and values must be kept for every later step. On the right is GPU memory as blocks of 4 slots; blocks 0, 2 and 4 are already held by other requests, so the free memory is in pieces.', { hl: [], tok: [] }, t => {
      t.fadeIn([sl, L1, L2]).fadeIn([mem.flat(), rowNo, mHead], { lag: 0.003 });
    });
    s.step('<b>Standard allocation</b> stores each sequence’s cache in one contiguous region, sized for the longest it may grow. Each sequence gets two adjacent blocks; the only adjacent free pair is 5–6 and 7–8. Sequence 2 is also left-padded, so its region carries three pads.', { hl: [], tok: [] }, t => {
      t.fadeIn(res, { lag: 0.2 }).fadeIn(cont1, { lag: 0.04 }).fadeIn(cont2, { lag: 0.04 });
    });
    s.step('A third request needs two adjacent blocks. Blocks 1, 3 and 9 are free, 12 slots in all, but no two of them are adjacent, so it cannot be admitted. That is <b>external fragmentation</b>; the empty and padded slots inside the reservations are <b>internal</b> fragmentation.', { hl: [], tok: [] }, t => {
      t.fadeIn(freeMark, { lag: 0.15 }).set(msg, { text: 'free: 12 slots, but no 2 adjacent blocks → request 3 waits', color: COL.del }).fadeIn(msg);
    });
    s.step('<b>PagedAttention</b> drops the requirement that a cache be contiguous. Each sequence has a <b>block table</b> listing its blocks in order, and a block can be any free one. No padding is needed either.', { hl: ['1', '2', '3'], tok: ['table', 'free'], watch: { block: 4 } }, t => {
      t.fadeOut([res, cont1, cont2, freeMark, msg], { dur: 0.4 }).then();
      t.set(tbl, { text: 'table[1] = [1, 3]' }).set(tbl2, { text: 'table[2] = [5]' }).set(freeT, { text: 'free = [9, 8, 7, 6]' });
      t.fadeIn(pg1.slice(0, 4), { lag: 0.04 }).fadeIn(pg2, { lag: 0.04 }).then(0.1).fadeIn(pg1.slice(4), { lag: 0.04 }).fadeIn([tbl, tbl2, freeT, lines]);
    });
    s.step('Sequence 1 generates “than”. It holds 7 tokens, and 7 is not a multiple of 4, so its last block (block 3) has room: the token goes to slot 3 of block 3.', { hl: ['1', '4', '5', '6'], tok: ['n', 'block', 'table'], watch: { block: 4, n: 7 }, trace: 'b, off = table[1][7 // 4], 7 % 4 = 3, 3' }, t => {
      t.fadeIn(n1).then(0.2).fadeIn(pgThan).indicate(pgThan);
    });
    s.step('Sequence 2 generates “reading”. It holds 4 tokens, a multiple of 4, so its last block is full: a new block is popped from the free list, block 6.', { hl: ['1', '2', '3', '4', '5'], tok: ['n', 'block', 'table', 'free'], watch: { block: 4, n: 4 }, trace: 'table[2].append(free.pop()) → [5, 6]' }, t => {
      t.fadeIn(n2).set(tbl2, { text: 'table[2] = [5, 6]' }).set(freeT, { text: 'free = [9, 8, 7]' }).then(0.2).fadeIn(pgRead).indicate([pgRead, tbl2]);
    });
    s.step('Waste is now at most the unused part of each sequence’s last block, and any free block serves any request: the third request takes blocks 7 and 8, or 7 and 9. To compute attention the kernel reads keys and values through the block table.', { hl: [], tok: [], trace: '' }, t => {
      t.set(msg, { text: 'request 3 fits in any two free blocks', color: COL.y }).set(msg2, { text: 'attention reads table[1] = [1, 3] in order' }).fadeIn([msg, msg2]);
      t.indicate([mem[1][0], mem[3][0]], { color: COL.kv });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: chunked prefilling (Fig. 5.13), with measured iteration times
  function sceneChunk() {
    const s = new Scene('#s-chunk');
    const abc = (D.cost && D.cost.abc) || [0.0022, 0.001, 1.0e-5, 2.0e-5];
    const ms = (P, Dd) => 1000 * Math.max(abc[0], abc[1] + abc[2] * P + abc[3] * Dd);
    const P1 = 1536, P2 = 256, CH = 512;
    // (a) iteration-level: iter1 P21; iter2 P11 + D21; iter3.. D1k + D2k
    const A = [{ items: [['2', 'P_{21}', 'x']], t: ms(P2, 0) }, { items: [['1', 'P_{11}', 'x'], ['2', 'D_{21}', 'y']], t: ms(P1, 1) }];
    for (let k = 1; k <= 3; k++) A.push({ items: [['1', 'D_{1' + k + '}', 'y'], ['2', 'D_{2' + (k + 1) + '}', 'y']], t: ms(0, 2) });
    const Bc = [{ items: [['2', 'P_{21}', 'x']], t: ms(P2, 0) }];
    for (let k = 1; k <= 3; k++) Bc.push({ items: [['1', 'P_{1' + k + '}', 'x'], ['2', 'D_{2' + k + '}', 'y']], t: ms(CH, 1) });
    for (let k = 1; k <= 1; k++) Bc.push({ items: [['1', 'D_{1' + k + '}', 'y'], ['2', 'D_{24}', 'y']], t: ms(0, 2) });
    const total = Math.max(A.reduce((p, x) => p + x.t, 0), Bc.reduce((p, x) => p + x.t, 0));
    const X0 = 150, WID = 770, sc = WID / total;
    const tracks = [{ y: 90, it: A, name: '(a) iteration-level, prefill in one go' }, { y: 300, it: Bc, name: '(b) chunked prefilling, 512 tokens per chunk' }];
    const objs = tracks.map(tr => {
      let t0 = 0;
      return tr.it.map((it, k) => {
        const x = X0 + t0 * sc, w = it.t * sc;
        const o = { t0, t1: t0 + it.t, cells: it.items.map(([seq, text, kind]) => tokCell(s, x + 2, tr.y + (seq === '1' ? 30 : 76), Math.max(10, w - 4), 36, kind, text, { font: 'math', textSize: 15 })),
          sep: s.line(hidden({ x1: x, x2: x, y1: tr.y + 22, y2: tr.y + 122, color: C.GREY_D, width: 1, dash: [3, 3] })) };
        t0 += it.t;
        return o;
      });
    });
    const names = tracks.map(tr => lab(s, { x: X0, y: tr.y, text: tr.name, size: 16 }));
    const rowsL = tracks.map(tr => [lab(s, { x: X0 - 12, y: tr.y + 48, text: 'sequence 1', size: 14, align: 'right', color: C.GREY_B }), lab(s, { x: X0 - 12, y: tr.y + 94, text: 'sequence 2', size: 14, align: 'right', color: C.GREY_B })]);
    const axisT = [0, 5, 10, 15, 20, 25, 30, 35, 40].filter(v => v <= total);
    const axis = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(X0, 500); ctx.lineTo(X0 + WID, 500); ctx.stroke();
      for (const v of axisT) { ctx.beginPath(); ctx.moveTo(X0 + v * sc, 500); ctx.lineTo(X0 + v * sc, 505); ctx.stroke(); drawRich(ctx, v + ' ms', X0 + v * sc, 518, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' }); }
    }, { opacity: 0 });
    const gapA = A[1].t, gapB = Bc[1].t;
    const tD22a = A[0].t + A[1].t + A[2].t, tD22b = Bc[0].t + Bc[1].t + Bc[2].t;
    const first1a = A[0].t + A[1].t, first1b = Bc[0].t + Bc[1].t + Bc[2].t + Bc[3].t;
    const gapLine = (tr, t0, t1, col, text) => s.custom(ctx => {
      const y = tracks[tr].y + 134, x1 = X0 + t0 * sc, x2 = X0 + t1 * sc;
      ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x1, y - 5); ctx.lineTo(x1, y + 5); ctx.moveTo(x1, y); ctx.lineTo(x2, y); ctx.moveTo(x2, y - 5); ctx.lineTo(x2, y + 5); ctx.stroke();
      drawRich(ctx, text, (x1 + x2) / 2, y + 16, { size: 14, font: 'sans', color: col, align: 'center' });
    }, { opacity: 0 });
    const ga = gapLine(0, A[0].t, A[0].t + A[1].t, COL.del, `sequence 2 waits ${gapA.toFixed(1)} ms for its next token`);
    const gb = gapLine(1, Bc[0].t, Bc[0].t + Bc[1].t, COL.y, `${gapB.toFixed(1)} ms between tokens`);
    const delta1 = lab(s, { x: 920, y: 66, text: `seq 1 prefill ends: ${first1a.toFixed(1)} ms → ${first1b.toFixed(1)} ms (+${(first1b - first1a).toFixed(1)} ms)`, size: 14, color: COL.cur, align: 'right' });
    const cost = abc.map(v => v);
    s.step(`Sequence 2 (a 256-token prompt) is decoding when sequence 1 arrives with a 1,536-token prompt. Box widths are iteration times from the cost model fitted to the GPU measurements below: at least ${(1000 * cost[0]).toFixed(1)} ms, and above that ${(1000 * cost[1]).toFixed(1)} ms plus ${(1e6 * cost[2]).toFixed(1)} µs per prefill token plus ${(1e6 * cost[3]).toFixed(1)} µs per decoding sequence.`, t => {
      t.fadeIn([names, rowsL, axis]).fadeIn(objs.flat().map(o => [o.cells, o.sep]).flat(2), { lag: 0.01 });
    });
    s.step(`<b>(a)</b> With the whole prompt prefilled in one iteration, that iteration is long, and sequence 2’s decoding step D<sub>21</sub> is inside it. Its next token D<sub>22</sub> must wait until the iteration ends: a gap of ${gapA.toFixed(1)} ms in the middle of its output.`, t => {
      t.fadeIn(ga).indicate(objs[0][2].cells[1], { color: COL.del });
    });
    s.step(`<b>(b)</b> Chunked prefilling splits the prompt into three chunks of 512 tokens, P<sub>11</sub>, P<sub>12</sub>, P<sub>13</sub>, one per iteration, with a decoding step of sequence 2 in each. Sequence 2 now gets a token every ${gapB.toFixed(1)} ms; D<sub>22</sub> arrives at ${tD22b.toFixed(1)} ms instead of ${tD22a.toFixed(1)} ms.`, t => {
      t.fadeIn(gb).indicate(objs[1][2].cells[1], { color: COL.y });
    });
    s.step(`The price is paid by sequence 1. Its prefill now takes three iterations, each with its own fixed overhead and a decoding step of sequence 2, so it ends at ${first1b.toFixed(1)} ms instead of ${first1a.toFixed(1)} ms, and its first token D<sub>11</sub> comes that much later. The chunk size sets the balance between the two sequences.`, t => {
      t.fadeIn(delta1).indicate([objs[0][1].cells[0], objs[1][3].cells[0]], { color: COL.cur });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: parallelism for inference (Section 5.2.3)
  function scenePar() {
    const s = new Scene('#s-par', { height: 470 });
    const title = lab(s, { x: 480, y: 30, text: '', size: 18, align: 'center' });
    const gpu = (x, y, w, h, name) => [s.cell(hidden({ x, y, w, h, radius: 10, stroke: C.GREY_C, dash: [5, 4] })), lab(s, { x: x + 10, y: y + 14, text: name, size: 13, color: C.GREY_B })];
    // tensor parallel
    const g0 = gpu(80, 70, 360, 260, 'GPU 0'), g1 = gpu(520, 70, 360, 260, 'GPU 1');
    const xin = [box(s, { x: 110, y: 160, w: 60, h: 40, text: 'h', font: 'math', textSize: 20, stroke: COL.h, textColor: COL.h }), box(s, { x: 550, y: 160, w: 60, h: 40, text: 'h', font: 'math', textSize: 20, stroke: COL.h, textColor: COL.h })];
    const W = [box(s, { x: 210, y: 120, w: 90, h: 120, text: 'W[:, :half]', textSize: 14, stroke: COL.th, textColor: COL.th }), box(s, { x: 650, y: 120, w: 90, h: 120, text: 'W[:, half:]', textSize: 14, stroke: COL.th, textColor: COL.th })];
    const part = [box(s, { x: 330, y: 160, w: 90, h: 40, text: 'part 0', textSize: 14, stroke: COL.h }), box(s, { x: 770, y: 160, w: 90, h: 40, text: 'part 1', textSize: 14, stroke: COL.h })];
    const allr = s.custom(ctx => {
      ctx.strokeStyle = COL.cur; ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.beginPath(); ctx.moveTo(375, 202); ctx.quadraticCurveTo(595, 330, 815, 202); ctx.stroke(); ctx.setLineDash([]);
      drawRich(ctx, 'the parts are exchanged between the GPUs in every layer', 480, 370, { size: 15, font: 'sans', color: COL.cur, align: 'center' });
    }, { opacity: 0 });
    const flow = [arrow(s, 172, 180, 206, 180, COL.h), arrow(s, 302, 180, 326, 180, COL.h), arrow(s, 612, 180, 646, 180, COL.h), arrow(s, 742, 180, 766, 180, COL.h)];
    const tp = [g0, g1, xin, W, part, flow];
    // pipeline
    const st = [box(s, { x: 120, y: 110, w: 280, h: 60, text: 'layers 1–12', textSize: 16, stroke: COL.th, textColor: COL.th }), box(s, { x: 560, y: 110, w: 280, h: 60, text: 'layers 13–24', textSize: 16, stroke: COL.th, textColor: COL.th })];
    const pa = arrow(s, 404, 140, 556, 140, COL.h);
    const pnote = lab(s, { x: 480, y: 120, text: 'h', font: 'math', size: 18, color: COL.h, align: 'center' });
    const mb = range(4).map(k => [box(s, { x: 120 + k * 70, y: 220, w: 64, h: 34, text: 'b' + (k + 1), textSize: 14, stroke: COL.x }), box(s, { x: 560 + (k + 1) * 70 - 70, y: 270, w: 64, h: 34, text: 'b' + (k + 1), textSize: 14, stroke: COL.x })]);
    const bubble = lab(s, { x: 480, y: 340, text: 'a request still passes through every stage in turn: pipelines raise throughput, not single-request latency', size: 15, align: 'center', color: C.GREY_B });
    // experts
    const router = box(s, { x: 400, y: 80, w: 160, h: 44, text: 'router', textSize: 16, stroke: C.WHITE });
    const ex = range(4).map(k => box(s, { x: 90 + k * 210, y: 230, w: 150, h: 50, text: `expert ${k + 1} (GPU ${k})`, textSize: 14, stroke: COL.th, textColor: COL.th }));
    const loads = [9, 2, 3, 2];
    const ea = range(4).map(k => arrow(s, 480, 126, 165 + k * 210, 226, COL.x, { w: 1 + loads[k] * 0.6 }));
    const lt = range(4).map(k => lab(s, { x: 165 + k * 210, y: 300, text: `${loads[k]} tokens`, size: 15, align: 'center', color: k === 0 ? COL.del : C.GREY_B }));
    const imb = lab(s, { x: 480, y: 350, text: 'the step waits for the busiest device: load balance decides the speed', size: 15, align: 'center', color: COL.del });

    s.step('<b>Tensor parallelism.</b> One layer’s weight matrix is split by columns across two GPUs. Both get the same input <b>h</b>, each multiplies by its half, and the halves are combined. Every layer needs this exchange, so it pays only with fast links between the GPUs.', t => {
      t.set(title, { text: 'tensor parallelism: split each layer' }).fadeIn([title, tp.flat()], { lag: 0.03 }).then(0.2).fadeIn(allr);
    });
    s.step('<b>Pipeline parallelism.</b> The layers are split instead: the first GPU runs layers 1–12 and hands the hidden state to the second. With several batches in flight both GPUs stay busy.', t => {
      t.fadeOut([tp.flat(), allr], { dur: 0.3 }).set(title, { text: 'pipeline parallelism: split the layers' }).then();
      t.fadeIn([st, pa, pnote]).fadeIn(mb.flat(), { lag: 0.08 }).then(0.2).fadeIn(bubble);
    });
    s.step('<b>Expert parallelism.</b> In a mixture-of-experts model each expert can live on its own device, and a router sends each token to its experts. Real traffic is uneven: here one expert gets 9 of 16 tokens, and the whole step waits for it. The book’s point about load balancing applies at every level, from experts to whole replicas.', t => {
      t.fadeOut([st, pa, pnote, mb.flat(), bubble], { dur: 0.3 }).set(title, { text: 'expert parallelism: one expert per device' }).then();
      t.fadeIn([router, ex]).fadeIn(ea, { lag: 0.1 }).fadeIn(lt).then(0.2).fadeIn(imb);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: inference-time scaling (Fig. 5.14 and the four kinds)
  function sceneScaling() {
    const s = new Scene('#s-scaling', { poster: 2 });
    const A = axes(s, { x: 80, y: 60, w: 380, h: 360, xr: [0, 10], yr: [0, 10], xticks: [], yticks: [], xlabel: 'compute', ylabel: 'performance', ylabelGap: 24, grid: false });
    const pre = A.curve(x => 0.42 * x, { color: COL.th, n: 50 });
    const preC = A.curve([[0, 0], [3, 1.26]], { color: COL.th });
    const preD = A.curve([[3, 1.26], [7, 2.9]], { color: COL.th, dash: [6, 6], width: 2 });
    const ft = A.curve(x => (x < 3 ? NaN : 1.26 + 2.4 * (1 / (1 + Math.exp(-(x - 4) * 2.2))) - 0.1 * 0), { color: COL.th, n: 80 });
    const ftC = A.curve(range(31).map(i => { const x = 3 + i * 0.1; return [x, 1.26 + 2.2 / (1 + Math.exp(-(x - 4.1) * 3)) + 0.15 * (x - 3)]; }), { color: COL.th });
    const ftD = A.curve([[6, 3.93], [8.5, 5.0]], { color: COL.th, dash: [6, 6], width: 2 });
    const itC = A.curve(range(31).map(i => { const x = 6 + i * 0.1; return [x, 3.9 + 2.6 / (1 + Math.exp(-(x - 7.0) * 3)) + 0.1 * (x - 6)]; }), { color: COL.cur });
    const itD = A.curve([[9, 6.85], [10, 7.5]], { color: COL.cur, dash: [6, 6], width: 2 });
    void pre; void ft;
    const tl = [lab(s, { x: A.X(3.2), y: A.Y(0.9), text: 'pre-training scaling', size: 15, color: COL.th }), lab(s, { x: A.X(6.2), y: A.Y(3.4), text: 'fine-tuning scaling', size: 15, color: COL.th }),
      lab(s, { x: A.X(5.2), y: A.Y(7.6), text: 'inference-time scaling', size: 15, color: COL.cur })];
    const note = lab(s, { x: 270, y: 506, text: 'a schematic, as in the book (after Briski 2025): no data behind the curves', size: 14, color: C.GREY_C, align: 'center' });
    const cards = [
      ['Context scaling', 'more input: few-shot examples, chain of thought, retrieved documents (Chapters 2, 3)', COL.x],
      ['Search scaling', 'a wider or longer search while decoding: beam width, tree search', COL.th],
      ['Output ensembling', 'several outputs from one or more models, averaged or voted on', COL.y],
      ['Thinking paths', 'generate reasoning paths and verify them, step by step or whole', COL.r],
    ].map(([h, b, col], k) => [s.cell(hidden({ x: 540, y: 60 + k * 112, w: 390, h: 96, radius: 8, stroke: col, fill: col, fillOpacity: 0.08 })),
      lab(s, { x: 556, y: 84 + k * 112, text: h, size: 17, color: col }), lab(s, { x: 556, y: 116 + k * 112, text: b.length > 52 ? b.slice(0, b.lastIndexOf(' ', 52)) : b, size: 14, color: C.GREY_A }),
      lab(s, { x: 556, y: 138 + k * 112, text: b.length > 52 ? b.slice(b.lastIndexOf(' ', 52) + 1) : '', size: 14, color: C.GREY_A })]);

    s.step('Fig. 5.14 is a sketch of the idea. Pre-training improves a model by spending compute on its parameters, and the curve flattens as that gets expensive.', t => {
      t.fadeIn(A.frame).set(preC, { opacity: 1 }).to(preC, { u: 1 }, { dur: 0.8 }).then().set(preD, { opacity: 0.6 }).to(preD, { u: 1 }, { dur: 0.6 }).fadeIn([tl[0], note]);
    });
    s.step('Fine-tuning spends more compute after pre-training, still on the parameters, and lifts the curve again.', t => {
      t.set(ftC, { opacity: 1 }).to(ftC, { u: 1 }, { dur: 0.8 }).then().set(ftD, { opacity: 0.6 }).to(ftD, { u: 1 }, { dur: 0.6 }).fadeIn(tl[1]);
    });
    s.step('<b>Inference-time scaling</b> spends compute when the model is used, with no change to its parameters: more tokens of input, more search, more samples, longer reasoning.', t => {
      t.set(itC, { opacity: 1 }).to(itC, { u: 1 }, { dur: 0.8 }).then().set(itD, { opacity: 0.6 }).to(itD, { u: 1 }, { dur: 0.6 }).fadeIn(tl[2]);
    });
    s.step('The book sorts the methods into four kinds. <b>Context scaling</b> enlarges the input. Chapters 2 and 3 covered it: few-shot prompts, chain of thought, retrieval, long context. Longer inputs cost compute and can bury the useful part (“lost in the middle”).', t => t.fadeIn(cards[0], { lag: 0.05 }));
    s.step('<b>Search scaling</b> enlarges the search while decoding: a wider beam, or a tree of partial solutions explored with scores. Each step up in width costs proportionally more and returns less.', t => t.fadeIn(cards[1], { lag: 0.05 }));
    s.step('<b>Output ensembling</b> combines several outputs, and <b>generating and verifying thinking paths</b> searches over whole reasoning paths with a verifier. The rest of this page takes these two in turn.', t => t.fadeIn(cards[2], { lag: 0.05 }).fadeIn(cards[3], { lag: 0.05 }));
    s.done();
  }

  // ------------------------------------------------------------------ scene 9: output ensembling (Section 5.3.3)
  function sceneEnsemble() {
    const s = new Scene('#s-ensemble');
    const toks = ['Paris', 'Lyon', 'Nice', 'Rome'];
    const P = [[0.30, 0.45, 0.15, 0.10], [0.50, 0.30, 0.15, 0.05], [0.55, 0.20, 0.15, 0.10]];
    const avg = toks.map((_, j) => (P[0][j] + P[1][j] + P[2][j]) / 3);
    const names = ['model A', 'model B', 'model C'];
    const bw = 34, unit = 210, base = 300;
    const panel = (k, x0, col) => toks.map((tk, j) => Companion.bar(s, { x: x0 + j * (bw + 10), y0: base, w: bw, unit, v: k < 3 ? P[k][j] : avg[j], color: col, label: v => v.toFixed(2), size: 13 }));
    const X = [40, 250, 460, 700];
    const bars = [panel(0, X[0], COL.th), panel(1, X[1], COL.th), panel(2, X[2], COL.th), panel(3, X[3], COL.cur)];
    const xl = X.map(x0 => toks.map((tk, j) => lab(s, { x: x0 + j * (bw + 10) + bw / 2, y: base + 16, text: tk, size: 13, align: 'center', color: C.GREY_B })));
    const nl = names.concat(['average']).map((n, k) => lab(s, { x: X[k] + 2 * (bw + 10) - 5, y: 70, text: n, size: 16, align: 'center', color: k < 3 ? COL.th : COL.cur }));
    const pick = range(3).map(k => lab(s, { x: X[k] + 2 * (bw + 10) - 5, y: 350, text: 'argmax: ' + toks[P[k].indexOf(Math.max(...P[k]))], size: 14, align: 'center' }));
    const pickAvg = lab(s, { x: X[3] + 2 * (bw + 10) - 5, y: 350, text: `argmax: ${toks[avg.indexOf(Math.max(...avg))]} (${Math.max(...avg).toFixed(3)})`, size: 14, align: 'center', color: COL.cur });
    const plus = [lab(s, { x: 220, y: 200, text: '+', size: 26, align: 'center' }), lab(s, { x: 430, y: 200, text: '+', size: 26, align: 'center' }), lab(s, { x: 660, y: 200, text: '÷ 3 =', size: 22, align: 'center' })];
    const vote = lab(s, { x: 480, y: 410, text: '', size: 17, align: 'center' });
    const div = lab(s, { x: 480, y: 450, text: '', size: 16, align: 'center', color: C.GREY_B });
    const div2 = lab(s, { x: 480, y: 480, text: '', size: 16, align: 'center', color: C.GREY_B });
    s.step('Three models give their next-token distributions for “The capital of France is”. Model A puts most of its mass on the wrong city; models B and C get it right.', t => {
      t.fadeIn([nl.slice(0, 3), xl.slice(0, 3)]).fadeIn(bars.slice(0, 3).flat(), { lag: 0.04 }).then(0.2).fadeIn(pick);
    });
    s.step(`The simplest ensemble averages the distributions and picks the best token from the average. Here the average favours Paris, ${avg[0].toFixed(3)} against ${avg[1].toFixed(3)} for Lyon, so model A’s mistake is outvoted.`, t => {
      t.fadeIn([plus, nl[3], xl[3]]).fadeIn(bars[3], { lag: 0.05 }).then(0.2).fadeIn(pickAvg);
    });
    s.step('Treated as a discrete decision, the same ensemble is a <b>majority vote</b>: A says Lyon, B and C say Paris, and Paris wins 2 to 1. For whole answers, such as the final number of a maths solution, voting is what is used, because complete answers have no shared distribution to average.', t => {
      t.set(vote, { text: 'majority vote: Lyon 1, Paris 2 → Paris' }).fadeIn(vote);
    });
    s.step('An ensemble helps only where the members disagree, and only if the errors are not shared. Three copies of model A would vote Lyon three times. That is why the book recommends diverse models, and why returns shrink as members are added.', t => {
      t.set(div, { text: 'the gain comes from members whose errors differ' }).set(div2, { text: 'copies of one model add cost and no information' }).fadeIn([div, div2]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 10: solution-level search with a verifier (Figs. 5.15, 5.16; Eqs. 5.37-5.40)
  function sceneSolution() {
    const VAR = { x: COL.x, K: COL.cur, D_c: COL.y, V: COL.r, y_hat: COL.y };
    const s = new Scene('#s-solution', { code: { title: 'Best-of-K with a verifier (5.38–5.39)', lang: 'py', vars: VAR, lines: [
      ['1', 'D_c = [sample(x) for _ in range(K)]'],
      ['', '# (5.38) K independent solutions'],
      ['2', 'scores = [V(y) for y in D_c]'],
      ['', '# the verifier scores each one'],
      ['3', 'y_hat = D_c[argmax(scores)]'],
      ['', '# (5.39)'],
    ] } });
    const E = (D.scaling && D.scaling.example) || null;
    // Fig. 5.15: the book's worked path, checked by complex arithmetic
    const steps = [['a_{1}', '2(3+6i) = 6+12i'], ['a_{2}', '(5−4i) − (6+12i)'], ['a_{3}', '5−4i−6−12i = −1−16i'], ['a_{4}', 'The answer is −1−16i']];
    const prob = lab(s, { x: 30, y: 30, text: 'x: express (5 − 4i) − 2(3 + 6i) as a complex number', size: 16, color: COL.x });
    const st = steps.map(([a, txt], k) => [box(s, { x: 60, y: 60 + k * 46, w: 300, h: 36, text: txt, textSize: 15, font: 'sans', stroke: COL.y }), lab(s, { x: 48, y: 78 + k * 46, text: a, font: 'math', size: 17, align: 'right', color: COL.y })]);
    const yl = lab(s, { x: 380, y: 140, text: 'y = (a_{1}, …, a_{nr})   (5.37)', font: 'math', size: 17, color: COL.y });
    // parallel scaling on a real GSM8K problem: the first problem of the test split, all 16 measured samples
    let cand = null, pickK = 0, question = '';
    if (E) {
      cand = E.answers.map((a, i) => ({ a, ok: a !== null && Math.abs(a - E.gold) < 1e-6, v: E.rm[i] }));
      pickK = cand.reduce((b, c, i) => (c.v > cand[b].v ? i : b), 0);
      question = E.question.replace(/\s+/g, ' ');
    }
    const short = v => (Math.abs(v) >= 10000 ? num(v / 1000) + 'k' : num(v));   // 245000 → 245k, to fit a card
    const qx = lab(s, { x: 30, y: 30, text: '', size: 15, color: COL.x });
    const qx2 = lab(s, { x: 30, y: 52, text: '', size: 15, color: COL.x });
    const CX = 52, CW = 50, CG = 4.5, CY = 104;
    const cards = (cand || []).map((c, i) => box(s, { x: CX + i * (CW + CG), y: CY, w: CW, h: 36, text: c.a === null ? '—' : short(c.a), textSize: 14, stroke: COL.y, fill: COL.y, fillOpacity: 0.1 }));
    const ylab = (cand || []).map((c, i) => lab(s, { x: CX + i * (CW + CG) + CW / 2, y: CY - 12, text: 'y_{' + (i + 1) + '}', font: 'math', size: 14, align: 'center', color: COL.y }));
    const vmax = cand ? Math.max(...cand.map(c => Math.abs(c.v))) : 1, Y0 = 290;
    const vb = (cand || []).map((c, i) => Companion.bar(s, { x: CX + i * (CW + CG) + 9, y0: Y0, w: CW - 18, unit: 100 / vmax, v: c.v, color: COL.r, label: v => f1(v), size: 13 }));
    const vAxis = s.line(hidden({ x1: CX - 6, x2: CX + 16 * (CW + CG), y1: Y0, y2: Y0, color: C.GREY_C, width: 1 }));
    const vLab = lab(s, { x: 14, y: Y0, text: 'V(y)', font: 'math', size: 17, color: COL.r });
    const okMarks = (cand || []).map((c, i) => lab(s, { x: CX + i * (CW + CG) + CW / 2, y: 418, text: c.ok ? '✓' : '✗', size: 16, align: 'center', color: c.ok ? COL.y : COL.del }));
    const voteT = lab(s, { x: 30, y: 452, text: '', size: 16 });
    const seqT = lab(s, { x: 30, y: 490, text: '', size: 16, color: C.GREY_B });
    const meas = D.scaling;
    const nAns = cand ? cand.length : 0;
    const counts = {};
    (cand || []).forEach(c => { if (c.a !== null) counts[c.a] = (counts[c.a] || 0) + 1; });
    const topN = Math.max(0, ...Object.values(counts)), tops = Object.keys(counts).filter(a => counts[a] === topN).map(Number).sort((a, b) => a - b);
    const topRight = tops.some(a => Math.abs(a - (E ? E.gold : NaN)) < 1e-6);

    s.step('A solution is a path of reasoning steps (5.37), the last of which states the answer. Fig. 5.15 shows one from PRM800K. Each step here can be checked by complex arithmetic, and all four hold.', { hl: [], tok: [] }, t => {
      t.fadeIn(prob).fadeIn(st.flat(), { lag: 0.1 }).then(0.2).fadeIn(yl);
    });
    if (cand) {
      const qlines = [''];
      for (const w of question.split(' ')) { if ((qlines[qlines.length - 1] + ' ' + w).length > 112) qlines.push(''); qlines[qlines.length - 1] += (qlines[qlines.length - 1] ? ' ' : '') + w; }
      const line1 = qlines[0], l2 = qlines[1] || '', l3 = qlines.slice(2).join(' ');
      qx.p0.y = qx.cur.y = 20; qx2.p0.y = qx2.cur.y = 42;
      const qx3 = lab(s, { x: 30, y: 64, text: '', size: 15, color: COL.x });
      s.step(`<b>Parallel scaling.</b> Problem ${E.index + 1} of the GSM8K test set, whose answer is ${num(E.gold)}; it was picked because the vote and the verifier disagree on it, and the measured figure below gives the rates over 300 problems. The search algorithm is plain sampling: ${nAns} solutions from Qwen2.5-0.5B-Instruct at temperature 0.8. Their final answers are shown.`, { hl: ['1'], tok: ['D_c', 'x', 'K'], watch: { K: nAns } }, t => {
        t.fadeOut([prob, st.flat(), yl], { dur: 0.3 }).set(qx, { text: 'x: ' + line1 }).set(qx2, { text: l2 }).set(qx3, { text: l3 }).then().fadeIn([qx, qx2, qx3]).fadeIn([cards, ylab], { lag: 0.04 });
      });
      s.step(`The verifier scores each solution. Here it is a reward model, Skywork-Reward-V2 (1.7B parameters), reading the question and the whole solution and returning a number <span class="k-r"><i>V</i>(<b>y</b>)</span>.`, { hl: ['2'], tok: ['V', 'D_c'], watch: { K: nAns } }, t => {
        t.fadeIn([vLab, vAxis]).fadeIn(vb, { lag: 0.05 });
      });
      s.step(`(5.39): the output is the highest-scoring candidate, <b>y</b><sub>${pickK + 1}</sub>, answer ${cand[pickK].a === null ? 'none' : num(cand[pickK].a)}, which is ${cand[pickK].ok ? 'right' : 'wrong'}. A majority vote over the same ${nAns} finds ${tops.length > 1 ? tops.length + ' answers tied at ' + topN + ' votes (' + tops.map(num).join(', ') + ')' : num(tops[0]) + ' with ' + topN + ' votes'}, ${topRight ? (tops.length > 1 ? 'one of them right' : 'which is right') : (tops.length > 1 ? 'all wrong' : 'which is wrong')}.`, { hl: ['3'], tok: ['y_hat', 'V'], watch: { K: nAns, y_hat: 'y' + (pickK + 1) } }, t => {
        t.indicate([cards[pickK]], { color: COL.cur }).to(cards[pickK], { lineWidth: 3.5, stroke: COL.cur }, { dur: 0.3 }).fadeIn(okMarks, { lag: 0.03 });
        t.set(voteT, { text: `verifier: y${pickK + 1} → ${cand[pickK].a === null ? 'none' : short(cand[pickK].a)} ${cand[pickK].ok ? '✓' : '✗'}      majority vote: ${tops.map(short).join(' / ')} (${topN} votes${tops.length > 1 ? ' each' : ''}) ${topRight ? '' : '✗'}` }).fadeIn(voteT);
      });
      if (meas) {
        const rf = D.refine;
        s.step(`<b>Sequential scaling</b> (5.40) instead feeds a solution back with feedback and asks for a better one. Measured on 300 problems with the same small model as its own critic: ${(100 * rf.acc[0]).toFixed(1)}% → ${(100 * rf.acc[1]).toFixed(1)}% → ${(100 * rf.acc[2]).toFixed(1)}% over two rounds, a paired change of ${(100 * rf.diff[0]).toFixed(1)} ± ${(100 * rf.diff[1]).toFixed(1)} points, within the noise. A critic that knows no more than the generator has little to steer by.`, { hl: [], tok: [], watch: {} }, t => {
          t.set(seqT, { text: `y_{1} → Feedback(y_{1}) → y_{2} → Feedback(y_{2}) → y_{3}:   ${(100 * rf.acc[0]).toFixed(1)}% → ${(100 * rf.acc[1]).toFixed(1)}% → ${(100 * rf.acc[2]).toFixed(1)}%` }).fadeIn(seqT);
        });
      }
    }
    s.done();
  }

  // ------------------------------------------------------------------ scene 11: step-level search with a verifier (Fig. 5.17)
  function sceneStep() {
    const VAR = { beam: COL.y, cands: C.GREY_A, x: COL.x, verify: COL.r, Pr: COL.th };
    const s = new Scene('#s-step', { code: { title: 'step_search (code below), width 1', lang: 'py', vars: VAR, lines: [
      ['1', 'beam = [()]'],
      ['2', 'for each step i:'],
      ['3', '  cands = propose(x, beam, 5)'],
      ['', '  # the LLM expands the node'],
      ['4', '  drop cands with low Pr'],
      ['5', '  drop cands where verify(x, a) = 0'],
      ['6', '  beam = best of cands'],
      ['7', 'return beam[0]'],
    ] } });
    // Complex-number arithmetic for the verifier: each candidate is a claimed equation lhs = rhs, checked exactly.
    const cx = (re, im) => ({ re, im });
    const eq = (a, b) => Math.abs(a.re - b.re) < 1e-9 && Math.abs(a.im - b.im) < 1e-9;
    const lv = [
      { cands: [['2(3+6i) = 6+6i', cx(6, 12), cx(6, 6), 0.04], ['2(3+6i) = 6+12i', cx(6, 12), cx(6, 12), 0.41], ['5−4i−2 = 3−4i', null, null, 0.03], ['2(3+6i) = 5+12i', cx(6, 12), cx(5, 12), 0.12], ['2(3+6i) = 12i+6', cx(6, 12), cx(6, 12), 0.33]], pick: 1 },
      { cands: [['(5−4i) − (6+12i)', null, null, 0.48], ['(5−4i) − 6+12i', cx(-1, 8), cx(-1, -16), 0.21], ['(5−4i) + (6+12i)', cx(11, 8), cx(-1, -16), 0.06], ['(5−4i)(6+12i)', cx(78, 36), cx(-1, -16), 0.02], ['5 − (6+12i) − 4i', null, null, 0.18]], pick: 0 },
      { cands: [['= −1−16i', cx(-1, -16), cx(-1, -16), 0.52], ['= −1−8i', cx(-1, -16), cx(-1, -8), 0.17], ['= 11+8i', cx(-1, -16), cx(11, 8), 0.05], ['= −1+16i', cx(-1, -16), cx(-1, 16), 0.13], ['= 1−16i', cx(-1, -16), cx(1, -16), 0.08]], pick: 0 },
    ];
    // verification: a claim with lhs/rhs is checked; a rewrite without a claimed value (null) passes the step check
    // if it is the correct expression: we mark those by hand as the true rewrite (index 0 at level 2, index 4 equal value).
    const pass = (lvl, j) => { const c = lv[lvl].cands[j]; if (c[1] === null) return lvl === 1 ? true : lvl === 0 ? false : true; return eq(c[1], c[2]); };
    const PR_MIN = 0.05;
    const RX = 480, RY = 54;
    const root = box(s, { x: RX - 140, y: RY, w: 280, h: 36, text: 'x: (5 − 4i) − 2(3 + 6i)', font: 'sans', textSize: 16, stroke: COL.x, textColor: COL.x });
    const LX = [90, 270, 450, 630, 810], LY = [150, 270, 390];
    const nodes = lv.map((L, i) => L.cands.map((c, j) => box(s, { x: LX[j] - 82, y: LY[i], w: 164, h: 40, text: c[0], textSize: 13, font: 'sans', stroke: C.GREY_B })));
    const prs = lv.map((L, i) => L.cands.map((c, j) => lab(s, { x: LX[j] - 80, y: LY[i] + 52, text: 'Pr ' + c[3].toFixed(2), size: 13, color: COL.th })));
    const marks = lv.map((L, i) => L.cands.map((c, j) => lab(s, { x: LX[j] + 80, y: LY[i] + 52, text: '', size: 14, align: 'right' })));
    const edges = lv.map((L, i) => L.cands.map((c, j) => s.custom((ctx, p) => {
      const px = i === 0 ? RX : LX[lv[i - 1].pick], py = i === 0 ? RY + 36 : LY[i - 1] + 40;
      arrowTo(ctx, px, py + 2, LX[j], LY[i] - 2, p.color, p.w, 7);
    }, { opacity: 0, color: C.GREY_C, w: 1.3 })));
    const ansT = lab(s, { x: 480, y: 500, text: '', size: 17, align: 'center', color: COL.y });
    s.step('Step-level search treats reasoning as a tree. The root is the problem <b>x</b>, a node is a partial path <b>a</b><sub>≤<i>i</i></sub>, and the search grows the most promising nodes one step at a time (the faint tree below shows the three levels ahead).', { hl: ['1'], tok: ['beam'], watch: { beam: '[()]' } }, t => {
      t.fadeIn(root).fadeIn(edges.flat(), { to: 0.16 }).fadeIn(nodes.flat(), { to: 0.16 });
    });
    lv.forEach((L, i) => {
      const lowPr = L.cands.map(c => c[3] < PR_MIN), vfail = L.cands.map((c, j) => !lowPr[j] && !pass(i, j));
      const kept = L.cands.map((c, j) => !lowPr[j] && !vfail[j]);
      const best = L.pick;
      s.step(`<b>Step ${i + 1}.</b> The LLM proposes 5 candidates for the next step. Those it gives a probability below ${PR_MIN} are pruned by likelihood, as ordinary decoding would. The verifier checks the arithmetic of the rest and prunes ${vfail.filter(Boolean).length === 1 ? 'one' : vfail.filter(Boolean).length} that ${vfail.filter(Boolean).length === 1 ? 'is' : 'are'} wrong. Of the ${kept.filter(Boolean).length} left, the one with the highest probability is kept.`,
        { hl: ['2', '3'], tok: ['x', 'beam', 'cands'], watch: { step: i + 1 } }, t => {
          t.fadeIn(edges[i], { lag: 0.05 }).fadeIn([nodes[i], prs[i]], { lag: 0.05 }).mark();
          t.hl(['4']).tok(['cands', 'Pr']);
          L.cands.forEach((c, j) => { if (lowPr[j]) t.set(marks[i][j], { text: '✗ low Pr', color: COL.del }).fadeIn(marks[i][j]).to(nodes[i][j], { stroke: COL.del, textColor: C.GREY_C }, { dur: 0.3 }); });
          t.mark();
          t.hl(['5']).tok(['cands', 'verify', 'x']);
          L.cands.forEach((c, j) => { if (vfail[j]) t.set(marks[i][j], { text: '✗ verifier', color: COL.r }).fadeIn(marks[i][j]).to(nodes[i][j], { stroke: COL.del, textColor: C.GREY_C }, { dur: 0.3 }); else if (kept[j]) t.set(marks[i][j], { text: '✓', color: COL.y }).fadeIn(marks[i][j]); });
          t.mark();
          t.hl(['6']).tok(['beam', 'cands']).watch({ step: i + 1, beam: `[a${i + 1}(${best + 1})]` });
          t.to(nodes[i][best], { stroke: COL.y, lineWidth: 3, textColor: COL.y }, { dur: 0.4 }).to(edges[i][best], { color: COL.y, w: 3 }, { dur: 0.4 });
          if (i > 0) t.to(lv[i - 1].cands.map((_, j) => j).filter(j => j !== lv[i - 1].pick).map(j => [nodes[i - 1][j], prs[i - 1][j], marks[i - 1][j], edges[i - 1][j]]).flat(), { opacity: 0.25 }, { dur: 0.4 });
        });
    });
    s.step('The final step states the answer, −1 − 16i, which is right. Two kinds of pruning did different jobs: likelihood removed what the model itself found unlikely, and the verifier removed fluent steps with wrong arithmetic, such as “2(3+6i) = 5+12i”, before anything was built on them.', { hl: ['7'], tok: ['beam'], watch: { beam: '[a1(2), a2(1), a3(1)]' } }, t => {
      t.set(ansT, { text: 'answer: −1 − 16i  ✓' }).fadeIn(ansT);
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch05b]', fn.name, e); } };
  [scenePrefix, sceneBatch, sceneSched, sceneCB, scenePaged, sceneChunk, scenePar, sceneScaling, sceneEnsemble, sceneSolution, sceneStep].forEach(run);
})();
