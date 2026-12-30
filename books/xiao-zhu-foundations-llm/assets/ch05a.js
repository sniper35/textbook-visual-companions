/* Xiao & Zhu, Foundations of LLMs, Section 5.1 (prefilling and decoding) — scenes.
   Interactive and measured figures are in ch05a-widgets.js. Numbers that come from a check are read from window.CH05A. */
(function () {
  'use strict';
  const { Scene, C, drawRich, rng } = Companion;
  const D = window.CH05A || {};
  const E = D.exact || {}, G = D.gpt2 || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const sgn = v => (v < 0 ? '−' : '');
  const f1 = v => (v < -0.04 ? '−' : '') + Math.abs(v).toFixed(1);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.0004 ? '−' : '') + Math.abs(v).toFixed(3);
  const p2 = v => v.toFixed(2).replace(/^0/, '');                 // .34, as the book prints probabilities
  const p3 = v => v.toFixed(3).replace(/^0/, '');
  const sci = v => { const e = Math.floor(Math.log10(Math.abs(v))); return (v / 10 ** e).toFixed(1) + ' × 10^{' + e + '}'; };
  const big = v => Math.round(v).toLocaleString('en-US');
  const clean = w => w.replace(/^ /, '').replace('<|endoftext|>', '⟨s⟩');

  // The book's colour key.
  const COL = { x: C.BLUE, y: C.GREEN, th: C.TEAL, fz: C.MAROON_A, h: C.PURPLE_A, q: C.PINK, kv: C.ORANGE, r: C.GOLD, del: C.RED, cur: C.YELLOW_D, dim: C.GREY_C };

  const lab = (s, p) => s.text(hidden(Object.assign({ size: 16, font: 'sans', color: C.GREY_A }, p)));
  const box = (s, p) => s.cell(hidden(Object.assign({ w: 60, h: 34, radius: 5, font: 'sans', textSize: 15, stroke: C.GREY_B, textColor: C.WHITE, lineWidth: 1.5 }, p)));
  function arrowTo(ctx, x1, y1, x2, y2, color, w = 2, hs = 8, dash) {
    const a = Math.atan2(y2 - y1, x2 - x1);
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2 - Math.cos(a) * hs * 0.8, y2 - Math.sin(a) * hs * 0.8); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(x2, y2); ctx.lineTo(x2 - hs * Math.cos(a - 0.45), y2 - hs * Math.sin(a - 0.45)); ctx.lineTo(x2 - hs * Math.cos(a + 0.45), y2 - hs * Math.sin(a + 0.45)); ctx.closePath(); ctx.fill();
  }
  // A curved arrow from (x1, y1) to (x2, y2) through a control point offset by (0, h).
  function curve(ctx, x1, y1, x2, y2, h, color, w = 1.8, u = 1) {
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2 + h, n = 30, m = Math.max(1, Math.round(n * u));
    const P = k => { const s = k / n; return [(1 - s) * (1 - s) * x1 + 2 * s * (1 - s) * mx + s * s * x2, (1 - s) * (1 - s) * y1 + 2 * s * (1 - s) * my + s * s * y2]; };
    ctx.strokeStyle = color; ctx.lineWidth = w; ctx.beginPath();
    for (let k = 0; k <= m; k++) { const [px, py] = P(k); if (k) ctx.lineTo(px, py); else ctx.moveTo(px, py); }
    ctx.stroke();
    if (u >= 0.98) {
      const [ax, ay] = P(n - 2), a = Math.atan2(y2 - ay, x2 - ax), hs = 7;
      ctx.fillStyle = color; ctx.beginPath(); ctx.moveTo(x2, y2); ctx.lineTo(x2 - hs * Math.cos(a - 0.45), y2 - hs * Math.sin(a - 0.45)); ctx.lineTo(x2 - hs * Math.cos(a + 0.45), y2 - hs * Math.sin(a + 0.45)); ctx.closePath(); ctx.fill();
    }
  }
  // A horizontal bar whose length `v` (a probability) animates; its label follows the end.
  function hbar(s, o) {
    return s.custom((ctx, p) => {
      const w = Math.max(0, p.v * o.unit);
      ctx.globalAlpha *= p.fa; ctx.fillStyle = p.color; ctx.fillRect(o.x, o.y, w, o.h); ctx.globalAlpha /= p.fa;
      ctx.strokeStyle = p.color; ctx.lineWidth = 1.5; ctx.strokeRect(o.x, o.y, Math.max(w, 0.5), o.h);
      if (p.lab > 0.01) { ctx.globalAlpha *= p.lab; drawRich(ctx, o.fmt ? o.fmt(p.v) : p3(p.v), o.x + Math.max(w, p.floor) + 10, o.y + o.h / 2, { size: 15, font: 'sans', color: p.color }); }
    }, { v: o.v || 0, fa: 0.45, lab: 1, floor: 0, color: o.color || COL.th, opacity: 0 });
  }

  // ------------------------------------------------------------------ scene 1: scoring a response
  function sceneScore() {
    const S = G.score; if (!S) throw new Error('no score data');
    const s = new Scene('#s-score');
    const toks = S.x.concat(S.y).map(clean), nx = S.x.length, N = toks.length;
    const pitch = 64, bw = 60, x0 = (960 - N * pitch) / 2 + 2, ty = 404, base = 392;
    const X = j => x0 + j * pitch, CX = j => X(j) + bw / 2;
    const all = S.logp_x.concat(S.logp_y), unit = Math.min(38, 200 / Math.max(...all.map(Math.abs)));
    const cells = toks.map((w, j) => box(s, { x: X(j), y: ty, w: bw, text: w, stroke: j < nx ? COL.x : COL.y, textColor: j < nx ? COL.x : COL.y, fill: j < nx ? COL.x : COL.y, fillOpacity: 0.12 }));
    // bar over token j (j >= 1): log Pr(token j | tokens < j); blue over the prompt, teal over the response
    const lp = j => (j < nx ? S.logp_x[j - 1] : S.logp_y[j - nx]);
    const bars = range(N).map(j => (j === 0 ? null : s.custom((ctx, p) => {
      const h = Math.abs(lp(j)) * unit * p.g, col = j < nx ? COL.x : COL.th;
      ctx.globalAlpha *= 0.4; ctx.fillStyle = col; ctx.fillRect(CX(j) - 15, base - h, 30, h); ctx.globalAlpha /= 0.4;
      ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.strokeRect(CX(j) - 15, base - h, 30, h);
      if (p.g > 0.95) drawRich(ctx, f2(lp(j)), CX(j), base - h - 13, { size: 14, font: 'sans', color: col, align: 'center' });
    }, { g: 0, opacity: 0 })));
    const arcs = range(N - 1).map(j => s.custom((ctx, p) => curve(ctx, CX(j) + 6, ty + 36, CX(j + 1) - 6, ty + 36, 26, j + 1 < nx ? COL.x : COL.th, 1.6, p.u), { u: 0, opacity: 0 }));
    const brX = lab(s, { x: (X(0) + X(nx - 1) + bw) / 2, y: 508, text: `x: the prompt, m + 1 = ${nx} tokens`, color: COL.x, align: 'center', size: 15 });
    const brY = lab(s, { x: (X(nx) + X(N - 1) + bw) / 2, y: 508, text: `y: the response, n = ${S.y.length} tokens`, color: COL.y, align: 'center', size: 15 });
    const head = lab(s, { x: 480, y: 34, text: 'log Pr(y | x) = Σ_{i} log Pr(y_{i} | x, y_{<i})        (5.4)', size: 21, font: 'math', color: C.WHITE, align: 'center' });
    const sum = s.text(hidden({ x: 930, y: 84, text: '', size: 22, font: 'sans', color: COL.th, align: 'right' }));
    const sum2 = lab(s, { x: 930, y: 116, text: '', size: 17, color: COL.x, align: 'right' });
    const sum3 = lab(s, { x: 930, y: 146, text: '', size: 17, color: C.WHITE, align: 'right' });
    const axis = s.line(hidden({ x1: X(0) - 6, x2: X(N - 1) + bw + 6, y1: base, y2: base, color: C.GREY_C, width: 1 }));
    const yl = lab(s, { x: X(0), y: 84, text: 'bar: log-probability of the token under it, given everything to its left', size: 15, color: C.GREY_B });
    const pmat = Math.exp(S.logp_y[0]), top = (G.temp && G.temp.words) ? clean(G.temp.words[0]) : '', ptop = G.temp ? G.temp.p_full[0] : 0;
    const best = S.logp_y.reduce((b, v, i) => (v > S.logp_y[b] ? i : b), 0);

    s.step(`A prompt <span class="k-x"><b>x</b></span> of <i>m</i> + 1 = ${nx} tokens, where <i>x</i><sub>0</sub> = ⟨s⟩ is GPT-2’s start symbol, and a response <span class="k-y"><b>y</b></span> of <i>n</i> = ${S.y.length} tokens. How probable does GPT-2 small find this response?`, t => {
      t.fadeIn([head, axis]).fadeIn(cells, { lag: 0.04 }).fadeIn([brX, brY]);
    });
    s.step(`The output at the last prompt position, “${toks[nx - 1]}”, is a distribution over the next token. It gives “${toks[nx]}” log-probability <span class="k-th">${f2(S.logp_y[0])}</span>, a probability of ${pmat.toFixed(4)}. GPT-2 preferred “${top}” (${ptop.toFixed(3)}) and many others.`, t => {
      t.fadeIn(yl).set(arcs[nx - 1], { opacity: 1 }).to(arcs[nx - 1], { u: 1 }, { dur: 0.6 }).then();
      t.set(bars[nx], { opacity: 1 }).to(bars[nx], { g: 1 }, { dur: 0.6 }).indicate(cells[nx]);
    });
    s.step(`Each later position predicts the token after it. One forward pass over [<b>x</b>, <b>y</b>] gives all ${S.y.length} numbers at once: the causal mask stops every position from seeing the token it is scored on. “${toks[nx + best]}” is the easiest, at ${f2(S.logp_y[best])}.`, t => {
      for (let j = nx; j < N - 1; j++) {
        t.set(arcs[j], { opacity: 1 }).to(arcs[j], { u: 1 }, { dur: 0.35 }).set(bars[j + 1], { opacity: 1 }, { delay: 0.2 }).to(bars[j + 1], { g: 1 }, { dur: 0.4, delay: 0.2 }).then(0.05);
      }
    });
    s.step(`Add them up: log Pr(<b>y</b>|<b>x</b>) = <span class="k-th">${S.r54.toFixed(2).replace('-', '−')}</span>. That is (5.4), and it is all a decoder ever needs to score a candidate output.`, t => {
      t.set(sum, { text: 'log Pr(y | x) = ' + S.r54.toFixed(2).replace('-', '−') }).fadeIn(sum).indicate(sum, { scale: 1.06 });
    });
    s.step(`The other route, (5.2): score all of [<b>x</b>, <b>y</b>] (${S.logp_x.length + S.y.length} bars, total ${f2(S.r54 + S.logp_x.reduce((a, b) => a + b, 0))}), then subtract the prompt’s own score, log Pr(<b>x</b>) = <span class="k-x">${f2(S.logp_x.reduce((a, b) => a + b, 0))}</span>, its ${S.logp_x.length} blue bars. Pr(<i>x</i><sub>0</sub>) = 1, so <i>x</i><sub>0</sub> has none. The routes agree to ${S.res_52_54.toExponential(0).replace('e-', ' × 10<sup>−')}</sup>.`, t => {
      for (let j = 1; j < nx; j++) t.set(arcs[j - 1], { opacity: 1 }).to(arcs[j - 1], { u: 1 }, { dur: 0.3, delay: 0.1 * j }).set(bars[j], { opacity: 1 }).to(bars[j], { g: 1 }, { dur: 0.4, delay: 0.1 * j });
      t.then(0.2).set(sum2, { text: 'log Pr([x, y]) − log Pr(x) = ' + f2(S.r54 + S.logp_x.reduce((a, b) => a + b, 0)) + ' − (' + f2(S.logp_x.reduce((a, b) => a + b, 0)) + ')' }).fadeIn(sum2);
      t.set(sum3, { text: '= ' + S.r52.toFixed(6).replace('-', '−') + ', the same' }).fadeIn(sum3, { delay: 0.3 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: the KV cache, position by position
  function sceneKv() {
    const VAR = { q: COL.q, k: COL.kv, v: COL.kv, K: COL.kv, V: COL.kv, 'α': COL.q, "i′": COL.cur, out: COL.h };
    const s = new Scene('#s-kv', { code: { title: 'One layer, one position at a time (p. 207)', lang: 'py', vars: VAR, lines: [
      ['1', 'K, V ← empty'],
      ['2', "for i′ = 1, 2, …:"],
      ['3', '  q, k, v ← h W_q, h W_k, h W_v'],
      ['4', '  K ← Append(K, k)        # (5.8)'],
      ['5', '  V ← Append(V, v)        # (5.9)'],
      ['6', '  α ← Softmax(q Kᵀ / √d)'],
      ['7', '  out ← α V               # (5.7)'],
    ] } });
    const n = 6, d = 2, g = rng(5021);
    const r1 = () => Math.round(g.n() * 10) / 10;
    const vecs = range(n).map(() => ({ q: [r1(), r1()], k: [r1(), r1()], v: [r1(), r1()] }));
    const vs = a => `(${f1(a[0])}, ${f1(a[1])})`;
    const pitch = 84, bw = 76, x0 = 40, yK = 178, yV = 236, bh = 44;
    const SX = j => x0 + j * pitch;
    const slotK = range(n).map(j => box(s, { x: SX(j), y: yK, w: bw, h: bh, stroke: COL.kv, textSize: 13, dash: [4, 4], text: '' }));
    const slotV = range(n).map(j => box(s, { x: SX(j), y: yV, w: bw, h: bh, stroke: COL.kv, textSize: 13, dash: [4, 4], text: '' }));
    const posLab = range(n).map(j => lab(s, { x: SX(j) + 3, y: yK - 12, text: String(j + 1), size: 13, color: C.GREY_C }));
    const rowLab = [lab(s, { x: x0 - 8, y: yK + bh / 2, text: 'K', size: 18, font: 'math', color: COL.kv, align: 'right' }), lab(s, { x: x0 - 8, y: yV + bh / 2, text: 'V', size: 18, font: 'math', color: COL.kv, align: 'right' })];
    const cacheLab = lab(s, { x: x0, y: 400, text: 'KV cache · positions 1 … i′', size: 15, color: COL.kv });
    const qx = 610, qy = yK;
    const qBox = box(s, { x: qx, y: qy, w: bw, h: bh, stroke: COL.q, textColor: COL.q, textSize: 13, text: '' });
    const qLab = lab(s, { x: qx + bw + 10, y: qy + bh / 2, text: 'query q_{i′}', size: 16, font: 'math', color: COL.q });
    const inBox = box(s, { x: 600, y: 480, w: 120, h: 36, stroke: C.GREY_B, text: 'input at i′ = 1', textSize: 14 });
    const newK = box(s, { x: 560, y: 392, w: bw, h: 40, stroke: COL.kv, textColor: COL.kv, textSize: 13 });
    const newV = box(s, { x: 470, y: 392, w: bw, h: 40, stroke: COL.kv, textColor: COL.kv, textSize: 13 });
    const newLab = [lab(s, { x: 462, y: 412, text: 'v_{i′}', size: 16, font: 'math', color: COL.kv, align: 'right' }), lab(s, { x: 644, y: 412, text: 'k_{i′}', size: 16, font: 'math', color: COL.kv })];
    const maps = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(660, 480); ctx.lineTo(660, 456); ctx.moveTo(508, 456); ctx.lineTo(760, 456); ctx.lineTo(760, 250); ctx.stroke(); ctx.setLineDash([]);
      arrowTo(ctx, 508, 456, 508, 436, C.GREY_C, 1.5, 7); arrowTo(ctx, 598, 456, 598, 436, C.GREY_C, 1.5, 7);
      arrowTo(ctx, 760, 250, 690, 226, C.GREY_C, 1.5, 7);
      drawRich(ctx, 'linear maps', 770, 440, { size: 14, font: 'sans', color: C.GREY_C });
    }, { opacity: 0 });
    // attention: arcs from the query to keys 1..n, and a weight bar over each key
    const att = s.custom((ctx, p) => {
      for (let j = 0; j < Math.round(p.n); j++) curve(ctx, qx + bw / 2, qy, SX(j) + bw / 2, yK - 4, -70 - 8 * (Math.round(p.n) - j), COL.q, 1.6, p.u);
    }, { n: 0, u: 0, opacity: 0 });
    const wbar = range(n).map(j => s.custom((ctx, p) => {
      const h = p.a * 50, y = yV + bh + 8;
      ctx.globalAlpha *= 0.55; ctx.fillStyle = COL.q; ctx.fillRect(SX(j) + bw / 2 - 14, y, 28, h); ctx.globalAlpha /= 0.55;
      drawRich(ctx, 'α ' + p.a.toFixed(2).replace(/^0/, '').replace(/^1\.00$/, '1'), SX(j) + bw / 2, y + h + 13, { size: 14, font: 'sans', color: COL.q, align: 'center' });
    }, { a: 0, opacity: 0 }));
    const stat = lab(s, { x: 40, y: 34, text: '', size: 17, color: COL.cur });
    const stat2 = lab(s, { x: 40, y: 62, text: '', size: 15, color: C.GREY_B });
    let total = 0;
    const alphaAt = ip => { const sc = range(ip).map(j => (vecs[ip - 1].q[0] * vecs[j].k[0] + vecs[ip - 1].q[1] * vecs[j].k[1]) / Math.sqrt(d)); const m = Math.max(...sc), e = sc.map(v => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0); return e.map(v => v / z); };
    const outAt = (ip, al) => [0, 1].map(c => al.reduce((acc, a, j) => acc + a * vecs[j].v[c], 0));

    s.step('One attention layer with <i>d</i> = 2, so every query, key and value is a pair of numbers you can read. The <span class="k-kv">cache</span> starts empty; its slots are drawn dashed.', { hl: ['1'], tok: ['K', 'V'], watch: {} }, t => {
      t.fadeIn([slotK, slotV, posLab, rowLab, cacheLab, qBox, qLab, inBox, maps]);
    });
    const one = (t, ip, quick) => {
      const j = ip - 1, w = vecs[j], al = alphaAt(ip), out = outAt(ip, al);
      total += 2 * ip;
      t.set(inBox, { text: `input at i′ = ${ip}` }).indicate(inBox, { dur: quick ? 0.3 : 0.5 }).hl(['3']).tok(['q', 'k', 'v']).watch({ "i′": ip });
      t.set(newK, { text: vs(w.k), opacity: 0 }).set(newV, { text: vs(w.v), opacity: 0 }).fadeIn([newK, newV, newLab], { dur: 0.3 }).set(qBox, { text: vs(w.q) }).indicate(qBox, { color: COL.q, dur: 0.4 });
      if (!quick) t.mark(); else t.then();
      t.hl(['4', '5']).tok(['K', 'V', 'k', 'v']);
      t.fly(newK, slotK[j], { dur: quick ? 0.4 : 0.7, set: { dash: null, fillOpacity: 0.3, fill: COL.kv } }).fly(newV, slotV[j], { dur: quick ? 0.4 : 0.7, set: { dash: null, fillOpacity: 0.3, fill: COL.kv } });
      t.fadeOut([newK, newV, newLab], { dur: 0.2 });
      if (!quick) t.then().mark(); else t.then(0.1);
      t.hl(['6']).tok(['α', 'q', 'K']);
      t.set(att, { n: ip, u: 0, opacity: 1 }).to(att, { u: 1 }, { dur: quick ? 0.4 : 0.7 });
      range(n).forEach(x => t.set(wbar[x], { opacity: x < ip ? 1 : 0 }).to(wbar[x], { a: x < ip ? al[x] : 0 }, { dur: 0.5 }));
      t.set(stat, { text: `position i′ = ${ip}: ${ip} score${ip > 1 ? 's' : ''} + ${ip} weighted value${ip > 1 ? 's' : ''} = 2i′ = ${2 * ip} vector products` }).set(stat2, { text: `total so far ${total}` });
      t.trace(`${s.v('α')} = Softmax(${s.v('q')}·k<sub>j</sub>/√2, j = 1…${ip}) = [${al.map(a => a.toFixed(2)).join(', ')}]`);
      if (!quick) t.mark();
      t.hl(['7']).tok(['out', 'α', 'V']).watch({ "i′": ip, out: vs(out) });
      t.then(quick ? 0.25 : 0.9);
    };
    [1, 2, 3].forEach(ip => {
      const al = alphaAt(ip);
      const cap = ip === 1
        ? 'Position 1. The input is mapped to a query, a key and a value. The key and value go into the cache, and the query attends to the only key there is: weight 1.'
        : `Position ${ip}. Only the new key and value are computed; the ${ip - 1} older pair${ip > 2 ? 's are' : ' is'} read from the cache, unchanged. The query compares itself with all ${ip} keys and mixes the values with weights ${al.map(a => a.toFixed(2)).join(', ')}.`;
      s.step(cap, { hl: ['3'], trace: '' }, t => { if (ip === 1) t.fadeIn([stat, stat2]); one(t, ip, false); });
    });
    s.step('Positions 4, 5 and 6, the same way. The cache grows by one key and one value per position, and each query does one more comparison than the last.', { trace: '' }, t => { [4, 5, 6].forEach(ip => one(t, ip, true)); });
    s.step(`Six positions cost 2 + 4 + … + 12 = ${total} products, which is <i>n</i>(<i>n</i> + 1) for <i>n</i> positions: quadratic, in every layer. Without the cache each position would also recompute all earlier keys and values, and in a full model their attention outputs too.`, { hl: [], tok: [], trace: '' }, t => {
      t.set(stat, { text: `n positions: 2(1 + 2 + … + n) = n(n + 1) products per layer; here ${total}` }).indicate(stat, { scale: 1.04 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: prefilling and decoding
  function scenePhases() {
    const s = new Scene('#s-phases');
    const m1 = 6, cs = 30, pitch = 33, gx = 92, gy = 126;
    const GX = c => gx + c * pitch, GY = r => gy + r * pitch;
    const grid = range(m1).map(r => range(m1).map(c => s.cell(hidden({ x: GX(c), y: GY(r), w: cs, h: cs, lineWidth: 1, fill: c <= r ? COL.q : COL.del, fillOpacity: c <= r ? 0.45 : 0.18, stroke: c <= r ? COL.q : COL.del, dash: c <= r ? null : [3, 3] }))));
    const qL = range(m1).map(r => lab(s, { x: gx - 8, y: GY(r) + cs / 2, text: `q_{${r}}`, size: 15, font: 'math', color: COL.q, align: 'right' }));
    const kL = range(m1).map(c => lab(s, { x: GX(c) + cs / 2, y: gy - 14, text: `k_{${c}}`, size: 15, font: 'math', color: COL.kv, align: 'center' }));
    const maskL = lab(s, { x: GX(0), y: 337, text: 'upper triangle: Mask = −∞', size: 14, color: COL.del });
    const kvx = 320;
    const kvP = range(m1).map(r => [s.cell(hidden({ x: kvx, y: GY(r), w: 34, h: cs, fill: COL.kv, fillOpacity: 0.5, stroke: COL.kv, lineWidth: 1 })), s.cell(hidden({ x: kvx + 38, y: GY(r), w: 34, h: cs, fill: COL.kv, fillOpacity: 0.22, stroke: COL.kv, lineWidth: 1 }))]);
    const kvPL = lab(s, { x: kvx + 36, y: gy - 14, text: 'K   V', size: 15, font: 'math', color: COL.kv, align: 'center' });
    const xt = range(m1).map(c => box(s, { x: GX(c) - 2, y: 352, w: cs + 4, h: 30, text: `x_{${c}}`, font: 'math', stroke: COL.x, textColor: COL.x, textSize: 14 }));
    const preT = lab(s, { x: 40, y: 40, text: 'Prefilling', size: 22, color: C.WHITE });
    const preS = lab(s, { x: 40, y: 72, text: 'all m + 1 prompt tokens in one call', size: 15, color: C.GREY_B });
    const preF = lab(s, { x: 40, y: 420, text: '', size: 15, color: C.GREY_A });
    const div = s.line(hidden({ x1: 470, x2: 470, y1: 30, y2: 440, color: C.GREY_D, width: 1.5 }));
    // decoding side
    const dx = 520, rows = 9, DY = r => gy + r * 30, ch = 27;
    const kvD = range(rows).map(r => [s.cell(hidden({ x: dx, y: DY(r), w: 34, h: ch, fill: COL.kv, fillOpacity: 0.5, stroke: COL.kv, lineWidth: 1 })), s.cell(hidden({ x: dx + 38, y: DY(r), w: 34, h: ch, fill: COL.kv, fillOpacity: 0.22, stroke: COL.kv, lineWidth: 1 }))]);
    const kvDL = lab(s, { x: dx + 36, y: gy - 14, text: 'K   V', size: 15, font: 'math', color: COL.kv, align: 'center' });
    const decT = lab(s, { x: 500, y: 40, text: 'Decoding', size: 22, color: C.WHITE });
    const decS = lab(s, { x: 500, y: 72, text: 'one token per call, reading the whole cache', size: 15, color: C.GREY_B });
    const qD = box(s, { x: 660, y: DY(6), w: 58, h: ch, stroke: COL.q, textColor: COL.q, font: 'math', textSize: 14, text: 'q_{6}' });
    const fan = s.custom((ctx, p) => {
      const r0 = Math.round(p.r);
      for (let r = 0; r <= r0; r++) arrowTo(ctx, 660, DY(r0) + ch / 2, dx + 74, DY(r) + ch / 2, COL.q, 1.1, 6);
    }, { r: 6, opacity: 0 });
    const outY = range(4).map(i => box(s, { x: 760, y: DY(5 + i), w: 52, h: ch, text: `y_{${i + 1}}`, font: 'math', stroke: COL.y, textColor: COL.y, textSize: 14 }));
    const decF = lab(s, { x: 500, y: 420, text: '', size: 15, color: C.GREY_A });
    // bottom: work per read of the weights
    const wbar = s.custom((ctx, p) => {
      const y = 458, u = 52;
      drawRich(ctx, 'tokens of work per read of the weights', 40, y, { size: 15, font: 'sans', color: C.GREY_B });
      ctx.globalAlpha *= 0.6; ctx.fillStyle = COL.x; ctx.fillRect(40, y + 14, p.a * u, 16); ctx.fillStyle = COL.y; ctx.fillRect(40, y + 40, p.b * u, 16); ctx.globalAlpha /= 0.6;
      drawRich(ctx, `prefilling: ${Math.round(p.a)}, one per prompt token`, 40 + p.a * u + 10, y + 22, { size: 15, font: 'sans', color: COL.x });
      drawRich(ctx, 'decoding: 1', 40 + p.b * u + 10, y + 48, { size: 15, font: 'sans', color: COL.y });
    }, { a: 0, b: 0, opacity: 0 });
    const T = (G.timing && G.timing.rows) || [];
    const r512 = T.find(r => r.m === 512) || { prefill_s: 0, decode_s: 0 };
    const meas0 = lab(s, { x: 940, y: 458, text: 'GPT-2 small (CPU), measured', size: 13.5, color: C.GREY_B, align: 'right' });
    const meas1 = lab(s, { x: 940, y: 480, text: `prefill 512: ${Math.round(1000 * r512.prefill_s)} ms (${big(512 / r512.prefill_s)} tok/s)`, size: 13.5, color: COL.x, align: 'right' });
    const meas2 = lab(s, { x: 940, y: 506, text: `decode 1: ${(1000 * r512.decode_s).toFixed(1)} ms (${Math.round(1 / r512.decode_s)} tok/s) · ${Math.round(512 / r512.prefill_s * r512.decode_s)}×`, size: 13.5, color: COL.y, align: 'right' });

    s.step('Two phases over one model. On the left, prefilling reads the prompt <span class="k-x"><i>x</i><sub>0</sub> … <i>x</i><sub>5</sub></span> into a 6 × 6 grid of attention scores and a six-row <span class="k-kv">KV cache</span>, drawn faint until they are computed; on the right, decoding writes the response one token at a time.', t => {
      t.fadeIn([preT, preS, decT, decS, div]).fadeIn(xt, { lag: 0.05 });
      t.fadeIn(grid.flat(), { to: 0.18 }).fadeIn(kvP.flat(), { to: 0.18 }).fadeIn([qL, kL, kvPL, kvDL], { to: 0.4 }).fadeIn(kvD.flat(), { to: 0.12 });
    });
    s.step('Prefilling stacks all six queries into <span class="k-q"><b>Q</b></span> and computes every score at once, <b>QK</b><sup>T</sup>/√<i>d</i> + <span class="k-del"><b>Mask</b></span> (5.13): a 6 × 6 matrix whose upper triangle is masked to −∞ so no token sees a later one.', t => {
      t.fadeIn([qL, kL]).fadeIn(grid.flat(), { lag: 0.008 }).then(0.1).fadeIn(maskL);
      t.set(preF, { text: 'one call · 6 queries × 6 keys · compute-bound' }).fadeIn(preF);
    });
    s.step('Its product is the <span class="k-kv">KV cache</span>: one key and one value per prompt token, in every layer, cache = Dec<sub>kv</sub>(<b>x</b>) (5.10)–(5.11). The output at the last position already gives the distribution of <i>y</i><sub>1</sub>, so the first output token comes out of prefilling.', t => {
      t.fadeIn(kvPL).fadeIn(kvP.flat(), { lag: 0.03 }).then(0.2);
      t.fadeIn(kvDL).fadeIn(kvD.slice(0, 6).flat(), { lag: 0.03 }).then(0.1).fadeIn(outY[0]).indicate(outY[0]);
    });
    s.step('Decoding step 1 feeds <span class="k-y"><i>y</i><sub>1</sub></span> back in. It adds one row to the cache, and its query attends to the six cached keys and its own: the output is <span class="k-y"><i>y</i><sub>2</sub></span>. No mask is needed, since there is nothing later to hide.', t => {
      t.fadeIn(kvD[6], { dur: 0.3 }).then(0.1).fadeIn([qD, fan]).then(0.2).fadeIn(outY[1]).indicate(outY[1]);
      t.set(decF, { text: 'one call per token · 1 query × i′ keys · memory-bound' }).fadeIn(decF);
    });
    s.step('Each further step feeds the token just chosen, appends one row to the cache, and makes one more comparison. The calls cannot be merged, because <i>y</i><sub><i>i</i>+1</sub> depends on the choice of <i>y<sub>i</sub></i>.', t => {
      for (let i = 1; i < 3; i++) {
        t.fadeIn(kvD[6 + i], { dur: 0.3 }).to(qD, { y: DY(6 + i), text: `q_{${6 + i}}` }, { dur: 0.35 }).to(fan, { r: 6 + i }, { dur: 0.01 }).then(0.15).fadeIn(outY[i + 1], { dur: 0.3 }).then(0.25);
      }
    });
    s.step('The difference that matters: every weight matrix is read from memory once per call. Prefilling uses each read for every prompt token; decoding uses it for one token. That is why prefilling is limited by arithmetic and decoding by memory bandwidth.', t => {
      t.fadeIn(wbar).to(wbar, { a: 6, b: 1 }, { dur: 0.8 });
    });
    s.step(`Measured on GPT-2 small (laptop CPU): prefilling 512 tokens takes ${Math.round(1000 * r512.prefill_s)} ms, ${big(512 / r512.prefill_s)} tokens per second. Each decoded token takes ${(1000 * r512.decode_s).toFixed(1)} ms, ${Math.round(1 / r512.decode_s)} tokens per second. The same weights, ${Math.round(512 / r512.prefill_s * r512.decode_s)} times the rate.`, t => {
      t.fadeIn([meas0, meas1, meas2]).indicate([preF, decF], { scale: 1.04 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: the search tree
  function sceneTree() {
    const s = new Scene('#s-tree');
    const V = ['playful', '.', 'cats', 'are', 'is'];
    const colX = [196, 366, 536, 706], nw = 96, nh = 30, RY = r => 120 + r * 64;
    const path = [2, 3, 0, 1];                                     // cats are playful .
    const root = box(s, { x: 30, y: RY(2), w: 90, h: nh, text: 'root (x)', textSize: 14, stroke: COL.x, textColor: COL.x });
    const nodes = colX.map(x => V.map((w, r) => box(s, { x, y: RY(r), w: nw, h: nh, text: w, textSize: 15 })));
    const edges = colX.map((x, c) => s.custom((ctx, p) => {
      const px = c ? colX[c - 1] + nw : 120, py = RY(c ? path[c - 1] : 2) + nh / 2;
      for (let r = 0; r < 5; r++) {
        const on = p.hl > 0.5 && r === path[c];
        ctx.strokeStyle = on ? COL.y : C.GREY_C; ctx.lineWidth = on ? 2.6 : 1.2;
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(x, RY(r) + nh / 2); ctx.stroke();
      }
    }, { hl: 0, opacity: 0 }));
    // fans on nodes that are not expanded: each still has |V| children
    const fans = colX.map((x, c) => s.custom(ctx => {
      for (let r = 0; r < 5; r++) {
        if (c < 3 && r === path[c]) continue;
        const sx = x + nw, sy = RY(r) + nh / 2;
        ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1;
        for (const dy of [-9, 0, 9]) { ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(sx + 16, sy + dy); ctx.stroke(); }
      }
    }, { opacity: 0 }));
    const pathT = lab(s, { x: 30, y: 40, text: '', size: 17, color: COL.y });
    const pathT2 = lab(s, { x: 30, y: 70, text: '', size: 15, font: 'sans', color: C.GREY_B });
    const counts = colX.map((x, c) => lab(s, { x: x + nw / 2, y: 452, text: `|Y_{${c + 1}}| = ${5 ** (c + 1)}`, size: 16, font: 'math', color: C.GREY_A, align: 'center' }));
    const pruned = colX.flatMap((x, c) => range(5).filter(r => r !== path[c] && r !== (path[c] + 2) % 5).map(r => nodes[c][r]));
    const keep = colX.map((x, c) => [path[c], (path[c] + 2) % 5].map(r => s.cell(hidden({ x: x - 3, y: RY(r) - 3, w: nw + 6, h: nh + 6, radius: 7, stroke: COL.y, lineWidth: 2.4 }))));
    const pruneT = lab(s, { x: 30, y: 498, text: '', size: 16, color: COL.del });
    const vocab = 50257, nTok = 20, exp10 = nTok * Math.log10(vocab);

    s.step('A vocabulary of five tokens, as in the book’s Fig. 5.4. The root stands for the prompt, and its five children are the five possible first tokens.', t => {
      t.fadeIn(root).fadeIn(edges[0]).fadeIn(nodes[0], { lag: 0.06 }).fadeIn(fans[0]);
    });
    s.step('Every node has five children of its own. Follow “cats”: each child extends the prefix by one token and adds that token’s log-probability to its parent’s score.', t => {
      t.to(edges[0], { hl: 1 }, { dur: 0.3 }).to(nodes[0][2], { stroke: COL.y, textColor: COL.y }, { dur: 0.3 });
      t.fadeIn(edges[1]).fadeIn(nodes[1], { lag: 0.05 }).fadeIn(fans[1]);
      t.set(pathT, { text: 'cats' }).fadeIn(pathT).set(pathT2, { text: 'log Pr(cats | x)' }).fadeIn(pathT2);
    });
    s.step('Two more levels lead to “cats are playful .”, a complete hypothesis. Its log-probability is the sum along the path, (5.18) applied at each step.', t => {
      t.to(edges[1], { hl: 1 }, { dur: 0.3 }).to(nodes[1][3], { stroke: COL.y, textColor: COL.y }, { dur: 0.3 });
      t.fadeIn(edges[2]).fadeIn(nodes[2], { lag: 0.04 }).fadeIn(fans[2]).set(pathT, { text: 'cats are' }).set(pathT2, { text: 'log Pr(cats | x) + log Pr(are | x, cats)' });
      t.then(0.2).to(edges[2], { hl: 1 }, { dur: 0.3 }).to(nodes[2][0], { stroke: COL.y, textColor: COL.y }, { dur: 0.3 });
      t.fadeIn(edges[3]).fadeIn(nodes[3], { lag: 0.04 }).fadeIn(fans[3]).then(0.1).to(edges[3], { hl: 1 }, { dur: 0.3 }).to(nodes[3][1], { stroke: COL.y, textColor: COL.y }, { dur: 0.3 });
      t.set(pathT, { text: 'cats are playful .' }).set(pathT2, { text: 'log Pr(cats|x) + log Pr(are|x, cats) + log Pr(playful|x, cats are) + log Pr(.|x, cats are playful)' });
    });
    s.step(`Only one node per level is drawn expanded. The full tree has 5, 25, 125, 625 hypotheses at levels 1 to 4: |<i>Y<sub>i</sub></i>| = |<i>V</i>|<sup><i>i</i></sup> (5.15). With GPT-2’s ${big(vocab)} tokens, level ${nTok} holds about ${(10 ** (exp10 - Math.floor(exp10))).toFixed(1)} × 10<sup>${Math.floor(exp10)}</sup> sequences.`, t => {
      t.fadeIn(counts, { lag: 0.15 });
    });
    s.step('So every algorithm prunes, <i>Y<sub>i</sub></i> = Prune(<i>Y</i><sub><i>i</i>−1</sub> × <i>V</i>) (5.17). Here two hypotheses survive each level: the work per step is 2 × 5 scored children instead of the whole level, and the number kept never grows.', t => {
      t.to(pruned, { stroke: COL.del, textColor: C.GREY_D }, { dur: 0.5, lag: 0.03 }).fadeIn(keep.flat(), { lag: 0.05 });
      t.set(pruneT, { text: 'keep 2 per level: 10 children scored per step, at any depth' }).fadeIn(pruneT);
      colX.forEach((x, c) => t.set(counts[c], { text: '|Y_{' + (c + 1) + '}| = 2' }));
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: greedy and beam search
  function sceneBeam() {
    const Y = E.toy; if (!Y) throw new Error('no toy data');
    const VAR = { Y: COL.y, K: COL.cur, score: COL.th };
    const s = new Scene('#s-beam', { code: { title: 'Beam search; K = 1 is greedy search', lang: 'py', vars: VAR, lines: [
      ['1', 'Y ← { (is) }'],
      ['2', 'for i = 1, 2, …:'],
      ['3', '  C ← Y × V                      # (5.15)'],
      ['4', '  score(y) ← score(y<i)'],
      ['', '        + log Pr(y_i | x, y<i)   # (5.18)'],
      ['5', '  Y ← the K best of C            # (5.17)'],
      ['6', 'return the best y in Y'],
    ] } });
    const w1 = Object.keys(Y.step1).sort((a, b) => Y.step1[b] - Y.step1[a]);
    const c1x = 150, c2x = 500, nw = 96, nh = 32, R1 = r => 96 + r * 70, R2 = r => 96 + r * 58;
    const parent = box(s, { x: 24, y: R1(2), w: 70, h: nh, text: 'is', stroke: COL.x, textColor: COL.x });
    const n1 = w1.map((w, r) => box(s, { x: c1x, y: R1(r), w: nw, h: nh, text: w }));
    const pr1 = w1.map((w, r) => lab(s, { x: c1x + nw + 12, y: R1(r) + nh / 2, text: 'Pr = ' + p2(Y.step1[w]), size: 15, color: COL.th }));
    const tag1 = w1.map((w, r) => lab(s, { x: c1x + nw + 104, y: R1(r) + nh / 2, text: '', size: 15 }));
    const e1 = s.custom(ctx => { for (let r = 0; r < 5; r++) { ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(94, R1(2) + nh / 2); ctx.lineTo(c1x, R1(r) + nh / 2); ctx.stroke(); } }, { opacity: 0 });
    // step 2: candidates are rebuilt per phase (greedy, then beam)
    const cand = K => {
      const keepers = w1.slice(0, K);
      const out = [];
      keepers.forEach(a => Object.entries(Y.step2[a]).forEach(([b, pb]) => out.push({ a, b, p: Y.step1[a] * pb })));
      return out.sort((u, v) => v.p - u.p);
    };
    const g2 = cand(1), b2 = cand(3);
    const rowsN = 6;
    const n2 = range(rowsN).map(r => box(s, { x: c2x, y: R2(r), w: 128, h: nh, text: '', textSize: 15 }));
    const pr2 = range(rowsN).map(r => lab(s, { x: c2x + 140, y: R2(r) + nh / 2, text: '', size: 15, color: COL.th }));
    const tag2 = range(rowsN).map(r => lab(s, { x: c2x + 290, y: R2(r) + nh / 2, text: '', size: 15 }));
    const e2 = s.custom((ctx, p) => {
      const list = p.k > 1.5 ? b2 : g2;
      for (let r = 0; r < Math.min(rowsN, list.length); r++) { const pr = w1.indexOf(list[r].a); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.1; ctx.beginPath(); ctx.moveTo(c1x + nw + 200, R1(pr) + nh / 2); ctx.lineTo(c2x, R2(r) + nh / 2); ctx.stroke(); }
    }, { k: 1, opacity: 0 });
    const more = lab(s, { x: c2x, y: R2(rowsN) + 12, text: '', size: 14, color: C.GREY_C });
    const result = lab(s, { x: 24, y: 500, text: '', size: 17, color: C.WHITE });
    const head1 = lab(s, { x: c1x, y: 50, text: 'step 1: expand, rank', size: 15, color: C.GREY_B });
    const head2 = lab(s, { x: c2x, y: 50, text: 'step 2: score = Pr(y_{1}) × Pr(y_{2} | y_{1})', size: 15, color: C.GREY_B });
    const fill2 = (t, list, K) => {
      const shown = range(Math.min(rowsN, list.length));
      shown.forEach(r => {
        const c = list[r], kept = r < K;
        t.set(n2[r], { text: `${c.a} ${c.b}`, stroke: kept ? COL.y : C.GREY_C, textColor: kept ? COL.y : C.GREY_B, opacity: 0 });
        t.set(pr2[r], { text: 'Pr = ' + p3(c.p), opacity: 0 }).set(tag2[r], { text: kept ? 'kept' : 'pruned', color: kept ? COL.y : COL.del, opacity: 0 });
      });
      t.fadeIn(shown.map(r => n2[r]), { lag: 0.08 }).fadeIn(shown.map(r => pr2[r]), { lag: 0.08 }).then(0.2).fadeIn(shown.map(r => tag2[r]), { lag: 0.06 });
    };
    const tag = (t, K) => w1.forEach((w, r) => t.set(tag1[r], { text: r < K ? 'kept' : 'pruned', color: r < K ? COL.y : COL.del }).to(n1[r], { stroke: r < K ? COL.y : C.GREY_C, textColor: r < K ? COL.y : C.GREY_B }, { dur: 0.3 }));

    s.step('Fig. 5.5’s step: after “is”, the model’s five candidates, already ranked. These are the book’s numbers; they sum to 1.', { hl: ['1', '3'], tok: ['Y'], watch: {} }, t => {
      t.fadeIn([parent, e1, head1]).fadeIn(n1, { lag: 0.06 }).fadeIn(pr1, { lag: 0.06 });
    });
    s.step('Greedy search is beam search with <i>K</i> = 1: keep “cute”, the single most probable token, and prune the rest (Fig. 5.5a).', { hl: ['5'], tok: ['Y', 'K'], watch: { K: 1 } }, t => {
      tag(t, 1); t.fadeIn(tag1, { lag: 0.05 });
    });
    s.step(`Step 2 expands only “cute”. Its best child is “.”, so greedy ends with “cute .” at probability ${p3(Y.greedy ? Math.exp(Y.greedy.logp) : 0)}: a sum of log-probabilities, shown here as a product.`, { hl: ['3', '4', '5'], tok: ['score', 'Y'], watch: { K: 1 } }, t => {
      t.fadeIn(head2); fill2(t, g2, 1);
      t.set(result, { text: `greedy: “cute .”   Pr = ${p3(Math.exp(Y.greedy.logp))}` }).fadeIn(result);
    });
    s.step('Now beam search with <i>K</i> = 3 (Fig. 5.5b). Step 1 keeps “cute”, “on” and “sick”.', { hl: ['5'], tok: ['Y', 'K'], watch: { K: 3 } }, t => {
      t.fadeOut([n2, pr2, tag2, result], { dur: 0.3 }).then();
      tag(t, 3);
    });
    const kept3 = b2.slice(0, 3);
    s.step(`Step 2 expands all three: 15 children, scored by accumulated probability. “on” was second at step 1, but its child “the” has probability ${Y.step2.on.the.toFixed(2)}, so “on the” scores ${p3(kept3[0].p)} and leads. The best three are kept.`, { hl: ['3', '4', '5'], tok: ['score', 'Y', 'K'], watch: { K: 3 } }, t => {
      fill2(t, b2, 3);
      t.set(more, { text: `and ${b2.length - rowsN} more children below ${p3(b2[rowsN - 1].p)}` }).fadeIn(more);
    });
    const bestAll = Y.best;
    s.step(`Beam search returns “${bestAll.y}”, probability ${p3(Math.exp(bestAll.logp))}, more than twice greedy’s ${p3(Math.exp(Y.greedy.logp))}. Checking all ${Y.n_outputs} two-token outputs confirms it is the best; here <i>K</i> = 2 would already have found it.`, { hl: ['6'], tok: ['Y'], watch: { K: 3 } }, t => {
      t.set(result, { text: `beam (K = 3): “${bestAll.y}”   Pr = ${p3(Math.exp(bestAll.logp))}     greedy: “cute .”   Pr = ${p3(Math.exp(Y.greedy.logp))}` }).fadeIn(result).indicate(n2[0]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: top-k, top-p and temperature
  function sceneSample() {
    const F = E.fig55, TT = E.temp; if (!F || !TT) throw new Error('no fig55 data');
    const s = new Scene('#s-sample');
    const n = 5, bx = 210, unit = 560, RY = r => 92 + r * 62, bh = 30;
    const tokB = F.words.map((w, r) => box(s, { x: 90, y: RY(r), w: 96, h: bh + 2, text: w, textSize: 16, stroke: C.GREY_B }));
    const bars = F.p.map((v, r) => hbar(s, { x: bx, y: RY(r) + 1, h: bh, unit, v }));
    const head = lab(s, { x: 90, y: 44, text: 'Pr(y_{i} | x, … is): the five candidates of Fig. 5.5', size: 17, color: C.GREY_A });
    const cum = F.cum.map((c, r) => lab(s, { x: 870, y: RY(r) + bh / 2, text: 'Σ ' + p2(c), size: 15, color: COL.cur, align: 'right' }));
    // the sampling strip: stacked pool probabilities and a marker at u
    const strip = s.custom((ctx, p) => {
      const x0 = bx, y = 430, W = unit, h = 30;
      let x = x0;
      p.pool.forEach((v, i) => {
        const w = v * W, col = [COL.th, C.BLUE_D, C.TEAL_E, COL.th, COL.th][i];
        ctx.globalAlpha *= 0.5; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.globalAlpha /= 0.5;
        ctx.strokeStyle = C.WHITE; ctx.lineWidth = 1; ctx.strokeRect(x, y, w, h);
        drawRich(ctx, F.words[i], x + w / 2, y + h / 2, { size: 15, font: 'sans', color: C.WHITE, align: 'center' });
        x += w;
      });
      drawRich(ctx, '0', x0, y + h + 16, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' });
      drawRich(ctx, '1', x0 + W, y + h + 16, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' });
      if (p.mk > 0.01) {
        ctx.globalAlpha *= p.mk; const mx = x0 + p.drawU * W;
        arrowTo(ctx, mx, y - 34, mx, y - 2, COL.cur, 2.5, 9);
        drawRich(ctx, 'u = ' + p.drawU.toFixed(3), mx, y - 46, { size: 15, font: 'sans', color: COL.cur, align: 'center' });
      }
    }, { pool: [0], drawU: 0, mk: 0, opacity: 0 });
    const out = lab(s, { x: 870, y: 445, text: '', size: 18, color: COL.y, align: 'right' });
    const orig = s.custom(ctx => {
      F.p.forEach((v, r) => { const x = bx + v * unit; ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 2; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(x, RY(r) - 4); ctx.lineTo(x, RY(r) + bh + 6); ctx.stroke(); ctx.setLineDash([]); });
      drawRich(ctx, 'dashed: the model’s own probabilities (β = 1)', bx, RY(5) + 10, { size: 15, font: 'sans', color: C.GREY_B });
    }, { opacity: 0 });
    // A draw from a seeded generator; seeds are tried in order until the top-k draw lands on "on", the output of Fig. 5.5(c).
    let seed = 1, g, u1, u2;
    for (; seed < 500; seed++) { g = rng(seed * 101); u1 = g.u(); u2 = g.u(); if (u1 > F.topk[0] && u1 < F.topk[0] + F.topk[1] && u2 > F.topp[0]) break; }
    const pick = (u, pool) => { let c = 0; for (let i = 0; i < pool.length; i++) { c += pool[i]; if (u < c) return i; } return pool.length - 1; };
    const k1 = pick(u1, F.topk), k2 = pick(u2, F.topp);
    const mark = (t, r, kept) => t.to(tokB[r], { stroke: kept ? COL.y : COL.del, textColor: kept ? COL.y : C.GREY_C }, { dur: 0.3 }).to(bars[r], { color: kept ? COL.th : COL.del, fa: kept ? 0.45 : 0.15 }, { dur: 0.3 });

    s.step('One decoding step after “is”, with the book’s numbers: cute .34, on .32, sick .21, are .12, “.” .01. Greedy and beam search would keep the top of this list. Sampling draws from it.', t => {
      t.fadeIn([head]).fadeIn(tokB, { lag: 0.05 }).fadeIn(bars, { lag: 0.05 });
    });
    s.step(`Top-<i>k</i> with <i>k</i> = 3: the pool is the three most probable tokens. Renormalising (5.27) divides each by their total, 0.87, giving ${F.topk.map(p3).join(', ')}. (Fig. 5.5c prints .39, .36, .25.)`, t => {
      range(n).forEach(r => mark(t, r, r < 3));
      t.then(0.2); range(n).forEach(r => t.to(bars[r], { v: r < 3 ? F.topk[r] : 0, lab: r < 3 ? 1 : 0 }, { dur: 0.7 }));
    });
    s.step(`Sampling (5.29): lay the pool end to end on [0, 1] and draw a uniform number. u = ${u1.toFixed(3)} lands in “${F.words[k1]}”, which becomes <i>ȳ<sub>i</sub></i>. Another draw could give any of the three.`, t => {
      t.set(strip, { pool: F.topk.slice(0, 3), mk: 0, drawU: u1 }).fadeIn(strip).then(0.2).to(strip, { mk: 1 }, { dur: 0.5 });
      t.set(out, { text: '→ ' + F.words[k1] }).fadeIn(out).indicate(tokB[k1]);
    });
    s.step(`Top-<i>p</i> with <i>p</i> = 0.6 (Fig. 5.5d). Add probabilities from the top until the total reaches <i>p</i>: 0.34 is not enough, 0.66 is. The pool has <i>k<sub>p</sub></i> = ${F.kp} tokens, renormalised to ${F.topp.map(p3).join(' and ')}.`, t => {
      t.fadeOut([strip, out], { dur: 0.3 });
      range(n).forEach(r => { t.to(bars[r], { v: F.p[r], lab: 1, color: COL.th, fa: 0.45 }, { dur: 0.5 }).to(tokB[r], { stroke: C.GREY_B, textColor: C.WHITE }, { dur: 0.3 }); });
      t.then(0.1).fadeIn(cum, { lag: 0.15 }).then(0.3);
      range(n).forEach(r => mark(t, r, r < F.kp));
      t.then(0.2); range(n).forEach(r => t.to(bars[r], { v: r < F.kp ? F.topp[r] : 0, lab: r < F.kp ? 1 : 0 }, { dur: 0.7 }));
    });
    s.step(`Sampling from the nucleus: u = ${u2.toFixed(3)} gives “${F.words[k2]}”. Had the model been more confident, say 0.7 on one token, the nucleus would have been that token alone.`, t => {
      t.set(strip, { pool: F.topp, mk: 0, drawU: u2 }).fadeIn(strip).then(0.2).to(strip, { mk: 1 }, { dur: 0.5 });
      t.set(out, { text: '→ ' + F.words[k2] }).fadeIn(out).indicate(tokB[k2]);
    });
    const b01 = TT['0.1'], b2 = TT['2.0'];
    s.step(`Temperature (5.32) rescales the logits before the Softmax. With logits <i>u</i> = log Pr and <span class="k-cur"><i>β</i> = 0.1</span>, the gap between “cute” and “on” is multiplied by ten: ${b01.slice(0, 3).map(p3).join(', ')}, … As <i>β</i> → 0 this becomes greedy search.`, t => {
      t.fadeOut([strip, out, cum], { dur: 0.3 });
      range(n).forEach(r => { t.to(tokB[r], { stroke: C.GREY_B, textColor: C.WHITE }, { dur: 0.3 }).to(bars[r], { v: b01[r], lab: 1, color: COL.th, fa: 0.45 }, { dur: 0.9 }); });
      t.set(head, { text: 'Pr̄ with temperature β = 0.1' }).fadeIn(orig);
      range(n).forEach(r => t.set(bars[r], { floor: F.p[r] * unit + 4 }));
    });
    s.step(`<span class="k-cur"><i>β</i> = 2</span> halves every gap instead: ${b2.map(p3).join(', ')}. Even “.” now has a ${Math.round(100 * b2[4])}% chance, which is why high temperatures need a pool to keep the tail out. <i>β</i> = 1 gives back the model’s own distribution.`, t => {
      range(n).forEach(r => t.to(bars[r], { v: b2[r] }, { dur: 0.9 }));
      t.set(head, { text: 'Pr̄ with temperature β = 2' });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: one step of speculative decoding
  function sceneSpec() {
    const VAR = { q: COL.fz, p: COL.th, r_t: COL.cur, 'τ': COL.cur, n_a: COL.y };
    const s = new Scene('#s-spec', { code: { title: 'Speculative sampling (Leviathan et al., 2023)', lang: 'py', vars: VAR, lines: [
      ['1', 'for t = 1 … τ:  ŷ_t ~ q(· | context, ŷ_<t)'],
      ['2', 'p_1 … p_(τ+1) ← target on all drafts   # one call'],
      ['3', 'for t = 1 … τ:'],
      ['4', '  r_t ~ U(0, 1)'],
      ['5', '  if r_t > p(ŷ_t) / q(ŷ_t):  reject; stop'],
      ['6', 'n_a ← number of drafts accepted'],
      ['7', 'add ȳ ~ norm(max(0, p − q)) at n_a + 1'],
      ['', '    (or a draw from p_(τ+1) if none rejected)'],
    ] } });
    const tau = 5;
    const WORDS = [['mat', 'floor', 'bed', 'sofa'], ['and', ',', 'while', '.'], ['looked', 'stared', 'slept', 'purred'], ['out', 'up', 'at', 'around'], ['of', 'through', 'at', 'into']];
    const norm = a => { const z = a.reduce((x, y) => x + y, 0); return a.map(v => v / z); };
    const draw = (g, pr) => { let u = g.u(), i = 0; while (i < pr.length - 1 && u >= pr[i]) { u -= pr[i]; i++; } return i; };
    // Search seeds in order for a step with three acceptances (one of them by luck, q > p) and a rejection at the fourth.
    let P = null;
    for (let seed = 1; seed < 5000 && !P; seed++) {
      const g = rng(7919 * seed);
      const pos = range(tau).map(() => { const q = norm(range(4).map(() => Math.exp(1.2 * g.n()))); const p = norm(q.map(v => Math.pow(v, 0.7) * Math.exp(0.7 * g.n()))); return { q, p }; });
      const ys = pos.map(o => draw(g, o.q)), rs = pos.map(() => g.u());
      const ratio = pos.map((o, t) => o.p[ys[t]] / o.q[ys[t]]);
      const acc = ratio.map((v, t) => rs[t] < v);
      if (!(acc[0] && acc[1] && acc[2] && !acc[3])) continue;
      if (!ratio.slice(0, 3).some(v => v < 1) || !ratio.slice(0, 3).some(v => v >= 1)) continue;
      if (ratio[3] > 0.6 || pos.some(o => Math.max(...o.q) > 0.85 || Math.max(...o.p) > 0.85)) continue;
      const res = norm(pos[3].p.map((v, i) => Math.max(0, v - pos[3].q[i])));
      if (Math.max(...res) > 0.8) continue;                          // a leftover spread over at least two words
      const fix = draw(g, res);
      P = { pos, ys, rs, ratio, res, fix };
    }
    if (!P) throw new Error('no speculative example found');
    const TX = t => 238 + t * 124, tw = 108, ty = 250, th = 44, base = 232, unit = 120;
    const target = box(s, { x: 238, y: 26, w: 604, h: 42, text: 'verification model Pr_{p}(·)', font: 'sans', textSize: 16, stroke: COL.th, textColor: COL.th });
    const draft = box(s, { x: 238, y: 474, w: 604, h: 40, text: 'draft model Pr_{q}(·)', font: 'sans', textSize: 16, stroke: COL.fz, textColor: COL.fz });
    const ctxB = box(s, { x: 20, y: ty, w: 196, h: th, text: 'The cat sat on the', textSize: 15, stroke: COL.x, textColor: COL.x });
    const ctxL = lab(s, { x: 20, y: ty - 16, text: 'context [x, y_{≤i}]', size: 14, color: COL.x });
    const tok = range(tau).map(t => box(s, { x: TX(t), y: ty, w: tw, h: th, text: WORDS[t][P.ys[t]], textSize: 16, stroke: COL.fz, textColor: COL.fz }));
    const sub = range(tau).map(t => lab(s, { x: TX(t) + tw / 2, y: ty + th + 16, text: `ŷ_{i+${t + 1}}`, size: 14, font: 'math', color: C.GREY_B, align: 'center' }));
    const qb = range(tau).map(t => s.custom((ctx, p) => {
      const v = P.pos[t].q[P.ys[t]], h = v * unit, x = TX(t) + tw / 2 - 38;
      ctx.globalAlpha *= 0.55; ctx.fillStyle = COL.fz; ctx.fillRect(x, base - h, 30, h); ctx.globalAlpha /= 0.55;
      drawRich(ctx, 'q ' + p3(v), x + 15, base - h - 12, { size: 12, font: 'sans', color: COL.fz, align: 'center' });
    }, { opacity: 0 }));
    const pb = range(tau).map(t => s.custom((ctx, p) => {
      const v = P.pos[t].p[P.ys[t]], h = v * unit, x = TX(t) + tw / 2 + 8;
      ctx.globalAlpha *= 0.55; ctx.fillStyle = COL.th; ctx.fillRect(x, base - h, 30, h); ctx.globalAlpha /= 0.55;
      drawRich(ctx, 'p ' + p3(v), x + 15, base - h - 12, { size: 12, font: 'sans', color: COL.th, align: 'center' });
    }, { opacity: 0 }));
    const verdict = range(tau).map(t => lab(s, { x: TX(t) + tw / 2, y: ty + th + 42, text: '', size: 14, color: C.GREY_A, align: 'center' }));
    const verdict2 = range(tau).map(t => lab(s, { x: TX(t) + tw / 2, y: ty + th + 62, text: '', size: 14, color: C.GREY_A, align: 'center' }));
    const cross = range(tau).map(t => s.custom(ctx => { ctx.strokeStyle = COL.del; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(TX(t) + 6, ty + 6); ctx.lineTo(TX(t) + tw - 6, ty + th - 6); ctx.moveTo(TX(t) + 6, ty + th - 6); ctx.lineTo(TX(t) + tw - 6, ty + 6); ctx.stroke(); }, { opacity: 0 }));
    const callArrows = s.custom((ctx, p) => { for (let t = 0; t < tau; t++) arrowTo(ctx, TX(t) + tw / 2, 70, TX(t) + tw / 2, 100, COL.th, 1.6, 7); }, { opacity: 0 });
    // the leftover distribution at the rejected position
    const rx = TX(3) - 10, ry = 390;
    const resid = s.custom(ctx => {
      drawRich(ctx, 'norm(max(0, p − q))', rx, ry - 14, { size: 14, font: 'sans', color: COL.th });
      WORDS[3].forEach((w, i) => {
        const y = ry + i * 19, v = P.res[i];
        drawRich(ctx, w, rx + 56, y + 8, { size: 13, font: 'sans', color: i === P.fix ? COL.y : C.GREY_B, align: 'right' });
        ctx.globalAlpha *= 0.6; ctx.fillStyle = COL.th; ctx.fillRect(rx + 64, y + 1, v * 150, 14); ctx.globalAlpha /= 0.6;
        drawRich(ctx, p2(v), rx + 70 + v * 150, y + 8, { size: 13, font: 'sans', color: COL.th });
      });
    }, { opacity: 0 });
    const fixB = box(s, { x: TX(3), y: ty, w: tw, h: th, text: WORDS[3][P.fix], textSize: 16, stroke: COL.th, textColor: COL.y, fill: COL.y, fillOpacity: 0.15 });
    const sum = lab(s, { x: 20, y: 420, text: '', size: 16, color: C.WHITE });
    const sum2 = lab(s, { x: 20, y: 446, text: '', size: 15, color: C.GREY_A });

    s.step('A context, a small <span class="k-fz">draft model</span> and the large <span class="k-th">verification model</span>, whose output we want. The draft will guess <i>τ</i> = 5 tokens ahead (Fig. 5.7).', { hl: [], tok: [], watch: { 'τ': 5 } }, t => {
      t.fadeIn([target, draft, ctxB, ctxL]);
    });
    s.step(`The draft model writes five tokens, one at a time, each sampled from its own distribution <span class="k-fz"><i>q</i></span> (Fig. 5.7a). The bars show the probability <i>q</i> it gave each token it chose: ${range(tau).map(t => p3(P.pos[t].q[P.ys[t]])).join(', ')}.`, { hl: ['1'], tok: ['q', 'τ'] }, t => {
      range(tau).forEach(i => { t.indicate(draft, { dur: 0.3, scale: 1.02, color: COL.fz }).fadeIn([tok[i], sub[i]], { dur: 0.3 }).fadeIn(qb[i], { dur: 0.3 }).then(0.15); if (i < tau - 1) t.mark(0.15); });
      t.then(0.5);
    });
    s.step(`One call of the verification model on the context plus all five drafts gives its probability <span class="k-th"><i>p</i></span> at every position at once (Fig. 5.7b), like a small prefilling: ${range(tau).map(t => p3(P.pos[t].p[P.ys[t]])).join(', ')}.`, { hl: ['2'], tok: ['p'] }, t => {
      t.indicate(target, { dur: 0.5, scale: 1.02, color: COL.th }).fadeIn(callArrows, { dur: 0.3 }).fadeIn(pb, { lag: 0.08 });
    });
    const capT = tt => {
      const r = P.rs[tt], v = P.ratio[tt], w = WORDS[tt][P.ys[tt]];
      if (v >= 1) return `“${w}”: <i>p</i> ≥ <i>q</i>, so the large model likes it at least as much as the draft did. Accepted whatever <i>r</i> is.`;
      if (r < v) return `“${w}”: <i>q</i> &gt; <i>p</i>, so it is at risk: it survives if <span class="k-cur"><i>r</i></span> ≤ <i>p</i>/<i>q</i> = ${v.toFixed(2)}. The draw is <i>r</i> = ${r.toFixed(2)}. Accepted.`;
      return `“${w}”: <i>p</i>/<i>q</i> = ${v.toFixed(2)} and <span class="k-cur"><i>r</i></span> = ${r.toFixed(2)} is larger. Rejected, and every draft after it goes too.`;
    };
    s.step(`Now check the drafts in order (Fig. 5.7c). ${capT(0)} ${capT(1)}`, { hl: ['3', '4', '5'], tok: ['r_t', 'p', 'q'] }, t => {
      [0, 1].forEach(tt => {
        t.set(verdict[tt], { text: `p/q = ${P.ratio[tt].toFixed(2)}` }).set(verdict2[tt], { text: P.ratio[tt] >= 1 ? 'keep' : `r = ${P.rs[tt].toFixed(2)} · keep`, color: COL.y });
        t.fadeIn([verdict[tt], verdict2[tt]], { dur: 0.3 }).to(tok[tt], { stroke: COL.y, textColor: COL.y }, { dur: 0.3 }).then(0.2); if (tt === 0) t.mark(0.2);
      });
      t.then(0.5);
    });
    s.step(`${capT(2)} ${capT(3)}`, { hl: ['4', '5'], tok: ['r_t', 'p', 'q'] }, t => {
      t.set(verdict[2], { text: `p/q = ${P.ratio[2].toFixed(2)}` }).set(verdict2[2], { text: P.ratio[2] >= 1 ? 'keep' : `r = ${P.rs[2].toFixed(2)} · keep`, color: COL.y });
      t.fadeIn([verdict[2], verdict2[2]], { dur: 0.3 }).to(tok[2], { stroke: COL.y, textColor: COL.y }, { dur: 0.3 }).then(0.3).mark(0.2);
      t.set(verdict[3], { text: `p/q = ${P.ratio[3].toFixed(2)}` }).set(verdict2[3], { text: `r = ${P.rs[3].toFixed(2)} · reject`, color: COL.del });
      t.fadeIn([verdict[3], verdict2[3]], { dur: 0.3 }).to([tok[3], tok[4]], { stroke: COL.del, textColor: C.GREY_C }, { dur: 0.3 }).fadeIn([cross[3], cross[4]], { dur: 0.3 }).to([qb[4], pb[4]], { opacity: 0.25 }, { dur: 0.3 }).then(0.6);
    });
    s.step(`<i>n<sub>a</sub></i> = 3. The verification call already holds <i>p</i> at the rejected position, so the replacement costs nothing extra: it is sampled from what <i>p</i> has left after removing what <i>q</i> covered, norm(max(0, <i>p</i> − <i>q</i>)). It gives “${WORDS[3][P.fix]}” (Fig. 5.7d). This is the step that makes the output distributed exactly as <i>p</i>.`, { hl: ['6', '7'], tok: ['n_a', 'p', 'q'], watch: { 'τ': 5, n_a: 3 } }, t => {
      t.fadeOut([verdict[3], verdict2[3]], { dur: 0.2 }).fadeIn(resid, { dur: 0.4 }).then(0.3);
      t.fadeOut([tok[3], cross[3]], { dur: 0.3 }).fadeIn(fixB, { dur: 0.4 }).set(sub[3], { text: 'ȳ_{i+4}', color: COL.y }).indicate(fixB);
    });
    s.step('One call of the large model has produced four tokens: three drafts and one of its own. A plain decoder would have needed four calls. The draft model’s five cheap calls are the price.', { hl: [], tok: [] }, t => {
      t.set(sum, { text: '1 call of Pr_{p} → 4 tokens: 3 drafts + 1 replacement' }).fadeIn(sum);
      t.set(sum2, { text: 'expected tokens per call: (1 − α^{τ+1}) / (1 − α)' }).fadeIn(sum2, { delay: 0.3 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: one request's clock
  function sceneMetrics() {
    const T = G.timing; if (!T) throw new Error('no timing data');
    const s = new Scene('#s-metrics');
    const r512 = T.rows.find(r => r.m === 512), b1 = T.batch.find(b => b.B === 1), b16 = T.batch.find(b => b.B === 16);
    const pre = 1000 * r512.prefill_s, itl = 1000 * r512.decode_s, n = 32, lat = pre + (n - 1) * itl;
    const ax0 = 160, ax1 = 920, tmax = 1100, X = ms => ax0 + (ms / tmax) * (ax1 - ax0);
    const axis = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(ax0, 470); ctx.lineTo(ax1, 470); ctx.stroke();
      for (let v = 0; v <= tmax; v += 100) { ctx.beginPath(); ctx.moveTo(X(v), 470); ctx.lineTo(X(v), 476); ctx.stroke(); drawRich(ctx, String(v), X(v), 490, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' }); }
      drawRich(ctx, 'milliseconds after the request arrives', (ax0 + ax1) / 2, 516, { size: 14, font: 'sans', color: C.GREY_C, align: 'center' });
    }, { opacity: 0 });
    const y1 = 120;
    const row1 = lab(s, { x: 20, y: y1 + 14, text: 'one request', size: 15, color: C.GREY_A });
    const row1b = lab(s, { x: 20, y: y1 + 34, text: 'm = 512, n = 32', size: 13, color: C.GREY_C });
    const preB = s.custom((ctx, p) => {
      const w = (X(pre) - X(0)) * p.u;
      ctx.globalAlpha *= 0.45; ctx.fillStyle = COL.x; ctx.fillRect(X(0), y1, w, 30); ctx.globalAlpha /= 0.45; ctx.strokeStyle = COL.x; ctx.strokeRect(X(0), y1, w, 30);
      if (p.u > 0.6) drawRich(ctx, 'prefill', X(0) + w / 2, y1 + 15, { size: 14, font: 'sans', color: C.WHITE, align: 'center' });
    }, { u: 0, opacity: 0 });
    const ticks = s.custom((ctx, p) => {
      const k = Math.round(p.k);
      ctx.strokeStyle = COL.y; ctx.lineWidth = 2;
      for (let i = 0; i < k; i++) { const x = X(pre + i * itl); ctx.beginPath(); ctx.moveTo(x, y1); ctx.lineTo(x, y1 + 30); ctx.stroke(); }
    }, { k: 0, opacity: 0 });
    const brace = (x1, x2, y, text, color, below) => s.custom(ctx => {
      ctx.strokeStyle = color; ctx.lineWidth = 1.5; const d = below ? 6 : -6;
      ctx.beginPath(); ctx.moveTo(x1, y - d); ctx.lineTo(x1, y); ctx.lineTo(x2, y); ctx.lineTo(x2, y - d); ctx.stroke();
      drawRich(ctx, text, (x1 + x2) / 2, y + (below ? 16 : -14), { size: 15, font: 'sans', color, align: 'center' });
    }, { opacity: 0 });
    const ttft = brace(X(0), X(pre), y1 - 12, `TTFT ≈ ${Math.round(pre)} ms`, COL.x, false);
    const itlB = brace(X(pre + 10 * itl), X(pre + 11 * itl), y1 - 12, `ITL ${itl.toFixed(1)} ms`, COL.y, false);
    const latB = brace(X(0), X(lat), y1 + 44, `request latency ≈ ${Math.round(pre)} + ${n - 1} × ${itl.toFixed(1)} = ${Math.round(lat)} ms`, C.GREY_A, true);
    const tps = lab(s, { x: 20, y: 236, text: '', size: 15, color: C.GREY_A });
    // batching rows: decode only, context 128
    const yA = 300, yB = 372;
    const rowA = lab(s, { x: 20, y: yA + 12, text: '1 sequence', size: 15, color: C.GREY_A });
    const rowB = lab(s, { x: 20, y: yB + 12, text: '16 sequences', size: 15, color: C.GREY_A });
    const rowHead = lab(s, { x: 20, y: 274, text: 'decoding 32 tokens per sequence, context 128', size: 14, color: C.GREY_C });
    const tickRow = (y, step, tall, col) => s.custom((ctx, p) => {
      const k = Math.round(p.k); ctx.strokeStyle = col; ctx.lineWidth = tall ? 3 : 2;
      for (let i = 0; i < k; i++) { const x = X((i + 1) * step); ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y + (tall ? 40 : 24)); ctx.stroke(); }
    }, { k: 0, opacity: 0 });
    const tA = tickRow(yA, 1000 * b1.step_s, false, COL.y), tB = tickRow(yB, 1000 * b16.step_s, true, COL.y);
    const thrA = lab(s, { x: X(32 * 1000 * b1.step_s) + 12, y: yA + 12, text: `${Math.round(b1.tps)} tokens/s`, size: 15, color: COL.y });
    const tickNote = lab(s, { x: X(0), y: yB + 58, text: 'each tick: 16 tokens, one per sequence', size: 14, color: C.GREY_C });
    const thrB = lab(s, { x: X(32 * 1000 * b16.step_s), y: yB + 58, text: `${Math.round(b16.tps)} tokens/s`, size: 15, color: COL.y, align: 'right' });

    s.step(`A request with a ${512}-token prompt asking for ${n} tokens, on GPT-2 small on the laptop, using the measured times. The clock starts when the request arrives; the faint outline is where it is going.`, t => {
      t.fadeIn([axis, row1, row1b]).set(preB, { u: 1 }).set(ticks, { k: n }).fadeIn([preB, ticks], { to: 0.22 });
    });
    s.step(`Prefilling the prompt takes ${Math.round(pre)} ms. Its last position already gives the first token, so the <b>time to first token</b> is about ${Math.round(pre)} ms, plus whatever the network adds.`, t => {
      t.set(preB, { opacity: 1, u: 0 }).set(ticks, { opacity: 0, k: 1 }).to(preB, { u: 1 }, { dur: 1.0 }).then().set(ticks, { opacity: 1 }).fadeIn(ttft);
    });
    s.step(`Then one token every ${itl.toFixed(1)} ms, the <b>inter-token latency</b>. The whole response arrives after about ${Math.round(lat)} ms, the <b>request latency</b>.`, t => {
      t.to(ticks, { k: n }, { dur: 1.6, ease: 'linear' }).then().fadeIn([itlB, latB]);
    });
    s.step(`Seen by this user, the model writes ${Math.round(1000 / itl)} tokens per second while decoding, ${Math.round(1000 * n / lat)} averaged over the whole request. Seen by the machine, that is all the throughput it delivers: consistent with single-sequence decoding being limited by reading weights rather than arithmetic.`, t => {
      t.set(tps, { text: `TPS while decoding = 1 / ITL ≈ ${Math.round(1000 / itl)}    ·    over the request: ${n} / ${(lat / 1000).toFixed(3)} s ≈ ${Math.round(1000 * n / lat)}` }).fadeIn(tps);
    });
    s.step(`Batch 16 sequences and each decoding step takes ${(1000 * b16.step_s).toFixed(1)} ms instead of ${(1000 * b1.step_s).toFixed(1)}: every user’s ITL gets ${(b16.step_s / b1.step_s).toFixed(1)} times worse. But each step now yields 16 tokens, and throughput rises from ${Math.round(b1.tps)} to ${Math.round(b16.tps)} tokens per second. Serving is the trade between these two rows.`, t => {
      t.fadeIn([rowHead, rowA, rowB, tickNote]).set(tA, { opacity: 1 }).set(tB, { opacity: 1 }).to(tA, { k: 32 }, { dur: 1.4, ease: 'linear' }).to(tB, { k: 32 }, { dur: 1.4, ease: 'linear' }).then().fadeIn([thrA, thrB]);
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch05a]', fn.name, e); } };
  [sceneScore, sceneKv, scenePhases, sceneTree, sceneBeam, sceneSample, sceneSpec, sceneMetrics].forEach(run);
})();
