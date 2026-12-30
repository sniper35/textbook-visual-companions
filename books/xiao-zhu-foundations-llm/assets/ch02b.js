/* Xiao & Zhu, Foundations of LLMs, Sections 2.3-2.4 (long sequence modeling) — scenes.
   Interactive and measured figures are in ch02b-widgets.js. Numbers that come from a check are read from window.CH02B. */
(function () {
  'use strict';
  const { Scene, C, drawRich, rng, axes, bar } = Companion;
  const D = (window.CH02B && window.CH02B.id) || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const sgn = v => (v < 0 ? '−' : '');
  const f1 = v => sgn(v < -0.04 ? -1 : 1) + Math.abs(v).toFixed(1);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.0004 ? '−' : '') + Math.abs(v).toFixed(3);
  const f4 = v => (v < -0.00004 ? '−' : '') + Math.abs(v).toFixed(4);
  const big = v => Math.round(v).toLocaleString('en-US');
  const sci = v => { if (!isFinite(v)) return 'inf'; const e = Math.floor(Math.log10(Math.abs(v))); return (v / 10 ** e).toFixed(1) + '×10^{' + e + '}'; };

  // The book's colour key.
  const COL = { x: C.BLUE, y: C.GREEN, th: C.TEAL, fz: C.MAROON_A, h: C.PURPLE_A, q: C.PINK, kv: C.ORANGE, r: C.GOLD, del: C.RED, cur: C.YELLOW_D, dim: C.GREY_C };

  const lab = (s, p) => s.text(hidden(Object.assign({ size: 16, font: 'sans', color: C.GREY_A }, p)));
  const box = (s, p) => s.cell(hidden(Object.assign({ w: 40, h: 36, radius: 4, font: 'sans', textSize: 15, stroke: COL.kv, textColor: C.WHITE, lineWidth: 1.5 }, p)));
  function arrowTo(ctx, x1, y1, x2, y2, color, w = 2, hs = 8, dash) {
    const a = Math.atan2(y2 - y1, x2 - x1);
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2 - Math.cos(a) * hs * 0.8, y2 - Math.sin(a) * hs * 0.8); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(x2, y2); ctx.lineTo(x2 - hs * Math.cos(a - 0.45), y2 - hs * Math.sin(a - 0.45)); ctx.lineTo(x2 - hs * Math.cos(a + 0.45), y2 - hs * Math.sin(a + 0.45)); ctx.closePath(); ctx.fill();
  }
  // A curved arrow from (x1, y1) to (x2, y2), bulging upward by `h`.
  function arc(ctx, x1, y1, x2, y2, h, color, w = 1.6) {
    const mx = (x1 + x2) / 2, my = Math.min(y1, y2) - h;
    ctx.strokeStyle = color; ctx.lineWidth = w; ctx.beginPath(); ctx.moveTo(x1, y1); ctx.quadraticCurveTo(mx, my, x2, y2); ctx.stroke();
    const a = Math.atan2(y2 - my, x2 - mx), hs = 7;
    ctx.fillStyle = color; ctx.beginPath(); ctx.moveTo(x2, y2); ctx.lineTo(x2 - hs * Math.cos(a - 0.45), y2 - hs * Math.sin(a - 0.45)); ctx.lineTo(x2 - hs * Math.cos(a + 0.45), y2 - hs * Math.sin(a + 0.45)); ctx.closePath(); ctx.fill();
  }
  function rbox(ctx, x, y, w, h, stroke, fill, fa, dash, lw = 1.5) {
    ctx.beginPath(); ctx.rect(x, y, w, h);
    if (fill && fa > 0) { const g = ctx.globalAlpha; ctx.globalAlpha = g * fa; ctx.fillStyle = fill; ctx.fill(); ctx.globalAlpha = g; }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]); }
  }

  // ------------------------------------------------------------------ scene 1: what grows with m
  function sceneCost() {
    const s = new Scene('#s-cost', { poster: 2 });
    const N = 16, cs = 24, pitch = 26, x0 = 100, y0 = 92;
    const X = c => x0 + c * pitch, Y = r => y0 + r * pitch;
    const cells = range(N).map(r => range(N).map(c => {
      const low = c <= r;
      return s.cell(hidden({ x: X(c), y: Y(r), w: cs, h: cs, fill: low ? COL.q : '#000000', fillOpacity: low ? 0.45 : 0, stroke: low ? COL.q : COL.del,
        strokeOpacity: low ? 0.9 : 0.6, lineWidth: 1, dash: low ? null : [3, 3] }));
    }));
    const colLab = range(N).map(c => lab(s, { x: X(c) + cs / 2, y: y0 - 12, text: String(c), size: 13, color: COL.kv, align: 'center' }));
    const rowLab = range(N).map(r => lab(s, { x: x0 - 8, y: Y(r) + cs / 2, text: String(r), size: 13, color: COL.q, align: 'right' }));
    const head = [lab(s, { x: x0 + 70, y: y0 - 40, text: 'key j →', size: 15, color: COL.kv }), lab(s, { x: x0 - 8, y: y0 - 40, text: 'query i ↓', size: 15, color: COL.q, align: 'right' })];
    const xk = 560;
    const kv = range(N).map(r => [s.cell(hidden({ x: xk, y: Y(r), w: cs, h: cs, fill: COL.kv, fillOpacity: 0.5, stroke: COL.kv, lineWidth: 1 })),
      s.cell(hidden({ x: xk + pitch, y: Y(r), w: cs, h: cs, fill: COL.kv, fillOpacity: 0.2, stroke: COL.kv, lineWidth: 1 }))]);
    const kvHead = [lab(s, { x: xk + 12, y: y0 - 12, text: 'K', size: 14, color: COL.kv, align: 'center' }), lab(s, { x: xk + 38, y: y0 - 12, text: 'V', size: 14, color: COL.kv, align: 'center' }),
      lab(s, { x: xk + 25, y: y0 - 40, text: 'KV cache', size: 15, color: COL.kv, align: 'center' })];
    const cx = 660;
    const mT = lab(s, { x: cx, y: 150, text: '', size: 24, color: COL.cur });
    const sT = lab(s, { x: cx, y: 200, text: '', size: 19, color: COL.q });
    const cT = lab(s, { x: cx, y: 240, text: '', size: 19, color: COL.kv });
    const n1 = lab(s, { x: cx, y: 330, text: '', size: 16 }), n2 = lab(s, { x: cx, y: 360, text: '', size: 16 }), n3 = lab(s, { x: cx, y: 410, text: '', size: 16 }), n4 = lab(s, { x: cx, y: 440, text: '', size: 16 });
    let shown = 0;
    const grow = (t, m) => {
      const add = [];
      for (let r = 0; r < m; r++) for (let c = 0; c < m; c++) if (r >= shown || c >= shown) add.push(cells[r][c]);
      t.fadeIn(add, { lag: 0.6 / Math.max(1, add.length), dur: 0.3 });
      t.fadeIn(range(m).filter(i => i >= shown).flatMap(i => [colLab[i], rowLab[i], kv[i][0], kv[i][1]]), { dur: 0.3 });
      t.set(mT, { text: `m = ${m}` }).set(sT, { text: `scores: m(m + 1)/2 = ${m * (m + 1) / 2}` }).set(cT, { text: `cache: ${m} rows of K and of V` });
      shown = m;
    };
    s.step('Four tokens. Row <i>i</i> holds the <span class="k-q">scores of query <i>i</i></span> against keys 0 to <i>i</i>; the <span class="k-del">dashed cells</span> above the diagonal are masked, because a token may not look ahead. That is 10 scores, and the <span class="k-kv">keys and values</span> of all 4 tokens are kept for the next one.', t => {
      t.fadeIn([head, kvHead, mT, sT, cT]); grow(t, 4);
    });
    s.step('Eight tokens: 36 scores, 8 rows in the cache.', t => { grow(t, 8); t.then(0.1).indicate(mT); });
    s.step('Sixteen tokens: 136 scores, 16 rows. Doubling the length roughly quadruples the scores and doubles the cache.', t => { grow(t, 16); t.then(0.1).indicate([sT, cT]); });
    const a = 4096, b = 131072;
    s.step(`At realistic lengths: <i>m</i> = 4,096 means ${big(a * (a + 1) / 2)} scores for one head of one layer, and <i>m</i> = 131,072 means ${(b * (b + 1) / 2 / 1e9).toFixed(1)} billion. The cache grows only linearly, but it has to sit in memory for the whole generation. Everything in this section attacks one of these two numbers.`, t => {
      t.set(n1, { text: `m = 4,096:  ${big(a * (a + 1) / 2)} scores`, color: COL.q }).set(n2, { text: `                 4,096 cache rows`, color: COL.kv });
      t.set(n3, { text: `m = 131,072:  ${(b * (b + 1) / 2 / 1e9).toFixed(1)} billion scores`, color: COL.q }).set(n4, { text: `                     131,072 cache rows`, color: COL.kv });
      t.fadeIn([n1, n2], { lag: 0.2 }).then(0.3).fadeIn([n3, n4], { lag: 0.2 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: sequence parallelism, and the max
  function sceneSeqpar() {
    const E = D.seqpar && D.seqpar.example; if (!E) throw new Error('no data');
    const VAR = { 'β': COL.q, q: COL.q, v: COL.kv, m: C.GREY_A, M: C.GREY_A, s: COL.q, S: COL.q, o: COL.h, O: COL.h, out: COL.h };
    const s = new Scene('#s-seqpar', { code: { title: 'Attention over n_u devices', lang: 'py', vars: VAR, lines: [
      ['1', 'on each device u, in parallel:'],
      ['2', '  β ← q·K[u]ᵀ / √d'],
      ['3', '  m[u] ← max(β)'],
      ['4', '  s[u] ← Σ exp(β − m[u])'],
      ['5', '  o[u] ← Σ exp(β − m[u]) v'],
      ['6', 'M ← max over u of m[u]      # all-reduce'],
      ['7', 'S ← Σ s[u]·exp(m[u] − M)    # all-reduce'],
      ['8', 'O ← Σ o[u]·exp(m[u] − M)    # all-reduce'],
      ['9', 'out ← O / S'],
    ] } });
    const beta = E.beta, v = E.v, parts = E.parts;
    const exp = Math.exp;
    const dx = [30, 345, 660], dw = 270, dy = 70, dh = 220;
    const frame = s.custom(ctx => {
      dx.forEach((x, u) => { rbox(ctx, x, dy, dw, dh, C.GREY_C, '#14171f', 0.9, null, 1.2); drawRich(ctx, `device ${u + 1}`, x + 12, dy + 18, { size: 15, font: 'sans', color: C.GREY_B }); });
      rbox(ctx, 160, 350, 640, 180, C.GREY_C, '#14171f', 0.9, null, 1.2);
      drawRich(ctx, 'combine (all-reduce)', 175, 368, { size: 15, font: 'sans', color: C.GREY_B });
      dx.forEach(x => arrowTo(ctx, x + dw / 2, dy + dh + 4, x + dw / 2 < 480 ? x + dw / 2 + 40 : x + dw / 2 - 40 * (x > 500 ? 1 : 0), 346, C.GREY_C, 1.5));
    }, { opacity: 0 });
    const qT = lab(s, { x: 480, y: 30, text: 'one query q_{i} against six keys, two per device', size: 18, color: COL.q, align: 'center' });
    const rows = parts.map((p, u) => p.map((j, r) => lab(s, { x: dx[u] + 14, y: dy + 54 + r * 30, text: '', size: 16 })));
    const mT = dx.map(x => lab(s, { x: x + 14, y: dy + 128, text: '', size: 16, color: C.GREY_A }));
    const sT = dx.map(x => lab(s, { x: x + 14, y: dy + 160, text: '', size: 16, color: COL.q }));
    const oT = dx.map(x => lab(s, { x: x + 14, y: dy + 192, text: '', size: 16, color: COL.h }));
    const cM = lab(s, { x: 180, y: 400, text: '', size: 17, color: C.GREY_A }), cS = lab(s, { x: 180, y: 432, text: '', size: 17, color: COL.q }),
      cO = lab(s, { x: 180, y: 464, text: '', size: 17, color: COL.h }), cOut = lab(s, { x: 180, y: 500, text: '', size: 18, color: C.WHITE });
    const setRows = (t, sc) => parts.forEach((p, u) => p.forEach((j, r) => t.set(rows[u][r], { text: `k_{${j}}:  β = ${f1(beta[j] * sc)}    v = ${f1(v[j])}` })));
    const softmaxOut = sc => { const mx = Math.max(...beta.map(b => b * sc)); const w = beta.map(b => exp(b * sc - mx)); const z = w.reduce((a, b) => a + b, 0); return w.reduce((a, wj, j) => a + wj * v[j], 0) / z; };
    // the book's recipe: raw exponentials
    const sR = parts.map(p => p.reduce((a, j) => a + exp(beta[j]), 0)), oR = parts.map(p => p.reduce((a, j) => a + exp(beta[j]) * v[j], 0));
    const S0 = sR.reduce((a, b) => a + b, 0), O0 = oR.reduce((a, b) => a + b, 0);

    s.step('The keys and values are split by rows across three devices, two each. Every device holds its keys’ scores <span class="k-q"><i>β</i></span> = <b>q</b><sub><i>i</i></sub>·<b>k</b><sub><i>j</i></sub>/√<i>d</i> and their values <span class="k-kv"><i>v</i></span> (one number each here, to keep the arithmetic visible).', { hl: ['1', '2'], tok: ['β', 'q', 'v'] }, t => {
      setRows(t, 1); t.fadeIn([frame, qT]).fadeIn(rows.flat(), { lag: 0.06 });
    });
    s.step(`The book’s recipe (2.43)–(2.44): each device sums its own exponentials, the share of the denominator, and its exponentials times values, the share of the output. Device 1: e<sup>1.2</sup> + e<sup>−0.3</sup> = ${f4(sR[0])}. In the listing this is lines 4 and 5 with <i>m</i>[<i>u</i>] = 0.`, { hl: ['4', '5'], tok: ['s', 'o', 'β', 'v'] }, t => {
      dx.forEach((x, u) => { t.set(sT[u], { text: `s = Σ exp(β) = ${f4(sR[u])}` }).set(oT[u], { text: `o = Σ exp(β) v = ${f4(oR[u])}` }); });
      t.fadeIn(sT, { lag: 0.15 }).then(0.2).fadeIn(oT, { lag: 0.15 });
    });
    s.step(`An all-reduce adds the shares across devices and one division finishes: ${f4(O0)} / ${f4(S0)} = <b>${f4(O0 / S0)}</b>, the same as one softmax over all six keys (${f4(E.direct)}). No device ever needed another device’s keys.`, { hl: ['7', '8', '9'], tok: ['S', 'O', 'out'], watch: { S: f4(S0), O: f4(O0), out: f4(O0 / S0) } }, t => {
      t.set(cS, { text: `S = ${sR.map(f4).join(' + ')} = ${f4(S0)}` }).set(cO, { text: `O = ${oR.map(f4).join(' + ')} = ${f4(O0)}` }).set(cOut, { text: `out = O / S = ${f4(O0 / S0)}     one softmax over all six: ${f4(E.direct)}` });
      t.fadeIn([cS, cO], { lag: 0.2 }).then(0.2).fadeIn(cOut);
    });
    const K = 9, lim = D.seqpar.fp16_limit;
    const sB = parts.map(p => p.map(j => beta[j] * K)), worst = Math.max(...beta) * K;
    s.step(`Now make the scores realistic: the same keys with scores nine times larger, largest ${f1(worst)}. In 16-bit floating point, exp overflows above ln 65,504 = ${f2(lim)}. Device 2 gets e<sup>${f1(worst)}</sup> = ${sci(exp(worst)).replace('^{', '<sup>').replace('}', '</sup>')}, which float16 stores as infinity, and the division at the end returns inf / inf = <span class="k-del">nan</span>.`, { hl: ['4', '5'], tok: ['s', 'o'], watch: { S: 'inf', O: 'inf', out: 'nan' } }, t => {
      t.fadeOut([cS, cO, cOut], { dur: 0.3 });
      setRows(t, K);
      dx.forEach((x, u) => {
        const ss = sB[u].reduce((a, b) => a + exp(b), 0), oo = parts[u].reduce((a, j) => a + exp(beta[j] * K) * v[j], 0), over = sB[u].some(b => b > lim);
        t.set(sT[u], { text: `s = Σ exp(β) = ${over ? 'inf' : sci(ss)}`, color: over ? COL.del : COL.q }).set(oT[u], { text: `o = Σ exp(β) v = ${over ? 'inf' : sci(oo)}`, color: over ? COL.del : COL.h });
      });
      t.then(0.2).indicate([sT[1], oT[1]], { color: COL.del });
      t.set(cOut, { text: 'out = inf / inf = nan', color: COL.del }).fadeIn(cOut);
    });
    const mU = sB.map(b => Math.max(...b)), M = Math.max(...mU);
    const sU = sB.map((b, u) => b.reduce((a, x) => a + exp(x - mU[u]), 0));
    const oU = parts.map((p, u) => p.reduce((a, j) => a + exp(beta[j] * K - mU[u]) * v[j], 0));
    s.step('The fix every kernel uses: subtract the largest score before exponentiating. Each device finds its own maximum <i>m</i>[<i>u</i>], and every exponent is now ≤ 0, so nothing can overflow. Each device sends three numbers instead of two.', { hl: ['3', '4', '5'], tok: ['m', 's', 'o', 'β'], watch: {} }, t => {
      t.fadeOut(cOut, { dur: 0.3 });
      dx.forEach((x, u) => { t.set(mT[u], { text: `m = ${f1(mU[u])}` }).set(sT[u], { text: `s = Σ exp(β − m) = ${f4(sU[u])}`, color: COL.q }).set(oT[u], { text: `o = Σ exp(β − m) v = ${f4(oU[u])}`, color: COL.h }); });
      t.fadeIn(mT, { lag: 0.15 });
    });
    const fac = mU.map(m => exp(m - M)), S1 = sU.reduce((a, x, u) => a + x * fac[u], 0), O1 = oU.reduce((a, x, u) => a + x * fac[u], 0);
    s.step(`The combine step takes the global maximum <i>M</i> = ${f1(M)} and rescales each device’s shares by exp(<i>m</i>[<i>u</i>] − <i>M</i>) = ${fac.map(x => x < 0.01 ? sci(x).replace('^{', '<sup>').replace('}', '</sup>') : f4(x)).join(', ')} before adding. The answer, ${f4(O1 / S1)}, equals one softmax over all six keys (${f4(softmaxOut(K))}). This merge is the heart of FlashAttention and ring attention.`,
      { hl: ['6', '7', '8', '9'], tok: ['M', 'm', 'S', 'O', 's', 'o', 'out'], watch: { M: f1(M), S: f4(S1), O: f4(O1), out: f4(O1 / S1) } }, t => {
        t.set(cM, { text: `M = max(${mU.map(f1).join(', ')}) = ${f1(M)}` }).set(cS, { text: `S = Σ s·exp(m − M) = ${f4(S1)}` }).set(cO, { text: `O = Σ o·exp(m − M) = ${f4(O1)}` })
          .set(cOut, { text: `out = O / S = ${f4(O1 / S1)}     one softmax over all six: ${f4(softmaxOut(K))}`, color: C.WHITE });
        t.fadeIn(cM).then(0.2).fadeIn([cS, cO], { lag: 0.2 }).then(0.2).fadeIn(cOut);
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: linear attention
  function sceneLinear() {
    const VAR = { 'μ': COL.kv, 'ν': COL.kv, "q′": COL.q, "k′": COL.kv, v: COL.kv, out: COL.h };
    const s = new Scene('#s-linear', { code: { title: 'Linear attention, one token at a time', lang: 'py', vars: VAR, lines: [
      ['1', 'μ ← 0 (d × d),   ν ← 0 (d)'],
      ['2', 'for i = 0, 1, 2, …:'],
      ['3', "  q′ ← φ(q[i]),  k′ ← φ(k[i])"],
      ['4', "  μ ← μ + k′ᵀ v[i]      # (2.50)"],
      ['5', "  ν ← ν + k′ᵀ           # (2.51)"],
      ['6', "  out ← q′ μ / (q′ ν)   # (2.49)"],
    ] } });
    const qp = [[1, 0.5], [0.5, 1.5], [1, 1]], kp = [[1, 0.5], [0.5, 1], [1, 1]], vv = [[2, 0], [0, 1], [1, -1]];
    const T = 3, tx = i => 80 + i * 150;
    const head = range(T).map(i => lab(s, { x: tx(i) + 50, y: 30, text: `token ${i}`, size: 16, color: COL.cur, align: 'center' }));
    const vecRow = (y, name, col, vals) => range(T).map(i => s.cell(hidden({ x: tx(i), y, w: 100, h: 34, radius: 4, stroke: col, text: `${name} = [${vals[i].map(f1).join(', ')}]`, font: 'sans', textSize: 14, textColor: col })));
    const Qc = vecRow(52, "q′", COL.q, qp), Kc = vecRow(92, "k′", COL.kv, kp), Vc = vecRow(132, 'v', COL.kv, vv);
    const muLab = lab(s, { x: 80, y: 250, text: 'μ', size: 26, color: COL.kv, font: 'math', align: 'center' });
    const mu = range(2).map(r => range(2).map(c => s.cell(hidden({ x: 110 + c * 70, y: 215 + r * 44, w: 64, h: 38, stroke: COL.kv, text: '0', font: 'sans', textSize: 17 }))));
    const nuLab = lab(s, { x: 290, y: 250, text: 'ν', size: 26, color: COL.kv, font: 'math', align: 'center' });
    const nu = range(2).map(r => s.cell(hidden({ x: 315, y: 215 + r * 44, w: 64, h: 38, stroke: COL.kv, text: '0', font: 'sans', textSize: 17 })));
    const outLab = lab(s, { x: 430, y: 236, text: 'output', size: 16, color: COL.h });
    const out = lab(s, { x: 430, y: 266, text: '', size: 18, color: COL.h });
    const work = lab(s, { x: 40, y: 340, text: '', size: 16, color: C.GREY_A });
    const work2 = lab(s, { x: 40, y: 370, text: '', size: 16, color: C.GREY_A });
    const stLab = lab(s, { x: 40, y: 430, text: 'kept between steps:', size: 15, color: C.GREY_B });
    const stLin = lab(s, { x: 40, y: 460, text: 'linear attention: μ and ν, 6 numbers, always', size: 16, color: COL.kv });
    const stStd = lab(s, { x: 40, y: 490, text: '', size: 16, color: C.GREY_C });
    const M = [[0, 0], [0, 0]], N = [0, 0];
    s.step('Three tokens with two-dimensional features, already passed through <i>φ</i> so every entry is positive. Linear attention keeps a <span class="k-kv">2 × 2 matrix <i>μ</i></span> and a <span class="k-kv">2-vector <i>ν</i></span>, both zero at the start.', { hl: ['1'], tok: ['μ', 'ν'] }, t => {
      t.fadeIn([head, Qc, Kc, Vc, muLab, mu, nuLab, nu, outLab, stLab, stLin]);
    });
    range(T).forEach(i => {
      const k = kp[i], v = vv[i], q = qp[i];
      const add = [[k[0] * v[0], k[0] * v[1]], [k[1] * v[0], k[1] * v[1]]];
      for (let r = 0; r < 2; r++) { for (let c = 0; c < 2; c++) M[r][c] += add[r][c]; N[r] += k[r]; }
      const num = [q[0] * M[0][0] + q[1] * M[1][0], q[0] * M[0][1] + q[1] * M[1][1]], den = q[0] * N[0] + q[1] * N[1];
      const o = num.map(x => x / den);
      const Mi = M.map(r => r.slice()), Ni = N.slice();
      s.step(`<b>Token ${i}.</b> Add the outer product <b>k</b>′<sup>T</sup><b>v</b> to <i>μ</i> and <b>k</b>′ to <i>ν</i>. The output is <b>q</b>′<i>μ</i> divided by <b>q</b>′<i>ν</i> = ${f2(den)}: [${o.map(f2).join(', ')}]. ${i === 0 ? 'With one token this is just its value, as attention over one key must be.' : 'The keys and values of earlier tokens are no longer needed: they live on inside the two sums.'}`,
        { hl: ['3'], tok: ["q′", "k′"], watch: { i }, trace: '' }, t => {
          t.indicate([Qc[i], Kc[i], Vc[i]], { dur: 0.5 }).indicate(head[i]).mark();
          t.hl(['4']).tok(['μ', "k′", 'v']).set(work, { text: `k′ᵀ v = [[${add[0].map(f2).join(', ')}], [${add[1].map(f2).join(', ')}]]` }).fadeIn(work, { dur: 0.3 });
          range(2).forEach(r => range(2).forEach(c => t.set(mu[r][c], { text: f2(Mi[r][c]) }).indicate(mu[r][c], { dur: 0.5 })));
          t.mark();
          t.hl(['5']).tok(['ν', "k′"]);
          range(2).forEach(r => t.set(nu[r], { text: f2(Ni[r]) }).indicate(nu[r], { dur: 0.5 }));
          t.mark();
          t.hl(['6']).tok(['out', "q′", 'μ', 'ν']).watch({ i, out: `[${o.map(f2).join(', ')}]` });
          t.trace(`${s.v('out', 'out')} = [${num.map(f2).join(', ')}] / ${f2(den)} = ${s.v('out', '[' + o.map(f2).join(', ') + ']')}`);
          t.set(work2, { text: `q′μ = [${num.map(f2).join(', ')}],   q′ν = ${f2(den)}` }).fadeIn(work2, { dur: 0.3 });
          t.set(out, { text: `out_{${i}} = [${o.map(f2).join(', ')}]` }).fadeIn(out, { dur: 0.3 }).indicate(out);
          t.set(stStd, { text: `softmax attention: ${i + 1} key${i ? 's' : ''} and ${i + 1} value${i ? 's' : ''}, ${4 * (i + 1)} numbers, and growing` }).fadeIn(stStd, { dur: 0.3 });
          t.then(0.4).fadeOut([work, work2], { dur: 0.3 });
        });
    });
    const q = qp[2], w = kp.map(k => q[0] * k[0] + q[1] * k[1]), Z = w.reduce((a, b) => a + b, 0);
    const par = [0, 1].map(c => w.reduce((a, wj, j) => a + wj * vv[j][c], 0) / Z);
    s.step(`Check against the parallel form: the weights of token 2 on tokens 0, 1, 2 are <b>q</b>′<sub>2</sub>·<b>k</b>′<sub><i>j</i></sub> = ${w.map(f2).join(', ')}, normalised by their sum ${f2(Z)} instead of by a softmax. The weighted average of the values is [${par.map(f2).join(', ')}], the same output. Training uses this form, a matrix product over the whole sequence; decoding uses the recurrence.`,
      { hl: ['6'], tok: ['out'], trace: '' }, t => {
        t.set(work, { text: `weights q′₂·k′ⱼ = ${w.map(f2).join(', ')}   (sum ${f2(Z)})` }).set(work2, { text: `Σ w v / Σ w = [${par.map(f2).join(', ')}]` });
        t.fadeIn([work, work2], { lag: 0.3 }).then(0.2).indicate(out);
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: Fig. 2.5, what each model keeps
  function sceneFig25() {
    const s = new Scene('#s-fig25');
    const slots = 10, sx = j => 160 + j * 42, bw = 34, rowsY = [92, 212, 332, 452], qx = 690;
    const names = ['standard', 'sparse', 'linear', 'recurrent'];
    const G = i => [0, i - 2, i - 1, i];
    const rows = rowsY.map((y, r) => s.custom((ctx, p) => {
      const i = Math.round(p.i);
      for (let j = 0; j <= (r === 3 ? i - 1 : i); j++) {
        const x = sx(j), yy = y - bw / 2;
        if (r === 0) rbox(ctx, x, yy, bw, bw, COL.kv, COL.kv, 0.55);
        else if (r === 1) { const used = G(i).includes(j); rbox(ctx, x, yy, bw, bw, COL.kv, COL.kv, used ? 0.55 : 0.08, used ? null : [3, 3]); }
        else if (r === 2) rbox(ctx, x, yy, bw, bw, C.GREY_D, null, 0, [3, 3]);
        else rbox(ctx, x, yy, bw, bw, j === i - 1 ? COL.h : C.GREY_D, COL.h, j === i - 1 ? 0.55 : 0, j === i - 1 ? null : [3, 3]);
        drawRich(ctx, r === 3 ? `h_{${j}}` : String(j), x + bw / 2, y, { size: 14, font: r === 3 ? 'math' : 'sans', color: (r === 2 || (r === 3 && j !== i - 1)) ? C.GREY_C : C.WHITE, align: 'center' });
        if (r === 3 && j < i - 1) arrowTo(ctx, x + bw + 1, y, x + 41, y, C.GREY_C, 1.2, 6);
      }
      // the query (or the new state)
      rbox(ctx, qx, y - bw / 2, 44, bw, r === 3 ? COL.h : COL.q, r === 3 ? COL.h : COL.q, 0.25);
      drawRich(ctx, r === 3 ? `h_{${i}}` : `q_{${i}}`, qx + 22, y, { size: 15, color: C.WHITE, align: 'center' });
      if (r === 0) for (let j = 0; j <= i; j++) arc(ctx, qx + 6, y - bw / 2, sx(j) + bw / 2, y - bw / 2 - 2, 18 + (i - j) * 3.5, COL.q, 1.1);
      if (r === 1) for (const j of G(i)) arc(ctx, qx + 6, y - bw / 2, sx(j) + bw / 2, y - bw / 2 - 2, 18 + (i - j) * 3.5, COL.q, 1.3);
      if (r === 2) {
        const mx = 598;
        rbox(ctx, mx, y - bw / 2 - 20, 40, 30, COL.kv, COL.kv, 0.55); rbox(ctx, mx, y - bw / 2 + 14, 40, 30, COL.kv, COL.kv, 0.55);
        drawRich(ctx, 'μ', mx + 20, y - bw / 2 - 5, { size: 17, color: C.WHITE, align: 'center' }); drawRich(ctx, 'ν', mx + 20, y - bw / 2 + 29, { size: 17, color: C.WHITE, align: 'center' });
        arrowTo(ctx, qx, y, mx + 42, y - 4, COL.q, 1.4, 7);
        arrowTo(ctx, sx(i) + bw, y - 2, mx - 2, y - 8, COL.kv, 1.4, 7, [4, 3]);
      }
      if (r === 3) arrowTo(ctx, sx(i - 1) + bw + 2, y, qx - 2, y, COL.h, 1.6, 7);
    }, { i: 4, opacity: 0 }));
    const nameT = rowsY.map((y, r) => lab(s, { x: 20, y, text: names[r], size: 17, color: C.GREY_A }));
    const keep = rowsY.map(y => lab(s, { x: 752, y, text: '', size: 15, color: C.GREY_A }));
    const keepText = (r, i) => [`${i + 1} keys + values`, `${i + 1} kept, 4 used`, 'μ and ν: fixed', `h_{${i - 1}}: fixed`][r];
    const setI = (t, i) => { rows.forEach(o => t.set(o, { i })); keep.forEach((k, r) => t.set(k, { text: keepText(r, i) })); };
    s.step('The output at position <i>i</i> = 4, four ways. <b>Standard</b> attention reads every earlier key and value, so all of them are cached. <b>Sparse</b> attention reads a few (here the first token and the last three) but keeps them all, since a later position may need any. <b>Linear</b> attention folds every key and value into two sums. A <b>recurrent</b> model keeps only its last state.', t => {
      setI(t, 4); t.fadeIn(nameT, { lag: 0.1 }).fadeIn(rows, { lag: 0.25 }).fadeIn(keep, { lag: 0.25 });
    });
    s.step('Move on to <i>i</i> = 6. The standard and sparse caches have grown by two positions each. The linear state and the recurrent state are the same size as before.', t => { setI(t, 6); t.indicate(keep); });
    s.step('At <i>i</i> = 9 the standard cache holds ten pairs and is still growing with every token; the sparse cache too. The two fixed-size models pay instead in what they can recall: a sum or a state of fixed size cannot hold everything it has seen.', t => { setI(t, 9); t.then(0.2).indicate([keep[0], keep[1]], { color: COL.del }).indicate([keep[2], keep[3]], { color: COL.y }); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: Fig. 2.6, fixed-size caches
  function sceneCaches() {
    const s = new Scene('#s-caches');
    const sx = j => 150 + j * 38, bw = 30, rowsY = [90, 210, 330, 450];
    const names = ['(a) window', '(b) average', '(c) recurrent', '(d) hybrid'];
    const mx = 580;
    const tok = (ctx, j, y, state) => {
      const x = sx(j);
      rbox(ctx, x, y - bw / 2, bw, bw, state === 'gone' ? C.GREY_D : COL.kv, COL.kv, state === 'in' ? 0.55 : 0.12, state === 'gone' ? [3, 3] : null);
      drawRich(ctx, String(j), x + bw / 2, y, { size: 13, font: 'sans', color: state === 'gone' ? C.GREY_C : C.WHITE, align: 'center' });
    };
    const slot = (ctx, x, y, text, col, fa = 0.5, w = 48) => { rbox(ctx, x, y - 16, w, 32, col, col, fa); drawRich(ctx, text, x + w / 2, y, { size: 13, font: 'sans', color: C.WHITE, align: 'center' }); };
    const rows = rowsY.map((y, r) => s.custom((ctx, p) => {
      const i = Math.round(p.i), sink = p.sink > 0.5;
      for (let j = 0; j <= i; j++) {
        let st = 'seen';
        if (r === 0 || r === 3) st = j > i - 4 ? 'in' : (r === 0 && sink && j === 0 ? 'in' : 'gone');
        if (r === 1) st = j > i - 4 ? 'in' : 'gone';
        if (r === 2) st = j === i ? 'in' : 'gone';
        tok(ctx, j, y, st);
      }
      if (r === 0) {
        const held = (sink ? [0] : []).concat(range(4).map(k => i - 3 + k));
        held.forEach((j, k) => slot(ctx, mx + k * 54, y, `k,v ${j}`, sink && j === 0 ? COL.y : COL.kv));
        drawRich(ctx, sink ? 'memory: 1 sink + 4' : 'memory: 4 pairs', mx, y - 30, { size: 13, font: 'sans', color: C.GREY_B });
      }
      if (r === 1) { slot(ctx, mx, y, `mean of ${i - 3}..${i}`, COL.kv, 0.5, 130); drawRich(ctx, 'memory: 1 pair', mx, y - 30, { size: 13, font: 'sans', color: C.GREY_B }); }
      if (r === 2) {
        slot(ctx, mx, y, 'Mem', COL.kv, 0.5, 70);
        drawRich(ctx, 'Mem = Update(S_{kv}, Mem_{pre})', mx + 82, y, { size: 14, color: C.GREY_A });
        drawRich(ctx, 'memory: 1 pair', mx, y - 30, { size: 13, font: 'sans', color: C.GREY_B });
        arrowTo(ctx, sx(i) + bw, y, mx - 2, y, COL.kv, 1.3, 6);
      }
      if (r === 3) {
        range(4).forEach(k => slot(ctx, mx + k * 54, y, `k,v ${i - 3 + k}`, COL.kv));
        const comp = []; for (let a = 0; a + 1 <= i - 4; a += 2) comp.push(`c(${a},${a + 1})`);
        const keepC = comp.slice(-2);
        drawRich(ctx, 'Mem: 4 pairs', mx, y - 30, { size: 13, font: 'sans', color: C.GREY_B });
        drawRich(ctx, 'CMem: 2 compressed', mx, y + 44, { size: 13, font: 'sans', color: C.GREY_B });
        keepC.forEach((c, k) => slot(ctx, mx + 196 + k * 76, y + 44, c, COL.kv, 0.18, 70));
      }
    }, { i: 3, sink: 0, opacity: 0 }));
    const nameT = rowsY.map((y, r) => lab(s, { x: 16, y, text: names[r], size: 16, color: C.GREY_A }));
    const head = lab(s, { x: 150, y: 28, text: 'tokens so far (orange: held in memory; dashed: gone)', size: 15, color: C.GREY_B });
    const setI = (t, i) => rows.forEach(o => t.set(o, { i }));
    s.step('Four fixed-size memories after four tokens (positions 0–3). Each one is full already, and none will grow. The window holds the last <i>n<sub>c</sub></i> = 4 pairs exactly; the average holds one summary pair; the recurrent memory holds one state; the hybrid holds four recent pairs and has room for two compressed ones.', t => {
      setI(t, 3); t.fadeIn([head, nameT]).fadeIn(rows, { lag: 0.2 });
    });
    s.step('Two more tokens arrive. The window drops positions 0 and 1 (first in, first out), the average now covers 2–5, and the recurrent memory has absorbed two updates. In the hybrid, the evicted pair (0, 1) is compressed by <i>c</i> = 2 into one pair of the compressed memory, as in the compressive Transformer (2.62)–(2.63).', t => { setI(t, 5); });
    s.step('At position 7 the hybrid’s compressed memory holds c(0,1) and c(2,3): recent context exact, older context in summary. The window has forgotten positions 0–3 entirely.', t => { setI(t, 7); });
    s.step('At position 9 the compressed memory is full too, and c(0,1) is dropped from its far end. Every memory is still the size it was after four tokens; the cost of attending to any of them is fixed.', t => { setI(t, 9); });
    s.step('One cheap and widely used addition: keep the first token as well. Xiao et al. (2024) found that attention piles weight on the first tokens whatever they are, and that evicting them breaks a windowed model; keeping one or a few such <span class="k-y">sink tokens</span> restores it.', t => {
      t.set(rows[0], { sink: 1 }).indicate(nameT[0]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: k-NN LM
  function sceneKnn() {
    const K = D.knn; if (!K) throw new Error('no data');
    const s = new Scene('#s-knn');
    const cx = 250, cy = 300, sc = 54;
    const ang = [200, 320, 95, 30];               // directions of the four neighbours (degrees)
    const pts = K.nbrs.map(([d, w], k) => ({ x: cx + sc * d * Math.cos(ang[k] * Math.PI / 180), y: cy - sc * d * Math.sin(ang[k] * Math.PI / 180), w, d, near: true }));
    const far = [['the', 3.8, 140], ['on', 3.6, 250], ['cat', 4.0, 60], ['the', 4.1, 290], ['dog', 3.9, 175], ['on', 4.2, 345], ['sat', 3.7, 115], ['the', 4.0, 220]];
    far.forEach(([w, d, a]) => pts.push({ x: cx + sc * d * Math.cos(a * Math.PI / 180), y: cy - sc * d * Math.sin(a * Math.PI / 180), w, d, near: false }));
    const dots = pts.map(p => s.custom((ctx, q) => {
      ctx.fillStyle = COL.kv; ctx.beginPath(); ctx.arc(p.x, p.y, q.r, 0, 2 * Math.PI); ctx.fill();
      drawRich(ctx, p.w, p.x + 10, p.y - 12, { size: 14, font: 'sans', color: q.hl > 0.5 ? C.WHITE : C.GREY_B });
      if (q.dl > 0.5) drawRich(ctx, 'd = ' + p.d.toFixed(1), p.x + 10, p.y + 10, { size: 13, font: 'sans', color: COL.cur });
    }, { r: 6, hl: 0, dl: 0, opacity: 0 }));
    const hDot = s.custom((ctx) => { ctx.fillStyle = COL.h; ctx.beginPath(); ctx.arc(cx, cy, 8, 0, 2 * Math.PI); ctx.fill(); drawRich(ctx, 'h_{i}', cx + 12, cy + 14, { size: 18, color: COL.h }); }, { opacity: 0 });
    const circ = s.custom((ctx, q) => { ctx.strokeStyle = COL.cur; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.arc(cx, cy, q.rad, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]); }, { rad: 0, opacity: 0 });
    const plane = lab(s, { x: 30, y: 30, text: 'datastore: (hidden state z, next word w), from training text', size: 15, color: COL.kv });
    const ctxT = lab(s, { x: 30, y: 528, text: 'context: “… the cat sat on the”  →  next word?', size: 15, color: COL.x });
    const bx = j => 640 + j * 52, base = [165, 320, 475], unit = 110;
    const groups = ['Pr_{knn}', 'Pr_{lm}', 'Pr'];
    const gcol = [COL.kv, COL.th, COL.y];
    const bars = base.map((y0, g) => K.vocab.map((w, j) => bar(s, { x: bx(j), y0, w: 32, unit, v: 0, color: gcol[g], label: v => v.toFixed(2), size: 13 })));
    const words = base.map(y0 => K.vocab.map((w, j) => lab(s, { x: bx(j) + 16, y: y0 + 14, text: w, size: 13, color: C.GREY_B, align: 'center' })));
    const gT = base.map((y0, g) => lab(s, { x: 628, y: y0 - 45, text: groups[g], size: 18, color: gcol[g], align: 'right', font: 'math' }));
    const lamT = lab(s, { x: 628, y: base[2] - 20, text: 'λ = 0.25', size: 14, color: C.GREY_B, align: 'right' });
    const near = pts.filter(p => p.near).map(p => dots[pts.indexOf(p)]);
    s.step('A <span class="k-kv">datastore</span> built in one pass over training text: every position contributes its hidden state <b>z</b> and the word that came next. Here are a few entries, drawn in two dimensions.', t => {
      t.fadeIn([plane, dots], { lag: 0.03 });
    });
    s.step('Now the model is at position <i>i</i> of a new text, with <span class="k-h">hidden state <b>h</b><sub><i>i</i></sub></span>. Grow a sphere around it until it holds <i>k</i> = 4 entries, as the book describes the search. Their next words are <i>mat</i>, <i>mat</i>, <i>sat</i> and <i>dog</i>.', t => {
      t.fadeIn([hDot, ctxT]).fadeIn(circ, { dur: 0.2 }).to(circ, { rad: sc * 3.0 + 22 }, { dur: 1.4 }).then(0.1).to(near, { r: 9, hl: 1, dl: 1 }, { dur: 0.4 });
    });
    s.step(`Each neighbour gets weight exp(−<i>d</i>), neighbours that predict the same word add up, and the result is normalised: <span class="k-kv">Pr<sub><i>k</i>nn</sub></span>(mat) = (e<sup>−1</sup> + e<sup>−1.5</sup>)/Σ = ${f3(K.p_knn[2])}. Words no neighbour predicted get 0.`, t => {
      t.fadeIn([bars[0], words[0], gT[0]]); bars[0].forEach((b, j) => t.to(b, { v: K.p_knn[j] }, { dur: 0.8 }));
    });
    s.step('The language model itself has its own <span class="k-th">distribution Pr<sub>lm</sub></span> from <b>h</b><sub><i>i</i></sub>, here less sure: 0.30 on <i>mat</i>, 0.25 on <i>sat</i>.', t => {
      t.fadeIn([bars[1], words[1], gT[1]]); bars[1].forEach((b, j) => t.to(b, { v: K.lm[j] }, { dur: 0.8 }));
    });
    s.step(`Mix them with a fixed <i>λ</i> = ${K.lam} (2.68): Pr = 0.25 Pr<sub><i>k</i>nn</sub> + 0.75 Pr<sub>lm</sub>. <i>mat</i> rises to ${f3(K.mix[2])}. The datastore can be swapped or grown without retraining the model, which is the method’s appeal.`, t => {
      t.fadeIn([bars[2], words[2], gT[2], lamT]); bars[2].forEach((b, j) => t.to(b, { v: K.mix[j] }, { dur: 0.8 }));
    });
    s.step(`For comparison, (2.67) as printed: words with no neighbour get distance 0, the largest logit, so <i>cat</i>, <i>the</i> and <i>on</i> receive ${f3(K.p_book[0])} each and <i>mat</i> only ${f3(K.p_book[2])}. The note below the scene has the details.`, t => {
      bars[0].forEach((b, j) => t.to(b, { v: K.p_book[j], color: COL.del }, { dur: 0.8 }));
      t.set(gT[0], { text: '(2.67) as printed', color: COL.del });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: Fig. 2.7, three uses of a datastore
  function sceneFig27() {
    const s = new Scene('#s-fig27');
    const col = [10, 330, 650], W = 300;
    const title = (k, text) => lab(s, { x: col[k] + W / 2, y: 30, text, size: 16, color: C.WHITE, align: 'center' });
    const panel = k => s.custom(ctx => rbox(ctx, col[k], 50, W, 480, '#272b36', '#101218', 0.6, null, 1), { opacity: 0 });
    const store = k => s.cell(hidden({ x: col[k] + 20, y: 440, w: 110, h: 44, radius: 6, stroke: COL.kv, text: 'datastore', font: 'sans', textSize: 15, textColor: COL.kv }));
    const draw = fn => s.custom(fn, { opacity: 0 });
    // (a) k-NN search inside attention
    const A = [panel(0), title(0, '(a) k-NN search in attention'), store(0),
      box(s, { x: col[0] + 196, y: 300, w: 60, h: 40, text: 'q_{i}', stroke: COL.q, textColor: COL.q, font: 'math', textSize: 18 }),
      draw(ctx => {
        const x = col[0];
        for (let k = 0; k < 4; k++) rbox(ctx, x + 24 + k * 24, 300, 20, 20, COL.kv, COL.kv, 0.5);
        drawRich(ctx, 'Mem_{knn}', x + 70, 336, { size: 14, color: COL.kv, align: 'center' });
        for (let k = 0; k < 3; k++) rbox(ctx, x + 120 + k * 24, 214, 20, 20, COL.kv, COL.kv, 0.25);
        drawRich(ctx, 'local cache Mem', x + 120, 196, { size: 14, font: 'sans', color: C.GREY_B });
        arrowTo(ctx, x + 75, 436, x + 75, 352, COL.kv, 1.5, 7); drawRich(ctx, 'k nearest', x + 84, 396, { size: 13, font: 'sans', color: COL.kv });
        arrowTo(ctx, x + 226, 344, x + 134, 462, C.GREY_C, 1.3, 7, [5, 4]); drawRich(ctx, 'search', x + 190, 410, { size: 13, font: 'sans', color: C.GREY_C });
        arc(ctx, x + 216, 298, x + 75, 296, 70, COL.q, 1.5); arc(ctx, x + 236, 298, x + 160, 236, 40, COL.q, 1.5);
        drawRich(ctx, 'g ⊙ Att(q, Mem)', x + 150, 92, { size: 15, color: C.WHITE, align: 'center' });
        drawRich(ctx, '+ (1 − g) ⊙ Att(q, Mem_{knn})', x + 150, 118, { size: 15, color: C.WHITE, align: 'center' });
      })];
    // (b) k-NN LM
    const B = [panel(1), title(1, '(b) k-NN language model'), store(1),
      box(s, { x: col[1] + 196, y: 300, w: 60, h: 40, text: 'h_{i}', stroke: COL.h, textColor: COL.h, font: 'math', textSize: 18 }),
      draw(ctx => {
        const x = col[1];
        for (let k = 0; k < 4; k++) { rbox(ctx, x + 24 + k * 24, 290, 20, 20, COL.kv, COL.kv, 0.5); rbox(ctx, x + 24 + k * 24, 314, 20, 20, COL.y, COL.y, 0.5); }
        drawRich(ctx, 'z, and next word w', x + 24, 352, { size: 13, font: 'sans', color: C.GREY_B });
        arrowTo(ctx, x + 75, 436, x + 75, 366, COL.kv, 1.5, 7);
        arrowTo(ctx, x + 226, 344, x + 134, 462, C.GREY_C, 1.3, 7, [5, 4]); drawRich(ctx, 'search', x + 190, 410, { size: 13, font: 'sans', color: C.GREY_C });
        arrowTo(ctx, x + 70, 286, x + 140, 170, COL.kv, 1.5, 7); drawRich(ctx, 'Pr_{knn}', x + 60, 220, { size: 15, color: COL.kv, align: 'right' });
        arrowTo(ctx, x + 226, 296, x + 166, 170, COL.th, 1.5, 7); drawRich(ctx, 'Pr_{lm}', x + 240, 230, { size: 15, color: COL.th });
        ctx.strokeStyle = C.WHITE; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(x + 152, 155, 14, 0, 2 * Math.PI); ctx.moveTo(x + 142, 155); ctx.lineTo(x + 162, 155); ctx.moveTo(x + 152, 145); ctx.lineTo(x + 152, 165); ctx.stroke();
        arrowTo(ctx, x + 152, 140, x + 152, 104, C.WHITE, 1.5, 7);
        drawRich(ctx, 'λ Pr_{knn} + (1 − λ) Pr_{lm}', x + 150, 88, { size: 15, color: C.WHITE, align: 'center' });
      })];
    // (c) RAG
    const Cc = [panel(2), title(2, '(c) retrieval-augmented generation'), store(2),
      s.cell(hidden({ x: col[2] + 150, y: 440, w: 140, h: 44, radius: 4, stroke: COL.x, text: 'x: question', font: 'sans', textSize: 14, textColor: COL.x })),
      s.cell(hidden({ x: col[2] + 20, y: 300, w: 120, h: 30, radius: 4, stroke: COL.kv, text: 'c_{1}: passage', font: 'sans', textSize: 13, textColor: COL.kv })),
      s.cell(hidden({ x: col[2] + 20, y: 336, w: 120, h: 30, radius: 4, stroke: COL.kv, text: 'c_{2}: passage', font: 'sans', textSize: 13, textColor: COL.kv })),
      s.cell(hidden({ x: col[2] + 160, y: 230, w: 130, h: 72, radius: 4, stroke: C.GREY_B, text: '', font: 'sans', textSize: 13 })),
      s.cell(hidden({ x: col[2] + 170, y: 110, w: 110, h: 44, radius: 6, stroke: COL.th, text: 'LLM', font: 'sans', textSize: 17, textColor: COL.th })),
      draw(ctx => {
        const x = col[2];
        drawRich(ctx, "x′ = g(c_{1}, c_{2}, x)", x + 225, 218, { size: 14, color: C.WHITE, align: 'center' });
        rbox(ctx, x + 168, 240, 114, 20, COL.kv, COL.kv, 0.2); drawRich(ctx, 'c_{1} … c_{k}', x + 225, 250, { size: 13, color: COL.kv, align: 'center' });
        rbox(ctx, x + 168, 270, 114, 20, COL.x, COL.x, 0.2); drawRich(ctx, 'x', x + 225, 280, { size: 13, color: COL.x, align: 'center' });
        arrowTo(ctx, x + 75, 436, x + 75, 370, COL.kv, 1.5, 7);
        arrowTo(ctx, x + 150, 462, x + 134, 462, C.GREY_C, 1.3, 7, [5, 4]); drawRich(ctx, 'search', x + 150, 498, { size: 13, font: 'sans', color: C.GREY_C });
        arrowTo(ctx, x + 142, 330, x + 160, 300, COL.kv, 1.4, 7);
        arrowTo(ctx, x + 225, 438, x + 225, 304, COL.x, 1.4, 7);
        arrowTo(ctx, x + 225, 204, x + 225, 158, C.GREY_B, 1.4, 7);
        arrowTo(ctx, x + 225, 108, x + 225, 76, COL.y, 1.5, 7); drawRich(ctx, 'answer y', x + 235, 86, { size: 14, font: 'sans', color: COL.y });
      })];
    s.step('Three ways to use a datastore, all three driven by a nearest-neighbour search. First, inside attention (Wu et al., 2021): the query attends to the local cache and to the <i>k</i> retrieved key-value pairs separately, and a learned gate <b>g</b> mixes the two results.', t => { t.fadeIn(A, { lag: 0.1 }); });
    s.step('Second, at the output (Khandelwal et al., 2020): the hidden state retrieves stored states whose next words become a distribution, mixed with the model’s own by a fixed <i>λ</i>. The model is not changed at all.', t => { t.fadeIn(B, { lag: 0.1 }); });
    s.step('Third, at the input (RAG): the question itself is the search query, the retrieved passages are pasted into a prompt template <i>g</i>, and the unchanged LLM reads the longer input <b>x</b>′. The memory is text, which is why this is by far the most used of the three.', t => { t.fadeIn(Cc, { lag: 0.1 }); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: MHA, GQA, MQA, cross-layer
  function sceneGqa() {
    const s = new Scene('#s-gqa');
    const H = 8, qx = j => 150 + j * 74, qy = 140, ky = 330, cw = 52;
    const Q = range(H).map(j => s.cell(hidden({ x: qx(j), y: qy, w: cw, h: 40, radius: 4, stroke: COL.q, fill: COL.q, fillOpacity: 0.25, text: `q^{[${j + 1}]}`, textSize: 15, textColor: C.WHITE })));
    const KV = range(H).map(j => s.cell(hidden({ x: qx(j), y: ky, w: cw, h: 40, radius: 4, stroke: COL.kv, fill: COL.kv, fillOpacity: 0.45, text: `K,V ${j + 1}`, font: 'sans', textSize: 13, textColor: C.WHITE })));
    const lines = range(H).map(j => s.line(hidden({ x1: qx(j) + cw / 2, y1: qy + 42, x2: qx(j) + cw / 2, y2: ky - 2, color: COL.q, width: 1.6 })));
    const Q2 = range(H).map(j => s.cell(hidden({ x: qx(j), y: 48, w: cw, h: 36, radius: 4, stroke: COL.q, dash: [4, 3], text: `q^{[${j + 1}]}`, textSize: 14, textColor: C.GREY_A })));
    const lines2 = range(H).map(j => s.line(hidden({ x1: qx(j) + cw / 2, y1: 86, x2: qx(j) + cw / 2, y2: ky - 2, color: COL.q, width: 1, dash: [4, 4] })));
    const lq = lab(s, { x: 135, y: qy + 20, text: 'queries', size: 15, color: COL.q, align: 'right' });
    const lk = lab(s, { x: 135, y: ky + 20, text: 'cached', size: 15, color: COL.kv, align: 'right' });
    const layerT = [lab(s, { x: 760, y: 66, text: 'layer l', size: 15, color: C.GREY_A }), lab(s, { x: 760, y: 160, text: 'layer l − 1', size: 15, color: C.GREY_A })];
    const title = lab(s, { x: 480, y: 30, text: '', size: 19, color: C.WHITE, align: 'center' });
    const meter = s.custom((ctx, p) => {
      const x0 = 150, w = 570 * p.n / 8;
      rbox(ctx, x0, 430, 570, 26, '#272b36', null, 0);
      rbox(ctx, x0, 430, w, 26, COL.kv, COL.kv, 0.55);
      drawRich(ctx, `cache per token per layer: 2 × ${Math.round(p.n)} × 128 = ${big(2 * Math.round(p.n) * 128)} numbers`, x0, 482, { size: 16, font: 'sans', color: C.GREY_A });
      const pct = 100 * p.n / 8, pctStr = Math.abs(pct - 12.5) < 0.25 ? '12.5' : String(Math.round(pct));
      drawRich(ctx, `${pctStr}% of multi-head`, x0 + 570, 412, { size: 16, font: 'sans', color: COL.kv, align: 'right' });
    }, { n: 8, opacity: 0 });
    const layout = (t, ng, d = 0.8) => {
      const g = H / ng;
      range(H).forEach(k => {
        const grp = Math.floor(k / g), cxg = (qx(grp * g) + qx(grp * g + g - 1)) / 2;
        if (k < ng) t.to(KV[k], { x: (qx(k * g) + qx(k * g + g - 1)) / 2, opacity: 1, text: ng === 1 ? 'K,V' : `K,V ${k + 1}` }, { dur: d * 0.75, delay: d * 0.25 });
        else t.to(KV[k], { opacity: 0 }, { dur: d * 0.2 });
        t.to(lines[k], { x2: cxg + cw / 2 }, { dur: d * 0.75, delay: d * 0.25 });
      });
      t.to(meter, { n: ng }, { dur: d });
    };
    s.step('Multi-head attention with <i>τ</i> = 8 heads: each query head has its own keys and values, and all eight sets are cached. Heads of width <i>d<sub>h</sub></i> = 128 make 2 × 8 × 128 = 2,048 cached numbers per token per layer.', t => {
      t.set(title, { text: 'multi-head attention: n_{g} = τ = 8' }).fadeIn([title, Q, KV, lines, lq, lk, meter]);
    });
    s.step('Grouped-query attention with <i>n<sub>g</sub></i> = 4: heads 1–2 share one set, heads 3–4 the next, and so on. The queries are unchanged; the cache halves.', t => {
      t.to(title, { opacity: 0 }, { dur: 0.2 }).then().set(title, { text: 'grouped-query attention: n_{g} = 4' }).fadeIn(title, { dur: 0.2 }); layout(t, 4);
    });
    s.step('<i>n<sub>g</sub></i> = 2: four query heads per set, a quarter of the cache. This is Fig. 2.8(d), and 8 key-value heads for 32 or 64 query heads is the setting of the Llama 2 70B and Llama 3 8B/70B models.', t => {
      t.to(title, { opacity: 0 }, { dur: 0.2 }).then().set(title, { text: 'grouped-query attention: n_{g} = 2' }).fadeIn(title, { dur: 0.2 }); layout(t, 2);
    });
    s.step('Multi-query attention, <i>n<sub>g</sub></i> = 1: one set for all heads, an eighth of the cache. The saving is largest here and so is the risk to quality, which is why GQA, in between, is what most models use.', t => {
      t.to(title, { opacity: 0 }, { dur: 0.2 }).then().set(title, { text: 'multi-query attention: n_{g} = 1' }).fadeIn(title, { dur: 0.2 }); layout(t, 1);
    });
    s.step('Sharing can also cross layers (Fig. 2.8e): the queries of layer <i>l</i> read the keys and values cached for layer <i>l</i> − 1, so layer <i>l</i> stores none of its own. That cuts the <i>L</i> factor of the cache instead.', t => {
      t.to(title, { opacity: 0 }, { dur: 0.2 }); layout(t, 2, 0.6); t.then(0.2);
      t.fadeIn([Q2, layerT], { lag: 0.03 });
      range(H).forEach(j => { const g = 4, grp = Math.floor(j / g); t.set(lines2[j], { x2: (qx(grp * g) + qx(grp * g + g - 1)) / 2 + cw / 2 }); });
      t.fadeIn(lines2, { lag: 0.03 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 9: Fig. 2.9
  function sceneFig29() {
    const s = new Scene('#s-fig29');
    const mk = y => axes(s, { x: 120, y, w: 600, h: 100, xr: [0, 2048], yr: [-1.3, 1.3], xticks: [0, 1024, 2048], yticks: [-1, 0, 1], size: 13, ylabel: 'value', ylabelGap: 40, xfmt: v => v.toLocaleString('en-US') });
    const As = [mk(40), mk(205), mk(370)];
    const train = range(9).map(k => k * 128), test = range(8).map(k => 1152 + k * 128);
    const g = rng(29), memo = train.map(() => g.u() * 2 - 1);
    const f = p => Math.sin(2 * Math.PI * p / 700), fi = p => Math.sin(2 * Math.PI * p / 341);
    const dot = (A, x, y, col) => A.dot({ vx: x, vy: y, color: col, r: 5 });
    const a1 = train.map((p, k) => dot(As[0], p, memo[k], COL.x));
    const q1 = test.map(p => s.text(hidden({ x: As[0].X(p), y: As[0].Y(0), text: '?', size: 18, color: COL.del, font: 'sans', align: 'center' })));
    const b1 = train.map(p => dot(As[1], p, f(p), COL.x)), b2 = test.map(p => dot(As[1], p, f(p), COL.del));
    const bc = As[1].curve(p => f(p), { color: C.GREY_B, width: 1.6 }), bcx = As[1].curve(x => (x >= 1024 ? f(x) : NaN), { color: C.GREY_C, width: 1.6, dash: [4, 4] });
    const c1 = train.map(p => dot(As[2], p, fi(p), COL.x)), c2 = range(8).map(k => 64 + k * 128).map(p => dot(As[2], p, fi(p), COL.del));
    const cc = As[2].curve(x => (x <= 1024 ? fi(x) : NaN), { color: C.GREY_B, width: 1.6 });
    const vl = As.map(A => A.vline(1024, { color: C.GREY_B, dash: [5, 4] }));
    const tl = [['(a) a value per position', 40], ['(b) extrapolation', 205], ['(c) interpolation', 370]].map(([t, y]) => lab(s, { x: 740, y: y + 50, text: t, size: 16, color: C.WHITE }));
    const xl = lab(s, { x: 420, y: 520, text: 'position (trained up to 1,024)', size: 14, color: C.GREY_B, align: 'center' });
    s.step('Blue points are positions seen in training, up to 1,024. A learned table of position vectors (2.74) stores one value per trained position, and positions 1,025 to 2,048 have no entry at all.', t => {
      t.fadeIn([As[0].frame, vl[0], tl[0], xl]).fadeIn(a1, { lag: 0.04 }).then(0.2).fadeIn(q1, { lag: 0.04 });
    });
    s.step('Extrapolation: if the encoding is a function of position, such as a sinusoid, it has a value at every position, and the red test positions land on the continuation of the curve.', t => {
      t.fadeIn([As[1].frame, vl[1], tl[1]]).fadeIn(b1, { lag: 0.04 }).set(bc, { opacity: 1 }).to(bc, { u: 1 }, { dur: 1.2 }).then(0.1).set(bcx, { opacity: 1, u: 1 }).fadeIn(b2, { lag: 0.05 });
    });
    s.step('Interpolation: read position <i>p</i> of the long sequence as <i>p</i>/2. All 2,048 positions now fall inside the trained range, the new ones between the old ones. The curve is the one the model learned; nothing has to be extrapolated, but neighbours are now closer together than anything seen in training.', t => {
      t.fadeIn([As[2].frame, vl[2], tl[2]]).fadeIn(c1, { lag: 0.04 }).set(cc, { opacity: 1 }).to(cc, { u: 1 }, { dur: 1.0 }).then(0.1).fadeIn(c2, { lag: 0.05 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 10: Fig. 2.11, T5 and ALiBi biases
  function sceneBias() {
    const s = new Scene('#s-bias');
    const n = 7, cs = 36, p = 38, gx = [90, 470], gy = 56;
    const scores = [0.8, 1.5, 0.2, 1.1, 0.4, 0.9, 1.0];                 // q_6 k_j^T / sqrt(d), j = 0..6
    const nb = 3, dmax = 5, half = (nb + 1) / 2;
    const bucket = o => (o < half ? o : Math.min(nb, half + Math.floor((Math.log(o) - Math.log(half)) / (Math.log(dmax) - Math.log(half)) * half)));
    const u = [0.5, 0.3, -0.2, -0.6], beta = 0.5;
    const L = range(n).map(i => range(n).map(j => s.cell(hidden({ x: gx[0] + j * p, y: gy + i * p, w: cs, h: cs, stroke: j <= i ? COL.q : C.GREY_D, dash: j <= i ? null : [3, 3],
      fill: COL.q, fillOpacity: j <= i ? (i === 6 ? 0.18 + 0.25 * scores[j] : 0.2) : 0, text: i === 6 ? f1(scores[j]) : '', font: 'sans', textSize: 13 }))));
    const R = range(n).map(i => range(n).map(j => s.cell(hidden({ x: gx[1] + j * p, y: gy + i * p, w: cs, h: cs, stroke: j <= i ? COL.th : C.GREY_D, dash: j <= i ? null : [3, 3],
      fill: COL.th, fillOpacity: 0, text: '', font: 'math', textSize: 14 }))));
    const tl = [lab(s, { x: gx[0] + 3.5 * p, y: 30, text: 'scores q_{i}k_{j}^{T}/√d', size: 16, color: COL.q, align: 'center', font: 'math' }),
      lab(s, { x: gx[1] + 3.5 * p, y: 30, text: '', size: 16, color: COL.th, align: 'center', font: 'math' })];
    const plus = lab(s, { x: 430, y: gy + 3.5 * p, text: '+', size: 30, color: C.WHITE, align: 'center' });
    const rowArrow = lab(s, { x: gx[0] - 10, y: gy + 6 * p + cs / 2, text: 'i = 6 →', size: 14, color: COL.cur, align: 'right' });
    const bx = j => 120 + j * 110, by = 520, unit = 280;
    const before = range(n).map(j => bar(s, { x: bx(j), y0: by, w: 34, unit, v: 0, color: COL.q, hl: 0.15, label: v => v.toFixed(2), size: 13 }));
    const after = range(n).map(j => bar(s, { x: bx(j) + 40, y0: by, w: 34, unit, v: 0, color: COL.th, hl: 0.8, label: v => v.toFixed(2), size: 13 }));
    const jl = lab(s, { x: 100, y: by - 10, text: 'α(6, j):', size: 14, color: C.GREY_B, align: 'right' });
    const leg = lab(s, { x: 870, y: 345, text: '', size: 14, color: C.GREY_B, align: 'right' });
    const sm = z => { const m = Math.max(...z), e = z.map(x => Math.exp(x - m)), Z = e.reduce((a, b) => a + b, 0); return e.map(x => x / Z); };
    const a0 = sm(scores);
    const t5 = range(n).map(j => scores[j] + u[bucket(6 - j)]), a1 = sm(t5);
    const al = range(n).map(j => scores[j] - beta * (6 - j)), a2 = sm(al);
    const setT5 = t => { R.forEach((row, i) => row.forEach((c, j) => { if (j <= i) { const b = bucket(i - j); t.set(c, { text: `u_{${b}}`, fillOpacity: 0.12 + 0.13 * b, stroke: COL.th, textColor: C.WHITE }); } })); };
    const setAl = t => { R.forEach((row, i) => row.forEach((c, j) => { if (j <= i) t.to(c, { text: i === j ? '0' : i - j === 1 ? '−β' : `−${i - j}β`, fill: COL.del, stroke: COL.del, fillOpacity: 0.06 + 0.07 * (i - j) }, { dur: 0.5 }); })); };
    s.step('The causal score matrix for seven positions; the bottom row is query 6 against keys 0–6, with example scores. Nothing in these numbers says how far apart two tokens are.', t => {
      t.fadeIn([tl[0], L.flat(), rowArrow], { lag: 0.004 });
    });
    s.step('The T5 bias for <i>n<sub>b</sub></i> = 3 and dist<sub>max</sub> = 5, as in Fig. 2.11(a). Offsets 0 and 1 have buckets of their own; offsets 2–3 share <i>u</i><sub>2</sub>; 4 and everything beyond share <i>u</i><sub>3</sub>. Every entry on a diagonal has the same offset and so the same bias, and the <span class="k-th"><i>u</i></span> are learned.', t => {
      setT5(t); t.set(tl[1], { text: 'T5 bias u_{b(i−j)}' }).fadeIn([tl[1], plus]).fadeIn(R.flat(), { lag: 0.004 });
    });
    s.step(`With learned values <i>u</i> = (${u.map(f1).join(', ')}), row 6 changes. Before (pink): the weights follow the scores, and key 1, the highest, gets ${f2(a0[1])}. After (teal): the near keys gain and the far ones lose; key 6 goes from ${f2(a0[6])} to ${f2(a1[6])}.`, t => {
      t.set(leg, { text: 'pink: scores only   teal: scores + bias' }).fadeIn([jl, leg, before, after]);
      before.forEach((b, j) => t.to(b, { v: a0[j] }, { dur: 0.7 }));
      t.then(0.2); after.forEach((b, j) => t.to(b, { v: a1[j] }, { dur: 0.7 }));
    });
    s.step('ALiBi replaces the learned table by a fixed penalty, −<i>β</i> per step of distance (Fig. 2.11b). There is nothing to train and nothing that stops at a maximum offset: position 10,000 back gets −10,000<i>β</i>.', t => {
      t.to(tl[1], { opacity: 0 }, { dur: 0.2 }).then().set(tl[1], { text: 'ALiBi bias −β(i − j)', color: COL.del }).fadeIn(tl[1], { dur: 0.2 });
      setAl(t);
    });
    s.step(`With <i>β</i> = ${beta}, row 6 tilts hard toward recent keys: key 6 now gets ${f2(a2[6])} and key 1, the best match by content, ${f2(a2[1])}. That is why each head gets its own <i>β</i>: heads with a small slope can still look far back.`, t => {
      after.forEach((b, j) => t.to(b, { v: a2[j], color: COL.del }, { dur: 0.7 }));
      t.set(leg, { text: 'pink: scores only   red: scores + ALiBi' });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 11: RoPE, Fig. 2.12
  function sceneRope() {
    const s = new Scene('#s-rope');
    const cx = 290, cy = 290, Rr = 190, deg = Math.PI / 180;
    const plane = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(cx, cy, Rr, 0, 2 * Math.PI); ctx.stroke();
      ctx.strokeStyle = C.GREY_C; ctx.beginPath(); ctx.moveTo(cx - Rr - 30, cy); ctx.lineTo(cx + Rr + 30, cy); ctx.moveTo(cx, cy + Rr + 30); ctx.lineTo(cx, cy - Rr - 30); ctx.stroke();
      drawRich(ctx, 'x_{1}', cx + Rr + 34, cy + 14, { size: 15, color: C.GREY_B }); drawRich(ctx, 'x_{2}', cx + 8, cy - Rr - 26, { size: 15, color: C.GREY_B });
    }, { opacity: 0 });
    const vec = (col, name) => s.custom((ctx, p) => {
      const a = p.a * deg, len = Rr * p.len, x = cx + len * Math.cos(a), y = cy - len * Math.sin(a);
      arrowTo(ctx, cx, cy, x, y, col, 3, 11);
      drawRich(ctx, p.lab || name, x + 12 * Math.cos(a) + (Math.cos(a) < 0 ? -6 : 4), y - 12 * Math.sin(a), { size: 17, color: col, align: Math.cos(a) < -0.2 ? 'right' : 'left' });
    }, { a: 0, len: 0.85, lab: '', opacity: 0 });
    const angArc = s.custom((ctx, p) => {
      const r = p.r, a1 = Math.min(p.a1, p.a2) * deg, a2 = Math.max(p.a1, p.a2) * deg;
      ctx.strokeStyle = COL.cur; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(cx, cy, r, -a2, -a1); ctx.stroke();
      const m = (a1 + a2) / 2; drawRich(ctx, p.lab, cx + (r + 18) * Math.cos(m), cy - (r + 18) * Math.sin(m), { size: 16, color: COL.cur, align: 'center' });
    }, { a1: 0, a2: 0, r: 60, lab: '', opacity: 0 });
    const x0 = vec(COL.x, 'x'), xr = vec(COL.x, ''), cat = vec(COL.x, 'cat'), slp = vec(COL.y, 'sleeping');
    const info = range(5).map(k => lab(s, { x: 560, y: 90 + k * 34, text: '', size: 17, color: C.GREY_A }));
    const th = 30, a0 = 50;
    const tC = 110, tS = 20, thR = 20;      // cat and sleeping embeddings, rotation 20 degrees per position
    const dotv = (a, b) => 0.85 * 0.85 * Math.cos((a - b) * deg);
    // the clocks of a d = 8 embedding: theta_k = 10000^(-2(k-1)/8) = 1, 0.1, 0.01, 0.001 rad per position
    const thetas = [1, 0.1, 0.01, 0.001], ccx = k => 330 + (k % 2) * 300, ccy = k => 190 + Math.floor(k / 2) * 210;
    const clocks = s.custom((ctx, p) => {
      thetas.forEach((tk, k) => {
        const x = ccx(k), y = ccy(k), r = 62, a = p.t * tk;
        ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke();
        arrowTo(ctx, x, y, x + r * 0.9 * Math.cos(a), y - r * 0.9 * Math.sin(a), COL.x, 2.5, 8);
        drawRich(ctx, `pair ${k + 1}: θ = ${tk}`, x, y + r + 18, { size: 14, font: 'sans', color: C.GREY_B, align: 'center' });
      });
      drawRich(ctx, `position t = ${Math.round(p.t)}`, 480, 40, { size: 20, font: 'sans', color: COL.cur, align: 'center' });
    }, { t: 0, opacity: 0 });
    s.step('A token embedding with two dimensions is an arrow in the plane. RoPE will encode the token’s position by turning this arrow, not by adding anything to it.', t => {
      t.set(x0, { a: a0, lab: 'x' }).set(info[0], { text: 'Ro(x, θ) = x R_{θ}  (2.86)' }).fadeIn([plane, x0, info[0]]);
    });
    s.step(`One step of rotation: <b>x</b><i>R<sub>θ</sub></i> turns <b>x</b> counter-clockwise by <i>θ</i> = ${th}° (Fig. 2.12a). The length is unchanged, so whatever the vector meant, it still means.`, t => {
      t.set(xr, { a: a0, lab: 'xR_{θ}' }).fadeIn(xr, { dur: 0.2 }).to(xr, { a: a0 + th }, { dur: 0.8 });
      t.set(angArc, { a1: a0, a2: a0, lab: 'θ' }).fadeIn(angArc, { dur: 0.2 }).to(angArc, { a2: a0 + th }, { dur: 0.8 });
    });
    s.step('A token at position <i>t</i> is turned <i>t</i> times, Ro(<b>x</b>, <i>tθ</i>) (2.87), Fig. 2.12(b). Position 3 here: 90° from where it started. Its angle records where it is in the sequence.', t => {
      t.set(xr, { lab: 'xR_{3θ}' }).to(xr, { a: a0 + 3 * th }, { dur: 1.0 }).set(angArc, { lab: '3θ' }).to(angArc, { a2: a0 + 3 * th }, { dur: 1.0 });
      t.set(info[1], { text: 'Ro(x, tθ) = x R_{tθ}  (2.87)' }).fadeIn(info[1]);
    });
    const c1 = tC + 2 * thR, s1 = tS + 4 * thR, c2 = tC + 9 * thR, s2 = tS + 11 * thR;
    s.step(`Two words, “The<sub>1</sub> <b>cat</b><sub>2</sub> is<sub>3</sub> <b>sleeping</b><sub>4</sub>”, with <i>θ</i> = ${thR}°. <i>cat</i> is turned 2<i>θ</i>, <i>sleeping</i> 4<i>θ</i>. The angle between them is now ${Math.abs(c1 - s1)}°, and their dot product, which is what attention sees, is ${f3(dotv(c1, s1))}.`, t => {
      t.fadeOut([x0, xr], { dur: 0.3 }).fadeOut(angArc, { dur: 0.3 });
      t.then().set(cat, { a: tC, lab: 'cat₂' }).set(slp, { a: tS, lab: 'sleeping₄' }).fadeIn([cat, slp]).then(0.1).to(cat, { a: c1 }, { dur: 0.8 }).to(slp, { a: s1 }, { dur: 0.8 });
      t.then().set(angArc, { a1: s1, a2: c1, r: 70, lab: `${Math.abs(c1 - s1)}°` }).fadeIn(angArc, { dur: 0.3 });
      t.set(info[2], { text: `cat at 2, sleeping at 4:  q·k = ${f3(dotv(c1, s1))}` }).fadeIn(info[2]);
    });
    s.step(`The same two words later in another sentence, <i>cat</i> at 9 and <i>sleeping</i> at 11. Both arrows have turned much further, by 9<i>θ</i> and 11<i>θ</i>, but the gap is still 2 positions, so the angle between them is still ${Math.abs(c2 - s2)}° and the dot product is still ${f3(dotv(c2, s2))}. That is (2.90): <b>x</b><i>R<sub>tθ</sub></i>(<b>y</b><i>R<sub>sθ</sub></i>)<sup>T</sup> = <b>x</b><i>R</i><sub>(<i>t</i>−<i>s</i>)<i>θ</i></sub><b>y</b><sup>T</sup>.`, t => {
      t.fadeOut(angArc, { dur: 0.2 }).set(cat, { lab: 'cat₉' }).set(slp, { lab: 'sleeping₁₁' }).to(cat, { a: c2 }, { dur: 1.2 }).to(slp, { a: s2 }, { dur: 1.2 });
      t.then().set(angArc, { a1: s2, a2: c2, r: 70, lab: `${Math.abs(c2 - s2)}°` }).fadeIn(angArc, { dur: 0.3 });
      t.set(info[3], { text: `cat at 9, sleeping at 11:  q·k = ${f3(dotv(c2, s2))}` }).fadeIn(info[3]).then(0.2).indicate([info[2], info[3]]);
    });
    s.step('A real embedding has <i>d</i>/2 such pairs, each turning at its own speed <i>θ<sub>k</sub></i> = 10000<sup>−2(<i>k</i>−1)/<i>d</i></sup>; here <i>d</i> = 8, so 1, 0.1, 0.01 and 0.001 radians per position. Over 30 positions the first pair spins almost five times while the last barely moves: fast pairs tell neighbours apart, slow pairs tell distant positions apart.', t => {
      t.fadeOut([cat, slp, angArc, info, plane], { dur: 0.4 }).then().fadeIn(clocks).then(0.2).to(clocks, { t: 30 }, { dur: 4, ease: 'linear' });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 12: needle in a haystack
  function sceneNeedle() {
    const s = new Scene('#s-needle');
    const n = 40, x0 = 60, w = 840, cw = w / n;
    const strip = s.custom((ctx, p) => {
      const N = Math.round(p.n), c = w / N, needle = Math.min(N - 1, Math.round(p.depth * (N - 1)));
      for (let k = 0; k < N; k++) rbox(ctx, x0 + k * c + 1, 150, c - 2, 40, k === needle ? COL.y : C.GREY_D, k === needle ? COL.y : '#333', k === needle ? 0.7 : 0.6, null, 1);
      drawRich(ctx, `context of ${p.lenLab}`, x0, 130, { size: 15, font: 'sans', color: C.GREY_B });
      drawRich(ctx, `needle at ${Math.round(p.depth * 100)}% depth`, Math.min(x0 + w - 80, Math.max(x0 + 80, x0 + needle * c + c / 2)), 212, { size: 14, font: 'sans', color: COL.y, align: 'center' });
    }, { n: 40, depth: 0.25, lenLab: '8K tokens', opacity: 0 });
    const needleT = lab(s, { x: 60, y: 60, text: 'needle: “The passkey is 71432.”   hidden inside filler text', size: 16, color: COL.y });
    const qT = s.cell(hidden({ x: 600, y: 232, w: 300, h: 40, radius: 4, stroke: COL.x, text: 'Q: What is the passkey?', font: 'sans', textSize: 15, textColor: COL.x }));
    const aT = s.cell(hidden({ x: 600, y: 280, w: 300, h: 40, radius: 4, stroke: COL.y, text: 'A: 71432', font: 'sans', textSize: 15, textColor: COL.y }));
    const lens = ['8K', '16K', '32K', '64K', '128K'], deps = [0, 0.25, 0.5, 0.75, 1];
    const gx = 260, gy = 342, gc = 64, gr = 28;
    const grid = s.custom((ctx, p) => {
      lens.forEach((l, c) => drawRich(ctx, l, gx + c * gc + gc / 2, gy + 5 * gr + 15, { size: 13, font: 'sans', color: C.GREY_B, align: 'center' }));
      deps.forEach((d, r) => drawRich(ctx, `${d * 100}%`, gx - 10, gy + r * gr + gr / 2, { size: 13, font: 'sans', color: C.GREY_B, align: 'right' }));
      for (let r = 0; r < 5; r++) for (let c = 0; c < 5; c++) {
        const on = Math.round(p.cr) === r && Math.round(p.cc) === c;
        rbox(ctx, gx + c * gc + 2, gy + r * gr + 2, gc - 4, gr - 4, on ? COL.cur : C.GREY_D, on ? COL.cur : null, on ? 0.35 : 0, null, on ? 2 : 1);
      }
      drawRich(ctx, 'depth', gx - 56, gy - 14, { size: 13, font: 'sans', color: C.GREY_B });
      drawRich(ctx, 'context length', gx + 2.5 * gc, gy + 5 * gr + 36, { size: 13, font: 'sans', color: C.GREY_B, align: 'center' });
      drawRich(ctx, 'one cell = one prompt,', gx + 5 * gc + 24, gy + 2 * gr, { size: 14, font: 'sans', color: C.GREY_B }); drawRich(ctx, 'coloured by whether', gx + 5 * gc + 24, gy + 2.8 * gr, { size: 14, font: 'sans', color: C.GREY_B }); drawRich(ctx, 'the answer was right', gx + 5 * gc + 24, gy + 3.6 * gr, { size: 14, font: 'sans', color: C.GREY_B });
    }, { cr: 1, cc: 0, opacity: 0 });
    s.step('A needle-in-a-haystack test. One sentence with a fact (the <span class="k-y">needle</span>) is placed at some depth of a long filler text, and the question at the end asks for it. Here the context is 8K tokens and the needle sits a quarter of the way in.', t => {
      t.fadeIn([needleT, strip]).then(0.2).fadeIn(qT);
    });
    s.step('A model that can use its whole window answers with the passkey. The test is cheap to generate and its answer is exact, which is why it became the first long-context check reported for new models.', t => { t.fadeIn(aT).indicate(aT); });
    s.step('One prompt says little. The test is repeated with the needle at many depths and the context at many lengths, and the results are drawn as a grid. Move the needle to the middle and to the end: each placement is a separate cell.', t => {
      t.fadeIn(grid).to(strip, { depth: 0.5 }, { dur: 0.8 }).to(grid, { cr: 2 }, { dur: 0.01, delay: 0.4 }).then(0.4).to(strip, { depth: 1 }, { dur: 0.8 }).to(grid, { cr: 4 }, { dur: 0.01, delay: 0.4 });
    });
    s.step('Then grow the context: the same needle in 32K and in 128K tokens of filler. The grid on this page is empty on purpose: it shows the shape of the test, not anyone’s results. Many model reports since 2024 show such grids almost entirely passed (Gemini Team, 2024, for example), and the benchmarks in “Since the book” explain why that says less than it seems.', t => {
      t.set(strip, { lenLab: '32K tokens' }).to(strip, { n: 60 }, { dur: 0.8 }).to(grid, { cc: 2 }, { dur: 0.01, delay: 0.4 }).then(0.4).set(strip, { lenLab: '128K tokens' }).to(strip, { n: 90 }, { dur: 0.8 }).to(grid, { cc: 4 }, { dur: 0.01, delay: 0.4 });
    });
    s.done();
    void cw;
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch02b]', fn.name, e); } };
  [sceneCost, sceneSeqpar, sceneLinear, sceneFig25, sceneCaches, sceneKnn, sceneFig27, sceneGqa, sceneFig29, sceneBias, sceneRope, sceneNeedle].forEach(run);
})();
