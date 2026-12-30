/* Xiao & Zhu, Sections 5.2-5.3 — interactive figures and measured charts. Data: window.CH05B (assets/ch05b-data.js). */
(function () {
  'use strict';
  const { chart, rng } = Companion;
  const D = window.CH05B || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  // The book's colour key: prompt x blue, output y green, model teal, KV orange, verifier gold, pruned red.
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const pct = v => (100 * v).toFixed(1) + '%';
  const pct0 = v => Math.round(100 * v) + '%';
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const cw = el => (el.closest('details') ? { W: 560, H: 320, R: 34, L: 56 } : null);
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const want = new URLSearchParams(location.search).get(`${el.id}-${name}`);   // for checking: ?w-gpu-what=pre opens that view
    if (want && options.some(o => o[0] === want)) cur = want;
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  const fmt = (v, d = 1) => v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });

  // ------------------------------------------------------------------ the engine simulator (a port of serve() in code/ch05b_examples.py)
  function serve(reqs, policy, maxSeqs, chunk, cost) {
    const [f, a, b, c] = cost;
    const arrivals = reqs.slice().sort((x, y) => x.arrive - y.arrive || x.rid - y.rid);
    let ai = 0, queue = [], batch = [], t = 0;
    for (const r of reqs) { r.filled = 0; r.made = 0; r.times = []; r.admit = null; }
    while (ai < arrivals.length || queue.length || batch.length) {
      while (ai < arrivals.length && arrivals[ai].arrive <= t) queue.push(arrivals[ai++]);
      if (!queue.length && !batch.length) { t = arrivals[ai].arrive; continue; }
      if (policy !== 'request' || !batch.length) while (queue.length && batch.length < maxSeqs) { const r = queue.shift(); r.admit = t; batch.push(r); }
      let P = 0, Dn = 0;
      const plan = [];
      if (policy === 'request' && batch.some(r => r.filled < r.prompt)) {
        P = Math.max(...batch.map(r => r.prompt)) * batch.length;
        batch.forEach(r => plan.push([r, r.prompt]));
      } else {
        let left = policy === 'chunked' ? chunk : Infinity;
        for (const r of batch) {
          if (r.filled < r.prompt) { const n = Math.min(r.prompt - r.filled, left); if (n > 0) { left -= n; P += n; plan.push([r, n]); } }
          else { Dn++; plan.push([r, 0]); }
        }
      }
      t += Math.max(f, a + b * P + c * Dn);
      for (const [r, n] of plan) { r.filled += n; if (r.filled === r.prompt && r.made < r.out) { r.made++; r.times.push(t); } }
      if (policy === 'request') { if (batch.every(r => r.made >= r.out)) batch = []; }
      else batch = batch.filter(r => r.made < r.out);
    }
    return reqs;
  }
  const pctile = (xs, q) => { const s = xs.slice().sort((x, y) => x - y), i = (s.length - 1) * q, lo = Math.floor(i), hi = Math.ceil(i); return s[lo] + (s[hi] - s[lo]) * (i - lo); };
  function metrics(reqs) {
    const ttft = reqs.map(r => r.times[0] - r.arrive), gaps = [];
    reqs.forEach(r => { for (let i = 1; i < r.times.length; i++) gaps.push(r.times[i] - r.times[i - 1]); });
    const span = Math.max(...reqs.map(r => r.times[r.times.length - 1])) - Math.min(...reqs.map(r => r.arrive));
    return { ttft_mean: ttft.reduce((p, v) => p + v, 0) / ttft.length, ttft_p95: pctile(ttft, 0.95), itl_mean: gaps.reduce((p, v) => p + v, 0) / gaps.length, itl_p99: pctile(gaps, 0.99), itl_max: Math.max(...gaps),
      throughput: reqs.reduce((p, r) => p + r.out, 0) / span };
  }
  function workload(seed, n, rate) {
    const g = rng(seed), out = [];
    let t = 0;
    const logn = (med, sig) => Math.exp(Math.log(med) + sig * g.n());
    for (let i = 0; i < n; i++) {
      if (i) t += -Math.log(1 - g.u()) / rate;
      out.push({ rid: i, arrive: t, prompt: Math.round(Math.min(3000, Math.max(16, logn(300, 0.9)))), out: Math.round(Math.min(600, Math.max(4, logn(120, 0.8)))) });
    }
    return out;
  }
  if (typeof window !== 'undefined') window.CH05B_SIM = { serve, metrics };   // for checking against the Python numbers

  // ------------------------------------------------------------------ measured: one iteration on the GPU
  function gpuFig() {
    const el = $('#w-gpu'); if (!el || !D.gpu) return;
    const G = D.gpu, ab = D.cost.abc;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="What to plot" data-seg="what"></div></div>
      <div class="split"><div class="scroll" id="gpu-chart"></div><div class="readout" id="gpu-out"></div></div>`);
    const what = seg(el, 'what', [['dec', 'Decoding: time per step'], ['tput', 'Decoding: tokens per second'], ['pre', 'Prefill'], ['ctx', 'Context length']], draw);
    function draw() {
      const w = what(), o = $('#gpu-out', el);
      let svg;
      if (w === 'dec' || w === 'tput') {
        const g = G.decode.map(r => [r.D, w === 'dec' ? r.ms : r.D / r.ms * 1000]), e = G.decode.map(r => [r.D, w === 'dec' ? r.eager_ms : r.D / r.eager_ms * 1000]);
        const fit = [1, 2, 4, 8, 16, 32, 64, 128].map(d => { const ms = 1000 * Math.max(ab[0], ab[1] + ab[3] * d); return [d, w === 'dec' ? ms : d / ms * 1000]; });
        svg = chart({ W: 660, H: 380, xlog: true, xr: [1, 256], xticks: [1, 2, 4, 8, 16, 32, 64, 128, 256], yr: w === 'dec' ? [0, 10] : [0, 45000], yticks: w === 'dec' ? [0, 2, 4, 6, 8, 10] : [0, 10000, 20000, 30000, 40000],
          yfmt: w === 'dec' ? (v => v + ' ms') : (v => (v / 1000) + 'k'), xlabel: 'sequences decoding together, D (log scale)', ylabel: w === 'dec' ? 'time per decoding step' : 'tokens per second',
          series: [{ pts: e, color: K.grey, width: 2, points: true }, { pts: g, color: K.teal, width: 2.6, points: true }, { pts: fit, color: K.yellow, width: 1.4, dash: '5 4' }],
          aria: 'Decoding step time against batch size' });
        const r1 = G.decode[0], r128 = G.decode.find(r => r.D === 128);
        o.innerHTML = `<div class="big">${fmt(r128.ms / r1.ms, 1)}× <span style="font-size:0.5em;color:var(--muted)">the time, for 128× the tokens</span></div><dl>
          <dt>D = 1</dt><dd>${fmt(r1.ms, 2)} ms per step, ${Math.round(1000 / r1.ms)} tokens/s</dd>
          <dt>D = 128</dt><dd>${fmt(r128.ms, 2)} ms per step, ${Math.round(128000 / r128.ms).toLocaleString('en-US')} tokens/s</dd>
          <dt>Without CUDA graphs</dt><dd>${fmt(r1.eager_ms, 1)} ms at D = 1: Python and kernel launches, not the GPU, set the pace</dd></dl>
          <p>Each step reads every weight once whatever the batch, so extra sequences ride almost free until the arithmetic and the KV reads catch up. That is the throughput–latency trade-off of Section 5.2.2 in numbers: a larger batch raises tokens per second a lot and each sequence’s step time a little.</p>`;
      } else if (w === 'pre') {
        const p = G.prefill.map(r => [r.P, r.P / r.ms * 1000]);
        svg = chart({ W: 660, H: 380, xlog: true, xr: [16, 4096], xticks: [16, 64, 256, 1024, 4096], yr: [0, 110000], yticks: [0, 25000, 50000, 75000, 100000], yfmt: v => (v / 1000) + 'k',
          xlabel: 'prompt tokens prefilled in one iteration, P (log scale)', ylabel: 'prompt tokens per second', series: [{ pts: p, color: K.blue, width: 2.6, points: true }], aria: 'Prefill throughput' });
        const best = G.prefill.reduce((b, r) => (r.P / r.ms > b.P / b.ms ? r : b));
        o.innerHTML = `<div class="big">${Math.round(best.P / best.ms * 1000).toLocaleString('en-US')} <span style="font-size:0.5em;color:var(--muted)">prompt tokens/s at P = ${best.P}</span></div><dl>
          <dt>P = 16</dt><dd>${fmt(G.prefill[0].ms, 2)} ms, about one decoding step</dd>
          <dt>P = 4,096</dt><dd>${fmt(G.prefill.at(-1).ms, 1)} ms; attention’s P² term starts to show</dd></dl>
          <p>Prefill processes all prompt tokens in parallel, so it keeps the GPU’s arithmetic busy: it is <b>compute-bound</b>. A decoding step handles one token per sequence and spends its time reading weights: it is <b>memory-bound</b> (Section 5.1.2). Mixing the two in one iteration is what continuous batching and chunked prefill exploit.</p>`;
      } else {
        const p = G.decode_ctx.map(r => [r.ctx, r.ms]);
        svg = chart({ W: 660, H: 380, xlog: true, xr: [128, 4096], xticks: [128, 256, 512, 1024, 2048, 4096], yr: [0, 10], yticks: [0, 2, 4, 6, 8, 10], yfmt: v => v + ' ms',
          xlabel: 'tokens already in each sequence’s KV cache (log scale)', ylabel: 'time per decoding step, D = 64', series: [{ pts: p, color: K.orange, width: 2.6, points: true }], aria: 'Decode step time against context length' });
        const a = G.decode_ctx[0], b = G.decode_ctx.at(-1);
        o.innerHTML = `<div class="big">${fmt(b.ms / a.ms, 1)}× <span style="font-size:0.5em;color:var(--muted)">from ${a.ctx} to ${b.ctx} tokens of context</span></div>
          <p>Every decoding step reads each sequence’s whole KV cache. With 64 sequences at 4,096 tokens that is ${fmt(64 * 4096 * 12288 / 1e9, 1)} GB per step for this model, as much as ${fmt(64 * 4096 * 12288 / 1e9 / 0.99, 1)}× its weights. Long contexts make the cache, not the weights, the thing that limits batch size and speed: the reason for PagedAttention below and for the cache-shrinking methods of Section 2.3.</p>`;
      }
      $('#gpu-chart', el).innerHTML = svg + legend(w === 'dec' || w === 'tput' ? [{ color: K.teal, label: 'measured, CUDA graph' }, { color: K.grey, label: 'measured, eager PyTorch' }, { color: K.yellow, label: 'fitted cost model' }] : []);
    }
    draw();
  }

  // ------------------------------------------------------------------ explore: the scheduler, request by request
  function schedFig() {
    const el = $('#w-sched'); if (!el || !D.cost) return;
    body(el, `<div class="row">
        <div class="seg" role="group" aria-label="Scheduling policy" data-seg="pol"></div>
        <label for="sc-rate">arrivals per second <input id="sc-rate" type="range" min="2" max="48" step="2" value="16"><output id="sc-rate-out">16</output></label>
        <label for="sc-slots">slots <input id="sc-slots" type="range" min="4" max="128" step="4" value="32"><output id="sc-slots-out">32</output></label>
        <label for="sc-chunk">chunk <input id="sc-chunk" type="range" min="64" max="2048" step="64" value="512"><output id="sc-chunk-out">512</output></label>
      </div>
      <div class="split"><div class="scroll" id="sc-gantt"></div><div class="readout" id="sc-out"></div></div>
      ${legend([{ color: K.grey, label: 'waiting' }, { color: K.blue, label: 'prefilling' }, { color: K.green, label: 'decoding' }])}`);
    const pol = seg(el, 'pol', [['continuous', 'continuous'], ['chunked', 'continuous + chunked prefill'], ['request', 'request-level']], draw);
    const val = id => +$('#' + id, el).value;
    ['sc-rate', 'sc-slots', 'sc-chunk'].forEach(id => { $('#' + id, el).oninput = () => { $('#' + id + '-out', el).textContent = val(id); draw(); }; });
    function draw() {
      const chunkIn = $('#sc-chunk', el), chunkOff = pol() !== 'chunked';
      chunkIn.disabled = chunkOff;
      const chunkLab = chunkIn.closest('label'); if (chunkLab) chunkLab.style.opacity = chunkOff ? '0.4' : '';
      const reqs = serve(workload(2026, 200, val('sc-rate')), pol(), val('sc-slots'), val('sc-chunk'), D.cost.abc);
      const m = metrics(reqs);
      const show = reqs.slice(60, 100), t0 = show[0].arrive, t1 = Math.max(...show.map(r => r.times[r.times.length - 1]));
      const W = 660, H = 30 + show.length * 9, L = 44, R = 10, sx = v => L + (v - t0) / (t1 - t0) * (W - L - R);
      let g = '';
      show.forEach((r, i) => {
        const y = 14 + i * 9, pre0 = r.admit, first = r.times[0], end = r.times[r.times.length - 1];
        g += `<rect x="${sx(r.arrive)}" y="${y}" width="${Math.max(0.5, sx(pre0) - sx(r.arrive))}" height="6" fill="${K.grey}" opacity="0.5"/>`;
        g += `<rect x="${sx(pre0)}" y="${y}" width="${Math.max(0.8, sx(first) - sx(pre0))}" height="6" fill="${K.blue}"/>`;
        g += `<rect x="${sx(first)}" y="${y}" width="${Math.max(0.5, sx(end) - sx(first))}" height="6" fill="${K.green}" opacity="0.85"/>`;
      });
      const step = (t1 - t0) > 8 ? 2 : (t1 - t0) > 3 ? 1 : 0.5;
      for (let v = 0; v <= t1 - t0; v += step) g += `<line x1="${sx(t0 + v)}" x2="${sx(t0 + v)}" y1="8" y2="${H - 18}" stroke="#1d2029"/><text x="${sx(t0 + v)}" y="${H - 4}" text-anchor="middle">${fmt(v, step < 1 ? 1 : 0)} s</text>`;
      g += `<text x="6" y="${14 + show.length * 4.5}" transform="rotate(-90 12 ${14 + show.length * 4.5})" text-anchor="middle">requests 61–100</text>`;
      $('#sc-gantt', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Timeline of 40 requests">${g}</svg>`;
      $('#sc-out', el).innerHTML = `<div class="big">${fmt(1000 * m.ttft_mean, 0)} ms <span style="font-size:0.5em;color:var(--muted)">mean time to first token</span></div><dl>
        <dt>TTFT, 95th percentile</dt><dd>${fmt(1000 * m.ttft_p95, 0)} ms</dd>
        <dt>Inter-token latency, 99th pct.</dt><dd>${fmt(1000 * m.itl_p99, 1)} ms</dd>
        <dt>Longest gap between tokens</dt><dd>${fmt(1000 * m.itl_max, 1)} ms</dd>
        <dt>Throughput</dt><dd>${Math.round(m.throughput).toLocaleString('en-US')} output tokens/s</dd></dl>
        <p>200 requests, simulated in this page with the cost model fitted to the GPU timings above. ${pol() === 'request' ? 'Request-level: new arrivals wait for the whole batch, and finished sequences hold their slots.' : pol() === 'chunked' ? 'Chunked: at most the chunk size of prompt tokens per iteration, so no decoding step waits behind a long prompt.' : 'Continuous: the batch is re-formed every iteration; a long prompt is prefilled in one iteration and stalls the decoders for its duration.'}</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ measured: the policies against the arrival rate
  function sweepFig() {
    const el = $('#w-sweep'); if (!el || !D.sched) return;
    const S = D.sched;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Metric" data-seg="m"></div></div><div class="single"><div class="scroll"></div></div>
      ${legend([{ color: K.grey, label: 'request-level' }, { color: K.green, label: 'continuous' }, { color: K.blue, label: 'continuous + chunked prefill (512)' }])}
      <p class="src">Simulated with the fitted GPU cost model, ${S.max_seqs} slots; each point is the mean of 10 random workloads of 300 requests. Standard errors are under 3% of each value and are not drawn. Log: <code>data/ch05b-numbers-2026-11-29.txt</code>.</p>`);
    const m = seg(el, 'm', [['ttft_mean', 'Time to first token'], ['itl_max', 'Longest gap between tokens'], ['itl_p99', 'Inter-token latency, p99'], ['throughput', 'Throughput']], draw);
    function draw() {
      const k = m(), pols = [['request', K.grey], ['continuous', K.green], ['chunked', K.blue]];
      const ys = pols.flatMap(([p]) => S.mean[p][k]), top = Math.max(...ys);
      const scale = k === 'throughput' ? 1 : 1000, unit = k === 'throughput' ? ' tok/s' : ' ms';
      const logY = k === 'ttft_mean';
      const tf = v => (logY ? Math.log10(v * 1000) : v * scale);
      const yr = logY ? [0, 4] : [0, Math.ceil(top * scale / (k === 'throughput' ? 1000 : 10)) * (k === 'throughput' ? 1000 : 10)];
      const yt = logY ? [0, 1, 2, 3, 4] : Array.from({ length: 5 }, (_, i) => yr[1] * i / 4);
      $('.scroll', el).innerHTML = chart({ W: 900, H: 360, L: 92, xr: [0, 50], xticks: S.rates, yr, yticks: yt, yfmt: logY ? (v => (10 ** v >= 1000 ? (10 ** v / 1000) + ' s' : 10 ** v + ' ms')) : (v => (k === 'throughput' ? (v / 1000) + 'k' : v + unit)),
        xlabel: 'arrivals per second', ylabel: logY ? 'mean time to first token (log)' : k === 'throughput' ? 'output tokens per second' : k === 'itl_max' ? 'longest gap' : 'p99 gap',
        series: pols.map(([p, c]) => ({ pts: S.rates.map((r, i) => [r, tf(S.mean[p][k][i])]), color: c, width: 2.4, points: true })), aria: 'Scheduling policies against arrival rate' });
    }
    draw();
  }

  // ------------------------------------------------------------------ explore: how much reserved KV memory holds real tokens
  function pagedFig() {
    const el = $('#w-paged'); if (!el || !D.paged) return;
    const Pp = D.paged.prompt, O = D.paged.out;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Allocation" data-seg="al"></div>
      <label for="pg-b">block size <input id="pg-b" type="range" min="0" max="8" step="1" value="4"><output id="pg-b-out">16</output></label></div>
      <div class="split"><div class="scroll" id="pg-bars"></div><div class="readout" id="pg-out"></div></div>
      ${legend([{ color: K.orange, label: 'slots holding real keys and values' }, { color: K.grey, label: 'held but empty' }])}`);
    const al = seg(el, 'al', [['paged', 'paged blocks'], ['max_new', 'reserve prompt + 512'], ['pow2', 'reserve next power of 2'], ['max', 'reserve 2,048']], draw);
    const bsz = () => 2 ** +$('#pg-b', el).value;
    $('#pg-b', el).oninput = () => { $('#pg-b-out', el).textContent = bsz(); draw(); };
    const held = (p, u, mode, B) => (mode === 'max' ? 2048 : mode === 'max_new' ? p + 512 : mode === 'pow2' ? 2 ** Math.ceil(Math.log2(p + 512)) : B * Math.ceil(u / B));
    function draw() {
      const mode = al(), B = bsz(), bIn = $('#pg-b', el), bOff = mode !== 'paged';
      bIn.disabled = bOff;
      const bLab = bIn.closest('label'); if (bLab) bLab.style.opacity = bOff ? '0.4' : '';
      let used = 0, hold = 0;
      Pp.forEach((p, i) => { for (let s = 1; s <= O[i]; s++) { used += p + s; hold += held(p, p + s, mode, B); } });
      const W = 660, rows = 14, H = 26 + rows * 22, sx = v => 70 + v / 2048 * (W - 90);
      let g = '';
      for (let i = 0; i < rows; i++) {
        const p = Pp[i], u = p + Math.ceil(O[i] / 2), h = held(p, u, mode, B), y = 10 + i * 22;
        g += `<rect x="${sx(0)}" y="${y}" width="${sx(h) - sx(0)}" height="14" fill="${K.grey}" opacity="0.35"/><rect x="${sx(0)}" y="${y}" width="${sx(u) - sx(0)}" height="14" fill="${K.orange}" opacity="0.8"/>`;
        g += `<text x="62" y="${y + 11}" text-anchor="end">seq ${i + 1}</text>`;
      }
      for (const v of [0, 512, 1024, 1536, 2048]) g += `<text x="${sx(v)}" y="${H - 2}" text-anchor="middle">${v}</text>`;
      $('#pg-bars', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="KV memory held per sequence">${g}</svg>`;
      const U = D.paged.util;
      $('#pg-out', el).innerHTML = `<div class="big">${pct(used / hold)} <span style="font-size:0.5em;color:var(--muted)">of the held memory is used</span></div><dl>
        <dt>Sequences that fit</dt><dd>${pct(used / hold)} of the number that memory holding only real tokens would allow</dd>
        <dt>Measured, 1,000 requests</dt><dd>reserve 2,048: ${pct(U.max)} · next power of 2: ${pct(U.pow2)} · prompt + 512: ${pct(U.max_new)} · paged, 16: ${pct(U.paged16)}</dd></dl>
        <p>Bars: 14 sequences halfway through their output. ${mode === 'paged' ? `Paged: the only waste is the unfilled part of each sequence’s last block, under ${B} slots.` : 'Reserving ahead: the empty part is kept for tokens that may never be generated, and the reservation must also be contiguous.'} Averaged over every decoding step of 200 requests (prompts median 300, outputs median 120).</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ explore: KV memory calculator (Section 5.2.4)
  function kvCalc() {
    const el = $('#w-kvcalc'); if (!el || !D.memory) return;
    const M = D.memory, names = Object.keys(M);
    body(el, `<div class="row">
        <div class="seg" role="group" aria-label="Model" data-seg="model"></div>
        <div class="seg" role="group" aria-label="GPU memory" data-seg="mem"></div></div>
      <div class="row">
        <div class="seg" role="group" aria-label="Weight precision" data-seg="wb"></div>
        <div class="seg" role="group" aria-label="KV cache precision" data-seg="kb"></div>
        <label for="kc-ctx">tokens per sequence <input id="kc-ctx" type="range" min="9" max="17" step="1" value="12"><output id="kc-ctx-out">4,096</output></label></div>
      <div class="split"><div class="scroll" id="kc-bar"></div><div class="readout" id="kc-out"></div></div>`);
    const model = seg(el, 'model', names.map(n => [n, n]), draw);
    const mem = seg(el, 'mem', [['80', '80 GB'], ['24', '24 GB'], ['16', '16 GB'], ['160', '2 × 80 GB']], draw);
    const wb = seg(el, 'wb', [['16', 'weights 16-bit'], ['8', '8-bit'], ['4', '4-bit']], draw);
    const kb = seg(el, 'kb', [['16', 'KV 16-bit'], ['8', 'KV 8-bit'], ['4', 'KV 4-bit']], draw);
    const ctx = () => 2 ** +$('#kc-ctx', el).value;
    $('#kc-ctx', el).oninput = () => { $('#kc-ctx-out', el).textContent = ctx().toLocaleString('en-US'); draw(); };
    function draw() {
      const m = M[model()], G = +mem() * 1e9, wB = m.params_b * 1e9 * (+wb()) / 8, perTok = 2 * m.L * m.kvh * m.dh * (+kb()) / 8;
      const reserve = 0.1 * G, free = G - wB - reserve, seqs = free > 0 ? Math.floor(free / (perTok * ctx())) : 0;
      const W = 660, H = 80, sx = v => 10 + v / G * (W - 20);
      const used = Math.max(0, Math.min(free, seqs * perTok * ctx()));
      $('#kc-bar', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="GPU memory split">
        <rect x="${sx(0)}" y="14" width="${Math.min(W - 20, sx(wB) - sx(0))}" height="30" fill="${K.teal}" opacity="0.8"/>
        <rect x="${sx(wB)}" y="14" width="${Math.max(0, sx(wB + used) - sx(wB))}" height="30" fill="${K.orange}" opacity="0.8"/>
        <rect x="${sx(G - reserve)}" y="14" width="${sx(G) - sx(G - reserve)}" height="30" fill="${K.grey}" opacity="0.4"/>
        <text x="${sx(0)}" y="62">weights ${fmt(wB / 1e9, 1)} GB</text><text x="${W - 10}" y="62" text-anchor="end">KV cache ${fmt(used / 1e9, 1)} GB · 10% kept for activations</text></svg>`;
      $('#kc-out', el).innerHTML = free <= 0 ? `<div class="big">does not fit</div><p>The weights alone (${fmt(wB / 1e9, 1)} GB) take more than 90% of the memory. Use a smaller precision, more GPUs, or a smaller model.</p>` :
        `<div class="big">${seqs.toLocaleString('en-US')} <span style="font-size:0.5em;color:var(--muted)">sequences of ${ctx().toLocaleString('en-US')} tokens</span></div><dl>
        <dt>KV cache per token</dt><dd>2 × ${m.L} layers × ${m.kvh} KV heads × ${m.dh} × ${+kb() / 8} bytes = ${fmt(perTok / 1024, 1)} KiB</dd>
        <dt>Per sequence</dt><dd>${fmt(perTok * ctx() / 1e9, 2)} GB</dd></dl>
        <p>Halving the bytes of the weights frees memory once; halving the bytes of the KV cache doubles the number of sequences that fit, and so the batch size. This is the memory side of the memory–compute–accuracy triangle; the accuracy side is the error the lower precision adds, which this calculator does not model.</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ measured: best-of-n, voting and the verifier
  function bestFig() {
    const el = $('#w-bestofn'); if (!el || !D.scaling) return;
    const S = D.scaling, R = D.refine;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="View" data-seg="v"></div></div><div class="split"><div class="scroll" id="bo-chart"></div><div class="readout" id="bo-out"></div></div>`);
    const v = seg(el, 'v', [['rules', 'Selection rules'], ['budget', 'Token budget'], ['refine', 'Self-refinement']], draw);
    const ns = Array.from({ length: S.K }, (_, i) => i + 1);
    function draw() {
      const w = v(), o = $('#bo-out', el);
      if (w === 'rules') {
        const C2 = [['oracle', 'any of n right (an oracle verifier)', K.grey, '5 4'], ['wvote', 'vote weighted by the reward model', K.gold, '3 3'], ['rm', 'best-of-n by the reward model', K.gold, null], ['vote', 'majority vote', K.green, null], ['logp', 'best-of-n by the model’s own log-probability', K.teal, null]];
        $('#bo-chart', el).innerHTML = chart({ W: 660, H: 380, xlog: true, xr: [1, 16], xticks: [1, 2, 4, 8, 16], yr: [0, 0.8], yticks: [0, 0.2, 0.4, 0.6, 0.8], yfmt: pct0,
          xlabel: 'solutions sampled per problem, n (log scale)', ylabel: 'problems answered correctly',
          series: C2.map(([k, , c, d]) => ({ pts: ns.map(n => [n, S.curve[k][n - 1]]), color: c, width: 2.4, dash: d, points: true })), aria: 'Accuracy against number of samples' }) +
          legend(C2.map(c => ({ color: c[2], label: c[1] })));
        const a = S.at16, se = S.se;
        o.innerHTML = `<div class="big">${pct(a.rm)} <span style="font-size:0.5em;color:var(--muted)">best-of-16 by the reward model</span></div><dl>
          <dt>One sample</dt><dd>${pct(S.curve.rm[0])} ± ${(100 * se.rm[0]).toFixed(1)}</dd>
          <dt>Majority vote of 16</dt><dd>${pct(a.vote)} ± ${(100 * se.vote[15]).toFixed(1)}</dd>
          <dt>Reward model − vote</dt><dd>${(100 * S.paired16.rm_vote[0]).toFixed(1)} ± ${(100 * S.paired16.rm_vote[1]).toFixed(1)} points, paired</dd>
          <dt>Some sample right</dt><dd>${pct(a.oracle)}: the ceiling for any verifier</dd>
          <dt>Own log-probability</dt><dd>${pct(a.logp)}</dd></dl>
          <p>${S.n} GSM8K problems, ${S.K} solutions each. Accuracy at each n is averaged over random subsets of the 16. ± is one standard error over problems.</p>`;
      } else if (w === 'budget') {
        $('#bo-chart', el).innerHTML = chart({ W: 660, H: 380, xr: [0, S.budgets.at(-1)], xticks: [0].concat(S.budgets.filter((_, i) => i % 2 === 1)), yr: [0, 0.5], yticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5], yfmt: pct0,
          xlabel: 'token budget: solutions longer than this are cut off', ylabel: 'one sample answered correctly',
          series: [{ pts: S.budgets.map((b, i) => [b, S.budget_acc[i]]), color: K.yellow, width: 2.6, points: true }], aria: 'Accuracy against token budget' });
        o.innerHTML = `<div class="big">${S.median_len} <span style="font-size:0.5em;color:var(--muted)">tokens: the median solution</span></div>
          <p>Computed from the same samples: a solution counts only if it was complete within the budget. This model needs room to think; cutting the budget below the length of its typical solution removes the answer altogether. ${pct(S.capped)} of the samples reached the ${S.budgets.at(-1)}-token limit of the run.</p>`;
      } else {
        $('#bo-chart', el).innerHTML = chart({ W: 660, H: 380, xr: [-0.3, 2.3], xticks: [0, 1, 2], xfmt: v => 'round ' + v, yr: [0, 0.8], yticks: [0, 0.2, 0.4, 0.6, 0.8], yfmt: pct0,
          xlabel: 'rounds of critique and refinement by the same model', ylabel: 'problems answered correctly (greedy)',
          series: [{ pts: R.acc.map((a, i) => [i, a]), color: K.green, width: 2.6, points: true }], hlines: [{ y: S.at16.rm, label: `best-of-16 with the reward model: ${pct(S.at16.rm)}`, color: K.gold, left: true }], aria: 'Self-refinement' });
        o.innerHTML = `<div class="big">${(100 * R.diff[0]).toFixed(1)} ± ${(100 * R.diff[1]).toFixed(1)} <span style="font-size:0.5em;color:var(--muted)">points after two rounds</span></div><dl>
          <dt>Accuracy by round</dt><dd>${R.acc.map(pct).join(' → ')}</dd>
          <dt>Wrong → right</dt><dd>${R.w2r} problems</dd><dt>Right → wrong</dt><dd>${R.r2w} problems</dd></dl>
          <p>The model is shown its own solution and asked to check it and write a corrected one, (5.40) with the same LLM as critic. It fixed ${R.w2r} answers and broke ${R.r2w}; the net change is within the noise (± is a paired standard error). Without a verifier that knows more than the generator, the loop has little to steer by. The gold line is parallel scaling for comparison: 16 sampled solutions, a reward model choosing (more compute than three greedy passes).</p>`;
      }
    }
    draw();
  }

  // ------------------------------------------------------------------ explore: the toy step-level search
  function toyFig() {
    const el = $('#w-toy'); if (!el) return;
    body(el, `<div class="row">
      <label for="ty-p">error rate per step p <input id="ty-p" type="range" min="0.02" max="0.6" step="0.02" value="0.3"><output id="ty-p-out">0.30</output></label>
      <label for="ty-k">steps <input id="ty-k" type="range" min="2" max="20" step="1" value="6"><output id="ty-k-out">6</output></label></div>
      <div class="split"><div class="scroll" id="ty-chart"></div><div class="readout" id="ty-out"></div></div>
      ${legend([{ color: K.gold, label: 'step-level search, n proposals per step' }, { color: K.green, label: 'best-of-n whole solutions, checked' }, { color: K.grey, label: 'one solution' }])}`);
    const pv = () => +$('#ty-p', el).value, kv = () => +$('#ty-k', el).value;
    $('#ty-p', el).oninput = () => { $('#ty-p-out', el).textContent = pv().toFixed(2); draw(); };
    $('#ty-k', el).oninput = () => { $('#ty-k-out', el).textContent = kv(); draw(); };
    function draw() {
      const p = pv(), k = kv(), ns = Array.from({ length: 16 }, (_, i) => i + 1);
      const one = (1 - p) ** k, bon = n => 1 - (1 - one) ** n, st = n => (1 - p ** n) ** k;
      $('#ty-chart', el).innerHTML = chart({ W: 660, H: 360, xr: [1, 16], xticks: [1, 2, 4, 8, 12, 16], yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: pct0,
        xlabel: 'n: proposals per step, or whole solutions (the same number of steps written)', ylabel: 'problems solved',
        series: [{ pts: ns.map(n => [n, one]), color: K.grey, width: 1.6 }, { pts: ns.map(n => [n, bon(n)]), color: K.green, width: 2.4, points: true }, { pts: ns.map(n => [n, st(n)]), color: K.gold, width: 2.4, points: true }], aria: 'Toy search success rates' });
      $('#ty-out', el).innerHTML = `<div class="big">${pct(st(4))} <span style="font-size:0.5em;color:var(--muted)">step-level search, n = 4</span></div><dl>
        <dt>One solution, every step right</dt><dd>(1 − p)<sup>${k}</sup> = ${pct(one)}</dd>
        <dt>Best of 4 whole solutions</dt><dd>1 − (1 − ${one.toFixed(3)})<sup>4</sup> = ${pct(bon(4))}</dd>
        <dt>Step search, 4 per step</dt><dd>(1 − p<sup>4</sup>)<sup>${k}</sup> = ${pct(st(4))}</dd></dl>
        <p>A whole solution survives only if all ${k} steps are right at once; step-level search needs one right proposal per step, and a verifier that can tell. Closed forms, checked by simulation in <code>code/ch05b_examples.py</code>.</p>`;
    }
    draw();
  }

  function all() { gpuFig(); schedFig(); sweepFig(); pagedFig(); kvCalc(); bestFig(); toyFig(); }
  try { all(); } catch (e) { console.error('[ch05b widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
