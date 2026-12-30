/* Xiao & Zhu, Section 5.1 — interactive and measured figures. Data: window.CH05A (assets/ch05a-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH05A || {};
  const E = D.exact || {}, G = D.gpt2 || {}, S = D.spec || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const esc = t => String(t).replace(/&/g, '&amp;').replace(/</g, '&lt;');
  const clean = w => w.replace(/^ /, '');
  const minus = v => String(v).replace('-', '−');
  function seg(el, name, options, onchange, first) {
    let cur = first ?? options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    const paint = () => { box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join(''); box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; paint(); onchange(); }; }); };
    paint();
    return () => cur;
  }
  const softmax = u => { const m = Math.max(...u), e = u.map(v => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0); return e.map(v => v / z); };

  // ------------------------------------------------------------------ prefilling against decoding (Section 5.1.2)
  function timing() {
    const el = $('#w-timing'), T = G.timing; if (!el || !T) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="View" data-seg="view"></div></div>
      <div class="split"><div class="scroll" id="tm-chart"></div><div class="readout" id="tm-out"></div></div>`);
    const view = seg(el, 'view', [['len', 'Time per call against prompt length'], ['batch', 'Decoding throughput against batch size']], () => draw());
    function draw() {
      if (view() === 'len') {
        const R = T.rows, ms = k => R.map(r => [r.m, 1000 * r[k]]);
        $('#tm-chart', el).innerHTML = chart({ W: 660, H: 400, xlog: true, xr: [16, 1024], xticks: [16, 32, 64, 128, 256, 512, 1000], yr: [0, 400], yticks: [0, 100, 200, 300, 400],
          xlabel: 'tokens in the prompt (log scale)', ylabel: 'milliseconds', aria: 'Prefill time and per-token decode time against prompt length',
          series: [{ pts: ms('prefill_s'), color: K.blue, points: true, width: 2.4, label: 'prefill the prompt', labelAt: [512, 1000 * R[5].prefill_s], dy: -14 },
            { pts: ms('nocache_s'), color: K.red, points: true, width: 1.6, dash: '5 4', label: 'one token, no cache', labelAt: [1000, 1000 * R[6].nocache_s], dy: 22 },
            { pts: ms('decode_s'), color: K.green, points: true, width: 2.4, label: 'one token, with cache', labelAt: [1000, 1000 * R[6].decode_s], dy: -12 }] }) +
          legend([{ color: K.blue, label: 'prefilling the whole prompt (one call)' }, { color: K.green, label: 'decoding one token with the KV cache' }, { color: K.red, label: 'decoding one token by rerunning everything' }]);
        $('#tm-out', el).innerHTML = `<div class="tablewrap"><table class="data"><thead><tr><th>prompt</th><th>prefill</th><th>tokens/s</th><th>decode</th></tr></thead><tbody>${
          R.map(r => `<tr><td>${r.m}</td><td>${(1000 * r.prefill_s).toFixed(0)} ms</td><td>${Math.round(r.m / r.prefill_s).toLocaleString('en-US')}</td><td>${(1000 * r.decode_s).toFixed(1)} ms</td></tr>`).join('')}</tbody></table></div>
          <p>Prefill time grows with the prompt, but less than in proportion at first, so tokens per second climb with prompt length. Decode time per token barely moves across 16–1,000 tokens: consistent with reading the 124M weights dominating over cache attention here. Without the cache, one decoded token costs about as much as a whole prefill.</p>`;
      } else {
        const B = T.batch;
        $('#tm-chart', el).innerHTML = chart({ W: 660, H: 400, xlog: true, xr: [1, 32], xticks: [1, 2, 4, 8, 16, 32], yr: [0, 600], yticks: [0, 100, 200, 300, 400, 500, 600],
          xlabel: 'sequences decoded together (log scale)', ylabel: 'tokens per second', aria: 'Decoding throughput against batch size',
          series: [{ pts: B.map(b => [b.B, b.tps]), color: K.green, points: true, width: 2.4 }] }) + legend([{ color: K.green, label: 'decoding throughput, context 128 tokens' }]);
        $('#tm-out', el).innerHTML = `<div class="tablewrap"><table class="data"><thead><tr><th>batch</th><th>ms per step</th><th>tokens/s</th></tr></thead><tbody>${
          B.map(b => `<tr><td>${b.B}</td><td>${(1000 * b.step_s).toFixed(1)}</td><td>${Math.round(b.tps)}</td></tr>`).join('')}</tbody></table></div>
          <p>Up to 16 sequences, step time grows much more slowly than batch size, consistent with amortising the weight reads across the batch. At 32 sequences the step time roughly doubles, where arithmetic appears to become the limit. A GPU typically reaches that knee at a much larger batch.</p>`;
      }
    }
    draw();
  }

  // ------------------------------------------------------------------ one sampling step (Section 5.1.3.3)
  function sampler() {
    const el = $('#w-sampler'); if (!el || !E.fig55) return;
    const DIST = {
      book: { words: E.fig55.words, u: E.fig55.p.map(Math.log), note: 'Fig. 5.5’s five candidates after “is”. Logits are taken as log Pr, so <i>β</i> = 1 returns the book’s numbers.' },
      gpt2: G.temp ? { words: G.temp.words.map(clean), u: G.temp.logits, note: 'GPT-2 small’s twelve most likely next tokens after “The cat sat on the”, treated here as the whole vocabulary. Together they hold 44% of GPT-2’s probability; the rest is spread over 50,245 other tokens.' } : null,
    };
    body(el, `
      <div class="row ctl"><div class="seg" role="group" aria-label="Distribution" data-seg="dist"></div><div class="seg" role="group" aria-label="Method" data-seg="method"></div></div>
      <div class="row ctl" style="margin-top:12px">
        <label for="sp-k">k <input id="sp-k" type="range" min="1" max="12" step="1" value="3"><output id="sp-k-out">3</output></label>
        <label for="sp-p">p <input id="sp-p" type="range" min="0.05" max="1" step="0.01" value="0.6"><output id="sp-p-out">0.60</output></label>
        <label for="sp-b">β <input id="sp-b" type="range" min="0" max="100" step="1" value="65"><output id="sp-b-out">1.00</output></label>
      </div>
      <div class="row ctl" style="margin-top:12px"><div class="seg" role="group" aria-label="Order of temperature and pool" data-seg="order"></div></div>
      <div class="split"><div id="sp-bars"></div><div class="readout" id="sp-out"></div></div>`);
    const dist = seg(el, 'dist', [['book', 'Fig. 5.5 (5 tokens)'], ['gpt2', 'GPT-2, top 12']], () => draw());
    const method = seg(el, 'method', [['topk', 'top-k'], ['topp', 'top-p'], ['all', 'no pool'], ['greedy', 'greedy']], () => draw());
    const order = seg(el, 'order', [['engine', 'temperature, then pool (engines)'], ['book', 'pool, then temperature (book, 5.32)']], () => draw());
    const beta = () => Math.pow(10, -1.3 + 2 * (+$('#sp-b', el).value) / 100);
    function draw() {
      const Dd = DIST[dist()] || DIST.book, n = Dd.words.length, b = beta(), meth = method();
      const kIn = $('#sp-k', el); kIn.max = String(n); const k = Math.min(n, +kIn.value), pIn = $('#sp-p', el), p = +pIn.value, bIn = $('#sp-b', el);
      const setOff = (ctrl, off) => { ctrl.disabled = off; const lab = ctrl.closest('label'); if (lab) lab.style.opacity = off ? '0.4' : ''; };
      setOff(kIn, meth !== 'topk');
      setOff(pIn, meth !== 'topp');
      setOff(bIn, meth === 'greedy');
      const ordBox = $('[data-seg="order"]', el), ordOff = meth !== 'topp';
      if (ordBox) { ordBox.style.opacity = ordOff ? '0.4' : ''; ordBox.querySelectorAll('button').forEach(btn => { btn.disabled = ordOff; }); }
      $('#sp-k-out', el).textContent = k; $('#sp-p-out', el).textContent = p.toFixed(2); $('#sp-b-out', el).textContent = b < 0.1 ? b.toFixed(3) : b.toFixed(2);
      const base = softmax(Dd.u), hot = softmax(Dd.u.map(v => v / b));
      const ranker = order() === 'engine' ? hot : base;                      // the distribution the pool is cut from
      const idx = ranker.map((v, i) => i).sort((a, c) => ranker[c] - ranker[a]);
      let pool;
      if (meth === 'greedy') pool = [idx[0]];
      else if (meth === 'topk') pool = idx.slice(0, k);
      else if (meth === 'topp') { pool = []; let c = 0; for (const i of idx) { pool.push(i); c += ranker[i]; if (c >= p - 1e-12) break; } }
      else pool = idx.slice();
      const inPool = new Set(pool);
      let fin;
      if (meth === 'greedy') fin = base.map((v, i) => (i === pool[0] ? 1 : 0));
      else { const z = pool.reduce((a, i) => a + hot[i], 0); fin = hot.map((v, i) => (inPool.has(i) ? v / z : 0)); }
      const H = -fin.reduce((a, v) => a + (v > 0 ? v * Math.log(v) : 0), 0);
      const scale = Math.max(...fin, ...base);
      $('#sp-bars', el).innerHTML = `<div class="bars">${Dd.words.map((w, i) => `<div class="b"><span${inPool.has(i) ? '' : ` style="color:${K.red}"`}>${esc(w)}</span><span style="position:relative"><i style="width:${(100 * fin[i] / scale).toFixed(1)}%;background:${inPool.has(i) ? K.teal : K.red}"></i><b style="position:absolute;top:0;bottom:0;left:0;width:${(100 * base[i] / scale).toFixed(1)}%;border:1px solid ${K.grey};border-radius:3px"></b></span><span>${fin[i].toFixed(3)}</span></div>`).join('')}</div>
        <p class="src">Teal: the distribution the token is drawn from. Grey outline: the model’s own probability at <i>β</i> = 1. A red word is outside the pool and cannot be drawn.</p>`;
      const isBook = dist() === 'book' && meth === 'topk' && k === 3 && Math.abs(b - 1) < 0.02;
      const isBookP = dist() === 'book' && meth === 'topp' && Math.abs(p - 0.6) < 0.005 && Math.abs(b - 1) < 0.02;
      $('#sp-out', el).innerHTML = `<div class="big">${pool.length} <span style="font-size:0.5em;color:var(--muted)">token${pool.length > 1 ? 's' : ''} in the pool</span></div><dl>
        <dt>Most likely pick</dt><dd>${esc(Dd.words[fin.indexOf(Math.max(...fin))])}, ${Math.max(...fin).toFixed(3)}</dd>
        <dt>Entropy of the draw</dt><dd>${H.toFixed(2)} nats (uniform over ${n}: ${Math.log(n).toFixed(2)})</dd>
        <dt>Temperature β</dt><dd>${b.toFixed(3)}${meth === 'greedy' ? ' (ignored for greedy)' : ''}</dd></dl>
        <p>${Dd.note}</p>
        ${isBook ? '<p>This is Fig. 5.5(c): the book prints .39, .36, .25 for these three.</p>' : ''}${isBookP ? '<p>This is Fig. 5.5(d): the book prints .51 and .49.</p>' : ''}
        ${meth === 'topp' && order() === 'book' && b < 0.9 ? '<p>With the pool cut first, a low temperature cannot shrink the pool; it only sharpens the draw inside it. Switch the order to see the engines’ version.</p>' : ''}`;
    }
    ['#sp-k', '#sp-p', '#sp-b'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ Fig. 5.6 from GPT-2 logits
  function fig56() {
    const el = $('#w-fig56'), T = G.temp; if (!el || !T) return;
    const words = T.words.slice(0, 7).map(clean);
    const svg = (p, title) => {
      const W = 300, H = 230, L = 34, B = 62, bw = 28, gap = (W - L - 10) / 7, top = 12;
      let g = `<line x1="${L}" x2="${W - 6}" y1="${H - B}" y2="${H - B}" stroke="#888"/>`;
      for (const v of [0, 0.5, 1]) g += `<text x="${L - 6}" y="${H - B - v * (H - B - top) + 4}" text-anchor="end">${v}</text><line x1="${L}" x2="${W - 6}" y1="${H - B - v * (H - B - top)}" y2="${H - B - v * (H - B - top)}" stroke="#1d2029"/>`;
      p.forEach((v, i) => {
        const x = L + 6 + i * gap, h = v * (H - B - top);
        g += `<rect x="${x}" y="${H - B - h}" width="${bw}" height="${Math.max(h, 0.5)}" fill="${K.teal}" fill-opacity="0.45" stroke="${K.teal}"/>`;
        g += `<text transform="translate(${x + bw / 2 + 4} ${H - B + 10}) rotate(55)" text-anchor="start">${esc(words[i])}</text>`;
        if (v > 0.015) g += `<text x="${x + bw / 2}" y="${H - B - h - 5}" text-anchor="middle" style="fill:${K.teal}">${v.toFixed(2).replace(/^0/, '')}</text>`;
      });
      return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}" style="width:100%;height:auto;display:block">${g}</svg>`;
    };
    const cell = b => { const x = T.beta[b]; return `<div class="sb">${svg(x.pool7, 'β = ' + b)}<p class="cap">(${b === '0.1' ? 'a' : b === '0.8' ? 'b' : 'c'}) <i>β</i> = ${b}<br>whole vocabulary: entropy ${x.entropy_full.toFixed(2)} nats, ${x.nucleus90.toLocaleString('en-US')} token${x.nucleus90 > 1 ? 's' : ''} to reach 90%</p></div>`; };
    body(el, `<div class="sbars">${['0.1', '0.8', '2.0'].map(cell).join('')}</div>
      <p class="src">GPT-2 small, prompt “The cat sat on the”. The pool is the model’s seven most likely next tokens; each panel is (5.32) over that pool. At <i>β</i> = 1 the seven have probabilities ${T.p_full.slice(0, 7).map(v => v.toFixed(3)).join(', ')} in the full distribution. Log: <code>data/ch05a-gpt2-2026-11-29.txt</code>.</p>`);
  }

  // ------------------------------------------------------------------ five decoding rules (Section 5.1.3.4)
  function decode() {
    const el = $('#w-decode'), Dd = G.decode; if (!el || !Dd) return;
    const R = Dd.rules, names = Object.keys(R).filter(n => R[n].logp_tok !== undefined), col = { greedy: K.blue, 'beam K=4': K.lav, 'top-k 40': K.gold, 'top-p 0.9': K.orange, 'greedy + penalty 1.3': K.green };
    const label = n => n.replace('K=4', 'K = 4').replace('top-k 40', 'top-k, k = 40').replace('top-p 0.9', 'top-p, p = 0.9').replace('penalty 1.3', 'repetition penalty 1.3');
    const ser = names.map(n => ({ pts: [[100 * R[n].rep4, R[n].logp_tok]], color: col[n], points: true, width: 0, label: label(n), labelAt: [100 * R[n].rep4, R[n].logp_tok], anchor: R[n].rep4 > 0.1 ? 'middle' : 'start', dx: R[n].rep4 > 0.1 ? 0 : 10, dy: R[n].rep4 > 0.1 ? -18 : 4 }));
    // error bars as short line series (±1 s.e. in each direction)
    names.forEach(n => {
      const x = 100 * R[n].rep4, y = R[n].logp_tok, sx = 100 * R[n].rep4_se, sy = R[n].logp_se;
      ser.push({ pts: [[x - sx, y], [x + sx, y]], color: col[n], width: 1.4 }, { pts: [[x, y - sy], [x, y + sy]], color: col[n], width: 1.4 });
    });
    body(el, `<div class="single"><div class="scroll">${chart({ W: 900, H: 380, xr: [-2, 52], xticks: [0, 10, 20, 30, 40, 50], yr: [-3.4, -0.4], yticks: [-3, -2.5, -2, -1.5, -1, -0.5], yfmt: minus,
        xlabel: 'repeated 4-grams in the 40 new tokens (%)', ylabel: 'mean log Pr per token (GPT-2’s own)', aria: 'Log-probability against repetition for five decoding rules', series: ser })}</div></div>
      <div class="tablewrap" style="margin-top:12px"><table class="data"><thead><tr><th>Rule</th><th>log Pr per token</th><th>repeated 4-grams</th></tr></thead><tbody>${
        names.map(n => `<tr><td style="color:${col[n]}">${label(n)}</td><td>${minus(R[n].logp_tok.toFixed(2))} ± ${R[n].logp_se.toFixed(2)}</td><td>${(100 * R[n].rep4).toFixed(1)}% ± ${(100 * R[n].rep4_se).toFixed(1)}</td></tr>`).join('')}</tbody></table></div>
      <p class="samples">${names.map(n => `<b style="color:${col[n]}">${label(n)}:</b> The history of the city begins${esc(R[n].samples[0]).replace(/\n/g, ' ')}`).join('<br>')}</p>
      <p class="src">GPT-2 small, ${Dd.prompts} prompts × ${Dd.N} new tokens each, Hugging Face <code>generate</code>; sampled rules seeded per prompt. Mean ± standard error over prompts. The log-probability is the model’s own score of what it generated. Log: <code>data/ch05a-gpt2-2026-11-29.txt</code>.</p>`);
  }

  // ------------------------------------------------------------------ speculative decoding (Section 5.1.3.5)
  function spec() {
    const el = $('#w-spec'); if (!el || !S.sweep) return;
    const a = S.alpha['gpt2-large'].alpha, pred = [];
    for (let t = 0; t <= 8.001; t += 0.1) pred.push([t, (1 - Math.pow(a, t + 1)) / (1 - a)]);
    const meas = S.sweep.map(r => [r.tau, r.tokens_per_call]);
    body(el, `<div class="split"><div class="scroll">${chart({ W: 660, H: 380, xr: [0, 8.4], xticks: [0, 1, 2, 3, 4, 5, 6, 7, 8], yr: [0, 5], yticks: [0, 1, 2, 3, 4, 5],
        xlabel: 'τ, tokens drafted per step', ylabel: 'tokens per call of GPT-2 large', aria: 'Tokens per verification call against the number of drafted tokens',
        series: [{ pts: [[0, 1], [8.4, 9.4]], color: K.grey, width: 1.2, dash: '4 4', label: 'every draft accepted: τ + 1', labelAt: [3.6, 4.6], anchor: 'end' },
          { pts: pred, color: K.teal, width: 2, label: `(1 − α<tspan baseline-shift="super" font-size="9">τ+1</tspan>) / (1 − α), α = ${a.toFixed(3)}`, labelAt: [8.3, pred[pred.length - 1][1]], dy: 34 },
          { pts: meas, color: K.green, points: true, width: 0 }] })}</div>
      <div class="readout"><div class="big">${S.sweep.find(r => r.tau === 4).tokens_per_call.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">tokens per call at τ = 4</span></div>
        <div class="tablewrap"><table class="data"><thead><tr><th>target</th><th>α</th><th>arg max agree</th></tr></thead><tbody>${
          ['gpt2-medium', 'gpt2-large', 'gpt2-xl'].map(n => `<tr><td>${n.replace('gpt2-', 'GPT-2 ').replace('xl', 'XL')}</td><td>${S.alpha[n].alpha.toFixed(3)} ± ${S.alpha[n].se.toFixed(3)}</td><td>${(100 * S.alpha[n].argmax_agree).toFixed(1)}%</td></tr>`).join('')}</tbody></table></div>
        <p>Draft: GPT-2 small. Green points: speculative sampling of ${S.meta.prompts} prompts × ${S.meta.new_tokens} tokens at each τ, counted. Teal: the formula with the α measured separately. The fraction of drafts accepted falls from ${(100 * S.sweep[0].accept_rate).toFixed(0)}% at τ = 1 to ${(100 * S.sweep[S.sweep.length - 1].accept_rate).toFixed(0)}% at τ = 8, because a draft deep in the run survives only if all before it did.</p></div></div>
      ${legend([{ color: K.green, label: 'measured' }, { color: K.teal, label: 'predicted from α' }, { color: K.grey, label: 'upper limit' }])}`);
  }

  // ------------------------------------------------------------------ latency and throughput (Section 5.1.4)
  function latency() {
    const el = $('#w-latency'), T = G.timing; if (!el || !T) return;
    const M = T.rows.map(r => r.m), Bs = T.batch.map(b => b.B);
    body(el, `
      <div class="row ctl">
        <label for="lt-m">prompt m <input id="lt-m" type="range" min="0" max="${M.length - 1}" step="1" value="5"><output id="lt-m-out"></output></label>
        <label for="lt-n">output n <input id="lt-n" type="range" min="1" max="512" step="1" value="32"><output id="lt-n-out"></output></label>
        <label for="lt-b">batch B <input id="lt-b" type="range" min="0" max="${Bs.length - 1}" step="1" value="0"><output id="lt-b-out"></output></label>
      </div>
      <div class="split"><div id="lt-bars"></div><div class="readout" id="lt-out"></div></div>`);
    function draw() {
      const r = T.rows[+$('#lt-m', el).value], n = +$('#lt-n', el).value, b = T.batch[+$('#lt-b', el).value], B = b.B;
      $('#lt-m-out', el).textContent = r.m; $('#lt-n-out', el).textContent = n; $('#lt-b-out', el).textContent = B;
      const pre = 1000 * r.prefill_s, itl = 1000 * r.decode_s * b.step_s / T.batch[0].step_s;
      const ttft1 = pre, ttftB = B * pre, lat = ttftB + (n - 1) * itl, thr = B * n / (lat / 1000);
      const items = [[B === 1 ? 'TTFT' : 'TTFT, first request', ttft1, K.blue]].concat(B === 1 ? [] : [[`TTFT, last of ${B}`, ttftB, K.blue]]).concat([ [`decoding ${n - 1} more tokens`, (n - 1) * itl, K.green], [B === 1 ? 'request latency' : 'request latency, last', lat, K.grey]]);
      const mx = Math.max(...items.map(i => i[1]));
      $('#lt-bars', el).innerHTML = `<div class="bars">${items.map(([l, v, c]) => `<div class="b" style="grid-template-columns: 11em 1fr 5.5em"><span>${l}</span><span><i style="width:${(100 * v / mx).toFixed(1)}%;background:${c}"></i></span><span>${v < 1000 ? v.toFixed(0) + ' ms' : (v / 1000).toFixed(2) + ' s'}</span></div>`).join('')}</div>`;
      $('#lt-out', el).innerHTML = `<div class="big">${Math.round(thr)} <span style="font-size:0.5em;color:var(--muted)">tokens/s for the machine</span></div><dl>
        <dt>ITL</dt><dd>${itl.toFixed(1)} ms (${Math.round(1000 / itl)} tokens/s per user)</dd>
        <dt>TPS per request</dt><dd>${(n / (lat / 1000)).toFixed(1)} over its whole latency</dd></dl>
        <p>An estimate assembled from the measured pieces, not a measurement: ${B === 1 ? 'the request is prefilled, then decoded' : `the ${B} requests arrive together, are prefilled one after another (prefilling is compute-bound, so batching it saves little), then decode together. The batch slowdown was measured at a context of 128 tokens and is assumed to carry over to other lengths`}. Move the batch slider to see throughput rise while every user’s latency grows.</p>`;
    }
    ['#lt-m', '#lt-n', '#lt-b'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  }

  [timing, sampler, fig56, decode, spec, latency].forEach(fn => { try { fn(); } catch (e) { console.error('[ch05a widgets]', fn.name, e.message, e.stack); } });
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
  })();
  Companion.applyOnly();
})();
