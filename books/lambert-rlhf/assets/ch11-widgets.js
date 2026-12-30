/* Lambert, RLHF, Chapter 11 — interactive and measured figures. Data: window.CH11 (assets/ch11-data.js). */
(function () {
  'use strict';
  const { chart, rng } = Companion;
  const D = window.CH11 || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const pct = v => (100 * v).toFixed(1) + '%';
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const sig = z => 1 / (1 + Math.exp(-z));
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  const barsHTML = (rows, lw = '12em') => `<div class="bars">${rows.map(r => `<div class="b" style="grid-template-columns:minmax(0,${lw}) 1fr 4.5em"><span style="color:${r.color};line-height:1.25">${r.label}</span><span><i style="width:${Math.max(0, Math.min(100, 100 * r.frac)).toFixed(1)}%;background:${r.color}"></i></span><span>${r.text}</span></div>`).join('')}</div>`;

  // ------------------------------------------------------------------ 11.2 measured: accuracy against number of pairs
  function onpolicy() {
    const el = $('#w-onpolicy'), O = D.onpolicy; if (!el || !O) return;
    const c = O.curve, S = [['off', 'off-policy: pairs from the pool', K.teal], ['mix', 'half pool, half policy', K.grey], ['on', 'on-policy: pairs of policy samples', K.blue]];
    const series = [];
    S.forEach(([k, , col]) => {
      series.push({ pts: c.n.map((n, i) => [n, c[k].mean[i]]), color: col, width: 2.4, points: true });
      series.push({ pts: c.n.map((n, i) => [n, c[k].mean[i] + 2 * c[k].se[i]]), color: col, width: 1, opacity: 0.45, dash: '3 3' });
      series.push({ pts: c.n.map((n, i) => [n, c[k].mean[i] - 2 * c[k].se[i]]), color: col, width: 1, opacity: 0.45, dash: '3 3' });
    });
    body(el, `<div class="single"><div class="scroll">${chart({ W: 900, H: 360, xlog: true, xr: [80, 12500], xticks: [100, 300, 1000, 3000, 10000], yr: [0.7, 1], yticks: [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1],
      yfmt: v => Math.round(v * 100) + '%', xlabel: 'preference pairs used to fit the reward model (log scale)', ylabel: 'policy pairs ordered right',
      series, hlines: [{ y: O.label_agree_policy, label: '', color: '#555' }], aria: 'Reward-model accuracy on policy pairs against the number of training pairs' })}</div></div>
      ${legend(S.map(s => ({ color: s[2], label: s[1] })))}
      <p class="src">Mean of ${O.seeds} seeds per point; dashed lines are ± 2 standard errors. Each fit is scored on 20,000 fresh pairs of policy samples against the true reward. Log: <code>data/ch11-preference-data-2026-11-29.txt</code>.</p>`);
  }

  // ------------------------------------------------------------------ 11.2.2 explore: ratings against rankings
  function ratings() {
    const el = $('#w-ratings'); if (!el) return;
    body(el, `
      <div class="row">
        <label for="rt-b">annotator offset spread <input id="rt-b" type="range" min="0" max="1.5" step="0.05" value="0.75"><output id="rt-b-out">0.75</output></label>
        <label for="rt-e">judgment noise <input id="rt-e" type="range" min="0.1" max="1.2" step="0.05" value="0.5"><output id="rt-e-out">0.50</output></label>
      </div>
      <div class="split"><div id="rt-bars"></div><div class="readout" id="rt-out"></div></div>`);
    const N = 8000, Kc = 4;
    function sim(sdB, sdE) {
      const g = rng(2026);
      const res = { many: [0, 0], one: [0, 0], rank4: [0, 0], pair: [0, 0] };
      const q = new Float64Array(Kc), sc = new Float64Array(Kc);
      const ratePair = (shared) => {
        const bShared = sdB * g.n();
        for (let i = 0; i < Kc; i++) sc[i] = Math.min(5, Math.max(1, Math.round(3 + q[i] + (shared ? bShared : sdB * g.n()) + sdE * g.n())));
        const top = Math.max(...sc), best = [], lower = [];
        for (let i = 0; i < Kc; i++) (sc[i] === top ? best : sc[i] < top ? lower : []).push(i);
        if (!lower.length) return null;
        const c = best[g.int(best.length)], r = lower[g.int(lower.length)];
        return q[c] > q[r];
      };
      for (let p = 0; p < N; p++) {
        for (let i = 0; i < Kc; i++) q[i] = g.n();
        const a = ratePair(false); if (a !== null) { res.many[0] += a; res.many[1]++; }
        const b = ratePair(true); if (b !== null) { res.one[0] += b; res.one[1]++; }
        let top = 0, best = -Infinity; for (let i = 0; i < Kc; i++) { const v = q[i] + sdE * g.n(); if (v > best) { best = v; top = i; } }
        const other = (top + 1 + g.int(Kc - 1)) % Kc; res.rank4[0] += q[top] > q[other]; res.rank4[1]++;
        const i = g.int(Kc), j = (i + 1 + g.int(Kc - 1)) % Kc, pickI = q[i] + sdE * g.n() > q[j] + sdE * g.n();
        res.pair[0] += pickI === (q[i] > q[j]); res.pair[1]++;
      }
      return Object.fromEntries(Object.entries(res).map(([k, v]) => [k, { acc: v[0] / v[1], yield: v[1] / N }]));
    }
    function draw() {
      const sdB = +$('#rt-b', el).value, sdE = +$('#rt-e', el).value, r = sim(sdB, sdE);
      const rows = [['ratings, a different rater per answer', r.many, K.gold, 4], ['ratings, one rater for all four', r.one, K.orange, 4],
        ['one annotator ranks all four', r.rank4, K.green, 1], ['one pairwise comparison', r.pair, K.blue, 1]];
      $('#rt-bars', el).innerHTML = barsHTML(rows.map(([l, v, c]) => ({ label: l, color: c, frac: (v.acc - 0.5) / 0.5, text: pct(v.acc) })), '15em') + '<p class="src" style="margin-top:10px">Bar length: share of pairs whose chosen answer really is better, from 50% (a coin) to 100%.</p>';
      const best = rows.reduce((b, x) => (x[1].acc > b[1].acc ? x : b));
      $('#rt-out', el).innerHTML = `<div class="big">${pct(r.many.acc)} <span style="font-size:0.5em;color:var(--muted)">right, ratings from different raters</span></div><dl>
        <dt>Pairs per prompt</dt><dd>ratings: ${pct(r.many.yield)} of prompts give one (ties at the top give none)</dd>
        <dt>Judgments per pair</dt><dd>ratings: 4, one per answer; ranking or comparison: 1</dd>
        <dt>Most accurate here</dt><dd>${best[0]}</dd></dl>
        <p>${sdB < 0.3 ? 'With raters who agree on what a 4 means, ratings make good pairs: the rule takes the top answer and skips near-ties, so its pairs are far apart.'
          : 'Each rater has a personal offset. When the four answers are scored by different people, a lenient rater can lift a weak answer above a strong one, and the ratings pair suffers. Offsets cancel whenever one person sees the answers together.'}</p>`;
    }
    ['rt-b', 'rt-e'].forEach(id => { $('#' + id, el).oninput = e => { $(`#${id}-out`, el).textContent = (+e.target.value).toFixed(2); draw(); }; });
    draw();
  }

  // ------------------------------------------------------------------ 11.2.4.1 explore: four kinds of feedback on one answer
  function feedback() {
    const el = $('#w-feedback'); if (!el) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Kind of feedback" data-seg="kind"></div></div>
      <div class="split"><div id="fb-view" style="font-family:var(--sans);font-size:14.5px;line-height:1.7"></div><div class="readout" id="fb-out"></div></div>`);
    const prompt = 'Explain why the sky is blue in two sentences.';
    const ans = [['Sunlight is scattered by the molecules in the air, ', ''], ['and shorter blue wavelengths scatter much more than red ones, ', ''], ['so blue light reaches our eyes from every direction. ', ''], ['This is called Mie scattering.', 'bad']];
    const other = 'The sky reflects the colour of the oceans, which cover most of the Earth.';
    const span = (t, cls) => `<span style="${cls === 'bad' ? 'background:rgba(252,98,85,.22);color:#FC6255;border-bottom:2px solid #FC6255' : cls === 'good' ? 'background:rgba(131,193,103,.16)' : ''}">${t}</span>`;
    const kinds = {
      pair: { name: 'pairwise', view: () => `<p style="color:var(--muted)">prompt: ${prompt}</p><p><b style="color:${K.green}">chosen</b> ${ans.map(a => a[0]).join('')}</p><p><b style="color:${K.red}">rejected</b> ${other}</p>`,
        rec: '{"prompt", "chosen", "rejected"}', algo: 'Bradley-Terry reward model (Ch. 5), DPO (Ch. 8)', note: 'The default of RLHF. Says which of two is better, not why, and not where: the chosen answer here still ends with an error, and the record cannot say so.' },
      unpaired: { name: 'unpaired (thumbs)', view: () => `<p style="color:var(--muted)">prompt: ${prompt}</p><p>${ans.map(a => a[0]).join('')}</p><p><b style="color:${K.green}">thumbs up</b></p>`,
        rec: '{"prompt", "completion", "label": true}', algo: 'KTO (Ethayarajh et al., 2024)', note: 'One answer, one direction. Cheap to collect in a product, and the most common signal from users.' },
      token: { name: 'fine-grained (spans)', view: () => `<p style="color:var(--muted)">prompt: ${prompt}</p><p>${ans.map(a => span(a[0], a[1])).join('')}</p><p style="color:${K.red};font-size:13px">marked span: factual error (it is Rayleigh scattering)</p>`,
        rec: '{"prompt", "completion", "spans": [{"start": 166, "end": 196, "type": "factual error"}]}', algo: 'fine-grained RLHF: a reward per span and per error type (Wu et al., 2023)', note: 'Says where the answer went wrong. Costs a careful labeler more time per answer.' },
      nl: { name: 'natural-language', view: () => `<p style="color:var(--muted)">prompt: ${prompt}</p><p>${ans.map(a => a[0]).join('')}</p><p style="color:${K.yellow}">feedback: “Good explanation, but the last sentence names the wrong effect: this is Rayleigh scattering, not Mie.”</p>`,
        rec: '{"prompt", "completion", "feedback": "…"}', algo: 'learning from language feedback: refine the answer, then train on the refinement (Chen et al., 2024)', note: 'The richest signal and the hardest to turn into a gradient.' },
    };
    const kind = seg(el, 'kind', Object.entries(kinds).map(([k, v]) => [k, v.name]), () => draw());
    function draw() {
      const k = kinds[kind()];
      $('#fb-view', el).innerHTML = k.view();
      $('#fb-out', el).innerHTML = `<dl><dt>Record</dt><dd>${k.rec}</dd><dt>Trained with</dt><dd style="font-family:var(--sans)">${k.algo}</dd></dl><p>${k.note}</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ 11.2.5 explore: Fig. 38 and what survives
  function fig38() {
    const el = $('#w-fig38'), F = D.fig38; if (!el || !F) return;
    body(el, `<div class="row">
        <label for="f38-a">kept, weeks 1-2 <input id="f38-a" type="range" min="0" max="1" step="0.05" value="0.5"><output id="f38-a-out">50%</output></label>
        <label for="f38-b">kept, weeks 3-4 <input id="f38-b" type="range" min="0" max="1" step="0.05" value="0.8"><output id="f38-b-out">80%</output></label>
        <label for="f38-c">kept, weeks 5-6 <input id="f38-c" type="range" min="0" max="1" step="0.05" value="0.9"><output id="f38-c-out">90%</output></label>
      </div><div class="split"><div class="scroll" id="f38-chart"></div><div class="readout" id="f38-out"></div></div>`);
    function draw() {
      const keep = [+$('#f38-a', el).value, +$('#f38-a', el).value, +$('#f38-b', el).value, +$('#f38-b', el).value, +$('#f38-c', el).value, +$('#f38-c', el).value];
      const W = 620, H = 340, L = 66, B = 46, T = 14, top = 32000, sy = v => H - B - v / top * (H - T - B), bw = 64, gap = (W - L - 20 - 6 * bw) / 6;
      let g = '';
      for (let v = 0; v <= 30000; v += 5000) g += `<line x1="${L}" x2="${W - 10}" y1="${sy(v)}" y2="${sy(v)}" stroke="#1d2029"/><text x="${L - 8}" y="${sy(v) + 4}" text-anchor="end">${v.toLocaleString('en-US')}</text>`;
      F.weeks.forEach((v, i) => {
        const x = L + gap / 2 + i * (bw + gap), k = v * keep[i];
        g += `<rect x="${x}" y="${sy(v)}" width="${bw}" height="${sy(0) - sy(v)}" fill="none" stroke="${K.blue}" stroke-dasharray="4 3"/>`;
        g += `<rect x="${x}" y="${sy(k)}" width="${bw}" height="${sy(0) - sy(k)}" fill="${K.blue}" opacity="0.75"/>`;
        g += `<text x="${x + bw / 2}" y="${H - B + 18}" text-anchor="middle">week ${i + 1}</text>`;
      });
      g += `<text transform="translate(14 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">labeled comparisons</text><text x="${(L + W) / 2}" y="${H - 6}" text-anchor="middle">weekly batch (book’s Fig. 38; solid = kept)</text>`;
      $('#f38-chart', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Weekly batches of a preference-data contract">${g}</svg>`;
      const kept = F.weeks.reduce((s, v, i) => s + v * keep[i], 0), by4 = F.weeks.slice(0, 4).reduce((s, v, i) => s + v * keep[i], 0);
      $('#f38-out', el).innerHTML = `<div class="big">$${(F.price / Math.max(1, kept)).toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">per kept comparison</span></div><dl>
        <dt>Delivered</dt><dd>${F.total.toLocaleString('en-US')} comparisons, $${(F.price / F.total).toFixed(2)} each</dd>
        <dt>Kept</dt><dd>${Math.round(kept).toLocaleString('en-US')} (${pct(kept / F.total)})</dd>
        <dt>Kept by end of week 4</dt><dd>${Math.round(by4).toLocaleString('en-US')} (${pct(by4 / Math.max(1, kept))} of what you will keep)</dd></dl>
        <p>The batch sizes are read off the book’s Fig. 38 and the price is its “~$500K”. The kept shares are yours to set: the book says only that a larger share of the early batches is thrown out. Most of the data arrives in weeks 5 and 6, which is why the pipeline must already be able to use it by then.</p>`;
    }
    ['f38-a', 'f38-b', 'f38-c'].forEach(id => { $('#' + id, el).oninput = e => { $(`#${id}-out`, el).textContent = Math.round(100 * e.target.value) + '%'; draw(); }; });
    draw();
  }

  // ------------------------------------------------------------------ 11.2.1 measured: online Elo against Bradley-Terry
  function arena() {
    const el = $('#w-arena'), A = D.arena; if (!el || !A) return;
    const cols = [K.blue, K.teal, K.gold, K.green, K.rose, K.lav];
    const series = A.hist4.map((h, m) => ({ pts: A.hist_t.map((t, i) => [t, h[i]]), color: cols[m], width: 1.8 }));
    body(el, `<div class="split"><div class="scroll">${chart({ W: 640, H: 380, xr: [0, A.n], xticks: [0, 1500, 3000, 4500, 6000], yr: [850, 1110], yticks: [850, 900, 950, 1000, 1050, 1100],
        xlabel: 'votes so far', ylabel: 'rating (Elo scale)', series, aria: 'Online Elo ratings of six models as votes arrive' })}${legend(A.names.map((n, m) => ({ color: cols[m], label: n })))}</div>
      <div class="readout"><div class="tablewrap"><table class="data"><thead><tr><th></th><th>true</th><th>Bradley-Terry</th><th>Elo, K = 4</th><th>spread over orders</th></tr></thead><tbody>
      ${A.names.map((n, m) => `<tr><td style="color:${cols[m]}">${n}</td><td>${A.truth[m].toFixed(0)}</td><td>${A.bt[m].toFixed(0)} <span style="color:var(--dim)">[${A.boot_lo[m].toFixed(0)}, ${A.boot_hi[m].toFixed(0)}]</span></td><td>${A.elo4[m].toFixed(0)}</td><td>± ${A.sd4[m].toFixed(0)}</td></tr>`).join('')}
      </tbody></table></div><p>Online Elo (lines) moves a little with every vote, so its final numbers depend on the order the votes came in. Replaying the same ${A.n.toLocaleString('en-US')} votes in ${A.orders} random orders moves each final rating by about ± ${Math.round(A.sd4.reduce((a, b) => a + b) / A.sd4.length)} (± ${Math.round(A.sd32.reduce((a, b) => a + b) / A.sd32.length)} with K = 32). The Bradley-Terry fit uses all votes at once and does not depend on order; its brackets are 95% bootstrap intervals.</p></div></div>
      <p class="src">Six simulated models, ${A.n.toLocaleString('en-US')} votes on random pairs, ${Math.round(100 * A.tie)}% ties counted as half a win each. Ratings are shifted so the true ones average 1000. Log: <code>data/ch11-preference-data-2026-11-29.txt</code>.</p>`);
  }

  // ------------------------------------------------------------------ 11.3 explore: verbosity bias, live
  function verbosity() {
    const el = $('#w-verbosity'); if (!el) return;
    body(el, `<div class="row">
        <label for="vb-b">labelers’ taste for length β <input id="vb-b" type="range" min="0" max="1.5" step="0.05" value="0.5"><output id="vb-b-out">0.50</output></label>
        <label for="vb-r">corr(quality, length) <input id="vb-r" type="range" min="-0.3" max="0.8" step="0.05" value="0.3"><output id="vb-r-out">0.30</output></label>
        <label for="vb-p">reward model’s quality noise <input id="vb-p" type="range" min="0" max="1.5" step="0.05" value="0.7"><output id="vb-p-out">0.70</output></label>
      </div><div class="split"><div id="vb-bars"></div><div class="readout" id="vb-out"></div></div>`);
    function run() {
      const beta = +$('#vb-b', el).value, rho = +$('#vb-r', el).value, sp = +$('#vb-p', el).value, g = rng(11), n = 6000, M = 1500, N = 16;
      const resp = () => { const q = g.n(), l = rho * q + Math.sqrt(1 - rho * rho) * g.n(); return [q, l, q + sp * g.n()]; };
      const X = [], y = []; let longer = 0;
      for (let i = 0; i < n; i++) {
        const a = resp(), b = resp(), win = g.u() < sig(2 * (a[0] - b[0]) + beta * (a[1] - b[1])) ? 1 : 0;
        X.push([a[2] - b[2], a[1] - b[1]]); y.push(win); longer += win ? a[1] > b[1] : b[1] > a[1];
      }
      let w = [0, 0];
      for (let it = 0; it < 30; it++) {
        let g0 = 0, g1 = 0, h00 = 1e-6, h01 = 0, h11 = 1e-6;
        for (let i = 0; i < n; i++) { const p = sig(w[0] * X[i][0] + w[1] * X[i][1]), e = p - y[i], v = p * (1 - p); g0 += e * X[i][0]; g1 += e * X[i][1]; h00 += v * X[i][0] * X[i][0]; h01 += v * X[i][0] * X[i][1]; h11 += v * X[i][1] * X[i][1]; }
        const det = h00 * h11 - h01 * h01; w = [w[0] - (h11 * g0 - h01 * g1) / det, w[1] - (-h01 * g0 + h00 * g1) / det];
      }
      const acc = { rm: [0, 0], lc: [0, 0], or: [0, 0] };
      for (let m = 0; m < M; m++) {
        const c = Array.from({ length: N }, resp);
        const by = f => c.reduce((b, r, i) => (f(r) > f(c[b]) ? i : b), 0);
        const add = (k, i) => { acc[k][0] += c[i][0]; acc[k][1] += c[i][1]; };
        add('rm', by(r => w[0] * r[2] + w[1] * r[1])); add('lc', by(r => r[2])); add('or', by(r => r[0]));
      }
      Object.values(acc).forEach(a => { a[0] /= M; a[1] /= M; });
      return { longer: longer / n, w, acc };
    }
    function draw() {
      const r = run();
      const rows = [['by true quality', r.acc.or, K.green], ['reward model', r.acc.rm, K.gold], ['length term dropped', r.acc.lc, K.lav]];
      $('#vb-bars', el).innerHTML = '<p style="font-family:var(--sans);font-size:13px;color:var(--muted);margin:0 0 6px">best-of-16 pick: average length (standard deviations)</p>'
        + barsHTML(rows.map(([l, v, c]) => ({ label: l, color: c, frac: v[1] / 2, text: f2(v[1]) })))
        + '<p style="font-family:var(--sans);font-size:13px;color:var(--muted);margin:14px 0 6px">best-of-16 pick: average true quality</p>'
        + barsHTML(rows.map(([l, v, c]) => ({ label: l, color: c, frac: v[0] / 2, text: f2(v[0]) })));
      $('#vb-out', el).innerHTML = `<div class="big">${pct(r.longer)} <span style="font-size:0.5em;color:var(--muted)">of chosen answers are the longer one</span></div><dl>
        <dt>Reward model weights</dt><dd>quality proxy ${f2(r.w[0])}, length ${f2(r.w[1])}</dd>
        <dt>Labelers’ weights</dt><dd>quality 2.00, length ${f2(+$('#vb-b', el).value)}</dd></dl>
        <p>Set the taste for length to 0 and the reward model still puts weight on length whenever length goes with quality and quality is hard to see: length is a clean, cheap predictor of the label. Set the quality noise to 0 and it recovers the labelers’ own weights. 6,000 pairs and 1,500 prompts per setting, computed in the page.</p>`;
    }
    ['vb-b', 'vb-r', 'vb-p'].forEach(id => { $('#' + id, el).oninput = e => { $(`#${id}-out`, el).textContent = (+e.target.value).toFixed(2); draw(); }; });
    draw();
  }

  // ------------------------------------------------------------------ 11.4 explore: a split population, soft labels and majority votes
  function crowd() {
    const el = $('#w-crowd'); if (!el) return;
    body(el, `<div class="row">
        <label for="cr-f">share of people who prefer A <input id="cr-f" type="range" min="0.5" max="0.95" step="0.01" value="0.6"><output id="cr-f-out">60%</output></label>
        <div class="seg" role="group" aria-label="Annotators per pair" data-seg="k"></div>
      </div><div class="split"><div id="cr-bars"></div><div class="readout" id="cr-out"></div></div>`);
    const maj = (p, k) => { let s = 0; const c = (n, r) => { let v = 1; for (let i = 0; i < r; i++) v = v * (n - i) / (i + 1); return v; }; for (let i = Math.floor(k / 2) + 1; i <= k; i++) s += c(k, i) * p ** i * (1 - p) ** (k - i); return s; };
    const k = seg(el, 'k', [['5', '5 annotators per pair'], ['3', '3'], ['9', '9'], ['1', '1']], () => draw());
    function draw() {
      const f = +$('#cr-f', el).value, kk = +k(), m = maj(f, kk), logit = p => Math.log(p / (1 - p));
      $('#cr-bars', el).innerHTML = barsHTML([
        { label: 'people', color: K.grey, frac: f, text: pct(f) },
        { label: 'every label kept', color: K.blue, frac: f, text: pct(f) },
        { label: `majority of ${kk}`, color: K.gold, frac: m, text: pct(m) }]) + '<p class="src" style="margin-top:8px">Share of training labels that say A beats B.</p>';
      $('#cr-out', el).innerHTML = `<div class="big">${f2(logit(m))} <span style="font-size:0.5em;color:var(--muted)">score gap learned from majority labels</span></div><dl>
        <dt>From every label</dt><dd>${f2(logit(f))} = log(${f.toFixed(2)} / ${(1 - f).toFixed(2)})</dd>
        <dt>Minority’s share</dt><dd>${pct(1 - f)} of people, ${pct(1 - m)} of majority labels</dd></dl>
        <p>A Bradley-Terry model learns the score gap whose sigmoid matches the label share. Keeping each person’s label teaches it that ${pct(f)} prefer A. Collapsing each pair to a majority vote treats disagreement as noise: the model learns a sharper consensus than exists, and the minority view fades with more annotators per pair.</p>`;
    }
    $('#cr-f', el).oninput = e => { $('#cr-f-out', el).textContent = Math.round(100 * e.target.value) + '%'; draw(); };
    draw();
  }

  function all() { onpolicy(); ratings(); feedback(); fig38(); arena(); verbosity(); crowd(); }
  try { all(); } catch (e) { console.error('[ch11 widgets]', e); }
  Companion.applyOnly();
})();
