/* Lambert, RLHF, Chapter 6 part 2 — interactive and measured figures. Data: window.CH06B (assets/ch06b-data.js). */
(function () {
  'use strict';
  const { chart, rng } = Companion;
  const D = window.CH06B || {};
  const N = D.numbers || {}, TOY = D.toy || {}, GSM = D.gsm8k || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  // The book's colour key, as hex for SVG.
  const K = { pol: '#58C4DD', frozen: '#5CD0B3', r: '#F0AC5F', A: '#FF862F', V: '#ECABC1', kl: '#CAA3E8', good: '#83C167', bad: '#FC6255', samp: '#D147BD', now: '#F4D345', grey: '#9a9a9a', white: '#e8e8e8' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const cw = el => (el.closest('details') ? { W: 560, H: 320, R: 34, L: 58 } : null);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const pct = v => Math.round(100 * v) + '%';
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }

  // ------------------------------------------------------------------ loss aggregation (6.3.2)
  function agg() {
    const el = $('#w-agg'); if (!el) return;
    body(el, `
      <div class="row">
        <label for="ag-n1">|a<sub>1</sub>| <input id="ag-n1" type="range" min="1" max="64" step="1" value="4"><output id="ag-n1-o">4</output></label>
        <label for="ag-n2">|a<sub>2</sub>| <input id="ag-n2" type="range" min="1" max="64" step="1" value="40"><output id="ag-n2-o">40</output></label>
        <label for="ag-lm">L<sub>max</sub> <input id="ag-lm" type="range" min="16" max="128" step="1" value="64"><output id="ag-lm-o">64</output></label>
      </div>
      <div class="split"><div id="ag-out"></div><div class="readout" id="ag-read"></div></div>`);
    const draw = () => {
      let n1 = +$('#ag-n1', el).value, n2 = +$('#ag-n2', el).value, lm = +$('#ag-lm', el).value;
      if (lm < Math.max(n1, n2)) { lm = Math.max(n1, n2); $('#ag-lm', el).value = lm; }
      ['n1', 'n2', 'lm'].forEach(k => { $(`#ag-${k}-o`, el).textContent = $(`#ag-${k}`, el).value; });
      const S = [
        { name: 'Strategy 1, per sequence (69)', w: [1 / (2 * n1), 1 / (2 * n2)], col: K.pol },
        { name: 'Strategy 2, per token (70)', w: [1 / (n1 + n2), 1 / (n1 + n2)], col: K.r },
        { name: 'Strategy 3, fixed L<sub>max</sub> (71)', w: [1 / (2 * lm), 1 / (2 * lm)], col: K.kl },
      ];
      const mx = Math.max(...S.flatMap(x => x.w));
      $('#ag-out', el).innerHTML = S.map(x => `<p style="margin:10px 0 4px;color:${x.col};font-family:var(--sans);font-size:13.5px">${x.name}</p><div class="bars">
        <div class="b" style="grid-template-columns:8.5em 1fr 4.5em"><span>a token of 1</span><span><i style="width:${(100 * x.w[0] / mx).toFixed(1)}%;background:${x.col}"></i></span><span>${x.w[0].toFixed(4)}</span></div>
        <div class="b" style="grid-template-columns:8.5em 1fr 4.5em"><span>a token of 2</span><span><i style="width:${(100 * x.w[1] / mx).toFixed(1)}%;background:${x.col}"></i></span><span>${x.w[1].toFixed(4)}</span></div></div>`).join('');
      const tot = S.map(x => [x.w[0] * n1, x.w[1] * n2]);
      $('#ag-read', el).innerHTML = `<div class="big">${(tot[1][1] / tot[1][0]).toFixed(2)}× <span style="font-size:0.5em;color:var(--muted)">total weight of completion 2 ÷ completion 1 under per-token (70)</span></div><dl>
        <dt>Per sequence</dt><dd>totals ${tot[0][0].toFixed(3)} and ${tot[0][1].toFixed(3)}: the completions count equally</dd>
        <dt>Per token</dt><dd>totals ${tot[1][0].toFixed(3)} and ${tot[1][1].toFixed(3)}: in proportion to length</dd>
        <dt>Fixed L<sub>max</sub></dt><dd>totals ${tot[2][0].toFixed(3)} and ${tot[2][1].toFixed(3)}: in proportion to length, and a constant scale</dd></dl>
        <p>Weights are d<i>L</i>/dℓ<sub><i>i,t</i></sub> for a batch of two completions. The per-token weight under (69) is 1/(<i>B</i>·|<i>a<sub>i</sub></i>|): a long wrong answer is penalised less per token than a short wrong answer, which is the length bias Dr. GRPO points to. Under (70) the per-token weight changes from batch to batch with the batch’s token count; under (71) it never changes.</p>`;
    };
    ['n1', 'n2', 'lm'].forEach(k => { $(`#ag-${k}`, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ asynchronous generation (6.3.3)
  function async_() {
    const el = $('#w-async'); if (!el) return;
    body(el, `
      <div class="row">
        <label for="as-s">Spread of answer lengths σ <input id="as-s" type="range" min="0" max="1.5" step="0.05" value="1"><output id="as-s-o">1.00</output></label>
        <label for="as-b">Answers per batch <input id="as-b" type="range" min="2" max="9" step="1" value="6"><output id="as-b-o">64</output></label>
        <label for="as-u">Update time / generation time <input id="as-u" type="range" min="0.1" max="2" step="0.05" value="0.5"><output id="as-u-o">0.50</output></label>
      </div>
      <div class="split"><div class="scroll" id="as-chart"></div><div class="readout" id="as-read"></div></div>`);
    const draw = () => {
      const sig = +$('#as-s', el).value, B = 2 ** +$('#as-b', el).value, ur = +$('#as-u', el).value;
      $('#as-s-o', el).textContent = sig.toFixed(2); $('#as-b-o', el).textContent = B; $('#as-u-o', el).textContent = ur.toFixed(2);
      const g = rng(26); let idle = 0, maxMean = 0; const R = 400;
      for (let k = 0; k < R; k++) {
        let s = 0, m = 0;
        for (let i = 0; i < B; i++) { const L = Math.min(32768, 2000 * Math.exp(sig * g.n())); s += L; m = Math.max(m, L); }
        idle += 1 - s / B / m; maxMean += m / (s / B);
      }
      idle /= R; maxMean /= R;
      // per batch, in units of the mean answer's decode time: generation takes as long as the longest answer
      const gen = maxMean, upd = ur * maxMean;
      const sched = [['merged', gen + upd, (gen * (1 - idle) + upd) / (gen + upd)], ['separate, on-policy', gen + upd, (gen * (1 - idle) + upd) / (2 * (gen + upd))],
        ['asynchronous', Math.max(gen, upd), (gen * (1 - idle) + upd) / (2 * Math.max(gen, upd))]];
      const mx = Math.max(...sched.map(x => x[1]));
      $('#as-chart', el).innerHTML = `<div class="bars" style="margin-top:6px">${sched.map(x => `<div class="b" style="grid-template-columns:9.5em 1fr 4.5em"><span>${x[0]}</span><span><i style="width:${(100 * x[1] / mx).toFixed(1)}%;background:${K.pol}"></i></span><span>${x[1].toFixed(2)}</span></div>`).join('')}</div>
        <p class="src">Time per batch, in units of the mean answer’s decoding time. Bars: generation waits for the longest of the ${B} answers (on average ${maxMean.toFixed(2)} × the mean), then the update takes ${ur.toFixed(2)} × that.</p>
        <div class="bars" style="margin-top:14px">${sched.map(x => `<div class="b" style="grid-template-columns:9.5em 1fr 4.5em"><span>${x[0]}</span><span><i style="width:${(100 * x[2]).toFixed(1)}%;background:${K.good}"></i></span><span>${pct(x[2])}</span></div>`).join('')}</div>
        <p class="src">Share of GPU time doing useful work. “Separate” and “asynchronous” split the GPUs in two halves.</p>`;
      $('#as-read', el).innerHTML = `<div class="big">${pct(idle)} <span style="font-size:0.5em;color:var(--muted)">of decoding slots idle, waiting for the longest answer</span></div><dl>
        <dt>Longest / mean</dt><dd>${maxMean.toFixed(2)}</dd>
        <dt>Async speed-up</dt><dd>${(sched[1][1] / sched[2][1]).toFixed(2)}× over separate on-policy</dd>
        <dt>Price</dt><dd>${ur > 0 ? 'every update uses answers one step stale' : ''}</dd></dl>
        <p>Answer lengths are log-normal with median 2,000 tokens and spread σ, capped at 32,768, ${R} random batches (seeded). This is a model of the scheduling, not a measurement of a real trainer. Raising σ is what reasoning does: a few very long answers. Sequence packing and continuous batching attack the idle share; asynchrony attacks the turn-taking.</p>`;
    };
    ['s', 'b', 'u'].forEach(k => { $(`#as-${k}`, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ truncated importance sampling, measured (6.3.4)
  function tis() {
    const el = $('#w-tis'), T = N.tis; if (!el || !T) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Measure" data-seg="m"></div></div><div class="single"><div class="scroll"></div></div>
      ${legend([{ color: K.frozen, label: 'small mismatch (logit noise 0.1)' }, { color: K.kl, label: 'moderate (0.3)' }, { color: K.bad, label: 'large (1.0)' }])}
      <p class="src">Exact expectations over a ${T.V}-token vocabulary, averaged over ${T.instances} random positions with peaked learner distributions. The point at the far right is plain importance sampling (no cap); the open circles at the far left are no correction at all (weight 1). MSE is for the mean of ${T.N} samples. <code>checks/ch06b_numbers.py</code>.</p>`);
    const Cs = [1, 1.25, 1.5, 2, 3, 5, 10, 20];
    const metric = seg(el, 'm', [['mse', 'MSE of a 64-sample estimate'], ['bias', 'Bias (rms)'], ['var', 'Variance per sample']], () => draw());
    function draw() {
      const m = metric(), cols = { '0.1': K.frozen, '0.3': K.kl, '1.0': K.bad };
      const series = [], pts0 = [];
      let ymax = 0;
      for (const k of ['0.1', '0.3', '1.0']) {
        const rows = T.by_noise[k].rows;
        const pts = rows.filter(r => r.C !== 'none').map((r, i) => [Cs[i], r[m]]);
        ymax = Math.max(ymax, ...pts.map(p => p[1]), rows.find(r => r.C === 'none')[m]);
        series.push({ pts, color: cols[k], points: true, width: 2.2 });
        pts0.push({ y: rows.find(r => r.C === 'none')[m], color: cols[k] });
      }
      const top = m === 'mse' ? 0.09 : m === 'bias' ? 0.3 : 2;
      let svg = chart(Object.assign({ W: 900, H: 360 }, cw(el), { xlog: true, xr: [0.8, 20], xticks: [1, 1.25, 2, 3, 5, 10, 20], xfmt: v => (v === 20 ? '∞' : String(v)), yr: [0, top],
        yticks: m === 'mse' ? [0, 0.02, 0.04, 0.06, 0.08] : m === 'bias' ? [0, 0.1, 0.2, 0.3] : [0, 0.5, 1, 1.5, 2], xlabel: 'cap C (log scale)', ylabel: m === 'mse' ? 'MSE' : m === 'bias' ? 'rms bias' : 'variance', series,
        aria: 'Bias, variance and error of truncated importance sampling against the cap' }));
      const W = cw(el) ? 560 : 900, H = cw(el) ? 320 : 360, L = cw(el) ? 58 : 62, R = cw(el) ? 34 : 18;
      const sx = v => L + (Math.log2(v) - Math.log2(0.8)) / (Math.log2(20) - Math.log2(0.8)) * (W - L - R), sy = v => H - 48 - v / top * (H - 16 - 48);
      svg = svg.replace('</svg>', pts0.map(p => `<circle cx="${sx(0.85).toFixed(1)}" cy="${sy(Math.min(p.y, top)).toFixed(1)}" r="5" fill="none" stroke="${p.color}" stroke-width="2"/>`).join('') + '</svg>');
      $('.scroll', el).innerHTML = svg;
    }
    draw();
  }

  // ------------------------------------------------------------------ Table 4 as pictures (6.3.5)
  function table4() {
    const el = $('#w-table4'); if (!el) return;
    const M = {
      naive: { n: 'Naive IS', lvl: 'token', f: (r) => [r, r], note: 'Weight = ratio, no bound: unbiased, and the variance of the long tail.' },
      tis: { n: 'TIS / CISPO (cap 2)', lvl: 'token', f: (r) => [Math.min(r, 2), Math.min(r, 2)], note: 'One-sided cap at 2, the weight kept as a constant (stop-gradient): every token keeps some gradient.' },
      mis: { n: 'MIS (IcePop)', lvl: 'token', f: (r) => (r < 0.5 || r > 5 ? [0, 0] : [r, r]), note: 'Outside [0.5, 5] the token is dropped (weight 0) rather than clipped.' },
      ppo: { n: 'PPO (0.8, 1.2)', lvl: 'token', f: (r) => [r > 1.2 ? 0 : r, r < 0.8 ? 0 : r], note: 'Dropped only when the ratio has already moved the helpful way past the edge: above 1.2 for A > 0, below 0.8 for A < 0.' },
      dapo: { n: 'DAPO (0.8, 1.28)', lvl: 'token', f: (r) => [r > 1.28 ? 0 : r, r < 0.8 ? 0 : r], note: 'PPO with a higher upper edge (“clip-higher”), so rare tokens with positive advantage can grow faster.' },
      topr: { n: 'TOPR (0, 1), negatives', lvl: 'sequence', f: (r) => [1, Math.min(r, 1)], note: 'Positive samples get no correction; negative samples have the sequence ratio clipped to at most 1.' },
    };
    body(el, `<div class="row"><label for="t4-m">Method <select id="t4-m">${Object.entries(M).map(([k, v]) => `<option value="${k}">${v.n}</option>`).join('')}</select></label></div>
      <div class="split"><div class="scroll" id="t4-c"></div><div class="readout" id="t4-r"></div></div>`);
    const draw = () => {
      const m = M[$('#t4-m', el).value], xs = range(301).map(i => 0.01 * i);
      const pos = xs.map(x => [x, m.f(x)[0]]), neg = xs.map(x => [x, m.f(x)[1]]);
      $('#t4-c', el).innerHTML = chart({ W: 660, H: 360, xr: [0, 3], yr: [0, 3], xticks: [0, 0.5, 0.8, 1, 1.2, 2, 3], yticks: [0, 1, 2, 3], xlabel: 'ratio ρ = π / π_old (token or sequence)', ylabel: 'weight on the gradient',
        series: [{ pts: pos, color: K.good, width: 2.6 }, { pts: neg, color: K.bad, width: 2.2, dash: '6 4' }], vlines: [{ x: 1, label: '', color: '#666' }], aria: 'Gradient weight against the ratio' })
        + legend([{ color: K.good, label: 'sample with advantage > 0' }, { color: K.bad, label: 'advantage < 0 (dashed)' }]);
      $('#t4-r', el).innerHTML = `<div class="big" style="font-size:1.4rem">${m.n}</div><dl><dt>Level</dt><dd>${m.lvl}</dd></dl><p>${m.note}</p>
        <p>A weight of 0 means the sample’s gradient is dropped. Bounds from the book’s Table 4 (after Marek and Ryabinin); GSPO is PPO-style on the sequence ratio with bounds [0.9997, 1.0004], too narrow to draw here.</p>`;
    };
    $('#t4-m', el).onchange = draw;
    draw();
  }

  // ------------------------------------------------------------------ score centering, measured (6.3.5)
  function center() {
    const el = $('#w-center'), C0 = N.center; if (!el || !C0) return;
    const modes = [['on-policy', K.pol, 'on-policy'], ['stale', K.bad, 'sampler 8 updates stale, no correction'], ['stale, centered', K.A, 'stale, score-centred'], ['stale, batch-mean baseline', K.V, 'stale, advantage = reward − batch mean']];
    const xs = C0.train['on-policy'].mean.map((_, i) => 1 + 3 * i);
    body(el, `<div class="single"><div class="scroll">${chart(Object.assign({ W: 900, H: 360 }, cw(el), { xr: [0, C0.steps], xticks: [0, 50, 100, 150, 200, 250, 300], yr: [0, 0.8], yticks: [0, 0.2, 0.4, 0.6, 0.8],
      xlabel: 'update', ylabel: 'learner’s expected reward', series: modes.map(m => ({ pts: C0.train[m[0]].mean.map((v, i) => [xs[i], v]), color: m[1], width: 2.2 })), aria: 'Score centering on a stale sampler' }))}</div></div>
      ${legend(modes.map(m => ({ color: m[1], label: `${m[2]}: ${C0.train[m[0]].first100.toFixed(3)}` })))}
      <p class="src">One position, a 20-token vocabulary, reward (v/19)², advantage = reward (mean far from 0), 64 samples per update, mean of 20 seeds; legend values are the mean expected reward over updates 1–100. Paired over seeds, centring adds ${C0.train['stale, centered minus stale'][0].toFixed(3)} ± ${C0.train['stale, centered minus stale'][1].toFixed(3)} over updates 1–100, and staleness costs ${C0.train['on-policy minus stale'][0].toFixed(3)} ± ${C0.train['on-policy minus stale'][1].toFixed(3)}. <code>checks/ch06b_numbers.py</code>.</p>`);
  }

  // ------------------------------------------------------------------ PPO's clipped objective (6.3.6)
  function clipObj() {
    const el = $('#w-clip'); if (!el) return;
    body(el, `<div class="row"><label for="cl-e">ε <input id="cl-e" type="range" min="0.05" max="0.5" step="0.01" value="0.2"><output id="cl-e-o">0.20</output></label>
      <div class="seg" role="group" aria-label="Sign of the advantage" data-seg="s"></div></div>
      <div class="split"><div class="scroll" id="cl-c"></div><div class="readout" id="cl-r"></div></div>`);
    const sign = seg(el, 's', [['1', 'advantage A = +1'], ['-1', 'advantage A = −1']], () => draw());
    function draw() {
      const e = +$('#cl-e', el).value, A = +sign(); $('#cl-e-o', el).textContent = e.toFixed(2);
      const xs = range(201).map(i => 0.4 + 0.006 * i);
      const cl = x => Math.min(1 + e, Math.max(1 - e, x));
      const loss = x => Math.max(-A * x, -A * cl(x));
      const flat = A > 0 ? [1 + e, 1.6] : [0.4, 1 - e];
      $('#cl-c', el).innerHTML = chart({ W: 660, H: 360, xr: [0.4, 1.6], yr: [-1.7, 1.7], xticks: [0.4, 1 - e, 1, 1 + e, 1.6].map(v => +v.toFixed(2)), yticks: [-1.5, -1, -0.5, 0, 0.5, 1, 1.5], xlabel: 'ratio ρ', ylabel: 'per-token loss',
        series: [{ pts: xs.map(x => [x, -A * x]), color: K.A, width: 1.6, dash: '5 4' }, { pts: xs.map(x => [x, -A * cl(x)]), color: K.kl, width: 1.6, dash: '2 3' }, { pts: xs.map(x => [x, loss(x)]), color: K.now, width: 3 }],
        vlines: [{ x: 1 - e, label: '1 − ε', color: K.kl }, { x: 1 + e, label: '1 + ε', color: K.kl }], aria: 'PPO clipped loss against the ratio' })
        + legend([{ color: K.A, label: 'pg_losses1 = −A·ρ' }, { color: K.kl, label: 'pg_losses2 = −A·clip(ρ)' }, { color: K.now, label: 'max of the two (what PPO minimises)' }]);
      $('#cl-r', el).innerHTML = `<div class="big">ρ ${A > 0 ? '>' : '<'} ${(A > 0 ? 1 + e : 1 - e).toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">is where the yellow line goes flat</span></div>
        <p>${A > 0 ? 'A good token. Below 1 + ε the loss falls as the ratio rises, so gradient descent raises the probability. Beyond 1 + ε the clamped branch is the larger one and it is flat: no more push this batch.' : 'A bad token. Above 1 − ε the loss rises with the ratio, so the update lowers the probability. Below 1 − ε the clamped branch takes over and is flat.'}</p>
        <p>On the other side the yellow line follows the unclipped loss for every ratio. A token that moved the <i>wrong</i> way, however far, keeps its full gradient. That asymmetry is the “pessimistic” bound.</p>`;
      void flat;
    }
    $('#cl-e', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ GAE lambda, measured (6.4.1)
  function gaeW() {
    const el = $('#w-gae'), G = N.gae; if (!el || !G) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Measure" data-seg="m"></div></div><div class="single"><div class="scroll"></div></div>
      ${legend([{ color: K.V, label: 'good value head, noisy: V = x + N(0, 0.15²)' }, { color: K.kl, label: 'value head too cautious: V = 0.6 x + N(0, 0.05²)' }, { color: K.grey, label: 'untrained value head: V = 0' }])}
      <p class="src">Toy token chain of ${G.L} tokens, ${G.episodes.toLocaleString('en-US')} episodes: each token moves a hidden quality x by N(0, 0.1²), the reward at the end is the final x, the true advantage of a token is its own move. γ = 1. The dashed line marks λ = 0.95, the common default. <code>checks/ch06b_numbers.py</code>.</p>`);
    const metric = seg(el, 'm', [['snr', 'Signal-to-noise of the advantage'], ['carry', 'Share of the true advantage carried (1 = unbiased)'], ['noise', 'Noise variance']], () => draw());
    const cases = [['noisy value', K.V], ['shrunk value', K.kl], ['untrained value', K.grey]];
    function draw() {
      const m = metric();
      const top = m === 'snr' ? 0.7 : m === 'carry' ? 1.1 : 0.32;
      $('.scroll', el).innerHTML = chart(Object.assign({ W: 900, H: 360 }, cw(el), { xr: [0, 1], xticks: [0, 0.2, 0.4, 0.6, 0.8, 0.95, 1], yr: [0, top],
        yticks: m === 'snr' ? [0, 0.2, 0.4, 0.6] : m === 'carry' ? [0, 0.25, 0.5, 0.75, 1] : [0, 0.1, 0.2, 0.3], xlabel: 'λ', ylabel: m === 'snr' ? 'signal-to-noise' : m === 'carry' ? 'share carried' : 'noise variance',
        series: cases.map(c => ({ pts: G.cases[c[0]].rows.map(r => [r.lam, r[m]]), color: c[1], points: true, width: 2.2 })), vlines: [{ x: 0.95, label: '', color: '#777' }],
        aria: 'GAE quality against lambda' }));
    }
    draw();
  }

  // ------------------------------------------------------------------ clip fraction against gradient steps (6.4.2)
  function clipFrac() {
    const el = $('#w-clipfrac'), R = N.clip; if (!el || !R) return;
    body(el, `<div class="split"><div class="scroll">${chart({ W: 660, H: 340, xlog: true, xr: [1, 16], xticks: [1, 2, 4, 8, 16], yr: [0, 0.35], yticks: [0, 0.1, 0.2, 0.3], xlabel: 'gradient steps per batch (minibatches, one pass)', ylabel: 'clip fraction',
      series: [{ pts: R.map(r => [r.steps, r.clip_frac]), color: K.kl, points: true, width: 2.4 }], aria: 'Clip fraction against gradient steps per batch' })}</div>
      <div class="readout"><div class="big">${R[0].clip_frac.toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">clip fraction with one gradient step per batch</span></div><dl>
      ${R.map(r => `<dt>${r.steps} step${r.steps > 1 ? 's' : ''}</dt><dd>clip ${r.clip_frac.toFixed(3)} · KL ${r.kl.toFixed(4)}</dd>`).join('')}</dl>
      <p>A soft-max policy over 50 tokens for 32 prompts, a batch of 1,024 samples split into that many minibatches, ε = 0.2, 20 seeds. The first minibatch is always exactly on-policy, so with one step nothing can be clipped. <code>checks/ch06b_numbers.py</code>.</p></div></div>`);
  }

  // ------------------------------------------------------------------ group contrast (exercises 1, 3, 4)
  function contrast() {
    const el = $('#w-contrast'); if (!el) return;
    body(el, `<div class="row"><label for="ct-p">Chance a completion is right, p <input id="ct-p" type="range" min="0" max="1" step="0.01" value="0.8"><output id="ct-p-o">0.80</output></label>
      <label for="ct-g">Group size G <input id="ct-g" type="range" min="2" max="32" step="1" value="8"><output id="ct-g-o">8</output></label></div>
      <div class="split"><div class="scroll" id="ct-c"></div><div class="readout" id="ct-r"></div></div>`);
    const draw = () => {
      const p = +$('#ct-p', el).value, G = +$('#ct-g', el).value;
      $('#ct-p-o', el).textContent = p.toFixed(2); $('#ct-g-o', el).textContent = G;
      const f = (q, g) => 1 - q ** g - (1 - q) ** g;
      const xs = range(101).map(i => i / 100);
      $('#ct-c', el).innerHTML = chart({ W: 660, H: 340, xr: [0, 1], xticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: pct, xlabel: 'p, the prompt’s pass rate', ylabel: 'groups with contrast',
        series: [2, 4, 8, 16].map((g, i) => ({ pts: xs.map(x => [x, f(x, g)]), color: [K.grey, K.kl, K.pol, K.good][i], width: g === G ? 3 : 1.4 })).concat([{ pts: xs.map(x => [x, f(x, G)]), color: K.now, width: 2.6 }]),
        vlines: [{ x: p, label: `p = ${p.toFixed(2)}`, color: K.now }], aria: 'Chance that a group has contrast' })
        + legend([{ color: K.grey, label: 'G = 2' }, { color: K.kl, label: 'G = 4' }, { color: K.pol, label: 'G = 8' }, { color: K.good, label: 'G = 16' }, { color: K.now, label: `your G = ${G}` }]);
      const c = f(p, G);
      $('#ct-r', el).innerHTML = `<div class="big">${pct(c)} <span style="font-size:0.5em;color:var(--muted)">of groups carry a learning signal</span></div><dl>
        <dt>All right</dt><dd>p<sup>G</sup> = ${(p ** G).toFixed(3)}</dd><dt>All wrong</dt><dd>(1 − p)<sup>G</sup> = ${((1 - p) ** G).toFixed(3)}</dd>
        <dt>Contrast</dt><dd>1 − p<sup>G</sup> − (1 − p)<sup>G</sup> = ${c.toFixed(3)}</dd></dl>
        <p>For one prompt with pass rate p. Over a data set, average this over the prompts’ pass rates: a set where most prompts are always solved or never solved wastes most groups whatever G is.</p>`;
    };
    ['p', 'g'].forEach(k => { $(`#ct-${k}`, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ exercise charts (folded)
  function ex1() {
    const el = $('#c-ex1'), g = TOY.configs && TOY.configs.grpo; if (!el || !g) return;
    const x = g.correctness.map((_, i) => i + 1), sm = (a, w = 5) => a.map((_, i) => { const s = a.slice(Math.max(0, i - w + 1), i + 1); return s.reduce((p, v) => p + v, 0) / s.length; });
    body(el, `<div class="single"><div class="scroll">${chart(Object.assign({ W: 900, H: 340 }, cw(el), { xr: [0, x.length], xticks: [0, 50, 100, 150, 200], yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], xlabel: 'rollout step (4 prompts × 8 rollouts)', ylabel: 'mean over the step',
      series: [{ pts: x.map((v, i) => [v, sm(g.correctness)[i]]), color: K.good, width: 2.4 }, { pts: x.map((v, i) => [v, sm(g.format)[i]]), color: K.r, width: 2 }, { pts: x.map((v, i) => [v, sm(g.binary)[i]]), color: K.pol, width: 2 }, { pts: x.map((v, i) => [v, sm(g.contrast)[i]]), color: K.samp, width: 2, dash: '6 4' }],
      aria: 'GRPO on the analogue task' }))}</div></div>${legend([{ color: K.good, label: 'avg_correctness' }, { color: K.r, label: 'avg_format' }, { color: K.pol, label: 'avg_binary' }, { color: K.samp, label: 'groups with contrast' }])}
      <p class="src">Mean of ${TOY.seeds} seeds, 5-step moving average. <code>checks/ch06b_toy_rl.py</code>; log <code>data/ch06b-toy-rl-2026-11-29.txt</code>.</p>`);
  }
  function ex2() {
    const el = $('#c-ex2'), C2 = TOY.configs; if (!el || !C2) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="x axis" data-seg="x"></div></div><div class="single"><div class="scroll"></div></div>
      ${legend([{ color: K.grey, label: 'REINFORCE: 8 prompts × 1' }, { color: K.V, label: 'RLOO: 4 prompts × 8' }, { color: K.pol, label: 'GRPO: 4 prompts × 8' }])}`);
    const xs = seg(el, 'x', [['step', 'per rollout step'], ['samples', 'per completion sampled']], () => draw());
    const sm = (a, w = 5) => a.map((_, i) => { const s = a.slice(Math.max(0, i - w + 1), i + 1); return s.reduce((p, v) => p + v, 0) / s.length; });
    function draw() {
      const per = xs() === 'samples';
      const ser = [['reinforce', K.grey], ['rloo', K.V], ['grpo', K.pol]].map(([k, c]) => ({ pts: C2[k].correctness.map((v, i) => [per ? C2[k].samples[i] : i + 1, sm(C2[k].correctness)[i]]), color: c, width: 2.3 }));
      $('.scroll', el).innerHTML = chart(Object.assign({ W: 900, H: 340 }, cw(el), { xr: per ? [0, 6400] : [0, 200], xticks: per ? [0, 1600, 3200, 4800, 6400] : [0, 50, 100, 150, 200], yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1],
        xlabel: per ? 'completions sampled' : 'rollout step', ylabel: 'avg_correctness', series: ser, aria: 'Three estimators' }));
    }
    draw();
  }
  function ex3() {
    const el = $('#c-ex3'), S = TOY.sweeps; if (!el || !S) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Knob" data-seg="k"></div></div><div class="single"><div class="scroll"></div></div><div class="tablewrap" id="ex3-t"></div>`);
    const knob = seg(el, 'k', [['num_rollouts', 'num_rollouts'], ['num_rollouts_matched', 'num_rollouts, 32 completions per step'], ['temperature', 'temperature'], ['format_weight', 'format_weight'], ['data_size', 'data.size']], () => draw());
    const cols = [K.grey, K.kl, K.pol, K.good];
    function draw() {
      const rows = S[knob()];
      $('.scroll', el).innerHTML = chart(Object.assign({ W: 900, H: 320 }, cw(el), { xr: [0, 200], xticks: [0, 50, 100, 150, 200], yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], xlabel: 'rollout step', ylabel: 'avg_correctness',
        series: rows.map((r, i) => ({ pts: r.correctness.map((v, j) => [j + 1, v]), color: cols[i % 4], width: 2.2 })), aria: 'Sweep' })) + legend(rows.map((r, i) => ({ color: cols[i % 4], label: `${knob().replace('_matched', '')} = ${r.v}` })));
      $('#ex3-t', el).innerHTML = `<table class="data"><thead><tr><th>${knob().replace('_matched', '')}</th><th>avg_correctness, last 20 steps</th><th>avg_format</th><th>contrast, first 10 steps</th><th>contrast, last 20</th></tr></thead><tbody>${
        rows.map(r => `<tr><td>${r.v}</td><td>${r.final.toFixed(3)} ± ${r.se.toFixed(3)}</td><td>${r.format.toFixed(3)}</td><td>${pct(r.contrast_first10)}</td><td>${pct(r.contrast_last20)}</td></tr>`).join('')}</tbody></table>`;
    }
    draw();
  }
  function ex4() {
    const el = $('#c-ex4'), g = GSM.train, t = GSM.test; if (!el || !g) return;
    const G = g.G;
    body(el, `<div class="single"><div class="scroll">${chart(Object.assign({ W: 900, H: 330 }, cw(el), { xr: [1, 32], xticks: [1, 2, 4, 8, 16, 32], xlog: true, yr: [0, 0.8], yticks: [0, 0.2, 0.4, 0.6, 0.8], yfmt: pct, xlabel: 'group size G (log scale)', ylabel: 'groups with contrast',
      series: [{ pts: G.map((x, i) => [x, g.contrast_exact[i]]), color: K.pol, width: 2.4 }, { pts: G.map((x, i) => [x, g.contrast_formula[i]]), color: K.pol, width: 1.4, dash: '5 4' }, { pts: G.map((x, i) => [x, t.contrast_exact[i]]), color: K.r, width: 2.2 }],
      aria: 'Group contrast for Qwen3-0.6B on GSM8K' }))}</div></div>${legend([{ color: K.pol, label: 'train split, drawn from the logged completions' }, { color: K.pol, label: 'train, formula 1 − p^G − (1 − p)^G (dashed)' }, { color: K.r, label: 'test split' }])}
      <div class="bars" style="margin-top:16px">${g.hist_p.map((n, i) => `<div class="b"><span>${i < 10 ? `p ${(i / 10).toFixed(1)}–${((i + 1) / 10).toFixed(1)}` : 'p = 1'}</span><span><i style="width:${(100 * n / Math.max(...g.hist_p)).toFixed(1)}%;background:${i === 10 || i === 0 ? K.bad : K.good}"></i></span><span>${n}</span></div>`).join('')}</div>
      <p class="src">Pass rate of each of the ${g.prompts.toLocaleString('en-US')} GSM8K training prompts over its 100 logged Qwen3-0.6B completions (temperature 1, thinking mode). Red: prompts in the first and last bins. <code>checks/ch06b_gsm8k_contrast.py</code>.</p>`);
  }
  function boxRuns() {
    const el = $('#c-box'), B = D.box; if (!el) return;
    if (!B) { body(el, '<p class="src">No run of the repository’s configs finished on the shared GPU box for this page; see the text.</p>'); return; }
    const ks = Object.keys(B), cols = { grpo: K.pol, rloo: K.V, reinforce: K.grey };
    body(el, `<div class="single"><div class="scroll">${chart(Object.assign({ W: 900, H: 320 }, cw(el), { xr: [0, 20], xticks: [0, 5, 10, 15, 20], yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], xlabel: 'rollout step', ylabel: 'avg_correctness',
      series: ks.map(k => ({ pts: B[k].steps.map((s, i) => [i + 1, s.avg_correctness]), color: cols[k], points: true, width: 2.2 })), aria: 'Real runs' }))}</div></div>${legend(ks.map(k => ({ color: cols[k], label: `${k}, ${B[k].steps.length} steps` })))}`);
  }

  function all() { agg(); async_(); tis(); table4(); center(); clipObj(); gaeW(); clipFrac(); contrast(); ex1(); ex2(); ex3(); ex4(); boxRuns(); }
  try { all(); } catch (e) { console.error('[ch06b widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details.answer').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
