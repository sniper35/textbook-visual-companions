/* Lambert, RLHF, Chapter 5 — interactive figures and measured charts. Data: window.CH05 (assets/ch05-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH05 || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD',
    lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1', white: '#dddddd' };
  const sig = z => 1 / (1 + Math.exp(-z));
  const softplus = z => (z > 30 ? z : Math.log1p(Math.exp(z)));
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.0004 ? '−' : '') + Math.abs(v).toFixed(3);
  const pct = v => (100 * v).toFixed(1) + '%';
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const cw = el => (el.closest('details') ? { W: 560, H: 320, R: 34, L: 56 } : null);
  const range = n => Array.from({ length: n }, (_, i) => i);
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  const pending = (el, what) => body(el, `<p class="src">${what} has not been measured yet: run <code>checks/ch05_box_rm.py</code> on the box, then <code>checks/ch05_bt.py</code>.</p>`);

  // ------------------------------------------------------------------ the Bradley-Terry loss (eq. 13-18, 22)
  function btLoss() {
    const el = $('#w-bt'); if (!el) return;
    body(el, `
      <div class="row">
        <label for="bt-c"><span>score of y<sub>c</sub></span> <input id="bt-c" type="range" min="-3" max="3" step="0.05" value="1.2"><output id="bt-c-out">1.20</output></label>
        <label for="bt-r"><span>score of y<sub>r</sub></span> <input id="bt-r" type="range" min="-3" max="3" step="0.05" value="0.4"><output id="bt-r-out">0.40</output></label>
        <label for="bt-m">margin m <input id="bt-m" type="range" min="0" max="4" step="1" value="0"><output id="bt-m-out">0</output></label>
      </div>
      <div class="split"><div class="scroll" id="bt-chart"></div><div class="readout" id="bt-out"></div></div>`);
    const v = id => +$(id, el).value;
    function draw() {
      const rc = v('#bt-c'), rr = v('#bt-r'), m = v('#bt-m'), d = rc - rr, p = sig(d);
      $('#bt-c-out', el).textContent = rc.toFixed(2); $('#bt-r-out', el).textContent = rr.toFixed(2); $('#bt-m-out', el).textContent = String(m);
      const pts = f => range(241).map(i => { const x = -6 + i * 0.05; return [x, f(x)]; });
      const series = [{ pts: pts(x => softplus(-x)), color: K.gold, width: 2.6, label: 'eq. 17 = eq. 18', labelAt: [-2.6, softplus(2.6)], anchor: 'start', dx: 8, dy: -4 }];
      if (m > 0) series.push({ pts: pts(x => softplus(m - x)), color: K.lav, width: 2.2, dash: '6 4', label: `margin m = ${m} (eq. 22)`, labelAt: [m - 0.2, softplus(0.2)], anchor: 'start', dx: 10, dy: -10 });
      series.push({ pts: [[d, softplus(-d)]], color: K.yellow, points: true, width: 0 });
      if (m > 0) series.push({ pts: [[d, softplus(m - d)]], color: K.lav, points: true, width: 0 });
      $('#bt-chart', el).innerHTML = chart({ W: 660, H: 380, xr: [-6, 6], yr: [0, 6], xticks: [-6, -4, -2, 0, 2, 4, 6], yticks: [0, 1, 2, 3, 4, 5, 6],
        xlabel: 'Δ = chosen score − rejected score', ylabel: 'loss', series, vlines: [{ x: d, label: `Δ = ${f2(d)}`, color: K.yellow }], aria: 'Bradley-Terry loss against the score gap' });
      $('#bt-out', el).innerHTML = `<div class="big">${f3(p)} <span style="font-size:0.5em;color:var(--muted)">P(y<sub>c</sub> ≻ y<sub>r</sub>) = σ(Δ)</span></div><dl>
        <dt>Loss, eq. 17: −log σ(Δ)</dt><dd>${f3(-Math.log(p))}</dd>
        <dt>Loss, eq. 18: log(1 + e<sup>−Δ</sup>)</dt><dd>${f3(softplus(-d))}</dd>
        <dt>Gradient on r(y<sub>c</sub>), on r(y<sub>r</sub>)</dt><dd>${f3(-(1 - p))}, ${f3(1 - p)}</dd>
        ${m > 0 ? `<dt>Margin loss, eq. 22</dt><dd>${f3(softplus(m - d))}, gradient ${f3(-(1 - sig(d - m)))} on r(y<sub>c</sub>)</dd>` : ''}</dl>
        <p>Move both scores together and nothing changes: only Δ enters. ${d < 0 ? 'The pair is ranked the wrong way, and the gradient is close to its largest value, 1.' : d > 3 ? 'The pair is ranked right by a wide gap; the gradient has almost vanished, so this pair barely trains the model any more.' : 'The loss keeps pulling the two scores apart, more gently as the gap grows.'}
        ${m > 0 ? ` With a margin the loss treats Δ as if it were ${m} smaller: a gap of ${m} now costs what a gap of 0 cost before, so pairs that people rated far apart are pushed further apart.` : ''}</p>`;
    }
    ['#bt-c', '#bt-r', '#bt-m'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ E[P] against E[log P] (p. 41)
  function meanP() {
    const el = $('#w-meanp'); if (!el) return;
    body(el, `
      <div class="row"><label for="mp-k"><span>wins of y<sub>1</sub> in 10 comparisons</span> <input id="mp-k" type="range" min="1" max="9" step="1" value="7"><output id="mp-k-out">7</output></label></div>
      <div class="split"><div class="scroll" id="mp-chart"></div><div class="readout" id="mp-out"></div></div>`);
    function draw() {
      const k = +$('#mp-k', el).value, n = 10;
      $('#mp-k-out', el).textContent = String(k);
      const xs = range(201).map(i => -5 + i * 0.05);
      const ll = xs.map(x => [x, (k * Math.log(sig(x)) + (n - k) * Math.log(sig(-x))) / n]);
      const mp = xs.map(x => [x, (k * sig(x) + (n - k) * sig(-x)) / n]);
      const lo = Math.min(...ll.map(p => p[1])), hi = Math.max(...ll.map(p => p[1]));
      const scale = ([x, y]) => [x, (y - lo) / (hi - lo)];                     // both drawn on 0..1 for comparison
      const mlo = Math.min(...mp.map(p => p[1])), mhi = Math.max(...mp.map(p => p[1]));
      const scale2 = ([x, y]) => [x, mhi > mlo ? (y - mlo) / (mhi - mlo) : 0.5];
      const dhat = Math.log(k / (n - k));
      $('#mp-chart', el).innerHTML = chart({ W: 660, H: 360, xr: [-5, 5], yr: [0, 1.05], xticks: [-4, -2, 0, 2, 4], yticks: [0, 0.5, 1], yfmt: v => (v === 1 ? 'max' : v === 0 ? 'min' : ''),
        xlabel: 'score gap Δ of y₁ over y₂', ylabel: 'objective (rescaled)',
        series: [{ pts: ll.map(scale), color: K.gold, width: 2.6 }, { pts: mp.map(scale2), color: K.grey, width: 2.2, dash: '6 4' }],
        vlines: [{ x: dhat, label: `ln(${k}/${n - k}) = ${f2(dhat)}`, color: K.gold }], aria: 'Mean log-likelihood and mean probability against the score gap' }) +
        legend([{ color: K.gold, label: 'mean log-probability, eq. 16' }, { color: K.grey, label: 'mean probability' }]);
      $('#mp-out', el).innerHTML = `<div class="big">σ(${f2(dhat)}) = ${(k / n).toFixed(2)}</div><dl>
        <dt>Log-likelihood peaks at</dt><dd>Δ = ln(${k}/${n - k}) = ${f2(dhat)}, so the model says y<sub>1</sub> wins ${k} times in ${n}: what was observed</dd>
        <dt>Mean probability peaks at</dt><dd>${k > 5 ? 'Δ → +∞: it claims y<sub>1</sub> always wins' : k < 5 ? 'Δ → −∞: it claims y<sub>2</sub> always wins' : 'nowhere: it is flat at 0.5'}</dd></dl>
        <p>The mean probability is a straight line in σ(Δ), so it is maximised at an end: it rewards certainty. The log punishes a confident mistake without limit, which is what keeps the fitted probability calibrated. This is the book’s remark on p. 41 in one pair.</p>`;
    }
    $('#mp-k', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ the synthetic reward model (measured, numpy)
  function synth() {
    const el = $('#w-synth'), S = D.synthetic; if (!el || !S) return;
    const LR = [['0.002', K.teal], ['0.01', K.gold], ['0.05', K.red]];
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Measure" data-seg="m"></div></div><div class="single"><div class="scroll"></div></div>
      ${legend(LR.map(([lr, c]) => ({ color: c, label: `learning rate ${lr}` })).concat([{ color: '#777', label: 'the true score (accuracy and loss panels)' }]))}
      <p class="src">Solid: the 4,000 held-out pairs. Dotted (margin panel): the 1,000 training pairs. ${S.D} random features, Adam, batches of ${S.batch}, four passes over the same 1,000 pairs. <code>checks/ch05_bt.py</code>, log <code>data/ch05-bt-2026-11-29.txt</code>.</p>`);
    const m = seg(el, 'm', [['val_loss', 'Held-out loss'], ['val_acc', 'Held-out accuracy'], ['margin', 'Margin']], draw);
    function draw() {
      const k = m(), series = [];
      LR.forEach(([lr, c]) => {
        const run = S.runs[lr];
        if (k === 'margin') {
          series.push({ pts: run.map(r => [r.epoch, r.val_margin]), color: c, width: 2.3 });
          series.push({ pts: run.map(r => [r.epoch, r.train_margin]), color: c, width: 1.6, dash: '2 4' });
        } else series.push({ pts: run.map(r => [r.epoch, r[k]]), color: c, width: 2.3 });
      });
      const ax = k === 'val_loss' ? { yr: [0.5, 2.0], yticks: [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2], ylabel: 'held-out loss', hl: [{ y: S.true_val_loss, label: `true score: ${S.true_val_loss.toFixed(3)}`, color: '#888' }, { y: Math.log(2), label: 'untrained: ln 2', color: '#555', left: true }] }
        : k === 'val_acc' ? { yr: [0.5, 0.8], yticks: [0.5, 0.6, 0.7, 0.8], ylabel: 'held-out accuracy', yfmt: v => Math.round(100 * v) + '%', hl: [{ y: S.true_val_acc, label: `true score: ${pct(S.true_val_acc)}`, color: '#888' }] }
          : { yr: [0, 4], yticks: [0, 1, 2, 3, 4], ylabel: 'mean r(y_c) − r(y_r)', hl: [] };
      $('.scroll', el).innerHTML = chart(Object.assign({ W: 900, H: 380, xr: [0, 4], xticks: [0, 1, 2, 3, 4], xlabel: 'epochs over the 1,000 training pairs', series, hlines: ax.hl,
        vlines: [{ x: 1, label: 'one epoch', color: '#666' }], aria: 'Synthetic Bradley-Terry training curves' }, ax));
    }
    draw();
  }

  // ------------------------------------------------------------------ ORM aggregation (p. 51)
  function agg() {
    const el = $('#w-agg'); if (!el) return;
    const PRE = { fig16: [0.92, 0.88, 0.95, 0.99, 0.97, 0.94], weak: [0.95, 0.96, 0.31, 0.97, 0.98, 0.97], late: [0.90, 0.91, 0.90, 0.62, 0.41, 0.35], long: [0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97, 0.97] };
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Example" data-seg="pre"></div>
      <label for="ag-t">threshold τ <input id="ag-t" type="range" min="0.1" max="0.9" step="0.05" value="0.5"><output id="ag-t-out">0.50</output></label>
      <label for="ag-m">last m <input id="ag-m" type="range" min="1" max="6" step="1" value="3"><output id="ag-m-out">3</output></label></div>
      <div class="split"><div class="scroll" id="ag-chart"></div><div class="readout" id="ag-out"></div></div>`);
    const pre = seg(el, 'pre', [['fig16', 'fig. 16'], ['weak', 'one weak token'], ['late', 'falls at the end'], ['long', '20 confident tokens']], draw);
    function draw() {
      const p = PRE[pre()], tau = +$('#ag-t', el).value, mm = +$('#ag-m', el).value, T = p.length;
      $('#ag-t-out', el).textContent = tau.toFixed(2); $('#ag-m-out', el).textContent = String(mm);
      const mean = p.reduce((a, b) => a + b, 0) / T, mn = Math.min(...p), prod = p.reduce((a, b) => a * b, 1), last = p.slice(-mm).reduce((a, b) => a + b, 0) / Math.min(mm, T);
      const lg = p.map(q => Math.log(q / (1 - q))), eq20 = sig(lg.reduce((a, b) => a + b, 0) / T), flag = p.some(q => q < tau);
      const bw = 560 / T;
      let svg = `<svg viewBox="0 0 660 330" role="img" aria-label="Per-token correctness probabilities">`;
      svg += `<line x1="50" x2="630" y1="290" y2="290" stroke="#888"/><line x1="50" x2="630" y1="${290 - 250 * tau}" y2="${290 - 250 * tau}" stroke="${K.red}" stroke-dasharray="5 5"/><text x="54" y="${284 - 250 * tau}" text-anchor="start" style="fill:${K.red}">τ = ${tau.toFixed(2)}</text>`;
      p.forEach((q, i) => { const x = 60 + i * bw, h = 250 * q, inLast = i >= T - mm; svg += `<rect x="${x}" y="${290 - h}" width="${bw * 0.7}" height="${h}" fill="${K.gold}" opacity="${inLast ? 0.85 : 0.45}"/>${T <= 8 ? `<text x="${x + bw * 0.35}" y="${282 - h}" text-anchor="middle" style="fill:${K.gold}">${q.toFixed(2)}</text>` : ''}`; });
      svg += `<text x="340" y="318" text-anchor="middle">completion tokens (brighter: the last m)</text></svg>`;
      $('#ag-chart', el).innerHTML = svg;
      $('#ag-out', el).innerHTML = `<dl>
        <dt>mean of p<sub>t</sub></dt><dd>${mean.toFixed(3)}</dd>
        <dt>σ(mean logit), eq. 20</dt><dd>${eq20.toFixed(3)}</dd>
        <dt>min (tail risk)</dt><dd>${mn.toFixed(3)}</dd>
        <dt>product = exp Σ log p<sub>t</sub></dt><dd>${prod.toFixed(3)}</dd>
        <dt>mean of the last ${mm}</dt><dd>${last.toFixed(3)}</dd>
        <dt>flag if any p<sub>t</sub> &lt; τ</dt><dd>${flag ? 'flagged' : 'not flagged'}</dd></dl>
        <p>${pre() === 'weak' ? 'One doubtful token barely moves the mean but sets the minimum and drags the product down.' : pre() === 'late' ? 'The estimate falls once the answer goes wrong. The last-m average sees it; the mean over the whole completion dilutes it.' : pre() === 'long' ? 'The product shrinks with length even when every token is confident, so it punishes long answers. Compare it with fig. 16’s six tokens.' : 'The book’s example: every rule agrees the completion looks correct, though they disagree on how sure to be.'}</p>`;
    }
    $('#ag-t', el).oninput = draw; $('#ag-m', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ comparisons per prompt (eq. 23)
  function groups() {
    const el = $('#w-groups'); if (!el) return;
    body(el, `<div class="row">
      <label for="gr-a">completions for prompt 1, K = <input id="gr-a" type="range" min="2" max="9" step="1" value="4"><output id="gr-a-out">4</output></label>
      <label for="gr-b">for prompt 2, K = <input id="gr-b" type="range" min="2" max="9" step="1" value="9"><output id="gr-b-out">9</output></label></div>
      <div class="split"><div id="gr-bars"></div><div class="readout" id="gr-out"></div></div>`);
    const C2 = k => k * (k - 1) / 2;
    function draw() {
      const a = +$('#gr-a', el).value, b = +$('#gr-b', el).value;
      $('#gr-a-out', el).textContent = a; $('#gr-b-out', el).textContent = b;
      const na = C2(a), nb = C2(b), sa = na / (na + nb);
      const row = (label, x, col) => `<div class="b"><span>${label}</span><span><i style="width:${(100 * x).toFixed(1)}%;background:${col}"></i></span><span>${(100 * x).toFixed(0)}%</span></div>`;
      $('#gr-bars', el).innerHTML = `<p class="src">Share of the loss each prompt controls</p><div class="bars">
        ${row('shuffled: prompt 1', sa, K.grey)}${row('shuffled: prompt 2', 1 - sa, K.grey)}
        ${row('grouped: prompt 1', 0.5, K.gold)}${row('grouped: prompt 2', 0.5, K.gold)}</div>`;
      $('#gr-out', el).innerHTML = `<dl><dt>Pairs from prompt 1</dt><dd>C(${a}, 2) = ${na}</dd><dt>Pairs from prompt 2</dt><dd>C(${b}, 2) = ${nb}</dd>
        <dt>Weight per pair, grouped</dt><dd>1/${na} and 1/${nb}</dd></dl>
        <p>${na === nb ? 'Equal group sizes: the two schemes agree.' : `Shuffled into the dataset one pair at a time, prompt ${nb > na ? 2 : 1} supplies ${Math.max(na, nb) / Math.min(na, nb)} times as many gradient terms, and they are all about one prompt. Averaging each prompt’s pairs first gives every prompt one vote.`}</p>`;
    }
    $('#gr-a', el).oninput = draw; $('#gr-b', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ Exercise 3 picture: the error bar of an eval
  function se() {
    const el = $('#w-se'); if (!el) return;
    body(el, `<div class="row"><label for="se-n">held-out pairs n <input id="se-n" type="range" min="1" max="7" step="1" value="4"><output id="se-n-out">200</output></label>
      <label for="se-p">measured accuracy <input id="se-p" type="range" min="0.5" max="0.95" step="0.01" value="0.70"><output id="se-p-out">0.70</output></label></div>
      <div class="split"><div class="scroll" id="se-chart"></div><div class="readout" id="se-out"></div></div>`);
    const NS = [25, 50, 100, 200, 500, 1000, 2000];
    function draw() {
      const n = NS[+$('#se-n', el).value - 1], p = +$('#se-p', el).value, s = Math.sqrt(p * (1 - p) / n);
      $('#se-n-out', el).textContent = n; $('#se-p-out', el).textContent = p.toFixed(2);
      const X = v => 40 + (v - 0.4) / 0.6 * 580;
      let svg = `<svg viewBox="0 0 660 160" role="img" aria-label="Accuracy with a two-standard-error interval">`;
      for (const v of [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]) svg += `<line x1="${X(v)}" x2="${X(v)}" y1="40" y2="110" stroke="#1d2029"/><text x="${X(v)}" y="130" text-anchor="middle">${Math.round(100 * v)}%</text>`;
      svg += `<line x1="${X(0.5)}" x2="${X(0.5)}" y1="36" y2="114" stroke="#666" stroke-dasharray="4 4"/><text x="${X(0.5) + 4}" y="32" style="fill:#888">coin flip</text>`;
      svg += `<rect x="${X(Math.max(0.4, p - 2 * s))}" y="64" width="${X(Math.min(1, p + 2 * s)) - X(Math.max(0.4, p - 2 * s))}" height="22" fill="${K.gold}" opacity="0.3"/><circle cx="${X(p)}" cy="75" r="7" fill="${K.gold}"/>`;
      svg += `<text x="340" y="154" text-anchor="middle">accuracy ± 2 standard errors</text></svg>`;
      $('#se-chart', el).innerHTML = svg;
      $('#se-out', el).innerHTML = `<div class="big">± ${(200 * s).toFixed(1)} <span style="font-size:0.5em;color:var(--muted)">points, two standard errors</span></div><dl>
        <dt>Standard error</dt><dd>√(p(1 − p)/n) = ${(100 * s).toFixed(1)} points</dd></dl>
        <p>Two reward models whose accuracies differ by less than about this much cannot be told apart by comparing their two scores. The answer below shows how to do better on the same pairs.</p>`;
    }
    $('#se-n', el).oninput = draw; $('#se-p', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ Exercise 1 (box): the companion repository's trainer
  function ex1() {
    const el = $('#c-ex1'), B = D.box_bt; if (!el) return;
    if (!B) { pending(el, 'Experiment 1'); return; }
    const RUNS = [['lr=5e-06', 'lr 5e-6', K.teal], ['lr=5e-05', 'lr 5e-5 (config)', K.gold], ['lr=0.0005', 'lr 5e-4', K.red], ['samples=500', '500 pairs, lr 5e-5', K.lav]].filter(r => B.runs[r[0]]);
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Measure" data-seg="m"></div></div><div class="single"><div class="scroll"></div></div>${legend(RUNS.map(r => ({ color: r[2], label: r[1] })).concat(D.box_bt_full ? [{ color: K.teal, label: 'lr 5e-6, every weight trained (dashed)' }] : []))}`);
    const m = seg(el, 'm', [['val/reward_margin', 'Validation margin'], ['val/accuracy', 'Validation accuracy'], ['val/loss', 'Validation loss']], draw);
    function draw() {
      const k = m();
      const series = RUNS.map(([key, , col]) => ({ pts: B.runs[key].log.filter(r => r[k] !== undefined && r.step !== null).map(r => [r.step, r[k]]), color: col, width: 2.2, points: true }));
      const FULL = D.box_bt_full && D.box_bt_full.runs['lr=5e-06'];
      if (FULL) series.push({ pts: FULL.log.filter(r => r[k] !== undefined && r.step !== null).map(r => [r.step, r[k]]), color: K.teal, width: 1.6, dash: '5 4' });
      const ys = series.flatMap(s => s.pts.map(p => p[1]));
      const lo = Math.min(...ys), hi = Math.max(...ys);
      const ax = k === 'val/accuracy' ? { yr: [0.4, 0.85], yticks: [0.4, 0.5, 0.6, 0.7, 0.8], yfmt: v => Math.round(100 * v) + '%' }
        : { yr: [Math.floor(lo * 2) / 2, Math.ceil(hi * 2) / 2 || 1], yticks: null };
      if (!ax.yticks) { ax.yticks = []; const st = (ax.yr[1] - ax.yr[0]) > 6 ? 2 : (ax.yr[1] - ax.yr[0]) > 2 ? 1 : 0.5; for (let v = ax.yr[0]; v <= ax.yr[1] + 1e-9; v += st) ax.yticks.push(+v.toFixed(2)); }
      const xmax = Math.max(...series.flatMap(s => s.pts.map(p => p[0])));
      $('.scroll', el).innerHTML = chart(Object.assign({ W: 900, H: 360 }, cw(el), { xr: [0, xmax], xticks: [0, 25, 50, 75, 100].filter(v => v <= xmax + 1), xlabel: 'optimizer steps (16 pairs each)',
        ylabel: k.replace('val/', 'validation ').replace('reward_margin', 'margin'), series, hlines: k === 'val/accuracy' ? [{ y: 0.5, label: 'chance', color: '#666' }] : [], aria: 'Experiment 1 validation curves' }, ax));
    }
    draw();
    const t = $('#t-ex1');
    if (t) {
      const P = B.paired_vs_default || {};
      const rows = RUNS.map(([key, label]) => { const h = B.runs[key].heldout, pd = P[key]; return `<tr><td>${label}</td><td>${(B.runs[key].seconds / 60).toFixed(1)} min</td><td>${pct(h.accuracy)} ± ${(100 * h.se).toFixed(1)}</td><td>${f2(h.mean_margin)}</td><td>${pd ? `${(100 * pd.diff).toFixed(1)} ± ${(100 * pd.se).toFixed(1)}` : 'n/a'}</td></tr>`; });
      const FU = D.box_bt_full && D.box_bt_full.runs['lr=5e-06'];
      if (FU) rows.push(`<tr><td>lr 5e-6, all weights</td><td>${(FU.seconds / 60).toFixed(1)} min</td><td>${pct(FU.heldout.accuracy)} ± ${(100 * FU.heldout.se).toFixed(1)}</td><td>${f2(FU.heldout.mean_margin)}</td><td>n/a</td></tr>`);
      if (B.untrained) rows.push(`<tr><td>untrained (fresh head)</td><td>n/a</td><td>${pct(B.untrained.accuracy)} ± ${(100 * B.untrained.se).toFixed(1)}</td><td>${f2(B.untrained.mean_margin)}</td><td>${P.untrained ? `${(100 * P.untrained.diff).toFixed(1)} ± ${(100 * P.untrained.se).toFixed(1)}` : 'n/a'}</td></tr>`);
      if (B.baseline_longer_wins) rows.push(`<tr><td>“longer wins”, no model</td><td>n/a</td><td>${pct(B.baseline_longer_wins.accuracy)} ± ${(100 * B.baseline_longer_wins.se).toFixed(1)}</td><td>n/a</td><td>${P.longer_wins ? `${(100 * P.longer_wins.diff).toFixed(1)} ± ${(100 * P.longer_wins.se).toFixed(1)}` : 'n/a'}</td></tr>`);
      t.innerHTML = `<table class="data"><thead><tr><th>Reward model</th><th>Time</th><th>Held-out</th><th>Margin</th><th>vs lr 5e-5</th></tr></thead><tbody>${rows.join('')}</tbody></table>`;
    }
  }

  // ------------------------------------------------------------------ Exercise 2 (box): ORM and PRM
  function ex2() {
    const t2 = $('#t-ex2');
    if (t2) {
      const rowsO = [['box_orm', '200 prompts × 8 rollouts'], ['box_orm_big', '800 prompts × 16 rollouts']].filter(r => D[r[0]]).map(([k, lab]) => {
        const R = D[k], last = R.log.filter(r => r['val/top1_accuracy'] !== undefined).at(-1) || {};
        return `<tr><td>${lab}<br><small>${(R.seconds / 60).toFixed(1)} min</small></td><td>${R.val_prompts} prompts, ${R.val_rollouts} rollouts; ${pct(R.val_correct_rate)} correct</td><td>${pct(last['val/top1_accuracy'])} / ${pct(R.random_pick_top1)}</td><td>${last['val/pairwise_accuracy'] !== undefined ? pct(last['val/pairwise_accuracy']) : 'n/a'}</td></tr>`; });
      t2.innerHTML = `<table class="data"><thead><tr><th>ORM run</th><th>Validation</th><th>Top pick correct: ORM / random</th><th>Correct above wrong</th></tr></thead><tbody>${rowsO.join('')}</tbody></table>`;
    }
    const el = $('#c-ex2o'), O = D.box_orm_big || D.box_orm; if (el) {
      if (!O) pending(el, 'The ORM run');
      else {
        const tr = O.traces || [];
        const series = tr.map(x => ({ pts: x.p.map((p, i) => [i + 1, p]), color: x.correct ? K.green : K.red, width: 1.8 }));
        const T = Math.max(1, ...tr.map(x => x.p.length));
        body(el, `<div class="single"><div class="scroll">${chart(Object.assign({ W: 900, H: 330 }, cw(el), { xr: [1, T], xticks: [1, Math.round(T / 4), Math.round(T / 2), Math.round(3 * T / 4), T], yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1],
          xlabel: 'completion token', ylabel: 'ORM: P(ends correct)', series, aria: 'ORM per-token probabilities on two validation rollouts' }))}</div></div>
          ${legend([{ color: K.green, label: 'a correct rollout' }, { color: K.red, label: 'a wrong rollout of the same prompt' }])}`);
      }
    }
    const el2 = $('#c-ex2p'), Pm = D.box_prm; if (el2) {
      if (!Pm) pending(el2, 'The PRM run');
      else if (Pm.trace) {
        const tr = Pm.trace;
        body(el2, `<div class="tablewrap"><table class="data"><thead><tr><th>#</th><th style="text-align:left">Step (start)</th><th>Grade</th><th>P(−1)</th><th>P(+1)</th></tr></thead><tbody>${
          tr.steps.map((s, i) => `<tr><td>${i + 1}</td><td style="font-size:0.82em;white-space:normal;text-align:left;min-width:14em">${s.slice(0, 110).replace(/&/g, '&amp;').replace(/</g, '&lt;')}${s.length > 110 ? '…' : ''}</td><td>${tr.labels[i] > 0 ? '+1' : tr.labels[i] < 0 ? '−1' : '0'}</td>${['-1', '1'].map(c => `<td>${tr.probs[i][c].toFixed(2)}</td>`).join('')}</tr>`).join('')
        }</tbody></table></div>`);
      }
    }
  }

  function ex2conf() {
    const t = $('#t-ex2p'), Pm = D.box_prm; if (!t || !Pm || !Pm.confusion_true_by_pred) return;
    const M = Pm.confusion_true_by_pred, names = ['−1 (wrong)', '0 (neutral)', '+1 (right)'];
    const tot = M.flat().reduce((a, b) => a + b, 0), diag = M[0][0] + M[1][1] + M[2][2];
    const rows = M.map((r, i) => { const n = r.reduce((a, b) => a + b, 0); return `<tr><td>${names[i]}</td>${r.map((v, j) => `<td${i === j ? ' style="color:var(--gold)"' : ''}>${v}</td>`).join('')}<td>${n}</td><td>${pct(r[i] / n)}</td></tr>`; });
    const maj = Math.max(...M.map(r => r.reduce((a, b) => a + b, 0)));
    t.innerHTML = `<table class="data"><thead><tr><th>grade ↓ predicted →</th><th>−1</th><th>0</th><th>+1</th><th>Steps</th><th>Recall</th></tr></thead><tbody>${rows.join('')}
      <tr><td>all</td><td colspan="5">accuracy ${pct(diag / tot)} of ${tot}; always “+1”: ${pct(maj / tot)}</td></tr></tbody></table>`;
  }

  // ------------------------------------------------------------------ Exercise 3: how many pairs
  function ex3() {
    const el = $('#c-ex3'), E = D.eval_size; if (!el || !E) return;
    const ns = Object.keys(E.rank).map(Number);
    const ser = (k, col, dash) => ({ pts: ns.map(n => [n, E.rank[n][k]]), color: col, width: 2.3, points: true, dash });
    body(el, `<div class="single"><div class="scroll">${chart(Object.assign({ W: 900, H: 340 }, cw(el), { xlog: true, xr: [32, 1024], xticks: [32, 64, 128, 256, 512, 1024], xfmt: v => (v === 32 ? '' : String(v)), yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: v => Math.round(100 * v) + '%',
      xlabel: 'held-out pairs (log scale); points at 50, 100, 200, 500, 1,000', ylabel: 'share of evals', series: [ser('b_ahead', K.gold), ser('sig_paired', K.green), ser('sig_unpaired', K.grey, '6 4')], aria: 'Chance of telling two reward models apart' }))}</div></div>
      ${legend([{ color: K.gold, label: 'better model scores higher' }, { color: K.green, label: 'gap > 2 s.e., paired' }, { color: K.grey, label: 'gap > 2 s.e., unpaired' }])}
      <p class="src">Two reward models with true accuracies ${E.pa} and ${E.pb} that give the same verdict on ${Math.round(100 * E.agree)}% of pairs; ${E.sims.toLocaleString('en-US')} simulated evals per size. <code>checks/ch05_bt.py</code>, section 4.</p>`);
  }

  function all() { btLoss(); meanP(); synth(); agg(); groups(); se(); ex1(); ex2(); ex2conf(); ex3(); }
  try { all(); } catch (e) { console.error('[ch05 widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details.answer').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
