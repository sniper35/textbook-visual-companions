/* Lambert, RLHF, Chapter 16 — interactive and measured figures. Data: window.CH16 (assets/ch16-data.js). */
(function () {
  'use strict';
  const { chart, rng } = Companion;
  const D = window.CH16 || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const pct = (v, d = 1) => (100 * v).toFixed(d) + '%';
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const sig = z => 1 / (1 + Math.exp(-z));
  const Phi = z => 0.5 * (1 + erf(z / Math.SQRT2));
  function erf(x) { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x); return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x)); }
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  const barsHTML = (rows, lw = '13em') => `<div class="bars">${rows.map(r => `<div class="b" style="grid-template-columns:minmax(0,min(${lw},42%)) 1fr 7.5em"><span style="color:${r.color};line-height:1.25">${r.label}</span><span style="position:relative"><i style="width:${Math.max(0, Math.min(100, 100 * r.frac)).toFixed(1)}%;background:${r.color}"></i>${r.se ? `<b style="position:absolute;top:50%;height:2px;background:#ddd;left:${(100 * Math.max(0, r.frac - 2 * r.se)).toFixed(1)}%;width:${(400 * r.se).toFixed(1)}%"></b>` : ''}</span><span>${r.text}</span></div>`).join('')}</div>`;

  // ------------------------------------------------------------------ 16.1: five scorers on the same completions
  function scorers() {
    const el = $('#w-scorers'), S = D.ro && D.ro.scorers; if (!el || !S) return;
    const rows = [['label', 'the dataset’s label (flexible extraction)', K.gold], ['last_number', 'last number after the thinking', K.green],
      ['hash', 'only “#### n” (GSM8K’s reference format)', K.orange], ['boxed', 'only \\boxed{n} (NuminaMath’s convention)', K.rose], ['answer_is', 'only “The answer is: n” (MetaMath’s)', K.red]];
    body(el, barsHTML(rows.map(([k, l, c]) => ({ label: l, color: c, frac: S[k].acc, text: pct(S[k].acc) })), '17em') +
      `<p class="src">Fraction of all 131,900 completions (1,319 questions × 100 samples) scored right by each rule. Agreement with the dataset’s label: last number ${pct(S.last_number.agree_label)}, “####” ${pct(S.hash.agree_label)}, \\boxed ${pct(S.boxed.agree_label)}, “The answer is:” ${pct(S.answer_is.agree_label)}.</p>`);
  }

  // ------------------------------------------------------------------ 16.1.1: MMLU, every method
  const METHODS = [
    ['ll_letter_0', 'log-likelihood of the letter, no examples'], ['ll_letter_5', 'log-likelihood of the letter, 5 examples'],
    ['ll_text_5', 'log-likelihood of the answer’s words (sum)'], ['ll_text_5_norm', 'log-likelihood of the words, per byte'],
    ['gen_5_prefix', 'generate after 5 examples · prefix rule'], ['gen_5_any', 'generate after 5 examples · any rule'],
    ['gen_0_prefix', 'generate, no examples · prefix rule'], ['gen_0_any', 'generate, no examples · any rule'],
    ['cot_phrase', 'Tülu 3 CoT prompt · phrase rule †'], ['cot_any', 'Tülu 3 CoT prompt · any rule †'],
  ];
  function mmlu() {
    const el = $('#w-mmlu'), M = D.mmlu; if (!el || !M) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Model" data-seg="model"></div></div><div id="mm-bars"></div>
      <p class="src">± bars are 2 standard errors over questions. † First ${M.n_gen} of the ${M.n} questions; greedy decoding. Chance is 25%. The post-trained model is prompted through its chat template (thinking off) for the CoT rows and with plain text everywhere else, as lm-eval-harness does by default.</p>`);
    const model = seg(el, 'model', [['base', 'Qwen3-0.6B-Base'], ['post', 'Qwen3-0.6B (post-trained)']], draw);
    function draw() {
      const m = M.models[model()], col = model() === 'base' ? K.blue : K.teal;
      $('#mm-bars', el).innerHTML = barsHTML(METHODS.filter(([k]) => m.acc[k]).map(([k, l]) => ({ label: l, color: /cot/.test(k) ? K.gold : /gen/.test(k) ? K.pink : col, frac: m.acc[k][0], se: m.acc[k][1], text: `${pct(m.acc[k][0])} ± ${(100 * m.acc[k][1]).toFixed(1)}` })), '19em');
    }
    draw();
    const t = $('#t-mmlu');
    if (t) {
      const B = M.models.base.acc, P = M.models.post.acc, r = k => `<td>${B[k] ? pct(B[k][0]) : '—'}</td><td>${P[k] ? pct(P[k][0]) : '—'}</td>`;
      t.innerHTML = `<div class="tablewrap"><table class="data"><thead><tr><th>Method</th><th>Base</th><th>Post-trained</th></tr></thead><tbody>${
        METHODS.map(([k, l]) => `<tr><td>${l}</td>${r(k)}</tr>`).join('')}</tbody></table></div>`;
    }
  }

  // ------------------------------------------------------------------ p. 195 note: the letters the examples teach
  function shots() {
    const el = $('#w-shots'), S = D.shots; if (!el || !S) return;
    const names = [['zero', 'no examples'], ['book', 'the book’s 2 examples (answers A, A)'], ['rotated', 'the same, choices rotated (answers C, B)'], ['dev5', '5 MMLU dev examples']];
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Model" data-seg="sm"></div></div><div id="sh-t"></div>`);
    const m = seg(el, 'sm', [['base', 'Qwen3-0.6B-Base'], ['post', 'Qwen3-0.6B (post-trained)']], draw);
    function cell(n, tot, hi) { const f = n / tot; return `<td style="white-space:nowrap"><span style="display:inline-block;width:${(120 * f).toFixed(0)}px;height:9px;background:${hi ? K.yellow : K.grey};margin-right:6px;vertical-align:middle"></span>${(100 * f).toFixed(1)}%</td>`; }
    function draw() {
      const M = S.models[m()], g = S.gold_hist, n = S.n;
      $('#sh-t', el).innerHTML = `<div class="tablewrap"><table class="data"><thead><tr><th>Examples in the prompt</th><th>(A)</th><th>(B)</th><th>(C)</th><th>(D)</th><th>Accuracy</th></tr></thead><tbody>
        <tr><td style="color:${K.teal}">right answer (the key)</td>${g.map(v => cell(v, n, false)).join('')}<td>—</td></tr>
        ${names.map(([k, l]) => `<tr><td>${l}</td>${M[k].pred_hist.map((v, i) => cell(v, n, (k === 'book' && i === 0) || (k === 'rotated' && (i === 2 || i === 1)))).join('')}<td>${pct(M[k].acc)}</td></tr>`).join('')}
      </tbody></table></div><p class="src">Share of the 1,000 questions on which each letter was the model’s choice (highest log-likelihood of “ (A)” … “ (D)” after the prompt). Yellow: the letters the examples’ answers used.</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ 16.2: rerun noise, explore
  function noise() {
    const el = $('#w-noise'), R = D.ro; if (!el || !R) return;
    const p = R.c.map(c => c / R.samples);
    body(el, `<div class="row">
        <label for="nz-n">Questions <input id="nz-n" type="range" min="50" max="${p.length}" step="1" value="${p.length}"><output id="nz-n-out"></output></label>
        <div class="seg" role="group" aria-label="Samples per question" data-seg="k"></div>
        <button type="button" class="btn" id="nz-go">Rerun 300 times</button></div>
      <div class="split"><div class="scroll" id="nz-chart"></div><div class="readout" id="nz-out"></div></div>`);
    const order = (() => { const g = rng(7), o = p.map((_, i) => i); for (let i = o.length - 1; i > 0; i--) { const j = g.int(i + 1); [o[i], o[j]] = [o[j], o[i]]; } return o; })();
    let runs = 0;
    const k = seg(el, 'k', [['1', '1 sample'], ['4', '4 samples'], ['16', '16 samples']], () => draw());
    function draw() {
      const n = +$('#nz-n', el).value, kk = +k(), sub = order.slice(0, n).map(i => p[i]);
      $('#nz-n-out', el).textContent = n.toLocaleString('en-US');
      const g = rng(1000 + runs), scores = [];
      for (let r = 0; r < 300; r++) { let s = 0; for (const q of sub) { let c = 0; for (let j = 0; j < kk; j++) c += g.u() < q ? 1 : 0; s += c / kk; } scores.push(s / n); }
      const mean = scores.reduce((a, v) => a + v, 0) / scores.length, sd = Math.sqrt(scores.reduce((a, v) => a + (v - mean) ** 2, 0) / (scores.length - 1));
      const pred = Math.sqrt(sub.reduce((a, q) => a + q * (1 - q), 0)) / n / Math.sqrt(kk), pbar = sub.reduce((a, v) => a + v, 0) / n;
      const qse = Math.sqrt(sub.reduce((a, q) => a + (q - pbar) ** 2, 0) / (n - 1) / n);
      const lo = 0.68, hi = 0.87, bw = 0.0025, nb = Math.round((hi - lo) / bw), hist = new Array(nb).fill(0);
      scores.forEach(v => { const b = Math.floor((v - lo) / bw); if (b >= 0 && b < nb) hist[b]++; });
      const top = Math.max(...hist);
      const series = hist.map((h, i) => ({ pts: [[lo + (i + 0.5) * bw, 0], [lo + (i + 0.5) * bw, h / top]], color: K.pink, width: 5 }));
      $('#nz-chart', el).innerHTML = chart({ W: 660, H: 300, xr: [lo, hi], xticks: [0.7, 0.75, 0.8, 0.85], xfmt: v => (100 * v).toFixed(0) + '%', yr: [0, 1.05], yticks: [], xlabel: 'score of one rerun', series,
        vlines: [{ x: mean - sd, color: K.lav }, { x: mean + sd, color: K.lav, label: '±1 sd' }], aria: 'Histogram of rerun scores' });
      $('#nz-out', el).innerHTML = `<div class="big">${(100 * sd).toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">points, sd of 300 reruns</span></div><dl>
        <dt>Formula √(Σp(1−p))/N/√k</dt><dd>${(100 * pred).toFixed(2)} points</dd>
        <dt>Question-sampling error</dt><dd>${(100 * qse).toFixed(2)} points: how much ${n.toLocaleString('en-US')} questions could misrepresent all such questions (not removed by more samples)</dd>
        <dt>Measured, all 1,319, 1 sample</dt><dd>${(100 * R.seeds.sd).toFixed(2)} points over the dataset’s 100 real reruns</dd></dl>
        <p>Reruns are drawn here from each question’s measured pass rate <i>p<sub>i</sub></i> (out of 100 real samples). Fewer questions widen the spread as 1/√<i>N</i>; more samples per question narrow it as 1/√<i>k</i>.</p>`;
    }
    $('#nz-n', el).oninput = draw;
    $('#nz-go', el).onclick = () => { runs++; draw(); };
    draw();
  }

  // ------------------------------------------------------------------ 16.2: best of K
  function curse() {
    const el = $('#w-curse'), C = D.ro && D.ro.curse; if (!el || !C) return;
    const Ks = Object.keys(C.by_K).map(Number).filter(k => k < 100).sort((a, b) => a - b);
    const pub = Ks.map(k => [k, C.by_K[k].public]), held = Ks.map(k => [k, C.by_K[k].held]);
    body(el, `<div class="single"><div class="scroll">${chart({ W: 900, H: 340, xlog: true, xr: [1, 50], xticks: Ks, xlabel: 'K, the number of equal runs tried before reporting the best', ylabel: 'score',
      yr: [0.77, 0.805], yticks: [0.77, 0.78, 0.79, 0.8], yfmt: v => (100 * v).toFixed(0) + '%',
      series: [{ pts: pub, color: K.pink, width: 2.4, points: true }, { pts: held, color: K.teal, width: 2.4, points: true }],
      hlines: [{ y: C.mean_held, label: `average run: ${pct(C.mean_held)}`, color: '#888' }], aria: 'Best of K on public questions against held-out questions' })}</div></div>
      ${legend([{ color: K.pink, label: 'the chosen run, on the public half it was chosen on' }, { color: K.teal, label: 'the same run, on the held-out half' }])}
      <p class="src">4,000 random draws of K runs out of the 100 for each K; standard errors of the means are 0.02 points or less. The held-out score of the chosen run creeps up slightly (77.5% to 78.0%) because a few of the 100 runs are a little better on both halves; the gap is what selection adds. With K = 100, the single best run of all leads by ${(100 * C.by_K['100'].gap).toFixed(1)} points.</p>`);
  }

  // ------------------------------------------------------------------ 16.2: token budget
  function budget() {
    const el = $('#w-budget'), B = D.ro && D.ro.budget; if (!el || !B) return;
    const acc = B.budgets.map((b, i) => [b, B.acc[i]]), fin = B.budgets.map((b, i) => [b, B.finished[i]]);
    body(el, `<div class="single"><div class="scroll">${chart({ W: 900, H: 340, xlog: true, xr: [256, 16384], xticks: B.budgets, xfmt: v => (v >= 1024 ? v / 1024 + 'k' : String(v)),
      yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: v => (100 * v).toFixed(0) + '%', xlabel: 'maximum tokens per completion (thinking included)', ylabel: 'fraction of completions',
      series: [{ pts: fin, color: K.grey, width: 1.8, points: true, dash: '5 4' }, { pts: acc, color: K.gold, width: 2.6, points: true }], aria: 'Accuracy against token budget' })}</div></div>
      ${legend([{ color: K.gold, label: 'scored right (finished and correct)' }, { color: K.grey, label: 'finished within the budget' }])}
      <p class="src">Each of the 131,900 completions counted with the Qwen3 tokenizer; a completion longer than the budget would have been cut off before its answer, so it is scored wrong. Mean length ${Math.round(B.mean_tokens).toLocaleString('en-US')} tokens, median ${Math.round(B.median_tokens)}.</p>`);
  }

  // ------------------------------------------------------------------ 16.2: saturation, a model
  function saturation() {
    const el = $('#w-saturation'); if (!el) return;
    body(el, `<div class="row">
        <label for="sa-t">Model ability (progress →) <input id="sa-t" type="range" min="-3" max="7" step="0.1" value="0"><output id="sa-t-out"></output></label>
        <label for="sa-m">Wrong answer keys <input id="sa-m" type="range" min="0" max="0.1" step="0.005" value="0.03"><output id="sa-m-out"></output></label></div>
      <div class="split"><div class="scroll" id="sa-chart"></div><div class="readout" id="sa-out"></div></div>`);
    const N = 500, g = rng(49), b = Array.from({ length: N }, () => 1.5 * g.n());
    const gap = 0.5;                                     // the newer model is better by 0.5 on the ability scale
    const pr = (th, j, bad) => { const p = 0.25 + 0.75 * sig(th - b[j]); return bad ? (1 - p) / 3 : p; };   // 4 choices; a wrong key rewards a wrong pick
    function stats(th, m) {
      const nb = Math.round(m * N); let acc = 0, v = 0, d = 0, vd = 0;
      for (let j = 0; j < N; j++) { const bad = j < nb, p = pr(th, j, bad), q = pr(th + gap, j, bad); acc += p; v += p * (1 - p); d += q - p; vd += p * (1 - p) + q * (1 - q); }   // difficulties are random, so the first nb items are a random set
      return { acc: acc / N, d: d / N, se: Math.sqrt(vd) / N };
    }
    function draw() {
      const th = +$('#sa-t', el).value, m = +$('#sa-m', el).value;
      $('#sa-t-out', el).textContent = th.toFixed(1); $('#sa-m-out', el).textContent = (100 * m).toFixed(1) + '%';
      const curve = [], zc = [];
      for (let x = -3; x <= 7.001; x += 0.1) { const s = stats(x, m); curve.push([x, s.acc]); zc.push([x, Math.min(1, s.d / s.se / 10)]); }
      const s = stats(th, m), s2 = stats(th + gap, m), z = s.d / s.se;
      $('#sa-chart', el).innerHTML = chart({ W: 660, H: 340, xr: [-3, 7], xticks: [-3, -1, 1, 3, 5, 7], yr: [0, 1.02], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: v => (100 * v).toFixed(0) + '%',
        xlabel: 'model ability (progress over time →)', ylabel: 'benchmark score',
        series: [{ pts: curve, color: K.gold, width: 2.6 }, { pts: zc, color: K.lav, width: 1.8, dash: '5 4' }, { pts: [[th, s.acc]], color: K.blue, points: true, width: 0 }, { pts: [[th + gap, s2.acc]], color: K.teal, points: true, width: 0 }],
        hlines: [{ y: 0.25, label: 'chance 25%', color: '#666', left: true }], vlines: [{ x: th, color: K.blue }], aria: 'Benchmark score against model ability' });
      $('#sa-out', el).innerHTML = `<div class="big">${z.toFixed(1)} <span style="font-size:0.5em;color:var(--muted)">standard errors between two models</span></div><dl>
        <dt>Older model</dt><dd style="color:${K.blue}">${pct(s.acc)}</dd><dt>Newer model (+0.5 ability)</dt><dd style="color:${K.teal}">${pct(s2.acc)}</dd>
        <dt>Gap</dt><dd>${(100 * s.d).toFixed(1)} ± ${(100 * s.se).toFixed(1)} points (paired, one sample per question)</dd>
        <dt>Ceiling</dt><dd>${pct(stats(30, m).acc)} with ${(100 * m).toFixed(1)}% wrong keys</dd></dl>
        <p>Dashed lavender: the same gap in standard errors, divided by 10. It peaks while the benchmark is mid-range and falls toward 0 near the ceiling: an equal improvement becomes invisible. A model, not data: 500 questions with difficulties drawn from a normal distribution, a logistic chance of knowing each answer, guessing among 4 choices.</p>`;
    }
    $('#sa-t', el).oninput = draw; $('#sa-m', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ 16.3: statistical power
  function power() {
    const el = $('#w-power'), R = D.ro; if (!el || !R) return;
    const p = R.c.map(c => c / R.samples), n0 = p.length;
    const shiftTo = delta => {                         // logit shift that raises the mean pass rate by delta
      const mean = d => p.reduce((a, q) => a + sig(Math.log((q + 1e-3) / (1 - q + 1e-3)) + d), 0) / n0;
      const base = mean(0); let lo = 0, hi = 5;
      for (let i = 0; i < 50; i++) { const mid = (lo + hi) / 2; if (mean(mid) - base < delta) lo = mid; else hi = mid; }
      return { d: lo, base };
    };
    body(el, `<div class="row">
        <label for="pw-d">True improvement <input id="pw-d" type="range" min="0.25" max="5" step="0.25" value="1"><output id="pw-d-out"></output></label>
        <div class="seg" role="group" aria-label="Samples per question" data-seg="pk"></div></div>
      <div class="split"><div class="scroll" id="pw-chart"></div><div class="readout" id="pw-out"></div></div>`);
    const kk = seg(el, 'pk', [['1', '1 sample per question'], ['8', '8 samples']], draw);
    function draw() {
      const delta = +$('#pw-d', el).value / 100, k = +kk();
      $('#pw-d-out', el).textContent = (100 * delta).toFixed(2) + ' points';
      const { d } = shiftTo(delta), q = p.map(x => sig(Math.log((x + 1e-3) / (1 - x + 1e-3)) + d));
      const mean = a => a.reduce((s, v) => s + v, 0) / a.length, varr = a => { const m = mean(a); return a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1); };
      const within = mean(p.map((x, i) => x * (1 - x) + q[i] * (1 - q[i]))) / k;
      const vPaired = within + varr(p.map((x, i) => q[i] - x));                 // per question, variance of (b − a)
      const vUnpaired = mean(p.map(x => x * (1 - x))) / k + varr(p) + mean(q.map(x => x * (1 - x))) / k + varr(q);   // different questions for each
      const Ns = [], powP = [], powU = [];
      for (let e = 2; e <= 4.3; e += 0.05) { const N = Math.round(10 ** e); Ns.push(N); powP.push([N, Phi(delta / Math.sqrt(vPaired / N) - 1.96)]); powU.push([N, Phi(delta / Math.sqrt(vUnpaired / N) - 1.96)]); }
      const need = v => Math.ceil(((1.96 + 0.8416) ** 2) * v / (delta * delta));
      $('#pw-chart', el).innerHTML = chart({ W: 660, H: 330, xlog: true, xr: [100, 20000], xticks: [100, 300, 1000, 3000, 10000], xfmt: v => v.toLocaleString('en-US'), yr: [0, 1], yticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yfmt: v => (100 * v).toFixed(0) + '%',
        xlabel: 'questions in the benchmark', ylabel: 'chance of detecting it', series: [{ pts: powU, color: K.grey, width: 2.2 }, { pts: powP, color: K.lav, width: 2.6 }],
        hlines: [{ y: 0.8, label: '80% power', color: '#777', left: true }], vlines: [{ x: n0, label: 'GSM8K test' }], aria: 'Power against benchmark size' });
      $('#pw-out', el).innerHTML = `<div class="big">${need(vPaired).toLocaleString('en-US')} <span style="font-size:0.5em;color:var(--muted)">questions for 80% power, paired</span></div><dl>
        <dt>Comparing totals</dt><dd>${need(vUnpaired).toLocaleString('en-US')} questions</dd>
        <dt>At GSM8K’s 1,319, paired</dt><dd>standard error ${(100 * Math.sqrt(vPaired / n0)).toFixed(2)} points, power ${pct(Phi(delta / Math.sqrt(vPaired / n0) - 1.96), 0)}</dd></dl>
        ${legend([{ color: K.lav, label: 'paired: same questions' }, { color: K.grey, label: 'totals from different questions' }])}
        <p>Model A is Qwen3-0.6B with its measured pass rate on each GSM8K question. Model B is A made better by the chosen amount, by the same shift on every question’s log-odds. Two-sided test at the 5% level.</p>`;
    }
    $('#pw-d', el).oninput = draw;
    draw();
  }

  function all() { scorers(); mmlu(); shots(); noise(); curse(); budget(); saturation(); power(); }
  try { all(); } catch (e) { console.error('[ch16 widgets]', e); }
  Companion.applyOnly();
})();
