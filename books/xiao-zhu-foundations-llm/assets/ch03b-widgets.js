/* Xiao & Zhu, Section 3.2 — interactive and measured figures. Data: window.CH03B (assets/ch03b-data.js),
 * written by checks/ch03b_analyse.py from the GPU runs of checks/ch03b_gsm8k.py. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH03B || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', yellow: '#F4D345', orange: '#FF862F', maroon: '#ECABC1', lav: '#CAA3E8' };
  const pct = v => Math.round(v * 100) + '%';
  const p1 = v => { const x = 100 * v; return (Math.abs(x) < 0.05 ? 0 : x).toFixed(1); };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i${i.dash ? ' style="background:none;border-top:2px dashed currentColor;height:0"' : ''}></i>${i.label}</span>`).join('')}</p>`;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, l]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${l}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  const MODELS = [['q05', 'Qwen2.5-0.5B-Instruct'], ['q15', 'Qwen2.5-1.5B-Instruct']].filter(([k]) => D[k]);

  // ------------------------------------------------------------------ measured: direct answer against chain of thought
  function cotBars() {
    const el = $('#w-cot'); if (!el || !MODELS.length) return;
    const conds = [['direct', 'direct answer, 4 demos with answers only', K.red], ['cot_A', 'few-shot CoT, demo set A', K.green], ['cot_B', 'few-shot CoT, demo set B', K.green], ['cot_C', 'few-shot CoT, demo set C', K.green], ['zs_cot', 'zero-shot CoT, “Let’s think step by step.”', K.teal]];
    const W = 900, rowH = 26, gap = 34, L = 300, R = 70, top = 10;
    const H = top + MODELS.length * (conds.length * rowH + gap) + 30;
    const sx = v => L + v * (W - L - R);
    let g = '';
    for (let v = 0; v <= 1.001; v += 0.2) g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${top}" y2="${H - 30}" stroke="#1d2029"/><text x="${sx(v)}" y="${H - 12}" text-anchor="middle">${pct(v)}</text>`;
    MODELS.forEach(([key, name], m) => {
      const y0 = top + m * (conds.length * rowH + gap);
      g += `<text x="0" y="${y0 + 12}" style="fill:#ece8dd;font-weight:600">${name}</text>`;
      conds.forEach(([c, lab, col], i) => {
        const r = D[key][c], y = y0 + 20 + i * rowH;
        g += `<text x="${L - 10}" y="${y + 13}" text-anchor="end">${lab}</text>`;
        g += `<rect x="${L}" y="${y + 3}" width="${sx(r.acc) - L}" height="${rowH - 9}" fill="${col}" opacity="0.55"/>`;
        g += `<line x1="${sx(r.acc - r.se)}" x2="${sx(r.acc + r.se)}" y1="${y + 3 + (rowH - 9) / 2}" y2="${y + 3 + (rowH - 9) / 2}" stroke="#fff" stroke-width="1.5"/>`;
        g += `<text x="${sx(r.acc + r.se) + 6}" y="${y + 13}" style="fill:${col}">${p1(r.acc)}%</text>`;
      });
    });
    const n = D[MODELS[0][0]].n;
    body(el, `<div class="single"><div class="scroll"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="GSM8K accuracy with and without chain of thought">${g}</svg></div></div>
      <p class="src">${n} GSM8K test problems, greedy decoding, the same problems in every row. A white whisker is ± one standard error. The direct rows pre-fill the reply with “The answer is”, so the model must give the number first. Run: <code>checks/ch03b_gsm8k.py</code> on one RTX 5080; analysis: <code>checks/ch03b_analyse.py</code>.</p>`);
  }

  // ------------------------------------------------------------------ measured: self-consistency against the number of sampled paths
  function scCurve() {
    const el = $('#w-sc'); if (!el || !MODELS.length) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Model" data-seg="model"></div></div>
      <div class="split"><div class="scroll" id="sc-chart"></div><div class="readout" id="sc-out"></div></div>`);
    const model = seg(el, 'model', MODELS.map(([k, n]) => [k, n.replace('-Instruct', '')]), () => draw());
    function draw() {
      const R = D[model()], N = R.samples, xs = Array.from({ length: N }, (_, i) => i + 1);
      const sc = xs.map(n => [n, R.sc_curve[n - 1]]), pa = xs.map(n => [n, R.pass_curve[n - 1]]);
      const lo = Math.max(0, Math.floor(Math.min(R.sc_curve[0], R.cot_A.acc) * 10 - 1) / 10), hi = Math.min(1, Math.ceil(R.pass_curve[N - 1] * 10 + 0.5) / 10);
      const yt = []; for (let v = lo; v <= hi + 1e-9; v += 0.1) yt.push(+v.toFixed(1));
      $('#sc-chart', el).innerHTML = chart({ W: 660, H: 400, xr: [1, N], yr: [lo, hi], xticks: [1, 2, 4, 6, 8, 10, 12, 14, 16], yticks: yt, yfmt: pct, xlabel: 'n, sampled reasoning paths per problem', ylabel: 'accuracy',
        series: [{ pts: pa, color: K.lav, width: 2, dash: '6 4' }, { pts: sc, color: K.gold, width: 2.6, points: true },
          { pts: [[3, R.prompt_ens3.acc]], color: K.blue, points: true, label: `3 prompts: ${p1(R.prompt_ens3.acc)}%`, labelAt: [3, R.prompt_ens3.acc], anchor: 'start', dx: 8, dy: 16 }],
        hlines: [{ y: R.cot_A.acc, label: `greedy CoT, one path: ${p1(R.cot_A.acc)}%`, color: K.green }],
        aria: 'Self-consistency accuracy against the number of sampled paths' }) +
        legend([{ color: K.gold, label: 'majority vote over n paths (self-consistency)' }, { color: K.lav, label: 'some path among the n is right (an ideal verifier)', dash: true }, { color: K.green, label: 'greedy chain of thought' }, { color: K.blue, label: 'vote over 3 prompts (A, B, C), greedy, plotted at n = 3' }]);
      const d16 = R.diffs['sc16-cot_A'], d1 = R.diffs['sc1-cot_A'];
      $('#sc-out', el).innerHTML = `<div class="big">${p1(R.sc_curve[N - 1])}% <span style="font-size:0.5em;color:var(--muted)">vote over ${N} paths</span></div><dl>
        <dt>One sampled path</dt><dd>${p1(R.sc_curve[0])}% (greedy: ${p1(R.cot_A.acc)}%)</dd>
        <dt>Vote over ${N} − greedy</dt><dd>${d16.diff >= 0 ? '+' : '−'}${p1(Math.abs(d16.diff))} ± ${p1(d16.se)} points, paired</dd>
        <dt>Right path sampled</dt><dd>${p1(R.pass_curve[N - 1])}% of problems</dd>
        <dt>Vote lost a right path</dt><dd>${R.lost} of ${R.n} problems</dd></dl>
        <div class="tablewrap"><table class="data" style="margin-top:6px"><thead><tr><th>Winner’s votes of ${N}</th><th>Problems</th><th>Vote right</th></tr></thead><tbody>${
          R.agreement.map(a => `<tr><td>${a.bin}</td><td>${a.count}</td><td>${a.count ? p1(a.acc) + '%' : '—'}</td></tr>`).join('')}</tbody></table></div>
        <p>A single sampled path (T = ${R.temperature}) is worse than the greedy one by ${p1(Math.abs(d1.diff))} ± ${p1(d1.se)} points; the vote recovers that and more. The table is agreement as a confidence signal: the more paths agree, the more often the winner is right.</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ explore: when does a majority vote help?
  // Exact chance that a vote over n samples is right. A sample is right with prob p, the most common wrong
  // answer with prob r, and otherwise a wrong answer that never repeats; ties are broken at random.
  // The same formula as majority_accuracy in code/ch03b_examples.py, which checks it against simulation.
  function lchoose(n, k) { let s = 0; for (let i = 0; i < k; i++) s += Math.log(n - i) - Math.log(i + 1); return s; }
  function majority(p, r, n) {
    const s_ = 1 - p - r; let tot = 0;
    for (let c = 1; c <= n; c++) for (let w = 0; w <= n - c; w++) {
      const s = n - c - w, top = Math.max(c, w, s ? 1 : 0);
      if (c !== top) continue;
      const lp = lchoose(n, c) + lchoose(n - c, w) + c * Math.log(p) + (w ? w * Math.log(r) : 0) + (s ? s * Math.log(s_) : 0);
      if (!isFinite(lp)) continue;
      const tied = 1 + (w === top ? 1 : 0) + (top === 1 ? s : 0);
      tot += Math.exp(lp) / tied;
    }
    return tot;
  }
  window.CH03B_majority = majority;            // exposed so a headless check can compare it with the Python formula
  function vote() {
    const el = $('#w-vote'); if (!el) return;
    body(el, `<div class="row">
        <label for="v-p">a path is right <input id="v-p" type="range" min="0.05" max="0.9" step="0.01" value="0.35"><output id="v-p-out"></output></label>
        <label for="v-r">the most common wrong answer <input id="v-r" type="range" min="0" max="0.6" step="0.01" value="0.2"><output id="v-r-out"></output></label></div>
      <div class="split"><div class="scroll" id="v-chart"></div><div class="readout" id="v-out"></div></div>`);
    const draw = () => {
      let p = +$('#v-p', el).value, r = +$('#v-r', el).value;
      if (p + r > 1) { r = +(1 - p).toFixed(2); $('#v-r', el).value = r; }
      $('#v-p-out', el).textContent = p.toFixed(2); $('#v-r-out', el).textContent = r.toFixed(2);
      const ns = Array.from({ length: 40 }, (_, i) => i + 1), acc = ns.map(n => [n, majority(p, r, n)]), any = ns.map(n => [n, 1 - Math.pow(1 - p, n)]);
      $('#v-chart', el).innerHTML = chart({ W: 660, H: 380, xr: [1, 40], yr: [0, 1], xticks: [1, 5, 10, 15, 20, 25, 30, 35, 40], yticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yfmt: pct, xlabel: 'n, samples voted on', ylabel: 'chance the vote is right',
        series: [{ pts: any, color: K.lav, width: 2, dash: '6 4' }, { pts: acc, color: K.gold, width: 2.6 }], hlines: [{ y: p, label: 'one sample', color: K.grey }], aria: 'Majority vote accuracy' }) +
        legend([{ color: K.gold, label: 'majority vote' }, { color: K.lav, label: 'at least one sample right', dash: true }]);
      const a40 = majority(p, r, 40), verdict = p > r ? `The right answer is the most likely single answer (${p.toFixed(2)} > ${r.toFixed(2)}), so the vote climbs toward 100% as n grows.`
        : p < r ? `The wrong answer ${r.toFixed(2)} is more likely than the right one ${p.toFixed(2)}. The vote converges on the wrong answer: more samples make it worse.` : 'The right answer and the main wrong answer are equally likely; the vote cannot separate them.';
      $('#v-out', el).innerHTML = `<div class="big">${p1(a40)}% <span style="font-size:0.5em;color:var(--muted)">vote over 40</span></div><dl>
        <dt>One sample</dt><dd>${p1(p)}%</dd><dt>Vote over 5</dt><dd>${p1(majority(p, r, 5))}%</dd><dt>Vote over 15</dt><dd>${p1(majority(p, r, 15))}%</dd>
        <dt>Other wrong answers</dt><dd>${p1(1 - p - r)}%, all different</dd></dl><p>${verdict} Self-consistency returns the mode of the model’s answer distribution; it can only be as good as that mode.</p>`;
    };
    $('#v-p', el).oninput = draw; $('#v-r', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ explore: three ways to combine K = 3 prompts
  function combine() {
    const el = $('#w-combine'); if (!el) return;
    const words = ['Discoveries', 'Archaeologists', 'New'];
    const presets = { scene: [[50, 40, 10], [10, 40, 50], [45, 40, 15]], outlier: [[60, 30, 10], [60, 30, 10], [1, 40, 59]], agree: [[70, 20, 10], [60, 30, 10], [55, 35, 10]] };
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Preset" data-seg="pre"></div></div>
      <div class="split"><div id="cb-in"></div><div class="readout" id="cb-out"></div></div>`);
    let P = presets.scene.map(r => r.slice());
    const pre = seg(el, 'pre', [['scene', 'Scene 7’s numbers'], ['outlier', 'one prompt rules a word out'], ['agree', 'the prompts agree']], () => { P = presets[pre()].map(r => r.slice()); build(); });
    function norm(row) { const s = row.reduce((a, b) => a + b, 0); return row.map(v => v / s); }
    function draw() {
      const probs = P.map(norm);
      probs.forEach((row, k) => row.forEach((v, j) => { $(`#cb-o${k}${j}`, el).textContent = v.toFixed(2); }));
      const winners = a => { const mx = Math.max(...a); return a.map((v, j) => (Math.abs(v - mx) < 1e-9 ? j : -1)).filter(j => j >= 0); };
      const fmtWin = a => { const ws = winners(a).map(j => words[j]); return ws.length > 1 ? 'tie: ' + ws.join(', ') : ws[0]; };
      const votes = words.map(() => 0);
      probs.forEach(row => { const ws = winners(row); ws.forEach(j => { votes[j] += 1 / ws.length; }); });
      const avg = words.map((_, j) => probs.reduce((a, row) => a + row[j], 0) / probs.length);
      const lsum = words.map((_, j) => probs.reduce((a, row) => a + Math.log(row[j]), 0));
      const fmtV = v => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : v.toFixed(2));
      const fmtL = v => v.toFixed(2).replace('-', '−');
      $('#cb-out', el).innerHTML = `<div class="tablewrap"><table class="data"><thead><tr><th>Word</th><th>Votes</th><th>Mean Pr</th><th>Σ log Pr (3.7)</th></tr></thead><tbody>${
        words.map((w, j) => `<tr><td>${w}</td><td>${fmtV(votes[j])}</td><td>${avg[j].toFixed(3)}</td><td>${fmtL(lsum[j])}</td></tr>`).join('')}</tbody></table></div>
        <dl style="margin-top:8px"><dt>Vote on favourites</dt><dd>${fmtWin(votes)}</dd>
        <dt>Average the probabilities</dt><dd>${fmtWin(avg)}</dd><dt>Sum the log-probabilities</dt><dd style="color:var(--yellow)">${fmtWin(lsum)}</dd></dl>
        <p>Averaging probabilities is a mixture: a word survives if some prompt likes it. Summing logs is a product: a word survives only if no prompt rules it out. Voting looks only at each prompt’s first choice (splitting a tied prompt evenly).</p>`;
    }
    function build() {
      $('#cb-in', el).innerHTML = P.map((row, k) => `<p style="margin:10px 0 4px;color:var(--blue);font-family:var(--sans);font-size:13.5px">Prompt ${k + 1}</p>` + row.map((v, j) =>
        `<div class="row" style="margin:2px 0"><label for="cb-${k}${j}" style="display:grid;grid-template-columns:8.5em 150px 3em;align-items:center">${words[j]} <input id="cb-${k}${j}" type="range" min="1" max="100" step="1" value="${v}"><output id="cb-o${k}${j}"></output></label></div>`).join('')).join('');
      P.forEach((row, k) => row.forEach((_, j) => { $(`#cb-${k}${j}`, el).oninput = e => { P[k][j] = +e.target.value; draw(); }; }));
      draw();
    }
    build();
  }

  // ------------------------------------------------------------------ explore: a retriever you can query
  function rag() {
    const el = $('#w-rag'), L = window.CH03B_LIB; if (!el || !L) return;
    const docs = L.OLYMPIC_DOCS.concat([
      'The 2032 Summer Olympics will be held in Brisbane, Australia.',
      'Los Angeles hosted the Summer Olympics in 1932 and in 1984.',
      'One cubic meter of water is 1000 liters.',
      'Albert Einstein was born in Ulm, in the Kingdom of Württemberg in the German Empire, on 14 March 1879.',
      'Berlin is the capital and largest city of Germany.',
      'Climate change, air and water pollution, deforestation and ocean degradation are major environmental concerns.']);
    const ix = L.tfidf(docs);
    const qs = ['Where will the 2028 Olympics be held?', 'Which city hosts the Olympics after 2028?', 'Where was Einstein born?', 'How many liters are in a cubic meter of water?', 'Who won the 2028 Olympic marathon?'];
    body(el, `<div class="row"><label for="rg-q" style="flex:1 1 22em">Question <input id="rg-q" type="text" value="${esc(qs[0])}" style="flex:1;min-width:14em;font:inherit;background:#0b0d12;color:var(--fg);border:1px solid var(--line);border-radius:5px;padding:5px 7px"></label></div>
      <div class="row" style="margin-top:8px">${qs.map((q, i) => `<button type="button" class="btn" data-q="${i}">${esc(q)}</button>`).join('')}</div>
      <div class="row" style="margin-top:8px"><label for="rg-k">k <input id="rg-k" type="range" min="1" max="5" step="1" value="2"><output id="rg-k-out"></output></label>
        <label for="rg-t">score threshold <input id="rg-t" type="range" min="0" max="0.6" step="0.01" value="0.2"><output id="rg-t-out"></output></label></div>
      <div class="split"><div id="rg-list"></div><div class="readout" id="rg-out"></div></div>`);
    const draw = () => {
      const q = $('#rg-q', el).value, k = +$('#rg-k', el).value, th = +$('#rg-t', el).value;
      $('#rg-k-out', el).textContent = k; $('#rg-t-out', el).textContent = th.toFixed(2);
      const res = ix.search(q), kept = res.slice(0, k).filter(r => r.score >= th);
      $('#rg-list', el).innerHTML = `<div class="bars">${res.map((r, i) => `<div class="b" style="grid-template-columns:minmax(0,1fr) 120px 3.5em;${i < k && r.score >= th ? '' : 'opacity:0.45'}"><span style="font-size:12.5px;color:${i < k && r.score >= th ? K.orange : 'var(--muted)'}">${esc(r.doc)}</span><span><i style="width:${(100 * r.score).toFixed(1)}%;background:${K.orange}"></i></span><span>${r.score.toFixed(3)}</span></div>`).join('')}</div>`;
      const prompt = `Your task is to answer the following question. To help you with this, relevant texts are provided. Please base your answer on these texts.\nPlease note that your answers need to be as accurate as possible and faithful to the facts. If the information provided is insufficient for an accurate response, you may simply output “No answer!”.\nQuestion:\n${q}\n` + kept.map((r, i) => `Relevant Text ${i + 1}:\n${r.doc}`).join('\n');
      const zeroNote = kept.some(r => r.score === 0) ? ' At threshold 0, even zero-score texts pass.' : '';
      $('#rg-out', el).innerHTML = `<div class="big">${kept.length} <span style="font-size:0.5em;color:var(--muted)">text${kept.length === 1 ? '' : 's'} sent to the model</span></div>
        <div class="formula" style="white-space:pre-wrap;max-height:260px;overflow:auto">${esc(prompt)}</div>
        <p>Scores are TF-IDF cosine similarities over these ${docs.length} texts, the same arithmetic as <code>TfidfIndex</code> below.${zeroNote} Word overlap is all this retriever sees. The book’s own question ranks the Brisbane 2032 sentence first, because it shares “will be held” with the question, and “Who won the 2028 Olympic marathon?” retrieves the LA28 texts, which do not answer it. Those are the cases the “No answer!” line is for.</p>`;
    };
    $('#rg-q', el).oninput = draw; $('#rg-k', el).oninput = draw; $('#rg-t', el).oninput = draw;
    el.querySelectorAll('[data-q]').forEach(b => { b.onclick = () => { $('#rg-q', el).value = qs[+b.dataset.q]; draw(); }; });
    draw();
  }

  function all() { cotBars(); scCurve(); vote(); combine(); rag(); }
  // The retriever lives in ch03b.js, which waits for web fonts before building its scenes; CH03B_LIB is set at once.
  try { all(); } catch (e) { console.error('[ch03b widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
  })();
  Companion.applyOnly();
})();
