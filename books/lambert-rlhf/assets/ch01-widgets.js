/* Lambert, RLHF, Chapter 1 — interactive and measured figures. Data: window.CH01; toy engine: window.CH01TOY (assets/ch01.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH01 || {}, TOY = window.CH01TOY;
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.0004 ? '−' : '') + Math.abs(v).toFixed(3);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i${i.dash ? ' style="background:none;border-top:2px dashed currentColor;height:0"' : ''}></i>${i.label}</span>`).join('')}</p>`;
  const setText = (id, v) => { const e = document.getElementById(id); if (e) e.textContent = v; };

  // ------------------------------------------------------------------ numbers quoted in the prose
  function prose() {
    if (!D.rm) return;
    const st = D.stage, fin = D.rl.final;
    const rB = TOY ? TOY.stats(TOY.BASE).r : null, rS = TOY ? TOY.stats(TOY.SFT).r : null;
    const rows = [['base model', st.base, rB, null], ['SFT model', st.sft, rS, 0], ['RL, β = 0.2', fin['0.2'], null, null], ['RL, β = 0 (no KL)', fin['0.0'], null, null]];
    const tb = $('#t-stages');
    if (tb) tb.innerHTML = rows.map(([n, s, r0, k0]) => {
      const r = s.r ?? r0, kl = s.kl ?? k0;
      return `<tr><td>${n}</td><td>${f3(s.u)}</td><td>${r == null ? '·' : f3(r)}</td><td>${kl == null || n === 'base model' ? '·' : f3(kl)}</td><td>${s.pM != null ? f3(s.pM) : '·'}</td><td>${f2(s.len)}</td></tr>`;
    }).join('');
    // P(M) after RL is not in the summary rows of the JSON: compute it from the page's own rerun
    const runs = window.CH01RUNS;
    if (tb && runs) { const cells = tb.querySelectorAll('tr'); [['0.2', 2], ['0', 3]].forEach(([b, i]) => { cells[i].children[4].textContent = f3(runs[b].s.pM); }); }
    setText('n-acc', (100 * D.rm.acc_true).toFixed(1) + '%');
    setText('n-fav', D.rm.proxy_best);
    setText('n-favu', f2(D.rm.proxy_best_u));
    setText('n-wa', '+' + D.rm.w[0].toFixed(2));
    setText('n-qL', f2(D.qfirst_beta0.L[1]));
    setText('n-bbest', D.optimum.best[0].toFixed(2));
    setText('n-kgap', D.optimum.check_kl.toFixed(4));
    setText('n-fd', D.optimum.fd_err.toExponential(0).replace('e-', ' × 10⁻').replace(/(\d+)$/, m => m.split('').map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[c]).join('')));
  }

  // ------------------------------------------------------------------ stage 3 live (Section 1.3)
  function betaWidget() {
    const el = $('#w-beta'); if (!el || !TOY) return;
    const BETAS = [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2];
    body(el, `
      <div class="row">
        <label for="wb-beta">KL weight β <input id="wb-beta" type="range" min="0" max="${BETAS.length - 1}" step="1" value="0"><output id="wb-beta-out">0</output></label>
        <span style="color:var(--muted)">400 exact policy-gradient steps from the SFT model, learning rate 0.5, rerun in your browser</span>
      </div>
      <div class="split" style="grid-template-columns:minmax(0,1.5fr) minmax(0,1fr)">
        <div><div class="scroll" id="wb-chart"></div>${legend([{ color: K.gold, label: 'expected score E[r] (what RL sees)' }, { color: K.green, label: 'expected utility E[u] (what labelers want)' }, { color: K.grey, label: 'β = 0, for reference', dash: true }])}</div>
        <div><div class="scroll" id="wb-kl"></div><div class="readout" id="wb-out"></div></div>
      </div>`);
    const ref = D.rl.curves['0.0'];
    function draw() {
      const beta = BETAS[+$('#wb-beta', el).value];
      $('#wb-beta-out', el).textContent = String(beta);
      const R = TOY.rl(beta), c = R.curve;
      const peak = c.reduce((b, row) => (row[2] > b[2] ? row : b), c[0]);
      const series = [];
      if (beta !== 0) series.push({ pts: ref.map(r => [r[0], r[1]]), color: K.gold, width: 1.3, dash: '5 4', opacity: 0.55 }, { pts: ref.map(r => [r[0], r[2]]), color: K.green, width: 1.3, dash: '5 4', opacity: 0.55 });
      series.push({ pts: c.map(r => [r[0], r[1]]), color: K.gold, width: 2.6 }, { pts: c.map(r => [r[0], r[2]]), color: K.green, width: 2.6 });
      $('#wb-chart', el).innerHTML = chart({ W: 620, H: 360, xr: [0, 400], yr: [-1, 4], xticks: [0, 100, 200, 300, 400], yticks: [-1, 0, 1, 2, 3, 4], xlabel: 'RL step', ylabel: 'expected value',
        series, vlines: peak[0] < 396 ? [{ x: peak[0], label: `u peaks, step ${peak[0]}`, color: K.red }] : [], hlines: [{ y: D.stage.sft.u, label: 'SFT model’s E[u]', color: '#777' }], aria: 'Expected score and utility during RL' });
      $('#wb-kl', el).innerHTML = chart({ W: 400, H: 220, L: 48, R: 28, xr: [0, 400], yr: [0, 6], xticks: [0, 200, 400], yticks: [0, 2, 4, 6], xlabel: 'RL step', ylabel: 'KL to SFT',
        series: [{ pts: c.map(r => [r[0], r[3]]), color: K.lav, width: 2.4 }], aria: 'KL divergence from the SFT model' });
      const s = R.s, top = TOY.top(s.p, 4), py = D.rl.final[beta === 0 ? '0.0' : String(beta)];
      $('#wb-out', el).innerHTML = `<div class="big">${f2(s.u)} <span style="font-size:0.5em;color:var(--muted)">utility after 400 steps</span></div><dl>
        <dt>Score E[r]</dt><dd>${f3(s.r)}</dd><dt>KL to SFT</dt><dd>${f3(s.kl)}</dd><dt>Peak utility</dt><dd>${f3(peak[2])} at step ${peak[0]}</dd><dt>Mean length</dt><dd>${f2(s.len)} moves</dd>
        <dt>Most likely</dt><dd>${top.map(x => `${x.y} ${(100 * x.p).toFixed(0)}%`).join(' · ')}</dd></dl>
        <p>${py ? `The Python run (<code>checks/ch01_pipeline.py</code>) of the same algorithm gives E[u] ${f3(py.u)} and KL ${f3(py.kl)}. ` : ''}${beta === 0 ? 'No KL penalty: the score keeps rising and the utility falls after its peak.' : beta >= 0.5 ? 'A heavy penalty: the policy stays close to the SFT model and gains less.' : 'The penalty slows the drift and keeps more of the gain in utility.'}</p>`;
    }
    $('#wb-beta', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ the closed-form optimum against beta
  function optWidget() {
    const el = $('#w-opt'); if (!el || !D.optimum) return;
    const g = D.optimum.grid, best = D.optimum.best;
    const xt = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5];
    body(el, `<div class="split" style="grid-template-columns:minmax(0,1.5fr) minmax(0,1fr)"><div><div class="scroll" id="wo-a"></div>${legend([{ color: K.gold, label: 'E[r] of the optimal policy' }, { color: K.green, label: 'E[u] of the optimal policy' }])}</div>
      <div><div class="scroll" id="wo-b"></div>${legend([{ color: K.lav, label: 'KL from the SFT model' }])}</div></div>
      <p class="src">Exact: π*(y) ∝ π<sub>SFT</sub>(y) exp(r(y)/β) over all 781 responses, at 41 values of β from 0.02 to 5. Best utility ${f3(best[2])} at β = ${best[0].toFixed(3)}, inside the range. Log: <code>data/ch01-pipeline-2026-11-29.txt</code>.</p>`);
    $('#wo-a', el).innerHTML = chart({ W: 620, H: 340, xlog: true, xr: [0.02, 5], xticks: xt, yr: [-1, 4], yticks: [-1, 0, 1, 2, 3, 4], xlabel: 'KL weight β (log scale)', ylabel: 'expected value',
      series: [{ pts: g.map(r => [r[0], r[1]]), color: K.gold, width: 2.4 }, { pts: g.map(r => [r[0], r[2]]), color: K.green, width: 2.6 }],
      vlines: [{ x: best[0], label: `best u at β ≈ ${best[0].toFixed(2)}`, color: K.green }], hlines: [{ y: D.stage.sft.u, label: 'SFT model’s E[u]', color: '#777', left: true }], aria: 'Score and utility of the optimal policy against beta' });
    $('#wo-b', el).innerHTML = chart({ W: 400, H: 240, L: 48, xlog: true, xr: [0.02, 5], xticks: [0.02, 0.1, 0.5, 2, 5], yr: [0, 12], yticks: [0, 4, 8, 12], xlabel: 'β (log scale)', ylabel: 'KL',
      series: [{ pts: g.map(r => [r[0], r[3]]), color: K.lav, width: 2.4 }], aria: 'KL of the optimal policy against beta' });
  }

  // ------------------------------------------------------------------ compute figures of p. 14
  function computeWidget() {
    const el = $('#w-compute'), N = D.numbers; if (!el || !N) return;
    const items = [
      ['DeepSeek-V3 pretraining', N.v3_pre, N.v3_pre, K.teal],
      ['DeepSeek R1 RL stage', N.r1_rl, N.r1_rl, K.blue],
      ['Olmo 3.1 Think 32B RL stage: 4 weeks × 200 GPUs', N.olmo31_rl, N.olmo31_rl, K.blue],
      ['one RL-scaling ablation run (Khatri et al., 2025)', N.ablation[0], N.ablation[1], K.lav],
    ];
    const W = 900, L = 330, R = 30, rowH = 46, H = items.length * rowH + 60, lo = 3, hi = 7;
    const X = v => L + (Math.log10(v) - lo) / (hi - lo) * (W - L - R);
    let g = '';
    for (let e = lo; e <= hi; e++) g += `<line x1="${X(10 ** e)}" x2="${X(10 ** e)}" y1="10" y2="${H - 40}" stroke="#1d2029"/><text x="${X(10 ** e)}" y="${H - 22}" text-anchor="middle">${['1K', '10K', '100K', '1M', '10M'][e - 3]}</text>`;
    items.forEach(([lab, a, b, c], i) => {
      const y = 20 + i * rowH;
      g += `<text x="${L - 10}" y="${y + 17}" text-anchor="end">${lab}</text>`;
      if (a === b) g += `<rect x="${L}" y="${y + 4}" width="${X(a) - L}" height="20" fill="${c}" opacity="0.85"/><text x="${X(a) + 8}" y="${y + 19}" style="fill:${c}">${a >= 1e6 ? (a / 1e6).toFixed(2) + 'M' : Math.round(a / 1e3) + 'K'}</text>`;
      else g += `<rect x="${X(a)}" y="${y + 4}" width="${X(b) - X(a)}" height="20" fill="${c}" opacity="0.45"/><text x="${X(b) + 8}" y="${y + 19}" style="fill:${c}">10K–100K</text>`;
    });
    g += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">GPU hours (log scale)</text>`;
    body(el, `<div class="single"><div class="scroll"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="GPU hours of pretraining and RL runs">${g}</svg></div></div>
      <div class="readout" style="margin-top:12px"><dl><dt>R1 RL ÷ V3 (book’s 2.8M)</dt><dd>${(100 * N.frac_book).toFixed(1)}%</dd><dt>R1 RL as a share of both</dt><dd>${(100 * N.frac_share).toFixed(1)}% (“about 5%”)</dd>
      <dt>OLMoE Instruct, post-training only</dt><dd>average ${N.olmoe[0]} → ${N.olmoe[1]}, +${N.olmoe[1] - N.olmoe[0]} points</dd></dl></div>
      <p class="src">H800 GPU hours for DeepSeek: V3 pretraining alone (2.664M of the report’s 2.788M total, which the book rounds to 2.8M) and R1’s RL as the book quotes it; Olmo and the ablation range as on p. 14. Arithmetic: <code>checks/ch01_numbers.py</code>, log <code>data/ch01-numbers-2026-11-29.txt</code>.</p>`);
  }

  // ------------------------------------------------------------------ the chapter map (Section 1.6)
  function chapterMap() {
    const el = $('#w-chapters'); if (!el) return;
    const ST = { sft: ['stage 1 · SFT', K.blue], rm: ['stage 2 · reward', K.gold], rl: ['stage 3 · RL', K.orange], data: ['data for 1–2', K.pink], all: ['all stages', K.grey], ref: ['reference', '#6d6b63'] };
    const groups = [
      ['Introductions', [['ch01', 1, 'Introduction', 'overview and what the book provides', 'all'], ['ch02', 2, 'A tiny history of RLHF', 'key models and papers', 'ref'], ['ch03', 3, 'Training overview', 'the RLHF objective and its basics', 'rl']]],
      ['Core training pipeline', [['ch04', 4, 'Instruction fine-tuning', 'adapting to the question-answer format', 'sft'], ['ch05', 5, 'Reward modeling', 'reward models from preference data', 'rm'],
        ['ch06a', 6, 'Reinforcement learning', 'the core RL algorithms (two companion pages)', 'rl'], ['ch07', 7, 'Reasoning and inference-time scaling', 'RLVR and reasoning models', 'rl'],
        ['ch08', 8, 'Direct-alignment algorithms', 'the RLHF objective straight from pairs', 'rm'], ['ch09', 9, 'Rejection sampling', 'a reward model plus instruction tuning', 'sft']]],
      ['Data & preferences', [['ch10', 10, 'The nature of preferences', 'why human preference data', 'data'], ['ch11', 11, 'Preference data', 'how it is collected', 'data'],
        ['ch12', 12, 'Synthetic data & distillation', 'AI feedback, distilling other models', 'data'], ['ch13', 13, 'Tool use and function calling', 'training models to call tools', 'all']]],
      ['Practical considerations', [['ch14', 14, 'Over-optimization', 'why RLHF goes wrong', 'rl'], ['ch15', 15, 'Regularization', 'keeping the optimisation in bounds', 'rl'],
        ['ch16', 16, 'Evaluation', 'the ever-changing role of evaluation', 'all'], ['ch17', 17, 'Model character and products', 'matching models to products', 'all']]],
      ['Appendices', [['appA', 'A', 'Definitions', 'RL, language modelling, ML', 'ref'], ['appB', 'B', 'Beyond “just style”', 'why style matters', 'ref'], ['appC', 'C', 'Practical issues', 'not in the book’s list on p. 16', 'ref']]],
    ];
    const pages = Object.fromEntries(((window.BOOK || {}).pages || []).map(p => [p[0], p]));
    const item = ([id, n, title, sub, st]) => {
      const p = pages[id], built = p && p[4], here = id === 'ch01';
      const t = built && !here ? `<a href="${p[1]}">${title}</a>` : title;
      return `<li class="${here ? 'here' : ''}" style="--c:${ST[st][1]}"><span class="n">${n}</span><span>${t} <small><span class="stg">${ST[st][0]}</span> · ${sub}${here ? ' · you are here' : ''}</small></span></li>`;
    };
    body(el, `<div class="chkey">${Object.values(ST).map(([l, c]) => `<span style="--c:${c}">${l}</span>`).join('')}</div>
      <div class="chmap">${groups.map(([h, list]) => `<div><h4>${h}</h4><ol>${list.map(item).join('')}</ol></div>`).join('')}</div>
      <p class="src">Groups and one-line summaries from the book’s Section 1.6.1; the stage tags are mine. Chapter 6 is split across two companion pages (6a, 6b).</p>`);
  }

  function all() { prose(); betaWidget(); optWidget(); computeWidget(); }
  // book.js (the chapter list) loads after this file, so the map waits for the page to finish loading.
  document.addEventListener('DOMContentLoaded', () => { try { chapterMap(); } catch (e) { console.error('[ch01 map]', e); } });
  try { all(); } catch (e) { console.error('[ch01 widgets]', e); }
  Companion.applyOnly();
})();
