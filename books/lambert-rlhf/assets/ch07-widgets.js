/* Lambert, RLHF, Chapter 7 — interactive figures and measured charts. Data: window.CH07 (assets/ch07-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH07 || {}, RO = D.rollouts || {}, TOY = D.toy || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const pct = (v, d = 1) => (100 * v).toFixed(d) + '%';
  const esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const narrow = el => (el.closest('details') ? { W: 560, H: 320, R: 34, L: 56 } : null);
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  // The same scale as Companion.chart, for drawing shaded bands into its SVG.
  const scaler = o => { const W = o.W || 660, H = o.H || 380, L = o.L ?? 62, R = o.R ?? 18, T = o.T ?? 16, B = o.B ?? 48;
    return { sx: v => L + (v - o.xr[0]) / (o.xr[1] - o.xr[0]) * (W - L - R), sy: v => H - B - (v - o.yr[0]) / (o.yr[1] - o.yr[0]) * (H - T - B), T, B, H }; };
  const inject = (svg, extra) => svg.replace(/(<svg[^>]*>)/, `$1${extra}`);

  // ------------------------------------------------------------------ answer extraction (JS port of code/ch07_examples.py)
  const NUMBER = /-?\d[\d,]*(?:\.\d+)?/g;
  function lastBoxed(text) {
    const start = text.lastIndexOf('\\boxed{'); if (start < 0) return null;
    let depth = 1; const i = start + 7;
    for (let j = i; j < text.length; j++) { if (text[j] === '{') depth++; else if (text[j] === '}') { depth--; if (depth === 0) return text.slice(i, j); } }
    return null;
  }
  const lastMatch = (re, s) => { const m = [...s.matchAll(re)]; return m.length ? m[m.length - 1][1].trim() : null; };
  function extract(completion, rule) {
    if (completion.includes('<think>') && !completion.includes('</think>')) return null;
    const tail = completion.split('</think>').pop();
    if (rule === 'boxed') return lastBoxed(tail);
    if (rule === 'tag') return lastMatch(/<answer>([\s\S]*?)<\/answer>/g, tail);
    if (rule === 'hash') return lastMatch(/####\s*([^\n]+)/g, tail);
    if (rule === 'answer_is') return lastMatch(/[Tt]he (?:final )?answer is:?\s*([^\n]+)/g, tail);
    if (rule === 'last_number') { const m = tail.match(NUMBER); return m ? m[m.length - 1] : null; }
    for (const r of ['boxed', 'tag', 'hash', 'answer_is', 'last_number']) { const f = extract(completion, r); if (f !== null && /\d/.test(f)) return f; }
    return null;
  }
  function toNumber(s) {
    if (s == null) return null;
    s = s.replace(/\$/g, '').replace(/,/g, '').replace(/\\%/g, '').replace(/%/g, '').trim().replace(/\.$/, '');
    const fr = s.match(/^\\d?frac\{(-?\d+)\}\{(-?\d+)\}$/); if (fr) return +fr[1] / +fr[2];
    const m = s.match(NUMBER); return m ? parseFloat(m[m.length - 1]) : null;
  }
  function extractor() {
    const el = $('#w-extract'); if (!el) return;
    const E = RO.endings || {};
    const cases = [['book', 'The book’s primes example', '<think>The primes below 20 are 2, 3, 5, 7, 11, 13, 17, 19.</think>\nAdding them: 2 + 3 = 5, … 58 + 19 = 77. The answer is \\boxed{77}.', '77', null]];
    const NAMES = { angle: 'Qwen3-0.6B: “<<18>>”', hash: 'Qwen3-0.6B: “#### 18”', prose: 'Qwen3-0.6B: “<18>”', boxed: 'Qwen3-0.6B: “\\boxed{}”', truncated: 'Qwen3-0.6B: cut off mid-thought' };
    for (const k of ['hash', 'angle', 'prose', 'boxed', 'truncated']) if (E[k]) cases.push([k, NAMES[k], (k === 'truncated' ? '<think>… ' : '<think>…</think>\n\n') + E[k].tail, E[k].gold, E[k].label]);
    cases.push(['copied', 'Qwen3-0.6B: copied the template', '<think>…</think>\n\n260 #### <number>', '260', 1]);
    body(el, `<div class="row"><label for="ex-case">Completion <select id="ex-case">${cases.map((c, i) => `<option value="${i}">${esc(c[1])}</option>`).join('')}</select></label>
      <label for="ex-gold">Reference <input id="ex-gold" type="text" size="8"></label></div>
      <div class="split"><div><textarea id="ex-text" rows="7" spellcheck="false" style="width:100%;box-sizing:border-box;font:13px var(--mono);background:#0b0d12;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:8px"></textarea>
      <p class="src">Edit the text freely. Only what follows <code>&lt;/think&gt;</code> is read; an open <code>&lt;think&gt;</code> with no close means the model never answered.</p></div>
      <div class="readout" id="ex-out"></div></div>`);
    const RULES = [['hash', '#### n'], ['boxed', '\\boxed{n}'], ['tag', '<answer>n</answer>'], ['answer_is', 'the answer is n'], ['last_number', 'last number'], ['flexible', 'flexible']];
    function draw() {
      const text = $('#ex-text', el).value, gold = $('#ex-gold', el).value, ref = toNumber(gold), c = cases[+$('#ex-case', el).value];
      const rows = RULES.map(([r, name]) => {
        const f = extract(text, r), v = toNumber(f), ok = v !== null && ref !== null && Math.abs(v - ref) < 1e-9;
        return `<tr${r === 'flexible' ? ' style="font-weight:600"' : ''}><td>${esc(name)}</td><td style="font-family:var(--mono)">${f === null ? '<span style="color:var(--dim)">none</span>' : esc(f.length > 22 ? f.slice(0, 22) + '…' : f)}</td><td style="color:${ok ? K.green : K.red}">${ok ? 1 : 0}</td></tr>`;
      }).join('');
      const lab = text === c[2] && c[4] !== null ? `<p>The dataset’s label for this completion: <b style="color:${c[4] ? K.green : K.red}">${c[4]}</b>.</p>` : '';
      $('#ex-out', el).innerHTML = `<div class="tablewrap"><table class="data"><thead><tr><th>Rule</th><th>Captured</th><th>Reward</th></tr></thead><tbody>${rows}</tbody></table></div>${lab}
        <p>The flexible rule takes the first capture that holds a digit, in the order boxed, tag, ####, “answer is”, last number.</p>`;
    }
    const load = () => { const c = cases[+$('#ex-case', el).value]; $('#ex-text', el).value = c[2]; $('#ex-gold', el).value = c[3]; draw(); };
    $('#ex-case', el).onchange = load; $('#ex-text', el).oninput = draw; $('#ex-gold', el).oninput = draw;
    load();
  }

  // ------------------------------------------------------------------ parallel scaling (measured)
  function scaling() {
    const el = $('#w-scaling'), S = RO.scaling; if (!el || !S) return;
    body(el, `<div class="row"><label for="sc-n">Samples <i>N</i> <input id="sc-n" type="range" min="0" max="${S.N.length - 1}" step="1" value="4"><output id="sc-n-out"></output></label></div>
      <div class="split"><div class="scroll" id="sc-chart"></div><div class="readout" id="sc-out"></div></div>
      ${legend([{ color: K.green, label: 'pass@N: some sample is right (a perfect selector)' }, { color: K.gold, label: 'majority vote of N' }, { color: K.grey, label: 'one sample' }, { color: K.red, label: 'the shortest of N' }])}`);
    const pts = ys => S.N.map((n, i) => [n, ys[i]]);
    function draw() {
      const i = +$('#sc-n', el).value, n = S.N[i];
      $('#sc-n-out', el).textContent = n;
      $('#sc-chart', el).innerHTML = chart({ W: 660, H: 400, xlog: true, xr: [1, 64], xticks: S.N, yr: [0.7, 1], yticks: [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1], yfmt: v => Math.round(v * 100) + '%',
        xlabel: 'samples per question, N (log scale)', ylabel: 'questions answered correctly',
        hlines: [{ y: S.mean1, label: 'one sample 77.5%', color: '#888' }], vlines: [{ x: n, label: 'N = ' + n }],
        series: [{ pts: pts(S.pass), color: K.green, points: true }, { pts: pts(S.maj), color: K.gold, points: true }, { pts: pts(S.shortest), color: K.red, points: true, dash: '6 4' }],
        aria: 'Majority vote, pass@N and shortest-of-N against the number of samples' });
      $('#sc-out', el).innerHTML = `<div class="big">${pct(S.maj[i])} <span style="font-size:0.5em;color:var(--muted)">majority of ${n}</span></div><dl>
        <dt>One sample</dt><dd>${pct(S.mean1)}</dd>
        <dt>Some sample right (pass@${n})</dt><dd>${pct(S.pass[i])}</dd>
        <dt>Room for a selector</dt><dd>${(100 * (S.pass[i] - S.maj[i])).toFixed(1)} points</dd>
        <dt>Shortest of ${n}</dt><dd>${pct(S.shortest[i])}</dd></dl>
        <p>${n === 2 ? 'A vote of two is a coin toss whenever the two disagree, so it scores the same as one sample.' : n === 1 ? 'With one sample all four rules coincide, up to the 0.1-point gap between this page’s extractor and the dataset’s labels.' : 'The vote gains most between 2 and 16 samples and flattens after; pass@N keeps rising because rare right answers keep turning up.'}</p>`;
    }
    $('#sc-n', el).oninput = draw; draw();
  }

  // ------------------------------------------------------------------ length and correctness (measured)
  function length() {
    const el = $('#w-length'), L = RO.length; if (!el || !L) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="View" data-seg="view"></div></div><div class="split"><div class="scroll" id="ln-chart"></div><div class="readout" id="ln-out"></div></div>`);
    const fmtK = v => (v >= 1000 ? (v / 1000) + 'k' : String(v));
    function bars(items, o) {
      const W = 660, H = 380, Lm = 62, Rm = 18, T = 16, B = 70, n = items.length, bw = (W - Lm - Rm) / n;
      const sy = v => H - B - v / o.ymax * (H - T - B);
      let g = '';
      for (const t of o.yticks) g += `<line x1="${Lm}" x2="${W - Rm}" y1="${sy(t)}" y2="${sy(t)}" stroke="#1d2029"/><text x="${Lm - 8}" y="${sy(t) + 4}" text-anchor="end">${o.yfmt(t)}</text>`;
      items.forEach((it, i) => {
        const x = Lm + i * bw + 4, y = sy(it.v);
        g += `<rect x="${x}" y="${y}" width="${bw - 8}" height="${H - B - y}" fill="${it.color}" opacity="0.8"/><text x="${x + (bw - 8) / 2}" y="${y - 5}" text-anchor="middle" style="fill:${it.color}">${it.top}</text>`;
        g += `<text x="${x + (bw - 8) / 2}" y="${H - B + 16}" text-anchor="middle">${it.lab}</text>${it.lab2 ? `<text x="${x + (bw - 8) / 2}" y="${H - B + 30}" text-anchor="middle" style="fill:#777">${it.lab2}</text>` : ''}`;
      });
      g += `<text x="${(Lm + W - Rm) / 2}" y="${H - 10}" text-anchor="middle">${o.xlabel}</text><text transform="translate(15 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${o.ylabel}</text>`;
      return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.aria}">${g}</svg>`;
    }
    function draw() {
      if (view() === 'acc') {
        $('#ln-chart', el).innerHTML = bars(L.buckets.map(b => ({ v: b.acc, color: K.blue, top: Math.round(100 * b.acc) + '%', lab: fmtK(b.lo) + (b.hi > 1e8 ? '+' : '–' + fmtK(b.hi)), lab2: b.n.toLocaleString('en-US') })),
          { ymax: 1, yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: v => Math.round(100 * v) + '%', xlabel: 'completion length in tokens (number of completions below)', ylabel: 'share correct', aria: 'Accuracy by completion length' });
        $('#ln-out', el).innerHTML = `<div class="big">${L.median_wrong.toLocaleString('en-US')} <span style="font-size:0.5em;color:var(--muted)">median tokens, wrong answers</span></div><dl>
          <dt>Median, right answers</dt><dd>${L.median_correct.toLocaleString('en-US')} tokens</dd><dt>Median, all</dt><dd>${L.median.toLocaleString('en-US')} tokens</dd>
          <dt>Hit the 16,384 limit</dt><dd>${pct(L.frac_cap, 2)} of completions</dd></dl>
          <p>Pooled over all questions, the longer a completion, the more likely it is wrong. Switch the view to see why.</p>`;
      } else {
        $('#ln-chart', el).innerHTML = bars(L.by_difficulty.map(b => ({ v: b.len, color: K.gold, top: Math.round(b.len).toLocaleString('en-US'), lab: `${Math.round(100 * b.lo)}–${Math.min(100, Math.round(100 * b.hi))}%`, lab2: b.n + ' questions' })),
          { ymax: 3000, yticks: [0, 1000, 2000, 3000], yfmt: v => v.toLocaleString('en-US'), xlabel: 'how often the model solves the question (of 100 samples)', ylabel: 'mean completion length, tokens (median over questions)', aria: 'Completion length by question difficulty' });
        $('#ln-out', el).innerHTML = `<div class="big">${(100 * L.within_auc).toFixed(1)}% <span style="font-size:0.5em;color:var(--muted)">within one question</span></div><dl>
          <dt>Correlation, question length vs pass rate</dt><dd>${L.corr_problem.toFixed(2)}</dd>
          <dt>Right shorter than wrong, same question</dt><dd>${pct(L.within_auc)} ± ${pct(L.within_auc_se)} (${L.within_n.toLocaleString('en-US')} questions)</dd></dl>
          <p>Hard questions get long answers, and hard questions get wrong answers. Compare a right and a wrong completion of the same question, and the right one is shorter only half the time.</p>`;
      }
    }
    const view = seg(el, 'view', [['acc', 'Accuracy by length'], ['diff', 'Length by difficulty']], draw);
    draw();
  }

  // ------------------------------------------------------------------ table 5 as a timeline (book data, pp. 107-109)
  const T5 = [
    ['2025-01-22', 'DeepSeek R1', 'RL-based upgrade to DeepSeek, big gains on math & code reasoning', 1, 0],
    ['2025-01-22', 'Kimi 1.5', 'Scales PPO/GRPO on Chinese/English data; strong AIME maths', 0, 0],
    ['2025-03-31', 'Open-Reasoner-Zero', 'Fully open replication of base model RL', 1, 1],
    ['2025-04-10', 'Seed-Thinking 1.5', 'ByteDance RL pipeline with dynamic CoT gating', 1, 0],
    ['2025-04-30', 'Phi-4 Reasoning', '14B model; careful SFT→RL; excels at STEM reasoning', 1, 0],
    ['2025-05-02', 'Llama-Nemotron', 'Multi-size “reasoning-toggle” models', 1, 1],
    ['2025-05-12', 'INTELLECT-2', 'First, publicly documented globally-decentralized RL training run', 1, 1],
    ['2025-05-12', 'Xiaomi MiMo', 'End-to-end reasoning pipeline from pre- to post-training', 1, 0],
    ['2025-05-14', 'Qwen 3', 'Similar to R1 recipe applied to new models', 1, 0],
    ['2025-05-21', 'Hunyuan-TurboS', 'Mamba-Transformer MoE, adaptive long/short CoT', 0, 0],
    ['2025-05-28', 'Skywork OR-1', 'RL recipe avoiding entropy collapse; beats DeepSeek on AIME', 1, 1],
    ['2025-06-04', 'Xiaomi MiMo VL', 'Adapting reasoning pipeline end-to-end to include multi-modal tasks', 1, 0],
    ['2025-06-04', 'OpenThoughts', 'Public 1.2M-example instruction dataset distilled from QwQ-32B', 1, 1],
    ['2025-06-10', 'Magistral', 'Pure RL on Mistral 3; multilingual CoT; small model open-sourced', 1, 0],
    ['2025-06-16', 'MiniMax-M1', 'Open-weight 456B MoE hybrid/Lightning Attention reasoning model; 1M context; RL w/ CISPO; releases 40K/80K thinking-budget checkpoints', 1, 0],
    ['2025-07-10', 'Kimi K2', '1T MoE (32B active) with MuonClip (QK-clip) for stability; 15.5T-token pretrain without loss spikes; multi-stage post-train with agentic data synthesis + joint RL; releases base + post-trained checkpoints', 1, 0],
    ['2025-07-28', 'GLM-4.5', 'Open-weight 355B-A32B MoE “ARC” model with thinking/non-thinking modes; 23T-token multi-stage training + post-train with expert iteration and RL; releases GLM-4.5 + GLM-4.5-Air (MIT)', 1, 0],
    ['2025-08-20', 'Nemotron Nano 2', 'Hybrid Mamba-Transformer for long “thinking traces”; FP8 pretraining at 20T tokens then compression/distillation; releases multiple checkpoints plus the “majority” of pre/post-training datasets', 1, 2],
    ['2025-09-09', 'K2-Think', 'Parameter-efficient math reasoning system: a 32B open-weights model with a test-time scaling recipe; positioned as fully open incl. training data/code', 1, 1],
    ['2025-09-23', 'LongCat-Flash-Thinking', '560B MoE reasoning model; staged recipe from long-CoT cold start to large-scale RL; open-source release', 1, 0],
    ['2025-10-21', 'Ring-1T', 'Trillion-scale “thinking model” with RL-scaling focus; bottlenecks and solutions for scaling RL at 1T; open model', 1, 0],
    ['2025-11-20', 'Olmo 3 Think', 'Fully open “model flow” release: the entire lifecycle (stages, checkpoints, data); Olmo 3 Think 32B as flagship open thinking model', 1, 1],
    ['2025-12-02', 'DeepSeek V3.2', 'Open-weight MoE frontier push: attention-efficiency changes, RL framework upgrades, data synthesis for agentic/reasoning performance', 1, 0],
    ['2025-12-05', 'K2-V2', '70B dense “360-open” model trained from scratch; 3-effort SFT-only post-training for controllable thinking', 1, 1],
    ['2025-12-15', 'Nemotron 3 Nano', '30B-A3B MoE hybrid Mamba-Transformer; 25T-token pretrain, SFT + large-scale RL; ships weights + recipe/code + most training data', 1, 2],
    ['2025-12-16', 'MiMo-V2-Flash', '309B MoE (15B active) for speed: hybrid SWA/GA attention + lightweight MTP; FP8 pretrain on 27T tokens; post-train with MOPD + large-scale agentic RL', 1, 0],
  ];
  function table5() {
    const el = $('#w-table5'); if (!el) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Filter" data-seg="f"></div></div><div class="single"><div class="scroll" id="t5-svg"></div></div>
      <p class="legend"><span style="color:${K.green}"><i></i>open weights and open data</span><span style="color:${K.blue}"><i></i>open weights only</span><span style="color:${K.grey}"><i></i>neither</span></p>
      <div class="readout" id="t5-out" style="margin-top:12px"></div>`);
    let sel = 0;
    const day = d => (Date.parse(d) - Date.parse('2025-01-01')) / 864e5;
    function draw() {
      const f = filt(), W = 900, row = 17, Tp = 10, H = Tp + T5.length * row + 34, L = 190, R = 20, X = d => L + day(d) / 365 * (W - L - R);
      let g = '';
      ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'].forEach((m, i) => { const x = X(`2025-${String(i + 1).padStart(2, '0')}-01`); g += `<line x1="${x}" x2="${x}" y1="${Tp}" y2="${H - 26}" stroke="#1d2029"/><text x="${x + 4}" y="${H - 10}">${m}</text>`; });
      T5.forEach((r, i) => {
        const show = f === 'all' || (f === 'data' && r[4]) || (f === 'weights' && r[3]);
        const x = X(r[0]), y = Tp + i * row + row / 2, c = r[4] ? K.green : r[3] ? K.blue : K.grey, on = i === sel;
        g += `<g data-i="${i}" style="cursor:pointer;opacity:${show ? 1 : 0.18}"><rect x="0" y="${y - row / 2}" width="${W}" height="${row}" fill="${on ? 'rgba(244,211,69,0.08)' : 'transparent'}"/>` +
          `<text x="${L - 12}" y="${y + 4}" text-anchor="end" style="fill:${on ? '#F4D345' : c};font-size:12px">${esc(r[1])}</text><line x1="${L}" x2="${x}" y1="${y}" y2="${y}" stroke="${c}" stroke-opacity="0.25"/>` +
          `<circle cx="${x}" cy="${y}" r="${on ? 6.5 : 5}" fill="${c}" stroke="${on ? '#F4D345' : 'none'}" stroke-width="2"/></g>`;
      });
      $('#t5-svg', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Table 5 of the book as a timeline">${g}</svg>`;
      $('#t5-svg', el).querySelectorAll('g[data-i]').forEach(n => { n.onclick = () => { sel = +n.dataset.i; draw(); }; });
      const r = T5[sel], nW = T5.filter(x => x[3]).length, nD = T5.filter(x => x[4]).length;
      const q2 = T5.filter(x => x[0] >= '2025-04-01' && x[0] < '2025-07-01').length, h2 = T5.filter(x => x[0] >= '2025-07-01').length;
      $('#t5-out', el).innerHTML = `<div class="big" style="font-size:1.3em">${esc(r[1])} <span style="font-size:0.6em;color:var(--muted)">${r[0]}</span></div><p>${esc(r[2])}</p>
        <dl><dt>Open weights</dt><dd>${r[3] ? 'yes' : 'no'}</dd><dt>Open data</dt><dd>${r[4] === 2 ? 'yes (most)' : r[4] ? 'yes' : 'no'}</dd></dl>
        <p>Click a row. Of the 26 reports, ${nW} released weights and ${nD} released data (two of them “most” of it). ${q2} came in the three months April to June, the quarter after DeepSeek R1; ${h2} in the second half of the year.</p>`;
    }
    const filt = seg(el, 'f', [['all', 'All 26'], ['weights', 'Open weights'], ['data', 'Open data']], draw);
    draw();
  }

  // ------------------------------------------------------------------ pass-rate histogram and the filter (measured)
  function passrates() {
    const el = $('#w-passrates'), T = RO.train; if (!el || !T) return;
    body(el, `<div class="row"><label for="pr-g">Group size <i>G</i> <input id="pr-g" type="range" min="2" max="64" step="1" value="16"><output id="pr-g-out">16</output></label>
      <label for="pr-lo">Keep from <input id="pr-lo" type="range" min="0" max="50" step="5" value="20"><output id="pr-lo-out">20%</output></label>
      <label for="pr-hi">to <input id="pr-hi" type="range" min="50" max="100" step="5" value="80"><output id="pr-hi-out">80%</output></label></div>
      <div class="split"><div class="scroll" id="pr-chart"></div><div class="readout" id="pr-out"></div></div>`);
    const h = T.hist_c, total = h.reduce((a, b) => a + b, 0);
    function draw() {
      const G = +$('#pr-g', el).value, lo = +$('#pr-lo', el).value / 100, hi = +$('#pr-hi', el).value / 100;
      $('#pr-g-out', el).textContent = G; $('#pr-lo-out', el).textContent = Math.round(lo * 100) + '%'; $('#pr-hi-out', el).textContent = Math.round(hi * 100) + '%';
      const W = 660, H = 380, L = 62, R = 18, Tm = 16, B = 48, ymax = 1200;
      const sx = c => L + c / 101 * (W - L - R), sy = v => H - B - Math.min(v, ymax) / ymax * (H - Tm - B), bw = (W - L - R) / 101;
      let g = `<rect x="${sx(lo * 100)}" y="${Tm}" width="${sx(hi * 100 + 1) - sx(lo * 100)}" height="${H - Tm - B}" fill="rgba(131,193,103,0.13)"/>`;
      for (const v of [0, 300, 600, 900, 1200]) g += `<line x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}" stroke="#1d2029"/><text x="${L - 8}" y="${sy(v) + 4}" text-anchor="end">${v.toLocaleString('en-US')}</text>`;
      for (const c of [0, 20, 40, 60, 80, 100]) g += `<text x="${sx(c) + bw / 2}" y="${H - B + 18}" text-anchor="middle">${c}%</text>`;
      let kept = 0, none = 0, varAll = 0, varKept = 0;
      h.forEach((n, c) => {
        const p = c / 100, inBand = p >= lo - 1e-9 && p <= hi + 1e-9;
        if (inBand) { kept += n; varKept += n * p * (1 - p); }
        varAll += n * p * (1 - p); none += n * (Math.pow(p, G) + Math.pow(1 - p, G));
        g += `<rect x="${sx(c)}" y="${sy(n)}" width="${Math.max(1, bw - 0.6)}" height="${H - B - sy(n)}" fill="${inBand ? K.green : c === 0 ? K.red : K.grey}"/>`;
      });
      g += `<text x="${sx(100) - 4}" y="${Tm + 12}" text-anchor="end" style="fill:${K.grey}">${h[100].toLocaleString('en-US')} at 100% ↑</text>`;
      g += `<text x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle">pass rate over 100 samples</text><text transform="translate(15 ${(Tm + H - B) / 2}) rotate(-90)" text-anchor="middle">training questions</text>`;
      $('#pr-chart', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Pass-rate histogram of GSM8K training questions for Qwen3-0.6B">${g}</svg>`;
      const meas = T.groups[String(G)];
      $('#pr-out', el).innerHTML = `<div class="big">${pct(none / total)} <span style="font-size:0.5em;color:var(--muted)">of groups of ${G} carry no signal</span></div><dl>
        <dt>Formula, Σ p<sup>G</sup> + (1 − p)<sup>G</sup></dt><dd>${pct(none / total)}${meas ? ` · sampled from the 100: ${pct(meas.no_signal_measured)}` : ''}</dd>
        <dt>Kept by the filter</dt><dd>${pct(kept / total)} of ${total.toLocaleString('en-US')} questions</dd>
        <dt>Mean p(1 − p), kept / all</dt><dd>${(varKept / Math.max(kept, 1)).toFixed(3)} / ${(varAll / total).toFixed(3)}</dd></dl>
        <p>Larger groups find signal in easier questions: at <i>G</i> = 64 a question solved 97% of the time still yields a wrong answer in most groups. Filtering and group size are two answers to the same problem.</p>`;
    }
    ['#pr-g', '#pr-lo', '#pr-hi'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ toy RLVR curves (measured)
  function toy() {
    const el = $('#w-toy'); if (!el || !TOY.easy) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Prompt mix" data-seg="mix"></div></div>
      <div class="split"><div class="scroll" id="toy-chart"></div><div class="readout" id="toy-out"></div></div>
      ${legend([{ color: K.grey, label: 'no filter' }, { color: K.green, label: 'offline filter, 20–80% from 16 samples (its samples counted)' }, { color: K.pink, label: 'online filter: resample groups with no signal' }])}
      <p class="src">Mean over 24 seeds of exact held-out pass@1 (512 questions never trained on). Every arm sees the same questions within a seed. ${TOY.setup ? `Toy: ${TOY.setup.M} strategies, G = ${TOY.setup.G}, B = ${TOY.setup.B}, Adam, learning rate ${TOY.setup.lr}.` : ''}</p>`);
    function draw() {
      const R = TOY[mix()], x = R.x, ys = R.curves;
      const lo = Math.floor(Math.min(...ys.none, ...ys.offline, ...ys.online) * 20) / 20, hi = Math.min(1, Math.ceil(Math.max(...ys.none, ...ys.offline, ...ys.online) * 20) / 20);
      const yt = []; for (let v = lo; v <= hi + 1e-9; v += 0.05) yt.push(+v.toFixed(2));
      $('#toy-chart', el).innerHTML = chart({ W: 660, H: 380, R: 34, xr: [0, TOY.setup.budget], xticks: [0, 6000, 12000, 18000, 24000], yr: [lo, hi], yticks: yt, yfmt: v => Math.round(100 * v) + '%',
        xlabel: 'rollouts generated', ylabel: 'held-out accuracy (pass@1)', aria: 'Toy RLVR learning curves',
        series: [['none', K.grey], ['offline', K.green], ['online', K.pink]].map(([k, c]) => ({ pts: x.map((v, i) => [v, ys[k][i]]), color: c, width: 2.4 })) });
      const F = R.final, g = R.generalization, st = R.start, ex = R.extras;
      $('#toy-out', el).innerHTML = `<div class="big">${pct(g.test_before)} → ${pct(g.test_after)} <span style="font-size:0.5em;color:var(--muted)">held out, no filter</span></div><dl>
        <dt>At the start</dt><dd>${pct(st.frac_band)} of questions in the band, ${pct(st.frac_all)} always solved</dd>
        <dt>Rollouts in zero-signal groups</dt><dd>none ${pct(ex.none.wasted_frac, 0)} · offline ${pct(ex.offline.wasted_frac, 0)} · online ${pct(ex.online.wasted_frac, 0)}</dd>
        <dt>Offline − none, at the end</dt><dd>${(F.offline.diff >= 0 ? '+' : '−') + Math.abs(F.offline.diff).toFixed(4)} ± ${F.offline.diff_se.toFixed(4)}</dd>
        <dt>Online − none, at the end</dt><dd>${(F.online.diff >= 0 ? '+' : '−') + Math.abs(F.online.diff).toFixed(4)} ± ${F.online.diff_se.toFixed(4)}</dd>
        <dt>Optimiser steps</dt><dd>none ${Math.round(ex.none.steps)} · offline ${Math.round(ex.offline.steps)} · online ${Math.round(ex.online.steps)}</dd></dl>`;
    }
    const mix = seg(el, 'mix', [['easy', 'Calibrated to GSM8K (mostly easy)'], ['spread', 'Spread-out difficulty']], draw);
    draw();
  }

  // ------------------------------------------------------------------ the clipped objective
  function clip() {
    const el = $('#w-clip'); if (!el) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Sign of the advantage" data-seg="sign"></div>
      <label for="cl-lo">ε<sub>low</sub> <input id="cl-lo" type="range" min="0.05" max="0.4" step="0.01" value="0.2"><output id="cl-lo-out">0.20</output></label>
      <label for="cl-hi">ε<sub>high</sub> <input id="cl-hi" type="range" min="0.05" max="0.5" step="0.01" value="0.28"><output id="cl-hi-out">0.28</output></label>
      <label for="cl-r">ratio ρ <input id="cl-r" type="range" min="0.5" max="1.6" step="0.01" value="1.25"><output id="cl-r-out">1.25</output></label></div>
      <div class="split"><div class="scroll" id="cl-chart"></div><div class="readout" id="cl-out"></div></div>`);
    function draw() {
      const A = sign() === 'pos' ? 1 : -1, lo = +$('#cl-lo', el).value, hi = +$('#cl-hi', el).value, rho = +$('#cl-r', el).value;
      $('#cl-lo-out', el).textContent = lo.toFixed(2); $('#cl-hi-out', el).textContent = hi.toFixed(2); $('#cl-r-out', el).textContent = rho.toFixed(2);
      const J = r => Math.min(r * A, Math.min(Math.max(r, 1 - lo), 1 + hi) * A);
      const grad = r => (r * A <= Math.min(Math.max(r, 1 - lo), 1 + hi) * A + 1e-12 ? A : 0);   // dJ/dρ: the unclipped branch is active
      const pts = []; for (let r = 0.5; r <= 1.6001; r += 0.005) pts.push([r, J(r)]);
      const o = { W: 660, H: 360, xr: [0.5, 1.6], yr: A > 0 ? [0.4, 1.6] : [-1.6, -0.4], xticks: [0.5, 0.75, 1, 1.25, 1.5], yticks: A > 0 ? [0.5, 1, 1.5] : [-1.5, -1, -0.5] };
      const S = scaler(o);
      // shade where the gradient is zero
      let shade = '', start = null;
      for (let r = 0.5; r <= 1.6001; r += 0.005) { const z = grad(r) === 0; if (z && start === null) start = r; if ((!z || r > 1.595) && start !== null) { shade += `<rect x="${S.sx(start)}" y="${S.T}" width="${S.sx(r) - S.sx(start)}" height="${S.H - S.T - S.B}" fill="rgba(202,163,232,0.14)"/>`; start = null; } }
      const svg = chart(Object.assign({}, o, { xlabel: 'probability ratio ρ of one token: new policy / old policy', ylabel: 'objective (higher is better)',
        vlines: [{ x: 1 - lo, label: '1 − ε low', color: K.lav }, { x: 1 + hi, label: '1 + ε high', color: K.lav }, { x: rho, label: 'ρ', color: K.yellow }],
        series: [{ pts, color: K.orange, width: 2.6 }, { pts: [[0.5, 0.5 * A], [1.6, 1.6 * A]], color: '#555', width: 1.2, dash: '4 4' }], aria: 'Clipped surrogate objective against the ratio' }));
      $('#cl-chart', el).innerHTML = inject(svg, shade);
      const g = grad(rho);
      $('#cl-out', el).innerHTML = `<div class="big">${g === 0 ? '0' : (g > 0 ? '+' : '−') + '1'} <span style="font-size:0.5em;color:var(--muted)">gradient of the objective at ρ = ${rho.toFixed(2)}</span></div><dl>
        <dt>Advantage</dt><dd>${A > 0 ? '+1 (a good token)' : '−1 (a bad token)'}</dd><dt>Objective</dt><dd>min(ρA, clip(ρ, 1 − ε<sub>low</sub>, 1 + ε<sub>high</sub>) A) = ${J(rho).toFixed(3)}</dd></dl>
        <p>Shaded: ratios where the token gets no gradient. ${A > 0 ? 'For a good token only the upper range matters: past 1 + ε<sub>high</sub> its probability may not grow further this step. Raising ε<sub>high</sub> from 0.2 to 0.28 is DAPO’s “clip-higher”.' : 'For a bad token only the lower range matters: below 1 − ε<sub>low</sub> it may not be pushed down further. Above 1 the objective stays unclipped, so a bad token that grew is always pushed back.'}</p>`;
    }
    const sign = seg(el, 'sign', [['pos', 'Advantage > 0'], ['neg', 'Advantage < 0']], draw);
    ['#cl-lo', '#cl-hi', '#cl-r'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ length rewards
  function lenpen() {
    const el = $('#w-lenpen'); if (!el) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Which reward" data-seg="kind"></div>
      <label for="lp-a">L<sub>max</sub> / longest <input id="lp-a" type="range" min="8192" max="32768" step="512" value="20480"><output id="lp-a-out"></output></label>
      <label for="lp-b">L<sub>cache</sub> / shortest <input id="lp-b" type="range" min="512" max="8192" step="256" value="4096"><output id="lp-b-out"></output></label></div>
      <div class="split"><div class="scroll" id="lp-chart"></div><div class="readout" id="lp-out"></div></div>`);
    function draw() {
      const k = kind(), a = +$('#lp-a', el).value, b = +$('#lp-b', el).value;
      $('#lp-a-out', el).textContent = a.toLocaleString('en-US'); $('#lp-b-out', el).textContent = b.toLocaleString('en-US');
      if (k === 'dapo') {
        const f = n => (n <= a - b ? 0 : n <= a ? (a - b - n) / b : -1), pts = []; for (let n = 0; n <= 32000; n += 64) pts.push([n, f(n)]);
        $('#lp-chart', el).innerHTML = chart({ W: 660, H: 340, R: 34, xr: [0, 32000], yr: [-1.2, 0.2], xticks: [0, 8000, 16000, 24000, 32000], yticks: [-1, -0.5, 0], xlabel: 'completion length, tokens', ylabel: 'length reward, added to correctness',
          vlines: [{ x: a - b, color: K.grey }, { x: a, label: 'L max', color: K.red }], series: [{ pts, color: K.gold, width: 2.6 }], aria: 'DAPO soft overlong punishment' });
        $('#lp-out', el).innerHTML = `<div class="big">${(a - b).toLocaleString('en-US')} <span style="font-size:0.5em;color:var(--muted)">tokens free of penalty</span></div><dl>
          <dt>Ramp</dt><dd>from 0 at ${(a - b).toLocaleString('en-US')} to −1 at ${a.toLocaleString('en-US')}</dd><dt>DAPO’s setting</dt><dd>L<sub>max</sub> = 20,480, L<sub>cache</sub> = 4,096</dd></dl>
          <p>DAPO (Yu et al., 2025) adds this to the correctness reward. The ramp warns before the hard cut-off, so a long but correct answer is not punished as hard as a truncated one. The sliders set L<sub>max</sub> and L<sub>cache</sub>.</p>`;
      } else {
        const hiL = Math.max(a, b + 1), loL = Math.min(b, a - 1), lam = n => 0.5 - (n - loL) / (hiL - loL);
        const right = [], wrong = []; for (let n = loL; n <= hiL; n += (hiL - loL) / 200) { right.push([n, lam(n)]); wrong.push([n, Math.min(0, lam(n))]); }
        $('#lp-chart', el).innerHTML = chart({ W: 660, H: 340, R: 34, xr: [0, 32000], yr: [-0.6, 0.6], xticks: [0, 8000, 16000, 24000, 32000], yticks: [-0.5, 0, 0.5], xlabel: 'completion length within one group, tokens', ylabel: 'length reward',
          series: [{ pts: right, color: K.green, width: 2.6 }, { pts: wrong, color: K.red, width: 2.6, dash: '6 4' }], hlines: [{ y: 0, color: '#555' }], aria: 'Kimi 1.5 length reward' });
        $('#lp-out', el).innerHTML = `<div class="big">λ = 0.5 − (len − min) / (max − min)</div><dl>
          <dt>Group’s shortest / longest</dt><dd>${loL.toLocaleString('en-US')} / ${hiL.toLocaleString('en-US')} tokens</dd><dt>Right answer</dt><dd>λ: +0.5 for the shortest, −0.5 for the longest</dd><dt>Wrong answer</dt><dd>min(0, λ): never a bonus</dd></dl>
          <p>Kimi 1.5 compares the completions of one prompt with each other, so the reward is relative: the shortest correct answer earns most. Here the sliders set the group’s longest and shortest completion.</p>
          ${legend([{ color: K.green, label: 'correct' }, { color: K.red, label: 'wrong' }])}`;
      }
    }
    const kind = seg(el, 'kind', [['dapo', 'DAPO overlong penalty'], ['kimi', 'Kimi 1.5 length reward']], draw);
    ['#lp-a', '#lp-b'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ advantage normalisation
  function norm() {
    const el = $('#w-norm'); if (!el) return;
    body(el, `<div class="row"><label for="nm-g">Group size <i>G</i> <input id="nm-g" type="range" min="2" max="16" step="1" value="8"><output id="nm-g-out">8</output></label>
      <label for="nm-a">Prompt 1 right <input id="nm-a" type="range" min="0" max="8" step="1" value="1"><output id="nm-a-out">1</output></label>
      <label for="nm-b">Prompt 2 right <input id="nm-b" type="range" min="0" max="8" step="1" value="4"><output id="nm-b-out">4</output></label></div>
      <div class="split"><div id="nm-bars"></div><div class="readout" id="nm-out"></div></div>`);
    const std = xs => { const m = xs.reduce((a, b) => a + b, 0) / xs.length; return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1)); };
    function draw() {
      const G = +$('#nm-g', el).value; ['#nm-a', '#nm-b'].forEach(id => { $(id, el).max = G; });
      const ca = Math.min(+$('#nm-a', el).value, G), cb = Math.min(+$('#nm-b', el).value, G);
      $('#nm-g-out', el).textContent = G; $('#nm-a-out', el).textContent = ca; $('#nm-b-out', el).textContent = cb;
      const ra = Array.from({ length: G }, (_, i) => (i < ca ? 1 : 0)), rb = Array.from({ length: G }, (_, i) => (i < cb ? 1 : 0));
      const cen = r => { const m = r.reduce((a, b) => a + b, 0) / r.length; return r.map(v => v - m); };
      const A = cen(ra), B = cen(rb), all = A.concat(B), sB = std(all), sa = std(ra), sb = std(rb), eps = 1e-4;
      const ways = { none: [A, B], group: [A.map(v => v / (sa + eps)), B.map(v => v / (sb + eps))], batch: [A.map(v => v / (sB + eps)), B.map(v => v / (sB + eps))] };
      const pick = (arr, r, right) => { const i = r.indexOf(right ? 1 : 0); return i < 0 ? null : arr[i]; };
      const NAMES = { group: 'per group (GRPO)', batch: 'whole batch (Magistral, MiMo)', none: 'no scaling (Dr. GRPO)' };
      const vmax = Math.max(1, ...Object.values(ways).flat(2).map(Math.abs));
      const row = (lab, v, col) => `<div class="b"><span>${lab}</span><span>${v === null ? '' : `<i style="width:${(50 * Math.abs(v) / vmax).toFixed(1)}%;margin-left:${v < 0 ? (50 - 50 * Math.abs(v) / vmax).toFixed(1) : 50}%;background:${col}"></i>`}</span><span>${v === null ? '—' : (v < 0 ? '−' : '+') + Math.abs(v).toFixed(2)}</span></div>`;
      $('#nm-bars', el).innerHTML = Object.keys(NAMES).map(k => `<p style="margin:12px 0 6px;font:500 13px var(--sans);color:var(--muted)">${NAMES[k]}</p><div class="bars">
        ${row('P1 right', pick(ways[k][0], ra, true), K.orange)}${row('P1 wrong', pick(ways[k][0], ra, false), K.orange)}${row('P2 right', pick(ways[k][1], rb, true), K.orange)}${row('P2 wrong', pick(ways[k][1], rb, false), K.orange)}</div>`).join('');
      const gA = pick(ways.group[0], ra, true), gB = pick(ways.group[1], rb, true), nA = pick(ways.none[0], ra, true), nB = pick(ways.none[1], rb, true);
      const ratio = (x, y) => (x === null || y === null || Math.abs(y) < 1e-9 ? null : x / y);
      const rg = ratio(gA, gB), rn = ratio(nA, nB);
      $('#nm-out', el).innerHTML = `<div class="big">${rg === null ? '—' : rg.toFixed(2) + '×'} <span style="font-size:0.5em;color:var(--muted)">P1’s right answer vs P2’s, per-group scaling</span></div><dl>
        <dt>Without scaling</dt><dd>${rn === null ? '—' : rn.toFixed(2) + '×'}</dd><dt>Group stds (n − 1)</dt><dd>${sa.toFixed(3)} and ${sb.toFixed(3)}</dd><dt>Batch std</dt><dd>${sB.toFixed(3)}</dd></dl>
        <p>Dividing by each group’s own standard deviation inflates the advantages of prompts that are almost always wrong or almost always right, whose std is small. Scaling by the batch keeps the ratio between prompts that the rewards gave; no scaling keeps it too, at a different size. Set both prompts to the same count and all three agree up to scale. With 0 or <i>G</i> right a group has no signal at all, whatever the scaling.</p>`;
    }
    ['#nm-g', '#nm-a', '#nm-b'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  }

  try { extractor(); scaling(); length(); table5(); passrates(); toy(); clip(); lenpen(); norm(); } catch (e) { console.error('[ch07 widgets]', e); }
  Companion.applyOnly();
})();
