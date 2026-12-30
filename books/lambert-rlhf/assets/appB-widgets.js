/* Lambert, RLHF, Appendix B — interactive and measured figures. Data: window.APPB (assets/appB-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.APPB || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
  function seg(el, name, options, onchange) {
    const want = new URLSearchParams(location.search).get(name);           // for checking: ?m=lc opens that view
    let cur = options.some(o => o[0] === want) ? want : options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }

  // The JavaScript twin of style_features in code/appB_examples.py (same rules, same order).
  function styleFeatures(text) {
    const prose = text.replace(/```[\s\S]*?(?:```|$)/g, '');
    const lines = prose.split('\n');
    return {
      words: text.split(/\s+/).filter(Boolean).length,
      paragraphs: text.split(/\n\s*\n/).filter(b => b.trim()).length,
      list_items: lines.filter(l => /^\s*(?:[-*+•]|\d+[.)])\s/.test(l)).length,
      bold: (prose.match(/\*\*[^*\n]+\*\*|__[^_\n]+__/g) || []).length,
      headers: lines.filter(l => /^\s*#{1,6}\s/.test(l)).length,
      emojis: (text.match(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/gu) || []).length,
    };
  }

  // ------------------------------------------------------------------ the completions library, every model pair
  function library() {
    const el = $('#w-library'), S = D.style; if (!el || !S) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Feature" data-seg="feat"></div></div>
      <div class="split"><div class="scroll" id="lib-chart"></div><div class="readout" id="lib-out"></div></div>
      ${legend([{ color: K.teal, label: 'instruction-tuned (SFT) checkpoint' }, { color: K.blue, label: 'after preference tuning' }])}
      <p class="src">Mean over 16 prompts × 3 samples per model. Data: <code>rlhfbook.com/data/library.json</code>, the data behind the book’s completions library; counts by <code>style_features</code>; log <code>data/appB-style-2026-11-29.txt</code>.</p>`);
    const NAMES = { words: 'words per answer', list_items: 'list items per answer', bold: 'bold spans per answer', paragraphs: 'paragraphs per answer' };
    const feat = seg(el, 'feat', [['words', 'Words'], ['list_items', 'List items'], ['bold', 'Bold'], ['paragraphs', 'Paragraphs']], draw);
    function draw() {
      const f = feat(), P = S.pairs.slice().sort((a, b) => b[f].rlhf - a[f].rlhf);
      const W = 640, rowH = 34, T = 30, L = 170, R = 60, H = T + rowH * P.length + 34;
      const max = Math.max(...P.map(p => Math.max(p[f].sft, p[f].rlhf))) * 1.08;
      const sx = v => L + v / max * (W - L - R);
      let g = '';
      const step = max > 200 ? 100 : max > 20 ? 5 : max > 8 ? 2 : 1;
      for (let v = 0; v <= max; v += step) g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T - 8}" y2="${H - 30}" stroke="#1d2029"/><text x="${sx(v)}" y="${H - 12}" text-anchor="middle">${v}</text>`;
      P.forEach((p, i) => {
        const y = T + i * rowH + rowH / 2, a = sx(p[f].sft), b = sx(p[f].rlhf);
        g += `<text x="${L - 10}" y="${y + 4}" text-anchor="end">${esc(p.name)}</text>`;
        g += `<line x1="${a}" x2="${b}" y1="${y}" y2="${y}" stroke="#666" stroke-width="2"/>`;
        g += `<circle cx="${a}" cy="${y}" r="6" fill="${K.teal}"/><circle cx="${b}" cy="${y}" r="6" fill="${K.blue}"/>`;
        g += `<text x="${Math.max(a, b) + 12}" y="${y + 4}" style="fill:#bbb">${p[f].diff >= 0 ? '+' : '−'}${Math.abs(p[f].diff).toFixed(f === 'words' ? 0 : 1)}</text>`;
      });
      $('#lib-chart', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${NAMES[f]}, before and after preference tuning, for nine model pairs">${g}</svg>`;
      const pool = S.pooled[f], ratio = S.pairs.map(p => p.words.rlhf / p.words.sft);
      $('#lib-out', el).innerHTML = `<div class="big">${pool.diff >= 0 ? '+' : '−'}${Math.abs(pool.diff).toFixed(f === 'words' ? 0 : 1)} <span style="font-size:0.5em;color:var(--muted)">${NAMES[f]}, after minus before</span></div><dl>
        <dt>Standard error</dt><dd>± ${pool.se.toFixed(f === 'words' ? 0 : 2)} (9 pairs × 16 prompts, paired by prompt)</dd>
        <dt>Length ratio</dt><dd>${Math.min(...ratio).toFixed(2)}× to ${Math.max(...ratio).toFixed(2)}× across the nine pairs</dd>
        <dt>Longer after tuning</dt><dd>${S.pairs.reduce((p, x) => p + x.longer_on, 0)} of ${16 * S.pairs.length} prompt–pair cells</dd></dl>
        <p>${f === 'words' ? 'Every pair gets longer, and for every pair the difference is more than twice its standard error. The oldest pair (Tülu 2 7B, 2023) grows least.' : f === 'list_items' || f === 'bold' ? 'The newer pairs (Tülu 3, OLMo 2) add lists and bold far more than the 2023–24 ones (OLMo 7B, Tülu 2), whose preference stages added length but little Markdown.' : 'More paragraphs mostly means more, shorter blocks: a list item on its own line counts as a paragraph when blank lines separate the items.'}</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ measure your own text
  function fingerprint() {
    const el = $('#w-fingerprint'), S = D.style; if (!el || !S) return;
    const sample = 'Sure' + String.fromCharCode(33) + ' 😊 Here is a quick overview:\n\n## Key points\n\n1. **Speed:** it is fast.\n2. **Cost:** it is cheap.\n- One more thing.\n\nHope this helps' + String.fromCharCode(33);
    body(el, `<div class="split"><div><label for="fp-text" style="display:block;font-family:var(--sans);font-size:13px;color:var(--muted);margin-bottom:6px">Paste any answer here (Markdown as written, not rendered)</label>
      <textarea id="fp-text" rows="12" spellcheck="false" style="width:100%;box-sizing:border-box;background:#0d0f14;color:#ddd;border:1px solid #2a2e3a;border-radius:6px;padding:10px;font-family:var(--mono);font-size:12.5px;line-height:1.45;resize:vertical"></textarea></div>
      <div class="readout" id="fp-out"></div></div>`);
    const ta = $('#fp-text', el); ta.value = sample;
    const rows = ['words', 'paragraphs', 'list_items', 'bold', 'headers', 'emojis'];
    function draw() {
      const f = styleFeatures(ta.value), a = S.book_pair.sft, b = S.book_pair.rlhf;
      $('#fp-out', el).innerHTML = `<div class="tablewrap"><table class="data"><thead><tr><th>Feature</th><th>Your text</th><th style="color:${K.teal}">Book, SFT</th><th style="color:${K.blue}">Book, DPO</th></tr></thead><tbody>${
        rows.map(r => `<tr><td>${r.replace('_', ' ')}</td><td><b>${f[r]}</b></td><td>${a[r]}</td><td>${b[r]}</td></tr>`).join('')}</tbody></table></div>
        <p>The same rules as <code>style_features</code> in Python: list items are lines that start with “- ”, “* ”, “+ ”, “• ” or “1. ”; bold is text inside ** **; headers are lines that start with #; anything inside a fenced code block is ignored for the Markdown counts.</p>`;
    }
    ta.oninput = draw; draw();
  }

  // ------------------------------------------------------------------ the AlpacaEval 2.0 leaderboard: length against win rate
  function board() {
    const el = $('#w-board'), A = D.alpaca; if (!el || !A) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Measure" data-seg="m"></div></div>
      <div class="split"><div class="scroll" id="bd-chart"></div><div class="readout" id="bd-out"></div></div>
      ${legend([{ color: K.grey, label: `the other ${A.n - 10} models on the board` }, { color: K.pink, label: 'one model, prompted concise → default → verbose' }, { color: K.teal, label: 'GPT-4 (0314)' }])}
      <p class="src">Public AlpacaEval 2.0 leaderboard (weighted GPT-4 Turbo judge, baseline GPT-4 Turbo, 805 instructions), fetched 2026-11-29 from the <code>alpaca_eval</code> repository: <code>data/appB-alpacaeval2-leaderboard-2026-11-29.csv</code>. Analysis: <code>checks/appB_alpaca.py</code>.</p>`);
    const m = seg(el, 'm', [['wr', 'Raw win rate'], ['lc', 'Length-controlled win rate']], draw);
    const lx = v => Math.log10(v);
    function draw() {
      const key = m(), idx = key === 'wr' ? 2 : 3, W = 660, H = 420, L = 58, R = 18, T = 16, B = 48;
      const xr = [lx(250), lx(6000)], yr = [0, 80];
      const sx = v => L + (lx(v) - xr[0]) / (xr[1] - xr[0]) * (W - L - R), sy = v => H - B - (v - yr[0]) / (yr[1] - yr[0]) * (H - T - B);
      let g = '';
      for (const v of [300, 500, 1000, 2000, 5000]) g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${H - B}" stroke="#1d2029"/><text x="${sx(v)}" y="${H - B + 18}" text-anchor="middle">${v.toLocaleString('en-US')}</text>`;
      for (const v of [0, 20, 40, 60, 80]) g += `<line x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}" stroke="#1d2029"/><text x="${L - 8}" y="${sy(v) + 4}" text-anchor="end">${v}%</text>`;
      g += `<text x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle">average answer length, characters (log scale)</text>`;
      g += `<text transform="translate(15 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${key === 'wr' ? 'raw win rate' : 'length-controlled win rate'}</text>`;
      const trip = new Set(A.triplets.flatMap(t => t.pts.map(p => p.name)));
      for (const r of A.models) if (!trip.has(r[0]) && r[0] !== 'gpt4_0314') g += `<circle cx="${sx(r[1]).toFixed(1)}" cy="${sy(r[idx]).toFixed(1)}" r="3.2" fill="${K.grey}" opacity="0.55"><title>${esc(r[0])}: ${r[1]} chars, WR ${r[2]}, LC ${r[3]}</title></circle>`;
      const g4 = A.gpt4;
      const halo = 'paint-order:stroke;stroke:#111318;stroke-width:4px;stroke-linejoin:round';
      g += `<circle cx="${sx(g4.len)}" cy="${sy(g4[key])}" r="6" fill="${K.teal}"/><text x="${sx(g4.len) - 10}" y="${sy(g4[key]) + 18}" text-anchor="end" style="fill:${K.teal};${halo}">GPT-4 0314</text>`;
      const short = { gpt4_0613: 'GPT-4 0613', 'Mixtral-8x7B-Instruct-v0.1': 'Mixtral 8x7B', 'gpt-3.5-turbo-1106': 'GPT-3.5 1106' };
      for (const t of A.triplets) {
        const pts = t.pts.map(p => [sx(p.len), sy(p[key])]);
        g += `<path d="M${pts.map(p => p.map(v => v.toFixed(1)).join(' ')).join('L')}" fill="none" stroke="${K.pink}" stroke-width="2"/>`;
        pts.forEach((p, i) => { g += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="${i === 1 ? 5 : 4}" fill="${i === 1 ? K.pink : '#000'}" stroke="${K.pink}" stroke-width="2"/>`; });
        const at = { gpt4_0613: [0, -12, 'middle'], 'Mixtral-8x7B-Instruct-v0.1': [9, 4, 'start'], 'gpt-3.5-turbo-1106': [6, 18, 'start'] }[t.base];
        g += `<text x="${pts[2][0] + at[0]}" y="${pts[2][1] + at[1]}" text-anchor="${at[2]}" style="fill:${K.pink};${halo}">${short[t.base]}</text>`;
      }
      $('#bd-chart', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Win rate against answer length on AlpacaEval 2.0">${g}</svg>`;
      const rows = A.triplets.map(t => `<dt>${short[t.base]}</dt><dd>length ×${(t.pts[2].len / t.pts[0].len).toFixed(2)}: ${key === 'wr' ? 'raw' : 'LC'} ${t[key === 'wr' ? 'dwr' : 'dlc'] >= 0 ? '+' : '−'}${Math.abs(t[key === 'wr' ? 'dwr' : 'dlc']).toFixed(1)} points</dd>`).join('');
      $('#bd-out', el).innerHTML = `<div class="big">r = ${A['pearson_' + key].toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">correlation with log length, ${A.n} models</span></div>
        <dl><dt>95% interval</dt><dd>${A['ci_' + key][0].toFixed(2)} to ${A['ci_' + key][1].toFixed(2)} (bootstrap over models)</dd>${rows}</dl>
        <p>${key === 'wr' ? `Longer models win more. The pink paths are the AlpacaEval authors’ own test: the same model told to be concise or verbose. Asking for more words buys ${A.triplets.map(t => t.dwr.toFixed(0)).join(', ')} points of raw win rate.`
          : `The correction does not remove the correlation (better models may also write more), but it shrinks it, and it flattens Mixtral’s path almost completely (${A.triplets[1].dlc >= 0 ? '+' : ''}${A.triplets[1].dlc.toFixed(1)}). For GPT-4 0613 the verbose prompt still gains 12 points over the concise one after correction; a likely reason is that its concise answers left things out.`}</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ a judge with a length bias, live
  function lcsim() {
    const el = $('#w-lcsim'), AB = Companion.appB; if (!el || !AB) return;
    body(el, `<div class="row">
        <label for="lc-gap">quality gap <input id="lc-gap" type="range" min="-1" max="1" step="0.05" value="0"><output id="lc-gap-out">0.00</output></label>
        <label for="lc-ratio">length ratio <input id="lc-ratio" type="range" min="0.5" max="2.5" step="0.05" value="1.8"><output id="lc-ratio-out">1.80×</output></label>
        <label for="lc-bias">judge’s length bias <input id="lc-bias" type="range" min="0" max="2.5" step="0.05" value="1.2"><output id="lc-bias-out">1.20</output></label></div>
      <div class="split"><div id="lc-bars"></div><div class="readout" id="lc-out"></div></div>`);
    const v = id => +$('#' + id, el).value;
    function draw() {
      $('#lc-gap-out', el).textContent = v('lc-gap').toFixed(2); $('#lc-ratio-out', el).textContent = v('lc-ratio').toFixed(2) + '×'; $('#lc-bias-out', el).textContent = v('lc-bias').toFixed(2);
      const seed = 4242, J = AB.simJudge(seed, 805, v('lc-gap'), v('lc-ratio'), v('lc-bias')), raw = J.prefs.reduce((p, x) => p + x, 0) / 805;
      const [a, b] = AB.lcFit(J.prefs, J.z);
      const T = AB.simJudge(seed, 805, v('lc-gap'), v('lc-ratio'), 0), truth = T.prefs.reduce((p, x) => p + x, 0) / 805;
      const bar = (lab, x, c) => `<div class="b"><span>${lab}</span><span><i style="width:${(100 * x).toFixed(1)}%;background:${c}"></i></span><span>${(100 * x).toFixed(1)}%</span></div>`;
      $('#lc-bars', el).innerHTML = `<div class="bars" style="margin-top:10px">${bar('raw', raw, K.gold)}${bar('LC', AB.sig(a), K.yellow)}${bar('no bias', truth, K.teal)}</div>
        <p class="src">raw: what the biased judge reports · LC: <code>lc_win_rate</code> on the same 805 verdicts · no bias: the same instructions and noise, judged with length bias 0.</p>`;
      $('#lc-out', el).innerHTML = `<dl><dt>Fitted φ (length)</dt><dd>${b.toFixed(2)}</dd><dt>Fitted θ (model)</dt><dd>${a.toFixed(2)}</dd><dt>LC − no bias</dt><dd>${(100 * (AB.sig(a) - truth)).toFixed(1)} points</dd></dl>
        <p>${Math.abs(AB.sig(a) - truth) < 0.03 ? 'The correction recovers the unbiased win rate to within a few points.' : 'The correction misses here. The fitted curve is a single logistic in θ and φ, while the true win rate averages a logistic over instructions of different difficulty; with a large quality gap the two differ. AlpacaEval adds an instruction-difficulty term for this reason.'} Try a model that is truly better and also shorter (gap 0.5, ratio 0.6): the raw rate undersells it.</p>`;
    }
    ['lc-gap', 'lc-ratio', 'lc-bias'].forEach(id => { $('#' + id, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ the length term in DPO, measured on the toy
  function rdpo() {
    const el = $('#w-rdpo'), R = D.rdpo; if (!el || !R) return;
    const al = R.alphas, row = a => R.table[String(a)] || R.table[a.toFixed(1)];
    const lenPts = al.map(a => [a, 100 * row(a).len[0]]);
    const gl = al.map(a => [a, row(a).gain_long[0]]), gs = al.map(a => [a, row(a).gain_short[0]]), q = al.map(a => [a, row(a).q[0]]);
    const cw = { W: 440, H: 300, L: 58, R: 16 };
    body(el, `<div class="split" style="grid-template-columns:repeat(auto-fit,minmax(280px,1fr))"><div class="scroll">${chart(Object.assign({}, cw, { xr: [0, 0.4], yr: [350, 600], xticks: al, yticks: [350, 400, 450, 500, 550, 600], xlabel: 'α, the length term (per 100 tokens)', ylabel: 'average length, tokens',
        series: [{ pts: lenPts, color: K.lav, points: true, width: 2.4 }], hlines: [{ y: 100 * R.ref_len[0], label: `reference ${Math.round(100 * R.ref_len[0])}`, color: '#888' }],
        vlines: [{ x: R.cross, label: `α = ${R.cross.toFixed(2)}`, color: K.lav }], aria: 'Length of the trained policy against alpha' }))}</div>
      <div class="scroll">${chart(Object.assign({}, cw, { xr: [0, 0.4], yr: [-0.2, 1.4], xticks: al, yticks: [0, 0.4, 0.8, 1.2], xlabel: 'α, the length term (per 100 tokens)', ylabel: 'gain over the reference',
        series: [{ pts: gl, color: K.pink, points: true, width: 2.2 }, { pts: gs, color: K.pink, points: true, width: 2.2, dash: '6 4' }, { pts: q, color: K.gold, points: true, width: 2.2 }], aria: 'Each labeler group’s gain against alpha' }))}</div></div>
      ${legend([{ color: K.lav, label: 'length of what the policy writes' }, { color: K.pink, label: 'gain for the like-long labelers (solid) and like-short ones (dashed)' }, { color: K.gold, label: 'quality' }])}
      <p class="src">Ten seeds; standard errors are about 10 tokens for length and 0.08–0.11 for the gains and quality, but the change with α is measured on the same seeds (paired): −44 ± 2 tokens per 0.1 of α. Log: <code>data/appB-rdpo-2026-11-29.txt</code>.</p>`);
  }

  function all() { library(); fingerprint(); board(); lcsim(); rdpo(); }
  try { all(); } catch (e) { console.error('[appB widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details.answer').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
