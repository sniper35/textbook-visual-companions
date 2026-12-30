/* Xiao & Zhu, Sections 3.3-3.4 — interactive and measured figures. Data: window.CH03C (assets/ch03c-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH03C || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const pct = v => Math.round(v * 100) + '%';
  const fmt = n => Math.round(n).toLocaleString('en-US');
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  const missing = (el, file) => { if (el) body(el, `<p class="src">The data for this figure (<code>${file}</code>) is missing; run the check named in the hero.</p>`); };

  // ------------------------------------------------------------------ table: the five searches (3.3.1)
  function searchTable() {
    const t = $('#t-search'), S = D.search; if (!t) return;
    if (!S || !S.seeds) { missing(t, 'data/ch03c-search.json'); return; }
    const ref = S.reference || {};
    t.innerHTML = `<table class="data"><thead><tr><th>Seed</th><th>Best prompt after ${S.rounds_n || 15} rounds</th><th>Per-token prob., start → end</th><th>Exact match</th></tr></thead><tbody>${
      S.seeds.map(r => `<tr><td>${r.seed}${r.seed === 3 ? ' (Scene 2)' : ''}</td><td><code>${esc(r.best)}</code></td><td>${Math.exp(r.leader_by_round[0]).toFixed(3)} → ${Math.exp(r.best_score).toFixed(2)}</td><td>${pct(r.best_acc)}</td></tr>`).join('')
    }${Object.entries(ref).map(([c, v]) => `<tr><td>by hand</td><td><code>${esc(c)}</code></td><td>${Math.exp(v.score).toFixed(3)}</td><td>${pct(v.acc)}</td></tr>`).join('')}</tbody></table>`;
  }

  // ------------------------------------------------------------------ measured: context distillation
  function distill() {
    const el = $('#w-distill'), R = D.distill; if (!el) return;
    if (!R || !R.runs) { missing(el, 'data/ch03c-distill.json'); return; }
    const every = R.every, steps = R.steps;
    const C3 = [['full_kl', 'student = all weights, KL loss (3.16)', K.teal, null], ['full_hard', 'student = all weights, teacher’s tokens (3.15)', K.gold, '6 4'], ['sigma_kl', 'frozen model + σ of 4 vectors, KL loss (3.25)', K.blue, null]];
    const series = [];
    C3.forEach(([k, , col, dash]) => {
      const run = R.runs[k];
      run.curves.forEach(c => series.push({ pts: c.map((v, i) => [i * every, v]), color: col, width: 1, opacity: 0.35, dash }));
      series.push({ pts: run.mean.map((v, i) => [i * every, v]), color: col, width: 2.6, dash, points: true });
    });
    const F = R.runs.full_kl.forgot, H = R.runs.full_hard.forgot, names = Object.keys(F[0]);
    const mean = (arr, k) => arr.reduce((a, f) => a + f[k], 0) / arr.length;
    const instr = { copy: 'copy the letters', reverse: 'reverse the letters', sort: 'sort the letters', shift: 'shift each letter' };
    body(el, `<div class="single"><div class="scroll">${chart({ W: 900, H: 360, xr: [0, steps], xticks: [0, 50, 100, 150, 200, 250, 300], yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: pct,
      xlabel: 'training steps (batch of 64 unlabelled inputs)', ylabel: `exact match with “${R.short}”`, series, aria: 'Student accuracy during context distillation' })}</div></div>
      ${legend(C3.map(c => ({ color: c[2], label: c[1] })))}
      <p class="src">Thick lines: mean of 3 seeds; thin lines: each seed. The two whole-model curves lie on top of each other (see the text). Teacher: the frozen model reading “${R.long}”, exact match 100%. Learning rates: ${R.runs.full_kl.lr} for the whole student, ${R.runs.sigma_kl.lr} for σ. Log: <code>data/ch03c-distill-2026-11-29.txt</code>.</p>
      <div class="tablewrap"><table class="data"><thead><tr><th>After distilling, the whole-model student given…</th><th>KL loss, 3 seeds</th><th>teacher’s tokens, 3 seeds</th><th>before distilling</th></tr></thead><tbody>${
        names.map(k => `<tr><td><code>${instr[k] || k}</code> (${k})</td><td>${F.map(f => pct(f[k])).join(', ')}</td><td>${H.map(f => pct(f[k])).join(', ')}</td><td>100%</td></tr>`).join('')
      }</tbody></table></div>
      <p class="src">Exact match on 500 held-out inputs. The σ student cannot forget anything: the model under it is frozen.</p>`);
    void mean;
  }

  // ------------------------------------------------------------------ explore: counting trainable numbers
  function counter() {
    const el = $('#w-count'); if (!el) return;
    const tiny = (D.identities && D.identities.counts && D.identities.counts.total) || 108191;
    const P = [['tiny', 'this page’s tiny model', 2, 64, tiny], ['gpt2', 'GPT-2 small', 12, 768, 124439808], ['l7', 'Llama 2 7B', 32, 4096, 6738415616], ['l70', 'Llama 3 70B', 80, 8192, 70553706496]];
    body(el, `
      <div class="row"><div class="seg" role="group" aria-label="Model" data-seg="model"></div></div>
      <div class="row">
        <label for="cnt-n">soft vectors <i>n</i> <input id="cnt-n" type="range" min="1" max="100" step="1" value="20"><output id="cnt-n-out">20</output></label>
        <label for="cnt-r">LoRA rank <i>r</i> <input id="cnt-r" type="range" min="1" max="64" step="1" value="8"><output id="cnt-r-out">8</output></label>
      </div>
      <div class="split"><div id="cnt-bars"></div><div class="readout" id="cnt-out"></div></div>`);
    const model = seg(el, 'model', P.map(p => [p[0], p[1]]), draw);
    function draw() {
      const p = P.find(x => x[0] === model()), L = p[2], d = p[3], total = p[4];
      const n = +$('#cnt-n', el).value, r = +$('#cnt-r', el).value;
      $('#cnt-n-out', el).textContent = n; $('#cnt-r-out', el).textContent = r;
      const rows = [
        ['prompt tuning', 'n × d', n * d, K.teal],
        ['prefix tuning, the book’s form', 'L × n × d', L * n * d, K.teal],
        ['prefix tuning, keys and values', '2 × L × n × d', 2 * L * n * d, K.teal],
        ['LoRA on W_q and W_v', 'L × 2 × r(d + d)', L * 2 * r * 2 * d, K.lav],
        ['full fine-tuning', 'every weight', total, K.grey]];
      const lmax = Math.log10(total), lmin = 1;
      $('#cnt-bars', el).innerHTML = `<div class="bars">${rows.map(([name, f, v, col]) => `<div class="b" style="grid-template-columns: 12.5em 1fr 7.5em"><span>${name}</span><span><i style="width:${(100 * (Math.log10(v) - lmin) / (lmax - lmin)).toFixed(1)}%;background:${col}"></i></span><span>${fmt(v)}</span></div>`).join('')}</div>
        <p class="src">Bars on a log scale, from 10 to the size of the model. Formulas use the model’s width <i>d</i> and depth <i>L</i> only; they ignore that some models’ value maps are narrower than <i>d</i> (grouped-query attention).</p>`;
      const pf = L * n * d;
      $('#cnt-out', el).innerHTML = `<div class="big">${(100 * pf / total).toPrecision(2)}% <small>of the weights, for book-style prefixes</small></div><dl>
        <dt>Model</dt><dd>${p[1]}: <i>L</i> = ${L}, <i>d</i> = ${fmt(d)}, ${fmt(total)} weights</dd>
        <dt>Prompt tuning</dt><dd>${fmt(n * d)} numbers, ${(100 * n * d / total).toPrecision(2)}%</dd>
        <dt>LoRA, rank ${r}</dt><dd>${fmt(L * 4 * r * d)} numbers, ${(100 * L * 4 * r * d / total).toPrecision(2)}%</dd></dl>
        <p>Every parameter-efficient method trains a tiny fraction once the model is large (on this tiny model, large <i>n</i> or <i>r</i> is a substantial share). The fraction shrinks as models grow, because the counts grow with <i>L</i> × <i>d</i> while the model grows with <i>L</i> × <i>d</i><sup>2</sup>. Soft prompts also cost context: ${n} position${n === 1 ? '' : 's'} of every input.</p>`;
    }
    $('#cnt-n', el).oninput = draw; $('#cnt-r', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ measured: soft prompts against the alternatives
  function soft() {
    const el = $('#w-soft'); if (!el) return;
    if (!D.softA || !D.softB) { missing(el, 'data/ch03c-softA.json, data/ch03c-softB.json'); return; }
    const M = [['prompt', 'prompt tuning (x: n × d)', K.teal], ['prefix', 'prefix tuning (x: L × n × d)', K.orange], ['lora', 'LoRA on W_q, W_v (r = 1, 4)', K.lav], ['full', 'full fine-tuning', K.grey]];
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Task" data-seg="task"></div></div><div class="single"><div class="scroll" id="soft-chart"></div></div>
      ${legend(M.map(m => ({ color: m[2], label: m[1] })))}<div class="tablewrap" id="soft-table"></div>
      <p class="src">Each point is one training run of 400 steps; the line joins the means of 3 seeds. Exact match on 500 held-out inputs, with no instruction in the input. Logs: <code>data/ch03c-softA-2026-11-29.txt</code>, <code>data/ch03c-softB-2026-11-29.txt</code>.</p>`);
    const task = seg(el, 'task', [['A', 'Task A: reverse, a skill the model has'], ['B', 'Task B: reverse then shift, never trained']], draw);
    function draw() {
      const R = task() === 'A' ? D.softA : D.softB, series = [];
      M.forEach(([k, , col]) => {
        const rows = R.rows.filter(r => r.kind === k);
        series.push({ pts: rows.map(r => [r.params, r.mean]), color: col, width: 2.4 });
        rows.forEach(r => r.acc.forEach((a, j) => series.push({ pts: [[r.params * (1 + 0.06 * (j - 1)), a]], color: col, points: true, width: 0 })));
      });
      $('#soft-chart', el).innerHTML = chart({ W: 900, H: 380, xlog: true, xr: [48, 600000], xticks: [64, 256, 1024, 4096, 16384, 65536], xfmt: v => fmt(v), yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: pct,
        xlabel: 'trained numbers (log scale)', ylabel: 'exact match', series, vlines: [{ x: 108191, label: 'all 108,191', color: '#777' }], aria: 'Accuracy against the number of trained parameters' });
      const lr = R.lr;
      $('#soft-table', el).innerHTML = `<table class="data"><thead><tr><th>Method</th><th>Size</th><th>Trained numbers</th><th>Mean ± s.e.</th><th>Seeds</th></tr></thead><tbody>${
        R.rows.map(r => `<tr><td>${r.kind}${r.kind !== 'full' ? '' : ''}</td><td>${r.kind === 'prompt' || r.kind === 'prefix' ? 'n = ' + r.size : r.kind === 'lora' ? 'r = ' + r.size : '—'}</td><td>${fmt(r.params)}</td><td>${pct(r.mean)} ± ${Math.round(100 * r.se)}</td><td>${r.acc.map(pct).join(', ')}</td></tr>`).join('')
      }</tbody></table><p class="src">Learning rates, chosen per method on a separate seed from a grid of five (four for full fine-tuning): prompt ${lr.prompt}, prefix ${lr.prefix}, LoRA ${lr.lora}, full ${lr.full}.</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ explore: shortening the book's prompt with GPT-2
  function shorten() {
    const el = $('#w-shorten'), S = D.selfinfo; if (!el) return;
    if (!S) { missing(el, 'data/ch03c-selfinfo.json'); return; }
    const n = S.tokens.length, bits = S.bits.map(b => (b == null ? Infinity : b));
    const inBook = S.in_book_deletion, nBook = inBook.filter(Boolean).length;
    body(el, `<div class="row">
        <label for="sh-keep">keep <input id="sh-keep" type="range" min="20" max="100" step="5" value="50"><output id="sh-keep-out">50%</output></label>
        <label for="sh-book"><input id="sh-book" type="checkbox" checked> underline the book’s own deletion</label></div>
      <div class="split"><div><div class="toks" id="sh-text"></div><p class="src">Colour: GPT-2’s surprise at each token, from pale (predictable) to gold (surprising). Struck out: dropped at this setting.</p></div><div class="readout" id="sh-out"></div></div>`);
    const order = [...Array(n).keys()].sort((a, b) => bits[b] - bits[a]);
    function draw() {
      const keep = +$('#sh-keep', el).value / 100, k = Math.max(1, Math.round(keep * n));
      const kept = new Set(order.slice(0, k)), book = $('#sh-book', el).checked;
      $('#sh-keep-out', el).textContent = Math.round(keep * 100) + '%';
      $('#sh-text', el).innerHTML = S.tokens.map((t, i) => {
        const b = Math.min(1, (bits[i] === Infinity ? 13 : bits[i]) / 13), col = `rgba(240,172,95,${(0.12 + 0.88 * b).toFixed(2)})`;
        return `<span class="${kept.has(i) ? '' : 'gone'} ${book && inBook[i] ? 'book' : ''}" style="color:${kept.has(i) ? col : ''}" title="${bits[i] === Infinity ? 'first token: kept' : bits[i].toFixed(1) + ' bits'}">${esc(t)}</span>`;
      }).join('');
      const dropped = [...Array(n).keys()].filter(i => !kept.has(i)), agree = dropped.filter(i => inBook[i]).length;
      const has = w => S.tokens.some((t, i) => kept.has(i) && t.trim() === w);
      const bookNote = keep >= 1 ? 'Nothing dropped yet. Move the slider left.'
        : `The first to go are function words that GPT-2 predicts almost surely (“of”, “to”, “on”), then common words in predictable places. Among words the book deleted: “across” (11.6 bits) is ${has('across') ? 'still kept' : 'dropped'}, and “medical diagnoses” (5.7, 6.6 bits) is ${has('medical') && has('diagnoses') ? 'still kept' : has('medical') || has('diagnoses') ? 'partly dropped' : 'dropped'} here.`;
      $('#sh-out', el).innerHTML = `<div class="big">${k} <small>of ${n} GPT-2 tokens kept</small></div><dl>
        <dt>Dropped</dt><dd>${dropped.length} tokens, ${agree} of them inside the spans the book deleted (${dropped.length ? Math.round(100 * agree / dropped.length) + '%' : '—'})</dd>
        <dt>By chance</dt><dd>${Math.round(100 * nBook / n)}% of all tokens are in those spans</dd>
        <dt>The book’s versions</dt><dd>deletion ${S.counts.hand} tokens, paraphrase ${S.counts.paraphrase}</dd></dl>
        <p>${bookNote}</p>`;
    }
    $('#sh-keep', el).oninput = draw; $('#sh-book', el).onchange = draw;
    draw();
  }

  function all() { searchTable(); distill(); counter(); soft(); shorten(); }
  try { all(); } catch (e) { console.error('[ch03c widgets]', e); }
  Companion.applyOnly();
})();
