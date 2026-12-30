/* Xiao & Zhu, Section 3.1 — interactive and measured figures. Data: window.CH03A (assets/ch03a-data.js),
 * written by checks/ch03a_numbers.py from the GPU run of checks/ch03a_prompting.py. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH03A || {}, G = D.gpu || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', orange: '#FF862F', yellow: '#F4D345', lav: '#CAA3E8', rose: '#ECABC1' };
  const BASE = 'Qwen/Qwen3-1.7B-Base', POST = 'Qwen/Qwen3-1.7B', SMALL = 'Qwen/Qwen3-0.6B-Base';
  const SHORT = { [BASE]: 'Qwen3-1.7B-Base', [POST]: 'Qwen3-1.7B (post-trained)', [SMALL]: 'Qwen3-0.6B-Base' };
  const MC = { [BASE]: K.blue, [POST]: K.teal, [SMALL]: K.lav };
  const pct = v => (100 * v).toFixed(1) + '%';
  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, l]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${l}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }

  // ------------------------------------------------------------------ the template gallery (3.1.4)
  // Each prompt of 3.1.4 split into its parts: instruction c, input z, and the place the output y goes.
  // Texts are the book's, shortened where marked with …; the outputs are the book's illustrations.
  const GAL = [
    ['cls', '3.1.4.1', 'Classification: describe', [['c', 'Analyze the polarity of the following text and classify it as positive, negative, or neutral.'], ['z', 'Text:\nThe service at the restaurant was slower than expected, which was a bit frustrating.'], ['y', 'The polarity of the text can be classified as negative.']],
      'The answer is right but is a sentence, not a label. A second step, <b>label mapping</b>, has to find the label word in it.'],
    ['cloze', '3.1.4.1', 'Classification: cloze', [['c', 'Analyze the polarity … positive, negative, or neutral.'], ['z', 'Text:\nThe service at the restaurant was slower than expected, which was a bit frustrating.'], ['c', 'The polarity of the text is'], ['y', 'negative']],
      'The prompt ends mid-sentence, so the next word is the label. Restricting that word to the label set gives equation (3.1); Scene 7 measures it.'],
    ['just', '3.1.4.1', 'Classification: constrain', [['c', 'Analyze the polarity … positive, negative, or neutral.'], ['z', 'Text:\nThe service at the restaurant was slower than expected, which was a bit frustrating.'], ['c', 'What is the polarity of the text?\nJust answer: positive, negative, or neutral.'], ['y', 'Negative']],
      'The instruction itself limits the answer to the label words. Whether a model obeys is measured in the table above: a base model mostly does not.'],
    ['ner', '3.1.4.2', 'Named entities', [['c', 'Identify and classify all named entities in the provided text into categories such as person names, locations, dates, and organizations. List each entity with its type on one line.'], ['z', 'Text:\nIs the UK really doing that badly or have travel trends shifted, post-pandemic? For Tom Jenkins, CEO of the European Tourism Organisation, it’s the latter. …'], ['y', '1. Tom Jenkins - Person Name\n2. European Tourism Organisation - Organization\n3. UK - Location\n4. Europe - Location\n5. 2024 - Date']],
      'One entity per line is a format a program can parse; Scene 8 parses it.'],
    ['rel', '3.1.4.2', 'Relations', [['c', 'Given a text and a list of named entities identified within it, analyze and describe the relationships between these entities. …'], ['z', 'Text: Is the UK really doing that badly … \nNamed Entity: Tom Jenkins, European Tourism Organisation, UK, Europe, 2024'], ['y', 'Tom Jenkins - European Tourism Organisation: Tom Jenkins is the CEO of the European Tourism Organisation. …']],
      'The output of one prompt (the entity list) is part of the input of the next.'],
    ['ie', '3.1.4.2', 'Any extraction task', [['c', 'You will be provided with a text. Your task is to {*task-description*}'], ['z', 'Text: {*text*}'], ['y', '']],
      'One template for many tasks: the task description is itself a slot (“extract the keywords from the text”, “extract the key events”, “detect the coreference and anaphoric links”). It works when the model was instruction-tuned on such tasks.'],
    ['story', '3.1.4.3', 'Story completion', [['c', 'You are a writer who is great at writing stories. You are provided with a few sentences to start with. Please continue the story from the provided sentences.'], ['z', 'Start of the story:\nOne sunny afternoon, Lily discovered a tiny, golden key hidden under a rock in her backyard. …'], ['y', 'Lily followed Whiskers, her heart pounding with excitement and a touch of nervousness. …']],
      '<b>Text completion</b>: continue the given text.'],
    ['talk', '3.1.4.3', 'Conversation', [['c', 'You are provided with a conversation between a tourist and a taxi driver. Please complete the conversation.'], ['z', 'Tourist: Could you take me to the downtown museum, please?\nTaxi Driver: Of course. First time in the city?\n…'], ['y', 'Tourist: Great, thanks for the tip!\nTaxi Driver: No problem. Enjoy your visit']],
      'Completion again, in the name:content layout of 3.1.1.'],
    ['poem', '3.1.4.3', 'Writing to requirements', [['c', 'You are a poet. Please write a traditional Chinese poem. Here is the requirement.'], ['z', 'Theme: Spring’s rejuvenation\nStructure: Five-character regulated poem\nEmotion: Convey a sense of happiness and renewal through vivid spring imagery.'], ['y', '春意盎然\n翠柳风中舞，红花雨后新。\n山明水又绿，天宽鸟自频。']],
      'The input is a list of attributes (theme, form, emotion), like the specification of 3.1.1. A regulated poem has eight lines; the book’s example has four.'],
    ['code', '3.1.4.3', 'Code', [['c', 'Please write a Python function to calculate the average of a list of numbers.'], ['y', 'def calculate_average(numbers):\n    if numbers:  # Check if the list is not empty\n        return sum(numbers) / len(numbers)\n    else:\n        return 0  # Return 0 if the list is empty']],
      'No separate input: the instruction is the whole prompt.'],
    ['mt', '3.1.4.4', 'Translation', [['c', 'Translate the following text from English to Spanish.'], ['z', 'Text:\nThe quick brown fox jumps over the lazy dog.'], ['y', 'El rápido zorro marrón salta sobre el perro perezoso.']],
      '<b>Text transformation</b>: the output says the same thing as the input in another form.'],
    ['sum', '3.1.4.4', 'Summarization', [['c', 'Summarize the following article in no more than 50 words:'], ['z', 'Article:\nIn recent years, urban areas have been facing significant challenges related to sustainability and environmental management. …'], ['y', 'Urban areas are grappling with sustainability challenges, such as rising pollution, traffic congestion, and infrastructure demands …']],
      'A length limit in the instruction, as recommended in 3.1.3.'],
    ['style', '3.1.4.4', 'Style transfer', [['c', 'Rewrite this text in a formal tone.'], ['z', 'Text:\nHey, what’s up? Long time no see'], ['y', 'Hello, how have you been? It has been quite some time since we last met']], ''],
    ['qa', '3.1.4.5', 'Question answering', [['c', 'Question:'], ['z', '{*question*}'], ['c', 'Answer:'], ['y', '']],
      'The simplest template of all, and one into which many tasks can be recast.'],
    ['mmlu', '3.1.4.5', 'MMLU', [['z', '(Z,*) is a group with a*b = a+b+1 for all a, b in Z. The inverse of a is\n(A) 0\n(B) −2\n(C) a−2\n(D) (2+a)*−1'], ['y', 'D']],
      'Multiple choice: the answer is a letter, scored like a label. The note below the gallery works the question out.'],
    ['gsm', '3.1.4.5', 'GSM8K', [['c', 'Q: Jerry’s two daughters play softball … A: Jerry will spend 8 games * 2 hours per game = <<8*2=16>>16 hours … #### 96\nQ: Mary bought six apples … A: She planted eight trees. … #### 2'], ['z', 'Q: Boris has 100 apples. Beck has 23 fewer apples than Boris. If Boris gives Beck 10 apples, how many fewer apples does Beck have than Boris now?'], ['y', 'A: Boris starts with 100 apples and gives Beck 10 apples, leaving him with 100 apples − 10 apples = <<100−10=90>>90 apples. … #### 3']],
      'Two demonstrations teach both the reasoning and the output format: calculations in &lt;&lt; &gt;&gt;, the answer after ####. Scene 9 and the measured figure after it use this prompt.'],
  ];
  function gallery() {
    const el = $('#w-gallery'); if (!el) return;
    body(el, `<div class="row"><div class="seg gal-seg" role="group" aria-label="Task" data-seg="task"></div></div>
      <div class="gal-card" id="gal-card"></div>${legend([{ color: K.blue, label: 'instruction or context c' }, { color: '#8fd6ec', label: 'user input z' }, { color: K.green, label: 'where the output y goes (the book’s example output)' }])}`);
    const task = seg(el, 'task', GAL.map(g => [g[0], g[2]]), draw);
    function draw() {
      const g = GAL.find(x => x[0] === task());
      const parts = g[3].map(([k, txt]) => k === 'y'
        ? `<div class="gal-y"><span class="gal-k">y</span><pre>${txt ? esc(txt) : '______'}</pre></div>`
        : `<div class="gal-${k}"><span class="gal-k">${k}</span><pre>${esc(txt)}</pre></div>`).join('');
      $('#gal-card', el).innerHTML = `<p class="gal-sec">${g[1]} · ${g[2]}</p>${parts}${g[4] ? `<p class="gal-note">${g[4]}</p>` : ''}`;
    }
    draw();
  }

  // ------------------------------------------------------------------ readout table (3.1.4.1)
  function readoutTable() {
    const el = $('#t-readout'); if (!el || !G.models) return;
    const rows = [['free_mapping', 'Free text, then label mapping (p. 106)', 'unmapped'], ['cloze_free', 'Cloze, free next word', 'unmapped'], ['cloze_argmax', 'Cloze, arg max over Y (3.1)', null],
      ['just_answer', '“Just answer: …” (p. 107): reply is a bare label', 'outside'], ['just_mapped', '“Just answer: …”, then label mapping', 'unmapped'],
      ['detailed_argmax', 'Category definitions (p. 108), arg max over Y', null], ['chat_just_answer', '“Just answer”, in the model’s chat template', 'outside']];
    const ms = [BASE, POST];
    el.innerHTML = `<table class="data"><thead><tr><th>How the label is read out</th>${ms.map(m => `<th>${SHORT[m]}</th>`).join('')}</tr></thead><tbody>${rows.map(([k, name, extra]) => `<tr><td>${name}</td>${ms.map(m => {
      const r = k === 'just_mapped' ? (D.symbols && D.symbols.models[m].just_answer_mapped) : G.models[m].readout[k]; if (!r) return '<td>n/a</td>';
      return `<td>${pct(r.acc)}${extra && r[extra] != null ? `<br><small style="color:var(--dim)">${pct(r[extra])} ${extra === 'outside' ? 'not a bare label' : 'no label word'}</small>` : ''}</td>`;
    }).join('')}</tr>`).join('')}</tbody></table>`;
  }

  // ------------------------------------------------------------------ accuracy against k (3.1.2)
  const KS = ['0', '1', '2', '4', '8', '16'];
  function shots() {
    const el = $('#w-shots'); if (!el || !G.models) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Model" data-seg="model"></div></div>
      <div class="split"><div class="scroll" id="sh-chart"></div><div class="readout" id="sh-out"></div></div>`);
    const which = seg(el, 'model', [['both', 'Both models'], [BASE, SHORT[BASE]], [POST, SHORT[POST]]], draw);
    function draw() {
      const ms = which() === 'both' ? [BASE, POST] : [which()];
      const series = [];
      ms.forEach((m, mi) => {
        const R = G.models[m].kshot, off = ms.length > 1 ? (mi ? 0.09 : -0.09) : 0;
        series.push({ pts: KS.map((k, i) => [i, R[k].mean]), color: MC[m], width: 2.6 });
        series.push({ pts: KS.flatMap((k, i) => R[k].acc.map((a, j) => [i + off + (j - (R[k].acc.length - 1) / 2) * 0.018, a])), color: MC[m], width: 0, points: true, opacity: 0 });
      });
      $('#sh-chart', el).innerHTML = chart({ W: 640, H: 380, xr: [-0.4, 5.4], yr: [0.3, 0.8], xticks: [0, 1, 2, 3, 4, 5], xfmt: i => KS[i] || '', yticks: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8], yfmt: pct,
        xlabel: 'k, demonstrations in the prompt', ylabel: 'accuracy, 300 tweets', series, hlines: [{ y: 1 / 3, label: 'chance 33.3%', color: '#777' }], aria: 'Accuracy against the number of demonstrations' })
        + legend(ms.map(m => ({ color: MC[m], label: `${SHORT[m]}: line = mean, dots = one random set of demonstrations each` })));
      const block = m => {
        const R = G.models[m].kshot, d = G.models[m].k16_minus_k0;
        const rng = k => `${pct(Math.min(...R[k].acc))}: ${pct(Math.max(...R[k].acc))}`;
        return `<p style="color:${MC[m]};margin-top:6px">${SHORT[m]}</p><dl>
          <dt>k = 0</dt><dd>${pct(R['0'].mean)}</dd><dt>k = 4, 8 sets</dt><dd>${rng('4')}</dd><dt>k = 16, 8 sets</dt><dd>${rng('16')}</dd>
          <dt>k = 16 − k = 0</dt><dd>${d.mean >= 0 ? '+' : '−'}${(100 * Math.abs(d.mean)).toFixed(1)} ± ${(100 * d.se).toFixed(1)} points</dd></dl>`;
      };
      $('#sh-out', el).innerHTML = ms.map(block).join('') +
        `<p>Each dot is one random draw of demonstrations from the training tweets, tested on the same 300 tweets. The last row compares, tweet by tweet, the average over the eight 16-shot sets with zero-shot (± one paired standard error).</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ meaningless label words (3.1.2)
  function symbols() {
    const el = $('#w-symbols'), S = D.symbols; if (!el || !S) return;
    body(el, `<div class="split"><div class="scroll" id="sy-chart"></div><div class="readout" id="sy-out"></div></div>`);
    const ms = [BASE, POST], series = [];
    ms.forEach((m, mi) => {
      const R = S.models[m];
      ['words', 'symbols'].forEach(tag => {
        const off = (mi ? 0.07 : -0.07);
        series.push({ pts: KS.map((k, i) => [i, R[tag][k].mean]), color: MC[m], width: tag === 'words' ? 1.6 : 2.6, dash: tag === 'words' ? '5 4' : null });
        if (tag === 'symbols') series.push({ pts: KS.flatMap((k, i) => R[tag][k].acc.map((a, j) => [i + off + (j - 3.5) * 0.016, a])), color: MC[m], width: 0, points: true, opacity: 0 });
      });
    });
    $('#sy-chart', el).innerHTML = chart({ W: 640, H: 380, xr: [-0.4, 5.4], yr: [0.2, 0.7], xticks: [0, 1, 2, 3, 4, 5], xfmt: i => KS[i] || '', yticks: [0.2, 0.3, 0.4, 0.5, 0.6, 0.7], yfmt: pct,
      xlabel: 'k, demonstrations in the prompt', ylabel: 'accuracy, 300 tweets', series, hlines: [{ y: 1 / 3, label: 'chance 33.3%', color: '#777' }], aria: 'Accuracy with meaningless label words against k' })
      + legend(ms.map(m => ({ color: MC[m], label: `${SHORT[m]}: solid = foo/bar/baz (dots: each demonstration set), dashed = the real words in the same layout` })));
    const rows = ms.map(m => { const R = S.models[m], d = R.symbols.k16_minus_k0; return `<dt>${SHORT[m]}</dt><dd>${pct(R.symbols['0'].mean)} → ${pct(R.symbols['16'].mean)} (${d.mean >= 0 ? '+' : '−'}${(100 * Math.abs(d.mean)).toFixed(1)} ± ${(100 * d.se).toFixed(1)})</dd>`; }).join('');
    $('#sy-out', el).innerHTML = `<div class="big">foo, bar, baz <span style="font-size:0.5em;color:var(--muted)">for negative, neutral, positive</span></div>
      <p>Mean accuracy at k = 0 and k = 16, with the paired difference ± its standard error:</p><dl>${rows}</dl>
      <p>The instruction names the three words but never says which is which. Real label words, same layout: ${ms.map(m => `${SHORT[m]} ${pct(S.models[m].words['0'].mean)} → ${pct(S.models[m].words['16'].mean)}`).join('; ')}.</p>`;
  }

  // ------------------------------------------------------------------ small data-bound spans in the prose
  function prose() {
    const fx = $('#fx4'); if (fx && G.fixed4) fx.textContent = G.fixed4.map(d => d[1]).join(', ');
    const sl = $('#src-label'), B = G.book_sentence && G.book_sentence.models[SMALL];
    if (sl && B) sl.innerHTML = `The self-test runs this function on the book’s sentence with Qwen3-0.6B-Base in float32 on a laptop CPU: Pr(negative) = ${B.labels.negative.toFixed(4)}, Pr(neutral) = ${B.labels.neutral.toFixed(4)}, Pr(positive) = ${B.labels.positive.toFixed(4)}. The same numbers from the GPU run agree to 2 × 10⁻⁶. Log: <code>data/ch03a-examples-2026-11-29.txt</code>.`;
    const sc = $('#src-calc');
    if (sc) sc.innerHTML = 'The self-test runs a scripted stand-in for the model that writes the book’s solution with one slip (77 + 10 = 86): alone it answers #### 4, with the calculator #### 3. Log: <code>data/ch03a-examples-2026-11-29.txt</code>.';
  }

  // ------------------------------------------------------------------ order and format (3.1.3)
  const FMT_SHORT = ['book', 'I/O', 'code', '→'];
  function order() {
    const el = $('#w-order'); if (!el || !G.models) return;
    body(el, `<div class="split"><div class="scroll" id="or-chart"></div><div class="readout" id="or-out"></div></div>`);
    const ms = [BASE, POST], series = [];
    ms.forEach(m => {
      const accs = G.models[m].orders.map(o => o.acc).sort((a, b) => a - b);
      series.push({ pts: accs.map((a, i) => [i + 1, a]), color: MC[m], width: 0, points: true, opacity: 0 });
      const F = G.models[m].formats;
      Object.keys(F).forEach((f, j) => series.push({ pts: [[27 + j * 2, F[f].acc]], color: MC[m], width: 0, points: true, opacity: 0 }));
    });
    const all = ms.flatMap(m => G.models[m].orders.map(o => o.acc).concat(Object.values(G.models[m].formats).map(f => f.acc)));
    const lo = Math.floor(Math.min(...all) * 20) / 20, hi = Math.ceil(Math.max(...all) * 20) / 20, yt = [];
    for (let v = lo; v <= hi + 1e-9; v += 0.05) yt.push(+v.toFixed(2));
    $('#or-chart', el).innerHTML = chart({ W: 640, H: 360, xr: [0, 34], yr: [lo, hi], xticks: [1, 6, 12, 18, 24, 27, 29, 31, 33], xfmt: v => (v <= 24 ? String(v) : FMT_SHORT[(v - 27) / 2]), yticks: yt, yfmt: pct, xlabel: 'the 24 orders, sorted by accuracy · then the 4 formats',
      ylabel: 'accuracy, 300 tweets', series, vlines: [{ x: 25.5, label: '', color: '#555' }], aria: 'Accuracy of the 24 orders of four demonstrations, and of four formats' })
      + legend(ms.map(m => ({ color: MC[m], label: SHORT[m] })));
    const fx = G.fixed4 || [];
    const rows = ms.map(m => { const a = G.models[m].orders.map(o => o.acc); return `<dt>${SHORT[m]}</dt><dd>${pct(Math.min(...a))}: ${pct(Math.max(...a))}</dd>`; }).join('');
    const F = G.models[BASE].formats, FP = G.models[POST].formats;
    $('#or-out', el).innerHTML = `<div class="big">24 orders <span style="font-size:0.5em;color:var(--muted)">of the same four demonstrations</span></div><dl>${rows}</dl>
      <p>Demonstration labels: ${fx.map(d => d[1]).join(', ')}. Right of the line, the same demonstrations in the four formats of 3.1.3:</p>
      <dl>${Object.keys(F).map(f => `<dt>${f}</dt><dd>${pct(F[f].acc)} · ${pct(FP[f].acc)}</dd>`).join('')}</dl>
      <p>(base · post-trained)</p>`;
  }

  // ------------------------------------------------------------------ GSM8K with and without the calculator
  function calc() {
    const el = $('#w-calc'); if (!el || !G.gsm8k) return;
    const ms = [SMALL, BASE].filter(m => G.gsm8k[m] && G.gsm8k[m].correct_off);
    const pctExact = v => (Math.abs(100 * v - Math.round(1000 * v) / 10) < 1e-9 ? (100 * v).toFixed(1) : (100 * v).toFixed(2)) + '%';
    const cell = (a, b) => (a && b ? '#3d5c33' : !a && !b ? '#24272f' : !a && b ? K.orange : K.red);
    body(el, ms.map(m => {
      const g = G.gsm8k[m];
      const cells = g.correct_off.map((a, i) => `<i style="background:${cell(a, g.correct_on[i])}" title="problem ${i + 1}"></i>`).join('');
      return `<p class="calc-h">${SHORT[m]} · ${g.n} problems · calculator off ${pctExact(g.acc_off)}, on ${pctExact(g.acc_on)} · fixed ${g.fixed}, broken ${g.broken} · difference ${g.diff >= 0 ? '+' : '−'}${(100 * Math.abs(g.diff)).toFixed(1)} ± ${(100 * g.diff_se).toFixed(1)} points</p>
        <div class="calc-grid">${cells}</div>
        <p class="src">Calculator off: ${g.annotations} annotations in ${g.with_annotation} of ${g.n} solutions, ${g.wrong_annotations} with a wrong value. Of the ${g.fixed} fixed problems, ${g.fixed_with_wrong_value} had a wrong value in the calculator-off solution; of the ${g.broken} broken, ${g.broken_with_wrong_value}. Solutions without the “####” line: ${g.no_final} (graded by “answer is”, else the last number).</p>`;
    }).join('') + legend([{ color: '#5f8f4f', label: 'right both ways' }, { color: '#555', label: 'wrong both ways' }, { color: K.orange, label: 'fixed by the calculator' }, { color: K.red, label: 'broken by the calculator' }]));
  }

  // ------------------------------------------------------------------ chat template (Since the book)
  function chatTemplate() {
    const el = $('#t-chat'); if (!el || !G.chat) return;
    el.textContent = G.chat.qwen3_nothink;
  }

  function quickBanner() {
    if (!G.quick) return;
    document.querySelectorAll('figure.widget, .note.box').forEach(f => {
      const p = document.createElement('p'); p.className = 'src'; p.style.color = '#FC6255';
      p.textContent = 'Data from the quick test run (60 tweets, 40 problems), not the full measurement.'; f.prepend(p);
    });
  }

  [gallery, readoutTable, shots, symbols, order, calc, chatTemplate, prose, quickBanner].forEach(fn => {
    try { fn(); } catch (e) { console.error('[ch03a widgets]', fn.name, e); }
  });
  Companion.applyOnly();
})();
