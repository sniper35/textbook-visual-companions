/* Lambert, RLHF, Chapter 13 — interactive and measured figures. Data: window.CH13 (assets/ch13-data.js). */
(function () {
  'use strict';
  const { chart, esc } = Companion;
  const D = window.CH13 || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1', dim: '#666' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const pct = v => Math.round(v * 100) + '%';
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  const MODELS = () => {
    const out = [];
    if (D.qwen) out.push(['0.5b', D.qwen]);
    for (const [k, v] of Object.entries(D.qwen_more || {})) out.push([k, v]);
    return out;
  };
  const shortName = m => m.replace('Qwen/', '').replace('-Instruct', '');

  // ------------------------------------------------------------------ the pi listing: digits per term (13.1)
  function pi() {
    const el = $('#w-pi'), P = D.pi; if (!el || !P) return;
    const rows = P.rows, W = 900, H = 300, L = 60, B = 46, T = 18, R = 20, bw = 52;
    const sx = i => L + 40 + i * ((W - L - R - 80) / (rows.length - 1)), sy = v => H - B - v / 120 * (H - T - B);
    let g = '';
    for (const v of [0, 25, 50, 75, 100]) g += `<line x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}" stroke="#1d2029"/><text x="${L - 8}" y="${sy(v) + 4}" text-anchor="end">${v}</text>`;
    g += `<line x1="${L}" x2="${W - R}" y1="${sy(50)}" y2="${sy(50)}" stroke="${K.yellow}" stroke-dasharray="5 5"/><text x="${L + 6}" y="${sy(50) - 6}" text-anchor="start" style="fill:${K.yellow}">the 50 decimals the listing prints</text>`;
    rows.forEach((r, i) => {
      const enough = r.digits >= 50;
      g += `<rect x="${sx(i) - bw / 2}" y="${sy(r.digits)}" width="${bw}" height="${sy(0) - sy(r.digits)}" fill="${enough ? K.teal : K.grey}" fill-opacity="0.55" stroke="${enough ? K.teal : K.grey}"/>`;
      g += `<text x="${sx(i)}" y="${sy(r.digits) - 6}" text-anchor="middle" style="fill:${enough ? K.teal : '#bbb'}">${r.digits}</text><text x="${sx(i)}" y="${H - B + 18}" text-anchor="middle">${r.terms}</text>`;
    });
    g += `<text x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle">terms of the Chudnovsky series summed</text><text transform="translate(15 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">correct decimals of π</text>`;
    body(el, `<div class="single"><div class="scroll"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Correct decimals of pi against terms of the series">${g}</svg></div></div>
      <p class="src">Each bar runs the book’s algorithm with that many terms at 200-digit precision and counts the decimals that agree with π from Machin’s formula in integer arithmetic (<code>checks/ch13_listings.py</code>). Each term adds ${P.per_term.toFixed(2)} digits, as theory says. ${P.need} terms give the 50 decimals; the listing sums 100, at a working precision of 60 digits, which is what limits it (${P.prec60_digits} correct decimals).</p>`);
  }

  // ------------------------------------------------------------------ pass@k against pass^k (13.1)
  function passk() {
    const el = $('#w-passk'); if (!el) return;
    const ms = MODELS();
    body(el, `
      <div class="row">
        <label for="pk-p">success rate per trial <i>p</i> <input id="pk-p" type="range" min="0.05" max="0.99" step="0.01" value="0.7"><output id="pk-p-out">0.70</output></label>
        <div class="seg" role="group" aria-label="Measured model" data-seg="model"></div>
      </div>
      <div class="split"><div class="scroll" id="pk-chart"></div><div class="readout" id="pk-out"></div></div>`);
    const which = seg(el, 'model', [['none', 'formula only']].concat(ms.map(([k, q]) => [k, shortName(q.model)])), () => draw());
    function draw() {
      const p = +$('#pk-p', el).value, ks = [1, 2, 3, 4, 5, 6, 7, 8];
      const s = [{ pts: ks.map(k => [k, 1 - Math.pow(1 - p, k)]), color: K.green, width: 2.6, points: true },
        { pts: ks.map(k => [k, Math.pow(p, k)]), color: K.gold, width: 2.6, points: true }];
      const m = ms.find(([k]) => k === which());
      if (m) {
        const q = m[1];
        s.push({ pts: q.k.map((k, i) => [k, q.pass_at_k[i]]), color: K.green, width: 1.8, dash: '5 4', points: true },
          { pts: q.k.map((k, i) => [k, q.pass_hat_k[i]]), color: K.gold, width: 1.8, dash: '5 4', points: true });
      }
      $('#pk-chart', el).innerHTML = chart({ W: 640, H: 380, xr: [1, 8], yr: [0, 1], xticks: ks, yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: pct, xlabel: 'k, the number of trials', ylabel: 'probability', series: s, aria: 'pass@k and pass^k' }) +
        legend([{ color: K.green, label: 'pass@k: at least one of k succeeds' }, { color: K.gold, label: 'pass^k: all k succeed' }].concat(m ? [{ color: '#aaa', label: 'dashed: measured, average over 12 tasks' }] : []));
      let html = `<div class="big">${pct(Math.pow(p, 8))} <span style="font-size:0.5em;color:var(--muted)">pass^8 at p = ${p.toFixed(2)}</span></div><dl>
        <dt>pass@1 = pass^1</dt><dd>${pct(p)}</dd><dt>pass@8</dt><dd>${(100 * (1 - Math.pow(1 - p, 8))).toFixed(1)}%</dd></dl>
        <p>For one task with independent trials, pass@<i>k</i> = 1 − (1 − <i>p</i>)<sup><i>k</i></sup> climbs toward 1 and pass^<i>k</i> = <i>p</i><sup><i>k</i></sup> falls toward 0. An agent that is right 90% of the time fails at least once in eight tries ${pct(1 - Math.pow(0.9, 8))} of the time.</p>`;
      if (m) {
        const q = m[1], solved = q.tasks.filter(t => t.c > 0).length, always = q.tasks.filter(t => t.c === t.n).length;
        html += `<p><b>${shortName(q.model)}</b>, ${q.samples} samples per task: ${solved} of ${q.tasks.length} tasks solved at least once, ${always} solved every time. Averaged over tasks the curves are not of the form above, because each task has its own <i>p</i>: pass@8 flattens at the share of tasks the model can solve at all.</p>`;
      }
      $('#pk-out', el).innerHTML = html;
    }
    $('#pk-p', el).oninput = e => { $('#pk-p-out', el).textContent = (+e.target.value).toFixed(2); draw(); };
    draw();
  }

  // ------------------------------------------------------------------ the loop with real models (13.2-13.3)
  function qwen() {
    const el = $('#w-qwen'); const ms = MODELS(); if (!el || !ms.length) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Model" data-seg="model"></div></div>
      <div class="split"><div class="scroll" id="qw-chart"></div><div class="readout" id="qw-out"></div></div>`);
    const which = seg(el, 'model', ms.map(([k, q]) => [k, shortName(q.model)]), () => draw());
    function draw() {
      const q = ms.find(([k]) => k === which())[1], n = q.samples, tasks = q.tasks;
      const W = 660, H = 400, L = 40, R = 14, T = 20, B = 92, bw = 30, pitch = (W - L - R) / tasks.length;
      const sy = v => H - B - v / n * (H - T - B);
      let g = '';
      for (let v = 0; v <= n; v += 2) g += `<line x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}" stroke="#1d2029"/><text x="${L - 6}" y="${sy(v) + 4}" text-anchor="end">${v}</text>`;
      let lastKind = '';
      tasks.forEach((t, i) => {
        const x = L + i * pitch + pitch / 2, col = t.kind.startsWith('1') ? K.blue : K.orange;
        if (t.kind !== lastKind) { g += `<line x1="${x - pitch / 2}" x2="${x - pitch / 2}" y1="${T}" y2="${H - B + 40}" stroke="#333"/><text x="${x - pitch / 2 + 4}" y="${H - B + 56}" style="fill:#bbb">${t.kind}</text>`; lastKind = t.kind; }
        g += `<rect x="${x - bw / 2}" y="${sy(t.c)}" width="${bw}" height="${Math.max(0.5, sy(0) - sy(t.c))}" fill="${col}" fill-opacity="0.6" stroke="${col}"/>`;
        g += `<text x="${x}" y="${sy(t.c) - 5}" text-anchor="middle" style="fill:${col}">${t.c}</text><text x="${x}" y="${H - B + 18}" text-anchor="middle">${i + 1}</text>`;
        if (t.greedy) g += `<circle cx="${x}" cy="${H - B + 32}" r="4" fill="${K.green}"/>`;
      });
      g += `<text x="${(L + W - R) / 2}" y="${H - 10}" text-anchor="middle">task (tool calls a correct answer needs); green dot: greedy decoding succeeded</text><text transform="translate(12 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">successes out of ${n}</text>`;
      $('#qw-chart', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Task success per task">${g}</svg>`;
      const c = q.calls, one = tasks.filter(t => t.kind.startsWith('1')), multi = tasks.filter(t => !t.kind.startsWith('1'));
      const sum = a => a.reduce((p, t) => p + t.c, 0);
      $('#qw-out', el).innerHTML = `<div class="big">${(100 * c.args_ok / c.total).toFixed(0)}% <span style="font-size:0.5em;color:var(--muted)">of ${c.total} calls valid</span></div><dl>
        <dt>Well-formed JSON</dt><dd>${c.json} of ${c.total}</dd><dt>Known tool name</dt><dd>${c.name_ok} of ${c.total}</dd>
        <dt>Arguments fit the schema</dt><dd>${c.args_ok} of ${c.total}</dd>
        <dt>Task success, one-call tasks</dt><dd>${sum(one)} of ${one.length * n}</dd><dt>Task success, multi-call tasks</dt><dd>${sum(multi)} of ${multi.length * n}</dd></dl>
        <p>${q.temperature} temperature, ${n} samples per task, at most 4 model turns. Log: <code>data/ch13-qwen-tools${which() === '0.5b' ? '' : '-' + q.model.split('/')[1].toLowerCase()}-2026-11-29.txt</code>.</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ one call, many wire formats (13.5)
  function formats() {
    const el = $('#w-formats'); if (!el) return;
    const T = D.templates || {}, R = T.reasoning || {};
    const qwen = T.movie ? T.movie.spans.map(sp => `<span style="color:${{ system: '#888', user: '#ddd', assistant: K.blue, tool: K.teal }[sp.role]}">${esc(sp.text)}</span>`).join('') : '';
    const harmony = R['openai/gpt-oss-20b'] ? esc(R['openai/gpt-oss-20b'].mid) : '';
    const qwen3 = R['Qwen/Qwen3-0.6B'] ? esc(R['Qwen/Qwen3-0.6B'].mid) : '';
    const J = o => esc(JSON.stringify(o, null, 2));
    const call = { city: 'Lisbon' }, res = '{"city": "Lisbon", "celsius": 17, "sky": "sunny"}';
    const F = [
      ['qwen25', 'Qwen2.5 template', 'Rendered by the real chat template of Qwen2.5-0.5B-Instruct (<code>checks/ch13_templates.py</code>): the movie conversation of Scene 2. Grey: system and tool list; white: user; <span class="c-q">blue: written by the model</span>; <span class="c-t">teal: tool output</span>, which this template wraps in a <code>user</code> turn.', qwen],
      ['qwen3', 'Qwen3 template', 'Qwen3-0.6B’s template, rendered mid-turn: the tool result has just arrived and the model is about to continue. Same <code>&lt;tool_call&gt;</code> tags as Qwen2.5, plus a <code>&lt;think&gt;</code> block.', qwen3],
      ['harmony', 'gpt-oss (harmony)', 'gpt-oss-20b’s template, same conversation. The tool is declared as a TypeScript-like type; reasoning goes to the <code>analysis</code> channel, calls to <code>commentary</code> addressed <code>to=functions.get_weather</code>; the tool’s reply is a message from <code>functions.get_weather</code>.', harmony],
      ['chat', 'OpenAI Chat Completions', 'Two messages of the request body. The call has an <code>id</code>; the result quotes it as <code>tool_call_id</code>. The arguments are a JSON string, not an object.', J([{ role: 'assistant', content: null, tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: JSON.stringify(call) } }] }, { role: 'tool', tool_call_id: 'call_1', content: res }])],
      ['responses', 'OpenAI Responses', 'Items instead of messages: a <code>function_call</code> item and a <code>function_call_output</code> item, joined by <code>call_id</code>.', J([{ type: 'function_call', call_id: 'call_1', name: 'get_weather', arguments: JSON.stringify(call) }, { type: 'function_call_output', call_id: 'call_1', output: res }])],
      ['anthropic', 'Anthropic Messages', 'Content blocks inside ordinary turns: <code>tool_use</code> in the assistant turn, <code>tool_result</code> in the next user turn, joined by the block’s <code>id</code>. Arguments are an object, <code>input</code>; tools are declared with <code>input_schema</code>.', J([{ role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_01', name: 'get_weather', input: call }] }, { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_01', content: res }] }])],
      ['gemini', 'Gemini', 'Parts inside contents: a <code>functionCall</code> part from the model and a <code>functionResponse</code> part, matched by name. The calling mode (<code>AUTO</code>, <code>ANY</code>, <code>NONE</code>, <code>VALIDATED</code>) is set in the request’s tool config.', J([{ role: 'model', parts: [{ functionCall: { name: 'get_weather', args: call } }] }, { role: 'user', parts: [{ functionResponse: { name: 'get_weather', response: JSON.parse(res) } }] }])],
      ['mcp', 'MCP tools/call', 'What an MCP client sends to the server that owns the tool, and what comes back (the shapes logged in Scene 5).', J([{ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'get_weather', arguments: call } }, { jsonrpc: '2.0', id: 3, result: { content: [{ type: 'text', text: res }], isError: false } }])],
      ['python', 'Python (p. 174)', 'The book’s training example writes the call as Python source in a <code>function_calls</code> field. <code>ast.parse</code> reads it without executing anything (<code>parse_python_calls</code> in <code>code/ch13_examples.py</code>).', esc('{"role": "assistant", "content": null,\n "function_calls": "get_weather(city=\'Lisbon\')"}')],
    ];
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Format" data-seg="fmt" style="flex-wrap:wrap"></div></div><p id="fm-note" class="src"></p><pre class="listing" id="fm-pre" style="max-height:420px;overflow:auto;white-space:pre-wrap"></pre>
      <p class="src">The three template views are real renders. The five API views are the request shapes as the providers document them, written for this page and not sent to any API.</p>`);
    const which = seg(el, 'fmt', F.map(f => [f[0], f[1]]), () => draw());
    function draw() { const f = F.find(x => x[0] === which()); $('#fm-note', el).innerHTML = f[2]; $('#fm-pre', el).innerHTML = f[3] || '(no data)'; }
    draw();
  }

  // ------------------------------------------------------------------ reasoning across tool calls (13.5)
  function think() {
    const el = $('#w-think'), R = D.templates && D.templates.reasoning; if (!el || !R) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Model" data-seg="m"></div><div class="seg" role="group" aria-label="Moment" data-seg="when"></div></div>
      <div class="split"><div><pre class="listing" id="th-pre" style="max-height:380px;overflow:auto;white-space:pre-wrap;margin:0"></pre></div><div class="readout" id="th-out"></div></div>`);
    const T1 = 'The user wants Lisbon\'s weather. I should call get_weather.', T2 = 'The tool says 17 C and sunny. Answer briefly.';
    const m = seg(el, 'm', Object.keys(R).map(k => [k, k.split('/')[1]]), () => draw());
    const when = seg(el, 'when', [['mid', 'mid-turn: tool result just arrived'], ['next', 'after the next user message']], () => draw());
    function draw() {
      const r = R[m()], text = when() === 'mid' ? r.mid : r.next;
      let h = esc(text);
      for (const tr of [T1, T2]) h = h.split(esc(tr)).join(`<span style="color:${K.pink};background:rgba(209,71,189,0.14)">${esc(tr)}</span>`);
      $('#th-pre', el).innerHTML = h;
      const pre = $('#th-pre', el); pre.scrollTop = pre.scrollHeight;
      const yes = v => (v ? `<span style="color:${K.green}">kept</span>` : `<span style="color:${K.red}">dropped</span>`);
      $('#th-out', el).innerHTML = `<div class="big">${when() === 'mid' ? r.mid_tokens : r.next_tokens} <span style="font-size:0.5em;color:var(--muted)">tokens in the context</span></div><dl>
        <dt>Trace 1 (before the call, ${r.t1_tokens} tokens)</dt><dd>${when() === 'mid' ? yes(r.t1_mid) : yes(r.t1_next)}</dd>
        ${when() === 'next' ? `<dt>Trace 2 (before the answer, ${r.t2_tokens} tokens)</dt><dd>${yes(r.t2_next)}</dd>` : ''}</dl>
        <p>${when() === 'mid' ? 'Inside a turn the template keeps the reasoning that led to the call, so the model continues from its own plan when the result arrives.' : 'Once a new user message arrives, both traces of the finished turn are gone. Only the calls, the tool output and the answer remain.'} Pink: the reasoning text, wherever the template kept it.</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ tool output fills the window (13.5)
  function context() {
    const el = $('#w-context'); if (!el) return;
    body(el, `
      <div class="row">
        <label for="cx-n">results per search <input id="cx-n" type="range" min="1" max="50" step="1" value="10"><output id="cx-n-out">10</output></label>
        <label for="cx-t">tokens per result <input id="cx-t" type="range" min="50" max="2000" step="50" value="400"><output id="cx-t-out">400</output></label>
        <div class="seg" role="group" aria-label="Context window" data-seg="win"></div>
      </div>
      <div class="split"><div class="scroll" id="cx-chart"></div><div class="readout" id="cx-out"></div></div>`);
    const win = seg(el, 'win', [['32768', '32k window'], ['131072', '128k'], ['8192', '8k']], () => draw());
    const FIXED = 2000, MODEL = 300;
    function draw() {
      const n = +$('#cx-n', el).value, tk = +$('#cx-t', el).value, Wn = +win();
      $('#cx-n-out', el).textContent = n; $('#cx-t-out', el).textContent = tk;
      const S = [
        ['keep everything', n * tk, K.red],
        ['truncate each result to 100 tokens', n * Math.min(tk, 100), K.orange],
        ['keep the top 3 results', Math.min(n, 3) * tk, K.gold],
        ['replace with a 300-token summary', Math.min(300, n * tk), K.green],
      ];
      const calls = per => Math.max(0, Math.floor((Wn - FIXED) / (per + MODEL)));
      const maxC = 40;
      const series = S.map(([lab, per, col]) => ({ pts: Array.from({ length: maxC + 1 }, (_, c) => [c, Math.min(1.05, (FIXED + c * (per + MODEL)) / Wn)]), color: col, width: 2.2 }));
      $('#cx-chart', el).innerHTML = chart({ W: 640, H: 360, xr: [0, maxC], yr: [0, 1.05], xticks: [0, 10, 20, 30, 40], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: pct, xlabel: 'search calls made', ylabel: 'share of the window used', series,
        hlines: [{ y: 1, label: 'window full', color: '#888', left: true }], aria: 'Context used against tool calls' }) + legend(S.map(([l, , c]) => ({ color: c, label: l })));
      $('#cx-out', el).innerHTML = `<div class="big">${calls(S[0][1])} <span style="font-size:0.5em;color:var(--muted)">searches fit, keeping everything</span></div><dl>
        ${S.slice(1).map(([l, per]) => `<dt>${l}</dt><dd>${calls(per)} searches</dd>`).join('')}</dl>
        <p>Arithmetic, not a measurement: a ${FIXED.toLocaleString('en-US')}-token system prompt with tool schemas, ${MODEL} model-written tokens per turn, and each search adding results × tokens per result. Truncating and summarising trade the window for information the model may need later; paginating defers the choice to the model.</p>`;
    }
    $('#cx-n', el).oninput = draw; $('#cx-t', el).oninput = draw;
    draw();
  }

  function all() { pi(); passk(); qwen(); formats(); think(); context(); }
  try { all(); } catch (e) { console.error('[ch13 widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details.answer').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
