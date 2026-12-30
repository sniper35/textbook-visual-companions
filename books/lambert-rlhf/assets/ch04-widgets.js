/* Lambert, RLHF, Chapter 4 — interactive figures and measured charts. Data: window.CH04 (assets/ch04-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH04 || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const RUNCOL = { '1e-6': K.grey, '5e-6': K.blue, '5e-5': K.red };
  const RUNLAB = { '1e-6': 'lr 1×10⁻⁶', '5e-6': 'lr 5×10⁻⁶ (default)', '5e-5': 'lr 5×10⁻⁵' };
  const esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const cw = el => (el.closest('details') ? { W: 560, H: 300, R: 30, L: 56 } : null);
  const pct = v => Math.round(v * 100) + '%';
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  // Rendered template text with markup highlighted. `body` colours the assistant replies.
  const MARK = /(<\|[a-z_]+\|>|<\/s>|<think>|<\/think>|<tool_call>|<\/tool_call>|<tool_response>|<\/tool_response>|<tools>|<\/tools>)/;
  const hiText = text => text.split(MARK).filter(s => s !== '').map(t => (MARK.test(t) ? `<span style="color:#9a9a9a;border:1px solid #444;border-radius:3px;padding:0 1px">${esc(t)}</span>` : esc(t))).join('');

  // ------------------------------------------------------------------ three templates, written out in JavaScript
  // Each mirrors a Jinja template exactly; the page checks itself against jinja2/transformers output at load (see verify()).
  const TEMPLATES = {
    chatml: {
      label: 'ChatML (the book, p. 34)', eos: '<|im_end|>',
      render(msgs, gen) {
        if (!msgs.length) return '';
        const offset = msgs[0].role === 'system' ? 1 : 0;
        let out = '';
        msgs.forEach((m, i) => {
          if ((m.role === 'user') !== ((i % 2) === offset)) throw new Error('Conversation roles must alternate user/assistant/user/assistant/...');
          out += '<|im_start|>' + m.role + '\n' + m.content.trim() + '<|im_end|>\n';
        });
        return out + (gen ? '<|im_start|>assistant\n' : '');
      },
    },
    zephyr: {
      label: 'Zephyr (p. 36)', eos: '</s>',
      render(msgs, gen) {
        let out = '';
        msgs.forEach((m, i) => {
          if (['user', 'system', 'assistant'].includes(m.role)) out += `<|${m.role}|>\n` + m.content + '</s>' + '\n';
          if (i === msgs.length - 1 && gen) out += '<|assistant|>\n';
        });
        return out;
      },
    },
    tulu: {
      label: 'Tülu / OLMo 2 (p. 36)', eos: '<|endoftext|>',
      render(msgs, gen) {
        let out = '<|endoftext|>';                                  // bos_token
        msgs.forEach((m, i) => {
          const last = i === msgs.length - 1;
          if (m.role === 'system') out += '<|system|>\n' + m.content + '\n';
          else if (m.role === 'user') out += '<|user|>\n' + m.content + '\n';
          else if (m.role === 'assistant') out += '<|assistant|>\n' + m.content + '<|endoftext|>' + (last ? '' : '\n');
          if (last && gen) out += '<|assistant|>\n';
        });
        return out;
      },
    },
  };
  // Check the JavaScript renderers against what jinja2 and transformers produced (checks/ch04_templates.py, ch04_hub_templates.py).
  function verify() {
    const bad = [];
    for (const v of (D.templates && D.templates.vectors) || []) {
      let got, err = null;
      try { got = TEMPLATES.chatml.render(v.messages, v.gen); } catch (e) { err = e.message; }
      if (v.error ? !err : got !== v.text) bad.push(['chatml', v]);
    }
    const H = D.hub && D.hub.models;
    if (H) {
      const pirate = [{ role: 'system', content: 'You are a friendly chatbot who always responds in the style of a pirate' }, { role: 'user', content: 'How many helicopters can a human eat in one sitting?' }];
      if (TEMPLATES.zephyr.render(pirate, true) !== H['HuggingFaceH4/zephyr-7b-beta'].pirate) bad.push(['zephyr']);
      const O = H['allenai/OLMo-2-0425-1B-SFT'];
      if (TEMPLATES.tulu.render(pirate, true) !== O.pirate) bad.push(['tulu pirate']);
      const tulu = [{ role: 'user', content: 'How are you doing?' }, { role: 'assistant', content: "I'm just a computer program, so I don't have feelings, but I'm functioning as expected. How can I assist you today?" }];
      if (TEMPLATES.tulu.render(tulu, false) !== O.tulu) bad.push(['tulu']);
    }
    if (bad.length) console.error('[ch04] template renderer disagrees with the Python reference:', bad);
    return bad.length === 0;
  }

  // ------------------------------------------------------------------ Explore: render a conversation
  function render() {
    const el = $('#w-render'); if (!el) return;
    const ok = verify();
    let msgs = [
      { role: 'system', content: 'You are a friendly chatbot who always responds in the style of a pirate' },
      { role: 'user', content: 'How many helicopters can a human eat in one sitting?' },
      { role: 'assistant', content: 'Oh just 6.' },
      { role: 'user', content: 'Are you sure about that?' },
    ];
    body(el, `
      <div class="row"><div class="seg" role="group" aria-label="Template" data-seg="tpl"></div>
        <label for="rd-gen"><input id="rd-gen" type="checkbox" checked> add_generation_prompt</label></div>
      <div class="split"><div id="rd-msgs"></div><div class="readout" id="rd-out"></div></div>
      <p class="src">The three renderers are JavaScript copies of the Jinja templates. On load the page compares them with the output of jinja2 and of <code>transformers</code> on ${((D.templates && D.templates.vectors) || []).length + 3} test conversations: ${ok ? 'all agree' : '<b style="color:#FC6255">a renderer disagrees; see the console</b>'}.</p>`);
    const tpl = seg(el, 'tpl', Object.entries(TEMPLATES).map(([k, v]) => [k, v.label]), () => draw());
    function editor() {
      const box = $('#rd-msgs', el);
      box.innerHTML = msgs.map((m, i) => `<div class="row" style="margin:6px 0;gap:8px;flex-wrap:nowrap">
          <select id="rd-role${i}" aria-label="Role of message ${i}" style="background:#161922;color:inherit;border:1px solid #272b36;border-radius:6px;padding:3px">
            ${['system', 'user', 'assistant'].map(r => `<option${r === m.role ? ' selected' : ''}>${r}</option>`).join('')}</select>
          <input id="rd-text${i}" type="text" value="${esc(m.content).replace(/"/g, '&quot;')}" aria-label="Text of message ${i}" style="flex:1;min-width:0;background:#161922;color:inherit;border:1px solid #272b36;border-radius:6px;padding:4px 6px">
          <button type="button" class="btn" id="rd-del${i}" aria-label="Remove message ${i}">×</button></div>`).join('') +
        `<div class="row"><button type="button" class="btn" id="rd-add">Add a message</button><button type="button" class="btn" id="rd-reset">Reset</button></div>`;
      msgs.forEach((m, i) => {
        $(`#rd-role${i}`, el).onchange = e => { m.role = e.target.value; draw(); };
        $(`#rd-text${i}`, el).oninput = e => { m.content = e.target.value; draw(); };
        $(`#rd-del${i}`, el).onclick = () => { msgs.splice(i, 1); editor(); };
      });
      $('#rd-add', el).onclick = () => { const last = msgs.length ? msgs[msgs.length - 1].role : 'assistant'; msgs.push({ role: last === 'user' ? 'assistant' : 'user', content: last === 'user' ? 'Arr, six it be.' : 'And for dessert?' }); editor(); };
      $('#rd-reset', el).onclick = () => { msgs = [{ role: 'system', content: 'You are a friendly chatbot who always responds in the style of a pirate' }, { role: 'user', content: 'How many helicopters can a human eat in one sitting?' }]; editor(); };
      draw();
    }
    function draw() {
      const T = TEMPLATES[tpl()], gen = $('#rd-gen', el).checked, o = $('#rd-out', el);
      let text, err = null;
      try { text = T.render(msgs, gen); } catch (e) { err = e.message; }
      if (err) {
        o.innerHTML = `<p style="color:#FC6255;font-family:var(--mono);font-size:14px">TemplateError: ${esc(err)}</p><p>The ChatML template checks only one thing: user messages sit at even positions (odd, after a system message). Zephyr and Tülu do not check at all and render whatever they are given.</p>`;
        return;
      }
      const marks = (text.match(new RegExp(MARK.source, 'g')) || []).length;
      o.innerHTML = `<pre style="white-space:pre-wrap;word-break:break-word;font-size:13.5px;line-height:1.5;margin:0 0 10px;background:#000;border:1px solid #272b36;border-radius:6px;padding:10px">${hiText(text).replace(/\n/g, '<span style="color:#555">↵</span>\n')}</pre>
        <dl><dt>Characters</dt><dd>${text.length}</dd><dt>Markup pieces</dt><dd>${marks}</dd><dt>End of a reply</dt><dd><code>${esc(T.eos)}</code></dd></dl>
        <p>${gen ? 'The text ends in an open assistant header: this is a prompt for generation.' : 'No generation prompt: if the last message is the assistant’s, this is a training example.'}${tpl() === 'tulu' ? ' OLMo 2 uses one token, <code>&lt;|endoftext|&gt;</code>, as both the start and the end of a conversation.' : ''}</p>`;
    }
    $('#rd-gen', el).onchange = draw;
    editor();
  }

  // ------------------------------------------------------------------ Reported: dataset sizes (Section 4.2)
  function sizes() {
    const el = $('#w-sizes'); if (!el) return;
    const rows = [
      ['Alpaca', 2023, 52002, 'synthetic (text-davinci-003)'], ['LIMA', 2023, 1000, 'human-curated'],
      ['No Robots', 2023, 9500, 'human-written'], ['Tülu 2 SFT mixture', 2023, 326154, 'mixture'],
      ['Tülu 3 SFT mixture', 2024, 939343, 'mostly synthetic'],
    ];
    const W = 900, H = 260, L = 190, R = 210, lg = v => Math.log10(v), x = v => L + (lg(v) - 2) / (6 - 2) * (W - L - R);
    let g = '';
    for (const v of [100, 1000, 10000, 100000, 1000000]) g += `<line x1="${x(v)}" x2="${x(v)}" y1="14" y2="${H - 34}" stroke="#1d2029"/><text x="${x(v)}" y="${H - 14}" text-anchor="middle">${v >= 1e6 ? '1M' : v >= 1000 ? v / 1000 + 'K' : v}</text>`;
    rows.forEach(([n, y, v, kind], i) => {
      const yy = 22 + i * 42;
      g += `<text x="${L - 10}" y="${yy + 15}" text-anchor="end">${n} (${y})</text><rect x="${L}" y="${yy}" width="${x(v) - L}" height="22" fill="${kind.startsWith('human') ? '#ddd' : '#777'}" opacity="0.85"/>` +
        `<text x="${x(v) + 8}" y="${yy + 15}" style="fill:#bbb;paint-order:stroke;stroke:#101218;stroke-width:6px">${v.toLocaleString('en-US')} · ${kind}</text>`;
    });
    g = `<line x1="${x(1e6)}" x2="${x(1e6)}" y1="14" y2="${H - 34}" stroke="${K.yellow}" stroke-dasharray="4 4"/><text x="${x(1e6) - 6}" y="12" text-anchor="end" style="fill:${K.yellow}">“around 1M prompts” (p. 36)</text>` + g;
    body(el, `<div class="single"><div class="scroll"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Sizes of instruction-tuning datasets">${g}</svg></div></div>
      <p class="src">Training rows as hosted on the Hugging Face Hub on 2026-11-29 (<code>checks/ch04_datasets.py</code>, log <code>data/ch04-datasets-2026-11-29.txt</code>); LIMA’s 1,000 from its paper, since the Hub copy is gated. Log scale. Light bars: written or curated by people.</p>`);
  }

  // ------------------------------------------------------------------ Explore: the learning-rate schedule (Section 4.3)
  function lr() {
    const el = $('#w-lr'); if (!el) return;
    body(el, `
      <div class="row">
        <label for="lr-peak">peak lr <input id="lr-peak" type="range" min="-7" max="-3" step="0.05" value="-5.3"><output id="lr-peak-out"></output></label>
        <label for="lr-warm">warmup <input id="lr-warm" type="range" min="0" max="0.3" step="0.01" value="0.1"><output id="lr-warm-out"></output></label>
      </div>
      <div class="split"><div class="scroll" id="lr-chart"></div><div class="readout" id="lr-out"></div></div>
      <div class="single"><div class="scroll" id="lr-ladder"></div></div>`);
    const R = D.runs && D.runs['5e-6'];
    const total = R ? R.config.total_steps : 279;
    const sci = v => { const e = Math.floor(Math.log10(v)), m = v / 10 ** e; return `${m.toFixed(m < 9.95 ? (Math.abs(m - Math.round(m)) < 0.05 ? 0 : 1) : 0)}×10<tspan dy="-6" font-size="10">${e}</tspan>`; };
    const sciH = v => sci(v).replace(/<tspan[^>]*>/, '<sup>').replace('</tspan>', '</sup>');
    const at = (s, peak, wr) => { const w = Math.floor(total * wr); return s < w ? peak * (s + 1) / (w + 1) : peak * Math.max(0, (total - s) / Math.max(1, total - w)); };
    // [rate, label, colour, label above (true) or below, text-anchor]
    const REF = [[3e-4, 'OLMo 2 pretraining', K.grey, true, 'middle'], [6.5e-5, 'Olmo 3 SFT (5–8×10⁻⁵)', K.lav, false, 'start'], [1e-5, 'OLMo 2 SFT', K.lav, true, 'middle'],
      [5e-6, 'repository default', K.blue, false, 'end'], [1e-6, 'Experiment 2: low', K.grey, true, 'middle'], [5e-5, 'Experiment 2: high', K.red, true, 'middle']];
    function draw() {
      const peak = 10 ** +$('#lr-peak', el).value, wr = +$('#lr-warm', el).value;
      $('#lr-peak-out', el).innerHTML = sciH(peak); $('#lr-warm-out', el).textContent = Math.round(wr * 100) + '%';
      const pts = []; for (let s = 0; s <= total; s++) pts.push([s, at(s, peak, wr) / peak]);   // lr in force after s steps
      const series = [{ pts, color: K.yellow, width: 2.4 }];
      if (R && Math.abs(wr - 0.1) < 0.005) series.unshift({ pts: R.train.map(r => [r[0], r[2] / R.config.lr]), color: K.blue, width: 6, opacity: 0.35 });
      $('#lr-chart', el).innerHTML = chart({ W: 660, H: 300, xr: [0, total], yr: [0, 1.05], xticks: [0, 50, 100, 150, 200, 250], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: v => v === 1 ? 'peak' : v, xlabel: 'optimizer step', ylabel: 'lr ÷ peak', series, aria: 'Learning-rate schedule' }) +
        legend([{ color: K.yellow, label: 'your schedule' }].concat(R ? [{ color: K.blue, label: 'logged by the measured run (warmup 10%)' }] : []));
      const orders = Math.log10(3e-4 / peak);
      $('#lr-out', el).innerHTML = `<div class="big">${orders.toFixed(1)} <span style="font-size:0.5em;color:var(--muted)">orders of magnitude below 3×10<sup>−4</sup></span></div><dl>
        <dt>Warmup</dt><dd>${Math.floor(total * wr)} of ${total} steps</dd><dt>Peak</dt><dd>${sciH(peak)}</dd></dl>
        <p>${orders < 1 ? 'Less than one order of magnitude below the pretraining rate: in Experiment 2 this is where the model drifts furthest from what it knew.' : orders <= 2 ? 'Inside the book’s band of one to two orders of magnitude below pretraining.' : 'More than two orders of magnitude below pretraining: training moves slowly; see the 1×10⁻⁶ run in Experiment 2.'}</p>`;
      // a log-scale ladder of the reference rates
      const W = 900, H = 120, x = v => 40 + (Math.log10(v) + 7) / 4 * (W - 80);
      let g = '';
      for (let e = -7; e <= -3; e++) g += `<line x1="${x(10 ** e)}" x2="${x(10 ** e)}" y1="30" y2="70" stroke="#272b36"/><text x="${x(10 ** e)}" y="90" text-anchor="middle">10<tspan dy="-6" font-size="10">${e}</tspan></text>`;
      g += `<line x1="${x(1e-7)}" x2="${x(1e-3)}" y1="50" y2="50" stroke="#666"/><rect x="${x(3e-6)}" y="44" width="${x(3e-5) - x(3e-6)}" height="12" fill="${K.lav}" opacity="0.25"/>`;
      REF.forEach(([v, n, c, up, anchor]) => { g += `<circle cx="${x(v)}" cy="50" r="5" fill="${c}"/><text x="${x(v) + (anchor === 'start' ? -4 : anchor === 'end' ? 4 : 0)}" y="${up ? 22 : 114}" text-anchor="${anchor}" style="fill:${c}">${n}</text>`; });
      g += `<path d="M${x(peak)} 36 l-6 -9 h12 z" fill="${K.yellow}"/>`;
      $('#lr-ladder', el).innerHTML = `<svg viewBox="0 0 ${W} ${H + 8}" role="img" aria-label="Reference learning rates on a log scale">${g}</svg><p class="src">Log scale. The shaded band is one to two orders of magnitude below OLMo 2’s pretraining rate. The yellow marker is your peak. Rates from p. 37 and from the experiments of Section 4.4.</p>`;
    }
    $('#lr-peak', el).oninput = draw; $('#lr-warm', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ Measured: Exercise 1, one run
  function ex1() {
    const el = $('#c-ex1'), R = D.runs && D.runs['5e-6']; if (!el || !R) return;
    const ev = R.evals, tr = R.train, last = ev[ev.length - 1].step;
    const xt = [0, 50, 100, 150, 200, 250].filter(v => v <= R.config.total_steps);
    const smooth = (a, k = 9) => a.map((p, i) => { const w = a.slice(Math.max(0, i - k + 1), i + 1); return [p[0], w.reduce((s, q) => s + q[1], 0) / w.length]; });
    const loss = chart(Object.assign({ W: 900, H: 320 }, cw(el), { xr: [0, R.config.total_steps], yr: [1.6, 2.4], xticks: xt, yticks: [1.6, 1.8, 2, 2.2, 2.4], xlabel: 'optimizer step', ylabel: 'loss per reply token',
      series: [{ pts: tr.map(r => [r[0], r[1]]), color: K.blue, width: 1, opacity: 0.35 }, { pts: smooth(tr.map(r => [r[0], r[1]])), color: K.blue, width: 2.2 },
        { pts: ev.map(e => [e.step, e.heldout]), color: K.teal, width: 2.2, points: true }],
      vlines: [{ x: R.config.total_steps / 3, label: 'epoch 2', color: '#666' }, { x: 2 * R.config.total_steps / 3, label: 'epoch 3', color: '#666' }], aria: 'Training and held-out loss' }));
    const beh = chart(Object.assign({ W: 900, H: 280 }, cw(el), { xr: [0, R.config.total_steps], yr: [0, 1], xticks: xt, yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: pct, xlabel: 'optimizer step', ylabel: 'share of 24 prompts',
      series: [{ pts: ev.map(e => [e.step, e.stop]), color: K.yellow, width: 2.2, points: true }, { pts: ev.map(e => [e.step, e.marker]), color: K.red, width: 2.2, points: true }], aria: 'Stops and role markers' }));
    body(el, `<div class="single"><div class="scroll">${loss}</div></div>${legend([{ color: K.blue, label: 'training loss (thin: each step; thick: mean of the last 9)' }, { color: K.teal, label: 'held-out loss, 300 test conversations' }])}
      <div class="single"><div class="scroll">${beh}</div></div>${legend([{ color: K.yellow, label: 'reply ends with <|endoftext|> within 200 tokens' }, { color: K.red, label: 'reply contains <|user|>, <|assistant|> or <|system|>' }])}
      <p class="src">OLMo-2-0425-1B, lr 5×10⁻⁶, 3,000 no_robots conversations × 3 epochs, effective batch 32, ${R.config.total_steps} steps, greedy decoding, one seed. Each point on the lower chart is 24 prompts, so its standard error is up to ±10 percentage points. Log: <code>data/ch04-sft-lr5e-6-2026-11-29.txt</code>.</p>`);
  }
  function samples() {
    const el = $('#w-samples'), R = D.runs && D.runs['5e-6']; if (!el || !R) return;
    const ev = R.evals;
    body(el, `<div class="row"><label for="sm-step">step <input id="sm-step" type="range" min="0" max="${ev.length - 1}" step="1" value="0"><output id="sm-step-out"></output></label>
      <div class="seg" role="group" aria-label="Prompt" data-seg="pr"></div></div><div id="sm-out"></div>`);
    const pr = seg(el, 'pr', R.prompts.slice(0, 4).map((p, i) => [String(i), p.length > 34 ? p.slice(0, 32) + '…' : p]), () => draw());
    function draw() {
      const e = ev[+$('#sm-step', el).value], g = e.gens[+pr()];
      $('#sm-step-out', el).textContent = e.step;
      $('#sm-out', el).innerHTML = `<pre style="white-space:pre-wrap;word-break:break-word;font-size:13.5px;line-height:1.5;background:#000;border:1px solid #272b36;border-radius:6px;padding:10px;min-height:9em">${hiText(g.text)}${g.stop ? '<span style="color:#F4D345;border:1px solid #F4D345;border-radius:3px;padding:0 2px">&lt;|endoftext|&gt;</span>' : '<span style="color:#FC6255"> … (200-token limit)</span>'}</pre>
        <p class="src">Step ${e.step}: held-out loss ${e.heldout.toFixed(3)}; ${Math.round(e.stop * 24)} of 24 replies stop by themselves; ${Math.round(e.marker * 24)} contain a role marker; mean length ${Math.round(e.mean_len)} tokens. Greedy decoding.</p>`;
    }
    $('#sm-step', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ Measured: Exercise 2, the sweep
  function ex2() {
    const el = $('#c-ex2'), RS = D.runs; if (!el || !RS) return;
    const keys = ['1e-6', '5e-6', '5e-5'].filter(k => RS[k]);
    const T = RS[keys[0]].config.total_steps, xt = [0, 50, 100, 150, 200, 250].filter(v => v <= T);
    const mk = (metric, o) => chart(Object.assign({ W: 900, H: 280 }, cw(el), { xr: [0, T], xticks: xt, xlabel: 'optimizer step',
      series: keys.map(k => ({ pts: RS[k].evals.map(e => [e.step, e[metric]]), color: RUNCOL[k], width: 2.2, points: true })) }, o));
    const base = RS[keys[0]].evals[0];
    const hl = mk('heldout', { yr: [2.08, 2.18], yticks: [2.08, 2.1, 2.12, 2.14, 2.16, 2.18], ylabel: 'held-out loss', aria: 'Held-out loss for three learning rates' });
    const st = mk('stop', { yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: pct, ylabel: 'replies that stop', aria: 'Share of replies that stop' });
    const wk = mk('wiki', { yr: [2.66, 2.74], yticks: [2.66, 2.68, 2.7, 2.72, 2.74], ylabel: 'wikitext loss', hlines: [{ y: base.wiki, label: 'base model', color: K.teal, left: true }], aria: 'Loss on wikitext' });
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Measure" data-seg="m"></div></div><div class="single"><div class="scroll" id="ex2-chart"></div></div>
      ${legend(keys.map(k => ({ color: RUNCOL[k], label: RUNLAB[k] + (RS[k].complete ? '' : ' (incomplete)') })))}<p class="src" id="ex2-note"></p>`);
    const notes = { heldout: 'Mean loss per reply token on the first 300 conversations of the no_robots test split, which the runs never train on.',
      stop: 'Share of the 24 prompts whose greedy reply ends with <|endoftext|> within 200 tokens. Standard error up to ±10 points per point.',
      wiki: 'Next-token loss on 64 windows of 256 tokens of wikitext-2 (test split): ordinary text, far from chat. Rising above the teal line means the model is losing some of what it predicted well before SFT.' };
    const m = seg(el, 'm', [['heldout', 'Held-out loss'], ['stop', 'Replies that stop'], ['wiki', 'Drift: wikitext loss']], () => draw());
    function draw() { $('#ex2-chart', el).innerHTML = { heldout: hl, stop: st, wiki: wk }[m()]; $('#ex2-note', el).textContent = notes[m()]; }
    draw();
    const t = $('#t-ex2');
    if (t) {
      const fin = k => RS[k].evals[RS[k].evals.length - 1];
      const best = k => RS[k].evals.reduce((a, e) => (e.heldout < a.heldout ? e : a));
      const from = (k, ok) => { const e = RS[k].evals.find(ok); return e ? e.step : 'never'; };
      t.innerHTML = `<table class="data"><thead><tr><th>Peak lr</th><th>No role markers from step</th><th>≥ 18 of 24 stop at step</th><th>Held-out loss: best (step) · final</th><th>Wikitext, final</th></tr></thead><tbody>${
        keys.map(k => `<tr><td style="color:${RUNCOL[k]}">${RUNLAB[k].replace(/^lr /, '').replace(' (default)', '')}</td><td>${from(k, e => e.marker === 0)}</td><td>${from(k, e => e.stop >= 0.75)}</td><td>${best(k).heldout.toFixed(3)} (${best(k).step}) · ${fin(k).heldout.toFixed(3)}</td><td>${fin(k).wiki.toFixed(3)}</td></tr>`).join('')}</tbody></table><p class="src">Base model at step 0: held-out 2.174, wikitext ${base.wiki.toFixed(3)}, 6 of 24 stop, 9 with markers.</p>`;
    }
    const sp = $('#w-ex2-samples');
    if (sp) {
      body(sp, `<div class="row"><div class="seg" role="group" aria-label="Prompt" data-seg="p2"></div></div><div id="ex2-s"></div>`);
      const pi = seg(sp, 'p2', RS[keys[0]].prompts.slice(0, 6).map((p, i) => [String(i), p.length > 26 ? p.slice(0, 24) + '…' : p]), () => drawS());
      function drawS() {
        $('#ex2-s', sp).innerHTML = keys.map(k => { const e = RS[k].evals[RS[k].evals.length - 1], g = e.gens[+pi()];
          return `<p style="margin:10px 0 4px;color:${RUNCOL[k]};font-family:var(--sans);font-size:14px">${RUNLAB[k]}, step ${e.step}</p><pre style="white-space:pre-wrap;word-break:break-word;font-size:13px;line-height:1.45;background:#000;border:1px solid #272b36;border-radius:6px;padding:8px;margin:0">${hiText(g.text)}${g.stop ? '<span style="color:#F4D345">&lt;|endoftext|&gt;</span>' : '<span style="color:#FC6255"> … (limit)</span>'}</pre>`; }).join('');
      }
      drawS();
    }
  }

  // ------------------------------------------------------------------ Since the book: four real templates
  function modern() {
    const el = $('#w-modern'), H = D.hub && D.hub.models; if (!el || !H) return;
    const M = [['HuggingFaceH4/zephyr-7b-beta', 'Zephyr (2023)'], ['allenai/OLMo-2-0425-1B-SFT', 'OLMo 2 (2025)'], ['Qwen/Qwen3-0.6B', 'Qwen3 (2025)'], ['openai/gpt-oss-20b', 'gpt-oss (2025)']];
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Model" data-seg="mod"></div><div class="seg" role="group" aria-label="Conversation" data-seg="conv"></div></div><div id="md-out"></div>`);
    const mod = seg(el, 'mod', M, () => draw());
    const conv = seg(el, 'conv', [['pirate', 'The book’s pirate prompt'], ['agent', 'A tool call with reasoning']], () => draw());
    function draw() {
      const r = H[mod()], c = conv();
      const text = c === 'agent' ? r.agent : r.pirate;
      const note = c === 'agent' && !r.agent ? 'This template has no tool or reasoning fields; transformers renders only the text messages.' :
        c === 'agent' && mod().includes('gpt-oss') ? 'Harmony format: the reasoning goes to the analysis channel and the tool call to the commentary channel, addressed with to=functions.get_weather. This template rendered only the first of the two tool calls in the assistant message; the second was dropped without an error.' :
        c === 'agent' ? 'Tool signatures are written into the system turn as JSON inside <tools>; the reasoning sits inside <think>; tool results come back as a user turn wrapped in <tool_response>.' :
        mod().includes('gpt-oss') ? 'The book’s system prompt is moved into a developer message; the template writes its own system message with a knowledge cutoff, today’s date and a reasoning level.' :
        mod().includes('OLMo') ? 'Same as the book’s Tülu example (p. 36), with <|endoftext|> in front as the start token.' :
        mod().includes('Qwen3') ? 'Identical to the book’s ChatML output on p. 35, character for character.' : 'Identical to the book’s Zephyr output on p. 36.';
      $('#md-out', el).innerHTML = text ? `<pre style="white-space:pre-wrap;word-break:break-word;font-size:13px;line-height:1.45;background:#000;border:1px solid #272b36;border-radius:6px;padding:10px;max-height:440px;overflow:auto">${hiText(text)}</pre>
        <p class="src">${esc(note)} Template: ${r.chars.toLocaleString('en-US')} characters of Jinja. ${c === 'pirate' ? `The pirate prompt is ${r.pirate_tokens} tokens.` : ''}</p>` : `<p>${esc(note)}</p>`;
    }
    draw();
  }

  function all() { render(); sizes(); lr(); ex1(); samples(); ex2(); modern(); }
  try { all(); } catch (e) { console.error('[ch04 widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details.answer').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
