/* Lambert, RLHF, Chapter 13 (Tool use and function calling) — scenes. Interactive and measured figures are in ch13-widgets.js.
 * Data: window.CH13 (assets/ch13-data.js, written by checks/ch13_build_data.py). */
(function () {
  'use strict';
  const { Scene, C, bar, drawRich } = Companion;
  const D = window.CH13 || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.0004 ? '−' : '') + Math.abs(v).toFixed(3);

  // One colour per quantity, as in every page of this companion. A tool and what it returns are teal:
  // like a frozen model, a tool is fixed and is never trained.
  const COL = { model: C.BLUE, tool: C.TEAL, r: C.GOLD, A: C.ORANGE, base: C.MAROON_A, hold: C.PURPLE_A, ok: C.GREEN, bad: C.RED,
    samp: C.PINK, cur: C.YELLOW, dim: C.GREY_C, user: C.GREY_A, sys: C.GREY_B };
  const ROLE = { system: COL.sys, user: COL.user, assistant: COL.model, tool: COL.tool, call: COL.model, answer: COL.model };

  // A message card: a rounded box in the colour of whoever wrote it, a role tag, and one line of monospaced content.
  function card(s, o) {
    const col = o.color || ROLE[o.role] || C.WHITE, h = o.h || 38, tagW = o.tagW ?? 90;
    const box = s.cell(hidden({ x: o.x, y: o.y, w: o.w, h, radius: 6, stroke: col, fill: col, fillOpacity: 0.09, lineWidth: 1.5 }));
    const tag = s.text(hidden({ x: o.x + 10, y: o.y + h / 2, text: o.tag || o.role, size: 13, font: 'sans', color: col }));
    const body = s.text(hidden({ x: o.x + tagW, y: o.y + h / 2, text: o.text, size: o.size || 13.5, font: 'mono', color: o.textColor || C.WHITE }));
    return { box, tag, body, all: [box, tag, body], col };
  }
  const box = (s, o) => s.cell(hidden(Object.assign({ radius: 8, fillOpacity: 0.14, lineWidth: 2, font: 'sans', textSize: 16, bold: true }, o, { fill: o.fill || o.stroke })));
  const label = (s, o) => s.text(hidden(Object.assign({ size: 14, font: 'sans', color: C.GREY_B }, o)));
  // A curly brace under a run of cells, with a label.
  function brace(s, o) {
    return s.custom((ctx, p) => {
      const { x1, x2, y } = o, m = (x1 + x2) / 2;
      ctx.strokeStyle = o.color; ctx.lineWidth = 1.6; ctx.beginPath();
      ctx.moveTo(x1, y); ctx.quadraticCurveTo(x1, y + 8, x1 + 8, y + 8); ctx.lineTo(m - 8, y + 8); ctx.quadraticCurveTo(m, y + 8, m, y + 15);
      ctx.quadraticCurveTo(m, y + 8, m + 8, y + 8); ctx.lineTo(x2 - 8, y + 8); ctx.quadraticCurveTo(x2, y + 8, x2, y); ctx.stroke();
      drawRich(ctx, o.text, m, y + 28, { size: 13, font: 'sans', color: o.color, align: 'center' });
    }, { opacity: 0 });
  }

  // ------------------------------------------------------------------ scene 1: a task the weights cannot do
  function sceneAsk() {
    const s = new Scene('#s-ask');
    const req1 = label(s, { x: 30, y: 30, text: 'user:  Move all the arXiv papers in my downloads folder to my ~/research/ directory,', size: 16, color: COL.user });
    const req2 = label(s, { x: 79, y: 54, text: 'with names indicating the date of the paper.', size: 16, color: COL.user });
    const model = box(s, { x: 24, y: 104, w: 150, h: 64, stroke: COL.model, text: 'model π_{θ}', textColor: COL.model, font: 'math', textSize: 22 });
    const mNote1 = label(s, { x: 99, y: 186, text: 'writes text only;', size: 13, align: 'center' });
    const mNote2 = label(s, { x: 99, y: 204, text: 'weights fixed at training', size: 13, align: 'center' });
    const tools = box(s, { x: 798, y: 104, w: 140, h: 160, stroke: COL.tool, text: '', textColor: COL.tool });
    const tHead = label(s, { x: 868, y: 124, text: 'tools', size: 16, color: COL.tool, align: 'center', bold: true });
    const chips = ['list_dir', 'move'].map((t, i) => s.cell(hidden({ x: 813, y: 148 + i * 52, w: 110, h: 36, radius: 6, stroke: COL.tool, text: t, font: 'mono', textSize: 14, textColor: COL.tool })));
    const orch = label(s, { x: 868, y: 286, text: 'run by the orchestrator', size: 13, color: COL.tool, align: 'center' });
    const X = 196, W = 582, Y0 = 104, P = 47;
    const lines = [
      ['call', 'list_dir(path="~/Downloads")'],
      ['tool', '["2401.04088v2.pdf", "notes.txt", "2312.00752.pdf"]'],
      ['call', 'move("2401.04088v2.pdf", "~/research/2024-01_2401.04088v2.pdf")'],
      ['tool', '{"ok": true}'],
      ['call', 'move("2312.00752.pdf", "~/research/2023-12_2312.00752.pdf")'],
      ['tool', '{"ok": true}'],
      ['answer', 'Moved 2 papers. notes.txt is not a paper, so I left it.'],
    ];
    const cards = lines.map(([role, text], i) => card(s, { x: X, y: Y0 + i * P, w: W, role, tag: role === 'tool' ? 'result' : role, text, tagW: 62, size: 13 }));
    const toTool = [0, 2, 4].map(i => s.arrow(hidden({ x1: X + W + 4, y1: Y0 + i * P + 19, x2: 796, y2: Y0 + i * P + 19, color: COL.model, width: 2, progress: 0 })));
    const fromTool = [1, 3, 5].map(i => s.arrow(hidden({ x1: 796, y1: Y0 + i * P + 19, x2: X + W + 4, y2: Y0 + i * P + 19, color: COL.tool, width: 2, progress: 0 })));
    const chipOf = [0, 1, 1];
    const done = label(s, { x: X + W + 14, y: Y0 + 6 * P + 19, text: 'no call: stop', size: 14, color: COL.ok });
    const schema = [0, 2, 4].map(i => label(s, { x: X + W - 6, y: Y0 + i * P + 19, text: '✓', size: 17, color: COL.hold, align: 'right', bold: true }));
    const terms = [
      label(s, { x: 30, y: 456, text: 'tool use: the model emits a request, an orchestrator runs it, the result joins the context', size: 15, color: C.WHITE }),
      label(s, { x: 30, y: 484, text: 'function calling: tool use whose arguments must fit a declared schema (✓: checked against it)', size: 15, color: COL.hold }),
      label(s, { x: 30, y: 512, text: 'code execution: tool use where the tool is a code interpreter and its printout is the result', size: 15, color: COL.tool }),
    ];

    s.step('A request that no set of weights can answer alone: it depends on a folder that exists only on this machine. The <span class="c-q">model</span> can only write text. The <span class="c-t">tools</span> can act, but only when something calls them.', t => {
      t.fadeIn([req1, req2, model, mNote1, mNote2, tools, tHead, chips, orch]);
    });
    s.step('The model writes a structured request, a tool name and its arguments, and stops. An <b>orchestrator</b>, ordinary code outside the model, reads the request and calls the tool.', t => {
      t.fadeIn(cards[0].all).then(0.1).draw(toTool[0], { dur: 0.5 }).fadeIn(toTool[0], { dur: 0.1 }).then().indicate(chips[0]);
    });
    s.step('The orchestrator appends the result to the context. The model did not write these tokens; it reads them on its next turn, like text a user pasted.', t => {
      t.fadeIn(fromTool[0], { dur: 0.1 }).draw(fromTool[0], { dur: 0.5 }).then().fadeIn(cards[1].all);
    });
    s.step('An arXiv identifier starts with the year and month of submission, so 2401 means January 2024. The model renames the first paper with one call and gets a confirmation back.', t => {
      t.fadeIn(cards[2].all).then().fadeIn(toTool[1], { dur: 0.1 }).draw(toTool[1], { dur: 0.4 }).then().indicate(chips[chipOf[1]]);
      t.fadeIn(fromTool[1], { dur: 0.1 }).draw(fromTool[1], { dur: 0.4 }).then().fadeIn(cards[3].all);
    });
    s.step('The second paper, 2312, is from December 2023. <code>notes.txt</code> is not an arXiv identifier, and the model leaves it alone.', t => {
      t.fadeIn(cards[4].all).then().fadeIn(toTool[2], { dur: 0.1 }).draw(toTool[2], { dur: 0.4 }).then().indicate(chips[1]);
      t.fadeIn(fromTool[2], { dur: 0.1 }).draw(fromTool[2], { dur: 0.4 }).then().fadeIn(cards[5].all);
    });
    s.step('With nothing left to do the model writes plain text with no call in it. That is the signal for the orchestrator to stop and show the answer.', t => {
      t.fadeIn(cards[6].all).then().fadeIn(done);
    });
    s.step('The book’s three terms name parts of this one picture. Every call here was also checked against a declared <span class="c-u">schema</span> before it ran, which is what makes it function calling. Had the tool been a Python interpreter, it would be code execution.', t => {
      t.fadeIn(schema, { lag: 0.15 }).fadeIn(terms, { lag: 0.3 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: the orchestration loop (p. 171)
  function sceneLoop() {
    const VAR = { messages: C.GREY_A, response: COL.model, call: COL.cur, result: COL.tool, tools: C.TEAL_E };
    const s = new Scene('#s-loop', { code: { title: 'The orchestration loop (p. 171)', lang: 'py', vars: VAR, lines: [
      ['1', 'messages = [...]'],
      ['2', 'while True:'],
      ['3', '    response = model(messages, tools=tools)'],
      ['4', '    if not response.tool_calls:'],
      ['5', '        return response.text'],
      ['6', '    messages.append(response.message)'],
      ['7', '    for call in response.tool_calls:'],
      ['8', '        result = execute_tool(call.name, call.args)'],
      ['9', '        messages.append({"role": "tool",'],
      ['', '            "tool_call_id": call.id, "content": result})'],
    ] } });
    const X = 20, W = 632, Y0 = 56, P = 50;
    const msgs = [
      ['system', 'instructions + 3 tool schemas (pp. 169–170)'],
      ['user', 'When is Star Wars playing near 94103 on 2026-12-05?'],
      ['assistant', 'search_movies(query="Star Wars")'],
      ['tool', '[{"movie_id": "m101", "title": "Star Wars"}, {"movie_id": "m102", …}]'],
      ['assistant', 'get_showtimes(movie_id="m101", zip_code="94103", date="2026-12-05")'],
      ['tool', '{"movie_id": "m101", …, "times": ["20:45", "21:50"]}'],
    ];
    const head = label(s, { x: X, y: 28, text: 'messages', size: 15, color: C.GREY_A, bold: true });
    const cards = msgs.map(([role, text], i) => card(s, { x: X, y: Y0 + i * P, w: W, role, text, tagW: 86, size: 13 }));
    const mdl = box(s, { x: 690, y: 56, w: 250, h: 54, stroke: COL.model, text: 'model(messages, tools)', textColor: COL.model, font: 'mono', textSize: 15 });
    const tHead = label(s, { x: 815, y: 150, text: 'tools (run by execute_tool)', size: 14, color: COL.tool, align: 'center' });
    const tl = ['search_movies', 'get_movie_details', 'get_showtimes'].map((n, i) => s.cell(hidden({ x: 690, y: 170 + i * 50, w: 250, h: 38, radius: 6, stroke: COL.tool, text: n, font: 'mono', textSize: 15, textColor: COL.tool })));
    const ret = card(s, { x: X, y: 430, w: W, role: 'return', color: COL.ok, text: 'Star Wars plays near 94103 on 2026-12-05 at 20:45 and 21:50.', tagW: 86, size: 13 });
    const retNote = label(s, { x: X, y: 488, text: '', size: 14, color: C.GREY_B });
    const n = { v: 2 };
    const step = (i, tool, res) => {
      const callName = tool === 0 ? 'search_movies' : 'get_showtimes';
      const turn = i === 2 ? 1 : 2;
      s.step(`<b>Turn ${turn}.</b> The model is called with the ${n.v} messages so far and the tool list. Its response holds one tool call, so the loop does not return: it appends the response, runs <code>${callName}</code>, and appends the <span class="c-t">result</span> as a <code>tool</code> message.`,
        { hl: ['3'], tok: ['response', 'messages', 'tools'], watch: { messages: `${n.v} entries` }, trace: '' }, t => {
          t.indicate(mdl, { color: COL.cur }).mark();
          t.hl(['4']).tok(['response']).watch({ messages: `${n.v} entries`, 'response.tool_calls': '1 call' }).mark();
          t.hl(['6']).tok(['messages', 'response']).fadeIn(cards[i].all).watch({ messages: `${n.v + 1} entries` }).mark();
          t.hl(['7', '8']).tok(['call', 'result']).watch({ messages: `${n.v + 1} entries`, call: callName });
          t.indicate(tl[tool], { color: COL.cur }).trace(`${s.v('result', 'result')} = ${s.v('call', callName)}(…) → ${s.v('result', res)}`).mark();
          t.hl(['9']).tok(['messages', 'result', 'call']).fadeIn(cards[i + 1].all).watch({ messages: `${n.v + 2} entries` });
        });
      n.v += 2;
    };
    s.step('<code>messages</code> starts with a system message carrying the three tool schemas of pp. 169–170, and the user’s question. The orchestrator owns this list; the model sees all of it on every call.', { hl: ['1'], tok: ['messages'], watch: { messages: '2 entries' } }, t => {
      t.fadeIn([head, mdl, tHead, tl]).fadeIn([cards[0].all, cards[1].all], { lag: 0.2 });
    });
    step(2, 0, '2 matches');
    step(4, 2, 'times 20:45, 21:50');
    s.step('<b>Turn 3.</b> The model now has what it needs and answers in plain text. <code>response.tool_calls</code> is empty, so the loop returns the text. Three model calls, two tool calls, six messages.', { hl: ['3'], tok: ['response', 'messages'], watch: { messages: '6 entries' }, trace: '' }, t => {
      t.indicate(mdl, { color: COL.cur }).mark();
      t.hl(['4', '5']).tok(['response']).watch({ messages: '6 entries', 'response.tool_calls': 'none' }).fadeIn(ret.all);
    });
    const M = D.templates && D.templates.movie;
    if (M) {
      const r = M.by_role;
      s.step(`What the model actually reads is one token stream. Rendered by Qwen2.5-0.5B-Instruct’s chat template, this conversation with its final answer is <b>${M.tokens} tokens</b>: ${r.system} for the system message and tool schemas, ${r.user} for the question, ${r.tool} of <span class="c-t">tool output</span> and ${r.assistant} written by the <span class="c-q">model</span>. Supervised training on it would put only those ${M.in_loss} in the loss.`,
        { hl: [], tok: [], trace: '' }, t => {
          t.set(retNote, { text: `as tokens: ${r.system} system + ${r.user} user + ${r.tool} tool output + ${r.assistant} model-written = ${M.tokens}` }).fadeIn(retNote);
          t.to([cards[0].all, cards[1].all, cards[3].all, cards[5].all], { opacity: 0.45 }, { dur: 0.5 });
        });
    }
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: figure 42 and the loss mask
  function sceneMask() {
    const VAR = { messages: C.GREY_B, new: COL.cur, in_loss: COL.hold, labels: COL.model, input_ids: C.GREY_A };
    const s = new Scene('#s-mask', { code: { title: 'Building the labels (code/ch13_examples.py)', lang: 'py', vars: VAR, lines: [
      ['1', 'for j in range(1, len(messages) + 1):'],
      ['2', '    ids = render(messages[:j])'],
      ['3', '    new = ids[len(input_ids):]'],
      ['4', '    in_loss = messages[j-1]["role"] == "assistant"'],
      ['5', '    input_ids += new'],
      ['6', '    labels += new if in_loss else [-100] * len(new)'],
    ] } });
    const x0 = 112, pitch = 76, cw = 70, yP = 54, yR = 136, ch = 42;
    const cx = i => x0 + i * pitch;
    const ptoks = ["What's", '123', '*', '456?'];
    const rtoks = ['Let', 'me', 'calc:', '<code>', '123*456', '</code>', '<out>', '56088', '</out>', 'Answer:', '56,088'];
    const kind = ['gen', 'gen', 'gen', 'call', 'call', 'call', 'out', 'out', 'out', 'gen', 'gen'];
    const pl = label(s, { x: 20, y: yP + ch / 2, text: 'Prompt', size: 15, color: C.GREY_B, bold: true });
    const rl = label(s, { x: 20, y: yR + ch / 2, text: 'Response', size: 15, color: COL.model, bold: true });
    const pc = ptoks.map((w, i) => s.cell(hidden({ x: cx(i), y: yP, w: cw, h: ch, radius: 5, stroke: C.GREY_C, text: w, font: 'mono', textSize: 13, textColor: C.GREY_B })));
    const pMask = label(s, { x: cx(4) + 6, y: yP + ch / 2, text: '(not in the loss)', size: 13, color: C.GREY_C });
    const slots = rtoks.map((_, i) => s.cell(hidden({ x: cx(i), y: yR, w: cw, h: ch, radius: 5, stroke: C.GREY_D, dash: [3, 3] })));
    const rc = rtoks.map((w, i) => {
      const out = kind[i] === 'out';
      return s.cell(hidden({ x: cx(i), y: yR, w: cw, h: ch, radius: 5, stroke: out ? COL.tool : COL.model, fill: out ? COL.tool : COL.model, fillOpacity: 0.12,
        text: w, font: 'mono', textSize: 13, textColor: out ? COL.tool : COL.model }));
    });
    const br = [brace(s, { x1: cx(0), x2: cx(2) + cw, y: yR + ch + 6, color: COL.model, text: 'generates' }),
      brace(s, { x1: cx(3), x2: cx(5) + cw, y: yR + ch + 6, color: COL.model, text: 'tool call (model-written)' }),
      brace(s, { x1: cx(6), x2: cx(8) + cw, y: yR + ch + 6, color: COL.tool, text: 'tool output (injected)' }),
      brace(s, { x1: cx(9), x2: cx(10) + cw, y: yR + ch + 6, color: COL.model, text: 'continues' })];
    const exe = box(s, { x: cx(4) - 10, y: 262, w: 3 * pitch + 20, h: 46, stroke: COL.tool, text: 'executor: 123*456 → 56088', textColor: COL.tool, font: 'mono', textSize: 14 });
    const down = s.arrow(hidden({ x1: cx(5) + cw / 2 - 6, y1: yR + ch + 50, x2: cx(5) + cw / 2 - 20, y2: 260, color: COL.tool, width: 2, progress: 0 }));
    const up = s.arrow(hidden({ x1: cx(6) + 20, y1: 260, x2: cx(6) + 36, y2: yR + ch + 50, color: COL.tool, width: 2, progress: 0 }));
    const stop = label(s, { x: cx(5) + cw / 2, y: yR - 14, text: 'stop: run the call', size: 13, color: COL.cur, align: 'center' });
    const ml = label(s, { x: 20, y: 334, text: 'loss mask', size: 15, color: COL.hold, bold: true });
    const mk = rtoks.map((_, i) => s.text(hidden({ x: cx(i) + cw / 2, y: 334, text: kind[i] === 'out' ? '0' : '1', size: 20, font: 'mono', color: kind[i] === 'out' ? C.GREY_C : COL.hold, align: 'center' })));
    const nll = D.qwen && D.qwen.nll;
    const bx = 560, unit = 32, y0b = 498;
    const groups = nll ? [['call', 'its own call', COL.model], ['tool', 'tool output', COL.tool], ['answer', 'answer digits', COL.model]] : [];
    const bars = groups.map(([k, , col], i) => bar(s, { x: bx + i * 120, y0: y0b, w: 60, unit, v: 0, color: col, label: v => v.toFixed(2), size: 14 }));
    const bhead = label(s, { x: 20, y: 392, text: 'Measured with Qwen2.5-0.5B-Instruct, 40 transcripts like this one:', size: 14, color: C.GREY_B });
    const bhead2 = label(s, { x: 20, y: 416, text: 'mean loss per token, in nats', size: 14, color: C.GREY_B });
    const gl = groups.map(([, name, col], i) => label(s, { x: bx + i * 120 + 30, y: y0b + 18, text: name, size: 13, color: col, align: 'center' }));
    const names = groups.map(([, name, col], i) => label(s, { x: 20, y: 448 + i * 24, text: '', size: 14, color: col }));

    s.step('Figure 42 of the book, rebuilt. The prompt is grey: it is context, never a training target. The response row is empty; the model is about to write it.', t => {
      t.fadeIn([pl, rl, pc, slots, pMask]);
    });
    s.step('The <span class="c-q">model</span> samples ordinary tokens, one at a time.', t => {
      range(3).forEach(i => { t.fadeIn(rc[i], { dur: 0.25 }).indicate(rc[i], { dur: 0.35 }).then(0.05); });
    });
    s.step('Then it writes a tool call, still its own tokens. When it emits the closing tag, the orchestrator stops sampling: the closing tag works as a stop sequence.', t => {
      range(3).forEach(k => { const i = 3 + k; t.fadeIn(rc[i], { dur: 0.25 }).indicate(rc[i], { dur: 0.35 }).then(0.05); });
      t.fadeIn([br[0], br[1], stop]);
    });
    s.step('An external executor runs <code>123*456</code> and the orchestrator injects its output, <span class="c-t">56088</span>, into the sequence. These three tokens were not sampled from the model.', t => {
      t.fadeOut(stop, { dur: 0.2 }).fadeIn(down, { dur: 0.1 }).draw(down, { dur: 0.4 }).then().fadeIn(exe).then(0.2).fadeIn(up, { dur: 0.1 }).draw(up, { dur: 0.4 }).then();
      range(3).forEach(k => t.fadeIn(rc[6 + k], { dur: 0.25, delay: k * 0.12 }));
      t.then().fadeIn(br[2]);
    });
    s.step('Generation resumes after the injected output, and the model answers. One completion holds a single tool call here; it can hold several.', t => {
      range(2).forEach(k => { const i = 9 + k; t.fadeIn(rc[i], { dur: 0.25 }).indicate(rc[i], { dur: 0.35 }).then(0.05); });
      t.fadeIn(br[3]);
    });
    s.step('Training builds the labels one message at a time. A <code>tool</code> message gets <code>-100</code>, which the loss ignores, so the mask is 0 on the injected output and 1 on everything the model wrote, the call included.', { hl: ['1', '2', '3'], tok: ['messages', 'new'] }, t => {
      t.mark();
      t.hl(['4', '5', '6']).tok(['in_loss', 'labels', 'new']).watch({ messages: 'assistant: Let me calc: <code>…</code>', in_loss: 'True' }).fadeIn([ml, mk.slice(0, 6)], { lag: 0.04 }).mark();
      t.watch({ messages: 'tool: <out>56088</out>', in_loss: 'False' }).fadeIn(mk.slice(6, 9), { lag: 0.05 });
      t.to(rc.slice(6, 9), { textColor: C.GREY_C, fillOpacity: 0 }, { dur: 0.5 }).mark();
      t.watch({ messages: 'assistant: Answer: 56,088', in_loss: 'True' }).fadeIn(mk.slice(9), { lag: 0.05 });
    });
    if (nll) {
      const v = groups.map(([k]) => nll[k].mean);
      s.step(`Why the mask matters, measured. Put the transcripts through the model and read its loss per token: ${f2(v[0])} nats on its own call, ${f2(v[2])} on the answer digits, which only copy the tool’s output, and <b>${f2(v[1])}</b> on the tool’s output itself. Without the mask, the largest share of the gradient would train the model to guess products it should be computing.`,
        { hl: [], tok: [], watch: {}, trace: '' }, t => {
          t.fadeIn([bhead, bhead2]);
          groups.forEach(([k, name], i) => { t.set(names[i], { text: `${['■', '■', '■'][i]} ${name}: ${f2(nll[k].mean)} ± ${f2(nll[k].se)}` }); });
          t.fadeIn(names, { lag: 0.1 }).fadeIn(bars, { lag: 0.1 }).fadeIn(gl, { lag: 0.1 });
          bars.forEach((b, i) => t.to(b, { v: v[i] }, { dur: 0.9 }));
        });
    }
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: figure 43, one reward for a whole trajectory
  function sceneTraj() {
    const VAR = { rewards: COL.r, advantages: COL.A, adv_tok: COL.A, per_token_logps: COL.model, completion_mask: COL.hold };
    const s = new Scene('#s-traj', { code: { title: 'trajectory_pg_loss (code/ch13_examples.py)', lang: 'py', vars: VAR, lines: [
      ['1', 'advantages = (rewards - rewards.mean())'],
      ['', '             / (rewards.std() + eps)'],
      ['2', 'adv_tok = advantages[:, None].expand_as(per_token_logps)'],
      ['3', 'pg = -(adv_tok * per_token_logps'],
      ['', '       * completion_mask).sum(-1)'],
      ['4', 'loss = (pg / completion_mask.sum(-1)).mean()'],
    ] } });
    const data = box(s, { x: 20, y: 96, w: 120, h: 62, stroke: C.GREY_C, text: 'training data', textColor: C.GREY_B, textSize: 15 });
    const agent = box(s, { x: 250, y: 86, w: 170, h: 82, stroke: COL.model, text: 'agent π_{θ}', textColor: COL.model, font: 'math', textSize: 22 });
    const env = box(s, { x: 560, y: 86, w: 190, h: 82, stroke: COL.tool, text: 'environment & tools', textColor: COL.tool, textSize: 16 });
    const grade = box(s, { x: 410, y: 8, w: 210, h: 42, stroke: COL.r, text: 'grading / verification', textColor: COL.r, textSize: 15 });
    const aS = s.arrow(hidden({ x1: 142, y1: 127, x2: 246, y2: 127, color: C.GREY_B, width: 2 }));
    const aSl = label(s, { x: 194, y: 112, text: 's_{i}', size: 20, font: 'math', color: C.GREY_A, align: 'center' });
    const aA = s.arrow(hidden({ x1: 422, y1: 106, x2: 556, y2: 106, color: COL.model, width: 2.5 }));
    const aAl = label(s, { x: 489, y: 90, text: 'a_{t}', size: 20, font: 'math', color: COL.model, align: 'center' });
    const aO = s.arrow(hidden({ x1: 556, y1: 150, x2: 422, y2: 150, color: COL.tool, width: 2.5 }));
    const aOl = label(s, { x: 489, y: 168, text: 'o_{t}', size: 20, font: 'math', color: COL.tool, align: 'center' });
    const aG = s.arrow(hidden({ x1: 700, y1: 84, x2: 622, y2: 30, color: C.GREY_B, width: 2 }));
    const aR = s.arrow(hidden({ x1: 408, y1: 30, x2: 340, y2: 84, color: COL.r, width: 2.5 }));
    const aRl = label(s, { x: 352, y: 46, text: 'r_{T}', size: 20, font: 'math', color: COL.r, align: 'center' });
    // Four trajectories of one prompt: segments [kind, tokens]
    const T = [
      [['s', 2], ['a', 3], ['o', 2], ['a', 3], ['o', 2], ['a', 2]],
      [['s', 2], ['a', 3], ['o', 2], ['a', 2]],
      [['s', 2], ['a', 3], ['o', 2], ['a', 2], ['o', 3], ['a', 3]],
      [['s', 2], ['a', 2], ['o', 2], ['a', 3], ['o', 2], ['a', 2]],
    ];
    const R = [1, 0, 0, 1], G = 4;
    const mean = R.reduce((p, v) => p + v, 0) / G, sd = Math.sqrt(R.reduce((p, v) => p + (v - mean) ** 2, 0) / (G - 1));
    const A = R.map(r => (r - mean) / (sd + 1e-6));
    const u = 28, x0 = 70, y0 = 226, rowH = 46;
    const segCol = k => (k === 's' ? C.GREY_C : k === 'a' ? COL.model : COL.tool);
    const strips = T.map((tr, g) => {
      let x = x0, ai = 0, oi = 0;
      return tr.map(([k, n]) => {
        const lab = k === 's' ? 's_{i}' : k === 'a' ? `a_{${++ai}}` : `o_{${++oi}}`;
        const c = s.cell(hidden({ x, y: y0 + g * rowH, w: n * u - 3, h: 34, radius: 4, stroke: segCol(k), fill: segCol(k), fillOpacity: 0.16, text: lab, font: 'math', textSize: 18, textColor: segCol(k) }));
        c.k = k; x += n * u; return c;
      });
    });
    const ends = T.map(tr => x0 + tr.reduce((p, [, n]) => p + n * u, 0));
    const rch = R.map((r, g) => s.cell(hidden({ x: 520, y: y0 + g * rowH, w: 76, h: 32, radius: 4, stroke: r ? COL.ok : COL.bad, text: `r_{T} = ${r}`, font: 'math', textSize: 16, textColor: COL.r })));
    const ach = A.map((a, g) => s.text(hidden({ x: 616, y: y0 + g * rowH + 16, text: `A = ${a > 0 ? '+' : '−'}${Math.abs(a).toFixed(2)}`, size: 17, font: 'math', color: COL.A })));
    const gl = label(s, { x: 20, y: y0 + 1.5 * rowH + 16, text: 'G = 4', size: 15, color: COL.samp, align: 'left' });
    const meanL = label(s, { x: 520, y: y0 + 4 * rowH + 14, text: `group mean ${mean.toFixed(2)}, std ${sd.toFixed(3)}`, size: 14, color: COL.base });
    const zeroL = label(s, { x: x0, y: y0 + 4 * rowH + 14, text: 'tool output (teal): completion_mask = 0, no gradient', size: 14, color: COL.hold });
    const upd = label(s, { x: 20, y: 506, text: 'θ_{t+1} = θ_{t} + α ∇_{θ} J(π_{θ})', size: 20, font: 'math', color: C.WHITE });
    const updNote = label(s, { x: 300, y: 506, text: '', size: 14, color: C.GREY_B });
    const one = strips[0];

    s.step('Figure 43 of the book. A prompt <i>s<sub>i</sub></i> comes from the training data. The <span class="c-q">agent</span> acts, the <span class="c-t">environment and its tools</span> answer, and only when the episode is over does a grader return a <span class="c-r">reward</span>.', t => {
      t.fadeIn([data, agent, env, grade, aS, aSl, aA, aAl, aO, aOl, aG, aR, aRl]);
    });
    s.step('One trajectory, unrolled: action, observation, action, observation, final answer. Each action <span class="c-q"><i>a<sub>t</sub></i></span> is a stretch of model-written tokens; each observation <span class="c-t"><i>o<sub>t</sub></i></span> is a tool’s output pasted into the context.', t => {
      one.forEach((c, i) => {
        t.fadeIn(c, { dur: 0.3 });
        if (c.k === 'a') t.indicate(aA, {}).pulse(aAl, { color: COL.cur }, { dur: 0.4 });
        if (c.k === 'o') t.pulse(aOl, { color: COL.cur }, { dur: 0.4 });
        t.then(0.15);
      });
    });
    s.step('The grader scores the finished trajectory once: <span class="c-r"><i>r<sub>T</sub></i> = 1</span>. Per-sample RLHF has one completion and one reward; here the reward comes after several turns, which is why the book calls this closer to classic RL.', t => {
      t.pulse(aRl, { color: COL.cur }, { dur: 0.6 }).fadeIn(rch[0]);
    });
    s.step('Sample <span class="c-e"><i>G</i> = 4</span> trajectories of the same prompt. They differ in how many calls they make and in whether they end right: <span class="c-r">rewards</span> 1, 0, 0, 1.', { hl: ['1'], tok: ['rewards'], watch: { rewards: '[1, 0, 0, 1]' } }, t => {
      t.fadeIn(gl);
      range(3).forEach(g => t.fadeIn(strips[g + 1], { lag: 0.05 }).fadeIn(rch[g + 1]).then(0.1));
    });
    s.step(`The <span class="c-pi">group mean</span> is ${mean.toFixed(2)} and the standard deviation ${sd.toFixed(3)}, so each trajectory’s <span class="c-h">advantage</span> is (r − ${mean.toFixed(1)}) / ${sd.toFixed(3)} = ±${Math.abs(A[0]).toFixed(2)}. Every token the model wrote in a trajectory gets the same advantage; the tool output gets none.`,
      { hl: ['1', '2'], tok: ['advantages', 'rewards', 'adv_tok'], watch: { rewards: '[1, 0, 0, 1]', advantages: A.map(a => (a > 0 ? '+' : '−') + Math.abs(a).toFixed(2)).join(' ') } }, t => {
        t.fadeIn(meanL).then(0.2).fadeIn(ach, { lag: 0.12 }).then(0.2);
        strips.forEach((st, g) => st.forEach(c => { if (c.k === 'a') t.to(c, { stroke: COL.A, textColor: A[g] > 0 ? COL.ok : COL.bad }, { dur: 0.5 }); else if (c.k === 'o') t.to(c, { fillOpacity: 0, textColor: C.GREY_C }, { dur: 0.5 }); }));
        t.then().fadeIn(zeroL);
      });
    const tr = D.trajectory;
    s.step(`The loss multiplies each token’s log-probability by its advantage and by the mask, then averages. In the page’s toy version (4 trajectories of 6 tokens, 2 of them tool output) the gradient on each model-written token of a rewarded trajectory is ${tr ? f3(tr.row0[0]) : '−0.054'} = −0.87 / (4 tokens × 4 trajectories), and exactly 0 on the tool output.`,
      { hl: ['3', '4'], tok: ['per_token_logps', 'completion_mask', 'adv_tok'], trace: tr ? `grad row 0: [${tr.row0.map(v => f3(v)).join(', ')}]<br>grad row 1: [${tr.row1.map(v => f3(v)).join(', ')}]` : '' }, t => {
        t.fadeIn(upd).set(updNote, { text: 'descending the loss is ascending J: rewarded trajectories become more likely' }).fadeIn(updNote).indicate(agent, { color: COL.cur });
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: MCP on the wire
  function sceneMcp() {
    const VAR = { server: COL.tool, name: COL.cur, arguments: COL.model, weather: COL.tool, inputSchema: COL.hold };
    const s = new Scene('#s-mcp', { code: { title: 'The book’s MCP server (p. 173)', lang: 'py', vars: VAR, lines: [
      ['1', 'from mcp.server import Server'], ['2', 'from mcp.types import Tool, TextContent'], ['3', ''],
      ['4', 'server = Server("weather-server")'], ['5', ''],
      ['6', '@server.list_tools()'], ['7', 'async def list_tools():'], ['8', '    return [Tool('], ['9', '        name="get_weather",'],
      ['10', '        description="Get current weather",'], ['11', '        inputSchema={'], ['12', '            "type": "object",'],
      ['13', '            "properties": {'], ['', '                "location": {"type": "string"}},'], ['14', '            "required": ["location"]'], ['15', '        }'], ['16', '    )]'], ['17', ''],
      ['18', '@server.call_tool()'], ['19', 'async def call_tool(name: str, arguments: dict):'], ['20', '    if name == "get_weather":'],
      ['21', '        weather = fetch_weather('], ['', '            arguments["location"])'], ['22', '        return [TextContent('], ['', '            type="text", text=weather)]'],
    ] } });
    const runs = (D.mcp && D.mcp.runs) || {}, A = runs.A, B = runs.B;
    const host = box(s, { x: 16, y: 14, w: 250, h: 66, stroke: COL.model, text: '', textColor: COL.model });
    const hostT = [label(s, { x: 141, y: 36, text: 'host', size: 16, color: COL.model, align: 'center', bold: true }), label(s, { x: 141, y: 60, text: 'chat app or IDE, with the model', size: 13, color: C.GREY_B, align: 'center' })];
    const cli = box(s, { x: 350, y: 14, w: 230, h: 66, stroke: C.GREY_B, text: '' });
    const cliT = [label(s, { x: 465, y: 36, text: 'MCP client', size: 16, color: C.GREY_A, align: 'center', bold: true }), label(s, { x: 465, y: 60, text: 'one per server, inside the host', size: 13, color: C.GREY_B, align: 'center' })];
    const srv = box(s, { x: 664, y: 14, w: 280, h: 66, stroke: COL.tool, text: '' });
    const srvT = [label(s, { x: 804, y: 36, text: 'MCP server', size: 16, color: COL.tool, align: 'center', bold: true }), label(s, { x: 804, y: 60, text: 'tools · resources · prompts', size: 13, color: C.GREY_B, align: 'center' })];
    const l1 = s.line(hidden({ x1: 268, y1: 47, x2: 348, y2: 47, color: C.GREY_C, width: 2 }));
    const l2 = s.line(hidden({ x1: 582, y1: 47, x2: 662, y2: 47, color: C.GREY_C, width: 2 }));
    const wire = label(s, { x: 622, y: 98, text: 'JSON-RPC 2.0, one message per line on stdin/stdout', size: 13, color: C.GREY_C, align: 'center' });
    // the log: wrapped JSON lines, newest at the bottom
    const NL = 14, ly0 = 140, lp = 28, maxc = 104;
    const logLines = range(NL).map(i => s.text(hidden({ x: 16, y: ly0 + i * lp, text: '', size: 14.5, font: 'mono', color: C.GREY_A })));
    const strip = o => { const c = JSON.parse(JSON.stringify(o)); delete c.jsonrpc; return JSON.stringify(c); };
    const wrap = (str, first) => { const out = []; let rest = str; let pre = first; while (rest.length) { const n = maxc - 3; out.push(pre + rest.slice(0, n)); rest = rest.slice(n); pre = '   '; if (out.length === 3 && rest.length) { out[2] = out[2].slice(0, -1) + '…'; break; } } return out; };
    let cursor = 0;
    const emit = (t, msg, dir, extra = {}) => {
      if (!msg) return;
      const lines = wrap(strip(msg), dir === 'out' ? '→ ' : '← ');
      lines.forEach((ln, k) => {
        const ob = logLines[cursor++]; if (!ob) return;
        t.set(ob, { text: ln, color: extra.color || (dir === 'out' ? C.GREY_A : COL.tool) }).fadeIn(ob, { dur: 0.3, delay: k * 0.05 });
      });
      t.then(0.25);
    };
    const clear = t => { t.fadeOut(logLines, { dur: 0.3 }).then(); cursor = 0; };
    const ex = k => (A ? A.ex[k] : null);

    s.step('Three roles. A <b>host</b> is the application the user talks to. Inside it, an <b>MCP client</b> keeps a connection to each <b>server</b>, and a server wraps one capability. Servers offer three primitives: tools the model can call, read-only resources, and prompt templates.', t => {
      t.fadeIn([host, hostT, cli, cliT, srv, srvT, l1, l2, wire]);
    });
    if (A) {
      s.step(`The client opens the session with <code>initialize</code>. The server answers with the protocol revision it speaks (${ex(0).resp.result.protocolVersion}) and what it can do: tools. The client confirms with a notification, which has no <code>id</code> and gets no reply. These are the real messages, logged by <code>checks/ch13_mcp.py</code> against mcp ${D.mcp.v1}.`,
        { hl: ['4'], tok: ['server'] }, t => { emit(t, ex(0).req, 'out'); emit(t, ex(0).resp, 'in'); emit(t, ex(1).req, 'out'); });
      s.step('<code>tools/list</code> runs the <code>list_tools</code> handler, and the tool comes back with its <span class="c-u">inputSchema</span>. The host copies this schema into the model’s tool list, exactly as the system prompt of Section 13.2 did by hand.', { hl: ['6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16'], tok: ['inputSchema'] }, t => {
        emit(t, ex(2).req, 'out'); emit(t, ex(2).resp, 'in');
      });
      s.step('The model emits a call; the client forwards it as <code>tools/call</code>. The handler receives <code>name</code> and the model-written <span class="c-q">arguments</span> and returns a text block. <code>isError: false</code>.', { hl: ['18', '19', '20', '21', '22'], tok: ['name', 'arguments', 'weather'], trace: '' }, t => {
        emit(t, ex(3).req, 'out'); t.trace(`${s.v('weather', 'weather')} = ${s.v('weather', '"Lisbon: 12 C, light rain"')}`); emit(t, ex(3).resp, 'in');
      });
      s.step('A call without its required argument. The SDK checks the arguments against the <span class="c-u">inputSchema</span> before the handler runs, and the failure comes back as an ordinary result with <code>isError: true</code>: text the model can read and correct, not a crash.', { hl: ['11', '12', '13', '14'], tok: ['inputSchema'], trace: '' }, t => {
        clear(t); emit(t, ex(4).req, 'out'); emit(t, ex(4).resp, 'in', { color: COL.bad });
      });
      s.step('A tool that does not exist. The book’s handler has no <code>else</code> branch, falls off the end and returns <code>None</code>; the SDK reports that as an error result. Raising an exception with a clear message (as <code>code/ch13_examples.py</code> does) tells the model what went wrong.', { hl: ['19', '20'], tok: ['name'] }, t => {
        emit(t, ex(5).req, 'out'); emit(t, ex(5).resp, 'in', { color: COL.bad });
      });
    }
    if (B) {
      const err = (B.stderr || []).slice(-1)[0] || '';
      s.step(`The same file under the current SDK, mcp ${D.mcp.v2}, never answers <code>initialize</code>: the decorator API on line 6 was removed in mcp 2.0. The process exits with <span class="c-bad">${err.replace(/</g, '&lt;')}</span>. Section “Since the book” has the 2.x version.`, { hl: ['6'], tok: [] }, t => {
        clear(t); emit(t, B.ex[0].req, 'out');
        const ob = logLines[cursor++]; t.set(ob, { text: '← (no reply) ' + err, color: COL.bad }).fadeIn(ob);
      });
    }
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: constrained decoding of a tool name
  function sceneConstrain() {
    const K = D.constrained; if (!K) return;
    const VAR = { prefix: COL.cur, names: COL.tool, mask: COL.hold, logits: COL.model };
    const s = new Scene('#s-constrain', { code: { title: 'Constrained decoding (code/ch13_examples.py)', lang: 'py', vars: VAR, lines: [
      ['1', 'def allowed_next_tokens(vocab, names, prefix):'],
      ['2', '    for i, piece in enumerate(vocab):'],
      ['3', '        text = prefix + piece'],
      ['4', '        mask[i] = any(n.startswith(text)'],
      ['', '                      for n in names)'],
      ['5', 'def constrained_step(logits, vocab, names, prefix):'],
      ['6', '    mask = allowed_next_tokens(vocab, names, prefix)'],
      ['7', '    return softmax(logits.masked_fill(~mask, -inf))'],
    ] } });
    const V = K.vocab, L = K.logits, n = V.length;
    const soft = (lg, keep) => { const e = lg.map((v, i) => (keep[i] ? Math.exp(v) : 0)); const z = e.reduce((p, v) => p + v, 0); return e.map(v => v / z); };
    const allow = prefix => V.map(p => K.names.some(nm => nm.startsWith(prefix + p)) || (p === '"' && K.names.includes(prefix)));
    const p0 = soft(L, V.map(() => true)), a1 = allow('get'), p1 = soft(L, a1), a2 = allow('get_show'), p2 = soft(L, a2);
    const chk = K.p_constrained;   // from the Python run; the page recomputes them and they must agree
    const agree = chk.every((v, i) => Math.abs(v - p1[i]) < 1e-3);
    const chips = K.names.map((nm, i) => s.cell(hidden({ x: 24 + i * 220, y: 18, w: 204, h: 34, radius: 6, stroke: COL.tool, text: nm, font: 'mono', textSize: 14, textColor: COL.tool })));
    const ctxText = s.text(hidden({ x: 24, y: 96, text: '<tool_call>{"name": "get', size: 22, font: 'mono', color: COL.model }));
    const caret = s.cell(hidden({ x: 24 + 25 * 13.2, y: 82, w: 12, h: 28, fill: COL.cur, fillOpacity: 0.85, stroke: COL.cur }));
    const x0 = 46, pitch = 88, bw = 52, y0 = 440, unit = 250;
    const bars = range(n).map(i => bar(s, { x: x0 + i * pitch, y0, w: bw, unit, v: p0[i], color: COL.model, label: v => (v < 0.0005 ? '' : v.toFixed(3)), size: 14 }));
    const vl = range(n).map(i => s.text(hidden({ x: x0 + i * pitch + bw / 2, y: y0 + 20, text: V[i], size: 14, font: 'mono', color: C.GREY_A, align: 'center' })));
    const inf = range(n).map(i => s.text(hidden({ x: x0 + i * pitch + bw / 2, y: y0 - 16, text: '−∞', size: 15, font: 'sans', color: COL.hold, align: 'center' })));
    const axis = s.line(hidden({ x1: x0 - 14, x2: x0 + n * pitch - 20, y1: y0, y2: y0, color: C.GREY_C, width: 1.5 }));
    const head = label(s, { x: 24, y: 150, text: 'next-token probabilities after "get"', size: 15, color: C.GREY_B });
    const wIdx = V.indexOf('_weather');
    const bad = s.text(hidden({ x: x0 + wIdx * pitch + bw / 2, y: y0 - p0[wIdx] * unit - 40, text: '→ get_weather: not a tool here', size: 14, font: 'sans', color: COL.bad, align: 'center' }));
    const note = label(s, { x: 24, y: 500, text: '', size: 14, color: C.GREY_B });
    const iShow = V.indexOf('_show'), iMov = V.indexOf('_movie'), iTimes = V.indexOf('times');

    s.step(`The model is writing a call and has produced <code>"get</code>. Over a toy vocabulary of ten pieces its next-token distribution favours <code>_weather</code>, p = ${p0[wIdx].toFixed(3)}. That would spell <code>get_weather</code>, a tool that exists in plenty of training data and not in this tool list.`, { hl: [], tok: [] }, t => {
      t.fadeIn([chips, ctxText, caret, axis, head, vl, bars]).then(0.2).fadeIn(bad);
    });
    s.step('Constrained decoding walks the list of valid names. A piece is allowed only if the text so far plus that piece is still the start of some tool name. After <code>"get</code> only <code>_movie</code> and <code>_show</code> qualify; the other eight get a logit of <span class="c-u">−∞</span>.', { hl: ['1', '2', '3', '4'], tok: ['prefix', 'names', 'mask'], watch: { prefix: '"get', mask: `${a1.filter(Boolean).length} of ${n} allowed` } }, t => {
      t.fadeOut(bad, { dur: 0.3 });
      range(n).forEach(i => { if (!a1[i]) t.to(bars[i], { color: COL.hold, hl: 0.1 }, { dur: 0.5 }).fadeIn(inf[i], { dur: 0.4 }).to(vl[i], { color: C.GREY_D }, { dur: 0.5 }); });
      t.then().indicate([vl[iMov], vl[iShow]], { color: COL.cur });
    });
    s.step(`The softmax runs over what is left. The model’s own preference between the two survivors is kept: ${p1[iMov].toFixed(3)} for <code>_movie</code> and ${p1[iShow].toFixed(3)} for <code>_show</code>.${agree ? ' (The Python run of the same example gives the same numbers.)' : ''}`, { hl: ['5', '6', '7'], tok: ['logits', 'mask'] }, t => {
      range(n).forEach(i => t.to(bars[i], { v: p1[i] }, { dur: 0.8 }));
    });
    s.step(`A <span class="c-e">sample</span> picks <code>_show</code>. Now the text is <code>"get_show</code>, and only one piece can follow, <code>times</code>, so it gets probability 1 whatever the model would have preferred.`, { hl: ['6', '7'], tok: ['prefix', 'mask'], watch: { prefix: '"get_show', mask: `${a2.filter(Boolean).length} of ${n} allowed` } }, t => {
      t.indicate(vl[iShow], { color: COL.samp }).then();
      t.set(ctxText, { text: '<tool_call>{"name": "get_show' }).to(caret, { x: 24 + 30 * 13.2 }, { dur: 0.4 });
      range(n).forEach(i => { t.to(bars[i], { v: p2[i], color: a2[i] ? COL.model : COL.hold, hl: a2[i] ? 0.4 : 0.1 }, { dur: 0.8 }); t.to(inf[i], { opacity: a2[i] ? 0 : 1 }, { dur: 0.4 }).to(vl[i], { color: a2[i] ? C.GREY_A : C.GREY_D }, { dur: 0.4 }); });
      t.set(head, { text: 'next-token probabilities after "get_show"' });
    });
    s.step('The name is finished, <code>get_showtimes</code>, and it is guaranteed to be one of the three tools. A JSON grammar does the same for braces, quotes and argument types. Building a mask fast enough at every step is the engineering cost of this guarantee.', { hl: [], tok: [], watch: {} }, t => {
      t.set(ctxText, { text: '<tool_call>{"name": "get_showtimes"' }).to(caret, { x: 24 + 36 * 13.2 }, { dur: 0.4 }).indicate(chips[2], { color: COL.cur });
      t.set(note, { text: 'vLLM and SGLang expose this as structured outputs; API providers call it strict mode' }).fadeIn(note);
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch13]', fn.name, e); } };
  
  function sceneParallelTools() {
    const s = new Scene('#s-parallel-tools');
    const hdr = s.text({ x: 480, y: 46, text: 'Agentic Tool Topologies: Parallel Fan-Out vs Dependent Chain', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: 'Parallel Fan-Out', sub: 'get_weather(NYC, SFO)', col: C.BLUE },
      { title: 'Tool Barrier', sub: 'Concurrent execution', col: C.TEAL },
      { title: 'Dependent Hop', sub: 'search(id) → fetch(url)', col: C.GOLD }
    ];
    const cw = 257, gap = 24, x0 = 70;
    const boxes = specs.map((d, i) => s.cell({
      x: x0 + i * (cw + gap), y: 120, w: cw, h: 170, radius: 10,
      stroke: d.col, text: '', opacity: 0
    }));
    const titles = specs.map((d, i) => s.text({
      x: x0 + i * (cw + gap) + cw / 2, y: 162, text: d.title,
      size: 16, font: 'sans', color: d.col, align: 'center', bold: true, opacity: 0
    }));
    const subs = specs.map((d, i) => s.text({
      x: x0 + i * (cw + gap) + cw / 2, y: 215, text: d.sub,
      size: 14, font: 'sans', color: C.GREY_A, align: 'center', opacity: 0
    }));
    const readout = s.cell({
      x: 90, y: 355, w: 780, h: 96, radius: 8,
      stroke: C.GREY_B, text: '', font: 'sans', textSize: 15, textColor: C.YELLOW, opacity: 0
    });
    s.step('Real user requests often require multiple tool invocations before the assistant has enough context to answer.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: "Multi-call decision: are tool arguments already known, or does Call 2 need Call 1's output?" }).fadeIn(readout);
    });
    s.step('When queries are independent (e.g. weather in two cities), emitting a parallel tool-call array cuts wall-clock latency in half.', t => {
      t.indicate(boxes[0], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Parallel batch: 1 assistant turn emits [call_1, call_2] → 1 concurrent round-trip' });
    });
    s.step('The runtime executes independent calls concurrently and appends both <tool_response> blocks before resuming generation.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Context append: all tool results return together with loss mask = 0 on tool outputs' });
    });
    s.step('When Call 2 depends on an ID returned by Call 1, RL trajectories must learn to wait, read the observation, and issue a second turn.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Sequential chain: Turn 1 discovers entity_id → Turn 2 queries details(entity_id)' });
    });
    s.done();
  }


  function sceneToolError() {
    const s = new Scene('#s-tool-error');
    const hdr = s.text({ x: 480, y: 46, text: 'Closed-Loop Tool Recovery Under Trajectory RL', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: '1. Bad Call', sub: 'SQL syntax / 400 error', col: C.RED },
      { title: '2. Error Observation', sub: 'Mask = 0 traceback', col: C.TEAL },
      { title: '3. Repair & Succeed', sub: 'r = +1 final answer', col: C.GREEN }
    ];
    const cw = 257, gap = 24, x0 = 70;
    const boxes = specs.map((d, i) => s.cell({
      x: x0 + i * (cw + gap), y: 120, w: cw, h: 170, radius: 10,
      stroke: d.col, text: '', opacity: 0
    }));
    const titles = specs.map((d, i) => s.text({
      x: x0 + i * (cw + gap) + cw / 2, y: 162, text: d.title,
      size: 16, font: 'sans', color: d.col, align: 'center', bold: true, opacity: 0
    }));
    const subs = specs.map((d, i) => s.text({
      x: x0 + i * (cw + gap) + cw / 2, y: 215, text: d.sub,
      size: 14, font: 'sans', color: C.GREY_A, align: 'center', opacity: 0
    }));
    const readout = s.cell({
      x: 90, y: 355, w: 780, h: 96, radius: 8,
      stroke: C.GREY_B, text: '', font: 'sans', textSize: 15, textColor: C.YELLOW, opacity: 0
    });
    s.step('Static SFT trajectories mostly show happy-path tool calls, leaving models brittle when an API or interpreter returns an error.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: 'Happy-path SFT bias: model hallucinates an answer or repeats the exact broken call' }).fadeIn(readout);
    });
    s.step('During online environment RL, malformed arguments or missing keys return structured error messages inside the tool turn.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: "Environment feedback: <tool_response>Error: unknown column 'rev_2025'</tool_response>" });
    });
    s.step('Because trajectory reward r = +1 depends only on the final verified answer, episodes that inspect schema and retry earn full credit.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Credit assignment: positive advantage reinforces inspecting schema and fixing the query' });
    });
    s.step('Masking tool-error tokens (mask = 0) while rewarding recovery actions teaches resilient debugging without memorizing error strings.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Outcome: multi-step RL agents self-repair syntax and schema mismatches at test time' });
    });
    s.done();
  }


  [sceneAsk, sceneLoop, sceneMask, sceneTraj, sceneMcp, sceneConstrain, sceneParallelTools, sceneToolError].forEach(run);
})();
