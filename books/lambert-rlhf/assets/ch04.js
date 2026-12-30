/* Lambert, RLHF, Chapter 4 (Instruction fine-tuning) — scenes. Interactive and measured figures are in ch04-widgets.js.
 * Data: window.CH04 (assets/ch04-data.js, written by checks/ch04_build_data.py). */
(function () {
  'use strict';
  const { Scene, C, drawRich, FONT } = Companion;
  const D = window.CH04 || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f2 = v => v.toFixed(2);
  const f3 = v => v.toFixed(3);
  const pct = v => Math.round(100 * v) + '%';
  const num = v => Math.round(v).toLocaleString('en-US');

  // One colour per quantity, for the whole chapter (the book's colour key, plus four template variables).
  const COL = {
    pi: C.BLUE,          // the model being trained, its probabilities, tokens in the loss
    base: C.TEAL,        // the frozen base model (the reference of this stage)
    mask: C.GREY_C,      // prompt tokens and anything masked out of the loss
    lr: C.PURPLE_A,      // learning rate
    cur: C.YELLOW,       // the message or token being worked on
    gen: C.PINK,         // add_generation_prompt: the cue to sample
    bad: C.RED,          // an error, over-training
    offset: C.MAROON,    // template variable offset
    idx: C.GOLD_E,       // template variable loop.index0
    special: '#9a9a9a',  // template markup
  };

  // JetBrains Mono draws <| and |> as ligatures (triangles); a zero-width non-joiner keeps the characters.
  const noLig = t => String(t).replace(/<\|/g, '<\u200C|').replace(/\|>/g, '|\u200C>');

  // Canvas has no font-variant-ligatures; a little letter spacing (or optimizeSpeed) makes Chrome skip ligatures.
  const noLigCtx = ctx => { if ('letterSpacing' in ctx) ctx.letterSpacing = '0.3px'; if ('textRendering' in ctx) ctx.textRendering = 'optimizeSpeed'; };
  // Centred mono text whose colour animates (token labels inside cells).
  const monoText = (s, x, y, text, o = {}) => s.custom((ctx, p) => {
    ctx.font = `${o.size || 15}px ${FONT.mono}`; ctx.textBaseline = 'middle'; ctx.textAlign = 'center'; noLigCtx(ctx);
    ctx.fillStyle = p.color; ctx.fillText(text, x, y + 1);
  }, { opacity: 0, color: o.color || C.WHITE });

  // Word-wrap a string to lines of at most n characters (hard newlines kept).
  function wrap(str, n) {
    const out = [];
    for (const para of String(str).split('\n')) {
      let line = '';
      for (const w of para.split(' ')) {
        if (line && (line + ' ' + w).length > n) { out.push(line); line = w; } else line = line ? line + ' ' + w : w;
        while (line.length > n) { out.push(line.slice(0, n)); line = line.slice(n); }
      }
      out.push(line);
    }
    return out;
  }

  // A line of mono text made of coloured segments; a segment with chip: true gets a thin box (template markup).
  function segLine(s, x, y, segs, o = {}) {
    const size = o.size || 15;
    return s.custom((ctx, p) => {
      ctx.font = `${size}px ${FONT.mono}`; ctx.textBaseline = 'middle'; noLigCtx(ctx);
      let cx = x;
      for (const g0 of segs) {
        const g = Object.assign({}, g0, { s: noLig(g0.s) }), w = ctx.measureText(g.s).width;
        if (g.chip) { ctx.strokeStyle = g.c; ctx.globalAlpha *= 0.55; ctx.lineWidth = 1; ctx.strokeRect(cx - 1.5, y - size * 0.62, w + 3, size * 1.24); ctx.globalAlpha /= 0.55; }
        ctx.fillStyle = g.c; ctx.fillText(g.s, cx, y + 1); cx += w + (g.chip ? 3 : 0);
      }
    }, { opacity: 0 });
  }
  // Split rendered template text into segments: special markup (<|...|>, </s>) as chips.
  const SPECIAL = /(<\|[a-z_]+\|>|<\/s>)/;
  function segs(text, body, chip = COL.special) {
    return text.split(SPECIAL).filter(Boolean).map(t => (SPECIAL.test(t) ? { s: t, c: chip, chip: true } : { s: t, c: body }));
  }

  // ------------------------------------------------------------------ scene 1: continue, or answer
  function sceneContinue() {
    const R = D.runs && D.runs['5e-6'];
    if (!R || !R.evals.length) throw new Error('no run data for lr 5e-6');
    const e0 = R.evals[0], eN = R.evals[R.evals.length - 1], stepN = eN.step;
    const s = new Scene('#s-continue', { height: 520 });
    const prompt = [['<|endoftext|>', '<|user|>'], ['What is the capital of France?'], ['<|assistant|>']];
    const pbox = s.cell(hidden({ x: 250, y: 16, w: 460, h: 104, radius: 8, stroke: C.GREY_C, lineWidth: 1.2 }));
    const plines = prompt.map((l, i) => segLine(s, 270, 40 + i * 28, l.flatMap(t => segs(t, C.WHITE)), { size: 16 }));
    const plab = s.text(hidden({ x: 240, y: 40, text: 'prompt, as the template renders it', size: 14, font: 'sans', color: C.GREY_B, align: 'right' }));
    const panel = (x, col, title) => [
      s.cell(hidden({ x, y: 150, w: 440, h: 300, radius: 8, stroke: col, lineWidth: 1.5 })),
      s.text(hidden({ x: x + 14, y: 170, text: title, size: 15, font: 'sans', color: col, bold: true })),
    ];
    const P0 = panel(30, COL.base, 'base model, OLMo-2-0425-1B (step 0)');
    const P1 = panel(490, COL.pi, `after instruction tuning (step ${stepN}, lr 5×10^{−6})`);
    // The continuations, wrapped; special markers shown as chips.
    const body = (g, x, col) => {
      let lines = wrap(g.text.replace(/<\|endoftext\|>/g, ''), 46);
      if (lines.length > 8) lines = lines.slice(0, 7).concat(['…']);
      const objs = lines.map((l, i) => segLine(s, x + 14, 202 + i * 27, segs(l, col), { size: 14 }));
      if (g.stop) {                                        // the end-of-sequence token, after the text or on its own line
        const lastLen = lines[lines.length - 1].length, fits = lastLen + 14 <= 46;
        const row = fits ? lines.length - 1 : lines.length;
        objs.push(segLine(s, x + 14 + (fits && lastLen ? lastLen * 8.43 + 4 : 0), 202 + row * 27, [{ s: '<|endoftext|>', c: C.YELLOW, chip: true }], { size: 14 }));
      }
      return { objs, lines };
    };
    const B0 = body(e0.gens[0], 30, C.GREY_A), B1 = body(eN.gens[0], 490, C.GREY_A);
    const q = [250, 710].map(x => s.text(hidden({ x, y: 310, text: 'what comes next?', size: 18, font: 'sans', color: C.GREY_C, align: 'center' })));
    const more0 = s.text(hidden({ x: 44, y: 432, text: e0.gens[0].stop ? `stopped by itself after ${e0.gens[0].len} tokens` : `… still writing at the ${200}-token limit`, size: 14, font: 'sans', color: e0.gens[0].stop ? COL.cur : COL.bad }));
    const more1 = s.text(hidden({ x: 504, y: 432, text: eN.gens[0].stop ? `stopped by itself after ${eN.gens[0].len} token${eN.gens[0].len === 1 ? '' : 's'}` : '… still writing at the limit', size: 14, font: 'sans', color: eN.gens[0].stop ? COL.cur : COL.bad }));
    const n = e0.stops.length, s0 = e0.stops.filter(Boolean).length, sN = eN.stops.filter(Boolean).length;
    const m0 = e0.markers.filter(Boolean).length, mN = eN.markers.filter(Boolean).length;
    const foot = s.text(hidden({ x: 480, y: 492, text: `over ${n} prompts: stopped by itself ${s0} → ${sN} times · wrote a role marker inside its reply ${m0} → ${mN} times`, size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));

    s.step('The book’s first example, as the companion repository’s chat template renders it for OLMo 2. The text ends where the assistant’s reply should begin. Two copies of the same 1-billion-parameter model will continue it.', t => {
      t.fadeIn([pbox, plines, plab, P0, P1, q]);
    });
    const firstLine = B0.lines[0] || '';
    s.step(`The <span class="c-t">base model</span> (greedy decoding) writes “${firstLine.replace(/</g, '&lt;')}” and keeps going. A question and its answer read like the start of a quiz, so it extends the pattern with more questions${e0.gens[0].stop ? `, and stops only after ${e0.gens[0].len} tokens of it` : ' until the 200-token limit stops it'}.`, t => {
      t.fadeOut(q[0], { dur: 0.2 }).fadeIn(B0.objs, { lag: 0.12, dur: 0.3 }).then(0.1).fadeIn(more0);
    });
    s.step(`After ${stepN} optimizer steps of instruction tuning on 3,000 conversations, the <span class="c-q">same model</span> answers “${(eN.gens[0].text || '').trim().slice(0, 60).replace(/</g, '&lt;')}” and then writes the end-of-sequence token. Generation stops there.`, t => {
      t.fadeOut(q[1], { dur: 0.2 }).fadeIn(B1.objs, { lag: 0.12, dur: 0.3 }).then(0.1).fadeIn(more1).indicate(B1.objs[B1.objs.length - 1]);
    });
    s.step(`On the whole pool of ${n} prompts the change is the same. The base model ended ${s0} of its replies by itself; after training, ${sN}. Nothing about the loss changed between the two: only the data and which tokens it is computed on.`, t => {
      t.fadeIn(foot);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: the chat template, line by line
  function sceneTemplate() {
    const VAR = { offset: COL.offset, 'loop.index0': COL.idx, message: COL.cur, add_generation_prompt: COL.gen, bos_token: C.GREY_B };
    const s = new Scene('#s-template', { code: { title: 'The book’s template (p. 34), comments removed', lang: 'py', vars: VAR, lines: [
      ['1', "{% if messages[0]['role'] == 'system' %}"],
      ['2', '  {% set offset = 1 %}'],
      ['3', '{% else %}'],
      ['4', '  {% set offset = 0 %}'],
      ['5', '{% endif %}'],
      ['6', '{{ bos_token }}'],
      ['7', '{% for message in messages %}'],
      ['8', "  {% if (message['role'] == 'user')"],
      ['', '        != (loop.index0 % 2 == offset) %}'],
      ['9', "    {{ raise_exception('… must alternate …') }}"],
      ['10', '  {% endif %}'],
      ['11', "  {{ '<|im_start|>' + message['role'] + '\\n'"],
      ['', "     + message['content'] | trim + '<|im_end|>\\n' }}"],
      ['12', '{% endfor %}'],
      ['13', '{% if add_generation_prompt %}'],
      ['14', "  {{ '<|im_start|>assistant\\n' }}"],
      ['15', '{% endif %}'],
    ] } });
    const msgs = [
      { role: 'system', content: 'You are a friendly chatbot who always responds in the style of a pirate' },
      { role: 'user', content: 'How many helicopters can a human eat in one sitting?' },
      { role: 'assistant', content: 'Oh just 6.' },
      { role: 'user', content: 'Are you sure about that?' },
    ];
    const roleCol = r => (r === 'assistant' ? COL.pi : r === 'user' ? C.WHITE : C.GREY_B);
    const cx = i => 20 + i * 232, cw = 216;
    const cards = msgs.map((m, i) => {
      const box = s.cell(hidden({ x: cx(i), y: 14, w: cw, h: 128, radius: 8, stroke: C.GREY_C, lineWidth: 1.3 }));
      const idx = s.text(hidden({ x: cx(i) + cw - 10, y: 32, text: 'loop.index0 = ' + i, size: 13, font: 'sans', color: COL.idx, align: 'right' }));
      const role = s.text(hidden({ x: cx(i) + 12, y: 32, text: m.role, size: 15, font: 'mono', color: roleCol(m.role), bold: true }));
      const body = wrap(m.content, 25).map((l, k) => s.text(hidden({ x: cx(i) + 12, y: 60 + k * 20, text: l, size: 14, font: 'sans', color: C.GREY_A })));
      return { box, idx, role, body, all: [box, idx, role, body] };
    });
    const head = s.text(hidden({ x: 20, y: 166, text: 'rendered text, the input to the tokenizer', size: 14, font: 'sans', color: C.GREY_B }));
    const frame = s.cell(hidden({ x: 16, y: 180, w: 928, h: 346, radius: 8, stroke: C.GREY_D, lineWidth: 1 }));
    const LY = k => 206 + k * 31;
    const blocks = msgs.map((m, i) => [
      segLine(s, 32, LY(2 * i), [{ s: '<|im_start|>', c: COL.special, chip: true }, { s: m.role, c: roleCol(m.role) }]),
      segLine(s, 32, LY(2 * i + 1), [{ s: m.content, c: m.role === 'assistant' ? COL.pi : C.WHITE }, { s: '<|im_end|>', c: COL.special, chip: true }]),
    ]);
    const genLine = segLine(s, 32, LY(8), [{ s: '<|im_start|>', c: COL.gen, chip: true }, { s: 'assistant', c: COL.gen }]);
    const cursor = s.custom((ctx, p) => {
      ctx.font = `15px ${FONT.mono}`; noLigCtx(ctx);
      const x = 32 + ctx.measureText(noLig('<|im_start|>assistant')).width + 10;     // just after the open header
      ctx.fillStyle = COL.gen; ctx.globalAlpha *= p.blink; ctx.fillRect(x, p.y - 9, 9, 18);
    }, { y: LY(8), blink: 1, opacity: 0 });
    const bos = s.text(hidden({ x: 930, y: 166, text: "bos_token = ''  (this model has none; OLMo 2’s is <|endoftext|>)", size: 13, font: 'sans', color: C.GREY_B, align: 'right' }));
    const err = s.text(hidden({ x: 480, y: LY(7) + 2, text: 'TemplateError: Conversation roles must alternate user/assistant/user/assistant/...', size: 15, font: 'mono', color: COL.bad, align: 'center' }));
    const errBox = s.cell(hidden({ x: 24, y: LY(6) - 18, w: 912, h: 98, radius: 6, stroke: COL.bad, fill: '#000000', fillOpacity: 1, lineWidth: 1.5 }));
    errBox.z = 3; err.z = 4;

    s.step('The input is a list of messages, each a role and some text. The template’s job is to turn it into one flat string the model can be trained on and asked to continue.', { hl: [], tok: [] }, t => {
      t.fadeIn(cards.map(c => [c.box, c.role, c.body])).fadeIn([head, frame]);
    });
    s.step('The first message is a system message, so <code>offset</code> is set to 1. The offset shifts the alternation check below so that it starts counting at the first user turn.', { hl: ['1', '2'], tok: ['offset'], watch: { offset: 1 }, trace: '' }, t => {
      t.indicate(cards[0].role).to(cards[0].box, { stroke: COL.cur }, { dur: 0.4 });
    });
    s.step('Then the beginning-of-sequence token. For a ChatML model it is often empty; the book’s rendered output (p. 35) starts directly with <code>&lt;|im_start|&gt;</code>.', { hl: ['6'], tok: ['bos_token'], watch: { offset: 1, bos_token: "''" } }, t => {
      t.to(cards[0].box, { stroke: C.GREY_C }, { dur: 0.3 }).fadeIn(bos);
    });
    msgs.forEach((m, i) => {
      const isUser = m.role === 'user', expect = (i % 2) === 1, bad = isUser !== expect;
      const cap = `<b>Message ${i}, ${m.role}.</b> The check asks two questions: is this a user message (${isUser ? 'yes' : 'no'}), and is index ${i} a user position once shifted by the offset (${i} % 2 == 1: ${expect ? 'yes' : 'no'}). The answers agree, so there is no error. The message is wrapped in <code>&lt;|im_start|&gt;${m.role}</code> … <code>&lt;|im_end|&gt;</code>.`;
      s.step(cap, { hl: ['7'], tok: ['message'], watch: { offset: 1, 'loop.index0': i, message: m.role }, trace: '' }, t => {
        t.fadeIn(cards[i].idx, { dur: 0.3 }).to(cards[i].box, { stroke: COL.cur }, { dur: 0.3 }).mark();
        t.hl(['8']).tok(['message', 'loop.index0', 'offset']);
        t.trace(`(${s.v('message', `'${m.role}'`)} == 'user') != (${s.v('loop.index0', i)} % 2 == ${s.v('offset', 1)})<br>= ${isUser ? 'True' : 'False'} != ${expect ? 'True' : 'False'} = <b>${bad ? 'True: error' : 'False: no error'}</b>`).mark();
        t.hl(['11']).tok(['message']);
        t.fadeIn(blocks[i], { lag: 0.25, dur: 0.4 }).then(0.2);
        t.to(cards[i].box, { stroke: C.GREY_C }, { dur: 0.3 });
      });
    });
    s.step('The loop is over. With <code>add_generation_prompt</code> set, the template adds an open assistant header with no content and no end marker. This is where the model starts writing; it stops when it writes <code>&lt;|im_end|&gt;</code> itself. For training, the flag is off and the assistant reply is part of the messages.', { hl: ['13', '14'], tok: ['add_generation_prompt'], watch: { add_generation_prompt: 'True' }, trace: '' }, t => {
      t.fadeIn(genLine).then(0.1).fadeIn(cursor, { dur: 0.2 }).pulse(cursor, { blink: 0 }, { dur: 0.6 });
    });
    s.step('Now break the rule: make message 3 an assistant message, so two assistant turns follow each other. At index 3 the check reads <i>is user</i> = no against <i>user position</i> = yes. They differ, and the template raises an error: the call returns no text at all, not even the turns that were fine.', { hl: ['8', '9'], tok: ['message', 'loop.index0', 'offset'], watch: { offset: 1, 'loop.index0': 3, message: 'assistant' },
      trace: `(${s.v('message', "'assistant'")} == 'user') != (${s.v('loop.index0', 3)} % 2 == ${s.v('offset', 1)})<br>= False != True = <b>True: raise_exception</b>` }, t => {
      t.to(cards[3].role, { opacity: 0 }, { dur: 0.2 }).then().set(cards[3].role, { text: 'assistant', color: COL.pi }).to(cards[3].role, { opacity: 1 }, { dur: 0.2 });
      t.to(cards[3].box, { stroke: COL.bad }, { dur: 0.3 }).to([blocks, genLine, cursor], { opacity: 0.12 }, { dur: 0.4 }).then(0.2).fadeIn(errBox, { dur: 0.3 }).fadeIn(err, { dur: 0.3 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: prompt masking, with the model's own probabilities
  function sceneMask() {
    const R = D.runs && D.runs['5e-6'];
    if (!R) throw new Error('no run data for lr 5e-6');
    const toks = R.probe.tokens, start = R.probe.reply_start, L = toks.length;
    const e0 = R.evals[0], eN = R.evals[R.evals.length - 1];
    const VAR = { prompt_ids: C.GREY_B, full_ids: C.GREY_A, labels: C.GREEN, logits: COL.pi, shift_logits: COL.pi, shift_labels: C.GREEN, loss: COL.pi };
    const s = new Scene('#s-mask', { code: { title: 'Prompt masking in the repository (condensed)', lang: 'py', vars: VAR, lines: [
      ['1', 'prompt_ids = apply_chat_template(messages[:-1],'],
      ['', '                add_generation_prompt=True)'],
      ['2', 'full_ids = apply_chat_template(messages)'],
      ['3', 'labels = ([-100] * len(prompt_ids)'],
      ['', '          + full_ids[len(prompt_ids):])'],
      ['4', 'logits = model(full_ids).logits'],
      ['5', 'shift_logits = logits[:, :-1]'],
      ['', 'shift_labels = labels[:, 1:]'],
      ['6', 'loss = cross_entropy(shift_logits, shift_labels,'],
      ['', '                     ignore_index=-100)'],
    ] } });
    // Lay tokens out in rows, breaking after a token that ends in a newline.
    const show = tk => tk.replace(/\n/g, '↵').replace(/^ /, '·');
    const cells = [], X0 = 40;
    let x = X0, row = 0;
    toks.forEach((tk, i) => {
      const w = Math.max(30, show(tk).length * 9.3 + 14);
      if (x + w > 930) { x = X0; row++; }
      cells.push({ x, w, row, tk, i });
      x += w + 6;
      if (tk.endsWith('\n')) { x = X0; row++; }
    });
    const RY = r => 64 + r * 96;
    const fills = cells.map(c => s.custom((ctx, p) => {
      const h = 34 * p.v; ctx.fillStyle = p.color; ctx.globalAlpha *= 0.55; ctx.fillRect(c.x, RY(c.row) + 34 - h, c.w, h);
    }, { v: 0, color: COL.base, opacity: 0 }));
    const frameBox = cells.map(c => s.cell(hidden({ x: c.x, y: RY(c.row), w: c.w, h: 34, radius: 4, stroke: C.GREY_B, lineWidth: 1.2 })));
    const word = cells.map(c => monoText(s, c.x + c.w / 2, RY(c.row) + 17, show(c.tk)));
    const box = frameBox;
    const lab = cells.map(c => s.text(hidden({ x: c.x + c.w / 2, y: RY(c.row) + 50, text: c.i < start ? '−100' : 'target', size: 13, font: 'sans', color: c.i < start ? COL.mask : C.GREEN, align: 'center' })));
    const prob = cells.map(c => s.text(hidden({ x: c.x + c.w / 2, y: RY(c.row) - 12, text: '', size: 13, font: 'sans', color: COL.base, align: 'center' })));
    const pBrace = s.custom((ctx, p) => {
      ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.5;
      const last = cells[start - 1], first = cells[0];
      ctx.beginPath(); ctx.moveTo(first.x - 10, RY(0)); ctx.lineTo(first.x - 18, RY(0)); ctx.lineTo(first.x - 18, RY(last.row) + 34); ctx.lineTo(first.x - 10, RY(last.row) + 34); ctx.stroke();
    }, { opacity: 0 });
    // Arrows: position t predicts token t+1 (drawn for the reply targets).
    const arrows = range(L - start).map(k => {
      const a = cells[start - 1 + k], b = cells[start + k], ax = a.x + a.w / 2, bx = b.x + b.w / 2;
      return s.custom(ctx => {
        ctx.strokeStyle = COL.pi; ctx.fillStyle = COL.pi; ctx.lineWidth = 1.6; ctx.beginPath();
        let tipY;
        if (a.row === b.row) {                 // an arc above the row
          const y = RY(a.row) - 3; tipY = y;
          ctx.moveTo(ax, y); ctx.quadraticCurveTo((ax + bx) / 2, y - 30, bx, y);
        } else {                               // down from the last prompt token, then into the first target
          const yb = RY(b.row) - 22; tipY = RY(b.row) - 3;
          ctx.moveTo(ax, RY(a.row) + 60); ctx.lineTo(ax, yb); ctx.lineTo(bx, yb); ctx.lineTo(bx, tipY);
        }
        ctx.stroke();
        ctx.beginPath(); ctx.moveTo(bx, tipY); ctx.lineTo(bx - 4.5, tipY - 8); ctx.lineTo(bx + 4.5, tipY - 8); ctx.closePath(); ctx.fill();
      }, { opacity: 0 });
    });
    const nll = ps => ps.reduce((a, p) => a - Math.log(p), 0) / ps.length;
    const reply0 = e0.probe.slice(start - 1), replyN = eN.probe.slice(start - 1);
    const l0 = nll(reply0), lN = nll(replyN), lpre = nll(e0.probe), lpreN = nll(eN.probe);
    const out1 = s.text(hidden({ x: 40, y: 470, text: '', size: 17, font: 'sans', color: COL.base }));
    const out2 = s.text(hidden({ x: 40, y: 502, text: '', size: 17, font: 'sans', color: COL.pi }));
    const eos = cells[L - 1];

    s.step(`The book’s example conversation in the format OLMo 2 is trained on: ${L} tokens. The role markers are not special tokens in this vocabulary; <code>&lt;|user|&gt;</code> is five ordinary pieces. · marks a leading space and ↵ a newline.`, { hl: [], tok: [] }, t => {
      t.fadeIn([box, word], { lag: 0.02 });
    });
    s.step(`Render the conversation without the reply, with the generation prompt: those are the first ${start} tokens, the <span style="color:#888">prompt</span>.`, { hl: ['1'], tok: ['prompt_ids'], watch: { 'len(prompt_ids)': start } }, t => {
      t.to(box.slice(0, start), { stroke: COL.mask }, { dur: 0.5, lag: 0.02 }).to(word.slice(0, start), { color: COL.mask }, { dur: 0.5, lag: 0.02 }).fadeIn(pBrace);
    });
    s.step(`Render the whole conversation. Because the prompt renders to a prefix of it, the reply is everything after position ${start - 1}: ${L - start} tokens, the end-of-sequence token included.`, { hl: ['2'], tok: ['full_ids'], watch: { 'len(prompt_ids)': start, 'len(full_ids)': L } }, t => {
      t.to(box.slice(start), { stroke: C.GREEN }, { dur: 0.5, lag: 0.04 });
    });
    s.step('The labels are a copy of the tokens with every prompt position replaced by −100. The loss function skips any target equal to −100. Nothing else about the data changes.', { hl: ['3'], tok: ['labels', 'prompt_ids', 'full_ids'] }, t => {
      t.fadeIn(lab, { lag: 0.02 });
    });
    s.step('As in pretraining, the output at each position is a prediction of the next token. So the first target, “The”, is predicted from the position of the last prompt token, and the last target, the end-of-sequence token, from the position of “.”.', { hl: ['4', '5'], tok: ['logits', 'shift_logits', 'shift_labels', 'labels'] }, t => {
      t.fadeIn(arrows, { lag: 0.1, dur: 0.3 });
    });
    s.step(`The <span class="c-t">base model’s</span> probability for each target, measured: it gives “The” only ${f3(reply0[0])}, because a base model would rather write “Answer:”. The loss is the average of −log <i>p</i> over the ${L - start} targets: <b>${f3(l0)}</b>.`, { hl: ['6'], tok: ['loss', 'shift_logits', 'shift_labels'], watch: { loss: f3(l0) }, trace: `${s.v('loss')} = mean(−log p) over ${L - start} targets = ${s.v('loss', f3(l0))}` }, t => {
      t.fadeOut(arrows, { dur: 0.3 });
      range(L - start).forEach(k => { const i = start + k; t.set(prob[i], { text: f2(reply0[k]), color: COL.base }).set(fills[i], { v: reply0[k], color: COL.base }); });
      t.fadeIn(prob.slice(start), { lag: 0.05 }).fadeIn(fills.slice(start), { lag: 0.05 }).then(0.1);
      t.set(out1, { text: `base model:   loss on the reply = ${f3(l0)}` }).fadeIn(out1);
    });
    s.step(`The <span class="c-q">same targets</span> after ${eN.step} steps of training (lr 5×10<sup>−6</sup>): “The” goes from ${f3(reply0[0])} to ${f3(replyN[0])}, “.” from ${f3(reply0[reply0.length - 2])} to ${f3(replyN[replyN.length - 2])}, and the end-of-sequence token from ${f3(reply0[reply0.length - 1])} to ${f3(replyN[replyN.length - 1])}. Loss on the reply: <b>${f3(lN)}</b>, from ${f3(l0)}.`, { hl: ['6'], tok: ['loss'], watch: { loss: f3(lN) }, trace: `${s.v('loss')} = ${s.v('loss', f3(lN))}` }, t => {
      range(L - start).forEach(k => { const i = start + k; t.to(fills[i], { v: replyN[k], color: COL.pi }, { dur: 0.9 }).set(prob[i], { text: f2(replyN[k]), color: COL.pi }, { delay: 0.45 }); });
      t.then(0.1).set(out2, { text: `after training:   loss on the reply = ${f3(lN)}` }).fadeIn(out2);
    });
    s.step(`Delete the −100s and this is the pretraining loss: the same function, now over all ${L - 1} targets, prompt included. For the base model it is ${f3(lpre)}; after training, ${f3(lpreN)}${lpreN > lpre ? ': the reply became more likely and the prompt, which is never a target, less likely' : ''}. Instruction tuning differs from pretraining in its data and its mask, not its loss.`, { hl: ['3', '6'], tok: ['labels', 'loss'], watch: {}, trace: '' }, t => {
      range(start).forEach(i => { if (i > 0) t.set(prob[i], { text: f2(eN.probe[i - 1]), color: COL.mask }).set(fills[i], { v: eN.probe[i - 1], color: COL.mask }); });
      t.fadeOut(lab.slice(0, start), { dur: 0.3 }).fadeIn(prob.slice(1, start), { lag: 0.03 }).fadeIn(fills.slice(1, start), { lag: 0.03 });
      t.to(box.slice(0, start), { stroke: C.GREY_B }, { dur: 0.5 }).to(word.slice(0, start), { color: C.WHITE }, { dur: 0.5 });
      t.fadeOut([out1, out2], { dur: 0.2 }).then().set(out1, { text: `pretraining loss, all ${L - 1} targets:  base ${f3(lpre)}   ·   after training ${f3(lpreN)}`, color: C.GREY_A }).fadeIn(out1);
    });
    void eos;
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: multi-turn masking
  function sceneMultiturn() {
    const T = D.toy, M = D.tokens;
    if (!T || !M) throw new Error('no toy or token data');
    const s = new Scene('#s-multiturn', { height: 520 });
    const N = T.ends[T.ends.length - 1], X0 = 60, U = 820 / N, X = k => X0 + k * U;
    const starts = [0].concat(T.ends.slice(0, -1));
    const spans = T.assistant_spans;
    const nameOf = (r, i) => (r === 'assistant' ? (i === 2 ? 'reply 1' : 'reply 2') : r);
    // One strip: per message a segment; colour per token range given by fn(k) -> colour or null (not in the example).
    function strip(y, upto, colourOf) {
      return s.custom((ctx, p) => {
        for (let k = 0; k < upto; k++) {
          const c = colourOf(k); if (!c) continue;
          ctx.fillStyle = c; ctx.globalAlpha = p.opacity * (c === COL.pi ? 0.85 : 0.5); ctx.fillRect(X(k) + 0.5, y, U - 1, 26);
        }
        ctx.globalAlpha = p.opacity; ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1;
        starts.forEach((a, i) => { if (a < upto) { ctx.strokeRect(X(a), y, (Math.min(T.ends[i], upto) - a) * U, 26); } });
      }, { opacity: 0 });
    }
    const inSpan = (k, which) => spans.some(([a, b], j) => (which == null || which === j) && k >= a && k < b);
    const conv = strip(70, N, k => (inSpan(k) ? C.GREY_A : C.GREY_D));
    const names = T.roles.map((r, i) => s.text(hidden({ x: (X(starts[i]) + X(T.ends[i])) / 2, y: 54, text: nameOf(r, i), size: 14, font: 'sans', color: r === 'assistant' ? C.GREY_A : C.GREY_B, align: 'center' })));
    const lab = (y, text, col = C.GREY_A) => s.text(hidden({ x: X0, y, text, size: 15, font: 'sans', color: col }));
    const right = (y, text) => s.text(hidden({ x: X(N), y, text, size: 14, font: 'sans', color: C.GREY_B, align: 'right' }));
    const head0 = lab(28, `the conversation: ${N} tokens (ChatML, toy word-level tokenizer)`, C.GREY_B);
    const allA = strip(190, N, k => (inSpan(k) ? COL.pi : COL.mask));
    const allLab = lab(172, '(2) mask user turns only: one example, every reply in the loss');
    const nAll = spans.reduce((a, [p, q]) => a + q - p, 0);
    const allR = right(230, `${N} tokens · ${nAll} in the loss`);
    const ex1 = strip(300, spans[0][1], k => (inSpan(k, 0) ? COL.pi : COL.mask));
    const ex2 = strip(360, N, k => (inSpan(k, 1) ? COL.pi : COL.mask));
    const foLab = lab(282, '(1) final turn only, unrolled: one example per reply');
    const r1 = s.text(hidden({ x: X(spans[0][1]) + 12, y: 313, text: `${spans[0][1]} tokens · ${spans[0][1] - spans[0][0]} in the loss`, size: 14, font: 'sans', color: C.GREY_B }));
    const r2 = right(400, `${N} tokens · ${spans[1][1] - spans[1][0]} in the loss`);
    const cut = s.text(hidden({ x: X(spans[0][1]) + 12, y: 333, text: 'later turns cut off', size: 13, font: 'sans', color: COL.mask }));
    const mr = M.multi_rows;
    const meas = s.text(hidden({ x: 480, y: 450, text: `no_robots: ${num(M.multi_turn_rows)} of ${num(M.rows)} conversations have more than one reply.`, size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));
    const meas2 = [s.text(hidden({ x: 480, y: 478, text: `In those, final-turn-only trains on ${num(mr.final)} reply tokens; all replies, ${num(mr.all_assistant)} (${(mr.all_assistant / mr.final).toFixed(1)}×).`, size: 16, font: 'sans', color: C.GREY_A, align: 'center' })),
      s.text(hidden({ x: 480, y: 504, text: `Unrolling turns the ${num(M.rows)} rows into ${num(M.unrolled_examples)} examples.`, size: 16, font: 'sans', color: C.GREY_A, align: 'center' }))];

    s.step(`The book’s two-turn pirate conversation with a second reply added: system, user, reply, user, reply. In grey, the tokens of the two assistant replies; the dark parts are everything else, the role headers included.`, t => {
      t.fadeIn([conv, names, head0]);
    });
    s.step(`Choice (2), <b>mask user turns only</b>. One training example; <span class="c-q">both replies</span> are in the loss, everything else is masked. ${nAll} of ${N} tokens are trained on.`, t => {
      t.fadeIn([allLab, allA]).then(0.1).fadeIn(allR);
    });
    s.step(`Choice (1), <b>final turn only</b>, unrolled. Example 1 stops after the first reply and trains on it alone. Example 2 is the whole conversation and trains on the second reply; the first reply is now context, masked like a prompt.`, t => {
      t.fadeIn([foLab, ex1]).then(0.1).fadeIn([r1, cut]).then(0.3).fadeIn(ex2).then(0.1).fadeIn(r2);
    });
    s.step(`The two choices train on the same replies here, ${nAll} tokens either way, but (1) costs two forward passes over the shared beginning and conditions each reply only on what came before it. Without unrolling, (1) never trains on the first reply at all. The repository’s script does that: it masks all but the final reply and does not unroll.`, t => {
      t.indicate([r1, r2]);
    });
    s.step('Measured on the repository’s dataset with the OLMo-2 tokenizer. Multi-turn rows are few, but in them the choice decides how much of the reply text is trained on.', t => {
      t.fadeIn([meas, meas2], { lag: 0.3 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: a pretraining batch and an SFT batch
  function sceneBatch() {
    const M = D.tokens;
    if (!M || !M.sample16) throw new Error('no token data');
    const s = new Scene('#s-batch', { height: 540 });
    const B = M.batch256, rows = M.sample16.slice(0, 8);
    const g = Companion.rng(404);
    const LX = 40, RX = 510, W = 420, RH = 22, RP = 32, Y0 = 120;
    // Pretraining: 8 rows of 4,096, documents of random length run on across rows.
    const docs = [];                         // [row, from, to, doc number], drawn once from a seeded generator
    { let doc = 0, left = 0;
      for (let r = 0; r < 8; r++) for (let x = 0; x < 4096;) {
        if (left <= 0) { left = Math.round(300 + 2600 * g.u() * g.u()); doc++; }
        const take = Math.min(left, 4096 - x); docs.push([r, x, x + take, doc]); x += take; left -= take;
      } }
    const pre = s.custom(ctx => {
      for (const [r, a, b, doc] of docs) {
        ctx.fillStyle = doc % 2 ? COL.pi : C.BLUE_E; ctx.globalAlpha *= doc % 2 ? 0.8 : 0.95;
        ctx.fillRect(LX + a / 4096 * W, Y0 + r * RP, (b - a) / 4096 * W - 1, RH);
        ctx.globalAlpha /= doc % 2 ? 0.8 : 0.95;
      }
    }, { opacity: 0 });
    const maxLen = Math.max(...rows.map(r => r[0]));
    const scale = W / maxLen;
    const sft = s.custom((ctx, p) => {
      rows.forEach(([tot, fin], r) => {
        const y = Y0 + r * RP, k = p.pack;                                   // pack: 0 = padded rows, 1 = packed into one row
        const cum = rows.slice(0, r).reduce((a, q) => a + q[0], 0);
        const sx = RX + (1 - k) * 0 + k * (cum / 4096 * W), sy = y * (1 - k) + Y0 * k, sc = scale * (1 - k) + (W / 4096) * k;
        ctx.globalAlpha = p.opacity * 0.55; ctx.fillStyle = COL.mask; ctx.fillRect(sx, sy, (tot - fin) * sc, RH);
        ctx.globalAlpha = p.opacity * 0.85; ctx.fillStyle = COL.pi; ctx.fillRect(sx + (tot - fin) * sc, sy, fin * sc - 1, RH);
        if (p.pad > 0 && k < 0.02) {                                         // padding to the longest row
          ctx.globalAlpha = p.opacity * p.pad; ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1;
          ctx.strokeRect(sx + tot * sc, sy + 0.5, (maxLen - tot) * sc, RH - 1);
          ctx.fillStyle = '#1a1a1a'; ctx.fillRect(sx + tot * sc + 1, sy + 1, (maxLen - tot) * sc - 2, RH - 2);
        }
      });
      if (k_frame(p)) { ctx.globalAlpha = p.opacity * p.pack; ctx.strokeStyle = C.GREY_B; ctx.strokeRect(RX, Y0, W, RH); }
    }, { opacity: 0, pad: 0, pack: 0 });
    function k_frame(p) { return p.pack > 0.95; }
    const t1 = s.text(hidden({ x: LX, y: 70, text: 'pretraining batch (8 of 1,024 rows)', size: 16, font: 'sans', color: C.GREY_A, bold: true }));
    const t1b = s.text(hidden({ x: LX, y: 94, text: 'documents packed end to end, cut at the row edge', size: 13, font: 'sans', color: C.GREY_B }));
    const t2 = s.text(hidden({ x: RX, y: 70, text: 'SFT batch (8 of 256 conversations)', size: 16, font: 'sans', color: C.GREY_A, bold: true }));
    const t2b = s.text(hidden({ x: RX, y: 94, text: 'one conversation per row: prompt, then reply', size: 13, font: 'sans', color: C.GREY_B }));
    const axis = (x, txt) => s.text(hidden({ x, y: Y0 + 8 * RP + 6, text: txt, size: 13, font: 'sans', color: C.GREY_B, align: 'right' }));
    const a1 = axis(LX + W, '4,096 tokens per row');
    const a2 = axis(RX + W, `${num(maxLen)} tokens (the longest of the 8)`);
    const fmt = v => (v >= 1e6 ? (v / 1e6).toFixed(2) + ' M' : num(v));
    const n1 = s.text(hidden({ x: LX, y: 420, text: `${fmt(B.pretrain_batch_tokens_olmo2_7b)} tokens per batch, all in the loss`, size: 17, font: 'sans', color: COL.pi }));
    const n2 = s.text(hidden({ x: RX, y: 420, text: `${num(B.tokens_in_loss_mean)} reply tokens per batch of 256`, size: 17, font: 'sans', color: COL.pi }));
    const pad8 = 1 - rows.reduce((a, r) => a + r[0], 0) / (8 * maxLen);
    const n3 = s.text(hidden({ x: RX, y: 450, text: `padding: ${pct(pad8)} of these 8 rows; ${pct(B.padding_share_whole_batch)} of a 256-row batch`, size: 15, font: 'sans', color: C.GREY_B }));
    const n4 = s.text(hidden({ x: RX, y: 450, text: `packed: these 8 fit one row; 256 fill ${B.packed_rows_4096_mean.toFixed(1)} rows (${B.packed_rows_4096_min}–${B.packed_rows_4096_max})`, size: 15, font: 'sans', color: C.GREY_B }));
    const ratio = s.text(hidden({ x: 480, y: 500, text: `${Math.round(B.pretrain_batch_tokens_olmo2_7b / B.tokens_in_loss_mean)}× fewer tokens in the loss per optimizer step`, size: 18, font: 'sans', color: C.GREY_A, align: 'center' }));

    s.step('Two batches side by side. Left, pretraining: every row is filled to the context length with documents laid end to end. Right, instruction tuning: one conversation per row, its prompt in grey and its reply in blue. Rows are real no_robots conversations measured with the OLMo-2 tokenizer.', t => {
      t.fadeIn([pre, t1, t1b, a1]).fadeIn([sft, t2, t2b, a2]);
    });
    s.step(`OLMo 2 7B pretrains on 1,024 rows of 4,096 tokens per step (p. 37): ${fmt(B.pretrain_batch_tokens_olmo2_7b)} tokens, and every one of them is a target.`, t => {
      t.fadeIn(n1);
    });
    s.step(`Rows of different length are padded to the longest before they can be stacked into one tensor. Padding is computation spent on nothing: ${pct(pad8)} of the slots in these eight rows. Measured over 200 random batches of 256 padded as one block it is ${pct(B.padding_share_whole_batch)}; in micro-batches of 4, as the repository does, ${pct(B.padding_share_microbatch4)}.`, t => {
      t.to(sft, { pad: 1 }, { dur: 0.8 }).then(0.1).fadeIn(n3);
    });
    s.step(`OLMo 2’s SFT batch is 256 conversations (p. 37). On no_robots that is ${num(B.tokens_in_loss_mean)} reply tokens on average (standard deviation ${num(B.tokens_in_loss_sd)} over 200 random batches), against ${fmt(B.pretrain_batch_tokens_olmo2_7b)}: about ${Math.round(B.pretrain_batch_tokens_olmo2_7b / B.tokens_in_loss_mean)} times fewer targets per step.`, t => {
      t.fadeIn(n2).then(0.2).fadeIn(ratio);
    });
    s.step(`<b>Packing</b> removes the padding: conversations are laid end to end like pretraining documents, but never cut, and kept from attending to each other. These eight fit in one row of 4,096. A batch of 256 fills ${B.packed_rows_4096_mean.toFixed(1)} rows on average, so a data-parallel job of 256 rows would now run on about ${Math.round(256 / B.packed_rows_4096_mean)} times as many conversations.`, t => {
      t.fadeOut([n3, t2b, a2], { dur: 0.2 }).to(sft, { pad: 0 }, { dur: 0.3 }).then()
        .set(t2b, { text: 'packed end to end: prompts grey, replies blue' })
        .set(a2, { text: '4,096 tokens per row (8 conversations packed)' })
        .to(sft, { pack: 1 }, { dur: 1.2 }).fadeIn([t2b, a2], { dur: 0.3 }).then(0.1).fadeIn(n4);
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch04]', fn.name, e); } };
  
  function sceneEosstop() {
    const s = new Scene('#s-eosstop');
    const hdr = s.text({ x: 480, y: 46, text: 'Loss Masking on Special Turn Delimiters (<|eot_id|>)', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: 'Prompt Header', sub: 'mask = 0 (ignored)', col: C.GREY_B },
      { title: 'Assistant Body', sub: 'mask = 1 (trained)', col: C.BLUE },
      { title: '<|eot_id|> Token', sub: 'mask = 1 (critical)', col: C.GREEN }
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
    s.step('Every chat template ends an assistant turn with an explicit end-of-turn token such as <|eot_id|> or <|im_end|>.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: 'Turn structure: [user prompt: mask=0] → [assistant tokens: mask=1] → [<|eot_id|>: mask=1]' }).fadeIn(readout);
    });
    s.step('Prompt tokens carry mask = 0 so the model does not waste capacity memorizing user phrasings or system headers.', t => {
      t.indicate(boxes[0], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Prompt loss = 0: cross-entropy averages strictly over assistant completion tokens' });
    });
    s.step('If <|eot_id|> is accidentally masked out (mask = 0), the model never receives gradient signal to terminate its answer.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: "Buggy mask=0 on EOS: generation rambles into hallucinated 'User:' follow-up turns" });
    });
    s.step('Keeping mask = 1 on every assistant <|eot_id|> teaches crisp turn boundaries across both single-turn and multi-turn transcripts.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Correct mask=1 on EOS: clean stopping probability >99.8% at turn boundary' });
    });
    s.done();
  }


  function sceneLrschedule() {
    const s = new Scene('#s-lrschedule');
    const hdr = s.text({ x: 480, y: 46, text: 'SFT Hyperparameter Regime: Small Peak LR + Short Epoch Budget', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: 'Warmup (3-5%)', sub: 'Stabilizes Adam moments', col: C.TEAL },
      { title: 'Epoch 1 to 2', sub: 'Format & skill transfer', col: C.GREEN },
      { title: 'Epoch 4+ Overfit', sub: 'Entropy collapse', col: C.RED }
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
    s.step('Instruction fine-tuning starts from a converged pretrained checkpoint, so peak learning rates sit 5-10× lower than pretraining.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: 'Typical SFT peak LR: 1e-5 to 2e-5 with 3% linear warmup and cosine/linear decay to 0' }).fadeIn(readout);
    });
    s.step('During epochs 1 and 2, validation loss and downstream chat/reasoning scores improve together as instruction syntax locks in.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Epoch 2 checkpoint: lowest held-out perplexity + diverse sampling entropy preserved' });
    });
    s.step('Training past 3-4 epochs memorizes exact phrasing, collapsing output entropy and starving downstream RL of exploration diversity.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Epoch 5 overfit: training loss drops further, but Pass@16 diversity falls sharply' });
    });
    s.step('Good SFT leaves headroom for RLHF: calibrated token probabilities matter more than squeezing the last 0.05 nats of train loss.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Design rule: stop SFT at 1-2 epochs so π_SFT remains well-calibrated as π_ref' });
    });
    s.done();
  }


  function sceneMixbalance() {
    const s = new Scene('#s-mixbalance');
    const hdr = s.text({ x: 480, y: 46, text: 'SFT Mixture Composition & Decontamination Pipeline', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: 'General & Writing', sub: '~45% open instruction', col: C.BLUE },
      { title: 'Math & Code', sub: '~40% verified traces', col: C.GOLD },
      { title: 'Safety & Tools', sub: '~15% contrast + JSON', col: C.TEAL }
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
    s.step('Dataset quality and domain balance in SFT outweigh raw row count: 100k curated diverse examples beat 2M repetitive scrapes.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: 'Quality over volume: deduplicated, length-balanced prompts prevent mode collapse' }).fadeIn(readout);
    });
    s.step('General chat and writing demonstrations establish conversational tone, multi-turn coherence, and formatting flexibility.', t => {
      t.indicate(boxes[0], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Conversational slice (~45%): diverse user intents, multi-turn follow-ups, role adherence' });
    });
    s.step('Verified math and code traces seed step-by-step reasoning chains that downstream RLVR and PPO can reinforce.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Reasoning slice (~40%): executable code + verified math solutions seed Pass@k support' });
    });
    s.step('Tool-use schemas, refusal contrast pairs, and strict n-gram benchmark decontamination complete a production SFT mix.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Safety & tool slice (~15%): paired benign/harmful prompts prevent false refusals' });
    });
    s.done();
  }


  [sceneContinue, sceneTemplate, sceneMask, sceneMultiturn, sceneBatch, sceneEosstop, sceneLrschedule, sceneMixbalance].forEach(run);
})();
