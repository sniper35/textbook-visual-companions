/* Xiao & Zhu, Foundations of LLMs, Chapter 4 Sections 4.1-4.3 (alignment: SFT and RLHF) — scenes.
 * Interactive and measured figures are in ch04a-widgets.js; measured numbers in window.CH04A (ch04a-data.js). */
(function () {
  'use strict';
  const { Scene, C, drawRich, arrowTo } = Companion;
  const D = window.CH04A || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const sgn = v => (v < -0.0049 ? '−' : '');
  const f2 = v => sgn(v) + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.00049 ? '−' : '') + Math.abs(v).toFixed(3);
  const s2 = v => (v > 0.0049 ? '+' : '') + f2(v);

  // The book-wide colour key.
  const COL = { x: C.BLUE, y: C.GREEN, th: C.TEAL, ref: C.MAROON_A, h: C.PURPLE_A, rw: C.GOLD, loss: C.RED, cur: C.YELLOW, kv: C.ORANGE };

  const box = (s, x, y, w, h, text, color, o = {}) => s.cell(hidden(Object.assign({ x, y, w, h, radius: 8, stroke: color, text, textColor: color, font: 'sans', textSize: 16, fill: color, fillOpacity: 0.08 }, o)));
  const txt = (s, x, y, text, o = {}) => s.text(hidden(Object.assign({ x, y, text, size: 15, font: 'sans', color: C.GREY_A }, o)));
  const arr = (s, x1, y1, x2, y2, color = C.GREY_B, o = {}) => s.arrow(hidden(Object.assign({ x1, y1, x2, y2, color, width: 2, headSize: 8 }, o)));
  const ln = (s, x1, y1, x2, y2, color = C.GREY_C, o = {}) => s.line(hidden(Object.assign({ x1, y1, x2, y2, color, width: 1.5 }, o)));
  // A horizontal bar from a zero line at x0; v in data units, k px per unit; label at the end.
  const hbar = (s, o) => s.custom((ctx, p) => {
    const w = p.v * o.k;
    ctx.globalAlpha *= 0.85; ctx.fillStyle = p.color; ctx.fillRect(Math.min(o.x0, o.x0 + w), o.y - o.h / 2, Math.abs(w), o.h); ctx.globalAlpha /= 0.85;
    if (o.label) drawRich(ctx, o.label(p.v), o.x0 + w + (w >= 0 ? 8 : -8), o.y, { size: 15, font: 'sans', color: p.color, align: w >= 0 ? 'left' : 'right' });
  }, { v: o.v || 0, opacity: 0, color: o.color || COL.rw });
  // A vertical bar growing up from y0.
  const vbar = (s, o) => s.custom((ctx, p) => {
    const h = p.v * o.k;
    ctx.globalAlpha *= p.fill; ctx.fillStyle = p.color; ctx.fillRect(o.x, o.y0 - h, o.w, h); ctx.globalAlpha /= p.fill;
    ctx.strokeStyle = p.color; ctx.lineWidth = 1.5; ctx.strokeRect(o.x, o.y0 - h, o.w, h);
    if (o.label) drawRich(ctx, o.label(p.v), o.x + o.w / 2, o.y0 - h - 14, { size: 15, font: 'sans', color: p.color, align: 'center' });
  }, { v: o.v || 0, opacity: 0, color: o.color || COL.th, fill: o.fill ?? 0.45 });

  // ------------------------------------------------------------------ scene 1: Fig. 4.1
  function scenePipeline() {
    const s = new Scene('#s-pipeline', { height: 480 });
    const bandP = s.cell(hidden({ x: 30, y: 30, w: 230, h: 300, radius: 10, fill: COL.x, fillOpacity: 0.1, stroke: COL.x, strokeOpacity: 0.3 }));
    const bandA = s.cell(hidden({ x: 270, y: 30, w: 660, h: 300, radius: 10, fill: COL.rw, fillOpacity: 0.07, stroke: COL.rw, strokeOpacity: 0.3 }));
    const headP = txt(s, 145, 55, 'Pre-training stage', { align: 'center', color: COL.x, size: 17 });
    const headA = txt(s, 600, 55, 'Alignment stage', { align: 'center', color: COL.rw, size: 17 });
    const B = [
      box(s, 50, 120, 190, 64, 'Pre-training', C.GREY_A),
      box(s, 290, 120, 190, 64, 'Instruction alignment', COL.th),
      box(s, 510, 120, 190, 64, 'Preference alignment', COL.th),
      box(s, 760, 120, 150, 64, 'Prompting', C.GREY_A),
    ];
    const sub = [txt(s, 385, 172, 'e.g. SFT', { align: 'center', size: 13, color: C.GREY_B }), txt(s, 605, 172, 'e.g. RLHF', { align: 'center', size: 13, color: C.GREY_B })];
    const ar = [arr(s, 242, 152, 288, 152), arr(s, 482, 152, 508, 152), arr(s, 702, 152, 758, 152)];
    const dash = ln(s, 730, 90, 730, 320, C.GREY_C, { dash: [4, 5] });
    const cards = [
      ['raw text, trillions of tokens', 'next-token prediction'],
      ['(x, y) pairs, thousands+', 'loss on y only'],
      ['comparisons y_{a} ≻ y_{b}', 'reward model, then RL'],
      ['a prompt', 'no weights change'],
    ].map((c, i) => { const cx = [145, 385, 605, 835][i]; return [txt(s, cx, 222, c[0], { align: 'center', size: 14 }), txt(s, cx, 248, c[1], { align: 'center', size: 14, color: C.GREY_B })]; });
    const brace1 = txt(s, 380, 300, '— training and fine-tuning —', { align: 'center', size: 14, color: C.GREY_B });
    const brace2 = txt(s, 835, 300, '— inference —', { align: 'center', size: 14, color: C.GREY_B });
    const pr = txt(s, 40, 385, 'Summarize this text in three sentences.  Daylight Savings Time (DST) ... was started in Germany in 1916 ...', { color: COL.x, size: 15 });
    const out = txt(s, 40, 425, '', { color: C.GREY_B, size: 15 });
    const tag = txt(s, 40, 458, '', { size: 14, color: C.GREY_C });
    const thisPage = txt(s, 495, 98, 'this page', { align: 'center', color: COL.cur, size: 15 });

    s.step('Fig. 4.1. An LLM is built in two stages. <b>Pre-training</b> on raw text comes first; <b>alignment</b> follows, in up to three steps: instruction alignment, preference alignment, and prompting. The first two change the weights; prompting happens at inference.', t => {
      t.fadeIn([bandP, bandA, headP, headA]).fadeIn(B, { lag: 0.12 }).fadeIn([ar, sub, dash], { lag: 0.05 }).fadeIn(cards.flat(), { lag: 0.04 }).fadeIn([brace1, brace2]);
    });
    s.step('Pre-training teaches the model to continue text. Given the book’s summarisation request, a pre-trained model may simply keep writing the article: in its training data, that is what usually follows such a passage.', t => {
      t.indicate(B[0]).set(out, { text: '→ pre-trained model:  “... It was adopted by Britain the same year, and in the United States ...”', color: C.GREY_B }).fadeIn([pr, out]);
      t.set(tag, { text: 'continues the article instead of summarising it', color: COL.loss }).fadeIn(tag);
    });
    s.step('<b>Instruction alignment</b> fine-tunes on pairs of an instruction with input <span class="c-x"><b>x</b></span> and a written response <span class="c-y"><b>y</b></span>. After it, the same prompt gets a summary. This is supervised fine-tuning, Section 4.2.', t => {
      t.indicate(B[1]).to(out, { opacity: 0 }, { dur: 0.25 }).to(tag, { opacity: 0 }, { dur: 0.25 }).then();
      t.set(out, { text: '→ after SFT:  “DST moves clocks forward an hour in summer. Germany began it in 1916. ...”', color: COL.y }).fadeIn(out);
      t.set(tag, { text: 'learned from written examples of the behaviour', color: C.GREY_C }).fadeIn(tag);
    });
    s.step('<b>Preference alignment</b> uses judgements instead of answers. People compare two outputs of the model; a <span class="c-rw">reward model</span> learns to predict their choice; reinforcement learning then trains the LLM to earn high reward. This is RLHF, Section 4.3.', t => {
      t.indicate(B[2]).to([out, tag], { opacity: 0 }, { dur: 0.25 }).then();
      t.set(out, { text: '→ two summaries y_{1}, y_{2};  an annotator says  y_{1} ≻ y_{2}', color: COL.rw }).fadeIn(out);
      t.set(tag, { text: 'easier to judge than to write: tone, safety, what counts as helpful', color: C.GREY_C }).fadeIn(tag);
    });
    s.step('<b>Prompting</b> aligns at inference: an instruction, examples or a system message change behaviour without changing a weight. Rescoring several outputs with a reward model also works at this stage. Chapter 3 covered prompting.', t => {
      t.indicate(B[3]).to([out, tag], { opacity: 0 }, { dur: 0.25 });
    });
    s.step('The rest of this chapter is about the two fine-tuning steps, which are used together and in this order: SFT first, then RLHF. This page covers both; the next covers improvements to the second.', t => {
      t.fadeOut(pr, { dur: 0.3 }).to([B[1], B[2]], { lineWidth: 3 }, { dur: 0.4 }).fadeIn(thisPage).indicate([B[1], B[2]], { color: COL.cur });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: Fig. 4.2, SFT loss with code
  function sceneSft() {
    const VAR = { x: COL.x, y: COL.y, labels: C.GREY_A, targets: C.GREY_A, logits: COL.th, loss: COL.loss, IGNORE: COL.loss };
    const s = new Scene('#s-sft', { code: { title: 'SFT loss (PyTorch shapes)', lang: 'py', vars: VAR, lines: [
      ['1', 'input_ids = x + y'],
      ['2', 'labels = [IGNORE] * len(x) + y'],
      ['3', 'logits = model(input_ids)'],
      ['4', 'logits, targets = logits[:-1], labels[1:]'],
      ['5', 'loss = cross_entropy(logits, targets,'],
      ['', '        ignore_index=IGNORE)'],
    ] } });
    const toks = ['⟨s⟩', 'Translate', 'to French:', 'cat', 'chat', '⟨eos⟩'], nx = 4;
    const p = [0.02, 0.10, 0.05, 0.40, 0.70];                    // Pr of the true next token at positions 0..4 (my numbers)
    const nll = p.map(v => -Math.log(v));
    const X = i => 60 + i * 140, W = 124;
    const tokC = toks.map((tk, i) => s.cell(hidden({ x: X(i), y: 380, w: W, h: 44, radius: 6, text: tk, font: 'sans', textSize: 16, stroke: i < nx ? COL.x : COL.y, textColor: i < nx ? COL.x : COL.y, fill: i < nx ? COL.x : COL.y, fillOpacity: 0.1 })));
    const sub = toks.map((_, i) => txt(s, X(i) + W / 2, 437, i < nx ? `x_{${i}}` : `y_{${i - nx + 1}}`, { align: 'center', font: 'math', size: 16, color: i < nx ? COL.x : COL.y }));
    const labC = toks.map((tk, i) => s.cell(hidden({ x: X(i), y: 466, w: W, h: 38, radius: 6, text: i < nx ? '−100' : tk, font: 'sans', textSize: 15, stroke: i < nx ? COL.loss : C.GREY_B, textColor: i < nx ? COL.loss : C.GREY_A, dash: i < nx ? [4, 4] : null })));
    const labTag = txt(s, 52, 485, 'labels', { align: 'right', size: 14, color: C.GREY_B });
    const model = s.cell(hidden({ x: 50, y: 286, w: 838, h: 54, radius: 8, stroke: COL.th, fill: COL.th, fillOpacity: 0.08, text: 'LLM, causal: position i reads tokens 0 .. i only', textColor: COL.th, font: 'sans', textSize: 16 }));
    const up = range(5).map(i => arr(s, X(i) + W / 2, 376, X(i) + W / 2, 344, COL.th));
    const up2 = range(5).map(i => arr(s, X(i) + W / 2, 284, X(i) + W / 2, 250, COL.th));
    const pred = range(5).map(i => s.cell(hidden({ x: X(i) + 20, y: 200, w: W - 40, h: 44, radius: 6, stroke: COL.th, textColor: COL.th, text: p[i].toFixed(2), font: 'sans', textSize: 17 })));
    const predLab = range(5).map(i => txt(s, X(i) + W / 2, 186, `Pr(${toks[i + 1]})`, { align: 'center', size: 14, color: COL.th }));
    const shift = range(5).map(i => s.line(hidden({ x1: X(i) + W - 4, y1: 246, x2: X(i + 1) + 18, y2: 466, color: C.GREY_C, width: 1.5, dash: [4, 4], progress: 0 })));
    const lossC = range(5).map(i => s.cell(hidden({ x: X(i) + 20, y: 112, w: W - 40, h: 44, radius: 6, stroke: i < nx - 1 ? C.GREY_D : COL.loss, textColor: i < nx - 1 ? C.GREY_C : COL.loss, text: i < nx - 1 ? 'skipped' : nll[i].toFixed(2), font: 'sans', textSize: i < nx - 1 ? 15 : 17 })));
    const lossLab = range(5).map(i => txt(s, X(i) + W / 2, 98, '−log Pr', { align: 'center', size: 14, color: i < nx - 1 ? C.GREY_C : COL.loss }));
    const lossTag = txt(s, 60, 60, '', { size: 16, color: COL.loss });
    const back = [3, 4].flatMap(j => range(j + 1).map(i => s.arrow(hidden({ x1: X(j) + W / 2 + 10, y1: 162, x2: X(i) + W / 2 + 10, y2: 286, color: COL.x, width: 1.6, headSize: 7, progress: 0 }))));
    const mean2 = (nll[3] + nll[4]) / 2, meanAll = nll.reduce((a, b) => a + b, 0) / 5, share = (nll[0] + nll[1] + nll[2]) / nll.reduce((a, b) => a + b, 0);

    s.step('An SFT pair: <span class="c-x"><b>x</b></span> = an instruction with its input, <span class="c-y"><b>y</b></span> = the response. The model sees them as one sequence, seq<sub><b>x</b>,<b>y</b></sub> = [<b>x</b>, <b>y</b>], exactly as it saw text in pre-training.', { hl: ['1'], tok: ['x', 'y'] }, t => {
      t.fadeIn(tokC, { lag: 0.06 }).fadeIn(sub, { lag: 0.03 });
    });
    s.step('The labels copy the sequence, except that every position of <span class="c-x"><b>x</b></span> gets <span class="c-loss">−100</span>, the value the loss function is told to ignore. This is “set log Pr(<b>x</b>) to 0” in (4.3).', { hl: ['2'], tok: ['labels', 'IGNORE', 'x', 'y'] }, t => {
      t.fadeIn([labC, labTag], { lag: 0.05 });
    });
    s.step('The forward pass is ordinary. Every position produces a distribution over the next token; the boxes show the probability each one gives to the token that actually follows. Position 3 reads “⟨s⟩ Translate to French: cat” and gives “chat” 0.40.', { hl: ['3'], tok: ['logits'] }, t => {
      t.fadeIn(model).fadeIn(up, { lag: 0.04 }).then().fadeIn(up2, { lag: 0.04 }).fadeIn(pred, { lag: 0.08 }).fadeIn(predLab, { lag: 0.08 });
    });
    s.step('The shift by one: the prediction made at position <i>i</i> is scored against the label at position <i>i</i> + 1. The last position has nothing to predict and is dropped.', { hl: ['4'], tok: ['logits', 'targets', 'labels'] }, t => {
      t.to(shift, { progress: 1, opacity: 1 }, { dur: 0.7, lag: 0.1 });
    });
    s.step(`The loss counts only targets that are not −100: the two response tokens. Their negative log-probabilities are ${nll[3].toFixed(2)} and ${nll[4].toFixed(2)}, and the loss is their mean, ${mean2.toFixed(2)}. The three predictions inside the prompt are computed and then skipped.`, { hl: ['5'], tok: ['loss', 'IGNORE', 'targets'] }, t => {
      t.to(shift, { opacity: 0.35 }, { dur: 0.3 }).fadeIn(lossC, { lag: 0.08 }).fadeIn(lossLab, { lag: 0.08 });
      t.set(lossTag, { text: `loss = (${nll[3].toFixed(2)} + ${nll[4].toFixed(2)}) / 2 = ${mean2.toFixed(2)}` }).fadeIn(lossTag);
      t.trace(`${s.v('loss')} = (${nll[3].toFixed(3)} + ${nll[4].toFixed(3)}) / 2 = ${s.v('loss', mean2.toFixed(3))}`);
    });
    s.step('The backward pass (Fig. 4.2b). Gradient flows from the two response losses back through attention to <em>every</em> earlier position, prompt included: the model learns to read <span class="c-x"><b>x</b></span>. What it is never asked is to predict <b>x</b>.', { hl: ['5'], tok: ['loss'] }, t => {
      t.fadeOut(shift, { dur: 0.3 }).to([pred, predLab, up2], { opacity: 0.15 }, { dur: 0.3 }).to(back, { progress: 1, opacity: 0.9 }, { dur: 0.8, lag: 0.05 });
    });
    s.step(`Without the mask, plain language-model training would average all five terms: ${meanAll.toFixed(2)}, of which ${Math.round(100 * share)}% comes from the three prompt tokens. The update would mostly teach the model to write prompts.`, { hl: ['2'], tok: ['labels'], trace: '' }, t => {
      t.fadeOut(back, { dur: 0.3 }).to([pred, predLab, up2], { opacity: 1 }, { dur: 0.3 });
      range(3).forEach(i => t.set(lossC[i], { text: nll[i].toFixed(2), textSize: 17 }));
      t.to(lossC.slice(0, 3), { textColor: C.GREY_B, stroke: C.GREY_B }, { dur: 0.4 }).to(lossLab.slice(0, 3), { color: C.GREY_B }, { dur: 0.4 }).set(lossTag, { text: `unmasked: (${nll.map(v => v.toFixed(2)).join(' + ')}) / 5 = ${meanAll.toFixed(2)}` });
      t.trace(`unmasked ${s.v('loss')} = ${meanAll.toFixed(3)};  prompt share ${(100 * share).toFixed(0)}%`);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: Fig. 4.3, a conversation in one pass
  function sceneChat() {
    const s = new Scene('#s-chat', { height: 420 });
    const user = [4, 3, 5], bot = [3, 4, 2];                       // the same lengths as checks/ch04a_identities.py block A
    const u = 31, x0 = 70;
    const blocks = [{ k: 'bos', n: 1 }];
    user.forEach((n, i) => { blocks.push({ k: 'x', n, r: i + 1 }); blocks.push({ k: 'y', n: bot[i], r: i + 1 }); });
    let cx = x0;
    blocks.forEach(b => { b.x = cx; b.w = b.n * u; cx += b.w + 6; });
    const colr = b => (b.k === 'x' ? COL.x : b.k === 'y' ? COL.y : C.GREY_B);
    const lab = b => (b.k === 'bos' ? '⟨s⟩' : `${b.k}^{${b.r}}`);
    const row = (y, o = {}) => blocks.map(b => s.cell(hidden(Object.assign({ x: b.x, y, w: b.w, h: 40, radius: 5, stroke: colr(b), fill: colr(b), fillOpacity: 0.12, text: lab(b), textColor: colr(b), textSize: 17 }, o))));
    const main = row(70);
    const counts = blocks.map(b => txt(s, b.x + b.w / 2, 125, `${b.n}`, { align: 'center', size: 13, color: C.GREY_C }));
    const countLab = txt(s, x0 - 8, 125, 'tokens', { align: 'right', size: 13, color: C.GREY_C });
    const lines = [
      ['User', 'I’ve been feeling very tired lately.', COL.x],
      ['Chatbot', 'I’m sorry to hear that. Besides feeling tired, have you noticed any other symptoms?', COL.y],
      ['User', 'Yes, I’m also experiencing headaches frequently.', COL.x],
      ['Chatbot', 'How long have these symptoms been going on?', COL.y],
    ].map(([who, said, c], i) => [txt(s, 150, 180 + i * 34, who, { align: 'right', size: 14, color: C.GREY_C }), txt(s, 162, 180 + i * 34, said, { size: 15, color: c })]);
    // K separate passes: pass k reads everything up to y^k.
    const passes = range(3).map(k => {
      const upto = 2 + 2 * k;                                         // index of y^{k+1} in blocks
      const cells = blocks.slice(0, upto + 1).map((b, j) => s.cell(hidden({ x: b.x, y: 175 + k * 56, w: b.w, h: 34, radius: 5, stroke: colr(b), fill: colr(b), fillOpacity: j === upto ? 0.3 : 0.05, strokeOpacity: j === upto ? 1 : 0.4, text: lab(b), textColor: colr(b), textSize: 15 })));
      const n = blocks.slice(0, upto + 1).reduce((a, b) => a + b.n, 0);
      return { cells, n, note: txt(s, blocks[upto].x + blocks[upto].w + 14, 192 + k * 56, `pass ${k + 1}: ${n} tokens`, { size: 14, color: C.GREY_B }) };
    });
    const totalK = passes.reduce((a, q) => a + q.n, 0), totalOne = blocks.reduce((a, b) => a + b.n, 0);
    const passSum = txt(s, 480, 362, `${passes.map(q => q.n).join(' + ')} = ${totalK} tokens read, for ${totalOne} tokens of conversation`, { align: 'center', size: 16, color: C.GREY_A });
    const maskLab = blocks.map(b => b.k === 'bos' ? null : txt(s, b.x + b.w / 2, 40, b.k === 'x' ? 'loss = 0' : 'loss ≠ 0', { align: 'center', size: 13, color: b.k === 'x' ? COL.loss : COL.y })).filter(Boolean);
    const one = D.sft ? D.sft.one_pass : -34.749066, kp = D.sft ? D.sft.k_pass : -34.749066, res = D.sft ? D.sft.residual : 0;
    const res1 = txt(s, 480, 190, `one masked pass:  Σ log Pr(y^{k} | history) = ${one.toFixed(6).replace('-', '−')}`, { align: 'center', size: 17, color: COL.y });
    const res2 = txt(s, 480, 228, `three separate passes:  ${kp.toFixed(6).replace('-', '−')}`, { align: 'center', size: 17, color: C.GREY_A });
    const res3 = txt(s, 480, 266, `difference ${res === 0 ? '0' : res.toExponential(1)} (float64, a random two-layer Transformer)`, { align: 'center', size: 15, color: C.GREY_B });
    if (D.sft && (totalK !== D.sft.tokens_k || totalOne !== D.sft.tokens_one)) console.error('[ch04a] token counts differ from the check');

    s.step('A conversation of <i>K</i> = 3 rounds, written as one sequence: <span class="c-x">user turns <b>x</b><sup>k</sup></span> alternate with <span class="c-y">responses <b>y</b><sup>k</sup></span>. The book’s example is a health assistant; below are its first two rounds. Each response depends on everything said before it.', t => {
      t.fadeIn(main, { lag: 0.06 }).fadeIn([counts, countLab]).fadeIn(lines.flat(), { lag: 0.08 });
    });
    s.step(`Taken literally, (4.5) means one forward pass per round, each re-reading the growing history to score one response. Three passes read ${passes.map(q => q.n).join(' + ')} = ${totalK} tokens.`, t => {
      t.fadeOut(lines.flat(), { dur: 0.3 });
      passes.forEach(q => { t.fadeIn(q.cells, { lag: 0.02, dur: 0.3 }).fadeIn(q.note, { dur: 0.3 }).then(0.15); });
      t.fadeIn(passSum);
    });
    s.step('One pass is enough (4.6). Run the model over the whole conversation once, and in the loss <span class="c-loss">set every user turn to 0</span>: what remains is the log-probability of each response given its own history, all at once.', t => {
      t.fadeOut([passes.map(q => [q.cells, q.note]), passSum], { dur: 0.3 }).then();
      blocks.forEach((b, j) => { if (b.k !== 'y') t.to(main[j], { fillOpacity: 0.03, strokeOpacity: 0.45 }, { dur: 0.4 }); else t.to(main[j], { fillOpacity: 0.32 }, { dur: 0.4 }); });
      t.fadeIn(maskLab, { lag: 0.05 });
    });
    s.step(`The two routes give the same number. In the check script, on a random two-layer Transformer and this exact layout of ${totalOne} tokens, the summed response log-probability is ${one.toFixed(6).replace('-', '−')} both ways; the one-pass route reads ${totalOne} tokens instead of ${totalK}.`, t => {
      t.fadeIn([res1, res2, res3], { lag: 0.2 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: Fig. 4.4, self-instruct with code
  function sceneSelfInstruct() {
    const VAR = { pool: COL.x, demos: COL.x, new: COL.y, sample: COL.y, LLM: COL.th };
    const s = new Scene('#s-selfinstruct', { code: { title: 'Self-instruct (Fig. 4.4)', lang: 'py', vars: VAR, lines: [
      ['1', 'pool ← hand-written seed tasks'],
      ['2', 'repeat:'],
      ['3', '  demos ← a few instructions from pool'],
      ['4', '  new ← LLM(demos + "New Task:")'],
      ['5', '  sample ← LLM(examples + new)'],
      ['6', '  if overlap(new, pool) < 0.7:'],
      ['7', '    pool.add(new, sample)'],
    ] } });
    const words = q => new Set(q.toLowerCase().split(/\s+/));
    const overlap = (a, b) => { const A = words(a), B = words(b); let n = 0; A.forEach(w => { if (B.has(w)) n++; }); return { n, d: Math.min(A.size, B.size), v: n / Math.min(A.size, B.size) }; };
    const seeds = ['Summarize this text in three sentences.', 'Classify the email as spam or not spam.'];
    const gen = ['Write a haiku about rain.', 'List three uses of a paperclip.', 'Write a haiku about rain today.'];
    const cardY = i => 92 + i * 46;
    const poolHead = txt(s, 40, 62, 'task pool', { size: 15, color: C.GREY_B });
    const cards = seeds.concat(gen.slice(0, 2)).map((q, i) => s.cell(hidden({ x: 30, y: cardY(i), w: 330, h: 38, radius: 6, stroke: i < 2 ? COL.x : COL.y, textColor: i < 2 ? COL.x : COL.y, text: q, font: 'sans', textSize: 15, fill: i < 2 ? COL.x : COL.y, fillOpacity: 0.08 })));
    const llm = box(s, 410, 270, 130, 60, 'LLM', COL.th, { textSize: 20 });
    const promptBox = s.cell(hidden({ x: 548, y: 50, w: 394, h: 178, radius: 8, stroke: C.GREY_C, fill: C.GREY_E, fillOpacity: 0.6 }));
    const pLines = [txt(s, 562, 76, 'Please generate an instruction', { size: 15, color: C.GREY_B }), txt(s, 562, 108, '', { size: 15, color: COL.x }), txt(s, 562, 138, '', { size: 15, color: COL.x }), txt(s, 562, 172, 'New Task:', { size: 15, color: C.GREY_A })];
    const newT = txt(s, 644, 172, '', { size: 15, color: COL.y });
    const sampleT = txt(s, 562, 206, '', { size: 15, color: COL.y });
    const a1 = arr(s, 362, 120, 544, 120, C.GREY_C), a2 = arr(s, 680, 232, 545, 290, C.GREY_C), a3 = arr(s, 545, 312, 680, 380, COL.th);
    const gate = s.cell(hidden({ x: 548, y: 380, w: 394, h: 92, radius: 8, stroke: C.GREY_B, fill: C.GREY_E, fillOpacity: 0.6 }));
    const gateT = [txt(s, 562, 404, '', { size: 15, color: C.GREY_A }), txt(s, 562, 432, '', { size: 15, color: C.GREY_A }), txt(s, 562, 458, '', { size: 15, color: COL.y, bold: true })];
    const back = arr(s, 544, 430, 365, cardY(2) + 19, COL.y);
    const rej = txt(s, 380, 470, '', { size: 15, color: COL.loss });
    const ovl = q => { const all = seeds.concat(gen).slice(0, 2 + gen.indexOf(q)).filter(x => x !== q).map(x => Object.assign(overlap(q, x), { x })); return all.reduce((a, b) => (b.v > a.v ? b : a)); };

    s.step('The pool starts with a few <span class="c-x">hand-written tasks</span>: here, two from the book’s examples. Each comes with an input–output sample.', { hl: ['1'], tok: ['pool'] }, t => {
      t.fadeIn([poolHead, cards[0], cards[1], llm]);
    });
    s.step('Draw a few instructions from the pool as demonstrations, and put them in a prompt that asks for a new one.', { hl: ['3'], tok: ['demos', 'pool'] }, t => {
      t.indicate([cards[0], cards[1]]).fadeIn([promptBox, a1]).set(pLines[1], { text: 'Task 1: ' + seeds[0] }).set(pLines[2], { text: 'Task 2: ' + seeds[1] }).fadeIn(pLines, { lag: 0.1 });
    });
    s.step(`The <span class="c-th">LLM</span> continues the pattern and writes a <span class="c-y">new instruction</span>: “${gen[0]}”`, { hl: ['4'], tok: ['new', 'LLM'] }, t => {
      t.fadeIn(a2).indicate(llm).set(newT, { text: gen[0] }).fadeIn(newT);
    });
    s.step('A second prompt, with complete samples as examples, asks the LLM to fill in the input and output for the new instruction. (Here there is no input; the output is a haiku.)', { hl: ['5'], tok: ['sample', 'LLM', 'new'] }, t => {
      t.indicate(llm).set(sampleT, { text: 'Output: Soft rain on the roof ...' }).fadeIn(sampleT);
    });
    const o1 = ovl(gen[0]);
    s.step(`The filter compares the new instruction with every one in the pool. Its largest word overlap is ${o1.n}/${o1.d} = ${o1.v.toFixed(2)}, below 0.7, so the instruction and its sample join the pool.`, { hl: ['6', '7'], tok: ['new', 'pool', 'sample'] }, t => {
      t.fadeIn([a3, gate]).set(gateT[0], { text: `max overlap with the pool: ${o1.n}/${o1.d} = ${o1.v.toFixed(2)}` }).set(gateT[1], { text: 'threshold 0.7' }).set(gateT[2], { text: '✓ added to the pool', color: COL.y });
      t.fadeIn(gateT, { lag: 0.1 }).then(0.2).fadeIn(back).fadeIn(cards[2]);
    });
    const o2 = ovl(gen[1]);
    s.step(`Next round, new demonstrations. The LLM proposes “${gen[1]}”; overlap ${o2.n}/${o2.d} = ${o2.v.toFixed(2)}. Added. The pool now mixes human and model-written tasks, and later rounds draw from both.`, { hl: ['3', '4', '5', '6', '7'], tok: ['new', 'pool'] }, t => {
      t.fadeOut([back, sampleT], { dur: 0.2 }).set(pLines[1], { text: 'Task 1: ' + seeds[1] }).set(pLines[2], { text: 'Task 2: ' + gen[0] }).set(newT, { text: gen[1] });
      t.set(gateT[0], { text: `max overlap with the pool: ${o2.n}/${o2.d} = ${o2.v.toFixed(2)}` }).indicate(llm).then(0.2).fadeIn(cards[3]);
    });
    const o3 = ovl(gen[2]);
    s.step(`A third proposal: “${gen[2]}” It shares ${o3.n} of its words with “${o3.x}”, an overlap of ${o3.n}/${o3.d} = ${o3.v.toFixed(2)}. That is a near-copy, and it is <span class="c-loss">rejected</span>. Without this step the pool fills with variations on a few themes.`, { hl: ['6'], tok: ['new', 'pool'] }, t => {
      t.set(newT, { text: gen[2] }).indicate(llm).then(0.2);
      t.set(gateT[0], { text: `max overlap with the pool: ${o3.n}/${o3.d} = ${o3.v.toFixed(2)}` }).set(gateT[2], { text: '✗ rejected: too close to a pool entry', color: COL.loss }).indicate(gateT[2], { color: COL.loss });
      t.indicate(cards[2], { color: COL.loss }).set(rej, { text: '' });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: dataset sizes
  function sceneLessData() {
    const s = new Scene('#s-lessdata', { height: 400 });
    const x0 = 300, x1 = 900, lo = 2, hi = 8, X = v => x0 + (Math.log10(v) - lo) / (hi - lo) * (x1 - x0);
    const sets = [
      ['FLAN collection', 15e6, '15,000,000 samples, 1,836 tasks (Longpre et al., 2023)', C.GREY_B],
      ['Self-Instruct', 82e3, '82,000 instances (Wang et al., 2023)', COL.y],
      ['Alpaca', 52e3, '52,000 (Taori et al., 2023)', COL.y],
      ['LIMA', 1e3, '1,000, hand-picked (Zhou et al., 2023a)', COL.cur],
    ];
    const axis = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x0, 330); ctx.lineTo(x1, 330); ctx.stroke();
      for (let e = lo; e <= hi; e++) { const x = X(10 ** e); ctx.beginPath(); ctx.moveTo(x, 330); ctx.lineTo(x, 336); ctx.stroke(); drawRich(ctx, `10^{${e}}`, x, 352, { size: 14, font: 'sans', color: C.GREY_B, align: 'center' }); }
      drawRich(ctx, 'training examples (log scale)', (x0 + x1) / 2, 384, { size: 14, font: 'sans', color: C.GREY_B, align: 'center' });
    }, { opacity: 0 });
    const bars = sets.map(([name, n, note, c], i) => {
      const y = 60 + i * 66;
      return { name: txt(s, x0 - 14, y + 14, name, { align: 'right', size: 16, color: c }), bar: s.custom((ctx, p) => { ctx.globalAlpha *= 0.55; ctx.fillStyle = c; ctx.fillRect(x0, y, (X(n) - x0) * p.u, 28); }, { u: 0, opacity: 0 }), note: txt(s, Math.min(X(n), 520) + 10, y + 46, note, { size: 13, color: C.GREY_B }) };
    });
    const ratio = txt(s, 600, 30, `FLAN / LIMA = ${(15e6 / 1e3).toLocaleString('en-US')}×`, { align: 'center', size: 16, color: COL.cur });
    const hyp = txt(s, 420, 272, 'superficial alignment: skill is pre-trained; SFT surfaces it', { align: 'left', size: 14, color: COL.cur });
    s.step('Instruction datasets grew large. The FLAN collection gathers 15 million samples from 1,836 tasks. Training on all of it costs real compute, and much of it is synthetic or templated.', t => {
      t.fadeIn(axis).fadeIn([bars[0].name, bars[0].bar, bars[0].note]).to(bars[0].bar, { u: 1 }, { dur: 0.9 });
    });
    s.step('Synthetic sets built by self-instruct are smaller: the Self-Instruct paper generated about 82,000 instances, and Alpaca 52,000 from a stronger model. Both were enough to make a base model follow instructions.', t => {
      [1, 2].forEach(i => t.fadeIn([bars[i].name, bars[i].bar, bars[i].note]).to(bars[i].bar, { u: 1 }, { dur: 0.8 }));
    });
    s.step('LIMA used 1,000 examples, chosen by hand for quality and diversity, to fine-tune LLaMA 65B, and matched or beat models tuned on far more instruction data.', t => {
      t.fadeIn([bars[3].name, bars[3].bar, bars[3].note]).to(bars[3].bar, { u: 1 }, { dur: 0.7 }).then(0.2).fadeIn(ratio);
    });
    s.step('The book’s reading is the <b>superficial alignment hypothesis</b>: the knowledge and skills come from pre-training, and fine-tuning only makes the instruction-following behaviour, already present with low probability, the likely one. That needs few, good examples.', t => {
      t.fadeIn(hyp).indicate(bars[3].name, { color: COL.cur });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: instruction generalisation
  function sceneGeneral() {
    const s = new Scene('#s-general', { height: 480 });
    const tasks = ['Summarize the article', 'Translate into French', 'Classify spam / not spam', 'Extract the figures', 'Write a poem about it'];
    const nr = 5, nc = 6, cw = 74, ch = 46, gx = 330, gy = 92;
    const cells = range(nr).map(r => range(nc).map(c => s.cell(hidden({ x: gx + c * (cw + 6), y: gy + r * (ch + 6), w: cw, h: ch, radius: 5, stroke: C.GREY_D, fill: COL.th, fillOpacity: 0 }))));
    const rowL = tasks.map((q, r) => txt(s, gx - 14, gy + r * (ch + 6) + ch / 2, q, { align: 'right', size: 15, color: COL.x }));
    const colL = range(nc).map(c => txt(s, gx + c * (cw + 6) + cw / 2, gy - 20, `z_{${c + 1}}`, { align: 'center', font: 'math', size: 16, color: COL.x }));
    const head1 = txt(s, gx - 14, gy - 20, 'instruction c', { align: 'right', size: 14, color: C.GREY_B });
    const head2 = txt(s, gx + 3 * (cw + 6), 32, 'user inputs z', { align: 'center', size: 14, color: C.GREY_B });
    const train = [];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) train.push(cells[r][c]);
    const within = [cells[1][4], cells[1][5]];
    const across = [3, 4].flatMap(r => cells[r]);
    const eq1 = txt(s, 480, 380, '(4.8)   (1/|Z|) Σ_{z′ ∈ Z} P(c^{*}, z′, y′) > ϵ', { align: 'center', size: 19, font: 'math', color: COL.cur });
    const eq2 = txt(s, 480, 420, '(4.9)   (1/|D|) Σ_{(c′, z′) ∈ D} P(c′, z′, y′) > ϵ', { align: 'center', size: 19, font: 'math', color: COL.cur });
    const legend = txt(s, 480, 460, '', { align: 'center', size: 14, color: C.GREY_B });

    s.step('A model Pr(<b>y</b> | <b>c</b>, <b>z</b>) is fine-tuned on some instructions <b>c</b>, each with some inputs <b>z</b>: the <span class="c-th">filled cells</span>. Every row is a task; every cell is one training example.', t => {
      t.fadeIn([cells.flat(), rowL, colL, head1, head2], { lag: 0.01 });
      t.then().to(train, { fillOpacity: 0.45, stroke: COL.th }, { dur: 0.5, lag: 0.02 });
    });
    s.step('<b>Within a task</b>: for an instruction it was trained on, <b>c</b><sup>*</sup> = “Translate into French”, does it handle new inputs <b>z</b>′? Equation (4.8) asks for average performance above <i>ϵ</i> on such inputs.', t => {
      t.to(within, { stroke: COL.cur, lineWidth: 3 }, { dur: 0.4 }).indicate(rowL[1], { color: COL.cur }).fadeIn(eq1);
    });
    s.step('<b>Across tasks</b>: does it follow instructions it has never seen, on inputs it has never seen? Equation (4.9) averages over new pairs (<b>c</b>′, <b>z</b>′). This is the harder direction, and the one that makes a chat model useful.', t => {
      t.to(across, { stroke: COL.cur, lineWidth: 3 }, { dur: 0.4, lag: 0.02 }).fadeIn(eq2);
    });
    s.step('More rows help: datasets with over 100 tasks generalise better than ones with a few. But the book’s other observation points the other way: a model fine-tuned only on mathematics still writes a poem when asked. The ability to follow instructions mostly arrives from pre-training.', t => {
      t.set(legend, { text: 'green row: a model fine-tuned only on mathematics still writes the poem (Hewitt, 2024)' }).fadeIn(legend);
      t.to(cells[4], { fillOpacity: 0.2, fill: COL.y }, { dur: 0.5, lag: 0.05 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: weak-to-strong, PGR, Fig. 4.5
  function sceneW2S() {
    const s = new Scene('#s-w2s', { height: 480 });
    const y0 = 410, lo = 0.5, k = 1100, Y = v => y0 - (v - lo) * k;
    const vals = { weak: 0.60, w2s: 0.68, ceil: 0.70 };
    const axis = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(80, y0); ctx.lineTo(440, y0); ctx.moveTo(80, y0); ctx.lineTo(80, Y(0.74)); ctx.stroke();
      [0.5, 0.6, 0.7].forEach(v => { ctx.beginPath(); ctx.moveTo(74, Y(v)); ctx.lineTo(80, Y(v)); ctx.stroke(); drawRich(ctx, v.toFixed(1), 68, Y(v), { size: 14, font: 'sans', color: C.GREY_B, align: 'right' }); });
      ctx.save(); ctx.translate(28, Y(0.62)); ctx.rotate(-Math.PI / 2); drawRich(ctx, 'test performance', 0, 0, { size: 14, font: 'sans', color: C.GREY_B, align: 'center' }); ctx.restore();
    }, { opacity: 0 });
    const mk = (x, v, c, name) => ({ bar: s.custom((ctx, p) => { const top = Y(lo + (v - lo) * p.u); ctx.globalAlpha *= 0.5; ctx.fillStyle = c; ctx.fillRect(x, top, 90, y0 - top); ctx.globalAlpha /= 0.5; ctx.strokeStyle = c; ctx.lineWidth = 1.5; ctx.strokeRect(x, top, 90, y0 - top); if (p.u > 0.98) drawRich(ctx, v.toFixed(2), x + 45, top - 14, { size: 16, font: 'sans', color: c, align: 'center' }); }, { u: 0, opacity: 0 }), name: txt(s, x + 45, y0 + 22, name, { align: 'center', size: 15, color: c }) });
    const B = { weak: mk(100, vals.weak, COL.ref, 'P_{weak}'), w2s: mk(215, vals.w2s, COL.th, 'P_{weak→strong}'), ceil: mk(330, vals.ceil, COL.y, 'P_{ceiling}') };
    const gap = s.custom(ctx => { ctx.strokeStyle = C.GREY_A; ctx.lineWidth = 1.5; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(190, Y(vals.weak)); ctx.lineTo(640, Y(vals.weak)); ctx.moveTo(420, Y(vals.ceil)); ctx.lineTo(640, Y(vals.ceil)); ctx.stroke(); ctx.setLineDash([]); arrowTo(ctx, 640, Y(vals.weak), 640, Y(vals.ceil), C.GREY_A, 2, 7); drawRich(ctx, 'gap 0.10', 652, (Y(vals.weak) + Y(vals.ceil)) / 2, { size: 15, font: 'sans', color: C.GREY_A }); }, { opacity: 0 });
    const rec = s.custom(ctx => { ctx.strokeStyle = COL.rw; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(305, Y(vals.w2s)); ctx.lineTo(470, Y(vals.w2s)); ctx.stroke(); ctx.setLineDash([]); arrowTo(ctx, 470, Y(vals.weak), 470, Y(vals.w2s), COL.rw, 3, 8); drawRich(ctx, 'recovered 0.08', 482, (Y(vals.weak) + Y(vals.w2s)) / 2, { size: 15, font: 'sans', color: COL.rw }); }, { opacity: 0 });
    const pgr = txt(s, 360, 50, 'PGR = (0.68 − 0.60) / (0.70 − 0.60) = 0.8', { align: 'center', size: 20, color: COL.rw });
    const chartParts = [axis, B.weak.bar, B.weak.name, B.w2s.bar, B.w2s.name, B.ceil.bar, B.ceil.name, gap, rec, pgr];
    const uses = [
      ['(a)', 'synthetic data: the small model labels the inputs the large one trains on (4.10)'],
      ['(b)', 'a distillation loss KL(Pr^{w} ‖ Pr^{s}_{θ}) added to the language-model loss (4.12)–(4.13)'],
      ['(c)', 'data selection: the small model’s likelihood decides what the large one trains on'],
      ['(d)', 'an ensemble of small models, combined by voting, averaging or stacking'],
      ['(e)', 'a cascade at inference: the small model first, the large one only if needed'],
    ].map(([a, b], i) => [txt(s, 80, 120 + i * 60, a, { size: 17, color: COL.ref }), txt(s, 120, 120 + i * 60, b, { size: 17, color: C.GREY_A })]);
    const usesHead = txt(s, 80, 60, 'Fig. 4.5: five ways a small model can help a large one', { size: 17, color: C.GREY_B });

    s.step('Three test scores, with illustrative numbers. First the <span class="c-ref">weak model</span>, the supervisor: 0.60.', t => { t.fadeIn([axis, B.weak.bar, B.weak.name]).to(B.weak.bar, { u: 1 }, { dur: 0.7 }); });
    s.step('The <b>ceiling</b>: the strong model fine-tuned on ground-truth labels. It scores 0.70. The gap of 0.10 is what better supervision could buy.', t => { t.fadeIn([B.ceil.bar, B.ceil.name]).to(B.ceil.bar, { u: 1 }, { dur: 0.7 }).then().fadeIn(gap); });
    s.step('Now the <span class="c-th">strong model</span> fine-tuned on the <em>weak model’s</em> labels, (4.10). If it only imitated its teacher it would score 0.60. It scores 0.68: it generalises beyond the errors in its labels.', t => { t.fadeIn([B.w2s.bar, B.w2s.name]).to(B.w2s.bar, { u: 1 }, { dur: 0.7 }).then().fadeIn(rec); });
    s.step('The <b>performance gap recovered</b> (4.11) is the fraction of the gap closed: 0.08 / 0.10 = 0.8. PGR 1 would mean weak supervision is as good as ground truth; 0, that it did no better than its teacher.', t => { t.fadeIn(pgr).indicate(pgr, { color: COL.rw }); });
    s.step('Labels are one of five uses of a small model in Fig. 4.5. The others: a distillation loss, data selection by likelihood, an ensemble, and a cascade that calls the large model only when the small one’s answer is not good enough.', t => { t.fadeOut(chartParts, { dur: 0.4 }).then().fadeIn(usesHead).fadeIn(uses.flat(), { lag: 0.06 }); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: Fig. 4.6, SFT against RLHF
  function sceneSftRl() {
    const s = new Scene('#s-sftrl', { height: 470 });
    const half = s.line(hidden({ x1: 480, y1: 30, x2: 480, y2: 450, color: C.GREY_D, width: 1.5 }));
    const tL = txt(s, 240, 34, 'supervised fine-tuning', { align: 'center', size: 17, color: C.GREY_A });
    const tR = txt(s, 720, 34, 'reinforcement learning from human feedback', { align: 'center', size: 17, color: C.GREY_A });
    const llmL = box(s, 60, 250, 170, 70, 'LLM', COL.th, { textSize: 20 }), llmR = box(s, 540, 250, 170, 70, 'LLM', COL.th, { textSize: 20 });
    const xL = box(s, 95, 360, 100, 36, 'x', COL.x, { font: 'math', textSize: 18 }), xR = box(s, 575, 360, 100, 36, 'x', COL.x, { font: 'math', textSize: 18 });
    const inL = arr(s, 145, 358, 145, 324, COL.x), inR = arr(s, 625, 358, 625, 324, COL.x);
    // SFT: one gold response; per token a one-hot target against the predicted distribution
    const vocab = ['a', 'b', 'c', 'd'], gold = [1, 3], pred = [[0.2, 0.5, 0.2, 0.1], [0.1, 0.2, 0.1, 0.6]];
    const yL = box(s, 95, 186, 100, 36, 'y (written)', COL.y, { textSize: 15 }), outL = arr(s, 145, 248, 145, 226, COL.th);
    const dist = range(2).map(j => vocab.map((_, v) => {
      const x = 270 + j * 100 + v * 20;
      return { p: s.custom((ctx, q) => { const h = pred[j][v] * 90; ctx.globalAlpha *= 0.6; ctx.fillStyle = COL.th; ctx.fillRect(x, 290 - h, 14, h); }, { opacity: 0 }),
        g: s.custom(ctx => { if (v === gold[j]) { ctx.strokeStyle = COL.y; ctx.lineWidth = 2; ctx.strokeRect(x - 1, 200, 16, 90); } }, { opacity: 0 }) };
    }));
    const distLab = [txt(s, 345, 316, 'predicted (teal) against', { align: 'center', size: 13, color: C.GREY_B }), txt(s, 345, 334, 'one-hot target (green)', { align: 'center', size: 13, color: C.GREY_B })];
    const objL = txt(s, 240, 110, 'objective: max Pr(y | x), every token has a target', { align: 'center', size: 15, color: C.GREY_A });
    // RLHF: two sampled outputs, a preference, a reward model, a loss
    const y1 = box(s, 520, 160, 95, 36, 'y_{1}', COL.y, { font: 'math', textSize: 18 }), y2 = box(s, 635, 160, 95, 36, 'y_{2}', COL.y, { font: 'math', textSize: 18 });
    const outR = [arr(s, 600, 248, 567, 200, COL.th), arr(s, 650, 248, 682, 200, COL.th)];
    const samp = txt(s, 625, 136, 'sampled from the LLM', { align: 'center', size: 13, color: C.GREY_B });
    const pref = txt(s, 625, 100, 'an annotator:  y_{1} ≻ y_{2}', { align: 'center', size: 16, color: COL.rw });
    const rm = box(s, 770, 80, 160, 50, 'reward model r', COL.rw, { textSize: 16 });
    const rmA = arr(s, 728, 100, 768, 104, COL.rw);
    const score = txt(s, 850, 168, 'r(x, y) = 1.3', { align: 'center', size: 15, color: COL.rw });
    const objR = txt(s, 720, 430, 'objective: min L(x, {y_{1}, y_{2}}, r): a score for a whole answer', { align: 'center', size: 15, color: C.GREY_A });

    s.step('Fig. 4.6, left. In SFT the model reads <span class="c-x"><b>x</b></span> and is told the whole <span class="c-y">response</span>. At every position there is a target token, and the loss pulls the predicted distribution toward it.', t => {
      t.fadeIn([half, tL, llmL, xL, inL]).then().fadeIn([outL, yL]).fadeIn(dist.flat().map(d => [d.p, d.g]), { lag: 0.02 }).fadeIn(distLab).fadeIn(objL);
    });
    s.step('Right. In RLHF nobody writes the answer. The model <b>samples</b> its own outputs for the same kind of input: here <i>y</i><sub>1</sub> and <i>y</i><sub>2</sub>.', t => {
      t.fadeIn([tR, llmR, xR, inR]).then().fadeIn(outR).fadeIn([y1, y2, samp]);
    });
    s.step('A person says which is better, <span class="c-rw"><i>y</i><sub>1</sub> ≻ <i>y</i><sub>2</sub></span>. Many such judgements train a <span class="c-rw">reward model</span> that predicts them.', t => {
      t.fadeIn(pref).then(0.1).fadeIn([rmA, rm]);
    });
    s.step('The trained reward model scores any new output of the LLM with one number, and the LLM is trained to raise it. There is no target per token, only a score for the whole answer. Turning that score into per-token updates is what reinforcement learning is for.', t => {
      t.fadeIn(score).indicate(rm, { color: COL.rw }).fadeIn(objR);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 9: Fig. 4.7, the LLM as a policy
  function sceneMdp() {
    const s = new Scene('#s-mdp', { height: 520 });
    const xs = ['⟨s⟩', 'How', 'do', 'I', 'reset', 'it?'], ys = ['Click', '“Forgot', 'password”', '⟨eos⟩'];
    const cw = 80, gap = 8, X0 = 40, X = i => X0 + i * (cw + gap);
    const all = xs.concat(ys);
    const cells = all.map((tk, i) => s.cell(hidden({ x: X(i), y: 410, w: cw, h: 40, radius: 5, text: tk, font: 'sans', textSize: 14, stroke: i < xs.length ? COL.x : COL.y, textColor: i < xs.length ? COL.x : COL.y, fill: i < xs.length ? COL.x : COL.y, fillOpacity: 0.1 })));
    const pol = s.cell(hidden({ x: 20, y: 300, w: X(all.length) - 18, h: 56, radius: 8, stroke: COL.th, fill: COL.th, fillOpacity: 0.07, text: 'policy π_{θ}: the LLM', textColor: COL.th, font: 'sans', textSize: 17 }));
    const state = s.custom((ctx, p) => {
      const x1 = X(0), x2 = X(xs.length + p.n) - gap, y = 462;
      ctx.strokeStyle = COL.cur; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x1, y); ctx.lineTo(x1, y + 8); ctx.lineTo(x2, y + 8); ctx.lineTo(x2, y); ctx.stroke();
      drawRich(ctx, `state s_{${p.n + 1}} = (x, y_{<${p.n + 1}})`, (x1 + x2) / 2, y + 26, { size: 15, font: 'sans', color: COL.cur, align: 'center' });
    }, { n: 0, opacity: 0 });
    const cand = [['Click', 0.52], ['Go', 0.21], ['Sorry', 0.17], ['You', 0.10]];
    const distX = X(xs.length) - 10;
    const dist = cand.map(([w, pr], j) => ({ bar: s.custom(ctx => { ctx.globalAlpha *= 0.65; ctx.fillStyle = j === 0 ? COL.cur : COL.th; ctx.fillRect(distX + j * 62, 280 - pr * 160, 44, pr * 160); }, { opacity: 0 }), lab: txt(s, distX + j * 62 + 22, 290, w, { align: 'center', size: 13, color: j === 0 ? COL.cur : COL.th }), v: txt(s, distX + j * 62 + 22, 280 - pr * 160 - 12, pr.toFixed(2), { align: 'center', size: 13, color: j === 0 ? COL.cur : COL.th }) }));
    const distHead = txt(s, distX + 120, 162, 'π(a | s_{1}) = Pr(y_{1} | x)', { align: 'center', size: 15, color: COL.th });
    const r = [0, 0, 0, 1.4], V = [0.9, 1.1, 1.3, 1.2];
    const rC = ys.map((_, j) => txt(s, X(xs.length + j) + cw / 2, 120, `r_{${j + 1}} = ${r[j].toFixed(1)}`, { align: 'center', size: 15, color: COL.rw }));
    const rLab = txt(s, X(xs.length) - 16, 120, 'reward', { align: 'right', size: 15, color: COL.rw });
    const ret = txt(s, X(xs.length) - 16, 80, '', { align: 'right', size: 16, color: COL.rw });
    const vC = ys.map((_, j) => txt(s, X(xs.length + j) + cw / 2, 200, `V = ${V[j].toFixed(1)}`, { align: 'center', size: 15, color: COL.rw }));
    const vLab = txt(s, X(xs.length) - 16, 200, 'value V(s_{t})', { align: 'right', size: 15, color: COL.rw });
    const A = ys.map((_, j) => r[j] + (j + 1 < ys.length ? V[j + 1] : 0) - V[j]);
    const aC = ys.map((_, j) => txt(s, X(xs.length + j) + cw / 2, 240, `A = ${s2(A[j])}`, { align: 'center', size: 15, color: COL.cur }));
    const aLab = txt(s, X(xs.length) - 16, 240, 'TD error A_{t}', { align: 'right', size: 15, color: COL.cur });
    const feed = txt(s, 480, 34, '', { align: 'center', size: 15, color: C.GREY_B });

    s.step('Fig. 4.7. The prompt <span class="c-x"><b>x</b></span> goes into the policy, which is the LLM. The <span class="c-cur">state</span> at step 1 is the text so far: just the prompt.', t => {
      t.fadeIn(cells.slice(0, xs.length), { lag: 0.04 }).fadeIn(pol).fadeIn(state);
    });
    s.step('The <b>action</b> is the next token. The policy is the model’s next-token distribution, π(<i>a</i> | <i>s</i>) = Pr(<i>y<sub>t</sub></i> | <b>x</b>, <b>y</b><sub>&lt;<i>t</i></sub>) (4.14). One token is sampled from it: “Click”, with probability 0.52.', t => {
      t.fadeIn(distHead).fadeIn(dist.flatMap(d => [d.bar, d.lab, d.v]), { lag: 0.04 });
    });
    s.step('The chosen token is appended, and that <em>is</em> the next state. The environment adds no randomness: for an LLM, the transition from (<i>s<sub>t</sub></i>, <i>a<sub>t</sub></i>) to <i>s</i><sub><i>t</i>+1</sub> is deterministic. Three more steps finish the response.', t => {
      t.fadeOut([distHead, dist.flatMap(d => [d.bar, d.lab, d.v])], { dur: 0.3 });
      ys.forEach((_, j) => { t.fadeIn(cells[xs.length + j], { dur: 0.3 }).to(state, { n: j + 1 }, { dur: 0.3 }).then(0.15); });
      t.to(state, { n: ys.length - 1 }, { dur: 0.3 });
    });
    s.step('Rewards are <b>sparse</b>. A reward model scores only the finished response, so <i>r</i><sub>1</sub> = <i>r</i><sub>2</sub> = <i>r</i><sub>3</sub> = 0 and <i>r</i><sub>4</sub> = 1.4. The return is <i>R</i>(<i>τ</i>) = Σ <i>r<sub>t</sub></i> = 1.4 (4.17), undiscounted.', t => {
      t.fadeIn([rLab, rC], { lag: 0.08 }).set(ret, { text: 'R(τ) = 0 + 0 + 0 + 1.4 = 1.4' }).fadeIn(ret);
    });
    s.step('A value function <span class="c-rw"><i>V</i>(<i>s<sub>t</sub></i>)</span> estimates the return expected from each state (4.15): 0.9 before the first token, rising to 1.3 as the answer takes a good shape, 1.2 before the end. Here the numbers are made up; in RLHF a value network learns them.', t => {
      t.fadeIn([vLab, vC], { lag: 0.08 });
    });
    s.step(`The TD error (4.31) credits each token with the change it caused: <i>A<sub>t</sub></i> = <i>r<sub>t</sub></i> + <i>V</i>(<i>s</i><sub><i>t</i>+1</sub>) − <i>V</i>(<i>s<sub>t</sub></i>), with <i>V</i> = 0 after the end. “password”, which lowered the expected return from 1.3 to 1.2, gets ${f2(A[2])}. The four errors add up to ${f2(A.reduce((a, b) => a + b, 0))} = <i>R</i>(<i>τ</i>) − <i>V</i>(<i>s</i><sub>1</sub>): the sum telescopes.`, t => {
      t.fadeIn([aLab, aC], { lag: 0.08 }).then(0.2).indicate(aC[2]);
      t.set(feed, { text: 'values and advantages feed back into the policy update (Fig. 4.7’s feedback arrow)' }).fadeIn(feed);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 10: REINFORCE, baseline, advantage, with code
  function scenePg() {
    const VAR = { 'π_θ': COL.th, R: COL.rw, w: COL.rw, b: COL.rw, loss: COL.loss, y: COL.y, x: COL.x, 'θ': COL.th };
    const s = new Scene('#s-pg', { code: { title: 'Policy gradient on one batch', lang: 'py', vars: VAR, lines: [
      ['1', 'for x in batch:'],
      ['2', '  y ~ π_θ(·|x)          # sample'],
      ['3', '  R ← r(x, y)           # score at the end'],
      ['4', '  w ← R − b             # b = 0: (4.24)'],
      ['5', 'loss ← −mean(w · Σ_t log π_θ(y_t|s_t))'],
      ['6', 'θ ← θ − η ∇loss'],
    ] } });
    const resp = ['Click “Forgot password” on the sign-in page.', 'Try turning it off and on again.', 'Go to Settings, then Security, then Reset.', 'I cannot help with that.'];
    const R = [3.2, 2.1, 2.9, 1.8], b = R.reduce((a, v) => a + v, 0) / R.length;
    const rowY = i => 110 + i * 70, x0 = 690, k = 52;
    const prompt = txt(s, 30, 46, 'x:  How do I reset my password?', { size: 17, color: COL.x });
    const rows = resp.map((q, i) => txt(s, 30, rowY(i), q, { size: 15, color: COL.y }));
    const rC = R.map((v, i) => txt(s, 520, rowY(i), `R = ${v.toFixed(1)}`, { size: 16, color: COL.rw, align: 'center' }));
    const zero = ln(s, x0, 80, x0, rowY(3) + 30, C.GREY_C);
    const wHead = txt(s, x0, 70, 'weight w on log π_{θ}(y | x)', { size: 14, color: C.GREY_B, align: 'center' });
    const bars = R.map((v, i) => hbar(s, { x0, y: rowY(i), h: 24, k, v, color: COL.rw, label: q => f2(q) }));
    const bLine = txt(s, 520, rowY(3) + 52, '', { size: 15, color: COL.rw, align: 'center' });
    // per-token view of response 1, with a value model
    const toks = ['Click', '“Forgot password”', 'on the sign-in page.'], V = [2.5, 2.9, 3.0];
    const tdA = toks.map((_, j) => (j === 2 ? R[0] : 0) + (j < 2 ? V[j + 1] : 0) - V[j]);
    const tokC = toks.map((q, j) => s.cell(hidden({ x: 40 + j * 190, y: 410, w: 176, h: 36, radius: 5, text: q, font: 'sans', textSize: 14, stroke: COL.y, textColor: COL.y })));
    const tokV = toks.map((_, j) => txt(s, 128 + j * 190, 466, `V(s_{${j + 1}}) = ${V[j].toFixed(1)}`, { size: 14, color: COL.rw, align: 'center' }));
    const tokA = toks.map((_, j) => txt(s, 128 + j * 190, 494, `A_{${j + 1}} = ${s2(tdA[j])}`, { size: 15, color: COL.cur, align: 'center' }));
    const tokHead = txt(s, 640, 428, 'response 1, token by token', { size: 14, color: C.GREY_B });
    const tokNote = txt(s, 640, 466, 'reward-to-go = 3.2 for every token', { size: 14, color: C.GREY_B });
    const lossLine = txt(s, 640, 494, 'L = −mean(A_{t} · log π_{θ}(y_{t} | s_{t}))  →  θ ← θ − η ∇L', { size: 13.5, color: COL.loss });

    s.step('One prompt, four <span class="c-y">sampled responses</span>. In RLHF the batch is made by the policy itself.', { hl: ['1', '2'], tok: ['x', 'y', 'π_θ'] }, t => {
      t.fadeIn(prompt).fadeIn(rows, { lag: 0.1 });
    });
    s.step('The reward model scores each finished response. Its scores here are all positive, around 2.5: Bradley–Terry training fixes only differences, so nothing pins the average at 0.', { hl: ['3'], tok: ['R'] }, t => {
      t.fadeIn(rC, { lag: 0.08 });
    });
    s.step('Plain REINFORCE (4.24): each response’s log-probability is pushed up in proportion to its return. <em>Every</em> response is made more likely, the worst one included; the best gets only 1.8 times the push of the worst. Most of the update is noise that cancels only on average.', { hl: ['4', '5'], tok: ['w', 'R', 'loss'], watch: { b: '0' }, trace: '' }, t => {
      t.fadeIn([zero, wHead]).fadeIn(bars, { lag: 0.08 });
      t.trace(`${s.v('w')} = ${s.v('R')} − 0 = ${R.map(v => v.toFixed(1)).join(', ')}`);
    });
    s.step(`Subtract a baseline, here the batch mean <i>b</i> = ${b.toFixed(2)} (4.25). Now two responses are pushed up and two are pushed down. A fixed or leave-one-out baseline leaves the expected gradient unchanged; including response <i>i</i> in the batch mean shrinks it by (<i>n</i> − 1)/<i>n</i> (3/4 here, negligible at <i>n</i> = 256).`, { hl: ['4'], tok: ['w', 'R', 'b'], watch: { b: b.toFixed(2) } }, t => {
      bars.forEach((br, i) => t.to(br, { v: R[i] - b }, { dur: 0.8 }));
      t.set(bLine, { text: `b = (${R.map(v => v.toFixed(1)).join(' + ')}) / 4 = ${b.toFixed(2)}` }).fadeIn(bLine);
      t.trace(`${s.v('w')} = ${s.v('R')} − ${s.v('b', b.toFixed(2))} = ${R.map(v => s2(v - b)).join(', ')}`);
    });
    s.step(`Inside one response the reward arrives at the end, so the reward-to-go of every token is the same 3.2 and (4.26) changes nothing. A value model separates the tokens: with <i>V</i>(<i>s<sub>t</sub></i>) = 2.5, 2.9, 3.0, the TD errors are ${tdA.map(s2).join(', ')}. The opening “Click” gets the most credit; the ending gets ${f2(tdA[2])} for confirming what was expected.`, { hl: ['4'], tok: ['w'], trace: '' }, t => {
      t.fadeIn([tokHead, tokNote]).fadeIn(tokC, { lag: 0.1 }).fadeIn(tokV, { lag: 0.1 }).then(0.2).fadeIn(tokA, { lag: 0.15 });
      t.trace(`${s.v('w')}_t = r_t + V(s_t+1) − V(s_t):  ${tdA.map(f2).join(', ')}`);
    });
    s.step('The loss multiplies each token’s log-probability by its weight, and one gradient step follows (4.28). Writing the update as a loss whose gradient is the policy gradient is how every RL library does it; autograd does the differentiation.', { hl: ['5', '6'], tok: ['loss', 'w', 'π_θ', 'θ'] }, t => {
      t.fadeIn(lossLine).indicate(tokA, { color: COL.cur });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 11: Fig. 4.8 and Bradley-Terry, with code
  function sceneRm() {
    const VAR = { r_a: COL.rw, r_b: COL.rw, h_last: COL.h, W_r: COL.h, p: COL.rw, loss: COL.loss };
    const s = new Scene('#s-rm', { code: { title: 'Reward model, one pair', lang: 'py', vars: VAR, lines: [
      ['1', 'r_a ← h_last(x, y_a) · W_r     # (4.34)'],
      ['2', 'r_b ← h_last(x, y_b) · W_r'],
      ['3', 'p ← sigmoid(r_a − r_b)          # (4.35)'],
      ['4', 'loss ← −log p                    # (4.37)'],
    ] } });
    const toks = ['x_{0}', 'x_{1}', '…', 'x_{m}', 'y_{1}', '…', 'y_{n}'];
    const X = i => 40 + i * 62;
    const tokC = toks.map((q, i) => s.cell(hidden({ x: X(i), y: 440, w: 54, h: 36, radius: 5, text: q, textSize: 16, stroke: i < 4 ? COL.x : COL.y, textColor: i < 4 ? COL.x : COL.y })));
    const dec = s.cell(hidden({ x: 30, y: 330, w: 7 * 62 + 2, h: 70, radius: 8, stroke: COL.th, fill: COL.th, fillOpacity: 0.07, text: 'Transformer decoder', textColor: COL.th, font: 'sans', textSize: 16 }));
    const hC = toks.map((q, i) => txt(s, X(i) + 27, 300, i === 6 ? 'h_{last}' : 'h', { align: 'center', size: 17, font: 'math', color: COL.h }));
    const ups = toks.map((_, i) => arr(s, X(i) + 27, 436, X(i) + 27, 404, C.GREY_C, { headSize: 6, width: 1.5 }));
    const wr = s.custom(ctx => { const cx = X(6) + 27; ctx.fillStyle = COL.h; ctx.globalAlpha *= 0.3; ctx.beginPath(); ctx.moveTo(cx - 40, 250); ctx.lineTo(cx + 40, 250); ctx.lineTo(cx + 22, 210); ctx.lineTo(cx - 22, 210); ctx.closePath(); ctx.fill(); ctx.globalAlpha /= 0.3; drawRich(ctx, 'W_{r}', cx, 231, { size: 17, color: COL.h, align: 'center' }); arrowTo(ctx, cx, 286, cx, 254, COL.h, 2, 7); arrowTo(ctx, cx, 208, cx, 176, COL.rw, 2, 7); }, { opacity: 0 });
    const rOut = txt(s, X(6) + 27, 160, 'r(x, y_{a}) = 1.3', { align: 'center', size: 17, color: COL.rw });
    const note = txt(s, 40, 260, 'every position has a representation; only the last is used', { size: 14, color: C.GREY_B });
    // right: the pair
    const ra = 1.3, rb = -0.4, d = ra - rb, p = 1 / (1 + Math.exp(-d)), L = -Math.log(p), gq = 1 - p;
    const panel = s.cell(hidden({ x: 560, y: 40, w: 380, h: 420, radius: 8, stroke: C.GREY_D, fill: C.GREY_E, fillOpacity: 0.5 }));
    const pa = txt(s, 580, 74, 'r(x, y_{a}) = 1.30   (the response people preferred)', { size: 14, color: COL.rw });
    const pb = txt(s, 580, 104, 'r(x, y_{b}) = −0.40', { size: 14, color: COL.rw });
    const sx0 = 600, sx1 = 920, sy0 = 330, sy1 = 170, SX = v => sx0 + (v + 5) / 10 * (sx1 - sx0), SY = v => sy0 - v * (sy0 - sy1);
    const sig = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(sx0, sy0); ctx.lineTo(sx1, sy0); ctx.moveTo(SX(0), sy0); ctx.lineTo(SX(0), sy1 - 6); ctx.stroke();
      drawRich(ctx, 'r_{a} − r_{b}', sx1, sy0 + 18, { size: 14, font: 'sans', color: C.GREY_B, align: 'right' }); drawRich(ctx, '1', SX(0) - 8, sy1, { size: 13, font: 'sans', color: C.GREY_B, align: 'right' }); drawRich(ctx, '0', SX(0) - 8, sy0 - 2, { size: 13, font: 'sans', color: C.GREY_B, align: 'right' });
      ctx.strokeStyle = COL.rw; ctx.lineWidth = 2.5; ctx.beginPath();
      for (let i = 0; i <= 80; i++) { const v = -5 + i / 8; const y = SY(1 / (1 + Math.exp(-v))); if (i) ctx.lineTo(SX(v), y); else ctx.moveTo(SX(v), y); }
      ctx.stroke();
      drawRich(ctx, 'Pr(y_{a} ≻ y_{b} | x) = Sigmoid(r_{a} − r_{b})', (sx0 + sx1) / 2, 145, { size: 14, font: 'sans', color: COL.rw, align: 'center' });
    }, { opacity: 0 });
    const dot = s.custom((ctx, q) => { ctx.fillStyle = COL.cur; ctx.beginPath(); ctx.arc(SX(q.d), SY(1 / (1 + Math.exp(-q.d))), 7, 0, 7); ctx.fill(); }, { d, opacity: 0 });
    const pT = txt(s, 580, 372, `Δ = 1.30 − (−0.40) = ${d.toFixed(2)},   p = ${p.toFixed(3)}`, { size: 15, color: COL.rw });
    const lT = txt(s, 580, 404, `loss = −log ${p.toFixed(3)} = ${L.toFixed(3)}`, { size: 15, color: COL.loss });
    const gT = txt(s, 580, 436, `∂loss/∂r_{a} = −${gq.toFixed(3)},   ∂loss/∂r_{b} = +${gq.toFixed(3)}`, { size: 15, color: C.GREY_A });

    s.step('Fig. 4.8. A reward model is an LLM run over the concatenation [<span class="c-x"><b>x</b></span>, <span class="c-y"><b>y</b></span>], usually initialised from a pre-trained or fine-tuned model. Every position gets a <span class="c-hh">representation <b>h</b></span> from the top layer.', { hl: [] }, t => {
      t.fadeIn(tokC, { lag: 0.04 }).fadeIn(ups, { lag: 0.02 }).fadeIn(dec).fadeIn(hC, { lag: 0.04 }).fadeIn(note);
    });
    s.step('The representation at the last position, <b>h</b><sub>last</sub>, stands for the whole sequence. One linear map <b>W</b><sub><i>r</i></sub> of size <i>d</i> × 1 turns it into a scalar: the reward of the preferred response <b>y</b><sub><i>a</i></sub> is 1.30.', { hl: ['1'], tok: ['r_a', 'h_last', 'W_r'] }, t => {
      t.indicate(hC[6], { color: COL.h }).fadeIn(wr).then().fadeIn(rOut).fadeIn([panel, pa]);
    });
    s.step('The same model, run on the other response <b>y</b><sub><i>b</i></sub> of the pair, gives −0.40.', { hl: ['2'], tok: ['r_b', 'h_last', 'W_r'] }, t => {
      t.fadeIn(pb).indicate(pb, { color: COL.rw });
    });
    s.step(`Bradley–Terry (4.35): the probability that <b>y</b><sub><i>a</i></sub> is preferred is the sigmoid of the difference of rewards. Here Δ = ${d.toFixed(2)} and the model gives the human’s choice probability ${p.toFixed(3)}.`, { hl: ['3'], tok: ['p', 'r_a', 'r_b'], trace: '' }, t => {
      t.set(pT, { text: `Δ = 1.30 − (−0.40) = ${d.toFixed(2)},   p = ${p.toFixed(3)}` }).fadeIn(sig).fadeIn(dot).fadeIn(pT);
      t.trace(`${s.v('p')} = 1 / (1 + e<sup>−${d.toFixed(2)}</sup>) = ${s.v('p', p.toFixed(4))}`);
    });
    s.step(`The loss is −log ${p.toFixed(3)} = ${L.toFixed(3)} (4.37). A gradient-descent step raises <i>r<sub>a</sub></i> and lowers <i>r<sub>b</sub></i> by the same amount, <i>η</i>(1 − <i>p</i>) (equal to ${gq.toFixed(3)} at unit step size <i>η</i> = 1): the more confidently the model already agrees, the less it learns from the pair.`, { hl: ['4'], tok: ['loss', 'p'] }, t => {
      t.fadeIn([lT, gT], { lag: 0.2 });
      t.trace(`${s.v('loss')} = −log ${p.toFixed(4)} = ${s.v('loss', L.toFixed(4))}`);
    });
    s.step('Add 7 to both rewards and nothing changes: same difference, same probability, same loss. Bradley–Terry learns differences only, so the zero of the reward scale is arbitrary. RLHF code therefore centres the scores, or relies on a baseline to remove the offset.', { hl: ['3'], tok: ['r_a', 'r_b'] }, t => {
      t.to(pa, { opacity: 0 }, { dur: 0.2 }).to(pb, { opacity: 0 }, { dur: 0.2 }).then();
      t.set(rOut, { text: 'r(x, y_{a}) = 8.3' }).set(pa, { text: 'r(x, y_{a}) = 8.30   (+7)' }).set(pb, { text: 'r(x, y_{b}) = 6.60   (+7)' }).set(pT, { text: `Δ = 8.30 − 6.60 = ${d.toFixed(2)},   p = ${p.toFixed(3)}` }).fadeIn([pa, pb]).indicate(pT, { color: COL.rw }).indicate(dot);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 12: Fig. 4.9, one PPO step, with code
  function scenePpo() {
    const VAR = { 'π_old': COL.th, 'π_ref': COL.ref, 'π_θ': COL.th, 'r_φ': COL.rw, 'V_ω': COL.rw, r_t: COL.rw, r_T: COL.rw, A_t: COL.cur, 'β': COL.loss, ratio_t: COL.th, L: COL.loss };
    const s = new Scene('#s-ppo', { code: { title: 'PPO for RLHF, one batch', lang: 'py', vars: VAR, lines: [
      ['1', 'y ~ π_old(·|x)                 # sample'],
      ['2', 'r_t ← −β (log π_old − log π_ref)'],
      ['3', 'r_T ← r_T + r_φ(x, y)'],
      ['4', 'A_t ← r_t + V_ω(s_t+1) − V_ω(s_t)'],
      ['5', 'for epoch in 1 .. K:'],
      ['6', '  ratio_t ← π_θ(y_t|s_t) / π_old(y_t|s_t)'],
      ['7', '  L ← −mean min(ratio_t A_t,'],
      ['', '         clip(ratio_t, 1−ε, 1+ε) A_t)'],
      ['8', '  update π_θ by L, V_ω by squared error'],
    ] } });
    const models = [['reward model r_{φ}', COL.rw, 'trained, frozen'], ['value model V_{ω}', COL.rw, 'learns'], ['reference π_{ref}', COL.ref, 'frozen'], ['policy π_{θ}', COL.th, 'learns']];
    const mB = models.map(([n, c], i) => box(s, 20 + i * 235, 18, 215, 44, n, c, { textSize: 16 }));
    const mT = models.map(([, c, st], i) => txt(s, 127 + i * 235, 76, st, { align: 'center', size: 13, color: C.GREY_B }));
    const T = 5, beta = 0.1, score = 1.4, eps = 0.2;
    const lpo = [-0.9, -1.2, -0.4, -2.0, -0.7], lpr = [-1.1, -1.0, -0.9, -1.6, -1.3];
    const kl = lpo.map((v, t) => v - lpr[t]);
    const r = kl.map((v, t) => -beta * v + (t === T - 1 ? score : 0));
    const V = [0.9, 1.0, 1.1, 1.0, 1.2];
    const A = r.map((v, t) => v + (t + 1 < T ? V[t + 1] : 0) - V[t]);
    const ratio = [1.05, 1.12, 0.74, 1.31, 1.08];
    const clipped = ratio.map(q => Math.min(Math.max(q, 1 - eps), 1 + eps));
    const ppoObj = ratio.map((q, t) => Math.min(q * A[t], clipped[t] * A[t]));
    const isClip = ratio.map((q, t) => (A[t] > 0 ? q > 1 + eps : q < 1 - eps));
    const colX = t => 352 + t * 118, rows = ['tokens', 'log π_{old}', 'log π_{ref}', 'reward r_{t}', 'V(s_{t})', 'TD A_{t}', 'ratio', 'gradient?'], rowY = k => 118 + k * 46;
    const rowLab = rows.map((q, k) => txt(s, 282, rowY(k), q, { align: 'right', size: 15, color: [C.GREY_A, COL.th, COL.ref, COL.rw, COL.rw, COL.cur, COL.th, C.GREY_A][k] }));
    const toks = ['To', 'reset', 'it,', 'click', '“Forgot”'];
    const tokC = toks.map((q, t) => s.cell(hidden({ x: colX(t) - 52, y: rowY(0) - 17, w: 104, h: 34, radius: 5, text: q, font: 'sans', textSize: 15, stroke: COL.y, textColor: COL.y })));
    const cellT = (k, t, v, c) => txt(s, colX(t), rowY(k), v, { align: 'center', size: 15, color: c });
    const lpoT = lpo.map((v, t) => cellT(1, t, f2(v), COL.th)), lprT = lpr.map((v, t) => cellT(2, t, f2(v), COL.ref));
    const rT = r.map((v, t) => cellT(3, t, f2(v), COL.rw)), vT = V.map((v, t) => cellT(4, t, v.toFixed(2), COL.rw)), aT = A.map((v, t) => cellT(5, t, f2(v), COL.cur));
    const ratT = ratio.map((v, t) => cellT(6, t, v.toFixed(2), COL.th));
    const gT = isClip.map((c, t) => cellT(7, t, c ? 'clipped: 0' : 'yes', c ? COL.loss : COL.y));
    const book = txt(s, 480, 512, '', { align: 'center', size: 15, color: COL.loss });
    const updLine = txt(s, 480, 512, 'update V_{ω} toward r_{t} + V(s_{t+1}); resample new π_{old}; π_{ref} stays frozen', { align: 'center', size: 15, color: COL.th });
    const s3 = t => `${f2(-beta * kl[t])}`;

    s.step('Fig. 4.9 needs four models. The <span class="c-rw">reward model</span> was trained on preferences and is now frozen; the <span class="c-ref">reference model</span> is the SFT model, frozen; the <span class="c-th">policy</span> and the <span class="c-rw">value model</span> are trained together. A batch of prompts is answered by the current policy, called <i>π</i><sub>old</sub> for the rest of the step: here one response of five tokens.', { hl: ['1'], tok: ['π_old'] }, t => {
      t.fadeIn(mB, { lag: 0.08 }).fadeIn(mT).fadeIn([rowLab[0], tokC], { lag: 0.04 });
    });
    s.step(`Each token’s log-probability under the policy that sampled it and under the reference. Their difference is the per-token penalty; <i>β</i> = ${beta} times it, negated, becomes part of the reward. Token 3 is ${f2(kl[2])} nats more likely under the policy than under the reference, and costs ${f2(-beta * kl[2])}.`, { hl: ['2'], tok: ['r_t', 'β', 'π_old', 'π_ref'], trace: '' }, t => {
      t.fadeIn([rowLab[1], lpoT], { lag: 0.03 }).fadeIn([rowLab[2], lprT], { lag: 0.03 }).then(0.2).fadeIn([rowLab[3], rT.slice(0, 4)], { lag: 0.05 });
      t.set(rT[4], { text: s3(4) }).fadeIn(rT[4]);
      t.trace(`${s.v('r_t', 'r_3')} = −${s.v('β', beta)} × (${f2(lpo[2])} − (${f2(lpr[2])})) = ${s.v('r_t', f2(-beta * kl[2]))}`);
    });
    s.step(`The reward model scores the finished response, ${score}, and that score is added to the last token’s reward: ${f2(-beta * kl[4])} + ${score} = ${f2(r[4])}.`, { hl: ['3'], tok: ['r_T', 'r_φ'] }, t => {
      t.indicate(mB[0], { color: COL.rw }).set(rT[4], { text: f2(r[4]) }).indicate(rT[4], { color: COL.rw });
      t.trace(`${s.v('r_T', 'r_5')} = ${f2(-beta * kl[4])} + ${s.v('r_φ', score)} = ${s.v('r_T', f2(r[4]))}`);
    });
    s.step(`The value model gives <i>V</i>(<i>s<sub>t</sub></i>) before each token, and the TD error (4.31) turns rewards and values into advantages. Token 3 lowered the expected return and gets ${f2(A[2])}; the last token gets ${f2(A[4])}.`, { hl: ['4'], tok: ['A_t', 'r_t', 'V_ω'] }, t => {
      t.indicate(mB[1], { color: COL.rw }).fadeIn([rowLab[4], vT], { lag: 0.04 }).then(0.2).fadeIn([rowLab[5], aT], { lag: 0.06 });
      t.trace(`${s.v('A_t', 'A_3')} = ${f2(r[2])} + ${s.v('V_ω', V[3].toFixed(2))} − ${s.v('V_ω', V[2].toFixed(2))} = ${s.v('A_t', f2(A[2]))}`);
    });
    s.step('The same batch is now used for several epochs of updates. After a few, the policy has moved: the ratio π<sub>θ</sub>/π<sub>old</sub> of each token is no longer 1. Tokens with positive advantage went up, token 3 went down.', { hl: ['5', '6'], tok: ['ratio_t', 'π_θ', 'π_old'], trace: '' }, t => {
      t.indicate(mB[3], { color: COL.th }).fadeIn([rowLab[6], ratT], { lag: 0.06 });
    });
    s.step(`The clipped objective (Schulman et al., 2017) stops a token from contributing once its ratio has moved more than <i>ε</i> = ${eps} <em>in the direction its advantage asks</em>. Token 4 (A = ${f2(A[3])}) is at ${ratio[3]} > 1.2 and token 3 (A = ${f2(A[2])}) at ${ratio[2]} < 0.8: both give zero gradient. The other three keep learning.`, { hl: ['7'], tok: ['L', 'ratio_t', 'A_t'] }, t => {
      t.fadeIn([rowLab[7], gT], { lag: 0.06 }).then(0.2).indicate([gT[2], gT[3]], { color: COL.loss });
      t.trace(`token 3: min(${ratio[2]} × ${f2(A[2])}, ${clipped[2].toFixed(2)} × ${f2(A[2])}) = ${f3(ppoObj[2])}: flat in the ratio`);
    });
    s.step(`The book’s (4.50) takes the minimum of the ratios before multiplying: min(${ratio[2]}, ${clipped[2].toFixed(2)}) × (${f2(A[2])}) = ${f3(Math.min(ratio[2], clipped[2]) * A[2])}. That still depends on the ratio, so token 3 keeps being pushed down, without limit. For a token with <i>A</i> &lt; 0 the printed rule clips the wrong side.`, { hl: ['7'], tok: ['ratio_t', 'A_t'] }, t => {
      t.set(book, { text: `as printed (4.50): unclipped (r = ${ratio[2]} < ${(1 - eps).toFixed(2)}), term = ${f3(Math.min(ratio[2], clipped[2]) * A[2])}, grad = ${f2(A[2])}` }).fadeIn(book).indicate(gT[2], { color: COL.loss });
      t.trace(`as printed: min(${ratio[2]}, ${clipped[2].toFixed(2)}) × ${f2(A[2])} = ${f3(Math.min(ratio[2], clipped[2]) * A[2])}: still sloped`);
    });
    s.step('The value model is updated toward its targets <i>r<sub>t</sub></i> + <i>V</i>(<i>s</i><sub><i>t</i>+1</sub>) (4.32). Then a new batch is sampled from the updated policy, which becomes the new <i>π</i><sub>old</sub>. The reference model never changes: the penalty always measures distance from the SFT model.', { hl: ['8'], tok: ['π_θ', 'V_ω'], trace: '' }, t => {
      t.fadeOut(book, { dur: 0.3 }).then().fadeIn(updLine).indicate([mB[1], mB[3]]).indicate(mB[2], { color: COL.ref });
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch04a]', fn.name, e); } };
  [scenePipeline, sceneSft, sceneChat, sceneSelfInstruct, sceneLessData, sceneGeneral, sceneW2S, sceneSftRl, sceneMdp, scenePg, sceneRm, scenePpo].forEach(run);
})();
