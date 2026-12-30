/* Xiao & Zhu, Foundations of LLMs, Chapter 1 (Pre-training) — scenes. Interactive and measured figures are in ch01-widgets.js. */
(function () {
  'use strict';
  const { Scene, C, drawRich } = Companion;
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f2 = v => v.toFixed(2), f3 = v => v.toFixed(3);

  // The book's colour key, one colour per quantity for every page of this book.
  const COL = { x: C.BLUE, y: C.GREEN, model: C.TEAL, helper: C.MAROON_A, h: C.PURPLE_A, attn: C.PINK, kv: C.ORANGE,
    gold: C.GOLD, loss: C.RED, cur: C.YELLOW, dim: C.GREY_C };

  // A row of token cells centred on cx. Returns the cells and the x of each centre.
  function row(s, words, o) {
    const w = o.w || 70, gap = o.gap ?? 8, n = words.length, x0 = (o.cx ?? 480) - (n * w + (n - 1) * gap) / 2;
    const cx = i => x0 + i * (w + gap) + w / 2;
    const cells = words.map((t, i) => s.cell(hidden({ x: x0 + i * (w + gap), y: o.y, w, h: o.h || 36, radius: 6, text: t, font: o.font || 'sans',
      textSize: o.size || 15, stroke: o.color || COL.x, textColor: o.textColor || o.color || COL.x, fill: o.color || COL.x, fillOpacity: o.fill || 0 })));
    return { cells, cx, x0, w, gap, right: x0 + n * (w + gap) - gap };
  }
  const box = (s, x, y, w, h, text, color, o = {}) => s.cell(hidden(Object.assign({ x, y, w, h, radius: 8, text, font: 'sans', textSize: 17, stroke: color, textColor: color, fill: color, fillOpacity: 0.1 }, o)));
  const label = (s, x, y, text, o = {}) => s.text(hidden(Object.assign({ x, y, text, size: 15, font: 'sans', color: C.GREY_A, align: 'center' }, o)));
  const arrow = (s, x1, y1, x2, y2, color = C.GREY_C, o = {}) => s.arrow(hidden(Object.assign({ x1, y1, x2, y2, color, width: 2, headSize: 8 }, o)));
  // Horizontal probability bars: [word, p] pairs, drawn from (x, y) downward. `gold` marks the correct word.
  function bars(s, items, o) {
    const out = [];
    items.forEach(([w, p], k) => {
      const y = o.y + k * (o.pitch || 30), gold = w === o.gold;
      out.push(s.text(hidden({ x: o.x - 10, y: y + 9, text: w, size: 15, font: 'sans', color: gold ? COL.gold : C.GREY_A, align: 'right' })));
      out.push(s.custom((ctx, q) => {
        ctx.fillStyle = o.color || COL.model; ctx.globalAlpha *= 0.85; ctx.fillRect(o.x, y, Math.max(1.5, p * o.scale * q.u), 18);
        ctx.globalAlpha /= 0.85;
        if (gold) { ctx.strokeStyle = COL.gold; ctx.lineWidth = 2; ctx.strokeRect(o.x - 2, y - 2, Math.max(1.5, p * o.scale * q.u) + 4, 22); }
        drawRich(ctx, p.toFixed(2), o.x + p * o.scale * q.u + 8, y + 9, { size: 14, font: 'sans', color: gold ? COL.gold : C.GREY_B });
      }, { u: 0, opacity: 0 }));
    });
    return out;
  }
  const grow = (t, bs, o = {}) => t.fadeIn(bs, { dur: 0.3 }).to(bs.filter(b => b.type === 'custom'), { u: 1 }, Object.assign({ dur: 0.6 }, o));

  // ------------------------------------------------------------------ scene 1: three kinds of pre-training (Fig. 1.1)
  function sceneParadigms() {
    const s = new Scene('#s-paradigms');
    const cols = [
      { x: 30, title: '(a) unsupervised pre-training', pre: 'unsupervised', post: 'supervised', stage: ['pre-training', 'training'],
        d1: ['unlabeled text', 220, COL.x], d2: ['labeled data', 90, COL.gold] },
      { x: 345, title: '(b) supervised pre-training', pre: 'supervised', post: 'supervised', stage: ['pre-training', 'tuning'],
        d1: ['labeled, task 1', 160, COL.gold], d2: ['labeled, task 2', 90, COL.gold] },
      { x: 660, title: '(c) self-supervised pre-training', pre: 'self-supervised', post: 'fine-tune', stage: ['pre-training', 'tuning'],
        d1: ['unlabeled text', 220, COL.x], d2: ['labeled data', 90, COL.gold] },
    ];
    const G = cols.map(c => {
      const bw = 125, y = 150, x2 = c.x + bw + 20;
      const g = [
        box(s, c.x, y, bw, 46, c.pre, COL.model, { textSize: 15 }), box(s, x2, y, bw, 46, c.post, COL.model, { textSize: 15 }),
        arrow(s, c.x + bw + 2, y + 23, x2 - 2, y + 23, COL.model),
        label(s, c.x + bw / 2, y - 16, c.stage[0], { size: 14, color: C.GREY_B }), label(s, x2 + bw / 2, y - 16, c.stage[1], { size: 14, color: C.GREY_B }),
        s.cell(hidden({ x: c.x + 8, y: y + 58, w: bw - 16, h: c.d1[1], radius: 8, fill: c.d1[2], fillOpacity: 0.22, stroke: c.d1[2], text: '', textSize: 14 })),
        s.cell(hidden({ x: x2 + 8, y: y + 58, w: bw - 16, h: c.d2[1], radius: 8, fill: c.d2[2], fillOpacity: 0.22, stroke: c.d2[2], text: '', textSize: 14 })),
        label(s, c.x + bw / 2, y + 80, c.d1[0], { size: 14, color: c.d1[2] }), label(s, x2 + bw / 2, y + 80, c.d2[0], { size: 14, color: c.d2[2] }),
        label(s, c.x + 135, 470, c.title, { size: 16, color: C.WHITE }),
      ];
      return g;
    });
    const prompt = box(s, 805, 52, 125, 46, 'prompt', COL.model, { textSize: 15, dash: [5, 4] });
    const promptSub = label(s, 795, 75, 'zero- / few-shot', { size: 13, color: C.GREY_B, align: 'right' });
    const promptArrow = arrow(s, 787, 150, 812, 100, COL.model, { dash: [5, 4] });
    const all = G.flat().concat([prompt, promptSub, promptArrow]);
    const foot = label(s, 480, 512, '', { size: 16, color: C.GREY_A });
    const focus = (t, k) => { G.forEach((g, i) => t.to(g, { opacity: i === k ? 1 : 0.22 }, { dur: 0.5 })); t.to([prompt, promptSub, promptArrow], { opacity: k === 2 ? 1 : 0.22 }, { dur: 0.5 }); };

    s.step('Three ways to pre-train. Each first trains a network on one task (left box), then adapts it to the task you care about (right box). The blocks under the boxes are the data, drawn to scale by how much there usually is.', t => {
      t.fadeIn(all, { lag: 0.01 });
    });
    s.step('<b>(a) Unsupervised.</b> The network first learns from <span style="color:#58C4DD">unlabeled</span> data with a criterion that has nothing to do with any task, such as reconstructing its input layer by layer. That gives a good starting point, and the real training on <span style="color:#F0AC5F">labeled</span> data still has most of the work to do.', t => {
      focus(t, 0);
    });
    s.step('<b>(b) Supervised.</b> Train on one labeled task, then move the network to a related one and tune it there. It is ordinary supervised learning twice, and it needs labels for both tasks, which become expensive as networks grow.', t => {
      focus(t, 1);
    });
    s.step('<b>(c) Self-supervised.</b> The labels are made from the text itself, for instance by hiding a word and asking for it back, so there is no limit on the data. The pre-trained model is then fine-tuned on a little labeled data, or simply <b>prompted</b> with no further training at all.', t => {
      focus(t, 2); t.then(0.1).indicate(prompt);
    });
    s.step('Almost every current language model is made the third way, and the rest of the book is about it: what the self-supervised task should be (Sections 1.2 and 1.3) and how to adapt the result (Section 1.4 and Chapters 3 and 4).', t => {
      t.to(all, { opacity: 1 }, { dur: 0.5 }).set(foot, { text: 'the rest of the book: (c)' }).fadeIn(foot);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: two ways to adapt (1.2)-(1.4), prompting
  function sceneAdapt() {
    const s = new Scene('#s-adapt');
    const words = ['I', 'love', 'the', 'food', 'here', '.', 'It’s', 'amazing', '!'];
    const R = row(s, words, { y: 30, w: 76, gap: 6, cx: 480 });
    const L = { enc: box(s, 60, 120, 360, 50, 'Encode_{θ̂}', COL.model, { font: 'serif', textSize: 22 }),
      H: s.cell(hidden({ x: 90, y: 196, w: 300, h: 28, radius: 4, fill: COL.h, fillOpacity: 0.25, stroke: COL.h, text: 'H = h_{0} … h_{m}', font: 'math', textSize: 17, textColor: COL.h })),
      cls: box(s, 150, 250, 180, 44, 'Classify_{ω}', COL.model, { font: 'math', textSize: 20 }) };
    const a1 = [arrow(s, 240, 72, 240, 116), arrow(s, 240, 172, 240, 192), arrow(s, 240, 226, 240, 246), arrow(s, 240, 296, 240, 318)];
    const lab1 = label(s, 240, 520, 'fine-tuning (1.3)', { size: 16, color: C.WHITE });
    const clsBars = bars(s, [['positive', 0.91], ['negative', 0.03], ['neutral', 0.06]], { x: 180, y: 330, scale: 200, gold: 'positive' });
    const lock = label(s, 240, 470, '', { size: 17, color: COL.helper, font: 'serif' });
    const R2 = { lm: box(s, 540, 120, 360, 50, 'large language model  Pr_{θ̂}', COL.model, { font: 'serif', textSize: 20 }) };
    const imCell = s.cell(hidden({ x: 836, y: 76, w: 64, h: 32, radius: 6, text: 'I’m ___', font: 'sans', textSize: 15, stroke: COL.cur, textColor: COL.cur }));
    const a2 = [arrow(s, 720, 72, 720, 116), arrow(s, 720, 172, 720, 196)];
    const lab2 = label(s, 720, 520, 'prompting', { size: 16, color: C.WHITE });
    const lmBars = bars(s, [['happy', 0.41], ['glad', 0.12], ['so', 0.09], ['hungry', 0.05], ['sad', 0.02]], { x: 680, y: 210, scale: 300, gold: 'happy' });
    const map = label(s, 720, 380, '', { size: 15, color: C.GREY_A });
    const promptLines = ['Assume that the polarity of a text is a label chosen from', '{positive, negative, neutral}. Identify the polarity of the input.',
      'Input: The weather here is wonderful.', 'Polarity: Positive', 'Input: I love the food here. It’s amazing', 'Polarity: ___'];
    const pl = promptLines.map((t, i) => s.text(hidden({ x: 520, y: 250 + i * 26, text: t, size: 14, font: 'sans', color: i === 5 ? COL.cur : i === 2 || i === 4 ? COL.x : i === 3 ? COL.y : C.GREY_A })));
    const sep = s.line(hidden({ x1: 480, y1: 110, x2: 480, y2: 500, color: '#2a2e3a', width: 1.5 }));
    const promptHdr = label(s, 520, 222, 'the prompt, as the model reads it (it writes after “Polarity:”)', { size: 13, color: C.GREY_B, align: 'left' });
    const prevL = s.cell(hidden({ x: 96, y: 330, w: 288, h: 66, radius: 8, stroke: COL.model, dash: [5, 4], text: 'distribution over {pos, neg, neu}', font: 'sans', textSize: 14, textColor: C.GREY_B }));
    const prevR = s.cell(hidden({ x: 576, y: 204, w: 288, h: 66, radius: 8, stroke: COL.model, dash: [5, 4], text: 'next-word completion / prompt answer', font: 'sans', textSize: 14, textColor: C.GREY_B }));

    s.step('One review, two ways to get its polarity out of a pre-trained model. On the left the model is an encoder and a small classifier is put on top. On the right the model is a generator and the question is asked in words. (Probabilities on this stage are invented for the picture.)', t => {
      t.fadeIn([R.cells, L.enc, L.H, L.cls, a1, lab1, R2.lm, a2, lab2, sep, prevL, prevR], { lag: 0.01 });
    });
    s.step('<b>Fine-tuning.</b> The pre-trained encoder turns the tokens into vectors <span class="c-u"><b>H</b></span> (1.2). A new network Classify<sub><i>ω</i></sub> reads them and returns a distribution over the three labels (1.3), and the largest entry is the answer (1.4): positive.', t => {
      t.fadeOut(prevL, { dur: 0.25 }).indicate(L.enc).then(0.1).indicate(L.H).then(0.1).indicate(L.cls).then(0.1); grow(t, clsBars);
    });
    s.step('The encoder’s parameters <i>θ̂</i> were never trained on polarity and the classifier’s <i>ω</i> start at random, so the pair is trained on labeled reviews. Either both move, giving <i>ω̃</i> and <i>θ̃</i>, or <i>θ̂</i> is frozen and only <i>ω</i> learns. The labeled set can be small.', t => {
      t.set(lock, { text: 'train ω̃ and θ̃, or freeze θ̂ and train ω' }).fadeIn(lock).indicate(L.cls);
    });
    s.step('<b>Prompting.</b> A language model was trained only to continue text. Append “I’m” and ask for the next word. If the completion is <i>happy</i>, <i>glad</i> or another positive word, call the review positive. No parameter changes.', t => {
      t.fadeOut(prevR, { dur: 0.25 }).fadeIn(imCell).then(0.2).indicate(R2.lm); grow(t, lmBars);
      t.set(map, { text: 'happy, glad, … → positive' }).fadeIn(map);
    });
    s.step('A stronger model can follow an instruction and learn from examples placed in the prompt: here one <b>demonstration</b> precedes the real input. This is <b>in-context learning</b>, and Chapter 3 is about it. Fine-tuning comes back in Chapter 4, where it teaches models to follow instructions at all.', t => {
      t.fadeOut([lmBars, map, imCell, a2[1]], { dur: 0.3 }).then().fadeIn(promptHdr).fadeIn(pl, { lag: 0.12 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: the decoder-only loss (1.5)-(1.7)
  function sceneClm() {
    const VAR = { i: COL.cur, p: COL.model, x: COL.x, loss: COL.loss, 'θ': COL.model };
    const s = new Scene('#s-clm', { code: { title: 'Loss (1.5) for one sequence', lang: 'py', vars: VAR, lines: [
      ['1', 'loss ← 0'],
      ['2', 'for i in 0 … m−1:'],
      ['3', '  p ← Pr_θ(· | x[0..i])'],
      ['4', '  loss ← loss − log p[x[i+1]]'],
      ['5', 'θ̂ ← argmin over θ of Σ loss   (1.6)'],
    ] } });
    const words = ['⟨s⟩', 'The', 'early', 'bird', 'catches', 'the', 'worm'];
    const R = row(s, words, { y: 40, w: 92, gap: 12, cx: 480, size: 17 });
    const idx = words.map((_, i) => label(s, R.cx(i), 94, `x_{${i}}`, { font: 'math', size: 16, color: C.GREY_B }));
    const P = [
      [['The', 0.22], ['A', 0.14], ['I', 0.10], ['It', 0.08], ['We', 0.05]],
      [['cat', 0.07], ['first', 0.06], ['early', 0.04], ['best', 0.03], ['new', 0.03]],
      [['bird', 0.41], ['morning', 0.22], ['days', 0.09], ['years', 0.05], ['stages', 0.04]],
      [['catches', 0.63], ['gets', 0.18], ['is', 0.04], ['flies', 0.03], ['sings', 0.02]],
      [['the', 0.71], ['a', 0.12], ['its', 0.05], ['worms', 0.03], ['up', 0.01]],
      [['worm', 0.58], ['worms', 0.14], ['bug', 0.05], ['fish', 0.03], ['day', 0.02]],
    ];
    const ctxBox = s.cell(hidden({ x: R.x0 - 6, y: 34, w: 100, h: 48, radius: 8, stroke: COL.x, fill: COL.x, fillOpacity: 0.1, text: '' }));
    const target = s.cell(hidden({ x: 0, y: 34, w: 104, h: 48, radius: 8, stroke: COL.cur, lineWidth: 2.5, text: '' }));
    const head = label(s, 250, 140, '', { size: 16, color: COL.model, font: 'math' });
    const B = P.map((items, i) => bars(s, items, { x: 160, y: 168, pitch: 32, scale: 340, gold: words[i + 1] }));
    const term = label(s, 640, 230, '', { size: 22, color: COL.loss, font: 'math', align: 'left' });
    const termSub = label(s, 640, 262, '', { size: 14, color: C.GREY_B, align: 'left' });
    const slots = range(6).map(i => s.cell(hidden({ x: 70 + i * 112, y: 430, w: 94, h: 40, radius: 6, stroke: COL.loss, textColor: COL.loss, text: '', font: 'sans', textSize: 16 })));
    const slotLab = range(6).map(i => label(s, 117 + i * 112, 486, `i = ${i}`, { size: 13, color: C.GREY_C }));
    const plus = range(5).map(i => label(s, 176 + i * 112, 450, '+', { size: 18, color: COL.loss }));
    const total = label(s, 770, 450, '', { size: 20, color: COL.loss, align: 'left', font: 'math' });
    const chain = label(s, 480, 520, '', { size: 16, color: C.GREY_A });
    const decBox = box(s, R.x0, 218, R.right - R.x0, 56, 'Decoder_{θ}  (causal mask: position i reads x_{0} … x_{i} only)', COL.model, { font: 'math', textSize: 18 });
    const decIn = range(6).map(i => arrow(s, R.cx(i), 114, R.cx(i), 212, COL.x));
    const decOut = range(6).map(i => arrow(s, R.cx(i), 278, 117 + i * 112, 424, COL.model));
    const decHint = label(s, 480, 516, 'each position i predicts x_{i+1} and adds −log Pr_{θ}(x_{i+1} | x_{0}…x_{i}) to the loss', { size: 16, color: C.GREY_A, font: 'math' });
    const overview = [decBox, decIn, decOut, decHint];
    let sum = 0;

    s.step('A decoder-only model reads a sequence from left to right. Its loss on “The early bird catches the worm” is a sum with one term per position: at each position the model predicts the next token, and the term is how surprised it was by the real one.', { hl: ['1'], tok: ['loss'], watch: { loss: '0' } }, t => {
      range(6).forEach(i => t.set(slots[i], { text: `−log p_{${i + 1}}` }));
      t.fadeIn([R.cells, idx, overview, slots, slotLab, plus], { lag: 0.01 });
    });
    P.forEach((items, i) => {
      const gold = words[i + 1], pg = items.find(([w]) => w === gold)[1], nl = -Math.log(pg), s0 = sum;
      sum += nl;
      const top = items[0][0] === gold;
      const cap = `<b><i>i</i> = ${i}.</b> The model has read <span class="c-q">${words.slice(0, i + 1).join(' ')}</span> and gives a <span class="c-t">distribution over the next token</span>. The real next token is <span class="c-r">${gold}</span>, with probability ${f2(pg)}${top ? '' : `, not the model’s first choice`}. Its term is −log ${f2(pg)} = <span class="c-bad">${f3(nl)}</span>.`;
      s.step(cap, { hl: ['2', '3'], tok: ['i', 'x'], watch: { i, loss: f3(s0) }, trace: '' }, t => {
        if (i === 0) { t.fadeOut(overview, { dur: 0.25 }); range(6).forEach(k => t.set(slots[k], { text: '' })); }
        if (i > 0) t.fadeOut(B[i - 1], { dur: 0.25 }).fadeOut([term, termSub], { dur: 0.25 });
        t.to(ctxBox, { w: (i + 1) * (R.w + R.gap) - R.gap + 12, opacity: 1 }, { dur: 0.5 });
        t.set(target, { x: R.cx(i + 1) - 52 }).fadeIn(target, { dur: 0.3 });
        t.set(head, { text: `p^{θ}_{${i + 1}} = Pr_{θ}(· | x_{0} … x_{${i}})` }).fadeIn(head, { dur: 0.3 }).mark();
        t.hl(['3']).tok(['p', 'θ', 'x']).watch({ i, loss: f3(s0), 'p[x[i+1]]': f2(pg) });
        grow(t, B[i]); t.mark();
        t.hl(['4']).tok(['loss', 'p', 'x', 'i']).watch({ i, loss: f3(sum) });
        t.trace(`${s.v('loss')} ← ${s.v('loss', f3(s0))} − log ${s.v('p', f2(pg))} = ${s.v('loss', f3(sum))}`);
        t.set(term, { text: `−log ${f2(pg)} = ${f3(nl)}` }).set(termSub, { text: `LogCrossEntropy(p^{θ}_{${i + 1}}, p^{gold}_{${i + 1}})` }).fadeIn([term, termSub], { dur: 0.3 });
        t.set(slots[i], { text: f3(nl) }).indicate(slots[i], { color: COL.loss });
      });
    });
    s.step(`Add the six terms: the sequence’s loss is <span class="c-bad">${f3(sum)}</span>. Because −log turns a product into a sum, this is also −log Pr(<b>x</b>) by the chain rule, so minimising the loss over a corpus (1.6) is maximum likelihood (1.7): Pr(<b>x</b>) = e<sup>−${f2(sum)}</sup> = ${Math.exp(-sum).toFixed(5)}.`, { hl: ['5'], tok: ['loss', 'θ'], watch: { loss: f3(sum) }, trace: '' }, t => {
      t.fadeOut([B[5], term, termSub, target, head], { dur: 0.3 });
      t.set(total, { text: `= ${f3(sum)}` }).fadeIn(total);
      t.set(chain, { text: `−log Pr(x) = −log Pr(x_{1}|x_{0}) − … − log Pr(x_{6}|x_{0}…x_{5}) = ${f3(sum)}` }).fadeIn(chain);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: masked language modelling (1.10)-(1.12)
  function sceneMlm() {
    const VAR = { A: COL.cur, x: COL.x, xbar: COL.loss, P: COL.model, loss: COL.loss };
    const s = new Scene('#s-mlm', { code: { title: 'Masked language modelling, one sequence', lang: 'py', vars: VAR, lines: [
      ['1', 'A ← some positions of x (BERT: 15%)'],
      ['2', 'xbar ← x;  xbar[i] ← [MASK] for i in A'],
      ['3', 'P ← Softmax_W(Encoder_θ(xbar))'],
      ['4', 'loss ← − Σ over i in A of log P[i][x[i]]'],
    ] } });
    const words = ['[CLS]', 'The', 'early', 'bird', 'catches', 'the', 'worm'];
    const X = row(s, words, { y: 30, w: 96, gap: 12, size: 17 });
    const xl = label(s, X.x0 - 14, 48, 'x', { font: 'math', size: 22, color: COL.x, align: 'right' });
    const idx = words.map((_, i) => label(s, X.cx(i), 84, String(i), { size: 13, color: C.GREY_C }));
    const bw = words.map((w, i) => (i === 2 || i === 6 ? '[MASK]' : w));
    const Xb = row(s, bw, { y: 120, w: 96, gap: 12, size: 17 });
    Xb.cells.forEach((c, i) => { if (i === 2 || i === 6) { c.p0.stroke = c.cur.stroke = COL.loss; c.p0.textColor = c.cur.textColor = COL.loss; } });
    const xbl = label(s, X.x0 - 14, 138, 'x̄', { font: 'math', size: 22, color: COL.loss, align: 'right' });
    const sel = [2, 6].map(i => s.cell(hidden({ x: X.cx(i) - 52, y: 24, w: 104, h: 48, radius: 8, stroke: COL.cur, lineWidth: 2.5, text: '' })));
    const enc = box(s, X.x0, 196, X.right - X.x0, 52, 'Encoder_{θ}  (every position reads every position)', COL.model, { font: 'math', textSize: 19 });
    const arcs = s.custom((ctx, q) => {
      ctx.strokeStyle = COL.attn; ctx.lineWidth = 2;
      [0, 1, 3, 4, 5, 6].forEach(j => { const x1 = X.cx(j), x2 = X.cx(2), h = 18 + Math.abs(j - 2) * 9; ctx.globalAlpha = q.opacity * (j === 6 ? 0.6 : 1);
        ctx.beginPath(); ctx.moveTo(x1, 160); ctx.bezierCurveTo(x1, 160 + h, x2, 160 + h, x2, 160); ctx.stroke(); });
    }, { opacity: 0 });
    const outs = [2, 6].map((i, k) => bars(s, k ? [['worm', 0.52], ['worms', 0.11], ['bug', 0.06]] : [['early', 0.38], ['first', 0.12], ['young', 0.07]],
      { x: X.cx(i) - (k ? 70 : 10), y: 300, pitch: 30, scale: 160, gold: words[i] }));
    const up = [2, 6].map(i => arrow(s, X.cx(i), 250, X.cx(i), 290, COL.model));
    const lossT = label(s, 480, 450, '', { size: 19, color: COL.loss, font: 'math' });
    const note = label(s, 480, 500, '', { size: 16, color: C.GREY_A });
    const mlmQ = [2, 6].map(i => label(s, X.cx(i), 312, '?', { size: 22, color: COL.gold, font: 'sans' }));

    s.step('A masked language model sees the whole sentence at once, both sides of every word. To give it something to predict, some words are hidden and it is asked for them back.', { hl: [], tok: [] }, t => {
      t.fadeIn([X.cells, xl, idx, enc, up, mlmQ], { lag: 0.01 });
    });
    s.step('Choose the positions to hide: 𝒜(<b>x</b>) = {2, 6}, the words <i>early</i> and <i>worm</i>. BERT picks 15% of the positions at random; this example picks two by hand, as the book does.', { hl: ['1'], tok: ['A', 'x'], watch: { A: '{2, 6}' } }, t => {
      t.fadeIn(sel, { lag: 0.2 }).indicate(sel);
    });
    s.step('Replace them by the symbol <span class="c-bad">[MASK]</span>. The result <b>x̄</b> is the only thing the model will see.', { hl: ['2'], tok: ['xbar', 'x', 'A'] }, t => {
      t.fadeIn([Xb.cells, xbl], { lag: 0.02 }).then(0.1).indicate([Xb.cells[2], Xb.cells[6]], { color: COL.loss });
    });
    s.step('The encoder reads <b>x̄</b> with no causal mask. Position 2 can use <i>The</i> on its left and <i>bird catches the</i> on its right, which a left-to-right model could not. (The pink arcs show what position 2 reads; position 6 is a [MASK] and tells it nothing.)', { hl: ['3'], tok: ['P', 'xbar'] }, t => {
      t.indicate(enc, { color: COL.model }).then(0.1).fadeIn(arcs, { dur: 0.6 });
    });
    s.step('The softmax layer gives a distribution at every position, but only the hidden ones are scored. The model puts 0.38 on <i>early</i> and 0.52 on <i>worm</i>.', { hl: ['3'], tok: ['P'] }, t => {
      t.fadeOut(mlmQ, { dur: 0.2 }); grow(t, outs[0]); grow(t, outs[1]);
    });
    s.step(`The loss is the negative of (1.12): −log 0.38 − log 0.52 = <span class="c-bad">${f3(-Math.log(0.38) - Math.log(0.52))}</span>. The five visible positions add nothing, since copying a visible word teaches nothing. Note that <i>early</i> and <i>worm</i> are predicted separately: neither prediction knows what the other guessed.`, { hl: ['4'], tok: ['loss', 'P', 'A', 'x'], trace: '' }, t => {
      t.set(lossT, { text: `loss = −log Pr_{2}(early | x̄) − log Pr_{6}(worm | x̄) = ${f3(-Math.log(0.38) - Math.log(0.52))}` }).fadeIn(lossT);
      t.trace(`${s.v('loss')} = −log ${s.v('P', '0.38')} − log ${s.v('P', '0.52')} = ${s.v('loss', f3(-Math.log(0.38) - Math.log(0.52)))}`);
      t.set(note, { text: 'and [MASK] appears in training only, never in real text' }).fadeIn(note, { delay: 0.6 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: three attention masks (Fig. 1.3)
  function sceneMasks() {
    const VAR = { order: COL.x, rank: COL.x, i: COL.cur, j: COL.kv, M: COL.attn };
    const s = new Scene('#s-masks', { code: { title: 'An attention mask from a prediction order', lang: 'py', vars: VAR, lines: [
      ['1', 'rank[order[k]] ← k   for k in 0 … m'],
      ['2', 'for i in 0 … m:            # row: the position reading'],
      ['3', '  for j in 0 … m:          # column: the position read'],
      ['4', '    M[i][j] ← 0 if rank[j] ≤ rank[i] else −∞'],
      ['5', 'out ← Softmax(Q Kᵀ / √d + M) V'],
    ] } });
    const n = 5, cs = 54, gx = 300, gy = 120;
    const cell = (i, j) => s.cell({ x: gx + j * (cs + 6), y: gy + i * (cs + 6), w: cs, h: cs, radius: 4, stroke: COL.loss, strokeOpacity: 0.55, fill: COL.attn, fillOpacity: 0, text: '', opacity: 0 });
    const M = range(n).map(i => range(n).map(j => cell(i, j)));
    const rowL = range(n).map(i => label(s, gx - 30, gy + i * (cs + 6) + cs / 2, `x_{${i}}`, { font: 'math', size: 19, color: COL.x }));
    const colL = range(n).map(j => label(s, gx + j * (cs + 6) + cs / 2, gy - 22, `x_{${j}}`, { font: 'math', size: 19, color: COL.x }));
    const rowNote = range(n).map(i => label(s, gx - 30, gy + i * (cs + 6) + cs / 2 + 20, '', { size: 12, color: COL.loss }));
    const expr = range(n).map(i => label(s, 630, gy + i * (cs + 6) + cs / 2, '', { font: 'math', size: 18, color: C.GREY_A, align: 'left' }));
    const title = label(s, 480, 40, '', { size: 18, color: C.WHITE });
    const key = label(s, 480, 470, 'pink: row i reads column j        dark: blocked (−∞ in the mask)', { size: 14, color: C.GREY_B });
    const curRow = s.cell(hidden({ x: gx - 6, y: gy - 6, w: n * (cs + 6) + 6, h: cs + 12, radius: 6, stroke: COL.cur, lineWidth: 2.5, text: '' }));
    const ordT = label(s, 140, 300, '', { size: 18, color: COL.x, font: 'math' });
    const rankT = label(s, 140, 340, '', { size: 15, color: C.GREY_B });
    const allow = (t, m, o = {}) => range(n).forEach(i => range(n).forEach(j => t.to(M[i][j], { fillOpacity: m[i][j] ? 0.85 : 0, strokeOpacity: m[i][j] ? 0 : 0.55 }, Object.assign({ dur: 0.4 }, o))));
    const fromOrder = (ord, strict) => { const r = []; ord.forEach((p, k) => { r[p] = k; }); return range(n).map(i => range(n).map(j => (strict ? r[j] < r[i] : r[j] <= r[i]))); };
    const sub = list => list.map(j => `e_{${j}}`).join(', ');
    const causal = fromOrder([0, 1, 2, 3, 4]);

    s.step('Fig. 1.3, part (a): causal language modelling. Row <i>i</i> is the position doing the reading and column <i>j</i> the position read. Each row sees itself and everything to its left, so the rows give Pr(<i>x</i><sub>1</sub>|<b>e</b><sub>0</sub>), Pr(<i>x</i><sub>2</sub>|<b>e</b><sub>0</sub>, <b>e</b><sub>1</sub>), and so on.', { hl: ['4'], tok: ['M'] }, t => {
      t.set(title, { text: '(a) causal LM · order x_{0} → x_{1} → x_{2} → x_{3} → x_{4}' });
      range(n).forEach(i => t.set(expr[i], { text: i ? `Pr(x_{${i}} | ${sub(range(i))})` : 'Pr(x_{0}) = 1' }));
      allow(t, causal, { dur: 0 });
      t.fadeIn([M.flat(), rowL, colL, expr, title, key], { dur: 0.6 });
    });
    s.step('(b) Masked language modelling. Every row reads every column: the mask is all pink. What hides <i>x</i><sub>1</sub> and <i>x</i><sub>3</sub> is in the input, where they were replaced by [MASK], so the predictions at rows 1 and 3 read <b>e</b><sub>mask</sub> there.', { hl: [], tok: [] }, t => {
      t.fadeOut([title, expr], { dur: 0.3 }).then();
      t.set(title, { text: '(b) masked LM · input x_{0}, [MASK], x_{2}, [MASK], x_{4}' });
      [0, 2, 4].forEach(i => t.set(expr[i], { text: '1   (visible, not predicted)' }));
      [1, 3].forEach(i => t.set(expr[i], { text: `Pr(x_{${i}} | e_{0}, e_{mask}, e_{2}, e_{mask}, e_{4})` }));
      [1, 3].forEach(i => t.set(rowNote[i], { text: 'masked' }));
      allow(t, range(n).map(() => range(n).map(() => true)));
      t.fadeIn([title, expr, rowNote[1], rowNote[3]], { dur: 0.4 });
    });
    const order = [0, 4, 2, 1, 3], rank = []; order.forEach((p, k) => { rank[p] = k; });
    const perm = fromOrder(order);
    s.step('(c) Permuted language modelling keeps the tokens in place and changes only the <b>order of prediction</b>, here <i>x</i><sub>0</sub> → <i>x</i><sub>4</sub> → <i>x</i><sub>2</sub> → <i>x</i><sub>1</sub> → <i>x</i><sub>3</sub>. Line 1 turns the order into a rank per position: <i>x</i><sub>4</sub> is predicted second, so rank[4] = 1.', { hl: ['1'], tok: ['order', 'rank'], watch: { order: '0 4 2 1 3', rank: '0 3 2 4 1' } }, t => {
      t.fadeOut([title, expr, rowNote], { dur: 0.3 }).then();
      allow(t, range(n).map(() => range(n).map(() => false)), { dur: 0.4 });
      t.set(title, { text: '(c) permuted LM · order x_{0} → x_{4} → x_{2} → x_{1} → x_{3}' }).fadeIn(title, { dur: 0.3 });
      t.set(ordT, { text: 'x_{0} → x_{4} → x_{2} → x_{1} → x_{3}' }).set(rankT, { text: 'rank:  0, 3, 2, 4, 1' }).fadeIn([ordT, rankT]);
    });
    [0, 4, 2, 1, 3].forEach(i => {
      const seen = range(n).filter(j => perm[i][j]), before = seen.filter(j => j !== i).sort((a, b) => rank[a] - rank[b]);
      const ex = i === 0 ? 'Pr(x_{0}) = 1' : `Pr(x_{${i}} | ${sub(before)})`;
      s.step(`Row ${i}: rank[${i}] = ${rank[i]}. Column <i>j</i> is open when rank[<i>j</i>] ≤ ${rank[i]}, which is ${seen.map(j => `<i>x</i><sub>${j}</sub>`).join(', ')}. So the row computes ${i === 0 ? 'nothing to predict: Pr(<i>x</i><sub>0</sub>) = 1' : `Pr(<i>x</i><sub>${i}</sub> | ${before.map(j => `<b>e</b><sub>${j}</sub>`).join(', ')})`}${i === 1 ? ', the example of p. 12: <i>x</i><sub>3</sub> is blocked because it comes later in the order' : ''}${i === 3 ? '. The last token in the order sees everything, on both sides' : ''}.`,
        { hl: ['2', '3', '4'], tok: ['i', 'j', 'rank', 'M'], watch: { i, 'rank[i]': rank[i] }, trace: '' }, t => {
          t.set(curRow, { y: gy + i * (cs + 6) - 6 }).fadeIn(curRow, { dur: 0.25 });
          t.trace(range(n).map(j => `j=${j}: ${s.v('rank', 'rank[' + j + ']=' + rank[j])} ${rank[j] <= rank[i] ? '≤' : '>'} ${rank[i]} → ${perm[i][j] ? s.v('M', '0') : '−∞'}`).join('<br>'));
          range(n).forEach(j => t.to(M[i][j], { fillOpacity: perm[i][j] ? 0.85 : 0, strokeOpacity: perm[i][j] ? 0 : 0.55 }, { dur: 0.3, delay: j * 0.12 }));
          t.then(0.1).set(expr[i], { text: ex }).fadeIn(expr[i], { dur: 0.3 });
        });
    });
    s.step('This is Fig. 1.3(c) cell for cell. The same Transformer, given this mask, trains on the factorisation (1.14) with no reordering of the input: the positional embeddings keep each token where it is. A new random order is drawn for each training sequence.', { hl: ['5'], tok: ['M'], watch: {}, trace: '' }, t => {
      t.fadeOut(curRow, { dur: 0.3 }).indicate(title);
    });
    const query = fromOrder(order, true);
    s.step('One catch the figure hides: the diagonal. Row 1 is labelled Pr(<i>x</i><sub>1</sub> | …) yet reads its own cell, which holds <i>x</i><sub>1</sub>. A row that predicts a token must not read it. XLNet therefore runs a second <b>query stream</b> whose mask is this one with the diagonal removed (Yang et al., 2019). A causal LM avoids the issue by letting row <i>i</i> predict <i>x</i><sub><i>i</i>+1</sub>.', { hl: ['4'], tok: ['M'], trace: '' }, t => {
      range(n).forEach(i => t.to(M[i][i], { fillOpacity: query[i][i] ? 0.85 : 0, strokeOpacity: 0.9, stroke: COL.cur }, { dur: 0.5, delay: 0.1 * i }));
      t.set(key, { text: 'query stream: rank[j] < rank[i] strictly, so the yellow-ringed diagonal is closed' });
      t.trace(`query stream: ${s.v('M', 'M[i][j]')} ← 0 if ${s.v('rank', 'rank[j]')} &lt; ${s.v('rank', 'rank[i]')}`);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: encoders as classifiers — NSP and ELECTRA
  function sceneClassifiers() {
    const s = new Scene('#s-classifiers');
    const nsp = ['[CLS]', 'It', 'is', 'raining', '.', '[SEP]', 'I', 'need', 'an', 'umbrella', '.', '[SEP]'];
    const N = row(s, nsp, { y: 350, w: 66, gap: 6, size: 14 });
    N.cells.forEach((c, i) => { if (i === 0) { c.p0.stroke = c.cur.stroke = c.p0.textColor = c.cur.textColor = COL.cur; } });
    const encN = box(s, N.x0, 260, N.right - N.x0, 50, 'Encoder', COL.model);
    const hrow = range(12).map(i => label(s, N.cx(i), 236, `h_{${i}}`, { font: 'math', size: 16, color: i ? COL.h : COL.cur }));
    const sm = box(s, N.cx(0) - 50, 160, 100, 36, 'Softmax', COL.model, { textSize: 15 });
    const ar = [arrow(s, N.cx(0), 224, N.cx(0), 200), arrow(s, N.cx(0), 158, N.cx(0), 130)];
    const verdict = label(s, N.cx(0) + 70, 118, 'IsNext', { size: 20, color: COL.gold, align: 'left' });
    const negWords = ['Apples', 'grow', 'on', 'trees', '.'];
    const nspAll = [N.cells, encN, hrow, sm, ar, verdict];

    const orig = ['[CLS]', 'The', 'boy', 'spent', 'hours', 'working', 'on', 'toys', '.'];
    const O = row(s, orig, { y: 40, w: 80, gap: 6, size: 15, cx: 530 });
    const lab = (txt, y, col) => label(s, O.x0 - 12, y + 18, txt, { size: 14, color: col, align: 'right' });
    const Om = row(s, orig.map((w, i) => (i === 4 || i === 7 ? '[MASK]' : w)), { y: 110, w: 80, gap: 6, size: 15, cx: 530 });
    [4, 7].forEach(i => { const c = Om.cells[i]; c.p0.stroke = c.cur.stroke = c.p0.textColor = c.cur.textColor = COL.loss; });
    const gen = box(s, O.x0, 168, O.right - O.x0, 40, 'generator: a small masked LM', COL.helper, { textSize: 15 });
    const Or = row(s, orig.map((w, i) => (i === 4 ? 'decades' : w)), { y: 230, w: 80, gap: 6, size: 15, cx: 530 });
    [4, 7].forEach(i => { const c = Or.cells[i]; c.p0.stroke = c.cur.stroke = c.p0.textColor = c.cur.textColor = COL.helper; });
    const disc = box(s, O.x0, 290, O.right - O.x0, 40, 'discriminator (the model we keep)', COL.model, { textSize: 15 });
    const tags = orig.map((_, i) => label(s, O.cx(i), 366, i === 4 ? 'replaced' : 'original', { size: 14, color: i === 4 ? COL.loss : COL.gold }));
    const sideL = [lab('original', 40, C.GREY_B), lab('masked', 110, COL.loss), lab('replaced', 230, COL.helper), lab('label', 348, COL.gold)];
    const count = label(s, 480, 430, '', { size: 17, color: C.GREY_A });
    const count2 = label(s, 480, 462, '', { size: 17, color: C.GREY_A });
    const elAll = [O.cells, Om.cells, gen, Or.cells, disc, tags, sideL, count, count2];

    s.step('An encoder can also be pre-trained as a classifier, with classes made from unlabeled text. <b>Next sentence prediction</b> (NSP), from the original BERT: pack two sentences as [CLS] Sent<sub>A</sub> [SEP] Sent<sub>B</sub> [SEP], encode, and classify <b>h</b><sub>0</sub>, the output at [CLS]: is B the sentence that really followed A?', t => {
      t.fadeIn(nspAll, { lag: 0.01 });
    });
    s.step('A negative example takes Sent<sub>B</sub> from somewhere else in the corpus. Half the training pairs are real and half are random, so the labels cost nothing. RoBERTa later found the task can be dropped with no loss downstream (p. 27).', t => {
      range(5).forEach(k => t.set(N.cells[6 + k], { text: negWords[k] }, { delay: 0.3 }));
      t.to(N.cells.slice(6, 11), { stroke: COL.helper, textColor: COL.helper }, { dur: 0.4 });
      t.set(verdict, { text: 'NotNext' }, { delay: 0.4 }).indicate(verdict, { delay: 0.4 });
    });
    s.step('<b>ELECTRA</b> classifies every token instead. Start from a sentence and mask a few positions, as for masked language modelling.', t => {
      t.fadeOut(nspAll, { dur: 0.4 }).then();
      t.fadeIn([O.cells, sideL[0]], { lag: 0.02 }).then(0.2).fadeIn([Om.cells, sideL[1]], { lag: 0.02 });
    });
    s.step('A small <span style="color:#ECABC1">generator</span>, itself a masked language model, fills the holes by sampling. It wrote <i>decades</i> for <i>hours</i>, which changes the sentence, and <i>toys</i> for <i>toys</i>, which by chance does not.', t => {
      t.fadeIn(gen).then(0.2).fadeIn([Or.cells, sideL[2]], { lag: 0.03 }).indicate([Or.cells[4], Or.cells[7]]);
    });
    s.step('The <span class="c-t">discriminator</span> labels each token <i>original</i> or <i>replaced</i>. The second sampled word is labelled <i>original</i>, because it is the same word that was there: the question is “does this token differ from the real text”, not “did the generator touch it”.', t => {
      t.fadeIn(disc).then(0.2).fadeIn([tags, sideL[3]], { lag: 0.05 }).indicate(tags[7], { color: COL.gold });
    });
    s.step('Why bother: the masked LM learns from the 2 hidden positions of this sentence, the discriminator from all 9. Both networks are trained together and only the discriminator is kept. Clark et al. (2020) report it matches a masked LM with a fraction of the compute.', t => {
      t.set(count, { text: 'generator loss: 2 positions (the masked ones)' }).set(count2, { text: 'discriminator loss: all 9 positions' }).fadeIn([count, count2], { lag: 0.3 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: encoder-decoder pre-training (1.2.3, Fig. 1.4)
  // A line of tokens laid out by their measured widths, centred on cx; `words` and `cols` are swapped with t.set.
  function tokline(s, cx, y, size = 15) {
    return s.custom((ctx, q) => {
      const ws = q.words || [], gap = 11;
      ctx.font = `${size}px ${Companion.FONT.sans}`;
      const wd = ws.map(w => ctx.measureText(w).width), tot = wd.reduce((a, v) => a + v, 0) + gap * Math.max(0, ws.length - 1);
      let x = cx - tot / 2;
      ws.forEach((w, k) => { drawRich(ctx, w, x, y, { size, font: 'sans', color: (q.cols && q.cols[k]) || q.color }); x += wd[k] + gap; });
    }, { words: [], cols: [], color: C.WHITE, opacity: 0 });
  }
  function sceneEncDec() {
    const s = new Scene('#s-encdec');
    const enc = box(s, 40, 250, 400, 54, 'Encoder', COL.model), dec = box(s, 500, 250, 420, 54, 'Decoder', COL.model);
    const link = arrow(s, 442, 277, 498, 277, COL.model, { width: 3 });
    const E = tokline(s, 240, 336), Din = tokline(s, 710, 336), Dout = tokline(s, 710, 216);
    const eL = label(s, 240, 370, 'encoder input', { size: 13, color: C.GREY_C }), dL = label(s, 710, 370, 'decoder input', { size: 13, color: C.GREY_C });
    const oL = label(s, 710, 186, 'decoder output (what is scored)', { size: 13, color: C.GREY_C });
    const head = label(s, 480, 34, '', { size: 18, color: C.WHITE });
    const lossT = label(s, 710, 156, '', { size: 15, color: COL.loss });
    const t5 = [
      ['[CLS] Translate from Chinese to English: 你好！', '→  ⟨s⟩ Hello'],
      ['[CLS] Answer: when was Albert Einstein born?', '→  ⟨s⟩ He was born on March 14, 1879.'],
      ['[CLS] Simplify: the professor, who has published numerous papers in his field, …', '→  ⟨s⟩ The experienced professor will give a lecture next week.'],
      ['[CLS] Score the translation from English to Chinese. English: … Chinese: …', '→  ⟨s⟩ 0.81'],
    ];
    const T5 = t5.flatMap(([q, r], k) => [label(s, 90, 86 + k * 82, q, { size: 16, color: COL.x, align: 'left' }), label(s, 130, 112 + k * 82, r, { size: 16, color: COL.y, align: 'left' })]);
    const R = COL.loss, Gn = COL.y, GY = C.GREY_C, B = COL.x;
    const put = (t, line, words, cols) => t.set(line, { words, cols: cols || words.map(() => line === E ? B : Gn) });
    const parts = [enc, dec, link, E, Din, Dout, eL, dL, oL];

    s.step('An encoder-decoder model maps a source text to a target text. T5 makes every task one of these: an instruction and an input go in, and the answer comes out as text, even when the answer is a number.', t => {
      t.set(head, { text: 'text to text (T5)' }).fadeIn(head).fadeIn(T5, { lag: 0.08 });
    });
    s.step('<b>Prefix language modelling.</b> Cut a sentence in two. The encoder reads the prefix all at once; the decoder continues it word by word, like a causal language model. Any unlabeled text supplies such pairs.', t => {
      t.fadeOut(T5, { dur: 0.3 }).then();
      t.set(head, { text: 'prefix language modelling' });
      put(t, E, ['[CLS]', 'The', 'puppies', 'are', 'frolicking']);
      put(t, Din, ['⟨s⟩', 'outside', 'the', 'house']);
      put(t, Dout, ['outside', 'the', 'house', '.']);
      t.set(lossT, { text: 'loss on all 4 outputs' });
      t.fadeIn(parts, { lag: 0.03 }).fadeIn(lossT);
    });
    s.step('<b>BERT-style masking, Fig. 1.4(a).</b> The encoder reads the sentence with two words masked. The decoder’s input holds [M] everywhere except at the hidden words, and only those two outputs are scored. Little is learned per sentence.', t => {
      t.set(head, { text: 'masked encoder-decoder, BERT-style' });
      put(t, E, ['[CLS]', 'The', 'puppies', 'are', '[M]', 'outside', '[M]', 'house', '.'], [B, B, B, B, R, B, R, B, B]);
      put(t, Din, ['⟨s⟩', '[M]', '[M]', '[M]', 'frolicking', '[M]', 'the', '[M]'], [Gn, GY, GY, GY, Gn, GY, Gn, GY]);
      put(t, Dout, ['[M]', '[M]', '[M]', 'frolicking', '[M]', 'the', '[M]', '[M]'], [GY, GY, GY, Gn, GY, Gn, GY, GY]);
      t.set(lossT, { text: 'loss on the 2 green outputs only' }).indicate(lossT);
    });
    s.step('<b>Denoising autoencoding, Fig. 1.4(b).</b> Same corrupted input, but the decoder writes out the whole original sentence, and every output token is scored. This is BART’s objective.', t => {
      t.set(head, { text: 'denoising autoencoder' });
      put(t, Din, ['⟨s⟩', 'The', 'puppies', 'are', 'frolicking', 'outside', 'the', 'house']);
      put(t, Dout, ['The', 'puppies', 'are', 'frolicking', 'outside', 'the', 'house', '.']);
      t.set(lossT, { text: 'loss on all 8 outputs' }).indicate(lossT);
    });
    s.step('<b>Sentinel spans (T5).</b> Each hidden span becomes one sentinel, [X] or [Y], and the target lists only the sentinels with what they hid, closed by [Z]. The first span hid one word and the second hid two. The target is shorter than the sentence, so training is cheaper.', t => {
      t.set(head, { text: 'sentinel masking (T5)' });
      put(t, E, ['[CLS]', 'The', 'puppies', 'are', '[X]', 'outside', '[Y]', '.'], [B, B, B, B, R, B, R, B]);
      put(t, Din, ['⟨s⟩', '[X]', 'frolicking', '[Y]', 'the', 'house'], [Gn, R, Gn, R, Gn, Gn]);
      put(t, Dout, ['[X]', 'frolicking', '[Y]', 'the', 'house', '[Z]'], [R, Gn, R, Gn, Gn, R]);
      t.set(lossT, { text: 'loss on 6 outputs, sentinels included' }).indicate(lossT);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: BERT's corruption (Fig. 1.5, 1.18)
  function sceneBert() {
    const VAR = { i: COL.cur, A: COL.cur, u: C.GREY_A, xbar: COL.loss, x: COL.x, loss: COL.loss };
    const s = new Scene('#s-bert', { code: { title: 'BERT’s corruption and loss', lang: 'py', vars: VAR, lines: [
      ['1', 'for i in positions except [CLS], [SEP]:'],
      ['2', '  if rand() < 0.15:  add i to A'],
      ['3', 'xbar ← x'],
      ['4', 'for i in A:'],
      ['5', '  u ← rand()'],
      ['6', '  if u < 0.8:    xbar[i] ← [MASK]'],
      ['7', '  elif u < 0.9:  xbar[i] ← random token'],
      ['8', '  else:          xbar[i] stays x[i]'],
      ['9', 'loss ← − Σ over i in A of log Pr_i(x[i] | xbar)'],
    ] } });
    const words = ['[CLS]', 'It', 'is', 'raining', '.', '[SEP]', 'I', 'need', 'an', 'umbrella', '.', '[SEP]'];
    const X = row(s, words, { y: 40, w: 66, gap: 6, size: 14 });
    const Xb = row(s, words, { y: 150, w: 66, gap: 6, size: 14 });
    const lx = label(s, X.x0 - 10, 58, 'x', { font: 'math', size: 20, color: COL.x, align: 'right' });
    const lxb = label(s, X.x0 - 10, 168, 'x̄', { font: 'math', size: 20, color: COL.loss, align: 'right' });
    const A = [3, 6, 8, 9], U = { 3: 0.31, 8: 0.62, 9: 0.85, 6: 0.94 }, act = { 3: '[MASK]', 8: '[MASK]', 9: 'hat', 6: 'I' };
    const coin = range(12).map(i => label(s, X.cx(i), 96, '', { size: 13, color: C.GREY_B }));
    const ring = A.map(i => s.cell(hidden({ x: X.cx(i) - 36, y: 35, w: 72, h: 46, radius: 7, stroke: COL.cur, lineWidth: 2.5, text: '' })));
    const enc = box(s, X.x0, 250, X.right - X.x0, 46, 'Transformer encoder', COL.model, { textSize: 16 });
    const hl = range(12).map(i => label(s, X.cx(i), 318, `h_{${i}}`, { font: 'math', size: 15, color: COL.h }));
    const up = A.map(i => arrow(s, X.cx(i), 332, X.cx(i), 372, COL.model));
    const pred = A.map(i => label(s, X.cx(i), 390, words[i], { size: 15, color: COL.y }));
    const lossT = label(s, 480, 450, '', { size: 16, color: COL.loss, font: 'math' });
    const foot = label(s, 480, 500, '', { size: 15, color: C.GREY_A });
    const branch = { 3: '6', 8: '6', 9: '7', 6: '8' };
    const why = { 3: 'below 0.8, so the token becomes [MASK]', 8: 'below 0.8: [MASK] again', 9: 'between 0.8 and 0.9: a random token from the vocabulary, here <i>hat</i>', 6: 'above 0.9: the token is left as it was, and is still scored' };
    const intro = [
      s.custom(ctx => {
        const br = (x1, x2, col, txt) => {
          ctx.strokeStyle = col; ctx.lineWidth = 1.6;
          ctx.beginPath(); ctx.moveTo(x1, 86); ctx.lineTo(x1, 96); ctx.lineTo(x2, 96); ctx.lineTo(x2, 86); ctx.stroke();
          drawRich(ctx, txt, (x1 + x2) / 2, 114, { size: 14, font: 'sans', color: col, align: 'center' });
        };
        br(X.cx(1) - 30, X.cx(4) + 30, C.GOLD, 'Sent_{A}');
        br(X.cx(6) - 30, X.cx(10) + 30, COL.y, 'Sent_{B}');
      }, { opacity: 0 }),
      box(s, 110, 170, 220, 64, '15% selected (A)', COL.cur, { textSize: 16 }),
      arrow(s, 334, 202, 412, 152, COL.loss),
      arrow(s, 334, 202, 412, 202, COL.helper),
      arrow(s, 334, 202, 412, 252, COL.x),
      box(s, 418, 130, 410, 42, '80% → [MASK]   (12% of all tokens)', COL.loss, { textSize: 15 }),
      box(s, 418, 181, 410, 42, '10% → random token   (1.5%)', COL.helper, { textSize: 15 }),
      box(s, 418, 232, 410, 42, '10% → unchanged, still scored   (1.5%)', COL.x, { textSize: 15 }),
      label(s, 480, 330, 'then encode x̄ and predict the original token at every position in A', { size: 16, color: C.GREY_A }),
    ];

    s.step('The book’s running example (Fig. 1.5): two sentences packed as one input, [CLS] Sent<sub>A</sub> [SEP] Sent<sub>B</sub> [SEP]. BERT selects 15% of ordinary tokens and corrupts them 80/10/10.', { hl: [], tok: [] }, t => {
      t.fadeIn([X.cells, lx, intro], { lag: 0.01 });
    });
    s.step('Every ordinary token flips a coin that comes up 15% of the time. Here four are selected: <i>raining</i>, <i>I</i>, <i>an</i>, <i>umbrella</i>. Four of nine is more than the average of 1.35; the figure picks extra to show every case.', { hl: ['1', '2'], tok: ['i', 'A'], watch: { A: '{3, 6, 8, 9}' } }, t => {
      t.fadeOut(intro, { dur: 0.25 }).then(0.05).fadeIn(ring, { lag: 0.15 });
    });
    s.step('Copy <b>x</b> into <b>x̄</b>. Each selected token will now draw a second number <i>u</i> and be treated one of three ways.', { hl: ['3'], tok: ['xbar', 'x'] }, t => {
      t.fadeIn([Xb.cells, lxb], { lag: 0.02 });
    });
    [3, 8, 9, 6].forEach(i => {
      const col = i === 6 ? COL.x : i === 9 ? COL.helper : COL.loss;
      s.step(`<b><i>i</i> = ${i}</b>, <i>${words[i]}</i>: <i>u</i> = ${U[i]}, ${why[i]}.`, { hl: ['4', '5'], tok: ['i', 'u'], watch: { i, u: U[i] }, trace: '' }, t => {
        t.set(coin[i], { text: 'u = ' + U[i] }).fadeIn(coin[i], { dur: 0.3 }).mark();
        t.hl([branch[i]]).tok(['xbar', 'i']);
        t.trace(`${s.v('u', String(U[i]))} ${U[i] < 0.8 ? '< 0.8' : U[i] < 0.9 ? '< 0.9' : '≥ 0.9'} → ${s.v('xbar', 'xbar[' + i + ']')} = ${act[i]}`);
        t.set(Xb.cells[i], { text: act[i] }).to(Xb.cells[i], { stroke: col, textColor: col }, { dur: 0.3 }).indicate(Xb.cells[i], { color: col });
      });
    });
    s.step('The encoder reads <b>x̄</b>, and a softmax on <b>h</b><sub>3</sub>, <b>h</b><sub>6</sub>, <b>h</b><sub>8</sub> and <b>h</b><sub>9</sub> predicts the original token at each selected position: <i>raining</i>, <i>I</i>, <i>an</i>, <i>umbrella</i>. (The book’s figure prints <i>training</i> over <b>h</b><sub>3</sub>; the input word was <i>raining</i>.)', { hl: ['9'], tok: ['xbar'], watch: {}, trace: '' }, t => {
      t.fadeIn(enc).then(0.1).fadeIn(hl, { lag: 0.02 }).then(0.1).fadeIn(up, { lag: 0.08 }).fadeIn(pred, { lag: 0.08 });
    });
    s.step('Loss (1.18) sums −log Pr over exactly these four positions, the unchanged <i>I</i> included. Because a visible token may still be scored, the model cannot assume every visible word is right, and it must keep a good representation of every token, not only of [MASK].', { hl: ['9'], tok: ['loss', 'x'] }, t => {
      t.set(lossT, { text: 'Loss_{MLM} = −log Pr_{3}(raining|x̄) − log Pr_{6}(I|x̄) − log Pr_{8}(an|x̄) − log Pr_{9}(umbrella|x̄)' }).fadeIn(lossT);
      t.set(foot, { text: 'per token: 12% [MASK] · 1.5% random · 1.5% kept but scored · 85% ignored' }).fadeIn(foot, { delay: 0.4 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 9: input embedding (1.20) and a post-norm layer
  function sceneEmbed() {
    const s = new Scene('#s-embed');
    const words = ['[CLS]', 'It', 'is', 'raining', '.', '[SEP]', 'I', 'need', 'an', 'umbrella', '.', '[SEP]'];
    const X = row(s, words, { y: 30, w: 66, gap: 6, size: 14, color: C.GREY_A });
    const r = (txt, y, col) => range(12).map(i => s.cell(hidden({ x: X.cx(i) - 33, y, w: 66, h: 34, radius: 5, text: txt(i), font: 'math', textSize: 16, stroke: col(i), textColor: col(i), fill: col(i), fillOpacity: 0.12 })));
    const tok = r(i => `x_{${i}}`, 100, () => COL.x);
    const pos = r(i => `PE(${i})`, 150, () => C.GREY_B);
    const seg = r(i => (i <= 5 ? 'e_{A}' : 'e_{B}'), 200, i => (i <= 5 ? C.GOLD : C.GREEN));
    const sum = r(i => `e_{${i}}`, 280, () => COL.h);
    const rl = [['x', 117, COL.x], ['e_{pos}', 167, C.GREY_B], ['e_{seg}', 217, C.GREY_A], ['e', 297, COL.h]].map(([t, y, c]) => label(s, X.x0 - 12, y, t, { font: 'math', size: 18, color: c, align: 'right' }));
    const plus = [label(s, 480, 248, '+  +  (1.20)  e = x + e_{pos} + e_{seg}', { font: 'math', size: 18, color: COL.h })];
    const dims = label(s, 480, 350, '', { size: 15, color: C.GREY_A });
    // a post-norm layer, drawn on the right half after the table fades
    const L = { inp: label(s, 250, 500, 'input', { size: 15, color: COL.h }) };
    const blk = (y, text, col) => box(s, 160, y, 180, 40, text, col, { textSize: 15 });
    const sa = blk(400, 'Self-attention', COL.attn), ln1 = blk(320, 'LayerNorm', C.GREY_B), ffn = blk(220, 'FFN', COL.model), ln2 = blk(140, 'LayerNorm', C.GREY_B);
    const add1 = label(s, 250, 375, '⊕', { size: 22, color: C.WHITE }), add2 = label(s, 250, 195, '⊕', { size: 22, color: C.WHITE });
    const lay = [sa, ln1, ffn, ln2, add1, add2, L.inp, arrow(s, 250, 485, 250, 444), arrow(s, 250, 398, 250, 386), arrow(s, 250, 364, 250, 362), arrow(s, 250, 318, 250, 262),
      arrow(s, 250, 218, 250, 206), arrow(s, 250, 184, 250, 182), arrow(s, 250, 138, 250, 100), label(s, 250, 86, 'output', { size: 15, color: COL.h }),
      s.line(hidden({ x1: 250, y1: 470, x2: 120, y2: 470, color: C.GREY_C, width: 1.5 })), s.line(hidden({ x1: 120, y1: 470, x2: 120, y2: 375, color: C.GREY_C, width: 1.5 })), arrow(s, 120, 375, 236, 375),
      s.line(hidden({ x1: 250, y1: 290, x2: 120, y2: 290, color: C.GREY_C, width: 1.5 })), s.line(hidden({ x1: 120, y1: 290, x2: 120, y2: 195, color: C.GREY_C, width: 1.5 })), arrow(s, 120, 195, 236, 195)];
    const eqPost = label(s, 400, 200, 'post-norm (BERT):  output = LNorm(F(input) + input)', { size: 17, color: C.WHITE, align: 'left' });
    const eqPre = label(s, 400, 250, 'pre-norm (Chapter 2):  output = F(LNorm(input)) + input', { size: 17, color: C.GREY_B, align: 'left' });
    const sizes = label(s, 400, 320, 'BERT-base: d = 768, L = 12, n_{head} = 12, d_{ffn} = 3,072', { size: 16, color: C.GREY_A, align: 'left' });
    const sizes2 = label(s, 400, 350, 'BERT-large: d = 1,024, L = 24, n_{head} = 16, d_{ffn} = 4,096', { size: 16, color: C.GREY_A, align: 'left' });

    s.step('BERT’s input. Each position gets three vectors of the same size <i>d</i><sub>e</sub>: the <span class="c-q">token embedding</span>, looked up in a table with one row per vocabulary entry; a <b>positional embedding</b> PE(<i>i</i>), one per position; and a <b>segment embedding</b> saying which sentence the token belongs to.', t => {
      t.fadeIn([X.cells, tok, pos, seg, rl.slice(0, 3)], { lag: 0.005 });
    });
    s.step('They are added (1.20). Sum, not concatenation: the network sees one vector per position, <span class="c-u"><b>e</b><sub><i>i</i></sub></span>, and has to learn to read token, place and sentence out of it.', t => {
      range(12).forEach(i => t.to([tok[i], pos[i], seg[i]], { y: 280, opacity: 0 }, { dur: 0.8, delay: i * 0.03 }));
      t.then(-0.2).fadeIn([sum, rl[3], plus], { lag: 0.01 });
    });
    s.step('The segment embedding is the new part. Positions 0 to 5 add <b>e</b><sub>A</sub> and positions 6 to 11 add <b>e</b><sub>B</sub>, so the encoder can tell the two sentences apart for next sentence prediction and for every pair task in Section 1.4.', t => {
      t.set(seg, { y: 200 }).fadeIn(seg, { dur: 0.4 }).then(0.1);
      t.indicate(seg.slice(0, 6), { color: C.GOLD }).indicate(seg.slice(6), { color: C.GREEN, delay: 0.4 });
    });
    s.step('A stack of <i>L</i> identical layers follows. Each has a self-attention sub-layer and a feed-forward sub-layer, and BERT wraps each in the <b>post-norm</b> form: add the sub-layer’s output to its input, then normalise.', t => {
      t.fadeOut([X.cells, tok, pos, seg, sum, rl, plus], { dur: 0.4 }).then();
      t.fadeIn(lay, { lag: 0.02 }).fadeIn(eqPost);
    });
    s.step('Chapter 2 moves the normalisation inside the residual branch (pre-norm), which trains more stably when the stack is deep. The sizes the book quotes for the two published BERTs are below; the parameter counter after this scene works out what they cost.', t => {
      t.fadeIn(eqPre).then(0.2).fadeIn([sizes, sizes2], { lag: 0.2 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 10: one encoder, several heads (1.4)
  function sceneHeads() {
    const s = new Scene('#s-heads');
    const n = 11, w = 74, gap = 6, x0 = 480 - (n * w + (n - 1) * gap) / 2, cx = i => x0 + i * (w + gap) + w / 2;
    const inp = range(n).map(i => label(s, cx(i), 420, '', { size: 15, color: COL.x }));
    const bert = box(s, x0, 330, n * w + (n - 1) * gap, 54, '', COL.model);
    const bl = label(s, 480, 370, 'BERT_{θ̂}', { font: 'serif', size: 18, color: COL.model });
    const hs = range(n).map(i => label(s, cx(i), 346, '', { font: 'math', size: 15, color: COL.h }));
    const heads = range(n).map(i => s.cell(hidden({ x: cx(i) - 14, y: 266, w: 28, h: 28, radius: 4, fill: C.GREY_B, fillOpacity: 0.6, stroke: C.GREY_B, text: '' })));
    const ups = range(n).map(i => arrow(s, cx(i), 326, cx(i), 298, C.GREY_C));
    const outs = range(n).map(i => label(s, cx(i), 244, '', { size: 14, color: COL.gold }));
    const outs2 = range(n).map(i => label(s, cx(i), 220, '', { size: 14, color: COL.gold }));
    const title = label(s, 480, 40, '', { size: 19, color: C.WHITE });
    const sub = label(s, 480, 80, '', { size: 15, color: C.GREY_A, font: 'math' });
    const brace = label(s, 480, 460, '', { size: 14, color: C.GREY_B });
    const extra = [];
    const dec = box(s, 600, 140, 300, 50, 'Decoder', COL.model), adapter = box(s, 120, 150, 260, 40, 'adapter (optional)', C.GREY_B, { textSize: 15 });
    const decIn = arrow(s, 380, 170, 598, 165, COL.model), adUp = arrow(s, 250, 326, 250, 194, C.GREY_C), tgt = label(s, 750, 110, 'target text  y_{1} … y_{n}', { size: 16, color: COL.y, font: 'math' });
    const setRow = (t, words, hsx, on, o1, o2) => {
      const k = words.length, ww = k <= 7 ? 112 : w, x0k = 480 - (k * ww + (k - 1) * gap) / 2, cxk = i => x0k + i * (ww + gap) + ww / 2;
      range(n).forEach(i => {
        const x = cxk(i), wd = words[i] || '';
        t.set(inp[i], { text: wd, x, font: /^[xy]_/.test(wd) ? 'math' : 'sans', size: /^[xy]_/.test(wd) ? 18 : 15 }).set(hs[i], { text: hsx[i] || '', x });
        t.set(heads[i], { x: x - 14 }).set(ups[i], { x1: x, x2: x });
        t.to([heads[i], ups[i]], { opacity: on.includes(i) ? 1 : 0 }, { dur: 0.3 });
        t.set(outs[i], { text: (o1 && o1[i]) || '', x }).set(outs2[i], { text: (o2 && o2[i]) || '', x });
      });
    };
    const H = k => range(n).map(i => (i < k ? (i === 0 ? 'h_{cls}' : `h_{${i}}`) : ''));
    const one = ['[CLS]', 'x_1', 'x_2', 'x_3', 'x_4', '[SEP]'].map(w => w.replace('_', ''));

    s.step('<b>Single-text classification.</b> Feed [CLS] <i>x</i><sub>1</sub> … <i>x<sub>m</sub></i> [SEP], take <b>h</b><sub>cls</sub>, the output at [CLS], and put a small prediction network on it (the grey box). Sentiment and grammaticality are classified this way.', t => {
      t.set(title, { text: 'one pre-trained encoder, many tasks' }).set(sub, { text: 'y = Predict_{ω}(BERT_{θ̂}(x))   (1.21)' });
      setRow(t, ['[CLS]', 'x_{1}', 'x_{2}', 'x_{3}', 'x_{4}', '[SEP]'], H(6), [0], ['class']);
      t.fadeIn([bert, bl, title, sub, inp, hs, outs, outs2]);
    });
    void one;
    s.step('<b>Text pairs.</b> Pack two texts with separators, [CLS] <i>x</i><sub>1</sub> … <i>x<sub>m</sub></i> [SEP] <i>y</i><sub>1</sub> … <i>y<sub>n</sub></i> [SEP], of length <i>m</i> + <i>n</i> + 3 (indices 0 … <i>m</i> + <i>n</i> + 2; book p. 32 writes <i>len</i> = <i>n</i> + <i>m</i> + 2 for the last index), and classify <b>h</b><sub>cls</sub> again. Paraphrase, entailment and answer checking are pair tasks.', t => {
      setRow(t, ['[CLS]', 'x_{1}', 'x_{2}', 'x_{3}', '[SEP]', 'y_{1}', 'y_{2}', 'y_{3}', 'y_{4}', '[SEP]'], H(10), [0], ['entails?']);
      t.set(brace, { text: 'text 1: positions 1 … m                text 2: positions m + 2 … m + n + 1' }).fadeIn(brace);
    });
    s.step('<b>Regression.</b> The same, with a sigmoid output instead of a softmax: one number, such as how similar the two sentences are, trained with a regression loss.', t => {
      setRow(t, ['[CLS]', 'x_{1}', 'x_{2}', 'x_{3}', '[SEP]', 'y_{1}', 'y_{2}', 'y_{3}', 'y_{4}', '[SEP]'], H(10), [0], ['0.81']);
    });
    const ner = ['[CLS]', 'Northeastern', 'University', 'is', 'in', 'Shenyang', '[SEP]'];
    s.step('<b>Sequence labelling.</b> Now every token’s own output gets the head, which returns a tag: B-ORG begins an organisation, I-ORG continues it, O is outside any name. The loss (1.23) averages −log <i>p<sub>i</sub></i>(tag<sub><i>i</i></sub>) over the <i>m</i> tokens.', t => {
      t.fadeOut(brace, { dur: 0.2 });
      setRow(t, ner, H(7), [1, 2, 3, 4, 5], ['', 'B-ORG', 'I-ORG', 'O', 'O', 'B-LOC']);
      t.set(sub, { text: 'Loss = −(1/m) Σ_{i} log p_{i}(tag_{i})   (1.23)' });
    });
    const qa = ['[CLS]', 'when', 'born', '?', '[SEP]', 'born', 'on', '14', 'March', '1879', '[SEP]'];
    // context slots 5..9 show context tokens 2..6 of the Explore figure's example (checks/ch01_numbers.py)
    const SP = (window.CH01 || {}).span, two = v => v.toFixed(2).replace(/^0/, '');
    const pb = i => (SP ? two(SP.p_beg[i - 3]) : ''), pe = i => (SP ? two(SP.p_end[i - 3]) : '');
    s.step('<b>Span prediction.</b> A query and a context text go in together. Two heads on each context position give the probability that the answer <b>begins</b> there (lower numbers) and that it <b>ends</b> there (upper numbers); the numbers are those of the Explore figure below (showing 5 of its 12 context tokens, so these five do not sum to 1). At test time pick the pair <i>j</i><sub>1</sub> ≤ <i>j</i><sub>2</sub> with the largest log <i>p</i><sup>beg</sup> + log <i>p</i><sup>end</sup> (1.25): here <i>14 March 1879</i>.', t => {
      setRow(t, qa, H(11), [5, 6, 7, 8, 9], range(11).map(i => (i >= 5 && i <= 9 ? pb(i) : '')), range(11).map(i => (i >= 5 && i <= 9 ? pe(i) : '')));
      t.set(sub, { text: 'begin probability: lower row · end probability: upper row · context positions only' }).set(sub, { font: 'sans' });
      t.indicate([outs[7], outs2[9]]);
    });
    s.step('<b>Encoder for generation.</b> Initialise the encoder of a translation or summarisation model with BERT, optionally through an adapter, and train the decoder on top. The decoder attends to the encoder’s outputs and writes the target text.', t => {
      setRow(t, ['[CLS]', 'x_{1}', 'x_{2}', 'x_{3}', 'x_{4}', 'x_{5}', '[SEP]'], H(7), [], []);
      t.set(sub, { text: '' }).fadeIn([dec, adapter, decIn, adUp, tgt]);
    });
    void extra;
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch01]', fn.name, e); } };
  [sceneParadigms, sceneAdapt, sceneClm, sceneMlm, sceneMasks, sceneClassifiers, sceneEncDec, sceneBert, sceneEmbed, sceneHeads].forEach(run);
})();
