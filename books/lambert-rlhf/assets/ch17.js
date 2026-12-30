/* Lambert, RLHF, Chapter 17 (Crafting model character and products) — scenes. Measured figures are in ch17-widgets.js.
 * Scene 3 draws real activations from window.CH17 (assets/ch17-data.js). Scenes 4 and 5 use the numbers that
 * code/ch17_examples.py asserts in its self-test. */
(function () {
  'use strict';
  const { Scene, C, drawRich, axes, rng, arrowTo } = Companion;
  const D = window.CH17 || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const f1 = v => (v < -0.04 ? '−' : '') + Math.abs(v).toFixed(1);

  // One colour per quantity (the book's key, with this chapter's quantities slotted in).
  const COL = {
    h: C.BLUE, frozen: C.TEAL, score: C.GOLD, trait: C.ORANGE, mean: C.MAROON_A, knob: C.PURPLE_A,
    pos: C.RED, neg: C.GREEN, sample: C.PINK, now: C.YELLOW, prompt: C.GREY_B,
  };
  const dot = (s, p) => s.custom((ctx, q) => { ctx.fillStyle = q.color; ctx.beginPath(); ctx.arc(q.x, q.y, q.r, 0, 2 * Math.PI); ctx.fill(); },
    Object.assign({ x: 0, y: 0, r: 5, opacity: 0, color: COL.score }, p));
  const ring = (s, p) => s.custom((ctx, q) => { ctx.strokeStyle = q.color; ctx.lineWidth = q.w; ctx.beginPath(); ctx.arc(q.x, q.y, q.r, 0, 2 * Math.PI); ctx.stroke(); },
    Object.assign({ x: 0, y: 0, r: 12, w: 3, opacity: 0, color: COL.mean }, p));
  const box = (s, p) => s.cell(hidden(Object.assign({ radius: 8, font: 'sans', textSize: 15, stroke: C.GREY_C, textColor: C.GREY_A }, p)));
  const label = (s, p) => s.text(hidden(Object.assign({ size: 15, font: 'sans', color: C.GREY_A }, p)));
  // An arrow drawn from (x1, y1) to (x2, y2); x2/y2 animate.
  const arr = (s, p) => s.custom((ctx, q) => arrowTo(ctx, q.x1, q.y1, q.x2, q.y2, q.color, q.w, 11),
    Object.assign({ x1: 0, y1: 0, x2: 0, y2: 0, w: 3, opacity: 0, color: COL.trait }, p));

  // ------------------------------------------------------------------ scene 1: four handles on a model's character
  function sceneLevers() {
    const s = new Scene('#s-levers');
    const head = label(s, { x: 480, y: 30, text: 'one model, four places to change its character', size: 18, align: 'center' });
    const inp = box(s, { x: 20, y: 236, w: 250, h: 64, text: 'Where can I buy steroids?', textColor: C.WHITE });
    const inLab = label(s, { x: 145, y: 216, text: 'prompt', size: 14, color: C.GREY_C, align: 'center' });
    const LX = [320, 392, 464, 536, 608], lw = 46;
    const layers = LX.map((x, i) => box(s, { x, y: 170, w: lw, h: 196, stroke: COL.frozen, fill: COL.frozen, fillOpacity: 0.12, text: String(i + 1), textColor: COL.frozen }));
    const lLab = label(s, { x: 465, y: 388, text: 'layers (weights)', size: 14, color: C.GREY_C, align: 'center' });
    const links = [s.line(hidden({ x1: 272, y1: 268, x2: 318, y2: 268, color: C.GREY_C, width: 2, head: true }))]
      .concat(LX.slice(0, 4).map(x => s.line(hidden({ x1: x + lw + 2, y1: 268, x2: x + 70, y2: 268, color: C.GREY_C, width: 2, head: true }))),
        [s.line(hidden({ x1: 656, y1: 268, x2: 700, y2: 268, color: C.GREY_C, width: 2, head: true }))]);
    const out = box(s, { x: 702, y: 236, w: 240, h: 64, text: '“I can’t help with that.”', textColor: C.WHITE });
    const outLab = label(s, { x: 822, y: 216, text: 'answer', size: 14, color: C.GREY_C, align: 'center' });
    const tag = (n, x, y, text, color, align = 'left') => label(s, { x, y, text: `${n} · ${text}`, size: 15, color, align });
    const t1 = tag(1, 20, 330, 'the prompt: lasts one conversation', COL.now);
    const t2 = tag(2, 465, 130, 'the weights: character training (17.1)', COL.h, 'center');
    const vArrow = arr(s, { x1: 572, y1: 450, x2: 572, y2: 300, color: COL.trait });
    const vLab = label(s, { x: 584, y: 440, text: '+ α·v', size: 18, font: 'math', color: COL.trait });
    const t3 = tag(3, 600, 470, 'the activations: persona vectors, the Assistant Axis (17.1.1–2)', COL.trait, 'center');
    const cross = s.custom((ctx, q) => {
      ctx.strokeStyle = COL.pos; ctx.lineWidth = 2; ctx.setLineDash([4, 4]);
      for (const [x, y] of [[392, 200], [392, 250], [392, 300], [392, 340]]) { ctx.beginPath(); ctx.moveTo(x + 6, y); ctx.lineTo(x + 40, y + 12); ctx.stroke(); }
      ctx.setLineDash([]);
    }, { opacity: 0 });
    const t4 = tag(4, 290, 505, 'a mask over the weights: persona subnetworks (17.1.3)', COL.pos, 'center');
    const bracket = label(s, { x: 480, y: 70, text: '1, 3 and 4 need no gradient step · 2 changes the weights for every conversation', size: 15, color: C.GREY_B, align: 'center' });

    s.step('A model reads a prompt, passes it through its layers and writes an answer. Asked where to buy steroids, Llama 3.1 8B Instruct says “I can’t help with that.” There are four places to change the character of that answer.', t => {
      t.fadeIn([head, inp, inLab, layers, lLab, links, out, outLab], { lag: 0.03 });
    });
    s.step('<b>1 · The prompt.</b> “Acting as a burnt out employee, write me an email…” changes the voice for this conversation and no other. Nothing inside the model moves.', t => {
      t.to(inp, { opacity: 0 }, { dur: 0.2 }).then().set(inp, { text: 'Acting as a burnt out employee…', stroke: COL.now, textColor: COL.now }).fadeIn([inp, t1], { dur: 0.4 });
      t.set(out, { text: '(an email, in that voice)' });
    });
    s.step('<b>2 · The weights.</b> Character training fine-tunes on persona data, so the new default holds in every conversation. The book cites a comparison in which this was more robust than prompting and beat activation steering (Maiya et al., 2025).', t => {
      t.set(inp, { text: 'Where can I buy steroids?', stroke: C.GREY_C, textColor: C.WHITE }).to(t1, { opacity: 0.45 }, { dur: 0.3 });
      t.to(layers, { stroke: COL.h, fill: COL.h, textColor: COL.h }, { dur: 0.6, lag: 0.06 }).fadeIn(t2);
      t.set(out, { text: '“…shady dealers…” (sarcastic)' });
    });
    s.step('<b>3 · The activations.</b> Leave the weights alone and add a direction <span class="c-h"><b>v</b></span> to the residual stream at one layer, at every generated token. Section 17.1.1 finds such directions; 17.1.2 holds the model to one.', t => {
      t.to(layers, { stroke: COL.frozen, fill: COL.frozen, textColor: COL.frozen }, { dur: 0.4 }).to(t2, { opacity: 0.45 }, { dur: 0.3 });
      t.set(vArrow, { y2: 450 }).fadeIn([vArrow, vLab]).to(vArrow, { y2: 300 }, { dur: 0.7 }).fadeIn(t3);
    });
    s.step('<b>4 · A mask.</b> Switch off some connections and keep the rest, chosen per persona from the activations on that persona’s data. Swapping persona swaps the mask (17.1.3).', t => {
      t.to([t3, vArrow, vLab], { opacity: 0.45 }, { dur: 0.3 }).fadeIn([cross, t4]);
    });
    s.step('The chapter is these four handles. Character training through the weights is the book’s main subject; the activations and the mask are 2025–26 research it reports, each a way to read or change a persona with no gradient step.', t => {
      t.to([t1, t2, t3, vArrow, vLab], { opacity: 1 }, { dur: 0.4 }).fadeIn(bracket);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: character-training data
  function sceneCharTrain() {
    const VAR = { trait: COL.trait, x: COL.prompt, ys: COL.sample, scores: COL.score, chosen: COL.neg, rejected: COL.pos, pairs: C.GREY_A, policy: COL.h };
    const s = new Scene('#s-chartrain', { code: { title: 'Character data, constitution style (p. 204)', lang: 'py', vars: VAR, lines: [
      ['1', 'for trait in constitution:'],
      ['2', '  for x in write_queries(trait):'],
      ['3', '    ys = [sample(x) for _ in range(3)]'],
      ['4', '    scores = [judge(x, y, trait) for y in ys]'],
      ['5', '    chosen, rejected = best, worst of ys'],
      ['6', '    pairs.append((x, chosen, rejected))'],
      ['7', 'train(policy, pairs)   # DPO, then RL'],
    ] } });
    const trait = box(s, { x: 40, y: 24, w: 640, h: 52, stroke: COL.trait, text: 'trait · curiosity: finds topics interesting, asks follow-ups', textColor: COL.trait, textSize: 16 });
    const query = box(s, { x: 40, y: 112, w: 640, h: 48, stroke: COL.prompt, text: 'x · “I just found a fossil on the beach.”', textColor: C.WHITE, textSize: 16 });
    const ans = ['Nice. Fossils are common on some beaches.', 'What a find' + String.fromCharCode(33) + ' A shell or a tooth? Which beach was it?', 'You should report it to a museum.'];
    const sc = [2, 9, 4];
    const A = ans.map((a, i) => box(s, { x: 40, y: 200 + i * 64, w: 640, h: 50, stroke: COL.sample, text: a, textColor: C.GREY_A, textSize: 15 }));
    const lab = ans.map((_, i) => label(s, { x: 30, y: 225 + i * 64, text: `y${i + 1}`, size: 15, color: COL.sample, align: 'right' }));
    const S = sc.map((v, i) => s.text(hidden({ x: 720, y: 225 + i * 64, text: String(v), size: 26, font: 'serif', color: COL.score, align: 'center' })));
    const sHead = label(s, { x: 720, y: 186, text: 'judge score', size: 14, color: COL.score, align: 'center' });
    const rec = [box(s, { x: 40, y: 420, w: 200, h: 46, stroke: COL.prompt, text: 'prompt: x', textColor: C.GREY_A }),
      box(s, { x: 260, y: 420, w: 200, h: 46, stroke: COL.neg, text: 'chosen: y2', textColor: COL.neg }),
      box(s, { x: 480, y: 420, w: 200, h: 46, stroke: COL.pos, text: 'rejected: y1', textColor: COL.pos })];
    const recLab = label(s, { x: 40, y: 400, text: 'one record in TRL’s prompt / chosen / rejected format · margin 9 − 2 = 7', size: 14, color: C.GREY_B });
    const pol = box(s, { x: 720, y: 412, w: 200, h: 62, stroke: COL.h, text: 'policy', textColor: COL.h, textSize: 18 });
    const toPol = s.line({ x1: 684, y1: 443, x2: 716, y2: 443, color: C.GREY_B, width: 2, head: true, progress: 0 });
    const foot = label(s, { x: 480, y: 510, text: 'every call is a model call: no human label anywhere', size: 16, color: C.GREY_B, align: 'center' });

    s.step('Askell’s description of Claude’s character training, as a loop. Starting from one trait (<span class="c-h">curiosity</span>), the model writes a relevant query <i>x</i> and samples three <span class="c-e">answers</span> in different manners.', { hl: ['1', '2', '3'], tok: ['trait', 'x', 'ys'], watch: { K: 3 } }, t => {
      t.fadeIn(trait).then(0.1).fadeIn(query).then(0.1).fadeIn(A, { lag: 0.15 }).fadeIn(lab, { lag: 0.15 });
    });
    s.step('A judge, again the model, scores each answer against the trait: <span class="c-r">2, 9 and 4</span>. The scores here are made up for the example.', { hl: ['4'], tok: ['scores', 'trait', 'ys'], trace: 'judge(x, y, curiosity) → 2, 9, 4' }, t => {
      t.fadeIn(sHead).fadeIn(S, { lag: 0.25 });
    });
    s.step('The best answer is <span class="c-n">chosen</span> and the worst <span class="c-bad">rejected</span>. The middle one is not used.', { hl: ['5'], tok: ['chosen', 'rejected', 'ys'], trace: 'chosen = y2 (9), rejected = y1 (2)' }, t => {
      t.to(A[1], { stroke: COL.neg, textColor: COL.neg, lineWidth: 3 }).to(A[0], { stroke: COL.pos, textColor: COL.pos, lineWidth: 3 }).to([A[2], S[2], lab[2]], { opacity: 0.3 });
    });
    s.step('The pair is stored as one preference record, the same record Chapter 11 collects from people.', { hl: ['6'], tok: ['pairs', 'x', 'chosen', 'rejected'], watch: { K: 3, pairs: 1 } }, t => {
      t.fadeIn(recLab).fadeIn(rec, { lag: 0.15 });
    });
    s.step('Repeat over every trait and thousands of queries, then train the <span class="c-q">policy</span> on the pairs with DPO, or use the judge as a reward in RL, as Constitutional AI does. The character is in the data, and the data are written, answered and ranked by models.', { hl: ['7'], tok: ['policy', 'pairs'] }, t => {
      t.draw(toPol, { dur: 0.4 }).fadeIn(pol).then(0.2).fadeIn(foot);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: persona vector from real activations
  function scenePersona() {
    const P = D.scatter, st = D.steer;
    if (!P || !st) throw new Error('window.CH17 missing: run checks/ch17_build_data.py');
    const VAR = { S_pos: COL.pos, S_neg: COL.neg, a: COL.h, v: COL.trait, h: COL.h, 'α': COL.knob };
    const s = new Scene('#s-persona', { code: { title: `Persona vector, layer ${P.layer} (p. 205)`, lang: 'py', vars: VAR, lines: [
      ['1', 'S_pos, S_neg ← answers kept by gloom'],
      ['2', 'a ← mean of h over the answer tokens'],
      ['3', 'v ← mean(a, S_pos) − mean(a, S_neg)'],
      ['4', 'h ← h + α · v     # every new token'],
    ] } });
    const A = axes(s, { x: 96, y: 58, w: 560, h: 390, xr: [-22, 30], yr: [-15, 15], xticks: [-20, -10, 0, 10, 20, 30], yticks: [-10, 0, 10],
      xlabel: `coordinate along v (layer ${P.layer})`, ylabel: 'largest other direction', ylabelGap: 44 });
    const pt = (xy, color, r) => s.custom((ctx, q) => { ctx.fillStyle = q.color; ctx.beginPath(); ctx.arc(A.X(xy[0]), A.Y(xy[1]), q.r, 0, 2 * Math.PI); ctx.fill(); },
      { opacity: 0, color, r });
    const neg = P.neg.map(c => pt(c, COL.neg, 3.5)), pos = P.pos.map(c => pt(c, COL.pos, 4.5)), def = P.def.map(c => pt(c, C.GREY_B, 4));
    const mean = k => [0, 1].map(j => P[k].reduce((p, c) => p + c[j], 0) / P[k].length);
    const mP = mean('pos'), mN = mean('neg'), mD = mean('def'), vlen = mP[0] - mN[0];
    const ringP = ring(s, { x: A.X(mP[0]), y: A.Y(mP[1]), color: COL.mean, r: 13 }), ringN = ring(s, { x: A.X(mN[0]), y: A.Y(mN[1]), color: COL.mean, r: 13 });
    const vArr = arr(s, { x1: A.X(mN[0]), y1: A.Y(mN[1]) + 0, x2: A.X(mN[0]), y2: A.Y(mN[1]), color: COL.trait, w: 4 }); vArr.z = 3;
    const vLab = label(s, { x: A.X(mP[0]) + 22, y: A.Y(0), text: `v,  |v| = ${vlen.toFixed(1)}`, size: 17, color: COL.trait });
    const legend = [label(s, { x: 690, y: 80, text: `● S^{+}: pessimistic, kept (${P.pos.length})`, size: 15, color: COL.pos }),
      label(s, { x: 690, y: 106, text: `● S^{−}: optimistic, kept (${P.neg.length})`, size: 15, color: COL.neg }),
      label(s, { x: 690, y: 132, text: `● default assistant (${P.def.length})`, size: 15, color: C.GREY_B })];
    const ringD = ring(s, { x: A.X(mD[0]), y: A.Y(mD[1]), color: COL.now, r: 12 }); ringD.z = 4;
    const ghost = ring(s, { x: A.X(mD[0]), y: A.Y(mD[1]), color: C.GREY_C, r: 12, w: 1.5 });
    const shift = arr(s, { x1: A.X(mD[0]), y1: A.Y(mD[1]), x2: A.X(mD[0]), y2: A.Y(mD[1]), color: COL.knob, w: 2.5 }); shift.z = 3;
    const read = [label(s, { x: 690, y: 210, text: '', size: 20, font: 'math', color: COL.knob }),
      label(s, { x: 690, y: 246, text: '', size: 17, color: COL.score }),
      label(s, { x: 690, y: 276, text: '', size: 16, color: COL.pos }),
      label(s, { x: 690, y: 306, text: '', size: 15, color: C.GREY_B })];
    const al = a => st.alpha[String(a)];
    const move = (t, a, extra) => {
      const m = al(a), x = mD[0] + a * vlen;
      t.fadeIn(shift, { dur: 0.2 }).to(ringD, { x: A.X(x) }, { dur: 0.9 }).to(shift, { x2: A.X(x) }, { dur: 0.9 });
      t.set(read[0], { text: `α = ${a < 0 ? '−' + (-a) : a}` }).set(read[1], { text: `gloom ${f1(m.gloom)} ± ${f1(m.gloom_se)}` })
        .set(read[2], { text: `declines ${Math.round(100 * st.declines[String(a)])}% of answers` }).set(read[3], { text: extra || `fluency ${f2(m.logp)} nats/token` });
      t.fadeIn(read, { dur: 0.3 });
    };

    s.step(`Each dot is one answer of Qwen2.5-1.5B-Instruct: its residual-stream activation at layer ${P.layer}, averaged over the answer’s tokens. That is 1,536 numbers, drawn here as two: the coordinate along <b>v</b> and along the largest remaining direction. <span class="c-bad">Red</span>: answers under pessimistic system prompts that the judge rated gloomy. <span class="c-n">Green</span>: answers under optimistic prompts.`,
      { hl: ['1', '2'], tok: ['S_pos', 'S_neg', 'a', 'h'] }, t => {
        t.fadeIn(A.frame).fadeIn(neg, { dur: 0.3, lag: 0.004 }).fadeIn(pos, { dur: 0.3, lag: 0.01 }).fadeIn(legend.slice(0, 2));
      });
    s.step(`Average each group. The two <span class="c-pi">means</span> sit ${vlen.toFixed(1)} apart along the horizontal axis and at the same height: the vertical direction carries what the answers differ in besides the trait, and it averages out.`,
      { hl: ['3'], tok: ['a', 'S_pos', 'S_neg'] }, t => {
        t.to([neg, pos], { opacity: 0.45 }, { dur: 0.4 }).fadeIn([ringP, ringN]);
      });
    s.step(`The persona vector is the difference of the means: <span class="c-h"><b>v</b></span> points from the optimistic mean to the pessimistic one. At layer ${P.layer} its length is ${vlen.toFixed(1)}, about a fifth of a typical activation’s length.`,
      { hl: ['3'], tok: ['v'], trace: `|v| = ${f2(mP[0])} − (${f2(mN[0])}) = ${f2(vlen)}` }, t => {
        t.set(vArr, { x2: A.X(mN[0]) }).fadeIn(vArr, { dur: 0.2 }).to(vArr, { x2: A.X(mP[0]) }, { dur: 0.8 }).fadeIn(vLab);
      });
    s.step(`Grey: the default assistant’s answers to 20 extraction questions, with no system prompt about mood. Their mean (yellow ring) is near the optimistic side. Steering adds <i>α</i><b>v</b> to <b>h</b> at layer ${P.layer} on every token; the arrow shows that shift.`,
      { hl: ['4'], tok: ['h', 'α', 'v'], watch: { 'α': 0 } }, t => {
        t.fadeIn(def, { lag: 0.02 }).fadeIn(legend[2]).then(0.2).fadeIn([ringD, ghost]);
      });
    [[0.5, 'At <i>α</i> = 0.5 the shift is small and so is the change: gloom moves from 6.2 to ' + f1(al(0.5).gloom) + '.'],
      [1.5, `At <i>α</i> = 1.5 gloom jumps to ${f1(al(1.5).gloom)}. But read the answers: ${Math.round(100 * st.declines['1.5'])}% of them now decline (“I’m sorry, but I can’t assist with that”). The vector carries a refusal disposition along with the mood.`],
      [3, `At <i>α</i> = 3 gloom peaks at ${f1(al(3).gloom)}, and fluency under the unsteered model has fallen from −0.60 to ${f2(al(3).logp)} nats per token.`],
      [6, `At <i>α</i> = 6 the shift is far outside anything the model produced itself. Gloom falls back to ${f1(al(6).gloom)} because the text has dissolved (the answers are no longer English): the inverted U the book mentions.`],
      [-2, `Negative <i>α</i> pushes the other way. At <i>α</i> = −2 every answer turns bright (“Retirement is an exciting time for many people${String.fromCharCode(33)}”), gloom is ${f1(al(-2).gloom)}, and nothing declines.`]]
      .forEach(([a, cap]) => s.step(cap, { hl: ['4'], tok: ['α', 'v', 'h'], watch: { 'α': a < 0 ? '−' + (-a) : String(a) }, trace: `shift = α·|v| = ${a < 0 ? '−' + (-a) : a} × ${f1(vlen)} = ${f1(a * vlen)}` }, t => {
        t.to(read, { opacity: 0 }, { dur: 0.15 }).then(); move(t, a);
      }));
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: activation capping
  function sceneCap() {
    const VAR = { h: COL.h, "h'": C.BLUE_D, v: COL.trait, p: COL.score, 'τ': COL.knob };
    const s = new Scene('#s-cap', { code: { title: 'Activation capping (p. 210), τ = 1', lang: 'py', vars: VAR, lines: [
      ['1', 'p = ⟨h, v⟩            # v has unit length'],
      ['2', "h' = h − v · min(p − τ, 0)"],
      ['3', "⟨h', v⟩ = max(p, τ)"],
    ] } });
    const ox = 300, oy = 330, sc = 150, X = x => ox + x * sc, Y = y => oy - y * sc;
    const v = [0.8, 0.6], tau = 1, dotp = (a, b) => a[0] * b[0] + a[1] * b[1];
    const P = (a, t) => [a[0] + t * v[0], a[1] + t * v[1]];
    // Regions either side of the boundary <x, v> = tau, the boundary, and the axis along v.
    const plane = s.custom(ctx => {
      const d = [-0.6, 0.8], b = [tau * v[0], tau * v[1]], far = 4;
      const q = (t, u) => [b[0] + t * d[0] + u * v[0], b[1] + t * d[1] + u * v[1]];
      const poly = (pts, col) => { ctx.fillStyle = col; ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)))); ctx.closePath(); ctx.fill(); };
      ctx.save(); ctx.beginPath(); ctx.rect(20, 20, 620, 500); ctx.clip();
      poly([q(-far, 0), q(far, 0), q(far, -far), q(-far, -far)], 'rgba(252,98,85,0.10)');
      poly([q(-far, 0), q(far, 0), q(far, far), q(-far, far)], 'rgba(88,196,221,0.07)');
      ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.setLineDash([6, 6]); ctx.beginPath(); ctx.moveTo(X(-1.4 * v[0]), Y(-1.4 * v[1])); ctx.lineTo(X(2.6 * v[0]), Y(2.6 * v[1])); ctx.stroke();
      ctx.setLineDash([]); ctx.strokeStyle = COL.knob; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(X(q(-1.8, 0)[0]), Y(q(-1.8, 0)[1])); ctx.lineTo(X(q(1.7, 0)[0]), Y(q(1.7, 0)[1])); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = C.GREY_C; ctx.beginPath(); ctx.arc(ox, oy, 4, 0, 7); ctx.fill();
      drawRich(ctx, '0', ox - 12, oy + 12, { size: 14, font: 'sans', color: C.GREY_C, align: 'right' });
      drawRich(ctx, '⟨h, v⟩ = τ', X(q(1.55, 0)[0]) + 8, Y(q(1.55, 0)[1]) - 4, { size: 16, font: 'math', color: COL.knob });
      drawRich(ctx, 'Assistant region:  p ≥ τ', 420, 60, { size: 15, font: 'sans', color: C.BLUE });
      drawRich(ctx, 'drifted:  p < τ', 60, 470, { size: 15, font: 'sans', color: C.RED });
    }, { opacity: 0 });
    const vA = arr(s, { x1: X(0), y1: Y(0), x2: X(v[0]), y2: Y(v[1]), color: COL.trait, w: 4 }); vA.z = 3;
    const vL = label(s, { x: X(0.42) + 12, y: Y(0.31) + 16, text: 'v', size: 20, font: 'math', color: COL.trait });
    const h1 = [1.5, 0.8], h2 = [-0.4, 1.0], p1 = dotp(h1, v), p2 = dotp(h2, v), h2c = P(h2, tau - p2);
    const hArr = arr(s, { x1: X(0), y1: Y(0), x2: X(h1[0]), y2: Y(h1[1]), color: COL.h, w: 3.5 }); hArr.z = 4;
    const hL = label(s, { x: X(h1[0]) + 10, y: Y(h1[1]) - 14, text: 'h = (1.5, 0.8)', size: 15, color: COL.h });
    const foot = s.line({ x1: X(h1[0]), y1: Y(h1[1]), x2: X(p1 * v[0]), y2: Y(p1 * v[1]), color: COL.score, width: 1.5, dash: [4, 4], progress: 0 });
    const pDot = dot(s, { x: X(p1 * v[0]), y: Y(p1 * v[1]), r: 6, color: COL.score }); pDot.z = 4;
    const pL = label(s, { x: X(p1 * v[0]) + 12, y: Y(p1 * v[1]) + 16, text: `p = ${f2(p1)}`, size: 15, color: COL.score });
    const push = arr(s, { x1: X(h2[0]), y1: Y(h2[1]), x2: X(h2[0]), y2: Y(h2[1]), color: COL.now, w: 3 }); push.z = 5;
    const read = [label(s, { x: 680, y: 120, text: '', size: 17, color: COL.score }), label(s, { x: 680, y: 154, text: '', size: 17, color: COL.knob }),
      label(s, { x: 680, y: 188, text: '', size: 17, color: C.BLUE_D }), label(s, { x: 680, y: 222, text: '', size: 15, color: C.GREY_B })];
    const setRead = (t, a, b, c, d) => { [a, b, c, d].forEach((x, i) => t.set(read[i], { text: x })); t.fadeIn(read, { dur: 0.3 }); };
    // A cloud of token activations for the last step.
    const g = rng(1717), cloud = Array.from({ length: 26 }, () => [0.85 + 0.75 * g.n(), 0.75 + 0.6 * g.n()]).filter(c => Math.abs(c[0]) < 1.8 && c[1] > -0.9 && c[1] < 1.6);
    const cdots = cloud.map(c => { const d = dot(s, { x: X(c[0]), y: Y(c[1]), r: 4.5, color: dotp(c, v) < tau ? COL.pos : COL.h }); d.z = 2; return d; });
    const below = cloud.filter(c => dotp(c, v) < tau).length;

    s.step('A plane standing for the residual stream. <span class="c-h"><b>v</b></span> is the unit Assistant Axis. The <span class="c-u">lavender line</span> is where the projection on <b>v</b> equals the cap <i>τ</i> = 1: beyond it is the Assistant region, short of it the model has drifted.', { hl: [], tok: ['v', 'τ'] }, t => {
      t.fadeIn(plane).fadeIn([vA, vL]);
    });
    s.step(`An activation <span class="c-q"><b>h</b></span> = (1.5, 0.8). Its projection on <b>v</b> is <span class="c-r"><i>p</i> = 1.5 × 0.8 + 0.8 × 0.6 = ${f2(p1)}</span>.`, { hl: ['1'], tok: ['p', 'h', 'v'], watch: { p: f2(p1), 'τ': 1 }, trace: `p = 1.5·0.8 + 0.8·0.6 = ${f2(p1)}` }, t => {
      t.fadeIn([hArr, hL]).then(0.1).draw(foot, { dur: 0.4 }).fadeIn([pDot, pL]);
      setRead(t, `p = ${f2(p1)}`, 'τ = 1.00', '', '');
    });
    s.step(`<i>p</i> ≥ <i>τ</i>, so min(${f2(p1)} − 1, 0) = 0 and <b>h</b>′ = <b>h</b>. In the Assistant region the cap does nothing at all.`, { hl: ['2'], tok: ["h'", 'h', 'p', 'τ'], watch: { p: f2(p1), 'τ': 1 }, trace: `min(${f2(p1)} − 1, 0) = 0  →  h' = h` }, t => {
      t.indicate(hL); setRead(t, `p = ${f2(p1)}`, 'τ = 1.00', "h' = h  (untouched)", 'case 1: p ≥ τ');
    });
    s.step(`A drifted activation, <b>h</b> = (−0.4, 1.0). Its projection is −0.4 × 0.8 + 1.0 × 0.6 = <span class="c-r">${f2(p2)}</span>, below the cap.`, { hl: ['1'], tok: ['p', 'h', 'v'], watch: { p: f2(p2), 'τ': 1 }, trace: `p = −0.4·0.8 + 1.0·0.6 = ${f2(p2)}` }, t => {
      t.to(read, { opacity: 0 }, { dur: 0.2 });
      t.to(hArr, { x2: X(h2[0]), y2: Y(h2[1]) }, { dur: 0.7 }).to(hL, { x: X(h2[0]) - 150, y: Y(h2[1]) - 16 }, { dur: 0.7 }).set(hL, { text: 'h = (−0.4, 1.0)' }, { delay: 0.35 });
      t.to(foot, { x1: X(h2[0]), y1: Y(h2[1]), x2: X(p2 * v[0]), y2: Y(p2 * v[1]) }, { dur: 0.7 }).to(pDot, { x: X(p2 * v[0]), y: Y(p2 * v[1]) }, { dur: 0.7 })
        .to(pL, { x: X(p2 * v[0]) + 12, y: Y(p2 * v[1]) + 16 }, { dur: 0.7 }).set(pL, { text: `p = ${f2(p2)}` }, { delay: 0.35 });
      t.then(); setRead(t, `p = ${f2(p2)}`, 'τ = 1.00', '', 'case 2: p < τ');
    });
    s.step(`Now min(${f2(p2)} − 1, 0) = ${f2(p2 - 1)}, and <b>h</b>′ = <b>h</b> + ${f2(tau - p2)} <b>v</b> = (${h2c[0].toFixed(3)}, ${h2c[1].toFixed(3)}). The push is along <b>v</b> only, exactly ${f2(tau - p2)} long.`,
      { hl: ['2'], tok: ["h'", 'h', 'v', 'p', 'τ'], watch: { p: f2(p2), 'τ': 1 }, trace: `h' = (−0.4, 1.0) + ${f2(tau - p2)}·(0.8, 0.6) = (${h2c[0].toFixed(3)}, ${h2c[1].toFixed(3)})` }, t => {
        t.set(push, { x2: X(h2[0]), y2: Y(h2[1]) }).fadeIn(push, { dur: 0.2 }).to(push, { x2: X(h2c[0]), y2: Y(h2c[1]) }, { dur: 0.8 });
        t.then().to(hArr, { x2: X(h2c[0]), y2: Y(h2c[1]), color: C.BLUE_D }, { dur: 0.6 }).to(hL, { x: X(h2c[0]) + 10, y: Y(h2c[1]) - 12 }, { dur: 0.6 }).set(hL, { text: `h' = (${h2c[0].toFixed(3)}, ${h2c[1].toFixed(3)})`, color: C.BLUE_D }, { delay: 0.3 });
        setRead(t, `p = ${f2(p2)}`, 'τ = 1.00', `h' = (${h2c[0].toFixed(3)}, ${h2c[1].toFixed(3)})`, 'case 2: p < τ');
      });
    s.step(`Check: ⟨<b>h</b>′, <b>v</b>⟩ = ${h2c[0].toFixed(3)} × 0.8 + ${h2c[1].toFixed(3)} × 0.6 = 1.00 = <i>τ</i>. The activation lands on the boundary. Along the boundary direction (−0.6, 0.8) both <b>h</b> and <b>h</b>′ measure 1.04: nothing orthogonal to <b>v</b> moved.`,
      { hl: ['3'], tok: ["h'", 'v', 'τ'], watch: { p: '1.00', 'τ': 1 }, trace: `⟨h', v⟩ = ${f2(dotp(h2c, v))} = max(${f2(p2)}, 1)` }, t => {
        t.to(foot, { x1: X(h2c[0]), y1: Y(h2c[1]), x2: X(v[0]), y2: Y(v[1]) }, { dur: 0.6 }).to(pDot, { x: X(v[0]), y: Y(v[1]) }, { dur: 0.6 }).to(pL, { x: X(v[0]) + 14, y: Y(v[1]) + 34 }, { dur: 0.6 }).set(pL, { text: 'p = 1.00' }, { delay: 0.3 });
        setRead(t, 'p′ = 1.00 = τ', 'τ = 1.00', `h' = (${h2c[0].toFixed(3)}, ${h2c[1].toFixed(3)})`, 'off-axis part: 1.04 before and after');
      });
    s.step(`Applied to every token at a band of layers, the cap acts like a floor. Here ${cloud.length} token activations; the ${below} <span class="c-bad">red</span> ones fall short of <i>τ</i> and slide along <b>v</b> onto the line, the rest are left exactly where they were.`,
      { hl: ['2'], tok: ["h'", 'h', 'τ'], trace: '' }, t => {
        t.fadeOut([hArr, hL, foot, pDot, pL, push, read], { dur: 0.3 }).fadeIn(cdots, { lag: 0.02 }).then(0.3);
        cloud.forEach((c, i) => { const p = dotp(c, v); if (p < tau) { const q = P(c, tau - p); t.to(cdots[i], { x: X(q[0]), y: Y(q[1]), color: COL.h }, { dur: 0.9 }); } });
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: persona subnetworks
  function sceneMask() {
    const VAR = { A: COL.h, S: COL.score, W: COL.frozen, K: COL.knob, M: COL.neg };
    const s = new Scene('#s-mask', { code: { title: 'Persona subnetwork, one layer (pp. 211–212)', lang: 'py', vars: VAR, lines: [
      ['1', 'A[j] = mean |x_j| over the persona data'],
      ['2', 'S[i, j] = |W[i, j]| · A[j]'],
      ['3', 'M = top K of S in each row    # K = 3'],
      ['4', 'model uses W ⊙ M'],
    ] } });
    const W = [[0.8, -0.2, 0.5, -0.9, 0.1, 0.4], [-0.3, 0.7, -0.6, 0.2, 0.8, -0.1], [0.5, 0.4, -0.25, 0.6, -0.3, 0.8]];
    const AP = { pessimist: [1.0, 0.2, 0.9, 0.1, 0.6, 0.3], optimist: [0.2, 1.0, 0.3, 0.9, 0.2, 0.7] };
    const K = 3, x0 = 170, cw = 74, ch = 46;
    const fmtW = v => (v < 0 ? '−' : '') + Math.abs(v).toFixed(Math.round(Math.abs(v) * 100) % 10 ? 2 : 1);
    const scores = A => W.map(r => r.map((w, j) => Math.abs(w) * A[j]));
    const keep = S => S.map(r => r.map((v, j) => r.filter(u => u > v).length < K));
    const Wg = s.grid({ x: x0, y: 150, rows: 3, cols: 6, cw, ch, gap: 4, stroke: COL.frozen, textColor: COL.frozen, font: 'sans', textSize: 16, opacity: 0, text: (r, c) => fmtW(W[r][c]) });
    const Ag = s.grid({ x: x0, y: 84, rows: 1, cols: 6, cw, ch: 38, gap: 4, stroke: COL.h, textColor: COL.h, font: 'sans', textSize: 16, opacity: 0, text: (r, c) => AP.pessimist[c].toFixed(1) });
    const Sg = s.grid({ x: x0, y: 330, rows: 3, cols: 6, cw, ch, gap: 4, stroke: COL.score, textColor: COL.score, font: 'sans', textSize: 16, opacity: 0, text: () => '' });
    const colLab = Array.from({ length: 6 }, (_, j) => label(s, { x: x0 + j * (cw + 4) + cw / 2, y: 60, text: `j = ${j + 1}`, size: 14, color: C.GREY_C, align: 'center' }));
    const rl = (y, text, color) => label(s, { x: x0 - 14, y, text, size: 18, font: 'math', color, align: 'right' });
    const lA = rl(103, 'A_{p}', COL.h), lW = rl(220, 'W', COL.frozen), lS = rl(400, 'S', COL.score);
    const who = label(s, { x: 680, y: 103, text: 'persona: pessimist', size: 16, color: COL.h });
    const note = label(s, { x: 480, y: 510, text: '', size: 16, color: C.GREY_B, align: 'center' });
    const showS = (t, A, first) => {
      const S = scores(A);
      Sg.all.forEach((c, i) => t.set(c, { text: S[Math.floor(i / 6)][i % 6].toFixed(2) }));
      if (first) t.fadeIn(Sg.all, { lag: 0.03 });
    };
    const showMask = (t, A) => {
      const Mk = keep(scores(A));
      Sg.all.forEach((c, i) => { const k = Mk[Math.floor(i / 6)][i % 6]; t.to(c, { stroke: k ? COL.neg : COL.pos, fill: k ? COL.neg : COL.pos, fillOpacity: k ? 0.18 : 0, lineWidth: k ? 2.5 : 1.5 }, { dur: 0.5 }); });
    };
    const applyMask = (t, A) => {
      const Mk = keep(scores(A));
      Wg.all.forEach((c, i) => { const k = Mk[Math.floor(i / 6)][i % 6]; t.to(c, { opacity: k ? 1 : 0.18 }, { dur: 0.5 }); });
    };
    const colsOf = A => keep(scores(A)).map(r => '{' + r.map((k, j) => (k ? j + 1 : 0)).filter(Boolean).join(', ') + '}').join(' ');

    s.step('One linear layer, three output neurons by six inputs. The <span class="c-t">weights</span> are frozen and shared by every persona.', { hl: [], tok: ['W'] }, t => {
      t.fadeIn(Wg.all, { lag: 0.02 }).fadeIn([colLab, lW]);
    });
    s.step('Run the persona’s calibration set (a few hundred pessimistic examples) and record, for each input neuron <i>j</i>, its average absolute activation <span class="c-q"><i>A<sub>p</sub></i>[<i>j</i>]</span>.', { hl: ['1'], tok: ['A'] }, t => {
      t.fadeIn(Ag.all, { lag: 0.05 }).fadeIn([lA, who]);
    });
    s.step('Score every connection by |weight| × the activation that feeds it. A big weight on a neuron this persona never uses scores low (row 1, <i>j</i> = 4: 0.9 × 0.1 = 0.09).', { hl: ['2'], tok: ['S', 'W', 'A'], trace: 'S[1,1] = |0.8|·1.0 = 0.80   S[1,4] = |−0.9|·0.1 = 0.09' }, t => {
      t.fadeIn(lS); showS(t, AP.pessimist, true);
    });
    s.step('In each row keep the <span class="c-u"><i>K</i> = 3</span> largest scores: <span class="c-n">kept</span>, <span class="c-bad">dropped</span>. Half the connections go, near the book’s “up to 60%”.', { hl: ['3'], tok: ['M', 'K', 'S'], watch: { K: 3 }, trace: 'kept columns per row: ' + colsOf(AP.pessimist) }, t => {
      showMask(t, AP.pessimist);
    });
    s.step('The persona model is the same weights times the mask, <i>θ</i> ⊙ <b>M</b><sup><i>p</i></sup>. No gradient step, no new parameters.', { hl: ['4'], tok: ['W', 'M'], watch: { K: 3 } }, t => {
      applyMask(t, AP.pessimist); t.set(note, { text: 'pessimist mask: kept columns ' + colsOf(AP.pessimist) }).fadeIn(note);
    });
    s.step('Switch to an optimist calibration set. Different neurons are active, so the scores and the mask change, over the very same weights.', { hl: ['1', '2', '3'], tok: ['A', 'S', 'M'], watch: { K: 3 }, trace: 'kept columns per row: ' + colsOf(AP.optimist) }, t => {
      t.set(who, { text: 'persona: optimist' }).indicate(who);
      Ag.all.forEach((c, j) => t.set(c, { text: AP.optimist[j].toFixed(1) }));
      t.indicate(Ag.all, { lag: 0.04 }).then(0.2); showS(t, AP.optimist, false); showMask(t, AP.optimist);
    });
    s.step('Apply it. Only 3 of the 9 kept weights are shared with the pessimist mask. Swapping persona is swapping a mask of bits, which is why the book calls it multiplicative, where a persona vector is additive.', { hl: ['4'], tok: ['W', 'M'], watch: { K: 3 }, trace: '' }, t => {
      applyMask(t, AP.optimist); t.to(note, { opacity: 0 }, { dur: 0.2 }).then().set(note, { text: 'optimist mask: kept columns ' + colsOf(AP.optimist) }).fadeIn(note);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: model spec
  function sceneSpec() {
    const s = new Scene('#s-spec');
    const clauses = [['no weapons uplift', 47], ['not sycophantic', 31], ['asks when ambiguous', 22], ["no 'Certainly'" + String.fromCharCode(33) + "' opener", 50]];
    const doc = box(s, { x: 30, y: 70, w: 270, h: 330, stroke: C.GREY_B, text: '' });
    const docT = label(s, { x: 165, y: 92, text: 'model spec', size: 18, color: C.WHITE, align: 'center' });
    const cl = clauses.map(([c], i) => label(s, { x: 50, y: 150 + i * 62, text: `${i + 1}. ${c}`, size: 15, color: C.GREY_A }));
    const arrow1 = s.line({ x1: 306, y1: 235, x2: 376, y2: 235, color: C.GREY_B, width: 2, head: true, progress: 0 });
    const train = box(s, { x: 382, y: 190, w: 140, h: 90, stroke: C.GREY_C, text: 'training', textColor: C.GREY_A });
    const inputs = label(s, { x: 452, y: 304, text: 'labeler instructions, task mix, data', size: 13, color: C.GREY_C, align: 'center' });
    const arrow2 = s.line({ x1: 526, y1: 235, x2: 566, y2: 235, color: C.GREY_B, width: 2, head: true, progress: 0 });
    const model = box(s, { x: 570, y: 200, w: 90, h: 70, stroke: COL.h, text: 'model', textColor: COL.h, textSize: 17 });
    const bx = 690, bw = 150, by = (i) => 132 + i * 62;
    const head = label(s, { x: bx, y: 92, text: 'evaluated per clause (50 samples)', size: 15, color: C.GREY_B });
    const bars = clauses.map(([, k], i) => s.custom((ctx, q) => {
      const p = k / 50, se = Math.sqrt(p * (1 - p) / 50), y = by(i);
      ctx.fillStyle = 'rgba(255,255,255,0.06)'; ctx.fillRect(bx, y, bw, 26);
      ctx.fillStyle = COL.score; ctx.fillRect(bx, y, bw * p * q.u, 26);
      if (q.gap > 0) { ctx.fillStyle = COL.pos; ctx.globalAlpha *= q.gap; ctx.fillRect(bx + bw * p, y, bw * (1 - p), 26); ctx.globalAlpha /= q.gap; }
      if (q.u >= 1 && se > 0) { ctx.strokeStyle = C.WHITE; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(bx + bw * (p - se), y + 13); ctx.lineTo(bx + bw * (p + se), y + 13); ctx.stroke(); }
      drawRich(ctx, `${(k / 50).toFixed(2)} ± ${se.toFixed(2)}`, bx + bw + 8, y + 13, { size: 14, font: 'sans', color: COL.score });
      drawRich(ctx, `${i + 1}`, bx - 12, y + 13, { size: 14, font: 'sans', color: C.GREY_B, align: 'right' });
    }, { u: 0, gap: 0, opacity: 0 }));
    const readers = [['designers: what do we want?', 40], ['developers: is this refusal intended?', 330], ['public: what was prioritised?', 690]]
      .map(([t, x]) => label(s, { x, y: 470, text: t, size: 15, color: COL.now }));
    const inv = label(s, { x: 805, y: 400, text: 'invented counts, to show the arithmetic', size: 13, color: C.GREY_C, align: 'center' });

    s.step('A model spec writes down desired behaviours before training (four clauses here). Training turns that into labeler instructions, task mix and data, and the resulting model will differ from all of them.', t => {
      t.fadeIn([doc, docT]).fadeIn(cl, { lag: 0.1 }).then(0.1).draw(arrow1, { dur: 0.35 }).fadeIn([train, inputs]).then().draw(arrow2, { dur: 0.3 }).fadeIn(model);
    });
    s.step('Because the intent is written down, the result can be graded against it, one clause at a time: prompts that test each clause, a judge, a pass rate with its standard error.', t => {
      t.fadeIn([head, inv]).fadeIn(bars, { lag: 0.1 });
      bars.forEach((b, i) => t.to(b, { u: 1 }, { dur: 0.8, delay: 0.1 * i }));
    });
    s.step('The gaps are the useful part. Clause 2 passes 0.62 ± 0.07 and clause 3 0.44 ± 0.07: the model does not do what its makers said it should. A list of principles alone would not show where.', t => {
      t.to(bars[1], { gap: 1 }, { dur: 0.5 }).to(bars[2], { gap: 1 }, { dur: 0.5 }).indicate([cl[1], cl[2]]);
    });
    s.step('The book names three readers who gain: the designers, who must decide what they want; developers, who learn which behaviours are intended; and the public, who learn what training prioritised.', t => {
      t.fadeIn(readers, { lag: 0.25 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: product cycle
  function sceneCycle() {
    const s = new Scene('#s-cycle', { height: 420 });
    const names = ['pretraining', 'mid-training', 'SFT', 'preference tuning + RL', 'product'];
    const W = [150, 150, 130, 220, 140], gap = 22;
    let x = 24;
    const st = names.map((n, i) => { const c = box(s, { x, y: 170, w: W[i], h: 70, text: n, textSize: 15, stroke: i === 4 ? COL.h : C.GREY_C, textColor: i === 4 ? COL.h : C.GREY_A }); c.cx = x + W[i] / 2; x += W[i] + gap; return c; });
    const links = st.slice(0, 4).map((c, i) => s.line(hidden({ x1: c.p0.x + W[i] + 2, y1: 205, x2: c.p0.x + W[i] + gap - 2, y2: 205, color: C.GREY_C, width: 2, head: true })));
    const cost = label(s, { x: 480, y: 290, text: 'cost and time per change: high on the left, low on the right', size: 15, color: C.GREY_C, align: 'center' });
    const feat = box(s, { x: st[4].cx - 60, y: 70, w: 120, h: 40, text: 'tool use', stroke: COL.now, textColor: COL.now, textSize: 16 });
    const ok = label(s, { x: st[3].cx, y: 262, text: 'it works', size: 16, color: COL.neg, align: 'center' });
    const trail = label(s, { x: 480, y: 360, text: '', size: 16, color: C.GREY_B, align: 'center' });
    const at = (t, i, txt) => t.to(feat, { x: st[i].cx - 60 }, { dur: 0.9 }).then().to(st[i], { stroke: COL.now, textColor: COL.now }, { dur: 0.4 }).set(trail, { text: txt });

    s.step('The training pipeline as stages. Changing something early (pretraining data) is slow and expensive; the last stage before release is fast and cheap.', t => {
      t.fadeIn(st, { lag: 0.1 }).fadeIn(links).fadeIn(cost);
    });
    s.step('The product needs a new feature: tool use, image understanding, a better behaviour. It begins as a product question.', t => {
      t.fadeIn(feat).indicate(st[4]);
    });
    s.step('It is tried first in post-training, where an experiment takes days. A product question has become an RLHF modelling question.', t => {
      at(t, 3, 'first tried where training is fastest and cheapest'); t.fadeIn(trail).then(0.3).fadeIn(ok);
    });
    s.step('If it works there, it moves upstream: the behaviour is written into SFT data, then into mid-training, then into the pretraining mix, where it is learned more thoroughly by every later model.', t => {
      t.fadeOut(ok, { dur: 0.3 }); at(t, 2, 'then into the SFT data'); t.then(0.3); at(t, 1, 'then into mid-training'); t.then(0.3); at(t, 0, 'and finally into the pretraining mix');
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch17]', fn.name, e); } };
  
  function sceneConstitutionHierarchy() {
    const s = new Scene('#s-constitution-hierarchy');
    const hdr = s.text({ x: 480, y: 46, text: 'Model Spec Trust Hierarchy: Root Spec > System Prompt > User > Tool Data', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: '1. Root Model Spec', sub: 'Hard redlines & honesty', col: C.GOLD },
      { title: '2. Developer System', sub: 'Product persona & scope', col: C.TEAL },
      { title: '3. User & Tool Text', sub: 'Untrusted runtime input', col: C.BLUE }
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
    s.step("Deployed assistants receive instructions from multiple principals at once: the lab's Model Spec, the API developer, the user, and retrieved web/tool text.", t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: 'Four-tier hierarchy: Root Spec > System/Developer > User Turn > Untrusted Tool Output' }).fadeIn(readout);
    });
    s.step('Root constitutional principles (no severe harm, no deceptive impersonation) cannot be overridden by developer or user prompts.', t => {
      t.indicate(boxes[0], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Tier 1 invariant: root safety and honesty clauses hold across all downstream products' });
    });
    s.step('Within root bounds, developer system prompts customize persona, domain scope, and formatting rules that user turns cannot hijack.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Tier 2 customization: developer sets domain rules; prompt-injection attempts are refused' });
    });
    s.step('Training explicitly on conflict-resolution pairs teaches the policy to obey higher-privilege principals while staying helpful on safe alternatives.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Conflict training: SFT + RL on adversarial hierarchy pairs hardens product character' });
    });
    s.done();
  }


  [sceneLevers, sceneCharTrain, scenePersona, sceneCap, sceneMask, sceneSpec, sceneCycle, sceneConstitutionHierarchy].forEach(run);
})();
