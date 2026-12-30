/* Lambert, RLHF, Chapter 5 (Reward modeling) — scenes. Interactive and measured figures are in ch05-widgets.js. */
(function () {
  'use strict';
  const { Scene, C, axes, bar } = Companion;
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.0004 ? '−' : '') + Math.abs(v).toFixed(3);
  const sig = z => 1 / (1 + Math.exp(-z));

  // The colour key of the whole companion: one colour per quantity.
  const COL = { pol: C.BLUE, ref: C.TEAL, r: C.GOLD, A: C.ORANGE, V: C.MAROON_A, kl: C.PURPLE_A, yc: C.GREEN, yr: C.RED,
    samp: C.PINK, cur: C.YELLOW, grey: C.GREY_C, mask: C.GREY_B, hid: C.GREY_A, loss: C.WHITE };

  // A row of token cells. kinds: 'p' prompt (grey), 'c' chosen/correct, 'r' rejected/wrong, 's' separator, 'pad'.
  function tokens(s, o) {
    const out = [];
    let x = o.x;
    o.toks.forEach(([t, kind]) => {
      const w = o.w || 58;
      const col = kind === 'p' ? COL.grey : kind === 'c' ? COL.yc : kind === 'r' ? COL.yr : kind === 's' ? COL.cur : kind === 'pad' ? C.GREY_D : C.WHITE;
      out.push(s.cell(hidden({ x, y: o.y, w, h: o.h || 34, radius: 5, text: t, font: 'mono', textSize: o.size || 14,
        stroke: kind === 'pad' ? C.GREY_D : col, textColor: kind === 'pad' ? C.GREY_C : col, dash: kind === 'pad' ? [4, 4] : null,
        fill: col, fillOpacity: kind === 'c' || kind === 'r' ? 0.08 : 0 })));
      x += w + (o.gap ?? 5);
    });
    return out;
  }
  const cx = c => c.p0.x + c.p0.w / 2;

  // ------------------------------------------------------------------ scene 1: where the reward model sits (Fig. 14)
  function sceneLoop() {
    const s = new Scene('#s-loop');
    const box = (p, col) => s.cell(hidden(Object.assign({ radius: 10, font: 'sans', textSize: 18, stroke: col, textColor: col, lineWidth: 2 }, p)));
    const prompts = box({ x: 30, y: 30, w: 210, h: 56, text: 'prompt x: “A dog is…”', textSize: 16 }, C.GREY_A);
    const policy = box({ x: 330, y: 24, w: 250, h: 70, text: 'policy π_{θ}', font: 'math', textSize: 24 }, COL.pol);
    const comp = box({ x: 330, y: 150, w: 250, h: 50, text: 'y: “man’s best friend”', textSize: 16 }, COL.samp);
    const rm = box({ x: 690, y: 140, w: 240, h: 70, text: 'reward model r_{θ}', font: 'math', textSize: 23 }, COL.r);
    const rOut = s.text(hidden({ x: 810, y: 236, text: 'r_{θ}(y | x) = 1.70', size: 20, color: COL.r, align: 'center' }));
    const ref = box({ x: 30, y: 140, w: 230, h: 70, text: 'reference π_{ref}, frozen', font: 'math', textSize: 20 }, COL.ref);
    const kl = box({ x: 20, y: 290, w: 270, h: 60, text: '−β · KL = −0.1 × 3.0 = −0.30', textSize: 16 }, COL.kl);
    const sum = box({ x: 782, y: 296, w: 56, h: 56, radius: 28, text: '+', textSize: 28 }, C.GREY_A);
    const total = s.text(hidden({ x: 848, y: 336, text: '= 1.40', size: 20, font: 'sans', color: COL.r }));
    const totalLab = s.text(hidden({ x: 848, y: 306, text: 'reward for RL', size: 14, font: 'sans', color: COL.r }));
    const update = box({ x: 330, y: 440, w: 380, h: 64, text: 'RL update:  θ ← θ + α ∇_{θ} J(θ)', font: 'math', textSize: 20 }, COL.pol);
    const ar = (x1, y1, x2, y2, col) => s.arrow(hidden({ x1, y1, x2, y2, color: col || C.GREY_B, width: 2.2 }));
    const aPrompt = ar(240, 58, 328, 58);
    const aGen = ar(455, 94, 455, 148, COL.samp);
    const aRm = ar(580, 175, 688, 175);
    const aRef = ar(330, 175, 262, 175);
    const aRefKl = ar(145, 210, 145, 288, COL.ref);
    const aPolKl = ar(420, 200, 282, 300, COL.pol);
    const lPolKl = s.text(hidden({ x: 372, y: 262, text: 'log-probs', size: 14, font: 'sans', color: COL.pol }));
    const aRmSum = ar(810, 252, 810, 294, COL.r);
    const aKlSum = ar(292, 322, 780, 324, COL.kl);
    const aSumUp = ar(796, 354, 714, 440, COL.r);
    const back1 = s.line(hidden({ x1: 330, y1: 472, x2: 300, y2: 472, color: COL.pol, width: 2.2 }));
    const back2 = ar(300, 472, 300, 84, COL.pol);
    const back3 = ar(300, 84, 328, 84, COL.pol);
    const yc = box({ x: 690, y: 40, w: 110, h: 40, text: 'y_{c}', font: 'math', textSize: 20 }, COL.yc);
    const yr = box({ x: 820, y: 40, w: 110, h: 40, text: 'y_{r}', font: 'math', textSize: 20 }, COL.yr);
    const pref = s.text(hidden({ x: 810, y: 22, text: 'people compared two answers', size: 14, font: 'sans', color: C.GREY_A, align: 'center' }));
    const aPref = ar(810, 82, 810, 138, C.GREY_B);
    const envLab = s.text(hidden({ x: 810, y: 118, text: 'plays the environment', size: 14, font: 'sans', color: C.GREY_C, align: 'center' }));

    s.step('The reinforcement-learning loop of Chapter 6, with one change. The policy writes a completion. Where RL would have an environment hand back a reward, a <span class="c-r">reward model</span> reads the completion and returns a number. The update then pushes the policy toward completions that score well.', t => {
      t.fadeIn([policy, comp, rm, rOut, update, aGen, aRm, aRmSum, aSumUp, back1, back2, back3, sum, envLab]);
    });
    s.step('A prompt <i>x</i> comes from the dataset, and the policy <span class="c-e">samples</span> a completion <i>y</i>. In RL terms the prompt is the state and the whole completion is one action.', t => {
      t.fadeIn([prompts, aPrompt]).then(0.1).indicate(prompts).then().indicate(comp);
    });
    s.step('The reward model reads <i>x</i> and <i>y</i> together and returns one number, <span class="c-r"><i>r</i><sub>θ</sub>(<i>y</i> | <i>x</i>) = 1.70</span>. Nothing in the task fixes this number. It is whatever the reward model learned, which is why the book calls it a proxy objective.', t => {
      t.indicate(rm).then().indicate(rOut, { scale: 1.12 });
    });
    s.step('A frozen copy of the starting model, the <span class="c-t">reference</span>, scores the same completion. The <span class="c-u">KL penalty</span> charges the policy for drifting away from it. With <i>β</i> = 0.1 and a log-probability ratio of 3.0 for this completion, the charge is 0.30.', t => {
      t.fadeIn([ref, aRef, aRefKl, aPolKl, lPolKl]).then(0.1).fadeIn([kl, aKlSum]).indicate(kl);
    });
    s.step('The two add up to the reward the RL algorithm sees: 1.70 − 0.30 = <span class="c-r">1.40</span>. The update raises the probability of completions with a high total, and the loop repeats on the next batch of prompts.', t => {
      t.indicate(sum).fadeIn([total, totalLab]).then(0.2).indicate(update);
    });
    s.step('Where the reward model comes from: pairs of completions that people compared, <span class="c-n">chosen</span> over <span class="c-bad">rejected</span>. Fitting that box to those pairs, and the other shapes it can take, is the rest of this chapter.', t => {
      t.fadeOut(envLab, { dur: 0.3 }).fadeIn([pref, yc, yr, aPref], { lag: 0.1 }).then().indicate(rm);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: strengths, scores and a sigmoid (eq. 12-13)
  function sceneBT() {
    const s = new Scene('#s-bt');
    const y0 = 400, unit = 80, bw = 74, xi = 90, xj = 210;
    const pI = bar(s, { x: xi, y0, w: bw, unit, v: 3, color: COL.yc, label: v => 'p_{i} = ' + (+v.toFixed(2)), size: 17, hl: 0.4 });
    const pJ = bar(s, { x: xj, y0, w: bw, unit, v: 1, color: COL.yr, label: v => 'p_{j} = ' + (+v.toFixed(2)), size: 17, hl: 0.4 });
    const base = s.line(hidden({ x1: 60, x2: 320, y1: y0, y2: y0, color: C.GREY_C, width: 1.5 }));
    const labI = s.text(hidden({ x: xi + bw / 2, y: y0 + 24, text: 'item i', size: 16, font: 'sans', color: COL.yc, align: 'center' }));
    const labJ = s.text(hidden({ x: xj + bw / 2, y: y0 + 24, text: 'item j', size: 16, font: 'sans', color: COL.yr, align: 'center' }));
    const rI = bar(s, { x: xi, y0, w: bw, unit, v: Math.log(3), color: COL.yc, label: v => 'r_{i} = ' + f2(v), size: 17, hl: 0.4 });
    const rJ = bar(s, { x: xj, y0, w: bw, unit, v: 0, color: COL.yr, label: v => 'r_{j} = ' + f2(v), size: 17, hl: 0.4 });
    const head = s.text(hidden({ x: 190, y: 40, text: 'strengths p > 0', size: 18, font: 'sans', color: C.GREY_A, align: 'center' }));
    const eq = s.text(hidden({ x: 190, y: 476, text: 'P(i > j) = 3 / (3 + 1) = 0.75', size: 20, color: C.WHITE, align: 'center' }));
    const A = axes(s, { x: 470, y: 70, w: 440, h: 300, xr: [-5, 5], yr: [0, 1], xticks: [-4, -2, 0, 2, 4], yticks: [0, 0.25, 0.5, 0.75, 1],
      xlabel: 'score gap Δ = r_{i} − r_{j}', ylabel: 'P(i > j)', size: 14 });
    const curve = A.curve(x => sig(x), { color: COL.r, width: 3 });
    const dot = A.dot({ vx: Math.log(3), vy: 0.75, color: C.YELLOW, r: 8 });
    const dot2 = A.dot({ vx: -Math.log(3), vy: 0.25, color: C.GREY_A, r: 7 });
    const hl75 = A.hline(0.75, { color: C.YELLOW, dash: [5, 5], label: '0.75' });
    const vl = A.vline(Math.log(3), { color: C.YELLOW, dash: [5, 5] });
    const dLab = s.text(hidden({ x: A.X(Math.log(3)) + 10, y: A.Y(0.75) + 26, text: 'Δ = 1.10', size: 16, font: 'sans', color: C.YELLOW }));
    const d2Lab = s.text(hidden({ x: A.X(-Math.log(3)) - 10, y: A.Y(0.25) - 24, text: 'P(j > i) = 0.25', size: 16, font: 'sans', color: C.GREY_A, align: 'right' }));
    const formula = s.text(hidden({ x: 690, y: 476, text: 'σ(z) = 1 / (1 + e^{−z})', size: 20, color: COL.r, align: 'center' }));

    s.step('The Bradley-Terry model gives each item a strength <i>p</i> &gt; 0. In a comparison, <i>i</i> beats <i>j</i> with probability <i>p<sub>i</sub></i> / (<i>p<sub>i</sub></i> + <i>p<sub>j</sub></i>). With strengths 3 and 1 that is 3/4: item <i>i</i> wins three comparisons in four, not every one.', t => {
      t.fadeIn([pI, pJ, base, labI, labJ, head, eq]);
    });
    s.step('Strengths must stay positive, which is awkward to learn. Write <i>p</i> = <i>e<sup>r</sup></i> and learn the score <span class="c-r"><i>r</i></span> instead, any real number. Strength 3 is score ln 3 = 1.10; strength 1 is score 0.', t => {
      t.fadeOut([pI, pJ], { dur: 0.4 }).fadeIn([rI, rJ], { dur: 0.5 }).set(head, { text: 'scores r = ln p, any real number' });
      t.to(eq, { opacity: 0 }, { dur: 0.2 }).then().set(eq, { text: 'P(i > j) = e^{1.10} / (e^{1.10} + e^{0}) = 0.75' }).fadeIn(eq, { dur: 0.3 });
    });
    s.step('Divide top and bottom by <i>e<sup>r<sub>i</sub></sup></i> and the probability becomes the logistic function <span class="c-r">σ</span> of the score gap Δ = <i>r<sub>i</sub></i> − <i>r<sub>j</sub></i> (eq. 13). A gap of 1.10 sits at 0.75 on the curve.', t => {
      t.fadeIn([A.frame, formula]).to(curve, { opacity: 1, u: 1 }, { dur: 1.2 }).then(0.1).fadeIn([dot, hl75, vl, dLab]);
    });
    s.step('Add 2 to both scores. Both bars rise, the gap is still 1.10, and the probability is still 0.75. Only differences of scores carry information, so a reward model’s output means nothing until it is compared with another completion’s.', t => {
      t.to(rI, { v: Math.log(3) + 2 }, { dur: 0.9 }).to(rJ, { v: 2 }, { dur: 0.9 }).then(0.1).indicate(dLab).indicate(dot);
    });
    s.step('The same curve answers the reverse question. <i>j</i> beats <i>i</i> with probability σ(−1.10) = 0.25, and the two add up to 1. A gap of 3 would give 0.95; the curve never reaches 1, so no finite gap makes a preference certain.', t => {
      t.fadeIn([dot2, d2Lab]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: the book's reward model, line by line (pp. 42-43)
  function sceneBTCode() {
    const VAR = { attention_mask: COL.mask, lengths: COL.cur, hidden: COL.hid, seq_repr: COL.hid, rewards: COL.r,
      rewards_chosen: COL.yc, rewards_rejected: COL.yr, loss: COL.loss };
    const s = new Scene('#s-btcode', { code: { title: 'BradleyTerryRewardModel and its loss (pp. 42–43)', lang: 'py', vars: VAR, lines: [
      ['1', 'lengths = attention_mask.sum(dim=1) - 1'],
      ['2', 'batch_idx = torch.arange(hidden.size(0))'],
      ['3', 'seq_repr = hidden[batch_idx, lengths]'],
      ['4', 'rewards = self.head(seq_repr).squeeze(-1)'],
      ['5', 'rewards_chosen = model(**inputs_chosen)'],
      ['6', 'rewards_rejected = model(**inputs_rejected)'],
      ['7', 'loss = -logsigmoid(rewards_chosen'],
      ['', '         - rewards_rejected).mean()'],
    ] } });
    const P = [['What', 'p'], ['is', 'p'], ['2+3', 'p'], ['?', 'p']];
    const Q = [['Pick', 'p'], ['a', 'p'], ['hue', 'p']];
    const rows = [
      { lab: 'chosen, pair 1', y: 46, toks: P.concat([['It', 'c'], ['is', 'c'], ['5', 'c'], ['eos', 'c']]), r: 2.1 },
      { lab: 'chosen, pair 2', y: 118, toks: Q.concat([['Blue', 'c'], ['eos', 'c'], ['pad', 'pad'], ['pad', 'pad'], ['pad', 'pad']]), r: 0.4 },
      { lab: 'rejected, pair 1', y: 226, toks: P.concat([['It', 'r'], ['is', 'r'], ['6', 'r'], ['eos', 'r']]), r: 0.6 },
      { lab: 'rejected, pair 2', y: 298, toks: Q.concat([['No', 'r'], ['idea', 'r'], ['eos', 'r'], ['pad', 'pad'], ['pad', 'pad']]), r: 0.9 },
    ];
    const X0 = 150, W = 58, G = 5;
    rows.forEach(rw => {
      rw.cells = tokens(s, { x: X0, y: rw.y, toks: rw.toks, w: W, gap: G });
      rw.len = rw.toks.filter(t => t[1] !== 'pad').length;
      rw.mask = rw.toks.map((t, i) => s.text(hidden({ x: X0 + i * (W + G) + W / 2, y: rw.y + 48, text: t[1] === 'pad' ? '0' : '1', size: 14, font: 'mono', color: t[1] === 'pad' ? C.GREY_C : COL.mask, align: 'center' })));
      rw.label = s.text(hidden({ x: X0 - 12, y: rw.y + 17, text: rw.lab, size: 14, font: 'sans', color: rw.lab.startsWith('chosen') ? COL.yc : COL.yr, align: 'right' }));
      rw.mlabel = s.text(hidden({ x: X0 - 12, y: rw.y + 48, text: 'mask', size: 13, font: 'mono', color: COL.mask, align: 'right' }));
      const last = rw.cells[rw.len - 1];
      rw.ptr = s.arrow(hidden({ x1: cx(last), y1: rw.y - 16, x2: cx(last), y2: rw.y - 2, color: COL.cur, width: 2.5, headSize: 8 }));
      rw.hv = s.cell(hidden({ x: 690, y: rw.y + 2, w: 64, h: 30, radius: 4, text: 'h', font: 'math', textSize: 16, stroke: COL.hid, textColor: COL.hid }));
      rw.arrowH = s.arrow(hidden({ x1: 760, y1: rw.y + 17, x2: 818, y2: rw.y + 17, color: C.GREY_B, width: 2 }));
      rw.rv = s.text(hidden({ x: 828, y: rw.y + 17, text: 'r = ' + f2(rw.r), size: 18, font: 'sans', color: rw.lab.startsWith('chosen') ? COL.yc : COL.yr }));
    });
    const headLab = s.text(hidden({ x: 786, y: 20, text: 'head: one number', size: 14, font: 'sans', color: COL.r, align: 'center' }));
    const m = [rows[0].r - rows[2].r, rows[1].r - rows[3].r], sg = m.map(sig), li = m.map(v => -Math.log(sig(v)));
    const out = range(2).map(i => s.text(hidden({ x: 150, y: 400 + i * 34, text: `pair ${i + 1}:  Δ = ${f2(rows[i].r)} − ${f2(rows[i + 2].r)} = ${f2(m[i])}    σ(Δ) = ${f3(sg[i])}    −log σ(Δ) = ${f3(li[i])}`, size: 17, font: 'sans', color: i ? COL.yr : C.GREY_A })));
    const meanT = s.text(hidden({ x: 150, y: 476, text: `loss = mean = ${f3((li[0] + li[1]) / 2)}`, size: 19, font: 'sans', color: C.WHITE }));
    const grad = s.text(hidden({ x: 150, y: 512, text: `push on the scores, 1 − σ(Δ):  pair 1 ${f3(1 - sg[0])},  pair 2 ${f3(1 - sg[1])}`, size: 17, font: 'sans', color: C.YELLOW }));
    const ch = rows.slice(0, 2), rj = rows.slice(2);
    const all = rows.flatMap(r => [r.cells, r.mask, r.label, r.mlabel]);

    s.step('Two preference pairs, batched the way the book’s data loader would: one batch of <span class="c-n">chosen</span> sequences, one of <span class="c-bad">rejected</span>. Each holds the prompt tokens (grey) and the completion. Short rows are padded on the right, and <code>attention_mask</code> marks the real tokens with 1.', { hl: [], tok: ['attention_mask'], watch: {} }, t => {
      t.fadeIn(all, { lag: 0.02 });
    });
    s.step('Line 1 finds the last real token of each row: the number of ones in the mask, minus one. For the chosen batch that is position 7 and position 4 (counting from 0). With right padding this is the end-of-sequence token.', { hl: ['1'], tok: ['attention_mask', 'lengths'], watch: { lengths: '[7, 4]' } }, t => {
      t.indicate(ch.flatMap(r => r.mask), { color: COL.cur, dur: 0.5 }).then(0.1).fadeIn(ch.map(r => r.ptr)).indicate(ch.map(r => r.cells[r.len - 1]));
    });
    s.step('Lines 2 and 3 read the final hidden state at exactly that position, one vector per row. Because the model is causal, that vector has seen the prompt and the whole completion and nothing after it.', { hl: ['2', '3'], tok: ['hidden', 'lengths', 'seq_repr'], watch: { lengths: '[7, 4]', seq_repr: '(2, H)' } }, t => {
      ch.forEach(r => t.fly(r.cells[r.len - 1], r.hv, { dur: 0.7, set: { text: 'h' } }));
      t.then().fadeIn(ch.map(r => r.hv));
    });
    s.step('Line 4 is the whole reward head: a linear layer from the hidden size to 1. Each chosen sequence gets one number, <span class="c-n">2.10</span> and <span class="c-n">0.40</span>.', { hl: ['4', '5'], tok: ['seq_repr', 'rewards', 'rewards_chosen'], watch: { lengths: '[7, 4]', rewards_chosen: '[2.10, 0.40]' } }, t => {
      t.fadeIn([headLab]).fadeIn(ch.map(r => r.arrowH), { lag: 0.1 }).then().fadeIn(ch.map(r => r.rv), { lag: 0.15 });
    });
    s.step('Line 6 runs the same model on the rejected batch: last real tokens at 7 and 5, scores <span class="c-bad">0.60</span> and <span class="c-bad">0.90</span>. The chosen and rejected completions of a pair never meet inside the model; they meet only in the loss.', { hl: ['6'], tok: ['rewards_rejected'], watch: { lengths: '[7, 5]', rewards_chosen: '[2.10, 0.40]', rewards_rejected: '[0.60, 0.90]' } }, t => {
      t.fadeIn(rj.map(r => r.ptr)).then(0.1);
      rj.forEach(r => t.fly(r.cells[r.len - 1], r.hv, { dur: 0.6, set: { text: 'h' } }));
      t.then().fadeIn(rj.map(r => r.hv)).fadeIn(rj.map(r => r.arrowH)).then().fadeIn(rj.map(r => r.rv), { lag: 0.15 });
    });
    s.step(`Line 7 is the loss of eq. 17 on each pair’s gap. Pair 1 is ranked right by 1.50, so its loss is small, ${f3(li[0])}. Pair 2 is ranked wrong, the rejected answer scoring 0.50 higher, and its loss is ${f3(li[1])}. The batch loss is their mean.`, { hl: ['7'], tok: ['rewards_chosen', 'rewards_rejected', 'loss'], watch: { rewards_chosen: '[2.10, 0.40]', rewards_rejected: '[0.60, 0.90]', loss: f3((li[0] + li[1]) / 2) },
      trace: `${s.v('loss', 'loss')} = ½ [ −log σ(${s.v('rewards_chosen', '2.10')} − ${s.v('rewards_rejected', '0.60')})<br>&nbsp;&nbsp;&nbsp;&nbsp;− log σ(${s.v('rewards_chosen', '0.40')} − ${s.v('rewards_rejected', '0.90')}) ] = ${s.v('loss', f3((li[0] + li[1]) / 2))}` }, t => {
      t.fadeIn(out, { lag: 0.4 }).then(0.2).fadeIn(meanT);
    });
    s.step(`The gradient of −log σ(Δ) with respect to Δ is −(1 − σ(Δ)). Pair 2, the one the model gets wrong, gets a push ${(((1 - sg[1]) / (1 - sg[0]))).toFixed(1)} times larger than pair 1. Pairs the model already ranks by a wide margin contribute almost nothing.`, { hl: ['7'], tok: ['loss'] }, t => {
      t.fadeIn(grad).indicate(out[1]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: the outcome reward model (pp. 45-47)
  function sceneORM() {
    const VAR = { hidden: COL.hid, logits_per_token: COL.r, labels: COL.yc, mask: COL.mask, loss: COL.loss };
    const s = new Scene('#s-orm', { code: { title: 'ORM loss, simplified (p. 46)', lang: 'py', vars: VAR, lines: [
      ['1', 'hidden = model.lm(**inputs).hidden_states[-1]'],
      ['2', 'logits_per_token = model.head(hidden).squeeze(-1)'],
      ['3', 'mask = labels != -100'],
      ['4', 'loss = F.binary_cross_entropy_with_logits('],
      ['', '    logits_per_token[mask], labels[mask].float())'],
    ] } });
    const prompt = [['eos', 'p'], ['Joy', 'p'], ['can', 'p'], ['…', 'p'], ['?', 'p']];
    const good = [['The', 'c'], ['answer', 'c'], ['is', 'c'], ['5', 'c'], ['.', 'c'], ['eos', 'c']];
    const bad = [['The', 'r'], ['answer', 'r'], ['is', 'r'], ['3', 'r'], ['.', 'r'], ['eos', 'r']];
    const X0 = 120, W = 66, G = 6, Y = 70;
    const tk = tokens(s, { x: X0, y: Y, toks: prompt.concat(good), w: W, gap: G, size: 14 });
    const tkBad = tokens(s, { x: X0, y: Y, toks: prompt.concat(bad), w: W, gap: G, size: 14 }).slice(5);
    const xs = i => X0 + i * (W + G) + W / 2;
    const rowLab = (y, text, col) => s.text(hidden({ x: X0 - 12, y, text, size: 16, font: 'sans', color: col, align: 'right' }));
    const L = { tok: rowLab(Y + 17, 'tokens', C.GREY_A), lab: rowLab(150, 'labels', COL.yc), w: rowLab(205, 'logit w_{t}', COL.r),
      p: rowLab(250, 'p_{t} = σ(w_{t})', COL.r), bce: rowLab(300, '−log p_{t}', C.WHITE) };
    const pG = [0.92, 0.88, 0.95, 0.99, 0.97, 0.94], pB = [0.70, 0.64, 0.55, 0.22, 0.18, 0.15];
    const logit = p => Math.log(p / (1 - p));
    const labs = range(11).map(i => s.text(hidden({ x: xs(i), y: 150, text: i < 5 ? '−100' : '1', size: 17, font: 'mono', color: i < 5 ? C.GREY_C : COL.yc, align: 'center' })));
    const wT = range(6).map(i => s.text(hidden({ x: xs(i + 5), y: 205, text: f2(logit(pG[i])), size: 17, font: 'sans', color: COL.r, align: 'center' })));
    const pT = range(6).map(i => s.text(hidden({ x: xs(i + 5), y: 250, text: pG[i].toFixed(2), size: 18, font: 'sans', color: COL.r, align: 'center' })));
    const bT = range(6).map(i => s.text(hidden({ x: xs(i + 5), y: 300, text: f3(-Math.log(pG[i])), size: 17, font: 'sans', color: C.WHITE, align: 'center' })));
    const maskBox = s.cell(hidden({ x: X0 - 4, y: Y - 6, w: 5 * (W + G) - G + 8, h: 104, radius: 6, stroke: C.GREY_C, dash: [5, 5], text: '' }));
    const maskLab = s.text(hidden({ x: X0 + (5 * (W + G) - G) / 2, y: Y - 18, text: 'masked: no loss', size: 14, font: 'sans', color: C.GREY_C, align: 'center' }));
    const sumG = pG.reduce((a, p) => a - Math.log(p), 0) / 6, sumB = pB.reduce((a, p) => a - Math.log(1 - p), 0) / 6;
    const lossT = s.text(hidden({ x: X0, y: 352, text: `loss = mean over the 6 completion tokens = ${f3(sumG)}`, size: 18, font: 'sans', color: C.WHITE }));
    const verdict = s.text(hidden({ x: X0 + 8 * (W + G), y: 30, text: 'verifier: correct → 1', size: 15, font: 'sans', color: COL.yc, align: 'center' }));
    const meanP = pG.reduce((a, b) => a + b, 0) / 6, meanW = pG.reduce((a, p) => a + logit(p), 0) / 6;
    const agg1 = s.text(hidden({ x: X0, y: 410, text: `mean of p_{t} = ${meanP.toFixed(3)}   (the response score in fig. 16)`, size: 19, font: 'sans', color: COL.r }));
    const agg2 = s.text(hidden({ x: X0, y: 446, text: `eq. 20:  σ(mean of w_{t}) = σ(${f2(meanW)}) = ${sig(meanW).toFixed(3)}`, size: 19, font: 'sans', color: COL.r }));
    const agg3 = s.text(hidden({ x: X0, y: 486, text: 'the sigmoid of the average is not the average of the sigmoids', size: 17, font: 'sans', color: C.GREY_A }));

    s.step('An outcome reward model sees a prompt and a finished completion, here a correct one. A verifier or the dataset says whether the final answer is right, so each completion carries one label, 1 or 0. No second completion is needed.', { hl: [], tok: [], watch: {} }, t => {
      t.fadeIn(tk, { lag: 0.03 }).fadeIn([L.tok, verdict]);
    });
    s.step('The label is copied onto every completion token, and every prompt token gets −100. Line 3’s mask is True exactly where the label is not −100, so the prompt never contributes to the loss.', { hl: ['3'], tok: ['labels', 'mask'], watch: { 'mask.sum()': 6 } }, t => {
      t.fadeIn(L.lab).fadeIn(labs, { lag: 0.05 }).then(0.1).fadeIn([maskBox, maskLab]);
    });
    s.step('Lines 1 and 2: the head turns every token’s hidden state into one <span class="c-r">logit <i>w<sub>t</sub></i></span>, and σ(<i>w<sub>t</sub></i>) is the predicted probability that this completion ends correct. These are the probabilities printed in the book’s fig. 16.', { hl: ['1', '2'], tok: ['hidden', 'logits_per_token'], watch: { 'logits_per_token': '(1, 11)' } }, t => {
      t.fadeIn([L.w, L.p]).fadeIn(wT, { lag: 0.06 }).then(0.1).fadeIn(pT, { lag: 0.06 });
    });
    s.step(`Line 4 is binary cross-entropy at each unmasked token: −log <i>p<sub>t</sub></i> when the label is 1. The loss is their mean, ${f3(sumG)} (eq. 19 with <i>T</i> = 6).`, { hl: ['4'], tok: ['logits_per_token', 'labels', 'mask', 'loss'], watch: { loss: f3(sumG) },
      trace: `${s.v('loss', 'loss')} = (0.083 + 0.128 + 0.051 + 0.010 + 0.030 + 0.062) / 6 = ${s.v('loss', f3(sumG))}` }, t => {
      t.fadeIn(L.bce).fadeIn(bT, { lag: 0.06 }).then(0.1).fadeIn(lossT);
    });
    s.step(`Now a wrong completion of the same prompt. Its label is 0 on every token, so each token is pushed toward <i>p</i> = 0 and costs −log(1 − <i>p<sub>t</sub></i>). The tokens “The answer is” are identical in both completions and get opposite labels. What the model can learn for them is the chance that a completion starting this way ends correct.`, { hl: ['4'], tok: ['labels', 'loss'], watch: { loss: f3(sumB) },
      trace: `${s.v('loss', 'loss')} = mean of −log(1 − ${s.v('logits_per_token', 'p')}) = ${s.v('loss', f3(sumB))}` }, t => {
      t.fadeOut(tk.slice(5), { dur: 0.3 }).fadeIn(tkBad, { dur: 0.3 });
      t.set(verdict, { text: 'verifier: wrong → 0', color: COL.yr }).set(L.lab, { color: COL.yr });
      labs.slice(5).forEach(l => t.set(l, { text: '0', color: COL.yr }));
      range(6).forEach(i => { t.to(pT[i], { opacity: 0 }, { dur: 0.2 }).to(wT[i], { opacity: 0 }, { dur: 0.2 }).to(bT[i], { opacity: 0 }, { dur: 0.2 }); });
      t.then();
      range(6).forEach(i => { t.set(wT[i], { text: f2(logit(pB[i])) }).set(pT[i], { text: pB[i].toFixed(2) }).set(bT[i], { text: f3(-Math.log(1 - pB[i])) }); });
      t.set(L.bce, { text: '−log(1 − p_{t})' }).set(lossT, { text: `loss = mean over the 6 completion tokens = ${f3(sumB)}` });
      t.fadeIn(wT, { lag: 0.05 }).fadeIn(pT, { lag: 0.05 }).fadeIn(bT, { lag: 0.05 });
    });
    s.step('At inference the per-token probabilities are pooled into one score. Back on the correct completion: their mean is 0.942. Eq. 20 instead takes σ of the mean logit, 0.954. The book notes these differ, and here is by how much.', { hl: [], tok: [], watch: {}, trace: '' }, t => {
      t.fadeOut(tkBad, { dur: 0.3 }).fadeIn(tk.slice(5), { dur: 0.3 }).set(verdict, { text: 'verifier: correct → 1', color: COL.yc }).set(L.lab, { color: COL.yc });
      labs.slice(5).forEach(l => t.set(l, { text: '1', color: COL.yc }));
      range(6).forEach(i => { t.set(wT[i], { text: f2(logit(pG[i])) }).set(pT[i], { text: pG[i].toFixed(2) }).set(bT[i], { text: f3(-Math.log(pG[i])) }); });
      t.set(L.bce, { text: '−log p_{t}' }).set(lossT, { text: `loss = mean over the 6 completion tokens = ${f3(sumG)}` });
      t.then(0.2).fadeIn(agg1).then(0.2).fadeIn(agg2).then(0.2).fadeIn(agg3);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: the process reward model (pp. 47-49)
  function scenePRM() {
    const VAR = { separator_ids: COL.cur, labels: COL.yc, logits: COL.r, mask: COL.mask, loss: COL.loss };
    const s = new Scene('#s-prm', { code: { title: 'PRM labels (TRL, p. 48) and loss (p. 49)', lang: 'py', vars: VAR, lines: [
      ['1', 'separator_ids = tokenizer.encode(step_separator)'],
      ['2', 'completions_ids = [c + separator_ids'],
      ['', '                   for c in completions_ids]'],
      ['3', 'labels = [[-100] * (len(c) - 1) + [label]'],
      ['', '          for c, label in zip(completions_ids, labels)]'],
      ['4', 'logits = model.head(hidden)   # (B, L, 3)'],
      ['5', 'mask = labels != -100'],
      ['6', 'loss = F.cross_entropy(logits[mask], labels[mask])'],
    ] } });
    const steps = [[['x', 'n'], ['=', 'n'], ['5', 'n'], ['+', 'n'], ['3', 'n']], [['x', 'n'], ['=', 'n'], ['8', 'n']], [['2x', 'n'], ['=', 'n'], ['15', 'n']]];
    const truth = [1, 1, -1], cls = { '-1': 0, 0: 1, 1: 2 };
    const probs = [[0.05, 0.10, 0.85], [0.10, 0.15, 0.75], [0.60, 0.25, 0.15]];
    const X0 = 60, W = 44, G = 4, Y = 96;
    const prompt = s.cell(hidden({ x: X0, y: Y, w: 130, h: 34, radius: 5, text: 'x − 3 = 5; 2x?', font: 'mono', textSize: 13, stroke: COL.grey, textColor: COL.grey }));
    let x = X0 + 130 + 10;
    const stepCells = [], sepCells = [], stepBoxes = [];
    steps.forEach((st, k) => {
      const x0 = x;
      stepCells.push(st.map(([t]) => { const c = s.cell(hidden({ x, y: Y, w: W, h: 34, radius: 5, text: t, font: 'mono', textSize: 15, stroke: C.GREY_A, textColor: C.WHITE })); x += W + G; return c; }));
      sepCells.push(s.cell(hidden({ x, y: Y, w: W, h: 34, radius: 5, text: '\\n\\n', font: 'mono', textSize: 14, stroke: COL.cur, textColor: COL.cur })));
      x += W + G;
      stepBoxes.push(s.text(hidden({ x: (x0 + x - G) / 2, y: Y - 22, text: `step ${k + 1}`, size: 14, font: 'sans', color: truth[k] > 0 ? COL.yc : COL.yr, align: 'center' })));
      x += 10;
    });
    const allTok = stepCells.flatMap((st, k) => st.concat([sepCells[k]]));
    const labRow = allTok.map(c => s.text(hidden({ x: cx(c), y: Y + 58, text: '−100', size: 12.5, font: 'mono', color: C.GREY_C, align: 'center' })));
    const sepIdx = sepCells.map(c => allTok.indexOf(c));
    const lab = sepIdx.map((i, k) => s.text(hidden({ x: cx(allTok[i]), y: Y + 58, text: String(cls[truth[k]]), size: 16, font: 'mono', color: truth[k] > 0 ? COL.yc : COL.yr, align: 'center' })));
    const rowL = (y, t, col) => s.text(hidden({ x: X0 - 8, y, text: t, size: 13, font: 'sans', color: col, align: 'right' }));
    const L1 = rowL(Y + 58, 'labels', COL.yc);
    const mapT = s.text(hidden({ x: 480, y: 28, text: 'rating −1, 0, +1  →  class 0, 1, 2', size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));
    // three-class bars under each boundary
    const BY = 330, BH = 110;
    const bars = sepCells.map((c, k) => range(3).map(j => bar(s, { x: cx(c) - 39 + j * 27, y0: BY, w: 22, unit: BH, v: probs[k][j], color: j === 0 ? COL.yr : j === 1 ? C.GREY_B : COL.yc, label: v => v.toFixed(2), size: 13, hl: j === cls[truth[k]] ? 1 : 0.3 })));
    const barAxis = sepCells.map(c => s.line(hidden({ x1: cx(c) - 46, x2: cx(c) + 46, y1: BY, y2: BY, color: C.GREY_C, width: 1.2 })));
    const barLab = sepCells.map(c => s.text(hidden({ x: cx(c), y: BY + 18, text: '−1  0  +1', size: 13, font: 'mono', color: C.GREY_B, align: 'center' })));
    const ce = sepCells.map((c, k) => s.text(hidden({ x: cx(c), y: BY + 50, text: `CE ${f3(-Math.log(probs[k][cls[truth[k]]]))}`, size: 15, font: 'sans', color: C.WHITE, align: 'center' })));
    const ceVals = range(3).map(k => -Math.log(probs[k][cls[truth[k]]])), ceMean = (ceVals[0] + ceVals[1] + ceVals[2]) / 3;
    const lossT = s.text(hidden({ x: 480, y: 500, text: `loss = mean over the 3 boundaries = ${f3(ceMean)};  the prompt and the other ${allTok.length - 3} tokens add nothing`, size: 17, font: 'sans', color: C.WHITE, align: 'center' }));
    const headL = s.text(hidden({ x: X0 - 8, y: BY - 60, text: 'P(class)', size: 13, font: 'sans', color: COL.r, align: 'right' }));

    s.step('A process reward model grades a chain of reasoning one step at a time. Here three steps answer “x − 3 = 5; what is 2x?”. Steps 1 and 2 are right; step 3 is wrong, since 2 × 8 is 16.', { hl: [], tok: [], watch: {} }, t => {
      t.fadeIn([prompt]).fadeIn(stepCells.flat(), { lag: 0.03 }).fadeIn(stepBoxes);
    });
    s.step('Lines 1 and 2 append a separator to every step. The book’s example uses a double newline; the companion code uses its own marker. The separator is where each step’s grade will be read.', { hl: ['1', '2'], tok: ['separator_ids'], watch: {} }, t => {
      t.fadeIn(sepCells, { lag: 0.15 }).indicate(sepCells, { lag: 0.1 });
    });
    s.step('Line 3 builds the labels: −100 on every token of a step except its last, which is the separator’s last token, and the step’s grade there. Grades −1, 0, +1 become classes 0, 1, 2 for the cross-entropy.', { hl: ['3'], tok: ['labels'], watch: { 'labels != -100': 3 } }, t => {
      t.fadeIn([L1, mapT]).fadeIn(labRow.filter((_, i) => !sepIdx.includes(i)), { lag: 0.02 }).then(0.1).fadeIn(lab, { lag: 0.2 });
    });
    s.step('Line 4: the head gives three logits at every token, a distribution over bad, neutral and good. Only the three boundary positions matter for training.', { hl: ['4'], tok: ['logits'], watch: { logits: '(1, L, 3)' } }, t => {
      t.fadeIn([headL, barAxis, barLab]).fadeIn(bars.flat(), { lag: 0.04 });
    });
    s.step(`Lines 5 and 6: cross-entropy at the boundaries, −log of the probability given to the true class. Step 3 is wrong and the model gives “bad” 0.60, so it costs ${f3(ceVals[2])}. Every other token is masked out.`, { hl: ['5', '6'], tok: ['mask', 'labels', 'logits', 'loss'], watch: { loss: f3(ceMean) },
      trace: `${s.v('loss', 'loss')} = (${ceVals.map(f3).join(' + ')}) / 3 = ${s.v('loss', f3(ceMean))}` }, t => {
      t.fadeIn(ce, { lag: 0.25 }).then(0.2).fadeIn(lossT);
    });
    s.step(`Compare the outcome model: it would put the outcome label on all ${allTok.length} completion tokens, and a wrong final answer would label steps 1 and 2 as wrong too. The process model says which step went wrong. The price is a human or a model grading every step.`, { hl: [], tok: [], trace: '' }, t => {
      t.indicate(stepBoxes[2]).indicate(stepBoxes.slice(0, 2), { color: COL.yc });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: four heads on the same tokens (5.4)
  function sceneHeads() {
    const s = new Scene('#s-heads', { poster: 4 });
    const toks = ['x', '=', '5', '+', '3', '¶', 'x', '=', '8', '¶', '2x', '=', '15', '¶'];
    const X0 = 170, W = 50, G = 4, Y = 40;
    const tc = toks.map((t, i) => s.cell(hidden({ x: X0 + i * (W + G), y: Y, w: W, h: 32, radius: 5, text: t, font: 'mono', textSize: 15,
      stroke: t === '¶' ? COL.cur : C.GREY_A, textColor: t === '¶' ? COL.cur : C.WHITE })));
    const xs = i => X0 + i * (W + G) + W / 2;
    const pr = s.cell(hidden({ x: 20, y: Y, w: 140, h: 32, radius: 5, text: 'prompt x', font: 'mono', textSize: 14, stroke: COL.grey, textColor: COL.grey }));
    const rowY = [126, 216, 306, 396];
    const name = ['RM', 'ORM', 'PRM', 'value'];
    const q = ['How good is this whole answer?', 'Does this answer end up correct?', 'Is each step sound?', 'How much reward is still to come?'];
    const col = [COL.r, COL.r, COL.r, COL.V];
    const nm = rowY.map((y, k) => s.text(hidden({ x: 20, y, text: name[k], size: 20, font: 'sans', color: col[k], bold: true })));
    const qq = rowY.map((y, k) => s.text(hidden({ x: 20, y: y + 28, text: q[k], size: 14, font: 'sans', color: C.GREY_A })));
    const pORM = [0.62, 0.63, 0.66, 0.66, 0.70, 0.71, 0.74, 0.74, 0.80, 0.82, 0.55, 0.47, 0.21, 0.19];
    const vals = [0.58, 0.59, 0.61, 0.62, 0.66, 0.66, 0.69, 0.70, 0.75, 0.76, 0.52, 0.45, 0.25, 0.23];
    const rm = s.cell(hidden({ x: X0 + 13 * (W + G) - 6, y: rowY[0] - 18, w: W + 12, h: 36, radius: 6, text: '1.30', font: 'sans', textSize: 16, stroke: COL.r, textColor: COL.r, fill: COL.r, fillOpacity: 0.12 }));
    const rmNote = s.text(hidden({ x: X0 + 13 * (W + G) - 14, y: rowY[0], text: 'one score, read at the last token  →', size: 14, font: 'sans', color: C.GREY_B, align: 'right' }));
    const orm = pORM.map((p, i) => s.text(hidden({ x: xs(i), y: rowY[1], text: p.toFixed(2).slice(1), size: 15, font: 'sans', color: COL.r, align: 'center' })));
    const prmSteps = [5, 9, 13], prmP = [0.93, 0.95, 0.07];
    const prm = prmSteps.map((i, k) => s.cell(hidden({ x: xs(i) - 26, y: rowY[2] - 17, w: 52, h: 34, radius: 6, text: prmP[k].toFixed(2).slice(1), font: 'sans', textSize: 15, stroke: k < 2 ? COL.yc : COL.yr, textColor: k < 2 ? COL.yc : COL.yr })));
    const prmNote = s.text(hidden({ x: xs(6) - 20, y: rowY[2] + 28, text: 'P(step good), read only at step ends', size: 14, font: 'sans', color: C.GREY_B, align: 'left' }));
    const val = vals.map((v, i) => s.text(hidden({ x: xs(i), y: rowY[3], text: v.toFixed(2).slice(1), size: 15, font: 'sans', color: COL.V, align: 'center' })));
    const foot = s.text(hidden({ x: 480, y: 470, text: '', size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));
    const foot2 = s.text(hidden({ x: 480, y: 500, text: '', size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));

    s.step('One prompt and one completion with three steps (¶ marks the end of a step). The last step is wrong. Four kinds of model can read these same tokens, and each answers a different question.', t => {
      t.fadeIn([pr, tc]).fadeIn(nm, { lag: 0.1 });
    });
    s.step('A Bradley-Terry <b>reward model</b> returns one number for the whole answer, read at the last token. On its own the 1.30 is not a probability; it only means something next to another completion’s score.', t => {
      t.fadeIn([qq[0], rm, rmNote]).indicate(rm);
    });
    s.step('An <b>outcome model</b> predicts at every token the chance the answer ends correct. It was trained with one label per completion, so it never learned which token caused a failure; here its estimate simply falls once the wrong step appears.', t => {
      t.fadeIn(qq[1]).fadeIn(orm, { lag: 0.04 }).then(0.1).indicate(orm.slice(10));
    });
    s.step('A <b>process model</b> speaks only at step ends and grades each step: 0.93 and 0.95 for the two good steps, 0.07 for the wrong one. Its training data names the faulty step.', t => {
      t.fadeIn([qq[2], prmNote]).fadeIn(prm, { lag: 0.2 }).then().indicate(prm[2], { color: COL.yr });
    });
    s.step('A <b>value function</b> has the same shape as the outcome model: one output per token. With a 0/1 reward at the end and no discount, the remaining return is the chance of ending correct, so the numbers look alike. The difference is where the targets come from: returns of rollouts from the current policy, refit as the policy changes.', t => {
      t.fadeIn([qq[3]]).fadeIn(val, { lag: 0.04 });
      t.set(foot, { text: 'RM, ORM and PRM are trained before RL, from fixed labels. The value function is trained during RL, on-policy,' }).set(foot2, { text: 'and is used as a baseline for advantages, not as the reward.' }).fadeIn([foot, foot2]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: Plackett-Luce (eq. 24)
  function scenePL() {
    const s = new Scene('#s-pl', { poster: 4 });
    const names = ['A', 'B', 'C', 'D'], r = [2, 1, 0.5, -1];
    const cardX = k => 90 + k * 210;
    const cards = names.map((n, k) => s.cell(hidden({ x: cardX(k), y: 50, w: 150, h: 60, radius: 8, text: `${n}:  r = ${r[k] < 0 ? '−' : ''}${Math.abs(r[k])}`, font: 'sans', textSize: 19, stroke: COL.r, textColor: COL.r })));
    const rank = s.text(hidden({ x: 480, y: 140, text: 'people ranked them  A ≻ B ≻ C ≻ D', size: 18, font: 'sans', color: C.GREY_A, align: 'center' }));
    const BX = 90, BW = 780, BY = 200, BH = 46;
    const shares = (from) => { const e = r.slice(from).map(Math.exp), z = e.reduce((a, b) => a + b, 0); return e.map(v => v / z); };
    // one stacked bar per stage
    const stageBars = range(4).map(k => {
      const sh = shares(k);
      let x = BX;
      return sh.map((p, j) => { const cell = s.cell(hidden({ x, y: BY + k * 66, w: Math.max(2, BW * p - 3), h: BH, radius: 4, text: BW * p > 70 ? `${names[k + j]} ${p.toFixed(3)}` : (BW * p > 30 ? names[k + j] : ''), font: 'sans', textSize: 15,
        stroke: j === 0 ? COL.cur : C.GREY_C, textColor: j === 0 ? COL.cur : C.GREY_B, fill: j === 0 ? COL.cur : C.GREY_C, fillOpacity: j === 0 ? 0.18 : 0.08 })); x += BW * p; return cell; });
    });
    const stageLab = range(4).map(k => s.text(hidden({ x: BX - 12, y: BY + k * 66 + BH / 2, text: `stage ${k + 1}`, size: 14, font: 'sans', color: C.GREY_A, align: 'right' })));
    const fac = range(4).map(k => s.text(hidden({ x: BX + BW + 14, y: BY + k * 66 + BH / 2, text: '× ' + shares(k)[0].toFixed(3), size: 17, font: 'sans', color: COL.cur })));
    const prod = shares(0)[0] * shares(1)[0] * shares(2)[0];
    const total = s.text(hidden({ x: 480, y: 492, text: `P(A ≻ B ≻ C ≻ D) = ${shares(0)[0].toFixed(3)} × ${shares(1)[0].toFixed(3)} × ${shares(2)[0].toFixed(3)} × 1 = ${prod.toFixed(3)}`, size: 20, color: C.WHITE, align: 'center' }));
    const bt = s.text(hidden({ x: 480, y: 524, text: 'K = 2: one stage, e^{2} / (e^{2} + e^{1}) = σ(2 − 1) = 0.731, the Bradley-Terry probability', size: 16, font: 'sans', color: COL.r, align: 'center' }));

    s.step('Four completions of one prompt, with reward-model scores, and a ranking from a labeller. The Plackett–Luce model gives the probability of that whole ranking from the scores alone.', t => {
      t.fadeIn(cards, { lag: 0.08 }).fadeIn(rank);
    });
    s.step('Stage 1: the top choice is drawn from all four, each with probability proportional to <i>e<sup>r</sup></i>, a softmax. The labeller put A first, which the scores give a 0.609 chance.', t => {
      t.fadeIn([stageLab[0]]).fadeIn(stageBars[0], { lag: 0.08 }).then(0.1).fadeIn(fac[0]).indicate(cards[0]);
    });
    s.step('Stage 2: remove A and draw again from the three that are left. B, the labeller’s second choice, now has 0.574.', t => {
      t.to(cards[0], { opacity: 0.3 }, { dur: 0.4 }).fadeIn([stageLab[1]]).fadeIn(stageBars[1], { lag: 0.08 }).then(0.1).fadeIn(fac[1]);
    });
    s.step('Stage 3 picks C over D with 0.818, and stage 4 has one item left, so it contributes 1.', t => {
      t.to(cards[1], { opacity: 0.3 }, { dur: 0.4 }).fadeIn([stageLab[2]]).fadeIn(stageBars[2], { lag: 0.08 }).fadeIn(fac[2]).then(0.2)
        .to(cards[2], { opacity: 0.3 }, { dur: 0.4 }).fadeIn([stageLab[3]]).fadeIn(stageBars[3]).fadeIn(fac[3]).then(0.1).to(cards[3], { opacity: 0.3 }, { dur: 0.4 });
    });
    s.step(`Multiply the stages: ${prod.toFixed(3)}. Training maximises the log of this product over labelled rankings, eq. 24. With two completions there is a single stage, and it is exactly the Bradley-Terry probability of eq. 13.`, t => {
      t.fadeIn(total).then(0.3).fadeIn(bt);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: LLM as a judge, asked twice (5.6)
  function sceneJudge() {
    const s = new Scene('#s-judge', { height: 470 });
    const ans = (x, y, t, c) => s.cell(hidden({ x, y, w: 250, h: 50, radius: 8, text: t, font: 'sans', textSize: 16, stroke: c, textColor: c, fill: c, fillOpacity: 0.08 }));
    const q = s.cell(hidden({ x: 330, y: 20, w: 300, h: 44, radius: 8, text: 'question: “What is 17 × 3?”', font: 'sans', textSize: 16, stroke: C.GREY_A, textColor: C.GREY_A }));
    const slotA = s.text(hidden({ x: 60, y: 120, text: 'Assistant A', size: 15, font: 'sans', color: C.GREY_B }));
    const slotB = s.text(hidden({ x: 60, y: 200, text: 'Assistant B', size: 15, font: 'sans', color: C.GREY_B }));
    const good1 = ans(60, 134, '“51.”', COL.yc), bad1 = ans(60, 214, '“Let me explain… it is 41.”', COL.yr);
    const good2 = ans(60, 214, '“51.”', COL.yc), bad2 = ans(60, 134, '“Let me explain… it is 41.”', COL.yr);
    const judge = s.cell(hidden({ x: 420, y: 150, w: 180, h: 90, radius: 12, text: 'judge LLM, T = 0', font: 'sans', textSize: 18, stroke: COL.ref, textColor: COL.ref }));
    const a1 = s.arrow(hidden({ x1: 312, y1: 196, x2: 418, y2: 196, color: C.GREY_B, width: 2 }));
    const a2 = s.arrow(hidden({ x1: 602, y1: 196, x2: 680, y2: 196, color: C.GREY_B, width: 2 }));
    const v = s.text(hidden({ x: 690, y: 182, text: '[[A]]', size: 26, font: 'mono', color: C.WHITE }));
    const vNote = s.text(hidden({ x: 690, y: 214, text: '', size: 15, font: 'sans', color: C.GREY_A }));
    const res = s.text(hidden({ x: 480, y: 330, text: '', size: 19, font: 'sans', color: C.WHITE, align: 'center' }));
    const res2 = s.text(hidden({ x: 480, y: 370, text: '', size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));
    const res3 = s.text(hidden({ x: 480, y: 420, text: '', size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));

    s.step('An LLM judge gets the MT-Bench prompt of p. 53: instructions, the question, and two answers labelled A and B. It must end with [[A]], [[B]] or [[C]] for a tie. Here A is the right answer.', t => {
      t.fadeIn([q, slotA, slotB, good1, bad1, judge, a1, a2]).then(0.2).fadeIn(v).set(vNote, { text: 'A wins' }).fadeIn(vNote);
    });
    s.step('Ask again with the two answers swapped. A judge that read the answers says [[B]], because the right answer is now in slot B. Two verdicts that agree on the same answer: it wins.', t => {
      t.fadeOut([good1, bad1, v, vNote], { dur: 0.3 }).then().fadeIn([good2, bad2]).set(v, { text: '[[B]]' }).set(vNote, { text: 'B wins: the same answer' }).fadeIn([v, vNote]);
      t.set(res, { text: 'agree → “51.” wins', color: COL.yc }).fadeIn(res);
    });
    s.step('A judge with position bias answers [[A]] both times, whatever is in slot A. The two verdicts now pick different answers, and the swap exposes it: record a tie. The book’s prompt asks the judge to avoid position bias; swapping checks whether it did.', t => {
      t.set(v, { text: '[[A]]', color: COL.yr }).set(vNote, { text: 'A wins again: a different answer' });
      t.set(res, { text: 'disagree → tie, and a sign of position bias', color: COL.yr }).indicate(v);
    });
    s.step('Temperature 0 makes each verdict repeatable, which is the book’s tip for lower variance. It does not remove bias: asking twice in the same order at temperature 0 returns the same verdict twice. Only changing the order tests it.', t => {
      t.set(res2, { text: 'T = 0: same input → same verdict (less noise)' }).set(res3, { text: 'swap the order: a different input → tests for position bias' }).fadeIn([res2, res3], { lag: 0.3 });
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch05]', fn.name, e); } };
  [sceneLoop, sceneBT, sceneBTCode, sceneORM, scenePRM, sceneHeads, scenePL, sceneJudge].forEach(run);
})();
