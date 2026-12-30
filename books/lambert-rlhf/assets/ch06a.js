/* Lambert, RLHF, Chapter 6 sections 6.1-6.2 (policy-gradient algorithms) — scenes. Interactive figures: ch06a-widgets.js.
 * Numbers that a check also produces are read from window.CH06A (assets/ch06a-data.js, written by checks/ch06a_pg.py). */
(function () {
  'use strict';
  const { Scene, C, bar, drawRich } = Companion;
  const D = window.CH06A || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const num = (v, d = 2) => (v < -0.5 * Math.pow(10, -d) ? '−' : '') + Math.abs(v).toFixed(d);
  const sgn = (v, d = 2) => (v > 0.5 * Math.pow(10, -d) ? '+' : v < -0.5 * Math.pow(10, -d) ? '−' : '') + Math.abs(v).toFixed(d);
  const sci = v => { const e = Math.floor(Math.log10(v)); return `${(v / 10 ** e).toFixed(1)} × 10<sup>−${-e}</sup>`; };
  const sciC = v => { const e = Math.floor(Math.log10(v)); return `${(v / 10 ** e).toFixed(1)} × 10^{−${-e}}`; };
  const soft = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };

  // The book's colour key, one colour per quantity on every page of this companion.
  const COL = { pi: C.BLUE, frozen: C.TEAL, R: C.GOLD, A: C.ORANGE, V: C.MAROON_A, kl: C.PURPLE_A, good: C.GREEN, bad: C.RED,
    samp: C.PINK, now: C.YELLOW, grey: C.GREY_C, ratio: C.YELLOW_D };

  const label = (s, p) => s.text(hidden(Object.assign({ size: 15, font: 'sans', color: C.GREY_B }, p)));
  const box = (s, p) => s.cell(hidden(Object.assign({ radius: 8, font: 'sans', textSize: 16, lineWidth: 2 }, p)));

  // ------------------------------------------------------------------ scene 1: the RLHF loop (Figure 19)
  function sceneLoop() {
    const s = new Scene('#s-loop');
    const toks = ['man’s', 'best', 'friend'], lp = [-1.1, -0.4, -0.2], lr = [-1.6, -0.5, -0.2], beta = 0.1, r = 0.73;
    const diff = lp.map((v, i) => v - lr[i]), kl = diff.reduce((a, b) => a + b, 0), pen = beta * kl, rt = r - pen;
    const tx = i => 318 + i * 110, tw = 102;
    const prompt = box(s, { x: 30, y: 26, w: 240, h: 54, text: 'x: “A dog is …”', stroke: C.GREY_C, textColor: C.GREY_A });
    const policy = box(s, { x: 360, y: 20, w: 240, h: 66, text: 'policy π_{θ} · trained', stroke: COL.pi, textColor: COL.pi });
    const upd = box(s, { x: 690, y: 20, w: 240, h: 66, text: 'θ ← θ + α ∇_{θ} J(θ)', font: 'math', textSize: 19, stroke: C.GREY_B, textColor: C.WHITE });
    const ref = box(s, { x: 20, y: 192, w: 210, h: 50, text: 'reference π_{ref} · frozen', stroke: COL.frozen, textColor: COL.frozen, textSize: 15 });
    const rm = box(s, { x: 740, y: 186, w: 200, h: 50, text: 'reward model r_{θ} · frozen', stroke: COL.R, textColor: COL.R, textSize: 15 });
    const val = box(s, { x: 30, y: 452, w: 250, h: 54, text: 'value model V · trained (PPO)', stroke: COL.V, textColor: COL.V, dash: [6, 5] });
    const tk = toks.map((t, i) => box(s, { x: tx(i), y: 112, w: tw, h: 40, text: t, stroke: COL.samp, textColor: C.WHITE, textSize: 17 }));
    const yLab = label(s, { x: 306, y: 132, text: 'y:', size: 17, align: 'right', color: C.GREY_A });
    const a1 = s.arrow(hidden({ x1: 272, y1: 53, x2: 356, y2: 53, color: C.GREY_C }));
    const a2 = s.arrow(hidden({ x1: 480, y1: 88, x2: 480, y2: 108, color: COL.samp }));
    const a3 = s.arrow(hidden({ x1: 314, y1: 146, x2: 210, y2: 190, color: COL.frozen }));
    const a4 = s.arrow(hidden({ x1: 644, y1: 140, x2: 760, y2: 184, color: COL.R }));
    const a5 = s.arrow(hidden({ x1: 688, y1: 53, x2: 604, y2: 53, color: C.GREY_B, width: 2.5 }));
    // the shaped reward goes back to the update: right along the bottom, up the right edge, into the update box
    const a6 = s.custom((ctx, p) => {
      ctx.strokeStyle = COL.R; ctx.fillStyle = COL.R; ctx.lineWidth = 2.5; ctx.lineJoin = 'round';
      ctx.beginPath(); ctx.moveTo(700, 400); ctx.lineTo(950, 400); ctx.lineTo(950, 100); ctx.lineTo(880, 100); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(880, 88); ctx.lineTo(874, 100); ctx.lineTo(886, 100); ctx.closePath(); ctx.fill();
    }, { opacity: 0 });
    const lpRow = toks.map((_, i) => label(s, { x: tx(i) + tw / 2, y: 178, text: num(lp[i], 1), size: 16, color: COL.pi, align: 'center' }));
    const lrRow = toks.map((_, i) => label(s, { x: tx(i) + tw / 2, y: 217, text: num(lr[i], 1), size: 16, color: COL.frozen, align: 'center' }));
    const dRow = toks.map((_, i) => label(s, { x: tx(i) + tw / 2, y: 262, text: sgn(diff[i], 1), size: 16, color: COL.kl, align: 'center' }));
    const lpLab = label(s, { x: 652, y: 178, text: 'log π_{θ}', font: 'math', size: 16, color: COL.pi });
    const lrLab = label(s, { x: 652, y: 217, text: 'log π_{ref}', font: 'math', size: 16, color: COL.frozen });
    const dLab = label(s, { x: 652, y: 262, text: 'difference', size: 15, color: COL.kl });
    const klTxt = label(s, { x: 480, y: 306, text: `KL ≈ ${diff.map(v => num(v, 2)).join(' + ')} = ${num(kl)}`, size: 18, color: COL.kl, align: 'center' });
    const penTxt = label(s, { x: 480, y: 340, text: `β · KL = ${beta} × ${num(kl)} = ${num(pen)}`, size: 18, color: COL.kl, align: 'center' });
    const rTxt = label(s, { x: 840, y: 262, text: `r_{θ}(y | x) = ${num(r)}`, font: 'math', size: 20, color: COL.R, align: 'center' });
    const comb = label(s, { x: 450, y: 400, text: `r̃ = r_{θ} − β·KL = ${num(r)} − ${num(pen)} = ${num(rt)}`, font: 'math', size: 23, color: C.WHITE, align: 'center' });

    s.step('The loop has three models. The <span class="c-q">policy <i>π<sub>θ</sub></i></span> is the one being trained. The <span class="c-t">reference model</span>, a frozen copy of the policy from before RL, and the <span class="c-r">reward model</span> are not updated. A prompt <i>x</i> comes from the dataset, the policy writes a completion <i>y</i>, and both frozen models read it.', t => {
      t.fadeIn([prompt, policy, upd, ref, rm, a1, a5]).then(0.1).fadeIn([a2, yLab, tk, a3, a4], { lag: 0.05 });
    });
    s.step('The policy <span class="c-e">samples</span> a completion <i>y</i>, “man’s best friend”, token by token, and records the <span class="c-q">log-probability</span> of each token it chose. These are the numbers training will move.', t => {
      t.indicate(policy).then(0.1).indicate(tk, { lag: 0.25 }).then(0.2).fadeIn([lpRow, lpLab], { lag: 0.1 });
    });
    s.step(`The reward model reads the prompt and the whole completion and returns one number, <span class="c-r"><i>r<sub>θ</sub></i>(<i>y</i> | <i>x</i>) = ${num(r)}</span>. One score for the completion, not one per token.`, t => {
      t.indicate(rm).fadeIn(rTxt);
    });
    s.step('The reference model reads the same tokens and gives its own <span class="c-t">log-probabilities</span>. Where the two models agree, the policy has not moved there.', t => {
      t.indicate(ref).fadeIn([lrRow, lrLab], { lag: 0.1 });
    });
    s.step(`Their difference per token, summed over the completion, estimates how far the policy has drifted: <span class="c-u">KL ≈ ${num(kl)}</span>. Times <span class="c-u"><i>β</i> = ${beta}</span>, that is a penalty of ${num(pen)}.`, t => {
      t.fadeIn([dRow, dLab], { lag: 0.12 }).then(0.2).fadeIn(klTxt).then(0.2).fadeIn(penTxt);
    });
    s.step(`The training signal is the score minus the penalty, <i>r̃</i> = ${num(r)} − ${num(pen)} = ${num(rt)}. The RL algorithm turns it into a gradient step on the policy weights, and the loop starts again with fresh prompts.`, t => {
      t.fadeIn(comb).then(0.2).fadeIn(a6).then(0.1).indicate(upd).then(0.1).indicate(policy);
    });
    s.step('PPO adds a fourth model, a <span class="c-pi">value function</span> that is also trained, to estimate how good each token was. Its memory cost is one reason GRPO and RLOO, which do without it, became popular.', t => {
      t.fadeIn(val).indicate(val);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: equation 25 on four answers
  function sceneShape() {
    const s = new Scene('#s-shape');
    const ans = ['5', 'Five.', 'It’s 5', '6'], cx = a => 150 + a * 180, y0 = 400, unit = 370, bw = 70;
    let th = [0.4, 0.1, 0.6, -0.2];
    const pi0 = soft(th);
    const bars = range(4).map(a => bar(s, { x: cx(a) - bw / 2, y0, w: bw, unit, v: pi0[a], color: COL.pi, label: v => v.toFixed(3), size: 16 }));
    const base = s.line(hidden({ x1: 60, x2: 760, y1: y0, y2: y0, color: C.GREY_C, width: 1.5 }));
    const names = range(4).map(a => box(s, { x: cx(a) - 60, y: 414, w: 120, h: 38, text: ans[a], stroke: C.GREY_B, textColor: C.GREY_A, textSize: 17 }));
    const head = label(s, { x: 410, y: 34, text: 's: “What is 2 + 3?”    π_{θ}(a | s) over four possible answers', size: 18, color: C.GREY_A, align: 'center' });
    const arr = range(4).map(a => s.arrow(hidden({ x1: cx(a) + 52, x2: cx(a) + 52, y1: 300, y2: 300, color: COL.A, width: 3.5 })));
    const arrLab = range(4).map(a => label(s, { x: cx(a) + 62, y: 300, text: '', size: 15, color: COL.A }));
    const psi = label(s, { x: 880, y: 170, text: '', font: 'math', size: 26, color: COL.A, align: 'center' });
    const rule = label(s, { x: 880, y: 220, text: '', size: 15, color: C.GREY_B, align: 'center' });
    const eq = label(s, { x: 410, y: 495, text: '', font: 'math', size: 20, color: C.WHITE, align: 'center' });
    const grads = (a, pi) => range(4).map(b => (b === a ? 1 : 0) - pi[b]);
    const showArrows = (t, g, scale) => {
      range(4).forEach(b => {
        const yTop = y0 - (b === -1 ? 0 : 0) - 150;
        t.set(arr[b], { y1: yTop, y2: yTop - g[b] * scale, x1: cx(b) + 54, x2: cx(b) + 54 }).set(arrLab[b], { y: yTop - g[b] * scale / 2, x: cx(b) + 64, text: sgn(g[b]) });
      });
      t.fadeIn([arr, arrLab], { lag: 0.08 });
    };

    s.step('Four possible answers to one prompt, and the policy’s probability for each. Training can change the probabilities only through the weights <i>θ</i>, which here are the four logits behind the soft-max.', t => {
      t.fadeIn([base, bars, names, head]);
    });
    // a positive weight
    const a1 = 2, g1 = grads(a1, pi0), th1 = th.map((v, b) => v + 1.0 * g1[b]), pi1 = soft(th1);
    s.step(`The policy <span class="c-e">samples</span> “${ans[a1]}”. A verifier says it is right, so this time <span class="c-h"><i>Ψ</i> = +1</span>.`, t => {
      t.to(names[a1], { stroke: COL.samp, textColor: COL.samp }, { dur: 0.4 }).indicate(names[a1]);
      t.set(psi, { text: 'Ψ = +1' }).set(rule, { text: 'the answer was good' }).fadeIn([psi, rule]);
    });
    s.step(`∇<sub><i>θ</i></sub> log <i>π<sub>θ</sub></i>(<i>a</i> | <i>s</i>) for a soft-max is (one-hot of <i>a</i>) − <i>π</i>: <span class="c-h">${sgn(g1[a1])}</span> on the sampled answer, minus its own probability on each of the others. It is the direction that makes “${ans[a1]}” more likely. The arrows sum to 0.`, t => {
      showArrows(t, g1, 160);
      t.set(eq, { text: '∇_{θ} log π_{θ}(a | s) = e_{a} − π' }).fadeIn(eq);
    });
    s.step(`Step along <i>Ψ</i> times that direction, here with step size 1. “${ans[a1]}” rises from ${pi0[a1].toFixed(3)} to ${pi1[a1].toFixed(3)}; the other three fall, each in proportion to its own probability.`, t => {
      t.to(eq, { opacity: 0 }, { dur: 0.2 }).then().set(eq, { text: 'Δθ = α Ψ ∇_{θ} log π_{θ}(a | s)' }).fadeIn(eq, { dur: 0.3 });
      range(4).forEach(b => t.to(bars[b], { v: pi1[b] }, { dur: 1.0 }));
      t.then(0.2).fadeOut([arr, arrLab], { dur: 0.3 });
    });
    th = th1;
    const a2 = 3, g2 = grads(a2, pi1), th2 = th.map((v, b) => v - 1.0 * g2[b]), pi2 = soft(th2);
    s.step(`Next sample: “${ans[a2]}”. It is wrong, and <span class="c-h"><i>Ψ</i> = −1</span>. The direction is computed exactly as before, for this answer: ${sgn(g2[a2])} on “${ans[a2]}”.`, t => {
      t.to(names[a1], { stroke: C.GREY_B, textColor: C.GREY_A }, { dur: 0.3 }).to(names[a2], { stroke: COL.samp, textColor: COL.samp }, { dur: 0.4 }).indicate(names[a2]);
      t.to(psi, { opacity: 0 }, { dur: 0.2 }).then().set(psi, { text: 'Ψ = −1' }).set(rule, { text: 'the answer was bad' }).fadeIn([psi, rule], { dur: 0.3 });
      showArrows(t, g2, 160);
    });
    s.step(`A negative <i>Ψ</i> steps against that direction. “${ans[a2]}” falls from ${pi1[a2].toFixed(3)} to ${pi2[a2].toFixed(3)}, and the probability it gives up goes to the others. The sign of <i>Ψ</i> decides the direction, its size the length of the step. Every algorithm in this chapter is a way to choose <i>Ψ</i>.`, t => {
      range(4).forEach(b => t.to(arr[b], { y2: ob => 2 * ob.cur.y1 - ob.cur.y2 }, { dur: 0.6 }).to(arrLab[b], { text: sgn(-g2[b]) }, { dur: 0 }));
      t.then(0.3);
      range(4).forEach(b => t.to(bars[b], { v: pi2[b] }, { dur: 1.0 }));
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: the p. 61 snippet
  function sceneSnippet() {
    const VAR = { token_log_probs: COL.pi, seq_log_probs: COL.pi, completion_mask: C.GREY_B, advantages: COL.A, loss: C.WHITE };
    const s = new Scene('#s-snippet', { code: { title: 'The policy-gradient loss (p. 61)', lang: 'py', vars: VAR, lines: [
      ['1', 'seq_log_probs = (token_log_probs'],
      ['', '    * completion_mask).sum(dim=-1)'],
      ['2', 'loss = -(seq_log_probs * advantages).mean()'],
      ['3', 'loss.backward()'],
    ] } });
    const LP = [[-1.2, -0.8, -0.5, -1.1, -0.3, -0.6], [-1.2, -0.8, -2.1, -0.9, -1.4, -3.0]];
    const M = [[0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 0]];
    const TOK = [['2+3', '=', 'The', 'sum', 'is', '5'], ['2+3', '=', 'It', 'is', '6', '<pad>']];
    const ADV = [0.5, -0.5], B = 2;
    const SEQ = LP.map((r, i) => r.reduce((a, v, j) => a + v * M[i][j], 0));
    const LOSS = -(SEQ[0] * ADV[0] + SEQ[1] * ADV[1]) / B;
    const cx = j => 36 + j * 92, cw = 84, rowY = [104, 250], ch = 48;
    const cells = LP.map((r, i) => r.map((v, j) => box(s, { x: cx(j), y: rowY[i], w: cw, h: ch, text: num(v, 1), stroke: COL.pi, textColor: COL.pi, textSize: 18, radius: 6 })));
    const toks = TOK.map((r, i) => r.map((w, j) => label(s, { x: cx(j) + cw / 2, y: rowY[i] - 16, text: w, size: 15, color: j < 2 ? C.GREY_C : C.GREY_A, align: 'center' })));
    const rowName = [0, 1].map(i => label(s, { x: 20, y: rowY[i] - 40, text: `completion ${i}`, size: 14, color: C.GREY_C }));
    const head1 = label(s, { x: cx(0), y: 30, text: 'token_log_probs  (B = 2, L = 6)', font: 'mono', size: 15, color: COL.pi });
    const seqC = [0, 1].map(i => box(s, { x: 620, y: rowY[i], w: 130, h: ch, text: 'Σ = ' + num(SEQ[i]), stroke: COL.pi, textColor: COL.pi, textSize: 18, radius: 6 }));
    const advC = [0, 1].map(i => box(s, { x: 780, y: rowY[i], w: 130, h: ch, text: 'A = ' + sgn(ADV[i], 1), stroke: COL.A, textColor: COL.A, textSize: 18, radius: 6 }));
    const head2 = label(s, { x: 685, y: 30, text: 'seq_log_probs', font: 'mono', size: 15, color: COL.pi, align: 'center' });
    const head3 = label(s, { x: 845, y: 30, text: 'advantages', font: 'mono', size: 15, color: COL.A, align: 'center' });
    const lossT = label(s, { x: 480, y: 378, text: `loss = −mean( ${num(SEQ[0])} × ${sgn(ADV[0], 1)},  ${num(SEQ[1])} × (${sgn(ADV[1], 1)}) ) = −mean( ${num(SEQ[0] * ADV[0])}, ${num(SEQ[1] * ADV[1])} ) = ${num(LOSS, 3)}`, size: 17, color: C.WHITE, align: 'center' });
    const G = LP.map((r, i) => r.map((_, j) => -ADV[i] * M[i][j] / B));
    const grad = G.map((r, i) => r.map((g, j) => label(s, { x: cx(j) + cw / 2, y: rowY[i] + ch + 16, text: M[i][j] ? sgn(g) : '0', size: 15, color: M[i][j] ? C.WHITE : C.GREY_C, align: 'center' })));
    const gradHead = label(s, { x: 480, y: 430, text: 'small numbers under the cells:  ∂loss / ∂token_log_probs = −A · mask / B', size: 16, color: C.GREY_A, align: 'center' });
    const ups = [0, 1].map(i => range(6).filter(j => M[i][j]).map(j => s.arrow(hidden({ x1: cx(j) + cw - 10, x2: cx(j) + cw - 10, y1: rowY[i] + (i ? 10 : 40), y2: rowY[i] + (i ? 40 : 10), color: i ? COL.bad : COL.good, width: 3 }))));
    const stepT = label(s, { x: 480, y: 480, text: 'an optimiser step θ ← θ − lr · ∇loss raises every token of completion 0 and lowers every token of completion 1', size: 16, color: C.GREY_A, align: 'center' });

    s.step('Two completions of one prompt, already scored. Each cell is the log-probability the policy gave one token. Positions 0–1 are the prompt, and completion 1 ended a token early, so its last position is padding.', { hl: [], tok: [] }, t => {
      t.fadeIn([cells, toks, head1, rowName]);
    });
    s.step('<code>completion_mask</code> is 1 on completion tokens and 0 elsewhere. Multiplying by it removes the prompt and the padding from the loss: the model is not trained to produce the prompt.', { hl: ['1'], tok: ['token_log_probs', 'completion_mask'], watch: { completion_mask: '[0 0 1 1 1 1], [0 0 1 1 1 0]' } }, t => {
      [0, 1].forEach(i => range(6).forEach(j => { if (!M[i][j]) t.to(cells[i][j], { stroke: C.GREY_D, textColor: C.GREY_D }, { dur: 0.5 }); }));
    });
    s.step(`Summing what is left along the sequence gives log <i>π<sub>θ</sub></i>(<i>a</i> | <i>s</i>) of each whole completion, because the probability of a sequence is the product of its token probabilities: ${num(SEQ[0])} and ${num(SEQ[1])}.`, { hl: ['1'], tok: ['seq_log_probs', 'token_log_probs', 'completion_mask'], watch: { seq_log_probs: `[${num(SEQ[0])}, ${num(SEQ[1])}]` } }, t => {
      t.trace(`${s.v('seq_log_probs', 'seq[0]')} = −0.5 − 1.1 − 0.3 − 0.6 = ${s.v('seq_log_probs', num(SEQ[0]))}`);
      t.fadeIn([seqC, head2], { lag: 0.2 });
    });
    s.step('The <span class="c-h">advantages</span> come from whichever algorithm is in use: here completion 0 was better than average and completion 1 worse, by the same amount.', { hl: ['2'], tok: ['advantages'], watch: { seq_log_probs: `[${num(SEQ[0])}, ${num(SEQ[1])}]`, advantages: '[+0.5, −0.5]' } }, t => {
      t.fadeIn([advC, head3], { lag: 0.2 });
    });
    s.step(`The loss multiplies each sequence log-probability by its advantage, averages over the batch and flips the sign, so that minimising it is gradient <em>ascent</em> on <i>J</i>. Its value, ${num(LOSS, 3)}, means nothing by itself. Only its gradient matters.`, { hl: ['2'], tok: ['loss', 'seq_log_probs', 'advantages'], watch: { advantages: '[+0.5, −0.5]', loss: num(LOSS, 3) } }, t => {
      t.trace(`${s.v('loss')} = −(${s.v('seq_log_probs', num(SEQ[0]))}·${s.v('advantages', '0.5')} + ${s.v('seq_log_probs', num(SEQ[1]))}·${s.v('advantages', '(−0.5)')}) / 2 = ${s.v('loss', num(LOSS, 3))}`);
      t.fadeIn(lossT);
    });
    s.step('<code>loss.backward()</code> puts a gradient on every token log-probability: −<i>A</i>/<i>B</i> = −0.25 on each completion token of row 0, +0.25 on row 1, and exactly 0 on the masked positions. Every token of a completion gets the same push; nothing here says which token was the good one.', { hl: ['3'], tok: ['loss', 'token_log_probs'], watch: { loss: num(LOSS, 3) } }, t => {
      t.trace(`∂${s.v('loss')}/∂${s.v('token_log_probs', 'logp')}[i, t] = −${s.v('advantages', 'A')}[i] · mask[i, t] / B`);
      t.fadeIn([grad, gradHead], { lag: 0.03 });
    });
    s.step('A gradient-descent step moves against that gradient: every completion token of the better completion becomes more likely and every token of the worse one less likely. From here autograd carries the push back through the network to the weights.', { hl: ['3'], tok: [] }, t => {
      t.fadeIn(ups.flat(), { lag: 0.05 }).fadeIn(stepT);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: the derivation
  function sceneDeriv() {
    const s = new Scene('#s-deriv');
    const chain = [['s_{0}', '2+3=', 0], ['a_{0}', '5', 1], ['s_{1}', '2+3=5', 0], ['a_{1}', '<eos>', 1], ['s_{2}', '2+3=5<eos>', 0]];
    const cxs = i => 40 + i * 182;
    const ch = chain.map(([n, w, act], i) => box(s, { x: cxs(i), y: 56, w: 150, h: 44, text: w, stroke: act ? COL.pi : C.GREY_C, textColor: act ? C.WHITE : C.GREY_A, textSize: 16 }));
    const chn = chain.map(([n], i) => label(s, { x: cxs(i) + 75, y: 36, text: n, font: 'math', size: 18, color: chain[i][2] ? COL.pi : C.GREY_B, align: 'center' }));
    const charr = range(4).map(i => s.arrow(hidden({ x1: cxs(i) + 152, x2: cxs(i + 1) - 4, y1: 78, y2: 78, color: C.GREY_C })));
    const F = [['d_{0}(s_{0})', 'log d_{0}(s_{0})', 0], ['π_{θ}(a_{0}|s_{0})', 'log π_{θ}(a_{0}|s_{0})', 1], ['p(s_{1}|s_{0},a_{0})', 'log p(s_{1}|s_{0},a_{0})', 0],
      ['π_{θ}(a_{1}|s_{1})', 'log π_{θ}(a_{1}|s_{1})', 1], ['p(s_{2}|s_{1},a_{1})', 'log p(s_{2}|s_{1},a_{1})', 0]];
    const fx = i => 150 + i * 162, fw = 146, fy = 140;
    const fac = F.map(([a, , pol], i) => box(s, { x: fx(i), y: fy, w: fw, h: 44, text: a, font: 'math', textSize: 15, stroke: pol ? COL.pi : C.GREY_C, textColor: pol ? COL.pi : C.GREY_B }));
    const ops = range(4).map(i => label(s, { x: fx(i) + fw + 8, y: fy + 22, text: '×', size: 18, color: C.GREY_B, align: 'center' }));
    const lead = label(s, { x: 140, y: fy + 22, text: 'p_{θ}(τ) =', font: 'math', size: 19, color: C.WHITE, align: 'right' });
    const no35 = label(s, { x: 945, y: fy + 66, text: '(35)', size: 14, color: C.GREY_C, align: 'right' });
    const zeros = F.map(([, , pol], i) => label(s, { x: fx(i) + fw / 2, y: fy + 64, text: pol ? '' : '∇ = 0', size: 15, color: C.GREY_B, align: 'center' }));
    const L = (y, text, no, color) => [label(s, { x: 80, y, text, font: 'math', size: 21, color: color || C.WHITE }), label(s, { x: 945, y, text: no, size: 14, color: C.GREY_C, align: 'right' })];
    const l36 = L(262, '∇_{θ} J(θ) = ∫ ∇_{θ} p_{θ}(τ) R(τ) dτ', '(36)');
    const l37 = L(310, '∇_{θ} p_{θ}(τ) = p_{θ}(τ) ∇_{θ} log p_{θ}(τ)', '(37)');
    const l38 = L(358, '∇_{θ} J(θ) = E_{τ} [ R(τ) ∇_{θ} log p_{θ}(τ) ],  τ ∼ p_{θ}', '(38)');
    const l41 = L(430, '∇_{θ} J(θ) = E_{τ} [ Σ_{t} R(τ) ∇_{θ} log π_{θ}(a_{t} | s_{t}) ]', '(41)', C.YELLOW_D);
    const why37 = label(s, { x: 640, y: 310, text: 'chain rule: ∇ log p = ∇p / p', size: 15, color: C.GREY_B });
    const why38 = label(s, { x: 640, y: 358, text: 'an average over samples of τ', size: 15, color: C.GREY_B });
    const meas = label(s, { x: 80, y: 490, text: '', size: 15, color: C.GREY_A });
    const res = D.psi ? D.psi.rows[0].err : null;

    s.step('A trajectory is a prompt, a token, the longer prompt, the next token, and so on. Its probability is a product: the chance of the starting prompt, then for each step the policy’s chance of the token and the environment’s chance of the next state.', t => {
      t.fadeIn([ch, chn, charr], { lag: 0.04 }).then(0.2).fadeIn([fac, ops, lead, no35], { lag: 0.05 });
    });
    s.step('The gradient of <i>J</i> = ∫ <i>p<sub>θ</sub></i>(<i>τ</i>) <i>R</i>(<i>τ</i>) d<i>τ</i> puts ∇ on the distribution itself. That is not an average of anything you can sample, so as it stands it cannot be estimated from rollouts.', t => {
      t.fadeIn(l36);
    });
    s.step('The log-derivative trick: by the chain rule ∇ log <i>p</i> = ∇<i>p</i> / <i>p</i>, so ∇<i>p</i> = <i>p</i> ∇ log <i>p</i>. Substituted into the integral, a <i>p<sub>θ</sub></i>(<i>τ</i>) appears in front again, and the integral is an expectation over trajectories: sample some, average <i>R</i> ∇ log <i>p</i>.', t => {
      t.fadeIn([l37, why37]).then(0.3).fadeIn([l38, why38]);
    });
    s.step('Take the log of the trajectory probability. The product becomes a sum of logs (eq. 39).', t => {
      F.forEach(([, lg], i) => t.to(fac[i], { opacity: 0 }, { dur: 0.25 }).then().set(fac[i], { text: lg }).fadeIn(fac[i], { dur: 0.3 }));
      t.to(ops, { opacity: 0 }, { dur: 0.2 }).then().set(ops, { text: '+' }).fadeIn(ops, { dur: 0.2 });
      t.to(lead, { opacity: 0 }, { dur: 0.2 }).then().set(lead, { text: 'log p_{θ}(τ) =' }).fadeIn(lead, { dur: 0.2 }).set(no35, { text: '(39)' });
    });
    s.step('Now differentiate with respect to the policy weights. The starting distribution and the environment’s transitions do not depend on <i>θ</i>, so their terms vanish. For a language model a transition is “append the token”, with probability 1, so they were log 1 = 0 anyway. Only the policy’s terms survive (eq. 40).', t => {
      t.to(lead, { opacity: 0 }, { dur: 0.2 }).then().set(lead, { text: '∇_{θ} log p_{θ}(τ) =' }).fadeIn(lead, { dur: 0.2 }).set(no35, { text: '(40)' });
      F.forEach(([, , pol], i) => { if (!pol) t.to(fac[i], { opacity: 0.25 }, { dur: 0.5 }); });
      t.fadeIn(zeros, { lag: 0.1 });
    });
    s.step(`Put that sum into (38) and the gradient is an average, over sampled completions, of the reward times the sum of the gradients of the log-probabilities of its own tokens. That is eq. 41, and the snippet of Scene 3 computes it.${res != null ? ` On a toy model small enough to enumerate, it matches finite differences to ${sci(res)}.` : ''}`, t => {
      t.fadeIn(l41).indicate(l41[0], { scale: 1.04, color: C.YELLOW });
      if (res != null) t.set(meas, { text: `checked: summing over all 9 completions of a 2-token toy LM agrees with central differences to ${sciC(res)}` }).fadeIn(meas);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: RLOO
  function sceneRloo() {
    const VAR = { R: COL.R, b: COL.V, A: COL.A, K: COL.samp };
    const s = new Scene('#s-rloo', { code: { title: 'RLOO advantages (eq. 49–51)', lang: 'py', vars: VAR, lines: [
      ['1', 'for k in 1..K:'],
      ['2', '  b[k] = (sum(R) - R[k]) / (K - 1)'],
      ['3', '  A[k] = R[k] - b[k]'],
      ['4', '# same as  A = K/(K-1) * (R - mean(R))'],
    ] } });
    const E = D.rloo_scene || { R: [0.8, 0.2, 0.5, 0.9], loo: [0.5333, 0.7333, 0.6333, 0.5], adv: [0.2667, -0.5333, -0.1333, 0.4], mean: 0.6 };
    const K = 4, cx = k => 100 + k * 140, y0 = 400, unit = 300, bw = 70;
    const Rb = range(K).map(k => bar(s, { x: cx(k) - bw / 2, y0, w: bw, unit, v: E.R[k], color: COL.R, label: v => 'R = ' + v.toFixed(1), size: 16 }));
    const base = s.line(hidden({ x1: 30, x2: 590, y1: y0, y2: y0, color: C.GREY_C, width: 1.5 }));
    const names = range(K).map(k => label(s, { x: cx(k), y: y0 + 22, text: `a_{${k + 1}}`, font: 'math', size: 19, color: C.GREY_A, align: 'center' }));
    const Y = v => y0 - v * unit;
    const bl = range(K).map(k => s.line(hidden({ x1: cx(k) - 50, x2: cx(k) + 50, y1: Y(E.loo[k]), y2: Y(E.loo[k]), color: COL.V, width: 3.5 })));
    const blT = range(K).map(k => label(s, { x: cx(k), y: y0 + 50, text: 'b = ' + E.loo[k].toFixed(2), size: 15, color: COL.V, align: 'center' }));
    const ar = range(K).map(k => s.arrow(hidden({ x1: cx(k) + 44, x2: cx(k) + 44, y1: Y(E.loo[k]), y2: Y(E.R[k]), color: COL.A, width: 3.5, headSize: 10 })));
    const tab = range(K).map(k => label(s, { x: 680, y: 120 + k * 42, text: `A_{${k + 1}} = ${sgn(E.adv[k])}`, font: 'math', size: 21, color: COL.A }));
    const tabH = label(s, { x: 680, y: 76, text: 'leave-one-out advantages', size: 15, color: C.GREY_B });
    const meanL = s.line(hidden({ x1: 30, x2: 590, y1: Y(E.mean), y2: Y(E.mean), color: COL.V, width: 1.5, dash: [6, 5] }));
    const meanT = label(s, { x: 594, y: Y(E.mean), text: 'mean ' + E.mean.toFixed(2), size: 14, color: COL.V });
    const eq51 = label(s, { x: 680, y: 320, text: '', font: 'math', size: 17, color: C.WHITE });
    const eq51b = label(s, { x: 680, y: 350, text: '', font: 'math', size: 17, color: C.WHITE });
    const bias = label(s, { x: 680, y: 420, text: '', size: 15, color: C.GREY_A });
    const bias2 = label(s, { x: 680, y: 446, text: '', size: 15, color: C.GREY_A });
    const bias3 = label(s, { x: 680, y: 472, text: '', size: 15, color: C.GREY_A });

    s.step('<i>K</i> = 4 completions of the same prompt, each with its <span class="c-r">reward</span>. Which ones should be reinforced, and by how much?', { hl: [], tok: ['R', 'K'], watch: { K: 4 } }, t => {
      t.fadeIn([base, Rb, names]);
    });
    range(K).forEach(k => {
      const others = range(K).filter(i => i !== k);
      s.step(`Completion ${k + 1}. Its baseline is the mean of the <em>other</em> three rewards, (${others.map(i => E.R[i].toFixed(1)).join(' + ')}) / 3 = <span class="c-pi">${E.loo[k].toFixed(3)}</span>. Its advantage is ${E.R[k].toFixed(1)} − ${E.loo[k].toFixed(3)} = <span class="c-h">${sgn(E.adv[k], 3)}</span>${E.adv[k] > 0 ? ': better than its siblings, so it is reinforced.' : ': worse than its siblings, so it is pushed down.'}`,
        { hl: ['1', '2'], tok: ['b', 'R', 'K'], watch: { K: 4, k: k + 1 }, trace: '' }, t => {
          t.to(Rb.filter((_, i) => i !== k), { hl: 1 }, { dur: 0.3 }).to(Rb[k], { hl: 0.15 }, { dur: 0.3 });
          t.trace(`${s.v('b', 'b[' + (k + 1) + ']')} = (${others.map(i => s.v('R', E.R[i].toFixed(1))).join(' + ')}) / 3 = ${s.v('b', E.loo[k].toFixed(3))}`);
          t.then(0.2).fadeIn([bl[k], blT[k]]).indicate(blT[k]).mark();
          t.hl(['3']).tok(['A', 'R', 'b']).watch({ K: 4, k: k + 1, A: sgn(E.adv[k], 3) });
          t.trace(`${s.v('A', 'A[' + (k + 1) + ']')} = ${s.v('R', E.R[k].toFixed(1))} − ${s.v('b', E.loo[k].toFixed(3))} = ${s.v('A', sgn(E.adv[k], 3))}`);
          t.draw(ar[k], { dur: 0.5 }).fadeIn(ar[k], { dur: 0.2 }).fadeIn(tab[k]).fadeIn(tabH);
          t.then(0.3).to(Rb, { hl: 0.4 }, { dur: 0.3 }).to([bl[k], blT[k]], { opacity: 0.55 }, { dur: 0.3 });
        });
    });
    s.step(`The same numbers in one line, eq. 51: the plain mean is ${E.mean.toFixed(2)}, and <i>K</i>/(<i>K</i> − 1) × (<i>R</i> − mean) gives 4/3 × (${E.R[0].toFixed(1)} − ${E.mean.toFixed(1)}) = ${E.adv[0].toFixed(3)} for completion 1, and likewise for the rest. The four advantages sum to 0.`, { hl: ['4'], tok: ['A', 'R', 'K'], trace: '' }, t => {
      t.fadeIn([meanL, meanT]);
      t.set(eq51, { text: 'A = K/(K − 1) · (R − mean)' }).set(eq51b, { text: `= 4/3 · (${E.R.map(v => v.toFixed(1)).join(', ')} − ${E.mean.toFixed(1)})` }).fadeIn([eq51, eq51b], { lag: 0.2 });
    });
    const ratio = D.rloo ? D.rloo.rows.mean_incl_self.ratio : 2 / 3;
    s.step(`Why leave the sample out? With the plain mean as baseline, each sample’s own reward is inside its baseline, which makes the baseline depend on the action. The update then shrinks on average by a factor (<i>K</i> − 1)/<i>K</i>: checked by exact enumeration with <i>K</i> = 3, the expected step is ${ratio.toFixed(4)} times the true gradient. Leaving it out restores exactly 1.`, { hl: ['2'], tok: ['b'] }, t => {
      t.set(bias, { text: 'plain mean as baseline:' }).set(bias2, { text: 'expected step × (K − 1)/K' }).set(bias3, { text: `K = 3: measured ${ratio.toFixed(4)}` }).fadeIn([bias, bias2, bias3], { lag: 0.2 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: PPO, several gradient steps on one batch
  function scenePpo() {
    const P = D.ppo_scene; if (!P) throw new Error('no ppo_scene data');
    const VAR = { logp: COL.pi, old_logp: COL.frozen, A: COL.A, ratio: COL.ratio, 'ε': COL.kl, lr: C.GREY_B };
    const s = new Scene('#s-ppo', { code: { title: 'PPO, ε = 0.2, lr = 0.2', lang: 'py', vars: VAR, lines: [
      ['1', 'ratio = exp(logp - old_logp)'],
      ['2', 'pg_losses1 = -A * ratio'],
      ['3', 'pg_losses2 = -A * clamp(ratio, 1-ε, 1+ε)'],
      ['4', 'loss = max(pg_losses1, pg_losses2).mean()'],
      ['5', 'logits = logits - lr * grad(loss)'],
    ] } });
    const T = P.trace, eps = P.eps, cx = a => 80 + a * 112, y0 = 430, unit = 760, bw = 56;
    const pb = range(4).map(a => bar(s, { x: cx(a) - bw / 2, y0, w: bw, unit, v: P.pi_old[a], color: COL.pi, label: v => v.toFixed(3), size: 15 }));
    const old = range(4).map(a => s.line(hidden({ x1: cx(a) - bw / 2 - 8, x2: cx(a) + bw / 2 + 8, y1: y0 - P.pi_old[a] * unit, y2: y0 - P.pi_old[a] * unit, color: COL.frozen, width: 3, dash: [5, 4] })));
    const base = s.line(hidden({ x1: 20, x2: 470, y1: y0, y2: y0, color: C.GREY_C, width: 1.5 }));
    const names = range(4).map(a => label(s, { x: cx(a), y: y0 + 20, text: `a_{${a + 1}}`, font: 'math', size: 18, color: C.GREY_A, align: 'center' }));
    const tags = [[2, '+1', COL.good], [0, '−1', COL.bad]].map(([a, v, c]) => label(s, { x: cx(a), y: y0 + 46, text: 'A = ' + v, size: 15, color: c, align: 'center' }));
    const legend = label(s, { x: 30, y: 40, text: 'blue: π_{θ} now     dashed teal: π_{θold}, which sampled the batch', size: 15, color: C.GREY_B });
    // ratio gauges
    const gx0 = 560, gx1 = 930, rlo = 0.6, rhi = 1.5, GX = v => gx0 + (v - rlo) / (rhi - rlo) * (gx1 - gx0);
    const gy = [190, 360], which = [2, 0];
    const gauge = s.custom(ctx => {
      gy.forEach(y => {
        ctx.fillStyle = COL.kl; ctx.globalAlpha *= 0.18; ctx.fillRect(GX(1 - eps), y - 18, GX(1 + eps) - GX(1 - eps), 36); ctx.globalAlpha /= 0.18;
        ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(gx0, y); ctx.lineTo(gx1, y); ctx.stroke();
        for (const v of [0.6, 0.8, 1.0, 1.2, 1.4]) { ctx.beginPath(); ctx.moveTo(GX(v), y - 5); ctx.lineTo(GX(v), y + 5); ctx.stroke(); drawRich(ctx, v.toFixed(1), GX(v), y + 22, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' }); }
      });
      drawRich(ctx, 'ratio ρ = π_{θ} / π_{θold};  shaded: 1 − ε … 1 + ε', (gx0 + gx1) / 2, 92, { size: 14, font: 'sans', color: C.GREY_B, align: 'center' });
    }, { opacity: 0 });
    const gname = [label(s, { x: gx0, y: gy[0] - 62, text: 'a_{3}, A = +1: wants ρ up', size: 15, color: COL.good }), label(s, { x: gx0, y: gy[1] - 62, text: 'a_{1}, A = −1: wants ρ down', size: 15, color: COL.bad })];
    const mk = gy.map(y => s.custom((ctx, p) => { ctx.fillStyle = COL.ratio; ctx.beginPath(); ctx.arc(GX(p.v), y, 9, 0, 2 * Math.PI); ctx.fill(); drawRich(ctx, 'ρ = ' + p.v.toFixed(3), GX(p.v), y - 26, { size: 15, font: 'sans', color: COL.ratio, align: 'center' }); }, { v: 1, opacity: 0 }));
    const st = gy.map(y => label(s, { x: (gx0 + gx1) / 2, y: y + 50, text: 'gradient flows', size: 15, color: C.GREY_A, align: 'center' }));
    const status = (t, k) => range(2).forEach(i => t.set(st[i], { text: T[k].active[i] ? 'gradient flows' : 'clipped: gradient 0', color: T[k].active[i] ? C.GREY_A : COL.kl }));
    const obj = label(s, { x: 700, y: 480, text: 'objective ' + T[0].obj.toFixed(3), size: 16, color: C.WHITE, align: 'center' });

    s.step('A batch of two completions of the same prompt, sampled by <span class="c-t"><i>π</i><sub><i>θ</i>old</sub></span>: <i>a</i><sub>3</sub> with <i>A</i> = +1 and <i>a</i><sub>1</sub> with <i>A</i> = −1. Before the first step <span class="c-q"><i>π<sub>θ</sub></i></span> is <i>π</i><sub><i>θ</i>old</sub>, so both ratios are exactly 1 and both gradients flow.', { hl: ['1'], tok: ['ratio', 'logp', 'old_logp'], watch: { ratio: '[1.000, 1.000]', 'ε': '0.2' } }, t => {
      t.fadeIn([base, pb, old, names, tags, legend, gauge, gname, mk, st, obj]);
    });
    for (let k = 1; k < T.length; k++) {
      const prev = T[k - 1], cur = T[k];
      const r3 = cur.rho[0], r1 = cur.rho[1];
      let cap = `<b>Gradient step ${k}.</b> `;
      if (prev.active[0] && prev.active[1]) cap += `Both terms pass a gradient. <i>a</i><sub>3</sub> rises from ${prev.pi[2].toFixed(3)} to ${cur.pi[2].toFixed(3)} (ratio ${r3.toFixed(3)}) and <i>a</i><sub>1</sub> falls from ${prev.pi[0].toFixed(3)} to ${cur.pi[0].toFixed(3)} (ratio ${r1.toFixed(3)}).`;
      else if (!prev.active[0] && prev.active[1]) cap += `<i>a</i><sub>3</sub>’s term is clipped and passes no gradient. Only <i>a</i><sub>1</sub> is pushed: it falls to ${cur.pi[0].toFixed(3)} (ratio ${r1.toFixed(3)}). <i>a</i><sub>3</sub> still rises, to ratio ${r3.toFixed(3)}, because the probability <i>a</i><sub>1</sub> gives up is shared out among the others.`;
      else cap += `Both terms are clipped. Nothing moves.`;
      if (k === 1 && cur.active[0] && cur.active[1]) cap += ' Both are still inside the trust region.';
      if (prev.active[0] && !cur.active[0]) cap += ` <i>a</i><sub>3</sub>’s ratio is now past 1 + ε = 1.2: from the next step on its term is flat.`;
      if (prev.active[1] && !cur.active[1]) cap += ` <i>a</i><sub>1</sub>’s ratio is now below 1 − ε = 0.8, so its term is flat too.`;
      s.step(cap, { hl: ['5'], tok: ['lr'], watch: { ratio: `[${r3.toFixed(3)}, ${r1.toFixed(3)}]`, 'ε': '0.2' }, trace: '' }, t => {
        range(4).forEach(a => t.to(pb[a], { v: cur.pi[a] }, { dur: 0.9 }));
        t.to(mk[0], { v: r3 }, { dur: 0.9 }).to(mk[1], { v: r1 }, { dur: 0.9 }).set(obj, { text: 'objective ' + cur.obj.toFixed(3) });
        t.then(0.1).mark();
        t.hl(['1', '2', '3', '4']).tok(['ratio', 'A', 'ε']);
        t.trace(`${s.v('ratio')}: a3 ${s.v('ratio', r3.toFixed(3))}${!cur.active[0] ? ' &gt; 1+ε → clipped' : ''}, a1 ${s.v('ratio', r1.toFixed(3))}${!cur.active[1] ? ' &lt; 1−ε → clipped' : ''}`);
        status(t, k);
        if (cur.active[0] !== prev.active[0]) t.indicate(st[0]);
        if (cur.active[1] !== prev.active[1]) t.indicate(st[1]);
      });
    }
    const last = T[T.length - 1];
    s.step(`Every term is now clipped, the objective is flat at ${last.obj.toFixed(3)} = ½(1.2 × 1 + 0.8 × (−1)), and further steps on this batch would change nothing. Note where <i>a</i><sub>3</sub>’s ratio ended: ${last.rho[0].toFixed(3)}, well past 1.2. The clip removes a term’s own gradient once it has moved far enough; it does not hold the ratio inside the band. A large step can overshoot, and the other samples in the batch keep moving it.`, { hl: ['4'], tok: [], trace: '' }, t => {
      t.indicate(gname[0]).indicate(obj);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: the value-function listing (pp. 71-72)
  function sceneValue() {
    const V = D.value_scene; if (!V) throw new Error('no value_scene data');
    const VAR = { rewards: COL.R, running: COL.R, returns: COL.R, targets: COL.R, done_mask: C.GREY_B, v_pred: COL.V, v_old: COL.frozen, v_clip: COL.kl, eps_v: COL.kl, vf_loss_tok: C.WHITE, advantages: COL.A, mask: C.GREY_B };
    const s = new Scene('#s-value', { code: { title: 'PPO critic targets and loss (pp. 71–72)', lang: 'py', vars: VAR, lines: [
      ['1', 'for t in reversed(range(L)):'],
      ['2', '  running = rewards[:, t] + gamma'],
      ['', '      * (1 - done_mask[:, t]) * running'],
      ['3', '  returns[:, t] = running'],
      ['4', 'targets = returns'],
      ['5', 'v_clip = clamp(v_pred, v_old - eps_v,'],
      ['', '               v_old + eps_v)'],
      ['6', 'vf_unclipped = 0.5 * (v_pred - targets)**2'],
      ['7', 'vf_clipped = 0.5 * (v_clip - targets)**2'],
      ['8', 'vf_loss_tok = max(vf_unclipped, vf_clipped)'],
      ['9', 'value_loss = (vf_loss_tok * mask).sum(1)'],
      ['', '             / denom   # mean over completion'],
      ['10', 'advantages = (targets - v_pred).detach()'],
    ] } });
    const L = 8, TOK = ['<|user|>', '2+3?', 'The', 'answer', 'is', '5', '.', '<eos>'];
    const x0 = 168, cw = 90, gap = 8, X = j => x0 + j * (cw + gap), ch = 38;
    const rows = { tok: 30, rewards: 86, returns: 136, values: 196, old: 246, vclip: 296, vf: 356, adv: 416 };
    const mkRow = (key, vals, color, d = 2, o = {}) => vals.map((v, j) => box(s, Object.assign({ x: X(j), y: rows[key], w: cw, h: ch, text: v == null ? '' : num(v, d), stroke: V.mask[j] ? color : C.GREY_D, textColor: V.mask[j] ? color : C.GREY_C, textSize: 16, radius: 5 }, o)));
    const tok = TOK.map((w, j) => box(s, { x: X(j), y: rows.tok, w: cw, h: ch, text: w, stroke: V.mask[j] ? C.GREY_B : C.GREY_D, textColor: V.mask[j] ? C.WHITE : C.GREY_C, textSize: 14, radius: 5 }));
    const rew = mkRow('rewards', V.rewards, COL.R);
    const ret = mkRow('returns', V.returns, COL.R);
    const val = mkRow('values', V.values, COL.V);
    const old = mkRow('old', V.old_values, COL.frozen);
    const vcl = mkRow('vclip', V.v_clip, COL.kl);
    const vf = mkRow('vf', V.vf_loss_tok, C.WHITE, 4);
    const adv = mkRow('adv', V.advantages, COL.A);
    const rl = (key, text, color) => label(s, { x: x0 - 12, y: rows[key] + ch / 2, text, size: 15, color, align: 'right' });
    const names = { rewards: rl('rewards', 'rewards', COL.R), returns: rl('returns', 'returns', COL.R), values: rl('values', 'v_pred', COL.V), old: rl('old', 'v_old', COL.frozen),
      vclip: rl('vclip', 'v_clip', COL.kl), vf: rl('vf', 'vf_loss_tok', C.WHITE), adv: rl('adv', 'advantages', COL.A) };
    const runT = label(s, { x: 480, y: 500, text: '', size: 16, color: COL.R, align: 'center' });
    const lossT = label(s, { x: 480, y: 500, text: '', size: 17, color: C.WHITE, align: 'center' });
    const comp = range(L).filter(j => V.mask[j]);
    const clipAt = range(L).filter(j => Math.abs(V.v_clip[j] - V.values[j]) > 1e-9);
    const wonAt = range(L).filter(j => V.vf_clipped[j] > V.vf_unclipped[j] + 1e-12);

    s.step(`One completion, “The answer is 5 .”, after a two-token prompt (grey, masked out). The per-token <span class="c-r">rewards</span> are minus the KL penalty of each token, and the last token also carries the reward model’s score, ${V.R}: so ${num(V.rewards[7])} at <code>&lt;eos&gt;</code>. Here <i>γ</i> = 1, as in RLHF.`, { hl: [], tok: ['rewards'] }, t => {
      t.fadeIn([tok, rew, names.rewards]);
    });
    s.step('Returns are computed backwards. <code>running</code> starts at the end: at <code>&lt;eos&gt;</code> <code>done_mask</code> is 1, so the return is just that token’s reward.', { hl: ['1', '2', '3'], tok: ['running', 'rewards', 'done_mask', 'returns'], watch: { t: 7, running: num(V.returns[7]) }, trace: '' }, t => {
      t.fadeIn(names.returns).indicate(rew[7]).fadeIn(ret[7]).mark();
      for (let j = 6; j >= 0; j--) {
        t.watch({ t: j, running: num(V.returns[j], 3) });
        t.trace(`${s.v('running')} = ${s.v('rewards', num(V.rewards[j], 2))} + 1 · ${s.v('running', num(V.returns[j + 1], 3))} = ${s.v('running', num(V.returns[j], 3))}`);
        t.indicate(rew[j], { dur: 0.35 }).fadeIn(ret[j], { dur: 0.3 });
        if (j === 6 || j === 2) t.mark(0.2); else t.then(0.15);
      }
      t.set(runT, { text: 'each return is the reward still to come: 0.73 minus the KL penalties from that token on' }).fadeIn(runT);
    });
    s.step(`The returns are the <b>targets</b> the value function should predict: from the first completion token, ${num(V.returns[2])} is still to come. Below them, the critic’s current predictions <span class="c-pi"><code>v_pred</code></span> and its predictions when the batch was sampled, <span class="c-t"><code>v_old</code></span>.`, { hl: ['4'], tok: ['targets', 'returns'], watch: {}, trace: '' }, t => {
      t.fadeOut(runT, { dur: 0.2 }).fadeIn([val, old, names.values, names.old], { lag: 0.02 });
    });
    s.step(`Value clipping keeps each prediction within <span class="c-u">ε<sub>v</sub> = ${V.eps_v}</span> of its old value. Two predictions moved further than that: position ${clipAt[0]} (${num(V.values[clipAt[0]])} against old ${num(V.old_values[clipAt[0]])}) and position ${clipAt[1]} (${num(V.values[clipAt[1]])} against ${num(V.old_values[clipAt[1]])}). Their clipped versions are ${num(V.v_clip[clipAt[0]])} and ${num(V.v_clip[clipAt[1]])}.`, { hl: ['5'], tok: ['v_clip', 'v_pred', 'v_old', 'eps_v'], watch: { eps_v: V.eps_v } }, t => {
      t.fadeIn([vcl, names.vclip], { lag: 0.02 }).then(0.1).indicate(clipAt.map(j => vcl[j]));
    });
    const j1 = clipAt[0], j2 = wonAt[0];
    s.step(`Each token’s loss is the <em>larger</em> of the squared errors of the raw and the clipped prediction. At position ${j1} the raw one is larger (${V.vf_unclipped[j1].toFixed(4)} against ${V.vf_clipped[j1].toFixed(4)}), so the gradient flows. At position ${j2} the clipped one is larger (${V.vf_clipped[j2].toFixed(4)} against ${V.vf_unclipped[j2].toFixed(4)}), and since <code>v_clip</code> sits at its bound, that token passes no gradient: the prediction already moved as far as one batch allows.`, { hl: ['6', '7', '8'], tok: ['vf_loss_tok', 'v_clip', 'v_pred', 'targets'], watch: {}, trace: '' }, t => {
      t.trace(`pos ${j2}: max(0.5(${s.v('v_pred', num(V.values[j2]))} − ${s.v('targets', num(V.returns[j2]))})², 0.5(${s.v('v_clip', num(V.v_clip[j2]))} − ${s.v('targets', num(V.returns[j2]))})²) = ${V.vf_loss_tok[j2].toFixed(4)}`);
      t.fadeIn([vf, names.vf], { lag: 0.02 }).then(0.1).indicate([vf[j1], vf[j2]]);
    });
    s.step(`Masked to the ${comp.length} completion tokens and averaged, the value loss is ${V.value_loss.toFixed(6)}. It is added to the policy loss with a weight, <code>total_loss = policy_loss + vf_coef * value_loss</code>.`, { hl: ['9'], tok: ['vf_loss_tok', 'mask'], watch: { value_loss: V.value_loss.toFixed(6) }, trace: '' }, t => {
      t.trace(`(${comp.map(j => V.vf_loss_tok[j].toFixed(4)).join(' + ')}) / ${comp.length} = ${V.value_loss.toFixed(6)}`);
      t.set(lossT, { text: `value_loss = ${V.value_loss.toFixed(6)}` }).fadeIn(lossT);
    });
    s.step(`Finally the <span class="c-h">advantage</span> of each token is target minus prediction, detached so the policy loss cannot move the critic. Early tokens get the most credit (${sgn(V.advantages[2])} at “The”), because the critic thought little of the state there; by the end it predicted the outcome and the advantage is near 0. Unlike REINFORCE, each token gets its own advantage.`, { hl: ['10'], tok: ['advantages', 'targets', 'v_pred'], watch: { value_loss: V.value_loss.toFixed(6) }, trace: '' }, t => {
      t.fadeOut(lossT, { dur: 0.2 }).fadeIn([adv, names.adv], { lag: 0.03 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: GRPO
  function sceneGrpo() {
    const Gs = D.grpo_scene; if (!Gs) throw new Error('no grpo_scene data');
    const VAR = { rewards: COL.R, mean: COL.V, std: COL.V, A: COL.A, G: COL.samp };
    const s = new Scene('#s-grpo', { code: { title: 'Group advantages (eq. 59–62)', lang: 'py', vars: VAR, lines: [
      ['1', 'mean = rewards.mean()'],
      ['2', 'std = rewards.std()        # sample std'],
      ['3', 'A = (rewards - mean) / std # GRPO'],
      ['4', 'A = rewards - mean         # Dr. GRPO'],
      ['5', 'A = G/(G-1) * (rewards - mean)   # RLOO'],
    ] } });
    const two = Gs['two of six'], one = Gs['one of six'], G = 6;
    const ANS = [['5', '6', '4', '5', '7', '3'], ['6', '4', '5', '7', '3', '8']];
    const cx = i => 90 + i * 128, y0 = 345, unit = 80, bw = 60;
    const cells = range(G).map(i => box(s, { x: cx(i) - 44, y: 70, w: 88, h: 44, text: ANS[0][i], textSize: 20, font: 'serif', stroke: two.r[i] ? COL.good : COL.bad, textColor: C.WHITE }));
    const rT = range(G).map(i => label(s, { x: cx(i), y: 132, text: 'r = ' + two.r[i], size: 16, color: COL.R, align: 'center' }));
    const head = label(s, { x: 420, y: 30, text: 's: “What is 2 + 3?”   G = 6 sampled answers, scored by a verifier', size: 17, color: C.GREY_A, align: 'center' });
    const base = s.line(hidden({ x1: 30, x2: 790, y1: y0, y2: y0, color: C.GREY_C, width: 1.5 }));
    const ab = range(G).map(i => bar(s, { x: cx(i) - bw / 2, y0, w: bw, unit, v: 0, color: COL.A, label: v => sgn(v), size: 15 }));
    const stat = [label(s, { x: 820, y: 90, text: '', size: 17, color: COL.V }), label(s, { x: 820, y: 124, text: '', size: 17, color: COL.V })];
    const which = label(s, { x: 820, y: 200, text: '', size: 18, color: COL.A });
    const big = label(s, { x: 820, y: 236, text: '', size: 15, color: C.GREY_A });
    const big2 = label(s, { x: 820, y: 262, text: '', size: 15, color: C.GREY_A });
    const big3 = label(s, { x: 820, y: 288, text: '', size: 15, color: C.GREY_A });
    const foot = label(s, { x: 420, y: 500, text: '', size: 16, color: C.GREY_A, align: 'center' });
    const setBars = (t, A) => range(G).forEach(i => t.to(ab[i], { v: A[i] }, { dur: 0.8 }));
    const swap = (t, o, text) => t.to(o, { opacity: 0 }, { dur: 0.2 }).then().set(o, { text }).fadeIn(o, { dur: 0.25 });

    s.step('Six answers to one prompt, two of them right. A verifier gives <span class="c-r">reward</span> 1 to a right answer and 0 to a wrong one. GRPO turns these six numbers into six advantages, using only the group itself.', { hl: [], tok: ['rewards', 'G'], watch: { G: 6 } }, t => {
      t.fadeIn([head, cells, rT, base]);
    });
    s.step(`The group’s mean reward is ${two.mean.toFixed(3)} and its standard deviation ${two.std.toFixed(3)} (the sample standard deviation, as <code>torch.std</code> computes it).`, { hl: ['1', '2'], tok: ['mean', 'std', 'rewards'], watch: { G: 6, mean: two.mean.toFixed(3), std: two.std.toFixed(3) } }, t => {
      t.set(stat[0], { text: 'mean = ' + two.mean.toFixed(3) }).set(stat[1], { text: 'std = ' + two.std.toFixed(3) }).fadeIn(stat, { lag: 0.3 });
    });
    s.step(`<b>GRPO</b>: subtract the mean and divide by the standard deviation. A right answer gets (1 − ${two.mean.toFixed(3)}) / ${two.std.toFixed(3)} = <span class="c-h">${sgn(two.grpo[0], 3)}</span>, a wrong one <span class="c-h">${sgn(two.grpo[1], 3)}</span>. Every token of an answer gets its answer’s advantage.`, { hl: ['3'], tok: ['A', 'rewards', 'mean', 'std'], watch: { G: 6, mean: two.mean.toFixed(3), std: two.std.toFixed(3) }, trace: '' }, t => {
      t.trace(`${s.v('A')} = (${s.v('rewards', '1')} − ${s.v('mean', two.mean.toFixed(3))}) / ${s.v('std', two.std.toFixed(3))} = ${s.v('A', sgn(two.grpo[0], 3))}`);
      t.fadeIn(ab); setBars(t, two.grpo); t.set(which, { text: 'GRPO' }).fadeIn(which);
    });
    s.step(`<b>Dr. GRPO</b> drops the division: ${sgn(two.dr[0], 3)} and ${sgn(two.dr[1], 3)}. Same signs, same ratio between right and wrong, half the size here. For 0/1 rewards the standard deviation is at most about 0.55, so dropping it always shrinks the advantages.`, { hl: ['4'], tok: ['A', 'rewards', 'mean'], trace: '' }, t => {
      setBars(t, two.dr); swap(t, which, 'Dr. GRPO');
    });
    s.step(`<b>RLOO</b>: multiply Dr. GRPO by <i>G</i>/(<i>G</i> − 1) = 6/5 and you get ${sgn(two.rloo[0], 3)} and ${sgn(two.rloo[1], 3)}, which is each reward minus the mean of the other five, exactly the leave-one-out advantage of Scene 5 (eq. 62).`, { hl: ['5'], tok: ['A', 'G', 'rewards', 'mean'], trace: '' }, t => {
      t.trace(`6/5 · (${s.v('rewards', '1')} − ${s.v('mean', two.mean.toFixed(3))}) = ${s.v('A', sgn(two.rloo[0], 3))} = 1 − (1/5)·1`);
      setBars(t, two.rloo); swap(t, which, 'RLOO');
    });
    s.step(`A harder prompt: one right answer in six. Its mean is ${one.mean.toFixed(3)} and its standard deviation smaller, ${one.std.toFixed(3)}, so GRPO gives the rare right answer <span class="c-h">${sgn(one.grpo[2], 3)}</span>, against ${sgn(two.grpo[0], 3)} on the easier prompt. Dr. GRPO would give it ${sgn(one.dr[2], 3)}. Dividing by the standard deviation pushes hardest on prompts whose answers are nearly all the same.`, { hl: ['1', '2', '3'], tok: ['A', 'std', 'mean'], watch: { G: 6, mean: one.mean.toFixed(3), std: one.std.toFixed(3) }, trace: '' }, t => {
      range(G).forEach(i => t.to(cells[i], { opacity: 0 }, { dur: 0.2 }));
      t.to(rT, { opacity: 0 }, { dur: 0.2 }).then();
      range(G).forEach(i => t.set(cells[i], { text: ANS[1][i], stroke: one.r[i] ? COL.good : COL.bad }).set(rT[i], { text: 'r = ' + one.r[i] }));
      t.fadeIn([cells, rT], { dur: 0.3 });
      t.set(stat[0], { text: 'mean = ' + one.mean.toFixed(3) }).set(stat[1], { text: 'std = ' + one.std.toFixed(3) });
      setBars(t, one.grpo); swap(t, which, 'GRPO');
      t.set(big, { text: 'rare right answer:' }).set(big2, { text: `GRPO ${sgn(one.grpo[2])}` }).set(big3, { text: `Dr. GRPO ${sgn(one.dr[2])}` }).fadeIn([big, big2, big3]);
    });
    s.step('If all six answers are right, or all wrong, every reward equals the mean: every advantage is 0 and the prompt contributes no gradient at all, whichever of the three formulas is used. GRPO’s code adds a small number to the standard deviation so this case does not divide by zero.', { hl: ['3'], tok: ['A'], watch: { G: 6, mean: '1.000', std: '0.000' }, trace: '' }, t => {
      t.fadeOut([big, big2, big3], { dur: 0.2 });
      range(G).forEach(i => t.set(cells[i], { text: '5' }).to(cells[i], { stroke: COL.good }, { dur: 0.4 }).set(rT[i], { text: 'r = 1' }));
      t.set(stat[0], { text: 'mean = 1.000' }).set(stat[1], { text: 'std = 0.000' });
      setBars(t, range(G).map(() => 0));
      t.set(foot, { text: 'all-equal group → no learning signal from this prompt' }).fadeIn(foot);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 9: token ratios under PPO, GSPO and CISPO
  function sceneTokens() {
    const G = D.gspo_scene; if (!G) throw new Error('no gspo_scene data');
    const s = new Scene('#s-tokens');
    const rho = G.ratios, n = rho.length, eps = 0.2, eh = 0.28, A = 1;
    const TOK = ['Since', '3', '×', '4', '=', '12'];
    const cx = i => 140 + i * 130, rlo = 0.6, rhi = 1.45, ry0 = 70, ry1 = 250, RY = v => ry1 - (v - rlo) / (rhi - rlo) * (ry1 - ry0);
    const ppoW = rho.map(r => (A > 0 && r > 1 + eps) ? 0 : r / n);
    const gspoW = rho.map(() => G.geo / n);
    const cispoW = rho.map(r => Math.min(1 + eh, Math.max(1 - eps, r)) / n);
    const y0 = 490, unit = 520, bw = 56;
    const frame = s.custom(ctx => {
      ctx.fillStyle = COL.kl; ctx.globalAlpha *= 0.16; ctx.fillRect(70, RY(1 + eps), 800, RY(1 - eps) - RY(1 + eps)); ctx.globalAlpha /= 0.16;
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(70, RY(1)); ctx.lineTo(870, RY(1)); ctx.stroke(); ctx.setLineDash([]);
      for (const v of [0.8, 1.0, 1.2, 1.4]) drawRich(ctx, v.toFixed(1), 60, RY(v), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
      drawRich(ctx, 'token ratio ρ_{t}', 20, ry0 - 26, { size: 15, font: 'sans', color: COL.ratio });
      drawRich(ctx, '1 ± ε', 880, RY(1), { size: 14, font: 'sans', color: COL.kl });
    }, { opacity: 0 });
    const dots = rho.map((r, i) => s.custom((ctx, p) => { ctx.fillStyle = p.color; ctx.beginPath(); ctx.arc(cx(i), RY(r), 8, 0, 2 * Math.PI); ctx.fill(); drawRich(ctx, r.toFixed(2), cx(i) + 14, RY(r), { size: 15, font: 'sans', color: p.color }); }, { opacity: 0, color: COL.ratio }));
    const toks = TOK.map((w, i) => box(s, { x: cx(i) - 40, y: 268, w: 80, h: 36, text: w, stroke: C.GREY_B, textColor: C.WHITE, textSize: 17, font: 'serif' }));
    const wbars = range(n).map(i => bar(s, { x: cx(i) - bw / 2, y0, w: bw, unit, v: 0, color: COL.pi, label: v => v.toFixed(3), size: 14 }));
    const wbase = s.line(hidden({ x1: 70, x2: 870, y1: y0, y2: y0, color: C.GREY_C, width: 1.5 }));
    const wlab = label(s, { x: 20, y: 330, text: 'weight on ∇ log π_{θ}(a_{t}) per token, A = +1, |a| = 6', size: 15, color: COL.pi });
    const meth = label(s, { x: 930, y: 330, text: '', size: 20, color: C.WHITE, align: 'right' });
    const xMark = label(s, { x: cx(2), y: y0 - 44, text: '0: dropped', size: 15, color: COL.bad, align: 'center' });
    const geoL = s.line(hidden({ x1: 70, x2: 870, y1: RY(G.geo), y2: RY(G.geo), color: C.WHITE, width: 2.5 }));
    const geoT = label(s, { x: 875, y: RY(G.geo) + 18, text: 'ρ_{seq} = ' + G.geo.toFixed(3), size: 15, color: C.WHITE });
    const swap = (t, text) => t.to(meth, { opacity: 0 }, { dur: 0.2 }).then().set(meth, { text }).fadeIn(meth, { dur: 0.25 });
    const iHigh = rho.findIndex(r => r > 1 + eps), iLow = rho.findIndex(r => r < 1 - eps);

    s.step(`One completion with a positive advantage, after a few gradient steps on its batch. Each token has its own ratio <i>ρ<sub>t</sub></i> of new to old probability. Most are near 1; “${TOK[iHigh]}” has moved up to ${rho[iHigh].toFixed(2)} and “${TOK[iLow]}” down to ${rho[iLow].toFixed(2)}.`, t => {
      t.fadeIn([frame, toks]).fadeIn(dots, { lag: 0.08 });
    });
    s.step(`<b>PPO and GRPO</b> clip per token. The weight on each token’s ∇ log <i>π</i> is <i>ρ<sub>t</sub></i>/6 while the min picks the raw term. “${TOK[iHigh]}” is past 1 + <i>ε</i> with <i>A</i> &gt; 0, so its gradient is exactly 0: the token is dropped from this update. “${TOK[iLow]}” is below 1 − <i>ε</i>, but with <i>A</i> &gt; 0 that region is not clipped, and it keeps weight ${(rho[iLow] / n).toFixed(3)}.`, t => {
      t.fadeIn([wbase, wlab, wbars]); swap(t, 'PPO / GRPO');
      range(n).forEach(i => t.to(wbars[i], { v: ppoW[i] }, { dur: 0.8 }));
      t.then(0.2).fadeIn(xMark).indicate(toks[iHigh], { color: COL.bad });
    });
    s.step(`<b>GSPO</b> uses one ratio for the whole completion, the geometric mean of the six: exp(mean of log <i>ρ<sub>t</sub></i>) = ${G.geo.toFixed(4)}. It is inside the band, so every token gets the same weight, ${(G.geo / n).toFixed(4)}. One token’s large ratio is diluted by the others instead of dropping that token.`, t => {
      t.fadeOut(xMark, { dur: 0.2 }).fadeIn([geoL, geoT]); swap(t, 'GSPO');
      range(n).forEach(i => t.to(wbars[i], { v: gspoW[i] }, { dur: 0.8 }));
    });
    s.step(`<b>CISPO</b> keeps per-token ratios but clips the <em>weight</em> to [1 − ε<sub>low</sub>, 1 + ε<sub>high</sub>] = [0.8, 1.28] and stops its gradient. “${TOK[iHigh]}” keeps a gradient with weight 1.28/6 = ${(1.28 / n).toFixed(4)}; “${TOK[iLow]}” is raised to 0.8/6. No token is dropped.`, t => {
      t.fadeOut([geoL, geoT], { dur: 0.3 }); swap(t, 'CISPO');
      range(n).forEach(i => t.to(wbars[i], { v: cispoW[i] }, { dur: 0.8 }));
      t.then(0.2).indicate(toks[iHigh], { color: COL.good });
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch06a]', fn.name, e); } };
  [sceneLoop, sceneShape, sceneSnippet, sceneDeriv, sceneRloo, scenePpo, sceneValue, sceneGrpo, sceneTokens].forEach(run);
})();
