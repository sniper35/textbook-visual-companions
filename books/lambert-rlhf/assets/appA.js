/* Lambert, RLHF, Appendix A (Definitions) — scenes. Interactive and measured figures are in appA-widgets.js.
 * Every number comes from window.APPA (assets/appA-data.js, written by checks/appA_definitions.py). */
(function () {
  'use strict';
  const { Scene, C, bar, axes } = Companion;
  const D = window.APPA || {};
  const M = D.models || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const BANG = String.fromCharCode(33);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const fx = (v, d) => (v < -0.5 * Math.pow(10, -d) ? '−' : '') + Math.abs(v).toFixed(d);
  const f2 = v => fx(v, 2), f3 = v => fx(v, 3), f4 = v => fx(v, 4);
  const sgn = (v, d = 2) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);
  const tokTxt = s => (s.trim() === '' ? '␣' : s.trim());
  const sci = v => { const e = Math.floor(Math.log10(v)), m = v / Math.pow(10, e); return `${m.toFixed(1)} × 10^{${e < 0 ? '−' : ''}${Math.abs(e)}}`; };

  // The book's colour key, the same in every chapter of this companion.
  const COL = { pol: C.BLUE, ref: C.TEAL, r: C.GOLD, A: C.ORANGE, V: C.MAROON_A, kl: C.PURPLE_A, yc: C.GREEN, yr: C.RED,
    samp: C.PINK, now: C.YELLOW, grey: C.GREY_C, txt: C.GREY_A };

  // ------------------------------------------------------------------ scene 1: eq. 167 on a real sentence
  function sceneFactor() {
    const F = M.factor; if (!F) throw new Error('no measured factor data');
    const s = new Scene('#s-factor');
    const toks = [F.first].concat(F.rows.map(r => r.tok)), n = toks.length;
    const x0 = 92, cw = 56, cx = i => x0 + i * cw + cw / 2, y0 = 352, unit = 190;
    const cells = toks.map((t, i) => s.cell(hidden({ x: cx(i) - 26, y: 370, w: 52, h: 36, radius: 5, text: tokTxt(t), font: 'sans', textSize: 13.5,
      stroke: i ? C.GREY_B : C.GREY_D, textColor: i ? C.WHITE : C.GREY_C })));
    const bars = F.rows.map((r, j) => bar(s, { x: cx(j + 1) - 17, y0, w: 34, unit, v: 0, color: COL.pol, label: v => (v < 0.001 ? v.toFixed(4) : v.toFixed(2)), size: 13 }));
    const lps = F.rows.map((r, j) => s.text(hidden({ x: cx(j + 1), y: 426, text: f2(r.logp), size: 13, font: 'sans', color: COL.pol, align: 'center' })));
    const base = s.line(hidden({ x1: x0 + cw, x2: x0 + n * cw, y1: y0, y2: y0, color: C.GREY_C, width: 1.2 }));
    const labP = s.text(hidden({ x: x0 + cw - 8, y: 230, text: 'P(x_{t} | x_{<t})', size: 15, color: COL.pol, align: 'right' }));
    const labL = s.text(hidden({ x: x0 + cw - 8, y: 426, text: 'log', size: 14, font: 'sans', color: COL.pol, align: 'right' }));
    const ctxLab = s.text(hidden({ x: cx(0), y: 356, text: 'context', size: 12.5, font: 'sans', color: C.GREY_C, align: 'center' }));
    // inset: the model's top five candidates at one position
    const insTitle = s.text(hidden({ x: 480, y: 30, text: '', size: 15, font: 'sans', color: C.GREY_A, align: 'center' }));
    const ins = range(5).map(k => s.cell(hidden({ x: 105 + k * 152, y: 52, w: 144, h: 34, radius: 5, text: '', font: 'sans', textSize: 14, stroke: C.GREY_D, textColor: C.GREY_A })));
    const insNote = s.text(hidden({ x: 480, y: 108, text: '', size: 14, font: 'sans', color: COL.now, align: 'center' }));
    const prodLine = s.text(hidden({ x: 480, y: 470, text: '', size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));
    const logLine = s.text(hidden({ x: 480, y: 505, text: '', size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));
    const showTop = (t, j) => {
      const r = F.rows[j], ctx = toks.slice(0, j + 1).join('');
      t.set(insTitle, { text: `after “${ctx.trim()}” the model’s top five next tokens:` });
      r.top.forEach((tp, k) => t.set(ins[k], { text: `${tokTxt(tp[0])}  ${tp[1].toFixed(3)}`, stroke: tp[0] === r.tok ? COL.now : C.GREY_D, textColor: tp[0] === r.tok ? COL.now : C.GREY_A }));
      t.set(insNote, { text: r.rank === 1 ? '' : `the true next token, “${tokTxt(r.tok)}”, has p = ${r.p < 0.001 ? r.p.toFixed(4) : r.p.toFixed(3)} and rank ${r.rank.toLocaleString('en-US')}` });
      t.fadeIn([insTitle, ins, insNote], { dur: 0.3 });
    };
    const j0 = 0, jParis = F.rows.findIndex(r => r.tok.trim() === 'Paris'), jItaly = F.rows.findIndex(r => r.tok.trim() === 'Italy');
    const sure = F.rows.map((r, j) => [r.p, j]).sort((a, b) => b[0] - a[0]).slice(0, 2).map(([, j]) => j);
    const r0 = F.rows[j0], rP = F.rows[jParis], rI = F.rows[jItaly];

    s.step(`Qwen3-0.6B-Base splits the sentence into ${n} tokens. Eq. 167 assigns one probability per token, each conditioned on the tokens before it. The model has no start-of-text token, so the first token, “${F.first}”, is context only; above each remaining token is its measured probability.`, t => {
      t.fadeIn([base, labP, cells, ctxLab], { lag: 0.02 });
      F.rows.forEach((r, j) => { t.to(bars[j], { v: r.p, opacity: 1 }, { dur: 0.5, delay: 0.03 * j }); });
    });
    s.step(`Position 2. Having read “${F.first}”, the model gives a distribution over all 151,936 tokens of its vocabulary. Its top guess is “${tokTxt(r0.top[0][0])}” at ${r0.top[0][1].toFixed(2)}. The token that actually came, “${tokTxt(r0.tok)}”, gets ${r0.p.toFixed(4)}, rank ${r0.rank.toLocaleString('en-US')}: almost any word can follow “The”.`, t => {
      t.indicate(cells[1]); showTop(t, j0);
    });
    s.step(`With more context, some factors rise near 1: “${tokTxt(F.rows[sure[0]].tok)}” in “${toks.slice(0, sure[0] + 2).join('').trim()}” gets ${F.rows[sure[0]].p.toFixed(3)}, and “${tokTxt(F.rows[sure[1]].tok)}” in “${toks.slice(0, sure[1] + 2).join('').trim()}” ${F.rows[sure[1]].p.toFixed(3)}.`, t => {
      t.fadeOut([insTitle, ins, insNote], { dur: 0.3 }).then(0.1);
      t.indicate([cells[sure[0] + 1], cells[sure[1] + 1]]);
    });
    s.step(`After “The capital of France is”, the top guess is “Paris” at ${rP.p.toFixed(2)}. Next come “${tokTxt(rP.top[1][0])}” and “${tokTxt(rP.top[2][0])}”: blanks, the way a quiz sheet on the web would continue. A base model predicts web text, not answers.`, t => {
      t.indicate(cells[jParis + 1]); showTop(t, jParis);
    });
    s.step(`At “Italy” the model ranks it ${rI.rank}${rI.rank === 3 ? 'rd' : 'th'}, after “${tokTxt(rI.top[0][0])}” (${rI.top[0][1].toFixed(2)}) and “${tokTxt(rI.top[1][0])}” (${rI.top[1][1].toFixed(2)}). It knew a country was coming, not which one. Once it has seen “Italy”, “Rome” gets ${F.rows[jItaly + 2].p.toFixed(2)}.`, t => {
      t.fadeOut([insTitle, ins, insNote], { dur: 0.25 }).then();
      t.indicate(cells[jItaly + 1]); showTop(t, jItaly);
    });
    const shown = F.rows.slice(0, 3).map(r => (r.p < 0.001 ? r.p.toFixed(4) : r.p.toFixed(3))).join(' × ');
    s.step(`Eq. 167 multiplies the ${F.rows.length} factors: P(x | “${F.first}”) = ${sci(F.p_total).replace('^{', '<sup>').replace('}', '</sup>')}. Any long text has a vanishingly small probability, and a product of thousands of factors underflows a float. So nobody multiplies.`, t => {
      t.fadeOut([insTitle, ins, insNote], { dur: 0.25 });
      t.set(prodLine, { text: `P(x | ${F.first}) = ${shown} × … × ${F.rows.at(-1).p.toFixed(3)} = ${sci(F.p_total)}` }).fadeIn(prodLine);
    });
    s.step(`They add logarithms. The ${F.rows.length} log-probabilities sum to ${f2(F.logp_total)}. The negative of that, divided by the number of tokens, is the NLL of eq. 168: ${F.nll_mean.toFixed(3)} nats per token. Its exponential, the perplexity, is ${F.ppl.toFixed(2)}: on average the model was as unsure as a fair choice among about ${F.ppl.toFixed(1)} tokens.`, t => {
      t.fadeIn([labL, lps], { lag: 0.04 });
      t.set(logLine, { text: `log P = ${f2(F.rows[0].logp)} ${F.rows.slice(1, 3).map(r => '− ' + Math.abs(r.logp).toFixed(2)).join(' ')} − … = ${f2(F.logp_total)}   ·   NLL ${F.nll_mean.toFixed(3)} per token   ·   perplexity ${F.ppl.toFixed(2)}` }).fadeIn(logLine);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: eq. 168, the loss, line by line
  function sceneNll() {
    const E = D.nll; if (!E) throw new Error('no nll data');
    const VAR = { logits: COL.pol, targets: C.YELLOW_D, logps: COL.pol, per_token_logps: COL.pol, mask: C.GREY_B };
    const s = new Scene('#s-nll', { code: { title: 'The loss of eq. 168 (PyTorch)', lang: 'py', vars: VAR, lines: [
      ['1', 'logits = logits[:, :-1]'],
      ['2', 'targets = input_ids[:, 1:]'],
      ['3', 'logps = logits.log_softmax(-1)'],
      ['4', 'per_token_logps = logps.gather('],
      ['', '    -1, targets[..., None]).squeeze(-1)'],
      ['5', 'loss = -(per_token_logps * mask).sum()'],
      ['', '       / mask.sum()'],
    ] } });
    const V = E.vocab, nV = V.length, gx = c => 214 + c * 98, gy = r => 196 + r * 70, cw = 88, ch = 54;
    const inp = E.seq.map((w, i) => s.cell(hidden({ x: 250 + i * 130, y: 22, w: 100, h: 38, radius: 6, text: w, font: 'sans', textSize: 17, stroke: C.GREY_B })));
    const inpLab = s.text(hidden({ x: 232, y: 41, text: 'input_ids', size: 15, font: 'mono', color: C.GREY_B, align: 'right' }));
    const tgt = E.seq.slice(1).map((w, i) => s.cell(hidden({ x: 250 + i * 130, y: 86, w: 100, h: 38, radius: 6, text: w, font: 'sans', textSize: 17, stroke: C.YELLOW_D, textColor: C.YELLOW_D })));
    const tgtLab = s.text(hidden({ x: 232, y: 105, text: 'targets', size: 15, font: 'mono', color: C.YELLOW_D, align: 'right' }));
    const shiftArr = E.seq.slice(1).map((w, i) => s.arrow(hidden({ x1: 250 + (i + 1) * 130 + 30, y1: 62, x2: 250 + i * 130 + 70, y2: 84, color: C.YELLOW_D, width: 1.6, headSize: 7 })));
    const head = V.map((w, c) => s.text(hidden({ x: gx(c) + cw / 2, y: 168, text: w, size: 15, font: 'sans', color: C.GREY_B, align: 'center' })));
    const rowLab = range(3).map(r => s.text(hidden({ x: 200, y: gy(r) + ch / 2, text: E.seq.slice(0, r + 1).join(' ') + ' →', size: 15, font: 'sans', color: C.GREY_A, align: 'right' })));
    const grid = range(3).map(r => range(nV).map(c => s.cell(hidden({ x: gx(c), y: gy(r), w: cw, h: ch, radius: 4, text: fx(E.logits[r][c], 1), font: 'sans', textSize: 16,
      stroke: C.GREY_D, fill: COL.pol, fillOpacity: 0, textColor: C.GREY_A }))));
    const right = range(3).map(r => s.text(hidden({ x: 900, y: gy(r) + ch / 2, text: '', size: 16, font: 'sans', color: COL.pol, align: 'center' })));
    const rightHead = s.text(hidden({ x: 900, y: 168, text: 'log p', size: 15, font: 'sans', color: COL.pol, align: 'center' }));
    const lossLine = s.text(hidden({ x: 520, y: 432, text: '', size: 17, font: 'sans', color: C.WHITE, align: 'center' }));
    const lossLine2 = s.text(hidden({ x: 520, y: 470, text: '', size: 17, font: 'sans', color: C.GREY_A, align: 'center' }));
    const maskLine = s.text(hidden({ x: 520, y: 508, text: '', size: 16, font: 'sans', color: C.GREY_B, align: 'center' }));
    const lab = E.labels, tp = E.tok_p, tl = E.tok_logp;

    s.step(`Four tokens, “${E.seq.join(' ')}”, and a vocabulary of six words. The model returns a row of scores (logits) at every position. The row after “${E.seq.slice(0, 3).join(' ')}” is shown; the row after “${E.seq.join(' ')}” would predict a fifth token we do not have, so line 1 drops it.`,
      { hl: ['1'], tok: ['logits'] }, t => {
        t.fadeIn([inp, inpLab, head, rowLab, grid.flat()], { lag: 0.01 });
      });
    s.step('The output at position <i>t</i> is a guess for token <i>t</i> + 1, so the targets are the same tokens shifted left by one. This shift is the only part of eq. 168 that the formula does not show.',
      { hl: ['2'], tok: ['targets'] }, t => {
        t.fadeIn([tgtLab, shiftArr, tgt], { lag: 0.1 });
      });
    s.step(`Log-soft-max turns each row into log-probabilities over the vocabulary; the cells show the probabilities, which sum to 1 across each row. After “the” the model puts ${E.probs[0][lab[0]].toFixed(2)} on “${V[lab[0]]}”.`,
      { hl: ['3'], tok: ['logps', 'logits'] }, t => {
        range(3).forEach(r => range(nV).forEach(c => {
          const p = E.probs[r][c];
          t.to(grid[r][c], { fillOpacity: 0.08 + 0.62 * p / 0.75, textColor: C.WHITE }, { dur: 0.6, delay: 0.03 * c });
          t.set(grid[r][c], { text: p.toFixed(3) }, { delay: 0.3 + 0.03 * c });
        }));
      });
    s.step(`The gather picks, in each row, the entry of the true next token: ${range(3).map(r => `${V[lab[r]]} ${tp[r].toFixed(3)}`).join(', ')}. Their logs are ${range(3).map(r => f3(tl[r])).join(', ')}. The other five entries of each row play no part in the loss.`,
      { hl: ['4'], tok: ['per_token_logps', 'logps', 'targets'], watch: { per_token_logps: '' } }, t => {
        t.fadeIn(rightHead, { dur: 0.3 });
        range(3).forEach(r => {
          t.to(grid[r][lab[r]], { stroke: COL.now, lineWidth: 3 }, { dur: 0.3 }).pulse(grid[r][lab[r]], { scale: 1.12 }, { dur: 0.5 });
          t.set(right[r], { text: f3(tl[r]) }).fadeIn(right[r], { dur: 0.3 });
          t.watch({ per_token_logps: '[' + range(r + 1).map(k => f3(tl[k])).join(', ') + ']' });
          t.mark(0.25);
        });
      });
    s.step(`The loss is minus their average: (${range(3).map(r => Math.abs(tl[r]).toFixed(3)).join(' + ')}) / 3 = ${E.nll.toFixed(4)}. Adding the logs is the same as multiplying the probabilities: P = ${E.p_total.toFixed(4)}. Perplexity is e<sup>${E.nll.toFixed(3)}</sup> = ${E.ppl.toFixed(2)}.`,
      { hl: ['5'], tok: ['per_token_logps', 'mask'], watch: { per_token_logps: '[' + tl.map(f3).join(', ') + ']', mask: '[1, 1, 1]' } }, t => {
        t.trace(`loss = −(${f3(tl[0])} ${tl.slice(1).map(v => '− ' + Math.abs(v).toFixed(3)).join(' ')}) / 3 = ${E.nll.toFixed(4)}`);
        t.set(lossLine, { text: `loss = (${tl.map(v => Math.abs(v).toFixed(3)).join(' + ')}) / 3 = ${E.nll.toFixed(4)}` }).fadeIn(lossLine);
        t.set(lossLine2, { text: `= −log of ${tp.map(v => v.toFixed(3)).join(' × ')} = −log ${E.p_total.toFixed(4)}, over 3 tokens  ·  perplexity ${E.ppl.toFixed(2)}` }).fadeIn(lossLine2, { delay: 0.3 });
      });
    const keep = E.mask.map(m => m === 1);
    s.step(`In post-training, prompt tokens are not trained on. If “${E.seq.slice(0, 2).join(' ')}” is the prompt, the prediction of “${E.seq[1]}” is masked out and the loss averages the remaining two: (${tl.filter((_, r) => keep[r]).map(v => Math.abs(v).toFixed(3)).join(' + ')}) / 2 = ${E.nll_masked.toFixed(4)}.`,
      { hl: ['5'], tok: ['mask', 'per_token_logps'], watch: { per_token_logps: '[' + tl.map(f3).join(', ') + ']', mask: '[' + E.mask.join(', ') + ']' } }, t => {
        t.trace(`loss = −(${tl.filter((_, r) => keep[r]).map((v, i) => (i ? '− ' + Math.abs(v).toFixed(3) : f3(v))).join(' ')}) / 2 = ${E.nll_masked.toFixed(4)}`);
        range(3).forEach(r => { if (!keep[r]) t.to([grid[r], rowLab[r], right[r]], { opacity: 0.25 }, { dur: 0.5 }); });
        t.to([inp[0], inp[1]], { stroke: C.GREY_D, textColor: C.GREY_C }, { dur: 0.5 });
        t.set(maskLine, { text: `prompt masked: (${tl.filter((_, r) => keep[r]).map(v => Math.abs(v).toFixed(3)).join(' + ')}) / 2 = ${E.nll_masked.toFixed(4)}` }).fadeIn(maskLine);
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: one trunk, two heads
  function sceneHeads() {
    const H = D.heads; if (!H) throw new Error('no heads data');
    const s = new Scene('#s-heads');
    const toks = ['the', 'cat', 'sat'];
    const tk = toks.map((w, i) => s.cell(hidden({ x: 24, y: 196 + i * 50, w: 80, h: 40, radius: 6, text: w, font: 'sans', textSize: 16, stroke: C.GREY_B })));
    const trunk = s.cell(hidden({ x: 150, y: 180, w: 190, h: 170, radius: 10, stroke: C.GREY_B, text: '', fill: '#1a1d26', fillOpacity: 1 }));
    const trunkT = [s.text(hidden({ x: 245, y: 236, text: 'decoder-only', size: 16, font: 'sans', color: C.GREY_A, align: 'center' })),
      s.text(hidden({ x: 245, y: 262, text: 'Transformer', size: 16, font: 'sans', color: C.GREY_A, align: 'center' })),
      s.text(hidden({ x: 245, y: 296, text: 'self-attention + MLP, × L', size: 13, font: 'sans', color: C.GREY_C, align: 'center' }))];
    const a1 = s.arrow(hidden({ x1: 108, y1: 265, x2: 146, y2: 265, color: C.GREY_B, width: 2 }));
    const hc = H.h.map((v, j) => s.cell(hidden({ x: 392, y: 186 + j * 40, w: 64, h: 36, radius: 4, text: fx(v, 1), font: 'sans', textSize: 16, stroke: C.GREY_A })));
    const hLab = s.text(hidden({ x: 424, y: 168, text: 'h, size d = 4', size: 14, font: 'sans', color: C.GREY_A, align: 'center' }));
    const a2 = s.arrow(hidden({ x1: 344, y1: 265, x2: 388, y2: 265, color: C.GREY_B, width: 2 }));
    const lmBox = s.cell(hidden({ x: 512, y: 62, w: 156, h: 70, radius: 8, stroke: COL.pol, text: '', fill: '#10202a', fillOpacity: 1 }));
    const lmT = [s.text(hidden({ x: 590, y: 86, text: 'LM head', size: 16, font: 'sans', color: COL.pol, align: 'center' })),
      s.text(hidden({ x: 590, y: 110, text: 'W: 6 × 4', size: 14, font: 'sans', color: C.GREY_A, align: 'center' }))];
    const rBox = s.cell(hidden({ x: 512, y: 396, w: 156, h: 70, radius: 8, stroke: COL.r, text: '', fill: '#2a2010', fillOpacity: 1 }));
    const rT = [s.text(hidden({ x: 590, y: 420, text: 'reward head', size: 16, font: 'sans', color: COL.r, align: 'center' })),
      s.text(hidden({ x: 590, y: 444, text: 'w: 1 × 4, bias b', size: 14, font: 'sans', color: C.GREY_A, align: 'center' }))];
    const a3 = s.arrow(hidden({ x1: 460, y1: 200, x2: 508, y2: 120, color: COL.pol, width: 2 }));
    const a4 = s.arrow(hidden({ x1: 460, y1: 330, x2: 508, y2: 410, color: COL.r, width: 2 }));
    const a5 = s.arrow(hidden({ x1: 672, y1: 97, x2: 714, y2: 97, color: COL.pol, width: 2 }));
    const a6 = s.arrow(hidden({ x1: 672, y1: 431, x2: 714, y2: 431, color: COL.r, width: 2 }));
    const P = H.lm_probs, L = H.lm_logits, best = P.indexOf(Math.max(...P));
    const wl = H.vocab.map((w, i) => s.text(hidden({ x: 772, y: 36 + i * 30, text: w, size: 14, font: 'sans', color: C.GREY_A, align: 'right' })));
    const lg = H.vocab.map((w, i) => s.text(hidden({ x: 816, y: 36 + i * 30, text: f2(L[i]), size: 14, font: 'sans', color: C.GREY_B, align: 'right' })));
    const pb = H.vocab.map((w, i) => s.custom((ctx, p) => {
      ctx.fillStyle = COL.pol; ctx.globalAlpha *= 0.75; ctx.fillRect(828, 36 + i * 30 - 9, p.v * 320, 18);
      ctx.globalAlpha /= 0.75; Companion.drawRich(ctx, p.v.toFixed(2), 834 + p.v * 320, 36 + i * 30, { size: 13, font: 'sans', color: COL.pol });
    }, { v: 0, opacity: 0 }));
    const lgHead = [s.text(hidden({ x: 816, y: 12, text: 'logit', size: 12.5, font: 'sans', color: C.GREY_C, align: 'right' })), s.text(hidden({ x: 834, y: 12, text: 'prob', size: 12.5, font: 'sans', color: C.GREY_C }))];
    const rOut = s.cell(hidden({ x: 722, y: 410, w: 140, h: 44, radius: 6, stroke: COL.r, text: 'r = ' + H.reward.toFixed(2), font: 'sans', textSize: 19, textColor: COL.r }));
    const foot = s.text(hidden({ x: 480, y: 512, text: '', size: 15, font: 'sans', color: C.GREY_A, align: 'center' }));
    const Wr = H.W[best], wTerms = H.w.map((w, j) => `${fx(w, 2)}·${fx(H.h[j], 1)}`);

    s.step('Tokens go into the trunk, a decoder-only Transformer. At every position it produces a vector of size <i>d</i>, the hidden state <i>h</i>. Here <i>d</i> = 4 and only the last position’s state is drawn.', t => {
      t.fadeIn([tk, a1, trunk, trunkT], { lag: 0.05 }).then(0.1).fadeIn([a2, hLab, hc], { lag: 0.05 });
    });
    s.step(`The LM head is a matrix <i>W</i> with one row per vocabulary entry. Each logit is a row times <i>h</i>; the row for “${H.vocab[best]}” is (${Wr.map(v => fx(v, 0)).join(', ')}), giving ${f2(L[best])}, the largest. A soft-max over the six logits gives the next-token distribution of eq. 167.`, t => {
      t.fadeIn([a3, lmBox, lmT]).then(0.1).fadeIn([a5, lgHead, wl, lg], { lag: 0.03 });
      pb.forEach((b, i) => t.to(b, { v: P[i], opacity: 1 }, { dur: 0.6, delay: 0.05 * i }));
      t.then(0.2).indicate(wl[best]);
    });
    s.step(`A reward model keeps the trunk and swaps the head for one that outputs a single number, read at the last token: <i>r</i> = ${wTerms.join(' + ').replace(/\+ −/g, '− ')} + ${H.b} = ${H.reward.toFixed(2)}. Chapter 5 trains this head on preference pairs.`, t => {
      t.fadeIn([a4, rBox, rT]).then(0.1).fadeIn([a6, rOut]).indicate(rOut);
    });
    const R = H.real;
    s.step(R ? `Real sizes, for Qwen3-0.6B-Base: <i>d</i> = ${R.d.toLocaleString('en-US')} and a vocabulary of ${R.V.toLocaleString('en-US')} entries, so the LM head has ${(R.d * R.V / 1e6).toFixed(1)} million weights (shared with the input embedding in this model). A reward head has ${(R.d + 1).toLocaleString('en-US')}.`
      : 'Real models have the same two shapes, with a hidden size in the thousands and a vocabulary in the hundreds of thousands.', t => {
      if (R) t.set(foot, { text: `Qwen3-0.6B: d = ${R.d.toLocaleString('en-US')}, V = ${R.V.toLocaleString('en-US')}  →  LM head ${R.d.toLocaleString('en-US')} × ${R.V.toLocaleString('en-US')} = ${(R.d * R.V).toLocaleString('en-US')} weights;  reward head ${(R.d + 1).toLocaleString('en-US')}` });
      t.fadeIn(foot);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: KL term by term
  function sceneKl() {
    const K = D.kl; if (!K) throw new Error('no kl data');
    const VAR = { p: COL.pol, logp: COL.pol, logq: COL.ref, log_ratio: COL.kl, kl: COL.kl, x: COL.samp, kl_est: COL.kl };
    const s = new Scene('#s-kl', { code: { title: 'Eq. 169, exact and sampled', lang: 'py', vars: VAR, lines: [
      ['1', 'log_ratio = logp - logq'],
      ['2', 'kl = (p * log_ratio).sum()'],
      ['3', 'x = torch.multinomial(p, n)'],
      ['4', 'kl_est = log_ratio[x].mean()'],
    ] } });
    const P = K.p, Q = K.q, T = K.terms, cx = i => 130 + i * 150, y0 = 280, unit = 340;
    const pb = range(3).map(i => bar(s, { x: cx(i) - 52, y0, w: 46, unit, v: P[i], color: COL.pol, label: v => v.toFixed(2), size: 14 }));
    const qb = range(3).map(i => bar(s, { x: cx(i) + 6, y0, w: 46, unit, v: Q[i], color: COL.ref, label: v => v.toFixed(2), size: 14 }));
    const axis = s.line(hidden({ x1: 60, x2: 470, y1: y0, y2: y0, color: C.GREY_C, width: 1.2 }));
    const xl = range(3).map(i => s.text(hidden({ x: cx(i), y: y0 + 18, text: `x = ${i + 1}`, size: 14, font: 'sans', color: C.GREY_A, align: 'center' })));
    const leg = [s.text(hidden({ x: 70, y: 36, text: 'P', size: 20, color: COL.pol })), s.text(hidden({ x: 92, y: 36, text: '(the policy)', size: 14, font: 'sans', color: COL.pol })),
      s.text(hidden({ x: 230, y: 36, text: 'Q', size: 20, color: COL.ref })), s.text(hidden({ x: 252, y: 36, text: '(the reference)', size: 14, font: 'sans', color: COL.ref }))];
    const ty0 = 420, tunit = 200;
    const tb = range(3).map(i => bar(s, { x: cx(i) - 28, y0: ty0, w: 56, unit: tunit, v: 0, color: COL.kl, label: v => fx(v, 3), size: 14 }));
    const taxis = s.line(hidden({ x1: 60, x2: 470, y1: ty0, y2: ty0, color: C.GREY_C, width: 1.2 }));
    const tlab = s.text(hidden({ x: 58, y: ty0 + 34, text: 'P log P/Q', size: 14, font: 'sans', color: COL.kl }));
    const sum1 = s.text(hidden({ x: 520, y: 60, text: '', size: 17, font: 'sans', color: COL.kl }));
    const sum2 = s.text(hidden({ x: 520, y: 96, text: '', size: 17, font: 'sans', color: C.GREY_A }));
    const A = axes(s, { x: 580, y: 170, w: 340, h: 220, xr: [0, 20], yr: [-1, 1], xticks: [0, 5, 10, 15, 20], yticks: [-1, -0.5, 0, 0.5, 1], xlabel: 'samples drawn from P', ylabel: 'running mean of log P/Q', size: 12.5 });
    const run = K.running.map((v, i) => [i + 1, v]);
    const curve = A.curve(run, { color: COL.kl, width: 2.5 });
    const exact = A.hline(K.kl, { color: C.GREY_B, dash: [5, 5], label: `exact ${K.kl.toFixed(3)}`, labelX: 600 });
    const dots = K.draws.map((x, i) => A.dot({ vx: i + 1, vy: K.k1[i], r: 3.5, color: COL.samp }));
    const note = s.text(hidden({ x: 750, y: 470, text: '', size: 14, font: 'sans', color: C.GREY_A, align: 'center' }));
    const lr = i => Math.log(P[i] / Q[i]);

    s.step('Two distributions over three outcomes. <span class="c-q"><i>P</i> = (0.5, 0.3, 0.2)</span> plays the policy and <span class="c-t"><i>Q</i> = (0.25, 0.25, 0.5)</span> the reference. Eq. 169 adds one term per outcome.',
      { hl: [], tok: [] }, t => { t.fadeIn([axis, xl, leg, pb, qb], { lag: 0.03 }); });
    s.step(`Outcome 1. <i>P</i> finds it twice as likely as <i>Q</i>: log(0.5/0.25) = log 2 = ${lr(0).toFixed(3)}. Weighted by <i>P</i>(1) = 0.5, the term is ${T[0].toFixed(3)}.`,
      { hl: ['1', '2'], tok: ['log_ratio', 'logp', 'logq', 'p'], watch: { log_ratio: `[${lr(0).toFixed(3)}, …]` } }, t => {
        t.fadeIn([taxis, tlab]).indicate(xl[0]);
        t.to(tb[0], { v: T[0], opacity: 1 }, { dur: 0.7 });
      });
    s.step(`Outcome 2: 0.3 × log(0.3/0.25) = ${T[1].toFixed(3)}. Outcome 3, where <i>Q</i> is the likelier one: 0.2 × log(0.2/0.5) = ${fx(T[2], 3)}. A single term can be negative.`,
      { hl: ['1', '2'], tok: ['log_ratio', 'p'], watch: { log_ratio: `[${range(3).map(i => fx(lr(i), 3)).join(', ')}]` } }, t => {
        t.to(tb[1], { v: T[1], opacity: 1 }, { dur: 0.6 }).mark(0.3);
        t.to(tb[2], { v: T[2], opacity: 1 }, { dur: 0.7 }).indicate(xl[2]);
      });
    s.step(`The sum is ${K.kl.toFixed(3)}. The negative term is always outweighed: KL is zero only when <i>P</i> = <i>Q</i> and positive otherwise.`,
      { hl: ['2'], tok: ['kl'], watch: { log_ratio: `[${range(3).map(i => fx(lr(i), 3)).join(', ')}]`, kl: K.kl.toFixed(4) } }, t => {
        t.trace(`kl = ${T.map(v => fx(v, 3)).join(' + ').replace(/\+ −/g, '− ')} = ${K.kl.toFixed(4)}`);
        t.set(sum1, { text: `KL(P‖Q) = ${T.map(v => fx(v, 3)).join(' + ').replace(/\+ −/g, '− ')} = ${K.kl.toFixed(3)}` }).fadeIn(sum1);
      });
    s.step(`Swap the roles and the answer changes: KL(<i>Q</i>‖<i>P</i>) = ${K.rterms.map(v => fx(v, 3)).join(' + ').replace(/\+ −/g, '− ')} = ${K.rkl.toFixed(3)}. The book’s “KL distance” is not symmetric, so it is not a distance.`,
      { hl: ['2'], tok: [] }, t => {
        t.set(sum2, { text: `KL(Q‖P) = ${K.rterms.map(v => fx(v, 3)).join(' + ').replace(/\+ −/g, '− ')} = ${K.rkl.toFixed(3)}` }).fadeIn(sum2).indicate(sum2);
      });
    const last = K.running.at(-1), mc = K.mc;
    s.step(`A trainer cannot sum over every completion. It draws samples from <i>P</i> and averages log <i>P</i>/<i>Q</i> of what it drew. After ${K.draws.length} draws the running mean is ${last.toFixed(3)}; the exact value is ${K.kl.toFixed(3)}. With ${mc.n.toLocaleString('en-US')} draws it is ${mc.k1_mean.toFixed(4)}.`,
      { hl: ['3', '4'], tok: ['x', 'kl_est', 'log_ratio'], watch: { kl: K.kl.toFixed(4), kl_est: last.toFixed(4) } }, t => {
        t.fadeIn([A.frame, exact]).then(0.1);
        t.to(curve, { opacity: 1 }, { dur: 0.1 }).to(curve, { u: 1 }, { dur: 2.2, ease: 'linear' });
        dots.forEach((d, i) => t.fadeIn(d, { dur: 0.15, delay: 2.2 * i / 20 }));
        t.then(0.2).set(note, { text: `${mc.n.toLocaleString('en-US')} draws: ${mc.k1_mean.toFixed(4)}  (one draw: sd ${mc.k1_sd.toFixed(2)})` }).fadeIn(note);
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: prompt, completions, preference
  function scenePair() {
    const Pp = D.pair; if (!Pp) throw new Error('no pair data');
    const s = new Scene('#s-pair', { height: 500 });
    const prompt = s.cell(hidden({ x: 250, y: 26, w: 460, h: 46, radius: 8, stroke: C.GREY_B, text: Pp.prompt, font: 'sans', textSize: 18, textColor: C.GREY_A }));
    const pLab = s.text(hidden({ x: 236, y: 49, text: 'x', size: 22, color: C.GREY_B, align: 'right' }));
    const row = (toks, probs, y, col) => toks.map((w, i) => ({
      c: s.cell(hidden({ x: 130 + i * 92, y, w: 84, h: 44, radius: 6, text: w, font: 'sans', textSize: 18, stroke: col, textColor: col })),
      p: s.text(hidden({ x: 172 + i * 92, y: y - 16, text: probs[i].toFixed(2), size: 14, font: 'sans', color: COL.pol, align: 'center' })) }));
    const yc = row(Pp.yc, Pp.pc, 150, COL.yc), yr = row(Pp.yr, Pp.pr, 290, COL.yr);
    const ycLab = s.text(hidden({ x: 116, y: 172, text: 'y_{c}', size: 22, color: COL.yc, align: 'right' }));
    const yrLab = s.text(hidden({ x: 116, y: 312, text: 'y_{r}', size: 22, color: COL.yr, align: 'right' }));
    const piC = s.text(hidden({ x: 440, y: 172, text: `π_{θ}(y_{c} | x) = ${Pp.pc.map(v => v.toFixed(2)).join(' × ')} = ${Pp.pi_c.toFixed(3)}`, size: 18, color: COL.pol }));
    const piR = s.text(hidden({ x: 440, y: 312, text: `π_{θ}(y_{r} | x) = ${Pp.pr.map(v => v.toFixed(2)).join(' × ')} = ${Pp.pi_r.toFixed(4)}`, size: 18, color: COL.pol }));
    const rC = s.cell(hidden({ x: 790, y: 150, w: 140, h: 40, radius: 6, stroke: COL.r, text: `r(y_{c} | x) = ${fx(Pp.rc, 1)}`, textSize: 17, textColor: COL.r }));
    const rR = s.cell(hidden({ x: 790, y: 290, w: 140, h: 40, radius: 6, stroke: COL.r, text: `r(y_{r} | x) = ${fx(Pp.rr, 1)}`, textSize: 17, textColor: COL.r }));
    const pref = s.text(hidden({ x: 480, y: 430, text: `y_{c} ≻ y_{r}:   P(y_{c} ≻ y_{r} | x) = σ(${fx(Pp.rc, 1)} − (${fx(Pp.rr, 1)})) = σ(${(Pp.rc - Pp.rr).toFixed(1)}) = ${Pp.pref.toFixed(3)}`, size: 20, color: C.WHITE, align: 'center' }));
    const prefNote = s.text(hidden({ x: 480, y: 470, text: 'the Bradley–Terry model of Chapter 5', size: 14, font: 'sans', color: C.GREY_C, align: 'center' }));

    s.step('One <b>prompt</b> <i>x</i> (in A.1, <i>x</i> was any sequence; from here on it is the prompt) and two candidate <b>completions</b>, <span class="c-n"><i>y<sub>c</sub></i></span> and <span class="c-bad"><i>y<sub>r</sub></i></span>, written token by token.', t => {
      t.fadeIn([prompt, pLab, ycLab, yrLab, ...yc.map(k => k.c), ...yr.map(k => k.c)], { lag: 0.04 });
    });
    s.step(`The <b>policy</b> <i>π<sub>θ</sub></i>(<i>y</i> | <i>x</i>) is a completion’s probability, by eq. 167 the product of its token probabilities given the prompt. For the first completion: ${Pp.pc.map(v => v.toFixed(2)).join(' × ')} = ${Pp.pi_c.toFixed(2)}.`, t => {
      yc.forEach((k, i) => { t.fadeIn(k.p, { delay: 0.25 * i }); });
      t.then(0.2).fadeIn(piC);
    });
    s.step(`For the second completion of the same prompt, three tokens long: ${Pp.pr.map(v => v.toFixed(2)).join(' × ')} = ${Pp.pi_r.toFixed(4)}. The policy is a distribution over all possible completions; these are two of them.`, t => {
      yr.forEach((k, i) => { t.fadeIn(k.p, { delay: 0.25 * i }); });
      t.then(0.2).fadeIn(piR);
    });
    s.step(`A reward model scores each completion given the prompt, <i>r</i>(<i>y</i> | <i>x</i>): ${fx(Pp.rc, 1)} and ${fx(Pp.rr, 1)}. These two numbers are made up for the example.`, t => {
      t.fadeIn([rC, rR], { lag: 0.2 });
    });
    s.step(`A labeller prefers the first: it is the <span class="c-n">chosen</span> completion <i>y<sub>c</sub></i>, the other the <span class="c-bad">rejected</span> <i>y<sub>r</sub></i>, and the <b>preference relation</b> is <i>y<sub>c</sub></i> ≻ <i>y<sub>r</sub></i>. A reward model predicts its probability from the score difference: σ(${(Pp.rc - Pp.rr).toFixed(1)}) = ${Pp.pref.toFixed(3)}.`, t => {
      t.fadeIn([pref, prefNote]).indicate(pref, { scale: 1.05 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: V, Q, A on a two-token tree
  function sceneValues() {
    const T = D.tree; if (!T) throw new Error('no tree data');
    const VAR = { Q: COL.r, V: COL.V, A: COL.A, 'π': COL.pol, 'γ': COL.kl, r: COL.r, J: COL.r, G: COL.r };
    const s = new Scene('#s-values', { code: { title: 'Backing up values (pseudocode)', lang: 'py', vars: VAR, lines: [
      ['1', 'for s in reversed(states):'],
      ['2', '  for a in actions(s):'],
      ['3', '    Q[s,a] = r(s,a) + γ·V[next(s,a)]'],
      ['4', '  V[s] = Σ_a π(a|s)·Q[s,a]'],
      ['5', '  A[s,a] = Q[s,a] − V[s]'],
      ['6', 'J = Σ_τ P(τ|π)·G(τ)    # = V[s0]'],
    ] } });
    const g9 = T.by_gamma['0.9'], g1 = T.by_gamma['1.0'];
    const node = (x, y, w, text, col) => s.cell(hidden({ x, y, w, h: 44, radius: 8, text, font: 'sans', textSize: 16, stroke: col || C.GREY_B, textColor: col || C.WHITE }));
    const S0 = node(24, 248, 112, 'prompt  s_{0}');
    const kids = { Yes: node(270, 128, 96, '+ “Yes”'), No: node(270, 368, 96, '+ “No”') };
    const leafY = { 'Yes.': 50, ['Yes' + BANG]: 190, 'No.': 300, ['No' + BANG]: 440 };
    const leaves = {}, rew = {}, edges = [], plab = [];
    const edge = (x1, y1, x2, y2, p) => {
      edges.push(s.line(hidden({ x1, y1, x2, y2, color: C.GREY_C, width: 1.6 })));
      const t = s.text(hidden({ x: (x1 + x2) / 2 - (x1 < 200 ? 36 : 30), y: (y1 + y2) / 2, text: 'π = ' + p, size: 13.5, font: 'sans', color: COL.pol, align: 'center' }));
      plab.push(t); return t;
    };
    for (const a of ['Yes', 'No']) {
      edge(136, 270, 270, leafY[a + '.'] === 50 ? 150 : 390, T.pi0[a]);
      for (const b of ['.', '!']) {
        const k = a + b, y = leafY[k];
        leaves[k] = node(486, y, 84, `+ “${b}”`);
        edge(366, a === 'Yes' ? 150 : 390, 486, y + 22, T.pi1[a][b]);
        rew[k] = s.text(hidden({ x: 582, y: y + 22, text: `r = ${fx(T.reward[k], 1)}`, size: 15, font: 'sans', color: COL.r }));
      }
    }
    const vLab = { Yes: s.text(hidden({ x: 318, y: 192, text: '', size: 14.5, font: 'sans', color: COL.V, align: 'center' })),
      No: s.text(hidden({ x: 318, y: 432, text: '', size: 14.5, font: 'sans', color: COL.V, align: 'center' })) };
    const v0 = s.text(hidden({ x: 80, y: 312, text: '', size: 14.5, font: 'sans', color: COL.V, align: 'center' }));
    const qLab = { Yes: s.text(hidden({ x: 318, y: 92, text: '', size: 14.5, font: 'sans', color: COL.r, align: 'center' })),
      No: s.text(hidden({ x: 318, y: 456, text: '', size: 14.5, font: 'sans', color: COL.r, align: 'center' })) };
    const aLab = { Yes: s.text(hidden({ x: 318, y: 112, text: '', size: 14.5, font: 'sans', color: COL.A, align: 'center' })),
      No: s.text(hidden({ x: 318, y: 478, text: '', size: 14.5, font: 'sans', color: COL.A, align: 'center' })) };
    const gam = s.text(hidden({ x: 24, y: 30, text: 'γ = 0.9', size: 18, color: COL.kl }));
    const tcol = [668, 760, 850];
    const tab = range(4).map(i => tcol.map((x, j) => s.text(hidden({ x, y: 124 + i * 30, text: '', size: 14.5, font: 'sans', color: [C.GREY_A, COL.pol, COL.r][j] }))));
    const tabHead = ['τ', 'P(τ | π)', 'G(τ)'].map((h, j) => s.text(hidden({ x: tcol[j], y: 92, text: h, size: 14.5, font: j ? 'math' : 'math', color: C.GREY_B })));
    const setRow = (t, i, x) => { t.set(tab[i][0], { text: `${x.a0}${x.a1}` }).set(tab[i][1], { text: x.P.toFixed(2) }).set(tab[i][2], { text: fx(x.G, 2) }); };
    const jLine = s.text(hidden({ x: 660, y: 290, text: '', size: 15, font: 'sans', color: COL.r }));
    const rl = s.text(hidden({ x: 660, y: 350, text: '', size: 14, font: 'sans', color: C.GREY_A }));
    const rl2 = s.text(hidden({ x: 660, y: 376, text: '', size: 14, font: 'sans', color: C.GREY_A }));
    const b = (a, x) => T.pi1[a][x];

    s.step('A prompt <i>s</i><sub>0</sub> and two tokens to generate. Each state is the text so far, each action a token. The <span class="c-q">policy</span> is on the edges; a <span class="c-r">reward</span> arrives with the last token. The first token earns 0.',
      { hl: [], tok: [], watch: { 'γ': '0.9' } }, t => {
        t.fadeIn([S0, gam]).fadeIn([edges, plab], { lag: 0.03 }).fadeIn([kids.Yes, kids.No, Object.values(leaves), Object.values(rew)], { lag: 0.03 });
      });
    s.step(`Start at the leaves. After “Yes”, the value is the policy-weighted reward of the last token: V = ${b('Yes', '.')} × ${fx(T.reward['Yes.'], 1)} + ${b('Yes', '!')} × ${fx(T.reward['Yes' + BANG], 1)} = ${f2(g9.V1.Yes)}. After “No”: ${b('No', '.')} × ${fx(T.reward['No.'], 1)} + ${b('No', '!')} × (${fx(T.reward['No' + BANG], 1)}) = ${f2(g9.V1.No)}.`,
      { hl: ['3', '4'], tok: ['V', 'π', 'Q', 'r'], watch: { 'γ': '0.9' } }, t => {
        t.trace(`${s.v('V', 'V(Yes)')} = ${s.v('π', b('Yes', '.'))}·${s.v('r', fx(T.reward['Yes.'], 1))} + ${s.v('π', b('Yes', '!'))}·${s.v('r', fx(T.reward['Yes' + BANG], 1))} = ${s.v('V', f2(g9.V1.Yes))}`);
        t.set(vLab.Yes, { text: 'V = ' + f2(g9.V1.Yes) }).fadeIn(vLab.Yes).mark(0.3);
        t.set(vLab.No, { text: 'V = ' + f2(g9.V1.No) }).fadeIn(vLab.No);
      });
    s.step(`One level up. Choosing “Yes” earns 0 now and then the value of the state it leads to, discounted once: Q(s<sub>0</sub>, Yes) = 0 + 0.9 × ${f2(g9.V1.Yes)} = ${f3(g9.Q0.Yes)}. For “No”: 0.9 × (${f2(g9.V1.No)}) = ${f3(g9.Q0.No)}.`,
      { hl: ['3'], tok: ['Q', 'γ', 'V'], watch: { 'γ': '0.9' } }, t => {
        t.trace(`${s.v('Q', 'Q(s0,Yes)')} = 0 + ${s.v('γ', '0.9')}·${s.v('V', f2(g9.V1.Yes))} = ${s.v('Q', f3(g9.Q0.Yes))}`);
        t.set(qLab.Yes, { text: 'Q = ' + f3(g9.Q0.Yes) }).set(qLab.No, { text: 'Q = ' + f3(g9.Q0.No) }).fadeIn([qLab.Yes, qLab.No], { lag: 0.3 });
      });
    s.step(`The value of the prompt is the policy’s average over its first token: V(s<sub>0</sub>) = ${T.pi0.Yes} × ${f3(g9.Q0.Yes)} + ${T.pi0.No} × (${f3(g9.Q0.No)}) = ${g9.V0.toFixed(4)}.`,
      { hl: ['4'], tok: ['V', 'π', 'Q'], watch: { 'γ': '0.9', V: g9.V0.toFixed(4) } }, t => {
        t.trace(`${s.v('V', 'V(s0)')} = ${s.v('π', T.pi0.Yes)}·${s.v('Q', f3(g9.Q0.Yes))} + ${s.v('π', T.pi0.No)}·${s.v('Q', f3(g9.Q0.No))} = ${s.v('V', g9.V0.toFixed(4))}`);
        t.set(v0, { text: 'V = ' + g9.V0.toFixed(4) }).fadeIn(v0).indicate(S0);
      });
    s.step(`The advantage of each first token is its Q minus that average: A(s<sub>0</sub>, Yes) = ${sgn(g9.A0.Yes, 3)}, A(s<sub>0</sub>, No) = ${sgn(g9.A0.No, 3)}. Weighted by the policy they cancel: ${T.pi0.Yes} × ${g9.A0.Yes.toFixed(4)} − ${T.pi0.No} × ${Math.abs(g9.A0.No).toFixed(4)} = 0. A policy gradient raises what has positive advantage.`,
      { hl: ['5'], tok: ['A', 'Q', 'V'], watch: { 'γ': '0.9', V: g9.V0.toFixed(4) } }, t => {
        t.trace(`${s.v('A', 'A(s0,Yes)')} = ${s.v('Q', f3(g9.Q0.Yes))} − ${s.v('V', g9.V0.toFixed(4))} = ${s.v('A', sgn(g9.A0.Yes, 4))}`);
        t.set(aLab.Yes, { text: 'A = ' + sgn(g9.A0.Yes, 3) }).set(aLab.No, { text: 'A = ' + sgn(g9.A0.No, 3) }).fadeIn([aLab.Yes, aLab.No], { lag: 0.3 });
      });
    const tr9 = g9.trajs;
    s.step(`Second route: list the four trajectories. Each has probability p(s<sub>0</sub>) × π × p × π × p, with every transition p = 1 because the next state is just the text so far. Weighting each discounted return by its probability gives J = ${tr9.map(x => x.P.toFixed(2) + '×' + fx(x.G, 2)).join(' + ').replace(/\+ (\d\.\d\d)×−/g, '− $1×')} = ${g9.V0.toFixed(4)}, the same as V(s<sub>0</sub>).`,
      { hl: ['6'], tok: ['J', 'π', 'G'], watch: { 'γ': '0.9', V: g9.V0.toFixed(4), J: g9.V0.toFixed(4) } }, t => {
        t.trace(`${s.v('J', 'J')} = ${tr9.map(x => `${s.v('π', x.P.toFixed(2))}·${s.v('G', fx(x.G, 2))}`).join(' + ')}<br>&nbsp;&nbsp;= ${s.v('J', g9.V0.toFixed(4))}`);
        t.fadeIn(tabHead);
        tr9.forEach((x, i) => { setRow(t, i, x); t.fadeIn(tab[i], { delay: 0.2 * i }); });
        t.then(0.2).set(jLine, { text: `J = Σ P(τ|π) G(τ) = ${g9.V0.toFixed(4)}` }).fadeIn(jLine);
      });
    s.step(`RLHF sets γ = 1. Now V(s<sub>0</sub>) = ${g1.V0.toFixed(4)}, Q = ${f2(g1.Q0.Yes)} and ${f2(g1.Q0.No)}, A = ${sgn(g1.A0.Yes, 3)} and ${sgn(g1.A0.No, 3)}. And since every transition has probability 1, P(τ | π) is π(“Yes.” | prompt): the trajectory distribution of A.4 is the completion probability of A.3.`,
      { hl: ['3', '4', '5'], tok: ['γ', 'V', 'Q', 'A'], watch: { 'γ': '1', V: g1.V0.toFixed(4), J: g1.V0.toFixed(4) } }, t => {
        t.trace('');
        t.to(gam, { opacity: 0 }, { dur: 0.2 }).then().set(gam, { text: 'γ = 1' }).fadeIn(gam, { dur: 0.3 });
        t.set(qLab.Yes, { text: 'Q = ' + f3(g1.Q0.Yes) }).set(qLab.No, { text: 'Q = ' + f3(g1.Q0.No) });
        t.set(aLab.Yes, { text: 'A = ' + sgn(g1.A0.Yes, 3) }).set(aLab.No, { text: 'A = ' + sgn(g1.A0.No, 3) });
        t.set(v0, { text: 'V = ' + g1.V0.toFixed(4) });
        g1.trajs.forEach((x, i) => setRow(t, i, x));
        t.set(jLine, { text: `J = Σ P(τ|π) G(τ) = ${g1.V0.toFixed(4)}` });
        t.indicate([v0, jLine]);
        t.set(rl, { text: 'P(“Yes.”) = 0.7 × 0.8 = 0.56' }).set(rl2, { text: '= π(“Yes.” | prompt)' }).fadeIn([rl, rl2], { lag: 0.3 });
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: on-policy and off-policy data
  function sceneOnPolicy() {
    const s = new Scene('#s-onpolicy', { height: 520 });
    const names = [['base', C.GREY_B], ['SFT = π_{ref}', COL.ref], ['π_{θ}, step k−2', COL.pol], ['step k−1', COL.pol], ['step k (now)', COL.pol], ['another model', C.GREY_B]];
    const X = i => 14 + i * 158, W = 144;
    const ck = names.map(([n, c], i) => s.cell(hidden({ x: X(i), y: 70, w: W, h: 50, radius: 8, text: n, font: 'sans', textSize: 16, stroke: c, textColor: c })));
    const arr = range(4).map(i => s.arrow(hidden({ x1: X(i) + W + 2, y1: 95, x2: X(i + 1) - 2, y2: 95, color: C.GREY_C, width: 1.5, headSize: 7 })));
    const tline = s.text(hidden({ x: 14, y: 36, text: 'checkpoints of one training run →', size: 15, font: 'sans', color: C.GREY_B }));
    const train = s.cell(hidden({ x: 330, y: 440, w: 300, h: 50, radius: 8, stroke: COL.now, text: 'gradient step k', font: 'sans', textSize: 17, textColor: COL.now }));
    const src = [4, 2, 1, 5];
    const lab = [['on-policy', 'the RL sense'], ['a few steps stale', 'asynchronous RL'], ['on-policy in the', 'preference-tuning sense'], ['off-policy', 'anyone else’s text']];
    const cols = [COL.yc, COL.samp, COL.ref, COL.yr];
    const data = src.map((i, k) => s.cell(hidden({ x: X(i) + 12, y: 210, w: W - 24, h: 44, radius: 6, stroke: COL.samp, text: 'completions', font: 'sans', textSize: 14, textColor: COL.samp, fill: COL.samp, fillOpacity: 0.08 })));
    const down = src.map(i => s.arrow(hidden({ x1: X(i) + W / 2, y1: 122, x2: X(i) + W / 2, y2: 206, color: COL.samp, width: 1.6, headSize: 7 })));
    const l1 = src.map((i, k) => s.text(hidden({ x: X(i) + W / 2, y: 278, text: lab[k][0], size: 14.5, font: 'sans', color: cols[k], align: 'center' })));
    const l2 = src.map((i, k) => s.text(hidden({ x: X(i) + W / 2, y: 300, text: lab[k][1], size: 13, font: 'sans', color: C.GREY_B, align: 'center' })));
    const toTrain = src.map(i => s.arrow(hidden({ x1: X(i) + W / 2, y1: 314, x2: 480 + (X(i) + W / 2 - 480) * 0.25, y2: 436, color: C.GREY_C, width: 1.4, headSize: 7 })));
    const show = (t, k) => t.fadeIn([down[k], data[k]], { lag: 0.15 }).then(0.1).fadeIn([l1[k], l2[k], toTrain[k]]);

    s.step('One training run, left to right: a base model, its instruction-tuned (SFT) checkpoint, which preference tuning keeps frozen as the reference <span class="c-t"><i>π</i><sub>ref</sub></span>, and the <span class="c-q">policy</span> after each gradient step. On the right, some other model.', t => {
      t.fadeIn(tline).fadeIn(ck, { lag: 0.08 }).fadeIn(arr, { lag: 0.05 }).fadeIn(train);
    });
    s.step('The RL definition: data is <b>on-policy</b> when the current policy generated it, here completions sampled from the step-<i>k</i> weights and used for step <i>k</i>. Policy-gradient theory assumes this.', t => { show(t, 0); t.indicate(ck[4]); });
    s.step('In practice, generation runs while training runs, so step <i>k</i> often learns from text sampled by step <i>k</i> − 1 or <i>k</i> − 2. The ratio <i>π<sub>θ</sub></i>/<i>π<sub>θ</sub></i><sub>old</sub> of Chapter 6 corrects for the gap.', t => { show(t, 1); });
    s.step('The preference-tuning literature stretches the word: completions from the model as it was before preference tuning began, the SFT checkpoint, are also called on-policy. A DPO dataset built from SFT samples is “on-policy” in this sense.', t => { show(t, 2); t.indicate(ck[1]); });
    s.step('Text written by any other model is <b>off-policy</b>. Most preference datasets of the DPO era were of this kind (Chapter 8 compares them).', t => { show(t, 3); t.indicate(ck[5]); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: knowledge distillation at one position
  function sceneKd() {
    const K = D.kd; if (!K) throw new Error('no kd data');
    const VAR = { logp_s: COL.pol, p_s: COL.pol, p_t: COL.ref, label: C.YELLOW_D, grad: C.ORANGE };
    const s = new Scene('#s-kd', { code: { title: 'Eq. 172 at one position', lang: 'py', vars: VAR, lines: [
      ['1', 'logp_s = student_logits.log_softmax(-1)'],
      ['2', 'p_t = teacher_logits.softmax(-1)'],
      ['3', 'nll = -logp_s[label]'],
      ['4', 'kd = -(p_t * logp_s).sum()'],
      ['5', 'grad = p_s - p_t    # d kd / d logits'],
    ] } });
    const V = K.vocab, n = V.length, cx = i => 110 + i * 112, y0 = 316, unit = 300;
    const sb = range(n).map(i => bar(s, { x: cx(i) - 40, y0, w: 36, unit, v: K.ps[i], color: COL.pol, label: v => v.toFixed(2), size: 13 }));
    const tb = range(n).map(i => bar(s, { x: cx(i) + 4, y0, w: 36, unit, v: K.pt[i], color: COL.ref, label: v => v.toFixed(2), size: 13 }));
    const axis = s.line(hidden({ x1: 50, x2: 660, y1: y0, y2: y0, color: C.GREY_C, width: 1.2 }));
    const wl = V.map((w, i) => s.cell(hidden({ x: cx(i) - 44, y: y0 + 8, w: 88, h: 30, radius: 5, text: w, font: 'sans', textSize: 15, stroke: i === K.label ? C.YELLOW_D : C.GREY_D, textColor: i === K.label ? C.YELLOW_D : C.GREY_A })));
    const ctx = s.text(hidden({ x: 50, y: 30, text: `context: “${K.context} …”     data’s next token: “${V[K.label]}”`, size: 16, font: 'sans', color: C.GREY_A }));
    const leg = [s.text(hidden({ x: 50, y: 62, text: 'student P_{θ}', size: 16, font: 'sans', color: COL.pol })), s.text(hidden({ x: 190, y: 62, text: 'teacher P_{φ}', size: 16, font: 'sans', color: COL.ref }))];
    const L = [400, 432, 464, 496].map(y => s.text(hidden({ x: 50, y, text: '', size: 15.5, font: 'sans', color: C.GREY_A })));
    const gRow = (y, lab, vals, col) => [s.text(hidden({ x: 50, y, text: lab, size: 13, font: 'sans', color: col }))].concat(vals.map((v, i) => s.text(hidden({ x: cx(i), y, text: fx(v, 2), size: 14, font: 'sans', color: col, align: 'center' }))));
    const terms = range(n).map(i => K.pt[i] * -Math.log(K.ps[i]));

    s.step(`One position of one training text: after “${K.context}”, the data’s next token is “${V[K.label]}”. The <span class="c-q">student</span> gives it ${K.ps[K.label].toFixed(3)}, so the ordinary loss of eq. 168 here is −log ${K.ps[K.label].toFixed(3)} = ${K.nll.toFixed(3)}. Only the data’s one token counts.`,
      { hl: ['1', '3'], tok: ['logp_s', 'label'] }, t => {
        t.fadeIn([ctx, leg[0], axis, wl]).fadeIn(sb, { lag: 0.05 });
        t.then(0.2).set(L[0], { text: `NLL = −log P_{θ}(${V[K.label]}) = ${K.nll.toFixed(4)}`, color: COL.pol }).fadeIn(L[0]);
      });
    s.step(`A <span class="c-t">teacher</span> has its own distribution at the same position: ${V.map((w, i) => `${w} ${K.pt[i].toFixed(2)}`).join(', ')}. It is sure of “${V[0]}” and thinks “${V[1]}” and “${V[3]}” were possible.`,
      { hl: ['2'], tok: ['p_t'] }, t => { t.fadeIn(leg[1]).fadeIn(tb, { lag: 0.05 }); });
    s.step(`Eq. 172 uses all of it: every token’s −log <i>P<sub>θ</sub></i>, weighted by the teacher’s probability. ${range(n).map(i => terms[i].toFixed(3)).join(' + ')} = ${K.kd.toFixed(4)}. With a one-hot teacher this would be the NLL again.`,
      { hl: ['4'], tok: ['p_t', 'logp_s'] }, t => {
        t.trace(`kd = ${range(n).map(i => s.v('p_t', terms[i].toFixed(3))).join(' + ')}<br>&nbsp;&nbsp;&nbsp;= ${K.kd.toFixed(4)}`);
        t.set(L[1], { text: `KD = −Σ P_{φ} log P_{θ} = ${range(n).map(i => terms[i].toFixed(3)).join(' + ')} = ${K.kd.toFixed(4)}`, color: C.WHITE }).fadeIn(L[1]);
      });
    s.step(`A cross-entropy splits in two: the teacher’s entropy, ${K.H.toFixed(4)}, which no student can change, plus KL(<i>P<sub>φ</sub></i> ‖ <i>P<sub>θ</sub></i>) = ${K.KL.toFixed(4)}. Minimising eq. 172 is minimising this forward KL, from teacher to student.`,
      { hl: ['4'], tok: ['p_t', 'logp_s'] }, t => {
        t.set(L[2], { text: `= H(P_{φ}) ${K.H.toFixed(4)}  +  KL(P_{φ} ‖ P_{θ}) ${K.KL.toFixed(4)}`, color: COL.kl }).fadeIn(L[2]);
      });
    const gl = K.g_nll, gk = K.g_kd;
    s.step(`The gradient with respect to the student’s logits is <i>p</i><sub>student</sub> − target. For the NLL the target is one-hot, so every other token is pushed down; for KD it is the teacher, so “${V[3]}” (${fx(gk[3], 4)}) is left almost where it is and “${V[1]}” is pushed down less than by the NLL (${fx(gk[1], 2)} against ${fx(gl[1], 2)}). That is the extra information the soft target carries.`,
      { hl: ['5'], tok: ['grad', 'p_s', 'p_t'] }, t => {
        const r1 = gRow(436, 'NLL', gl, COL.pol), r2 = gRow(468, 'KD', gk, COL.ref);
        t.to([L[0], L[1], L[2]], { opacity: 0 }, { dur: 0.3 }).then();
        t.set(L[0], { text: 'gradient on the student’s logits, p_{student} − target (descent moves each the other way):', color: C.GREY_B }).fadeIn(L[0]);
        t.fadeIn(r1, { lag: 0.04 }).then(0.1).fadeIn(r2, { lag: 0.04 });
      });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[appA]', fn.name, e); } };
  [sceneFactor, sceneNll, sceneHeads, sceneKl, scenePair, sceneValues, sceneOnPolicy, sceneKd].forEach(run);
})();
