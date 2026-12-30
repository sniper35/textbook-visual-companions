/* Lambert, RLHF, Chapter 16 (Evaluation) — scenes. Interactive and measured figures are in ch16-widgets.js.
 * Measured numbers come from window.CH16 (assets/ch16-data.js, written by checks/ch16_build_data.py). */
(function () {
  'use strict';
  const { Scene, C, drawRich, rng } = Companion;
  const D = window.CH16 || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.0004 ? '−' : '') + Math.abs(v).toFixed(3);
  const pc = (v, d = 1) => (100 * v).toFixed(d) + '%';
  const pts = (v, d = 1) => (100 * v).toFixed(d);

  // The colour key of the whole companion.
  const COL = { model: C.BLUE, fixed: C.TEAL, score: C.GOLD, ok: C.GREEN, bad: C.RED, samp: C.PINK, bar: C.PURPLE_A, cur: C.YELLOW,
    grey: C.GREY_C, dim: C.GREY_D, text: C.GREY_A };
  const box = (s, p, col) => s.cell(hidden(Object.assign({ radius: 8, font: 'sans', textSize: 16, stroke: col, textColor: col, lineWidth: 2 }, p)));
  const label = (s, p) => s.text(hidden(Object.assign({ size: 15, font: 'sans', color: COL.text }, p)));
  const arrow = (s, p) => s.arrow(hidden(Object.assign({ color: C.GREY_B, width: 2, headSize: 10 }, p)));
  const dot = (s, p) => s.custom((ctx, q) => { ctx.fillStyle = q.color; ctx.beginPath(); ctx.arc(q.x, q.y, q.r, 0, 2 * Math.PI); ctx.fill();
    if (q.ring > 0) { ctx.strokeStyle = C.YELLOW; ctx.lineWidth = 2.5; ctx.globalAlpha *= q.ring; ctx.beginPath(); ctx.arc(q.x, q.y, q.r + 4, 0, 2 * Math.PI); ctx.stroke(); } },
  Object.assign({ x: 0, y: 0, r: 5, ring: 0, opacity: 0, color: COL.samp }, p));
  const show = s => s.replace(/\n/g, '⏎');                                   // newlines shown on one line
  const clip = (s, n) => (s.length > n ? s.slice(0, n - 1) + '…' : s);

  // ------------------------------------------------------------------ scene 1: three eras
  function sceneEras() {
    const s = new Scene('#s-eras');
    const eras = [
      { name: 'Early chat', when: '2023', x: 30, chips: ['MT-Bench', 'AlpacaEval', 'Arena-Hard'], grader: 'graded by an LLM judge (GPT-4)', col: C.MAROON_A },
      { name: 'Multi-skill', when: '2024', x: 340, chips: ['MMLU', 'PopQA', 'TruthfulQA', 'BBH', 'DROP', 'MATH', 'GSM8K', 'HumanEval(+)', 'IFEval', 'Safety'], grader: 'exact match, log-likelihood, unit tests', col: C.BLUE },
      { name: 'Reasoning & tools', when: '2025 →', x: 650, chips: ['GPQA Diamond', 'HLE', 'SWE-Bench+', 'LiveCodeBench', 'AIME'], grader: 'long CoT at T > 0, verifiers, sandboxes', col: C.GOLD },
    ];
    const W = 280;
    const axis = s.line(hidden({ x1: 30, x2: 930, y1: 92, y2: 92, color: C.GREY_C, width: 2, head: true }));
    const heads = eras.map(e => box(s, { x: e.x, y: 28, w: W, h: 46, text: `${e.name} · ${e.when}`, textSize: 18, bold: true }, e.col));
    const chips = eras.map(e => e.chips.map((c, i) => box(s, { x: e.x + (i % 2) * (W / 2 + 4), y: 116 + Math.floor(i / 2) * 44, w: W / 2 - 4, h: 36, text: c, textSize: 15, lineWidth: 1.5 }, C.GREY_A)));
    const graders = eras.map(e => label(s, { x: e.x + W / 2, y: 366, text: e.grader, size: 15, color: e.col, align: 'center' }));
    const tags = [label(s, { x: 480, y: 410, text: 'who measures, besides the labs:', size: 15, color: C.GREY_C, align: 'center' })];
    const who = ['Scale SEAL (private sets)', 'Arena (community votes)', 'Artificial Analysis', 'Epoch AI'].map((t, i) => box(s, { x: 40 + i * 225, y: 432, w: 205, h: 38, text: t, textSize: 15 }, COL.fixed));
    const foot = label(s, { x: 480, y: 506, text: 'what is measured follows what is being trained', size: 18, color: COL.cur, align: 'center' });

    s.step('The book splits the short history of post-training evaluation into three eras. <b>Early chat:</b> RLHF and preference tuning aimed at chat, so the benchmarks measured chat quality against strong models such as GPT-4, using <b>LLM-as-a-judge</b> (Chapter 12).', t => {
      t.fadeIn([axis, heads], { lag: 0.08 }).then(0.1).fadeIn(chips[0], { lag: 0.1 }).then(0.15).fadeIn(graders[0]);
    });
    s.step('<b>Multi-skill.</b> RLHF turned out to improve much more than chat. The Tülu evaluation suite spans knowledge, reasoning, maths, code, instruction following and safety, mostly scored automatically.', t => {
      t.fadeIn(chips[1], { lag: 0.06 }).then(0.2).fadeIn(graders[1]);
    });
    s.step('<b>Reasoning and tools.</b> Today’s targets are hard knowledge questions, real software engineering, and competition maths. Models think for thousands of tokens and act in sandboxes before they are graded.', t => {
      t.fadeIn(chips[2], { lag: 0.1 }).then(0.2).fadeIn(graders[2]);
    });
    s.step('Measuring became an industry with several stakeholders: private leaderboards, community voting, and third-party evaluators. The book’s thread through all of it: what is measured follows what is being trained.', t => {
      t.fadeIn(tags).fadeIn(who, { lag: 0.1 }).then(0.2).fadeIn(foot);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: the book's few-shot prompt, two ways to read it
  function sceneFewshot() {
    const s = new Scene('#s-fewshot');
    const Q = D.ex && D.ex.qwen_base; if (!Q) throw new Error('no CH16.ex');
    const pr = Q.letters_book.p;
    const L = 'ABCD';
    const blocks = [
      { t: ['Below are examples of MMLU-style questions and answers:'], col: C.GREY_B },
      { t: ['### Example 1', 'Q: A right triangle has legs of lengths 3 and 4. …', '(A) 5  (B) 6  (C) 7  (D) 8', 'Correct Answer: (A)'], col: C.GREY_A },
      { t: ['### Example 2', 'Q: … the chemical symbol for Sodium?', '(A) Na  (B) S  (C) N  (D) Ca', 'Correct Answer: (A)'], col: C.GREY_A },
      { t: ['### Now answer the new question in the same style:', 'Q: Which theorem states that if f is continuous on [a,b] …', '(A) The Mean Value Theorem  (B) … Intermediate …', '(C) The Extreme Value Theorem  (D) Rolle’s Theorem'], col: C.GREY_A },
      { t: ['Correct Answer:'], col: COL.cur },
    ];
    let y = 22;
    const lines = [], frames = [];
    blocks.forEach((b, bi) => {
      const h = b.t.length * 22 + 10;
      frames.push(s.cell(hidden({ x: 14, y, w: 500, h, radius: 6, stroke: bi === 4 ? COL.cur : C.GREY_D, lineWidth: 1.5 })));
      b.t.forEach((txt, i) => lines.push(s.text(hidden({ x: 24, y: y + 16 + i * 22, text: txt, size: 13.5, font: 'mono', color: b.col, _b: bi }))));
      y += h + 8;
    });
    const ansA = lines.filter(l => /Correct Answer: \(A\)/.test(l.p0.text));
    const model = box(s, { x: 560, y: 22, w: 380, h: 50, text: 'Qwen3-0.6B-Base reads the prompt', textSize: 17 }, COL.model);
    // path 1: log-likelihood bars
    const p1 = label(s, { x: 560, y: 102, text: '1 · log-likelihood: P(next is “ (A)”), “ (B)”, …', size: 15, color: COL.model });
    const bx = 610, bw = 260;
    const bars = L.split('').map((c, i) => s.custom((ctx, q) => {
      const yy = 128 + i * 38;
      drawRich(ctx, `(${c})`, bx - 12, yy + 13, { size: 16, font: 'mono', color: C.GREY_A, align: 'right' });
      ctx.fillStyle = q.color; ctx.globalAlpha *= 0.8; ctx.fillRect(bx, yy, Math.max(1.5, bw * q.v), 26); ctx.globalAlpha /= 0.8;
      drawRich(ctx, q.v.toFixed(3), bx + Math.max(1.5, bw * q.v) + 8, yy + 13, { size: 15, font: 'sans', color: q.color });
    }, { v: 0, opacity: 0, color: COL.model }));
    const pick1 = label(s, { x: 750, y: 292, text: 'highest: (C) · right', size: 16, color: COL.ok, align: 'center' });
    // path 2: generation
    const p2 = label(s, { x: 560, y: 340, text: '2 · exact match: generate, then read the reply', size: 15, color: COL.samp });
    const reply = box(s, { x: 560, y: 360, w: 380, h: 44, text: '“ (C)⏎⏎### Example 3⏎Q: …”', font: 'mono', textSize: 15, lineWidth: 1.5 }, COL.samp);
    const rule = label(s, { x: 560, y: 432, text: 'scorer: the reply must start with (X)  →  C', size: 15, color: C.GREY_A });
    const pick2 = label(s, { x: 750, y: 466, text: 'C = answer key · right', size: 16, color: COL.ok, align: 'center' });
    const foot = label(s, { x: 480, y: 516, text: '', size: 16, color: COL.cur, align: 'center' });

    s.step('The book’s MMLU-style prompt (p. 195), slightly shortened here: a header, two solved examples, the new question, and an unfinished line “Correct Answer:”. A base model has never been told to answer questions; it just continues text.', t => {
      t.fadeIn(frames, { lag: 0.05 }).fadeIn(lines, { lag: 0.03 });
    });
    s.step('The examples teach the <b>format</b>, not the facts: after “Correct Answer:” comes a letter in parentheses. Notice that both of the book’s examples answer (A); a note further down measures whether that matters.', t => {
      t.indicate(ansA, { color: COL.cur });
    });
    s.step(`<b>Way 1, log-likelihood.</b> Ask the model how likely each of the four continuations “ (A)” … “ (D)” is. Nothing is generated. Normalised over the four, Qwen3-0.6B-Base gives (C) ${pr[2].toFixed(3)}, and (C), the Extreme Value Theorem, is right.`, t => {
      t.fadeIn([model, p1]).then(0.1).fadeIn(bars, { lag: 0.05 });
      bars.forEach((b, i) => t.to(b, { v: pr[i] }, { dur: 0.9 }));
      t.then(0.2).fadeIn(pick1);
    });
    s.step('<b>Way 2, exact match.</b> Let the model write, then read the reply. A base model does not stop after the letter: it carries on and writes the next example itself. The scorer has to know where the answer is.', t => {
      t.fadeIn(p2).fadeIn(reply).then(0.3).fadeIn(rule).then(0.2).fadeIn(pick2);
    });
    s.step('Both say (C) here. They measure different things: log-likelihood never looks at the text the model would write, and exact match never looks at the probabilities. Pretraining evaluation mostly uses the first; post-training mostly the second.', t => {
      t.set(foot, { text: 'same question, same model, two instruments' }).fadeIn(foot).indicate([pick1, pick2], { color: COL.cur });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: log-likelihood scoring, token by token, with the code
  function sceneLoglik() {
    const VAR = { ctx: C.GREY_B, conts: COL.fixed, ids: C.GREY_A, keep: COL.bar, logits: COL.model, logp: COL.model, score: COL.score, answer: COL.ok };
    const s = new Scene('#s-loglik', { code: { title: 'continuation_logprobs, then pick', lang: 'py', vars: VAR, lines: [
      ['1', 'ctx = tok(context)            # Lc ids'],
      ['2', 'conts = [tok(" (A)"), …, tok(" (D)")]'],
      ['3', 'ids = [ctx + c + pad for c in conts]'],
      ['4', 'keep = L - Lc + 1'],
      ['5', 'logits = model(ids, keep)     # (4, keep, V)'],
      ['6', 'logp = log_softmax(logits)'],
      ['7', 'score[i] = sum_j logp[i, j, conts[i][j]]'],
      ['8', 'answer = argmax(score)'],
    ] } });
    const Q = D.ex && D.ex.qwen_base; if (!Q) throw new Error('no CH16.ex');
    const T = Q.per_token, Lc = Q.ctx_tokens, tail = Q.ctx_tail.slice(-3);
    const sums = T.map(r => r.reduce((a, x) => a + x[1], 0));
    const best = sums.indexOf(Math.max(...sums)), m = Math.max(...sums), Z = sums.reduce((a, v) => a + Math.exp(v - m), 0);
    const probs = sums.map(v => Math.exp(v - m) / Z);
    const tokTxt = t => JSON.stringify(t).slice(1, -1).replace(/\\n/g, '⏎');
    const X0 = 18, cw = [78, 92, 82, 58], gap = 4;                         // ellipsis + three context tokens
    const ctxX = range(4).map(i => X0 + cw.slice(0, i).reduce((a, v) => a + v + gap, 0));
    const cx0 = ctxX[3] + cw[3] + 14, ccw = 58;
    const rowY = i => 70 + i * 92;
    const ctxCells = range(4).map(r => range(4).map(i => s.cell(hidden({ x: ctxX[i], y: rowY(r), w: cw[i], h: 36, radius: 5, font: 'mono', textSize: 14,
      text: i === 0 ? `…${Lc - 3}` : tokTxt(tail[i - 1]), stroke: C.GREY_D, textColor: C.GREY_B, lineWidth: 1.5 }))));
    const contCells = range(4).map(r => range(3).map(j => s.cell(hidden({ x: cx0 + j * (ccw + gap), y: rowY(r), w: ccw, h: 36, radius: 5, font: 'mono', textSize: 15,
      text: tokTxt(T[r][j][0]), stroke: COL.fixed, textColor: COL.fixed, lineWidth: 2 }))));
    const lpTxt = range(4).map(r => range(3).map(j => label(s, { x: cx0 + j * (ccw + gap) + ccw / 2, y: rowY(r) + 54, text: f3(T[r][j][1]), size: 15, color: COL.model, align: 'center' })));
    const sumTxt = range(4).map(r => label(s, { x: cx0 + 3 * (ccw + gap) + 18, y: rowY(r) + 18, text: '= ' + f2(sums[r]), size: 17, color: COL.score }));
    const prTxt = range(4).map(r => label(s, { x: cx0 + 3 * (ccw + gap) + 18, y: rowY(r) + 48, text: 'p = ' + probs[r].toFixed(3), size: 14, color: C.GREY_B }));
    const lenTxt = label(s, { x: 18, y: 446, text: `every row: ${Lc} context tokens + 3 continuation tokens = ${Lc + 3}; no padding needed`, size: 14, color: C.GREY_B });
    // the kept positions: the last context token and the first two continuation tokens predict the three continuation tokens
    const keepX1 = ctxX[3] - 4, keepX2 = cx0 + 3 * (ccw + gap) - gap + 4;
    const keepBox = s.custom((ctx, q) => {
      ctx.strokeStyle = COL.bar; ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.strokeRect(keepX1, 50, keepX2 - keepX1, rowY(3) + 70 - 50); ctx.setLineDash([]);
      drawRich(ctx, 'keep = 4 positions', keepX1, 34, { size: 14, font: 'sans', color: COL.bar });
    }, { opacity: 0 });
    const shift = range(3).map(j => s.custom((ctx) => {
      const xa = (j === 0 ? ctxX[3] + cw[3] / 2 : cx0 + (j - 1) * (ccw + gap) + ccw / 2), xb = cx0 + j * (ccw + gap) + ccw / 2, y0 = rowY(0) - 4;
      ctx.strokeStyle = COL.model; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(xa, y0); ctx.quadraticCurveTo((xa + xb) / 2, y0 - 22, xb - 4, y0 - 2); ctx.stroke();
      Companion.arrowTo(ctx, xb - 10, y0 - 6, xb - 2, y0 - 1, COL.model, 2, 7);
    }, { opacity: 0 }));
    const shiftLab = label(s, { x: 600, y: 30, text: 'logits at t predict token t + 1', size: 14, color: COL.model });
    const share = s.cell(hidden({ x: cx0 - 3, y: rowY(0) - 3, w: ccw + 6, h: 3 * 92 + 42, radius: 6, stroke: COL.cur, lineWidth: 2 }));
    const shareLab = label(s, { x: 18, y: 476, text: '', size: 15, color: COL.cur });
    const win = s.cell(hidden({ x: cx0 - 6, y: rowY(best) - 6, w: 3 * (ccw + gap) + 180, h: 70, radius: 8, stroke: COL.ok, lineWidth: 2.5 }));
    const ansLab = label(s, { x: 18, y: 506, text: '', size: 16, color: COL.ok });

    s.step(`Four candidate sequences, one per letter. Each is the same ${Lc}-token context (only its last three tokens are drawn) followed by a different continuation, “ (A)” to “ (D)”, which Qwen’s tokenizer splits into three tokens each.`, { hl: ['1', '2'], tok: ['ctx', 'conts'], watch: { Lc: Lc } }, t => {
      t.fadeIn(ctxCells.flat(), { lag: 0.01 }).fadeIn(contCells.flat(), { lag: 0.03 });
    });
    s.step('The context and each continuation were tokenized separately and then joined. That way the boundary between “:” and “ (” is the same in all four rows, and only the continuation differs.', { hl: ['3'], tok: ['ids', 'ctx', 'conts'], watch: { Lc: Lc, L: Lc + 3 } }, t => {
      t.fadeIn(lenTxt).indicate(contCells.map(r => r[0]), { color: COL.cur });
    });
    s.step('One forward pass over the four rows. A causal model’s output at position <i>t</i> is its distribution for token <i>t</i> + 1, so the three continuation tokens are predicted at the last context position and the next two. Only those logits are kept, which saves a (4 × 197 × 151,936) tensor.', { hl: ['4', '5'], tok: ['keep', 'logits'], watch: { Lc: Lc, L: Lc + 3, keep: 4 } }, t => {
      t.fadeIn(keepBox).then(0.1).fadeIn(shift, { lag: 0.2 }).fadeIn(shiftLab);
    });
    s.step('Log-softmax turns logits into log-probabilities, and each row reads off the log-probability of its own next token. These are the real numbers for Qwen3-0.6B-Base on the book’s question.', { hl: ['6', '7'], tok: ['logp', 'conts'] }, t => {
      range(4).forEach(r => { t.fadeIn(lpTxt[r], { lag: 0.12 }); t.mark(0.15); });
    });
    s.step(`Summing gives log P(continuation | context) for each row: ${sums.map((v, i) => `(${'ABCD'[i]}) ${f2(v)}`).join(', ')}. The first token “ (” costs ${f3(T[0][0][1])} in every row, so it cannot change the ranking; only the letter and the “)” do.`, { hl: ['7'], tok: ['score', 'logp'], watch: { Lc: Lc, keep: 4 } }, t => {
      t.fadeIn(sumTxt, { lag: 0.1 }).then(0.2).fadeIn(share).set(shareLab, { text: 'shared by all four rows: adds the same amount to every score' }).fadeIn(shareLab);
      t.trace(sums.map((v, i) => `${s.v('score', 'score[' + i + ']')} = ${T[i].map(x => s.v('logp', f3(x[1]))).join(' + ')} = ${s.v('score', f2(v))}`).join('<br>'));
    });
    s.step(`The answer is the argmax: (${'ABCD'[best]}), with probability ${probs[best].toFixed(3)} after normalising over the four letters. The answer key says (C), so this question is scored right. Nothing was sampled, so a rerun gives exactly the same result.`, { hl: ['8'], tok: ['answer', 'score'], watch: { answer: `(${'ABCD'[best]})` } }, t => {
      t.fadeOut([share, shareLab], { dur: 0.3 }).fadeIn(prTxt, { lag: 0.08 }).then(0.2).fadeIn(win).set(ansLab, { text: `answer (${'ABCD'[best]}) · key (C) · right` }).fadeIn(ansLab);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: real replies, three rules
  function sceneParse() {
    const s = new Scene('#s-parse');
    const M = D.mmlu, F = D.first;
    if (!M || !F) throw new Error('no CH16.mmlu');
    const ex = M.models;
    const rows = [
      { who: 'base model · 5 examples', text: ex.base.examples.gen_5[0], q: 0 },
      { who: 'chat model · no examples', text: ex.post.examples.gen_0[1], q: 1 },
      { who: 'chat model · Tülu 3 CoT prompt', text: ex.post.examples.cot[2], q: 2 },
      { who: 'base model · Tülu 3 CoT prompt', text: ex.base.examples.cot[2], q: 2 },
    ];
    const RULES = {
      prefix: t => { const m = /^\s*\(([A-J])\)/.exec(t); return m ? m[1] : null; },
      phrase: t => { const m = /Therefore, the answer is \(([A-J])\)/.exec(t); return m ? m[1] : null; },
      any: t => { const h = t.match(/\(([A-J])\)/g); return h ? h[h.length - 1][1] : null; },
    };
    const names = ['prefix', 'phrase', 'any'];
    const y0 = 92, rh = 96;
    const head = [label(s, { x: 20, y: 34, text: 'reply (as generated; ⏎ is a newline)', size: 15, color: C.GREY_C })]
      .concat(names.map((n, j) => label(s, { x: 640 + j * 104 + 46, y: 34, text: n, size: 17, color: C.GREY_A, align: 'center' })));
    const sub = names.map((n, j) => label(s, { x: 640 + j * 104 + 46, y: 58, text: ['starts with (X)', 'exact phrase', 'last (X)'][j], size: 13, color: C.GREY_C, align: 'center' }));
    const who = rows.map((r, i) => label(s, { x: 20, y: y0 + i * rh, text: `${r.who} · key (${F[r.q].gold})`, size: 14, color: C.GREY_B }));
    const reps = rows.map((r, i) => {
      let t1 = show(r.text);
      if (t1.length > 122) t1 = '…' + t1.slice(-121);                    // a long reply: show its end, where the answer is
      const a = t1.slice(0, 61), b = t1.slice(61);
      return [s.text(hidden({ x: 20, y: y0 + i * rh + 26, text: '“' + a + (b ? '' : '”'), size: 14, font: 'mono', color: COL.samp })),
        s.text(hidden({ x: 20, y: y0 + i * rh + 48, text: b ? b + '”' : '', size: 14, font: 'mono', color: COL.samp }))];
    });
    const res = rows.map((r, i) => names.map((n, j) => {
      const got = RULES[n](r.text), ok = got === F[r.q].gold;
      return box(s, { x: 640 + j * 104, y: y0 + i * rh, w: 92, h: 50, text: got ? `${got} ${ok ? '✓' : '✗'}` : '— ✗', textSize: 18, font: 'sans' }, ok ? COL.ok : COL.bad);
    }));
    const tally = names.map((n, j) => label(s, { x: 640 + j * 104 + 46, y: 488, text: `${rows.filter(r => RULES[n](r.text) === F[r.q].gold).length} of 4`, size: 17, color: COL.score, align: 'center' }));
    const foot = label(s, { x: 20, y: 488, text: 'right, by rule:', size: 16, color: C.GREY_B });

    s.step('Four replies the two Qwen3-0.6B models actually wrote on this page’s MMLU run, to three different questions. Each has an answer key. The question is only how a scorer reads the reply.', t => {
      t.fadeIn(head).fadeIn(sub).fadeIn(who, { lag: 0.08 }).fadeIn(reps.flat(), { lag: 0.05 });
    });
    names.forEach((n, j) => {
      const cap = [
        '<b>Prefix</b>, the few-shot contract: the reply must open with “(X)”. It reads the first two replies, whose format came from the examples, and nothing written after an explanation.',
        '<b>Phrase</b>, the Tülu 3 contract: only “Therefore, the answer is (X)” counts. The chat model obeyed the instruction and is read; the base model wrote “The answer is (A).” and gets nothing, though its answer is right.',
        '<b>Any</b>, the lenient fallback: take the last “(X)” anywhere. It reads all four. The price is that a reply which ends by quoting a rejected option would be misread.',
      ][j];
      s.step(cap, t => { t.fadeIn(res.map(r => r[j]), { lag: 0.12 }); });
    });
    s.step('Same replies, same answers, three scores. On the full run the gap between rules is measured in the figure below; on the GSM8K completions in 16.1 it reached 77 points.', t => {
      t.fadeIn(foot).fadeIn(tally, { lag: 0.1 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: chain of thought
  function sceneCot() {
    const s = new Scene('#s-cot');
    const colX = [20, 495], W = 445;
    const titles = ['standard prompting', 'chain-of-thought prompting'].map((t, i) => label(s, { x: colX[i] + W / 2, y: 26, text: t, size: 18, color: i ? COL.cur : C.GREY_A, align: 'center' }));
    const exQ = colX.map(x => s.text(hidden({ x, y: 64, text: 'Q: Roger has 5 tennis balls. He buys 2 more cans', size: 14, font: 'mono', color: C.GREY_B })));
    const exQ2 = colX.map(x => s.text(hidden({ x, y: 86, text: '   of 3 tennis balls each. How many does he have?', size: 14, font: 'mono', color: C.GREY_B })));
    const exA = [
      [s.text(hidden({ x: colX[0], y: 118, text: 'A: The answer is 11.', size: 14, font: 'mono', color: C.GREY_A }))],
      ['A: Roger started with 5 balls. 2 cans of 3', '   tennis balls each is 6 tennis balls.', '   5 + 6 = 11. The answer is 11.'].map((t, i) => s.text(hidden({ x: colX[1], y: 118 + i * 22, text: t, size: 14, font: 'mono', color: C.GREY_A }))),
    ];
    const newQ = colX.map(x => [s.text(hidden({ x, y: 208, text: 'Q: The cafeteria had 23 apples. They used 20', size: 14, font: 'mono', color: C.GREY_A })),
      s.text(hidden({ x, y: 230, text: '   for lunch and bought 6 more. How many now?', size: 14, font: 'mono', color: C.GREY_A }))]);
    const frames = colX.map((x, i) => s.cell(hidden({ x: x - 8, y: 44, w: W + 4, h: 206, radius: 8, stroke: i ? COL.cur : C.GREY_D, lineWidth: 1.5 })));
    const outStd = s.text(hidden({ x: colX[0], y: 290, text: 'A: The answer is 27.', size: 16, font: 'mono', color: COL.model }));
    const cot = ['A: The cafeteria had 23 apples originally.', '   They used 20 to make lunch. So they had', '   23 − 20 = 3. They bought 6 more apples,', '   so they have 3 + 6 = 9. The answer is 9.']
      .map((t, i) => s.text(hidden({ x: colX[1], y: 290 + i * 24, text: t, size: 15, font: 'mono', color: COL.model })));
    const verd = [label(s, { x: colX[0], y: 330, text: '✗  23 − 20 + 6 = 9', size: 17, color: COL.bad }), label(s, { x: colX[1], y: 398, text: '✓  9', size: 17, color: COL.ok })];
    const src = label(s, { x: 480, y: 444, text: 'model outputs as reported by Wei et al. (2022), Fig. 1; the book prints the prompts (p. 196)', size: 13, color: C.GREY_C, align: 'center' });
    const foot = [label(s, { x: 480, y: 480, text: 'for the scorer: the answer now sits at the end of free text of any length', size: 16, color: COL.cur, align: 'center' }),
      label(s, { x: 480, y: 508, text: 'for the budget: one short line of answer became four lines of working', size: 16, color: COL.cur, align: 'center' })];

    s.step('Two few-shot prompts with the same example question (the book’s, p. 196). On the left the example answer is just the number. On the right it writes out the working first.', t => {
      t.fadeIn([frames, titles]).fadeIn([exQ, exQ2]).fadeIn(exA.flat(), { lag: 0.1 }).fadeIn(newQ.flat());
    });
    s.step('With the standard prompt the model must produce the answer immediately. In the original chain-of-thought paper the model answered 27, which is wrong.', t => {
      t.fadeIn(outStd).then(0.3).fadeIn(verd[0]);
    });
    s.step('With the chain-of-thought prompt it copies the habit, writes out the two steps, and reaches 9. The examples taught a way of working, not only a format.', t => {
      t.fadeIn(cot, { lag: 0.35 }).then(0.2).fadeIn(verd[1]);
    });
    s.step('Two consequences for evaluation. The answer must now be found at the end of text of varying length, and the score depends on how many tokens the model is allowed. Later, an instruction to reason replaced the examples.', t => {
      t.fadeIn(src).fadeIn(foot, { lag: 0.3 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: Fig. 48, the parts of an agentic evaluation
  function sceneAgentic() {
    const s = new Scene('#s-agentic');
    const X = [60, 370, 680], Y = [40, 170, 300], w = 220, h = 62;
    const spec = { harness: [0, 0, 'Harness'], sandbox: [1, 0, 'Sandbox'], hardware: [2, 0, 'Hardware'], prompt: [0, 1, 'Prompt'], llm: [1, 1, 'LLM'],
      grader: [2, 1, 'Grader'], engine: [1, 2, 'Engine / API'], score: [2, 2, 'Final score'] };
    const B = {};
    for (const k in spec) { const [c, r, t] = spec[k]; B[k] = box(s, { x: X[c], y: Y[r], w, h, text: t, textSize: 19, lineWidth: 2 }, k === 'llm' ? COL.model : k === 'score' ? COL.score : C.GREY_A); }
    const mid = (k, side) => { const [c, r] = spec[k], x = X[c], y = Y[r]; return { l: [x, y + h / 2], r: [x + w, y + h / 2], t: [x + w / 2, y], b: [x + w / 2, y + h] }[side]; };
    const A = (a, sa, b, sb) => { const p = mid(a, sa), q = mid(b, sb); return arrow(s, { x1: p[0] + (sa === 'r' ? 6 : 0), y1: p[1] + (sa === 'b' ? 4 : 0), x2: q[0] - (sb === 'l' ? 6 : 0), y2: q[1] - (sb === 't' ? 4 : 0) }); };
    const ar = [A('harness', 'r', 'sandbox', 'l'), A('sandbox', 'l', 'harness', 'r'), A('sandbox', 'r', 'hardware', 'l'), A('hardware', 'l', 'sandbox', 'r'),
      A('harness', 'b', 'prompt', 't'), A('prompt', 'r', 'llm', 'l'), A('llm', 'r', 'grader', 'l'), A('engine', 't', 'llm', 'b'), A('grader', 'b', 'score', 't')];
    const note1 = label(s, { x: 480, y: 420, text: '', size: 17, color: COL.cur, align: 'center' });
    const note2 = label(s, { x: 480, y: 452, text: '', size: 15, color: C.GREY_B, align: 'center' });
    const foot = label(s, { x: 480, y: 506, text: 'every box influences the final score (Fig. 48 caption)', size: 17, color: COL.score, align: 'center' });
    const knobs = [
      ['harness', 'Harness: the loop around the model', 'its system prompt, tools and skills, and how it compacts context when the window fills up'],
      ['sandbox', 'Sandbox: the world the agent acts in', 'which files and packages exist, which tools are defined, what network access is allowed'],
      ['hardware', 'Hardware: where the sandbox runs', 'CPU and memory limits and time-outs; a slow machine fails tasks a fast one passes'],
      ['engine', 'Engine / API: how the model is served', 'temperature, reasoning effort, maximum tokens, the provider’s own system prompt'],
      ['grader', 'Grader: what counts as solved', 'hidden unit tests, a state check in the sandbox, or an LLM judge, each with its own errors'],
    ];
    s.step('The book’s Figure 48, recreated from Florian Brand’s talk. A prompt goes to the model, the model’s output goes to a grader, and the grader produces the score. Around that chain sit the harness, the sandbox, the hardware and the serving engine.', t => {
      t.fadeIn(Object.values(B), { lag: 0.06 }).then(0.1).fadeIn(ar, { lag: 0.05 });
    });
    knobs.forEach(([k, a, b]) => {
      s.step(`<b>${a}.</b> What it decides: ${b}. Change it and the same model gets a different score.`, t => {
        t.set(note1, { text: a }).set(note2, { text: b }).fadeIn([note1, note2], { dur: 0.3 }).indicate(B[k], { color: COL.cur, dur: 0.9 });
      });
    });
    s.step('So a score from an agentic benchmark describes the whole system in the figure, not the model alone. Two labs that report the same benchmark with different harnesses have measured two different systems.', t => {
      t.fadeOut([note1, note2], { dur: 0.3 }).fadeIn(foot).indicate(B.score, { color: COL.score });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: 100 reruns
  function sceneNoise() {
    const s = new Scene('#s-noise');
    const R = D.ro; if (!R) throw new Error('no CH16.ro');
    const sc = R.seeds.scores, mean = sc.reduce((a, v) => a + v, 0) / sc.length, sd = R.seeds.sd;
    const lo = 0.745, hi = 0.805, x0 = 80, x1 = 900, X = v => x0 + (v - lo) / (hi - lo) * (x1 - x0), base = 330, bw = 0.0025, dy = 13;
    const counts = {};
    const pos = sc.map(v => { const b = Math.floor((v - lo) / bw); counts[b] = (counts[b] || 0) + 1; return [x0 + (b + 0.5) * bw / (hi - lo) * (x1 - x0), base - 8 - (counts[b] - 1) * dy]; });
    const axis = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x0, base); ctx.lineTo(x1, base); ctx.stroke();
      for (let v = 0.75; v <= 0.8001; v += 0.01) { ctx.beginPath(); ctx.moveTo(X(v), base); ctx.lineTo(X(v), base + 6); ctx.stroke(); drawRich(ctx, (100 * v).toFixed(0) + '%', X(v), base + 20, { size: 14, font: 'sans', color: C.GREY_B, align: 'center' }); }
      drawRich(ctx, 'GSM8K test score of one run (1,319 questions, one sample each)', (x0 + x1) / 2, base + 46, { size: 14, font: 'sans', color: C.GREY_B, align: 'center' });
    }, { opacity: 0 });
    const dots = pos.map(([x, y]) => dot(s, { x, y, r: 5.5 }));
    const first = label(s, { x: pos[0][0], y: pos[0][1] - 22, text: `run 1: ${pc(sc[0])}`, size: 15, color: COL.samp, align: 'center' });
    const band = s.custom((ctx) => {
      ctx.fillStyle = COL.bar; ctx.globalAlpha *= 0.18; ctx.fillRect(X(mean - sd), 60, X(mean + sd) - X(mean - sd), base - 60); ctx.globalAlpha /= 0.18;
      ctx.strokeStyle = COL.score; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(mean), 60); ctx.lineTo(X(mean), base); ctx.stroke();
      drawRich(ctx, `mean ${pc(mean)} · ±1 sd = ${pts(sd, 2)} points`, X(mean), 46, { size: 15, font: 'sans', color: COL.bar, align: 'center' });
    }, { opacity: 0 });
    const range2 = label(s, { x: 480, y: 420, text: `lowest run ${pc(R.seeds.min)}, highest ${pc(R.seeds.max)}: ${pts(R.seeds.max - R.seeds.min)} points apart, same model`, size: 16, color: COL.samp, align: 'center' });
    const why = label(s, { x: 480, y: 456, text: `${R.seeds.always} questions always right · ${R.seeds.never} never · ${R.seeds.mixed.toLocaleString('en-US')} sometimes: only those add noise`, size: 16, color: C.GREY_A, align: 'center' });
    const form = label(s, { x: 480, y: 492, text: `sd = √(Σ p_{i}(1 − p_{i})) / N = ${pts(R.seeds.pred_sd, 3)} points predicted, ${pts(sd, 3)} measured`, size: 17, color: COL.score, align: 'center' });

    s.step(`Qwen3-0.6B answers the 1,319 GSM8K test questions once each, sampling at temperature 1. It gets ${pc(sc[0])}. That is the kind of number an announcement would print.`, t => {
      t.fadeIn(axis).fadeIn([dots[0], first]);
    });
    s.step('Run it again with a new seed: same model, same questions, same prompt. The score moves. Nine more reruns.', t => {
      t.fadeOut(first, { dur: 0.3 }).fadeIn(dots.slice(1, 10), { lag: 0.18 });
    });
    s.step('All 100 reruns in the book’s rollout dataset, stacked by score. They form a bell around the model’s real average, and any single one of them could have been the reported number.', t => {
      t.fadeIn(dots.slice(10), { lag: 0.02 });
    });
    s.step(`The spread is ${pts(sd, 2)} points (one standard deviation), inside the 0.25 to 1.5 points the Olmo 3 report found with the setup held fixed. The extremes are further apart than that.`, t => {
      t.fadeIn(band).then(0.2).fadeIn(range2);
    });
    s.step('Where the noise comes from: each question is a coin that comes up right with its own probability <i>p<sub>i</sub></i>. A question the model always or never solves adds nothing, so the spread is set by the uncertain ones, and it can be predicted without any reruns.', t => {
      t.fadeIn(why).then(0.3).fadeIn(form);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: best of K on public questions
  function sceneCurse() {
    const s = new Scene('#s-curse');
    const R = D.ro && D.ro.curse; if (!R) throw new Error('no CH16.ro.curse');
    const pub = R.public_by_seed, held = R.held_by_seed, K = 10;
    const g = rng(16), order = range(pub.length);
    for (let i = order.length - 1; i > 0; i--) { const j = g.int(i + 1); [order[i], order[j]] = [order[j], order[i]]; }
    const cand = order.slice(0, K), best = cand.reduce((b, i) => (pub[i] > pub[b] ? i : b), cand[0]);
    const lo = 0.74, hi = 0.82, x0 = 90, x1 = 900, X = v => x0 + (v - lo) / (hi - lo) * (x1 - x0), bw = 0.0025;
    const lines = [{ y: 215, name: `public half · ${R.n_public} questions`, v: pub, col: COL.samp }, { y: 420, name: `held-out half · ${R.n_held} questions`, v: held, col: COL.fixed }];
    const frame = s.custom(ctx => {
      for (const L of lines) {
        ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x0, L.y); ctx.lineTo(x1, L.y); ctx.stroke();
        for (let v = 0.74; v <= 0.8201; v += 0.02) { ctx.beginPath(); ctx.moveTo(X(v), L.y); ctx.lineTo(X(v), L.y + 6); ctx.stroke(); drawRich(ctx, (100 * v).toFixed(0) + '%', X(v), L.y + 19, { size: 13, font: 'sans', color: C.GREY_B, align: 'center' }); }
        drawRich(ctx, L.name, x0, L.y + 42, { size: 15, font: 'sans', color: L.col });
      }
    }, { opacity: 0 });
    const mk = (vals, y, col) => { const cnt = {}; return vals.map(v => { const b = Math.floor((v - lo) / bw); cnt[b] = (cnt[b] || 0) + 1; return dot(s, { x: x0 + (b + 0.5) * bw / (hi - lo) * (x1 - x0), y: y - 7 - (cnt[b] - 1) * 10, r: 4.2, color: col }); }); };
    const pd = mk(pub, 215, COL.samp), hd = mk(held, 420, COL.fixed);
    const link = s.line(hidden({ x1: pd[best].p0.x, y1: pd[best].p0.y, x2: hd[best].p0.x, y2: hd[best].p0.y, color: COL.cur, width: 2, dash: [5, 4] }));
    const pLab = label(s, { x: pd[best].p0.x + 16, y: pd[best].p0.y, text: `best on public: ${pc(pub[best])}`, size: 15, color: COL.cur });
    const hLab = label(s, { x: hd[best].p0.x + 16, y: hd[best].p0.y, text: `same run, held out: ${pc(held[best])}`, size: 15, color: COL.cur });
    const head = label(s, { x: 480, y: 22, text: '100 runs of the same model; every difference between them is luck', size: 17, color: C.GREY_A, align: 'center' });
    const byK = R.by_K;
    const foot = label(s, { x: 480, y: 512, text: `averaged over 4,000 draws: best of 10 leads by ${pts(byK['10'].gap, 2)} points on public questions that held-out ones take back`, size: 15, color: COL.score, align: 'center' });

    s.step('The 1,319 GSM8K questions split at random into a public half and a held-out half. The 100 reruns of Qwen3-0.6B become 100 “checkpoints” that are, by construction, equally good.', t => {
      t.fadeIn([frame, head]).fadeIn(pd, { lag: 0.01 }).fadeIn(hd, { lag: 0.01 });
    });
    s.step(`A team tries ${K} of them and looks at the public scores. Ten candidates, picked at random here.`, t => {
      t.to(pd.filter((_, i) => !cand.includes(i)), { opacity: 0.25 }, { dur: 0.5 }).to(hd, { opacity: 0.25 }, { dur: 0.5 });
      cand.forEach(i => t.to(pd[i], { ring: 1 }, { dur: 0.3 }));
    });
    s.step(`It ships the best one: ${pc(pub[best])} on the public questions, ${pts(pub[best] - pub.reduce((a, v) => a + v, 0) / pub.length, 2)} points above the average run. The lead is real on that page of the leaderboard.`, t => {
      cand.filter(i => i !== best).forEach(i => t.to(pd[i], { ring: 0, opacity: 0.25 }, { dur: 0.3 }));
      t.then(0.1).indicate(pd[best]).fadeIn(pLab);
    });
    s.step(`On questions it was not chosen on, the same run scores ${pc(held[best])}. Part of the lead was chosen luck, and it does not carry over.`, t => {
      t.to(hd[best], { opacity: 1, ring: 1 }, { dur: 0.3 }).draw(link, { dur: 0.6 }).fadeIn(link, { dur: 0.1 }).then(0.1).fadeIn(hLab);
    });
    s.step('This is the cost of hillclimbing on the test you report. The measured figure below repeats the draw thousands of times for each <i>K</i>.', t => {
      t.fadeIn(foot);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 9: paired comparison on 1,000 MMLU questions
  function scenePower() {
    const s = new Scene('#s-power');
    const P = D.mmlu && D.mmlu.pairs && D.mmlu.pairs.base_vs_post_ll5; if (!P) throw new Error('no CH16.mmlu.pairs');
    const cats = P.cats, N = cats.length, cols = 40, cs = 11.5, gx = 24, gy = 70;
    const cellXY = i => [gx + (i % cols) * (cs + 1.5), gy + Math.floor(i / cols) * (cs + 1.5)];
    const grid = s.custom((ctx, q) => {
      for (let i = 0; i < N; i++) {
        const c = +cats[i], a = c >> 1, b = c & 1, [x, y] = cellXY(i);
        let col = '#2a2d36';
        if (q.mode === 1) col = a ? COL.model : '#2a2d36';
        else if (q.mode === 2) col = b ? COL.fixed : '#2a2d36';
        else if (q.mode >= 3) col = a && b ? (q.mode >= 4 ? '#30473a' : COL.ok) : a ? COL.model : b ? COL.fixed : '#2a2d36';
        ctx.fillStyle = col; ctx.fillRect(x, y, cs, cs);
      }
    }, { mode: 0, opacity: 0 });
    const gl = label(s, { x: gx, y: 46, text: `${N.toLocaleString('en-US')} MMLU questions, one square each`, size: 15, color: C.GREY_B });
    const rx = 620;
    const txt = (y, t, col, size = 16) => label(s, { x: rx, y, text: t, size, color: col });
    const lA = txt(80, `A · Qwen3-0.6B-Base: ${pc(P.a)} right`, COL.model);
    const lB = txt(112, `B · Qwen3-0.6B (post-trained): ${pc(P.b)} right`, COL.fixed);
    const c1 = txt(160, `both right: ${P.both}`, COL.ok, 15), c2 = txt(186, `neither: ${P.neither}`, C.GREY_B, 15);
    const c3 = txt(212, `only A right: ${P.only_a}`, COL.model, 15), c4 = txt(238, `only B right: ${P.only_b}`, COL.fixed, 15);
    const diff = txt(286, `A − B = (${P.only_a} − ${P.only_b}) / ${N.toLocaleString("en-US")} = ${(100 * P.diff).toFixed(1)} points`, COL.score, 17);
    const se = [txt(330, `± ${pts(P.unpaired_se, 2)} comparing the two totals`, C.GREY_B, 15), txt(356, `± ${pts(P.paired_se, 2)} question by question`, COL.bar, 15)];
    const bars = s.custom((ctx) => {
      const y0 = 400, sc = 1900, x = rx + 10, d = P.diff, o = 100;
      const row = (yy, e, col, lab) => {
        ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(x + o + (d - 2 * e) * sc, yy); ctx.lineTo(x + o + (d + 2 * e) * sc, yy); ctx.stroke();
        ctx.fillStyle = COL.score; ctx.beginPath(); ctx.arc(x + o + d * sc, yy, 5, 0, 7); ctx.fill();
        drawRich(ctx, lab, x - 6, yy, { size: 13, font: 'sans', color: col, align: 'left' });
      };
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(x + o, y0 - 16); ctx.lineTo(x + o, y0 + 60); ctx.stroke(); ctx.setLineDash([]);
      drawRich(ctx, '0', x + o, y0 + 72, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' });
      row(y0, P.unpaired_se, C.GREY_B, 'totals'); row(y0 + 40, P.paired_se, COL.bar, 'paired');
      drawRich(ctx, '±2 standard errors around the difference', x + o + 60, y0 + 96, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' });
    }, { opacity: 0 });

    s.step(`The same ${N.toLocaleString('en-US')} MMLU questions, scored for two models by 5-shot log-likelihood of the letter. Model A, the base model, gets ${pc(P.a)} of them right.`, t => {
      t.set(grid, { mode: 1 }).fadeIn([grid, gl, lA]);
    });
    s.step(`Model B, the post-trained one, gets ${pc(P.b)}.`, t => { t.set(grid, { mode: 2 }).fadeIn(lB); });
    s.step('Lay the two over each other. Most questions get the same verdict from both: both right or both wrong. Only the questions where they disagree say anything about which is better.', t => {
      t.set(grid, { mode: 3 }).fadeIn([c1, c2, c3, c4], { lag: 0.15 });
    });
    s.step(`The difference is the disagreements, counted: ${P.only_a} questions only A gets, ${P.only_b} only B gets. The shared questions cancel exactly.`, t => {
      t.set(grid, { mode: 4 }).fadeIn(diff);
    });
    s.step(`Its uncertainty, computed both ways: ±${pts(P.unpaired_se, 2)} points if you compare the two totals as if they came from different questions, ±${pts(P.paired_se, 2)} question by question. Pairing is free statistical power, the thing the book says labs build their evaluations for.`, t => {
      t.fadeIn(se, { lag: 0.2 }).then(0.2).fadeIn(bars);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 10: n-gram decontamination
  function sceneNgram() {
    const s = new Scene('#s-ngram');
    const R = D.ro && D.ro.decontam; if (!R) throw new Error('no CH16.ro.decontam');
    const norm = w => w.toLowerCase().replace(/[^a-z0-9]/g, '');
    const layout = (text, x0, y0, maxW, col) => {
      const toks = text.split(/\s+/).filter(Boolean), cells = [], W = [];
      let x = x0, y = y0;
      toks.forEach(tk => {
        const w = tk.length * 8.1 + 10;
        if (x + w > x0 + maxW) { x = x0; y += 30; }
        cells.push(s.cell(hidden({ x, y, w, h: 25, radius: 4, text: tk, font: 'mono', textSize: 13.5, stroke: C.GREY_D, textColor: col, lineWidth: 1 })));
        W.push(norm(tk)); x += w + 4;
      });
      return { cells, W, bottom: y + 25 };
    };
    // the first shared n-gram, on normalised words; returns [start in a, start in b]
    const firstShared = (a, b, n) => {
      const ia = a.map((w, i) => i).filter(i => a[i]), ib = b.map((w, i) => i).filter(i => b[i]);
      const key = (arr, idx, k) => idx.slice(k, k + n).map(i => arr[i]).join(' ');
      const map = {};
      for (let k = 0; k + n <= ib.length; k++) map[key(b, ib, k)] = ib.slice(k, k + n);
      for (let k = 0; k + n <= ia.length; k++) { const m = map[key(a, ia, k)]; if (m) return [ia.slice(k, k + n), m]; }
      return null;
    };
    const ex13 = R.ex13.find(e => /stamps/.test(e.test)) || R.ex13[0], ex8 = R.ex8[0], pert = R.perturbed.example;
    const panels = [
      { a: ex13.test, b: ex13.train, n: 8 },
      { a: pert.original, b: pert.perturbed, n: 8 },
      { a: ex8.test, b: ex8.train, n: 8 },
    ].map(P => {
      const A = layout(P.a, 24, 64, 912, C.GREY_A), B = layout(P.b, 24, A.bottom + 74, 912, C.GREY_A);
      const hit = firstShared(A.W, B.W, P.n);
      return Object.assign(P, { A, B, hit });
    });
    const tags = panels.map(P => [label(s, { x: 24, y: 44, text: '', size: 15, color: COL.fixed }), label(s, { x: 24, y: P.A.bottom + 54, text: '', size: 15, color: COL.bad })]);
    const tagText = [['GSM8K test question', 'GSM8K train question'], ['GSM8K test question', 'the same question with every number changed'], ['GSM8K test question', 'GSM8K train question']];
    tags.forEach((tg, i) => { tg[0].p0.text = tg[0].cur.text = tagText[i][0]; tg[1].p0.text = tg[1].cur.text = tagText[i][1]; });
    const win = s.cell(hidden({ x: 0, y: 0, w: 10, h: 33, radius: 6, stroke: COL.cur, lineWidth: 2.5 }));
    const verdict = label(s, { x: 480, y: 500, text: '', size: 17, color: COL.bad, align: 'center' });
    const P0 = panels[0];
    if (!P0.hit) throw new Error('no shared n-gram in the example');
    const span = (cells, idx) => { const a = cells[idx[0]], b = cells[idx[idx.length - 1]]; return a.p0.y === b.p0.y ? { x: a.p0.x - 4, y: a.p0.y - 4, w: b.p0.x + b.p0.w - a.p0.x + 8 } : null; };
    const winAt = (t, cells, start) => {
      const idx = range(8).map(k => start + k).filter(i => i < cells.length);
      const sp = span(cells, idx);
      if (sp) t.to(win, { x: sp.x, y: sp.y, w: sp.w }, { dur: 0.35 });
    };
    const markHit = (t, P) => {
      t.to(P.hit[0].map(i => P.A.cells[i]), { stroke: COL.bad, textColor: COL.bad, lineWidth: 2 }, { dur: 0.4 });
      t.to(P.hit[1].map(i => P.B.cells[i]), { stroke: COL.bad, textColor: COL.bad, lineWidth: 2 }, { dur: 0.4 });
    };
    const shown = P => [P.A.cells, P.B.cells, tags[panels.indexOf(P)]];

    s.step('A question from the GSM8K test set, and below it a question from GSM8K’s own training set. Decontamination asks: do they share any run of 8 consecutive words? Case and punctuation are ignored.', t => {
      t.fadeIn(shown(P0).flat(), { lag: 0.005 });
    });
    s.step('Slide an 8-word window along the test question and look each 8-gram up in an index of every 8-gram in the training data. The first few windows are not in it.', t => {
      const first = P0.A.cells.findIndex(c => c.p0.y === P0.A.cells[0].p0.y);
      winAt(t, P0.A.cells, first); t.fadeIn(win, { dur: 0.2 }).then(0.3);
      for (let k = 1; k <= 4; k++) { winAt(t, P0.A.cells, k); t.then(0.25); }
    });
    s.step(`This window is in the index: “${P0.hit[0].map(i => P0.A.cells[i].p0.text).join(' ')}”. The test question is flagged. Reading the pair shows why: one template, new names and new numbers. GSM8K’s train and test splits share ${R.flag13} such near-duplicates at 13 words.`, t => {
      const sp = span(P0.A.cells, P0.hit[0]);
      if (sp) t.to(win, { x: sp.x, y: sp.y, w: sp.w }, { dur: 0.4 });
      t.then(0.1); markHit(t, P0); t.set(verdict, { text: 'flagged: shares an 8-gram (and a 13-gram) with the training data' }).fadeIn(verdict);
    });
    const P1 = panels[1];
    s.step('The book’s worry (p. 202): a copy that keeps the words and changes the numbers. Every number in this test question was raised at random. The words between the numbers are long enough that the copy still shares many 8-grams with the original.', t => {
      t.fadeOut([shown(P0).flat(), win, verdict], { dur: 0.3 }).then().fadeIn(shown(P1).flat(), { lag: 0.004 });
      t.then(0.2); if (P1.hit) markHit(t, P1);
      t.set(verdict, { text: `with the numbers changed, 8-grams still flag ${R.perturbed['8gram'].still_flagged.toLocaleString('en-US')} of ${R.n_test.toLocaleString('en-US')} test questions` }).fadeIn(verdict);
    });
    const P2 = panels[2];
    s.step(`The other side of a short n-gram: false alarms. These two problems have nothing in common except a stock phrase, and 8-gram matching flags the test question anyway. Of the ${R.flag8} GSM8K test questions flagged at 8 words, most are like this; at 13 words only ${R.flag13} are flagged.`, t => {
      t.fadeOut([shown(P1).flat(), verdict], { dur: 0.3 }).then().fadeIn(shown(P2).flat(), { lag: 0.004 });
      t.then(0.2); if (P2.hit) markHit(t, P2);
      t.set(verdict, { text: 'flagged by a stock phrase: a false alarm' }).fadeIn(verdict);
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch16]', fn.name, e); } };
  [sceneEras, sceneFewshot, sceneLoglik, sceneParse, sceneCot, sceneAgentic, sceneNoise, sceneCurse, scenePower, sceneNgram].forEach(run);
})();
