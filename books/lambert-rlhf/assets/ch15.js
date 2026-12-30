/* Lambert, RLHF, Chapter 15 (Regularization) — scenes. Interactive and measured figures are in ch15-widgets.js.
 * Numbers marked "from the data" come from window.CH15 (assets/ch15-data.js, written by checks/ch15_regularization.py). */
(function () {
  'use strict';
  const { Scene, C, bar, axes, drawRich } = Companion;
  const D = window.CH15 || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const sum = a => a.reduce((p, v) => p + v, 0);
  const fx = (v, d = 2) => (v < -0.5 * Math.pow(10, -d) ? '−' : '') + Math.abs(v).toFixed(d);

  // The book-wide colour key.
  const COL = { pol: C.BLUE, ref: C.TEAL, r: C.GOLD, A: C.ORANGE, V: C.MAROON_A, kl: C.PURPLE_A, good: C.GREEN, bad: C.RED, samp: C.PINK, now: C.YELLOW, grey: C.GREY_C };
  const T = (s, p) => s.text(hidden(Object.assign({ size: 16, font: 'sans', color: C.GREY_A, align: 'center' }, p)));

  // ------------------------------------------------------------------ scene 1: r = r_theta - lambda * KL (eq. 152-153)
  function scenePenalty() {
    const s = new Scene('#s-penalty');
    const lam = 0.2;
    const rows = [
      { name: 'completion A', toks: ['The', 'answer', 'is', '42', '.'], lr: [0.1, 0.3, -0.1, 0.6, 0.1], score: 1.8, y: 200 },
      { name: 'completion B', toks: ['42', '!!!', '!!!', '!!!', '!!!'], lr: [0.8, 1.9, 2.1, 2.2, 2.0], score: 2.4, y: 440 },
    ];
    const x0 = 160, cw = 92, gap = 6, unitT = 30, unitR = 40;
    const head = T(s, { x: 480, y: 26, text: 'one prompt, two completions from the policy π_{RL}', size: 17 });
    const parts = rows.map(R => {
      const kl = sum(R.lr), pen = lam * kl, net = R.score - pen;
      const label = T(s, { x: 20, y: R.y - 20, text: R.name, align: 'left', size: 15, color: C.GREY_B });
      const cells = R.toks.map((t, i) => s.cell(hidden({ x: x0 + i * (cw + gap), y: R.y - 40, w: cw, h: 40, radius: 5, text: t, font: 'mono', textSize: 16, stroke: COL.pol, textColor: C.WHITE })));
      const lrb = R.lr.map((v, i) => bar(s, { x: x0 + i * (cw + gap) + 26, y0: R.y - 66, w: 40, unit: unitT, v, color: COL.kl, label: q => fx(q, 1), size: 14 }));
      const klLab = T(s, { x: x0 - 10, y: R.y - 66 - 2.3 * unitT, text: '', align: 'right', size: 14, color: COL.kl });
      const bx = 700;
      const rb = bar(s, { x: bx, y0: R.y, w: 48, unit: unitR, v: R.score, color: COL.r, label: q => fx(q, 1), size: 15 });
      const pb = bar(s, { x: bx + 74, y0: R.y, w: 48, unit: unitR, v: pen, color: COL.kl, label: q => '−' + q.toFixed(2), size: 15 });
      const nb = bar(s, { x: bx + 148, y0: R.y, w: 48, unit: unitR, v: net, color: COL.r, hl: 1, label: q => fx(q, 2), size: 15 });
      const base = s.line(hidden({ x1: bx - 8, x2: bx + 204, y1: R.y, y2: R.y, color: C.GREY_C, width: 1.5 }));
      const hdr = [['r_{θ}', bx + 24, COL.r], ['λ·KL', bx + 98, COL.kl], ['r', bx + 172, COL.r]].map(([t, x, c]) => s.text(hidden({ x, y: R.y + 18, text: t, size: 17, color: c, align: 'center' })));
      return { R, kl, pen, net, label, cells, lrb, klLab, rb, pb, nb, base, hdr };
    });
    const [A, B] = parts;
    const verdict = T(s, { x: 480, y: 520, text: '', size: 17 });

    s.step(`The reward model scores two completions of one prompt: <span class="c-r">A gets ${A.R.score}</span>, <span class="c-r">B gets ${B.R.score}</span>. On the score alone B wins, and an optimiser will push the policy toward B.`, t => {
      t.fadeIn(head);
      parts.forEach(P => { t.fadeIn([P.label, P.cells, P.base, P.hdr[0], P.rb], { lag: 0.03 }); });
    });
    s.step(`For every generated token, compare the policy with the reference: the <span class="c-u">log-ratio</span> log π<sub>RL</sub> − log π<sub>ref</sub>. Completion A reads like the reference would write it. Its log-ratios are small and add up to ${fx(A.kl, 1)}.`, t => {
      t.fadeIn(A.lrb, { lag: 0.12 }).then(0.1).set(A.klLab, { text: 'Σ = ' + fx(A.kl, 1) }).fadeIn(A.klLab);
    });
    s.step(`Completion B repeats “!!!”, which the reference model almost never writes after “42”. Each of those tokens has a log-ratio near 2, and the sum is ${fx(B.kl, 1)}. B is what over-optimisation looks like: a high score bought with text the reference finds strange.`, t => {
      t.fadeIn(B.lrb, { lag: 0.12 }).then(0.1).set(B.klLab, { text: 'Σ = ' + fx(B.kl, 1) }).fadeIn(B.klLab);
    });
    s.step(`Eq. 153 subtracts <span class="c-u">λ<sub>KL</sub> = ${lam}</span> times that sum from the score. A loses ${A.pen.toFixed(2)} and keeps <span class="c-r">${A.net.toFixed(2)}</span>. B loses ${B.pen.toFixed(2)} and drops to <span class="c-r">${B.net.toFixed(2)}</span>. With the penalty, A is the completion the optimiser prefers.`, t => {
      parts.forEach(P => { t.fadeIn([P.pb, P.hdr[1]]).then(0.2).fadeIn([P.nb, P.hdr[2]]).then(0.1); });
      t.set(verdict, { text: 'r = r_{θ} − λ_{KL} · KL :   A ' + A.net.toFixed(2) + '  >  B ' + B.net.toFixed(2), font: 'math', color: C.WHITE }).fadeIn(verdict);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: the two directions of KL (eq. 154)
  function sceneKL() {
    const K = D.klterms; if (!K) return;
    const s = new Scene('#s-kl');
    const cx = i => 190 + i * 170, y0 = 250, uP = 240, y1 = 440, uT = 62;
    const head = T(s, { x: 480, y: 26, text: 'four possible outputs', size: 17 });
    const Pb = K.P.map((v, i) => bar(s, { x: cx(i) - 46, y0, w: 40, unit: uP, v, color: COL.pol, label: q => q.toFixed(2), size: 14 }));
    const Qb = K.Q.map((v, i) => bar(s, { x: cx(i) + 6, y0, w: 40, unit: uP, v, color: COL.ref, label: q => q.toFixed(2), size: 14 }));
    const base = [s.line(hidden({ x1: 110, x2: 770, y1: y0, y2: y0, color: C.GREY_C, width: 1.5 })), s.line(hidden({ x1: 110, x2: 770, y1: y1, y2: y1, color: C.GREY_C, width: 1.5 }))];
    const lab = range(4).map(i => T(s, { x: cx(i), y: y0 + 18, text: 'output ' + (i + 1), size: 14, color: C.GREY_B }));
    const leg = [T(s, { x: 820, y: 100, text: 'P = π_{RL}', font: 'math', size: 20, color: COL.pol, align: 'left' }), T(s, { x: 820, y: 132, text: 'Q = π_{ref}', font: 'math', size: 20, color: COL.ref, align: 'left' })];
    const terms = K.fw.map((v, i) => bar(s, { x: cx(i) - 20, y0: y1, w: 40, unit: uT, v: 0, color: COL.kl, label: q => fx(q, 3), size: 14 }));
    const tl = T(s, { x: 100, y: 330, text: '', size: 17, font: 'math', color: COL.kl, align: 'right' });
    const total = T(s, { x: 865, y: 380, text: '', size: 20, font: 'math', color: C.WHITE });
    const tlab = T(s, { x: 865, y: 412, text: '', size: 14, color: C.GREY_B });

    s.step('Two distributions over four outputs: <span class="c-q"><i>P</i>, the model being trained</span>, and <span class="c-t"><i>Q</i>, the reference</span>. Training has moved most of <i>P</i>’s mass onto output 3, which the reference rarely produces.', t => {
      t.fadeIn([head, base[0], lab, leg]).fadeIn(Pb, { lag: 0.05 }).fadeIn(Qb, { lag: 0.05 });
    });
    s.step(`Eq. 154 adds one term per output: <i>P</i>(<i>x</i>) log(<i>P</i>(<i>x</i>)/<i>Q</i>(<i>x</i>)). Output 3 contributes 0.70 × log(0.70/0.05) = <span class="c-u">${K.fw[2].toFixed(3)}</span>. Mass on an output the reference thinks unlikely is what this direction punishes.`, t => {
      t.fadeIn(base[1]).set(tl, { text: 'P log(P/Q)' }).fadeIn(tl);
      terms.forEach((b, i) => t.set(b, { opacity: 1 }).to(b, { v: K.fw[i] }, { dur: 0.7, delay: i * 0.08 }));
      t.then(0.2).indicate(lab[2]);
    });
    s.step(`Where <i>P</i> is below <i>Q</i> the term is negative, but the sum cannot be: <span class="c-u">KL(<i>P</i>‖<i>Q</i>) = ${K.KLPQ.toFixed(3)}</span>. This is the penalty of eq. 153, with <i>P</i> = π<sub>RL</sub>, and the book’s “reverse KL to the reference”.`, t => {
      t.set(total, { text: 'KL(P‖Q) = ' + K.KLPQ.toFixed(3) }).set(tlab, { text: 'samples come from P' }).fadeIn([total, tlab]);
    });
    s.step(`Swap the roles: <i>Q</i>(<i>x</i>) log(<i>Q</i>(<i>x</i>)/<i>P</i>(<i>x</i>)). Now output 3 counts little, and outputs 1 and 2, where the reference has mass that <i>P</i> dropped, count most. The sum is <span class="c-u">${K.KLQP.toFixed(3)}</span>, a different number: KL is not symmetric, which is one reason it is not a true distance.`, t => {
      t.to(tl, { opacity: 0 }, { dur: 0.2 }).to([total, tlab], { opacity: 0 }, { dur: 0.2 }).then();
      t.set(tl, { text: 'Q log(Q/P)' }).fadeIn(tl);
      terms.forEach((b, i) => t.to(b, { v: K.rv[i] }, { dur: 0.8 }));
      t.then(0.1).set(total, { text: 'KL(Q‖P) = ' + K.KLQP.toFixed(3) }).set(tlab, { text: 'samples come from Q' }).fadeIn([total, tlab]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: the book's listing, variable by variable
  function sceneListing() {
    const L = D.listing; if (!L) return;
    const VAR = { generated_tokens: COL.now, tgt: COL.now, logprobs: COL.pol, ref_logprobs: COL.ref, token_logprobs: COL.pol, ref_token_logprobs: COL.ref,
      seq_logprob: COL.pol, ref_seq_logprob: COL.ref, kl_approx: COL.kl, kl_full: COL.kl };
    const s = new Scene('#s-listing', { code: { title: 'The listing of pp. 184–185 (abridged)', lang: 'py', vars: VAR, lines: [
      ['1', 'generated_tokens = model.generate(inputs)'],
      ['2', 'logits = model.forward(generated_tokens[:, :-1]).logits'],
      ['3', 'ref_logits = ref_model.forward('],
      ['', '    generated_tokens[:, :-1]).logits'],
      ['4', 'logprobs = F.log_softmax(logits, dim=-1)'],
      ['5', 'ref_logprobs = F.log_softmax(ref_logits, dim=-1)'],
      ['6', 'tgt = generated_tokens[:, 1:].unsqueeze(-1)'],
      ['7', 'token_logprobs = logprobs.gather(-1, tgt).squeeze(-1)'],
      ['8', 'ref_token_logprobs = ref_logprobs.gather('],
      ['', '    -1, tgt).squeeze(-1)'],
      ['9', 'seq_logprob = token_logprobs.sum(dim=-1)'],
      ['10', 'ref_seq_logprob = ref_token_logprobs.sum(dim=-1)'],
      ['11', 'kl_approx = seq_logprob - ref_seq_logprob'],
      ['12', 'kl_full = F.kl_div(ref_logprobs, logprobs,'],
      ['', '    reduction="batchmean", log_target=True)'],
    ] } });
    const names = L.names, seq = L.seq, gen = seq.slice(1);
    const cw = 70, ch = 38, gx = [100, 500], gy = 146;
    const toks = seq.map((k, i) => s.cell(hidden({ x: 300 + i * 96, y: 34, w: 86, h: 40, radius: 6, text: names[k], font: 'mono', textSize: 18,
      stroke: i ? COL.now : C.GREY_C, textColor: i ? C.WHITE : C.GREY_B })));
    const tokLab = [T(s, { x: 290, y: 54, text: 'prompt', size: 14, color: C.GREY_C, align: 'right' }), T(s, { x: 690, y: 54, text: 'sampled from the policy', size: 14, color: COL.now, align: 'left' })];
    const hdr = gx.map((x0, gi) => names.map((n, j) => T(s, { x: x0 + j * (cw + 4) + cw / 2, y: gy - 14, text: n, size: 14, color: C.GREY_B, font: 'mono' })));
    const title = [T(s, { x: gx[0] + 2.5 * (cw + 4), y: gy - 40, text: 'logprobs (policy)', size: 16, color: COL.pol }), T(s, { x: gx[1] + 2.5 * (cw + 4), y: gy - 40, text: 'ref_logprobs (reference)', size: 16, color: COL.ref })];
    const rowLab = range(3).map(i => T(s, { x: gx[0] - 10, y: gy + i * (ch + 4) + ch / 2, text: 'after ' + names[seq[i]], size: 13, color: C.GREY_B, align: 'right', font: 'mono' }));
    const grids = [L.logprobs, L.ref_logprobs].map((M, gi) => M.map((row, i) => row.map((v, j) => s.cell(hidden({ x: gx[gi] + j * (cw + 4), y: gy + i * (ch + 4), w: cw, h: ch,
      text: fx(v, 2), font: 'mono', textSize: 15, stroke: gi ? COL.ref : COL.pol, strokeOpacity: 0.45, textColor: C.GREY_A })))));
    const yT = 300;
    const tokCells = [L.tok, L.ref_tok].map((arr, gi) => arr.map((v, i) => s.cell(hidden({ x: gx[gi] + i * (cw + 4) + 40, y: yT, w: cw, h: ch, text: fx(v, 3), font: 'mono', textSize: 15,
      stroke: gi ? COL.ref : COL.pol, textColor: gi ? COL.ref : COL.pol }))));
    const tokTitle = [T(s, { x: gx[0] + 20, y: yT + ch / 2, text: 'token', size: 13, color: COL.pol, align: 'right' }), T(s, { x: gx[1] + 20, y: yT + ch / 2, text: 'token', size: 13, color: COL.ref, align: 'right' })];
    const sums = [T(s, { x: gx[0] + 40 + 1.5 * (cw + 4), y: yT + 64, text: 'Σ = ' + fx(L.seq_logprob, 4), size: 18, color: COL.pol, font: 'mono' }),
      T(s, { x: gx[1] + 40 + 1.5 * (cw + 4), y: yT + 64, text: 'Σ = ' + fx(L.ref_seq_logprob, 4), size: 18, color: COL.ref, font: 'mono' })];
    const kla = T(s, { x: 480, y: 420, text: 'kl_approx = ' + fx(L.seq_logprob, 4) + ' − (' + fx(L.ref_seq_logprob, 4) + ') = ' + L.kl_approx.toFixed(4), size: 19, color: COL.kl, font: 'mono' });
    const klr = L.kl_rows.map((v, i) => T(s, { x: 878, y: gy + i * (ch + 4) + ch / 2, text: v.toFixed(3), size: 15, color: COL.kl, font: 'mono', align: 'left' })).concat([T(s, { x: 900, y: gy - 14, text: 'KL', size: 14, color: COL.kl })]);
    const klf = T(s, { x: 480, y: 470, text: 'kl_full = ' + L.kl_rows.map(v => v.toFixed(3)).join(' + ') + ' = ' + L.kl_full.toFixed(4), size: 19, color: COL.kl, font: 'mono' });
    const note = T(s, { x: 480, y: 515, text: 'one sample, two estimates of the same expected value', size: 15, color: C.GREY_B });

    s.step('A five-word vocabulary and two bigram models, so every number can be checked by hand. The policy has sampled three tokens after the prompt “the”.', { hl: ['1'], tok: ['generated_tokens'], watch: {}, trace: '' }, t => {
      t.fadeIn(toks, { lag: 0.1 }).fadeIn(tokLab);
    });
    s.step('One forward pass of each model over the sequence minus its last token gives a row of logits per position. <code>log_softmax</code> turns each row into log-probabilities over the whole vocabulary: <span class="c-q">the policy’s</span> on the left, <span class="c-t">the reference’s</span> on the right.', { hl: ['2', '3', '4', '5'], tok: ['generated_tokens', 'logprobs', 'ref_logprobs'], watch: { logprobs: '(1, 3, 5)', ref_logprobs: '(1, 3, 5)' } }, t => {
      t.fadeIn([title, hdr, rowLab]).then(0.1);
      grids.forEach(G => t.fadeIn(G.flat(), { lag: 0.012 }));
    });
    s.step(`<code>gather</code> keeps, in each row, the entry of the token that was actually generated next: “${names[gen[0]]}”, “${names[gen[1]]}”, “${names[gen[2]]}”. The other twelve numbers of each grid are discarded.`, { hl: ['6', '7', '8'], tok: ['tgt', 'token_logprobs', 'ref_token_logprobs', 'logprobs', 'ref_logprobs'], watch: { token_logprobs: '(1, 3)', ref_token_logprobs: '(1, 3)' } }, t => {
      range(3).forEach(i => { t.indicate(toks[i + 1], { dur: 0.4 }); [0, 1].forEach(gi => t.to(grids[gi][i][gen[i]], { stroke: COL.now, strokeOpacity: 1, textColor: C.WHITE, lineWidth: 3 }, { dur: 0.3 })); t.then(0.15); });
      t.mark();
      t.fly(range(3).map(i => grids[0][i][gen[i]]), tokCells[0], { lag: 0.12, set: { opacity: 1 } }).fly(range(3).map(i => grids[1][i][gen[i]]), tokCells[1], { lag: 0.12, set: { opacity: 1 } });
      t.then().set(tokCells.flat(), { text: (o) => o.p0.text }).fadeIn(tokTitle);
    });
    s.step(`Summing gives the log-probability of the whole completion under each model. Their difference is <code>kl_approx</code> = <span class="c-u">${L.kl_approx.toFixed(4)}</span>: eq. 155 with a single sample.`, { hl: ['9', '10', '11'], tok: ['seq_logprob', 'ref_seq_logprob', 'kl_approx', 'token_logprobs', 'ref_token_logprobs'], watch: { seq_logprob: L.seq_logprob.toFixed(4), ref_seq_logprob: L.ref_seq_logprob.toFixed(4), kl_approx: L.kl_approx.toFixed(4) } }, t => {
      t.trace(`${s.v('kl_approx')} = ${s.v('seq_logprob', fx(L.seq_logprob, 4))} − (${s.v('ref_seq_logprob', fx(L.ref_seq_logprob, 4))}) = ${s.v('kl_approx', L.kl_approx.toFixed(4))}`);
      t.fadeIn(sums, { lag: 0.2 }).then(0.2).fadeIn(kla);
    });
    s.step(`<code>kl_full</code> does not gather. It uses every row in full: the exact KL between the two next-token distributions at each position (right edge), summed. Here it is <span class="c-u">${L.kl_full.toFixed(4)}</span>, against ${L.kl_approx.toFixed(4)} from the sampled tokens. Both average to the same KL over many samples; the measured figure below shows how much each one scatters.`, { hl: ['12'], tok: ['kl_full', 'logprobs', 'ref_logprobs'], watch: { kl_approx: L.kl_approx.toFixed(4), kl_full: L.kl_full.toFixed(4) } }, t => {
      t.trace(`${s.v('kl_full')} = Σ<sub>positions</sub> Σ<sub>vocab</sub> e<sup>${s.v('logprobs', 'lp')}</sup>(${s.v('logprobs', 'lp')} − ${s.v('ref_logprobs', 'lq')}) = ${s.v('kl_full', L.kl_full.toFixed(4))}`);
      t.fadeIn(klr, { lag: 0.15 }).then(0.2).fadeIn(klf).then(0.1).fadeIn(note);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: pretraining gradients (eq. 156-157)
  function scenePtx() {
    const s = new Scene('#s-ptx', { height: 500, poster: 2 });
    const box = (x, y, w, text, col, o = {}) => s.cell(hidden(Object.assign({ x, y, w, h: 54, radius: 8, text, font: 'math', textSize: 18, stroke: col, textColor: C.WHITE }, o)));
    const ar = (x1, y1, x2, y2, col) => s.arrow({ x1, y1, x2, y2, color: col || C.GREY_B, width: 2, progress: 0 });
    const rl = [box(30, 90, 170, 'prompt x', C.GREY_C), box(260, 90, 200, 'y ~ π_{RL,θ}(·|x)', COL.pol), box(520, 90, 220, 'r_{θ}(y|x) − λ r_{reg}', COL.r)];
    const rlA = [ar(200, 117, 256, 117), ar(460, 117, 516, 117)];
    const rlLab = T(s, { x: 30, y: 62, text: 'RL batch: the policy writes, the reward model scores', align: 'left', size: 15, color: C.GREY_B });
    const pt = [box(30, 280, 230, 'x ~ D_{pretrain}', C.GREY_C), box(320, 280, 200, 'log π_{RL,θ}(x)', COL.pol), box(580, 280, 160, '× γ', COL.kl)];
    const ptA = [ar(260, 307, 316, 307), ar(520, 307, 576, 307)];
    const ptLab = T(s, { x: 30, y: 252, text: 'pretraining batch: documents the policy did not write', align: 'left', size: 15, color: C.GREY_B });
    const J = s.cell(hidden({ x: 800, y: 175, w: 130, h: 70, radius: 10, text: 'J(θ)', font: 'math', textSize: 26, stroke: C.WHITE, textColor: C.WHITE }));
    const jA = [ar(740, 117, 820, 172, C.GREY_A), ar(740, 307, 820, 248, C.GREY_A)];
    const eq1 = T(s, { x: 480, y: 410, text: '', font: 'math', size: 20, color: C.WHITE });
    const ig = T(s, { x: 480, y: 450, text: '', size: 15, color: C.GREY_B });
    const ig2 = T(s, { x: 480, y: 476, text: '', size: 15, color: C.GREY_B });

    s.step('Eq. 156 is the RL objective written out: sample a prompt, let the policy complete it, and score the completion with the reward model minus a weighted regulariser such as the KL.', t => {
      t.fadeIn([rlLab, rl[0]]).draw(rlA[0], { dur: 0.4 }).fadeIn(rl[1]).then().draw(rlA[1], { dur: 0.4 }).fadeIn(rl[2]);
      t.set(eq1, { text: 'J(θ) = E_{(x,y) ~ π} [ r_{θ}(y|x) − λ r_{reg} ]' }).fadeIn(eq1);
    });
    s.step('Eq. 157 adds a second stream. Documents drawn from the pretraining corpus are scored by the ordinary next-token log-likelihood under the same policy, and that term is added with weight <span class="c-u">γ</span>. It rewards the policy for staying a good language model of text it did not generate.', t => {
      t.fadeIn([ptLab, pt[0]]).draw(ptA[0], { dur: 0.4 }).fadeIn(pt[1]).then().draw(ptA[1], { dur: 0.4 }).fadeIn(pt[2]);
    });
    s.step('One update uses both. InstructGPT computed the PPO gradients and the pretraining gradients in consecutive passes and accumulated them in the same buffer.', t => {
      t.draw(jA, { dur: 0.5 }).fadeIn(J).then(0.1).indicate(J);
      t.to(eq1, { opacity: 0 }, { dur: 0.2 }).then().set(eq1, { text: 'J(θ) = E[ r_{θ} − λ r_{reg} ] + γ E_{x ~ pretrain} [ log π_{RL,θ}(x) ]' }).fadeIn(eq1);
    });
    s.step('The settings in Ouyang et al. (2022, appendix C): KL coefficient β = 0.02, pretraining coefficient γ = 27.8, and eight times as many pretraining examples as RL episodes. Raising β alone, even to 2.0, did not repair the regressions on public NLP benchmarks; γ ≥ 20 did.', t => {
      t.set(ig, { text: 'InstructGPT “PPO-ptx”:  β = 0.02,  γ = 27.8,  8 × as many pretraining examples as RL episodes' }).fadeIn(ig);
      t.set(ig2, { text: 'β raised 100-fold to 2.0 with γ = 0: regressions not fixed.   γ ≥ 20: recovered (1.3B model)' }).fadeIn(ig2, { delay: 0.3 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: DPO + NLL (eq. 158-159)
  function sceneDpoNll() {
    const N = D.dponll; if (!N) return;
    const s = new Scene('#s-dponll');
    const beta = N.beta, alpha = N.alpha, len = N.len, refw = -61, refl = -61;
    const X = v => 120 + (v + 95) / 40 * 740;           // log-prob axis −95 … −55
    const lanes = { w: 150, l: 250 };
    const axis = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5;
      for (const y of [lanes.w, lanes.l]) { ctx.beginPath(); ctx.moveTo(X(-95), y); ctx.lineTo(X(-55), y); ctx.stroke(); }
      for (let v = -95; v <= -55; v += 5) { ctx.beginPath(); ctx.moveTo(X(v), lanes.l); ctx.lineTo(X(v), lanes.l + 5); ctx.stroke(); drawRich(ctx, '−' + Math.abs(v), X(v), lanes.l + 20, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' }); }
      drawRich(ctx, 'log-probability of the whole completion (c, y)', X(-75), lanes.l + 44, { size: 14, font: 'sans', color: C.GREY_C, align: 'center' });
      drawRich(ctx, 'winner', 100, lanes.w, { size: 16, font: 'sans', color: COL.good, align: 'right' });
      drawRich(ctx, 'loser', 100, lanes.l, { size: 16, font: 'sans', color: COL.bad, align: 'right' });
    }, { opacity: 0 });
    const tick = y => s.line(hidden({ x1: X(-61), x2: X(-61), y1: y - 16, y2: y + 16, color: COL.ref, width: 3 }));
    const refT = [tick(lanes.w), tick(lanes.l)];
    const refLab = T(s, { x: X(-61) + 8, y: (lanes.w + lanes.l) / 2, align: 'left', text: 'log P_{ref} = −61 (both)', font: 'math', size: 15, color: COL.ref });
    const dot = (y, col) => s.custom((ctx, p) => { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(X(p.v), y, 9, 0, 2 * Math.PI); ctx.fill(); drawRich(ctx, String(p.v).replace('-', '−'), X(p.v), y - 24, { size: 15, font: 'sans', color: col, align: 'center' }); }, { v: -60, opacity: 0 });
    const pw = dot(lanes.w, COL.good), pl = dot(lanes.l, COL.bad);
    const rowY = [345, 385, 425, 470];
    const labs = ['β × margin of log-ratios', 'DPO term  −log σ(β × margin)', `NLL term  −log P_{θ}(c^{w}, y^{w}) / ${len}`, 'total, α = 1'];
    const L = labs.map((t, i) => T(s, { x: 470, y: rowY[i], text: t, align: 'right', size: 16, font: i === 2 ? 'sans' : 'sans', color: [COL.kl, C.GREY_A, COL.good, C.WHITE][i] }));
    const V = range(4).map(i => T(s, { x: 500, y: rowY[i], text: '', align: 'left', size: 18, font: 'mono', color: [COL.kl, C.GREY_A, COL.good, C.WHITE][i] }));
    const rule = s.line(hidden({ x1: 220, x2: 700, y1: 448, y2: 448, color: C.GREY_D, width: 1 }));
    const calc = (lw, ll) => { const h = beta * ((lw - refw) - (ll - refl)); const dpo = Math.log(1 + Math.exp(-h)); const nll = -lw / len; return { h, dpo, nll, tot: dpo + alpha * nll }; };
    const show = (t, c) => { t.set(V[0], { text: c.h.toFixed(3) }).set(V[1], { text: c.dpo.toFixed(4) }).set(V[2], { text: c.nll.toFixed(4) }).set(V[3], { text: c.tot.toFixed(4) }); };
    const c0 = calc(N.cases[0].lw, N.cases[0].ll), c1 = calc(-90, -92), c2 = calc(N.cases[1].lw, N.cases[1].ll);
    const head = T(s, { x: 480, y: 30, text: 'one preference pair, reasoning c and answer y, 60 tokens', size: 16 });

    s.step(`One pair. Under the policy the winner has log-probability ${fx(N.cases[0].lw, 0)} and the loser ${fx(N.cases[0].ll, 0)}; the <span class="c-t">reference</span> gives both −61. The DPO term sees only the difference of the two log-ratios: β × margin = ${c0.h.toFixed(2)}, loss ${c0.dpo.toFixed(4)}.`, t => {
      t.fadeIn([head, axis, refT, refLab]).set(pw, { v: N.cases[0].lw }).set(pl, { v: N.cases[0].ll }).fadeIn([pw, pl]);
      show(t, c0); t.fadeIn([L, V, rule], { lag: 0.05 });
    });
    s.step(`Lower both log-probabilities by 30. The winner is now e<sup>30</sup> times less likely, and the DPO term has not changed: ${c1.dpo.toFixed(4)}. Only the length-normalised NLL term of eq. 159 notices, rising from ${c0.nll.toFixed(2)} to ${c1.nll.toFixed(2)} per token.`, t => {
      t.to(pw, { v: -90 }, { dur: 1.0 }).to(pl, { v: -92 }, { dur: 1.0 }).then(); show(t, c1); t.indicate([V[2], V[3]]);
    });
    s.step(`A pattern reported in practice (Pang et al., 2024): training widens the margin (β × margin ${c2.h.toFixed(2)}, DPO term down to ${c2.dpo.toFixed(4)}) while the winner also falls, by 6 nats in this illustration. The NLL term grows by ${(c2.nll - c0.nll).toFixed(2)} and its gradient pushes the winner’s probability back up; α sets how hard.`, t => {
      t.to(pw, { v: N.cases[1].lw }, { dur: 1.0 }).to(pl, { v: N.cases[1].ll }, { dur: 1.0 }).then(); show(t, c2); t.indicate(V[1]);
    });
    s.step(`Takeaway (§15.1): regularization in RLHF constrains policy updates in distribution space rather than parameter space alone.`, t => { t.wait(0.2); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: the margin loss (eq. 160)
  function sceneMargin() {
    const M = D.margin; if (!M) return;
    const s = new Scene('#s-margin');
    const A = axes(s, { x: 110, y: 50, w: 560, h: 380, xr: [-2, 5], yr: [0, 3.5], xticks: [-2, -1, 0, 1, 2, 3, 4, 5], yticks: [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5],
      xlabel: 'r_{θ}(y_{c}|x) − r_{θ}(y_{r}|x)', ylabel: 'loss', size: 14 });
    const f = m => x => -Math.log(1 / (1 + Math.exp(-(x - m))));
    const ms = [{ m: 0, c: C.GREY_B, lab: 'no margin' }, { m: 1 / 3, c: '#B892D6', lab: 'm = 1/3, slightly better' }, { m: 2 / 3, c: '#CAA3E8', lab: 'm = 2/3, better' }, { m: 1, c: '#E2CCF3', lab: 'm = 1, significantly better' }, { m: 3, c: C.PINK, lab: 'm = 3, large-margin variant' }];
    const curves = ms.map(o => A.curve(f(o.m), { color: o.c, width: o.m === 0 ? 2.5 : 2.2 }));
    const dots = ms.map(o => A.dot({ vx: M.gap, vy: f(o.m)(M.gap), color: o.c, r: 7 }));
    const vl = A.vline(M.gap, { color: COL.now, dash: [5, 5], label: 'score gap 1.5' });
    const leg = ms.map((o, i) => T(s, { x: 700, y: 90 + i * 34, text: '', align: 'left', size: 15, color: o.c }));
    const legText = (o, i) => `${o.lab}: ${[M.small[3], M.small[2], M.small[1], M.small[0], M.large[0]][i].toFixed(3)}`;

    s.step('The plain reward-model loss −log σ(<i>r<sub>c</sub></i> − <i>r<sub>r</sub></i>) against the gap between the two scores. A pair whose chosen answer already scores 1.5 higher costs 0.201 and pushes the scores apart only weakly.', t => {
      t.fadeIn(A.frame).set(curves[0], { opacity: 1 }).to(curves[0], { u: 1 }, { dur: 1.0 }).fadeIn([vl, dots[0]]);
      t.set(leg[0], { text: legText(ms[0], 0) }).fadeIn(leg[0]);
    });
    s.step('Llama 2 subtracts a margin <span class="c-u"><i>m</i></span> that depends on how strongly the annotator preferred the chosen answer. The curve slides right by <i>m</i>: the same pair now costs more, so the model is pushed to separate it further.', t => {
      [1, 2, 3].forEach((i, k) => { t.set(curves[i], { opacity: 1 }).to(curves[i], { u: 1 }, { dur: 0.8, delay: k * 0.3 }).fadeIn(dots[i], { delay: k * 0.3 + 0.6 }); t.set(leg[i], { text: legText(ms[i], i) }).fadeIn(leg[i], { delay: k * 0.3 + 0.6 }); });
    });
    s.step(`Llama 2 tried a second, larger set of margins: 3, 2, 1 and 0. For a “significantly better” pair at a gap of 1.5 the loss is now ${M.large[0].toFixed(3)}. Pairs rated “negligibly better or unsure” keep <i>m</i> = 0 and the plain loss.`, t => {
      t.set(curves[4], { opacity: 1 }).to(curves[4], { u: 1 }, { dur: 1.0 }).fadeIn(dots[4]).set(leg[4], { text: legText(ms[4], 4) }).fadeIn(leg[4]);
    });
    s.step(`Takeaway (§15.2): forward KL encourages mass-covering behavior across reference modes, while reverse KL sharpens probability onto high-reward modes.`, t => { t.wait(0.2); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: SFT memorises, RL generalises (Chu et al., 2025)
  function sceneChu() {
    const s = new Scene('#s-chu');
    const card = (x, y, t) => s.cell(hidden({ x, y, w: 62, h: 86, radius: 7, text: t, font: 'serif', textSize: 28, stroke: C.GREY_A, textColor: C.WHITE, fill: '#14171f', fillOpacity: 1 }));
    const hand = ['K', '5', '2', '7'].map((t, i) => card(60 + i * 76, 80, t));
    const tgt = T(s, { x: 210, y: 52, text: 'GeneralPoints: make 24 from four cards', size: 16 });
    const rule = T(s, { x: 210, y: 200, text: '', size: 16, color: C.GREY_A });
    const sol = T(s, { x: 210, y: 240, text: '', size: 20, font: 'math', color: C.WHITE });
    const sol2 = T(s, { x: 210, y: 280, text: '', size: 17, font: 'math', color: COL.bad });
    const sol3 = T(s, { x: 210, y: 320, text: '', size: 17, font: 'math', color: COL.good });
    const X0 = 560, y0 = 430, unit = 2.9;
    const vals = [{ k: 'base', v: 80.8, c: C.GREY_B }, { k: 'after RL', v: 91.8, c: COL.pol }, { k: 'after SFT', v: 1.3, c: COL.bad }];
    const bars = vals.map((o, i) => bar(s, { x: X0 + i * 120, y0, w: 70, unit, v: o.v, color: o.c, label: q => q.toFixed(1) + '%', size: 16 }));
    const blab = vals.map((o, i) => T(s, { x: X0 + i * 120 + 35, y: y0 + 20, text: o.k, size: 15, color: o.c }));
    const btitle = T(s, { x: X0 + 155, y: 56, text: 'V-IRL, language only: out-of-distribution per-step accuracy', size: 15 });
    const bsub = T(s, { x: X0 + 155, y: 82, text: 'train: “go north”;  test: “turn left”', size: 15, color: C.GREY_B });
    const base = s.line(hidden({ x1: X0 - 10, x2: X0 + 330, y1: y0, y2: y0, color: C.GREY_C, width: 1.5 }));
    const src = T(s, { x: 480, y: 515, text: 'numbers reported by Chu et al. (2025), quoted in the book; not re-measured here', size: 14, color: C.GREY_C });

    s.step('The first environment of Chu et al. (2025). Four cards, combine their values with + − × ÷ to make 24. In training, the face cards J, Q and K all count as 10.', t => {
      t.fadeIn([tgt, hand], { lag: 0.05 }).set(rule, { text: 'training rule: J = Q = K = 10' }).fadeIn(rule);
      t.set(sol, { text: 'training answer: 10 + 5 + 2 + 7 = 24' }).fadeIn(sol);
    });
    s.step('The out-of-distribution test changes the rule: J = 11, Q = 12, K = 13. The same hand needs a different expression. A model that memorised “K is 10” writes the old one and misses.', t => {
      t.to(rule, { opacity: 0 }, { dur: 0.2 }).then().set(rule, { text: 'test rule: J = 11, Q = 12, K = 13', color: C.YELLOW_D }).fadeIn(rule).indicate(hand[0]);
      t.set(sol2, { text: 'memorised: 13 + 5 + 2 + 7 = 27 ✗' }).fadeIn(sol2).then(0.2).set(sol3, { text: 'rule learned: 13 × 2 − 7 + 5 = 24 ✓' }).fadeIn(sol3);
    });
    s.step('The second environment, V-IRL, is street navigation from instructions. Training uses absolute directions; the test switches to relative ones. The base model already manages 80.8% of steps out of distribution.', t => {
      t.fadeIn([btitle, bsub, base, bars[0], blab[0]]).fadeIn(src);
    });
    s.step('After training on the same task, RL raised that to 91.8%. SFT dropped it to 1.3%: it did more than fail to transfer, it destroyed what the base model could already do, collapsing to a lookup from instruction phrases to absolute directions.', t => {
      t.fadeIn([bars[1], blab[1]]).then(0.3).fadeIn([bars[2], blab[2]]).then(0.1).indicate(blab[2]);
    });
    s.step(`Takeaway (§15.3): per-token KL estimators vary in bias and variance; non-negative Bregman estimators prevent negative Monte Carlo spikes.`, t => { t.wait(0.2); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: the tilted optimum (eq. 162-165)
  function sceneTilt() {
    const G = D.tilt; if (!G) return;
    const s = new Scene('#s-tilt');
    const n = 6, cx = i => 130 + i * 112, y0 = 360, unit = 290, bw = 54;
    const w = G.pi_ref.map((p, i) => p * Math.exp(G.r[i] / G.beta));
    const B = G.pi_ref.map((v, i) => bar(s, { x: cx(i) - 46, y0, w: 44, unit, v, color: COL.ref, label: q => q.toFixed(3), size: 14 }));
    const P = G.pi_ex.map((v, i) => bar(s, { x: cx(i) + 2, y0, w: 44, unit, v, color: COL.pol, label: q => q.toFixed(2), size: 13 }));
    const base = s.line(hidden({ x1: 70, x2: 790, y1: y0, y2: y0, color: C.GREY_C, width: 1.5 }));
    const lab = range(n).map(i => T(s, { x: cx(i), y: y0 + 20, text: `y_{${i + 1}}`, font: 'math', size: 18, color: C.GREY_A }));
    const rlab = G.r.map((v, i) => T(s, { x: cx(i), y: y0 + 50, text: 'r = ' + fx(v, 1), size: 15, color: COL.r }));
    const mult = G.r.map((v, i) => T(s, { x: cx(i), y: y0 + 78, text: '× ' + Math.exp(v / G.beta).toFixed(2), size: 14, color: COL.r }));
    const head = T(s, { x: 480, y: 28, text: '', size: 18, font: 'math', color: C.WHITE });
    const side = T(s, { x: 945, y: 150, text: '', size: 17, align: 'right', font: 'math', color: C.WHITE });
    const side2 = T(s, { x: 945, y: 182, text: '', size: 15, align: 'right', color: C.GREY_B });
    const side3 = T(s, { x: 945, y: 214, text: '', size: 15, align: 'right', color: C.GREY_B });
    const foot = T(s, { x: 480, y: 500, text: '', size: 16, color: C.GREY_A });

    s.step(`Six possible completions of one prompt. The <span class="c-t">reference π<sub>ref</sub></span> spreads its probability over them, and each has a <span class="c-r">reward</span>. Use β = ${G.beta}.`, t => {
      t.fadeIn([base, lab]).fadeIn(B, { lag: 0.05 }).fadeIn(rlab, { lag: 0.05 });
      t.set(head, { text: 'max_{π} E_{y~π}[ r ] − β KL(π ‖ π_{ref})' }).fadeIn(head);
    });
    s.step('The derivation of eq. 163–164 says the best policy is the reference tilted by the reward: multiply each probability by exp(<i>r</i>/β). High-reward completions grow, the others shrink. The bars no longer sum to 1.', t => {
      t.fadeIn(mult, { lag: 0.05 }).then(0.2);
      B.forEach((b, i) => t.to(b, { v: w[i], color: C.GREY_A }, { dur: 0.9 }));
      t.then().set(side, { text: 'Σ = Z(x) = ' + G.Z.toFixed(4) }).fadeIn(side);
    });
    s.step(`Divide by their sum <i>Z</i>(<i>x</i>) = ${G.Z.toFixed(4)}, the partition function, and you have eq. 165, π<sub>*</sub>. Completion 3 rises from 0.15 to ${G.pistar[2].toFixed(3)}. Completion 6, the only one with negative reward, falls from 0.04 to ${G.pistar[5].toFixed(3)}. Nothing goes to zero: the KL term keeps every completion the reference allows.`, t => {
      B.forEach((b, i) => t.to(b, { v: G.pistar[i], color: C.WHITE }, { dur: 0.9 }));
      t.to(head, { opacity: 0 }, { dur: 0.2 }).then().set(head, { text: 'π_{*}(y|x) = π_{ref}(y|x) exp( r(x,y)/β ) / Z(x)' }).fadeIn(head);
      t.set(side2, { text: `under π*: E[r] = ${G.Er.toFixed(4)}, KL = ${G.KL.toFixed(4)}` }).set(side3, { text: `J = ${G.J.toFixed(4)} = β log Z` }).fadeIn([side2, side3]);
    });
    s.step(`Now take some other policy <span class="c-q">π</span>. Its objective is J = ${G.J_ex.toFixed(4)}, below the optimum. The book’s identity says KL(π ‖ π<sub>*</sub>) = (β log <i>Z</i> − J)/β = (${G.betalogZ.toFixed(4)} − ${G.J_ex.toFixed(4)})/${G.beta} = ${G.KL_ex_star.toFixed(4)}. Maximising J and minimising this reverse KL are the same problem. (Checked on 1,000 random policies: residual ${G.resid}.)`, t => {
      t.fadeIn(P, { lag: 0.05 });
      t.set(foot, { text: `KL(π ‖ π*) = ${G.KL_ex_star.toFixed(4)}  =  (β log Z − J(π)) / β` }).fadeIn(foot);
    });
    s.step(`Takeaway (§15.4): clipping importance ratios and bounding KL divergence act together as trust-region guards during multi-epoch policy updates.`, t => { t.wait(0.2); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 9: Figure 46 re-run (Chen et al., 2025)
  function sceneForget() {
    const F = D.fig46; if (!F || !F.runs.fwd_hi) return;
    const s = new Scene('#s-forget');
    const its = ['0', '25', '50', '100', '200'];
    const xs = F.x, tg = F.target;
    const panels = [{ key: 'fwd_hi', y: 52, title: 'forward KL (SFT analogue), learning rate 0.15', col: COL.bad }, { key: 'pg', y: 300, title: 'reverse KL (REINFORCE analogue), learning rate 0.01', col: COL.pol }];
    const H = 170;
    const P = panels.map(p => {
      const A = axes(s, { x: 90, y: p.y, w: 640, h: H, xr: [-8, 8], yr: [0, 0.34], xticks: [-6, -3, 0, 3, 6], yticks: [0, 0.1, 0.2, 0.3], size: 13 });
      const run = F.runs[p.key];
      const curve = s.custom((ctx, q) => {
        const k = Math.max(0, Math.min(its.length - 1, q.k)), i0 = Math.floor(k), i1 = Math.min(its.length - 1, i0 + 1), f = k - i0;
        const a = run.snaps[its[i0]], b = run.snaps[its[i1]];
        const yv = j => { const o = a.old[j] * (1 - f) + b.old[j] * f, nw = a.new[j] * (1 - f) + b.new[j] * f; return [o, nw]; };
        ctx.save(); ctx.beginPath(); ctx.rect(90, p.y - 4, 640, H + 8); ctx.clip();
        // the old component, filled faintly, so its loss of mass is visible
        ctx.fillStyle = C.BLUE; ctx.globalAlpha *= 0.18; ctx.beginPath(); ctx.moveTo(A.X(xs[0]), A.Y(0));
        xs.forEach((x, j) => ctx.lineTo(A.X(x), A.Y(yv(j)[0]))); ctx.lineTo(A.X(xs[xs.length - 1]), A.Y(0)); ctx.closePath(); ctx.fill(); ctx.globalAlpha /= 0.18;
        ctx.strokeStyle = C.BLUE; ctx.lineWidth = 2.6; ctx.beginPath();
        xs.forEach((x, j) => { const [o, nw] = yv(j); const X = A.X(x), Y = A.Y(o + nw); if (j) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }); ctx.stroke(); ctx.restore();
      }, { k: 0, opacity: 0 });
      const target = s.custom(ctx => {
        ctx.strokeStyle = C.WHITE; ctx.lineWidth = 1.6; ctx.setLineDash([6, 5]); ctx.beginPath();
        xs.forEach((x, j) => { const X = A.X(x), Y = A.Y(tg[j]); if (j) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }); ctx.stroke(); ctx.setLineDash([]);
      }, { opacity: 0 });
      const title = T(s, { x: 410, y: p.y - 18, text: p.title, size: 15, color: p.col });
      const it = T(s, { x: 745, y: p.y + 20, text: 'iteration 0', size: 15, align: 'left', color: C.GREY_A });
      const d1 = T(s, { x: 745, y: p.y + 52, text: '', size: 15, align: 'left', color: C.GREY_A });
      const d2 = T(s, { x: 745, y: p.y + 80, text: '', size: 15, align: 'left', color: C.GREY_A });
      const d3 = T(s, { x: 745, y: p.y + 108, text: '', size: 15, align: 'left', color: C.GREY_A });
      return { A, run, curve, target, title, it, d1, d2, d3 };
    });
    const leg = [T(s, { x: 745, y: 250, text: '— policy π_{θ}', size: 14, align: 'left', color: C.BLUE }), T(s, { x: 745, y: 272, text: '- - optimal π*', size: 14, align: 'left', color: C.WHITE })];
    const showAt = (t, k) => P.forEach(Q => {
      const sn = Q.run.snaps[its[k]];
      t.set(Q.it, { text: 'iteration ' + its[k] }).set(Q.d1, { text: 'old-mode weight ' + sn.params[0].toFixed(2) })
        .set(Q.d2, { text: 'old overlap ' + (sn.drop >= 0 ? '+' : '−') + Math.abs(sn.drop).toFixed(3) }).set(Q.d3, { text: 'new overlap +' + sn.gain.toFixed(3) });
    });
    const sn = (key, it) => F.runs[key].snaps[it];
    const S = F.summary;

    s.step('The setting of the book’s Figure 46, re-run from the paper’s own settings. The <span class="c-q">policy</span> has an old mode near −3.5 (prior knowledge, weight 0.75) and a small new mode near 0.5. The dashed target keeps the old mode and wants the new one at 3.5. Both panels start from the same policy.', t => {
      P.forEach(Q => { t.fadeIn([Q.A.frame, Q.target, Q.curve, Q.title, Q.it]); }); t.fadeIn(leg);
    });
    s.step(`Twenty-five updates. Forward KL is fitted to samples of the target’s new mode, where the policy has almost no density: its new mode stretches out to cover them (width ${sn('fwd_hi', '25').params[4].toFixed(1)}) and the mixture weight starts moving off the old mode. Reverse KL samples from the policy’s own new mode and slides it right, keeping its width (${sn('pg', '25').params[4].toFixed(2)}).`, t => {
      P.forEach(Q => t.to(Q.curve, { k: 1 }, { dur: 1.4 })); showAt(t, 1); t.fadeIn(P.flatMap(Q => [Q.d1, Q.d2, Q.d3]));
    });
    s.step(`By iteration 100 forward KL has reached the target (new-mode overlap +${sn('fwd_hi', '100').gain.toFixed(2)}) and taken weight from the old mode: ${sn('fwd_hi', '100').params[0].toFixed(2)} instead of 0.75. Reverse KL is still travelling, its old mode nearly untouched (${sn('pg', '100').params[0].toFixed(2)}).`, t => {
      P.forEach(Q => t.to(Q.curve, { k: 3 }, { dur: 1.6 })); showAt(t, 3);
    });
    s.step(`Iteration 200. Forward KL keeps draining the old mode (weight ${sn('fwd_hi', '200').params[0].toFixed(2)}, old-mode overlap ${fx(sn('fwd_hi', '200').drop, 2)}); reverse KL has arrived with the old mode at ${sn('pg', '200').params[0].toFixed(2)} (overlap ${fx(sn('pg', '200').drop, 2)}). At the moment each first reached new-mode overlap 0.9, the paper’s stopping point, the old-mode change was ${fx(S.fwd_hi.drop90_med, 3)} and ${fx(S.pg.drop90_med, 3)} (medians of 10 seeds).`, t => {
      P.forEach(Q => t.to(Q.curve, { k: 4 }, { dur: 1.4 })); showAt(t, 4);
    });
    s.step(`Takeaway (§15.5): mixing pretraining or SFT gradients into post-training mitigates catastrophic forgetting on foundational knowledge benchmarks.`, t => { t.wait(0.2); });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch15]', fn.name, e); } };
  [scenePenalty, sceneKL, sceneListing, scenePtx, sceneDpoNll, sceneMargin, sceneChu, sceneTilt, sceneForget].forEach(run);
})();
