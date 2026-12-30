/* Lambert, RLHF, Chapter 11 (Preference data) — scenes. Interactive and measured figures are in ch11-widgets.js.
 * Measured numbers come from window.CH11 (assets/ch11-data.js, written by checks/ch11_preference_data.py). */
(function () {
  'use strict';
  const { Scene, C, axes, rng, drawRich, arrowTo } = Companion;
  const D = window.CH11 || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const pc = v => (100 * v).toFixed(1) + '%';

  // The colour key of the whole companion: one colour per quantity.
  const COL = { pol: C.BLUE, ref: C.TEAL, r: C.GOLD, A: C.ORANGE, V: C.MAROON_A, kl: C.PURPLE_A, yc: C.GREEN, yr: C.RED,
    samp: C.PINK, cur: C.YELLOW, grey: C.GREY_C, mask: C.GREY_B, hid: C.GREY_A };

  const boxer = s => (p, col) => s.cell(hidden(Object.assign({ radius: 8, font: 'sans', textSize: 16, stroke: col, textColor: col, lineWidth: 2 }, p)));
  const label = (s, p) => s.text(hidden(Object.assign({ size: 15, font: 'sans', color: C.GREY_A }, p)));
  const arrow = (s, p) => s.arrow(hidden(Object.assign({ color: C.GREY_B, width: 2, headSize: 10 }, p)));

  // ------------------------------------------------------------------ scene 1: two samples, one verdict, one record
  function sceneRecord() {
    const s = new Scene('#s-record');
    const box = boxer(s);
    const prompt = box({ x: 30, y: 46, w: 250, h: 58, text: 'prompt x: “What is 17 × 24?”', textSize: 16 }, C.GREY_A);
    const policy = box({ x: 330, y: 40, w: 200, h: 70, text: 'policy π_{θ}', font: 'math', textSize: 24 }, COL.pol);
    const pTag = label(s, { x: 430, y: 128, text: 'the current checkpoint (after SFT)', size: 14, color: C.GREY_C, align: 'center' });
    const ys = [
      box({ x: 570, y: 20, w: 370, h: 52, text: '17 × 24 = 340 + 68 = 408', font: 'mono', textSize: 16 }, COL.samp),
      box({ x: 570, y: 90, w: 370, h: 52, text: '17 × 24 = 418', font: 'mono', textSize: 16 }, COL.samp),
    ];
    const yLab = [label(s, { x: 584, y: 46, text: 'y_{1}', font: 'math', size: 20, color: COL.samp }),
      label(s, { x: 584, y: 116, text: 'y_{2}', font: 'math', size: 20, color: COL.samp })];
    const a1 = arrow(s, { x1: 282, y1: 75, x2: 326, y2: 75 });
    const a2 = [arrow(s, { x1: 532, y1: 66, x2: 566, y2: 50 }), arrow(s, { x1: 532, y1: 84, x2: 566, y2: 110 })];
    const judge = box({ x: 570, y: 172, w: 370, h: 50, text: 'labeler: which of the two is better?', textSize: 16 }, C.GREY_A);
    const verdict = [label(s, { x: 950, y: 46, text: '', size: 15, color: COL.yc, align: 'right' }), label(s, { x: 950, y: 116, text: '', size: 15, color: COL.yr, align: 'right' })];
    // the record
    const recY = 268, recL = ['{', '  "prompt":   [user: "What is 17 × 24?"],', '  "chosen":   [assistant: "17 × 24 = 340 + 68 = 408"],', '  "rejected": [assistant: "17 × 24 = 418"]', '}'];
    const recCol = [C.GREY_B, C.GREY_A, COL.yc, COL.yr, C.GREY_B];
    const rec = recL.map((t, i) => s.text(hidden({ x: 40, y: recY + i * 30, text: t, size: 16, font: 'mono', color: recCol[i] })));
    const recTag = label(s, { x: 40, y: recY - 30, text: 'one preference record', size: 15, color: C.GREY_C });
    const rm = box({ x: 640, y: 300, w: 300, h: 58, text: 'reward model r_{θ}: −log σ(r_{c} − r_{r})', font: 'math', textSize: 18 }, COL.r);
    const dpo = box({ x: 640, y: 386, w: 300, h: 58, text: 'or the policy directly: DPO (Ch. 8)', textSize: 16 }, COL.pol);
    const a3 = [arrow(s, { x1: 590, y1: 330, x2: 636, y2: 329 }), arrow(s, { x1: 590, y1: 350, x2: 636, y2: 412 })];
    const note = label(s, { x: 480, y: 500, text: '', size: 17, color: C.GREY_A, align: 'center' });

    s.step('A prompt goes to the policy being trained, and the policy samples two completions of it. Because both come from the model that will be trained next, the pair is <b>on-policy</b>.', t => {
      t.fadeIn([prompt, a1, policy, pTag]).then(0.1).fadeIn(a2).fadeIn(ys, { lag: 0.15 }).fadeIn(yLab, { lag: 0.15 });
    });
    s.step('A person, or an AI judge, reads both and says which is better. Picking the better of two is far easier than writing the best answer from scratch, which is the book’s reason this data works so well.', t => {
      t.fadeIn(judge).then(0.2);
      t.to(ys[0], { stroke: COL.yc, textColor: COL.yc }, { dur: 0.5 }).to(ys[1], { stroke: COL.yr, textColor: COL.yr }, { dur: 0.5 });
      t.set(verdict[0], { text: '' }).to(yLab[0], { color: COL.yc }).to(yLab[1], { color: COL.yr });
      t.set(yLab[0], { text: 'y_{c}' }).set(yLab[1], { text: 'y_{r}' });
    });
    s.step('The verdict is stored as one record: the prompt, the <span class="c-n">chosen</span> completion and the <span class="c-bad">rejected</span> one. Nothing says how good either answer is, only which of the two won.', t => {
      t.fadeIn(recTag).fadeIn(rec, { lag: 0.12 });
    });
    s.step('Records like this train a <span class="c-r">reward model</span> with the Bradley-Terry loss of Chapter 5, or the policy itself with a direct-alignment loss such as DPO (Chapter 8).', t => {
      t.fadeIn(a3, { lag: 0.1 }).fadeIn([rm, dpo], { lag: 0.15 });
    });
    s.step('The chosen answer is the better of the two shown, not a correct one. Here both are wrong: the first has the right method and one slip (17 × 4 is 68, not 78). The record is still useful, because it teaches the direction “more like this one”.', t => {
      t.to(ys, { opacity: 0 }, { dur: 0.25 }).to(rec.slice(2, 4), { opacity: 0 }, { dur: 0.25 }).then();
      t.set(ys[0], { text: '17 × 24 = 340 + 78 = 418' }).set(ys[1], { text: '17 × 24 = 398' });
      t.set(rec[2], { text: '  "chosen":   [assistant: "17 × 24 = 340 + 78 = 418"],' }).set(rec[3], { text: '  "rejected": [assistant: "17 × 24 = 398"]' });
      t.fadeIn(ys, { lag: 0.1 }).fadeIn(rec.slice(2, 4), { lag: 0.1 });
      t.set(note, { text: 'both answers are wrong (408 is right): chosen means better, not correct' }).fadeIn(note);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: on-policy pairs
  function sceneOnPolicy() {
    const O = D.onpolicy; if (!O) throw new Error('CH11.onpolicy missing');
    const s = new Scene('#s-onpolicy');
    const A = axes(s, { x: 96, y: 34, w: 560, h: 410, xr: [-3.4, 2.6], yr: [-2, 2], xticks: [-3, -2, -1, 0, 1, 2], yticks: [-2, -1, 0, 1, 2],
      xlabel: 'competence c', ylabel: 'style s', ylabelGap: 44 });
    const rstar = (c, sv) => 3 * Math.tanh(c) + sv;
    // contours of the true reward: s = k - 3 tanh(c)
    const contours = s.custom((ctx) => {
      ctx.save(); ctx.beginPath(); ctx.rect(A.X(-3.4), A.Y(2), A.X(2.6) - A.X(-3.4), A.Y(-2) - A.Y(2)); ctx.clip();
      for (let k = -4; k <= 5; k++) {
        ctx.strokeStyle = C.GOLD_E; ctx.globalAlpha = 0.55; ctx.lineWidth = 1.3; ctx.beginPath();
        for (let i = 0; i <= 120; i++) { const c = -3.4 + 6 * i / 120, sv = k - 3 * Math.tanh(c); if (i) ctx.lineTo(A.X(c), A.Y(sv)); else ctx.moveTo(A.X(c), A.Y(sv)); }
        ctx.stroke();
      }
      ctx.restore();
      drawRich(ctx, 'true reward r* = 3 tanh(c) + s', A.X(-3.3), A.Y(1.86), { size: 14, font: 'sans', color: C.GOLD });
      drawRich(ctx, '(gold lines: equal r*)', A.X(-3.3), A.Y(1.62), { size: 13, font: 'sans', color: C.GOLD_E });
    }, { opacity: 0 });
    const dot = (p, col, r) => s.custom((ctx, q) => { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(A.X(p[0]), A.Y(p[1]), r, 0, 2 * Math.PI); ctx.fill(); }, { opacity: 0 });
    const poolD = O.pool_pts.map(p => dot(p, COL.ref, 5));
    const polD = O.pol_pts.map(p => dot(p, COL.pol, 5));
    const seg = (p, q) => s.custom((ctx) => { ctx.strokeStyle = C.GREY_A; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(A.X(p[0]), A.Y(p[1])); ctx.lineTo(A.X(q[0]), A.Y(q[1])); ctx.stroke(); }, { opacity: 0 });
    const poolPairs = range(7).map(i => seg(O.pool_pts[2 * i], O.pool_pts[2 * i + 1]));
    const polPairs = range(6).map(i => seg(O.pol_pts[2 * i], O.pol_pts[2 * i + 1]));
    // direction arrows at the centre of the policy cloud, length 1.1 in data units after normalising
    const ctr = [1.6, 0];
    const dirArrow = (w, col, dash, lab, dx, dy) => s.custom((ctx) => {
      const n = Math.hypot(w[0], w[1]), L = 1.05, x2 = ctr[0] + L * w[0] / n, y2 = ctr[1] + L * w[1] / n;
      ctx.setLineDash(dash || []); arrowTo(ctx, A.X(ctr[0]), A.Y(ctr[1]), A.X(x2), A.Y(y2), col, 3, 12); ctx.setLineDash([]);
      drawRich(ctx, lab, A.X(x2) + dx, A.Y(y2) + dy, { size: 14, font: 'sans', color: col, align: dx < 0 ? 'right' : 'left' });
    }, { opacity: 0 });
    const local = O.local_slope_c;
    const trueArr = dirArrow([local, 1], C.WHITE, null, 'true direction here', 8, -12);
    const offArr = dirArrow(O.w_off, COL.r, [7, 5], 'RM from pool pairs', 8, 4);
    const onArr = dirArrow(O.w_on, COL.r, null, 'RM from policy pairs', -10, -12);
    // legend and readouts on the right
    const leg = [label(s, { x: 690, y: 52, text: '● other models (the pool)', color: COL.ref }), label(s, { x: 690, y: 78, text: '● samples of the policy', color: COL.pol })];
    const ro = range(5).map(i => label(s, { x: 690, y: 330 + i * 30, text: '', size: 15 }));
    const n = s.text(hidden({ x: 690, y: 470, text: '', size: 15, font: 'sans', color: C.GREY_A }));
    const n2 = s.text(hidden({ x: 690, y: 496, text: '', size: 15, font: 'sans', color: C.GREY_A }));

    s.step('Each dot is one completion, summarised by two numbers: how competent it is and its style. The <span class="c-r">true reward</span> rises steeply with competence until answers are good, then levels off, while style always counts. The pool of other models spreads across competence; the <span class="c-q">policy</span> is already competent, and its samples differ mostly in style.', t => {
      t.fadeIn(A.frame).fadeIn(contours).then(0.1).fadeIn(poolD, { lag: 0.01 }).fadeIn(polD, { lag: 0.01 }).fadeIn(leg);
    });
    s.step('Off-policy data compares completions from the pool. Its pairs mostly join a weak model to a stronger one, so they teach competence.', t => {
      t.fadeIn(poolPairs, { lag: 0.12 });
    });
    s.step(`A linear reward model fitted to 3,000 pool pairs points <span class="c-r">this way</span>, (${f2(O.w_off[0])}, ${f2(O.w_off[1])}). Where the policy lives, the true reward points mostly up: its slope in competence is only ${f2(local)} there.`, t => {
      t.fadeOut(poolPairs, { dur: 0.3 }).fadeIn([offArr, trueArr]);
      t.set(ro[0], { text: 'fitted on pool pairs:', color: COL.r }).set(ro[1], { text: `  w = (${f2(O.w_off[0])}, ${f2(O.w_off[1])})`, color: COL.r }).fadeIn(ro.slice(0, 2));
    });
    s.step(`But the pairs this reward model must rank during RL are pairs of policy samples, and they differ mostly in style. It orders ${pc(O.acc_off)} of fresh policy pairs the same way as the true reward.`, t => {
      t.fadeIn(polPairs, { lag: 0.1 }).set(ro[2], { text: `  policy pairs ordered right: ${pc(O.acc_off)}`, color: C.GREY_A }).fadeIn(ro[2]);
    });
    s.step(`Fit the same model to 3,000 pairs of policy samples instead. It learns the local direction, (${f2(O.w_on[0])}, ${f2(O.w_on[1])}), and orders ${pc(O.acc_on)} of fresh policy pairs correctly.`, t => {
      t.fadeIn(onArr).set(ro[3], { text: `fitted on policy pairs: ${pc(O.acc_on)}`, color: COL.r }).fadeIn(ro[3]);
    });
    s.step(`The labels on policy pairs are noisy: the two samples are so alike that only ${pc(O.label_agree_policy)} of single labels agree with the true order (${pc(O.label_agree_pool)} for pool pairs). Many noisy labels in the right place beat clean labels in the wrong one.`, t => {
      t.set(n, { text: `single label right: policy pairs ${pc(O.label_agree_policy)}` }).set(n2, { text: `single label right: pool pairs ${pc(O.label_agree_pool)}` }).fadeIn([n, n2]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: interfaces and the records they write
  function sceneInterfaces() {
    const s = new Scene('#s-interfaces');
    const box = boxer(s);
    const tabs = ['Fig. 33 labeling app', 'Fig. 34 in-product A/B', 'Fig. 35 Arena', 'Fig. 36 thumbs', 'Fig. 37 image grid'];
    const tab = tabs.map((t, i) => box({ x: 20 + i * 187, y: 14, w: 177, h: 36, text: t, textSize: 14 }, C.GREY_C));
    const groups = [];
    const bar = (x, y, w, col) => s.cell(hidden({ x, y, w, h: 9, radius: 4, stroke: null, fill: col || C.GREY_D, fillOpacity: 1 }));
    const panel = s.cell(hidden({ x: 20, y: 66, w: 500, h: 400, radius: 10, stroke: C.GREY_D, lineWidth: 1.5 }));
    // a) the labeling app (Bai et al., 2022)
    {
      const g = [];
      g.push(box({ x: 34, y: 80, w: 120, h: 120, text: '', stroke: C.GREY_D }, C.GREY_D));
      g.push(label(s, { x: 44, y: 98, text: 'task 1 of 5', size: 13, color: C.GREY_C }), label(s, { x: 44, y: 160, text: 'comments …', size: 13, color: C.GREY_C }),
        label(s, { x: 44, y: 184, text: 'rating ○○○○○', size: 13, color: C.GREY_C }));
      [100, 120, 140].forEach((y, i) => g.push(bar(170, y, 320 - 40 * i)));
      g.push(box({ x: 170, y: 214, w: 336, h: 74, text: 'A', textSize: 18 }, C.GREY_A), box({ x: 170, y: 298, w: 336, h: 74, text: 'B', textSize: 18 }, C.GREY_A));
      range(8).forEach(i => g.push(s.cell(hidden({ x: 190 + i * 37, y: 388, w: 33, h: 30, radius: 4, text: String(i + 1), font: 'sans', textSize: 14,
        stroke: i === 2 ? COL.cur : C.GREY_C, textColor: i === 2 ? COL.cur : C.GREY_C, fill: COL.cur, fillOpacity: i === 2 ? 0.15 : 0 }))));
      g.push(label(s, { x: 190, y: 436, text: 'A is better', size: 13, color: C.GREY_C }), label(s, { x: 482, y: 436, text: 'B is better', size: 13, color: C.GREY_C, align: 'right' }));
      groups.push({ g, rec: ['"prompt":   the conversation so far', '"chosen":   A', '"rejected": B', '"likert":   3 of 8 (A slightly better)', '"rating":   4 of 5, "comment": …'],
        col: [C.GREY_A, COL.yc, COL.yr, COL.kl, C.GREY_C], note: 'pairwise, with a strength and metadata' });
    }
    // b) in-product A/B (an early ChatGPT beta)
    {
      const g = [];
      g.push(label(s, { x: 270, y: 92, text: 'Which response do you prefer?', size: 16, color: C.GREY_A, align: 'center' }));
      g.push(box({ x: 36, y: 116, w: 228, h: 300, text: '' }, C.GREY_C), box({ x: 278, y: 116, w: 228, h: 300, text: '' }, COL.cur));
      g.push(label(s, { x: 48, y: 136, text: 'Response 1', size: 13, color: C.GREY_C }), label(s, { x: 290, y: 136, text: 'Response 2', size: 13, color: COL.cur }));
      range(9).forEach(i => { g.push(bar(48, 160 + i * 26, 150 + (i * 37) % 50), bar(290, 160 + i * 26, 160 + (i * 23) % 45)); });
      groups.push({ g, rec: ['"prompt":   give me idioms about gambling', '"chosen":   response 2', '"rejected": response 1', '"models":   two beta checkpoints'],
        col: [C.GREY_A, COL.yc, COL.yr, C.GREY_C], note: 'pairwise; near-identical replies, noisy label' });
    }
    // c) Arena
    {
      const g = [];
      g.push(box({ x: 36, y: 86, w: 228, h: 270, text: '' }, C.GREY_C), box({ x: 278, y: 86, w: 228, h: 270, text: '' }, C.GREY_C));
      g.push(label(s, { x: 48, y: 104, text: 'model A (hidden)', size: 13, color: C.GREY_C }), label(s, { x: 290, y: 104, text: 'model B (hidden)', size: 13, color: C.GREY_C }));
      range(8).forEach(i => { g.push(bar(48, 126 + i * 26, 140 + (i * 29) % 60), bar(290, 126 + i * 26, 150 + (i * 31) % 55)); });
      ['A is better', 'B is better', 'Tie', 'Both are bad'].forEach((t, i) => g.push(s.cell(hidden({ x: 36 + i * 120, y: 380, w: 110, h: 40, radius: 6, text: t, font: 'sans', textSize: 14,
        stroke: i === 2 ? COL.cur : C.GREY_C, textColor: i === 2 ? COL.cur : C.GREY_B, fill: COL.cur, fillOpacity: i === 2 ? 0.15 : 0 }))));
      groups.push({ g, rec: ['"model_a":  revealed after the vote', '"model_b":  revealed after the vote', '"winner":   "tie"', '→ a leaderboard (evaluation)'],
        col: [C.GREY_A, C.GREY_A, COL.cur, COL.r], note: 'pairwise with ties; anonymous models' });
    }
    // d) thumbs (Ai2 playground)
    {
      const g = [];
      g.push(box({ x: 36, y: 86, w: 470, h: 280, text: '' }, C.GREY_C));
      g.push(label(s, { x: 50, y: 106, text: 'List 10 of the most interesting cities to visit', size: 14, color: C.GREY_A }));
      range(8).forEach(i => g.push(bar(64, 132 + i * 26, 300 + (i * 41) % 100)));
      g.push(s.cell(hidden({ x: 60, y: 380, w: 92, h: 40, radius: 6, text: 'thumbs up', font: 'sans', textSize: 14, stroke: COL.yc, textColor: COL.yc, fill: COL.yc, fillOpacity: 0.15 })),
        s.cell(hidden({ x: 162, y: 380, w: 110, h: 40, radius: 6, text: 'thumbs down', font: 'sans', textSize: 14, stroke: C.GREY_C, textColor: C.GREY_C })));
      groups.push({ g, rec: ['"prompt":     list 10 cities to visit', '"completion": the one answer shown', '"label":      true (thumbs up)', 'no second answer: unpaired data'],
        col: [C.GREY_A, C.GREY_A, COL.yc, C.GREY_C], note: 'one completion, one direction (KTO)' });
    }
    // e) image grid (Midjourney)
    {
      const g = [];
      g.push(label(s, { x: 270, y: 92, text: 'prompt: a pink muppet playing a synthesizer', size: 14, color: C.GREY_A, align: 'center' }));
      range(4).forEach(i => g.push(s.cell(hidden({ x: 110 + (i % 2) * 164, y: 114 + Math.floor(i / 2) * 164, w: 154, h: 154, radius: 6, text: 'image ' + (i + 1), font: 'sans', textSize: 15,
        stroke: i === 1 ? COL.cur : C.GREY_C, lineWidth: i === 1 ? 3 : 1.5, textColor: i === 1 ? COL.cur : C.GREY_C, fill: C.GREY_D, fillOpacity: 0.35 }))));
      groups.push({ g, rec: ['"prompt":   the image prompt', '"chosen":   image 2 (the one picked)', '"rejected": images 1, 3 and 4', '→ up to 3 pairs, if a pick beats the rest'],
        col: [C.GREY_A, COL.yc, COL.yr, C.GREY_C], note: 'one of four; several implied pairs' });
    }
    const recT = range(5).map(i => s.text(hidden({ x: 548, y: 120 + i * 34, text: '', size: 15, font: 'mono', color: C.GREY_A })));
    const recH = label(s, { x: 548, y: 84, text: 'what the interface writes', size: 15, color: C.GREY_C });
    const recNote = s.text(hidden({ x: 548, y: 330, text: '', size: 16, font: 'sans', color: C.WHITE }));
    const summary = range(5).map(i => s.text(hidden({ x: 548, y: 370 + i * 26, text: '', size: 14, font: 'sans', color: C.GREY_B })));
    const show = (t, k, first) => {
      const G = groups[k];
      if (!first) { t.to(tab, { stroke: C.GREY_C, textColor: C.GREY_C }, { dur: 0.2 }).fadeOut(groups[k - 1].g, { dur: 0.25 }).fadeOut([recT, recNote], { dur: 0.25 }).then(); }
      t.to(tab[k], { stroke: COL.cur, textColor: COL.cur }, { dur: 0.3 }).fadeIn(G.g, { dur: 0.4 });
      recT.forEach((r, i) => t.set(r, { text: G.rec[i] || '', color: G.col[i] || C.GREY_A }));
      t.set(recNote, { text: G.note }).then(0.2).fadeIn(recT, { lag: 0.12 }).fadeIn(recNote);
      t.set(summary[k], { text: `${k + 1}. ${G.note.split(';')[0].split(':')[0]}` }).fadeIn(summary[k], { dur: 0.3 });
    };
    s.step('<b>Fig. 33</b>, Anthropic’s labeling app (Bai et al., 2022). A labeler talks with the model, then compares two candidate replies on an 8-point scale, and may add a rating and a comment. The record is a pair with a strength and some metadata.', t => {
      t.fadeIn([tab, panel, recH]); show(t, 0, true);
    });
    s.step('<b>Fig. 34</b>, a preference request inside a product: two replies from different beta models, and the user picks one. The book’s example shows how close the two can be, so such labels are noisy. The same format serves evaluation as well as training.', t => show(t, 1));
    s.step('<b>Fig. 35</b>, Arena: two anonymous models answer the same prompt and the visitor votes A, B, tie, or both bad. The model names are revealed only afterwards. These votes rank models on a leaderboard.', t => show(t, 2));
    s.step('<b>Fig. 36</b>, thumbs up or down on a single answer. There is no second answer to compare with, so the record is one completion with one direction. Algorithms such as KTO are built for this shape.', t => show(t, 3));
    s.step('<b>Fig. 37</b>, an image generator shows four candidates and the user picks one to keep. That one choice can be read as the picked image beating each of the other three. The same core idea, outside language.', t => show(t, 4));
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: ratings to a pair (UltraFeedback's rule)
  function sceneRatings() {
    const VAR = { ratings: COL.r, top: COL.cur, best: COL.yc, lower: COL.yr, chosen: COL.yc, rejected: COL.yr };
    const s = new Scene('#s-ratings', { code: { title: 'ratings_to_pair, as in UltraFeedback', lang: 'py', vars: VAR, lines: [
      ['1', 'ratings = rate each of the K completions, 1-5'],
      ['2', 'top = max(ratings)'],
      ['3', 'best = [i for i if ratings[i] == top]'],
      ['4', 'lower = [i for i if ratings[i] < top]'],
      ['5', 'if not lower: return None   # no pair'],
      ['6', 'chosen, rejected = choice(best), choice(lower)'],
    ] } });
    const rubric = ['5  excellent: correct, clear, notably helpful', '4  good: correct, clear, useful', '3  okay: acceptable, nothing special', '2  poor: partly correct, confusing', '1  very poor: incorrect or unhelpful'];
    const rub = rubric.map((t, i) => s.text(hidden({ x: 560, y: 70 + i * 28, text: t, size: 14, font: 'sans', color: C.GREY_B })));
    const rubH = label(s, { x: 560, y: 36, text: 'the book’s 1-5 scale (p. 145)', size: 14, color: C.GREY_C });
    const names = ['a', 'b', 'c', 'd'], x0 = 120, bw = 300, rowY = i => 70 + i * 82;
    const comp = names.map((n, i) => s.cell(hidden({ x: 30, y: rowY(i), w: 70, h: 52, radius: 6, text: 'y_{' + n + '}', font: 'math', textSize: 20, stroke: COL.samp, textColor: COL.samp })));
    const barO = names.map((n, i) => s.custom((ctx, p) => {
      ctx.fillStyle = COL.r; ctx.globalAlpha *= 0.35; ctx.fillRect(x0, rowY(i) + 8, bw * p.v / 5, 36); ctx.globalAlpha /= 0.35;
      ctx.strokeStyle = COL.r; ctx.lineWidth = 1.5; ctx.strokeRect(x0, rowY(i) + 8, bw * p.v / 5, 36);
      drawRich(ctx, String(Math.round(p.v)), x0 + bw * p.v / 5 + 14, rowY(i) + 26, { size: 20, font: 'sans', color: COL.r });
    }, { v: 0, opacity: 0 }));
    const tag = names.map((n, i) => s.text(hidden({ x: x0 + bw + 50, y: rowY(i) + 26, text: '', size: 16, font: 'sans', color: C.GREY_A })));
    const topLine = s.line(hidden({ x1: x0 + bw * 4 / 5, x2: x0 + bw * 4 / 5, y1: 60, y2: 400, color: COL.cur, width: 2, dash: [6, 5] }));
    const rec = s.text(hidden({ x: 30, y: 420, text: '', size: 17, font: 'mono', color: C.GREY_A }));
    const rec2 = s.text(hidden({ x: 30, y: 452, text: '', size: 15, font: 'sans', color: C.GREY_C }));
    const R1 = [4, 2, 4, 1], R2 = [3, 3, 3, 3];

    s.step('Four completions of one prompt, each scored on its own on the book’s 1-5 scale. A rating looks at one answer at a time; nothing here compares them yet.', { hl: ['1'], tok: ['ratings'], watch: { ratings: '[4, 2, 4, 1]' } }, t => {
      t.fadeIn([rubH, rub, comp]).then(0.1);
      barO.forEach((b, i) => t.set(b, { v: 0 }).fadeIn(b, { dur: 0.2 }).to(b, { v: R1[i] }, { dur: 0.6, delay: 0.1 * i }));
    });
    s.step('The highest rating is 4, and two completions share it. Either can be the chosen one; the rule picks one at random.', { hl: ['2', '3'], tok: ['top', 'best', 'ratings'], watch: { ratings: '[4, 2, 4, 1]', top: 4, best: '[a, c]' } }, t => {
      t.fadeIn(topLine).then(0.2);
      [0, 2].forEach(i => t.set(tag[i], { text: 'best', color: COL.yc }).fadeIn(tag[i], { dur: 0.3 }).indicate(comp[i]));
    });
    s.step('The candidates for rejected are the completions rated strictly lower: b and d. The other 4 is not lower, so it can never be the rejected one.', { hl: ['4', '5'], tok: ['lower', 'ratings', 'top'], watch: { ratings: '[4, 2, 4, 1]', top: 4, best: '[a, c]', lower: '[b, d]' } }, t => {
      [1, 3].forEach(i => t.set(tag[i], { text: 'lower', color: COL.yr }).fadeIn(tag[i], { dur: 0.3 }));
    });
    s.step('One draw from each set. With the seed in <code>code/ch11_examples.py</code> the pair is c (rated 4) against d (rated 1). The ratings stay in the record as metadata.', { hl: ['6'], tok: ['chosen', 'rejected', 'best', 'lower'], watch: { chosen: 'c', rejected: 'd' } }, t => {
      t.to(comp[2], { stroke: COL.yc, textColor: COL.yc }).to(comp[3], { stroke: COL.yr, textColor: COL.yr });
      t.to([comp[0], comp[1]], { opacity: 0.35 }).to([barO[0], barO[1]], { opacity: 0.35 });
      t.set(tag[2], { text: 'chosen' }).set(tag[3], { text: 'rejected' });
      t.set(rec, { text: '{"chosen": y_c = c, "rejected": y_r = d, "score_chosen": 4, "score_rejected": 1}' }).fadeIn(rec);
    });
    s.step('A second prompt whose four completions are all rated 3. Nothing is strictly lower than the top, so this prompt yields no pair: the ratings were spent and the data is dropped.', { hl: ['5'], tok: ['lower'], watch: { ratings: '[3, 3, 3, 3]', top: 3, lower: '[ ]' } }, t => {
      t.fadeOut([tag, rec], { dur: 0.25 }).to([comp, barO], { opacity: 1 }, { dur: 0.3 }).to(comp, { stroke: COL.samp, textColor: COL.samp }, { dur: 0.3 });
      barO.forEach((b, i) => t.to(b, { v: R2[i] }, { dur: 0.6 }));
      t.to(topLine, { x1: x0 + bw * 3 / 5, x2: x0 + bw * 3 / 5 }, { dur: 0.6 });
      t.then(0.1).set(rec, { text: 'None: every rating ties, no pair from this prompt', color: COL.yr }).fadeIn(rec);
      t.set(rec2, { text: 'in the ratings experiment below, 2% of prompts end this way' }).fadeIn(rec2);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: Likert scales to a binary label
  function sceneLikert() {
    const VAR = { score: COL.cur, mid: C.GREY_A, strength: COL.kl, margin: COL.kl, chosen: COL.yc, rejected: COL.yr };
    const s = new Scene('#s-likert', { code: { title: 'likert_to_pair', lang: 'py', vars: VAR, lines: [
      ['1', 'mid = (points + 1) / 2'],
      ['2', 'if score == mid: return None   # a tie'],
      ['3', 'a_wins = score < mid'],
      ['4', 'strength = ceil(abs(score - mid))'],
      ['5', 'margin = LLAMA2_MARGIN[strength]'],
      ['6', 'chosen, rejected = (A, B) if a_wins else (B, A)'],
    ] } });
    const cell = (x, y, w, txt) => s.cell(hidden({ x, y, w, h: 48, radius: 6, text: txt, font: 'sans', textSize: 17, stroke: C.GREY_B, textColor: C.GREY_A }));
    const five = ['A>>B', 'A>B', 'Tie', 'B>A', 'B>>A'];
    const eight = ['A>>>B', '', '', 'A>B', 'B>A', '', '', 'B>>>A'];
    const c5 = five.map((t, i) => cell(110 + i * 150, 92, 140, String(i + 1)));
    const l5 = five.map((t, i) => label(s, { x: 180 + i * 150, y: 74, text: t, size: 15, color: C.GREY_B, align: 'center' }));
    const c8 = eight.map((t, i) => cell(60 + i * 108, 300, 100, String(i + 1)));
    const l8 = eight.map((t, i) => label(s, { x: 110 + i * 108, y: 282, text: t, size: 15, color: C.GREY_B, align: 'center' }));
    const h5 = label(s, { x: 30, y: 40, text: 'Table 6 · 5-point scale', size: 15, color: C.GREY_C });
    const h8 = label(s, { x: 30, y: 248, text: 'Table 7 · 8-point scale (no middle, no ties)', size: 15, color: C.GREY_C });
    const o5 = five.map((t, i) => s.text(hidden({ x: 180 + i * 150, y: 168, text: '', size: 15, font: 'sans', color: C.GREY_A, align: 'center' })));
    const m5 = five.map((t, i) => s.text(hidden({ x: 180 + i * 150, y: 194, text: '', size: 15, font: 'sans', color: COL.kl, align: 'center' })));
    const o8 = eight.map((t, i) => s.text(hidden({ x: 110 + i * 108, y: 376, text: '', size: 15, font: 'sans', color: C.GREY_A, align: 'center' })));
    const m8 = eight.map((t, i) => s.text(hidden({ x: 110 + i * 108, y: 402, text: '', size: 15, font: 'sans', color: COL.kl, align: 'center' })));
    const foot = s.text(hidden({ x: 480, y: 470, text: '', size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));
    const foot2 = s.text(hidden({ x: 480, y: 500, text: '', size: 15, font: 'sans', color: C.GREY_C, align: 'center' }));
    const win = i5 => (i5 ? 'B chosen' : 'A chosen');
    const M8 = [3, 2, 1, 0, 0, 1, 2, 3], M5 = [3, 2, null, 2, 3];

    s.step('Both scales ask about a pair of responses, A and B, and record one integer. On the 5-point scale 3 means a tie. The 8-point scale used in early RLHF work has no middle, so a labeler must lean one way.', { hl: ['1'], tok: ['mid'], watch: { 'points': '5 or 8', mid: '3 or 4.5' } }, t => {
      t.fadeIn([h5, c5, l5]).then(0.2).fadeIn([h8, c8, l8]);
    });
    s.step('A labeler marks 2 on the 5-point scale: A is better. The score is below the middle, so A is chosen and B rejected. It is one step from the middle, a plain “better”, which in Llama 2’s scheme gets margin 2.', { hl: ['3', '4', '5', '6'], tok: ['score', 'mid', 'strength', 'margin', 'chosen', 'rejected'], watch: { score: 2, mid: 3, strength: 'better', margin: 2, chosen: 'A' } }, t => {
      t.to(c5[1], { stroke: COL.cur, textColor: COL.cur }).indicate(c5[1]).then(0.1);
      t.set(o5[1], { text: 'A chosen', color: COL.yc }).set(m5[1], { text: 'margin 2' }).fadeIn([o5[1], m5[1]]);
    });
    s.step('A mark of 3 is a tie. A tie gives no direction for a binary loss, so the pair is dropped.', { hl: ['2'], tok: ['score', 'mid'], watch: { score: 3, mid: 3 } }, t => {
      t.to(c5[1], { stroke: C.GREY_B, textColor: C.GREY_A }, { dur: 0.3 }).to(c5[2], { stroke: COL.cur, textColor: COL.cur }).indicate(c5[2]);
      t.set(o5[2], { text: 'dropped', color: COL.yr }).fadeIn(o5[2]);
    });
    s.step('On the 8-point scale a 6 means B is better, two steps from the middle at 4.5. B is chosen, with Llama 2’s “slightly better” margin of 1.', { hl: ['3', '4', '5', '6'], tok: ['score', 'mid', 'strength', 'margin', 'chosen', 'rejected'], watch: { score: 6, mid: 4.5, strength: 2, margin: 1, chosen: 'B' } }, t => {
      t.to(c5[2], { stroke: C.GREY_B, textColor: C.GREY_A }, { dur: 0.3 }).to(c8[5], { stroke: COL.cur, textColor: COL.cur }).indicate(c8[5]);
      t.set(o8[5], { text: 'B chosen', color: COL.yc }).set(m8[5], { text: 'margin 1' }).fadeIn([o8[5], m8[5]]);
    });
    s.step('Every score, read the same way. Each pair becomes chosen and rejected, and the distance from the middle can survive as a margin. Bai et al. used only the binary part to train their reward model, which is what the book means by “still reduced to a binary signal”.', { hl: [], tok: [], watch: {}, trace: '' }, t => {
      t.to(c8[5], { stroke: C.GREY_B, textColor: C.GREY_A }, { dur: 0.3 });
      five.forEach((x, i) => { if (i === 2) return; t.set(o5[i], { text: win(i > 2), color: COL.yc }).set(m5[i], { text: 'margin ' + M5[i] }); });
      eight.forEach((x, i) => t.set(o8[i], { text: win(i > 3), color: COL.yc }).set(m8[i], { text: 'margin ' + M8[i] }));
      t.fadeIn([o5, m5, o8, m8], { lag: 0.02 });
      t.set(foot, { text: 'binary label for every score but a tie; the strength becomes an optional margin m' }).fadeIn(foot);
      t.set(foot2, { text: 'margins 0-3 are Llama 2’s “large” set (Touvron et al., 2023); the 5-point mapping is my choice' }).fadeIn(foot2);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: unrolling a multi-turn conversation
  function sceneMultiturn() {
    const VAR = { history: C.GREY_A, chosen: COL.yc, rejected: COL.yr };
    const s = new Scene('#s-multiturn', { code: { title: 'unroll_multiturn', lang: 'py', vars: VAR, lines: [
      ['1', 'history = []'],
      ['2', 'for t in turns:'],
      ['3', '    history.append(user_t)'],
      ['4', '    emit(prompt=history, chosen_t, rejected_t)'],
      ['5', '    history.append(chosen_t)   # continue'],
    ] } });
    const chip = (x, y, txt, col, w) => s.cell(hidden({ x, y, w: w || 64, h: 38, radius: 6, text: txt, font: 'math', textSize: 18, stroke: col, textColor: col, fill: col, fillOpacity: 0.08 }));
    // the conversation tree (top)
    const U = [], Cc = [], Rr = [], links = [];
    for (let k = 0; k < 3; k++) {
      const x = 40 + k * 300;
      U.push(chip(x, 70, `u_{${k + 1}}`, C.GREY_A));
      Cc.push(chip(x + 110, 40, `c_{${k + 1}}`, COL.yc));
      Rr.push(chip(x + 110, 104, `r_{${k + 1}}`, COL.yr));
      links.push(arrow(s, { x1: x + 66, y1: 85, x2: x + 106, y2: 62 }), arrow(s, { x1: x + 66, y1: 93, x2: x + 106, y2: 118 }));
      if (k < 2) links.push(arrow(s, { x1: x + 176, y1: 58, x2: x + 296, y2: 84, color: COL.yc }));
    }
    const treeH = label(s, { x: 40, y: 24, text: 'one conversation, a preference at every turn; it continues with the chosen answer', size: 14, color: C.GREY_C });
    // the unrolled records (bottom)
    const recs = [];
    const rowY = k => 210 + k * 92;
    for (let k = 0; k < 3; k++) {
      const row = [];
      row.push(label(s, { x: 40, y: rowY(k) + 19, text: `record ${k + 1}`, size: 15, color: C.GREY_C }));
      let x = 130;
      for (let j = 0; j < k; j++) { row.push(chip(x, rowY(k), `u_{${j + 1}}`, COL.mask, 52)); x += 58; row.push(chip(x, rowY(k), `c_{${j + 1}}`, COL.mask, 52)); x += 58; }
      row.push(chip(x, rowY(k), `u_{${k + 1}}`, COL.mask, 52)); x += 74;
      row.push(chip(x, rowY(k), `c_{${k + 1}}`, COL.yc, 52), chip(x + 60, rowY(k), `r_{${k + 1}}`, COL.yr, 52));
      row.push(label(s, { x: x + 130, y: rowY(k) + 19, text: `prompt: ${2 * k + 1} message${k ? 's' : ''}`, size: 14, color: C.GREY_C }));
      recs.push(row);
    }
    const brace = label(s, { x: 130, y: rowY(3) - 8, text: 'grey: the prompt, masked from the loss (as in instruction tuning)', size: 14, color: COL.mask });

    s.step('A three-turn conversation with a preference at every reply. At each turn the labeler compares a <span class="c-n">chosen</span> and a <span class="c-bad">rejected</span> answer, and the conversation carries on from the chosen one.', { hl: ['1'], tok: ['history'], watch: { history: '[ ]' } }, t => {
      t.fadeIn(treeH);
      for (let k = 0; k < 3; k++) { t.fadeIn(U[k], { dur: 0.3 }).fadeIn(links.slice(k * 3, k * 3 + 2), { dur: 0.3 }).fadeIn([Cc[k], Rr[k]], { dur: 0.3 }); if (k < 2) t.fadeIn(links[k * 3 + 2], { dur: 0.3 }); t.then(0.1); }
    });
    for (let k = 0; k < 3; k++) {
      const hist = range(k).map(j => `u${j + 1}, c${j + 1}`).concat([`u${k + 1}`]).join(', ');
      s.step(`Turn ${k + 1}. The user message joins the history and one record is emitted: the history so far is its prompt, and c<sub>${k + 1}</sub> against r<sub>${k + 1}</sub> is the pair. ${k ? 'Every earlier turn is repeated inside this prompt.' : ''}`,
        { hl: ['3', '4'], tok: ['history', 'chosen', 'rejected'], watch: { t: k + 1, history: '[' + hist + ']' } }, t => {
          t.indicate(U[k]).then(0.1).fadeIn(recs[k], { lag: 0.06 });
          if (k === 0) t.fadeIn(brace);
          t.mark();
          t.hl(['5']).tok(['history', 'chosen']).watch({ t: k + 1, history: '[' + hist + `, c${k + 1}]` }).indicate(Cc[k], { color: COL.yc });
        });
    }
    s.step('One conversation became three training records, and its first message is in all three. A long conversation therefore weighs more in the data than a short one; that is the bias the book warns about when it says the unrolling must be done carefully.', { hl: [], tok: [], watch: {} }, t => {
      t.indicate(recs.map(r => r[1]), { color: COL.cur });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: structured preference data
  function sceneConstraint() {
    const s = new Scene('#s-constraint');
    const box = boxer(s);
    const p1 = box({ x: 20, y: 40, w: 420, h: 62, text: '', textSize: 15 }, C.GREY_A);
    const p1a = s.text(hidden({ x: 34, y: 60, text: 'Write me a short poem about a goldfish.', size: 15, font: 'sans', color: C.GREY_A }));
    const p1b = s.text(hidden({ x: 34, y: 84, text: 'Start each sentence with the letter g.', size: 15, font: 'sans', color: COL.cur, bold: true }));
    const p2 = box({ x: 20, y: 290, w: 420, h: 46, text: 'Write me a short poem about a goldfish.', textSize: 15 }, C.GREY_A);
    const gen = [box({ x: 470, y: 46, w: 96, h: 50, text: 'model', textSize: 16 }, COL.ref), box({ x: 470, y: 288, w: 96, h: 50, text: 'model', textSize: 16 }, COL.ref)];
    const ar = [arrow(s, { x1: 442, y1: 71, x2: 466, y2: 71 }), arrow(s, { x1: 442, y1: 313, x2: 466, y2: 313 })];
    const sentA = ['Golden swimmer, circling slow, Gleaming scales in water’s glow.', 'Gentle fins dance softly by, Gazing out with quiet eye.',
      'Glass-bound world, a simple sphere, Gliding calmly, free of fear.', 'Graceful turns in endless roam, Goldfish finds a crystal home.'];
    const sentB = ['In circles bright, the goldfish glides, A spark of sun that gently …', 'Its world confined, yet vast within, Each bubble breathed, a tale …',
      'In silent waves, content to roam, The goldfish dreams its bowl as home.'];
    const lineA = sentA.map((t, i) => s.text(hidden({ x: 640, y: 40 + i * 30, text: t.length > 44 ? t.slice(0, 43) + '…' : t, size: 13, font: 'serif', color: C.GREY_B })));
    const lineB = sentB.map((t, i) => s.text(hidden({ x: 640, y: 290 + i * 30, text: t.length > 44 ? t.slice(0, 43) + '…' : t, size: 13, font: 'serif', color: C.GREY_B })));
    const iniA = sentA.map((t, i) => s.cell(hidden({ x: 596, y: 26 + i * 30, w: 30, h: 28, radius: 4, text: t[0], font: 'serif', textSize: 17, stroke: C.GREY_C, textColor: C.WHITE })));
    const iniB = sentB.map((t, i) => s.cell(hidden({ x: 596, y: 276 + i * 30, w: 30, h: 28, radius: 4, text: t[0], font: 'serif', textSize: 17, stroke: C.GREY_C, textColor: C.WHITE })));
    const ar2 = [arrow(s, { x1: 568, y1: 71, x2: 590, y2: 71 }), arrow(s, { x1: 568, y1: 313, x2: 590, y2: 313 })];
    const vA = s.text(hidden({ x: 596, y: 168, text: '', size: 16, font: 'sans', color: COL.yc }));
    const vB = s.text(hidden({ x: 596, y: 388, text: '', size: 16, font: 'sans', color: COL.yr }));
    const ver = box({ x: 20, y: 160, w: 420, h: 56, text: 'verifier: does every sentence start with g?', textSize: 16 }, COL.r);
    const rec = [label(s, { x: 20, y: 440, text: 'record:  prompt = the request WITH the constraint', size: 16, color: C.GREY_A }),
      label(s, { x: 20, y: 470, text: '            chosen = the g-poem,   rejected = the other poem', size: 16, color: C.GREY_A })];
    const tail = label(s, { x: 20, y: 510, text: '', size: 15, color: C.GREY_C });

    s.step('The book’s example of structured preference data (p. 146). A request has a checkable constraint, here “start each sentence with the letter g” (the kind of instruction IFEval tests). The model will be asked twice (with and without the constraint), and a verifier will check the rule.', t => {
      t.fadeIn([p1, p1a, p1b, p2, ar, gen, ver], { lag: 0.06 });
    });
    s.step('The book used GPT-4.5-Preview. Both replies are poems about a goldfish; only the top one was asked to follow the rule.', t => {
      t.fadeIn(ar2).fadeIn(lineA, { lag: 0.12 }).fadeIn(lineB, { lag: 0.12 });
    });
    s.step('The verifier checks the rule, no labeler needed. The first poem has four sentences, and every one begins with G.', t => {
      t.indicate(ver, { color: COL.cur }).then(0.1).fadeIn(iniA, { lag: 0.15 }).then(0.1);
      t.to(iniA, { stroke: COL.yc, textColor: COL.yc }, { lag: 0.1 }).set(vA, { text: '4 of 4 sentences start with g: passes' }).fadeIn(vA);
    });
    s.step('The second poem has three sentences, and each begins with I. It fails, which is what makes the pair: one reply follows the constraint and one does not. The book adds that this one is also a weaker poem.', t => {
      t.fadeIn(iniB, { lag: 0.15 }).then(0.1).to(iniB, { stroke: COL.yr, textColor: COL.yr }, { lag: 0.1 }).set(vB, { text: '0 of 3 sentences start with g: fails' }).fadeIn(vB);
    });
    s.step('The record pairs them under the prompt <b>with</b> the constraint. Without it, the rejected poem would be a perfectly good answer to its own prompt. In maths the same trick pairs a correct final answer with a wrong one.', t => {
      t.fadeIn(rec, { lag: 0.2 }).indicate(p1b, { color: COL.cur });
      t.set(tail, { text: 'checked by code/ch11_examples.py: the verifier passes the first poem and fails the second' }).fadeIn(tail);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: a labeler habit becomes a model habit
  function sceneBias() {
    const V = D.verbosity; if (!V) throw new Error('CH11.verbosity missing');
    const row = V.rows.find(r => r.beta === 0.5), row0 = V.rows.find(r => r.beta === 0);
    const s = new Scene('#s-bias');
    const A = axes(s, { x: 86, y: 40, w: 400, h: 380, xr: [-2.6, 2.6], yr: [-2.6, 2.6], xticks: [-2, -1, 0, 1, 2], yticks: [-2, -1, 0, 1, 2],
      xlabel: 'length (standard deviations)', ylabel: 'true quality', ylabelGap: 42 });
    // one prompt, 16 candidates from the same model as the check: corr(q, l) = 0.3, RM sees q + N(0, 0.7^2).
    let pick = null;
    for (let seed = 1; seed < 500 && !pick; seed++) {
      const g = rng(seed * 101), pts = range(16).map(() => { const q = g.n(), l = 0.3 * q + Math.sqrt(1 - 0.09) * g.n(); return { q, l, h: q + 0.7 * g.n() }; });
      const by = f => pts.reduce((b, p, i) => (f(p) > f(pts[b]) ? i : b), 0);
      const io = by(p => p.q), ir = by(p => row.w_q * p.h + row.w_l * p.l), il = by(p => p.h);
      if (io === ir || ir === il || io === il) continue;
      if (!(pts[ir].l > pts[io].l + 0.8 && pts[ir].q < pts[io].q - 0.4 && pts[il].l < pts[ir].l)) continue;
      if (Math.max(...pts.map(p => Math.abs(p.q)), ...pts.map(p => Math.abs(p.l))) > 2.5) continue;
      pick = { pts, io, ir, il };
    }
    if (!pick) throw new Error('no example prompt found');
    const { pts, io, ir, il } = pick;
    const dots = pts.map(p => s.custom((ctx, q) => { ctx.fillStyle = q.color; ctx.beginPath(); ctx.arc(A.X(p.l), A.Y(p.q), q.r, 0, 2 * Math.PI); ctx.fill(); }, { opacity: 0, color: COL.samp, r: 7 }));
    const ring = (i, col, lab, dx, dy) => s.custom((ctx) => {
      ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(A.X(pts[i].l), A.Y(pts[i].q), 14, 0, 2 * Math.PI); ctx.stroke();
      drawRich(ctx, lab, A.X(pts[i].l) + dx, A.Y(pts[i].q) + dy, { size: 14, font: 'sans', color: col, align: dx < 0 ? 'right' : dx === 0 ? 'center' : 'left' });
    }, { opacity: 0 });
    const rO = ring(io, COL.yc, 'best by true quality', 20, -14), rR = ring(ir, COL.r, 'reward model’s pick', 20, 16), rL = ring(il, COL.kl, 'length term dropped', 0, -26);
    // right: averages over 4,000 prompts from the check
    const bx = 560, rows = [['by true quality', row.bon_oracle, COL.yc], ['reward model', row.bon_rm, COL.r], ['length term dropped', row.bon_lc, COL.kl]];
    const head = label(s, { x: bx, y: 52, text: 'best-of-16, averaged over 4,000 prompts', size: 15, color: C.GREY_A });
    const colH = [label(s, { x: bx + 210, y: 84, text: 'length', size: 14, color: C.GREY_C, align: 'center' }), label(s, { x: bx + 310, y: 84, text: 'quality', size: 14, color: C.GREY_C, align: 'center' })];
    const tab = rows.map((r, i) => [label(s, { x: bx, y: 116 + i * 32, text: r[0], size: 15, color: r[2] }),
      label(s, { x: bx + 210, y: 116 + i * 32, text: f2(r[1][1]), size: 15, color: C.WHITE, align: 'center' }),
      label(s, { x: bx + 310, y: 116 + i * 32, text: f2(r[1][0]), size: 15, color: C.WHITE, align: 'center' })]);
    const audit = range(4).map(i => label(s, { x: bx, y: 250 + i * 28, text: '', size: 15, color: C.GREY_A }));

    s.step('Sixteen sampled answers to one prompt, placed by length and by their true quality. In this toy, longer answers are a little better on average (correlation 0.3), as they often are.', t => {
      t.fadeIn(A.frame).fadeIn(dots, { lag: 0.03 });
    });
    s.step('Labelers here weigh quality and also have a taste for length: a full standard deviation of extra length is worth a quarter of a standard deviation of quality to them. In their data the chosen answer is the longer one ' + pc(row.chosen_longer) + ' of the time, against ' + pc(row0.chosen_longer) + ' with no taste for length. That rate is the first thing to audit in a preference dataset.', t => {
      t.set(audit[0], { text: `chosen is longer: ${pc(row.chosen_longer)} (no taste: ${pc(row0.chosen_longer)})` }).fadeIn(audit[0]);
    });
    s.step(`A reward model fitted to those labels sees length exactly and quality only through a noisy proxy. It learns a length weight of ${f2(row.w_l)} beside ${f2(row.w_q)} for its quality proxy, so length is a cheap way to score.`, t => {
      t.set(audit[1], { text: `reward model weights: quality proxy ${f2(row.w_q)}, length ${f2(row.w_l)}`, color: COL.r }).fadeIn(audit[1]);
    });
    s.step('Best-of-16 with that reward model takes a long answer that is not the best. Choosing by true quality would take the green one.', t => {
      t.fadeIn(rO).then(0.2).fadeIn(rR).to(dots[ir], { r: 9 }, { dur: 0.3 });
    });
    s.step(`Over 4,000 prompts its picks are ${f2(row.bon_rm[1])} standard deviations long, where quality alone would bring ${f2(row.bon_oracle[1])}. Dropping the length term when scoring, as length-controlled evaluations do, gives shorter picks of about the same quality here (difference ${f2(row.rm_minus_lc_q)} ± ${f2(row.rm_minus_lc_se)}).`, t => {
      t.fadeIn(head).fadeIn(colH).fadeIn(tab.flat(), { lag: 0.04 }).then(0.2).fadeIn(rL);
    });
    s.step(`Takeaway (§11.4): combining human judgment on open-ended nuances with programmatic verifiers on structural rules reduces annotation bias while scaling preference coverage.`, t => { t.wait(0.2); });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch11]', fn.name, e); } };
  [sceneRecord, sceneOnPolicy, sceneInterfaces, sceneRatings, sceneLikert, sceneMultiturn, sceneConstraint, sceneBias].forEach(run);
})();
