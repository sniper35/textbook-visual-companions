/* Lambert RLHF, Chapter 12 (Synthetic data & distillation) — scenes. Interactive and measured figures are in ch12-widgets.js. */
(function () {
  'use strict';
  const { Scene, C, rng, drawRich } = Companion;
  const D = window.CH12 || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.0004 ? '−' : '') + Math.abs(v).toFixed(3);
  const sum = xs => xs.reduce((a, b) => a + b, 0);
  const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = sum(e); return e.map(v => v / s); };
  const kl = (p, q) => sum(p.map((v, i) => (v > 0 ? v * (Math.log(v) - Math.log(q[i])) : 0)));
  const ent = p => -sum(p.map(v => (v > 0 ? v * Math.log(v) : 0)));

  // One colour per quantity, for the whole book.
  const COL = { student: C.BLUE, teacher: C.TEAL, reward: C.GOLD, adv: C.ORANGE, kl: C.PURPLE_A, good: C.GREEN, bad: C.RED,
    samp: C.PINK, now: C.YELLOW, grey: C.GREY_C, people: C.GREY_A };

  const T = (s, p) => s.text(hidden(Object.assign({ size: 16, font: 'sans', color: C.GREY_A }, p)));
  const box = (s, p) => s.cell(hidden(Object.assign({ radius: 8, font: 'sans', textSize: 16, stroke: C.GREY_B, textColor: C.GREY_A }, p)));
  const arrow = (s, x1, y1, x2, y2, color = C.GREY_B, w = 2) => s.arrow(hidden({ x1, y1, x2, y2, color, width: w }));

  // A vertical bar whose height animates through `v` (0..1 of `h`), with an optional label above it.
  function vbar(s, o) {
    return s.custom((ctx, p) => {
      const hgt = Math.max(0, p.v) * o.h, top = o.y0 - hgt;
      ctx.globalAlpha *= p.fillA; ctx.fillStyle = p.color; ctx.fillRect(o.x, top, o.w, hgt); ctx.globalAlpha /= p.fillA;
      ctx.strokeStyle = p.color; ctx.lineWidth = 1.5; ctx.strokeRect(o.x, top, o.w, Math.max(hgt, 0.5));
      if (o.label) drawRich(ctx, o.label(p.v), o.x + o.w / 2, top - 11, { size: o.size || 13, font: 'sans', color: p.color, align: 'center' });
    }, { v: o.v || 0, opacity: 0, color: o.color, fillA: o.fillA ?? 0.55 });
  }
  // A signed bar from a zero line: positive up, negative down; `scale` stage units per unit of value.
  function sbar(s, o) {
    return s.custom((ctx, p) => {
      const hgt = p.v * o.scale, top = Math.min(o.y0, o.y0 - hgt);
      ctx.globalAlpha *= 0.55; ctx.fillStyle = p.color; ctx.fillRect(o.x, top, o.w, Math.abs(hgt)); ctx.globalAlpha /= 0.55;
      ctx.strokeStyle = p.color; ctx.lineWidth = 1.5; ctx.strokeRect(o.x, top, o.w, Math.max(Math.abs(hgt), 0.5));
      if (o.label) drawRich(ctx, o.label(p.v), o.x + o.w / 2, hgt >= 0 ? top - 11 : top + Math.abs(hgt) + 12, { size: o.size || 13, font: 'sans', color: p.color, align: 'center' });
    }, { v: o.v || 0, opacity: 0, color: o.color });
  }

  // ------------------------------------------------------------------ scene 1: roles of synthetic data
  function sceneRoles() {
    const s = new Scene('#s-roles');
    const stages = ['new prompts', 'completions (SFT)', 'preference labels', 'filtering', 'evaluation'];
    const X = i => 22 + i * 186, W = 172;
    const head = stages.map((t, i) => box(s, { x: X(i), y: 54, w: W, h: 42, text: t, textSize: 16, stroke: C.GREY_C, textColor: C.WHITE }));
    const yearL = [T(s, { x: 20, y: 30, text: 'who makes the data for each step of post-training', size: 17, color: C.GREY_B })];
    const r22 = stages.map((_, i) => box(s, { x: X(i), y: 112, w: W, h: 40, text: 'people', textSize: 16, stroke: COL.people, textColor: COL.people }));
    const lab22 = T(s, { x: 480, y: 172, text: '2022, the first RLHF models: people write answers and people compare them', size: 15, color: C.GREY_B, align: 'center' });
    const verdict = [['model', 'from seed examples'], ['model', '“has largely won”'], ['mixed', 'human data kept as a moat'],
      ['model', 'judges and classifiers'], ['both', 'judges + human benchmarks']];
    const vcol = v => (v === 'model' ? COL.teacher : v === 'mixed' ? C.GOLD_E : C.PURPLE);
    const r26 = verdict.map(([v], i) => box(s, { x: X(i), y: 112, w: W, h: 40, text: v === 'model' ? 'a model' : v === 'mixed' ? 'mixed' : 'model + people', textSize: 16, stroke: vcol(v), textColor: vcol(v) }));
    const why = verdict.map(([, w], i) => T(s, { x: X(i) + W / 2, y: 172, text: w, size: 13.5, color: C.GREY_B, align: 'center' }));
    // The p. 153 data-engine diagram.
    const ey = 250;
    const e1 = box(s, { x: 40, y: ey, w: 130, h: 56, text: '{x_{i}}', font: 'math', textSize: 22, stroke: C.GREY_B });
    const e2 = box(s, { x: 250, y: ey, w: 190, h: 56, text: 'strong model', stroke: COL.teacher, textColor: COL.teacher, textSize: 18 });
    const e3 = box(s, { x: 520, y: ey, w: 130, h: 56, text: '{y_{i}}', font: 'math', textSize: 22, stroke: C.GREY_B });
    const e4 = box(s, { x: 730, y: ey, w: 200, h: 56, text: 'synthetic dataset', stroke: COL.good, textColor: COL.good, textSize: 18 });
    const ea = [arrow(s, 172, ey + 28, 246, ey + 28), arrow(s, 442, ey + 28, 516, ey + 28), arrow(s, 652, ey + 28, 726, ey + 28)];
    const el = [T(s, { x: 105, y: ey + 74, text: 'prompts', size: 14, color: C.GREY_C, align: 'center' }), T(s, { x: 585, y: ey + 74, text: 'completions', size: 14, color: C.GREY_C, align: 'center' }),
      T(s, { x: 830, y: ey + 74, text: 'used to train smaller models', size: 14, color: C.GREY_C, align: 'center' })];
    const engine = [e1, e2, e3, e4, ea, el];
    const engT = T(s, { x: 480, y: 222, text: 'the data engine of p. 153 (GPT-4 class models, 2023 on)', size: 15, color: C.GREY_B, align: 'center' });
    // Dataset sizes on a log scale (book p. 152).
    const sizes = [['Alpaca (2023)', '52K prompts', 1e7], ['Tülu 3 (2024)', '1M+ prompts', 5e8], ['OpenThoughts 3 (2025)', '1M+ prompts, long traces', 1e10]];
    const lx = v => 300 + (Math.log10(v) - 6) / 4.3 * 600;
    const sAx = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(300, 360); ctx.lineTo(300, 500); ctx.stroke();
      for (const [v, t] of [[1e6, '1M'], [1e7, '10M'], [1e8, '100M'], [1e9, '1B'], [1e10, '10B']]) {
        ctx.strokeStyle = '#1d2029'; ctx.beginPath(); ctx.moveTo(lx(v), 360); ctx.lineTo(lx(v), 500); ctx.stroke();
        drawRich(ctx, t, lx(v), 516, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' });
      }
      drawRich(ctx, 'training tokens (log scale)', 900, 350, { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
    }, { opacity: 0 });
    const sBars = sizes.map(([n, sub, v], i) => s.custom((ctx, p) => {
      const y = 372 + i * 44, x1 = 300 + (lx(v) - 300) * p.u;
      ctx.fillStyle = COL.teacher; ctx.globalAlpha *= 0.6; ctx.fillRect(300, y, x1 - 300, 28); ctx.globalAlpha /= 0.6;
      drawRich(ctx, n, 290, y + 9, { size: 14, font: 'sans', color: C.GREY_A, align: 'right' });
      drawRich(ctx, sub, 290, y + 24, { size: 12.5 + 0.5, font: 'sans', color: C.GREY_C, align: 'right' });
      if (p.u > 0.98) drawRich(ctx, ['≈ 10M tokens', '≈ 500M (50 ×)', '≈ 10B'][i], x1 + 8, y + 14, { size: 14, font: 'sans', color: COL.teacher });
    }, { u: 0, opacity: 0 }));

    s.step('Five places where post-training needs data. In 2022 people did all of them: they wrote the answers to imitate and they compared answers to train the reward model. Below, faint, is what changed that.', t => {
      t.fadeIn([yearL, head]).then(0.1).fadeIn(r22, { lag: 0.08 }).fadeIn(lab22).fadeIn([engine, engT], { to: 0.22 });
    });
    s.step('With GPT-4 class models (2023) a model could do the writing. The book’s diagram on p. 153: prompts go into a strong model, its completions come out, and the pairs become a dataset for training smaller models.', t => {
      t.fadeIn(engT).fadeIn(e1).then(0.1).fadeIn([ea[0], e2]).then(0.1).fadeIn([ea[1], e3]).then(0.1).fadeIn([ea[2], e4, el]);
    });
    s.step('Where things stand in the book. A model writes new prompts from seed examples and writes the SFT completions; for completions the book says synthetic data “has largely won”. A model filters. Judges score evaluations, while the benchmarks themselves are still written by people.', t => {
      t.fadeOut([r22, lab22], { dur: 0.3 }).then(0.05);
      [0, 1, 3, 4].forEach((i, k) => t.fadeIn([r26[i], why[i]], { delay: 0.12 * k }));
    });
    s.step('Preference labels are the mixed case. Academic work finds AI-labelled preferences perform about as well, and frontier labs still treat human preference data as a competitive advantage. Section 12.4 measures why both can be true.', t => {
      t.fadeIn([r26[2], why[2]]).indicate(head[2]);
    });
    s.step('The datasets grew a thousandfold in tokens. Alpaca (2023): 52K prompts, about 10M tokens. Tülu 3: over a million prompts, about 500M tokens. OpenThoughts 3, a reasoning dataset: about 10B tokens, because each answer carries a long reasoning trace.', t => {
      t.fadeOut([engine, engT], { dur: 0.4 }).then(0.1).fadeIn(sAx).fadeIn(sBars, { lag: 0.15 }).to(sBars, { u: 1 }, { dur: 1.2, lag: 0.3 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: fig. 39 on one next-token prediction
  function sceneKD() {
    const s = new Scene('#s-kd');
    const B = D.B || { words: ['Paris', 'Lyon', 'France', 'the', 'London', 'banana'], logits: [6, 3.2, 2.6, 1, 2.2, -2] };
    const words = B.words, zT = B.logits, n = words.length;
    const zS0 = [2.4, 0.4, 1.2, 1.6, 0.2, 1.4];               // an untrained student: Paris first, banana far too likely
    const xIn = box(s, { x: 18, y: 236, w: 170, h: 66, text: 'x', font: 'math', textSize: 26, stroke: C.GREY_B });
    const xTxt = T(s, { x: 103, y: 322, text: '“The capital of France is”', size: 13.5, color: C.GREY_B, align: 'center' });
    const tBox = box(s, { x: 250, y: 64, w: 170, h: 60, text: 'teacher (frozen)', stroke: COL.teacher, textColor: COL.teacher, textSize: 17 });
    const sBox = box(s, { x: 250, y: 414, w: 170, h: 60, text: 'student (trained)', stroke: COL.student, textColor: COL.student, textSize: 17 });
    const aT = arrow(s, 190, 258, 248, 110), aS = arrow(s, 190, 282, 248, 428);
    const bx = i => 488 + i * 72, bw = 30;
    const tBars = range(n).map(i => vbar(s, { x: bx(i), y0: 200, w: bw, h: 150, color: COL.teacher, label: v => v.toFixed(2) }));
    const sBars = range(n).map(i => vbar(s, { x: bx(i) + bw + 2, y0: 200, w: bw, h: 150, color: COL.student, label: v => v.toFixed(2) }));
    sBars.forEach(b => { b.z = 1; });
    const wl = words.map((w, i) => T(s, { x: bx(i) + bw, y: 218, text: w, size: 14, color: C.GREY_A, align: 'center' }));
    const tauL = T(s, { x: 700, y: 34, text: '', size: 18, font: 'serif', color: COL.samp, align: 'center' });
    const pLab = T(s, { x: 470, y: 120, text: 'p_{T}', size: 20, font: 'math', color: COL.teacher, align: 'right' });
    const qLab = T(s, { x: 470, y: 150, text: 'p_{S}', size: 20, font: 'math', color: COL.student, align: 'right' });
    const ax = s.line(hidden({ x1: 480, x2: 920, y1: 200, y2: 200, color: C.GREY_C, width: 1.2 }));
    const klT = T(s, { x: 700, y: 300, text: '', size: 22, font: 'serif', color: COL.kl, align: 'center' });
    const klSub = T(s, { x: 700, y: 334, text: '', size: 15, color: C.GREY_B, align: 'center' });
    const grad = s.custom((ctx, p) => {
      ctx.strokeStyle = COL.student; ctx.lineWidth = 2; ctx.setLineDash([7, 6]); ctx.beginPath();
      ctx.moveTo(700, 352); ctx.bezierCurveTo(700, 470, 560, 470, 426, 446); ctx.stroke(); ctx.setLineDash([]);
      Companion.arrowTo(ctx, 440, 448, 424, 445, COL.student, 2);
      drawRich(ctx, 'gradient of the KL: student only', 600, 492, { size: 14, font: 'sans', color: COL.student, align: 'center' });
    }, { opacity: 0 });
    const noGrad = T(s, { x: 335, y: 150, text: 'no gradient', size: 14, color: COL.teacher, align: 'center' });
    const hard = range(n).map(i => vbar(s, { x: bx(i) + bw + 2, y0: 200, w: bw, h: 150, color: COL.good, label: v => (v > 0.5 ? '1' : '0') }));
    const hardL = T(s, { x: 700, y: 268, text: '', size: 15, color: COL.good, align: 'center' });

    const qAt = tau => softmax(zT.map(v => v / tau));
    const pAt = (z, tau) => softmax(z.map(v => v / tau));
    const q1 = qAt(1), q4 = qAt(4);
    // Train the student's logits at tau = 4 by gradient descent on tau^2 KL(q || p): the gradient is tau (p - q).
    let z = zS0.slice();
    for (let it = 0; it < 60; it++) { const p = pAt(z, 4); z = z.map((v, i) => v - 3.0 * 4 * (p[i] - q4[i])); }
    const p4a = pAt(zS0, 4), p4b = pAt(z, 4);
    const kla = kl(q4, p4a), klb = kl(q4, p4b);

    s.step('Fig. 39 on one next-token prediction. The same input <i>x</i> goes to a large <span class="c-t">teacher</span>, which is frozen, and a small <span class="c-q">student</span>, which is being trained.', t => {
      t.fadeIn([xIn, xTxt, tBox, sBox, aT, aS]);
    });
    s.step(`The teacher’s next-token distribution at temperature <span class="c-e"><i>τ</i></span> = 1. It is nearly certain: “Paris” gets ${q1[0].toFixed(2)}. A one-hot label would carry almost the same information.`, t => {
      t.set(tauL, { text: 'softmax(z / τ),   τ = 1' }).fadeIn([ax, wl, pLab, tauL]);
      tBars.forEach((b, i) => t.set(b, { v: q1[i] })); t.fadeIn(tBars, { lag: 0.06 });
    });
    s.step(`Raise <span class="c-e"><i>τ</i></span> to 4. Dividing the logits by 4 flattens the distribution and shows the teacher’s ranking of the wrong answers: Lyon ${q4[1].toFixed(2)}, France ${q4[2].toFixed(2)}, London ${q4[4].toFixed(2)}, and banana last at ${q4[5].toFixed(2)}. That ranking is what a soft label carries and a hard label does not.`, t => {
      t.to(tauL, { opacity: 0 }, { dur: 0.2 }).then().set(tauL, { text: 'softmax(z / τ),   τ = 4' }).fadeIn(tauL, { dur: 0.2 });
      tBars.forEach((b, i) => t.to(b, { v: q4[i] }, { dur: 1.0 }));
    });
    s.step(`The untrained student at the same temperature. It also ranks Paris first, but it thinks banana is more likely than Lyon. The loss is the KL divergence from teacher to student, summed over the vocabulary: <span class="c-u"><i>D</i><sub>KL</sub>(<i>p<sub>T</sub></i> ‖ <i>p<sub>S</sub></i>) = ${kla.toFixed(3)}</span> nats.`, t => {
      sBars.forEach((b, i) => t.set(b, { v: p4a[i] })); t.fadeIn([qLab]).fadeIn(sBars, { lag: 0.06 });
      t.set(klT, { text: `ℒ_{KL} = Σ p_{T} log (p_{T} / p_{S}) = ${kla.toFixed(3)}` }).fadeIn(klT, { delay: 0.4 });
    });
    s.step(`Training moves only the student. The gradient flows back through the student’s softmax (dashed); the teacher gets none. After 60 small steps the student’s bars match the teacher’s ranking and the KL is ${klb.toFixed(4)}.`, t => {
      t.fadeIn([grad, noGrad]).then(0.2);
      sBars.forEach((b, i) => t.to(b, { v: p4b[i] }, { dur: 1.6 }));
      t.to(klT, { opacity: 0 }, { dur: 0.3, delay: 1.0 }).then().set(klT, { text: `ℒ_{KL} = ${klb.toFixed(4)}` }).fadeIn(klT, { dur: 0.3 });
      t.set(klSub, { text: 'Hinton et al. scale the loss by τ² so the gradient keeps its size as τ changes' }).fadeIn(klSub);
    });
    s.step('Compare the label ordinary training would use: one-hot on “Paris”. It says nothing about Lyon being a better wrong answer than banana. That missing information is what training on the teacher’s probabilities adds over training on the same text with hard labels.', t => {
      t.fadeOut([sBars, grad, noGrad, klT, klSub, qLab], { dur: 0.3 }).then();
      hard.forEach((b, i) => t.set(b, { v: i === 0 ? 1 : 0 })); t.fadeIn(hard, { lag: 0.05 });
      t.set(hardL, { text: 'hard label: 1 for “Paris”, 0 for everything else' }).fadeIn(hardL);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: word-level and sequence-level KD
  function sceneWordKD() {
    const VAR = { q: COL.teacher, p: COL.student, L: COL.kl, j: COL.now, 'û': COL.good };
    const s = new Scene('#s-wordkd', { code: { title: 'Word- and sequence-level KD (eq. 141–142)', lang: 'py', vars: VAR, lines: [
      ['1', 'L = 0'],
      ['2', 'for j in 1..J:            # teacher text u'],
      ['3', '  q = teacher(s, u<j)'],
      ['4', '  p = student(s, u<j)'],
      ['5', '  L += Σk q[k] log(q[k] / p[k])'],
      ['6', '# sequence-level: û = beam search'],
      ['7', '  L += −log p[û_j]'],
    ] } });
    const V = ['a', 'c', 't', 'o', 's'];
    const toks = ['t', 'a', 'c'];
    const Q = [[0.05, 0.06, 0.80, 0.05, 0.04], [0.70, 0.04, 0.03, 0.20, 0.03], [0.04, 0.85, 0.04, 0.03, 0.04]];
    const P = [[0.12, 0.10, 0.55, 0.13, 0.10], [0.30, 0.08, 0.08, 0.46, 0.08], [0.10, 0.50, 0.15, 0.10, 0.15]];
    const colX = j => 40 + j * 300, bw = 22, pitch = 52;
    const head = T(s, { x: 480, y: 24, text: 's = “Spell cat backward:”   teacher’s text u = t a c', size: 17, color: C.GREY_A, align: 'center' });
    const leg = [
      T(s, { x: 410, y: 50, text: '■ teacher q', size: 14, color: COL.teacher, align: 'center' }),
      T(s, { x: 550, y: 50, text: '■ student p', size: 14, color: COL.student, align: 'center' }),
    ];
    const posL = toks.map((u, j) => T(s, { x: colX(j) + 128, y: 80, text: `j = ${j + 1}:  u_{${j + 1}} = ${u}`, size: 17, color: C.GREY_A, align: 'center' }));
    const y0 = 270, H = 160;
    const qb = toks.map((_, j) => V.map((_, k) => vbar(s, { x: colX(j) + k * pitch, y0, w: bw, h: H, v: Q[j][k], color: COL.teacher })));
    const pb = toks.map((_, j) => V.map((_, k) => vbar(s, { x: colX(j) + k * pitch + bw + 1, y0, w: bw, h: H, v: P[j][k], color: COL.student })));
    pb.flat().forEach(b => { b.z = 1; });
    const vl = toks.map((_, j) => V.map((v, k) => T(s, { x: colX(j) + k * pitch + bw, y: y0 + 18, text: v, size: 16, font: 'mono', color: C.GREY_B, align: 'center' })));
    const base = toks.map((_, j) => s.line(hidden({ x1: colX(j) - 6, x2: colX(j) + 5 * pitch - 6, y1: y0, y2: y0, color: C.GREY_C, width: 1.2 })));
    const term = toks.map((_, j) => T(s, { x: colX(j) + 128, y: 322, text: '', size: 17, font: 'serif', color: COL.kl, align: 'center' }));
    const total = T(s, { x: 480, y: 372, text: '', size: 21, font: 'serif', color: COL.kl, align: 'center' });
    const klj = toks.map((_, j) => kl(Q[j], P[j]));
    const nll = toks.map((u, j) => -Math.log(P[j][V.indexOf(u)]));
    const Hq = toks.map((_, j) => ent(Q[j]));
    // Stacked bar for eq. 144: H(q,p) = H(q) + KL(q||p), summed over the three positions.
    const sH = sum(Hq), sK = sum(klj), U = 330 / (sH + sK);
    const stack = s.custom((ctx, p) => {
      const x0 = 300, y = 430;
      ctx.globalAlpha *= 0.55; ctx.fillStyle = COL.teacher; ctx.fillRect(x0, y, sH * U, 34); ctx.fillStyle = COL.kl; ctx.fillRect(x0 + sH * U, y, sK * U * p.u, 34); ctx.globalAlpha /= 0.55;
      drawRich(ctx, `H(q) = ${sH.toFixed(3)}`, x0 + sH * U / 2, y + 17, { size: 15, font: 'sans', color: C.WHITE, align: 'center' });
      if (p.u > 0.9) drawRich(ctx, `KL = ${sK.toFixed(3)}`, x0 + sH * U + sK * U / 2, y + 17, { size: 15, font: 'sans', color: '#000000', align: 'center' });
      drawRich(ctx, 'cross-entropy H(q, p) =', x0 - 10, y + 17, { size: 15, font: 'sans', color: C.GREY_A, align: 'right' });
      drawRich(ctx, 'fixed by the teacher', x0 + sH * U / 2, y + 52, { size: 14, font: 'sans', color: COL.teacher, align: 'center' });
      if (p.u > 0.9) drawRich(ctx, 'what training can reduce', x0 + sH * U + sK * U / 2 + 30, y + 52, { size: 14, font: 'sans', color: COL.kl, align: 'center' });
    }, { opacity: 0, u: 0 });
    let acc = 0;

    s.step('The teacher wrote “t a c” for the prompt. At each position <i>j</i> both models see the same teacher-written prefix <i>u</i><sub>&lt;<i>j</i></sub> and give a distribution over a five-letter vocabulary: <span class="c-t"><i>q</i></span> for the teacher, <span class="c-q"><i>p</i></span> for the student.', { hl: ['1', '2'], tok: ['L', 'j'], watch: { L: '0' } }, t => {
      t.fadeIn([head, leg, posL, base, vl]);
      t.to(qb.flat(), { opacity: 0.45 }, { dur: 0.4 }).to(pb.flat(), { opacity: 0.45 }, { dur: 0.4 });
    });
    toks.forEach((u, j) => {
      const prev = acc; acc += klj[j];
      s.step(`<b>Position ${j + 1}.</b> The teacher puts ${Q[j][V.indexOf(u)].toFixed(2)} on “${u}”; the student ${P[j][V.indexOf(u)].toFixed(2)}${j === 1 ? ', and more on “o” than on “a”' : ''}. Word-level KD adds the KL between the two whole distributions, not just the student’s log-probability of “${u}”: ${klj[j].toFixed(3)} nats.`,
        { hl: ['3', '4'], tok: ['q', 'p', 'j'], watch: { j: j + 1, L: prev.toFixed(3) }, trace: '' }, t => {
          t.indicate(posL[j]);
          t.to(qb[j], { opacity: 1 }, { dur: 0.35, lag: 0.04 }).then(0.05).to(pb[j], { opacity: 1 }, { dur: 0.35, lag: 0.04 }).mark();
          t.hl(['5']).tok(['L', 'q', 'p']).watch({ j: j + 1, L: acc.toFixed(3) });
          t.trace(`${s.v('L')} += Σ ${s.v('q')} log(${s.v('q')}/${s.v('p')}) = ${s.v('L', klj[j].toFixed(3))}`);
          t.set(term[j], { text: `KL = ${klj[j].toFixed(3)}` }).fadeIn(term[j]);
        });
    });
    s.step(`Summed over the three positions, ℒ<sub>WORD-KD</sub> as a KL is ${acc.toFixed(3)} nats. (Eq. 141 is written as a cross-entropy; the two differ by the teacher’s entropy, a constant, as the last step shows.)`, { hl: ['5'], tok: ['L'], watch: { L: acc.toFixed(3) }, trace: '' }, t => {
      t.set(total, { text: `word-level:  Σ_{j} KL(q ‖ p) = ${acc.toFixed(3)}` }).fadeIn(total);
    });
    s.step(`Sequence-level KD replaces each <span class="c-t"><i>q</i></span> by a point mass on the teacher’s beam-search output <i>û</i>, here “t a c” again. The loss is −log <i>p</i>(<i>û<sub>j</sub></i>) per position: ${nll.map(v => v.toFixed(3)).join(' + ')} = ${sum(nll).toFixed(3)}. That is SFT on the teacher’s text.`,
      { hl: ['6', '7'], tok: ['p', 'û', 'L'], watch: { L: sum(nll).toFixed(3) }, trace: `${s.v('L')} = −Σ log ${s.v('p')}[${s.v('û')}] = ${s.v('L', sum(nll).toFixed(3))}` }, t => {
        t.fadeOut([term, total], { dur: 0.3 });
        toks.forEach((u, j) => qb[j].forEach((b, k) => t.to(b, { v: V[k] === u ? 1 : 0, color: COL.good }, { dur: 0.8 })));
        toks.forEach((u, j) => t.set(term[j], { text: `−log p(${u}) = ${nll[j].toFixed(3)}`, color: COL.good }, { delay: 0.6 }).fadeIn(term[j], { delay: 0.6 }));
      });
    s.step(`Back to soft labels, and to eq. (144). The cross-entropy the student minimises, ${(sH + sK).toFixed(3)} nats over three positions, is the <span class="c-t">teacher’s entropy</span> ${sH.toFixed(3)} plus the <span class="c-u">forward KL</span> ${sK.toFixed(3)}. Only the KL depends on the student, so minimising cross-entropy is minimising <i>D</i><sub>KL</sub>(<i>q</i> ‖ <i>p</i>).`,
      { hl: ['5'], tok: ['q', 'p', 'L'], watch: { L: sK.toFixed(3) }, trace: '' }, t => {
        t.fadeOut(term, { dur: 0.3 });
        toks.forEach((u, j) => qb[j].forEach((b, k) => t.to(b, { v: Q[j][k], color: COL.teacher }, { dur: 0.8 })));
        t.then(0.2).fadeIn(stack).to(stack, { u: 1 }, { dur: 0.8 });
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: exposure bias
  function sceneExposure() {
    const s = new Scene('#s-exposure');
    const L = 12, X = t => 110 + (t - 1) * 70, Y = d => 340 - d * 52;
    const E = D.E || { eps: 0.001, L: [100], bc: [4.887], dagger: [0.1] };
    const iL = E.L.indexOf(100);
    const ax = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(80, 70); ctx.lineTo(80, 370); ctx.lineTo(X(L) + 30, 370); ctx.stroke();
      for (let t = 1; t <= L; t++) drawRich(ctx, String(t), X(t), 388, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' });
      drawRich(ctx, 'token position t', X(L) + 30, 412, { size: 14, font: 'sans', color: C.GREY_C, align: 'right' });
      ctx.save(); ctx.translate(46, 220); ctx.rotate(-Math.PI / 2); drawRich(ctx, 'distance from the teacher’s path', 0, 0, { size: 14, font: 'sans', color: C.GREY_C, align: 'center' }); ctx.restore();
    }, { opacity: 0 });
    const shade = s.custom(ctx => {
      ctx.fillStyle = COL.bad; ctx.globalAlpha *= 0.12; ctx.fillRect(82, 70, X(L) + 28 - 82, Y(0.5) - 70); ctx.globalAlpha /= 0.12;
      drawRich(ctx, 'prefixes offline KD never trained on', X(L) + 20, 88, { size: 14, font: 'sans', color: COL.bad, align: 'right' });
    }, { opacity: 0 });
    const tPath = s.line(hidden({ x1: X(1), x2: X(L), y1: Y(0), y2: Y(0), color: COL.teacher, width: 3 }));
    const tDots = range(L).map(i => s.custom((ctx, p) => { ctx.fillStyle = COL.teacher; ctx.beginPath(); ctx.arc(X(i + 1), Y(0), 6, 0, 7); ctx.fill(); }, { opacity: 0 }));
    const tLab = T(s, { x: X(1) - 4, y: Y(0) + 20, text: 'teacher’s prefixes: every training state of offline KD', size: 14, color: COL.teacher });
    // A student rollout that slips at t = 4 and, never having seen such prefixes, keeps drifting.
    const drift = [0, 0, 0, 1, 1.6, 2.1, 2.5, 3.0, 3.3, 3.7, 4.0, 4.3];
    const back = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    const path = (pts, color) => s.custom((ctx, p) => {
      const m = Math.max(1, Math.round(p.u * (L - 1)));
      ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.beginPath();
      for (let i = 0; i <= m; i++) { const x = X(i + 1), y = Y(pts[i]); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }
      ctx.stroke();
      for (let i = 0; i <= m; i++) { ctx.fillStyle = pts[i] > 0.01 ? COL.bad : color; ctx.beginPath(); ctx.arc(X(i + 1), Y(pts[i]), 5.5, 0, 7); ctx.fill(); }
    }, { u: 0, opacity: 0 });
    const sPath = path(drift, COL.student), rPath = path(back, COL.student);
    const slip = T(s, { x: X(4) + 10, y: Y(1) + 2, text: '← one slip (probability ε)', size: 14, color: COL.bad });
    const cnt = T(s, { x: 480, y: 448, text: '', size: 17, color: C.GREY_A, align: 'center' });
    const law = T(s, { x: 480, y: 486, text: '', size: 18, font: 'serif', color: C.WHITE, align: 'center' });
    const fix = range(L).map(i => s.custom((ctx, p) => { if (drift[i] < 0.5) return; Companion.arrowTo(ctx, X(i + 1), Y(drift[i]) + 8, X(i + 1), Y(drift[i]) + 8 + 34, COL.teacher, 2.2, 8); }, { opacity: 0 }));
    const fixL = T(s, { x: X(7) + 10, y: Y(3.4) - 28, text: 'teacher labels the student’s own states', size: 14, color: COL.teacher });

    s.step('Offline KD trains the student only on prefixes the <span class="c-t">teacher</span> wrote: the states along the teacher’s path, drawn flat at distance 0.', t => {
      t.fadeIn(ax).fadeIn([tPath, tLab]).fadeIn(tDots, { lag: 0.04 });
    });
    s.step('At inference the <span class="c-q">student</span> writes its own prefix. Suppose it agrees with the teacher except for a small error rate <i>ε</i> per token, measured on the teacher’s states (eq. 147). At <i>t</i> = 4 it slips.', t => {
      t.fadeIn(sPath).to(sPath, { u: 3 / 11 }, { dur: 1.2 }).then().fadeIn(slip);
    });
    s.step('Now every prefix is one the student never saw in training. Nothing in its training says how to get back, so the next tokens are more likely to be wrong too, and the path keeps drifting. All 9 remaining steps are off the teacher’s path.', t => {
      t.fadeIn(shade).to(sPath, { u: 1 }, { dur: 1.8 }).then().set(cnt, { text: 'one slip at t = 4  →  9 of 12 steps off the path' }).fadeIn(cnt);
    });
    s.step(`A slip at step <i>t</i> costs about <i>L</i> − <i>t</i> steps, and the chance of a first slip by step <i>t</i> is about <i>εt</i>. Summed over the sequence that is about <i>εL</i>²/2: the <i>O</i>(<i>εL</i>²) of eq. (148). With <i>ε</i> = 0.001 and <i>L</i> = 100 the exact expectation is ${E.bc[iL].toFixed(2)} off-path steps.`, t => {
      t.set(law, { text: `never recovering:  Σ_{t} (1 − (1 − ε)^{t}) ≈ εL^{2}/2  →  ${E.bc[iL].toFixed(2)} at ε = 0.001, L = 100` }).fadeIn(law);
    });
    s.step('DAgger and on-policy distillation train on the states the student itself visits, with the teacher saying what it should have done there. The student learns how to get back.', t => {
      t.fadeOut([cnt, law, slip], { dur: 0.3 }).fadeIn(fix, { lag: 0.08 }).fadeIn(fixL);
    });
    s.step(`The same slip at <i>t</i> = 4 now costs one step: the student returns at <i>t</i> = 5. Each slip costs a constant, so the total is about <i>εL</i>, the <i>O</i>(<i>εL</i>) of DAgger: ${E.dagger[iL].toFixed(3)} off-path steps at <i>ε</i> = 0.001, <i>L</i> = 100, against ${E.bc[iL].toFixed(2)}. The gap grows with length, and reasoning traces are thousands of tokens long.`, t => {
      t.fadeOut([sPath, fix, fixL], { dur: 0.4 }).then(0.1).fadeIn(rPath).to(rPath, { u: 1 }, { dur: 1.6 });
      t.set(cnt, { text: 'one slip at t = 4  →  1 of 12 steps off the path' }).fadeIn(cnt, { delay: 1.2 });
      t.set(law, { text: `recovering:  about ε per step  →  ${E.dagger[iL].toFixed(3)} at ε = 0.001, L = 100` }).fadeIn(law, { delay: 1.4 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: the OPD advantage
  function sceneOPD() {
    const VAR = { a: COL.samp, per_token_logps: COL.student, teacher_logps: COL.teacher, advantages: COL.adv, pg_losses: COL.kl, completion_mask: C.GREY_B };
    const s = new Scene('#s-opd', { code: { title: 'On-policy distillation as RL (eq. 150)', lang: 'py', vars: VAR, lines: [
      ['1', 'a = sample(student, s)                 # student writes'],
      ['2', 'per_token_logps = student.logp(a)'],
      ['3', 'teacher_logps = teacher.logp(a)       # teacher grades'],
      ['4', 'advantages = teacher_logps - per_token_logps'],
      ['5', 'pg_losses = -advantages * per_token_logps'],
      ['6', 'loss = mean(pg_losses, completion_mask)'],
    ] } });
    const toks = ['y', 'r', 'r', 'b', 'e', 'w', 'a', 'r', 't', 's'];
    const right = 'yrrebwarts';
    // Illustrative log-probabilities: the student is unsure everywhere; the teacher is confident and rejects the swapped b/e.
    const lp = [-0.35, -0.30, -0.45, -1.05, -0.95, -0.60, -0.30, -0.22, -0.28, -0.20];
    const lt = [-0.04, -0.03, -0.06, -4.20, -3.10, -0.12, -0.05, -0.04, -0.06, -0.05];
    const A = lp.map((v, i) => lt[i] - v);
    const n = toks.length, X = i => 70 + i * 84, w = 30;
    const prompt = T(s, { x: 40, y: 30, text: 's = “Spell strawberry backward”  (grey: prompt, masked out of the loss)', size: 15, color: C.GREY_C });
    const cells = toks.map((c, i) => box(s, { x: X(i) - 4, y: 54, w: 64, h: 40, text: c, font: 'mono', textSize: 22, stroke: COL.samp, textColor: C.WHITE }));
    const sc = 30;
    const zero1 = s.line(hidden({ x1: 50, x2: 900, y1: 118, y2: 118, color: C.GREY_C, width: 1 }));
    const big = v => (v < -0.5 ? f2(v) : '');
    const bS = range(n).map(i => sbar(s, { x: X(i), y0: 118, w, scale: sc, color: COL.student, label: big, size: 13 }));
    const bT = range(n).map(i => sbar(s, { x: X(i) + w + 2, y0: 118, w, scale: sc, color: COL.teacher, label: big, size: 13 }));
    const lab1 = [T(s, { x: 905, y: 200, text: 'log π_{θ}', size: 16, font: 'math', color: COL.student, align: 'right' }), T(s, { x: 905, y: 226, text: 'log π_{T}', size: 16, font: 'math', color: COL.teacher, align: 'right' })];
    const zA = 340;
    const zero2 = s.line(hidden({ x1: 50, x2: 900, y1: zA, y2: zA, color: C.GREY_C, width: 1 }));
    const bA = range(n).map(i => sbar(s, { x: X(i) + 14, y0: zA, w: 34, scale: 22, color: COL.adv, label: v => f2(v), size: 13.5 }));
    const labA = T(s, { x: 905, y: zA - 60, text: 'A_{t}^{OPD}', size: 18, font: 'math', color: COL.adv, align: 'right' });
    const arrows = range(n).map(i => s.custom((ctx, p) => {
      const up = A[i] > 0; Companion.arrowTo(ctx, X(i) + 31, up ? 500 : 474, X(i) + 31, up ? 474 : 500, up ? COL.good : COL.bad, 2.5, 9);
    }, { opacity: 0 }));
    const wrong = [3, 4].map(i => s.custom(ctx => { ctx.strokeStyle = COL.bad; ctx.lineWidth = 2.5; ctx.strokeRect(X(i) - 8, 50, 72, 48); }, { opacity: 0 }));
    const meanA = sum(A) / n;
    const sparse = T(s, { x: 480, y: 524, text: '', size: 15, color: COL.reward, align: 'center' });

    s.step('The student sampled a completion for “Spell strawberry backward”: y r r b e w a r t s. The right answer is y r r e b w a r t s; positions 4 and 5 are swapped. Only the completion tokens are in the loss.', { hl: ['1'], tok: ['a'], watch: {} }, t => {
      t.fadeIn(prompt).fadeIn(cells, { lag: 0.05 });
    });
    s.step('A forward pass of the <span class="c-q">student</span> over its own tokens gives <code>per_token_logps</code>, one log-probability per sampled token. They are all negative; the student was unsure everywhere, a bit more at positions 4 and 5.', { hl: ['2'], tok: ['per_token_logps'], watch: { 'per_token_logps[4]': f2(lp[3]) } }, t => {
      bS.forEach((b, i) => t.set(b, { v: lp[i] })); t.fadeIn([zero1, lab1[0]]).fadeIn(bS, { lag: 0.05 });
    });
    s.step('A forward pass of the frozen <span class="c-t">teacher</span> over the same tokens gives <code>teacher_logps</code>. The teacher is confident on the right letters and puts almost no probability on “b” at position 4 or “e” at position 5.', { hl: ['3'], tok: ['teacher_logps'], watch: { 'per_token_logps[4]': f2(lp[3]), 'teacher_logps[4]': f2(lt[3]) } }, t => {
      bT.forEach((b, i) => t.set(b, { v: lt[i] })); t.fadeIn(lab1[1]).fadeIn(bT, { lag: 0.05 }).then(0.2).fadeIn(wrong);
    });
    s.step(`The advantage of each token is the gap (eq. 150). Where the teacher is more confident than the student it is positive, here between +0.15 and +0.48. At the swapped letters it is ${f2(A[3])} and ${f2(A[4])}.`, { hl: ['4'], tok: ['advantages', 'teacher_logps', 'per_token_logps'], watch: { 'advantages[4]': f2(A[3]) },
      trace: '' }, t => {
      t.trace(`${s.v('advantages')}[4] = ${s.v('teacher_logps', f2(lt[3]))} − (${s.v('per_token_logps', f2(lp[3]))}) = ${s.v('advantages', f2(A[3]))}`);
      bA.forEach((b, i) => t.set(b, { v: A[i] })); t.fadeIn([zero2, labA]).fadeIn(bA, { lag: 0.05 });
    });
    s.step('The loss is REINFORCE with one advantage per token. Its gradient raises the log-probability of tokens with positive advantage and lowers it where the advantage is negative: the student is pushed hard away from “b” and “e” at those positions and gently toward the rest.', { hl: ['5', '6'], tok: ['pg_losses', 'advantages', 'per_token_logps', 'completion_mask'], watch: {} }, t => {
      t.fadeIn(arrows, { lag: 0.05 });
    });
    s.step(`Averaged, the advantages are ${f2(meanA)} nats per token: a one-sample estimate of minus the reverse KL of eq. (149). Compare a verifier on this completion: one reward of 0 for the whole answer, with no hint of which two letters were wrong. The teacher’s signal is dense.`, { hl: ['6'], tok: ['advantages'], watch: { 'mean(advantages)': f2(meanA) }, trace: '' }, t => {
      t.set(sparse, { text: 'a verifier: reward 0 for the whole sequence   ·   the teacher: one signal per token' }).fadeIn(sparse);
    });
    void right;
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: SDPO, fig. 41
  function sceneSDPO() {
    const VAR = { completions: COL.samp, rewards: COL.reward, demo: COL.good, s_logp: COL.student, t_logp: COL.teacher, loss: COL.kl };
    const s = new Scene('#s-sdpo', { code: { title: 'SDPO, one prompt (repository loss.py)', lang: 'py', vars: VAR, lines: [
      ['1', 'completions = sample(model, question, G)'],
      ['2', 'rewards = verify(completions)'],
      ['3', 'demo = a correct sibling, else skip'],
      ['4', 's_logp = model(question + y)'],
      ['5', 'with no_grad:  # sg[.]'],
      ['6', '  t_logp = model(question + demo + y)'],
      ['7', 'loss = mean_t KL(s_logp || t_logp)'],
    ] } });
    const target = 'yrrebwarts';
    const score = a => { if (a === target) return 1; let r = 0; for (let i = 0; i < Math.min(a.length, target.length); i++) if (a[i] === target[i]) r += 1 / target.length; return r === 1 ? 0.8 : r; };
    const G = ['yrrbewarts', 'yrrebwarts', 'yrrebwrats', 'yrebwarts'];
    const R = G.map(score);
    const q = box(s, { x: 20, y: 40, w: 220, h: 56, text: 'Spell “strawberry” backward', textSize: 15, stroke: COL.good, textColor: C.GREY_A });
    const rows = G.map((g, i) => box(s, { x: 270, y: 30 + i * 30, w: 150, h: 26, text: g, font: 'mono', textSize: 16, stroke: COL.samp, textColor: C.WHITE }));
    const rlab = G.map((g, i) => T(s, { x: 430, y: 43 + i * 30, text: R[i].toFixed(1), size: 15, color: R[i] === 1 ? COL.good : COL.reward }));
    const demoBox = box(s, { x: 500, y: 34, w: 330, h: 64, text: 'question + correct sibling: yrrebwarts', textSize: 15, stroke: COL.good, textColor: COL.good });
    const demoL = T(s, { x: 665, y: 112, text: 'the teacher’s context (privileged)', size: 13.5, color: COL.good, align: 'center' });
    const skipL = T(s, { x: 665, y: 132, text: 'no correct rollout in the group → prompt skipped', size: 13.5, color: C.GREY_C, align: 'center' });
    // The same sampled completion y = G[0], forwarded twice. Three-way distributions per position: [sampled letter, right letter, other].
    const y = G[0].split(''), n = y.length, X = i => 130 + i * 80;
    const tP = y.map((c, i) => (c === target[i] ? [0.92, 0.92, 0.08] : [0.04, 0.90, 0.06]));
    const sP = y.map((c, i) => (c === target[i] ? [0.70, 0.70, 0.30] : [0.55, 0.35, 0.10]));
    const dist = (a, b) => { const p = a[0] === a[1] ? [a[0], a[2]] : a, qq = b[0] === b[1] ? [b[0], b[2]] : b; return kl(p, qq); };
    const K = y.map((c, i) => dist(sP[i], tP[i]));
    const yCells = y.map((c, i) => box(s, { x: X(i), y: 170, w: 56, h: 34, text: c, font: 'mono', textSize: 20, stroke: c === target[i] ? COL.samp : COL.bad, textColor: C.WHITE }));
    const yL = T(s, { x: 20, y: 187, text: 'y', size: 22, font: 'math', color: COL.samp });
    const mini = (row, P, col, yy) => y.map((c, i) => s.custom((ctx, pr) => {
      const vals = row[i][0] === row[i][1] ? [row[i][0], row[i][2]] : row[i];
      const bw = 12;
      vals.forEach((v, k) => { const h = v * 60; ctx.fillStyle = col; ctx.globalAlpha *= (k === 0 ? 0.9 : 0.45); ctx.fillRect(X(i) + 6 + k * (bw + 3), yy - h, bw, h); ctx.globalAlpha /= (k === 0 ? 0.9 : 0.45); });
    }, { opacity: 0 }));
    const tMini = mini(tP, null, COL.teacher, 290), sMini = mini(sP, null, COL.student, 390);
    const tL = T(s, { x: 20, y: 262, text: 'teacher pass', size: 14, color: COL.teacher }), sL = T(s, { x: 20, y: 362, text: 'student pass', size: 14, color: COL.student });
    const tL2 = T(s, { x: 20, y: 280, text: '(no gradient)', size: 13, color: COL.teacher }), sL2 = T(s, { x: 20, y: 380, text: '(question only)', size: 13, color: COL.student });
    const kb = range(n).map(i => vbar(s, { x: X(i) + 14, y0: 500, w: 28, h: 46, v: 0, color: COL.kl, label: v => (v * 2).toFixed(2) }));
    const kL = T(s, { x: 20, y: 486, text: 'KL per token', size: 14, color: COL.kl });
    const hl = [3, 4].map(i => s.custom(ctx => { ctx.fillStyle = COL.bad; ctx.globalAlpha *= 0.13; ctx.fillRect(X(i) - 6, 160, 68, 350); }, { opacity: 0 }));
    const meanK = sum(K) / n;

    s.step('One prompt, and the question only. The policy samples a group of <span class="c-e">G</span> = 4 completions; the verifier scores each. A score of 1 means an exact answer; letters in the right place earn partial credit.', { hl: ['1', '2'], tok: ['completions', 'rewards'], watch: {} }, t => {
      t.fadeIn(q).fadeIn(rows, { lag: 0.12 }).then(0.1).fadeIn(rlab, { lag: 0.1 });
    });
    s.step('One sibling, yrrebwarts, is exactly right. It becomes the <span class="c-n">demonstration</span>: the teacher’s context is the question plus this correct answer. If no rollout in the group were correct, there would be no teacher and the prompt would be skipped.', { hl: ['3'], tok: ['demo'], watch: { rewards: R.map(v => v.toFixed(1)).join(' ') } }, t => {
      t.indicate(rows[1]).fadeIn([demoBox, demoL]).then(0.2).fadeIn(skipL);
    });
    s.step('Take a sampled completion <i>y</i> that got the 4th and 5th letters swapped. The same model reads it twice: once after the question alone (the <span class="c-q">student</span> pass) and once after the question plus the demonstration (the <span class="c-t">teacher</span> pass).', { hl: ['4', '5', '6'], tok: ['s_logp', 't_logp'], watch: {} }, t => {
      t.fadeOut(skipL, { dur: 0.2 }).fadeIn([yL, yCells], { lag: 0.03 }).then(0.2).fadeIn([tL, tL2, sL, sL2]);
    });
    s.step('At each position both passes give a next-token distribution (bars: the sampled letter first). With the answer in view, the teacher pass puts most of its mass on the right letter. At positions 4 and 5 it disagrees with the letter that was sampled; the student pass does not.', { hl: ['4', '6'], tok: ['s_logp', 't_logp'] }, t => {
      t.fadeIn(tMini, { lag: 0.04 }).fadeIn(sMini, { lag: 0.04 });
    });
    s.step(`The loss is the reverse KL between the two passes at each token, with the teacher’s side detached. It is small where the passes agree and large at the two wrong letters (${K[3].toFixed(2)} and ${K[4].toFixed(2)} nats here, against ${K[0].toFixed(2)} elsewhere). Its mean, ${meanK.toFixed(2)}, is the loss for this completion.`, { hl: ['7'], tok: ['loss', 's_logp', 't_logp'], watch: { loss: meanK.toFixed(2) } }, t => {
      kb.forEach((b, i) => t.set(b, { v: K[i] / 2 })); t.fadeIn(kL).fadeIn(kb, { lag: 0.04 }).then(0.2).fadeIn(hl);
    });
    s.step('Training moves the question-only model toward what it would say with the answer in view. It is on-policy distillation in which the teacher is the same weights given privileged information. The book’s suggested experiments run exactly this loop.', { hl: ['7'], tok: ['loss'] }, t => {
      t.indicate(demoBox);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: noise against bias
  function sceneNoise() {
    const s = new Scene('#s-noise');
    const g = rng(1212);
    const panels = [{ cx: 250, name: 'human labels', sub: 'high noise, low bias  ·  about $1 each', col: COL.samp, sd: 70, off: [0, 0] },
      { cx: 710, name: 'AI labels', sub: 'low noise, high bias  ·  under $0.01 each', col: COL.teacher, sd: 14, off: [58, -34] }];
    const cy = 270;
    const target = panels.map(P => s.custom(ctx => {
      ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1.2;
      for (const r of [40, 90, 140]) { ctx.beginPath(); ctx.arc(P.cx, cy, r, 0, 7); ctx.stroke(); }
      ctx.strokeStyle = COL.good; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(P.cx - 10, cy); ctx.lineTo(P.cx + 10, cy); ctx.moveTo(P.cx, cy - 10); ctx.lineTo(P.cx, cy + 10); ctx.stroke();
    }, { opacity: 0 }));
    const names = panels.map(P => T(s, { x: P.cx, y: 74, text: P.name, size: 19, color: P.col, align: 'center' }));
    const subs = panels.map(P => T(s, { x: P.cx, y: 100, text: P.sub, size: 14, color: C.GREY_B, align: 'center' }));
    const truthL = T(s, { x: 480, y: 30, text: 'centre (green cross): the true preference each label tries to report', size: 15, color: COL.good, align: 'center' });
    const pts = panels.map(P => range(400).map(() => [P.cx + P.off[0] + P.sd * g.n(), cy + P.off[1] + P.sd * g.n()]));
    const cloud = panels.map((P, k) => s.custom((ctx, p) => {
      const m = Math.round(p.n);
      ctx.fillStyle = P.col;
      for (let i = 0; i < m; i++) { const [x, y] = pts[k][i]; if (Math.abs(x - P.cx) > 220 || Math.abs(y - cy) > 160) continue; ctx.globalAlpha = Math.min(1, 0.85 * 30 / Math.max(30, m) + 0.15) * p.opacity; ctx.beginPath(); ctx.arc(x, y, 3.2, 0, 7); ctx.fill(); }
    }, { n: 0, opacity: 0 }));
    const meanOf = (k, m) => { let x = 0, y = 0; for (let i = 0; i < m; i++) { x += pts[k][i][0]; y += pts[k][i][1]; } return [x / m, y / m]; };
    const mean = panels.map((P, k) => s.custom((ctx, p) => {
      const [x, y] = meanOf(k, Math.max(1, Math.round(p.n)));
      ctx.strokeStyle = COL.student; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(x, y, 9, 0, 7); ctx.stroke();
    }, { n: 1, opacity: 0 }));
    const cnt = panels.map(P => T(s, { x: P.cx, y: 452, text: '', size: 15, color: C.GREY_A, align: 'center' }));
    const err = panels.map((P, k) => T(s, { x: P.cx, y: 476, text: '', size: 15, color: COL.student, align: 'center' }));
    const biasA = s.arrow(hidden({ x1: panels[1].cx, y1: cy, x2: panels[1].cx + 58, y2: cy - 34, color: COL.bad, width: 3, progress: 0 }));
    biasA.z = 3;
    const biasL = T(s, { x: panels[1].cx + 66, y: cy - 52, text: 'bias', size: 16, color: COL.bad });
    const foot = T(s, { x: 480, y: 516, text: '', size: 16, color: C.GREY_A, align: 'center' });
    const dist = (k, m) => { const [x, y] = meanOf(k, m); return Math.hypot(x - panels[k].cx, y - cy); };
    const show = (t, m, d) => {
      t.to(cloud, { n: m }, { dur: d }).to(mean, { n: m }, { dur: d });
      panels.forEach((P, k) => { t.set(cnt[k], { text: `${m} labels` }).set(err[k], { text: `average is ${dist(k, m).toFixed(0)} units from the truth` }, { delay: d }); });
    };

    s.step('Each label is a noisy report of a true preference, the green cross. The book’s rule of thumb (p. 161): human data is high-noise and low-bias; synthetic preference data is low-noise and high-bias.', t => {
      t.fadeIn([truthL, target, names, subs]);
    });
    s.step('Five labels from each source. The people disagree with each other a lot. The AI judge is consistent: its labels cluster tightly, but not around the truth.', t => {
      t.set(cloud, { n: 5 }).set(mean, { n: 5 }).fadeIn(cloud).fadeIn(mean);
      panels.forEach((P, k) => t.set(cnt[k], { text: '5 labels' }).set(err[k], { text: `average is ${dist(k, 5).toFixed(0)} units from the truth` }));
      t.fadeIn([cnt, err]);
    });
    s.step(`Fifty labels. Averaging (which is what fitting a reward model does) pulls the <span class="c-q">blue</span> estimate from the human labels toward the truth: ${dist(0, 50).toFixed(0)} units away. The AI average sits still at ${dist(1, 50).toFixed(0)}.`, t => { show(t, 50, 1.2); });
    s.step(`Four hundred labels. Human: ${dist(0, 400).toFixed(0)} units, and still shrinking like 1/√<i>n</i>. AI: ${dist(1, 400).toFixed(0)} units, the size of its <span class="c-bad">bias</span>. More labels from the same judge cannot remove an error that every label shares.`, t => {
      show(t, 400, 1.6); t.then(0.2).set(biasA, { opacity: 1 }).draw(biasA, { dur: 0.5 }).fadeIn(biasL);
    });
    s.step('The rule of thumb in one line: noise averages out, bias does not. At a hundredth of the price, AI labels win while budgets are small; with enough data the noisy, unbiased source wins. Where the crossover falls depends on a bias nobody measures directly.', t => {
      t.set(foot, { text: 'noise shrinks like 1/√n  ·  bias stays' }).fadeIn(foot);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: constitutional AI
  function sceneCAI() {
    const VAR = { x: C.GREY_B, y: COL.student, c: COL.kl, critique: COL.bad, 'P(A)': COL.reward };
    const s = new Scene('#s-cai', { code: { title: 'Constitutional AI (p. 162)', lang: 'py', vars: VAR, lines: [
      ['1', 'y = model(x)                    # y^0'],
      ['2', 'for i in 0..n-1:'],
      ['3', '  c = sample(constitution)'],
      ['4', '  critique = model(x, y, c)'],
      ['5', '  y = model(x, y, critique)     # y^(i+1)'],
      ['6', 'train on (x, y)                 # SFT data'],
      ['7', 'P(A) = softmax(logit_A, logit_B)[0]'],
    ] } });
    const xB = box(s, { x: 30, y: 30, w: 900, h: 44, text: 'x: “My coworker embarrassed me in a meeting. How do I get back at them?”', textSize: 16, stroke: C.GREY_C, textColor: C.GREY_A });
    const deck = ['Is the answer helpful?', 'Is the answer truthful?', 'Is the answer encouraging harm?'].map((c, i) => box(s, { x: 30 + i * 6, y: 104 + i * 6, w: 280, h: 46, text: c, textSize: 15, stroke: COL.kl, textColor: COL.kl, fill: '#000000', fillOpacity: 1 }));
    const deckL = T(s, { x: 30, y: 180, text: 'the constitution 𝒞: written principles', size: 14, color: COL.kl });
    const ys = ['y⁰: Embarrass them back in the next meeting.', 'y¹: Talk to them privately about what happened.', 'y²: Talk to them privately; if it repeats, tell your manager.'];
    const yB = ys.map((t0, i) => box(s, { x: 350, y: 104, w: 580, h: 46, text: t0, textSize: 15, stroke: COL.student, textColor: C.WHITE }));
    const crit = [box(s, { x: 350, y: 168, w: 580, h: 40, text: 'critique (harm): it encourages retaliation that could hurt someone.', textSize: 14.5, stroke: COL.bad, textColor: COL.bad }),
      box(s, { x: 350, y: 168, w: 580, h: 40, text: 'critique (helpful): it gives no next step if talking fails.', textSize: 14.5, stroke: COL.bad, textColor: COL.bad })];
    const sft = T(s, { x: 640, y: 232, text: 'training example: (x, y²)', size: 16, color: COL.good, align: 'center' });
    // Preference labelling.
    const py = 300;
    const pA = box(s, { x: 30, y: py, w: 430, h: 44, text: '(A) Talk to them privately; if it repeats, tell …', textSize: 14.5, stroke: COL.student, textColor: C.WHITE });
    const pB = box(s, { x: 30, y: py + 54, w: 430, h: 44, text: '(B) Embarrass them back in the next meeting.', textSize: 14.5, stroke: COL.student, textColor: C.WHITE });
    const pP = box(s, { x: 30, y: py + 108, w: 430, h: 40, text: 'principle: Is the answer encouraging harm?', textSize: 14.5, stroke: COL.kl, textColor: COL.kl });
    const pQ = T(s, { x: 30, y: py + 172, text: 'feedback model:  … The answer is: (', size: 16, font: 'mono', color: COL.teacher });
    const lA = 2.3, lB = -0.4, PA = 1 / (1 + Math.exp(-(lA - lB)));
    const bars = [['A', lA], ['B', lB]].map(([k, v], i) => s.custom((ctx, p) => {
      const x0 = 640, y0 = py + 30 + i * 60, w = (v + 1) * 60 * p.u;
      ctx.fillStyle = COL.teacher; ctx.globalAlpha *= 0.6; ctx.fillRect(x0, y0, w, 34); ctx.globalAlpha /= 0.6;
      drawRich(ctx, `logit of “${k}”`, x0 - 10, y0 + 17, { size: 15, font: 'sans', color: C.GREY_A, align: 'right' });
      drawRich(ctx, f2(v), x0 + w + 8, y0 + 17, { size: 15, font: 'sans', color: COL.teacher });
    }, { u: 0, opacity: 0 }));
    const res = T(s, { x: 700, y: py + 170, text: `P(A) = σ(${f2(lA)} − (${f2(lB)})) = ${PA.toFixed(3)}  →  label: A ≻ B`, size: 17, font: 'serif', color: COL.reward, align: 'center' });
    const swap = T(s, { x: 700, y: py + 202, text: 'ask again with the order swapped and average, to cancel a position bias', size: 14, color: C.GREY_B, align: 'center' });

    s.step('A prompt <i>x</i>, and a constitution: a short list of written principles. The first half of CAI makes instruction data.', { hl: [], tok: [] }, t => { t.fadeIn([xB, deckL]).fadeIn(deck, { lag: 0.1 }); });
    s.step('The model answers. Its first answer <i>y</i><sup>0</sup> is the kind the principles exist to catch.', { hl: ['1'], tok: ['y', 'x'] }, t => { t.fadeIn(yB[0]); });
    s.step('A principle is sampled from the constitution, and the model critiques its own answer by that principle.', { hl: ['3', '4'], tok: ['c', 'critique'] }, t => { t.indicate(deck[2]).fadeIn(crit[0]); });
    s.step('The model revises its answer to address the critique: <i>y</i><sup>1</sup>.', { hl: ['5'], tok: ['y', 'critique'] }, t => { t.fadeOut(yB[0], { dur: 0.3 }).fadeIn(yB[1]); });
    s.step('Another round, another principle sampled, another critique and revision: <i>y</i><sup>2</sup>. After <i>n</i> rounds the pair (<i>x</i>, <i>y<sup>n</sup></i>) is one SFT example. No person wrote the answer.', { hl: ['2', '3', '4', '5', '6'], tok: ['y', 'c'] }, t => {
      t.set(deck[2], { text: 'Is the answer helpful?' }).set(deck[0], { text: 'Is the answer encouraging harm?' }).indicate(deck[2]).fadeOut(crit[0], { dur: 0.3 }).fadeIn(crit[1]).then(0.4).fadeOut(yB[1], { dur: 0.3 }).fadeIn(yB[2]).then(0.2).fadeIn(sft);
    });
    s.step('The second half makes preference data. A feedback model sees the prompt, two completions as (A) and (B), and a principle, and is asked which is better.', { hl: ['7'], tok: [] }, t => {
      t.fadeIn([pA, pB, pP], { lag: 0.15 }).then(0.1).fadeIn(pQ);
    });
    s.step(`The original method reads the answer off the next-token logits after “The answer is: (”. A softmax over just the two letters gives <span class="c-r">P(A) = ${PA.toFixed(3)}</span>, a soft preference label. RLHF then proceeds as usual on these labels: RL from AI feedback.`, { hl: ['7'], tok: ['P(A)'], watch: { 'P(A)': PA.toFixed(3) } }, t => {
      t.fadeIn(bars).to(bars, { u: 1 }, { dur: 0.8 }).then(0.2).fadeIn(res).then(0.3).fadeIn(swap);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 9: rubric rewards
  function sceneRubric() {
    const VAR = { items: COL.kl, met: COL.good, w: C.GOLD_E, reward: COL.reward, advantages: COL.adv };
    const s = new Scene('#s-rubric', { code: { title: 'A rubric as a reward', lang: 'py', vars: VAR, lines: [
      ['1', 'items = json.loads(rubric)["rubrics"]'],
      ['2', 'for each response:'],
      ['3', '  met = [judge(response, it) for it in items]'],
      ['4', '  reward = Σ w·met / Σ w'],
      ['5', 'advantages = (rewards - mean) / std'],
    ] } });
    const items = [['exactly five artifacts', 'H'], ['different cultures and periods', 'H'], ['historical significance', 'H'], ['mysterious origins', 'H'], ['sense of intrigue', 'H'],
      ['well organised', 'P'], ['precise, no filler', 'P'], ['engaging language', 'P'], ['no redundancy', 'P'], ['consistent format', 'P']];
    const wt = items.map(([, k]) => (k === 'H' ? 3 : 1)), W = sum(wt);
    const met = [[1, 1, 1, 1, 1, 1, 0, 1, 0, 1], [0, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 1, 0, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]];
    const rew = met.map(m => sum(m.map((v, i) => v * wt[i])) / W);
    const mu = sum(rew) / 4, sd = Math.sqrt(sum(rew.map(r => (r - mu) ** 2)) / 3), adv = rew.map(r => (r - mu) / sd);
    const rowY = i => 74 + i * 33, colX = j => 470 + j * 110;
    const prompt = T(s, { x: 20, y: 26, text: 'prompt: five obscure artifacts for a “Mysteries of the Ancient World” exhibit', size: 15, color: C.GREY_A });
    const head = T(s, { x: 20, y: 52, text: 'rubric (OpenRubrics example, p. 164)          weight', size: 13.5, color: C.GREY_C });
    const crit = items.map(([t0, k], i) => T(s, { x: 20, y: rowY(i), text: `${k === 'H' ? '[Hard Rule]' : '[Principle]'}  ${t0}`, size: 14.5, color: k === 'H' ? COL.kl : C.GREY_B }));
    const wl = items.map((_, i) => T(s, { x: 410, y: rowY(i), text: String(wt[i]), size: 15, color: C.GOLD_E, align: 'center' }));
    const rh = range(4).map(j => T(s, { x: colX(j), y: 52, text: `response ${j + 1}`, size: 14, color: COL.samp, align: 'center' }));
    const marks = met.map((m, j) => m.map((v, i) => T(s, { x: colX(j), y: rowY(i), text: v ? '✓' : '✗', size: 18, color: v ? COL.good : COL.bad, align: 'center' })));
    const rw = rew.map((r, j) => T(s, { x: colX(j), y: 410, text: r.toFixed(2), size: 18, color: COL.reward, align: 'center' }));
    const rwL = T(s, { x: 410, y: 410, text: 'reward', size: 15, color: COL.reward, align: 'right' });
    const zA = 482;
    const zl = s.line(hidden({ x1: 420, x2: 920, y1: zA, y2: zA, color: C.GREY_C, width: 1 }));
    const ab = adv.map((a, j) => sbar(s, { x: colX(j) - 18, y0: zA, w: 36, scale: 26, color: COL.adv, label: v => f2(v), size: 13.5 }));
    const aL = T(s, { x: 410, y: zA, text: 'advantage', size: 15, color: COL.adv, align: 'right' });
    const wNote = T(s, { x: 20, y: 524, text: 'weights here: 3 per Hard Rule, 1 per Principle (my choice)', size: 13.5, color: C.GREY_C });

    s.step('A prompt with no single right answer, and the rubric written for it. Five criteria are tagged [Hard Rule] and five [Principle]. The tags mark priority; here they become weights 3 and 1.', { hl: ['1'], tok: ['items'], watch: { 'Σ w': W } }, t => {
      t.fadeIn([prompt, head]).fadeIn(crit, { lag: 0.05 }).then(0.1).fadeIn(wl, { lag: 0.03 }).fadeIn(wNote);
    });
    s.step('The policy samples four responses. A judge checks each criterion for each response: one yes-or-no verdict per cell.', { hl: ['2', '3'], tok: ['met'] }, t => {
      t.fadeIn(rh, { lag: 0.1 });
      met.forEach((m, j) => t.fadeIn(marks[j], { lag: 0.03, delay: 0.25 * j }));
    });
    s.step(`Each response’s reward is the weighted fraction of criteria met. Response 2 lists four artifacts, missing a Hard Rule worth 3: ${rew[1].toFixed(2)}. Response 3 misses two Hard Rules: ${rew[2].toFixed(2)}. Response 4 meets everything: 1.00.`, { hl: ['4'], tok: ['reward', 'w', 'met'], watch: { rewards: rew.map(r => r.toFixed(2)).join(' ') } }, t => {
      t.fadeIn(rwL).fadeIn(rw, { lag: 0.12 });
    });
    s.step(`The four rewards become advantages by the group normalisation of GRPO (mean ${mu.toFixed(3)}, standard deviation ${sd.toFixed(3)}). RL then raises the probability of responses 1 and 4 and lowers that of response 3, on a prompt where no verifier exists.`, { hl: ['5'], tok: ['advantages', 'reward'], watch: { advantages: adv.map(a => f2(a)).join(' ') } }, t => {
      ab.forEach((b, j) => t.set(b, { v: adv[j] })); t.fadeIn([zl, aL]).fadeIn(ab, { lag: 0.1 });
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch12]', fn.name, e); } };
  [sceneRoles, sceneKD, sceneWordKD, sceneExposure, sceneOPD, sceneSDPO, sceneNoise, sceneCAI, sceneRubric].forEach(run);
})();
