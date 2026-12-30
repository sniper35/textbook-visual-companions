/* Lambert, RLHF, Chapter 10 (The nature of preferences) — scenes. Interactive and measured figures are in ch10-widgets.js.
 * Measured numbers come from window.CH10 (assets/ch10-data.js, written by checks/ch10_preferences.py). */
(function () {
  'use strict';
  const { Scene, C, bar, rng, drawRich, arrowTo } = Companion;
  const D = window.CH10 || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.0004 ? '−' : '') + Math.abs(v).toFixed(3);
  const pc = v => (100 * v).toFixed(1) + '%';
  const sig = z => 1 / (1 + Math.exp(-z));

  // The book-wide colour key, plus two rater groups for this chapter.
  const COL = { pol: C.BLUE, frozen: C.TEAL, r: C.GOLD, adv: C.ORANGE, V: C.MAROON_A, hold: C.PURPLE_A, good: C.GREEN, bad: C.RED,
    rater: C.PINK, now: C.YELLOW, g1: C.GREY_A, g2: C.PINK, grey: C.GREY_C, target: C.TEAL };

  const T = (s, x, y, text, o = {}) => s.text(hidden(Object.assign({ x, y, text, size: 16, font: 'sans', color: C.GREY_A, align: 'center' }, o)));
  const box = (s, x, y, w, h, text, o = {}) => s.cell(hidden(Object.assign({ x, y, w, h, text, radius: 8, font: 'sans', textSize: 16, stroke: C.GREY_B, textColor: C.GREY_A }, o)));
  const dot = (s, p) => s.custom((ctx, q) => { ctx.fillStyle = q.color; ctx.beginPath(); ctx.arc(q.x, q.y, q.r, 0, 2 * Math.PI); ctx.fill(); },
    Object.assign({ x: 0, y: 0, r: 6, opacity: 0, color: COL.rater }, p));
  // A polyline drawn up to the fraction u of its length; optional arrow head at the end.
  function path(s, pts, o = {}) {
    const seg = []; let L = 0;
    for (let i = 1; i < pts.length; i++) { const d = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); seg.push(d); L += d; }
    return s.custom((ctx, q) => {
      if (q.u <= 0) return;
      const lim = L * Math.min(1, q.u);
      ctx.strokeStyle = q.color; ctx.lineWidth = o.width || 4; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
      ctx.setLineDash(o.dash || []); ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
      let acc = 0, ex = pts[0][0], ey = pts[0][1], px = ex, py = ey;
      for (let i = 1; i < pts.length; i++) {
        px = ex; py = ey;
        if (acc + seg[i - 1] >= lim) { const f = (lim - acc) / seg[i - 1]; ex = pts[i - 1][0] + f * (pts[i][0] - pts[i - 1][0]); ey = pts[i - 1][1] + f * (pts[i][1] - pts[i - 1][1]); ctx.lineTo(ex, ey); break; }
        acc += seg[i - 1]; ex = pts[i][0]; ey = pts[i][1]; ctx.lineTo(ex, ey);
      }
      ctx.stroke(); ctx.setLineDash([]);
      if (o.head && q.u >= 0.99) { const n = pts.length; arrowTo(ctx, pts[n - 2][0], pts[n - 2][1], pts[n - 1][0], pts[n - 1][1], q.color, o.width || 2.5, 10); }
    }, { u: 0, opacity: 0, color: o.color || C.WHITE });
  }
  const quad = (a, c, b, n = 40) => range(n + 1).map(i => { const t = i / n; return [(1 - t) * (1 - t) * a[0] + 2 * (1 - t) * t * c[0] + t * t * b[0], (1 - t) * (1 - t) * a[1] + 2 * (1 - t) * t * c[1] + t * t * b[1]]; });
  // A smooth step between two horizontal levels, from x0 to x1.
  const ramp = (x0, y0, x1, y1, n = 24) => range(n + 1).map(i => { const t = i / n, e = t * t * (3 - 2 * t); return [x0 + (x1 - x0) * t, y0 + (y1 - y0) * e]; });

  // ------------------------------------------------------------------ scene 1: a fact has a checker, a poem has a vote
  function sceneFact() {
    const s = new Scene('#s-fact');
    const div = s.line(hidden({ x1: 470, y1: 30, x2: 470, y2: 510, color: '#2a2e3a', width: 2 }));
    const hL = T(s, 240, 30, 'a question with an answer', { size: 18, color: C.GREY_B });
    const hR = T(s, 715, 30, 'a question of taste', { size: 18, color: C.GREY_B });
    const pL = box(s, 30, 58, 420, 54, 'Who is the president of the United States?', { textSize: 16, stroke: C.GREY_C });
    const pR = box(s, 490, 58, 450, 54, 'Write me a short poem about an optimistic goldfish.', { textSize: 16, stroke: C.GREY_C });
    const aL = [box(s, 40, 150, 190, 50, 'answer 1: the right name', { textSize: 14 }), box(s, 250, 150, 190, 50, 'answer 2: a wrong name', { textSize: 14 })];
    const chk = box(s, 40, 250, 400, 50, 'checker: compare with the public record', { stroke: COL.r, textColor: COL.r });
    const rew = [T(s, 135, 350, 'r = 1', { size: 26, font: 'math', color: COL.r }), T(s, 345, 350, 'r = 0', { size: 26, font: 'math', color: COL.r })];
    const arL = [s.arrow(hidden({ x1: 135, y1: 204, x2: 180, y2: 246, color: C.GREY_C })), s.arrow(hidden({ x1: 345, y1: 204, x2: 300, y2: 246, color: C.GREY_C })),
      s.arrow(hidden({ x1: 180, y1: 304, x2: 140, y2: 330, color: COL.r })), s.arrow(hidden({ x1: 300, y1: 304, x2: 340, y2: 330, color: COL.r }))];
    const noteL = T(s, 240, 410, 'one right answer: a reward you can write down', { size: 16, color: C.GREY_B });
    const poems = [box(s, 500, 140, 205, 46, 'poem 1'), box(s, 725, 140, 205, 46, 'poem 2')];
    const lines = [T(s, 602, 204, '“A little goldfish, bright and bold …”', { size: 13, font: 'serif', color: C.GREY_B }), T(s, 827, 204, '“In a bowl of curved glass …”', { size: 13, font: 'serif', color: C.GREY_B })];
    const votes = [1, 1, 2, 1, 2, 1, 1, 2, 1, 2];        // hypothetical: six for poem 1, four for poem 2
    const raters = votes.map((v, i) => dot(s, { x: 530 + i * 42, y: 250, r: 9 }));
    const slot = (v, n) => [v === 1 ? 545 + (n % 3) * 30 : 770 + (n % 3) * 30, 300 + Math.floor(n / 3) * 28];
    const rLab = T(s, 715, 226, '', { size: 14, color: COL.rater });
    const cnt = [T(s, 690, 318, '6', { size: 24, color: COL.rater, align: 'left' }), T(s, 905, 318, '4', { size: 24, color: COL.rater, align: 'left' })];
    const prob = T(s, 715, 400, 'P(poem 1 ≻ poem 2) = 6/10 = 0.6', { size: 20, font: 'math', color: C.WHITE });
    const gap = T(s, 715, 440, 'r(1) − r(2) = ln(0.6 / 0.4) = 0.41', { size: 20, font: 'math', color: COL.r });
    const other = T(s, 715, 485, 'another pool votes 3 to 7:  gap ln(0.3 / 0.7) = −0.85', { size: 16, color: COL.rater });

    s.step('Two prompts from the start of the chapter. On the left, a question with one right answer. On the right, the author’s request for a poem, answered by two models.', t => {
      t.fadeIn([div, hL, hR, pL, pR]).fadeIn(aL, { lag: 0.1 }).fadeIn([poems, lines], { lag: 0.1 });
    });
    s.step('A factual question has a <b>checker</b>. Compare the answer with the record and you have a <span class="c-r">reward</span> of 1 or 0. Nobody needs to be asked.', t => {
      t.draw(arL.slice(0, 2), { dur: 0.4 }).fadeIn(arL.slice(0, 2), { dur: 0.1 }).then().fadeIn(chk).then(0.2).fadeIn(arL.slice(2), { dur: 0.1 }).draw(arL.slice(2), { dur: 0.4 }).fadeIn(rew, { lag: 0.2 }).fadeIn(noteL);
    });
    s.step('There is no checker for poems. All you can do is ask people. Here ten <span class="c-e">raters</span> read both poems (the votes are made up for the picture).', t => {
      t.set(rLab, { text: 'ten raters' }).fadeIn(rLab).fadeIn(raters, { lag: 0.05 });
    });
    s.step('Six prefer poem 1 and four prefer poem 2. Neither answer is wrong; the raters disagree, and the disagreement is part of the data.', t => {
      t.fadeOut(rLab, { dur: 0.2 });
      const n = { 1: 0, 2: 0 };
      raters.forEach((d, i) => { const [x, y] = slot(votes[i], n[votes[i]]++); t.to(d, { x, y, r: 8 }, { dur: 0.7, delay: i * 0.06 }); });
      t.then(0.1).fadeIn(cnt, { lag: 0.2 });
    });
    s.step('So the training target is a <b>probability</b>, 0.6, not a fact. A Bradley–Terry reward model (Chapter 5) turns it into a gap between two <span class="c-r">scores</span>: ln(0.6 / 0.4) = 0.41.', t => {
      t.fadeIn(prob).then(0.3).fadeIn(gap).indicate(gap, { color: COL.r, scale: 1.06 });
    });
    s.step('Ask a different pool and the target can flip: a 3 to 7 vote gives a gap of ln(0.3 / 0.7) = −0.85. Who is asked is part of what the reward model learns. Section 10.5 comes back to this.', t => {
      t.fadeIn(other).indicate(other, { color: COL.rater, scale: 1.04 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: the book's Figure 32, field by field
  function sceneTimeline() {
    const s = new Scene('#s-timeline', { poster: 7 });
    const X = y => 40 + (y - 1890) * (700 - 40) / (2025 - 1890), AX = 488;
    const G = '#6f9e4f', ARR = '#8a8a8a';
    const axis = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.5; ctx.setLineDash([4, 5]); ctx.beginPath(); ctx.moveTo(X(1890), AX); ctx.lineTo(X(1900), AX); ctx.stroke(); ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(X(1900), AX); ctx.lineTo(X(2025), AX); ctx.stroke(); arrowTo(ctx, X(2024), AX, X(2027), AX, C.GREY_B, 1.5, 9);
      for (let y = 1900; y <= 2020; y += 10) { ctx.beginPath(); ctx.moveTo(X(y), AX); ctx.lineTo(X(y), AX + 6); ctx.stroke(); drawRich(ctx, String(y), X(y), AX + 22, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' }); }
    }, { opacity: 0 });
    const field = (name, sub, x, y, pts, o = {}) => ({
      t: T(s, x, o.below ? y + 24 : y - 20, name, { size: 16, bold: true, color: C.WHITE, align: 'left' }),
      sub: [],
      line: path(s, pts, { color: G, width: 4, dash: o.dash }),
      tick: s.line(hidden({ x1: pts[0][0], y1: y - 10, x2: pts[0][0], y2: y, color: G, width: 4 })),
    });
    const show = (t, f) => { t.fadeIn([f.t, f.sub, f.tick], { dur: 0.4 }).fadeIn(f.line, { dur: 0.1 }).to(f.line, { u: 1 }, { dur: 1.2 }); };
    const yP = 456, yE = 456, yPs = 396, yDL = 336, yLLM = 276, yOC = 216, yRL = 156, yDRL = 96, yH = 205, xH = 760;
    const phil = field('Philosophy', 'existence and meaning of preferences', X(1891), yP, [[X(1890), yP], [X(1910), yP]]);
    const psy = field('Psychology', 'rewards, trial-and-error learning', X(1910), yPs, [[X(1910), yPs], [X(1937), yPs]]);
    const eco = field('Economics & decision theory', 'individual preferences, methods for comparing them', X(1947), yE, [[X(1947), yE], [X(2003), yE]]);
    const oc = field('Optimal control', 'dynamic programming, mathematical underpinnings', X(1946), yOC, [[X(1946), yOC], ...ramp(X(1977), yOC, X(1983), yRL)]);
    const dl = field('Deep learning', 'neural networks, scaling of data and problem complexity', X(1940), yDL, [[X(1940), yDL], ...ramp(X(2012), yDL, X(2017), yLLM)]);
    const rl = field('Reinforcement learning', 'rewards, agents and AI tools together', X(1975), yRL, [[X(1975), yRL], ...ramp(X(2013), yRL, X(2016), yDRL)]);
    const drl = field('Deep RL', 'high-profile successes: DQN, AlphaGo', X(2013), yDRL, [[X(2013), yDRL], ...ramp(X(2021), yDRL, xH, yH)]);
    const llm = field('Large language models', 'Transformer, GPT, BERT', X(2016), yLLM, [[X(2016), yLLM], ...ramp(X(2021), yLLM, xH, yH)], { below: true });
    const rlhfLine = path(s, [[xH, yH], [950, yH]], { color: G, width: 5 });
    const rlhfT = T(s, 785, yH - 50, 'RLHF', { size: 30, bold: true, color: COL.r, align: 'left' });
    const rlhfS = T(s, 785, yH - 22, 'from human feedback', { size: 13, color: C.GREY_B, align: 'left' });
    const arrows = {
      philEco: path(s, quad([X(1905), yP - 34], [X(1915), yE - 62], [X(1945), yE - 26]), { color: ARR, width: 2.2, head: true }),
      psyEco: path(s, quad([X(1920), yPs + 6], [X(1925), yE - 16], [X(1945), yE - 14]), { color: ARR, width: 2.2, head: true }),
      psyRL: path(s, quad([X(1924), yPs - 34], [X(1932), yRL - 20], [X(1973), yRL - 20]), { color: ARR, width: 2.2, head: true }),
      ecoH: path(s, quad([X(2004), yE], [880, yE + 14], [870, yH + 40]), { color: ARR, width: 2.2, head: true }),
    };
    const key = T(s, 940, 528, 'green: continuous development · grey arrow: motivation', { size: 13, color: C.GREY_C, align: 'right' });

    s.step('The book’s Figure 32 starts with <b>philosophy</b>: whether preferences exist and what they mean. The chapter traces the idea back to Aristotle’s <i>Topics</i>, Book III, which asks which of two things is more worth choosing.', t => {
      t.fadeIn([axis, key]); show(t, phil);
    });
    s.step('<b>Psychology</b>, early in the twentieth century, gives the word <span class="c-r">reward</span> and the idea of trial-and-error learning: Thorndike’s law of effect and Skinner’s experiments.', t => { show(t, psy); });
    s.step('<b>Economics and decision theory</b> take preferences from philosophy and measurement from psychology: utility, decision theory, and methods for comparing preferences. The grey arrows are influences, not continuous lines of work.', t => {
      show(t, eco); t.then(0.1).fadeIn([arrows.philEco, arrows.psyEco], { dur: 0.1 }).to([arrows.philEco, arrows.psyEco], { u: 1 }, { dur: 1 });
    });
    s.step('<b>Optimal control</b>, from the late 1940s: a system with a defined cost, and dynamic programming to minimise it. This is where the mathematics of reinforcement learning comes from.', t => { show(t, oc); });
    s.step('<b>Deep learning</b> runs from the first neural networks of the 1940s to scaling data and problem size.', t => { show(t, dl); });
    s.step('<b>Reinforcement learning</b> joins optimal control’s machinery to psychology’s idea of reward, in the 1970s and 1980s.', t => {
      show(t, rl); t.then(0.1).fadeIn(arrows.psyRL, { dur: 0.1 }).to(arrows.psyRL, { u: 1 }, { dur: 1 });
    });
    s.step('Around 2013 deep learning feeds two lines: <b>deep RL</b> (DQN, AlphaGo) and <b>large language models</b> (the Transformer, GPT, BERT).', t => { show(t, drl); show(t, llm); });
    s.step('The lines meet in <span class="c-r"><b>RLHF</b></span>. Economics reaches it only as an arrow: the theory of preferences motivates RLHF, with no continuous line of methods from one to the other. The rest of the chapter is about that gap.', t => {
      t.fadeIn([rlhfT, rlhfS]).fadeIn(rlhfLine, { dur: 0.1 }).to(rlhfLine, { u: 1 }, { dur: 0.6 });
      t.then(0.1).fadeIn(arrows.ecoH, { dur: 0.1 }).to(arrows.ecoH, { u: 1 }, { dur: 1.2 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: from expected value to reward-to-go
  function sceneUtility() {
    const VAR = { r: COL.r, G: COL.r, 'γ': C.WHITE };
    const s = new Scene('#s-utility', { code: { title: 'Reward-to-go (10.3)', lang: 'py', vars: VAR, lines: [
      ['1', 'G ← 0'],
      ['2', 'for t = L, L−1, …, 1:'],
      ['3', '  G ← r[t] + γ · G'],
      ['4', '  G[t] ← G'],
    ] } });
    const head = T(s, 480, 34, '', { size: 18, color: C.GREY_A });
    // Panel A: the Port Royal Logic
    const A = [];
    const rowA = (y, name, parts, ev) => {
      A.push(T(s, 60, y + 22, name, { size: 17, align: 'left', color: C.WHITE }));
      let x = 260;
      parts.forEach(([p, v, col]) => { A.push(box(s, x, y, 520 * p, 44, p > 0.15 ? (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v) + '   (p ' + p + ')' : '', { radius: 4, fill: col, fillOpacity: 0.35, stroke: col, textColor: C.WHITE, textSize: 15 })); x += 520 * p; });
      A.push(T(s, 260, y + 66, ev, { size: 16, font: 'math', color: C.WHITE, align: 'left' }));
    };
    rowA(110, 'take the bet', [[0.1, 10, COL.good], [0.9, -1, COL.bad]], 'expected value: 0.1 × 10 + 0.9 × (−1) = 0.1');
    rowA(250, 'decline', [[1, 0, C.GREY_C]], 'expected value: 0');
    A.push(T(s, 285, 100, '+10 (p 0.1)', { size: 14, color: COL.good, align: 'center' }));
    A.push(T(s, 480, 400, '“consider not only the good and evil in itself, but also the probability that it happens”', { size: 15, font: 'serif', color: C.GREY_B }));
    // Panel B: Bentham's hedonic calculus
    const dims = ['intensity', 'duration', 'certainty', 'propinquity', 'fecundity', 'purity', 'extent'];
    const B = dims.map((d, i) => box(s, 120, 80 + i * 54, 170, 40, d, { textSize: 15 }));
    const Bar = dims.map((d, i) => s.arrow(hidden({ x1: 296, y1: 100 + i * 54, x2: 560, y2: 262, color: C.GREY_C, width: 1.6 })));
    const Bg = box(s, 570, 228, 260, 68, 'one number', { textSize: 22, stroke: COL.r, textColor: COL.r });
    // Panel C: Ramsey
    const Cc = [box(s, 90, 170, 300, 70, '0.30 for sure', { textSize: 20, stroke: COL.r, textColor: COL.r }),
      T(s, 480, 205, '≈', { size: 40, font: 'math', color: C.WHITE }),
      box(s, 570, 170, 300, 70, '1 if it rains, 0 if not', { textSize: 20, stroke: COL.r, textColor: COL.r }),
      T(s, 480, 300, 'indifferent  ⇒  P(rain) = 0.30', { size: 22, font: 'math', color: C.WHITE }),
      T(s, 480, 350, '(when utility is linear in the payoff)', { size: 15, color: C.GREY_C })];
    // Panel D: law of effect
    const Dd = [box(s, 90, 180, 210, 64, 'an action', { textSize: 19 }), s.arrow(hidden({ x1: 306, y1: 212, x2: 400, y2: 212, color: C.GREY_B })),
      box(s, 410, 180, 160, 64, 'reward', { textSize: 19, stroke: COL.r, textColor: COL.r }), s.arrow(hidden({ x1: 576, y1: 212, x2: 670, y2: 212, color: C.GREY_B })),
      box(s, 680, 180, 220, 64, 'done more often', { textSize: 19, stroke: COL.pol, textColor: COL.pol }),
      T(s, 480, 310, 'a reward is a scale of how good an action is: higher is better', { size: 17, color: C.GREY_A })];
    // Panel E: reward-to-go with gamma = 0.9
    const rw = [0, 1, 0, 2], g9 = (D.D && D.D['rtg_0.9']) || [2.358, 2.62, 1.8, 2.0];
    const ex = i => 110 + i * 190;
    const E1 = rw.map((v, i) => box(s, ex(i), 120, 150, 56, 'r_{' + (i + 1) + '} = ' + v, { font: 'math', textSize: 21, stroke: COL.r, textColor: COL.r }));
    const Et = rw.map((v, i) => T(s, ex(i) + 75, 100, 'step ' + (i + 1), { size: 14, color: C.GREY_C }));
    const E2 = rw.map((v, i) => box(s, ex(i), 260, 150, 56, 'G_{' + (i + 1) + '} = ' + g9[i].toFixed(3).replace(/0+$/, '').replace(/\.$/, ''), { font: 'math', textSize: 21, stroke: COL.r, textColor: COL.r, bold: true }));
    const Ew = [T(s, 480, 360, 'weights seen from step 1:  1,  γ = 0.9,  γ^{2} = 0.81,  γ^{3} = 0.729', { size: 17, font: 'math', color: C.WHITE })];
    const Eh = rw.slice(1).map((v, i) => s.arrow(hidden({ x1: ex(i + 1) + 20, y1: 256, x2: ex(i) + 130, y2: 256, color: C.WHITE, width: 1.8 })));
    // Panel F: one completion, reward at its last token
    const nt = 10, fx = i => 170 + i * 76;
    const Fp = [box(s, 30, 140, 120, 50, 'prompt x', { font: 'math', stroke: C.GREY_C, textColor: C.GREY_C })];
    const Ft = range(nt).map(i => box(s, fx(i), 140, 66, 50, i === nt - 2 ? '…' : 'y_{' + (i === nt - 1 ? 'L' : i + 1) + '}', { font: 'math', stroke: COL.pol, textColor: COL.pol, textSize: 18 }));
    Ft.forEach(c => { c.p0.w = c.cur.w = 66; });
    const Fr = T(s, fx(nt - 1) + 33, 116, 'r_{θ}(x, y)', { size: 18, font: 'math', color: COL.r });
    const Fg1 = range(nt).map(i => T(s, fx(i) + 33, 225, i === nt - 2 ? '…' : '1.00', { size: 16, color: COL.r }));
    const Fg2 = range(nt).map(i => { const L = 100, tt = i === nt - 1 ? L : i + 1; return T(s, fx(i) + 33, 225, i === nt - 2 ? '…' : Math.pow(0.99, L - tt).toFixed(2), { size: 16, color: COL.r }); });
    const FgL = T(s, 30, 225, 'G_{t}:', { size: 18, font: 'math', color: COL.r, align: 'left' });
    const Fn1 = T(s, 480, 300, 'γ = 1: every token of the completion gets the full reward', { size: 17, color: C.GREY_A });
    const Fn2 = T(s, 480, 300, 'γ = 0.99, L = 100: the first token sees 0.99^{99} = 0.37 of it', { size: 17, color: C.GREY_A });
    const Fn3 = T(s, 480, 340, 'with a positive reward, a shorter answer would score higher for no other reason', { size: 15, color: C.GREY_C });
    const swap = (t, out, inn, title) => { t.fadeOut(out, { dur: 0.3 }).fadeOut(head, { dur: 0.25 }).then().set(head, { text: title }).fadeIn(head, { dur: 0.3 }).fadeIn(inn, { lag: 0.04 }); };

    s.step('In 1662 the <i>Port Royal Logic</i> said a choice should weigh each good or evil by the probability that it happens. A bet that wins 10 with probability 0.1 and loses 1 otherwise is worth 0.1 on average: slightly better than declining.', { hl: [] }, t => {
      t.set(head, { text: 'Port Royal Logic (1662): weigh each outcome by its probability' }).fadeIn(head).fadeIn(A, { lag: 0.05 });
    });
    s.step('Bentham’s <b>hedonic calculus</b> went further: every pleasure and pain could be weighed on one scale, using seven dimensions. Many dimensions collapsed into one number is the move a reward model makes.', t => {
      swap(t, A, [], 'Bentham: seven dimensions, one scale'); t.fadeIn(B, { lag: 0.08 }).then(0.1).fadeIn(Bar, { lag: 0.05 }).then(0.1).fadeIn(Bg).indicate(Bg, { color: COL.r, scale: 1.05 });
    });
    s.step('Ramsey (1931) turned it around: a person’s choices between bets reveal what they believe. If you are indifferent between 0.30 for sure and a ticket paying 1 if it rains, then for you P(rain) = 0.30.', t => {
      swap(t, [B, Bar, Bg], Cc, 'Ramsey (1931): read beliefs off preferences between bets');
    });
    s.step('The word <span class="c-r">reward</span> came from psychology, through the law of effect: actions followed by a reward are repeated more often. A reward is a scale of how good an action was.', t => {
      swap(t, Cc, Dd, 'Thorndike’s law of effect, Skinner: where “reward” comes from');
    });
    s.step('RL adds time. The <span class="c-r">reward-to-go</span> <i>G<sub>t</sub></i> adds up the rewards from step <i>t</i> on, each later one shrunk by the discount <i>γ</i>. Computed from the end backwards: <i>G</i><sub>4</sub> = 2, <i>G</i><sub>3</sub> = 0 + 0.9 × 2 = 1.8, <i>G</i><sub>2</sub> = 1 + 0.9 × 1.8 = 2.62, <i>G</i><sub>1</sub> = 0 + 0.9 × 2.62 = 2.358.',
      { hl: ['3', '4'], tok: ['G', 'r', 'γ'], watch: { 'γ': '0.9' }, trace: '' }, t => {
        swap(t, Dd, [E1, Et, Ew], 'reward-to-go with a discount, γ = 0.9');
        for (let i = 3; i >= 0; i--) {
          t.then(0.15).fadeIn(E2[i], { dur: 0.35 }).watch({ 'γ': '0.9', r: String(rw[i]), G: g9[i].toFixed(3) });
          t.trace(`${s.v('G', 'G')} ← ${s.v('r', String(rw[i]))} + ${s.v('γ', '0.9')} × ${s.v('G', i === 3 ? '0' : g9[i + 1].toFixed(3))} = ${s.v('G', g9[i].toFixed(3))}`);
          if (i < 3) t.draw(Eh[i], { dur: 0.3 }).fadeIn(Eh[i], { dur: 0.1 });
          t.mark(0.2);
        }
      });
    s.step('In RLHF the episode is one completion and the <span class="c-r">reward-model score</span> arrives once, at its last token. With <i>γ</i> = 1 every token gets credit for the whole score, which is why the book sets <i>γ</i> = 1 throughout.', { hl: ['3'], tok: ['γ'], watch: { 'γ': '1' }, trace: '' }, t => {
      swap(t, [E1, Et, E2, Ew, Eh], [Fp, Ft, Fr], 'one completion, one score at the end');
      t.then(0.1).fadeIn([FgL, Fg1, Fn1], { lag: 0.03 });
    });
    s.step('With <i>γ</i> = 0.99 and a 100-token answer, the first token would see only 0.37 of the score. With a positive score, the policy would then be pushed toward shorter answers for no reason the raters gave.', { hl: ['3'], tok: ['γ'], watch: { 'γ': '0.99' } }, t => {
      t.fadeOut([Fg1, Fn1], { dur: 0.3 }).then().fadeIn([Fg2, Fn2], { lag: 0.03 }).then(0.2).fadeIn(Fn3);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: the Bellman / TD update on a chain
  function sceneBellman() {
    const VAR = { Q: COL.V, r: COL.r, 'γ': C.WHITE, target: COL.target, 'δ': COL.adv, 'α': COL.hold };
    const s = new Scene('#s-bellman', { code: { title: 'Q-learning (Watkins and Dayan, 1992)', lang: 'py', vars: VAR, lines: [
      ['1', 'Q(s, a) ← 0  for all s, a'],
      ['2', 'for each step (s, a, r, s′):'],
      ['3', '  target ← r + γ · max Q(s′, ·)'],
      ['4', '  δ ← target − Q(s, a)'],
      ['5', '  Q(s, a) ← Q(s, a) + α · δ'],
    ] } });
    const n = 4, sx = i => 70 + i * 165, cw = 120, cy = 330, y0 = 300, unit = 190;
    const cells = range(n).map(i => box(s, sx(i), cy, cw, 60, 'state ' + (i + 1), { textSize: 17 }));
    const goal = box(s, sx(n), cy, 130, 60, 'goal', { textSize: 18, stroke: COL.r, textColor: COL.r });
    const arr = range(n).map(i => s.arrow(hidden({ x1: sx(i) + cw + 4, y1: cy + 30, x2: sx(i + 1) - 4, y2: cy + 30, color: C.GREY_C, width: 2 })));
    const plus = T(s, sx(n) - 22, cy - 2, '+1', { size: 17, color: COL.r });
    const qb = range(n).map(i => bar(s, { x: sx(i) + 25, y0, w: 70, unit, v: 0, color: COL.V, label: v => f3(v), size: 15 }));
    const base = s.line(hidden({ x1: 50, x2: 920, y1: y0, y2: y0, color: C.GREY_D, width: 1.5 }));
    const qlab = T(s, 40, 70, 'Q(s, right)', { size: 18, font: 'math', color: COL.V, align: 'left' });
    const agent = dot(s, { x: sx(0) + cw / 2, y: cy + 92, r: 10, color: COL.now });
    const ep = T(s, 480, 470, '', { size: 17, color: C.GREY_A });
    const foot = T(s, 480, 505, 'α = 0.5, γ = 0.9; this scene only ever moves right', { size: 14, color: C.GREY_C });
    const log = (D.D && D.D.q) || [];
    const Q = [0, 0, 0, 0];
    s.step('Four states in a row. Moving right from state 4 reaches the goal and pays <span class="c-r">1</span>; every other move pays 0. The table <span class="c-pi"><i>Q</i>(<i>s</i>, right)</span> starts at 0 everywhere.', { hl: ['1'], tok: ['Q'], watch: { 'α': '0.5', 'γ': '0.9' } }, t => {
      t.fadeIn([cells, goal, arr, plus, base, qlab, foot]).fadeIn(qb, { lag: 0.05 }).fadeIn(agent);
    });
    for (let e = 0; e < 3; e++) {
      const rows = log.filter(x => x[0] === e);
      const moved = rows.filter(x => Math.abs(x[4]) > 1e-12);
      const desc = moved.map(x => `state ${x[1] + 1}: target ${f3(x[3])}, <span class="c-h">δ</span> = ${f3(x[4])}, <span class="c-pi"><i>Q</i></span> → ${f3(x[5])}`).join('; ');
      const lead = e === 0 ? 'The first three moves earn 0 and look ahead to <i>Q</i> = 0, so nothing changes. The last move earns the reward.'
        : e === 1 ? 'Now state 4 has a value, so the move into it from state 3 has a nonzero target: 0 + 0.9 × 0.5 = 0.45.'
          : 'The value has reached state 2. Each episode carries it one state further back.';
      s.step(`<b>Episode ${e + 1}.</b> ${lead} Updates: ${desc}.`, { hl: ['2'], tok: [], watch: { 'α': '0.5', 'γ': '0.9' }, trace: '' }, t => {
        t.set(ep, { text: `episode ${e + 1}` }).fadeIn(ep, { dur: 0.2 }).set(agent, { x: sx(0) + cw / 2 });
        rows.forEach(x => {
          const st = x[1], big = Math.abs(x[4]) > 1e-12;
          t.to(agent, { x: st === n - 1 ? sx(n) + 65 : sx(st + 1) + cw / 2 }, { dur: big ? 0.5 : 0.3 });
          if (!big) { t.then(0.05); Q[st] = x[5]; return; }
          t.then(0.1).hl(['3']).tok(['target', 'r', 'γ', 'Q']).watch({ 'α': '0.5', 'γ': '0.9', r: x[2], target: f3(x[3]) });
          t.trace(st === n - 1 ? `${s.v('target', 'target')} = ${s.v('r', '1')} (the goal ends the episode)` : `${s.v('target', 'target')} = ${s.v('r', '0')} + ${s.v('γ', '0.9')} × ${s.v('Q', f3(Q[st + 1]))} = ${s.v('target', f3(x[3]))}`).mark(0.3);
          t.hl(['4']).tok(['δ', 'target', 'Q']).watch({ 'α': '0.5', 'γ': '0.9', r: x[2], target: f3(x[3]), 'δ': f3(x[4]) });
          t.trace(`${s.v('δ', 'δ')} = ${s.v('target', f3(x[3]))} − ${s.v('Q', f3(Q[st]))} = ${s.v('δ', f3(x[4]))}`).mark(0.3);
          t.hl(['5']).tok(['Q', 'α', 'δ']).watch({ 'α': '0.5', 'γ': '0.9', 'δ': f3(x[4]), Q: f3(x[5]) });
          t.trace(`${s.v('Q', 'Q(' + (st + 1) + ', right)')} = ${s.v('Q', f3(Q[st]))} + ${s.v('α', '0.5')} × ${s.v('δ', f3(x[4]))} = ${s.v('Q', f3(x[5]))}`);
          t.to(qb[st], { v: x[5], hl: 1 }, { dur: 0.6 }).then(0.1).to(qb[st], { hl: 0.4 }, { dur: 0.3 }).mark(0.3);
          Q[st] = x[5];
        });
      });
    }
    const vi = (D.D && D.D.vi && D.D.vi.at(-1)) || [0.729, 0.81, 0.9, 1];
    s.step(`After 200 episodes the table has settled at ${vi.map(v => f3(v)).join(', ')}: each state is worth 0.9 times the next. These are the values that the Bellman equation defines, and acting greedily on them is the optimal behaviour. With a fixed reward, the best behaviour is a well-defined thing to compute.`, { hl: ['3'], tok: ['Q', 'γ'], watch: { 'α': '0.5', 'γ': '0.9' }, trace: '' }, t => {
      t.set(ep, { text: 'after 200 episodes' }).fadeOut(agent, { dur: 0.2 });
      range(n).forEach(i => t.to(qb[i], { v: vi[i] }, { dur: 1.2 }));
    });
    const one = [box(s, 120, 120, 200, 64, 'prompt x  (state)', { font: 'sans', textSize: 17, stroke: C.GREY_B }), s.arrow(hidden({ x1: 326, y1: 152, x2: 400, y2: 152, color: C.GREY_B })),
      box(s, 410, 120, 230, 64, 'completion y  (action)', { textSize: 17, stroke: COL.pol, textColor: COL.pol }), s.arrow(hidden({ x1: 646, y1: 152, x2: 700, y2: 152, color: C.GREY_B })),
      box(s, 710, 120, 150, 64, 'r_{θ}(x, y)', { font: 'math', textSize: 20, stroke: COL.r, textColor: COL.r }),
      T(s, 480, 250, 'one step, γ = 1, no next state to look ahead to', { size: 18, color: C.GREY_A }),
      T(s, 480, 290, 'the Bellman machinery has little to do; the hard part is the reward', { size: 18, color: COL.r })];
    s.step('RLHF as the book sets it up: the state is the prompt, the action is the whole completion, and the score comes from a learned <span class="c-r">reward model</span>. There is one step and no future to bootstrap from. The guarantees above assumed a reward that is fixed and known; here the reward is a model of people’s preferences.', { hl: [], tok: [], watch: {}, trace: '' }, t => {
      t.fadeOut([cells, goal, arr, plus, qb, base, qlab, ep, foot], { dur: 0.5 }).then().fadeIn(one, { lag: 0.08 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: a reward from behaviour or from comparisons
  function bt8(i, j, y, k, lam = 0.5) {
    const wins = range(k).map(() => Array(k).fill(0));
    i.forEach((a, n) => { if (y[n]) wins[a][j[n]]++; else wins[j[n]][a]++; });
    let r = Array(k).fill(0);
    for (let it = 0; it < 100; it++) {
      const g = range(k).map(a => -lam * r[a]), H = range(k).map(() => Array(k).fill(0));
      for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) if (a !== b) {
        const nab = wins[a][b] + wins[b][a]; if (!nab) continue;
        const p = sig(r[a] - r[b]); g[a] += wins[a][b] - nab * p; const w = nab * p * (1 - p); H[a][a] -= w; H[a][b] += w;
      }
      for (let a = 0; a < k; a++) { H[a][a] -= lam; for (let b = 0; b < k; b++) H[a][b] -= 1 / k; }
      const st = solve(H, g); r = r.map((v, a) => v - st[a]); const m = r.reduce((p, v) => p + v, 0) / k; r = r.map(v => v - m);
      if (Math.max(...st.map(Math.abs)) < 1e-10) break;
    }
    return { r, wins };
  }
  function solve(A, b) {
    const n = b.length, M = A.map((row, i) => row.concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let p = c; for (let i = c + 1; i < n; i++) if (Math.abs(M[i][c]) > Math.abs(M[p][c])) p = i;
      [M[c], M[p]] = [M[p], M[c]];
      for (let i = 0; i < n; i++) if (i !== c) { const f = M[i][c] / M[c][c]; for (let j = c; j <= n; j++) M[i][j] -= f * M[c][j]; }
    }
    return M.map((row, i) => row[n] / row[i]);
  }
  Companion.ch10bt = bt8; Companion.ch10solve = solve;

  function sceneIrl() {
    const s = new Scene('#s-irl');
    const rs = (D.C && D.C.r_star) || [2, 1.5, 1, 0.5, 0, -0.5, -1, -1.5], k = rs.length, mean = rs.reduce((p, v) => p + v, 0) / k, rc = rs.map(v => v - mean);
    const ez = rs.map(Math.exp), Z = ez.reduce((p, v) => p + v, 0), pi = ez.map(v => v / Z);
    const g = rng(1010), n = 100;
    const counts = Array(k).fill(0);
    for (let m = 0; m < n; m++) { let u = g.u(), a = 0; while (a < k - 1 && u > pi[a]) { u -= pi[a]; a++; } counts[a]++; }
    const rd0 = counts.map(c => Math.log(c + 0.5)), md = rd0.reduce((p, v) => p + v, 0) / k, rd = rd0.map(v => v - md);
    const I = [], J = [], Y = [];
    for (let m = 0; m < n; m++) { const a = g.int(k), b = (a + 1 + g.int(k - 1)) % k; I.push(a); J.push(b); Y.push(g.u() < sig(rs[a] - rs[b]) ? 1 : 0); }
    const { r: rp, wins } = bt8(I, J, Y, k);
    const cx = a => 130 + a * 100, Y0 = 200, U = 55;
    const frame = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1;
      for (const v of [-2, -1, 1, 2]) { ctx.beginPath(); ctx.moveTo(80, Y0 - v * U); ctx.lineTo(900, Y0 - v * U); ctx.stroke(); drawRich(ctx, (v < 0 ? '−' : '') + Math.abs(v), 70, Y0 - v * U, { size: 13, font: 'sans', color: C.GREY_C, align: 'right' }); }
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(80, Y0); ctx.lineTo(900, Y0); ctx.stroke();
      drawRich(ctx, '0', 70, Y0, { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
      drawRich(ctx, 'reward, centred', 24, 40, { size: 14, font: 'sans', color: C.GREY_C });
    }, { opacity: 0 });
    const labs = range(k).map(a => T(s, cx(a), 362, 'y_{' + (a + 1) + '}', { size: 18, font: 'math', color: C.GREY_A }));
    const truth = range(k).map(a => { const l = s.line(hidden({ x1: cx(a) - 34, x2: cx(a) + 34, y1: Y0 - rc[a] * U, y2: Y0 - rc[a] * U, color: C.WHITE, width: 3, dash: [6, 4] })); l.z = 3; return l; });
    const est = range(k).map(a => bar(s, { x: cx(a) - 24, y0: Y0, w: 48, unit: U, v: 0, color: COL.r }));
    const dots = [];
    counts.forEach((c, a) => { for (let m = 0; m < c; m++) dots.push(dot(s, { x: cx(a) - 18 + (m % 6) * 7.2, y: 515 - Math.floor(m / 6) * 7.2, r: 3, color: COL.rater })); });
    const cLab = range(k).map(a => T(s, cx(a), 390, String(counts[a]), { size: 15, color: COL.rater }));
    const wLab = range(k).map(a => { let w = 0, tot = 0; for (let b = 0; b < k; b++) if (b !== a) { w += wins[a][b]; tot += wins[a][b] + wins[b][a]; } return T(s, cx(a), 425, `${w} / ${tot}`, { size: 15, color: COL.rater }); });
    const wHead = T(s, 480, 455, 'wins / comparisons involving each completion', { size: 15, color: C.GREY_C });
    const head = T(s, 480, 22, '', { size: 17, color: C.GREY_A });
    const top = counts[0], bot = counts[k - 1];
    s.step('One prompt, eight completions. The dashed lines are their true rewards (shifted to average 0). The person behind the data is <b>Boltzmann-rational</b>: shown a choice, they pick completion <i>y</i> with probability proportional to exp <i>r</i>(<i>y</i>).', t => {
      t.fadeIn([frame, labs, truth]).set(head, { text: 'true rewards: 2.0, 1.5, …, −1.5' }).fadeIn(head);
    });
    s.step(`<b>Learning from behaviour.</b> The person writes 100 answers, each a pick among all eight. ${top} of them are <i>y</i><sub>1</sub>, the best; only ${bot} ${bot === 1 ? 'is' : 'are'} <i>y</i><sub>8</sub>, the worst.`, t => {
      t.fadeOut(head, { dur: 0.2 }).then().set(head, { text: '100 demonstrations: which completion the person produced' }).fadeIn(head);
      t.fadeIn(dots, { lag: 0.012, dur: 0.2 }).fadeIn(cLab, { lag: 0.05 });
    });
    s.step(`Inverse RL in its simplest form: if the person picks <i>y</i> with probability ∝ exp <i>r</i>(<i>y</i>), then <span class="c-r"><i>r</i>(<i>y</i>)</span> = log (how often <i>y</i> is picked) + a constant. Near the top the counts are large and the estimate is close. The three worst completions were picked ${counts[5]}, ${counts[6]} and ${counts[7]} times, and that is all the evidence there is about them.`, t => {
      t.fadeIn(est, { dur: 0.2 }); range(k).forEach(a => t.to(est[a], { v: rd[a] }, { dur: 0.9, delay: a * 0.05 }));
    });
    s.step('<b>Learning from comparisons.</b> Now the same person compares 100 random pairs. Every completion turns up in about 25 comparisons, the worst as often as the best. Bradley–Terry fits a score to the wins.', t => {
      t.fadeOut([dots, cLab], { dur: 0.4 }).fadeOut(head, { dur: 0.2 }).then().set(head, { text: '100 comparisons of random pairs' }).fadeIn(head).fadeIn([wLab, wHead], { lag: 0.04 });
      range(k).forEach(a => t.to(est[a], { v: rp[a] }, { dur: 0.9, delay: a * 0.05 }));
    });
    const R = (D.C && D.C.rows || []).find(x => x.n === 100);
    if (R) s.step(`Over 1,000 repetitions with 100 labels each, the average errors are close (${f2(R.rmse_demo)} for demonstrations, ${f2(R.rmse_pair)} for comparisons, root-mean-square over the eight completions). Where the error sits differs: demonstrations are off by ${f2(R.item_demo[0])} on the best completion and ${f2(R.item_demo[k - 1])} on the worst (root-mean-square over repetitions); comparisons by ${f2(R.item_pair[0])} and ${f2(R.item_pair[k - 1])}.`, t => {
      t.indicate(labs[0], { color: COL.now }).indicate(labs[k - 1], { color: COL.now });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: one scalar for a two-dimensional landscape
  function sceneScalar() {
    const s = new Scene('#s-scalar');
    const O = [300, 285], S = 82, PX = v => O[0] + v * S, PY = v => O[1] - v * S, ext = 2.7;
    const B = (D.B && D.B.rows) || [], r3 = B.find(x => Math.abs(x.rho - 0.3) < 1e-9) || { theta: [1.081, 0.433], pool_maj: 0.819, pool_min: 0.617, aware: 0.871, pool: 0.759, agree: 0.684 };
    const pts = [[0.2, 1.2], [0.5, -0.9], [1.7, -0.75], [-1.2, 0.4], [-0.6, -1.5], [1.1, -1.8], [-1.7, 1.6], [0.9, 2.0], [-2.1, -0.4]];
    const name = i => 'abcdefghi'[i];
    const frame = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.beginPath();
      ctx.moveTo(PX(-ext), O[1]); ctx.lineTo(PX(ext), O[1]); ctx.moveTo(O[0], PY(-ext)); ctx.lineTo(O[0], PY(ext)); ctx.stroke();
      drawRich(ctx, 'helpfulness h', PX(ext), O[1] + 20, { size: 14, font: 'sans', color: C.GREY_B, align: 'right' });
      drawRich(ctx, 'concision c', O[0] + 8, PY(ext) + 2, { size: 14, font: 'sans', color: C.GREY_B });
    }, { opacity: 0 });
    // A direction w with its level lines.
    const field = (color, w) => s.custom((ctx, q) => {
      const n = Math.hypot(q.wx, q.wy), ux = q.wx / n, uy = q.wy / n;
      ctx.save(); ctx.beginPath(); ctx.rect(PX(-ext), PY(ext), 2 * ext * S, 2 * ext * S); ctx.clip();
      ctx.strokeStyle = color; ctx.globalAlpha *= 0.35; ctx.lineWidth = 1; ctx.setLineDash([4, 6]);
      for (let k = -4; k <= 4; k++) { const c = k * 0.7; ctx.beginPath(); ctx.moveTo(PX(c * ux - 4 * uy), PY(c * uy + 4 * ux)); ctx.lineTo(PX(c * ux + 4 * uy), PY(c * uy - 4 * ux)); ctx.stroke(); }
      ctx.restore(); ctx.setLineDash([]);
      arrowTo(ctx, O[0], O[1], PX(1.9 * ux), PY(1.9 * uy), color, 3.5, 13);
      drawRich(ctx, q.lab, PX(2.05 * ux), PY(2.05 * uy) + (uy < 0 ? 14 : -12), { size: 15, font: 'sans', color, align: 'left' });
    }, { wx: w[0], wy: w[1], opacity: 0, lab: '' });
    const f1 = field(COL.g1, [1, 1]), f2_ = field(COL.g2, [1, -1]), fp = field(COL.r, r3.theta);
    f1.p0.lab = f1.cur.lab = 'group 1: h + c'; f2_.p0.lab = f2_.cur.lab = 'group 2: h − c'; fp.p0.lab = fp.cur.lab = 'one reward';
    const ans = pts.map(([h, c], i) => s.cell(hidden({ x: PX(h) - 13, y: PY(c) - 13, w: 26, h: 26, radius: 13, text: name(i), font: 'sans', textSize: 14, stroke: C.WHITE, textColor: C.WHITE })));
    const RX = 640;
    const rt = [T(s, RX, 70, '', { size: 16, color: COL.g1, align: 'left' }), T(s, RX, 100, '', { size: 16, color: COL.g2, align: 'left' }), T(s, RX, 130, '', { size: 16, color: COL.r, align: 'left' })];
    const u = (w, p) => w[0] * p[0] + w[1] * p[1];
    const A = pts[0], Bp = pts[1];
    const accHead = T(s, RX, 230, 'how often the model agrees with a fresh label', { size: 14, color: C.GREY_B, align: 'left' });
    const rowsAcc = [['one reward, group 1 raters', r3.pool_maj, COL.r], ['one reward, group 2 raters', r3.pool_min, COL.r], ['told the group, either group', r3.aware, C.GREY_A]];
    const accB = rowsAcc.map((x, i) => s.custom((ctx, q) => {
      const y = 270 + i * 58; drawRich(ctx, x[0], RX, y, { size: 14, font: 'sans', color: C.GREY_B });
      ctx.fillStyle = x[2]; ctx.globalAlpha *= 0.6; ctx.fillRect(RX, y + 12, 260 * q.v, 18); ctx.globalAlpha /= 0.6;
      ctx.strokeStyle = C.GREY_D; ctx.strokeRect(RX, y + 12, 260, 18);
      ctx.strokeStyle = C.GREY_C; ctx.beginPath(); ctx.moveTo(RX + 130, y + 8); ctx.lineTo(RX + 130, y + 34); ctx.stroke();
      drawRich(ctx, pc(x[1]), RX + 268, y + 21, { size: 14, font: 'sans', color: x[2] });
    }, { v: 0, opacity: 0 }));
    const agreeT = T(s, RX, 472, `two random raters agree: ${pc(r3.agree)}`, { size: 15, color: COL.rater, align: 'left' });
    const halfT = T(s, RX + 130, 430, '', { size: 12, color: C.GREY_C });

    s.step('Each dot is an answer, placed by two qualities a rater might care about: how helpful it is and how concise. A <span class="c-r">reward model</span> must give each dot one number.', t => {
      t.fadeIn(frame).fadeIn(ans, { lag: 0.05 });
    });
    s.step(`<b>Group 1</b> (70% of raters) likes both: its utility is <i>h</i> + <i>c</i>. Its ranking is the order of the dots along the arrow; the dashed lines are its levels. Answer a scores ${f2(u([1, 1], A))} and answer b ${f2(u([1, 1], Bp))}, so group 1 prefers a.`, t => {
      t.fadeIn(f1).set(rt[0], { text: `group 1 (70%):  a ≻ b   (${f2(u([1, 1], A))} vs ${f2(u([1, 1], Bp))})` }).fadeIn(rt[0]).indicate([ans[0], ans[1]]);
    });
    s.step(`<b>Group 2</b> (30%) also wants helpfulness but prefers long, thorough answers: <i>h</i> − <i>c</i>. For a and b it gives ${f2(u([1, -1], A))} and ${f2(u([1, -1], Bp))}, so it prefers b. Both groups are consistent. They want different things.`, t => {
      t.to(f1, { opacity: 0.35 }, { dur: 0.4 }).fadeIn(f2_).set(rt[1], { text: `group 2 (30%):  b ≻ a   (${f2(u([1, -1], A))} vs ${f2(u([1, -1], Bp))})` }).fadeIn(rt[1]).indicate([ans[0], ans[1]], { color: COL.g2 });
    });
    s.step(`A reward model fitted to everyone’s labels, with no idea who gave them, ends up with one direction: weights (${f2(r3.theta[0])}, ${f2(r3.theta[1])}) on (<i>h</i>, <i>c</i>), measured by fitting Bradley–Terry to the pooled labels. It sides with the majority on a against b.`, t => {
      t.to([f1, f2_], { opacity: 0.25 }, { dur: 0.4 }).fadeIn(fp).set(rt[2], { text: `one reward:  a ≻ b   (${f2(u(r3.theta, A))} vs ${f2(u(r3.theta, Bp))})` }).fadeIn(rt[2]);
    });
    s.step(`Measured over many pairs: the single reward agrees with group 1’s labels ${pc(r3.pool_maj)} of the time and with group 2’s ${pc(r3.pool_min)}. A model told the rater’s group reaches ${pc(r3.aware)} for both. Two random raters agree only ${pc(r3.agree)} of the time, which looks like noisy labels. It is two consistent groups.`, t => {
      t.fadeIn(accHead); accB.forEach((b, i) => t.fadeIn(b, { dur: 0.2, delay: i * 0.15 }).to(b, { v: rowsAcc[i][1] }, { dur: 0.8, delay: i * 0.15 }));
      t.set(halfT, { text: '50%' }).fadeIn(halfT).then(0.2).fadeIn(agreeT);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: VNM and the money pump
  function sceneVnm() {
    const s = new Scene('#s-vnm');
    const ax = [['completeness', 'any two options: A ≻ B, B ≻ A, or indifferent'], ['transitivity', 'A ≻ B and B ≻ C give A ≻ C'],
      ['continuity', 'if A ≻ B ≻ C, some mix of A and C ties with B'], ['independence', 'mixing both sides with the same C keeps the order']];
    const cards = ax.map(([a, b], i) => [box(s, 40, 70 + i * 74, 190, 56, a, { textSize: 17, bold: true }), T(s, 250, 98 + i * 74, b, { size: 15, color: C.GREY_A, align: 'left' })]);
    const thm = [T(s, 480, 395, 'then some utility u makes:   L ≻ M  ⇔  𝔼_{L}[u] > 𝔼_{M}[u]', { size: 21, font: 'math', color: COL.r }),
      T(s, 480, 432, 'von Neumann and Morgenstern (1944/1947)', { size: 14, color: C.GREY_C })];
    const lot = [T(s, 480, 485, 'example: u(A) = 0.6, u(B) = 1, u(C) = 0.  A for sure (0.6) ≻ a coin flip between B and C (0.5)', { size: 15, font: 'sans', color: C.GREY_B })];
    // money pump
    const P = { A: [480, 120], B: [700, 360], C: [260, 360] };
    const node = Object.fromEntries(Object.entries(P).map(([k, [x, y]]) => [k, box(s, x - 50, y - 32, 100, 64, k, { textSize: 28, font: 'serif', stroke: C.WHITE, textColor: C.WHITE, radius: 32 })]));
    const edge = (a, b) => { const [x1, y1] = P[a], [x2, y2] = P[b], d = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / d, uy = (y2 - y1) / d; return s.arrow(hidden({ x1: x2 - ux * 58, y1: y2 - uy * 58, x2: x1 + ux * 58, y2: y1 + uy * 58, color: COL.rater, width: 3, headSize: 13 })); };
    const e = [edge('A', 'B'), edge('B', 'C'), edge('C', 'A')];   // arrow points from the less preferred to the preferred
    const eLab = [T(s, 650, 222, 'A ≻ B', { size: 18, font: 'math', color: COL.rater }), T(s, 480, 392, 'B ≻ C', { size: 18, font: 'math', color: COL.rater }), T(s, 310, 222, 'C ≻ A', { size: 18, font: 'math', color: COL.rater })];
    const holder = dot(s, { x: P.C[0], y: P.C[1] + 52, r: 11, color: COL.now });
    const purse = T(s, 860, 120, 'paid: 0¢', { size: 22, color: COL.bad, align: 'center' });
    const pnote = T(s, 860, 150, '1¢ per trade', { size: 14, color: C.GREY_C });
    const imp = T(s, 480, 470, 'u(A) > u(B) > u(C) > u(A) has no solution: no single score can represent this rater', { size: 17, color: COL.r });
    s.step('The von Neumann–Morgenstern theorem: if someone’s preferences between gambles obey four axioms, they act as if maximising the expected value of a single <span class="c-r">utility</span>. This is the licence to model preferences with one score.', t => {
      t.fadeIn(cards.flat(), { lag: 0.06 }).then(0.2).fadeIn(thm);
    });
    s.step('With a utility in hand, gambles are easy: A for sure is worth 0.6; a coin flip between B (1) and C (0) is worth 0.5. So A is preferred, though B is the best single outcome.', t => { t.fadeIn(lot); });
    s.step('Now break one axiom, <b>transitivity</b>. A <span class="c-e">rater</span> prefers A to B, B to C, and C to A. Each arrow points to the preferred side.', t => {
      t.fadeOut([cards.flat(), thm, lot], { dur: 0.4 }).then().fadeIn(Object.values(node), { lag: 0.1 }).fadeIn(e, { lag: 0.15 }).fadeIn(eLab, { lag: 0.15 });
    });
    s.step('The rater holds C. Offer B for C plus a cent: they accept, since B ≻ C. Offer A for B plus a cent: accepted. Offer C for A plus a cent: accepted, since C ≻ A.', t => {
      t.fadeIn([holder, purse, pnote]);
      [['B', 1], ['A', 2], ['C', 3]].forEach(([k, c]) => { t.then(0.2).to(holder, { x: P[k][0], y: P[k][1] + 52 }, { dur: 0.9 }).set(purse, { text: `paid: ${c}¢` }).indicate(purse, { color: COL.bad }).mark(0.2); });
    });
    s.step('They are back where they started, three cents poorer, and would go round again. This is the <b>money pump</b> argument for transitivity. A reward model faces the same wall: no assignment of scores puts A above B above C above A, so at least one of these three preferences will be scored wrong.', t => {
      t.fadeIn(imp).indicate(e, { color: COL.r });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: three transitive raters, an intransitive majority
  function sceneCondorcet() {
    const s = new Scene('#s-condorcet');
    const A = D.A || {}, cyc = A.cycle || { r: [0, 0, 0], loss: Math.log(2), entropy: 0.6365 }, tt = A.threetwo || { r: [0.3119, 0.617, -0.9288], borda: [1.2, 1.4, 0.4], pred: [[0.5, 0.4243]] };
    const rk = ['A ≻ B ≻ C', 'B ≻ C ≻ A', 'C ≻ A ≻ B'];
    const raters = rk.map((r, i) => [s.cell(hidden({ x: 40, y: 80 + i * 80, w: 70, h: 52, radius: 26, text: '⅓', font: 'serif', textSize: 22, stroke: COL.rater, textColor: COL.rater })),
      T(s, 130, 106 + i * 80, r, { size: 22, font: 'serif', color: C.WHITE, align: 'left' })]);
    const hd = T(s, 175, 44, 'three groups of raters', { size: 16, color: C.GREY_B });
    const P = { A: [560, 110], B: [760, 330], C: [360, 330] };
    const node = Object.fromEntries(Object.entries(P).map(([k, [x, y]]) => [k, box(s, x - 45, y - 30, 90, 60, k, { textSize: 26, font: 'serif', stroke: C.WHITE, textColor: C.WHITE, radius: 30 })]));
    const edge = (a, b) => { const [x1, y1] = P[a], [x2, y2] = P[b], d = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / d, uy = (y2 - y1) / d; return s.arrow(hidden({ x1: x2 - ux * 54, y1: y2 - uy * 54, x2: x1 + ux * 54, y2: y1 + uy * 54, color: C.GREY_A, width: 3, headSize: 13 })); };
    const e = [edge('A', 'B'), edge('B', 'C'), edge('C', 'A')];
    const eL = [T(s, 712, 205, 'A beats B, 2 : 1', { size: 16, color: C.GREY_A, align: 'left' }), T(s, 560, 360, 'B beats C, 2 : 1', { size: 16, color: C.GREY_A }), T(s, 408, 205, 'C beats A, 2 : 1', { size: 16, color: C.GREY_A, align: 'right' })];
    const sc = ['A', 'B', 'C'].map((k, i) => T(s, P[k][0], P[k][1] + (k === 'A' ? -46 : 50), 'r = ' + f2(cyc.r[i]), { size: 17, font: 'math', color: COL.r }));
    const loss = T(s, 560, 430, `Bradley–Terry: every pair predicted 0.50; loss ${f3(cyc.loss)} per pair (ln 2) against ${f3(cyc.entropy)} if 2/3 could be matched`, { size: 15, color: C.GREY_B });
    const arrow = T(s, 560, 475, 'Arrow (1950): with three or more options no voting rule meets every fairness condition at once', { size: 15, color: C.GREY_A });
    // 3:2 profile
    const rk2 = [['60%', 'A ≻ B ≻ C'], ['40%', 'B ≻ C ≻ A']];
    const raters2 = rk2.map(([w, r], i) => [s.cell(hidden({ x: 40, y: 110 + i * 90, w: 70, h: 52, radius: 26, text: w, font: 'sans', textSize: 17, stroke: COL.rater, textColor: COL.rater })),
      T(s, 130, 136 + i * 90, r, { size: 22, font: 'serif', color: C.WHITE, align: 'left' })]);
    const e2L = [T(s, 712, 205, 'A beats B, 60%', { size: 16, color: COL.good, align: 'left' }), T(s, 560, 360, 'B beats C, 100%', { size: 16, color: C.GREY_A }), T(s, 408, 205, 'A beats C, 60%', { size: 16, color: COL.good, align: 'right' })];
    const sc2 = ['A', 'B', 'C'].map((k, i) => T(s, P[k][0], P[k][1] + (k === 'A' ? -46 : 50), 'r = ' + f2(tt.r[i]), { size: 17, font: 'math', color: COL.r }));
    const bordaT = T(s, 560, 430, `Borda (expected wins): A ${tt.borda[0].toFixed(1)}, B ${tt.borda[1].toFixed(1)}, C ${tt.borda[2].toFixed(1)}: the same order as the scores`, { size: 15, color: C.GREY_B });
    const predT = T(s, 560, 470, `the reward model predicts P(A ≻ B) = ${f2(tt.pred[0][1])}, though 60% of raters prefer A`, { size: 16, color: COL.bad });
    const eCA = s.arrow(hidden({ x1: P.C[0] + 30, y1: P.C[1] - 44, x2: P.A[0] - 30, y2: P.A[1] + 44, color: C.GREY_A, width: 3, headSize: 13 }));

    s.step('Three equal groups of raters, each perfectly consistent. Each ranks three answers, A, B and C, in a different order.', t => {
      t.fadeIn(hd).fadeIn(raters.flat(), { lag: 0.08 }).fadeIn(Object.values(node), { lag: 0.08 });
    });
    s.step('Pool their labels pair by pair. A beats B for two groups of three, B beats C for two of three, and C beats A for two of three. The <b>majority</b> goes round in a circle, though no single rater does. This is Condorcet’s paradox.', t => {
      t.fadeIn(e, { lag: 0.3 }).fadeIn(eL, { lag: 0.3 });
    });
    s.step(`Fit a Bradley–Terry <span class="c-r">reward model</span> to the pooled labels. By symmetry every answer gets the same score, ${f2(cyc.r[0])}, and every pair is predicted at 50%: the model cannot say anything true about any pair.`, t => {
      t.fadeIn(sc, { lag: 0.1 }).then(0.2).fadeIn(loss);
    });
    s.step('Arrow’s impossibility theorem generalises this: with three or more options, no rule for combining rankings satisfies every fairness condition at once. Some choice about whose preference counts is always being made.', t => { t.fadeIn(arrow); });
    s.step(`A milder case. 60% rank A ≻ B ≻ C and 40% rank B ≻ C ≻ A. A wins both of its pairs by majority, so A is the answer most raters prefer to each alternative. The fitted scores are A ${f2(tt.r[0])}, B ${f2(tt.r[1])}, C ${f2(tt.r[2])}: the reward model ranks B first.`, t => {
      t.fadeOut([hd, raters.flat(), e[2], eL, sc, loss, arrow], { dur: 0.4 }).then();
      t.fadeIn(raters2.flat(), { lag: 0.08 }).fadeIn(eCA).fadeIn(e2L, { lag: 0.15 }).fadeIn(sc2, { lag: 0.1 }).indicate(node.B, { color: COL.r });
    });
    s.step('The reason: with every pair compared equally often, Bradley–Terry scores rank answers by their <b>Borda count</b>, the average share of comparisons each one wins (the proof is below the scene). B never loses to C, and that unanimous win outweighs a narrow loss to A.', t => {
      t.fadeIn(bordaT).then(0.3).fadeIn(predT).indicate(predT, { color: COL.bad, scale: 1.04 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 9: where practice departs from the theory
  function scenePractice() {
    const s = new Scene('#s-practice', { poster: 3 });
    const pan = (i, title) => {
      const x = i % 2 ? 490 : 30, y = i < 2 ? 20 : 280;
      return { x, y, f: box(s, x, y, 440, 245, '', { radius: 10, stroke: '#3a3f4d' }), t: T(s, x + 16, y + 24, title, { size: 16, bold: true, color: C.WHITE, align: 'left' }) };
    };
    const p = [pan(0, '1 · intransitive as tasks get complex'), pan(1, '2 · proxies from implicit data'), pan(2, '3 · how options are presented'), pan(3, '4 · low agreement hides groups')];
    // 1: a small cycle
    const c1 = [[130, 90], [250, 200], [70, 200]].map(([x, y], i) => s.cell(hidden({ x: p[0].x + x - 24, y: p[0].y + y - 22, w: 48, h: 44, radius: 22, text: 'ABC'[i], font: 'serif', textSize: 20, stroke: C.WHITE })));
    const c1e = [[0, 1], [1, 2], [2, 0]].map(([a, b]) => { const A = c1[a].p0, B = c1[b].p0, ax = A.x + 24, ay = A.y + 22, bx = B.x + 24, by = B.y + 22, d = Math.hypot(bx - ax, by - ay); return s.arrow(hidden({ x1: bx - (bx - ax) / d * 32, y1: by - (by - ay) / d * 32, x2: ax + (bx - ax) / d * 32, y2: ay + (by - ay) / d * 32, color: COL.rater, width: 2.5 })); });
    const c1t = T(s, p[0].x + 330, p[0].y + 120, 'measured preferences', { size: 14, color: C.GREY_B });
    const c1u = T(s, p[0].x + 330, p[0].y + 142, 'need not be transitive', { size: 14, color: C.GREY_B });
    const c1v = T(s, p[0].x + 330, p[0].y + 164, 'or even comparable', { size: 14, color: C.GREY_B });
    // 2: implicit signals
    const sigs = ['time on the page', 'closed the tab', 'asked again'];
    const c2 = sigs.map((txt, i) => box(s, p[1].x + 20, p[1].y + 50 + i * 60, 170, 44, txt, { textSize: 14 }));
    const c2a = sigs.map((txt, i) => s.arrow(hidden({ x1: p[1].x + 196, y1: p[1].y + 72 + i * 60, x2: p[1].x + 290, y2: p[1].y + 132, color: C.GREY_C, width: 1.6 })));
    const c2r = box(s, p[1].x + 296, p[1].y + 108, 124, 48, 'reward?', { textSize: 17, stroke: COL.r, textColor: COL.r });
    const c2n = T(s, p[1].x + 220, p[1].y + 234, 'the model trained on them changes the behaviour measured', { size: 13, color: C.GREY_C });
    // 3: order effects
    const c3 = [box(s, p[2].x + 24, p[2].y + 50, 180, 40, 'shown first: x', { textSize: 14 }), box(s, p[2].x + 24, p[2].y + 98, 180, 40, 'shown second: y', { textSize: 14 }),
      box(s, p[2].x + 236, p[2].y + 50, 180, 40, 'shown first: y', { textSize: 14 }), box(s, p[2].x + 236, p[2].y + 98, 180, 40, 'shown second: x', { textSize: 14 })];
    const c3t = [T(s, p[2].x + 220, p[2].y + 168, 'a rater who picks the first one 20% of the time, unread,', { size: 14, color: C.GREY_B }),
      T(s, p[2].x + 220, p[2].y + 190, 'makes the first answer win 0.5 + 0.2 / 2 = 60% of pairs', { size: 14, color: COL.rater }),
      T(s, p[2].x + 220, p[2].y + 218, 'also: more than two options, the same user asked twice', { size: 13, color: C.GREY_C })];
    // 4: agreement
    const r3 = ((D.B && D.B.rows) || []).find(x => Math.abs(x.rho - 0.3) < 1e-9) || { agree: 0.684, pool: 0.759, aware: 0.871 };
    const c4 = [T(s, p[3].x + 220, p[3].y + 70, `raters agree with each other ${pc(r3.agree)} of the time`, { size: 15, color: COL.rater }),
      T(s, p[3].x + 220, p[3].y + 110, `one reward fits ${pc(r3.pool)} of labels`, { size: 15, color: COL.r }),
      T(s, p[3].x + 220, p[3].y + 150, `knowing the group: ${pc(r3.aware)}`, { size: 15, color: C.GREY_A }),
      T(s, p[3].x + 220, p[3].y + 200, 'Scene 6, 30% minority: the gap is structure, not noise', { size: 13, color: C.GREY_C })];
    const all = [[c1, c1e, c1t, c1u, c1v], [c2, c2a, c2r, c2n], [c3, c3t], c4];
    s.step('The book lists four ways measured preferences stray from the theory. First: as the setting gets more complex, preferences may not be <b>transitive</b>, or two answers may not be comparable at all.', t => {
      t.fadeIn([p[0].f, p[0].t]).fadeIn(all[0].flat(), { lag: 0.05 });
    });
    s.step('Second: labels can come from <b>implicit</b> behaviour, such as time spent reading, closing the tab, or asking again. Training on them can change the very behaviour that is being measured.', t => {
      t.fadeIn([p[1].f, p[1].t]).fadeIn(all[1].flat(), { lag: 0.05 });
    });
    s.step('Third: the number of options and how they are <b>shown</b> change the answer. Ask every pair in both orders and position effects show up; a 20% habit of picking the first gives the first answer 60% of the wins.', t => {
      t.fadeIn([p[2].f, p[2].t]).fadeIn(all[2].flat(), { lag: 0.05 });
    });
    s.step('Fourth: <b>low agreement</b> between raters can hide groups with different, consistent preferences. A single reward model averages over them without resolving the difference.', t => {
      t.fadeIn([p[3].f, p[3].t]).fadeIn(all[3], { lag: 0.1 });
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch10]', fn.name, e); } };
  [sceneFact, sceneTimeline, sceneUtility, sceneBellman, sceneIrl, sceneScalar, sceneVnm, sceneCondorcet, scenePractice].forEach(run);
})();
