/* Murphy RL overview, Sections 6.3 and 6.4: the animated scenes. Numbers come from ch06b-data.js (checks/ch06b_checks.py).
 *
 * Every scene has one drawing layer whose only moving property is `st`, the step number, and each step sends it to its own whole
 * number. Prompt tokens are blue, sampled tokens orange, everything stored by the sampler (q) maroon, the learner (p) teal. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, G, W, tx, fade, seg, vec, dot, panel, node, link } = F;
  const D = window.CH06B;
  const near = p => Math.round(p.st);
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'mono', size: 14 }, o));
  const math = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const fx = (v, k = 2) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');
  const sg = (v, k = 2) => (v > 0 ? '+' : '') + fx(v, k);
  const rect = (ctx, x, y, w, h, color, a = 0.78) => { ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore(); };
  const elbow = (ctx, pts, color, o = {}) => { for (let i = 0; i + 2 < pts.length; i++) seg(ctx, ...pts[i], ...pts[i + 1], color, o); vec(ctx, ...pts[pts.length - 2], ...pts[pts.length - 1], color, o); };

  /* One token in a box centred at (x, y). */
  function tokenBox(ctx, x, y, ch, color, o = {}) {
    const w = o.w ?? 40, h = o.h ?? 34;
    panel(ctx, x - w / 2, y - h / 2, w, h, { color: o.on ? K.hi : color, fill: color, fillAlpha: 0.2, radius: 6, width: o.on ? 2.6 : 1.4 });
    mono(ctx, ch, x, y, { size: o.size ?? 18, color: C.WHITE });
  }

  // ------------------------------------------------------------------ Scene 1: four places for a language model
  (function places() {
    const s = new Scene('#s-places', { height: 500 });
    const box = (ctx, x, y, w, h, name, lines, col, on) => {
      panel(ctx, x, y, w, h, { color: on ? K.hi : col, fill: on ? K.model : null, fillAlpha: 0.2, width: on ? 2.8 : 1.5 });
      tx(ctx, name, x + w / 2, y + 22, { size: 16, color: on ? K.hi : col, bold: true });
      lines.forEach((l, i) => mono(ctx, l, x + w / 2, y + 48 + 21 * i, { size: 13.5, color: C.GREY_A }));
    };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      box(ctx, 40, 40, 270, 96, 'preprocessor', ['“higher than 5, lower than 8”', '→ (6, 7), turn 3'], K.model, k === 1);
      box(ctx, 660, 180, 260, 96, 'the game', ['secret 7, four turns', 'says higher or lower'], C.GREY_B, false);
      box(ctx, 660, 366, 260, 76, 'reward function', ['1 if guess == secret'], K.model, k === 2);
      box(ctx, 365, 140, 235, 96, 'world model', ['if secret < guess:', "    hint = 'lower'"], K.model, k === 3);
      box(ctx, 40, 230, 270, 96, 'policy', ['“Binary search, so 6.”', '→ guess 6'], k === 4 ? K.model : K.pol, k === 4);
      elbow(ctx, [[790, 178], [790, 88], [316, 88]], K.state); math(ctx, 'o_{t}', 560, 70, { color: K.state });
      vec(ctx, 175, 138, 175, 226, K.state); math(ctx, 's_{t}', 198, 182, { color: K.state });
      elbow(ctx, [[312, 300], [630, 300], [630, 250], [656, 250]], K.act); math(ctx, 'a_{t}', 470, 282, { color: K.act });
      vec(ctx, 790, 278, 790, 362, C.GREY_B);
      elbow(ctx, [[656, 404], [175, 404], [175, 330]], K.rew); math(ctx, 'r_{t}, used for learning', 420, 386, { color: K.rew });
      ctx.save(); seg(ctx, 312, 250, 362, 205, K.model, { dash: [5, 5] }); ctx.restore();
      tx(ctx, k === 0 ? 'purple: the four places of Section 6.3' : ['', '6.3.1 LLMs for pre-processing the input', '6.3.2 LLMs for rewards', '6.3.3 LLMs for world models', '6.3.4 LLMs for policies'][k], 480, 470, { size: 15, color: K.hi });
    }, { st: 0 });
    s.step('The agent loop, played on **guess the number**: the secret is between 1 and 10, there are four turns, and every wrong guess is answered by “higher” or “lower”. The purple boxes could each be filled by a language model. The agent itself need not use language.');
    s.step('**Pre-processing.** Observations arrive as text. A model turns the text into a compact state s_{t} = φ(o_{t}). A separate small policy can work from there.', t => go(t, L, 1));
    s.step('**Rewards.** A model compares situations, or writes the reward function as a program. The agent is then trained by ordinary RL.', t => go(t, L, 2));
    s.step('**World model.** A model predicts the next state, or writes a program that does. The policy can try guesses there without playing the game.', t => go(t, L, 3));
    s.step('**Policy.** The model itself reads the state and writes the action. This is the case that Section 6.4 trains, and the rest of this page builds it.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: what a preprocessor may throw away
  (function parse() {
    const s = new Scene('#s-parse', { height: 420 });
    const line = (ctx, lo, hi, y) => {
      for (let g = 1; g <= 10; g++) {
        const on = g >= lo && g <= hi, x = 480 + (g - 5.5) * 66;
        panel(ctx, x - 28, y - 24, 56, 48, { color: on ? K.state : C.GREY_D, fill: on ? K.state : null, fillAlpha: 0.3, width: on ? 2.4 : 1.2, radius: 6 });
        mono(ctx, String(g), x, y, { size: 18, color: on ? C.WHITE : C.GREY_C });
      }
    };
    const row = (ctx, str, y) => [...str].forEach((c, i) => tokenBox(ctx, 480 + (i - (str.length - 1) / 2) * 50, y, c, K.state, { w: 44 }));
    const L = F.layer(s, (ctx, p) => {
      fade(ctx, only(p, [0, 1]), () => {
        const k = near(p);
        tx(ctx, 'the prompt: ? starts a game, > means “higher”, < means “lower”', 480, 40, { size: 15 });
        row(ctx, k === 1 ? '?8.<5.>' : '?5.>8.<', 88);
        vec(ctx, 480, 118, 480, 172, K.state);
        tx(ctx, 'the numbers still possible', 480, 196, { size: 15 });
        line(ctx, 6, 7, 246);
        mono(ctx, 's = (lo 6, hi 7, turn 3)', 480, 316, { size: 17, color: K.state });
        fade(ctx, W(p, 1), () => tx(ctx, 'the same state as for ?5.>8.<', 480, 352, { size: 15, color: K.hi }));
      });
      fade(ctx, only(p, [2, 3]), () => {
        const [a, b] = D.prompts, x0 = 250, w = 560;
        tx(ctx, 'raw prompts', x0 - 16, 110, { size: 16, align: 'right' }); rect(ctx, x0, 90, w, 40, K.state, 0.35); mono(ctx, a.toLocaleString('en-US'), x0 + w + 12, 110, { size: 17, align: 'left', color: K.state });
        tx(ctx, '(lo, hi, turn)', x0 - 16, 180, { size: 16, align: 'right' }); rect(ctx, x0, 160, w * b / a, 40, K.state, 0.8); mono(ctx, String(b), x0 + w * b / a + 12, 180, { size: 17, align: 'left', color: K.state });
        fade(ctx, W(p, 3), () => F.facts(ctx, 250, 240, 460, [['best value, planning on the prompts', '0.8227', K.val], ['best value, planning on (lo, hi, turn)', '0.8227', K.val]], { title: 'Dynamic programming, twice', size: 15, lh: 34 }));
      });
    }, { st: 0 });
    s.step('A game in progress. We guessed 5 and heard “higher”, then 8 and heard “lower”. A ten-line parser stands in for the language model here. It keeps the lowest and the highest number still possible, and the turn.');
    s.step('Another prompt, with the same guesses in the other order. It leads to the same state. Whatever is best after the first prompt is best after this one.', t => go(t, L, 1));
    s.step(`The game can produce ${D.prompts[0].toLocaleString('en-US')} different prompts, if the model may repeat a guess or ignore a hint. As intervals with a turn number they are only ${D.prompts[1]} states.`, t => go(t, L, 2));
    s.step('Nothing that matters is lost. The best discounted return is the same whether we plan on the raw prompts, with all ten guesses allowed, or on the intervals. For an LLM as a preprocessor there is no such guarantee: one has to test what its summary leaves out.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: reward functions, graded by what they produce
  (function reward() {
    const s = new Scene('#s-reward', { height: 500 });
    const find = (n, g) => D.rewards.find(r => r[0] === n && r[1] === g);
    const rows = [['found', 1, 'g == s', 'γ = 1'], ['found', 0.9, 'g == s', 'γ = 0.9'], ['close', 1, '1 − |g − s|/9 each turn', 'γ = 1'], ['cost per turn', 1, '−1 each turn', 'γ = 1']];
    const X = 420, Wd = 250, T = v => X + v / 4 * Wd, X2 = 750, W2 = 132, S = v => X2 + v * W2;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), rowOf = [0, 1, 2, 2, 3][k];
      [['write a reward R', K.model, 120], ['find the best policy for R', K.pol, 400], ['score that policy', K.rew, 690]].forEach(([l, c, x], i) => {
        panel(ctx, x - 105, 24, i === 1 ? 230 : 200, 40, { color: c }); tx(ctx, l, x - 105 + (i === 1 ? 115 : 100), 45, { size: 15, color: c });
      });
      vec(ctx, 218, 44, 291, 44, C.GREY_B); vec(ctx, 528, 44, 581, 44, C.GREY_B);
      elbow(ctx, [[685, 66], [685, 84], [115, 84], [115, 68]], C.GREY_B); tx(ctx, 'outer loop', 850, 45, { size: 14 });
      tx(ctx, 'expected turns', X + Wd / 2, 118, { size: 15 }); tx(ctx, 'found in four turns', X2 + W2 / 2, 118, { size: 15 });
      rows.forEach(([n, g, code, gl], i) => {
        if (k !== 3 || i <= 2) fade(ctx, i === 0 ? 1 : G(p, [0, 1, 2, 4][i]), () => {
          const y = 160 + 58 * i, d = find(n, g), on = i === rowOf;
          if (k === 3 && i > 2) return;
          mono(ctx, code, 40, y - 9, { align: 'left', size: 15, color: on ? K.hi : K.rew }); tx(ctx, gl, 40, y + 12, { align: 'left', size: 13.5 });
          rect(ctx, X, y - 11, d[3] / 4 * Wd, 22, K.act, on ? 0.8 : 0.45);
          if (d[4] > d[3] + 1e-6) panel(ctx, T(d[3]), y - 11, T(d[4]) - T(d[3]), 22, { color: K.act, radius: 0, width: 1.6 });
          mono(ctx, d[4] > d[3] + 1e-6 ? `${fx(d[3])} to ${fx(d[4])}` : fx(d[3]), T(d[4]) + 8, y, { align: 'left', size: 14, color: K.act });
          rect(ctx, X2, y - 11, d[5] * W2, 22, K.rew, on ? 0.8 : 0.45);
          if (d[6] > d[5] + 1e-6) panel(ctx, S(d[5]), y - 11, S(d[6]) - S(d[5]), 22, { color: K.rew, radius: 0, width: 1.6 });
          mono(ctx, d[6] > d[5] + 1e-6 ? `${fx(100 * d[5], 0)}–${fx(100 * d[6], 0)}%` : `${fx(100 * d[5], 0)}%`, S(1) + 6, y, { align: 'left', size: 13.5, color: K.rew });
        });
      });
      fade(ctx, W(p, 3), () => {
        panel(ctx, 40, 330, 880, 140, { color: C.GREY_D });
        tx(ctx, 'secret 2, reward for closeness on every turn', 480, 352, { size: 15 });
        const play = (gs, y, name, tot) => { tx(ctx, name, 210, y, { size: 15, align: 'right' }); gs.forEach((g, i) => { tokenBox(ctx, 250 + 118 * i, y, String(g), K.act, { w: 34, h: 30, size: 16 }); mono(ctx, fx(1 - Math.abs(g - 2) / 9), 296 + 118 * i, y, { size: 14, color: K.rew }); }); mono(ctx, `sum ${tot}`, 900, y, { size: 15, align: 'right', color: K.rew }); };
        play([5, 2], 392, 'halving', '1.67'); play([4, 4, 4, 2], 436, 'best for this R', '3.33');
      });
    }, { st: 0 });
    s.step('After Eureka: an outer loop proposes reward functions, an inner loop trains on each, and the resulting policy is scored. We propose the rewards by hand, and our inner loop is exact dynamic programming. A reward for success alone, without discounting, has several best policies: they need 2.90 to 3.20 turns (outlined part).');
    s.step('**Discount 0.9.** Now an earlier success is worth more. Only the policies with the fewest expected turns, 2.90, remain optimal.', t => go(t, L, 1));
    s.step('**A reward for being close, on every turn.** It sounds helpful. The best policy for it is worse at the game: 3.50 turns, and the number is found in only half of the games.', t => go(t, L, 2));
    s.step('Why? Finding the number ends the game and with it the income. With the secret 2, a best policy guesses 4 and hears “lower”. It then says 4 twice more: certainly wrong, always close. Only the last guess is 2. Halving finds it in two turns and earns half as much.', t => go(t, L, 3));
    s.step('**A cost of 1 per turn.** The number of turns is right, but a fourth guess costs the same whether it is right or wrong. A best policy may give the last one away, so it finds the number in 70 to 100% of the games.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: which program to repair
  (function program() {
    const s = new Scene('#s-program', { height: 470 });
    const P = F.axes({ x: 540, y: 70, w: 370, h: 300, xr: [0, 1], yr: [0, 4], xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 1, 2, 3, 4], fx: v => String(v), xlab: 'θ, chance that a repair of the program succeeds', ylab: 'density', ylabDx: 34 });
    const beta = (a, b) => { const f = x => x ** (a - 1) * (1 - x) ** (b - 1), n = 400; let z = 0; for (let i = 0; i < n; i++) z += f((i + 0.5) / n) / n; return Array.from({ length: 161 }, (_, i) => { const x = i / 160; return [x, (x === 0 || x === 1 ? 0 : f(x) / z)]; }); };
    const A = K.model, B = C.GREY_B, Cc = 5, h = [0.7, 0.3];
    const sets = { 1: h.map(r => beta(Cc + Cc * r, Cc + Cc * (1 - r))), 2: h.map(r => beta(1 + Cc * r, 1 + Cc * (1 - r))), 3: [beta(1 + Cc * 0.7, 1 + Cc * 0.3 + 10), beta(1 + Cc * 0.3, 1 + Cc * 0.7)] };
    const eq = [2, 5, 7];   // the recorded transitions in which the guess was right
    const L = F.layer(s, (ctx, p) => {
      tx(ctx, 'ten recorded turns as unit tests', 260, 50, { size: 15 });
      [['A: “lower” if s < g, else “higher”', i => !eq.includes(i), A, '7 of 10'], ['B: right if g = s, else reversed', i => eq.includes(i), B, '3 of 10']].forEach(([n, ok, col, r], j) => {
        const y = 110 + 120 * j;
        tx(ctx, n, 40, y - 14, { size: 14.5, color: col, align: 'left' });
        for (let i = 0; i < 10; i++) { const x = 40 + 34 * i; panel(ctx, x, y + 6, 28, 28, { color: ok(i) ? K.val : K.bad, fill: ok(i) ? K.val : K.bad, fillAlpha: 0.22, radius: 4 }); tx(ctx, ok(i) ? '✓' : '×', x + 14, y + 21, { size: 15, color: ok(i) ? K.val : K.bad }); }
        mono(ctx, r, 396, y + 21, { size: 15, align: 'left', color: C.WHITE });
      });
      P.draw(ctx);
      fade(ctx, W(p, 0), () => { [[0.7, A, 'A'], [0.3, B, 'B']].forEach(([x, c, n]) => { seg(ctx, P.X(x), P.Y(0), P.X(x), P.Y(3.4), c, { width: 3 }); tx(ctx, `${n}: pass rate ${x}`, P.X(x), P.Y(3.4) - 14, { size: 14, color: c }); }); });
      [1, 2, 3].forEach(k => fade(ctx, W(p, k), () => {
        F.polyline(ctx, P, sets[k][0], A, { width: 3 }); F.polyline(ctx, P, sets[k][1], B, { width: 3 });
        const top = q => q.reduce((m, v) => (v[1] > m[1] ? v : m)), ta = top(sets[k][0]), tb = top(sets[k][1]);
        tx(ctx, 'A', P.X(ta[0]), P.Y(ta[1]) - 14, { size: 16, color: A, bold: true }); tx(ctx, 'B', P.X(tb[0]), P.Y(tb[1]) - 14, { size: 16, color: B, bold: true });
        const txt = ['', ['Beta(C + C r, C + C(1 − r))', 'the survey’s initial values, p. 163'], ['Beta(1 + C r, 1 + C(1 − r))', 'REx, before any repair'], ['Beta(1 + C r, 1 + C(1 − r) + 10) for A', 'REx, after ten failed repairs of A']][k];
        mono(ctx, txt[0], 40, 340, { size: 15, align: 'left', color: K.hi }); tx(ctx, `${txt[1]}, with C = 5`, 40, 366, { size: 14.5, align: 'left' });
        tx(ctx, 'chance that A is chosen next', 40, 410, { size: 15.5, align: 'left' }); mono(ctx, fx([0, D.beta.survey, D.beta.rex, D.beta.used][k], 3), 270, 410, { size: 19, align: 'left', color: C.WHITE });
      }));
    }, { st: 0 });
    s.step('Two programs written as world models of our game, tested on ten recorded turns. A does not know that a guess can be right and fails those three turns. B knows only that. The pass rate r is a rough score. Which program should the language model repair next?');
    s.step('**Sample, do not just take the better one.** Each program gets a Beta distribution, one value is drawn from each, and the larger draw wins. With the initial parameters printed in the survey and C = 5, A is chosen with probability 0.775.', t => go(t, L, 1));
    s.step('The REx paper has 1 in place of the first C. The curves lie further apart, and A is chosen with probability 0.875. For large C the choice becomes nearly greedy.', t => go(t, L, 2));
    s.step('REx also counts failures. After ten failed repairs of A its curve has moved left, and B is chosen in about two cases of three.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: say and can
  (function saycan() {
    const s = new Scene('#s-saycan', { height: 470 }), Sx = D.saycan, lab = Array.from({ length: 10 }, (_, i) => String(i + 1));
    const row = (ctx, y, vals, hi, name, col, fmt) => {
      tx(ctx, name[0], 40, y + 40, { size: 15.5, align: 'left', color: col }); tx(ctx, name[1], 40, y + 62, { size: 13.5, align: 'left' });
      F.bars(ctx, { x: 300, y: y + 14, w: 620, h: 76, vals, range: [0, hi], colors: vals.map(() => col), labels: lab, labelFont: 'mono', fmt });
    };
    const L = F.layer(s, (ctx, p) => {
      const long = near(p) === 3;
      row(ctx, 30, Sx.p, 0.25, ['say', 'our base model after ?5.>8.<'], K.model, v => fx(v));
      fade(ctx, G(p, 1), () => fade(ctx, long ? W(p, 3) : 1 - W(p, 3), () => row(ctx, 170, long ? Sx.q : Sx.now, 1.2, long ? ['can, long run', 'best discounted return'] : ['can', 'chance of being right now'], K.val, v => (v ? fx(v) : '0'))));
      fade(ctx, G(p, 2), () => fade(ctx, long ? W(p, 3) : 1 - W(p, 3), () => row(ctx, 310, long ? Sx.prod : Sx.prodnow, long ? 0.3 : 0.65, ['say × can', 'scaled to sum 1'], K.act, v => (v ? fx(v) : '0'))));
    }, { st: 0 });
    s.step('SayCan’s recipe on our game. The prompt says that the number is 6 or 7. The language model scores every action: our small base model prefers 6 and 7, and leaves much probability on guesses that cannot be right.');
    s.step('A value function scores the same actions in the current state. Here it is the chance that the guess is right at once: one half for 6 and 7, zero for the others.', t => go(t, L, 1));
    s.step('The product keeps what both support. All probability is now on 6 and 7.', t => go(t, L, 2));
    s.step(`The scale of the value matters. With the best long-run return in its place, a wasted guess still has value 0.85 against 0.95, since two turns remain. The product changes little: 6 and 7 together go from ${fx(100 * Sx.chance[0], 0)}% to ${fx(100 * Sx.chance[1], 0)}%.`, t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: the loop
  (function loop() {
    const s = new Scene('#s-loop', { width: 660, height: 440, code: { title: 'The main loop, after Figure 6.6', lang: 'py',
      lines: [['1', 'for step in range(steps):'], ['2', '    sampler = copy(learner)'], ['3', '    games = play(sampler, 32)'], ['4', '    batch = datums(advantages(games))'], ['5', '    loss = policy_loss(learner, batch)'], ['6', '    loss.backward(); opt.step()']],
      vars: { learner: K.pol, sampler: K.off, games: K.act, batch: K.act, loss: K.adv } } });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), ver = k >= 5 ? 1 : 0, sv = k >= 6 ? 1 : 0;
      const box = (x, y, w, h, a, b, col, on) => { panel(ctx, x, y, w, h, { color: on ? K.hi : col, fill: col, fillAlpha: 0.12, width: on ? 3 : 1.6 }); tx(ctx, a, x + w / 2, y + 26, { size: 16, color: col, bold: true }); if (b) math(ctx, b, x + w / 2, y + 58, { size: 21 }); };
      box(40, 40, 200, 86, 'learner', `θ_{${ver}}`, K.pol, k === 4 || k === 5);
      if (k >= 1) box(420, 40, 200, 86, 'sampler', `θ_{${sv}}`, K.off, k === 1 || k === 2 || k === 6);
      else { panel(ctx, 420, 40, 200, 86, { color: C.GREY_D, dash: [5, 5] }); tx(ctx, 'sampler, not made yet', 520, 84, { size: 14, color: C.GREY_C }); }
      fade(ctx, only(p, [1, 6]), () => { vec(ctx, 246, 82, 414, 82, K.hi, { width: 3 }); tx(ctx, 'copy the weights', 330, 64, { size: 14, color: K.hi }); });
      fade(ctx, W(p, 5), () => { tx(ctx, 'different weights now', 330, 82, { size: 14, color: K.bad }); });
      const seen = k >= 2;
      if (seen) { box(420, 190, 200, 86, '32 games', null, K.act, k === 2); mono(ctx, 'tokens, log q, r', 520, 246, { size: 14 }); vec(ctx, 520, 130, 520, 186, C.GREY_B); }
      if (k >= 3) { box(230, 320, 200, 86, 'batch', null, K.adv, k === 3); mono(ctx, 'x, y, log q, Adv', 330, 376, { size: 14 }); elbow(ctx, [[520, 280], [520, 362], [436, 362]], C.GREY_B); }
      if (k >= 4) elbow(ctx, [[226, 362], [140, 362], [140, 130]], C.GREY_B);
      fade(ctx, W(p, 4), () => { panel(ctx, 40, 190, 300, 86, { color: K.adv, fill: C.BG, fillAlpha: 1 }); mono(ctx, 'ratio p/q = exp(log p − log q)', 190, 218, { size: 13.5, color: C.WHITE }); tx(ctx, 'equal weights, so every ratio is 1', 190, 248, { size: 14, color: K.adv }); });
      fade(ctx, W(p, 5), () => { panel(ctx, 40, 190, 300, 86, { color: K.pol, fill: C.BG, fillAlpha: 1 }); tx(ctx, 'one step of Adam', 190, 218, { size: 15, color: K.pol }); tx(ctx, 'on this batch the ratios have moved', 190, 248, { size: 14 }); });
      if (k === 6) tx(ctx, 'next step: new games', 152, 232, { size: 14.5, color: K.hi, align: 'left' });
    }, { st: 0 });
    s.step('Two copies of one model play two roles. The **learner** has the weights that training changes. In the survey’s code it is a Tinker training client in the cloud, on this page a small network on the CPU.', { hl: ['1'], tok: [] });
    s.step('Every step begins by freezing a copy, the **sampler**. In the survey’s code: save the weights, then open a sampling client on them.', { hl: ['2'], tok: ['sampler', 'learner'] }, t => go(t, L, 1));
    s.step('The sampler plays 32 games in parallel. For every token it writes, the log-probability log q is stored at once.', { hl: ['3'], tok: ['games', 'sampler'] }, t => go(t, L, 2));
    s.step('Rewards become advantages, and every turn becomes a row of numbers, one per token.', { hl: ['4'], tok: ['batch', 'games'] }, t => go(t, L, 3));
    s.step('The learner reads the same tokens and computes its own log p. Its weights still equal the sampler’s, so all importance ratios are 1. If they are not, something is wrong already.', { hl: ['5'], tok: ['loss', 'learner', 'batch'] }, t => go(t, L, 4));
    s.step('One gradient step moves the learner to θ_{1}. The games in the buffer were played by θ_{0}. A second step on them would need the ratios.', { hl: ['6'], tok: ['loss'] }, t => go(t, L, 5));
    s.step('Instead the loop starts again with a new copy and new games. Forgetting this line is one of the faults measured below.', { hl: ['1', '2'], tok: ['sampler', 'learner'] }, t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: ratio per token or per action
  (function ratio() {
    const s = new Scene('#s-ratio', { height: 460 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      if (k <= 3) {
        const same = k === 3, P1 = same ? [0.5, 0.8] : [0.6, 0.9], q = [0.5, 0.8], w = same ? [1, 1] : D.two.w;
        tx(ctx, 'action = two tokens, Adv = 1', 230, 40, { size: 15 });
        [0, 1].forEach(i => {
          const x = 90 + 190 * i, y0 = 250, h = 170;
          rect(ctx, x, y0 - q[i] * h, 44, q[i] * h, K.off); rect(ctx, x + 54, y0 - P1[i] * h, 44, P1[i] * h, K.pol);
          mono(ctx, fx(q[i], 1), x + 22, y0 - q[i] * h - 12, { size: 14.5, color: K.off }); mono(ctx, fx(P1[i], 1), x + 76, y0 - P1[i] * h - 12, { size: 14.5, color: K.pol });
          seg(ctx, x - 14, y0, x + 112, y0, C.GREY_C, { width: 1.3 }); tx(ctx, `token ${i + 1}`, x + 49, y0 + 20, { size: 15 });
          mono(ctx, `ratio ${fx(w[i], w[i] === 1 ? 0 : i ? 3 : 1)}`, x + 49, y0 + 50, { size: 16, color: C.WHITE });
        });
        F.legend(ctx, 110, 344, [{ label: 'sampler q', color: K.off, swatch: true }, { label: 'learner p', color: K.pol, swatch: true }], { size: 14 });
        const pan = (y, name, form, val, sl, on) => { panel(ctx, 480, y, 440, 142, { color: on ? K.hi : C.GREY_D, width: on ? 2.4 : 1.3 }); tx(ctx, name, 500, y + 26, { size: 16, align: 'left', color: C.WHITE, bold: true }); mono(ctx, form, 500, y + 58, { size: 15, align: 'left' }); tx(ctx, 'pull on log p of token 1, token 2', 500, y + 92, { size: 14.5, align: 'left' }); mono(ctx, sl, 500, y + 118, { size: 17, align: 'left', color: K.adv }); mono(ctx, val, 900, y + 58, { size: 15, align: 'right', color: C.WHITE }); };
        if (k >= 1) pan(40, 'per action, (6.60)', same ? '1 · 1' : '1.2 · 1.125', same ? '= 1' : '= 1.35', same ? '1, 1' : '1.35, 1.35', k === 1);
        if (k >= 2) pan(210, 'per token, (6.61)', same ? '1 + 1' : '1.2 + 1.125', same ? '= 2' : '= 2.325', same ? '1, 1' : '1.2, 1.125', k === 2);
      }
      fade(ctx, W(p, 4), () => {
        const T = D.tokseq.slice(1), top = 0.08, x0 = 220, y0 = 340, h = 240;
        tx(ctx, 'relative error of the expected gradient of the token-level loss', 480, 40, { size: 16 });
        [0, 0.02, 0.04, 0.06, 0.08].forEach(v => { seg(ctx, x0 - 20, y0 - v / top * h, 820, y0 - v / top * h, K.grid, { width: 1 }); mono(ctx, `${fx(100 * v, 0)}%`, x0 - 30, y0 - v / top * h, { size: 13.5, align: 'right' }); });
        T.forEach((r, i) => { const x = x0 + 150 * i; rect(ctx, x + 20, y0 - r[3] / top * h, 80, r[3] / top * h, K.adv); mono(ctx, `${fx(100 * r[3], 1)}%`, x + 60, y0 - r[3] / top * h - 13, { size: 15, color: K.adv }); tx(ctx, `${r[0]} update${r[0] > 1 ? 's' : ''}`, x + 60, y0 + 22, { size: 15 }); mono(ctx, `KL ${fx(r[1], 2)}`, x + 60, y0 + 46, { size: 14 }); });
        seg(ctx, x0 - 20, y0, 820, y0, C.GREY_C, { width: 1.3 });
        tx(ctx, 'updates since the games were sampled', 480, 424, { size: 15 });
      });
    }, { st: 0 });
    s.step('Suppose the learner has already moved away from the sampler. An action has two tokens. The sampler gave them probabilities 0.5 and 0.8, the learner now gives 0.6 and 0.9. Each token has its own ratio.');
    s.step('Equation (6.60) weights the **whole action** by the probability ratio of the action, the product 1.35. The gradient of a product pulls on both tokens with the full 1.35.', t => go(t, L, 1));
    s.step('Equation (6.61) **sums over tokens**. Each token is pulled with its own ratio only. The value differs, 2.325, and so do the pulls. The two losses are different functions.', t => go(t, L, 2));
    s.step('When learner and sampler agree, all ratios are 1, and both losses pull with 1 on every token. So for the first step after sampling the two give the same gradient, even though the values 1 and 2 differ.', t => go(t, L, 3));
    s.step('How much does it matter further away? We listed all actions after one prompt and computed expected gradients exactly. The action-level loss has error 0. The token-level loss is 1% off after one more step on the same data and 6% after ten. These are large steps on a tiny problem.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 8: a rollout and what is stored
  (function rollout() {
    const s = new Scene('#s-rollout', { width: 660, height: 470, code: { title: 'One game, after Figure 6.7', lang: 'py',
      lines: [['1', 'obs = ["?"]'], ['2', 'while True:'], ['3', '    act, logq = sample(obs)'], ['4', '    hint, r, done = step(act)'], ['5', '    store(obs, act, logq, r)'], ['6', '    if done: break'], ['7', '    obs = obs + act + [hint]']],
      vars: { obs: K.state, act: K.act, logq: K.off, hint: K.state, r: K.rew } } });
    const T3 = D.hand.rows.slice(0, 3);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), turn = [0, 0, 0, 1, 1, 2][k], tr = T3[turn], showAct = k !== 0, showEnv = [2, 4, 5].includes(k), stored = [0, 0, 1, 1, 2, 3][k];
      const toks = [...tr.obs].map(c => [c, K.state]).concat(showAct ? [...tr.act].map(c => [c, K.act]) : []);
      const x0 = 50, dx = 48;
      tx(ctx, `turn ${turn + 1}`, 30, 30, { size: 15, align: 'left', color: K.hi });
      toks.forEach(([c, col], i) => tokenBox(ctx, x0 + dx * i, 84, c, col));
      tx(ctx, 'prompt', x0 - 20, 48, { size: 14, align: 'left', color: K.state });
      if (showAct) {
        const a0 = x0 + dx * tr.obs.length;
        tx(ctx, tr.obs.length > 1 ? 'sampled' : 'sampled', a0 - 20 + (tr.obs.length === 1 ? 24 : 0), 48, { size: 14, align: 'left', color: K.act });
        tr.logq.forEach((v, i) => mono(ctx, fx(v), a0 + dx * i, 122, { size: 13, color: K.off }));
        tx(ctx, 'log q', a0 + dx * tr.logq.length - 8, 122, { size: 14, color: K.off, align: 'left' });
      }
      if (showEnv) {
        const g = tr.act.replace('.', '');
        panel(ctx, 30, 160, 600, 44, { color: C.GREY_D });
        tx(ctx, `game, secret 7: ${g} ${turn === 0 ? '< 7, hint “higher”' : turn === 1 ? '> 7, hint “lower”' : '= 7, found'}`, 50, 183, { size: 15, align: 'left' });
        mono(ctx, `r = ${turn === 2 ? 1 : 0}`, 610, 183, { size: 15, align: 'right', color: K.rew });
      }
      tx(ctx, 'stored transitions', 30, 250, { size: 15, align: 'left' });
      [['obs', 40, K.state], ['act', 210, K.act], ['log q', 330, K.off], ['r', 600, K.rew]].forEach(([n, x, c]) => tx(ctx, n, x, 280, { size: 14, align: 'left', color: c }));
      seg(ctx, 30, 296, 630, 296, C.GREY_D, { width: 1.2 });
      for (let i = 0; i < 3; i++) {
        const y = 326 + 42 * i, q = T3[i];
        if (i >= stored) { mono(ctx, '·', 44, y, { size: 16, align: 'left', color: C.GREY_D }); continue; }
        mono(ctx, q.obs, 40, y, { size: 15.5, align: 'left', color: K.state }); mono(ctx, q.act, 210, y, { size: 15.5, align: 'left', color: K.act });
        mono(ctx, q.logq.map(v => fx(v)).join('  '), 330, y, { size: 15, align: 'left', color: K.off }); mono(ctx, String(q.r), 600, y, { size: 15.5, align: 'left', color: K.rew });
      }
    }, { st: 0 });
    const o = (hl, tok) => ({ hl, tok });
    s.step('A game begins with the prompt “?”. In the survey’s version the prompt holds the rules in words, and the answer may contain hundreds of thinking tokens. Ours has only the guess.', o(['1'], ['obs']));
    s.step('The sampler writes a guess token by token: “5”, then “.” to end it. Next to each token we keep its log-probability at the time of sampling. exp(−2.39) = 0.09: one of ten digits that were about equally likely. The full stop was nearly certain.', o(['3'], ['act', 'logq', 'obs']), t => go(t, L, 1));
    s.step('The game answers, and the turn is stored as one **transition**: prompt, action tokens, their log q, and the reward. The reward belongs to the turn, not to a token.', o(['4', '5'], ['hint', 'r', 'act', 'logq', 'obs']), t => go(t, L, 2));
    s.step('The next prompt is the old one, plus the guess, plus the hint. The tokens “5.” were sampled a moment ago and are prompt now. They must not be trained again in this row. The new action has three tokens.', o(['7', '3'], ['obs', 'act', 'hint', 'logq']), t => go(t, L, 3));
    s.step('10 is too high. The second transition is stored, with three log-probabilities.', o(['4', '5'], ['hint', 'r', 'act', 'logq', 'obs']), t => go(t, L, 4));
    s.step('7 is right: reward 1, and the game is over. Three turns gave three transitions with 2, 3 and 2 action tokens.', o(['4', '5', '6'], ['hint', 'r', 'act', 'logq', 'obs']), t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: from rewards to advantages
  (function returns() {
    const s = new Scene('#s-returns', { height: 500 }), H = D.hand.rows, mu = D.hand.mu, sd = D.hand.sd;
    const X = i => 190 + 130 * i + (i > 2 ? 60 : 0);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      tx(ctx, 'game 1, secret 7', X(1), 26, { size: 15 }); tx(ctx, 'game 2, secret 3', (X(3) + X(4)) / 2, 26, { size: 15 });
      H.forEach((h, i) => {
        tokenBox(ctx, X(i), 62, h.act, K.act, { w: 58, size: 16 });
        mono(ctx, fx(h.r, h.r % 1 ? 1 : 0), X(i), 104, { size: 16, color: K.rew });
      });
      tx(ctx, 'guess', 40, 62, { size: 15, align: 'left', color: K.act }); tx(ctx, 'reward r', 40, 104, { size: 15, align: 'left', color: K.rew }); tx(ctx, 'return G', 40, 140, { size: 15, align: 'left', color: K.rew });
      const know = i => (i <= 2 ? k >= 1 : k >= 2);
      H.forEach((h, i) => { mono(ctx, know(i) ? fx(h.G) : '?', X(i), 140, { size: 16, color: know(i) ? K.rew : C.GREY_C }); });
      if (k === 1) [1, 0].forEach(i => { vec(ctx, X(i + 1) - 34, 140, X(i) + 34, 140, K.rew); tx(ctx, '× 0.9', (X(i) + X(i + 1)) / 2, 158, { size: 13 }); });
      if (k === 2) { vec(ctx, X(4) - 34, 140, X(3) + 34, 140, K.rew); tx(ctx, '× 0.9', (X(3) + X(4)) / 2, 158, { size: 13 }); }
      const y0 = 340, u = 118;
      seg(ctx, 130, y0, 920, y0, C.GREY_C, { width: 1.3 }); mono(ctx, '0', 118, y0, { size: 13, align: 'right' }); mono(ctx, '1', 118, y0 - u, { size: 13, align: 'right' }); seg(ctx, 126, y0 - u, 920, y0 - u, K.grid, { width: 1 });
      mono(ctx, '−1', 118, y0 + u, { size: 13, align: 'right' }); seg(ctx, 126, y0 + u, 920, y0 + u, K.grid, { width: 1 });
      H.forEach((h, i) => {
        if (!know(i)) return;
        const v = k <= 3 ? h.G : h.adv, col = k <= 3 ? K.rew : K.adv, dim = k === 5 && i !== 0 && i !== 3;
        rect(ctx, X(i) - 34, Math.min(y0, y0 - v * u), 68, Math.abs(v) * u, col, dim ? 0.25 : 0.75);
        if (k >= 4) mono(ctx, sg(v, 2), X(i), v > 0 ? y0 - v * u + 16 : y0 - v * u - 34, { size: 15.5, color: C.WHITE });
      });
      fade(ctx, W(p, 3), () => { seg(ctx, 130, y0 - mu * u, 920, y0 - mu * u, K.hi, { dash: [7, 5], width: 2 }); tx(ctx, `mean μ = ${fx(mu, 3)}, standard deviation σ = ${fx(sd, 3)}`, 560, y0 + 60, { size: 15.5, color: K.hi }); });
      tx(ctx, k <= 3 ? 'returns' : 'advantages', 40, y0 - 60, { size: 15, align: 'left', color: k <= 3 ? K.rew : K.adv });
      if (k >= 4) math(ctx, 'Adv = (G − μ) / σ', 40, 190, { align: 'left', color: K.adv, size: 18 });
    }, { st: 0 });
    s.step('A batch small enough for paper: two games that we made up, five turns. The first finds the number in three turns. In the second the model wrote “.” with no number in its second turn. That is a format error: reward −0.1, and the game ends.');
    s.step('Equation (6.63), from the end of game 1: 1, then 0 + 0.9 · 1 = 0.9, then 0.9 · 0.9 = 0.81. The early guesses share the success, discounted by the turns still needed.', t => go(t, L, 1));
    s.step('Game 2: −0.1 for the empty guess and −0.09 for the turn before it. The recursion starts again at 0 for each game. If the return leaked from game 1 into game 2, all numbers would be wrong.', t => go(t, L, 2));
    s.step('**Return batch normalisation** (ReBN) pools all five turns of the batch. Their mean is 0.504 and their standard deviation, with n − 1, is 0.551.', t => go(t, L, 3));
    s.step('Equation (6.64): subtract the mean, divide by the standard deviation. Three turns are pushed up and two are pushed down. The advantages add up to 0.', t => go(t, L, 4));
    s.step('The same first guess, 5 on the prompt “?”, is praised in one game and blamed in the other. The blame belongs to what came later. Only the average over many games sorts this out, and the noise is the price of having no value function.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 10: shift by one
  (function datum() {
    const s = new Scene('#s-datum', { height: 500 }), E = D.datum, X = i => 250 + 104 * i, n = 6;
    const cell = (ctx, i, y, str, col, on) => { panel(ctx, X(i) - 44, y - 19, 88, 38, { color: on ? K.hi : C.GREY_D, radius: 5, width: on ? 2.6 : 1.1, fill: col, fillAlpha: 0.1 }); mono(ctx, str, X(i), y, { size: 16, color: col === C.GREY_D ? C.GREY_B : col }); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), bad = k === 4 || k === 5, lbl = (str, y, col) => tx(ctx, str, 180, y, { size: 15, align: 'right', color: col });
      const all = '?5.>10.';
      if (k === 0) {
        [...all].forEach((c, i) => { tokenBox(ctx, 200 + 90 * i, 180, c, i < 4 ? K.state : K.act, { w: 56, h: 48, size: 22 }); });
        tx(ctx, 'prompt, 4 tokens', 335, 128, { size: 15, color: K.state }); tx(ctx, 'action, 3 tokens', 650, 128, { size: 15, color: K.act });
        tx(ctx, 'read from left to right, each token is predicted from all tokens before it', 480, 250, { size: 15 });
        return;
      }
      fade(ctx, 1 - W(p, 0), () => {
        lbl('input x', 60, K.state); lbl('target y', 128, C.WHITE);
        [...E.x].forEach((c, i) => tokenBox(ctx, X(i), 60, c, i < 4 ? K.state : K.act, { w: 56 }));
        [...E.y].forEach((c, i) => { vec(ctx, X(i), 80, X(i), 106, C.GREY_B, { width: 1.8 }); tokenBox(ctx, X(i), 128, c, i < 3 ? K.state : K.act, { w: 56, on: k === 1 && i === 3 }); });
        if (k >= 2) { lbl(bad ? 'log q, one late' : 'log q', 198, bad ? K.bad : K.off); (bad ? E.wrong : E.logq).forEach((v, i) => { const own = bad ? i >= 4 : i >= 3; cell(ctx, i, 198, own ? fx(v, 2) : '0', own ? K.off : C.GREY_D, false); }); }
        if (k >= 3) { lbl(bad ? 'Adv, one late' : 'Adv', 262, bad ? K.bad : K.adv); E.y.split('').forEach((_, i) => { const own = bad ? i >= 4 : i >= 3; cell(ctx, i, 262, own ? sg(E.adv, 2) : '0', own ? K.adv : C.GREY_D, false); }); }
        if (k >= 5) {
          lbl('log p of y', 336, K.pol); E.logp.forEach((v, i) => { if (i >= 3) cell(ctx, i, 336, fx(v, 2), K.pol, false); });
          lbl('ratio p/q', 400, C.WHITE);
          const r = k === 6 ? [1, 1, 1] : [null, Math.exp(-E.dshift[0]), Math.exp(-E.dshift[1])];
          r.forEach((v, j) => { cell(ctx, 3 + j, 400, v === null ? 'no Adv' : fx(v, 2), v === null ? C.GREY_D : k === 6 ? K.val : K.bad, k === 5 && v !== null); });
          tx(ctx, k === 6 ? 'padding len(prompt) − 1 = 3' : 'padding len(prompt) = 4', 480, 460, { size: 16, color: k === 6 ? K.val : K.bad });
        }
        if (k === 3) tx(ctx, 'padding len(prompt) − 1 = 3, then one entry per action token', 480, 330, { size: 16 });
        if (k === 4) tx(ctx, 'padding len(prompt) = 4', 480, 330, { size: 16, color: K.bad });
      });
    }, { st: 0 });
    s.step('One transition, as tokens: the prompt “?5.>” and the action “10.”. A language model predicts every token from the ones before it.');
    s.step('So input and target are the same row, shifted by one: x drops the last token, y drops the first. The first action token “1” is the target under the **last prompt token** “>” (yellow).', t => go(t, L, 1));
    s.step('The stored log q are lined up with the targets. Three zeros for the three prompt targets, then the three numbers.', t => go(t, L, 2));
    s.step('The advantage of the turn is copied to each action token. The zeros in front do the masking: a prompt target is multiplied by 0. In Tinker’s format there is no other mask.', t => go(t, L, 3));
    s.step('**The classic bug.** Pad with the length of the prompt, 4 in place of 3. Everything lands one place late, the last entry falls off, and no shape is wrong. The first action token gets no advantage.', t => go(t, L, 4));
    s.step('Now the log p of “0” is compared with the stored log q of “1”. The ratio is exp(−0.24 + 1.72) = 4.38, although the weights are the same. The same happens in every row of the batch.', t => go(t, L, 5));
    s.step('The test that finds it: before the first optimiser step the learner equals the sampler, so **every ratio must be 1**. Check it on the very tensors that go into the loss.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: what a mask is for
  (function mask() {
    const s = new Scene('#s-mask', { height: 470 }), gr = D.grad;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      if (k <= 2) {
        ['?', '5', '.', '>'].forEach((c, i) => tokenBox(ctx, 90 + 62 * i, 200, c, K.state, { w: 50, h: 42, size: 20 }));
        tx(ctx, 'the same prompt', 183, 150, { size: 15, color: K.state });
        const A = k === 2 ? [1, 0.2] : [0.2, -0.6], names = ['a good guess', 'a wasted guess'], pr = [0.75, 0.25];
        [0, 1].forEach(i => { const y = 110 + 180 * i; vec(ctx, 312, 200, 440, y, C.GREY_B, { width: 1 + 5 * pr[i] }); mono(ctx, fx(pr[i]), 366, y + (i ? -10 : 8) + (i ? -26 : 0), { size: 15, align: 'right' }); panel(ctx, 446, y - 28, 170, 56, { color: K.act }); tx(ctx, names[i], 531, y, { size: 15.5, color: K.act });
          if (k >= 1) { tx(ctx, k === 2 ? 'return' : 'Adv', 640, y, { size: 15, align: 'left' }); mono(ctx, k === 2 ? fx(A[i], 1) : sg(A[i], 1), 700, y, { size: 19, align: 'left', color: k === 2 ? K.rew : K.adv }); } else { tx(ctx, 'value', 640, y, { size: 15, align: 'left' }); mono(ctx, i ? '0.2' : '1.0', 700, y, { size: 19, align: 'left', color: K.rew }); } });
        if (k === 0) tx(ctx, 'mean value 0.75 · 1 + 0.25 · 0.2 = 0.8', 480, 370, { size: 16 });
        if (k === 1) { tx(ctx, 'average advantage on every prompt token', 480, 360, { size: 16 }); mono(ctx, '0.75 · 0.2 + 0.25 · (−0.6) = 0', 480, 392, { size: 18, color: K.val }); }
        if (k === 2) { tx(ctx, 'average advantage on every prompt token', 480, 360, { size: 16 }); mono(ctx, '0.75 · 1.0 + 0.25 · 0.2 = 0.8', 480, 392, { size: 18, color: K.bad }); }
      }
      fade(ctx, W(p, 3), () => {
        tx(ctx, 'relative error of the expected gradient, all actions after “?5.>” listed', 480, 40, { size: 16 });
        const rows = [['nothing wrong', K.val], ['not centred', K.val], ['mask missing', K.val], ['stale log q', K.bad], ['mask missing, not centred', K.bad], ['shifted by one', K.bad]], u = 90;
        rows.forEach(([n, c], i) => { const y = 92 + 52 * i, v = gr[n][0]; tx(ctx, n, 320, y, { size: 15.5, align: 'right' }); rect(ctx, 340, y - 14, Math.max(1.5, v * u), 28, c); mono(ctx, v < 0.01 ? `${fx(v, 4)}` : fx(v), 340 + v * u + 12, y, { size: 15.5, align: 'left', color: c }); });
        seg(ctx, 340, 66, 340, 376, C.GREY_C, { width: 1.3 });
        for (let v = 0; v <= 5; v++) mono(ctx, String(v), 340 + v * u, 398, { size: 13.5 });
        tx(ctx, '1 means: as far from the policy gradient as no update at all', 560, 432, { size: 14.5 });
      });
    }, { st: 0 });
    s.step('What if the zeros are forgotten and the advantage is written on the prompt tokens too? The prompt is the same whichever action follows. Say that a good guess has probability 0.75 and value 1, and a wasted one probability 0.25 and value 0.2.');
    s.step('Suppose the advantage is centred **for this prompt**: value minus the mean 0.8. Over many samples a prompt token gets +0.2 in three cases of four, and −0.6 in the fourth. Its ratio is the same each time, so the average push is 0.', t => go(t, L, 1));
    s.step('Without centring nothing cancels. Every prompt token gets +0.8 on average. The model is trained to predict its own prompts, and this term does not fade with more data.', t => go(t, L, 2));
    s.step('Exact numbers for our game. Missing centring alone changes nothing on average, and neither does a missing mask alone if the advantage is centred for the prompt. The two together ruin the gradient. A stale log q and a shift by one do so on their own.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 12: the metrics on ten tokens
  (function metrics() {
    const s = new Scene('#s-metrics', { height: 510 }), S = D.hand.steps, toks = D.hand.rows.flatMap(r => [...r.act]), X = i => 130 + 84 * i;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), st = k === 0 ? S[0] : k === 6 ? S[5] : S[1], isD = k <= 3;
      toks.forEach((c, i) => tokenBox(ctx, X(i), 40, c, K.act));
      [2, 5, 7, 9].forEach(i => { if (i < 10) seg(ctx, X(i) - 42, 22, X(i) - 42, 58, C.GREY_C, { width: 1.2, dash: [3, 4] }); });
      if (isD) {
        const y0 = 220, u = 110;
        math(ctx, 'd = log q − log p', 40, 88, { size: 17, align: 'left' });
        seg(ctx, 80, y0, 930, y0, C.GREY_C, { width: 1.3 }); [['1', -1], ['0', 0], ['−0.5', 0.5]].forEach(([l, v]) => { mono(ctx, l, 72, y0 + v * u, { size: 13, align: 'right' }); });
        st.d.forEach((v, i) => { rect(ctx, X(i) - 24, Math.min(y0, y0 - v * u), 48, Math.abs(v) * u, v > 0 ? K.off : K.pol); mono(ctx, fx(v), X(i), v >= 0 ? y0 - v * u - 13 : y0 - v * u + 15, { size: 14, color: C.WHITE }); });
        if (k === 2) { seg(ctx, 80, y0 - st.kl1 * u, 930, y0 - st.kl1 * u, K.hi, { dash: [6, 5], width: 2 }); }
        if (k === 1) { tx(ctx, 'maroon: the learner now thinks the token less likely', 480, 330, { size: 15, color: K.off }); tx(ctx, 'teal: more likely', 480, 354, { size: 15, color: K.pol }); }
      } else {
        const y0 = 340, u = k === 6 ? 34 : 110;
        math(ctx, 'ratio p/q = exp(−d)', 40, 88, { size: 17, align: 'left' });
        if (k === 5 || k === 6) { rect(ctx, 80, y0 - 1.2 * u, 850, 0.4 * u, K.hi, 0.2); tx(ctx, '0.8 to 1.2', 936, y0 - 1.2 * u - 12, { size: 13.5, color: K.hi, align: 'right' }); }
        seg(ctx, 80, y0, 930, y0, C.GREY_C, { width: 1.3 }); (k === 6 ? [0, 2, 4, 6] : [0, 1]).forEach(v => mono(ctx, String(v), 72, y0 - v * u, { size: 13, align: 'right' }));
        st.w.forEach((v, i) => { const out = Math.abs(v - 1) > 0.2; rect(ctx, X(i) - 24, y0 - v * u, 48, v * u, (k >= 5 && out) ? K.bad : K.off, 0.7); mono(ctx, fx(v), X(i), y0 - v * u - 13, { size: 14, color: C.WHITE }); });
      }
      const y = 420, F4 = [['k_{1} = mean of d', fx(st.kl1, 4), 2], ['k_{2} = mean of d²/2', fx(st.kl2, 4), 3], ['effective sample', `${fx(100 * st.ess, 0)}%`, 4], ['outside 0.8 to 1.2', `${fx(100 * st.clipped, 0)}%`, 5]];
      F4.forEach(([n, v, at], i) => { const known = k === 0 || k >= at, x = 40 + 225 * i; panel(ctx, x, y, 210, 66, { color: k === at ? K.hi : C.GREY_D, width: k === at ? 2.6 : 1.2 }); tx(ctx, n, x + 105, y + 20, { size: 14.5 }); mono(ctx, known ? v : '?', x + 105, y + 46, { size: 18, color: known ? C.WHITE : C.GREY_C }); });
    }, { st: 0 });
    s.step('The ten action tokens of the two games, five turns between the dashed lines. Before the update the learner is the sampler: every difference d is 0, both KL estimates are 0, and the effective sample is 100%. This is the moment at which the survey’s Figure 6.10 takes its log p.');
    s.step('After one Adam step on this batch, with step size 0.004. The empty guess, last, was punished: d = 1.03. The first guess “5” appears twice with opposite advantages and has lost a little. Full stops that were certain have not moved.', t => go(t, L, 1));
    s.step('**k₁ is the plain mean of d**: (0.20 − 0.48 − 0.15 − 0.54 + 0.20 + 1.03)/10 = 0.026. Over many fresh games it settles at the KL divergence of q from p, per token. Positive and negative terms cancel, and on a small batch it can come out negative.', t => go(t, L, 2));
    s.step('**k₂ is the mean of d²/2**: 1.68/20 = 0.084. Nothing cancels. It is biased, but steadier, and for small differences the two agree on average. The survey’s rule of thumb is a limit of 0.01. This batch is tiny, so one step already goes far beyond it.', t => go(t, L, 3));
    s.step('**Effective sample size.** The ratios are the weights of the samples. (∑ w)²/∑ w² = 8.9 of 10 tokens. If a few ratios are large, the average rests on them alone, and this number drops.', t => go(t, L, 4));
    s.step('**Share outside the clip range.** With ε = 0.2, three of ten ratios lie outside 0.8 to 1.2. The clipped loss (6.62) gives such a token no gradient if it has already moved in the direction of its advantage. All three have moved that way, so all three would fall silent.', t => go(t, L, 5));
    s.step('After five steps on the same batch. k₂ is 0.73, the effective sample 43%, and six of ten tokens are out of range (the scale has changed). New games are needed long before this point.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 13: the optimum
  (function optimum() {
    const s = new Scene('#s-optimum', { height: 480 }), O = D.opt.byFirst;
    const N = { 5: [0, null], 2: [1, 5], 8: [1, 5], 1: [2, 2], 3: [2, 2], 6: [2, 8], 9: [2, 8], 4: [3, 3], 7: [3, 6], 10: [3, 9] }, X = g => 110 + 74 * (g - 1), Y = l => 70 + 84 * l;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), path = [5, 8, 6, 7];
      fade(ctx, only(p, [0, 1, 2]), () => {
        Object.entries(N).forEach(([g, [l, par]]) => { if (par) { const on = k === 1 && path.includes(+g); link(ctx, X(par), Y(l - 1), X(g), Y(l), { color: on ? K.hi : C.GREY_C, width: on ? 3.4 : 1.6, head: 7 }); } });
        Object.entries(N).forEach(([g, [l]]) => F.node(ctx, X(+g), Y(l), g, { color: k === 1 && path.includes(+g) ? K.hi : K.act, r: 21, font: 'mono' }));
        [0, 1, 2, 3].forEach(l => { tx(ctx, k === 2 ? `turn ${l + 1}: ${[1, 2, 4, 3][l]} number${l ? 's' : ''}` : `turn ${l + 1}`, 938, Y(l), { size: 15, align: 'right', color: k === 2 ? K.hi : C.GREY_A }); });
        if (k === 0) tx(ctx, 'left: “lower”, right: “higher”', 440, 400, { size: 15 });
        if (k === 1) tx(ctx, 'secret 7: 5, 8, 6, 7', 440, 400, { size: 16, color: K.hi });
        if (k === 2) mono(ctx, '(1·1 + 2·2 + 4·3 + 3·4)/10 = 29/10 = 2.9 turns', 440, 400, { size: 17, color: C.WHITE });
      });
      fade(ctx, only(p, [3, 4]), () => {
        const vals = O.map(o => o[k === 4 ? 1 : 0]), top = Math.max(...vals);
        const B = { x: 110, y: 90, w: 800, h: 250, vals, range: [0, 1.1], labels: O.map((_, i) => String(i + 1)), labelFont: 'mono', colors: vals.map(v => (v > top - 1e-6 ? K.rew : C.GREY_B)), fmt: v => fx(v, 3) };
        [0, 0.5, 1].forEach(v => { mono(ctx, fx(v, 1), 96, 340 - v / 1.1 * 250, { size: 13.5, align: 'right' }); if (v < 1) seg(ctx, 104, 340 - v / 1.1 * 250, 910, 340 - v / 1.1 * 250, K.grid, { width: 1 }); });
        F.bars(ctx, B); tx(ctx, k === 4 ? 'best possible discounted return, γ = 0.9' : 'best possible reward, no discount', 510, 44, { size: 16 }); tx(ctx, 'first guess', 510, 386, { size: 15 });
      });
      fade(ctx, W(p, 5), () => {
        const x0 = 130, u = 180, y0 = 250, at = (v, col, l, dy) => { seg(ctx, x0 + v * u, y0 - 30, x0 + v * u, y0 + 30, col, { width: 4 }); tx(ctx, l, x0 + v * u, y0 + dy, { size: 15, color: col }); };
        seg(ctx, x0, y0, x0 + 4.4 * u, y0, C.GREY_C, { width: 1.5 }); [0, 1, 2, 3, 4].forEach(v => { seg(ctx, x0 + v * u, y0, x0 + v * u, y0 + 8, C.GREY_C); mono(ctx, String(v), x0 + v * u, y0 + 24 + (v === 4 ? 26 : 0), { size: 14 }); });
        rect(ctx, x0 + 2.6 * u, y0 - 12, 0.6 * u, 24, K.adv, 0.35); tx(ctx, 'survey, Figure 6.11(b): 2.6 to 3.2', x0 + 2.75 * u, y0 + 86, { size: 15, color: K.adv }); seg(ctx, x0 + 2.75 * u, y0 + 16, x0 + 2.75 * u, y0 + 72, K.adv, { width: 1.2 });
        at(2.9, K.val, 'expected, best strategy: 2.9', -88); seg(ctx, x0 + 2.9 * u, y0 - 74, x0 + 2.9 * u, y0 - 30, K.val, { width: 1.2 });
        at(Math.log2(10), K.bad, 'log₂ 10 = 3.32', -50); at(4, C.WHITE, 'worst case: 4', -50);
        tx(ctx, 'turns', x0 + 2 * u, y0 + 130, { size: 15 });
      });
    }, { st: 0 });
    s.step('The whole of an optimal strategy for ten numbers: guess the middle of what is left, then follow the hint. Every number sits somewhere in this tree, and its depth is the number of turns it costs.');
    s.step('For the secret 7 the guesses are 5, 8, 6, 7. It is one of three numbers that need the fourth turn.', t => go(t, L, 1));
    s.step('One number is found in the first turn, two in the second, four in the third, three in the fourth. The mean is 2.9 turns. No strategy does better, because no level of a tree can hold more: 1, 2, 4, 8.', t => go(t, L, 2));
    s.step('Reward alone does not single out this strategy. Whoever starts with 3, 4, 5, 6, 7 or 8 can still find every number within four turns and earn 1.000. Starting with 2 leaves eight numbers for three turns, one too many.', t => go(t, L, 3));
    s.step('Discounting by 0.9 rewards speed. Now only 4 to 7 are optimal, with 0.823. The differences are small: 0.815 for 3 or 8. This number, 0.8227, is the mark that our trained model has to reach.', t => go(t, L, 4));
    s.step('The survey gives log₂(10) = 3.32 as the expected number of turns. The exact value is 2.9, below it, because a right guess ends the game early. The survey’s own curve moves between 2.6 and 3.2 (our reading of the plot).', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 14: what the training loop learns
  (function learn() {
    const s = new Scene('#s-learn', { height: 500 }), E = D.evals.A, B = D.evals.B[D.evals.B.length - 1], last = E[E.length - 1];
    const P = F.axes({ x: 90, y: 60, w: 480, h: 340, xr: [0, 150], yr: [0, 1], xt: [0, 50, 100, 150], yt: [0, 0.25, 0.5, 0.75, 1], fy: v => fx(v), xlab: 'updates, 32 games each', ylab: 'exact value, mean of 20 runs', ylabDx: 56 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2]), () => {
        P.draw(ctx);
        const curve = (j, col, name, dy) => { const pts = E.map(e => [e[0], e[j]]); if (k === 0) { dot(ctx, P.X(0), P.Y(pts[0][1]), col, 6); return; } F.polyline(ctx, P, pts, col, { width: 2.6 }); pts.forEach(q => dot(ctx, P.X(q[0]), P.Y(q[1]), col, 4.5)); tx(ctx, name, P.X(148), P.Y(pts[pts.length - 1][1]) + dy, { size: 14.5, color: col, align: 'right' }); };
        if (k <= 1) { seg(ctx, P.X(0), P.Y(D.opt.J), P.X(150), P.Y(D.opt.J), C.WHITE, { dash: [7, 5], width: 1.8 }); tx(ctx, 'best possible, 0.823', P.X(4), P.Y(D.opt.J) - 15, { size: 14.5, color: C.WHITE, align: 'left' }); }
        curve(1, K.val, k === 1 ? 'discounted return' : '', 26);
        if (k === 0) tx(ctx, 'base model, 0.468', P.X(0) + 14, P.Y(E[0][1]), { size: 14.5, color: K.val, align: 'left' });
        if (k === 2) { curve(3, K.rew, 'reward', -16); curve(7, K.act, '', 0); tx(ctx, 'share of games won', P.X(148), P.Y(0.47), { size: 14.5, color: K.act, align: 'right' }); tx(ctx, 'discounted return', P.X(46), P.Y(0.855), { size: 14.5, color: K.val, align: 'left' }); vec(ctx, P.X(118), P.Y(0.5), P.X(114), P.Y(0.66), K.act, { width: 1.4 }); }
        const f3 = v => fx(v, 3), rows = k === 2 ? [['reward', f3(last[3]), K.rew], ['games won', `${fx(100 * last[7], 0)}%`, K.act], ['turns', fx(last[5]), C.WHITE], ['turns of the optimum', '2.90', C.GREY_A]] : k === 1 ? [['20 runs, batch A', `${f3(last[1])} ± ${f3(last[2])}`, K.val], ['20 new runs, batch B', `${f3(B[1])} ± ${f3(B[2])}`, K.val], ['best possible', '0.823', C.WHITE], ['600 updates, 19 runs', f3(D.long.rest[0]), K.val], ['600 updates, 1 run', fx(-0.1, 1), K.bad]] : [['reward', f3(D.base.reward), K.rew], ['games won', `${fx(100 * D.base.found, 0)}%`, K.act], ['format errors', `${fx(100 * D.base.bad, 0)}%`, K.bad], ['turns', fx(D.base.turns), C.WHITE]];
        F.facts(ctx, 610, 110, 320, rows, { title: k === 0 ? 'the base model' : k === 1 ? 'after 150 updates, unless noted' : 'after 150 updates, batch A', size: 14.5, lh: 34 });
      });
      fade(ctx, only(p, [3]), () => {
        const lab = D.first.map((_, i) => String(i + 1)), cols = D.first.map((_, i) => (i >= 3 && i <= 6 ? K.act : C.GREY_B));
        [[70, D.baseFirst, 'base model'], [280, D.first, 'after 150 updates, mean of 20 runs']].forEach(([y, v, n]) => { tx(ctx, n, 130, y - 34, { size: 15.5, align: 'left' }); F.bars(ctx, { x: 130, y, w: 700, h: 130, vals: v, range: [0, 0.45], labels: lab, labelFont: 'mono', colors: cols }); });
        tx(ctx, 'first guess (orange: the four optimal ones)', 480, 466, { size: 15 });
      });
    }, { st: 0 });
    s.step(`Our base model was trained to imitate a careless beginner: half of its guesses use the hints, half do not, and one turn in ten is garbled. It wins ${fx(100 * D.base.found, 0)}% of the games. Its value is exact: we listed every history the game can produce.`);
    s.step(`Policy gradient at work. The points are exact values of the policy, joined by straight lines. After 150 updates the discounted return is ${fx(last[1], 3)}, 98% of the best possible, and a second batch of 20 runs agrees. With 600 updates 19 of 20 runs reach ${fx(D.long.rest[0], 3)} on average, and one has collapsed to format errors.`, t => go(t, L, 1));
    s.step(`Look at three curves of the same runs. The reward is ${fx(last[3], 2)} and seems finished. But ${fx(100 * (1 - last[7]), 0)}% of the games are still lost: the consolation for a close last guess hides them. A single averaged reward is a poor instrument.`, t => go(t, L, 2));
    s.step('The first guess. The beginner spreads it over all ten numbers. After training 97% of the probability is on the four optimal guesses, 4 to 7. Nobody told the model about halving.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 15: six faults and what the log shows
  (function symptoms() {
    const s = new Scene('#s-symptoms', { height: 500 });
    const V = [['none', 'nothing wrong'], ['nomask', 'mask missing'], ['nocentre', 'not centred'], ['both', 'neither mask nor centring'], ['shift', 'shifted by one'], ['stale', 'log q ten updates old'], ['oldsampler', 'sampler never refreshed']];
    const c = (f, key, i) => D.curves[f][key][i][0], small = v => (v < 1e-6 ? '0' : v < 0.1 ? fx(v, 3) : fx(v, 1));
    const cols = [['k_{2} in the loss', 'update 1', f => c(f, 'before.kl2', 0), small, v => v > 1e-6], ['k_{2} in the loss', 'update 20', f => c(f, 'before.kl2', 19), small, v => v > 1e-6], ['k_{2}, Fig. 6.10', 'update 20', f => c(f, f === 'shift' ? 'true.kl2' : 'before.kl2', 19), small, v => v > 1e-6], ['tokens trained', 'per action token', f => c(f, 'trained', 0), v => fx(v, 1), v => Math.abs(v - 1) > 0.05], ['entropy', 'update 150', f => c(f, 'entropy', 149), v => fx(v), v => Math.abs(v - D.curves.none.entropy[149][0]) > 0.15], ['value', 'update 150', f => D.final[`same:${f}`].A.J[0], v => fx(v), v => v < 0.76]];
    const X = i => 330 + 112 * i, Y = i => 104 + 50 * i, rowAt = [[0], [1, 2, 3], [4], [5], [6]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      cols.forEach(([a, b], i) => { tx(ctx, a, X(i), 34, { size: 14, color: C.GREY_A }); tx(ctx, b, X(i), 56, { size: 13.5, color: C.GREY_B }); });
      seg(ctx, 30, 74, 940, 74, C.GREY_D, { width: 1.2 });
      V.forEach(([f, name], r) => {
        const at = rowAt.findIndex(a => a.includes(r)), on = at === k;
        ctx.save(); ctx.globalAlpha *= on || r === 0 ? 1 : at < k ? 0.55 : 0.28;
        if (on) panel(ctx, 26, Y(r) - 22, 916, 44, { color: K.hi, radius: 6, width: 1.8 });
        tx(ctx, name, 40, Y(r), { size: 15, align: 'left', color: on ? C.WHITE : C.GREY_A });
        cols.forEach(([, , get, fmt, odd], i) => { const v = get(f), bad = odd(v); if (bad) rect(ctx, X(i) - 44, Y(r) - 16, 88, 32, K.bad, 0.3); mono(ctx, fmt(v), X(i), Y(r), { size: 15.5, color: bad ? C.WHITE : C.GREY_A }); });
        ctx.restore();
      });
      tx(ctx, 'red: differs from what correct code shows', 480, 472, { size: 14.5 });
    }, { st: 0 });
    const J = f => fx(D.final[`same:${f}`].A.J[0], 2);
    s.step('Six faults, injected one at a time into the working code, 20 runs each, same step size. First the healthy row. Before each update the KL is 0 up to rounding, one token is trained for each action token, and the value ends at 0.80 of 0.82. The entropy has fallen because the policy has become sure.');
    s.step(`**No mask, no centring.** The KL sees nothing at all. A missing mask shows in the number of tokens trained, 2.7 for each action token. Alone it did no clear harm to the value here, ${J('nomask')}, but the entropy fell further. Without centring the value is ${J('nocentre')}, and with both faults ${J('both')}, as Scene 11 leads us to expect.`, t => go(t, L, 1));
    s.step(`**Shifted by one.** The KL inside the loss is 2.0 at the first update, where it has to be 0. The code of Figure 6.10 compares the stored values with the last outputs of the model and skips the faulty padding: it reports 0. The value falls to ${J('shift')}, below the base model’s 0.47.`, t => go(t, L, 2));
    s.step(`**Stale log q.** Here the stored values come from weights ten updates old. Update 1 looks clean, because all weights are still equal. By update 20 k₂ is 0.066 and k₁ is −0.058. A KL divergence cannot be negative: the tokens were not drawn from this q. Value ${J('stale')}.`, t => go(t, L, 3));
    s.step(`**Sampler never refreshed.** All games come from the base model, with correct log q. The ratios are honest, but they correct each token only for itself, and a few of them carry most of the weight. k₂ is 1.3 at update 20, the effective sample 60%, and 19% at update 150. The learner’s value is ${J('oldsampler')} ± 0.07, while the logged reward stays at the base model’s 0.58.`, t => go(t, L, 4));
    s.done();
  })();
})();
