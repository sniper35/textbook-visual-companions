/* Murphy RL overview, Sections 7.1 to 7.4: the animated scenes. Numbers come from ch07a-data.js (checks/ch07a_checks.py).
 *
 * As on the other pages, every scene has one drawing layer whose only moving property is `st`, the step number. A piece that
 * arrives at step k is drawn at strength G(p, k); a highlight that belongs to step k alone uses W(p, k). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, G, W, lerp, clamp, tx, fade, seg, vec, dot, node, link, panel } = F;
  const D = window.CH07A;
  const near = p => Math.round(p.st);
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const math = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: /[_^]\{/.test(str) ? 'sans' : 'mono', size: 14 }, o));   // mono text has no raised or lowered digits
  const num = (v, d = 2) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('-', '−');
  const rect = (ctx, x, y, w, h, color, a = 0.75) => fade(ctx, a, () => { ctx.fillStyle = color; ctx.fillRect(x, y, w, h); });

  // horizontal bars with the number at the end; rows: [label, value, color, text]
  function hbars(ctx, x, y, w, max, rows, o = {}) {
    const lh = o.lh ?? 34, lw = o.lw ?? 130;
    rows.forEach(([label, v, color, text], i) => {
      const yy = y + i * lh;
      tx(ctx, label, x + lw - 10, yy, { align: 'right', size: 14 });
      rect(ctx, x + lw, yy - 9, v / max * w, 18, color);
      mono(ctx, text ?? num(v), x + lw + v / max * w + 8, yy, { align: 'left', color });
    });
    seg(ctx, x + lw, y - 16, x + lw, y + (rows.length - 1) * lh + 16, C.GREY_C, { width: 1.3 });
  }

  // ------------------------------------------------------------------ Scene 1: regret in one world
  (function oneWorld() {
    const s = new Scene('#s-regret', { height: 470 });
    const run = D.world.run, E = D.world.exact, X = i => 40 + i * 44.5;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      panel(ctx, 40, 24, 420, 58, { color: K.act });
      tx(ctx, 'arm 1 wins with chance 0.7', 250, 53, { size: 16, color: C.WHITE });
      panel(ctx, 500, 24, 420, 58, { color: K.act });
      tx(ctx, 'arm 2 wins with chance 0.3', 710, 53, { size: 16, color: C.WHITE });
      run.forEach(([a, win], i) => {
        const bad = a === 1 && k >= 2 && k < 4;
        panel(ctx, X(i), 116, 38, 38, { color: bad ? K.adv : C.GREY_C, fill: bad ? K.adv : undefined, fillAlpha: 0.3, radius: 5, width: bad ? 2.4 : 1.2 });
        mono(ctx, String(a + 1), X(i) + 19, 136, { size: 16, color: K.act });
        dot(ctx, X(i) + 19, 174, win ? K.rew : C.GREY_C, 7, { hollow: !win });
      });
      tx(ctx, 'arm pulled, 20 pulls in order; below it a filled dot for a win', 480, 100, { size: 13.5 });
      fade(ctx, only(p, [0]), () => {
        tx(ctx, 'The agent knows neither number. It finds out by pulling.', 480, 262, { size: 17, color: C.WHITE });
        tx(ctx, 'Always pulling arm 1 would win 14 times on average.', 480, 296, { size: 17, color: K.rew });
      });
      fade(ctx, only(p, [1]), () => {
        mono(ctx, '20 · 0.7 = 14 wins expected from arm 1', 480, 250, { size: 17, color: K.rew });
        mono(ctx, '14 wins in this run', 480, 284, { size: 17, color: K.rew });
        tx(ctx, 'shortfall 0, although two pulls went to the wrong arm', 480, 320, { size: 16, color: C.WHITE });
      });
      fade(ctx, only(p, [2]), () => {
        mono(ctx, 'gap Δ = 0.7 − 0.3 = 0.4', 480, 250, { size: 17, color: K.adv });
        mono(ctx, 'regret counted for this run = 2 · 0.4 = 0.8', 480, 284, { size: 17, color: K.adv });
      });
      fade(ctx, only(p, [3, 4]), () => {
        tx(ctx, 'cumulative regret after 20 pulls', 250, 226, { size: 15, color: C.WHITE });
        hbars(ctx, 30, 262, 230, 4, [['Thompson', E.thompson[0], K.adv], ['taking turns', E.turns[0], K.adv], ['greedy', E.greedy[0], K.adv]]);
        tx(ctx, 'exact means over all runs', 250, 372, { size: 13.5 });
      });
      fade(ctx, only(p, [4]), () => {
        tx(ctx, 'simple regret of the arm named at the end', 720, 226, { size: 15, color: C.WHITE });
        hbars(ctx, 500, 262, 230, 0.04, [['Thompson', E.thompson[2], K.adv, num(E.thompson[2], 3)], ['taking turns', E.turns[2], K.adv, num(E.turns[2], 3)], ['greedy', E.greedy[2], K.adv, num(E.greedy[2], 3)]]);
        tx(ctx, 'other scale: 0.04 here is as long as 4 on the left', 720, 372, { size: 13.5 });
      });
      const foot = ['one run of Thompson sampling, seed 0', 'realised shortfall: mostly luck', 'count the wrong pulls and price them with the gap', `Thompson: ${num(E.thompson[1], 2)} pulls of arm 2 on average, times 0.4`, 'the order of the three methods is different on the right'][k];
      tx(ctx, foot, 480, 430, { size: 15, color: K.hi });
    }, { st: 0 });
    s.step('A bandit with two arms, and twenty pulls. The strip shows one run of an agent we will meet in Scene 7. It tries arm 2 twice, loses both times, and then stays with arm 1.');
    s.step('How much did not knowing cost? Comparing wins is a poor measure. This run won 14 times, exactly what the best arm wins on average, so the shortfall is 0. Luck covered the two wasted pulls.', t => go(t, L, 1));
    s.step('Count the wrong pulls in place of the wins. Each pull of arm 2 costs the **gap** Δ = 0.4 on average, whatever the coin showed. This run is charged 0.8.', t => go(t, L, 2));
    s.step(`Averaging over runs gives the **expected cumulative regret**: the gap times the expected number of wrong pulls. For this agent that is 0.4 · ${num(E.thompson[1], 2)} = ${num(E.thompson[0])}. Taking turns wastes ten pulls and pays 4. Greedy pays least here, in this one world and with this short horizon.`, t => go(t, L, 3));
    s.step(`A different question: after 20 free pulls, name one arm for ever. The expected loss of that choice is the **simple regret**. Now taking turns is best, with ${num(E.turns[2], 3)}, because it learned most about both arms. A guarantee about one kind of regret says little about the other.`, t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: regret as a map over worlds
  (function worlds() {
    const s = new Scene('#s-worlds', { height: 480 });
    const M = D.maps, size = 252, X0 = [44, 354, 664], Y0 = 74, c = size / 21, top = 2.1;
    const NAME = [['thompson', 'Thompson sampling'], ['bayes', 'Bayes-optimal'], ['minimax', 'minimax']];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      NAME.forEach(([id, title], m) => fade(ctx, m === 0 ? 1 : G(p, m + 1), () => {
        const x0 = X0[m], y0 = Y0, A = M[id];
        tx(ctx, title, x0 + size / 2, 48, { size: 15.5, color: C.WHITE });
        ctx.save();
        const a0 = ctx.globalAlpha;
        for (let i = 0; i < 21; i++) for (let j = 0; j < 21; j++) {
          ctx.globalAlpha = a0 * (0.03 + 0.97 * A.map[i][j] / top);
          ctx.fillStyle = K.adv;
          ctx.fillRect(x0 + i * c, y0 + (20 - j) * c, c + 0.5, c + 0.5);
        }
        ctx.restore();
        ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.strokeRect(x0, y0, size, size); ctx.restore();
        for (const v of [0, 0.5, 1]) {
          mono(ctx, v === 0.5 ? '0.5' : String(v), x0 + c / 2 + v * 20 * c, y0 + size + 14, { size: 12, color: C.GREY_B });
          if (m === 0) mono(ctx, v === 0.5 ? '.5' : String(v), x0 - 13, y0 + size - c / 2 - v * 20 * c, { size: 12, color: C.GREY_B });
        }
        tx(ctx, 'success rate of arm 1', x0 + size / 2, y0 + size + 33, { size: 13 });
        if (m === 0) { ctx.save(); ctx.translate(x0 - 30, y0 + size / 2); ctx.rotate(-Math.PI / 2); tx(ctx, 'success rate of arm 2', 0, 0, { size: 13 }); ctx.restore(); }
        const at = v => [x0 + c / 2 + v[0] * 20 * c, y0 + size - c / 2 - v[1] * 20 * c];
        const shown = m === 0 ? 1 : m + 1;
        fade(ctx, G(p, shown), () => {
          const [hx, hy] = at(A.at);
          dot(ctx, hx, hy, K.hi, 9, { hollow: true, bg: 'rgba(0,0,0,0)' });
          tx(ctx, 'average', x0 + 26, y0 + size + 68, { size: 14, align: 'left' });
          mono(ctx, num(A.avg, 3), x0 + size - 26, y0 + size + 68, { size: 16, align: 'right', color: (k === 2 && m === 1) || k === 4 ? K.hi : K.adv });
          tx(ctx, 'largest (ring)', x0 + 26, y0 + size + 94, { size: 14, align: 'left' });
          mono(ctx, num(A.max, 3), x0 + size - 26, y0 + size + 94, { size: 16, align: 'right', color: (k === 3 && m === 2) || k === 5 ? K.hi : K.adv });
        });
        if (m === 0) fade(ctx, W(p, 0), () => { const [wx, wy] = at([0.7, 0.3]); dot(ctx, wx, wy, C.WHITE, 5); mono(ctx, num(1.9303), wx, wy + 18, { size: 14, color: C.WHITE }); });
      }));
      fade(ctx, only(p, [0]), () => {
        F.wrap(ctx, 'Each small square is a world: a pair of success rates. Its brightness is the expected cumulative regret of one policy in that world after 20 pulls, computed exactly. On the diagonal the arms are equal and nothing can be lost.', 372, 130, 520, { size: 15.5 });
        tx(ctx, 'white dot: the world of Scene 1', 372, 262, { size: 15, align: 'left', color: C.WHITE });
      });
      fade(ctx, only(p, [1]), () => F.wrap(ctx, 'The average over all worlds is the Bayesian regret, here for a uniform prior on both rates. The largest value over all worlds is what (7.5) calls the maximum regret.', 372, 150, 520, { size: 15.5 }));
      const foot = ['', '', 'smallest possible average', 'smallest possible maximum (up to 0.005, the size of the grid)', 'average regret = 20 · 2/3 − expected wins', 'the hardest prior: 14 worlds with gaps of 0.25 or 0.30'][k];
      if (foot) tx(ctx, foot, 480, 456, { size: 15, color: K.hi });
    }, { st: 0 });
    s.step('Regret is a number for one policy **in one world**, and the agent does not know which world it is in. So draw all worlds at once. Thompson sampling loses most where the arms differ clearly but not enormously, and little near the diagonal.');
    s.step(`Two ways to turn the map into one number. The **average** is ${num(M.thompson.avg, 2)}. The **maximum** is ${num(M.thompson.max, 2)}, in the world (${M.thompson.at.join(', ')}). They lead to two different best policies.`, t => go(t, L, 1));
    s.step(`The **Bayes-optimal** policy has the smallest possible average, ${num(M.bayes.avg, 3)}. We find it in Scene 5 by planning over beliefs. Its worst world costs ${num(M.bayes.max, 3)}.`, t => go(t, L, 2));
    s.step(`The **minimax** policy of (7.6) has the smallest possible maximum, ${num(M.minimax.max, 3)}, and pays for it with a slightly higher average, ${num(M.minimax.avg, 3)}. For a problem this small it is the solution of a linear program.`, t => go(t, L, 3));
    s.step('The average needs no new theory. The best arm wins 2/3 of the time on average under the uniform prior, so average regret is a constant minus expected wins. Maximising expected utility and minimising Bayesian regret are the same task. What separates the two camps is **average against worst case**.', t => go(t, L, 4));
    s.step('The two camps also meet. The linear program names the prior that is hardest for the learner, spread over 14 worlds. Planning against that prior gives the regret 1.270, the minimax value on the grid. So here the minimax value is a Bayesian value, for a very pessimistic prior.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: where the comparison is made
  (function mdp() {
    const s = new Scene('#s-mdp', { height: 420 });
    const P = { start: [150, 190], dead: [390, 90], cave: [390, 290] };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), mine = k >= 1;
      link(ctx, ...P.start, ...P.dead, { r1: 34, r2: 34, color: mine ? K.act : C.GREY_B, width: mine ? 3.4 : 2 });
      link(ctx, ...P.start, ...P.cave, { r1: 34, r2: 34, color: C.GREY_B });
      mono(ctx, 'left, 0', 236, 112, { color: K.rew });
      mono(ctx, 'right, 0', 236, 270, { color: K.rew });
      node(ctx, ...P.start, 'start', { r: 34, font: 'sans', size: 14 });
      node(ctx, ...P.dead, 'dead end', { r: 38, font: 'sans', size: 13 });
      node(ctx, ...P.cave, 'cave', { r: 34, font: 'sans', size: 14 });
      vec(ctx, 432, 76, 520, 60, mine ? K.act : C.GREY_B, { width: mine ? 3.4 : 2 });
      vec(ctx, 432, 104, 520, 120, C.GREY_B);
      vec(ctx, 428, 276, 520, 256, C.GREY_B);
      vec(ctx, 428, 304, 520, 324, C.GREY_B);
      [['left, 0', 60], ['right, 0', 120], ['left, 0', 256], ['right, 1', 324]].forEach(([w, y]) => mono(ctx, w, 530, y, { align: 'left', color: K.rew }));
      tx(ctx, 'two steps, then the episode ends', 300, 380, { size: 14 });
      const T = [
        ['the best policy', 'right, then right', 'return 1', K.rew],
        ['the agent (orange)', 'left, then left', 'return 0, so the regret is 1', K.adv],
        ['(7.3) as printed', 'start: 0 − 0, dead end: 0 − 0', 'sum 0', K.bad],
        ['price in values', 'start: 1 − 0, dead end: 0 − 0', 'sum 1', K.adv]][k];
      panel(ctx, 640, 96, 296, 186, { color: C.GREY_D });
      tx(ctx, T[0], 788, 130, { size: 16, color: C.WHITE });
      mono(ctx, T[1], 788, 184, { size: 14 });
      mono(ctx, T[2], 788, 236, { size: 15, color: T[3] });
      if (k === 3) { mono(ctx, 'V* = 1', 150, 246, { color: K.val }); mono(ctx, 'V* = 0', 390, 34, { color: K.val }); mono(ctx, 'V* = 1', 390, 344, { color: K.val }); }
    }, { st: 0 });
    s.step('In a bandit, the agent’s choices change nothing but its reward. In an MDP they change where it is. Here the only reward sits behind the cave. The best policy goes right twice and earns 1.');
    s.step('Our agent goes left, into a dead end, and earns 0. Its regret, the difference between the two expected returns, is 1. The survey’s sentence and its footnote on p. 173 both say this.', t => go(t, L, 1));
    s.step('Equation (7.3) compares **rewards** of the two policies’ actions in the states that the **agent** visits. At the start both actions pay 0. In the dead end everything pays 0. The sum is 0, and the mistake that ruined the episode is invisible.', t => go(t, L, 2));
    s.step('To compare along the agent’s own path one has to compare values: V*(s) minus Q*(s, a) at each step. Going left gives up 1 at the start, and nothing after. The sum is the regret for every policy, a fact known as the performance difference lemma.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: when the world changes
  (function change() {
    const s = new Scene('#s-change', { height: 470 }), Q = D.change;
    const A = F.axes({ x: 80, y: 110, w: 560, h: 270, xr: [0, 200], yr: [0, 50], xt: [0, 50, 100, 150, 200], yt: [0, 10, 20, 30, 40, 50], xlab: 'pulls', ylab: 'cumulative dynamic regret', ylabDx: 48 });
    const pts = c => [[0, 0], ...c.map((v, i) => [i + 1, v])];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      A.draw(ctx);
      [['arm 1 wins 0.8, arm 2 wins 0.2', 80], ['arm 1 wins 0.2, arm 2 wins 0.8', 360]].forEach(([w, x], i) => { panel(ctx, x + 2, 56, 276, 34, { color: K.act, fill: K.act, fillAlpha: i ? 0.18 : 0.06, radius: 5 }); tx(ctx, w, x + 140, 73, { size: 14, color: C.WHITE }); });
      seg(ctx, 360, 110, 360, 380, C.GREY_C, { dash: [5, 5], width: 1.3 });
      F.polyline(ctx, A, pts(Q.all.curve), K.adv, { width: 3 });
      mono(ctx, num(Q.all.dyn, 1), 648, A.Y(Q.all.dyn), { align: 'left', color: K.adv });
      fade(ctx, G(p, 2), () => { F.polyline(ctx, A, pts(Q.forget.curve), K.pol, { width: 3 }); mono(ctx, num(Q.forget.dyn, 1), 648, A.Y(Q.forget.dyn), { align: 'left', color: K.pol }); });
      fade(ctx, G(p, 3), () => { F.polyline(ctx, A, pts(Q.told.curve), C.GREY_A, { width: 2.4, dash: [7, 5] }); mono(ctx, num(Q.told.dyn, 1), 648, A.Y(Q.told.dyn), { align: 'left', color: C.GREY_A }); });
      const lab = [['keeps all data', K.adv, 0], [`forgets: factor ${Q.best} per pull`, K.pol, 2], ['told of the swap, restarts', C.GREY_A, 3]];
      lab.forEach(([w, col, st], i) => fade(ctx, G(p, st), () => { seg(ctx, 700, 130 + 26 * i, 722, 130 + 26 * i, col, { width: 3, dash: st === 3 ? [7, 5] : null }); tx(ctx, w, 730, 130 + 26 * i, { align: 'left', size: 14 }); }));
      fade(ctx, only(p, [1]), () => F.facts(ctx, 700, 210, 244, [['best single arm earns', '100', K.rew], ['this agent earns', num(160 - Q.all.dyn, 1), K.rew], ['moving best earns', '160', K.rew], ['static regret', num(Q.all.stat, 1), K.adv], ['dynamic regret', num(Q.all.dyn, 1), K.adv]], { lh: 27, size: 13.5 }));
      fade(ctx, only(p, [4]), () => { panel(ctx, 700, 226, 244, 116, { color: C.GREY_D }); tx(ctx, 'variation budget (7.9)', 822, 252, { size: 14.5, color: C.WHITE }); mono(ctx, '|0.2 − 0.8| + |0.8 − 0.2|', 822, 288, { size: 13.5 }); mono(ctx, '= 1.2', 822, 316, { size: 15, color: K.hi }); });
    }, { st: 0 });
    s.step('Two arms trade places after 100 pulls. Thompson sampling, which weighs all data equally, had almost settled on arm 1: its regret was 2.6 at the swap. Then a hundred good results stand against every new bad one, and it changes its mind slowly. Mean of 4,000 runs.');
    s.step(`Against which policy should we measure? Any single arm earns 100 over the two halves, and this agent earns more. Its regret against the best **fixed** arm is ${num(Q.all.stat, 1)}, a negative number. Against the best arm **of the moment**, equation (7.7), it is ${num(Q.all.dyn, 1)}. That is the **dynamic regret**.`, t => go(t, L, 1));
    s.step(`If old results fade by a factor ${Q.best} per pull, the agent adapts within a few dozen pulls and ends at ${num(Q.forget.dyn, 1)}. The price shows on the left: before the swap it does worse, since it keeps doubting what it knows. The factor is the best of nine that we tried for this very swap.`, t => go(t, L, 2));
    s.step(`An agent that is told about the swap and starts afresh pays ${num(Q.told.dyn, 1)}. The rest is the price of having to notice.`, t => go(t, L, 3));
    s.step('Guarantees on dynamic regret need a limit on how much the world may change. The **variation budget** adds up the sizes of all changes, here one swap of two success rates. A world that may change completely at every step teaches nothing.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: planning over beliefs
  (function plan() {
    const s = new Scene('#s-plan', { width: 660, height: 440, code: { title: 'Planning over beliefs, (7.14) to (7.16)', lang: 'py',
      lines: [['1', 'def V(b, h):'], ['2', '    if h == 0: return 0'], ['3', '    return max(Q(b, a, h) for a in arms)'], ['4', 'def Q(b, a, h):'], ['5', '    p = (w[a] + 1) / (w[a] + l[a] + 2)'], ['6', '    win = 1 + V(b + win on a, h - 1)'], ['7', '    lose = V(b + loss on a, h - 1)'], ['8', '    return p * win + (1 - p) * lose']],
      vars: { b: K.state, w: K.state, l: K.state, Q: K.val, V: K.val, a: K.act, p: K.rew } } });
    const R = D.plan.rows, A = D.plan.after;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      [['arm 1', '3 wins, 2 losses', '4/7 = 0.571', 60, 2], ['arm 2', 'never pulled', '1/2 = 0.500', 360, 3]].forEach(([a, w, m, x, st]) => {
        const on = k === st || (k === 1 && st === 2) || (k === 4 && st === 3);
        panel(ctx, x, 26, 240, 88, { color: on ? K.hi : C.GREY_C, width: on ? 2.6 : 1.4 });
        tx(ctx, a, x + 120, 46, { size: 16, color: K.act, bold: true });
        tx(ctx, w, x + 120, 70, { size: 14.5, color: K.state });
        mono(ctx, 'mean ' + m, x + 120, 95, { size: 14, color: K.rew });
      });
      fade(ctx, only(p, [0]), () => {
        tx(ctx, 'The belief is these four counts.', 330, 190, { size: 17, color: C.WHITE });
        tx(ctx, 'A pull does two things: it pays, and it changes the belief.', 330, 226, { size: 16 });
        tx(ctx, 'How many pulls are left decides how much the second is worth.', 330, 260, { size: 16 });
      });
      fade(ctx, only(p, [1]), () => { tx(ctx, '1 pull left', 330, 166, { size: 16, color: C.WHITE }); hbars(ctx, 70, 214, 340, 1, [['Q arm 1', R[0][1], K.val, num(R[0][1], 3)], ['Q arm 2', R[0][2], K.val, num(R[0][2], 3)]], { lh: 44 }); });
      fade(ctx, only(p, [2, 3]), () => {
        const one = k === 2, y0 = 262, V1 = one ? A.w1 : A.w2, V0 = one ? A.l1 : A.l2, pr = one ? '4/7' : '1/2', pq = one ? '3/7' : '1/2';
        tx(ctx, '5 pulls left', 330, 150, { size: 16, color: C.WHITE });
        node(ctx, 110, y0, 'b', { r: 24 });
        link(ctx, 110, y0, 330, 208, { r1: 24, r2: 62, color: K.act });
        link(ctx, 110, y0, 330, 318, { r1: 24, r2: 62, color: K.act });
        mono(ctx, pr, 196, 214, { color: K.rew }); mono(ctx, pq, 196, 312, { color: K.rew });
        [[one ? '4 wins, 2 losses' : '1 win, 0 losses', 208, V1, '1 + '], [one ? '3 wins, 3 losses' : '0 wins, 1 loss', 318, V0, '']].forEach(([w, y, v, plus]) => {
          panel(ctx, 262, y - 19, 142, 38, { color: K.state, radius: 6 }); tx(ctx, w, 333, y, { size: 14, color: C.WHITE });
          mono(ctx, `${plus}${num(v, 3)}`, 430, y, { align: 'left', size: 15, color: K.val });
        });
        tx(ctx, 'pays + V with 4 left', 476, 262, { size: 13.5 });
        mono(ctx, `Q(b, arm ${one ? 1 : 2}) = ${num(one ? R[4][1] : R[4][2], 3)}`, 330, 384, { size: 18, color: K.val });
      });
      fade(ctx, only(p, [4]), () => {
        tx(ctx, 'Q(arm 2) − Q(arm 1), by number of pulls left', 330, 150, { size: 15.5, color: C.WHITE });
        F.bars(ctx, { x: 80, y: 184, w: 500, h: 190, vals: R.map(r => r[2] - r[1]), labels: R.map(r => String(r[0])), colors: R.map(r => (r[2] - r[1] > 1e-6 ? K.act : C.GREY_B)), range: [-0.1, 0.08], fmt: v => (Math.abs(v) < 5e-4 ? '0' : num(v, 3)), labelFont: 'mono' });
        tx(ctx, 'pulls left', 330, 412, { size: 13.5 });
      });
      fade(ctx, only(p, [5]), () => {
        tx(ctx, 'beliefs that can occur, two arms', 330, 160, { size: 16, color: C.WHITE });
        [['10 pulls', '1,001'], ['100 pulls', '4,598,126'], ['1,000 pulls', '42,084,793,751']].forEach(([a, b], i) => { tx(ctx, a, 300, 204 + 34 * i, { size: 15, align: 'right' }); mono(ctx, b, 330, 204 + 34 * i, { size: 16, align: 'left', color: K.state }); });
        tx(ctx, 'ten arms, 100 pulls', 300, 330, { size: 15, align: 'right' }); mono(ctx, '3 · 10^{22}', 330, 330, { size: 16, align: 'left', color: K.bad });
      });
    }, { st: 0 });
    s.step('Arm 1 has won 3 of 5. Arm 2 is untouched. With a uniform prior the chance of a win is (wins + 1)/(pulls + 2), and the counts of both arms are the state of an ordinary MDP. The code is its Bellman equation.', { hl: ['5'], tok: ['w', 'l', 'p', 'b'] });
    s.step('With **one pull left** nothing learned can be used any more. The value of a pull is its chance to win, and arm 1 is better: 0.571 against 0.500.', { hl: ['2', '3'], tok: ['V', 'Q'], watch: { h: 1 }, trace: 'V = max(0.571, 0.500)' }, t => go(t, L, 1));
    s.step('With **five pulls left**, take arm 1. Either result leads to a belief with four pulls left, whose value was computed one layer earlier.', { hl: ['5', '6', '7', '8'], tok: ['p', 'Q', 'V'], watch: { a: 1, h: 5 }, trace: '4/7 · (1 + 2.524) + 3/7 · 2.258 = 2.982' }, t => go(t, L, 2));
    s.step('Now take arm 2. A win here makes it the favourite, with mean 2/3, and the value jumps to 2.750. A loss costs little, because arm 1 is still there. The total is larger: 3.018.', { hl: ['5', '6', '7', '8'], tok: ['p', 'Q', 'V'], watch: { a: 2, h: 5 }, trace: '1/2 · (1 + 2.750) + 1/2 · 2.286 = 3.018' }, t => go(t, L, 3));
    s.step('So the optimal policy pulls the arm with the **lower** mean. In this belief the two arms tie at three pulls left, and from four on the untried arm wins (we checked up to 25). Nobody added a bonus for exploring. It follows from counting what the information is worth later.', { hl: ['3'], tok: ['Q'], watch: { h: '1 to 8' }, trace: 'h = 5: 3.018 − 2.982 = 0.036' }, t => go(t, L, 4));
    s.step('The price is the number of beliefs, of order h^{2n} for h pulls and n arms. Two arms and a hundred pulls take a fraction of a second. Ten arms are out of reach, and so every other method in this section is a cheaper substitute.', { hl: ['1'], tok: ['b'], watch: {}, trace: 'C(h + 2n, 2n) beliefs' }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: Gittins index
  (function gittins() {
    const s = new Scene('#s-gittins', { height: 470 }), T = D.gittins.table, line = D.gittins.line;
    const A = F.axes({ x: 86, y: 96, w: 360, h: 250, xr: [0.5, 0.85], yr: [0, 1.2], xt: [0.5, 0.6, 0.7, 0.8], yt: [0, 0.4, 0.8, 1.2], xlab: 'steady pay per pull', ylab: 'worth of the right to play', ylabDx: 50, fx: v => v.toFixed(1), fy: v => v.toFixed(1) });
    const pos = line.map(([x, y]) => [x, Math.max(0, y)]), c = 58, X0 = 560, Y0 = 96;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      A.draw(ctx);
      F.polyline(ctx, A, pos, K.val, { width: 3 });
      tx(ctx, 'an untried arm, γ = 0.9', 266, 66, { size: 15, color: C.WHITE });
      fade(ctx, G(p, 1), () => { dot(ctx, A.X(0.7029), A.Y(0), K.hi, 7); seg(ctx, A.X(0.7029), A.Y(0) - 10, A.X(0.7029), A.Y(0.5), K.hi, { dash: [4, 4], width: 1.5 }); mono(ctx, 'index 0.703', A.X(0.7029), A.Y(0.56), { color: K.hi, size: 15 }); });
      fade(ctx, W(p, 0), () => { tx(ctx, 'high pay: refuse the arm', 395, 306, { size: 13.5 }); });
      fade(ctx, G(p, 2), () => {
        tx(ctx, 'index of an arm after some wins and losses', X0 + 3 * c, 40, { size: 15, color: C.WHITE });
        for (let w = 0; w < 6; w++) for (let l = 0; l < 6; l++) {
          const x = X0 + l * c, y = Y0 + w * 44, v = T[w][l], on = k === 3 && ((w === 3 && l === 2) || (w === 0 && l === 0));
          rect(ctx, x + 1, y + 1, c - 2, 42, K.val, 0.05 + 0.6 * (v - 0.2) / 0.75);
          if (on) { ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 3; ctx.strokeRect(x + 1, y + 1, c - 2, 42); ctx.restore(); }
          mono(ctx, v.toFixed(3), x + c / 2, y + 22, { size: 13.5, color: C.WHITE });
        }
        for (let i = 0; i < 6; i++) { mono(ctx, String(i), X0 + (i + 0.5) * c, Y0 - 13, { size: 13, color: C.GREY_B }); mono(ctx, String(i), X0 - 14, Y0 + i * 44 + 22, { size: 13, color: C.GREY_B }); }
        tx(ctx, 'losses', X0 + 3 * c, Y0 - 32, { size: 13 });
        ctx.save(); ctx.translate(X0 - 36, Y0 + 132); ctx.rotate(-Math.PI / 2); tx(ctx, 'wins', 0, 0, { size: 13 }); ctx.restore();
      });
      fade(ctx, only(p, [3]), () => { mono(ctx, 'untried: 0.703   3 wins, 2 losses: 0.658', X0 + 3 * c, 384, { size: 14, color: K.hi }); });
      fade(ctx, only(p, [4]), () => { mono(ctx, 'planning over both arms   6.09498', 480, 420, { size: 15, color: K.val }); mono(ctx, 'always the larger index   6.09498', 480, 446, { size: 15, color: K.hi }); });
    }, { st: 0 });
    s.step('With discounting and an endless horizon there is a shortcut. Take one arm alone and offer a **steady pay** as the alternative. At every pull one may stop playing and take the pay for ever. The curve is the worth of the right to play, beyond taking the pay at once. Good pay makes the arm uninteresting.');
    s.step('The **Gittins index** is the pay at which the arm stops being worth a try. For an untried arm with γ = 0.9 it is 0.703, far above its mean of 0.5. The difference is what the chance to learn is worth.', t => go(t, L, 1));
    s.step('Each arm needs one small table, with a row for each number of wins and a column for each number of losses. The other arms do not enter. More data at the same mean lowers the index towards the mean: compare 0/0, 1/1 and 5/5 along the diagonal.', t => go(t, L, 2));
    s.step('To act, look up both arms and pull the larger index. The untried arm, 0.703, beats three wins and two losses, 0.658, although its mean is lower: 0.500 against 0.571. Scene 5 said the same for four or more pulls.', t => go(t, L, 3));
    s.step('This rule is optimal, by a theorem of Gittins, when arms are independent, only the pulled arm changes and rewards are discounted geometrically. We checked it on two arms: planning over both beliefs and following the index give the same expected discounted wins. The theorem does not cover contexts or a fixed horizon.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: Thompson sampling
  (function thompson() {
    const s = new Scene('#s-thompson', { height: 480 }), T = D.thompson;
    const A = F.axes({ x: 80, y: 60, w: 560, h: 300, xr: [0, 1], yr: [0, 8], xt: [0, 0.2, 0.4, 0.6, 0.8, 1], yt: [0, 2, 4, 6, 8], xlab: 'success rate', ylab: 'posterior density', ylabDx: 42, fx: v => (v === 0 || v === 1 ? String(v) : v.toFixed(1)) });
    const curve = (a, b, u) => a.map((v, i) => [i / 100, lerp(v, b[i], u)]);
    const col = [K.act, K.state];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), u = G(p, 5);
      A.draw(ctx);
      [0, 1].forEach(a => F.polyline(ctx, A, curve(T.pdf[a], T.pdf10[a], u), col[a], { width: 3 }));
      seg(ctx, 664, 76, 686, 76, col[0], { width: 3 }); tx(ctx, k < 5 ? 'arm 1: 2 wins, 1 loss' : 'arm 1: 20 wins, 10 losses', 694, 76, { size: 14, align: 'left' });
      seg(ctx, 664, 102, 686, 102, col[1], { width: 3 }); tx(ctx, k < 5 ? 'arm 2: 4 wins, 5 losses' : 'arm 2: 40 wins, 50 losses', 694, 102, { size: 14, align: 'left' });
      fade(ctx, only(p, [1]), () => T.draws[0].forEach((v, a) => { seg(ctx, A.X(v), A.Y(0), A.X(v), A.Y(4.4 - 0.9 * a), col[a], { dash: [5, 4], width: 2 }); dot(ctx, A.X(v), A.Y(0), col[a], 7); mono(ctx, v.toFixed(3), A.X(v) + (a ? -30 : 30), A.Y(4.7 - 0.9 * a), { color: col[a] }); }));
      fade(ctx, only(p, [1, 2]), () => {
        tx(ctx, 'draws', 742, 144, { size: 14, color: C.WHITE }); tx(ctx, 'pulled', 872, 144, { size: 14, color: C.WHITE });
        T.draws.slice(0, k === 1 ? 1 : 8).forEach(([a, b], i) => { mono(ctx, a.toFixed(3), 706, 172 + 25 * i, { color: col[0], size: 14 }); mono(ctx, b.toFixed(3), 778, 172 + 25 * i, { color: col[1], size: 14 }); mono(ctx, a > b ? 'arm 1' : 'arm 2', 872, 172 + 25 * i, { color: a > b ? col[0] : col[1], size: 14 }); });
      });
      fade(ctx, only(p, [3]), () => {
        tx(ctx, 'arm 1 is the better one', 800, 162, { size: 14.5, color: C.WHITE }); mono(ctx, `with probability ${T.p.toFixed(3)}`, 800, 188, { color: K.hi, size: 15 });
        tx(ctx, 'arm 1 is pulled', 800, 236, { size: 14.5, color: C.WHITE }); mono(ctx, `${T.share.toFixed(3)} of 1,000 times`, 800, 262, { color: K.hi, size: 15 });
      });
      fade(ctx, only(p, [4]), () => { tx(ctx, 'chance to pull arm 2', 800, 162, { size: 14.5, color: C.WHITE }); [['Thompson', num(1 - T.p, 2)], ['optimal, 1 left', '0'], ['optimal, 5 left', '0'], ['optimal, 10 left', '0']].forEach(([a, b], i) => { tx(ctx, a, 820, 196 + 27 * i, { align: 'right', size: 14 }); mono(ctx, b, 850, 196 + 27 * i, { align: 'left', color: K.hi, size: 15 }); }); });
      fade(ctx, only(p, [5]), () => { tx(ctx, 'arm 1 is the better one', 800, 162, { size: 14.5, color: C.WHITE }); mono(ctx, `with probability ${T.more.toFixed(3)}`, 800, 188, { color: K.hi, size: 15 }); });
      tx(ctx, ['What the agent believes about each arm.', 'Draw one value from each curve, then act as if the draws were true.', 'The second-best guess wins the draw now and then.', 'Probability matching: pulled as often as it is best.', 'Matching is a rule of thumb, and it is not the optimum.', 'More data, narrower curves, fewer detours.'][k], 480, 440, { size: 15.5, color: K.hi });
    }, { st: 0 });
    s.step('Two posteriors after a few pulls, Beta(3, 2) and Beta(5, 6). Arm 1 looks better, with mean 0.60 against 0.45. But its curve is wide, and there is much overlap.');
    s.step('**Thompson sampling** draws one success rate from each curve and pulls the arm with the larger draw. The first pair is 0.522 and 0.412, so it pulls arm 1. That is all of equation (7.21).', t => go(t, L, 1));
    s.step('Eight pairs of draws. In the fifth, arm 2 comes out ahead and gets a pull. The wider the curves, the more often that happens. The exploring comes from the uncertainty itself, and no rate has to be set.', t => go(t, L, 2));
    s.step(`An arm is pulled exactly as often as it is the best one under the posterior, equation (7.20). Integrating the two curves gives ${T.p.toFixed(3)} for arm 1, and in 1,000 choices it was pulled ${T.share.toFixed(3)} of the time. Hence the older name, **probability matching**.`, t => go(t, L, 3));
    s.step('Is matching the right amount of exploring? With these counts the optimal plan pulls arm 1 for certain, with 1, 5 or 10 pulls left. Thompson sampling gives arm 2 a chance of 0.28, and it would do so on the very last pull too. It never looks at the horizon.', t => go(t, L, 4));
    s.step(`With ten times the data and the same proportions, the curves separate and arm 1 is better with probability ${T.more.toFixed(3)}. The detours die out as fast as the doubt does.`, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 8: UCB
  (function ucb() {
    const s = new Scene('#s-ucb', { width: 660, height: 440, code: { title: 'UCB1: greedy on the upper end, (7.23), (7.26)', lang: 'py',
      lines: [['1', 'pull every arm once'], ['2', 'for t in ...:'], ['3', '    mean = wins / N'], ['4', '    width = sqrt(2 * log(t) / N)'], ['5', '    a = argmax(mean + width)'], ['6', '    r = pull(a)'], ['7', '    wins[a] += r;  N[a] += 1']],
      vars: { a: K.act, r: K.rew, mean: K.val, width: K.hi, N: K.state, wins: K.rew } } });
    const U = D.ucb, A = F.axes({ x: 70, y: 40, w: 420, h: 300, xr: [0, 3], yr: [0, 2], xt: [], yt: [0, 0.5, 1, 1.5, 2], ylab: 'success rate and its upper end', ylabDx: 46, fy: v => v.toFixed(1) });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), late = k >= 3, u = clamp(p.st - 2);
      if (k < 4) { A.draw(ctx); seg(ctx, 70, A.Y(1), 490, A.Y(1), C.GREY_C, { dash: [4, 5], width: 1.2 }); }
      if (k < 4) [0, 1, 2].forEach(i => {
        const m = i === 2 ? lerp(U.mean[2], 0.25, u) : U.mean[i], w = lerp(U.width[i], U.width2[i], u), x = A.X(i + 0.5), best = k === 1 || k === 2 ? 2 : k === 3 ? 1 : -1, n = late && i === 2 ? 4 : U.n[i];
        fade(ctx, G(p, 1), () => { rect(ctx, x - 24, A.Y(m + w), 48, A.Y(m) - A.Y(m + w), K.hi, 0.2); seg(ctx, x - 24, A.Y(m + w), x + 24, A.Y(m + w), i === best ? K.hi : C.GREY_B, { width: i === best ? 4 : 2 }); mono(ctx, num(late ? U.next[i] : U.mean[i] + U.width[i]), x, A.Y(m + w) - 13, { color: i === best ? K.hi : C.GREY_A, size: 14 }); });
        seg(ctx, x - 24, A.Y(m), x + 24, A.Y(m), K.val, { width: 4 });
        mono(ctx, num(late && i === 2 ? 0.25 : U.mean[i]), x, A.Y(m) + 15, { color: K.val, size: 14 });
        tx(ctx, `arm ${i + 1}`, x, 362, { size: 15, color: i === best ? K.hi : K.act });
        mono(ctx, `N = ${n}`, x, 384, { size: 13.5, color: K.state });
      });
      fade(ctx, only(p, [4]), () => {
        tx(ctx, 'chance that the true rate is above the upper end', 330, 72, { size: 15, color: C.WHITE });
        mono(ctx, 'width = sqrt(2 log t / N)', 250, 128, { size: 15, color: K.hi }); mono(ctx, 'at most t^{−4}', 470, 128, { size: 15, align: 'left' });
        mono(ctx, 'width = c / sqrt(N)', 250, 186, { size: 15, color: K.hi }); mono(ctx, 'at most exp(−2c^{2})', 470, 186, { size: 15, align: 'left' });
        tx(ctx, 'For c = 0.707 this limit is 0.37, at the first pull and at the millionth.', 330, 248, { size: 15 });
        tx(ctx, 'With log t the limit falls as time goes on.', 330, 278, { size: 15 });
      });
      fade(ctx, only(p, [5]), () => {
        tx(ctx, 'arm 1 wins 0.6, arm 2 wins 0.5, constant c = 0.707', 330, 72, { size: 15, color: C.WHITE });
        mono(ctx, 'arm 1 loses its first 3 pulls: chance 0.4^{3} = 0.064', 330, 128, { size: 14.5 });
        mono(ctx, 'its upper end: 0 + 0.707 / sqrt(3) = 0.408', 330, 168, { size: 14.5, color: K.hi });
        mono(ctx, 'arm 2: mean near 0.5, upper end above it', 330, 208, { size: 14.5, color: K.val });
        tx(ctx, 'If arm 2 stays above 0.408, arm 1 is never pulled again.', 330, 262, { size: 15, color: K.bad });
      });
    }, { st: 0 });
    s.step('Three arms after 19 pulls. Arm 1 has the best observed mean, 0.60. Arm 3 has won one of three. Greedy would settle on arm 1 now.', { hl: ['3'], tok: ['mean', 'wins', 'N'] });
    s.step('Add to each mean a **width** that says how wrong it may be. Hoeffding’s inequality gives one: a mean of N results lies more than u below the truth with chance at most exp(−2Nu²). The fewer pulls, the wider.', { hl: ['3', '4'], tok: ['mean', 'width', 'N'], watch: { t: 19 }, trace: 'arm 3: sqrt(2 · log 19 / 3) = 1.40' }, t => go(t, L, 1));
    s.step('Pull the arm whose **upper end** is highest: arm 3, at 1.73. Either it is good, and we gain, or it is not, and its upper end comes down. This is optimism in the face of uncertainty. (An upper end above 1 is no use as a statement about a success rate, but the order still counts.)', { hl: ['5'], tok: ['a', 'mean', 'width'], watch: { t: 19, a: 3 }, trace: '1.37, 1.49, 1.73' }, t => go(t, L, 2));
    s.step('Arm 3 loses. Its mean falls to 0.25 and its width shrinks. The widths of the others grow a little, because t is now 20. The highest upper end belongs to arm 2, which is next.', { hl: ['6', '7', '3', '4', '5'], tok: ['r', 'wins', 'N', 'a'], watch: { t: 20, a: 2 }, trace: '1.37, 1.50, 1.47' }, t => go(t, L, 3));
    s.step('Why log t? The survey’s (7.26) has a constant c. That is a confidence bound at one fixed level, and its limit on the chance to fail never gets smaller. UCB1 sets u so that the chance is t^{−4}, which gives the log. The failures then add up to a finite number.', { hl: ['4'], tok: ['width', 'N'], watch: {}, trace: 'exp(−2N · 2 log(t)/N) = 1 / t**4' }, t => go(t, L, 4));
    s.step('What a constant width can do: after a bad start the better arm’s upper end drops below the other arm’s mean and stays there, since its width changes only when it is pulled. Then the regret grows in a straight line. The table after the next figure shows what it costs.', { hl: ['4', '5'], tok: ['width', 'a'], watch: {}, trace: '0.408 < 0.5' }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: how regret grows
  (function growth() {
    const s = new Scene('#s-growth', { height: 470 }), E = D.exact, T = [25, 50, 100, 200];
    const A = F.axes({ x: 80, y: 50, w: 540, h: 320, xr: [0, 200], yr: [0, 16], xt: T, yt: [0, 4, 8, 12, 16], xlab: 'horizon T', ylab: 'expected cumulative regret', ylabDx: 44 });
    const N = D.curves;
    const line = (ctx, id, q, color) => { F.polyline(ctx, A, [[0, 0], ...N.T.map((t, i) => [t, N[id][q][i]])], color, { width: 2.8 }); T.forEach(t => dot(ctx, A.X(t), A.Y(N[id][q][N.T.indexOf(t)]), color, 4.5)); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), Th = E['thompson 1'], Gr = E['greedy 0'], U = E['ucb 1.414'];
      A.draw(ctx);
      fade(ctx, Math.max(only(p, [0, 1, 2, 3]), 0.3), () => { line(ctx, 'thompson', 'fixed', K.pol); line(ctx, 'thompson', 'worst', K.adv); });
      fade(ctx, only(p, [4]), () => line(ctx, 'greedy', 'worst', K.bad));
      fade(ctx, only(p, [5]), () => line(ctx, 'ucb1', 'fixed', C.GREY_A));
      const row = (y, a, col) => { seg(ctx, 650, y, 672, y, col, { width: 3 }); tx(ctx, a, 680, y, { align: 'left', size: 14 }); };
      row(70, 'Thompson, world (0.7, 0.3)', K.pol); row(96, 'Thompson, worst world for each T', K.adv);
      fade(ctx, only(p, [4]), () => row(122, 'greedy, worst world for each T', K.bad));
      fade(ctx, only(p, [5]), () => row(122, 'UCB1, world (0.7, 0.3)', C.GREY_A));
      const tab = (title, v, how, col) => {
        tx(ctx, title, 796, 168, { size: 14.5, color: C.WHITE });
        T.forEach((t, i) => { mono(ctx, `T = ${t}`, 720, 200 + 30 * i, { size: 14, align: 'right' }); mono(ctx, num(v[i]), 794, 200 + 30 * i, { size: 14, align: 'right', color: col }); if (i) mono(ctx, how(v[i], v[i - 1]), 822, 200 + 30 * i, { size: 14, align: 'left', color: K.hi }); });
      };
      fade(ctx, only(p, [1]), () => tab('each doubling adds', Th.fixed, (a, b) => '+ ' + num(a - b), K.pol));
      fade(ctx, only(p, [2]), () => tab('each doubling multiplies by', Th.worst, (a, b) => '× ' + num(a / b), K.adv));
      fade(ctx, only(p, [3]), () => { tx(ctx, 'worst world for each T', 796, 168, { size: 14.5, color: C.WHITE }); T.forEach((t, i) => { const w = Th.where[i]; mono(ctx, `T = ${t}`, 720, 200 + 30 * i, { size: 14, align: 'right' }); mono(ctx, `(${num(w[0])}, ${num(w[1])}) gap ${Math.abs(w[0] - w[1]).toFixed(2)}`, 736, 200 + 30 * i, { size: 14, align: 'left', color: K.adv }); }); });
      fade(ctx, only(p, [4]), () => tab('each doubling multiplies by', Gr.worst, (a, b) => '× ' + num(a / b), K.bad));
      fade(ctx, only(p, [5]), () => tab('each doubling adds', U.fixed, (a, b) => '+ ' + num(a - b), C.GREY_A));
      tx(ctx, ['Same policy, two questions, two rates.', 'One fixed world: like log T.', 'The worst world for every horizon: like √T.', 'The world that hurts most moves closer to a tie.', 'A straight line: doubling T doubles the regret.', 'What a short plot cannot show.'][k], 480, 446, { size: 15.5, color: K.hi });
    }, { st: 0 });
    s.step('Exact regret of Thompson sampling for horizons up to 200. Teal: in one fixed world. Pink: for each horizon, the world that is worst for it. The survey says that theory asks how fast regret grows with T. The answer depends on which of these is meant.');
    s.step('In the **fixed** world each doubling of T adds about the same amount, 0.66, 0.58, 0.53. That is logarithmic growth. A well-behaved learner checks the worse arm now and then for ever, and ever more rarely.', t => go(t, L, 1));
    s.step('In the **worst** world each doubling multiplies the regret by 1.34, 1.38, 1.40, closing in on √2 = 1.41. That is growth like √T, the rate of the minimax bounds on p. 174, which the survey quotes as the best possible.', t => go(t, L, 2));
    s.step('There is no contradiction, because the worst world changes with T. Its gap shrinks, from 0.46 at T = 25 to 0.14 at T = 200, and stays just too small to be recognised in time. A gap of order 1/√T, paid for a good share of T pulls, gives √T.', t => go(t, L, 3));
    s.step('Greedy in its worst world: factors of 1.91, 1.96, 1.98. With a fixed chance it locks onto the wrong arm and pays the gap at every pull after that. This is **linear** regret, and the mark of an algorithm that stops exploring.', t => go(t, L, 4));
    s.step('UCB1 has a proven logarithmic bound in every fixed world. Up to T = 200 one would not guess it: its doublings add 1.75, then 2.53, then 3.31. After 200 pulls the width of the worse arm is still 0.64, more than the gap of 0.4. A claim about rates needs a horizon long enough to see them.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 10: the deep sea
  function seaGrid(ctx, x, y, c, N, o = {}) {
    for (let r = 0; r < N; r++) for (let j = 0; j <= r; j++) {
      const v = o.v ? o.v[r][j] : 0;
      if (o.v) rect(ctx, x + j * c + 1, y + r * c + 1, c - 2, c - 2, o.color, 0.04 + 0.86 * Math.sqrt(v / 64));
      ctx.save(); ctx.strokeStyle = r === j ? C.GREY_B : C.GREY_D; ctx.lineWidth = 1; ctx.strokeRect(x + j * c + 1, y + r * c + 1, c - 2, c - 2); ctx.restore();
      if (o.v && (r === j)) mono(ctx, v >= 10 ? v.toFixed(0) : v.toFixed(1), x + (j + 0.5) * c, y + (r + 0.5) * c, { size: 13.5, color: C.WHITE });
    }
    F.dot(ctx, x + (N + 0.5) * c, y + (N + 0.45) * c, K.rew, 8);
  }
  (function sea() {
    const s = new Scene('#s-sea', { height: 480 }), S = D.sea, c = 44, X = [60, 500], Y = 56, N = 8;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), B = S['bonus on the choice'], R = S['bonus in the reward'];
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        seaGrid(ctx, X[0], Y, c, N, k >= 2 && k < 4 ? { v: B.visits, color: K.state } : {});
        if (k < 2) for (let i = 0; i < N; i++) vec(ctx, X[0] + (i + 0.5) * c, Y + (i + 0.5) * c, X[0] + (i + 1.5) * c - (i === 7 ? 6 : 10), Y + (i + 1.5) * c - (i === 7 ? 8 : 10), K.act, { width: 2.4 });
        tx(ctx, 'prize', X[0] + 8.5 * c, Y + 8.45 * c + 19, { size: 13.5, color: K.rew });
        tx(ctx, k < 2 ? 'eight rows; start at the top' : 'bonus on the choice, (7.29)', X[0] + 4.4 * c, 32, { size: 15, color: C.WHITE });
      });
      fade(ctx, only(p, [0]), () => { F.wrap(ctx, 'Each step sinks one row and drifts left or right. One of two buttons means right, and in every cell a coin has decided which. A step to the right costs 0.01/8. The last step pays 1 if all eight went right.', 520, 130, 390, { size: 15.5 }); });
      fade(ctx, only(p, [1]), () => { mono(ctx, 'chance per dive  2^{−8} = 1/256', 710, 160, { size: 16, color: K.act }); tx(ctx, 'random buttons need 256 dives on average', 710, 200, { size: 15.5 }); tx(ctx, 'with 20 rows: about a million', 710, 232, { size: 15.5 }); });
      fade(ctx, only(p, [2]), () => { F.wrap(ctx, 'Number of visits in the first 64 dives, mean of 100 runs. On the edge of the triangle:', 560, 130, 350, { size: 15.5 }); mono(ctx, '64  33  17  9.0  4.7  2.5  1.4  0.6', 735, 206, { size: 15, color: K.state }); tx(ctx, 'half of the divers lost at every row', 735, 240, { size: 15, color: K.hi }); });
      fade(ctx, only(p, [3]), () => { seaGrid(ctx, X[1], Y, c, N, { v: R.visits, color: K.pol }); tx(ctx, 'prize', X[1] + 8.5 * c, Y + 8.45 * c + 19, { size: 13.5, color: K.rew }); tx(ctx, 'bonus in the reward', X[1] + 4.4 * c, 32, { size: 15, color: C.WHITE }); });
      fade(ctx, only(p, [4]), () => {
        tx(ctx, 'mean number of dives until the prize is found, 40 runs', 480, 60, { size: 16.5, color: C.WHITE });
        ['4 rows', '6 rows', '8 rows', '10 rows', '12 rows'].forEach((w, i) => tx(ctx, w, 420 + 112 * i, 112, { size: 14.5 }));
        [['random buttons', 'epsilon-greedy', K.act], ['bonus on the choice', 'bonus on the choice', K.state], ['posterior sampling', 'posterior sampling', K.model], ['bonus in the reward', 'bonus in the reward', K.pol]].forEach(([w, id, col], r) => {
          tx(ctx, w, 330, 160 + 56 * r, { size: 15.5, align: 'right', color: col });
          for (let i = 0; i < 5; i++) mono(ctx, String(Math.round(S[id].mean[i])).replace(/(\d)(?=\d{3}$)/, '$1,'), 420 + 112 * i, 160 + 56 * r, { size: 16, color: C.WHITE });
        });
        tx(ctx, 'the first two double with every row, the last two do not', 480, 412, { size: 15.5, color: K.hi });
      });
    }, { st: 0 });
    s.step('Exploring an MDP takes more than exploring each state. This is the **deep sea**. The prize lies at the bottom right, and one wrong button anywhere makes it unreachable. Until it is found, all rewards point the other way, because steps to the right cost a little.');
    s.step('Random buttons reach the prize with chance 2^{−8} per dive. ϵ-greedy does no better: until the prize is found, all it can learn is that going right costs money. Of twelve values of ϵ from 0.001 to 1, the one that needed the fewest dives was 1, which is random play.', t => go(t, L, 1));
    s.step('Now give the agent a model of what it has seen, let it plan, and add the bandit bonus c·√(log t / N(s, a)) when it chooses. In each cell this tries both buttons equally often. So of all divers who reach the edge cell of a row, half turn off there. The bonus works perfectly in each cell, and the last cell sees 0.6 visits in 64 dives.', t => go(t, L, 2));
    s.step('The same bonus, added to the **reward before planning**. A cell that was seldom visited now makes the whole way to it attractive. The divers keep to the edge: 64, 52, 49, … and 42 of 64 reach the last row. What changed is that the uncertainty of later states is carried back by the Bellman equation.', t => go(t, L, 3));
    s.step('The dials of all methods were tuned on other runs, with twelve values for ϵ and eight for each of the others. With the bonus on the choice the number of dives still doubles with every row, and it saves about a third against random play. With the bonus in the reward, 12 rows take 50 dives. Posterior sampling, the next scene, is in between.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: posterior sampling RL
  (function psrl() {
    const s = new Scene('#s-psrl', { width: 660, height: 440, code: { title: 'Algorithm 21: posterior sampling RL', lang: 'py',
      lines: [['1', 'posterior = prior over models'], ['2', 'for k = 1..K:'], ['3', '    M = sample(posterior)'], ['4', '    pi = solve(M)'], ['5', '    tau = run(pi, H steps)'], ['6', '    H_k1 = H_k + tau'], ['7', '    posterior = update(posterior, tau)']],
      vars: { M: K.model, pi: K.pol, tau: K.act, posterior: K.state } } });
    const P = D.psrl, c = 62, X = 34, Y = 44, N = 5;
    const at = (r, j) => [X + (j + 0.5) * c, Y + (r + 0.5) * c];
    const path = (ctx, w, col, o = {}) => { for (let r = 0; r < N - 1; r++) { const [a, b] = at(r, w[r]), [d, e] = at(r + 1, w[r + 1]); vec(ctx, a + (o.dx || 0), b, d + (o.dx || 0), e - 6, col, { width: 3, dash: o.dash }); } };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), E = k < 4 ? P.first : k === 4 ? P.second : P.last, known = k < 3 ? P.first.known : k === 3 ? P.second.known : k === 4 ? P.second.known : P.last.known;
      for (let r = 0; r < N; r++) for (let j = 0; j <= r; j++) {
        const x = X + j * c, y = Y + r * c;
        ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.strokeRect(x + 2, y + 2, c - 4, c - 4); ctx.restore();
        [0, 1].forEach(a => { const on = known[r][j][a]; rect(ctx, x + 8 + a * (c / 2 - 6), y + c - 15, c / 2 - 12, 8, on ? K.state : C.GREY_D, on ? 0.9 : 0.8); });
      }
      const [gx, gy] = [X + 5.4 * c, Y + 5.3 * c];
      dot(ctx, gx, gy, K.rew, 8); tx(ctx, 'prize', gx, gy + 20, { size: 13.5, color: K.rew });
      fade(ctx, only(p, [1, 2, 4, 5]), () => path(ctx, E.want, K.model, { dash: [6, 5], dx: -7 }));
      fade(ctx, only(p, [2, 3, 4, 5]), () => path(ctx, E.went, K.act, { dx: 7 }));
      fade(ctx, only(p, [5]), () => { const [a, b] = at(4, 4); vec(ctx, a + 7, b, gx - 8, gy - 8, K.act, { width: 3 }); });
      const x = 400;
      tx(ctx, k === 0 ? 'before the first dive' : k < 4 ? 'dive 1' : k === 4 ? 'dive 2' : `dive ${P.episodes}`, x + 116, 50, { size: 17, color: C.WHITE });
      seg(ctx, x, 86, x + 24, 86, K.model, { width: 3, dash: [6, 5] }); tx(ctx, 'plan in the sampled model', x + 32, 86, { size: 14, align: 'left' });
      seg(ctx, x, 112, x + 24, 112, K.act, { width: 3 }); tx(ctx, 'what happened', x + 32, 112, { size: 14, align: 'left' });
      rect(ctx, x, 134, 24, 8, K.state, 0.9); tx(ctx, 'button tried before', x + 32, 138, { size: 14, align: 'left' });
      rect(ctx, x, 160, 24, 8, C.GREY_D, 0.8); tx(ctx, 'button never tried', x + 32, 164, { size: 14, align: 'left' });
      if (k >= 1) F.facts(ctx, x, 200, 236, [['value in the sample', num(E.value, 3), K.model], ['reward collected', k === 1 ? '?' : num(E.total, 3), K.rew], ['buttons known', String(known.flat(2).reduce((a, b) => a + b, 0)) + ' of 30', K.state]], { lh: 30, size: 14 });
    }, { st: 0 });
    s.step('The deep sea with five rows. For every cell and button the agent holds a belief about where the button leads and what it pays. At the start all 30 buttons are unknown.', { hl: ['1'], tok: ['posterior'] });
    s.step('Dive 1. Draw **one complete world** from the belief: a guess for every button. In that world compute the best policy. The dashed line is where the policy thinks it will go.', { hl: ['3', '4'], tok: ['M', 'pi'], watch: { k: 1 }, trace: '' }, t => go(t, L, 1));
    s.step('Then follow this one policy for the whole dive. The real buttons do something else, and the diver ends far to the left. With a new draw at every step the plan could change from row to row. One draw per dive keeps it on a course.', { hl: ['5'], tok: ['tau', 'pi'], watch: { k: 1 } }, t => go(t, L, 2));
    s.step('Five buttons are now known, one in each row. The model learned from every step, although the reward was only a small cost.', { hl: ['6', '7'], tok: ['tau', 'posterior'], watch: { k: 1 } }, t => go(t, L, 3));
    s.step('Dive 2, a new draw. This one plans to stay at the left edge, and the buttons take it far to the right. It misses the prize by the last step. Wrong plans are informative here, since a button never tried before is tried along the way.', { hl: ['3', '4', '5'], tok: ['M', 'pi', 'tau'], watch: { k: 2 } }, t => go(t, L, 4));
    s.step(`Dive ${P.episodes} of this run takes the prize. Most buttons on the way are known, and the draw happened to promise something at the end. This run (seed 0) is slower than most: over 200 seeds the median is ${P.median} dives.`, { hl: ['3', '4', '5'], tok: ['M', 'pi', 'tau'], watch: { k: P.episodes } }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 12: the distributional Bellman equation
  (function coin() {
    const s = new Scene('#s-coin', { height: 480 }), T = D.coin.dist;
    const A = F.axes({ x: 80, y: 60, w: 500, h: 320, xr: [0, 2], yr: [0, 1], xt: [0, 0.5, 1, 1.5, 2], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'return z', ylab: 'chance that the return is at most z', ylabDx: 52, fy: v => v.toFixed(2) });
    const steps = [0, 0, 1, 2, 5, 5];                       // number of backups shown at each step of the scene
    const stair = n => { const m = 2 ** n, h = 2 / m, out = []; for (let i = 0; i < m; i++) { out.push([i * h, i / m], [i * h, (i + 1) / m]); } out.push([2, 1]); return out; };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), n = steps[k], pts = stair(n);
      if (k >= 1) {                                          // area between the two curves
        ctx.save(); ctx.globalAlpha *= 0.28; ctx.fillStyle = K.adv; ctx.beginPath(); ctx.moveTo(A.X(0), A.Y(0));
        pts.forEach(([x, y]) => ctx.lineTo(A.X(x), A.Y(y))); ctx.lineTo(A.X(0), A.Y(0)); ctx.fill(); ctx.restore();
      }
      A.draw(ctx);
      F.polyline(ctx, A, [[0, 0], [2, 1]], K.rew, { width: 3 });
      if (k >= 1) F.polyline(ctx, A, pts, K.val, { width: 2.6 });
      seg(ctx, 610, 74, 634, 74, K.rew, { width: 3 }); tx(ctx, 'exact: uniform on [0, 2]', 642, 74, { size: 14, align: 'left' });
      if (k >= 1) { seg(ctx, 610, 100, 634, 100, K.val, { width: 3 }); tx(ctx, `after ${n} backup${n === 1 ? '' : 's'}`, 642, 100, { size: 14, align: 'left' }); }
      if (k === 0) { F.wrap(ctx, 'One state. Every step pays 0 or 1, by a fair coin, and γ = 1/2. The return is a number written in base 2 with random digits:', 614, 130, 320, { size: 15 }); mono(ctx, 'r_{0} + r_{1}/2 + r_{2}/4 + …', 770, 250, { size: 15, color: K.rew }); }
      if (k >= 1 && k < 5) F.facts(ctx, 614, 134, 320, [['atoms', String(T[n][1]), K.val], ['Wasserstein distance (area)', num(T[n][2], n > 2 ? 3 : 2), K.adv]], { lh: 32, size: 14.5 });
      if (k === 2 || k === 3) { mono(ctx, 'Z ← R + Z/2', 774, 250, { size: 17, color: C.WHITE }); F.wrap(ctx, k === 2 ? 'halve the old value 0, add 0 or 1, each with chance 1/2' : 'halve 0 and 1, add 0 or 1: the values 0, 0.5, 1, 1.5', 624, 286, 300, { size: 15 }); }
      fade(ctx, only(p, [5]), () => {
        const hx = [676, 760, 840, 914];
        ['backups', 'Wass.', 'Cramér', 'tot. var.'].forEach((w, i) => tx(ctx, w, hx[i], 146, { size: 13.5, color: C.WHITE }));
        T.slice(0, 6).forEach((r, i) => [String(r[0]), num(r[2], 3), num(r[3], 3), '1'].forEach((w, j) => mono(ctx, w, hx[j], 178 + 28 * i, { size: 14, color: j === 3 ? K.bad : j ? K.adv : C.GREY_A })));
      });
    }, { st: 0 });
    s.step('A value is the mean of the return. **Distributional RL** asks for the whole distribution. Here is a case where we know it: with these random binary digits the return is spread evenly over [0, 2]. The line shows the chance of a return up to z.');
    s.step('Start from a wrong guess: the return is 0 for certain. The guess is a staircase with a single step. The shaded area between the curves is the **Wasserstein distance** between the two distributions, and it is 1.', t => go(t, L, 1));
    s.step('One backup with the distributional Bellman equation. Shrink the old distribution by γ, shift it by the reward, and mix over what can happen. Two atoms now, at 0 and 1. The area is halved.', t => go(t, L, 2));
    s.step('Again: four atoms, area 0.25. The equation is the usual one with random variables in place of means, and “=” means equal in distribution.', t => go(t, L, 3));
    s.step('After five backups there are 32 atoms, and the area is 1/32. For a fixed policy and γ < 1 the backup is a contraction: it shrinks the largest Wasserstein distance over the states by a factor γ or better. So there is one fixed point, and iterating finds it.', t => go(t, L, 4));
    s.step('The metric matters. The **Cramér** distance squares the gap before adding up, and takes a root at the end. There the guaranteed factor is √γ = 0.71, and in this example it is 1/2. In **total variation** nothing happens: finitely many atoms and an even spread share no mass, so the distance stays 1 for ever.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 13: the categorical projection
  (function c51() {
    const s = new Scene('#s-c51', { width: 660, height: 440, code: { title: 'Categorical backup (C51) for the coin', lang: 'py',
      lines: [['1', 'z = [0, 0.5, 1, 1.5, 2];  p = current'], ['2', 'm = zeros(5)'], ['3', 'for r in (0, 1):                # prob. 1/2'], ['4', '    for j in atoms:'], ['5', '        y = r + γ * z[j]'], ['6', '        b = (y - z[0]) / 0.5;  l = floor(b)'], ['7', '        m[l]   += p[j]/2 * (l + 1 - b)'], ['8', '        m[l+1] += p[j]/2 * (b - l)']],
      vars: { p: K.val, m: K.val, y: K.rew, r: K.rew, b: K.hi, l: K.hi } } });
    const Q = D.c51.seq, x0 = 90, w = 480, X = z => x0 + z / 2 * w, unit = 260, yT = 170, yB = 392;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), old = Q[2], nw = Q[3];
      const axis = (y, lab) => { seg(ctx, x0 - 30, y, x0 + w + 30, y, C.GREY_C, { width: 1.4 }); [0, 0.5, 1, 1.5, 2].forEach(z => mono(ctx, String(z), X(z), y + 16, { size: 13, color: C.GREY_B })); tx(ctx, lab, x0 - 40, y - 100, { size: 14, align: 'left' }); };
      if (k < 5) {
        axis(yT, k === 0 ? 'p, after two backups' : 'targets y = r + z/2');
        if (k === 0) old.forEach((v, j) => { rect(ctx, X(j / 2) - 20, yT - v * unit, 40, v * unit, K.val); if (v) mono(ctx, num(v), X(j / 2), yT - v * unit - 12, { color: K.val }); });
        if (k >= 1) [0, 1].forEach(r => old.forEach((v, j) => { if (!v) return; const y = r + j / 4, hot = k === 2 && r === 0 && j === 1; rect(ctx, X(y) - 9, yT - v / 2 * unit, 18, v / 2 * unit, hot ? K.hi : K.rew); }));
        fade(ctx, only(p, [1]), () => { mono(ctx, 'each bar: mass 0.125', 330, 96, { size: 14, color: K.rew }); });
        fade(ctx, only(p, [2]), () => { mono(ctx, '0.25 lies half way', 330, 96, { size: 14, color: K.hi }); });
      }
      fade(ctx, only(p, [2]), () => { axis(yB, ''); [[0, 1], [0.5, 1]].forEach(([z]) => { vec(ctx, X(0.25), yT + 28, X(z), yB - 24, K.hi, { width: 2.4 }); }); mono(ctx, '1/2', X(0) - 2, 290, { color: K.hi }); mono(ctx, '1/2', X(0.5) + 12, 290, { color: K.hi }); });
      fade(ctx, only(p, [3, 4]), () => { axis(yB, 'p, after three backups'); nw.forEach((v, j) => { rect(ctx, X(j / 2) - 20, yB - v * unit, 40, v * unit, K.val); mono(ctx, num(v, v * 100 % 1 ? 4 : 2), X(j / 2), yB - v * unit - 12, { color: K.val, size: 13.5 }); }); });
      fade(ctx, only(p, [4]), () => mono(ctx, 'mean 0.875 = 0 + 0.125 + 0.25 + 0.375 + 0.125', 330, 234, { size: 14, color: K.hi }));
      fade(ctx, only(p, [5]), () => {
        tx(ctx, 'fixed point of the projected backup', 330, 50, { size: 16, color: C.WHITE });
        ['atoms', 'mean', 'variance'].forEach((h, i) => tx(ctx, h, 180 + 150 * i, 96, { size: 15 }));
        D.c51.fix.forEach((r, i) => [String(r[0]), num(r[1], 3), num(r[2], 4)].forEach((v, j) => mono(ctx, v, 180 + 150 * j, 136 + 38 * i, { size: 16, color: j === 2 ? K.bad : K.val })));
        ['exact', '1.000', '0.3333'].forEach((v, j) => mono(ctx, v, 180 + 150 * j, 136 + 38 * 4 + 10, { size: 16, color: K.rew }));
        tx(ctx, 'extra variance: spacing squared, divided by 6', 330, 362, { size: 15, color: K.hi });
      });
    }, { st: 0 });
    s.step('The number of atoms doubles at each backup, so practical methods keep a fixed budget. **C51** fixes the places of the atoms and learns their probabilities. Here are five atoms for the coin after two backups.', { hl: ['1', '2'], tok: ['p', 'm'] });
    s.step('Third backup. Halving the four occupied values and adding 0 or 1 gives eight targets with mass 0.125 each. Half of them fall between the atoms.', { hl: ['3', '4', '5'], tok: ['r', 'y'], watch: {}, trace: 'y = r + z/2: 0, 0.25, 0.5, …, 1.75' }, t => go(t, L, 1));
    s.step('The **projection** splits each target between its two neighbours, in proportion to closeness. The target 0.25 lies half way between 0 and 0.5, so each of them gets half of its mass.', { hl: ['6', '7', '8'], tok: ['b', 'l', 'm'], watch: { y: 0.25, b: 0.5, l: 0 }, trace: 'm[0] += 0.0625,  m[1] += 0.0625' }, t => go(t, L, 2));
    s.step('Adding everything up gives the new probabilities on the same five atoms. Some mass has reached the atom at 2, although the exact three-step return is never above 1.75. Splitting blurs.', { hl: ['7', '8'], tok: ['m', 'p'], watch: {}, trace: 'm[4] = 0.0625, half of the target 1.75' }, t => go(t, L, 3));
    s.step('But the split keeps the balance point of every target, so the **mean** is exactly right: 0.875, the same as three steps of ordinary value iteration. This holds as long as no target falls outside the range of the atoms.', { hl: ['7', '8'], tok: ['m'], watch: {}, trace: '1 − (1/2)**3 = 0.875' }, t => go(t, L, 4));
    s.step('Iterated to the end, the mean is right for any number of atoms and the variance is too large, by the spacing squared over 6 in this example. With 51 atoms the error is 0.0003. The projected backup is again a contraction, in the Cramér distance.', { hl: ['1'], tok: ['p'], watch: {}, trace: '1/3 + 0.5**2 / 6 = 0.375' }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 14: quantile regression
  (function quant() {
    const s = new Scene('#s-quant', { width: 660, height: 430, code: { title: 'Quantile regression, one target at a time', lang: 'py',
      lines: [['1', 'q = zeros(N);  tau = (arange(N) + 0.5) / N'], ['2', 'for y in targets:          # y = r + γ z′'], ['3', '    below = (y < q)'], ['4', '    q += lr * (tau - below)'], ['5', 'value = mean(q)']],
      vars: { q: K.val, tau: K.hi, y: K.rew, below: K.adv, value: K.val } } });
    const H = [...D.roads.hand, [-4, 5, 5, 5]], X = v => 60 + (v + 5) / 11 * 560, tgt = [null, 5, 5, -4, null, null];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), i = Math.min(3, Math.floor(p.st)), u = p.st - i, fin = Math.min(k, 4);
      const at = j => (p.st >= 4 ? H[4][j] : lerp(H[i][j], H[i + 1][j], u));
      tx(ctx, 'returns of the bridge: 5 with chance 0.8, −4 with chance 0.2', 330, 34, { size: 15, color: K.rew });
      [[-4, 0.2], [5, 0.8]].forEach(([v, q]) => { rect(ctx, X(v) - 12, 132 - q * 76, 24, q * 76, K.rew); });
      seg(ctx, 40, 132, 630, 132, C.GREY_C, { width: 1.3 });
      [-4, -2, 0, 2, 4].forEach(v => mono(ctx, num(v, 0), X(v), 148, { size: 13, color: C.GREY_B }));
      if (tgt[k] !== null) { const y = tgt[k]; panel(ctx, X(y) - 19, 122 - (y > 0 ? 71 : 25), 38, y > 0 ? 80 : 34, { color: K.hi, width: 2.4, radius: 4 }); }
      ['1/8', '3/8', '5/8', '7/8'].forEach((w, j) => {
        const y = 192 + 44 * j;
        seg(ctx, 60, y, 620, y, C.GREY_D, { width: 1 });
        mono(ctx, w, 34, y, { size: 14, color: K.hi });
        dot(ctx, X(at(j)), y, K.val, 8);
        mono(ctx, num(H[fin][j], fin === 0 || fin === 4 ? 0 : 3), X(H[fin][j]) + (H[fin][j] > 4 ? -26 : 34), y - 14, { size: 13.5, color: K.val });
      });
      tx(ctx, 'level', 34, 168, { size: 13 });
      tx(ctx, ['Four numbers to learn, all starting at 0', 'target 5: above all four, so each moves up by its level', 'target 5 again', 'target −4: below all four, so each moves down by 1 − level', 'where they settle: 40 runs of 20,000 targets', 'the average of the four is not the mean'][k], 330, 380, { size: 15.5, color: C.WHITE });
      if (k === 5) mono(ctx, '(−4 + 5 + 5 + 5)/4 = 2.75      true mean 3.2', 330, 410, { size: 15, color: K.bad });
    }, { st: 0 });
    s.step('The other budget: fix the **probabilities** and learn the places. Four numbers aim at the levels 1/8, 3/8, 5/8, 7/8 of the return distribution. The example is a bridge that usually pays 5 and sometimes costs 4.', { hl: ['1'], tok: ['q', 'tau'] });
    s.step('Targets arrive one at a time. The first is 5. A number that is below the target moves up, by its level. The one with the high level moves most. (Step size 1, to make it visible.)', { hl: ['3', '4'], tok: ['y', 'below', 'tau', 'q'], watch: { y: 5, below: 0 }, trace: 'q[3] = 0 + 7/8' }, t => go(t, L, 1));
    s.step('Another 5, and the same moves again. Only the side of the target matters and never the distance. The least level has made the least progress.', { hl: ['3', '4'], tok: ['y', 'below', 'q'], watch: { y: 5, below: 0 }, trace: 'q[3] = 7/8 + 7/8 = 1.75' }, t => go(t, L, 2));
    s.step('Now −4. A number above the target moves down by one minus its level. The lowest falls furthest. A number rests when up and down balance: the chance that the target is below it equals its level.', { hl: ['3', '4'], tok: ['y', 'below', 'q'], watch: { y: '−4', below: 1 }, trace: 'q[0] = 0.25 − 7/8 = −0.625' }, t => go(t, L, 3));
    s.step('With steps that shrink over time the four numbers settle at −4, 5, 5, 5. That is the best that four equal atoms can do in Wasserstein distance: a quarter of the mass at −4, where there should be a fifth.', { hl: ['4'], tok: ['q'], watch: {}, trace: '' }, t => go(t, L, 4));
    s.step('An agent that acts on the average of its quantiles now sees 2.75 where the mean is 3.2. Unlike C51’s split, this projection does not preserve the mean. With more quantiles the error shrinks on the whole, but with jumps, as the figure after the next scene shows.', { hl: ['5'], tok: ['value', 'q'], watch: { value: 2.75 }, trace: '' }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 15: what the distribution changes
  (function roads() {
    const s = new Scene('#s-roads', { height: 460 }), Q = D.roads;
    const X = v => 210 + (v + 7) / 14 * 500, unit = 120;
    const wide = [-6, -3, 0, 3, 6], tight = [-4, -2, 0, 2, 4];
    const V = [
      { b: [[-4, 0.2], [5, 0.8]], r: [[2, 0.5], [4, 0.5]], mb: 3.2, mr: 3 },
      { b: wide.map((z, i) => [z, Q['-6..6'][0][i]]), r: wide.map((z, i) => [z, Q['-6..6'][1][i]]), mb: 3.2, mr: 3 },
      { b: tight.map((z, i) => [z, Q['-4..4'][0][i]]), r: tight.map((z, i) => [z, Q['-4..4'][1][i]]), mb: 2.4, mr: 3 },
      { b: [[-4, 0.25], [5, 0.75]], r: [[2, 0.5], [4, 0.5]], mb: 2.75, mr: 3 },
      { b: [[-4, 0.2], [5, 0.8]], r: [[2, 0.5], [4, 0.5]], mb: 3.2, mr: 3 }];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), v = V[k], risk = k === 4;
      [['bridge', v.b, v.mb, 190], ['road', v.r, v.mr, 370]].forEach(([w, bars, m, y], i) => {
        const mine = risk ? i === 1 : (i === 0) === (v.mb > v.mr);
        panel(ctx, 24, y - 128, 912, 164, { color: mine ? K.act : C.GREY_D, width: mine ? 3 : 1.2 });
        tx(ctx, w, 96, y - 60, { size: 19, color: mine ? K.act : C.WHITE });
        if (mine) tx(ctx, risk ? 'cautious choice' : 'chosen', 96, y - 32, { size: 14.5, color: K.act });
        seg(ctx, 190, y, 730, y, C.GREY_C, { width: 1.3 });
        [-6, -4, -2, 0, 2, 4, 6].forEach(z => mono(ctx, num(z, 0), X(z), y + 24, { size: 13, color: C.GREY_B }));
        bars.forEach(([z, q]) => { if (q < 1e-9) return; rect(ctx, X(z) - 13, y - q * unit, 26, q * unit, K.rew); mono(ctx, num(q, Math.abs(q * 100 - Math.round(q * 100)) < 1e-6 ? (q * 10 % 1 > 1e-6 && q * 10 % 1 < 1 - 1e-6 ? 2 : 1) : 2), X(z), y - q * unit - 11, { size: 13.5, color: K.rew }); });
        if (!risk) { fade(ctx, 1, () => { ctx.fillStyle = K.val; ctx.beginPath(); ctx.moveTo(X(m), y + 2); ctx.lineTo(X(m) - 7, y + 14); ctx.lineTo(X(m) + 7, y + 14); ctx.fill(); }); tx(ctx, 'mean', 830, y - 78, { size: 14 }); mono(ctx, num(m, 2), 830, y - 48, { size: 20, color: K.val }); }
        else { tx(ctx, 'mean of the', 830, y - 94, { size: 14 }); tx(ctx, 'worst fifth', 830, y - 74, { size: 14 }); mono(ctx, i ? '2.00' : '−4.00', 830, y - 44, { size: 20, color: i ? K.val : K.bad }); }
      });
      tx(ctx, ['exact distributions', 'five atoms from −6 to 6', 'five atoms from −4 to 4', 'four quantiles', 'exact distributions, a different question'][k], 480, 34, { size: 16.5, color: C.WHITE });
    }, { st: 0 });
    s.step('Two ways to town. The bridge returns 5 or −4, the road 2 or 4. The bridge has the larger mean (green mark), 3.2 against 3.0. An agent that maximises expected return looks at nothing else, so with exact numbers the shapes change **nothing** about its choice.');
    s.step('C51 with atoms from −6 to 6. Every return is split between two atoms. The shapes are blurred, the means are untouched, and the choice is the same.', t => go(t, L, 1));
    s.step('The same method with atoms from −4 to 4. The return 5 lies outside the range and is clipped to 4. Now the bridge looks like 2.4 and the agent takes the road. The range of the atoms is an assumption about the returns.', t => go(t, L, 2));
    s.step('Four quantiles, from Scene 14: the bridge looks like 2.75, and again the agent takes the worse way. With 5 quantiles the estimate happens to be exact. In this step and the last one the distribution was approximated and the mean paid for it. Of all numbers of quantiles from 1 to 40, only 3, 4, 8 and 13 make the road look better, and at 9 and 18 the two tie.', t => go(t, L, 3));
    s.step('The distribution becomes useful when the question is a different one. A cautious agent may ask for the mean of the worst fifth of the returns: −4 for the bridge, 2 for the road. No table of means can answer that.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 16: four intrinsic rewards
  (function bonus() {
    const s = new Scene('#s-bonus', { height: 460 }), B = D.bonus;
    const ax = x => F.axes({ x, y: 70, w: 370, h: 280, xr: [0, 60], yr: [0, 2.4], xt: [0, 20, 40, 60], yt: [0, 0.5, 1, 1.5, 2], xlab: 'earlier visits to the cell', fy: v => v.toFixed(1) });
    const A = [ax(76), ax(556)], S = [['1/√N', 0, K.state, 1, 4], ['surprise', 1, K.bad, 1, 0], ['KL from the truth', 2, K.model, 1, 2], ['information gain × 50', 3, K.pol, 50, 3]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      ['ordinary cell: always the same picture', 'noisy screen: one of 8 pictures at random'].forEach((w, i) => tx(ctx, w, A[i].x + 185, 44, { size: 15.5, color: C.WHITE }));
      A.forEach((P, i) => {
        P.draw(ctx);
        const data = i ? B.tv : B.cell;
        S.forEach(([, j, col, mul, st]) => { const a = st === 0 ? 1 : G(p, st), now = (k <= 1 && j === 1) || (k === st) ? 1 : 0.35; fade(ctx, a * now, () => F.polyline(ctx, P, B.n.map((n, m) => [n, data[m][j] * mul]), col, { width: 3 })); });
        if (i) fade(ctx, only(p, [1]), () => { seg(ctx, P.x, P.Y(2.0794), P.x + P.w, P.Y(2.0794), K.hi, { dash: [6, 5], width: 1.6 }); mono(ctx, 'log 8 = 2.08', P.x + 290, P.Y(1.92), { size: 14, color: K.hi }); });
      });
      let x = 130;
      S.slice().sort((a, b) => a[4] - b[4]).forEach(([w, , col, , st]) => { fade(ctx, st === 0 ? 1 : G(p, st), () => { seg(ctx, x, 424, x + 22, 424, col, { width: 3 }); tx(ctx, w, x + 30, 424, { size: 14, align: 'left' }); }); x += w === 'information gain × 50' ? 220 : w === 'KL from the truth' ? 190 : 150; });
    }, { st: 0 });
    s.step('Without any reward from outside, pay the agent for learning. An agent predicts the picture in a cell from how often it saw each of 8 pictures there. **Surprise**, −log q, is large at first. In an ordinary cell the prediction improves and the reward fades.');
    s.step('At a screen that shows a random picture each time, there is nothing to learn beyond “all 8 are equally likely”. Surprise does not fade. It tends to log 8, the entropy of the screen. This is the **noisy TV problem**, equation (7.31).', t => go(t, L, 1));
    s.step('Subtract the entropy that cannot be removed, and what is left is the KL divergence between the true distribution and the prediction. It goes to 0 in both cells. (On the left there is no entropy to subtract, so it equals the surprise.) On the screen it even rises at first, because the uniform guess at the start happened to be right. But computing it takes the true distribution.', t => go(t, L, 2));
    s.step('**Information gain** compares the prediction before and after a visit, so it uses the agent’s own model only. It falls faster than the others: like 1/n² against 1/n for the KL on the screen. The curve is drawn 50 times too high to be visible.', t => go(t, L, 3));
    s.step('The count bonus 1/√N, where N includes the present visit, treats both cells the same way. Here it counts visits to the cell and does not ask what was seen, so this screen cannot fool it. For the same reason it goes on paying for the ordinary cell long after there is nothing left to learn there. If the picture were part of the counted state and always new, every look would count as a first visit.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 17: the same bonuses on a grid
  function house(ctx, x, y, c, o = {}) {
    const g = D.grid;
    g.map.forEach((row, i) => [...row].forEach((ch, j) => { if (ch === '#') rect(ctx, x + j * c + 1, y + i * c + 1, c - 2, c - 2, C.GREY_D, 1); }));
    g.cells.forEach(([i, j], n) => {
      const v = o.v ? o.v[n] : 0;
      if (o.v) rect(ctx, x + j * c + 1, y + i * c + 1, c - 2, c - 2, o.color, o.shade ? o.shade(v) : 0.05 + 0.85 * Math.min(1, Math.sqrt(v / o.max)));
      const red = n === g.screen && !o.plain;
      ctx.save(); ctx.strokeStyle = red ? K.bad : C.GREY_D; ctx.lineWidth = red ? 2.6 : 1; ctx.strokeRect(x + j * c + 2, y + i * c + 2, c - 4, c - 4); ctx.restore();
      if (o.text) mono(ctx, o.text(v, n), x + (j + 0.5) * c, y + (i + 0.5) * c, { size: o.size ?? 13, color: C.WHITE });
    });
  }
  (function grid() {
    const s = new Scene('#s-grid', { height: 500 }), g = D.grid, c = 46, X = [36, 556], Y = 70;
    const map = (ctx, i, title, v, max, color) => { tx(ctx, title, X[i] + 4 * c, 44, { size: 15.5, color: C.WHITE }); house(ctx, X[i], Y, c, { v, max, color, text: q => (q < 9.95 ? q.toFixed(1) : q.toFixed(0)) }); };
    const facts = (ctx, i, id) => F.facts(ctx, X[i] + 14, 330, 340, [['moves until all 36 cells were seen', num(g[id].full[0], 1), C.WHITE], ['share at the screen, moves 1 to 100', num(g[id].screen[0], 3), K.bad], ['share at the screen, moves 901 to 1,000', num(g[id].screen[9], 3), K.bad]], { lh: 27, size: 13.5 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1]), () => { map(ctx, 0, 'random walk, 1,000 moves', g.random.visits, 90, K.state); facts(ctx, 0, 'random'); });
      fade(ctx, only(p, [0]), () => { F.wrap(ctx, 'Two rooms joined by a door. The walk starts at the bottom left. The red cell is a screen with random pictures, all other cells always look the same. Numbers are visits in 1,000 moves, mean of 100 runs.', 520, 120, 390, { size: 15.5 }); });
      fade(ctx, only(p, [1]), () => { map(ctx, 1, 'count bonus, 1,000 moves', g.count.visits, 90, K.state); facts(ctx, 1, 'count'); });
      fade(ctx, only(p, [2]), () => { map(ctx, 0, 'surprise, first 200 moves', g.surprise.early, 18, K.state); map(ctx, 1, 'information gain, first 200 moves', g.gain.early, 18, K.state); });
      fade(ctx, only(p, [3]), () => { map(ctx, 0, 'surprise, 1,000 moves', g.surprise.visits, 90, K.state); map(ctx, 1, 'information gain, 1,000 moves', g.gain.visits, 90, K.state); facts(ctx, 0, 'surprise'); facts(ctx, 1, 'gain'); });
      tx(ctx, ['', 'colour: more visits, brighter (square-root scale)', 'early on the two bonuses behave much alike', 'later the surprise seeker moves in with the screen'][k], 480, 474, { size: 15, color: K.hi });
    }, { st: 0 });
    s.step(`Now let the agent walk, knowing the walls. A random walk lingers where it starts: 1,000 moves saw all cells in 87 of 100 runs, after a median of ${num(g.random.full[0], 1)} moves.`);
    s.step(`An agent that plans with the bonus 1/√N heads for the least-visited cells at every move. It has seen everything after ${num(g.count.full[0], 1)} moves in the median, close to the 35 moves that are the least possible, and then keeps its rounds even. The screen gets 2 to 3 percent of the moves, about one in 36, like any other cell.`, t => go(t, L, 1));
    s.step('Replace the count by the surprise that the agent’s own model expects. In the first 200 moves it looks like good exploration, because at first everything surprises, and the house is covered just as fast as with the other bonuses.', t => go(t, L, 2));
    s.step(`Later only the screen still surprises. In the last hundred moves the agent spends ${num(g.surprise.screen[9] * 100, 0)} percent of its time there, after 3 percent in the first hundred. The seeker of information gain has learned that the screen is random, and treats it like any other cell.`, t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 18: empowerment
  (function emp() {
    const s = new Scene('#s-emp', { height: 460 }), g = D.grid, E = D.emp, c = 62, X = 40, Y = 60;
    const reach = [[4, 0], [3, 0], [2, 0], [4, 1], [4, 2], [3, 1]];
    const A = F.axes({ x: 640, y: 90, w: 270, h: 220, xr: [0, 0.75], yr: [0, 2], xt: [0, 0.25, 0.5, 0.75], yt: [0, 0.5, 1, 1.5, 2], xlab: 'chance that a move goes wrong', ylab: 'bits', ylabDx: 40, fy: v => v.toFixed(1) });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      if (k === 0) {
        house(ctx, X, Y, c, { plain: true });
        reach.forEach(([i, j]) => { rect(ctx, X + j * c + 4, Y + i * c + 4, c - 8, c - 8, K.act, 0.35); });
        dot(ctx, X + 0.5 * c, Y + 4.5 * c, K.state, 10);
      } else house(ctx, X, Y, c, { v: E.two, plain: true, shade: v => 0.1 + 0.65 * (v - 2.5) / 0.85, color: K.act, text: v => v.toFixed(1), size: 14 });
      tx(ctx, k === 0 ? 'cells reachable with two moves from the corner' : 'empowerment for two moves, in bits', X + 4 * c, 34, { size: 15.5, color: C.WHITE });
      fade(ctx, only(p, [0]), () => { mono(ctx, '6 places', 750, 150, { size: 18, color: K.act }); mono(ctx, 'log_{2} 6 = 2.58 bits', 750, 190, { size: 18, color: K.hi }); });
      fade(ctx, only(p, [1]), () => { F.facts(ctx, 580, 110, 340, [['corner', num(E.two[g.start], 2), K.act], ['doorway', num(E.two[g.cells.findIndex(q => q[0] === 2 && q[1] === 3)], 2), K.act], ['largest', num(Math.max(...E.two), 2), K.act]], { lh: 34, size: 15 }); });
      fade(ctx, only(p, [2]), () => { tx(ctx, 'from the third row, sixth column', 750, 92, { size: 14 }); F.facts(ctx, 580, 116, 340, [['H(S), random picture included', num(E.HS, 2), K.state], ['H(S | A)', '3.00', K.bad], ['difference', '3.00', K.act]], { lh: 34, size: 14.5 }); tx(ctx, 'without the picture: 3.00 − 0 = 3.00', 750, 270, { size: 14.5 }); });
      fade(ctx, only(p, [3]), () => { A.draw(ctx); F.polyline(ctx, A, E.slip, K.act, { width: 3 }); });
      if (k === 2) { const [i, j] = [2, 5]; ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 3; ctx.strokeRect(X + j * c + 2, Y + i * c + 2, c - 4, c - 4); ctx.restore(); }
      tx(ctx, ['Every place is reached on purpose, so all choices count.', 'High where many places are in reach, low in corners.', 'Noise raises both terms and cancels.', 'One move, four free neighbours: from 2 bits to 0.'][k], 480, 430, { size: 15.5, color: K.hi });
    }, { st: 0 });
    s.step('Competence in place of knowledge: how much can I **decide** about what happens next? From the corner, two moves reach six different cells (a move against a wall means staying). The agent can bring about any one of six outcomes, which is log_{2} 6 = 2.58 bits. This is the **empowerment** of the corner.');
    s.step('The same for every cell. In a world without noise it is the logarithm of the number of places within reach. An agent that seeks empowerment keeps to open spots and avoids corners.', t => go(t, L, 1));
    s.step('Equation (7.33) writes it as H(S) − H(S | A). Put a random picture on every cell. It adds 3 bits to the entropy of what comes next, and 3 bits to what remains uncertain when the action is known. The difference is the same. A noisy screen gives no control, and earns nothing. (Actions here are uniform over the 16 pairs of moves.)', t => go(t, L, 2));
    s.step('When actions become unreliable the empowerment falls. If a move goes wrong with chance 0.75, each of the four neighbours is equally likely whatever one does, and nothing is left to decide. The curve is the **capacity** of the channel from action to outcome, the largest mutual information over all ways to choose actions.', t => go(t, L, 3));
    s.done();
  })();
})();
