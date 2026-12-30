/* Murphy RL overview, Chapter 4, Sections 4.1 to 4.3: the animated scenes. Numbers come from ch04a-data.js (checks/ch04a_checks.py).
 *
 * As on the earlier pages, every scene has one drawing layer whose only moving property is `st`, the step number, and each step
 * sends it to its own whole number. "Calls" are model calls: one next state obtained from a state and an action. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, G, W, tx, fade, seg, vec, dot, node, link, panel, lerp, clamp } = F;
  const D = window.CH04A;
  const near = p => Math.round(p.st);
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const at = (p, list) => {                                  // list[k] is the value at step k; linear in between
    const i = Math.min(list.length - 1, Math.floor(p.st)), j = Math.min(list.length - 1, i + 1);
    return lerp(list[i], list[j], p.st - Math.floor(p.st));
  };
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'mono', size: 14 }, o));
  const math = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const fx = (v, k = 3) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');
  const th = n => String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  const rect = (ctx, x, y, w, h, color, a = 0.78) => { ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore(); };
  // one line at the bottom of the stage, which belongs to the step
  const foot = (ctx, p, list, y, o = {}) => {
    const it = list[near(p)];
    if (it) fade(ctx, W(p, near(p)), () => tx(ctx, it[0], o.x ?? 480, y, { size: o.size ?? 16, color: it[1] || C.GREY_A }));
  };
  const box = (ctx, x, y, w, h, name, color, on) => panel(ctx, x, y, w, h, { color: on ? K.hi : color, title: name, titleColor: color, width: on ? 3 : 1.5, fill: color, fillAlpha: 0.08 });

  // ------------------------------------------------------------------ Scene 1: where the computing goes
  (function two() {
    const s = new Scene('#s-two', { height: 480 });
    const Z = D.two['21'], per = Z.per[7], sum = per.reduce((a, b) => a + b, 0), c = 17, X0 = 36, Y0 = 56, goal = [10, 10];
    const cell = (y, x) => [X0 + x * c, Y0 + y * c], agentX = [2, 2, 10, 2, 6, 10, 10], done = per.slice(0, 5).reduce((a, b) => a + b, 0);
    const A = F.axes({ x: 500, y: 90, w: 410, h: 260, xr: [0, 60], yr: [0, 80000], xt: [0, 10, 20, 30, 40, 50, 60], yt: [0, 20000, 40000, 60000, 80000], fy: th, xlab: 'episodes played', ylab: 'model calls in total', ylabDx: 62 });
    const ball = (ctx, ax, rad, a) => { for (let y = 0; y < 21; y++) for (let x = 0; x < 21; x++) if (Math.abs(y - 10) + Math.abs(x - ax) < rad) { const q = cell(y, x); rect(ctx, q[0] + 1, q[1] + 1, c - 2, c - 2, K.model, a); } };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      for (let y = 0; y < 21; y++) for (let x = 0; x < 21; x++) {
        const [a, b] = cell(y, x), d = Math.abs(y - 10) + Math.abs(x - 10);
        ctx.save(); ctx.strokeStyle = '#2a2f3a'; ctx.lineWidth = 1; ctx.strokeRect(a + 0.5, b + 0.5, c - 1, c - 1); ctx.restore();
        fade(ctx, only(p, [1, 2]), () => rect(ctx, a + 1, b + 1, c - 2, c - 2, K.val, 0.08 + 0.72 * 0.88 ** d));
      }
      fade(ctx, W(p, 3), () => ball(ctx, 2, 8, 0.6));
      fade(ctx, W(p, 4), () => ball(ctx, 6, 4, 0.6));
      const g = cell(...goal), ax = at(p, agentX);
      rect(ctx, g[0] + 1, g[1] + 1, c - 2, c - 2, K.rew, 1);
      fade(ctx, only(p, [2, 4, 5, 6]), () => seg(ctx, X0 + 2.5 * c, Y0 + 10.5 * c, X0 + (ax + 0.5) * c, Y0 + 10.5 * c, K.act, { width: 2.5 }));
      dot(ctx, X0 + (ax + 0.5) * c, Y0 + 10.5 * c, K.act, 7);
      if (k < 3 || k > 4) tx(ctx, 'agent', X0 + 2.5 * c, Y0 + 9.2 * c, { size: 14, color: K.act }); tx(ctx, 'goal', X0 + 11.9 * c, Y0 + 9.2 * c, { size: 14, color: K.rew });
      tx(ctx, '21 × 21 cells, moves U, D, L, R, no chance', X0 + 10.5 * c, 36, { size: 14 });
      fade(ctx, only(p, [0, 1, 2, 3, 4]), () => {
        const calls = [['0', '0'], [th(Z.back), '0'], [th(Z.back), '0'], [th(Z.back), th(per[0])], [th(Z.back), th(done)]][Math.min(4, k)];
        const row = (y, name, col, v, wait, on) => {
          panel(ctx, 460, y, 460, 124, { color: on ? K.hi : col, title: name, titleColor: col, fill: col, fillAlpha: 0.07, width: on ? 2.6 : 1.4 });
          tx(ctx, 'model calls so far', 480, y + 56, { size: 15, align: 'left' }); mono(ctx, v, 900, y + 56, { size: 18, align: 'right', color: C.WHITE });
          tx(ctx, 'calls while the agent waits to move', 480, y + 92, { size: 15, align: 'left' }); mono(ctx, wait, 900, y + 92, { size: 18, align: 'right', color: C.WHITE });
        };
        row(70, 'background planning: a table for all cells', K.val, calls[0], '0', k === 1 || k === 2);
        row(230, 'decision-time planning: search from here', K.model, calls[1], k === 3 ? th(per[0]) : k === 4 ? th(per[4]) : '0', k === 3 || k === 4);
      });
      fade(ctx, only(p, [5, 6]), () => {
        A.draw(ctx);
        F.polyline(ctx, A, [[0, Z.back], [60, Z.back]], K.val); F.polyline(ctx, A, [[0, 0], [60, 60 * sum]], K.model);
        F.polyline(ctx, A, [[0, Z.store], [60, Z.store]], K.val, { dash: [6, 4] }); tx(ctx, 'table, once', 850, A.Y(Z.back) + 18, { size: 14, color: K.val }); tx(ctx, 'table, answers stored', 900, A.Y(Z.store) - 14, { size: 14, color: K.val, align: 'right' }); tx(ctx, 'search at every move', 742, A.Y(64000), { size: 14, color: K.model, align: 'right' });
        fade(ctx, W(p, 5), () => { dot(ctx, A.X(Z.back / sum), A.Y(Z.back), K.hi, 6); });
        fade(ctx, W(p, 6), () => { F.polyline(ctx, A, [[0, 0], [80000 / Z.back, 80000]], K.bad); tx(ctx, 'new table for each episode', 540, 74, { size: 14, color: K.bad, align: 'left' }); });
      });
      foot(ctx, p, [['the model is known: one call gives the next cell for one cell and one move'], [`21 sweeps × 441 cells × 4 moves = ${th(Z.back)} calls, before the first move`, K.val], ['8 moves to the goal, each one read off the table', K.val], [`all cells nearer than 8 moves: ${per[0]} calls for the first move`, K.model], [`calls per move so far: ${per.slice(0, 5).join(', ')}`, K.model], [`every question paid: ${th(Z.back)} / ${th(sum)} = 30 episodes; answers of the table stored: 1.4`, K.hi], [`every question paid: at least ${th(Z.back)} calls an episode against about ${th(sum)}`, K.bad]], 448);
    }, { st: 0 });
    s.step('An agent, a goal, and a perfect model of the grid. Nothing has been computed yet. We count **model calls**: one call asks where one move leads from one cell. Every question is paid, also one that was asked before.');
    s.step(`**Background planning** computes first. Value iteration sweeps over all cells until no value changes. That takes 21 sweeps and ${th(Z.back)} calls. The brighter the cell, the higher its value. A planner that stores the answers would pay ${th(Z.store)}, one for each cell and move.`, t => go(t, L, 1));
    s.step('Now every move is a glance at the table. The agent walks to the goal without a single further call, and it could start from any other cell just as well.', t => go(t, L, 2, 1.6));
    s.step(`**Decision-time planning** keeps no table. Before the first move it searches outward from the agent until the goal appears. The purple cells are those it had to look at: ${per[0]} calls, and the agent waits for them.`, t => go(t, L, 3));
    s.step('After a move the search is thrown away and starts again from the new cell. Closer to the goal it is cheaper. After four moves the fifth search covers 25 cells and takes 100 calls.', t => go(t, L, 4, 1.2));
    s.step(`**When do the totals meet?** One episode by search costs ${th(sum)} calls. If every question is paid, they meet after 30 episodes with the same goal. If the table maker stores the answers, after 1.4. If the search stores them too, it asks ${per[0]} in all.`, t => go(t, L, 5));
    s.step(`**The goal moves after every episode.** If every question is paid, each table serves once, and the red line is steep: no other goal needs fewer sweeps than the centre. With stored answers one payment of ${th(Z.store)} calls serves all goals. For that the world has to be small enough to list.`, t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: Algorithm 12
  (function agent() {
    const s = new Scene('#s-agent', { width: 660, height: 450, code: { title: 'Algorithm 12, shortened', lang: 'py',
      lines: [['1', 'tau = rollout(s, π, T, M_env)'], ['2', 'D = D + tau'], ['3', 'M = update_model(M, tau)'], ['4', 'if replay:'], ['5', '  π, V = update(sample(D))'], ['6', 'if imagine:'], ['7', '  dream = rollout(sample_state(D), π, T, M)'], ['8', '  π, V = update(dream)']],
      vars: { tau: K.off, D: K.off, M: K.model, dream: K.model, π: K.pol, V: K.val, M_env: K.state } } });
    const B = { env: [30, 60, 190, 100], pol: [240, 60, 180, 100], D: [30, 270, 190, 100], M: [440, 270, 190, 100] };
    const R = D.agent.rows, names = ['real steps only', 'replay 4 stored steps', 'imagine 4 single steps', 'imagine 1 path of 4 steps', 'replay 2, imagine 2'];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2, 3, 4, 5]), () => {
        box(ctx, ...B.env, 'the world M_{env}', K.state, k === 1); box(ctx, ...B.pol, 'policy π, value V', K.pol, k === 3 || k === 4);
        box(ctx, ...B.D, 'data D', K.off, k === 1 || k === 3); box(ctx, ...B.M, 'model M', K.model, k === 2 || k === 4 || k === 5);
        const ar = (ks, x1, y1, x2, y2, col, lab, lx, ly, al = 'center') => { const on = ks.includes(k), c = on ? K.hi : col; vec(ctx, x1, y1, x2, y2, c, { width: on ? 3.6 : 1.8, head: 10 }); tx(ctx, lab, lx, ly, { size: 14, color: c, align: al }); };
        ar([1], 238, 96, 222, 96, K.act, 'act', 230, 46); ar([1], 125, 162, 125, 268, K.off, 'real steps', 116, 214, 'right');
        ar([2], 222, 330, 438, 330, K.model, 'model learning', 330, 350); ar([3], 200, 268, 268, 162, K.off, 'replay', 224, 208, 'right');
        ar([4], 470, 268, 392, 162, K.model, 'imagined steps', 452, 206, 'left');
        fade(ctx, W(p, 5), () => { vec(ctx, 600, 268, 600, 110, K.hi, { width: 3.6 }); vec(ctx, 600, 110, 424, 110, K.hi, { width: 3.6 }); tx(ctx, 'search for this state', 520, 94, { size: 14, color: K.hi }); });
        tx(ctx, k === 0 ? 'states, rewards' : 'one state after another', 125, 116, { size: 14 }); tx(ctx, 'table or network', 330, 116, { size: 14 });
        tx(ctx, 'all real steps so far', 125, 326, { size: 14 }); tx(ctx, 'p(s′, r | s, a), fitted to D', 535, 326, { size: 14 });
      });
      fade(ctx, W(p, 6), () => {
        const x0 = 230, w = 330, X = v => x0 + v / 0.3 * w;
        tx(ctx, 'value lost at the start after 3,000 real steps', 330, 42, { size: 16 });
        R.forEach((q, i) => {
          const y = 90 + 56 * i, col = [K.off, K.off, K.model, K.model, K.pol][i];
          tx(ctx, names[i], 218, y, { size: 14, align: 'right', color: col });
          rect(ctx, x0, y - 13, X(q[1]) - x0, 26, col, 0.7);
          if (q[2] > 0.001) seg(ctx, X(q[1] - q[2]), y, X(q[1] + q[2]), y, C.WHITE, { width: 2 });
          mono(ctx, fx(q[1]), X(q[1] + (q[2] > 0.001 ? q[2] : 0)) + 10, y, { align: 'left', size: 14, color: col });
        });
        seg(ctx, x0, 66, x0, 340, C.GREY_C, { width: 1.4 });
        seg(ctx, X(D.agent.V), 66, X(D.agent.V), 340, C.GREY_B, { dash: [5, 5], width: 1.4 });
        tx(ctx, `V* = ${fx(D.agent.V)}: nothing learned`, X(D.agent.V), 356, { size: 14, color: C.GREY_B, align: 'center' });
      });
      foot(ctx, p, [['three sources of learning: real steps, stored steps, imagined steps'], ['data come from the policy that is in force now', K.off], ['for a table: count how often each outcome occurred', K.model], ['no model needed: this is experience replay', K.off], ['the model proposes steps the agent did not take', K.model], ['decision-time planning: the model picks the action itself', K.hi], ['mean and standard error of 60 runs; world with 30 % random moves']], 410, { x: 330 });
    }, { st: 0 });
    s.step('The survey’s general agent for model-based RL. It keeps data, a model fitted to them, and a policy with a value function. Many methods are this one loop with different switches turned on.', { hl: [], tok: [], watch: {}, trace: '' });
    s.step('**Act.** Follow the current policy in the real world for T steps and store what happened. These real steps are the expensive part in most applications.', { hl: ['1', '2'], tok: ['tau', 'D', 'π'], watch: {}, trace: '' }, t => go(t, L, 1));
    s.step('**Learn the model** by maximum likelihood, which is Algorithm 14. For a table no gradient is needed. The best estimate of p(s′ | s, a) is the share of s′ among the observed outcomes.', { hl: ['3'], tok: ['M', 'tau'], watch: {}, trace: '' }, t => go(t, L, 2));
    s.step('**Switch 1: replay.** Update from stored real steps. They may come from old policies, so the learner must be off-policy. With this switch alone the model is not used at all.', { hl: ['4', '5'], tok: ['D', 'π', 'V'], watch: { replay: 'on', imagine: 'off' }, trace: '' }, t => go(t, L, 3));
    s.step('**Switch 2: imagination.** Start from a stored state and let the current policy walk through the model. This is background planning. Real steps and imagination together are Dyna.', { hl: ['6', '7', '8'], tok: ['dream', 'M', 'π', 'V', 'D'], watch: { replay: 'off', imagine: 'on' }, trace: '' }, t => go(t, L, 4));
    s.step('**The other use of the model.** For the current state only, search the model for a good action. The policy and the value function then serve as guides for the search. This is decision-time planning.', { hl: ['1'], tok: ['π'], watch: {}, trace: '' }, t => go(t, L, 5));
    s.step('**A test in a small maze.** Four extra updates per real step, from memory or from the model, cut the loss of 0.290, where nothing is learned, to between 0.046 and 0.086. We cannot rank the four: their order changed from one batch of seeds to the next, except that the mixture came first in both.', { hl: [], tok: [], watch: { seeds: 60 }, trace: '' }, t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: forward search
  (function tree() {
    const s = new Scene('#s-tree', { height: 480 });
    const T = D.tree, root = [52, 235], act = [[170, 130], [170, 340]], Ys = [[60, 130, 200], [270, 340, 410]], xs = 330, xl = 470;
    const P = [[0.7, 0.1, 0.2], [0.1, 0.85, 0.05]], nm = ['s_{1}', 's_{2}', 's_{3}'];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      act.forEach((a, i) => {
        const best = (k === 4 && i === 1) || (k === 5 && i === 0);
        link(ctx, ...root, ...a, { r1: 24, r2: 8, color: best ? K.hi : K.act, width: best ? 4 : 2 });
        tx(ctx, ['gamble', 'steady, costs 1'][i], [118, 80][i], [148, 348][i], { size: 14, color: K.act, align: i ? 'center' : 'right' });
        fade(ctx, G(p, 1), () => Ys[i].forEach((y, j) => {
          const on = k === 5 && i === 0 && j === 2;
          link(ctx, ...a, xs, y, { r1: 8, r2: 22, color: on ? K.hi : K.model, width: on ? 4 : 1.2 + 4 * P[i][j] });
          mono(ctx, String(P[i][j]), 236, a[1] + (y - a[1]) * 0.42 + [-15, -10, 17][j], { size: 14, color: K.model });
          fade(ctx, G(p, 2), () => [0, 1].forEach(b => [0, 1, 2].forEach(m => { const yy = y - 26 + 10.4 * (3 * b + m); seg(ctx, xs + 22, y, xl, yy, b ? '#5b6070' : K.act, { width: 1 }); dot(ctx, xl, yy, K.state, 2.6); })));
          node(ctx, xs, y, nm[j], { r: 21 });
          fade(ctx, G(p, 3), () => mono(ctx, `V = ${T.V1[j]}`, 520, y, { size: 16, color: on ? K.hi : K.val }));
        }));
        dot(ctx, ...a, K.act, 8);
      });
      node(ctx, ...root, nm[0], { r: 24 });
      const X = 600;
      fade(ctx, only(p, [0, 1, 2]), () => {
        F.facts(ctx, X, 70, 330, [['s_{1}', '0', K.rew], ['s_{2}', '4', K.rew], ['s_{3}', '10', K.rew], ['any “steady” move', '−1', K.rew]], { title: 'reward for a move made in', size: 16, lh: 32 });
      });
      fade(ctx, only(p, [1, 2]), () => F.facts(ctx, X, 270, 330, [['depth 1', '2 · 3 = 6', K.model], ['depth 2', k >= 2 ? '+ 6 · 6 = 36' : '', K.model], ['total', k >= 2 ? '42' : '6', C.WHITE]], { title: 'model calls', size: 16, lh: 32 }));
      fade(ctx, W(p, 3), () => {
        tx(ctx, 'V(s) = max_{a} R(s, a)', X + 165, 120, { size: 18, font: 'math', color: K.val });
        tx(ctx, 'one move left, nothing after it:', X + 165, 160, { size: 15 }); tx(ctx, 'the free move “gamble” is best everywhere', X + 165, 184, { size: 15 });
      });
      fade(ctx, W(p, 4), () => {
        tx(ctx, 'average over the next states', X + 165, 90, { size: 16, color: K.val });
        tx(ctx, 'gamble', X, 140, { size: 15, align: 'left', color: K.act }); mono(ctx, '0 + 0.1·4 + 0.2·10 = 2.4', X, 166, { align: 'left', size: 15 });
        tx(ctx, 'steady', X, 220, { size: 15, align: 'left', color: K.act }); mono(ctx, '−1 + 0.85·4 + 0.05·10 = 2.9', X, 246, { align: 'left', size: 15, color: K.hi });
      });
      fade(ctx, W(p, 5), () => {
        tx(ctx, 'the best single path', X + 165, 90, { size: 16, color: K.bad });
        tx(ctx, 'gamble, then s_{3}', X, 140, { size: 15, align: 'left', color: K.act }); mono(ctx, '0 + 10 = 10', X, 166, { align: 'left', size: 15, color: K.hi });
        tx(ctx, 'steady, then s_{3}', X, 220, { size: 15, align: 'left', color: K.act }); mono(ctx, '−1 + 10 = 9', X, 246, { align: 'left', size: 15 });
        tx(ctx, 'It happens once in five tries.', X, 300, { size: 15, align: 'left', color: K.bad });
      });
      foot(ctx, p, [['two actions at the root; which one is better over two moves?'], ['three next states for each action, line width = probability', K.model], ['every node branches six ways: 36 leaves', K.model], ['values at depth 1, from the leaves back', K.val], ['2.9 against 2.4: steady is right', K.hi], ['choosing by the best path picks the gamble, worth 2.4', K.bad]], 456);
    }, { st: 0 });
    s.step('A problem with three states and two actions, the size of Figure 4.1. The agent is in s_{1} and has two moves. The rewards are our own.');
    s.step('**Depth 1.** For each action, ask the model for every possible next state. That is six calls.', t => go(t, L, 1));
    s.step('**Depth 2.** From each of the six nodes do it again. Another 36 calls. Each further level multiplies the work by six.', t => go(t, L, 2));
    s.step('**Back from the leaves.** We put zero at the leaves, so the value of a depth-1 node is just the best reward there: 0, 4 or 10.', t => go(t, L, 3));
    s.step('**Up to the root.** Average over next states, because chance picks them. Then take the maximum over actions, because we pick those. The steady action wins with 2.9.', t => go(t, L, 4));
    s.step('**What goes wrong without the average.** The path with the highest score runs through the gamble and a lucky step to s_{3}. An agent that follows the best path takes the worse action. In a world without chance the two rules are the same.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: the horizon
  (function rhc() {
    const s = new Scene('#s-rhc', { height: 480 });
    const Z = D.rhc, c = 58, X0 = 190, Y0 = 62;
    const A = F.axes({ x: 90, y: 200, w: 470, h: 190, xr: [0.5, 14.5], yr: [0, 1.8], xt: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], yt: [0, 0.5, 1, 1.5], fy: v => v.toFixed(1), xlab: 'planning depth d', ylab: 'largest loss of value', ylabDx: 46 });
    const look = [null, ['zero', 1], ['zero', 4], ['zero', 5], ['zero', 12], ['random', 1], ['star', 1]], NM = { zero: 'nothing (zero)', random: 'V of the random policy', star: 'V*' }, CO = { zero: K.model, random: K.off, star: K.val };
    const pts = n => Z.leaf[n].map((q, i) => [i + 1, q[1]]);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), [n, d] = look[k] || [], pol = k ? Z.leaf[n][d - 1][0] : 'RRRRRRRRRR';
      tx(ctx, 'door: 1', X0 - 14, Y0 + 22, { size: 15, color: K.rew, align: 'right' }); tx(ctx, 'door: 4', X0 + 10 * c + 14, Y0 + 22, { size: 15, color: K.rew, align: 'left' });
      [...pol].forEach((a, i) => {
        const x = X0 + i * c, bad = a !== 'R';
        ctx.save(); ctx.strokeStyle = bad ? K.bad : C.GREY_C; ctx.lineWidth = bad ? 2 : 1.2; ctx.strokeRect(x + 2, Y0, c - 4, 44); ctx.restore();
        if (a === '=') tx(ctx, 'tie', x + c / 2, Y0 + 22, { size: 14, color: K.bad });
        else vec(ctx, x + (a === 'R' ? 14 : c - 14), Y0 + 22, x + (a === 'R' ? c - 14 : 14), Y0 + 22, bad ? K.bad : K.act, { width: 3 });
        tx(ctx, String(i + 1), x + c / 2, Y0 - 12, { size: 13, color: C.GREY_C });
        mono(ctx, fx(Z.V[i], 2), x + c / 2, Y0 + 62, { size: 14, color: K.val });
      });
      tx(ctx, 'V*', X0 - 14, Y0 + 62, { size: 15, color: K.val, align: 'right', font: 'math' });
      tx(ctx, k ? `the policy of depth ${d}, leaves: ${NM[n]}` : 'the optimal policy', 480, 26, { size: 15, color: k ? CO[n] : K.act });
      fade(ctx, G(p, 1), () => {
        A.draw(ctx);
        const upto = k < 4 ? look[Math.max(1, k)][1] : 14;
        F.polyline(ctx, A, pts('zero').slice(0, k <= 1 ? 1 : upto), K.model, { dots: true });
        if (k <= 1) dot(ctx, A.X(1), A.Y(pts('zero')[0][1]), K.model, 3.5);
        fade(ctx, G(p, 5), () => F.polyline(ctx, A, pts('random'), K.off, { dots: true, dash: [6, 4] }));
        fade(ctx, G(p, 6), () => F.polyline(ctx, A, pts('star'), K.val, { dots: true }));
        if (k) F.dot(ctx, A.X(d), A.Y(Z.leaf[n][d - 1][1]), K.hi, 8, { hollow: true, width: 3 });
        if (k) F.facts(ctx, 610, 196, 310, [['depth d', String(d), C.WHITE], ['largest loss', fx(Z.leaf[n][d - 1][1]), K.hi], ['mean loss, 10 cells', fx(Z.leaf[n][d - 1][2]), C.WHITE]], { title: 'computed exactly', size: 16, lh: 32 });
        F.legend(ctx, 612, 362, [{ label: 'leaves: zero', color: K.model }].concat(k >= 5 ? [{ label: 'leaves: V of the random policy', color: K.off, dash: [6, 4] }] : [], k >= 6 ? [{ label: 'leaves: V*', color: K.val }] : []), { vertical: true, size: 14, rowH: 22 });
      });
      foot(ctx, p, [['a move goes the wrong way with probability 0.1, and γ = 0.9'], ['only the two end cells see a door within one move', K.model], ['four cells in a row run to the small door', K.model], ['more depth, and a larger worst loss: cell 5 now walks left', K.bad], ['from depth 12 on the policy is optimal in every cell', K.act], ['one step of lookahead, as good as depth 7 with zero leaves', K.off], ['with the true value at the leaves one step is enough', K.val]], 462);
    }, { st: 0 });
    s.step('A corridor of ten cells. The left door pays 1, the right door 4, and either ends the episode. Going right is optimal in every cell, even next to the left door. V* is below each cell.');
    s.step('**Look one move ahead**, with zero at the leaves. Cells 2 to 9 see no reward at all. Both actions look the same to them, and we let them toss a coin. Red marks a cell that does not act optimally.', t => go(t, L, 1));
    s.step('**Depth 4.** The right side has woken up. On the left the near door is the only one in view, so four cells walk to the small prize. The largest loss is 1.099, in cell 4.', t => go(t, L, 2));
    s.step('**Depth 5 is worse than depth 4** for the worst cell. Cell 5 used to toss a coin and sometimes ended at the good door. Now it sees the small door, and not yet the large one, and is sure of the wrong answer. Its loss is 1.308. The coin matters here: if ties went left, depth 4 would be the worse one, with 1.626.', t => go(t, L, 3));
    s.step('**Depth 12.** From cell 1 the right door is ten moves away, plus something for slips. Now all cells go right and the loss is zero. The price is a deep search at every step.', t => go(t, L, 4));
    s.step('**Put a value at the leaves.** Take a poor one: the value of a policy that moves at random. It knows roughly where the money is. A single step of lookahead then does what took seven steps before.', t => go(t, L, 5));
    s.step('**Put the true value at the leaves**, which is V*. One step is enough, whatever the distance. The value function has done the long search beforehand. A terminal value replaces depth, as far as it is right.', t => go(t, L, 6));
    s.done();
  })();
  // ------------------------------------------------------------------ boards
  // A tic-tac-toe position; o.hi marks one square, o.dim fades the frame
  function board(ctx, str, cx, cy, size, o = {}) {
    const c = size / 3, x0 = cx - size / 2, y0 = cy - size / 2;
    if (o.hi != null) rect(ctx, x0 + (o.hi % 3) * c + 1, y0 + Math.floor(o.hi / 3) * c + 1, c - 2, c - 2, K.hi, 0.35);
    [1, 2].forEach(i => { seg(ctx, x0 + i * c, y0, x0 + i * c, y0 + size, C.GREY_C, { width: 1.2 }); seg(ctx, x0, y0 + i * c, x0 + size, y0 + i * c, C.GREY_C, { width: 1.2 }); });
    ctx.save(); ctx.strokeStyle = o.color || C.GREY_D; ctx.lineWidth = o.width ?? 1.4; ctx.strokeRect(x0, y0, size, size); ctx.restore();
    [...str].forEach((ch, i) => { if (ch !== '.') tx(ctx, ch, x0 + (i % 3 + 0.5) * c, y0 + (Math.floor(i / 3) + 0.5) * c + 0.5, { size: Math.max(13, c * 0.72), color: ch === 'X' ? K.state : K.act, bold: true }); });
  }
  const FORK = D.game.fork.root, MV = D.game.fork.moves;
  const after = i => FORK.slice(0, MV[i]) + 'O' + FORK.slice(MV[i] + 1);
  const oneOf = (v, k = 3) => (Number.isInteger(v) ? fx(v, 0) : fx(v, k));

  // ------------------------------------------------------------------ Scene 5: the four phases
  (function mcts() {
    const s = new Scene('#s-mcts', { width: 660, height: 500, code: { title: 'Algorithm 15 for a game of two players', lang: 'py',
      lines: [['1', 'for each simulation:'], ['2', '  s = root; path = []'], ['3', '  while s in tree:'], ['4', '    a = UCT(s); path += [(s, a)]; s = play(s, a)'], ['5', '  add s to the tree with N = 0, Q = 0'], ['6', '  u = result of random moves from s'], ['7', '  for (s, a) in reversed(path):'], ['8', '    u = -u; N[s,a] += 1'], ['9', '    Q[s,a] += (u - Q[s,a]) / N[s,a]']],
      vars: { s: K.state, a: K.act, N: C.WHITE, Q: K.val, u: K.rew } } });
    const Lg = D.trace.log, X = i => 58 + 109 * i, R0 = [330, 66], Yc = 208, Yg = 350, gx = X(2);
    const NQ = [null, Lg[6], Lg[6], Lg[6], Lg[6], Lg[7], Lg[9]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      board(ctx, FORK, ...R0, 84, { color: k === 0 ? K.hi : C.GREY_C });
      tx(ctx, 'root: O to move', R0[0] + 60, 34, { size: 14, align: 'left', color: K.act });
      fade(ctx, G(p, 1), () => MV.forEach((m, i) => {
        const on = i === 2 && k >= 2 && k <= 5;
        seg(ctx, R0[0], 110, X(i), Yc - 32, on ? K.hi : C.GREY_C, { width: on ? 3.4 : 1.3 });
        board(ctx, after(i), X(i), Yc, 60, { hi: m, color: on ? K.hi : C.GREY_C });
        if (k >= 1) { mono(ctx, `N ${NQ[k].N[i]}`, X(i), Yc + 46, { size: 14, color: C.WHITE }); mono(ctx, `Q ${oneOf(NQ[k].Q[i])}`, X(i), Yc + 65, { size: 14, color: K.val }); }
        fade(ctx, W(p, 2), () => mono(ctx, fx(D.trace.uct[i]), X(i), Yc + 90, { size: 15, color: i === 2 ? K.hi : K.adv }));
      }));
      fade(ctx, W(p, 2), () => tx(ctx, 'pink: Q + √(log 6 / N)', 330, Yc + 116, { size: 14, color: K.adv }));
      fade(ctx, only(p, [3, 4, 5]), () => {
        seg(ctx, gx, Yc + 76, gx, Yg - 32, K.hi, { width: 3.4 });
        board(ctx, Lg[7].leaf, gx, Yg, 60, { hi: 1, color: k === 3 ? K.hi : C.GREY_C, width: k === 3 ? 3 : 1.4 });
        tx(ctx, 'new node, O to move', gx - 40, Yg, { size: 14, align: 'right', color: K.state });
        fade(ctx, k === 5 ? 1 : 0, () => tx(ctx, 'X’s move here: N 1, Q 1', gx - 14, Yg - 44, { size: 14, align: 'right', color: K.val }));
      });
      fade(ctx, only(p, [4, 5]), () => {
        vec(ctx, gx + 36, Yg, 418, Yg, K.rew, { width: 2, dash: [6, 5] }); tx(ctx, 'random moves', 364, Yg + 18, { size: 14, color: K.rew });
        board(ctx, Lg[7].end, 456, Yg, 60, { color: K.rew }); tx(ctx, 'X has won', 500, Yg - 10, { size: 14, align: 'left', color: K.state }); mono(ctx, 'u = −1 for O', 500, Yg + 12, { size: 14, align: 'left', color: K.rew });
      });
      fade(ctx, W(p, 0), () => {
        vec(ctx, 330, 112, 330, 196, K.rew, { width: 2, dash: [6, 5] }); tx(ctx, 'random moves to the end', 344, 154, { size: 14, align: 'left', color: K.rew });
        board(ctx, Lg[0].end, 330, 234, 66, { color: K.rew }); tx(ctx, 'X has won: u = −1 for O', 330, 288, { size: 15, color: K.rew });
        tx(ctx, 'X threatens to complete the middle row.', 330, 340, { size: 15 }); tx(ctx, 'O must play middle right. Every other move loses.', 330, 364, { size: 15, color: K.act });
      });
      fade(ctx, W(p, 6), () => {
        [[2, Lg[7].leaf, 1], [2, Lg[9].leaf, 2], [5, Lg[8].leaf, 1]].forEach(([i, b, m], j) => { const x = X(i) + [-36, 36, 0][j]; seg(ctx, X(i), Yc + 76, x, Yg - 30, C.GREY_C, { width: 1.3 }); board(ctx, b, x, Yg, 56, { hi: m }); });
        tx(ctx, 'the tree: ten nodes', 100, Yg, { size: 14, color: K.state });
      });
      foot(ctx, p, [['simulation 1: the root itself is the new node'], ['simulations 2 to 7: try each move once'], ['1. select: the largest score, the first of two equal ones', K.hi], ['2. expand: the first position outside the tree', K.state], ['3. evaluate: one random game', K.rew], ['4. back up: −1 for O, so +1 for X, so −1 for O', K.val], ['simulations 9 and 10 have added two more nodes']], 440, { x: 330 });
    }, { st: 0 });
    s.step('Tic-tac-toe, O to move. The first simulation finds an empty tree. It adds the root, plays random moves to the end and notes the result. There is no path yet, so nothing is backed up.', { hl: ['1', '2', '5', '6'], tok: ['s', 'u'], watch: { u: '−1' }, trace: '' });
    s.step('**Each move once.** The next six simulations try the six moves of O, each followed by one random game. The two moves that happened to win get Q = 1, the others −1. One random game says little: only the marked square in the third board saves O.', { hl: ['4', '5', '6', '8', '9'], tok: ['a', 'N', 'Q', 'u'], watch: { 'ΣN': 6 }, trace: '' }, t => go(t, L, 1));
    s.step('**Phase 1, select.** Add to each Q a bonus for few visits, equation (4.1) with c = 1. All moves have one visit, so the bonus is the same, 1.339. The two lucky moves tie at 2.339, and the first of them is taken.', { hl: ['3', '4'], tok: ['a', 'N', 'Q'], watch: { 'ΣN': 6 }, trace: '1 + sqrt(log(6) / 1) = 2.339' }, t => go(t, L, 2));
    s.step('**Phase 2, expand.** The position after O’s block is in the tree. X tries its first move there. That leads to a position not seen before, and it becomes a node.', { hl: ['3', '4', '5'], tok: ['s', 'a'], watch: {}, trace: '' }, t => go(t, L, 3));
    s.step('**Phase 3, evaluate.** Nobody knows the value of the new position, so play random moves to the end. This time X wins. For O, who moves at the new node, that is u = −1.', { hl: ['6'], tok: ['u', 's'], watch: { u: '−1' }, trace: '' }, t => go(t, L, 4));
    s.step('**Phase 4, back up.** Go back along the path and flip the sign at each step, since the players take turns. X’s move gets +1. O’s block gets −1, its second result, and its mean falls from 1 to 0.', { hl: ['7', '8', '9'], tok: ['u', 'N', 'Q', 's', 'a'], watch: { u: '−1', 'N[root, block]': 2, 'Q[root, block]': 0 }, trace: '1 + (-1 - 1) / 2 = 0' }, t => go(t, L, 5));
    s.step('**And again.** After ten simulations the block has three visits. The tree grows where the results are good. It is not a sweep over all positions, and it is not a set of random games from the root either.', { hl: ['1'], tok: [], watch: { 'ΣN': 9 }, trace: '' }, t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: visits converge
  (function visits() {
    const s = new Scene('#s-visits', { height: 480 });
    const Mk = D.trace.marks, Q = D.game.fork, x0 = 60, bw = 66, yb = 330, h = 230;
    const A = F.axes({ x: 540, y: 80, w: 370, h: 250, xr: [10, 3000], yr: [0, 1.04], logx: true, xt: [10, 30, 100, 300, 1000, 3000], yt: [0, 0.25, 0.5, 0.75, 1], fx: th, xlab: 'simulations (logarithmic scale)', ylab: 'mean of 400 runs', ylabDx: 48 });
    const share = k => { const n = Mk[k][1], z = n.reduce((a, b) => a + b, 0); return n.map(v => v / z); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), kk = Math.min(5, k);
      tx(ctx, `one run, seed 0: ${th(Mk[kk][0])} simulations`, 258, 40, { size: 15 });
      seg(ctx, x0 - 6, yb, x0 + 6 * bw, yb, C.GREY_C, { width: 1.3 });
      MV.forEach((m, i) => {
        const v = at(p, [0, 1, 2, 3, 4, 5, 5].map(j => share(j)[i])), x = x0 + i * bw + 8, col = i === 2 ? K.hi : K.act;
        rect(ctx, x, yb - h * v, 44, h * v, col, 0.75);
        mono(ctx, fx(share(kk)[i], 2), x + 22, yb - h * v - 12, { size: 14, color: col });
        board(ctx, after(i), x + 22, yb + 36, 45, { hi: m }); mono(ctx, `Q ${fx(Mk[kk][2][i], 2)}`, x + 22, yb + 74, { size: 13, color: K.val });
      });
      tx(ctx, 'share of the visits', x0 + 3 * bw - 20, 64, { size: 14, color: K.act });
      fade(ctx, only(p, [0, 1, 2, 3, 4, 5]), () => {
        A.draw(ctx);
        F.polyline(ctx, A, Q.conv.map(q => [q[0], q[1]]), K.hi, { dots: true }); F.polyline(ctx, A, Q.conv.map(q => [q[0], q[2]]), K.act, { dots: true, dash: [6, 4] });
        seg(ctx, A.X(Mk[kk][0]), A.y, A.X(Mk[kk][0]), A.y + A.h, C.GREY_B, { dash: [4, 5], width: 1.4 });
        F.legend(ctx, 548, 48, [{ label: 'most visited move is right', color: K.hi }, { label: 'its share of visits', color: K.act, dash: [6, 4] }], { size: 14, gap: 14 });
      });
      fade(ctx, W(p, 6), () => {
        const rows = [['alpha-beta', Q.ab, K.val], ['table of positions', Q.table, K.val], ['full tree', Q.tree, K.val], ['MCTS, 100 simulations', Q.conv[2][3], K.act], ['MCTS, 300 simulations', Q.conv[3][3], K.act]], mx = 1600;
        tx(ctx, 'model calls', 720, 64, { size: 16 });
        seg(ctx, 700, 86, 700, 330, C.GREY_C, { width: 1.3 });
        rows.forEach(([n, v, c], i) => { const y = 110 + 48 * i; tx(ctx, n, 690, y, { size: 14, align: 'right', color: c }); rect(ctx, 700, y - 12, 170 * v / mx, 24, c, 0.75); mono(ctx, th(v), 708 + 170 * v / mx, y, { size: 14, align: 'left', color: c }); });
      });
      foot(ctx, p, [['after 10 simulations chance decides the order', K.act], ['two moves are level at 8 visits each', K.act], ['the block leads with 40 of 99 visits', K.hi], ['the other five moves are nearly given up', K.hi], ['1,000 simulations: 92 percent for the block', K.hi], ['Q of the block goes to 0, its minimax value: a draw', K.val], ['in a game this small, solving it is cheaper than sampling it', K.val]], 456);
    }, { st: 0 });
    s.step('The same run, continued. Left, the share of the visits that each move of O has received. Right, two averages over 400 other runs: how often the most visited move is the right one, and its share of the visits. If several moves tie for the most visits, they share the point.');
    s.step('**30 simulations.** Two moves share the lead. Random play even prefers the top right corner to the block: the exact mean results are −0.27 and −0.37. Random games from the root alone would settle on the wrong move.', t => go(t, L, 1));
    s.step('**100 simulations.** Below the wrong moves the tree has found X’s winning reply and visits it more and more. Their Q sinks. The block is now the most visited move in 90 percent of the runs.', t => go(t, L, 2));
    s.step('**300 simulations.** In all 400 runs the most visited move was the right one. Its share is 0.71 on average.', t => go(t, L, 3));
    s.step('**1,000 simulations.** The losing moves have received no visits since the last step. The bonus grows like the square root of a logarithm, so it takes long before they are tried again.', t => go(t, L, 4));
    s.step('**3,000 simulations.** The share of the best move tends to 1 and its mean result to the minimax value 0. The early random losses stay in the average and fade slowly: Q is still −0.02.', t => go(t, L, 5));
    s.step(`**What did it cost?** Minimax over the full tree takes ${th(Q.tree)} calls here, and fewer with pruning or a table. MCTS pays when the tree does not fit: it can stop after any number of simulations and still name a move.`, t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: the prior
  (function puct() {
    const s = new Scene('#s-puct', { height: 480 });
    const pri = { flat: [1, 1, 1, 1, 1, 1].map(v => v / 6), good: [0.1, 0.1, 0.5, 0.1, 0.1, 0.1], bad: [0.1, 0.5, 0.1, 0.1, 0.1, 0.1] }, col = { flat: C.GREY_B, good: K.pol, bad: K.bad };
    const which = ['flat', 'good', 'bad', 'bad', 'good'], x0 = 60, bw = 66, yb = 250, h = 260;
    const A = F.axes({ x: 540, y: 80, w: 370, h: 270, xr: [10, 3000], yr: [0, 1.04], logx: true, xt: [10, 30, 100, 300, 1000, 3000], yt: [0, 0.25, 0.5, 0.75, 1], fx: th, xlab: 'simulations (logarithmic scale)', ylab: 'most visited move is right', ylabDx: 48 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), w = which[k];
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        tx(ctx, ['a prior without knowledge', 'a prior that leans to the right move', 'a prior that leans to the wrong move', 'the wrong prior, seen again'][Math.min(3, k)], 258, 40, { size: 15, color: col[w] });
        seg(ctx, x0 - 6, yb, x0 + 6 * bw, yb, C.GREY_C, { width: 1.3 });
        MV.forEach((m, i) => { const v = at(p, which.map(n => pri[n][i])), x = x0 + i * bw + 8; rect(ctx, x, yb - h * v, 44, h * v, col[w], 0.75); mono(ctx, fx(pri[w][i], 2), x + 22, yb - h * v - 12, { size: 14, color: col[w] }); board(ctx, after(i), x + 22, yb + 36, 45, { hi: m }); });
        math(ctx, 'Q(s, a) + c P(s, a) √N(s) / (1 + N(s, a))', 256, 340, { size: 19 });
        const ex = w === 'flat' ? 1 / 6 : 0.5;
        tx(ctx, `bonus of the tallest bar when N(s) = 24, c = 1:`, 256, 376, { size: 14 });
        mono(ctx, `unvisited ${fx(ex * Math.sqrt(24), 2)}    after 11 visits ${fx(ex * Math.sqrt(24) / 12, 2)}`, 256, 400, { size: 14, color: col[w] });
      });
      A.draw(ctx);
      const line = (n, ks, dash) => fade(ctx, G(p, ks), () => F.polyline(ctx, A, D.game[n].map(q => [q[0], q[1]]), col[n], { dots: true, dash }));
      line('flat', 0); line('good', 1); line('bad', 2);
      F.legend(ctx, 560, 48, [{ label: 'flat', color: col.flat }].concat(k >= 1 ? [{ label: 'good', color: col.good }] : [], k >= 2 ? [{ label: 'bad', color: col.bad }] : [], k >= 4 ? [{ label: 'trained table', color: K.hi }] : []), { size: 14, gap: 14 });
      fade(ctx, W(p, 3), () => seg(ctx, A.X(300), A.y, A.X(300), A.y + A.h, K.hi, { dash: [5, 5], width: 1.6 }));
      fade(ctx, W(p, 4), () => {
        F.polyline(ctx, A, D.netsearch.map(q => [q[0], q[1]]), K.hi, { dots: true });
        tx(ctx, 'prior and value from training', 258, 40, { size: 15, color: K.hi });
        const R = [['simulations', '10', '30', '100'], ['playouts: right', ...D.game.fork.conv.slice(0, 3).map(q => fx(q[1], 2))], ['playouts: calls', ...D.game.fork.conv.slice(0, 3).map(q => th(q[3]))], ['table: right', ...D.netsearch.map(q => fx(q[1], 2))], ['table: calls', ...D.netsearch.map(q => th(q[3]))]];
        R.forEach((row, i) => row.forEach((v, j) => (j ? mono : tx)(ctx, v, j ? 220 + 90 * (j - 1) + 20 : 40, 100 + 44 * i, { size: 16, align: j ? 'center' : 'left', color: i === 0 ? C.GREY_B : i < 3 ? K.act : K.hi })));
      });
      foot(ctx, p, [['shown right: mean of 400 runs, playouts at the leaves', C.GREY_B], ['30 simulations: right in 0.88 of the runs, against 0.43 with the flat prior', K.pol], ['30 simulations: right in 0.26 of the runs', K.bad], ['300 simulations: 0.96. The visits have outvoted the prior.', K.hi], ['no random games any more: each new node is judged by the table', K.hi]], 450);
    }, { st: 0 });
    s.step('**The rule of AlphaZero**, equation (4.2). The bonus of a move is multiplied by a prior P(s, a), the opinion of a policy network. Untried moves have a finite bonus, so a move with little prior can wait. Here the prior is flat.');
    s.step('**A good prior.** Half of the weight lies on the right move. Search confirms it quickly. The prior decides how wide the tree becomes.', t => go(t, L, 1));
    s.step('**A bad prior.** Half of the weight lies on the top right corner, which loses. With few simulations the search follows the wrong advice.', t => go(t, L, 2));
    s.step('**Search corrects the prior.** The bonus of a move shrinks as 1/(1 + N), and what stays is Q. At 300 simulations the wrong prior has little influence left. With enough simulations the visit counts are a better policy than the prior they started from. With ten they are not yet: the good prior puts 0.50 on the right move, its search 0.30.', t => go(t, L, 3));
    s.step('**A value network in place of random games.** Prior and value now come from a table trained by self-play, the subject of the next scene. Ten simulations suffice in each of 20 trainings, with 21 calls against 45, since no game is played to the end. The training itself cost about 391,000 calls.', t => go(t, L, 4));
    s.done();
  })();
  // ------------------------------------------------------------------ Scene 8: self-play
  (function selfplay() {
    const s = new Scene('#s-selfplay', { height: 480 });
    const S = D.snap, x0 = 330, bw = 92, yb = 250, h = 170;
    const A = F.axes({ x: 100, y: 70, w: 760, h: 300, xr: [100, 10000], yr: [0, 1.04], logx: true, xt: [100, 300, 1000, 3000, 10000], yt: [0, 0.25, 0.5, 0.75, 1], fx: th, xlab: 'games of self-play (logarithmic scale)', ylab: 'share of 60 trainings that cannot be beaten', ylabDx: 52 });
    const bars = (ctx, vals, col, lab, k0) => { MV.forEach((m, i) => { const x = x0 + i * bw + 14; rect(ctx, x, yb - h * vals[i], 50, h * vals[i], col, 0.75); mono(ctx, lab(i), x + 25, yb - h * vals[i] - 12, { size: 14, color: col }); }); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), t = S[0], z = t.N.reduce((a, b) => a + b, 0), v = Math.max(...t.Q);
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        board(ctx, FORK, 150, 130, 120, { color: K.state }); tx(ctx, 'O to move', 150, 212, { size: 14, color: K.act });
        seg(ctx, x0, yb, x0 + 6 * bw, yb, C.GREY_C, { width: 1.3 }); MV.forEach((m, i) => board(ctx, after(i), x0 + i * bw + 39, yb + 36, 45, { hi: m }));
        fade(ctx, W(p, 0), () => { bars(ctx, t.pi, K.pol, i => fx(t.pi[i], 2)); tx(ctx, 'the net’s policy π_{θ}', 600, 44, { size: 16, color: K.pol }); });
        fade(ctx, W(p, 1), () => { bars(ctx, t.N.map(n => n / z), K.act, i => String(t.N[i])); tx(ctx, `visits after ${z} simulations with this net`, 600, 44, { size: 16, color: K.act }); });
        fade(ctx, W(p, 2), () => { bars(ctx, t.N.map(n => n / z), K.act, i => fx(t.N[i] / z, 2)); tx(ctx, 'the target for the policy, π^{MCTS}', 600, 44, { size: 16, color: K.act }); });
        fade(ctx, W(p, 3), () => { bars(ctx, S[1].pi, K.pol, i => fx(S[1].pi[i], 2)); tx(ctx, `the net’s policy after ${th(S[1].games)} games`, 600, 44, { size: 16, color: K.pol }); });
        F.facts(ctx, 40, 320, 250, [['value V_{θ}', fx(k === 3 ? S[1].v : t.v, 2), K.val]].concat(k === 1 || k === 2 ? [['largest Q', fx(v, 2), K.val]] : []), { size: 15, lh: 28, title: 'this position' });
        fade(ctx, W(p, 0), () => tx(ctx, 'all moves equal, all positions worth 0', 610, 360, { size: 16 }));
        fade(ctx, W(p, 1), () => tx(ctx, 'the net knows nothing, but the rules of the game do', 610, 360, { size: 16 }));
        fade(ctx, W(p, 2), () => { math(ctx, '(V^{MCTS} − V_{θ})² − Σ_{a} π^{MCTS}(a) log π_{θ}(a)', 610, 352, { size: 20 }); tx(ctx, 'equation (4.4)', 610, 384, { size: 14 }); });
        fade(ctx, W(p, 3), () => tx(ctx, 'search has been distilled into the table', 610, 360, { size: 16 }));
      });
      fade(ctx, W(p, 4), () => {
        const R = D.selfplay.filter(q => q[0] >= 100);
        A.draw(ctx);
        F.polyline(ctx, A, R.map(q => [q[0], q[2]]), K.state, { dots: true }); F.polyline(ctx, A, R.map(q => [q[0], q[3]]), K.act, { dots: true });
        tx(ctx, 'as X, the first player', A.X(1100), A.Y(0.93), { size: 15, color: K.state, align: 'left' }); tx(ctx, 'as O', A.X(5200), A.Y(0.47), { size: 15, color: K.act, align: 'left' });
      });
      foot(ctx, p, [['the net at the start of the training', K.pol], ['the search finds the block on its own: 7 of 25 visits', K.act], ['fit the net to what the search found', K.hi], ['0.80 on the block; every other move still gets one visit in 25', K.pol], ['graded without search, against the best possible opponent, by exact enumeration']], 456);
    }, { st: 0 });
    s.step('AlphaZero in small. A table with one policy and one value for each position plays the part of the network. At the start it says: all moves alike, everything worth 0. We look at the same position as before.');
    s.step('**Search with this net.** No random games, only the net at the leaves and the true result at the end of a game. Some leaves below the wrong moves are lost games. That is enough to move visits toward the block.', t => go(t, L, 1));
    s.step('**Train the net on the search.** The visit shares are the target for the policy, and the largest Q is the target for the value. The loss is that of an actor-critic, equation (4.4).', t => go(t, L, 2));
    s.step('**After 1,000 games against itself** the table gives the block 0.80 without any search. A search of 25 from this table gives it 20 visits, against 7 before. Search improves the policy, and the policy improves the search.', t => go(t, L, 3));
    s.step('**How good is the table on its own?** Let it play its favourite move, with no search, against the best opponent. As X nobody beats it after 3,000 games. As O, the harder side, 65 percent of the trainings reach that point after 10,000 games. It has never met another opponent than itself.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: MuZero
  (function muzero() {
    const s = new Scene('#s-muzero', { height: 480 });
    const Z = D.muzero, xs = [250, 520, 790], yz = 270;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), dead = k === 2, K2 = k >= 3;
      fade(ctx, W(p, 0), () => {
        const b = [FORK, after(2), D.trace.log[7].leaf];
        b.forEach((q, i) => { board(ctx, q, xs[i], yz, 96, { color: K.state }); box(ctx, xs[i] - 75, 110, 150, 34, 'π_{θ}, V_{θ}', K.pol); vec(ctx, xs[i], yz - 52, xs[i], 148, K.pol, { width: 2 }); });
        [0, 1].forEach(i => { vec(ctx, xs[i] + 52, yz, xs[i + 1] - 54, yz, K.model, { width: 2.6 }); tx(ctx, 'rules of the game', (xs[i] + xs[i + 1]) / 2, yz - 18, { size: 14, color: K.model }); });
      });
      fade(ctx, G(p, 1), () => {
        box(ctx, 30, 380, 120, 34, 'o', K.state); vec(ctx, 90, 378, 90, 322, K.state, { width: 2.4 }); box(ctx, 30, yz - 26, 120, 72, 'e_{ϕ}', K.state); vec(ctx, 152, yz, xs[0] - 34, yz, K.state, { width: 2.4 });
        if (k >= 2) mono(ctx, fx(Z[K2 ? 2 : 1][0], 3), 90, yz + 28, { size: 15, color: K.hi });
        xs.forEach((x, i) => {
          node(ctx, x, yz, `z_{${i}}`, { r: 32, size: 20 });
          const used = k === 1 || i === 0 || (K2 && i === 1);
          fade(ctx, used ? 1 : 0.25, () => { box(ctx, x - 75, 90, 150, 34, 'π_{θ}, V_{θ}', K.pol, k >= 2 && used); vec(ctx, x, yz - 34, x, 128, K.pol, { width: 2 }); });
        });
        [0, 1].forEach(i => {
          const xm = (xs[i] + xs[i + 1]) / 2, latent = k === 1 || (K2 && i === 0);
          fade(ctx, latent ? 1 : 0.3, () => { vec(ctx, xs[i] + 34, yz, xm - 48, yz, K.model, { width: 2.4 }); vec(ctx, xm + 48, yz, xs[i + 1] - 34, yz, K.model, { width: 2.4 }); panel(ctx, xm - 46, yz - 24, 92, 48, { color: K.model, fill: K.model, fillAlpha: 0.1 }); });
          math(ctx, 'M^{z}_{w}', xm, yz, { color: K.model });
          const ron = k === 1 || i === 0 || K2;
          fade(ctx, ron ? 1 : 0.25, () => { vec(ctx, xs[i] + 24, yz + 26, xm - 30, 350, K.rew, { width: 2 }); panel(ctx, xm - 46, 352, 92, 44, { color: k >= 2 && ron ? K.hi : K.rew, width: k >= 2 && ron ? 3 : 1.4 }); math(ctx, 'M^{r}_{w}', xm, 374, { color: K.rew }); });
        });
        fade(ctx, W(p, 2), () => { mono(ctx, 'gradient 0.000', (xs[0] + xs[1]) / 2, yz - 42, { size: 15, color: K.bad }); mono(ctx, fx(Z[1][2]), (xs[0] + xs[1]) / 2, 412, { size: 15, color: K.hi }); });
        fade(ctx, only(p, [3, 4]), () => { mono(ctx, 'gradient ' + fx(Z[2][1]), (xs[0] + xs[1]) / 2, yz - 42, { size: 15, color: K.hi }); mono(ctx, fx(Z[2][2]), (xs[0] + xs[1]) / 2, 412, { size: 15, color: K.hi }); });
        fade(ctx, W(p, 4), () => tx(ctx, 'three things are predicted: reward, value, policy', 520, 56, { size: 16, color: K.hi }));
      });
      foot(ctx, p, [['AlphaZero: the tree walks over real positions', K.model], ['MuZero: the tree walks over learned vectors', K.model], ['yellow: heads with a loss, and gradient norms of a small random net', K.hi], ['the loss at z_{1} trains the step that led there', K.hi], ['nothing asks z to describe the board', K.state]], 462);
    }, { st: 0 });
    s.step('**AlphaZero** knows the rules. In the search every step from one position to the next is exact. The network only judges positions.');
    s.step('**MuZero** learns the model too. An encoder e turns the observation into a vector z_{0}. A network M maps a vector and an action to the next vector and a reward. Policy and value are read from the vectors. Search proceeds as before.', t => go(t, L, 1));
    s.step('**The loss for one step**, equations (4.5) and (4.6), judges value and policy at z_{0} and the first reward. We computed its gradients on a small random network. The part of M that makes the next vector gets none: no term looks at z_{1}.', t => go(t, L, 2));
    s.step('**Unroll the model.** Add the same losses at z_{1}, where M has led. Now the gradient flows back through M. The MuZero paper unrolls five steps in this way. The survey’s formula shows one.', t => go(t, L, 3));
    s.step('**What the model must get right** is what the search uses: rewards, values, policies. It need not reproduce the observation. World models of this kind, and their weaknesses, are the subject of the next page.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 10: particles
  (function smc() {
    const s = new Scene('#s-smc', { height: 480 });
    const Z = D.smc, S = Z.steps, A = F.axes({ x: 80, y: 60, w: 480, h: 140, xr: [0, 10], yr: [-1, 2.4], xt: [0, 2, 4, 6, 8, 10], yt: [-1, 0, 1, 2], fy: v => fx(v, 0), ylab: 'position', ylabDx: 40 }), B = F.axes({ x: 80, y: 240, w: 480, h: 140, xr: [0, 10], yr: [-2.4, 1.2], xt: [0, 2, 4, 6, 8, 10], yt: [-2, -1, 0, 1], fy: v => fx(v, 0), xlab: 'move', ylab: 'speed', ylabDx: 40 });
    const H = F.axes({ x: 640, y: 60, w: 280, h: 250, xr: [-8, 6], yr: [0, 1], xt: [-8, -6, -4, -2, 0, 2, 4, 6], yt: [0, 0.5, 1], fx: v => fx(v, 0), xlab: 'first action' });
    const pdf = (x, m, sd) => Math.exp(-0.5 * ((x - m) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI)), gr = Array.from({ length: 141 }, (_, i) => -8 + i * 0.1);
    const paths = (ctx, S1, w, a, two) => [[A, S1[two ? 'x2' : 'x']], [B, S1[two ? 'v2' : 'v']]].forEach(([P, x]) => x[0].forEach((_, n) => {
      const al = w ? Math.min(1, 0.06 + 12 * w[n]) : a;
      ctx.save(); ctx.globalAlpha *= al; F.polyline(ctx, P, x.map((r, t) => [t, r[n]]), K.model, { width: w ? 1 + 14 * w[n] : 1.5 }); ctx.restore();
    }));
    const hist = (ctx, first, w) => { const b = Array(14).fill(0); first.forEach((v, i) => { const j = Math.floor(v + 8); if (j >= 0 && j < 14) b[j] += w ? w[i] : 1 / first.length; }); b.forEach((v, j) => rect(ctx, H.X(j - 8) + 1, H.Y(Math.min(1, v)), H.w / 14 - 2, H.h * Math.min(1, v), K.act, 0.7)); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      A.draw(ctx); B.draw(ctx); H.draw(ctx); [A, B].forEach(P => seg(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), C.GREY_C, { width: 1.2, dash: [4, 4] }));
      if (k === 0) { paths(ctx, S[0], null, 0.5); hist(ctx, S[0].first); }
      if (k === 1) { paths(ctx, S[0], S[0].w); hist(ctx, S[0].first, S[0].w); }
      if (k === 2) { paths(ctx, S[0], null, 0.5, true); hist(ctx, S[0].first2); }
      if (k === 3) { paths(ctx, S[2], S[2].w); hist(ctx, S[2].first, S[2].w); }
      if (k >= 4) { paths(ctx, Z.end, null, 0.35); hist(ctx, Z.end.first, S[4].w); }
      F.polyline(ctx, H, gr.map(x => [x, pdf(x, Z.m, Z.sd)]), C.WHITE, { width: 2, dash: [6, 4] });
      tx(ctx, 'white: exact posterior', 780, 40, { size: 14, color: C.WHITE }); tx(ctx, 'orange: share or weight of the particles', 780, 350 + 14, { size: 14, color: K.act });
      const f = [null, ['effective particles', '13.9 of 60'], ['different first actions', '19'], ['effective particles', '43.1 of 60'], ['different first actions', '6'], null][k];
      if (f) fade(ctx, W(p, k), () => { tx(ctx, f[0], 640, 398, { size: 15, align: 'left' }); mono(ctx, f[1], 920, 398, { size: 15, align: 'right', color: C.WHITE }); });
      fade(ctx, W(p, 5), () => { mono(ctx, `resampling: RMS error ${fx(Z.err['1.0|1000'][2], 2)}`, 780, 392, { size: 14, color: C.WHITE }); mono(ctx, `one weight per plan: ${fx(Z.err['1.0|1000'][0], 2)}`, 780, 414, { size: 14, color: C.WHITE }); });
      tx(ctx, ['move 1: propose', 'move 1: weigh', 'move 1: resample', 'move 3, before resampling', 'move 10: the end', 'move 10: the end'][k], 320, 40, { size: 15, color: K.model });
      foot(ctx, p, [['60 pushes drawn from the policy N(0, 2²)', K.pol], ['weight = exp((r + V(s′) − V(s)) / η), thick lines weigh more', K.model], ['particles with small weights are dropped, the others are copied', K.model], ['the cloud heads for the target at 0', K.model], [`mean first action ${fx(S[4].mean, 2)}, exact ${fx(Z.m, 2)}: one small run is noisy`, K.act], ['1,000 particles, 800 runs of each kind']], 456);
    }, { st: 0 });
    s.step('A cart at position 2 is to come to rest at 0, by one push per move. Sixty particles start as copies of the present state. Each draws a first push from the policy, which knows nothing: a normal distribution around 0. The push changes the speed, so the position reacts one move later.');
    s.step('**Weigh** each particle by the exponential of its advantage: reward plus the value of the next state minus the value of this one. Strong pushes to the left are good. Fourteen of sixty particles are effectively left.', t => go(t, L, 1));
    s.step('**Resample**, because fewer than half count. Draw sixty new particles with probabilities given by the weights, then set all weights back to 1. Nineteen different first pushes survive, some in many copies.', t => go(t, L, 2));
    s.step('**Move on.** The particles take a second and a third push, with new weights each time. The effort goes to plans that began well.', t => go(t, L, 3));
    s.step('**After ten moves** the first pushes of the survivors estimate the exact answer, which is a normal distribution here because the cart is linear. Only six different first pushes remain. This thinning of the ancestry is a known weakness of the method.', t => go(t, L, 4));
    s.step('**What resampling buys.** With 1,000 particles the root mean square error of the first action is 0.15. If the same 1,000 plans are run to the end and weighted once, it is 0.49, because a few plans take all the weight.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: open loop
  (function open() {
    const s = new Scene('#s-open', { height: 480 });
    const P = { 1: [90, 240], 2: [270, 110], 3: [270, 230], 4: [270, 380], 5: [450, 60], 6: [450, 170], 7: [450, 280], 8: [450, 340], 9: [450, 412] };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), safe = k >= 4 ? 14 : 20;
      const E = [[1, 2, 1], [1, 3, 1], [1, 4, 0], [2, 5, 1], [2, 6, 0], [3, 6, 1], [3, 7, 0], [4, 8, 1], [4, 9, 0]];
      const lit = { 1: ['12', '13', '25', '36'], 2: ['14', '48', '49'], 3: ['12', '13', '25', '37'], 4: ['12', '13'], 5: ['12', '13', '25', '37'] }[k] || [];
      E.forEach(([a, b, up]) => { const on = lit.includes(`${a}${b}`); link(ctx, ...P[a], ...P[b], { r1: 24, r2: 24, color: on ? K.hi : up ? K.act : K.pol, width: on ? 4.4 : 2, dash: a === 1 && up ? [7, 5] : [] }); });
      mono(ctx, '0.5', 164, 158, { size: 15, color: K.model }); mono(ctx, '0.5', 196, 214, { size: 15, color: K.model });
      Object.entries(P).forEach(([i, [x, y]]) => node(ctx, x, y, `s_{${i}}`, { r: 24 }));
      [[5, 30], [6, 0], [7, 30], [8, safe], [9, safe]].forEach(([i, v]) => mono(ctx, String(v), P[i][0] + 46, P[i][1], { size: 17, color: i >= 8 && k >= 4 ? K.hi : K.rew }));
      F.legend(ctx, 60, 28, [{ label: 'up', color: K.act }, { label: 'down', color: K.pol }], { size: 15 });
      const x = 570;
      const plan = (y, n, v, on) => { tx(ctx, n, x + 20, y, { size: 16, align: 'left', color: on ? K.hi : C.GREY_A }); mono(ctx, v, x + 340, y, { size: 16, align: 'right', color: on ? K.hi : K.rew }); };
      fade(ctx, only(p, [0, 1, 2, 4]), () => {
        panel(ctx, x, 80, 360, 190, { title: 'four open-loop plans', color: C.GREY_D });
        plan(130, 'up, up', k >= 1 ? '½·30 + ½·0 = 15' : '', k === 1 || k === 4); plan(164, 'up, down', k >= 1 ? '½·0 + ½·30 = 15' : '', k === 4); plan(198, 'down, up', k >= 2 ? String(safe) : '', k === 2); plan(232, 'down, down', k >= 2 ? String(safe) : '', k === 2);
      });
      fade(ctx, only(p, [3, 5]), () => {
        panel(ctx, x, 80, 360, 190, { title: 'the second move may depend on the state', color: K.hi });
        plan(140, 'in s_{2}: up', '30', false); plan(180, 'in s_{3}: down', '30', false); plan(226, 'value of up', '30', true);
      });
      fade(ctx, G(p, 2), () => F.facts(ctx, x, 300, 360, [['open loop, replanned after one move', k >= 5 ? '30' : k === 4 ? '?' : '20', k >= 5 ? K.hi : K.rew], ['closed loop', k >= 3 ? '30' : '', K.rew]], { title: `reward earned when down pays ${safe}`, size: 15, lh: 30 }));
      foot(ctx, p, [['up from s_{1} leads to s_{2} or s_{3} by a coin toss', K.model], ['a fixed plan cannot fit both s_{2} and s_{3}', K.hi], ['the best open-loop plan goes down', K.hi], ['a policy in place of a list of actions', K.hi], ['now the best open-loop plans go up first', K.hi], ['the plan expected 15; the new plan after one look earns 30', K.hi]], 462);
    }, { st: 0 });
    s.step('Figure 4.3 of the survey. Two moves, up or down. Only the first move up involves chance. The numbers at the end are rewards.');
    s.step('**Open loop** means to fix both actions now. After going up, the right second action depends on where the coin has put us. The plan must choose blindly, so it is right half of the time.', t => go(t, L, 1));
    s.step('Going down is worth 20 whatever comes next. So an open-loop planner goes down, and planning again in s_{4} cannot bring it back. It earns 20.', t => go(t, L, 2));
    s.step('**Closed loop** means to plan a reaction to each outcome. Up from s_{2}, down from s_{3}, and the reward is 30 in both cases. Forward search and MCTS plan in this way.', t => go(t, L, 3));
    s.step('**A small change.** Let the lower branch pay 14. The open-loop value of up is still 15, an underestimate, but it now wins. The planner goes up.', t => go(t, L, 4));
    s.step('**Then it looks and plans again.** From s_{2} or s_{3} the way to 30 is plain. Replanning repairs an open-loop plan after the outcome is seen. It cannot repair a first move that was chosen from a wrong comparison.', t => go(t, L, 5));
    s.done();
  })();
  // ------------------------------------------------------------------ Scene 12: the cart and the horizon
  (function lqr() {
    const s = new Scene('#s-lqr', { height: 480 });
    const Z = D.cart, A = F.axes({ x: 84, y: 60, w: 500, h: 310, xr: [0, 24], yr: [-0.6, 2.4], xt: [0, 4, 8, 12, 16, 20, 24], yt: [-0.5, 0, 0.5, 1, 1.5, 2], fy: v => fx(v, 1), xlab: 'move', ylab: 'position of the cart', ylabDx: 48 });
    const run = (ctx, k, col, o) => F.polyline(ctx, A, Z.runs[k].slice(0, 25).map((v, i) => [i, v]), col, o);
    const rows = [['1', '∞'], ['2', '∞'], ['3', fx(Z.loss[2][1], 2)], ['4', fx(Z.loss[3][1], 2)], ['5', fx(Z.loss[4][1], 2)], ['6', fx(Z.loss[5][1], 2)], ['8', fx(Z.loss[7][1], 4)]];
    const shown = [0, 2, 4, 6, 7, 7];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      A.draw(ctx); seg(ctx, A.x, A.Y(0), A.x + A.w, A.Y(0), C.GREY_C, { width: 1.2, dash: [4, 4] });
      run(ctx, 'best', C.WHITE, { width: k === 0 || k === 4 ? 3.4 : 2.2 });
      fade(ctx, G(p, 1), () => fade(ctx, k === 1 ? 1 : 0.45, () => run(ctx, '2', K.bad)));
      fade(ctx, G(p, 2), () => fade(ctx, k === 2 ? 1 : 0.45, () => { run(ctx, '3', K.pol); run(ctx, '4', K.adv); }));
      fade(ctx, G(p, 3), () => fade(ctx, k === 3 ? 1 : 0.45, () => run(ctx, '6', K.model, { dash: [7, 5] })));
      const lab = [['best controller', C.WHITE]].concat(k >= 1 ? [['d = 2', K.bad]] : [], k >= 2 ? [['d = 3', K.pol], ['d = 4', K.adv]] : [], k >= 3 ? [['d = 6', K.model]] : []);
      F.legend(ctx, 100, 36, lab.map(q => ({ label: q[0], color: q[1] })), { size: 14, gap: 16 });
      const n = shown[k];
      panel(ctx, 620, 60, 310, 336, { title: 'cost above the optimum of 18.03', color: C.GREY_D });
      tx(ctx, 'd', 650, 100, { size: 14 }); tx(ctx, 'zero at the end', 750, 100, { size: 14, color: K.act }); tx(ctx, 'V* at the end', 868, 100, { size: 14, color: K.val });
      rows.forEach(([d, v], i) => { const y = 134 + 36 * i; mono(ctx, d, 650, y, { size: 15, color: C.WHITE }); if (i < n) mono(ctx, v, 750, y, { size: 15, color: v === '∞' ? K.bad : K.act }); if (k >= 4) fade(ctx, G(p, 4), () => mono(ctx, '0', 868, y, { size: 15, color: K.val })); });
      foot(ctx, p, [['cost of a move: position² + 0.1 speed² + 0.1 push²'], ['nothing it does within two moves changes the position it pays for', K.bad], ['three moves: it goes home slowly; four: faster, and too far', K.adv], ['six moves: close to the best controller', K.model], ['one move of lookahead with the right terminal value', K.val]], 456);
    }, { st: 0 });
    s.step('The same cart, start at 2 and at rest. Position changes by speed · 0.25, speed by push · 0.25. For a linear system with a quadratic cost the best controller is known in closed form: LQR. This gives a yardstick for every planner.');
    s.step('**Plan two moves**, take the first, plan again, with nothing after the horizon. A push now changes the position in two moves, and that position is no longer in the plan. So a push only costs. The cart never moves and the cost grows without limit.', t => go(t, L, 1));
    s.step('**Three and four moves.** Now the benefit of a push comes into view, but only a part of it. Three moves cost 9.01 more than the optimum, four 1.80.', t => go(t, L, 2));
    s.step('**Six moves** are nearly enough: 0.05 above the optimum. For comparison, the best controller itself first reaches the target after about nine moves.', t => go(t, L, 3));
    s.step('**Or add the terminal value** V*(s) = −s′Ss from the LQR solution. Then a plan of a single move has the right first action, and the loss is 0 at every depth. In practice V is learned, and the horizon covers for its errors.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 13: shooting, CEM, MPPI
  (function cem() {
    const s = new Scene('#s-cem', { height: 480 });
    const Z = D.plans, [b0, b1] = Z.best, H = Z.H, A = F.axes({ x: 84, y: 46, w: 520, h: 340, xr: [-8, 5], yr: [-6, 5], xt: [-8, -6, -4, -2, 0, 2, 4], yt: [-6, -4, -2, 0, 2, 4], fx: v => fx(v, 0), fy: v => fx(v, 0), xlab: 'first push', ylab: 'second push', ylabDx: 42 });
    const l11 = Math.sqrt(H[0][0]), l21 = H[1][0] / l11, l22 = Math.sqrt(H[1][1] - l21 * l21);      // H = L L', the ellipse is L'^-1 u
    const ell = lev => Array.from({ length: 73 }, (_, i) => { const r = Math.sqrt(2 * lev), u = r * Math.cos(i * Math.PI / 36), v = r * Math.sin(i * Math.PI / 36), y = v / l22; return [b0 + (u - l21 * y) / l11, b1 + y]; });
    const ring = (ctx, m, sd, col) => { ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.beginPath(); ctx.ellipse(A.X(m[0]), A.Y(m[1]), Math.max(3, 2 * sd[0] * A.w / 13), Math.max(3, 2 * sd[1] * A.h / 11), 0, 0, 2 * Math.PI); ctx.stroke(); ctx.restore(); };
    const inside = q => q[0] > -8 && q[0] < 5 && q[1] > -6 && q[1] < 5;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2, 3, 4, 5]), () => {
        A.draw(ctx);
        ctx.save(); ctx.beginPath(); ctx.rect(A.x, A.y, A.w, A.h); ctx.clip();
        [0.5, 2, 5, 10].forEach(v => F.polyline(ctx, A, ell(v), '#4b5468', { width: 1.3 }));
        fade(ctx, only(p, [0, 1]), () => Z.p.filter(inside).forEach(q => dot(ctx, A.X(q[0]), A.Y(q[1]), K.pol, 3.4)));
        fade(ctx, W(p, 5), () => Z.p.filter(inside).forEach(q => dot(ctx, A.X(q[0]), A.Y(q[1]), K.pol, 1.6 + 24 * Math.sqrt(Z.w[Z.p.indexOf(q)]))));
        [2, 3, 4].forEach((st, r) => fade(ctx, W(p, st), () => {
          const c = Z.cem[r]; c.p.filter(inside).forEach(q => dot(ctx, A.X(q[0]), A.Y(q[1]), K.pol, 3.4)); c.top.forEach(i => dot(ctx, A.X(c.p[i][0]), A.Y(c.p[i][1]), K.hi, 7, { hollow: true, width: 2.4 }));
          ring(ctx, c.mu, c.sd, K.adv); dot(ctx, A.X(c.mu[0]), A.Y(c.mu[1]), K.adv, 5);
        }));
        fade(ctx, W(p, 1), () => dot(ctx, A.X(Z.shoot[0]), A.Y(Z.shoot[1]), K.hi, 8, { hollow: true, width: 3 }));
        fade(ctx, W(p, 5), () => dot(ctx, A.X(Z.mppi[0]), A.Y(Z.mppi[1]), K.adv, 7));
        ctx.restore();
        seg(ctx, A.X(b0) - 8, A.Y(b1), A.X(b0) + 8, A.Y(b1), C.WHITE, { width: 2.4 }); seg(ctx, A.X(b0), A.Y(b1) - 8, A.X(b0), A.Y(b1) + 8, C.WHITE, { width: 2.4 });
        const nm = ['100 random plans', 'random shooting', 'CEM, round 1', 'CEM, round 2', 'CEM, round 3', 'MPPI, λ = 1'][Math.min(5, k)];
        const pt = [null, Z.shoot, Z.cem[0].mu, Z.cem[1].mu, Z.cem[2].mu, Z.mppi][Math.min(5, k)], ab = [null, Z.above[0], Z.cem[0].above, Z.cem[1].above, Z.cem[2].above, Z.above[1]][Math.min(5, k)];
        F.facts(ctx, 636, 60, 294, [['best plan', `${fx(b0, 2)}, ${fx(b1, 2)}`, C.WHITE]].concat(pt ? [['plan found', `${fx(pt[0], 2)}, ${fx(pt[1], 2)}`, k === 1 ? K.hi : K.adv], ['cost above best', fx(ab, 3), k === 1 ? K.hi : K.adv]] : [['start of the search', '0, 0', C.WHITE], ['its cost above best', fx(Z.above[3], 2), C.WHITE]], [['plans tried so far', k < 2 ? '100' : k === 5 ? '100' : String(20 * (k - 1)), C.WHITE]]), { title: nm, size: 15, lh: 34 });
        const key = k < 1 ? [['+', 'the exact optimum', C.WHITE]] : k === 1 ? [['○', 'the best of the samples', K.hi]] : k < 5 ? [['○', 'the best two of 20', K.hi], ['●', 'their mean, ring: 2 sd', K.adv]] : [['●', 'dots sized by weight', K.pol], ['●', 'weighted mean', K.adv]];
        key.forEach(([g, t2, c], i) => { tx(ctx, g, 652, 290 + 28 * i, { size: 17, color: c }); tx(ctx, t2, 672, 290 + 28 * i, { size: 14, align: 'left', color: c }); });
      });
      fade(ctx, W(p, 6), () => {
        const M = [['random shooting', Z.many.shooting, K.hi], ['CEM, five rounds of 20', Z.many.CEM, K.adv], ['MPPI, λ = 1', Z.many.MPPI, K.pol]];
        tx(ctx, 'one decision, 100 plans of two moves: mean cost above the best plan, 400 runs', 480, 70, { size: 16 });
        seg(ctx, 330, 100, 330, 330, C.GREY_C, { width: 1.3 });
        M.forEach(([n, v, c], i) => { const y = 140 + 74 * i, w = 480 * v[0] / 0.75; tx(ctx, n, 316, y, { size: 15, align: 'right', color: c }); rect(ctx, 330, y - 16, w, 32, c, 0.7); seg(ctx, 330 + 480 * (v[0] - v[1]) / 0.75, y, 330 + 480 * (v[0] + v[1]) / 0.75, y, C.WHITE, { width: 2.4 }); mono(ctx, fx(v[0], 2), 346 + 480 * (v[0] + v[1]) / 0.75, y, { size: 15, align: 'left', color: c }); });
      });
      foot(ctx, p, [['rings: plans of equal cost; the cost includes V* after the second move'], ['keep the best sample, forget the other 99', K.hi], ['fit a normal distribution to the best tenth', K.adv], ['sample again from the narrower distribution', K.adv], ['the spread has almost gone: the search ends here', K.adv], ['every plan counts, by exp(return / λ)', K.pol], ['white: one standard error']], 456);
    }, { st: 0 });
    s.step('A plan is now a list of numbers, here two pushes, so it is a point in the plane. A hundred plans are drawn from a normal distribution with standard deviation 2 around “do nothing”. The model scores each of them, at one call per move.');
    s.step('**Random shooting** keeps the best sample. It is 0.141 above the optimum. More samples help, but in many dimensions they fill the space poorly.', t => go(t, L, 1));
    s.step('**The cross-entropy method** spends its samples in rounds. After the first twenty it keeps the best two and fits a normal distribution to them.', t => go(t, L, 2));
    s.step('**Round 2.** The next twenty come from the fitted distribution, which has moved and shrunk.', t => go(t, L, 3));
    s.step('**Round 3.** The mean is 0.001 above the optimum after sixty plans. Two elites out of twenty shrink the spread fast. After an unlucky first round it can shrink around the wrong place.', t => go(t, L, 4));
    s.step('**MPPI** averages all samples with weights exp(return/λ). The mean is pulled toward the plan the search started from, since that is where the samples lie. With ever more samples it would settle at 0.556 above the optimum, not at 0. A smaller λ moves it closer and leaves fewer effective samples.', t => go(t, L, 5));
    s.step('**One lucky run proves little.** Over 400 runs simple shooting is the best of the three at the settings of this scene. That does not rank the methods. Below each of them is tuned first, with plans of ten moves.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 14: an equilibrium with a wrong model
  (function nash() {
    const s = new Scene('#s-nash', { height: 470 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), a = [130, 210], b = [520, 210];
      link(ctx, ...a, ...b, { r1: 34, r2: 34, bend: 62, color: k >= 2 && k < 4 ? K.hi : K.act, width: k >= 2 && k < 4 ? 5 : 3 }); link(ctx, ...a, ...b, { r1: 34, r2: 34, bend: -62, color: k === 4 ? K.hi : K.act, width: k === 4 ? 5 : 3 });
      node(ctx, ...a, 'home', { r: 34, font: 'sans' }); node(ctx, ...b, 'work', { r: 34, font: 'sans' });
      tx(ctx, 'road A', 325, 122, { size: 16, color: K.act }); tx(ctx, 'road B', 325, 298, { size: 16, color: K.act });
      const T = (x, y, col, name, va, vb) => { tx(ctx, name, x, y, { size: 15, color: col, align: 'left' }); mono(ctx, va, 800, y, { size: 17, color: col }); mono(ctx, vb, 886, y, { size: 17, color: col }); };
      panel(ctx, 600, 70, 336, 190, { title: 'chance to arrive in time', color: C.GREY_D });
      tx(ctx, 'road A', 800, 112, { size: 14 }); tx(ctx, 'road B', 886, 112, { size: 14 });
      T(620, 148, K.state, 'the world', '0.5', '0.9');
      fade(ctx, G(p, 1), () => T(620, 186, K.model, 'the model', '0.5', '0.2'));
      fade(ctx, G(p, 1), () => T(620, 224, K.off, 'share of the data', k === 4 ? '1 − u' : '1', k === 4 ? 'u' : '0'));
      fade(ctx, only(p, [2, 3]), () => F.facts(ctx, 600, 282, 336, [['value in the model', '0.5 (best)', K.model], ['value in the world', k === 3 ? '0.5' : '', K.val], ['best value in the world', k === 3 ? '0.9' : '', K.val]], { size: 15, lh: 32 }));
      fade(ctx, W(p, 4), () => F.facts(ctx, 600, 282, 336, [['model loss on road A', '0', K.model], ['model loss on road B', '1.146', K.bad], ['model loss on the data', '1.146 u', K.hi]], { size: 15, lh: 32 }));
      foot(ctx, p, [['two roads to work, reward 1 for arriving in time'], ['the model fits every trip that was ever made', K.model], ['neither side can gain by changing alone: a Nash equilibrium', K.hi], ['an equilibrium, and 0.4 below the best policy', K.bad], ['a few trips on road B, and the model player has something to fix', K.hi]], 440);
    }, { st: 0 });
    s.step('Learning a model and a policy together can be seen as a **game**. The model player wants to predict the data that the policy brings in. The policy player wants reward in the model. Here is the smallest case in which this goes wrong.');
    s.step('**The model player.** The agent has only ever taken road A. The model knows it perfectly and guesses 0.2 for road B, out of thin air. On the data its loss is 0. It cannot do better.', t => go(t, L, 1));
    s.step('**The policy player.** In the model road A is the better road. So it stays with road A. It cannot do better either, as far as the model tells.', t => go(t, L, 2));
    s.step('**The result.** Both are content, and the agent forgoes 0.4 at every trip. A Nash equilibrium of this game is safe only if the model is also right about places that better policies would visit.', t => go(t, L, 3));
    s.step('**The way out is exploration.** Let a share u of the trips use road B. The Kullback-Leibler loss on that road is 1.146, so any u above 0 gives the model a reason to change, and then the policy follows.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 15: playing the game
  (function cycle() {
    const s = new Scene('#s-cycle', { height: 480 });
    const Z = D.cycle, A = F.axes({ x: 84, y: 60, w: 440, h: 320, xr: [0, 1], yr: [0, 1], xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'policy: probability q of action A', ylab: 'model: θ', ylabDx: 50 });
    const show = [null, ['best', 9, 'both jump to their best reply', K.bad], ['gda', 41, 'both take small steps', K.val], ['gdabig', 21, 'model takes big steps', K.bad], ['pal', 41, 'model fits, policy takes small steps', K.val], ['mal', 41, 'policy jumps, model takes small steps', K.act]];
    const val = [['both jump', 0.35, K.bad], ['small steps', 0.3667, K.val], ['big model steps', 0.3017, K.bad], ['slow policy', 0.3667, K.val], ['slow model', 0.365, K.act]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2, 3, 4, 5]), () => {
        A.draw(ctx);
        F.polyline(ctx, A, [[0, 0.6], [1, 0.3]], K.model, { width: 2, dash: [6, 5] });
        F.polyline(ctx, A, [[0, 0], [0, 0.5], [1, 0.5], [1, 1]], K.pol, { width: 2, dash: [6, 5] });
        if (show[k]) fade(ctx, W(p, k), () => { const pts = Z[show[k][0]].slice(0, show[k][1]); F.polyline(ctx, A, pts, show[k][3], { width: 1.8, dots: true, r: 3.4 }); dot(ctx, A.X(pts[0][0]), A.Y(pts[0][1]), C.WHITE, 6); });
        dot(ctx, A.X(1 / 3), A.Y(0.5), K.hi, 8, { hollow: true, width: 3 });
        F.legend(ctx, 90, 34, [{ label: 'best reply of the model', color: K.model, dash: [6, 5] }, { label: 'best reply of the policy', color: K.pol, dash: [6, 5] }], { size: 14, gap: 16 });
        F.facts(ctx, 570, 60, 364, [['P(reward | A), world', '0.3', K.state], ['P(reward | B), world', '0.4', K.state], ['P(reward | A), model', 'θ', K.model], ['P(reward | B), model', '1 − θ', K.model], ['equilibrium', 'q = 1/3, θ = 0.5', K.hi]], { title: 'a model with one parameter', size: 15, lh: 32 });
        if (show[k]) fade(ctx, W(p, k), () => { tx(ctx, show[k][2], 752, 290, { size: 16, color: show[k][3] }); tx(ctx, 'white: the start, q = 0.5 and θ = 0.8', 752, 318, { size: 14 }); });
      });
      fade(ctx, W(p, 6), () => {
        tx(ctx, 'real reward per step, mean of the last 40 rounds', 480, 56, { size: 16 }); seg(ctx, 330, 84, 330, 356, C.GREY_C, { width: 1.3 });
        const X = v => 330 + 500 * v / 0.42;
        val.forEach(([n, v, c], i) => { const y = 110 + 52 * i; tx(ctx, n, 316, y, { size: 15, align: 'right', color: c }); rect(ctx, 330, y - 13, X(v) - 330, 26, c, 0.7); mono(ctx, fx(v, 3), X(v) - 10, y, { size: 15, align: 'right', color: C.WHITE }); });
        seg(ctx, X(0.4), 84, X(0.4), 356, C.WHITE, { width: 1.6, dash: [5, 5] }); tx(ctx, 'always B: 0.4', X(0.4), 374, { size: 14, color: C.WHITE });
      });
      foot(ctx, p, [['the model cannot be right about both actions'], ['a loop of four: A, B, B, A', K.bad], ['a spiral into the equilibrium', K.val], ['θ is thrown from one limit to the other', K.bad], ['the policy as leader in small steps: no loop', K.val], ['θ stays near 0.5 while the policy switches', K.act], ['at these step sizes all five stay below the best policy', K.hi]], 456);
    }, { st: 0 });
    s.step('Two actions, and a model with a single number: it says θ for A and 1 − θ for B. The world has 0.3 and 0.4, so the model must be wrong somewhere. Where it is wrong depends on the data, and thus on the policy.');
    s.step('**Both jump** to their best reply at once. The policy goes to A, the model corrects A and in doing so praises B, the policy goes to B, and so on. They circle for ever.', t => go(t, L, 1));
    s.step('**Both take small steps**, which is gradient descent-ascent. The path spirals into the equilibrium.', t => go(t, L, 2));
    s.step('**The same with a model step six times as large.** Now θ overshoots at every round. It bounces between the limits 0.01 and 0.99 we set for it. Whether gradient descent-ascent is stable is a matter of step sizes.', t => go(t, L, 3));
    s.step('**The policy leads**: the model is refitted fully after each small change of the policy. This is a Stackelberg game, called PAL. It converges here.', t => go(t, L, 4));
    s.step('**The model leads**: the policy is optimised fully after each small change of the model, called MAL. The policy keeps switching between A and B, but θ stays between 0.484 and 0.508 in the end.', t => go(t, L, 5));
    s.step('**What the agent earns.** The equilibrium itself is worth 0.367, while “always B” is worth 0.4. The model cannot express the truth, and the equilibrium inherits this. With one free number for each action, both jumping at once settled on B in two rounds from the start we tried.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ mazes
  const MZ = D.maze, ROW = 6, COL = 7;
  function maze(ctx, x, y, c, V, acts, o = {}) {
    for (let i = 0; i < ROW * COL; i++) {
      const r = Math.floor(i / COL), q = i % COL, ch = MZ.rows[r][q], X = x + q * c, Y = y + r * c;
      if (ch === '#') { rect(ctx, X + 1, Y + 1, c - 2, c - 2, '#5b6070', 0.75); continue; }
      ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.strokeRect(X + 1, Y + 1, c - 2, c - 2); ctx.restore();
      if (ch === 'G') { rect(ctx, X + 1, Y + 1, c - 2, c - 2, K.rew, 0.9); tx(ctx, 'goal', X + c / 2, Y + c / 2, { size: 14, color: '#111' }); continue; }
      if (V[i] > 0) { rect(ctx, X + 1, Y + 1, c - 2, c - 2, K.val, 0.12 + 0.6 * V[i]); const u = [[0, -1], [0, 1], [-1, 0], [1, 0]][acts[i]], m = X + c / 2, n = Y + c / 2 + (ch === 'S' ? 7 : 0), l = c * 0.2; vec(ctx, m - u[0] * l, n - u[1] * l, m + u[0] * l, n + u[1] * l, o.path && o.path.has(i) ? K.hi : C.WHITE, { width: o.path && o.path.has(i) ? 3.6 : 2, head: 8 }); }
      if (ch === 'S') tx(ctx, 'start', X + c / 2, Y + (V[i] > 0 ? 12 : c / 2), { size: 13, color: K.act });
    }
  }

  // ------------------------------------------------------------------ Scene 16: Dyna
  (function dyna() {
    const s = new Scene('#s-dyna', { width: 660, height: 500, code: { title: 'Algorithm 17, Dyna-Q', lang: 'py',
      lines: [['1', 'a = eps_greedy(Q, s)'], ['2', 'r, s2 = env(s, a)          # real'], ['3', 'Q[s,a] += η * (r + γ * max(Q[s2]) - Q[s,a])'], ['4', 'M[s,a] = (r, s2)'], ['5', 'for n in range(N):'], ['6', '    x, b = a pair seen before'], ['7', '    r, x2 = M[x,b]         # imagined'], ['8', '    Q[x,b] += η * (r + γ * max(Q[x2]) - Q[x,b])']],
      vars: { s: K.state, a: K.act, Q: K.val, M: K.model, r: K.rew, x: K.state, b: K.act } } });
    const T = D.think, S = T.shots, y0 = D.dyna, zero = { V: Array(42).fill(0), a: Array(42).fill(0) };
    const last = S[4], path = new Set(); let u = MZ.rows[0].indexOf('S'); for (let i = 0; i < 18; i++) { path.add(u); u = MZ.next[u][last.a[u]]; }
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2, 3, 4, 5]), () => {
        const q = k === 0 ? zero : S[Math.min(4, k - 1)];
        maze(ctx, 40, 30, 58, q.V, q.a, { path: k === 5 ? path : null });
        F.facts(ctx, 466, 30, 184, [['real', k === 0 ? '0' : String(T.k), K.state], ['imagined', k === 0 ? '0' : th(S[Math.min(4, k - 1)].n), K.model], ['with value', `${k === 0 ? 0 : S[Math.min(4, k - 1)].cells} / 29`, K.val]], { title: 'steps and updates', size: 14, lh: 32 });
        tx(ctx, 'green: largest Q of the cell', 558, 200, { size: 13, color: K.val }); tx(ctx, 'arrow: the best action', 558, 222, { size: 13 });
      });
      fade(ctx, W(p, 6), () => {
        const X0 = 150, w = 400, X = v => X0 + w * v / 7500;
        tx(ctx, 'real steps until the greedy path is the shortest', 330, 34, { size: 16 }); seg(ctx, X0, 60, X0, 376, C.GREY_C, { width: 1.3 });
        y0.forEach((q, i) => { const y = 84 + 54 * i; tx(ctx, `N = ${q[0]}`, X0 - 12, y, { size: 15, align: 'right' }); rect(ctx, X0, y - 13, X(q[3]) - X0, 26, K.off, 0.75); rect(ctx, X(q[3]), y - 13, X(q[1]) - X(q[3]), 26, K.state, 0.8); mono(ctx, th(q[1]), X(q[1]) + 8, y, { size: 14, align: 'left', color: C.WHITE }); });
        F.legend(ctx, 170, 394, [{ label: 'until the first arrival', color: K.off }, { label: 'after it', color: K.state }], { size: 14, gap: 18 });
      });
      foot(ctx, p, [['30 free cells, reward 1 at the goal, nothing else'], [`${T.k} steps of wandering, and one cell has a value`, K.val], ['now the agent stands still and only imagines', K.model], ['the value spreads backward from the goal', K.model], ['16 cells: more than half of the maze', K.model], ['the shortest path of 18 moves, without another real step', K.hi], ['mean of 200 runs']], 440, { x: 330 });
    }, { st: 0 });
    s.step('A maze with one long way through. Q-learning starts from zeros and knows nothing about the goal. The agent wanders until it finds it.', { hl: ['1', '2', '3', '4'], tok: ['s', 'a', 'Q'], watch: {}, trace: '' });
    s.step(`**The first arrival**, in this run after ${T.k} real steps. The reward changes one entry of Q, that of the last move. Plain Q-learning (N = 0) would now carry it back by about one cell per episode. But the model has recorded ${T.pairs} state-action pairs.`, { hl: ['2', '3', '4'], tok: ['r', 'Q', 'M'], watch: { r: 1, N: 0 }, trace: '0 + 0.5 * (1 + 0 - 0) = 0.5' }, t => go(t, L, 1));
    s.step('**Plan.** We stop the world and let the agent imagine 100 steps. It draws a pair it has seen, asks the model for the outcome, and makes the same update as for a real step. Most draws change nothing, since their next state has value 0.', { hl: ['5', '6', '7', '8'], tok: ['x', 'b', 'M', 'Q'], watch: { imagined: 100 }, trace: '' }, t => go(t, L, 2));
    s.step('**After 300 imagined steps** the value has moved back along the way the agent came.', { hl: ['5', '6', '7', '8'], tok: ['x', 'b', 'M', 'Q'], watch: { imagined: 300 }, trace: '' }, t => go(t, L, 3));
    s.step('**After 1,000** it has passed both barriers. Drawing pairs at random is wasteful. Prioritised sweeping would draw first the pairs whose next state has just changed.', { hl: ['5', '6', '7', '8'], tok: ['x', 'b', 'M', 'Q'], watch: { imagined: '1,000' }, trace: '' }, t => go(t, L, 4));
    s.step('**After 3,000** the greedy path leads from the start to the goal, and it is the shortest one. All of this came from a single real arrival.', { hl: ['5', '6', '7', '8'], tok: ['M', 'Q'], watch: { imagined: '3,000' }, trace: '' }, t => go(t, L, 5));
    s.step('**In normal use** N imagined steps follow each real one. One is enough to cut the real steps from 7,249 to 2,043. Beyond that the gains get small, for planning cannot shorten the search for the first reward: about 1,000 steps in each row.', { hl: ['5'], tok: [], watch: { runs: 200 }, trace: '' }, t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 17: a wrong model
  (function wrong() {
    const s = new Scene('#s-wrong', { height: 480 });
    const R = D.slip.rows, x0 = 120, gw = 150, yb = 350, h = 260, top = 0.065;
    const bar = (ctx, i, off, v, se, col) => { const x = x0 + gw * i + off, y = yb - h * v / top; rect(ctx, x, y, 50, yb - y, col, 0.75); seg(ctx, x + 25, yb - h * Math.max(0, v - se) / top, x + 25, yb - h * (v + se) / top, C.WHITE, { width: 2 }); mono(ctx, fx(v), x + 25, yb - h * (v + se) / top - 13, { size: 14, color: col }); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1]), () => {
        const c = [230, 220], dirs = [['up', 0, -1, '0.075'], ['down', 0, 1, '0.075'], ['left', -1, 0, '0.075'], ['right', 1, 0, '0.775']];
        tx(ctx, 'the world, action “right”', 230, 50, { size: 16, color: K.state });
        dirs.forEach(([n, a, b, q], i) => { vec(ctx, c[0] + 34 * a, c[1] + 34 * b, c[0] + 112 * a, c[1] + 112 * b, K.state, { width: i === 3 ? 7 : 2.2 }); mono(ctx, q, c[0] + (a ? 80 * a : 36), c[1] + (b ? 80 * b : -20), { size: 15, color: K.state }); });
        node(ctx, ...c, 's', { r: 32, size: 20 });
        fade(ctx, W(p, 1), () => {
          const M = (cx, name, col, list) => { tx(ctx, name, cx, 50, { size: 16, color: col }); list.forEach(([a, b, w, l]) => { vec(ctx, cx + 30 * a, 220 + 30 * b, cx + 92 * a, 220 + 92 * b, col, { width: w }); mono(ctx, l, cx + (a ? 66 * a : 34), 220 + (b ? 68 * b : -20), { size: 15, color: col }); }); node(ctx, cx, 220, 's', { r: 28, size: 18, color: col }); };
          M(560, 'last outcome', K.bad, [[0, -1, 5, '1']]); M(800, 'all outcomes', K.model, [[1, 0, 6, '0.8'], [0, -1, 2.4, '0.2']]);
          tx(ctx, 'seen: right, right, right, right, up', 680, 350, { size: 15 });
        });
      });
      fade(ctx, only(p, [2, 3]), () => {
        tx(ctx, 'value lost at the start by the greedy policy, after 10,000 real steps', 480, 36, { size: 16 });
        seg(ctx, x0 - 16, yb, x0 + 5 * gw, yb, C.GREY_C, { width: 1.3 });
        [0, 1, 2, 3, 4].forEach(i => { bar(ctx, i, 0, R[0][i][1], R[0][i][2], i ? K.bad : K.off); if (i && k === 3) fade(ctx, W(p, 3), () => bar(ctx, i, 60, R[1][i][1], R[1][i][2], K.model)); tx(ctx, `N = ${R[0][i][0]}`, x0 + gw * i + (i ? 55 : 25), yb + 22, { size: 15 }); });
        F.legend(ctx, 240, 400, [{ label: 'no planning', color: K.off }, { label: 'last outcome', color: K.bad }].concat(k === 3 ? [{ label: 'all outcomes', color: K.model }] : []), { size: 14, gap: 20 });
      });
      fade(ctx, W(p, 4), () => {
        const A = F.axes({ x: 160, y: 70, w: 640, h: 280, xr: [1, 30], yr: [-0.04, 0.1], logx: true, xt: [1, 3, 10, 30], yt: [-0.04, 0, 0.04, 0.08], fy: v => fx(v, 2), xlab: 'imagined steps per real step (logarithmic scale)', ylab: 'learned value of the start minus V*', ylabDx: 62 });
        A.draw(ctx); seg(ctx, A.x, A.Y(0), A.x + A.w, A.Y(0), C.WHITE, { width: 1.4, dash: [5, 5] });
        F.polyline(ctx, A, R[0].slice(1).map(q => [q[0], q[5]]), K.bad, { dots: true }); F.polyline(ctx, A, R[1].slice(1).map(q => [q[0], q[5]]), K.model, { dots: true });
        tx(ctx, 'last outcome', A.X(14), A.Y(0.062), { size: 15, color: K.bad, align: 'left' }); tx(ctx, 'all outcomes', A.X(14), A.Y(-0.012), { size: 15, color: K.model, align: 'left' });
      });
      fade(ctx, W(p, 5), () => {
        const Q = D.switch, cols = [0, 1, 10, 100], row = (y, name, key, col) => { tx(ctx, name, 330, y, { size: 16, align: 'right', color: col }); cols.forEach((n, i) => { mono(ctx, th(Q[`${key}|${n}`][0]), 430 + 140 * i, y, { size: 18, color: C.WHITE }); mono(ctx, Q[`${key}|${n}`][1] ? `${Math.round(100 * Q[`${key}|${n}`][1])} % not found` : 'all found', 430 + 140 * i, y + 26, { size: 13, color: Q[`${key}|${n}`][1] ? K.bad : C.GREY_B }); }); };
        tx(ctx, 'median real steps until the greedy path is the new shortest one', 480, 70, { size: 16 });
        cols.forEach((n, i) => tx(ctx, `N = ${n}`, 430 + 140 * i, 126, { size: 15 }));
        row(180, 'the old way is closed', 'closes', K.bad); row(276, 'a shorter way opens', 'opens', K.val);
        tx(ctx, '100 runs each, at most 40,000 steps after the change', 480, 360, { size: 14 });
      });
      foot(ctx, p, [['with probability 0.3 the move is replaced by a random one', K.state], ['the first model believes that “right” leads up, until the next visit', K.bad], ['more planning with a wrong model makes the policy worse', K.bad], ['more planning with a fitted model makes it better', K.model], ['the wrong model promises too much', K.bad], ['the change of the world comes after 10,000 steps']], 456);
    }, { st: 0 });
    s.step('**Algorithm 17 stores one outcome** for each state and action. In a world without chance that is the whole truth. Now let the world slip: in 30 percent of the steps a random move replaces the chosen one.');
    s.step('**What each model knows** after five visits. The one of Algorithm 17 has overwritten four good memories with one accident. A model that counts has 0.8 and 0.2, not far from the truth, and gets closer with every visit.', t => go(t, L, 1));
    s.step('**Plan with the last outcome.** One imagined step per real one still helps against none. But ten or thirty make the policy worse again: the loss at N = 30 is 0.052, against 0.008 at N = 1.', t => go(t, L, 2));
    s.step('**Plan with all outcomes**, everything else unchanged. Now many imagined steps help: 0.001 at N = 30. So the harm did not come from planning as such. The two methods differ in one thing only: what the model remembers.', t => go(t, L, 3));
    s.step('**In which direction does it err?** A lucky slip is replayed until the next visit, and the maximum over actions favours the lucky ones. That is our reading. Measured is this: the learned value of the start lies up to 0.079 above V* = 0.290.', t => go(t, L, 4));
    s.step('**A model can also be out of date.** We changed the maze, without slips. Planning still recovered much faster than no planning. Between one and a hundred imagined steps we found no clear order. A new shortcut took longer to find than a detour for N = 0, 1 and 10; at N = 100 the order changed between batches. The model goes on saying that there is a wall, until the agent happens to try the gap.', t => go(t, L, 5));
    s.done();
  })();
})();
