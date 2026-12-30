/* Murphy RL overview, Chapter 5, Section 5.3: the animated scenes. Numbers come from ch05b-data.js (checks/ch05b_checks.py).
 *
 * Every scene has one drawing layer whose only moving property is `st`, the step number, and each step sends it to its own whole
 * number. Player or agent 1 (rows) is teal and player or agent 2 (columns) is maroon, as on the page before this one. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, G, W, tx, fade, seg, vec, dot, node, link, panel, clamp } = F;
  const D = window.CH05B;
  const ONE = K.pol, TWO = K.off;
  const near = p => Math.round(p.st);
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const math = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'mono', size: 15 }, o));
  const fx = (v, k = 2) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');
  const num = v => String(v).replace('-', '−');
  const rect = (ctx, x, y, w, h, color, a = 0.75) => { ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore(); };
  const clipTo = (ctx, A, fn) => { ctx.save(); ctx.beginPath(); ctx.rect(A.x - 3, A.y - 3, A.w + 6, A.h + 6); ctx.clip(); fn(); ctx.restore(); };
  const lg = Math.log10;

  /* A payoff table. o: { x, y, cw, ch, rows, cols, v (matrix of texts or numbers), hi: [[i, j]], color, tint(i, j), tintColor, dim(i, j) } ; (x, y) is the corner of the cells */
  function table(ctx, o) {
    const cw = o.cw ?? 78, ch = o.ch ?? 50;
    (o.cols || []).forEach((c, j) => tx(ctx, c, o.x + (j + 0.5) * cw, o.y - 14, { size: 15, color: TWO }));
    (o.rows || []).forEach((c, i) => tx(ctx, c, o.x - 12, o.y + (i + 0.5) * ch, { size: 15, color: ONE, align: 'right' }));
    o.v.forEach((row, i) => row.forEach((v, j) => {
      const x = o.x + j * cw, y = o.y + i * ch, on = (o.hi || []).some(h => h[0] === i && h[1] === j);
      ctx.save();
      if (o.dim && o.dim(i, j)) ctx.globalAlpha *= 0.28;
      if (o.tint) rect(ctx, x + 2, y + 2, cw - 4, ch - 4, o.tintColor || K.rew, 0.5 * clamp(o.tint(i, j)));
      panel(ctx, x + 2, y + 2, cw - 4, ch - 4, { color: on ? K.hi : C.GREY_D, radius: 5, width: on ? 2.8 : 1.2 });
      mono(ctx, typeof v === 'number' ? num(v) : v, x + cw / 2, y + ch / 2, { size: o.size ?? 16, color: o.color || K.rew });
      ctx.restore();
    }));
  }
  const PEN = [[8, -12, -12], [-12, 0, 0], [-12, 0, 0]], ABC = ['A', 'B', 'C'];
  const lines = (ctx, list, x, y, o = {}) => list.forEach((l, i) => tx(ctx, l, x, y + i * (o.lh ?? 30), Object.assign({ size: 16, align: 'left' }, o)));

  // ------------------------------------------------------------------ Scene 1: a moving target
  (function moving() {
    const s = new Scene('#s-moving', { height: 440 });
    const A = F.axes({ x: 560, y: 70, w: 340, h: 270, xr: [0, 1], yr: [-12, 8], xt: [0, 0.25, 0.5, 0.75, 1], yt: [-12, -8, -4, 0, 4, 8], fy: num, xlab: 'chance x that agent 2 plays A', ylab: 'mean reward of agent 1', ylabDx: 42 });
    const B = F.axes({ x: 560, y: 70, w: 340, h: 270, xr: [0, 400], yr: [0, 1], xt: [0, 100, 200, 300, 400], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'updates of both agents', ylab: 'chance of A, the same for both', ylabDx: 46 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), x0 = k === 4 ? 0.8 : 1 / 3;
      table(ctx, { x: 120, y: 110, cw: 92, ch: 62, rows: ABC, cols: ABC, v: PEN, hi: k === 1 ? [[0, 0]] : [], size: 18 });
      tx(ctx, 'agent 2', 258, 62, { size: 15, color: TWO }); tx(ctx, 'agent 1', 42, 203, { size: 15, color: ONE });
      tx(ctx, 'reward of the team', 258, 325, { size: 15, color: K.rew });
      fade(ctx, W(p, 0), () => lines(ctx, ['Both on A: 8 for each.', 'One alone on A: −12.', 'Nobody on A: 0.', 'They choose at the same time.'], 520, 135, { lh: 38, size: 17 }));
      fade(ctx, W(p, 1), () => {
        tx(ctx, 'one learner with a table of joint actions', 700, 90, { size: 16, color: K.val });
        [['agents', 'joint table', 'separate tables'], ['2', '9', '6'], ['5', '243', '15'], ['10', '59,049', '30']].forEach((r, i) => r.forEach((c, j) => tx(ctx, c, [560, 690, 830][j], 135 + 38 * i, { size: i ? 17 : 14, color: i ? C.WHITE : C.GREY_A, font: i ? 'mono' : 'sans' })));
        tx(ctx, '3 actions per agent', 700, 300, { size: 15 });
      });
      fade(ctx, W(p, 2), () => {
        tx(ctx, 'mean of the row', 480, 84, { size: 15, color: K.val });
        ['−5.33', '−4', '−4'].forEach((v, i) => { vec(ctx, 402, 141 + 62 * i, 432, 141 + 62 * i, K.val); mono(ctx, v, 480, 141 + 62 * i, { size: 19, color: i ? K.hi : K.val }); });
        lines(ctx, ['agent 2 explores,', 'one third for each action', '', 'agent 1 prefers B or C'], 600, 150, { lh: 32, size: 17 });
      });
      fade(ctx, only(p, [3, 4]), () => {
        A.draw(ctx); seg(ctx, A.X(0), A.Y(0), A.X(1), A.Y(0), C.GREY_D);
        F.polyline(ctx, A, [[0, -12], [1, 8]], K.val, { width: 3 }); F.polyline(ctx, A, [[0, 0], [1, -12]], K.act, { width: 3 });
        tx(ctx, 'A', A.X(0.93), A.Y(4), { size: 17, color: K.val }); tx(ctx, 'B or C', A.X(0.6), A.Y(-9.4), { size: 16, color: K.act });
        seg(ctx, A.X(3 / 8), A.Y(-4.5), A.X(3 / 8), A.Y(5), C.GREY_B, { dash: [5, 5] }); tx(ctx, 'x = 3/8', A.X(3 / 8), A.Y(6), { size: 15 });
        const x = k === 3 ? x0 : 0.8;
        [[20 * x - 12, K.val], [-12 * x, K.act]].forEach(([v, c]) => dot(ctx, A.X(x), A.Y(v), c, 7));
        seg(ctx, A.X(x), A.Y(-12), A.X(x), A.Y(Math.max(20 * x - 12, -12 * x)), K.hi, { dash: [3, 4], width: 1.6 });
      });
      fade(ctx, W(p, 5), () => {
        B.draw(ctx); seg(ctx, B.X(0), B.Y(3 / 8), B.X(400), B.Y(3 / 8), C.GREY_B, { dash: [5, 5] }); tx(ctx, '3/8', B.X(400) + 8, B.Y(3 / 8), { size: 15, align: 'left' });
        Object.entries(D.target).forEach(([x, v]) => F.polyline(ctx, B, v.map((q, i) => [5 * i, q]), +x > 0.375 ? K.val : K.act, { width: 3 }));
        tx(ctx, 'start 0.39 or 0.45', B.X(250), B.Y(0.88), { size: 15, color: K.val }); tx(ctx, 'start 0.33 or 0.36', B.X(250), B.Y(0.12), { size: 15, color: K.act });
      });
      const foot = ['', 'the best cell is found, at the price of a table that grows as 3^{n}', 'the row mean depends on what agent 2 does', 'x = 1/3: A is worth −5.33, B and C −4', 'x = 0.8: A is worth 4, B and C −9.6', 'left to themselves, both agents fall to one side or the other'][k];
      if (foot) fade(ctx, W(p, k), () => tx(ctx, foot, 480, 408, { size: 16, color: K.hi }));
    }, { st: 0 });
    s.step('Two agents work as a team and get the same reward, the number in the cell. The best cell needs both of them. Going there alone is costly.');
    s.step('**Centralised learning** treats the pair as one agent with nine actions. It finds (A, A). The table has 3^{n} entries for n agents, and acting from it requires one controller for all.', t => go(t, L, 1));
    s.step('**Independent learning.** Agent 1 knows only its own action and the reward. While agent 2 explores uniformly, A earns −5.33 on average and B or C earns −4. So agent 1 turns away from A.', t => go(t, L, 2));
    s.step('Now let agent 2 play A with chance x. The mean reward of A for agent 1 is 20x − 12, and of B it is −12x. The lines cross at x = 3/8.', t => go(t, L, 3));
    s.step('**The moving target.** If agent 2 changes to x = 0.8, the value of A for agent 1 jumps to 4. The rules of the game are the same. What agent 1 measured before is out of date.', t => go(t, L, 4));
    s.step('Both agents now follow the exact gradient of their own expected reward. Starts above 3/8 end at the best cell. Starts below end at B and C with reward 0, although nobody made a mistake.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: Algorithm 18
  (function iql() {
    const s = new Scene('#s-iql', { width: 660, height: 450, code: { title: 'Algorithm 18, independent Q-learning', lang: 'py',
      lines: [['1', 'for each agent i:'], ['2', '    a_i = random if rand() < ε else argmax Q_i[h]'], ['3', 'r, h2 = step(a_1, a_2)'], ['4', 'for each agent i:'], ['5', '    store (h, a_i, r, h2) in D_i'], ['6', '    (h, a, r, h2) = sample(D_i)'], ['7', '    y = r if end else r + γ max T_i[h2]'], ['8', '    Q_i[h, a] += η * (y - Q_i[h, a])'], ['9', '    now and then: T_i = Q_i']],
      vars: { a_i: K.act, a_1: ONE, a_2: TWO, a: K.act, r: K.rew, y: K.rew, Q_i: K.val, T_i: K.val, D_i: K.off, h: K.state, h2: K.state, ε: K.hi } } });
    const R = D.iql, A = F.axes({ x: 90, y: 50, w: 520, h: 300, xr: [0, 1], yr: [4, 8.2], xt: [0, 0.1, 0.3, 0.5, 1], yt: [4, 5, 6, 7, 8], xlab: 'exploration rate ε of both agents', ylab: 'value of entering B, for agent 1', ylabDx: 40 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        node(ctx, 330, 56, 'start', { r: 26, size: 14, font: 'sans' });
        link(ctx, 330, 56, 160, 150, { r1: 26, r2: 20, color: k === 3 ? C.GREY_B : ONE }); link(ctx, 330, 56, 480, 150, { r1: 26, r2: 20, color: k === 3 ? K.hi : ONE, width: k === 3 ? 3.4 : 2 });
        tx(ctx, 'agent 1 plays A', 178, 92, { size: 15, color: ONE }); tx(ctx, 'agent 1 plays B', 472, 92, { size: 15, color: ONE });
        tx(ctx, 'game A', 160, 152, { size: 16 }); tx(ctx, 'game B', 480, 152, { size: 16 });
        table(ctx, { x: 100, y: 200, cw: 62, ch: 48, rows: ['A', 'B'], cols: ['A', 'B'], v: [[7, 7], [7, 7]] });
        table(ctx, { x: 420, y: 200, cw: 62, ch: 48, rows: ['A', 'B'], cols: ['A', 'B'], v: [[0, 1], [1, 8]], hi: k === 1 ? [[1, 0]] : k === 2 ? [[1, 0], [1, 1]] : [] });
      });
      fade(ctx, W(p, 0), () => tx(ctx, 'first agent 1 picks the game, then both play it once', 330, 350, { size: 16 }));
      fade(ctx, W(p, 1), () => { tx(ctx, 'D_{1} stores (game B, B, 1)', 330, 340, { size: 16, color: ONE }); tx(ctx, 'D_{2} stores (game B, A, 1)', 330, 372, { size: 16, color: TWO }); });
      fade(ctx, W(p, 2), () => { tx(ctx, 'agent 1 in game B, action B: reward 1 or 8', 330, 340, { size: 16, color: K.rew }); math(ctx, 'mean = 1 + 7 · P(agent 2 plays B)', 330, 376, { color: K.val }); });
      fade(ctx, W(p, 3), () => { math(ctx, 'y = max T_{1}[game B] = 1 + 7 (1 − ε/2)', 330, 342, { color: K.val }); tx(ctx, 'against 7 for game A', 330, 378, { size: 16 }); });
      fade(ctx, only(p, [4, 5]), () => {
        A.draw(ctx);
        seg(ctx, A.X(0), A.Y(7), A.X(1), A.Y(7), K.rew, { dash: [6, 5] }); tx(ctx, 'game A pays 7', A.X(0.84), A.Y(7) - 13, { size: 15, color: K.rew });
        F.polyline(ctx, A, [[0, 8], [1, 4.5]], K.val, { width: 2.6 }); tx(ctx, '1 + 7 (1 − ε/2)', A.X(0.62), A.Y(6.2), { size: 15, color: K.val, align: 'left' });
        R.forEach(r => [[r[2], r[3], -5], [r[4], r[5], 5]].forEach(([m, se, dx]) => { seg(ctx, A.X(r[0]) + dx, A.Y(m - se), A.X(r[0]) + dx, A.Y(m + se), C.WHITE, { width: 2 }); dot(ctx, A.X(r[0]) + dx, A.Y(m), C.WHITE, 4); }));
        fade(ctx, W(p, 5), () => { seg(ctx, A.X(2 / 7), A.Y(4), A.X(2 / 7), A.Y(8.2), K.hi, { dash: [4, 4], width: 1.8 }); tx(ctx, 'ε = 2/7', A.X(2 / 7) + 10, A.Y(4.6), { size: 16, color: K.hi, align: 'left' }); });
        const n = R.map(r => r[6] + r[7]);
        fade(ctx, W(p, 5), () => tx(ctx, `runs of 40 that end with 8: ε = 0.1: ${n[3]}, 0.3: ${n[2]}, 0.5: ${n[1]}, 1: ${n[0]}`, 340, 424, { size: 15, color: K.hi }));
        fade(ctx, W(p, 4), () => tx(ctx, 'dots: two batches of 20 seeds, mean ± standard error', 340, 424, { size: 15 }));
      });
    }, { st: 0 });
    s.step('A small game with a known answer, from the QMIX paper. Entering B and playing (B, B) there earns 8. Game A earns a safe 7. Each agent keeps its own table of values.', { hl: ['1', '2'], tok: ['a_i', 'Q_i'], watch: {}, trace: '' });
    s.step('One round. Agent 1 enters B and plays B, agent 2 explores and plays A. The reward is 1. **Each buffer stores only the agent’s own action.** The reason for the poor reward is not in the data.', { hl: ['3', '4', '5'], tok: ['a_1', 'a_2', 'r', 'D_i'], watch: { a_1: 'B', a_2: 'A', r: 1 }, trace: '' }, t => go(t, L, 1));
    s.step('For the same state and the same own action, agent 1 sees targets 1 and 8. Its value settles at the mean, which depends on how often agent 2 plays B.', { hl: ['6', '7', '8'], tok: ['y', 'Q_i', 'r'], watch: { y: '1 or 8' }, trace: '' }, t => go(t, L, 2));
    s.step('When both prefer B and explore with rate ε, agent 2 plays B with chance 1 − ε/2. The exploration of agent 2 becomes part of what agent 1 believes about game B.', { hl: ['7', '9'], tok: ['y', 'T_i'], watch: { y: '1 + 7 (1 − ε/2)' }, trace: '' }, t => go(t, L, 3));
    s.step('We ran the algorithm with four exploration rates. The learned values lie on the predicted line, within 2.4 standard errors.', { hl: ['8'], tok: ['Q_i', 'y'], watch: {}, trace: '' }, t => go(t, L, 4));
    s.step('**The same algorithm, two behaviours.** Below ε = 2/7 the line is above 7, and with ε = 0.1 all 40 teams found the 8. Above it B looks worse than A. At ε = 0.3, close to the threshold, 11 of 40 teams found it.', { hl: ['2'], tok: ['ε'], watch: {}, trace: '' }, t => go(t, L, 5));
    s.done();
  })();

  // a square of policies with the equilibrium marked
  const square = (o = {}) => F.axes(Object.assign({ x: 80, y: 40, w: 340, h: 340, xr: [0, 1], yr: [0, 1], xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'α, chance of heads, player 1', ylab: 'β, chance of heads, player 2', ylabDx: 52 }, o));
  const frame = (ctx, A) => { A.draw(ctx); ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.strokeRect(A.x, A.y, A.w, A.h); ctx.restore(); };
  const star = (ctx, A, x, y) => dot(ctx, A.X(x), A.Y(y), K.hi, 8, { hollow: true, width: 2.6 });
  const ex2 = ([x, y]) => (Math.abs(2 * x - 1) + Math.abs(2 * y - 1)) / 2;

  // ------------------------------------------------------------------ Scene 3: gradient ascent in matching pennies
  (function cycle() {
    const s = new Scene('#s-cycle', { height: 460 });
    const A = square(), P = D.pennies, w = P.wall;
    const E = F.axes({ x: 590, y: 60, w: 320, h: 290, xr: [1, 20000], yr: [1e-4, 1], logx: true, logy: true, xt: [1, 10, 100, 1000, 10000], yt: [1e-4, 1e-3, 1e-2, 0.1, 1], fx: v => ({ 1: '1', 10: '10', 100: '100', 1000: '1,000', 10000: '10,000' }[v]), fy: v => ({ 1: '1', 0.1: '0.1', 0.01: '0.01', 0.001: '0.001' }[v] || '0.0001'), xlab: 'updates (logarithmic scale)', ylab: 'exploitability (logarithmic scale)', ylabDx: 62 });
    const circle = Array.from({ length: 81 }, (_, i) => [0.5 + 0.2 * Math.cos(i * Math.PI / 40), 0.5 - 0.2 * Math.sin(i * Math.PI / 40)]);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      frame(ctx, A); star(ctx, A, 0.5, 0.5);
      fade(ctx, W(p, 1), () => { for (let i = 1; i < 8; i++) for (let j = 1; j < 8; j++) { const x = i / 8, y = j / 8, dx = 2 * (2 * y - 1), dy = -2 * (2 * x - 1); if (dx || dy) vec(ctx, A.X(x) - 8 * dx, A.Y(y) + 8 * dy, A.X(x) + 8 * dx, A.Y(y) - 8 * dy, C.GREY_B, { width: 1.8, head: 6 }); } });
      fade(ctx, W(p, 2), () => { F.polyline(ctx, A, circle, K.pol, { width: 3 }); vec(ctx, A.X(0.5) + 6, A.Y(0.3), A.X(0.5) - 8, A.Y(0.3), K.pol, { width: 3, head: 12 }); [[0.62, 0.66, '1 wins'], [0.36, 0.66, '2 wins'], [0.36, 0.36, '1 wins'], [0.62, 0.36, '2 wins']].forEach(([x, y, l]) => tx(ctx, l, A.X(x) + (x > 0.5 ? 34 : -34), A.Y(y) + (y > 0.5 ? -22 : 22), { size: 14, color: l[0] === '1' ? ONE : TWO })); });
      fade(ctx, W(p, 3), () => F.polyline(ctx, A, P.path.slice(0, w + 1), K.bad, { width: 2.4, dots: true, r: 3 }));
      fade(ctx, only(p, [4, 5]), () => F.polyline(ctx, A, P.path.slice(0, 401), K.bad, { width: 1.5 }));
      dot(ctx, A.X(0.7), A.Y(0.5), K.pol, 7);
      if (k < 2) tx(ctx, 'start', A.X(0.7) + 14, A.Y(0.5) - 16, { size: 15, color: K.pol });
      fade(ctx, W(p, 0), () => { table(ctx, { x: 600, y: 110, cw: 92, ch: 60, rows: ['heads', 'tails'], cols: ['heads', 'tails'], v: [[1, -1], [-1, 1]] }); lines(ctx, ['gold: what player 1 wins,', 'player 2 wins the negative', '', 'yellow ring: the equilibrium (½, ½)'], 560, 270, { size: 16, lh: 28 }); });
      fade(ctx, W(p, 1), () => { math(ctx, 'U_{1} = (2α − 1)(2β − 1) = −U_{2}', 690, 110, { size: 19, color: K.rew }); math(ctx, '∂U_{1}/∂α = 2 (2β − 1)', 690, 175, { size: 19, color: ONE }); math(ctx, '∂U_{2}/∂β = −2 (2α − 1)', 690, 225, { size: 19, color: TWO }); lines(ctx, ['each gradient contains', 'only the other player’s policy'], 580, 290, { size: 16, lh: 28 }); });
      fade(ctx, W(p, 2), () => lines(ctx, ['player 1 wants the pennies to match,', 'player 2 wants them to differ', '', 'whoever wins makes the other move', '', 'very small steps: a closed circle,', 'the distance never changes'], 545, 110, { size: 16, lh: 32 }));
      fade(ctx, W(p, 3), () => { math(ctx, 'distance × √(1 + 16κ^{2}) per step', 700, 120, { size: 19 }); F.facts(ctx, 560, 170, 280, [['step size κ', '0.05'], ['factor per step', '1.0198'], ['steps for one turn', '31.8'], ['factor per turn', '1.87'], ['touches the border', `step ${w}`]], { size: 15, lh: 28 }); });
      fade(ctx, W(p, 4), () => lines(ctx, ['400 steps', '', 'on the border the update is cut off,', 'and the policies are carried round', 'and round near the edge', '', 'a player on the edge is easy to exploit'], 545, 110, { size: 16, lh: 32 }));
      fade(ctx, W(p, 5), () => { E.draw(ctx); F.polyline(ctx, E, P.marks.map((m, i) => [m, P.cur[i]]), K.bad, { width: 2 }); F.polyline(ctx, E, P.marks.map((m, i) => [m, P.avg[i]]), C.WHITE, { width: 2.6 }); tx(ctx, 'policies of the moment', E.X(400), E.Y(1) - 14, { size: 15, color: K.bad }); tx(ctx, 'average', E.X(40), E.Y(0.008), { size: 15, color: C.WHITE }); });
    }, { st: 0 });
    s.step('**Matching pennies.** Player 1 wins if the coins match, player 2 if they differ. A pair of policies is a point in the square. We start at (0.7, 0.5).');
    s.step('**The field.** Both follow the gradient of their own reward, equation (5.44). An arrow shows where the pair is pushed. Around the equilibrium the arrows go round in circles, and none points at it.', t => go(t, L, 1));
    s.step('With infinitely small steps the pair runs on a circle, clockwise. Where player 1 wins, player 2 changes its habits, soon player 2 wins, and then player 1 must move.', t => go(t, L, 2));
    s.step(`**Real steps spiral out.** Each step leaves the circle along a tangent, so the distance grows by the factor √(1 + 16κ²). With κ = 0.05 the pair touches the border at step ${w}.`, t => go(t, L, 3));
    s.step('Then it keeps running near the border. A smaller step size makes the spiral slower and does not stop it: the factor is above 1 for every κ > 0.', t => go(t, L, 4));
    s.step('**The average behaves.** The policies of the moment stay exploitable. The average of all policies so far reaches an exploitability of 0.0004 after 10,000 updates. The circle is around the right point.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: three repairs
  (function cures() {
    const s = new Scene('#s-cures', { height: 460 });
    const A = square(), P = D.pennies;
    const E = F.axes({ x: 580, y: 60, w: 330, h: 290, xr: [0, 300], yr: [0, 0.8], xt: [0, 100, 200, 300], yt: [0, 0.2, 0.4, 0.6, 0.8], xlab: 'updates', ylab: 'exploitability of the policies of the moment', ylabDx: 46 });
    const run = P.path; let sx = 0, sy = 0;
    const mean = run.map(([x, y], i) => { sx += x; sy += y; return [sx / (i + 1), sy / (i + 1)]; });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [2, 3]), () => [[0, 0.5], [0.5, 0.5], [0.5, 0], [0, 0]].forEach(([x, y], i) => rect(ctx, A.X(x), A.Y(y + 0.5), 170, 170, i % 2 ? ONE : TWO, 0.1)));
      frame(ctx, A);
      fade(ctx, only(p, [0, 1]), () => F.polyline(ctx, A, run, K.bad, { width: 1.3 }));
      fade(ctx, W(p, 1), () => { F.polyline(ctx, A, mean, C.WHITE, { width: 3 }); dot(ctx, A.X(mean[400][0]), A.Y(mean[400][1]), C.WHITE, 6); });
      fade(ctx, only(p, [2, 3]), () => { F.polyline(ctx, A, P.wolf, K.val, { width: 2.6 }); [[0.25, 0.94, '2 wins'], [0.75, 0.94, '1 wins'], [0.25, 0.06, '1 wins'], [0.75, 0.06, '2 wins']].forEach(([x, y, l]) => tx(ctx, l, A.X(x), A.Y(y), { size: 15, color: l[0] === '1' ? ONE : TWO })); });
      fade(ctx, only(p, [4, 5]), () => F.polyline(ctx, A, P.magnet, K.model, { width: 2.6 }));
      star(ctx, A, 0.5, 0.5); dot(ctx, A.X(0.7), A.Y(0.5), K.pol, 7);
      fade(ctx, W(p, 0), () => lines(ctx, ['1. publish the average policy', '2. change the step sizes', '3. change the objective'], 540, 150, { size: 18, lh: 50 }));
      fade(ctx, W(p, 1), () => { lines(ctx, ['white: average of all policies so far', '', 'fictitious play and CFR do this'], 540, 120, { size: 16, lh: 32, color: C.WHITE }); lines(ctx, ['needs a place to store the average,', 'which is awkward for a network'], 540, 260, { size: 16, lh: 30 }); });
      fade(ctx, W(p, 2), () => { lines(ctx, ['win: step κ/2', 'lose: step κ'], 580, 120, { size: 19, lh: 40, color: K.val }); lines(ctx, ['to know who wins, compare with the', 'reward of the equilibrium policy', 'against the same opponent'], 540, 230, { size: 16, lh: 30 }); });
      fade(ctx, W(p, 3), () => { lines(ctx, ['per quarter turn, small steps:'], 560, 110, { size: 16 }); math(ctx, 'distance × √(κ_{win} / κ_{lose}) = √½', 700, 155, { size: 19, color: K.val }); F.facts(ctx, 560, 200, 300, [['theory, one turn', '0.250'], ['κ = 0.001', '0.252'], ['κ = 0.01', '0.273'], ['κ = 0.05', '0.399']], { size: 15, lh: 28, title: 'distance after ÷ before', titleColor: K.val }); });
      fade(ctx, W(p, 4), () => { math(ctx, 'reward − 0.2 · KL(π || uniform)', 700, 120, { size: 19, color: K.model }); lines(ctx, ['the uniform policy is a magnet', '', 'here the magnet sits exactly on the', 'equilibrium, a lucky case'], 550, 175, { size: 16, lh: 30 }); });
      fade(ctx, W(p, 5), () => { E.draw(ctx); [[P.mirror, K.bad], [P.wolf, K.val], [P.magnet, K.model]].forEach(([q, c]) => F.polyline(ctx, E, q.map((v, i) => [i, ex2(v)]), c, { width: 2.6 })); tx(ctx, 'no magnet', E.X(178), E.Y(0.63), { size: 15, color: K.bad, align: 'right' }); tx(ctx, 'magnet', E.X(100), E.Y(0.13), { size: 15, color: K.model, align: 'left' }); tx(ctx, 'WoLF', E.X(62), E.Y(0.025), { size: 15, color: K.val, align: 'right' }); });
    }, { st: 0 });
    s.step('The red path does not settle. The algorithms of this section repair it in one of three places.');
    s.step('**Average.** The learner goes on circling, and we hand out the average of its policies. In two-player zero-sum games this works for every method whose average regret goes to 0.', t => go(t, L, 1));
    s.step('**Win or learn fast** (WoLF). A player that is doing better than its equilibrium policy would do learns slowly, and otherwise fast. Now the policies themselves spiral in.', t => go(t, L, 2));
    s.step('Why it works: in each quarter of the turn the winner moves slowly in one direction and the loser fast in the other. The circle becomes a flat ellipse, and each quarter ends closer in.', t => go(t, L, 3));
    s.step('**A magnet.** Give both players a small penalty for leaving the uniform policy. The pull inward is stronger than the push outward, and the path ends in the middle.', t => go(t, L, 4));
    s.step('The policies of the moment, one deterministic run each. WoLF and the magnet approach 0. The red curve is the same update as the magnet’s, with the magnet switched off.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: sum against monotone mix
  (function twostep() {
    const s = new Scene('#s-twostep', { height: 450 });
    const box = (ctx, x, y, w, t, c) => { panel(ctx, x, y, w, 46, { color: c, fill: c, fillAlpha: 0.14 }); tx(ctx, t, x + w / 2, y + 23, { size: 16, color: C.WHITE }); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, W(p, 0), () => {
        [[90, ONE, 1], [90, TWO, 2]].forEach(([x, c, i]) => { const y = 90 + 130 * (i - 1); tx(ctx, `h_{${i}}, a_{${i}}`, x, y + 23, { size: 17, color: K.state }); vec(ctx, x + 40, y + 23, 178, y + 23, C.GREY_B); box(ctx, 185, y, 150, `Q_{${i}}(h_{${i}}, a_{${i}})`, c); vec(ctx, 340, y + 23, 455, 178 + (i - 1.5) * 14, C.GREY_B); });
        box(ctx, 462, 155, 150, 'mix', K.val); tx(ctx, 'state, or central information c', 537, 82, { size: 15, color: K.state }); vec(ctx, 537, 96, 537, 148, K.state); vec(ctx, 618, 178, 690, 178, C.GREY_B); tx(ctx, 'Q(h, c, a), fitted to the', 795, 168, { size: 16, color: K.val }); tx(ctx, 'reward of the team', 795, 190, { size: 16, color: K.rew });
        panel(ctx, 50, 60, 310, 250, { color: K.hi, dash: [6, 5] }); tx(ctx, 'all that is needed when acting', 205, 330, { size: 15, color: K.hi });
      });
      fade(ctx, W(p, 1), () => { math(ctx, 'a maximises Q(h, c, ·)   ⇔   every a_{i} maximises Q_{i}(h_{i}, ·)', 480, 120, { size: 21 }); tx(ctx, 'IGM, equation (5.45)', 480, 165, { size: 15 }); box(ctx, 150, 220, 260, 'VDN:  Q = Q_{1} + Q_{2}', K.val); box(ctx, 540, 220, 280, 'QMIX:  Q = f(Q_{1}, Q_{2}), f increasing', K.val); tx(ctx, 'raise your own term, and the total rises', 480, 325, { size: 16 }); });
      fade(ctx, only(p, [2, 3, 4]), () => {
        tx(ctx, 'game B', 170, 80, { size: 16, color: K.rew }); table(ctx, { x: 100, y: 130, cw: 70, ch: 54, rows: ['A', 'B'], cols: ['A', 'B'], v: [[0, 1], [1, 8]] });
        tx(ctx, k === 4 ? 'best monotone mix' : 'best sum', 440, 80, { size: 16, color: K.val });
        table(ctx, { x: 370, y: 130, cw: 70, ch: 54, rows: ['A', 'B'], cols: ['A', 'B'], v: k === 4 ? [[0, 1], [1, 8]] : [[-1.5, 2.5], [2.5, 6.5]], color: K.val, hi: [[1, 1]] });
      });
      fade(ctx, W(p, 2), () => { lines(ctx, ['4.5 = mean of row B, and of column B', '2.5 = mean of all four', '4.5 + 4.5 − 2.5 = 6.5'], 585, 140, { size: 16, lh: 34 }); tx(ctx, 'a sum has no room for “only together”', 480, 330, { size: 16, color: K.hi }); });
      fade(ctx, only(p, [3, 4]), () => { tx(ctx, 'value at the start', 745, 80, { size: 16 }); seg(ctx, 640, 300, 850, 300, C.GREY_B); [['enter A', 7], ['enter B', k === 4 ? 8 : 6.5]].forEach(([l, v], i) => { const best = (k === 4) === (i === 1); rect(ctx, 660 + 100 * i, 300 - 22 * v, 66, 22 * v, best ? K.hi : K.val); mono(ctx, String(v), 693 + 100 * i, 300 - 22 * v - 14, { size: 17, color: best ? K.hi : K.val }); tx(ctx, l, 693 + 100 * i, 320, { size: 15 }); }); tx(ctx, k === 4 ? 'the team enters B and earns 8' : 'the team enters A and earns 7', 480, 375, { size: 17, color: K.hi }); });
      fade(ctx, W(p, 5), () => {
        tx(ctx, 'trained teams that enter game B, of 200 (two batches of 100 seeds)', 480, 72, { size: 16 }); tx(ctx, 'mixing network: width 32, start scale 0.3', 480, 98, { size: 15 });
        [['sum, step 0.01', D.train.sum[0], K.val], ['sum, step 0.03', D.train.sum[1], K.val], ['mix, step 0.01', D.train.two[0], K.val], ['mix, step 0.03', D.train.two[1], K.val]].forEach(([l, v, c], i) => { const y = 135 + 52 * i; tx(ctx, l, 300, y, { size: 16, align: 'right' }); seg(ctx, 320, y - 17, 320, y + 17, C.GREY_B); rect(ctx, 320, y - 14, 2 * v, 28, c); mono(ctx, String(v), 332 + 2 * v, y, { size: 17, color: c, align: 'left' }); });
        tx(ctx, 'learned values at the start, median: sum 7.0 and 6.5, mix 7.0 and 8.0', 480, 375, { size: 16, color: K.hi });
      });
    }, { st: 0 });
    s.step('**Train together, act alone.** In training the mixer sees everything, also the other agent’s action. When the team acts, each agent needs only its own Q. It works for common rewards, where all want the same number to be large.');
    s.step('**The condition.** Acting greedily on your own Q must give the same joint action as a search over the joint table. A sum has this property. So has any mix that increases in each argument.', t => go(t, L, 1));
    s.step('Take game B of Scene 2 and fit it by a sum, all cells equally often. The best action is still (B, B), but its value comes out as 6.5 and not 8.', t => go(t, L, 2));
    s.step('**One step earlier the error matters.** Agent 1 compares 7 for game A with 6.5 for game B and enters A. The team earns 7. The class of functions is to blame, since the fit itself is exact least squares.', t => go(t, L, 3));
    s.step('A monotone mix can hold all four numbers: raising either Q_{i} raises the total. Now B is worth 8, and the team earns 8.', t => go(t, L, 4));
    s.step('The same with training on the loss (5.49). The sum entered B in none of 200 runs. The mixing network did so in 200 with step size 0.03 and in 179 with 0.01. Over eight setups it was 137 to 200.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: where the monotone mix fails too
  (function penalty() {
    const s = new Scene('#s-penalty', { height: 460 });
    const M = D.mix, A = F.axes({ x: 110, y: 50, w: 560, h: 310, xr: [0, 20], yr: [0, 800], xt: [0, 4, 8, 12, 16, 20], yt: [0, 200, 400, 600, 800], xlab: 'penalty p for being alone on A', ylab: 'squared error, 9 cells', ylabDx: 52 });
    const T = (ctx, x, v, title, o = {}) => { tx(ctx, title, x + 105, 62, { size: 16, color: o.tc || K.val }); table(ctx, Object.assign({ x, y: 118, cw: 70, ch: 54, rows: ABC, cols: ABC, v, color: K.val, size: 15 }, o)); };
    const r2 = m => m.map(r => r.map(v => fx(v, Number.isInteger(v) ? 0 : 2)));
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2, 3, 4]), () => T(ctx, 90, PEN, 'reward', { color: K.rew, tc: K.rew, hi: k === 0 ? [[0, 0], [1, 1], [1, 2], [2, 1], [2, 2]] : [] }));
      fade(ctx, W(p, 0), () => lines(ctx, ['agent 2 on A: agent 1 ranks A first', 'agent 2 on B or C: agent 1 ranks A last', '', 'a monotone mix gives agent 1', 'one ranking for all cases'], 430, 130, { size: 17, lh: 34 }));
      fade(ctx, W(p, 1), () => { T(ctx, 420, r2(M.add), 'best sum', { hi: [[1, 1], [1, 2], [2, 1], [2, 2]] }); lines(ctx, ['error 455', '', 'greedy: B or C', 'reward 0'], 690, 130, { size: 17, lh: 34 }); });
      fade(ctx, only(p, [2, 3, 4]), () => {
        T(ctx, 400, r2(M.bad), 'A ranked last', { hi: k === 3 ? [] : [[1, 1], [1, 2], [2, 1], [2, 2]] }); mono(ctx, 'error 320', 505, 305, { size: 17, color: C.WHITE });
        fade(ctx, G(p, 3), () => { T(ctx, 700, r2(M.good), 'A ranked first', { hi: k === 4 ? [] : [[0, 0]] }); mono(ctx, 'error 288', 805, 305, { size: 17, color: k === 3 ? K.hi : C.WHITE }); });
      });
      const f = ['no ranking fits both cases', 'the sum prefers the actions with the better average', 'one candidate: 8 is pulled down to −8', 'the best monotone table finds the good cell', `of 200 trained networks, ${200 - D.train.p12} chose B or C and ${D.train.p12} chose A`][k];
      if (f) fade(ctx, W(p, k), () => tx(ctx, f, 480, 370, { size: 17, color: K.hi }));
      if (k === 4) fade(ctx, W(p, 4), () => tx(ctx, `width 32, start scale 0.3, step 0.03; over eight setups with new seeds ${D.setups.p12[0]} to ${D.setups.p12[1]} of 200 chose A`, 480, 402, { size: 15 }));
      fade(ctx, W(p, 5), () => {
        [[0, 8, K.val], [8, M.root, K.rew], [M.root, 20, K.bad]].forEach(([a, b, c]) => rect(ctx, A.X(a), A.y, A.X(b) - A.X(a), A.h, c, 0.09));
        A.draw(ctx); const xs = Array.from({ length: 81 }, (_, i) => i / 4);
        F.polyline(ctx, A, xs.map(x => [x, 2 * x * x]), C.WHITE, { width: 3 }); F.polyline(ctx, A, xs.map(x => [x, 0.8 * (8 + x) ** 2]), K.act, { width: 3 });
        tx(ctx, 'A ranked last', A.X(4.4), A.Y(190), { size: 15, color: K.act }); tx(ctx, 'A ranked first', A.X(7.2), A.Y(45), { size: 15, color: C.WHITE, align: 'left' });
        dot(ctx, A.X(M.root), A.Y(2 * M.root ** 2), K.hi, 6); tx(ctx, '13.77', A.X(M.root) - 12, A.Y(2 * M.root ** 2) - 16, { size: 15, color: K.hi, align: 'right' });
        [['p < 8', 'both classes choose (A, A)', K.val], ['8 to 13.77', 'only the monotone mix does', K.rew], ['p > 13.77', 'neither does', K.bad]].forEach(([a, b, c], i) => { tx(ctx, a, 700, 100 + 80 * i, { size: 17, color: c, align: 'left', bold: true }); tx(ctx, b, 700, 126 + 80 * i, { size: 15, align: 'left' }); });
      });
    }, { st: 0 });
    s.step('**A game that no monotone mix can hold.** In the team game of Scene 1 the ranking of agent 1’s actions turns over with what agent 2 does. Each agent has only one Q for its own actions.');
    s.step('The best sum averages over the partner, exactly like an independent learner facing a random partner. It chooses B or C and earns 0.', t => go(t, L, 1));
    s.step('**Monotone fits.** Put A at the bottom of both rankings. The four zeros can be held exactly, and the other five cells must share the value −8.', t => go(t, L, 2));
    s.step('Put A at the top. The 8 is held exactly and the other eight cells share −6. The error is smaller, and of all 36 pairs of rankings this is the best. So the class of QMIX could choose (A, A) here.', t => go(t, L, 3));
    s.step('**Training usually misses it.** QMIX is known to fail on this game. In eight setups, with two widths, start scales and step sizes, (A, A) came out in 2 to 43 of 200 runs. So the search is part of the reason, and not only the class.', t => go(t, L, 4));
    s.step('The two errors for any penalty p. A sum chooses A only for p < 8. The best monotone fit does so up to p = 13.77. Beyond that the least-squares fit itself points to the wrong cell.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: the counterfactual baseline
  (function credit() {
    const s = new Scene('#s-credit', { height: 450 });
    const S = D.credit.add, A = F.axes({ x: 110, y: 50, w: 480, h: 300, xr: [1, 10], yr: [0, 1.2], xt: [1, 2, 4, 6, 8, 10], yt: [0, 0.4, 0.8, 1.2], xlab: 'agents in the team', ylab: 'variance of one sample', ylabDx: 46 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        [1, 1, 0, 1].forEach((a, i) => { const x = 130 + 110 * i; node(ctx, x, 100, String(i + 1), { r: 26, color: i ? TWO : ONE, size: 18 }); tx(ctx, 'agent', x, 58, { size: 14 }); seg(ctx, x, 128, x, 150, C.GREY_C); panel(ctx, x - 22, 150, 44, 40, { color: K.act, fill: K.act, fillAlpha: 0.2 }); mono(ctx, String(a), x, 170, { size: 20, color: C.WHITE }); });
        tx(ctx, 'team reward = number of ones = 3', 295, 226, { size: 17, color: K.rew });
      });
      fade(ctx, W(p, 0), () => lines(ctx, ['every agent tosses a fair coin', 'and wants to play 1 more often', '', 'score of agent 1 for its 1: +½'], 590, 90, { size: 17, lh: 34 }));
      const calc = (t, l, c, notes) => { tx(ctx, t, 740, 82, { size: 17, color: C.WHITE }); math(ctx, l, 740, 128, { size: 21, color: c }); lines(ctx, notes, 590, 180, { size: 16, lh: 32 }); };
      fade(ctx, W(p, 1), () => calc('no baseline', '3 · ½ = 1.5', K.rew, ['three others at 0: 1 · ½ = 0.5', 'three others at 1: 4 · ½ = 2', 'own 0 and others at 1: 3 · (−½)', '', 'mean over all cases: ¼']));
      fade(ctx, W(p, 2), () => calc('baseline V = 2', '(3 − 2) · ½ = 0.5', K.val, ['three others at 0: (1 − 2) · ½ = −0.5', 'three others at 1: (4 − 2) · ½ = 1', '', 'the coins of the others are', 'still in the number']));
      fade(ctx, W(p, 3), () => { calc('baseline of agent 1, others fixed', '(3 − 2.5) · ½ = 0.25', K.adv, ['own action 1: reward 3', 'own action 0: reward 2', 'mean under its own policy: 2.5', '', 'the same 0.25 for every toss']); });
      fade(ctx, only(p, [1, 2, 3]), () => tx(ctx, ['', 'the gradient sample of agent 1 is reward × score', 'subtract a number that does not depend on the own action', 'ask: what if only my action had been different?'][k] || '', 480, 380, { size: 17, color: K.hi }));
      fade(ctx, W(p, 4), () => {
        A.draw(ctx); F.polyline(ctx, A, S.map(r => [r[0], r[2]]), K.val, { dots: true, width: 3 }); F.polyline(ctx, A, S.map(r => [r[0], r[3]]), K.adv, { dots: true, width: 3 });
        tx(ctx, 'baseline V: (n − 1)/8', A.X(5.6), A.Y(0.75), { size: 16, color: K.val, align: 'right' }); tx(ctx, 'counterfactual baseline: 0', A.X(6.5), A.Y(0.08), { size: 16, color: K.adv });
        F.facts(ctx, 640, 110, 270, [['1 agent', '0.125'], ['4 agents', '2.375'], ['10 agents', '13.625']], { title: 'no baseline, off the chart', size: 15, lh: 30 });
      });
      fade(ctx, W(p, 5), () => {
        tx(ctx, 'agent 1 plays 1 with chance 0.9, agent 2 with ½; reward 1 only for (1, 0)', 480, 60, { size: 16 });
        seg(ctx, 340, 90, 340, 290, C.GREY_B);
        [['baseline V', 0.0333, K.val], ['counterfactual baseline', 0.0617, K.adv], ['best baseline of the others’ actions', 0.0041, C.WHITE]].forEach(([l, v, c], i) => { const y = 125 + 62 * i; tx(ctx, l, 325, y, { size: 16, align: 'right', color: c }); rect(ctx, 340, y - 16, v * 6500, 32, c); mono(ctx, v.toFixed(4), 352 + v * 6500, y, { size: 17, color: c, align: 'left' }); });
        tx(ctx, 'variance of one sample; all three have the same mean gradient', 480, 325, { size: 16 });
        tx(ctx, 'in 2,000 random two-agent games the counterfactual baseline lost to V in 42 percent', 480, 378, { size: 16, color: K.hi });
      });
    }, { st: 0 });
    s.step('**Who earned the reward?** Four agents choose 0 or 1, and the team gets the number of ones. Agent 1 wants to learn from the common reward whether its own 1 was good.');
    s.step('Without a baseline agent 1 multiplies its score by the whole reward, 3 in this toss. Most of that number was made by the others.', t => go(t, L, 1));
    s.step('The plain baseline is the mean reward V = 2. The noise is centred, and it is still the noise of three other coins. With bad luck agent 1 is told that its 1 was a mistake.', t => go(t, L, 2));
    s.step('**The counterfactual baseline** keeps the others’ actions and averages over agent 1’s own. Here it is 2.5, and the difference is +½ for a 1 and −½ for a 0, whatever the others did.', t => go(t, L, 3));
    s.step('Exact variances for teams of 1 to 10. With V the variance grows with every agent added. With the counterfactual baseline it is 0 in this additive game.', t => go(t, L, 4));
    s.step('**No free lunch.** It removes the noise of the others and does not choose the best baseline for the agent’s own randomness. In this game the plain baseline has the smaller variance.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 8: PSRO on rock, paper, scissors (Figure 5.7)
  (function psro() {
    const s = new Scene('#s-psro', { width: 660, height: 470, code: { title: 'PSRO, Section 5.3.8.1', lang: 'py',
      lines: [['1', 'P_1 = {rock};  P_2 = {paper}'], ['2', 'repeat:'], ['3', '    M = returns of all pairs in P_1 × P_2'], ['4', '    σ_1, σ_2 = equilibrium(M)'], ['5', '    for each player i:'], ['6', '        new = best reply to σ of the other'], ['7', '        P_i = P_i ∪ {new}']],
      vars: { P_1: ONE, P_2: TWO, P_i: K.act, σ_1: ONE, σ_2: TWO, σ: K.pol, M: K.rew, new: K.hi } } });
    const N = ['rock', 'paper', 'scissors'], V = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]], T = D.fig57;
    const f3 = v => { const r = Math.round(v * 3), s0 = r < 0 ? '−' : ''; return r % 3 === 0 ? num(r / 3) : `${s0}${Math.abs(r)}/3`; };
    const sets = [[[0], [1]], [[0, 2], [1]], [[0, 2], [0, 1]], [[0, 1, 2], [0, 1]], [[0, 1, 2], [0, 1, 2]]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), [a, b] = sets[k], q = T[k];
      const best = (u) => u.map(v => v > Math.max(...u) - 1e-3);
      table(ctx, { x: 150, y: 130, cw: 82, ch: 62, rows: N, cols: N, v: V, dim: (i, j) => !(a.includes(i) && b.includes(j)), size: 18 });
      tx(ctx, 'generation ' + (k + 1), 330, 26, { size: 18, color: C.WHITE });
      tx(ctx, 'σ_{1}', 440, 116, { size: 17, color: ONE }); tx(ctx, 'value of each', 572, 88, { size: 14.5, color: ONE }); tx(ctx, 'reply of 1', 572, 107, { size: 14.5, color: ONE });
      const B1 = best(q.u1), B2 = best(q.u2);
      [0, 1, 2].forEach(i => {
        mono(ctx, a.includes(i) ? f3(q.x[i]) : 'not in P_{1}', 440, 161 + 62 * i, { size: a.includes(i) ? 18 : 13, color: a.includes(i) ? ONE : C.GREY_C, font: a.includes(i) ? 'mono' : 'sans' });
        mono(ctx, f3(q.u1[i]), 572, 161 + 62 * i, { size: 18, color: B1[i] ? K.hi : C.GREY_A });
        mono(ctx, b.includes(i) ? f3(q.y[i]) : 'not in P_{2}', 191 + 82 * i, 345, { size: b.includes(i) ? 18 : 13, color: b.includes(i) ? TWO : C.GREY_C, font: b.includes(i) ? 'mono' : 'sans' });
        mono(ctx, f3(q.u2[i]), 191 + 82 * i, 384, { size: 18, color: B2[i] ? K.hi : C.GREY_A });
      });
      tx(ctx, 'σ_{2}', 125, 345, { size: 17, color: TWO });
      tx(ctx, 'replies of 2', 132, 384, { size: 14.5, color: TWO, align: 'right' });
      tx(ctx, 'yellow: best replies', 540, 345, { size: 15, color: K.hi });
      tx(ctx, 'exploitability of σ: ' + (q.e === 0 ? '0' : q.e === 0.5 ? '½' : '1'), 330, 438, { size: 17, color: K.adv });
    }, { st: 0 });
    s.step('The run of Figure 5.7. Player 1 knows only rock, player 2 only paper. The game among known policies has one cell. The best reply to paper is scissors. Player 2’s best reply to rock is paper, which it has.', { hl: ['1', '3', '4', '6'], tok: ['P_1', 'P_2', 'new'], watch: { P_1: 'R', P_2: 'P' }, trace: '' });
    s.step('Scissors has joined. In the game with two rows player 1 puts all weight on it. Now rock is the best reply for player 2.', { hl: ['4', '6', '7'], tok: ['σ_1', 'new', 'P_i'], watch: { P_1: 'R, S', P_2: 'P' }, trace: '' }, t => go(t, L, 1));
    s.step('The 2 by 2 game has a mixed equilibrium, 2/3 on rock and 1/3 on the other policy for both. Against it paper wins 2/3 for player 1. The exploitability falls to ½.', { hl: ['3', '4', '6'], tok: ['M', 'σ_1', 'σ_2', 'new'], watch: { P_1: 'R, S', P_2: 'R, P' }, trace: '' }, t => go(t, L, 2));
    s.step('Player 1 knows all three now. Against 1/3 rock and 2/3 paper its best replies are paper and scissors with +1/3. Rock would lose 2/3 on average, and the survey’s table prints R here.', { hl: ['4', '6'], tok: ['σ_2', 'new'], watch: { P_1: 'R, P, S', P_2: 'R, P' }, trace: '' }, t => go(t, L, 3));
    s.step('Scissors joins for player 2, the game among policies is the full game, and both mixtures are the equilibrium. No reply wins anything, so PSRO may stop.', { hl: ['4', '6'], tok: ['σ_1', 'σ_2'], watch: { P_1: 'R, P, S', P_2: 'R, P, S' }, trace: '' }, t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: three ways to choose the opponent
  (function oracle() {
    const s = new Scene('#s-oracle', { height: 460 });
    const O = D.oracle, SELF = K.bad, FP = K.off, PS = K.model;
    const A = F.axes({ x: 90, y: 50, w: 540, h: 310, xr: [1, 50], yr: [0, 1], xt: [1, 10, 20, 30, 40, 50], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'round (one new policy for each player)', ylab: 'exploitability', ylabDx: 46 });
    const Z = F.axes({ x: 90, y: 50, w: 540, h: 310, xr: [1, 15], yr: [0, 1], xt: [1, 3, 5, 7, 9, 11, 13, 15], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'round (one new policy for each player)', ylab: 'exploitability', ylabDx: 46 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, W(p, 0), () => {
        tx(ctx, 'each round: find a best reply to an opponent. Which opponent?', 480, 60, { size: 17 });
        [['self-play', 'the newest policy', SELF], ['fictitious play', 'the average of all policies so far', FP], ['PSRO', 'the equilibrium of the game among all policies so far', PS]].forEach(([a, b, c], i) => { const y = 120 + 78 * i; panel(ctx, 140, y, 680, 58, { color: c, fill: c, fillAlpha: 0.1 }); tx(ctx, a, 165, y + 29, { size: 18, color: c, align: 'left', bold: true }); tx(ctx, b, 350, y + 29, { size: 16, align: 'left' }); });
        tx(ctx, 'game: Kuhn poker as a 64 by 64 matrix, exact best replies', 480, 390, { size: 16, color: K.hi });
      });
      const one = (B, n, key, c, w) => F.polyline(ctx, B, O[key].slice(0, n).map((v, i) => [i + 1, v]), c, { width: w });
      fade(ctx, only(p, [1, 2, 3]), () => {
        A.draw(ctx); one(A, 50, 'selfOne', SELF, 1.6);
        fade(ctx, G(p, 2), () => F.polyline(ctx, A, O.fpCurve, FP, { width: 3 })); fade(ctx, G(p, 3), () => F.polyline(ctx, A, O.psroCurve, PS, { width: 3 }));
        tx(ctx, 'self-play, one run', 660, 110, { size: 16, color: SELF, align: 'left' }); fade(ctx, G(p, 2), () => tx(ctx, 'fictitious play, 30 starts', 660, 150, { size: 16, color: FP, align: 'left' })); fade(ctx, G(p, 3), () => tx(ctx, 'PSRO, 100 starts, 15 rounds', 660, 190, { size: 16, color: PS, align: 'left' }));
        fade(ctx, W(p, 1), () => lines(ctx, ['200 random starts, 50 rounds:', 'never below 0.16'], 660, 250, { size: 16, lh: 28 })); fade(ctx, W(p, 2), () => lines(ctx, ['round 50: 0.037', 'round 1,000: 0.0068'], 660, 250, { size: 16, lh: 28, font: 'mono' })); fade(ctx, W(p, 3), () => lines(ctx, ['exactly 0 for the first time', 'in round 4 to 11,', 'median 7'], 660, 250, { size: 16, lh: 28 }));
      });
      fade(ctx, W(p, 4), () => { Z.draw(ctx); one(Z, 15, 'psroOne', PS, 3); O.psroOne.slice(0, 15).forEach((v, i) => dot(ctx, Z.X(i + 1), Z.Y(v), PS, 4)); lines(ctx, ['one run of PSRO'], 660, 110, { size: 16, color: PS }); lines(ctx, ['it can rise on the way:', 'at least once in 141', 'of 200 starts', '', 'here once more after a 0:', 'the small game can have', 'several equilibria'], 660, 160, { size: 16, lh: 28 }); });
      fade(ctx, W(p, 5), () => {
        tx(ctx, 'random 20 by 20 zero-sum games, mean exploitability, two batches of 20 games', 480, 60, { size: 16 });
        const R = [['round', 'self-play', 'fictitious play', 'PSRO'], ['5', '1.85, 1.81', '0.88, 0.93', '0.98, 1.01'], ['10', '1.84, 1.83', '0.63, 0.63', '0.45, 0.44'], ['20', '1.95, 1.83', '0.44, 0.47', '0, 0'], ['40', '1.95, 1.76', '0.31, 0.33', '0, 0']];
        R.forEach((r, i) => r.forEach((c, j) => tx(ctx, c, [180, 350, 550, 750][j], 115 + 46 * i, { size: i ? 17 : 16, font: i ? 'mono' : 'sans', color: i ? (j ? C.WHITE : C.GREY_A) : [C.GREY_A, SELF, FP, PS][j] })));
        tx(ctx, 'after 5 rounds PSRO is not ahead, after 10 it is', 480, 385, { size: 17, color: K.hi });
      });
    }, { st: 0 });
    s.step('Three methods share one loop: add a best reply, repeat. They differ in the opponent that the reply is aimed at.');
    s.step('**Self-play against the newest policy** chases its own tail. Every reply is aimed at one policy and is itself the next target. The exploitability jumps up and down without a trend.', t => go(t, L, 1));
    s.step('**Fictitious play** aims at the average. The average changes less and less, and its exploitability falls slowly. In two-player zero-sum games it is known to converge to 0.', t => go(t, L, 2));
    s.step('**PSRO** solves the game among the policies found so far and aims at that mixture. On Kuhn poker it reaches an exact equilibrium after a handful of the 64 policies.', t => go(t, L, 3));
    s.step('The guarantee is about the end and not about the way. With an exact solver and exact replies a finite game must end, because every round without an equilibrium adds a new policy. So stop at the first 0.', t => go(t, L, 4));
    s.step('The order holds on random games too, from round 10 on. Remember the price. A PSRO round fills in the returns of all pairs of policies and solves a game. Fictitious play needs only an average.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 10: reach probabilities and counterfactual values
  (function reach() {
    const s = new Scene('#s-reach', { height: 480 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), X = [230, 590];
      fade(ctx, only(p, [0, 1, 2, 3, 4]), () => {
        node(ctx, 410, 44, 'deal', { r: 24, color: C.GREY_B, size: 14, font: 'sans' });
        [['J', 'Q', 2], ['K', 'Q', -2]].forEach(([a, b, u], i) => {
          const x = X[i];
          link(ctx, 410, 44, x, 124, { r1: 24, r2: 24, color: k === 1 ? K.state : C.GREY_B }); mono(ctx, '1/6', (410 + x) / 2 + (i ? 26 : -26), 72, { size: 16, color: k === 1 ? K.state : C.GREY_A });
          node(ctx, x, 124, a, { r: 24, color: ONE, size: 17 }); tx(ctx, 'player 1', x + (i ? 40 : -40), 124, { size: 14.5, color: ONE, align: i ? 'left' : 'right' });
          link(ctx, x, 124, x, 224, { r1: 24, r2: 24, color: k === 1 ? K.state : ONE }); tx(ctx, 'bet  ½', x + (i ? 12 : -12), 170, { size: 16, color: k === 1 ? K.state : ONE, align: i ? 'left' : 'right' });
          node(ctx, x, 224, b, { r: 24, color: TWO, size: 17 });
          [['fold', -1, -64], ['call', u, 64]].forEach(([t, v, dx], j) => { const on = (k === 2 && j) || (k === 3 && !j); link(ctx, x, 224, x + dx, 316, { r1: 24, r2: 18, color: on ? K.hi : TWO, width: on ? 3.4 : 2 }); tx(ctx, t, x + dx * 0.55 + (j ? 24 : -24), 266, { size: 15, color: K.act }); panel(ctx, x + dx - 24, 302, 48, 32, { color: on ? K.hi : K.rew, fill: K.rew, fillAlpha: 0.14 }); mono(ctx, num(v), x + dx, 318, { size: 18, color: K.rew }); });
        });
        ctx.save(); ctx.setLineDash([7, 5]); ctx.strokeStyle = TWO; ctx.lineWidth = 2; F.rrect(ctx, 180, 194, 460, 60, 28); ctx.stroke(); ctx.restore();
        tx(ctx, 'one set: Qb', 410, 212, { size: 14.5, color: TWO });
        fade(ctx, k >= 1 ? G(p, 1) : 0, () => X.forEach((x, i) => mono(ctx, '1/12', x + (i ? -54 : 54), 236, { size: 16, color: K.state })));
        const box = (y, l, v, c) => { tx(ctx, l, 716, y, { size: 15, align: 'left', color: c }); mono(ctx, v, 940, y, { size: 17, align: 'right', color: c }); };
        fade(ctx, G(p, 1), () => { tx(ctx, 'reach', 828, 60, { size: 16, color: K.state }); box(92, 'others, each node', '1/12', K.state); box(120, 'player 2 herself', '1', C.GREY_A); });
        fade(ctx, G(p, 2), () => { tx(ctx, 'counterfactual values', 828, 168, { size: 16, color: K.val }); box(200, 'call', '0', K.val); });
        fade(ctx, G(p, 3), () => { box(228, 'fold', '−1/6', K.val); box(256, 'v, mean under ½, ½', '−1/12', K.val); });
        fade(ctx, G(p, 4), () => { tx(ctx, 'regret', 828, 304, { size: 16, color: K.adv }); box(336, 'call', '+1/12', K.adv); box(364, 'fold', '−1/12', K.adv); });
      });
      const f = ['gold: what player 2 wins; both cards dealt, player 1 has bet', '1/6 for the deal × ½ for the bet, the same for both nodes', 'call: 1/12 · 2 + 1/12 · (−2) = 0', 'fold: 1/12 · (−1) + 1/12 · (−1) = −1/6', 'regret = value of the action − v'][k];
      if (f) fade(ctx, W(p, k), () => tx(ctx, f, 410, 420, { size: 17, color: K.hi }));
      fade(ctx, W(p, 5), () => {
        tx(ctx, 'player 1 with the queen: she must check first to get into the set Qcb', 480, 60, { size: 17 });
        const xs = [110, 330, 550], ys = 160;
        [['Q', ONE], ['J or K', TWO], ['Qcb', ONE]].forEach(([l, c], i) => node(ctx, xs[i], ys, l, { r: 34, color: c, size: 16 }));
        link(ctx, xs[0], ys, xs[1], ys, { r1: 34, r2: 34, color: ONE, width: 2.6 }); link(ctx, xs[1], ys, xs[2], ys, { r1: 34, r2: 34, color: TWO, width: 2.6 }); tx(ctx, 'check', 220, ys - 20, { size: 15, color: ONE }); tx(ctx, 'bet', 440, ys - 20, { size: 15, color: TWO });
        vec(ctx, 590, ys, 640, ys - 34, K.act); vec(ctx, 590, ys, 640, ys + 34, K.act); tx(ctx, 'call', 664, ys - 36, { size: 15, color: K.act }); tx(ctx, 'fold', 664, ys + 36, { size: 15, color: K.act });
        [['own reach', 'P(check)', ONE], ['reach of the others', 'deal × P(bet) of player 2', K.state]].forEach(([a, b, c], i) => { tx(ctx, a, 330, 260 + 36 * i, { size: 17, color: c, align: 'right' }); tx(ctx, b, 360, 260 + 36 * i, { size: 17, align: 'left' }); });
        tx(ctx, 'if she never checks, own reach is 0, and the set still gets correct regrets', 480, 370, { size: 17, color: K.hi });
      });
    }, { st: 0 });
    s.step('**One information set of Kuhn poker.** Player 2 holds the queen and player 1 has bet. Player 2 cannot tell whether she faces the jack or the king. All policies are still uniform.');
    s.step('**Reach probabilities.** What brought us here splits in two factors: the moves of the player who decides, and everything else, including the deal. Player 2 has not moved yet, so her factor is 1.', t => go(t, L, 1));
    s.step('**Counterfactual value** (5.58): the return after an action, weighted by the reach of the others and added over the nodes. A call wins 2 against the jack and loses 2 against the king.', t => go(t, L, 2));
    s.step('Folding loses 1 at both nodes. The current policy mixes the two evenly, so the set is worth v = −1/12, equation (5.59).', t => go(t, L, 3));
    s.step('**Regret** (5.60): how much better an action would have been than the current mixture. Call +1/12, fold −1/12. It is an advantage, weighted by how often the others allow the situation.', t => go(t, L, 4));
    s.step('**Why “counterfactual”?** The player’s own reach is left out on purpose, as if she had tried to get here. Otherwise a set that she avoids today would never be improved, and she could not learn that it was worth going.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: CFR, the first iterations
  (function match() {
    const s = new Scene('#s-match', { width: 660, height: 480, code: { title: 'Counterfactual regret minimisation', lang: 'py',
      lines: [['1', 'R = S = 0 for all sets and actions'], ['2', 'for k = 1, 2, ...:'], ['3', '    π[s] = R⁺[s] / sum(R⁺[s])'], ['4', '    q, own = walk(tree, π)'], ['5', '    v[s] = Σ_a π[s, a] * q[s, a]'], ['6', '    R[s, a] += q[s, a] - v[s]'], ['7', '    S[s, a] += own[s] * π[s, a]'], ['8', 'return S[s] / sum(S[s])']],
      vars: { R: K.adv, S: C.WHITE, π: K.pol, q: K.val, v: K.val, own: K.state } } });
    const rows = [['player 1 opens', ['J', 'Q', 'K'], 'bet', ONE], ['player 1 after check, bet', ['Jcb', 'Qcb', 'Kcb'], 'call', ONE], ['player 2 after a check', ['Jc', 'Qc', 'Kc'], 'bet', TWO], ['player 2 after a bet', ['Jb', 'Qb', 'Kb'], 'call', TWO]];
    const I = D.cfr.its, avg = D.cfr.avg;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), reg = k === 1 || k === 3, it = [0, 0, 1, 1, 2, 2][k];
      ['jack', 'queen', 'king'].forEach((c, j) => tx(ctx, c, 285 + 145 * j, 40, { size: 16 }));
      rows.forEach(([name, sets, act, c], i) => {
        const y = 88 + 92 * i;
        tx(ctx, name, 14, y, { size: 14.5, color: c, align: 'left' }); tx(ctx, (reg ? 'regret of: ' : 'chance of: ') + act, 14, y + 22, { size: 14.5, align: 'left' });
        sets.forEach((q, j) => {
          const x = 230 + 145 * j;
          if (reg) { const v = I[it].R[q][1], w = v * 110; seg(ctx, x + 55, y - 16, x + 55, y + 16, C.GREY_B); rect(ctx, x + 55 + Math.min(0, w), y - 12, Math.abs(w), 24, K.adv); mono(ctx, (v > 0 ? '+' : '') + fx(v, 3), x + 55, y + 30, { size: 15, color: K.adv }); }
          else { const v = k === 5 ? avg[q] : I[it].play[q][1]; panel(ctx, x, y - 12, 110, 24, { color: C.GREY_D, radius: 3 }); rect(ctx, x, y - 12, 110 * v, 24, k === 5 ? C.WHITE : K.pol, 0.7); mono(ctx, fx(v, k === 5 ? 3 : Number.isInteger(v * 2) ? 1 : 3), x + 55, y + 30, { size: 15, color: k === 5 ? C.WHITE : K.pol }); }
        });
      });
      tx(ctx, ['iteration 1: everything uniform', 'regrets after iteration 1', 'iteration 2: positive regret gets all the weight', 'summed regrets after iteration 2', 'iteration 3: two actions share where both regrets are positive', 'average policy after 10,000 iterations'][k], 330, 458, { size: 16, color: K.hi });
    }, { st: 0 });
    s.step('All twelve information sets of Kuhn poker. A bar shows the chance of the second action, bet or call. CFR starts with uniform policies.', { hl: ['1', '2', '3'], tok: ['R', 'π'], watch: { k: 1 }, trace: '' });
    s.step('One walk through the tree gives the regrets of all sets. Betting looks good everywhere against a uniform opponent. Calling with the jack is the only call to regret.', { hl: ['4', '5', '6'], tok: ['q', 'v', 'R'], watch: { k: 1 }, trace: 'R[Qb, call] = 0 − (−1/12) = 1/12' }, t => go(t, L, 1));
    s.step('**Regret matching** (5.62): play in proportion to positive regret. After one iteration each set has one action with positive regret, so the policy is deterministic. Player 1 now bets with every card.', { hl: ['3'], tok: ['π', 'R'], watch: { k: 2 }, trace: '' }, t => go(t, L, 2));
    s.step('The opponent has changed in the same way, and the lessons change. Betting the jack against this player 2 is a mistake. Its summed regret stays at 0.125, and that of checking, not shown, rises to 0.208.', { hl: ['4', '5', '6'], tok: ['q', 'v', 'R'], watch: { k: 2 }, trace: '' }, t => go(t, L, 3));
    s.step('Iteration 3. When player 1 opens, both actions now have positive sums and share the weight. The policies go on swinging like this.', { hl: ['3'], tok: ['π', 'R'], watch: { k: 3 }, trace: '' }, t => go(t, L, 4));
    s.step('**The average after 10,000 iterations** is close to an equilibrium: the jack bluffs with 0.21, the king bets 0.61, about three times as often, and player 2 bluffs and calls with about 1/3.', { hl: ['7', '8'], tok: ['S', 'own', 'π'], watch: { k: '10,000' }, trace: '' }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 12: average and current
  (function averages() {
    const s = new Scene('#s-average', { height: 470 });
    const Q = D.kuhn, A = F.axes({ x: 110, y: 40, w: 560, h: 340, xr: [1, 10000], yr: [1e-3, 1], logx: true, logy: true, xt: [1, 10, 100, 1000, 10000], yt: [1e-3, 1e-2, 0.1, 1], fx: v => ({ 1: '1', 10: '10', 100: '100', 1000: '1,000', 10000: '10,000' }[v]), xlab: 'iterations (logarithmic scale)', ylab: 'exploitability (logarithmic scale)', ylabDx: 62 });
    const V = F.axes({ x: 110, y: 40, w: 560, h: 340, xr: [1, 10000], yr: [-0.1, 0.15], logx: true, xt: [1, 10, 100, 1000, 10000], yt: [-0.1, -0.05, 0, 0.05, 0.1, 0.15], fy: v => fx(v, 2), fx: v => ({ 1: '1', 10: '10', 100: '100', 1000: '1,000', 10000: '10,000' }[v]), xlab: 'iterations (logarithmic scale)', ylab: 'chips won by player 1 per hand', ylabDx: 62 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2]), () => {
        A.draw(ctx); F.polyline(ctx, A, Q.cfrLast, K.pol, { width: 2.2 });
        tx(ctx, 'current policies', 700, 90, { size: 16, color: K.pol, align: 'left' });
        fade(ctx, G(p, 1), () => { F.polyline(ctx, A, Q.cfrAvg, C.WHITE, { width: 3 }); tx(ctx, 'average policies', 700, 124, { size: 16, color: C.WHITE, align: 'left' }); });
        fade(ctx, W(p, 1), () => lines(ctx, ['0.0257 after 100', '0.0073 after 1,000', '0.0023 after 10,000', '', 'slope −0.52'], 700, 180, { size: 16, lh: 28, font: 'mono' }));
        fade(ctx, W(p, 2), () => { [0, 1].forEach(b => F.polyline(ctx, A, Q['sampled' + b].map(r => [r[0], r[1]]), K.off, { width: 2.6, dash: b ? [6, 5] : [] })); tx(ctx, 'average, one deal sampled', 700, 158, { size: 16, color: K.off, align: 'left' }); lines(ctx, ['20 seeds, solid', '20 new seeds, dashed', '', 'one iteration visits one', 'of the six deals'], 700, 200, { size: 15, lh: 27 }); });
      });
      fade(ctx, W(p, 3), () => { V.draw(ctx); seg(ctx, V.X(1), V.Y(-1 / 18), V.X(10000), V.Y(-1 / 18), K.hi, { dash: [6, 5] }); tx(ctx, '−1/18', V.X(10000) + 10, V.Y(-1 / 18), { size: 16, color: K.hi, align: 'left' }); F.polyline(ctx, V, Q.value, K.rew, { width: 3 }); lines(ctx, ['average policies', 'against each other'], 700, 110, { size: 16, color: K.rew, lh: 26 }); });
      fade(ctx, only(p, [4, 5]), () => {
        tx(ctx, 'player 1 decides twice: enter or stay out, then left or right', 480, 40, { size: 17 });
        const col = (x, t, c, a, b) => { tx(ctx, t, x, 90, { size: 16, color: c }); node(ctx, x, 140, '1', { r: 20, color: ONE }); node(ctx, x - 55, 230, '1', { r: 20, color: ONE }); panel(ctx, x + 25, 216, 62, 30, { color: C.GREY_C }); tx(ctx, 'out', x + 56, 231, { size: 15 }); [[-55, 230, a, 'enter', -44], [56, 216, 1 - a, 'stay', 44]].forEach(([dx, y, q, l, o]) => { link(ctx, x, 140, x + dx, y, { r1: 20, r2: dx < 0 ? 20 : 2, color: q > 0 ? c : C.GREY_D, width: 1.5 + 3 * q }); mono(ctx, fx(q, 1), x + dx / 2 + o * 0.72, 172, { size: 15, color: c }); });
          [[-105, b], [-5, 1 - b]].forEach(([dx, q], j) => { link(ctx, x - 55, 230, x + dx, 312, { r1: 20, r2: 2, color: q > 0 ? c : C.GREY_D, width: 1.5 + 3 * q }); tx(ctx, j ? 'right' : 'left', x + dx, 326, { size: 15 }); mono(ctx, fx(q, 1), x + dx + (j ? 8 : -8), 275, { size: 15, color: c }); }); };
        col(170, 'iteration 1', K.pol, 1, 1); col(410, 'iteration 2', K.pol, 0, 0);
        fade(ctx, k === 4 ? G(p, 4) : 1, () => col(730, k === 4 ? 'plain mean' : 'weighted by own reach', k === 4 ? K.bad : C.WHITE, 0.5, k === 4 ? 0.5 : 1));
        tx(ctx, k === 4 ? 'reaches “right” in ¼ of the hands; the two policies never did' : 'left ½, out ½: exactly what the two policies did on average', 480, 400, { size: 17, color: k === 4 ? K.bad : K.hi });
      });
    }, { st: 0 });
    s.step('How good are the policies of CFR on Kuhn poker? The current ones do not settle. From iteration 100 on their exploitability stays between 0.15 and 0.33 at the iterations drawn.');
    s.step('**The average converges.** Its exploitability falls roughly like one over the square root of the iterations. In the first few iterations the current policy can be the better one, as at 3 to 5.', t => go(t, L, 1));
    s.step('**Monte Carlo CFR.** Sample one deal per iteration in place of walking all six. The estimates are unbiased, the average still converges, and an iteration costs about a sixth.', t => go(t, L, 2));
    s.step('Played against each other, the average policies pay player 1 a return that settles at −1/18, the known value of the game. The return alone is a weak test: it is close to the value long before the policies are safe.', t => go(t, L, 3));
    s.step('**How to average.** In iteration 1 player 1 enters and goes left. In iteration 2 it stays out, and its plan for the second decision happens to be right. The plain mean of the two tables invents a new behaviour.', t => go(t, L, 4));
    s.step('Weight each policy by the player’s own reach of the set. Iteration 2 never got there, so it has no say about left or right. This is line 7 of the code beside Scene 11, and the survey’s formulas leave it out.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 13: magnetic mirror descent
  (function magnet() {
    const s = new Scene('#s-magnet', { height: 470 });
    const lab = { xlab: 'chance of heads, player 1', ylab: 'chance of heads, player 2' }, S = D.skew, A = square(lab), Q = D.qre;
    const Z = square({ ...lab, xr: [0.35, 0.55], yr: [0.35, 0.55], xt: [0.35, 0.4, 0.45, 0.5, 0.55], yt: [0.35, 0.4, 0.45, 0.5, 0.55] });
    const E = F.axes({ x: 110, y: 50, w: 520, h: 320, xr: [10, 100000], yr: [1e-3, 2], logx: true, logy: true, xt: [10, 100, 1000, 10000, 100000], yt: [1e-3, 1e-2, 0.1, 1], fx: v => ({ 10: '10', 100: '100', 1000: '1,000', 10000: '10,000', 100000: '100,000' }[v]), xlab: 'updates (logarithmic scale)', ylab: 'exploitability, policies of the moment (log)', ylabDx: 62 });
    const H = F.axes({ x: 110, y: 50, w: 520, h: 320, xr: [1, 10000], yr: [1e-3, 1], logx: true, logy: true, xt: [1, 10, 100, 1000, 10000], yt: [1e-3, 1e-2, 0.1, 1], fx: v => ({ 1: '1', 10: '10', 100: '100', 1000: '1,000', 10000: '10,000' }[v]), xlab: 'iterations (logarithmic scale)', ylab: 'exploitability (logarithmic scale)', ylabDx: 62 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 2]), () => {
        frame(ctx, A); star(ctx, A, 0.4, 0.4);
        fade(ctx, W(p, 0), () => F.polyline(ctx, A, S.none.path.slice(0, 201), K.bad, { width: 1.8 }));
        fade(ctx, W(p, 2), () => { F.polyline(ctx, A, S.fixed.path, K.model, { width: 2.4 }); dot(ctx, A.X(Q[2][1]), A.Y(Q[2][2]), K.model, 5); });
        dot(ctx, A.X(0.8), A.Y(0.5), K.pol, 7);
      });
      fade(ctx, W(p, 0), () => { table(ctx, { x: 610, y: 100, cw: 92, ch: 60, rows: ['heads', 'tails'], cols: ['heads', 'tails'], v: [[2, -1], [-1, 1]] }); lines(ctx, ['equilibrium: heads with 2/5, both', '', 'red: mirror descent, α = 0, η = 0.1,', '200 updates'], 540, 255, { size: 16, lh: 28 }); });
      fade(ctx, W(p, 1), () => {
        tx(ctx, 'one state, two actions, α = 0.5, η = 1', 480, 40, { size: 16 });
        const cols = [['old policy π_{k}', [0.7, 0.3], K.pol, 1], ['values q', [0, 1], K.val, 1], ['magnet ρ', [0.5, 0.5], K.model, 1], ['new policy', D.update, C.WHITE, 1]];
        cols.forEach(([t, v, c], i) => { const x = 90 + 215 * i; tx(ctx, t, x + 65, 90, { size: 17, color: c }); seg(ctx, x, 300, x + 130, 300, C.GREY_B); v.forEach((q, j) => { rect(ctx, x + 10 + 60 * j, 300 - 150 * q, 48, 150 * q, c); mono(ctx, fx(q, i === 3 ? 3 : 1), x + 34 + 60 * j, 300 - 150 * q - 14, { size: 16, color: c }); math(ctx, `a_{${j + 1}}`, x + 34 + 60 * j, 320, { size: 16 }); }); });
        math(ctx, 'π_{k+1} ∝ [ π_{k} · ρ^{αη} · e^{ηq} ]^{1/(1+αη)}', 480, 385, { size: 22 });
      });
      fade(ctx, W(p, 2), () => lines(ctx, ['violet: α = 0.2, η = 0.1', '', 'it stops at (0.418, 0.387),', 'the quantal response equilibrium', '', 'exploitability 0.032, not 0'], 545, 110, { size: 17, lh: 32 }));
      fade(ctx, W(p, 3), () => {
        frame(ctx, Z); clipTo(ctx, Z, () => F.polyline(ctx, Z, [[0.4, 0.4], ...Q.map(r => [r[1], r[2]])], C.GREY_C, { width: 1.6 })); star(ctx, Z, 0.4, 0.4);
        Q.forEach((r, i) => { dot(ctx, Z.X(r[1]), Z.Y(r[2]), K.model, 5.5); });
        [[2, 0, 18], [3, 0, 18], [4, 4, 18], [5, 10, -16]].forEach(([i, dx, dy]) => tx(ctx, `α = ${Q[i][0]}`, Z.X(Q[i][1]) + dx, Z.Y(Q[i][2]) + dy, { size: 14.5, color: K.model }));
        tx(ctx, 'Nash', Z.X(0.4) - 8, Z.Y(0.4) - 20, { size: 14.5, color: K.hi });
        F.facts(ctx, 560, 90, 300, Q.map(r => [`α = ${r[0]}`, r[3].toFixed(3)]), { title: 'exploitability of the QRE', titleColor: K.model, size: 15, lh: 28 });
      });
      fade(ctx, W(p, 4), () => {
        E.draw(ctx); [['none', K.bad], ['only alpha falls', K.act], ['fixed', K.model], ['both fall, quarter step', K.val, [6, 5]], ['both fall', K.val]].forEach(([n, c, dash]) => F.polyline(ctx, E, S[n].e, c, { width: 2, dash: dash || [] }));
        [['α = 0', K.bad], ['α = 1/√k, η = 0.1', K.act], ['α = 0.2, η = 0.1', K.model], ['α = η = 1/√k', K.val], ['dashed: η = 0.25/√k', K.val]].forEach(([l, c], i) => tx(ctx, l, 665, 80 + 32 * i, { size: 16, color: c, align: 'left' }));
        lines(ctx, ['stable near the QRE only for', 'η < 2α/(c² − α²), c² ≈ 1.44:', 'a weak magnet needs', 'small steps'], 665, 250, { size: 15.5, lh: 27 });
      });
      fade(ctx, W(p, 5), () => {
        H.draw(ctx); const U = D.kuhn; F.polyline(ctx, H, U.cfrLast, C.GREY_C, { width: 1.6 }); F.polyline(ctx, H, U.cfrAvg, C.WHITE, { width: 2.6 }); F.polyline(ctx, H, U.mmdFixed, K.model, { width: 2.8 }); F.polyline(ctx, H, U.mmdFall, K.val, { width: 2.8 });
        [['CFR, current', C.GREY_B], ['CFR, average', C.WHITE], ['MMD, last policy, α = η = 0.2', K.model], ['MMD, last policy, both fall', K.val]].forEach(([l, c], i) => tx(ctx, l, 655, 90 + 34 * i, { size: 15.5, color: c, align: 'left' }));
        lines(ctx, ['α = 1/√k, η = 4/√k: the best', 'of 24 pairs at iteration 1,000;', '4 of the 24 beat CFR there,', 'which has nothing to tune'], 655, 250, { size: 15.5, lh: 27 });
      });
      const f = ['', '', '', '', '', 'Kuhn poker, one deterministic run each'][k]; if (f) fade(ctx, W(p, k), () => tx(ctx, f, 480, 446, { size: 16, color: K.hi }));
    }, { st: 0 });
    s.step('Matching pennies with a prize of 2 for two heads. The equilibrium moves away from the middle, to heads with 2/5. The softmax version of gradient ascent, α = 0, spirals outward as before.');
    s.step('**Magnetic mirror descent** (5.64) multiplies three things: the old policy, which limits the step, the exponential of the values, and a magnet policy. The outer power keeps the balance.', t => go(t, L, 1));
    s.step('With a magnet of strength α = 0.2 the policies themselves come to rest. They rest beside the Nash equilibrium, at a point where each plays a softmax of its values with temperature 0.2.', t => go(t, L, 2));
    s.step('**The price of the magnet.** For large α the resting point is near the middle. For small α it comes close to the Nash equilibrium. Its exploitability shrinks with α.', t => go(t, L, 3));
    s.step('So let α fall. If only α falls, the magnet becomes too weak for the step size and the spiral returns. If both fall like 1/√k, the exploitability swings and drifts down: 0.035 after 10,000 updates and 0.015 after 100,000. The fixed magnet stays at 0.032. A step four times smaller, dashed, gave 0.072 and 0.069.', t => go(t, L, 4));
    s.step('The same update at every information set of Kuhn poker. With both constants falling and well chosen, the last policy is as good as the average of CFR or better, and nothing has to be averaged. For the update applied set by set the authors observed convergence and had no proof.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 14: Algorithm 20
  (function search() {
    const s = new Scene('#s-search', { width: 660, height: 460, code: { title: 'Algorithm 20, MMDS (order corrected)', lang: 'py',
      lines: [['1', 'q = N = 0 for each action'], ['2', 'repeat until the budget is used:'], ['3', '    s ~ P(s | h)            # belief'], ['4', '    for a in actions:'], ['5', '        G = return of a rollout from (s, a)'], ['6', '        q[a] += G;  N[a] += 1'], ['7', 'q[a] = q[a] / N[a]'], ['8', 'return U(π(h), q)           # (5.70)']],
      vars: { q: K.val, N: C.GREY_A, s: K.state, G: K.rew, π: K.pol, U: K.pol, h: K.state, a: K.act } } });
    const A = F.axes({ x: 90, y: 50, w: 520, h: 290, xr: [0.6, 1600], yr: [0, 1], logx: true, xt: [1, 10, 100, 1000], yt: [0, 0.25, 0.5, 0.75, 1], fx: v => ({ 1: '1', 10: '10', 100: '100', 1000: '1,000' }[v]), xlab: 'search budget, rollouts per action', ylab: 'chance of bet after the update', ylabDx: 46 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        node(ctx, 330, 50, 'Q', { r: 26, color: TWO, size: 18 }); tx(ctx, 'player 2, after a check', 375, 50, { size: 16, color: TWO, align: 'left' });
        [['J', '3/4', 150], ['K', '1/4', 510]].forEach(([c, b, x], i) => {
          link(ctx, 330, 50, x, 140, { r1: 26, r2: 24, color: k === 1 ? K.hi : K.state, dash: [6, 5] }); node(ctx, x, 140, c, { r: 24, color: ONE, size: 17 });
          fade(ctx, G(p, 1), () => mono(ctx, b, x + (i ? 48 : -48), 140, { size: 19, color: K.state }));
          fade(ctx, k >= 2 ? G(p, 2) : 0, () => { [['check', i ? '−1' : '+1'], ['bet', i ? '+1 or −2' : '+1 or +2']].forEach(([a, r], j) => { const xx = x + (j ? 66 : -66); vec(ctx, x + (j ? 12 : -12), 162, xx, 216, K.act); tx(ctx, a, xx, 232, { size: 15, color: K.act }); mono(ctx, r, xx, 256, { size: 16, color: K.rew }); }); });
        });
      });
      fade(ctx, W(p, 0), () => lines(ctx, ['blueprint: uniform, except that player 1', 'opens with a bet 1/4 with J, 3/4 with K', '', 'which card does player 1 hold?', 'check or bet?'], 175, 215, { size: 16, lh: 32 }));
      fade(ctx, W(p, 1), () => { math(ctx, 'P(J | check) = (¾) / (¾ + ¼) = ¾', 330, 250, { size: 20, color: K.state }); tx(ctx, 'both cards were equally likely before', 330, 295, { size: 16 }); });
      fade(ctx, W(p, 2), () => { tx(ctx, 'after a bet the blueprint of player 1 folds or calls, ½ each', 330, 310, { size: 16 }); });
      fade(ctx, W(p, 3), () => { math(ctx, 'q[check] = ¾ · 1 + ¼ · (−1) = 0.5', 330, 315, { size: 19, color: K.val }); math(ctx, 'q[bet] = ¾ · 1.5 + ¼ · (−0.5) = 1.0', 330, 355, { size: 19, color: K.val }); });
      fade(ctx, W(p, 4), () => {
        tx(ctx, 'uniform magnet, α = 0.1, η = 1', 330, 40, { size: 16 }); [['blueprint', 0.5, C.GREY_B], ['after the search', 0.6117, K.pol]].forEach(([t, v, c], i) => { const x = 130 + 230 * i; tx(ctx, t, x + 80, 90, { size: 16, color: c }); seg(ctx, x, 280, x + 160, 280, C.GREY_B); [1 - v, v].forEach((q, j) => { rect(ctx, x + 14 + 72 * j, 280 - 200 * q, 60, 200 * q, c); mono(ctx, fx(q, i ? 3 : 1), x + 44 + 72 * j, 280 - 200 * q - 14, { size: 16, color: c }); tx(ctx, j ? 'bet' : 'check', x + 44 + 72 * j, 300, { size: 15, color: K.act }); }); });
        math(ctx, 'P(bet) = 1 / (1 + e^{−0.5/1.1}) = 0.612', 330, 360, { size: 19 });
      });
      fade(ctx, W(p, 5), () => {
        A.draw(ctx); seg(ctx, A.X(0.6), A.Y(0.6117), A.X(1600), A.Y(0.6117), K.pol, { dash: [6, 5] }); tx(ctx, 'exact 0.612', A.X(300), A.Y(0.6117) - 26, { size: 15, color: K.pol });
        D.search.out.forEach(r => { seg(ctx, A.X(r[0]), A.Y(r[3]), A.X(r[0]), A.Y(r[4]), C.WHITE, { width: 5 }); dot(ctx, A.X(r[0]), A.Y(r[1]), K.pol, 6); });
        tx(ctx, 'dot: mean of 300 searches, bar: the middle 90 percent', 350, 420, { size: 15 });
      });
    }, { st: 0 });
    s.step('**Think before you act.** A blueprint policy is given, and it is player 2’s turn with the queen after a check. The search improves the policy at this one information set.', { hl: ['1', '2'], tok: ['q', 'N'], watch: {}, trace: '' });
    s.step('**Belief.** The hidden card must be drawn from its distribution given what was seen. Player 1 checks more often with the jack in this blueprint, so a check makes the jack likelier.', { hl: ['3'], tok: ['s', 'h'], watch: { 'P(J)': '3/4', 'P(K)': '1/4' }, trace: '' }, t => go(t, L, 1));
    s.step('**Rollouts.** Try each action in the sampled state and play the hand to its end with the blueprint. The gold numbers are the possible returns of player 2.', { hl: ['4', '5', '6'], tok: ['a', 'G', 'q', 'N'], watch: {}, trace: '' }, t => go(t, L, 2));
    s.step('Average the returns. With many rollouts the averages approach these exact values. Betting the queen is better against this blueprint.', { hl: ['7'], tok: ['q', 'N'], watch: { q: '0.5, 1.0' }, trace: '' }, t => go(t, L, 3));
    s.step('**One small update** in place of a jump to the best action. The step is the MMD update with these values. A greedy search would always bet here, and an opponent can prepare for a policy without chance.', { hl: ['8'], tok: ['U', 'π', 'q'], watch: { q: '0.5, 1.0' }, trace: '' }, t => go(t, L, 4));
    s.step('With one rollout per action the result is close to noise. With 1,000 it is within about 0.01 of the exact update in nine out of ten searches.', { hl: ['2', '8'], tok: ['q'], watch: {}, trace: '' }, t => go(t, L, 5));
    s.done();
  })();
})();
