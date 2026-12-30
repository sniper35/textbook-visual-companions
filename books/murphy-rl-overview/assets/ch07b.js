/* Murphy RL overview, Chapter 7, Sections 7.5 to 7.8: the animated scenes. Numbers come from ch07b-data.js (checks/ch07b_checks.py).
 *
 * Every scene has one drawing layer whose only moving property is `st`, the step number, and each step sends it to its own whole number. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, G, W, tx, fade, seg, vec, dot, node, link, panel, facts } = F;
  const D = window.CH07B;
  const near = p => Math.round(p.st);
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'mono', size: 14 }, o));
  const math = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const fx = (v, k = 2) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');
  const num = v => String(v).replace('-', '−');
  const rect = (ctx, x, y, w, h, color, a = 0.78) => { ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore(); };
  const frame = (ctx, x, y, w, h, color, width = 2.6) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.strokeRect(x, y, w, h); ctx.restore(); };
  const DIR = [[0, -1], [0, 1], [-1, 0], [1, 0]];                        // U D L R as (dx, dy)
  const head = (ctx, p, list) => { const k = near(p); if (list[k]) fade(ctx, W(p, k), () => tx(ctx, list[k], 480, 22, { size: 15, color: C.GREY_A })); };

  // ------------------------------------------------------------------ the four rooms
  const RM = D.rooms, CELL = RM.cells, IDX = {};
  CELL.forEach(([r, c], i) => { IDX[`${r},${c}`] = i; });
  const HALL = Object.fromEntries(Object.entries(RM.halls).map(([k, [r, c]]) => [k, IDX[`${r},${c}`]]));
  /* o: { x, y, cs, shade(i) -> 0..1, color, tint(i) -> color or null, ring: [[i, color]], label: { i: text } } */
  function rooms(ctx, o) {
    const s = o.cs, n = 11;
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const i = IDX[`${r},${c}`], x = o.x + c * s, y = o.y + r * s;
      if (i == null) { rect(ctx, x, y, s, s, C.GREY_D, 1); continue; }
      const t = o.tint && o.tint(i);
      if (t) rect(ctx, x + 1, y + 1, s - 2, s - 2, t, 0.3);
      if (o.shade) rect(ctx, x + 1, y + 1, s - 2, s - 2, o.color || K.val, 0.05 + 0.8 * F.clamp(o.shade(i)));
      frame(ctx, x + 0.5, y + 0.5, s - 1, s - 1, '#2a2f3a', 1);
    }
    frame(ctx, o.x, o.y, n * s, n * s, C.GREY_C, 1.5);
    (o.ring || []).forEach(([i, col]) => frame(ctx, o.x + CELL[i][1] * s + 2, o.y + CELL[i][0] * s + 2, s - 4, s - 4, col, 3));
  }
  const at = (o, i) => [o.x + (CELL[i][1] + 0.5) * o.cs, o.y + (CELL[i][0] + 0.5) * o.cs];
  const arrow = (ctx, x, y, a, l, color) => { const [ux, uy] = DIR[a]; vec(ctx, x - ux * l, y - uy * l, x + ux * l, y + uy * l, color, { width: 2, head: 7 }); };

  // ------------------------------------------------------------------ Scene 1: one option
  (function option() {
    const s = new Scene('#s-option', { height: 530 });
    const g = { x: 30, y: 56, cs: 40 }, O = RM.opts[0], start = new Set(O.start), one = D.one, corner = IDX['0,0'];
    const B = F.axes({ x: 545, y: 120, w: 370, h: 230, xr: [0, 40], yr: [0, 0.15], xt: [0, 10, 20, 30, 40], yt: [0, 0.05, 0.1, 0.15], fy: v => v.toFixed(2), xlab: 'duration in steps', ylab: 'probability', ylabDx: 50 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      head(ctx, p, ['four rooms, 104 cells, four hallways', 'the option “go to the north hallway”', 'when it stops', 'one execution', 'all executions from the corner', 'what the planner needs to know']);
      rooms(ctx, Object.assign({}, g, {
        tint: i => (k === 1 && start.has(i) ? K.state : k === 2 && !(start.has(i) && i !== HALL.W) ? K.bad : null),
        ring: k === 0 ? Object.values(HALL).map(i => [i, K.hi]) : k === 2 ? [[HALL.N, K.hi], [HALL.W, K.hi]] : k >= 4 ? [[HALL.N, K.hi], [HALL.W, K.hi]] : [[HALL.N, K.hi]],
      }));
      if (k >= 1) fade(ctx, k === 3 ? 0.35 : 1, () => O.start.forEach(i => arrow(ctx, ...at(g, i), O.pi[i], 10, K.pol)));
      fade(ctx, W(p, 0), () => {
        const [x, y] = at(g, corner); dot(ctx, x, y, C.WHITE, 7);
        facts(ctx, 510, 90, 420, [['the chosen move happens with', '2/3', K.act], ['each of the other three with', '1/9'], ['into a wall', 'stay'], ['discount γ', '0.9'], ['reward on entering the goal', '1', K.rew]], { title: 'Four rooms, drawn from memory', size: 15, lh: 32 });
      });
      fade(ctx, W(p, 1), () => facts(ctx, 510, 90, 420, [['initiation set I (blue)', '26 cells', K.state], ['subpolicy π (arrows)', 'one move per cell', K.pol], ['termination β', 'when to stop', C.GREY_A]], { title: 'An option is a triple (I, π, β)', size: 15, lh: 32 }));
      fade(ctx, W(p, 2), () => facts(ctx, 510, 90, 420, [['inside the room', 'β = 0, go on'], ['everywhere else (red)', 'β = 1, stop', K.bad], ['a slip into the west hallway', 'also stops it']], { title: 'Termination', size: 15, lh: 32 }));
      fade(ctx, W(p, 3), () => {
        const pts = one.path.map(i => at(g, i));
        pts.slice(1).forEach(([x, y], j) => seg(ctx, ...pts[j], x, y, K.hi, { width: 3.4 }));
        pts.forEach(([x, y]) => dot(ctx, x, y, K.hi, 4)); dot(ctx, ...pts[0], C.WHITE, 7);
        facts(ctx, 510, 90, 420, [['start', 'corner'], ['steps taken', String(one.path.length - 1), C.WHITE], ['fewest to get there', '7'], ['ends in', 'north hallway', K.hi]], { title: 'One run, random seed 0', size: 15, lh: 32 });
      });
      fade(ctx, only(p, [4]), () => {
        B.draw(ctx);
        one.dur.forEach((v, i) => rect(ctx, B.X(i + 1) - 3.4, B.Y(v), 6.8, B.y + B.h - B.Y(v), K.model));
        tx(ctx, `mean ${fx(one.mean, 1)} steps`, 780, 150, { size: 15, color: C.WHITE });
        tx(ctx, `ends in the north hallway: ${fx(100 * one.N, 2)} percent`, 730, 430, { size: 15, color: K.hi });
      });
      fade(ctx, W(p, 5), () => {
        facts(ctx, 510, 90, 420, [['T_{γ}(north | corner)', fx(one.TN, 4), K.model], ['T_{γ}(west | corner)', fx(one.TW, 4), K.model], ['sum of the row', fx(one.TN + one.TW, 4), C.WHITE], ['reward R on the way', '0', K.rew]], { title: 'The model of the option in the corner', size: 15, lh: 32 });
        F.wrap(ctx, 'An entry adds up γ^{k} times the chance to stop there after k steps. The row sums to the average of γ^{k}, and not to 1.', 520, 300, 400, { size: 15 });
      });
    }, { st: 0 });
    s.step('A maze with four rooms. The yellow cells are the hallways. A move goes where it should with probability 2/3 and in one of the other three directions otherwise.');
    s.step('**An option.** It has a set of cells where it may start (blue: the upper left room and its west hallway) and a policy, here the best way to the north hallway.', t => go(t, L, 1));
    s.step('**Termination.** β is the chance of stopping in a cell. This option stops as soon as it is outside the room, so also if a slip pushes it into the wrong hallway.', t => go(t, L, 2));
    s.step(`Run it from the corner. Slips and bumps included, this run takes ${one.path.length - 1} steps. For the level above, all of them are one decision.`, t => go(t, L, 3));
    s.step('The duration is random. We computed its distribution exactly. It is not geometric: no run can end before step 6, and this only by slipping into the wrong hallway.', t => go(t, L, 4));
    s.step('For planning, the whole distribution shrinks to a few numbers per start cell: a reward and a discounted chance for each place where the option can stop.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: the model by hand
  (function model() {
    const s = new Scene('#s-model', { width: 660, height: 420, code: { title: 'T_γ(door | s) for “walk to the door”', lang: 'py',
      lines: [['1', 'x[door] = 1'], ['2', 'for s in (2, 1, 0):'], ['3', '    # x = γ*(p*x[s+1] + (1-p)*x)'], ['4', '    x[s] = γ*p*x[s+1] / (1 - γ*(1-p))'], ['5', 'V(s) = R(s) + x[s] * V(door)']], vars: { x: K.model, γ: K.hi, s: K.state, V: K.val, R: K.rew } } });
    const x = D.corridor.x, X = i => 90 + 160 * i, val = [x[2], x[1], x[0], 1];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      for (let i = 0; i < 3; i++) link(ctx, X(i), 150, X(i + 1), 150, { r1: 30, r2: 30, color: K.act, label: '½', size: 17, font: 'math' });
      for (let i = 0; i < 3; i++) { ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.8; ctx.beginPath(); ctx.arc(X(i), 104, 17, 0.75 * Math.PI, 2.25 * Math.PI); ctx.stroke(); ctx.restore(); math(ctx, '½', X(i), 72, { color: C.GREY_B }); }
      ['0', '1', '2', 'door'].forEach((n, i) => node(ctx, X(i), 150, n, { r: 30, size: 16, color: i === 3 ? K.hi : K.state, width: k >= 1 && k <= 3 && i === 3 - k ? 4 : 2 }));
      tx(ctx, 'x: discounted chance of getting to the door', 330, 214, { size: 14.5, color: K.model });
      val.forEach((v, i) => { const on = i === 3 ? 1 : G(p, 3 - i); if (on < 1) fade(ctx, 1 - on, () => mono(ctx, '?', X(i), 246, { size: 17, color: C.GREY_C })); fade(ctx, on, () => mono(ctx, i === 3 ? '1' : fx(v, 3), X(i), 246, { size: 17, color: K.model })); });
      fade(ctx, W(p, 4), () => facts(ctx, 90, 288, 480, [['multi-time model: average of γ^{k}', fx(x[2], 3), K.model], ['expected-length model: γ to the average k, γ^{6}', fx(D.corridor.elm[2], 3), K.off]], { size: 15, lh: 34 }));
      fade(ctx, W(p, 5), () => facts(ctx, 90, 288, 480, [['value of the door', '10', K.val], ['reward on the way', '0', K.rew], [`value of cell 0 = 0 + ${fx(x[2], 3)} · 10`, fx(10 * x[2], 2), K.val]], { size: 15, lh: 32 }));
    }, { st: 0 });
    s.step('Three cells and a door. Each step succeeds with probability ½, γ = 0.9. How much is one unit of value at the door worth in each cell?', { hl: ['1'], tok: ['x'], watch: {} });
    s.step('In the last cell, one step is taken. Half the time the door is reached, half the time we are where we were. Solve for x: 0.45 / 0.55 = 0.818.', { hl: ['2', '3', '4'], tok: ['x', 'γ', 's'], watch: { s: 2 }, trace: '0.45 * 1 / 0.55 = 0.818' }, t => go(t, L, 1));
    s.step('One cell earlier the same factor applies again.', { hl: ['4'], tok: ['x', 'γ', 's'], watch: { s: 1 }, trace: '0.818 * 0.818 = 0.669' }, t => go(t, L, 2));
    s.step('And again. The option that walks the whole corridor has the single number 0.548 for “from cell 0 to the door”.', { hl: ['4'], tok: ['x', 'γ', 's'], watch: { s: 0 }, trace: '0.818 * 0.669 = 0.548' }, t => go(t, L, 3));
    s.step('The average duration is 6 steps. The **expected-length model** (7.37) uses γ to that power, 0.531. It is easier to learn, and never larger than the truth, because γ^{k} is convex in k.', { hl: [], tok: [], watch: {}, trace: '' }, t => go(t, L, 4));
    s.step('With the model in hand, three slow steps are one backup of Bellman’s equation. If the door is worth 10, cell 0 is worth 5.48.', { hl: ['5'], tok: ['V', 'R', 'x'], watch: {}, trace: '0 + 0.548 * 10 = 5.48' }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: planning, sweep by sweep
  (function sweeps() {
    const s = new Scene('#s-sweeps', { height: 540 }), Q = D.plan.hall, SW = [0, 1, 2, 3, 4, 5, 10, 13, 20, 30, 40], show = [1, 2, 3, 5, 30];
    const a = { x: 40, y: 66, cs: 36 }, b = { x: 524, y: 66, cs: 36 };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), n = show[k], j = SW.indexOf(n);
      tx(ctx, 'moves only', 238, 44, { size: 16, color: K.act }); tx(ctx, 'moves and eight hallway options', 722, 44, { size: 16, color: K.pol });
      tx(ctx, `after ${n} sweep${n > 1 ? 's' : ''}`, 480, 18, { size: 16, color: C.WHITE });
      [[a, 'A'], [b, 'AH']].forEach(([g, key]) => {
        rooms(ctx, Object.assign({}, g, { shade: i => Math.sqrt(Q[`h${key}0`][j][i]), ring: [[Q.goal, K.rew]] }));
        tx(ctx, `cells with a value above 0: ${Q[`h${key}0`][j].filter(v => v > 0).length} of 103`, g.x + 198, 484, { size: 15 });
        tx(ctx, `largest error ${fx(Q[`e${key}0`][n], 4)}`, g.x + 198, 510, { size: 15, color: K.adv });
      });
    }, { st: 0 });
    s.step('Value iteration from V = 0. The goal is the east hallway (gold frame), and green shows V on a square-root scale. After one sweep, moves know about the neighbours of the goal. Options have informed both rooms that touch it.');
    s.step('Two sweeps. With moves the news has travelled two cells. With options it has crossed the next hallways too, and only the goal itself has no value, because the episode is over there.', t => go(t, L, 1));
    s.step('Three sweeps. On the right only accuracy is left to gain. On the left most of the maze is still dark.', t => go(t, L, 2));
    s.step(`Five sweeps. With options the largest error is just below 0.01 (${fx(Q.eAH0[5], 5)}). With moves alone that takes ${Q.A0[1]} sweeps.`, t => go(t, L, 3));
    s.step('Thirty sweeps, and the eye sees no difference. Both sets of choices contain the moves, so both plans end at the same optimal values V*.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: the starting point matters
  (function above() {
    const s = new Scene('#s-above', { height: 470 }), Q = D.plan.hall;
    const A = F.axes({ x: 80, y: 60, w: 480, h: 320, xr: [0, 40], yr: [0, 1], xt: [0, 10, 20, 30, 40], yt: [0, 0.25, 0.5, 0.75, 1], fy: v => v.toFixed(2), xlab: 'sweeps', ylab: 'largest error of V', ylabDx: 54 });
    const pts = k => Q[k].slice(0, 41).map((v, i) => [i, v]);
    const L = F.layer(s, (ctx, p) => {
      A.draw(ctx);
      fade(ctx, only(p, [0, 3]), () => { F.polyline(ctx, A, pts('eA0'), K.act); F.polyline(ctx, A, pts('eAH0'), K.pol); });
      fade(ctx, only(p, [1, 2]), () => { F.polyline(ctx, A, pts('eA1'), K.act, { width: 5 }); F.polyline(ctx, A, pts('eAH1'), K.pol, { width: 2.4, dash: [8, 7] }); });
      F.legend(ctx, 300, 82, [{ label: 'moves only', color: K.act }, { label: 'moves and options', color: K.pol, dash: near(p) === 1 || near(p) === 2 ? [6, 4] : null }], { vertical: true, size: 14, rowH: 24 });
      const row = (k, t) => facts(ctx, 600, 90, 330, [['moves only', String(Q[`A${k}`][1]), K.act], ['moves and options', String(Q[`AH${k}`][1]), K.pol]], { title: t, size: 15, lh: 34 });
      fade(ctx, W(p, 0), () => row(0, 'sweeps to an error of 0.01, from V = 0'.replace(', from V = 0', '')));
      fade(ctx, W(p, 1), () => row(1, 'sweeps to an error of 0.01'));
      fade(ctx, W(p, 2), () => { math(ctx, 'max over A ∪ H  ≥  max over A', 765, 120, { size: 19 }); F.wrap(ctx, 'From below, a larger maximum is closer to V*. From above, it is farther away or equal.', 612, 170, 310, { size: 15 }); });
      fade(ctx, W(p, 3), () => { const th = v => String(v).replace(/\B(?=(\d{3})+$)/g, ','); facts(ctx, 600, 90, 330, [['one sweep, moves', th(Q.cost.A), K.act], ['one sweep, both', th(Q.cost.AH), K.pol], ['all 28 sweeps, moves', th(D.bill.A), K.act], ['all 5 sweeps, both', th(D.bill.AH), K.pol], ['building the options', th(D.bill.build), K.bad]], { title: 'products of two numbers', size: 15, lh: 32 }); });
    }, { st: 0 });
    s.step('The same plan as error curves. Starting from V = 0, below the true values, options cut the number of sweeps from 28 to 5.');
    s.step('Now start from V = 1 everywhere, above all true values. The two curves coincide. The options do nothing.', t => go(t, L, 1));
    s.step('The reason is one line. More choices make the maximum in a backup larger or equal. That helps while the values are too small and can never help while they are too large.', t => go(t, L, 2));
    s.step('Back at V = 0, count the work. A sweep over moves and options takes more products, but far fewer sweeps are needed. The bill for building the option models comes on top.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: a restricted set of choices
  (function restrict() {
    const s = new Scene('#s-restrict', { height: 540 }), Q = D.plan.room, H = D.plan.hall;
    const a = { x: 40, y: 66, cs: 36 }, b = { x: 524, y: 66, cs: 36 }, c0 = IDX['0,0'];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), P = k === 0 ? H : Q;
      tx(ctx, k === 3 ? 'moves and options: value V*' : 'moves: value V*', 238, 44, { size: 16, color: K.act }); tx(ctx, 'hallway options only', 722, 44, { size: 16, color: K.pol });
      tx(ctx, k === 0 ? 'goal: the east hallway' : 'goal: a cell inside the lower right room', 480, 18, { size: 16, color: K.rew });
      [[a, P.V], [b, P.VH]].forEach(([g, V]) => {
        rooms(ctx, Object.assign({}, g, { shade: i => Math.sqrt(V[i]), ring: [[P.goal, K.rew], ...(k === 2 ? [[HALL.S, K.hi], [HALL.E, K.hi]] : [])] }));
        const [x, y] = at(g, c0); dot(ctx, x, y, C.WHITE, 5);
        tx(ctx, `value of the corner cell (white dot): ${fx(V[c0], 4)}`, g.x + 198, 486, { size: 15 });
      });
      fade(ctx, W(p, 3), () => tx(ctx, `sweeps from V = 0 to an error of 0.01: ${Q.A0[1]} with moves, ${Q.AH0[1]} with moves and options`, 480, 516, { size: 15, color: C.WHITE }));
      fade(ctx, W(p, 1), () => tx(ctx, `options only keep ${fx(100 * Q.ratio[1], 0)} percent of the value of the corner`, 480, 516, { size: 15, color: K.bad }));
    }, { st: 0 });
    s.step('Take the moves away and plan with the eight options alone. For a goal in a hallway almost nothing is lost: 0.0927 against 0.0931 in the corner. The options were made for hallways.');
    s.step('Move the goal into a room. No option aims at it. The agent can only cross the room from door to door and hope for a slip into the goal, which happens in 5 or 6 of 100 crossings.', t => go(t, L, 1));
    s.step('The agent has to shuttle between the two yellow hallways of the goal’s room. The plan is the best one **for this set of options**, and it is a poor one for the task.', t => go(t, L, 2));
    s.step('Keep the moves beside the options and the optimum is back, still in fewer sweeps than with moves alone. The price is a larger set to choose from in every cell.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: manager and worker
  (function feudal() {
    const s = new Scene('#s-feudal', { height: 370 }), cs = 84, X = c => 36 + (c + 0.5) * cs, Y = r => 80 + (r + 0.5) * cs, mud = c => c >= 2 && c <= 4;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      head(ctx, p, ['the task: −1 for each step, −5 more in mud', 'the manager says: go to the door', 'who sees which reward', 'the manager uses three subgoals']);
      for (let r = 0; r < 3; r++) for (let c = 0; c < 7; c++) { if (r === 1 && mud(c)) rect(ctx, X(c) - cs / 2, Y(r) - cs / 2, cs, cs, K.bad, 0.3); frame(ctx, X(c) - cs / 2, Y(r) - cs / 2, cs, cs, C.GREY_D, 1); }
      [2, 3, 4].forEach(c => tx(ctx, 'mud', X(c), Y(1) + 27, { size: 14, color: K.bad }));
      const route = (pts, color) => { pts.slice(1).forEach((q, i) => vec(ctx, X(pts[i][1]), Y(pts[i][0]), X(q[1]), Y(q[0]), color, { width: 4, head: 13 })); };
      fade(ctx, W(p, 0), () => route([[1, 0], [0, 0], [0, 6], [1, 6]], K.val));
      fade(ctx, only(p, [1, 2]), () => route([[1, 0], [1, 6]], K.act));
      fade(ctx, W(p, 3), () => { route([[1, 0], [0, 0], [0, 6], [1, 6]], K.act); [[0, 0, '1'], [0, 6, '2'], [1, 6, '3']].forEach(([r, c, n]) => { dot(ctx, X(c), Y(r) - 2, '#000', 15); node(ctx, X(c), Y(r) - 2, n, { r: 15, color: K.model, fillAlpha: 0.35, size: 15 }); }); });
      dot(ctx, X(0), Y(1), C.WHITE, 8); frame(ctx, X(6) - cs / 2 + 3, Y(1) - cs / 2 + 3, cs - 6, cs - 6, K.hi, 3); tx(ctx, 'door', X(6), Y(1) + 28, { size: 14, color: K.hi });
      const box = (st, title, items) => fade(ctx, W(p, st), () => facts(ctx, 650, 110, 290, items, { title, size: 15, lh: 32 }));
      box(0, 'Best flat policy', [['steps', '8'], ['steps in mud', '0'], ['return', '−8', K.rew]]);
      box(1, 'Worker: shortest way', [['steps', '6'], ['steps in mud', '3', K.bad], ['return', '−21', K.rew]]);
      box(2, 'Reward hiding', [['worker: −1 per step', '−6', K.model], ['manager: task reward', '−21', K.rew], ['worker reports mud', 'never', K.bad]]);
      box(3, 'Same worker', [['steps', '1 + 6 + 1'], ['steps in mud', '0'], ['return', '−8', K.rew]]);
    }, { st: 0 });
    s.step('A small task of ours. Walk from the white dot to the door. Every step costs 1 and a step into mud costs 5 more. The best way goes around: return −8.');
    s.step('In a **feudal** hierarchy a manager names a goal and a worker is paid for reaching it. Told to reach the door, a worker that wants to be there soon walks straight through the mud: −21.', t => go(t, L, 1));
    s.step('The worker did its job perfectly. Its reward says nothing about mud. Only the manager sees the task reward. This is **reward hiding**, and it makes the worker reusable for other tasks.', t => go(t, L, 2));
    s.step('The remedy is on the manager’s side: better subgoals. With these three the worker avoids the mud without knowing about it. If the manager could only say “door”, −21 would be the best the pair can do.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: relabelling
  (function relabel() {
    const s = new Scene('#s-relabel', { height: 440 }), X = i => 150 + 130 * i, LL = D.relabel;
    const line = (ctx, y, moves, color, goal, name) => {
      tx(ctx, name, 30, y - 48, { size: 15, align: 'left', color });
      seg(ctx, X(0), y, X(4), y, C.GREY_D, { width: 2 });
      for (let i = 0; i <= 4; i++) { dot(ctx, X(i), y, C.GREY_C, 5); mono(ctx, String(i), X(i), y + 24, { size: 14 }); }
      let x = 0; moves.forEach((m, j) => { if (m) link(ctx, X(x), y, X(x + m), y, { r1: 6, r2: 6, bend: 16 + 8 * m, color, width: 3 }); x += m; });
      dot(ctx, X(x), y, color, 10); ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(X(goal), y, 15, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
    };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      line(ctx, 110, [1, 0], K.off, k >= 2 ? 1 : 4, k >= 2 ? 'the stored moves, with the relabelled subgoal (yellow ring)' : 'stored data: a weak worker, asked for 4 (yellow ring), moves 1, then 0');
      fade(ctx, W(p, 1), () => line(ctx, 260, [2, 2], K.pol, 4, 'the worker of today, asked for 4'));
      fade(ctx, W(p, 2), () => line(ctx, 260, [1, 0], K.pol, 1, 'the worker of today, asked for 1'));
      fade(ctx, W(p, 3), () => {
        tx(ctx, 'log likelihood of the stored moves under the worker of today, for each subgoal g (up to a constant)', 480, 200, { size: 15 });
        for (let g = 0; g <= 4; g++) { const y = 350, h = 45 * -LL[g]; rect(ctx, X(g) - 30, y - 120, 60, h, g === 1 ? K.hi : K.pol, 0.6); mono(ctx, fx(LL[g], 1), X(g), y - 120 + h + 14, { size: 15, color: g === 1 ? K.hi : C.WHITE }); tx(ctx, `g = ${g}`, X(g), 212 + 162 + 22, { size: 14 }); }
        seg(ctx, X(0) - 50, 230, X(4) + 50, 230, C.GREY_C, { width: 1.4 });
      });
      const row = (st, items) => fade(ctx, W(p, st), () => facts(ctx, 200, 340, 560, items, { size: 15, lh: 32 }));
      row(0, [['manager’s record', 'state 0, action “4”, next state 1', C.WHITE]]);
      row(1, [['the record says', '“4” leads to 1', K.bad], ['today', '“4” leads to 4', K.pol]]);
      row(2, [['new record', 'state 0, action “1”, next state 1', C.WHITE], ['true for the worker of today', 'yes', K.pol]]);
    }, { st: 0 });
    s.step('Both levels learn at once. Early in training the manager asked for cell 4, and a weak worker got to cell 1 in the two steps it had. The manager stores this as a transition of its own.');
    s.step('The worker has improved. Asked for 4 it now gets there. The stored transition describes a worker that no longer exists: the manager’s world is **non-stationary**.', t => go(t, L, 1));
    s.step('**HAC**, in the survey’s account, replaces the subgoal by the state that was reached. “Asked for 1, arrived at 1” is what a competent worker does, so the record stays true.', t => go(t, L, 2));
    s.step('**HIRO**, in the original paper, asks which subgoal would make today’s worker repeat the stored moves. Here that is 1 as well. In general the two answers differ.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 8: bottlenecks and skills
  (function bottleneck() {
    const s = new Scene('#s-bottleneck', { height: 520 }), g = { x: 40, y: 50, cs: 40 }, B = D.between, top = Math.max(...B), M = D.mi;
    const order = B.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      rooms(ctx, Object.assign({}, g, { shade: i => (k < 2 ? B[i] / top : 0), color: K.state, ring: k === 1 ? Object.values(HALL).map(i => [i, K.hi]) : [] }));
      fade(ctx, W(p, 0), () => { facts(ctx, 520, 90, 410, [['share of shortest paths', 'shade'], ['largest', fx(order[0][0], 2), K.state], ['median cell', '0.05', K.state]], { title: 'Betweenness of a cell', size: 15, lh: 32 }); });
      fade(ctx, W(p, 1), () => facts(ctx, 520, 90, 410, [['ranks of the four hallways', D.hallrank.join(', '), K.hi], ['first and second', 'their neighbours', K.state], ['out of', '104 cells']], { title: 'Bottlenecks', size: 15, lh: 32 }));
      fade(ctx, W(p, 2), () => {
        const c = at(g, IDX['0,0']);
        [['N', K.pol, 'skill 1'], ['W', K.act, 'skill 2']].forEach(([h, col, n], i) => { const e = at(g, HALL[h]); vec(ctx, c[0], c[1], e[0] - (i ? 0 : 12), e[1] - (i ? 12 : 0), col, { width: 3.4, head: 11 }); frame(ctx, e[0] - 18, e[1] - 18, 36, 36, col, 3); });
        dot(ctx, ...c, C.WHITE, 7);
        facts(ctx, 520, 90, 410, [['skill 1 ends in the north', fx(100 * M.ends[0][0], 2) + ' %', K.pol], ['skill 2 ends in the west', fx(100 * M.ends[1][1], 2) + ' %', K.act], ['I(skill; end state)', fx(M.bits, 2) + ' bit', C.WHITE], ['most possible with two', '1 bit']], { title: 'Two skills that can be told apart', size: 15, lh: 32 });
        F.wrap(ctx, 'If both skills went north the information would be 0. If both ends were useless for every task it would still be 0.99.', 530, 290, 390, { size: 15 });
      });
    }, { st: 0 });
    s.step('Which subgoals are worth having before any task is known? One answer counts shortest paths. The shade shows how many shortest paths between other cells pass through a cell.');
    s.step('The paths squeeze through the doors. The hallways are near the top of the list, though the cells just beside a door score a little higher. A practical method has to merge such neighbours.', t => go(t, L, 1));
    s.step('Another answer needs no subgoals: learn skills whose results can be told apart. That is measured by the **mutual information** between the skill and the state where it ends. Different does not mean useful.', t => go(t, L, 2));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: errors that compound
  (function chain() {
    const s = new Scene('#s-chain', { height: 500 }), Q = D.chain;
    const A = F.axes({ x: 90, y: 190, w: 500, h: 240, xr: [0, 100], yr: [0, 50], xt: [0, 25, 50, 75, 100], yt: [0, 10, 20, 30, 40, 50], xlab: 'length T of the episode', ylab: 'expected steps off the road', ylabDx: 44 });
    const pts = k => Q[k].slice(0, 101).map((v, i) => [i, v]), par = Array.from({ length: 101 }, (_, i) => [i, 0.005 * i * i]);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      for (let i = 0; i < 6; i++) { const x = 90 + 120 * i; if (i < 5) link(ctx, x, 60, x + 120, 60, { r1: 20, r2: 20, color: K.pol }); node(ctx, x, 60, `s_{${i}}`, { r: 20, size: 15 }); }
      const lost = k === 2 || k === 4;
      node(ctx, 390, 134, 'off', { r: 20, size: 14, color: K.bad, font: 'sans' }); link(ctx, 210, 60, 390, 134, { r1: 20, r2: 20, color: K.bad, label: 'ε', labelOff: -14, size: 17, font: 'math' });
      if (k === 3) link(ctx, 390, 134, 570, 60, { r1: 20, r2: 20, color: K.pol, label: 'back', font: 'sans', labelOff: -20, size: 14 });
      else if (k > 0) { ctx.save(); ctx.strokeStyle = K.bad; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(424, 134, 13, -0.75 * Math.PI, 0.75 * Math.PI); ctx.stroke(); ctx.restore(); tx(ctx, 'no idea, stays off', 446, 136, { size: 14, color: K.bad, align: 'left' }); }
      A.draw(ctx);
      if (k >= 1) F.polyline(ctx, A, pts('lost'), K.bad, { width: 3 });
      fade(ctx, only(p, [1, 2, 3, 4]), () => { tx(ctx, 'never finds back', A.X(84), A.Y(33) - 26, { size: 14, color: K.bad, align: 'right' }); });
      fade(ctx, W(p, 2), () => { F.polyline(ctx, A, par, C.GREY_A, { dash: [7, 6], width: 2 }); tx(ctx, 'εT²/2', A.X(92), A.Y(49), { size: 15, color: C.GREY_A, align: 'right' }); });
      fade(ctx, only(p, [3, 4]), () => { F.polyline(ctx, A, pts('knows'), K.pol, { width: 3 }); tx(ctx, 'finds back at once', A.X(62), A.Y(3.6), { size: 14, color: K.pol }); });
      const box = (st, title, items) => fade(ctx, W(p, st), () => facts(ctx, 630, 200, 305, items, { title, size: 15, lh: 32 }));
      box(0, 'The expert', [['steps off the road', '0'], ['the clone errs with', 'ε = 0.01', K.bad]]);
      box(1, 'Expected steps off', [['T = 50', fx(Q.lost[50], 1), K.bad], ['T = 100', fx(Q.lost[100], 1), K.bad], ['ratio', fx(Q.lost[100] / Q.lost[50], 1)]]);
      box(2, 'For small εT', [['exact, T = 10', fx(Q.lost[10], 2), K.bad], ['εT²/2, T = 10', '0.50'], ['bound εT², T = 10', '1.00']]);
      box(3, 'If it can recover', [['T = 50', fx(Q.knows[50], 1), K.pol], ['T = 100', fx(Q.knows[100], 1), K.pol], ['growth', 'εT']]);
      box(4, 'What decides', [['error rate on the road', 'the same'], ['behaviour off it', 'different', K.hi]]);
    }, { st: 0 });
    s.step('The expert drives along the road and never leaves it. The clone copies it almost perfectly: in each step it errs with probability ε = 0.01. Off the road it has seen no data.');
    s.step('One error is enough to be lost for the rest of the episode. An episode twice as long has twice as many chances for the first error **and** more steps left to suffer. The cost grows faster than T.', t => go(t, L, 1));
    s.step('For short episodes the cost follows εT²/2. Theory allows up to εT² for any task with costs between 0 and 1 per step. The curve bends later because no episode can lose more than T.', t => go(t, L, 2));
    s.step('Now the same error rate, but the learner knows what to do off the road and errs there with ε too. The cost is εT: 1 step in 100.', t => go(t, L, 3));
    s.step('The loss measured on the expert’s states is the same for both learners. It does not see the difference, because the expert was never off the road.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 10: DAgger
  (function dagger() {
    const s = new Scene('#s-dagger', { width: 660, height: 480, code: { title: 'DAgger, one round per episode', lang: 'py',
      lines: [['1', 'D = []'], ['2', 'driver = expert'], ['3', 'for round in 1, 2, ...:'], ['4', '    S = states(driver, T=25)'], ['5', '    D += [(s, expert(s)) for s in S]'], ['6', '    π = fit(D)'], ['7', '    driver = π     # cloning: expert']], vars: { D: K.off, S: K.state, π: K.pol, expert: K.model } } });
    const X = x => 90 + 60 * x, R = D.dagger, full = D.road['100'];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), rd = [null, 0, 0, 1, 5, null][k], known = k === 0 ? [] : k === 5 ? [0, 1, 2, 3, 4, 5, 6, 7, 8] : R[rd].known, vis = k === 0 || k === 5 ? null : R[k === 4 ? 5 : rd].visits;
      tx(ctx, 'the road', X(4), 34, { size: 14 });
      for (let i = 0; i < 9; i++) {
        const off = i < 2 || i > 6;
        rect(ctx, X(i) - 28, 50, 56, 70, off ? K.bad : C.GREY_C, off ? 0.28 : 0.22); mono(ctx, num(i - 4), X(i), 136, { size: 14 });
        if (k > 0) { if (known.includes(i)) { if (i === 4) dot(ctx, X(i), 85, K.pol, 7); else vec(ctx, X(i) + (i < 4 ? -14 : 14), 85, X(i) + (i < 4 ? 16 : -16), 85, K.pol, { width: 3, head: 10 }); } else mono(ctx, '?', X(i), 85, { size: 20, color: C.GREY_A }); }
      }
      [0, 1].forEach(i => tx(ctx, 'off', X(i), 108, { size: 13, color: K.bad })); [7, 8].forEach(i => tx(ctx, 'off', X(i), 108, { size: 13, color: K.bad }));
      if (vis) {
        const cnt = Array(9).fill(0); vis.forEach(v => { cnt[v] += 1; });
        seg(ctx, 60, 300, 600, 300, C.GREY_C, { width: 1.3 });
        cnt.forEach((c, i) => { if (c) { rect(ctx, X(i) - 20, 300 - 6 * c, 40, 6 * c, K.state, 0.75); mono(ctx, String(c), X(i), 300 - 6 * c - 11, { size: 14, color: K.state }); } });
        tx(ctx, ['', 'states in round 1, the expert drives', 'states in round 1, the expert drives', 'states in round 2, the learner drives', 'states in round 6, the learner drives'][k], X(4), 322, { size: 14.5, color: K.state });
      }
      const cost = (st, items, title) => fade(ctx, W(p, st), () => facts(ctx, 90, 352, 480, items, { size: 15, lh: 32, title }));
      cost(0, [['wind pushes one step sideways', '30 percent'], ['the learner’s hand slips', '10 percent', K.bad]]);
      cost(1, [['labelled positions', '3 of 9', K.pol]]);
      cost(2, [['steps off the road in 100, exact', fx(R[0].cost, 2), K.bad], ['the expert', '0']]);
      cost(3, [['steps off the road in 100, exact', fx(R[1].cost, 2), K.bad], ['before this round', fx(R[0].cost, 2)]]);
      cost(4, [['steps off the road in 100, exact', fx(R[5].cost, 2), K.bad], ['position −2', 'not visited yet', C.WHITE]]);
      cost(5, [['with every position labelled', fx(full[1], 2), K.pol], ['cloning with endless expert data', fx(full[0], 2), K.bad]]);
    }, { st: 0 });
    s.step('A car on a road with side wind. Nine positions, the outer two on each side are off the road. The expert steers to the middle. The learner is imperfect: one time in ten its hand does something random.', { hl: ['1', '2'], tok: ['D', 'expert'], watch: {} });
    s.step('**Round 1.** The expert drives 25 steps. It never gets farther than one step from the middle, so only three positions get a label. Elsewhere the learner can only guess.', { hl: ['4', '5', '6'], tok: ['S', 'D', 'π', 'expert'], watch: { round: 1 } }, t => go(t, L, 1));
    s.step('This is behaviour cloning. More data from the expert would show the same three positions. The clone slips, arrives at 2 or −2, and drifts.', { hl: ['6'], tok: ['π', 'D'], watch: { round: 1 } }, t => go(t, L, 2));
    s.step('**Round 2.** The learner drives and the expert only says what it would have done. This run visits position 2, which is labelled now. The cost falls.', { hl: ['7', '4', '5', '6'], tok: ['π', 'S', 'D', 'expert'], watch: { round: 2 } }, t => go(t, L, 3));
    s.step('After six rounds of this run, the first of our batch, position −2 has still not come up, and the cost has not moved. DAgger labels what the learner visits, and that is luck.', { hl: ['4', '5', '6'], tok: ['S', 'D', 'π'], watch: { round: 6 } }, t => go(t, L, 4));
    s.step('If every position gets its label in the end, the cost goes to 0.31, which is the price of the slips alone. Cloning stays at 7.33 however many expert episodes it sees.', { hl: [], tok: [], watch: {} }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: many rewards, one expert
  (function irl() {
    const s = new Scene('#s-irl', { height: 520 }), I = D.irl, X = i => 130 + 150 * i;
    const rows = [['goal', '1 for reaching the goal'], ['time', '−1 for every step'], ['shaped', 'goal reward plus shaping'], ['copy', '−1 for not moving right'], ['zero', '0 for everything']];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), jump = k >= 4, shown = [1, 2, 3, 5, 5, 5][k];
      for (let i = 0; i < 4; i++) link(ctx, X(i), 96, X(i + 1), 96, { r1: 26, r2: 26, color: K.pol, width: 3 });
      if (jump) { ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 3; ctx.setLineDash([8, 6]); ctx.beginPath(); ctx.moveTo(X(1) + 10, 70); ctx.quadraticCurveTo((X(1) + X(4)) / 2, 2, X(4) - 18, 72); ctx.stroke(); ctx.restore(); tx(ctx, 'jump', X(2), 28, { size: 15, color: K.hi }); }
      for (let i = 0; i < 5; i++) node(ctx, X(i), 96, i === 4 ? 'goal' : String(i), { r: 26, size: i === 4 ? 14 : 17, color: i === 4 ? K.rew : K.state, font: i === 4 ? 'sans' : 'math' });
      const y0 = 188, dy = 52;
      tx(ctx, 'reward for moving left / right in cell', 415, y0 - 34, { size: 14 });
      [0, 1, 2, 3].forEach(i => tx(ctx, String(i), 330 + 92 * i, y0 - 10, { size: 14, color: K.state }));
      tx(ctx, jump ? 'best in cell 1' : 'moving right is', 800, y0 - 10, { size: 14, color: jump ? K.hi : K.pol });
      rows.forEach(([key, name], j) => {
        if (j >= shown) return;
        const y = y0 + 24 + j * dy, r = I[key].r, b = I[key].new[1];
        fade(ctx, j === shown - 1 || (k === 3 && j === 3) ? G(p, k) : 1, () => {
          panel(ctx, 24, y - 21, 912, 42, { color: C.GREY_D, radius: 6 });
          tx(ctx, name, 40, y, { size: 14.5, align: 'left', color: K.rew });
          r.forEach(([l, q], i) => mono(ctx, `${num(l)} / ${num(q)}`, 330 + 92 * i, y, { size: 13, color: C.WHITE }));
          const t = jump ? (b.length > 1 ? 'anything' : b[0]) : I[key].old[0].length > 1 ? 'optimal (all tie)' : 'optimal';
          tx(ctx, t, 800, y, { size: 15, color: jump ? (b[0] === 'jump' && b.length === 1 ? K.pol : K.bad) : K.pol });
        });
      });
    }, { st: 0 });
    s.step('An expert walks to the right in every cell. Which reward explains it? The obvious one: 1 for reaching the goal and 0 elsewhere, with γ = 0.9.');
    s.step('A second one: every step costs 1 until the goal ends the episode. The same policy is optimal.', t => go(t, L, 1));
    s.step('A third: add γΦ(s′) − Φ(s) to the first, with any numbers Φ that are 0 at the goal. The rewards look wild, even larger for left than for right in cell 2, and the same policy is optimal.', t => go(t, L, 2));
    s.step('A fourth pays for agreeing with the expert, and a fifth pays nothing, so that every policy is optimal. The demonstrations cannot tell the five apart.', t => go(t, L, 3));
    s.step('The difference shows when the world changes. A new action jumps from cell 1 to the goal. Three rewards understand it. The reward “agree with the expert” keeps walking, and the zero reward does not care.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 12: maximum entropy
  (function maxent() {
    const s = new Scene('#s-maxent', { height: 490 }), M = D.maxent, P = { S: [80, 200], A: [240, 100], B: [240, 300], C: [330, 200], G: [470, 200] };
    const use = p => ({ SA: p[0] + p[1], AG: p[0], AC: p[1], SB: p[2] + p[3], BC: p[2], BG: p[3], CG: p[1] + p[2] });
    const toll = { SB: 1, AG: 1, BG: 1 }, names = ['S A G', 'S A C G', 'S B C G', 'S B G'];
    const B = { x: 560, w: 370, y0: 330 };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), T = [null, 0, 2, 4, 4][k], q = T == null ? M.pe : M.trace[T].p, u = use(q);
      Object.entries(u).forEach(([e, v]) => { const a = P[e[0]], b = P[e[1]]; link(ctx, ...a, ...b, { r1: 24, r2: 24, width: 1.5 + 9 * v, color: toll[e] ? K.bad : C.GREY_B, head: 13 }); });
      Object.entries(P).forEach(([n, [x, y]]) => node(ctx, x, y, n, { r: 24, size: 17, color: n === 'G' ? K.rew : K.state }));
      F.legend(ctx, 70, 366, [{ label: 'free road', color: C.GREY_B }, { label: 'toll road', color: K.bad }], { size: 14 });
      tx(ctx, 'width: how often a road is used', 270, 396, { size: 14 });
      const bw = B.w / 4; seg(ctx, B.x, B.y0, B.x + B.w, B.y0, C.GREY_C, { width: 1.4 });
      M.pe.forEach((v, i) => {
        const x = B.x + bw * (i + 0.5);
        rect(ctx, x - 36, B.y0 - 380 * v, 32, 380 * v, K.model, 0.75); mono(ctx, fx(v, 2), x - 20, B.y0 - 380 * v - 11, { size: 13, color: K.model });
        if (T != null) { rect(ctx, x + 4, B.y0 - 380 * q[i], 32, 380 * q[i], K.pol, 0.75); mono(ctx, fx(q[i], 2), x + 20, B.y0 - 380 * q[i] - 11, { size: 13, color: K.pol }); }
        tx(ctx, names[i], x, B.y0 + 20, { size: 14 });
      });
      F.legend(ctx, 610, 80, [{ label: 'expert, ten trips', color: K.model, swatch: true }, { label: 'model (7.44)', color: K.pol, swatch: true }].slice(0, T == null ? 1 : 2), { size: 14 });
      const f = T == null ? null : M.trace[T], txt = [`expert on average: ${fx(M.fe[0], 1)} roads, ${fx(M.fe[1], 1)} tolls`, null, null, null, null][k];
      if (txt) tx(ctx, txt, 745, 392, { size: 15, color: K.model });
      if (f) { tx(ctx, `reward per road ${fx(f.th[0], 2)}, per toll ${fx(f.th[1], 2)}`, 745, 384, { size: 15, color: K.rew }); tx(ctx, `model: ${fx(f.f[0], 2)} roads, ${fx(f.f[1], 2)} tolls; expert: ${fx(M.fe[0], 2)}, ${fx(M.fe[1], 2)}`, 745, 412, { size: 15, color: C.WHITE }); }
      fade(ctx, W(p, 4), () => tx(ctx, 'only two averages were matched, and yet every route has its probability', 480, 456, { size: 15, color: K.hi }));
    }, { st: 0 });
    s.step('Ten trips of an expert who is not consistent. There are four routes from S to G. We describe a route by two features: how many roads it uses and how many of them take a toll.');
    s.step('The model (7.44) gives each route a probability proportional to exp(reward). With all rewards 0 the four routes are equally likely.', t => go(t, L, 1));
    s.step('The gradient of the log-likelihood is the expert’s average features minus the model’s. After ten steps roads and tolls both cost something. The model uses fewer tolls, 0.87, but still 2.50 roads.', t => go(t, L, 2));
    s.step('At the optimum the averages agree: 2.4 roads and 0.8 tolls. The inferred rewards are −1.79 per road and −1.39 per toll.', t => go(t, L, 3));
    s.step('Many distributions over routes have these averages. The model picks the one with the largest entropy, that is, it adds no preference that the features do not show.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 13: directions of the divergence
  (function diverge() {
    const s = new Scene('#s-diverge', { height: 480 }), V = D.div.best;
    const A = F.axes({ x: 70, y: 50, w: 560, h: 330, xr: [-5, 5], yr: [0, 0.9], xt: [-4, -2, 0, 2, 4], yt: [0, 0.2, 0.4, 0.6, 0.8], fx: num, fy: v => v.toFixed(1), xlab: 'steering: left (−) or right (+)', ylab: 'density' });
    const N = (x, m, w) => Math.exp(-0.5 * ((x - m) / w) ** 2) / (w * Math.sqrt(2 * Math.PI)), xs = Array.from({ length: 401 }, (_, i) => -5 + i / 40);
    const exp = xs.map(x => [x, 0.5 * N(x, -2, 0.5) + 0.5 * N(x, 2, 0.5)]), hump = b => xs.map(x => [x, N(x, b.m, b.s)]);
    const L = F.layer(s, (ctx, p) => {
      rect(ctx, A.X(-0.7), A.y, A.X(0.7) - A.X(-0.7), A.h, K.bad, 0.2); tx(ctx, 'tree', A.X(0), A.y + 16, { size: 14, color: K.bad });
      A.draw(ctx); F.polyline(ctx, A, exp, K.model, { width: 3 });
      tx(ctx, 'expert', A.X(-2), A.Y(0.44), { size: 14, color: K.model });
      const one = (st, key, title) => fade(ctx, st, () => { const b = V[key]; F.polyline(ctx, A, hump(b), K.pol, { width: 3 }); facts(ctx, 660, 80, 280, [['mean', fx(b.m, 2), K.pol], ['width', fx(b.s, 2), K.pol], ['divergence', fx(b.v, 2)], ['steers into the tree', fx(100 * b.tree, 1) + ' %', K.bad]], { title, size: 15, lh: 32 }); });
      fade(ctx, W(p, 0), () => facts(ctx, 660, 80, 280, [['left or right', 'half each', K.model], ['steers into the tree', fx(100 * D.div.expert, 1) + ' %', K.bad]], { title: 'The expert', size: 15, lh: 32 }));
      one(W(p, 1), 'forward', 'KL(expert ‖ learner)'); one(W(p, 2), 'reverse', 'KL(learner ‖ expert)'); one(W(p, 3), 'js', 'Jensen-Shannon');
      fade(ctx, W(p, 4), () => { F.polyline(ctx, A, exp, K.pol, { width: 3, dash: [9, 8] }); facts(ctx, 660, 80, 280, [['every divergence', '0', K.pol], ['at the same policy', 'the expert’s', K.model]], { title: 'A learner that can copy both', size: 15, lh: 32 }); });
    }, { st: 0 });
    s.step('A tree stands in the way. The expert passes it on the left half the time and on the right half the time, and almost never drives at it. Our learner can only produce a single hump.');
    s.step('**Expert first**, as in cloning (7.43). Wherever the expert puts mass the learner must too, or pay a lot. The best hump covers both sides, and more than a quarter of it hits the tree.', t => go(t, L, 1));
    s.step('**Learner first.** Now the learner pays for doing what the expert would not do. The best hump sits on one side. The left side is exactly as good. It has lost half of the expert’s behaviour and is safe.', t => go(t, L, 2));
    s.step('**Jensen-Shannon**, the divergence behind GAIL, treats both sides alike. In this example it chooses the wide hump. A symmetric divergence is no guarantee against the tree.', t => go(t, L, 3));
    s.step('If the learner can represent the expert, the directions agree: all are zero at the same policy. The choice of divergence matters when something has to give.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ the river
  const RV = { rows: 4, cols: 6, water: s => s >= 19 && s <= 22, goal: 23, start: 18 };
  function river(ctx, o) {
    const cs = o.cs, X = i => o.x + (i % 6) * cs, Y = i => o.y + Math.floor(i / 6) * cs;
    for (let i = 0; i < 24; i++) {
      const w = RV.water(i), g = i === RV.goal;
      if (w) rect(ctx, X(i) + 1, Y(i) + 1, cs - 2, cs - 2, K.bad, 0.28); else if (g) rect(ctx, X(i) + 1, Y(i) + 1, cs - 2, cs - 2, K.rew, 0.35);
      else if (o.shade) rect(ctx, X(i) + 1, Y(i) + 1, cs - 2, cs - 2, o.color || K.val, 0.04 + 0.7 * F.clamp(o.shade(i)));
      frame(ctx, X(i), Y(i), cs, cs, C.GREY_D, 1);
      if (w) tx(ctx, 'water −1', X(i) + cs / 2, Y(i) + cs / 2, { size: 14, color: K.bad });
      if (g) tx(ctx, 'goal +1', X(i) + cs / 2, Y(i) + cs / 2, { size: 14, color: K.rew });
      if (!w && !g && o.cell) o.cell(i, X(i) + cs / 2, Y(i) + cs / 2);
    }
    frame(ctx, X(RV.start) + 2, Y(RV.start) + 2, cs - 4, cs - 4, C.WHITE, 2.4);
    return { X, Y };
  }

  // ------------------------------------------------------------------ Scene 14: the maximum over what nobody tried
  (function claim() {
    const s = new Scene('#s-claim', { height: 500 }), S = D.set, g = { x: 30, y: 60, cs: 92 }, off = D.offline.detour, odd = 13;
    const val = (ctx, V, pi) => (i, x, y) => { mono(ctx, fx(V[i], 2), x, y - 20, { size: 15, color: C.WHITE }); if (pi && pi[i] >= 0) arrow(ctx, x, y + 14, pi[i], 14, K.pol); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      head(ctx, p, ['a river bank: the exact answer', 'one data set: how often each move was tried', 'one cell of the learned table', 'values and policy that offline Q-learning believes in', 'the same policy in the real world', 'a maximum over tried moves only']);
      if (k === 1 || k === 2) river(ctx, Object.assign({}, g, { cell: (i, x, y) => S.N[i].forEach((n, a) => { const [ux, uy] = DIR[a]; mono(ctx, String(n), x + 28 * ux, y + 27 * uy, { size: 14, color: n ? K.off : K.bad }); }) }));
      else { const [V, pi] = k === 0 ? [D.river.V, D.river.pi] : k === 5 ? [S.Vs, S.pis] : [S.Vn, S.pin]; river(ctx, Object.assign({}, g, { shade: i => V[i], cell: val(ctx, V, pi) })); }
      if (k === 2 || k === 3) frame(ctx, g.x + (odd % 6) * 92 + 3, g.y + 2 * 92 + 3, 86, 86, K.hi, 3.4);
      const box = (st, title, items) => fade(ctx, W(p, st), () => facts(ctx, 610, 70, 325, items, { title, size: 15, lh: 33 }));
      box(0, 'Known here, not to the learner', [['a move works with', '80 percent'], ['discount γ', '0.95'], ['best value at the start', fx(D.river.vstar, 2), K.val], ['value of the data’s policy', fx(D.river.behaviour.detour, 2), K.off]]);
      box(1, '30 episodes of a detour policy', [['moves recorded', String(S.N.flat().reduce((a, b) => a + b, 0)), K.off], ['pairs tried', '66 of 76', K.off], ['tried once', '16'], ['never tried (red 0)', '10', K.bad]]);
      box(2, 'The framed cell', [['up', fx(S.Qn[odd][0], 2), K.val], ['down', S.N[odd][1] ? fx(S.Qn[odd][1], 2) : fx(S.Qn[odd][1], 2) + ' guess', S.N[odd][1] ? K.val : K.bad], ['left', S.N[odd][2] ? fx(S.Qn[odd][2], 2) : fx(S.Qn[odd][2], 2) + ' guess', S.N[odd][2] ? K.val : K.bad], ['right', S.N[odd][3] ? fx(S.Qn[odd][3], 2) : fx(S.Qn[odd][3], 2) + ' guess', S.N[odd][3] ? K.val : K.bad]]);
      box(3, 'At the start', [['claimed value', fx(S.Vn[18], 2), K.bad], ['best possible value', fx(D.river.vstar, 2), K.val]]);
      box(4, 'At the start', [['claimed value', fx(S.Vn[18], 2), K.bad], ['true value', fx(S.tn, 2), K.val], ['100 data sets: claim', fx(off.claim[0], 2), K.bad], ['100 data sets: truth', fx(off.rows.naive[0][0], 2), K.val]]);
      box(5, 'At the start', [['claimed value', fx(S.Vs[18], 2), K.bad], ['true value', fx(S.ts, 2), K.val], ['100 data sets: claim', fx(off.claim_support[0], 2), K.bad], ['best possible value', fx(D.river.vstar, 2), K.val]]);
    }, { st: 0 });
    s.step('Walk from the white frame to the goal without falling into the water. A move works with probability 0.8 and otherwise goes in one of the other directions. The numbers are V*, the arrows an optimal policy.');
    s.step('Thirty episodes of somebody who goes up, along the top and down again, with 30 percent random moves. Each number counts how often a move was tried in a cell. Ten pairs were never tried.', t => go(t, L, 1));
    s.step('A network would give some value to an untried pair too. We simulate that with random guesses between −1 and 1. In the framed cell nobody ever went **left**, and the guess for it is 0.94. It wins the maximum.', t => go(t, L, 2));
    s.step('The maximum goes into the targets of the neighbours, theirs into the next, and the error spreads. Most of the table is optimistic. It claims more at the start than any policy can earn.', t => go(t, L, 3));
    s.step('Follow the arrows in the real world and the truth is negative. Online, the agent would try the move, see what it gives and correct the guess. Offline nobody tells it.', t => go(t, L, 4));
    s.step('Forbid untried moves. The claim is smaller and still too high, because a move that was tried once and went well also looks good. Rare data are a second source of optimism.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 15: one state, every family
  (function families() {
    const s = new Scene('#s-families', { height: 500 }), S = D.state, A = F.axes({ x: 70, y: 70, w: 470, h: 330, xr: [0, 4], yr: [0, 1], xt: [], yt: [0, 0.2, 0.4, 0.6, 0.8, 1], fy: v => v.toFixed(1), ylab: 'value' });
    const y = [0.4, 0.5, 0.7, 0.9], n = [14, 5, 1, 0], X = i => A.X(i + 0.5);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), Q = k === 4 ? S.cql.Q : k === 6 ? S.model : null, pick = [null, 3, 1, null, 1, null, 1][k];
      head(ctx, p, ['one state of a data set', 'no protection', 'policy constraint: enough data or not at all', 'policy constraint: stay close to the data, KL', 'conservative values: CQL', 'in-sample learning: IQL', 'model-based pessimism']);
      A.draw(ctx);
      y.forEach((v, i) => {
        const g = i === 3, faded = (g && k >= 2) || (k === 2 && i === 2);
        fade(ctx, faded ? 0.25 : 1, () => {
          const top = Q && !g ? Q[i] : v;
          if (Q && !g) { ctx.save(); ctx.setLineDash([5, 4]); ctx.restore(); seg(ctx, X(i) - 34, A.Y(v), X(i) + 34, A.Y(v), C.GREY_A, { dash: [6, 5], width: 2 }); }
          rect(ctx, X(i) - 30, A.Y(top), 60, A.y + A.h - A.Y(top), g ? K.bad : K.val, 0.6);
          mono(ctx, fx(top, 2), X(i), A.y + A.h - 16, { size: 15, color: C.WHITE });
          if (pick === i) frame(ctx, X(i) - 33, A.Y(top) - 3, 66, A.y + A.h - A.Y(top) + 3, K.hi, 3);
        });
        tx(ctx, `a_{${i + 1}}`, X(i), 420, { size: 17, font: 'math', color: K.act }); tx(ctx, g ? 'never tried' : `tried ${n[i]} time${n[i] > 1 ? 's' : ''}`, X(i), 444, { size: 14, color: g ? K.bad : K.off });
      });
      const lvl = (st, v, t) => fade(ctx, W(p, st), () => { seg(ctx, A.x, A.Y(v), A.x + A.w, A.Y(v), K.hi, { width: 2.4, dash: [9, 6] }); tx(ctx, t, A.x + A.w - 4, A.Y(v) - 13, { size: 14, color: K.hi, align: 'right' }); });
      lvl(3, S.kl.V, `V = ${fx(S.kl.V, 2)}`); lvl(5, S.iql['0.9'], `V = ${fx(S.iql['0.9'], 2)}`);
      const box = (st, items, title) => fade(ctx, W(p, st), () => facts(ctx, 575, 90, 360, items, { title, size: 15, lh: 32 }));
      box(0, [['a_{1}, a_{2}, a_{3}', 'mean of the targets', K.val], ['a_{4}', 'a guess of the network', K.bad], ['mean over the data', fx(S.mean, 2)]], 'What the learner has');
      box(1, [['V', '0.90', K.bad], ['picks', 'the fourth', K.bad]], 'Maximum over everything');
      box(2, [['V', '0.50', K.val], ['picks', 'the second', K.pol]], 'At least 10 percent of the data');
      box(3, [['P(a_{1})', fx(S.kl.pi[0], 2), K.pol], ['P(a_{2})', fx(S.kl.pi[1], 2), K.pol], ['P(a_{3})', fx(S.kl.pi[2], 2), K.pol], ['P(a_{4})', '0', K.pol]], 'π ∝ π_{b} exp(Q/α), α = 0.1');
      box(4, [['a_{1}', `0.40 → ${fx(S.cql.Q[0], 2)}`, K.val], ['a_{2}', `0.50 → ${fx(S.cql.Q[1], 2)}`, K.val], ['a_{3}', `0.70 → ${fx(S.cql.Q[2], 2)}`, K.val], ['a_{4}', 'no lower limit', K.bad]], 'Q = y − ½α(μ/π_{b} − 1), α = 0.1');
      box(5, [['τ = 0.5: the mean', fx(S.iql['0.5'], 2), K.val], ['τ = 0.9', fx(S.iql['0.9'], 2), K.hi], ['τ = 0.99', fx(S.iql['0.99'], 2), K.val]], 'V: expectile over the data');
      box(6, [['a_{1}: 0.40 − 0.4/√14', fx(S.model[0], 2), K.val], ['a_{2}: 0.50 − 0.4/√5', fx(S.model[1], 2), K.val], ['a_{3}: 0.70 − 0.4/√1', fx(S.model[2], 2), K.val], ['a_{4}', 'worst state', K.bad]], 'Reward minus doubt');
    }, { st: 0 });
    s.step('One state and what is known there. Three moves were tried 14, 5 and 1 times. The fourth was not, and its bar is a guess. What should this state be worth, and what should the policy do?');
    s.step('Q-learning takes the largest bar. It is the guess.', t => go(t, L, 1));
    s.step('**A constraint on the support.** Moves with too small a share of the data do not count. The best of the rest is a_{2}. The threshold is ours to choose.', t => go(t, L, 2));
    s.step('**A constraint on the distance.** With a KL penalty the policy is the data’s policy reweighted by exp(Q/α), as in (7.51). The untried move gets nothing. The move tried once gets a lot at this α.', t => go(t, L, 3));
    s.step('**CQL** lowers a value when the policy wants the move more often than the data show it, and raises it otherwise. The rare a_{3} loses most, a_{1} gains a little. In a table the untried move would sink for ever.', t => go(t, L, 4));
    s.step('**IQL** never asks about a_{4}. Its V is an expectile of the values in the data: at τ = 0.5 the mean, near 1 the largest. The survey does not mention IQL in this section; we add it because it is widely used.', t => go(t, L, 5));
    s.step('**Pessimism in the model.** Subtract from the reward an amount that shrinks with the number of tries. Here a_{2} wins. MOPO works like this, and MOReL sends doubtful pairs to a bad final state.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 16: the expectile
  (function expectile() {
    const s = new Scene('#s-expectile', { height: 450 }), S = D.state, X = v => 110 + 740 * v, Y = 190;
    const beam = (ctx, items, v, tau, label, sc = 190) => {
      seg(ctx, X(0) - 30, Y, X(1) + 30, Y, C.GREY_B, { width: 4 });
      [0, 0.2, 0.4, 0.6, 0.8, 1].forEach(t => { seg(ctx, X(t), Y + 5, X(t), Y + 12, C.GREY_C, { width: 1.4 }); mono(ctx, t.toFixed(1), X(t), Y + 27, { size: 13, color: C.GREY_B }); });
      items.forEach(([q, w, name]) => { const up = q > v, h = sc * w * (up ? tau : 1 - tau); rect(ctx, X(q) - 17, Y - 3 - h, 34, h, up ? K.val : K.off, 0.8); tx(ctx, name, X(q), Y - h - 18, { size: 14, color: up ? K.val : K.off }); });
      ctx.save(); ctx.fillStyle = K.hi; ctx.beginPath(); ctx.moveTo(X(v), Y + 4); ctx.lineTo(X(v) - 13, Y + 60); ctx.lineTo(X(v) + 13, Y + 60); ctx.closePath(); ctx.globalAlpha *= 0.85; ctx.fill(); ctx.restore();
      mono(ctx, `v = ${fx(v, 2)}`, X(v), Y + 76, { size: 16, color: K.hi });
      if (label) tx(ctx, label, 480, 40, { size: 15 });
    };
    const fair = [[0, 0.5, 'pays 0'], [1, 0.5, 'pays 1']], st = [[0.4, 0.7, 'a₁'], [0.5, 0.25, 'a₂'], [0.7, 0.05, 'a₃']].map(([a, b], i) => [a, b, `a_{${i + 1}}`]);
    const L = F.layer(s, (ctx, p) => {
      const line = (k, a, b) => fade(ctx, W(p, k), () => { tx(ctx, a, 480, 330, { size: 16, color: C.WHITE }); if (b) tx(ctx, b, 480, 362, { size: 15 }); });
      fade(ctx, W(p, 0), () => beam(ctx, fair, 0.5, 0.5, 'height of a block: its share of the data times τ or 1 − τ, here τ = 0.5'));
      fade(ctx, W(p, 1), () => beam(ctx, fair, 0.9, 0.9, 'τ = 0.9: blocks above v count nine times as much as blocks below'));
      fade(ctx, W(p, 2), () => beam(ctx, st, S.iql['0.9'], 0.9, 'the state of the last scene, τ = 0.9; blocks drawn 5 times taller than before', 950));
      fade(ctx, W(p, 3), () => beam(ctx, st, S.iql['0.99'], 0.99, 'τ = 0.99; blocks drawn 5 times taller than at first', 950));
      fade(ctx, W(p, 4), () => beam(ctx, [[0, 0.4, 'bet lost'], [0.5, 0.5, 'safe'], [1, 0.1, 'bet won']], 0.6389, 0.9, 'a different state: a safe 0.5, and a bet that wins 1 with chance 0.2; τ = 0.9 over all outcomes', 950));
      line(0, '0.5 · 0.5 · (1 − 0.5) = 0.5 · 0.5 · (0.5 − 0)', 'the two sides balance at the mean');
      line(1, '0.9 · 0.5 · (1 − 0.9) = 0.1 · 0.5 · (0.9 − 0)', 'for a fair 0 or 1 the expectile is τ itself');
      line(2, '0.9 · 0.05 · (0.7 − 0.514) = 0.1 · [0.7 · (0.514 − 0.4) + 0.25 · (0.514 − 0.5)]', 'both sides are 0.0084');
      line(3, `v = ${fx(S.iql['0.99'], 2)}, on its way to 0.70, the best value in the data`);
      line(4, 'v = 0.64, more than either action is worth: 0.5 and 0.2', 'IQL avoids this by averaging over the outcomes of each action first, which gives 0.47');
    }, { st: 0 });
    s.step('An expectile is a balance point. Put a weight at each value: its share of the data, times τ if it lies above the support and 1 − τ if below. At τ = 0.5 the balance is the mean.');
    s.step('At τ = 0.9 the blocks above count more, and the point moves up until the long arm of the light side holds the short arm of the heavy one.', t => go(t, L, 1));
    s.step('The three tried moves of the last scene. The rare a_{3} pulls the point above a_{2}, a little. The untried move does not appear in the calculation at all.', t => go(t, L, 2));
    s.step('Closer to 1 the expectile approaches the largest value in the data. That value is safe from guesses, and not from luck: a_{3} was tried once.', t => go(t, L, 3));
    s.step('A trap: apply the expectile to raw outcomes, and a lucky bet counts like a good action. This is why IQL learns two functions: Q averages over chance, and only then V leans towards the better actions.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 17: luck
  (function luck() {
    const s = new Scene('#s-luck', { height: 480 }), R = D.luck2;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), two = k === 5;
      head(ctx, p, ['the data: safe and bet chosen equally often', 'condition on a return of 10', 'what the condition does to chance', 'condition on a return of 5', 'label with an average instead', 'two such decisions in a row']);
      fade(ctx, only(p, [0, 1, 2, 3, 4]), () => {
        const hot = i => (k === 1 || k === 2 ? i === 1 : k === 3 ? i === 0 : true), O = [[430, 90, 'safe', 'pays 5', '0.5'], [430, 230, 'bet, wins', 'pays 10', '0.1'], [430, 350, 'bet, loses', 'pays 0', '0.4']];
        node(ctx, 80, 220, 's', { r: 26 }); link(ctx, 80, 220, 340, 90, { r1: 26, r2: 0, color: K.act, label: 'safe', font: 'sans', size: 15, labelOff: 22 });
        link(ctx, 80, 220, 230, 290, { r1: 26, r2: 14, color: K.act, label: 'bet', font: 'sans', size: 15, labelOff: -18 }); dot(ctx, 230, 290, C.GREY_A, 12);
        link(ctx, 230, 290, 340, 230, { r1: 12, r2: 0, label: k === 2 ? '1' : '0.2', size: 15, color: k === 2 ? K.bad : C.GREY_B }); link(ctx, 230, 290, 340, 350, { r1: 12, r2: 0, label: k === 2 ? '0' : '0.8', size: 15, labelOff: -16, color: k === 2 ? K.bad : C.GREY_B });
        O.forEach(([x, y, a, b, q], i) => fade(ctx, hot(i) ? 1 : 0.25, () => { panel(ctx, x - 86, y - 30, 200, 60, { color: K.rew, fill: K.rew, fillAlpha: 0.12 }); tx(ctx, `${a}: ${b}`, x + 14, y - 10, { size: 15, color: K.rew }); mono(ctx, `share ${q}`, x + 14, y + 13, { size: 14, color: K.off }); }));
      });
      const box = (st, title, items) => fade(ctx, W(p, st), () => facts(ctx, 590, 110, 345, items, { title, size: 15, lh: 34 }));
      box(0, 'True averages', [['safe', '5', K.val], ['bet: 0.2 · 10', '2', K.val]]);
      box(1, 'The clone asked for 10', [['P(bet | 10)', '1', K.pol], ['it expects', '10', K.bad], ['it earns', '2', K.val]]);
      box(2, 'P(win | bet, return 10)', [['in the data under this condition', '1', K.bad], ['in the world', '0.2', C.WHITE]]);
      box(3, 'The clone asked for 5', [['P(safe | 5)', '1', K.pol], ['it earns', '5', K.val]]);
      box(4, 'Averages as labels', [['every safe trip', '5', K.rew], ['every bet, won or lost', '2', K.rew], ['ask for the largest, 5', 'safe', K.pol]]);
      fade(ctx, W(p, 5), () => {
        const T = [['asked for', 'P(bet first)', 'earns'], ...['20', '15', '10', '5'].map(g => [g, fx(R[g][0], 2), fx(R[g][1], 2)])];
        T.forEach((r, i) => { const y = 100 + 50 * i; if (i) panel(ctx, 180, y - 20, 600, 40, { color: i === 3 ? K.hi : C.GREY_D, radius: 6 }); r.forEach((c, j) => (i ? mono : tx)(ctx, c, 290 + 190 * j, y, { size: i ? 16 : 15, color: i ? [K.rew, K.pol, K.val][j] : C.GREY_A })); });
        tx(ctx, 'two safe choices earn 10', 480, 370, { size: 16, color: C.WHITE }); tx(ctx, 'in a state where no trip had the requested return to go, the model answers with even odds', 480, 404, { size: 14.5 });
      });
    }, { st: 0 });
    s.step('One decision. The safe action pays 5. The bet pays 10 with probability 0.2 and nothing otherwise. Half of the recorded trips chose each.');
    s.step('A **decision transformer** clones the action given the return. A perfect one, asked for the best return in the data, answers: bet. All trips that earned 10 were bets.', t => go(t, L, 1));
    s.step('Among the trips with return 10 the bet always won. The condition has selected lucky dice, and the dice do not listen when the policy is run. The bet still pays 2 on average.', t => go(t, L, 2));
    s.step('Asked for 5, the same model plays safe and earns 5. The request works when the action can bring it about for sure.', t => go(t, L, 3));
    s.step('A repair: replace the return of a trip by an average over the chances it met, so that the label depends on the choice and not on luck. Then “ask for the most” is right again.', t => go(t, L, 4));
    s.step('With two decisions the return to go is updated after the first reward. Asking for the most, 20, earns 5.2. Asking for 10 is best, 8.55, and still below the 10 of playing safe: some trips with return 10 were lucky.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 18: stitching
  (function stitch() {
    const s = new Scene('#s-stitch', { height: 400 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), t1 = k === 0 || k === 1, best = k === 2;
      const e = (a, b, o) => link(ctx, ...a, ...b, Object.assign({ r1: 28, r2: 28, width: 3 }, o)), A = [120, 100], B = [120, 280], M = [330, 190], Lo = [540, 100], Hi = [540, 280];
      e(A, M, { color: best ? K.hi : K.model }); e(B, M, { color: best ? C.GREY_C : K.act }); e(M, Lo, { color: best ? C.GREY_C : K.model }); e(M, Hi, { color: best ? K.hi : K.act });
      [[A, 'A'], [B, 'B'], [M, 'M']].forEach(([q, n]) => node(ctx, ...q, n, { r: 28, size: 18 }));
      [[Lo, '1'], [Hi, '5']].forEach(([q, n]) => node(ctx, ...q, n, { r: 28, size: 18, color: K.rew }));
      const box = (st, title, items) => fade(ctx, W(p, st), () => facts(ctx, 610, 110, 325, items, { title, size: 15, lh: 34 }));
      box(0, 'Two recorded trips', [['purple: A, M', 'earns 1', K.model], ['orange: B, M', 'earns 5', K.act]]);
      box(1, 'Return-conditioned clone in A', [['returns seen from A', '1', K.rew], ['asked for 5', 'no data', K.bad]]);
      box(2, 'Dynamic programming', [['V(M) = max(1, 5)', '5', K.val], ['V(A) = V(M)', '5', K.val]]);
    }, { st: 0 });
    s.step('A second gap, without any chance. One trip begins in A and ends badly, another begins in B and ends well. Both pass through M.');
    s.step('Start in A and ask for 5. No trip from A earned 5, so the model has to answer a question that its data do not contain. It may generalise well or not.', t => go(t, L, 1));
    s.step('Bellman’s equation has no such difficulty. The value of M is learned from both trips, and A inherits it. This is **stitching**: the best policy uses the beginning of one trip and the end of another.', t => go(t, L, 2));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 19: expectimax over programs
  (function aixi() {
    const s = new Scene('#s-aixi', { height: 500 }), Q = D.aixi;
    const prog = [['closed', 'stay pays 0.3', 'press pays 0', 3], ['open', 'stay pays 0.3', 'press pays 1', 6], ['trap', 'stay pays 0.3', 'one press: 0 for ever', 1]];
    const card = (ctx, i, x, o = {}) => { const [n, a, b, len] = prog[i]; panel(ctx, x, 60, 250, 124, { color: o.dead ? C.GREY_D : K.model, fill: K.model, fillAlpha: 0.08 }); fade(ctx, o.dead ? 0.35 : 1, () => { tx(ctx, n, x + 125, 80, { size: 16, color: K.model }); tx(ctx, a, x + 125, 105, { size: 14.5 }); tx(ctx, b, x + 125, 126, { size: 14.5 }); tx(ctx, `prior 2^{−${len}}` + (o.post ? `, now ${o.post}` : ''), x + 125, 160, { size: 14.5, color: C.WHITE }); }); if (o.dead) tx(ctx, 'ruled out', x + 125, 204, { size: 15, color: K.bad }); };
    const A = F.axes({ x: 90, y: 240, w: 400, h: 190, xr: [0, 8], yr: [0, 3], xt: [0, 2, 4, 6, 8], yt: [0, 1, 2, 3], xlab: 'horizon m', ylab: 'expected reward', ylabDx: 34 });
    const curves = (ctx, key) => { A.draw(ctx); ['stay', 'press'].forEach((n, j) => F.polyline(ctx, A, Q[key].map((v, i) => [i + 1, v[j]]), j ? K.act : C.GREY_A, { width: 2.6, dots: true })); F.legend(ctx, 110, 256, [{ label: 'stay first', color: C.GREY_A }, { label: 'press first', color: K.act }], { size: 14, vertical: true, rowH: 22 }); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      head(ctx, p, ['two programs that could be the world', 'the prior counts bits', 'plan over all of them at once', 'one press, one observation', 'a third program with a short description', 'and no data can correct it']);
      if (k < 4) { const q = ['', '0.89', '0.89', '1'][k], o = ['', '0.11', '0.11', '0'][k]; card(ctx, 0, 200, { post: q }); card(ctx, 1, 510, { post: k === 3 ? '' : o, dead: k === 3 }); }
      else { card(ctx, 0, 60, { post: fx(Q.post[1], 2) }); card(ctx, 1, 355, { post: fx(Q.post[2], 2) }); card(ctx, 2, 650, { post: fx(Q.post[0], 2) }); }
      const box = (st, title, items) => fade(ctx, W(p, st), () => facts(ctx, 540, 235, 390, items, { title, size: 15, lh: 32 }));
      fade(ctx, W(p, 0), () => tx(ctx, 'a machine with two actions: stay, and press an unknown button', 480, 300, { size: 16, color: C.WHITE }));
      fade(ctx, W(p, 1), () => { tx(ctx, '2^{−3} / (2^{−3} + 2^{−6}) = 8/9', 480, 290, { size: 18, color: C.WHITE }); tx(ctx, 'both programs have produced what was seen so far, so the likelihood is 1 for each', 480, 330, { size: 15 }); });
      fade(ctx, W(p, 2), () => curves(ctx, 'two')); box(2, 'Expected reward', [['m = 3: stay, press', '0.90, 0.87'], ['m = 4: stay, press', '1.20, 1.24', K.act], ['best first action from m = 4', 'press', K.act]]);
      fade(ctx, W(p, 3), () => facts(ctx, 285, 235, 390, [['pressed, and saw', 'reward 0', K.rew], ['programs left', 'closed', K.model], ['best from now on', 'stay', C.WHITE]], { title: 'After the test', size: 15, lh: 32 }));
      fade(ctx, only(p, [4, 5]), () => curves(ctx, 'trap')); box(4, 'Expected reward', [['m = 4: stay, press', '1.20, 0.27'], ['m = 8: stay, press', '2.40, 0.60'], ['best first action', 'stay', C.WHITE]]);
      box(5, 'After 100 steps of staying', [['programs ruled out', '0'], ['weight of the trap', fx(Q.post[0], 2), K.model], ['best action', 'stay', C.WHITE]]);
    }, { st: 0 });
    s.step('**General RL** makes no Markov assumption. The world is an unknown program. In our toy version the list has two entries, written by us, with code lengths of 3 and 6 bits that we made up.');
    s.step('**Solomonoff’s prior** gives a program of length ℓ the weight 2^{−ℓ}. Programs that contradict the past drop out. Here none does yet, so the shorter one has 8/9 of the weight.', t => go(t, L, 1));
    s.step('**Expectimax** (7.62): average over the programs, maximise over the actions, up to a horizon m. With m = 3 the test does not pay. From m = 4 on it does. Exploration comes out of the plan, no bonus is needed.', t => go(t, L, 2));
    s.step('Suppose the press paid 0. The program “open” has predicted 1 and is gone. The agent stays from now on and is right to do so.', t => go(t, L, 3));
    s.step('Now let another reference machine have a very short program: a press ruins everything for ever. It takes 78 percent of the weight, and the agent never presses.', t => go(t, L, 4));
    s.step('Staying produces the same data under all three programs, so the belief never moves. The agent is optimal for its prior, whatever the world is. How good that is depends on the prior.', t => go(t, L, 5));
    s.done();
  })();
})();
