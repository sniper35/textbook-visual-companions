/* Murphy RL overview, Chapter 3, Section 3.6: the animated scenes. Numbers come from ch03c-data.js (checks/ch03c_checks.py).
 *
 * As on the earlier pages, every scene has one drawing layer whose only moving property is `st`, the step number, and each step
 * sends it to its own whole number. The line at the top of every stage says what kind of quantity is drawn: a prior, a weight,
 * a posterior or a policy. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, G, W, tx, fade, seg, vec, dot, node, link, panel, lerp } = F;
  const D = window.CH03C;
  const near = p => Math.round(p.st);
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const at = (p, list) => {                                  // list[k] is the value at step k; linear in between
    const i = Math.min(list.length - 1, Math.floor(p.st)), j = Math.min(list.length - 1, i + 1);
    return lerp(list[i], list[j], p.st - Math.floor(p.st));
  };
  const math = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'mono', size: 14 }, o));
  const fx = (v, k = 3) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');
  const POST = C.WHITE;                                      // exact posteriors are white on this page
  const kind = (ctx, p, list, o = {}) => {                   // list[k] = [text, colour] for step k
    const it = list[Math.min(list.length - 1, near(p))];
    tx(ctx, it[0], o.x ?? 480, o.y ?? 22, { size: 15, color: it[1] || C.GREY_A });
  };
  const foot = (ctx, p, list, y, o = {}) => {
    const it = list[near(p)];
    if (it) fade(ctx, W(p, near(p)), () => tx(ctx, it[0], o.x ?? 480, y, { size: o.size ?? 16, color: it[1] || C.GREY_A }));
  };
  const rect = (ctx, x, y, w, h, color, a = 0.78) => { ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore(); };
  const gauss = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
  const span = (a, b, n) => Array.from({ length: n + 1 }, (_, i) => a + (b - a) * i / n);

  // ------------------------------------------------------------------ Scene 1: optimality variables (Figure 3.3)
  (function model() {
    const s = new Scene('#s-model', { height: 460 });
    const X = [110, 280, 450], Yo = 100, Ya = 220, Ys = 340, r = [-1, -1, -2], w = r.map(Math.exp);
    const L = F.layer(s, (ctx, p) => {
      kind(ctx, p, [['shown: the prior probability of a trajectory', K.off], ['shown: the probability of O_{t} = 1, one factor per step'], ['shown: a weight, the product of the three factors', K.rew], ['shown: prior times weight, not yet normalised', K.rew], ['shown: the posterior probability of this trajectory', POST]]);
      X.forEach((x, t) => {
        if (t < 2) { link(ctx, x, Ys, X[t + 1], Ys, { color: K.model }); link(ctx, x, Ya, X[t + 1], Ys, { color: K.model }); }
        link(ctx, x, Ys, x, Ya, { color: K.off });
        node(ctx, x, Ys, `s_{${t}}`); node(ctx, x, Ya, `a_{${t}}`, { color: K.act });
        fade(ctx, G(p, 1), () => {
          link(ctx, x, Ya, x, Yo, { color: C.GREY_B }); link(ctx, x, Ys, x, Yo, { color: C.GREY_B, bend: 34 });
          node(ctx, x, Yo, `O_{${t}}`, { color: K.rew, fillAlpha: p.st > 1.5 ? 0.55 : 0.05 });
          fade(ctx, G(p, 2), () => mono(ctx, '= 1', x + 42, Yo, { color: K.rew, size: 15 }));
        });
        mono(ctx, `r = ${fx(r[t], 0)}`, x, 384, { color: K.rew, size: 14 });
      });
      tx(ctx, 'maroon: the prior policy π_{p}', 180, 424, { size: 14, color: K.off }); tx(ctx, 'purple: the dynamics', 400, 424, { size: 14, color: K.model });
      const px = 570, line = (k, y, a, b, c) => fade(ctx, G(p, k), () => { tx(ctx, a, px, y, { align: 'left', size: 15 }); mono(ctx, b, 930, y, { align: 'right', size: 16, color: c }); });
      line(0, 90, 'prior: ½ · ½ · ½', '0.125', K.off);
      fade(ctx, W(p, 1), () => {
        tx(ctx, 'p(O_{t} = 1 | s, a) = exp(r / η),  η = 1', px, 150, { align: 'left', size: 15 });
        [[0, '1'], [-1, '0.368'], [-2, '0.135']].forEach(([a, b], i) => { mono(ctx, `r = ${fx(a, 0)}`, px + 30, 190 + 30 * i, { align: 'left', color: K.rew }); mono(ctx, b, px + 200, 190 + 30 * i, { align: 'right', color: K.rew }); });
      });
      line(2, 150, '0.368 · 0.368 · 0.135', (w[0] * w[1] * w[2]).toFixed(5), K.rew);
      line(3, 210, 'prior · weight', (w[0] * w[1] * w[2] / 8).toFixed(5), K.rew);
      line(4, 270, 'sum over all 8 trajectories', '0.00503', C.GREY_A);
      line(4, 330, 'posterior: 0.00229 / 0.00503', '0.455', POST);
    }, { st: 0 });
    s.step('An MDP over three moves, as a graphical model. Arrows show what depends on what. A fixed prior policy picks each action, here by a fair coin, and the world picks the next state. In this example the world is deterministic, so the trajectory has prior probability 1/8.');
    s.step('**One more variable per step.** O_{t} is 1 if the action at time t counts as optimal. We define its probability to grow with the reward: exp(r/η). With rewards that are at most 0, this is a number between 0 and 1.', t => go(t, L, 1));
    s.step('**Pretend we saw success at every step.** All O_{t} are observed to be 1. The three factors multiply to exp of the total reward, exp(−4) = 0.018. This is a weight: large for good trajectories, small for bad ones.', t => go(t, L, 2));
    s.step('Multiply the weight by the prior. The result ranks this trajectory against the others, but the products do not sum to 1.', t => go(t, L, 3));
    s.step('**Condition.** Divide by the sum over all eight trajectories. Now it is a posterior: given success at every step, this trajectory was taken with probability 0.455. Planning has become a question about a conditional distribution.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: eight plans
  (function paths() {
    const s = new Scene('#s-paths', { height: 480 });
    const P = D.paths, XY = [[52, 235], [180, 120], [180, 350], [310, 120], [310, 350], [440, 235]], NM = 'ABCDEF';
    const E = [[0, 1, 1, 0], [0, 2, 2, 0], [1, 3, 3, 0], [1, 4, 1, 0], [2, 3, 2, 0], [2, 4, 3, 0], [3, 5, 1, 24], [3, 5, 2, -24], [4, 5, 4, 24], [4, 5, 2, -24]];
    const lab = [[104, 163], [104, 307], [245, 102], [204, 192], [204, 278], [245, 368], [402, 128], [352, 210], [352, 262], [402, 344]];
    const best = [0, 3, 9], etas = [null, null, '1.0', '0.25', '4.0', '1.0'], w = P.cost.map(c => 1000 * Math.exp(-c));
    const name = i => [...P.names[i]].map(c => (c === 'u' ? 'up' : 'down')).join(' ');
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), lit = k === 2 || k === 3 || k === 5;
      kind(ctx, p, [['shown: the cost of each plan'], ['shown: weights exp(−cost), not normalised', K.rew], ['shown: the posterior over plans, η = 1', POST], ['shown: the posterior over plans, η = 0.25', POST], ['shown: the posterior over plans, η = 4', POST], ['shown: the posterior over plans, and the posterior policy at each node', POST]]);
      E.forEach(([a, b, c, bend], i) => {
        const on = lit && best.includes(i);
        link(ctx, ...XY[a], ...XY[b], { bend, color: on ? K.hi : C.GREY_C, width: on ? 4 : 2, r1: 20, r2: 20 });
        if (k < 5) mono(ctx, String(c), ...lab[i], { color: K.rew, size: 16 });
      });
      XY.forEach(([x, y], i) => node(ctx, x, y, NM[i], { r: 20 }));
      fade(ctx, W(p, 5), () => {
        const pos = [[40, 190], [180, 82], [180, 390], [310, 82], [310, 390]];
        P.node.forEach((v, i) => mono(ctx, `up ${v.toFixed(3)}`, pos[i][0] + (i ? 0 : 14), pos[i][1], { size: 14, color: POST }));
      });
      const x0 = 712, bw = 170;
      tx(ctx, 'plan', 580, 56, { size: 14, color: K.act }); tx(ctx, 'cost', 678, 56, { size: 14, color: K.rew });
      if (k === 1) tx(ctx, 'exp(−cost), in thousandths', 800, 56, { size: 14, color: K.rew }); else if (k > 1) tx(ctx, 'posterior', 800, 56, { size: 14 });
      P.names.forEach((n, i) => {
        const y = 88 + 42 * i, top = i === 3 && lit;
        tx(ctx, name(i), 580, y, { size: 14, color: top ? K.hi : C.GREY_A }); mono(ctx, String(P.cost[i]), 678, y, { color: K.rew, size: 16 });
        fade(ctx, W(p, 1), () => mono(ctx, w[i].toFixed(2), 830, y, { color: K.rew, size: 15, align: 'right' }));
        fade(ctx, G(p, 2), () => {
          const v = at(p, [0, 0, P.post['1.0'][i], P.post['0.25'][i], P.post['4.0'][i], P.post['1.0'][i]]);
          rect(ctx, x0, y - 11, v * bw, 22, POST, 0.6);
          mono(ctx, P.post[etas[Math.max(2, k)]][i].toFixed(3), x0 + v * bw + 8, y, { align: 'left', size: 14, color: POST });
        });
      });
      foot(ctx, p, [['shortest path: 1 + 1 + 2 = 4', K.rew], ['every plan has the same prior, 1/8, so only the weights matter'], ['0.01832 / 0.04027 = 0.455: the shortest path is the most probable plan', K.hi], ['cold: almost all probability on the shortest path', K.hi], ['hot: the longest plan, cost 9, still has probability 0.056'], ['up, down, down:  0.745 · 0.693 · 0.881 = 0.455', K.hi]], 452);
    }, { st: 0 });
    s.step('A road map: from A to F in three moves, with the cost of each move beside it. Up takes the upper road and down the lower one. There are eight plans, and the reward of a move is minus its cost.');
    s.step('**Weigh every plan.** Each gets exp(−cost). One unit of cost less makes the weight 2.72 times larger.', t => go(t, L, 1));
    s.step('**Normalise.** Dividing by the sum gives the posterior over plans, given O = 1 at every step. Its mode is the shortest path, because the prior is the same for all plans.', t => go(t, L, 2));
    s.step('**A lower temperature**, η = 0.25. The shortest path now has probability 0.964. As η goes to 0 the posterior puts everything on the best plan.', t => go(t, L, 3));
    s.step('**A higher temperature**, η = 4. The posterior moves back toward the prior. The order of the plans never changes, only how sharply they are separated.', t => go(t, L, 4));
    s.step('**No need to list the plans.** A backward pass over the nodes gives P(up | node, O = 1) in each. Multiplying these along a plan gives back the same eight numbers. In a deterministic world this posterior policy is all there is to know.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: the lottery
  (function lottery() {
    const s = new Scene('#s-lottery', { height: 480 });
    const Q = D.lot, root = [60, 230], dots = [[190, 120], [190, 320]], leaf = [[360, 120], [360, 235], [360, 385]];
    const prior = [0.5, 0.05, 0.45], wt = [Math.E, Math.exp(5), 1], pay = ['1', '5', '0'], nm = ['wage', 'win', 'lose'];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), bent = k === 4;
      kind(ctx, p, [['shown: the prior over trajectories', K.off], ['shown: weights exp(r), one per trajectory', K.rew], ['shown: prior times weight, not normalised', K.rew], ['shown: the posterior over trajectories', POST], ['shown: the posterior split into an action part and a dice part', POST], ['shown: the posterior’s action part, used as a policy in the real world', K.pol]]);
      link(ctx, ...root, ...dots[0], { r1: 24, r2: 8, color: K.act }); link(ctx, ...root, ...dots[1], { r1: 24, r2: 8, color: K.act });
      link(ctx, ...dots[0], ...leaf[0], { r1: 8, r2: 26, color: K.model });
      link(ctx, ...dots[1], ...leaf[1], { r1: 8, r2: 26, color: K.model, width: bent ? 5 : 2 }); link(ctx, ...dots[1], ...leaf[2], { r1: 8, r2: 26, color: K.model, width: bent ? 1.2 : 2 });
      dots.forEach(d => dot(ctx, ...d, K.act, 8)); node(ctx, ...root, 'start', { r: 26, size: 14, font: 'sans' });
      leaf.forEach(([x, y], i) => { node(ctx, x, y, nm[i], { r: 27, size: 14, font: 'sans' }); mono(ctx, `r = ${pay[i]}`, x, y + 42, { color: K.rew, size: 14 }); });
      const pa = k >= 4 ? [fx(1 - Q.ticket), fx(Q.ticket)] : ['0.5', '0.5'], ca = k === 5 ? K.pol : k === 4 ? POST : K.off;
      tx(ctx, 'work', 152, 104, { color: K.act, size: 15 }); mono(ctx, pa[0], 96, 152, { color: ca, size: 15 });
      tx(ctx, 'ticket', 146, 330, { color: K.act, size: 15 }); mono(ctx, pa[1], 92, 306, { color: ca, size: 15 });
      mono(ctx, '1', 272, 104, { color: K.model, size: 15 });
      mono(ctx, bent ? fx(Q.dice) : '0.1', 250, 252, { color: bent ? K.bad : K.model, size: 16 }); mono(ctx, bent ? fx(1 - Q.dice) : '0.9', 250, 374, { color: bent ? K.bad : K.model, size: 16 });
      const col = [470, 580, 700], H = ['prior', 'exp(r)', 'product'];
      const cells = [prior.map(v => String(v)), wt.map(v => (v === 1 ? '1' : v < 10 ? v.toFixed(3) : v.toFixed(1))), prior.map((v, i) => (v * wt[i]).toFixed(3))];
      H.forEach((h, j) => fade(ctx, G(p, j), () => { tx(ctx, h, col[j], 62, { size: 15, color: j ? K.rew : K.off }); cells[j].forEach((c, i) => mono(ctx, c, col[j], leaf[i][1], { size: 16, color: j ? K.rew : K.off })); }));
      fade(ctx, G(p, 2), () => mono(ctx, 'sum 9.230', 700, 428, { size: 15, color: K.rew }));
      fade(ctx, G(p, 3), () => { tx(ctx, 'posterior', 820, 62, { size: 15 }); Q.post.forEach((v, i) => { rect(ctx, 765, leaf[i][1] - 13, 110 * v, 26, POST, 0.6); mono(ctx, v.toFixed(3), 765 + 110 * v + 8, leaf[i][1], { align: 'left', size: 15, color: POST }); }); });
      foot(ctx, p, [['a ticket is worth 0.1 · 5 = 0.5 on average, work is worth 1', K.rew], ['winning gets a huge weight: exp(5) = 148.4', K.rew], ['0.5 · 2.718,   0.05 · 148.4,   0.45 · 1', K.rew], ['7.421 / 9.230 = 0.804: most successful trajectories won the lottery', POST], ['P(win | ticket, O = 1) = 0.804 / 0.853 = 0.943.  The real chance is 0.1.', K.bad], ['real reward: 0.853 · 0.5 + 0.147 · 1 = 0.574, against 1 for always working', K.rew]], 460);
    }, { st: 0 });
    s.step('Now the world rolls dice. Work pays 1 for certain. A ticket pays 5 with probability 0.1 and otherwise nothing, so work is twice as good on average. The prior policy tosses a coin, and η = 1.');
    s.step('**Weigh the three trajectories** by exp of their reward. The winning trajectory outweighs the others by far.', t => go(t, L, 1));
    s.step('Prior times weight. Although winning is rare, 0.05 times 148.4 is the largest of the three products.', t => go(t, L, 2));
    s.step('**The exact posterior.** Among trajectories that count as successful, four out of five are lottery wins.', t => go(t, L, 3));
    s.step('**What was conditioned on success?** Two things: the action, and the dice. The posterior takes the ticket with probability 0.853, and it also believes that a ticket wins with probability 0.943. That belief is about chance events the agent does not control.', t => go(t, L, 4));
    s.step('**Now act on it.** Take the ticket with probability 0.853 in the real world, where the dice are still 0.1 and 0.9. The mean reward is 0.574. Conditioning on success has produced a gambler. This is the optimism bias.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: the evidence lower bound
  (function elbo() {
    const s = new Scene('#s-elbo', { height: 480 });
    const Q = D.lot, qs = [Q.parts.prior, Q.parts.posterior, Q.parts.best, Q.parts.best, Q.parts.best, Q.parts.best];
    const A = F.axes({ x: 70, y: 58, w: 480, h: 330, xr: [0, 1], yr: [-0.5, 2.5], xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 0.5, 1, 1.5, 2, 2.5], xlab: 'the policy: probability of buying the ticket, π_{q}(ticket)', ylab: 'log evidence and bound', ylabDx: 44 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), row = qs[k], q = at(p, qs.map(v => v[0])), J = at(p, qs.map(v => v[3]));
      kind(ctx, p, [['shown: a policy π_{q}, and the bound J it reaches', K.pol], ['shown: the posterior’s action part, used as π_{q}', K.pol], ['shown: the variational policy, the best π_{q}', K.pol], ['shown: the variational policy, and its distance from the exact posterior', K.pol], ['shown: the variational policy, J written with an entropy', K.pol], ['shown: the exact posterior, with bent dice', POST]]);
      A.draw(ctx);
      F.polyline(ctx, A, Q.curve, K.pol);
      seg(ctx, A.X(0), A.Y(Q.logev), A.X(1), A.Y(Q.logev), POST, { dash: [7, 5], width: 2 });
      tx(ctx, `log evidence = ${fx(Q.logev)}`, A.X(0.02), A.Y(Q.logev) - 14, { size: 15, align: 'left', color: POST });
      tx(ctx, 'J(π_{q})', A.X(0.03), A.Y(0.86), { size: 15, color: K.pol, align: 'left' });
      fade(ctx, only(p, [0, 1, 2, 4]), () => seg(ctx, A.X(q), A.Y(J), A.X(q), A.Y(Q.logev), C.GREY_C, { width: 2, dash: [3, 4] }));
      fade(ctx, only(p, [3, 5]), () => {
        const b = Q.parts.best, x = A.X(b[0]), y1 = A.Y(b[3]), y2 = A.Y(b[3] + b[5]), y3 = A.Y(Q.logev);
        seg(ctx, x, y1, x, y2, K.act, { width: 7, cap: 'butt' }); seg(ctx, x, y2, x, y3, K.model, { width: 7, cap: 'butt' });
        tx(ctx, `actions ${fx(b[5])}`, x + 14, (y1 + y2) / 2, { align: 'left', color: K.act, size: 15 }); tx(ctx, `dice ${fx(b[6])}`, x + 14, (y2 + y3) / 2, { align: 'left', color: K.model, size: 15 });
      });
      dot(ctx, A.X(q), A.Y(J), K.hi, 7);
      fade(ctx, W(p, 5), () => dot(ctx, A.X(Q.ticket), A.Y(Q.logev), POST, 8));
      const X = 600, items = k === 4
        ? [['mean reward', fx(row[1]), K.rew], ['+ entropy of π_{q}', fx(0.6628), K.pol], ['− log 2', '−0.693', C.GREY_A], ['= J', fx(row[3]), K.hi]]
        : k === 5 ? [['ticket', fx(Q.ticket), POST], ['win, if ticket', fx(Q.dice), K.bad], ['KL to the posterior', '0', POST], ['bound', fx(Q.logev), POST]]
          : [['π_{q}(ticket)', fx(row[0]), K.pol], ['mean reward', fx(row[1]), K.rew], ['− KL(π_{q} || π_{p})', fx(-row[2]), K.off], ['= J', fx(row[3]), K.hi], ['gap to the evidence', fx(row[4]), C.GREY_A]];
      F.facts(ctx, X, 90, 330, items, { title: k === 5 ? 'if the dice may change too' : 'computed exactly', size: 16, lh: 34 });
      foot(ctx, p, [['start from the prior policy: no KL to pay', K.off], ['the gambler’s policy: less reward and more KL', K.bad], ['exp(0.5) / (exp(0.5) + exp(1)) = 0.378', K.pol], ['0.590 + 0.852 = 1.442, the whole gap'], ['with a uniform prior, −KL = entropy − log 2', K.pol], ['the bound becomes tight, in a world that does not exist', K.bad]], 462);
    }, { st: 0 });
    s.step('Keep the dice as they are and choose only a policy. For each probability of buying the ticket, J is the mean reward (η = 1) minus the KL divergence from the prior policy. J never exceeds the log evidence, the dashed line. The coin-tossing policy gives J = 0.750.');
    s.step('**The gambler of Scene 3.** Its mean reward is lower, 0.574, and it is further from the prior. J falls to 0.298.', t => go(t, L, 1));
    s.step('**The best policy** weighs each action by exp of its average reward, 0.5 for the ticket and 1 for work. The ticket gets 0.378 and J = 0.781. This is the variational answer. It leans toward work, as it should.', t => go(t, L, 2));
    s.step('**Why does a gap remain?** J misses the log evidence by the KL divergence from q(τ) to the exact posterior. One part comes from the actions. The other comes from the dice, which q leaves at 0.1 and the posterior would like at 0.943.', t => go(t, L, 3));
    s.step('**The same J, written with an entropy.** For a uniform prior the KL term is log 2 minus the entropy of the policy. So maximising J means maximising reward plus entropy. This is maximum entropy RL.', t => go(t, L, 4));
    s.step('**Could the gap be closed?** Only by letting q change the dice as well. Then q is the exact posterior and the bound is tight, but the plan assumes a lottery that is won 94 times out of 100. Fixing the true dynamics in q is what removes the optimism.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: EM control
  (function em() {
    const s = new Scene('#s-em', { height: 460 });
    const R = D.em, X0 = 70, bw = 110, Yb = 350, H = 250, shownP = [0, 0, 1, 5, 0], shownQ = [null, 0, 0, 4, 0];
    const A = F.axes({ x: 520, y: 70, w: 400, h: 280, xr: [0, 8], yr: [0, 1.1], xt: [0, 1, 2, 3, 4, 5, 6, 7, 8], yt: [0, 0.2, 0.4, 0.6, 0.8, 1], xlab: 'round', ylab: 'value', ylabDx: 42 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), pi = R[shownP[k]].pi, q = shownQ[k] == null ? null : R[shownQ[k]].q, n = [0, 0, 1, 5, 0][k];
      kind(ctx, p, [['shown: the prior policy π_{p}', K.off], ['shown: the variational policy π_{q}, a posterior over actions', K.pol], ['shown: the new prior policy π_{p}, copied from π_{q}', K.off], ['shown: the policy after five rounds', K.off], ['shown: KL control, where the prior policy stays fixed', K.pol]]);
      seg(ctx, X0 - 10, Yb, X0 + 3 * bw + 20, Yb, C.GREY_C, { width: 1.3 });
      [0, 1, 2].forEach(i => {
        const x = X0 + i * (bw + 10), hp = at(p, shownP.map(j => R[j].pi[i])) * H;
        rect(ctx, x, Yb - hp, 42, hp, K.off); mono(ctx, fx(pi[i]), x + 21, Yb - hp - 12, { size: 13, color: K.off });
        const hq = at(p, shownQ.map(j => (j == null ? 0 : R[j].q[i]))) * H;
        fade(ctx, only(p, [1, 4]), () => { rect(ctx, x + 50, Yb - hq, 42, hq, K.pol); if (q) mono(ctx, fx(q[i]), x + 71, Yb - hq - 12, { size: 13, color: K.pol }); });
        tx(ctx, `G = ${[1, 0.5, 0][i]}`, x + 46, Yb + 20, { color: K.rew, size: 15 });
      });
      F.legend(ctx, 90, 402, [{ label: 'prior policy π_{p}', color: K.off, swatch: true }, { label: 'variational policy π_{q}', color: K.pol, swatch: true }], { size: 14 });
      A.draw(ctx);
      const ev = R.map((v, i) => [i, v.ev]), rw = R.map((v, i) => [i, v.reward]), m = k === 3 ? 5 : n;
      if (k < 4) {
        if (m > 0) { F.polyline(ctx, A, ev.slice(0, m + 1), POST, { width: 2 }); F.polyline(ctx, A, rw.slice(0, m + 1), K.rew, { width: 2 }); }
        for (let i = 0; i <= m; i++) { dot(ctx, A.X(i), A.Y(ev[i][1]), POST, 5.5); dot(ctx, A.X(i), A.Y(rw[i][1]), K.rew, 5.5); }
        if (k === 1) vec(ctx, A.X(0) + 14, A.Y(R[0].J0), A.X(0) + 14, A.Y(R[0].ev), K.hi, { width: 3 });
        tx(ctx, 'log evidence of π_{p}', 905, 280, { size: 14, align: 'right', color: POST }); tx(ctx, 'mean reward of π_{p}, which is J before the E step', 905, 324, { size: 14, align: 'right', color: K.rew });
      }
      fade(ctx, W(p, 4), () => {
        F.polyline(ctx, A, rw, K.rew, { width: 2, dots: true });
        const flat = ev.map((v, i) => [i, R[i ? 1 : 0].reward]);
        F.polyline(ctx, A, flat, K.pol, { width: 2, dots: true });
        tx(ctx, 'EM control: approaches 1', 905, A.Y(0.86), { size: 14, align: 'right', color: K.rew }); tx(ctx, 'KL control: stays at 0.660', 905, A.Y(0.58), { size: 14, align: 'right', color: K.pol });
      });
      foot(ctx, p, [['J = 0.500, log evidence = 0.582', POST], ['E step: J rises from 0.500 to 0.582 and touches the log evidence', K.hi], ['M step: the log evidence itself rises from 0.582 to 0.727', K.hi], ['after k rounds π_{p} is proportional to exp(k G / η)', K.off], ['mean reward of each method’s policy, round by round']], 438);
    }, { st: 0 });
    s.step('One state, three actions with quality G = 1, 0.5 and 0, and η = 1. We alternate two steps. Start with π_{q} equal to the uniform prior policy: J is its mean reward, 0.500, a little below the log evidence.');
    s.step('**E step.** Hold π_{p}, change π_{q}. The best choice is π_{p} times exp(G/η), normalised. That is a posterior over actions: J reaches the log evidence and the gap closes.', t => go(t, L, 1));
    s.step('**M step.** Hold π_{q}, change π_{p}. With a table the best fit is a copy, so π_{p} becomes the old π_{q}. The log evidence of the new prior policy is higher, and a new gap opens.', t => go(t, L, 2));
    s.step('**Five rounds.** Every round multiplies by exp(G/η) again, so five rounds at η = 1 equal one round at η = 0.2. The temperature is fixed and the policy still becomes greedy.', t => go(t, L, 3));
    s.step('**KL control** leaves out the M step. The prior stays uniform, so the answer stays at the softmax of G/η with mean reward 0.660. The preference for a random policy never goes away. Soft actor-critic is of this kind.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: MPO
  (function mpo() {
    const s = new Scene('#s-mpo', { width: 660, height: 470, code: { title: 'MPO, one round in one state', lang: 'py',
      lines: [['1', 'a = π_old.sample(M)'], ['2', 'q = Q(s, a)'], ['3', 'η = argmin g(η)'], ['4', 'w = softmax(q / η)'], ['5', 'ess = 1 / sum(w**2)'], ['6', 'θ = argmax sum(w*log π_θ(a|s))'], ['7', '           - λ*KL(π_old || π_θ)']],
      vars: { a: K.act, q: K.val, Q: K.val, η: K.hi, w: K.off, ess: K.off, θ: K.pol, π_old: K.off } } });
    const M = D.mpo, X = [-3.5, 3.5], top = F.axes({ x: 70, y: 52, w: 560, h: 100, xr: X, yr: [-13, 0], xt: [], yt: [-10, -5, 0], fy: v => fx(v, 0), ylab: 'Q(a)', ylabDx: 44 });
    const A = F.axes({ x: 70, y: 188, w: 560, h: 200, xr: X, yr: [0, 1], xt: [-3, -2, -1, 0, 1, 2, 3], yt: [0, 0.2, 0.4, 0.6, 0.8, 1], fx: v => fx(v, 0), xlab: 'action a', ylab: 'density, or weight', ylabDx: 44 });
    const T = F.axes({ x: 80, y: 60, w: 540, h: 310, xr: [0, 60], yr: [0, 4.4], xt: [0, 10, 20, 30, 40, 50, 60], yt: [0, 1, 2, 3, 4], xlab: 'round', ylab: 'mean of the policy' });
    const xs = span(-3.5, 3.5, 140), curve = (m, sd) => xs.map(x => [x, gauss(x, m, sd)]);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      kind(ctx, p, [['shown: the old policy, a density', K.off], ['shown: eight samples from the old policy', K.act], ['shown: values Q(a) of the samples', K.val], ['shown: normalised weights, they sum to 1', K.off], ['shown: normalised weights and their effective number', K.off], ['shown: the new policy, and the exact posterior q', K.pol], ['shown: the mean of the policy over 60 rounds', K.pol]], { x: 350 });
      fade(ctx, only(p, [0, 1, 2, 3, 4, 5]), () => {
        top.draw(ctx); A.draw(ctx);
        F.polyline(ctx, top, xs.map(x => [x, -0.5 * (x - 2) ** 2]).filter(v => v[1] >= -13), K.val);
        F.polyline(ctx, A, curve(0, 1), K.off);
        tx(ctx, 'π_{old} = N(0, 1)', A.X(-2.25), A.Y(0.27), { color: K.off, size: 14 });
        fade(ctx, G(p, 1), () => M.a.forEach((a, i) => {
          dot(ctx, A.X(a), A.Y(0), K.act, 5);
          fade(ctx, G(p, 2), () => { dot(ctx, top.X(a), top.Y(M.q[i]), K.act, 4.5); });
          fade(ctx, G(p, 3), () => { rect(ctx, A.X(a) - 4, A.Y(M.w[i]), 8, A.Y(0) - A.Y(M.w[i]), K.off, 0.95); });
        }));
        fade(ctx, W(p, 3), () => tx(ctx, 'largest weight 0.403', A.X(1.45), A.Y(0.43), { size: 14, color: K.off, align: 'left' }));
        fade(ctx, W(p, 4), () => mono(ctx, 'ESS = 3.84 of 8', A.X(2.1), A.Y(0.7), { size: 16, color: K.hi }));
        fade(ctx, W(p, 5), () => {
          F.polyline(ctx, A, curve(M.exact[1], M.exact[2]), POST, { dash: [6, 5], width: 2 }); F.polyline(ctx, A, curve(M.mu, M.sd), K.pol, { width: 3 });
          tx(ctx, 'new policy', A.X(1.3), A.Y(0.85), { size: 14, color: K.pol, align: 'left' }); tx(ctx, 'exact q', A.X(0.2), A.Y(0.52), { size: 14, color: POST, align: 'right' });
        });
      });
      fade(ctx, W(p, 6), () => {
        T.draw(ctx);
        const r = D.runs, z = v => v.mu.map((y, i) => [i, y]);
        seg(ctx, T.X(0), T.Y(4), T.X(60), T.Y(4), K.rew, { dash: [5, 5], width: 1.4 }); tx(ctx, 'best action, a = 4', T.X(1), T.Y(4) - 14, { size: 14, color: K.rew, align: 'left' });
        F.polyline(ctx, T, z(r.exact), POST, { dash: [6, 5], width: 2 }); F.polyline(ctx, T, z(r.free), K.bad); F.polyline(ctx, T, z(r.limited), K.pol);
        tx(ctx, 'no limit in the M step: stops at 3.32', T.X(24), T.Y(2.86), { size: 14, color: K.bad, align: 'left' });
        tx(ctx, 'KL limit 0.05: reaches 3.88', T.X(24), T.Y(2.3), { size: 14, color: K.pol, align: 'left' }); tx(ctx, 'exact expectations', T.X(24), T.Y(1.74), { size: 14, color: POST, align: 'left' });
        [[2.86, K.bad], [2.3, K.pol]].forEach(([y, c]) => seg(ctx, T.X(20), T.Y(y), T.X(23), T.Y(y), c, { width: 3 })); seg(ctx, T.X(20), T.Y(1.74), T.X(23), T.Y(1.74), POST, { width: 2, dash: [5, 4] });
      });
      foot(ctx, p, [['the best action is a = 2', K.val], null, null, ['η = 0.68 makes KL(w || equal weights) = 0.5', K.hi], ['1 / (0.403² + 0.256² + 0.149² + …) = 3.84', K.off], ['fit N(0.90, 0.43²), exact q = N(0.92, 0.74²)', K.pol], ['M = 20 samples a round, 60 seeds, standard errors 0.10 and 0.04']], 452, { x: 350, size: 15 });
    }, { st: 0 });
    const TK = ['a', 'q', 'η', 'w'];
    s.step('A continuous action in one state. The old policy is a standard normal, and Q is largest at a = 2. The exact E step would multiply this density by exp(Q/η).', { hl: [], tok: ['π_old'], watch: {}, trace: '' });
    s.step('**Sample** eight actions from the old policy. This is the draw of seed 0, not a selected one. Two of the eight nearly coincide, at 0.10 and 0.13. No action was carried out: the state may come from a replay buffer, the actions are fresh.', { hl: ['1'], tok: ['a', 'π_old'], watch: { M: 8 }, trace: '' }, t => go(t, L, 1));
    s.step('**Ask the critic** for the value of each. The sample nearest to 2 scores −0.24, the one at −0.54 scores −3.21.', { hl: ['2'], tok: ['a', 'q', 'Q'], watch: { M: 8, 'max q': '−0.24' }, trace: '' }, t => go(t, L, 2));
    s.step('**E step.** The temperature comes from minimising the dual, so that the new distribution has KL = 0.5 from the old one. Then a softmax turns values into normalised weights. The bars sum to 1 over the eight samples.', { hl: ['3', '4'], tok: TK, watch: { M: 8, η: 0.68 }, trace: 'exp(−0.24/0.68) / sum = 0.403' }, t => go(t, L, 3));
    s.step('**How many samples are left?** The effective sample size is one over the sum of squared weights, 3.84 here. It would be 8 for equal weights and 1 if one sample had it all. A lower η would shrink it.', { hl: ['5'], tok: ['ess', 'w'], watch: { M: 8, η: 0.68, ess: 3.84 }, trace: '' }, t => go(t, L, 4));
    s.step('**M step.** Fit a new Gaussian to the weighted samples by maximum likelihood: a weighted mean and a weighted variance. Dashed: the exact q for the same KL limit. Here the mean is close and the width is much too small. Over 4,000 draws of eight the median error of the mean is 0.29, and the width is too small in 73 percent.', { hl: ['6'], tok: ['θ', 'w', 'a'], watch: { M: 8, η: 0.68, ess: 3.84 }, trace: 'mean = sum(w*a) = 0.90' }, t => go(t, L, 5));
    s.step('**Sixty rounds**, with the best action moved to 4 and KL = 0.1 per round. Without a limit in the M step the variance shrinks too fast and the policy freezes short of the goal. The KL penalty of line 7 slows the shrinking.', { hl: ['7'], tok: ['θ', 'π_old'], watch: { M: 20 }, trace: '' }, t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: sequential Monte Carlo
  (function smc() {
    const s = new Scene('#s-smc', { height: 500 });
    const S = D.smc, X = [90, 280, 470, 660], Y = i => 84 + 40 * i, NM = 'ABCDEF', col = f => (f === 0 ? K.act : K.state);
    const E = F.axes({ x: 110, y: 70, w: 740, h: 310, xr: [8, 2048], yr: [0.01, 1], logx: true, logy: true, xt: [8, 32, 128, 512, 2048], yt: [0.01, 0.1, 1], xlab: 'number of particles (logarithmic scale)', ylab: 'root mean squared error (log scale)', ylabDx: 56 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      kind(ctx, p, [['shown: particles after one move, drawn from the prior policy and the model', K.off], ['shown: normalised weights of the particles', K.off], ['shown: particles after resampling and a second move'], ['shown: particles after resampling and a third move'], ['shown: an estimate of the posterior of the first action', POST], ['shown: the error of that estimate'], ['shown: a posterior, an SMC estimate of it, and a policy']]);
      fade(ctx, only(p, [0, 1, 2, 3, 4]), () => {
        const nT = [1, 1, 2, 3, 4][k], wT = [0, 1, 1, 2, 3][k];
        for (let t = 0; t < 3; t++) fade(ctx, t === 0 ? 1 : G(p, t + 1), () => {
          tx(ctx, `after move ${t + 1}`, X[t], 52, { size: 14 });
          if (t) S.hist[t - 1].keep.forEach((j, i) => seg(ctx, X[t - 1] + 62, Y(j), X[t] - 17, Y(i), C.GREY_C, { width: 1.4 }));
          S.hist[t].to.forEach((st, i) => {
            node(ctx, X[t], Y(i), NM[st], { r: 15, size: 14, color: col(S.hist[t].first0[i]) });
            if (t < wT) mono(ctx, S.hist[t].w[i].toFixed(2), X[t] + 40, Y(i), { size: 13, color: K.off });
          });
          if (t < wT) mono(ctx, `ESS ${S.hist[t].ess.toFixed(1)}`, X[t] + 20, Y(8) - 2, { size: 14, color: K.off });
        });
        fade(ctx, G(p, 4), () => {
          tx(ctx, 'survivors', X[3], 52, { size: 14 });
          S.hist[2].keep.forEach((j, i) => { seg(ctx, X[2] + 62, Y(j), X[3] - 17, Y(i), C.GREY_C, { width: 1.4 }); node(ctx, X[3], Y(i), 'F', { r: 15, size: 14, color: col(S.hist[2].first[i]) }); });
        });
        if (nT < 9) { F.legend(ctx, 730, 110, [{ label: 'first move up', color: K.act, swatch: true }, { label: 'first move down', color: K.state, swatch: true }], { vertical: true, size: 14, rowH: 26 }); }
        fade(ctx, W(p, 4), () => F.facts(ctx, 726, 200, 214, [['this run', '0.375', K.act], ['exact', fx(D.paths.first), POST]], { title: 'first move up', size: 15, lh: 30 }));
      });
      fade(ctx, W(p, 5), () => {
        E.draw(ctx);
        F.polyline(ctx, E, S.err.map(q => [q[0], q[1]]), K.off, { dots: true, r: 5 });
        F.polyline(ctx, E, [[8, S.err[0][1]], [2048, S.err[0][1] / 16]], C.GREY_B, { dash: [5, 5], width: 1.6 });
        S.err.forEach(q => mono(ctx, q[1].toFixed(3), E.X(q[0]) + (q[0] === 8 ? 26 : q[0] === 2048 ? -24 : 0), E.Y(q[1]) - 20, { size: 14, color: K.off }));
        tx(ctx, 'dashed: error proportional to 1/√N', 480, 350, { size: 14, color: C.GREY_B });
      });
      fade(ctx, W(p, 6), () => {
        const rows = [['exact posterior of the ticket', D.lot.ticket, POST], ['SMC, 2,048 particles, mean of 100 runs', S.lot[0], K.off], ['variational policy of Scene 4', D.lot.q, K.pol]];
        rows.forEach(([n, v, c], i) => { const y = 130 + 85 * i; tx(ctx, n, 380, y, { align: 'right', size: 16 }); rect(ctx, 400, y - 16, 460 * v, 32, c, 0.7); mono(ctx, fx(v), 400 + 460 * v + 10, y, { align: 'left', size: 16, color: c }); });
        seg(ctx, 400, 95, 400, 335, C.GREY_C, { width: 1.4 }); tx(ctx, 'probability of buying the ticket', 630, 362, { size: 14 });
      });
      foot(ctx, p, [['eight particles leave A; up leads to B, down to C'], ['cost 1 gets 0.21, cost 2 gets 0.08; their ratio is exp(1)', K.off], ['a grey line joins each particle to its ancestor'], ['earlier choices are judged by later costs, through survival'], ['3 of 8 survivors began with up: a poor estimate, from few particles', K.bad], ['400 runs for each number of particles, road map of Scene 2'], ['more particles make the wrong answer more precise', K.bad]], 476);
    }, { st: 0 });
    s.step('The road map of Scene 2, with particles in place of enumeration. Eight copies of the agent start in A. Each draws a move from the prior policy and asks the model where it leads. The colour remembers the first move.');
    s.step('**Weight.** Each particle gets exp(r/η), normalised over the eight. Going up cost 1 and going down cost 2, so orange particles weigh more.', t => go(t, L, 1));
    s.step('**Resample and move on.** Eight new particles are drawn in proportion to the weights. Heavy ones may be copied, light ones may vanish. Then all make their second move, to D or E.', t => go(t, L, 2));
    s.step('**Again.** The second move is weighted, resampled, and followed by the third. All particles arrive in F.', t => go(t, L, 3));
    s.step('**Read the first move.** After a last round of weights, the share of survivors that began with up estimates the posterior probability of up. This run (seed 7) says 0.375, and the exact answer is 0.745. About one run in five misses by that much or more.', t => go(t, L, 4));
    s.step('**More particles.** The error over 400 runs falls from 0.308 with 8 particles to 0.022 with 2,048, close to the 1/√N line. In this deterministic world SMC does estimate the right thing.', t => go(t, L, 5));
    s.step('**The lottery.** Here the model rolls dice, and resampling favours lucky rolls as well as good actions. SMC converges to the optimistic posterior 0.853, not to the variational policy 0.378.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 8: weighted regression, AWR and AWAC
  (function awr() {
    const s = new Scene('#s-awr', { height: 470 });
    const R = D.awr, order = [null, 'q', 'adv', 'norm', null], Qv = [[5, 4], [0, 1.5]], Yb = 330, H = 220, X = [[110, 200], [370, 460]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), f = R[order[k]];
      kind(ctx, p, [['shown: action values, two states', K.val], ['shown: weights exp(Q), as shares of the whole batch', K.off], ['shown: weights exp(Adv), as shares of the whole batch', K.off], ['shown: weights divided by Z(s), the exact E step in each state', K.off], ['shown: three fitted policies', K.pol]]);
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        X.forEach((xx, st) => {
          panel(ctx, xx[0] - 60, 52, 230, 350, { color: K.state, title: `state ${st + 1}` });
          seg(ctx, xx[0] - 40, Yb, xx[1] + 50, Yb, C.GREY_C, { width: 1.3 });
          xx.forEach((x, a) => {
            tx(ctx, a ? 'right' : 'left', x + 10, Yb + 20, { color: K.act, size: 15 }); mono(ctx, `Q = ${Qv[st][a]}`, x + 10, Yb + 46, { color: K.val, size: 14 });
            const total = z => R[z].w[0][0] + R[z].w[0][1] + R[z].w[1][0] + R[z].w[1][1];
            const v = at(p, order.slice(0, 4).map(z => (z ? R[z].w[st][a] / total(z) : 0)));
            if (f) { rect(ctx, x - 18, Yb - v * H, 56, v * H, K.off); mono(ctx, (f.w[st][a] / total(order[k])).toFixed(3), x + 10, Yb - v * H - 12, { size: 14, color: K.off }); }
          });
        });
        if (f) F.facts(ctx, 590, 90, 340, [['share of state 1', fx(f.share[0]), K.off], ['share of state 2', fx(f.share[1]), K.off], ['fitted P(right)', fx(f.p), K.pol], ['mean Q of the fit', fx(f.value), K.val]], { title: ['', 'weights exp(Q)', 'weights exp(Adv)', 'weights q(a | s)'][k], size: 16, lh: 36 });
        else ['The policy cannot see the state:', 'one number P(right) for both.', 'Left is best in state 1, by 1.', 'Right is best in state 2, by 1.5.', 'The data holds each pair equally often.'].forEach((l, i) => tx(ctx, l, 596, 120 + 40 * i, { align: 'left', size: 16, color: i < 2 ? K.pol : C.GREY_A }));
      });
      fade(ctx, W(p, 4), () => {
        seg(ctx, 380, 90, 380, 345, C.GREY_C, { width: 1.4 });
        [['weights exp(Q)', 'q'], ['weights exp(Adv)', 'adv'], ['weights q(a | s)', 'norm']].forEach(([n, z], i) => { const y = 130 + 85 * i; tx(ctx, n, 360, y, { align: 'right', size: 16 }); rect(ctx, 380, y - 16, 400 * R[z].p, 32, K.pol, 0.75); mono(ctx, `P(right) = ${fx(R[z].p)}`, 380 + 400 * R[z].p + 12, y, { align: 'left', size: 16, color: K.pol }); });
      });
      foot(ctx, p, [['η = 1; Adv is Q minus the mean of Q in its state', K.adv], ['148.4, 54.6 against 1.0, 4.5', K.off], ['1.65, 0.61 against 0.47, 2.12', K.off], ['0.731, 0.269 and 0.182, 0.818, each pair sums to 1', K.off], ['one regression, three choices of weight']], 446);
    }, { st: 0 });
    s.step('Every method of this family ends in the same regression: maximise the weighted log-likelihood of actions. They differ in the weights. Here one simple policy must serve two states, and state 1 is worth 2.5 to 5 more than state 2, whatever the agent does.');
    s.step('**Weights exp(Q).** State 1 takes 97 percent of the total weight, only because it is a good place to be. The fit follows state 1 and goes left: P(right) = 0.283.', t => go(t, L, 1));
    s.step('**Weights exp(Adv).** Subtracting the value of the state removes that. Now the two states count about equally, 0.47 and 0.53, and the fit leans right, where more is at stake.', t => go(t, L, 2));
    s.step('**Weights divided by Z(s).** This is the E step as derived: in each state the weights are a distribution over actions. Here Q and Adv give the same result, since a constant per state cancels.', t => go(t, L, 3));
    s.step('So Q or advantage is a matter of taste only if Z(s) is computed. Methods that drop Z(s), as AWR and AWAC do in practice, need the advantage, or states with large values take over the batch.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: the soft maximum
  (function soft() {
    const s = new Scene('#s-soft', { height: 460 });
    const S = D.soft, Qv = [1, 0.8, 0], Yb = 340, H = 220, uni = [1 / 3, 1 / 3, 1 / 3], pol = [uni, uni, S.pi, S.pi, S.pi];
    const ax = (yr, yt, ylab) => F.axes({ x: 110, y: 60, w: 740, h: 300, xr: [0.01, 10], yr, logx: true, xt: [0.01, 0.1, 1, 10], yt, xlab: 'temperature α (logarithmic scale)', ylab });
    const V = ax([0, 2.5], [0, 0.5, 1, 1.5, 2, 2.5], 'value'), P = ax([0, 1], [0, 0.25, 0.5, 0.75, 1], 'probability'), cc = S.curve;
    P.dx = 0;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      kind(ctx, p, [['shown: action values in one state', K.val], ['shown: two policies, scored by mean Q plus α times entropy', K.pol], ['shown: the best policy, softmax(Q/α)', K.pol], ['shown: the soft value of the state', K.val], ['shown: the best policy at each temperature', K.pol]]);
      fade(ctx, only(p, [0, 1, 2]), () => {
        seg(ctx, 60, Yb, 400, Yb, C.GREY_C, { width: 1.3 });
        Qv.forEach((q, i) => {
          const x = 80 + 110 * i; rect(ctx, x, Yb - q * H, 40, q * H, K.val); mono(ctx, String(q), x + 20, Yb - q * H - 12, { color: K.val, size: 15 });
          fade(ctx, G(p, 1), () => { const v = at(p, pol.map(z => z[i])); rect(ctx, x + 46, Yb - v * H, 40, v * H, K.pol); mono(ctx, pol[k][i].toFixed(2), x + 66, Yb - v * H - 12, { color: K.pol, size: 15 }); });
          math(ctx, `a_{${i + 1}}`, x + 43, Yb + 20, { color: K.act });
        });
        fade(ctx, W(p, 0), () => F.facts(ctx, 520, 110, 340, [['hard maximum', '1.000', K.val], ['mean under a uniform policy', '0.600', K.val]], { title: 'two ways to value the state', size: 16, lh: 36 }));
        fade(ctx, G(p, 1), () => {
          ['policy', 'mean Q', '+ α H', '= score'].forEach((h, i) => tx(ctx, h, [530, 650, 760, 870][i], 100, { size: 15, color: [K.pol, K.val, K.pol, K.hi][i] }));
          [['uniform', S.tab.uniform, 1], ['greedy', S.tab.greedy, 1], ['softmax', S.tab.softmax, 2]].forEach(([n, r, st], j) => fade(ctx, G(p, st), () => { const y = 150 + 50 * j; tx(ctx, n, 530, y, { size: 16 }); r.forEach((v, i) => mono(ctx, fx(v), [650, 760, 870][i], y, { size: 16, color: [K.val, K.pol, K.hi][i] })); }));
        });
        fade(ctx, W(p, 2), () => tx(ctx, 'α log(e^{2} + e^{1.6} + e^{0}) = 0.5 · log 13.34 = 1.295', 700, 312, { size: 16, color: K.hi }));
      });
      fade(ctx, W(p, 3), () => {
        V.draw(ctx);
        [[1, 'maximum of Q'], [0.6, 'mean of Q']].forEach(([y, n], i) => { seg(ctx, 110, V.Y(y), 850, V.Y(y), C.GREY_C, { dash: [4, 5], width: 1.4 }); tx(ctx, n, 118, V.Y(y) + (i ? 14 : 14), { size: 14, align: 'left', color: C.GREY_B }); });
        F.polyline(ctx, V, cc.map(q => [q[0], q[1]]).filter(q => q[1] <= 2.5), K.val); F.polyline(ctx, V, cc.map(q => [q[0], q[2]]), K.off);
        tx(ctx, 'V = α log ∑ exp(Q/α)', V.X(0.75), V.Y(2.2), { size: 15, color: K.val, align: 'right' }); tx(ctx, 'V − α log 3', V.X(0.62), V.Y(0.88), { size: 15, color: K.off, align: 'left' });
      });
      fade(ctx, W(p, 4), () => {
        P.draw(ctx);
        seg(ctx, 110, P.Y(1 / 3), 850, P.Y(1 / 3), C.GREY_C, { dash: [4, 5], width: 1.4 });
        [K.pol, C.BLUE, C.GREY_B].forEach((c, i) => F.polyline(ctx, P, cc.map(q => [q[0], q[3 + i]]), c));
        tx(ctx, 'a_{1}, Q = 1', P.X(0.2), P.Y(0.9), { size: 15, color: K.pol, align: 'left' }); tx(ctx, 'a_{2}, Q = 0.8', P.X(0.025), P.Y(0.14), { size: 15, color: C.BLUE, align: 'left' }); tx(ctx, 'a_{3}, Q = 0', P.X(0.9), P.Y(0.1), { size: 15, color: C.GREY_B, align: 'left' });
        tx(ctx, '1/3', 870, P.Y(1 / 3), { size: 15, color: C.GREY_B });
      });
      foot(ctx, p, [['α = 0.5 in the first three steps', K.hi], ['randomness is worth 0.5 · log 3 = 0.549 here', K.pol], ['no policy scores higher', K.hi], ['α to 0: both curves meet at the maximum', K.val], ['α to 0: greedy.  α to infinity: uniform.', K.pol]], 432);
    }, { st: 0 });
    s.step('One state with three actions worth 1, 0.8 and 0. Ordinary value iteration takes the maximum. What is the state worth if the policy is also paid α for each unit of entropy?');
    s.step('**Score two policies** by mean Q plus α times entropy, with α = 0.5. The uniform policy loses in mean value and wins more in entropy: 1.149 against 1.000 for the greedy one.', t => go(t, L, 1));
    s.step('**The best score** belongs to softmax(Q/α). It keeps the bad third action rare and hesitates between the two good ones. Its score is α log ∑ exp(Q/α) = 1.295, the soft maximum.', t => go(t, L, 2));
    s.step('**The soft value as α changes.** It starts at the hard maximum and rises above it, because entropy counts as extra pay. Subtract α log 3, the pay of a uniform policy, and it falls from the maximum to the mean.', t => go(t, L, 3));
    s.step('**The policy as α changes.** Cold means greedy, hot means uniform. The two good actions become alike long before the bad one catches up. With one state and one decision, this is the whole story.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ the grid
  const GR = D.grid, ROWS = ['...+', '.#.-', '....'], idx = {}, DIR = [[0, -1], [0, 1], [-1, 0], [1, 0]];
  GR.cells.forEach((c, i) => { idx[c] = i; });
  // o: pi (one row of four probabilities per cell; the arrow length is proportional to the probability), V, hi
  function world(ctx, x, y, c, o = {}) {
    ROWS.forEach((row, r) => [...row].forEach((ch, q) => {
      const X = x + q * c, Yy = y + r * c, i = idx[[r, q]], cx = X + c / 2, cy = Yy + c / 2;
      if (ch === '#') { rect(ctx, X + 1, Yy + 1, c - 2, c - 2, C.GREY_D, 1); return; }
      const on = o.hi === i && i !== undefined;
      ctx.save(); ctx.strokeStyle = on ? K.hi : C.GREY_D; ctx.lineWidth = on ? 3 : 1; ctx.strokeRect(X + 2, Yy + 2, c - 4, c - 4); ctx.restore();
      if (ch !== '.') { mono(ctx, ch === '+' ? '+1' : '−1', cx, cy, { size: 20, color: ch === '+' ? K.rew : K.bad }); return; }
      const ay = o.V ? cy + c * 0.13 : cy, m = o.V ? 0.3 : 0.42;
      if (o.V) mono(ctx, fx(o.V[i], 2), cx, Yy + 15, { size: 14, color: K.val });
      DIR.forEach(([dx, dy], a) => { const l = o.pi[i][a] * c * m; if (l > 1.5) vec(ctx, cx, ay, cx + dx * l, ay + dy * l, K.pol, { width: 2.6, head: 7 }); });
      dot(ctx, cx, ay, K.pol, 2.5);
    }));
  }

  // ------------------------------------------------------------------ Scene 10: temperature on the grid
  (function temperature() {
    const s = new Scene('#s-grid', { height: 490 });
    const pick = [0.001, 0.02, 0.1, 0.1, 20, 20], sol = pick.map(a => GR.sol.find(q => q.alpha === a)), c = 98;
    const mix = (p, key) => { const i = Math.floor(p.st), j = Math.min(5, i + 1), f = p.st - i; return sol[i][key].pi.map((row, r) => row.map((v, a) => lerp(v, sol[j][key].pi[r][a], f))); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), hi = k === 3 ? GR.door : null;
      kind(ctx, p, [['shown: soft-optimal policies; an arrow’s length is the probability of the action', K.pol]]);
      [['ent', 'reward + α · entropy', 50], ['kl', 'reward − α · KL(π || uniform)', 518]].forEach(([key, name, x]) => {
        const q = sol[k][key];
        tx(ctx, name, x + 2 * c, 62, { size: 16, color: key === 'ent' ? K.pol : K.off });
        world(ctx, x, 84, c, { pi: mix(p, key), hi });
        tx(ctx, 'mean discounted reward from the lower left corner', x, 400, { align: 'left', size: 14 }); mono(ctx, fx(q.ret, 2), x + 4 * c, 400, { align: 'right', size: 16, color: K.rew });
        tx(ctx, 'episode over within 50 moves', x, 426, { align: 'left', size: 14 }); mono(ctx, `${(100 * q.over).toFixed(0)}%`, x + 4 * c, 426, { align: 'right', size: 16, color: q.over < 0.5 ? K.bad : C.WHITE });
      });
      mono(ctx, `α = ${pick[k]}`, 480, 62, { size: 17, color: K.hi });
      foot(ctx, p, [['almost no bonus: both are the greedy policy'], ['a little randomness, the same goal'], ['the same temperature, two different behaviours', K.bad], ['beside +1:  right has 0.13 on the left picture, 0.85 on the right', K.hi], ['left: stay in the game.  right: a fair four-sided die'], ['each extra move is worth up to α log 4 on the left, at most 0 on the right', K.hi]], 466);
    }, { st: 0 });
    s.step('A grid with slips: a move goes as intended with probability 0.8 and to each side with 0.1, and γ = 0.9. Entering +1 or −1 ends the episode. We solve for the best policy exactly, with two bonuses that differ by a constant, α log 4 for every move.');
    s.step('**α = 0.02.** Both policies hesitate where it costs little and stay firm beside the −1.', t => go(t, L, 1));
    s.step('**α = 0.1.** With the entropy bonus only 22 percent of the episodes are over after 50 moves. With the KL penalty practically all are.', t => go(t, L, 2));
    s.step('Look at the cell beside +1. On the left the favourite action is now to walk away from the goal, with probability 0.50. The agent would rather keep collecting entropy than finish.', t => go(t, L, 3));
    s.step('**α = 20.** On the right the policy is practically uniform. On the left it is not: it steers away from both exits, because the end of the episode ends the bonus.', t => go(t, L, 4));
    s.step('**The constant matters.** Entropy is positive, so living longer pays. Minus the KL divergence is never positive, so it does not. The survey calls the difference a constant. That is harmless for a fixed horizon and changes the task when the agent can end the episode.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: soft policy iteration
  (function softpi() {
    const s = new Scene('#s-softpi', { height: 460 });
    const R = D.softpi, rd = [0, 0, 1, 2, 5], c = 112;
    const A = F.axes({ x: 620, y: 80, w: 300, h: 260, xr: [0, 5], yr: [1e-8, 1], logy: true, xt: [0, 1, 2, 3, 4, 5], yt: [1, 1e-2, 1e-4, 1e-6, 1e-8], fy: v => ({ 1: '1', 0.01: '0.01', 0.0001: '0.0001', 0.000001: '10⁻⁶', 0.00000001: '10⁻⁸' }[v]), xlab: 'round', ylab: 'largest gap to V* (log scale)', ylabDx: 72 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), q = R.rows[rd[k]];
      kind(ctx, p, [['shown: the uniform policy and its soft value', K.pol], ['shown: the new policy of one cell', K.pol], ['shown: a policy and its soft value', K.pol], ['shown: a policy and its soft value', K.pol], ['shown: the soft-optimal policy and V*', K.pol]]);
      world(ctx, 40, 50, c, { pi: q.pi, V: q.V, hi: k === 1 ? GR.start : null });
      tx(ctx, `round ${rd[k]}`, 264, 414, { size: 16, color: K.hi });
      fade(ctx, W(p, 1), () => {
        tx(ctx, 'the lower left cell', 755, 78, { size: 16, color: K.hi });
        ['action', 'Q', 'new π'].forEach((h, i) => tx(ctx, h, [640, 760, 880][i], 118, { size: 15, color: [K.act, K.val, K.pol][i] }));
        ['up', 'down', 'left', 'right'].forEach((a, i) => { const y = 156 + 38 * i; tx(ctx, a, 640, y, { size: 16, color: K.act }); mono(ctx, fx(R.q0[i], 4), 760, y, { size: 16, color: K.val }); mono(ctx, fx(R.p1[i]), 880, y, { size: 16, color: K.pol }); });
        tx(ctx, 'π = exp(Q / 0.02) / ∑ exp(Q / 0.02)', 755, 330, { size: 16, color: K.pol });
      });
      fade(ctx, only(p, [0, 2, 3, 4]), () => {
        A.draw(ctx);
        const n = k === 4 ? 4 : rd[k], pts = R.rows.slice(0, 5).map((v, i) => [i, v.gap]);
        F.polyline(ctx, A, pts.slice(0, n + 1), K.adv, { width: 2 });
        pts.slice(0, n + 1).forEach(v => dot(ctx, A.X(v[0]), A.Y(v[1]), K.adv, 5));
        if (k === 4) tx(ctx, 'round 5: rounding error', 916, 60, { size: 14, color: K.adv, align: 'right' });
      });
      foot(ctx, p, [['value of the lower left cell 0.17, largest gap 0.85'], ['differences of 0.02 in Q change the odds by a factor e', K.pol], ['value of the lower left cell 0.53, largest gap 0.10'], ['largest gap 0.008'], ['value of the lower left cell 0.56; no Q-value fell in any round', K.val]], 440);
    }, { st: 0 });
    s.step('**Policy evaluation**, exactly. In each cell the arrows are the uniform policy and the green number is its soft value at α = 0.02: discounted reward plus 0.02 times the entropy still to come.');
    s.step('**Policy improvement** in one cell. Take the Q-values under the old policy, divide by α, and apply a softmax. Up is ahead by 0.03, so it gets the most probability, and the others keep some.', t => go(t, L, 1));
    s.step('**Round 1.** Every cell was improved in this way and the new policy evaluated. The value of the lower left cell went from 0.17 to 0.53.', t => go(t, L, 2));
    s.step('**Round 2.** The largest gap to the best soft value was 0.10 and is now 0.008. The axis is logarithmic, and still each segment is steeper than the last.', t => go(t, L, 3));
    s.step('**Round 5.** Only rounding error is left. The limit agrees with soft value iteration, and in no round did any Q-value fall. Soft actor-critic does the same two steps, with networks, samples and one gradient step at a time.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 12: Algorithm 11
  (function sac() {
    const s = new Scene('#s-sac', { width: 660, height: 480, code: { title: 'Algorithm 11: the three losses', lang: 'py',
      lines: [['1', 's, a, r, s2 = buffer.sample()'], ['2', 'a2, logp2 = π(s2)'], ['3', 'q2 = min(Qbar1, Qbar2)(s2, a2)'], ['4', 'y = r + γ*(q2 - α*logp2)'], ['5', 'J_Q = (Q1(s,a)-y)**2 + (Q2(s,a)-y)**2'], ['6', 'wbar = ρ*wbar + (1-ρ)*w'], ['7', 'anew, logp = π(s)'], ['8', 'J_π = α*logp - mean(Q1,Q2)(s, anew)'], ['9', 'J_α = -α*(logp + Hbar)']],
      vars: { y: K.hi, r: K.rew, q2: K.val, logp2: K.pol, logp: K.pol, π: K.pol, α: C.WHITE, a2: K.act, anew: K.act, a: K.act, Q1: K.val, Q2: K.val, Qbar1: K.val, Qbar2: K.val, w: K.val, wbar: K.val } } });
    const A = F.axes({ x: 90, y: 60, w: 530, h: 310, xr: [0, 4000], yr: [0, 0.4], xt: [500, 1000, 2000, 3000, 4000], yt: [0, 0.1, 0.2, 0.3, 0.4], fy: v => v.toFixed(1), xlab: 'environment steps', ylab: 'V* − V of the policy, mean over states', ylabDx: 48 });
    const box = (ctx, x, y, w, h, name, color, on) => panel(ctx, x, y, w, h, { color: on ? K.hi : color, title: name, titleColor: color, width: on ? 3 : 1.5, fill: color, fillAlpha: 0.08 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      kind(ctx, p, [['shown: one stored transition', K.off], ['shown: a fresh action from the current policy', K.pol], ['shown: the target, a number held constant', K.hi], ['shown: two critic losses', K.val], ['shown: the slow copies of the critics', K.val], ['shown: the policy’s loss at a fresh action', K.pol], ['shown: the temperature’s loss', C.WHITE], ['shown: a policy graded by dynamic programming', K.pol]], { x: 330 });
      fade(ctx, only(p, [0, 1, 2, 3, 4, 5, 6]), () => {
        box(ctx, 20, 50, 190, 128, 'replay buffer', K.off, k === 0); box(ctx, 235, 50, 190, 128, 'policy π_{θ}', K.pol, k === 1 || k === 5); box(ctx, 450, 50, 190, 128, 'slow critics', K.val, k === 1 || k === 4);
        box(ctx, 20, 200, 190, 128, 'critics Q_{1}, Q_{2}', K.val, k === 3 || k === 4); box(ctx, 235, 200, 405, 128, 'target y', K.hi, k === 2); 
        mono(ctx, 's, a,  r = −0.5,', 115, 104, { size: 15, color: K.off }); mono(ctx, 's2', 115, 132, { size: 15, color: K.off });
        fade(ctx, only(p, [1, 2, 3, 4]), () => { mono(ctx, 'a2 ~ π(s2)', 330, 104, { size: 15, color: K.act }); mono(ctx, 'logp2 = −0.3', 330, 132, { size: 15, color: K.pol }); mono(ctx, 'Qbar1 = 2.0', 545, 104, { size: 15, color: K.val }); mono(ctx, 'Qbar2 = 1.6', 545, 132, { size: 15, color: k === 1 || k === 2 ? K.hi : K.val }); });
        fade(ctx, G(p, 2), () => { mono(ctx, '−0.5 + 0.9·(1.6 − 0.2·(−0.3))', 437, 256, { size: 15 }); mono(ctx, 'y = 0.994', 437, 292, { size: 18, color: K.hi }); });
        fade(ctx, only(p, [3, 4]), () => { mono(ctx, 'Q1(s,a) = 1.2', 115, 246, { size: 14, color: K.val }); mono(ctx, '(1.2 − y)² = 0.042', 115, 268, { size: 13 }); mono(ctx, 'Q2(s,a) = 0.7', 115, 292, { size: 14, color: K.val }); mono(ctx, '(0.7 − y)² = 0.086', 115, 314, { size: 13 }); });
        fade(ctx, only(p, [5, 6]), () => { mono(ctx, 'anew ~ π(s)', 330, 104, { size: 15, color: K.act }); mono(ctx, 'logp = 0.4', 330, 132, { size: 15, color: K.pol }); mono(ctx, 'Q1(s,anew) = 1.3', 115, 250, { size: 14, color: K.val }); mono(ctx, 'Q2(s,anew) = 0.9', 115, 276, { size: 14, color: K.val }); mono(ctx, 'mean 1.1', 115, 304, { size: 14, color: K.val }); });
        const eq = [['the state and action are old, the reward and next state are facts', K.off], ['the buffer’s own next action is not used', K.act], ['minimum of the slow critics, plus the entropy bonus 0.06', K.hi], ['J_{Q} = 0.042 + 0.086', K.val], ['wbar = 0.98 wbar + 0.02 w', K.val], ['J_{π} = 0.2 · 0.4 − 1.1 = −1.02', K.pol], ['slope of J_{α} = −(0.4 − 1) = +0.6, so descent lowers α']][k];
        if (eq) fade(ctx, W(p, k), () => tx(ctx, eq[0], 330, 372, { size: 16, color: eq[1] || C.WHITE }));
      });
      fade(ctx, W(p, 7), () => {
        A.draw(ctx);
        const S = D.sac, z = n => S.marks.map((m, i) => [m, S.runs[n].gap[i], S.runs[n].gse[i]]).filter(q => q[0] >= 500);
        seg(ctx, 90, A.Y(S.best), 620, A.Y(S.best), POST, { dash: [6, 5], width: 1.6 }); tx(ctx, `best squashed Gaussian policy, ${fx(S.best)}`, 610, A.Y(S.best) + 15, { size: 14, color: POST, align: 'right' });
        F.polyline(ctx, A, z('2').map(q => [q[0], q[1]]), K.pol, { dots: true });
        z('2').forEach(q => seg(ctx, A.X(q[0]), A.Y(q[1] - q[2]), A.X(q[0]), A.Y(q[1] + q[2]), K.pol, { width: 2 }));
        tx(ctx, 'Algorithm 11, mean and standard error, 20 seeds', 610, A.Y(0.21), { size: 14, color: K.pol, align: 'right' });
        tx(ctx, 'steps 0 and 250 lie far above this axis, at 5.1 and 5.0', 610, A.Y(0.36), { size: 14, color: C.GREY_B, align: 'right' });
      });
      foot(ctx, p, [null, null, null, null, null, null, null, ['0.073 (standard error 0.005) after 4,000 steps', K.pol]], 448, { x: 330 });
    }, { st: 0 });
    s.step('One transition from the replay buffer, with small numbers chosen by hand. γ = 0.9 and α = 0.2. Some older policy produced it, and that does not matter for what follows.', { hl: ['1'], tok: ['r', 'a'], watch: { r: '−0.5' }, trace: '' });
    s.step('**A fresh next action** is drawn from the current policy at s2. Its log-density is −0.3. The two slow critics judge it: 2.0 and 1.6.', { hl: ['2', '3'], tok: ['a2', 'logp2', 'Qbar1', 'Qbar2'], watch: { logp2: '−0.3', q2: 1.6 }, trace: '' }, t => go(t, L, 1));
    s.step('**The target** takes the lower judgment, adds the entropy bonus −α log π, discounts, and adds the reward. No gradient flows through it.', { hl: ['4'], tok: ['y', 'r', 'q2', 'logp2'], watch: { logp2: '−0.3', q2: 1.6, y: 0.994 }, trace: '-0.5 + 0.9*(1.6 + 0.06) = 0.994' }, t => go(t, L, 2));
    s.step('**Loss 1, the critics.** Both are pulled toward the same y, by squared error at the stored action. This is the sampled form of policy evaluation.', { hl: ['5'], tok: ['Q1', 'Q2', 'y'], watch: { y: 0.994, J_Q: 0.129 }, trace: '' }, t => go(t, L, 3));
    s.step('After the gradient step the slow copies move a little toward the critics. In our run they keep 98 percent of the old weights each time.', { hl: ['6'], tok: ['w', 'wbar'], watch: { ρ: 0.98 }, trace: '' }, t => go(t, L, 4));
    s.step('**Loss 2, the policy.** Draw a fresh action at s and ask for α log π minus the mean critic. The gradient reaches θ through the sampled action. This is the KL projection of policy improvement, without its constant.', { hl: ['7', '8'], tok: ['anew', 'logp', 'Q1', 'Q2'], watch: { logp: 0.4, J_π: '−1.02' }, trace: '0.2*0.4 - 1.1 = -1.02' }, t => go(t, L, 5));
    s.step('**Loss 3, the temperature.** The target entropy is −1. This sample says that the entropy is about −0.4, more random than asked for, so α goes down. One sample is noisy, and a minibatch averages many.', { hl: ['9'], tok: ['α', 'logp'], watch: { logp: 0.4, Hbar: '−1' }, trace: '' }, t => go(t, L, 6));
    s.step('**Against the exact answer.** A small control problem of ours, α fixed at 0.1. Dynamic programming gives V* and grades each learned policy. The gap falls to 0.073. Even the best squashed Gaussian leaves 0.036, because V* allows every density.', { hl: [], tok: [], watch: { seeds: 20 }, trace: '' }, t => go(t, L, 7));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 13: two critics
  (function critics() {
    const s = new Scene('#s-critics', { height: 470 });
    const Z = D.critics, X = i => 100 + 110 * i, Y0 = 220, H = 62;
    const A = F.axes({ x: 110, y: 60, w: 740, h: 310, xr: [0.05, 10], yr: [-0.75, 1.25], logx: true, xt: [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10], yt: [-0.5, 0, 0.5, 1], fy: v => fx(v, 1), xlab: 'temperature α, in units of the critics’ error (logarithmic scale)', ylab: 'mean error of the target' });
    const rows = Z.rows, line = j => rows.map(q => [q[0], q[j]]);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      kind(ctx, p, [['shown: one critic’s estimates; the true values are all 0', K.val], ['shown: the policy that one critic asks for', K.pol], ['shown: two critics, and the policy their average asks for', K.pol], ['shown: the error of the target, averaged over 400,000 draws'], ['shown: the error of the target, averaged over 400,000 draws'], ['shown: the error of the target, averaged over 400,000 draws']]);
      fade(ctx, only(p, [0, 1, 2]), () => {
        seg(ctx, 60, Y0, 520, Y0, C.GREY_B, { width: 1.6 }); tx(ctx, 'true value 0', 566, Y0, { size: 14, color: C.GREY_B });
        const pol = k === 2 ? Z.pb : Z.pa;
        for (let i = 0; i < 4; i++) {
          const v1 = Z.draw[0][i], v2 = Z.draw[1][i];
          const bar = (x, v, c, w) => { rect(ctx, x, Math.min(Y0, Y0 - v * H), w, Math.abs(v) * H, c); mono(ctx, fx(v, 1), x + w / 2 + (i === 2 ? (c === K.val ? -5 : 6) : 0), v >= 0 ? Y0 - v * H - 11 : Y0 - v * H + 13, { size: 14, color: c }); };
          bar(X(i) - 34, v1, K.val, 30); fade(ctx, W(p, 2), () => bar(X(i) + 2, v2, C.GREEN_D || C.GREY_B, 30));
          fade(ctx, G(p, 1), () => { mono(ctx, fx(pol[i]), X(i), 352, { size: 16, color: pol[i] > 0.5 ? K.hi : K.pol }); });
          math(ctx, `a_{${i + 1}}`, X(i), 318, { color: K.act });
        }
        fade(ctx, G(p, 1), () => tx(ctx, 'π', 44, 352, { size: 17, color: K.pol, font: 'math' }));
        fade(ctx, W(p, 1), () => F.facts(ctx, 640, 110, 290, [['target: ∑ π Q_{1}', fx(Z.ta, 2), K.bad], ['truth', '0', C.WHITE]], { title: 'one critic', size: 16, lh: 34 }));
        fade(ctx, W(p, 2), () => F.facts(ctx, 640, 110, 290, [['target: ∑ π min(Q_{1}, Q_{2})', fx(Z.tb, 2), K.hi], ['truth', '0', C.WHITE]], { title: 'two critics', size: 16, lh: 34 }));
      });
      fade(ctx, G(p, 3), () => {
        A.draw(ctx); seg(ctx, 110, A.Y(0), 850, A.Y(0), C.GREY_B, { width: 1.8 });
        F.polyline(ctx, A, line(1), K.bad, { dots: true }); tx(ctx, 'one critic', A.X(1.15), A.Y(0.72), { size: 15, color: K.bad, align: 'left' });
        fade(ctx, G(p, 4), () => { F.polyline(ctx, A, line(2), K.val, { dots: true }); tx(ctx, 'minimum of two critics', A.X(0.055), A.Y(0.3), { size: 15, color: K.val, align: 'left' }); });
        fade(ctx, G(p, 5), () => { F.polyline(ctx, A, line(3), C.WHITE, { dots: true, width: 1.6 }); tx(ctx, 'one critic chooses, another grades', A.X(0.055), A.Y(0) + 22, { size: 15, color: C.WHITE, align: 'left' }); });
      });
      foot(ctx, p, [['critic errors are normal with standard deviation 1'], ['α = 0.2:  0.989 · 1.6 + 0.011 · 0.7 = 1.59', K.bad], ['the policy trusts a_{2}, critic 1 objects: 0.7 in place of 2.4', K.hi], ['from +1.03 for a greedy policy to 0.08 at α = 10', K.bad], ['the error changes sign near α = 0.4', K.val], ['no bias, but nobody guards against a bad choice']], 444);
    }, { st: 0 });
    s.step('Four actions that are all worth exactly 0, and one critic with random errors. This draw was picked: the critic has one clear favourite, and a second critic will disagree with it. The first action is overrated by 1.6.');
    s.step('**The policy follows the critic.** At α = 0.2 it puts 0.989 on the overrated action, and the target then asks the same critic what that action is worth. The answer is 1.59, and the truth is 0.', t => go(t, L, 1));
    s.step('**A second critic** with its own errors. The average of the two now prefers the second action. The target uses the lower judgment of each action, so this draw gives 0.68. It is still too high, but no longer by as much as the larger mistake.', t => go(t, L, 2));
    s.step('**Averaged over many draws**, with one critic. The error is largest for a nearly greedy policy and shrinks as α grows: a soft policy exploits mistakes less. It never becomes negative.', t => go(t, L, 3));
    s.step('**The minimum of two.** For cold policies most of the bias is gone, 0.12 in place of 0.99 at α = 0.2. For warm policies the minimum is too low. Two critics trade one bias for another, and which is smaller depends on α.', t => go(t, L, 4));
    s.step('**For comparison**, let one critic choose and an independent one grade, as double Q-learning does. The mean error is 0 at every α. The minimum is a deliberate preference for erring low.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 14: the squashed Gaussian
  (function squash() {
    const s = new Scene('#s-squash', { height: 480 });
    const Z = D.squash, mu = 0.4, sd = 0.7;
    const U = F.axes({ x: 60, y: 70, w: 380, h: 290, xr: [-3, 3], yr: [0, 0.7], xt: [-3, -2, -1, 0, 1, 2, 3], yt: [0, 0.2, 0.4, 0.6], fx: v => fx(v, 0), xlab: 'u, before squashing', ylab: 'density', ylabDx: 42 });
    const A = F.axes({ x: 530, y: 70, w: 390, h: 290, xr: [-1, 1], yr: [0, 1.4], xt: [-1, -0.5, 0, 0.5, 1], yt: [0, 0.4, 0.8, 1.2], fx: v => fx(v, 1), xlab: 'a = tanh(u)', ylab: 'density', ylabDx: 42 });
    const B = F.axes({ x: 110, y: 70, w: 740, h: 290, xr: [-1, 1], yr: [0, 3], xt: [-1, -0.5, 0, 0.5, 1], yt: [0, 1, 2, 3], fx: v => fx(v, 1), xlab: 'action a', ylab: 'density' });
    const dens = (m, sg) => span(-0.9995, 0.9995, 800).map(a => [a, gauss(Math.atanh(a), m, sg) / (1 - a * a)]);
    const clip = (pts, top) => pts.map(q => [q[0], Math.min(q[1], top)]);
    const area = (ctx, P, lo, hi, f, c) => { ctx.save(); ctx.globalAlpha *= 0.45; ctx.fillStyle = c; ctx.beginPath(); ctx.moveTo(P.X(lo), P.Y(0)); span(lo, hi, 40).forEach(x => ctx.lineTo(P.X(x), P.Y(f(x)))); ctx.lineTo(P.X(hi), P.Y(0)); ctx.fill(); ctx.restore(); };
    const soft = span(-1, 1, 200).map(a => [a, Math.exp(-10 * (a - 0.6) ** 2) / Z.Z]), last = Z.bad[3];
    const strips = [[-0.6, -0.1, K.act], [1, 1.5, K.state]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      kind(ctx, p, [['shown: the policy’s density before squashing', K.pol], ['shown: equal widths of u on the axis of a'], ['shown: the density of u, wrongly read as a density of a', K.bad], ['shown: the policy’s true density over actions', K.pol], ['shown: the exact softmax policy and the best squashed Gaussian', K.pol], ['shown: the policy trained without the correction', K.bad]]);
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        U.draw(ctx);
        F.polyline(ctx, U, span(-3, 3, 200).map(u => [u, gauss(u, mu, sd)]), K.pol);
        fade(ctx, only(p, [1, 2, 3]), () => {
          A.draw(ctx);
          strips.forEach(([a, b, c]) => { area(ctx, U, a, b, u => gauss(u, mu, sd), c); });
          fade(ctx, W(p, 1), () => strips.forEach(([a, b, c], j) => { rect(ctx, A.X(Math.tanh(a)), 270, A.X(Math.tanh(b)) - A.X(Math.tanh(a)), 90, c, 0.5); mono(ctx, (Math.tanh(b) - Math.tanh(a)).toFixed(3), A.X((Math.tanh(a) + Math.tanh(b)) / 2), 254, { color: c, size: 15 }); }));
        });
        fade(ctx, W(p, 1), () => strips.forEach(([a, b, c], j) => mono(ctx, '0.5', U.X((a + b) / 2), j ? U.Y(0.52) : U.Y(0.6), { color: c, size: 15 })));
        fade(ctx, only(p, [2, 3]), () => F.polyline(ctx, A, span(-0.9995, 0.9995, 400).map(a => [a, gauss(Math.atanh(a), mu, sd)]), K.bad, { dash: k === 3 ? [6, 5] : [], width: 2.4 }));
        fade(ctx, W(p, 2), () => tx(ctx, 'area 0.679', A.X(-0.45), A.Y(0.62), { size: 16, color: K.bad }));
        fade(ctx, W(p, 3), () => { strips.forEach(([a, b, c]) => area(ctx, A, Math.tanh(a), Math.tanh(b), v => gauss(Math.atanh(v), mu, sd) / (1 - v * v), c)); F.polyline(ctx, A, dens(mu, sd), K.pol); tx(ctx, 'area 1', A.X(-0.45), A.Y(0.75), { size: 16, color: K.pol }); });
        fade(ctx, W(p, 0), () => ['Bounded actions need a bounded policy.', 'Draw u from a normal distribution,', 'then set a = tanh(u), between −1 and 1.', 'μ = 0.4 and σ = 0.7 in this example.', 'What is the density of a?'].forEach((l, i) => tx(ctx, l, 530, 130 + 42 * i, { align: 'left', size: 16, color: i === 4 ? K.hi : C.GREY_A })));
      });
      fade(ctx, only(p, [4, 5]), () => {
        B.draw(ctx);
        F.polyline(ctx, B, soft, POST, { dash: [6, 5], width: 2 }); F.polyline(ctx, B, dens(Z.opt[0], Z.opt[1]), K.pol);
        fade(ctx, W(p, 4), () => { tx(ctx, 'exact softmax policy, exp(Q/α) / Z', B.X(-0.95), B.Y(2.6), { size: 15, color: POST, align: 'left' }); tx(ctx, 'trained with the correction: μ = 0.704, σ = 0.314', B.X(-0.95), B.Y(2.3), { size: 15, color: K.pol, align: 'left' }); });
        fade(ctx, W(p, 5), () => { F.polyline(ctx, B, clip(dens(last[1], last[2]), 3), K.bad, { width: 2.8 }); tx(ctx, 'without the correction, after 3,000 steps:', B.X(-0.95), B.Y(2.6), { size: 15, color: K.bad, align: 'left' }); tx(ctx, `μ = ${last[1].toFixed(2)}, σ = ${last[2].toFixed(2)}, ${(100 * last[3]).toFixed(0)}% beyond 0.95 (cut at the frame)`, B.X(-0.95), B.Y(2.3), { size: 15, color: K.bad, align: 'left' }); });
      });
      foot(ctx, p, [['log-density of u: −(u − 0.4)² / (2 · 0.49) − log(0.7 √(2π))', K.pol], ['tanh has slope 1 − a², so space near ±1 is squeezed'], ['a density must have area 1', K.bad], ['log π(a) = log N(u) − log(1 − a²)', K.pol], ['Q(a) = −2 (a − 0.6)², α = 0.2, KL between the two curves 0.066', K.val], ['after 30,000 steps σ = 87 and 99.9% of the actions lie beyond 0.95', K.bad]], 454);
    }, { st: 0 });
    s.step('SAC draws actions from a squashed Gaussian. The normal distribution on the left is the usual one. All three losses need log π(a), the log-density of the action itself, not of u.');
    s.step('**Squashing changes widths.** The two coloured strips are equally wide in u. Each has width 0.5 there. In a, the one near 0 keeps 0.437 and the one farther out is squeezed to 0.144.', t => go(t, L, 1));
    s.step('**The common mistake** is to use the density of u at u = artanh(a). As a function of a it has area 0.679, so it is not a density.', t => go(t, L, 2));
    s.step('**The correction.** Squeezed space holds the same probability in less width, so the density is divided by the slope 1 − a². Equal strips now have equal areas on both sides, and the total is 1.', t => go(t, L, 3));
    s.step('**Why it matters: train on it.** One state with a known Q. The exact answer is the softmax density. Minimising the policy loss with the correct log-density finds the best squashed Gaussian, close to it.', t => go(t, L, 4));
    s.step('**Without the correction** the loss rewards the spread of u, which is unlimited, in place of the spread of a. The policy drifts into the border: it calls itself random while it plays almost the same extreme action each time.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 15: the temperature loss
  (function temp() {
    const s = new Scene('#s-temp', { height: 450 });
    const T = D.temp, n = [0, 1, 2, 40, 40], row = n.map(i => T.rows[i]), Yb = 330, H = 230, lnH = a => { const e = [1, 0.8, 0].map(q => Math.exp((q - 1) / a)), z = e[0] + e[1] + e[2]; return -e.reduce((u, v) => u + (v / z) * Math.log(v / z || 1), 0); };
    const axis = (fxt, xlab) => F.axes({ x: 540, y: 60, w: 380, h: 290, xr: [0, 1.1], yr: [0, 1.2], xt: [0, 0.2, 0.4, 0.6, 0.8, 1], yt: [0, 0.4, 0.8, 1.2], fx: fxt, fy: v => v.toFixed(1), xlab, ylab: 'entropy of softmax(Q/α)' });
    const A = axis(v => v.toFixed(1), 'temperature α'), A10 = axis(v => (10 * v).toFixed(0), 'temperature α, for the larger rewards');
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      kind(ctx, p, [['shown: the policy at the present temperature', K.pol]]);
      seg(ctx, 60, Yb, 440, Yb, C.GREY_C, { width: 1.3 });
      [0, 1, 2].forEach(i => { const v = at(p, row.map(q => q[2 + i])), x = 90 + 120 * i; rect(ctx, x, Yb - v * H, 70, v * H, K.pol); mono(ctx, fx(row[k][2 + i]), x + 35, Yb - v * H - 13, { size: 15, color: K.pol }); mono(ctx, `Q = ${(k === 4 ? [10, 8, 0] : [1, 0.8, 0])[i]}`, x + 35, Yb + 22, { size: 14, color: K.val }); });
      (k === 4 ? A10 : A).draw(ctx);
      F.polyline(ctx, A, span(0.02, 1.1, 120).map(a => [a, lnH(a)]), C.GREY_A, { width: 2 });
      seg(ctx, 540, A.Y(0.8), 920, A.Y(0.8), K.hi, { dash: [6, 5], width: 1.8 }); tx(ctx, 'target entropy 0.8', 908, A.Y(0.8) + 16, { size: 14, color: K.hi, align: 'right' });
      T.rows.slice(0, n[k] + 1).forEach(q => dot(ctx, A.X(q[0]), A.Y(q[1]), K.pol, 3.5));
      dot(ctx, A.X(at(p, row.map(q => q[0]))), A.Y(at(p, row.map(q => q[1]))), K.hi, 7);
      foot(ctx, p, [['α = 1.000, entropy 1.025, slope of J(α) = 1.025 − 0.8 = +0.225', K.hi], ['α = 0.798, entropy 0.993', K.hi], ['α = 0.658, entropy 0.956', K.hi], ['α = 0.369, entropy 0.800', K.hi], ['rewards ten times larger: α = 3.69, the same policy', K.rew]], 424);
    }, { st: 0 });
    s.step('How large should α be? Fix the entropy instead. The state of Scene 9 again, with α = 1. The entropy of the policy is 1.025 and we ask for 0.8.');
    s.step('**One step of descent on J(α)**, taken on log α so that α stays positive. The slope of J is entropy minus target. It is positive, so α falls and the policy becomes sharper.', t => go(t, L, 1));
    s.step('**A second step.** The entropy is still above the target, so α falls again, by a little less.', t => go(t, L, 2));
    s.step('**After 40 steps** the entropy is 0.800 and α rests at 0.369. Below the target the slope would change sign and push α up.', t => go(t, L, 3));
    s.step('**Scale the rewards by ten.** The same target entropy now leads to α = 3.69, ten times larger, and to the same policy. The axis of α is relabelled to match. A fixed α would have given a nearly greedy one. That is the point of tuning the temperature by entropy.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 16: expected free energy
  (function efe() {
    const s = new Scene('#s-efe', { height: 480 });
    const Z = D.efe, Y = [150, 300], nm = ['look', 'pull left'], key = ['look', 'pull'];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      kind(ctx, p, [['shown: a belief about a hidden state, and two actions', K.state], ['shown: a cost of each action, from preferred outcomes', K.rew], ['shown: expected free energy as printed in (3.172)', C.WHITE], ['shown: the information each action gives about the hidden state', K.state], ['shown: expected free energy with the information subtracted', C.WHITE], ['shown: the posterior after looking', POST]]);
      panel(ctx, 30, 60, 210, 330, { color: K.state, title: 'hidden: the good arm' });
      const b = at(p, [0.5, 0.5, 0.5, 0.5, 0.5, 0.95]);
      [['left', b], ['right', 1 - b]].forEach(([n, v], i) => { const x = 75 + 80 * i; rect(ctx, x, 330 - 200 * v, 44, 200 * v, k === 5 ? POST : K.state, 0.7); mono(ctx, v.toFixed(2), x + 22, 330 - 200 * v - 12, { size: 15, color: k === 5 ? POST : K.state }); tx(ctx, n, x + 22, 350, { size: 15 }); });
      tx(ctx, k === 5 ? 'posterior, cue says left' : 'belief now', 135, 374, { size: 14 });
      Y.forEach((y, i) => { const on = (k === 1 || k === 2) ? i === 1 : k === 4 ? i === 0 : false; panel(ctx, 270, y - 60, 250, 120, { color: on ? K.hi : K.act, width: on ? 3 : 1.5, title: nm[i], titleColor: K.act });
        (i ? ['pays with 0.8 if left is good,', 'with 0.2 if it is not'] : ['a cue names the good arm,', 'correct 95 times in 100']).forEach((l, j) => tx(ctx, l, 395, y - 10 + 24 * j, { size: 14 })); });
      const cols = [[1, 600, '−E log p(o)', 1, K.rew], [2, 720, 'KL term', null, C.WHITE], [2, 850, 'G as printed', 2, C.WHITE]], cols2 = [[3, 720, 'information', 0, K.state], [4, 850, 'G, usual form', 3, C.WHITE]];
      const put = ([st, x, h, j, c]) => { tx(ctx, h, x, 66, { size: 15, color: c }); Y.forEach((y, i) => mono(ctx, j === null ? '0' : fx(Z[key[i]][j]), x, y, { size: 17, color: c })); };
      fade(ctx, G(p, 1), () => put(cols[0]));
      fade(ctx, W(p, 2), () => { put(cols[1]); put(cols[2]); });
      fade(ctx, only(p, [3, 4]), () => put(cols2[0]));
      fade(ctx, W(p, 4), () => put(cols2[1]));
      fade(ctx, W(p, 5), () => F.facts(ctx, 690, 130, 250, [['pull now', '0.500', K.rew], ['look, then pull', '0.770', K.rew]], { title: 'chance of a payout', size: 15, lh: 34 }));
      foot(ctx, p, [['a payout has reward 0.5, every other outcome 0', K.rew], ['p(o) = exp(R(o)) / Z:  0.355 for a payout, 0.215 for each other outcome', K.rew], ['pulling looks better: 1.287 < 1.537', K.hi], ['mutual information between the hidden state and what will be seen', K.state], ['looking looks better: 1.537 − 0.495 = 1.042 < 1.287 − 0.193 = 1.094', K.hi], ['0.95 · 0.8 + 0.05 · 0.2 = 0.77', K.rew]], 440);
    }, { st: 0 });
    s.step('One of two arms is good: it pays with probability 0.8, the other with 0.2. The agent does not know which. It can pull the left arm at once, or first look at a cue. The hidden state is z, and the belief is even.');
    s.step('**The extrinsic term.** The agent’s model prefers outcomes in proportion to exp of their reward. A cue is never a preferred outcome, so by this measure looking costs more than pulling. Small is good.', t => go(t, L, 1));
    s.step('**The formula as printed** adds the KL divergence from the agent’s posterior to the true posterior. An agent that updates by Bayes’ rule has 0 there for every action. The ranking is unchanged, and curiosity plays no part.', t => go(t, L, 2));
    s.step('**Information.** How much will the outcome tell about z? Looking gives 0.495 nats of a possible 0.693, and pulling gives 0.193.', t => go(t, L, 3));
    s.step('**The usual expected free energy subtracts this information.** Now looking has the lower value. This is the epistemic drive that the text describes.', t => go(t, L, 4));
    s.step('**It pays off.** The cue says left, say. The posterior is 0.95, and pulling that arm then pays with probability 0.77 in place of 0.50.', t => go(t, L, 5));
    s.done();
  })();
})();
