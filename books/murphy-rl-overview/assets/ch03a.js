/* Murphy RL overview, Sections 3.1 and 3.2: the animated scenes. Numbers come from ch03a-data.js (checks/ch03a_checks.py).
 *
 * As on ch01, every scene has one drawing layer whose only moving property is `st`, the step number. A piece that arrives at
 * step k is drawn at strength G(p, k); a highlight that belongs to step k alone uses W(p, k). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, G, W, tx, fade, seg, vec, dot, node, link, panel } = F;
  const D = window.CH03A;
  const near = p => Math.round(p.st);
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const math = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'mono', size: 14 }, o));
  // a mono label on a small plate of background colour, so that no line runs through it
  const plate = (ctx, str, x, y, o = {}) => { const w = F.tw(ctx, str, { size: o.size ?? 14, font: 'mono' }) + 6; ctx.fillStyle = C.BG; ctx.fillRect(o.align === 'left' ? x - 3 : x - w / 2, y - 9, w, 18); mono(ctx, str, x, y, o); };
  const num = (v, d = 2) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('-', '−');
  const sgn = (v, d = 2) => (v > 0 ? '+' : '') + num(v, d);
  const vec3 = (v, d = 2) => `(${v.map(x => (Math.abs(x) < 1e-9 ? '0' : num(x, d))).join(', ')})`;
  const rect = (ctx, x, y, w, h, color, a = 0.75) => fade(ctx, a, () => { ctx.fillStyle = color; ctx.fillRect(x, y, w, h); });
  // a signed horizontal bar from a zero line at x0
  const hbar = (ctx, x0, y, len, h, color) => rect(ctx, Math.min(x0, x0 + len), y - h / 2, Math.abs(len), h, color);

  // ------------------------------------------------------------------ the three-state MDP, shared by several scenes
  // o.lit: list of 'sa' pairs drawn at full strength (all when absent); o.path: list of edges [s, a, k] on a trajectory; o.V: values under the states
  const POS = { 0: [66, 225], 1: [330, 95], 2: [330, 355], end: [560, 225] };
  const ACT = { '00': [160, 118], '01': [160, 332], 10: [448, 95], 11: [330, 225], 20: [448, 400], 21: [448, 310] };
  const PAYS = { '00': ['pays 3', 160, 88], '01': ['pays 2', 160, 364], 10: ['pays 4', 448, 65], 11: ['pays 0', 384, 218], 20: ['pays 2', 448, 430], 21: ['pays 6 or 0', 446, 340] };
  const TO = { '00': [[1, '0.7', -13, 0], [2, '0.3', 14, 0]], '01': [[1, '0.3', -14, 0], [2, '0.7', 13, 0]], 10: [['end', null, 0, 0]], 11: [[2, null, 0, 0]], 20: [['end', null, 0, 0]], 21: [['end', '½', -12, -16], ['end', '½', 12, 16]] };
  function mdp(ctx, o = {}) {
    for (const id of Object.keys(ACT)) {
      const s = +id[0], [sx, sy] = POS[s], [ax, ay] = ACT[id], on = !o.lit || o.lit.includes(id);
      fade(ctx, on ? 1 : 0.22, () => {
        link(ctx, sx, sy, ax, ay, { r1: 24, r2: 14, color: o.lit && on ? K.act : C.GREY_B, width: o.lit && on ? 2.6 : 1.8 });
        TO[id].forEach(([to, prob, off, bend], k) => {
          const [x, y] = POS[to], hot = o.path && o.path.some(e => e[0] === id && e[1] === k), show = !o.path || hot || !on;
          fade(ctx, show ? 1 : 0.25, () => {
            link(ctx, ax, ay, x, y, { r1: 14, r2: to === 'end' ? 22 : 24, bend, color: K.model, width: hot ? 3.2 : 1.8 });
            if (prob) { const f = to === 'end' ? 0.42 : 0.24, dx = x - ax, dy = y - ay, d = Math.hypot(dx, dy); plate(ctx, prob, ax + dx * f - dy / d * off * (to === 'end' ? -1.4 : -1), ay + dy * f + dx / d * off * (to === 'end' ? 1.4 : 1), { size: 13, color: C.WHITE }); }
          });
        });
        node(ctx, ax, ay, `a_{${id[1]}}`, { r: 14, color: K.act, size: 13 });
        const [w, x, y] = PAYS[id];
        tx(ctx, w, x, y, { size: 13, color: K.rew, align: id === '11' ? 'left' : 'center' });
      });
    }
    for (const s of [0, 1, 2]) node(ctx, ...POS[s], `s_{${s}}`, { r: 24, size: 17 });
    panel(ctx, POS.end[0] - 20, POS.end[1] - 15, 40, 30, { color: C.GREY_B, radius: 4 });
    tx(ctx, 'end', ...POS.end, { size: 13 });
  }
  const pathName = row => row.path.map(([s, a]) => `s${s}a${a}`).join(' ') + (row.path.at(-1)[0] === 2 && row.path.at(-1)[1] === 1 ? ` ${row.rew.at(-1)}` : '');
  const ROWS = D.mdp.rows;

  // ------------------------------------------------------------------ Scene 1: small enough to enumerate
  (function world() {
    const s = new Scene('#s-mdp', { height: 460 });
    const BEST = 0;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      mdp(ctx, k === 2 ? { lit: ['00', '11', '21'], path: [['00', 0], ['11', 0], ['21', 0]] } : k === 5 ? { lit: ['00', '10', '21'] } : {});
      fade(ctx, G(p, 4) * (1 - G(p, 5)), () => [[0, -52, 40], [1, 0, -38], [2, 0, 40]].forEach(([i, dx, dy]) => mono(ctx, `V = ${num(D.mdp.V[i])}`, POS[i][0] + dx, POS[i][1] + dy, { align: i ? 'center' : 'left', color: K.val })));
      panel(ctx, 616, 14, 330, 432, { color: C.GREY_D });
      fade(ctx, W(p, 0), () => {
        tx(ctx, 'how to read it', 781, 40, { size: 15, bold: true });
        [['blue: where you are', K.state], ['orange: what you choose', K.act], ['purple: where the world sends you', K.model], ['gold: what the choice pays', K.rew]].forEach(([w, c], i) => tx(ctx, w, 640, 84 + 32 * i, { size: 14.5, color: c, align: 'left' }));
        tx(ctx, 'discount γ = 0.8', 640, 236, { size: 14.5, color: C.WHITE, align: 'left' });
        tx(ctx, 'at most three decisions, then the end', 640, 268, { size: 14.5, align: 'left' });
      });
      fade(ctx, W(p, 1), () => {
        tx(ctx, 'the policy: one number θ per state', 781, 40, { size: 15, bold: true, color: K.pol });
        math(ctx, 'π(a_{1} | s) = 1 / (1 + e^{−θ_{s}})', 781, 84, { color: K.pol });
        math(ctx, 'π(a_{0} | s) = 1 − π(a_{1} | s)', 781, 116, { color: K.pol });
        ['s_{0}', 's_{1}', 's_{2}'].forEach((w, i) => { math(ctx, w, 660, 182 + 38 * i, { color: K.state }); mono(ctx, 'θ = 0', 735, 182 + 38 * i, { color: K.pol }); mono(ctx, 'chances ½, ½', 860, 182 + 38 * i, { color: K.act }); });
        tx(ctx, 'raising θ_{s} favours a_{1} in state s', 781, 322, { size: 14.5 });
      });
      fade(ctx, W(p, 2), () => {
        tx(ctx, 'one trajectory', 781, 40, { size: 15, bold: true });
        [['s_{0}, a_{0}, pays 3', '½ · 0.7'], ['s_{1}, a_{1}, pays 0', '½ · 1'], ['s_{2}, a_{1}, pays 6', '½ · ½']].forEach(([a, b], i) => { math(ctx, a, 640, 86 + 34 * i, { align: 'left', size: 16 }); mono(ctx, b, 926, 86 + 34 * i, { align: 'right' }); });
        mono(ctx, 'p(τ) = 0.35 · 0.5 · 0.25', 781, 214, { color: K.model }); mono(ctx, '= 0.04375', 781, 240, { color: C.WHITE });
        mono(ctx, 'R(τ) = 3 + 0.8·0 + 0.64·6', 781, 296, { color: K.rew }); mono(ctx, '= 6.84', 781, 322, { color: K.rew });
      });
      fade(ctx, G(p, 3), () => {
        ['trajectory', 'p(τ)', 'R(τ)'].forEach((h, j) => tx(ctx, h, [634, 850, 926][j], 34, { size: 14, align: j ? 'right' : 'left', color: [C.GREY_A, K.model, K.rew][j] }));
        ROWS.forEach((row, i) => {
          const y = 60 + 24.5 * i, on = k === 5 && (i === BEST || i === 5 || i === 6);
          if (on) panel(ctx, 624, y - 12, 314, 24, { color: K.hi, radius: 4 });
          mono(ctx, pathName(row), 634, y, { size: 13, align: 'left' });
          mono(ctx, row.p.toFixed(4), 850, y, { size: 13, align: 'right', color: K.model });
          mono(ctx, row.R.toFixed(2), 926, y, { size: 13, align: 'right', color: K.rew });
        });
        if (k >= 4) mono(ctx, 'sum of p·R = J = 4.70', 781, 424, { color: C.WHITE });
      });
    }, { st: 0 });
    s.step('A problem small enough to solve by listing everything (our example). Start in s_{0}, choose an action, collect its reward, move on. The number on a purple arrow is its probability. In s_{2} the action a_{1} is a lottery: 6 or 0, even odds.');
    s.step('The policy is a softmax with one parameter for each state, θ_{s}, the log-odds of a_{1} over a_{0}. At θ = 0 both actions have chance ½ everywhere. These three numbers are all we may change.', t => go(t, L, 1));
    s.step('One trajectory τ. Its probability multiplies the choices of the policy and the moves of the world, and its return R(τ) adds the discounted rewards: 6.84.', t => go(t, L, 2));
    s.step('There are fourteen trajectories, and here they all are. In the last column of a path, 6 or 0 is the outcome of the lottery. Any expectation over trajectories can now be computed exactly, as a sum of fourteen terms.', t => go(t, L, 3));
    s.step('The value of the policy is J(θ) = 4.70, the probability-weighted mean of the last column. Working backwards from the end gives the same number: V(s_{2}) = 2.5, V(s_{1}) = 3, V(s_{0}) = 4.7.', t => go(t, L, 4));
    s.step('The best policy takes a_{0}, a_{0} and a_{1} and is worth 5.96. The boxed rows are the trajectories it can produce. We know the goal, so we can check every method on this page: which way does it push θ, and does it get there?', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: the log-derivative trick, row by row
  (function trick() {
    const s = new Scene('#s-trick', { height: 480 });
    const Y = i => 66 + 25 * i, PX = 192, PU = 620, SX = 415, RX = 505, CX = 760, CU = 260;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      tx(ctx, 'trajectory', 20, 34, { align: 'left' });
      tx(ctx, 'probability p(τ)', PX, 34, { align: 'left', color: K.model });
      if (k >= 1) tx(ctx, k === 1 ? 'slope of p(τ)' : 'slope / p(τ)', SX, 34, { color: K.pol });
      tx(ctx, 'R(τ)', RX, 34, { color: K.rew });
      if (k >= 3) tx(ctx, k === 5 ? 'score × R(τ), one episode' : 'p(τ) × score × R(τ)', CX, 34, { color: K.adv });
      ROWS.forEach((row, i) => {
        const y = Y(i), f = row.f[1], live = f !== 0;
        fade(ctx, k === 0 || live ? 1 : 0.4, () => {
          mono(ctx, pathName(row), 20, y, { size: 13, align: 'left' });
          rect(ctx, PX, y - 7, row.p * PU, 14, K.model);
          mono(ctx, row.p.toFixed(4), PX + row.p * PU + 6, y, { size: 13, align: 'left', color: K.model });
          mono(ctx, row.R.toFixed(2), RX, y, { size: 13, color: K.rew });
          fade(ctx, G(p, 1), () => mono(ctx, k <= 1 ? (live ? sgn(f * row.p, 4) : '0') : f > 0 ? '+½' : live ? '−½' : '0', SX, y, { size: 13, color: K.pol }));
          fade(ctx, only(p, [3, 4]), () => {
            const v = row.push[1];
            if (live) { hbar(ctx, CX, y, v * CU, 14, K.adv); mono(ctx, sgn(v, 3), CX + v * CU + (v > 0 ? 6 : -6), y, { size: 13, align: v > 0 ? 'left' : 'right', color: K.adv }); }
          });
          fade(ctx, W(p, 5), () => { const v = f * row.R; if (live) { hbar(ctx, CX, y, v * 32, 14, K.adv); mono(ctx, sgn(v, 2), CX + v * 32 + (v > 0 ? 6 : -6), y, { size: 13, align: v > 0 ? 'left' : 'right', color: K.adv }); } });
        });
      });
      fade(ctx, G(p, 3), () => seg(ctx, CX, 52, CX, 402, C.GREY_C, { width: 1.3 }));
      fade(ctx, W(p, 0), () => { tx(ctx, 'only the parameter θ_{1}', 760, 180, { size: 16, color: K.pol }); tx(ctx, 'of state s_{1} moves here', 760, 206, { size: 16, color: K.pol }); });
      const foot = (w, c = C.WHITE) => mono(ctx, w, 480, 444, { size: 15, color: c });
      fade(ctx, W(p, 0), () => foot('J = sum of p(τ) R(τ) = 4.70'));
      fade(ctx, W(p, 1), () => foot('slope of J = sum of (slope of p) · R'));
      fade(ctx, W(p, 2), () => foot('(slope of p) / p = slope of log p = score', K.pol));
      fade(ctx, W(p, 3), () => foot(`up ${sgn(D.mdp.s1up, 4)}    down ${sgn(D.mdp.s1down, 4)}`, K.adv));
      fade(ctx, W(p, 4), () => foot('sum = −0.20 = slope of J along θ₁'));
      fade(ctx, W(p, 5), () => foot(`mean over 200,000 sampled episodes: ${num(D.est.total.sm[1], 4)} (standard error ${D.est.total.se[1]})`));
    }, { st: 0 });
    s.step('What happens to J if θ_{1}, the parameter of s_{1}, goes up a little? The returns R(τ) are fixed numbers. Only the probabilities can react.');
    s.step('Differentiate each probability. Trajectories that take a_{1} in s_{1} become more likely and those that take a_{0} less likely. The seven trajectories without a visit to s_{1} do not react at all.', t => go(t, L, 1));
    s.step('Divide each slope by the probability itself. The factors of the world cancel, because they do not contain θ, and what is left is the **score**, the slope of log π: +½ or −½ for one visit to s_{1}. Nobody needs to know the transition probabilities for this.', t => go(t, L, 2));
    s.step('Multiply back: p(τ) times score times return. This is the likelihood ratio form (3.6), one term for each trajectory. The largest single term pulls θ_{1} down: a_{0} in s_{1} pays 4 at once.', t => go(t, L, 3));
    s.step('The sum is −0.20. Nudging θ_{1} and recomputing J gives the same slope. The other two components are −0.29 and 0.14, by the same table.', t => go(t, L, 4));
    s.step('An agent cannot list trajectories, but it can play. Playing draws each τ with probability p(τ), so averaging score times return over episodes estimates the sum. Look at the bars though: single episodes say anything from −3.10 to +3.42, and the answer is −0.20.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: nine products, three of them empty
  (function rewardToGo() {
    const s = new Scene('#s-rtg', { height: 450 }), T = D.triangle;
    const X = l => 92 + 200 * l, Y = k => 70 + 100 * k, CW = 188, CH = 88;
    const L = F.layer(s, (ctx, p) => {
      const n = near(p);
      ['r_{0}', 'γ r_{1}', 'γ^{2} r_{2}'].forEach((w, l) => math(ctx, w, X(l) + CW / 2, 48, { color: K.rew, size: 18 }));
      [0, 1, 2].forEach(k => math(ctx, `f_{${k}}`, 56, Y(k) + CH / 2, { color: K.pol, size: 19 }));
      T.forEach(({ k, l, mean, sd }) => {
        const low = l < k, one = k === 1 && l === 0, x = X(l), y = Y(k);
        const told = n >= 3 ? true : low && (n === 2 || (n === 1 && one));
        fade(ctx, (n === 1 && !one) || (n >= 3 && low) ? 0.32 : 1, () => {
          panel(ctx, x, y, CW, CH, { color: (n === 1 && one) || (n === 2 && low) ? K.hi : C.GREY_C, width: (n === 1 && one) || (n === 2 && low) ? 2.6 : 1.4 });
          math(ctx, `f_{${k}} · ${['r_{0}', 'γ r_{1}', 'γ^{2} r_{2}'][l]}`, x + CW / 2, y + 20, { size: 16 });
          if (told) { mono(ctx, `mean ${vec3(mean)}`, x + CW / 2, y + 46, { size: 13, color: K.adv }); mono(ctx, `spread ${num(sd, 3)}`, x + CW / 2, y + 69, { size: 13, color: C.GREY_B }); }
        });
        if (low && n >= 2) fade(ctx, G(p, 2), () => seg(ctx, x + 8, y + CH - 8, x + CW - 8, y + 8, K.bad, { width: 2.4 }));
      });
      fade(ctx, W(p, 4), () => [0, 1, 2].forEach(k => panel(ctx, X(k) - 5, Y(k) - 5, 200 * (3 - k) - 2, CH + 10, { color: K.rew, width: 2.4 })));
      panel(ctx, 712, 34, 234, 330, { color: C.GREY_D });
      fade(ctx, W(p, 0), () => { tx(ctx, 'f_{t}: score of the action', 829, 80, { size: 15, color: K.pol }); tx(ctx, 'taken at step t', 829, 102, { size: 15, color: K.pol }); tx(ctx, 'r_{t}: reward of step t', 829, 150, { size: 15, color: K.rew }); tx(ctx, 'both are 0 after the end', 829, 198, { size: 15 }); });
      fade(ctx, W(p, 1), () => { tx(ctx, 'in s_{1}, whatever r_{0} was:', 829, 80, { size: 15 }); mono(ctx, '½·(+½) + ½·(−½) = 0', 829, 116, { color: K.pol }); tx(ctx, 'r_{0} is a constant by then,', 829, 170, { size: 15, color: K.rew }); tx(ctx, 'and a constant times 0 is 0', 829, 192, { size: 15 }); });
      fade(ctx, W(p, 2), () => { tx(ctx, 'mean 0: nothing to learn', 829, 80, { size: 15 }); tx(ctx, 'spread above 0: noise', 829, 116, { size: 15, color: K.bad }); });
      fade(ctx, W(p, 3), () => { tx(ctx, 'sum of the six means', 829, 80, { size: 15 }); mono(ctx, vec3(D.mdp.grad), 829, 116, { color: K.adv }); tx(ctx, 'the exact gradient', 829, 150, { size: 15 }); });
      fade(ctx, W(p, 4), () => { [0, 1, 2].forEach(k => math(ctx, `f_{${k}} ${['', 'γ ', 'γ^{2} '][k]}G_{${k}}`, 829, Y(k) + CH / 2, { size: 19, color: K.rew })); });
      fade(ctx, W(p, 5), () => {
        tx(ctx, 'variance of one episode', 829, 60, { size: 14 });
        F.bars(ctx, { x: 730, y: 98, w: 200, h: 220, vals: [D.est.total.tot, D.est['to go'].tot], colors: [C.GREY_B, K.rew], range: [0, 14], labels: ['all nine', 'the six'], labelFont: 'sans' });
      });
      fade(ctx, G(p, 5), () => {});
      tx(ctx, 'mean: a vector with one entry for each θ_{s}.  spread: root of the summed variances of its entries', 480, 412, { size: 14 });
    }, { st: 0 });
    s.step('Write (sum of scores) times (sum of rewards) as a table of nine products, as equations (3.9) to (3.13) do. Row t belongs to the action at step t, column l to the reward at step l.');
    s.step('Take the product of the second score and the first reward. When the agent draws its second action, r_{0} is already in its pocket. The score averages to zero over the draw, so the product averages to zero too. Yet it varies from episode to episode, with a spread of 1.275.', t => go(t, L, 1));
    s.step('The same holds for every product below the diagonal: an action cannot change a reward that came before it. (The product of f_{2} and r_{1} is exactly 0 here, since a third step is only reached through a choice that pays 0.)', t => go(t, L, 2));
    s.step('Strike them out. The six that remain have means that add up to the exact gradient, (−0.29, −0.20, 0.14). Nothing was lost.', t => go(t, L, 3));
    s.step('Read what is left row by row. Each score is multiplied by the rewards from its own step onwards. Pull out γ^{t} and the rest is G_{t}, the **reward-to-go**. That is equation (3.16).', t => go(t, L, 4));
    s.step('The variance of a one-episode estimate falls from 13.54 to 8.14. It fell here. It is not a law: the terms we dropped may also have cancelled noise in the ones we kept, and Self-check 2 has an example.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: one episode of REINFORCE
  (function reinforce() {
    const s = new Scene('#s-reinforce', { width: 720, height: 420, code: { title: 'REINFORCE (Algorithm 3)', lang: 'py',
      lines: [['1', 'play an episode with π'], ['2', 'G = 0'], ['3', 'for t in reversed(range(T)):'], ['4', '    G = r[t] + γ * G;  ret[t] = G'], ['5', 'for t in range(T):'], ['6', '    f = ∇ log π(a[t] | s[t])'], ['7', '    θ += η * γ**t * ret[t] * f']],
      vars: { G: K.rew, ret: K.rew, r: K.rew, θ: K.pol, f: K.pol, π: K.pol, a: K.act, s: K.state, γ: K.hi, η: K.hi } } });
    const X = i => 215 + 190 * i, R = [3, 0, 6], RET = [6.84, 4.8, 6], ST = ['s_{0}', 's_{1}', 's_{2}'], AC = ['a_{0}', 'a_{1}', 'a_{1}'], F3 = ['−½', '+½', '+½'], TH = [-0.342, 0.192, 0.192], AFTER = ['0.585', '0.548', '0.548'];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      [['state and action', 70, C.GREY_A], ['reward r_{t}', 135, K.rew], ['return G_{t}', 200, K.rew], ['score f_{t}', 262, K.pol], ['new θ', 318, K.pol], ['π(action taken)', 374, K.pol]].forEach(([w, y, c]) => tx(ctx, w, 14, y, { align: 'left', size: 14, color: c }));
      [0, 1, 2].forEach(i => {
        const now = k === i + 2;
        if (now) panel(ctx, X(i) - 78, 30, 156, 318, { color: K.hi, width: 2.2 });
        node(ctx, X(i) - 28, 70, ST[i], { r: 20, size: 15 }); node(ctx, X(i) + 28, 70, AC[i], { r: 16, color: K.act, size: 13 });
        link(ctx, X(i) - 28, 70, X(i) + 28, 70, { r1: 20, r2: 16, color: K.act });
        if (i < 2) link(ctx, X(i) + 28, 70, X(i + 1) - 28, 70, { r1: 16, r2: 20, color: K.model });
        mono(ctx, String(R[i]), X(i), 135, { size: 18, color: K.rew });
        fade(ctx, G(p, 1), () => mono(ctx, num(RET[i]), X(i), 200, { size: 18, color: K.rew }));
        if (i < 2) fade(ctx, W(p, 1), () => vec(ctx, X(i + 1) - 40, 200, X(i) + 44, 200, K.rew));
        fade(ctx, G(p, i + 2), () => { mono(ctx, F3[i], X(i), 262, { size: 18, color: K.pol }); mono(ctx, sgn(TH[i], 3), X(i), 318, { size: 18, color: K.pol }); });
        mono(ctx, p.st < 4.5 ? '0.500' : AFTER[i], X(i), 374, { size: 18, color: p.st < 4.5 ? C.GREY_B : K.pol });
      });
      fade(ctx, W(p, 5), () => tx(ctx, 'all three actions became more likely', 405, 404, { size: 14, color: K.hi }));
    }, { st: 0 });
    const w0 = { θ: '(0, 0, 0)' };
    s.step('Algorithm 3 on one episode of our MDP, with step size η = 0.1. The agent played a_{0}, a_{1}, a_{1} and won the lottery.', { hl: ['1'], tok: ['π'], watch: w0, trace: 's0 a0 3, s1 a1 0, s2 a1 6' });
    s.step('One backward pass gives the return from each step: 6, then 0.8 · 6 = 4.8, then 3 + 0.8 · 4.8 = 6.84.', { hl: ['2', '3', '4'], tok: ['G', 'ret', 'r', 'γ'], watch: { ret: '6.84, 4.8, 6' }, trace: 'G = 3 + 0.8 * 4.8 = 6.84' }, t => go(t, L, 1));
    s.step('Step t = 0. The action was a_{0}, so the score is 0 − ½ = −½, and θ_{0} moves by 0.1 · 6.84 · (−½) = −0.342. Lower θ_{0} means more a_{0}.', { hl: ['5', '6', '7'], tok: ['θ', 'f', 'ret', 'η'], watch: { t: 0, f: '−½', ret: 6.84 }, trace: 'θ0 = 0.1 * 1 * 6.84 * (−0.5) = −0.342' }, t => go(t, L, 2));
    s.step('Step t = 1. The action was a_{1}, with score +½. The extra factor γ = 0.8 says that this decision lies one step in the future as seen from the start.', { hl: ['5', '6', '7'], tok: ['θ', 'f', 'ret', 'γ', 'η'], watch: { t: 1, f: '+½', ret: 4.8 }, trace: 'θ1 = 0.1 * 0.8 * 4.8 * 0.5 = +0.192' }, t => go(t, L, 3));
    s.step('Step t = 2, with γ^{2} = 0.64. The lottery paid 6, so its action is reinforced.', { hl: ['5', '6', '7'], tok: ['θ', 'f', 'ret', 'γ', 'η'], watch: { t: 2, f: '+½', ret: 6 }, trace: 'θ2 = 0.1 * 0.64 * 6 * 0.5 = +0.192' }, t => go(t, L, 4));
    s.step('Whatever was done is now more likely, because all returns here are positive. In s_{1} that is the wrong way: the exact gradient there is −0.20. One episode cannot tell a good action from a good day. Averages can.', { hl: ['7'], tok: ['θ'], watch: { θ: '(−0.342, 0.192, 0.192)' }, trace: '' }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: the discounted visitation measure
  (function visit() {
    const s = new Scene('#s-visit', { height: 440 }), Z = D.visit;
    const X = i => 210 + 150 * i, Y = t => 82 + 70 * t, NAME = ['s_{0}', 's_{1}', 's_{2}', 'end'], w8 = ['1', '0.8', '0.64'];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      NAME.forEach((n, i) => (i < 3 ? math(ctx, n, X(i), 36, { color: K.state, size: 19 }) : tx(ctx, n, X(i), 36, { size: 15 })));
      [0, 1, 2].forEach(t => {
        math(ctx, `t = ${t}`, 80, Y(t), { size: 17 });
        NAME.forEach((_, i) => {
          const v = Z.at[t][i], show = k >= 1 ? v * 0.8 ** t : v;
          fade(ctx, i === 3 && k < 3 ? 0.45 : 1, () => {
            panel(ctx, X(i) - 60, Y(t) - 25, 120, 50, { color: C.GREY_D, radius: 4 });
            rect(ctx, X(i) - 58, Y(t) + 23 - 46 * show, 116, 46 * show, i < 3 ? K.state : C.GREY_C, 0.4);
            mono(ctx, num(show, 2), X(i), Y(t), { size: 16, color: C.WHITE });
          });
        });
        fade(ctx, G(p, 1), () => mono(ctx, `× ${w8[t]}`, 790, Y(t), { size: 17, color: K.hi }));
      });
      fade(ctx, G(p, 1), () => math(ctx, 'γ^{t}', 790, 36, { size: 19, color: K.hi }));
      fade(ctx, W(p, 0), () => tx(ctx, 'rows add up to 1', 840, Y(1), { size: 14.5 }));
      fade(ctx, G(p, 2), () => {
        seg(ctx, 130, 262, 730, 262, C.GREY_B, { width: 1.6 });
        math(ctx, 'ρ(s)', 80, 298, { size: 18, color: K.hi });
        [0, 1, 2].forEach(i => mono(ctx, num(Z.rho[i], 2), X(i), 298, { size: 19, color: K.hi }));
        mono(ctx, 'sum 1.96', 800, 298, { size: 16 });
      });
      fade(ctx, G(p, 3), () => {
        math(ctx, '(1 − γ) ρ(s)', 74, 352, { size: 17, color: K.hi });
        [...Z.norm, Z.end].forEach((v, i) => mono(ctx, num(v, 3), X(i), 352, { size: 17, color: i < 3 ? K.hi : C.GREY_A }));
        mono(ctx, 'sum 1', 800, 352, { size: 16 });
        tx(ctx, 'the end state collects what is left, for ever', X(3) - 20, 388, { size: 14 });
      });
    }, { st: 0 });
    s.step('Where is the agent at time t? Each row is a distribution over the states, for the policy that flips a fair coin. After two steps it has reached the end with probability 0.75.');
    s.step('Discounting shrinks the later rows: a visit at time t counts γ^{t}.', t => go(t, L, 1));
    s.step('Add up each column. That is the **discounted state visitation measure** ρ(s): 1 for the start, 0.8 · 0.5 = 0.4 for s_{1}, and 0.8 · 0.5 + 0.64 · 0.25 = 0.56 for s_{2}. It is an expected number of discounted visits, and need not add up to 1.', t => go(t, L, 2));
    s.step('Multiplying by 1 − γ gives a probability distribution once the end is counted as a state where time goes on: 0.608 of the mass sits there. The end has no decision to improve, so it adds nothing to a gradient.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: the policy gradient theorem
  (function theorem() {
    const s = new Scene('#s-theorem', { height: 520 });
    const P3 = { 0: [90, 300], 1: [370, 180], 2: [370, 420] };
    const LOCAL = ['(−0.29, 0, 0)', '(0, −0.50, 0)', '(0, 0, 0.25)'], FULL = ['(−0.29, −0.20, 0.14)', '(0, −0.50, 0.10)', '(0, 0, 0.25)'];
    const localAt = [1, 4, 3], fullAt = [5, 4, 3];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), hot = [[0], [0], [0], [2], [1], [0], [0, 1, 2], [0, 1, 2]][k];
      const eq = (a, w, c = C.WHITE) => fade(ctx, a, () => math(ctx, w, 480, 36, { size: 19, color: c }));
      eq(W(p, 0), 'V(s) = Σ_{a} π(a | s) Q(s, a)', K.val);
      eq(W(p, 1), '∇V(s) = Σ_{a} ∇π(a | s) Q(s, a)  +  Σ_{a} π(a | s) ∇Q(s, a)');
      eq(only(p, [2, 3, 4, 5]), '∇V(s) = Σ_{a} ∇π(a | s) Q(s, a)  +  γ Σ_{s′} P_{π}(s′ | s) ∇V(s′)');
      eq(W(p, 6), '∇J = ∇V(s_{0}) = Σ_{s} ρ(s) Σ_{a} ∇π(a | s) Q(s, a)');
      eq(W(p, 7), '∇J = Σ_{s} ρ(s) Σ_{a} π(a | s) Q(s, a) ∇log π(a | s)');
      const edge = (a, b, x, y, on) => { link(ctx, ...P3[a], ...P3[b], { r1: 28, r2: 28, color: on ? K.hi : K.model, width: on ? 3.2 : 2 }); mono(ctx, 'γ · ½ = 0.4', x, y, { size: 13, color: C.WHITE }); };
      edge(0, 1, 180, 208, k === 5 || k === 2); edge(0, 2, 268, 334, k === 5 || k === 2); edge(1, 2, 430, 300, k === 4);
      [0, 1, 2].forEach(i => {
        const [x, y] = P3[i], on = hot.includes(i);
        node(ctx, x, y, `s_{${i}}`, { r: 28, size: 19, color: on ? K.hi : K.state });
        const bx = i ? x + 48 : 14, by = i === 0 ? 356 : y - 34;
        fade(ctx, G(p, localAt[i]), () => mono(ctx, `local ${LOCAL[i]}`, bx, by, { align: 'left', size: 13.5, color: K.pol }));
        fade(ctx, G(p, fullAt[i]) * (1 - G(p, 6)), () => mono(ctx, `∇V ${FULL[i]}`, bx, by + 26, { align: 'left', size: 13.5, color: K.val }));
        fade(ctx, G(p, 6), () => mono(ctx, `ρ = ${num(D.visit.rho[i], 2)}`, bx, by + 26, { align: 'left', size: 14, color: K.hi }));
      });
      const X0 = 640, W0 = 306;
      panel(ctx, X0, 76, W0, 420, { color: C.GREY_D });
      const put = (a, rows) => fade(ctx, a, () => rows.forEach(([w, y, c, f]) => (f === 'm' ? mono(ctx, w, X0 + W0 / 2, y, { size: 14, color: c || C.GREY_A }) : tx(ctx, w, X0 + W0 / 2, y, { size: 14.5, color: c || C.GREY_A }))));
      put(W(p, 0), [['J(θ) = V(s_{0}).', 120], ['θ sits in the policy of every state,', 160], ['and Q depends on it too,', 184], ['through all later decisions.', 208], ['arrows: γ times the chance', 270, K.model], ['of the move under π', 292, K.model]]);
      put(W(p, 1), [['product rule', 112, C.WHITE], ['first term, at s_{0}:', 150, K.pol], ['¼ · (Q(s_{0}, a_{1}) − Q(s_{0}, a_{0}))', 180, K.val], ['¼ · (4.12 − 5.28) = −0.29', 212, K.pol, 'm'], ['¼ = ½ · ½, the slope of π(a_{1})', 252], ['this is what changing the decision', 300], ['in s_{0} itself is worth', 322]]);
      put(W(p, 2), [['second term: Q(s, a) = R(s, a)', 112], ['+ γ Σ p(s′ | s, a) V(s′)', 136], ['the reward and the world', 184, K.model], ['do not contain θ,', 206, K.model], ['so only V(s′) is differentiated', 228], ['what is left is the same question', 290, C.WHITE], ['asked at the next state', 312, C.WHITE]]);
      put(W(p, 3), [['s_{2} is always the last decision', 112], ['nothing follows, so', 150], ['∇V(s_{2}) is the local term', 172], ['¼ · (3 − 2) = 0.25', 212, K.pol, 'm']]);
      put(W(p, 4), [['local term', 112, K.pol], ['¼ · (2 − 4) = −0.50', 140, K.pol, 'm'], ['passed back from s_{2}', 190, K.val], ['0.4 · (0, 0, 0.25)', 218, K.val, 'm'], ['= (0, 0, 0.10)', 242, K.val, 'm']]);
      put(W(p, 5), [['local', 112, K.pol], ['(−0.29, 0, 0)', 136, K.pol, 'm'], ['from s_{1}', 182, K.val], ['0.4 · (0, −0.50, 0.10)', 206, K.val, 'm'], ['from s_{2}', 252, K.val], ['0.4 · (0, 0, 0.25)', 276, K.val, 'm'], ['together', 330], ['(−0.29, −0.20, 0.14)', 354, C.WHITE, 'm']]);
      put(W(p, 6), [['the local term of s_{2} arrives', 112], ['along two routes:', 134], ['0.4 + 0.4 · 0.4 = 0.56', 166, K.hi, 'm'], ['that is ρ(s_{2}) of Scene 5', 194, K.hi], ['1 · (−0.29) = −0.29', 250, K.pol, 'm'], ['0.4 · (−0.50) = −0.20', 276, K.pol, 'm'], ['0.56 · 0.25 = 0.14', 302, K.pol, 'm'], ['∇ρ never appears', 356, C.WHITE]]);
      put(W(p, 7), [['∇π = π ∇log π', 112, K.pol], ['turns the sum over actions', 150], ['into an average over the actions', 172], ['the policy itself takes', 194], ['visit states, act, and weigh', 250, C.WHITE], ['each score by Q: that is', 272, C.WHITE], ['something an agent can sample', 294, C.WHITE]]);
    }, { st: 0 });
    s.step('The aim: a formula for the slope of J that speaks about states and actions, not whole trajectories. Start from the value of a state as the average of its action values.');
    s.step('Differentiate. Two things depend on θ. The first term changes the decision made here and keeps the action values fixed. At s_{0} it is (−0.29, 0, 0).', t => go(t, L, 1));
    s.step('The second term asks how the action values change. Inside Q only the value of the next state depends on θ. So the slope at s_{0} needs the slopes at s_{1} and s_{2}, each weighted by γ times the chance of going there.', t => go(t, L, 2));
    s.step('Follow the recursion to where it stops. After s_{2} comes the end, whose value is 0 for every θ, so the slope at s_{2} is its local term, 0.25.', t => go(t, L, 3));
    s.step('Step back to s_{1}. Its own local term is −0.50. With chance ½ the agent goes on to s_{2}, so 0.4 of that slope is passed back.', t => go(t, L, 4));
    s.step('And back to s_{0}. Its local term plus 0.4 of each slope gives (−0.29, −0.20, 0.14), the gradient found in Scene 2 by listing all trajectories.', t => go(t, L, 5));
    s.step('Now collect the contributions by state. Each local term reaches the start multiplied by the discounted chance of getting there, along every route. That weight is the visitation measure. The slope of ρ itself is not needed, which is the surprise of the theorem.', t => go(t, L, 6));
    s.step('Writing ∇π as π times ∇log π makes it an expectation under the policy, equation (3.24): the **policy gradient theorem**. It holds for any differentiable policy with positive probabilities, when γ < 1 and rewards are bounded, or when episodes have a bounded length as here.', t => go(t, L, 7));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: a baseline moves the pushes, not their sum
  (function baseline() {
    const s = new Scene('#s-baseline', { height: 470 }), B = [0, 4.7, 10], Q = [5.28, 4.12];
    const P = F.axes({ x: 640, y: 60, w: 296, h: 280, xr: [0, 10], yr: [0, 8], xt: [0, 2, 4, 6, 8, 10], yt: [0, 2, 4, 6, 8], xlab: 'baseline b', ylab: 'variance of the push', ylabDx: 34 });
    const pts = D.base.b.map((b, i) => [b, D.base.var[i]]);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), at = Math.min(2, p.st), i = Math.min(1, Math.floor(at)), b = k >= 3 ? 4.7 : F.lerp(B[i], B[i + 1], at - i), bShow = k >= 3 ? 4.7 : B[Math.min(k, 2)];
      const base = 340, u = 26;
      tx(ctx, 'action values at s_{0}', 150, 34, { size: 14.5, color: K.val });
      Q.forEach((q, j) => {
        const x = 70 + 110 * j;
        rect(ctx, x, base - q * u, 56, q * u, K.val, 0.6);
        mono(ctx, num(q), x + 28, base - 18, { color: C.WHITE });
        math(ctx, `a_{${j}}`, x + 28, base + 20, { color: K.act });
      });
      seg(ctx, 44, base, 256, base, C.GREY_C, { width: 1.4 });
      seg(ctx, 44, base - b * u, 262, base - b * u, K.hi, { width: 2.6, dash: [7, 5] });
      mono(ctx, `b = ${num(bShow, bShow % 1 ? 1 : 0)}`, 268, base - b * u, { color: K.hi, align: 'left' });
      // pushes on theta_0
      const zx = 455, uu = 62, push = j => 0.5 * (j ? 0.5 : -0.5) * (Q[j] - b);
      tx(ctx, 'chance × score × (Q − b)', zx, 34, { size: 14.5, color: K.adv });
      seg(ctx, zx, 70, zx, 270, C.GREY_C, { width: 1.3 });
      [0, 1].forEach(j => {
        const v = push(j), y = 110 + 60 * j, w = 0.5 * (j ? 0.5 : -0.5) * (Q[j] - bShow);
        math(ctx, `a_{${j}}`, 350, y - 24, { color: K.act });
        vec(ctx, zx, y, zx + v * uu, y, K.adv, { width: 5, head: 13 });
        mono(ctx, sgn(w, 3), zx + (v > 0 ? 38 : -38), y - 20, { color: K.adv });
      });
      vec(ctx, zx, 236, zx - 0.29 * uu, 236, C.WHITE, { width: 5, head: 11 });
      mono(ctx, 'sum −0.29', zx + 14, 236, { color: C.WHITE, align: 'left' });
      tx(ctx, 'push on θ_{0}', zx, 292, { size: 14.5, color: K.pol });
      fade(ctx, W(p, 3), () => { panel(ctx, 316, 322, 290, 62, { color: K.hi }); mono(ctx, 'b·(½·(−½) + ½·(+½)) = 0', 461, 340, { size: 14, color: K.hi }); tx(ctx, 'chances add to 1, so slopes add to 0', 461, 366, { size: 14 }); });
      fade(ctx, k < 4 ? 1 - G(p, 4) : 0, () => { panel(ctx, 640, 60, 296, 150, { color: C.GREY_D }); tx(ctx, 'how far one episode strays', 788, 100, { size: 14.5 }); tx(ctx, 'from this mean comes last', 788, 124, { size: 14.5 }); });
      fade(ctx, G(p, 4), () => {
        P.draw(ctx);
        F.polyline(ctx, P, pts, K.adv, { width: 2.6 });
        [[0, 0, '6.11', 24, -4], [4.7, 47, '0.59', 0, -16], [10, 100, '7.61', -24, -8]].forEach(([x, j, w, dx, dy]) => { dot(ctx, P.X(x), P.Y(pts[j][1]), K.hi, 5); mono(ctx, w, P.X(x) + dx, P.Y(pts[j][1]) + dy, { color: K.hi }); });
      });
      tx(ctx, ['no baseline: the pushes disagree and are large', 'b = V(s_{0}): both pushes point the same way', 'any other number: again the same sum', 'the baseline part of the pushes cancels', 'one episode replaces Q by the random return G_{0}'][k], 480, 440, { size: 15, color: C.WHITE });
    }, { st: 0 });
    s.step('One state, s_{0}. Each action pushes θ_{0} by its chance times its score times its value. a_{0} pulls down by 1.32 and a_{1} pulls up by 1.03. The answer is the small difference, −0.29.');
    s.step('Subtract the same number from both values. With b = V(s_{0}) = 4.7 each action is judged against the average: a_{0} is 0.58 better and a_{1} is 0.58 worse. Both now say “down”, by 0.145 each. The sum is unchanged.', t => go(t, L, 1));
    s.step('Even a silly baseline of 10 leaves the sum alone. Now both actions look bad and the signs of the pushes swap.', t => go(t, L, 2));
    s.step('The reason is one line. The part with b is b times the sum of the slopes of the two chances. Chances add up to 1 for every θ, so their slopes add up to 0. The baseline may depend on the state in any way, but not on the action.', t => go(t, L, 3));
    s.step('The variance does change. An episode supplies the random return G_{0} in place of Q. Without a baseline the variance of its push is 6.11, with b = 4.7 it is 0.59, and with b = 10 it is 7.61. This last baseline is worse than none.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 8: four estimators, one mean
  (function four() {
    const s = new Scene('#s-four', { height: 480 }), E = D.est, KEY = ['total', 'to go', 'baseline', 'td'];
    const NAME = ['whole return', 'reward-to-go', 'to go minus V', 'TD error'], PSI = ['R(τ)', 'γ^{t} G_{t}', 'γ^{t} (G_{t} − V(s_{t}))', 'γ^{t} (r_{t} + γV(s_{t+1}) − V(s_{t}))'];
    const X = i => 100 + 130 * i, base = 340, u = 19.5, SH = [0.85, 0.55, 0.3];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      tx(ctx, 'variance of a one-episode estimate', 300, 28, { size: 15 });
      for (const v of [0, 5, 10]) { seg(ctx, 60, base - v * u, 590, base - v * u, v ? K.grid : C.GREY_C, { width: v ? 1 : 1.4 }); mono(ctx, String(v), 50, base - v * u, { size: 13, align: 'right', color: C.GREY_C }); }
      KEY.forEach((key, i) => fade(ctx, G(p, i), () => {
        let y = base;
        E[key].var.forEach((v, j) => { rect(ctx, X(i) - 32, y - v * u, 64, v * u, K.pol, SH[j]); y -= v * u; });
        mono(ctx, num(E[key].tot), X(i), y - 14, { size: 16, color: k === i ? K.hi : C.WHITE });
        tx(ctx, NAME[i], X(i), base + 20, { size: 13.5, color: k === i ? K.hi : C.GREY_A });
      }));
      ['θ_{0}', 'θ_{1}', 'θ_{2}'].forEach((w, j) => { rect(ctx, 215 + 100 * j, 402, 16, 14, K.pol, SH[j]); math(ctx, w, 246 + 100 * j, 409, { size: 15 }); });
      tx(ctx, 'part of', 172, 409, { size: 14 });
      panel(ctx, 620, 20, 326, 410, { color: C.GREY_D });
      tx(ctx, 'each score is multiplied by', 783, 46, { size: 14.5 });
      KEY.forEach((key, i) => fade(ctx, G(p, i) * (k === i || k === 4 ? 1 : 0.6), () => math(ctx, PSI[i], 783, 84 + 34 * i, { size: 16, color: i === 3 ? K.adv : K.rew })));
      seg(ctx, 640, 212, 926, 212, C.GREY_D, { width: 1.2 });
      fade(ctx, W(p, 0), () => { tx(ctx, 'exact mean', 783, 246, { size: 14.5 }); mono(ctx, vec3(D.mdp.grad), 783, 274, { color: C.WHITE }); });
      fade(ctx, W(p, 1), () => { tx(ctx, 'θ_{0} gains nothing: before the', 783, 246, { size: 14.5 }); tx(ctx, 'first action no reward was paid', 783, 268, { size: 14.5 }); });
      fade(ctx, W(p, 2), () => { tx(ctx, 'every part shrinks', 783, 246, { size: 14.5 }); mono(ctx, '8.14 / 1.23 = 6.6', 783, 278, { color: C.WHITE }); });
      fade(ctx, W(p, 3), () => { tx(ctx, 'θ_{2} gains nothing: after s_{2}', 783, 246, { size: 14.5 }); tx(ctx, 'comes the end, and the lottery', 783, 268, { size: 14.5 }); tx(ctx, 'is noise for both', 783, 290, { size: 14.5 }); });
      fade(ctx, W(p, 4), () => {
        tx(ctx, 'mean of 200,000 sampled episodes', 783, 236, { size: 14.5 });
        KEY.forEach((key, i) => mono(ctx, vec3(E[key].sm, 3), 783, 264 + 26 * i, { size: 14, color: C.WHITE }));
        tx(ctx, 'standard errors: at most 0.006, 0.006,', 783, 374, { size: 14 }); tx(ctx, '0.002 and 0.002', 783, 394, { size: 14 });
      });
    }, { st: 0 });
    s.step('How noisy is one episode as an estimate of the gradient? With the whole return on every score the variance, summed over the three parameters and computed exactly from the fourteen trajectories, is 13.54. The squared length of the gradient itself is 0.14.');
    s.step('Reward-to-go: 8.14. The parts of θ_{1} and θ_{2} shrink. The part of θ_{0} stays the same, because nothing was paid before the first action.', t => go(t, L, 1));
    s.step('Subtract the value of the state: 1.23. Most of what was left came from the size of the returns, around 5, and had nothing to do with the choice.', t => go(t, L, 2));
    s.step('Replace the rest of the episode by the value of the next state, which makes the TD error r_{t} + γV(s_{t+1}) − V(s_{t}): 0.53. This uses the exact V. An agent has to learn it, and then a price appears (Scene 10).', t => go(t, L, 3));
    s.step('All four have the same exact mean, and the simulated means agree with it within three standard errors. To bring the typical error of the average down to the length of the gradient takes 94 episodes with the first and 4 with the last.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: one transition of A2C
  (function a2c() {
    const s = new Scene('#s-a2c', { width: 720, height: 430, code: { title: 'A2C (Algorithm 5)', lang: 'py',
      lines: [['1', 'a ~ π(· | s)'], ['2', 's2, r, done = env.step(s, a)'], ['3', 'y = r + γ * (1 − done) * w[s2]'], ['4', 'δ = y − w[s]'], ['5', 'w[s] += η_w * δ'], ['6', 'θ += η_θ * γ**t * δ * ∇ log π(a | s)'], ['7', 's = s2']],
      vars: { w: K.val, δ: K.adv, y: K.rew, r: K.rew, θ: K.pol, π: K.pol, a: K.act, s: K.state, s2: K.state, γ: K.hi } } });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), late = k >= 5;
      const hiW = k === 2 ? 1 : k === 3 ? 0 : late ? 1 : -1, hiT = k === 4 ? 0 : late ? 1 : -1;
      const st = late ? ['s_{1}', 'a_{1}', 's_{2}', 'r = 0', 't = 1'] : ['s_{0}', 'a_{0}', 's_{1}', 'r = 3', 't = 0'];
      math(ctx, st[4], 60, 72, { size: 17 });
      node(ctx, 170, 72, st[0], { r: 25, size: 17 });
      fade(ctx, G(p, 1), () => {
        link(ctx, 170, 72, 330, 72, { r1: 25, r2: 18, color: K.act }); node(ctx, 330, 72, st[1], { r: 18, color: K.act, size: 14 });
        link(ctx, 330, 72, 520, 72, { r1: 18, r2: 25, color: K.model }); node(ctx, 520, 72, st[2], { r: 25, size: 17 });
        mono(ctx, st[3], 425, 50, { color: K.rew, size: 15 });
      });
      const table = (x, title, color, vals, hi) => {
        panel(ctx, x, 256, 300, 124, { color, title });
        vals.forEach((v, i) => {
          if (hi === i) panel(ctx, x + 14 + 92 * i, 288, 88, 78, { color: K.hi, width: 2.4 });
          math(ctx, `s_{${i}}`, x + 58 + 92 * i, 310, { color: K.state }); mono(ctx, v, x + 58 + 92 * i, 342, { size: 16, color });
        });
      };
      table(30, 'critic: w', K.val, [k >= 3 ? '4.70' : '4.00', late ? '2.30' : '3.00', '2.00'], hiW);
      table(390, 'actor: θ', K.pol, [k >= 4 ? '−0.350' : '0', late ? '−0.280' : '0', '0'], hiT);
      fade(ctx, G(p, 2), () => {
        panel(ctx, 130, 126, 460, 96, { color: K.adv, fill: K.adv, fillAlpha: 0.06 });
        mono(ctx, late ? 'y = 0 + 0.8 · 2.00 = 1.60' : 'y = 3 + 0.8 · 3.00 = 5.40', 360, 154, { size: 16, color: K.rew });
        mono(ctx, late ? 'δ = 1.60 − 3.00 = −1.40' : 'δ = 5.40 − 4.00 = +1.40', 360, 190, { size: 16, color: K.adv });
      });
      fade(ctx, W(p, 0), () => tx(ctx, 'two tables, both learned while playing', 360, 170, { size: 15 }));
    }, { st: 0 });
    s.step('Actor-critic keeps two things: the policy θ, called the actor, and a table w of state values, the critic. Take w = (4, 3, 2) and θ = 0, and step size 0.5 for both. The agent is in s_{0}.', { hl: ['1'], tok: ['π', 's'], watch: { w: '(4, 3, 2)', θ: '(0, 0, 0)' }, trace: '' });
    s.step('The actor draws a_{0}. The world pays 3 and moves to s_{1}. Nothing else is needed for an update: no waiting for the end of the episode.', { hl: ['1', '2'], tok: ['a', 'r', 's2'], watch: { a: 'a0', r: 3, s2: 's1' }, trace: '' }, t => go(t, L, 1));
    s.step('The critic prices the outcome. It hoped for 4 in s_{0}. It got 3 and now stands in a state it values at 3, which is worth 2.4 from here. The surprise is δ = +1.4.', { hl: ['3', '4'], tok: ['y', 'δ', 'r', 'w', 'γ'], watch: { y: 5.4, δ: 1.4 }, trace: 'δ = 3 + 0.8 * 3 − 4 = 1.4' }, t => go(t, L, 2));
    s.step('The critic learns from its surprise. It moves w(s_{0}) toward the target, from 4 to 4.7. This is the TD(0) rule of Chapter 2.', { hl: ['5'], tok: ['w', 'δ'], watch: { δ: 1.4 }, trace: 'w[s0] = 4 + 0.5 * 1.4 = 4.7' }, t => go(t, L, 3));
    s.step('The actor learns from the same number. A positive δ says that a_{0} went better than expected, so make it more likely: θ_{0} goes to −0.35 and the chance of a_{0} from 0.50 to 0.59.', { hl: ['6'], tok: ['θ', 'δ', 'π'], watch: { δ: 1.4, t: 0 }, trace: 'θ0 = 0.5 * 1 * 1.4 * (−0.5) = −0.35' }, t => go(t, L, 4));
    s.step('Next transition: s_{1}, a_{1}, reward 0, on to s_{2}. This time δ = −1.4, so the critic lowers w(s_{1}) to 2.3 and the actor makes a_{1} less likely: 0.43 in place of 0.50. If s_{2} had been the end, its value would count as 0.', { hl: ['3', '4', '5', '6'], tok: ['δ', 'w', 'θ'], watch: { t: 1, y: 1.6, δ: -1.4 }, trace: 'θ1 = 0.5 * 0.8 * (−1.4) * 0.5 = −0.28' }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 10: what a wrong critic costs
  (function bias() {
    const s = new Scene('#s-bias', { height: 470 }), T = [4.7, 3, 2.5];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), CR = k === 4 ? [100, 3, 2.5] : [4.7, 2, 4];
      // left: values
      panel(ctx, 14, 14, 300, 340, { color: C.GREY_D });
      tx(ctx, 'value of each state', 164, 38, { size: 14.5, color: K.val });
      const base = 300, u = 42;
      [0, 1, 2].forEach(i => {
        const x = 42 + 92 * i, off = k === 4 && i === 0, wrong = Math.abs(CR[i] - T[i]) > 0.01;
        rect(ctx, x, base - T[i] * u, 32, T[i] * u, K.val, 0.7);
        const h = off ? 226 : CR[i] * u;
        rect(ctx, x + 36, base - h, 32, h, wrong ? K.bad : K.val, 0.55);
        if (off) { seg(ctx, x + 32, base - 206, x + 72, base - 216, C.BG, { width: 5 }); }
        mono(ctx, num(T[i], 1), x + 16, base - T[i] * u - 11, { size: 13, color: K.val });
        mono(ctx, num(CR[i], CR[i] === 100 ? 0 : 1), x + 52, base - h - 11, { size: 13, color: wrong ? K.bad : K.val });
        math(ctx, `s_{${i}}`, x + 34, base + 16, { color: K.state });
      });
      seg(ctx, 34, base, 298, base, C.GREY_C, { width: 1.3 });
      tx(ctx, 'left bar: truth.  right bar: critic', 164, 342, { size: 13.5 });
      // middle: look-ahead
      const row = (y, w, a, b, c) => { math(ctx, w, 344, y, { align: 'left', size: 16 }); mono(ctx, a, 490, y, { color: K.val }); mono(ctx, b, 582, y, { color: c }); };
      const q = D.wrong.q, tq = D.mdp.Q, bad = k !== 4;
      fade(ctx, G(p, 1), () => {
        panel(ctx, 328, 14, 306, 340, { color: C.GREY_D });
        tx(ctx, 'E[r + γV(s′)]', 400, 38, { size: 14.5 }); tx(ctx, 'truth', 490, 62, { size: 14, color: K.val }); tx(ctx, 'critic', 582, 62, { size: 14, color: bad ? K.bad : K.val });
        [0, 1].forEach(a => row(92 + 26 * a, `s_{0}, a_{${a}}`, num(tq[0][a]), num(bad ? q[0][a] : tq[0][a]), bad ? K.bad : K.val));
      });
      fade(ctx, G(p, 2), () => {
        row(146, 'gap', '−1.16', bad ? '−0.36' : '−1.16', bad ? K.bad : K.val);
        [1, 2].forEach(i => { [0, 1].forEach(a => row(100 + 88 * i + 25 * a, `s_{${i}}, a_{${a}}`, num(tq[i][a]), num(bad ? q[i][a] : tq[i][a]), bad && Math.abs(q[i][a] - tq[i][a]) > 0.01 ? K.bad : K.val)); row(150 + 88 * i, 'gap', num(tq[i][1] - tq[i][0]), num(bad ? q[i][1] - q[i][0] : tq[i][1] - tq[i][0]), bad && i === 1 ? K.bad : K.val); });
      });
      fade(ctx, W(p, 1), () => { mono(ctx, 'a0: 0.7·2 + 0.3·4 = 2.6', 481, 190, { size: 13.5, color: K.bad }); mono(ctx, 'a1: 0.3·2 + 0.7·4 = 3.4', 481, 214, { size: 13.5, color: K.bad }); tx(ctx, 'the critic likes where a_{1} leads', 481, 250, { size: 14 }); });
      // right: gradient
      fade(ctx, G(p, 3), () => {
        const g = D.mdp.grad, m = bad ? D.wrong.m : g, y0 = 132, v = 330;
        panel(ctx, 648, 14, 298, 340, { color: C.GREY_D });
        tx(ctx, 'mean of the estimate', 797, 38, { size: 14.5, color: K.adv });
        seg(ctx, 664, y0, 930, y0, C.GREY_C, { width: 1.3 });
        [0, 1, 2].forEach(i => {
          const x = 676 + 90 * i;
          [[g[i], C.WHITE, 0], [m[i], bad && i < 2 ? K.bad : K.adv, 38]].forEach(([w, c, dx]) => { rect(ctx, x + dx, Math.min(y0, y0 - w * v), 34, Math.abs(w) * v, c, 0.7); mono(ctx, num(w), x + dx + 17, y0 - w * v + (w > 0 ? -11 : 13), { size: 11.5, color: c }); });
          math(ctx, `θ_{${i}}`, x + 33, 270, { color: K.pol });
        });
        tx(ctx, 'left bar: exact gradient', 797, 302, { size: 13.5 }); tx(ctx, 'right bar: with this critic', 797, 322, { size: 13.5 });
      });
      const say = ['the critic has s_{1} too low and s_{2} too high', 'errors at the next states enter the look-ahead', 'an advantage is a gap between actions, so only the gap matters', 'less than a third of the true push on θ_{0} is left', 's_{0} is never a next state, so its value acts only as a baseline', 'more episodes shrink the variance and leave the bias'];
      tx(ctx, say[k], 480, 398, { size: 15, color: C.WHITE });
      fade(ctx, W(p, 5), () => mono(ctx, 'squared error of the mean of N episodes = 0.0544 + 1.075 / N', 480, 432, { size: 15, color: K.bad }));
    }, { st: 0 });
    s.step('Now let the critic be wrong. The truth is V = (4.7, 3, 2.5). This critic says (4.7, 2, 4): it has the last two states in the wrong order.');
    s.step('From s_{0}, the action a_{1} leads mostly to s_{2}, which the critic overrates. The average target becomes 5.08 for a_{0} and 4.72 for a_{1}, in place of 5.28 and 4.12.', t => go(t, L, 1));
    s.step('What the actor hears is the gap between the actions. At s_{0} it shrinks from −1.16 to −0.36, and at s_{1} from −2 to −0.8. At s_{2} the next state is the end, whose value of 0 is known, so nothing is wrong there.', t => go(t, L, 2));
    s.step('So the mean of the estimate is (−0.09, −0.08, 0.14), not (−0.29, −0.20, 0.14). It is **biased**: averaging over many episodes leads to the wrong vector.', t => go(t, L, 3));
    s.step('Not every error hurts. Repair s_{1} and s_{2}, and let the critic claim 100 for s_{0}. That value enters only as −V(s_{0}), a baseline, and the mean is exact again. The noise is another matter: the variance is 2,271 in place of 0.53.', t => go(t, L, 4));
    s.step('Back to the critic with the wrong order. Bias stays when variance is averaged away. A2C bets that the critic improves faster than the actor needs it to.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: generalized advantage estimation, backwards
  (function gae() {
    const s = new Scene('#s-gae', { width: 720, height: 450, code: { title: 'GAE (Algorithm 6)', lang: 'py',
      lines: [['1', 'A = 0'], ['2', 'for t in reversed(range(T)):'], ['3', '    δ = r[t] + γ * v[t+1] − v[t]'], ['4', '    A = δ + γ * λ * A'], ['5', '    adv[t] = A'], ['6', '    y[t] = A + v[t]']],
      vars: { A: K.adv, δ: K.adv, adv: K.adv, r: K.rew, y: K.rew, v: K.val, γ: K.hi, λ: K.hi } } });
    const X = i => 215 + 170 * i, d = ['+1.4', '−1.4', '+4.0'], A = ['+1.48', '+0.20', '+4.00'];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      [['reward r_{t}', 66, K.rew], ['critic v_{t}', 104, K.val], ['TD error δ_{t}', 148, K.adv]].forEach(([w, y, c]) => tx(ctx, w, 14, y, { align: 'left', size: 14, color: c }));
      [0, 1, 2].forEach(i => {
        math(ctx, `t = ${i}`, X(i), 28, { size: 16, color: K.state });
        mono(ctx, String([3, 0, 6][i]), X(i), 66, { size: 17, color: K.rew });
        mono(ctx, String([4, 3, 2][i]), X(i), 104, { size: 17, color: K.val });
        const hot = k === 0 || (k === 3 && i === 2) || (k === 4 && i === 1) || (k === 5 && i === 0);
        panel(ctx, X(i) - 42, 130, 84, 36, { color: hot ? K.hi : K.adv, fill: K.adv, fillAlpha: 0.12, width: hot ? 2.6 : 1.4 });
        mono(ctx, d[i], X(i), 148, { size: 18, color: K.adv });
      });
      mono(ctx, 'v = 0', 660, 104, { size: 14, color: K.val }); tx(ctx, 'end', 660, 28, { size: 14 });
      // n-step sums at t = 0
      fade(ctx, only(p, [1, 2]), () => {
        [['A^{(1)}', ['1', '', ''], '= +1.40', '½'], ['A^{(2)}', ['1', '0.8', ''], '= +0.28', '¼'], ['A^{(3)}', ['1', '0.8', '0.64'], '= +2.84', '¼']].forEach(([w, c, sum, wt], j) => {
          const y = 214 + 48 * j;
          math(ctx, w, 60, y, { color: K.adv, size: 18 });
          c.forEach((v, i) => { if (v) { rect(ctx, X(i) - 42, y - 15, 84, 30, K.adv, 0.22); mono(ctx, `${v} · δ`, X(i), y, { size: 15 }); } });
          mono(ctx, sum, 660, y, { size: 15, color: C.WHITE });
          fade(ctx, W(p, 2), () => mono(ctx, `× ${wt}`, 118, y, { size: 16, color: K.hi }));
        });
      });
      fade(ctx, W(p, 1), () => tx(ctx, 'sums of the first n TD errors, discounted', 360, 372, { size: 15 }));
      fade(ctx, W(p, 2), () => {
        seg(ctx, 40, 344, 690, 344, C.GREY_C, { width: 1.3 });
        ['1', '0.4', '0.16'].forEach((v, i) => mono(ctx, `${v} · δ`, X(i), 370, { size: 16, color: K.hi }));
        mono(ctx, '= +1.48', 660, 370, { size: 16, color: K.hi });
        tx(ctx, 'weight of δ_{l} in the mix: (γλ)^{l} = 0.4^{l}', 360, 408, { size: 15 });
      });
      fade(ctx, G(p, 3), () => {
        tx(ctx, 'advantage A_{t}', 14, 260, { align: 'left', size: 14, color: K.adv });
        const last = k === 6, vals = last ? ['+2.84', '+1.80', '+4.00'] : A;
        [2, 1, 0].forEach((i, j) => {
          const at = 3 + j;
          panel(ctx, X(i) - 48, 238, 96, 44, { color: k === at ? K.hi : K.adv, width: k === at ? 2.6 : 1.4 });
          if (p.st < at - 0.5) mono(ctx, '?', X(i), 260, { size: 18, color: C.GREY_C });
          else mono(ctx, vals[i], X(i), 260, { size: 18, color: K.adv });
          fade(ctx, G(p, at), () => { vec(ctx, X(i), 170, X(i), 234, K.adv); if (i < 2) { vec(ctx, X(i + 1) - 52, 260, X(i) + 52, 260, K.adv); mono(ctx, last ? '× 0.8' : '× 0.4', (X(i) + X(i + 1)) / 2, 236, { size: 14, color: K.hi }); } });
        });
      });
      fade(ctx, only(p, [3, 4, 5]), () => mono(ctx, ['A = 4.0 + 0.4 · 0 = 4.00', 'A = −1.4 + 0.4 · 4.00 = 0.20', 'A = 1.4 + 0.4 · 0.20 = 1.48'][F.clamp(k - 3, 0, 2)], 385, 330, { size: 17, color: C.WHITE }));
      fade(ctx, W(p, 6), () => { [['λ = 0', ['+1.40', '−1.40', '+4.00'], 340], ['λ = 0.5', A, 374], ['λ = 1', ['+2.84', '+1.80', '+4.00'], 408]].forEach(([w, v, y]) => { math(ctx, w, 60, y, { color: K.hi }); v.forEach((x, i) => mono(ctx, x, X(i), y, { size: 16, color: K.adv })); }); });
      fade(ctx, W(p, 0), () => { tx(ctx, 'γ = 0.8 and λ = 0.5', 385, 240, { size: 16, color: K.hi }); tx(ctx, 'how good was the first action?', 385, 280, { size: 16 }); });
    }, { st: 0 });
    s.step('The winning episode again, now with a critic that says 4, 3, 2. It gives three TD errors: 3 + 0.8 · 3 − 4 = 1.4, then 0 + 0.8 · 2 − 3 = −1.4, then 6 − 2 = 4.', { hl: ['3'], tok: ['δ', 'r', 'v', 'γ'], watch: { γ: 0.8, λ: 0.5 }, trace: 'δ[0] = 3 + 0.8 * 3 − 4 = 1.4' });
    s.step('How good was the first action? Look one step ahead and trust the critic: +1.40. Look two steps ahead: +0.28. Wait for the end: +2.84. In each sum the critic’s values in the middle cancel, so the n-step advantage is a sum of TD errors.', { hl: ['3'], tok: ['δ', 'γ'], watch: { γ: 0.8 }, trace: '3 + 0 + 0.64 * 6 − 4 = 2.84' }, t => go(t, L, 1));
    s.step('Mix the three with weights that halve each time, λ = 0.5. The longest sum also gets what is left of the total weight, since looking further changes nothing after the end. Each δ then ends up with weight (γλ)^{l}, and the mix is 1.48.', { hl: ['4'], tok: ['λ', 'γ', 'δ'], watch: { γ: 0.8, λ: 0.5 }, trace: '1.4 + 0.4 * (−1.4) + 0.16 * 4 = 1.48' }, t => go(t, L, 2));
    s.step('No need to form the sums. Start from the end: A_{2} is the last TD error, 4.', { hl: ['1', '2', '3', '4'], tok: ['A', 'δ'], watch: { t: 2, δ: 4, A: 4 }, trace: 'A = 4 + 0.4 * 0 = 4' }, t => go(t, L, 3));
    s.step('One step back: its own TD error plus γλ = 0.4 of the advantage after it. The step looked bad (−1.4), and what followed redeems it: 0.20.', { hl: ['3', '4', '5'], tok: ['A', 'δ', 'γ', 'λ'], watch: { t: 1, δ: -1.4, A: 0.2 }, trace: 'A = −1.4 + 0.4 * 4 = 0.2' }, t => go(t, L, 4));
    s.step('And once more: 1.48, the number we got from the mix. One pass gives the advantages of all steps, and adding v back gives the targets for the critic.', { hl: ['3', '4', '5', '6'], tok: ['A', 'δ', 'y', 'v'], watch: { t: 0, δ: 1.4, A: 1.48 }, trace: 'A = 1.4 + 0.4 * 0.2 = 1.48;  y = 5.48' }, t => go(t, L, 5));
    s.step('The dial. λ = 0 returns the TD errors of A2C. λ = 1, now shown in the boxes, returns the reward-to-go minus the critic: 6.84 − 4 = 2.84, 4.8 − 3 = 1.80 and 6 − 2 = 4. Everything in between is a compromise.', { hl: ['4'], tok: ['λ', 'A'], watch: { λ: 1 }, trace: 'A = 1.4 + 0.8 * 1.8 = 2.84' }, t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 12: the dial between bias and variance
  (function dial() {
    const s = new Scene('#s-dial', { height: 480 }), Z = D.dial;
    const mk = top => F.axes({ x: 84, y: 40, w: 560, h: 340, xr: [0, 1], yr: [0, top], xt: [0, 0.25, 0.5, 0.75, 1], yt: top > 0.1 ? [0, 0.04, 0.08, 0.12, 0.16] : [0, 0.02, 0.04, 0.06], fx: v => String(v), fy: v => v.toFixed(2), xlab: 'λ', ylab: 'squared error, summed over θ', ylabDx: 58 });
    const wide = mk(0.18), tight = mk(0.07), curve = fn => Z.lams.map((l, i) => [l, fn(i)]);
    const NS = [10, 10, 10, 100, 1000, 100];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), P = k <= 2 ? wide : tight, N = NS[k], exact = k === 5;
      P.draw(ctx);
      const bias = curve(i => (exact ? 0 : Z.bias2[i])), va = curve(i => (exact ? Z.exact[i] : Z.var[i]) / N), sum = curve(i => bias[i][1] + va[i][1]);
      F.polyline(ctx, P, bias, K.bad, { width: 2.6 });
      fade(ctx, G(p, 1), () => F.polyline(ctx, P, va, K.state, { width: 2.6 }));
      fade(ctx, G(p, 2), () => {
        F.polyline(ctx, P, sum, C.WHITE, { width: 3 });
        const j = exact ? 0 : Math.round(Z.best[k - 1].lam * 100);      // the minimum of the unrounded curve, from the checks
        dot(ctx, P.X(sum[j][0]), P.Y(sum[j][1]), K.hi, 6.5);
        mono(ctx, `best λ = ${num(sum[j][0])}`, F.clamp(P.X(sum[j][0]), 150, 575), P.Y(sum[j][1]) - (k === 4 ? 40 : 22), { size: 15, color: K.hi });
      });
      panel(ctx, 672, 40, 274, 340, { color: C.GREY_D });
      const rows = [['squared bias', K.bad]]; if (k >= 1) rows.push(['variance / N', K.state]); if (k >= 2) rows.push(['their sum: mean squared error', C.WHITE]);
      F.legend(ctx, 690, 70, rows.map(([label, color]) => ({ label, color })), { vertical: true, rowH: 26, size: 14 });
      if (k >= 1) mono(ctx, `N = ${N.toLocaleString('en-US')} episodes`, 809, 180, { size: 17, color: C.WHITE });
      tx(ctx, exact ? 'critic: exact' : 'critic: (4.7, 2, 4)', 809, 212, { size: 14.5, color: exact ? K.val : K.bad });
      if (k >= 2 && k <= 4) {
        const b = Z.best[k - 1];
        tx(ctx, 'typical error (root of the sum)', 809, 256, { size: 14 });
        [['λ = 0', b.rms0], [`λ = ${num(b.lam)}`, b.rms], ['λ = 1', b.rms1]].forEach(([w, v], i) => { math(ctx, w, 760, 286 + 27 * i, { size: 16, color: i === 1 ? K.hi : C.GREY_A }); mono(ctx, num(v, 4), 860, 286 + 27 * i, { size: 15, color: i === 1 ? K.hi : C.GREY_A }); });
      }
      if (k === 3) tx(ctx, 'the vertical axis now ends at 0.07', 364, 446, { size: 14, color: K.hi });
    }, { st: 0 });
    s.step('Back to the critic of Scene 10, with GAE and its dial. The bias shrinks as λ grows, and is gone at λ = 1, where the critic is only a baseline. All curves are exact sums over the fourteen trajectories.');
    s.step('The variance of the mean of N = 10 episodes. For most of the range it grows with λ. With this critic it first dips a little, and is smallest at λ = 0.29.', t => go(t, L, 1));
    s.step('Add them. With 10 episodes the best setting is λ = 0.53. There the typical error is 0.34, against 0.40 at λ = 0 and 0.39 at λ = 1.', t => go(t, L, 2));
    s.step('With 100 episodes the variance is ten times smaller and the bias is as before. The best λ moves to 0.85.', t => go(t, L, 3));
    s.step('With 1,000 episodes it is 0.98. The more data goes into one step, the less a biased shortcut is worth. This is why no value of λ is right in general.', t => go(t, L, 4));
    s.step('And with an exact critic there is no bias at all. Then λ = 0 is best here for every N, since on this problem the variance grows with λ. That is not a law: with an exact critic the variance can also fall with λ. The right λ depends on the problem and on the critic.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 13: the natural gradient
  (function natural() {
    const s = new Scene('#s-natural', { height: 470 }), N = D.nat;
    const bell = (x, m, sd) => Math.exp(-0.5 * ((x - m) / sd) ** 2) / (sd * 2.5066);
    const sig = x => 1 / (1 + Math.exp(-x));
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, W(p, 0), () => [[0.5, 60, '2.00'], [2, 510, '0.125']].forEach(([sd, x0, kl]) => {
        const P = F.axes({ x: x0, y: 70, w: 390, h: 230, xr: [-5, 6], yr: [0, 0.85], xt: [-4, -2, 0, 2, 4, 6], yt: [] });
        P.draw(ctx);
        [[0, C.WHITE, null], [1, K.pol, [6, 5]]].forEach(([m, c, dash]) => F.polyline(ctx, P, Array.from({ length: 221 }, (_, i) => [-5 + i / 20, bell(-5 + i / 20, m, sd)]), c, { dash }));
        math(ctx, `σ = ${sd}`, x0 + 60, 90, { size: 18 });
        mono(ctx, `KL = ${kl}`, x0 + 195, 362, { size: 17, color: K.hi });
        tx(ctx, 'mean 0 (solid) and mean 1 (dashed)', x0 + 195, 392, { size: 14 });
      }));
      fade(ctx, W(p, 1), () => {
        const P = F.axes({ x: 90, y: 50, w: 540, h: 320, xr: [-6, 6], yr: [0, 1], xt: [-6, -4, -2, 0, 2, 4, 6], yt: [0, 0.5, 1], fy: v => v.toFixed(1), xlab: 'parameter θ_{s}', ylab: 'chance of a_{1}' });
        P.draw(ctx);
        F.polyline(ctx, P, Array.from({ length: 121 }, (_, i) => [-6 + i / 10, sig(-6 + i / 10)]), K.pol);
        [0, 4].forEach(t => { [t, t + 1].forEach(x => dot(ctx, P.X(x), P.Y(sig(x)), K.hi, 6)); seg(ctx, P.X(t), P.Y(sig(t)), P.X(t + 1), P.Y(sig(t)), K.hi, { dash: [4, 4] }); seg(ctx, P.X(t + 1), P.Y(sig(t)), P.X(t + 1), P.Y(sig(t + 1)), K.hi, { dash: [4, 4] }); });
        [['θ from 0 to 1', '0.500 → 0.731', 'KL = 0.120', 110], ['θ from 4 to 5', '0.982 → 0.993', 'KL = 0.0065', 250]].forEach(([a, b, c, y]) => { panel(ctx, 670, y - 28, 266, 108, { color: C.GREY_D }); math(ctx, a, 803, y - 4, { size: 16 }); mono(ctx, b, 803, y + 24, { size: 15, color: K.pol }); mono(ctx, c, 803, y + 54, { size: 16, color: K.hi }); });
      });
      fade(ctx, G(p, 2), () => {
        const cols = [['gradient g', N.g, 3, K.pol, 2], ['Fisher F', N.F, 4, C.WHITE, 3], ['F^{−1} g', N.nat, 2, K.hi, 3]];
        ['s_{0}', 's_{1}', 's_{2}'].forEach((w, i) => { math(ctx, w, 60, 128 + 62 * i, { size: 19, color: K.state }); mono(ctx, N.good[i].toFixed(3), 160, 128 + 62 * i, { size: 16, color: K.act }); });
        tx(ctx, 'chance of the', 160, 60, { size: 14, color: K.act }); tx(ctx, 'better action', 160, 80, { size: 14, color: K.act });
        cols.forEach(([h, v, d, c, at], j) => fade(ctx, G(p, at), () => {
          math(ctx, h, 300 + 140 * j, 72, { size: 17, color: c });
          v.forEach((x, i) => mono(ctx, num(x, d), 300 + 140 * j, 128 + 62 * i, { size: 17, color: c }));
        }));
        fade(ctx, G(p, 3), () => { math(ctx, 'Q(s, a_{1}) − Q(s, a_{0})', 790, 72, { size: 17, color: K.val }); N.nat.forEach((x, i) => mono(ctx, num(x), 790, 128 + 62 * i, { size: 17, color: K.val })); });
        seg(ctx, 30, 96, 930, 96, C.GREY_D, { width: 1.2 });
      });
      fade(ctx, W(p, 2), () => { tx(ctx, 'g = ρ(s) · π(a_{1}|s) · π(a_{0}|s) · (Q(s, a_{1}) − Q(s, a_{0}))', 480, 350, { size: 16 }); tx(ctx, 'the product of the two chances is only 0.045 here', 480, 384, { size: 15, color: K.bad }); });
      fade(ctx, W(p, 3), () => { tx(ctx, 'F = ρ(s) · π(a_{1}|s) · π(a_{0}|s) on the diagonal, 0 elsewhere', 480, 350, { size: 16 }); tx(ctx, 'dividing removes the visits and the chances', 480, 384, { size: 15, color: K.hi }); });
      fade(ctx, W(p, 4), () => {
        tx(ctx, 'first step, both scaled to δ^{T}Fδ = 0.01', 480, 330, { size: 15 });
        [['along g', N.first.plain, K.pol, 240], ['along F^{−1} g', N.first.natural, K.hi, 720]].forEach(([w, f, c, x]) => { math(ctx, w, x, 366, { size: 17, color: c }); mono(ctx, vec3(f.d, 3), x, 394, { size: 15, color: c }); mono(ctx, `J rises by ${f.gain.toFixed(4)}`, x, 422, { size: 15, color: C.WHITE }); });
      });
    }, { st: 0 });
    s.step('How far apart are two policies? Euclidean distance between parameters is a poor ruler. Both pictures move the mean of a Gaussian by 1 (after Figure 3.1). On the left the two share about a third of their area, on the right four fifths. The KL divergence sees it: 2 against 0.125.');
    s.step('The softmax has the same problem. One unit of θ moves the chance of a_{1} by 0.23 in the middle and by 0.01 at the edge. In KL that is 18 times less.', t => go(t, L, 1));
    s.step('Put our agent at a bad edge: θ = (3, 3, −3), where the better action has chance 0.047 in every state. The gradient is tiny, although the action values differ a lot. A confident policy hardly ever tries the alternative, so its slope is small.', t => go(t, L, 2));
    s.step('The **Fisher matrix** F, the mean outer product of the score with itself, measures how fast the policy changes. For this policy it is diagonal and contains the same small factors. The **natural gradient** F^{−1}g divides them away and leaves the gaps in action value.', t => go(t, L, 3));
    s.step('Compare like with like: one step along each direction, both of the same small size as measured by F. The plain gradient spends 62 percent of it on s_{0}. The natural one puts its largest share, 48 percent, on s_{1}, where the gap is largest. It gains 0.0454 against 0.0373.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 14: near and far from the answer
  (function race() {
    const s = new Scene('#s-race', { height: 450 }), Z = D.nat.race;
    const P = F.axes({ x: 76, y: 40, w: 540, h: 320, xr: [0, 80], yr: [3.5, 6], xt: [0, 20, 40, 60, 80], yt: [3.5, 4, 4.5, 5, 5.5, 6], fy: v => v.toFixed(1), xlab: 'steps of gradient ascent', ylab: 'J, exact' });
    const curve = a => a.map((v, i) => [i, v]);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      P.draw(ctx);
      seg(ctx, P.X(0), P.Y(5.96), P.X(80), P.Y(5.96), C.WHITE, { dash: [6, 5], width: 1.6 });
      tx(ctx, 'best possible 5.96', P.X(0) + 8, P.Y(5.96) - 14, { size: 13.5, align: 'left', color: C.WHITE });
      const set = k === 0 ? 'J0' : 'J3';
      [['plain', K.pol], ['natural', K.hi]].forEach(([n, c]) => { const q = curve(Z[n][set]); F.polyline(ctx, P, q, c, { width: 2.8 }); dot(ctx, P.X(q.at(-1)[0]), P.Y(q.at(-1)[1]), c, 5); });
      F.legend(ctx, 360, 300, [{ label: `plain gradient, step size ${num(Z.plain.eta)}`, color: K.pol }, { label: `natural gradient, step size ${num(Z.natural.eta, 3)}`, color: K.hi }], { vertical: true, size: 14, rowH: 22 });
      panel(ctx, 650, 40, 296, 320, { color: C.GREY_D });
      tx(ctx, 'steps until J is above 5.9', 798, 66, { size: 14.5 });
      tx(ctx, 'plain', 800, 100, { size: 14.5, color: K.pol }); tx(ctx, 'natural', 890, 100, { size: 14.5, color: K.hi });
      [['θ = (0, 0, 0)', 0], ['(3, 3, −3)', 1], ['(6, 6, −6)', 2]].forEach(([w, j]) => fade(ctx, G(p, j), () => {
        const y = 144 + 62 * j;
        if (k === j) panel(ctx, 658, y - 24, 280, 48, { color: K.hi });
        mono(ctx, w, 668, y, { size: 13.5, align: 'left' }); mono(ctx, String(Z.plain.counts[j]), 800, y, { size: 19, color: K.pol }); mono(ctx, String(Z.natural.counts[j]), 890, y, { size: 19, color: K.hi });
      }));
      tx(ctx, ['start: θ = 0', 'start: θ = (3, 3, −3)', 'curves as before; the start (6, 6, −6) is in the table'][k], 346, 428, { size: 14.5, color: C.WHITE });
    }, { st: 0 });
    s.step('Exact gradients, so no noise. Each method has one fixed step size, chosen so that both need 40 steps from θ = 0 to J above 5.9. From there we change only the start.');
    s.step('From the bad start (3, 3, −3) the plain gradient needs 68 steps and the natural one 76. No advantage: the plateau is still mild, and the plain gradient catches up with bigger steps in the middle.', t => go(t, L, 1));
    s.step('Start twice as far out, where the better actions have chance 0.0025. Now it is 468 against 114. The plain gradient shrinks with the chances. The natural one goes on at the pace set by the action values, so its count goes up by about the same amount each time: 40, 76, 114.', t => go(t, L, 2));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 15: the deterministic policy gradient
  (function dpg() {
    const s = new Scene('#s-dpg', { height: 470 }), Z = D.dpg, P2 = Z.P2;
    const Q = a => -(1 + a * a) - 0.9 * P2 * (1 + a) ** 2;
    const A = F.axes({ x: 72, y: 50, w: 390, h: 300, xr: [-1.6, 0.4], yr: [-6, 0], xt: [-1.6, -1.2, -0.8, -0.4, 0, 0.4], yt: [-6, -4, -2, 0], fx: v => num(v, 1), fy: v => num(v, 0), xlab: 'action a', ylab: 'Q(s = 1, a)', ylabDx: 40 });
    const B = F.axes({ x: 556, y: 50, w: 380, h: 300, xr: [0, 1], yr: [-4, -1], xt: [0, 0.2, 0.4, 0.6, 0.8, 1], yt: [-4, -3, -2, -1], fx: v => num(v, 1), fy: v => num(v, 0), xlab: 'controller gain k', ylab: 'J(k) from s = 1', ylabDx: 40 });
    const q = Array.from({ length: 81 }, (_, i) => [-1.6 + i / 40, Q(-1.6 + i / 40)]).filter(v => v[1] >= -6);
    const j = Z.curve.map((v, i) => [0.1 + i / 100, -v]), J = k => -(1 + k * k) / (1 - 0.9 * (1 - k) ** 2);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, 1 - G(p, 4), () => {
        A.draw(ctx); F.polyline(ctx, A, q, K.val, { width: 2.8 });
        dot(ctx, A.X(-0.2), A.Y(Q(-0.2)), K.pol, 6.5);
        tx(ctx, 'μ(1) = −0.2', A.X(-0.2) + 12, A.Y(Q(-0.2)) - 12, { size: 14, color: K.pol, align: 'left' });
        fade(ctx, G(p, 1), () => { const d = 0.36; seg(ctx, A.X(-0.2 - d), A.Y(Q(-0.2) - d * Z.dq), A.X(-0.2 + d), A.Y(Q(-0.2) + d * Z.dq), K.hi, { width: 2.6 }); tx(ctx, 'slope −3.13', A.X(0.02), A.Y(-4.6), { size: 14.5, color: K.hi }); });
        B.draw(ctx); F.polyline(ctx, B, j, K.rew, { width: 2.8 });
        fade(ctx, 1 - G(p, 3), () => { dot(ctx, B.X(0.2), B.Y(J(0.2)), K.pol, 6.5); tx(ctx, 'k = 0.2', B.X(0.2) + 14, B.Y(J(0.2)) + 6, { size: 14, color: K.pol, align: 'left' }); });
        fade(ctx, W(p, 2), () => vec(ctx, B.X(0.2) + 4, B.Y(J(0.2)) + 32, B.X(0.2) + 90, B.Y(J(0.2)) + 32, K.hi, { width: 4, head: 12 }));
        fade(ctx, G(p, 3), () => {
          Z.path.forEach(v => dot(ctx, B.X(v), B.Y(J(v)), K.pol, 5));
          seg(ctx, B.X(Z.k), B.Y(-4), B.X(Z.k), B.Y(J(Z.k)), C.WHITE, { dash: [5, 5], width: 1.5 });
          tx(ctx, 'k* = 0.588', B.X(Z.k) + 8, B.Y(-3.5), { size: 14, align: 'left', color: C.WHITE });
        });
        mono(ctx, ['next state s′ = s + a,  reward −(s² + a²),  γ = 0.9,  controller a = −k s', 'at a = −0.2 the critic says: push harder to the left', 'dQ/dk = (dμ/dk) · (dQ/da) = (−1) · (−3.13) = +3.13', 'thirteen dots: twelve steps of size 0.05 along (3.71)'][Math.min(k, 3)], 480, 430, { size: 15, color: C.WHITE });
      });
      fade(ctx, G(p, 4), () => {
        tx(ctx, 'variance of one sampled estimate of the same number, 3.13, in the state s = 1', 480, 40, { size: 16 });
        const cx = [170, 420, 660, 860];
        ['noise σ of the policy', 'score × Q', 'score × (Q − baseline)', '(3.71)'].forEach((h, i) => tx(ctx, h, cx[i], 92, { size: 14.5, color: [C.GREY_A, K.rew, K.adv, K.val][i] }));
        seg(ctx, 60, 112, 930, 112, C.GREY_D, { width: 1.3 });
        Z.var.forEach(([sg, a, b], i) => { const y = 144 + 44 * i; mono(ctx, String(sg), cx[0], y, { size: 17 }); mono(ctx, a.toFixed(a > 999 ? 0 : 1), cx[1], y, { size: 17, color: K.rew }); mono(ctx, b.toFixed(1), cx[2], y, { size: 17, color: K.adv }); mono(ctx, '0', cx[3], y, { size: 17, color: K.val }); });
        fade(ctx, G(p, 5), () => { panel(ctx, 564, 122, 192, 222, { color: K.hi }); mono(ctx, 'limit 2 · 3.13² = 19.6', 660, 370, { size: 15, color: K.hi }); });
      });
    }, { st: 0 });
    s.step('Continuous actions. The world adds the action to the state and charges for both squares. The controller is a = −k s with one parameter k. On the left, what each action in s = 1 is worth if the controller takes over afterwards. On the right, the value of the controller itself.');
    s.step('The controller with k = 0.2 answers s = 1 with a = −0.2. With a differentiable critic we need not try other actions to learn that this one is too timid: the slope of Q says which way to go, and how steeply.', t => go(t, L, 1));
    s.step('The chain rule carries the slope to the parameter. Raising k moves the action to the left at rate −1, and Q falls to the right at rate −3.13, so k should go up. Averaged over the visited states this is the **deterministic policy gradient theorem**, (3.71).', t => go(t, L, 2));
    s.step('Follow it. The gain settles at k* = 0.588, the exact optimum of this linear-quadratic problem. The first step covers most of the way.', t => go(t, L, 3));
    s.step('Compare with the score function. A policy −k s + σ·noise can be improved by (3.24) without any slope of Q. But as the noise gets small the score grows like 1/σ, and without a baseline the variance explodes. The deterministic form has nothing to sample here.', t => go(t, L, 4));
    s.step('A baseline, the value at the mean action, stops the explosion. Even so the variance never falls below 2 · 3.13² = 19.6. One slope from the critic carries more than one scalar outcome. The bill comes when the critic is learned and its slope is wrong.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 16: what TD3 repairs
  (function twin() {
    const s = new Scene('#s-twin', { height: 470 }), Z = D.twin;
    const P = F.axes({ x: 70, y: 40, w: 580, h: 340, xr: [-2, 2], yr: [-5, 1.5], xt: [-2, -1, 0, 1, 2], yt: [-4, -2, 0], fx: v => num(v, 0), fy: v => num(v, 0), xlab: 'action a', ylab: 'Q', ylabDx: 40 });
    const zip = y => Z.grid.map((x, i) => [x, y[i]]).filter(q => q[1] >= -5), truth = Z.grid.map(x => -x * x);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), x = P.X(Z.a);
      P.draw(ctx);
      if (k >= 5) { rect(ctx, P.X(Z.a - 0.4), P.y, P.X(Z.a + 0.4) - P.X(Z.a - 0.4), P.h, K.hi, 0.12 * G(p, 5)); tx(ctx, 'a + noise', x, P.y + 12, { size: 13.5, color: K.hi }); }
      F.polyline(ctx, P, zip(truth), C.WHITE, { dash: [7, 5], width: 2.2 });
      F.polyline(ctx, P, zip(Z.q1), K.val, { width: 2.8 });
      fade(ctx, G(p, 3), () => F.polyline(ctx, P, zip(Z.q2), K.state, { width: 2.8 }));
      fade(ctx, G(p, 1), () => {
        seg(ctx, x, P.Y(-5), x, P.Y(Z.v1), K.pol, { dash: [4, 4], width: 1.8 });
        dot(ctx, x, P.Y(Z.v1), K.val, 6.5); dot(ctx, x, P.Y(Z.v), C.WHITE, 5.5);
        tx(ctx, `actor: a = ${num(Z.a, 1)}`, x + 10, P.Y(-4.6), { size: 14, color: K.pol, align: 'left' });
      });
      fade(ctx, G(p, 3), () => dot(ctx, x, P.Y(Z.v2), K.state, 6.5));
      const items = [{ label: 'truth, −a²', color: C.WHITE, dash: [5, 4] }, { label: 'critic 1', color: K.val }]; if (k >= 3) items.push({ label: 'critic 2', color: K.state });
      F.legend(ctx, 200, 442, items, { size: 14 });
      panel(ctx, 676, 40, 270, 340, { color: C.GREY_D });
      const row = (y, w, v, c) => { tx(ctx, w, 692, y, { size: 14, align: 'left' }); mono(ctx, v, 930, y, { size: 15, align: 'right', color: c }); };
      const avg = key => `${sgn(Z[key][0], 2)}`;
      fade(ctx, W(p, 0), () => { tx(ctx, 'the best action is 0', 811, 90, { size: 15 }); tx(ctx, 'the critic has smooth errors', 811, 130, { size: 15, color: K.val }); tx(ctx, 'with standard deviation 0.5', 811, 152, { size: 15, color: K.val }); });
      fade(ctx, G(p, 1), () => { tx(ctx, 'at the actor’s choice', 811, 66, { size: 14.5 }); row(98, 'critic 1 says', num(Z.v1), K.val); row(124, 'truth', num(Z.v), C.WHITE); });
      fade(ctx, G(p, 3), () => { row(150, 'critic 2 says', num(Z.v2), K.state); row(176, 'smaller of the two', num(Z.v2), K.hi); });
      fade(ctx, G(p, 2), () => { seg(ctx, 692, 202, 930, 202, C.GREY_D, { width: 1.2 }); tx(ctx, 'mean error, 4,000 random critics', 811, 224, { size: 14 }); row(256, 'one critic', avg('one'), K.bad); });
      fade(ctx, G(p, 4), () => row(284, 'smaller of two', avg('two'), K.hi));
      fade(ctx, G(p, 5), () => { row(312, 'one, smoothed', avg('smooth'), K.bad); row(340, 'both repairs', avg('both'), K.hi); });
      fade(ctx, G(p, 2), () => tx(ctx, 'standard errors at most 0.007', 811, 366, { size: 13, color: C.GREY_B }));
    }, { st: 0 });
    s.step('A learned critic is the truth plus errors. Here is one critic with made-up smooth errors (our toy), and the actor will climb it.');
    s.step('The actor finds the critic’s highest point, a = 0.7. The critic promises 0.23 there and the truth is −0.49. The actor is drawn to places where the error is positive. In TD learning this promise becomes the target for the state before, and spreads.', t => go(t, L, 1));
    s.step('It is no accident of this drawing. Over 4,000 random critics of this kind, the value at the actor’s choice is too high by 0.52 on average, although each error by itself averages to zero.', t => go(t, L, 2));
    s.step('**Clipped double Q-learning**: train a second critic and use the smaller of the two in the target. Its errors are different, and here it does not share the peak: it says −1.06.', t => go(t, L, 3));
    s.step('On average the smaller value is off by −0.07, slightly too low. The argument for preferring this side: an actor moves toward overrated actions, and away from underrated ones.', t => go(t, L, 4));
    s.step('**Target policy smoothing** averages the target over small noise on the action (shaded), which flattens narrow peaks: 0.35 in place of 0.52 for one critic. Third, **delayed updates**: the critics get several updates for each one of the actor. Together these make TD3.', t => go(t, L, 5));
    s.done();
  })();
})();
