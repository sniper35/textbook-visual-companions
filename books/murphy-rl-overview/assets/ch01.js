/* Murphy RL overview, Chapter 1: the animated scenes. Numbers come from ch01-data.js (checks/ch01_checks.py).
 *
 * Every scene has one drawing layer whose only moving property is `st`, the step number. A piece that arrives at step k is
 * drawn at strength G(p, k); a highlight that belongs to step k alone uses W(p, k). Each step sends `st` to its own whole
 * number, so nothing can rest half way. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, G, W, tx, fade, seg, vec, dot, node, link, panel } = F;
  const D = window.CH01;
  const near = p => Math.round(p.st);                       // the step whose words are shown while st moves
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));   // 1 at each of these steps, 0 at the others
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const mathText = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'mono', size: 13.5 }, o));
  const box = (ctx, x, y, label, color, o = {}) => {        // a function node of Figure 1.2: solid if deterministic, dashed if random
    panel(ctx, x - 17, y - 17, 34, 34, { color, fill: color, fillAlpha: 0.12, radius: 3, dash: o.random ? [5, 4] : null, width: 1.8 });
    mathText(ctx, label, x, y, { size: 17 });
  };

  const minus = str => str.replace('-', '−');

  // ------------------------------------------------------------------ Scene 1: one turn of the loop (Figure 1.2)
  (function loop() {
    const s = new Scene('#s-loop', { height: 530 });
    const b = D.corridor, two = v => v.toFixed(2);
    const N = {                                              // variables: x, y, label, colour, value in the corridor, where the value sits
      th: [215, 75, 'θ_{t}', K.pol], z: [90, 200, 'z_{t}', K.state, `p(cell 2) = ${two(b.b2[2])}`, 0, 40],
      a: [215, 324, 'a_{t}', K.act, 'right', -52, 0], zp: [460, 200, 'z_{t+1|t}', K.state, `p(cell 3) = ${two(b.p3[3])}`, 0, -40],
      oh: [460, 324, 'ô_{t+1}', K.state, `p(wall) = ${two(b.wall3)}`, -84, 0], o: [600, 324, 'o_{t+1}', K.state, 'wall', 50, 0],
      z1: [740, 200, 'z_{t+1}', K.state, `p(cell 3) = ${two(b.b3[3])}`, 0, 40], th1: [870, 75, 'θ_{t+1}', K.pol],
      w: [90, 455, 'w_{t}', K.model, 'cell 2', 0, 38], w1: [600, 455, 'w_{t+1}', K.model, 'cell 3', 0, 38] };
    const FN = { pi: [215, 140, 'π', K.pol, 1], M: [215, 455, 'M', K.model, 1], O: [600, 393, 'O', K.model, 1], P: [335, 200, 'P', K.state],
      D: [460, 262, 'D', K.state], E: [600, 262, 'E', K.state], U: [600, 200, 'U', K.state], A: [740, 75, 'A', K.pol] };
    const EDGE = [['th', 'pi'], ['z', 'pi'], ['pi', 'a'], ['a', 'M'], ['w', 'M'], ['M', 'w1'], ['w1', 'O'], ['O', 'o'], ['z', 'P'], ['a', 'P'], ['P', 'zp'],
      ['zp', 'D'], ['D', 'oh'], ['zp', 'U'], ['o', 'E'], ['E', 'U'], ['U', 'z1'], ['z1', 'A'], ['th', 'A'], ['A', 'th1']];
    const PART = [null, ['z', 'th', 'pi', 'a'], ['w', 'a', 'M', 'w1', 'O', 'o'], ['z', 'a', 'P', 'zp', 'D', 'oh'], ['zp', 'o', 'E', 'U', 'z1'],
      ['z1', 'th', 'A', 'th1'], ['z', 'w', 'th', 'pi', 'a', 'M', 'w1', 'o', 'z1']];
    const strength = (p, ids) => {                           // full when the running step names every id, faint otherwise
      let a = 0;
      PART.forEach((part, k) => { a += W(p, k) * (!part || ids.every(i => part.includes(i)) ? 1 : 0.22); });
      return a;
    };
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 20, 18, 920, 332, { color: C.GREY_D });
      panel(ctx, 20, 362, 920, 152, { color: C.GREY_D });
      tx(ctx, 'agent', 906, 334, { color: C.GREY_B });
      tx(ctx, 'environment', 886, 380, { color: C.GREY_B });
      const at = id => N[id] || FN[id], rad = id => (N[id] ? 24 : 18);
      for (const [i, j] of EDGE) fade(ctx, strength(p, [i, j]), () => {
        const [x1, y1] = at(i), [x2, y2] = at(j);
        link(ctx, x1, y1, x2, y2, { r1: rad(i), r2: rad(j), color: C.GREY_B, width: 1.8 });
      });
      for (const id in FN) fade(ctx, strength(p, [id]), () => box(ctx, FN[id][0], FN[id][1], FN[id][2], FN[id][3], { random: FN[id][4] }));
      const mdp = near(p) === 6, name = { z: 's_{t}', w: 's_{t}', w1: 's_{t+1}', o: 's_{t+1}', z1: 's_{t+1}' };
      for (const id in N) fade(ctx, strength(p, [id]), () => {
        const [x, y, label, color, value, dx, dy] = N[id];
        node(ctx, x, y, mdp && name[id] ? name[id] : label, { r: 24, color: mdp && name[id] ? K.state : color, size: 15 });
        if (value && !(mdp && name[id])) mono(ctx, value, x + dx, y + dy, { size: 13, color: C.GREY_A });
      });
      fade(ctx, W(p, 5) + W(p, 0), () => tx(ctx, 'also reads z_{t}, a_{t}, r_{t}', 740, 38, { size: 13, color: C.GREY_B }));
    }, { st: 0 });
    s.step('One turn of the loop, drawn as in Figure 1.2. Circles are variables, squares are functions, and a dashed square draws random numbers. The values belong to a robot in a corridor of six cells that we compute in Scene 5.');
    s.step('**Act.** The policy π, with parameters θ_{t}, reads the agent’s own state z_{t} and picks an action. The robot goes right. It never sees the world state w_{t}: here it gives cell 2, where it really stands, a probability of only 0.40.', t => go(t, L, 1));
    s.step('**The world moves.** M turns w_{t} and the action into w_{t+1}, with some randomness: the robot is now in cell 3. The world then emits an observation through the noisy sensor O. The agent receives “wall” and nothing else.', t => go(t, L, 2));
    s.step('**Predict.** From z_{t} and its own action the agent computes z_{t+1|t}, its state before looking. A decoder D can turn that into a predicted observation ô_{t+1}: it expects a wall with probability 0.39. The gap between ô and o is a training signal (Chapter 4).', t => go(t, L, 3));
    s.step('**Update.** The observation passes through an encoder E, and U folds it into the prediction. Seeing a wall raises cell 3 from 0.33 to 0.76. P followed by U is the state-update function SU of equation (1.10).', t => go(t, L, 4));
    s.step('**Learn.** On a slower clock an algorithm A changes the parameters of the policy. What A is, and what it stores besides θ, is the subject of the whole survey.', t => go(t, L, 5));
    s.step('**The MDP shortcut.** If the observation shows the whole world state, then z, o and w are one quantity, written s. Prediction, encoding and updating are no longer needed: the policy reads s_{t} and the world returns s_{t+1}.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: maximum expected utility on a small tree
  (function utility() {
    const s = new Scene('#s-meu', { height: 450 });
    const L = F.layer(s, (ctx, p) => {
      const edge = (x1, y1, x2, y2, label, o = {}) => {
        seg(ctx, x1, y1, x2, y2, o.on ? K.hi : C.GREY_C, { width: o.on ? 3 : 1.6 });
        if (label) mono(ctx, label, x1 + (x2 - x1) * (o.f ?? 0.5), y1 + (y2 - y1) * (o.f ?? 0.5) + (o.dy ?? -13), { size: 13, color: o.on ? K.hi : C.GREY_A });
      };
      const pay = (x, y, v) => { panel(ctx, x - 26, y - 15, 52, 30, { color: K.rew, fill: K.rew, fillAlpha: 0.14, radius: 6 }); mono(ctx, v, x, y, { color: K.rew, size: 15 }); };
      const act = (x, y, label) => { panel(ctx, x - 48, y - 15, 96, 30, { color: K.act, fill: K.act, fillAlpha: 0.14, radius: 15 }); tx(ctx, label, x, y, { color: C.WHITE, size: 14 }); };
      const k = near(p), best = k === 4;
      edge(84, 220, 172, 90, '');
      edge(84, 220, 172, 290, '', { on: best });
      edge(268, 90, 384, 90, '');
      edge(268, 290, 384, 200, '0.7', { f: 0.4, dy: -16 });
      edge(268, 290, 388, 350, '0.3', { f: 0.5, dy: 19 });
      edge(432, 350, 502, 300, '');
      edge(432, 350, 502, 405, '', { on: best || k === 2 });
      edge(598, 300, 644, 262, '0.5', { f: 0.3, dy: -17 });
      edge(598, 300, 644, 326, '0.5', { f: 0.5, dy: 18 });
      edge(598, 405, 644, 405, '');
      node(ctx, 60, 220, 's_{0}', { r: 24 });
      act(220, 90, 'road');
      act(220, 290, 'shortcut');
      pay(410, 90, '6');
      pay(410, 200, '10');
      node(ctx, 410, 350, 's_{1}', { r: 24 });
      act(550, 300, 'wait');
      act(550, 405, 'turn back');
      pay(670, 262, '8');
      pay(670, 326, '−4');
      pay(670, 405, '3');
      tx(ctx, 'clear', 410, 170, { size: 13 });
      tx(ctx, 'blocked', 410, 389, { size: 13 });
      fade(ctx, G(p, 1), () => { mono(ctx, 'worth 2', 550, 272, { color: K.val }); mono(ctx, 'worth 3', 550, 433, { color: K.val }); });
      fade(ctx, G(p, 2), () => mono(ctx, 'V(s1) = 3', 410, 411, { color: K.val }));
      fade(ctx, G(p, 3), () => mono(ctx, 'worth 7.9', 205, 320, { color: K.val }));
      fade(ctx, G(p, 4), () => mono(ctx, 'worth 6', 220, 62, { color: K.val }));
      panel(ctx, 724, 40, 216, 370, { color: C.GREY_D });
      tx(ctx, 'V(s_{0}) of each policy', 832, 62, { color: C.GREY_A });
      if (k < 4) tx(ctx, 'to be computed', 832, 225, { color: C.GREY_C });
      fade(ctx, G(p, 4), () => {
        F.bars(ctx, { x: 740, y: 110, w: 184, h: 220, vals: [6, 7.6, 7.9], colors: [K.val, K.val, K.hi], range: [0, 10], fmt: v => v.toFixed(1), labels: ['', '', ''] });
        [['road'], ['shortcut,', 'wait'], ['shortcut,', 'turn back']].forEach((w, i) => w.forEach((x, j) => tx(ctx, x, 740 + (i + 0.5) * 61.3, 350 + 17 * j, { size: 13, color: C.WHITE })));
      });
    }, { st: 0 });
    s.step('A delivery with two decisions (our example). The road pays 6 for sure. The shortcut is clear with probability 0.7 and then pays 10. If it is blocked, the robot must decide again: wait, which pays 8 or −4 with even odds, or turn back for 3.');
    s.step('Start with the last decision. Waiting is worth 0.5 · 8 + 0.5 · (−4) = 2 on average. Turning back is worth 3.', t => go(t, L, 1));
    s.step('A reward maximiser standing at the blockage turns back, so being in s_{1} is worth 3 to it. Waiting would sometimes have paid 8. The criterion looks at the average and at nothing else.', t => go(t, L, 2));
    s.step('Now the first decision can be priced. The shortcut is worth 0.7 · 10 + 0.3 · 3 = 7.9, because the robot already knows what it would do if blocked.', t => go(t, L, 3));
    s.step('The three policies are worth 6, 7.6 and 7.9. The best one, π*, takes the shortcut and turns back if it is blocked. A policy is a full plan of this kind: an action for every state it could end up in.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: the return, computed backwards
  (function returnBackwards() {
    const s = new Scene('#s-return', { width: 720, height: 420, code: { title: 'Return, equation (1.8)', lang: 'py',
      lines: [['1', 'G = 0'], ['2', 'for t in reversed(range(T)):'], ['3', '    G = r[t] + γ * G'], ['4', '    out[t] = G']], vars: { G: K.rew, r: K.rew, γ: K.hi, t: K.state } } });
    const r = [2, 0, 1, 4], ret = [2.75, 1.5, 3, 4], X = i => 120 + 160 * i;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      tx(ctx, 'reward r_{t}', 20, 120, { align: 'left', color: K.rew });
      tx(ctx, 'return G_{t}', 20, 290, { align: 'left', color: K.rew });
      r.forEach((v, i) => {
        const now = k >= 1 && k <= 4 && i === 4 - k;
        mathText(ctx, `t = ${i}`, X(i), 50, { size: 16, color: K.state });
        panel(ctx, X(i) - 32, 95, 64, 50, { color: now ? K.hi : K.rew, fill: K.rew, fillAlpha: 0.14, width: now ? 3 : 1.5 });
        mono(ctx, String(v), X(i), 120, { size: 19, color: K.rew });
        panel(ctx, X(i) - 32, 265, 64, 50, { color: now ? K.hi : K.rew, width: now ? 3 : 1.5, fill: K.rew, fillAlpha: 0.08 });
        const step = 4 - i;
        if (p.st < step) mono(ctx, '?', X(i), 290, { size: 19, color: C.GREY_C });
        fade(ctx, G(p, step), () => {
          if (p.st < step) return;
          mono(ctx, String(ret[i]), X(i), 290, { size: 19, color: K.rew });
        });
        fade(ctx, G(p, step), () => {
          vec(ctx, X(i), 150, X(i), 260, K.rew, { width: 2 });
          if (i < 3) { vec(ctx, X(i + 1) - 36, 290, X(i) + 36, 290, K.rew, { width: 2 }); tx(ctx, '× γ', (X(i) + X(i + 1)) / 2, 272, { size: 14, color: K.hi }); }
        });
      });
      tx(ctx, 'T = 4 rewards, γ = 0.5', 360, 388, { size: 14 });
      fade(ctx, W(p, 5), () => mono(ctx, '2 + 0.5·0 + 0.25·1 + 0.125·4 = 2.75', 360, 350, { size: 15, color: C.WHITE }));
    }, { st: 0 });
    s.step('Four rewards arrive at t = 0, 1, 2, 3 and then the episode ends. The return G_{t} adds up what is still to come, each step of delay costing a factor γ = 0.5.', { hl: ['1'], tok: ['G'], watch: { G: 0 } });
    s.step('Work from the end. After the last reward nothing follows, so G_{3} = 4.', { hl: ['3', '4'], tok: ['G', 'r', 'γ', 't'], watch: { t: 3, r: 4, G: 4 }, trace: 'G = 4 + 0.5 * 0 = 4' }, t => go(t, L, 1));
    s.step('One step earlier the reward is 1, and everything after it is already summed up in G_{3}: 1 + 0.5 · 4 = 3.', { hl: ['3', '4'], tok: ['G', 'r', 'γ', 't'], watch: { t: 2, r: 1, G: 3 }, trace: 'G = 1 + 0.5 * 4 = 3' }, t => go(t, L, 2));
    s.step('The reward at t = 1 is zero, and still G_{1} = 0.5 · 3 = 1.5. A state can be worth something without paying anything itself.', { hl: ['3', '4'], tok: ['G', 'r', 'γ', 't'], watch: { t: 1, r: 0, G: 1.5 }, trace: 'G = 0 + 0.5 * 3 = 1.5' }, t => go(t, L, 3));
    s.step('At the start G_{0} = 2 + 0.5 · 1.5 = 2.75. One pass over the rewards gave all four returns.', { hl: ['3', '4'], tok: ['G', 'r', 'γ', 't'], watch: { t: 0, r: 2, G: 2.75 }, trace: 'G = 2 + 0.5 * 1.5 = 2.75' }, t => go(t, L, 4));
    s.step('The direct sum of equation (1.6) gives the same 2.75. The recursion G_{t} = r_{t} + γ G_{t+1} matters more than the sum: take expectations of both sides and it becomes Bellman’s equation.', { hl: ['3'], tok: ['G', 'r', 'γ'], watch: { G: 2.75 } }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: a discount is a chance of ending
  (function survive() {
    const s = new Scene('#s-survive', { height: 450 }), S = D.survive;
    const P = F.axes({ x: 600, y: 60, w: 320, h: 300, xr: [0, 40], yr: [0, 1], xt: [0, 10, 20, 30, 40], yt: [0, 0.5, 1], fy: v => v.toFixed(1), xlab: 'steps t', ylab: 'share still running' });
    const curve = Array.from({ length: 161 }, (_, i) => [i / 4, S.gamma ** (i / 4)]);
    const L = F.layer(s, (ctx, p) => {
      const x0 = 92, dx = 7.6;
      tx(ctx, 'episodes: one square per step, reward 1 each', 280, 32, { size: 14 });
      S.lengths.forEach((n, i) => fade(ctx, i ? 0.2 + 0.8 * G(p, 1) : 1, () => {
        const y = 66 + 27 * i;
        mono(ctx, String(n), 78, y, { size: 13, align: 'right', color: K.rew });
        for (let j = 0; j < n; j++) { ctx.fillStyle = K.rew; ctx.fillRect(x0 + j * dx, y - 7, dx - 1.6, 14); }
        dot(ctx, x0 + n * dx + 6, y, K.bad, 3.5);
      }));
      tx(ctx, 'total', 60, 40, { size: 13, color: K.rew });
      fade(ctx, 1 - G(p, 2), () => {                         // the rule that decides after every step
        node(ctx, 660, 210, 'running', { r: 42, size: 14, font: 'sans' });
        node(ctx, 860, 210, 'ended', { r: 42, size: 14, font: 'sans', color: K.bad });
        link(ctx, 660, 210, 860, 210, { r1: 42, r2: 42 });
        tx(ctx, '1 − γ = 0.1', 760, 190, { size: 14 });
        ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(660, 148, 30, 0.82 * Math.PI, 2.12 * Math.PI); ctx.stroke();
        vec(ctx, 688, 159, 684, 168, C.GREY_B, { width: 2, head: 9 });
        tx(ctx, 'γ = 0.9, collect 1 more', 660, 100, { size: 14 });
      });
      fade(ctx, G(p, 1), () => tx(ctx, `mean of these twelve: ${S.firstMean}`, 280, 400, { size: 14, color: K.rew }));
      fade(ctx, G(p, 2), () => {
        P.draw(ctx);
        fade(ctx, G(p, 3), () => {
          ctx.beginPath(); ctx.moveTo(P.X(0), P.Y(0)); curve.forEach(([a, b]) => ctx.lineTo(P.X(a), P.Y(b))); ctx.lineTo(P.X(40), P.Y(0)); ctx.closePath();
          ctx.globalAlpha *= 0.2; ctx.fillStyle = K.rew; ctx.fill();
        });
        F.polyline(ctx, P, curve, K.hi, { width: 2 });
        S.alive.forEach((v, t) => dot(ctx, P.X(t), P.Y(v), K.state, 3));
        F.legend(ctx, 740, 84, [{ label: 'γ^{t} with γ = 0.9', color: K.hi }, { label: 'simulated share', color: K.state, swatch: true }], { vertical: true });
      });
      fade(ctx, W(p, 3), () => tx(ctx, 'sum of γ^{t} = 1/(1 − γ) = 10', 800, 175, { size: 15, color: K.rew }));
      fade(ctx, W(p, 4), () => {
        seg(ctx, P.X(10), P.Y(0), P.X(10), P.Y(0.62), C.WHITE, { dash: [5, 4], width: 1.8 });
        tx(ctx, 'horizon 1/(1 − γ) = 10 steps', P.X(10) + 8, P.Y(0.6), { size: 14, color: C.WHITE, align: 'left' });
      });
    }, { st: 0 });
    s.step(`Another reading of γ. After every step the episode goes on with probability γ = 0.9 and stops with probability 0.1. The reward is 1 a step and is not discounted at all. This episode lasted ${S.lengths[0]} steps, so it collected ${S.lengths[0]}.`);
    s.step(`Twelve simulated episodes. The lengths vary a great deal, from ${Math.min(...S.lengths)} step to ${Math.max(...S.lengths)}, and their mean is ${S.firstMean}.`, t => go(t, L, 1));
    s.step(`The reward at step t is collected only if the episode is still running then, which has probability γ^{t}. The dots are the share still running among ${S.n.toLocaleString('en-US')} simulated episodes, and they sit on the curve.`, t => go(t, L, 2));
    s.step(`So the expected plain total is the sum of γ^{t} · 1, which is the discounted return: 10. The simulated mean total is ${S.mean.toFixed(2)}, with a standard error of ${S.se.toFixed(2)}. The same holds for any bounded sequence of rewards.`, t => go(t, L, 3));
    s.step('That gives γ a unit. An agent with γ = 0.9 plans as if it had about 10 steps to live. With γ = 0.95 and a step every 0.1 seconds the horizon is 20 steps, or 2 seconds.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: belief in the corridor
  (function belief() {
    const s = new Scene('#s-belief', { width: 720, height: 430, code: { title: 'State update SU = U(P(z, a), o)', lang: 'py',
      lines: [['1', 'b = uniform over the cells'], ['2', 'b = b * p(o | w); b /= sum(b)'], ['3', 'loop:'], ['4', '    b = b @ T[a]'], ['5', '    b = b * p(o | w)'], ['6', '    b = b / sum(b)']],
      vars: { b: K.state, a: K.act, o: K.hi, T: K.model } } });
    const B = D.corridor, STAGE = [B.b0, B.b1, B.p2, B.b2, B.p3, B.b3], WORLD = [1, 1, 2, 2, 3, 3], DOOR = [0, 1, 1, 0, 0, 1];
    const EVENT = ['nothing seen yet', 'sees a door', 'moves right', 'sees a door', 'moves right', 'sees a wall'], x0 = 76, cw = 98, base = 262, unit = 210;
    const L = F.layer(s, (ctx, p) => {
      const i = Math.min(4, Math.floor(p.st)), u = p.st - i, k = near(p), color = k === 2 || k === 4 ? K.model : K.state;
      tx(ctx, 'belief', 38, 150, { size: 14, color: K.state });
      for (let c = 0; c < 6; c++) {
        const v = F.lerp(STAGE[i][c], STAGE[i + 1][c], u), x = x0 + c * cw, h = v * unit;
        fade(ctx, 0.75, () => { ctx.fillStyle = color; ctx.fillRect(x + 18, base - h, cw - 36, h); });
        mono(ctx, STAGE[k][c].toFixed(2), x + cw / 2, base - h - 12, { size: 14, color: C.WHITE });
        panel(ctx, x + 2, base + 12, cw - 4, 74, { color: C.GREY_C, radius: 3 });
        if (DOOR[c]) { panel(ctx, x + 32, base + 28, 34, 57, { color: C.GREY_A, fill: C.GREY_A, fillAlpha: 0.16, radius: 2 }); dot(ctx, x + 58, base + 58, C.GREY_A, 2.2); }
        mono(ctx, `cell ${c}`, x + cw / 2, base + 104, { size: 13, color: C.GREY_B });
      }
      seg(ctx, x0, base, x0 + 6 * cw, base, C.GREY_C, { width: 1.4 });
      const wx = x0 + cw * (F.lerp(WORLD[i], WORLD[i + 1], u) + 0.5);
      dot(ctx, wx, base + 70, K.model, 8);
      tx(ctx, 'the robot, hidden from itself', wx, base + 128, { size: 13, color: K.model });
      tx(ctx, `agent: ${EVENT[k]}`, 370, 26, { size: 16, color: k === 2 || k === 4 ? K.act : K.hi });
    }, { st: 0 });
    s.step('Six cells, with doors at cells 1, 2 and 5. The robot knows this map and does not know where it is, so its belief gives every cell 1/6. Its sensor reports door or wall and errs one time in ten. Its move to the right works 8 times in 10.', { hl: ['1'], tok: ['b'], watch: { b: '1/6 each' } });
    s.step('It sees a door. Each cell’s probability is multiplied by the chance of that reading there, 0.9 at a door and 0.1 at a wall, and the six numbers are rescaled to sum to 1. Three cells explain the reading equally well: this is perceptual aliasing.', { hl: ['2'], tok: ['b', 'o'], watch: { o: 'door' }, trace: '0.9/6 / (3·0.9/6 + 3·0.1/6) = 0.30' }, t => go(t, L, 1, 1));
    s.step('It moves right. Before looking again it pushes the belief through the dynamics: 80 percent of each cell’s probability moves one cell on and 20 percent stays. Probability piles up at the far wall, where a move changes nothing.', { hl: ['4'], tok: ['b', 'a', 'T'], watch: { a: 'right' }, trace: 'cell 2: 0.2·0.30 + 0.8·0.30 = 0.30' }, t => go(t, L, 2, 1));
    s.step('A door again. Two doors in a row fit cells 1 then 2, and they also fit standing at cell 5 throughout. Cell 1 keeps some probability because the move may have failed. The belief keeps all of these stories alive with their right weights.', { hl: ['5', '6'], tok: ['b', 'o'], watch: { o: 'door' }, trace: 'cell 2: 0.9·0.30 / 0.671 = 0.40' }, t => go(t, L, 3, 1));
    s.step('Another move to the right spreads the probability on. Cell 5 leads with 0.44, and the robot is really at cell 3.', { hl: ['4'], tok: ['b', 'a', 'T'], watch: { a: 'right' }, trace: 'cell 3: 0.2·0.037 + 0.8·0.403 = 0.33' }, t => go(t, L, 4, 1));
    s.step('It sees a wall, and cell 3 jumps to 0.76. No single observation could have told it that: the last reading alone fits cells 0, 3 and 4 equally. The belief carries everything in the history that matters for the next decision.', { hl: ['5', '6'], tok: ['b', 'o'], watch: { o: 'wall' }, trace: 'cell 3: 0.9·0.329 / 0.388 = 0.76' }, t => go(t, L, 5, 1));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: the MDP of Figure 1.3
  (function mdp() {
    const s = new Scene('#s-mdp', { height: 500 }), M = D.mdp;
    const S = [[110, 120], [510, 120], [310, 400]];
    const ACT = [[[80, 290], [235, 235]], [[310, 70], [560, 280]], [[190, 310], [430, 300]]];    // ACT[s][a]
    // TO[pair] = [next state, probability, bend of the arrow, distance of its label]
    const TO = [[[0, 0.5, -22], [2, 0.5, -26]], [[2, 1, 0, 16]], [[0, 0.7, -14, 16], [1, 0.1, -16, -15], [2, 0.2, 0, 21]], [[1, 0.95, -20], [2, 0.05, 22]], [[0, 0.4, 0], [2, 0.6, -20]], [[0, 0.3, 0, 18], [1, 0.3, 0, 22], [2, 0.4, 20, 21]]];
    const TABLE = [['s0', 'a0', '.5', '0', '.5', '0'], ['s0', 'a1', '0', '0', '1', '0'], ['s1', 'a0', '.7', '.1', '.2', '3.5'], ['s1', 'a1', '0', '.95', '.05', '0'], ['s2', 'a0', '.4', '0', '.6', '0'], ['s2', 'a1', '.3', '.3', '.4', '−0.3']];
    // which (state, action) pairs each step talks about: null means all of them
    const TALK = [null, [2], [2, 5], [1, 5, 2], [1, 2, 5], null];
    const PATH = [[0, 1, 2], [2, 1, 1], [1, 0, 0]];          // s, a, s2 of the trajectory in step 3
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), talk = TALK[k];
      for (let i = 0; i < 6; i++) {
        const st = i >> 1, a = i % 2, [sx, sy] = S[st], [ax, ay] = ACT[st][a], on = !talk || talk.includes(i), alpha = on ? (talk ? 1 : 0.6) : 0.18;
        fade(ctx, alpha, () => {
          link(ctx, sx, sy, ax, ay, { r1: 26, r2: 15, color: talk && on ? K.act : C.GREY_B, width: 2 });
          for (const [to, prob, bend, labelOff] of TO[i]) {
            const onPath = k === 3 && PATH.some(e => e[0] === st && e[1] === a && e[2] === to), show = k !== 3 || onPath;
            fade(ctx, show ? 1 : 0.2, () => link(ctx, ax, ay, S[to][0], S[to][1], { r1: 15, r2: 26, bend, color: K.model, width: onPath ? 3.2 : 1.8,
              label: talk && on && k !== 4 && show ? String(prob) : null, labelOff, labelColor: C.WHITE }));
          }
          node(ctx, ax, ay, `a_{${a}}`, { r: 15, color: K.act, size: 13 });
        });
      }
      S.forEach(([x, y], i) => node(ctx, x, y, `s_{${i}}`, { r: 26, size: 17 }));
      // right-hand table
      panel(ctx, 640, 24, 300, 236, { color: C.GREY_D });
      const col = [664, 700, 752, 797, 842, 902];
      ['', '', 'to s0', 'to s1', 'to s2', 'R(s, a)'].forEach((h, j) => tx(ctx, h, col[j], 46, { size: 13, color: j === 5 ? K.rew : K.model }));
      TABLE.forEach((row, i) => {
        const y = 76 + 30 * i, on = talk && talk.includes(i);
        if (on) panel(ctx, 648, y - 14, 284, 28, { color: K.hi, radius: 5 });
        row.forEach((v, j) => mono(ctx, v, col[j], y, { size: 13.5, color: j === 0 ? K.state : j === 1 ? K.act : j === 5 ? K.rew : C.GREY_A }));
      });
      fade(ctx, W(p, 0), () => { tx(ctx, 'two rewards are not zero:', 790, 292, { size: 14 }); mono(ctx, 's1, a0 → s0 pays +5', 790, 318, { color: K.rew }); mono(ctx, 's2, a1 → s0 pays −1', 790, 342, { color: K.rew }); });
      fade(ctx, W(p, 1), () => { tx(ctx, 'the chances out of (s_{1}, a_{0})', 790, 296, { size: 14 }); mono(ctx, '0.7 + 0.1 + 0.2 = 1', 790, 324, { color: K.model }); });
      fade(ctx, W(p, 2), () => { mono(ctx, 'R(s1, a0) = 0.7 · 5 = 3.5', 790, 300, { color: K.rew }); mono(ctx, 'R(s2, a1) = 0.3 · (−1) = −0.3', 790, 330, { color: K.rew }); });
      fade(ctx, W(p, 3), () => {
        tx(ctx, 'policy: each action with probability 0.5', 790, 290, { size: 13.5, color: K.pol });
        mono(ctx, '(0.5·1)(0.5·0.3)(0.5·0.7)', 790, 320); mono(ctx, `= ${M.traj.p}`, 790, 344, { color: C.WHITE });
        mono(ctx, `return 0 + 0 + 0.81·5 = ${M.traj.G}`, 790, 378, { color: K.rew });
      });
      fade(ctx, G(p, 4), () => {
        S.forEach(([x, y], i) => mono(ctx, `V* = ${M.V[i].toFixed(2)}`, x + (i === 1 ? 46 : 0), y + (i === 2 ? 42 : -42), { size: 14, color: K.val }));
      });
      fade(ctx, W(p, 4), () => { tx(ctx, 'best action in each state', 790, 292, { size: 14 }); mono(ctx, 's0: a1   s1: a0   s2: a1', 790, 320, { color: K.act }); });
      fade(ctx, W(p, 5), () => {
        panel(ctx, 660, 284, 260, 150, { color: C.GREY_D });
        tx(ctx, 'optimal', 780, 308, { size: 14, color: K.val }); tx(ctx, 'random actions', 862, 308, { size: 14, color: C.GREY_A });
        M.V.forEach((v, i) => { mathText(ctx, `s_{${i}}`, 690, 340 + 32 * i, { color: K.state }); mono(ctx, v.toFixed(2), 780, 340 + 32 * i, { size: 15, color: K.val }); mono(ctx, M.uniform[i].toFixed(2), 862, 340 + 32 * i, { size: 15 }); });
      });
    }, { st: 0 });
    s.step('The MDP of Figure 1.3: three states in blue, two actions in orange, and purple arrows for where the world may send you. The table lists every probability. This graph is the whole environment.');
    s.step('Read one pair. In s_{1}, action a_{0} leads to s_{0} with probability 0.7, back to s_{1} with 0.1 and to s_{2} with 0.2. The agent chooses the orange circle, and the world chooses the arrow that leaves it.', t => go(t, L, 1));
    s.step('Rewards sit on transitions. Averaging over the next state gives the reward of a pair, equation (1.20): 3.5 for (s_{1}, a_{0}), and −0.3 for (s_{2}, a_{1}). The other four pairs pay nothing.', t => go(t, L, 2));
    s.step('A trajectory: s_{0}, a_{1}, s_{2}, a_{1}, s_{1}, a_{0}, s_{0}. Its probability multiplies the policy’s choices and the world’s, equation (1.21). With γ = 0.9 it returns 4.05. The value V_{π} averages such returns over every possible trajectory.', t => go(t, L, 3));
    s.step('With the model known, dynamic programming finds the best policy (Section 2.2 of the book). In s_{2} it takes a_{1} and accepts the −0.3, since that is the way to s_{1}, where the reward of 5 is earned.', t => go(t, L, 4));
    s.step(`V* at each state beside the value of acting at random. From s_{0} the best policy is worth ${M.V[0].toFixed(2)} and random actions ${M.uniform[0].toFixed(2)}. We use these exact values below to grade agents that do not know the model.`, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: the canonical models as one graph
  (function models() {
    const s = new Scene('#s-models', { height: 480 });
    const POS = { w: [150, 340], w1: [500, 340], o: [150, 235], o1: [500, 235], z: [150, 130], z1: [500, 130], a: [325, 80], r: [325, 425], g: [500, 80], c: [500, 428] };
    // for each step: node labels, then edges
    const base = { a: 'a_{t}', r: 'r_{t}' };
    const VIEW = [
      { n: { ...base, w: 'w_{t}', w1: 'w_{t+1}', o: 'o_{t}', o1: 'o_{t+1}', z: 'z_{t}', z1: 'z_{t+1}' }, e: ['w-w1', 'a-w1', 'w-o', 'w1-o1', 'o-z', 'o1-z1', 'z-z1', 'a-z1', 'z-a', 'a-r', 'w-r'] },
      { n: { ...base, w: 's_{t}', w1: 's_{t+1}' }, e: ['w-w1', 'a-w1', 'w-a', 'a-r', 'w-r'] },
      { n: { ...base, w: 's_{t}', w1: 's_{t+1}', g: 'g' }, e: ['w-w1', 'a-w1', 'w-a', 'a-r', 'w-r', 'g-a', 'g-r'] },
      { n: { ...base, w: 's_{t}', w1: 's_{t+1}', c: 'c' }, e: ['w-w1', 'a-w1', 'w-a', 'a-r', 'w-r', 'c-w1', 'c-r'] },
      { n: { ...base, w: 's_{t}', w1: 's_{t+1}' }, e: ['w-a', 'a-r', 'w-r'] },
      { n: { ...base }, e: ['a-r'] },
      { n: { ...base, z: 'b_{t}', z1: 'b_{t+1}' }, e: ['z-a', 'a-r', 'z-z1', 'r-z1', 'a-z1'] }];
    const NAME = ['POMDP', 'MDP', 'goal-conditioned MDP', 'contextual MDP', 'contextual bandit', 'multi-armed bandit', 'belief-state MDP of a bandit'];
    const FACT = [['a noisy part o of the world', 'the world and the reward', 'a policy on beliefs or memory'],
      ['the whole state s', 'the state and the reward', 'a policy π(a | s)'],
      ['the state s and the goal g', 'the state and the reward', 'one policy π(a | s, g) for all goals'],
      ['the state s, never c', 'the state and the reward', 'a policy that generalises over c'],
      ['the context s', 'the reward only', 'the reward of each action in s'],
      ['nothing before it acts', 'the reward only', 'the mean reward of each arm'],
      ['its own belief b', 'the reward and the belief', 'when a look is worth its price']];
    const COLOR = { w: K.state, w1: K.state, o: K.state, o1: K.state, z: K.state, z1: K.state, a: K.act, r: K.rew, g: K.rew, c: K.model };
    const CURVE = { 'w-w1': 0, 'z-z1': 0, 'r-z1': -36 };
    const L = F.layer(s, (ctx, p) => {
      const weight = has => VIEW.reduce((sum, v, k) => sum + W(p, k) * (has(v) ? 1 : 0), 0), k = near(p), v = VIEW[k];
      const EDGES = [...new Set(VIEW.flatMap(x => x.e))];
      for (const id of EDGES) fade(ctx, weight(x => x.e.includes(id)), () => {
        const [i, j] = id.split('-'), [x1, y1] = POS[i], [x2, y2] = POS[j];
        const fresh = (k === 2 && i === 'g') || (k === 3 && i === 'c') || (k === 6 && j === 'z1');
        link(ctx, x1, y1, x2, y2, { bend: CURVE[id] || 0, color: fresh ? K.hi : C.GREY_B, width: fresh ? 2.6 : 1.8, r1: 24, r2: 24 });
      });
      fade(ctx, W(p, 4), () => {
        for (const [i, j] of [['w', 'w1'], ['a', 'w1']]) {
          const [x1, y1] = POS[i], [x2, y2] = POS[j], mx = (x1 + x2) / 2 + (i === 'w' ? 60 : 0), my = (y1 + y2) / 2;
          link(ctx, x1, y1, x2, y2, { color: C.GREY_D, dash: [5, 5], r1: 24, r2: 24 });
          seg(ctx, mx - 9, my - 9, mx + 9, my + 9, K.bad, { width: 3 }); seg(ctx, mx - 9, my + 9, mx + 9, my - 9, K.bad, { width: 3 });
        }
      });
      for (const id in POS) fade(ctx, weight(x => x.n[id]), () => {
        const hidden = (k === 0 && (id === 'w' || id === 'w1')) || (k === 3 && id === 'c');
        const label = v.n[id] || VIEW.find(x => x.n[id]).n[id];
        node(ctx, POS[id][0], POS[id][1], label, { r: 24, color: hidden ? K.model : COLOR[id], size: 16 });
        if (hidden) tx(ctx, 'hidden', POS[id][0], POS[id][1] + 37, { size: 13, color: K.model });
      });
      panel(ctx, 600, 70, 340, 330, { color: C.GREY_D });
      tx(ctx, NAME[k], 770, 104, { size: 18, color: C.WHITE, bold: true });
      ['the agent sees', 'its action changes', 'the task calls for'].forEach((h, j) => {
        tx(ctx, h, 622, 156 + 78 * j, { size: 13.5, color: C.GREY_B, align: 'left' });
        tx(ctx, FACT[k][j], 622, 182 + 78 * j, { size: 15, color: [K.state, K.act, K.val][j], align: 'left' });
      });
    }, { st: 0 });
    s.step('Seven problem classes are one picture with parts removed or added. In a **POMDP** the world state w is hidden, the agent sees o, and it keeps its own state z. The action changes both the reward and the next world state.');
    s.step('**MDP.** The observation shows the whole state, so one letter s is enough and the policy may act on s_{t} alone.', t => go(t, L, 1));
    s.step('**Goal-conditioned MDP.** A goal g enters the reward and the policy, for example reward 1 when s = g and 0 otherwise. The dynamics stay the same for every goal. Tasks with different dynamics are multi-task RL.', t => go(t, L, 2));
    s.step('**Contextual MDP.** A parameter c is drawn once per episode, like the level of a procedurally generated game, and shapes both dynamics and rewards. The agent does not see c, so this is again a POMDP, one whose hidden part never changes within the episode.', t => go(t, L, 3));
    s.step('**Contextual bandit.** Contexts arrive on their own, one after another. The two crossed arrows are gone: neither the last state nor the action affects the next context. An advert shown on a page earns a click or not, and the next visitor comes anyway.', t => go(t, L, 4));
    s.step('**Multi-armed bandit.** Take the context away as well. One decision, repeated, with unknown average rewards.', t => go(t, L, 5));
    s.step('**Belief-state MDP.** The world of a bandit never changes, but what the agent knows does. Its belief b is a state that the action and the reward move, and it is fully observed by its owner. Solving this MDP answers when to explore.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 8: beliefs over two arms (Figure 1.4)
  (function betaTree() {
    const s = new Scene('#s-beta', { height: 500 });
    const fact = n => (n < 2 ? 1 : n * fact(n - 1));
    const pdf = (a, b, x) => fact(a + b - 1) / fact(a - 1) / fact(b - 1) * x ** (a - 1) * (1 - x) ** (b - 1);
    const ARM = [C.BLUE, K.act];                             // Figure 1.4 draws arm 1 in blue and arm 2 in orange
    function density(ctx, x, y, a, b, color, lit) {
      const w = 84, h = 52;
      panel(ctx, x, y, w, h, { color: lit ? K.hi : C.GREY_D, radius: 3, width: lit ? 2.4 : 1.2 });
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2.2; ctx.beginPath();
      for (let i = 0; i <= 60; i++) { const q = i / 60, px = x + 3 + q * (w - 6), py = y + h - 3 - pdf(a, b, q) / 2.1 * (h - 8); if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); }
      ctx.stroke(); ctx.restore();
      mono(ctx, `Beta(${a},${b})`, x + w / 2, y + h + 13, { size: 13, color });
    }
    const pair = (ctx, cx, y, one, two, lit) => { density(ctx, cx - 92, y, one[0], one[1], ARM[0], lit === 1); density(ctx, cx + 8, y, two[0], two[1], ARM[1], lit === 2); };
    const LEAF = [[120, [2, 1], [2, 2], 1, 'success, 1/2', 'arm 1 again: 2/3'], [355, [1, 2], [2, 2], 1, 'failure, 1/2', 'switch to arm 2: 1/2'],
      [605, [1, 1], [3, 2], 2, 'success, 1/2', 'arm 2 again: 3/5'], [840, [1, 1], [2, 3], 2, 'failure, 1/2', 'switch to arm 1: 1/2']];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      pair(ctx, 480, 28, [1, 1], [2, 2]);
      tx(ctx, 'both means are 1/2', 480, 120, { size: 14 });
      fade(ctx, 1 - G(p, 1), () => [[1, 1], [2, 2]].forEach(([a, b], i) => {      // the same two curves, large
        const P = F.axes({ x: 150 + 380 * i, y: 180, w: 290, h: 220, xr: [0, 1], yr: [0, 2], xt: [0, 0.5, 1], yt: [0, 1, 2], fx: String, xlab: `success rate of arm ${i + 1}`, ylab: i ? null : 'density' });
        P.draw(ctx);
        F.polyline(ctx, P, Array.from({ length: 61 }, (_, j) => [j / 60, pdf(a, b, j / 60)]), ARM[i], { width: 3 });
        seg(ctx, P.X(0.5), P.Y(0), P.X(0.5), P.Y(pdf(a, b, 0.5)), C.WHITE, { width: 1.6, dash: [5, 4] });
      }));
      [[1, 237, 0], [3, 722, 1]].forEach(([step, x, arm]) => fade(ctx, G(p, step), () => {
        const dimmed = k === 3 && arm === 0 ? 0.35 : 1;
        fade(ctx, dimmed, () => {
          seg(ctx, 480 + (arm ? 110 : -110), 70, x, 148, ARM[arm], { width: 2.4 });
          tx(ctx, `pull arm ${arm + 1}`, x + (arm ? 62 : -62), 138, { size: 15, color: ARM[arm] });
        });
      }));
      LEAF.forEach(([cx, one, two, arm, luck], i) => {
        const step = i < 2 ? 1 : 3, x = i < 2 ? 237 : 722;
        fade(ctx, G(p, step) * (k === 3 && i < 2 ? 0.35 : 1), () => {
          seg(ctx, x, 148, cx, 206, C.GREY_C, { width: 1.8 });
          tx(ctx, luck, cx + (i % 2 ? 46 : -46), 186, { size: 13.5 });
          pair(ctx, cx, 214, one, two, k === step ? arm : 0);
        });
      });
      LEAF.forEach(([cx, , , , , next], i) => fade(ctx, G(p, i < 2 ? 2 : 3) * (k === 3 && i < 2 ? 0.35 : 1), () => {
        panel(ctx, cx - 92, 312, 184, 36, { color: K.act, fill: K.act, fillAlpha: 0.1, radius: 18 });
        tx(ctx, next, cx, 330, { size: 14, color: C.WHITE });
      }));
      fade(ctx, G(p, 2) * (k === 3 ? 0.35 : 1), () => mono(ctx, '1/2 + 1/2·2/3 + 1/2·1/2 = 13/12', 237, 386, { size: 14.5, color: K.val }));
      fade(ctx, G(p, 3), () => mono(ctx, '1/2 + 1/2·3/5 + 1/2·1/2 = 21/20', 722, 386, { size: 14.5, color: K.val }));
      fade(ctx, G(p, 4), () => {
        const x0 = 237, unit = 420;
        [['arm 1 first', 13 / 12, ARM[0]], ['arm 2 first', 21 / 20, ARM[1]]].forEach(([lab, v, c], i) => {
          const y = 424 + 34 * i;
          tx(ctx, lab, x0 - 12, y, { size: 14, align: 'right', color: c });
          fade(ctx, 0.75, () => { ctx.fillStyle = c; ctx.fillRect(x0, y - 10, v * unit, 20); });
          mono(ctx, v.toFixed(4), x0 + v * unit + 12, y, { size: 14, align: 'left' });
        });
        seg(ctx, x0, 408, x0, 474, C.GREY_C);
      });
    }, { st: 0 });
    s.step('The state of a belief-state MDP is a pair of curves (Figure 1.4, whose blue and orange for the two arms we keep). For arm 1 every success rate is equally likely. For arm 2 rates near 1/2 are more likely. Both arms have mean 1/2, so for a single pull they are equally good. We have two pulls.');
    s.step('Pull arm 1. A success turns Beta(1,1) into Beta(2,1), and a failure turns it into Beta(1,2). Bayes’ rule does nothing here except add 1 to one of two counts. The curve of arm 2 stays as it was.', t => go(t, L, 1));
    s.step('The second pull uses what the first one taught. After a success arm 1 has mean 2/3, so stay. After a failure it has mean 1/3, so switch to arm 2 with its 1/2. Expected successes over the two pulls: 13/12.', t => go(t, L, 2));
    s.step('Pull arm 2 first. Its belief started narrower, so one result moves the mean only to 3/5 or 2/5. The same rule, stay after a success and switch after a failure, gives 21/20.', t => go(t, L, 3));
    s.step('Same mean today, and still arm 1 is the better first pull, 1.0833 against 1.0500. The less certain arm teaches more, and with a pull left the lesson can be used. An agent that plans over beliefs explores without being told to.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: one unknown function, four ways to ask
  (function query() {
    const s = new Scene('#s-query', { height: 500 }), Q = D.query;
    const P = F.axes({ x: 76, y: 50, w: 830, h: 330, xr: [0, 1], yr: [-1, 1.2], xt: [0, 0.2, 0.4, 0.6, 0.8, 1], yt: [-1, -0.5, 0, 0.5, 1], fy: v => v.toFixed(1), fx: v => v.toFixed(1), xlab: 'the action: where to query, w', ylab: 'R(w)' });
    const zip = ys => Q.grid.map((x, i) => [x, ys[i]]);
    function belief(ctx, mean, sd) {
      const cut = v => F.clamp(v, -1, 1.2);
      ctx.save(); ctx.beginPath();
      Q.grid.forEach((x, i) => ctx.lineTo(P.X(x), P.Y(cut(mean[i] + 2 * sd[i]))));
      for (let i = Q.grid.length - 1; i >= 0; i--) ctx.lineTo(P.X(Q.grid[i]), P.Y(cut(mean[i] - 2 * sd[i])));
      ctx.closePath(); ctx.globalAlpha *= 0.2; ctx.fillStyle = K.state; ctx.fill(); ctx.restore();
      F.polyline(ctx, P, zip(mean), K.state, { width: 2.4 });
    }
    const asked = (ctx, xs, ys, color, r = 5.5) => xs.forEach((x, i) => dot(ctx, P.X(x), P.Y(ys[i]), color, r));
    const valueAt = x => Q.f[Math.round(x * 200)];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      P.draw(ctx);
      fade(ctx, only(p, [0, 1, 2, 4]), () => belief(ctx, Q.mean, Q.sd));
      fade(ctx, W(p, 3), () => belief(ctx, Q.boMean, Q.boSd));
      fade(ctx, W(p, 5), () => belief(ctx, Q.alMean, Q.alSd));
      F.polyline(ctx, P, zip(Q.f), C.WHITE, { width: 1.8, dash: [6, 5] });
      fade(ctx, k === 6 ? 1 - W(p, 6) : 1, () => asked(ctx, Q.x, Q.y, K.rew));
      fade(ctx, W(p, 1), () => {
        Q.arms.forEach((x, i) => {
          const y = Q.armMean[i], best = i === 1;
          seg(ctx, P.X(x), P.Y(-1), P.X(x), P.Y(y), best ? K.hi : K.act, { width: best ? 3 : 1.8, dash: [3, 4] });
          dot(ctx, P.X(x), P.Y(y), best ? K.hi : K.act, 6, { hollow: true });
        });
        tx(ctx, 'chosen arm: 0.3', P.X(0.3), P.Y(0.253) - 62, { size: 14, color: K.hi });
        seg(ctx, P.X(0.7), P.Y(0.779), P.X(0.7) + 40, P.Y(0.96), K.adv, { width: 1.6 });
        tx(ctx, 'best arm: 0.7, simple regret 0.526', P.X(0.7) + 44, P.Y(1.03), { size: 14, color: K.adv });
      });
      const next = (x, label, color, side) => {
        seg(ctx, P.X(x), P.Y(-1), P.X(x), P.Y(1.02), color, { width: 2.4, dash: [6, 4] });
        tx(ctx, label, P.X(x) + (side < 0 ? -10 : 10), P.Y(1.1), { size: 14, color, align: side < 0 ? 'right' : 'left' });
      };
      fade(ctx, W(p, 2), () => next(Q.bo, `next query: w = ${Q.bo}`, K.act, 1));
      fade(ctx, W(p, 3), () => { asked(ctx, Q.boNext, Q.boNextY, K.act); tx(ctx, 'best value found: 0.800', P.X(0.72), P.Y(1.08), { size: 14, color: K.act }); });
      fade(ctx, W(p, 4), () => next(Q.al, `next query: w = ${Q.al}`, K.act, -1));
      fade(ctx, W(p, 5), () => { asked(ctx, Q.alNext, Q.alNextY, K.act); tx(ctx, `rms error of the belief: ${Q.alErr}, against ${Q.boErr} for BayesOpt`, P.X(0.5), P.Y(1.08), { size: 14, color: K.act }); });
      fade(ctx, W(p, 6), () => {
        const x0 = Q.path[0], y0 = Q.pathY[0], d = 0.045;
        seg(ctx, P.X(x0 - d), P.Y(y0 - d * Q.grad), P.X(x0 + d), P.Y(y0 + d * Q.grad), K.hi, { width: 2.4 });
        tx(ctx, `slope ${minus(Q.grad.toFixed(1))}`, P.X(x0) + 18, P.Y(y0) - 8, { size: 14, color: K.hi, align: 'left' });
        asked(ctx, Q.path, Q.pathY, K.act);
        tx(ctx, `stops at w = ${Q.path.at(-1).toFixed(2)}, value 0.450`, P.X(0.2), P.Y(0.62), { size: 14, color: K.act });
      });
      const items = [{ label: 'the function, unknown to the agent', color: C.WHITE, dash: [5, 4] }];
      if (k !== 6) items.push({ label: 'belief: mean and two standard deviations', color: K.state });
      items.push({ label: k === 6 ? 'iterates of gradient ascent' : 'queries so far', color: k === 6 ? K.act : K.rew, swatch: true });
      if (k === 3 || k === 5) items.push({ label: 'six more queries', color: K.act, swatch: true });
      F.legend(ctx, 90, 452, items);
    }, { st: 0 });
    s.step('Optimising a function that can only be sampled is a bandit with very many arms. Four queries have been made. The agent’s state is a belief over whole functions, here a Gaussian process: narrow at the queries, wide between them.');
    s.step('**Best-arm identification.** Allow only five arms and stop here. The terminal policy names the arm with the highest posterior mean, w = 0.3. Only that final choice is scored. The best arm was 0.7, so this belief costs 0.779 − 0.253 = 0.526.', t => go(t, L, 1));
    s.step('**Bayesian optimisation.** Any w is allowed and queries may continue. Expected improvement favours places that look good or are uncertain, and its first choice is w = 0.46. That one turns out poor. The belief cannot know this before asking.', t => go(t, L, 2));
    s.step('After six more queries it has found the peak at 0.72 and sampled around it. Its belief stays rough elsewhere, and that is fine: only the maximum counts.', t => go(t, L, 3));
    s.step('**Active learning.** Start again from the first belief with another aim: know the whole function. The next query goes where the belief is widest, w = 0.775.', t => go(t, L, 4));
    s.step('Its six queries spread out and the whole curve is known well, with an rms error of 0.014 against 0.056. The best value it has seen is 0.753, below the 0.800 that BayesOpt found. Each strategy wins by its own measure.', t => go(t, L, 5));
    s.step('**Gradient ascent.** Each query now also returns the slope, and the policy is the step size: w moves by 0.02 times the slope. It needs no belief about the rest of the function. Starting from 0.3 it stops on the nearer, lower peak.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 10: one transition, three learners
  (function families() {
    const s = new Scene('#s-families', { height: 490 });
    const PX = [20, 330, 640], W0 = 300, HEAD = [['value-based', K.val], ['policy-based', K.pol], ['model-based', K.model]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      const lit = i => (k === 0 || k === 4 || (k === 5 && i < 2) || k === i + 1 ? 1 : 0.32);
      node(ctx, 330, 52, 's_{1}', { r: 23 }); node(ctx, 455, 52, 'a_{0}', { r: 17, color: K.act, size: 14 }); node(ctx, 630, 52, 's_{0}', { r: 23 });
      link(ctx, 330, 52, 455, 52, { r1: 23, r2: 17, color: K.act }); link(ctx, 455, 52, 630, 52, { r1: 17, r2: 23, color: K.model });
      mono(ctx, 'r = +5', 540, 34, { color: K.rew, size: 15 });
      tx(ctx, 'one transition', 200, 52, { size: 14 });
      HEAD.forEach(([name, color], i) => fade(ctx, lit(i), () => {
        panel(ctx, PX[i], 100, W0, 275, { color, fill: color, fillAlpha: 0.05 });
        tx(ctx, name, PX[i] + W0 / 2, 124, { size: 16, color, bold: true });
      }));
      fade(ctx, lit(0), () => {
        const x = PX[0] + W0 / 2;
        tx(ctx, 'stores Q(s, a)', x, 152, { size: 14 });
        mono(ctx, `Q(s1, a0) = ${p.st < 0.5 ? '1.0' : '3.9'}`, x, 186, { size: 17, color: K.val });
        fade(ctx, G(p, 1), () => { mono(ctx, 'target  5 + 0.9 · 2 = 6.8', x, 228, { size: 14, color: K.rew }); mono(ctx, 'error   6.8 − 1 = 5.8', x, 254, { size: 14, color: K.adv }); mono(ctx, '1 + 0.5 · 5.8 = 3.9', x, 280, { size: 14, color: K.val }); });
      });
      fade(ctx, lit(1), () => {
        const x = PX[1] + W0 / 2;
        tx(ctx, 'stores π(a | s) through θ', x, 152, { size: 14 });
        mono(ctx, `π(a0 | s1) = ${p.st < 1.5 ? '0.50' : '0.65'}`, x, 186, { size: 17, color: K.pol });
        fade(ctx, G(p, 2), () => { mono(ctx, 'G = 6, once the episode ends', x, 228, { size: 14, color: K.rew }); mono(ctx, 'θ up by 0.1 · 6 · 0.5 = 0.3', x, 254, { size: 14, color: K.pol }); mono(ctx, 'other action down by 0.3', x, 280, { size: 14, color: K.pol }); });
      });
      fade(ctx, lit(2), () => {
        const x = PX[2] + W0 / 2;
        tx(ctx, 'stores p(s′ | s, a) and R', x, 152, { size: 14 });
        mono(ctx, `p(s0 | s1, a0) = ${p.st < 2.5 ? '6/9' : '7/10'}`, x, 186, { size: 17, color: K.model });
        fade(ctx, G(p, 3), () => { mono(ctx, 'counts 6, 1, 2 → 7, 1, 2', x, 228, { size: 14, color: K.model }); tx(ctx, 'no better action yet:', x, 254, { size: 14 }); tx(ctx, 'plan in the learned model', x, 278, { size: 14 }); });
      });
      fade(ctx, W(p, 4), () => {
        [['off-policy: any data will do', K.off, 0], ['on-policy: its own data only', K.pol, 1], ['off-policy: any data will do', K.off, 2]].forEach(([w, c, i]) => {
          panel(ctx, PX[i] + 24, 318, W0 - 48, 36, { color: c, fill: c, fillAlpha: 0.12, radius: 18 }); tx(ctx, w, PX[i] + W0 / 2, 336, { size: 14, color: C.WHITE });
        });
        panel(ctx, 260, 412, 440, 42, { color: K.off, dash: [6, 4] });
        tx(ctx, 'old transitions, from another policy or a person', 480, 433, { size: 14, color: K.off });
        vec(ctx, 300, 410, 190, 380, K.off); vec(ctx, 660, 410, 770, 380, K.off);
        vec(ctx, 480, 410, 480, 381, C.GREY_D); seg(ctx, 470, 386, 490, 404, K.bad, { width: 3 }); seg(ctx, 470, 404, 490, 386, K.bad, { width: 3 });
      });
      fade(ctx, W(p, 5), () => {
        panel(ctx, 120, 400, 410, 60, { color: K.adv, fill: K.adv, fillAlpha: 0.08 });
        tx(ctx, 'actor-critic: the actor steps along the critic’s', 325, 420, { size: 14, color: C.WHITE }); tx(ctx, 'TD error 5.8 in place of the return 6', 325, 441, { size: 14, color: C.WHITE });
        vec(ctx, 170, 378, 210, 398, K.val); vec(ctx, 480, 398, 480, 379, K.pol);
      });
    }, { st: 0 });
    s.step('What does an agent learn from one transition? It was in s_{1}, took a_{0}, received +5 and landed in s_{0}. Three agents see it. They differ in what they store. The starting numbers in the panels are chosen by hand for this scene.');
    s.step('**Value-based**, here Q-learning. The new estimate of (s_{1}, a_{0}) is the reward plus γ = 0.9 times the best value at s_{0}, taken as 2. The table moves half way to it, from 1.0 to 3.9. The policy is implied: take the action with the largest Q.', t => go(t, L, 1));
    s.step('**Policy-based**, here REINFORCE. It waits for the return of the episode, say G = 6, and makes the action it took more likely in proportion. The probability of a_{0} goes from 0.50 to 0.65. No max over actions is needed, so continuous actions pose no problem.', t => go(t, L, 2));
    s.step('**Model-based.** It adds one to a count. Its estimate of p(s_{0} | s_{1}, a_{0}) goes from 6/9 to 7/10, near the true 0.7. The behaviour improves only when it plans with the learned model.', t => go(t, L, 3));
    s.step('The other question of Table 1.1 is whose data may be used. The Q-learning target and the counts do not depend on who chose the action, so old data can be replayed. The REINFORCE estimate assumes that π itself chose the actions.', t => go(t, L, 4));
    s.step('**Actor-critic** methods join the first two. A learned value replaces the noisy return: if the critic’s V(s_{1}) = 1 and V(s_{0}) = 2, the actor is told 5 + 0.9 · 2 − 1 = 5.8, how much better things went than expected.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: memory in a T-maze
  (function memory() {
    const s = new Scene('#s-memory', { height: 470 }), T = D.tmaze;
    const X = i => 90 + 92 * i, cell = 78, WINDOW = [0, 1, 3, 5, 0];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), n = WINDOW[k];
      [['up', 150], ['down', 345]].forEach(([cue, y]) => {
        for (let i = 0; i <= T.L; i++) {
          const seen = n && i > T.L - n;
          panel(ctx, X(i) - cell / 2, y - 26, cell, 52, { color: seen ? K.hi : C.GREY_C, width: seen ? 2.8 : 1.3, fill: seen ? K.hi : null, fillAlpha: 0.1, radius: 4 });
          mono(ctx, i === 0 ? `cue: ${cue}` : i === T.L ? 'junction' : 'corridor', X(i), y, { size: 13, color: i === 0 ? K.rew : C.GREY_A });
        }
        const jx = X(T.L) + cell / 2 + 6, up = cue === 'up';
        [[-1, up], [1, !up]].forEach(([d, good]) => {
          vec(ctx, jx, y + d * 8, jx + 40, y + d * 40, good ? K.rew : C.GREY_C, { width: good ? 3 : 1.8 });
          mono(ctx, good ? '+1' : '0', jx + 58, y + d * 46, { size: 15, color: good ? K.rew : C.GREY_C });
        });
        fade(ctx, W(p, 4), () => {
          for (let i = 0; i <= T.L; i++) { node(ctx, X(i), y + 52, cue === 'up' ? '↑' : '↓', { r: 14, size: 15, font: 'sans' }); if (i < T.L) vec(ctx, X(i) + 17, y + 52, X(i + 1) - 17, y + 52, K.state, { width: 1.8 }); }
        });
      });
      tx(ctx, k === 4 ? 'the agent state carries one bit' : n ? n === 1 ? 'the agent sees only the last observation' : `the agent sees the last ${n} observations` : 'the cue is shown only in the first cell', 274, 54, { size: 15, color: k === 4 ? K.state : n ? K.hi : C.GREY_A });
      if (n && n < 5) tx(ctx, 'the two highlighted views are identical', 366, 247, { size: 14, color: K.bad });
      if (n === 5) tx(ctx, 'the two highlighted views differ', 274, 247, { size: 14, color: K.rew });
      panel(ctx, 620, 60, 320, 345, { color: C.GREY_D });
      tx(ctx, 'best success rate with a window of k', 780, 84, { size: 14 });
      const B = F.bars(ctx, { x: 640, y: 130, w: 280, h: 210, vals: T.rates, colors: T.rates.map((_, i) => (i + 1 === n ? K.hi : K.pol)), range: [0, 1], fmt: v => v.toFixed(1), labels: ['1', '2', '3', '4', '5', '6'], labelFont: 'mono' });
      tx(ctx, 'k, the number of observations kept', 780, 382, { size: 13.5 });
      fade(ctx, W(p, 4), () => tx(ctx, 'with one bit of state: 1.0', 780, 432, { size: 15, color: K.state }));
      return B;
    }, { st: 0 });
    s.step('A T-shaped maze (our example of partial observability). A cue in the first cell says which way pays. Four steps later the agent stands at the junction and must turn. The junction itself looks the same in both cases.');
    s.step('A policy a_{t} = π(o_{t}) sees one observation, “junction”, whatever the cue was. It must act alike in two worlds that need opposite actions, so it is right half of the time. No amount of training changes that.', t => go(t, L, 1));
    s.step('Stacking the last 3 observations does not help either. By the time of the choice the cue has left the window. Success stays at 0.5 for every window of up to 4.', t => go(t, L, 2));
    s.step('With 5 observations the cue is inside the window, the two histories differ, and success jumps to 1. The window has to be at least as long as the dependence, and usually nobody knows that length.', t => go(t, L, 3));
    s.step('A stateful policy, such as an RNN, needs one bit: on seeing the cue, set z, then copy it forward. That works for a corridor of any length. The belief state does the same thing exactly, with a probability in place of the bit when the cue is noisy.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 12: epsilon-greedy against Boltzmann (Table 1.2)
  (function explore() {
    const s = new Scene('#s-explore', { height: 460 }), ROWS = D.explore;
    const P = F.axes({ x: 80, y: 60, w: 520, h: 310, xr: [-9, 9], yr: [0, 1], xt: [-8, -4, 0, 4, 8], yt: [0, 0.25, 0.5, 0.75, 1], fy: v => v.toFixed(2), xlab: 'estimated advantage of action 1: R̂(s, a_{1}) − R̂(s, a_{2})', ylab: 'probability of action 1', ylabDx: 60 });
    const soft = tau => Array.from({ length: 181 }, (_, i) => { const x = -9 + i / 10; return [x, 1 / (1 + Math.exp(-x / tau))]; });
    const gap = row => row[0] - row[1];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      P.draw(ctx);
      fade(ctx, k >= 2 && k < 4 ? 0.45 : 1, () => {
        seg(ctx, P.X(-9), P.Y(0.05), P.X(0), P.Y(0.05), K.act, { width: 2.6 }); seg(ctx, P.X(0), P.Y(0.95), P.X(9), P.Y(0.95), K.act, { width: 2.6 });
        seg(ctx, P.X(0), P.Y(0.05), P.X(0), P.Y(0.95), K.act, { width: 1.4, dash: [4, 4] });
        ROWS.forEach((row, i) => dot(ctx, P.X(gap(row)), P.Y(row[2]), k === 1 && (i === 2 || i === 3) ? K.hi : K.act, k === 1 && (i === 2 || i === 3) ? 7 : 4.5));
      });
      fade(ctx, G(p, 2), () => {
        F.polyline(ctx, P, soft(1), K.pol, { width: 2.6 });
        ROWS.forEach((row, i) => dot(ctx, P.X(gap(row)), P.Y(row[3]), k === 2 && (i === 2 || i === 3) ? K.hi : K.pol, k === 2 && (i === 2 || i === 3) ? 6 : 4.5));
      });
      fade(ctx, W(p, 3), () => { F.polyline(ctx, P, soft(0.25), K.off, { width: 2.2 }); F.polyline(ctx, P, soft(4), K.model, { width: 2.2 }); });
      const items = [{ label: 'ϵ-greedy, ϵ = 0.1', color: K.act }];
      if (k >= 2) items.push({ label: 'Boltzmann, τ = 1', color: K.pol });
      if (k === 3) items.push({ label: 'τ = 0.25', color: K.off }, { label: 'τ = 4', color: K.model });
      F.legend(ctx, 84, 32, items);
      panel(ctx, 640, 60, 300, 310, { color: C.GREY_D });
      if (k !== 4) {
        tx(ctx, 'Table 1.2, recomputed', 790, 84, { size: 14, bold: true });
        const col = [672, 722, 796, 890];
        [['R̂_{1}', C.GREY_B], ['R̂_{2}', C.GREY_B], ['ϵ-greedy', K.act], ['Boltzmann', K.pol]].forEach(([h, c], j) => tx(ctx, h, col[j], 114, { size: 13.5, color: c }));
        ROWS.forEach((row, i) => {
          const y = 144 + 32 * i;
          if ((k === 1 || k === 2) && (i === 2 || i === 3)) panel(ctx, 650, y - 14, 280, 28, { color: K.hi, radius: 5 });
          [row[0].toFixed(2), row[1].toFixed(2), row[2].toFixed(2)].forEach((v, j) => mono(ctx, v, col[j], y, { color: j === 2 ? K.act : C.GREY_A }));
          fade(ctx, G(p, 2), () => mono(ctx, row[3].toFixed(2), col[3], y, { color: K.pol }));
        });
        tx(ctx, 'probability of action 1', 790, 346, { size: 13, color: C.GREY_B });
      } else {
        tx(ctx, 'two states with equal estimates', 790, 84, { size: 14, bold: true });
        [['times tried', '2', '2,000'], ['ϵ-greedy', '0.95', '0.95'], ['Boltzmann', '0.52', '0.52'], ['bonus 1/√n', '0.707', '0.022']].forEach((row, i) => {
          const y = 136 + 50 * i, c = [C.GREY_A, K.act, K.pol, K.hi][i];
          tx(ctx, row[0], 656, y, { size: 14, align: 'left', color: c }); mono(ctx, row[1], 792, y, { size: 14, color: c }); mono(ctx, row[2], 884, y, { size: 14, color: c });
        });
      }
    }, { st: 0 });
    s.step('Six states with two actions each, from Table 1.2. ϵ-greedy with ϵ = 0.1 gives the better-looking action probability 0.95 and the other 0.05. It asks which estimate is larger and never by how much.');
    s.step('Look at the two middle rows. The estimates change from 4.90 against 5.10 to 5.05 against 4.95, a small amount, and the probability of action 1 jumps from 0.05 to 0.95.', t => go(t, L, 1));
    s.step('Boltzmann exploration weighs each action by exp(R̂/τ). For the same two rows the probability moves from 0.45 to 0.52. Close estimates get close probabilities, and clearly bad actions are nearly never tried.', t => go(t, L, 2));
    s.step('The temperature τ sets what counts as close. At τ = 0.25 the curve is almost greedy, and at τ = 4 it is nearly flat. The unit of τ is the unit of reward, so rescaling the rewards by 10 changes the behaviour unless τ is rescaled too.', t => go(t, L, 3));
    s.step('Neither rule knows how often an action was tried. Take the estimates 5.05 and 4.95, once from 2 trials and once from 2,000: both rules act the same. An exploration bonus that shrinks with the count, for instance 1/√n added to the reward, tells the two apart.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 13: dithering
  (function dither() {
    const s = new Scene('#s-dither', { height: 440 }), Z = D.dither;
    const P = F.axes({ x: 80, y: 40, w: 560, h: 320, xr: [0, Z.T], yr: [0, Z.N], xt: [0, 50, 100, 150, 200], yt: [0, 5, 10, 15, 20], xlab: 'time step', ylab: 'cell in the corridor' });
    const pts = path => path.map((v, t) => [t, v]), hitAt = Z.pathRepeat.indexOf(Z.N);
    const L = F.layer(s, (ctx, p) => {
      P.draw(ctx);
      seg(ctx, P.X(0), P.Y(Z.N), P.X(Z.T), P.Y(Z.N), K.rew, { width: 2, dash: [6, 4] });
      tx(ctx, 'the only reward is here', P.X(150), P.Y(Z.N) - 14, { size: 14, color: K.rew });
      F.polyline(ctx, P, pts(Z.pathSingle), K.act, { width: 2 });
      fade(ctx, G(p, 1), () => { F.polyline(ctx, P, pts(Z.pathRepeat).slice(0, hitAt + 1), K.pol, { width: 2.6 }); dot(ctx, P.X(hitAt), P.Y(Z.N), K.pol, 6); });
      const items = [{ label: 'new random action every step', color: K.act }];
      if (p.st > 0.5) items.push({ label: 'random action, repeated n times', color: K.pol });
      F.legend(ctx, 92, 415, items);
      panel(ctx, 690, 40, 250, 320, { color: C.GREY_D });
      tx(ctx, 'share of runs that reach', 815, 62, { size: 14 }); tx(ctx, 'the end within 200 steps', 815, 82, { size: 14 });
      if (p.st < 1.5) tx(ctx, 'one run each so far', 815, 210, { size: 14, color: C.GREY_C });
      fade(ctx, G(p, 2), () => F.bars(ctx, { x: 710, y: 124, w: 210, h: 190, vals: [Z.single, Z.repeat], colors: [K.act, K.pol], range: [0, 1], fmt: v => v.toFixed(3), labels: ['single', 'repeated'], labelFont: 'sans' }));
    }, { st: 0 });
    s.step(`A corridor of ${Z.N} steps with a reward only at the far end. Until it has been there once, all estimates are zero and ϵ-greedy has nothing to be greedy about: it draws a fresh random action every step. This run never gets past cell ${Math.max(...Z.pathSingle)} in 200 steps. It dithers.`);
    s.step(`The ϵz-greedy idea: when exploring, draw an action and keep it for n steps, with n drawn from a heavy-tailed distribution (here probability proportional to 1/n²). Like most runs of its kind this one arrives, though early, at step ${hitAt}: ${(100 * Z.early).toFixed(0)} percent are in by then, and the median run needs ${Z.median} steps. Each curve is the first simulated run with the more common outcome of its method.`, t => go(t, L, 1));
    s.step(`Over ${Z.runs.toLocaleString('en-US')} simulated runs of each kind, ${(100 * Z.single).toFixed(0)} percent of the single-step runs arrive within 200 steps and ${(100 * Z.repeat).toFixed(0)} percent of the repeated ones. Repetition suits a corridor, where one direction has to be kept up. A maze with turns would favour it less.`, t => go(t, L, 2));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 14: reward shaping
  (function shaping() {
    const s = new Scene('#s-shaping', { height: 480 }), H = D.shape;
    const X = i => 180 + 150 * i, y0 = 150;
    const ROW = [H.plain, H.bonus, H.pot, H.pot, null], ACT = [['R', 'R', 'R', 'R'], ['R', 'LR', 'L', 'R'], ['R', 'R', 'R', 'R'], ['R', 'R', 'R', 'R']];   // LR: both moves are equally good
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, 1 - G(p, 4), () => {
        for (let i = 0; i < 5; i++) {
          node(ctx, X(i), y0, String(i), { r: 27, size: 17, color: i === 4 ? K.rew : K.state });
          if (i < 4) {
            const best = ACT[Math.min(k, 3)], right = best[i].includes('R'), left = i < 3 && best[i + 1].includes('L');
            link(ctx, X(i), y0, X(i + 1), y0, { r1: 27, r2: 27, bend: 16, color: right ? K.act : C.GREY_D, width: right ? 3 : 1.6 });
            if (i < 3) link(ctx, X(i + 1), y0, X(i), y0, { r1: 27, r2: 27, bend: 16, color: left ? K.act : C.GREY_D, width: left ? 3 : 1.6 });
          }
        }
        tx(ctx, 'ball', X(1), y0 + 44, { size: 14 }); tx(ctx, 'goal', X(4), y0 + 44, { size: 14, color: K.rew });
        mono(ctx, '+10', (X(3) + X(4)) / 2, y0 - 38, { size: 15, color: K.rew });
        tx(ctx, 'orange: the best action in each cell', 480, 36, { size: 14, color: K.act });
        fade(ctx, W(p, 1), () => { mono(ctx, '+2', (X(0) + X(1)) / 2, y0 - 38, { size: 16, color: K.bad }); mono(ctx, '+2', (X(1) + X(2)) / 2, y0 + 38, { size: 16, color: K.bad }); });
        fade(ctx, only(p, [2, 3]), () => { mono(ctx, '+1.8', (X(0) + X(1)) / 2, y0 - 38, { size: 15, color: K.off }); mono(ctx, '−2', (X(0) + X(1)) / 2, y0 + 38, { size: 15, color: K.off }); mono(ctx, '−2', (X(1) + X(2)) / 2, y0 - 38, { size: 15, color: K.off }); mono(ctx, '+1.8', (X(1) + X(2)) / 2, y0 + 38, { size: 15, color: K.off }); });
        tx(ctx, k === 0 ? 'V*' : 'V* with shaping', 14, 248, { size: 14, color: K.val, align: 'left' });
        for (let i = 0; i < 4; i++) mono(ctx, ROW[Math.min(k, 3)][i].toFixed(2), X(i), 248, { size: 17, color: K.val });
      });
      fade(ctx, W(p, 1), () => { mono(ctx, 'touch the ball for ever: 2 + 0.81·2 + 0.81²·2 + ... = 10.53', 480, 320, { size: 15, color: K.bad }); mono(ctx, 'touch it once, then score: 2 + 7.29 = 9.29', 480, 352, { size: 15 }); });
      fade(ctx, W(p, 2), () => { mono(ctx, 'Φ = 2 at the ball, 0 elsewhere      F = 0.9·Φ(s′) − Φ(s)', 480, 310, { size: 15, color: K.off }); mono(ctx, 'one lap 0 → 1 → 0:   +1.8 + 0.9·(−2) = 0', 480, 345, { size: 15 }); });
      fade(ctx, W(p, 3), () => {
        ['+ Φ(s)', 'sum'].forEach((h, j) => tx(ctx, h, 14, 292 + 44 * j, { size: 14, align: 'left', color: [K.off, K.val][j] }));
        for (let i = 0; i < 4; i++) { mono(ctx, H.phi[i].toFixed(2), X(i), 292, { size: 17, color: K.off }); mono(ctx, (H.pot[i] + H.phi[i]).toFixed(2), X(i), 336, { size: 17, color: K.val }); }
        tx(ctx, 'the last row is the V* of the unshaped problem', 480, 390, { size: 15 });
      });
      fade(ctx, G(p, 4), () => {
        const N = D.shapeRandom;
        tx(ctx, 'random MDPs, out of 2,000, whose optimal actions survive the extra reward', 480, 50, { size: 15 });
        F.bars(ctx, { x: 230, y: 100, w: 500, h: 280, vals: [N.potential, N.free], colors: [K.off, K.bad], range: [0, 2000], fmt: v => v.toLocaleString('en-US'), labels: ['potential: γΦ(s′) − Φ(s)', 'arbitrary bonus on s → s′'], labelFont: 'sans' });
      });
    }, { st: 0 });
    s.step('Five cells in a row, γ = 0.9, and a reward of 10 for reaching the goal. The reward is sparse: a beginner sees zeros. There is a ball in cell 1. The best policy goes right everywhere, and the start is worth 0.9³ · 10 = 7.29.');
    s.step('Someone adds +2 for every arrival at the ball, to help. Now going back and forth pays 10.53 from the start, more than touching the ball once and scoring. The best play from cell 0 never scores, like a soccer player who keeps tapping the ball. In cell 1 both moves are equally good, since either neighbour leads straight back to the ball.', t => go(t, L, 1));
    s.step('Pay for a potential difference instead. Arriving at the ball earns 0.9 · 2 = 1.8, and leaving it costs 2. A lap between cells 0 and 1 now sums to zero, so there is nothing to farm.', t => go(t, L, 2));
    s.step('Along any path the extra terms cancel in pairs, leaving −Φ(s) from the first state. Every action in s is shifted by that same amount, so the best action stays the best. Add Φ back and the original values appear.', t => go(t, L, 3));
    s.step(`A test on 2,000 random MDPs with 5 states and 3 actions. With a random potential the optimal actions were unchanged in all ${D.shapeRandom.potential.toLocaleString('en-US')}. With a random bonus of similar size on each move they survived in ${D.shapeRandom.free}.`, t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 15: reporting twenty runs
  (function report() {
    const s = new Scene('#s-iqm', { height: 470 }), I = D.iqm, row = I.rows.find(e => e.n === 20);
    const P = F.axes({ x: 70, y: 40, w: 820, h: 340, xr: [-0.2, 1], yr: [0, 1], xt: [-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1], yt: [], fx: v => minus(v.toFixed(1)), xlab: 'score of a run: value of the learned policy as a share of the optimum' });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, 1 - G(p, 3), () => {
        P.draw(ctx);
        I.sample.forEach((v, i) => {
          const out = i < 5 || i >= 15, y = 360 - 26 - (i % 5) * 24;
          fade(ctx, out && k >= 1 ? 0.35 : 1, () => dot(ctx, P.X(v), y, out && k >= 1 ? C.GREY_C : K.rew, 6.5));
        });
        const mark = (v, label, color, y, side) => { seg(ctx, P.X(v), y, P.X(v), 380, color, { width: 2.4 }); tx(ctx, label, P.X(v) + side * 8, y + 6, { size: 14.5, color, align: side < 0 ? 'right' : 'left' }); };
        mark(I.mean, `mean ${I.mean.toFixed(3)}`, C.WHITE, 190, -1);
        fade(ctx, G(p, 1), () => mark(I.iqm, `IQM ${I.iqm.toFixed(3)}`, K.hi, 190, 1));
        fade(ctx, G(p, 2), () => {
          const top = Math.max(...I.hist);
          I.hist.forEach((c, i) => { const x1 = P.X(I.edges[i]), x2 = P.X(I.edges[i + 1]); ctx.save(); ctx.globalAlpha *= 0.55; ctx.fillStyle = K.model; ctx.fillRect(x1, 160 - c / top * 90, x2 - x1 - 1, c / top * 90); ctx.restore(); });
          seg(ctx, P.X(I.lo), 172, P.X(I.hi), 172, K.model, { width: 5 });
          tx(ctx, `95% interval ${I.lo.toFixed(2)} to ${I.hi.toFixed(2)}`, P.X(I.hi) + 14, 172, { size: 14, color: K.model, align: 'left' });
          tx(ctx, 'IQMs of 2,000 resamples', P.X(I.hi) + 14, 120, { size: 14, color: K.model, align: 'left' });
        });
      });
      fade(ctx, W(p, 3), () => {
        tx(ctx, 'estimated standard error of the IQM, same 20 runs', 480, 40, { size: 15 });
        F.bars(ctx, { x: 170, y: 90, w: 620, h: 280, vals: [I.naive, I.proper, I.bootSe], colors: [K.bad, K.val, K.model], range: [0, 0.1], fmt: v => v.toFixed(3), labels: ['sd of the trimmed runs / √n', 'winsorised formula', 'bootstrap'], labelFont: 'sans' });
      });
      fade(ctx, G(p, 4), () => {
        tx(ctx, 'how often a “95%” interval from 20 runs contains the true IQM', 480, 40, { size: 15 });
        const B = F.bars(ctx, { x: 170, y: 90, w: 620, h: 280, vals: [row.covNaive, row.covProper, row.covBoot], colors: [K.bad, K.val, K.model], range: [0, 1.1], fmt: v => v.toFixed(3), labels: ['trimmed sd / √n, ±1.96', `winsorised, ±${row.t}`, 'bootstrap'], labelFont: 'sans', values: false });
        seg(ctx, 170, B.Y(0.95), 790, B.Y(0.95), C.WHITE, { dash: [6, 5], width: 1.6 });
        tx(ctx, 'promised: 0.95', 800, B.Y(0.95), { size: 14, color: C.WHITE, align: 'left' });
        [row.covNaive, row.covProper, row.covBoot].forEach((v, i) => mono(ctx, v.toFixed(3), B.X(i), B.Y(v) + 22, { size: 15, color: C.WHITE }));
      });
    }, { st: 0 });
    s.step(`Twenty real training runs of the same REINFORCE agent on the MDP of Figure 1.3, stopped early at ${I.budget} transitions. Only the seed differs, and the scores run from ${minus(I.sample[0].toFixed(2))} to ${I.sample[19].toFixed(2)}. One run would tell you almost nothing. The mean is ${I.mean.toFixed(3)}. Height carries no meaning.`);
    s.step(`The interquartile mean drops the 5 lowest and the 5 highest runs and averages the 10 in the middle: ${I.iqm.toFixed(3)}. One freak run can no longer move the summary far, and it uses more of the data than the median does.`, t => go(t, L, 1));
    s.step(`Draw 20 runs from these 20 with replacement, compute the IQM, and repeat 2,000 times. The middle 95 percent of the results runs from ${I.lo.toFixed(2)} to ${I.hi.toFixed(2)}. That is how little 20 runs settle here.`, t => go(t, L, 2));
    s.step(`The survey also offers a formula, σ̂/√n with σ̂ taken from the trimmed data. It gives ${I.naive.toFixed(3)}, less than half of what the bootstrap finds. Dropping the extreme runs made the spread look small, though those runs decide where the cuts fall.`, t => go(t, L, 3));
    s.step(`Does it matter? We drew 20 runs again and again from 200,000 and checked each interval against the IQM of them all. The trimmed formula with ±1.96 standard errors covers it ${Math.round(100 * row.covNaive)} percent of the time, the winsorised formula with Student’s ±${row.t} covers it ${Math.round(100 * row.covProper)} percent, and the bootstrap ${Math.round(100 * row.covBoot)} percent. With ±${row.t} the trimmed formula would reach ${Math.round(100 * row.covNaiveT)} percent.`, t => go(t, L, 4));
    s.done();
  })();
})();
