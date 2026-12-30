/* Murphy RL overview, Sections 4.4 and 4.5: the animated scenes. Numbers come from ch04b-data.js (checks/ch04b_checks.py).
 *
 * As on the other pages, every scene has one drawing layer whose only moving property is `st`, the step number. A piece that
 * arrives at step k is drawn at strength G(p, k); a highlight that belongs to step k alone uses W(p, k). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, G, W, lerp, tx, fade, seg, vec, dot, node, link, panel } = F;
  const D = window.CH04B;
  const near = p => Math.round(p.st);
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const math = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'mono', size: 14 }, o));
  const num = (v, d = 2) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('-', '−');
  const rect = (ctx, x, y, w, h, color, a = 0.75) => fade(ctx, a, () => { ctx.fillStyle = color; ctx.fillRect(x, y, w, h); });
  const lamp = (ctx, x, y, on, r = 9) => (on ? dot(ctx, x, y, C.WHITE, r) : dot(ctx, x, y, C.GREY_B, r, { hollow: true }));

  // ------------------------------------------------------------------ Scene 1: a corridor, a sign, a lamp
  (function corridor() {
    const s = new Scene('#s-corridor', { height: 470 });
    const X = [24, 232, 440], WID = 190, TOP = 62, H = 150;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      ['time 0', 'time 1', 'time 2, the junction'].forEach((w, i) => {
        tx(ctx, w, X[i] + WID / 2, 40, { size: 14 });
        panel(ctx, X[i], TOP, WID, H, { color: k === i + 1 && k < 4 ? K.hi : C.GREY_C, width: k === i + 1 && k < 4 ? 2.4 : 1.4 });
        tx(ctx, 'sign', X[i] + 58, TOP + 24, { size: 13, color: K.state });
        tx(ctx, 'lamp', X[i] + 136, TOP + 24, { size: 13, color: K.state });
        panel(ctx, X[i] + 32, TOP + 42, 52, 44, { color: i < 2 ? K.state : C.GREY_D, radius: 5 });
        if (i < 2) mono(ctx, 'L', X[i] + 58, TOP + 65, { size: 20, color: K.state }); else tx(ctx, 'blank', X[i] + 58, TOP + 65, { size: 13, color: C.GREY_B });
        if (k === 5) panel(ctx, X[i] + 114, TOP + 42, 44, 44, { color: K.hi, width: 2.4 });
        lamp(ctx, X[i] + 136, TOP + 64, i === 1, 12);
        tx(ctx, ['right with chance 0.8', 'right with chance 0.6', 'nothing more to read'][i], X[i] + WID / 2, TOP + 122, { size: 13 });
      });
      [0, 1].forEach(i => vec(ctx, X[i] + WID + 2, TOP + 75, X[i + 1] - 2, TOP + 75, C.GREY_B));
      [['go left', 'pays 1 if the prize is left, else −1', 78], ['go right', 'pays 1 if the prize is right, else −1', 137], ['walk away', 'pays 0.5 for sure', 196]].forEach(([a, b, y], i) => {
        const on = k === 3 && i === 0;
        vec(ctx, X[2] + WID + 4, 137, 678, y, on ? K.hi : K.act, { width: on ? 3 : 2 });
        tx(ctx, a, 688, y - 9, { size: 14.5, align: 'left', color: K.act, bold: true });
        tx(ctx, b, 688, y + 10, { size: 13, align: 'left', color: K.rew });
      });
      // the belief under each time
      const B = [0.8, 6 / 7, 6 / 7];
      [0, 1, 2].forEach(i => fade(ctx, G(p, i + 1), () => {
        const x = X[i] + 20, w = 150, y = 262;
        rect(ctx, x, y, w * B[i], 20, K.model); panel(ctx, x, y, w, 20, { color: C.GREY_B, radius: 2 });
        mono(ctx, `P(prize left) = ${B[i].toFixed(3)}`, X[i] + WID / 2, y + 38, { size: 13, color: K.model });
      }));
      fade(ctx, W(p, 0), () => { tx(ctx, 'The prize is left or right, half the time each. Nobody shows it.', 327, 268, { size: 15, color: C.WHITE }); tx(ctx, 'The signs hint at it. The lamp changes at every step, whatever happens.', 327, 296, { size: 15 }); });
      const foot = (a, b) => { mono(ctx, a, 480, 380, { size: 15, color: C.WHITE }); if (b) mono(ctx, b, 480, 410, { size: 15, color: C.WHITE }); };
      fade(ctx, W(p, 1), () => foot('before the sign ½, after a sign L: 0.8'));
      fade(ctx, W(p, 2), () => foot('0.8·0.6 / (0.8·0.6 + 0.2·0.4) = 0.857', 'a second sign R instead: 0.8·0.4 / (0.8·0.4 + 0.2·0.6) = 0.727'));
      fade(ctx, W(p, 3), () => foot('left: 0.857 − 0.143 = +0.714    right: −0.714    away: 0.5', 'after L and then R: left +0.455, right −0.455, away 0.5'));
      fade(ctx, W(p, 4), () => foot('signs agree:    0.56 · 0.714 = 0.40', 'signs disagree: 0.44 · 0.5   = 0.22    together 0.62'));
      fade(ctx, W(p, 5), () => foot('the lamp: predictable for sure, and worth nothing', 'the signs: worth money, and never fully predictable'));
    }, { st: 0 });
    s.step('A partially observed problem that can be solved by hand (ours). You walk down a corridor. At times 0 and 1 you read a sign that says L or R, and at all times you see a lamp. At the junction you choose. Shown is one episode.');
    s.step('The first sign says L. It is right with chance 0.8, so the belief that the prize is on the left rises from ½ to 0.8.', t => go(t, L, 1));
    s.step('The second sign, right with chance 0.6, also says L. The belief is now 0.857. Had it said R, the belief would be 0.727.', t => go(t, L, 2));
    s.step('At the junction the wall is blank. Whoever remembers the belief goes left, for 0.714 on average. After two signs that disagree neither side is worth 0.5, and walking away is best.', t => go(t, L, 3));
    s.step('The signs agree with chance 0.8·0.6 + 0.2·0.4 = 0.56. So the best possible play earns 0.62 per episode. There is no discount in this problem.', t => go(t, L, 4));
    s.step('Now look at the lamp. A model that is asked what comes next can predict the lamp perfectly. A model that is asked what pays can ignore it. What a world model is trained to predict decides what it remembers.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: what each target keeps
  (function targets() {
    const s = new Scene('#s-targets', { height: 520 });
    const ORDER = ['RP', 'PP', 'VP', 'OP', 'OP+RP', 'ZP', 'ZP+RP', 'VP'], CHIP = ORDER.map((o, i) => (i === 7 ? 'VP+Rec' : o));
    const NAME = { 'OP+RP': 'observations and rewards', RP: 'rewards only', PP: 'the best action', VP: 'the values Q*', OP: 'observations only', 'ZP+RP': 'own next code and rewards', ZP: 'own next code only' };
    const ASK = {
      'OP+RP': ['what will I see next, and what does this pay?', 'forgets the signs once they are read'], RP: ['what does this action pay now?', 'forgets the signs in the corridor'],
      PP: ['what would the best player do?', 'forgets how sure to be, and the signs in the corridor'], VP: ['what is each action worth?', 'takes LL for RR in the corridor'],
      OP: ['what will I see next?', 'forgets the signs once they are read'], 'ZP+RP': ['what will my own code be, and what does this pay?', 'forgets only the lamp'], ZP: ['what will my own code be?', 'may forget everything'],
    };
    const BL = [{ x: 60, rows: ['L', 'R'] }, { x: 250, rows: ['LL', 'LR', 'RL', 'RR'] }, { x: 440, rows: ['LL', 'LR', 'RL', 'RR'] }], CW = 54, CH = 48, Y0 = 118;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), key = ORDER[k], rec = k === 7, both = D.corridor[key], T = rec ? both.rec : both.alone;
      BL.forEach((b, t) => {
        tx(ctx, `time ${t}`, b.x + CW, 48, { size: 14.5, color: C.WHITE });
        lamp(ctx, b.x + CW / 2, 86, false, 8); lamp(ctx, b.x + CW * 1.5, 86, true, 8);
        b.rows.forEach((w, i) => {
          const y = Y0 + i * CH;
          mono(ctx, w, b.x - 18, y + CH / 2, { size: 14, color: K.state });
          [0, 1].forEach(c => {
            const code = T.codes[t][2 * i + c], x = b.x + c * CW;
            rect(ctx, x + 2, y + 2, CW - 4, CH - 4, K.state, 0.1 + 0.6 * code / 7);
            panel(ctx, x + 2, y + 2, CW - 4, CH - 4, { color: K.state, radius: 4, width: 1.2 });
            mono(ctx, String(code + 1), x + CW / 2, y + CH / 2, { size: 17, color: C.WHITE });
          });
        });
        tx(ctx, `${T.n[t]} code${T.n[t] === 1 ? '' : 's'}`, b.x + CW, 334, { size: 14, color: K.state });
      });
      tx(ctx, 'signs read', 42, 98, { size: 13 });
      const x0 = 590;
      panel(ctx, x0, 36, 356, 318, { color: C.GREY_D });
      tx(ctx, 'trained to predict', x0 + 18, 62, { size: 13, align: 'left' });
      tx(ctx, NAME[key], x0 + 18, 88, { size: 19, align: 'left', color: K.model, bold: true });
      F.wrap(ctx, `“${ASK[key][0]}”`, x0 + 18, 122, 320, { size: 15, color: C.WHITE });
      F.wrap(ctx, rec ? 'and the code can be updated from itself: forgets only the lamp' : ASK[key][1], x0 + 18, 170, 320, { size: 15, color: rec || key === 'ZP+RP' ? K.val : K.bad });
      tx(ctx, 'codes', x0 + 210, 228, { size: 13 }); tx(ctx, 'carried, it earns', x0 + 338, 228, { size: 13, align: 'right' });
      [['target alone', both.alone, !rec], ['with (4.29)', both.rec, rec]].forEach(([w, q, on], i) => {
        const y = 258 + 36 * i;
        if (on) panel(ctx, x0 + 8, y - 16, 340, 32, { color: K.hi, radius: 5, width: 1.8 });
        tx(ctx, w, x0 + 18, y, { size: 14, align: 'left' }); mono(ctx, q.n.join(', '), x0 + 210, y, { size: 15, color: K.state });
        mono(ctx, q.v.toFixed(2), x0 + 338, y, { size: 16, align: 'right', color: q.v > 0.61 ? K.val : K.bad });
      });
      tx(ctx, 'best possible', x0 + 18, 332, { size: 14, align: 'left' }); mono(ctx, '0.62', x0 + 338, 332, { size: 16, align: 'right', color: K.rew });
      tx(ctx, 'One cell is one history: the signs read so far (row) and the lamp now (column).', 480, 400, { size: 14 });
      tx(ctx, 'The same number in the same block means the same code. The grid belongs to the framed row on the right.', 480, 426, { size: 14 });
      CHIP.forEach((o, i) => { const x = 480 + (i - 3.5) * 114; panel(ctx, x - 53, 456, 106, 32, { color: i === k ? K.hi : C.GREY_D, width: i === k ? 2.4 : 1.2, radius: 6 }); mono(ctx, o, x, 472, { size: 14, color: i === k ? C.WHITE : C.GREY_B }); });
    }, { st: 0 });
    s.step('A code is what the agent keeps of its history. The grids show the coarsest code that satisfies a target. Rewards only (RP): in the corridor every step pays 0, so one code will do, whatever the signs said. At time 2 the four beliefs matter, but a memory with this code no longer has the signs.');
    s.step('The policy (PP). In the corridor the only move is to walk on. At the junction LR and RL share a code, since both walk away. If walking away paid 0.4, LR should go left and RL right, and this code could not tell them apart.', t => go(t, L, 1, 0.4));
    s.step('The values (VP). At time 1, LL and RR share a code. Both are worth 0.714, the one by going left later, the other by going right. A code can carry the exact value and still have lost what to do.', t => go(t, L, 2, 0.4));
    s.step('Observations only (OP). After the second sign nothing that will ever be seen depends on the signs. The code tracks the lamp, and the prize is gone.', t => go(t, L, 3, 0.4));
    s.step('Observations and rewards. Even this pair lets the signs go at time 1, where the next observation is the lamp and the reward is 0. The five conditions so far ask what a code can predict. None asks whether the next code can be computed from it.', t => go(t, L, 4, 0.4));
    s.step('The code’s own future alone (ZP). One code for everything predicts itself without error. This is the **collapse** that Scene 6 is about.', t => go(t, L, 5, 0.4));
    s.step('The code’s own future together with the reward (ZP and RP). Now LL and RR must differ at time 1, because they lead to different codes at time 2. The belief stays and the lamp goes: 2, 4 and 4 codes, and full reward.', t => go(t, L, 6, 0.4));
    s.step('The other repair is (4.29), here added to VP. LL and RR have different codes at the junction, and no sign is read before it. So they must differ at time 1 already. RP, PP and the pair OP and RP are repaired in the same way. OP alone and ZP alone are not.', t => go(t, L, 7, 0.4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: carrying a code to the junction
  (function carry() {
    const s = new Scene('#s-carry', { height: 440 });
    const Y = [70, 150, 230, 310], NM = ['LL', 'LR', 'RL', 'RR'], ST = [0, 1, 1, 1, 2], CODE = [null, D.corridor.VP.alone, D.corridor.VP.rec];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), mode = ST[k], codes = mode === 0 ? [0, 1, 2, 3] : CODE[mode].codes[1].filter((_, i) => i % 2 === 0), vp = mode === 1;
      tx(ctx, 'signs read', 70, 28, { size: 14 });
      tx(ctx, mode === 0 ? 'kept: the signs' : 'kept: the code', 250, 28, { size: 14, color: K.state });
      tx(ctx, 'what the junction knows', 450, 28, { size: 14, color: K.model });
      NM.forEach((w, i) => {
        node(ctx, 70, Y[i], w, { r: 24, font: 'mono', size: 15 });
        const cy = vp ? [110, 270][codes[i]] : Y[i];
        link(ctx, 70, Y[i], 250, cy, { r1: 24, r2: 26, color: C.GREY_B });
      });
      const groups = vp ? [['z = 1', 110, ['LL or RR', 'even odds'], [0, 0, 0.5]], ['z = 2', 270, ['LR or RL', 'even odds'], [0, 0, 0.5]]]
        : NM.map((w, i) => [mode === 0 ? w : `z = ${i + 1}`, Y[i], [`P(left) = ${[0.857, 0.727, 0.273, 0.143][i].toFixed(3)}`], [[0.714, -0.714, 0.5], [0.455, -0.455, 0.5], [-0.455, 0.455, 0.5], [-0.714, 0.714, 0.5]][i]]);
      groups.forEach(([w, y, txt, val]) => {
        panel(ctx, 222, y - 20, 56, 40, { color: K.state, fill: K.state, radius: 6 }); mono(ctx, w, 250, y, { size: 14, color: C.WHITE });
        vec(ctx, 282, y, 366, y, C.GREY_B);
        txt.forEach((q, i) => mono(ctx, q, 450, y + (i - (txt.length - 1) / 2) * 20, { size: 13, color: K.model }));
        const show = vp ? G(p, 2) : 1, best = val.indexOf(Math.max(...val));
        fade(ctx, show, () => val.forEach((v, j) => {
          const x = 604 + j * 84;
          if (j === best) panel(ctx, x - 36, y - 16, 72, 32, { color: K.hi, radius: 5, width: 2.2 });
          mono(ctx, num(v, 3), x, y, { size: 14, color: K.rew });
        }));
        const pr = vp ? (y === 110 ? 0.56 : 0.44) : [0.28, 0.22, 0.22, 0.28][Y.indexOf(y)];
        mono(ctx, pr.toFixed(2), 900, y, { size: 14 });
      });
      ['left', 'right', 'away'].forEach((w, j) => tx(ctx, w, 604 + j * 84, 28, { size: 14, color: K.act }));
      tx(ctx, 'how often', 900, 28, { size: 14 });
      const foot = (w, c = C.WHITE) => mono(ctx, w, 480, 396, { size: 15, color: c });
      fade(ctx, W(p, 0), () => foot('mean of the boxed rewards: 0.56·0.714 + 0.44·0.5 = 0.62'));
      fade(ctx, W(p, 1), () => foot('LL and RR are worth the same, so VP lets them share a code'));
      fade(ctx, W(p, 2), () => foot('½·0.714 + ½·(−0.714) = 0: left is as good as right'));
      fade(ctx, W(p, 3), () => foot('mean of the boxed rewards: 0.56·0.5 + 0.44·0.5 = 0.50'));
      fade(ctx, W(p, 4), () => foot('mean of the boxed rewards: 0.56·0.714 + 0.44·0.5 = 0.62'));
    }, { st: 0 });
    s.step('From time 1 to the junction there is nothing new to read. What the agent knows there is what it carried. With both signs in memory it earns 0.62.');
    s.step('Now carry only the coarsest code that satisfies VP. LL and RR go into z = 1, LR and RL into z = 2.', t => go(t, L, 1));
    s.step('At the junction z = 1 means LL or RR with even odds. Going left wins as much in one case as it loses in the other. The code was exact about how much the future is worth and silent about how to get it.', t => go(t, L, 2));
    s.step('Walking away is the best that is left, and the agent earns 0.50, as if there had been no signs. Finer codes satisfy VP too, and one that keeps LL and RR apart earns 0.62. But VP does not ask for that.', t => go(t, L, 3));
    s.step('Add (4.29). The junction’s code must follow from the code carried there, and LL and RR have different values at the junction. So the merge is no longer allowed: four codes, and the full 0.62.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: the loss of a latent generative model, one step
  (function dreamer() {
    const s = new Scene('#s-dreamer', { height: 500 });
    const A = F.axes({ x: 610, y: 70, w: 320, h: 300, xr: [0.5, 1], yr: [0, 1], xt: [0.5, 0.6, 0.7, 0.8, 0.9, 1], yt: [0, 0.2, 0.4, 0.6, 0.8, 1], xlab: 'encoder’s chance of “left” in z', ylab: 'loss (nats)', fx: v => v.toFixed(1), fy: v => v.toFixed(1) });
    const Lo = q => -(q * Math.log(0.6) + (1 - q) * Math.log(0.4)), xl = a => (a > 0 ? a * Math.log(a) : 0);
    const Lz = q => xl(q) + xl(1 - q) - q * Math.log(0.8) - (1 - q) * Math.log(0.2);
    const pts = f => Array.from({ length: 101 }, (_, i) => [0.5 + i / 200, f(0.5 + i / 200)]);
    const box = (ctx, x, y, w, sub, c, on) => { panel(ctx, x - 34, y - 22, 68, 44, { color: on ? K.hi : c, fill: c, radius: 6, width: on ? 2.6 : 1.6 }); math(ctx, w, x, y, { size: 18, color: c }); if (sub) tx(ctx, sub, x, y + 36, { size: 13 }); };
    const two = (ctx, x, y, v, c) => { ['left', 'right'].forEach((w, i) => { const q = i ? 1 - v : v; rect(ctx, x - 20, y - 14 + i * 20, 62 * q, 13, c); mono(ctx, q.toFixed(3), x + 72, y - 8 + i * 20, { size: 13, color: c }); tx(ctx, w, x - 26, y - 8 + i * 20, { size: 13, align: 'right' }); }); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      node(ctx, 60, 110, 'h_{t}', { r: 26, sub: '' }); tx(ctx, 'memory', 60, 50, { size: 13 }); tx(ctx, 'first sign: L', 60, 68, { size: 13, color: K.state });
      vec(ctx, 88, 110, 136, 110, C.GREY_B); box(ctx, 172, 110, 'P', 'prior', K.model, k === 1);
      vec(ctx, 208, 110, 248, 110, C.GREY_B); two(ctx, 312, 108, 0.8, K.model); math(ctx, 'ẑ_{t}', 312, 66, { color: K.model });
      fade(ctx, G(p, 2), () => {
        node(ctx, 60, 330, 'o_{t}', { r: 26 }); tx(ctx, 'second sign: L', 62, 374, { size: 13, color: K.state });
        vec(ctx, 88, 330, 136, 330, C.GREY_B); vec(ctx, 78, 130, 148, 304, C.GREY_B);
        box(ctx, 172, 330, 'E', 'encoder', K.state, k === 2);
        vec(ctx, 208, 330, 248, 330, C.GREY_B); two(ctx, 312, 328, 6 / 7, K.state); math(ctx, 'z_{t}', 312, 286, { color: K.state });
      });
      fade(ctx, W(p, 1), () => { link(ctx, 420, 110, 478, 110, { r1: 0, r2: 0 }); box(ctx, 516, 110, 'D', 'decoder', C.GREY_A, true); mono(ctx, 'P(sign L) =', 516, 176, { size: 13 }); mono(ctx, '0.8·0.6 + 0.2·0.4', 516, 196, { size: 13 }); mono(ctx, '= 0.56', 516, 216, { size: 14, color: C.WHITE }); });
      fade(ctx, G(p, 3), () => {
        vec(ctx, 420, 330, 472, 330, C.GREY_B); box(ctx, 510, 330, 'D', 'decoder', C.GREY_A, k === 3);
        tx(ctx, 'L^{o} = 0.569', 510, 390, { size: 14, color: K.adv });
        vec(ctx, 340, 146, 340, 196, C.GREY_B); vec(ctx, 340, 276, 340, 238, C.GREY_B); tx(ctx, 'L^{z} = KL = 0.011', 340, 217, { size: 14, color: K.adv });
      });
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        const x = 620;
        panel(ctx, x, 60, 322, 330, { color: C.GREY_D });
        [['h', 'memory, updated by U', K.state], ['P', 'guesses z without looking', K.model], ['E', 'computes z after looking', K.state], ['D', 'says what z looks like', C.GREY_A], ['R', 'says what z pays', K.rew], ['π', 'acts', K.pol]].forEach(([a, b, c], i) => { math(ctx, a, x + 30, 96 + 34 * i, { color: c, size: 19 }); tx(ctx, b, x + 56, 96 + 34 * i, { size: 14.5, align: 'left' }); });
        fade(ctx, G(p, 3), () => { tx(ctx, 'L^{o} + L^{z} = 0.569 + 0.011', x + 161, 322, { size: 14.5, color: K.adv }); tx(ctx, '= 0.580 = −ln 0.56', x + 161, 350, { size: 14.5, color: C.WHITE }); });
      });
      fade(ctx, G(p, 4), () => {
        A.draw(ctx);
        F.polyline(ctx, A, pts(Lo), K.state); F.polyline(ctx, A, pts(Lz), K.model);
        fade(ctx, k === 5 ? 0.35 : 1, () => { F.polyline(ctx, A, pts(q => Lo(q) + Lz(q)), K.adv, { width: 3 }); dot(ctx, A.X(6 / 7), A.Y(0.5798), K.hi, 6); });
        tx(ctx, 'sum', A.X(0.63), A.Y(0.83), { size: 14, color: K.adv }); tx(ctx, 'L^{o}, explain the sign', A.X(0.66), A.Y(0.53), { size: 14, color: K.state }); tx(ctx, 'L^{z}, stay near P', A.X(0.75), A.Y(0.13), { size: 14, color: K.model });
        fade(ctx, W(p, 4), () => tx(ctx, 'sum lowest at 0.857: 0.580', 770, 34, { size: 14, color: K.hi }));
        fade(ctx, W(p, 5), () => { dot(ctx, A.X(0.8), A.Y(0), K.bad, 7); tx(ctx, 'L^{z} alone: lowest at 0.8, which is P', 770, 34, { size: 14, color: K.bad }); });
      });
      tx(ctx, 'U, R and π are left out of the drawing. The lamp is left out of the sums.', 300, 456, { size: 13 });
    }, { st: 0 });
    s.step('The parts of a Dreamer-style model, on our corridor at time 1. The memory h knows that the first sign said L. From h alone the prior P guesses the hidden variable z, here the side of the prize: left with chance 0.8.');
    s.step('**Imagining.** Draw ẑ from P and let the decoder say what would be seen: a sign L with chance 0.56. No real observation is used, so such steps can be chained, and the policy is trained on them.', t => go(t, L, 1));
    s.step('**Looking.** The real sign says L. The encoder E sees h and the sign and corrects the guess to 0.857. Here E is the exact posterior; in Dreamer it is a trained network.', t => go(t, L, 2));
    s.step('Two losses. L^{o} asks z to explain the sign, L^{z} asks the prior to have guessed z. For the exact posterior they add up to 0.580, which is −ln 0.56, the surprise at the sign. No encoder can get below that.', t => go(t, L, 3));
    s.step('The same sum for every possible encoder. It is lowest at the exact posterior. An encoder that ignores the sign (0.8) pays 0.592, one that jumps to certainty pays 0.734. So minimising the sum trains prediction and inference together.', t => go(t, L, 4));
    s.step('Take the decoder away and keep L^{z}. The best encoder now repeats the prior and learns nothing from the sign, at a loss of 0. The observation loss is what holds z to the world. Without it something else must.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: likelihood and usefulness choose different models
  (function mismatch() {
    const s = new Scene('#s-mismatch', { height: 450 }), M = D.mismatch;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), last = k === 5;
      // the world
      tx(ctx, 'the world', 130, 32, { size: 15, bold: true });
      [['lamp', 'keeps its state with chance 0.98', 84], ['door', 'keeps its side with chance 0.8', 168]].forEach(([w, q, y]) => { panel(ctx, 20, y - 26, 78, 52, { color: K.state, radius: 6 }); tx(ctx, w, 59, y, { size: 16, color: K.state }); F.wrap(ctx, q, 112, y - 8, 140, { size: 13.5 }); });
      panel(ctx, 20, 232, 226, 116, { color: k === 0 || last ? K.hi : C.GREY_D, width: k === 0 || last ? 2.2 : 1.4 });
      tx(ctx, last ? 'another game: guess the lamp' : 'the game: guess the next door', 133, 256, { size: 14, color: K.act });
      tx(ctx, 'right guess: 1, wrong: 0', 133, 286, { size: 14, color: K.rew }); tx(ctx, 'or pass: 0.6', 133, 312, { size: 14, color: K.rew });
      // the two models
      [['looks at the lamp', 'lamp', 330], ['looks at the door', 'door', 646]].forEach(([w, key, x], i) => fade(ctx, G(p, 1), () => {
        const m = M[key], win = (k === 2 && i === 0) || (k === 3 && i === 1) || (k === 4 && i === 1) || (last && i === 0);
        panel(ctx, x, 20, 290, 328, { color: win ? K.hi : C.GREY_D, width: win ? 2.6 : 1.4 });
        tx(ctx, `model ${i + 1}: ${w}`, x + 145, 46, { size: 15.5, color: K.model, bold: true });
        mono(ctx, `next lamp: sure to ${i ? '0.50' : '0.98'}`, x + 145, 78, { size: 13.5 }); mono(ctx, `next door: sure to ${i ? '0.80' : '0.50'}`, x + 145, 100, { size: 13.5 });
        fade(ctx, G(p, 2), () => { tx(ctx, 'loss (nats)', x + 18, 140, { size: 13.5, align: 'left' }); rect(ctx, x + 98, 131, 110 * m.nll, 18, K.adv); mono(ctx, m.nll.toFixed(3), x + 104 + 110 * m.nll, 140, { size: 14, align: 'left', color: K.adv }); });
        fade(ctx, G(p, 3), () => {
          const say = last ? (i ? 0.5 : 0.98) : m.say, act = say > 0.6;
          tx(ctx, `it says a guess is right with chance ${say.toFixed(2)}`, x + 145, 184, { size: 14 });
          tx(ctx, act ? 'so it guesses' : 'so it passes', x + 145, 208, { size: 14.5, color: K.act });
          tx(ctx, 'earns', x + 18, 240, { size: 13.5, align: 'left' });
          const e = act ? say : 0.6; rect(ctx, x + 98, 231, 110 * e, 18, K.rew); mono(ctx, e.toFixed(2), x + 104 + 110 * e, 240, { size: 14, align: 'left', color: K.rew });
        });
        fade(ctx, G(p, 4), () => { const v = last ? (i ? 0.1536 : 0) : m.verr; tx(ctx, 'value error', x + 18, 292, { size: 13.5, align: 'left' }); rect(ctx, x + 98, 283, 600 * v, 18, K.bad); mono(ctx, v.toFixed(3), x + 104 + 600 * v, 292, { size: 14, align: 'left', color: K.bad }); });
      }));
      const foot = (w, c = C.WHITE) => tx(ctx, w, 480, 398, { size: 15, color: c });
      fade(ctx, W(p, 1), () => foot('A model with room for one input bit has to choose.'));
      fade(ctx, W(p, 2), () => foot('Maximum likelihood picks the lamp.', K.adv));
      fade(ctx, W(p, 3), () => foot('Planning with the lamp model gives 0.6, with the door model 0.8.', K.rew));
      fade(ctx, W(p, 4), () => foot('Judged by the error in the predicted payoffs, the door model wins.', K.bad));
      fade(ctx, W(p, 5), () => foot('Another game, another useful model. The likelihood has not changed.'));
    }, { st: 0 });
    s.step('A world of two bits. A lamp almost always keeps its state, a door changes sides one time in five. The game is about the door only.');
    s.step('Suppose the model has room for one input: it may look at the lamp or at the door, and must call the other a coin flip. (The full model would look at both.)', t => go(t, L, 1));
    s.step('Fit both by likelihood. The lamp model loses 0.791 nats per step, the door model 1.194. The lamp is easy to predict, so attending to it pays off in the loss.', t => go(t, L, 2));
    s.step('Now use them. For the lamp model the door is a coin flip, so it passes and earns 0.6. The door model guesses and earns 0.8. This is the **objective mismatch**: the better model by the training loss is the worse one for the decision.', t => go(t, L, 3));
    s.step('Train for what the decision needs. Compare the payoffs that a model predicts for the three actions with the true ones, and take the mean square of the differences. The door model has error 0, the lamp model 0.060.', t => go(t, L, 4));
    s.step('The price is visible when the game changes. If the guess is about the lamp, the value errors are 0 for the lamp model and 0.154 for the door model. A model that was selected for one set of values promises nothing about another.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: six rooms in a two-number code, with and without the stop-gradient
  (function collapse() {
    const s = new Scene('#s-collapse', { height: 520 }), Z = D.collapse, ROOM = ['1', '2', '3', '4', '5', '6'];
    const SPREAD = { online: [1.098, 0.813, 0.237, 0.035, 0], stop: [1.098, 1.096, 1.086, 1.107, 0.575] }, SIZE = { online: [1.111, 0.828, 0.278, 0.148, 0.144], stop: [1.111, 1.112, 1.112, 1.113, 1.116] };
    const pan = (ctx, x, key, title, p) => {
      const w = 440, y = 78, h = 330, sc = 215, cx = x + w / 2, cy = y + h / 2 - 8, i = Math.min(3, Math.floor(p.st)), u = p.st - i;
      panel(ctx, x, y, w, h, { color: C.GREY_D });
      tx(ctx, title, x + w / 2, 58, { size: 15.5, bold: true, color: key === 'stop' ? K.val : K.bad });
      seg(ctx, x + 10, cy, x + w - 10, cy, K.grid, { width: 1.4 }); seg(ctx, cx, y + 10, cx, y + h - 10, K.grid, { width: 1.4 });
      const pt = ROOM.map((_, q) => [0, 1].map(d => lerp(Z.frames[key][i][q][d], Z.frames[key][i + 1][q][d], u))).map(([a, b]) => [cx + a * sc, cy - b * sc]);
      for (let q = 0; q < 5; q++) seg(ctx, ...pt[q], ...pt[q + 1], C.GREY_C, { width: 1.4 });
      pt.forEach(([a, b], q) => { node(ctx, a, b, ROOM[q], { r: 11, size: 13, font: 'mono', fillAlpha: 0.55 }); });
      const k = near(p);
      mono(ctx, `spread ${SPREAD[key][k].toFixed(3)}    size ${SIZE[key][k].toFixed(3)}`, x + w / 2, y + h + 22, { size: 14, color: C.WHITE });
    };
    const L = F.layer(s, (ctx, p) => {
      tx(ctx, `after ${['0', '10', '60', '400', '10,000'][near(p)]} gradient steps`, 480, 26, { size: 16, color: K.hi });
      pan(ctx, 20, 'online', 'gradient flows into the target', p);
      pan(ctx, 500, 'stop', 'target behind a stop-gradient', p);
      tx(ctx, 'spread: root of the summed squared distances to the mean point.  size: the same, measured from the origin.', 480, 470, { size: 13.5 });
      tx(ctx, 'Both start from the same random codes (seed 0). The predictor is solved exactly at every step.', 480, 494, { size: 13.5 });
    }, { st: 0 });
    s.step('Six rooms in a row. The walker stays with chance ½ and otherwise tries to step left or right. Each room gets a code of two numbers, a point in the plane, and a linear map M predicts the next code from the present one. At first the codes are random.');
    s.step('Left, both sides of the error are trained: prediction and target. Right, only the prediction is. After 10 steps the left picture has begun to shrink.', t => go(t, L, 1, 1.4));
    s.step('After 60 steps the left codes have lost most of their size. Making all codes small makes every error small, and nothing in the loss objects. On the right the size stays at 1.11.', t => go(t, L, 2, 1.4));
    s.step('After 400 steps the left rooms are nearly on top of each other. The right ones are moving, but they are not getting closer together: the spread is 1.107, and was 1.098 at the start.', t => go(t, L, 3, 1.4));
    s.step('The end. On the left all six rooms have the same code. It is a constant, not zero, and it predicts itself perfectly. On the right the rooms lie on a line in the order of the corridor. The code has found the slowest feature of the walk: how far along you are.', t => go(t, L, 4, 1.6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: why the stop-gradient cannot shrink the code
  (function why() {
    const s = new Scene('#s-why', { height: 470 }), Y = D.why, sc = 78;
    const O = [120, 330], u = [Math.cos(0.38), -Math.sin(0.38)], v = [Math.sin(0.38), Math.cos(0.38)].map(x => -x);  // along phi, and across it
    const at = (a, b) => [O[0] + sc * (a * u[0] + b * v[0]), O[1] + sc * (a * u[1] + b * v[1])];
    const m = Y.m, n = Y.n, e = Y.e, eta = 0.45;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), tip = at(n, 0), T = at(m * n, e), foot = at(m * n, 0);
      dot(ctx, ...O, C.GREY_A, 4); tx(ctx, '0', O[0] - 14, O[1] + 6, { size: 14 });
      vec(ctx, ...O, ...tip, K.state, { width: 3 }); math(ctx, 'ϕ, the codes', tip[0] + 14, tip[1] - 14, { color: K.state, align: 'left' });
      vec(ctx, ...O, ...T, K.model, { width: 2.6 }); math(ctx, 'Pϕ, the target', T[0] - 14, T[1] - 16, { color: K.model });
      fade(ctx, G(p, 1), () => {
        vec(ctx, ...foot, ...T, K.adv, { width: 2.4 }); math(ctx, 'e', (foot[0] + T[0]) / 2 - 16, (foot[1] + T[1]) / 2 - 2, { color: K.adv, size: 19 });
        dot(ctx, ...foot, C.WHITE, 5); math(ctx, 'mϕ', foot[0] + 12, foot[1] + 22, { color: C.WHITE });
        const q = 13, a = at(m * n - q / sc, 0), b = at(m * n - q / sc, q / sc), c = at(m * n, q / sc); seg(ctx, ...a, ...b, K.adv, { width: 1.4 }); seg(ctx, ...b, ...c, K.adv, { width: 1.4 });
      });
      const side = at(n, eta * m * e), full = at(n - eta * (1 - m * m) * n, eta * 2 * m * e);
      fade(ctx, G(p, 2), () => { vec(ctx, ...tip, ...side, K.val, { width: 3.4 }); });
      fade(ctx, W(p, 2) + W(p, 4), () => {
        ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.setLineDash([5, 5]); ctx.beginPath(); ctx.arc(O[0], O[1], n * sc, -0.95, 0.02); ctx.stroke(); ctx.restore();
      });
      fade(ctx, G(p, 3), () => { vec(ctx, ...tip, ...full, K.bad, { width: 3.4 }); });
      const x0 = 520;
      panel(ctx, x0, 26, 424, 260, { color: C.GREY_D });
      const row = (i, w, c = C.WHITE, o = {}) => tx(ctx, w, x0 + 20, 56 + 27 * i, Object.assign({ size: 14.5, align: 'left', color: c }, o));
      fade(ctx, W(p, 0), () => { row(0, 'one number per room: ϕ = (3, 0, 2, −1, 1, 1)', K.state); row(1, 'mean next code:'); row(2, 'Pϕ = (2.25, 1.25, 0.75, 0.25, 0.5, 1)', K.model); row(4, 'Both are arrows with six entries. Two arrows'); row(5, 'span a plane, and this is that plane.'); });
      fade(ctx, W(p, 1), () => { row(0, 'best predictor: the m that makes mϕ closest to Pϕ'); row(1, 'm = (ϕ · Pϕ) / (ϕ · ϕ) = 9.5 / 16 = 0.594', C.WHITE, { font: 'mono', size: 13.5 }); row(3, 'e = Pϕ − mϕ', K.adv, { font: 'mono' }); row(4, 'ϕ · e = 0', K.adv, { font: 'mono' }); row(6, 'The least-squares error has a right angle to ϕ.'); });
      fade(ctx, W(p, 2), () => { row(0, 'with the stop-gradient, step = η · m · e', K.val, { font: 'mono' }); row(2, 'The step points across ϕ, along the dashed circle.'); row(3, 'The rate of change of |ϕ|² is 2 ϕ · (m e) = 0.'); row(5, 'The length is kept. The direction turns toward Pϕ.'); });
      fade(ctx, W(p, 3), () => { row(0, 'through the target too:', K.bad); row(1, 'step = η · (2 m e − (1 − m²) ϕ)', K.bad, { font: 'mono' }); row(3, '1 − m² = 0.647', C.WHITE, { font: 'mono' }); row(5, 'The second part points back to 0. It is there as'); row(6, 'long as m² is below 1, so the code shrinks.'); });
      fade(ctx, W(p, 4), () => { row(0, 'where does the turning end?', K.val); row(1, 'where m·e = 0. Here m > 0, so Pϕ = mϕ', K.val); row(3, 'With two numbers per room, Φᵀ Φ is kept. So the'); row(4, 'two columns cannot become copies of each other,'); row(5, 'and the code ends in the span of two eigenvectors.'); });
      tx(ctx, 'the picture is to scale, with η = 0.45', 240, 440, { size: 13 });
      fade(ctx, G(p, 2), () => F.legend(ctx, 540, 330, [{ label: 'step with the stop-gradient', color: K.val }], {})); fade(ctx, G(p, 3), () => F.legend(ctx, 540, 356, [{ label: 'step without it', color: K.bad }], {}));
    }, { st: 0 });
    s.step('Why does the right picture keep its size? Take one number per room, so that the code of all rooms is one arrow ϕ with six entries. P averages over the next room, and Pϕ is the mean code one step later.');
    s.step('The predictor multiplies by a number m. The best m drops the perpendicular from Pϕ onto the line of ϕ. What is left over, e, stands at a right angle to ϕ.', t => go(t, L, 1));
    s.step('With the stop-gradient only the prediction mϕ is moved toward the target, so ϕ changes in the direction m·e. That is across ϕ and not back toward 0. In the limit of small steps the arrow turns and keeps its length.', t => go(t, L, 2));
    s.step('Without it the target moves too, to meet the prediction. The step gets a part that points straight back to the origin. The smaller the codes, the smaller the error.', t => go(t, L, 3));
    s.step('The turning stops where m·e = 0. All eigenvalues of this P are positive, so m is too, and e = 0 means an eigenvector of P. All of this rests on one condition: the predictor must be the best one at every moment. The figure below shows what happens when it lags behind.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 8: errors compound along a rollout
  (function compound() {
    const s = new Scene('#s-compound', { height: 520 }), Z = D.compound, KS = [1, 5, 10, 20, 20];
    const A = F.axes({ x: 70, y: 300, w: 560, h: 150, xr: [0, 25], yr: [0, 1], xt: [0, 5, 10, 15, 20, 25], yt: [0, 0.5, 1], xlab: 'length k of the rollout', ylab: 'distance', fy: v => v.toFixed(1) });
    const L = F.layer(s, (ctx, p) => {
      const kk = near(p), k = KS[kk], [a, b] = Z.frames[k], X = i => 70 + 36 * i, Y0 = 208, H = 165;
      tx(ctx, `where the walker is after ${k} step${k > 1 ? 's' : ''}`, 480, 22, { size: 15.5, color: C.WHITE });
      a.forEach((v, i) => { rect(ctx, X(i) + 3, Y0 - v * H, 14, v * H, K.state); rect(ctx, X(i) + 18, Y0 - b[i] * H, 14, b[i] * H, K.model); if (i % 5 === 0) mono(ctx, String(i), X(i) + 17, Y0 + 14, { size: 13 }); });
      seg(ctx, 66, Y0, 940, Y0, C.GREY_C); tx(ctx, 'cell', 40, Y0 + 14, { size: 13 });
      const lx = kk >= 2 ? 90 : 640;
      F.legend(ctx, lx, 52, [{ label: 'world: advances with chance 0.8', color: K.state, swatch: true }, { label: 'model: believes 0.9', color: K.model, swatch: true }], { vertical: true, size: 14, rowH: 24 });
      A.draw(ctx);
      F.polyline(ctx, A, [[0, 0], [10, 1], [25, 1]], K.bad, { dash: [6, 5] }); F.polyline(ctx, A, Z.tv.map((v, i) => [i, v]), K.hi);
      dot(ctx, A.X(k), A.Y(Z.tv[k]), K.hi, 6);
      tx(ctx, 'bound k · 0.1', A.X(17.5), A.Y(0.9), { size: 14, color: K.bad }); tx(ctx, 'actual distance', A.X(21), A.Y(0.3), { size: 14, color: K.hi });
      panel(ctx, 664, 262, 282, 218, { color: C.GREY_D });
      const row = (i, w, c = C.GREY_A, o = {}) => tx(ctx, w, 682, 290 + 26 * i, Object.assign({ size: 14, align: 'left', color: c }, o));
      if (kk < 4) { row(0, `k = ${k}`, C.WHITE, { font: 'mono', size: 16 }); row(1, `distance  ${Z.tv[k].toFixed(3)}`, K.hi, { font: 'mono' }); row(2, `bound     ${Math.min(1, k * 0.1).toFixed(1)}`, K.bad, { font: 'mono' }); row(4, 'distance: half the summed', C.GREY_A); row(5, 'absolute differences of', C.GREY_A); row(6, 'the two distributions', C.GREY_A); }
      else { row(0, 'one more step adds at most ε:', C.WHITE); row(1.4, '|pP − qQ|', C.WHITE, { font: 'mono' }); row(2.4, '≤ |pP − qP| + |qP − qQ|', C.WHITE, { font: 'mono' }); row(3.4, '≤ |p − q| + ε', C.WHITE, { font: 'mono' }); row(5, 'moving both by the same P', C.GREY_A); row(6, 'cannot drive them apart', C.GREY_A); }
    }, { st: 0 });
    s.step('A walker on a long line. In the world a step succeeds with chance 0.8, and the learned model believes 0.9. After one step the two predictions differ by 0.1, which we call ε.');
    s.step('Feed the model its own output. After 5 steps the clouds have drifted apart by 0.263.', t => go(t, L, 1, 0.5));
    s.step('After 10 steps: 0.360. The model is now a whole cell ahead on average.', t => go(t, L, 2, 0.5));
    s.step('After 20 steps: 0.471. The one-step error never changed. More and more of the model’s probability lies where the world seldom goes.', t => go(t, L, 3, 0.5));
    s.step('The distance is at most k times ε, for any chain, if every state has a one-step error of at most ε. Here the truth stays far below the bound, since many small random steps blur both clouds. Self-check 4 has a case that nearly reaches it.', t => go(t, L, 4, 0.5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: curiosity about noise, curiosity about ignorance
  (function screen() {
    const s = new Scene('#s-screen', { height: 480 }), B = D.bonus, E = D.explore.pool;
    const ax = (y, lab, top, yt) => F.axes({ x: 80, y, w: 440, h: 118, xr: [0, 8], yr: [0, top], xt: [0, 1, 2, 3, 4, 5, 6, 7, 8], yt, fx: v => String([0, 1, 2, 4, 8, 16, 32, 64, 128][v]), fy: v => v.toFixed(1), ylab: lab });
    const A1 = ax(150, 'surprise', 2.5, [0, 1, 2]), A2 = ax(312, 'disagreement', 0.75, [0, 0.3, 0.6]);
    const pts = (k, j) => B[k].map((q, i) => [i, q[j]]);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      for (let c = 0; c < 10; c++) panel(ctx, 250 + 44 * c, 34, 40, 40, { color: c === 2 ? K.hi : K.state, radius: 4 });
      tx(ctx, 'start', 250 + 44 * 2 + 20, 88, { size: 13, color: K.hi }); tx(ctx, 'ten cells; a move fails with chance 0.1', 600, 88, { size: 13 });
      panel(ctx, 110, 24, 104, 60, { color: K.bad, fill: K.bad }); tx(ctx, 'screen', 162, 42, { size: 14, color: K.bad }); [0, 1, 2, 3].forEach(i => rect(ctx, 126 + 20 * i, 56, 12, 16, [C.BLUE, C.GOLD, C.GREEN, C.PINK][i], 0.85));
      vec(ctx, 246, 54, 218, 54, C.GREY_B);
      fade(ctx, G(p, 1), () => {
        A1.draw(ctx); F.polyline(ctx, A1, pts('screen', 1), K.bad, { dots: true }); F.polyline(ctx, A1, pts('corridor', 1), K.state, { dots: true });
        tx(ctx, 'screen: stays at ln 4 = 1.39', A1.X(5.7), A1.Y(1.8), { size: 13.5, color: K.bad }); tx(ctx, 'corridor', A1.X(5), A1.Y(0.95) + 4, { size: 13.5, color: K.state });
      });
      fade(ctx, G(p, 2), () => {
        A2.draw(ctx); F.polyline(ctx, A2, pts('screen', 2), K.bad, { dots: true }); F.polyline(ctx, A2, pts('corridor', 2), K.state, { dots: true });
        tx(ctx, 'both fall to 0', A2.X(6), A2.Y(0.2), { size: 13.5, color: C.WHITE });
        tx(ctx, 'visits to the place', 300, 464, { size: 13.5 });
      });
      panel(ctx, 566, 116, 380, 330, { color: C.GREY_D });
      const row = (i, w, c = C.GREY_A, o = {}) => tx(ctx, w, 586, 146 + 26 * i, Object.assign({ size: 14.5, align: 'left', color: c }, o));
      fade(ctx, W(p, 0), () => { row(0, 'The task: learn the transition model.', C.WHITE); row(1, 'There is no reward.'); row(3, 'Left of the first cell stands a screen that'); row(4, 'shows one of four pictures at random,'); row(5, 'again and again, for as long as you stay.'); });
      fade(ctx, W(p, 1), () => { row(0, 'bonus 1: surprise', C.WHITE, { bold: true }); row(1, 'the entropy of the predicted next state'); row(3, 'It is high where the model has seen little.'); row(4, 'It is also high where the world is random,'); row(5, 'however long you have watched.', K.bad); });
      fade(ctx, W(p, 2), () => { row(0, 'bonus 2: disagreement', C.WHITE, { bold: true }); row(1, 'Keep five models, each with its own start'); row(2, 'and its own resampling of the data.'); row(4, 'entropy of their average'); row(5, 'minus their average entropy'); row(7, 'What is left is what more data can remove.', K.val); });
      fade(ctx, G(p, 3), () => {
        tx(ctx, 'share of 800 steps spent at the screen', 756, 146, { size: 14, color: C.WHITE });
        [['surprise', E.surprise.tv, K.bad], ['disagreement', E.disagree.tv, K.val], ['random moves', E.random.tv, C.GREY_B]].forEach(([w, v, c], i) => { const y = 178 + 30 * i; tx(ctx, w, 684, y, { size: 14, align: 'right' }); rect(ctx, 692, y - 8, 180 * v, 16, c); mono(ctx, v.toFixed(2), 700 + 180 * v, y, { size: 14, align: 'left', color: c }); });
      });
      fade(ctx, G(p, 4), () => {
        tx(ctx, 'error of the learned model after 800 steps', 756, 296, { size: 14, color: C.WHITE });
        [['surprise', E.surprise.err[5], K.bad], ['disagreement', E.disagree.err[5], K.val], ['random moves', E.random.err[5], C.GREY_B]].forEach(([w, v, c], i) => { const y = 328 + 30 * i; tx(ctx, w, 684, y, { size: 14, align: 'right' }); rect(ctx, 692, y - 8, 700 * v, 16, c); mono(ctx, v.toFixed(3), 700 + 700 * v, y, { size: 14, align: 'left', color: c }); });
      });
    }, { st: 0 });
    s.step('How should an agent collect data for its model when there is no reward to follow? Here is a corridor with a trap for the curious: a screen that shows random pictures.');
    s.step('One idea is to go where the next state is hard to predict. In an ordinary cell this **surprise** falls with every visit. At the screen it stays near 1.39, the entropy of four equal chances.', t => go(t, L, 1));
    s.step('A better question is how much the models of an ensemble **disagree**. At the screen all five soon agree that it is random. Nothing is left to learn there, and the bonus falls to 0 like everywhere else.', t => go(t, L, 2));
    s.step('Let each agent plan in its learned model for its bonus. The surprise seeker spends 89 percent of its time at the screen, the disagreement seeker 29 percent. The screen’s pictures are 4 of the 14 states, or 29 percent of them.', t => go(t, L, 3));
    s.step('After 800 steps the disagreement seeker has the best model of the whole world and the surprise seeker the worst, worse than an agent that moves at random. Means over 200 runs.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ the maze, shared by Scenes 10, 12, 13 and 15
  const MZ = D.maze, IX = {};
  MZ.free.forEach(([r, c], i) => { IX[`${r},${c}`] = i; });
  const DIR = ['U', 'D', 'L', 'R'];
  // o: { v, color, range, d (decimals), pi, hi, goal: [r, c], wall, text: false }
  function maze(ctx, x, y, cell, o) {
    const id = (r, c) => IX[`${r},${c}`];
    F.grid(ctx, { x, y, cell, rows: 5, cols: 5, wall: (r, c) => id(r, c) === undefined, value: (r, c) => o.v[id(r, c)], range: o.range, color: o.color, hi: o.hi, size: o.size ?? 13, text: o.text === false ? null : (r, c) => num(o.v[id(r, c)], o.d ?? 2) });
    if (o.goal) panel(ctx, x + o.goal[1] * cell + 3, y + o.goal[0] * cell + 3, cell - 6, cell - 6, { color: K.rew, width: 2.6, radius: 4 });
    if (o.pi) MZ.free.forEach(([r, c], i) => o.pi[i].forEach((q, a) => {
      if (q < 0.01) return;
      const [ux, uy] = { U: [0, -1], D: [0, 1], L: [-1, 0], R: [1, 0] }[DIR[a]], some = o.pi[i].filter(z => z > 0.01).length, all = some === 4;
      const cx = x + (c + 0.5) * cell + (some > 1 && !all ? (uy ? -14 : 10) : 0), cy = y + (r + 0.8) * cell;   // below the number; two arrows stand side by side
      if (all) { if (a === 0) tx(ctx, '?', cx, cy, { size: 15, color: K.bad, bold: true }); } else vec(ctx, cx - 11 * ux, cy - 9 * uy, cx + 11 * ux, cy + 9 * uy, K.act, { width: 2.4, head: 8 });
    }));
    if (o.wall) seg(ctx, x + 4 * cell, y + 3 * cell, x + 4 * cell, y + 5 * cell, K.bad, { width: 6, cap: 'butt' });
  }

  // ------------------------------------------------------------------ Scene 10: general value functions
  (function gvf() {
    const s = new Scene('#s-gvf', { height: 440 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), g = ['0.9', '0.5', '0.99', '0.9', '0.9'][k], left = k < 3 ? MZ.col : MZ.free.map(([r, c]) => +(r === 0 && c === 4));
      tx(ctx, 'the question: a cumulant', 200, 34, { size: 15, color: K.rew }); tx(ctx, `the answer, γ = ${g}`, 580, 34, { size: 15, color: K.val });
      maze(ctx, 50, 60, 60, { v: left, color: K.rew, range: [0, 1], d: 0 });
      vec(ctx, 362, 210, 416, 210, C.GREY_B);
      if (k < 3) maze(ctx, 430, 60, 60, { v: MZ.gvf[g], color: K.val, range: [0, 1] }); else maze(ctx, 430, 60, 60, { v: MZ.VA, color: K.val, range: [0, 2.2] });
      panel(ctx, 752, 60, 194, 300, { color: C.GREY_D });
      const T = [['Collect 1 for every', 'arrival in the right', 'column.', '', 'Walk at random.', '', 'Answers are times', '(1 − γ): a share of', 'the time ahead.'], ['γ = 0.5 looks about', 'two steps ahead.', '', 'Far cells answer 0.'], ['γ = 0.99 looks about', '100 steps ahead.', '', 'The answers approach', 'the long-run share', '5/22 = 0.23.'], ['Now collect 1 for', 'every arrival in the', 'top right corner.', '', 'This is an ordinary', 'value function, not', 'scaled by 1 − γ.'], ['One such question', 'for every cell:', '22 cumulants,', '22 answers in', 'each cell.', '', 'That table is the', 'successor', 'representation.']][k];
      T.forEach((w, i) => tx(ctx, w, 766, 86 + 25 * i, { size: 14, align: 'left' }));
      tx(ctx, 'grey: a wall inside the maze. A move into a wall leaves you where you are.', 480, 404, { size: 13.5 });
    }, { st: 0 });
    s.step('A value function predicts a discounted sum of rewards. Nothing in Bellman’s equation says that the summed signal must be a reward. Here it is 1 on arrival in the right column. The answer: which share of the time ahead a random walker will spend there.');
    s.step('The discount is part of the question. With γ = 0.5 only the next few steps count, and most cells answer 0.', t => go(t, L, 1, 0.4));
    s.step('With γ = 0.99 the horizon is long, the start matters less, and all cells move toward the same number.', t => go(t, L, 2, 0.4));
    s.step('If the signal is the reward, the answer is the value function of the policy. Reward 1 in the corner, γ = 0.9.', t => go(t, L, 3, 0.4));
    s.step('Ask the question “will I arrive here?” once for each cell. These 22 predictions contain all the others, as the next scenes show.', t => go(t, L, 4, 0.4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: the successor representation of three states
  (function small() {
    const s = new Scene('#s-sr', { height: 470 });
    const P3 = [[80, 120], [230, 120], [380, 120]], PART = D.small.parts, fr = (a, b) => (a === 0 ? '0' : a === b * 2 ? '2' : `${a}/${b}`);
    const M7 = [[2, 8, 4], [4, 2, 8], [0, 0, 14]], T = [['0', '1', '0'], ['½', '0', '½'], ['0', '0', '1']];
    const mat = (ctx, x, y, rows, color, hot) => { rows.forEach((row, i) => row.forEach((v, j) => { panel(ctx, x + 74 * j, y + 46 * i, 68, 40, { color: hot && hot(i, j) ? K.hi : C.GREY_D, radius: 4, width: hot && hot(i, j) ? 2.4 : 1.2 }); mono(ctx, v, x + 74 * j + 34, y + 46 * i + 20, { size: 15, color }); })); ['s_{0}', 's_{1}', 's_{2}'].forEach((w, i) => { math(ctx, w, x - 20, y + 46 * i + 20, { color: K.state }); math(ctx, w, x + 74 * i + 34, y - 14, { color: K.state }); }); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      link(ctx, ...P3[0], ...P3[1], { bend: 14, color: K.model, label: '1' }); link(ctx, ...P3[1], ...P3[0], { bend: 14, color: K.model, label: '½' }); link(ctx, ...P3[1], ...P3[2], { color: K.model, label: '½' });
      ctx.save(); ctx.strokeStyle = K.model; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(412, 120, 17, -2.3, 2.3); ctx.stroke(); ctx.restore(); mono(ctx, '1', 442, 120, { size: 13, color: K.model });
      P3.forEach(([x, y], i) => node(ctx, x, y, `s_{${i}}`));
      tx(ctx, 'γ = ½', 230, 40, { size: 15 });
      tx(ctx, 'T, one step', 172, 222, { size: 14, color: K.model }); mat(ctx, 64, 262, T, K.model, k === 1 ? (i => i === 0) : null);
      fade(ctx, G(p, 1) * (1 - G(p, 3)), () => {
        tx(ctx, 'row s_{0}: discounted arrivals', 700, 40, { size: 15 });
        ['s_{0}', 's_{1}', 's_{2}'].forEach((w, i) => math(ctx, w, 664 + 96 * i, 74, { color: K.state }));
        const n = k <= 1 ? 1 : 4;
        PART.slice(0, n).forEach((row, i) => { tx(ctx, i ? `${i + 1} steps` : '1 step', 610, 110 + 38 * i, { size: 14, align: 'right' }); row.forEach((v, j) => mono(ctx, v.toFixed(3), 664 + 96 * j, 110 + 38 * i, { size: 15, color: K.model })); });
        fade(ctx, G(p, 2), () => { tx(ctx, 'all steps', 610, 276, { size: 14, align: 'right', color: K.hi }); ['2/7', '8/7', '4/7'].forEach((w, j) => mono(ctx, w, 664 + 96 * j, 276, { size: 16, color: K.hi })); });
      });
      fade(ctx, G(p, 3), () => {
        tx(ctx, 'M = T (I − γT)^{−1}', 640, 40, { size: 16, color: K.model }); mat(ctx, 530, 86, M7.map(r => r.map(v => fr(v, 7))), K.model, k === 3 ? null : null);
        fade(ctx, W(p, 3), () => { tx(ctx, 'sum', 800, 72, { size: 14 }); [0, 1, 2].forEach(i => mono(ctx, '2', 800, 106 + 46 * i, { size: 16, color: C.WHITE })); tx(ctx, 'every row sums to 1 + ½ + ¼ + … = 1/(1 − γ) = 2', 700, 268, { size: 14 }); });
        fade(ctx, G(p, 4), () => {
          tx(ctx, 'R', 800, 72, { size: 15, color: K.rew }); (k >= 5 ? ['−1', '3', '0'] : ['0', '0', '1']).forEach((w, i) => mono(ctx, w, 800, 106 + 46 * i, { size: 16, color: K.rew }));
          tx(ctx, 'V = M R', 896, 72, { size: 15, color: K.val }); (k >= 5 ? ['22/7', '2/7', '0'] : ['4/7', '8/7', '2']).forEach((w, i) => mono(ctx, w, 896, 106 + 46 * i, { size: 16, color: K.val }));
          tx(ctx, k >= 5 ? 'V(s_{0}) = (2·(−1) + 8·3 + 4·0) / 7 = 22/7' : 'V(s_{0}) = 4/7: arrivals in s_{2}, each worth 1', 720, 268, { size: 14.5, color: K.val });
        });
      });
      const foot = (w, c = C.GREY_A) => tx(ctx, w, 720, 360, { size: 14.5, color: c });
      fade(ctx, W(p, 1), () => foot('one step from s_{0} always arrives in s_{1}'));
      fade(ctx, W(p, 2), () => foot('a step at time t counts γ^{t}: 1, then ½, then ¼'));
      fade(ctx, W(p, 5), () => foot('a new reward costs one matrix product, and nothing is relearned'));
    }, { st: 0 });
    s.step('Three states and one fixed policy. The purple numbers are its transition probabilities. From s_{2} the walk never leaves.');
    s.step('Start in s_{0} and count arrivals. The first step arrives in s_{1} for sure, so after one step the row reads 0, 1, 0. This is the first row of T.', t => go(t, L, 1));
    s.step('Add later steps, each for half as much as the one before. The sums settle at 2/7, 8/7 and 4/7: the expected discounted number of arrivals in each state.', t => go(t, L, 2));
    s.step('For all starts at once this is a matrix, M = T + γT^{2} + γ^{2}T^{3} + …, and the geometric series sums to T(I − γT)^{−1}. A step always arrives somewhere, so each row sums to 1/(1 − γ).', t => go(t, L, 3));
    s.step('Multiply by a reward for arriving, and out comes the value function: V = M R. With reward 1 in s_{2} it is 4/7, 8/7 and 2.', t => go(t, L, 4));
    s.step('Change the reward to 3 for s_{1} and −1 for s_{0}. The matrix stays, and one product gives the new values.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 12: reuse, and how much the old policy matters
  (function reuse() {
    const s = new Scene('#s-reuse', { height: 500 }), cell = 72, A = [0, 4], B = [4, 4], ag = [3, 0];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), y = 58;
      const lt = [
        ['from the yellow cell: arrivals, random walk', { v: MZ.rowU, color: K.model, range: [0, 1.5], hi: ag }], ['from the yellow cell: arrivals, random walk', { v: MZ.rowU, color: K.model, range: [0, 1.5], hi: ag }],
        ['from the yellow cell: arrivals, random walk', { v: MZ.rowU, color: K.model, range: [0, 1.5], hi: ag }], ['from the yellow cell: arrivals, random walk', { v: MZ.rowU, color: K.model, range: [0, 1.5], hi: ag }],
        ['arrivals, best policy for the old goal', { v: MZ.rowA, color: K.model, range: [0, 1.5], hi: ag }], ['arrivals, best policy for the old goal', { v: MZ.rowA, color: K.model, range: [0, 1.5], hi: ag }]][k];
      const rt = [['V of the random walk', { v: MZ.VA, color: K.val, range: [0, 2.2], goal: A }], ['V of the random walk, new goal', { v: MZ.VB, color: K.val, range: [0, 2.2], goal: B }],
        ['greedy on those values', { v: MZ.VB, color: K.val, range: [0, 2.2], goal: B, pi: MZ.pi_random }], ['value of the greedy policy', { v: MZ.once_random, color: K.val, range: [0, 10], goal: B }],
        ['V of the old best policy, new goal', { v: MZ.keep_piA, color: K.val, range: [0, 2.2], goal: B }], ['greedy on those values', { v: MZ.once_piA, color: K.val, range: [0, 10], goal: B, pi: MZ.pi_piA }]][k];
      tx(ctx, lt[0], 220, 34, { size: 14.5, color: K.model }); maze(ctx, 40, y, cell, lt[1]);
      tx(ctx, 'times R', 440, 216, { size: 14, color: K.rew }); vec(ctx, 412, 238, 468, 238, C.GREY_B);
      tx(ctx, rt[0], 660, 34, { size: 14.5, color: K.val }); maze(ctx, 480, y, cell, rt[1]);
      const txt = [['reward 1 for', 'arriving in', 'the gold cell'], ['same M,', 'new R'], ['arrows: best', 'action by', 'R(s′) + γV(s′)'], ['mean 7.42', 'best 7.42'], ['mean 0.04', '', 'most cells', 'see nothing'], ['mean 4.73', 'best 7.42', '', '? : all four', 'actions look', 'worth 0']][k];
      txt.forEach((w, i) => tx(ctx, w, 852, 120 + 24 * i, { size: 14, align: 'left', color: /mean|best \d/.test(w) ? K.val : C.GREY_A }));
      tx(ctx, k === 2 || k === 5 ? (k === 2 ? 'numbers on the right: V of the random walk. γ = 0.9.' : 'numbers on the right: value of the greedy policy, with even odds where all actions tie. γ = 0.9.') : 'γ = 0.9. “mean” is the average over the 22 cells.', 480, 462, { size: 13.5 });
    }, { st: 0 });
    s.step('The maze of the survey’s Figure 4.10, without an end. Left, one row of M for the random walk: discounted arrivals in each cell, starting from the yellow one. Times a reward for arriving in the corner, the whole M gives the values on the right.');
    s.step('The goal moves to the other corner. M knows nothing about goals, so it is still right. One product with the new reward gives the new values, exactly.', t => go(t, L, 1, 0.4));
    s.step('These are the values of a random walk, and a random walk is a poor player. But they rank the cells. Act greedily on them: one step of policy improvement.', t => go(t, L, 2, 0.4));
    s.step('The result happens to be the best policy, for this goal and for each of the 22 cells as the goal. That is a gift of this maze with a single goal. With two rewards of different size, 4 cells lose something.', t => go(t, L, 3, 0.4));
    s.step('Now suppose that M was learned for the best policy for the old goal. It passes the new corner only on some ways along the bottom row. Its values for the new goal are correct, and 18 of 22 are 0. (Ties are shared evenly between the moves.)', t => go(t, L, 4, 0.4));
    s.step('Greedy improvement is blind in 12 cells, where every action looks worth 0. The mean value is 4.73 where 7.42 is possible. Under 302 rules that give each tie to a single move, the mean ran from 1.36 to 5.29. An SR is about the policy it was learned for, and its use for others depends on where that policy goes.', t => go(t, L, 5, 0.4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 13: when the world changes
  (function stale() {
    const s = new Scene('#s-stale', { height: 470 }), cell = 66, A = [0, 4];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), V = [MZ.wallOld, MZ.wallOld, MZ.wallNow, MZ.wallOpt][k];
      tx(ctx, ['M R before the change', 'M R, with the old M', 'true value of the old policy', 'best policy in the new maze'][k], 295, 32, { size: 15.5, color: K.val });
      maze(ctx, 130, 56, cell, { v: V, color: K.val, range: [0, 10], goal: A, wall: k > 0, hi: k > 0 ? [3, 3] : null });
      const x0 = 560;
      panel(ctx, x0, 56, 380, 330, { color: C.GREY_D });
      const row = (i, w, c = C.GREY_A, o = {}) => tx(ctx, w, x0 + 20, 88 + 27 * i, Object.assign({ size: 14.5, align: 'left', color: c }, o));
      fade(ctx, W(p, 0), () => { row(0, 'Policy: the best one for the gold corner.', C.WHITE); row(1, 'Ties are shared evenly.'); row(3, 'mean over cells  7.42', K.val, { font: 'mono' }); });
      fade(ctx, W(p, 1), () => { row(0, 'A wall (red) closes two passages.', K.bad); row(2, 'yellow cell, old M:  7.29', K.val, { font: 'mono' }); row(3, 'mean over cells:     7.42', K.val, { font: 'mono' }); row(5, 'M was summed over old steps.'); row(6, 'It cannot say which of its entries'); row(7, 'went through the closed passage.'); });
      fade(ctx, W(p, 2), () => { row(0, 'The old policy still pushes to the right.', C.WHITE); row(2, 'yellow cell, truth:  0.00', K.val, { font: 'mono' }); row(3, 'mean over cells:     5.43', K.val, { font: 'mono' }); row(5, 'M has to be learned again,'); row(6, 'and so does the policy.'); });
      fade(ctx, W(p, 3), () => { row(0, 'The way around over the top.', C.WHITE); row(2, 'yellow cell, best:   3.87', K.val, { font: 'mono' }); row(3, 'mean over cells:     6.83', K.val, { font: 'mono' }); row(5, 'A one-step model has four wrong entries,'); row(6, 'one for each blocked move, and corrects each'); row(7, 'at the first bump. Then it must plan again.'); });
      tx(ctx, 'reward 1 for every arrival in the gold cell, γ = 0.9', 295, 420, { size: 13.5 });
    }, { st: 0 });
    s.step('The other kind of change. The policy walks to the gold corner, and M was learned for it. M times the reward gives these values.');
    s.step('A wall is built between the last two columns, in the two bottom rows. The old M still promises 7.29 in the yellow cell, by a way that no longer exists.', t => go(t, L, 1, 0.5));
    s.step('The truth for the old policy: it walks into the wall for ever. Cells left of the wall that always go right are worth 0. The mean of 5.43 depends on how ties are broken (5.26 to 5.72 under 302 other rules).', t => go(t, L, 2, 0.5));
    s.step('The best policy goes around over the top and is worth 3.87 there. A new reward is a cheap change for an SR, and a new wall is an expensive one, because M mixes all steps into one number.', t => go(t, L, 3, 0.5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 14: generalized policy improvement
  (function gpi() {
    const s = new Scene('#s-gpi', { height: 500 }), Z = D.gpi, cell = 72, X0 = 40, Y0 = 60;
    const P = c => [X0 + (c % 5 + 0.5) * cell, Y0 + (Math.floor(c / 5) + 0.5) * cell];
    const route = (ctx, r, color, off = 0) => { for (let i = 1; i < r.length; i++) { const [a, b] = P(r[i - 1]), [c, d] = P(r[i]); vec(ctx, a + off, b + off, c + off, d + off, color, { width: 3.4, head: 10 }); } if (r.length === 1) { const [a, b] = P(r[0]); panel(ctx, a - 26, b - 26, 52, 52, { color, width: 3.4 }); } };
    const floor = ctx => {
      F.grid(ctx, { x: X0, y: Y0, cell, rows: 5, cols: 5 });
      Z.items.forEach(([[r, c], kind]) => { const [x, y] = P(5 * r + c); if (kind === 0) { dot(ctx, x + 20, y - 20, K.rew, 9); } else rect(ctx, x + 13, y - 30, 13, 20, K.state, 0.95); });
      dot(ctx, ...P(0), C.WHITE, 6);
    };
    const one = w => Z.one[`(${w})`];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), O = [null, null, null, one('1, 1'), one('1, 1'), one('1, -1'), one('-1, -1')][k];
      floor(ctx);
      tx(ctx, ['apples (gold) and milk (blue)', 'the apple policy', 'the milk policy', 'GPI for the new task', 'the best route for the new task', 'GPI: apples yes, milk no', 'GPI: neither is wanted'][k], 220, 34, { size: 15.5, color: C.WHITE });
      if (k === 1) route(ctx, Z.routes[0], K.act); if (k === 2) route(ctx, Z.routes[1], K.act);
      if (k === 3 || k === 5 || k === 6) route(ctx, O.rg, K.pol); if (k === 4) route(ctx, O.rb, K.hi);
      const x0 = 450;
      panel(ctx, x0, 60, 494, 150, { color: C.GREY_D });
      tx(ctx, 'known from two old tasks', x0 + 18, 84, { size: 14, align: 'left' }); tx(ctx, 'apples', x0 + 330, 84, { size: 14, color: K.rew }); tx(ctx, 'milk', x0 + 430, 84, { size: 14, color: K.state });
      [['ψ of the apple policy', [1.81, 0], 1], ['ψ of the milk policy', [0, 1.431], 2]].forEach(([w, v, from], i) => fade(ctx, k >= 3 ? 1 : G(p, from), () => { tx(ctx, w, x0 + 18, 122 + 40 * i, { size: 14.5, align: 'left', color: K.model }); v.forEach((q, j) => mono(ctx, q.toFixed(3), x0 + 330 + 100 * j, 122 + 40 * i, { size: 15, color: K.model })); }));
      fade(ctx, k >= 3 ? 1 : 0, () => {
        const w = [[1, 1], [1, 1], [1, -1], [-1, -1]][k - 3] || [1, 1];
        panel(ctx, x0, 226, 494, 206, { color: C.GREY_D });
        tx(ctx, 'new task', x0 + 18, 252, { size: 14, align: 'left' }); mono(ctx, `w = (${num(w[0], 0)}, ${num(w[1], 0)})`, x0 + 476, 252, { size: 15, align: 'right', color: K.rew });
        const top = 2.8, bar = (y, name, v, c) => { const z = x0 + 316, sc = 38; tx(ctx, name, x0 + 18, y, { size: 14.5, align: 'left' }); rect(ctx, Math.min(z, z + sc * v), y - 8, Math.abs(sc * v), 16, c); mono(ctx, num(v, 3), x0 + 476, y, { size: 14.5, align: 'right', color: c }); };
        seg(ctx, x0 + 316, 274, x0 + 316, 420, C.GREY_C, { width: 1.2 });
        bar(290, 'apple policy, ψ · w', O ? O.old[0] : 0, K.val); bar(326, 'milk policy, ψ · w', O ? O.old[1] : 0, K.val); bar(362, 'GPI', O ? O.gpi : 0, K.pol); bar(398, 'best possible', O ? O.best : 0, K.hi);
      });
      fade(ctx, W(p, 0), () => { tx(ctx, 'An item counts once, when you step on it, and is then gone.', x0 + 18, 122, { size: 14.5, align: 'left' }); tx(ctx, 'ψ counts discounted items ahead, γ = 0.9.', x0 + 18, 150, { size: 14.5, align: 'left' }); tx(ctx, 'A task is a price for each kind: reward = w · (items).', x0 + 18, 178, { size: 14.5, align: 'left' }); });
      tx(ctx, 'white dot: the start', 220, 452, { size: 13.5 });
    }, { st: 0 });
    s.step('Two apples and two bottles of milk on a floor. The features ϕ say which kind of item a step picks up. The **successor features** ψ of a policy are the discounted numbers of apples and of bottles that it will collect.');
    s.step('Task one pays for apples only. Its best policy collects both apples and no milk: ψ = (1.81, 0) at the start. After the last apple it stays where it is.', t => go(t, L, 1, 0.4));
    s.step('Task two pays for milk only. ψ = (0, 1.431). This policy stays at the second bottle.', t => go(t, L, 2, 0.4));
    s.step('A new task pays 1 for each. The old policies earn 1.81 and 1.431. **GPI** rates every action by the better of the two old policies and takes the best action, anew in each state. It collects apple, bottle, apple, bottle and earns 2.442.', t => go(t, L, 3, 0.4));
    s.step('The best route earns 2.655. It takes both apples first and then the bottles. After one apple GPI leaves for the milk, because it compares “the second apple and then nothing” (0.9) with “both bottles and then nothing” (1.288). No old policy knows the plan “apple, then bottles”, worth 1.839.', t => go(t, L, 4, 0.4));
    s.step('Apples count 1 and milk −1. The apple policy happens to avoid all milk, so it is already optimal, and GPI follows it.', t => go(t, L, 5, 0.4));
    s.step('If both are unwanted, both old policies lose. GPI stays where it is and earns 0, the optimum. By its reckoning something bad will be collected later on. It puts that off by one step, again and again.', t => go(t, L, 6, 0.4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 15: the slow mode
  (function slow() {
    const s = new Scene('#s-slow', { height: 430 }), v = MZ.slow, cell = 64;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), x = 70, y = 50;
      MZ.free.forEach(([r, c], i) => { rect(ctx, x + c * cell + 2, y + r * cell + 2, cell - 4, cell - 4, v[i] >= 0 ? K.val : K.adv, 0.08 + 2.4 * Math.abs(v[i])); mono(ctx, num(v[i]), x + (c + 0.5) * cell, y + (r + 0.5) * cell, { size: 13.5, color: C.WHITE }); });
      [1, 2, 3].forEach(c => rect(ctx, x + c * cell + 2, y + 2 * cell + 2, cell - 4, cell - 4, C.GREY_D, 1));
      if (k === 2) { panel(ctx, x + 2 * cell, y, cell, cell, { color: K.hi, width: 3, radius: 4 }); panel(ctx, x + 2 * cell, y + 4 * cell, cell, cell, { color: K.hi, width: 3, radius: 4 }); }
      const x0 = 460;
      panel(ctx, x0, 50, 480, 320, { color: C.GREY_D });
      const row = (i, w, c = C.GREY_A, o = {}) => tx(ctx, w, x0 + 20, 84 + 28 * i, Object.assign({ size: 14.5, align: 'left', color: c }, o));
      fade(ctx, W(p, 0), () => { row(0, 'T v = 0.965 v', C.WHITE, { font: 'mono', size: 16 }); row(2, 'the second eigenvector of the random walk'); row(3, 'green: above the inner wall, pink: below'); row(5, 'After a step the mean of v shrinks by 0.965.'); row(6, 'No other pattern with mean 0 fades as slowly.'); });
      fade(ctx, W(p, 1), () => { row(0, 'M v = 0.965 / (1 − 0.9 · 0.965) v = 7.32 v', C.WHITE, { font: 'mono', size: 15 }); row(2, 'same vectors, larger numbers'); row(4, 'Laplacian (4.90): L v = (1 − 0.965) v', C.WHITE, { font: 'mono', size: 14 }); row(6, 'The order is reversed: slow for T and M'); row(7, 'is small for L.'); });
      fade(ctx, W(p, 2), () => { row(0, 'highest and lowest entry: ±0.26', C.WHITE); row(2, 'steps to see all 22 cells, on average', C.GREY_A); row(3, 'random walk            249', C.WHITE, { font: 'mono' }); row(4, 'with the shortcut      216', K.val, { font: 'mono' }); row(6, 'The survey calls a skill that joins'); row(7, 'the two ends a covering option.'); });
    }, { st: 0 });
    s.step('One pattern in the maze is special. Under the random walk its mean fades by a factor 0.965 per step, more slowly than any other pattern with mean 0. It separates the top from the bottom.');
    s.step('M is built from powers of T, so it has the same eigenvectors. So has the graph Laplacian of the survey’s Section 4.5.5, here because the random walk is symmetric. Self-prediction found the same kind of vector in Scene 6.', t => go(t, L, 1));
    s.step('Join the two ends of the pattern by a two-way shortcut. Among 231 pairs of cells next to a wall, this pair shortens the random walker’s mean way between cells the most, from 78 steps to 62. Seeing the whole maze from the lower left then takes 216 steps instead of 249, on average over 8,000 walks.', t => go(t, L, 2));
    s.done();
  })();
})();
