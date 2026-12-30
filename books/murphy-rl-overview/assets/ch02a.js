/* Murphy RL overview, Chapter 2 (first half): the animated scenes. Numbers come from ch02a-data.js (checks/ch02a_checks.py).
 *
 * As in Chapter 1, every scene has one drawing layer whose only moving property is `st`, the step number. Each step sends `st`
 * to its own whole number: G(p, k) is 1 from step k on, W(p, k) is 1 at step k alone, and at(p, list) moves between the
 * values a quantity has at whole steps, so nothing can rest half way. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, G, W, tx, fade, seg, vec, dot, node, link, panel, lerp } = F;
  const D = window.CH02A;
  const near = p => Math.round(p.st);
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const at = (p, list) => {                                  // list[k] is the value at step k; linear in between
    const i = Math.min(list.length - 1, Math.floor(p.st)), j = Math.min(list.length - 1, i + 1);
    return lerp(list[i], list[j], p.st - Math.floor(p.st));
  };
  const math = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'mono', size: 14 }, o));
  const minus = str => String(str).replace('-', '−');
  const f3 = v => minus(v.toFixed(3)), f2 = v => minus((Math.abs(v) < 0.005 ? 0 : v).toFixed(2));
  const signed = v => (v > 0 ? '+' : '') + f3(v);
  const star = (ctx, x, y, r, color) => {
    ctx.save(); ctx.fillStyle = color; ctx.beginPath();
    for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, q = i % 2 ? r * 0.42 : r; ctx.lineTo(x + q * Math.cos(a), y + q * Math.sin(a)); }
    ctx.closePath(); ctx.fill(); ctx.restore();
  };
  const cross = (ctx, x, y, r, color) => { seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 }); seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 }); };

  // The survey's column (Figure 2.1): rows 0 = top exit, 1..3 = s1..s3, 4 = bottom exit.
  const NAMES = ['S_{T1}', 's_{1}', 's_{2}', 's_{3}', 'S_{T2}'];
  function column(ctx, x, y, w, h, o = {}) {
    NAMES.forEach((name, i) => {
      const yy = y + i * h, end = i === 0 || i === 4, on = o.hi === i;
      panel(ctx, x, yy + 2, w, h - 4, { color: on ? K.hi : end ? C.GREY_C : K.state, width: on ? 3 : 1.5, fill: end ? C.GREY_C : K.state, fillAlpha: 0.1, radius: 4 });
      const val = !end && o.vals ? f3(o.vals[i - 1]) : null;
      math(ctx, name, end || val ? x + 24 : x + w / 2, yy + h / 2, { size: 16 });
      if (i === 0) cross(ctx, x + w - 24, yy + h / 2, 7, K.bad);
      if (i === 4) star(ctx, x + w - 24, yy + h / 2, 11, K.rew);
      if (val) mono(ctx, val, x + w - 34, yy + h / 2, { color: K.val });
    });
  }
  // A walk unrolled in time beside the column: states is a list of rows. now = index of the lit transition, or null.
  function unroll(ctx, X, Y, states, rewards, o = {}) {
    for (let i = 1; i <= 3; i++) seg(ctx, X(0) - 14, Y(i), X(states.length - 1) + 14, Y(i), K.grid, { width: 1 });
    states.forEach((s, t) => {
      if (t < states.length - 1) {
        const on = o.now === t || (o.nows && o.nows.includes(t));
        link(ctx, X(t), Y(s), X(t + 1), Y(states[t + 1]), { r1: 15, r2: states[t + 1] % 4 ? 15 : 13, color: on ? K.hi : C.GREY_B, width: on ? 3 : 2 });
      }
    });
    states.forEach((s, t) => {
      if (s === 4) star(ctx, X(t), Y(s), 12, K.rew);
      else if (s === 0) cross(ctx, X(t), Y(s), 8, K.bad);
      else node(ctx, X(t), Y(s), NAMES[s], { r: 15, size: 14 });
    });
    rewards.forEach((rw, t) => {
      mono(ctx, String(rw), (X(t) + X(t + 1)) / 2, o.ry, { color: K.rew, size: 15 });
    });
    if (o.rlabel) tx(ctx, o.rlabel, X(0) - 34, o.ry, { color: K.rew, align: 'right' });
  }
  // A horizontal bar from a zero line at x, one unit = scale pixels.
  function hbar(ctx, x, y, v, scale, color, label, o = {}) {
    const w = v * scale, h = o.h ?? 20;
    ctx.save(); ctx.globalAlpha *= 0.75; ctx.fillStyle = color; ctx.fillRect(Math.min(x, x + w), y - h / 2, Math.abs(w), h); ctx.restore();
    if (label != null) mono(ctx, label, w >= 0 ? x + w + 8 : x + w - 8, y, { align: w >= 0 ? 'left' : 'right', color, size: o.size ?? 14 });
  }

  // ------------------------------------------------------------------ Scene 1: return, V, Q, Adv
  (function values() {
    const s = new Scene('#s-values', { height: 450 });
    const V = D.values, X = t => 270 + 80 * t, Y = i => 82 + 60 * i;
    const COL = { up: 300, down: 400, v: 510, au: 640, ad: 750 };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      column(ctx, 60, 52, 130, 60, { hi: k === 1 || k === 2 ? 2 : null, vals: k >= 2 ? V.v : null });
      fade(ctx, W(p, 0), () => {
        for (let i = 1; i <= 3; i++) {
          vec(ctx, 215, Y(i) - 4, 215, Y(i) - 26, K.act); vec(ctx, 215, Y(i) + 4, 215, Y(i) + 26, K.act);
          tx(ctx, '½', 236, Y(i) - 15, { color: K.pol, size: 17 }); tx(ctx, '½', 236, Y(i) + 15, { color: K.pol, size: 17 });
        }
        const T = ['Three cells and two exits.', 'An action moves one cell up or down.', 'Entering the bottom exit pays 1.', 'Every other move pays 0.', 'The policy π here: a fair coin in every cell.', 'The discount factor: γ = 0.9.'];
        T.forEach((l, i) => tx(ctx, l, 330, 110 + 40 * i, { align: 'left', size: 16, color: i === 4 ? K.pol : C.GREY_A }));
      });
      fade(ctx, only(p, [1, 2]), () => {
        unroll(ctx, X, Y, [2, 3, 2, 3, 4], [0, 0, 0, 1], { ry: 372, rlabel: 'reward' });
        for (let t = 0; t < 5; t++) mono(ctx, `t = ${t}`, X(t), 408, { color: C.GREY_C, size: 13 });
      });
      fade(ctx, W(p, 1), () => {
        panel(ctx, 660, 120, 270, 170, { color: K.rew, title: 'the return of this walk' });
        mono(ctx, '0 + 0.9·0 + 0.81·0', 795, 172, { size: 15 }); mono(ctx, '+ 0.729·1', 795, 200, { size: 15 });
        tx(ctx, 'G_{0} = 0.729', 795, 246, { size: 20, color: K.rew });
      });
      fade(ctx, W(p, 2), () => {
        panel(ctx, 660, 100, 270, 210, { color: K.val, title: 'averages from s_{2}' });
        mono(ctx, '10,000 random walks', 795, 148, { size: 14 });
        mono(ctx, `${V.mc[0].toFixed(3)} ± ${V.mc[1].toFixed(3)}`, 795, 176, { size: 19, color: K.rew });
        tx(ctx, '(mean ± standard error)', 795, 200, { size: 13 });
        tx(ctx, 'exact, from equation (2.11)', 795, 244, { size: 14 });
        mono(ctx, 'V(s2) = 45/119 = 0.378', 795, 274, { size: 15, color: K.val });
      });
      fade(ctx, G(p, 3), () => {
        const ups = [0, 1, 2];
        tx(ctx, 'Q_{π}(s, up)', COL.up, 78, { color: K.act, size: 15 }); tx(ctx, 'Q_{π}(s, down)', COL.down, 78, { color: K.act, size: 15 });
        ups.forEach(i => { mono(ctx, f3(V.q[i][0]), COL.up, Y(i + 1), { size: 16, color: K.val }); mono(ctx, f3(V.q[i][1]), COL.down, Y(i + 1), { size: 16, color: K.val }); });
        for (let i = 1; i <= 4; i++) seg(ctx, 240, Y(i) - 30, 820, Y(i) - 30, K.grid, { width: 1.2 });
      });
      fade(ctx, G(p, 4), () => {
        tx(ctx, '½ Q + ½ Q', COL.v, 58, { size: 14, color: K.pol }); tx(ctx, '= V_{π}(s)', COL.v, 79, { size: 15, color: K.val });
        V.v.forEach((v, i) => mono(ctx, f3(v), COL.v, Y(i + 1), { size: 16, color: K.val, bold: k === 4 }));
      });
      fade(ctx, G(p, 5), () => {
        tx(ctx, 'Adv_{π}(s, up)', COL.au, 78, { size: 15, color: K.adv }); tx(ctx, 'Adv_{π}(s, down)', COL.ad, 78, { size: 15, color: K.adv });
        V.adv.forEach((a, i) => { mono(ctx, signed(a[0]), COL.au, Y(i + 1), { size: 16, color: K.adv }); mono(ctx, signed(a[1]), COL.ad, Y(i + 1), { size: 16, color: K.adv }); });
      });
      const line = { 3: ['at s_{2}, first move down, then the coin:  0 + 0.9 · V_{π}(s_{3}) = 0.9 · 0.670 = 0.603', K.val], 4: ['at s_{2}:  ½ · 0.153 + ½ · 0.603 = 0.378', K.val], 5: ['at s_{2}:  0.603 − 0.378 = +0.225,  0.153 − 0.378 = −0.225,  average 0', K.adv] }[k];
      if (line) fade(ctx, W(p, k), () => tx(ctx, line[0], 530, 318, { size: 16, color: line[1] }));
    }, { st: 0 });
    s.step('The survey’s one-dimensional grid world, Figure 2.1. Three cells lie between two exits, and only the exit at the bottom pays. We first look at an agent that tosses a fair coin in every cell.');
    s.step('**One walk.** From s_{2} it goes down, up, down, down and reaches the star. The only reward comes at t = 3, so the return is 0.9³ = 0.729. Another walk would give another number, often 0.', t => go(t, L, 1));
    s.step('**The value** V_{π}(s) is the mean of the return over all walks from s. For s_{2}, 10,000 simulated walks average 0.375, and the exact mean is 0.378. All three values now stand in their cells.', t => go(t, L, 2));
    s.step('**The Q-function** fixes the first action and tosses the coin afterwards. Down from s_{2} lands in s_{3}, one step nearer the star, and is worth 0.603. Up is worth 0.153.', t => go(t, L, 3));
    s.step('Average the two Q-values with the policy’s own probabilities and V_{π} comes back. In s_{2}: half of 0.153 plus half of 0.603 is 0.378.', t => go(t, L, 4));
    s.step('**The advantage** is Q minus V: how much better an action is than what the policy does on average. It can have either sign, and its average under the policy is zero in every state.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: Bellman backups (Figure 2.2)
  (function bellman() {
    const s = new Scene('#s-bellman', { height: 460 });
    const B = D.bellman, root = [480, 62], act = [[270, 190], [690, 190]], leaf = [[160, 330], [380, 330], [580, 330], [800, 330]];
    const lab = ['s_{1}', 's_{3}', 's_{1}', 's_{3}'], pr = [0.8, 0.2, 0.2, 0.8], val = [B.v[0], B.v[2], B.v[0], B.v[2]];
    const A = F.axes({ x: 110, y: 50, w: 740, h: 320, xr: [0, 20], yr: [0, 1], xt: [0, 5, 10, 15, 20], yt: [0, 0.2, 0.4, 0.6, 0.8, 1], xlab: 'number of backups of every state, starting from V = 0', ylab: 'estimate of V(s_{2})' });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2, 3, 4]), () => {
        act.forEach(([x, y], a) => {
          const maxed = W(p, 4) > 0.5;
          link(ctx, ...root, x, y, { r1: 24, r2: 9, color: maxed && a === 1 ? K.hi : K.act, width: maxed && a === 1 ? 4 : 2 });
          dot(ctx, x, y, K.act, 9);
          tx(ctx, a ? 'down' : 'up', x + (a ? 24 : -24), y - 4, { size: 15, color: K.act, align: a ? 'left' : 'right' });
          if (k !== 4) tx(ctx, 'π = ½', a ? 618 : 342, 108, { color: K.pol, size: 16 });
          [0, 1].forEach(j => {
            const [lx, ly] = leaf[2 * a + j];
            link(ctx, x, y, lx, ly, { r1: 9, r2: 22, color: K.model });
            mono(ctx, `p = ${pr[2 * a + j]}`, (x + lx) / 2 + (j ? 42 : -42), 258, { color: K.model, size: 14 });
          });
        });
        leaf.forEach(([x, y], i) => node(ctx, x, y, lab[i], { r: 22 }));
        node(ctx, ...root, 's_{2}', { r: 24 });
        if (k === 4) {
          ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(root[0], root[1], 52, 0.55, Math.PI - 0.55); ctx.stroke(); ctx.restore();
          mono(ctx, 'max', 480, 132, { color: K.hi, size: 15 });
        }
      });
      fade(ctx, only(p, [1, 2, 3, 4]), () => {
        leaf.forEach(([x, y], i) => mono(ctx, `V = ${val[i].toFixed(3)}`, x, y + 40, { color: K.val, size: 15 }));
        mono(ctx, `V = ${B.v[1].toFixed(3)}`, 516, 44, { color: K.val, size: 15, align: 'left' });
      });
      fade(ctx, only(p, [2, 3, 4]), () => {
        mono(ctx, `Q = ${B.q[0].toFixed(3)}`, 246, 212, { color: K.val, size: 15, align: 'right' });
        mono(ctx, `Q = ${B.q[1].toFixed(3)}`, 714, 212, { color: K.val, size: 15, align: 'left' });
      });
      const bottom = { 0: ['circles are states, filled dots are state and action together', C.GREY_A], 1: ['the leaves hold the values of the coin-tossing policy, from Scene 1', K.val],
        2: ['down:  0 + 0.9 · (0.2 · 0.170 + 0.8 · 0.670) = 0.513', K.val], 3: ['policy evaluation:  ½ · 0.243 + ½ · 0.513 = 0.378,  no error in the averaging equation', K.pol], 4: ['value iteration:  max(0.243, 0.513) = 0.513,  Bellman error in (2.4): 0.513 − 0.378 = 0.135', K.hi] }[k];
      if (bottom) fade(ctx, W(p, k), () => tx(ctx, bottom[0], 480, 420, { size: 16, color: bottom[1] }));
      fade(ctx, W(p, 5), () => {
        A.draw(ctx);
        seg(ctx, A.X(0), A.Y(B.v[1]), A.X(20), A.Y(B.v[1]), K.pol, { width: 1.3, dash: [5, 5] });
        seg(ctx, A.X(0), A.Y(B.vs[1]), A.X(20), A.Y(B.vs[1]), K.hi, { width: 1.3, dash: [5, 5] });
        F.polyline(ctx, A, B.pol.map((v, i) => [i, v]), K.pol, { dots: true });
        F.polyline(ctx, A, B.opt.map((v, i) => [i, v]), K.hi, { dots: true });
        tx(ctx, `averaging backup: settles at V_{π}(s_{2}) = ${B.v[1].toFixed(3)}`, 842, A.Y(B.v[1]) + 20, { align: 'right', color: K.pol, size: 15 });
        tx(ctx, `max backup: settles at V*(s_{2}) = ${B.vs[1].toFixed(3)}`, 842, A.Y(B.vs[1]) - 18, { align: 'right', color: K.hi, size: 15 });
      });
    }, { st: 0 });
    s.step('One step of lookahead from s_{2}, drawn as in Figure 2.2. To see the world’s own randomness we let a move slip the other way with probability 0.2. The root branches over actions, and each action over next states.');
    s.step('Put a value on every leaf. We use V_{π} of the coin-tossing policy, 0.170 in s_{1} and 0.670 in s_{3}. The slip leaves these values alone, since a fair coin with symmetric slips is still a fair coin.', t => go(t, L, 1));
    s.step('**Average over the world.** Each filled dot gets reward plus 0.9 times the mean leaf value, weighted by p. That is 0.243 for up and 0.513 for down.', t => go(t, L, 2));
    s.step('**Average over the policy.** The root gets 0.378, which is the value it already had. V_{π} satisfies its own Bellman equation in every state, and no other function does when γ < 1.', t => go(t, L, 3));
    s.step('**Take the maximum instead.** The root now gets 0.513. The gap to the old value is the Bellman error of (2.4), here 0.135, and it shows that the coin-tossing policy is not optimal.', t => go(t, L, 4));
    s.step('**Repeat each backup on all states.** Averaging over π leads to V_{π}. Taking the maximum leads to V*. The operator printed in (2.6) is the averaging one, so it finds the value of a policy and not the best value.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: Q* for three discounts (Figure 2.1)
  (function discounts() {
    const s = new Scene('#s-gamma', { height: 430 });
    const T = [['0.0', 'γ = 0', 270, 1], ['1.0', 'γ = 1', 500, 2], ['0.9', 'γ = 0.9', 730, 4]], Y = i => 82 + 58 * i;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      column(ctx, 60, 53, 130, 58, { hi: null });
      T.forEach(([key, name, x, step]) => {
        const q = D.discount[key], on = k === step || (k === 3 && key === '1.0');
        math(ctx, name, x + 85, 40, { size: 19, color: on ? K.hi : C.WHITE });
        tx(ctx, 'up', x + 42, 84, { color: K.act, size: 14 }); tx(ctx, 'down', x + 128, 84, { color: K.act, size: 14 });
        q.forEach((row, i) => row.forEach((v, a) => {
          const best = v >= Math.max(...row) - 1e-9, loop = k === 3 && key === '1.0' && ((i === 0 && a === 1) || (i === 1 && a === 0));
          panel(ctx, x + 86 * a, Y(i + 1) - 27, 84, 54, { color: loop ? K.hi : C.GREY_D, radius: 3, width: loop ? 3 : 1.4 });
          if (p.st < step - 0.5) { mono(ctx, '?', x + 42 + 86 * a, Y(i + 1), { size: 16, color: C.GREY_C }); return; }
          mono(ctx, v === 0 ? '0' : v === 1 ? '1' : v.toFixed(2), x + 42 + 86 * a, Y(i + 1), { size: 18, color: best ? K.val : C.GREY_C });
        }));
      });
      fade(ctx, W(p, 3), () => {
        vec(ctx, 206, Y(1) + 8, 206, Y(2) - 8, K.hi, { width: 3, head: 10 }); vec(ctx, 228, Y(2) - 8, 228, Y(1) + 8, K.hi, { width: 3, head: 10 });
      });
      const line = ['reward 1 on entering the star, 0 for every other move', 'only the move that pays at once has any value', 'every action that can still lead to the star is worth 1', 'up in s_{2}, down in s_{1}, up in s_{2}, …  total reward 0', 'down is strictly better in every cell: 0.81 > 0,  0.90 > 0.73,  1 > 0.81'][k];
      fade(ctx, W(p, k), () => tx(ctx, line, 565, 340, { size: 16, color: k === 3 ? K.hi : C.GREY_A }));
      fade(ctx, G(p, 1), () => tx(ctx, 'green: a best action of its state', 565, 380, { size: 14, color: K.val }));
    }, { st: 0 });
    s.step('Now let the agent act as well as possible, with no slipping. How good each first move is, Q*(s, a), depends on the discount factor. The survey fills in this table for three choices of γ.');
    s.step('**γ = 0.** Only the immediate reward counts. Down in s_{3} is worth 1 and everything else 0. In s_{1} and s_{2} the agent has no reason to prefer either move.', t => go(t, L, 1));
    s.step('**γ = 1.** Delay costs nothing, so any move from which the star can still be reached is worth 1. The exception is up in s_{1}: it enters the wrong exit and is worth 0.', t => go(t, L, 2));
    s.step('The ties at γ = 1 are dangerous. Down in s_{1} and up in s_{2} are both greedy moves. An agent that breaks its ties this way walks between the two cells for ever and never collects the 1.', t => go(t, L, 3));
    s.step('**γ = 0.9.** Each step of delay costs ten percent: 1, 0.9, 0.81. Going up from s_{2} wastes two steps and is worth 0.9³ = 0.73. Now the greedy move is unique and it is the shortest way.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ our slippery grid
  const GR = D.grid, cellAt = {};
  GR.cells.forEach((c, i) => { cellAt[c] = i; });
  const terminal = i => GR.rows[GR.cells[i][0]][GR.cells[i][1]] !== '.';
  const DIR = [[0, -1], [0, 1], [-1, 0], [1, 0]];
  const centre = (x, y, c, i) => [x + (GR.cells[i][1] + 0.5) * c, y + (GR.cells[i][0] + 0.5) * c];
  // o: V (values), pi (arrows), arrows(i) -> show?, hi [cells], hiColor
  function world(ctx, x, y, c, o = {}) {
    GR.rows.forEach((row, r) => [...row].forEach((ch, q) => {
      const X = x + q * c, Yy = y + r * c, i = cellAt[[r, q]];
      ctx.save();
      if (ch === '#') { ctx.fillStyle = C.GREY_D; ctx.fillRect(X + 1, Yy + 1, c - 2, c - 2); ctx.restore(); return; }
      if (ch === '.' && o.V) {
        ctx.save(); ctx.globalAlpha *= 0.06 + 0.5 * F.clamp(Math.abs(o.V[i])); ctx.fillStyle = o.V[i] < 0 ? K.bad : K.val; ctx.fillRect(X + 1, Yy + 1, c - 2, c - 2); ctx.restore();
      }
      const on = o.hi && o.hi.includes(i);
      ctx.strokeStyle = on ? K.hi : C.GREY_D; ctx.lineWidth = on ? 3 : 1; ctx.strokeRect(X + 2, Yy + 2, c - 4, c - 4);
      ctx.restore();
      const cx = X + c / 2, cy = Yy + c / 2;
      if (ch !== '.') { mono(ctx, ch === '+' ? '+1' : '−1', cx, cy, { size: 20, color: ch === '+' ? K.rew : K.bad }); return; }
      const arrow = o.pi && (!o.arrows || o.arrows(i));
      if (o.V) mono(ctx, f2(o.V[i]), cx, arrow ? cy - c * 0.2 : cy, { size: 15, color: C.WHITE });
      if (arrow) { const [dx, dy] = DIR[o.pi[i]], l = c * 0.15, ay = o.V ? cy + c * 0.2 : cy; vec(ctx, cx - dx * l, ay - dy * l, cx + dx * l, ay + dy * l, on && o.hiArrow ? K.hi : K.act, { width: 2.4, head: 8 }); }
    }));
  }

  // ------------------------------------------------------------------ Scene 4: value iteration, with code
  (function valueIteration() {
    const s = new Scene('#s-vi', { width: 660, height: 420, code: { title: 'Value iteration, equation (2.9)', lang: 'py',
      lines: [['1', 'V = zeros(S)'], ['2', 'repeat:'], ['3', '    for s in states:'], ['4', '        for a in actions:'], ['5', '            Q[a] = R[s,a] + γ*sum(P[s,a]*V)'], ['6', '        new[s] = max(Q)'], ['7', '    V = new']],
      vars: { V: K.val, Q: K.val, new: K.val, R: K.rew, γ: K.hi, P: K.model, s: K.state, a: K.act } } });
    const sweeps = [0, 1, 2, 3, 7, 10, 25], c = 84, work = GR.work.cell;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), n = sweeps[k], V = GR.V[n], x = 24, y = 40;
      world(ctx, x, y, c, { V, pi: GR.pi[n], arrows: i => V[i] > 0, hi: k === 2 ? [work] : k === 4 ? [GR.start] : null });
      mono(ctx, `sweep ${n}`, 552, 62, { size: 20, color: K.hi });
      tx(ctx, 'largest error', 552, 104, { size: 14 });
      mono(ctx, GR.err[n] < 0.001 ? '0.000007' : GR.err[n].toFixed(3), 552, 128, { size: 17, color: K.adv });
      fade(ctx, W(p, 2), () => {
        ['up', 'down', 'left', 'right'].forEach((a, i) => {
          tx(ctx, a, 500, 190 + 28 * i, { size: 14, color: K.act, align: 'left' });
          mono(ctx, GR.work.q[i].toFixed(3), 610, 190 + 28 * i, { size: 15, color: i === 3 ? K.hi : K.val, align: 'right' });
        });
        tx(ctx, 'max', 500, 312, { size: 14, align: 'left' }); mono(ctx, '0.944', 610, 312, { size: 15, color: K.hi, align: 'right' });
      });
      fade(ctx, G(p, 1), () => tx(ctx, 'arrow: the greedy action for the values shown', 234, 398, { size: 14, color: K.act }));
    }, { st: 0 });
    const TK = ['V', 'Q', 'R', 'γ', 'P', 's', 'a'];
    s.step('Our own grid, used until the end of Section 2.2. Entering +1 or −1 pays that much and ends the episode. A move goes as intended with probability 0.8 and to each side with 0.1, and a blocked move stays put. Start with V = 0 everywhere.', { hl: ['1'], tok: ['V'], watch: { sweep: 0 } });
    s.step('**Sweep 1.** With V = 0 only immediate rewards count. The cell beside +1 expects 0.8 · 1 = 0.80. The cell under −1 can stay clear of it, so its best is 0.', { hl: ['3', '4', '5', '6'], tok: TK, watch: { sweep: 1 }, trace: 'max(0.1, 0.1, 0, 0.8) = 0.8' }, t => go(t, L, 1));
    s.step('**Sweep 2, the same cell.** A slip to either side hits a border or a wall and stays, where V is now 0.80. So moving right is worth 0.8 + 0.9 · (0.1 · 0.80 + 0.1 · 0.80) = 0.944.', { hl: ['5', '6'], tok: TK, watch: { sweep: 2, 'max(Q)': 0.944 }, trace: '0.8 + 0.9 * (0.1 * 0.8 + 0.1 * 0.8) = 0.944' }, t => go(t, L, 2));
    s.step('**Sweep 3.** Value spreads by one cell per sweep. After k sweeps V holds the best expected discounted reward an agent could collect in k moves. The cell beside +1 is worked out under the code.', { hl: ['3', '4', '5', '6', '7'], tok: ['V', 'new'], watch: { sweep: 3, 'max(Q)': '0.970' }, trace: '0.8 + 0.9 * (0.1 * 0.944 + 0.1 * 0.944) = 0.970' }, t => go(t, L, 3));
    s.step('**Sweep 7.** The corner at the bottom left is seven moves from +1. This is the first sweep that gives it a value above zero.', { hl: ['3', '4', '5', '6', '7'], tok: ['V', 'new'], watch: { sweep: 7 }, trace: '' }, t => go(t, L, 4));
    s.step(`**Sweep 10.** The values are still off by up to ${GR.err[10].toFixed(3)}, yet every arrow is already optimal. In the cell under −1 the best move is down, into the corner cell and away from the goal. Moving left would slip up into −1 one time in ten.`, { hl: ['3', '4', '5', '6', '7'], tok: ['V', 'new'], watch: { sweep: 10 }, trace: '' }, t => go(t, L, 5));
    s.step('**Sweep 25.** The largest error is now below 0.00001 and a stopping rule can end the loop. The arrows have not changed since sweep 10.', { hl: ['2', '7'], tok: ['V', 'new'], watch: { sweep: 25 }, trace: '' }, t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: the contraction
  (function contraction() {
    const s = new Scene('#s-contract', { height: 460 });
    const at0 = [0, 1, 5, 10, 25], free = GR.cells.map((_, i) => i).filter(i => !terminal(i));
    const errs = n => free.map(i => Math.abs(GR.V[n][i] - GR.vs[i]));
    const A = F.axes({ x: 592, y: 70, w: 336, h: 300, xr: [0, 30], yr: [1e-6, 1], logy: true, xt: [0, 10, 20, 30], yt: [1, 1e-2, 1e-4, 1e-6], fy: v => ({ 1: '1', 0.01: '0.01', 0.0001: '0.0001', 0.000001: '0.000001' }[v]), xlab: 'sweep k', ylab: 'largest error (log scale)', ylabDx: 84 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), n = at0[k], X0 = 60, Y0 = 370, bw = 27, H = 270;
      tx(ctx, `|V_{k}(s) − V*(s)| for the 15 cells, sweep k = ${n}`, 262, 40, { size: 15 });
      for (const v of [0, 0.5, 1]) { seg(ctx, X0, Y0 - H * v, X0 + 15 * bw, Y0 - H * v, v ? K.grid : C.GREY_C, { width: 1.2 }); mono(ctx, String(v), X0 - 10, Y0 - H * v, { size: 13, color: C.GREY_C, align: 'right' }); }
      free.forEach((_, i) => {
        const h = at(p, at0.map(m => errs(m)[i])) * H;
        ctx.save(); ctx.globalAlpha *= 0.75; ctx.fillStyle = K.adv; ctx.fillRect(X0 + i * bw + 4, Y0 - h, bw - 8, h); ctx.restore();
      });
      const lim = at(p, at0.map(m => 0.9 ** m * GR.err[0]));
      seg(ctx, X0, Y0 - H * lim, X0 + 15 * bw, Y0 - H * lim, K.hi, { dash: [6, 5], width: 2 });
      tx(ctx, `limit 0.9^{k} · ${GR.err[0].toFixed(3)} = ${(0.9 ** n * GR.err[0]).toFixed(3)}`, X0 + 15 * bw, Y0 - H * lim - 14, { size: 14, color: K.hi, align: 'right' });
      tx(ctx, 'one bar for each cell, row by row', 262, 392, { size: 14, color: C.GREY_B });
      tx(ctx, `largest bar ${GR.err[n] < 0.001 ? '0.000007' : GR.err[n].toFixed(3)}`, 262, 420, { size: 15, color: K.adv });
      A.draw(ctx);
      F.polyline(ctx, A, [[0, GR.err[0]], [30, GR.err[0] * 0.9 ** 30]], K.hi, { dash: [6, 5], width: 2 });
      F.polyline(ctx, A, GR.err.slice(0, 31).map((v, i) => [i, v]).filter(q => q[1] >= 1e-6), K.adv);
      F.polyline(ctx, A, GR.errU.slice(0, 31).map((v, i) => [i, v]).filter(q => q[1] >= 1e-6), C.WHITE, { width: 1.8 });
      dot(ctx, A.X(n), A.Y(GR.err[n]), K.adv, 6);
      tx(ctx, 'limit', A.X(17), A.Y(0.38), { size: 14, color: K.hi });
      F.legend(ctx, 607, 330, [{ label: 'from V = 0', color: K.adv }], { size: 13 }); F.legend(ctx, 607, 350, [{ label: 'from V = 1', color: C.WHITE }], { size: 13 });
      fade(ctx, W(p, 3), () => { seg(ctx, A.X(10), 70, A.X(10), 370, K.act, { dash: [4, 4], width: 1.6 }); tx(ctx, 'arrows optimal', A.X(10) + 6, 58, { size: 14, color: K.act }); });
      fade(ctx, W(p, 4), () => { seg(ctx, A.X(25), 70, A.X(25), 370, C.WHITE, { dash: [4, 4], width: 1.6 }); tx(ctx, 'rule stops', A.X(25), 58, { size: 14, color: C.WHITE }); });
    }, { st: 0 });
    s.step('How wrong is V_{k}, cell by cell? On the left, the errors at the start, when V = 0 and the error is V* itself. On the right, the largest error over 30 sweeps. The dashed line is what (2.10) promises: a factor 0.9 per sweep.');
    s.step('**One sweep.** Single cells may improve little or not at all, but the largest error must shrink to at most 0.9 times what it was. It went from 0.976 to 0.845.', t => go(t, L, 1));
    s.step('**Five sweeps.** The limit is now 0.576 and the largest error is 0.502. The white curve starts from V = 1 instead and falls too. The starting point does not matter, because there is only one function the errors can shrink toward.', t => go(t, L, 2));
    s.step('**Ten sweeps.** The largest error is 0.094 and the greedy policy is already optimal in every cell. A policy needs only the order of the actions, and that settles before the values do.', t => go(t, L, 3));
    s.step('**When to stop.** V* is unknown in practice, but the change of the last sweep is known, and the error is at most 0.9/(1 − 0.9) = 9 times that change. Asked for an error of 0.0001, the rule stops at sweep 25. The true error there is 0.000007.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: RTDP on a maze
  (function rtdp() {
    const s = new Scene('#s-rtdp', { height: 440 });
    const M = D.maze, c = 46, x0 = 24, y0 = 50, idx = {};
    M.cells.forEach((q, i) => { idx[q] = i; });
    const Z = M.zero, H = M.manhattan, view = [
      { V: M.d.map(v => -v), all: true }, { ...Z[0] }, { ...Z[2] }, { ...H[0] }, { ...H[2] }, { walk: M.bad.walk, V: M.bad.V }];
    const touched = v => v.count.filter(q => q > 0).length;
    const info = [
      ['value iteration', [['sweeps', M.viSweeps], ['cells per sweep', 53], ['backups', M.viBackups.toLocaleString('en-US')], ['V at the start', '−18']]],
      ['RTDP from V = 0', [['walks', 1], ['backups', Z[0].n], ['cells backed up', `${touched(Z[0])} of 53`], ['moves in this walk', Z[0].walk.length - 1]]],
      ['RTDP from V = 0', [['walks', M.zeroTrials], ['backups', Z[2].n], ['cells backed up', `${touched(Z[2])} of 53`], ['V at the start', '−18']]],
      ['RTDP from −(grid distance)', [['walks', 1], ['backups', H[0].n], ['cells backed up', `${touched(H[0])} of 53`], ['moves in this walk', H[0].walk.length - 1]]],
      ['RTDP from −(grid distance)', [['walks', M.manhattanTrials], ['backups', H[2].n], ['cells backed up', `${touched(H[2])} of 53`], ['V at the start', '−18']]],
      ['one cell starts at −100', [['walks', M.bad.trials], ['V at the start', '−22'], ['moves on its path', M.bad.walk.length - 1], ['best path', '18 moves']]]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), v = view[k];
      M.rows.forEach((row, r) => [...row].forEach((ch, q) => {
        const X = x0 + q * c, Y = y0 + r * c, i = idx[[r, q]];
        ctx.save();
        if (ch === '#') { ctx.fillStyle = C.GREY_D; ctx.fillRect(X + 1, Y + 1, c - 2, c - 2); ctx.restore(); return; }
        const seen = v.all || (v.count ? v.count[i] > 0 : false), bad = k === 5 && i === M.bad.cell;
        if (seen && i !== M.goal) { ctx.save(); ctx.globalAlpha *= 0.22; ctx.fillStyle = K.val; ctx.fillRect(X + 1, Y + 1, c - 2, c - 2); ctx.restore(); }
        ctx.strokeStyle = bad ? K.bad : C.GREY_D; ctx.lineWidth = bad ? 3 : 1; ctx.strokeRect(X + 1.5, Y + 1.5, c - 3, c - 3); ctx.restore();
        if (i === M.goal) { star(ctx, X + c / 2, Y + c / 2, 12, K.rew); return; }
        mono(ctx, minus(v.V[i]), X + c / 2, Y + c / 2 - (i === M.start ? 7 : 0), { size: 14, color: bad ? K.bad : seen || k === 5 ? C.WHITE : C.GREY_C });
        if (i === M.start) tx(ctx, 'start', X + c / 2, Y + c - 11, { size: 13, color: K.state });
      }));
      const path = { 2: Z[2].walk, 4: H[2].walk, 5: M.bad.walk }[k];
      if (path) fade(ctx, W(p, k), () => {
        const pt = i => [x0 + (M.cells[i][1] + 0.5) * c, y0 + (M.cells[i][0] + 0.5) * c];
        for (let j = 0; j + 1 < path.length; j++) {                   // drawn along the lower edge of each cell, clear of the numbers
          const [a, b] = pt(path[j]), [e, f] = pt(path[j + 1]);
          seg(ctx, a + 17, b + 17, e + 17, f + 17, k === 5 ? K.bad : K.act, { width: 3 });
        }
      });
      const [name, rows] = info[k];
      F.facts(ctx, 606, 50, 330, rows.map(q => [q[0], String(q[1]), q[0] === 'backups' ? K.hi : C.WHITE]), { title: name, lh: 32, size: 15 });
      tx(ctx, 'number in a cell: the current estimate V', 606, 250, { align: 'left', size: 14, color: C.GREY_A });
      if (k !== 5) tx(ctx, 'green: backed up at least once', 606, 276, { align: 'left', size: 14, color: K.val });
      if (path) tx(ctx, k === 5 ? 'red line: the path it settles on' : 'orange line: the last walk, 18 moves', 606, k === 5 ? 276 : 302, { align: 'left', size: 14, color: k === 5 ? K.bad : K.act });
      tx(ctx, 'every move costs 1; the star ends the walk', 300, 404, { size: 14, color: K.rew });
    }, { st: 0 });
    s.step('A shortest-path problem: a reward of −1 for each move and γ = 1, so V* is minus the distance to the star. From V = 0, value iteration needs 21 sweeps over 53 cells, 1,113 backups, and learns the distance from every cell. We only asked about one start.');
    s.step(`**Real-time dynamic programming** backs up only the cell where the agent stands, moves greedily, and repeats. The first walk wanders for ${Z[0].walk.length - 1} moves, because each visit lowers a cell’s value and makes the neighbours look better.`, t => go(t, L, 1));
    s.step(`After ${M.zeroTrials} walks the last walk changes nothing, and it is a shortest path. It took ${Z[2].n} backups, a modest saving. With V = 0 as the first guess every cell looks promising, so every cell was tried.`, t => go(t, L, 2));
    s.step('Now start from a better guess: minus the grid distance to the star, ignoring the walls. It is optimistic everywhere, since walls only make paths longer. The first walk still runs into dead ends.', t => go(t, L, 3));
    s.step(`Five walks and ${H[2].n} backups are enough. ${53 - touched(H[2])} cells were never backed up and still hold their first guess. This is an **optimal partial policy**: right along the agent’s way, silent about the rest.`, t => go(t, L, 4));
    s.step('**Without optimism it can fail.** Give one cell on the best path, outlined in red, a first guess of −100, far below its true value. Greedy walks avoid it, so it is never backed up and never corrected. The agent settles on 22 moves.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: policy iteration
  (function policyIteration() {
    const s = new Scene('#s-pi', { height: 450 });
    const P = GR.PI, diff = i => GR.cells.map((_, c) => c).filter(c => !terminal(c) && P[i].pi[c] !== P[i - 1].pi[c]);
    const show = [[0, null, []], [0, 0, []], [1, 0, diff(1)], [1, 1, []], [2, 2, diff(2)], [3, 3, diff(3)], [4, 4, diff(4)]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), [pol, val, hi] = show[k];
      world(ctx, 24, 48, 84, { V: val === null ? null : P[val].v, pi: P[pol].pi, hi, hiArrow: true });
      tx(ctx, `arrows: π_{${pol}}${val === null ? '' : `     numbers: value of π_{${val}}`}`, 234, 410, { size: 16, color: C.GREY_A });
      if (hi.length) tx(ctx, `yellow: arrows that differ from π_{${pol - 1}}`, 234, 434, { size: 14, color: K.hi });
      tx(ctx, 'sum of the values over the 15 cells', 730, 60, { size: 15 });
      const shown = [0, 1, 1, 2, 3, 4, 5][k], x = 530, Y0 = 350, u = 24;
      seg(ctx, x, Y0, x + 400, Y0, C.GREY_C, { width: 1.3 });
      P.forEach((q, i) => {
        const X = x + 12 + 80 * i;
        math(ctx, `π_{${i}}`, X + 27, 412, { size: 17, color: i === pol ? K.hi : i < shown ? C.WHITE : C.GREY_D });
        if (i >= shown) return;
        const h = q.total * u;
        ctx.save(); ctx.globalAlpha *= 0.75; ctx.fillStyle = q.total < 0 ? K.bad : K.val; ctx.fillRect(X, Math.min(Y0, Y0 - h), 54, Math.abs(h)); ctx.restore();
        mono(ctx, f2(q.total), X + 27, q.total < 0 ? Y0 - h + 14 : Y0 - h - 13, { size: 15, color: q.total < 0 ? K.bad : K.val });
      });
    }, { st: 0 });
    s.step('Policy iteration works on policies. Start with a poor one: always up. On the right we will record how good each policy is.');
    s.step('**Evaluate.** Solve the 15 linear equations v = r + γTv for the exact value of this policy. Below −1 it walks straight into the penalty, and the values there are negative.', t => go(t, L, 1));
    s.step('**Improve.** In each cell look one step ahead with these numbers and take the best action. Eleven arrows change. The numbers still belong to the old policy, since nothing has been evaluated yet.', t => go(t, L, 2));
    s.step('**Evaluate again.** The sum over the cells jumps from −1.21 to 8.30. No cell got worse.', t => go(t, L, 3));
    s.step('Improve and evaluate once more. Four arrows change and the sum reaches 8.84.', t => go(t, L, 4));
    s.step('Two more arrows change. The gain is small now, 8.99.', t => go(t, L, 5));
    s.step('One last arrow, under −1: down, so that no slip leads into it. After this no action beats the current one in any cell, so the policy is greedy for its own value function, and that makes it optimal. Five policies were evaluated, out of 4^{15}, about a billion.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 8: the policy improvement theorem
  (function improvement() {
    const s = new Scene('#s-improve', { height: 440 });
    const I = D.improve, ks = [0, 1, 2, 25, 25], free = GR.cells.map((_, i) => i).filter(i => !terminal(i));
    const A = F.axes({ x: 480, y: 50, w: 440, h: 300, xr: [0, 25], yr: [0, 0.6], xt: [0, 5, 10, 15, 20, 25], yt: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], xlab: 'moves k made with π_{2} before returning to π_{1}', ylab: 'value of the outlined cell' });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), n = ks[k];
      const changed = free.filter(i => I.piOld[i] !== I.piNew[i]);
      world(ctx, 24, 40, 76, { V: k === 4 ? GR.PI[2].v : GR.PI[1].v, pi: k === 0 ? I.piOld : I.piNew, hi: [I.cell], hiArrow: false });
      tx(ctx, k === 0 ? 'arrows and numbers: π_{1} and its values' : k === 4 ? 'arrows and numbers: π_{2} and its values' : 'arrows: π_{2}.  numbers: values of π_{1}', 214, 368, { size: 15 });
      tx(ctx, `π_{2} differs from π_{1} in ${changed.length} cells`, 214, 396, { size: 14, color: K.act });
      A.draw(ctx);
      seg(ctx, A.X(0), A.Y(I.old), A.X(25), A.Y(I.old), C.GREY_C, { dash: [5, 5], width: 1.5 });
      tx(ctx, `old value ${I.old.toFixed(3)}`, 910, A.Y(I.old) + 16, { size: 14, align: 'right', color: C.GREY_A });
      const pts = I.chain.map((v, i) => [i, v]);
      if (n > 1) F.polyline(ctx, A, pts.slice(0, n + 1), K.val);
      pts.slice(0, n + 1).forEach(([a, b], i) => dot(ctx, A.X(a), A.Y(b), i === n && k < 3 && k > 0 ? K.hi : K.val, i === n && k < 3 ? 6 : 4));
      if (k === 1 || k === 2) mono(ctx, I.chain[n].toFixed(3), A.X(n) + 14, A.Y(I.chain[n]) + (k === 1 ? 14 : -12), { size: 15, color: K.hi, align: 'left' });
      fade(ctx, W(p, 4), () => {
        seg(ctx, A.X(0), A.Y(I.new), A.X(25), A.Y(I.new), K.hi, { dash: [5, 5], width: 1.5 });
        tx(ctx, `new value ${I.new.toFixed(3)}`, 910, A.Y(I.new) - 14, { size: 14, align: 'right', color: K.hi });
      });
    }, { st: 0 });
    s.step(`Why can an improvement step never hurt? Take the first improved policy π_{1} of Scene 7 and one cell, outlined. Its arrow points left, into a wall, and the cell is worth ${I.old.toFixed(3)}.`);
    s.step(`Use the next policy π_{2} for **one** move and π_{1} ever after. The first move is the best one for these very numbers, so the value cannot drop. Here it rises to ${I.chain[1].toFixed(3)}. In the theorem this is r′ + γT′v ≥ v.`, t => go(t, L, 1));
    s.step(`Use π_{2} for **two** moves. The second move starts from numbers that are at least as large in every cell, and averaging larger numbers gives a larger result: ${I.chain[2].toFixed(3)}. This is the second inequality in (2.13).`, t => go(t, L, 2));
    s.step('Keep going. Every extra move with π_{2} can only help, so the curve never turns down. What remains of π_{1} is discounted by 0.9^{k} and fades away.', t => go(t, L, 3));
    s.step(`In the limit the agent uses π_{2} for ever: ${I.new.toFixed(3)}, the value of the new policy. The argument used nothing special about this cell, so the new policy is at least as good everywhere.`, t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ shared by Scenes 9, 10 and 13: walk on the left, bars on the right
  const RX = t => 44 + 72 * t, RY = i => 58 + 62 * i;
  const barsHead = (ctx, x, text, color) => tx(ctx, text, x, 54, { size: 15, color, align: 'left' });

  // ------------------------------------------------------------------ Scene 9: Monte Carlo, with code
  (function monteCarlo() {
    const s = new Scene('#s-mc', { width: 660, height: 410, code: { title: 'Monte Carlo, equation (2.16)', lang: 'py',
      lines: [['1', 's, r = rollout(π)    # one whole walk'], ['2', 'G = 0'], ['3', 'for t in reversed(range(T)):'], ['4', '    G = r[t] + γ * G'], ['5', '    V[s[t]] += η * (G - V[s[t]])']],
      vars: { V: K.val, G: K.rew, r: K.rew, γ: K.hi, η: K.hi, s: K.state, π: K.pol, t: C.GREY_A } } });
    const M = D.mcwalk, Vat = [[0, 0, 0]];
    M.forEach(([st, , , v]) => { const q = Vat[Vat.length - 1].slice(); q[st] = v; Vat.push(q); });
    Vat.push(Vat[4]);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), t = k >= 1 && k <= 4 ? 4 - k : null;
      unroll(ctx, RX, RY, [2, 3, 2, 3, 4], [0, 0, 0, 1], { now: t, ry: 350 });
      tx(ctx, 'rewards', 30, 378, { align: 'left', size: 13.5, color: K.rew });
      if (k >= 1) M.slice(0, Math.min(k, 4)).forEach(([st, g], j) => mono(ctx, String(g), RX(3 - j), RY(st + 1) + (st === 1 ? -27 : 27), { size: 13.5, color: K.rew }));
      barsHead(ctx, 420, k >= 1 && k <= 4 ? 'V after this update' : 'V', K.val);
      for (let i = 0; i < 3; i++) {
        math(ctx, NAMES[i + 1], 400, RY(i + 1), { size: 16 });
        hbar(ctx, 420, RY(i + 1), at(p, Vat.map(q => q[i])), 150, K.val, k === 5 ? null : Vat[k][i].toFixed(3));
        fade(ctx, W(p, 5), () => { const x = 420 + 150 * D.values.v[i]; seg(ctx, x, RY(i + 1) - 18, x, RY(i + 1) + 18, C.WHITE, { width: 2.5 }); mono(ctx, Vat[5][i].toFixed(3), 430 + 150 * Math.max(Vat[5][i], D.values.v[i]), RY(i + 1), { size: 14, color: K.val, align: 'left' }); });
      }
      seg(ctx, 420, RY(1) - 24, 420, RY(3) + 24, C.GREY_C, { width: 1.3 });
      fade(ctx, W(p, 5), () => tx(ctx, 'white mark: the exact value', 420, 292, { size: 14, align: 'left' }));
    }, { st: 0 });
    const T = ['G', 'r', 'γ', 'V', 'η', 's'];
    s.step('Now the model is unknown. All the agent has is walks. This is the walk of Scene 1, and it had to finish before any learning could start. The table V begins at 0, the discount is 0.9 and the learning rate η = 0.5.', { hl: ['1', '2'], tok: ['s', 'r', 'π', 'G'], watch: { G: 0 } });
    s.step('Go through it backwards. After the last visit to s_{3} the return was 1. Move V(s_{3}) half of the way from 0 to 1.', { hl: ['4', '5'], tok: T, watch: { t: 3, G: 1, 'V[s3]': 0.5 }, trace: 'V[s3] = 0 + 0.5 * (1 - 0) = 0.5' }, t => go(t, L, 1));
    s.step('One step earlier the agent stood in s_{2} and collected 0.9 from there on. V(s_{2}) goes half of the way, to 0.45.', { hl: ['4', '5'], tok: T, watch: { t: 2, G: 0.9, 'V[s2]': 0.45 }, trace: 'V[s2] = 0 + 0.5 * (0.9 - 0) = 0.45' }, t => go(t, L, 2));
    s.step('The first visit to s_{3} saw a return of 0.81. A state visited twice gets two updates, and V(s_{3}) moves on from 0.5 to 0.655.', { hl: ['4', '5'], tok: T, watch: { t: 1, G: 0.81, 'V[s3]': 0.655 }, trace: 'V[s3] = 0.5 + 0.5 * (0.81 - 0.5) = 0.655' }, t => go(t, L, 3));
    s.step('The start in s_{2} saw 0.729, and V(s_{2}) ends at 0.5895, shown rounded. One walk has taught something about every state it visited.', { hl: ['4', '5'], tok: T, watch: { t: 0, G: 0.729, 'V[s2]': 0.5895 }, trace: 'V[s2] = 0.45 + 0.5 * (0.729 - 0.45) = 0.5895' }, t => go(t, L, 4));
    s.step('Compare with the exact values of the coin-tossing policy, the white marks. s_{2} is far too high, because this walk happened to end at the star. Half of all walks from s_{2} end at the other exit and return 0. Averaging many walks removes that noise.', { hl: ['5'], tok: ['V', 'η'], watch: { 'exact V(s2)': 0.378 }, trace: '' }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 10: TD(0), with code
  (function td() {
    const s = new Scene('#s-td', { width: 660, height: 410, code: { title: 'TD(0), equation (2.17)', lang: 'py',
      lines: [['1', 'for s, r, s2, end in walk:'], ['2', '    y = r + γ * V[s2] * (1 - end)'], ['3', '    δ = y - V[s]'], ['4', '    V[s] += η * δ']],
      vars: { V: K.val, r: K.rew, γ: K.hi, η: K.hi, s: K.state, s2: K.state, δ: K.adv, y: K.rew } } });
    const V = [[0, 0, 0], [0, 0, 0], [0, 0, 0.5], [0, 0.225, 0.5], [0, 0.225, 0.75], [0, 0.225, 0.75]];
    D.tdwalk.forEach((q, i) => { const want = [0, 0, 0, V[2][2], V[3][1], V[4][2]][i]; if (Math.abs(q[5] - want) > 1e-9) console.error('Scene 10 disagrees with the data'); });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), second = k >= 3;
      tx(ctx, second ? 'second walk' : 'first walk', 44, 34, { size: 15, align: 'left', color: K.state });
      if (second) unroll(ctx, RX, RY, [2, 3, 4], [0, 1], { ry: 350, now: k === 3 ? 0 : k === 4 ? 1 : null });
      else unroll(ctx, RX, RY, [2, 3, 2, 3, 4], [0, 0, 0, 1], { ry: 350, nows: k === 1 ? [0, 1, 2] : k === 2 ? [3] : [] });
      tx(ctx, 'rewards', 30, 378, { align: 'left', size: 13.5, color: K.rew });
      const d = [null, 'δ = 0, three times', 'δ = 1', 'δ = 0.45', 'δ = 0.5', null][k];
      if (d) fade(ctx, W(p, k), () => mono(ctx, d, 420, 350, { size: 17, color: K.adv, align: 'left' }));
      barsHead(ctx, 420, 'V', K.val);
      for (let i = 0; i < 3; i++) {
        math(ctx, NAMES[i + 1], 400, RY(i + 1), { size: 16 });
        hbar(ctx, 420, RY(i + 1), at(p, V.map(q => q[i])), 150, K.val, V[k][i].toFixed(3));
      }
      seg(ctx, 420, RY(1) - 24, 420, RY(3) + 24, C.GREY_C, { width: 1.3 });
      if (k === 3) { link(ctx, 604, RY(3), 604, RY(2), { r1: 4, r2: 4, bend: 14, color: K.adv }); mono(ctx, '0.9 · 0.5', 540, RY(2) + 31, { size: 13.5, color: K.adv }); }
    }, { st: 0 });
    const T = ['y', 'δ', 'r', 'γ', 'V', 'η', 's', 's2'];
    s.step('The same walk, learned while walking. After every single move TD compares V(s) with the target y: the reward just seen plus 0.9 times the present estimate for the next state. Again V = 0 at first and η = 0.5.', { hl: ['1'], tok: ['s', 'r', 's2'] });
    s.step('The first three moves pay nothing and lead to states whose estimate is still 0. Every target is 0, every TD error is 0, and nothing changes.', { hl: ['2', '3', '4'], tok: T, watch: { y: 0, δ: 0 }, trace: 'δ = 0 + 0.9 * 0 - 0 = 0' }, t => go(t, L, 1));
    s.step('The last move pays 1. After it nothing follows, so the target is the reward alone. The error is 1 and V(s_{3}) moves to 0.5. s_{2} learned nothing from this walk, though Monte Carlo moved it to 0.59.', { hl: ['2', '3', '4'], tok: T, watch: { y: 1, δ: 1, 'V[s3]': 0.5 }, trace: 'V[s3] = 0 + 0.5 * (1 - 0) = 0.5' }, t => go(t, L, 2));
    s.step('**Second walk.** From s_{2} the agent steps into s_{3}. No reward comes, yet the target is 0.9 · 0.5 = 0.45: s_{3} is known to be good. This is **bootstrapping**, learning one estimate from another.', { hl: ['2', '3', '4'], tok: T, watch: { y: 0.45, δ: 0.45, 'V[s2]': 0.225 }, trace: 'V[s2] = 0 + 0.5 * (0.45 - 0) = 0.225' }, t => go(t, L, 3));
    s.step('Then s_{3} pays again. Its error is 1 − 0.5 = 0.5 and V(s_{3}) moves to 0.75.', { hl: ['2', '3', '4'], tok: T, watch: { y: 1, δ: 0.5, 'V[s3]': 0.75 }, trace: 'V[s3] = 0.5 + 0.5 * (1 - 0.5) = 0.75' }, t => go(t, L, 4));
    s.step('Every update used one move and could be made at once, before the walk was over. The price: news of the reward travels back one state per walk here, and s_{1} has not heard of it yet.', { hl: ['2', '3', '4'], tok: ['V', 'δ'], watch: {}, trace: '' }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: width and depth of a backup (Figure 2.3)
  (function backups() {
    const s = new Scene('#s-backups', { height: 460 });
    const leaves = Array.from({ length: 16 }, (_, i) => 42 + 35 * i), up = a => Array.from({ length: a.length / 2 }, (_, i) => (a[2 * i] + a[2 * i + 1]) / 2);
    const a2 = up(leaves), s1 = up(a2), a1 = up(s1), root = up(a1), LV = [root, a1, s1, a2, leaves], Y = [60, 135, 210, 285, 355];
    const inSet = (k, lv, i) => {
      if (k === 1) return [0, 1, 2, 5, 10][lv] === i;
      if (k === 2) return lv <= 2 && [0, 1, 2][lv] === i;
      if (k === 3) return lv <= 2;
      return k === 4;
    };
    const Q = { x0: 650, y0: 110, w: 130, h: 110 }, box = (cx, cy) => [Q.x0 + cx * Q.w, Q.y0 + cy * Q.h];
    const METHOD = [[2, 0, 0, 'TD(0)', K.adv], [3, 1, 0, 'dynamic', K.model, 'programming'], [1, 0, 1, 'Monte Carlo', K.rew], [4, 1, 1, 'exhaustive', C.WHITE, 'search']];
    const colorOf = { 1: K.rew, 2: K.adv, 3: K.model, 4: C.WHITE };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      for (let lv = 0; lv < 4; lv++) LV[lv + 1].forEach((x, i) => {
        const j = i >> 1, lit = k > 0 && inSet(k, lv + 1, i) && inSet(k, lv, j);
        if (lit) fade(ctx, W(p, k), () => seg(ctx, LV[lv][j], Y[lv], x, Y[lv + 1], colorOf[k], { width: 9 }));
        seg(ctx, LV[lv][j], Y[lv], x, Y[lv + 1], lit ? C.WHITE : C.GREY_C, { width: lit ? 2 : 1.3 });
      });
      LV.forEach((row, lv) => row.forEach((x, i) => {
        const lit = k === 0 || inSet(k, lv, i);
        fade(ctx, lit ? 1 : 0.45, () => {
          if (lv === 4) { panel(ctx, x - 9, Y[4] - 9, 18, 18, { color: C.GREY_B, fill: C.GREY_B, fillAlpha: 0.5, radius: 2 }); return; }
          if (lv % 2) dot(ctx, x, Y[lv], K.act, 6); else { dot(ctx, x, Y[lv], C.BG, 11); node(ctx, x, Y[lv], '', { r: 11 }); }
        });
      }));
      math(ctx, 's_{t}', root[0] + 28, Y[0] - 8, { size: 17 });
      tx(ctx, 'filled dots: actions.  squares: the end of the episode', 304, 396, { size: 14 });
      const line = ['', 'target: the rewards of one whole walk', 'target: one reward + γV(next state)', 'target: average over all actions and next states', 'target: average over every possible walk'][k];
      if (k) fade(ctx, W(p, k), () => tx(ctx, line, 304, 430, { size: 16, color: colorOf[k] }));
      tx(ctx, 'one sample', ...[box(0.5, 0)[0], 92], { size: 14 }); tx(ctx, 'all branches', box(1.5, 0)[0], 92, { size: 14 });
      tx(ctx, 'one step', Q.x0 - 8, box(0, 0.35)[1], { size: 14, align: 'right' }); tx(ctx, 'to the end', Q.x0 - 8, box(0, 1.65)[1], { size: 14, align: 'right' });
      METHOD.forEach(([step, cx, cy, name, col, more]) => {
        const [x, y] = box(cx, cy), lit = k === step;
        panel(ctx, x + 3, y + 3, Q.w - 6, Q.h - 6, { color: lit ? K.hi : C.GREY_D, width: lit ? 3 : 1.4, fill: col, fillAlpha: lit ? 0.22 : 0.06 });
        tx(ctx, name, x + Q.w / 2, y + Q.h / 2 - (more ? 10 : 0), { size: 15, color: col }); if (more) tx(ctx, more, x + Q.w / 2, y + Q.h / 2 + 11, { size: 15, color: col });
      });
      tx(ctx, 'upper row: bootstraps from V', 780, 352, { size: 14, color: K.val });
      tx(ctx, 'left column: needs no model', 780, 376, { size: 14, color: K.off });
    }, { st: 0 });
    s.step('All ways of updating V(s_{t}) use some part of this tree of possible futures. States branch over actions, actions over next states, down to the end of the episode. Two questions sort the methods: how wide, and how deep?');
    s.step('**Monte Carlo** follows one sampled path to the end. Its target uses real rewards only and no estimate, so a wrong V elsewhere cannot spoil it. The luck of the whole path is in it.', t => go(t, L, 1));
    s.step('**TD(0)** follows one sampled path for one step and puts its present estimate at the next state. Less luck enters, and the error of that estimate enters instead.', t => go(t, L, 2));
    s.step('**Dynamic programming** also looks one step ahead and bootstraps, but it averages over all branches. For that it must know their probabilities. TD can be seen as a sampled version of this backup.', t => go(t, L, 3));
    s.step('The fourth corner takes every branch to the end. The tree doubles at each level here, so this is only possible for small problems or short horizons. The next section fills in the space between the upper and the lower row.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 12: n-step returns and the lambda-return
  (function lambdaReturn() {
    const s = new Scene('#s-lambda', { height: 480 });
    const N = D.nstep, X = t => 90 + 105 * t, st = [2, 3, 2, 3, 4], v = [0.3, 0.6, 0.3, 0.6], y = n => 150 + 52 * n, W0 = 690;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      st.forEach((q, t) => { if (t < 4) { link(ctx, X(t), 60, X(t + 1), 60, { r1: 18, r2: 18, color: C.GREY_B }); mono(ctx, `r = ${t === 3 ? 1 : 0}`, (X(t) + X(t + 1)) / 2, 42, { size: 13.5, color: K.rew }); } });
      st.forEach((q, t) => {
        if (q === 4) star(ctx, X(t), 60, 14, K.rew); else node(ctx, X(t), 60, NAMES[q], { r: 18 });
        mono(ctx, q === 4 ? 'V = 0' : `V = ${v[t]}`, X(t), 96, { size: 13.5, color: K.val });
      });
      tx(ctx, 'n real rewards, then the estimate', 300, 150, { size: 14 }); tx(ctx, 'return from t = 0', 590, 150, { size: 14, color: K.rew });
      for (let n = 1; n <= 4; n++) {
        const first = n === 1 ? 1 : n === 4 ? 3 : 2, now = k === first;
        if (p.st < first) fade(ctx, 1 - G(p, first), () => { seg(ctx, X(0), y(n), X(n), y(n), C.GREY_D, { width: 2, dash: [4, 6] }); mono(ctx, `n = ${n}`, 44, y(n), { size: 14, color: C.GREY_C }); mono(ctx, '?', 590, y(n), { size: 16, color: C.GREY_C }); });
        fade(ctx, G(p, first), () => {
          seg(ctx, X(0), y(n), X(n), y(n), now ? K.hi : K.rew, { width: now ? 5 : 3.5 });
          if (n < 4) dot(ctx, X(n), y(n), K.val, 9); else panel(ctx, X(4) - 9, y(4) - 9, 18, 18, { color: K.rew, fill: K.rew, fillAlpha: 0.6, radius: 2 });
          mono(ctx, `n = ${n}`, 44, y(n), { size: 14, color: now ? K.hi : C.GREY_A });
          mono(ctx, N.g[n - 1].toFixed(3), 590, y(n), { size: 16, color: now ? K.hi : K.rew });
        });
        fade(ctx, G(p, 4), () => hbar(ctx, W0, y(n), N.w[n - 1], 180, K.off, `${N.w[n - 1]}`, { h: 24 }));
      }
      fade(ctx, G(p, 4), () => { tx(ctx, 'weight', W0 + 24, 150, { size: 14, color: K.off }); seg(ctx, W0, y(1) - 18, W0, y(4) + 18, C.GREY_C, { width: 1.3 }); });
      fade(ctx, W(p, 5), () => tx(ctx, '0.5 · 0.540 + 0.25 · 0.243 + 0.125 · 0.437 + 0.125 · 0.729 = 0.477', 480, 412, { size: 16, color: K.hi }));
      fade(ctx, W(p, 6), () => {
        tx(ctx, 'G^{λ}', 40, 412, { size: 15, color: K.rew });
        N.back.forEach((g, t) => { mono(ctx, g.toFixed(3), X(t), 412, { size: 16, color: K.rew }); if (t < 3) vec(ctx, X(t + 1) - 34, 412, X(t) + 34, 412, K.hi, { width: 2 }); });
        tx(ctx, 'each value from the one on its right:  r + 0.9 · (0.5 · V(next) + 0.5 · G^{λ}(next))', 480, 450, { size: 15 });
      });
    }, { st: 0 });
    s.step('The same walk once more. Suppose the present table says V(s_{2}) = 0.3 and V(s_{3}) = 0.6. What should the first state’s target be? There are four possible answers, one for each number n of real rewards we care to use.');
    s.step('**n = 1**, the TD target: one reward, then the estimate where the bar ends. 0 + 0.9 · 0.6 = 0.540.', t => go(t, L, 1));
    s.step('**n = 2 and n = 3** wait longer before trusting the table: 0.9² · 0.3 = 0.243 and 0.9³ · 0.6 = 0.437. The first is low because the table thinks little of s_{2}.', t => go(t, L, 2));
    s.step('**n = 4** reaches the end of the episode and uses no estimate at all: 0.9³ · 1 = 0.729, the Monte Carlo return. Any larger n gives the same number.', t => go(t, L, 3));
    s.step('Rather than choose one n, mix them. With λ = 0.5 each longer return gets half the weight of the one before: 0.5, 0.25, 0.125. The last one takes all that is left, 0.5³ = 0.125, so the weights add to 1.', t => go(t, L, 4));
    s.step('The weighted mean is the **λ-return**, 0.477. λ = 0 would put all the weight on n = 1, which is TD(0). λ = 1 would put it all on the full return, which is Monte Carlo.', t => go(t, L, 5));
    s.step('Nobody computes the four returns. One backward pass gives the λ-return of every state on the walk by (2.25). It starts from the value of the last state, 0 at a true end, and arrives at the same 0.477.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 13: eligibility traces, with code
  (function traces() {
    const s = new Scene('#s-trace', { width: 660, height: 440, code: { title: 'Online TD(λ), equations (2.26) and (2.27)', lang: 'py',
      lines: [['1', 'z = zeros(S)'], ['2', 'for s, r, s2, end in walk:'], ['3', '    δ = r + γ * V[s2] * (1 - end) - V[s]'], ['4', '    z = γ * λ * z'], ['5', '    z[s] += 1'], ['6', '    V += η * δ * z']],
      vars: { V: K.val, r: K.rew, γ: K.hi, λ: K.hi, η: K.hi, s: K.state, s2: K.state, δ: K.adv, z: C.WHITE } } });
    const Z = [[0, 0, 0], ...D.trace, D.trace[3]], Vend = D.trace[3].map(z => 0.5 * z), V = [0, 0, 0, 0, 1, 1].map(on => Vend.map(q => on * q));
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), t = k >= 1 && k <= 4 ? k - 1 : null;
      unroll(ctx, RX, RY, [2, 3, 2, 3, 4], [0, 0, 0, 1], { now: t, ry: 350 });
      tx(ctx, 'rewards', 30, 378, { align: 'left', size: 13.5, color: K.rew });
      tx(ctx, 'trace z', 400, 54, { size: 15, align: 'left', color: C.WHITE });
      tx(ctx, 'V', 550, 54, { size: 15, align: 'left', color: K.val });
      for (let i = 0; i < 3; i++) {
        math(ctx, NAMES[i + 1], 382, RY(i + 1), { size: 16 });
        hbar(ctx, 400, RY(i + 1), at(p, Z.map(q => q[i])), 50, C.GREY_A, Z[k][i].toFixed(2), { size: 13.5 });
        hbar(ctx, 550, RY(i + 1), at(p, V.map(q => q[i])), 60, K.val, V[k][i].toFixed(2), { size: 13.5 });
      }
      seg(ctx, 400, RY(1) - 24, 400, RY(3) + 24, C.GREY_C, { width: 1.3 }); seg(ctx, 550, RY(1) - 24, 550, RY(3) + 24, C.GREY_C, { width: 1.3 });
      const d = [null, 'δ = 0', 'δ = 0', 'δ = 0', 'δ = 1', null][k];
      if (d) fade(ctx, W(p, k), () => mono(ctx, d, 400, 330, { size: 17, color: K.adv, align: 'left' }));
      fade(ctx, W(p, 5), () => {
        ['0.373', '0.518', '0.720', '1.000'].forEach((g, i) => mono(ctx, g, RX(i), RY(i % 2 ? 3 : 2) + (i % 2 ? 27 : -27), { size: 13.5, color: K.rew }));
        tx(ctx, 's_{2}:  0.373 + 0.720 = 1.093', 400, 326, { size: 15, align: 'left', color: K.hi }); tx(ctx, 's_{3}:  0.518 + 1.000 = 1.518', 400, 352, { size: 15, align: 'left', color: K.hi });
        tx(ctx, 'at the states: the λ-return of each visit, with V = 0', 30, 412, { size: 14, align: 'left', color: K.rew });
      });
    }, { st: 0 });
    const T = ['δ', 'z', 'γ', 'λ', 's'];
    s.step('The λ-return looks into the future, so it seems to need the whole walk first. The **eligibility trace** turns the view around: each state remembers how recently it was visited. Here λ = 0.8, γ = 0.9, η = 0.5, and V = 0.', { hl: ['1'], tok: ['z'], watch: { 'γ * λ': 0.72 } });
    s.step('Leaving s_{2}: its trace goes up by 1. The TD error is 0, so nothing is learned yet.', { hl: ['3', '4', '5', '6'], tok: T, watch: { δ: 0 }, trace: 'z[s2] = 0.72 * 0 + 1 = 1' }, t => go(t, L, 1));
    s.step('Leaving s_{3}: its trace becomes 1, and the trace of s_{2} fades by γλ = 0.72.', { hl: ['3', '4', '5', '6'], tok: T, watch: { δ: 0 }, trace: 'z[s2] = 0.72 * 1 = 0.72' }, t => go(t, L, 2));
    s.step('Back in s_{2}: the old trace fades to 0.52 and the new visit adds 1. The trace adds up over visits, 1.52.', { hl: ['3', '4', '5', '6'], tok: T, watch: { δ: 0 }, trace: 'z[s2] = 0.72 * 0.72 + 1 = 1.5184' }, t => go(t, L, 3));
    s.step('The last move pays 1 and δ = 1. This one error now updates **every** state in proportion to its trace: s_{2} moves to 0.55 and s_{3} to 0.76. TD(0) would have moved s_{3} alone.', { hl: ['3', '4', '5', '6'], tok: ['δ', 'z', 'V', 'η'], watch: { δ: 1, 'V[s2]': 0.547, 'V[s3]': 0.759 }, trace: 'V[s2] = 0 + 0.5 * 1 * 1.0932 = 0.547' }, t => go(t, L, 4));
    s.step('Check it against the forward view. The λ-returns of the four visits, added up for each state, are exactly the final traces, 1.093 and 1.518. The two views agree because V stood still during the walk. When V changes on the way they no longer agree exactly.', { hl: ['6'], tok: ['z', 'V'], watch: {}, trace: '' }, t => go(t, L, 5));
    s.done();
  })();
})();
