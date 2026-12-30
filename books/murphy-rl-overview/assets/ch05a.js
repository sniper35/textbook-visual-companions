/* Murphy RL overview, Chapter 5, Sections 5.1 and 5.2: the animated scenes. Numbers come from ch05a-data.js (checks/ch05a_checks.py).
 *
 * Every scene has one drawing layer whose only moving property is `st`, the step number, and each step sends it to its own whole
 * number. Player 1 (rows) is teal and player 2 (columns) is maroon on the whole page. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, G, W, tx, fade, seg, vec, dot, node, link, panel, lerp } = F;
  const D = window.CH05A;
  const ONE = K.pol, TWO = K.off, GAIN = K.adv, INFO = K.state;
  const near = p => Math.round(p.st);
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const math = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'mono', size: 14 }, o));
  const fx = (v, k = 2) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');
  const num = v => String(v).replace('-', '−');
  const rect = (ctx, x, y, w, h, color, a = 0.78) => { ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore(); };
  const area = (ctx, pts, color, a = 0.16) => {
    ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath(); ctx.fill(); ctx.restore();
  };
  const head = (ctx, p, list, o = {}) => { const it = list[near(p)]; if (it) fade(ctx, W(p, near(p)), () => tx(ctx, it, o.x ?? 480, o.y ?? 22, { size: 15, color: C.GREY_A })); };

  /* A bimatrix. o: { x, y, cw, ch, rows, cols, cell(i, j) -> [text1, text2], sub(i, j) -> text below, hi: [[i, j]], tint(i, j) -> 0..1, tintColor } ; (x, y) is the corner of the cells */
  function matrix(ctx, o) {
    const cw = o.cw ?? 92, ch = o.ch ?? 58, m = o.rows.length, n = o.cols.length;
    o.cols.forEach((c, j) => tx(ctx, c, o.x + (j + 0.5) * cw, o.y - 15, { size: 15, color: TWO }));
    o.rows.forEach((c, i) => tx(ctx, c, o.x - 12, o.y + (i + 0.5) * ch, { size: 15, color: ONE, align: 'right' }));
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) {
      const x = o.x + j * cw, y = o.y + i * ch, on = (o.hi || []).some(h => h[0] === i && h[1] === j), cy = y + ch / 2 - (o.sub ? 9 : 0);
      if (o.tint) rect(ctx, x + 2, y + 2, cw - 4, ch - 4, o.tintColor || C.WHITE, 0.45 * o.tint(i, j));
      panel(ctx, x + 2, y + 2, cw - 4, ch - 4, { color: on ? K.hi : C.GREY_D, radius: 5, width: on ? 2.6 : 1.2 });
      const v = o.cell(i, j);
      if (v.length === 1) mono(ctx, v[0], x + cw / 2, cy, { size: 15, color: C.WHITE });
      else {
        mono(ctx, v[0], x + cw / 2 - 7, cy, { size: 15, color: ONE, align: 'right' });
        mono(ctx, v[1], x + cw / 2 + 7, cy, { size: 15, color: TWO, align: 'left' });
      }
      if (o.sub) mono(ctx, o.sub(i, j), x + cw / 2, y + ch / 2 + 13, { size: 13, color: C.GREY_A });
    }
  }
  const CH = [[[0, 0], [7, 2]], [[2, 7], [6, 6]]], PD = [[[-1, -1], [-5, 0]], [[0, -5], [-3, -3]]];
  const pay = g => (i, j) => g[i][j].map(num);
  const diamond = (ctx, x, y, color, r = 8) => { ctx.save(); ctx.fillStyle = color; ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); ctx.fill(); ctx.restore(); };
  const nashMark = (ctx, x, y) => { ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2.6; ctx.beginPath(); ctx.arc(x, y, 8, 0, 2 * Math.PI); ctx.stroke(); ctx.restore(); };
  const plane = o => F.axes(Object.assign({ xlab: 'return of player 1', ylab: 'return of player 2', fx: num, fy: num, ylabDx: 34 }, o));
  const N3 = [[7, 2], [2, 7], [14 / 3, 14 / 3]];

  // ------------------------------------------------------------------ Scene 1: matrices and the plane of the two returns
  (function matrices() {
    const s = new Scene('#s-matrix', { height: 460 });
    const A = plane({ x: 560, y: 50, w: 350, h: 340, xr: [-6, 8], yr: [-6, 8], xt: [-6, -4, -2, 0, 2, 4, 6, 8], yt: [-6, -4, -2, 0, 2, 4, 6, 8], gridX: true });
    const RPS = [[[0, 0], [-1, 1], [1, -1]], [[1, -1], [0, 0], [-1, 1]], [[-1, 1], [1, -1], [0, 0]]], MEET = [[[4, 4], [0, 0]], [[0, 0], [2, 2]]];
    const pts = (ctx, g, names) => g.forEach((r, i) => r.forEach(([a, b], j) => { dot(ctx, A.X(a), A.Y(b), K.rew, 6); if (names && names[i][j]) tx(ctx, names[i][j], A.X(a) + 11, A.Y(b) - 13, { size: 14, color: K.rew, align: 'left' }); }));
    const L = F.layer(s, (ctx, p) => {
      A.draw(ctx);
      fade(ctx, only(p, [0, 1]), () => {
        tx(ctx, 'Chicken', 250, 62, { size: 17, color: C.WHITE });
        matrix(ctx, { x: 150, y: 140, cw: 110, ch: 84, rows: ['Stay', 'Leave'], cols: ['Stay', 'Leave'], cell: pay(CH), sub: near(p) === 1 ? () => 'prob. 0.25' : null });
        pts(ctx, CH, [['both stay', ''], ['player 2 stays', '']]); tx(ctx, 'player 1 stays', A.X(7) + 6, A.Y(2) + 18, { size: 14, color: K.rew, align: 'right' });
        tx(ctx, 'both leave', A.X(6) - 11, A.Y(6) - 13, { size: 14, color: K.rew, align: 'right' });
      });
      fade(ctx, W(p, 1), () => {
        diamond(ctx, A.X(3.75), A.Y(3.75), C.WHITE); tx(ctx, 'average (3.75, 3.75)', A.X(3.75) - 12, A.Y(3.75), { size: 14, color: C.WHITE, align: 'right' });
        tx(ctx, 'both toss a fair coin', 250, 350, { size: 15 });
      });
      fade(ctx, W(p, 2), () => {
        tx(ctx, 'Rock, paper, scissors', 250, 62, { size: 17, color: C.WHITE });
        matrix(ctx, { x: 120, y: 130, cw: 96, ch: 66, rows: ['Rock', 'Paper', 'Scis.'], cols: ['Rock', 'Paper', 'Scissors'], cell: pay(RPS) });
        seg(ctx, A.X(-6), A.Y(6), A.X(6), A.Y(-6), C.GREY_B, { dash: [6, 5] }); pts(ctx, RPS);
        tx(ctx, 'sum = 0', A.X(-4.6), A.Y(5.6), { size: 14, align: 'left' });
      });
      fade(ctx, W(p, 3), () => {
        tx(ctx, 'Meet at one of two places', 250, 62, { size: 17, color: C.WHITE });
        matrix(ctx, { x: 150, y: 140, cw: 110, ch: 84, rows: ['North', 'South'], cols: ['North', 'South'], cell: pay(MEET) });
        seg(ctx, A.X(-6), A.Y(-6), A.X(8), A.Y(8), C.GREY_B, { dash: [6, 5] }); pts(ctx, MEET);
        tx(ctx, 'equal returns', A.X(-2.6), A.Y(-4.2), { size: 14, align: 'left' });
      });
      fade(ctx, W(p, 4), () => {
        tx(ctx, 'Prisoner’s dilemma', 250, 62, { size: 17, color: C.WHITE });
        matrix(ctx, { x: 170, y: 140, cw: 110, ch: 84, rows: ['Cooperate', 'Defect'], cols: ['Cooperate', 'Defect'], cell: pay(PD) });
        pts(ctx, PD, [['both cooperate', ''], ['', 'both defect']]);
        tx(ctx, 'player 2 defects alone', A.X(-5) - 6, A.Y(0) - 15, { size: 14, color: K.rew, align: 'left' });
        tx(ctx, 'player 1 defects alone', A.X(0) + 11, A.Y(-5), { size: 14, color: K.rew, align: 'left' });
      });
    }, { st: 0 });
    s.step('Two drivers race towards each other: Chicken, equation (5.29). Player 1 picks a row, player 2 a column, at the same time. The first number of a cell goes to player 1, the second to player 2. On the right every cell is a point.');
    s.step('**Mixed policies.** Each driver tosses a coin. A cell has the product of the two probabilities, here 0.25, and the returns are averages over the cells. The average is a point too.', t => go(t, L, 1));
    s.step('**Zero-sum.** In rock, paper, scissors one player’s gain is the other’s loss. All points lie on one falling line, so there is nothing to agree on.', t => go(t, L, 2));
    s.step('**Common payoff.** Two friends want to meet (our example). The returns are equal in every cell, so all points lie on the rising line. The players want the same thing and still have to coordinate.', t => go(t, L, 3));
    s.step('**General-sum.** No restriction. In the prisoner’s dilemma, years in prison with a minus sign, the points are spread out. From “both defect” to “both cooperate” both players gain.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: repeated and stochastic games
  (function rounds() {
    const s = new Scene('#s-rounds', { height: 480 });
    const v = 14 / 3, c1 = CH.map(r => r.map(q => q.map(x => fx(x + v)))), c2 = [[['0', '0'], c1[0][1]], c1[1]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      head(ctx, p, ['one round', 'two rounds, one state: a repeated game', 'two rounds, and a policy that looks back', 'two rounds, two states: a stochastic game', 'the same game as one driver sees it']);
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        node(ctx, 110, 110, 'road', { r: 34, size: 16, font: 'sans' });
        matrix(ctx, { x: 100, y: 214, cw: 122, ch: 80, rows: ['Stay', 'Leave'], cols: ['Stay', 'Leave'], hi: k === 2 ? [[1, 1]] : k === 3 ? [[0, 0]] : [], cell: (i, j) => (k === 1 ? c1 : k === 3 ? c2 : CH.map(r => r.map(q => q.map(num))))[i][j] });
        tx(ctx, k === 1 ? 'this round plus 14/3 from the next' : k === 3 ? 'this round plus what follows' : 'rewards of the round', 222, 392, { size: 14.5 });
      });
      fade(ctx, only(p, [1, 2]), () => { link(ctx, 110, 110, 300, 110, { r1: 34, r2: 34 }); node(ctx, 300, 110, 'road', { r: 34, size: 16, font: 'sans' }); tx(ctx, 'round 1', 110, 60, { size: 14 }); tx(ctx, 'round 2', 300, 60, { size: 14 }); });
      fade(ctx, W(p, 3), () => {
        link(ctx, 110, 110, 300, 78, { r1: 34, r2: 30 }); node(ctx, 300, 78, 'road', { r: 30, size: 15, font: 'sans' });
        link(ctx, 110, 110, 300, 148, { r1: 34, r2: 30, color: K.bad }); node(ctx, 300, 148, 'wreck', { r: 30, size: 15, font: 'sans', color: K.bad });
        tx(ctx, 'both stay', 205, 152, { size: 13.5, color: K.bad });
      });
      const P = { x: 470, w: 450 };
      fade(ctx, W(p, 0), () => F.facts(ctx, P.x, 130, P.w, [['each driver stays with probability', '1/3', C.WHITE], ['staying earns 7 · 2/3', '14/3', K.rew], ['leaving earns 2 · 1/3 + 6 · 2/3', '14/3', K.rew], ['gain from changing', '0', GAIN]], { title: 'Neither driver can gain alone', size: 15, lh: 34 }));
      fade(ctx, W(p, 1), () => F.facts(ctx, P.x, 130, P.w, [['added to every cell', '14/3'], ['staying minus leaving', 'unchanged'], ['each driver stays with probability', '1/3', C.WHITE], ['return over two rounds', '28/3 = 9.33', K.rew]], { title: 'A constant changes no decision', size: 15, lh: 34 }));
      fade(ctx, W(p, 2), () => {
        F.facts(ctx, P.x, 100, P.w, [['first round', 'both leave'], ['then, if one driver stayed alone', 'it must leave'], ['then, in all other cases', 'stay with 1/3']], { title: 'The policy', size: 15, lh: 32 });
        F.facts(ctx, P.x, 256, P.w, [['follow it: 6 + 14/3', '10.67', K.rew], ['stay first, be made to leave: 7 + 2', '9', K.rew], ['gain from staying first', '−1.67', GAIN]], { title: 'Does deviating pay?', size: 15, lh: 32 });
      });
      fade(ctx, W(p, 3), () => F.facts(ctx, P.x, 130, P.w, [['after a crash', 'no second round', K.bad], ['staying earns 11.67 (1 − p)'], ['leaving earns 6.67 p + 10.67 (1 − p)'], ['equal at', 'p = 3/23 = 0.13', C.WHITE], ['return over two rounds', '10.14', K.rew]].map(r => (r.length < 2 ? [r[0], '', C.WHITE] : r)), { title: 'The next state depends on both actions', size: 15, lh: 34 }));
      fade(ctx, W(p, 4), () => {
        [[0, '1/3', 1 / 3, 'the other driver plays the one-round mix'], [1, '3/23', 3 / 23, 'the other driver has learned the new mix']].forEach(([i, l, q, name]) => {
          const x = 60 + 450 * i;
          panel(ctx, x, 70, 400, 330, { color: C.GREY_D });
          tx(ctx, name, x + 200, 96, { size: 15, color: TWO });
          node(ctx, x + 70, 240, 'road', { r: 32, size: 15, font: 'sans' });
          node(ctx, x + 320, 160, 'road', { r: 32, size: 15, font: 'sans' });
          node(ctx, x + 320, 320, 'wreck', { r: 32, size: 15, font: 'sans', color: K.bad });
          link(ctx, x + 70, 240, x + 320, 160, { r1: 32, r2: 32, width: 1 + 6 * (1 - q) }); link(ctx, x + 70, 240, x + 320, 320, { r1: 32, r2: 32, color: K.bad, width: 1 + 6 * q });
          mono(ctx, fx(1 - q, 3), x + 190, 176, { size: 15 }); mono(ctx, fx(q, 3), x + 190, 306, { size: 15, color: K.bad });
          tx(ctx, 'I stay', x + 70, 292, { size: 15, color: K.act });
        });
      });
    }, { st: 0 });
    s.step('**Normal form.** One round, then it is over. If each driver stays with probability 1/3, staying and leaving earn the same against that mix. Neither driver can do better alone.');
    s.step('**Repeated game.** The same matrix twice, in a single state. If round 2 is played as before, whatever happened in round 1, every cell of round 1 grows by the same 14/3. The choice in round 1 does not change.', t => go(t, L, 1));
    s.step('**History matters if policies use it.** This policy reads round 1 before acting in round 2: who stayed alone must leave now. Then both drivers leave in round 1, which a single round could not sustain. Nobody gains by deviating.', t => go(t, L, 2));
    s.step('**Stochastic game.** Now the joint action also moves the state. A crash ends the game, so three cells keep a future and one loses it. With round 2 played as before, the equilibrium in which both mix is more careful: each driver stays with probability 0.13 instead of 1/3.', t => go(t, L, 3));
    s.step('**One agent’s view**, equation (5.3). The rules of the game are fixed. But the chance that my staying ends the game is the other driver’s probability of staying. When that driver learns, my transition probabilities change.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: trees, information sets, a hidden road
  (function ice() {
    const s = new Scene('#s-ice', { height: 520 });
    const leaf = (ctx, x, y, u) => { panel(ctx, x - 29, y - 14, 58, 28, { color: K.rew, fill: K.rew, fillAlpha: 0.08, radius: 5 }); mono(ctx, num(u[0]), x - 5, y, { size: 13.5, color: ONE, align: 'right' }); mono(ctx, num(u[1]), x + 5, y, { size: 13.5, color: TWO, align: 'left' }); };
    const setLine = (ctx, xs, y, color, label, lx) => {
      ctx.save(); ctx.setLineDash([7, 5]); ctx.strokeStyle = color; ctx.lineWidth = 2; F.rrect(ctx, Math.min(...xs) - 30, y - 28, Math.max(...xs) - Math.min(...xs) + 60, 56, 26); ctx.stroke(); ctx.restore();
      if (label) tx(ctx, label, lx, y, { size: 14, color });
    };
    const ICY = [[[-6, -6], [7, 2]], [[2, 7], [6, 6]]];
    const edge = (ctx, x1, y1, x2, y2, label, side, color = K.act) => { const d = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / d, uy = (y2 - y1) / d; seg(ctx, x1 + 19 * ux, y1 + 19 * uy, x2 - 19 * ux, y2 - 19 * uy, C.GREY_C, { width: 1.6 }); if (label) tx(ctx, label, (x1 + x2) / 2 + side, (y1 + y2) / 2 - 4, { size: 13.5, color }); };
    const small = (ctx, joined) => {
      const R = [480, 110], c = [300, 660], xs = [210, 390, 570, 750];
      if (joined) setLine(ctx, c, 250, TWO, 'one information set', 480); else { setLine(ctx, [c[0]], 250, TWO); setLine(ctx, [c[1]], 250, TWO); }
      c.forEach((x, i) => { edge(ctx, ...R, x, 250, ['stay', 'leave'][i], i ? 26 : -26); [0, 1].forEach(j => { edge(ctx, x, 250, xs[2 * i + j], 390, ['stay', 'leave'][j], j ? 30 : -28); leaf(ctx, xs[2 * i + j], 392, CH[i][j]); }); });
      node(ctx, ...R, '1', { r: 19, color: ONE }); c.forEach(x => node(ctx, x, 250, '2', { r: 19, color: TWO }));
    };
    const big = (ctx, k) => {
      const N = [480, 78], r = [250, 710], c = [140, 360, 600, 820], w = k === 3 ? ['0.33', '0.17', '0', '0.50'] : null;
      setLine(ctx, c, 300, TWO, k === 3 ? '' : 'player 2: one set', 480);
      if (k === 4) setLine(ctx, r, 185, ONE, 'player 1: one set', 480); else r.forEach(x => setLine(ctx, [x], 185, ONE));
      r.forEach((x, i) => { edge(ctx, ...N, x, 185, ['dry, 1/2', 'icy, 1/2'][i], i ? 46 : -46, INFO);
        [0, 1].forEach(a => { const y = c[2 * i + a]; edge(ctx, x, 185, y, 300, ['stay', 'leave'][a], a ? 30 : -28); [0, 1].forEach(j => { const z = y + (j ? 46 : -46); edge(ctx, y, 300, z, 418, ['s', 'l'][j], j ? 14 : -14); leaf(ctx, y + (j ? 40 : -40), 414, (i ? ICY : CH)[a][j]); }); }); });
      node(ctx, ...N, 'chance', { r: 26, color: C.GREY_B, size: 12, font: 'sans' }); r.forEach(x => node(ctx, x, 185, '1', { r: 19, color: ONE })); c.forEach(x => node(ctx, x, 300, '2', { r: 19, color: TWO }));
      if (w) w.forEach((v, i) => mono(ctx, v, c[i] + (i === 3 ? -44 : 44), 300, { size: 14, color: INFO }));
    };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, W(p, 0), () => small(ctx, true)); fade(ctx, W(p, 1), () => small(ctx, false)); fade(ctx, only(p, [2, 3, 4]), () => big(ctx, k));
      fade(ctx, W(p, 0), () => tx(ctx, 'player 2 has one policy for both nodes', 480, 460, { size: 15 }));
      fade(ctx, W(p, 1), () => tx(ctx, 'player 2 has one policy for each node', 480, 460, { size: 15 }));
      fade(ctx, W(p, 2), () => tx(ctx, 'a crash on the icy road pays −6 to both', 480, 476, { size: 15 }));
      fade(ctx, W(p, 3), () => tx(ctx, 'player 1 stays with probability 2/3 if dry, 0 if icy. Player 2 stays with 1/3. Returns 14/3 = 4.67 each', 480, 476, { size: 15, color: C.WHITE }));
      fade(ctx, W(p, 4), () => tx(ctx, 'both stay with probability 1/6. Returns 16/3 = 5.33 each', 480, 476, { size: 15, color: C.WHITE }));
    }, { st: 0 });
    s.step('**Extensive form.** Chicken as a tree. Player 1 is drawn first, then player 2. The dashed outline is an **information set**: player 2 cannot tell its two nodes apart, so it must act the same way at both. This is the matrix game again.');
    s.step('Cut the set in two and player 2 sees the first move. The tree and the rewards are the same, the game is another one: player 2 may now answer each move differently. We return to it in the last scene.', t => go(t, L, 1));
    s.step('**Partial observation.** Chance draws the road, dry or icy. Player 1 sees it: two sets with one node each. Player 2 sees nothing: its four nodes form one set. As a POSG, the road is the state, and only player 1’s observation contains it.', t => go(t, L, 2));
    s.step('An equilibrium in which both players mix. The blue numbers are player 2’s **belief** over the nodes of its set, from chance and from player 1’s policy. Given this belief, staying and leaving are worth the same to player 2.', t => go(t, L, 3));
    s.step('Now nobody sees the road and player 1’s two nodes merge as well. In the equilibrium in which both mix, both earn more, 5.33 against 4.67. In a game, information that everybody knows you have can hurt you. For a single agent it never does.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: Kuhn poker (Figure 5.3)
  (function kuhn() {
    const s = new Scene('#s-kuhn', { height: 560 });
    const deals = ['JQ', 'JK', 'QJ', 'QK', 'KJ', 'KQ'], X = i => 92 + 155 * i, up = d => 'JQK'.indexOf(d[0]) > 'JQK'.indexOf(d[1]);
    const Y0 = 34, Y1 = 92, Yc = { Q: 176, K: 196, J: 216 }, Yb = { Q: 150, K: 130, J: 236 };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), path = k === 1;
      const e = (x1, y1, x2, y2, color, on) => seg(ctx, x1, y1, x2, y2, on ? K.hi : color, { width: on ? 3.4 : 1.4 });
      const nd = (x, y, t, color, on) => { ctx.save(); ctx.fillStyle = C.BG; F.rrect(ctx, x - 16, y - 10, 32, 20, 5); ctx.fill(); ctx.restore(); panel(ctx, x - 16, y - 10, 32, 20, { color: on ? K.hi : color, fill: color, fillAlpha: 0.25, radius: 5, width: on ? 2.6 : 1.4 }); mono(ctx, t, x, y, { size: 13, color: C.WHITE }); };
      const lf = (x, y, v, on) => { panel(ctx, x - 14, y - 10, 28, 20, { color: on ? K.hi : K.rew, fill: K.rew, fillAlpha: 0.12, radius: 4, width: on ? 2.6 : 1.2 }); mono(ctx, num(v), x, y, { size: 13, color: K.rew }); };
      const YL = 300, YCB = 330, YE = 400;
      fade(ctx, k === 3 ? G(p, 3) : 0, () => { // player 2's sets
        [['JQ', 'KQ', 'Q'], ['JK', 'QK', 'K'], ['QJ', 'KJ', 'J']].forEach(([a, b, c]) => [[Yc[c], -30], [Yb[c], 40]].forEach(([y, dx]) => seg(ctx, X(deals.indexOf(a)) + dx, y, X(deals.indexOf(b)) + dx, y, TWO, { dash: [6, 5], width: 2 })));
      });
      deals.forEach((d, i) => {
        const x = X(i), hot = path && i === 0, w = up(d) ? 1 : -1, c = d[1], xc = x - 30, xb = x + 40;
        e(480, Y0 + 9, x, Y1 - 10, C.GREY_C, hot);
        e(x, Y1 + 10, xc, Yc[c] - 10, ONE, hot); e(x, Y1 + 10, xb, Yb[c] - 10, ONE);
        e(xc, Yc[c] + 10, x - 57, YL - 10, TWO); e(xc, Yc[c] + 10, x - 20, YCB - 10, TWO, hot);
        e(xb, Yb[c] + 10, x + 24, YL - 10, TWO); e(xb, Yb[c] + 10, x + 58, YL - 10, TWO);
        e(x - 20, YCB + 10, x - 42, YE - 10, ONE); e(x - 20, YCB + 10, x + 2, YE - 10, ONE, hot);
        nd(x, Y1, d, ONE, hot); nd(xc, Yc[c], d[1] + 'c', TWO, hot); nd(xb, Yb[c], d[1] + 'b', TWO); nd(x - 20, YCB, d[0] + 'cb', ONE, hot);
        lf(x - 57, YL, w); lf(x + 24, YL, 1); lf(x + 58, YL, 2 * w); lf(x - 42, YE, -1); lf(x + 2, YE, 2 * w, hot);
      });
      panel(ctx, 440, Y0 - 13, 80, 24, { color: C.GREY_B, radius: 6 }); tx(ctx, 'deal, 1/6', 480, Y0 - 1, { size: 13 });
      fade(ctx, k === 2 ? G(p, 2) : 0, () => [[0, 1], [2, 3], [4, 5]].forEach(([a, b]) => { seg(ctx, X(a) + 17, Y1, X(b) - 17, Y1, ONE, { dash: [6, 5], width: 2.4 }); seg(ctx, X(a) - 3, YCB, X(b) - 37, YCB, ONE, { dash: [6, 5], width: 2.4 }); }));
      const y = 440;
      fade(ctx, W(p, 0), () => { ['cc: both check, 1 chip', 'bf: bet, fold', 'bc: bet, call, 2 chips', 'cbf: check, bet, fold', 'cbc: check, bet, call'].forEach((t, i) => tx(ctx, t, [100, 288, 460, 660, 850][i], y + 22, { size: 14 })); tx(ctx, 'leaves of each deal, from left to right: cc, bf, bc in the upper row, cbf, cbc in the lower. Gold: what player 1 wins', 480, y + 56, { size: 14 }); });
      fade(ctx, W(p, 1), () => tx(ctx, 'deal J to player 1 and Q to player 2, check, bet, call: player 1 loses 2', 480, y + 30, { size: 16, color: K.hi }));
      fade(ctx, W(p, 2), () => tx(ctx, 'player 1: six sets, J, Q, K at the start and Jcb, Qcb, Kcb after check and bet', 480, y + 30, { size: 16, color: ONE }));
      fade(ctx, W(p, 3), () => tx(ctx, 'player 2: six sets, own card J, Q or K, after a check or after a bet', 480, y + 30, { size: 16, color: TWO }));
      fade(ctx, W(p, 4), () => {
        const T = [['', 'J', 'Q', 'K'], ['1 opens: bet', 't', '0', '3t'], ['1 after check, bet: call', '0', 't + 1/3', '1'], ['2 after a check: bet', '1/3', '0', '1'], ['2 after a bet: call', '0', '1/3', '1']];
        T.forEach((r, i) => r.forEach((c, j) => tx(ctx, c, j ? 360 + 80 * j : 220, y - 4 + 24 * i, { size: 14, color: i === 0 ? C.GREY_A : i < 3 ? ONE : TWO, align: j ? 'center' : 'left', font: j ? 'mono' : 'sans' })));
        tx(ctx, 'any t from 0 to 1/3', 760, y + 18, { size: 15, color: C.WHITE }); tx(ctx, 'player 1 wins −1/18', 760, y + 44, { size: 15, color: K.rew }); tx(ctx, 'gain from deviating: 0', 760, y + 70, { size: 15, color: GAIN });
      });
      fade(ctx, W(p, 5), () => { tx(ctx, '2 actions at each of 6 sets: 64 deterministic policies per player', 480, y + 14, { size: 16, color: C.WHITE }); tx(ctx, 'normal form: a 64 by 64 matrix of expected returns, value −1/18 by linear programming', 480, y + 44, { size: 16, color: K.rew }); });
    }, { st: 0 });
    s.step('Kuhn poker, after Figure 5.3. Three cards, each player pays one chip and gets one card. Player 1 (teal) checks or bets one chip, player 2 (maroon) answers. A node shows the card of the player who moves, then the betting so far. Only at the top both cards are written.');
    s.step('The path of p. 126. Player 1 has the jack, player 2 the queen. Player 1 checks, player 2 bets, player 1 calls. Two chips each are in the pot, the queen wins, and player 1 gets −2.', t => go(t, L, 1));
    s.step('**Information sets of player 1.** Dashed lines join nodes that player 1 cannot tell apart: same own card, same betting, other card unknown. There are three at the start and three after check and bet.', t => go(t, L, 2));
    s.step('**Information sets of player 2.** Each joins two deals with the same second card. With the queen after a bet, player 2 may face the jack or the king. The survey’s figure has the same twelve sets.', t => go(t, L, 3));
    s.step('**Equilibria.** The table gives probabilities. Player 1 bluffs with the jack with any probability t up to 1/3 and bets the king three times as often. That is a whole family of equilibria. All have value −1/18 for player 1, so it is better to be second.', t => go(t, L, 4));
    s.step('**Back to a matrix.** A deterministic policy fixes an action for each of the player’s six sets. List them all and the tree becomes a normal-form game. This works for every finite tree, but the matrix grows exponentially with the number of sets.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: best response at an information set
  (function br() {
    const s = new Scene('#s-br', { width: 660, height: 470, code: { title: 'Best response of player i in a tree', lang: 'py',
      lines: [['1', 'for h in I:'], ['2', '    w[h] = reach by chance and others'], ['3', 'for a in actions(I):'], ['4', '    score[a] = Σ_h w[h]*value(h, a)'], ['5', 'choice[I] = argmax score'], ['6', 'gain_i = value(root) - U_i(π)']],
      vars: { w: INFO, score: K.val, choice: K.act, gain_i: GAIN, π: K.pol } } });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), eq = k === 6;
      fade(ctx, only(p, [0, 1, 2, 3, 4, 6]), () => {
        ctx.save(); ctx.setLineDash([7, 5]); ctx.strokeStyle = TWO; ctx.lineWidth = 2; F.rrect(ctx, 80, 66, 500, 72, 30); ctx.stroke(); ctx.restore();
        tx(ctx, 'I = Qb: “I hold the queen, there was a bet”', 330, 38, { size: 15, color: TWO });
        [[180, 'JQb', 2, eq ? '1/18' : '1/12'], [480, 'KQb', -2, eq ? '1/6' : '1/12']].forEach(([x, name, call, w], i) => {
          node(ctx, x, 102, name, { r: 25, color: TWO, size: 14, font: 'mono' });
          [[-60, 'call', call], [60, 'fold', -1]].forEach(([dx, a, v], j) => {
            const on = (k === 3 && j === 0) || (k === 4 && ((i === 0 && j === 0) || (i === 1 && j === 1)));
            seg(ctx, x + dx * 0.33, 126, x + dx, 206, on ? K.hi : C.GREY_C, { width: on ? 3.6 : 1.8 });
            tx(ctx, a, x + dx * 0.72 + (j ? 24 : -24), 164, { size: 14.5, color: K.act });
            panel(ctx, x + dx - 22, 206, 44, 28, { color: K.rew, fill: K.rew, fillAlpha: 0.12, radius: 5 }); mono(ctx, num(v), x + dx, 220, { size: 15, color: K.rew });
          });
          if (k >= 1) fade(ctx, G(p, 1), () => mono(ctx, 'w = ' + w, x + (i ? -72 : 72), 102, { size: 15, color: INFO }));
        });
      });
      fade(ctx, W(p, 0), () => tx(ctx, 'gold: what player 2 wins', 330, 262, { size: 14.5 }));
      fade(ctx, W(p, 1), () => tx(ctx, 'w = 1/6 for the deal × 1/2 for the bet of player 1', 330, 290, { size: 15.5, color: INFO }));
      const bars = (vals, notes) => vals.forEach((v, i) => {
        const y = 300 + 60 * i, x0 = 420, sc = 700;
        tx(ctx, ['call', 'fold'][i], 60, y, { size: 15, color: K.act, align: 'left' }); mono(ctx, notes[i], 105, y, { size: 14, align: 'left' });
        rect(ctx, x0 + Math.min(0, v * sc), y - 11, Math.abs(v * sc), 22, K.val); mono(ctx, fx(v, 3), x0 + 14, y, { size: 15, color: K.val, align: 'left' });
      });
      fade(ctx, only(p, [2, 3]), () => { seg(ctx, 420, 280, 420, 380, C.GREY_B); bars([0, -1 / 6], ['2/12 − 2/12', '−1/12 − 1/12']); });
      fade(ctx, W(p, 3), () => tx(ctx, 'choice[Qb] = call, at both nodes', 330, 420, { size: 16, color: K.hi }));
      fade(ctx, W(p, 4), () => { tx(ctx, 'call against the jack, fold against the king:', 330, 290, { size: 15.5, color: K.bad }); mono(ctx, '2/12 − 1/12 = +0.083', 330, 322, { size: 16, color: K.bad }); tx(ctx, 'not a policy: player 2 does not know which node it is at', 330, 356, { size: 15.5, color: K.bad }); });
      fade(ctx, W(p, 6), () => { seg(ctx, 420, 280, 420, 380, C.GREY_B); bars([-2 / 9, -2 / 9], ['2/18 − 2/6', '−1/18 − 1/6']); tx(ctx, 'belief in the king: (1/6) / (1/18 + 1/6) = 3/4', 330, 420, { size: 15.5, color: INFO }); });
      fade(ctx, W(p, 5), () => {
        tx(ctx, 'both players uniform at every set', 330, 40, { size: 16, color: C.WHITE });
        const T = [['', 'now', 'best response', 'gain'], ['player 1', '0.125', '0.500', '0.375'], ['player 2', '−0.125', '0.417', '0.542']];
        T.forEach((r, i) => r.forEach((c, j) => tx(ctx, c, [110, 240, 390, 550][j], 110 + 50 * i, { size: 16, color: i === 0 ? C.GREY_A : j === 0 ? [0, ONE, TWO][i] : j === 3 ? GAIN : K.rew, font: i && j ? 'mono' : 'sans' })));
        seg(ctx, 60, 240, 600, 240, C.GREY_C); tx(ctx, 'NashConv = sum of the gains', 210, 280, { size: 16 }); mono(ctx, '0.917 = 11/12', 520, 280, { size: 16, color: GAIN });
        tx(ctx, 'exploitability = half of it', 210, 326, { size: 16 }); mono(ctx, '0.458 = 11/24', 520, 326, { size: 16, color: GAIN });
      });
    }, { st: 0 });
    s.step('Player 2 holds the queen and faces a bet. The set has two nodes, one for each card player 1 may have. Calling wins 2 or loses 2, folding loses 1.', { hl: [], tok: [], watch: {}, trace: '' });
    s.step('**Weigh the nodes** by everything that is not my own doing. Player 1 bets every card with probability 1/2 here, so both nodes have weight 1/12.', { hl: ['1', '2'], tok: ['w'], watch: { 'w[JQb]': '1/12', 'w[KQb]': '1/12' }, trace: '' }, t => go(t, L, 1));
    s.step('**Score each action** once for the whole set. Call: 2 and −2 with equal weights give 0. Fold: −1 at both nodes gives −1/6.', { hl: ['3', '4'], tok: ['score', 'w'], watch: { 'score[call]': '0', 'score[fold]': '−0.167' }, trace: '' }, t => go(t, L, 2));
    s.step('**Choose** the action with the best score: call. The choice holds at both nodes, although at one of them calling is a mistake.', { hl: ['5'], tok: ['choice', 'score'], watch: { 'choice[Qb]': 'call' }, trace: '' }, t => go(t, L, 3));
    s.step('**The usual bug:** take the maximum at every node separately. It scores 0.083 and looks better, because it peeks at the hidden card. It overstates what a best response can win.', { hl: ['4', '5'], tok: ['score'], watch: { 'peeking': '0.083' }, trace: '' }, t => go(t, L, 4));
    s.step('Do this for every set, from the end of the game to its start, and for both players. The gains over the current policies add up to NashConv, equations (5.25) and (5.26).', { hl: ['6'], tok: ['gain_i', 'π'], watch: { gain_1: '0.375', gain_2: '0.542' }, trace: '' }, t => go(t, L, 5));
    s.step('Against an equilibrium policy (t = 1/3) the bet carries information: the king always bets, the jack only one time in three. Now call and fold score the same, −0.222. The equilibrium makes the queen indifferent.', { hl: ['2', '4'], tok: ['w', 'score'], watch: { 'w[JQb]': '1/18', 'w[KQb]': '1/6' }, trace: '' }, t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: minimax and its linear program
  (function minimax() {
    const s = new Scene('#s-minimax', { width: 660, height: 480, code: { title: 'The linear program of a zero-sum game', lang: 'py',
      lines: [['1', 'maximise v over x, v'], ['2', '  (x @ A)[j] >= v   for every j'], ['3', '  sum(x) = 1, x >= 0'], ['4', 'minimise w over y, w'], ['5', '  (A @ y)[i] <= w   for every i'], ['6', 'assert v == w']],
      vars: { x: ONE, v: K.hi, y: TWO, w: K.hi, A: K.rew } } });
    const A = F.axes({ x: 70, y: 60, w: 380, h: 340, xr: [0, 1], yr: [-2, 3], xt: [0, 0.25, 0.5, 0.75, 1], yt: [-2, -1, 0, 1, 2, 3], fy: num, xlab: 'x(A), probability of row A', ylab: 'return of player 1', ylabDx: 40 });
    const line = [['X', -2, 3], ['Y', 2, -1], ['Z', 1, 1]], M = [[3, -1, 1], [-2, 2, 1]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), x4 = k === 4;
      matrix(ctx, { x: 510, y: 66, cw: 46, ch: 40, rows: ['A', 'B'], cols: ['X', 'Y', 'Z'], cell: (i, j) => [num(M[i][j])] });
      if (!x4) {
        A.draw(ctx);
        line.forEach(([n, a, b], i) => fade(ctx, i === 0 ? 1 : G(p, 1), () => { seg(ctx, A.X(0), A.Y(a), A.X(1), A.Y(b), TWO, { width: 2 }); tx(ctx, n, A.X(1) + 18, A.Y(b), { size: 15, color: TWO }); }));
        fade(ctx, G(p, 2), () => { const e = [[0, -2], [0.5, 0.5], [1, -1]].map(([a, b]) => [A.X(a), A.Y(b)]); F.polyline(ctx, { X: v => v, Y: v => v }, e, K.hi, { width: 4 }); });
        fade(ctx, W(p, 1), () => { seg(ctx, A.X(0.8), A.Y(-2), A.X(0.8), A.Y(3), C.GREY_B, { dash: [5, 5] }); [[2, 'X'], [-0.4, 'Y'], [1, 'Z']].forEach(([v]) => dot(ctx, A.X(0.8), A.Y(v), C.WHITE, 5)); tx(ctx, 'worst case −0.4', A.X(0.78), A.Y(-0.75), { size: 15, color: C.WHITE, align: 'right' }); });
        fade(ctx, only(p, [3, 5]), () => { seg(ctx, A.X(0), A.Y(0.5), A.X(1), A.Y(0.5), K.hi, { dash: [6, 5], width: 1.6 }); dot(ctx, A.X(0.5), A.Y(0.5), K.hi, 7); tx(ctx, 'v = 1/2', A.X(0.12), A.Y(0.5) - 14, { size: 16, color: K.hi }); });
        fade(ctx, W(p, 5), () => { dot(ctx, A.X(1), A.Y(-1), ONE, 7); dot(ctx, A.X(0), A.Y(-2), ONE, 7); });
      } else fade(ctx, W(p, 4), () => {
        tx(ctx, 'player 2 mixes X and Y with 3/8 and 5/8', 260, 90, { size: 16, color: TWO });
        [['row A', '3 · 3/8 − 1 · 5/8', 0.5], ['row B', '−2 · 3/8 + 2 · 5/8', 0.5]].forEach(([n, e, v], i) => { const y = 160 + 80 * i; tx(ctx, n, 60, y, { size: 16, color: ONE, align: 'left' }); mono(ctx, e, 130, y, { size: 15, align: 'left' }); mono(ctx, '= 0.5', 345, y, { size: 16, color: K.rew, align: 'left' }); });
        tx(ctx, 'w = 1/2: no row earns more', 260, 320, { size: 16, color: K.hi }); tx(ctx, 'Z would cost player 2 one instead of a half', 260, 360, { size: 15 });
      });
      const R = { x: 480, y: 200 }, facts = [null, [['X', '2.0'], ['Y', '−0.4'], ['Z', '1.0']], null, [['x', '(½, ½)'], ['v', '0.5']], [['y', '(⅜, ⅝, 0)'], ['w', '0.5']], [['best row', '−1'], ['best column', '1'], ['mixed', '0.5']]][k];
      if (facts) fade(ctx, W(p, k), () => F.facts(ctx, R.x, R.y, 172, facts.map(f => [f[0], f[1], K.rew]), { size: 15, lh: 32 }));
    }, { st: 0 });
    s.step('A zero-sum game of our own. The numbers are paid to player 1, who mixes the rows A and B. Against column X player 1 earns 3 from row A and −2 from row B, and a straight line in between.', { hl: [], tok: ['A'], watch: {}, trace: '' });
    s.step('Each column is a line. For x(A) = 0.8 player 2 would answer with Y, the lowest line there. Player 1 can count on −0.4 and no more.', { hl: ['2'], tok: ['x', 'A'], watch: { 'x(A)': 0.8, 'min': '−0.4' }, trace: '' }, t => go(t, L, 1));
    s.step('The worst case for every mix is the lower edge of the three lines, the **floor**. A constraint for each column says that v may not lie above any line.', { hl: ['2', '3'], tok: ['v', 'A'], watch: {}, trace: '' }, t => go(t, L, 2));
    s.step('Push v up until it touches the peak of the floor. That is the max-min policy: both rows with probability 1/2, and at least 1/2 against anybody.', { hl: ['1'], tok: ['v', 'x'], watch: { x: '(½, ½)', v: '0.5' }, trace: '' }, t => go(t, L, 3));
    s.step('Player 2 solves the mirror image: a mix of columns that keeps every row down. Its **ceiling** w is 1/2 as well. Column Z gets no weight.', { hl: ['4', '5'], tok: ['w', 'y'], watch: { y: '(⅜, ⅝, 0)', w: '0.5' }, trace: '' }, t => go(t, L, 4));
    s.step('Floor and ceiling meet: this is the minimax theorem, and duality of linear programs. With deterministic policies they need not meet. Here the best single row guarantees only −1, and the best single column holds player 1 to 1.', { hl: ['6'], tok: ['v', 'w'], watch: { v: '0.5', w: '0.5' }, trace: '' }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ simplex helper for three actions
  const tri = (x, y, side) => { const h = side * Math.sqrt(3) / 2; return { at: q => [x + side * (q[1] + q[2] * 0 + q[0] * 0.5), y + h * (1 - q[0])], x, y, side, h }; };   // q = (rock, paper, scissors): rock on top, scissors left, paper right
  const triDraw = (ctx, T, o = {}) => {
    const a = T.at([1, 0, 0]), b = T.at([0, 1, 0]), c = T.at([0, 0, 1]);
    [[a, b], [b, c], [c, a]].forEach(([u, v]) => seg(ctx, ...u, ...v, C.GREY_C, { width: 1.6 }));
    tx(ctx, 'rock', a[0], a[1] - (o.up ?? 14), { size: 14, color: K.act }); tx(ctx, 'paper', b[0] + (o.dx ?? 0), b[1] + 17, { size: 14, color: K.act }); tx(ctx, 'scissors', c[0] - (o.dx ?? 0), c[1] + 17, { size: 14, color: K.act });
  };

  // ------------------------------------------------------------------ Scene 7: exploitability and NashConv
  (function exploit() {
    const s = new Scene('#s-exploit', { height: 470 });
    const T = tri(60, 80, 300), E = D.expl, name = ['rock against rock', '(½, ¼, ¼) against the same', 'uniform against rock', 'uniform against uniform'];
    const L = F.layer(s, (ctx, p) => {
      const k = Math.min(near(p), 3), e = E[k];
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        triDraw(ctx, T, { up: 20 }); tx(ctx, name[k], 210, 32, { size: 16, color: C.WHITE });
        const a = T.at(e.x), b = T.at(e.y), same = Math.hypot(a[0] - b[0], a[1] - b[1]) < 2;
        dot(ctx, ...b, TWO, same ? 11 : 8); dot(ctx, ...a, ONE, 6.5);
        [['reward of each action of player 1', e.q1, e.x, ONE, e.d[0]], ['reward of each action of player 2', e.q2, e.y, TWO, e.d[1]]].forEach(([t, q, x, col, d], i) => {
          const y0 = 100 + 190 * i, u = q.reduce((s2, v, j) => s2 + v * x[j], 0), Y = v => y0 - 45 * v;
          tx(ctx, t, 570, y0 - 74, { size: 14.5, color: col });
          seg(ctx, 440, y0, 700, y0, C.GREY_C);
          q.forEach((v, j) => { const X = 455 + 85 * j; rect(ctx, X, Math.min(Y(v), y0), 50, Math.abs(Y(v) - y0), v === Math.max(...q) && d > 0 ? GAIN : K.rew); mono(ctx, fx(v), X + 25, v >= 0 ? Y(v) - 10 : Y(v) + 12, { size: 14, color: K.rew }); tx(ctx, ['rock', 'paper', 'scissors'][j], X + 25, y0 + 76, { size: 13.5, color: K.act }); });
          F.facts(ctx, 730, y0 - 62, 205, [['earns now', fx(u), K.rew], ['best response', fx(Math.max(...q)), K.rew], ['gain', fx(d), GAIN]], { size: 14.5, lh: 28 });
        });
        F.facts(ctx, 440, 388, 495, [['NashConv = sum of gains', fx(e.n), GAIN], ['exploitability = half', fx(e.e), GAIN]], { size: 15, lh: 27 });
      });
      fade(ctx, W(p, 4), () => {
        tx(ctx, 'exploitability when both players use the same policy', 480, 36, { size: 16, color: C.WHITE });
        const B = tri(300, 80, 360), n = 24;
        D.heat.forEach(([i, j, v]) => { const q = B.at([i / n, j / n, 1 - (i + j) / n]); ctx.save(); ctx.globalAlpha *= 0.06 + 0.94 * v; ctx.fillStyle = GAIN; ctx.beginPath(); ctx.arc(q[0], q[1], 7.6, 0, 7); ctx.fill(); ctx.restore(); });
        triDraw(ctx, B); nashMark(ctx, ...B.at([1 / 3, 1 / 3, 1 / 3]));
        tx(ctx, '1 at each corner', 742, 120, { size: 15, color: GAIN }); tx(ctx, '0 only in the middle', 742, 150, { size: 15, color: K.hi });
      });
    }, { st: 0 });
    s.step('Rock, paper, scissors. Both players always play rock and earn 0. Player 1’s best response is paper, which would earn 1. The same is true for player 2. So the gains are 1 and 1, NashConv is 2 and exploitability, its half, is 1.');
    s.step('Both mix with (½, ¼, ¼), still too much rock. The best response is paper again, now worth 0.25. Exploitability falls to 0.25.', t => go(t, L, 1));
    s.step('Player 1 is uniform and nobody can gain against it: player 2 has gain 0. But player 2 always plays rock, and player 1 could gain 1 by switching to paper. The score belongs to the pair, and it is 0.5.', t => go(t, L, 2));
    s.step('Both uniform. Every action earns 0, no gain is possible, and exploitability is 0. This is the minimax solution.', t => go(t, L, 3));
    s.step('All policies that both players could share, computed on a grid. Exploitability grows from 0 in the middle to 1 at the corners. It tells how far a pair of policies is from equilibrium without knowing where the equilibrium is.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 8: best-response curves and Nash equilibria
  const sq = (o = {}) => F.axes(Object.assign({ x: 90, y: 50, w: 350, h: 350, xr: [-0.05, 1.05], yr: [-0.05, 1.05], xt: [0, 1 / 3, 1], yt: [0, 1 / 3, 1], fx: v => (v === 0 || v === 1 ? String(v) : '1/3'), fy: v => (v === 0 || v === 1 ? String(v) : '1/3'), xlab: 'p, probability that player 1 stays', ylab: 'q, probability that player 2 stays', ylabDx: 48 }, o));
  const poly = (ctx, A, pts, color, o) => F.polyline(ctx, A, pts, color, o);
  (function nash() {
    const s = new Scene('#s-nash', { height: 480 });
    const A = sq(), B = sq({ xt: [0, 1], yt: [0, 1], xlab: 'p, probability that player 1 cooperates', ylab: 'q, probability that player 2 cooperates', ylabDx: 34 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2, 3, 4]), () => {
        A.draw(ctx);
        poly(ctx, A, [[1, 0], [1, 1 / 3], [0, 1 / 3], [0, 1]], ONE, { width: 4 });
        fade(ctx, G(p, 1), () => poly(ctx, A, [[0, 1], [1 / 3, 1], [1 / 3, 0], [1, 0]], TWO, { width: 3 }));
        fade(ctx, k === 4 ? 0.5 : G(p, 2), () => [[1, 0], [0, 1], [1 / 3, 1 / 3]].forEach(([a, b]) => nashMark(ctx, A.X(a), A.Y(b))));
        tx(ctx, 'best reply of player 1', A.X(0.98), A.Y(1 / 3) - 16, { size: 14, color: ONE, align: 'right' });
        fade(ctx, G(p, 1), () => tx(ctx, 'best reply of player 2', A.X(1 / 3) + 10, A.Y(0.8), { size: 14, color: TWO, align: 'left' }));
      });
      const M = hi => matrix(ctx, { x: 620, y: 86, cw: 110, ch: 62, rows: ['Stay', 'Leave'], cols: ['Stay', 'Leave'], cell: pay(CH), hi });
      fade(ctx, only(p, [0, 1, 2, 3, 4]), () => M(k === 2 ? [[0, 1], [1, 0]] : []));
      const info = [['staying minus leaving, for player 1', '7(1 − q) − (2q + 6(1 − q)) = 1 − 3q', 'stay if q < 1/3, leave if q > 1/3'], ['the game is symmetric, so for player 2', '1 − 3p', 'stay if p < 1/3, leave if p > 1/3']];
      [0, 1].forEach(i => fade(ctx, W(p, i), () => { tx(ctx, info[i][0], 720, 270, { size: 15.5 }); mono(ctx, info[i][1], 720, 304, { size: 15.5, color: GAIN }); tx(ctx, info[i][2], 720, 338, { size: 15.5, color: [ONE, TWO][i] }); }));
      fade(ctx, W(p, 2), () => F.facts(ctx, 540, 240, 370, [['(p, q) = (1, 0)', '7, 2', K.rew], ['(p, q) = (0, 1)', '2, 7', K.rew], ['(p, q) = (1/3, 1/3)', '4.67, 4.67', K.rew]], { title: 'Three equilibria and their returns', size: 15.5, lh: 36 }));
      fade(ctx, W(p, 3), () => F.facts(ctx, 540, 240, 370, [['p = 1/3: player 2 stays', '7 · 2/3 = 14/3', TWO], ['player 2 leaves', '2/3 + 4 = 14/3', TWO], ['q = 1/3: player 1 stays', '7 · 2/3 = 14/3', ONE], ['player 1 leaves', '2/3 + 4 = 14/3', ONE]], { title: 'The indifference condition', size: 15, lh: 34 }));
      fade(ctx, W(p, 4), () => {
        dot(ctx, A.X(0.5), A.Y(0.5), C.WHITE, 6); vec(ctx, A.X(0.5), A.Y(0.5), A.X(0.27), A.Y(0.5), ONE, { width: 3 }); vec(ctx, A.X(0.5), A.Y(0.5), A.X(0.5), A.Y(0.27) + 0, TWO, { width: 3 });
        F.facts(ctx, 540, 240, 370, [['p = q = 1/2: returns', '3.75, 3.75', K.rew], ['leaving would earn', '4', K.rew], ['gain of each player', '0.25', GAIN], ['NashConv', '0.5', GAIN]], { title: 'Not an equilibrium', size: 15.5, lh: 34 });
      });
      fade(ctx, W(p, 5), () => {
        B.draw(ctx); seg(ctx, B.X(0), B.Y(0), B.X(0), B.Y(1), ONE, { width: 4 }); seg(ctx, B.X(0), B.Y(0), B.X(1), B.Y(0), TWO, { width: 4 }); nashMark(ctx, B.X(0), B.Y(0));
        tx(ctx, 'player 1 defects for every q', B.X(0) + 14, B.Y(0.8), { size: 14.5, color: ONE, align: 'left' }); tx(ctx, 'player 2 defects for every p', B.X(0.97), B.Y(0) - 18, { size: 14.5, color: TWO, align: 'right' });
        matrix(ctx, { x: 650, y: 86, cw: 110, ch: 62, rows: ['Cooperate', 'Defect'], cols: ['Cooperate', 'Defect'], cell: pay(PD), hi: [[1, 1]] });
        F.facts(ctx, 540, 260, 370, [['against cooperate: 0 instead of −1', 'gain 1', GAIN], ['against defect: −3 instead of −5', 'gain 2', GAIN], ['only equilibrium: both defect', '−3, −3', K.rew]], { title: 'Defecting is better in both columns', size: 15, lh: 34 });
      });
    }, { st: 0 });
    s.step('A point in the square is a pair of policies for Chicken. The teal line is player 1’s best reply to each q: stay if the other rarely stays, leave if the other often stays. At q = 1/3 staying and leaving are equally good, so every p is a best reply.');
    s.step('The same for player 2, in maroon, as a function of p.', t => go(t, L, 1));
    s.step('**Nash equilibrium:** a point on both curves. Each policy is a best reply to the other, and no player can gain alone. Chicken has three such points, two pure ones and one mixed.', t => go(t, L, 2));
    s.step('**Check a mixed equilibrium** by indifference: every action that a player uses must earn the same, and no unused action may earn more. Note who fixes what: my p makes the other player indifferent. It does not come from my own rewards.', t => go(t, L, 3));
    s.step('Two fair coins fail the test. Each player would gain 0.25 by always leaving. The arrows show the direction of the gain for each player, with the other held fixed.', t => go(t, L, 4));
    s.step('**The dilemma** has one crossing. Defecting is the best reply to everything, so both defect and get −3, although both would get −1 by cooperating. Being an equilibrium says nothing about being good.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: quantal response equilibria
  (function qre() {
    const s = new Scene('#s-qre', { height: 480 });
    const A = sq(), Q = D.qre, soft = a => Array.from({ length: 101 }, (_, i) => [1 / (1 + Math.exp(-(1 - 3 * i / 100) / a)), i / 100]);
    const P = F.axes({ x: 540, y: 50, w: 380, h: 350, xr: [-0.05, 1.2], yr: [-0.05, 1.05], xt: [0, 0.2, 0.4, 0.6, 0.8, 1, 1.2], yt: [0, 1 / 3, 1], fy: v => (v === 0 || v === 1 ? String(v) : '1/3'), xlab: 'temperature α', ylab: 'p, probability that player 1 stays', ylabDx: 48 });
    const T = tri(70, 70, 330), Z = D.qre0, B = F.axes({ x: 540, y: 60, w: 380, h: 330, xr: [0.01, 10], yr: [0, 1.2], logx: true, xt: [0.01, 0.1, 1, 10], yt: [0, 0.2, 0.4, 0.6, 0.8, 1, 1.2], xlab: 'temperature α (logarithmic scale)', ylab: 'exploitability', ylabDx: 44 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), al = k === 0 ? 1 : k === 1 ? 0.5 : 0.1;
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        A.draw(ctx);
        const aa = k <= 1 ? al : k === 2 ? 0.5 : 0.1;
        poly(ctx, A, soft(aa), ONE, { width: 3 }); poly(ctx, A, soft(aa).map(([a, b]) => [b, a]), TWO, { width: 3 });
        (k === 0 ? Q.at['1'] : k < 3 ? Q.at['0.5'] : [[1, 0], [0.3535, 0.3535], [0, 1]]).forEach(([a, b]) => { dot(ctx, A.X(a), A.Y(b), '#000', 8); dot(ctx, A.X(a), A.Y(b), C.WHITE, 6); });
        tx(ctx, `soft best replies at α = ${aa}`, 265, 28, { size: 15 });
      });
      fade(ctx, only(p, [2, 3]), () => {
        P.draw(ctx); poly(ctx, P, Q.sym, C.WHITE, { width: 3 }); poly(ctx, P, Q.low, ONE, { width: 3 }); poly(ctx, P, Q.high, ONE, { width: 3 });
        tx(ctx, 'all solutions, for each α', 730, 28, { size: 15 });
        fade(ctx, W(p, 2), () => { seg(ctx, P.X(0.5), P.Y(0), P.X(0.5), P.Y(1), K.hi, { dash: [5, 5] }); [0.8511, 0.4005, 0.0428].forEach(v => { dot(ctx, P.X(0.5), P.Y(v), '#000', 8); dot(ctx, P.X(0.5), P.Y(v), C.WHITE, 6); }); tx(ctx, 'α = 0.729', P.X(Q.ac) + 6, P.Y(0.49), { size: 14.5, align: 'left', color: C.WHITE }); });
        fade(ctx, W(p, 3), () => [1, 1 / 3, 0].forEach(v => nashMark(ctx, P.X(0), P.Y(v))));
      });
      fade(ctx, only(p, [0, 1]), () => {
        const q = k === 0 ? 0.4288 : 1 / 3, d = 1 - 3 * q;
        F.facts(ctx, 540, 100, 380, k === 0 ? [['p = q', '0.429', C.WHITE], ['staying minus leaving', fx(d, 3), GAIN], ['softmax gives back', '0.429', C.WHITE], ['Nash equilibrium would be', '0.333']] : [['first solution (p, q)', '0.851, 0.043', C.WHITE], ['second', '0.401, 0.401', C.WHITE], ['third', '0.043, 0.851', C.WHITE]], { title: k === 0 ? 'One solution at α = 1' : 'Three solutions at α = 0.5', size: 15.5, lh: 36 });
      });
      fade(ctx, W(p, 4), () => {
        triDraw(ctx, T); tx(ctx, 'policy of player 1, from α = 10 to 0.01', 235, 28, { size: 15 });
        F.polyline(ctx, { X: v => v, Y: v => v }, Z.x.map(q => T.at(q)), ONE, { width: 3 }); nashMark(ctx, ...T.at([0.25, 0.5, 0.25]));
        const q = T.at(Z.x[0]); dot(ctx, ...q, ONE, 5); tx(ctx, 'α = 10', q[0] - 10, q[1] - 14, { size: 14, color: ONE, align: 'right' }); tx(ctx, 'Nash (¼, ½, ¼)', T.at([0.25, 0.5, 0.25])[0] + 6, T.at([0.25, 0.5, 0.25])[1] + 24, { size: 14, color: K.hi });
        B.draw(ctx); poly(ctx, B, Z.al.map((a, i) => [a, Z.e[i]]), GAIN, { width: 3 }); poly(ctx, B, Z.al.map(a => [a, a * Math.log(3)]).filter(v => v[1] <= 1.2), C.GREY_B, { dash: [6, 5] });
        tx(ctx, 'bound α log 3', B.X(0.62), B.Y(0.95), { size: 14.5, align: 'right' }); tx(ctx, 'measured', B.X(2.2), B.Y(0.36), { size: 14.5, color: GAIN });
      });
    }, { st: 0 });
    s.step('**Soft best replies.** Each player uses a softmax with temperature α in place of the maximum. The steps of the previous scene become smooth curves. At α = 1 they cross once, at the white dot: a **quantal response equilibrium**. Both stay with probability 0.429, more often than at the Nash equilibrium.');
    s.step('Colder: α = 0.5. The curves are steeper and now cross three times. Each crossing is a quantal response equilibrium.', t => go(t, L, 1));
    s.step('All solutions for all temperatures. Above α = 0.729 there is one, below there are three. The white dots are the three of α = 0.5. In this general-sum game a little entropy does not make the solution unique, a lot does.', t => go(t, L, 2));
    s.step('As α goes to 0 the branches run into the three Nash equilibria, the yellow rings. The left picture is at α = 0.1. The solution that comes from high temperatures by gradual cooling ends at the mixed one here.', t => go(t, L, 3));
    s.step('**Zero-sum:** rock, paper, scissors where rock’s win pays 2. At each temperature there is one solution. Cooling leads it to the Nash equilibrium, and its exploitability stays below α log 3.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 10: correlated equilibrium
  (function ce() {
    const s = new Scene('#s-ce', { height: 500 });
    const A = plane({ x: 580, y: 56, w: 340, h: 340, xr: [0, 8], yr: [0, 8], xt: [0, 2, 4, 6, 8], yt: [0, 2, 4, 6, 8], gridX: true });
    const J = [[[1, 2], [2, 4], 9], [[0, 1], [1, 1], 3], [[0, 1], [1, 1], 3], [[0, 1], [1, 1], 3], [[0, 1], [1, 2], 4], [[0, 0], [0, 1], 1], [[1, 2], [2, 0], 5]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), j = J[k], frac = v => (v === 0 ? '0' : v === j[2] ? '1' : `${v}/${j[2]}`);
      tx(ctx, ['two independent mixes', 'the referee of p. 130', 'the referee of p. 130', 'the referee of p. 130', 'the best referee', 'a referee nobody obeys', 'the worst referee that is obeyed'][k], 250, 30, { size: 16, color: C.WHITE });
      matrix(ctx, { x: 130, y: 86, cw: 120, ch: 72, rows: ['Stay', 'Leave'], cols: ['Stay', 'Leave'], cell: (a, b) => [frac(j[a][b])], sub: (a, b) => `pays ${CH[a][b][0]}, ${CH[a][b][1]}`, tint: (a, b) => j[a][b] / j[2], tintColor: INFO, hi: k === 1 || k === 4 || k === 5 ? [[1, 0], [1, 1]] : k === 2 ? [[0, 0], [0, 1]] : [] });
      const told = (t, rows) => F.facts(ctx, 60, 270, 450, rows, { title: t, size: 15, lh: 34 });
      fade(ctx, W(p, 0), () => told('The mixed Nash equilibrium as a table', [['probability of a crash', '1/9', K.bad], ['return of each player', '4.67', K.rew]]));
      fade(ctx, W(p, 1), () => told('Player 1 is told “leave”', [['player 2 was told stay or leave with', '1/2, 1/2', INFO], ['obey: 2 · ½ + 6 · ½', '4', K.rew], ['stay instead: 0 · ½ + 7 · ½', '3.5', K.rew]]));
      fade(ctx, W(p, 2), () => told('Player 1 is told “stay”', [['player 2 was told', 'leave, for sure', INFO], ['obey', '7', K.rew], ['leave instead', '6', K.rew]]));
      fade(ctx, W(p, 3), () => told('Return of each player', [['the referee: (7 + 2 + 6) / 3', '5', K.rew], ['mixed Nash equilibrium', '4.67', K.rew]]));
      fade(ctx, W(p, 4), () => told('Player 1 is told “leave”', [['obey: 2 · ⅓ + 6 · ⅔', '4.67', K.rew], ['stay instead: 0 · ⅓ + 7 · ⅔', '4.67', K.rew], ['return of each player', '5.25', K.rew]]));
      fade(ctx, W(p, 5), () => told('Player 1 is told “leave”', [['obey', '6', K.rew], ['stay instead', '7', K.rew], ['gain from disobeying', '1', GAIN]]));
      fade(ctx, W(p, 6), () => told('Player 1 is told “stay”', [['obey: 0 · ⅓ + 7 · ⅔', '4.67', K.rew], ['leave instead: 2 · ⅓ + 6 · ⅔', '4.67', K.rew], ['return of each player', '3.60', K.rew]]));
      A.draw(ctx);
      fade(ctx, G(p, 4), () => { const c = D.ceChicken.map(([a, b]) => [A.X(a), A.Y(b)]); area(ctx, c, INFO, 0.25); c.forEach((q, i) => seg(ctx, ...q, ...c[(i + 1) % c.length], INFO, { width: 2 })); tx(ctx, 'correlated equilibria', A.X(2.9), A.Y(2.35), { size: 14, color: INFO }); });
      N3.forEach(([a, b]) => nashMark(ctx, A.X(a), A.Y(b)));
      tx(ctx, '○ Nash equilibria', A.X(0.2), A.Y(0.45), { size: 14, color: K.hi, align: 'left' });
      fade(ctx, k === 3 ? G(p, 3) : 0, () => { dot(ctx, A.X(5), A.Y(5), C.WHITE, 6); tx(ctx, '(5, 5)', A.X(5) + 14, A.Y(5) - 8, { size: 14.5, color: C.WHITE, align: 'left' }); });
      const here = { 4: [5.25, 5.25, '(5.25, 5.25)'], 5: [6, 6, '(6, 6)'], 6: [3.6, 3.6, '(3.6, 3.6)'] }[k];
      if (here) fade(ctx, W(p, k), () => { dot(ctx, A.X(here[0]), A.Y(here[1]), k === 5 ? K.bad : C.WHITE, 6); tx(ctx, here[2], A.X(here[0]) + (k === 6 ? -12 : 12), A.Y(here[1]) + (k === 6 ? 8 : -12), { size: 14.5, color: k === 5 ? K.bad : C.WHITE, align: k === 6 ? 'right' : 'left' }); });
    }, { st: 0 });
    s.step('The mixed equilibrium of Chicken as a joint distribution. The players randomise independently, so the table is a product, and a crash happens one time in nine.');
    s.step('**A referee** draws a cell from this table and tells each driver only their own part. Told “leave”, player 1 knows that the other was told stay or leave with even odds. Obeying is worth 4, staying 3.5.', t => go(t, L, 1));
    s.step('Told “stay”, player 1 knows that the other must have been told “leave”. Obeying is worth 7, leaving 6. The other driver’s case is the same. Nobody gains by disobeying after seeing the recommendation: a **correlated equilibrium**.', t => go(t, L, 2));
    s.step('Each driver earns 5, more than the 4.67 of the mixed equilibrium. The crash never happens. If both drivers mixed independently, it would sometimes happen.', t => go(t, L, 3));
    s.step('**The whole set.** The conditions are linear in the joint distribution, so linear programs find all corners. The blue region has four corners and contains the Nash points. The best sum comes from recommending “both leave” half the time. Then obeying and staying tie.', t => go(t, L, 4));
    s.step('Why not recommend “both leave” always? Told “leave”, a driver would know that the other leaves too, and would stay for 7. The point (6, 6) lies outside the set.', t => go(t, L, 5));
    s.step('A referee can also do harm. This one is obeyed and gives each driver 3.60, less than the mixed Nash equilibrium. Correlation widens the set of outcomes in both directions.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: coarse correlated equilibrium
  (function cce() {
    const s = new Scene('#s-cce', { height: 480 });
    const A = plane({ x: 580, y: 60, w: 330, h: 330, xr: [0, 1], yr: [0, 1], xt: [0, 1 / 3, 1 / 2, 2 / 3, 1], yt: [0, 1 / 3, 1 / 2, 2 / 3, 1], fx: v => ({ 0: '0', 1: '1', 0.5: '1/2' }[v] || (v < 0.5 ? '1/3' : '2/3')), fy: v => ({ 0: '0', 1: '1', 0.5: '1/2' }[v] || (v < 0.5 ? '1/3' : '2/3')), ylabDx: 46, gridX: true });
    const N = ['Rock', 'Paper', 'Scissors'], CY = [[[0, 0], [0, 1], [1, 0]], [[1, 0], [0, 0], [0, 1]], [[0, 1], [1, 0], [0, 0]]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2]), () => {
        tx(ctx, 'rock, paper, scissors with a copying referee', 270, 34, { size: 16, color: C.WHITE });
        matrix(ctx, { x: 110, y: 90, cw: 108, ch: 84, rows: N.map(n => (n === 'Scissors' ? 'Scis.' : n)), cols: N, cell: (i, j) => [i === j ? '1/3' : '0'], tint: (i, j) => (i === j ? 1 : 0), tintColor: INFO, hi: k === 2 ? [[0, 0], [0, 1], [0, 2]] : [] });
        const bars = (title, vals, col, txt) => { tx(ctx, title, 710, 80, { size: 15.5 }); const y0 = 240; seg(ctx, 570, y0, 850, y0, C.GREY_C); vals.forEach((v, i) => { const X = 585 + 95 * i; rect(ctx, X, Math.min(y0, y0 - 90 * v), 55, Math.abs(90 * v), i === 1 && k === 2 ? GAIN : K.rew); mono(ctx, fx(v, 0), X + 27, v < 0 ? y0 + 105 : y0 - 90 * v - 12, { size: 15, color: K.rew }); tx(ctx, N[i], X + 27, y0 + 130, { size: 14, color: K.act }); }); tx(ctx, txt, 710, 420, { size: 15.5, color: col }); };
        fade(ctx, W(p, 0), () => F.facts(ctx, 560, 130, 340, [['both play', 'the same action'], ['every round', 'a draw'], ['return', '0, 0', K.rew]], { title: 'If both obey', size: 15.5, lh: 36 }));
        fade(ctx, W(p, 1), () => bars('a fixed reply, chosen before the draw, earns', [0, 0, 0], K.rew, 'obeying earns 0 too: no gain'));
        fade(ctx, W(p, 2), () => bars('player 1 is told “rock”. Its actions earn', [0, 1, -1], GAIN, 'paper gains 1: not obeyed'));
      });
      fade(ctx, W(p, 3), () => {
        tx(ctx, 'win 1, lose or draw 0', 260, 34, { size: 16, color: C.WHITE });
        matrix(ctx, { x: 110, y: 90, cw: 108, ch: 84, rows: N.map(n => (n === 'Scissors' ? 'Scis.' : n)), cols: N, cell: pay(CY) });
        A.draw(ctx); const c = D.cycle.cce.map(([a, b]) => [A.X(a), A.Y(b)]); area(ctx, c, C.PURPLE_A, 0.22); c.forEach((q, i) => seg(ctx, ...q, ...c[(i + 1) % 3], C.PURPLE_A, { width: 2 }));
        seg(ctx, A.X(1 / 3), A.Y(1 / 3), A.X(0.5), A.Y(0.5), INFO, { width: 6 }); nashMark(ctx, A.X(1 / 3), A.Y(1 / 3));
        tx(ctx, 'coarse correlated: the triangle', A.X(0.98), A.Y(0.9), { size: 14, color: C.PURPLE_A, align: 'right' }); tx(ctx, 'correlated: the segment', A.X(0.98), A.Y(0.82), { size: 14, color: INFO, align: 'right' }); tx(ctx, 'Nash: its lower end', A.X(0.98), A.Y(0.74), { size: 14, color: K.hi, align: 'right' });
      });
    }, { st: 0 });
    s.step('Another referee, for rock, paper, scissors. It draws one of the three actions and sends the same one to both players. If both obey, every round is a draw.');
    s.step('**Decide before the draw.** A player who leaves the scheme without having heard a recommendation commits to one action, say paper. The other’s action is then uniform, and paper earns 0. So does everything else. The scheme is a **coarse correlated equilibrium**.', t => go(t, L, 1));
    s.step('**Decide after the draw.** A player who has heard “rock” knows that the other plays rock and switches to paper for a sure win. So the scheme is no correlated equilibrium. The two notions differ in what the deviator knows.', t => go(t, L, 2));
    s.step('The sets of returns in a general-sum variant of the game. The coarse equilibria fill the triangle, the correlated ones only a segment on its axis, and the single Nash equilibrium is the lower end. Each notion contains the next.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 12: Pareto, welfare, fairness, and repetition
  (function pareto() {
    const s = new Scene('#s-pareto', { height: 490 });
    const A = plane({ x: 80, y: 40, w: 380, h: 380, xr: [0, 8], yr: [0, 8], xt: [0, 2, 4, 6, 8], yt: [0, 2, 4, 6, 8], gridX: true });
    const B = plane({ x: 80, y: 40, w: 380, h: 380, xr: [-6, 1], yr: [-6, 1], xt: [-6, -5, -4, -3, -2, -1, 0, 1], yt: [-6, -5, -4, -3, -2, -1, 0, 1], gridX: true });
    const fr = [[2, 7], [6, 6], [7, 2]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        A.draw(ctx); D.cloud.forEach(([a, b]) => dot(ctx, A.X(a), A.Y(b), C.GREY_C, 1.7));
        fade(ctx, k === 1 ? 1 : 0, () => { rect(ctx, A.X(14 / 3), A.Y(8), A.X(8) - A.X(14 / 3), A.Y(14 / 3) - A.Y(8), K.bad, 0.2); });
        fade(ctx, G(p, 2), () => poly(ctx, A, fr, K.val, { width: 5 }));
        fade(ctx, W(p, 3), () => { seg(ctx, A.X(4), A.Y(8), A.X(8), A.Y(4), K.rew, { dash: [7, 5] }); poly(ctx, A, Array.from({ length: 36 }, (_, i) => { const x = 4.5 + i * 0.1; return [x, 36 / x]; }), C.WHITE, { dash: [3, 5], width: 2.4 }); dot(ctx, A.X(6), A.Y(6), C.WHITE, 6); });
        N3.forEach(([a, b]) => nashMark(ctx, A.X(a), A.Y(b)));
      });
      const R = (t, rows, y = 90) => F.facts(ctx, 520, y, 400, rows, { title: t, size: 15.5, lh: 36 });
      fade(ctx, W(p, 0), () => R('Chicken, equation (5.29)', [['grey', 'independent policies'], ['yellow rings', 'Nash equilibria', K.hi]]));
      fade(ctx, W(p, 1), () => R('The mixed equilibrium (4.67, 4.67)', [['at least as good for both', 'red corner', K.bad], ['for example, both leave', '6, 6', K.rew]]));
      fade(ctx, W(p, 2), () => R('Pareto optimal', [['one end', '2, 7', K.rew], ['the bend', '6, 6', K.rew], ['other end', '7, 2', K.rew], ['mixed equilibrium', 'dominated', K.bad]]));
      fade(ctx, W(p, 3), () => R('Welfare W (gold), fairness F (white)', [['(6, 6)', 'W = 12, F = 36', K.rew], ['(7, 2)', 'W = 9, F = 14', K.rew], ['(4.67, 4.67)', 'W = 9.33, F = 21.8', K.rew]]));
      fade(ctx, only(p, [4, 5]), () => {
        B.draw(ctx); const q = [[-1, -1], [0, -5], [-3, -3], [-5, 0]].map(([a, b]) => [B.X(a), B.Y(b)]);
        area(ctx, [q[0], q[1], q[2], q[3]], C.GREY_B, 0.14); poly(ctx, B, [[-5, 0], [-1, -1], [0, -5]], K.val, { width: 5 });
        q.forEach(z => dot(ctx, ...z, K.rew, 5)); nashMark(ctx, B.X(-3), B.Y(-3));
        tx(ctx, 'both cooperate', B.X(-1) - 10, B.Y(-1) + 16, { size: 14, color: K.rew, align: 'right' }); tx(ctx, 'both defect', B.X(-3) + 14, B.Y(-3) + 4, { size: 14, color: K.hi, align: 'left' });
      });
      fade(ctx, W(p, 4), () => R('Prisoner’s dilemma', [['equilibrium', '−3, −3', K.rew], ['both cooperate', '−1, −1', K.rew], ['Pareto optimal', 'green line', K.val]]));
      fade(ctx, W(p, 5), () => R('The product rule on losses', [['both cooperate: (−1)(−1)', 'F = 1', K.rew], ['both defect: (−3)(−3)', 'F = 9', K.rew], ['with 5 added to every reward', '16 and 4', K.rew]]));
      fade(ctx, W(p, 6), () => {
        tx(ctx, 'against tit-for-tat, discount γ', 480, 34, { size: 16, color: C.WHITE });
        const rows = [['always cooperate', [-1, -1, -1, -1, -1], 'the reference'], ['defect once', [0, -5, -1, -1, -1], 'pays if γ < 1/4'], ['always defect', [0, -3, -3, -3, -3], 'pays if γ < 1/3']];
        ['round 1', '2', '3', '4', '5'].forEach((t, i) => tx(ctx, t, 300 + 80 * i, 90, { size: 14 }));
        rows.forEach(([n, v, t], i) => { const y = 145 + 85 * i; tx(ctx, n, 60, y, { size: 16, color: ONE, align: 'left' }); v.forEach((r, j) => { panel(ctx, 270 + 80 * j, y - 22, 60, 44, { color: K.rew, fill: K.rew, fillAlpha: 0.1, radius: 6 }); mono(ctx, num(r), 300 + 80 * j, y, { size: 16, color: K.rew }); }); tx(ctx, t, 810, y, { size: 16, color: i ? GAIN : C.GREY_A }); });
        tx(ctx, 'for γ ≥ 1/3 no reply to tit-for-tat beats cooperating', 480, 420, { size: 16, color: K.hi });
      });
    }, { st: 0 });
    s.step('Every pair of independent policies for Chicken gives a point. This is Figure 5.4 of the survey, computed again on a grid. The three rings are the Nash equilibria.');
    s.step('**Pareto dominated.** The red corner holds all returns that are at least as good for both players as the mixed equilibrium. It contains grey points, for example (6, 6). So the mixed equilibrium is not Pareto optimal.', t => go(t, L, 1));
    s.step('**Pareto optimal** are the points with an empty corner, here the green edge. The two pure equilibria are its ends. The bend (6, 6) is no equilibrium.', t => go(t, L, 2));
    s.step('**Welfare** adds the returns, **fairness** multiplies them. The gold line has W = 12 and the white curve F = 36, the largest values that touch the set. Both touch it at (6, 6), where each driver would like to deviate.', t => go(t, L, 3));
    s.step('In the dilemma the only equilibrium is dominated by “both cooperate”. All three other cells are Pareto optimal. Equilibrium and optimality are answers to different questions.', t => go(t, L, 4));
    s.step('A trap: the product assumes that returns are positive. The dilemma counts losses, and minus times minus is plus. The largest product belongs to “both defect”. Measured as years saved out of five, the order is right again.', t => go(t, L, 5));
    s.step('**Repetition can rescue cooperation.** Tit-for-tat starts with cooperation and then copies the other’s last action. We solved the problem of its opponent exactly: from γ = 1/3 on, cooperating is a best reply. Two tit-for-tat players are then in equilibrium.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 13: regret matching, average and last iterate
  (function regret() {
    const s = new Scene('#s-regret', { width: 660, height: 490, code: { title: 'Regret matching, player 1', lang: 'py',
      lines: [['1', 'pos = max(R, 0)'], ['2', 'x = pos / sum(pos)'], ['3', 'q = A @ y'], ['4', 'R += q - x @ q'], ['5', 'x_avg = mean of all x so far']],
      vars: { R: GAIN, pos: GAIN, x: ONE, y: TWO, q: K.rew, x_avg: C.WHITE } } });
    const T = tri(60, 60, 380), H = tri(130, 60, 420), M = D.rm, N = [0.25, 0.5, 0.25], id = { X: v => v, Y: v => v };
    const A = F.axes({ x: 80, y: 60, w: 540, h: 320, xr: [1, 10000], yr: [0.01, 4], logx: true, logy: true, xt: [1, 10, 100, 1000, 10000], yt: [0.01, 0.1, 1], xlab: 'round (logarithmic scale)', ylab: 'NashConv (logarithmic scale)', ylabDx: 50 });
    const Rs = [[1, 0, 0], [1, -0.333, -0.667], [1, 0.667, 0.533]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2, 3, 4]), () => {
        triDraw(ctx, T); nashMark(ctx, ...T.at(N)); tx(ctx, 'Nash', T.at(N)[0] + (near(p) === 4 ? 0 : 28), T.at(N)[1] + (near(p) === 4 ? 40 : 0), { size: 14, color: K.hi });
        const n = [1, 2, 3, 40, 40][k], xs = M.x.slice(0, n).map(q => T.at(q));
        fade(ctx, k === 4 ? 0.35 : 1, () => { if (n > 1) F.polyline(ctx, id, xs, ONE, { width: 2 }); xs.forEach(q => dot(ctx, ...q, ONE, k < 3 ? 6 : 3.5)); });
        if (k === 1) tx(ctx, 'x stays on rock', T.at([1, 0, 0])[0] + 20, T.at([1, 0, 0])[1] + 6, { size: 14, color: ONE, align: 'left' });
        if (k === 2) tx(ctx, 'round 3', xs[2][0] + 14, xs[2][1] + 2, { size: 14, color: ONE, align: 'left' });
        fade(ctx, W(p, 4), () => { F.polyline(ctx, id, M.ax.map(q => T.at(q)), C.WHITE, { width: 3 }); tx(ctx, 'average', T.at(M.ax[0])[0] + 18, T.at(M.ax[0])[1] + 10, { size: 14, color: C.WHITE, align: 'left' }); });
      });
      fade(ctx, only(p, [0, 1, 2]), () => {
        const v = Rs[Math.min(k, 2)], y0 = 200;
        tx(ctx, `regrets before round ${k + 1}`, 550, 100, { size: 14.5, color: GAIN }); seg(ctx, 470, y0, 640, y0, C.GREY_C);
        v.forEach((r, i) => { const X = 478 + 54 * i; rect(ctx, X, Math.min(y0, y0 - 60 * r), 40, Math.abs(60 * r), GAIN); mono(ctx, fx(r), X + 20, r >= 0 ? y0 - 60 * r - 11 : y0 - 60 * r + 13, { size: 13, color: GAIN }); tx(ctx, ['rock', 'paper', 'sciss.'][i], X + 20, y0 + 74, { size: 13, color: K.act }); });
      });
      fade(ctx, W(p, 3), () => tx(ctx, 'rounds 1 to 40', 550, 110, { size: 15, color: ONE }));
      fade(ctx, W(p, 4), () => tx(ctx, 'rounds 1 to 10,000', 550, 110, { size: 15, color: C.WHITE }));
      fade(ctx, W(p, 5), () => { A.draw(ctx); poly(ctx, A, M.marks.map((m, i) => [m, M.last[i]]), ONE, { width: 2.4 }); poly(ctx, A, M.marks.map((m, i) => [m, M.avg[i]]), C.WHITE, { width: 3 }); tx(ctx, 'policies of the current round', A.X(900), A.Y(0.62), { size: 14.5, color: ONE }); tx(ctx, 'average policies: 0.023', A.X(200), A.Y(0.034), { size: 14.5, color: C.WHITE }); });
      fade(ctx, W(p, 6), () => { triDraw(ctx, H); F.polyline(ctx, id, D.hedge.x.map(q => H.at(q)), ONE, { width: 1.8 }); dot(ctx, ...H.at(D.hedge.x[0]), C.WHITE, 5); nashMark(ctx, ...H.at(N)); tx(ctx, 'white dot: start', 560, 90, { size: 14.5, color: C.WHITE }); tx(ctx, 'ring: Nash', 560, 116, { size: 14.5, color: K.hi }); });
    }, { st: 0 });
    s.step('**Regret** of an action: what it would have earned so far, minus what I earned. Regret matching plays actions in proportion to their positive regret. The game is the version where rock’s win pays 2. We start player 1 with one unit of regret for rock, so round 1 is pure rock.', { hl: ['1', '2'], tok: ['R', 'pos', 'x'], watch: { round: 1, x: '(1, 0, 0)' }, trace: '' });
    s.step('Player 2 began uniform, so rock earned 0.33 and the others 0 and −0.33. Rock was played, its regret stays 1. The others fall below 0. Round 2 is rock again.', { hl: ['3', '4'], tok: ['q', 'R', 'x', 'y'], watch: { round: 2, x: '(1, 0, 0)' }, trace: 'R = (1, −0.33, −0.67)' }, t => go(t, L, 1));
    s.step('In round 2 the opponent had moved to 80 percent paper, and rock earned −0.80. Now paper and scissors have positive regret as well, and the policy mixes all three.', { hl: ['1', '2', '3', '4'], tok: ['R', 'pos', 'x'], watch: { round: 3, x: '(0.45, 0.30, 0.24)' }, trace: 'R = (1, 0.67, 0.53)' }, t => go(t, L, 2));
    s.step('Forty rounds. The policy rushes around the triangle, mostly along its edge. Both players chase each other and neither settles.', { hl: ['1', '2', '3', '4'], tok: ['x'], watch: { round: 40 }, trace: '' }, t => go(t, L, 3));
    s.step('The **average** of the policies circles in towards the Nash equilibrium (¼, ½, ¼). After 10,000 rounds it is (0.257, 0.496, 0.247).', { hl: ['5'], tok: ['x_avg'], watch: { round: '10,000' }, trace: '' }, t => go(t, L, 4));
    s.step('NashConv of both, with expected rewards. For the average it equals the sum of the two average regrets, and falls to 0.023. For the current policies it never fell below 1.1 after round 1,000. Which policy you keep decides what you get.', { hl: ['5'], tok: ['x_avg', 'x'], watch: { round: '10,000', average: '0.023', last: '2.79' }, trace: '' }, t => go(t, L, 5));
    s.step('Another rule: exponential weights with a constant rate of 0.1, started close to the equilibrium. The average policies stay near it. In every round the pair of current policies moves further away from it, measured by KL divergence. The spiral shows player 1 for 1,000 rounds. A good average does not make a good last policy.', { hl: [], tok: ['x'], watch: { round: '1,000', average: '0.023', last: '1.12' }, trace: '' }, t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 14: no regret in a general-sum game
  (function general() {
    const s = new Scene('#s-general', { height: 470 });
    const A = plane({ x: 80, y: 50, w: 340, h: 340, xr: [0.3, 0.7], yr: [0.3, 0.7], xt: [0.3, 0.4, 0.5, 0.6, 0.7], yt: [0.3, 0.4, 0.5, 0.6, 0.7], gridX: true, ylabDx: 44 }), P = D.cyclePath;
    const B = F.axes({ x: 540, y: 60, w: 380, h: 320, xr: [10, 20000], yr: [0, 0.2], logx: true, xt: [10, 100, 1000, 10000], yt: [0, 0.05, 0.1, 0.15, 0.2], xlab: 'round (logarithmic scale)', ylab: 'largest gain from deviating', ylabDx: 56 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2]), () => {
        A.draw(ctx); const c = D.cycle.cce.map(([a, b]) => [A.X(a), A.Y(b)]); area(ctx, c, C.PURPLE_A, 0.22); c.forEach((q, i) => seg(ctx, ...q, ...c[(i + 1) % 3], C.PURPLE_A, { width: 2 }));
        seg(ctx, A.X(1 / 3), A.Y(1 / 3), A.X(0.5), A.Y(0.5), INFO, { width: 6 }); nashMark(ctx, A.X(1 / 3), A.Y(1 / 3));
        fade(ctx, G(p, 1), () => { const q = P.filter(v => v[0] >= 10).map(v => [v[1], v[2]]); poly(ctx, A, q, C.WHITE, { width: 2 }); dot(ctx, A.X(q[q.length - 1][0]), A.Y(q[q.length - 1][1]), C.WHITE, 6); });
      });
      fade(ctx, W(p, 0), () => F.facts(ctx, 540, 110, 380, [['triangle', 'coarse correlated', C.PURPLE_A], ['segment', 'correlated', INFO], ['ring', 'Nash', K.hi]], { title: 'Win 1, lose or draw 0', size: 15.5, lh: 36 }));
      fade(ctx, W(p, 1), () => F.facts(ctx, 540, 110, 380, [['after 20,000 rounds', '0.48, 0.52', K.rew], ['at the Nash equilibrium', '0.33, 0.33', K.rew], ['share of draws at the end', '< 0.0001']], { title: 'Average returns of the two players', size: 15.5, lh: 36 }));
      fade(ctx, W(p, 2), () => { B.draw(ctx); const late = P.filter(v => v[0] >= 10); poly(ctx, B, late.map(v => [v[0], v[3]]), C.PURPLE_A, { width: 3 }); poly(ctx, B, late.map(v => [v[0], v[4]]), INFO, { width: 3 }); tx(ctx, 'after a recommendation: 0.09', B.X(18000), B.Y(0.122), { size: 14.5, color: INFO, align: 'right' }); tx(ctx, 'fixed reply: 0.0004', B.X(18000), B.Y(0.013), { size: 14.5, color: C.PURPLE_A, align: 'right' }); });
      fade(ctx, W(p, 3), () => {
        const Q = plane({ x: 80, y: 50, w: 340, h: 340, xr: [0, 8], yr: [0, 8], xt: [0, 2, 4, 6, 8], yt: [0, 2, 4, 6, 8], gridX: true });
        Q.draw(ctx); const c = D.ceChicken.map(([a, b]) => [Q.X(a), Q.Y(b)]); area(ctx, c, INFO, 0.2); N3.forEach(([a, b]) => { nashMark(ctx, Q.X(a), Q.Y(b)); dot(ctx, Q.X(a), Q.Y(b), C.WHITE, 4.5); });
        F.facts(ctx, 520, 110, 410, [['starting regrets (1, 0), (0, 0)', '7, 2', K.rew], ['starting regrets (0.3, 1), (0, 0)', '2, 7', K.rew], ['all starting regrets 0', '4.67, 4.67', K.rew]], { title: 'Chicken: where regret matching ends', size: 15, lh: 36 });
      });
    }, { st: 0 });
    s.step('What does no regret promise when the game is not zero-sum? Take the variant of rock, paper, scissors from Scene 11, drawn on a finer scale. Its only Nash equilibrium is the ring at (1/3, 1/3).');
    s.step('Both players run regret matching. The white line follows their average returns from round 10 on. It runs to the upper edge of the triangle, where nobody ever draws. It stays away from the Nash equilibrium, and both players earn more than there.', t => go(t, L, 1));
    s.step('The gain from switching to one fixed action tends to 0: the joint play approaches the coarse correlated equilibria, as no regret guarantees. The gain of a player who may condition on the own action stays near 0.09. The play is no correlated equilibrium.', t => go(t, L, 2));
    s.step('In Chicken the same rule ends at a Nash equilibrium in these three runs. Which one depends on the start. The guarantee is about the set, and the set can be large.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 15: Shapley values
  (function shapley() {
    const s = new Scene('#s-shapley', { width: 660, height: 490, code: { title: 'Shapley value by orders of arrival', lang: 'py',
      lines: [['1', 'for order in permutations(N):'], ['2', '    S = {}'], ['3', '    for i in order:'], ['4', '        φ[i] += v(S + i) - v(S)'], ['5', '        S = S + i'], ['6', 'φ = φ / 6']],
      vars: { φ: K.val, v: K.rew, S: INFO, i: K.act, order: K.act } } });
    const O = [['ABC', [6, 0, 6]], ['BAC', [3, 3, 6]], ['ACB', [6, 0, 6]], ['BCA', [3, 3, 6]], ['CAB', [12, 0, 0]], ['CBA', [3, 9, 0]]];
    const V = { '': [330, 390, 0], A: [150, 290, 6], B: [330, 290, 3], C: [510, 290, 0], AB: [150, 180, 6], AC: [330, 180, 12], BC: [510, 180, 9], ABC: [330, 80, 12] };
    const E = [['', 'A'], ['', 'B'], ['', 'C'], ['A', 'AB'], ['A', 'AC'], ['B', 'AB'], ['B', 'BC'], ['C', 'AC'], ['C', 'BC'], ['AB', 'ABC'], ['AC', 'ABC'], ['BC', 'ABC']];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2]), () => {
        const pth = k === 1 ? ['', 'A', 'AB', 'ABC'] : k === 2 ? ['', 'B', 'AB', 'ABC'] : [];
        const gain = k === 1 ? ['A +6', 'B +0', 'C +6'] : ['B +3', 'A +3', 'C +6'];
        E.forEach(([a, b]) => { const i = pth.indexOf(a), on = i >= 0 && pth[i + 1] === b; seg(ctx, V[a][0], V[a][1] - 20, V[b][0], V[b][1] + 20, on ? K.hi : C.GREY_D, { width: on ? 4 : 1.6 }); });
        pth.slice(1).forEach((b, i) => { const a = pth[i], mx = (V[a][0] + V[b][0]) / 2, my = (V[a][1] + V[b][1]) / 2; const same = V[a][0] === V[b][0], [ox, oy] = same ? [V[a][0] < 200 ? -40 : 40, 0] : i === 0 ? [-46, 20] : i === 1 ? [0, -22] : [-46, -8]; mono(ctx, gain[i], mx + ox, my + oy, { size: 14.5, color: K.val }); });
        for (const n in V) { const [x, y, v] = V[n]; ctx.save(); ctx.fillStyle = C.BG; F.rrect(ctx, x - 46, y - 20, 92, 40, 9); ctx.fill(); ctx.restore(); panel(ctx, x - 46, y - 20, 92, 40, { color: pth.includes(n) ? K.hi : INFO, fill: INFO, fillAlpha: 0.1, width: pth.includes(n) ? 2.4 : 1.4 }); tx(ctx, n || 'nobody', x - (n ? 18 : 12), y, { size: 14.5, color: C.WHITE }); mono(ctx, String(v), x + 30, y, { size: 15, color: K.rew }); }
        tx(ctx, k === 0 ? 'gold: value of the team' : `order ${k === 1 ? 'A, B, C' : 'B, A, C'}`, 330, 440, { size: 15.5, color: k ? K.hi : K.rew });
      });
      fade(ctx, only(p, [3, 4, 5]), () => {
        ['A', 'B', 'C'].forEach((t, j) => tx(ctx, t, 260 + 120 * j, 42, { size: 16, color: K.act })); tx(ctx, 'order', 110, 42, { size: 15 });
        O.forEach(([o, m], i) => { const y = 82 + 38 * i; mono(ctx, [...o].join(' '), 110, y, { size: 15 }); m.forEach((v, j) => mono(ctx, String(v), 260 + 120 * j, y, { size: 15.5, color: K.val })); });
        fade(ctx, G(p, 4), () => { seg(ctx, 60, 300, 560, 300, C.GREY_C); tx(ctx, 'mean', 110, 324, { size: 15, color: C.WHITE }); [5.5, 2.5, 4].forEach((v, j) => mono(ctx, v.toFixed(1), 260 + 120 * j, 324, { size: 17, color: K.val, bold: true })); mono(ctx, 'sum 12', 600, 324, { size: 14.5, color: K.rew }); });
        fade(ctx, W(p, 5), () => { tx(ctx, 'leave one out', 110, 372, { size: 15, color: C.WHITE }); [3, 0, 6].forEach((v, j) => mono(ctx, String(v), 260 + 120 * j, 372, { size: 17, color: K.bad })); mono(ctx, 'sum 9', 600, 372, { size: 14.5, color: K.bad }); tx(ctx, 'v(all) minus v(all without this player)', 330, 412, { size: 14.5 }); });
      });
    }, { st: 0 });
    s.step('A team of three, with a value for every subset (our numbers). A and B can do the same job, A better. C is worth nothing alone and adds 6 to anyone who does the job. How should the 12 of the full team be divided?', { hl: [], tok: ['v'], watch: {}, trace: '' });
    s.step('Let the players arrive one after the other and pay each the increase it causes. In the order A, B, C: A brings 6, B adds nothing since A is there, C adds 6.', { hl: ['3', '4', '5'], tok: ['i', 'S', 'v'], watch: { order: 'A B C' }, trace: '6 − 0, 6 − 6, 12 − 6' }, t => go(t, L, 1));
    s.step('In the order B, A, C the same two share differently: B brings 3 and A raises it by 3. The order matters, so no single order is fair.', { hl: ['3', '4', '5'], tok: ['i', 'S', 'v'], watch: { order: 'B A C' }, trace: '3 − 0, 6 − 3, 12 − 6' }, t => go(t, L, 2));
    s.step('All six orders. Every row adds up to 12, the value of the full team.', { hl: ['1', '2', '3', '4', '5'], tok: ['order'], watch: { orders: 6 }, trace: '' }, t => go(t, L, 3));
    s.step('The **Shapley value** is the mean over the orders: 5.5, 2.5 and 4. The weights of (5.38) count the orders in which exactly S came before i, and give the same numbers.', { hl: ['6'], tok: ['φ'], watch: { φ: '5.5, 2.5, 4.0' }, trace: '' }, t => go(t, L, 4));
    s.step('The cheaper rule “what is lost without this player” gives B nothing, because A covers for B. The credits then sum to 9, and 3 units of reward belong to nobody.', { hl: [], tok: ['v'], watch: { φ: '5.5, 2.5, 4.0' }, trace: '' }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 16: Stackelberg
  (function lead() {
    const s = new Scene('#s-lead', { height: 480 });
    const M = [[[2, 1], [4, 0]], [[1, 0], [3, 1]]], A = F.axes({ x: 540, y: 60, w: 370, h: 320, xr: [0, 1], yr: [0, 4], xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 1, 2, 3, 4], xlab: 'probability of D to which the leader commits', ylab: 'return of the leader', ylabDx: 36 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      fade(ctx, only(p, [0, 1, 2]), () => {
        tx(ctx, k === 0 ? 'both move at the same time' : 'the leader (teal) commits first', 250, 40, { size: 16, color: C.WHITE });
        matrix(ctx, { x: 120, y: 110, cw: 130, ch: 90, rows: ['U', 'D'], cols: ['L', 'R'], cell: pay(M), hi: k === 0 ? [[0, 0]] : k === 1 ? [[1, 1]] : [[0, 1], [1, 1]] });
      });
      fade(ctx, W(p, 0), () => F.facts(ctx, 540, 110, 380, [['against L: U earns 2, D earns 1', 'U', ONE], ['against R: U earns 4, D earns 3', 'U', ONE], ['player 2’s reply to U', 'L', TWO], ['Nash equilibrium', '2, 1', K.rew]], { title: 'U is better in both columns', size: 15, lh: 36 }));
      fade(ctx, W(p, 1), () => F.facts(ctx, 540, 110, 380, [['leader shows U, follower takes L', '2', K.rew], ['leader shows D, follower takes R', '3', K.rew], ['the leader shows', 'D', ONE]], { title: 'Backward induction', size: 15, lh: 36 }));
      fade(ctx, W(p, 2), () => {
        A.draw(ctx); seg(ctx, A.X(0), A.Y(2), A.X(0.5), A.Y(1.5), ONE, { width: 3 }); seg(ctx, A.X(0.5), A.Y(3.5), A.X(1), A.Y(3), ONE, { width: 3 }); seg(ctx, A.X(0.5), A.Y(1.5), A.X(0.5), A.Y(3.5), C.GREY_B, { dash: [5, 5] });
        dot(ctx, A.X(0.5), A.Y(3.5), K.hi, 7); tx(ctx, '3.5', A.X(0.5) + 6, A.Y(3.5) - 18, { size: 15.5, color: K.hi }); dot(ctx, A.X(0.5), A.Y(1.5), ONE, 6, { hollow: true }); dot(ctx, A.X(0), A.Y(2), ONE, 5); dot(ctx, A.X(1), A.Y(3), ONE, 5);
        tx(ctx, 'follower plays L', A.X(0.25), A.Y(1.3), { size: 14.5, color: TWO }); tx(ctx, 'follower plays R', A.X(0.77), A.Y(2.8), { size: 14.5, color: TWO });
      });
      fade(ctx, W(p, 3), () => {
        tx(ctx, 'rock, paper, scissors: the leader is seen', 480, 40, { size: 16, color: C.WHITE });
        [['the leader shows an action', 'rock', 'paper', -1, '−1'], ['the leader shows only its mix', '(⅓, ⅓, ⅓)', 'anything', 0, '0']].forEach(([t, a, b, v, l], i) => {
          const y = 140 + 140 * i; tx(ctx, t, 60, y, { size: 16, align: 'left' });
          panel(ctx, 330, y - 28, 140, 56, { color: ONE, fill: ONE, fillAlpha: 0.12 }); tx(ctx, a, 400, y, { size: 16, color: C.WHITE }); vec(ctx, 478, y, 528, y, C.GREY_B); panel(ctx, 536, y - 28, 140, 56, { color: TWO, fill: TWO, fillAlpha: 0.12 }); tx(ctx, b, 606, y, { size: 16, color: C.WHITE });
          mono(ctx, 'leader earns ' + l, 810, y, { size: 16, color: v < 0 ? K.bad : K.rew });
        });
        tx(ctx, 'moving first helps or hurts, depending on what the follower gets to see', 480, 420, { size: 15.5 });
      });
      fade(ctx, only(p, [4, 5]), () => {
        const lf = (x, y, u, on) => { panel(ctx, x - 34, y - 16, 68, 32, { color: on ? K.hi : K.rew, fill: K.rew, fillAlpha: 0.08, radius: 5, width: on ? 2.8 : 1.4 }); mono(ctx, num(u[0]), x - 6, y, { size: 15, color: ONE, align: 'right' }); mono(ctx, num(u[1]), x + 6, y, { size: 15, color: TWO, align: 'left' }); };
        const threat = k === 5, R = [300, 90], c = [170, 430], lx = [100, 240, 360, 500];
        const e = (x1, y1, x2, y2, t, dx, on, col) => { const d = Math.hypot(x2 - x1, y2 - y1), ux = 21 * (x2 - x1) / d, uy = 21 * (y2 - y1) / d; seg(ctx, x1 + ux, y1 + uy, y2 > 300 ? x2 : x2 - ux, y2 > 300 ? y2 : y2 - uy, on ? col : C.GREY_D, { width: on ? 4.5 : 1.8 }); tx(ctx, t, (x1 + x2) / 2 + dx, (y1 + y2) / 2 - 2, { size: 14.5, color: K.act }); };
        const reply = threat ? [0, 0] : [1, 0];                // the follower's action at each node: 0 stay, 1 leave
        c.forEach((x, i) => { e(...R, x, 220, ['stay', 'leave'][i], i ? 34 : -34, i === (threat ? 1 : 0), ONE); [0, 1].forEach(j => { e(x, 220, lx[2 * i + j], 350, ['stay', 'leave'][j], j ? 32 : -30, reply[i] === j, TWO); lf(lx[2 * i + j], 366, CH[i][j], i === (threat ? 1 : 0) && reply[i] === j); }); });
        node(ctx, ...R, '1', { r: 20, color: ONE }); c.forEach(x => node(ctx, x, 220, '2', { r: 20, color: TWO }));
        fade(ctx, W(p, 4), () => F.facts(ctx, 570, 120, 360, [['after “stay”: leave', '2 beats 0', TWO], ['after “leave”: stay', '7 beats 6', TWO], ['so player 1 stays', '7, 2', K.rew]], { title: 'Chicken in turns', size: 15.5, lh: 36 }));
        fade(ctx, W(p, 5), () => F.facts(ctx, 570, 120, 360, [['player 1 switches to stay', '0 instead of 2', ONE], ['player 2 changes its policy', 'at most 7', TWO], ['returns', '2, 7', K.rew], ['NashConv', '0', GAIN]], { title: 'Threat: “I stay whatever you do”', size: 15.5, lh: 36 }));
      });
    }, { st: 0 });
    s.step('A game of our own in which leading helps. At the same time, U is the better row in both columns. Player 2 knows this and plays L. The only Nash equilibrium pays 2 and 1.');
    s.step('**Stackelberg.** Player 1 shows its action first and player 2 replies to what it sees. After D the reply is R. So the leader shows D, an action it would never choose in the simultaneous game, and earns 3.', t => go(t, L, 1));
    s.step('Better still, commit to a **mix** that the follower sees, though not the draw. At even odds the follower is indifferent, and if it then picks R the leader earns 3.5. Slightly more D makes R strictly better, at almost no cost.', t => go(t, L, 2));
    s.step('**Leading can hurt.** Whoever must show rock loses to paper. With a mix that the follower sees, and a draw that it does not see, the leader is safe again: the value of the game is 0 for leader and follower.', t => go(t, L, 3));
    s.step('Chicken with the information set cut open (Scene 3). Player 1 stays, player 2 sees it and leaves. Backward induction finds this outcome, starting from the follower’s two nodes. The leader earns 7.', t => go(t, L, 4));
    s.step('But the same tree has another **Nash** equilibrium. Player 2 threatens to stay in any case, player 1 believes it and leaves. Neither gains by changing alone. The threat would hurt player 2 if it were ever tested. Nash does not test it, since that node is never reached.', t => go(t, L, 5));
    s.done();
  })();
})();
