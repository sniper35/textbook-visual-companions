/* Murphy RL overview, Chapter 2 (second half): the animated scenes. Numbers come from ch02b-data.js (checks/ch02b_checks.py).
 *
 * As in Chapter 1, every scene has one drawing layer whose only moving property is `st`, the step number. Each step sends `st`
 * to its own whole number: G(p, k) is 1 from step k on, W(p, k) is 1 at step k alone, so nothing can rest half way. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, G, W, tx, fade, seg, vec, dot, node, link, panel, lerp } = F;
  const D = window.CH02B;
  const near = p => Math.round(p.st);
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const at = (p, list) => {                                  // list[k] is the value at step k; linear in between
    const i = Math.min(list.length - 1, Math.floor(p.st)), j = Math.min(list.length - 1, i + 1);
    return lerp(list[i], list[j], p.st - Math.floor(p.st));
  };
  const math = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'mono', size: 14 }, o));
  const minus = str => String(str).replace(/-/g, '−');
  const fx = (v, d) => minus((Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d));
  const signed = (v, d) => (v > 0 ? '+' : '') + fx(v, d);
  const star = (ctx, x, y, r, color) => {
    ctx.save(); ctx.fillStyle = color; ctx.beginPath();
    for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, q = i % 2 ? r * 0.42 : r; ctx.lineTo(x + q * Math.cos(a), y + q * Math.sin(a)); }
    ctx.closePath(); ctx.fill(); ctx.restore();
  };
  const rect = (ctx, x, y, w, h, color, alpha = 0.75) => { ctx.save(); ctx.globalAlpha *= alpha; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore(); };
  // One vertical bar that starts at the zero line y0; scale = pixels per unit. The value stands beyond its end.
  function vbar(ctx, x, w, y0, v, scale, color, label, o = {}) {
    const h = v * scale;
    rect(ctx, x - w / 2, Math.min(y0, y0 - h), w, Math.abs(h), color);
    if (label != null) mono(ctx, label, x, y0 - h + (h >= 0 ? -11 : 12), { color, size: o.size ?? 13.5 });
  }
  function hbar(ctx, x0, y, h, v, scale, color, label) {
    const w = v * scale;
    rect(ctx, Math.min(x0, x0 + w), y - h / 2, Math.abs(w), h, color);
    if (label != null) mono(ctx, label, x0 + w + (w >= 0 ? 8 : -8), y, { color, align: w >= 0 ? 'left' : 'right' });
  }
  const DIR = [[0, -1], [0, 1], [-1, 0], [1, 0]];            // up, down, left, right on the canvas
  const best = q => q.indexOf(Math.max(...q));

  // ------------------------------------------------------------------ the ledge
  const LE = D.ledge;
  function ledge(ctx, x, y, cell, o = {}) {                  // o: arrows (Q table), path (cells), pathColor, hi (cell)
    for (let r = 0; r < LE.rows; r++) for (let c = 0; c < LE.cols; c++) {
      const s = r * LE.cols + c, X = x + c * cell, Y = y + r * cell, drop = r === LE.rows - 1 && c > 0 && c < LE.cols - 1;
      if (drop && c === 1) rect(ctx, X, Y, (LE.cols - 2) * cell, cell, K.bad, 0.28);
      ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1.2;
      if (!drop) ctx.strokeRect(X + 1, Y + 1, cell - 2, cell - 2); else if (c === 1) ctx.strokeRect(X + 1, Y + 1, (LE.cols - 2) * cell - 2, cell - 2);
      if (s === LE.rows * LE.cols - 1) star(ctx, X + cell / 2, Y + cell / 2, 13, K.rew);
      else if (!drop && o.arrows) {
        const cx = X + cell / 2, cy = Y + cell / 2, q = o.arrows[s], tied = DIR.filter((_, a) => q[a] > Math.max(...q) - 1e-6);
        if (tied.length === 1) vec(ctx, cx - tied[0][0] * 11, cy - tied[0][1] * 11, cx + tied[0][0] * 11, cy + tied[0][1] * 11, K.act, { width: 2 });
        else tied.forEach(([dx, dy]) => vec(ctx, cx - 8, cy - 8, cx - 8 + dx * 21, cy - 8 + dy * 21, K.act, { width: 2 }));   // down and right tie: both from one corner
      }
      if (o.hi === s) { ctx.strokeStyle = K.hi; ctx.lineWidth = 3; ctx.strokeRect(X + 2, Y + 2, cell - 4, cell - 4); }
    }
    tx(ctx, 'the drop: −30', x + 3 * cell, y + 3.5 * cell, { color: C.WHITE, size: 14 });
    if (!o.noStart) tx(ctx, 'start', x + cell / 2, y + 3.5 * cell + (o.arrows ? 21 : 0), { color: K.state, size: 13 });
  }
  const centre = (x, y, cell, s) => [x + (s % LE.cols + 0.5) * cell, y + (Math.floor(s / LE.cols) + 0.5) * cell];

  // ------------------------------------------------------------------ Scene 1: one SARSA update
  (function sarsa() {
    const s = new Scene('#s-sarsa', { width: 660, height: 430, code: { title: 'SARSA, equation (2.28)', lang: 'py',
      lines: [['1', 'a = act(Q, s)'], ['2', 'while not end:'], ['3', '    s2, r, end = env.step(a)'], ['4', '    a2 = act(Q, s2)'], ['5', '    y = r + γ * Q[s2, a2]'], ['6', '    Q[s, a] += η * (y - Q[s, a])'], ['7', '    s, a = s2, a2']],
      vars: { a: K.act, a2: K.act, s: K.state, s2: K.state, r: K.rew, y: K.adv, Q: K.val } } });
    const x = 24, y = 50, cell = 60, me = centre(x, y, cell, 14), nx = centre(x, y, cell, 15);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      ledge(ctx, x, y, cell, { hi: k === 0 ? 14 : 15 });
      dot(ctx, me[0], me[1], K.state, 11);
      math(ctx, 's', me[0], me[1] - 20, { size: 16 });
      fade(ctx, G(p, 1), () => { fade(ctx, 1 - G(p, 4), () => vec(ctx, me[0] + 14, me[1], nx[0] - 14, nx[1], K.act, { width: 3 })); dot(ctx, nx[0], nx[1], K.state, 11, { hollow: true }); math(ctx, 's′', nx[0] + 19, nx[1] - 18, { size: 16 }); });
      fade(ctx, only(p, [2]), () => vec(ctx, nx[0] + 14, nx[1], nx[0] + 44, nx[1], K.act, { width: 3 }));
      fade(ctx, only(p, [3]), () => vec(ctx, nx[0], nx[1] + 14, nx[0], nx[1] + 44, K.bad, { width: 3 }));
      fade(ctx, only(p, [4]), () => DIR.forEach(([dx, dy], i) => vec(ctx, nx[0] + 14 * dx, nx[1] + 14 * dy, nx[0] + 40 * dx, nx[1] + 40 * dy, i === 1 ? K.bad : K.act, { width: i === 3 ? 4 : 1.8 })));
      const X = 418;
      tx(ctx, 'current estimates', X, 60, { align: 'left', size: 14 });
      mono(ctx, 'Q(s, right)  = ' + fx(k === 3 ? -6.7 : -4, k === 3 ? 1 : 0), X, 88, { align: 'left', color: K.val });
      mono(ctx, 'Q(s′, right) = −3', X, 114, { align: 'left', color: K.val });
      mono(ctx, 'Q(s′, up)    = −5', X, 138, { align: 'left', color: K.val });
      mono(ctx, 'Q(s′, left)  = −5', X, 162, { align: 'left', color: K.val });
      mono(ctx, 'Q(s′, down)  = −30', X, 186, { align: 'left', color: k === 3 ? K.bad : K.val });
      const T = [['', ''], ['r = −1', 'a′ not chosen yet'], ['y = −1 − 3 = −4', 'error 0'], ['y = −1 − 30 = −31', 'error −27'], ['y = −1 − 3.775 = −4.775', 'on average']][k];
      mono(ctx, T[0], X, 236, { align: 'left', color: k === 1 ? K.rew : K.adv, size: 15 });
      tx(ctx, T[1], X, 262, { align: 'left', color: C.GREY_A, size: 14 });
      const B = ['Every move costs 1. The star ends the episode, and so does the drop.', 'Four of the five letters of the name are now known: s, a, r, s′.', 'a′ = right, the greedy action: probability 0.925.', 'a′ = down, a slip: probability 0.025.', '0.925 · (−3) + 0.025 · (−30 − 5 − 5) = −3.775'][k];
      tx(ctx, B, 330, 340, { size: 15, color: C.GREY_A });
      if (k === 0) tx(ctx, 'policy: greedy, but with ϵ = 0.1 one of the four moves at random', 330, 368, { size: 15, color: K.pol });
      if (k === 3) mono(ctx, 'Q(s, right) ← −4 + 0.1 · (−27) = −6.7', 330, 372, { color: K.val, size: 15 });
    }, { st: 0 });
    s.step('A walk from the start to the star beside a drop. For the four next moves we start from the distances to the star, as if the agent never slipped. The agent stands on s, next to the drop, and is about to go right.', { hl: ['1'], tok: ['a', 'Q', 's'] });
    s.step('It moves right, pays 1, and lands on s′. That is a transition (s, a, r, s′). SARSA cannot update yet: it needs one more letter.', { hl: ['3'], tok: ['s2', 'r'], watch: { r: -1 } }, t => go(t, L, 1));
    s.step('It now chooses its next action a′ with its own policy. Usually that is the greedy one, right. The target is −4, the estimate is −4, and nothing changes.', { hl: ['4', '5', '6'], tok: ['a2', 'y', 'Q'], watch: { r: -1, y: -4 }, trace: 'y = -1 + (-3) = -4' }, t => go(t, L, 2));
    s.step('On another visit the choice is a random slip into the drop. The target is −31, and with step size η = 0.1 the value of going right from s falls from −4 to −6.7.', { hl: ['4', '5', '6'], tok: ['a2', 'y', 'Q'], watch: { r: -1, y: -31 }, trace: 'y = -1 + (-30) = -31' }, t => go(t, L, 3));
    s.step('Averaged over the choice of a′, the target is −4.775 where a flawless walker would have −4. SARSA learns the value of the policy it follows, slips included. That is what on-policy means.', { hl: ['4', '5'], tok: ['a2', 'y'], watch: { r: -1, y: -4.775 }, trace: 'mean y = -1 + (-3.775) = -4.775' }, t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: SARSA(lambda)
  (function trace() {
    const s = new Scene('#s-trace', { width: 660, height: 440, code: { title: 'SARSA(λ), equations (2.29) to (2.31)', lang: 'py',
      lines: [['1', 'N[:] = 0   # each episode'], ['2', 'δ = r + γ*Q[s2, a2] - Q[s, a]'], ['3', 'N[s, a] += 1'], ['4', 'Q += η * δ * N'], ['5', 'N *= γ * λ']],
      vars: { N: K.off, δ: K.adv, Q: K.val, r: K.rew, λ: K.hi, γ: K.hi } } });
    const T = D.trace, X = i => 100 + 104 * i, IDX = [null, 0, 2, 4, 6, 6], base = 330, sc = 88;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), i = IDX[k];
      for (let c = 0; c < 5; c++) {
        const on = i != null && T.walk[i] === c;
        panel(ctx, X(c) - 38, 60, 76, 52, { color: on ? K.hi : K.state, width: on ? 3 : 1.5, fill: K.state, fillAlpha: 0.1, radius: 4 });
        math(ctx, `s_{${c + 1}}`, X(c), 86, { size: 17 });
      }
      star(ctx, X(5) - 16, 86, 14, K.rew);
      if (i != null) {
        const c = T.walk[i], right = i === 6 || T.walk[i + 1] > c;
        fade(ctx, G(p, 1), () => vec(ctx, X(c) + (right ? 30 : -30), 48, X(c) + (right ? 74 : -74), 48, K.act, { width: 3 }));
      }
      tx(ctx, k === 5 ? 'λ = 0: only the last pair has a trace' : 'trace N of “left” and “right” in each cell', 330, 150, { size: 14, color: K.off });
      seg(ctx, 50, base, 620, base, C.GREY_C, { width: 1.3 });
      for (let c = 0; c < 5; c++) {
        const v = i == null ? [0, 0] : k === 5 ? [0, c === 4 ? 1 : 0] : T.N[i][c];
        v.forEach((n, a) => {
          const xx = X(c) + (a ? 20 : -20);
          if (n > 0) vbar(ctx, xx, 30, base, n, sc, K.off, n.toFixed(2), { size: 13 });
          mono(ctx, a ? '→' : '←', xx, base + 17, { color: K.act, size: 15 });
        });
        if (k >= 4) {
          const q = v.map(n => 0.5 * n);
          tx(ctx, q[1] > 0 ? '+' + q[1].toFixed(2) : '0', X(c) + 25, base + 42, { color: K.val, size: 13.5, font: 'mono' });
          tx(ctx, q[0] > 0 ? '+' + q[0].toFixed(2) : '0', X(c) - 25, base + 42, { color: K.val, size: 13.5, font: 'mono' });
        }
      }
      if (k >= 4) tx(ctx, 'change of Q: η δ N with η = 0.5 and δ = 1', 330, 398, { size: 14, color: K.val });
      if (k === 0) tx(ctx, 'the walk: s_{1}, s_{2}, s_{3}, s_{2}, s_{3}, s_{4}, s_{5}, star', 330, 398, { size: 14 });
    }, { st: 0 });
    s.step('Five cells in a row, and a reward of 1 on reaching the star. All values are 0 and all traces are 0. The agent will walk right, take one step back, and then walk to the end. Here γ = 0.9 and λ = 0.8.', { hl: ['1'], tok: ['N'], watch: { λ: 0.8 } });
    s.step('First move, right from s_{1}. The error δ is 0, since nothing is known. The pair just used gets 1 added to its trace.', { hl: ['3'], tok: ['N'], watch: { δ: 0 } }, t => go(t, L, 1));
    s.step('Third move, left from s_{3}. Each step multiplies all traces by γλ = 0.72, so the first pair is down to 0.52 and the second to 0.72.', { hl: ['3', '5'], tok: ['N', 'γ', 'λ'], watch: { δ: 0 } }, t => go(t, L, 2));
    s.step('Fifth move, right from s_{3}. Going right from s_{2} has been done twice, so its trace is the largest of the older ones, 1.09: visits add up.', { hl: ['3', '5'], tok: ['N'], watch: { δ: 0 } }, t => go(t, L, 3));
    s.step('Last move, right from s_{5} into the star. Now δ = 1, and every pair learns at once in proportion to its trace. The step to the left is credited too, with less.', { hl: ['2', '4'], tok: ['δ', 'Q', 'N'], watch: { δ: 1 }, trace: 'Q += 0.5 * 1 * N' }, t => go(t, L, 4));
    s.step(`With λ = 0 only the last pair would have learned, and the news would travel back one cell per episode. In our run on 8 cells that took 8 episodes for a policy that goes right everywhere. With λ = 0.8 it took ${T.runs['0.8'].solved.toFixed(1)} on average.`, { hl: ['4'], tok: ['Q', 'N'], watch: { λ: 0, δ: 1 } }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: Algorithm 1 on the column of Figure 2.5
  (function qlearning() {
    const s = new Scene('#s-qlearn', { width: 660, height: 420, code: { title: 'Algorithm 1: Q-learning', lang: 'py',
      lines: [['3', 's = start()'], ['4', 'while not end:'], ['5', '    a = act(Q, s)'], ['6', '    s2, r, end = env.step(a)'], ['7', '    δ = r + γ * max(Q[s2]) - Q[s, a]'], ['8', '    Q[s, a] += η * δ'], ['9', '    s = s2']],
      vars: { s: K.state, s2: K.state, a: K.act, r: K.rew, δ: K.adv, Q: K.val } } });
    const CO = D.column, name = i => (i === 0 ? 'S_{T1}' : i === 4 ? 'S_{T2}' : `s_{${i}}`);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), q = k ? CO.ends[k - 1] : [[0, 0], [0, 0], [0, 0]], old = k > 1 ? CO.ends[k - 2] : [[0, 0], [0, 0], [0, 0]];
      tx(ctx, k ? `Q after episode ${k}` : 'Q at the start', 150, 34, { size: 15, color: K.val });
      tx(ctx, 'up', 125, 66, { color: K.act, size: 14 }); tx(ctx, 'down', 215, 66, { color: K.act, size: 14 });
      for (let r = 0; r < 5; r++) {
        const y = 86 + 58 * r;
        math(ctx, name(r), 44, y + 25, { size: 17 });
        if (r === 0 || r === 4) { panel(ctx, 80, y + 2, 180, 46, { color: C.GREY_D, radius: 3, dash: [4, 4] }); tx(ctx, r ? 'exit, pays 1' : 'exit, pays 0', 170, y + 25, { size: 14, color: r ? K.rew : C.GREY_B }); continue; }
        [0, 1].forEach(a => {
          const v = q[r - 1][a], changed = Math.abs(v - old[r - 1][a]) > 1e-9;
          panel(ctx, 80 + 90 * a, y + 2, 90, 46, { color: changed ? K.hi : K.val, width: changed ? 3 : 1.3, fill: K.val, fillAlpha: 0.06 + 0.3 * v, radius: 3 });
          mono(ctx, v ? fx(v, 3).replace(/0+$/, '').replace(/\.$/, '') : '0', 125 + 90 * a, y + 25, { size: 16, color: C.WHITE });
        });
      }
      tx(ctx, k ? `episode ${k}` : 'one row per step', 470, 34, { size: 15, color: C.WHITE });
      tx(ctx, 'move', 372, 66, { size: 13 }); tx(ctx, 'r + γ max Q(s′, ·)', 540, 66, { size: 13, color: K.adv });
      if (k) CO.log.filter(l => l[0] === k).forEach(([, a0, act, r, s2, y], i) => {
        const yy = 98 + 36 * i, end = s2 === 0 || s2 === 4;
        math(ctx, name(a0), 330, yy, { size: 16 }); vec(ctx, 356, yy, 392, yy, K.act, { width: 2 });
        math(ctx, name(s2), 418, yy, { size: 16 });
        mono(ctx, end ? String(r) : `0 + 0.9 · ${fx(y / 0.9, 2)} = ${fx(y, 3)}`, 540, yy, { size: 13.5, color: y > 0 ? K.adv : C.GREY_B });
      });
      else ['Three cells, an exit at each end, γ = 0.9.', 'Step size η = 1: each entry is replaced', 'by its target. This is Figure 2.5, with', 'its misprinted rows put right.'].forEach((l, i) => tx(ctx, l, 340, 120 + 28 * i, { align: 'left', size: 14.5 }));
    }, { st: 0 });
    s.step('The column of the survey’s Figure 2.1 again. All six entries start at 0, and the five episodes are the figure’s own. The agent explores, and Q-learning records the best continuation from wherever it lands.', { hl: ['3'], tok: ['s', 'Q'] });
    s.step('Episode 1 wanders and finds the paying exit. Four targets are 0, because every value it looks at is still 0. Only the last step teaches something: Q(s_{3}, down) = 1.', { hl: ['7', '8'], tok: ['δ', 'Q', 'r'], trace: 'target = 1 (the exit has no value of its own)' }, t => go(t, L, 1));
    s.step('Episode 2 carries it one cell up. From s_{2} the best continuation is worth 1, so Q(s_{2}, down) = 0.9.', { hl: ['7', '8'], tok: ['δ', 'Q', 's2'], trace: 'target = 0 + 0.9 * max(0, 1) = 0.9' }, t => go(t, L, 2));
    s.step('Episode 3 includes a step up from s_{3}, a mistake. Q-learning prices it by the best thing to do next, 0.9 · 0.9 = 0.81, and by nothing the agent did afterwards.', { hl: ['7', '8'], tok: ['δ', 'Q', 's2'], trace: 'target = 0 + 0.9 * max(0, 0.9) = 0.81' }, t => go(t, L, 3));
    s.step('Episode 4 turns back twice at s_{2} and fills in Q(s_{2}, up) = 0.9 · 0.81 = 0.729. The figure rounds it to 0.73. The other rows repeat what is known.', { hl: ['7', '8'], tok: ['δ', 'Q', 's2'], trace: 'target = 0 + 0.9 * max(0, 0.81) = 0.729' }, t => go(t, L, 4));
    s.step('Episode 5 leaves at the top for 0, and the table stays as it is. It now equals Q*, computed by dynamic programming: down is best everywhere, though the agent went up in five of its 21 moves.', { hl: ['7', '8'], tok: ['δ', 'Q'], trace: 'target = 0' }, t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: two exact answers on the ledge
  (function twoAnswers() {
    const s = new Scene('#s-ledge', { height: 500 });
    const x1 = 50, x2 = 538, y = 82, cell = 62, g = LE.grades;
    const route = (ctx, x, path, color) => { for (let i = 0; i < path.length - 1; i++) { const a = centre(x, y, cell, path[i]), b = centre(x, y, cell, path[i + 1]); seg(ctx, a[0], a[1], b[0], b[1], color, { width: 7, cap: 'round' }); } };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      tx(ctx, 'Q-learning: greedy in Q*', x1 + 3 * cell, 30, { size: 16, color: C.WHITE });
      tx(ctx, 'SARSA with ϵ = 0.1: greedy in its own Q', x2 + 3 * cell, 30, { size: 16, color: C.WHITE });
      tx(ctx, 'values as if it never slipped again', x1 + 3 * cell, 56, { size: 14 });
      tx(ctx, 'values with the slips counted', x2 + 3 * cell, 56, { size: 14 });
      fade(ctx, G(p, 1) * 0.45, () => route(ctx, x1, LE.edge, K.hi));
      fade(ctx, G(p, 2) * 0.45, () => route(ctx, x2, LE.safe, K.hi));
      ledge(ctx, x1, y, cell, { arrows: LE.qStar });
      ledge(ctx, x2, y, cell, { arrows: LE.qSoft });
      fade(ctx, only(p, [0, 1, 2]), () => {
        if (k >= 1) tx(ctx, `${LE.edge.length - 1} moves, along the drop`, x1 + 3 * cell, 362, { size: 15, color: K.hi });
        if (k >= 2) tx(ctx, `${LE.safe.length - 1} moves, one row further away`, x2 + 3 * cell, 362, { size: 15, color: K.hi });
        if (k === 0) tx(ctx, 'arrows: the greedy actions from dynamic programming; two arrows mark a tie', 480, 362, { size: 15 });
      });
      fade(ctx, only(p, [3, 4]), () => {
        [[x1, g.edge0, g['edge0.1']], [x2, g.safe0, g['safe0.1']]].forEach(([x, a, b], side) => {
          const x0 = x + 344, sc = 17;
          tx(ctx, 'mean return from the start', x + 3 * cell, 356, { size: 14, color: K.rew });
          hbar(ctx, x0, 388, 22, a, sc, K.rew, fx(a, 2)); hbar(ctx, x0, 420, 22, b, sc, K.rew, fx(b, 2));
          seg(ctx, x0, 374, x0, 434, C.GREY_C, { width: 1.4 });
          mono(ctx, 'ϵ = 0', x0 + 6, 388, { size: 13, align: 'left', color: k === 3 ? K.hi : C.GREY_A });
          mono(ctx, 'ϵ = 0.1', x0 + 6, 420, { size: 13, align: 'left', color: k === 4 ? K.hi : C.GREY_A });
        });
      });
      fade(ctx, W(p, 5), () => {
        const r = LE.runs;
        [[x1, r.q], [x2, r.sarsa]].forEach(([x, v]) => {
          const e = v.final, m = v.avg, d = e.near < 0.01 ? 3 : 2;
          tx(ctx, `final tables: gap ${e.near.toFixed(d)}, to the other answer ${e.far.toFixed(2)}`, x + 3 * cell, 358, { size: 15, color: K.val });
          tx(ctx, `final path as shown: ${e.same} of 20 seeds`, x + 3 * cell, 384, { size: 15, color: K.val });
          tx(ctx, `averaged tables: gap ${m.near.toFixed(d)}, path ${m.same} of 20`, x + 3 * cell, 410, { size: 15 });
        });
      });
      const N = ['', '', '', 'Exploration switched off: the short path is better by 2.', 'With the slips left in: the detour is better by 0.31.', 'Final: after episode 6,000. Averaged: mean of each seed’s tables over the last 3,000 episodes.'][k];
      if (N) tx(ctx, N, 480, 468, { size: 15, color: K.hi });
    }, { st: 0 });
    s.step('The same ledge, solved exactly twice. On the left, the greedy moves of Q*; in ten cells down and right are equally good. On the right, the greedy moves of the best policy among those that act at random one time in ten.');
    s.step('Q* sees no danger in the drop, since a perfect walker never falls. Its path runs along the edge.', t => go(t, L, 1));
    s.step('Counting slips, each decision beside the drop risks 30 with probability 0.025. The best move from the start column is now to climb one row more. In the other cells beside the drop, going on is still best.', t => go(t, L, 2));
    s.step('Which one is better depends on how it is graded. Used without exploration, the path of Q-learning collects −7 and the path of SARSA −9.', t => go(t, L, 3));
    s.step('Graded while still exploring with ϵ = 0.1, the order turns round: −11.02 against −10.71. SARSA is better at the thing it was measuring, its own behaviour.', t => go(t, L, 4));
    s.step('Now the learners. After 6,000 episodes each is near its own exact answer and far from the other. With a step size of 0.1 that never shrinks, SARSA’s table keeps jittering: 16 of 20 seeds end on the path shown. Averaging each seed’s tables over the last 3,000 episodes takes out part of the jitter: the gap falls from 0.50 to 0.34, and all 20 show the path.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: Algorithm 2 as a loop between boxes
  (function loop() {
    const s = new Scene('#s-dqn', { height: 520 }), M = D.dqn;
    const PART = [null, ['env', 'net', 'act'], ['env', 'buf', 'store'], ['buf', 'batch', 'sample'], ['batch', 'old', 'y', 'target'], ['batch', 'net', 'y', 'loss', 'grad'], ['net', 'old', 'copy']];
    const strength = (p, ids) => { let a = 0; PART.forEach((part, k) => { a += W(p, k) * (!part || ids.every(i => part.includes(i)) ? 1 : 0.25); }); return a; };
    const box = (ctx, x, y, w, h, color, t1, t2) => { panel(ctx, x, y, w, h, { color, fill: color, fillAlpha: 0.1, width: 2 }); tx(ctx, t1, x + w / 2, y + h / 2 - (t2 ? 11 : 0), { size: 15, color: C.WHITE }); if (t2) math(ctx, t2, x + w / 2, y + h / 2 + 13, { size: 16, color }); };
    const L = F.layer(s, (ctx, p) => {
      fade(ctx, strength(p, ['env']), () => {
        const cell = 30, X = 50, Y = 60, cells = M.cells.map(c => c.join());
        for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) {
          const i = cells.indexOf([r, c].join());
          if (i < 0) rect(ctx, X + c * cell + 1, Y + r * cell + 1, cell - 2, cell - 2, C.GREY_D, 1);
          else { ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.strokeRect(X + c * cell + 1, Y + r * cell + 1, cell - 2, cell - 2); if (i === M.goal) star(ctx, X + (c + 0.5) * cell, Y + (r + 0.5) * cell, 10, K.rew); }
        }
        dot(ctx, X + 2.5 * cell, Y + 2.5 * cell, K.state, 8);
        tx(ctx, 'maze: 23 cells and a star', 140, 38, { size: 14 });
      });
      fade(ctx, strength(p, ['net']), () => box(ctx, 380, 88, 200, 84, K.val, 'online network', 'Q_{w}(s, ·)'));
      fade(ctx, strength(p, ['old']), () => box(ctx, 720, 88, 200, 84, K.off, 'frozen copy', 'Q_{w̄}(s′, ·)'));
      fade(ctx, strength(p, ['buf']), () => {
        tx(ctx, 'replay buffer: all transitions so far', 190, 330, { size: 14, color: K.off });
        for (let i = 0; i < 24; i++) {
          const x = 50 + (i % 8) * 36, y = 350 + Math.floor(i / 8) * 36, pick = [1, 6, 11, 14, 20].includes(i), on = (near(p) === 3 && pick) || (near(p) === 2 && i === 23);
          panel(ctx, x, y, 30, 30, { color: on ? K.hi : K.off, width: on ? 3 : 1.2, fill: K.off, fillAlpha: on ? 0.4 : 0.12, radius: 4 });
        }
        mono(ctx, '(s, a, r, s′, end)', 190, 476, { size: 14, color: C.GREY_A });
      });
      fade(ctx, strength(p, ['batch']), () => { panel(ctx, 400, 372, 160, 74, { color: K.off, fill: K.off, fillAlpha: 0.12, width: 2 }); tx(ctx, 'minibatch B', 480, 397, { size: 15, color: C.WHITE }); tx(ctx, '32 rows', 480, 421, { size: 14 }); });
      fade(ctx, strength(p, ['y']), () => { panel(ctx, 690, 260, 250, 64, { color: K.adv, fill: K.adv, fillAlpha: 0.1, width: 2 }); math(ctx, 'y = r + γ max_{a′} Q_{w̄}(s′, a′)', 815, 292, { size: 17 }); });
      fade(ctx, strength(p, ['loss']), () => { panel(ctx, 690, 382, 250, 60, { color: K.bad, fill: K.bad, fillAlpha: 0.1, width: 2 }); math(ctx, 'mean of (Q_{w}(s, a) − y)^{2}', 815, 412, { size: 17 }); });
      const arrow = (ids, x1, y1, x2, y2, label, lx, ly, color) => fade(ctx, strength(p, ids), () => { vec(ctx, x1, y1, x2, y2, color || C.GREY_B, { width: 2.4 }); if (label) tx(ctx, label, lx, ly, { size: 13.5, color: color || C.GREY_A }); });
      arrow(['act'], 374, 118, 240, 118, 'action a', 307, 102, K.act);
      arrow(['act'], 240, 148, 374, 148, 'state s', 307, 164, K.state);
      arrow(['store'], 140, 246, 140, 314, 'store', 170, 280, K.off);
      arrow(['sample'], 346, 409, 394, 409, 'draw', 370, 390, K.off);
      arrow(['target'], 566, 390, 684, 312, 'r, s′', 600, 344, K.off);
      arrow(['target'], 820, 178, 820, 254, null, 0, 0, K.off);
      arrow(['loss'], 815, 330, 815, 376, null, 0, 0, K.adv);
      arrow(['loss'], 566, 418, 684, 418, 's, a', 625, 434, K.off);
      arrow(['grad'], 700, 376, 530, 178, 'gradient step on w', 548, 282, K.val);
      arrow(['copy'], 586, 130, 714, 130, 'every 200 steps', 650, 112, K.off);
      const T = ['', 'ϵ-greedy in the online network, ϵ = 0.2', 'one new transition per step', 'uniform draw: old and new, near and far', 'the target is a number: no gradient flows into it', 'one gradient step per environment step', 'w̄ ← w, and then it stays put for the next 200 steps'][near(p)];
      if (T) tx(ctx, T, 480, 506, { size: 15, color: K.hi });
    }, { st: 0 });
    s.step('Algorithm 2 with the two devices DQN is known for: a replay buffer and a frozen copy of the network. The task is a small maze that pays 1 at the star, with γ = 0.95. The network sees only the row and the column.');
    s.step('**Act.** The online network gives four values for the current state, and the agent takes the largest, or a random move with probability 0.2.', t => go(t, L, 1));
    s.step('**Store.** The transition goes into the buffer with a flag that says whether the episode really ended there.', t => go(t, L, 2));
    s.step('**Sample.** The training rows are drawn at random from everything stored. Neighbours in time rarely land in one batch, and a row can be used again much later. This works because Q-learning does not care which policy made the data.', t => go(t, L, 3));
    s.step('**Target.** The regression target comes from the frozen copy. While the copy stays fixed, this is ordinary regression with fixed labels.', t => go(t, L, 4));
    s.step('**Fit.** The gradient moves the online weights towards the targets. The copy does not move.', t => go(t, L, 5));
    s.step('**Refresh.** From time to time the copy takes over the online weights, and a new regression problem begins. Each round is one approximate step of value iteration.', t => go(t, L, 6));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: prioritised replay and its bias
  (function per() {
    const s = new Scene('#s-per', { height: 480 }), P = D.per;
    const X = i => 100 + 84 * i, base = 330;
    const prob = [() => 0.1, i => (i ? 0 : 1), i => (i ? 1 / 12 : 0.25)];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), pr = prob[Math.min(k, 2)];
      fade(ctx, only(p, [0, 1, 2, 3]), () => {
        tx(ctx, 'ten stored transitions of one state and action: reward', 480, 34, { size: 15 });
        for (let i = 0; i < 10; i++) {
          panel(ctx, X(i) - 24, 56, 48, 44, { color: K.rew, fill: K.rew, fillAlpha: i ? 0.05 : 0.35, radius: 4 });
          mono(ctx, i ? '0' : '1', X(i), 78, { size: 18, color: i ? C.GREY_A : K.rew });
        }
        const v = k < 2 ? 0 : 0.25;
        tx(ctx, k === 0 ? 'chance of being drawn: uniform' : 'chance of being drawn: in proportion to |δ|', 480, 128, { size: 15, color: K.off });
        seg(ctx, 60, base, 900, base, C.GREY_C, { width: 1.3 });
        for (let i = 0; i < 10; i++) {
          const q = pr(i);
          if (k > 0) mono(ctx, `|δ| ${(i ? v : 1 - v).toFixed(2)}`, X(i), base + 20, { size: 13, color: K.adv });
          vbar(ctx, X(i), 44, base, q, 175, K.off, q === 1 ? '1' : q ? q.toFixed(q < 0.1 ? 3 : 2) : '0');
          if (k === 3) mono(ctx, i ? '× 1.2' : '× 0.4', X(i), base + 44, { size: 13, color: K.hi });
        }
        const T = ['mean reward of a draw = 0.1, the true value', 'estimate 0: the first draws all show the reward', 'estimate 0.25: mean reward of a draw = 0.25, so it stays there', 'weights 1/(10 P): 0.25 · 0.4 · 1 = 0.1, so the estimate moves back to 0.1'][k];
        tx(ctx, T, 480, 430, { size: 15.5, color: K.hi });
      });
      fade(ctx, W(p, 4), () => {
        tx(ctx, `updates until the mean squared error is below 0.001; chain of ${P.n} cells, ${P.size.toLocaleString('en-US')} stored rows, one with a reward`, 480, 60, { size: 15 });
        [['uniform', '0.0'], ['α = 0.6', '0.6'], ['α = 1', '1.0']].forEach(([l, a], i) => {
          const y = 140 + 74 * i, m = P.med[a];
          tx(ctx, l, 150, y, { align: 'right', size: 15, color: C.WHITE });
          hbar(ctx, 170, y, 30, m, 0.02, i ? K.off : C.GREY_B, Math.round(m).toLocaleString('en-US'));
        });
        seg(ctx, 170, 110, 170, 320, C.GREY_C, { width: 1.4 });
        tx(ctx, 'median of 20 seeds, step size 0.25, no correcting weights; the bars start at zero', 480, 360, { size: 14 });
        tx(ctx, 'about ten times fewer updates on this chain', 480, 430, { size: 15.5, color: K.hi });
      });
    }, { st: 0 });
    s.step('Prioritised replay on a problem small enough to do by hand. One state, one action, and a reward of 1 that comes one time in ten. Uniform sampling shows the learner the right mixture, and the estimate settles at 0.1.');
    s.step('Now sample in proportion to the error |δ|, which is α = 1 in (2.37). With the estimate at 0, only the rewarded row has an error, so it is drawn every time. That is fast, and it is also a distorted picture of the world.', t => go(t, L, 1));
    s.step('The estimate stops rising at 0.25. There the rewarded row has error 0.75 and is drawn a quarter of the time, and the mean of the drawn rewards equals the estimate. The truth is 0.1.', t => go(t, L, 2));
    s.step(`The repair is to weight each row’s loss by 1/(N P(i)). The survey does not mention these weights; the paper it cites has them. Then the resting point is 0.1 again. In simulation: ${P.est[0].toFixed(3)} without weights, ${P.est[1].toFixed(3)} with them.`, t => go(t, L, 3));
    s.step('The gain is large when useful rows are rare. In a deterministic chain where a single stored row holds the reward, the median number of updates until the mean squared error is below 0.001 falls from 28,890 to about 2,900. The factor depends on that threshold: at 0.01 it is about 7 (20,305 against 2,820 for α = 0.6).', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: one weight, two states
  const T3 = D.triad;
  function pair(ctx, x, y, o = {}) {                         // A -> B -> B or exit
    link(ctx, x, y, x + 190, y, { r1: 34, r2: 34, color: o.a ? K.hi : C.GREY_B, width: o.a ? 3 : 2 });
    ctx.save(); ctx.strokeStyle = o.b ? K.hi : C.GREY_B; ctx.lineWidth = o.b ? 3 : 2; ctx.beginPath(); ctx.arc(x + 190, y - 50, 24, 0.8 * Math.PI, 2.2 * Math.PI); ctx.stroke(); ctx.restore();
    vec(ctx, x + 209, y - 37, x + 206, y - 31, o.b ? K.hi : C.GREY_B, { head: 9 });
    link(ctx, x + 190, y, x + 350, y, { r1: 34, r2: 18, color: o.b ? K.hi : C.GREY_B, width: o.b ? 3 : 2 });
    node(ctx, x, y, 'A', { r: 34, size: 19 }); node(ctx, x + 190, y, 'B', { r: 34, size: 19 });
    panel(ctx, x + 336, y - 16, 32, 32, { color: C.GREY_B, fill: C.GREY_B, fillAlpha: 0.3, radius: 3 });
    mono(ctx, '0.9', x + 236, y - 70, { size: 14, color: K.pol }); mono(ctx, '0.1', x + 280, y + 18, { size: 14, color: K.pol });
    math(ctx, o.la || 'V(A) = w', x, y + 54, { color: K.val, size: 18 }); math(ctx, o.lb || 'V(B) = 2w', x + 190, y + 54, { color: K.val, size: 18 });
  }
  (function triad() {
    const s = new Scene('#s-triad', { height: 510 });
    const base = 420, sc = 88, BX = [585, 665, 800, 880];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      pair(ctx, 80, 150, { a: k === 1 || k === 2, b: k === 3 });
      tx(ctx, 'all rewards are 0, γ = 0.99', 270, 40, { size: 15 });
      if (k < 4) {
        const w = k === 2 ? 1.098 : 1, bars = [[BX[0], w, 'V(A)', K.val], [BX[1], 2 * w, 'V(B)', K.val]];
        if (k === 1 || k === 2) bars.push([BX[2], 1.98 * w, 'target of A', K.adv]);
        if (k === 3) bars.push([BX[2], 1.782, 'target of B', K.adv]);
        seg(ctx, 540, base, 930, base, C.GREY_C, { width: 1.3 });
        bars.forEach(([x, v, l, c]) => { vbar(ctx, x, 50, base, v, sc, c, k === 0 || (l[0] === 'V' && k !== 2) ? fx(v, 0) : v.toFixed(v === 1.782 || k === 2 ? 3 : 2), { size: 14 }); tx(ctx, l, x, base + 20, { size: 14, color: c }); });
        const T = [['The true values are 0 for both states.', 'w = 0 is a perfect answer. We start at w = 1.'], ['target 0.99 · 2 = 1.98, error 1.98 − 1 = 0.98', 'push on w: feature 1 times error = +0.98'],
          ['after the step w = 1 + 0.1 · 0.98 = 1.098', 'V(A) rose by 0.098, V(B) by twice as much'], ['target 0.9 · 0.99 · 2 = 1.782, error −0.218', 'pull on w: feature 2 times error = −0.436']][k];
        tx(ctx, T[0], 270, 320, { size: 15.5, color: C.WHITE }); tx(ctx, T[1], 270, 350, { size: 15.5, color: k === 3 ? K.state : k ? K.bad : C.GREY_A });
      } else {
        const rows = [['data from the policy itself', T3.dOn, T3.cases.onpolicy], ['data from one that leaves B more often', T3.dOff, T3.cases.all]];
        rows.forEach(([l, d, sum], i) => {
          const y = 285 + 112 * i, on = i === k - 4;
          fade(ctx, i === 1 ? G(p, 5) : 1, () => {
            tx(ctx, l, 60, y, { align: 'left', size: 15.5, color: on ? K.hi : C.GREY_A });
            mono(ctx, `updates from A : from B = ${i ? '4 : 5' : '1 : 10'}`, 60, y + 28, { align: 'left', size: 14, color: K.off });
            const x0 = 640, sx = 420, up = d[0] * T3.push, dn = d[1] * T3.pull;
            hbar(ctx, x0, y - 12, 20, up, sx, K.bad, '+' + up.toFixed(3)); hbar(ctx, x0, y + 14, 20, -dn, sx, K.state, '−' + dn.toFixed(3));
            seg(ctx, x0, y - 30, x0, y + 32, C.GREY_C, { width: 1.4 });
            mono(ctx, `sum ${signed(sum, 3)}`, x0, y + 50, { size: 15, color: sum > 0 ? K.bad : K.state });
          });
        });
        tx(ctx, 'mean push and pull on w per update, in units of η w', 640, 236, { size: 14 });
      }
    }, { st: 0 });
    s.step('The smallest example with all three ingredients. A leads to B. From B the policy stays with probability 0.9 and leaves with 0.1. One weight w serves both states: V(A) = w and V(B) = 2w. This is **function approximation**.');
    s.step('Update A. **Bootstrapping** takes the target from the current value of B, 1.98, although the true value is 0. The error is +0.98, so w is pushed up.', t => go(t, L, 1));
    s.step('Raising w was meant for A, but it lifts B as well, by twice as much. The target of A is now 2.174, further away than before. The estimate chases something it moves itself.', t => go(t, L, 2));
    s.step('Update B, back at w = 1. One time in ten the episode ends with value 0, so the mean target 1.782 lies below 2. This is where the truth comes in: w is pulled down.', t => go(t, L, 3));
    s.step('Who wins depends on how often each state is updated. Following the policy, an episode visits A once and B ten times on average. The pull wins, and w shrinks to 0.', t => go(t, L, 4));
    s.step('Now let the data come from another policy that leaves B with probability 0.8. B is seen 1.25 times per episode. Importance weights keep each target correct, but the pull arrives too rarely. This is **off-policy** data, and the sum is positive: w grows without limit.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 8: remove one part at a time
  (function parts() {
    const s = new Scene('#s-parts', { height: 500 }), c = T3.cases;
    const P = F.axes({ x: 90, y: 60, w: 480, h: 340, xr: [0, 200], yr: [0, 5], xt: [0, 50, 100, 150, 200], yt: [0, 1, 2, 3, 4, 5], xlab: 'updates', ylab: 'V(A)', ylabDx: 40 });
    const pts = f => { const o = []; for (let n = 0; n <= 200; n++) { const v = f(n); if (v > 5) { o.push([Math.log(5) / Math.log(1 + T3.eta * c.all), 5]); break; } o.push([n, v]); } return o; };
    const pow = key => pts(n => (1 + T3.eta * c[key]) ** n);
    const CUR = [['all three', pow('all'), K.bad, c.all], ['on-policy data', pow('onpolicy'), K.state, c.onpolicy], ['true returns as targets', pow('mc'), K.rew, c.mc], ['a table', T3.tableA.map((v, n) => [n, v]), K.val, c.table]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      P.draw(ctx);
      CUR.forEach(([l, q, col], i) => fade(ctx, i ? G(p, i) : 1, () => F.polyline(ctx, P, q, col, { width: k === i ? 4 : 2.4 })));
      tx(ctx, 'leaves the chart at update 84', 258, 44, { size: 13.5, color: K.bad, align: 'left' });
      tx(ctx, 'factor per update', 860, 74, { size: 13.5 });
      CUR.forEach(([l, , col, v], i) => fade(ctx, i ? G(p, i) : 1, () => {
        const y = 108 + 66 * i;
        seg(ctx, 610, y, 632, y, col, { width: 3.4 });
        tx(ctx, l, 642, y, { align: 'left', size: 14.5, color: k === i ? K.hi : C.WHITE });
        mono(ctx, (1 + T3.eta * v).toFixed(4), 860, y, { size: 15, color: col });
        tx(ctx, ['', 'off-policy removed', 'bootstrapping removed', 'function approximation removed'][i], 642, y + 22, { align: 'left', size: 13 });
      }));
      tx(ctx, 'mean updates computed exactly, η = 0.1, start at V(A) = 1, V(B) = 2', 480, 470, { size: 14 });
      fade(ctx, W(p, 4), () => tx(ctx, 'any two of the three are harmless here', 750, 396, { size: 15.5, color: K.hi }));
    }, { st: 0 });
    s.step(`All three together: w is multiplied by ${(1 + T3.eta * c.all).toFixed(4)} at each update, on average. After 200 updates it is 46 times as large. The true value is 0.`);
    s.step('Take away **off-policy** data. Same weight, same bootstrapped targets, but B is updated ten times as often as A. The factor drops below 1.', t => go(t, L, 1));
    s.step('Take away **bootstrapping**. The target is the return that really followed, which is 0 in this problem. Each update is a plain regression step, and w vanishes within a few of them.', t => go(t, L, 2));
    s.step('Take away **function approximation**. With one entry per state, raising V(A) leaves V(B) alone, so the target no longer runs away. V(A) first rises towards V(B) and then both go to 0. That is slow, because B is corrected only by its rare exits.', t => go(t, L, 3));
    s.step('Each part has its own role. Bootstrapping makes the target depend on w, sharing w lets one update move another state’s value, and off-policy data removes the corrections that would have held it back.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: Baird
  (function baird() {
    const s = new Scene('#s-baird', { height: 480 }), B = D.baird;
    const P = F.axes({ x: 570, y: 60, w: 350, h: 310, xr: [0, 1000], yr: [0, 350], xt: [0, 500, 1000], yt: [0, 100, 200, 300], xlab: 'steps', ylab: 'weight', ylabDx: 44 });
    const line = (H, i) => H.map((w, t) => [20 * t, w[i]]);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), X = i => 60 + 74 * i;
      for (let i = 0; i < 6; i++) {
        link(ctx, X(i), 150, 245, 330, { r1: 30, r2: 34, color: K.pol, width: 1.8 });
        node(ctx, X(i), 150, '', { r: 30 }); math(ctx, `2w_{${i + 1}}+w_{8}`, X(i), 150, { size: 14 });
      }
      node(ctx, 245, 330, '', { r: 34 }); math(ctx, 'w_{7}+2w_{8}', 245, 330, { size: 14 });
      ctx.save(); ctx.strokeStyle = K.pol; ctx.lineWidth = 1.8; ctx.beginPath(); ctx.arc(292, 348, 22, -0.75 * Math.PI, 0.72 * Math.PI); ctx.stroke(); ctx.restore();
      vec(ctx, 279, 366, 272, 360, K.pol, { head: 8, width: 1.8 });
      tx(ctx, 'solid action', 390, 350, { size: 14, color: K.pol });
      fade(ctx, k === 0 ? 1 : k === 1 ? 1 : 0.4, () => {
        for (let i = 0; i < 6; i++) vec(ctx, X(i), 82, X(i), 116, K.off, { dash: [4, 4], width: 1.8 });
        seg(ctx, X(0), 82, X(5), 82, K.off, { dash: [4, 4], width: 1.8 });
        tx(ctx, 'dashed action: to one of these six, at random', 245, 62, { size: 14, color: K.off });
      });
      if (k === 1) { mono(ctx, 'solid: 1/7 of the data, weight 7', 245, 412, { size: 14, color: K.pol }); mono(ctx, 'dashed: 6/7 of the data, weight 0', 245, 438, { size: 14, color: K.off }); }
      if (k !== 1) tx(ctx, 'rewards 0, γ = 0.99, η = 0.01', 245, 425, { size: 14 });
      fade(ctx, G(p, 2), () => {
        P.draw(ctx);
        const H = k >= 3 ? B.exact : B.seed0;
        for (let i = 0; i < 6; i++) F.polyline(ctx, P, line(H, i), K.state, { width: 1.6 });
        F.polyline(ctx, P, line(H, 6), K.rew, { width: 2.4 }); F.polyline(ctx, P, line(H, 7), K.bad, { width: 3 });
        F.legend(ctx, 592, 84, [{ label: 'w_{8}, shared by all states', color: K.bad }, { label: 'w_{1} to w_{6}', color: K.state }, { label: 'w_{7}', color: K.rew }], { vertical: true, size: 14, rowH: 24 });
        tx(ctx, k >= 3 ? 'mean update, computed exactly' : 'one sampled run, seed 0', 745, 36, { size: 14.5, color: C.WHITE });
      });
      if (k < 2) ['Eight weights for seven states:', 'enough to represent any values.', 'The right answer is w = 0.'].forEach((l, i) => tx(ctx, l, 745, 160 + 30 * i, { size: 15.5 }));
    }, { st: 0 });
    s.step('Baird’s counterexample, Figure 2.6 of the survey. Seven states, two actions, all rewards 0. The labels in the circles are the values: each upper state has a weight of its own and all share w_{8}.');
    s.step('The target policy always takes the solid action, to the bottom state. The data come from a policy that takes the dashed action six times in seven. After reweighting, only the solid moves teach anything, and most of them start from an upper state.', t => go(t, L, 1));
    s.step(`Our rerun of the figure. The shared weight w_{8} climbs to ${Math.round(B.seed0[50][7])} in 1000 steps in this run. Over 20 seeds the median is ${Math.round(B.median)}, with a range of ${Math.round(B.lo)} to ${Math.round(B.hi)}.`, t => go(t, L, 2));
    s.step(`Sampling is not to blame. The mean update has a direction that grows by a factor ${B.grow.toFixed(4)} per step, about 11 times in 1000 steps. The pattern is that of the last scenes: upper states are updated towards a bottom state whose own value is corrected only one time in seven.`, t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 10: a target network, computed exactly
  (function frozen() {
    const s = new Scene('#s-target', { height: 500 }), Q = D.target;
    const P1 = F.axes({ x: 80, y: 70, w: 380, h: 300, xr: [0, 600], yr: [0.5, 100], logy: true, xt: [0, 200, 400, 600], yt: [0.5, 1, 2, 5, 10, 20, 50, 100], xlab: 'gradient steps', ylab: 'largest |V| (logarithmic scale)', ylabDx: 46 });
    const P2 = F.axes({ x: 570, y: 70, w: 350, h: 300, xr: [0, 200], yr: [0.75, 1.05], xt: [0, 50, 100, 150, 200], yt: [0.75, 0.8, 0.85, 0.9, 0.95, 1, 1.05], fy: v => v.toFixed(2), xlab: 'G, gradient steps per frozen copy', ylab: 'factor per round (axis starts at 0.75)', ylabDx: 50 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      P1.draw(ctx);
      F.polyline(ctx, P1, Q.g1, K.bad, { width: k === 0 ? 3.5 : 2.4 });
      tx(ctx, 'no frozen copy (G = 1)', P1.X(170), P1.Y(28), { size: 14, color: K.bad });
      fade(ctx, G(p, 2), () => { F.polyline(ctx, P1, Q.g50, K.state, { width: k === 2 ? 3.5 : 2.4 }); tx(ctx, 'copied every 50 steps', P1.X(330), P1.Y(0.8), { size: 14, color: K.state }); });
      fade(ctx, only(p, [0, 1, 2]), () => {
        const M = [['V(A) = w,  V(B) = 2w + u', 'A second weight u, for B alone.', 'Now every pair of values can be', 'written down exactly. The data are', 'still 4 updates of A to 5 of B.'],
          ['freeze w̄ = w', 'take G gradient steps towards', 'targets computed from w̄', 'then set w̄ = w again', ''], ['G = 50', 'Inside a round: a regression', 'with fixed targets.', 'From round to round: roughly one', 'step of exact value iteration.']][Math.min(k, 2)];
        M.forEach((l, i) => (i ? tx(ctx, l, 745, 150 + 32 * i, { size: 15.5 }) : math(ctx, l, 745, 128, { size: 19, color: K.val })));
      });
      fade(ctx, G(p, 3), () => {
        P2.draw(ctx);
        seg(ctx, P2.X(0), P2.Y(1), P2.X(200), P2.Y(1), K.hi, { dash: [5, 5] });
        F.polyline(ctx, P2, Q.sweep, K.off, { width: 3 });
        dot(ctx, P2.X(1), P2.Y(Q.sweep[0][1]), K.bad, 5); dot(ctx, P2.X(50), P2.Y(Q.sweep.find(v => v[0] === 50)[1]), K.state, 5);
        tx(ctx, 'grows above this line', 830, P2.Y(1) - 13, { size: 13.5, color: K.hi });
      });
      fade(ctx, W(p, 4), () => { mono(ctx, `one weight, V(B) = 2w: factor ${T3.fitted.toFixed(4)} per round even when fitted exactly`, 480, 474, { size: 14.5, color: K.bad }); });
      if (k === 3) tx(ctx, `below 1 from G = ${Q.crit} on; for large G it approaches γ · 0.9 = ${Q.limit.toFixed(3)}`, 480, 474, { size: 15, color: K.hi });
      if (k < 3) tx(ctx, 'exact mean updates with η = 0.1, starting from V(A) = 1, V(B) = 2', 480, 474, { size: 14 });
    }, { st: 0 });
    s.step('Give B a second weight u of its own. The model can now represent the true values, and any others. Plain bootstrapped updates on the same off-policy data still blow up: the largest value is 77 after 600 steps. (The dips are the values swinging through zero on their way out.)');
    s.step('The remedy of the DQN paper: compute the targets from a frozen copy w̄, take G gradient steps, and only then refresh the copy.', t => go(t, L, 1));
    s.step('With G = 50 the same data, the same model and the same step size bring all values towards 0. The largest one falls from 2 to 0.69 in 600 steps.', t => go(t, L, 2));
    s.step('How long must the copy stay frozen? The factor per round can be computed for every G. Below 9 steps the values still grow. The smallest factor is at about 70 steps. After that the regression has settled, and a longer freeze only costs more gradient steps.', t => go(t, L, 3));
    s.step('It is no cure for everything. With the single weight of Scene 7, even a perfect fit to the frozen targets multiplies w by 1.0725 per round. The survey calls target networks a heuristic solution, and here is a case it does not solve.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: maximization bias
  (function maxBias() {
    const s = new Scene('#s-maxbias', { height: 480 }), B = D.bias;
    const Y = v => 230 - 200 * v, X = i => 100 + 58 * i, top = B.all.indexOf(Math.max(...B.all)), pick = B.A.indexOf(Math.max(...B.A));
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), half = k >= 3;
      for (const v of [-0.6, -0.3, 0, 0.3, 0.6]) { seg(ctx, 62, Y(v), 660, Y(v), K.grid, { width: 1 }); mono(ctx, fx(v, 1), 52, Y(v), { size: 13, align: 'right', color: C.GREY_C }); }
      const across = (v, col, label) => { seg(ctx, 62, Y(v), 660, Y(v), col, { width: 2.6 }); tx(ctx, label, 666, Y(v), { size: 13.5, color: col, align: 'left' }); };
      if (k < 5) { seg(ctx, 62, Y(-0.1), 660, Y(-0.1), K.val, { width: 2, dash: [6, 5] }); tx(ctx, 'true value −0.1', 666, Y(-0.1) - (k === 4 ? 9 : 0), { size: 13.5, color: K.val, align: 'left' }); }
      fade(ctx, W(p, 0), () => { for (let i = 0; i < 10; i++) dot(ctx, X(i), Y(-0.1), K.val, 6); });
      fade(ctx, W(p, 4), () => { across(B.single, K.bad, 'mean of the maximum'); across(B.double, K.state, ''); tx(ctx, 'mean of the split', 666, Y(-0.1) + 10, { size: 13.5, color: K.state, align: 'left' }); });
      fade(ctx, W(p, 5), () => {
        for (let i = 0; i < 10; i++) dot(ctx, X(i), Y(i ? 0 : 0.5), K.val, 6);
        across(0.5 + B.uneq[0], K.bad, ''); across(0.5 + B.uneq[1], K.state, '');
        tx(ctx, 'mean of the maximum', 655, Y(0.5 + B.uneq[0]) + 14, { size: 13.5, color: K.bad, align: 'right' }); tx(ctx, 'mean of the split', 655, Y(0.5 + B.uneq[1]) + 14, { size: 13.5, color: K.state, align: 'right' });
        tx(ctx, 'dots: true values', 361, Y(-0.12), { size: 14, color: K.val });
      });
      for (let i = 0; i < 10; i++) tx(ctx, String(i + 1), X(i), 394, { size: 13.5, color: K.act });
      tx(ctx, 'action', 361, 420, { size: 14, color: K.act });
      const mark = (i, v, col, big) => { seg(ctx, X(i), Y(-0.1), X(i), Y(v), col, { width: 1.6 }); dot(ctx, X(i), Y(v), col, big ? 8 : 5.5); };
      fade(ctx, only(p, [1, 2]), () => B.all.forEach((v, i) => mark(i, v, k === 2 && i === top ? K.bad : K.rew, k === 2 && i === top)));
      fade(ctx, W(p, 3) + 0.25 * W(p, 4), () => {
        B.A.forEach((v, i) => dot(ctx, X(i) - 7, Y(v), i === pick ? K.hi : K.state, i === pick ? 8 : 5));
        B.B.forEach((v, i) => dot(ctx, X(i) + 7, Y(v), i === pick ? K.hi : K.off, i === pick ? 8 : 5, { hollow: true, width: 2.4 }));
      });
      const T = [['Ten actions, each with noisy', 'rewards of mean −0.1 and', 'standard deviation 1.'], ['The agent tries each action', '20 times. The dots are the', 'ten sample means.'],
        [`largest mean: ${fx(B.all[top], 2)}`, `(action ${top + 1})`, 'bias here: ' + signed(B.all[top] + 0.1, 2)], ['full dots: first 10 samples', 'open dots: other 10 samples', `first half picks action ${pick + 1}`, `it says ${fx(B.A[pick], 2)}`, `the other half says ${fx(B.B[pick], 2)}`],
        ['averages, 200,000 repeats', `one estimator: ${signed(B.single, 3)}`, `two halves: ${fx(B.double, 3)}`, 'truth: −0.1'], ['one action better by 0.5:', `one estimator: ${signed(B.uneq[0], 3)}`, `two halves: ${fx(B.uneq[1], 3)}`, 'errors, computed exactly']][k];
      T.forEach((l, i) => tx(ctx, l, 690, 50 + 28 * i, { align: 'left', size: 15, color: i === 0 ? C.WHITE : k === 4 && i === 1 ? K.bad : k === 4 && i === 2 ? K.state : C.GREY_A }));
      if (k === 2) tx(ctx, 'on average: 1.54 · 1/√20 = +0.34', 361, 456, { size: 15.5, color: K.bad });
    }, { st: 0 });
    s.step('Ten actions, all equally bad: each pays −0.1 on average. The value of the best one is therefore −0.1. We want to estimate it from samples.');
    s.step('Every sample mean misses by a little, up or down. Each one alone is unbiased.', t => go(t, L, 1));
    s.step('Q-learning then takes the largest. That is no longer a fair draw: the maximum looks for the action whose noise happened to be positive. The largest of ten standard normal numbers is 1.54 on average, so the bias is 1.54 standard errors.', t => go(t, L, 2));
    s.step('Split the samples in two. The first half chooses an action, here number 10, and the second half says what it is worth. The luck that made it win is not in the second half.', t => go(t, L, 3));
    s.step('Averaged over many repeats, the maximum reports +0.244 and the split estimator −0.101. The truth is −0.1.', t => go(t, L, 4));
    s.step('The split is not free. If one action really is better by 0.5, the choosing half sometimes misses it, and the estimate is too low by 0.232 on average, while the maximum is too high by only 0.041. Double estimators trade over- for underestimation.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 12: Figure 2.8 measured
  (function doubleQ() {
    const s = new Scene('#s-double', { height: 520 }), R = D.fig28, zip = v => R.ep.map((e, i) => [e, v[i]]);
    const P1 = F.axes({ x: 80, y: 180, w: 370, h: 240, xr: [0, 300], yr: [0, 1], xt: [0, 100, 200, 300], yt: [0, 0.25, 0.5, 0.75, 1], fy: v => Math.round(100 * v) + '%', xlab: 'episode', ylab: 'runs that go left', ylabDx: 52 });
    const P2 = F.axes({ x: 560, y: 180, w: 370, h: 240, xr: [0, 300], yr: [-0.15, 0.15], xt: [0, 100, 200, 300], yt: [-0.1, 0, 0.1], fy: v => fx(v, 1), xlab: 'episode', ylab: 'mean estimate of Q(A, left)', ylabDx: 46 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      panel(ctx, 736, 52, 26, 26, { color: C.GREY_B, fill: C.GREY_B, fillAlpha: 0.3, radius: 3 }); panel(ctx, 190, 52, 26, 26, { color: C.GREY_B, fill: C.GREY_B, fillAlpha: 0.3, radius: 3 });
      link(ctx, 560, 65, 749, 65, { r1: 24, r2: 13, color: K.act }); link(ctx, 560, 65, 380, 65, { r1: 24, r2: 24, color: K.act });
      [-26, -9, 9, 26].forEach(b => link(ctx, 380, 65, 203, 65, { r1: 24, r2: 14, bend: b, color: K.act, width: 1.6 }));
      node(ctx, 560, 65, 'A', { r: 24 }); node(ctx, 380, 65, 'B', { r: 24 });
      tx(ctx, 'right, 0', 655, 48, { size: 14, color: K.act }); tx(ctx, 'left, 0', 470, 48, { size: 14, color: K.act });
      tx(ctx, 'ten actions, reward N(−0.1, 1)', 292, 128, { size: 14, color: K.rew });
      if (k === 0) { ['The start is A. Going right ends with 0.', 'Going left ends with −0.1 on average.', 'So right is best, and the estimate', 'of Q(A, left) should come out as −0.1.'].forEach((l, i) => tx(ctx, l, 480, 230 + 34 * i, { size: 17 })); }
      fade(ctx, G(p, 1), () => {
        P1.draw(ctx); seg(ctx, 80, P1.Y(0.05), 450, P1.Y(0.05), C.GREY_B, { dash: [5, 5], width: 1.4 });
        F.polyline(ctx, P1, zip(R.q.left), K.bad, { width: 3 });
        tx(ctx, 'Q-learning', P1.X(150), P1.Y(0.62), { size: 14.5, color: K.bad });
        tx(ctx, 'dashed: ϵ/2 = 5%, the minimum', P1.X(298), P1.Y(0.44), { size: 13, align: 'right' });
      });
      fade(ctx, G(p, 2), () => {
        P2.draw(ctx); seg(ctx, 560, P2.Y(-0.1), 930, P2.Y(-0.1), K.val, { dash: [6, 5], width: 2 });
        seg(ctx, 560, P2.Y(0), 930, P2.Y(0), C.GREY_C, { width: 1.2 });
        tx(ctx, 'truth −0.1', P2.X(296), P2.Y(-0.1) + 14, { size: 13.5, color: K.val, align: 'right' });
        F.polyline(ctx, P2, zip(R.q.est), K.bad, { width: 3 });
        tx(ctx, 'Q-learning', P2.X(140), P2.Y(0.11), { size: 14.5, color: K.bad });
      });
      fade(ctx, G(p, 3), () => {
        F.polyline(ctx, P1, zip(R.double.left), K.state, { width: 3 }); F.polyline(ctx, P2, zip(R.double.est), K.state, { width: 3 });
        tx(ctx, 'double', P1.X(60), P1.Y(0.27), { size: 14.5, color: K.state }); tx(ctx, 'double', P2.X(100), P2.Y(-0.045), { size: 14.5, color: K.state });
      });
      fade(ctx, W(p, 4), () => {
        F.polyline(ctx, P1, zip(R.printed.left), K.hi, { width: 2.4, dash: [7, 8] }); F.polyline(ctx, P2, zip(R.printed.est), K.hi, { width: 2.4, dash: [7, 8] });
        tx(ctx, 'dashed yellow: both tables updated on every transition, as printed', 480, 492, { size: 15, color: K.hi });
      });
      if (k >= 1 && k <= 3) tx(ctx, 'mean of 10,000 runs, step size 0.1, ϵ = 0.1', 480, 492, { size: 14 });
    }, { st: 0 });
    s.step('The survey’s Figure 2.8 as an experiment with a known answer. From A one can go right and stop, or go left to B, where ten actions pay noisy rewards of mean −0.1.');
    s.step(`Q-learning runs left first. At the peak, in episode 17, the worse action is chosen by ${(100 * R.peak.q).toFixed(0)} percent of the runs. After 300 episodes ${(100 * R.last.q).toFixed(0)} percent still do.`, t => go(t, L, 1));
    s.step(`The reason is measured on the right. The largest of ten noisy estimates in B is positive, and it is copied into Q(A, left), which reaches ${signed(R.estMax.q, 2)} on average. The best action, worth 0, looks worse than that.`, t => go(t, L, 2));
    s.step(`Double Q-learning keeps two tables and tosses a coin to decide which one learns. One table picks the action in B, the other gives its value. The mean estimate stays at or below ${R.estMax.double.toFixed(3)}, and the runs turn right soon.`, t => go(t, L, 3));
    s.step('The coin matters. If both tables learn from every transition, as (2.42) says, then two tables that start equal stay equal, and choosing with one and evaluating with the other is the plain maximum. The curves coincide with Q-learning exactly.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 13: one transition, four targets
  (function targets() {
    const s = new Scene('#s-targets', { height: 500 }), Y = D.targets;
    const qb = [[1.0, 3.0, 2.0], [1.5, 2.6, 0.8]], q = [[1.2, 2.0, 2.4], [1.9, 1.7, 0.5]], sc = 31;
    const PANELS = [[70, 160, 'online network 1', 'Q_{w1}(s′, ·)', q[0], K.val], [310, 160, 'frozen copy of 1', 'Q_{w̄1}(s′, ·)', qb[0], K.off], [70, 380, 'online network 2', 'Q_{w2}(s′, ·)', q[1], K.val], [310, 380, 'frozen copy of 2', 'Q_{w̄2}(s′, ·)', qb[1], K.off]];
    const HI = [[], [[1, 1]], [[0, 2], [1, 2]], [[0, 2], [1, 2], [2, 0], [3, 0]], [[1, 0], [3, 1], [3, 2]], []];
    const ROW = [['DQN', '1 + 0.9 · 3.0', Y.dqn], ['double', '1 + 0.9 · 2.0', Y.double], ['clipped double', '1 + 0.9 · 1.5', Y.clipped], ['REDQ', '1 + 0.9 · 2.6', Y.redq]];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      PANELS.forEach(([x, base, name, sym, v, col], j) => {
        const used = k === 0 || k === 5 || (k === 1 && j === 1) || (k === 2 && j < 2) || k === 3 || (k === 4 && j % 2 === 1);
        fade(ctx, used ? 1 : 0.3, () => {
          tx(ctx, name, x + 90, base - 132, { size: 14, color: col });
          seg(ctx, x, base, x + 180, base, C.GREY_C, { width: 1.3 });
          v.forEach((n, i) => {
            const on = HI[k].some(h => h[0] === j && h[1] === i), xx = x + 30 + 60 * i;
            vbar(ctx, xx, 36, base, n, sc, on ? K.hi : col, n.toFixed(1));
            math(ctx, `a_{${i + 1}}`, xx, base + 17, { size: 15, color: K.act });
          });
        });
      });
      tx(ctx, 'r = 1, γ = 0.9', 740, 34, { size: 15, color: K.rew });
      tx(ctx, 'target y', 740, 62, { size: 15, color: K.adv });
      ROW.forEach(([n, f, y], i) => fade(ctx, G(p, i + 1), () => {
        const yy = 104 + 88 * i, on = k === i + 1;
        tx(ctx, n, 560, yy, { align: 'left', size: 15.5, color: on ? K.hi : C.WHITE });
        mono(ctx, f, 900, yy, { align: 'right', size: 14 });
        hbar(ctx, 560, yy + 27, 18, y, 72, K.adv, y.toFixed(2));
      }));
      const T = ['next state s′ with three actions, not terminal', 'largest value of the frozen copy', 'online network chooses, its frozen copy evaluates', 'each online network chooses for its own copy, then take the smaller value', 'smaller copy per action, then the largest of those: max(1.0, 2.6, 0.8)', 'same transition, four regression targets'][k];
      tx(ctx, T, 480, 476, { size: 15, color: K.hi });
    }, { st: 0 });
    s.step('The variants of DQN differ mostly in one number, the regression target. Take one transition with reward 1. Two online networks and their frozen copies value the three actions in s′ as shown (numbers chosen by us).');
    s.step('**DQN**, equation (2.39): one frozen network both chooses and evaluates. It takes the largest bar, 3.0, and the target is 3.7.', t => go(t, L, 1));
    s.step('**Double DQN**, (2.44): the online network prefers action 3, and the frozen copy says that action 3 is worth 2.0. The target is 2.8. The high bar of action 2 is not used, since the online network does not agree with it.', t => go(t, L, 2));
    s.step('**Clipped double DQN**, (2.45): two pairs of networks each do this, giving 2.0 and 1.5. The smaller one is used, and the target is 2.35.', t => go(t, L, 3));
    s.step('**REDQ**, (2.46): first the minimum over a random subset of the frozen networks, action by action, then the maximum over actions. With both copies in the subset the target is 3.34.', t => go(t, L, 4));
    s.step('The order here belongs to these numbers. What holds always: with the same frozen copies, none of the other three targets can exceed the DQN target of the network that gives the largest one.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 14: dueling heads
  (function dueling() {
    const s = new Scene('#s-dueling', { height: 480 });
    const V = [2, 7, 7, 7], A = [[1, 0, -1], [-4, -5, -6]], base = 280, sc = 20;
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), v = V[k], adv = k ? A[1] : A[0], off = k === 2 ? Math.max(...adv) : k === 3 ? adv.reduce((a, b) => a + b) / 3 : 0, q = adv.map(a => v + a - off);
      const Y0 = base;
      tx(ctx, 'head 1', 120, 34, { size: 14 }); math(ctx, 'V_{w}(s)', 120, 58, { size: 18, color: K.val });
      tx(ctx, 'head 2', 385, 34, { size: 14 }); math(ctx, 'Adv_{w}(s, a)', 385, 58, { size: 18, color: K.adv });
      tx(ctx, 'result', 760, 34, { size: 14 }); math(ctx, 'Q_{w}(s, a)', 760, 58, { size: 18, color: K.val });
      seg(ctx, 60, Y0, 900, Y0, C.GREY_C, { width: 1.3 }); mono(ctx, '0', 44, Y0, { size: 13, color: C.GREY_C });
      vbar(ctx, 120, 50, Y0, v, sc, K.val, fx(v, 0), { size: 15 });
      math(ctx, '+', 210, 180, { size: 26 }); math(ctx, '=', 590, 180, { size: 26 });
      adv.forEach((a, i) => { const x = 305 + 80 * i; vbar(ctx, x, 46, Y0, a, sc, K.adv, fx(a, 0), { size: 15 }); if (!a) seg(ctx, x - 23, Y0, x + 23, Y0, K.adv, { width: 4 }); });
      q.forEach((a, i) => { const x = 680 + 80 * i; vbar(ctx, x, 46, Y0, a, sc, K.val, fx(a, 0), { size: 15 }); if (!a) seg(ctx, x - 23, Y0, x + 23, Y0, K.val, { width: 4 }); });
      const T = ['Q = V + Adv', 'V raised by 5, Adv lowered by 5: the same Q', 'Q = V + Adv − max Adv = V + Adv + 4', 'Q = V + Adv − mean Adv = V + Adv + 5'][k];
      mono(ctx, T, 480, 454, { size: 15.5, color: K.hi });
    }, { st: 0 });
    s.step('A dueling network has two output heads: one number V(s) and one number per action. Simply adding them gives Q, equation (2.47). Here V = 2 and Adv = (1, 0, −1).');
    s.step('Nothing pins the two heads down. Raise V by 5 and lower all advantages by 5, and Q is the same. The loss cannot tell the difference, and V is no longer the value of the state.', t => go(t, L, 1));
    s.step('Subtract the maximum, equation (2.54). Now the largest Q always equals V, here 7. Shifting the advantages has no effect any more, so V must learn the value of the best action.', t => go(t, L, 2));
    s.step('In practice the mean is subtracted. Then V is the average of Q over the actions, 7 again, while the best action has 8. Shifting the advantages has no effect here either, so the split is unique.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 15: hindsight relabelling
  (function hindsight() {
    const s = new Scene('#s-her', { height: 500 }), H = D.her;
    const x = 40, y = 70, cell = 54, cols = 6, rows = 6, at2 = ([r, c]) => [x + (c + 0.5) * cell, y + (r + 0.5) * cell];
    const walk = [[4, 0], [3, 0], [3, 1], [3, 2], [4, 2], [4, 3]], goal = [0, 4], end = walk[5], mv = ['up', 'right', 'right', 'down', 'right'];
    const P = F.axes({ x: 520, y: 80, w: 390, h: 280, xr: [0, 4000], yr: [0, 1], xt: [0, 1000, 2000, 3000, 4000], yt: [0, 0.25, 0.5, 0.75, 1], fy: v => Math.round(100 * v) + '%', xlab: 'episodes', ylab: 'goals reached', ylabDx: 50 });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) { ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1.1; ctx.strokeRect(x + c * cell + 1, y + r * cell + 1, cell - 2, cell - 2); }
      for (let i = 0; i < 5; i++) { const a = at2(walk[i]), b = at2(walk[i + 1]); vec(ctx, a[0], a[1], lerp(a[0], b[0], 0.86), lerp(a[1], b[1], 0.86), K.act, { width: 3 }); }
      dot(ctx, ...at2(walk[0]), K.state, 8);
      math(ctx, 's_{0}', at2(walk[0])[0] - 14, at2(walk[0])[1] + 14, { size: 14 });
      fade(ctx, k >= 2 ? 0.35 : 1, () => star(ctx, ...at2(goal), 15, K.rew));
      math(ctx, 'g', at2(goal)[0] + 19, at2(goal)[1] - 14, { size: 17, color: K.rew });
      const e = at2(end);
      if (k < 2) dot(ctx, e[0], e[1], K.state, 8);
      fade(ctx, G(p, 2), () => { star(ctx, e[0], e[1], 15, K.hi); math(ctx, 'g′ = s_{T}', e[0], e[1] + 40, { size: 14, color: K.hi }); });
      fade(ctx, W(p, 4), () => walk.slice(0, 5).forEach((c, i) => {
        const q = at2(c), [dx, dy] = i === 0 ? [32, 0] : i === 4 ? [-2, 18] : [2, -18];
        mono(ctx, (0.95 ** (4 - i)).toFixed(2), q[0] + dx, q[1] + dy, { size: 13, color: K.val });
      }));
      fade(ctx, only(p, [0, 1, 2, 3, 4]), () => {
        const head = ['s', 'a', 's′', 'goal', 'reward'], cx = [470, 555, 645, 745, 850];
        if (k === 0) { ['The agent was sent to g and never', 'got there. Reward: 0, 0, 0, 0, 0.', 'So far, learning to reach g has to', 'wait for an episode that arrives.'].forEach((l, i) => tx(ctx, l, 670, 170 + 32 * i, { size: 16.5 })); return; }
        const re = k >= 3;
        tx(ctx, re ? 'the same moves, stored a second time' : 'the episode as it was stored', 660, 60, { size: 15, color: re ? K.hi : C.WHITE });
        head.forEach((h, i) => tx(ctx, h, cx[i], 100, { size: 14 }));
        for (let i = 0; i < 5; i++) {
          const yy = 138 + 44 * i, last = i === 4;
          panel(ctx, 430, yy - 18, 480, 36, { color: re && last ? K.hi : C.GREY_D, width: re && last ? 2.4 : 1.2, radius: 4 });
          math(ctx, `s_{${i}}`, cx[0], yy); tx(ctx, mv[i], cx[1], yy, { size: 14.5, color: K.act }); math(ctx, i === 4 ? 's_{T}' : `s_{${i + 1}}`, cx[2], yy);
          math(ctx, re ? 'g′' : 'g', cx[3], yy, { color: re ? K.hi : K.rew }); mono(ctx, re && last ? '1, end' : '0', cx[4], yy, { size: 15, color: re && last ? K.rew : C.GREY_A });
        }
        if (k === 4) tx(ctx, 'values for goal g′ after sweeping back once, γ = 0.95, η = 1', 660, 384, { size: 14, color: K.val });
      });
      fade(ctx, W(p, 5), () => {
        P.draw(ctx);
        F.polyline(ctx, P, H.marks.map((m, i) => [m, H.on.mean[i]]), K.hi, { width: 3, dots: true }); F.polyline(ctx, P, H.marks.map((m, i) => [m, H.off.mean[i]]), C.GREY_B, { width: 3, dots: true });
        tx(ctx, 'with relabelling', P.X(900), P.Y(0.92), { size: 14.5, color: K.hi }); tx(ctx, 'without', P.X(2250), P.Y(0.36), { size: 14.5, color: C.GREY_A });
        tx(ctx, 'our run: 9 × 9 grid, 16 moves, 20 seeds, all start and goal pairs', 715, 48, { size: 14 });
      });
    }, { st: 0 });
    s.step('A goal-conditioned task: go from s_{0} to a goal g that changes from episode to episode, and get a reward only on arrival. This episode ran out of time somewhere else.');
    s.step('Stored as it happened, the episode has five rows with reward 0. If all values are still 0, these rows change nothing in the table.', t => go(t, L, 1));
    s.step('But the agent did reach a place, s_{T}. Had that been the goal, the episode would have been a perfect success. So call it g′.', t => go(t, L, 2));
    s.step('Store the same moves again with goal g′ and recompute the reward. The last row now pays 1 and ends. This is legitimate because the moves of the world do not depend on the goal, and because Q-learning accepts data from any policy.', t => go(t, L, 3));
    s.step('One backward pass over those rows gives the values for goal g′ along the walk: 1 for the last move, then 0.95, 0.90, 0.86. The first cell gets 0.81. The network, or the table, is asked for Q(s, a, g), so nothing learned about other goals is disturbed.', t => go(t, L, 4));
    s.step(`Measured on a larger grid: after 500 episodes the greedy policy reaches ${(100 * H.on.mean[2]).toFixed(0)} percent of all goals with relabelling and ${(100 * H.off.mean[2]).toFixed(0)} percent without. After 4,000 episodes it is ${(100 * H.on.mean[7]).toFixed(0)} against ${(100 * H.off.mean[7]).toFixed(0)}. The best policy reaches them all.`, t => go(t, L, 5));
    s.done();
  })();
}());
